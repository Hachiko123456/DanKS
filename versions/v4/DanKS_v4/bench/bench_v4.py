"""Phase 1D-SHM & Benchmark suite for DanKS v4.

Implements both mandatory Phase 1 benchmarks:
  - **Part 1**: Single-thread (``OMP_NUM_THREADS=1``, ``MKL_NUM_THREADS=1``,
    ``OPENBLAS_NUM_THREADS=1``, ``torch.set_num_threads(1)``) full-operator end-to-end
    CPU latency benchmark over **100 real Tencent games** from ``tencent_room_train.jsonl``
    (~8,172 real turns; NEVER reads blind_47 / blind_100!).
    Times every stage end-to-end:
      1. ``guandan.engine.moves.Moves`` legal action generation
      2. ``deduplicate_legal_actions`` (window-level flush-preserving dedup)
      3. ``encode_public_state`` + ``encode_actions_vectorized``
      4. Full ``DanKSv4Net(deploy_only=True)`` ``act_single_step`` (v4.5-Full ~9.15M deploy model,
         with hard ``N == 1`` short-circuit)
    Checks against v2.1 hard CPU latency gates:
      - ``all_avg < 8.0 ms``
      - ``all_p95 < 18.0 ms``
      - ``lead_p99 < 35.0 ms``
      - ``extreme_max < 90.0 ms``
  - **Part 2**: Multi-worker 4-seat Guandan rollout topology shootout using
    ``guandan.Environment`` directly (ZERO ``NewRet``, lightweight v4 runner):
      - **Topology A**: ``W`` CPU env workers querying central **CUDA GPU ``SHMInferenceServer``**
        (zero-copy SHM, ``model_id``-grouped batching across 2 deploy models).
      - **Topology B**: ``W`` independent single-core CPU workers (``OMP_NUM_THREADS=1``,
        local ``DanKSv4Net(deploy_only=True)``).
    Measures steady-state ``games/hour``, ``steps/sec``, GPU batching stats, overflow stats,
    and writes structured results to ``versions/v4/artifacts/phase1_cpu_gpu_benchmark.json``.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Iterator

# Ensure DanKS_v4 and guandan are importable when invoked as script or subprocess.
_THIS_FILE = Path(__file__).resolve()
V4_ROOT = _THIS_FILE.parents[2]
REPO_ROOT = _THIS_FILE.parents[4]
for _p in (str(V4_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

DATA_DIR = V4_ROOT / "data_clean"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
TRAIN_JSONL = DATA_DIR / "tencent_room_train.jsonl"
DEFAULT_BENCHMARK_JSON = V4_ROOT / "artifacts" / "phase1_cpu_gpu_benchmark.json"

CPU_LATENCY_GATES_MS: dict[str, float] = {
    "all_avg": 8.0,
    "all_p95": 18.0,
    "lead_p99": 35.0,
    "extreme_max": 90.0,
}

_SINGLE_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@contextmanager
def _temporary_single_thread_env() -> Iterator[None]:
    prev = {k: os.environ.get(k) for k in _SINGLE_THREAD_ENV_KEYS}
    for k in _SINGLE_THREAD_ENV_KEYS:
        os.environ[k] = "1"
    try:
        yield
    finally:
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _latency_summary(values_ms: list[float]) -> dict[str, Any]:
    if not values_ms:
        return {"count": 0, "avg": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": int(arr.size),
        "avg": round(float(arr.mean()), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(arr.max()), 4),
    }


def _count_summary(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "avg": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "avg": round(float(arr.mean()), 3),
        "p50": round(float(np.percentile(arr, 50)), 1),
        "p95": round(float(np.percentile(arr, 95)), 1),
        "p99": round(float(np.percentile(arr, 99)), 1),
        "max": int(arr.max()),
    }


# ---------------------------------------------------------------------------
# Lightweight Zero-NewRet v4 4-Seat Guandan Runner (guandan.Environment Direct)
# ---------------------------------------------------------------------------


def _full_two_deck_engine_labels() -> list[str]:
    from guandan.engine.types import Card

    cards: list[str] = []
    for _ in range(2):
        for suit in Card.SUITS:
            for rank in Card.RANKS[2:]:
                cards.append(suit + rank)
        cards.append("SB")
        cards.append("HR")
    return cards


@dataclass
class EpisodeStats:
    level: str
    steps: int
    nn_steps: int
    short_circuit_steps: int
    max_dedup_n: int
    winner_team: int
    rank_inc: int


class V4LightweightGuandanEnv:
    """Clean, zero-NewRet single-round 4-seat Guandan runner directly wrapping ``guandan.Environment``."""

    def __init__(self, *, max_steps: int = 500) -> None:
        self.max_steps = int(max_steps)

    def run_episode(
        self,
        *,
        seed: int,
        select_action_fn: Callable[[int, np.ndarray, np.ndarray, np.ndarray], tuple[int, bool]],
        level: str | None = None,
    ) -> EpisodeStats:
        """Play one complete 4-seat Guandan game from deal to settlement.

        ``select_action_fn(seat, state_vec, history_mat, action_mat)`` must return
        ``(chosen_canonical_idx, skipped_nn)``.
        """
        from guandan import Environment
        from guandan.engine.types import Card, Move

        from DanKS_v4.core.canonical import deduplicate_legal_actions
        from DanKS_v4.core.features import (
            cards_to_count_vec,
            encode_actions_vectorized,
            encode_public_state,
        )
        from DanKS_v4.core.schema import (
            CARD_DIM,
            CARD_TO_IDX,
            NATURAL_RANKS,
            normalize_card,
            normalize_kind,
            normalize_rank,
        )

        rng = random.Random(int(seed))
        lvl = str(level) if level is not None else rng.choice(NATURAL_RANKS)
        first_player = rng.randrange(4)
        owner = first_player % 2

        deck = _full_two_deck_engine_labels()
        rng.shuffle(deck)

        game = Environment(deck_data=deck, first_player=first_player)
        for seat in range(4):
            game.add_player(f"p{seat}", seat)
        rank_idx = Card.RANKS.index(lvl)
        for player in game.players:
            player.reset(play_area=None, stuck_times=0, rank=rank_idx, hearts_num=0)
        game.state.update_order(game.rank, lvl)
        game.set_rank(rank=rank_idx, belongs=owner)
        game.deal()
        game.settlement.clear()
        game.state.reset()
        game.first_action(first_player)
        game.action_first = True
        game.state.current_pos = first_player
        game.loop = game.play

        # Enforce exact two-deck conservation (108 cards, 27 per seat).
        if sum(len(p.hand_cards) for p in game.players) != 108 or any(
            len(p.hand_cards) != 27 for p in game.players
        ):
            raise RuntimeError("Double-deck conservation violated after deal")

        played_by_seat_54 = np.zeros((4, CARD_DIM), dtype=np.float32)
        history_events: list[dict[str, Any]] = []
        c2i = CARD_TO_IDX

        steps = 0
        nn_steps = 0
        short_circuit_steps = 0
        max_dedup_n = 0

        while steps < self.max_steps:
            seat = int(game.state.current_pos)
            hand = [normalize_card(str(c)) for c in game.players[seat].hand_cards]
            canon_actions = deduplicate_legal_actions(hand, lvl, game.legal_moves)
            n_act = len(canon_actions)
            if n_act > max_dedup_n:
                max_dedup_n = n_act

            ga = game.state.greater_action
            is_free_lead = bool(game.action_first or ga.type in (None, Move.PASS))
            if is_free_lead:
                cur_kind: str | None = "Lead"
                cur_rank: str | None = None
                cur_size = 0
                cur_cards: list[str] | None = None
                last_player_rel: int | None = None
            else:
                cur_kind = normalize_kind(str(ga.type))
                cur_rank = normalize_rank(ga.rank)
                cur_cards = [normalize_card(str(c)) for c in ga.cards]
                cur_size = len(cur_cards)
                gpos = int(game.state.greater_pos)
                last_player_rel = (gpos - seat) % 4

            counts_abs = [len(p.hand_cards) for p in game.players]
            pub_counts_rel = [counts_abs[(seat + off) % 4] for off in range(4)]
            played_rel_4 = played_by_seat_54[[(seat + off) % 4 for off in range(4)]]
            hand_54 = cards_to_count_vec(hand, dtype=np.float32)

            state_vec, hist_mat = encode_public_state(
                seat,
                lvl,
                hand_54,
                pub_counts_rel,
                played_rel_4,
                cur_kind,
                cur_rank,
                cur_size,
                cur_cards,
                last_player_rel,
                history_events,
            )
            act_mat = encode_actions_vectorized(
                hand_54,
                lvl,
                canon_actions,
                pub_counts_rel,
                cur_kind,
            )

            chosen_idx, skipped_nn = select_action_fn(seat, state_vec, hist_mat, act_mat)
            chosen = canon_actions[chosen_idx]
            steps += 1
            if skipped_nn:
                short_circuit_steps += 1
            else:
                nn_steps += 1

            game.loop({"actIndex": chosen.engine_index})
            if chosen.cards:
                for c in chosen.cards:
                    played_by_seat_54[seat, c2i[c]] += 1.0
            history_events.append(
                {
                    "pos": seat,
                    "kind": chosen.kind,
                    "rank": chosen.rank,
                    "cards": chosen.cards,
                    "is_free_lead": is_free_lead,
                }
            )

            finished = (
                game.loop.__func__ is not Environment.play
                or (bool(game.settlement.order) and game.settlement.episode_over())
            )
            if finished:
                break

        order = [int(s) for s in game.settlement.order]
        if len(order) < 2:
            raise RuntimeError(f"Episode failed to settle cleanly within {self.max_steps} steps")
        first_pos = order[0]
        winner_team = first_pos % 2
        if game.rank_inc is not None:
            inc = int(game.rank_inc)
        else:
            partner_place = next(p for p, s in enumerate(order, 1) if p > 1 and s % 2 == winner_team)
            inc = {2: 3, 3: 2, 4: 1}[partner_place]

        return EpisodeStats(
            level=lvl,
            steps=steps,
            nn_steps=nn_steps,
            short_circuit_steps=short_circuit_steps,
            max_dedup_n=max_dedup_n,
            winner_team=winner_team,
            rank_inc=inc,
        )


# ---------------------------------------------------------------------------
# Part 1: Single-Thread Full-Operator End-to-End CPU Latency Benchmark
# ---------------------------------------------------------------------------


def _run_part1_inside_single_thread_child(
    *,
    num_games: int,
    train_jsonl: Path,
    manifest_path: Path,
    seed: int,
) -> dict[str, Any]:
    """Execute Part 1 inside a clean child process whose BLAS/OMP env vars are already 1."""
    import gc
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(int(seed))

    from guandan.engine.moves import Moves

    from DanKS_v4.core.canonical import deduplicate_legal_actions, infer_action_rank
    from DanKS_v4.core.features import (
        cards_to_count_vec,
        encode_actions_vectorized,
        encode_public_state,
    )
    from DanKS_v4.core.schema import (
        ACTION_DIM,
        CARD_DIM,
        CARD_TO_IDX,
        HISTORY_DIM,
        HISTORY_LEN,
        STATE_DIM,
        card_to_engine,
        kind_to_engine,
    )
    from DanKS_v4.data.loader import iter_canonical_games
    from DanKS_v4.model.network import DanKSv4Net, ModelConfig

    thread_info = {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
    }
    if thread_info["OMP_NUM_THREADS"] != "1" or thread_info["torch_num_threads"] != 1:
        raise RuntimeError(f"Single-thread enforcement failed: {thread_info!r}")

    model = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()
    pcounts = model.parameter_counts()
    c2i = CARD_TO_IDX

    gc_events: list[tuple[int, float]] = []
    gc_t0 = [0.0]

    def _gc_cb(phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            gc_t0[0] = time.perf_counter()
        else:
            gc_events.append((int(info.get("generation", -1)), (time.perf_counter() - gc_t0[0]) * 1000.0))

    def _replay_game(g: dict[str, Any], *, record: bool, max_turns: int | None = None) -> None:
        lvl = str(g["level"])
        wild_lbl = f"H{lvl}"
        hands = [list(h) for h in g["initial_hands"]]
        rem_counts = [27, 27, 27, 27]
        played_by_seat_54 = np.zeros((4, CARD_DIM), dtype=np.float32)
        history_events: list[dict[str, Any]] = []

        last_play_eng: list[object] | None = None
        last_kind_canon: str | None = None
        last_rank_canon: str | None = None
        last_cards_canon: list[str] = []
        last_player_abs: int | None = None

        for turn_i, act in enumerate(g["actions"]):
            if max_turns is not None and turn_i >= max_turns:
                break
            p = int(act["player"])
            is_free_lead = bool(act["free_lead_before"])
            if is_free_lead:
                last_play_eng = None
                last_kind_canon = None
                last_rank_canon = None
                last_cards_canon = []
                last_player_abs = None

            pub_counts_rel = [rem_counts[(p + off) % 4] for off in range(4)]
            played_rel_4 = played_by_seat_54[[(p + off) % 4 for off in range(4)]]
            last_player_rel = None if last_player_abs is None else (last_player_abs - p) % 4
            cur_kind_in = "Lead" if is_free_lead else last_kind_canon
            cur_rank_in = None if is_free_lead else last_rank_canon
            cur_size_in = 0 if is_free_lead else len(last_cards_canon)
            cur_cards_in = None if is_free_lead else last_cards_canon

            # ---- Timed Full-Operator End-to-End Turn ----
            gc_idx_before = len(gc_events)
            t0 = time.perf_counter()

            # Stage 1: Moves legal action generation
            eng_hand = [card_to_engine(c) for c in hands[p]]
            hearts = eng_hand.count(wild_lbl)
            mv = Moves()
            if last_play_eng is None:
                mv.parse_first_action(eng_hand, hearts, lvl)
            else:
                mv.parse_second_action(eng_hand, hearts, lvl, last_play_eng, None, None)
            t1 = time.perf_counter()

            # Stage 2: Window-level flush-preserving deduplication
            canon_actions = deduplicate_legal_actions(hands[p], lvl, mv)
            t2 = time.perf_counter()

            # Stage 3: Public state + history + vectorized action feature encoding
            hand_54 = cards_to_count_vec(hands[p], dtype=np.float32)
            state_vec, hist_mat = encode_public_state(
                p,
                lvl,
                hand_54,
                pub_counts_rel,
                played_rel_4,
                cur_kind_in,
                cur_rank_in,
                cur_size_in,
                cur_cards_in,
                last_player_rel,
                history_events,
            )
            act_mat = encode_actions_vectorized(
                hand_54,
                lvl,
                canon_actions,
                pub_counts_rel,
                cur_kind_in,
            )
            t3 = time.perf_counter()

            # Stage 4: Deployable DanKSv4Net act_single_step (with N == 1 hard short-circuit)
            with torch.inference_mode():
                res = model.act_single_step(
                    state_vec,
                    hist_mat,
                    act_mat,
                    temperature=0.0,
                    compute_v_pub_if_singleton=False,
                )
            t4 = time.perf_counter()

            if record:
                turn_gc_ms = sum(dt for _, dt in gc_events[gc_idx_before:])
                moves_ms = (t1 - t0) * 1000.0
                dedup_ms = (t2 - t1) * 1000.0
                encode_ms = (t3 - t2) * 1000.0
                nn_ms = (t4 - t3) * 1000.0
                total_ms = (t4 - t0) * 1000.0
                no_gc_ms = max(0.0, total_ms - turn_gc_ms)
                raw_n = len(mv.action_list)
                ded_n = len(canon_actions)

                all_total.append(total_ms)
                all_no_gc.append(no_gc_ms)
                all_moves.append(moves_ms)
                all_dedup.append(dedup_ms)
                all_encode.append(encode_ms)
                all_nn.append(nn_ms)
                all_raw_ns.append(raw_n)
                all_ded_ns.append(ded_n)

                if res.skipped_nn:
                    nonlocal_counters["skipped_nn"] += 1
                else:
                    nonlocal_counters["eval_nn"] += 1

                if is_free_lead:
                    lead_total.append(total_ms)
                    lead_no_gc.append(no_gc_ms)
                    lead_moves.append(moves_ms)
                    lead_dedup.append(dedup_ms)
                    lead_encode.append(encode_ms)
                    lead_nn.append(nn_ms)
                    lead_raw_ns.append(raw_n)
                    lead_ded_ns.append(ded_n)
                else:
                    follow_total.append(total_ms)
                    follow_moves.append(moves_ms)
                    follow_dedup.append(dedup_ms)
                    follow_encode.append(encode_ms)
                    follow_nn.append(nn_ms)

                if total_ms > extreme_turn["total_ms"]:
                    extreme_turn.update(
                        {
                            "total_ms": round(total_ms, 4),
                            "gc_ms": round(turn_gc_ms, 4),
                            "no_gc_ms": round(no_gc_ms, 4),
                            "moves_ms": round(moves_ms, 4),
                            "dedup_ms": round(dedup_ms, 4),
                            "encode_ms": round(encode_ms, 4),
                            "nn_ms": round(nn_ms, 4),
                            "is_free_lead": is_free_lead,
                            "raw_n": raw_n,
                            "ded_n": ded_n,
                            "hand_size": len(hands[p]),
                            "level": lvl,
                        }
                    )

            # Advance replay state using the recorded real game action
            if act["kind"] == "pass":
                history_events.append(
                    {
                        "pos": p,
                        "kind": "PASS",
                        "rank": "PASS",
                        "cards": [],
                        "is_free_lead": False,
                    }
                )
            else:
                cname = str(act["combo_name"])
                cards = list(act["cards"])
                inferred_r = infer_action_rank(cname, cards, lvl)
                ek = kind_to_engine(cname)
                ec = [card_to_engine(c) for c in cards]
                cc = Counter(ec)
                eng_hits = [a for a in mv.action_list if a[0] == ek and Counter(a[2]) == cc]
                if not eng_hits:
                    raise RuntimeError(f"Moves missing recorded play {(cname, cards, lvl)}")
                last_play_eng = eng_hits[0]
                last_kind_canon = cname
                last_rank_canon = inferred_r
                last_cards_canon = cards
                last_player_abs = p

                for c in cards:
                    hands[p].remove(c)
                    played_by_seat_54[p, c2i[c]] += 1.0
                rem_counts[p] -= len(cards)
                history_events.append(
                    {
                        "pos": p,
                        "kind": cname,
                        "rank": inferred_r,
                        "cards": cards,
                        "is_free_lead": is_free_lead,
                    }
                )

    all_total: list[float] = []
    all_no_gc: list[float] = []
    all_moves: list[float] = []
    all_dedup: list[float] = []
    all_encode: list[float] = []
    all_nn: list[float] = []
    all_raw_ns: list[int] = []
    all_ded_ns: list[int] = []

    lead_total: list[float] = []
    lead_no_gc: list[float] = []
    lead_moves: list[float] = []
    lead_dedup: list[float] = []
    lead_encode: list[float] = []
    lead_nn: list[float] = []
    lead_raw_ns: list[int] = []
    lead_ded_ns: list[int] = []

    follow_total: list[float] = []
    follow_moves: list[float] = []
    follow_dedup: list[float] = []
    follow_encode: list[float] = []
    follow_nn: list[float] = []

    nonlocal_counters = {"skipped_nn": 0, "eval_nn": 0}
    extreme_turn: dict[str, Any] = {"total_ms": -1.0}

    # Warmup PyTorch/MKL kernels before streaming real games
    warm_s = np.zeros((STATE_DIM,), dtype=np.float32)
    warm_h = np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    warm_a = np.zeros((32, ACTION_DIM), dtype=np.float32)
    with torch.inference_mode():
        for _ in range(15):
            model.act_single_step(warm_s, warm_h, warm_a, temperature=0.0)
    # Standard production serving hygiene: freeze static torch/numpy module & model objects
    # out of Gen-2 cyclic GC scans to eliminate ~50 ms stop-the-world pauses during inference.
    gc.collect()
    gc.freeze()
    gc_frozen = True
    gc_events.clear()
    gc.callbacks.append(_gc_cb)

    games_replayed = 0
    t_bench0 = time.perf_counter()
    try:
        for g in itertools.islice(
            iter_canonical_games(train_jsonl, allow_blind=False, manifest_path=manifest_path),
            int(num_games),
        ):
            _replay_game(g, record=True)
            games_replayed += 1
    finally:
        if _gc_cb in gc.callbacks:
            gc.callbacks.remove(_gc_cb)
    bench_wall_s = time.perf_counter() - t_bench0
    if games_replayed != int(num_games):
        raise RuntimeError(f"Expected {num_games} games from {train_jsonl}, loaded {games_replayed}")

    all_s = _latency_summary(all_total)
    all_no_gc_s = _latency_summary(all_no_gc)
    lead_s = _latency_summary(lead_total)
    lead_no_gc_s = _latency_summary(lead_no_gc)
    follow_s = _latency_summary(follow_total)
    gen2_pauses = [round(dt, 2) for gen, dt in gc_events if gen == 2]

    total_turns = len(all_total)
    skipped = nonlocal_counters["skipped_nn"]

    gates_results = {
        "all_avg_lt_8ms": {
            "measured_ms": all_s["avg"],
            "limit_ms": CPU_LATENCY_GATES_MS["all_avg"],
            "passed": bool(all_s["avg"] < CPU_LATENCY_GATES_MS["all_avg"]),
        },
        "all_p95_lt_18ms": {
            "measured_ms": all_s["p95"],
            "limit_ms": CPU_LATENCY_GATES_MS["all_p95"],
            "passed": bool(all_s["p95"] < CPU_LATENCY_GATES_MS["all_p95"]),
        },
        "lead_p99_lt_35ms": {
            "measured_ms": lead_s["p99"],
            "limit_ms": CPU_LATENCY_GATES_MS["lead_p99"],
            "passed": bool(lead_s["p99"] < CPU_LATENCY_GATES_MS["lead_p99"]),
        },
        "extreme_max_lt_90ms": {
            "measured_ms": all_s["max"],
            "limit_ms": CPU_LATENCY_GATES_MS["extreme_max"],
            "passed": bool(all_s["max"] < CPU_LATENCY_GATES_MS["extreme_max"]),
        },
    }

    return {
        "dataset": str(train_jsonl.name),
        "num_games": int(num_games),
        "total_turns": int(total_turns),
        "lead_turns": int(len(lead_total)),
        "follow_turns": int(len(follow_total)),
        "bench_wall_s": round(float(bench_wall_s), 3),
        "thread_config": thread_info,
        "deploy_model_params": int(pcounts["deploy_total"]),
        "n1_short_circuit": {
            "skipped_turns": int(skipped),
            "nn_evaluated_turns": int(nonlocal_counters["eval_nn"]),
            "skipped_pct": round(100.0 * skipped / max(1, total_turns), 2),
        },
        "action_space_stats": {
            "all_raw_n": _count_summary(all_raw_ns),
            "all_dedup_n": _count_summary(all_ded_ns),
            "lead_raw_n": _count_summary(lead_raw_ns),
            "lead_dedup_n": _count_summary(lead_ded_ns),
        },
        "all_turns_ms": {
            "total": all_s,
            "total_no_gc": all_no_gc_s,
            "stages": {
                "moves": _latency_summary(all_moves),
                "dedup": _latency_summary(all_dedup),
                "encode": _latency_summary(all_encode),
                "nn": _latency_summary(all_nn),
            },
        },
        "lead_turns_ms": {
            "total": lead_s,
            "total_no_gc": lead_no_gc_s,
            "stages": {
                "moves": _latency_summary(lead_moves),
                "dedup": _latency_summary(lead_dedup),
                "encode": _latency_summary(lead_encode),
                "nn": _latency_summary(lead_nn),
            },
        },
        "follow_turns_ms": {
            "total": follow_s,
            "stages": {
                "moves": _latency_summary(follow_moves),
                "dedup": _latency_summary(follow_dedup),
                "encode": _latency_summary(follow_encode),
                "nn": _latency_summary(follow_nn),
            },
        },
        "gc_frozen": bool(gc_frozen),
        "gc_diagnostics": {
            "gc_frozen": bool(gc_frozen),
            "total_gc_events": len(gc_events),
            "gen2_pause_count": len(gen2_pauses),
            "gen2_pauses_ms": gen2_pauses,
        },
        "extreme_turn": extreme_turn,
        "gates": gates_results,
        "all_gates_passed": bool(all(g["passed"] for g in gates_results.values())),
    }


def run_part1_single_thread_cpu_benchmark(
    *,
    num_games: int = 100,
    train_jsonl: Path = TRAIN_JSONL,
    manifest_path: Path = MANIFEST_PATH,
    seed: int = 2026,
) -> dict[str, Any]:
    """Spawn a fresh single-thread child Python process so OMP/MKL/OpenBLAS=1 apply pre-import."""
    with tempfile.TemporaryDirectory(prefix="danks_v4_part1_") as tmpdir:
        out_json = Path(tmpdir) / "part1_result.json"
        child_env = os.environ.copy()
        for k in _SINGLE_THREAD_ENV_KEYS:
            child_env[k] = "1"
        cmd = [
            sys.executable,
            str(_THIS_FILE),
            "--part1-child",
            "--num-games",
            str(int(num_games)),
            "--train-jsonl",
            str(train_jsonl),
            "--manifest-path",
            str(manifest_path),
            "--seed",
            str(int(seed)),
            "--part1-out",
            str(out_json),
        ]
        proc = subprocess.run(cmd, env=child_env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Part 1 single-thread child failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        return json.loads(out_json.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Part 2: Multi-Worker Rollout Topology Shootout (GPU SHM Server vs CPU Workers)
# ---------------------------------------------------------------------------


def _shootout_gpu_worker_main(
    worker_cfg: Any,
    game_seeds: list[int],
    temperature: float,
    start_barrier: Any,
    result_queue: Any,
) -> None:
    """Spawned CPU env worker querying the central GPU SHMInferenceServer."""
    import torch

    torch.set_num_threads(1)

    from DanKS_v4.core.schema import ACTION_DIM, HISTORY_DIM, HISTORY_LEN, STATE_DIM
    from DanKS_v4.rl.shm_inference_server import SHMInferenceClient

    env = V4LightweightGuandanEnv()
    seat_models = ("v4_current", "v4_pool_0", "v4_current", "v4_pool_0")

    with SHMInferenceClient.from_config(worker_cfg) as client:
        # 1 warmup call per model to trigger CUDA kernel / cuDNN GRU compilation pre-barrier.
        dummy_s = np.zeros((STATE_DIM,), dtype=np.float32)
        dummy_h = np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
        dummy_a = np.zeros((4, ACTION_DIM), dtype=np.float32)
        client.infer("v4_current", dummy_s, dummy_h, dummy_a, temperature=temperature)
        client.infer("v4_pool_0", dummy_s, dummy_h, dummy_a, temperature=temperature)

        start_barrier.wait(timeout=60.0)

        def _select(
            seat: int,
            state_vec: np.ndarray,
            hist_mat: np.ndarray,
            act_mat: np.ndarray,
        ) -> tuple[int, bool]:
            res = client.infer(
                seat_models[seat],
                state_vec,
                hist_mat,
                act_mat,
                temperature=temperature,
                need_v_pub=False,
            )
            return res.chosen_idx, res.skipped_nn

        total_steps = 0
        nn_steps = 0
        sc_steps = 0
        max_n = 0
        games_done = 0
        for gseed in game_seeds:
            ep = env.run_episode(seed=gseed, select_action_fn=_select)
            games_done += 1
            total_steps += ep.steps
            nn_steps += ep.nn_steps
            sc_steps += ep.short_circuit_steps
            if ep.max_dedup_n > max_n:
                max_n = ep.max_dedup_n

        result_queue.put(
            {
                "worker_id": int(worker_cfg.worker_id),
                "games": games_done,
                "steps": total_steps,
                "nn_steps": nn_steps,
                "short_circuit_steps": sc_steps,
                "max_dedup_n": max_n,
                "overflow_count": int(client.overflow_count),
            }
        )


def _shootout_cpu_worker_main(
    worker_id: int,
    ckpt_paths: dict[str, str],
    game_seeds: list[int],
    temperature: float,
    worker_torch_seed: int,
    start_barrier: Any,
    result_queue: Any,
) -> None:
    """Spawned independent single-core CPU worker (OMP_NUM_THREADS=1, local DanKSv4Net)."""
    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.manual_seed(int(worker_torch_seed))

    from DanKS_v4.core.schema import ACTION_DIM, HISTORY_DIM, HISTORY_LEN, STATE_DIM
    from DanKS_v4.model.network import load_deploy_checkpoint

    models: dict[str, Any] = {}
    for name, path in ckpt_paths.items():
        net, _ = load_deploy_checkpoint(path, map_location="cpu")
        net.eval()
        models[name] = net

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(worker_torch_seed))

    # Warmup pre-barrier
    dummy_s = np.zeros((STATE_DIM,), dtype=np.float32)
    dummy_h = np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    dummy_a = np.zeros((4, ACTION_DIM), dtype=np.float32)
    models["v4_current"].act_single_step(dummy_s, dummy_h, dummy_a, temperature=temperature, generator=gen)
    models["v4_pool_0"].act_single_step(dummy_s, dummy_h, dummy_a, temperature=temperature, generator=gen)

    start_barrier.wait(timeout=60.0)

    env = V4LightweightGuandanEnv()
    seat_models = ("v4_current", "v4_pool_0", "v4_current", "v4_pool_0")

    def _select(
        seat: int,
        state_vec: np.ndarray,
        hist_mat: np.ndarray,
        act_mat: np.ndarray,
    ) -> tuple[int, bool]:
        with torch.inference_mode():
            res = models[seat_models[seat]].act_single_step(
                state_vec,
                hist_mat,
                act_mat,
                temperature=temperature,
                compute_v_pub_if_singleton=False,
                generator=gen,
            )
        return res.chosen_idx, res.skipped_nn

    total_steps = 0
    nn_steps = 0
    sc_steps = 0
    max_n = 0
    games_done = 0
    for gseed in game_seeds:
        ep = env.run_episode(seed=gseed, select_action_fn=_select)
        games_done += 1
        total_steps += ep.steps
        nn_steps += ep.nn_steps
        sc_steps += ep.short_circuit_steps
        if ep.max_dedup_n > max_n:
            max_n = ep.max_dedup_n

    result_queue.put(
        {
            "worker_id": int(worker_id),
            "games": games_done,
            "steps": total_steps,
            "nn_steps": nn_steps,
            "short_circuit_steps": sc_steps,
            "max_dedup_n": max_n,
            "torch_num_threads": int(torch.get_num_threads()),
        }
    )


def _partition_game_seeds(num_games: int, num_workers: int, base_seed: int) -> list[list[int]]:
    buckets: list[list[int]] = [[] for _ in range(num_workers)]
    for g_idx in range(num_games):
        buckets[g_idx % num_workers].append(int(base_seed + g_idx))
    return buckets


def _run_topology_a_gpu_shm(
    *,
    num_workers: int,
    num_games: int,
    ckpt_paths: dict[str, str],
    temperature: float,
    base_seed: int,
    max_shm_n: int = 1024,
    max_batch_wait_ms: float = 1.5,
    device: str = "auto",
) -> dict[str, Any]:
    from DanKS_v4.rl.shm_inference_server import SHMInferenceServer

    ctx = mp.get_context("spawn")
    seed_buckets = _partition_game_seeds(num_games, num_workers, base_seed)
    t_total0 = time.perf_counter()

    with _temporary_single_thread_env():
        with SHMInferenceServer(
            ckpt_paths,
            num_workers=num_workers,
            max_shm_n=max_shm_n,
            device=device,
            max_batch_wait_ms=max_batch_wait_ms,
            batch_trigger=num_workers,
            allow_tf32=False,
            seed=base_seed,
        ) as srv:
            barrier = ctx.Barrier(num_workers + 1)
            res_q = ctx.Queue()
            procs = []
            for w in range(num_workers):
                w_cfg = srv.get_worker_config(w)
                p = ctx.Process(
                    target=_shootout_gpu_worker_main,
                    args=(w_cfg, seed_buckets[w], float(temperature), barrier, res_q),
                    name=f"DanKSv4-GPUWorker-{w}",
                )
                p.start()
                procs.append(p)
            srv.close_local_worker_conns()

            t_wait0 = time.perf_counter()
            try:
                while True:
                    dead = [p for p in procs if not p.is_alive() or p.exitcode not in (None, 0)]
                    if dead:
                        raise RuntimeError(
                            f"GPU shootout worker died before barrier: "
                            f"{[(p.name, p.exitcode) for p in dead]}"
                        )
                    st = srv.get_stats()
                    if st["total_requests"] >= 2 * num_workers:
                        break
                    if time.perf_counter() - t_wait0 > 60.0:
                        raise TimeoutError("Timed out waiting for GPU shootout worker warmups")
                    time.sleep(0.01)

                dead = [p for p in procs if not p.is_alive() or p.exitcode not in (None, 0)]
                if dead:
                    raise RuntimeError(
                        f"GPU shootout worker died before barrier: "
                        f"{[(p.name, p.exitcode) for p in dead]}"
                    )
                srv.reset_stats()
                t_steady0 = time.perf_counter()
                startup_s = t_steady0 - t_total0
                barrier.wait(timeout=60.0)

                worker_rows = [res_q.get(timeout=300.0) for _ in range(num_workers)]
                for p in procs:
                    p.join(timeout=30.0)
                    if p.exitcode != 0:
                        raise RuntimeError(f"GPU worker {p.name} exited with code {p.exitcode}")
                t_steady1 = time.perf_counter()
                srv_stats = srv.get_stats()
            except BaseException:
                barrier.abort()
                for p in procs:
                    if p.is_alive():
                        p.terminate()
                for p in procs:
                    p.join(timeout=5.0)
                raise

    steady_s = t_steady1 - t_steady0
    total_s = t_steady1 - t_total0
    games_done = sum(r["games"] for r in worker_rows)
    total_steps = sum(r["steps"] for r in worker_rows)
    nn_steps = sum(r["nn_steps"] for r in worker_rows)
    sc_steps = sum(r["short_circuit_steps"] for r in worker_rows)
    max_n = max(r["max_dedup_n"] for r in worker_rows)

    return {
        "topology": "gpu_shm_server",
        "num_workers": int(num_workers),
        "device": srv_stats["device"],
        "games_completed": int(games_done),
        "total_steps": int(total_steps),
        "nn_steps": int(nn_steps),
        "short_circuit_steps": int(sc_steps),
        "short_circuit_pct": round(100.0 * sc_steps / max(1, total_steps), 2),
        "max_dedup_n_seen": int(max_n),
        "startup_s": round(float(startup_s), 3),
        "steady_wall_s": round(float(steady_s), 3),
        "total_wall_s": round(float(total_s), 3),
        "games_per_hour": round(float(games_done) / max(1e-9, steady_s) * 3600.0, 1),
        "steps_per_sec": round(float(total_steps) / max(1e-9, steady_s), 1),
        "nn_steps_per_sec": round(float(nn_steps) / max(1e-9, steady_s), 1),
        "server_stats": {
            "total_requests": int(srv_stats["total_requests"]),
            "total_batches": int(srv_stats["total_batches"]),
            "total_model_dispatches": int(srv_stats["total_model_dispatches"]),
            "mean_batch_size": round(float(srv_stats["mean_batch_size"]), 3),
            "mean_overall_batch_size": round(float(srv_stats.get("mean_overall_batch_size", 0.0)), 3),
            "max_batch_size": int(srv_stats["max_batch_size"]),
            "overflow_requests": int(srv_stats["overflow_requests"]),
            "peak_overflow_n": int(srv_stats["peak_overflow_n"]),
            "per_model_requests": srv_stats["per_model_requests"],
            "server_forward_time_s": round(float(srv_stats["server_forward_time_s"]), 4),
            "server_batch_prep_time_s": round(float(srv_stats["server_batch_prep_time_s"]), 4),
            "gpu_busy_pct": round(
                100.0 * float(srv_stats["server_forward_time_s"]) / max(1e-9, steady_s), 2
            ),
        },
    }


def _run_topology_b_cpu_workers(
    *,
    num_workers: int,
    num_games: int,
    ckpt_paths: dict[str, str],
    temperature: float,
    base_seed: int,
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    seed_buckets = _partition_game_seeds(num_games, num_workers, base_seed)
    t_total0 = time.perf_counter()

    with _temporary_single_thread_env():
        barrier = ctx.Barrier(num_workers + 1)
        res_q = ctx.Queue()
        procs = []
        for w in range(num_workers):
            p = ctx.Process(
                target=_shootout_cpu_worker_main,
                args=(
                    w,
                    ckpt_paths,
                    seed_buckets[w],
                    float(temperature),
                    int(base_seed + 10000 + w),
                    barrier,
                    res_q,
                ),
                name=f"DanKSv4-CPUWorker-{w}",
            )
            p.start()
            procs.append(p)

        try:
            t_wait0 = time.perf_counter()
            while barrier.n_waiting < num_workers:
                dead = [p for p in procs if not p.is_alive() or p.exitcode not in (None, 0)]
                if dead:
                    raise RuntimeError(
                        f"CPU shootout worker died before barrier: "
                        f"{[(p.name, p.exitcode) for p in dead]}"
                    )
                if time.perf_counter() - t_wait0 > 60.0:
                    raise TimeoutError("Timed out waiting for CPU shootout worker warmups")
                time.sleep(0.01)

            dead = [p for p in procs if not p.is_alive() or p.exitcode not in (None, 0)]
            if dead:
                raise RuntimeError(
                    f"CPU shootout worker died before barrier: "
                    f"{[(p.name, p.exitcode) for p in dead]}"
                )
            barrier.wait(timeout=60.0)
            t_steady0 = time.perf_counter()
            startup_s = t_steady0 - t_total0

            worker_rows = [res_q.get(timeout=300.0) for _ in range(num_workers)]
            for p in procs:
                p.join(timeout=30.0)
                if p.exitcode != 0:
                    raise RuntimeError(f"CPU worker {p.name} exited with code {p.exitcode}")
            t_steady1 = time.perf_counter()
        except BaseException:
            barrier.abort()
            for p in procs:
                if p.is_alive():
                    p.terminate()
            for p in procs:
                p.join(timeout=5.0)
            raise

    steady_s = t_steady1 - t_steady0
    total_s = t_steady1 - t_total0
    games_done = sum(r["games"] for r in worker_rows)
    total_steps = sum(r["steps"] for r in worker_rows)
    nn_steps = sum(r["nn_steps"] for r in worker_rows)
    sc_steps = sum(r["short_circuit_steps"] for r in worker_rows)
    max_n = max(r["max_dedup_n"] for r in worker_rows)

    return {
        "topology": "single_core_cpu_workers",
        "num_workers": int(num_workers),
        "device": "cpu (OMP_NUM_THREADS=1)",
        "verified_worker_torch_threads": [int(r["torch_num_threads"]) for r in worker_rows],
        "games_completed": int(games_done),
        "total_steps": int(total_steps),
        "nn_steps": int(nn_steps),
        "short_circuit_steps": int(sc_steps),
        "short_circuit_pct": round(100.0 * sc_steps / max(1, total_steps), 2),
        "max_dedup_n_seen": int(max_n),
        "startup_s": round(float(startup_s), 3),
        "steady_wall_s": round(float(steady_s), 3),
        "total_wall_s": round(float(total_s), 3),
        "games_per_hour": round(float(games_done) / max(1e-9, steady_s) * 3600.0, 1),
        "steps_per_sec": round(float(total_steps) / max(1e-9, steady_s), 1),
        "nn_steps_per_sec": round(float(nn_steps) / max(1e-9, steady_s), 1),
    }


def run_part2_topology_shootout(
    *,
    worker_counts: tuple[int, ...] = (4, 8),
    num_games: int = 80,
    temperature: float = 1.0,
    base_seed: int = 202604,
    max_shm_n: int = 1024,
    max_batch_wait_ms: float = 1.5,
) -> dict[str, Any]:
    """Run Topology A (CUDA GPU SHMInferenceServer) vs Topology B (single-core CPU workers)."""
    import torch

    from DanKS_v4.model.network import DanKSv4Net, ModelConfig

    gpu_available = bool(torch.cuda.is_available())
    gpu_name = str(torch.cuda.get_device_name(0)) if gpu_available else None

    with tempfile.TemporaryDirectory(prefix="danks_v4_shootout_") as tmpdir:
        tmp_path = Path(tmpdir)
        torch.manual_seed(int(base_seed))
        net_cur = DanKSv4Net(ModelConfig(), deploy_only=True).eval()
        torch.manual_seed(int(base_seed + 1))
        net_pool = DanKSv4Net(ModelConfig(), deploy_only=True).eval()

        ckpt_cur = tmp_path / "v4_current.pt"
        ckpt_pool = tmp_path / "v4_pool_0.pt"
        net_cur.export_deploy_checkpoint(ckpt_cur, metadata={"role": "v4_current"})
        net_pool.export_deploy_checkpoint(ckpt_pool, metadata={"role": "v4_pool_0"})
        ckpt_paths = {"v4_current": str(ckpt_cur), "v4_pool_0": str(ckpt_pool)}

        runs: dict[str, dict[str, Any]] = {}
        for w in worker_counts:
            topo_a = _run_topology_a_gpu_shm(
                num_workers=int(w),
                num_games=int(num_games),
                ckpt_paths=ckpt_paths,
                temperature=float(temperature),
                base_seed=int(base_seed),
                max_shm_n=int(max_shm_n),
                max_batch_wait_ms=float(max_batch_wait_ms),
                device="cuda" if gpu_available else "cpu",
            )
            topo_b = _run_topology_b_cpu_workers(
                num_workers=int(w),
                num_games=int(num_games),
                ckpt_paths=ckpt_paths,
                temperature=float(temperature),
                base_seed=int(base_seed),
            )
            ratio = float(topo_a["games_per_hour"]) / max(1e-9, float(topo_b["games_per_hour"]))
            runs[f"w{w}"] = {
                "num_workers": int(w),
                "topology_a_gpu_shm": topo_a,
                "topology_b_cpu_workers": topo_b,
                "gpu_vs_cpu_games_per_hour_ratio": round(ratio, 3),
                "winner": "topology_a_gpu_shm" if ratio >= 1.0 else "topology_b_cpu_workers",
            }

    # GPU batch-scaling probe (B in {1, 4, 8, 16, 32, 64}, N=30) to quantify exact batching crossover.
    gpu_batch_scaling_n30: list[dict[str, Any]] = []
    if gpu_available:
        from DanKS_v4.core.schema import ACTION_DIM, HISTORY_DIM, HISTORY_LEN, STATE_DIM
        from DanKS_v4.rl.csr_ops import segment_sample

        dev = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        probe_net = DanKSv4Net(ModelConfig(), deploy_only=True).to(dev).eval()
        probe_rng = torch.Generator(device="cpu").manual_seed(int(base_seed))
        n_act = 30
        with torch.inference_mode():
            for bs in (1, 4, 8, 16, 32, 64):
                s_t = torch.randn((bs, STATE_DIM), device=dev, dtype=torch.float32)
                h_t = torch.randn((bs, HISTORY_LEN, HISTORY_DIM), device=dev, dtype=torch.float32)
                a_t = torch.randn((bs * n_act, ACTION_DIM), device=dev, dtype=torch.float32)
                off_cpu = torch.arange(0, (bs + 1) * n_act, n_act, dtype=torch.int64)
                off_dev = off_cpu.to(dev)
                for _ in range(5):
                    out = probe_net.forward_public(s_t, h_t, a_t, off_dev, return_belief=False)
                    segment_sample(out.flat_logits.cpu(), off_cpu, temperature=1.0, generator=probe_rng)
                torch.cuda.synchronize(dev)
                iters = 60
                t0 = time.perf_counter()
                for _ in range(iters):
                    out = probe_net.forward_public(s_t, h_t, a_t, off_dev, return_belief=False)
                    lg_c = out.flat_logits.cpu()
                    _ = out.v_pub.cpu()
                    segment_sample(lg_c, off_cpu, temperature=1.0, generator=probe_rng)
                torch.cuda.synchronize(dev)
                ms_batch = (time.perf_counter() - t0) / iters * 1000.0
                gpu_batch_scaling_n30.append(
                    {
                        "batch_size": bs,
                        "actions_per_step": n_act,
                        "ms_per_batch": round(ms_batch, 3),
                        "ms_per_item": round(ms_batch / bs, 4),
                        "nn_steps_per_sec": round(bs / (ms_batch / 1000.0), 1),
                    }
                )
        del probe_net
        torch.cuda.empty_cache()

    # Generate clear data-driven recommendation for Phase 2.5 / Phase 3 Colab L4/T4
    primary_key = f"w{max(worker_counts)}"
    primary = runs[primary_key]
    a_gph = primary["topology_a_gpu_shm"]["games_per_hour"]
    b_gph = primary["topology_b_cpu_workers"]["games_per_hour"]
    ratio = primary["gpu_vs_cpu_games_per_hour_ratio"]
    mean_bs = primary["topology_a_gpu_shm"]["server_stats"]["mean_batch_size"]
    gpu_busy = primary["topology_a_gpu_shm"]["server_stats"]["gpu_busy_pct"]
    b32_sps = next((r["nn_steps_per_sec"] for r in gpu_batch_scaling_n30 if r["batch_size"] == 32), None)

    if ratio >= 1.05:
        recommendation = (
            f"Use Topology A (Zero-Copy GPU SHMInferenceServer) for Phase 2.5/3 RL rollouts on Colab L4/T4: "
            f"at W={max(worker_counts)}, GPU SHM achieved {a_gph:.0f} games/hr vs {b_gph:.0f} games/hr CPU "
            f"({ratio:.2f}x faster, mean GPU batch={mean_bs:.2f}, GPU busy={gpu_busy:.1f}%), leaving ample "
            f"GPU headroom to scale to 12-16 env workers on Colab L4 while keeping zero-copy weight hot-reload."
        )
    else:
        scale_note = (
            f" GPU batch scaling confirms fixed eager kernel-launch overhead dominates at small batch "
            f"(B=32 reaches {b32_sps:.0f} NN steps/s vs ~{primary['topology_b_cpu_workers']['nn_steps_per_sec']:.0f} "
            f"NN steps/s across {max(worker_counts)} CPU cores)."
            if b32_sps is not None
            else ""
        )
        recommendation = (
            f"For synchronous 1-env/worker across 2 models at W={max(worker_counts)} on local Windows "
            f"({gpu_name or 'CPU'}), Topology B (single-core OMP=1 CPU workers: {b_gph:.0f} games/hr) beat "
            f"Topology A (GPU SHM: {a_gph:.0f} games/hr, {ratio:.2f}x, mean GPU batch={mean_bs:.2f}, "
            f"GPU busy={gpu_busy:.1f}%) because WDDM eager launch latency (~5-6 ms/dispatch) is under-amortized "
            f"at B~{mean_bs:.1f}.{scale_note} Recommendation for Phase 2.5/3 Colab L4/T4: "
            f"use single-core CPU workers when running <=8 synchronous 1-env workers (or on 12+ vCPU hosts), "
            f"and switch to Topology A (GPU SHMInferenceServer) with multi-env-per-worker (e.g. 4 envs/worker "
            f"-> effective B=16-32) or >=16 workers on Linux Colab L4 (no WDDM overhead + instant SHM hot weight reload)."
        )

    return {
        "games_per_topology": int(num_games),
        "temperature": float(temperature),
        "max_shm_n": int(max_shm_n),
        "max_batch_wait_ms": float(max_batch_wait_ms),
        "models_per_table": ["v4_current (seats 0,2)", "v4_pool_0 (seats 1,3)"],
        "gpu_available": gpu_available,
        "gpu_name": gpu_name,
        "gpu_batch_scaling_n30": gpu_batch_scaling_n30,
        "runs": runs,
        "recommendation": recommendation,
    }


def run_all_benchmarks(
    *,
    part1_num_games: int = 100,
    part2_worker_counts: tuple[int, ...] = (4, 8),
    part2_num_games: int = 80,
    output_path: Path = DEFAULT_BENCHMARK_JSON,
) -> dict[str, Any]:
    import torch

    part1 = run_part1_single_thread_cpu_benchmark(num_games=part1_num_games)
    part2 = run_part2_topology_shootout(
        worker_counts=part2_worker_counts,
        num_games=part2_num_games,
    )

    payload: dict[str, Any] = {
        "schema_version": "danks_v4_phase1_bench_v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "cpu_count": int(os.cpu_count() or 1),
            "torch_version": str(torch.__version__),
            "cuda_available": bool(torch.cuda.is_available()),
            "gpu_name": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None,
        },
        "part1_single_thread_cpu_latency": part1,
        "part2_topology_shootout": part2,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".phase1_bench.", suffix=".tmp", dir=str(output_path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return payload


def _print_summary(payload: dict[str, Any]) -> None:
    p1 = payload["part1_single_thread_cpu_latency"]
    p2 = payload["part2_topology_shootout"]

    print("\n=== Part 1: Single-Thread Full-Operator End-to-End CPU Latency (100 Tencent Games) ===")
    print(
        f"Turns: {p1['total_turns']} (Lead={p1['lead_turns']}, Follow={p1['follow_turns']}) | "
        f"N==1 skipped: {p1['n1_short_circuit']['skipped_turns']} ({p1['n1_short_circuit']['skipped_pct']}%) | "
        f"Params: {p1['deploy_model_params']:,} | OMP={p1['thread_config']['OMP_NUM_THREADS']}, "
        f"torch_threads={p1['thread_config']['torch_num_threads']}"
    )
    for label, sec in (
        ("ALL TURNS", p1["all_turns_ms"]),
        ("LEAD ONLY", p1["lead_turns_ms"]),
        ("FOLLOW ONLY", p1["follow_turns_ms"]),
    ):
        t = sec["total"]
        st = sec["stages"]
        print(
            f"  {label:11s} total(ms): avg={t['avg']:6.3f}  p50={t['p50']:6.3f}  "
            f"p95={t['p95']:6.3f}  p99={t['p99']:6.3f}  max={t['max']:6.3f}"
        )
        print(
            f"              avg breakdown: moves={st['moves']['avg']:.3f}  dedup={st['dedup']['avg']:.3f}  "
            f"encode={st['encode']['avg']:.3f}  nn={st['nn']['avg']:.3f}"
        )
    print(f"  v2.1 Hard Gates (all_passed={p1['all_gates_passed']}):")
    for gname, ginfo in p1["gates"].items():
        status = "PASS" if ginfo["passed"] else "FAIL"
        print(f"    [{status}] {gname}: {ginfo['measured_ms']:.3f} ms < {ginfo['limit_ms']:.1f} ms")

    print("\n=== Part 2: Multi-Worker 4-Seat Guandan Rollout Topology Shootout ===")
    for k, run in p2["runs"].items():
        a = run["topology_a_gpu_shm"]
        b = run["topology_b_cpu_workers"]
        st = a["server_stats"]
        print(f"  --- Workers = {run['num_workers']} ({a['games_completed']} complete 4-seat games each) ---")
        print(
            f"    Topology A (GPU SHM {a['device']}): "
            f"{a['games_per_hour']:8.1f} games/hr | {a['steps_per_sec']:7.1f} steps/s | "
            f"steady={a['steady_wall_s']:.2f}s | mean_bs={st['mean_batch_size']:.2f} "
            f"(max={st['max_batch_size']}) | overflows={st['overflow_requests']} "
            f"(peak_n={st['peak_overflow_n']}) | gpu_busy={st['gpu_busy_pct']:.1f}%"
        )
        print(
            f"    Topology B (CPU OMP=1 workers) : "
            f"{b['games_per_hour']:8.1f} games/hr | {b['steps_per_sec']:7.1f} steps/s | "
            f"steady={b['steady_wall_s']:.2f}s"
        )
        print(f"    Ratio (GPU SHM / CPU): {run['gpu_vs_cpu_games_per_hour_ratio']:.3f}x -> {run['winner']}")
    print(f"  Recommendation: {p2['recommendation']}\n")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DanKS v4 Phase 1 CPU Latency & GPU/CPU Topology Benchmark")
    parser.add_argument("--part1-child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--part1-out", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--num-games", type=int, default=100, help="Part 1 Tencent games count (default 100)")
    parser.add_argument("--train-jsonl", type=Path, default=TRAIN_JSONL)
    parser.add_argument("--manifest-path", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--shootout-games", type=int, default=80, help="Part 2 games per topology (default 80)")
    parser.add_argument(
        "--workers",
        type=str,
        default="4,8",
        help="Comma-separated worker counts for Part 2 shootout (default '4,8')",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=DEFAULT_BENCHMARK_JSON)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.part1_child:
        res = _run_part1_inside_single_thread_child(
            num_games=int(args.num_games),
            train_jsonl=args.train_jsonl,
            manifest_path=args.manifest_path,
            seed=int(args.seed),
        )
        if args.part1_out is None:
            print(json.dumps(res, indent=2))
        else:
            args.part1_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0

    worker_counts = tuple(int(x.strip()) for x in str(args.workers).split(",") if x.strip())
    payload = run_all_benchmarks(
        part1_num_games=int(args.num_games),
        part2_worker_counts=worker_counts,
        part2_num_games=int(args.shootout_games),
        output_path=args.output,
    )
    _print_summary(payload)
    print(f"Saved benchmark artifact to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
