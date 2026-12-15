"""Performance benchmark suite for DanKS v4 C++20 native engine (Gate 1 & Gate 2).

Usage examples:
  python versions/v4/DanKS_v4/bench/bench_native_v4.py --part envpool --games 5000 --threads 8
  python versions/v4/DanKS_v4/bench/bench_native_v4.py --part bc_extract --bc-games 100
  python versions/v4/DanKS_v4/bench/bench_native_v4.py --part all
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_V4_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4]
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guandan.engine.moves import Moves  # noqa: E402

from DanKS_v4.core import native_bridge  # noqa: E402
from DanKS_v4.core.canonical import (  # noqa: E402
    deduplicate_legal_actions,
    infer_action_rank,
)
from DanKS_v4.core.schema import (  # noqa: E402
    ACTION_DIM,
    ACTION_KIND_TO_IDX,
    ALL_RANK_TO_IDX,
    CARD_DIM,
    CARD_TO_IDX,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_PASS_IDX,
    LEVEL_TO_IDX,
    PASS_RANK_IDX,
    STATE_DIM,
    card_to_engine,
    kind_to_engine,
    normalize_card,
)
from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH, iter_canonical_games  # noqa: E402
from DanKS_v4.rl.csr_buffer import PARTNER_MODE_SELFPLAY, PARTNER_MODE_WILD  # noqa: E402
from DanKS_v4.rl.rollout_collector import (  # noqa: E402
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_HIST,
    REGIME_SP_PFSP,
    REGIME_WILD_FABLEDAN,
    REGIME_WILD_HCO,
)
from DanKS_v4.training.bc_dataset import extract_csr_shards  # noqa: E402

_DATA_DIR = _V4_ROOT / "data_clean"
_TENCENT_TRAIN_PATH = _DATA_DIR / "tencent_room_train.jsonl"
_KSCB_PATH = _DATA_DIR / "kscb_clean.jsonl.gz"

GATE1_TARGET_MEAN_MS: float = 0.06
GATE1_TARGET_LEAD_P99_MS: float = 0.40
GATE1_TARGET_LEAD27_MS: float = 1.20
GATE2_TARGET_STEPS_PER_SEC: float = 150_000.0


def _rank_to_engine(rank: str) -> str:
    if rank == "BJ":
        return "B"
    if rank == "RJ":
        return "R"
    return rank


def _build_envpool_specs(
    cpp: Any,
    num_games: int,
    *,
    include_fabledan: bool = True,
    record_trajectories: bool = True,
    base_seed: int = 20261208,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for i in range(num_games):
        m = i % 6
        if m in (0, 1, 2):
            v4_s = i % 4
            slots = [cpp.SLOT_V4_HCO_WINNER] * 4
            slots[v4_s] = cpp.SLOT_V4_CURRENT
            slots[(v4_s + 2) % 4] = cpp.SLOT_V4_HCO_AVG
            rec_mask = (1 << v4_s) if record_trajectories else 0
            specs.append(
                {
                    "episode_id": i,
                    "seed": base_seed + i,
                    "partner_mode": PARTNER_MODE_WILD,
                    "regime_id": REGIME_WILD_HCO,
                    "opponent_bucket": OPP_BUCKET_HCO_WINNER,
                    "is_vaccine": 0,
                    "record_seat_mask": rec_mask,
                    "seat_slot_id": slots,
                    "seat_temp": [1.0, 0.7, 0.7, 0.7],
                }
            )
        elif m == 3 and include_fabledan:
            v4_s = i % 4
            slots = [cpp.SLOT_FABLEDAN] * 4
            slots[v4_s] = cpp.SLOT_V4_CURRENT
            slots[(v4_s + 2) % 4] = cpp.SLOT_V4_HCO_AVG
            rec_mask = (1 << v4_s) if record_trajectories else 0
            specs.append(
                {
                    "episode_id": i,
                    "seed": base_seed + i,
                    "partner_mode": PARTNER_MODE_WILD,
                    "regime_id": REGIME_WILD_FABLEDAN,
                    "opponent_bucket": OPP_BUCKET_FABLEDAN,
                    "is_vaccine": 1,
                    "record_seat_mask": rec_mask,
                    "seat_slot_id": slots,
                    "seat_temp": [1.0, 0.08, 0.7, 0.08],
                }
            )
        else:
            pfsp_slot = cpp.SLOT_PFSP_0 + (i % 4)
            slots = [cpp.SLOT_V4_CURRENT, pfsp_slot, cpp.SLOT_V4_CURRENT, pfsp_slot]
            rec_mask = 0b0101 if record_trajectories else 0
            specs.append(
                {
                    "episode_id": i,
                    "seed": base_seed + i,
                    "partner_mode": PARTNER_MODE_SELFPLAY,
                    "regime_id": REGIME_SP_PFSP,
                    "opponent_bucket": OPP_BUCKET_PFSP_HIST,
                    "is_vaccine": 0,
                    "record_seat_mask": rec_mask,
                    "pfsp_entry_idx": i % 4,
                    "seat_slot_id": slots,
                    "seat_temp": [1.0, 0.85, 1.0, 0.85],
                }
            )
    return specs


def bench_envpool(
    *,
    num_games: int = 5000,
    num_envs: int = 256,
    num_threads: int = 8,
    min_batch: int = 64,
    max_wait_us: int = 150,
    include_fabledan: bool = True,
    record_trajectories: bool = True,
    drain_wave: int = 512,
) -> dict[str, Any]:
    """Measure pure C++ VectorizedEnvPool throughput (feature encoding + auto N==1 skip + RolloutStorage)."""
    cpp = native_bridge.require_native_module()
    eff_envs = min(num_envs, num_games)

    v4_state = np.empty((eff_envs, STATE_DIM), dtype=np.float32)
    v4_hist = np.empty((eff_envs, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    v4_actions = np.empty((65536, ACTION_DIM), dtype=np.float32)
    v4_offsets = np.empty((eff_envs + 1,), dtype=np.int64)
    fable_tokens = np.empty((eff_envs, 512), dtype=np.int32)
    fable_lens = np.empty((eff_envs,), dtype=np.int32)
    fable_feats = np.empty((32768, 80), dtype=np.float32)
    fable_offsets = np.empty((eff_envs + 1,), dtype=np.int64)
    fable_sem_keys = np.empty((32768,), dtype=np.int32)
    zeros_i32 = np.zeros((eff_envs,), dtype=np.int32)
    zeros_f32 = np.zeros((eff_envs,), dtype=np.float32)

    all_specs = _build_envpool_specs(
        cpp,
        num_games,
        include_fabledan=include_fabledan,
        record_trajectories=record_trajectories,
    )

    # Warmup 64 games outside timer
    warm_specs = _build_envpool_specs(cpp, min(64, num_games), include_fabledan=include_fabledan, record_trajectories=False, base_seed=999_000)
    with cpp.VectorizedEnvPool(num_envs=eff_envs, num_threads=num_threads, max_actions_per_batch=65536) as pool:
        pool.start_episodes(warm_specs)
        while True:
            req = pool.poll_next_bucket(
                v4_state, v4_hist, v4_actions, v4_offsets,
                fable_tokens, fable_lens, fable_feats, fable_offsets, fable_sem_keys,
                min_batch=min_batch, max_wait_us=max_wait_us,
            )
            if req.all_done:
                break
            pool.submit_actions(req.env_ids, zeros_i32[: req.batch_size], zeros_f32[: req.batch_size])
        pool.drain_completed_rollout()

        st_before = pool.get_stats()
        t0 = time.perf_counter()

        batches_v4 = 0
        batches_fable = 0
        cursor = 0
        while cursor < num_games:
            wave = all_specs[cursor : cursor + drain_wave]
            cursor += len(wave)
            pool.start_episodes(wave)
            while True:
                req = pool.poll_next_bucket(
                    v4_state, v4_hist, v4_actions, v4_offsets,
                    fable_tokens, fable_lens, fable_feats, fable_offsets, fable_sem_keys,
                    min_batch=min_batch, max_wait_us=max_wait_us,
                )
                if req.all_done:
                    break
                bsz = int(req.batch_size)
                if req.is_fabledan:
                    batches_fable += 1
                    chosen = zeros_i32[:bsz]
                else:
                    batches_v4 += 1
                    # Pick last canonical action (always non-PASS when N > 1) for realistic game lengths
                    chosen = (np.diff(v4_offsets[: bsz + 1]) - 1).astype(np.int32)
                pool.submit_actions(req.env_ids, chosen, zeros_f32[:bsz])
            packed, summaries = pool.drain_completed_rollout()
            assert len(summaries) == len(wave)
            del packed, summaries

        elapsed_s = time.perf_counter() - t0
        st_after = pool.get_stats()

    steps = int(st_after["total_steps_executed"]) - int(st_before["total_steps_executed"])
    n1_skips = int(st_after["total_n1_short_circuits"]) - int(st_before["total_n1_short_circuits"])
    infer_reqs = int(st_after["total_infer_requests"]) - int(st_before["total_infer_requests"])
    fable_reqs = int(st_after["total_fabledan_requests"]) - int(st_before["total_fabledan_requests"])
    steps_per_sec = float(steps) / max(elapsed_s, 1e-9)
    games_per_sec = float(num_games) / max(elapsed_s, 1e-9)

    return {
        "num_games": num_games,
        "num_envs": eff_envs,
        "num_threads": num_threads,
        "include_fabledan": include_fabledan,
        "record_trajectories": record_trajectories,
        "elapsed_s": elapsed_s,
        "steps": steps,
        "steps_per_sec": steps_per_sec,
        "games_per_sec": games_per_sec,
        "games_per_hour": games_per_sec * 3600.0,
        "n1_short_circuits": n1_skips,
        "n1_skip_ratio": float(n1_skips) / max(float(steps), 1.0),
        "infer_requests": infer_reqs,
        "fabledan_requests": fable_reqs,
        "avg_v4_batch": float(infer_reqs - fable_reqs) / max(float(batches_v4), 1.0),
        "avg_fable_batch": float(fable_reqs) / max(float(batches_fable), 1.0),
        "gate2_target_steps_per_sec": GATE2_TARGET_STEPS_PER_SEC,
        "gate2_pass": steps_per_sec >= GATE2_TARGET_STEPS_PER_SEC,
    }


def bench_bc_extract(*, bc_games: int = 50, num_workers: int = 4) -> dict[str, Any]:
    """Compare C++ vs pure-Python extract_csr_shards throughput on real Tencent games."""
    if not _TENCENT_TRAIN_PATH.is_file():
        return {"skipped": True, "reason": "tencent_room_train.jsonl not found"}

    with tempfile.TemporaryDirectory(prefix="danks_v4_bc_bench_") as tmp_dir:
        tmp = Path(tmp_dir)
        os.environ.pop("DANKS_V4_DISABLE_CPP", None)

        # Warmup C++
        extract_csr_shards(
            _TENCENT_TRAIN_PATH,
            tmp / "warm",
            seat_filter="human_seats",
            manifest_path=DEFAULT_MANIFEST_PATH,
            max_games=4,
            num_workers=1,
        )

        t0 = time.perf_counter()
        m_cpp_1 = extract_csr_shards(
            _TENCENT_TRAIN_PATH,
            tmp / "cpp_1w",
            seat_filter="human_seats",
            manifest_path=DEFAULT_MANIFEST_PATH,
            max_games=bc_games,
            num_workers=1,
        )
        t_cpp_1 = time.perf_counter() - t0

        t1 = time.perf_counter()
        m_cpp_nw = extract_csr_shards(
            _TENCENT_TRAIN_PATH,
            tmp / "cpp_nw",
            seat_filter="human_seats",
            manifest_path=DEFAULT_MANIFEST_PATH,
            max_games=bc_games,
            num_workers=num_workers,
        )
        t_cpp_nw = time.perf_counter() - t1

        os.environ["DANKS_V4_DISABLE_CPP"] = "1"
        try:
            t2 = time.perf_counter()
            m_py_1 = extract_csr_shards(
                _TENCENT_TRAIN_PATH,
                tmp / "py_1w",
                seat_filter="human_seats",
                manifest_path=DEFAULT_MANIFEST_PATH,
                max_games=bc_games,
                num_workers=1,
            )
            t_py_1 = time.perf_counter() - t2
        finally:
            os.environ.pop("DANKS_V4_DISABLE_CPP", None)

    assert m_cpp_1["total_steps"] == m_py_1["total_steps"] == m_cpp_nw["total_steps"]
    assert m_cpp_1["canonical_miss_count"] == 0
    return {
        "bc_games": bc_games,
        "total_steps": int(m_cpp_1["total_steps"]),
        "total_action_tokens": int(m_cpp_1["total_action_tokens"]),
        "py_1w_s": t_py_1,
        "cpp_1w_s": t_cpp_1,
        "cpp_nw_s": t_cpp_nw,
        "num_workers": num_workers,
        "speedup_1w": t_py_1 / max(t_cpp_1, 1e-9),
        "speedup_nw_vs_py1w": t_py_1 / max(t_cpp_nw, 1e-9),
    }


def bench_single_core(*, num_games: int = 500) -> dict[str, Any]:
    """Quick single-core FastTable full-rollout throughput check."""
    cpp = native_bridge.require_native_module()
    table = cpp.FastTable()
    steps = 0
    t0 = time.perf_counter()
    for i in range(num_games):
        table.reset_seeded(100_000 + i, -1, -1, 0)
        while not table.done:
            table.step(table.num_legal_actions - 1)
            steps += 1
    elapsed = time.perf_counter() - t0
    return {
        "num_games": num_games,
        "steps": steps,
        "elapsed_s": elapsed,
        "steps_per_sec": float(steps) / max(elapsed, 1e-9),
    }


def _latency_summary(lat_ms: np.ndarray) -> dict[str, float]:
    if lat_ms.size == 0:
        return {
            "count": 0,
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    return {
        "count": int(lat_ms.size),
        "mean_ms": float(np.mean(lat_ms)),
        "p50_ms": float(np.percentile(lat_ms, 50.0)),
        "p95_ms": float(np.percentile(lat_ms, 95.0)),
        "p99_ms": float(np.percentile(lat_ms, 99.0)),
        "max_ms": float(np.max(lat_ms)),
    }


def bench_gate1(*, num_games: int = 100) -> dict[str, Any]:
    """Measure Gate 1 C++ generate_canonical_actions vs Python Moves+deduplicate latency on real Tencent games."""
    if not _TENCENT_TRAIN_PATH.is_file():
        return {"skipped": True, "reason": "tencent_room_train.jsonl not found"}

    cpp = native_bridge.require_native_module()
    c2i = CARD_TO_IDX

    # Pre-replay real Tencent games so timers measure ONLY move generation + canonical dedup.
    turns: list[
        tuple[list[str], list[str], int, np.ndarray, str, int, bool, list[Any] | None, int, int, int, int]
    ] = []
    games_loaded = 0
    for game in iter_canonical_games(
        _TENCENT_TRAIN_PATH,
        allow_blind=False,
        manifest_path=DEFAULT_MANIFEST_PATH,
    ):
        lvl = str(game["level"])
        lvl_idx = LEVEL_TO_IDX[lvl]
        wild_lbl = f"H{lvl}"
        hands: list[list[str]] = [list(h) for h in game["initial_hands"]]

        last_play_eng: list[Any] | None = None
        trick_kind_idx = KIND_PASS_IDX
        trick_rank_idx = PASS_RANK_IDX
        trick_size = 0

        for act in game["actions"]:
            p = int(act["player"])
            is_free_lead = bool(act["free_lead_before"])
            if is_free_lead:
                last_play_eng = None
                trick_kind_idx = KIND_PASS_IDX
                trick_rank_idx = PASS_RANK_IDX
                trick_size = 0

            hand_cards = list(hands[p])
            eng_hand = [card_to_engine(c) for c in hand_cards]
            hearts = eng_hand.count(wild_lbl)
            hand_54 = np.zeros((CARD_DIM,), dtype=np.uint8)
            for c in hand_cards:
                idx = c2i.get(c)
                if idx is None:
                    idx = c2i[normalize_card(c)]
                hand_54[idx] += 1

            turns.append(
                (
                    hand_cards,
                    eng_hand,
                    hearts,
                    hand_54,
                    lvl,
                    lvl_idx,
                    is_free_lead,
                    last_play_eng,
                    trick_kind_idx,
                    trick_rank_idx,
                    trick_size,
                    len(hand_cards),
                )
            )

            if str(act["kind"]) != "pass":
                cname = str(act["combo_name"])
                cards = list(act["cards"])
                inferred_r = infer_action_rank(cname, cards, lvl)
                for c in cards:
                    hands[p].remove(c)
                last_play_eng = [
                    kind_to_engine(cname),
                    _rank_to_engine(inferred_r),
                    [card_to_engine(c) for c in cards],
                ]
                trick_kind_idx = ACTION_KIND_TO_IDX[cname]
                trick_rank_idx = ALL_RANK_TO_IDX[inferred_r]
                trick_size = len(cards)

        games_loaded += 1
        if games_loaded >= num_games:
            break

    n_turns = len(turns)
    if n_turns == 0:
        return {"skipped": True, "reason": "No turns extracted from tencent_room_train.jsonl"}

    # Warmup outside timers
    for t in turns[: min(64, n_turns)]:
        hand_cards, eng_hand, hearts, hand_54, lvl, lvl_idx, is_free_lead, last_play_eng, tk, tr, ts, _ = t
        cpp.generate_canonical_actions(hand_54, lvl_idx, is_free_lead, tk, tr, ts)
        mv = Moves()
        if last_play_eng is None:
            mv.parse_first_action(eng_hand, hearts, lvl)
        else:
            mv.parse_second_action(eng_hand, hearts, lvl, last_play_eng, None, None)
        deduplicate_legal_actions(hand_cards, lvl, mv)

    cpp_lat_ms = np.empty((n_turns,), dtype=np.float64)
    py_lat_ms = np.empty((n_turns,), dtype=np.float64)
    cpp_counts = np.empty((n_turns,), dtype=np.int32)
    is_lead_mask = np.empty((n_turns,), dtype=np.bool_)
    is_lead27_mask = np.empty((n_turns,), dtype=np.bool_)
    parity_mismatches = 0

    for i, t in enumerate(turns):
        hand_cards, eng_hand, hearts, hand_54, lvl, lvl_idx, is_free_lead, last_play_eng, tk, tr, ts, hlen = t
        is_lead_mask[i] = is_free_lead
        is_lead27_mask[i] = is_free_lead and (hlen == 27)

        t0 = time.perf_counter_ns()
        meta, _, _ = cpp.generate_canonical_actions(hand_54, lvl_idx, is_free_lead, tk, tr, ts)
        t1 = time.perf_counter_ns()
        cpp_lat_ms[i] = (t1 - t0) * 1e-6
        cpp_counts[i] = int(meta.shape[0])

    for i, t in enumerate(turns):
        hand_cards, eng_hand, hearts, hand_54, lvl, lvl_idx, is_free_lead, last_play_eng, tk, tr, ts, _ = t
        t0 = time.perf_counter_ns()
        mv = Moves()
        if last_play_eng is None:
            mv.parse_first_action(eng_hand, hearts, lvl)
        else:
            mv.parse_second_action(eng_hand, hearts, lvl, last_play_eng, None, None)
        canon = deduplicate_legal_actions(hand_cards, lvl, mv)
        t1 = time.perf_counter_ns()
        py_lat_ms[i] = (t1 - t0) * 1e-6
        if len(canon) != int(cpp_counts[i]):
            parity_mismatches += 1

    assert parity_mismatches == 0, f"Gate 1 C++ vs Python action count mismatches: {parity_mismatches}"

    cpp_all = _latency_summary(cpp_lat_ms)
    py_all = _latency_summary(py_lat_ms)
    cpp_lead = _latency_summary(cpp_lat_ms[is_lead_mask])
    py_lead = _latency_summary(py_lat_ms[is_lead_mask])
    cpp_lead27 = _latency_summary(cpp_lat_ms[is_lead27_mask])
    py_lead27 = _latency_summary(py_lat_ms[is_lead27_mask])

    gate1_mean_pass = cpp_all["mean_ms"] < GATE1_TARGET_MEAN_MS
    gate1_lead_p99_pass = cpp_lead["p99_ms"] < GATE1_TARGET_LEAD_P99_MS
    gate1_lead27_p99_pass = cpp_lead27["p99_ms"] < GATE1_TARGET_LEAD27_MS
    gate1_lead27_max_pass = cpp_lead27["max_ms"] < GATE1_TARGET_LEAD27_MS
    gate1_pass = bool(gate1_mean_pass and gate1_lead_p99_pass and gate1_lead27_p99_pass)

    return {
        "games": games_loaded,
        "total_turns": n_turns,
        "lead_turns": int(np.sum(is_lead_mask)),
        "lead27_turns": int(np.sum(is_lead27_mask)),
        "parity_mismatches": parity_mismatches,
        "cpp_all": cpp_all,
        "py_all": py_all,
        "cpp_lead": cpp_lead,
        "py_lead": py_lead,
        "cpp_lead27": cpp_lead27,
        "py_lead27": py_lead27,
        "speedup_all_mean": py_all["mean_ms"] / max(cpp_all["mean_ms"], 1e-9),
        "speedup_lead_p99": py_lead["p99_ms"] / max(cpp_lead["p99_ms"], 1e-9),
        "speedup_lead27_mean": py_lead27["mean_ms"] / max(cpp_lead27["mean_ms"], 1e-9),
        "speedup_lead27_p99": py_lead27["p99_ms"] / max(cpp_lead27["p99_ms"], 1e-9),
        "targets": {
            "mean_ms": GATE1_TARGET_MEAN_MS,
            "lead_p99_ms": GATE1_TARGET_LEAD_P99_MS,
            "lead27_ms": GATE1_TARGET_LEAD27_MS,
        },
        "gate1_mean_pass": gate1_mean_pass,
        "gate1_lead_p99_pass": gate1_lead_p99_pass,
        "gate1_lead27_p99_pass": gate1_lead27_p99_pass,
        "gate1_lead27_max_pass": gate1_lead27_max_pass,
        "gate1_pass": gate1_pass,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DanKS v4 C++20 native engine benchmark (Gate 1 & Gate 2).")
    parser.add_argument(
        "--part",
        choices=("gate1", "envpool", "bc_extract", "single_core", "all"),
        default="envpool",
    )
    parser.add_argument("--gate1-games", type=int, default=100)
    parser.add_argument("--games", type=int, default=5000)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--bc-games", type=int, default=50)
    parser.add_argument("--bc-workers", type=int, default=4)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    results: dict[str, Any] = {}
    if args.part in ("gate1", "all"):
        res_g1 = bench_gate1(num_games=args.gate1_games)
        results["gate1"] = res_g1
        if res_g1.get("skipped"):
            print(f"[gate1] skipped: {res_g1['reason']}")
        else:
            status = "PASS" if res_g1["gate1_pass"] else "FAIL"
            ca, pa = res_g1["cpp_all"], res_g1["py_all"]
            cl, pl = res_g1["cpp_lead"], res_g1["py_lead"]
            c27, p27 = res_g1["cpp_lead27"], res_g1["py_lead27"]
            print(
                f"[gate1] {res_g1['games']} Tencent games ({res_g1['total_turns']:,} turns, "
                f"{res_g1['lead_turns']:,} leads, {res_g1['lead27_turns']} 27-card leads, "
                f"parity_mismatches={res_g1['parity_mismatches']}): Gate1={status}\n"
                f"  all_mean : C++={ca['mean_ms']:.4f}ms vs Py={pa['mean_ms']:.4f}ms "
                f"({res_g1['speedup_all_mean']:.1f}x, target<{GATE1_TARGET_MEAN_MS:.2f}ms)\n"
                f"  lead_p99 : C++={cl['p99_ms']:.4f}ms vs Py={pl['p99_ms']:.4f}ms "
                f"({res_g1['speedup_lead_p99']:.1f}x, target<{GATE1_TARGET_LEAD_P99_MS:.2f}ms)\n"
                f"  lead27   : C++ mean={c27['mean_ms']:.4f}ms p99={c27['p99_ms']:.4f}ms max={c27['max_ms']:.4f}ms "
                f"vs Py mean={p27['mean_ms']:.4f}ms p99={p27['p99_ms']:.4f}ms "
                f"({res_g1['speedup_lead27_mean']:.1f}x mean, target<{GATE1_TARGET_LEAD27_MS:.2f}ms)"
            )

    if args.part in ("single_core", "all"):
        res_sc = bench_single_core()
        results["single_core"] = res_sc
        print(
            f"[single_core] {res_sc['num_games']} games, {res_sc['steps']:,} steps in "
            f"{res_sc['elapsed_s']:.3f}s -> {res_sc['steps_per_sec']:,.0f} steps/s"
        )

    if args.part in ("envpool", "all"):
        res_mix = bench_envpool(
            num_games=args.games,
            num_envs=args.num_envs,
            num_threads=args.threads,
            include_fabledan=True,
            record_trajectories=True,
        )
        res_v4_only = bench_envpool(
            num_games=args.games,
            num_envs=args.num_envs,
            num_threads=args.threads,
            include_fabledan=False,
            record_trajectories=False,
        )
        results["envpool_mixed_recorded"] = res_mix
        results["envpool_v4_unrecorded"] = res_v4_only
        for label, r in (
            ("envpool_mixed_recorded", res_mix),
            ("envpool_v4_unrecorded", res_v4_only),
        ):
            status = "PASS" if r["gate2_pass"] else "FAIL"
            print(
                f"[{label}] {r['num_games']} games ({r['steps']:,} steps) on {r['num_threads']} threads "
                f"in {r['elapsed_s']:.3f}s -> {r['steps_per_sec']:,.0f} steps/s "
                f"({r['games_per_hour']:,.0f} GPH, N==1 skip={r['n1_skip_ratio']*100:.1f}%, "
                f"avg_v4_B={r['avg_v4_batch']:.1f}, Gate2>={GATE2_TARGET_STEPS_PER_SEC:,.0f}: {status})"
            )

    if args.part in ("bc_extract", "all"):
        res_bc = bench_bc_extract(bc_games=args.bc_games, num_workers=args.bc_workers)
        results["bc_extract"] = res_bc
        if res_bc.get("skipped"):
            print(f"[bc_extract] skipped: {res_bc['reason']}")
        else:
            print(
                f"[bc_extract] {res_bc['bc_games']} Tencent games ({res_bc['total_steps']:,} steps, "
                f"{res_bc['total_action_tokens']:,} tokens): "
                f"py_1w={res_bc['py_1w_s']:.3f}s vs cpp_1w={res_bc['cpp_1w_s']:.3f}s ({res_bc['speedup_1w']:.1f}x) "
                f"vs cpp_{res_bc['num_workers']}w={res_bc['cpp_nw_s']:.3f}s ({res_bc['speedup_nw_vs_py1w']:.1f}x)"
            )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
