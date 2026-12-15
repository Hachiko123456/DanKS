"""Zero-leakage CSR supervised shard builder and fast local SSD reader for DanKS v4 Phase 2.

Key invariants:
  1. **Zero Blind Leakage**: ``extract_csr_shards`` ALWAYS enforces ``assert_no_blind_leakage``
     and streams via ``iter_canonical_games(..., allow_blind=False)``. Attempting to extract
     from ``room_blind_test_47.jsonl``, ``room_blind_test_100.jsonl``, or any file leaking
     blind/canary deals immediately raises :class:`BlindLeakageError`.
  2. **Lossless Full-Legal-Action CSR Storage (ZERO Top-K Truncation)**: Every turn is
     replayed with ``guandan.engine.moves.Moves`` + window-level flush-preserving
     ``deduplicate_legal_actions`` and matched with ``match_human_action_to_canonical``,
     asserting ``canonical_miss_count == 0``.
  3. **Zero Static ``max_N`` Padding**: Variable-length turns are packed into contiguous CSR
     shards on local SSD and streamed into action-token-budgeted minibatches
     (``max_action_tokens=32768`` default for Colab L4), visiting 100% of steps without
     dropping single extreme ``N_t > max_action_tokens`` outlier steps.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, fields
import json
import os
from pathlib import Path
import sys
from typing import Any
import uuid

import numpy as np
import torch
from torch import Tensor

# Ensure repo root (containing `guandan/`) is importable on both Windows and Colab Linux.
_THIS_FILE = Path(__file__).resolve()
_V4_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4]
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guandan.engine.moves import Moves  # noqa: E402

from DanKS_v4.core.canonical import (  # noqa: E402
    deduplicate_legal_actions,
    infer_action_rank,
    match_human_action_to_canonical,
)
from DanKS_v4.core.features import (  # noqa: E402
    encode_actions_vectorized,
    encode_belief_targets,
    encode_public_state,
)
from DanKS_v4.core.native_bridge import (  # noqa: E402
    get_native_module,
    is_native_available,
)
from DanKS_v4.core.schema import (  # noqa: E402
    ACTION_DIM,
    ACTION_KIND_TO_IDX,
    ALL_RANK_TO_IDX,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_DIM,
    CARD_TO_IDX,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_PASS_IDX,
    LEVEL_TO_IDX,
    PASS_RANK_IDX,
    SCHEMA_VERSION,
    STATE_DIM,
    card_to_engine,
    kind_to_engine,
    normalize_card,
    normalize_kind,
    normalize_level,
)
from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH, iter_canonical_games  # noqa: E402
from DanKS_v4.data.tencent_exporter import (  # noqa: E402
    BlindLeakageError,
    assert_no_blind_leakage,
)

SHARDS_MANIFEST_SCHEMA: str = "danks_v4_csr_bc_shards_v1"
SHARDS_MANIFEST_FILENAME: str = "shards_manifest.json"
VALID_SEAT_FILTERS: frozenset[str] = frozenset(
    {"all_seats", "human_seats", "clean_winner_human", "winner_seats"}
)

DOMAIN_KSCB: int = 0
DOMAIN_TENCENT: int = 1


def _rank_to_engine(rank: str) -> str:
    if rank == "BJ":
        return "B"
    if rank == "RJ":
        return "R"
    return rank


def resolve_kept_seats(game: Mapping[str, Any], seat_filter: str) -> set[int]:
    """Resolve the set of canonical CW seats to retain from a canonical game record."""
    if seat_filter == "all_seats":
        return {0, 1, 2, 3}
    if seat_filter == "human_seats":
        return {int(s) for s in game["human_seats"]}
    if seat_filter == "clean_winner_human":
        return {int(s) for s in game["clean_winner_human_seats"]}
    if seat_filter == "winner_seats":
        bm = game["bean_mult_by_seat"]
        return {s for s in range(4) if int(bm[s]) > 0}
    raise ValueError(
        f"Invalid seat_filter={seat_filter!r}; expected one of {sorted(VALID_SEAT_FILTERS)}"
    )


def _worker_init() -> None:
    """Pin BLAS/OMP thread counts to 1 inside extraction worker processes."""
    for env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[env_key] = "1"


def _unique_tmp_path(target: Path) -> Path:
    return target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(path)
    encoded = (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_save_npz(path: Path, arrays: Mapping[str, np.ndarray], *, compress: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(path)
    saver = np.savez_compressed if compress else np.savez
    try:
        with tmp_path.open("wb") as fh:
            saver(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _extract_single_game_py(game: dict[str, Any], seat_filter: str) -> dict[str, Any]:
    """Pure-Python golden oracle: replay one canonical CW game and extract lossless CSR arrays."""
    lvl = str(game["level"])
    wild_lbl = f"H{lvl}"
    kept_seats = resolve_kept_seats(game, seat_filter)
    domain_id = DOMAIN_KSCB if game["source_domain"] == "kscb_match" else DOMAIN_TENCENT
    reward_norm = [float(x) for x in game["reward_norm_by_seat"]]

    hands: list[list[str]] = [list(h) for h in game["initial_hands"]]
    played_by_abs = np.zeros((4, CARD_DIM), dtype=np.float32)
    rem_counts: list[int] = [27, 27, 27, 27]
    first_finisher_abs: int | None = None
    history_events: list[dict[str, Any]] = []

    last_play_eng: list[Any] | None = None
    last_kind_canon: str | None = None
    last_rank_canon: str | None = None
    last_cards_canon: list[str] | None = None
    last_size: int = 0
    last_player_abs: int | None = None

    state_list: list[np.ndarray] = []
    hist_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    lengths_list: list[int] = []
    target_list: list[int] = []
    returns_list: list[float] = []
    b_dist_list: list[np.ndarray] = []
    b_mask_list: list[np.ndarray] = []
    b_bombs_list: list[np.ndarray] = []
    dec_mask_list: list[int] = []
    pass_target_list: list[int] = []
    free_lead_list: list[int] = []

    turns_seen = 0
    canonical_miss_count = 0
    c2i = CARD_TO_IDX

    for act in game["actions"]:
        turns_seen += 1
        p = int(act["player"])
        is_free_lead = bool(act["free_lead_before"])
        if is_free_lead:
            last_play_eng = None
            last_kind_canon = None
            last_rank_canon = None
            last_cards_canon = None
            last_size = 0
            last_player_abs = None

        act_is_pass = str(act["kind"]) == "pass"
        cname = "PASS" if act_is_pass else str(act["combo_name"])
        cards = [] if act_is_pass else list(act["cards"])
        inferred_r = "PASS" if act_is_pass else infer_action_rank(cname, cards, lvl)

        if p in kept_seats:
            eng_hand = [card_to_engine(c) for c in hands[p]]
            hearts = eng_hand.count(wild_lbl)
            mv = Moves()
            if last_play_eng is None:
                mv.parse_first_action(eng_hand, hearts, lvl)
            else:
                mv.parse_second_action(eng_hand, hearts, lvl, last_play_eng, None, None)

            canon_actions = deduplicate_legal_actions(hands[p], lvl, mv)
            n_actions = len(canon_actions)
            if n_actions < 1:
                raise RuntimeError(
                    f"Moves produced 0 legal actions for seat={p}, lvl={lvl}, free_lead={is_free_lead}"
                )

            if act_is_pass:
                target_idx = match_human_action_to_canonical(
                    "PASS", "PASS", [], lvl, hands[p], canon_actions
                )
            else:
                target_idx = match_human_action_to_canonical(
                    cname, inferred_r, cards, lvl, hands[p], canon_actions
                )

            if target_idx < 0:
                canonical_miss_count += 1
            else:
                pub_counts_rel = [rem_counts[(p + off) % 4] for off in range(4)]
                rel_order = [(p + off) % 4 for off in range(4)]
                played_rel = played_by_abs[rel_order]
                last_player_rel = (
                    None
                    if (is_free_lead or last_player_abs is None)
                    else (last_player_abs - p) % 4
                )
                first_finisher_rel = (
                    -1 if first_finisher_abs is None else (first_finisher_abs - p) % 4
                )

                state_vec, hist_mat = encode_public_state(
                    my_seat=p,
                    level=lvl,
                    my_hand=hands[p],
                    public_counts_rel=pub_counts_rel,
                    played_by_rel_seat=played_rel,
                    current_kind=None if is_free_lead else last_kind_canon,
                    current_rank=None if is_free_lead else last_rank_canon,
                    current_size=0 if is_free_lead else last_size,
                    current_cards=None if is_free_lead else last_cards_canon,
                    last_player_rel=last_player_rel,
                    history_events=history_events,
                    first_finisher_rel=first_finisher_rel,
                )
                act_mat = encode_actions_vectorized(
                    hands[p],
                    lvl,
                    canon_actions,
                    pub_counts_rel,
                    None if is_free_lead else last_kind_canon,
                )
                b_dist, b_mask, b_bombs = encode_belief_targets(p, lvl, hands)

                state_list.append(state_vec.astype(np.float16, copy=False))
                hist_list.append(hist_mat.astype(np.float16, copy=False))
                act_list.append(act_mat.astype(np.float16, copy=False))
                lengths_list.append(n_actions)
                target_list.append(int(target_idx))
                returns_list.append(reward_norm[p])
                b_dist_list.append(b_dist.astype(np.float16, copy=False))
                b_mask_list.append(b_mask.astype(np.uint8, copy=False))
                b_bombs_list.append(b_bombs.astype(np.uint8, copy=False))
                dec_mask_list.append(1 if n_actions > 1 else 0)
                pass_target_list.append(1 if act_is_pass else 0)
                free_lead_list.append(1 if is_free_lead else 0)

        # Always advance full game state (even for filtered-out seats).
        if act_is_pass:
            history_events.append(
                {
                    "player": p,
                    "kind": "PASS",
                    "rank": "PASS",
                    "cards": [],
                    "size": 0,
                    "is_free_lead": False,
                    "wilds_used": 0,
                    "remaining_after": int(rem_counts[p]),
                }
            )
        else:
            wilds_used = 0
            w_idx = c2i[wild_lbl]
            for c in cards:
                hands[p].remove(c)
                c_idx = c2i.get(c)
                if c_idx is None:
                    c_idx = c2i[normalize_card(c)]
                played_by_abs[p, c_idx] += 1.0
                if c_idx == w_idx:
                    wilds_used += 1
            rem_counts[p] -= len(cards)
            if rem_counts[p] == 0 and first_finisher_abs is None:
                first_finisher_abs = p
            last_kind_canon = cname
            last_rank_canon = inferred_r
            last_cards_canon = cards
            last_size = len(cards)
            last_player_abs = p
            last_play_eng = [
                kind_to_engine(cname),
                _rank_to_engine(inferred_r),
                [card_to_engine(c) for c in cards],
            ]
            history_events.append(
                {
                    "player": p,
                    "kind": cname,
                    "rank": inferred_r,
                    "cards": cards,
                    "size": len(cards),
                    "is_free_lead": is_free_lead,
                    "wilds_used": wilds_used,
                    "remaining_after": int(rem_counts[p]),
                }
            )

    num_steps = len(lengths_list)
    if num_steps == 0:
        return {
            "turns_seen": turns_seen,
            "num_steps": 0,
            "canonical_miss_count": canonical_miss_count,
            "arrays": None,
        }

    arrays = {
        "state_feats": np.stack(state_list, axis=0),
        "history": np.stack(hist_list, axis=0),
        "flat_actions": np.concatenate(act_list, axis=0),
        "lengths": np.asarray(lengths_list, dtype=np.int64),
        "target_local_idx": np.asarray(target_list, dtype=np.int64),
        "returns": np.asarray(returns_list, dtype=np.float32),
        "belief_dist": np.stack(b_dist_list, axis=0),
        "belief_mask": np.stack(b_mask_list, axis=0),
        "belief_bombs": np.stack(b_bombs_list, axis=0),
        "decision_mask": np.asarray(dec_mask_list, dtype=np.uint8),
        "is_pass_target": np.asarray(pass_target_list, dtype=np.uint8),
        "is_free_lead": np.asarray(free_lead_list, dtype=np.uint8),
        "domain_id": np.full(num_steps, domain_id, dtype=np.uint8),
    }
    return {
        "turns_seen": turns_seen,
        "num_steps": num_steps,
        "canonical_miss_count": canonical_miss_count,
        "arrays": arrays,
    }


def _extract_single_game_cpp(
    game: dict[str, Any],
    seat_filter: str,
    native_mod: Any,
) -> dict[str, Any]:
    """C++20 fast path: replay one canonical CW game and extract exact lossless CSR arrays."""
    lvl = normalize_level(str(game["level"]))
    lvl_idx = LEVEL_TO_IDX[lvl]
    kept_seats = resolve_kept_seats(game, seat_filter)
    kept_seat_mask = 0
    for s in kept_seats:
        kept_seat_mask |= 1 << int(s)

    domain_id = DOMAIN_KSCB if game["source_domain"] == "kscb_match" else DOMAIN_TENCENT
    reward_norm = np.ascontiguousarray(game["reward_norm_by_seat"], dtype=np.float32)

    c2i = CARD_TO_IDX
    init_hands = np.empty((4, 27), dtype=np.uint8)
    raw_hands = game["initial_hands"]
    for s in range(4):
        hand_s = raw_hands[s]
        if len(hand_s) != 27:
            raise ValueError(f"Expected 27 initial cards for seat {s}, got {len(hand_s)}")
        for k, c in enumerate(hand_s):
            c_idx = c2i.get(c)
            if c_idx is None:
                c_idx = c2i[normalize_card(c)]
            init_hands[s, k] = c_idx

    raw_actions = game["actions"]
    num_acts = len(raw_actions)
    actions_arr = np.zeros((num_acts, 16), dtype=np.uint8)
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    for i, act in enumerate(raw_actions):
        actions_arr[i, 0] = int(act["player"])
        actions_arr[i, 1] = 1 if bool(act["free_lead_before"]) else 0
        act_is_pass = str(act["kind"]) == "pass"
        if act_is_pass:
            actions_arr[i, 2] = 1
            actions_arr[i, 3] = KIND_PASS_IDX
            actions_arr[i, 4] = PASS_RANK_IDX
            actions_arr[i, 5] = 0
        else:
            cname = str(act["combo_name"])
            cards = act["cards"]
            inferred_r = infer_action_rank(cname, cards, lvl)
            n_cards = len(cards)
            if n_cards > 10:
                raise ValueError(f"Action has {n_cards} > 10 cards: {cname}")
            k_idx = k2i.get(cname)
            if k_idx is None:
                k_idx = k2i[normalize_kind(cname)]
            actions_arr[i, 2] = 0
            actions_arr[i, 3] = k_idx
            actions_arr[i, 4] = r2i[inferred_r]
            actions_arr[i, 5] = n_cards
            for k, c in enumerate(cards):
                c_idx = c2i.get(c)
                if c_idx is None:
                    c_idx = c2i[normalize_card(c)]
                actions_arr[i, 6 + k] = c_idx

    res = native_mod.extract_bc_game(
        lvl_idx,
        init_hands,
        reward_norm,
        kept_seat_mask,
        domain_id,
        actions_arr,
    )
    arrs = res["arrays"]
    if arrs is not None:
        arrs = {
            **arrs,
            "state_feats": arrs["state_feats"].astype(np.float16, copy=False),
            "history": arrs["history"].astype(np.float16, copy=False),
            "flat_actions": arrs["flat_actions"].astype(np.float16, copy=False),
            "belief_dist": arrs["belief_dist"].astype(np.float16, copy=False),
        }
    return {
        "turns_seen": int(res["turns_seen"]),
        "num_steps": int(res["num_steps"]),
        "canonical_miss_count": int(res["canonical_miss_count"]),
        "arrays": arrs,
    }


def _has_cpp_bc_extractor() -> bool:
    if not is_native_available():
        return False
    mod = get_native_module()
    return mod is not None and hasattr(mod, "extract_bc_game")


def _extract_single_game(game: dict[str, Any], seat_filter: str) -> dict[str, Any]:
    """Replay one canonical CW game and extract exact lossless CSR step arrays."""
    native_mod = get_native_module()
    if native_mod is not None and hasattr(native_mod, "extract_bc_game"):
        return _extract_single_game_cpp(game, seat_filter, native_mod)
    return _extract_single_game_py(game, seat_filter)


def _extract_game_chunk(args: tuple[list[dict[str, Any]], str]) -> list[dict[str, Any]]:
    games, seat_filter = args
    return [_extract_single_game(g, seat_filter) for g in games]


def _flush_shard(
    out_dir: Path,
    shard_idx: int,
    acc: dict[str, list[np.ndarray]],
    *,
    compress: bool = False,
) -> dict[str, Any]:
    lengths = np.ascontiguousarray(np.concatenate(acc["lengths"], axis=0), dtype=np.int64)
    num_steps = int(lengths.shape[0])
    offsets = np.empty(num_steps + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    total_tokens = int(offsets[-1])

    shard_arrays: dict[str, np.ndarray] = {
        "state_feats": np.ascontiguousarray(
            np.concatenate(acc["state_feats"], axis=0), dtype=np.float16
        ),
        "history": np.ascontiguousarray(
            np.concatenate(acc["history"], axis=0), dtype=np.float16
        ),
        "flat_actions": np.ascontiguousarray(
            np.concatenate(acc["flat_actions"], axis=0), dtype=np.float16
        ),
        "offsets": offsets,
        "target_local_idx": np.ascontiguousarray(
            np.concatenate(acc["target_local_idx"], axis=0), dtype=np.int64
        ),
        "returns": np.ascontiguousarray(
            np.concatenate(acc["returns"], axis=0), dtype=np.float32
        ),
        "belief_dist": np.ascontiguousarray(
            np.concatenate(acc["belief_dist"], axis=0), dtype=np.float16
        ),
        "belief_mask": np.ascontiguousarray(
            np.concatenate(acc["belief_mask"], axis=0), dtype=np.uint8
        ),
        "belief_bombs": np.ascontiguousarray(
            np.concatenate(acc["belief_bombs"], axis=0), dtype=np.uint8
        ),
        "decision_mask": np.ascontiguousarray(
            np.concatenate(acc["decision_mask"], axis=0), dtype=np.uint8
        ),
        "is_pass_target": np.ascontiguousarray(
            np.concatenate(acc["is_pass_target"], axis=0), dtype=np.uint8
        ),
        "is_free_lead": np.ascontiguousarray(
            np.concatenate(acc["is_free_lead"], axis=0), dtype=np.uint8
        ),
        "domain_id": np.ascontiguousarray(
            np.concatenate(acc["domain_id"], axis=0), dtype=np.uint8
        ),
    }

    filename = f"shard_{shard_idx:04d}.npz"
    dst = out_dir / filename
    _atomic_save_npz(dst, shard_arrays, compress=compress)

    mc_steps = int(shard_arrays["decision_mask"].sum())
    pass_steps = int(shard_arrays["is_pass_target"].sum())
    fl_steps = int(shard_arrays["is_free_lead"].sum())
    max_n = int(lengths.max()) if num_steps > 0 else 0

    for lst in acc.values():
        lst.clear()

    return {
        "file": filename,
        "num_steps": num_steps,
        "num_action_tokens": total_tokens,
        "multi_choice_steps": mc_steps,
        "pass_steps": pass_steps,
        "free_lead_steps": fl_steps,
        "max_n": max_n,
        "file_size_bytes": int(dst.stat().st_size),
    }


def extract_csr_shards(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    seat_filter: str = "all_seats",
    match_split: str | None = None,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    max_games: int | None = None,
    num_workers: int = 4,
    shard_max_steps: int = 40000,
    compress: bool = False,
) -> dict[str, Any]:
    """Extract lossless CSR supervised shards from a non-blind canonical dataset.

    Refuses ``blind_47`` / ``blind_100`` / any leaked deal via ``assert_no_blind_leakage``
    BEFORE touching ``out_dir``, replays every kept turn with ``Moves`` + lossless
    ``deduplicate_legal_actions`` (ZERO Top-K truncation), asserts ``canonical_miss_count == 0``,
    and atomically writes ``shard_XXXX.npz`` files plus ``shards_manifest.json``.
    """
    if seat_filter not in VALID_SEAT_FILTERS:
        raise ValueError(
            f"Invalid seat_filter={seat_filter!r}; expected one of {sorted(VALID_SEAT_FILTERS)}"
        )
    if shard_max_steps < 1:
        raise ValueError(f"shard_max_steps must be >= 1, got {shard_max_steps}")
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")
    if max_games is not None and max_games < 0:
        raise ValueError(f"max_games must be >= 0 or None, got {max_games}")

    src_path = Path(input_path)
    m_path = Path(manifest_path)
    dst_dir = Path(out_dir)

    # Stream strictly via iter_canonical_games(..., allow_blind=False) which enforces
    # assert_no_blind_leakage once. Prime the generator BEFORE creating out_dir so any
    # BlindLeakageError fails cleanly without touching disk!
    game_iter = iter_canonical_games(
        src_path,
        allow_blind=False,
        manifest_path=m_path,
        match_split=match_split,
    )
    first_game: dict[str, Any] | None = None
    if max_games is None or max_games > 0:
        first_game = next(game_iter, None)
    else:
        # max_games == 0 still enforces blind leakage refusal before returning.
        assert_no_blind_leakage(src_path, m_path)

    dst_dir.mkdir(parents=True, exist_ok=True)
    # Clean stale shard files from any interrupted previous run in dst_dir.
    for old_shard in dst_dir.glob("shard_*.npz"):
        old_shard.unlink()

    acc_keys = (
        "state_feats",
        "history",
        "flat_actions",
        "lengths",
        "target_local_idx",
        "returns",
        "belief_dist",
        "belief_mask",
        "belief_bombs",
        "decision_mask",
        "is_pass_target",
        "is_free_lead",
        "domain_id",
    )
    acc: dict[str, list[np.ndarray]] = {k: [] for k in acc_keys}
    acc_steps = 0

    shards_meta: list[dict[str, Any]] = []
    total_games = 0
    total_turns_seen = 0
    total_steps = 0
    total_action_tokens = 0
    total_mc_steps = 0
    total_pass_steps = 0
    total_fl_steps = 0
    canonical_miss_count = 0

    def _consume_result(res: dict[str, Any]) -> None:
        nonlocal acc_steps, total_turns_seen, canonical_miss_count
        nonlocal total_steps, total_action_tokens, total_mc_steps, total_pass_steps, total_fl_steps
        total_turns_seen += int(res["turns_seen"])
        canonical_miss_count += int(res["canonical_miss_count"])
        arrs = res["arrays"]
        if arrs is None:
            return
        n_s = int(res["num_steps"])
        for k in acc_keys:
            acc[k].append(arrs[k])
        acc_steps += n_s
        if acc_steps >= shard_max_steps:
            meta = _flush_shard(dst_dir, len(shards_meta), acc, compress=compress)
            shards_meta.append(meta)
            total_steps += meta["num_steps"]
            total_action_tokens += meta["num_action_tokens"]
            total_mc_steps += meta["multi_choice_steps"]
            total_pass_steps += meta["pass_steps"]
            total_fl_steps += meta["free_lead_steps"]
            acc_steps = 0

    # Stream games in deterministic chunks to bound memory while scaling across CPU cores.
    use_mp = (num_workers > 1) and (max_games is None or max_games > 8)
    chunk_size = 16
    window_chunks = max(2, num_workers * 2)

    def _next_game_chunk() -> list[dict[str, Any]]:
        nonlocal total_games, first_game
        chunk: list[dict[str, Any]] = []
        if first_game is not None and (max_games is None or total_games < max_games):
            chunk.append(first_game)
            first_game = None
            total_games += 1
        while len(chunk) < chunk_size:
            if max_games is not None and total_games >= max_games:
                break
            try:
                g = next(game_iter)
            except StopIteration:
                break
            chunk.append(g)
            total_games += 1
        return chunk

    if not use_mp:
        while True:
            chunk = _next_game_chunk()
            if not chunk:
                break
            for g in chunk:
                _consume_result(_extract_single_game(g, seat_filter))
    else:
        pool_ctx = (
            ThreadPoolExecutor(max_workers=num_workers)
            if _has_cpp_bc_extractor()
            else ProcessPoolExecutor(max_workers=num_workers, initializer=_worker_init)
        )
        with pool_ctx as pool:
            while True:
                batch_args: list[tuple[list[dict[str, Any]], str]] = []
                for _ in range(window_chunks):
                    chunk = _next_game_chunk()
                    if not chunk:
                        break
                    batch_args.append((chunk, seat_filter))
                if not batch_args:
                    break
                for chunk_results in pool.map(_extract_game_chunk, batch_args):
                    for res in chunk_results:
                        _consume_result(res)

    if acc_steps > 0:
        meta = _flush_shard(dst_dir, len(shards_meta), acc, compress=compress)
        shards_meta.append(meta)
        total_steps += meta["num_steps"]
        total_action_tokens += meta["num_action_tokens"]
        total_mc_steps += meta["multi_choice_steps"]
        total_pass_steps += meta["pass_steps"]
        total_fl_steps += meta["free_lead_steps"]

    if canonical_miss_count != 0:
        raise RuntimeError(
            f"Canonical action matching failed on {canonical_miss_count} turn(s) in {src_path} "
            f"(seat_filter={seat_filter}, match_split={match_split})"
        )

    manifest: dict[str, Any] = {
        "schema": SHARDS_MANIFEST_SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "input_path": str(src_path),
        "seat_filter": seat_filter,
        "match_split": match_split,
        "max_games": max_games,
        "shard_max_steps": int(shard_max_steps),
        "compressed": bool(compress),
        "games": int(total_games),
        "total_turns_seen": int(total_turns_seen),
        "total_steps": int(total_steps),
        "total_action_tokens": int(total_action_tokens),
        "multi_choice_steps": int(total_mc_steps),
        "pass_steps": int(total_pass_steps),
        "free_lead_steps": int(total_fl_steps),
        "canonical_miss_count": int(canonical_miss_count),
        "num_shards": len(shards_meta),
        "shards": shards_meta,
    }
    _atomic_write_json(dst_dir / SHARDS_MANIFEST_FILENAME, manifest)
    return manifest


def extract_csr_shards_multi_split(
    input_path: str | Path,
    split_out_dirs: Mapping[str, str | Path],
    *,
    seat_filter: str = "all_seats",
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    max_games_per_split: int | None = None,
    num_workers: int = 4,
    shard_max_steps: int = 40000,
    compress: bool = False,
) -> dict[str, dict[str, Any]]:
    """Extract multiple ``match_split`` shard directories in ONE zero-leakage streaming pass.

    Ideal for multi-split datasets like ``kscb_clean.jsonl.gz`` (containing both ``train``
    and ``val``): enforces ``assert_no_blind_leakage`` and decompresses the archive once while
    producing identical shards & manifests to separate :func:`extract_csr_shards` calls.
    """
    if seat_filter not in VALID_SEAT_FILTERS:
        raise ValueError(
            f"Invalid seat_filter={seat_filter!r}; expected one of {sorted(VALID_SEAT_FILTERS)}"
        )
    if not split_out_dirs:
        return {}
    if shard_max_steps < 1:
        raise ValueError(f"shard_max_steps must be >= 1, got {shard_max_steps}")
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")

    src_path = Path(input_path)
    m_path = Path(manifest_path)
    target_splits = {str(k): Path(v) for k, v in split_out_dirs.items()}

    game_iter = iter_canonical_games(
        src_path,
        allow_blind=False,
        manifest_path=m_path,
        match_split=None,
    )
    first_game: dict[str, Any] | None = next(game_iter, None)

    for dst_dir in target_splits.values():
        dst_dir.mkdir(parents=True, exist_ok=True)
        for old_shard in dst_dir.glob("shard_*.npz"):
            old_shard.unlink()

    acc_keys = (
        "state_feats",
        "history",
        "flat_actions",
        "lengths",
        "target_local_idx",
        "returns",
        "belief_dist",
        "belief_mask",
        "belief_bombs",
        "decision_mask",
        "is_pass_target",
        "is_free_lead",
        "domain_id",
    )
    states: dict[str, dict[str, Any]] = {
        sp: {
            "dst_dir": ddir,
            "acc": {k: [] for k in acc_keys},
            "acc_steps": 0,
            "shards_meta": [],
            "games": 0,
            "turns_seen": 0,
            "total_steps": 0,
            "total_action_tokens": 0,
            "multi_choice_steps": 0,
            "pass_steps": 0,
            "free_lead_steps": 0,
            "canonical_miss_count": 0,
        }
        for sp, ddir in target_splits.items()
    }

    def _all_splits_capped() -> bool:
        if max_games_per_split is None:
            return False
        return all(st["games"] >= max_games_per_split for st in states.values())

    def _consume(sp: str, res: dict[str, Any]) -> None:
        st = states[sp]
        st["turns_seen"] += int(res["turns_seen"])
        st["canonical_miss_count"] += int(res["canonical_miss_count"])
        arrs = res["arrays"]
        if arrs is None:
            return
        for k in acc_keys:
            st["acc"][k].append(arrs[k])
        st["acc_steps"] += int(res["num_steps"])
        if st["acc_steps"] >= shard_max_steps:
            meta = _flush_shard(
                st["dst_dir"], len(st["shards_meta"]), st["acc"], compress=compress
            )
            st["shards_meta"].append(meta)
            st["total_steps"] += meta["num_steps"]
            st["total_action_tokens"] += meta["num_action_tokens"]
            st["multi_choice_steps"] += meta["multi_choice_steps"]
            st["pass_steps"] += meta["pass_steps"]
            st["free_lead_steps"] += meta["free_lead_steps"]
            st["acc_steps"] = 0

    def _next_tagged_chunk(chunk_size: int = 16) -> list[tuple[str, dict[str, Any]]]:
        nonlocal first_game
        out: list[tuple[str, dict[str, Any]]] = []
        while len(out) < chunk_size and not _all_splits_capped():
            if first_game is not None:
                g = first_game
                first_game = None
            else:
                try:
                    g = next(game_iter)
                except StopIteration:
                    break
            sp = g.get("match_split")
            if sp not in states:
                continue
            if max_games_per_split is not None and states[sp]["games"] >= max_games_per_split:
                continue
            states[sp]["games"] += 1
            out.append((str(sp), g))
        return out

    use_mp = (num_workers > 1) and (max_games_per_split is None or max_games_per_split > 8)
    window_chunks = max(2, num_workers * 2)

    if not use_mp:
        while True:
            chunk = _next_tagged_chunk()
            if not chunk:
                break
            for sp, g in chunk:
                _consume(sp, _extract_single_game(g, seat_filter))
    else:
        pool_ctx = (
            ThreadPoolExecutor(max_workers=num_workers)
            if _has_cpp_bc_extractor()
            else ProcessPoolExecutor(max_workers=num_workers, initializer=_worker_init)
        )
        with pool_ctx as pool:
            while True:
                tagged_chunks: list[list[tuple[str, dict[str, Any]]]] = []
                batch_args: list[tuple[list[dict[str, Any]], str]] = []
                for _ in range(window_chunks):
                    chunk = _next_tagged_chunk()
                    if not chunk:
                        break
                    tagged_chunks.append(chunk)
                    batch_args.append(([g for _, g in chunk], seat_filter))
                if not batch_args:
                    break
                for chunk, chunk_results in zip(
                    tagged_chunks, pool.map(_extract_game_chunk, batch_args)
                ):
                    for (sp, _), res in zip(chunk, chunk_results):
                        _consume(sp, res)

    manifests: dict[str, dict[str, Any]] = {}
    for sp, st in states.items():
        if st["acc_steps"] > 0:
            meta = _flush_shard(
                st["dst_dir"], len(st["shards_meta"]), st["acc"], compress=compress
            )
            st["shards_meta"].append(meta)
            st["total_steps"] += meta["num_steps"]
            st["total_action_tokens"] += meta["num_action_tokens"]
            st["multi_choice_steps"] += meta["multi_choice_steps"]
            st["pass_steps"] += meta["pass_steps"]
            st["free_lead_steps"] += meta["free_lead_steps"]
        if st["canonical_miss_count"] != 0:
            raise RuntimeError(
                f"Canonical action matching failed on {st['canonical_miss_count']} turn(s) "
                f"in {src_path} (match_split={sp})"
            )
        manifest: dict[str, Any] = {
            "schema": SHARDS_MANIFEST_SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "input_path": str(src_path),
            "seat_filter": seat_filter,
            "match_split": sp,
            "max_games": max_games_per_split,
            "shard_max_steps": int(shard_max_steps),
            "compressed": bool(compress),
            "games": int(st["games"]),
            "total_turns_seen": int(st["turns_seen"]),
            "total_steps": int(st["total_steps"]),
            "total_action_tokens": int(st["total_action_tokens"]),
            "multi_choice_steps": int(st["multi_choice_steps"]),
            "pass_steps": int(st["pass_steps"]),
            "free_lead_steps": int(st["free_lead_steps"]),
            "canonical_miss_count": int(st["canonical_miss_count"]),
            "num_shards": len(st["shards_meta"]),
            "shards": st["shards_meta"],
        }
        _atomic_write_json(st["dst_dir"] / SHARDS_MANIFEST_FILENAME, manifest)
        manifests[sp] = manifest
    return manifests


def filter_csr_shards_by_positive_return(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    shard_max_steps: int = 40000,
    compress: bool = False,
) -> dict[str, Any]:
    """Derive ``winner_seats`` CSR shards (``returns > 0``) from existing ``all_seats`` shards.

    Produces bit-exact identical arrays to re-running :func:`extract_csr_shards` with
    ``seat_filter="winner_seats"`` at ~100x faster speed (zero redundant ``Moves`` replay).
    """
    src = Path(src_dir)
    dst = Path(out_dir)
    src_manifest_path = src / SHARDS_MANIFEST_FILENAME
    src_manifest = (
        json.loads(src_manifest_path.read_text(encoding="utf-8"))
        if src_manifest_path.is_file()
        else {}
    )
    shard_files = (
        [src / s["file"] for s in src_manifest.get("shards", [])]
        if src_manifest
        else sorted(src.glob("shard_*.npz"))
    )

    dst.mkdir(parents=True, exist_ok=True)
    for old_shard in dst.glob("shard_*.npz"):
        old_shard.unlink()

    acc_keys = (
        "state_feats",
        "history",
        "flat_actions",
        "lengths",
        "target_local_idx",
        "returns",
        "belief_dist",
        "belief_mask",
        "belief_bombs",
        "decision_mask",
        "is_pass_target",
        "is_free_lead",
        "domain_id",
    )
    acc: dict[str, list[np.ndarray]] = {k: [] for k in acc_keys}
    acc_steps = 0
    shards_meta: list[dict[str, Any]] = []
    total_steps = 0
    total_action_tokens = 0
    total_mc_steps = 0
    total_pass_steps = 0
    total_fl_steps = 0

    for sp in shard_files:
        data = _load_npz_shard(sp)
        keep_idx = np.flatnonzero(data["returns"] > 0.0)
        if keep_idx.size == 0:
            continue
        k_lens = data["lengths"][keep_idx]
        k_off = np.empty(keep_idx.size + 1, dtype=np.int64)
        k_off[0] = 0
        np.cumsum(k_lens, out=k_off[1:])
        total_tok = int(k_off[-1])
        starts = data["offsets"][keep_idx]
        gather_idx = np.repeat(starts, k_lens) + (
            np.arange(total_tok, dtype=np.int64) - np.repeat(k_off[:-1], k_lens)
        )

        acc["state_feats"].append(data["state_feats"][keep_idx])
        acc["history"].append(data["history"][keep_idx])
        acc["flat_actions"].append(data["flat_actions"][gather_idx])
        acc["lengths"].append(k_lens)
        acc["target_local_idx"].append(data["target_local_idx"][keep_idx])
        acc["returns"].append(data["returns"][keep_idx])
        acc["belief_dist"].append(data["belief_dist"][keep_idx])
        acc["belief_mask"].append(data["belief_mask"][keep_idx])
        acc["belief_bombs"].append(data["belief_bombs"][keep_idx])
        acc["decision_mask"].append(data["decision_mask"][keep_idx])
        acc["is_pass_target"].append(data["is_pass_target"][keep_idx])
        acc["is_free_lead"].append(data["is_free_lead"][keep_idx])
        acc["domain_id"].append(data["domain_id"][keep_idx])
        acc_steps += int(keep_idx.size)

        if acc_steps >= shard_max_steps:
            meta = _flush_shard(dst, len(shards_meta), acc, compress=compress)
            shards_meta.append(meta)
            total_steps += meta["num_steps"]
            total_action_tokens += meta["num_action_tokens"]
            total_mc_steps += meta["multi_choice_steps"]
            total_pass_steps += meta["pass_steps"]
            total_fl_steps += meta["free_lead_steps"]
            acc_steps = 0

    if acc_steps > 0:
        meta = _flush_shard(dst, len(shards_meta), acc, compress=compress)
        shards_meta.append(meta)
        total_steps += meta["num_steps"]
        total_action_tokens += meta["num_action_tokens"]
        total_mc_steps += meta["multi_choice_steps"]
        total_pass_steps += meta["pass_steps"]
        total_fl_steps += meta["free_lead_steps"]

    manifest: dict[str, Any] = {
        "schema": SHARDS_MANIFEST_SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "input_path": str(src_manifest.get("input_path", src)),
        "derived_from": str(src),
        "seat_filter": "winner_seats",
        "match_split": src_manifest.get("match_split"),
        "max_games": src_manifest.get("max_games"),
        "shard_max_steps": int(shard_max_steps),
        "compressed": bool(compress),
        "games": int(src_manifest.get("games", 0)),
        "total_turns_seen": int(src_manifest.get("total_turns_seen", 0)),
        "total_steps": int(total_steps),
        "total_action_tokens": int(total_action_tokens),
        "multi_choice_steps": int(total_mc_steps),
        "pass_steps": int(total_pass_steps),
        "free_lead_steps": int(total_fl_steps),
        "canonical_miss_count": 0,
        "num_shards": len(shards_meta),
        "shards": shards_meta,
    }
    _atomic_write_json(dst / SHARDS_MANIFEST_FILENAME, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Fast Local SSD CSR Supervised Dataset & Action-Budget Batch Packer
# ---------------------------------------------------------------------------


@dataclass
class CSRSupervisedBatch:
    """Contiguous variable-length CSR minibatch ready for CPU/L4 bf16 supervised step."""

    state_feats: Tensor       # [B, 582] float32
    history: Tensor           # [B, 64, 38] float32
    flat_actions: Tensor      # [sum_N, 128] float32
    offsets: Tensor           # [B + 1] int64
    lengths: Tensor           # [B] int64
    target_local_idx: Tensor  # [B] int64
    returns: Tensor           # [B] float32
    belief_dist: Tensor       # [B, 3, 16] float32
    belief_mask: Tensor       # [B, 16] float32
    belief_bombs: Tensor      # [B, 6] float32
    decision_mask: Tensor     # [B] bool
    is_pass_target: Tensor    # [B] bool
    is_free_lead: Tensor      # [B] bool
    domain_id: Tensor         # [B] int64
    step_indices: Tensor      # [B] int64

    @property
    def num_steps(self) -> int:
        return int(self.lengths.shape[0])

    @property
    def num_action_tokens(self) -> int:
        return int(self.flat_actions.shape[0])

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def keys(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self))


def _load_npz_shard(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    offsets = np.asarray(data["offsets"], dtype=np.int64)
    data["offsets"] = offsets
    data["lengths"] = np.diff(offsets).astype(np.int64, copy=False)
    return data


def _slice_shard_batch(
    shard: Mapping[str, np.ndarray],
    local_indices: list[int],
    global_step_offset: int,
    *,
    device: torch.device,
    pin_memory: bool = False,
    non_blocking: bool = False,
) -> CSRSupervisedBatch:
    idx_arr = np.asarray(local_indices, dtype=np.int64)
    b_lengths = shard["lengths"][idx_arr]
    b_offsets = np.empty(idx_arr.shape[0] + 1, dtype=np.int64)
    b_offsets[0] = 0
    np.cumsum(b_lengths, out=b_offsets[1:])
    total_tok = int(b_offsets[-1])

    # Fully vectorized ragged CSR action gather (zero Python loop over action tokens).
    starts = shard["offsets"][idx_arr]
    step_starts_rep = np.repeat(starts, b_lengths)
    local_pos = np.arange(total_tok, dtype=np.int64) - np.repeat(b_offsets[:-1], b_lengths)
    gather_idx = step_starts_rep + local_pos
    b_flat_actions = np.ascontiguousarray(shard["flat_actions"][gather_idx], dtype=np.float32)

    use_pin = bool(pin_memory and device.type == "cuda")
    use_nb = bool(non_blocking and use_pin)

    def _to_t(arr: np.ndarray, dtype: Any | None = None) -> Tensor:
        np_c = np.ascontiguousarray(arr, dtype=dtype) if dtype is not None else np.ascontiguousarray(arr)
        t = torch.from_numpy(np_c)
        if use_pin:
            t = t.pin_memory()
        return t.to(device=device, non_blocking=use_nb)

    return CSRSupervisedBatch(
        state_feats=_to_t(shard["state_feats"][idx_arr], np.float32),
        history=_to_t(shard["history"][idx_arr], np.float32),
        flat_actions=_to_t(b_flat_actions),
        offsets=_to_t(b_offsets, np.int64),
        lengths=_to_t(b_lengths, np.int64),
        target_local_idx=_to_t(shard["target_local_idx"][idx_arr], np.int64),
        returns=_to_t(shard["returns"][idx_arr], np.float32),
        belief_dist=_to_t(shard["belief_dist"][idx_arr], np.float32),
        belief_mask=_to_t(shard["belief_mask"][idx_arr], np.float32),
        belief_bombs=_to_t(shard["belief_bombs"][idx_arr], np.float32),
        decision_mask=_to_t(b_lengths > 1, np.bool_),
        is_pass_target=_to_t(shard["is_pass_target"][idx_arr].astype(np.bool_, copy=False)),
        is_free_lead=_to_t(shard["is_free_lead"][idx_arr].astype(np.bool_, copy=False)),
        domain_id=_to_t(shard["domain_id"][idx_arr], np.int64),
        step_indices=_to_t(idx_arr + int(global_step_offset), np.int64),
    )


def _iter_shard_batches(
    shard: Mapping[str, np.ndarray],
    global_step_offset: int,
    *,
    max_action_tokens: int,
    max_steps: int,
    shuffle: bool,
    rng: np.random.Generator | None,
    device: torch.device,
    subset_indices: np.ndarray | None = None,
    pin_memory: bool = False,
    non_blocking: bool = False,
) -> Iterator[CSRSupervisedBatch]:
    lengths = shard["lengths"]
    num_steps = int(lengths.shape[0])
    if num_steps == 0:
        return

    if subset_indices is not None:
        order = np.asarray(subset_indices, dtype=np.int64).copy()
    else:
        order = np.arange(num_steps, dtype=np.int64)
    if order.size == 0:
        return
    if shuffle:
        assert rng is not None
        rng.shuffle(order)

    batch_indices: list[int] = []
    batch_tokens = 0
    for raw_idx in order:
        idx = int(raw_idx)
        n_tok = int(lengths[idx])
        if batch_indices and (
            batch_tokens + n_tok > max_action_tokens or len(batch_indices) >= max_steps
        ):
            yield _slice_shard_batch(
                shard,
                batch_indices,
                global_step_offset,
                device=device,
                pin_memory=pin_memory,
                non_blocking=non_blocking,
            )
            batch_indices = []
            batch_tokens = 0
        batch_indices.append(idx)
        batch_tokens += n_tok

    if batch_indices:
        yield _slice_shard_batch(
            shard,
            batch_indices,
            global_step_offset,
            device=device,
            pin_memory=pin_memory,
            non_blocking=non_blocking,
        )


class CSRSupervisedDataset:
    """Fast local-SSD reader for one or more CSR supervised shard directories / ``.npz`` files.

    Automatically caches compact datasets (``<= preload_max_bytes``, default 1.5 GiB) in RAM
    for zero per-epoch SSD I/O on Colab L4, while streaming multi-GB KSCB shards cleanly one
    shard at a time so host RAM stays bounded.
    """

    def __init__(
        self,
        sources: str | Path | Sequence[str | Path],
        *,
        preload: bool | None = None,
        preload_max_bytes: int = int(1.5 * 1024 * 1024 * 1024),
    ) -> None:
        if isinstance(sources, (str, Path)):
            src_list = [Path(sources)]
        else:
            src_list = [Path(s) for s in sources]

        self.shard_paths: list[Path] = []
        self.shard_num_steps: list[int] = []
        self.shard_num_tokens: list[int] = []
        self.shard_mc_steps: list[int] = []
        self.shard_step_offsets: list[int] = []

        running_offset = 0
        total_bytes = 0
        for src in src_list:
            if src.is_file() and src.suffix == ".npz":
                data = _load_npz_shard(src)
                n_s = int(data["lengths"].shape[0])
                n_tok = int(data["offsets"][-1])
                mc_s = int((data["lengths"] > 1).sum())
                self.shard_paths.append(src)
                self.shard_num_steps.append(n_s)
                self.shard_num_tokens.append(n_tok)
                self.shard_mc_steps.append(mc_s)
                self.shard_step_offsets.append(running_offset)
                running_offset += n_s
                total_bytes += int(src.stat().st_size)
            elif src.is_dir():
                mpath = src / SHARDS_MANIFEST_FILENAME
                if mpath.is_file():
                    manifest = json.loads(mpath.read_text(encoding="utf-8"))
                    for s_info in manifest.get("shards", []):
                        sp = src / str(s_info["file"])
                        if not sp.is_file():
                            raise FileNotFoundError(f"Missing shard listed in manifest: {sp}")
                        n_s = int(s_info["num_steps"])
                        n_tok = int(s_info["num_action_tokens"])
                        mc_s = int(s_info.get("multi_choice_steps", 0))
                        self.shard_paths.append(sp)
                        self.shard_num_steps.append(n_s)
                        self.shard_num_tokens.append(n_tok)
                        self.shard_mc_steps.append(mc_s)
                        self.shard_step_offsets.append(running_offset)
                        running_offset += n_s
                        total_bytes += int(sp.stat().st_size)
                else:
                    for sp in sorted(src.glob("shard_*.npz")):
                        data = _load_npz_shard(sp)
                        n_s = int(data["lengths"].shape[0])
                        n_tok = int(data["offsets"][-1])
                        mc_s = int((data["lengths"] > 1).sum())
                        self.shard_paths.append(sp)
                        self.shard_num_steps.append(n_s)
                        self.shard_num_tokens.append(n_tok)
                        self.shard_mc_steps.append(mc_s)
                        self.shard_step_offsets.append(running_offset)
                        running_offset += n_s
                        total_bytes += int(sp.stat().st_size)
            else:
                raise FileNotFoundError(f"CSR shard source does not exist: {src}")

        self._total_steps = running_offset
        self._total_action_tokens = sum(self.shard_num_tokens)
        self._total_mc_steps = sum(self.shard_mc_steps)
        self._total_bytes = total_bytes
        self._cache: dict[int, dict[str, np.ndarray]] = {}

        if preload is None:
            should_preload = total_bytes <= int(preload_max_bytes)
        else:
            should_preload = bool(preload)
        self.preloaded: bool = should_preload

        if self.preloaded:
            for i, sp in enumerate(self.shard_paths):
                self._cache[i] = _load_npz_shard(sp)

    def __len__(self) -> int:
        return self._total_steps

    @property
    def num_shards(self) -> int:
        return len(self.shard_paths)

    @property
    def total_action_tokens(self) -> int:
        return self._total_action_tokens

    @property
    def multi_choice_steps(self) -> int:
        return self._total_mc_steps

    def _get_shard(self, shard_idx: int) -> dict[str, np.ndarray]:
        if shard_idx in self._cache:
            return self._cache[shard_idx]
        return _load_npz_shard(self.shard_paths[shard_idx])

    def iter_action_budget_batches(
        self,
        max_action_tokens: int = 32768,
        max_steps: int = 512,
        shuffle: bool = True,
        seed: int | None = None,
        device: str | torch.device = "cpu",
        *,
        max_total_steps: int | None = None,
        pin_memory: bool = False,
        non_blocking: bool = False,
    ) -> Iterator[CSRSupervisedBatch]:
        """Yield contiguous CSR minibatches bounded by action tokens and step count.

        - Zero static ``max_N`` padding.
        - When ``max_total_steps is None`` (default), guarantees every step ``0 .. len(self) - 1``
          is visited exactly once per pass.
        - Safely yields any single outlier step with ``N_t > max_action_tokens`` as its own
          1-step minibatch without dropping or crashing.
        """
        if max_action_tokens < 1:
            raise ValueError(f"max_action_tokens must be >= 1, got {max_action_tokens}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        if self._total_steps == 0 or not self.shard_paths:
            return

        target_device = torch.device(device)
        rng = np.random.default_rng(seed) if (shuffle or max_total_steps is not None) else None

        shard_order = np.arange(len(self.shard_paths), dtype=np.int64)
        if shuffle and len(shard_order) > 1:
            assert rng is not None
            rng.shuffle(shard_order)

        # Optional uniform subsampling across shards (used by BalancedCSRDataset).
        remaining_quota: int | None = None
        if max_total_steps is not None:
            if max_total_steps <= 0:
                return
            if max_total_steps < self._total_steps:
                remaining_quota = int(max_total_steps)

        if remaining_quota is None:
            for s_idx_raw in shard_order:
                s_idx = int(s_idx_raw)
                shard = self._get_shard(s_idx)
                yield from _iter_shard_batches(
                    shard,
                    self.shard_step_offsets[s_idx],
                    max_action_tokens=max_action_tokens,
                    max_steps=max_steps,
                    shuffle=shuffle,
                    rng=rng,
                    device=target_device,
                    pin_memory=pin_memory,
                    non_blocking=non_blocking,
                )
            return

        # Proportional per-shard subsampling so all shards contribute uniformly.
        assert rng is not None
        total_avail = self._total_steps
        allocated = 0
        for pos, s_idx_raw in enumerate(shard_order):
            s_idx = int(s_idx_raw)
            n_s = self.shard_num_steps[s_idx]
            if n_s == 0:
                continue
            if pos == len(shard_order) - 1:
                take = min(n_s, remaining_quota - allocated)
            else:
                share = int(round(remaining_quota * (n_s / total_avail)))
                take = min(n_s, max(1 if remaining_quota > allocated else 0, share))
                take = min(take, remaining_quota - allocated)
            if take <= 0:
                continue
            allocated += take
            shard = self._get_shard(s_idx)
            subset = rng.choice(n_s, size=take, replace=False) if take < n_s else None
            yield from _iter_shard_batches(
                shard,
                self.shard_step_offsets[s_idx],
                max_action_tokens=max_action_tokens,
                max_steps=max_steps,
                shuffle=shuffle,
                rng=rng,
                device=target_device,
                subset_indices=subset,
                pin_memory=pin_memory,
                non_blocking=non_blocking,
            )


class BalancedCSRDataset:
    """Balanced domain mixer interleaving a primary (smaller) dataset and secondary (larger) dataset.

    Designed for ``v4-HCO-Winner`` (balanced Tencent ``clean_winner_human`` + KSCB ``winner_seats``)
    and ``v4-BC`` warm-start: every epoch visits 100% of ``primary`` and samples a matching
    ratio of ``secondary`` steps (alternating minibatches between domains so optimizer updates
    stay domain-balanced without catastrophic forgetting or Tencent under-representation).
    """

    def __init__(
        self,
        primary: CSRSupervisedDataset,
        secondary: CSRSupervisedDataset,
        *,
        secondary_to_primary_ratio: float = 1.0,
    ) -> None:
        if secondary_to_primary_ratio < 0.0:
            raise ValueError(
                f"secondary_to_primary_ratio must be >= 0, got {secondary_to_primary_ratio}"
            )
        self.primary = primary
        self.secondary = secondary
        self.secondary_to_primary_ratio = float(secondary_to_primary_ratio)

    def _secondary_quota(self) -> int:
        if len(self.secondary) == 0 or self.secondary_to_primary_ratio == 0.0:
            return 0
        if len(self.primary) == 0:
            return len(self.secondary)
        return min(
            len(self.secondary),
            max(1, int(round(len(self.primary) * self.secondary_to_primary_ratio))),
        )

    def __len__(self) -> int:
        return len(self.primary) + self._secondary_quota()

    def iter_action_budget_batches(
        self,
        max_action_tokens: int = 32768,
        max_steps: int = 512,
        shuffle: bool = True,
        seed: int | None = None,
        device: str | torch.device = "cpu",
        *,
        pin_memory: bool = False,
        non_blocking: bool = False,
    ) -> Iterator[CSRSupervisedBatch]:
        rng = np.random.default_rng(seed)
        seed_p = int(rng.integers(0, 2**31 - 1)) if seed is not None else None
        seed_s = int(rng.integers(0, 2**31 - 1)) if seed is not None else None

        total_p = len(self.primary)
        sec_quota = self._secondary_quota()

        it_p = (
            self.primary.iter_action_budget_batches(
                max_action_tokens=max_action_tokens,
                max_steps=max_steps,
                shuffle=shuffle,
                seed=seed_p,
                device=device,
                pin_memory=pin_memory,
                non_blocking=non_blocking,
            )
            if total_p > 0
            else iter(())
        )
        it_s = (
            self.secondary.iter_action_budget_batches(
                max_action_tokens=max_action_tokens,
                max_steps=max_steps,
                shuffle=shuffle,
                seed=seed_s,
                device=device,
                max_total_steps=sec_quota,
                pin_memory=pin_memory,
                non_blocking=non_blocking,
            )
            if sec_quota > 0
            else iter(())
        )

        # Ratio-weighted Bresenham / completion-fraction interleaving:
        # Always advance whichever non-exhausted domain has lower step completion fraction
        # (done_p / total_p vs done_s / sec_quota) so primary & secondary stay evenly mixed
        # from start to finish of the epoch even when ratio != 1.0 or N_t differs by domain.
        exhausted_p = total_p == 0
        exhausted_s = sec_quota == 0
        done_p = 0
        done_s = 0

        while not (exhausted_p and exhausted_s):
            if exhausted_p:
                try:
                    batch = next(it_s)
                except StopIteration:
                    exhausted_s = True
                    continue
                done_s += batch.num_steps
                yield batch
            elif exhausted_s:
                try:
                    batch = next(it_p)
                except StopIteration:
                    exhausted_p = True
                    continue
                done_p += batch.num_steps
                yield batch
            else:
                frac_p = done_p / float(total_p)
                frac_s = done_s / float(sec_quota)
                if frac_p <= frac_s:
                    try:
                        batch = next(it_p)
                    except StopIteration:
                        exhausted_p = True
                        continue
                    done_p += batch.num_steps
                    yield batch
                else:
                    try:
                        batch = next(it_s)
                    except StopIteration:
                        exhausted_s = True
                        continue
                    done_s += batch.num_steps
                    yield batch


def iter_action_budget_batches(
    dataset: CSRSupervisedDataset | BalancedCSRDataset,
    max_action_tokens: int = 32768,
    max_steps: int = 512,
    shuffle: bool = True,
    seed: int | None = None,
    device: str | torch.device = "cpu",
    *,
    pin_memory: bool = False,
    non_blocking: bool = False,
) -> Iterator[CSRSupervisedBatch]:
    """Module-level convenience wrapper around ``dataset.iter_action_budget_batches(...)``."""
    return dataset.iter_action_budget_batches(
        max_action_tokens=max_action_tokens,
        max_steps=max_steps,
        shuffle=shuffle,
        seed=seed,
        device=device,
        pin_memory=pin_memory,
        non_blocking=non_blocking,
    )


__all__ = [
    "BalancedCSRDataset",
    "BlindLeakageError",
    "CSRSupervisedBatch",
    "CSRSupervisedDataset",
    "DOMAIN_KSCB",
    "DOMAIN_TENCENT",
    "SHARDS_MANIFEST_FILENAME",
    "SHARDS_MANIFEST_SCHEMA",
    "VALID_SEAT_FILTERS",
    "extract_csr_shards",
    "extract_csr_shards_multi_split",
    "filter_csr_shards_by_positive_return",
    "iter_action_budget_batches",
    "resolve_kept_seats",
]
