"""Resumable Colab L4 / Local GPU end-to-end Phase 2 supervised training & evaluation pipeline
for DanKS v5.0-M (20.55M deployable, Schema v3).

Stages:
  1. ``extract``: Zero-leakage Schema v3 CSR shard extraction (KSCB train/val/winner +
     Tencent human/clean-winner), seamlessly accelerating via C++20
     ``DanKS_v5.core.native_bridge.get_native_module().extract_bc_game`` when available
     with transparent fallback to the pure-Python ``bc_dataset.py`` extractor.
  2. ``kscb_pretrain``: Fresh random-init ``DanKSv5Net(ModelConfig())`` pretraining on KSCB
     with ``belief_coef=0.25`` (3x16 + 15 belief heads) while keeping ``PrivilegedOracleCriticV5``
     100% untouched -> ``exports/v5_kscb_pretrain.pt``.
  3. ``hco_room_avg``: Anti-overfit Tencent ``human_seats`` fine-tune (L2-SP anchor +
     label smoothing + val NLL early stop) -> Platt ``T*`` calibration & policy-head baking
     -> ``exports/v5_hco_room_avg_deploy.pt``.
  4. ``hco_winner``: ``BalancedCSRDataset`` (KSCB ``winner_seats`` + Tencent
     ``clean_winner_human``) fine-tune -> Platt ``T*`` calibration & baking
     -> ``exports/v5_hco_winner_deploy.pt``.
  5. ``bc_init``: Full-legal-action RL warm-start (warm ``BeliefHeadV5`` + verified untouched
     fresh disjoint ``PrivilegedOracleCriticV5``) saved as ``exports/v5_bc_init.pt`` +
     deploy-stripped ``exports/v5_bc_deploy.pt``.
  6. ``eval``: Evaluates BOTH locked ``room_blind_test_47.jsonl`` and
     ``room_blind_test_100.jsonl`` (overall NLL/Top-1/Top-3/ECE-15, ``<=64`` vs ``>64`` step
     slices, conserved ``3x16`` KL + 15-dim threat ROC-AUC, 5D behavioral alignment),
     16-channel per-action belief weight RMS diagnostics, and the read-only 9-case canary
     suite -> atomic ``phase2_scorecard_v50.json`` + optional Google Drive sync.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH, iter_canonical_games  # noqa: E402
from DanKS_v4.data.tencent_exporter import assert_no_blind_leakage  # noqa: E402

from DanKS_v5.core.canonical import infer_action_rank  # noqa: E402
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_DIM,
    ACTION_KIND_TO_IDX,
    ALL_RANK_TO_IDX,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_TO_IDX,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_PASS_IDX,
    LEVEL_TO_IDX,
    PASS_RANK_IDX,
    SCHEMA_VERSION,
    STATE_DIM,
    normalize_card,
    normalize_kind,
    normalize_level,
)
from DanKS_v5.model.network import (  # noqa: E402
    DanKSv5Net,
    ModelConfig,
    load_deploy_checkpoint,
)
from DanKS_v5.rl.watchdog import (  # noqa: E402
    AtomicCheckpointManager,
    _atomic_save_json,
    _atomic_save_torch,
    _atomic_sync_file,
    _sanitize_for_weights_only,
)
from DanKS_v5.training.bc_dataset import (  # noqa: E402
    DOMAIN_KSCB,
    DOMAIN_TENCENT,
    SHARDS_MANIFEST_FILENAME,
    SHARDS_MANIFEST_SCHEMA,
    VALID_SEAT_FILTERS,
    _atomic_write_json,
    _extract_single_game_v5,
    _flush_shard,
    _worker_init,
    resolve_kept_seats,
)
from DanKS_v5.training.supervised_trainer import (  # noqa: E402
    BalancedCSRDataset,
    CSRSupervisedDataset,
    SupervisedConfig,
    SupervisedTrainer,
    _load_npz_shard,
    bake_temperature_into_policy_head,
    calibrate_temperature_platt,
    compute_per_action_belief_weight_diagnostics,
    evaluate_blind_dataset,
    evaluate_canary_9,
)

FULL_TRAIN_CHECKPOINT_FORMAT: str = "danks_v5_full_train_v1"
DEFAULT_DATA_DIR: Path = _V4_ROOT / "data_clean"
SCORECARD_FILENAME: str = "phase2_scorecard_v50.json"
VALID_STAGES: tuple[str, ...] = (
    "extract",
    "kscb_pretrain",
    "hco_room_avg",
    "hco_winner",
    "bc_init",
    "eval",
    "all",
)

_ACC_KEYS: tuple[str, ...] = (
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
    "step_hist_len",
    "domain_id",
)


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _resolve_batch_budget(
    device: torch.device,
    *,
    max_action_tokens: int | None,
    max_steps_per_batch: int | None,
    grad_accum_steps: int | None,
) -> tuple[int, int, int]:
    """Resolve effective token/step budget & gradient accumulation for L4 (22GB) vs local 4GB GPU."""
    is_small_vram_gpu = False
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        total_vram_gb = float(torch.cuda.get_device_properties(idx).total_memory) / float(1024**3)
        if total_vram_gb < 12.0:
            is_small_vram_gpu = True

    default_tokens = 8192 if is_small_vram_gpu else 32768
    default_steps = 128 if is_small_vram_gpu else 512
    default_accum = 4 if is_small_vram_gpu else 1

    tok = default_tokens if max_action_tokens is None else int(max_action_tokens)
    st = default_steps if max_steps_per_batch is None else int(max_steps_per_batch)
    acc = default_accum if grad_accum_steps is None else int(grad_accum_steps)
    return tok, st, acc


def _cleanup_cuda_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _sanitize_json_payload(obj: Any) -> Any:
    """Recursively replace any non-finite floats (NaN/Inf) with ``None`` for strict JSON."""
    if obj is None or type(obj) in (bool, int, str):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return _sanitize_json_payload(obj.item())
    if isinstance(obj, np.ndarray):
        return _sanitize_json_payload(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_payload(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_payload(v) for v in obj]
    return str(obj)


# ---------------------------------------------------------------------------
# Optional C++20 Accelerated Schema v3 Extraction (Clean Python Fallback)
# ---------------------------------------------------------------------------


def _get_cpp_v5_extractor() -> Any | None:
    """Return C++20 native module if ``DanKS_v5.core.native_bridge`` is built with ``extract_bc_game``."""
    try:
        from DanKS_v5.core import native_bridge  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        mod = native_bridge.get_native_module()
    except Exception:
        return None
    if mod is None or not hasattr(mod, "extract_bc_game"):
        return None
    if getattr(mod, "SCHEMA_VERSION", None) not in (None, SCHEMA_VERSION):
        return None
    return mod


def _extract_single_game_v5_cpp(
    game: dict[str, Any],
    seat_filter: str,
    native_mod: Any,
) -> dict[str, Any]:
    """C++20 fast path for Schema v3 lossless CSR game extraction."""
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
    kept_hist_lens: list[int] = []
    for i, act in enumerate(raw_actions):
        p = int(act["player"])
        actions_arr[i, 0] = p
        actions_arr[i, 1] = 1 if bool(act["free_lead_before"]) else 0
        if p in kept_seats:
            kept_hist_lens.append(min(65535, i))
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
    num_steps = int(res["num_steps"])
    if arrs is not None:
        step_hist_len = arrs.get("step_hist_len")
        if step_hist_len is None:
            if len(kept_hist_lens) == num_steps:
                step_hist_len = np.asarray(kept_hist_lens, dtype=np.uint16)
            else:
                step_hist_len = np.zeros((num_steps,), dtype=np.uint16)
        else:
            step_hist_len = np.asarray(step_hist_len, dtype=np.uint16)
        arrs = {
            **arrs,
            "state_feats": arrs["state_feats"].astype(np.float16, copy=False),
            "history": arrs["history"].astype(np.float16, copy=False),
            "flat_actions": arrs["flat_actions"].astype(np.float16, copy=False),
            "belief_dist": arrs["belief_dist"].astype(np.float16, copy=False),
            "step_hist_len": step_hist_len,
        }
    return {
        "turns_seen": int(res["turns_seen"]),
        "num_steps": num_steps,
        "canonical_miss_count": int(res["canonical_miss_count"]),
        "arrays": arrs,
    }


def _extract_single_game_v5_auto(game: dict[str, Any], seat_filter: str) -> dict[str, Any]:
    native_mod = _get_cpp_v5_extractor()
    if native_mod is not None:
        return _extract_single_game_v5_cpp(game, seat_filter, native_mod)
    return _extract_single_game_v5(game, seat_filter)


def _extract_game_chunk_v5_auto(args: tuple[list[dict[str, Any]], str]) -> list[dict[str, Any]]:
    games, seat_filter = args
    return [_extract_single_game_v5_auto(g, seat_filter) for g in games]


def _build_v5_manifest(
    *,
    src_path: Path,
    seat_filter: str,
    match_split: str | None,
    max_games: int | None,
    num_games: int,
    total_steps: int,
    total_tokens: int,
    total_mc: int,
    total_gt64: int,
    total_misses: int,
    shards_meta: list[dict[str, Any]],
    backend: str,
    derived_from: str | None = None,
) -> dict[str, Any]:
    manifest: dict[str, Any] = {
        "manifest_schema": SHARDS_MANIFEST_SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "eval_only": False,
        "extractor_backend": backend,
        "source_file": str(src_path.name),
        "input_path": str(src_path),
        "seat_filter": seat_filter,
        "match_split": match_split,
        "max_games": max_games,
        "num_games": int(num_games),
        "num_steps": int(total_steps),
        "num_action_tokens": int(total_tokens),
        "multi_choice_steps": int(total_mc),
        "gt64_steps": int(total_gt64),
        "canonical_miss_count": int(total_misses),
        "dims": {
            "state_dim": STATE_DIM,
            "history_len": HISTORY_LEN,
            "history_dim": HISTORY_DIM,
            "action_dim": ACTION_DIM,
            "belief_seats": BELIEF_SEATS,
            "belief_cats": BELIEF_CATS,
            "belief_bomb_dim": BELIEF_BOMB_DIM,
        },
        "shards": shards_meta,
    }
    if derived_from is not None:
        manifest["derived_from"] = derived_from
    return manifest


def extract_csr_shards_v5_auto(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    seat_filter: str = "all_seats",
    match_split: str | None = None,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    max_games: int | None = None,
    num_workers: int = 4,
    shard_max_steps: int = 40000,
) -> dict[str, Any]:
    """Zero-leakage Schema v3 extraction using C++20 native backend when available, else Python."""
    if seat_filter not in VALID_SEAT_FILTERS:
        raise ValueError(f"Invalid seat_filter={seat_filter!r}")
    src_path = Path(input_path)
    m_path = Path(manifest_path)
    dst_dir = Path(out_dir)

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
        assert_no_blind_leakage(src_path, m_path)

    dst_dir.mkdir(parents=True, exist_ok=True)
    for old_shard in dst_dir.glob("shard_*.npz"):
        old_shard.unlink()

    has_cpp = _get_cpp_v5_extractor() is not None
    acc: dict[str, list[np.ndarray]] = {k: [] for k in _ACC_KEYS}
    shards_meta: list[dict[str, Any]] = []
    acc_steps = 0
    total_games = 0
    total_steps = 0
    total_tokens = 0
    total_mc = 0
    total_gt64 = 0
    total_misses = 0

    def _consume(res: dict[str, Any]) -> None:
        nonlocal acc_steps, total_steps, total_tokens, total_mc, total_gt64, total_misses
        total_misses += int(res["canonical_miss_count"])
        arrs = res["arrays"]
        if arrs is None:
            return
        for k in _ACC_KEYS:
            acc[k].append(arrs[k])
        acc_steps += int(res["num_steps"])
        if acc_steps >= shard_max_steps:
            sm = _flush_shard(dst_dir, len(shards_meta), acc)
            shards_meta.append(sm)
            total_steps += sm["num_steps"]
            total_tokens += sm["num_action_tokens"]
            total_mc += sm["multi_choice_steps"]
            total_gt64 += sm["gt64_steps"]
            acc_steps = 0

    use_pool = (num_workers > 1) and (max_games is None or max_games > 8)
    chunk_size = 16
    window_chunks = max(2, num_workers * 2)

    def _next_chunk() -> list[dict[str, Any]]:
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

    if not use_pool:
        while True:
            ch = _next_chunk()
            if not ch:
                break
            for g in ch:
                _consume(_extract_single_game_v5_auto(g, seat_filter))
    else:
        pool_ctx = (
            ThreadPoolExecutor(max_workers=num_workers)
            if has_cpp
            else ProcessPoolExecutor(max_workers=num_workers, initializer=_worker_init)
        )
        with pool_ctx as pool:
            while True:
                batch_args: list[tuple[list[dict[str, Any]], str]] = []
                for _ in range(window_chunks):
                    ch = _next_chunk()
                    if not ch:
                        break
                    batch_args.append((ch, seat_filter))
                if not batch_args:
                    break
                for chunk_res in pool.map(_extract_game_chunk_v5_auto, batch_args):
                    for r in chunk_res:
                        _consume(r)

    if acc_steps > 0:
        sm = _flush_shard(dst_dir, len(shards_meta), acc)
        shards_meta.append(sm)
        total_steps += sm["num_steps"]
        total_tokens += sm["num_action_tokens"]
        total_mc += sm["multi_choice_steps"]
        total_gt64 += sm["gt64_steps"]

    if total_misses != 0:
        raise RuntimeError(
            f"Non-zero canonical_miss_count={total_misses} while extracting {src_path}"
        )

    manifest = _build_v5_manifest(
        src_path=src_path,
        seat_filter=seat_filter,
        match_split=match_split,
        max_games=max_games,
        num_games=total_games,
        total_steps=total_steps,
        total_tokens=total_tokens,
        total_mc=total_mc,
        total_gt64=total_gt64,
        total_misses=total_misses,
        shards_meta=shards_meta,
        backend="cpp" if has_cpp else "python",
    )
    _atomic_write_json(dst_dir / SHARDS_MANIFEST_FILENAME, manifest)
    return manifest


def extract_csr_shards_multi_split_v5(
    input_path: str | Path,
    split_out_dirs: Mapping[str, str | Path],
    *,
    seat_filter: str = "all_seats",
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    max_games_per_split: int | None = None,
    num_workers: int = 4,
    shard_max_steps: int = 40000,
) -> dict[str, dict[str, Any]]:
    """Extract multiple ``match_split`` directories in ONE streaming pass (zero blind leakage)."""
    if seat_filter not in VALID_SEAT_FILTERS:
        raise ValueError(f"Invalid seat_filter={seat_filter!r}")
    if not split_out_dirs:
        return {}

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

    has_cpp = _get_cpp_v5_extractor() is not None
    states: dict[str, dict[str, Any]] = {
        sp: {
            "dst_dir": ddir,
            "acc": {k: [] for k in _ACC_KEYS},
            "acc_steps": 0,
            "shards_meta": [],
            "games": 0,
            "total_steps": 0,
            "total_tokens": 0,
            "total_mc": 0,
            "total_gt64": 0,
            "total_misses": 0,
        }
        for sp, ddir in target_splits.items()
    }

    def _all_capped() -> bool:
        if max_games_per_split is None:
            return False
        return all(st["games"] >= max_games_per_split for st in states.values())

    def _consume(sp: str, res: dict[str, Any]) -> None:
        st = states[sp]
        st["total_misses"] += int(res["canonical_miss_count"])
        arrs = res["arrays"]
        if arrs is None:
            return
        for k in _ACC_KEYS:
            st["acc"][k].append(arrs[k])
        st["acc_steps"] += int(res["num_steps"])
        if st["acc_steps"] >= shard_max_steps:
            sm = _flush_shard(st["dst_dir"], len(st["shards_meta"]), st["acc"])
            st["shards_meta"].append(sm)
            st["total_steps"] += sm["num_steps"]
            st["total_tokens"] += sm["num_action_tokens"]
            st["total_mc"] += sm["multi_choice_steps"]
            st["total_gt64"] += sm["gt64_steps"]
            st["acc_steps"] = 0

    def _next_tagged_chunk(chunk_size: int = 16) -> list[tuple[str, dict[str, Any]]]:
        nonlocal first_game
        out: list[tuple[str, dict[str, Any]]] = []
        while len(out) < chunk_size and not _all_capped():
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

    use_pool = (num_workers > 1) and (max_games_per_split is None or max_games_per_split > 8)
    window_chunks = max(2, num_workers * 2)

    if not use_pool:
        while True:
            ch = _next_tagged_chunk()
            if not ch:
                break
            for sp, g in ch:
                _consume(sp, _extract_single_game_v5_auto(g, seat_filter))
    else:
        pool_ctx = (
            ThreadPoolExecutor(max_workers=num_workers)
            if has_cpp
            else ProcessPoolExecutor(max_workers=num_workers, initializer=_worker_init)
        )
        with pool_ctx as pool:
            while True:
                tagged_chunks: list[list[tuple[str, dict[str, Any]]]] = []
                batch_args: list[tuple[list[dict[str, Any]], str]] = []
                for _ in range(window_chunks):
                    ch = _next_tagged_chunk()
                    if not ch:
                        break
                    tagged_chunks.append(ch)
                    batch_args.append(([g for _, g in ch], seat_filter))
                if not batch_args:
                    break
                for ch, ch_res in zip(tagged_chunks, pool.map(_extract_game_chunk_v5_auto, batch_args)):
                    for (sp, _), r in zip(ch, ch_res):
                        _consume(sp, r)

    manifests: dict[str, dict[str, Any]] = {}
    for sp, st in states.items():
        if st["acc_steps"] > 0:
            sm = _flush_shard(st["dst_dir"], len(st["shards_meta"]), st["acc"])
            st["shards_meta"].append(sm)
            st["total_steps"] += sm["num_steps"]
            st["total_tokens"] += sm["num_action_tokens"]
            st["total_mc"] += sm["multi_choice_steps"]
            st["total_gt64"] += sm["gt64_steps"]
        if st["total_misses"] != 0:
            raise RuntimeError(
                f"Non-zero canonical_miss_count={st['total_misses']} in {src_path} (match_split={sp})"
            )
        manifest = _build_v5_manifest(
            src_path=src_path,
            seat_filter=seat_filter,
            match_split=sp,
            max_games=max_games_per_split,
            num_games=st["games"],
            total_steps=st["total_steps"],
            total_tokens=st["total_tokens"],
            total_mc=st["total_mc"],
            total_gt64=st["total_gt64"],
            total_misses=st["total_misses"],
            shards_meta=st["shards_meta"],
            backend="cpp" if has_cpp else "python",
        )
        _atomic_write_json(st["dst_dir"] / SHARDS_MANIFEST_FILENAME, manifest)
        manifests[sp] = manifest
    return manifests


def filter_csr_shards_by_positive_return_v5(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    shard_max_steps: int = 40000,
) -> dict[str, Any]:
    """Derive ``winner_seats`` Schema v3 shards (``returns > 0``) from existing ``all_seats`` shards."""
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

    acc: dict[str, list[np.ndarray]] = {k: [] for k in _ACC_KEYS}
    acc_steps = 0
    shards_meta: list[dict[str, Any]] = []
    total_steps = 0
    total_tokens = 0
    total_mc = 0
    total_gt64 = 0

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
        acc["step_hist_len"].append(data["step_hist_len"][keep_idx])
        acc["domain_id"].append(data["domain_id"][keep_idx])
        acc_steps += int(keep_idx.size)

        if acc_steps >= shard_max_steps:
            sm = _flush_shard(dst, len(shards_meta), acc)
            shards_meta.append(sm)
            total_steps += sm["num_steps"]
            total_tokens += sm["num_action_tokens"]
            total_mc += sm["multi_choice_steps"]
            total_gt64 += sm["gt64_steps"]
            acc_steps = 0

    if acc_steps > 0:
        sm = _flush_shard(dst, len(shards_meta), acc)
        shards_meta.append(sm)
        total_steps += sm["num_steps"]
        total_tokens += sm["num_action_tokens"]
        total_mc += sm["multi_choice_steps"]
        total_gt64 += sm["gt64_steps"]

    src_input = Path(str(src_manifest.get("input_path", src)))
    manifest = _build_v5_manifest(
        src_path=src_input,
        seat_filter="winner_seats",
        match_split=src_manifest.get("match_split"),
        max_games=src_manifest.get("max_games"),
        num_games=int(src_manifest.get("num_games", 0)),
        total_steps=total_steps,
        total_tokens=total_tokens,
        total_mc=total_mc,
        total_gt64=total_gt64,
        total_misses=0,
        shards_meta=shards_meta,
        backend=str(src_manifest.get("extractor_backend", "derived")),
        derived_from=str(src),
    )
    _atomic_write_json(dst / SHARDS_MANIFEST_FILENAME, manifest)
    return manifest


# ---------------------------------------------------------------------------
# Full Training Checkpoint Save / Load & Drive Sync Helpers
# ---------------------------------------------------------------------------


def save_full_checkpoint(
    model: DanKSv5Net,
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save a full v5 training checkpoint (including BeliefHeadV5 & OracleCriticV5)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    state_dict = {
        k: v.detach().to(device="cpu").contiguous().clone()
        for k, v in raw_model.state_dict().items()
    }
    payload: dict[str, Any] = {
        "checkpoint_format": FULL_TRAIN_CHECKPOINT_FORMAT,
        "schema_version": raw_model.config.schema_version,
        "deploy_only": bool(raw_model.deploy_only),
        "config": raw_model.config.to_dict(),
        "state_dict": state_dict,
        "metadata": _sanitize_for_weights_only(dict(metadata or {})),
    }
    _atomic_save_torch(dst, payload)
    return {
        "path": str(dst),
        "num_params": int(sum(t.numel() for t in state_dict.values())),
        "num_tensors": len(state_dict),
        "file_size_bytes": int(dst.stat().st_size),
    }


def load_full_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[DanKSv5Net, dict[str, Any]]:
    """Load a full v5 training checkpoint safely via ``torch.load(..., weights_only=True)``."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Full checkpoint must be a mapping, got {type(payload).__name__}")
    fmt = payload.get("checkpoint_format")
    if fmt != FULL_TRAIN_CHECKPOINT_FORMAT:
        raise ValueError(
            f"Unsupported full checkpoint format: {fmt!r} (expected {FULL_TRAIN_CHECKPOINT_FORMAT!r})"
        )
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Full checkpoint schema_version mismatch: {payload.get('schema_version')!r}"
        )
    config = ModelConfig.from_dict(payload["config"])
    deploy_only = bool(payload.get("deploy_only", False))
    model = DanKSv5Net(config, deploy_only=deploy_only).to(map_location)
    model.load_state_dict(dict(payload["state_dict"]), strict=True)
    model.assert_oracle_disjoint()
    meta = dict(payload.get("metadata") or {})
    return model, meta


def _sync_if_drive(local_file: Path, drive_dir: Path | None, rel_path: str | Path) -> None:
    if drive_dir is None:
        return
    dst = drive_dir / rel_path
    _atomic_sync_file(local_file, dst)


def _ensure_local_from_drive(
    local_file: Path,
    drive_dir: Path | None,
    rel_path: str | Path,
) -> bool:
    if local_file.is_file():
        return True
    if drive_dir is not None:
        remote = drive_dir / rel_path
        if remote.is_file():
            _atomic_sync_file(remote, local_file)
            return True
    return False


def _assert_shard_manifest_matches(
    manifest: Mapping[str, Any],
    *,
    expected_max_games: int | None,
    smoke: bool,
    shard_name: str,
) -> None:
    actual = manifest.get("max_games")
    if actual != expected_max_games:
        raise ValueError(
            f"Refusing to resume shard {shard_name!r}: existing shards_manifest.json has "
            f"max_games={actual!r}, but current run (smoke={bool(smoke)}) expects "
            f"max_games={expected_max_games!r}. Do not mix --smoke and full --resume "
            f"in the same --work-dir/--drive-dir."
        )


def _assert_export_smoke_matches(
    meta: Mapping[str, Any],
    *,
    expected_smoke: bool,
    artifact_path: Path,
) -> None:
    actual_smoke = bool(meta.get("smoke", False))
    if actual_smoke != bool(expected_smoke):
        raise ValueError(
            f"Refusing to reuse/resume {artifact_path.name}: checkpoint metadata has "
            f"smoke={actual_smoke!r}, but current run has smoke={bool(expected_smoke)!r}. "
            f"Do not mix --smoke and full --resume in the same --work-dir/--drive-dir."
        )


def _snapshot_oracle_weights(model: DanKSv5Net) -> dict[str, torch.Tensor]:
    return {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.startswith("oracle_critic.")
    }


def _assert_oracle_weights_unchanged(
    model: DanKSv5Net,
    oracle_before: Mapping[str, torch.Tensor],
    *,
    stage: str,
) -> None:
    cur_sd = model.state_dict()
    for k, orig_t in oracle_before.items():
        if not torch.equal(cur_sd[k].detach().cpu(), orig_t):
            raise AssertionError(
                f"PrivilegedOracleCriticV5 weight {k} mutated during supervised stage {stage!r}!"
            )


# ---------------------------------------------------------------------------
# Phase 2 Stages
# ---------------------------------------------------------------------------


def _stage_extract(
    *,
    data_dir: Path,
    manifest_path: Path,
    shards_root: Path,
    smoke: bool,
    num_workers: int,
    resume: bool,
) -> dict[str, Any]:
    kscb_path = data_dir / "kscb_clean.jsonl.gz"
    tc_train_path = data_dir / "tencent_room_train.jsonl"
    tc_val_path = data_dir / "tencent_room_val.jsonl"

    workers = 1 if smoke else max(1, int(num_workers))
    max_games = 4 if smoke else None
    shard_max_steps = 4000 if smoke else 40000

    summary: dict[str, Any] = {}

    kscb_train_dir = shards_root / "kscb_train_all"
    kscb_val_dir = shards_root / "kscb_val_all"
    kscb_win_dir = shards_root / "kscb_train_winner"

    pending_kscb_splits: dict[str, Path] = {}
    if not (resume and (kscb_train_dir / SHARDS_MANIFEST_FILENAME).is_file()):
        pending_kscb_splits["train"] = kscb_train_dir
    else:
        m_kt = json.loads(
            (kscb_train_dir / SHARDS_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        _assert_shard_manifest_matches(
            m_kt, expected_max_games=max_games, smoke=smoke, shard_name="kscb_train_all"
        )
        summary["kscb_train_all"] = m_kt

    if not (resume and (kscb_val_dir / SHARDS_MANIFEST_FILENAME).is_file()):
        pending_kscb_splits["val"] = kscb_val_dir
    else:
        m_kv = json.loads(
            (kscb_val_dir / SHARDS_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        _assert_shard_manifest_matches(
            m_kv, expected_max_games=max_games, smoke=smoke, shard_name="kscb_val_all"
        )
        summary["kscb_val_all"] = m_kv

    if pending_kscb_splits:
        t0 = time.perf_counter()
        kscb_manifests = extract_csr_shards_multi_split_v5(
            kscb_path,
            pending_kscb_splits,
            seat_filter="all_seats",
            manifest_path=manifest_path,
            max_games_per_split=max_games,
            num_workers=workers,
            shard_max_steps=shard_max_steps,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        if "train" in kscb_manifests:
            kscb_manifests["train"]["elapsed_sec"] = elapsed
            summary["kscb_train_all"] = kscb_manifests["train"]
        if "val" in kscb_manifests:
            kscb_manifests["val"]["elapsed_sec"] = elapsed
            summary["kscb_val_all"] = kscb_manifests["val"]

    if resume and (kscb_win_dir / SHARDS_MANIFEST_FILENAME).is_file():
        m_kw = json.loads(
            (kscb_win_dir / SHARDS_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        _assert_shard_manifest_matches(
            m_kw, expected_max_games=max_games, smoke=smoke, shard_name="kscb_train_winner"
        )
        summary["kscb_train_winner"] = m_kw
    else:
        t0 = time.perf_counter()
        win_info = filter_csr_shards_by_positive_return_v5(
            kscb_train_dir,
            kscb_win_dir,
            shard_max_steps=shard_max_steps,
        )
        win_info["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        summary["kscb_train_winner"] = win_info

    tc_specs: list[tuple[str, Path, str]] = [
        ("tencent_train_human", tc_train_path, "human_seats"),
        ("tencent_val_human", tc_val_path, "human_seats"),
        ("tencent_train_clean_winner", tc_train_path, "clean_winner_human"),
        ("tencent_val_clean_winner", tc_val_path, "clean_winner_human"),
    ]
    for name, src_path, seat_filter in tc_specs:
        out_dir = shards_root / name
        m_file = out_dir / SHARDS_MANIFEST_FILENAME
        if resume and m_file.is_file():
            m_tc = json.loads(m_file.read_text(encoding="utf-8"))
            _assert_shard_manifest_matches(
                m_tc, expected_max_games=max_games, smoke=smoke, shard_name=name
            )
            summary[name] = m_tc
            continue
        t0 = time.perf_counter()
        info = extract_csr_shards_v5_auto(
            src_path,
            out_dir,
            seat_filter=seat_filter,
            match_split=None,
            manifest_path=manifest_path,
            max_games=max_games,
            num_workers=workers,
            shard_max_steps=shard_max_steps,
        )
        info["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        summary[name] = info
    return summary


def _stage_kscb_pretrain(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    shards_root: Path,
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
    max_action_tokens: int,
    max_steps_per_batch: int,
    grad_accum_steps: int,
    seed: int,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    export_rel = Path("exports") / "v5_kscb_pretrain.pt"
    export_path = work_dir / export_rel
    if resume and _ensure_local_from_drive(export_path, drive_dir, export_rel):
        _, meta = load_full_checkpoint(export_path, map_location="cpu")
        _assert_export_smoke_matches(meta, expected_smoke=smoke, artifact_path=export_path)
        return {"skipped_existing": True, "export_path": str(export_path), "metadata": meta}

    _set_global_seed(seed)
    train_ds = CSRSupervisedDataset(shards_root / "kscb_train_all", for_training=True)
    val_ds = CSRSupervisedDataset(shards_root / "kscb_val_all", for_training=False)

    model = DanKSv5Net(ModelConfig(), deploy_only=False)
    oracle_before = _snapshot_oracle_weights(model)

    cfg = SupervisedConfig(
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps_per_batch,
        grad_accum_steps=grad_accum_steps,
        lr=2.5e-4,
        weight_decay=1e-2,
        label_smoothing=0.0,
        logit_l2_coef=1e-4,
        anchor_l2_coef=0.0,
        belief_coef=0.25,
        v_pub_coef=0.25,
        detach_v_pub=True,
        max_grad_norm=1.0,
        epochs=1 if smoke else 12,
        early_stop_patience=3,
        seed=seed,
    )
    ckpt_mgr = AtomicCheckpointManager(
        local_dir=work_dir / "ckpts" / "kscb_pretrain",
        remote_dir=(drive_dir / "ckpts" / "kscb_pretrain") if drive_dir is not None else None,
        min_delta=cfg.min_delta,
    )
    trainer = SupervisedTrainer(model, cfg, device=device)
    fit_info = trainer.fit(
        train_ds,
        val_ds,
        ckpt_manager=ckpt_mgr,
        resume=resume,
        max_batches_per_epoch=2 if smoke else None,
        max_val_batches=2 if smoke else None,
        run_metadata={"smoke": bool(smoke), "stage": "kscb_pretrain"},
    )
    final_val = trainer.evaluate_dataset(val_ds, max_batches=2 if smoke else None)
    _assert_oracle_weights_unchanged(model, oracle_before, stage="kscb_pretrain")

    meta = {
        "stage": "kscb_pretrain",
        "smoke": bool(smoke),
        "config": cfg.to_dict(),
        "best_val_nll": fit_info["best_val_nll"],
        "best_epoch": fit_info["best_epoch"],
        "global_step": fit_info["global_step"],
        "val_metrics": final_val,
        "oracle_critic_fresh_verified": True,
    }
    save_info = save_full_checkpoint(model, export_path, metadata=meta)
    _sync_if_drive(export_path, drive_dir, export_rel)
    del trainer, model
    _cleanup_cuda_memory()
    return {
        "skipped_existing": False,
        "export_path": str(export_path),
        "save_info": save_info,
        "fit": fit_info,
        "val_metrics": final_val,
    }


def _stage_hco_room_avg(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    shards_root: Path,
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
    max_action_tokens: int,
    max_steps_per_batch: int,
    grad_accum_steps: int,
    seed: int,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    export_rel = Path("exports") / "v5_hco_room_avg_deploy.pt"
    export_path = work_dir / export_rel
    if resume and _ensure_local_from_drive(export_path, drive_dir, export_rel):
        _, meta = load_deploy_checkpoint(export_path, map_location="cpu")
        _assert_export_smoke_matches(meta, expected_smoke=smoke, artifact_path=export_path)
        return {"skipped_existing": True, "export_path": str(export_path), "metadata": meta}

    pretrain_rel = Path("exports") / "v5_kscb_pretrain.pt"
    pretrain_path = work_dir / pretrain_rel
    if not _ensure_local_from_drive(pretrain_path, drive_dir, pretrain_rel):
        raise FileNotFoundError(
            f"kscb_pretrain checkpoint missing: {pretrain_path}. Run --stage kscb_pretrain first."
        )

    _set_global_seed(seed + 101)
    model, pretrain_meta = load_full_checkpoint(pretrain_path, map_location=device)
    if "smoke" in pretrain_meta:
        _assert_export_smoke_matches(
            pretrain_meta, expected_smoke=smoke, artifact_path=pretrain_path
        )
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    oracle_before = _snapshot_oracle_weights(model)

    train_ds = CSRSupervisedDataset(shards_root / "tencent_train_human", for_training=True)
    val_ds = CSRSupervisedDataset(shards_root / "tencent_val_human", for_training=False)

    cfg = SupervisedConfig(
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps_per_batch,
        grad_accum_steps=grad_accum_steps,
        lr=3e-5,
        weight_decay=1e-2,
        label_smoothing=0.03,
        logit_l2_coef=1e-4,
        anchor_l2_coef=1e-3,
        belief_coef=0.25,
        v_pub_coef=0.25,
        detach_v_pub=True,
        max_grad_norm=1.0,
        epochs=1 if smoke else 20,
        early_stop_patience=4,
        seed=seed + 101,
    )
    ckpt_mgr = AtomicCheckpointManager(
        local_dir=work_dir / "ckpts" / "hco_room_avg",
        remote_dir=(drive_dir / "ckpts" / "hco_room_avg") if drive_dir is not None else None,
        min_delta=cfg.min_delta,
    )
    trainer = SupervisedTrainer(model, cfg, device=device, anchor_state_dict=anchor_sd)
    fit_info = trainer.fit(
        train_ds,
        val_ds,
        ckpt_manager=ckpt_mgr,
        resume=resume,
        max_batches_per_epoch=2 if smoke else None,
        max_val_batches=2 if smoke else None,
        run_metadata={"smoke": bool(smoke), "stage": "hco_room_avg"},
    )

    platt = calibrate_temperature_platt(
        model,
        val_ds,
        device=device,
        max_action_tokens=max_action_tokens,
        max_steps=max_steps_per_batch,
    )
    bake_temperature_into_policy_head(model, platt["temperature"])
    post_cal_val = trainer.evaluate_dataset(val_ds, max_batches=2 if smoke else None)
    _assert_oracle_weights_unchanged(model, oracle_before, stage="hco_room_avg")

    meta = {
        "stage": "hco_room_avg",
        "smoke": bool(smoke),
        "model_role": "v5-HCO-RoomAvg",
        "source_pretrain": str(pretrain_path.name),
        "config": cfg.to_dict(),
        "best_val_nll_pre_platt": fit_info["best_val_nll"],
        "best_epoch": fit_info["best_epoch"],
        "platt_calibration": platt,
        "val_metrics_post_platt": post_cal_val,
    }
    deploy_info = model.export_deploy_checkpoint(export_path, metadata=meta)
    _sync_if_drive(export_path, drive_dir, export_rel)
    del trainer, model
    _cleanup_cuda_memory()
    return {
        "skipped_existing": False,
        "export_path": str(export_path),
        "deploy_info": deploy_info,
        "fit": fit_info,
        "platt_calibration": platt,
        "val_metrics_post_platt": post_cal_val,
    }


def _stage_hco_winner(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    shards_root: Path,
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
    max_action_tokens: int,
    max_steps_per_batch: int,
    grad_accum_steps: int,
    seed: int,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    export_rel = Path("exports") / "v5_hco_winner_deploy.pt"
    export_path = work_dir / export_rel
    if resume and _ensure_local_from_drive(export_path, drive_dir, export_rel):
        _, meta = load_deploy_checkpoint(export_path, map_location="cpu")
        _assert_export_smoke_matches(meta, expected_smoke=smoke, artifact_path=export_path)
        return {"skipped_existing": True, "export_path": str(export_path), "metadata": meta}

    pretrain_rel = Path("exports") / "v5_kscb_pretrain.pt"
    pretrain_path = work_dir / pretrain_rel
    if not _ensure_local_from_drive(pretrain_path, drive_dir, pretrain_rel):
        raise FileNotFoundError(
            f"kscb_pretrain checkpoint missing: {pretrain_path}. Run --stage kscb_pretrain first."
        )

    _set_global_seed(seed + 202)
    model, pretrain_meta = load_full_checkpoint(pretrain_path, map_location=device)
    if "smoke" in pretrain_meta:
        _assert_export_smoke_matches(
            pretrain_meta, expected_smoke=smoke, artifact_path=pretrain_path
        )
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    oracle_before = _snapshot_oracle_weights(model)

    tc_win_ds = CSRSupervisedDataset(shards_root / "tencent_train_clean_winner", for_training=True)
    kscb_win_ds = CSRSupervisedDataset(shards_root / "kscb_train_winner", for_training=True)
    train_ds = BalancedCSRDataset(
        primary=tc_win_ds,
        secondary=kscb_win_ds,
        secondary_to_primary_ratio=1.0,
    )
    val_ds = CSRSupervisedDataset(shards_root / "tencent_val_clean_winner", for_training=False)

    cfg = SupervisedConfig(
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps_per_batch,
        grad_accum_steps=grad_accum_steps,
        lr=3e-5,
        weight_decay=1e-2,
        label_smoothing=0.02,
        logit_l2_coef=1e-4,
        anchor_l2_coef=1e-3,
        belief_coef=0.25,
        v_pub_coef=0.25,
        detach_v_pub=True,
        max_grad_norm=1.0,
        epochs=1 if smoke else 16,
        early_stop_patience=4,
        seed=seed + 202,
    )
    ckpt_mgr = AtomicCheckpointManager(
        local_dir=work_dir / "ckpts" / "hco_winner",
        remote_dir=(drive_dir / "ckpts" / "hco_winner") if drive_dir is not None else None,
        min_delta=cfg.min_delta,
    )
    trainer = SupervisedTrainer(model, cfg, device=device, anchor_state_dict=anchor_sd)
    fit_info = trainer.fit(
        train_ds,
        val_ds,
        ckpt_manager=ckpt_mgr,
        resume=resume,
        max_batches_per_epoch=2 if smoke else None,
        max_val_batches=2 if smoke else None,
        run_metadata={"smoke": bool(smoke), "stage": "hco_winner"},
    )

    platt = calibrate_temperature_platt(
        model,
        val_ds,
        device=device,
        max_action_tokens=max_action_tokens,
        max_steps=max_steps_per_batch,
    )
    bake_temperature_into_policy_head(model, platt["temperature"])
    post_cal_val = trainer.evaluate_dataset(val_ds, max_batches=2 if smoke else None)
    _assert_oracle_weights_unchanged(model, oracle_before, stage="hco_winner")

    meta = {
        "stage": "hco_winner",
        "smoke": bool(smoke),
        "model_role": "v5-HCO-Winner",
        "source_pretrain": str(pretrain_path.name),
        "config": cfg.to_dict(),
        "best_val_nll_pre_platt": fit_info["best_val_nll"],
        "best_epoch": fit_info["best_epoch"],
        "platt_calibration": platt,
        "val_metrics_post_platt": post_cal_val,
    }
    deploy_info = model.export_deploy_checkpoint(export_path, metadata=meta)
    _sync_if_drive(export_path, drive_dir, export_rel)
    del trainer, model
    _cleanup_cuda_memory()
    return {
        "skipped_existing": False,
        "export_path": str(export_path),
        "deploy_info": deploy_info,
        "fit": fit_info,
        "platt_calibration": platt,
        "val_metrics_post_platt": post_cal_val,
    }


def _stage_bc_init(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    shards_root: Path,
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
    max_action_tokens: int,
    max_steps_per_batch: int,
    grad_accum_steps: int,
    seed: int,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    full_rel = Path("exports") / "v5_bc_init.pt"
    deploy_rel = Path("exports") / "v5_bc_deploy.pt"
    full_path = work_dir / full_rel
    deploy_path = work_dir / deploy_rel

    if (
        resume
        and _ensure_local_from_drive(full_path, drive_dir, full_rel)
        and _ensure_local_from_drive(deploy_path, drive_dir, deploy_rel)
    ):
        _, meta = load_full_checkpoint(full_path, map_location="cpu")
        _assert_export_smoke_matches(meta, expected_smoke=smoke, artifact_path=full_path)
        _, dep_meta = load_deploy_checkpoint(deploy_path, map_location="cpu")
        _assert_export_smoke_matches(dep_meta, expected_smoke=smoke, artifact_path=deploy_path)
        return {
            "skipped_existing": True,
            "full_path": str(full_path),
            "deploy_path": str(deploy_path),
            "metadata": meta,
        }

    pretrain_rel = Path("exports") / "v5_kscb_pretrain.pt"
    pretrain_path = work_dir / pretrain_rel
    if not _ensure_local_from_drive(pretrain_path, drive_dir, pretrain_rel):
        raise FileNotFoundError(
            f"kscb_pretrain checkpoint missing: {pretrain_path}. Run --stage kscb_pretrain first."
        )

    _set_global_seed(seed + 303)
    model, pretrain_meta = load_full_checkpoint(pretrain_path, map_location=device)
    if "smoke" in pretrain_meta:
        _assert_export_smoke_matches(
            pretrain_meta, expected_smoke=smoke, artifact_path=pretrain_path
        )
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    oracle_before = _snapshot_oracle_weights(model)

    tc_human_ds = CSRSupervisedDataset(shards_root / "tencent_train_human", for_training=True)
    kscb_all_ds = CSRSupervisedDataset(shards_root / "kscb_train_all", for_training=True)
    train_ds = BalancedCSRDataset(
        primary=tc_human_ds,
        secondary=kscb_all_ds,
        secondary_to_primary_ratio=2.0,
    )
    val_ds = CSRSupervisedDataset(shards_root / "tencent_val_human", for_training=False)

    cfg = SupervisedConfig(
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps_per_batch,
        grad_accum_steps=grad_accum_steps,
        lr=3e-5,
        weight_decay=1e-2,
        label_smoothing=0.0,
        logit_l2_coef=1e-4,
        anchor_l2_coef=2e-3,
        belief_coef=0.25,
        v_pub_coef=0.25,
        detach_v_pub=True,
        max_grad_norm=1.0,
        epochs=1 if smoke else 10,
        early_stop_patience=3,
        seed=seed + 303,
    )
    ckpt_mgr = AtomicCheckpointManager(
        local_dir=work_dir / "ckpts" / "bc_init",
        remote_dir=(drive_dir / "ckpts" / "bc_init") if drive_dir is not None else None,
        min_delta=cfg.min_delta,
    )
    trainer = SupervisedTrainer(model, cfg, device=device, anchor_state_dict=anchor_sd)
    fit_info = trainer.fit(
        train_ds,
        val_ds,
        ckpt_manager=ckpt_mgr,
        resume=resume,
        max_batches_per_epoch=2 if smoke else None,
        max_val_batches=2 if smoke else None,
        run_metadata={"smoke": bool(smoke), "stage": "bc_init"},
    )
    val_metrics = trainer.evaluate_dataset(val_ds, max_batches=2 if smoke else None)
    _assert_oracle_weights_unchanged(model, oracle_before, stage="bc_init")

    meta = {
        "stage": "bc_init",
        "smoke": bool(smoke),
        "model_role": "v5-BC-Init",
        "source_pretrain": str(pretrain_path.name),
        "config": cfg.to_dict(),
        "best_val_nll": fit_info["best_val_nll"],
        "best_epoch": fit_info["best_epoch"],
        "val_metrics": val_metrics,
        "oracle_critic_fresh_verified": True,
    }
    full_info = save_full_checkpoint(model, full_path, metadata=meta)
    deploy_info = model.export_deploy_checkpoint(deploy_path, metadata=meta)
    _sync_if_drive(full_path, drive_dir, full_rel)
    _sync_if_drive(deploy_path, drive_dir, deploy_rel)
    del trainer, model
    _cleanup_cuda_memory()
    return {
        "skipped_existing": False,
        "full_path": str(full_path),
        "deploy_path": str(deploy_path),
        "full_info": full_info,
        "deploy_info": deploy_info,
        "fit": fit_info,
        "val_metrics": val_metrics,
    }


def _stage_eval(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    data_dir: Path,
    manifest_path: Path,
    canary_path: Path,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    blind_47_path = data_dir / "room_blind_test_47.jsonl"
    blind_100_path = data_dir / "room_blind_test_100.jsonl"
    eval_max_games = 4 if smoke else None

    model_specs: list[tuple[str, str]] = [
        ("v5_hco_room_avg", "v5_hco_room_avg_deploy.pt"),
        ("v5_hco_winner", "v5_hco_winner_deploy.pt"),
        ("v5_bc_deploy", "v5_bc_deploy.pt"),
    ]

    models_report: dict[str, Any] = {}
    for model_name, fname in model_specs:
        rel = Path("exports") / fname
        local_ckpt = work_dir / rel
        if not _ensure_local_from_drive(local_ckpt, drive_dir, rel):
            raise FileNotFoundError(
                f"Deploy checkpoint missing for eval: {local_ckpt}. Run training stages first."
            )
        model, ckpt_meta = load_deploy_checkpoint(local_ckpt, map_location=device)
        t0 = time.perf_counter()
        res_47 = evaluate_blind_dataset(
            model,
            blind_47_path,
            device=device,
            max_games=eval_max_games,
            seat_filter="human_seats",
            manifest_path=manifest_path,
        )
        res_100 = evaluate_blind_dataset(
            model,
            blind_100_path,
            device=device,
            max_games=eval_max_games,
            seat_filter="human_seats",
            manifest_path=manifest_path,
        )
        res_canary = evaluate_canary_9(
            model,
            canary_path=canary_path,
            device=device,
        )
        belief_w_diag = compute_per_action_belief_weight_diagnostics(model)
        models_report[model_name] = {
            "checkpoint": str(local_ckpt),
            "deploy_params": int(model.parameter_counts()["deploy_total"]),
            "deploy_metadata": ckpt_meta,
            "blind_47": res_47,
            "blind_100": res_100,
            "canary_9": res_canary,
            "per_action_belief_diagnostics": belief_w_diag,
            "eval_elapsed_sec": round(time.perf_counter() - t0, 3),
        }
        del model
        _cleanup_cuda_memory()

    scorecard: dict[str, Any] = _sanitize_json_payload(
        {
            "schema": "danks_v5_phase2_scorecard_v1",
            "schema_version": SCHEMA_VERSION,
            "smoke": bool(smoke),
            "device": str(device),
            "blind_47_path": str(blind_47_path),
            "blind_100_path": str(blind_100_path),
            "canary_path": str(canary_path),
            "models": models_report,
        }
    )
    scorecard_path = work_dir / SCORECARD_FILENAME
    _atomic_save_json(scorecard_path, scorecard)
    _sync_if_drive(scorecard_path, drive_dir, SCORECARD_FILENAME)
    return scorecard


def run_phase2_pipeline(
    *,
    work_dir: str | Path,
    drive_dir: str | Path | None = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_path: str | Path | None = None,
    canary_path: str | Path | None = None,
    stage: str = "all",
    smoke: bool = False,
    amp_dtype: str = "auto",
    use_amp: bool = True,
    device: str = "auto",
    max_action_tokens: int | None = None,
    max_steps_per_batch: int | None = None,
    grad_accum_steps: int | None = None,
    num_workers: int = 4,
    seed: int = 20261206,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute one or all DanKS v5.0 Phase 2 stages with local SSD caching and atomic Drive sync."""
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage={stage!r}; expected one of {VALID_STAGES}")

    w_dir = Path(work_dir)
    w_dir.mkdir(parents=True, exist_ok=True)
    d_dir = Path(drive_dir) if drive_dir is not None else None
    if d_dir is not None:
        d_dir.mkdir(parents=True, exist_ok=True)

    dt_dir = Path(data_dir)
    m_path = Path(manifest_path) if manifest_path is not None else (dt_dir / "data_manifest.json")
    c_path = Path(canary_path) if canary_path is not None else (dt_dir / "canary_9_cases.json")
    shards_root = w_dir / "shards"
    target_device = _resolve_device(device)
    eff_tokens, eff_steps, eff_accum = _resolve_batch_budget(
        target_device,
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps_per_batch,
        grad_accum_steps=grad_accum_steps,
    )

    stages_to_run = (
        ("extract", "kscb_pretrain", "hco_room_avg", "hco_winner", "bc_init", "eval")
        if stage == "all"
        else (stage,)
    )

    results: dict[str, Any] = {
        "work_dir": str(w_dir),
        "drive_dir": None if d_dir is None else str(d_dir),
        "device": str(target_device),
        "smoke": bool(smoke),
        "effective_budget": {
            "max_action_tokens": eff_tokens,
            "max_steps_per_batch": eff_steps,
            "grad_accum_steps": eff_accum,
        },
        "stages": {},
    }

    for st in stages_to_run:
        if st == "extract":
            results["stages"][st] = _stage_extract(
                data_dir=dt_dir,
                manifest_path=m_path,
                shards_root=shards_root,
                smoke=smoke,
                num_workers=num_workers,
                resume=resume,
            )
        elif st == "kscb_pretrain":
            results["stages"][st] = _stage_kscb_pretrain(
                work_dir=w_dir,
                drive_dir=d_dir,
                shards_root=shards_root,
                device=target_device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_action_tokens=eff_tokens,
                max_steps_per_batch=eff_steps,
                grad_accum_steps=eff_accum,
                seed=seed,
                smoke=smoke,
                resume=resume,
            )
        elif st == "hco_room_avg":
            results["stages"][st] = _stage_hco_room_avg(
                work_dir=w_dir,
                drive_dir=d_dir,
                shards_root=shards_root,
                device=target_device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_action_tokens=eff_tokens,
                max_steps_per_batch=eff_steps,
                grad_accum_steps=eff_accum,
                seed=seed,
                smoke=smoke,
                resume=resume,
            )
        elif st == "hco_winner":
            results["stages"][st] = _stage_hco_winner(
                work_dir=w_dir,
                drive_dir=d_dir,
                shards_root=shards_root,
                device=target_device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_action_tokens=eff_tokens,
                max_steps_per_batch=eff_steps,
                grad_accum_steps=eff_accum,
                seed=seed,
                smoke=smoke,
                resume=resume,
            )
        elif st == "bc_init":
            results["stages"][st] = _stage_bc_init(
                work_dir=w_dir,
                drive_dir=d_dir,
                shards_root=shards_root,
                device=target_device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_action_tokens=eff_tokens,
                max_steps_per_batch=eff_steps,
                grad_accum_steps=eff_accum,
                seed=seed,
                smoke=smoke,
                resume=resume,
            )
        elif st == "eval":
            results["stages"][st] = _stage_eval(
                work_dir=w_dir,
                drive_dir=d_dir,
                data_dir=dt_dir,
                manifest_path=m_path,
                canary_path=c_path,
                device=target_device,
                smoke=smoke,
            )

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="DanKS v5.0-M Phase 2 Supervised HCO + BC Warm-Start + Blind/Canary Evaluator."
    )
    ap.add_argument("--work-dir", type=Path, required=True, help="Local SSD working directory.")
    ap.add_argument(
        "--drive-dir",
        type=Path,
        default=None,
        help="Optional persistent Google Drive sync directory.",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Phase 0 data_clean directory (read-only; defaults to versions/v4/data_clean).",
    )
    ap.add_argument("--manifest-path", type=Path, default=None)
    ap.add_argument("--canary-path", type=Path, default=None)
    ap.add_argument(
        "--stage",
        type=str,
        choices=VALID_STAGES,
        default="all",
        help="Pipeline stage to execute.",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast 4-game, 2-batch smoke test verifying end-to-end correctness.",
    )
    ap.add_argument(
        "--amp-dtype",
        type=str,
        choices=("auto", "bfloat16", "bf16", "float16", "fp16", "float32", "fp32"),
        default="auto",
    )
    ap.add_argument("--no-amp", action="store_true", help="Disable CUDA AMP.")
    ap.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    ap.add_argument(
        "--max-action-tokens",
        type=int,
        default=None,
        help="Auto: 32768 on >=12GB GPU/CPU, 8192 on <12GB GPU.",
    )
    ap.add_argument(
        "--max-steps-per-batch",
        type=int,
        default=None,
        help="Auto: 512 on >=12GB GPU/CPU, 128 on <12GB GPU.",
    )
    ap.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help="Auto: 1 on >=12GB GPU/CPU, 4 on <12GB GPU.",
    )
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted epochs and reuse already-completed shards/exports.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    res = run_phase2_pipeline(
        work_dir=args.work_dir,
        drive_dir=args.drive_dir,
        data_dir=args.data_dir,
        manifest_path=args.manifest_path,
        canary_path=args.canary_path,
        stage=args.stage,
        smoke=bool(args.smoke),
        amp_dtype=args.amp_dtype,
        use_amp=not bool(args.no_amp),
        device=args.device,
        max_action_tokens=args.max_action_tokens,
        max_steps_per_batch=args.max_steps_per_batch,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=bool(args.resume),
    )
    summary: dict[str, Any] = {
        "work_dir": res["work_dir"],
        "drive_dir": res["drive_dir"],
        "device": res["device"],
        "smoke": res["smoke"],
        "effective_budget": res["effective_budget"],
        "stages_completed": list(res["stages"].keys()),
    }
    if "eval" in res["stages"]:
        summary["eval_overview"] = {
            m: {
                "blind_47_mc_top1": round(info["blind_47"]["multi_choice_top1_acc"], 4),
                "blind_47_mc_top3": round(info["blind_47"]["multi_choice_top3_acc"], 4),
                "blind_47_mc_nll": round(info["blind_47"]["multi_choice_nll"], 4),
                "blind_100_mc_top1": round(info["blind_100"]["multi_choice_top1_acc"], 4),
                "blind_100_mc_top3": round(info["blind_100"]["multi_choice_top3_acc"], 4),
                "blind_100_mc_nll": round(info["blind_100"]["multi_choice_nll"], 4),
                "canary_9_passed": f"{info['canary_9']['passed_count']}/{info['canary_9']['total']}",
                "belief16_rms": info["per_action_belief_diagnostics"].get("belief_16_weight_rms"),
            }
            for m, info in res["stages"]["eval"]["models"].items()
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "DEFAULT_DATA_DIR",
    "FULL_TRAIN_CHECKPOINT_FORMAT",
    "SCORECARD_FILENAME",
    "VALID_STAGES",
    "build_arg_parser",
    "extract_csr_shards_multi_split_v5",
    "extract_csr_shards_v5_auto",
    "filter_csr_shards_by_positive_return_v5",
    "load_full_checkpoint",
    "main",
    "run_phase2_pipeline",
    "save_full_checkpoint",
]

if __name__ == "__main__":
    raise SystemExit(main())
