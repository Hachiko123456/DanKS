"""0-GPU CPU multiprocess KSCB feature shard extractor and GPU-ready shard dataset.

Pre-extracts engine-verified KSCB human Guandan decisions into compact
``.npz`` shards (fp16 features + int8 human slot + float32 grade return + uint8
tactical slice flags) with a SHA-256 verified ``shards_manifest.json``.

Designed to run on free Kaggle 0-GPU CPU sessions (0.0 GPU hours consumed) so
downstream Stage 2A T4x2 calibration and Stage 2B online PPO human anchoring
saturate both GPUs without waiting on CPU candidate retrieval.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.cards import card_rank, heart_level_card, rank_strength
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.rules import is_bomb_kind, normalize_kind
from DanKS.retrieval.scoring import BREAK_PENALTY_PROFILES, ScoreWeights
from DanKS.training.featurizer import featurize_topk
from DanKS.training.kscb_replay import (
    PINNED_KSCB_COMMIT,
    PINNED_KSCB_SHA256,
    match_split,
    replay_kscb_round,
    sha256_file,
)
from DanKS.training.schema import (
    ACTION_KINDS,
    ACTION_KIND_DIM,
    CANDIDATE_DIM,
    CARD_DIM,
    FEATURE_VERSION,
    HISTORY_EVENT_DIM,
    HISTORY_LENGTH,
    STATE_DIM,
    STATE_PUBLIC_COUNTS_OFFSET,
    STATE_TRICK_KIND_OFFSET,
    TOPK,
    TRICK_KINDS,
)


SHARD_MANIFEST_SCHEMA = "danks_kscb_shards_v1"

FLAG_LEAD = 1 << 0
FLAG_BOMB = 1 << 1
FLAG_PLAY = 1 << 2
FLAG_NON_LEVEL2 = 1 << 3
FLAG_LEVEL_A = 1 << 4
FLAG_TRIBUTE = 1 << 5
FLAG_NON_TRIVIAL = 1 << 6


def _encode_flags(
    *,
    is_lead: bool,
    is_bomb: bool,
    is_play: bool,
    level: str,
    tribute_kind: str,
    valid_count: int,
) -> int:
    f = 0
    if is_lead:
        f |= FLAG_LEAD
    if is_bomb:
        f |= FLAG_BOMB
    if is_play:
        f |= FLAG_PLAY
    if level != "2":
        f |= FLAG_NON_LEVEL2
    if level == "A":
        f |= FLAG_LEVEL_A
    if tribute_kind in {"single", "double", "anti"}:
        f |= FLAG_TRIBUTE
    if valid_count > 1:
        f |= FLAG_NON_TRIVIAL
    return f


def _is_gzip_file(path: Path) -> bool:
    with path.open("rb") as handle:
        return handle.read(2) == b"\x1f\x8b"


def _open_kscb_text(path: Path):
    if _is_gzip_file(path):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def _safe_fp16(arr: np.ndarray) -> np.ndarray:
    arr32 = np.asarray(arr, dtype=np.float32)
    arr32 = np.nan_to_num(arr32, nan=0.0, posinf=65000.0, neginf=-65000.0)
    return np.clip(arr32, -65000.0, 65000.0).astype(np.float16)


def _structural_match_key(action: Any, wild_card: str | None) -> tuple[Any, ...]:
    kind = normalize_kind(action.kind)
    if kind == "PASS":
        return ("PASS",)
    wild_used = sum(1 for c in action.cards if c == wild_card) if wild_card else 0
    if kind == "TriplePlus":
        kicker = StructuralCandidateRanker._natural_triple_plus_kicker_rank(action, wild_card)
        if kicker is None:
            kicker = ",".join(sorted(card_rank(c) for c in action.cards))
        return (kind, action.rank, len(action.cards), kicker, wild_used)
    return (kind, action.rank, len(action.cards), wild_used)


def _match_human_slot(ranked: list[Any], human_action: Any, *, cur_rank: str | None = None) -> int | None:
    for idx, item in enumerate(ranked):
        if item.action.index == human_action.index:
            return idx
    h_kind = normalize_kind(human_action.kind)
    h_cards = tuple(sorted(human_action.cards))
    for idx, item in enumerate(ranked):
        if normalize_kind(item.action.kind) == h_kind and tuple(sorted(item.action.cards)) == h_cards:
            return idx
    # Structural equivalence fallback (e.g., suit-deduped Pair/Triple/Straight with same wild count).
    wild_card = heart_level_card(cur_rank) if cur_rank else None
    h_skey = _structural_match_key(human_action, wild_card)
    for idx, item in enumerate(ranked):
        if _structural_match_key(item.action, wild_card) == h_skey:
            return idx
    return None


def _train_quality_reject_reason(dec: Any) -> str | None:
    """Filter losing-team and glaringly bad human decisions on the train split."""
    if not dec.value_valid or dec.value_target is None or float(dec.value_target) <= 0.0:
        return "loser"
    h_action = dec.human_action
    h_kind = normalize_kind(h_action.kind)
    hand_len = len(dec.hand)
    is_finish = h_kind != "PASS" and len(h_action.cards) >= hand_len
    if is_finish:
        return None
    ctx = dec.context
    is_lead = normalize_kind(ctx.current_kind) == "Lead"
    opp_counts = [int(ctx.public_counts[rel]) for rel in (1, 3) if int(ctx.public_counts[rel]) > 0]
    min_opp = min(opp_counts) if opp_counts else 0

    # 1. Bad non-finish teammate overcall when PASS is legal:
    #    Drop bombing partner, stepping on a short partner (<=8 cards), or topping
    #    partner's high control card (>0.72). KEEP winning-team smooth 顺牌 plays
    #    when partner still has >=10 cards and leads a small card (<=0.45), or when
    #    the actor is racing clearly ahead on a non-high partner card.
    partner_seat = (int(ctx.my_seat) + 2) % 4
    if (
        not is_lead
        and ctx.last_player is not None
        and int(ctx.last_player) == partner_seat
        and h_kind != "PASS"
        and any(normalize_kind(a.kind) == "PASS" for a in dec.legal_actions)
    ):
        partner_cards = int(ctx.public_counts[2])
        cur_kind = normalize_kind(ctx.current_kind)
        if is_bomb_kind(cur_kind):
            trick_strength = 1.0
        elif ctx.current_rank:
            trick_strength = rank_strength(ctx.current_rank, dec.level, ctx.remaining_detail)
        else:
            trick_strength = 0.5
        keep_smooth_follow = (
            not is_bomb_kind(h_kind)
            and (
                (partner_cards >= 10 and trick_strength <= 0.45)
                or (partner_cards >= 10 and hand_len <= partner_cards - 4 and hand_len <= 10 and trick_strength <= 0.72)
                or (partner_cards == 9 and hand_len <= partner_cards - 3 and trick_strength <= 0.45)
            )
        )
        if not keep_smooth_follow:
            return "partner_oc"

    # 2. Feeding a low/mid single on free lead when an opponent has 1 card left and combos exist.
    if is_lead and min_opp == 1 and h_kind == "Single":
        has_non_single = any(normalize_kind(a.kind) not in ("PASS", "Single") for a in dec.legal_actions)
        if has_non_single:
            strength = rank_strength(h_action.rank, dec.level) if h_action.rank else 0.0
            if strength < 0.78:
                return "opp1_single"

    # 3. Unpressured early bomb (hand >= 18, min_opp >= 12, non-finishing).
    if is_bomb_kind(h_kind) and hand_len >= 18 and min_opp >= 12:
        return "early_bomb"

    return None


# Worker-local singleton ranker for ProcessPoolExecutor
_WORKER_RANKER: StructuralCandidateRanker | None = None
_WORKER_SKIP_TRIVIAL: bool = True
_WORKER_QUALITY_FILTER: str = "none"


def _init_extract_worker(
    budget_sec: float,
    max_partitions: int,
    skip_trivial: bool,
    quality_filter: str = "none",
) -> None:
    global _WORKER_RANKER, _WORKER_SKIP_TRIVIAL, _WORKER_QUALITY_FILTER
    os.environ["PYTHONHASHSEED"] = "0"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    _WORKER_SKIP_TRIVIAL = bool(skip_trivial)
    _WORKER_QUALITY_FILTER = str(quality_filter or "none")
    budget = RetrievalBudget.realtime(time_budget_sec=budget_sec) if budget_sec > 0 else None
    _WORKER_RANKER = StructuralCandidateRanker(
        max_partitions=max_partitions,
        break_profile=BREAK_PENALTY_PROFILES["default"],
        weights=ScoreWeights(),
        budget=budget,
    )


def _extract_match_batch(task: tuple[list[str], dict[str, int]]) -> dict[str, Any]:
    """Process a batch of raw KSCB JSON lines inside one CPU worker.

    ``remaining_by_split`` bounds work per split (<=0 means unlimited) so
    workers stop ranking as soon as the requested split quota is reached.
    """
    assert _WORKER_RANKER is not None
    raw_lines, remaining_by_split = task
    ranker = _WORKER_RANKER
    skip_trivial = _WORKER_SKIP_TRIVIAL

    by_split: dict[str, list[dict[str, Any]]] = {}
    stats = Counter()

    for line in raw_lines:
        match = json.loads(line)
        sample_id = str(match["sample_id"])
        split = match_split(sample_id)
        cap = remaining_by_split.get(split, 0)
        if split in remaining_by_split and cap > 0 and len(by_split.get(split, ())) >= cap:
            continue
        rounds = match.get("rounds") or match.get("games") or []
        stats["matches"] += 1
        for round_idx, round_obj in enumerate(rounds):
            if cap > 0 and len(by_split.get(split, ())) >= cap:
                break
            res = replay_kscb_round(
                sample_id,
                round_idx,
                round_obj,
                build_observations=True,
            )
            stats["rounds_total"] += 1
            if not res.ok:
                stats[f"round_fail_{res.reason}"] += 1
                continue
            stats["rounds_ok"] += 1
            for dec in res.decisions:
                if cap > 0 and len(by_split.get(split, ())) >= cap:
                    break
                stats[f"dec_total_{split}"] += 1
                if split == "train" and _WORKER_QUALITY_FILTER == "winner_clean":
                    reject_reason = _train_quality_reject_reason(dec)
                    if reject_reason is not None:
                        stats[f"filter_drop_{reject_reason}"] += 1
                        continue
                ranked = ranker.rank(list(dec.hand), dec.legal_actions, dec.context, top_k=TOPK)
                if not ranked:
                    continue
                valid_count = len(ranked)
                slot = _match_human_slot(ranked, dec.human_action, cur_rank=dec.level)
                if slot is None:
                    stats[f"dec_uncovered_{split}"] += 1
                    continue
                stats[f"dec_covered_{split}"] += 1
                if skip_trivial and valid_count <= 1:
                    stats[f"dec_trivial_skipped_{split}"] += 1
                    continue

                state, candidates, mask = featurize_topk(list(dec.hand), dec.context, ranked, top_k=TOPK)
                is_lead = normalize_kind(dec.context.current_kind) == "Lead"
                h_kind = normalize_kind(dec.human_action.kind)
                is_play = h_kind != "PASS"
                is_bomb = is_bomb_kind(h_kind)
                flags = _encode_flags(
                    is_lead=is_lead,
                    is_bomb=is_bomb,
                    is_play=is_play,
                    level=dec.level,
                    tribute_kind=dec.tribute_kind,
                    valid_count=valid_count,
                )
                by_split.setdefault(split, []).append(
                    {
                        "state": _safe_fp16(state),
                        "candidates": _safe_fp16(candidates),
                        "mask": (mask > 0.5).astype(np.uint8),
                        "history": _safe_fp16(dec.history),
                        "action": np.int8(slot),
                        "returns": np.float32(dec.value_target if dec.value_valid and dec.value_target is not None else 0.0),
                        "return_mask": np.uint8(1 if dec.value_valid and dec.value_target is not None else 0),
                        "flags": np.uint8(flags),
                    }
                )
                stats[f"dec_kept_{split}"] += 1

    packed: dict[str, dict[str, np.ndarray]] = {}
    for split, rows in by_split.items():
        if not rows:
            continue
        packed[split] = {
            "state": np.stack([r["state"] for r in rows], axis=0),
            "candidates": np.stack([r["candidates"] for r in rows], axis=0),
            "mask": np.stack([r["mask"] for r in rows], axis=0),
            "history": np.stack([r["history"] for r in rows], axis=0),
            "action": np.asarray([r["action"] for r in rows], dtype=np.int8),
            "returns": np.asarray([r["returns"] for r in rows], dtype=np.float32),
            "return_mask": np.asarray([r["return_mask"] for r in rows], dtype=np.uint8),
            "flags": np.asarray([r["flags"] for r in rows], dtype=np.uint8),
        }
    return {"packed": packed, "stats": dict(stats)}


class _ShardAccumulator:
    _KEYS = ("state", "candidates", "mask", "history", "action", "returns", "return_mask", "flags")

    def __init__(self, split: str, out_dir: Path, shard_size: int, max_decisions: int) -> None:
        self.split = split
        self.out_dir = out_dir
        self.shard_size = max(1, int(shard_size))
        self.max_decisions = int(max_decisions)  # <=0 means unlimited
        self._buf: dict[str, list[np.ndarray]] = {k: [] for k in self._KEYS}
        self._buf_rows = 0
        self.total_written = 0
        self.shard_index = 0
        self.files: list[dict[str, Any]] = []
        self.flag_counts: Counter[str] = Counter()

    def is_full(self) -> bool:
        return self.max_decisions > 0 and (self.total_written + self._buf_rows) >= self.max_decisions

    def append(self, block: dict[str, np.ndarray]) -> None:
        if self.is_full():
            return
        n = int(block["action"].shape[0])
        if n == 0:
            return
        if self.max_decisions > 0:
            rem = self.max_decisions - (self.total_written + self._buf_rows)
            if rem <= 0:
                return
            if n > rem:
                block = {k: v[:rem] for k, v in block.items()}
                n = rem
        for k in self._KEYS:
            self._buf[k].append(block[k])
        self._buf_rows += n
        if self._buf_rows >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if self._buf_rows == 0:
            return
        merged = {k: np.concatenate(self._buf[k], axis=0) for k in self._KEYS}
        for k in self._KEYS:
            self._buf[k].clear()
        self._buf_rows = 0

        # Emit in exact shard_size slices if oversized
        total = int(merged["action"].shape[0])
        for start in range(0, total, self.shard_size):
            end = min(total, start + self.shard_size)
            chunk = {k: v[start:end] for k, v in merged.items()}
            fname = f"{self.split}_{self.shard_index:04d}.npz"
            fpath = self.out_dir / fname
            tmp = self.out_dir / f".{fname}.{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **chunk)
            tmp.replace(fpath)
            rows_n = end - start
            flags = chunk["flags"]
            self.flag_counts["total"] += rows_n
            self.flag_counts["lead"] += int(np.count_nonzero(flags & FLAG_LEAD))
            self.flag_counts["bomb"] += int(np.count_nonzero(flags & FLAG_BOMB))
            self.flag_counts["play"] += int(np.count_nonzero(flags & FLAG_PLAY))
            self.flag_counts["non_level2"] += int(np.count_nonzero(flags & FLAG_NON_LEVEL2))
            self.flag_counts["level_A"] += int(np.count_nonzero(flags & FLAG_LEVEL_A))
            self.flag_counts["tribute"] += int(np.count_nonzero(flags & FLAG_TRIBUTE))
            self.flag_counts["value_valid"] += int(np.count_nonzero(chunk["return_mask"]))
            self.files.append(
                {
                    "file": fname,
                    "split": self.split,
                    "rows": rows_n,
                    "bytes": fpath.stat().st_size,
                    "sha256": sha256_file(fpath),
                }
            )
            self.total_written += rows_n
            self.shard_index += 1


def extract_kscb_shards(
    *,
    dataset_path: str | Path,
    output_dir: str | Path,
    splits: tuple[str, ...] = ("train", "val"),
    max_train_decisions: int = 300000,
    max_val_decisions: int = 25000,
    max_test_decisions: int = 0,
    shard_size: int = 10000,
    num_workers: int = 4,
    matches_per_task: int = 4,
    retrieval_budget_sec: float = 1.0,
    max_partitions: int = 8,
    skip_trivial: bool = True,
    quality_filter: str = "none",
    max_hours: float = 8.0,
    expected_sha256: str | None = PINNED_KSCB_SHA256,
) -> dict[str, Any]:
    """Extract KSCB human decisions into verified ``.npz`` shards."""
    if quality_filter not in ("none", "winner_clean"):
        raise ValueError(f"Unsupported quality_filter={quality_filter!r}; expected 'none' or 'winner_clean'")
    started = time.monotonic()
    deadline = started + float(max_hours) * 3600.0
    dataset_path = Path(dataset_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    actual_sha = sha256_file(dataset_path)
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"KSCB SHA-256 mismatch: {actual_sha} != {expected_sha256}")

    target_splits = set(splits)
    limits = {"train": max_train_decisions, "val": max_val_decisions, "test": max_test_decisions}
    accumulators = {
        sp: _ShardAccumulator(sp, out_dir, shard_size=shard_size, max_decisions=limits.get(sp, 0))
        for sp in splits
    }

    # Partition raw match lines BY SPLIT so already-full splits never waste CPU work!
    lines_by_split: dict[str, list[str]] = {sp: [] for sp in splits}
    with _open_kscb_text(dataset_path) as stream:
        for line in stream:
            if not line.strip():
                continue
            obj = json.loads(line)
            sp = match_split(str(obj["sample_id"]))
            if sp in lines_by_split:
                lines_by_split[sp].append(line)

    task_size = max(1, int(matches_per_task))
    batches_by_split: dict[str, list[list[str]]] = {
        sp: [lines_by_split[sp][i : i + task_size] for i in range(0, len(lines_by_split[sp]), task_size)]
        for sp in splits
    }
    split_cursor: dict[str, int] = {sp: 0 for sp in splits}
    split_rr = list(splits)
    rr_idx = 0

    def _next_active_task() -> tuple[list[str], dict[str, int]] | None:
        nonlocal rr_idx
        for _ in range(len(split_rr)):
            sp = split_rr[rr_idx % len(split_rr)]
            rr_idx += 1
            acc = accumulators[sp]
            if acc.is_full():
                continue
            cur_i = split_cursor[sp]
            sp_batches = batches_by_split[sp]
            if cur_i >= len(sp_batches):
                continue
            split_cursor[sp] = cur_i + 1
            rem = (acc.max_decisions - (acc.total_written + acc._buf_rows)) if acc.max_decisions > 0 else 0
            return sp_batches[cur_i], {sp: rem}
        return None

    agg_stats: Counter[str] = Counter()
    stopped_early = False

    def _consume_result(res: dict[str, Any]) -> bool:
        agg_stats.update(res["stats"])
        for sp, block in res["packed"].items():
            if sp in accumulators:
                accumulators[sp].append(block)
        if all(acc.is_full() for acc in accumulators.values()):
            return True
        if time.monotonic() >= deadline:
            return True
        return False

    if num_workers <= 0:
        _init_extract_worker(retrieval_budget_sec, max_partitions, skip_trivial, quality_filter)
        while True:
            if time.monotonic() >= deadline:
                stopped_early = True
                break
            task = _next_active_task()
            if task is None:
                break
            done = _consume_result(_extract_match_batch(task))
            if done:
                stopped_early = time.monotonic() >= deadline
                break
    else:
        ctx_mp = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=int(num_workers),
            mp_context=ctx_mp,
            initializer=_init_extract_worker,
            initargs=(retrieval_budget_sec, max_partitions, skip_trivial, quality_filter),
        ) as pool:
            inflight = []
            max_inflight = max(2, int(num_workers) * 2)
            while True:
                while len(inflight) < max_inflight and time.monotonic() < deadline and not all(
                    acc.is_full() for acc in accumulators.values()
                ):
                    task = _next_active_task()
                    if task is None:
                        break
                    inflight.append(pool.submit(_extract_match_batch, task))
                if not inflight:
                    break
                fut = inflight.pop(0)
                done = _consume_result(fut.result())
                if agg_stats["matches"] % 20 == 0:
                    elapsed = time.monotonic() - started
                    kept_str = ", ".join(
                        f"{sp}={acc.total_written + acc._buf_rows}" for sp, acc in accumulators.items()
                    )
                    print(
                        f"[kscb-extract] matches={agg_stats['matches']} rounds_ok={agg_stats['rounds_ok']} "
                        f"{kept_str} elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                if done:
                    stopped_early = time.monotonic() >= deadline
                    for pending in inflight:
                        pending.cancel()
                    break

    for acc in accumulators.values():
        acc.flush()

    elapsed_sec = round(time.monotonic() - started, 2)
    manifest = {
        "schema": SHARD_MANIFEST_SCHEMA,
        "pinned_kscb_commit": PINNED_KSCB_COMMIT,
        "dataset_sha256": actual_sha,
        "feature_version": FEATURE_VERSION,
        "state_dim": STATE_DIM,
        "candidate_dim": CANDIDATE_DIM,
        "topk": TOPK,
        "history_length": HISTORY_LENGTH,
        "history_event_dim": HISTORY_EVENT_DIM,
        "retrieval_budget_sec": retrieval_budget_sec,
        "max_partitions": max_partitions,
        "skip_trivial": skip_trivial,
        "quality_filter": quality_filter,
        "stopped_early": stopped_early,
        "elapsed_sec": elapsed_sec,
        "stats": dict(sorted(agg_stats.items())),
        "splits": {
            sp: {
                "rows": acc.total_written,
                "shards": len(acc.files),
                "flag_counts": dict(acc.flag_counts),
            }
            for sp, acc in accumulators.items()
        },
        "files": [f for acc in accumulators.values() for f in acc.files],
    }
    manifest_path = out_dir / "shards_manifest.json"
    tmp_m = out_dir / f".shards_manifest.{os.getpid()}.tmp"
    tmp_m.write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)
    return manifest


class KSCBShardDataset:
    """In-memory fp16 shard store with tactical slice weighting for GPU alignment & PPO anchoring."""

    def __init__(
        self,
        *,
        state: np.ndarray,
        candidates: np.ndarray,
        mask: np.ndarray,
        history: np.ndarray,
        action: np.ndarray,
        returns: np.ndarray,
        return_mask: np.ndarray,
        flags: np.ndarray,
        bomb_weight: float = 2.0,
        lead_weight: float = 1.5,
        play_weight: float = 1.25,
        non_level2_weight: float = 1.20,
        tribute_weight: float = 1.20,
        opening_single_weight: float = 1.0,
        max_weight: float = 4.0,
    ) -> None:
        self.state = state
        self.candidates = candidates
        self.mask = mask
        self.history = history
        self.action = action
        self.returns = returns
        self.return_mask = return_mask
        self.flags = flags

        w = np.ones(len(action), dtype=np.float32)
        if bomb_weight != 1.0:
            w = np.where((flags & FLAG_BOMB) != 0, w * float(bomb_weight), w)
        if lead_weight != 1.0:
            w = np.where((flags & FLAG_LEAD) != 0, w * float(lead_weight), w)
        if play_weight != 1.0:
            w = np.where((flags & FLAG_PLAY) != 0, w * float(play_weight), w)
        if non_level2_weight != 1.0:
            w = np.where((flags & FLAG_NON_LEVEL2) != 0, w * float(non_level2_weight), w)
        if tribute_weight != 1.0:
            w = np.where((flags & FLAG_TRIBUTE) != 0, w * float(tribute_weight), w)
        if opening_single_weight != 1.0 and len(action) > 0:
            idx_lead = TRICK_KINDS.index("Unknown")
            idx_single = ACTION_KINDS.index("Single")
            is_lead = state[:, STATE_TRICK_KIND_OFFSET + idx_lead].astype(np.float32) > 0.5
            my_cards = np.round(state[:, STATE_PUBLIC_COUNTS_OFFSET].astype(np.float32) * 27.0)
            cand_kinds = np.argmax(
                candidates[:, :, CARD_DIM : CARD_DIM + ACTION_KIND_DIM].astype(np.float32), axis=-1
            )
            chosen_kind = cand_kinds[np.arange(len(action)), action.astype(np.int64)]
            valid_c = mask.astype(np.float32) > 0.5
            has_nonsingle = np.any(valid_c & (cand_kinds != idx_single), axis=-1)
            open_single_mask = is_lead & (my_cards >= 18.0) & (chosen_kind == idx_single) & has_nonsingle
            w = np.where(open_single_mask, w * float(opening_single_weight), w)
        min_w = min(0.5, max(0.05, float(opening_single_weight)))
        self.sample_weight = np.clip(w, min_w, float(max_weight)).astype(np.float32)

    def __len__(self) -> int:
        return int(self.action.shape[0])

    @classmethod
    def from_dir(
        cls,
        shard_dir: str | Path,
        *,
        split: str = "train",
        verify_sha256: bool = True,
        **weight_kwargs: float,
    ) -> "KSCBShardDataset":
        root = Path(shard_dir)
        manifest_path = root / "shards_manifest.json"
        files: list[Path] = []
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema") != SHARD_MANIFEST_SCHEMA:
                raise ValueError(f"Unexpected shard manifest schema: {manifest.get('schema')!r}")
            for entry in manifest.get("files", []):
                if entry.get("split") != split:
                    continue
                fpath = root / str(entry["file"])
                if not fpath.is_file():
                    raise FileNotFoundError(f"Missing KSCB shard file: {fpath}")
                if verify_sha256 and entry.get("sha256"):
                    actual = sha256_file(fpath)
                    if actual != entry["sha256"]:
                        raise ValueError(f"Shard SHA-256 mismatch for {fpath.name}")
                files.append(fpath)
        else:
            files = sorted(root.glob(f"{split}_*.npz"))
        if not files:
            raise FileNotFoundError(f"No KSCB shards found for split={split!r} in {root}")

        keys = ("state", "candidates", "mask", "history", "action", "returns", "return_mask", "flags")
        cols: dict[str, list[np.ndarray]] = {k: [] for k in keys}
        for fp in files:
            with np.load(fp) as data:
                for k in keys:
                    cols[k].append(data[k])
        merged = {k: np.concatenate(cols[k], axis=0) for k in keys}
        return cls(**merged, **weight_kwargs)

    def _slice_batch(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        return {
            "state": self.state[idx].astype(np.float32, copy=False),
            "candidates": self.candidates[idx].astype(np.float32, copy=False),
            "mask": self.mask[idx].astype(np.float32, copy=False),
            "history": self.history[idx].astype(np.float32, copy=False),
            "action": self.action[idx].astype(np.int64, copy=False),
            "returns": self.returns[idx].astype(np.float32, copy=False),
            "return_mask": self.return_mask[idx].astype(np.float32, copy=False),
            "flags": self.flags[idx],
            "sample_weight": self.sample_weight[idx],
        }

    def sample_batch(self, batch_size: int, *, seed: int) -> dict[str, np.ndarray]:
        n = len(self)
        rng = np.random.default_rng(seed)
        replace = batch_size > n
        idx = rng.choice(n, size=int(batch_size), replace=replace)
        return self._slice_batch(idx)

    def iter_batches(
        self,
        batch_size: int,
        *,
        shuffle: bool = True,
        seed: int = 2026,
        drop_last: bool = False,
    ):
        n = len(self)
        if shuffle:
            indices = np.random.default_rng(seed).permutation(n)
        else:
            indices = np.arange(n, dtype=np.int64)
        for start in range(0, n, int(batch_size)):
            idx = indices[start : start + int(batch_size)]
            if drop_last and idx.size < batch_size:
                break
            yield self._slice_batch(idx)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, help="Path to pinned guandan_matches.jsonl.gz.")
    p.add_argument("--output", required=True, help="Directory to write .npz shards and shards_manifest.json.")
    p.add_argument("--splits", default="train,val", help="Comma-separated splits to extract.")
    p.add_argument("--max-train-decisions", type=int, default=300000)
    p.add_argument("--max-val-decisions", type=int, default=25000)
    p.add_argument("--max-test-decisions", type=int, default=0)
    p.add_argument("--shard-size", type=int, default=10000)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--matches-per-task", type=int, default=4)
    p.add_argument("--retrieval-budget-sec", type=float, default=1.0)
    p.add_argument("--max-partitions", type=int, default=8)
    p.add_argument("--keep-trivial", action="store_true", help="Also keep 1-action forced decisions.")
    p.add_argument(
        "--quality-filter",
        choices=("none", "winner_clean"),
        default="none",
        help="Optional train-split quality filter ('winner_clean' keeps winning-team clean play; val/test stay unfiltered).",
    )
    p.add_argument("--max-hours", type=float, default=8.0)
    p.add_argument("--skip-sha-check", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    manifest = extract_kscb_shards(
        dataset_path=args.dataset,
        output_dir=args.output,
        splits=splits,
        max_train_decisions=args.max_train_decisions,
        max_val_decisions=args.max_val_decisions,
        max_test_decisions=args.max_test_decisions,
        shard_size=args.shard_size,
        num_workers=args.num_workers,
        matches_per_task=args.matches_per_task,
        retrieval_budget_sec=args.retrieval_budget_sec,
        max_partitions=args.max_partitions,
        skip_trivial=not args.keep_trivial,
        quality_filter=args.quality_filter,
        max_hours=args.max_hours,
        expected_sha256=None if args.skip_sha_check else PINNED_KSCB_SHA256,
    )
    print(
        "[kscb-extract] complete:",
        json.dumps(
            {
                "elapsed_sec": manifest["elapsed_sec"],
                "stopped_early": manifest["stopped_early"],
                "splits": manifest["splits"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
