"""Single-machine, no-Ray incremental PPO trainer for Kaggle T4x2 (and local CPU tests).

Combines:
- All 13 trump levels (2..A) + multi-round upgrade/tribute/back curriculum
- Phase 1 wall-clock budgeted structured retrieval (native C++ on Linux)
- League opponent pool (self-play, frozen v0.1.1 anchor, PFSP historical snapshots, retrieval-top1)
- Dual-GPU inference/learner separation (cuda:0 learner, cuda:1 opponent pool when available)
- Critic-only warmup, V11 tactical resampling, reference-policy KL anchor, and NaN/Inf guards
- Transactional versioned snapshots with cross-session resume and soft wall-clock exit
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import random
import signal
import threading
import time
from typing import Any

import numpy as np
import torch

from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.scoring import BREAK_PENALTY_PROFILES, ScoreWeights
from DanKS.training.accelerator import cpu_state_dict, device_name, initialize_device, is_accelerator, seed_accelerator
from DanKS.training.checkpoint_manager import SnapshotManager, _eager_module, _model_config
from DanKS.training.env_adapter import ALL_LEVELS, GuandanTrainingEnv, PlayObservation, RoundOutcome
from DanKS.training.featurizer import featurize_topk
from DanKS.training.model import (
    EfficientTeamBeliefTop10Selector,
    build_selector_from_checkpoint,
    selector_model_type,
)
from DanKS.training.ppo import PPOConfig, Top10PPOAgent, compute_gae, masked_categorical, tensor_batch
from DanKS.training.schema import (
    CANDIDATE_DIM,
    HISTORY_EVENT_DIM,
    HISTORY_LENGTH,
    STATE_DIM,
    TEAM_BELIEF_SEAT_COUNT,
    TEAM_BELIEF_TARGET_DIM,
    TOPK,
)
from DanKS.training.team_belief import build_team_belief_labels
from DanKS.training.train_ppo import stratified_epoch_indices, tactical_row_categories


# ---------------------------------------------------------------------------
# League Opponent Pool Manager
# ---------------------------------------------------------------------------


@dataclass
class LeagueEntry:
    tag: str
    kind: str  # "self_play" | "anchor" | "historical" | "retrieval_top1"
    checkpoint_path: str | None = None
    update: int = 0
    games: int = 0
    learner_wins: int = 0
    learner_grade_sum: float = 0.0

    @property
    def learner_win_rate(self) -> float:
        return (self.learner_wins / self.games) if self.games > 0 else 0.5

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag": self.tag,
            "kind": self.kind,
            "checkpoint_path": self.checkpoint_path,
            "update": self.update,
            "games": self.games,
            "learner_wins": self.learner_wins,
            "learner_grade_sum": self.learner_grade_sum,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LeagueEntry":
        return cls(
            tag=str(data["tag"]),
            kind=str(data["kind"]),
            checkpoint_path=data.get("checkpoint_path"),
            update=int(data.get("update", 0)),
            games=int(data.get("games", 0)),
            learner_wins=int(data.get("learner_wins", 0)),
            learner_grade_sum=float(data.get("learner_grade_sum", 0.0)),
        )


class LeaguePool:
    """Manages opponent sampling probabilities (PFSP over historical snapshots) and stats."""

    def __init__(
        self,
        *,
        anchor_path: str | None = None,
        base_dir: str | Path | None = None,
        self_play_prob: float = 0.40,
        anchor_prob: float = 0.25,
        historical_prob: float = 0.25,
        retrieval_prob: float = 0.10,
        max_historical: int = 12,
        anchor_window_size: int = 120,
    ) -> None:
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else None
        self.self_play_prob = float(self_play_prob)
        self.anchor_prob = float(anchor_prob)
        self.historical_prob = float(historical_prob)
        self.retrieval_prob = float(retrieval_prob)
        self.max_historical = int(max_historical)
        self.anchor_window_size = max(1, int(anchor_window_size))
        self.recent_anchor_grades: deque[float] = deque(maxlen=self.anchor_window_size)
        self.entries: dict[str, LeagueEntry] = {
            "self_play": LeagueEntry(tag="self_play", kind="self_play"),
            "retrieval_top1": LeagueEntry(tag="retrieval_top1", kind="retrieval_top1"),
        }
        if anchor_path:
            self.entries["anchor_v011"] = LeagueEntry(
                tag="anchor_v011", kind="anchor", checkpoint_path=str(anchor_path)
            )
        self.historical_order: list[str] = []

    def _serialize_checkpoint_path(self, path_str: str | None) -> str | None:
        if not path_str:
            return None
        if self.base_dir is not None:
            try:
                resolved = Path(path_str).resolve()
                if resolved.is_relative_to(self.base_dir):
                    return resolved.relative_to(self.base_dir).as_posix()
            except Exception:
                pass
        return path_str

    @staticmethod
    def _resolve_historical_path(
        raw_path: str | None,
        update: int,
        base_dir: Path | None,
    ) -> Path | None:
        candidates: list[Path] = []
        if raw_path:
            p = Path(raw_path)
            if base_dir is not None and not p.is_absolute():
                candidates.append(base_dir / p)
            if p.is_file():
                return p.resolve()
        if base_dir is not None and update > 0:
            snap_rel = Path("snapshots") / f"u{int(update):06d}" / "model.pt"
            candidates.append(base_dir / snap_rel)
            # Also support resume_dir pointing directly to a snapshots/uXXXXXX directory.
            if base_dir.parent.name == "snapshots":
                candidates.append(base_dir.parent.parent / snap_rel)
        for cand in candidates:
            if cand.is_file():
                return cand.resolve()
        return None

    def add_historical(self, update: int, checkpoint_path: str | Path) -> str:
        tag = f"hist_u{int(update):06d}"
        if tag in self.entries:
            return tag
        self.entries[tag] = LeagueEntry(
            tag=tag,
            kind="historical",
            checkpoint_path=str(Path(checkpoint_path).resolve()),
            update=int(update),
        )
        self.historical_order.append(tag)
        while len(self.historical_order) > self.max_historical:
            old_tag = self.historical_order.pop(0)
            self.entries.pop(old_tag, None)
        return tag

    def protected_updates(self) -> set[int]:
        return {
            self.entries[tag].update
            for tag in self.historical_order
            if tag in self.entries and self.entries[tag].update > 0
        }

    def sample_opponent(self, rng: random.Random) -> str:
        """Pick an opponent tag for the opposing team."""
        has_anchor = "anchor_v011" in self.entries
        has_hist = bool(self.historical_order)
        weights: list[tuple[str, float]] = [
            ("self_play", self.self_play_prob),
            ("retrieval_top1", self.retrieval_prob),
        ]
        if has_anchor:
            weights.append(("anchor_v011", self.anchor_prob + (0.0 if has_hist else self.historical_prob)))
        elif not has_hist:
            weights[0] = ("self_play", self.self_play_prob + self.anchor_prob + self.historical_prob)
        if has_hist:
            weights.append(("__historical__", self.historical_prob + (0.0 if has_anchor else self.anchor_prob)))

        total = sum(w for _, w in weights)
        pick = rng.random() * total
        acc = 0.0
        chosen = "self_play"
        for label, w in weights:
            acc += w
            if pick <= acc:
                chosen = label
                break
        if chosen != "__historical__":
            return chosen

        # PFSP: prioritize historical snapshots where learner win rate is hardest / closest to 0.5.
        hist_weights = []
        for tag in self.historical_order:
            wr = self.entries[tag].learner_win_rate
            # Weight harder opponents higher (1 - wr)^1.5 + floor 0.1
            hist_weights.append(max(0.1, (1.0 - wr) ** 1.5))
        return rng.choices(self.historical_order, weights=hist_weights, k=1)[0]

    def record_outcome(
        self,
        tag: str,
        *,
        learner_won: bool,
        learner_grade: float,
        is_post_warmup: bool = True,
    ) -> None:
        entry = self.entries.get(tag)
        if entry is None:
            return
        entry.games += 1
        if learner_won:
            entry.learner_wins += 1
        entry.learner_grade_sum += float(learner_grade)
        if tag == "anchor_v011" and is_post_warmup:
            self.recent_anchor_grades.append(float(learner_grade))

    def recent_anchor_stats(self) -> tuple[int, float | None]:
        n = len(self.recent_anchor_grades)
        if n == 0:
            return 0, None
        return n, sum(self.recent_anchor_grades) / n

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for tag, entry in self.entries.items():
            if entry.games > 0 or tag in ("self_play", "anchor_v011", "retrieval_top1"):
                out[tag] = {
                    "games": entry.games,
                    "win_rate": round(entry.learner_win_rate, 4) if entry.games else None,
                    "mean_grade": round(entry.learner_grade_sum / entry.games, 4) if entry.games else None,
                }
        win_n, win_mean = self.recent_anchor_stats()
        out["anchor_recent_window"] = {
            "games": win_n,
            "mean_grade": round(win_mean, 4) if win_mean is not None else None,
        }
        return out

    def to_dict(self) -> dict[str, Any]:
        serialized_entries: dict[str, Any] = {}
        for tag, entry in self.entries.items():
            row = entry.to_dict()
            if entry.kind == "historical":
                row["checkpoint_path"] = self._serialize_checkpoint_path(entry.checkpoint_path)
            serialized_entries[tag] = row
        return {
            "probs": {
                "self_play": self.self_play_prob,
                "anchor": self.anchor_prob,
                "historical": self.historical_prob,
                "retrieval": self.retrieval_prob,
            },
            "max_historical": self.max_historical,
            "anchor_window_size": self.anchor_window_size,
            "recent_anchor_grades": list(self.recent_anchor_grades),
            "historical_order": list(self.historical_order),
            "entries": serialized_entries,
        }

    def restore_from_dict(
        self,
        data: dict[str, Any],
        *,
        base_dir: str | Path | None = None,
    ) -> None:
        root = Path(base_dir).resolve() if base_dir is not None else self.base_dir
        entries_raw = data.get("entries") or {}
        restored_hist: list[str] = []
        for tag, row in entries_raw.items():
            entry = LeagueEntry.from_dict(row)
            if entry.kind == "historical":
                resolved = self._resolve_historical_path(entry.checkpoint_path, entry.update, root)
                if resolved is not None:
                    entry.checkpoint_path = str(resolved)
                    self.entries[tag] = entry
                    restored_hist.append(tag)
            elif tag in self.entries:
                self.entries[tag].games = entry.games
                self.entries[tag].learner_wins = entry.learner_wins
                self.entries[tag].learner_grade_sum = entry.learner_grade_sum
        order = [t for t in data.get("historical_order", ()) if t in restored_hist]
        for t in restored_hist:
            if t not in order:
                order.append(t)
        self.historical_order = order[-self.max_historical :]
        saved_window = data.get("recent_anchor_grades") or []
        self.recent_anchor_grades = deque(
            (float(g) for g in saved_window[-self.anchor_window_size :]),
            maxlen=self.anchor_window_size,
        )


# ---------------------------------------------------------------------------
# Per-table trajectory buffer & GAE attribution
# ---------------------------------------------------------------------------


def assign_per_seat_gae(
    rows: list[dict[str, Any]],
    rewards: tuple[float, float, float, float],
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
) -> list[dict[str, Any]]:
    """Compute GAE independently per seat, never mixing perspectives across seats."""
    if not rows:
        return []
    by_seat: dict[int, list[int]] = {s: [] for s in range(4)}
    for idx, row in enumerate(rows):
        by_seat[int(row["seat"])].append(idx)
    for seat, indices in by_seat.items():
        if not indices:
            continue
        values = np.asarray([rows[i]["value"] for i in indices], dtype=np.float32)
        step_rewards = np.zeros(len(indices), dtype=np.float32)
        step_rewards[-1] = float(rewards[seat])
        dones = np.zeros(len(indices), dtype=np.float32)
        dones[-1] = 1.0
        adv, ret = compute_gae(step_rewards, values, dones, gamma=gamma, lam=lam)
        for offset, row_idx in enumerate(indices):
            rows[row_idx]["advantage"] = float(adv[offset])
            rows[row_idx]["returns"] = float(ret[offset])
    return rows


# ---------------------------------------------------------------------------
# CPU Rollout Worker (runs inside spawned process OR in-process for num_workers=0)
# ---------------------------------------------------------------------------


@dataclass
class _TableSlot:
    table_id: int
    env: GuandanTrainingEnv
    obs: PlayObservation | None = None
    learner_team: int = 0
    opponent_tag: str = "self_play"
    round_rows: list[dict[str, Any]] = field(default_factory=list)
    pending_ranked: list[Any] | None = None
    pending_obs: PlayObservation | None = None
    pending_features: dict[str, Any] | None = None


def _make_worker_ranker(
    budget_sec: float | None,
    max_partitions: int,
    *,
    fast_budget: bool = False,
) -> StructuralCandidateRanker:
    if budget_sec is None:
        budget = None
    elif fast_budget:
        budget = RetrievalBudget.rollout_fast(time_budget_sec=budget_sec)
    else:
        budget = RetrievalBudget.realtime(time_budget_sec=budget_sec)
    return StructuralCandidateRanker(
        max_partitions=max_partitions,
        break_profile=BREAK_PENALTY_PROFILES["default"],
        weights=ScoreWeights(),
        budget=budget,
    )


def _prepare_step_features(
    slot: _TableSlot,
    ranker: StructuralCandidateRanker,
) -> tuple[str, dict[str, Any] | None, int | None]:
    """Rank candidates and build features.

    Returns ``(policy_tag, infer_payload, immediate_slot)``.
    If opponent is ``retrieval_top1``, returns ``immediate_slot=0`` with ZERO GPU call.
    """
    obs = slot.obs
    assert obs is not None
    is_learner_seat = (slot.opponent_tag == "self_play") or (obs.seat % 2 == slot.learner_team)
    policy_tag = "learner" if is_learner_seat else slot.opponent_tag

    t0 = time.perf_counter()
    ranked = ranker.rank(list(obs.hand), obs.legal_actions, obs.context, top_k=TOPK)
    rank_sec = time.perf_counter() - t0
    if not ranked:
        raise RuntimeError("ranker returned empty candidate list")
    slot.pending_ranked = ranked
    slot.pending_obs = obs

    if policy_tag == "retrieval_top1":
        slot.pending_features = {"rank_sec": rank_sec, "belief_sec": 0.0, "is_learner": False}
        return policy_tag, None, 0

    state, candidates, mask = featurize_topk(list(obs.hand), obs.context, ranked, top_k=TOPK)
    belief_labels = None
    belief_mask = None
    belief_sec = 0.0
    if is_learner_seat:
        tb0 = time.perf_counter()
        belief_labels, belief_mask = build_team_belief_labels(
            slot.env.privileged_all_hands(),
            actor_seat=obs.seat,
            ctx=obs.context,
            candidates=ranked,
            capacity=TOPK,
            partitioner=ranker.partitioner,
        )
        belief_sec = time.perf_counter() - tb0

    slot.pending_features = {
        "state": state,
        "candidates": candidates,
        "mask": mask,
        "history": obs.history,
        "team_belief_labels": belief_labels,
        "team_belief_mask": belief_mask,
        "rank_sec": rank_sec,
        "belief_sec": belief_sec,
        "is_learner": is_learner_seat,
    }
    infer_payload = {
        "state": state,
        "candidates": candidates,
        "mask": mask,
        "history": obs.history,
    }
    return policy_tag, infer_payload, None


def _finish_step_on_slot(
    slot: _TableSlot,
    chosen_slot: int,
    logp: float,
    value: float,
    *,
    gamma: float,
    lam: float,
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    """Apply chosen candidate slot, record learner row, and return completed round payload if ended."""
    ranked = slot.pending_ranked
    obs = slot.pending_obs
    feats = slot.pending_features
    assert ranked is not None and obs is not None and feats is not None
    if chosen_slot < 0 or chosen_slot >= len(ranked):
        raise ValueError(f"chosen_slot {chosen_slot} out of range {len(ranked)}")

    if feats["is_learner"]:
        slot.round_rows.append(
            {
                "seat": obs.seat,
                "state": feats["state"],
                "candidates": feats["candidates"],
                "mask": feats["mask"],
                "history": feats["history"],
                "action": int(chosen_slot),
                "logp": float(logp),
                "value": float(value),
                "team_belief_labels": feats["team_belief_labels"],
                "team_belief_mask": feats["team_belief_mask"],
            }
        )

    selected_action = ranked[chosen_slot].action
    next_obs, outcome = slot.env.step(selected_action)
    slot.obs = next_obs
    slot.pending_ranked = None
    slot.pending_obs = None
    slot.pending_features = None

    if outcome is None:
        return None, None

    completed_rows: list[dict[str, Any]] = []
    if outcome.winner_team in (0, 1) and slot.round_rows:
        completed_rows = assign_per_seat_gae(slot.round_rows, outcome.rewards, gamma=gamma, lam=lam)
    slot.round_rows = []
    learner_won = outcome.winner_team == slot.learner_team
    learner_grade = outcome.rewards[slot.learner_team] if outcome.winner_team in (0, 1) else 0.0
    round_meta = {
        "opponent_tag": slot.opponent_tag,
        "learner_team": slot.learner_team,
        "winner_team": outcome.winner_team,
        "learner_won": bool(learner_won),
        "learner_grade": float(learner_grade),
        "level": outcome.level,
        "tribute_kind": outcome.tribute_kind,
        "steps": outcome.steps,
        "segment_done": next_obs is None,
    }
    return completed_rows, round_meta


def _worker_process_main(
    worker_id: int,
    cfg: dict[str, Any],
    req_q: mp.Queue,
    resp_q: mp.Queue,
    round_q: mp.Queue,
    stop_event: Any,
) -> None:
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    torch.set_num_threads(1)

    seed = int(cfg["seed"]) + 1009 * (worker_id + 1)
    rng = random.Random(seed)
    np.random.seed(seed % (2**32 - 1))
    ranker = _make_worker_ranker(
        cfg["retrieval_budget_sec"],
        cfg["max_partitions"],
        fast_budget=bool(cfg.get("rollout_fast_budget", False)),
    )
    tribute_ratio = float(cfg["tribute_ratio"])
    levels = tuple(cfg["levels"])
    rounds_per_seg = int(cfg["rounds_per_segment"])
    max_steps = int(cfg["max_steps_per_round"])
    reward_scale = float(cfg["reward_scale"])
    gamma = float(cfg["gamma"])
    lam = float(cfg["lam"])

    def _new_slot(tid: int, opp_tag: str, l_team: int) -> _TableSlot:
        mode = "multi_round_tribute" if rng.random() < tribute_ratio else "single_random_level"
        env = GuandanTrainingEnv(
            mode=mode,
            levels=levels,
            rounds_per_segment=rounds_per_seg,
            max_steps_per_round=max_steps,
            reward_scale=reward_scale,
            seed=rng.randrange(1, 2**31 - 1),
        )
        obs = env.reset_segment()
        return _TableSlot(table_id=tid, env=env, obs=obs, learner_team=l_team, opponent_tag=opp_tag)

    # Request initial lineups from coordinator
    slots: dict[int, _TableSlot] = {}
    for tid in range(int(cfg["tables_per_worker"])):
        req_q.put(("need_lineup", worker_id, tid, None, None))
        msg_type, r_tid, payload = resp_q.get()
        if msg_type == "stop":
            return
        slots[r_tid] = _new_slot(r_tid, payload["opponent_tag"], payload["learner_team"])

    rank_time_acc = 0.0
    belief_time_acc = 0.0
    step_count_acc = 0

    def _submit_next(slot: _TableSlot) -> bool:
        nonlocal rank_time_acc, belief_time_acc, step_count_acc
        while not stop_event.is_set():
            if slot.obs is None:
                req_q.put(("need_lineup", worker_id, slot.table_id, None, None))
                return True
            policy_tag, infer_payload, immediate = _prepare_step_features(slot, ranker)
            feats = slot.pending_features
            assert feats is not None
            rank_time_acc += float(feats["rank_sec"])
            belief_time_acc += float(feats["belief_sec"])
            step_count_acc += 1
            if immediate is not None:
                rows, meta = _finish_step_on_slot(slot, immediate, 0.0, 0.0, gamma=gamma, lam=lam)
                if meta is not None:
                    round_q.put((rows or [], meta, rank_time_acc, belief_time_acc, step_count_acc))
                    rank_time_acc = belief_time_acc = 0.0
                    step_count_acc = 0
                continue
            req_q.put(("infer", worker_id, slot.table_id, policy_tag, infer_payload))
            return True
        return False

    for slot in slots.values():
        if not _submit_next(slot):
            return

    while not stop_event.is_set():
        try:
            msg = resp_q.get(timeout=0.2)
        except Empty:
            continue
        msg_type, tid, payload = msg
        if msg_type == "stop":
            return
        if msg_type == "lineup":
            slots[tid] = _new_slot(tid, payload["opponent_tag"], payload["learner_team"])
            _submit_next(slots[tid])
        elif msg_type == "action":
            slot = slots[tid]
            rows, meta = _finish_step_on_slot(
                slot,
                int(payload["slot"]),
                float(payload["logp"]),
                float(payload["value"]),
                gamma=gamma,
                lam=lam,
            )
            if meta is not None:
                round_q.put((rows or [], meta, rank_time_acc, belief_time_acc, step_count_acc))
                rank_time_acc = belief_time_acc = 0.0
                step_count_acc = 0
            _submit_next(slot)


# ---------------------------------------------------------------------------
# Batched Inference Router (GPU0 learner / GPU1 opponent pool)
# ---------------------------------------------------------------------------


class CriticReplayBuffer:
    """Sliding CPU-RAM replay buffer for PPG-style disjoint critic auxiliary training."""

    _KEYS = ("state", "candidates", "mask", "history", "returns")

    def __init__(self, capacity: int = 65536) -> None:
        self.capacity = max(0, int(capacity))
        self._chunks: deque[dict[str, np.ndarray]] = deque()
        self._total_rows = 0

    def __len__(self) -> int:
        return self._total_rows

    def add(self, cpu_batch: dict[str, np.ndarray]) -> None:
        if self.capacity <= 0:
            return
        n = int(cpu_batch["state"].shape[0])
        if n <= 0:
            return
        chunk = {k: np.ascontiguousarray(cpu_batch[k], dtype=np.float32) for k in self._KEYS}
        if n > self.capacity:
            chunk = {k: v[-self.capacity :] for k, v in chunk.items()}
            n = self.capacity
        self._chunks.append(chunk)
        self._total_rows += n
        while self._total_rows > self.capacity and len(self._chunks) > 1:
            oldest = self._chunks.popleft()
            self._total_rows -= int(oldest["state"].shape[0])

    def sample_minibatches(
        self,
        *,
        max_samples: int,
        batch_size: int,
        seed: int,
    ) -> list[dict[str, np.ndarray]]:
        if self._total_rows == 0 or max_samples <= 0 or batch_size <= 0:
            return []
        merged = {
            k: np.concatenate([c[k] for c in self._chunks], axis=0)
            for k in self._KEYS
        }
        total = int(merged["state"].shape[0])
        rng = np.random.default_rng(seed)
        take = min(total, int(max_samples))
        if take < total:
            indices = rng.choice(total, size=take, replace=False)
        else:
            indices = rng.permutation(total)
        batches: list[dict[str, np.ndarray]] = []
        for start in range(0, take, batch_size):
            idx = indices[start : start + batch_size]
            if idx.size < 2:
                continue
            batches.append({k: v[idx] for k, v in merged.items()})
        return batches


class PolicyInferenceRouter:
    """Routes batched forward passes for learner, anchor, and historical snapshots.

    When ``train_device != opponent_device`` (e.g. Kaggle ``cuda:0`` + ``cuda:1``),
    this router keeps a dedicated eval copy of the learner on ``opponent_device``
    so 100% of rollout inference and reference-logit computation runs on GPU1
    without ever blocking GPU0 training or background Critic Replay updates.
    """

    def __init__(
        self,
        learner_model: torch.nn.Module,
        *,
        train_device: torch.device,
        opponent_device: torch.device,
        anchor_path: str | None = None,
        max_cached_historical: int = 12,
    ) -> None:
        self.train_device = train_device
        self.opponent_device = opponent_device
        self.max_cached_historical = int(max_cached_historical)
        self.models: dict[str, torch.nn.Module] = {}
        self.devices: dict[str, torch.device] = {}

        self.learner_model = learner_model
        self.separate_learner_infer = train_device != opponent_device
        if self.separate_learner_infer:
            raw = _eager_module(learner_model)
            cfg = _model_config(raw)
            infer_copy = EfficientTeamBeliefTop10Selector(
                STATE_DIM,
                CANDIDATE_DIM,
                hidden_dim=cfg["hidden_dim"],
                candidate_hidden_dim=cfg["candidate_hidden_dim"],
            ).to(opponent_device).eval()
            for p in infer_copy.parameters():
                p.requires_grad_(False)
            self.learner_infer: torch.nn.Module | None = infer_copy
            self.models["learner"] = infer_copy
            self.devices["learner"] = opponent_device
            self.sync_learner_weights(learner_model)
        else:
            self.learner_infer = None
            self.models["learner"] = learner_model
            self.devices["learner"] = train_device

        if anchor_path:
            payload = torch.load(anchor_path, map_location="cpu", weights_only=True)
            anchor = build_selector_from_checkpoint(payload, device=opponent_device).eval()
            for p in anchor.parameters():
                p.requires_grad_(False)
            self.models["anchor_v011"] = anchor
            self.devices["anchor_v011"] = opponent_device

    @torch.no_grad()
    def sync_learner_weights(self, learner_model: torch.nn.Module | None = None) -> None:
        """Fast GPU0 -> GPU1 parameter sync (~3ms for 18MB) after each PPO update."""
        if not self.separate_learner_infer or self.learner_infer is None:
            return
        src = _eager_module(learner_model if learner_model is not None else self.learner_model)
        dst = self.learner_infer
        for dst_p, src_p in zip(dst.parameters(), src.parameters()):
            dst_p.data.copy_(src_p.data, non_blocking=True)
        for dst_b, src_b in zip(dst.buffers(), src.buffers()):
            dst_b.data.copy_(src_b.data, non_blocking=True)
        if self.opponent_device.type == "cuda":
            torch.cuda.synchronize(self.opponent_device)

    def ensure_historical_loaded(self, tag: str, checkpoint_path: str) -> None:
        if tag in self.models:
            return
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = build_selector_from_checkpoint(payload, device=self.opponent_device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.models[tag] = model
        self.devices[tag] = self.opponent_device
        # Keep a generous grace margin (+8 slots, ~144MB) beyond league max_historical so
        # in-flight worker tables finishing a 3-round segment never hit a KeyError on an
        # evicted historical opponent tag.
        evict_cap = max(self.max_cached_historical * 2, self.max_cached_historical + 8)
        hist_tags = sorted(t for t in self.models if t.startswith("hist_"))
        while len(hist_tags) > evict_cap:
            old = hist_tags.pop(0)
            self.models.pop(old, None)
            self.devices.pop(old, None)

    @torch.inference_mode()
    def infer_batch(
        self,
        tag: str,
        payloads: list[dict[str, Any]],
        *,
        deterministic: bool = False,
    ) -> list[dict[str, float | int]]:
        resolved_tag = tag
        if resolved_tag not in self.models:
            # Graceful fallback if a long-running in-flight table references a retired tag.
            resolved_tag = "anchor_v011" if "anchor_v011" in self.models else "learner"
        model = self.models[resolved_tag]
        device = self.devices[resolved_tag]
        was_training = model.training
        if was_training:
            model.eval()
        try:
            state = torch.as_tensor(np.stack([p["state"] for p in payloads]), dtype=torch.float32, device=device)
            candidates = torch.as_tensor(np.stack([p["candidates"] for p in payloads]), dtype=torch.float32, device=device)
            mask = torch.as_tensor(np.stack([p["mask"] for p in payloads]), dtype=torch.float32, device=device)
            history = torch.as_tensor(np.stack([p["history"] for p in payloads]), dtype=torch.float32, device=device)
            logits, values = model(state, candidates, mask, history)
            pi = masked_categorical(logits, mask)
            slots = torch.argmax(logits, dim=1) if deterministic else pi.sample()
            logps = pi.log_prob(slots)
            slots_np = slots.detach().cpu().numpy()
            logps_np = logps.detach().cpu().numpy()
            vals_np = values.detach().cpu().numpy()
            return [
                {"slot": int(slots_np[i]), "logp": float(logps_np[i]), "value": float(vals_np[i])}
                for i in range(len(payloads))
            ]
        finally:
            if was_training:
                model.train()

    @torch.inference_mode()
    def compute_anchor_logits(
        self,
        state_np: np.ndarray,
        candidates_np: np.ndarray,
        mask_np: np.ndarray,
        history_np: np.ndarray,
        *,
        batch_size: int = 2048,
    ) -> np.ndarray | None:
        anchor = self.models.get("anchor_v011")
        if anchor is None:
            return None
        device = self.devices["anchor_v011"]
        n = state_np.shape[0]
        out = np.empty((n, mask_np.shape[1]), dtype=np.float32)
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            s = torch.as_tensor(state_np[start:end], dtype=torch.float32, device=device)
            c = torch.as_tensor(candidates_np[start:end], dtype=torch.float32, device=device)
            m = torch.as_tensor(mask_np[start:end], dtype=torch.float32, device=device)
            h = torch.as_tensor(history_np[start:end], dtype=torch.float32, device=device)
            logits, _val = anchor(s, c, m, h)
            out[start:end] = logits.detach().cpu().numpy()
        return out


# ---------------------------------------------------------------------------
# Stacking, Metrics & Training Loop
# ---------------------------------------------------------------------------


def _stack_rollout(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    keys = (
        "state", "candidates", "mask", "history", "action", "logp", "value",
        "advantage", "returns", "team_belief_labels", "team_belief_mask",
    )
    stacked: dict[str, np.ndarray] = {}
    for key in keys:
        if key == "action":
            stacked[key] = np.asarray([r[key] for r in rows], dtype=np.int64)
        elif key in ("logp", "value", "advantage", "returns"):
            stacked[key] = np.asarray([r[key] for r in rows], dtype=np.float32)
        else:
            stacked[key] = np.stack([r[key] for r in rows], axis=0).astype(np.float32, copy=False)
    return stacked


def _explained_variance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if y_true.size < 2:
        return 0.0
    var_y = float(np.var(y_true))
    if var_y <= 1e-12:
        return 0.0
    return float(1.0 - float(np.var(y_true - y_pred)) / var_y)


def _optimizer_cfg(lr: float, weight_decay: float, eps: float = 1e-5) -> dict[str, Any]:
    return {"lr": float(lr), "weight_decay": float(weight_decay), "eps": float(eps), "fused": False}


def _resolve_device_pair(train_arg: str, opp_arg: str) -> tuple[torch.device, torch.device]:
    train_dev = initialize_device(train_arg)
    if opp_arg == "auto":
        if train_dev.type == "cuda" and torch.cuda.device_count() >= 2:
            opp_idx = 1 if (train_dev.index or 0) == 0 else 0
            opp_dev = torch.device(f"cuda:{opp_idx}")
        else:
            opp_dev = train_dev
    else:
        opp_dev = initialize_device(opp_arg)
    return train_dev, opp_dev


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    started_wall = time.monotonic()
    deadline_wall = started_wall + float(args.max_hours) * 3600.0
    # Prevent coordinator PyTorch CPU thread pool from contending with rollout workers on 4-vCPU Kaggle VMs.
    torch.set_num_threads(1)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    snap_mgr = SnapshotManager(output_dir, keep_last=args.keep_snapshots)

    train_dev, opp_dev = _resolve_device_pair(args.train_device, args.opponent_device)
    if is_accelerator(train_dev):
        torch.set_float32_matmul_precision("high")
        seed_accelerator(train_dev, args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    opt_cfg = _optimizer_cfg(args.lr, args.weight_decay)

    def _make_opt(m: torch.nn.Module) -> torch.optim.Optimizer:
        return torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-5)

    anchor_path = str(Path(args.anchor_checkpoint).resolve()) if args.anchor_checkpoint else (
        str(Path(args.init_checkpoint).resolve()) if args.init_checkpoint else None
    )
    league = LeaguePool(
        anchor_path=anchor_path,
        base_dir=output_dir,
        self_play_prob=args.self_play_prob,
        anchor_prob=args.anchor_prob,
        historical_prob=args.historical_prob,
        retrieval_prob=args.retrieval_prob,
        max_historical=args.league_max_snapshots,
        anchor_window_size=max(args.min_best_anchor_games, 120),
    )

    if args.resume_dir:
        restored = SnapshotManager.load_snapshot(
            args.resume_dir,
            device=train_dev,
            optimizer_factory=_make_opt,
            expected_optimizer_config=opt_cfg,
            allow_lr_override=args.allow_lr_override,
            restore_rng=True,
        )
        model = restored["model"]
        optimizer = restored["optimizer"]
        session_state = restored["session_state"]
        league.restore_from_dict(restored["league_state"], base_dir=Path(args.resume_dir))
        global_update = int(session_state.get("global_update", 0))
        total_steps = int(session_state.get("total_steps", 0))
        total_rounds = int(session_state.get("total_rounds", 0))
        best_anchor_grade = float(session_state.get("best_anchor_grade", -1e9))
        print(
            f"[phase2-ppo] resumed from {restored['snapshot_dir']} at global_update={global_update} "
            f"(restored_hist={len(league.historical_order)})",
            flush=True,
        )
    else:
        if args.init_checkpoint:
            payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
            model = build_selector_from_checkpoint(payload, device=train_dev)
        else:
            model = EfficientTeamBeliefTop10Selector(
                STATE_DIM, CANDIDATE_DIM, hidden_dim=args.hidden_dim, candidate_hidden_dim=args.candidate_hidden_dim
            ).to(train_dev)
        optimizer = _make_opt(model)
        global_update = 0
        total_steps = 0
        total_rounds = 0
        best_anchor_grade = -1e9

    ppo_cfg = PPOConfig(
        clip_ratio=args.clip_ratio,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        team_belief_coef=args.team_belief_coef,
        target_kl=args.target_kl,
        train_iters=args.train_iters,
        dual_clip=args.dual_clip if args.dual_clip > 0 else None,
        amp=False,  # FP32 baseline on T4
        ref_kl_coef=args.ref_kl_coef,
        ref_kl_temperature=args.ref_kl_temperature,
        stop_on_nonfinite=True,
    )
    agent = Top10PPOAgent(model, optimizer, ppo_cfg)
    router = PolicyInferenceRouter(
        model,
        train_device=train_dev,
        opponent_device=opp_dev,
        anchor_path=anchor_path,
        max_cached_historical=args.league_max_snapshots,
    )
    for tag in league.historical_order:
        entry = league.entries[tag]
        if entry.checkpoint_path:
            router.ensure_historical_loaded(tag, entry.checkpoint_path)

    critic_replay = CriticReplayBuffer(capacity=args.critic_replay_capacity)
    kscb_dataset = None
    if args.kscb_shard_dir:
        from DanKS.training.kscb_shards import KSCBShardDataset

        kscb_dataset = KSCBShardDataset.from_dir(args.kscb_shard_dir, split="train")
        print(f"[phase2-ppo] loaded KSCB anchor shards: {len(kscb_dataset)} decisions from {args.kscb_shard_dir}", flush=True)

    bg_critic_state: dict[str, Any] = {"thread": None, "error": None, "stats": {}}

    def _run_critic_replay_sync(seed_val: int) -> dict[str, float]:
        if args.critic_replay_epochs <= 0 or len(critic_replay) < max(2, args.batch_size):
            return {}
        t_cr0 = time.perf_counter()
        losses: list[float] = []
        skipped = 0.0
        steps_done = 0
        model.train()
        for ep in range(args.critic_replay_epochs):
            mbs = critic_replay.sample_minibatches(
                max_samples=args.critic_replay_samples,
                batch_size=args.critic_replay_batch_size,
                seed=seed_val + ep * 37,
            )
            for mb in mbs:
                tb = {
                    k: torch.as_tensor(v, dtype=torch.float32, device=train_dev)
                    for k, v in mb.items()
                }
                res = agent.update_critic_replay(tb)
                if math.isfinite(res.get("critic_replay_loss", float("nan"))):
                    losses.append(res["critic_replay_loss"])
                skipped += res.get("skipped_nonfinite", 0.0)
                steps_done += 1
        if train_dev.type == "cuda":
            torch.cuda.synchronize(train_dev)
        return {
            "critic_replay_loss": round(sum(losses) / len(losses), 6) if losses else 0.0,
            "critic_replay_steps": float(steps_done),
            "critic_replay_sec": round(time.perf_counter() - t_cr0, 3),
            "critic_replay_skipped": float(skipped),
            "critic_replay_buf_size": float(len(critic_replay)),
        }

    def _join_bg_critic() -> dict[str, float]:
        th = bg_critic_state["thread"]
        if th is not None:
            th.join()
            bg_critic_state["thread"] = None
        err = bg_critic_state["error"]
        if err is not None:
            bg_critic_state["error"] = None
            raise err
        return dict(bg_critic_state["stats"])

    def _launch_critic_replay(seed_val: int) -> dict[str, float]:
        if args.critic_replay_epochs <= 0 or len(critic_replay) < max(2, args.batch_size):
            return {}
        if router.separate_learner_infer:
            # Dual-GPU concurrent execution: GPU0 runs Critic Replay while GPU1 serves CPU workers!
            bg_critic_state["error"] = None
            bg_critic_state["stats"] = {}

            def _target() -> None:
                try:
                    bg_critic_state["stats"] = _run_critic_replay_sync(seed_val)
                except BaseException as exc:
                    bg_critic_state["error"] = exc

            th = threading.Thread(target=_target, name="gpu0-critic-replay", daemon=True)
            bg_critic_state["thread"] = th
            th.start()
            return {}
        return _run_critic_replay_sync(seed_val)

    stop_requested = {"flag": False}
    prev_handlers = {}

    def _handle_signal(_signum, _frame):
        stop_requested["flag"] = True

    for sig_name in ("SIGINT", "SIGTERM"):
        if hasattr(signal, sig_name):
            sig = getattr(signal, sig_name)
            prev_handlers[sig] = signal.signal(sig, _handle_signal)

    rng = random.Random(args.seed + global_update * 31)
    levels = tuple(args.levels)
    worker_cfg = {
        "seed": args.seed + global_update * 17,
        "tables_per_worker": args.tables_per_worker,
        "retrieval_budget_sec": args.retrieval_budget_sec,
        "rollout_fast_budget": bool(args.rollout_fast_budget),
        "max_partitions": args.max_partitions,
        "tribute_ratio": args.tribute_ratio,
        "levels": list(levels),
        "rounds_per_segment": args.rounds_per_segment,
        "max_steps_per_round": args.max_steps_per_round,
        "reward_scale": args.reward_scale,
        "gamma": args.gamma,
        "lam": args.lam,
    }

    # Setup workers (or in-process synchronous collector if num_workers == 0)
    procs: list[mp.Process] = []
    req_q: mp.Queue | None = None
    resp_qs: list[mp.Queue] = []
    round_q: mp.Queue | None = None
    mp_stop_event = None
    sync_ranker = None
    sync_slots: list[_TableSlot] = []

    if args.num_workers > 0:
        ctx_mp = mp.get_context("spawn")
        req_q = ctx_mp.Queue()
        round_q = ctx_mp.Queue()
        mp_stop_event = ctx_mp.Event()
        for wid in range(args.num_workers):
            rq = ctx_mp.Queue()
            resp_qs.append(rq)
            p = ctx_mp.Process(
                target=_worker_process_main,
                args=(wid, worker_cfg, req_q, rq, round_q, mp_stop_event),
                daemon=True,
            )
            p.start()
            procs.append(p)
    else:
        sync_ranker = _make_worker_ranker(
            args.retrieval_budget_sec,
            args.max_partitions,
            fast_budget=bool(args.rollout_fast_budget),
        )
        for tid in range(args.tables_per_worker):
            opp = league.sample_opponent(rng)
            l_team = rng.randrange(2)
            mode = "multi_round_tribute" if rng.random() < args.tribute_ratio else "single_random_level"
            env = GuandanTrainingEnv(
                mode=mode,
                levels=levels,
                rounds_per_segment=args.rounds_per_segment,
                max_steps_per_round=args.max_steps_per_round,
                reward_scale=args.reward_scale,
                seed=rng.randrange(1, 2**31 - 1),
            )
            sync_slots.append(_TableSlot(tid, env, env.reset_segment(), l_team, opp))

    coalesce_sec = max(0.0, float(args.infer_coalesce_ms) / 1000.0)

    def _collect_rollout(min_steps: int, *, is_post_warmup: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        rounds_here = 0
        level_counts: Counter[str] = Counter()
        tribute_counts: Counter[str] = Counter()
        rank_sec_sum = 0.0
        belief_sec_sum = 0.0
        infer_sec_sum = 0.0
        infer_calls = 0
        infer_items = 0
        step_total_worker = 0
        t_start = time.perf_counter()

        if args.num_workers == 0:
            assert sync_ranker is not None
            while len(collected) < min_steps and not stop_requested["flag"] and time.monotonic() < deadline_wall:
                by_tag: dict[str, list[tuple[_TableSlot, dict[str, Any]]]] = {}
                for slot in sync_slots:
                    if slot.obs is None:
                        opp = league.sample_opponent(rng)
                        l_team = rng.randrange(2)
                        mode = "multi_round_tribute" if rng.random() < args.tribute_ratio else "single_random_level"
                        slot.env = GuandanTrainingEnv(
                            mode=mode,
                            levels=levels,
                            rounds_per_segment=args.rounds_per_segment,
                            max_steps_per_round=args.max_steps_per_round,
                            reward_scale=args.reward_scale,
                            seed=rng.randrange(1, 2**31 - 1),
                        )
                        slot.obs = slot.env.reset_segment()
                        slot.opponent_tag = opp
                        slot.learner_team = l_team
                        slot.round_rows = []
                    tag, payload, immediate = _prepare_step_features(slot, sync_ranker)
                    feats = slot.pending_features
                    assert feats is not None
                    rank_sec_sum += float(feats["rank_sec"])
                    belief_sec_sum += float(feats["belief_sec"])
                    step_total_worker += 1
                    if immediate is not None:
                        rows, meta = _finish_step_on_slot(slot, immediate, 0.0, 0.0, gamma=args.gamma, lam=args.lam)
                        if meta is not None:
                            rounds_here += 1
                            level_counts[meta["level"]] += 1
                            tribute_counts[meta["tribute_kind"]] += 1
                            league.record_outcome(
                                meta["opponent_tag"],
                                learner_won=meta["learner_won"],
                                learner_grade=meta["learner_grade"],
                                is_post_warmup=is_post_warmup,
                            )
                            if rows:
                                collected.extend(rows)
                    else:
                        assert payload is not None
                        by_tag.setdefault(tag, []).append((slot, payload))
                for tag, pairs in by_tag.items():
                    ti0 = time.perf_counter()
                    outs = router.infer_batch(tag, [p for _, p in pairs], deterministic=(tag != "learner"))
                    infer_sec_sum += time.perf_counter() - ti0
                    infer_calls += 1
                    infer_items += len(pairs)
                    for (slot, _), out in zip(pairs, outs):
                        rows, meta = _finish_step_on_slot(
                            slot, int(out["slot"]), float(out["logp"]), float(out["value"]),
                            gamma=args.gamma, lam=args.lam,
                        )
                        if meta is not None:
                            rounds_here += 1
                            level_counts[meta["level"]] += 1
                            tribute_counts[meta["tribute_kind"]] += 1
                            league.record_outcome(
                                meta["opponent_tag"],
                                learner_won=meta["learner_won"],
                                learner_grade=meta["learner_grade"],
                                is_post_warmup=is_post_warmup,
                            )
                            if rows:
                                collected.extend(rows)
        else:
            assert req_q is not None and round_q is not None
            while len(collected) < min_steps and not stop_requested["flag"] and time.monotonic() < deadline_wall:
                # Drain any completed rounds first
                while True:
                    try:
                        rows, meta, r_sec, b_sec, s_cnt = round_q.get_nowait()
                    except Empty:
                        break
                    rounds_here += 1
                    level_counts[meta["level"]] += 1
                    tribute_counts[meta["tribute_kind"]] += 1
                    rank_sec_sum += r_sec
                    belief_sec_sum += b_sec
                    step_total_worker += s_cnt
                    league.record_outcome(
                        meta["opponent_tag"],
                        learner_won=meta["learner_won"],
                        learner_grade=meta["learner_grade"],
                        is_post_warmup=is_post_warmup,
                    )
                    if rows:
                        collected.extend(rows)
                if len(collected) >= min_steps:
                    break

                # Coalesce pending inference / lineup requests
                infer_by_tag: dict[str, list[tuple[int, int, dict[str, Any]]]] = {}
                coalesce_end = time.perf_counter() + coalesce_sec
                pulled = 0
                while pulled < args.infer_batch:
                    timeout = max(0.0, coalesce_end - time.perf_counter()) if pulled > 0 else 0.05
                    try:
                        item = req_q.get(timeout=timeout)
                    except Empty:
                        break
                    kind, wid, tid, tag, payload = item
                    if kind == "need_lineup":
                        opp = league.sample_opponent(rng)
                        l_team = rng.randrange(2)
                        resp_qs[wid].put(("lineup", tid, {"opponent_tag": opp, "learner_team": l_team}))
                    elif kind == "infer":
                        infer_by_tag.setdefault(str(tag), []).append((wid, tid, payload))
                        pulled += 1
                    if pulled > 0 and time.perf_counter() >= coalesce_end:
                        break

                for tag, batch_items in infer_by_tag.items():
                    ti0 = time.perf_counter()
                    outs = router.infer_batch(tag, [p for _, _, p in batch_items], deterministic=(tag != "learner"))
                    infer_sec_sum += time.perf_counter() - ti0
                    infer_calls += 1
                    infer_items += len(batch_items)
                    for (wid, tid, _), out in zip(batch_items, outs):
                        resp_qs[wid].put(("action", tid, out))

                # Detect dead worker processes fast
                for p in procs:
                    if not p.is_alive() and p.exitcode not in (None, 0):
                        raise RuntimeError(f"sampling worker exited abnormally with code {p.exitcode}")

        stats = {
            "collect_sec": round(time.perf_counter() - t_start, 3),
            "steps_collected": len(collected),
            "rounds_completed": rounds_here,
            "worker_steps": step_total_worker,
            "rank_sec_sum": round(rank_sec_sum, 3),
            "belief_sec_sum": round(belief_sec_sum, 3),
            "infer_sec_sum": round(infer_sec_sum, 4),
            "infer_calls": infer_calls,
            "infer_items": infer_items,
            "avg_infer_batch": round(infer_items / max(1, infer_calls), 2),
            "levels": dict(sorted(level_counts.items())),
            "tribute": dict(tribute_counts),
        }
        return collected, stats

    metrics_path = output_dir / "metrics.jsonl"
    updates_this_session = 0
    last_snapshot_dir: Path | None = None
    last_metrics: dict[str, Any] = {}
    last_critic_replay_stats: dict[str, float] = {}

    try:
        while updates_this_session < args.max_updates and not stop_requested["flag"] and time.monotonic() < deadline_wall:
            is_post_warmup_next = global_update >= args.critic_warmup_updates
            rows, collect_stats = _collect_rollout(args.min_update_steps, is_post_warmup=is_post_warmup_next)
            if len(rows) < args.min_update_steps:
                # Hit soft deadline or stop signal mid-collection -> exit cleanly and save!
                break

            # Ensure any background GPU0 Critic Replay from the previous update is cleanly finished.
            bg_stats = _join_bg_critic()
            if bg_stats:
                last_critic_replay_stats = bg_stats

            t_upd0 = time.perf_counter()
            cpu_batch = _stack_rollout(rows)
            n_rows = int(cpu_batch["state"].shape[0])
            ev = _explained_variance(cpu_batch["returns"], cpu_batch["value"])
            value_only = global_update < args.critic_warmup_updates

            ref_logits_all = None
            if not value_only and args.ref_kl_coef > 0.0:
                ref_logits_all = router.compute_anchor_logits(
                    cpu_batch["state"], cpu_batch["candidates"], cpu_batch["mask"], cpu_batch["history"]
                )

            tactical_cats = None
            if not value_only and not args.disable_tactical_resampling:
                tactical_cats = tactical_row_categories(
                    cpu_batch["state"], cpu_batch["candidates"], cpu_batch["mask"], cpu_batch["team_belief_labels"]
                )

            model.train()
            epoch_infos: list[dict[str, float]] = []
            kl_stopped = False
            for ep in range(args.epochs):
                if tactical_cats is not None:
                    indices = stratified_epoch_indices(
                        tactical_cats, n_rows, seed=args.seed + global_update * 13 + ep
                    )
                else:
                    indices = np.random.permutation(n_rows)
                ep_kls: list[float] = []
                for start in range(0, n_rows, args.batch_size):
                    idx = indices[start : start + args.batch_size]
                    mb_np = {k: v[idx] for k, v in cpu_batch.items() if k != "value"}
                    if ref_logits_all is not None:
                        mb_np["ref_logits"] = ref_logits_all[idx]
                    info = agent.update(tensor_batch(mb_np, train_dev), value_only=value_only)
                    epoch_infos.append(info)
                    ep_kls.append(info.get("kl", 0.0))
                if not value_only and ep_kls and (sum(ep_kls) / len(ep_kls)) > 1.5 * args.target_kl:
                    kl_stopped = True
                    break

            # Optional AlphaStar-style KSCB human supervised anchor steps on GPU0 (post-warmup).
            kscb_stats: dict[str, float] = {}
            if not value_only and kscb_dataset is not None and args.kscb_aux_coef > 0.0 and args.kscb_aux_steps > 0:
                k_ces: list[float] = []
                k_top1s: list[float] = []
                k_vls: list[float] = []
                k_skips = 0.0
                for ks in range(args.kscb_aux_steps):
                    k_batch_np = kscb_dataset.sample_batch(
                        args.kscb_aux_batch_size, seed=args.seed + global_update * 97 + ks
                    )
                    k_batch_t = {
                        "state": torch.as_tensor(k_batch_np["state"], dtype=torch.float32, device=train_dev),
                        "candidates": torch.as_tensor(k_batch_np["candidates"], dtype=torch.float32, device=train_dev),
                        "mask": torch.as_tensor(k_batch_np["mask"], dtype=torch.float32, device=train_dev),
                        "history": torch.as_tensor(k_batch_np["history"], dtype=torch.float32, device=train_dev),
                        "action": torch.as_tensor(k_batch_np["action"], dtype=torch.long, device=train_dev),
                        "sample_weight": torch.as_tensor(k_batch_np["sample_weight"], dtype=torch.float32, device=train_dev),
                        "returns": torch.as_tensor(k_batch_np["returns"], dtype=torch.float32, device=train_dev),
                        "return_mask": torch.as_tensor(k_batch_np["return_mask"], dtype=torch.float32, device=train_dev),
                    }
                    k_res = agent.update_kscb_anchor(
                        k_batch_t,
                        coef=args.kscb_aux_coef,
                        label_smoothing=args.kscb_label_smoothing,
                    )
                    if math.isfinite(k_res.get("kscb_ce", float("nan"))):
                        k_ces.append(k_res["kscb_ce"])
                    k_top1s.append(k_res.get("kscb_top1", 0.0))
                    k_vls.append(k_res.get("kscb_val_loss", 0.0))
                    k_skips += k_res.get("skipped_nonfinite", 0.0)
                kscb_stats = {
                    "kscb_ce": round(sum(k_ces) / len(k_ces), 5) if k_ces else 0.0,
                    "kscb_top1": round(sum(k_top1s) / len(k_top1s), 4) if k_top1s else 0.0,
                    "kscb_val_loss": round(sum(k_vls) / len(k_vls), 5) if k_vls else 0.0,
                    "kscb_skipped": k_skips,
                }

            if train_dev.type == "cuda":
                torch.cuda.synchronize(train_dev)
            # Push freshly updated weights GPU0 -> GPU1 immediately so next rollout is strict on-policy!
            router.sync_learner_weights(model)
            update_sec = time.perf_counter() - t_upd0

            critic_replay.add(cpu_batch)

            global_update += 1
            updates_this_session += 1
            total_steps += n_rows
            total_rounds += int(collect_stats["rounds_completed"])

            # Average training stats
            avg_info: dict[str, float] = {}
            if epoch_infos:
                for k in ("loss", "policy_loss", "value_loss", "entropy", "kl", "ref_kl",
                          "clip_rate", "team_belief_loss", "team_belief_accuracy", "skipped_nonfinite"):
                    vals = [d[k] for d in epoch_infos if k in d]
                    if vals:
                        avg_info[k] = round(sum(vals) / len(vals), 6)
            if kscb_stats:
                avg_info.update(kscb_stats)
            if last_critic_replay_stats:
                avg_info.update(last_critic_replay_stats)

            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated(train_dev) / (1024 * 1024), 1)
                if train_dev.type == "cuda"
                else 0.0
            )
            opp_vram_mb = (
                round(torch.cuda.max_memory_allocated(opp_dev) / (1024 * 1024), 1)
                if opp_dev.type == "cuda" and opp_dev != train_dev
                else 0.0
            )
            # Only mark best.json AFTER critic warmup AND with sufficient post-warmup anchor games!
            mark_best = False
            win_n, win_mean = league.recent_anchor_stats()
            if (
                not value_only
                and win_mean is not None
                and win_n >= args.min_best_anchor_games
                and win_mean > best_anchor_grade
            ):
                best_anchor_grade = win_mean
                mark_best = True

            record = {
                "global_update": global_update,
                "session_update": updates_this_session,
                "total_steps": total_steps,
                "total_rounds": total_rounds,
                "phase": "critic_warmup" if value_only else "joint_ppo",
                "explained_variance": round(ev, 4),
                "kl_stopped": kl_stopped,
                "update_sec": round(update_sec, 3),
                "steps_per_sec": round(n_rows / max(1e-6, collect_stats["collect_sec"] + update_sec), 1),
                "peak_vram_mb": peak_vram_mb,
                "opp_peak_vram_mb": opp_vram_mb,
                "dual_gpu_async": bool(router.separate_learner_infer),
                "elapsed_hours": round((time.monotonic() - started_wall) / 3600.0, 4),
                "train": avg_info,
                "collect": collect_stats,
                "league": league.summary(),
            }
            last_metrics = record
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            print(
                f"[phase2-ppo] upd={global_update} phase={record['phase']} steps={n_rows} "
                f"sps={record['steps_per_sec']} bs={collect_stats['avg_infer_batch']} "
                f"ev={record['explained_variance']} vf={avg_info.get('value_loss', 0):.4f} "
                f"pg={avg_info.get('policy_loss', 0):.4f} kl={avg_info.get('kl', 0):.5f} "
                f"ref_kl={avg_info.get('ref_kl', 0):.5f} ent={avg_info.get('entropy', 0):.3f} "
                f"vram={peak_vram_mb}/{opp_vram_mb}MB",
                flush=True,
            )

            need_league_add = (
                args.league_add_every > 0
                and global_update > args.critic_warmup_updates
                and (global_update % args.league_add_every == 0)
            )
            need_save = (global_update % args.save_every_updates == 0) or need_league_add or mark_best
            if need_save:
                session_state = {
                    "global_update": global_update,
                    "total_steps": total_steps,
                    "total_rounds": total_rounds,
                    "best_anchor_grade": best_anchor_grade,
                    "last_metrics": record,
                }
                last_snapshot_dir = snap_mgr.save_snapshot(
                    update=global_update,
                    model=model,
                    optimizer=optimizer,
                    optimizer_config=opt_cfg,
                    session_state=session_state,
                    league_state=league.to_dict(),
                    metadata={"train_device": str(train_dev), "opponent_device": str(opp_dev)},
                    mark_best=mark_best,
                    protected_updates=league.protected_updates(),
                )
                if need_league_add:
                    tag = league.add_historical(global_update, last_snapshot_dir / "model.pt")
                    router.ensure_historical_loaded(tag, str(last_snapshot_dir / "model.pt"))

            # Launch PPG-style disjoint Critic Replay on GPU0 (overlaps concurrently with GPU1 rollout!).
            if updates_this_session < args.max_updates and not stop_requested["flag"] and time.monotonic() < deadline_wall:
                sync_cr_stats = _launch_critic_replay(args.seed + global_update * 53)
                if sync_cr_stats:
                    last_critic_replay_stats = sync_cr_stats

        # Ensure any in-flight GPU0 Critic Replay completes cleanly before final snapshot.
        final_bg = _join_bg_critic()
        if final_bg:
            last_critic_replay_stats = final_bg

        # Always persist final snapshot if any update ran since last save
        if updates_this_session > 0 and (
            last_snapshot_dir is None or last_snapshot_dir.name != f"u{global_update:06d}"
        ):
            session_state = {
                "global_update": global_update,
                "total_steps": total_steps,
                "total_rounds": total_rounds,
                "best_anchor_grade": best_anchor_grade,
                "last_metrics": last_metrics,
            }
            last_snapshot_dir = snap_mgr.save_snapshot(
                update=global_update,
                model=model,
                optimizer=optimizer,
                optimizer_config=opt_cfg,
                session_state=session_state,
                league_state=league.to_dict(),
                metadata={"train_device": str(train_dev), "opponent_device": str(opp_dev), "final_exit": True},
                protected_updates=league.protected_updates(),
            )
    finally:
        try:
            _join_bg_critic()
        except Exception:
            pass
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)
        if mp_stop_event is not None:
            mp_stop_event.set()
        for rq in resp_qs:
            try:
                rq.put_nowait(("stop", -1, None))
            except Exception:
                pass
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=2.0)

    summary = {
        "global_update": global_update,
        "updates_this_session": updates_this_session,
        "total_steps": total_steps,
        "total_rounds": total_rounds,
        "train_device": str(train_dev),
        "train_device_name": device_name(train_dev),
        "opponent_device": str(opp_dev),
        "dual_gpu_async": bool(router.separate_learner_infer),
        "last_snapshot": str(last_snapshot_dir) if last_snapshot_dir else None,
        "stopped_early": bool(stop_requested["flag"] or time.monotonic() >= deadline_wall),
        "elapsed_sec": round(time.monotonic() - started_wall, 2),
        "league": league.summary(),
    }
    (output_dir / "session_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init-checkpoint", default="", help="Warm-start checkpoint (e.g. v0.1.1).")
    p.add_argument("--anchor-checkpoint", default="", help="Frozen anchor for league & ref KL (defaults to --init-checkpoint).")
    p.add_argument("--resume-dir", default="", help="Resume directory containing latest.json or a uXXXXXX snapshot dir.")
    p.add_argument("--allow-lr-override", action="store_true", help="Allow changing --lr when resuming optimizer state.")
    p.add_argument("--output", required=True, help="Output directory for snapshots and metrics.jsonl.")
    p.add_argument("--train-device", default="auto")
    p.add_argument("--opponent-device", default="auto")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--tables-per-worker", type=int, default=20)
    p.add_argument("--infer-batch", type=int, default=64)
    p.add_argument("--infer-coalesce-ms", type=float, default=8.0)
    p.add_argument("--retrieval-budget-sec", type=float, default=1.0)
    p.add_argument("--rollout-fast-budget", action="store_true", help="Use RetrievalBudget.rollout_fast during RL sampling.")
    p.add_argument("--max-partitions", type=int, default=6)
    p.add_argument("--levels", default="".join(ALL_LEVELS))
    p.add_argument("--tribute-ratio", type=float, default=0.5)
    p.add_argument("--rounds-per-segment", type=int, default=3)
    p.add_argument("--max-steps-per-round", type=int, default=400)
    p.add_argument("--reward-scale", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--min-update-steps", type=int, default=8192)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--train-iters", type=int, default=2)
    p.add_argument("--lr", type=float, default=2.5e-5)
    p.add_argument("--weight-decay", type=float, default=1.0e-5)
    p.add_argument("--clip-ratio", type=float, default=0.10)
    p.add_argument("--dual-clip", type=float, default=3.0)
    p.add_argument("--target-kl", type=float, default=0.025)
    p.add_argument("--entropy-coef", type=float, default=0.025)
    p.add_argument("--value-coef", type=float, default=0.5)
    p.add_argument("--team-belief-coef", type=float, default=0.05)
    p.add_argument("--ref-kl-coef", type=float, default=0.003)
    p.add_argument("--ref-kl-temperature", type=float, default=1.5)
    p.add_argument("--critic-warmup-updates", type=int, default=6)
    p.add_argument("--critic-replay-capacity", type=int, default=65536)
    p.add_argument("--critic-replay-samples", type=int, default=16384)
    p.add_argument("--critic-replay-epochs", type=int, default=2)
    p.add_argument("--critic-replay-batch-size", type=int, default=1024)
    p.add_argument("--kscb-shard-dir", default="", help="Optional pre-extracted KSCB .npz shard directory for human anchoring.")
    p.add_argument("--kscb-aux-coef", type=float, default=0.08)
    p.add_argument("--kscb-aux-steps", type=int, default=4)
    p.add_argument("--kscb-aux-batch-size", type=int, default=512)
    p.add_argument("--kscb-label-smoothing", type=float, default=0.05)
    p.add_argument("--min-best-anchor-games", type=int, default=80)
    p.add_argument("--disable-tactical-resampling", action="store_true")
    p.add_argument("--self-play-prob", type=float, default=0.40)
    p.add_argument("--anchor-prob", type=float, default=0.25)
    p.add_argument("--historical-prob", type=float, default=0.25)
    p.add_argument("--retrieval-prob", type=float, default=0.10)
    p.add_argument("--league-add-every", type=int, default=20)
    p.add_argument("--league-max-snapshots", type=int, default=12)
    p.add_argument("--max-updates", type=int, default=1000)
    p.add_argument("--max-hours", type=float, default=10.5)
    p.add_argument("--save-every-updates", type=int, default=10)
    p.add_argument("--keep-snapshots", type=int, default=3)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--candidate-hidden-dim", type=int, default=192)
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_training(args)
    print("[phase2-ppo] session complete:", json.dumps(summary, ensure_ascii=False, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
