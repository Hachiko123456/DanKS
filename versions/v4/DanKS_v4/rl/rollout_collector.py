"""Interleaved multi-env zero-copy SHM GPU & single-core CPU rollout collector + PFSP pool.

Supports both execution backends behind one unified persistent worker-pool interface:
  1. ``backend="shm_gpu"`` (Colab L4 primary): central CUDA ``SHMInferenceServer`` with
     zero-copy SharedMemory slots + ``num_workers`` lightweight CPU env worker processes
     (default 16 workers on L4, ``OMP_NUM_THREADS=1``) hitting ``B = 12-16`` GPU
     micro-batches with zero GIL contention and zero changes to ``SHMInferenceServer``.
  2. ``backend="cpu_workers"``: ``num_workers`` persistent single-core CPU worker processes
     (``OMP_NUM_THREADS=1``, ``torch.set_num_threads(1)``, local deploy-only ``DanKSv4Net``
     + ``gc.freeze()``), with zero-pickle SHM hot weight updates.

Rollout & Advantage Guarantees:
  - Exact ``67%`` wild-partner (``partner_mode=0``, 1 ``v4_current`` seat + ``v4_hco_avg``
    partner vs ``2 x v4_hco_winner`` or ``fabledan_vaccine_prob`` FableDan opponents; records
    ONLY the 1 ``v4_current`` seat) / ``33%`` self-play (``partner_mode=1``, ``2 x v4_current``
    vs PFSP historical snapshot; records BOTH ``v4_current`` seats) schedule via
    :class:`EpisodeModeScheduler`.
  - Rollout workers NEVER run ``OracleCritic``. Main process populates ``CSRRolloutBuffer``,
    runs ONE batched ``@torch.inference_mode()`` GPU ``model.forward_oracle_critic(...)``
    backfill into ``buffer.old_value``, and computes exact ``compute_per_seat_gae(gamma=1.0,
    gae_lambda=0.95)``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gc
import math
import multiprocessing as mp
from multiprocessing.connection import Connection, wait
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import random
import sys
import time
import traceback
from typing import Any, Literal
import warnings

import numpy as np
import torch
from torch import Tensor

from DanKS_v4.core import native_bridge
from DanKS_v4.core import schema as _schema
from DanKS_v4.core.schema import (
    ACTION_COL_CARD_COUNT,
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_PASS,
    ACTION_COL_NONBOMB_WILD_WASTE,
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_TO_IDX,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    NATURAL_RANKS,
    STATE_COL_HAND_SIZE,
    STATE_COL_IS_FREE_LEAD,
    STATE_DIM,
    STATE_OFFSET_LAST_PLAYER,
    normalize_card,
)
from DanKS_v4.model.network import (
    DanKSv4Net,
    ModelConfig,
    _infer_forbidden_prefixes_from_sd,
    load_deploy_checkpoint,
)
from DanKS_v4.rl.csr_buffer import (
    CSRRolloutBuffer,
    EpisodeModeScheduler,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v4.rl.env_v4 import (
    ALL_LEVELS,
    V4FableDanAgent,
    V4GuandanEnv,
    fabledan_assets_available,
    generate_deterministic_deal,
)
from DanKS_v4.rl.shm_inference_server import (
    SHMInferenceClient,
    SHMInferenceServer,
    SHMWorkerConfig,
)

# Regime & opponent-bucket constants (aligned with core/schema.py Wave 5 Rev 2).
REGIME_WILD_HCO: int = 0
REGIME_WILD_FABLEDAN: int = 1
REGIME_SP_PFSP: int = 2
REGIME_SP_FABLEDAN: int = 3

NUM_OPPONENT_BUCKETS: int = int(getattr(_schema, "NUM_OPPONENT_BUCKETS", 4))
OPP_BUCKET_HCO_WINNER: int = int(getattr(_schema, "OPP_BUCKET_HCO_WINNER", 0))
OPP_BUCKET_FABLEDAN: int = int(getattr(_schema, "OPP_BUCKET_FABLEDAN", 1))
OPP_BUCKET_PFSP_ANCHOR: int = int(getattr(_schema, "OPP_BUCKET_PFSP_ANCHOR", 2))
OPP_BUCKET_PFSP_HIST: int = int(getattr(_schema, "OPP_BUCKET_PFSP_HIST", 3))

VALID_STYLE_PROFILES: tuple[str, ...] = ("balanced", "aggro", "control", "exploiter")

_SINGLE_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

_STR_TO_DTYPE: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


# ---------------------------------------------------------------------------
# Deploy State-Dict Extraction & Zero-Pickle SHM Weight Packing (for cpu_workers)
# ---------------------------------------------------------------------------


def extract_deploy_state_dict(
    src: DanKSv4Net | Mapping[str, Tensor],
    *,
    model_config: ModelConfig | None = None,
) -> dict[str, Tensor]:
    """Return a clean detached CPU deploy-only ``state_dict`` honoring ``use_belief_in_actor``."""
    if isinstance(src, DanKSv4Net):
        return src.deploy_state_dict()
    forbidden = _infer_forbidden_prefixes_from_sd(src, model_config=model_config)
    out: dict[str, Tensor] = {}
    for k, v in src.items():
        ks = str(k)
        if any(ks.startswith(p) for p in forbidden):
            continue
        out[ks] = v.detach().to(device="cpu").contiguous().clone()
    return out


def _attach_shm_untracked(name: str) -> SharedMemory:
    if sys.version_info >= (3, 13):
        return SharedMemory(name=name, create=False, track=False)
    shm = SharedMemory(name=name, create=False)
    if os.name != "nt":
        from multiprocessing import resource_tracker

        try:
            resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
        except Exception:
            pass
    return shm


def _pack_sd_to_shm(
    state_dict: Mapping[str, Tensor],
    existing: SharedMemory | None,
) -> tuple[SharedMemory, list[tuple[str, tuple[int, ...], str, int, int]]]:
    specs: list[tuple[str, tuple[int, ...], str, int, int]] = []
    tensors: list[Tensor] = []
    offset = 0
    for k, raw_t in state_dict.items():
        t = raw_t.detach().to(device="cpu").contiguous()
        dtype_name = str(t.dtype).replace("torch.", "")
        nbytes = int(t.numel() * t.element_size())
        offset = (offset + 7) & ~7
        specs.append((str(k), tuple(int(d) for d in t.shape), dtype_name, offset, nbytes))
        tensors.append(t)
        offset += nbytes

    total_bytes = max(64, (offset + 63) & ~63)
    need_new = existing is None or existing.size < total_bytes
    shm = SharedMemory(create=True, size=total_bytes) if need_new else existing
    assert shm is not None

    buf_u8: np.ndarray | None = None
    try:
        buf_u8 = np.ndarray((shm.size,), dtype=np.uint8, buffer=shm.buf)
        for (_, _, _, off, nbytes), t in zip(specs, tensors):
            if nbytes == 0:
                continue
            np.copyto(buf_u8[off : off + nbytes], t.reshape(-1).view(torch.uint8).numpy())
        buf_u8 = None
    except BaseException:
        buf_u8 = None
        if need_new:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        raise

    if need_new and existing is not None:
        try:
            existing.close()
        finally:
            try:
                existing.unlink()
            except FileNotFoundError:
                pass
    return shm, specs


def _unpack_sd_from_shm(
    shm_name: str,
    specs: list[tuple[str, tuple[int, ...], str, int, int]],
) -> dict[str, Tensor]:
    shm = _attach_shm_untracked(shm_name)
    try:
        out: dict[str, Tensor] = {}
        for k, shape, dtype_name, off, nbytes in specs:
            td = _STR_TO_DTYPE[dtype_name]
            if nbytes == 0:
                out[k] = torch.empty(shape, dtype=td)
            else:
                raw = np.frombuffer(shm.buf, dtype=np.uint8, count=nbytes, offset=off).copy()
                out[k] = torch.from_numpy(raw).view(td).reshape(shape)
        return out
    finally:
        shm.close()


# ---------------------------------------------------------------------------
# PFSP Opponent Pool
# ---------------------------------------------------------------------------


@dataclass
class PFSPEntry:
    """One historical v4 deploy opponent entry tracked by :class:`PFSPPool`."""

    entry_id: str
    step: int
    ema_wr: float = 0.50
    games_played: int = 0
    checkpoint_path: str | None = None
    pinned: bool = False
    last_sampled_update: int = 0


class PFSPPool:
    """Prioritized Fictitious Self-Play opponent pool with serializable resume state.

    Samples historical deploy snapshots proportional to ``(1 - ema_wr)^p + eps``
    (where ``ema_wr`` is ``v4_current``'s EMA win rate against that snapshot),
    prioritizing harder opponents while protecting pinned anchors from eviction
    and boosting cold slots that have not been sampled for ``>= 8`` rounds.
    """

    def __init__(
        self,
        *,
        max_pool_size: int = 12,
        pfsp_p: float = 2.0,
        pfsp_eps: float = 0.05,
        ema_alpha: float = 0.03,
        pool_dir: str | Path | None = None,
        model_config: ModelConfig | None = None,
    ) -> None:
        if int(max_pool_size) < 1:
            raise ValueError(f"max_pool_size must be >= 1, got {max_pool_size}")
        self.max_pool_size = int(max_pool_size)
        self.pfsp_p = float(pfsp_p)
        self.pfsp_eps = float(pfsp_eps)
        self.ema_alpha = float(ema_alpha)
        self.pool_dir: Path | None = Path(pool_dir) if pool_dir is not None else None
        if self.pool_dir is not None:
            self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.model_config: ModelConfig = model_config if model_config is not None else ModelConfig()

        self._entries: list[PFSPEntry] = []
        self._mem_state_dicts: dict[str, dict[str, Tensor]] = {}
        self._counter: int = 0
        self._sample_round: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> list[PFSPEntry]:
        return list(self._entries)

    def add_snapshot(
        self,
        model_or_sd: DanKSv4Net | Mapping[str, Tensor],
        *,
        step: int,
        entry_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        pinned: bool = False,
    ) -> PFSPEntry:
        """Add a deploy snapshot to the PFSP pool, evicting the easiest unpinned snapshot if full."""
        self._counter += 1
        eid = str(entry_id) if entry_id is not None else f"pfsp_u{int(step):06d}_{self._counter:03d}"

        if len(self._entries) >= self.max_pool_size:
            # Evict ONLY unpinned entries (highest v4_current win rate, tie-break oldest step),
            # never evicting pinned anchors and never evicting the newest unpinned entry when >1 exist.
            unpinned_idxs = [i for i, e in enumerate(self._entries) if not e.pinned]
            if unpinned_idxs:
                candidates = unpinned_idxs[:-1] if len(unpinned_idxs) > 1 else unpinned_idxs
                evict_idx = max(
                    candidates,
                    key=lambda i: (self._entries[i].ema_wr, -self._entries[i].step),
                )
                evicted = self._entries.pop(evict_idx)
                self._mem_state_dicts.pop(evicted.entry_id, None)
                if evicted.checkpoint_path is not None:
                    try:
                        Path(evicted.checkpoint_path).unlink(missing_ok=True)
                    except OSError:
                        pass

        ckpt_path: str | None = None
        if self.pool_dir is not None:
            dst = self.pool_dir / f"{eid}.pt"
            if isinstance(model_or_sd, DanKSv4Net):
                model_or_sd.export_deploy_checkpoint(dst, metadata=metadata)
            else:
                tmp_net = DanKSv4Net(self.model_config, deploy_only=True)
                tmp_net.load_state_dict(
                    extract_deploy_state_dict(model_or_sd, model_config=self.model_config),
                    strict=True,
                )
                tmp_net.export_deploy_checkpoint(dst, metadata=metadata)
            ckpt_path = str(dst)
        else:
            self._mem_state_dicts[eid] = extract_deploy_state_dict(
                model_or_sd, model_config=self.model_config
            )

        entry = PFSPEntry(
            entry_id=eid,
            step=int(step),
            ema_wr=0.50,
            games_played=0,
            checkpoint_path=ckpt_path,
            pinned=bool(pinned),
            last_sampled_update=int(self._sample_round),
        )
        self._entries.append(entry)
        return entry

    def prune_after_step(self, max_step: int) -> int:
        """Remove (and unlink .pt files for) any unpinned entries with ``entry.step > max_step``."""
        limit = int(max_step)
        kept: list[PFSPEntry] = []
        pruned = 0
        for entry in self._entries:
            if (not entry.pinned) and int(entry.step) > limit:
                pruned += 1
                self._mem_state_dicts.pop(entry.entry_id, None)
                if entry.checkpoint_path is not None:
                    try:
                        Path(entry.checkpoint_path).unlink(missing_ok=True)
                    except OSError:
                        pass
            else:
                kept.append(entry)
        self._entries = kept
        return pruned

    def mark_sampled(self, entry_id: str, update_step: int | None = None) -> None:
        """Record that ``entry_id`` was sampled at ``update_step`` (defaults to current sample round)."""
        target = self._sample_round if update_step is None else int(update_step)
        for entry in self._entries:
            if entry.entry_id == entry_id:
                entry.last_sampled_update = target
                return

    def active_checkpoint_filenames(self) -> set[str]:
        """Return basenames of all active on-disk PFSP snapshot checkpoints."""
        return {
            Path(e.checkpoint_path).name
            for e in self._entries
            if e.checkpoint_path is not None
        }

    def get_deploy_state_dict(self, entry_id: str) -> dict[str, Tensor]:
        """Return detached CPU deploy ``state_dict`` for ``entry_id``."""
        if entry_id in self._mem_state_dicts:
            return self._mem_state_dicts[entry_id]
        for entry in self._entries:
            if entry.entry_id == entry_id and entry.checkpoint_path:
                net, _ = load_deploy_checkpoint(entry.checkpoint_path, map_location="cpu")
                return net.deploy_state_dict()
        raise KeyError(f"Unknown PFSP entry_id={entry_id!r}")

    def sampling_probabilities(self, *, apply_recency_boost: bool = False) -> np.ndarray:
        """Compute PFSP sampling distribution proportional to ``(1 - wr)^p + eps``.

        When ``apply_recency_boost=True``, any entry not sampled in ``>= 8`` rounds
        receives a minimum sampling weight floor ``0.5 * mean_w`` so no entry freezes
        permanently in a cold slot with stale ``ema_wr``.
        """
        if not self._entries:
            return np.zeros((0,), dtype=np.float64)
        wrs = np.array([min(1.0, max(0.0, e.ema_wr)) for e in self._entries], dtype=np.float64)
        raw = np.power(1.0 - wrs, self.pfsp_p) + self.pfsp_eps
        if apply_recency_boost:
            mean_w = float(raw.mean())
            floor_w = 0.5 * mean_w
            for idx, e in enumerate(self._entries):
                if (self._sample_round - int(e.last_sampled_update)) >= 8 and raw[idx] < floor_w:
                    raw[idx] = floor_w
        total = float(raw.sum())
        if total <= 0.0:
            return np.full((len(self._entries),), 1.0 / len(self._entries), dtype=np.float64)
        return raw / total

    def sample_entry(self, rng: np.random.Generator) -> PFSPEntry | None:
        if not self._entries:
            return None
        probs = self.sampling_probabilities()
        idx = int(rng.choice(len(self._entries), p=probs))
        return self._entries[idx]

    def sample_distinct_entries(
        self,
        k: int,
        rng: np.random.Generator,
        *,
        current_update: int | None = None,
    ) -> list[PFSPEntry]:
        """Sample up to ``k`` distinct entries weighted by PFSP probabilities (without replacement)."""
        if not self._entries or k <= 0:
            return []
        if current_update is not None:
            self._sample_round = max(self._sample_round + 1, int(current_update))
        else:
            self._sample_round += 1
        if len(self._entries) <= k:
            chosen = list(self._entries)
        else:
            probs = self.sampling_probabilities(apply_recency_boost=True)
            idxs = rng.choice(len(self._entries), size=int(k), replace=False, p=probs)
            chosen = [self._entries[int(i)] for i in idxs]
        for entry in chosen:
            entry.last_sampled_update = self._sample_round
        return chosen

    def update_win_rate(self, entry_id: str, current_won: float) -> None:
        """Update EMA win rate of ``v4_current`` against ``entry_id``."""
        won_f = float(current_won)
        for entry in self._entries:
            if entry.entry_id == entry_id:
                entry.games_played += 1
                alpha = max(self.ema_alpha, 1.0 / float(entry.games_played))
                entry.ema_wr = (1.0 - alpha) * entry.ema_wr + alpha * won_f
                return

    def state_dict(self) -> dict[str, Any]:
        """Serialize PFSP pool metadata (and in-memory weights if ``pool_dir`` is None)."""
        entries_payload = [
            {
                "entry_id": e.entry_id,
                "step": int(e.step),
                "ema_wr": float(e.ema_wr),
                "games_played": int(e.games_played),
                "checkpoint_path": e.checkpoint_path,
                "pinned": bool(e.pinned),
                "last_sampled_update": int(e.last_sampled_update),
            }
            for e in self._entries
        ]
        return {
            "max_pool_size": self.max_pool_size,
            "pfsp_p": self.pfsp_p,
            "pfsp_eps": self.pfsp_eps,
            "ema_alpha": self.ema_alpha,
            "pool_dir": str(self.pool_dir) if self.pool_dir is not None else None,
            "counter": self._counter,
            "sample_round": self._sample_round,
            "entries": entries_payload,
            "mem_state_dicts": (
                {}
                if self.pool_dir is not None
                else {
                    eid: {k: v.detach().cpu().clone() for k, v in sd.items()}
                    for eid, sd in self._mem_state_dicts.items()
                }
            ),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore PFSP pool state across Colab disconnects/resumes."""
        self.max_pool_size = int(state.get("max_pool_size", self.max_pool_size))
        self.pfsp_p = float(state.get("pfsp_p", self.pfsp_p))
        self.pfsp_eps = float(state.get("pfsp_eps", self.pfsp_eps))
        self.ema_alpha = float(state.get("ema_alpha", self.ema_alpha))
        self._counter = int(state.get("counter", 0))
        self._sample_round = int(state.get("sample_round", 0))

        self._entries = []
        self._mem_state_dicts = {}
        raw_mem = state.get("mem_state_dicts") or {}

        for item in state.get("entries", ()):
            eid = str(item["entry_id"])
            cpath = item.get("checkpoint_path")
            # Re-resolve path inside current pool_dir if relocated (e.g. Drive <-> local SSD)
            if cpath is not None and not Path(cpath).is_file() and self.pool_dir is not None:
                local_cand = self.pool_dir / Path(cpath).name
                if local_cand.is_file():
                    cpath = str(local_cand)
            if cpath is not None and Path(cpath).is_file():
                self._entries.append(
                    PFSPEntry(
                        entry_id=eid,
                        step=int(item["step"]),
                        ema_wr=float(item["ema_wr"]),
                        games_played=int(item["games_played"]),
                        checkpoint_path=str(cpath),
                        pinned=bool(item.get("pinned", False)),
                        last_sampled_update=int(item.get("last_sampled_update", 0)),
                    )
                )
            elif eid in raw_mem:
                self._mem_state_dicts[eid] = {
                    str(k): v.detach().cpu().clone() for k, v in raw_mem[eid].items()
                }
                self._entries.append(
                    PFSPEntry(
                        entry_id=eid,
                        step=int(item["step"]),
                        ema_wr=float(item["ema_wr"]),
                        games_played=int(item["games_played"]),
                        checkpoint_path=None,
                        pinned=bool(item.get("pinned", False)),
                        last_sampled_update=int(item.get("last_sampled_update", 0)),
                    )
                )


# ---------------------------------------------------------------------------
# Rollout Configuration & Episode Specification
# ---------------------------------------------------------------------------


def _default_cpp_num_threads() -> int:
    """Choose a balanced default C++ EnvPool worker thread count for the current OS."""
    cpu_cnt = os.cpu_count() or 4
    if os.name == "nt":
        return max(1, min(cpu_cnt - 2, 8))
    return max(1, min(cpu_cnt - 1, 10))


def _python_deal_to_u8(seed: int, level: str, first_player: int) -> tuple[int, np.ndarray]:
    """Generate the exact Python 108-card deal as ``(effective_fp, uint8[4, 27])``."""
    _, eff_fp, seat_hands_eng, _ = generate_deterministic_deal(
        seed=int(seed),
        level=level,
        first_player=int(first_player),
        seat_shift=0,
    )
    dealt_u8 = np.empty((4, 27), dtype=np.uint8)
    c2i = CARD_TO_IDX
    for s_i in range(4):
        for k_i, card_s in enumerate(seat_hands_eng[s_i]):
            dealt_u8[s_i, k_i] = c2i[normalize_card(card_s)]
    return int(eff_fp), dealt_u8


@dataclass
class RolloutConfig:
    """Configuration for :class:`RolloutCollector`."""

    backend: Literal["cpp_envpool", "shm_gpu", "cpu_workers"] = "shm_gpu"
    num_workers: int = 16
    envs_per_worker: int = 1
    max_shm_n: int = 2048
    max_batch_wait_ms: float = 1.5
    batch_trigger: int | None = None
    server_device: str = "auto"
    allow_tf32: bool = True

    # C++20 VectorizedEnvPool + GPUBatchRunner tuning (used when backend="cpp_envpool")
    cpp_num_envs: int | None = None
    cpp_num_threads: int | None = None
    cpp_max_actions_per_batch: int = 65536
    cpp_min_batch: int = 64
    cpp_max_wait_us: int = 300
    cpp_amp_dtype: str = "fp32"
    cpp_use_compile: bool = False
    cpp_use_python_deals: bool = False

    # Wild-partner vs self-play schedule
    target_wild_grad_ratio: float = 0.50
    fabledan_vaccine_prob: float = 0.10
    enable_fabledan_vaccine: bool = True
    fabledan_weights_path: str = ""
    fabledan_source_dir: str = ""

    # Policy temperatures during rollout collection
    v4_current_temperature: float = 1.0
    hco_avg_temperature: float = 0.7
    hco_winner_temperature: float = 0.7
    pfsp_opp_temperature: float = 0.85
    fabledan_temperature: float = 0.08

    # PFSP & GAE & OracleCritic backfill
    pfsp_server_slots: int = 4
    gamma: float = 1.0
    gae_lambda: float = 0.95
    normalize_adv_by_regime: bool = False
    min_regime_bucket_size: int = 256
    oracle_backfill_batch_size: int = 1024

    # PSRO Style-Profile Reward Shaping & FCP Diverse Partner Pool
    style_profile: str = "balanced"
    league_partner_prob: float = 0.50

    seed: int = 20261206
    levels: tuple[str, ...] = ALL_LEVELS
    mp_start_method: str = "spawn"

    def __post_init__(self) -> None:
        if self.backend not in ("cpp_envpool", "shm_gpu", "cpu_workers"):
            raise ValueError(
                f"backend must be 'cpp_envpool', 'shm_gpu', or 'cpu_workers', got {self.backend!r}"
            )
        if self.style_profile not in VALID_STYLE_PROFILES:
            raise ValueError(
                f"style_profile must be one of {VALID_STYLE_PROFILES}, got {self.style_profile!r}"
            )
        if not (
            math.isfinite(float(self.league_partner_prob))
            and 0.0 <= float(self.league_partner_prob) <= 1.0
        ):
            raise ValueError(
                f"league_partner_prob must be finite and in [0, 1], got {self.league_partner_prob!r}"
            )
        if int(self.num_workers) < 1:
            raise ValueError(f"num_workers must be >= 1, got {self.num_workers!r}")
        if int(self.envs_per_worker) < 1:
            raise ValueError(f"envs_per_worker must be >= 1, got {self.envs_per_worker!r}")
        if not (0.0 <= float(self.fabledan_vaccine_prob) <= 1.0):
            raise ValueError(
                f"fabledan_vaccine_prob must be in [0, 1], got {self.fabledan_vaccine_prob!r}"
            )
        if int(self.pfsp_server_slots) < 1:
            raise ValueError(f"pfsp_server_slots must be >= 1, got {self.pfsp_server_slots!r}")
        if self.backend == "cpp_envpool" and int(self.pfsp_server_slots) > 4:
            raise ValueError(
                f"pfsp_server_slots must be <= 4 for backend='cpp_envpool', "
                f"got {self.pfsp_server_slots!r}"
            )
        if self.cpp_num_envs is not None and int(self.cpp_num_envs) < 1:
            raise ValueError(f"cpp_num_envs must be >= 1, got {self.cpp_num_envs!r}")
        if self.cpp_num_threads is not None and int(self.cpp_num_threads) < 1:
            raise ValueError(f"cpp_num_threads must be >= 1, got {self.cpp_num_threads!r}")
        if int(self.cpp_max_actions_per_batch) < 1:
            raise ValueError(
                f"cpp_max_actions_per_batch must be >= 1, got {self.cpp_max_actions_per_batch!r}"
            )
        if int(self.cpp_min_batch) < 1:
            raise ValueError(f"cpp_min_batch must be >= 1, got {self.cpp_min_batch!r}")
        if int(self.cpp_max_wait_us) < 0:
            raise ValueError(f"cpp_max_wait_us must be >= 0, got {self.cpp_max_wait_us!r}")


@dataclass(frozen=True)
class EpisodeSpec:
    """Picklable per-episode specification dispatched to rollout workers."""

    episode_id: int
    seed: int
    level: str
    first_player: int
    partner_mode: int  # 0=wild_partner, 1=self_play
    # Per-seat (kind, model_id, temperature) where kind in {"v4", "fabledan"}
    seat_policies: tuple[tuple[str, str, float], ...]
    record_seats: tuple[int, ...]
    pfsp_entry_id: str | None = None
    is_vaccine: bool = False
    regime_id: int = REGIME_WILD_HCO
    opponent_bucket: int = OPP_BUCKET_HCO_WINNER


# ---------------------------------------------------------------------------
# Style-Profile Reward Shaping (PSRO Diverse Training Personalities)
# ---------------------------------------------------------------------------


def apply_style_reward_shaping(
    buffer: CSRRolloutBuffer,
    style_profile: str,
) -> dict[str, float]:
    """Apply bounded style-profile reward shaping in-place on a finalized ``CSRRolloutBuffer``.

    Must be invoked right after ``buffer.finalize()`` and BEFORE ``backfill_oracle_values`` /
    ``buffer.compute_per_seat_gae(...)``.
    For ``"balanced"`` and ``"exploiter"``, this is a strict NO-OP preserving exact 1:2:4
    terminal bean rewards untouched.
    """
    if style_profile not in VALID_STYLE_PROFILES:
        raise ValueError(
            f"style_profile must be one of {VALID_STYLE_PROFILES}, got {style_profile!r}"
        )
    if style_profile in ("balanced", "exploiter"):
        return {"shaping_abs_mean": 0.0}

    if not buffer.is_finalized:
        buffer.finalize()
    num_steps = len(buffer)
    if num_steps == 0:
        return {"shaping_abs_mean": 0.0}

    assert buffer.offsets is not None
    assert buffer.chosen_local_idx is not None
    assert buffer.flat_actions is not None
    assert buffer.state_feats is not None
    assert buffer.decision_mask is not None
    assert buffer.done is not None
    assert buffer.reward is not None

    chosen_flat_idx = buffer.offsets[:-1] + buffer.chosen_local_idx
    is_dec = buffer.decision_mask > 0
    is_done = buffer.done > 0.5
    delta = np.zeros((num_steps,), dtype=np.float32)

    if style_profile == "aggro":
        is_pass = buffer.flat_actions[chosen_flat_idx, ACTION_COL_IS_PASS] > 0.5
        card_count = (
            buffer.flat_actions[chosen_flat_idx, ACTION_COL_CARD_COUNT] * np.float32(8.0)
        )
        is_free_lead = buffer.state_feats[:, STATE_COL_IS_FREE_LEAD] > 0.5
        opp_last = (buffer.state_feats[:, STATE_OFFSET_LAST_PLAYER + 2] > 0.5) | (
            buffer.state_feats[:, STATE_OFFSET_LAST_PLAYER + 4] > 0.5
        )
        # Terminal 1st-out win rush bonus (+0.30)
        delta += np.where(is_done & (buffer.reward > 0.0), np.float32(0.30), np.float32(0.0))
        # Tempo card-shedding bonus on non-PASS decision steps (+0.004 * card_count)
        delta += np.where(
            is_dec & (~is_pass),
            np.float32(0.004) * card_count.astype(np.float32, copy=False),
            np.float32(0.0),
        )
        # Opponent-lead passive PASS slight penalty (-0.004)
        delta += np.where(
            is_dec & (~is_free_lead) & opp_last & is_pass,
            np.float32(-0.004),
            np.float32(0.0),
        )
    elif style_profile == "control":
        is_bomb = buffer.flat_actions[chosen_flat_idx, ACTION_COL_IS_BOMB_FAMILY] > 0.5
        wild_waste = buffer.flat_actions[
            chosen_flat_idx, ACTION_COL_NONBOMB_WILD_WASTE
        ].astype(np.float32, copy=False)
        hand_cards = buffer.state_feats[:, STATE_COL_HAND_SIZE] * np.float32(27.0)
        # Extra anti-double-loss penalty (-0.40 on double loss <= -0.9, turning -1.0 into -1.4)
        delta += np.where(is_done & (buffer.reward <= -0.9), np.float32(-0.40), np.float32(0.0))
        # Early bomb restraint penalty (-0.05 when hand_cards >= 17.5)
        delta += np.where(
            is_dec & is_bomb & (hand_cards >= 17.5),
            np.float32(-0.05),
            np.float32(0.0),
        )
        # Late/endgame bomb clutch bonus (+0.03 when hand_cards <= 10.5)
        delta += np.where(
            is_dec & is_bomb & (hand_cards <= 10.5),
            np.float32(0.03),
            np.float32(0.0),
        )
        # Non-bomb non-finish wildcard waste penalty (-0.04 * wild_waste)
        delta += np.where(
            is_dec & (wild_waste > 0.0),
            np.float32(-0.04) * wild_waste,
            np.float32(0.0),
        )

    if not bool(np.isfinite(delta).all()):
        raise FloatingPointError(
            f"Non-finite reward shaping delta detected for style_profile={style_profile!r}"
        )
    buffer.reward += delta
    if not bool(np.isfinite(buffer.reward).all()):
        raise FloatingPointError(
            f"Non-finite buffer.reward after style_profile={style_profile!r} shaping"
        )
    buffer._gae_computed = False
    if buffer.is_gpu_resident:
        buffer.release_gpu_resident()
    return {"shaping_abs_mean": float(np.mean(np.abs(delta)))}


# ---------------------------------------------------------------------------
# Batched GPU OracleCritic old_value Backfill (Main Process Only)
# ---------------------------------------------------------------------------


def backfill_oracle_values(
    buffer: CSRRolloutBuffer,
    model: DanKSv4Net,
    *,
    device: str | torch.device,
    batch_size: int = 1024,
) -> float:
    """Run ONE batched ``@torch.inference_mode()`` ``OracleCritic`` pass to populate ``buffer.old_value``.

    Rollout workers NEVER run ``OracleCritic``. This runs in the main process right after
    populating ``buffer`` and right before ``buffer.compute_per_seat_gae(...)``.
    Returns elapsed wall time in seconds.
    """
    t0 = time.perf_counter()
    if not buffer.is_finalized:
        buffer.finalize()
    num_steps = len(buffer)
    if num_steps == 0:
        return 0.0

    assert buffer.full_state is not None
    assert buffer.history is not None
    assert buffer.partner_mode is not None
    assert buffer.old_value is not None

    target_dev = torch.device(device)
    chunk_sz = max(1, int(batch_size))
    opp_buf = getattr(buffer, "opponent_bucket", None)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, num_steps, chunk_sz):
                end = min(start + chunk_sz, num_steps)
                fs = torch.from_numpy(
                    np.ascontiguousarray(buffer.full_state[start:end])
                ).to(device=target_dev, dtype=torch.float32)
                hist = torch.from_numpy(
                    np.ascontiguousarray(buffer.history[start:end])
                ).to(device=target_dev, dtype=torch.float32)
                pm = torch.from_numpy(
                    np.ascontiguousarray(buffer.partner_mode[start:end])
                ).to(device=target_dev, dtype=torch.int64)
                if opp_buf is not None:
                    opp_b = torch.from_numpy(
                        np.ascontiguousarray(opp_buf[start:end])
                    ).to(device=target_dev, dtype=torch.int64)
                    v_pred = model.forward_oracle_critic(fs, hist, pm, opp_b)
                else:
                    v_pred = model.forward_oracle_critic(fs, hist, pm)
                v_np = v_pred.detach().to(device="cpu", dtype=torch.float32).numpy()
                if not bool(np.isfinite(v_np).all()):
                    raise FloatingPointError(
                        f"Non-finite OracleCritic value detected during backfill slice [{start}:{end}]"
                    )
                buffer.old_value[start:end] = v_np
    finally:
        model.train(was_training)

    return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Worker-Side Episode Execution Loop (Top-Level Picklable for Windows spawn)
# ---------------------------------------------------------------------------


def _enforce_worker_single_thread() -> None:
    for k in _SINGLE_THREAD_ENV_VARS:
        os.environ[k] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


class _ActiveEpisode:
    """State for one in-flight Guandan episode inside a worker's interleaved ring."""

    __slots__ = ("env", "spec", "rng", "trajs")

    def __init__(self, spec: EpisodeSpec) -> None:
        self.spec = spec
        self.env = V4GuandanEnv()
        self.env.reset(
            seed=spec.seed,
            level=spec.level,
            first_player=spec.first_player,
        )
        self.rng = random.Random(int(spec.seed) ^ 0x5A5A5A5A)
        self.trajs: dict[int, list[tuple[Any, ...]]] = {s: [] for s in spec.record_seats}


def _run_worker_episode_batch(
    specs: list[EpisodeSpec],
    *,
    infer_v4_fn: Any,
    envs_per_worker: int,
    fabledan_box: list[V4FableDanAgent | None],
    fabledan_weights_path: str,
    fabledan_source_dir: str,
) -> tuple[dict[str, np.ndarray] | None, list[dict[str, Any]]]:
    """Execute assigned episodes (interleaved up to ``envs_per_worker`` active tables)."""
    flat_actions_list: list[np.ndarray] = []
    lengths_list: list[int] = []
    state_list: list[np.ndarray] = []
    hist_list: list[np.ndarray] = []
    full_list: list[np.ndarray] = []
    pm_list: list[int] = []
    regime_list: list[int] = []
    opp_bucket_list: list[int] = []
    ep_list: list[int] = []
    seat_list: list[int] = []
    chosen_list: list[int] = []
    logp_list: list[float] = []
    rew_list: list[float] = []
    done_list: list[bool] = []
    bdist_list: list[np.ndarray] = []
    bmask_list: list[np.ndarray] = []
    bbomb_list: list[np.ndarray] = []

    summaries: list[dict[str, Any]] = []
    max_active = max(1, int(envs_per_worker))
    spec_iter = iter(specs)
    active: list[_ActiveEpisode] = []

    def _refill() -> None:
        while len(active) < max_active:
            try:
                nxt = next(spec_iter)
            except StopIteration:
                break
            active.append(_ActiveEpisode(nxt))

    _refill()

    while active:
        still_active: list[_ActiveEpisode] = []
        for ep in active:
            spec = ep.spec
            env = ep.env
            seat = env.current_seat
            pol_kind, pol_model, pol_temp = spec.seat_policies[seat]
            is_recorded = seat in ep.trajs

            if pol_kind == "fabledan":
                if fabledan_box[0] is None:
                    fabledan_box[0] = V4FableDanAgent(
                        weights_path=fabledan_weights_path,
                        source_dir=fabledan_source_dir,
                        backend="auto",
                    )
                eng_idx = fabledan_box[0].select_action(
                    env,
                    temperature=pol_temp,
                    rng=ep.rng,
                )
                done, outcome = env.step(eng_idx)
            else:
                obs = env.get_observation(recording=is_recorded)
                canon_actions = obs.canonical_actions
                n_act = len(canon_actions)

                if n_act == 1:
                    chosen_idx = 0
                    logp = 0.0
                else:
                    assert obs.state_vec is not None
                    assert obs.history_mat is not None
                    assert obs.action_mat is not None
                    res = infer_v4_fn(
                        pol_model,
                        obs.state_vec,
                        obs.history_mat,
                        obs.action_mat,
                        pol_temp,
                    )
                    chosen_idx = int(res.chosen_idx)
                    logp = float(res.logp)

                if is_recorded:
                    assert obs.state_vec is not None
                    assert obs.history_mat is not None
                    assert obs.action_mat is not None
                    full_st = obs.full_state_fn(spec.partner_mode)
                    b_dist, b_mask, b_bombs = obs.belief_targets_fn()
                    ep.trajs[seat].append(
                        (
                            obs.action_mat,
                            n_act,
                            obs.state_vec,
                            obs.history_mat,
                            full_st,
                            chosen_idx,
                            logp,
                            b_dist,
                            b_mask,
                            b_bombs,
                        )
                    )

                done, outcome = env.step(canon_actions[chosen_idx])

            if done:
                assert outcome is not None
                for rec_seat, steps_buf in ep.trajs.items():
                    if not steps_buf:
                        continue
                    final_rew = float(outcome.reward_norm_by_seat[rec_seat])
                    last_i = len(steps_buf) - 1
                    for i, step_t in enumerate(steps_buf):
                        (
                            act_m,
                            n_a,
                            s_v,
                            h_m,
                            f_s,
                            c_idx,
                            lp,
                            bd,
                            bm,
                            bb,
                        ) = step_t
                        flat_actions_list.append(act_m)
                        lengths_list.append(n_a)
                        state_list.append(s_v)
                        hist_list.append(h_m)
                        full_list.append(f_s)
                        pm_list.append(spec.partner_mode)
                        regime_list.append(spec.regime_id)
                        opp_bucket_list.append(spec.opponent_bucket)
                        ep_list.append(spec.episode_id)
                        seat_list.append(rec_seat)
                        chosen_list.append(c_idx)
                        logp_list.append(lp)
                        rew_list.append(final_rew if i == last_i else 0.0)
                        done_list.append(i == last_i)
                        bdist_list.append(bd)
                        bmask_list.append(bm)
                        bbomb_list.append(bb)

                ref_seat = spec.record_seats[0]
                ref_team = ref_seat % 2
                won = 1.0 if outcome.winner_team == ref_team else 0.0
                summaries.append(
                    {
                        "episode_id": spec.episode_id,
                        "partner_mode": spec.partner_mode,
                        "regime_id": int(spec.regime_id),
                        "opponent_bucket": int(spec.opponent_bucket),
                        "is_vaccine": spec.is_vaccine,
                        "pfsp_entry_id": spec.pfsp_entry_id,
                        "steps": outcome.steps,
                        "recorded_trajs": sum(1 for s in ep.trajs.values() if s),
                        "won": won,
                        "bean_mult": int(outcome.bean_mult_by_seat[ref_seat]),
                        "reward_norm": float(outcome.reward_norm_by_seat[ref_seat]),
                    }
                )
            else:
                still_active.append(ep)

        active = still_active
        _refill()

    if not lengths_list:
        return None, summaries

    packed: dict[str, np.ndarray] = {
        "flat_actions": np.ascontiguousarray(np.concatenate(flat_actions_list, axis=0), dtype=np.float32),
        "lengths": np.asarray(lengths_list, dtype=np.int64),
        "state_feats": np.ascontiguousarray(np.stack(state_list, axis=0), dtype=np.float32),
        "history": np.ascontiguousarray(np.stack(hist_list, axis=0), dtype=np.float32),
        "full_state": np.ascontiguousarray(np.stack(full_list, axis=0), dtype=np.float32),
        "partner_mode": np.asarray(pm_list, dtype=np.int64),
        "regime_id": np.asarray(regime_list, dtype=np.int64),
        "opponent_bucket": np.asarray(opp_bucket_list, dtype=np.int64),
        "episode_id": np.asarray(ep_list, dtype=np.int64),
        "seat_id": np.asarray(seat_list, dtype=np.int64),
        "chosen_local_idx": np.asarray(chosen_list, dtype=np.int64),
        "old_logp": np.asarray(logp_list, dtype=np.float32),
        "reward": np.asarray(rew_list, dtype=np.float32),
        "done": np.asarray(done_list, dtype=np.bool_),
        "belief_dist": np.ascontiguousarray(np.stack(bdist_list, axis=0), dtype=np.float32),
        "belief_mask": np.ascontiguousarray(np.stack(bmask_list, axis=0), dtype=np.float32),
        "belief_bombs": np.ascontiguousarray(np.stack(bbomb_list, axis=0), dtype=np.float32),
    }
    return packed, summaries


def _shm_rollout_worker_main(
    ctrl_conn: Connection,
    shm_cfg: SHMWorkerConfig,
    envs_per_worker: int,
    fabledan_weights_path: str,
    fabledan_source_dir: str,
) -> None:
    """Persistent CPU env worker querying the central GPU ``SHMInferenceServer``."""
    _enforce_worker_single_thread()
    fabledan_box: list[V4FableDanAgent | None] = [None]

    try:
        with SHMInferenceClient.from_config(shm_cfg) as client:
            # Tiny warmup request so CUDA kernels / cuDNN GRU compile before timing.
            dummy_s = np.zeros((STATE_DIM,), dtype=np.float32)
            dummy_h = np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
            dummy_a = np.zeros((2, ACTION_DIM), dtype=np.float32)
            client.infer("v4_current", dummy_s, dummy_h, dummy_a, temperature=1.0)
            ctrl_conn.send(("READY", {"worker_id": shm_cfg.worker_id}))

            def _infer(model_id: str, s: np.ndarray, h: np.ndarray, a: np.ndarray, temp: float) -> Any:
                return client.infer(model_id, s, h, a, temperature=temp, need_v_pub=False)

            while True:
                try:
                    msg = ctrl_conn.recv()
                except (EOFError, OSError):
                    break
                cmd = msg[0]
                if cmd == "STOP":
                    ctrl_conn.send(("STOPPED", {}))
                    break
                if cmd == "RUN_BATCH":
                    specs: list[EpisodeSpec] = msg[1]
                    try:
                        packed, summaries = _run_worker_episode_batch(
                            specs,
                            infer_v4_fn=_infer,
                            envs_per_worker=envs_per_worker,
                            fabledan_box=fabledan_box,
                            fabledan_weights_path=fabledan_weights_path,
                            fabledan_source_dir=fabledan_source_dir,
                        )
                        ctrl_conn.send(("OK", packed, summaries))
                    except Exception:
                        ctrl_conn.send(("ERR", traceback.format_exc()))
                else:
                    ctrl_conn.send(("ERR", f"Unknown shm worker command: {cmd!r}"))
    except BaseException:
        try:
            ctrl_conn.send(("ERR", traceback.format_exc()))
        except OSError:
            pass
    finally:
        try:
            ctrl_conn.close()
        except OSError:
            pass


def _cpu_rollout_worker_main(
    worker_id: int,
    ctrl_conn: Connection,
    model_cfg_dict: dict[str, Any],
    initial_model_shms: dict[str, tuple[str, list[tuple[str, tuple[int, ...], str, int, int]]]],
    envs_per_worker: int,
    fabledan_weights_path: str,
    fabledan_source_dir: str,
    seed: int,
) -> None:
    """Persistent single-core CPU rollout worker with local deploy-only ``DanKSv4Net`` models."""
    _enforce_worker_single_thread()
    torch.manual_seed(int(seed) + int(worker_id) * 1009)
    fabledan_box: list[V4FableDanAgent | None] = [None]

    try:
        cfg = ModelConfig.from_dict(model_cfg_dict)
        models: dict[str, DanKSv4Net] = {}
        for name, (shm_name, specs) in initial_model_shms.items():
            sd = _unpack_sd_from_shm(shm_name, specs)
            net = DanKSv4Net(cfg, deploy_only=True).to("cpu").eval()
            net.load_state_dict(sd, strict=True)
            models[name] = net

        # Warmup single-core BLAS kernels & freeze static torch objects out of Gen-2 GC.
        warm_s = np.zeros((STATE_DIM,), dtype=np.float32)
        warm_h = np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
        warm_a = np.zeros((4, ACTION_DIM), dtype=np.float32)
        with torch.inference_mode():
            models["v4_current"].act_single_step(warm_s, warm_h, warm_a, temperature=1.0)
        gc.collect()
        gc.freeze()

        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + int(worker_id) * 7919 + 17)

        ctrl_conn.send(("READY", {"worker_id": worker_id}))

        def _infer(model_id: str, s: np.ndarray, h: np.ndarray, a: np.ndarray, temp: float) -> Any:
            with torch.inference_mode():
                return models[model_id].act_single_step(
                    s,
                    h,
                    a,
                    temperature=temp,
                    compute_v_pub_if_singleton=False,
                    generator=gen,
                )

        while True:
            try:
                msg = ctrl_conn.recv()
            except (EOFError, OSError):
                break
            cmd = msg[0]
            if cmd == "STOP":
                ctrl_conn.send(("STOPPED", {}))
                break
            if cmd == "UPDATE_WEIGHTS":
                _, model_name, shm_name, specs = msg
                try:
                    sd = _unpack_sd_from_shm(shm_name, specs)
                    models[str(model_name)].load_state_dict(sd, strict=True)
                    models[str(model_name)].eval()
                    ctrl_conn.send(("OK_WEIGHTS", str(model_name)))
                except Exception:
                    ctrl_conn.send(("ERR", traceback.format_exc()))
            elif cmd == "RUN_BATCH":
                ep_specs: list[EpisodeSpec] = msg[1]
                try:
                    packed, summaries = _run_worker_episode_batch(
                        ep_specs,
                        infer_v4_fn=_infer,
                        envs_per_worker=envs_per_worker,
                        fabledan_box=fabledan_box,
                        fabledan_weights_path=fabledan_weights_path,
                        fabledan_source_dir=fabledan_source_dir,
                    )
                    ctrl_conn.send(("OK", packed, summaries))
                except Exception:
                    ctrl_conn.send(("ERR", traceback.format_exc()))
            else:
                ctrl_conn.send(("ERR", f"Unknown cpu worker command: {cmd!r}"))
    except BaseException:
        try:
            ctrl_conn.send(("ERR", traceback.format_exc()))
        except OSError:
            pass
    finally:
        try:
            ctrl_conn.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Unified Persistent RolloutCollector
# ---------------------------------------------------------------------------


class RolloutCollector:
    """Persistent RL rollout collector supporting ``cpp_envpool``, ``shm_gpu``, and ``cpu_workers``."""

    def __init__(
        self,
        *,
        current_model: DanKSv4Net | Mapping[str, Tensor],
        model_config: ModelConfig,
        hco_avg_model: DanKSv4Net | Mapping[str, Tensor] | None = None,
        hco_winner_model: DanKSv4Net | Mapping[str, Tensor] | None = None,
        league_partner_models: Sequence[
            tuple[str, DanKSv4Net | Mapping[str, Tensor], float]
        ]
        | None = None,
        config: RolloutConfig | None = None,
    ) -> None:
        self.config = config if config is not None else RolloutConfig()
        self.model_config = model_config

        cur_sd = extract_deploy_state_dict(current_model, model_config=self.model_config)
        avg_sd = (
            extract_deploy_state_dict(hco_avg_model, model_config=self.model_config)
            if hco_avg_model is not None
            else cur_sd
        )
        win_sd = (
            extract_deploy_state_dict(hco_winner_model, model_config=self.model_config)
            if hco_winner_model is not None
            else cur_sd
        )

        self._hco_avg_sd: dict[str, Tensor] = avg_sd
        self._league_partners: list[tuple[str, dict[str, Tensor], float]] = []
        if league_partner_models is not None:
            for item in league_partner_models:
                p_name, p_model_or_sd, p_temp = item
                name_s = str(p_name).strip()
                if not name_s:
                    raise ValueError("league_partner_models partner name must be non-empty")
                temp_f = float(p_temp)
                if not (math.isfinite(temp_f) and temp_f >= 0.0):
                    raise ValueError(
                        f"league partner {name_s!r} temperature must be finite >= 0, got {p_temp!r}"
                    )
                p_sd = extract_deploy_state_dict(p_model_or_sd, model_config=self.model_config)
                self._league_partners.append((name_s, p_sd, temp_f))
        self._active_wild_partner_key: str = "__hco_avg__"
        self._active_wild_partner_name: str = "hco_avg"
        self._partner_rng = np.random.default_rng(self.config.seed + 709)

        self._initial_slots: dict[str, dict[str, Tensor]] = {
            "v4_current": cur_sd,
            "v4_hco_avg": avg_sd,
            "v4_hco_winner": win_sd,
        }
        self._pfsp_slot_names: list[str] = [
            f"v4_pfsp_{i}" for i in range(self.config.pfsp_server_slots)
        ]
        for slot_name in self._pfsp_slot_names:
            self._initial_slots[slot_name] = cur_sd
        self._pfsp_slot_loaded_entry: dict[str, str | None] = {
            slot_name: None for slot_name in self._pfsp_slot_names
        }

        self.mode_scheduler = EpisodeModeScheduler(
            target_wild_grad_ratio=self.config.target_wild_grad_ratio,
            seed=self.config.seed,
        )
        self._rng = np.random.default_rng(self.config.seed + 101)
        self._next_deal_seed: int = int(self.config.seed) * 1009 + 17

        # Auto-check FableDan availability so missing external weights never crash training.
        if self.config.enable_fabledan_vaccine and self.config.fabledan_vaccine_prob > 0.0:
            self.fabledan_available = fabledan_assets_available(
                weights_path=self.config.fabledan_weights_path,
                source_dir=self.config.fabledan_source_dir,
            )
        else:
            self.fabledan_available = False

        self._ctx = mp.get_context(self.config.mp_start_method)
        self._server: SHMInferenceServer | None = None
        self._procs: list[Any] = []
        self._conns: list[Connection] = []
        self._cpu_weight_shm: SharedMemory | None = None
        self._cpp_runner: Any | None = None
        self._cpp_pool: Any | None = None
        self._fallback_warned: bool = False
        self._effective_backend: str = self._resolve_effective_backend()
        self._started: bool = False
        self._closed: bool = False

    @property
    def effective_backend(self) -> str:
        """Return the resolved runtime rollout backend (after any automatic fallback)."""
        return self._effective_backend

    def _resolve_effective_backend(self) -> str:
        if self.config.backend != "cpp_envpool":
            return self.config.backend
        if native_bridge.is_native_available():
            return "cpp_envpool"
        dev_s = str(self.config.server_device).strip().lower()
        fallback = (
            "shm_gpu" if (torch.cuda.is_available() and dev_s != "cpu") else "cpu_workers"
        )
        if not self._fallback_warned:
            self._fallback_warned = True
            warnings.warn(
                "RolloutConfig.backend='cpp_envpool' requested, but native C++ extension is "
                f"unavailable (DANKS_V4_DISABLE_CPP or missing binary); falling back to "
                f"backend={fallback!r}.",
                RuntimeWarning,
                stacklevel=3,
            )
        return fallback

    def _ensure_cpp_pool(self, num_games: int) -> Any:
        cfg = self.config
        eff_threads = (
            int(cfg.cpp_num_threads)
            if cfg.cpp_num_threads is not None
            else _default_cpp_num_threads()
        )
        desired_envs = (
            int(cfg.cpp_num_envs)
            if cfg.cpp_num_envs is not None
            else max(1, min(256, int(num_games)))
        )
        if self._cpp_pool is not None:
            if cfg.cpp_num_envs is not None or int(self._cpp_pool.num_envs) >= desired_envs:
                return self._cpp_pool
            old_pool = self._cpp_pool
            self._cpp_pool = None
            old_pool.close()
        cpp = native_bridge.require_native_module()
        self._cpp_pool = cpp.VectorizedEnvPool(
            num_envs=desired_envs,
            num_threads=eff_threads,
            max_actions_per_batch=int(cfg.cpp_max_actions_per_batch),
        )
        return self._cpp_pool

    def start(self) -> RolloutCollector:
        """Start persistent rollout backend (``cpp_envpool``, ``shm_gpu``, or ``cpu_workers``)."""
        if self._started:
            return self
        if self._closed:
            raise RuntimeError("Cannot restart a closed RolloutCollector")

        cfg = self.config
        if cfg.backend == "cpp_envpool" and self._effective_backend == "cpp_envpool":
            self._effective_backend = self._resolve_effective_backend()

        try:
            if self._effective_backend == "cpp_envpool":
                from DanKS_v4.rl.gpu_batch_runner import GPUBatchRunner

                max_batch = max(64, int(cfg.cpp_num_envs or 256))
                self._cpp_runner = GPUBatchRunner(
                    model_config=self.model_config,
                    initial_v4_slots=self._initial_slots,
                    device=cfg.server_device,
                    max_batch=max_batch,
                    max_actions_per_batch=int(cfg.cpp_max_actions_per_batch),
                    enable_fabledan=self.fabledan_available,
                    fabledan_weights_path=cfg.fabledan_weights_path,
                    fabledan_source_dir=cfg.fabledan_source_dir,
                    amp_dtype=cfg.cpp_amp_dtype,
                    allow_tf32=cfg.allow_tf32,
                    use_compile=cfg.cpp_use_compile,
                    seed=cfg.seed,
                )
                if cfg.cpp_num_envs is not None:
                    self._ensure_cpp_pool(int(cfg.cpp_num_envs))
            elif self._effective_backend == "shm_gpu":
                models_map = {
                    name: (self.model_config, sd)
                    for name, sd in self._initial_slots.items()
                }
                self._server = SHMInferenceServer(
                    models_map,
                    num_workers=cfg.num_workers,
                    max_shm_n=cfg.max_shm_n,
                    device=cfg.server_device,
                    max_batch_wait_ms=cfg.max_batch_wait_ms,
                    batch_trigger=cfg.batch_trigger,
                    allow_tf32=cfg.allow_tf32,
                    seed=cfg.seed,
                    mp_start_method=cfg.mp_start_method,
                ).start()

                for w in range(cfg.num_workers):
                    p_conn, c_conn = self._ctx.Pipe(duplex=True)
                    w_cfg = self._server.get_worker_config(w)
                    proc = self._ctx.Process(
                        target=_shm_rollout_worker_main,
                        args=(
                            c_conn,
                            w_cfg,
                            cfg.envs_per_worker,
                            cfg.fabledan_weights_path,
                            cfg.fabledan_source_dir,
                        ),
                        name=f"DanKSv4-SHMRolloutWorker-{w}",
                        daemon=False,
                    )
                    proc.start()
                    c_conn.close()
                    self._procs.append(proc)
                    self._conns.append(p_conn)

                # REQUIRED by SHMInferenceServer contract so OS EOF triggers immediately if a worker dies.
                self._server.close_local_worker_conns()

                for w, conn in enumerate(self._conns):
                    if not conn.poll(90.0):
                        raise TimeoutError(f"Timed out waiting for SHM rollout worker {w} startup")
                    tag, payload = conn.recv()
                    if tag != "READY":
                        raise RuntimeError(f"SHM rollout worker {w} failed startup: {payload}")
                self._server.reset_stats()
            else:
                # Pack each initial model slot into a temporary SHM segment for zero-pickle spawn init.
                init_shms: list[SharedMemory] = []
                init_specs: dict[str, tuple[str, list[tuple[str, tuple[int, ...], str, int, int]]]] = {}
                try:
                    for name, sd in self._initial_slots.items():
                        shm, specs = _pack_sd_to_shm(sd, None)
                        init_shms.append(shm)
                        init_specs[name] = (shm.name, specs)

                    cfg_dict = self.model_config.to_dict()
                    for w in range(cfg.num_workers):
                        p_conn, c_conn = self._ctx.Pipe(duplex=True)
                        proc = self._ctx.Process(
                            target=_cpu_rollout_worker_main,
                            args=(
                                w,
                                c_conn,
                                cfg_dict,
                                init_specs,
                                cfg.envs_per_worker,
                                cfg.fabledan_weights_path,
                                cfg.fabledan_source_dir,
                                cfg.seed,
                            ),
                            name=f"DanKSv4-CPURolloutWorker-{w}",
                            daemon=False,
                        )
                        proc.start()
                        c_conn.close()
                        self._procs.append(proc)
                        self._conns.append(p_conn)

                    for w, conn in enumerate(self._conns):
                        if not conn.poll(90.0):
                            raise TimeoutError(f"Timed out waiting for CPU rollout worker {w} startup")
                        tag, payload = conn.recv()
                        if tag != "READY":
                            raise RuntimeError(f"CPU rollout worker {w} failed startup: {payload}")
                finally:
                    for shm in init_shms:
                        try:
                            shm.close()
                        finally:
                            try:
                                shm.unlink()
                            except FileNotFoundError:
                                pass

            self._started = True
            return self
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> RolloutCollector:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _update_slot_weights(
        self,
        slot_name: str,
        model_or_sd: DanKSv4Net | Mapping[str, Tensor],
    ) -> None:
        if not self._started or self._closed:
            raise RuntimeError("RolloutCollector must be started before updating weights")
        if self._effective_backend == "cpp_envpool":
            assert self._cpp_runner is not None
            # Pass directly without forcing CPU clone so GPU->GPU _foreach_copy_ stays < 0.2 ms.
            self._cpp_runner.update_slot_weights(slot_name, model_or_sd)
            return
        deploy_sd = extract_deploy_state_dict(model_or_sd, model_config=self.model_config)
        if self._effective_backend == "shm_gpu":
            assert self._server is not None
            self._server.update_model_weights(slot_name, deploy_sd)
        else:
            self._cpu_weight_shm, specs = _pack_sd_to_shm(deploy_sd, self._cpu_weight_shm)
            for conn in self._conns:
                conn.send(("UPDATE_WEIGHTS", slot_name, self._cpu_weight_shm.name, specs))
            for w, conn in enumerate(self._conns):
                tag, payload = conn.recv()
                if tag != "OK_WEIGHTS":
                    raise RuntimeError(
                        f"CPU rollout worker {w} failed weight update for {slot_name}: {payload}"
                    )

    def update_policy_weights(self, model_or_sd: DanKSv4Net | Mapping[str, Tensor]) -> None:
        """Hot-reload ``v4_current`` deploy weights across inference server or CPU workers."""
        self._update_slot_weights("v4_current", model_or_sd)

    def _sync_pfsp_slots(
        self,
        pfsp_pool: PFSPPool | None,
    ) -> tuple[list[tuple[str, str]], bool]:
        """Load up to ``pfsp_server_slots`` PFSP opponents.

        Returns ``(active_mapping, already_weighted_subset)`` where:
          - ``already_weighted_subset=False`` when ``len(pool) <= num_slots`` (all entries fit
            in server slots, so ``_build_episode_specs`` weights episodes by PFSP weights),
          - ``already_weighted_subset=True`` when ``len(pool) > num_slots`` (slots were already
            sampled proportional to PFSP weights without replacement, so episodes sample
            uniformly across the active hot slots without ``~p^2`` double-weighting).
        """
        if pfsp_pool is None or len(pfsp_pool) == 0:
            return [], False
        already_weighted_subset = len(pfsp_pool) > len(self._pfsp_slot_names)
        chosen_entries = pfsp_pool.sample_distinct_entries(
            len(self._pfsp_slot_names), self._rng
        )
        active_mapping: list[tuple[str, str]] = []
        for slot_name, entry in zip(self._pfsp_slot_names, chosen_entries):
            if self._pfsp_slot_loaded_entry.get(slot_name) != entry.entry_id:
                sd = pfsp_pool.get_deploy_state_dict(entry.entry_id)
                self._update_slot_weights(slot_name, sd)
                self._pfsp_slot_loaded_entry[slot_name] = entry.entry_id
            active_mapping.append((slot_name, entry.entry_id))
        return active_mapping, already_weighted_subset

    def _build_episode_specs(
        self,
        num_games: int,
        *,
        episode_id_start: int,
        active_pfsp: list[tuple[str, str]],
        pfsp_pool: PFSPPool | None,
        already_weighted_subset: bool = False,
        modes: list[int] | None = None,
        wild_partner_temperature: float | None = None,
    ) -> list[EpisodeSpec]:
        cfg = self.config
        if modes is None:
            modes = self.mode_scheduler.sample_modes(int(num_games))
        eff_partner_temp = (
            float(cfg.hco_avg_temperature)
            if wild_partner_temperature is None
            else float(wild_partner_temperature)
        )

        # Avoid double-weighting: when len(pool) > pfsp_server_slots, _sync_pfsp_slots
        # already drew active_pfsp weighted by (1 - wr)^p + eps, so assign uniformly across
        # the active hot slots; when all entries fit in slots, apply PFSP weights per episode.
        entry_by_id: dict[str, PFSPEntry] = (
            {e.entry_id: e for e in pfsp_pool.entries}
            if pfsp_pool is not None
            else {}
        )
        pfsp_probs: np.ndarray | None = None
        if active_pfsp and pfsp_pool is not None:
            if already_weighted_subset:
                pfsp_probs = np.full(
                    (len(active_pfsp),), 1.0 / float(len(active_pfsp)), dtype=np.float64
                )
            else:
                raw_w = np.array(
                    [
                        ((1.0 - min(1.0, max(0.0, entry_by_id[eid].ema_wr))) ** pfsp_pool.pfsp_p)
                        + pfsp_pool.pfsp_eps
                        for _, eid in active_pfsp
                    ],
                    dtype=np.float64,
                )
                pfsp_probs = raw_w / raw_w.sum()

        specs: list[EpisodeSpec] = []
        levels = cfg.levels
        n_lvls = len(levels)

        for i, mode in enumerate(modes):
            ep_id = int(episode_id_start) + i
            deal_seed = self._next_deal_seed
            self._next_deal_seed += 1
            lvl = levels[int(self._rng.integers(0, n_lvls))]
            fp = int(self._rng.integers(0, 4))

            if mode == PARTNER_MODE_WILD:
                v4_seat = int(self._rng.integers(0, 4))
                partner_seat = (v4_seat + 2) % 4
                use_vaccine = bool(
                    self.fabledan_available
                    and cfg.fabledan_vaccine_prob > 0.0
                    and float(self._rng.random()) < cfg.fabledan_vaccine_prob
                )
                policies: list[tuple[str, str, float]] = [("", "", 0.0)] * 4
                policies[v4_seat] = ("v4", "v4_current", float(cfg.v4_current_temperature))
                policies[partner_seat] = ("v4", "v4_hco_avg", eff_partner_temp)
                for opp_s in ((v4_seat + 1) % 4, (v4_seat + 3) % 4):
                    if use_vaccine:
                        policies[opp_s] = ("fabledan", "fabledan", float(cfg.fabledan_temperature))
                    else:
                        policies[opp_s] = ("v4", "v4_hco_winner", float(cfg.hco_winner_temperature))
                specs.append(
                    EpisodeSpec(
                        episode_id=ep_id,
                        seed=deal_seed,
                        level=lvl,
                        first_player=fp,
                        partner_mode=PARTNER_MODE_WILD,
                        seat_policies=tuple(policies),
                        record_seats=(v4_seat,),
                        pfsp_entry_id=None,
                        is_vaccine=use_vaccine,
                        regime_id=(REGIME_WILD_FABLEDAN if use_vaccine else REGIME_WILD_HCO),
                        opponent_bucket=(
                            OPP_BUCKET_FABLEDAN if use_vaccine else OPP_BUCKET_HCO_WINNER
                        ),
                    )
                )
            else:
                v4_team = int(self._rng.integers(0, 2))
                v4_seats = (0, 2) if v4_team == 0 else (1, 3)
                opp_seats = (1, 3) if v4_team == 0 else (0, 2)
                use_sp_vaccine = bool(
                    self.fabledan_available
                    and cfg.fabledan_vaccine_prob > 0.0
                    and float(self._rng.random()) < (0.5 * cfg.fabledan_vaccine_prob)
                )

                policies = [("", "", 0.0)] * 4
                for s in v4_seats:
                    policies[s] = ("v4", "v4_current", float(cfg.v4_current_temperature))

                if use_sp_vaccine:
                    opp_eid = None
                    sp_regime = REGIME_SP_FABLEDAN
                    sp_opp_bucket = OPP_BUCKET_FABLEDAN
                    for s in opp_seats:
                        policies[s] = ("fabledan", "fabledan", float(cfg.fabledan_temperature))
                else:
                    sp_regime = REGIME_SP_PFSP
                    if active_pfsp and pfsp_probs is not None:
                        pick = int(self._rng.choice(len(active_pfsp), p=pfsp_probs))
                        opp_slot, opp_eid = active_pfsp[pick]
                        opp_temp = float(cfg.pfsp_opp_temperature)
                        picked_entry = entry_by_id.get(opp_eid)
                        sp_opp_bucket = (
                            OPP_BUCKET_PFSP_ANCHOR
                            if (picked_entry is not None and picked_entry.pinned)
                            else OPP_BUCKET_PFSP_HIST
                        )
                    else:
                        opp_slot = "v4_current"
                        opp_eid = None
                        opp_temp = float(cfg.v4_current_temperature)
                        sp_opp_bucket = OPP_BUCKET_PFSP_HIST
                    for s in opp_seats:
                        policies[s] = ("v4", opp_slot, opp_temp)

                specs.append(
                    EpisodeSpec(
                        episode_id=ep_id,
                        seed=deal_seed,
                        level=lvl,
                        first_player=fp,
                        partner_mode=PARTNER_MODE_SELFPLAY,
                        seat_policies=tuple(policies),
                        record_seats=v4_seats,
                        pfsp_entry_id=opp_eid,
                        is_vaccine=use_sp_vaccine,
                        regime_id=sp_regime,
                        opponent_bucket=sp_opp_bucket,
                    )
                )
        return specs

    def collect(
        self,
        num_games: int,
        *,
        oracle_model: DanKSv4Net,
        oracle_device: str | torch.device = "cpu",
        pfsp_pool: PFSPPool | None = None,
        episode_id_start: int = 0,
    ) -> tuple[CSRRolloutBuffer, dict[str, Any]]:
        """Collect ``num_games`` episodes, backfill GPU ``OracleCritic`` ``old_value``, and compute per-seat GAE."""
        if not self._started or self._closed:
            raise RuntimeError("RolloutCollector must be started before calling collect()")
        if int(num_games) < 1:
            raise ValueError(f"num_games must be >= 1, got {num_games!r}")

        t0 = time.perf_counter()
        active_pfsp, already_weighted_subset = self._sync_pfsp_slots(pfsp_pool)
        modes = self.mode_scheduler.sample_modes(int(num_games))
        has_wild_games = any(m == PARTNER_MODE_WILD for m in modes)

        active_wild_partner_name = "hco_avg" if has_wild_games else "none"
        active_partner_temp = float(self.config.hco_avg_temperature)
        if self._league_partners and has_wild_games:
            if float(self._partner_rng.random()) < float(self.config.league_partner_prob):
                p_idx = int(self._partner_rng.integers(0, len(self._league_partners)))
                chosen_name, chosen_sd, chosen_temp = self._league_partners[p_idx]
                chosen_key = f"league:{p_idx}:{chosen_name}"
            else:
                chosen_name = "hco_avg"
                chosen_sd = self._hco_avg_sd
                chosen_temp = float(self.config.hco_avg_temperature)
                chosen_key = "__hco_avg__"
            if chosen_key != self._active_wild_partner_key:
                self._update_slot_weights("v4_hco_avg", chosen_sd)
                self._active_wild_partner_key = chosen_key
                self._active_wild_partner_name = chosen_name
            active_wild_partner_name = chosen_name
            active_partner_temp = float(chosen_temp)

        specs = self._build_episode_specs(
            int(num_games),
            episode_id_start=int(episode_id_start),
            active_pfsp=active_pfsp,
            pfsp_pool=pfsp_pool,
            already_weighted_subset=already_weighted_subset,
            modes=modes,
            wild_partner_temperature=active_partner_temp,
        )

        buffer = CSRRolloutBuffer(
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            full_state_dim=FULL_STATE_DIM,
            history_len=HISTORY_LEN,
            history_dim=HISTORY_DIM,
            belief_seats=BELIEF_SEATS,
            belief_cats=BELIEF_CATS,
            belief_bombs_dim=BELIEF_BOMB_DIM,
        )

        all_summaries: list[dict[str, Any]] = []
        cpp_runner_stats: dict[str, Any] | None = None

        if self._effective_backend == "cpp_envpool":
            from DanKS_v4.rl.gpu_batch_runner import SLOT_NAME_TO_ID

            cfg = self.config
            pfsp_id_to_idx: dict[str, int] = {}
            idx_to_pfsp_id: list[str] = []
            valid_partner_modes = (PARTNER_MODE_WILD, PARTNER_MODE_SELFPLAY)
            valid_regimes = (
                REGIME_WILD_HCO,
                REGIME_WILD_FABLEDAN,
                REGIME_SP_PFSP,
                REGIME_SP_FABLEDAN,
            )
            valid_opp_buckets = (
                OPP_BUCKET_HCO_WINNER,
                OPP_BUCKET_FABLEDAN,
                OPP_BUCKET_PFSP_ANCHOR,
                OPP_BUCKET_PFSP_HIST,
            )

            cpp_specs: list[dict[str, Any]] = []
            for spec in specs:
                if spec.partner_mode not in valid_partner_modes:
                    raise ValueError(f"Invalid partner_mode={spec.partner_mode!r}")
                if spec.regime_id not in valid_regimes:
                    raise ValueError(f"Invalid regime_id={spec.regime_id!r}")
                if spec.opponent_bucket not in valid_opp_buckets:
                    raise ValueError(f"Invalid opponent_bucket={spec.opponent_bucket!r}")

                rec_mask = 0
                for s_rec in spec.record_seats:
                    rec_mask |= 1 << int(s_rec)

                if spec.pfsp_entry_id is None:
                    pfsp_idx = -1
                else:
                    eid = str(spec.pfsp_entry_id)
                    pfsp_idx_opt = pfsp_id_to_idx.get(eid)
                    if pfsp_idx_opt is None:
                        pfsp_idx = len(idx_to_pfsp_id)
                        pfsp_id_to_idx[eid] = pfsp_idx
                        idx_to_pfsp_id.append(eid)
                    else:
                        pfsp_idx = pfsp_idx_opt

                seat_slot_id = [
                    SLOT_NAME_TO_ID["fabledan" if kind == "fabledan" else model_id]
                    for kind, model_id, _ in spec.seat_policies
                ]
                seat_temp = [float(temp) for _, _, temp in spec.seat_policies]
                lvl_idx = NATURAL_RANKS.index(spec.level)
                fp_opt = int(spec.first_player)
                cpp_spec: dict[str, Any] = {
                    "episode_id": int(spec.episode_id),
                    "seed": int(spec.seed) & 0xFFFFFFFFFFFFFFFF,
                    "level_opt": lvl_idx,
                    "fp_opt": fp_opt,
                    "seat_shift": 0,
                    "partner_mode": (
                        PARTNER_MODE_WILD
                        if spec.partner_mode == PARTNER_MODE_WILD
                        else PARTNER_MODE_SELFPLAY
                    ),
                    "regime_id": int(spec.regime_id),
                    "opponent_bucket": int(spec.opponent_bucket),
                    "is_vaccine": 1 if spec.is_vaccine else 0,
                    "record_seat_mask": rec_mask,
                    "pfsp_entry_idx": pfsp_idx,
                    "seat_slot_id": seat_slot_id,
                    "seat_temp": seat_temp,
                }
                if cfg.cpp_use_python_deals:
                    eff_fp, dealt_u8 = _python_deal_to_u8(spec.seed, spec.level, spec.first_player)
                    cpp_spec["fp_opt"] = eff_fp
                    cpp_spec["dealt_hands"] = dealt_u8
                cpp_specs.append(cpp_spec)

            pool = self._ensure_cpp_pool(int(num_games))
            assert self._cpp_runner is not None
            pool.start_episodes(cpp_specs)
            cpp_runner_stats = self._cpp_runner.run_pool(
                pool,
                min_batch=min(int(cfg.cpp_min_batch), int(pool.num_envs)),
                max_wait_us=int(cfg.cpp_max_wait_us),
            )
            packed, cpp_summaries = pool.drain_completed_rollout()
            n_w = int(pool.num_threads)

            for cs in cpp_summaries:
                rec_mask = int(cs["record_seat_mask"])
                ref_seat = 0
                for seat_cand in range(4):
                    if (rec_mask & (1 << seat_cand)) != 0:
                        ref_seat = seat_cand
                        break
                ref_team = ref_seat % 2
                won = 1.0 if int(cs["winner_team"]) == ref_team else 0.0
                pfsp_idx = int(cs["pfsp_entry_idx"])
                pfsp_eid = (
                    idx_to_pfsp_id[pfsp_idx]
                    if 0 <= pfsp_idx < len(idx_to_pfsp_id)
                    else None
                )
                all_summaries.append(
                    {
                        "episode_id": int(cs["episode_id"]),
                        "partner_mode": int(cs["partner_mode"]),
                        "regime_id": int(cs["regime_id"]),
                        "opponent_bucket": int(cs["opponent_bucket"]),
                        "is_vaccine": bool(cs["is_vaccine"]),
                        "pfsp_entry_id": pfsp_eid,
                        "steps": int(cs["steps"]),
                        "recorded_trajs": int(cs["recorded_trajs"]),
                        "won": won,
                        "bean_mult": int(cs["bean_mult"][ref_seat]),
                        "reward_norm": float(cs["reward_norm"][ref_seat]),
                    }
                )

            if packed is not None:
                b_steps = int(packed["lengths"].shape[0])
                buffer.add_batch(
                    flat_actions=packed["flat_actions"],
                    lengths=packed["lengths"],
                    state_feats=packed["state_feats"],
                    history=packed["history"],
                    full_state=packed["full_state"],
                    partner_mode=packed["partner_mode"],
                    episode_id=packed["episode_id"],
                    seat_id=packed["seat_id"],
                    chosen_local_idx=packed["chosen_local_idx"],
                    old_logp=packed["old_logp"],
                    old_value=np.zeros((b_steps,), dtype=np.float32),
                    reward=packed["reward"],
                    done=packed["done"],
                    belief_dist=packed["belief_dist"],
                    belief_mask=packed["belief_mask"],
                    belief_bombs=packed["belief_bombs"],
                    opponent_bucket=packed["opponent_bucket"],
                )
        else:
            # Partition episodes evenly across persistent workers.
            n_w = len(self._conns)
            shards: list[list[EpisodeSpec]] = [[] for _ in range(n_w)]
            for i, spec in enumerate(specs):
                shards[i % n_w].append(spec)

            active_workers: list[int] = []
            for w, shard in enumerate(shards):
                if shard:
                    self._conns[w].send(("RUN_BATCH", shard))
                    active_workers.append(w)

            for w in active_workers:
                reply = self._conns[w].recv()
                if reply[0] != "OK":
                    raise RuntimeError(f"Rollout worker {w} failed:\n{reply[1]}")
                _, packed, summaries = reply
                all_summaries.extend(summaries)
                if packed is not None:
                    b_steps = int(packed["lengths"].shape[0])
                    buffer.add_batch(
                        flat_actions=packed["flat_actions"],
                        lengths=packed["lengths"],
                        state_feats=packed["state_feats"],
                        history=packed["history"],
                        full_state=packed["full_state"],
                        partner_mode=packed["partner_mode"],
                        episode_id=packed["episode_id"],
                        seat_id=packed["seat_id"],
                        chosen_local_idx=packed["chosen_local_idx"],
                        old_logp=packed["old_logp"],
                        old_value=np.zeros((b_steps,), dtype=np.float32),
                        reward=packed["reward"],
                        done=packed["done"],
                        belief_dist=packed["belief_dist"],
                        belief_mask=packed["belief_mask"],
                        belief_bombs=packed["belief_bombs"],
                        opponent_bucket=packed["opponent_bucket"],
                    )

        buffer.finalize()

        # Apply optional PSRO style-profile reward shaping BEFORE OracleCritic backfill & GAE.
        shaping_info = apply_style_reward_shaping(buffer, self.config.style_profile)

        # Update PFSP EMA win rates from collected self-play games.
        if pfsp_pool is not None:
            for s in all_summaries:
                if s["partner_mode"] == PARTNER_MODE_SELFPLAY and s["pfsp_entry_id"] is not None:
                    pfsp_pool.update_win_rate(str(s["pfsp_entry_id"]), float(s["won"]))

        # Batched GPU OracleCritic old_value backfill -> exact per-seat gamma=1.0 GAE.
        oracle_backfill_s = backfill_oracle_values(
            buffer,
            oracle_model,
            device=oracle_device,
            batch_size=self.config.oracle_backfill_batch_size,
        )
        gae_info = buffer.compute_per_seat_gae(
            gamma=float(self.config.gamma),
            gae_lambda=float(self.config.gae_lambda),
            normalize_by_regime=bool(self.config.normalize_adv_by_regime),
            min_regime_bucket_size=int(self.config.min_regime_bucket_size),
        )
        wall_s = time.perf_counter() - t0

        wild_s = [s for s in all_summaries if s["partner_mode"] == PARTNER_MODE_WILD]
        sp_s = [s for s in all_summaries if s["partner_mode"] == PARTNER_MODE_SELFPLAY]
        vac_cnt = sum(1 for s in all_summaries if s["is_vaccine"])
        wild_trajs = sum(int(s["recorded_trajs"]) for s in wild_s)
        sp_trajs = sum(int(s["recorded_trajs"]) for s in sp_s)
        total_trajs = wild_trajs + sp_trajs

        decision_steps = (
            int(buffer.decision_mask.sum()) if buffer.decision_mask is not None else 0
        )
        stats: dict[str, Any] = {
            "backend": self._effective_backend,
            "requested_backend": self.config.backend,
            "num_workers": n_w,
            "games": len(all_summaries),
            "wild_games": len(wild_s),
            "self_play_games": len(sp_s),
            "vaccine_games": vac_cnt,
            "wild_trajectories": wild_trajs,
            "self_play_trajectories": sp_trajs,
            "wild_traj_ratio": (
                float(wild_trajs) / float(total_trajs) if total_trajs > 0 else 0.0
            ),
            "steps": len(buffer),
            "decision_steps": decision_steps,
            "total_action_tokens": int(buffer.total_action_tokens),
            "wall_time_s": float(wall_s),
            "oracle_backfill_s": float(oracle_backfill_s),
            "games_per_hour": float(len(all_summaries)) / max(wall_s, 1e-6) * 3600.0,
            "wild_win_rate": (
                float(np.mean([s["won"] for s in wild_s])) if wild_s else 0.0
            ),
            "wild_bean_ev": (
                float(np.mean([s["bean_mult"] for s in wild_s])) if wild_s else 0.0
            ),
            "self_play_win_rate": (
                float(np.mean([s["won"] for s in sp_s])) if sp_s else 0.0
            ),
            "self_play_bean_ev": (
                float(np.mean([s["bean_mult"] for s in sp_s])) if sp_s else 0.0
            ),
            "adv_mean": float(gae_info["adv_mean"]),
            "adv_std": float(gae_info["adv_std"]),
            "num_trajectories": int(gae_info["num_trajectories"]),
            "style_profile": str(self.config.style_profile),
            "shaping_abs_mean": float(shaping_info["shaping_abs_mean"]),
            "active_wild_partner_name": active_wild_partner_name,
        }
        if cpp_runner_stats is not None:
            stats["cpp_runner_stats"] = cpp_runner_stats
            stats["shm_overflow_requests"] = int(cpp_runner_stats.get("overflow_retries", 0))
            stats["shm_peak_overflow_n"] = int(cpp_runner_stats.get("peak_overflow_n", 0))
        elif self._server is not None:
            shm_s = self._server.get_stats()
            stats["shm_stats"] = shm_s
            stats["shm_overflow_requests"] = int(shm_s.get("overflow_requests", 0))
            stats["shm_peak_overflow_n"] = int(shm_s.get("peak_overflow_n", 0))
        else:
            stats["shm_overflow_requests"] = 0
            stats["shm_peak_overflow_n"] = 0
        return buffer, stats

    def close(self) -> None:
        """Gracefully shut down C++ EnvPool/GPUBatchRunner, rollout workers, SHM server, and SHM buffers."""
        if self._closed:
            return
        self._closed = True

        # Close C++ EnvPool BEFORE GPUBatchRunner so no C++ worker threads touch pinned buffers.
        if self._cpp_pool is not None:
            pool = self._cpp_pool
            self._cpp_pool = None
            try:
                pool.close()
            except Exception:
                pass

        if self._cpp_runner is not None:
            runner = self._cpp_runner
            self._cpp_runner = None
            try:
                runner.close()
            except Exception:
                pass

        # Send STOP to all workers concurrently, then drain acknowledgements against ONE shared deadline.
        pending_conns: list[Connection] = []
        for conn in self._conns:
            try:
                conn.send(("STOP",))
                pending_conns.append(conn)
            except OSError:
                pass

        ack_deadline = time.monotonic() + 5.0
        while pending_conns:
            rem = ack_deadline - time.monotonic()
            if rem <= 0.0:
                break
            try:
                ready = wait(pending_conns, timeout=rem)
            except OSError:
                break
            if not ready:
                break
            for conn in ready:
                if conn in pending_conns:
                    pending_conns.remove(conn)
                try:
                    conn.recv()
                except (EOFError, OSError):
                    pass

        for conn in self._conns:
            try:
                conn.close()
            except OSError:
                pass
        self._conns.clear()

        # Join all worker processes against ONE shared wall-clock deadline before escalating to terminate().
        join_deadline = time.monotonic() + 10.0
        for proc in self._procs:
            rem = max(0.0, join_deadline - time.monotonic())
            try:
                proc.join(timeout=rem)
            except Exception:
                pass

        survivors = [p for p in self._procs if p.is_alive()]
        for proc in survivors:
            try:
                proc.terminate()
            except Exception:
                pass
        if survivors:
            term_deadline = time.monotonic() + 3.0
            for proc in survivors:
                rem = max(0.0, term_deadline - time.monotonic())
                try:
                    proc.join(timeout=rem)
                except Exception:
                    pass
        self._procs.clear()

        if self._server is not None:
            try:
                self._server.close()
            finally:
                self._server = None

        if self._cpu_weight_shm is not None:
            shm = self._cpu_weight_shm
            self._cpu_weight_shm = None
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass


__all__ = [
    "EpisodeSpec",
    "NUM_OPPONENT_BUCKETS",
    "OPP_BUCKET_FABLEDAN",
    "OPP_BUCKET_HCO_WINNER",
    "OPP_BUCKET_PFSP_ANCHOR",
    "OPP_BUCKET_PFSP_HIST",
    "PFSPEntry",
    "PFSPPool",
    "REGIME_SP_FABLEDAN",
    "REGIME_SP_PFSP",
    "REGIME_WILD_FABLEDAN",
    "REGIME_WILD_HCO",
    "RolloutCollector",
    "RolloutConfig",
    "VALID_STYLE_PROFILES",
    "apply_style_reward_shaping",
    "backfill_oracle_values",
    "extract_deploy_state_dict",
]
