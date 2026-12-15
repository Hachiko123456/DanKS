"""Stage 2A Production CLI: Fast PPO Warmstart with ``v4.6-r2 iter03`` zero-copy sparring
for DanKS v5.0 (``danks_v5_schema_v3``, 100% pure zero-search neural network).

Architecture & Guarantees:
  1. **9-Slot C++20 ``BatchedEnvPool`` + ``GPUBatchRunnerV5``**:
     - Slots ``0..6``: ``v5_current``, ``v5_hco_avg``, ``v5_hco_winner``, ``v5_pfsp_0..3``.
     - Slot ``7`` (``SLOT_FABLEDAN``): optional GPU ``BatchedTorchFableModel`` vaccine.
     - Slot ``8`` (``SLOT_V46_CHAMP``): ``V46ZeroCopyPolicyAdapter`` running ``v4.6-r2 iter03``
       at full C++20 GPU batch speed via zero-copy Schema v3 -> v2 slicing!
  2. **Elite Mixed Sparring Room Pool**:
     - Dynamically schedules 2v2 self-play (``partner_mode=1``) and 1v3 wild-partner
       (``partner_mode=0``) games across ``SLOT_V46_CHAMP`` (primary strong sparring partner),
       ``SLOT_PFSP_0..3`` historical snapshots, ``SLOT_V5_HCO_WINNER``, and ``SLOT_FABLEDAN``.
  3. **4-Optimizer Disjoint ``PPOTrainerV5``**:
     - Actor backbone, ``BeliefHeadV5`` (``belief_coef=0.25``, zero PPO policy gradient),
       wild-only ``V_pub`` (``detach_v_pub=True``), and 100% disjoint ``PrivilegedOracleCriticV5``
       (``opponent_bucket in 0..4`` incl. ``OPP_BUCKET_V46_CHAMP = 4``).
     - VRAM-adaptive micro-batching fitting BOTH Colab L4 (22 GB) and local RTX 3050 Ti (4 GB).
  4. **Periodic Evaluation, Atomic Checkpoints, Drive Mirroring & Auto-Handoff**:
     - Mirrored H2H & Het 1v3 vs ``v4.6-r2 iter03`` + 2v2 vs ``FableDan`` (C++20 ``FastTable``)
       + locked ``Blind-47`` (``mc_nll``, ``mc_top1``, ``gt64_nll``, ``gt64_top1``,
       ``belief_kl``, ``belief_auc15``, ``early_bomb``, ``free_straight``).
     - Saves ``ppo_metrics.jsonl``, ``best_deploy.pt``, ``handoff_to_cfpi_deploy.pt``,
       full resumable trainer state, and optional Google Drive mirroring.
     - Auto-stops & exports handoff on H2H WR > 51.5% (after >= 40k games), 2 consecutive
       plateau evals (``delta_composite < 0.015``), or ``TrainingWatchdog`` / domain guards
       (``blind_nll > 1.25``, ``fabledan_wr < 0.68``).
"""
from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

# Ensure DanKS_v5, DanKS_v4 (read-only data/v46 adapter), and guandan are importable.
_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4] if len(_THIS_FILE.parents) > 4 else _V5_ROOT
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import Tensor  # noqa: E402

from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH  # noqa: E402

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_DIM,
    ACTION_OFFSET_KIND_OH,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_BOMB_IDX,
    KIND_FOUR_KINGS_IDX,
    KIND_PAIR_IDX,
    KIND_PASS_IDX,
    KIND_SINGLE_IDX,
    KIND_STRAIGHT_FLUSH_IDX,
    KIND_STRAIGHT_IDX,
    KIND_TRIPLE_PLUS_IDX,
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_ANCHOR,
    OPP_BUCKET_PFSP_HIST,
    OPP_BUCKET_V46_CHAMP,
    SCHEMA_VERSION,
    STATE_DIM,
)
from DanKS_v5.model.amp_utils import resolve_amp_config  # noqa: E402
from DanKS_v5.model.fabledan_gpu import (  # noqa: E402
    BatchedTorchFableModel,
    _resolve_default_fabledan_weights,
)
from DanKS_v5.model.network import (  # noqa: E402
    DEPLOY_CHECKPOINT_FORMAT,
    DanKSv5Net,
    ModelConfig,
    load_deploy_checkpoint,
)
from DanKS_v5.model.v46_adapter import V46ZeroCopyPolicyAdapter  # noqa: E402
from DanKS_v5.rl.csr_buffer import (  # noqa: E402
    CSRRolloutBuffer,
    EpisodeModeScheduler,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v5.rl.gpu_batch_runner import (  # noqa: E402
    GPUBatchRunnerV5,
    SLOT_FABLEDAN,
    SLOT_PFSP_0,
    SLOT_V5_CURRENT,
    SLOT_V5_HCO_AVG,
    SLOT_V5_HCO_WINNER,
    SLOT_V46_CHAMP,
)
from DanKS_v5.rl.ppo_trainer import (  # noqa: E402
    PPOConfigV5,
    PPOTrainerV5,
    resolve_ppo_batch_budget,
)
from DanKS_v5.rl.watchdog import (  # noqa: E402
    AtomicCheckpointManager,
    TrainingWatchdog,
    WatchdogConfig,
    _atomic_save_json,
    _atomic_save_torch,
    _atomic_sync_file,
    is_blocking_eval_decision,
)
from DanKS_v5.training.phase2_pipeline import (  # noqa: E402
    FULL_TRAIN_CHECKPOINT_FORMAT,
    load_full_checkpoint,
)
from DanKS_v5.training.supervised_trainer import evaluate_blind_dataset  # noqa: E402

# Regime IDs for telemetry & regime-balanced advantage normalization
REGIME_WILD_V46: int = 0
REGIME_SP_V46: int = 1
REGIME_WILD_HCO: int = 2
REGIME_SP_HCO: int = 3
REGIME_WILD_PFSP: int = 4
REGIME_SP_PFSP: int = 5
REGIME_WILD_FABLEDAN: int = 6
REGIME_SP_FABLEDAN: int = 7

EVAL_BASE_SEED: int = 900_000_000
DEFAULT_DATA_DIR: Path = _V4_ROOT / "data_clean"


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _file_sha256(path: str | Path | None) -> str | None:
    if not path:
        return None
    p = Path(path).expanduser()
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    if str(device_arg).strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _default_cpp_threads() -> int:
    cpu_cnt = os.cpu_count() or 4
    if os.name == "nt":
        return max(1, min(cpu_cnt - 2, 8))
    return max(1, min(cpu_cnt - 1, 10))


def _sanitize_json(obj: Any) -> Any:
    if obj is None or type(obj) in (bool, int, str):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return _sanitize_json(obj.item())
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_sanitize_json(record), ensure_ascii=False, sort_keys=True) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _sync_if_drive(local_file: Path, drive_dir: Path | None, rel: str | Path) -> None:
    if drive_dir is None or not local_file.is_file():
        return
    _atomic_sync_file(local_file, drive_dir / rel)


def _norm_cdf_p_gt_zero(mean: float, se: float) -> float:
    if se <= 1e-12:
        return 1.0 if mean > 0.0 else (0.0 if mean < 0.0 else 0.5)
    return 0.5 * (1.0 + math.erf((mean / se) / math.sqrt(2.0)))


def _load_v5_init_model(
    ckpt_path: str | Path | None,
    *,
    smoke: bool,
    device: torch.device,
) -> tuple[DanKSv5Net, dict[str, Any]]:
    """Load full training ``DanKSv5Net(deploy_only=False)`` from full or deploy checkpoint."""
    if ckpt_path is None or str(ckpt_path).strip() == "":
        if not smoke:
            raise ValueError(
                "--bc-init-ckpt is required for non-smoke Stage 2A PPO warmstart runs."
            )
        cfg = ModelConfig.compact()
        model = DanKSv5Net(cfg, deploy_only=False).to(device)
        return model, {"init_source": "smoke_compact_random"}

    p = Path(ckpt_path).expanduser().resolve(strict=True)
    payload = torch.load(p, map_location="cpu", weights_only=True)
    fmt = payload.get("checkpoint_format")
    if fmt == FULL_TRAIN_CHECKPOINT_FORMAT:
        model, meta = load_full_checkpoint(p, map_location=device)
        if model.deploy_only or model.oracle_critic is None:
            full_m = DanKSv5Net(model.config, deploy_only=False).to(device)
            full_m.load_state_dict(model.deploy_state_dict(), strict=False)
            model = full_m
        return model, {"init_source": str(p), "init_format": fmt, **meta}

    if fmt == DEPLOY_CHECKPOINT_FORMAT:
        deploy_m, meta = load_deploy_checkpoint(p, map_location="cpu")
        full_m = DanKSv5Net(deploy_m.config, deploy_only=False).to(device)
        missing, unexpected = full_m.load_state_dict(deploy_m.deploy_state_dict(), strict=False)
        bad_missing = [k for k in missing if not k.startswith("oracle_critic.")]
        if bad_missing or unexpected:
            raise RuntimeError(
                f"Deploy->Full init mismatch for {p}: missing={bad_missing[:5]}, unexpected={unexpected[:5]}"
            )
        full_m.assert_oracle_disjoint()
        return full_m, {"init_source": str(p), "init_format": fmt, **meta}

    raise ValueError(
        f"Unsupported --bc-init-ckpt format {fmt!r} at {p}; expected "
        f"{FULL_TRAIN_CHECKPOINT_FORMAT!r} or {DEPLOY_CHECKPOINT_FORMAT!r}."
    )


def _load_v5_deploy_sd(
    ckpt_path: str | Path,
    *,
    expected_config: ModelConfig,
) -> dict[str, Tensor]:
    """Load deploy-only CPU state_dict from a v5 deploy or full checkpoint."""
    p = Path(ckpt_path).expanduser().resolve(strict=True)
    payload = torch.load(p, map_location="cpu", weights_only=True)
    fmt = payload.get("checkpoint_format")
    if fmt == DEPLOY_CHECKPOINT_FORMAT:
        net, _ = load_deploy_checkpoint(p, map_location="cpu")
    elif fmt == FULL_TRAIN_CHECKPOINT_FORMAT:
        net, _ = load_full_checkpoint(p, map_location="cpu")
    else:
        raise ValueError(f"Unsupported v5 checkpoint format {fmt!r} at {p}")
    if net.config != expected_config:
        raise ValueError(
            f"ModelConfig mismatch between {p} ({net.config.arch_version}) and "
            f"bc_init ({expected_config.arch_version})"
        )
    return net.deploy_state_dict()


# ---------------------------------------------------------------------------
# Prioritized Fictitious Self-Play (PFSP) Pool for v5 Deploy Snapshots
# ---------------------------------------------------------------------------


@dataclass
class PFSPEntryV5:
    entry_id: str
    step: int
    ema_wr: float = 0.50
    games_played: int = 0
    checkpoint_path: str | None = None
    pinned: bool = False
    last_sampled_update: int = 0


class PFSPPoolV5:
    """Serializable PFSP opponent pool for historical DanKS v5 deploy snapshots."""

    def __init__(
        self,
        *,
        model_config: ModelConfig,
        pool_dir: Path,
        max_pool_size: int = 12,
        pfsp_p: float = 2.0,
        pfsp_eps: float = 0.05,
        ema_alpha: float = 0.03,
    ) -> None:
        self.model_config = model_config
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.max_pool_size = int(max_pool_size)
        self.pfsp_p = float(pfsp_p)
        self.pfsp_eps = float(pfsp_eps)
        self.ema_alpha = float(ema_alpha)

        self._entries: list[PFSPEntryV5] = []
        self._counter: int = 0
        self._sample_round: int = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> list[PFSPEntryV5]:
        return list(self._entries)

    def add_snapshot(
        self,
        model_or_sd: DanKSv5Net | Mapping[str, Tensor],
        *,
        step: int,
        entry_id: str | None = None,
        pinned: bool = False,
        metadata: Mapping[str, Any] | None = None,
    ) -> PFSPEntryV5:
        self._counter += 1
        eid = str(entry_id) if entry_id is not None else f"pfsp_u{int(step):06d}_{self._counter:03d}"

        if len(self._entries) >= self.max_pool_size:
            unpinned_idxs = [i for i, e in enumerate(self._entries) if not e.pinned]
            if unpinned_idxs:
                cands = unpinned_idxs[:-1] if len(unpinned_idxs) > 1 else unpinned_idxs
                evict_idx = max(
                    cands,
                    key=lambda i: (self._entries[i].ema_wr, -self._entries[i].step),
                )
                evicted = self._entries.pop(evict_idx)
                if evicted.checkpoint_path is not None:
                    Path(evicted.checkpoint_path).unlink(missing_ok=True)

        dst = self.pool_dir / f"{eid}.pt"
        if isinstance(model_or_sd, DanKSv5Net):
            model_or_sd.export_deploy_checkpoint(dst, metadata=metadata)
        else:
            tmp = DanKSv5Net(self.model_config, deploy_only=True)
            tmp.load_state_dict(dict(model_or_sd), strict=True)
            tmp.export_deploy_checkpoint(dst, metadata=metadata)

        entry = PFSPEntryV5(
            entry_id=eid,
            step=int(step),
            ema_wr=0.50,
            games_played=0,
            checkpoint_path=str(dst),
            pinned=bool(pinned),
            last_sampled_update=int(self._sample_round),
        )
        self._entries.append(entry)
        return entry

    def get_deploy_state_dict(self, entry_id: str) -> dict[str, Tensor]:
        for e in self._entries:
            if e.entry_id == entry_id and e.checkpoint_path is not None:
                net, _ = load_deploy_checkpoint(e.checkpoint_path, map_location="cpu")
                return net.deploy_state_dict()
        raise KeyError(f"Unknown PFSP entry_id={entry_id!r}")

    def sampling_probabilities(self) -> np.ndarray:
        if not self._entries:
            return np.zeros((0,), dtype=np.float64)
        wrs = np.array([min(1.0, max(0.0, e.ema_wr)) for e in self._entries], dtype=np.float64)
        raw = np.power(1.0 - wrs, self.pfsp_p) + self.pfsp_eps
        mean_w = float(raw.mean())
        floor_w = 0.5 * mean_w
        for idx, e in enumerate(self._entries):
            if (self._sample_round - int(e.last_sampled_update)) >= 8 and raw[idx] < floor_w:
                raw[idx] = floor_w
        total = float(raw.sum())
        if total <= 0.0:
            return np.full((len(self._entries),), 1.0 / len(self._entries), dtype=np.float64)
        return raw / total

    def sample_distinct_entries(
        self,
        k: int,
        rng: np.random.Generator,
        *,
        current_update: int | None = None,
    ) -> list[PFSPEntryV5]:
        if not self._entries or k <= 0:
            return []
        if current_update is not None:
            self._sample_round = max(self._sample_round + 1, int(current_update))
        else:
            self._sample_round += 1
        if len(self._entries) <= k:
            chosen = list(self._entries)
        else:
            probs = self.sampling_probabilities()
            idxs = rng.choice(len(self._entries), size=int(k), replace=False, p=probs)
            chosen = [self._entries[int(i)] for i in idxs]
        for entry in chosen:
            entry.last_sampled_update = self._sample_round
        return chosen

    def update_win_rate(self, entry_id: str, current_won: float) -> None:
        won_f = float(current_won)
        for e in self._entries:
            if e.entry_id == entry_id:
                e.games_played += 1
                alpha = max(self.ema_alpha, 1.0 / float(e.games_played))
                e.ema_wr = (1.0 - alpha) * e.ema_wr + alpha * won_f
                return

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_pool_size": self.max_pool_size,
            "pfsp_p": self.pfsp_p,
            "pfsp_eps": self.pfsp_eps,
            "ema_alpha": self.ema_alpha,
            "counter": self._counter,
            "sample_round": self._sample_round,
            "entries": [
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
            ],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.max_pool_size = int(state.get("max_pool_size", self.max_pool_size))
        self.pfsp_p = float(state.get("pfsp_p", self.pfsp_p))
        self.pfsp_eps = float(state.get("pfsp_eps", self.pfsp_eps))
        self.ema_alpha = float(state.get("ema_alpha", self.ema_alpha))
        self._counter = int(state.get("counter", 0))
        self._sample_round = int(state.get("sample_round", 0))
        self._entries = []
        for item in state.get("entries", ()):
            cpath = item.get("checkpoint_path")
            if cpath is not None and not Path(cpath).is_file():
                cand = self.pool_dir / Path(cpath).name
                if cand.is_file():
                    cpath = str(cand)
            if cpath is not None and Path(cpath).is_file():
                self._entries.append(
                    PFSPEntryV5(
                        entry_id=str(item["entry_id"]),
                        step=int(item["step"]),
                        ema_wr=float(item["ema_wr"]),
                        games_played=int(item["games_played"]),
                        checkpoint_path=str(cpath),
                        pinned=bool(item.get("pinned", False)),
                        last_sampled_update=int(item.get("last_sampled_update", 0)),
                    )
                )


# ---------------------------------------------------------------------------
# Elite Mixed Sparring Room Episode Scheduler
# ---------------------------------------------------------------------------


def build_sparring_episode_specs(
    *,
    num_games: int,
    start_episode_id: int,
    rng: np.random.Generator,
    mode_scheduler: EpisodeModeScheduler,
    active_pfsp: Sequence[tuple[int, PFSPEntryV5]],
    has_v46: bool,
    has_fabledan: bool,
    v5_current_temp: float,
    hco_avg_temp: float = 0.70,
    hco_avg_opp_temp: float = 0.25,
    hco_winner_temp: float = 0.25,
    pfsp_temp: float = 0.25,
    v46_temp: float = 0.20,
    fabledan_temp: float = 0.08,
    training_mode: str = "mixed",
    solo_opp_pool: str = "default",
    frozen_anchor_slot: int | None = None,
    anchor_temp: float = 0.20,
) -> tuple[list[dict[str, Any]], dict[int, str]]:
    """Build C++20 ``BatchedEnvPool`` episode specs with exact 4-seat first-player balance.

    Guarantees:
      - ``target_fp = i % 4``, ``seat_shift = (i // 4) % 4``, ``fp_opt = (target_fp - seat_shift) % 4``
        so C++ ``first_player = (fp_opt + seat_shift) % 4 == i % 4`` is strictly balanced
        (25% per seat, 50% per team, orthogonal to ``seat_shift`` and ``level_opt``).
      - Training deal seeds are strictly bounded to ``[100_000_000, 499_999_999]``
        (disjoint from Dev ``600M`` and Final-Test ``700M`` seed domains).
      - Supports ``training_mode in ("mixed", "dual", "solo")`` with RNG-decoupled partners.
    """
    mode = str(training_mode).strip().lower()
    if mode not in ("mixed", "dual", "solo"):
        raise ValueError(f"Unsupported training_mode={training_mode!r}")

    pfsp_idx_to_eid = {idx: entry.entry_id for idx, (_, entry) in enumerate(active_pfsp)}
    specs: list[dict[str, Any]] = []

    if mode in ("dual", "solo"):
        opp_pool_name = str(solo_opp_pool).strip().lower() if mode == "solo" else "default"
        if opp_pool_name not in ("default", "middle_room"):
            raise ValueError(f"Unsupported solo_opp_pool={solo_opp_pool!r}")
        raw_opp: list[tuple[str, float]] = []
        if opp_pool_name == "middle_room":
            # Target-aligned middle-room opponent mix:
            # 25% hco_avg (sharp opp_temp=0.25) + 25% hco_winner + 25% V4.6 + 15% A100 anchor + 5% PFSP + 5% FableDan
            raw_opp.append(("hco_avg", 0.25))
            raw_opp.append(("hco_winner", 0.25))
            if has_v46:
                raw_opp.append(("v46_champ", 0.25))
            if frozen_anchor_slot is not None:
                raw_opp.append(("anchor", 0.15))
            if active_pfsp:
                raw_opp.append(("pfsp", 0.05))
            if has_fabledan:
                raw_opp.append(("fabledan", 0.05))
        else:
            # Clean fixed strong opponent mix: 40% frozen A100 anchor + 30% V4.6 + 20% PFSP + 10% FableDan
            if frozen_anchor_slot is not None:
                raw_opp.append(("anchor", 0.40))
            if has_v46:
                raw_opp.append(("v46_champ", 0.30))
            if active_pfsp:
                raw_opp.append(("pfsp", 0.20))
            if has_fabledan:
                raw_opp.append(("fabledan", 0.10))
        if not raw_opp:
            raw_opp.append(("hco_winner", 1.0))
        w_names = [k for k, _ in raw_opp]
        w_vals = np.array([v for _, v in raw_opp], dtype=np.float64)
        w_vals /= float(w_vals.sum())

        solo_partner_raw: list[tuple[str, float]] = [
            ("hco_avg", 0.35),
            ("hco_winner", 0.25),
        ]
        if has_v46:
            solo_partner_raw.append(("v46_champ", 0.20))
        if frozen_anchor_slot is not None:
            solo_partner_raw.append(("anchor", 0.20))
        sp_names = [k for k, _ in solo_partner_raw]
        sp_vals = np.array([v for _, v in solo_partner_raw], dtype=np.float64)
        sp_vals /= float(sp_vals.sum())

        for i in range(int(num_games)):
            ep_id = int(start_episode_id + i)
            seed = int(rng.integers(100_000_000, 499_999_999))
            target_fp = i % 4
            seat_shift = (i // 4) % 4
            fp_opt = (target_fp - seat_shift) % 4
            opp_kind = w_names[int(rng.choice(len(w_names), p=w_vals))]

            pfsp_idx = -1
            is_vaccine = 0
            if opp_kind == "anchor":
                assert frozen_anchor_slot is not None
                opp_slot, opp_temp = int(frozen_anchor_slot), float(anchor_temp)
                opp_bucket = OPP_BUCKET_PFSP_ANCHOR
                reg_sp, reg_wild = REGIME_SP_PFSP, REGIME_WILD_PFSP
            elif opp_kind == "v46_champ":
                opp_slot, opp_temp = SLOT_V46_CHAMP, float(v46_temp)
                opp_bucket = OPP_BUCKET_V46_CHAMP
                reg_sp, reg_wild = REGIME_SP_V46, REGIME_WILD_V46
            elif opp_kind == "pfsp":
                p_choice = int(rng.integers(0, len(active_pfsp)))
                opp_slot, entry = active_pfsp[p_choice]
                opp_temp = float(pfsp_temp)
                pfsp_idx = p_choice
                opp_bucket = OPP_BUCKET_PFSP_ANCHOR if entry.pinned else OPP_BUCKET_PFSP_HIST
                reg_sp, reg_wild = REGIME_SP_PFSP, REGIME_WILD_PFSP
            elif opp_kind == "fabledan":
                opp_slot, opp_temp = SLOT_FABLEDAN, float(fabledan_temp)
                opp_bucket = OPP_BUCKET_FABLEDAN
                is_vaccine = 1
                reg_sp, reg_wild = REGIME_SP_FABLEDAN, REGIME_WILD_FABLEDAN
            elif opp_kind == "hco_avg":
                opp_slot, opp_temp = SLOT_V5_HCO_AVG, float(hco_avg_opp_temp)
                opp_bucket = OPP_BUCKET_HCO_WINNER
                reg_sp, reg_wild = REGIME_SP_HCO, REGIME_WILD_HCO
            else:
                opp_slot, opp_temp = SLOT_V5_HCO_WINNER, float(hco_winner_temp)
                opp_bucket = OPP_BUCKET_HCO_WINNER
                reg_sp, reg_wild = REGIME_SP_HCO, REGIME_WILD_HCO

            if mode == "dual":
                partner_mode = PARTNER_MODE_SELFPLAY
                regime_id = reg_sp
                seat_slots = [SLOT_V5_CURRENT, opp_slot, SLOT_V5_CURRENT, opp_slot]
                seat_temps = [float(v5_current_temp), opp_temp, float(v5_current_temp), opp_temp]
                rec_mask = 0b0101
            else:
                partner_mode = PARTNER_MODE_WILD
                regime_id = reg_wild
                p_kind = sp_names[int(rng.choice(len(sp_names), p=sp_vals))]
                if p_kind == "hco_avg":
                    p_slot, p_temp = SLOT_V5_HCO_AVG, float(hco_avg_temp)
                elif p_kind == "hco_winner":
                    p_slot, p_temp = SLOT_V5_HCO_WINNER, float(hco_winner_temp)
                elif p_kind == "v46_champ":
                    p_slot, p_temp = SLOT_V46_CHAMP, float(v46_temp)
                else:
                    assert frozen_anchor_slot is not None
                    p_slot, p_temp = int(frozen_anchor_slot), float(anchor_temp)
                seat_slots = [SLOT_V5_CURRENT, opp_slot, p_slot, opp_slot]
                seat_temps = [float(v5_current_temp), opp_temp, p_temp, opp_temp]
                rec_mask = 0b0001

            specs.append(
                {
                    "episode_id": ep_id,
                    "seed": seed,
                    "level_opt": i % 13,
                    "fp_opt": fp_opt,
                    "seat_shift": seat_shift,
                    "partner_mode": partner_mode,
                    "regime_id": regime_id,
                    "opponent_bucket": opp_bucket,
                    "is_vaccine": is_vaccine,
                    "record_seat_mask": rec_mask,
                    "pfsp_entry_idx": pfsp_idx,
                    "seat_slot_id": seat_slots,
                    "seat_temp": seat_temps,
                }
            )
        return specs, pfsp_idx_to_eid

    # Legacy "mixed" mode (with fixed 4-seat first-player balance & RNG-decoupled partners)
    raw_weights: list[tuple[str, float]] = []
    if has_v46:
        raw_weights.append(("v46_champ", 0.45))
    if active_pfsp:
        raw_weights.append(("pfsp", 0.25))
    raw_weights.append(("hco_winner", 0.15))
    if has_fabledan:
        raw_weights.append(("fabledan", 0.15))

    w_names = [k for k, _ in raw_weights]
    w_vals = np.array([v for _, v in raw_weights], dtype=np.float64)
    w_vals /= float(w_vals.sum())

    for i in range(int(num_games)):
        ep_id = int(start_episode_id + i)
        seed = int(rng.integers(100_000_000, 499_999_999))
        target_fp = i % 4
        seat_shift = (i // 4) % 4
        fp_opt = (target_fp - seat_shift) % 4
        partner_mode = mode_scheduler.sample_mode()
        opp_kind = w_names[int(rng.choice(len(w_names), p=w_vals))]

        pfsp_idx = -1
        is_vaccine = 0

        if opp_kind == "v46_champ":
            opp_slot = SLOT_V46_CHAMP
            opp_temp = float(v46_temp)
            opp_bucket = OPP_BUCKET_V46_CHAMP
            if partner_mode == PARTNER_MODE_WILD:
                if float(rng.random()) < 0.5:
                    partner_slot, partner_temp = SLOT_V46_CHAMP, float(v46_temp)
                else:
                    partner_slot, partner_temp = SLOT_V5_HCO_AVG, float(hco_avg_temp)
                regime_id = REGIME_WILD_V46
            else:
                partner_slot, partner_temp = SLOT_V5_CURRENT, float(v5_current_temp)
                regime_id = REGIME_SP_V46
        elif opp_kind == "fabledan":
            opp_slot = SLOT_FABLEDAN
            opp_temp = float(fabledan_temp)
            opp_bucket = OPP_BUCKET_FABLEDAN
            is_vaccine = 1
            if partner_mode == PARTNER_MODE_WILD:
                if float(rng.random()) < 0.5:
                    partner_slot, partner_temp = SLOT_FABLEDAN, float(fabledan_temp)
                else:
                    partner_slot, partner_temp = SLOT_V5_HCO_AVG, float(hco_avg_temp)
                regime_id = REGIME_WILD_FABLEDAN
            else:
                partner_slot, partner_temp = SLOT_V5_CURRENT, float(v5_current_temp)
                regime_id = REGIME_SP_FABLEDAN
        elif opp_kind == "pfsp":
            p_choice = int(rng.integers(0, len(active_pfsp)))
            opp_slot, entry = active_pfsp[p_choice]
            opp_temp = float(pfsp_temp)
            pfsp_idx = p_choice
            opp_bucket = OPP_BUCKET_PFSP_ANCHOR if entry.pinned else OPP_BUCKET_PFSP_HIST
            if partner_mode == PARTNER_MODE_WILD:
                if float(rng.random()) < 0.5:
                    partner_slot, partner_temp = opp_slot, float(pfsp_temp)
                else:
                    partner_slot, partner_temp = SLOT_V5_HCO_AVG, float(hco_avg_temp)
                regime_id = REGIME_WILD_PFSP
            else:
                partner_slot, partner_temp = SLOT_V5_CURRENT, float(v5_current_temp)
                regime_id = REGIME_SP_PFSP
        else:  # hco_winner
            opp_slot = SLOT_V5_HCO_WINNER
            opp_temp = float(hco_winner_temp)
            opp_bucket = OPP_BUCKET_HCO_WINNER
            if partner_mode == PARTNER_MODE_WILD:
                partner_slot, partner_temp = SLOT_V5_HCO_AVG, float(hco_avg_temp)
                regime_id = REGIME_WILD_HCO
            else:
                partner_slot, partner_temp = SLOT_V5_CURRENT, float(v5_current_temp)
                regime_id = REGIME_SP_HCO

        if partner_mode == PARTNER_MODE_WILD:
            seat_slots = [SLOT_V5_CURRENT, opp_slot, partner_slot, opp_slot]
            seat_temps = [float(v5_current_temp), opp_temp, partner_temp, opp_temp]
            rec_mask = 0b0001  # record ONLY seat 0 (v5_current)
        else:
            seat_slots = [SLOT_V5_CURRENT, opp_slot, SLOT_V5_CURRENT, opp_slot]
            seat_temps = [float(v5_current_temp), opp_temp, float(v5_current_temp), opp_temp]
            rec_mask = 0b0101  # record BOTH seats 0 and 2 (v5_current)

        specs.append(
            {
                "episode_id": ep_id,
                "seed": seed,
                "level_opt": i % 13,
                "fp_opt": fp_opt,
                "seat_shift": seat_shift,
                "partner_mode": partner_mode,
                "regime_id": regime_id,
                "opponent_bucket": opp_bucket,
                "is_vaccine": is_vaccine,
                "record_seat_mask": rec_mask,
                "pfsp_entry_idx": pfsp_idx,
                "seat_slot_id": seat_slots,
                "seat_temp": seat_temps,
            }
        )

    return specs, pfsp_idx_to_eid


# ---------------------------------------------------------------------------
# Fast C++20 FastTable Mirrored Eval & Reference Probe Builder
# ---------------------------------------------------------------------------


def _record_turn_telemetry(
    table: Any,
    act_mat_turn: np.ndarray,
    chosen_idx: int,
    telemetry: Counter[str],
) -> None:
    all_k = np.argmax(
        act_mat_turn[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11], axis=1
    )
    k_idx = int(all_k[chosen_idx])
    is_fl = bool(table.is_free_lead)
    rem = int(table.public_counts[int(table.current_seat)])

    telemetry["turns"] += 1
    if is_fl:
        telemetry["fl"] += 1
        if k_idx == KIND_STRAIGHT_IDX:
            telemetry["fl_straight"] += 1
        elif k_idx == KIND_SINGLE_IDX:
            telemetry["fl_single"] += 1
        elif k_idx == KIND_PAIR_IDX:
            telemetry["fl_pair"] += 1
        elif k_idx == KIND_TRIPLE_PLUS_IDX:
            telemetry["fl_full"] += 1
    else:
        telemetry["fol"] += 1
        if k_idx == KIND_PASS_IDX:
            telemetry["fol_pass"] += 1

    if k_idx in (KIND_BOMB_IDX, KIND_STRAIGHT_FLUSH_IDX, KIND_FOUR_KINGS_IDX):
        telemetry["bombs"] += 1
        if rem >= 18:
            telemetry["early_bomb"] += 1
        elif rem >= 10:
            telemetry["mid_bomb"] += 1
        else:
            telemetry["late_bomb"] += 1

    has_b = bool(
        np.any(
            (all_k == KIND_BOMB_IDX)
            | (all_k == KIND_STRAIGHT_FLUSH_IDX)
            | (all_k == KIND_FOUR_KINGS_IDX)
        )
    )
    if has_b:
        if rem >= 18:
            telemetry["eb_opp"] += 1
        elif rem >= 10:
            telemetry["mb_opp"] += 1
        else:
            telemetry["lb_opp"] += 1


@torch.inference_mode()
def run_mirrored_matchup_fasttable(
    *,
    num_pairs: int,
    seed_start: int,
    seat_policies: tuple[str, str, str, str],
    neural_models: Mapping[str, DanKSv5Net | V46ZeroCopyPolicyAdapter],
    fable_model: BatchedTorchFableModel | None = None,
    device: torch.device,
    amp_dtype: str = "auto",
    track_seats: tuple[int, ...] = (),
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Run ``num_pairs`` mirrored CRN pairs (``2 * num_pairs`` games, greedy ``T=0.0``)
    via C++20 ``FastTable`` + batched GPU forward, returning WR, 1:2:4 BeanEV, SE, p>0,
    and optional behavioral telemetry (``early_bomb``, ``free_straight``)."""
    cpp = native_bridge.require_native_module()
    FastTable = cpp.FastTable
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )

    tables: list[Any] = []
    for p_idx in range(int(num_pairs)):
        s_val = int(seed_start + p_idx)
        lvl = p_idx % 13
        fp = p_idx % 4
        for shift in (0, 1):
            t = FastTable(512)
            t.reset_seeded(s_val, lvl, fp, shift)
            tables.append(t)

    sv_buf = np.empty((chunk_size, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((chunk_size, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    telemetry: Counter[str] = Counter()
    track_set = frozenset(int(s) for s in track_seats)
    active = list(range(len(tables)))

    while active:
        by_model: dict[str, list[int]] = {}
        fable_ids: list[int] = []
        next_active: list[int] = []

        for idx in active:
            t = tables[idx]
            while (not t.done) and t.num_legal_actions == 1:
                t.step(0)
            if not t.done:
                m_key = seat_policies[int(t.current_seat)]
                if m_key == "fabledan":
                    fable_ids.append(idx)
                else:
                    by_model.setdefault(m_key, []).append(idx)
                next_active.append(idx)

        if not next_active:
            break

        for m_key, idxs in by_model.items():
            net = neural_models[m_key]
            for c0 in range(0, len(idxs), chunk_size):
                chunk_ids = idxs[c0 : c0 + chunk_size]
                bsz = len(chunk_ids)
                total_act = sum(int(tables[i].num_legal_actions) for i in chunk_ids)
                am_buf = np.empty((total_act, ACTION_DIM), dtype=np.float32)
                offs = np.empty(bsz + 1, dtype=np.int64)
                offs[0] = 0
                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    s = int(t.current_seat)
                    na = int(t.num_legal_actions)
                    t.encode_public_state_into(s, sv_buf[bi], hm_buf[bi])
                    a0 = int(offs[bi])
                    a1 = a0 + na
                    t.encode_actions_into(s, am_buf[a0:a1])
                    offs[bi + 1] = a1

                with torch.amp.autocast(
                    device_type=device.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    out = net.forward_public(
                        torch.from_numpy(sv_buf[:bsz]).to(device),
                        torch.from_numpy(hm_buf[:bsz]).to(device),
                        torch.from_numpy(am_buf).to(device),
                        torch.from_numpy(offs).to(device),
                        return_belief=False,
                        detach_v_pub=True,
                    )
                lg_all = out.flat_logits.float().cpu().numpy()

                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    chosen = int(np.argmax(lg_all[a0:a1]))
                    if track_set and int(t.current_seat) in track_set:
                        _record_turn_telemetry(t, am_buf[a0:a1], chosen, telemetry)
                    t.step(chosen)

        if fable_ids:
            if fable_model is None:
                raise RuntimeError("Seat policy 'fabledan' requested but fable_model is None")
            fb_chunk = min(chunk_size, 128)
            for c0 in range(0, len(fable_ids), fb_chunk):
                chunk_ids = fable_ids[c0 : c0 + fb_chunk]
                bsz = len(chunk_ids)
                raw_tokens: list[np.ndarray] = []
                seq_lens = np.empty(bsz, dtype=np.int64)
                feats_list: list[np.ndarray] = []
                u2c_list: list[np.ndarray] = []
                offs = np.empty(bsz + 1, dtype=np.int64)
                offs[0] = 0
                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    s = int(t.current_seat)
                    toks, slen, ufeats, u2c, _c2u, _skeys = cpp.encode_fabledan_table(t, s)
                    raw_tokens.append(toks)
                    seq_lens[bi] = int(slen)
                    feats_list.append(ufeats)
                    u2c_list.append(u2c)
                    offs[bi + 1] = offs[bi] + int(ufeats.shape[0])

                t_max = max(1, int(seq_lens.max()))
                tok_mat = np.empty((bsz, t_max), dtype=np.int64)
                for bi, toks in enumerate(raw_tokens):
                    tok_mat[bi, :] = toks[:t_max]
                feats_flat = np.concatenate(feats_list, axis=0)

                flat_q = fable_model.forward_q_values(
                    torch.from_numpy(tok_mat).to(device),
                    torch.from_numpy(seq_lens).to(device),
                    torch.from_numpy(feats_flat).to(device),
                    torch.from_numpy(offs).to(device),
                    amp_dtype=compute_dtype,
                )
                q_np = flat_q.float().cpu().numpy()
                for bi, tid in enumerate(chunk_ids):
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    u_best = int(np.argmax(q_np[a0:a1]))
                    canon_idx = int(u2c_list[bi][u_best])
                    tables[tid].step(canon_idx)

        active = [i for i in next_active if not tables[i].done]

    # Paired CRN statistics from seat 0's team (team 0 = seats {0, 2})
    pair_evs: list[float] = []
    wins = 0
    total_games = len(tables)
    for p_idx in range(int(num_pairs)):
        t0 = tables[2 * p_idx]
        t1 = tables[2 * p_idx + 1]
        b0 = float(t0.bean_mult[0])
        b1 = float(t1.bean_mult[0])
        pair_evs.append(0.5 * (b0 + b1))
        if int(t0.winner_team) == 0:
            wins += 1
        if int(t1.winner_team) == 0:
            wins += 1

    ev_arr = np.asarray(pair_evs, dtype=np.float64)
    mean_ev = float(ev_arr.mean()) if ev_arr.size > 0 else 0.0
    se_ev = float(ev_arr.std(ddof=1) / math.sqrt(ev_arr.size)) if ev_arr.size > 1 else 0.0
    wr = float(wins) / float(max(1, total_games))

    out: dict[str, Any] = {
        "pairs": int(num_pairs),
        "games": int(total_games),
        "wr": wr,
        "bean_ev": mean_ev,
        "se": se_ev,
        "p_gt_zero": _norm_cdf_p_gt_zero(mean_ev, se_ev),
    }
    if track_set:
        out["telemetry"] = {
            "turns": int(telemetry["turns"]),
            "early_bomb": float(telemetry["early_bomb"]) / float(max(1, telemetry["eb_opp"])),
            "free_straight": float(telemetry["fl_straight"]) / float(max(1, telemetry["fl"])),
            "bomb_all": float(telemetry["bombs"]) / float(max(1, telemetry["turns"])),
            "fol_pass": float(telemetry["fol_pass"]) / float(max(1, telemetry["fol"])),
        }
    return out


def build_or_load_reference_probe(
    probe_path: Path,
    *,
    drive_dir: Path | None,
    probe_size: int,
    seed: int,
) -> dict[str, Tensor]:
    """Deterministically build (or reload across ``--resume``) a fixed Schema v3 probe batch."""
    if not probe_path.is_file() and drive_dir is not None:
        remote_p = drive_dir / probe_path.name
        if remote_p.is_file():
            _atomic_sync_file(remote_p, probe_path)

    if probe_path.is_file():
        loaded = torch.load(probe_path, map_location="cpu", weights_only=True)
        if (
            isinstance(loaded, Mapping)
            and loaded.get("schema_version") == SCHEMA_VERSION
            and "state_feats" in loaded
            and "offsets" in loaded
        ):
            return {
                "state_feats": loaded["state_feats"].float(),
                "history": loaded["history"].float(),
                "flat_actions": loaded["flat_actions"].float(),
                "offsets": loaded["offsets"].long(),
            }

    cpp = native_bridge.require_native_module()
    FastTable = cpp.FastTable
    rng = np.random.default_rng(int(seed) + 777_777)

    states: list[np.ndarray] = []
    hists: list[np.ndarray] = []
    acts: list[np.ndarray] = []
    lens: list[int] = []

    g_idx = 0
    while len(states) < int(probe_size):
        tbl = FastTable(512)
        tbl.reset_seeded(int(seed) + 100_000 + g_idx, g_idx % 13, g_idx % 4, g_idx % 4)
        g_idx += 1
        step_i = 0
        while not tbl.done and len(states) < int(probe_size):
            n_act = int(tbl.num_legal_actions)
            if n_act > 1 and (step_i % 5 == 0):
                s_buf = np.empty((STATE_DIM,), dtype=np.float32)
                h_buf = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
                a_buf = np.empty((n_act, ACTION_DIM), dtype=np.float32)
                seat = int(tbl.current_seat)
                tbl.encode_public_state_into(seat, s_buf, h_buf)
                tbl.encode_actions_into(seat, a_buf)
                states.append(s_buf)
                hists.append(h_buf)
                acts.append(a_buf)
                lens.append(n_act)
            tbl.step(int(rng.integers(0, n_act)))
            step_i += 1

    offs = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(np.asarray(lens, dtype=np.int64), out=offs[1:])
    payload = {
        "schema_version": SCHEMA_VERSION,
        "state_feats": torch.from_numpy(np.ascontiguousarray(np.stack(states, axis=0), dtype=np.float32)),
        "history": torch.from_numpy(np.ascontiguousarray(np.stack(hists, axis=0), dtype=np.float32)),
        "flat_actions": torch.from_numpy(np.ascontiguousarray(np.concatenate(acts, axis=0), dtype=np.float32)),
        "offsets": torch.from_numpy(offs),
    }
    _atomic_save_torch(probe_path, payload)
    _sync_if_drive(probe_path, drive_dir, probe_path.name)
    return {
        "state_feats": payload["state_feats"],
        "history": payload["history"],
        "flat_actions": payload["flat_actions"],
        "offsets": payload["offsets"],
    }


# ---------------------------------------------------------------------------
# Composite Score & Auto-Handoff / Domain Guard Evaluator
# ---------------------------------------------------------------------------


def compute_eval_composite(
    *,
    h2h_wr: float | None,
    h2h_bean_ev: float | None,
    het_wr: float | None,
    het_bean_ev: float | None,
    fabledan_wr: float | None,
    fabledan_bean_ev: float | None,
) -> float:
    """Compute bounded ``[0, 1]`` composite evaluation score combining WR & 1:2:4 BeanEV."""
    def _pair_score(wr: float | None, ev: float | None) -> float | None:
        if wr is None or ev is None:
            return None
        ev_norm = min(1.0, max(0.0, float(ev) / 8.0 + 0.5))
        return 0.5 * float(wr) + 0.5 * ev_norm

    s_h2h = _pair_score(h2h_wr, h2h_bean_ev)
    s_het = _pair_score(het_wr, het_bean_ev)
    s_fb = _pair_score(fabledan_wr, fabledan_bean_ev)

    parts: list[tuple[float, float]] = []
    if s_h2h is not None:
        parts.append((0.45, s_h2h))
    if s_het is not None:
        parts.append((0.35, s_het))
    if s_fb is not None:
        parts.append((0.20, s_fb))
    if not parts:
        return 0.5
    w_sum = sum(w for w, _ in parts)
    return float(sum(w * v for w, v in parts) / w_sum)


def evaluate_handoff_and_guards(
    *,
    games_completed: int,
    composite: float,
    h2h_v46_wr: float | None,
    blind_nll: float | None,
    fabledan_wr: float | None,
    plateau_anchor: float | None,
    plateau_streak: int,
    smoke: bool,
    handoff_h2h_wr: float = 0.515,
    handoff_min_games: int = 40_000,
    plateau_delta: float = 0.015,
    plateau_patience: int = 2,
    max_blind_nll: float = 1.25,
    min_fabledan_wr: float = 0.68,
) -> dict[str, Any]:
    """Evaluate Stage 2A auto-handoff criteria and domain watchdog guards cleanly."""
    new_anchor = plateau_anchor
    new_streak = int(plateau_streak)
    delta_composite: float | None = None

    if new_anchor is None:
        new_anchor = float(composite)
        new_streak = 0
    else:
        delta_composite = float(composite) - float(new_anchor)
        if delta_composite >= float(plateau_delta):
            new_anchor = float(composite)
            new_streak = 0
        else:
            new_streak += 1

    blind_ok = (blind_nll is None) or (float(blind_nll) <= float(max_blind_nll))
    fabledan_ok = (fabledan_wr is None) or (float(fabledan_wr) >= float(min_fabledan_wr))

    stop_reason: str | None = None
    if not smoke:
        if not blind_ok:
            stop_reason = "watchdog_blind_nll_exceeded"
        elif not fabledan_ok:
            stop_reason = "watchdog_fabledan_wr_below_floor"
        elif (
            int(games_completed) >= int(handoff_min_games)
            and h2h_v46_wr is not None
            and float(h2h_v46_wr) > float(handoff_h2h_wr)
        ):
            stop_reason = "auto_handoff_h2h_target_reached"
        elif new_streak >= int(plateau_patience):
            stop_reason = "auto_handoff_plateau"

    return {
        "should_stop": stop_reason is not None,
        "stop_reason": stop_reason,
        "plateau_anchor": new_anchor,
        "plateau_streak": new_streak,
        "delta_composite": delta_composite,
        "blind_nll_guard_ok": blind_ok,
        "fabledan_wr_guard_ok": fabledan_ok,
    }


# ---------------------------------------------------------------------------
# Comprehensive Periodic Evaluation Suite
# ---------------------------------------------------------------------------


def run_stage2a_eval(
    *,
    runner: GPUBatchRunnerV5,
    trainer: PPOTrainerV5,
    device: torch.device,
    amp_dtype: str,
    eval_pairs: int,
    eval_seed_base: int,
    blind47_path: Path | None,
    manifest_path: Path | None,
    smoke: bool,
) -> dict[str, Any]:
    """Run fast mirrored H2H & Het 1v3 vs ``v4.6-r2 iter03`` + 2v2 vs ``FableDan`` + Blind-47."""
    t0 = time.perf_counter()
    # Sync latest actor+belief weights into SLOT_V5_CURRENT deploy model
    runner.update_slot_weights(SLOT_V5_CURRENT, trainer.model)
    v5_deploy = runner.get_v5_slot_model(SLOT_V5_CURRENT)
    hco_win_deploy = runner.get_v5_slot_model(SLOT_V5_HCO_WINNER)
    v46_adapter = runner.get_v46_adapter()
    fable_model = runner.get_fabledan_model()

    neural_models: dict[str, DanKSv5Net | V46ZeroCopyPolicyAdapter] = {
        "v5": v5_deploy,
        "hco_winner": hco_win_deploy,
    }
    if v46_adapter is not None:
        neural_models["v46"] = v46_adapter

    # 1. Mirrored 2v2 H2H vs v4.6-r2 iter03 (or fallback vs hco_winner if no v4.6 ckpt)
    h2h_opp_key = "v46" if v46_adapter is not None else "hco_winner"
    h2h_res = run_mirrored_matchup_fasttable(
        num_pairs=eval_pairs,
        seed_start=eval_seed_base,
        seat_policies=("v5", h2h_opp_key, "v5", h2h_opp_key),
        neural_models=neural_models,
        device=device,
        amp_dtype=amp_dtype,
        track_seats=(0, 2),
        chunk_size=128,
    )
    in_game_tel = h2h_res.get("telemetry") or {}
    early_bomb = float(in_game_tel.get("early_bomb", 0.0))
    free_straight = float(in_game_tel.get("free_straight", 0.0))

    # 2. Mirrored Het 1v3 vs v4.6-r2 iter03 (or vs hco_winner)
    het_pairs = max(2, int(round(eval_pairs * 0.6))) if not smoke else eval_pairs
    het_res = run_mirrored_matchup_fasttable(
        num_pairs=het_pairs,
        seed_start=eval_seed_base + 100_000,
        seat_policies=("v5", h2h_opp_key, h2h_opp_key, h2h_opp_key),
        neural_models=neural_models,
        device=device,
        amp_dtype=amp_dtype,
        track_seats=(),
        chunk_size=128,
    )

    # 3. Mirrored 2v2 vs FableDan (when enabled)
    fable_res: dict[str, Any] | None = None
    if fable_model is not None:
        fb_pairs = max(2, int(round(eval_pairs * 0.6))) if not smoke else eval_pairs
        fable_res = run_mirrored_matchup_fasttable(
            num_pairs=fb_pairs,
            seed_start=eval_seed_base + 200_000,
            seat_policies=("v5", "fabledan", "v5", "fabledan"),
            neural_models=neural_models,
            fable_model=fable_model,
            device=device,
            amp_dtype=amp_dtype,
            track_seats=(),
            chunk_size=128,
        )

    # 4. Locked Blind-47 evaluation
    blind_res: dict[str, Any] | None = None
    if blind47_path is not None and blind47_path.is_file():
        m_path = manifest_path if (manifest_path is not None and manifest_path.is_file()) else DEFAULT_MANIFEST_PATH
        blind_res = evaluate_blind_dataset(
            v5_deploy,
            blind47_path,
            device=device,
            max_games=(2 if smoke else None),
            seat_filter="human_seats",
            manifest_path=m_path,
            temperature=1.0,
        )

    mc_nll = float(blind_res["multi_choice_nll"]) if blind_res is not None else None
    mc_top1 = float(blind_res["multi_choice_top1_acc"]) if blind_res is not None else None
    hist_sl = (blind_res or {}).get("history_slices") or {}
    gt64_nll = hist_sl.get("gt64_nll")
    gt64_top1 = hist_sl.get("gt64_top1")
    b_met = (blind_res or {}).get("belief_metrics") or {}
    belief_kl = b_met.get("belief_kl")
    belief_auc15 = b_met.get("belief_auc_15_mean")
    beh = ((blind_res or {}).get("behavioral_alignment") or {}).get("model") or {}
    blind_free_straight = (beh.get("lead_kind_dist") or {}).get("Straight")

    h2h_v46_wr = float(h2h_res["wr"]) if v46_adapter is not None else None
    h2h_v46_bean_ev = float(h2h_res["bean_ev"]) if v46_adapter is not None else None
    het_v46_wr = float(het_res["wr"]) if v46_adapter is not None else None
    het_v46_bean_ev = float(het_res["bean_ev"]) if v46_adapter is not None else None
    fabledan_wr = float(fable_res["wr"]) if fable_res is not None else None
    fabledan_bean_ev = float(fable_res["bean_ev"]) if fable_res is not None else None

    composite = compute_eval_composite(
        h2h_wr=float(h2h_res["wr"]),
        h2h_bean_ev=float(h2h_res["bean_ev"]),
        het_wr=float(het_res["wr"]),
        het_bean_ev=float(het_res["bean_ev"]),
        fabledan_wr=fabledan_wr,
        fabledan_bean_ev=fabledan_bean_ev,
    )

    elapsed_s = time.perf_counter() - t0
    return {
        "eval_elapsed_s": round(elapsed_s, 3),
        "h2h_opponent": h2h_opp_key,
        "h2h_wr": float(h2h_res["wr"]),
        "h2h_bean_ev": float(h2h_res["bean_ev"]),
        "h2h_se": float(h2h_res["se"]),
        "h2h_p_gt_zero": float(h2h_res["p_gt_zero"]),
        "h2h_v46_wr": h2h_v46_wr,
        "h2h_v46_bean_ev": h2h_v46_bean_ev,
        "het_wr": float(het_res["wr"]),
        "het_bean_ev": float(het_res["bean_ev"]),
        "het_v46_wr": het_v46_wr,
        "het_v46_bean_ev": het_v46_bean_ev,
        "fabledan_wr": fabledan_wr,
        "fabledan_bean_ev": fabledan_bean_ev,
        "mc_nll": mc_nll,
        "mc_top1": mc_top1,
        "gt64_nll": gt64_nll,
        "gt64_top1": gt64_top1,
        "belief_kl": belief_kl,
        "belief_auc15": belief_auc15,
        "early_bomb": early_bomb,
        "free_straight": free_straight,
        "blind_free_straight": blind_free_straight,
        "in_game_telemetry": in_game_tel,
        "composite": composite,
    }


def _export_handoff_deploy(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    ckpt_mgr: AtomicCheckpointManager,
    model: DanKSv5Net,
    metadata: Mapping[str, Any],
) -> Path:
    """Export final ``handoff_to_cfpi_deploy.pt`` from the protected best checkpoint (or current model)."""
    best_deploy_path = work_dir / "best_deploy.pt"
    handoff_path = work_dir / "handoff_to_cfpi_deploy.pt"

    if ckpt_mgr.best_path.is_file():
        tmp_net = DanKSv5Net(model.config, deploy_only=False)
        best_info = ckpt_mgr.load_best_weights(tmp_net, strict=True, map_location="cpu")
        meta = {
            **dict(metadata),
            "source_best_step": best_info["step"],
            "source_best_score": best_info["eval_score"],
            "source_best_metrics": best_info.get("metrics") or {},
        }
        tmp_net.export_deploy_checkpoint(handoff_path, metadata=meta)
        if not best_deploy_path.is_file():
            tmp_net.export_deploy_checkpoint(best_deploy_path, metadata=meta)
            _sync_if_drive(best_deploy_path, drive_dir, "best_deploy.pt")
    elif best_deploy_path.is_file():
        _atomic_sync_file(best_deploy_path, handoff_path)
    else:
        model.export_deploy_checkpoint(best_deploy_path, metadata=metadata)
        model.export_deploy_checkpoint(handoff_path, metadata=metadata)
        _sync_if_drive(best_deploy_path, drive_dir, "best_deploy.pt")

    _sync_if_drive(handoff_path, drive_dir, "handoff_to_cfpi_deploy.pt")
    return handoff_path


# ---------------------------------------------------------------------------
# Argument Parser & Main Training Loop
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DanKS v5.0 Stage 2A Fast PPO Warmstart with v4.6-r2 iter03 zero-copy sparring."
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default="runs/v50_ppo_warmstart",
        help="Local working directory for checkpoints, metrics, and exports.",
    )
    parser.add_argument(
        "--drive-dir",
        type=str,
        default=None,
        help="Optional Google Drive mirror directory for atomic backup & cross-session resume.",
    )
    parser.add_argument(
        "--bc-init-ckpt",
        type=str,
        default=None,
        help="Path to Phase 2 v5_bc_init.pt (full) or v5_bc_deploy.pt (deploy) checkpoint.",
    )
    parser.add_argument(
        "--hco-winner-ckpt",
        type=str,
        default=None,
        help="Optional path to v5_hco_winner_deploy.pt for SLOT_V5_HCO_WINNER.",
    )
    parser.add_argument(
        "--hco-avg-ckpt",
        type=str,
        default=None,
        help="Optional path to v5_hco_room_avg_deploy.pt for SLOT_V5_HCO_AVG.",
    )
    parser.add_argument(
        "--v46-champ-ckpt",
        type=str,
        default=None,
        help="Path to v4.6-r2 iter03 deploy checkpoint (loaded zero-copy into SLOT_V46_CHAMP=8).",
    )
    parser.add_argument(
        "--fabledan-weights",
        type=str,
        default="",
        help="Optional path to fabledan_weights.npz for SLOT_FABLEDAN=7.",
    )
    parser.add_argument(
        "--fabledan-source-dir",
        type=str,
        default="",
        help="Optional directory containing fabledan_weights.npz.",
    )
    parser.add_argument(
        "--disable-fabledan",
        action="store_true",
        help="Disable FableDan sparring & evaluation even if weights exist on disk.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(DEFAULT_DATA_DIR),
        help="Directory containing locked room_blind_test_47.jsonl and split manifest.",
    )
    parser.add_argument(
        "--total-games",
        type=int,
        default=None,
        help="Total sparring games to train (default: 120000; 12 with --smoke).",
    )
    parser.add_argument(
        "--games-per-update",
        type=int,
        default=None,
        help="Sparring games collected per PPO update (default: 512; 4 with --smoke).",
    )
    parser.add_argument(
        "--eval-every-games",
        type=int,
        default=None,
        help="Run mirrored H2H/Het/FableDan + Blind-47 eval every N games (default: 20000; 4 with --smoke).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Concurrent environments in C++20 BatchedEnvPool (default: 128; 8 with --smoke).",
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=0,
        help="C++20 BatchedEnvPool worker threads (0 = auto).",
    )
    parser.add_argument(
        "--eval-pairs",
        type=int,
        default=0,
        help="Mirrored CRN pairs per eval matchup (0 = 100 prod / 2 smoke).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: auto, cuda, cuda:0, or cpu.",
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        default="auto",
        help="AMP dtype: auto, bf16, fp16, or fp32.",
    )
    parser.add_argument(
        "--max-action-tokens",
        type=int,
        default=0,
        help="Override PPO micro-batch action-token budget (0 = auto: 32768 on L4 / 8192 on 4GB GPU).",
    )
    parser.add_argument(
        "--max-steps-per-batch",
        type=int,
        default=0,
        help="Override PPO micro-batch max steps (0 = auto: 512 on L4 / 128 on 4GB GPU).",
    )
    parser.add_argument(
        "--save-every-minutes",
        type=float,
        default=12.0,
        help="Periodic latest_trainer_state.pt save & Drive mirror interval in minutes.",
    )
    parser.add_argument("--seed", type=int, default=20261211, help="Global RNG seed.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing latest_trainer_state.pt in --work-dir or --drive-dir.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast end-to-end smoke run verifying rollout, PPO update, eval, and handoff.",
    )
    parser.add_argument(
        "--training-mode",
        type=str,
        choices=("mixed", "dual", "solo"),
        default="mixed",
        help="Scenario mode: legacy mixed, dual (100%% 2v2 fixed twin), or solo (100%% 1v3 wild partner).",
    )
    parser.add_argument("--actor-lr", type=float, default=3.0e-5)
    parser.add_argument("--actor-lr-min", type=float, default=5.0e-6)
    parser.add_argument(
        "--actor-lr-decay-updates",
        type=int,
        default=0,
        help="Optional override for cosine actor LR decay horizon (0 = auto from max_actor_updates/total_games).",
    )
    parser.add_argument("--belief-lr", type=float, default=1.0e-4)
    parser.add_argument("--critic-lr", type=float, default=3.0e-4)
    parser.add_argument("--ppo-epochs", type=int, default=0, help="0 = default (2 smoke / 3 prod).")
    parser.add_argument("--clip-eps", type=float, default=0.20)
    parser.add_argument("--ent-coef", type=float, default=0.0015)
    parser.add_argument("--rollout-temp", type=float, default=0.85)
    parser.add_argument(
        "--hco-avg-temp",
        type=float,
        default=0.70,
        help="Sampling temperature for SLOT_V5_HCO_AVG wild partner (default: 0.70).",
    )
    parser.add_argument(
        "--hco-avg-opp-temp",
        type=float,
        default=0.25,
        help="Sampling temperature when SLOT_V5_HCO_AVG plays as opponent in --solo-opp-pool middle_room (default: 0.25).",
    )
    parser.add_argument(
        "--solo-opp-pool",
        type=str,
        default="default",
        choices=("default", "middle_room"),
        help="Solo opponent pool preset: 'default' (40/30/20/10) or 'middle_room' (25 hco_avg/25 hco_win/25 v46/15 anchor/5 pfsp/5 fabledan).",
    )
    parser.add_argument(
        "--adv-norm-partner-bucket",
        action="store_true",
        help="Zero-parameter Test C: center solo advantages within (partner_bucket, opp_kind) cells with partner_bucket fallback.",
    )
    parser.add_argument("--ref-kl-coef", type=float, default=0.03)
    parser.add_argument("--ref-kl-coef-end", type=float, default=0.015)
    parser.add_argument("--ref-kl-ema-tau", type=float, default=0.0)
    parser.add_argument("--critic-warmup-updates", type=int, default=0, help="0 = default (1 smoke / 4 prod).")
    parser.add_argument("--critic-warmup-min-updates", type=int, default=0, help="0 = default (1 smoke / 2 prod).")
    parser.add_argument("--critic-warmup-target-ev", type=float, default=0.22)
    parser.add_argument(
        "--critic-warmup-strict",
        action="store_true",
        help="Halt cleanly if critic warmup fails to reach target EV or policy path drifts.",
    )
    parser.add_argument(
        "--max-actor-updates",
        type=int,
        default=0,
        help="Optional exact cap on post-warmup Actor updates (0 = disabled, use --total-games).",
    )
    parser.add_argument(
        "--milestone-actor-updates",
        type=str,
        default="5,10,20,40,80",
        help="Comma-separated post-warmup Actor update counts at which to export deploy checkpoints.",
    )
    parser.add_argument(
        "--disable-auto-handoff",
        action="store_true",
        help="Disable legacy 100-pair plateau/WR auto-stop (recommended for dual/solo runs).",
    )
    parser.add_argument(
        "--skip-initial-eval",
        action="store_true",
        help="Skip legacy game-0 internal eval when using standalone eval_acceptance.py.",
    )
    parser.add_argument(
        "--strict-slots",
        action="store_true",
        help="Fail fast if required sparring checkpoints (V4.6, FableDan, HCO for solo) are missing.",
    )
    return parser


def run_ppo_warmstart(args: argparse.Namespace) -> dict[str, Any]:
    """Execute Stage 2A Fast PPO Warmstart training loop and return final summary dict."""
    smoke = bool(args.smoke)
    total_games = (
        int(args.total_games)
        if args.total_games is not None
        else (12 if smoke else 120_000)
    )
    games_per_update = (
        int(args.games_per_update)
        if args.games_per_update is not None
        else (4 if smoke else 512)
    )
    eval_every_games = (
        int(args.eval_every_games)
        if args.eval_every_games is not None
        else (4 if smoke else 20_000)
    )
    num_envs = (
        int(args.num_envs)
        if args.num_envs is not None
        else (8 if smoke else 128)
    )
    num_threads = int(args.num_threads) if int(args.num_threads) > 0 else (2 if smoke else _default_cpp_threads())
    eval_pairs = int(args.eval_pairs) if int(args.eval_pairs) > 0 else (2 if smoke else 100)
    hco_avg_temp = float(getattr(args, "hco_avg_temp", 0.70))
    if not (math.isfinite(hco_avg_temp) and hco_avg_temp >= 0.0):
        raise ValueError(f"--hco-avg-temp must be finite and >= 0.0, got {hco_avg_temp!r}")
    hco_avg_opp_temp = float(getattr(args, "hco_avg_opp_temp", 0.25))
    if not (math.isfinite(hco_avg_opp_temp) and hco_avg_opp_temp >= 0.0):
        raise ValueError(f"--hco-avg-opp-temp must be finite and >= 0.0, got {hco_avg_opp_temp!r}")
    solo_opp_pool = str(getattr(args, "solo_opp_pool", "default")).strip().lower()
    if solo_opp_pool not in ("default", "middle_room"):
        raise ValueError(f"--solo-opp-pool must be 'default' or 'middle_room', got {solo_opp_pool!r}")
    adv_norm_partner_bucket = bool(getattr(args, "adv_norm_partner_bucket", False))

    work_dir = Path(args.work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir).expanduser().resolve() if args.drive_dir else None
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = work_dir / "ppo_metrics.jsonl"
    best_deploy_path = work_dir / "best_deploy.pt"
    probe_path = work_dir / "probe_batch.pt"
    ckpt_dir = work_dir / "checkpoints"
    remote_ckpt_dir = (drive_dir / "checkpoints") if drive_dir is not None else None
    pfsp_dir = work_dir / "pfsp_pool"

    _set_global_seed(int(args.seed))
    device = _resolve_device(str(args.device))
    cpp = native_bridge.require_native_module()

    # 1. Load initial full training DanKSv5Net + frozen ref_model
    model, init_meta = _load_v5_init_model(args.bc_init_ckpt, smoke=smoke, device=device)
    model_cfg = model.config
    bc_deploy_sd = model.deploy_state_dict()

    ref_model = DanKSv5Net(model_cfg, deploy_only=True).to(device)
    ref_model.load_state_dict(bc_deploy_sd, strict=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # 2. Load HCO Winner & HCO Avg sparring slots (strict fail-fast when --strict-slots)
    training_mode = str(getattr(args, "training_mode", "mixed")).strip().lower()
    strict_slots = bool(getattr(args, "strict_slots", False))
    if strict_slots:
        if not args.v46_champ_ckpt or not Path(args.v46_champ_ckpt).expanduser().is_file():
            raise ValueError("--strict-slots requires a valid --v46-champ-ckpt file.")
        if training_mode == "solo":
            if not args.hco_avg_ckpt or not Path(args.hco_avg_ckpt).expanduser().is_file():
                raise ValueError("--strict-slots in solo mode requires --hco-avg-ckpt.")
            if not args.hco_winner_ckpt or not Path(args.hco_winner_ckpt).expanduser().is_file():
                raise ValueError("--strict-slots in solo mode requires --hco-winner-ckpt.")

    hco_winner_sd = (
        _load_v5_deploy_sd(args.hco_winner_ckpt, expected_config=model_cfg)
        if args.hco_winner_ckpt
        else bc_deploy_sd
    )
    hco_avg_sd = (
        _load_v5_deploy_sd(args.hco_avg_ckpt, expected_config=model_cfg)
        if args.hco_avg_ckpt
        else hco_winner_sd
    )

    # 3. Resolve FableDan weights (optional unless --strict-slots and not --disable-fabledan)
    enable_fabledan = False
    fable_weights_resolved = ""
    if not bool(args.disable_fabledan):
        if args.fabledan_weights and Path(args.fabledan_weights).expanduser().is_file():
            fable_weights_resolved = str(Path(args.fabledan_weights).expanduser().resolve())
            enable_fabledan = True
        else:
            try:
                fable_weights_resolved = str(
                    _resolve_default_fabledan_weights(source_dir=args.fabledan_source_dir or "")
                )
                enable_fabledan = True
            except FileNotFoundError:
                enable_fabledan = False
    if strict_slots and (not bool(args.disable_fabledan)) and (not enable_fabledan):
        raise ValueError("--strict-slots could not locate FableDan weights (pass --fabledan-weights or --disable-fabledan).")

    # 4. Resolve VRAM-adaptive PPO micro-batching & build PPOTrainerV5
    tok_budget, step_budget = resolve_ppo_batch_budget(
        device,
        max_action_tokens=(int(args.max_action_tokens) if int(args.max_action_tokens) > 0 else None),
        max_steps_per_batch=(int(args.max_steps_per_batch) if int(args.max_steps_per_batch) > 0 else None),
    )
    eff_ppo_epochs = int(args.ppo_epochs) if int(getattr(args, "ppo_epochs", 0)) > 0 else (2 if smoke else 3)
    eff_warmup = int(args.critic_warmup_updates) if int(getattr(args, "critic_warmup_updates", 0)) > 0 else (1 if smoke else 4)
    eff_warmup_min = int(args.critic_warmup_min_updates) if int(getattr(args, "critic_warmup_min_updates", 0)) > 0 else (1 if smoke else 2)
    eff_warmup_min = min(eff_warmup_min, eff_warmup)
    max_actor_updates = int(getattr(args, "max_actor_updates", 0))
    cli_decay = int(getattr(args, "actor_lr_decay_updates", 0))
    decay_steps = (
        cli_decay
        if cli_decay > 0
        else max(10, max_actor_updates if max_actor_updates > 0 else (total_games // max(1, games_per_update)))
    )

    ppo_cfg = PPOConfigV5(
        actor_lr=float(getattr(args, "actor_lr", 3.0e-5)),
        actor_lr_min=float(getattr(args, "actor_lr_min", 5.0e-6)),
        belief_lr=float(getattr(args, "belief_lr", 1.0e-4)),
        v_pub_lr=2.0e-4,
        critic_lr=float(getattr(args, "critic_lr", 3.0e-4)),
        ppo_epochs=eff_ppo_epochs,
        clip_eps=float(getattr(args, "clip_eps", 0.20)),
        ent_coef=float(getattr(args, "ent_coef", 0.0015)),
        belief_coef=0.25,
        ref_kl_coef=float(getattr(args, "ref_kl_coef", 0.03)),
        ref_kl_coef_end=float(getattr(args, "ref_kl_coef_end", 0.015)),
        ref_kl_fwd_weight=0.25,
        ref_kl_ema_tau=float(getattr(args, "ref_kl_ema_tau", 0.0)),
        logit_l2_coef=1.0e-4,
        rollout_temperature=float(getattr(args, "rollout_temp", 0.85)),
        max_action_tokens=tok_budget,
        max_steps_per_batch=step_budget,
        min_tail_steps=(4 if smoke else 16),
        critic_warmup_updates=eff_warmup,
        critic_warmup_min_updates=eff_warmup_min,
        critic_warmup_target_ev=float(getattr(args, "critic_warmup_target_ev", 0.22)),
        critic_warmup_strict=bool(getattr(args, "critic_warmup_strict", False)),
        actor_lr_warmup_updates=(1 if smoke else 3),
        actor_lr_decay_updates=decay_steps,
        use_amp=(str(args.amp_dtype).strip().lower() not in ("fp32", "float32") and device.type == "cuda"),
        amp_dtype=str(args.amp_dtype),
        detach_v_pub=True,
        minibatch_seed=int(args.seed),
    )

    ckpt_mgr = AtomicCheckpointManager(
        ckpt_dir,
        remote_dir=remote_ckpt_dir,
        min_delta=0.0,
    )
    watchdog = TrainingWatchdog(
        WatchdogConfig(
            critic_warmup_updates=ppo_cfg.critic_warmup_updates,
            max_wr_drawdown=0.06,
            wr_drawdown_patience=2,
            max_plateau_evals=10,
            min_change_rate=(0.0 if training_mode in ("dual", "solo") else 0.005),
            max_change_rate=0.55,
            action_spike_patience=2,
        )
    )
    trainer = PPOTrainerV5(
        model,
        ppo_cfg,
        device=device,
        watchdog=watchdog,
        checkpoint_manager=ckpt_mgr,
        ref_model=ref_model,
    )

    # 5. PFSP pool & Mode Scheduler
    pfsp_pool = PFSPPoolV5(
        model_config=model_cfg,
        pool_dir=pfsp_dir,
        max_pool_size=12,
    )
    mode_scheduler = EpisodeModeScheduler(
        target_wild_grad_ratio=0.45,
        seed=int(args.seed) + 13,
    )
    sched_rng = np.random.default_rng(int(args.seed) + 37)

    # 6. Build 9-slot GPUBatchRunnerV5 (in dual/solo, SLOT_PFSP_0 holds the permanent frozen anchor!)
    frozen_anchor_slot: int | None = SLOT_PFSP_0 if training_mode in ("dual", "solo") else None
    initial_slots: dict[int, Any] = {
        SLOT_V5_CURRENT: model,
        SLOT_V5_HCO_AVG: hco_avg_sd,
        SLOT_V5_HCO_WINNER: hco_winner_sd,
    }
    if frozen_anchor_slot is not None:
        initial_slots[frozen_anchor_slot] = bc_deploy_sd
    runner = GPUBatchRunnerV5(
        model_config=model_cfg,
        initial_v5_slots=initial_slots,
        device=device,
        max_batch=max(num_envs, 256),
        max_actions_per_batch=65536,
        enable_fabledan=enable_fabledan,
        fabledan_weights_path=fable_weights_resolved,
        fabledan_source_dir=args.fabledan_source_dir or "",
        v46_champ_ckpt=args.v46_champ_ckpt,
        amp_dtype=str(args.amp_dtype),
        seed=int(args.seed) + 101,
    )

    # 7. Locked Blind-47 path & fixed reference probe batch
    data_dir = Path(args.data_dir).expanduser()
    blind47_path = data_dir / "room_blind_test_47.jsonl"
    if not blind47_path.is_file():
        blind47_path = None  # type: ignore[assignment]
    manifest_cand = data_dir / "split_manifest_v1.json"
    manifest_path = manifest_cand if manifest_cand.is_file() else DEFAULT_MANIFEST_PATH

    probe_batch = build_or_load_reference_probe(
        probe_path,
        drive_dir=drive_dir,
        probe_size=(32 if smoke else 256),
        seed=int(args.seed),
    )

    # 8. State counters & optional --resume restoration
    games_completed: int = 0
    next_episode_id: int = 1
    eval_count: int = 0
    next_eval_games: int = eval_every_games
    best_composite: float | None = None
    plateau_anchor: float | None = None
    plateau_streak: int = 0
    stop_reason: str = "completed_total_games"
    last_eval_metrics: dict[str, Any] = {}
    resumed_from_ckpt: bool = False

    if bool(args.resume):
        latest_found = ckpt_mgr._resolve_existing_file(
            ckpt_mgr.LATEST_FILENAME, fallback_to_remote=True
        )
        if latest_found is not None:
            info = trainer.load_latest(restore_rng=True, strict=True, fallback_to_remote=True)
            user_extra = info.get("user_extra_state") or {}
            games_completed = int(user_extra.get("games_completed", 0))
            next_episode_id = int(user_extra.get("next_episode_id", games_completed + 1))
            eval_count = int(user_extra.get("eval_count", 0))
            next_eval_games = int(
                user_extra.get("next_eval_games", games_completed + eval_every_games)
            )
            best_composite = user_extra.get("best_composite")
            plateau_anchor = user_extra.get("plateau_anchor")
            plateau_streak = int(user_extra.get("plateau_streak", 0))
            if isinstance(user_extra.get("pfsp_pool"), Mapping):
                pfsp_pool.load_state_dict(user_extra["pfsp_pool"])
            if isinstance(user_extra.get("mode_scheduler"), Mapping):
                mode_scheduler.load_state_dict(user_extra["mode_scheduler"])
            if isinstance(user_extra.get("sched_rng_state"), Mapping):
                sched_rng.bit_generator.state = dict(user_extra["sched_rng_state"])
            runner.update_slot_weights(SLOT_V5_CURRENT, trainer.model)
            resumed_from_ckpt = True
            print(
                f"[STAGE2A] Resumed from {latest_found}: update_step={trainer.update_step}, "
                f"games_completed={games_completed}/{total_games}, eval_count={eval_count}",
                flush=True,
            )

    if len(pfsp_pool) == 0:
        pfsp_pool.add_snapshot(
            bc_deploy_sd, step=0, entry_id="pfsp_anchor_bc", pinned=True
        )
        if args.hco_winner_ckpt:
            pfsp_pool.add_snapshot(
                hco_winner_sd, step=0, entry_id="pfsp_anchor_hco_winner", pinned=True
            )

    def _pack_extra_state() -> dict[str, Any]:
        return {
            "games_completed": int(games_completed),
            "next_episode_id": int(next_episode_id),
            "eval_count": int(eval_count),
            "next_eval_games": int(next_eval_games),
            "best_composite": best_composite,
            "plateau_anchor": plateau_anchor,
            "plateau_streak": int(plateau_streak),
            "pfsp_pool": pfsp_pool.state_dict(),
            "mode_scheduler": mode_scheduler.state_dict(),
            "sched_rng_state": sched_rng.bit_generator.state,
            "smoke": smoke,
        }

    def _refresh_pfsp_slots(update_idx: int) -> list[tuple[int, PFSPEntryV5]]:
        if frozen_anchor_slot is not None:
            chosen = pfsp_pool.sample_distinct_entries(3, sched_rng, current_update=update_idx)
            slot_base = SLOT_PFSP_0 + 1
        else:
            chosen = pfsp_pool.sample_distinct_entries(4, sched_rng, current_update=update_idx)
            slot_base = SLOT_PFSP_0
        active: list[tuple[int, PFSPEntryV5]] = []
        for idx, entry in enumerate(chosen):
            slot_id = slot_base + idx
            sd = pfsp_pool.get_deploy_state_dict(entry.entry_id)
            runner.update_slot_weights(slot_id, sd)
            active.append((slot_id, entry))
        return active

    # Startup C++ first-player balance verification + immutable manifest.json
    fp_verify_n = 512 if (not smoke) else max(4, games_per_update)
    verify_specs, _ = build_sparring_episode_specs(
        num_games=fp_verify_n,
        start_episode_id=1,
        rng=np.random.default_rng(int(args.seed) + 999),
        mode_scheduler=EpisodeModeScheduler(target_wild_grad_ratio=0.45, seed=int(args.seed) + 998),
        active_pfsp=_refresh_pfsp_slots(0),
        has_v46=runner.has_v46_champ,
        has_fabledan=runner.has_fabledan,
        v5_current_temp=ppo_cfg.rollout_temperature,
        hco_avg_temp=hco_avg_temp,
        hco_avg_opp_temp=hco_avg_opp_temp,
        training_mode=training_mode,
        solo_opp_pool=solo_opp_pool,
        frozen_anchor_slot=frozen_anchor_slot,
    )
    fp_counts = Counter()
    mask_counts = Counter()
    chk_tbl = cpp.FastTable(512)
    for sp in verify_specs:
        chk_tbl.reset_seeded(int(sp["seed"]), int(sp["level_opt"]), int(sp["fp_opt"]), int(sp["seat_shift"]))
        fp_counts[int(chk_tbl.first_player)] += 1
        mask_counts[int(sp["record_seat_mask"])] += 1
    if fp_verify_n % 4 == 0:
        expected_fp = fp_verify_n // 4
        if any(fp_counts.get(s, 0) != expected_fp for s in range(4)):
            raise RuntimeError(f"First-player balance check failed: {dict(fp_counts)} != {expected_fp}/seat")

    milestone_actor_set = {
        int(tok.strip())
        for tok in str(getattr(args, "milestone_actor_updates", "")).split(",")
        if tok.strip().isdigit() and int(tok.strip()) > 0
    }
    manifest_payload = {
        "timestamp_utc": _utc_now_iso(),
        "training_mode": training_mode,
        "seed": int(args.seed),
        "total_games": total_games,
        "max_actor_updates": max_actor_updates,
        "games_per_update": games_per_update,
        "eval_every_games": eval_every_games,
        "num_envs": num_envs,
        "num_threads": num_threads,
        "amp_dtype": str(runner.amp_dtype),
        "strict_slots": strict_slots,
        "disable_auto_handoff": bool(getattr(args, "disable_auto_handoff", False)),
        "skip_initial_eval": bool(getattr(args, "skip_initial_eval", False)),
        "weights_sha256": {
            "bc_init_ckpt": _file_sha256(args.bc_init_ckpt),
            "v46_champ_ckpt": _file_sha256(args.v46_champ_ckpt),
            "hco_avg_ckpt": _file_sha256(args.hco_avg_ckpt),
            "hco_winner_ckpt": _file_sha256(args.hco_winner_ckpt),
            "fabledan_weights": _file_sha256(fable_weights_resolved),
        },
        "policy_path_fingerprint_init": trainer.policy_path_fingerprint(),
        "frozen_anchor_slot": frozen_anchor_slot,
        "hco_avg_temp": hco_avg_temp,
        "hco_avg_opp_temp": hco_avg_opp_temp,
        "solo_opp_pool": solo_opp_pool,
        "adv_norm_partner_bucket": adv_norm_partner_bucket,
        "ppo_config": ppo_cfg.to_dict() if hasattr(ppo_cfg, "to_dict") else vars(ppo_cfg),
        "verified_first_player_counts": {str(k): int(v) for k, v in sorted(fp_counts.items())},
        "verified_record_mask_counts": {str(k): int(v) for k, v in sorted(mask_counts.items())},
        "milestone_actor_updates": sorted(milestone_actor_set),
    }
    _atomic_save_json(work_dir / "manifest.json", _sanitize_json(manifest_payload))

    print(
        f"[STAGE2A] Starting DanKS v5.0 PPO ({training_mode}): device={device}, "
        f"amp={runner.amp_dtype}, v46_champ={runner.has_v46_champ}, fabledan={runner.has_fabledan}, "
        f"total_games={total_games}, max_actor_updates={max_actor_updates}, games_per_update={games_per_update}, "
        f"lr={ppo_cfg.actor_lr:.1e}, temp={ppo_cfg.rollout_temperature:.2f}, hco_avg_temp={hco_avg_temp:.2f}, "
        f"opp_pool={solo_opp_pool}(hco_opp_t={hco_avg_opp_temp:.2f}), adv_pb={adv_norm_partner_bucket}, kl={ppo_cfg.ref_kl_coef:.3f}, "
        f"ema={ppo_cfg.ref_kl_ema_tau:.4f}, warmup={ppo_cfg.critic_warmup_min_updates}..{ppo_cfg.critic_warmup_updates}"
        f"(strict={ppo_cfg.critic_warmup_strict}, target={ppo_cfg.critic_warmup_target_ev:.2f}), "
        f"fp_check={dict(sorted(fp_counts.items()))}",
        flush=True,
    )

    last_save_time = time.monotonic()
    save_interval_s = max(5.0, float(args.save_every_minutes) * 60.0)

    try:
        # Initial baseline eval at game 0 (only on fresh run and not --skip-initial-eval)
        if not resumed_from_ckpt:
            trainer.seed_initial_probe_argmax(probe_batch, anchor_model=ref_model)
        if (not resumed_from_ckpt) and (not bool(getattr(args, "skip_initial_eval", False))):
            base_eval = run_stage2a_eval(
                runner=runner,
                trainer=trainer,
                device=device,
                amp_dtype=str(args.amp_dtype),
                eval_pairs=eval_pairs,
                eval_seed_base=EVAL_BASE_SEED,
                blind47_path=blind47_path,
                manifest_path=manifest_path,
                smoke=smoke,
            )
            last_eval_metrics = base_eval
            base_comp = float(base_eval["composite"])
            best_composite = base_comp
            plateau_anchor = base_comp
            plateau_streak = 0
            eval_dec = trainer.on_eval(
                base_comp,
                eval_metrics=base_eval,
                probe_batch=probe_batch,
                sync_remote=True,
            )
            if eval_dec.metrics.get("saved_best") or not best_deploy_path.is_file():
                trainer.model.export_deploy_checkpoint(
                    best_deploy_path,
                    metadata={"step": 0, "games": 0, "composite": base_comp, **base_eval},
                )
                _sync_if_drive(best_deploy_path, drive_dir, "best_deploy.pt")

            _append_jsonl(
                metrics_path,
                {
                    "event": "eval",
                    "timestamp_utc": _utc_now_iso(),
                    "eval_idx": 0,
                    "update_step": trainer.update_step,
                    "games_completed": games_completed,
                    "watchdog_action": eval_dec.action,
                    "watchdog_triggers": list(eval_dec.triggers),
                    "saved_best": bool(eval_dec.metrics.get("saved_best", False)),
                    **base_eval,
                },
            )
            _sync_if_drive(metrics_path, drive_dir, "ppo_metrics.jsonl")
            print(
                f"[EVAL 0 @ 0g] comp={base_comp:.4f} h2h_wr={base_eval['h2h_wr']:.3f} "
                f"(ev={base_eval['h2h_bean_ev']:+.2f}) het_wr={base_eval['het_wr']:.3f} "
                f"fb_wr={base_eval['fabledan_wr']} mc_nll={base_eval['mc_nll']} "
                f"eb={base_eval['early_bomb']:.3f} fl_str={base_eval['free_straight']:.3f}",
                flush=True,
            )

        with cpp.BatchedEnvPool(
            num_envs=num_envs,
            num_threads=num_threads,
            max_actions_per_batch=65536,
            max_steps_per_game=512,
        ) as pool:
            while games_completed < total_games:
                batch_games = min(games_per_update, total_games - games_completed)
                runner.update_slot_weights(SLOT_V5_CURRENT, trainer.model)
                active_pfsp = _refresh_pfsp_slots(trainer.update_step + 1)

                specs, pfsp_idx_to_eid = build_sparring_episode_specs(
                    num_games=batch_games,
                    start_episode_id=next_episode_id,
                    rng=sched_rng,
                    mode_scheduler=mode_scheduler,
                    active_pfsp=active_pfsp,
                    has_v46=runner.has_v46_champ,
                    has_fabledan=runner.has_fabledan,
                    v5_current_temp=ppo_cfg.rollout_temperature,
                    hco_avg_temp=hco_avg_temp,
                    hco_avg_opp_temp=hco_avg_opp_temp,
                    training_mode=training_mode,
                    solo_opp_pool=solo_opp_pool,
                    frozen_anchor_slot=frozen_anchor_slot,
                )

                adv_group_map: dict[int, int] | None = None
                adv_fallback_map: dict[int, int] | None = None
                if adv_norm_partner_bucket and training_mode == "solo":
                    adv_group_map = {}
                    adv_fallback_map = {}
                    for sp in specs:
                        ep_id_k = int(sp["episode_id"])
                        p_slot = int(sp["seat_slot_id"][2])
                        o_slot = int(sp["seat_slot_id"][1])
                        if p_slot == SLOT_V5_HCO_AVG:
                            pb = 0
                        elif p_slot == SLOT_V5_HCO_WINNER:
                            pb = 1
                        elif p_slot == SLOT_V46_CHAMP:
                            pb = 2
                        elif frozen_anchor_slot is not None and p_slot == int(frozen_anchor_slot):
                            pb = 3
                        else:
                            pb = 4
                        if o_slot == SLOT_V5_HCO_AVG:
                            ok = 0
                        elif o_slot == SLOT_V5_HCO_WINNER:
                            ok = 1
                        elif o_slot == SLOT_V46_CHAMP:
                            ok = 2
                        elif frozen_anchor_slot is not None and o_slot == int(frozen_anchor_slot):
                            ok = 3
                        elif o_slot == SLOT_FABLEDAN:
                            ok = 5
                        else:
                            ok = 4  # PFSP dynamic slot
                        adv_group_map[ep_id_k] = pb * 6 + ok
                        adv_fallback_map[ep_id_k] = pb

                t_col0 = time.perf_counter()
                col = runner.collect_rollout_batch(
                    pool,
                    specs,
                    oracle_model=trainer.model,
                    oracle_batch_size=512,
                    compute_gae=True,
                    gamma=ppo_cfg.gamma,
                    gae_lambda=ppo_cfg.gae_lambda,
                    normalize_adv=True,
                    normalize_adv_by_regime=ppo_cfg.normalize_adv_by_regime,
                    min_regime_bucket_size=ppo_cfg.min_regime_bucket_size,
                    adv_group_by_episode=adv_group_map,
                    adv_fallback_group_by_episode=adv_fallback_map,
                    min_batch=min(64, max(1, num_envs // 2)),
                    max_wait_us=300,
                )
                collect_s = time.perf_counter() - t_col0

                summaries = col["summaries"]
                buf: CSRRolloutBuffer = col["buffer"]
                games_completed += len(summaries)
                next_episode_id += batch_games

                # Update PFSP EMA win rates & compute live sparring telemetry
                v46_wins = 0
                v46_games = 0
                for sm in summaries:
                    won = 1.0 if int(sm["winner_team"]) == 0 else 0.0
                    p_idx = int(sm["pfsp_entry_idx"])
                    if p_idx >= 0 and p_idx in pfsp_idx_to_eid:
                        pfsp_pool.update_win_rate(pfsp_idx_to_eid[p_idx], won)
                    if int(sm["opponent_bucket"]) == OPP_BUCKET_V46_CHAMP:
                        v46_games += 1
                        if won > 0.5:
                            v46_wins += 1

                t_upd0 = time.perf_counter()
                upd = trainer.update(buf, probe_batch=probe_batch, recompute_gae=False)
                update_s = time.perf_counter() - t_upd0

                buf.clear()
                del buf

                vram_alloc_mb = (
                    round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
                    if device.type == "cuda"
                    else 0.0
                )
                vram_res_mb = (
                    round(torch.cuda.max_memory_reserved(device) / (1024**2), 1)
                    if device.type == "cuda"
                    else 0.0
                )
                total_step_wall_s = collect_s + update_s
                upd_record: dict[str, Any] = {
                    "event": "update",
                    "timestamp_utc": _utc_now_iso(),
                    "update_step": upd.update_step,
                    "actor_updates_since_unfreeze": int(trainer.actor_updates_since_unfreeze),
                    "games_completed": games_completed,
                    "batch_games": len(summaries),
                    "collect_s": round(collect_s, 3),
                    "update_s": round(update_s, 3),
                    "wall_s": round(total_step_wall_s, 3),
                    "games_per_sec": round(len(summaries) / max(1e-6, collect_s), 2),
                    "eff_games_per_sec": round(len(summaries) / max(1e-6, total_step_wall_s), 2),
                    "vram_alloc_mb": vram_alloc_mb,
                    "vram_res_mb": vram_res_mb,
                    "rollout_v46_wr": (float(v46_wins) / float(v46_games) if v46_games > 0 else None),
                    "rollout_v46_games": v46_games,
                    **upd.to_dict(),
                }
                _append_jsonl(metrics_path, upd_record)
                print(
                    f"[UPD {upd.update_step:04d} au={trainer.actor_updates_since_unfreeze:03d} @ {games_completed}/{total_games}g] "
                    f"warm={upd.in_critic_warmup} pol={upd.policy_loss:+.4f} "
                    f"crit={upd.critic_loss:.4f} (ev={upd.oracle_ev:.3f}, pre_mc={upd.oracle_ev_pre_mc:.3f}) "
                    f"bel={upd.belief_loss:.4f} akl={upd.approx_kl:.4f} rkl={upd.ref_kl:.4f} ent={upd.norm_entropy:.3f} "
                    f"wall={total_step_wall_s:.1f}s ({upd_record['eff_games_per_sec']:.1f}g/s) "
                    f"vram={vram_alloc_mb:.0f}/{vram_res_mb:.0f}MB wd={upd.watchdog_decision.action}",
                    flush=True,
                )

                if (not upd.in_critic_warmup) and (trainer.actor_updates_since_unfreeze in milestone_actor_set):
                    ms_dir = work_dir / "milestones"
                    ms_dir.mkdir(parents=True, exist_ok=True)
                    ms_path = ms_dir / f"deploy_actor_u{trainer.actor_updates_since_unfreeze:04d}.pt"
                    trainer.model.export_deploy_checkpoint(
                        ms_path,
                        metadata={
                            "training_mode": training_mode,
                            "update_step": upd.update_step,
                            "actor_updates_since_unfreeze": int(trainer.actor_updates_since_unfreeze),
                            "games_completed": games_completed,
                            "oracle_ev_pre_mc": float(upd.oracle_ev_pre_mc),
                            "approx_kl": float(upd.approx_kl),
                            "ref_kl": float(upd.ref_kl),
                            "norm_entropy": float(upd.norm_entropy),
                        },
                    )
                    print(f"[MILESTONE] Saved {ms_path}", flush=True)

                if (not upd.is_finite) or upd.watchdog_decision.action == "halt":
                    stop_reason = (
                        f"watchdog_update_halt:{upd.non_finite_reason or ','.join(upd.watchdog_decision.triggers)}"
                    )
                    trainer.save_latest(extra_state=_pack_extra_state(), sync_remote=True)
                    _sync_if_drive(metrics_path, drive_dir, "ppo_metrics.jsonl")
                    break

                if max_actor_updates > 0 and (not trainer.in_critic_warmup) and trainer.actor_updates_since_unfreeze >= max_actor_updates:
                    stop_reason = f"reached_max_actor_updates:{max_actor_updates}"
                    trainer.save_latest(extra_state=_pack_extra_state(), sync_remote=True)
                    _sync_if_drive(metrics_path, drive_dir, "ppo_metrics.jsonl")
                    break

                # Periodic evaluation & auto-handoff check
                if games_completed >= next_eval_games or games_completed >= total_games:
                    eval_count += 1
                    while next_eval_games <= games_completed:
                        next_eval_games += eval_every_games

                    ev_metrics = run_stage2a_eval(
                        runner=runner,
                        trainer=trainer,
                        device=device,
                        amp_dtype=str(args.amp_dtype),
                        eval_pairs=eval_pairs,
                        eval_seed_base=EVAL_BASE_SEED,
                        blind47_path=blind47_path,
                        manifest_path=manifest_path,
                        smoke=smoke,
                    )
                    last_eval_metrics = ev_metrics
                    comp = float(ev_metrics["composite"])

                    eval_dec = trainer.on_eval(
                        comp,
                        eval_metrics=ev_metrics,
                        probe_batch=probe_batch,
                        sync_remote=True,
                    )
                    saved_best = bool(eval_dec.metrics.get("saved_best", False))
                    if saved_best:
                        best_composite = comp
                        trainer.model.export_deploy_checkpoint(
                            best_deploy_path,
                            metadata={
                                "step": trainer.update_step,
                                "games": games_completed,
                                "composite": comp,
                                **ev_metrics,
                            },
                        )
                        _sync_if_drive(best_deploy_path, drive_dir, "best_deploy.pt")

                    if eval_dec.action == "rollback_and_reduce_lr":
                        runner.update_slot_weights(SLOT_V5_CURRENT, trainer.model)
                    elif not is_blocking_eval_decision(eval_dec):
                        pfsp_pool.add_snapshot(
                            trainer.model,
                            step=trainer.update_step,
                            pinned=False,
                            metadata={"games": games_completed, "composite": comp},
                        )

                    handoff_chk = evaluate_handoff_and_guards(
                        games_completed=games_completed,
                        composite=comp,
                        h2h_v46_wr=ev_metrics["h2h_v46_wr"],
                        blind_nll=ev_metrics["mc_nll"],
                        fabledan_wr=ev_metrics["fabledan_wr"],
                        plateau_anchor=plateau_anchor,
                        plateau_streak=plateau_streak,
                        smoke=smoke,
                    )
                    plateau_anchor = handoff_chk["plateau_anchor"]
                    plateau_streak = int(handoff_chk["plateau_streak"])

                    _append_jsonl(
                        metrics_path,
                        {
                            "event": "eval",
                            "timestamp_utc": _utc_now_iso(),
                            "eval_idx": eval_count,
                            "update_step": trainer.update_step,
                            "games_completed": games_completed,
                            "watchdog_action": eval_dec.action,
                            "watchdog_triggers": list(eval_dec.triggers),
                            "saved_best": saved_best,
                            **handoff_chk,
                            **ev_metrics,
                        },
                    )
                    trainer.save_latest(extra_state=_pack_extra_state(), sync_remote=True)
                    _sync_if_drive(metrics_path, drive_dir, "ppo_metrics.jsonl")
                    last_save_time = time.monotonic()

                    print(
                        f"[EVAL {eval_count} @ {games_completed}g] comp={comp:.4f} "
                        f"(best={best_composite}) h2h_wr={ev_metrics['h2h_wr']:.3f} "
                        f"(ev={ev_metrics['h2h_bean_ev']:+.2f}) het_wr={ev_metrics['het_wr']:.3f} "
                        f"fb_wr={ev_metrics['fabledan_wr']} mc_nll={ev_metrics['mc_nll']} "
                        f"eb={ev_metrics['early_bomb']:.3f} fl_str={ev_metrics['free_straight']:.3f} "
                        f"plateau={plateau_streak}/2 wd={eval_dec.action}",
                        flush=True,
                    )

                    if eval_dec.action == "halt":
                        stop_reason = f"watchdog_eval_halt:{','.join(eval_dec.triggers)}"
                        break
                    if (not bool(getattr(args, "disable_auto_handoff", False))) and handoff_chk["should_stop"]:
                        stop_reason = str(handoff_chk["stop_reason"])
                        break

                elif (time.monotonic() - last_save_time) >= save_interval_s:
                    trainer.save_latest(extra_state=_pack_extra_state(), sync_remote=True)
                    _sync_if_drive(metrics_path, drive_dir, "ppo_metrics.jsonl")
                    last_save_time = time.monotonic()

                if device.type == "cuda":
                    gc.collect()

        # Final atomic save + handoff export
        trainer.save_latest(extra_state=_pack_extra_state(), sync_remote=True)
        handoff_path = _export_handoff_deploy(
            work_dir=work_dir,
            drive_dir=drive_dir,
            ckpt_mgr=ckpt_mgr,
            model=trainer.model,
            metadata={
                "stage": "stage2a_ppo_warmstart_v50",
                "stop_reason": stop_reason,
                "games_completed": games_completed,
                "update_step": trainer.update_step,
                "best_composite": best_composite,
                "smoke": smoke,
                "init_meta": init_meta,
            },
        )
        summary = {
            "timestamp_utc": _utc_now_iso(),
            "schema_version": SCHEMA_VERSION,
            "stop_reason": stop_reason,
            "smoke": smoke,
            "resumed": resumed_from_ckpt,
            "games_completed": games_completed,
            "update_step": trainer.update_step,
            "eval_count": eval_count,
            "best_composite": best_composite,
            "last_eval": last_eval_metrics,
            "best_deploy_path": str(best_deploy_path),
            "handoff_deploy_path": str(handoff_path),
            "metrics_path": str(metrics_path),
            "runner_stats": runner.get_stats(),
        }
        _atomic_save_json(work_dir / "handoff_summary.json", _sanitize_json(summary))
        _sync_if_drive(work_dir / "handoff_summary.json", drive_dir, "handoff_summary.json")
        _sync_if_drive(metrics_path, drive_dir, "ppo_metrics.jsonl")
        print(
            f"[STAGE2A] Finished ({stop_reason}): games={games_completed}, "
            f"updates={trainer.update_step}, handoff={handoff_path}",
            flush=True,
        )
        return summary
    finally:
        runner.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_ppo_warmstart(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
