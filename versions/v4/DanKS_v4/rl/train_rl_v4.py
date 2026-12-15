"""Unified resumable Colab L4 & local-smoke RL driver for DanKS v4.

Presets:
  - ``smoke_local``          : tiny 12-game / 2-update CPU smoke test (< 15s)
  - ``phase25_l4_50k``       : Phase 2.5 Colab L4 50,000-game RL validation run
  - ``phase3_l4_500k``       : Phase 3 Colab L4 500,000-game production run
  - ``phase3_l4_1m``         : Phase 3 Colab L4 1,000,000-game extended production run
  - ``phase3_l4_v2_500k``    : Phase 3 v2 Colab L4 500,000-game large-batch conservative RL run
  - ``phase3_l4_gen2_500k``  : Phase 3 Gen 2 Colab L4 500,000-game iterative self-play RL run
  - ``phase3_l4_gen2b_500k`` : Phase 3 Gen 2b Colab L4 500,000-game calibrated self-play RL run
  - ``phase3_l4_v45_500k``          : Phase 3 v4.5-Full (~9M pure-neural + Schema v2) Colab L4 500,000-game RL run
  - ``phase3_l4_v45_style_aggro``   : Phase 3 v4.5-League 30k-game aggro style-bot specialist
  - ``phase3_l4_v45_style_control`` : Phase 3 v4.5-League 30k-game control style-bot specialist
  - ``phase3_l4_v45_style_exploiter``: Phase 3 v4.5-League 30k-game pure self-play exploiter specialist
  - ``phase3_l4_v45_league_500k``   : Phase 3 v4.5-League 500k-game PSRO + FCP + sliding-EMA anchor main agent

Key Guarantees:
  1. ZERO ``NewRet`` / ZERO ``versions/v3`` imports anywhere on the training or online eval path.
  2. Fixed reference ``probe_batch.pt`` saved alongside checkpoints so ``action_change_rate``
     is 100% consistent across Colab disconnects and ``--resume`` restarts.
  3. Periodic Tier-1 fast online eval -> ``trainer.on_eval(...)`` -> protected ``best_model.pt``
     + stripped ``best_deploy.pt`` export + ``PFSPPool`` update.
  4. Immediate Watchdog ``halt`` handling (saves diagnostics & exits cleanly; zero wasted CU)
     and ``rollback_and_reduce_lr`` hot-reload into rollout workers.
  5. Time-based atomic ``save_latest()`` + Google Drive mirror sync every ``save_every_minutes``
     (default 12 min), plus structured ``rl_metrics.jsonl`` telemetry.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import time
from typing import Any, Literal

# Ensure DanKS_v4 and guandan are importable when run directly as a script.
_THIS_FILE = Path(__file__).resolve()
_V4_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4] if len(_THIS_FILE.parents) > 4 else _V4_ROOT
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import Tensor  # noqa: E402

from DanKS_v4.core import native_bridge  # noqa: E402
from DanKS_v4.core.schema import ACTION_DIM, HISTORY_DIM, HISTORY_LEN, STATE_DIM  # noqa: E402
from DanKS_v4.data.canary_9_cases import DEFAULT_OUT_PATH as DEFAULT_CANARY_PATH  # noqa: E402
from DanKS_v4.model.network import (  # noqa: E402
    DanKSv4Net,
    ModelConfig,
    load_deploy_checkpoint,
)
from DanKS_v4.rl.env_v4 import ALL_LEVELS, V4GuandanEnv  # noqa: E402
from DanKS_v4.rl.eval_arena import EVAL_BASE_SEED, run_tier1_online_eval  # noqa: E402
from DanKS_v4.rl.ppo_trainer import CSRVariableLengthPPOTrainer, PPOConfig  # noqa: E402
from DanKS_v4.rl.rollout_collector import (  # noqa: E402
    PFSPPool,
    RolloutCollector,
    RolloutConfig,
    VALID_STYLE_PROFILES,
    extract_deploy_state_dict,
)
from DanKS_v4.rl.watchdog import (  # noqa: E402
    AtomicCheckpointManager,
    TrainingWatchdog,
    WatchdogConfig,
    _atomic_save_json,
    _atomic_save_torch,
    _atomic_sync_file,
    is_blocking_eval_decision,
)


# ---------------------------------------------------------------------------
# Driver Configuration & Presets
# ---------------------------------------------------------------------------


@dataclass
class RLTrainConfig:
    """Complete serializable configuration for the unified v4 RL training driver."""

    preset: Literal[
        "smoke_local",
        "phase25_l4_50k",
        "phase3_l4_500k",
        "phase3_l4_1m",
        "phase3_l4_v2_500k",
        "phase3_l4_gen2_500k",
        "phase3_l4_gen2b_500k",
        "phase3_l4_v45_500k",
        "phase3_l4_v45_style_aggro",
        "phase3_l4_v45_style_control",
        "phase3_l4_v45_style_exploiter",
        "phase3_l4_v45_league_500k",
    ] = "phase25_l4_50k"
    work_dir: str = "runs/v4_rl"
    drive_dir: str | None = None
    bc_init: str | None = None
    ref_anchor: str | None = None
    hco_avg: str | None = None
    hco_winner: str | None = None
    baseline: str | None = None

    # Training scale & cadence
    target_games: int = 50_000
    games_per_update: int = 256
    eval_every_games: int = 10_000
    eval_pairs: int = 120
    milestone_every_games: int = 10_000
    save_every_minutes: float = 12.0

    # Rollout backend & worker topology
    backend: Literal["cpp_envpool", "shm_gpu", "cpu_workers"] = "cpp_envpool"
    num_workers: int = 16
    envs_per_worker: int = 1
    max_shm_n: int = 2048
    max_batch_wait_ms: float = 1.5
    device: str = "auto"
    cpp_num_threads: int | None = None
    skip_native_parity_guard: bool = False

    # Opponent mix, rollout temperatures & PFSP
    target_wild_grad_ratio: float = 0.45
    fabledan_vaccine_prob: float = 0.20
    fabledan_weights_path: str = ""
    fabledan_source_dir: str = ""
    v4_current_temperature: float = 0.80
    hco_avg_temperature: float = 0.70
    hco_winner_temperature: float = 0.25
    pfsp_opp_temperature: float = 0.0
    fabledan_temperature: float = 0.08
    pfsp_max_pool_size: int = 12
    pfsp_server_slots: int = 4
    pfsp_ema_alpha: float = 0.03
    pfsp_admit_max_drop: float = 0.03
    pfsp_snapshot_every_games: int | None = None
    seed_pfsp_with_bc: bool = True
    seed_pfsp_with_hco_winner: bool = True

    # PSRO Style-League & FCP Diverse Partner Pool
    style_profile: str = "balanced"
    league_opponents: tuple[str, ...] = ()
    league_partners: tuple[str, ...] = ()
    league_partner_prob: float = 0.50
    league_partner_temperature: float = 0.35

    # PPO hyperparameters & BC->PPO trust-region regularization
    actor_lr: float = 4.0e-5
    actor_lr_min: float | None = 1.0e-5
    actor_lr_decay_updates: int = 200
    v_pub_lr: float = 2.0e-4
    critic_lr: float = 2.0e-4
    weight_decay: float = 1e-4
    critic_weight_decay: float = 1e-3
    ppo_epochs: int = 4
    clip_eps: float = 0.2
    ent_coef: float = 0.0015
    belief_coef: float = 0.15
    v_pub_coef: float = 0.5
    critic_coef: float = 1.0
    target_kl: float | None = 0.015
    ref_kl_coef: float = 0.025
    ref_kl_coef_end: float | None = 0.015
    ref_kl_fwd_weight: float = 0.20
    ref_kl_decay_updates: int = 200
    ref_kl_ema_tau: float = 0.0
    logit_l2_coef: float = 1e-4
    max_action_tokens: int = 32768
    max_steps_per_minibatch: int = 1024
    critic_warmup_updates: int = 12
    critic_warmup_min_updates: int = 6
    critic_warmup_target_ev: float = 0.22
    critic_warmup_use_oos_mc: bool = True
    critic_warmup_games_per_update: int | None = None
    actor_lr_warmup_updates: int = 5
    normalize_adv_by_regime: bool = True
    use_amp: bool = True
    amp_dtype: str = "auto"
    cpp_rollout_amp_dtype: str = "fp32"
    eval_amp_dtype: str = "fp32"

    # Watchdog thresholds
    max_wr_drawdown: float = 0.06
    wr_drawdown_patience: int = 2
    max_plateau_evals: int = 10
    max_change_rate: float = 0.55
    action_spike_patience: int = 2
    max_cumulative_change_rate: float = 0.50

    # Evaluation & probe controls
    eval_at_step_zero: bool = True
    eval_workers: int = 4
    eval_use_shm: bool = False
    eval_fabledan: bool = True
    eval_canary: bool = True
    eval_blind: bool = True
    canary_path: str = str(DEFAULT_CANARY_PATH)
    blind_path: str = ""
    manifest_path: str = ""
    fixed_probe_seed: int = 20261206
    probe_size: int = 256

    # Reproducibility & resume
    seed: int = 20261206
    resume: bool = False

    def __post_init__(self) -> None:
        self.league_opponents = tuple(str(p) for p in self.league_opponents)
        self.league_partners = tuple(str(p) for p in self.league_partners)
        if self.style_profile not in VALID_STYLE_PROFILES:
            raise ValueError(
                f"style_profile must be one of {VALID_STYLE_PROFILES}, got {self.style_profile!r}"
            )
        if not (
            math.isfinite(float(self.ref_kl_ema_tau))
            and 0.0 <= float(self.ref_kl_ema_tau) <= 1.0
        ):
            raise ValueError(
                f"ref_kl_ema_tau must be finite and in [0, 1], got {self.ref_kl_ema_tau!r}"
            )
        if not (
            math.isfinite(float(self.league_partner_prob))
            and 0.0 <= float(self.league_partner_prob) <= 1.0
        ):
            raise ValueError(
                f"league_partner_prob must be finite and in [0, 1], got {self.league_partner_prob!r}"
            )
        if not (
            math.isfinite(float(self.league_partner_temperature))
            and float(self.league_partner_temperature) >= 0.0
        ):
            raise ValueError(
                f"league_partner_temperature must be finite >= 0, got {self.league_partner_temperature!r}"
            )
        if not (
            math.isfinite(float(self.max_wr_drawdown))
            and 0.0 < float(self.max_wr_drawdown) <= 1.0
        ):
            raise ValueError(
                f"max_wr_drawdown must be finite and in (0, 1], got {self.max_wr_drawdown!r}"
            )
        if int(self.wr_drawdown_patience) < 1:
            raise ValueError(
                f"wr_drawdown_patience must be >= 1, got {self.wr_drawdown_patience!r}"
            )


def make_preset_config(preset: str) -> RLTrainConfig:
    """Build a canonical :class:`RLTrainConfig` for one of the 12 named presets."""
    if preset == "smoke_local":
        return RLTrainConfig(
            preset="smoke_local",
            target_games=12,
            games_per_update=6,
            eval_every_games=6,
            eval_pairs=2,
            milestone_every_games=12,
            save_every_minutes=12.0,
            backend="cpu_workers",
            num_workers=2,
            envs_per_worker=1,
            max_shm_n=512,
            device="cpu",
            target_wild_grad_ratio=0.50,
            fabledan_vaccine_prob=0.0,
            v4_current_temperature=1.0,
            hco_avg_temperature=0.70,
            hco_winner_temperature=0.70,
            pfsp_opp_temperature=0.85,
            fabledan_temperature=0.08,
            pfsp_max_pool_size=6,
            pfsp_server_slots=2,
            pfsp_ema_alpha=0.03,
            pfsp_admit_max_drop=0.03,
            seed_pfsp_with_bc=False,
            seed_pfsp_with_hco_winner=False,
            actor_lr=3e-4,
            actor_lr_min=None,
            actor_lr_decay_updates=0,
            v_pub_lr=3e-4,
            critic_lr=5e-4,
            critic_weight_decay=1e-4,
            ppo_epochs=2,
            ent_coef=0.0015,
            target_kl=0.015,
            ref_kl_coef=0.0,
            ref_kl_coef_end=None,
            ref_kl_fwd_weight=0.0,
            ref_kl_decay_updates=400,
            logit_l2_coef=0.0,
            max_action_tokens=4096,
            max_steps_per_minibatch=128,
            critic_warmup_updates=1,
            critic_warmup_min_updates=1,
            critic_warmup_target_ev=0.45,
            critic_warmup_use_oos_mc=False,
            actor_lr_warmup_updates=1,
            normalize_adv_by_regime=True,
            use_amp=False,
            cpp_rollout_amp_dtype="fp32",
            eval_amp_dtype="fp32",
            max_plateau_evals=10,
            max_change_rate=0.55,
            action_spike_patience=2,
            max_cumulative_change_rate=0.50,
            eval_at_step_zero=False,
            eval_workers=1,
            eval_use_shm=False,
            eval_fabledan=False,
            eval_canary=True,
            eval_blind=False,
            probe_size=16,
        )
    if preset == "phase25_l4_50k":
        return RLTrainConfig(
            preset="phase25_l4_50k",
            target_games=50_000,
            games_per_update=256,
            eval_every_games=10_000,
            eval_pairs=120,
            milestone_every_games=10_000,
            save_every_minutes=12.0,
            backend="cpp_envpool",
            num_workers=16,
            envs_per_worker=1,
            max_shm_n=2048,
            max_batch_wait_ms=1.5,
            device="auto",
            target_wild_grad_ratio=0.45,
            fabledan_vaccine_prob=0.20,
            v4_current_temperature=0.80,
            hco_avg_temperature=0.70,
            hco_winner_temperature=0.25,
            pfsp_opp_temperature=0.0,
            fabledan_temperature=0.08,
            pfsp_max_pool_size=12,
            pfsp_server_slots=4,
            pfsp_ema_alpha=0.03,
            pfsp_admit_max_drop=0.03,
            seed_pfsp_with_bc=True,
            seed_pfsp_with_hco_winner=True,
            actor_lr=4.0e-5,
            actor_lr_min=1.0e-5,
            actor_lr_decay_updates=200,
            v_pub_lr=2.0e-4,
            critic_lr=2.0e-4,
            critic_weight_decay=1e-3,
            ppo_epochs=4,
            ent_coef=0.0015,
            target_kl=0.015,
            ref_kl_coef=0.025,
            ref_kl_coef_end=0.015,
            ref_kl_fwd_weight=0.20,
            ref_kl_decay_updates=200,
            logit_l2_coef=1e-4,
            max_action_tokens=32768,
            max_steps_per_minibatch=1024,
            critic_warmup_updates=12,
            critic_warmup_min_updates=6,
            critic_warmup_target_ev=0.22,
            critic_warmup_use_oos_mc=True,
            actor_lr_warmup_updates=5,
            normalize_adv_by_regime=True,
            use_amp=True,
            amp_dtype="auto",
            cpp_rollout_amp_dtype="fp32",
            eval_amp_dtype="fp32",
            max_plateau_evals=10,
            max_change_rate=0.55,
            action_spike_patience=2,
            max_cumulative_change_rate=0.50,
            eval_at_step_zero=True,
            eval_workers=8,
            eval_use_shm=False,
            eval_fabledan=True,
            eval_canary=True,
            eval_blind=True,
            probe_size=256,
        )
    if preset == "phase3_l4_500k":
        return RLTrainConfig(
            preset="phase3_l4_500k",
            target_games=500_000,
            games_per_update=256,
            eval_every_games=20_000,
            eval_pairs=150,
            milestone_every_games=50_000,
            save_every_minutes=12.0,
            backend="cpp_envpool",
            num_workers=16,
            envs_per_worker=1,
            max_shm_n=2048,
            max_batch_wait_ms=1.5,
            device="auto",
            target_wild_grad_ratio=0.45,
            fabledan_vaccine_prob=0.20,
            v4_current_temperature=0.80,
            hco_avg_temperature=0.70,
            hco_winner_temperature=0.25,
            pfsp_opp_temperature=0.0,
            fabledan_temperature=0.08,
            pfsp_max_pool_size=12,
            pfsp_server_slots=4,
            pfsp_ema_alpha=0.03,
            pfsp_admit_max_drop=0.03,
            seed_pfsp_with_bc=True,
            seed_pfsp_with_hco_winner=True,
            actor_lr=4.0e-5,
            actor_lr_min=1.0e-5,
            actor_lr_decay_updates=1954,
            v_pub_lr=2.0e-4,
            critic_lr=2.0e-4,
            critic_weight_decay=1e-3,
            ppo_epochs=4,
            ent_coef=0.0015,
            target_kl=0.015,
            ref_kl_coef=0.025,
            ref_kl_coef_end=0.008,
            ref_kl_fwd_weight=0.20,
            ref_kl_decay_updates=1000,
            logit_l2_coef=1e-4,
            max_action_tokens=32768,
            max_steps_per_minibatch=1024,
            critic_warmup_updates=12,
            critic_warmup_min_updates=6,
            critic_warmup_target_ev=0.22,
            critic_warmup_use_oos_mc=True,
            actor_lr_warmup_updates=8,
            normalize_adv_by_regime=True,
            use_amp=True,
            amp_dtype="auto",
            cpp_rollout_amp_dtype="fp32",
            eval_amp_dtype="fp32",
            max_plateau_evals=10,
            max_change_rate=0.55,
            action_spike_patience=2,
            max_cumulative_change_rate=0.50,
            eval_at_step_zero=True,
            eval_workers=8,
            eval_use_shm=False,
            eval_fabledan=True,
            eval_canary=True,
            eval_blind=True,
            probe_size=256,
        )
    if preset == "phase3_l4_1m":
        cfg = make_preset_config("phase3_l4_500k")
        cfg.preset = "phase3_l4_1m"
        cfg.target_games = 1_000_000
        cfg.games_per_update = 256
        cfg.eval_every_games = 25_000
        cfg.eval_pairs = 150
        cfg.milestone_every_games = 50_000
        cfg.ref_kl_coef = 0.025
        cfg.ref_kl_coef_end = 0.008
        cfg.ref_kl_fwd_weight = 0.20
        cfg.ref_kl_decay_updates = 2000
        cfg.actor_lr_decay_updates = 3907
        cfg.eval_blind = True
        cfg.eval_use_shm = False
        cfg.max_shm_n = 2048
        return cfg
    if preset == "phase3_l4_v2_500k":
        cfg = make_preset_config("phase3_l4_500k")
        cfg.preset = "phase3_l4_v2_500k"
        cfg.target_games = 500_000
        cfg.games_per_update = 512
        cfg.eval_every_games = 20_000
        cfg.eval_pairs = 250
        cfg.milestone_every_games = 50_000
        cfg.max_steps_per_minibatch = 2048
        cfg.max_action_tokens = 65536
        cfg.ppo_epochs = 2
        cfg.actor_lr = 2.0e-5
        cfg.actor_lr_min = 5.0e-6
        cfg.actor_lr_decay_updates = 977
        cfg.actor_lr_warmup_updates = 4
        cfg.critic_warmup_updates = 6
        cfg.critic_warmup_min_updates = 3
        cfg.ref_kl_coef = 0.05
        cfg.ref_kl_coef_end = 0.025
        cfg.ref_kl_fwd_weight = 0.30
        cfg.ref_kl_decay_updates = 500
        cfg.target_wild_grad_ratio = 0.25
        cfg.hco_avg_temperature = 0.70
        cfg.hco_winner_temperature = 0.0
        cfg.fabledan_vaccine_prob = 0.40
        cfg.fabledan_temperature = 0.0
        cfg.v4_current_temperature = 0.65
        cfg.ent_coef = 0.0005
        return cfg
    if preset == "phase3_l4_gen2_500k":
        cfg = make_preset_config("phase3_l4_v2_500k")
        cfg.preset = "phase3_l4_gen2_500k"
        cfg.target_games = 500_000
        cfg.games_per_update = 512
        cfg.eval_every_games = 20_000
        cfg.eval_pairs = 250
        cfg.milestone_every_games = 50_000
        cfg.max_steps_per_minibatch = 2048
        cfg.max_action_tokens = 65536
        cfg.ppo_epochs = 2
        cfg.actor_lr = 1.2e-5
        cfg.actor_lr_min = 3.0e-6
        cfg.actor_lr_decay_updates = 977
        cfg.actor_lr_warmup_updates = 3
        cfg.critic_warmup_updates = 2
        cfg.critic_warmup_min_updates = 2
        cfg.ref_kl_coef = 0.05
        cfg.ref_kl_coef_end = 0.03
        cfg.ref_kl_fwd_weight = 0.30
        cfg.ref_kl_decay_updates = 500
        cfg.target_wild_grad_ratio = 0.15
        cfg.fabledan_vaccine_prob = 0.20
        cfg.seed_pfsp_with_bc = True
        cfg.seed_pfsp_with_hco_winner = False
        cfg.hco_avg_temperature = 0.70
        cfg.hco_winner_temperature = 0.0
        cfg.fabledan_temperature = 0.0
        cfg.v4_current_temperature = 0.70
        cfg.ent_coef = 0.0008
        return cfg
    if preset == "phase3_l4_gen2b_500k":
        cfg = make_preset_config("phase3_l4_gen2_500k")
        cfg.preset = "phase3_l4_gen2b_500k"
        cfg.actor_lr = 2.0e-5
        cfg.actor_lr_min = 5.0e-6
        cfg.ref_kl_coef = 0.018
        cfg.ref_kl_coef_end = 0.008
        cfg.v4_current_temperature = 0.95
        cfg.ent_coef = 0.0012
        return cfg
    if preset == "phase3_l4_v45_500k":
        cfg = make_preset_config("phase3_l4_v2_500k")
        cfg.preset = "phase3_l4_v45_500k"
        cfg.target_games = 500_000
        cfg.games_per_update = 512
        cfg.max_steps_per_minibatch = 2048
        cfg.max_action_tokens = 65536
        cfg.ppo_epochs = 2
        cfg.actor_lr = 1.5e-5
        cfg.actor_lr_min = 4.0e-6
        cfg.ref_kl_coef = 0.05
        cfg.ref_kl_coef_end = 0.025
        cfg.ref_kl_fwd_weight = 0.30
        cfg.logit_l2_coef = 2e-4
        cfg.v4_current_temperature = 0.70
        cfg.ent_coef = 0.0010
        cfg.fabledan_vaccine_prob = 0.40
        cfg.fabledan_temperature = 0.0
        cfg.target_wild_grad_ratio = 0.25
        cfg.hco_avg_temperature = 0.70
        cfg.hco_winner_temperature = 0.0
        cfg.seed_pfsp_with_bc = True
        cfg.seed_pfsp_with_hco_winner = True
        cfg.critic_warmup_updates = 6
        cfg.critic_warmup_games_per_update = 256
        cfg.eval_every_games = 20_000
        cfg.eval_pairs = 250
        cfg.cpp_rollout_amp_dtype = "fp32"
        cfg.eval_amp_dtype = "fp32"
        cfg.amp_dtype = "auto"
        return cfg
    if preset == "phase3_l4_v45_style_aggro":
        cfg = make_preset_config("phase3_l4_v45_500k")
        cfg.preset = "phase3_l4_v45_style_aggro"
        cfg.style_profile = "aggro"
        cfg.target_games = 30_000
        cfg.games_per_update = 512
        cfg.critic_warmup_updates = 2
        cfg.critic_warmup_min_updates = 2
        cfg.critic_warmup_games_per_update = 256
        cfg.actor_lr = 1.8e-5
        cfg.actor_lr_min = 6.0e-6
        cfg.actor_lr_decay_updates = 65
        cfg.ref_kl_coef = 0.025
        cfg.ref_kl_coef_end = 0.015
        cfg.ref_kl_decay_updates = 65
        cfg.ref_kl_ema_tau = 0.0
        cfg.logit_l2_coef = 2e-4
        cfg.v4_current_temperature = 0.80
        cfg.ent_coef = 0.0012
        cfg.target_wild_grad_ratio = 0.10
        cfg.fabledan_vaccine_prob = 0.15
        cfg.seed_pfsp_with_bc = True
        cfg.seed_pfsp_with_hco_winner = False
        cfg.pfsp_snapshot_every_games = 15_000
        cfg.eval_every_games = 15_000
        cfg.eval_pairs = 150
        cfg.max_plateau_evals = 10
        cfg.max_wr_drawdown = 0.25
        cfg.wr_drawdown_patience = 10
        return cfg
    if preset == "phase3_l4_v45_style_control":
        cfg = make_preset_config("phase3_l4_v45_style_aggro")
        cfg.preset = "phase3_l4_v45_style_control"
        cfg.style_profile = "control"
        return cfg
    if preset == "phase3_l4_v45_style_exploiter":
        cfg = make_preset_config("phase3_l4_v45_style_aggro")
        cfg.preset = "phase3_l4_v45_style_exploiter"
        cfg.style_profile = "exploiter"
        cfg.target_wild_grad_ratio = 0.0
        cfg.fabledan_vaccine_prob = 0.0
        cfg.seed_pfsp_with_bc = True
        cfg.seed_pfsp_with_hco_winner = False
        cfg.pfsp_snapshot_every_games = 10_000_000
        cfg.ref_kl_coef = 0.020
        cfg.ref_kl_coef_end = 0.010
        cfg.v4_current_temperature = 0.85
        return cfg
    if preset == "phase3_l4_v45_league_500k":
        cfg = make_preset_config("phase3_l4_v45_500k")
        cfg.preset = "phase3_l4_v45_league_500k"
        cfg.style_profile = "balanced"
        cfg.target_games = 500_000
        cfg.games_per_update = 512
        cfg.max_steps_per_minibatch = 2048
        cfg.max_action_tokens = 65536
        cfg.ppo_epochs = 2
        cfg.actor_lr = 1.2e-5
        cfg.actor_lr_min = 3.5e-6
        cfg.actor_lr_decay_updates = 977
        cfg.ref_kl_coef = 0.035
        cfg.ref_kl_coef_end = 0.020
        cfg.ref_kl_fwd_weight = 0.30
        cfg.ref_kl_decay_updates = 500
        cfg.ref_kl_ema_tau = 0.005
        cfg.logit_l2_coef = 2.5e-4
        cfg.v4_current_temperature = 0.80
        cfg.ent_coef = 0.0012
        cfg.target_wild_grad_ratio = 0.12
        cfg.fabledan_vaccine_prob = 0.12
        cfg.fabledan_temperature = 0.0
        cfg.hco_avg_temperature = 0.70
        cfg.hco_winner_temperature = 0.0
        cfg.seed_pfsp_with_bc = True
        cfg.seed_pfsp_with_hco_winner = True
        cfg.pfsp_max_pool_size = 18
        cfg.critic_warmup_updates = 3
        cfg.critic_warmup_min_updates = 3
        cfg.critic_warmup_games_per_update = 256
        cfg.eval_every_games = 20_000
        cfg.eval_pairs = 250
        cfg.max_plateau_evals = 6
        cfg.league_partner_prob = 0.50
        cfg.league_partner_temperature = 0.35
        return cfg
    raise ValueError(
        f"Unknown preset {preset!r}; expected one of "
        "('smoke_local', 'phase25_l4_50k', 'phase3_l4_500k', 'phase3_l4_1m', "
        "'phase3_l4_v2_500k', 'phase3_l4_gen2_500k', 'phase3_l4_gen2b_500k', "
        "'phase3_l4_v45_500k', 'phase3_l4_v45_style_aggro', "
        "'phase3_l4_v45_style_control', 'phase3_l4_v45_style_exploiter', "
        "'phase3_l4_v45_league_500k')"
    )


# ---------------------------------------------------------------------------
# Checkpoint Loading & Fixed Reference Probe Batch Construction
# ---------------------------------------------------------------------------


def _resolve_device(device_str: str) -> torch.device:
    s = str(device_str).strip().lower()
    if s == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def _load_any_v4_state_dict(
    ckpt_path: str | Path,
) -> tuple[dict[str, Tensor], ModelConfig | None]:
    """Load deploy OR full v4 checkpoint into ``(state_dict, optional_model_config)``."""
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    try:
        net, _ = load_deploy_checkpoint(p, map_location="cpu")
        return net.deploy_state_dict(), net.config
    except (ValueError, pickle.UnpicklingError):
        pass

    try:
        payload = torch.load(p, map_location="cpu", weights_only=True)
    except (ValueError, RuntimeError, pickle.UnpicklingError):
        payload = torch.load(p, map_location="cpu", weights_only=False)

    if not isinstance(payload, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")

    cfg: ModelConfig | None = None
    raw_cfg = payload.get("config")
    if not isinstance(raw_cfg, Mapping):
        extra = payload.get("extra_state")
        if isinstance(extra, Mapping):
            user_ex = extra.get("user_extra_state")
            if isinstance(user_ex, Mapping) and isinstance(user_ex.get("model_config"), Mapping):
                raw_cfg = user_ex.get("model_config")
            else:
                tr_sd = extra.get("trainer_state_dict")
                if isinstance(tr_sd, Mapping) and isinstance(tr_sd.get("model_config"), Mapping):
                    raw_cfg = tr_sd.get("model_config")
    if isinstance(raw_cfg, Mapping):
        try:
            cfg = ModelConfig.from_dict(raw_cfg)
        except Exception:
            cfg = None

    raw_sd = payload.get("model_state_dict") or payload.get("state_dict") or payload
    if not isinstance(raw_sd, Mapping):
        raise ValueError(f"Checkpoint {p} missing state_dict mapping")
    sd = {str(k): v.detach().cpu().clone() for k, v in raw_sd.items() if isinstance(v, Tensor)}
    return sd, cfg


def load_warmstart_into_training_model(
    model: DanKSv4Net,
    ckpt_path: str | Path,
) -> dict[str, int]:
    """Load BC / deploy / full checkpoint weights into a training ``DanKSv4Net``.

    Verifies that 100% of deployable keys (actor backbone + ``v_pub_head``) exist and
    match tensor shape cleanly, while allowing missing training-only keys
    (``oracle_critic.*`` including ``oracle_critic.opp_bucket_*`` and ``belief_head.*``)
    to stay freshly initialized and failing fast on any unexpected keys.
    """
    sd, _ = _load_any_v4_state_dict(ckpt_path)
    model_sd = model.state_dict()
    deploy_keys = set(model.deploy_state_dict().keys())
    missing_deploy = sorted(deploy_keys - set(sd.keys()))
    if missing_deploy:
        raise ValueError(
            f"Warm-start checkpoint {ckpt_path} missing deploy keys: {missing_deploy[:5]}"
        )
    unexpected = sorted(set(sd.keys()) - set(model_sd.keys()))
    if unexpected:
        raise ValueError(
            f"Warm-start checkpoint {ckpt_path} has unexpected keys: {unexpected[:5]}"
        )
    filtered_sd: dict[str, Tensor] = {}
    skipped_training_shape = 0
    for k, v in sd.items():
        if v.shape != model_sd[k].shape:
            if k in deploy_keys:
                raise ValueError(
                    f"Warm-start checkpoint {ckpt_path} shape mismatch on deploy key {k!r}: "
                    f"{tuple(v.shape)} vs {tuple(model_sd[k].shape)}"
                )
            # Allow skipping training-only oracle_critic/belief_head shape upgrades cleanly.
            skipped_training_shape += 1
            continue
        filtered_sd[k] = v

    incompatible = model.load_state_dict(filtered_sd, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            f"Warm-start checkpoint {ckpt_path} has unexpected keys: "
            f"{incompatible.unexpected_keys[:5]}"
        )
    return {
        "loaded_tensors": len(filtered_sd),
        "missing_training_only_tensors": len(incompatible.missing_keys),
        "skipped_training_shape_tensors": skipped_training_shape,
    }


def compute_composite_eval_score(
    wild_hco_wr: float | None,
    wild_fable_wr: float | None = None,
    team_fable_wr: float | None = None,
    base_wr: float | None = None,
) -> float:
    """Compute single-queue-dominant multi-arena composite win rate dynamically renormalized
    over non-None arenas.

    Weights:
      - ``wild_vs_hco = 0.35``
      - ``wild_vs_fabledan = 0.25``
      - ``team_vs_fabledan = 0.20``
      - ``team_vs_baseline = 0.20``
    """
    components: list[tuple[float, float]] = []
    for val, w in (
        (wild_hco_wr, 0.35),
        (wild_fable_wr, 0.25),
        (team_fable_wr, 0.20),
        (base_wr, 0.20),
    ):
        if val is not None and math.isfinite(float(val)):
            components.append((float(val), w))
    if not components:
        return 0.0
    w_sum = sum(w for _, w in components)
    return float(sum(v * w for v, w in components) / w_sum)


def _finite_round_or_none(val: Any, ndigits: int = 5) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return round(f, ndigits) if math.isfinite(f) else None


def _extract_tier1_metrics(
    t1_res: Mapping[str, Any],
    *,
    games_collected: int,
) -> tuple[float, dict[str, Any], dict[str, Any]]:
    """Extract composite score, flat checkpoint metadata, and JSONL telemetry from Tier-1 eval."""
    wild_m = t1_res["wild_vs_hco"]
    wild_hco_wr = float(wild_m["win_rate"])
    wild_hco_bean_ev = float(wild_m["bean_ev"])

    wf_m = t1_res.get("wild_vs_fabledan")
    wild_fable_wr = float(wf_m["win_rate"]) if wf_m is not None else None

    tf_m = t1_res.get("team_vs_fabledan")
    team_fable_wr = float(tf_m["win_rate"]) if tf_m is not None else None

    tb_m = t1_res.get("team_vs_baseline")
    base_wr = float(tb_m["win_rate"]) if tb_m is not None else None

    canary_rate = (
        float(t1_res["canary_9"]["pass_rate"])
        if t1_res.get("canary_9") is not None
        else None
    )

    composite = compute_composite_eval_score(
        wild_hco_wr,
        wild_fable_wr,
        team_fable_wr,
        base_wr,
    )

    blind_ev = t1_res.get("blind_eval")
    blind_keys = (
        "blind_top1_acc",
        "blind_nll",
        "blind_ece",
        "blind_bomb_rate",
        "blind_pass_rate",
        "blind_sf_rate",
    )
    blind_vals: dict[str, float | None] = {k: None for k in blind_keys}
    if isinstance(blind_ev, Mapping) and blind_ev.get("available"):
        for k in blind_keys:
            v = blind_ev.get(k)
            if v is not None and math.isfinite(float(v)):
                blind_vals[k] = float(v)

    eval_metrics_flat: dict[str, Any] = {
        "eval_wr": wild_hco_wr,
        "eval_bean_ev": wild_hco_bean_ev,
        "eval_wr_ci95": list(wild_m["win_rate_ci95"]),
        "eval_bean_ev_ci95": list(wild_m["bean_ev_ci95"]),
        "composite_score": composite,
        "games_collected": int(games_collected),
    }
    if wild_fable_wr is not None:
        eval_metrics_flat["wild_fabledan_wr"] = wild_fable_wr
    if team_fable_wr is not None:
        eval_metrics_flat["fabledan_wr"] = team_fable_wr
    if base_wr is not None:
        eval_metrics_flat["baseline_wr"] = base_wr
    if canary_rate is not None:
        eval_metrics_flat["canary_pass_rate"] = canary_rate
    for k, v in blind_vals.items():
        if v is not None:
            eval_metrics_flat[k] = v

    row_fields: dict[str, Any] = {
        "eval_wr": round(wild_hco_wr, 5),
        "eval_bean_ev": round(wild_hco_bean_ev, 5),
        "eval_wr_ci95": [round(float(x), 5) for x in wild_m["win_rate_ci95"]],
        "eval_bean_ev_ci95": [round(float(x), 5) for x in wild_m["bean_ev_ci95"]],
        "wild_fabledan_wr": None if wild_fable_wr is None else round(wild_fable_wr, 5),
        "fabledan_wr": None if team_fable_wr is None else round(team_fable_wr, 5),
        "baseline_wr": None if base_wr is None else round(base_wr, 5),
        "composite_score": round(composite, 5),
        "canary_pass_rate": None if canary_rate is None else round(canary_rate, 5),
    }
    for k, v in blind_vals.items():
        row_fields[k] = None if v is None else round(v, 5)

    return composite, eval_metrics_flat, row_fields


def build_fixed_probe_batch(
    *,
    num_states: int = 64,
    seed: int = 20261206,
    policy_model: DanKSv4Net | None = None,
    temperature: float = 0.85,
) -> dict[str, Any]:
    """Deterministically generate ``num_states`` real multi-action (``N >= 2``) Guandan probe turns.

    When ``policy_model`` is provided, rollouts are generated with ``policy_model`` at
    ``temperature`` (default ``0.85``) so probe states represent realistic BC/RL play
    instead of uniform-random trajectories. Saved with the run so ``acr_delta`` /
    ``acr_vs_bc`` are 100% identical across Colab disconnects/resumes.
    """
    target_n = max(1, int(num_states))
    rng = random.Random(int(seed))
    env = V4GuandanEnv()

    probe_net: DanKSv4Net | None = None
    torch_gen: torch.Generator | None = None
    if policy_model is not None:
        probe_net = DanKSv4Net(policy_model.config, deploy_only=True).eval()
        probe_net.load_state_dict(policy_model.deploy_state_dict(), strict=True)
        torch_gen = torch.Generator(device="cpu")
        torch_gen.manual_seed((int(seed) ^ 0x4B1D) & 0x7FFFFFFF)

    states: list[np.ndarray] = []
    histories: list[np.ndarray] = []
    actions: list[np.ndarray] = []
    lengths: list[int] = []

    deal_idx = 0
    with torch.inference_mode():
        while len(states) < target_n:
            lvl = ALL_LEVELS[deal_idx % len(ALL_LEVELS)]
            fp = deal_idx % 4
            deal_seed = int(seed) * 10007 + deal_idx * 313 + 7
            deal_idx += 1
            env.reset(seed=deal_seed, level=lvl, first_player=fp)

            done = False
            step_in_ep = 0
            while not done and len(states) < target_n:
                obs = env.get_observation(recording=False)
                canon = obs.canonical_actions
                n_act = len(canon)
                # Sample diverse early/mid/late multi-action decision states.
                if n_act >= 2 and (step_in_ep % 5 == (deal_idx % 5)):
                    assert obs.state_vec is not None
                    assert obs.history_mat is not None
                    assert obs.action_mat is not None
                    states.append(obs.state_vec.copy())
                    histories.append(obs.history_mat.copy())
                    actions.append(obs.action_mat.copy())
                    lengths.append(n_act)
                if n_act == 1:
                    chosen_idx = 0
                elif probe_net is not None:
                    assert obs.state_vec is not None
                    assert obs.history_mat is not None
                    assert obs.action_mat is not None
                    act_res = probe_net.act_single_step(
                        obs.state_vec,
                        obs.history_mat,
                        obs.action_mat,
                        temperature=float(temperature),
                        compute_v_pub_if_singleton=False,
                        generator=torch_gen,
                    )
                    chosen_idx = int(act_res.chosen_idx)
                else:
                    chosen_idx = rng.randrange(n_act)
                done, _ = env.step(canon[chosen_idx])
                step_in_ep += 1

    lengths_np = np.asarray(lengths, dtype=np.int64)
    offsets_np = np.zeros((target_n + 1,), dtype=np.int64)
    np.cumsum(lengths_np, out=offsets_np[1:])

    return {
        "schema": "danks_v4_probe_batch_v1",
        "seed": int(seed),
        "num_states": target_n,
        "state_feats": torch.from_numpy(np.ascontiguousarray(np.stack(states, axis=0), dtype=np.float32)),
        "history": torch.from_numpy(np.ascontiguousarray(np.stack(histories, axis=0), dtype=np.float32)),
        "flat_actions": torch.from_numpy(np.ascontiguousarray(np.concatenate(actions, axis=0), dtype=np.float32)),
        "offsets": torch.from_numpy(offsets_np),
        "lengths": torch.from_numpy(lengths_np),
    }


def _load_or_build_probe_batch(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    probe_size: int,
    seed: int,
    resume: bool,
    policy_model: DanKSv4Net | None = None,
) -> dict[str, Any]:
    local_probe = work_dir / "probe_batch.pt"
    remote_probe = (drive_dir / "probe_batch.pt") if drive_dir is not None else None

    if resume:
        src = (
            local_probe
            if local_probe.is_file()
            else (remote_probe if (remote_probe is not None and remote_probe.is_file()) else None)
        )
        if src is not None:
            payload = torch.load(src, map_location="cpu", weights_only=True)
            if src != local_probe:
                _atomic_sync_file(src, local_probe)
            return dict(payload)

    probe = build_fixed_probe_batch(
        num_states=probe_size,
        seed=seed,
        policy_model=policy_model,
    )
    _atomic_save_torch(local_probe, probe)
    if remote_probe is not None:
        _atomic_sync_file(local_probe, remote_probe)
    return probe


def _sync_pfsp_dir(
    src_dir: Path,
    dst_dir: Path,
    *,
    active_names: set[str] | None = None,
    prune_stale: bool = False,
) -> None:
    if not src_dir.is_dir():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.glob("*.pt"):
        if active_names is not None and f.name not in active_names:
            continue
        target = dst_dir / f.name
        if not target.is_file():
            _atomic_sync_file(f, target)
    if prune_stale and active_names is not None:
        for existing in dst_dir.glob("*.pt"):
            if existing.name not in active_names:
                try:
                    existing.unlink(missing_ok=True)
                except OSError:
                    pass


def _append_jsonl_row(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean: dict[str, Any] = {}
    for k, v in row.items():
        if isinstance(v, float) and not math.isfinite(v):
            clean[k] = None
        else:
            clean[k] = v
    line = json.dumps(clean, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()


def _league_ckpt_tag(ckpt_path: str | Path) -> str:
    """Return descriptive ``{parent}_{stem}`` tag (or ``{stem}`` if parent is empty) for league telemetry."""
    p = Path(ckpt_path)
    parent = p.parent.name.strip()
    stem = p.stem.strip()
    if parent and parent not in (".", ".."):
        return f"{parent}_{stem}"
    return stem


def _log(msg: str, **kv: Any) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    extra = (" | " + " ".join(f"{k}={v}" for k, v in kv.items())) if kv else ""
    print(f"[{ts}][DanKS-v4-RL] {msg}{extra}", flush=True)


# ---------------------------------------------------------------------------
# Main Resumable RL Training Loop
# ---------------------------------------------------------------------------


_PRIOR_RUN_FILES: tuple[str, ...] = (
    "best_model.pt",
    "best_meta.json",
    "best_deploy.pt",
    "final_deploy.pt",
    "latest_trainer_state.pt",
    "rl_metrics.jsonl",
    "probe_batch.pt",
)


def _assert_clean_run_dirs(work_dir: Path, drive_dir: Path | None) -> None:
    """Fail fast when ``resume=False`` points at a directory containing prior-run state artifacts."""
    conflicts: list[str] = []
    targets: list[tuple[str, Path]] = [("work_dir", work_dir)]
    if drive_dir is not None and drive_dir != work_dir:
        targets.append(("drive_dir", drive_dir))

    for label, root in targets:
        if not root.is_dir():
            continue
        for fname in _PRIOR_RUN_FILES:
            if (root / fname).exists():
                conflicts.append(f"{label}/{fname}")
        milestones_dir = root / AtomicCheckpointManager.MILESTONES_DIRNAME
        if milestones_dir.is_dir() and any(p.is_file() for p in milestones_dir.iterdir()):
            conflicts.append(f"{label}/{AtomicCheckpointManager.MILESTONES_DIRNAME}/*")
        pfsp_dir = root / "pfsp_pool"
        if pfsp_dir.is_dir() and any(pfsp_dir.glob("*.pt")):
            conflicts.append(f"{label}/pfsp_pool/*.pt")

    if conflicts:
        raise FileExistsError(
            f"Refusing fresh run (resume=False) into directory with existing run state "
            f"artifacts ({', '.join(conflicts)}; work_dir={work_dir}, drive_dir={drive_dir}). "
            f"Pass --resume to continue the existing run or choose a fresh --work-dir / --drive-dir."
        )


def _probe_latest_checkpoint_meta(
    work_dir: Path,
    drive_dir: Path | None,
) -> tuple[ModelConfig | None, str | None]:
    """Peek at ``latest_trainer_state.pt`` (local or Drive) to recover ``(model_config, saved_preset)``."""
    candidates: list[Path] = [work_dir / AtomicCheckpointManager.LATEST_FILENAME]
    if drive_dir is not None:
        candidates.append(drive_dir / AtomicCheckpointManager.LATEST_FILENAME)

    latest_path = next((p for p in candidates if p.is_file()), None)
    if latest_path is None:
        return None, None

    payload = torch.load(latest_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        return None, None

    extra = payload.get("extra_state")
    user_ex = extra.get("user_extra_state") if isinstance(extra, Mapping) else None
    saved_preset: str | None = (
        str(user_ex["preset"])
        if isinstance(user_ex, Mapping) and user_ex.get("preset") is not None
        else None
    )

    raw_cfg: Any = payload.get("config")
    if not isinstance(raw_cfg, Mapping) and isinstance(user_ex, Mapping):
        raw_cfg = user_ex.get("model_config")
    if not isinstance(raw_cfg, Mapping) and isinstance(extra, Mapping):
        tr_sd = extra.get("trainer_state_dict")
        if isinstance(tr_sd, Mapping):
            raw_cfg = tr_sd.get("model_config")

    recovered_cfg: ModelConfig | None = None
    if isinstance(raw_cfg, Mapping):
        try:
            recovered_cfg = ModelConfig.from_dict(raw_cfg)
        except Exception:
            recovered_cfg = None
    return recovered_cfg, saved_preset


def _resolve_eval_use_shm(cfg: RLTrainConfig, device: torch.device) -> bool:
    """Enable SHM eval server ONLY when explicitly enabled, device is CUDA, and backend is not ``cpu_workers``."""
    return bool(cfg.eval_use_shm) and device.type == "cuda" and cfg.backend != "cpu_workers"


def run_startup_native_parity_guard(
    num_games: int = 50,
    seed: int = 20261208,
) -> dict[str, Any]:
    """Fast (< 0.5 s) C++ vs Python startup parity guard across all 13 levels.

    Plays ``num_games`` fast C++ ``FastTable`` games spanning all 13 levels, samples
    1 random non-trivial turn per game (covering both free-lead and follow turns), and
    asserts 100% exact action-list parity against ``guandan.engine.moves.Moves`` +
    ``deduplicate_legal_actions`` AND ``< 1e-5`` feature parity against
    ``encode_public_state`` + ``encode_actions_vectorized``. Raises ``RuntimeError``
    immediately on any deviation.
    """
    from guandan.engine.moves import Moves

    from DanKS_v4.core.canonical import deduplicate_legal_actions
    from DanKS_v4.core.features import encode_actions_vectorized, encode_public_state
    from DanKS_v4.core.schema import (
        ACTION_KINDS,
        ALL_RANKS,
        IDX_TO_CARD,
        NATURAL_RANKS,
        NUM_LEVELS,
        card_to_engine,
        kind_to_engine,
    )

    if int(num_games) < 1:
        raise ValueError(f"num_games must be >= 1, got {num_games!r}")

    t0 = time.perf_counter()
    cpp = native_bridge.require_native_module()
    table = cpp.FastTable(max_steps=512)
    rng = random.Random(int(seed))

    state_buf = np.empty((STATE_DIM,), dtype=np.float32)
    hist_buf = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)

    turns_checked = 0
    free_lead_turns = 0
    follow_turns = 0
    levels_seen: set[int] = set()
    max_diffs: dict[str, float] = {
        "state_vec": 0.0,
        "history": 0.0,
        "action_mat": 0.0,
    }

    def _rank_to_eng(r: str) -> str:
        if r == "BJ":
            return "B"
        if r == "RJ":
            return "R"
        return r

    def _verify_current_turn(
        g_idx: int,
        lvl: str,
        lvl_idx: int,
        history_events: list[dict[str, Any]],
        last_play_cards: tuple[str, ...] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nonlocal turns_checked, free_lead_turns, follow_turns
        seat = int(table.current_seat)
        is_fl = bool(table.is_free_lead)
        hands_u8 = table.hands_54()
        hand_row = hands_u8[seat]
        hand_canon: list[str] = []
        for c_id, cnt in enumerate(hand_row.tolist()):
            if cnt:
                c_lbl = IDX_TO_CARD[c_id]
                hand_canon.extend([c_lbl] * int(cnt))

        played_abs = table.played_by_seat()
        rel_order = [(seat + off) % 4 for off in range(4)]
        played_rel_f32 = played_abs[rel_order].astype(np.float32)
        pub_counts_abs = table.public_counts
        pub_counts_rel = [int(pub_counts_abs[s]) for s in rel_order]

        eng_hand = [card_to_engine(c) for c in hand_canon]
        hearts = eng_hand.count(f"H{lvl}")
        mv = Moves()
        if is_fl:
            cur_kind_in = "Lead"
            cur_rank_in: str | None = None
            cur_size_in = 0
            cur_cards_in: tuple[str, ...] | None = None
            last_player_rel: int | None = None
            mv.parse_first_action(eng_hand, hearts, lvl)
        else:
            cur_kind_str = ACTION_KINDS[int(table.trick_kind)]
            cur_rank_str = ALL_RANKS[int(table.trick_rank)]
            cur_size_in = int(table.trick_size)
            if last_play_cards is None:
                raise RuntimeError(
                    f"Startup native parity guard internal error: missing last_play_cards on follow "
                    f"turn at game={g_idx} step={table.step_count}"
                )
            cur_kind_in = cur_kind_str
            cur_rank_in = cur_rank_str
            cur_cards_in = last_play_cards
            gpos = int(table.trick_greater_pos)
            last_player_rel = None if gpos < 0 else (gpos - seat) % 4
            last_play_eng = [
                kind_to_engine(cur_kind_str),
                _rank_to_eng(cur_rank_str),
                [card_to_engine(c) for c in last_play_cards],
            ]
            mv.parse_second_action(eng_hand, hearts, lvl, last_play_eng, None, None)

        py_canon = deduplicate_legal_actions(hand_canon, lvl, mv)
        meta_u8, cards_flat_u8, offs_i32 = table.legal_actions_arrays()
        n_cpp = int(meta_u8.shape[0])
        cpp_tups = [
            (
                ACTION_KINDS[int(meta_u8[i, 0])],
                ALL_RANKS[int(meta_u8[i, 1])],
                tuple(
                    IDX_TO_CARD[int(cards_flat_u8[j])]
                    for j in range(int(offs_i32[i]), int(offs_i32[i + 1]))
                ),
            )
            for i in range(n_cpp)
        ]
        py_tups = [(ca.kind, ca.rank, ca.cards) for ca in py_canon]
        if cpp_tups != py_tups:
            raise RuntimeError(
                f"Startup native parity guard FAILED (action list mismatch) at game={g_idx} "
                f"lvl={lvl} step={table.step_count} seat={seat} free_lead={is_fl}: "
                f"len(cpp)={len(cpp_tups)} vs len(py)={len(py_tups)}"
            )

        py_state, py_hist = encode_public_state(
            seat,
            lvl,
            hand_canon,
            pub_counts_rel,
            played_rel_f32,
            cur_kind_in,
            cur_rank_in,
            cur_size_in,
            cur_cards_in,
            last_player_rel,
            history_events,
        )
        py_act = encode_actions_vectorized(
            hand_canon, lvl, py_canon, pub_counts_rel, cur_kind_in
        )

        table.encode_public_state_into(seat, state_buf, hist_buf)
        act_buf = np.empty((len(py_canon), ACTION_DIM), dtype=np.float32)
        table.encode_actions_into(seat, act_buf)

        for name, c_arr, p_arr in (
            ("state_vec", state_buf, py_state),
            ("history", hist_buf, py_hist),
            ("action_mat", act_buf, py_act),
        ):
            if not bool(np.isfinite(c_arr).all()):
                raise RuntimeError(
                    f"Startup native parity guard FAILED (non-finite {name}) at "
                    f"game={g_idx} lvl={lvl} step={table.step_count} seat={seat}"
                )
            diff = float(np.max(np.abs(c_arr - p_arr))) if c_arr.size > 0 else 0.0
            if diff > max_diffs[name]:
                max_diffs[name] = diff
            if diff >= 1e-5:
                raise RuntimeError(
                    f"Startup native parity guard FAILED ({name} diff={diff:.3e} >= 1e-5) at "
                    f"game={g_idx} lvl={lvl} step={table.step_count} seat={seat}"
                )

        turns_checked += 1
        levels_seen.add(lvl_idx)
        if is_fl:
            free_lead_turns += 1
        else:
            follow_turns += 1
        return meta_u8, cards_flat_u8, offs_i32

    for g in range(int(num_games)):
        lvl_idx = g % NUM_LEVELS
        lvl = NATURAL_RANKS[lvl_idx]
        fp = g % 4
        want_follow = bool(g % 2 == 1)
        target_step = rng.randrange(1, 28) if want_follow else rng.randrange(0, 28)
        hist_start = max(0, target_step - HISTORY_LEN)

        game_seed = (int(seed) + g * 1009) & 0xFFFFFFFFFFFFFFFF
        table.reset_seeded(game_seed, lvl_idx, fp, 0)

        checked_this_game = False
        history_events: list[dict[str, Any]] = []
        last_play_cards: tuple[str, ...] | None = None

        while not table.done:
            step_i = int(table.step_count)
            n_act = int(table.num_legal_actions)
            if not checked_this_game and step_i >= hist_start:
                is_fl = bool(table.is_free_lead)
                should_check = (
                    step_i >= target_step
                    and n_act > 1
                    and (
                        ((not is_fl) if want_follow else is_fl)
                        or step_i >= target_step + 16
                    )
                )
                if should_check:
                    meta_u8, cards_flat_u8, offs_i32 = _verify_current_turn(
                        g, lvl, lvl_idx, history_events, last_play_cards
                    )
                    checked_this_game = True
                    chosen_idx = rng.randrange(n_act)
                    table.step(chosen_idx)
                else:
                    chosen_idx = rng.randrange(n_act)
                    meta_u8, cards_flat_u8, offs_i32 = table.legal_actions_arrays()
                    k_str = ACTION_KINDS[int(meta_u8[chosen_idx, 0])]
                    r_str = ALL_RANKS[int(meta_u8[chosen_idx, 1])]
                    lo = int(offs_i32[chosen_idx])
                    hi = int(offs_i32[chosen_idx + 1])
                    c_tup = tuple(IDX_TO_CARD[int(cards_flat_u8[j])] for j in range(lo, hi))
                    if k_str != "PASS":
                        last_play_cards = c_tup
                    history_events.append(
                        {
                            "pos": int(table.current_seat),
                            "kind": k_str,
                            "rank": r_str,
                            "cards": c_tup,
                            "is_free_lead": is_fl,
                        }
                    )
                    table.step(chosen_idx)
            else:
                table.step(rng.randrange(n_act))

        if not checked_this_game:
            # Extremely rare fallback: verify opening turn of the same deal (always non-trivial).
            table.reset_seeded(game_seed, lvl_idx, fp, 0)
            _verify_current_turn(g, lvl, lvl_idx, [], None)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "passed": True,
        "num_games": int(num_games),
        "turns_checked": turns_checked,
        "free_lead_turns": free_lead_turns,
        "follow_turns": follow_turns,
        "levels_covered": len(levels_seen),
        "max_state_diff": max_diffs["state_vec"],
        "max_hist_diff": max_diffs["history"],
        "max_action_diff": max_diffs["action_mat"],
        "elapsed_ms": elapsed_ms,
    }


def _validate_resume_preset(saved_preset: str | None, current_preset: str) -> None:
    """Block incompatible ``smoke_local`` <-> L4 preset resume while allowing L4->L4 continuation."""
    if saved_preset is not None and (saved_preset == "smoke_local") != (current_preset == "smoke_local"):
        raise ValueError(
            f"Refusing to resume checkpoint from preset={saved_preset!r} under "
            f"incompatible preset={current_preset!r} (smoke_local <-> L4 preset resume is forbidden; "
            f"L4-to-L4 continuation such as phase3_l4_500k -> phase3_l4_1m is allowed)."
        )


def _recover_resume_paths(
    cfg: RLTrainConfig,
    work_dir: Path,
    drive_dir: Path | None,
) -> dict[str, Any]:
    """Recover omitted checkpoint/data/league paths from saved ``run_config.json`` on ``--resume``."""
    scalar_keys = (
        "bc_init",
        "ref_anchor",
        "hco_avg",
        "hco_winner",
        "baseline",
        "blind_path",
        "manifest_path",
    )
    list_keys = (
        "league_opponents",
        "league_partners",
    )
    resolved: dict[str, Any] = {k: getattr(cfg, k) for k in scalar_keys}
    for k in list_keys:
        resolved[k] = tuple(str(p) for p in getattr(cfg, k))
    if not cfg.resume:
        return resolved

    saved_cfg: Mapping[str, Any] | None = None
    for cand in (
        work_dir / "run_config.json",
        (drive_dir / "run_config.json") if drive_dir is not None else None,
    ):
        if cand is not None and cand.is_file():
            try:
                loaded = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(loaded, Mapping):
                    saved_cfg = loaded
                    break
            except Exception:
                continue

    if saved_cfg is not None:
        for k in scalar_keys:
            cur_v = resolved.get(k)
            if cur_v:
                continue
            saved_v = saved_cfg.get(k)
            if isinstance(saved_v, str) and saved_v.strip() and Path(saved_v).is_file():
                resolved[k] = saved_v
                _log(f"Recovered --{k.replace('_', '-')} from run_config.json", path=saved_v)
        for k in list_keys:
            if resolved[k]:
                continue
            saved_v = saved_cfg.get(k)
            if isinstance(saved_v, (list, tuple)) and len(saved_v) > 0:
                recovered = tuple(
                    str(p)
                    for p in saved_v
                    if isinstance(p, str) and p.strip() and Path(p).is_file()
                )
                if recovered:
                    resolved[k] = recovered
                    _log(
                        f"Recovered --{k.replace('_', '-')} from run_config.json",
                        count=len(recovered),
                    )
    return resolved


def _resolve_blind_paths(
    cfg: RLTrainConfig,
    eff_blind_path: str | None,
    eff_manifest_path: str | None,
) -> tuple[Path | None, Path | None]:
    """Resolve blind evaluation JSONL & manifest paths if ``cfg.eval_blind`` is enabled."""
    if not cfg.eval_blind:
        return None, None
    data_dir = Path(__file__).resolve().parents[2] / "data_clean"
    bp: Path | None = None
    if eff_blind_path:
        cand = Path(eff_blind_path)
        if cand.is_file():
            bp = cand
    else:
        default_b47 = data_dir / "room_blind_test_47.jsonl"
        if default_b47.is_file():
            bp = default_b47

    mp_p: Path | None = None
    if eff_manifest_path:
        cand_m = Path(eff_manifest_path)
        if cand_m.is_file():
            mp_p = cand_m
    else:
        search_dirs: list[Path] = []
        if bp is not None:
            search_dirs.append(bp.parent)
        search_dirs.append(data_dir)
        for sdir in search_dirs:
            for m_name in ("data_manifest.json", "split_manifest.json"):
                cand_m = sdir / m_name
                if cand_m.is_file():
                    mp_p = cand_m
                    break
            if mp_p is not None:
                break

    if bp is None:
        _log(
            "WARNING: Blind eval enabled but blind JSONL not found; skipping blind eval",
            expected=str(eff_blind_path or (data_dir / "room_blind_test_47.jsonl")),
        )
    elif mp_p is None:
        _log(
            "WARNING: Blind JSONL found but neither data_manifest.json nor split_manifest.json found",
            blind_jsonl=str(bp),
        )
    return bp, mp_p


def run_rl_training(cfg: RLTrainConfig) -> dict[str, Any]:
    """Execute resumable DanKS v4 RL training loop and return structured run summary."""
    work_dir = Path(cfg.work_dir).resolve()
    drive_dir: Path | None = Path(cfg.drive_dir).resolve() if cfg.drive_dir else None

    resumed_cfg_peek: ModelConfig | None = None
    if not cfg.resume:
        _assert_clean_run_dirs(work_dir, drive_dir)
    else:
        resumed_cfg_peek, saved_preset_peek = _probe_latest_checkpoint_meta(work_dir, drive_dir)
        _validate_resume_preset(saved_preset_peek, cfg.preset)

    work_dir.mkdir(parents=True, exist_ok=True)
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)

    # Recover omitted checkpoint/blind/league paths from run_config.json on --resume (M6).
    eff_paths = _recover_resume_paths(cfg, work_dir, drive_dir)
    eff_bc_init = eff_paths["bc_init"]
    eff_ref_anchor = eff_paths["ref_anchor"]
    eff_hco_avg = eff_paths["hco_avg"]
    eff_hco_winner = eff_paths["hco_winner"]
    eff_baseline = eff_paths["baseline"]
    eff_blind_path = eff_paths["blind_path"]
    eff_manifest_path = eff_paths["manifest_path"]
    eff_league_opponents: tuple[str, ...] = tuple(eff_paths["league_opponents"])
    eff_league_partners: tuple[str, ...] = tuple(eff_paths["league_partners"])

    blind_jsonl, blind_manifest = _resolve_blind_paths(cfg, eff_blind_path, eff_manifest_path)

    metrics_jsonl = work_dir / "rl_metrics.jsonl"
    remote_metrics_jsonl = (drive_dir / "rl_metrics.jsonl") if drive_dir is not None else None
    pfsp_local_dir = work_dir / "pfsp_pool"
    pfsp_remote_dir = (drive_dir / "pfsp_pool") if drive_dir is not None else None
    pfsp_local_dir.mkdir(parents=True, exist_ok=True)

    if cfg.resume and drive_dir is not None:
        if pfsp_remote_dir is not None:
            _sync_pfsp_dir(pfsp_remote_dir, pfsp_local_dir)
        if not metrics_jsonl.is_file() and remote_metrics_jsonl is not None and remote_metrics_jsonl.is_file():
            _atomic_sync_file(remote_metrics_jsonl, metrics_jsonl)
        remote_best_deploy = drive_dir / "best_deploy.pt"
        local_best_deploy = work_dir / "best_deploy.pt"
        if not local_best_deploy.is_file() and remote_best_deploy.is_file():
            _atomic_sync_file(remote_best_deploy, local_best_deploy)

    # Set base seeds before model initialization.
    random.seed(int(cfg.seed))
    np.random.seed(int(cfg.seed) & 0xFFFFFFFF)
    torch.manual_seed(int(cfg.seed))

    device = _resolve_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    if (
        cfg.backend == "cpp_envpool"
        and native_bridge.is_native_available()
        and not cfg.skip_native_parity_guard
    ):
        parity_info = run_startup_native_parity_guard()
        _log(
            "Startup C++ vs Python parity guard PASSED",
            games=parity_info["num_games"],
            turns=parity_info["turns_checked"],
            free_lead=parity_info["free_lead_turns"],
            follow=parity_info["follow_turns"],
            levels=parity_info["levels_covered"],
            elapsed_ms=f"{parity_info['elapsed_ms']:.1f}",
            max_diff=f"{max(parity_info['max_state_diff'], parity_info['max_hist_diff'], parity_info['max_action_diff']):.2e}",
        )

    # Resolve model config & pre-load bc_init / ref_anchor deploy state_dicts BEFORE constructing
    # trainer so frozen ref_model is wired cleanly on BOTH fresh launch AND --resume!
    model_cfg = ModelConfig()
    bc_init_deploy_sd: dict[str, Tensor] | None = None
    bc_cfg: ModelConfig | None = None
    if eff_bc_init:
        bc_sd_raw, bc_cfg = _load_any_v4_state_dict(eff_bc_init)
        if bc_cfg is not None:
            model_cfg = bc_cfg
        bc_init_deploy_sd = extract_deploy_state_dict(bc_sd_raw, model_config=model_cfg)

    ref_anchor_path = eff_ref_anchor or eff_bc_init
    ref_anchor_deploy_sd: dict[str, Tensor] | None = None
    if ref_anchor_path:
        if eff_bc_init and ref_anchor_path == eff_bc_init and bc_init_deploy_sd is not None:
            ref_anchor_deploy_sd = bc_init_deploy_sd
        else:
            ref_sd_raw, ref_cfg = _load_any_v4_state_dict(ref_anchor_path)
            if bc_cfg is None and ref_cfg is not None:
                model_cfg = ref_cfg
            ref_anchor_deploy_sd = extract_deploy_state_dict(ref_sd_raw, model_config=model_cfg)

    if bc_cfg is None and cfg.resume and resumed_cfg_peek is not None:
        model_cfg = resumed_cfg_peek

    model = DanKSv4Net(model_cfg, deploy_only=False).to(device)

    ref_net: DanKSv4Net | None = None
    if float(cfg.ref_kl_coef) > 0.0:
        if ref_anchor_deploy_sd is not None:
            ref_net = DanKSv4Net(model_cfg, deploy_only=True)
            ref_sd_cloned = {
                k: v.detach().cpu().clone() for k, v in ref_anchor_deploy_sd.items()
            }
            ref_net.load_state_dict(ref_sd_cloned, strict=True)
            ref_net.eval()
            _log(
                "Wired ref_model for BC->PPO KL trust region",
                ref_anchor=ref_anchor_path,
                ref_kl_coef=float(cfg.ref_kl_coef),
                ref_kl_coef_end=cfg.ref_kl_coef_end,
                ref_kl_fwd_weight=float(cfg.ref_kl_fwd_weight),
                ref_kl_decay_updates=int(cfg.ref_kl_decay_updates),
                ref_kl_ema_tau=float(cfg.ref_kl_ema_tau),
            )
        elif cfg.resume:
            raise RuntimeError(
                f"Refusing to resume with ref_kl_coef={cfg.ref_kl_coef} because neither "
                "--ref-anchor nor --bc-init is available (also checked run_config.json). "
                "Provide a valid --bc-init / --ref-anchor path or explicitly pass --ref-kl-coef 0.0."
            )
        else:
            _log(
                "WARNING: ref_kl_coef > 0 without --bc-init/--ref-anchor; ref_model=None so reference KL is inactive",
                ref_kl_coef=float(cfg.ref_kl_coef),
                resume=bool(cfg.resume),
            )

    ckpt_mgr = AtomicCheckpointManager(
        local_dir=work_dir,
        remote_dir=drive_dir,
        min_delta=0.0,
        sync_milestones_to_remote=True,
    )
    watchdog = TrainingWatchdog(
        WatchdogConfig(
            max_wr_drawdown=float(cfg.max_wr_drawdown),
            wr_drawdown_patience=int(cfg.wr_drawdown_patience),
            critic_warmup_updates=int(cfg.critic_warmup_updates),
            max_plateau_evals=int(cfg.max_plateau_evals),
            max_change_rate=float(cfg.max_change_rate),
            action_spike_patience=int(cfg.action_spike_patience),
            max_cumulative_change_rate=float(cfg.max_cumulative_change_rate),
        )
    )
    ppo_cfg = PPOConfig(
        actor_lr=float(cfg.actor_lr),
        actor_lr_min=cfg.actor_lr_min,
        actor_lr_decay_updates=int(cfg.actor_lr_decay_updates),
        v_pub_lr=float(cfg.v_pub_lr),
        critic_lr=float(cfg.critic_lr),
        weight_decay=float(cfg.weight_decay),
        critic_weight_decay=float(cfg.critic_weight_decay),
        ppo_epochs=int(cfg.ppo_epochs),
        clip_eps=float(cfg.clip_eps),
        ent_coef=float(cfg.ent_coef),
        belief_coef=float(cfg.belief_coef),
        v_pub_coef=float(cfg.v_pub_coef),
        critic_coef=float(cfg.critic_coef),
        target_kl=cfg.target_kl,
        rollout_temperature=float(cfg.v4_current_temperature),
        ref_kl_coef=float(cfg.ref_kl_coef),
        ref_kl_coef_end=cfg.ref_kl_coef_end,
        ref_kl_fwd_weight=float(cfg.ref_kl_fwd_weight),
        ref_kl_decay_updates=int(cfg.ref_kl_decay_updates),
        ref_kl_ema_tau=float(cfg.ref_kl_ema_tau),
        logit_l2_coef=float(cfg.logit_l2_coef),
        gamma=1.0,
        gae_lambda=0.95,
        max_action_tokens=int(cfg.max_action_tokens),
        max_steps_per_minibatch=int(cfg.max_steps_per_minibatch),
        critic_warmup_updates=int(cfg.critic_warmup_updates),
        critic_warmup_min_updates=int(cfg.critic_warmup_min_updates),
        critic_warmup_target_ev=float(cfg.critic_warmup_target_ev),
        critic_warmup_use_oos_mc=bool(cfg.critic_warmup_use_oos_mc),
        actor_lr_warmup_updates=int(cfg.actor_lr_warmup_updates),
        normalize_adv_by_regime=bool(cfg.normalize_adv_by_regime),
        use_amp=bool(cfg.use_amp and device.type == "cuda"),
        amp_dtype=str(cfg.amp_dtype),
        detach_v_pub=True,
        minibatch_seed=int(cfg.seed),
    )
    trainer = CSRVariableLengthPPOTrainer(
        model,
        ppo_cfg,
        device=device,
        watchdog=watchdog,
        checkpoint_manager=ckpt_mgr,
        ref_model=ref_net,
    )

    pfsp_pool = PFSPPool(
        max_pool_size=int(cfg.pfsp_max_pool_size),
        ema_alpha=float(cfg.pfsp_ema_alpha),
        pool_dir=pfsp_local_dir,
        model_config=model_cfg,
    )

    # Progress state (restored on --resume BEFORE deciding bc_init warmstart and opponent fallbacks).
    games_collected = 0
    next_episode_id = 0
    last_eval_games = 0
    last_pfsp_snapshot_games = 0
    last_milestone_games = 0
    prior_elapsed_s = 0.0
    saved_mode_sched_sd: dict[str, Any] | None = None
    resumed_from: str | None = None

    if cfg.resume:
        try:
            resume_info = trainer.load_latest(restore_rng=True, fallback_to_remote=True)
            resumed_from = str(resume_info["path"])
            user_extra = resume_info.get("user_extra_state") or {}
            _validate_resume_preset(
                str(user_extra["preset"]) if user_extra.get("preset") is not None else None,
                cfg.preset,
            )
            # Re-apply current WatchdogConfig thresholds after restoring checkpoint state
            # (preserving checkpoint critic_warmup_updates so warmup sync stays intact).
            trainer.watchdog.config.max_wr_drawdown = float(cfg.max_wr_drawdown)
            trainer.watchdog.config.wr_drawdown_patience = int(cfg.wr_drawdown_patience)
            trainer.watchdog.config.max_plateau_evals = int(cfg.max_plateau_evals)
            trainer.watchdog.config.max_change_rate = float(cfg.max_change_rate)
            trainer.watchdog.config.action_spike_patience = int(cfg.action_spike_patience)
            trainer.watchdog.config.max_cumulative_change_rate = float(
                cfg.max_cumulative_change_rate
            )
            games_collected = int(user_extra.get("games_collected", 0))
            next_episode_id = int(user_extra.get("next_episode_id", games_collected))
            last_eval_games = int(user_extra.get("last_eval_games", games_collected))
            last_pfsp_snapshot_games = int(
                user_extra.get("last_pfsp_snapshot_games", last_eval_games)
            )
            last_milestone_games = int(user_extra.get("last_milestone_games", games_collected))
            prior_elapsed_s = float(user_extra.get("total_wall_s", 0.0))
            if isinstance(user_extra.get("pfsp_pool"), Mapping):
                pfsp_pool.load_state_dict(user_extra["pfsp_pool"])
                pfsp_pool.max_pool_size = int(cfg.pfsp_max_pool_size)
                pfsp_pool.ema_alpha = float(cfg.pfsp_ema_alpha)
            if isinstance(user_extra.get("mode_scheduler"), Mapping):
                saved_mode_sched_sd = dict(user_extra["mode_scheduler"])
            _log(
                "Resumed training state",
                path=resumed_from,
                update_step=trainer.update_step,
                games_collected=games_collected,
                pfsp_pool_size=len(pfsp_pool),
                best_score=ckpt_mgr.best_score,
            )
        except FileNotFoundError:
            _log("No existing latest_trainer_state.pt found for --resume; starting fresh.")

    # Warm-start from bc_init whenever starting fresh (including --resume on an empty dir!).
    if resumed_from is None and eff_bc_init:
        ws_info = load_warmstart_into_training_model(model, eff_bc_init)
        _log("Warm-started training model from bc_init", path=eff_bc_init, **ws_info)

    # Build/load fixed probe batch AFTER warmstart so fresh runs sample real BC-policy turns (M5.4).
    probe_batch = _load_or_build_probe_batch(
        work_dir=work_dir,
        drive_dir=drive_dir,
        probe_size=int(cfg.probe_size),
        seed=int(cfg.fixed_probe_seed),
        resume=bool(cfg.resume),
        policy_model=(ref_net if ref_net is not None else model),
    )

    # Seed frozen initial BC/anchor probe argmax ONCE under trainer's exact autocast context
    # (single source of truth for acr_vs_bc even when ref_kl_coef == 0 or eval_at_step_zero == False).
    if trainer.initial_probe_argmax is None:
        if ref_net is not None:
            trainer.seed_initial_probe_argmax(probe_batch, anchor_model=ref_net)
        elif ref_anchor_deploy_sd is not None:
            tmp_anchor_net = DanKSv4Net(model_cfg, deploy_only=True).to(device).eval()
            tmp_anchor_net.load_state_dict(
                {k: v.detach().cpu().clone() for k, v in ref_anchor_deploy_sd.items()},
                strict=True,
            )
            try:
                trainer.seed_initial_probe_argmax(probe_batch, anchor_model=tmp_anchor_net)
            finally:
                del tmp_anchor_net
        else:
            trainer.seed_initial_probe_argmax(probe_batch, anchor_model=model)

    # Load fixed HCO partners/opponents & baseline AFTER load_latest / bc_init (never from random init!).
    hco_avg_sd: dict[str, Tensor] = (
        extract_deploy_state_dict(_load_any_v4_state_dict(eff_hco_avg)[0], model_config=model_cfg)
        if eff_hco_avg
        else (bc_init_deploy_sd if bc_init_deploy_sd is not None else model.deploy_state_dict())
    )
    hco_winner_sd: dict[str, Tensor] = (
        extract_deploy_state_dict(_load_any_v4_state_dict(eff_hco_winner)[0], model_config=model_cfg)
        if eff_hco_winner
        else (bc_init_deploy_sd if bc_init_deploy_sd is not None else model.deploy_state_dict())
    )
    baseline_sd: dict[str, Tensor] | None = (
        extract_deploy_state_dict(_load_any_v4_state_dict(eff_baseline)[0], model_config=model_cfg)
        if eff_baseline
        else (bc_init_deploy_sd if bc_init_deploy_sd is not None else model.deploy_state_dict())
    )

    # Dual-anchor + PSRO league pinned PFSPPool seeding on fresh start.
    if resumed_from is None and len(pfsp_pool) == 0:
        seeded_anchors: list[str] = []
        if cfg.seed_pfsp_with_bc and bc_init_deploy_sd is not None:
            pfsp_pool.add_snapshot(
                bc_init_deploy_sd,
                step=0,
                entry_id="pfsp_anchor_bc_init",
                pinned=True,
                metadata={"games_collected": 0, "role": "bc_init_anchor"},
            )
            seeded_anchors.append("bc_init_anchor")
        if cfg.seed_pfsp_with_hco_winner and eff_hco_winner:
            pfsp_pool.add_snapshot(
                hco_winner_sd,
                step=0,
                entry_id="pfsp_anchor_hco_winner",
                pinned=True,
                metadata={"games_collected": 0, "role": "hco_winner_anchor"},
            )
            seeded_anchors.append("hco_winner_anchor")
        for idx, opp_path in enumerate(eff_league_opponents):
            opp_sd_raw, _ = _load_any_v4_state_dict(opp_path)
            opp_deploy_sd = extract_deploy_state_dict(opp_sd_raw, model_config=model_cfg)
            league_eid = f"pfsp_league_{idx}_{_league_ckpt_tag(opp_path)}"
            pfsp_pool.add_snapshot(
                opp_deploy_sd,
                step=0,
                entry_id=league_eid,
                pinned=True,
                metadata={
                    "games_collected": 0,
                    "role": "league_opponent",
                    "source_path": str(opp_path),
                },
            )
            seeded_anchors.append(league_eid)
        if seeded_anchors:
            if pfsp_remote_dir is not None:
                _sync_pfsp_dir(
                    pfsp_local_dir,
                    pfsp_remote_dir,
                    active_names=pfsp_pool.active_checkpoint_filenames(),
                    prune_stale=True,
                )
            _log(
                "Seeded pinned PFSPPool anchors",
                anchors=",".join(seeded_anchors),
                pfsp_pool_size=len(pfsp_pool),
            )

    # Load FCP diverse league partners for RolloutCollector ONLY (Tier-1 eval strictly uses true frozen hco_avg_sd!).
    league_partner_models: list[tuple[str, dict[str, Tensor], float]] = []
    for idx, lp_path in enumerate(eff_league_partners):
        lp_sd_raw, _ = _load_any_v4_state_dict(lp_path)
        lp_deploy_sd = extract_deploy_state_dict(lp_sd_raw, model_config=model_cfg)
        lp_name = f"league_partner_{idx}_{_league_ckpt_tag(lp_path)}"
        league_partner_models.append(
            (lp_name, lp_deploy_sd, float(cfg.league_partner_temperature))
        )
    if league_partner_models:
        _log(
            "Loaded FCP diverse league partners for rollout wild-partner pool",
            partners=",".join(name for name, _, _ in league_partner_models),
            league_partner_prob=float(cfg.league_partner_prob),
            league_partner_temp=float(cfg.league_partner_temperature),
        )

    eff_cpp_rollout_amp = (
        str(cfg.cpp_rollout_amp_dtype)
        if (cfg.use_amp and device.type == "cuda")
        else "fp32"
    )
    eff_eval_amp = (
        str(cfg.eval_amp_dtype)
        if (cfg.use_amp and device.type == "cuda")
        else "fp32"
    )

    rollout_cfg = RolloutConfig(
        backend=cfg.backend,
        num_workers=int(cfg.num_workers),
        envs_per_worker=int(cfg.envs_per_worker),
        max_shm_n=int(cfg.max_shm_n),
        max_batch_wait_ms=float(cfg.max_batch_wait_ms),
        server_device=str(device),
        cpp_num_threads=cfg.cpp_num_threads,
        cpp_amp_dtype=eff_cpp_rollout_amp,
        target_wild_grad_ratio=float(cfg.target_wild_grad_ratio),
        fabledan_vaccine_prob=float(cfg.fabledan_vaccine_prob),
        enable_fabledan_vaccine=bool(cfg.fabledan_vaccine_prob > 0.0),
        fabledan_weights_path=str(cfg.fabledan_weights_path),
        fabledan_source_dir=str(cfg.fabledan_source_dir),
        v4_current_temperature=float(cfg.v4_current_temperature),
        hco_avg_temperature=float(cfg.hco_avg_temperature),
        hco_winner_temperature=float(cfg.hco_winner_temperature),
        pfsp_opp_temperature=float(cfg.pfsp_opp_temperature),
        fabledan_temperature=float(cfg.fabledan_temperature),
        pfsp_server_slots=int(cfg.pfsp_server_slots),
        gamma=1.0,
        gae_lambda=0.95,
        normalize_adv_by_regime=bool(cfg.normalize_adv_by_regime),
        style_profile=str(cfg.style_profile),
        league_partner_prob=float(cfg.league_partner_prob),
        seed=int(cfg.seed) + trainer.update_step * 997,
    )

    session_t0 = time.perf_counter()
    last_save_t = session_t0
    halted = False
    halt_reason: list[str] = []
    updates_this_session = 0
    evals_this_session = 0
    last_eval_summary: dict[str, Any] | None = None

    def _build_extra_state(collector_obj: RolloutCollector | None) -> dict[str, Any]:
        extra: dict[str, Any] = {
            "preset": cfg.preset,
            "run_seed": int(cfg.seed),
            "model_config": model_cfg.to_dict(),
            "games_collected": int(games_collected),
            "next_episode_id": int(next_episode_id),
            "last_eval_games": int(last_eval_games),
            "last_pfsp_snapshot_games": int(last_pfsp_snapshot_games),
            "last_milestone_games": int(last_milestone_games),
            "total_wall_s": float(prior_elapsed_s + (time.perf_counter() - session_t0)),
            "pfsp_pool": pfsp_pool.state_dict(),
        }
        if collector_obj is not None:
            extra["mode_scheduler"] = collector_obj.mode_scheduler.state_dict()
        return extra

    def _save_latest_and_sync(collector_obj: RolloutCollector | None) -> None:
        trainer.save_latest(
            extra_state=_build_extra_state(collector_obj),
            include_rng=True,
            sync_remote=True,
        )
        if remote_metrics_jsonl is not None and metrics_jsonl.is_file():
            _atomic_sync_file(metrics_jsonl, remote_metrics_jsonl)
        if pfsp_remote_dir is not None:
            _sync_pfsp_dir(
                pfsp_local_dir,
                pfsp_remote_dir,
                active_names=pfsp_pool.active_checkpoint_filenames(),
                prune_stale=True,
            )

    def _prune_pfsp_after_rollback() -> None:
        if ckpt_mgr.best_step is None:
            return
        pruned_cnt = pfsp_pool.prune_after_step(int(ckpt_mgr.best_step))
        if pruned_cnt > 0:
            _log(
                "Pruned post-rollback PFSP snapshots",
                best_step=ckpt_mgr.best_step,
                pruned=pruned_cnt,
                pfsp_pool_size=len(pfsp_pool),
            )
            if pfsp_remote_dir is not None:
                _sync_pfsp_dir(
                    pfsp_local_dir,
                    pfsp_remote_dir,
                    active_names=pfsp_pool.active_checkpoint_filenames(),
                    prune_stale=True,
                )

    def _save_halt_diagnostics(
        triggers: list[str],
        source: str,
        extra: Mapping[str, Any],
    ) -> None:
        diag = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "source": source,
            "update_step": int(trainer.update_step),
            "games_collected": int(games_collected),
            "triggers": list(triggers),
            "best_score": ckpt_mgr.best_score,
            "best_step": ckpt_mgr.best_step,
            "details": dict(extra),
        }
        diag_path = work_dir / "halt_diagnostics.json"
        _atomic_save_json(diag_path, diag)
        if drive_dir is not None:
            _atomic_sync_file(diag_path, drive_dir / "halt_diagnostics.json")

    run_cfg_payload = asdict(cfg)
    for k, v in eff_paths.items():
        if v is not None:
            run_cfg_payload[k] = list(v) if isinstance(v, tuple) else v
    _atomic_save_json(work_dir / "run_config.json", run_cfg_payload)
    if drive_dir is not None:
        _atomic_sync_file(work_dir / "run_config.json", drive_dir / "run_config.json")

    # Step-0 Baseline Evaluation BEFORE entering RolloutCollector (avoids dual-SHM contention!).
    if (
        resumed_from is None
        and trainer.update_step == 0
        and games_collected == 0
        and cfg.eval_at_step_zero
    ):
        eval_use_shm_u0 = _resolve_eval_use_shm(cfg, device)
        eval_backend_u0: Literal["cpp_envpool", "shm_gpu", "cpu_workers"] = (
            "shm_gpu"
            if eval_use_shm_u0
            else (
                "cpp_envpool"
                if cfg.backend == "cpp_envpool" and native_bridge.is_native_available()
                else "cpu_workers"
            )
        )
        t1_u0 = run_tier1_online_eval(
            current_model=model,
            hco_avg_model=hco_avg_sd,
            hco_winner_model=hco_winner_sd,
            baseline_model=baseline_sd,
            model_config=model_cfg,
            n_pairs=int(cfg.eval_pairs),
            num_workers=int(cfg.eval_workers),
            use_shm_server=eval_use_shm_u0,
            max_shm_n=int(cfg.max_shm_n),
            server_device=str(device),
            base_seed=EVAL_BASE_SEED,
            hco_avg_temperature=float(cfg.hco_avg_temperature),
            run_fabledan=bool(cfg.eval_fabledan),
            fabledan_weights_path=str(cfg.fabledan_weights_path),
            fabledan_source_dir=str(cfg.fabledan_source_dir),
            run_canary_9=bool(cfg.eval_canary),
            canary_path=cfg.canary_path,
            run_blind=bool(blind_jsonl is not None),
            blind_jsonl_path=blind_jsonl,
            blind_manifest_path=blind_manifest,
            backend=eval_backend_u0,
            amp_dtype=eff_eval_amp,
            cpp_num_threads=cfg.cpp_num_threads,
        )
        evals_this_session += 1
        last_eval_summary = t1_u0

        comp_u0, eval_metrics_u0, eval_row_u0 = _extract_tier1_metrics(
            t1_u0, games_collected=0
        )

        eval_dec_u0 = trainer.on_eval(
            comp_u0,
            eval_metrics_u0,
            probe_batch=probe_batch,
            sync_remote=True,
        )
        saved_best_u0 = bool(eval_dec_u0.metrics.get("saved_best", False))
        raw_acr_delta_u0 = eval_dec_u0.metrics.get("acr_delta")
        if raw_acr_delta_u0 is None:
            raw_acr_delta_u0 = eval_dec_u0.metrics.get("action_change_rate")
        acr_delta_u0 = _finite_round_or_none(raw_acr_delta_u0)
        acr_vs_bc_u0 = _finite_round_or_none(eval_dec_u0.metrics.get("acr_vs_bc"))

        if saved_best_u0:
            best_deploy_local = work_dir / "best_deploy.pt"
            deploy_meta_u0 = {
                "update_step": 0,
                "games_collected": 0,
                **eval_metrics_u0,
            }
            if acr_delta_u0 is not None:
                deploy_meta_u0["acr_delta"] = acr_delta_u0
            if acr_vs_bc_u0 is not None:
                deploy_meta_u0["acr_vs_bc"] = acr_vs_bc_u0
            model.export_deploy_checkpoint(best_deploy_local, metadata=deploy_meta_u0)
            if drive_dir is not None:
                _atomic_sync_file(best_deploy_local, drive_dir / "best_deploy.pt")

        vram_peak_mb_u0 = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        row_u0: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "update_step": 0,
            "games_collected": 0,
            "elapsed_s": round(prior_elapsed_s + (time.perf_counter() - session_t0), 2),
            "collect_wall_s": 0.0,
            "oracle_backfill_s": 0.0,
            "update_wall_s": 0.0,
            "games_per_hour": 0.0,
            "gpu_vram_peak_mb": round(vram_peak_mb_u0, 1),
            "shm_overflow_requests": int(t1_u0.get("shm_overflow_requests", 0)),
            "shm_peak_overflow_n": int(t1_u0.get("shm_peak_overflow_n", 0)),
            "wild_games": 0,
            "self_play_games": 0,
            "vaccine_games": 0,
            "wild_traj_ratio": 0.0,
            "num_steps": 0,
            "num_decision_steps": 0,
            "num_wild_steps": 0,
            "total_action_tokens": 0,
            "in_critic_warmup": bool(trainer.in_critic_warmup),
            "exited_critic_warmup": False,
            "is_finite": True,
            "policy_loss": 0.0,
            "critic_loss": 0.0,
            "v_pub_loss": 0.0,
            "belief_loss": 0.0,
            "oracle_ev": None,
            "oracle_ev_pre": None,
            "oracle_ev_pre_mc": None,
            "v_pub_ev": None,
            "norm_entropy": None,
            "approx_kl": 0.0,
            "ref_kl": 0.0,
            "ref_kl_rev": 0.0,
            "ref_kl_fwd": 0.0,
            "ref_kl_coef": 0.0,
            "logit_l2_loss": 0.0,
            "clip_frac": 0.0,
            "actor_grad_norm": 0.0,
            "critic_grad_norm": 0.0,
            "v_pub_grad_norm": 0.0,
            "actor_lr": float(trainer.current_actor_lr),
            "action_change_rate": acr_delta_u0,
            "acr_delta": acr_delta_u0,
            "acr_vs_bc": acr_vs_bc_u0,
            "watchdog_action": eval_dec_u0.action,
            "watchdog_triggers": list(eval_dec_u0.triggers),
            **eval_row_u0,
            "saved_best": saved_best_u0,
            "pfsp_pool_size": len(pfsp_pool),
            "style_profile": str(cfg.style_profile),
            "shaping_abs_mean": 0.0,
            "active_wild_partner": "hco_avg",
        }
        _append_jsonl_row(metrics_jsonl, row_u0)
        if remote_metrics_jsonl is not None and metrics_jsonl.is_file():
            _atomic_sync_file(metrics_jsonl, remote_metrics_jsonl)
        _log(
            "u=00000 BASELINE EVAL",
            comp=row_u0["composite_score"],
            eval_wr=row_u0["eval_wr"],
            wf_wr=row_u0["wild_fabledan_wr"],
            tf_wr=row_u0["fabledan_wr"],
            base_wr=row_u0["baseline_wr"],
            bean_ev=row_u0["eval_bean_ev"],
            canary=row_u0["canary_pass_rate"],
            blind_top1=row_u0["blind_top1_acc"],
            saved_best=saved_best_u0,
            pfsp=len(pfsp_pool),
            wd=eval_dec_u0.action,
        )
        if eval_dec_u0.action == "halt":
            halted = True
            halt_reason = list(eval_dec_u0.triggers)
            _save_halt_diagnostics(
                halt_reason,
                source="eval_step_zero",
                extra=eval_metrics_u0,
            )
            _save_latest_and_sync(None)
            _log(
                "WATCHDOG HALT on u=00000 BASELINE EVAL — stopping immediately",
                triggers=halt_reason,
            )
        else:
            _save_latest_and_sync(None)
            last_save_t = time.perf_counter()

    if not halted:
        with RolloutCollector(
            current_model=model,
            model_config=model_cfg,
            hco_avg_model=hco_avg_sd,
            hco_winner_model=hco_winner_sd,
            league_partner_models=league_partner_models or None,
            config=rollout_cfg,
        ) as collector:
            if saved_mode_sched_sd is not None:
                collector.mode_scheduler.load_state_dict(saved_mode_sched_sd)
                collector.mode_scheduler.set_target_wild_grad_ratio(
                    float(cfg.target_wild_grad_ratio)
                )

            try:
                while games_collected < int(cfg.target_games):
                    remaining = int(cfg.target_games) - games_collected
                    gpu = (
                        int(cfg.critic_warmup_games_per_update)
                        if (
                            trainer.in_critic_warmup
                            and cfg.critic_warmup_games_per_update is not None
                        )
                        else int(cfg.games_per_update)
                    )
                    min_tail = min(gpu, max(32, gpu // 2))
                    if remaining < min_tail and int(cfg.target_games) >= gpu:
                        batch_games = gpu
                    else:
                        batch_games = min(gpu, remaining)

                    # 1. Collect rollouts (wild + self-play/PFSP league) -> GPU OracleCritic backfill -> GAE
                    buffer, c_stats = collector.collect(
                        batch_games,
                        oracle_model=model,
                        oracle_device=device,
                        pfsp_pool=pfsp_pool,
                        episode_id_start=next_episode_id,
                    )
                    games_collected += int(c_stats["games"])
                    next_episode_id += int(c_stats["games"])

                    # 2. Variable-length CSR PPO update (probe_batch evaluated across full eval windows
                    #    in on_eval() to prevent single-update LR-ramp false-positive action-lock halts).
                    t_upd0 = time.perf_counter()
                    upd = trainer.update(buffer, probe_batch=None)
                    upd_wall_s = time.perf_counter() - t_upd0
                    updates_this_session += 1
                    force_sync_now = False
                    did_update_rollback = False

                    # 3. Hot-reload updated v4_current deploy weights into inference server / workers
                    if upd.is_finite:
                        collector.update_policy_weights(model)

                    total_step_s = float(c_stats["wall_time_s"]) + upd_wall_s
                    total_elapsed_s = prior_elapsed_s + (time.perf_counter() - session_t0)
                    games_per_hour = (
                        float(c_stats["games"]) / max(total_step_s, 1e-6) * 3600.0
                    )
                    vram_peak_mb = (
                        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
                        if device.type == "cuda"
                        else 0.0
                    )

                    # Prepare telemetry row
                    row: dict[str, Any] = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "update_step": int(trainer.update_step),
                        "games_collected": int(games_collected),
                        "elapsed_s": round(total_elapsed_s, 2),
                        "collect_wall_s": round(float(c_stats["wall_time_s"]), 3),
                        "oracle_backfill_s": round(float(c_stats["oracle_backfill_s"]), 4),
                        "update_wall_s": round(upd_wall_s, 3),
                        "games_per_hour": round(games_per_hour, 1),
                        "gpu_vram_peak_mb": round(vram_peak_mb, 1),
                        "shm_overflow_requests": int(c_stats.get("shm_overflow_requests", 0)),
                        "shm_peak_overflow_n": int(c_stats.get("shm_peak_overflow_n", 0)),
                        "wild_games": int(c_stats["wild_games"]),
                        "self_play_games": int(c_stats["self_play_games"]),
                        "vaccine_games": int(c_stats["vaccine_games"]),
                        "wild_traj_ratio": round(float(c_stats["wild_traj_ratio"]), 4),
                        "num_steps": int(upd.num_steps),
                        "num_decision_steps": int(upd.num_decision_steps),
                        "num_wild_steps": int(upd.num_wild_steps),
                        "total_action_tokens": int(c_stats["total_action_tokens"]),
                        "in_critic_warmup": bool(upd.in_critic_warmup),
                        "exited_critic_warmup": bool(upd.exited_critic_warmup),
                        "is_finite": bool(upd.is_finite),
                        "policy_loss": round(float(upd.policy_loss), 6),
                        "critic_loss": round(float(upd.critic_loss), 6),
                        "v_pub_loss": round(float(upd.v_pub_loss), 6),
                        "belief_loss": round(float(upd.belief_loss), 6),
                        "oracle_ev": round(float(upd.oracle_ev), 5),
                        "oracle_ev_pre": round(float(upd.oracle_ev_pre), 5),
                        "oracle_ev_pre_mc": round(float(upd.oracle_ev_pre_mc), 5),
                        "v_pub_ev": round(float(upd.v_pub_ev), 5),
                        "norm_entropy": round(float(upd.norm_entropy), 5),
                        "approx_kl": round(float(upd.approx_kl), 6),
                        "ref_kl": round(float(upd.ref_kl), 6),
                        "ref_kl_rev": round(float(getattr(upd, "ref_kl_rev", 0.0)), 6),
                        "ref_kl_fwd": round(float(getattr(upd, "ref_kl_fwd", 0.0)), 6),
                        "ref_kl_coef": round(float(upd.ref_kl_coef_used), 6),
                        "logit_l2_loss": round(float(upd.logit_l2_loss), 6),
                        "clip_frac": round(float(upd.clip_frac), 5),
                        "actor_grad_norm": round(float(upd.actor_grad_norm), 5),
                        "critic_grad_norm": round(float(upd.critic_grad_norm), 5),
                        "v_pub_grad_norm": round(float(upd.v_pub_grad_norm), 5),
                        "actor_lr": float(upd.actor_lr),
                        "action_change_rate": (
                            None
                            if upd.action_change_rate is None
                            else round(float(upd.action_change_rate), 5)
                        ),
                        "acr_delta": (
                            None
                            if upd.action_change_rate is None
                            else round(float(upd.action_change_rate), 5)
                        ),
                        "acr_vs_bc": None,
                        "watchdog_action": upd.watchdog_decision.action,
                        "watchdog_triggers": list(upd.watchdog_decision.triggers),
                        "eval_wr": None,
                        "eval_bean_ev": None,
                        "eval_wr_ci95": None,
                        "eval_bean_ev_ci95": None,
                        "wild_fabledan_wr": None,
                        "fabledan_wr": None,
                        "baseline_wr": None,
                        "composite_score": None,
                        "canary_pass_rate": None,
                        "blind_top1_acc": None,
                        "blind_nll": None,
                        "blind_ece": None,
                        "blind_bomb_rate": None,
                        "blind_pass_rate": None,
                        "blind_sf_rate": None,
                        "saved_best": False,
                        "pfsp_pool_size": len(pfsp_pool),
                        "style_profile": str(c_stats.get("style_profile", cfg.style_profile)),
                        "shaping_abs_mean": round(
                            float(c_stats.get("shaping_abs_mean", 0.0)), 6
                        ),
                        "active_wild_partner": str(
                            c_stats.get("active_wild_partner_name", "hco_avg")
                        ),
                    }

                    # 4. Handle immediate Watchdog halt or rollback from PPO update
                    if upd.watchdog_decision.action == "halt" or not upd.is_finite:
                        halted = True
                        halt_reason = list(upd.watchdog_decision.triggers)
                        _append_jsonl_row(metrics_jsonl, row)
                        _save_halt_diagnostics(
                            halt_reason,
                            source="update",
                            extra={"non_finite_reason": upd.non_finite_reason},
                        )
                        _save_latest_and_sync(collector)
                        _log(
                            "WATCHDOG HALT on update — stopping immediately",
                            step=trainer.update_step,
                            triggers=halt_reason,
                        )
                        break
                    if upd.watchdog_decision.action == "rollback_and_reduce_lr":
                        trainer.rollback_to_best()
                        collector.update_policy_weights(model)
                        _prune_pfsp_after_rollback()
                        did_update_rollback = True
                        force_sync_now = True
                        row["pfsp_pool_size"] = len(pfsp_pool)
                        _log(
                            "WATCHDOG ROLLBACK & LR REDUCE on update",
                            step=trainer.update_step,
                            triggers=upd.watchdog_decision.triggers,
                            new_actor_lr=trainer.current_actor_lr,
                        )

                    # 5. Periodic Tier-1 Fast Online Eval (ZERO NewRet!)
                    should_eval = (
                        (games_collected - last_eval_games) >= int(cfg.eval_every_games)
                        or games_collected >= int(cfg.target_games)
                    )
                    if should_eval:
                        eval_use_shm_cur = _resolve_eval_use_shm(cfg, device)
                        eval_backend_cur: Literal["cpp_envpool", "shm_gpu", "cpu_workers"] = (
                            "shm_gpu"
                            if eval_use_shm_cur
                            else (
                                "cpp_envpool"
                                if cfg.backend == "cpp_envpool"
                                and native_bridge.is_native_available()
                                else "cpu_workers"
                            )
                        )
                        t1_res = run_tier1_online_eval(
                            current_model=model,
                            hco_avg_model=hco_avg_sd,
                            hco_winner_model=hco_winner_sd,
                            baseline_model=baseline_sd,
                            model_config=model_cfg,
                            n_pairs=int(cfg.eval_pairs),
                            num_workers=int(cfg.eval_workers),
                            use_shm_server=eval_use_shm_cur,
                            max_shm_n=int(cfg.max_shm_n),
                            server_device=str(device),
                            base_seed=EVAL_BASE_SEED,
                            hco_avg_temperature=float(cfg.hco_avg_temperature),
                            run_fabledan=bool(cfg.eval_fabledan),
                            fabledan_weights_path=str(cfg.fabledan_weights_path),
                            fabledan_source_dir=str(cfg.fabledan_source_dir),
                            run_canary_9=bool(cfg.eval_canary),
                            canary_path=cfg.canary_path,
                            run_blind=bool(blind_jsonl is not None),
                            blind_jsonl_path=blind_jsonl,
                            blind_manifest_path=blind_manifest,
                            backend=eval_backend_cur,
                            amp_dtype=eff_eval_amp,
                            cpp_num_threads=cfg.cpp_num_threads,
                        )
                        last_eval_games = games_collected
                        evals_this_session += 1
                        last_eval_summary = t1_res

                        composite_score, eval_metrics_flat, eval_row_fields = (
                            _extract_tier1_metrics(
                                t1_res, games_collected=int(games_collected)
                            )
                        )

                        eval_dec = trainer.on_eval(
                            composite_score,
                            eval_metrics_flat,
                            probe_batch=probe_batch,
                            sync_remote=True,
                        )
                        saved_best = bool(eval_dec.metrics.get("saved_best", False))
                        raw_acr_delta = eval_dec.metrics.get("acr_delta")
                        if raw_acr_delta is None:
                            raw_acr_delta = eval_dec.metrics.get("action_change_rate")
                        acr_delta = _finite_round_or_none(raw_acr_delta)
                        acr_vs_bc = _finite_round_or_none(eval_dec.metrics.get("acr_vs_bc"))

                        if saved_best:
                            best_deploy_local = work_dir / "best_deploy.pt"
                            deploy_meta = {
                                "update_step": int(trainer.update_step),
                                "games_collected": int(games_collected),
                                **eval_metrics_flat,
                            }
                            if acr_delta is not None:
                                deploy_meta["acr_delta"] = acr_delta
                            if acr_vs_bc is not None:
                                deploy_meta["acr_vs_bc"] = acr_vs_bc
                            model.export_deploy_checkpoint(
                                best_deploy_local, metadata=deploy_meta
                            )
                            if drive_dir is not None:
                                _atomic_sync_file(best_deploy_local, drive_dir / "best_deploy.pt")

                        if eval_dec.action == "rollback_and_reduce_lr":
                            collector.update_policy_weights(model)
                            _prune_pfsp_after_rollback()
                            force_sync_now = True
                            _log(
                                "WATCHDOG ROLLBACK & LR REDUCE",
                                step=trainer.update_step,
                                triggers=eval_dec.triggers,
                                new_actor_lr=trainer.current_actor_lr,
                            )

                        # PFSP Admission Gate: admit non-blocking, non-regressed snapshots
                        # (pure cumulative_drift_vs_bc_warn never freezes PFSPPool; ACR spikes,
                        # locks, drawdown warns, rollbacks, and halts still strictly block).
                        best_comp = ckpt_mgr.best_score
                        pfsp_cadence_ok = (
                            cfg.pfsp_snapshot_every_games is None
                            or int(cfg.pfsp_snapshot_every_games) <= 0
                            or (games_collected - last_pfsp_snapshot_games)
                            >= int(cfg.pfsp_snapshot_every_games)
                        )
                        admit_pfsp = (
                            pfsp_cadence_ok
                            and (not did_update_rollback)
                            and (not is_blocking_eval_decision(eval_dec))
                            and (
                                best_comp is None
                                or composite_score
                                >= float(best_comp) - float(cfg.pfsp_admit_max_drop)
                            )
                        )
                        if admit_pfsp:
                            pfsp_pool.add_snapshot(
                                model,
                                step=trainer.update_step,
                                metadata={
                                    "games_collected": int(games_collected),
                                    "composite_score": composite_score,
                                    "eval_wr": eval_metrics_flat["eval_wr"],
                                    "eval_bean_ev": eval_metrics_flat["eval_bean_ev"],
                                },
                            )
                            last_pfsp_snapshot_games = games_collected
                            if pfsp_remote_dir is not None:
                                _sync_pfsp_dir(
                                    pfsp_local_dir,
                                    pfsp_remote_dir,
                                    active_names=pfsp_pool.active_checkpoint_filenames(),
                                    prune_stale=True,
                                )

                        row.update(
                            {
                                "action_change_rate": acr_delta,
                                "acr_delta": acr_delta,
                                "acr_vs_bc": acr_vs_bc,
                                **eval_row_fields,
                                "saved_best": saved_best,
                                "watchdog_action": eval_dec.action,
                                "watchdog_triggers": list(eval_dec.triggers),
                                "pfsp_pool_size": len(pfsp_pool),
                            }
                        )

                        if eval_dec.action == "halt":
                            halted = True
                            halt_reason = list(eval_dec.triggers)
                            _append_jsonl_row(metrics_jsonl, row)
                            _save_halt_diagnostics(
                                halt_reason,
                                source="eval",
                                extra=eval_metrics_flat,
                            )
                            _save_latest_and_sync(collector)
                            _log(
                                "WATCHDOG HALT on eval — stopping immediately",
                                step=trainer.update_step,
                                triggers=halt_reason,
                            )
                            break

                        force_sync_now = True

                    # 6. Periodic immutable milestone snapshot
                    if (games_collected - last_milestone_games) >= int(cfg.milestone_every_games):
                        last_milestone_games = games_collected
                        try:
                            ckpt_mgr.save_milestone(
                                step=trainer.update_step,
                                model=model,
                                metrics={
                                    "games_collected": int(games_collected),
                                    "oracle_ev": float(upd.oracle_ev),
                                    "oracle_ev_pre": float(upd.oracle_ev_pre),
                                    "v_pub_ev": float(upd.v_pub_ev),
                                },
                                sync_remote=True,
                            )
                        except FileExistsError:
                            pass

                    # 7. Append JSONL telemetry & log concise progress
                    _append_jsonl_row(metrics_jsonl, row)
                    _log(
                        f"u={trainer.update_step:05d} games={games_collected}/{cfg.target_games}",
                        gph=f"{games_per_hour:.0f}",
                        o_ev=f"{upd.oracle_ev:.3f}",
                        o_oos=f"{upd.oracle_ev_pre:.3f}",
                        o_mc=f"{upd.oracle_ev_pre_mc:.3f}",
                        v_ev=f"{upd.v_pub_ev:.3f}",
                        ent=f"{upd.norm_entropy:.3f}",
                        kl=f"{upd.approx_kl:.4f}",
                        rkl=f"{upd.ref_kl:.4f}",
                        comp=row["composite_score"],
                        eval_wr=row["eval_wr"],
                        bean_ev=row["eval_bean_ev"],
                        pfsp=len(pfsp_pool),
                        wd=row["watchdog_action"],
                    )

                    # 8. Immediate sync after Tier-1 eval / Watchdog rollback, else time-based atomic sync
                    now_t = time.perf_counter()
                    if force_sync_now or (now_t - last_save_t) >= float(cfg.save_every_minutes) * 60.0:
                        _save_latest_and_sync(collector)
                        last_save_t = now_t

                # Guaranteed clean final_deploy.pt export & final save_latest at loop exit
                if not halted:
                    if games_collected >= int(cfg.target_games):
                        final_deploy_local = work_dir / "final_deploy.pt"
                        rollback_cnt = int(getattr(trainer.watchdog, "rollbacks_used", 0))
                        final_deploy_meta: dict[str, Any] = {
                            "preset": cfg.preset,
                            "style_profile": str(cfg.style_profile),
                            "update_step": int(trainer.update_step),
                            "games_collected": int(games_collected),
                            "best_score": ckpt_mgr.best_score,
                            "best_step": ckpt_mgr.best_step,
                            "rollback_count": rollback_cnt,
                        }
                        model.export_deploy_checkpoint(
                            final_deploy_local, metadata=final_deploy_meta
                        )
                        if drive_dir is not None:
                            _atomic_sync_file(final_deploy_local, drive_dir / "final_deploy.pt")
                        if cfg.style_profile != "balanced" and rollback_cnt > 0:
                            _log(
                                "WARNING: Non-balanced style bot finished with watchdog rollbacks; verify style divergence",
                                style_profile=str(cfg.style_profile),
                                rollback_count=rollback_cnt,
                                update_step=trainer.update_step,
                            )
                        _log(
                            "Exported final_deploy.pt",
                            path=str(final_deploy_local),
                            update_step=trainer.update_step,
                            games_collected=games_collected,
                            rollback_count=rollback_cnt,
                        )
                    _save_latest_and_sync(collector)
            except KeyboardInterrupt:
                _log("KeyboardInterrupt caught — performing atomic save_latest() before exit...")
                _save_latest_and_sync(collector)
                raise

    total_wall_s = prior_elapsed_s + (time.perf_counter() - session_t0)
    return {
        "preset": cfg.preset,
        "work_dir": str(work_dir),
        "drive_dir": str(drive_dir) if drive_dir is not None else None,
        "resumed_from": resumed_from,
        "update_step": int(trainer.update_step),
        "updates_this_session": int(updates_this_session),
        "games_collected": int(games_collected),
        "evals_this_session": int(evals_this_session),
        "halted": bool(halted),
        "halt_reason": list(halt_reason),
        "best_score": ckpt_mgr.best_score,
        "best_step": ckpt_mgr.best_step,
        "best_deploy_path": (
            str(work_dir / "best_deploy.pt")
            if (work_dir / "best_deploy.pt").is_file()
            else None
        ),
        "final_deploy_path": (
            str(work_dir / "final_deploy.pt")
            if (work_dir / "final_deploy.pt").is_file()
            else None
        ),
        "latest_path": (
            str(ckpt_mgr.latest_path) if ckpt_mgr.latest_path.is_file() else None
        ),
        "metrics_jsonl": str(metrics_jsonl),
        "pfsp_pool_size": len(pfsp_pool),
        "total_wall_s": round(total_wall_s, 3),
        "last_eval": last_eval_summary,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="DanKS v4 Unified Resumable RL Driver (Colab L4 & Local Smoke)."
    )
    ap.add_argument(
        "--preset",
        choices=(
            "smoke_local",
            "phase25_l4_50k",
            "phase3_l4_500k",
            "phase3_l4_1m",
            "phase3_l4_v2_500k",
            "phase3_l4_gen2_500k",
            "phase3_l4_gen2b_500k",
            "phase3_l4_v45_500k",
            "phase3_l4_v45_style_aggro",
            "phase3_l4_v45_style_control",
            "phase3_l4_v45_style_exploiter",
            "phase3_l4_v45_league_500k",
        ),
        default="phase25_l4_50k",
    )
    ap.add_argument("--bc-init", type=str, default=None)
    ap.add_argument("--ref-anchor", type=str, default=None)
    ap.add_argument("--hco-avg", type=str, default=None)
    ap.add_argument("--hco-winner", type=str, default=None)
    ap.add_argument("--baseline", type=str, default=None)
    ap.add_argument("--work-dir", type=str, default=None)
    ap.add_argument("--drive-dir", type=str, default=None)

    ap.add_argument("--target-games", type=int, default=None)
    ap.add_argument("--games-per-update", type=int, default=None)
    ap.add_argument("--eval-every-games", type=int, default=None)
    ap.add_argument("--eval-pairs", type=int, default=None)
    ap.add_argument("--milestone-every-games", type=int, default=None)
    ap.add_argument("--save-every-minutes", type=float, default=None)

    ap.add_argument(
        "--backend",
        choices=("cpp_envpool", "shm_gpu", "cpu_workers"),
        default=None,
    )
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--envs-per-worker", type=int, default=None)
    ap.add_argument("--max-shm-n", type=int, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--cpp-threads", type=int, default=None)
    ap.add_argument(
        "--cpp-rollout-amp-dtype",
        choices=("auto", "fp32", "bf16", "fp16"),
        default=None,
    )
    ap.add_argument(
        "--eval-amp-dtype",
        choices=("auto", "fp32", "bf16", "fp16"),
        default=None,
    )
    ap.add_argument("--skip-native-parity-guard", action="store_true")

    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fixed-probe-seed", type=int, default=None)
    ap.add_argument("--probe-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)

    ap.add_argument("--actor-lr", type=float, default=None)
    ap.add_argument("--actor-lr-min", type=float, default=None)
    ap.add_argument("--actor-lr-decay-updates", type=int, default=None)
    ap.add_argument("--v-pub-lr", type=float, default=None)
    ap.add_argument("--critic-lr", type=float, default=None)
    ap.add_argument("--critic-weight-decay", type=float, default=None)
    ap.add_argument("--ppo-epochs", type=int, default=None)
    ap.add_argument("--ent-coef", type=float, default=None)
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--ref-kl-coef", type=float, default=None)
    ap.add_argument("--ref-kl-coef-end", type=float, default=None)
    ap.add_argument("--ref-kl-fwd-weight", type=float, default=None)
    ap.add_argument("--ref-kl-decay-updates", type=int, default=None)
    ap.add_argument("--ref-kl-ema-tau", type=float, default=None)
    ap.add_argument("--logit-l2-coef", type=float, default=None)
    ap.add_argument("--critic-warmup-updates", type=int, default=None)
    ap.add_argument("--critic-warmup-min-updates", type=int, default=None)
    ap.add_argument("--critic-warmup-target-ev", type=float, default=None)
    ap.add_argument("--critic-warmup-games-per-update", type=int, default=None)
    ap.add_argument(
        "--critic-warmup-use-oos-mc",
        dest="critic_warmup_use_oos_mc",
        action="store_true",
        default=None,
    )
    ap.add_argument(
        "--no-critic-warmup-use-oos-mc",
        dest="critic_warmup_use_oos_mc",
        action="store_false",
    )
    ap.add_argument(
        "--normalize-adv-by-regime",
        dest="normalize_adv_by_regime",
        action="store_true",
        default=None,
    )
    ap.add_argument(
        "--no-normalize-adv-by-regime",
        dest="normalize_adv_by_regime",
        action="store_false",
    )

    ap.add_argument("--target-wild-grad-ratio", type=float, default=None)
    ap.add_argument("--fabledan-vaccine-prob", type=float, default=None)
    ap.add_argument("--fabledan-weights", type=str, default=None)
    ap.add_argument("--fabledan-source", type=str, default=None)
    ap.add_argument("--v4-current-temp", type=float, default=None)
    ap.add_argument("--hco-avg-temp", type=float, default=None)
    ap.add_argument("--hco-winner-temp", type=float, default=None)
    ap.add_argument("--pfsp-opp-temp", type=float, default=None)
    ap.add_argument("--fabledan-temp", type=float, default=None)
    ap.add_argument("--pfsp-max-pool-size", type=int, default=None)
    ap.add_argument("--pfsp-snapshot-every-games", type=int, default=None)
    ap.add_argument("--pfsp-ema-alpha", type=float, default=None)
    ap.add_argument("--pfsp-admit-max-drop", type=float, default=None)
    ap.add_argument("--max-wr-drawdown", type=float, default=None)
    ap.add_argument("--wr-drawdown-patience", type=int, default=None)
    ap.add_argument("--max-plateau-evals", type=int, default=None)
    ap.add_argument("--max-cumulative-change-rate", type=float, default=None)

    ap.add_argument(
        "--style-profile",
        choices=VALID_STYLE_PROFILES,
        default=None,
    )
    ap.add_argument("--league-opponents", nargs="*", type=str, default=None)
    ap.add_argument("--league-partners", nargs="*", type=str, default=None)
    ap.add_argument("--league-partner-prob", type=float, default=None)
    ap.add_argument("--league-partner-temp", type=float, default=None)

    ap.add_argument(
        "--eval-at-step-zero", dest="eval_at_step_zero", action="store_true", default=None
    )
    ap.add_argument(
        "--no-eval-at-step-zero", dest="eval_at_step_zero", action="store_false"
    )
    ap.add_argument(
        "--seed-pfsp-with-bc", dest="seed_pfsp_with_bc", action="store_true", default=None
    )
    ap.add_argument(
        "--no-seed-pfsp-with-bc", dest="seed_pfsp_with_bc", action="store_false"
    )
    ap.add_argument(
        "--seed-pfsp-with-hco-winner",
        dest="seed_pfsp_with_hco_winner",
        action="store_true",
        default=None,
    )
    ap.add_argument(
        "--no-seed-pfsp-with-hco-winner",
        dest="seed_pfsp_with_hco_winner",
        action="store_false",
    )
    ap.add_argument("--eval-workers", type=int, default=None)
    ap.add_argument("--eval-use-shm", dest="eval_use_shm", action="store_true", default=None)
    ap.add_argument("--no-eval-use-shm", dest="eval_use_shm", action="store_false")
    ap.add_argument("--canary-path", type=str, default=None)
    ap.add_argument("--blind-path", type=str, default=None)
    ap.add_argument("--manifest-path", type=str, default=None)
    ap.add_argument("--eval-fabledan", dest="eval_fabledan", action="store_true", default=None)
    ap.add_argument("--no-eval-fabledan", dest="eval_fabledan", action="store_false")
    ap.add_argument("--eval-canary", dest="eval_canary", action="store_true", default=None)
    ap.add_argument("--no-eval-canary", dest="eval_canary", action="store_false")
    ap.add_argument("--eval-blind", dest="eval_blind", action="store_true", default=None)
    ap.add_argument("--no-eval-blind", dest="eval_blind", action="store_false")
    return ap


def config_from_cli_args(argv: list[str] | None = None) -> RLTrainConfig:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    cfg = make_preset_config(args.preset)

    overrides: dict[str, Any] = {
        "bc_init": args.bc_init,
        "ref_anchor": args.ref_anchor,
        "hco_avg": args.hco_avg,
        "hco_winner": args.hco_winner,
        "baseline": args.baseline,
        "work_dir": args.work_dir,
        "drive_dir": args.drive_dir,
        "target_games": args.target_games,
        "games_per_update": args.games_per_update,
        "eval_every_games": args.eval_every_games,
        "eval_pairs": args.eval_pairs,
        "milestone_every_games": args.milestone_every_games,
        "save_every_minutes": args.save_every_minutes,
        "backend": args.backend,
        "num_workers": args.num_workers,
        "envs_per_worker": args.envs_per_worker,
        "max_shm_n": args.max_shm_n,
        "device": args.device,
        "cpp_num_threads": args.cpp_threads,
        "cpp_rollout_amp_dtype": args.cpp_rollout_amp_dtype,
        "eval_amp_dtype": args.eval_amp_dtype,
        "fixed_probe_seed": args.fixed_probe_seed,
        "probe_size": args.probe_size,
        "seed": args.seed,
        "actor_lr": args.actor_lr,
        "actor_lr_min": args.actor_lr_min,
        "actor_lr_decay_updates": args.actor_lr_decay_updates,
        "v_pub_lr": args.v_pub_lr,
        "critic_lr": args.critic_lr,
        "critic_weight_decay": args.critic_weight_decay,
        "ppo_epochs": args.ppo_epochs,
        "ent_coef": args.ent_coef,
        "target_kl": args.target_kl,
        "ref_kl_coef": args.ref_kl_coef,
        "ref_kl_coef_end": args.ref_kl_coef_end,
        "ref_kl_fwd_weight": args.ref_kl_fwd_weight,
        "ref_kl_decay_updates": args.ref_kl_decay_updates,
        "ref_kl_ema_tau": args.ref_kl_ema_tau,
        "logit_l2_coef": args.logit_l2_coef,
        "critic_warmup_updates": args.critic_warmup_updates,
        "critic_warmup_min_updates": args.critic_warmup_min_updates,
        "critic_warmup_target_ev": args.critic_warmup_target_ev,
        "critic_warmup_use_oos_mc": args.critic_warmup_use_oos_mc,
        "critic_warmup_games_per_update": args.critic_warmup_games_per_update,
        "normalize_adv_by_regime": args.normalize_adv_by_regime,
        "target_wild_grad_ratio": args.target_wild_grad_ratio,
        "fabledan_vaccine_prob": args.fabledan_vaccine_prob,
        "fabledan_weights_path": args.fabledan_weights,
        "fabledan_source_dir": args.fabledan_source,
        "v4_current_temperature": args.v4_current_temp,
        "hco_avg_temperature": args.hco_avg_temp,
        "hco_winner_temperature": args.hco_winner_temp,
        "pfsp_opp_temperature": args.pfsp_opp_temp,
        "fabledan_temperature": args.fabledan_temp,
        "pfsp_max_pool_size": args.pfsp_max_pool_size,
        "pfsp_snapshot_every_games": args.pfsp_snapshot_every_games,
        "pfsp_ema_alpha": args.pfsp_ema_alpha,
        "pfsp_admit_max_drop": args.pfsp_admit_max_drop,
        "max_wr_drawdown": args.max_wr_drawdown,
        "wr_drawdown_patience": args.wr_drawdown_patience,
        "max_plateau_evals": args.max_plateau_evals,
        "max_cumulative_change_rate": args.max_cumulative_change_rate,
        "style_profile": args.style_profile,
        "league_opponents": (
            tuple(args.league_opponents) if args.league_opponents is not None else None
        ),
        "league_partners": (
            tuple(args.league_partners) if args.league_partners is not None else None
        ),
        "league_partner_prob": args.league_partner_prob,
        "league_partner_temperature": args.league_partner_temp,
        "eval_at_step_zero": args.eval_at_step_zero,
        "seed_pfsp_with_bc": args.seed_pfsp_with_bc,
        "seed_pfsp_with_hco_winner": args.seed_pfsp_with_hco_winner,
        "eval_workers": args.eval_workers,
        "eval_use_shm": args.eval_use_shm,
        "canary_path": args.canary_path,
        "blind_path": args.blind_path,
        "manifest_path": args.manifest_path,
        "eval_fabledan": args.eval_fabledan,
        "eval_canary": args.eval_canary,
        "eval_blind": args.eval_blind,
    }
    for k, v in overrides.items():
        if v is not None:
            setattr(cfg, k, v)
    cfg.resume = bool(args.resume)
    cfg.skip_native_parity_guard = bool(args.skip_native_parity_guard)
    cfg.__post_init__()
    return cfg


def main(argv: list[str] | None = None) -> dict[str, Any]:
    cfg = config_from_cli_args(argv)
    summary = run_rl_training(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


__all__ = [
    "RLTrainConfig",
    "build_arg_parser",
    "build_fixed_probe_batch",
    "compute_composite_eval_score",
    "config_from_cli_args",
    "load_warmstart_into_training_model",
    "make_preset_config",
    "run_rl_training",
    "run_startup_native_parity_guard",
]


if __name__ == "__main__":
    main()
