"""Anti-burn auto circuit-breaker watchdog and atomic protected checkpoint manager.

Components:
- ``TrainingWatchdog``: stateful monitor evaluating 6 circuit breakers after every
  update/eval event (NaN/Inf, eval WR drawdown, plateau stall, normalized entropy
  collapse/explosion, post-warmup OracleCritic EV floor, action-change-rate lock/spike)
  with full ``state_dict()`` / ``load_state_dict()`` support for Drive resume.
- ``AtomicCheckpointManager``: crash-safe atomic checkpointing (``.tmp`` -> ``fsync``
  -> ``os.replace``) across local SSD and optional remote Drive mount, maintaining
  strictly separate ``latest_trainer_state.pt``, protected ``best_model.pt``, and
  immutable ``milestones/u{step:06d}.pt``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Literal
import uuid

import numpy as np
import torch
from torch import nn

WatchdogAction = Literal["continue", "warn", "rollback_and_reduce_lr", "halt"]

_SYNC_CHUNK_BYTES = 4 * 1024 * 1024


def _is_finite_value(val: Any) -> bool:
    """Return True iff scalar, NumPy array, or PyTorch tensor contains only finite numbers."""
    if isinstance(val, torch.Tensor):
        if val.numel() == 0:
            return True
        return bool(torch.isfinite(val).all().item())
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return True
        return bool(np.isfinite(val).all())
    try:
        return math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _to_int_list(arr: Sequence[int] | np.ndarray | torch.Tensor) -> list[int]:
    if isinstance(arr, torch.Tensor):
        flat = arr.detach().cpu().reshape(-1).tolist()
        return [int(x) for x in flat]
    if isinstance(arr, np.ndarray):
        flat = arr.reshape(-1).tolist()
        return [int(x) for x in flat]
    return [int(x) for x in arr]


def compute_action_change_rate(
    prev_argmax: Sequence[int] | np.ndarray | torch.Tensor,
    curr_argmax: Sequence[int] | np.ndarray | torch.Tensor,
) -> float:
    """Compute fraction of reference probe states whose argmax action changed."""
    prev_list = _to_int_list(prev_argmax)
    curr_list = _to_int_list(curr_argmax)
    if len(prev_list) != len(curr_list):
        raise ValueError(
            f"Probe argmax lengths disagree: prev={len(prev_list)} vs curr={len(curr_list)}"
        )
    if not prev_list:
        raise ValueError("Probe argmax sequence must be non-empty")
    changed = sum(1 for a, b in zip(prev_list, curr_list) if a != b)
    return changed / len(prev_list)


@dataclass
class WatchdogConfig:
    """Thresholds and patience settings for ``TrainingWatchdog``.

    Win-rate quantities (``max_wr_drawdown``, ``min_plateau_gain``) use ``[0.0, 1.0]``
    fractions (e.g., ``0.06`` = 6.0 percentage points, ``0.005`` = 0.5 percentage points).
    """

    # 2. Eval WR drawdown breaker
    max_wr_drawdown: float = 0.06
    wr_drawdown_patience: int = 2

    # 3. Plateau stall breaker
    max_plateau_evals: int = 6
    min_plateau_gain: float = 0.005

    # 4. Normalized entropy collapse / explosion breaker
    min_norm_entropy: float = 0.05
    max_norm_entropy: float = 0.95
    entropy_ema_alpha: float = 0.25
    entropy_patience: int = 5

    # 5. OracleCritic Explained Variance floor (post-warmup)
    critic_warmup_updates: int = 10
    min_critic_ev: float = 0.20
    ev_patience: int = 5

    # 6. Action-change-rate lock / spike & cumulative drift vs frozen BC
    min_change_rate: float = 0.005
    action_lock_patience: int = 3
    max_change_rate: float = 0.45
    action_spike_patience: int = 1
    max_cumulative_change_rate: float = 0.50

    # Rollback budget & LR decay factor on rollback
    max_rollbacks: int = 2
    rollback_lr_factor: float = 0.5


@dataclass
class WatchdogDecision:
    """Structured action returned by ``TrainingWatchdog`` after every update/eval check."""

    action: WatchdogAction
    triggers: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


NON_BLOCKING_EVAL_WARNINGS: frozenset[str] = frozenset({"cumulative_drift_vs_bc_warn"})


def is_blocking_eval_decision(decision: WatchdogDecision) -> bool:
    """Return True iff ``decision`` should block ``maybe_save_best`` and WR peak advancement.

    - ``rollback_and_reduce_lr`` and ``halt`` ALWAYS block.
    - ``warn`` blocks iff at least one trigger is NOT in ``NON_BLOCKING_EVAL_WARNINGS``
      (e.g., ``action_change_rate_spike_warn``, ``action_change_rate_lock_warn``,
      ``eval_wr_drawdown_warn`` block; pure ``cumulative_drift_vs_bc_warn`` is diagnostic
      and non-blocking so long 500k/1M runs do not permanently freeze ``best_model.pt``).
    """
    if decision.action in ("rollback_and_reduce_lr", "halt"):
        return True
    if decision.action == "warn":
        return any(t not in NON_BLOCKING_EVAL_WARNINGS for t in decision.triggers)
    return False


class TrainingWatchdog:
    """Stateful 6-breaker anti-burn circuit breaker for Colab RL training."""

    def __init__(self, config: WatchdogConfig | None = None) -> None:
        self.config = config if config is not None else WatchdogConfig()
        self.reset()

    def reset(self) -> None:
        self.last_step: int = 0
        self.best_eval_wr: float | None = None
        self.plateau_anchor_wr: float | None = None
        self.evals_since_best: int = 0
        self.consecutive_drawdown_evals: int = 0

        self.ema_norm_entropy: float | None = None
        self.entropy_collapse_streak: int = 0
        self.entropy_explosion_streak: int = 0

        self.low_ev_streak: int = 0

        self.last_probe_argmax: list[int] | None = None
        self.action_lock_streak: int = 0
        self.action_spike_streak: int = 0

        self.rollbacks_used: int = 0

    def _reset_transient_streaks_after_rollback(self) -> None:
        self.consecutive_drawdown_evals = 0
        self.evals_since_best = 0
        self.ema_norm_entropy = None
        self.entropy_collapse_streak = 0
        self.entropy_explosion_streak = 0
        self.low_ev_streak = 0
        self.last_probe_argmax = None
        self.action_lock_streak = 0
        self.action_spike_streak = 0

    def _check_non_finite(
        self,
        named_values: Mapping[str, Any],
    ) -> list[str]:
        bad: list[str] = []
        for name, val in named_values.items():
            if val is None:
                continue
            if not _is_finite_value(val):
                bad.append(f"non_finite_{name}")
        return bad

    def _resolve_action(
        self,
        *,
        wants_halt: bool,
        wants_rollback: bool,
        wants_warn: bool,
        triggers: list[str],
        metrics: dict[str, Any],
    ) -> WatchdogDecision:
        if wants_halt:
            action: WatchdogAction = "halt"
        elif wants_rollback:
            if self.rollbacks_used < self.config.max_rollbacks:
                self.rollbacks_used += 1
                self._reset_transient_streaks_after_rollback()
                action = "rollback_and_reduce_lr"
                metrics["rollback_lr_factor"] = self.config.rollback_lr_factor
            else:
                triggers.append("max_rollbacks_exceeded")
                action = "halt"
        elif wants_warn:
            action = "warn"
        else:
            action = "continue"

        metrics["rollbacks_used"] = self.rollbacks_used
        metrics["max_rollbacks"] = self.config.max_rollbacks
        return WatchdogDecision(action=action, triggers=triggers, metrics=metrics)

    def _evaluate_action_change_rate(
        self,
        *,
        action_change_rate: float | None,
        probe_argmax: Sequence[int] | np.ndarray | torch.Tensor | None,
        triggers: list[str],
        metrics: dict[str, Any],
    ) -> tuple[bool, bool, bool]:
        wants_halt = False
        wants_rollback = False
        wants_warn = False

        rate = action_change_rate
        if rate is None and probe_argmax is not None:
            curr = _to_int_list(probe_argmax)
            if self.last_probe_argmax is not None:
                rate = compute_action_change_rate(self.last_probe_argmax, curr)
            self.last_probe_argmax = curr
        elif probe_argmax is not None:
            self.last_probe_argmax = _to_int_list(probe_argmax)

        if rate is None:
            return wants_halt, wants_rollback, wants_warn

        rate_f = float(rate)
        metrics["action_change_rate"] = rate_f
        metrics["acr_delta"] = rate_f

        if rate_f < self.config.min_change_rate:
            self.action_lock_streak += 1
            if self.action_lock_streak >= self.config.action_lock_patience:
                triggers.append("action_change_rate_lock")
                wants_halt = True
            else:
                triggers.append("action_change_rate_lock_warn")
                wants_warn = True
        else:
            self.action_lock_streak = 0

        if rate_f > self.config.max_change_rate:
            self.action_spike_streak += 1
            if self.action_spike_streak >= self.config.action_spike_patience:
                triggers.append("action_change_rate_spike")
                wants_rollback = True
            else:
                triggers.append("action_change_rate_spike_warn")
                wants_warn = True
        else:
            self.action_spike_streak = 0

        metrics["action_lock_streak"] = self.action_lock_streak
        metrics["action_spike_streak"] = self.action_spike_streak
        return wants_halt, wants_rollback, wants_warn

    def check_update(
        self,
        *,
        step: int,
        loss: float | torch.Tensor | None = None,
        grad_norm: float | torch.Tensor | None = None,
        logits: float | torch.Tensor | None = None,
        max_abs_logit: float | torch.Tensor | None = None,
        values: float | torch.Tensor | None = None,
        value_pred: float | torch.Tensor | None = None,
        norm_entropy: float | None = None,
        critic_ev: float | None = None,
        action_change_rate: float | None = None,
        probe_argmax: Sequence[int] | np.ndarray | torch.Tensor | None = None,
        extra_finite_checks: Mapping[str, Any] | None = None,
    ) -> WatchdogDecision:
        """Evaluate update-level health checks (NaN/Inf, entropy EMA, critic EV, action change)."""
        self.last_step = int(step)
        metrics: dict[str, Any] = {"step": self.last_step}

        # 1. NaN / Inf breaker (immediate halt)
        finite_inputs: dict[str, Any] = {
            "loss": loss,
            "grad_norm": grad_norm,
            "logits": logits,
            "max_abs_logit": max_abs_logit,
            "values": values,
            "value_pred": value_pred,
            "norm_entropy": norm_entropy,
            "critic_ev": critic_ev,
            "action_change_rate": action_change_rate,
        }
        if extra_finite_checks:
            for k, v in extra_finite_checks.items():
                finite_inputs[str(k)] = v

        non_finite_triggers = self._check_non_finite(finite_inputs)
        if non_finite_triggers:
            return WatchdogDecision(
                action="halt",
                triggers=non_finite_triggers,
                metrics={**metrics, "rollbacks_used": self.rollbacks_used},
            )

        triggers: list[str] = []
        wants_halt = False
        wants_rollback = False
        wants_warn = False

        # 4. Normalized entropy collapse / explosion breaker (EMA)
        if norm_entropy is not None:
            ne = float(norm_entropy)
            if self.ema_norm_entropy is None:
                self.ema_norm_entropy = ne
            else:
                alpha = self.config.entropy_ema_alpha
                self.ema_norm_entropy = alpha * ne + (1.0 - alpha) * self.ema_norm_entropy

            metrics["norm_entropy"] = ne
            metrics["ema_norm_entropy"] = self.ema_norm_entropy

            if self.ema_norm_entropy < self.config.min_norm_entropy:
                self.entropy_collapse_streak += 1
                self.entropy_explosion_streak = 0
                if self.entropy_collapse_streak >= self.config.entropy_patience:
                    triggers.append("norm_entropy_collapse")
                    wants_rollback = True
                else:
                    triggers.append("norm_entropy_collapse_warn")
                    wants_warn = True
            elif self.ema_norm_entropy > self.config.max_norm_entropy:
                self.entropy_explosion_streak += 1
                self.entropy_collapse_streak = 0
                if self.entropy_explosion_streak >= self.config.entropy_patience:
                    triggers.append("norm_entropy_explosion")
                    wants_rollback = True
                else:
                    triggers.append("norm_entropy_explosion_warn")
                    wants_warn = True
            else:
                self.entropy_collapse_streak = 0
                self.entropy_explosion_streak = 0

            metrics["entropy_collapse_streak"] = self.entropy_collapse_streak
            metrics["entropy_explosion_streak"] = self.entropy_explosion_streak

        # 5. OracleCritic Explained Variance floor (enforced strictly post-warmup)
        if critic_ev is not None:
            ev = float(critic_ev)
            metrics["critic_ev"] = ev
            if self.last_step > self.config.critic_warmup_updates:
                if ev < self.config.min_critic_ev:
                    self.low_ev_streak += 1
                    if self.low_ev_streak >= self.config.ev_patience:
                        triggers.append("critic_ev_floor")
                        wants_rollback = True
                    else:
                        triggers.append("critic_ev_floor_warn")
                        wants_warn = True
                else:
                    self.low_ev_streak = 0
            metrics["low_ev_streak"] = self.low_ev_streak

        # 6. Action-change-rate lock / spike (if supplied at update time)
        h_ac, r_ac, w_ac = self._evaluate_action_change_rate(
            action_change_rate=action_change_rate,
            probe_argmax=probe_argmax,
            triggers=triggers,
            metrics=metrics,
        )
        wants_halt = wants_halt or h_ac
        wants_rollback = wants_rollback or r_ac
        wants_warn = wants_warn or w_ac

        return self._resolve_action(
            wants_halt=wants_halt,
            wants_rollback=wants_rollback,
            wants_warn=wants_warn,
            triggers=triggers,
            metrics=metrics,
        )

    def check_eval(
        self,
        *,
        step: int,
        eval_wr: float,
        action_change_rate: float | None = None,
        probe_argmax: Sequence[int] | np.ndarray | torch.Tensor | None = None,
        acr_vs_bc: float | None = None,
        extra_finite_checks: Mapping[str, Any] | None = None,
    ) -> WatchdogDecision:
        """Evaluate eval-level breakers (NaN/Inf, action change / BC drift, WR drawdown, plateau stall)."""
        self.last_step = int(step)
        metrics: dict[str, Any] = {"step": self.last_step}

        finite_inputs: dict[str, Any] = {
            "eval_wr": eval_wr,
            "action_change_rate": action_change_rate,
            "acr_vs_bc": acr_vs_bc,
        }
        if extra_finite_checks:
            for k, v in extra_finite_checks.items():
                finite_inputs[str(k)] = v

        non_finite_triggers = self._check_non_finite(finite_inputs)
        if non_finite_triggers:
            return WatchdogDecision(
                action="halt",
                triggers=non_finite_triggers,
                metrics={**metrics, "rollbacks_used": self.rollbacks_used},
            )

        wr = float(eval_wr)
        triggers: list[str] = []
        wants_halt = False
        wants_rollback = False
        wants_warn = False

        # 6. Action-change-rate lock / spike — evaluated BEFORE updating best_eval_wr so
        #    a spiked/corrupt eval cannot desync watchdog.best_eval_wr above best_model.pt.
        h_ac, r_ac, w_ac = self._evaluate_action_change_rate(
            action_change_rate=action_change_rate,
            probe_argmax=probe_argmax,
            triggers=triggers,
            metrics=metrics,
        )
        wants_halt = wants_halt or h_ac
        wants_rollback = wants_rollback or r_ac
        wants_warn = wants_warn or w_ac

        # 6b. Cumulative policy drift vs frozen initial BC baseline (non-blocking diagnostic warn)
        if acr_vs_bc is not None:
            acr_bc_f = float(acr_vs_bc)
            metrics["acr_vs_bc"] = acr_bc_f
            if acr_bc_f > self.config.max_cumulative_change_rate:
                triggers.append("cumulative_drift_vs_bc_warn")
                wants_warn = True

        # Only advance best_eval_wr / plateau_anchor_wr / evals_since_best when NOT blocked
        # by ANY action-change-rate trigger (halt, spike rollback, spike warn, or lock warn)
        # so watchdog.best_eval_wr can NEVER desync above protected best_model.pt!
        ac_blocked = h_ac or r_ac or w_ac
        if not (h_ac or r_ac):
            if self.best_eval_wr is None or self.plateau_anchor_wr is None:
                if not ac_blocked:
                    self.best_eval_wr = wr
                    self.plateau_anchor_wr = wr
                    self.evals_since_best = 0
                    self.consecutive_drawdown_evals = 0
            else:
                if not ac_blocked:
                    # 3. Plateau gain tracking against plateau_anchor_wr
                    if wr >= self.plateau_anchor_wr + self.config.min_plateau_gain - 1e-12:
                        self.plateau_anchor_wr = wr
                        self.evals_since_best = 0
                    else:
                        self.evals_since_best += 1

                    # Track true peak WR for drawdown measurement
                    if wr > self.best_eval_wr:
                        self.best_eval_wr = wr

                # 2. Eval WR drawdown breaker (always measured against protected best_eval_wr)
                drawdown = self.best_eval_wr - wr
                metrics["wr_drawdown"] = drawdown
                if drawdown >= self.config.max_wr_drawdown - 1e-12:
                    self.consecutive_drawdown_evals += 1
                    if self.consecutive_drawdown_evals >= self.config.wr_drawdown_patience:
                        triggers.append("eval_wr_drawdown")
                        wants_rollback = True
                    else:
                        triggers.append("eval_wr_drawdown_warn")
                        wants_warn = True
                else:
                    self.consecutive_drawdown_evals = 0

                # 3. Plateau stall breaker
                if not ac_blocked and self.evals_since_best >= self.config.max_plateau_evals:
                    triggers.append("plateau_stall")
                    wants_halt = True

        metrics["eval_wr"] = wr
        metrics["best_eval_wr"] = self.best_eval_wr
        metrics["plateau_anchor_wr"] = self.plateau_anchor_wr
        metrics["evals_since_best"] = self.evals_since_best
        metrics["consecutive_drawdown_evals"] = self.consecutive_drawdown_evals

        return self._resolve_action(
            wants_halt=wants_halt,
            wants_rollback=wants_rollback,
            wants_warn=wants_warn,
            triggers=triggers,
            metrics=metrics,
        )

    def state_dict(self) -> dict[str, Any]:
        """Serialize complete watchdog state into a checkpoint/JSON-safe dictionary."""
        return {
            "config": asdict(self.config),
            "last_step": self.last_step,
            "best_eval_wr": self.best_eval_wr,
            "plateau_anchor_wr": self.plateau_anchor_wr,
            "evals_since_best": self.evals_since_best,
            "consecutive_drawdown_evals": self.consecutive_drawdown_evals,
            "ema_norm_entropy": self.ema_norm_entropy,
            "entropy_collapse_streak": self.entropy_collapse_streak,
            "entropy_explosion_streak": self.entropy_explosion_streak,
            "low_ev_streak": self.low_ev_streak,
            "last_probe_argmax": (
                list(self.last_probe_argmax)
                if self.last_probe_argmax is not None
                else None
            ),
            "action_lock_streak": self.action_lock_streak,
            "action_spike_streak": self.action_spike_streak,
            "rollbacks_used": self.rollbacks_used,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore complete watchdog state from a dictionary produced by ``state_dict()``."""
        if "config" in state and isinstance(state["config"], Mapping):
            self.config = WatchdogConfig(**dict(state["config"]))
        self.last_step = int(state.get("last_step", 0))
        self.best_eval_wr = (
            None if state.get("best_eval_wr") is None else float(state["best_eval_wr"])
        )
        self.plateau_anchor_wr = (
            None
            if state.get("plateau_anchor_wr") is None
            else float(state["plateau_anchor_wr"])
        )
        self.evals_since_best = int(state.get("evals_since_best", 0))
        self.consecutive_drawdown_evals = int(
            state.get("consecutive_drawdown_evals", 0)
        )
        self.ema_norm_entropy = (
            None
            if state.get("ema_norm_entropy") is None
            else float(state["ema_norm_entropy"])
        )
        self.entropy_collapse_streak = int(state.get("entropy_collapse_streak", 0))
        self.entropy_explosion_streak = int(state.get("entropy_explosion_streak", 0))
        self.low_ev_streak = int(state.get("low_ev_streak", 0))
        probe = state.get("last_probe_argmax")
        self.last_probe_argmax = None if probe is None else [int(x) for x in probe]
        self.action_lock_streak = int(state.get("action_lock_streak", 0))
        self.action_spike_streak = int(state.get("action_spike_streak", 0))
        self.rollbacks_used = int(state.get("rollbacks_used", 0))


# ---------------------------------------------------------------------------
# Atomic Checkpoint Manager with Protected best_model.pt
# ---------------------------------------------------------------------------


def _eager_module(module: nn.Module) -> nn.Module:
    return getattr(module, "_orig_mod", module)


def _cpu_state_dict(module: nn.Module) -> dict[str, torch.Tensor]:
    raw = _eager_module(module)
    return {k: v.detach().cpu().clone() for k, v in raw.state_dict().items()}


def _sanitize_for_weights_only(obj: Any) -> Any:
    """Recursively convert metadata values to pure Python primitives for weights_only=True."""
    # Use exact type check (not isinstance) because np.float64 subclasses float, np.str_ subclasses str.
    if obj is None or type(obj) in (bool, int, float, str, bytes):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return _sanitize_for_weights_only(obj.item())
    if isinstance(obj, np.ndarray):
        return _sanitize_for_weights_only(obj.tolist())
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu()
        return _sanitize_for_weights_only(t.item() if t.ndim == 0 else t.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_weights_only(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_sanitize_for_weights_only(v) for v in obj)
    if isinstance(obj, list):
        return [_sanitize_for_weights_only(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_for_weights_only(v) for v in obj]
    return str(obj)


def _to_rng_byte_tensor(t: Any) -> torch.Tensor:
    if isinstance(t, torch.Tensor):
        return t.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    return torch.as_tensor(t, device="cpu", dtype=torch.uint8).contiguous()


def _scale_scheduler_lrs(scheduler: Any, lr_scale: float) -> None:
    """Scale scheduler base_lrs / _last_lr / eta_min (and nested schedulers) by lr_scale."""
    scale = float(lr_scale)
    if hasattr(scheduler, "base_lrs") and scheduler.base_lrs is not None:
        scheduler.base_lrs = [float(lr) * scale for lr in scheduler.base_lrs]
    if hasattr(scheduler, "_last_lr") and scheduler._last_lr is not None:
        scheduler._last_lr = [float(lr) * scale for lr in scheduler._last_lr]
    if hasattr(scheduler, "eta_min") and isinstance(scheduler.eta_min, (int, float)):
        scheduler.eta_min = float(scheduler.eta_min) * scale
    if hasattr(scheduler, "_schedulers") and scheduler._schedulers is not None:
        for child in scheduler._schedulers:
            _scale_scheduler_lrs(child, scale)


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and PyTorch CUDA RNG states."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and PyTorch CUDA RNG states.

    Coerces PyTorch RNG tensors to contiguous CPU ``uint8`` so checkpoints loaded with
    ``map_location="cuda"`` restore cleanly without device/dtype errors.
    """
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        torch.set_rng_state(_to_rng_byte_tensor(state["torch_cpu"]))
    if (
        "torch_cuda" in state
        and state["torch_cuda"] is not None
        and torch.cuda.is_available()
    ):
        saved = state["torch_cuda"]
        if len(saved) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all([_to_rng_byte_tensor(t) for t in saved])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_dir_best_effort(directory: Path) -> None:
    if hasattr(os, "O_DIRECTORY"):
        try:
            dir_fd = os.open(str(directory), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass


def _unique_tmp_path(target: Path) -> Path:
    return target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")


def _atomic_save_torch(path: Path, payload: Any) -> None:
    """Write a torch checkpoint atomically via ``.tmp`` -> ``fsync`` -> ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(path)
    try:
        with tmp_path.open("wb") as fh:
            torch.save(payload, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_dir_best_effort(path.parent)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_save_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write a JSON metadata file atomically via ``.tmp`` -> ``fsync`` -> ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(path)
    encoded = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    try:
        with tmp_path.open("wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_dir_best_effort(path.parent)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_sync_file(src: Path, dst: Path) -> None:
    """Atomically copy ``src`` to ``dst`` (e.g., local SSD -> Google Drive mount)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = _unique_tmp_path(dst)
    try:
        with src.open("rb") as rfh, tmp_path.open("wb") as wfh:
            for chunk in iter(lambda: rfh.read(_SYNC_CHUNK_BYTES), b""):
                wfh.write(chunk)
            wfh.flush()
            os.fsync(wfh.fileno())
        os.replace(tmp_path, dst)
        _fsync_dir_best_effort(dst.parent)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


class AtomicCheckpointManager:
    """Crash-safe checkpoint manager protecting ``best_model.pt`` from degraded overwrites.

    Maintains three strictly separated artifact paths under ``local_dir`` (and mirrored
    atomically to ``remote_dir`` when configured):
    - ``latest_trainer_state.pt``: full resumable trainer state (model, optimizer,
      scheduler, watchdog, RNG states, step counters).
    - ``best_model.pt`` (+ ``best_meta.json``): ONLY updated when ``eval_score`` strictly
      exceeds ``best_score + min_delta``; NEVER overwritten by degraded latest weights.
    - ``milestones/u{step:06d}.pt``: immutable periodic snapshots.
    """

    LATEST_FILENAME = "latest_trainer_state.pt"
    BEST_FILENAME = "best_model.pt"
    BEST_META_FILENAME = "best_meta.json"
    MILESTONES_DIRNAME = "milestones"

    def __init__(
        self,
        local_dir: str | Path,
        *,
        remote_dir: str | Path | None = None,
        min_delta: float = 0.0,
        sync_milestones_to_remote: bool = True,
    ) -> None:
        self.local_dir = Path(local_dir)
        self.remote_dir = Path(remote_dir) if remote_dir is not None else None
        self.min_delta = float(min_delta)
        self.sync_milestones_to_remote = bool(sync_milestones_to_remote)

        self.local_dir.mkdir(parents=True, exist_ok=True)
        (self.local_dir / self.MILESTONES_DIRNAME).mkdir(parents=True, exist_ok=True)
        if self.remote_dir is not None:
            self.remote_dir.mkdir(parents=True, exist_ok=True)
            (self.remote_dir / self.MILESTONES_DIRNAME).mkdir(
                parents=True, exist_ok=True
            )

        self.best_score: float | None = None
        self.best_step: int | None = None
        self._load_existing_best_meta()

    @property
    def latest_path(self) -> Path:
        return self.local_dir / self.LATEST_FILENAME

    @property
    def best_path(self) -> Path:
        return self.local_dir / self.BEST_FILENAME

    @property
    def best_meta_path(self) -> Path:
        return self.local_dir / self.BEST_META_FILENAME

    @property
    def milestones_dir(self) -> Path:
        return self.local_dir / self.MILESTONES_DIRNAME

    def _remote_path(self, rel: str | Path) -> Path | None:
        if self.remote_dir is None:
            return None
        return self.remote_dir / rel

    def _sync_to_remote(self, local_file: Path, rel: str | Path) -> None:
        dst = self._remote_path(rel)
        if dst is not None:
            _atomic_sync_file(local_file, dst)

    def _resolve_existing_file(
        self,
        rel: str | Path,
        *,
        fallback_to_remote: bool = True,
    ) -> Path | None:
        local_candidate = self.local_dir / rel
        if local_candidate.is_file():
            return local_candidate
        if fallback_to_remote and self.remote_dir is not None:
            remote_candidate = self.remote_dir / rel
            if remote_candidate.is_file():
                return remote_candidate
        return None

    def _load_existing_best_meta(self) -> None:
        best_file = self._resolve_existing_file(
            self.BEST_FILENAME, fallback_to_remote=True
        )
        meta_file = self._resolve_existing_file(
            self.BEST_META_FILENAME, fallback_to_remote=True
        )

        meta: dict[str, Any] | None = None
        if meta_file is not None:
            try:
                loaded_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                if isinstance(loaded_meta, dict):
                    meta = loaded_meta
            except (OSError, json.JSONDecodeError):
                meta = None

        if best_file is not None:
            actual_sha = _sha256_file(best_file)
            if (
                meta is not None
                and meta.get("best_model_sha256") == actual_sha
                and meta.get("best_score") is not None
            ):
                self.best_score = float(meta["best_score"])
                if meta.get("best_step") is not None:
                    self.best_step = int(meta["best_step"])
                return

            # Partial Drive sync (missing, stale, or corrupted best_meta.json):
            # recover authoritative best_score & best_step directly from best_model.pt!
            payload = torch.load(best_file, map_location="cpu", weights_only=True)
            if "eval_score" in payload and payload["eval_score"] is not None:
                self.best_score = float(payload["eval_score"])
            if "step" in payload and payload["step"] is not None:
                self.best_step = int(payload["step"])
            return

        if meta is not None:
            if meta.get("best_score") is not None:
                self.best_score = float(meta["best_score"])
            if meta.get("best_step") is not None:
                self.best_step = int(meta["best_step"])

    def save_latest(
        self,
        *,
        step: int,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        watchdog: TrainingWatchdog | None = None,
        extra_state: Mapping[str, Any] | None = None,
        include_rng: bool = True,
        sync_remote: bool = True,
    ) -> Path:
        """Atomically save ``latest_trainer_state.pt`` without ever touching ``best_model.pt``."""
        payload: dict[str, Any] = {
            "schema": "danks_v4_trainer_state_v1",
            "step": int(step),
            "model_state_dict": _cpu_state_dict(model),
            "optimizer_state_dict": (
                optimizer.state_dict() if optimizer is not None else None
            ),
            "scheduler_state_dict": (
                scheduler.state_dict() if scheduler is not None else None
            ),
            "watchdog_state_dict": (
                watchdog.state_dict() if watchdog is not None else None
            ),
            "rng_state": capture_rng_state() if include_rng else None,
            "best_score": self.best_score,
            "best_step": self.best_step,
            "extra_state": dict(extra_state or {}),
        }
        _atomic_save_torch(self.latest_path, payload)
        if sync_remote:
            self._sync_to_remote(self.latest_path, self.LATEST_FILENAME)
        return self.latest_path

    def maybe_save_best(
        self,
        *,
        step: int,
        eval_score: float,
        model: nn.Module,
        metrics: Mapping[str, Any] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        sync_remote: bool = True,
    ) -> bool:
        """Atomically update ``best_model.pt`` ONLY if ``eval_score > best_score + min_delta``.

        Never overwrites ``best_model.pt`` on degraded, equal, non-finite, or sub-delta scores.
        Returns True if ``best_model.pt`` was updated, False otherwise.
        """
        if not _is_finite_value(eval_score):
            return False
        score_f = float(eval_score)
        if self.best_score is not None and not (score_f > self.best_score + self.min_delta):
            return False

        payload: dict[str, Any] = {
            "schema": "danks_v4_best_model_v1",
            "step": int(step),
            "eval_score": score_f,
            "model_state_dict": _cpu_state_dict(model),
            "metrics": _sanitize_for_weights_only(dict(metrics or {})),
            "metadata": _sanitize_for_weights_only(dict(extra_metadata or {})),
        }
        _atomic_save_torch(self.best_path, payload)
        best_sha = _sha256_file(self.best_path)

        meta = {
            "schema": "danks_v4_best_meta_v1",
            "best_step": int(step),
            "best_score": score_f,
            "min_delta": self.min_delta,
            "best_model_sha256": best_sha,
        }
        _atomic_save_json(self.best_meta_path, meta)

        self.best_score = score_f
        self.best_step = int(step)

        if sync_remote:
            self._sync_to_remote(self.best_path, self.BEST_FILENAME)
            self._sync_to_remote(self.best_meta_path, self.BEST_META_FILENAME)
        return True

    def save_milestone(
        self,
        *,
        step: int,
        model: nn.Module,
        metrics: Mapping[str, Any] | None = None,
        extra_metadata: Mapping[str, Any] | None = None,
        sync_remote: bool | None = None,
    ) -> Path:
        """Atomically save an immutable milestone snapshot ``milestones/u{step:06d}.pt``."""
        step_i = int(step)
        if step_i < 0:
            raise ValueError(f"step must be >= 0, got {step_i}")
        rel = Path(self.MILESTONES_DIRNAME) / f"u{step_i:06d}.pt"
        target = self.local_dir / rel
        if target.exists():
            raise FileExistsError(f"Refusing to overwrite immutable milestone: {target}")
        remote_target = self._remote_path(rel)
        if remote_target is not None and remote_target.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing remote immutable milestone: {remote_target}"
            )

        payload: dict[str, Any] = {
            "schema": "danks_v4_milestone_v1",
            "step": step_i,
            "model_state_dict": _cpu_state_dict(model),
            "metrics": _sanitize_for_weights_only(dict(metrics or {})),
            "metadata": _sanitize_for_weights_only(dict(extra_metadata or {})),
        }
        _atomic_save_torch(target, payload)
        should_sync = (
            self.sync_milestones_to_remote if sync_remote is None else bool(sync_remote)
        )
        if should_sync:
            self._sync_to_remote(target, rel)
        return target

    def load_latest(
        self,
        *,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        watchdog: TrainingWatchdog | None = None,
        restore_rng: bool = True,
        strict: bool = True,
        map_location: str | torch.device = "cpu",
        fallback_to_remote: bool = True,
    ) -> dict[str, Any]:
        """Restore full trainer state from ``latest_trainer_state.pt``."""
        ckpt_path = self._resolve_existing_file(
            self.LATEST_FILENAME, fallback_to_remote=fallback_to_remote
        )
        if ckpt_path is None:
            raise FileNotFoundError(
                f"No {self.LATEST_FILENAME} found under local={self.local_dir} or remote={self.remote_dir}"
            )
        payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        _eager_module(model).load_state_dict(payload["model_state_dict"], strict=strict)

        if optimizer is not None and payload.get("optimizer_state_dict") is not None:
            optimizer.load_state_dict(payload["optimizer_state_dict"])
        if scheduler is not None and payload.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(payload["scheduler_state_dict"])
        if watchdog is not None and payload.get("watchdog_state_dict") is not None:
            watchdog.load_state_dict(payload["watchdog_state_dict"])
        if restore_rng and payload.get("rng_state") is not None:
            restore_rng_state(payload["rng_state"])

        if self.best_score is None and payload.get("best_score") is not None:
            self.best_score = float(payload["best_score"])
        if self.best_step is None and payload.get("best_step") is not None:
            self.best_step = int(payload["best_step"])

        return {
            "path": ckpt_path,
            "step": int(payload["step"]),
            "best_score": self.best_score,
            "best_step": self.best_step,
            "extra_state": dict(payload.get("extra_state") or {}),
        }

    def load_best_weights(
        self,
        model: nn.Module,
        *,
        strict: bool = True,
        map_location: str | torch.device = "cpu",
        fallback_to_remote: bool = True,
    ) -> dict[str, Any]:
        """Load protected ``best_model.pt`` weights into ``model`` (for eval or rollback)."""
        best_file = self._resolve_existing_file(
            self.BEST_FILENAME, fallback_to_remote=fallback_to_remote
        )
        if best_file is None:
            raise FileNotFoundError(
                f"No {self.BEST_FILENAME} found under local={self.local_dir} or remote={self.remote_dir}"
            )
        payload = torch.load(best_file, map_location=map_location, weights_only=True)
        _eager_module(model).load_state_dict(payload["model_state_dict"], strict=strict)
        return {
            "path": best_file,
            "step": int(payload["step"]),
            "eval_score": float(payload["eval_score"]),
            "metrics": dict(payload.get("metrics") or {}),
            "metadata": dict(payload.get("metadata") or {}),
        }

    def rollback_to_best(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer | None = None,
        *,
        scheduler: Any | None = None,
        lr_scale: float = 0.5,
        clear_optimizer_state: bool = True,
        strict: bool = True,
        map_location: str | torch.device = "cpu",
        fallback_to_remote: bool = True,
    ) -> dict[str, Any]:
        """Restore ``best_model.pt`` into ``model`` and scale optimizer/scheduler LR."""
        scale = float(lr_scale)
        if not (0.0 < scale <= 1.0):
            raise ValueError(f"lr_scale must be in (0, 1], got {lr_scale}")
        info = self.load_best_weights(
            model,
            strict=strict,
            map_location=map_location,
            fallback_to_remote=fallback_to_remote,
        )
        new_lrs: list[float] = []
        if optimizer is not None:
            if clear_optimizer_state:
                optimizer.state.clear()
            for group in optimizer.param_groups:
                group["lr"] = float(group["lr"]) * scale
                if "initial_lr" in group and group["initial_lr"] is not None:
                    group["initial_lr"] = float(group["initial_lr"]) * scale
                new_lrs.append(float(group["lr"]))
        if scheduler is not None:
            _scale_scheduler_lrs(scheduler, scale)
        info["new_lrs"] = new_lrs
        return info


__all__ = [
    "AtomicCheckpointManager",
    "NON_BLOCKING_EVAL_WARNINGS",
    "TrainingWatchdog",
    "WatchdogAction",
    "WatchdogConfig",
    "WatchdogDecision",
    "capture_rng_state",
    "compute_action_change_rate",
    "is_blocking_eval_decision",
    "restore_rng_state",
]
