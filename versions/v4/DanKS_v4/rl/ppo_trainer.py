"""Variable-length CSR PPO trainer integrating DanKSv4Net, CSRRolloutBuffer,
TrainingWatchdog, and AtomicCheckpointManager.

Key architectural and numerical invariants:
  1. Three strictly disjoint AdamW optimizers (``actor_optimizer`` for
     ``actor_backbone + belief_head``, ``v_pub_optimizer`` for ``v_pub_head``,
     and ``critic_optimizer`` for ``oracle_critic``) covering 100% of
     ``model.parameters()`` with zero parameter or storage overlap.
  2. Critic-only warmup freezes ``actor_backbone`` and ``belief_head`` to
     bit-identical weights (zero policy/belief backward, zero optimizer step,
     zero weight decay) while training ``oracle_critic`` (and ``v_pub_head``
     on detached ``h_s`` under ``torch.no_grad()``). Exits warmup when
     ``update_step >= critic_warmup_updates`` OR
     (``update_step >= critic_warmup_min_updates`` AND
      ``oracle_ev >= critic_warmup_target_ev``), then linearly ramps
     ``actor_optimizer`` LR over ``actor_lr_warmup_updates`` updates.
  3. Strict ``V_pub`` domain isolation: trained ONLY on ``partner_mode == 0``
     (wild-partner) steps via masked MSE ``(v_pub - returns)^2`` with
     ``detach_v_pub=True`` by default. Self-play-only minibatches
     (``partner_mode == 1``) do ZERO backward into ``v_pub_head`` and skip
     ``v_pub_optimizer.step()`` completely.
  4. Exact ``N_t == 1`` masking in PPO surrogate loss and normalized entropy
     ``H(pi_t) / log(N_t)`` over ``decision_mask == (lengths > 1)``, with zero
     ``0/0`` NaN/Inf on all-singleton minibatches.
  5. Three-layer Non-Finite Guard:
     - Layer 1 (pre-update buffer check) guarantees whole-update atomicity
       (zero minibatches stepped if any buffer tensor contains NaN/Inf).
     - Layers 2 & 3 (pre-backward output/loss check and pre-step gradient norm
       check across ALL active optimizers) guarantee per-minibatch atomicity
       (a failing minibatch steps ZERO optimizers, zeroes all grads, leaves
       ``update_step`` unchanged, and immediately aborts with ``is_finite=False``
       and ``TrainingWatchdog`` ``halt``).
  6. Integrated ``on_eval(...)`` with ``AtomicCheckpointManager.maybe_save_best``
     (strictly gated on ``not is_blocking_eval_decision(decision)``) and
     automatic ``rollback_to_best`` + ``actor_optimizer`` LR scaling on
     ``watchdog_decision.action == "rollback_and_reduce_lr"``.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import inspect
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from DanKS_v4.model.amp_utils import resolve_amp_config
from DanKS_v4.model.network import DanKSv4Net, compute_belief_loss
from DanKS_v4.rl.csr_buffer import (
    CSRMinibatch,
    CSRRolloutBuffer,
    DEFAULT_GPU_RESIDENT_MIN_FREE_GB,
    PARTNER_MODE_WILD,
    _resolve_cuda_device,
)
from DanKS_v4.rl.csr_ops import (
    offsets_to_seg_ids,
    segment_argmax,
    segment_entropy_and_norm_entropy,
    segment_gather_chosen,
    segment_log_softmax,
    segment_mean,
)
from DanKS_v4.rl.watchdog import (
    AtomicCheckpointManager,
    TrainingWatchdog,
    WatchdogConfig,
    WatchdogDecision,
    compute_action_change_rate,
    is_blocking_eval_decision,
)

_AMP_DTYPE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
}


def _adamw_supports_fused() -> bool:
    return "fused" in inspect.signature(torch.optim.AdamW.__init__).parameters


def _eager_module(module: nn.Module) -> nn.Module:
    return getattr(module, "_orig_mod", module)


def _split_weight_decay_groups(
    params: list[nn.Parameter],
    *,
    lr: float,
    weight_decay: float,
    name_prefix: str,
) -> list[dict[str, Any]]:
    """Split parameters into 2-D+ weight-decayed group and 1-D (bias/LayerNorm) no-decay group."""
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []
    for p in params:
        if p.ndim >= 2:
            decay_params.append(p)
        else:
            no_decay_params.append(p)
    groups: list[dict[str, Any]] = []
    if decay_params:
        groups.append(
            {
                "params": decay_params,
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "name": f"{name_prefix}_decay",
            }
        )
    if no_decay_params:
        groups.append(
            {
                "params": no_decay_params,
                "lr": float(lr),
                "weight_decay": 0.0,
                "name": f"{name_prefix}_no_decay",
            }
        )
    if not groups:
        groups.append(
            {
                "params": params,
                "lr": float(lr),
                "weight_decay": float(weight_decay),
                "name": name_prefix,
            }
        )
    return groups


def _scale_scheduler_lrs(scheduler: Any, lr_scale: float) -> None:
    """Scale PyTorch LR scheduler base_lrs / _last_lr / eta_min by ``lr_scale``."""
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


def _normalize_optimizer_state_devices(opt: torch.optim.Optimizer) -> None:
    """Ensure restored optimizer state tensors reside on each param's device, while keeping
    ``step`` on CPU whenever the param group is neither ``capturable`` nor ``fused``."""
    for group in opt.param_groups:
        keep_step_cpu = not (
            bool(group.get("capturable", False)) or bool(group.get("fused", False))
        )
        for p in group["params"]:
            p_state = opt.state.get(p)
            if not isinstance(p_state, dict):
                continue
            for key, val in list(p_state.items()):
                if not isinstance(val, Tensor):
                    continue
                if key == "step" and keep_step_cpu:
                    if val.device.type != "cpu":
                        p_state[key] = val.detach().to(device="cpu")
                else:
                    if val.device != p.device:
                        p_state[key] = val.detach().to(device=p.device)


def _sync_optimizer_hparams(
    opt: torch.optim.Optimizer,
    *,
    lr: float | None,
    weight_decay: float,
) -> None:
    """Sync config LR and decayed-group weight_decay onto optimizer param_groups,
    strictly preserving ``weight_decay = 0.0`` on 1-D / ``no_decay`` groups."""
    wd_f = float(weight_decay)
    for idx, group in enumerate(opt.param_groups):
        if lr is not None:
            group["lr"] = float(lr)
        name = str(group.get("name", ""))
        params = group.get("params") or ()
        is_no_decay = (
            "no_decay" in name
            or (len(opt.param_groups) > 1 and idx == 1)
            or (len(params) > 0 and all(p.ndim < 2 for p in params))
        )
        group["weight_decay"] = 0.0 if is_no_decay else wd_f


def _compute_explained_variance(y_true: Tensor, y_pred: Tensor) -> float:
    """Compute explained variance ``1 - Var(y - y_hat) / Var(y)`` safely in float32.

    Returns ``0.0`` when ``y_true`` is empty or near-constant (``Var(y) < 1e-8``),
    and ``nan`` if either input contains non-finite values.
    """
    if y_true.numel() == 0:
        return 0.0
    yt = y_true.detach().float()
    yp = y_pred.detach().float()
    if not (bool(torch.isfinite(yt).all().item()) and bool(torch.isfinite(yp).all().item())):
        return float("nan")
    var_y = torch.var(yt, unbiased=False)
    if float(var_y.item()) < 1e-8:
        return 0.0
    var_err = torch.var(yt - yp, unbiased=False)
    return float((1.0 - var_err / var_y).item())


def _reconstruct_per_seat_mc_returns(
    buffer: CSRRolloutBuffer,
    gamma: float,
) -> np.ndarray:
    """Reconstruct pure per-seat Monte Carlo terminal returns matching GAE trajectory partitioning.

    Walks backwards through each ``(episode_id, seat_id)`` trajectory accumulating
    ``reward + gamma * ret`` and resetting cleanly on ``done == True``.
    """
    assert buffer.episode_id is not None
    assert buffer.seat_id is not None
    assert buffer.reward is not None
    assert buffer.done is not None

    num_steps = len(buffer)
    if num_steps == 0:
        return np.empty((0,), dtype=np.float32)

    trajectories: dict[tuple[int, int], list[int]] = defaultdict(list)
    ep_arr = buffer.episode_id
    seat_arr = buffer.seat_id
    for idx in range(num_steps):
        trajectories[(int(ep_arr[idx]), int(seat_arr[idx]))].append(idx)

    gamma_f = float(gamma)
    rewards = buffer.reward
    dones = buffer.done
    mc_returns = np.empty(num_steps, dtype=np.float64)

    for idxs in trajectories.values():
        ret = 0.0
        for pos in range(len(idxs) - 1, -1, -1):
            i = idxs[pos]
            if bool(dones[i]):
                ret = float(rewards[i])
            else:
                ret = float(rewards[i]) + gamma_f * ret
            mc_returns[i] = ret

    return mc_returns.astype(np.float32)


def _extract_probe_tensors(
    probe_batch: CSRMinibatch | Mapping[str, Any],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Extract ``(state_feats, history, flat_actions, offsets)`` onto ``device``."""

    def _get(primary: str, alias: str | None = None) -> Any:
        if isinstance(probe_batch, CSRMinibatch):
            return getattr(probe_batch, primary)
        if primary in probe_batch:
            return probe_batch[primary]
        if alias is not None and alias in probe_batch:
            return probe_batch[alias]
        expected = f"{primary!r}" if alias is None else f"{primary!r} (or {alias!r})"
        raise KeyError(f"probe_batch missing required key {expected}")

    def _to_tensor(val: Any, dtype: torch.dtype) -> Tensor:
        if isinstance(val, Tensor):
            return val.to(device=device, dtype=dtype)
        arr = np.asarray(val)
        if not arr.flags.writeable:
            arr = arr.copy()
        return torch.as_tensor(arr, dtype=dtype, device=device)

    state_feats = _to_tensor(_get("state_feats", "state_vec"), torch.float32)
    history = _to_tensor(_get("history", "history_seq"), torch.float32)
    flat_actions = _to_tensor(_get("flat_actions"), torch.float32)
    offsets = _to_tensor(_get("offsets", "action_offsets"), torch.int64)
    return state_feats, history, flat_actions, offsets


def _check_buffer_finite(buffer: CSRRolloutBuffer) -> str | None:
    """Return the first buffer field name containing NaN/Inf, or ``None`` if all finite."""
    checks: tuple[tuple[str, np.ndarray | None], ...] = (
        ("flat_actions", buffer.flat_actions),
        ("state_feats", buffer.state_feats),
        ("history", buffer.history),
        ("full_state", buffer.full_state),
        ("old_logp", buffer.old_logp),
        ("old_value", buffer.old_value),
        ("reward", buffer.reward),
        ("belief_dist", buffer.belief_dist),
        ("belief_mask", buffer.belief_mask),
        ("belief_bombs", buffer.belief_bombs),
        ("advantages", buffer.advantages),
        ("returns", buffer.returns),
    )
    for name, arr in checks:
        if arr is None or arr.size == 0:
            continue
        if not bool(np.isfinite(arr).all()):
            return f"buffer_{name}"
    return None


def _validate_buffer_discrete_indices(
    buffer: CSRRolloutBuffer,
    *,
    num_partner_modes: int,
    num_opponent_buckets: int,
) -> None:
    """Validate discrete embedding indices ONCE on CPU (zero CUDA syncs)."""
    pm = buffer.partner_mode
    if pm is not None and pm.size > 0:
        if not np.issubdtype(pm.dtype, np.integer):
            raise TypeError(
                f"buffer.partner_mode must be an integer array, got dtype {pm.dtype}"
            )
        pm_min = int(pm.min())
        pm_max = int(pm.max())
        if pm_min < 0 or pm_max >= int(num_partner_modes):
            raise ValueError(
                f"partner_mode values must be in [0, {int(num_partner_modes) - 1}], "
                f"got min={pm_min}, max={pm_max}"
            )
    ob = buffer.opponent_bucket
    if ob is not None and ob.size > 0:
        if not np.issubdtype(ob.dtype, np.integer):
            raise TypeError(
                f"buffer.opponent_bucket must be an integer array, got dtype {ob.dtype}"
            )
        ob_min = int(ob.min())
        ob_max = int(ob.max())
        if ob_min < 0 or ob_max >= int(num_opponent_buckets):
            raise ValueError(
                f"opponent_bucket values must be in [0, {int(num_opponent_buckets) - 1}], "
                f"got min={ob_min}, max={ob_max}"
            )


# ---------------------------------------------------------------------------
# Configuration & Result Containers
# ---------------------------------------------------------------------------


@dataclass
class PPOConfig:
    """Serializable configuration for :class:`CSRVariableLengthPPOTrainer`."""

    # Optimizers
    actor_lr: float = 3e-4
    v_pub_lr: float = 3e-4
    critic_lr: float = 5e-4
    weight_decay: float = 1e-4
    critic_weight_decay: float | None = None
    adam_eps: float = 1e-5

    # PPO objective & clipping
    ppo_epochs: int = 4
    clip_eps: float = 0.2
    value_clip_eps: float | None = 0.2
    max_grad_norm: float = 0.5
    ent_coef: float = 0.01
    belief_coef: float = 0.15
    v_pub_coef: float = 0.5
    critic_coef: float = 1.0
    target_kl: float | None = 0.03

    # BC->PPO trust-region anchor (frozen or sliding-EMA ref_model KL) & logit L2 regularization
    ref_kl_coef: float = 0.0
    ref_kl_coef_end: float | None = None
    ref_kl_decay_updates: int = 400
    ref_kl_fwd_weight: float = 0.0
    ref_kl_ema_tau: float = 0.0
    logit_l2_coef: float = 0.0
    rollout_temperature: float = 1.0

    # GAE & action-budget minibatch packing
    gamma: float = 1.0
    gae_lambda: float = 0.95
    max_action_tokens: int = 16384
    max_steps_per_minibatch: int = 512
    min_tail_steps: int = 16
    normalize_adv_by_regime: bool = False
    min_regime_bucket_size: int = 256

    # Critic-only warmup & Actor LR linear ramp + optional cosine decay
    critic_warmup_updates: int = 5
    critic_warmup_min_updates: int = 2
    critic_warmup_target_ev: float = 0.45
    critic_warmup_use_oos_mc: bool = False
    actor_lr_warmup_updates: int = 5
    actor_lr_min: float | None = None
    actor_lr_decay_updates: int = 0

    # Mixed precision (AMP) & V_pub representation isolation
    use_amp: bool = True
    amp_dtype: str = "auto"
    detach_v_pub: bool = True

    # P0 GPU foundation & optimization controls
    oracle_debug_checks: bool = False
    gpu_resident_buffer: bool | None = None
    gpu_resident_min_free_gb: float = DEFAULT_GPU_RESIDENT_MIN_FREE_GB
    cache_ref_log_probs: bool = True
    use_fused_adamw: bool | None = None
    max_consecutive_scaler_skips: int = 8

    # Auxiliary / fine-grained controls
    belief_dist_weight: float = 1.0
    belief_bomb_weight: float = 1.0
    normalize_advantages: bool = True
    adv_eps: float = 1e-8
    shuffle_minibatches: bool = True
    clip_value_during_warmup: bool = False
    early_stop_kl_multiplier: float = 1.5
    auto_rollback_on_update: bool = False
    minibatch_seed: int | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.actor_lr) and self.actor_lr > 0.0):
            raise ValueError(f"actor_lr must be finite and > 0, got {self.actor_lr!r}")
        if not (math.isfinite(self.v_pub_lr) and self.v_pub_lr > 0.0):
            raise ValueError(f"v_pub_lr must be finite and > 0, got {self.v_pub_lr!r}")
        if not (math.isfinite(self.critic_lr) and self.critic_lr > 0.0):
            raise ValueError(f"critic_lr must be finite and > 0, got {self.critic_lr!r}")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0.0):
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay!r}")
        if self.critic_weight_decay is not None and not (
            math.isfinite(self.critic_weight_decay) and self.critic_weight_decay >= 0.0
        ):
            raise ValueError(
                f"critic_weight_decay must be None or finite >= 0, got {self.critic_weight_decay!r}"
            )
        if not (math.isfinite(self.adam_eps) and self.adam_eps > 0.0):
            raise ValueError(f"adam_eps must be finite and > 0, got {self.adam_eps!r}")
        if int(self.ppo_epochs) < 1:
            raise ValueError(f"ppo_epochs must be >= 1, got {self.ppo_epochs!r}")
        if not (math.isfinite(self.clip_eps) and self.clip_eps > 0.0):
            raise ValueError(f"clip_eps must be finite and > 0, got {self.clip_eps!r}")
        if self.value_clip_eps is not None and not (
            math.isfinite(self.value_clip_eps) and self.value_clip_eps >= 0.0
        ):
            raise ValueError(
                f"value_clip_eps must be None or finite >= 0, got {self.value_clip_eps!r}"
            )
        if not (math.isfinite(self.max_grad_norm) and self.max_grad_norm > 0.0):
            raise ValueError(f"max_grad_norm must be finite and > 0, got {self.max_grad_norm!r}")

        for name in (
            "ent_coef",
            "belief_coef",
            "v_pub_coef",
            "critic_coef",
            "ref_kl_coef",
            "logit_l2_coef",
            "belief_dist_weight",
            "belief_bomb_weight",
        ):
            val = float(getattr(self, name))
            if not (math.isfinite(val) and val >= 0.0):
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")

        if self.ref_kl_coef_end is not None and not (
            math.isfinite(self.ref_kl_coef_end) and self.ref_kl_coef_end >= 0.0
        ):
            raise ValueError(
                f"ref_kl_coef_end must be None or finite >= 0, got {self.ref_kl_coef_end!r}"
            )
        if int(self.ref_kl_decay_updates) < 1:
            raise ValueError(
                f"ref_kl_decay_updates must be >= 1, got {self.ref_kl_decay_updates!r}"
            )
        if not (math.isfinite(self.ref_kl_fwd_weight) and 0.0 <= self.ref_kl_fwd_weight <= 1.0):
            raise ValueError(
                f"ref_kl_fwd_weight must be finite and in [0, 1], got {self.ref_kl_fwd_weight!r}"
            )
        if not (math.isfinite(self.ref_kl_ema_tau) and 0.0 <= self.ref_kl_ema_tau <= 1.0):
            raise ValueError(
                f"ref_kl_ema_tau must be finite and in [0, 1], got {self.ref_kl_ema_tau!r}"
            )
        if not (math.isfinite(self.rollout_temperature) and self.rollout_temperature > 0.0):
            raise ValueError(
                f"rollout_temperature must be finite and > 0, got {self.rollout_temperature!r}"
            )

        if self.target_kl is not None and not (
            math.isfinite(self.target_kl) and self.target_kl >= 0.0
        ):
            raise ValueError(f"target_kl must be None or finite >= 0, got {self.target_kl!r}")
        if not (math.isfinite(self.gamma) and 0.0 <= self.gamma <= 1.0):
            raise ValueError(f"gamma must be in [0, 1], got {self.gamma!r}")
        if not (math.isfinite(self.gae_lambda) and 0.0 <= self.gae_lambda <= 1.0):
            raise ValueError(f"gae_lambda must be in [0, 1], got {self.gae_lambda!r}")
        if int(self.max_action_tokens) < 1:
            raise ValueError(
                f"max_action_tokens must be >= 1, got {self.max_action_tokens!r}"
            )
        if int(self.max_steps_per_minibatch) < 1:
            raise ValueError(
                f"max_steps_per_minibatch must be >= 1, got {self.max_steps_per_minibatch!r}"
            )
        if int(self.min_tail_steps) < 0:
            raise ValueError(
                f"min_tail_steps must be >= 0, got {self.min_tail_steps!r}"
            )
        if int(self.min_regime_bucket_size) < 1:
            raise ValueError(
                f"min_regime_bucket_size must be >= 1, got {self.min_regime_bucket_size!r}"
            )
        if int(self.critic_warmup_updates) < 0:
            raise ValueError(
                f"critic_warmup_updates must be >= 0, got {self.critic_warmup_updates!r}"
            )
        if int(self.critic_warmup_min_updates) < 0:
            raise ValueError(
                f"critic_warmup_min_updates must be >= 0, got {self.critic_warmup_min_updates!r}"
            )
        if not math.isfinite(self.critic_warmup_target_ev):
            raise ValueError(
                f"critic_warmup_target_ev must be finite, got {self.critic_warmup_target_ev!r}"
            )
        if int(self.actor_lr_warmup_updates) < 0:
            raise ValueError(
                f"actor_lr_warmup_updates must be >= 0, got {self.actor_lr_warmup_updates!r}"
            )
        if self.actor_lr_min is not None and not (
            math.isfinite(self.actor_lr_min) and 0.0 <= self.actor_lr_min <= self.actor_lr
        ):
            raise ValueError(
                f"actor_lr_min must be None or finite in [0, actor_lr], got {self.actor_lr_min!r}"
            )
        if int(self.actor_lr_decay_updates) < 0:
            raise ValueError(
                f"actor_lr_decay_updates must be >= 0, got {self.actor_lr_decay_updates!r}"
            )
        if not (math.isfinite(self.early_stop_kl_multiplier) and self.early_stop_kl_multiplier > 0.0):
            raise ValueError(
                f"early_stop_kl_multiplier must be > 0, got {self.early_stop_kl_multiplier!r}"
            )
        if not (math.isfinite(self.adv_eps) and self.adv_eps > 0.0):
            raise ValueError(f"adv_eps must be finite and > 0, got {self.adv_eps!r}")

        amp_key = str(self.amp_dtype).strip().lower()
        if amp_key not in _AMP_DTYPE_ALIASES:
            raise ValueError(
                f"amp_dtype must be one of {sorted(_AMP_DTYPE_ALIASES.keys())}, got {self.amp_dtype!r}"
            )
        self.amp_dtype = _AMP_DTYPE_ALIASES[amp_key]

        if not (
            math.isfinite(self.gpu_resident_min_free_gb)
            and self.gpu_resident_min_free_gb >= 0.0
        ):
            raise ValueError(
                f"gpu_resident_min_free_gb must be finite and >= 0, got {self.gpu_resident_min_free_gb!r}"
            )
        if int(self.max_consecutive_scaler_skips) < 1:
            raise ValueError(
                f"max_consecutive_scaler_skips must be >= 1, got {self.max_consecutive_scaler_skips!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize config into plain Python primitives (JSON & ``weights_only=True`` safe)."""
        raw = asdict(self)
        out: dict[str, Any] = {}
        for k, v in raw.items():
            if v is None or isinstance(v, (bool, int, float, str)):
                out[k] = v
            else:
                out[k] = str(v)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PPOConfig:
        """Reconstruct a :class:`PPOConfig` from a serialized dictionary."""
        valid_keys = set(cls.__dataclass_fields__.keys())
        unknown = set(data.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown PPOConfig keys: {sorted(unknown)}")
        return cls(**dict(data))


@dataclass
class UpdateResult:
    """Complete metrics and watchdog decision returned by :meth:`CSRVariableLengthPPOTrainer.update`."""

    policy_loss: float
    critic_loss: float
    v_pub_loss: float
    belief_loss: float
    norm_entropy: float
    approx_kl: float
    clip_frac: float
    oracle_ev: float
    v_pub_ev: float
    actor_grad_norm: float
    critic_grad_norm: float
    in_critic_warmup: bool
    is_finite: bool
    action_change_rate: float | None
    watchdog_decision: WatchdogDecision

    # Extended diagnostics
    oracle_ev_pre: float = 0.0
    oracle_ev_pre_mc: float = 0.0
    ref_kl: float = 0.0
    ref_kl_rev: float = 0.0
    ref_kl_fwd: float = 0.0
    ref_kl_coef_used: float = 0.0
    logit_l2_loss: float = 0.0
    v_pub_grad_norm: float = 0.0
    belief_kl_loss: float = 0.0
    belief_bce_loss: float = 0.0
    raw_entropy: float = 0.0
    update_step: int = 0
    epochs_completed: int = 0
    actor_epochs_completed: int = 0
    actor_minibatches_applied: int = 0
    critic_minibatches_applied: int = 0
    early_stopped_kl: bool = False
    num_minibatches: int = 0
    num_steps: int = 0
    num_decision_steps: int = 0
    num_wild_steps: int = 0
    actor_lr: float = 0.0
    v_pub_lr: float = 0.0
    critic_lr: float = 0.0
    scaler_skipped_minibatches: int = 0
    exited_critic_warmup: bool = False
    non_finite_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a flat JSON/logging-friendly dictionary of update metrics."""
        data = asdict(self)
        data["watchdog_action"] = self.watchdog_decision.action
        data["watchdog_triggers"] = list(self.watchdog_decision.triggers)
        return data


# ---------------------------------------------------------------------------
# CSR Variable-Length PPO Trainer
# ---------------------------------------------------------------------------


class CSRVariableLengthPPOTrainer:
    """Strictly O(total_N) variable-length CSR PPO trainer for :class:`DanKSv4Net`."""

    def __init__(
        self,
        model: DanKSv4Net,
        config: PPOConfig | None = None,
        *,
        device: str | torch.device | None = None,
        watchdog: TrainingWatchdog | None = None,
        checkpoint_manager: AtomicCheckpointManager | None = None,
        actor_scheduler: Any | None = None,
        v_pub_scheduler: Any | None = None,
        critic_scheduler: Any | None = None,
        ref_model: DanKSv4Net | None = None,
    ) -> None:
        self.config: PPOConfig = config if config is not None else PPOConfig()
        raw_model = _eager_module(model)

        if not isinstance(raw_model, DanKSv4Net):
            raise TypeError(
                f"CSRVariableLengthPPOTrainer expects a DanKSv4Net, got {type(raw_model).__name__}"
            )
        if raw_model.deploy_only or raw_model.oracle_critic is None:
            raise ValueError(
                "CSRVariableLengthPPOTrainer requires a full training DanKSv4Net "
                "(deploy_only=False with non-None oracle_critic)."
            )
        if self.config.belief_coef > 0.0 and raw_model.belief_head is None:
            raise ValueError(
                "CSRVariableLengthPPOTrainer requires a non-None belief_head when belief_coef > 0."
            )
        raw_model.assert_oracle_disjoint()

        if device is None:
            inferred_device = next(raw_model.parameters()).device
            self.device: torch.device = torch.device(inferred_device)
        else:
            self.device = torch.device(device)
            model.to(self.device)

        self.model: DanKSv4Net = model
        self._raw_model: DanKSv4Net = raw_model

        # Configure hot-path OracleCritic debug checks (validated once on CPU in Layer 1 instead).
        raw_model.oracle_critic.debug_checks = bool(self.config.oracle_debug_checks)

        # Three strictly disjoint parameter lists & dedicated AdamW optimizers.
        self._actor_params: list[nn.Parameter] = (
            raw_model.actor_backbone_parameters() + raw_model.belief_parameters()
        )
        self._v_pub_params: list[nn.Parameter] = raw_model.v_pub_parameters()
        self._critic_params: list[nn.Parameter] = raw_model.oracle_critic_parameters()

        self._actor_base_lr: float = float(self.config.actor_lr)
        self._v_pub_base_lr: float = float(self.config.v_pub_lr)
        self._critic_base_lr: float = float(self.config.critic_lr)
        self._lr_scale: float = 1.0

        self._adamw_supports_fused: bool = _adamw_supports_fused()
        if self.config.use_fused_adamw is None:
            self._use_fused_adamw: bool = bool(
                self.device.type == "cuda" and self._adamw_supports_fused
            )
        else:
            self._use_fused_adamw = bool(
                self.config.use_fused_adamw
                and self.device.type == "cuda"
                and self._adamw_supports_fused
            )
        adamw_fused_kwargs: dict[str, Any] = (
            {"fused": True} if self._use_fused_adamw else {}
        )

        self.actor_optimizer = torch.optim.AdamW(
            _split_weight_decay_groups(
                self._actor_params,
                lr=self._actor_base_lr,
                weight_decay=float(self.config.weight_decay),
                name_prefix="actor_belief",
            ),
            lr=self._actor_base_lr,
            weight_decay=float(self.config.weight_decay),
            eps=float(self.config.adam_eps),
            **adamw_fused_kwargs,
        )
        self.v_pub_optimizer = torch.optim.AdamW(
            _split_weight_decay_groups(
                self._v_pub_params,
                lr=self._v_pub_base_lr,
                weight_decay=float(self.config.weight_decay),
                name_prefix="v_pub",
            ),
            lr=self._v_pub_base_lr,
            weight_decay=float(self.config.weight_decay),
            eps=float(self.config.adam_eps),
            **adamw_fused_kwargs,
        )
        critic_weight_decay = (
            float(self.config.critic_weight_decay)
            if self.config.critic_weight_decay is not None
            else float(self.config.weight_decay)
        )
        self.critic_optimizer = torch.optim.AdamW(
            _split_weight_decay_groups(
                self._critic_params,
                lr=self._critic_base_lr,
                weight_decay=critic_weight_decay,
                name_prefix="oracle_critic",
            ),
            lr=self._critic_base_lr,
            weight_decay=critic_weight_decay,
            eps=float(self.config.adam_eps),
            **adamw_fused_kwargs,
        )
        self._oracle_accepts_opponent_bucket: bool = (
            "opponent_bucket"
            in inspect.signature(raw_model.forward_oracle_critic).parameters
        )

        # Optional eval-only reference model for BC->PPO KL trust-region anchor.
        # Verified 100% parameter- & storage-disjoint from self.model BEFORE freezing; NEVER
        # registered in any optimizer, and only persisted in trainer state_dict when
        # ref_kl_ema_tau > 0.0 (sliding EMA mode).
        self.ref_model: DanKSv4Net | None = None
        self._best_ref_model_state_dict: dict[str, Tensor] | None = None
        if ref_model is not None:
            raw_ref = _eager_module(ref_model)
            if not isinstance(raw_ref, DanKSv4Net):
                raise TypeError(
                    f"ref_model must be a DanKSv4Net or None, got {type(raw_ref).__name__}"
                )
            model_param_ids = {id(p) for p in raw_model.parameters()}
            model_storages = {
                p.untyped_storage().data_ptr()
                for p in raw_model.parameters()
                if p.untyped_storage().nbytes() > 0
            }
            ref_params = list(raw_ref.parameters())
            ref_param_ids = {id(p) for p in ref_params}
            ref_storages = {
                p.untyped_storage().data_ptr()
                for p in ref_params
                if p.untyped_storage().nbytes() > 0
            }
            if not model_param_ids.isdisjoint(ref_param_ids):
                raise ValueError(
                    "ref_model shares Parameter objects with model; pass an independent frozen copy."
                )
            if not model_storages.isdisjoint(ref_storages):
                raise ValueError(
                    "ref_model shares underlying tensor storage with model; pass an independent frozen copy."
                )
            ref_model.to(self.device)
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            self.ref_model = ref_model
            if float(self.config.ref_kl_ema_tau) > 0.0:
                self._best_ref_model_state_dict = {
                    str(k): v.detach().cpu().clone()
                    for k, v in raw_ref.state_dict().items()
                }

        self.assert_optimizer_disjoint()

        # Optional external LR schedulers (persisted in state_dict).
        self.actor_scheduler: Any | None = actor_scheduler
        self.v_pub_scheduler: Any | None = v_pub_scheduler
        self.critic_scheduler: Any | None = critic_scheduler

        # AMP & GradScaler configuration via hardware-aware amp_utils (GradScaler ONLY for fp16 on CUDA).
        self.amp_enabled, self.amp_torch_dtype, self._scaler_enabled = resolve_amp_config(
            self.device,
            use_amp=bool(self.config.use_amp),
            requested_dtype=self.config.amp_dtype,
        )

        scaler_device = "cuda" if self.device.type == "cuda" else "cpu"
        self.scaler = torch.amp.GradScaler(scaler_device, enabled=self._scaler_enabled)

        # Diagnostics for P0 GPU-resident buffer & ref_log_probs caching
        self.last_update_used_gpu_resident: bool = False
        self.last_update_cached_ref_log_probs: bool = False

        # Watchdog & AtomicCheckpointManager integration
        self.watchdog: TrainingWatchdog = (
            watchdog
            if watchdog is not None
            else TrainingWatchdog(
                WatchdogConfig(critic_warmup_updates=int(self.config.critic_warmup_updates))
            )
        )
        self.checkpoint_manager: AtomicCheckpointManager | None = checkpoint_manager

        # Training progress & warmup state
        self.update_step: int = 0
        self.in_critic_warmup: bool = int(self.config.critic_warmup_updates) > 0
        self._warmup_end_step: int = int(self.config.critic_warmup_updates)
        self._warmup_min_end_step: int = int(self.config.critic_warmup_min_updates)
        self.actor_unfrozen_step: int | None = None if self.in_critic_warmup else 0
        self.actor_updates_since_unfreeze: int = 0
        self.last_probe_argmax: list[int] | None = None
        self._initial_probe_argmax: Tensor | None = None
        self._last_probe_step: int | None = None
        self._minibatch_epoch_counter: int = 0

    # -- Properties & Disjointness Audit ------------------------------------

    @property
    def _last_probe_argmax(self) -> list[int] | None:
        return self.last_probe_argmax

    @_last_probe_argmax.setter
    def _last_probe_argmax(self, value: list[int] | Tensor | None) -> None:
        if value is None:
            self.last_probe_argmax = None
        elif isinstance(value, Tensor):
            self.last_probe_argmax = [int(x) for x in value.detach().cpu().reshape(-1).tolist()]
        else:
            self.last_probe_argmax = [int(x) for x in value]

    @property
    def initial_probe_argmax(self) -> Tensor | None:
        """Frozen initial BC reference probe argmax (1-D CPU int64 Tensor), or ``None``."""
        return self._initial_probe_argmax

    @property
    def _actor_updates_since_unfreeze(self) -> int:
        return self.actor_updates_since_unfreeze

    @_actor_updates_since_unfreeze.setter
    def _actor_updates_since_unfreeze(self, value: int) -> None:
        self.actor_updates_since_unfreeze = int(value)

    @property
    def current_actor_lr(self) -> float:
        return float(self.actor_optimizer.param_groups[0]["lr"])

    @property
    def current_v_pub_lr(self) -> float:
        return float(self.v_pub_optimizer.param_groups[0]["lr"])

    @property
    def current_critic_lr(self) -> float:
        return float(self.critic_optimizer.param_groups[0]["lr"])

    @property
    def scaler_enabled(self) -> bool:
        return self._scaler_enabled

    @property
    def fused_adamw_enabled(self) -> bool:
        return self._use_fused_adamw

    @property
    def current_ref_kl_coef(self) -> float:
        """Current annealed reference-policy KL coefficient ``beta_t`` (``0.0`` during critic warmup)."""
        if (
            self.in_critic_warmup
            or self.ref_model is None
            or float(self.config.ref_kl_coef) <= 0.0
        ):
            return 0.0
        if self.config.ref_kl_coef_end is None:
            return float(self.config.ref_kl_coef)
        frac = min(
            1.0,
            max(
                0.0,
                float(self.actor_updates_since_unfreeze)
                / float(self.config.ref_kl_decay_updates),
            ),
        )
        return float(self.config.ref_kl_coef) + frac * (
            float(self.config.ref_kl_coef_end) - float(self.config.ref_kl_coef)
        )

    def assert_optimizer_disjoint(self) -> None:
        """Strictly verify all 3 optimizers are non-empty, pairwise disjoint, and cover 100% of model params."""
        self._raw_model.assert_oracle_disjoint()

        def _extract_params(opt: torch.optim.Optimizer) -> list[nn.Parameter]:
            out: list[nn.Parameter] = []
            for group in opt.param_groups:
                out.extend(group["params"])
            return out

        actor_list = _extract_params(self.actor_optimizer)
        v_pub_list = _extract_params(self.v_pub_optimizer)
        critic_list = _extract_params(self.critic_optimizer)

        if not actor_list:
            raise AssertionError("actor_optimizer must have non-empty parameters")
        if not v_pub_list:
            raise AssertionError("v_pub_optimizer must have non-empty parameters")
        if not critic_list:
            raise AssertionError("critic_optimizer must have non-empty parameters")

        actor_set = set(actor_list)
        v_pub_set = set(v_pub_list)
        critic_set = set(critic_list)

        if len(actor_list) != len(actor_set):
            raise AssertionError("Duplicate parameters in actor_optimizer")
        if len(v_pub_list) != len(v_pub_set):
            raise AssertionError("Duplicate parameters in v_pub_optimizer")
        if len(critic_list) != len(critic_set):
            raise AssertionError("Duplicate parameters in critic_optimizer")

        if not actor_set.isdisjoint(v_pub_set):
            raise AssertionError("actor_optimizer and v_pub_optimizer share parameters!")
        if not actor_set.isdisjoint(critic_set):
            raise AssertionError("actor_optimizer and critic_optimizer share parameters!")
        if not v_pub_set.isdisjoint(critic_set):
            raise AssertionError("v_pub_optimizer and critic_optimizer share parameters!")

        all_model_params = set(self._raw_model.parameters())
        union_params = actor_set | v_pub_set | critic_set
        if union_params != all_model_params:
            missing = len(all_model_params - union_params)
            extra = len(union_params - all_model_params)
            raise AssertionError(
                f"Optimizer partition mismatch with model.parameters(): missing={missing}, extra={extra}"
            )

        # Storage-level disjointness across all 3 parameter groups
        def _storages(params: list[nn.Parameter]) -> set[int]:
            return {
                p.untyped_storage().data_ptr()
                for p in params
                if p.untyped_storage().nbytes() > 0
            }

        s_actor = _storages(actor_list)
        s_vpub = _storages(v_pub_list)
        s_critic = _storages(critic_list)
        if not s_actor.isdisjoint(s_vpub):
            raise AssertionError("actor_optimizer and v_pub_optimizer share underlying tensor storage!")
        if not s_actor.isdisjoint(s_critic):
            raise AssertionError("actor_optimizer and critic_optimizer share underlying tensor storage!")
        if not s_vpub.isdisjoint(s_critic):
            raise AssertionError("v_pub_optimizer and critic_optimizer share underlying tensor storage!")

        if self.ref_model is not None:
            raw_ref = _eager_module(self.ref_model)
            ref_params = list(raw_ref.parameters())
            ref_ids = {id(p) for p in ref_params}
            model_ids = {id(p) for p in all_model_params}
            if not ref_ids.isdisjoint(model_ids):
                raise AssertionError("ref_model shares Parameter objects with model!")
            s_ref = _storages(ref_params)
            if not s_ref.isdisjoint(s_actor | s_vpub | s_critic):
                raise AssertionError("ref_model shares underlying tensor storage with model!")

    # -- Internal Helpers ---------------------------------------------------

    def _autocast_context(self) -> Any:
        if self.amp_enabled:
            return torch.amp.autocast(device_type="cuda", dtype=self.amp_torch_dtype)
        return nullcontext()

    def _zero_all_grads(self) -> None:
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.v_pub_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)

    def _call_oracle_critic(
        self,
        full_state: Tensor,
        history: Tensor,
        partner_mode: Tensor,
        opponent_bucket: Tensor | None = None,
    ) -> Tensor:
        if self._oracle_accepts_opponent_bucket:
            return self.model.forward_oracle_critic(
                full_state, history, partner_mode, opponent_bucket
            )
        return self.model.forward_oracle_critic(full_state, history, partner_mode)

    def _apply_actor_lr_for_unfrozen_step(self) -> float:
        """Apply linear warmup ramp and optional cosine decay on ``actor_optimizer`` LR."""
        ramp_updates = int(self.config.actor_lr_warmup_updates)
        u = int(self.actor_updates_since_unfreeze)
        if ramp_updates > 0 and u < ramp_updates:
            ramp_idx = u + 1
            ramp_factor = min(1.0, ramp_idx / float(ramp_updates))
            target_lr = self._actor_base_lr * ramp_factor
            for group in self.actor_optimizer.param_groups:
                group["lr"] = target_lr
            return target_lr
        if self.actor_scheduler is None:
            decay_updates = int(self.config.actor_lr_decay_updates)
            if self.config.actor_lr_min is not None and decay_updates > 0:
                lr_max = self._actor_base_lr
                lr_min = float(self.config.actor_lr_min) * self._lr_scale
                decay_pos = max(0, u - ramp_updates)
                progress = min(1.0, float(decay_pos) / float(decay_updates))
                target_lr = lr_min + 0.5 * (1.0 + math.cos(math.pi * progress)) * (
                    lr_max - lr_min
                )
            else:
                target_lr = self._actor_base_lr
            for group in self.actor_optimizer.param_groups:
                group["lr"] = target_lr
            return target_lr
        return self.current_actor_lr

    def _apply_actor_lr(self) -> float:
        """Apply scheduled actor LR (linear warmup ramp + optional cosine decay)."""
        return self._apply_actor_lr_for_unfrozen_step()

    def _eval_probe_on_model(
        self,
        model_obj: DanKSv4Net,
        probe_batch: CSRMinibatch | Mapping[str, Any],
    ) -> tuple[list[int], bool]:
        try:
            model_device = next(model_obj.parameters()).device
        except StopIteration:
            model_device = self.device
        state_feats, history, flat_actions, offsets = _extract_probe_tensors(
            probe_batch, device=model_device
        )
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", dtype=self.amp_torch_dtype)
            if (self.amp_enabled and model_device.type == "cuda")
            else nullcontext()
        )
        was_training = model_obj.training
        model_obj.eval()
        try:
            with torch.no_grad():
                with amp_ctx:
                    pub_out = model_obj.forward_public(
                        state_feats,
                        history,
                        flat_actions,
                        offsets,
                        return_belief=False,
                        detach_v_pub=True,
                    )
                logits_f = pub_out.flat_logits.float()
                if not bool(torch.isfinite(logits_f).all().item()):
                    return [], False
                argmax_idx = segment_argmax(logits_f, offsets)
                return [int(x) for x in argmax_idx.detach().cpu().tolist()], True
        finally:
            model_obj.train(was_training)

    def _eval_probe_internal(
        self,
        probe_batch: CSRMinibatch | Mapping[str, Any],
    ) -> tuple[list[int], bool]:
        return self._eval_probe_on_model(self.model, probe_batch)

    def seed_initial_probe_argmax(
        self,
        probe_batch: CSRMinibatch | Mapping[str, Any],
        anchor_model: DanKSv4Net | None = None,
    ) -> Tensor:
        """Evaluate and permanently freeze initial BC probe argmax if not yet seeded.

        Uses ``anchor_model`` when supplied, else ``self.ref_model`` if wired, else
        ``self.model``. Runs through the trainer's exact probe/autocast path and is
        strictly idempotent once seeded.
        """
        if self._initial_probe_argmax is None:
            target_model = (
                anchor_model
                if anchor_model is not None
                else (self.ref_model if self.ref_model is not None else self.model)
            )
            argmax_list, is_finite = self._eval_probe_on_model(target_model, probe_batch)
            if not is_finite:
                raise FloatingPointError(
                    "Non-finite policy logits encountered while seeding initial_probe_argmax"
                )
            self._initial_probe_argmax = torch.tensor(argmax_list, dtype=torch.int64)
        return self._initial_probe_argmax

    def _ensure_initial_probe_argmax(
        self,
        probe_batch: CSRMinibatch | Mapping[str, Any],
        curr_probe_argmax: list[int] | None = None,
    ) -> bool:
        """Freeze ``initial_probe_argmax`` once from ``ref_model`` (if wired) else first probe eval."""
        if self._initial_probe_argmax is not None:
            return True
        if self.ref_model is not None:
            init_am, ok = self._eval_probe_on_model(self.ref_model, probe_batch)
            if not ok:
                return False
            self._initial_probe_argmax = torch.tensor(init_am, dtype=torch.int64)
            return True
        if curr_probe_argmax is not None:
            self._initial_probe_argmax = torch.tensor(
                [int(x) for x in curr_probe_argmax], dtype=torch.int64
            )
            return True
        init_am, ok = self._eval_probe_internal(probe_batch)
        if not ok:
            return False
        self._initial_probe_argmax = torch.tensor(init_am, dtype=torch.int64)
        return True

    def evaluate_probe_argmax(
        self,
        probe_batch: CSRMinibatch | Mapping[str, Any],
    ) -> list[int]:
        """Compute deterministic per-segment argmax actions on a fixed reference probe batch."""
        argmax_list, is_finite = self._eval_probe_internal(probe_batch)
        if not is_finite:
            raise FloatingPointError("Non-finite policy logits encountered on probe_batch")
        return argmax_list

    def _update_ref_model_ema(self) -> None:
        """Advance sliding EMA reference anchor weights in-place toward ``self._raw_model``."""
        if self.ref_model is None:
            return
        tau = float(self.config.ref_kl_ema_tau)
        if tau <= 0.0:
            return
        raw_ref = _eager_module(self.ref_model)
        src_sd = self._raw_model.state_dict()
        with torch.no_grad():
            for k, ref_t in raw_ref.state_dict().items():
                src_t = src_sd.get(k)
                if src_t is None or not ref_t.is_floating_point():
                    continue
                ref_t.mul_(1.0 - tau).add_(
                    src_t.detach().to(device=ref_t.device, dtype=ref_t.dtype),
                    alpha=tau,
                )
        raw_ref.eval()
        for p in raw_ref.parameters():
            p.requires_grad_(False)

    def _precompute_ref_log_probs(
        self,
        buffer: CSRRolloutBuffer,
    ) -> tuple[Tensor | None, str | None]:
        """Precompute exact ``float32`` per-token reference log-probabilities ONCE per update.

        Runs ``self.ref_model.forward_public(...)`` under ``torch.no_grad()`` +
        ``self._autocast_context()``, casts logits to ``float32``, computes
        ``segment_log_softmax`` in strict ``float32``, and verifies finiteness once.
        """
        assert self.ref_model is not None
        assert buffer.offsets is not None
        assert buffer.lengths is not None
        assert buffer.state_feats is not None
        assert buffer.history is not None
        assert buffer.flat_actions is not None

        num_steps = len(buffer)
        total_tokens = int(buffer.total_action_tokens)
        if num_steps == 0 or total_tokens == 0:
            return torch.empty((0,), dtype=torch.float32, device=self.device), None

        if self.ref_model.training:
            self.ref_model.eval()

        # No-grad forward uses ~10x less VRAM than backward, so use generous chunk budgets
        # (typically 1 single call for small/medium rollouts, 2-3 chunks for 256-game rollouts).
        ref_max_tokens = max(int(self.config.max_action_tokens) * 2, 65536)
        ref_max_steps = max(int(self.config.max_steps_per_minibatch) * 2, 2048)

        gpu_tensors = buffer.get_gpu_tensors()
        use_gpu_src = (
            gpu_tensors is not None
            and buffer.gpu_resident_device is not None
            and self.device.type == "cuda"
            and buffer.gpu_resident_device == _resolve_cuda_device(self.device)
        )

        out = torch.empty((total_tokens,), dtype=torch.float32, device=self.device)
        logits_finite = torch.tensor(True, dtype=torch.bool, device=self.device)
        logp_finite = torch.tensor(True, dtype=torch.bool, device=self.device)

        offsets_np = buffer.offsets
        lengths_np = buffer.lengths

        # Partition contiguous step ranges [start, end) within the no-grad token/step budget.
        chunks: list[tuple[int, int]] = []
        c_start = 0
        c_tokens = 0
        for s_idx in range(num_steps):
            n_tok = int(lengths_np[s_idx])
            if s_idx > c_start and (
                c_tokens + n_tok > ref_max_tokens
                or (s_idx - c_start) >= ref_max_steps
            ):
                chunks.append((c_start, s_idx))
                c_start = s_idx
                c_tokens = 0
            c_tokens += n_tok
        if c_start < num_steps:
            chunks.append((c_start, num_steps))

        with torch.no_grad():
            for start, end in chunks:
                tok_start = int(offsets_np[start])
                tok_end = int(offsets_np[end])
                if use_gpu_src:
                    assert gpu_tensors is not None
                    st_all = gpu_tensors["state_feats"]
                    hist_all = gpu_tensors["history"]
                    fa_all = gpu_tensors["flat_actions"]
                    off_all = gpu_tensors["offsets"]
                    assert st_all is not None and hist_all is not None
                    assert fa_all is not None and off_all is not None
                    st_t = st_all[start:end]
                    hist_t = hist_all[start:end]
                    fa_t = fa_all[tok_start:tok_end]
                    offs_t = off_all[start : end + 1] - tok_start
                else:
                    st_t = torch.from_numpy(
                        np.ascontiguousarray(buffer.state_feats[start:end])
                    ).to(device=self.device, dtype=torch.float32)
                    hist_t = torch.from_numpy(
                        np.ascontiguousarray(buffer.history[start:end])
                    ).to(device=self.device, dtype=torch.float32)
                    fa_t = torch.from_numpy(
                        np.ascontiguousarray(buffer.flat_actions[tok_start:tok_end])
                    ).to(device=self.device, dtype=torch.float32)
                    offs_t = torch.from_numpy(
                        np.ascontiguousarray(offsets_np[start : end + 1] - tok_start)
                    ).to(device=self.device, dtype=torch.int64)

                with self._autocast_context():
                    ref_out = self.ref_model.forward_public(
                        st_t,
                        hist_t,
                        fa_t,
                        offs_t,
                        return_belief=False,
                        detach_v_pub=True,
                    )
                ref_logits_f = ref_out.flat_logits.float()
                logits_finite = logits_finite & torch.isfinite(ref_logits_f).all()
                chunk_ref_lp = segment_log_softmax(ref_logits_f, offs_t)
                logp_finite = logp_finite & torch.isfinite(chunk_ref_lp).all()
                out[tok_start:tok_end] = chunk_ref_lp

        if not bool((logits_finite & logp_finite).item()):
            if not bool(logits_finite.item()):
                return None, "ref_policy_logits"
            return None, "ref_log_probs"
        return out, None

    @staticmethod
    def _diagnose_non_finite_reason(
        layer2_checks: list[tuple[str, Tensor]],
        grad_norm_tensors: list[tuple[str, Tensor]],
        total_loss: Tensor,
    ) -> tuple[str, float, float]:
        """Inspect named GPU tensors on the rare non-finite abort path to preserve exact reasons."""
        for name, tensor in layer2_checks:
            if not bool(torch.isfinite(tensor).all().item()):
                return name, float("nan"), float("nan")
        for label, gn_t in grad_norm_tensors:
            if not bool(torch.isfinite(gn_t).all().item()):
                return f"{label}_grad_norm", float(total_loss.detach().item()), float("nan")
        return "total_loss", float("nan"), float("nan")

    def _evaluate_buffer_explained_variance(
        self,
        buffer: CSRRolloutBuffer,
    ) -> tuple[float, float, bool]:
        """Compute exact post-update ``(oracle_ev, v_pub_ev, all_finite)`` in O(B) no-grad chunks."""
        assert buffer.full_state is not None
        assert buffer.state_feats is not None
        assert buffer.history is not None
        assert buffer.partner_mode is not None
        assert buffer.returns is not None

        num_steps = len(buffer)
        if num_steps == 0:
            return 0.0, 0.0, True

        chunk_size = max(1, int(self.config.max_steps_per_minibatch))
        gpu_tensors = buffer.get_gpu_tensors()
        use_gpu_src = (
            gpu_tensors is not None
            and buffer.gpu_resident_device is not None
            and self.device.type == "cuda"
            and buffer.gpu_resident_device == _resolve_cuda_device(self.device)
            and gpu_tensors.get("returns") is not None
        )
        was_training = self.model.training
        self.model.eval()
        try:
            oracle_preds_chunks: list[Tensor] = []
            with torch.no_grad():
                if use_gpu_src:
                    assert gpu_tensors is not None
                    fs_all = gpu_tensors["full_state"]
                    hist_all = gpu_tensors["history"]
                    pm_all = gpu_tensors["partner_mode"]
                    ob_all = gpu_tensors["opponent_bucket"]
                    st_all = gpu_tensors["state_feats"]
                    ret_all = gpu_tensors["returns"]
                    assert fs_all is not None and hist_all is not None
                    assert pm_all is not None and st_all is not None
                    assert ret_all is not None

                    for start in range(0, num_steps, chunk_size):
                        end = min(start + chunk_size, num_steps)
                        with self._autocast_context():
                            v_pred = self._call_oracle_critic(
                                fs_all[start:end],
                                hist_all[start:end],
                                pm_all[start:end],
                                ob_all[start:end] if ob_all is not None else None,
                            )
                        oracle_preds_chunks.append(v_pred.float())

                    oracle_preds = torch.cat(oracle_preds_chunks, dim=0)
                    if not bool(torch.isfinite(oracle_preds).all().item()):
                        return float("nan"), float("nan"), False
                    oracle_ev = _compute_explained_variance(ret_all.float(), oracle_preds)

                    wild_indices = np.flatnonzero(buffer.partner_mode == PARTNER_MODE_WILD)
                    if wild_indices.size == 0:
                        v_pub_ev = 0.0
                    else:
                        wild_idx_t = torch.from_numpy(wild_indices).to(
                            device=self.device, dtype=torch.int64
                        )
                        v_pub_chunks: list[Tensor] = []
                        n_wild = int(wild_indices.size)
                        for start in range(0, n_wild, chunk_size):
                            idx_slice_t = wild_idx_t[start : start + chunk_size]
                            with self._autocast_context():
                                vp = self.model.forward_v_pub(
                                    st_all.index_select(0, idx_slice_t),
                                    hist_all.index_select(0, idx_slice_t),
                                )
                            v_pub_chunks.append(vp.float())
                        v_pub_preds = torch.cat(v_pub_chunks, dim=0)
                        if not bool(torch.isfinite(v_pub_preds).all().item()):
                            return oracle_ev, float("nan"), False
                        wild_returns = ret_all.index_select(0, wild_idx_t).float()
                        v_pub_ev = _compute_explained_variance(wild_returns, v_pub_preds)
                else:
                    for start in range(0, num_steps, chunk_size):
                        end = min(start + chunk_size, num_steps)
                        fs = torch.from_numpy(
                            np.ascontiguousarray(buffer.full_state[start:end])
                        ).to(device=self.device, dtype=torch.float32)
                        hist = torch.from_numpy(
                            np.ascontiguousarray(buffer.history[start:end])
                        ).to(device=self.device, dtype=torch.float32)
                        pm = torch.from_numpy(
                            np.ascontiguousarray(buffer.partner_mode[start:end])
                        ).to(device=self.device, dtype=torch.int64)
                        ob = (
                            torch.from_numpy(
                                np.ascontiguousarray(buffer.opponent_bucket[start:end])
                            ).to(device=self.device, dtype=torch.int64)
                            if buffer.opponent_bucket is not None
                            else None
                        )
                        with self._autocast_context():
                            v_pred = self._call_oracle_critic(fs, hist, pm, ob)
                        oracle_preds_chunks.append(v_pred.float().cpu())

                    oracle_preds = torch.cat(oracle_preds_chunks, dim=0)
                    returns_cpu = torch.from_numpy(
                        np.ascontiguousarray(buffer.returns)
                    ).float()
                    if not bool(torch.isfinite(oracle_preds).all().item()):
                        return float("nan"), float("nan"), False
                    oracle_ev = _compute_explained_variance(returns_cpu, oracle_preds)

                    # Evaluate V_pub strictly on wild-partner steps (partner_mode == 0).
                    wild_indices = np.flatnonzero(buffer.partner_mode == PARTNER_MODE_WILD)
                    if wild_indices.size == 0:
                        v_pub_ev = 0.0
                    else:
                        v_pub_chunks = []
                        for start in range(0, int(wild_indices.size), chunk_size):
                            idx_slice = wild_indices[start : start + chunk_size]
                            st = torch.from_numpy(
                                np.ascontiguousarray(buffer.state_feats[idx_slice])
                            ).to(device=self.device, dtype=torch.float32)
                            hist = torch.from_numpy(
                                np.ascontiguousarray(buffer.history[idx_slice])
                            ).to(device=self.device, dtype=torch.float32)
                            with self._autocast_context():
                                vp = self.model.forward_v_pub(st, hist)
                            v_pub_chunks.append(vp.float().cpu())
                        v_pub_preds = torch.cat(v_pub_chunks, dim=0)
                        if not bool(torch.isfinite(v_pub_preds).all().item()):
                            return oracle_ev, float("nan"), False
                        wild_returns = torch.from_numpy(
                            np.ascontiguousarray(buffer.returns[wild_indices])
                        ).float()
                        v_pub_ev = _compute_explained_variance(wild_returns, v_pub_preds)

            return oracle_ev, v_pub_ev, (math.isfinite(oracle_ev) and math.isfinite(v_pub_ev))
        finally:
            self.model.train(was_training)

    def _perform_rollback(
        self,
        decision: WatchdogDecision,
        *,
        fallback_to_remote: bool = True,
    ) -> dict[str, Any]:
        """Restore protected ``best_model.pt`` (if present) and scale ``actor_optimizer`` LR."""
        lr_scale = float(
            decision.metrics.get(
                "rollback_lr_factor",
                self.watchdog.config.rollback_lr_factor,
            )
        )
        if not (0.0 < lr_scale <= 1.0):
            lr_scale = float(self.watchdog.config.rollback_lr_factor)

        best_exists = (
            self.checkpoint_manager is not None
            and self.checkpoint_manager._resolve_existing_file(
                self.checkpoint_manager.BEST_FILENAME,
                fallback_to_remote=fallback_to_remote,
            )
            is not None
        )

        reentered_critic_warmup = False
        ref_model_restored = False
        if best_exists and self.checkpoint_manager is not None:
            rb_info = self.checkpoint_manager.rollback_to_best(
                self.model,
                optimizer=self.actor_optimizer,
                scheduler=self.actor_scheduler,
                lr_scale=lr_scale,
                clear_optimizer_state=True,
                strict=True,
                map_location="cpu",
                fallback_to_remote=fallback_to_remote,
            )
            # Restore sliding EMA ref_model back to the best_model epoch's EMA anchor (or fallback
            # to matching restored best_model deploy weights if no best_ref snapshot exists).
            if self.ref_model is not None and float(self.config.ref_kl_ema_tau) > 0.0:
                raw_ref = _eager_module(self.ref_model)
                try:
                    ref_dev = next(raw_ref.parameters()).device
                except StopIteration:
                    ref_dev = self.device
                if self._best_ref_model_state_dict is not None:
                    raw_ref.load_state_dict(
                        {
                            str(k): v.detach().to(device=ref_dev).clone()
                            for k, v in self._best_ref_model_state_dict.items()
                        },
                        strict=True,
                    )
                else:
                    src_sd = self._raw_model.state_dict()
                    with torch.no_grad():
                        for k, ref_t in raw_ref.state_dict().items():
                            src_t = src_sd.get(k)
                            if src_t is not None:
                                ref_t.copy_(
                                    src_t.detach().to(device=ref_t.device, dtype=ref_t.dtype)
                                )
                raw_ref.eval()
                for p in raw_ref.parameters():
                    p.requires_grad_(False)
                ref_model_restored = True
            # Clear stale Adam momentum on restored V_pub & OracleCritic weights as well.
            self.v_pub_optimizer.state.clear()
            self.critic_optimizer.state.clear()
            self._lr_scale *= lr_scale
            self._actor_base_lr = float(self.config.actor_lr) * self._lr_scale
            self.last_probe_argmax = None
            self._last_probe_step = None
            self.watchdog.last_probe_argmax = None
            self.watchdog.action_lock_streak = 0
            self.watchdog.action_spike_streak = 0

            # If best_model.pt was saved during critic warmup (or at step=0 with untrained random
            # OracleCritic), re-enter critic-only warmup so garbage critic advantages NEVER corrupt
            # the restored BC/best actor policy!
            restored_meta = rb_info.get("metadata") or {}
            restored_from_warmup = bool(restored_meta.get("in_critic_warmup", False)) or (
                int(rb_info.get("step", -1)) == 0
                and int(self.config.critic_warmup_updates) > 0
            )
            if (
                "actor_updates_since_unfreeze" in restored_meta
                and restored_meta["actor_updates_since_unfreeze"] is not None
            ):
                self.actor_updates_since_unfreeze = int(
                    restored_meta["actor_updates_since_unfreeze"]
                )
            elif restored_from_warmup:
                self.actor_updates_since_unfreeze = 0

            if restored_from_warmup and int(self.config.critic_warmup_updates) > 0:
                self.in_critic_warmup = True
                self._warmup_end_step = int(self.update_step) + int(
                    self.config.critic_warmup_updates
                )
                self._warmup_min_end_step = int(self.update_step) + int(
                    self.config.critic_warmup_min_updates
                )
                self.watchdog.config.critic_warmup_updates = max(
                    int(self.watchdog.config.critic_warmup_updates),
                    int(self._warmup_end_step),
                )
                reentered_critic_warmup = True
            elif (
                not self.in_critic_warmup
                and self.actor_scheduler is None
                and self.config.actor_lr_min is not None
                and int(self.config.actor_lr_decay_updates) > 0
            ):
                # Re-align actor optimizer LR immediately to the restored checkpoint's cosine position.
                self._apply_actor_lr_for_unfrozen_step()

            result = {
                **rb_info,
                "weights_restored": True,
                "ref_model_restored": ref_model_restored,
                "lr_scale": lr_scale,
                "new_actor_lr": self.current_actor_lr,
                "new_actor_base_lr": self._actor_base_lr,
                "reentered_critic_warmup": reentered_critic_warmup,
            }
        else:
            self.actor_optimizer.state.clear()
            new_lrs: list[float] = []
            for group in self.actor_optimizer.param_groups:
                group["lr"] = float(group["lr"]) * lr_scale
                if "initial_lr" in group and group["initial_lr"] is not None:
                    group["initial_lr"] = float(group["initial_lr"]) * lr_scale
                new_lrs.append(float(group["lr"]))
            if self.actor_scheduler is not None:
                _scale_scheduler_lrs(self.actor_scheduler, lr_scale)
            self._lr_scale *= lr_scale
            self._actor_base_lr = float(self.config.actor_lr) * self._lr_scale
            self.last_probe_argmax = None
            self._last_probe_step = None
            self.watchdog.last_probe_argmax = None
            self.watchdog.action_lock_streak = 0
            self.watchdog.action_spike_streak = 0
            result = {
                "weights_restored": False,
                "ref_model_restored": False,
                "lr_scale": lr_scale,
                "new_lrs": new_lrs,
                "new_actor_lr": self.current_actor_lr,
                "new_actor_base_lr": self._actor_base_lr,
                "reentered_critic_warmup": False,
            }

        decision.metrics["rolled_back"] = bool(result["weights_restored"])
        decision.metrics["ref_model_restored"] = bool(ref_model_restored)
        decision.metrics["lr_scaled"] = True
        decision.metrics["new_actor_lr"] = float(result["new_actor_lr"])
        decision.metrics["new_actor_base_lr"] = float(result["new_actor_base_lr"])
        decision.metrics["reentered_critic_warmup"] = bool(reentered_critic_warmup)
        if result["weights_restored"]:
            decision.metrics["restored_best_step"] = int(result["step"])
            decision.metrics["restored_best_score"] = float(result["eval_score"])
        return result

    def _abort_non_finite(
        self,
        *,
        reason: str,
        was_in_warmup: bool,
        num_steps: int,
        num_decision_steps: int,
        num_wild_steps: int,
        epochs_completed: int,
        num_minibatches: int,
        scaler_skipped: int,
        bad_loss: float = float("nan"),
        bad_grad_norm: float = float("nan"),
    ) -> UpdateResult:
        """Zero all gradients safely (ZERO weight corruption) and immediately halt via Watchdog."""
        self._zero_all_grads()
        decision = self.watchdog.check_update(
            step=self.update_step + 1,
            loss=bad_loss,
            grad_norm=bad_grad_norm,
            extra_finite_checks={reason: float("nan")},
        )
        return UpdateResult(
            policy_loss=0.0,
            critic_loss=0.0,
            v_pub_loss=0.0,
            belief_loss=0.0,
            norm_entropy=0.0,
            approx_kl=0.0,
            clip_frac=0.0,
            oracle_ev=float("nan"),
            v_pub_ev=float("nan"),
            actor_grad_norm=bad_grad_norm if not math.isfinite(bad_grad_norm) else 0.0,
            critic_grad_norm=bad_grad_norm if not math.isfinite(bad_grad_norm) else 0.0,
            in_critic_warmup=was_in_warmup,
            is_finite=False,
            action_change_rate=None,
            watchdog_decision=decision,
            update_step=self.update_step,
            epochs_completed=epochs_completed,
            num_minibatches=num_minibatches,
            num_steps=num_steps,
            num_decision_steps=num_decision_steps,
            num_wild_steps=num_wild_steps,
            actor_lr=self.current_actor_lr,
            v_pub_lr=self.current_v_pub_lr,
            critic_lr=self.current_critic_lr,
            scaler_skipped_minibatches=scaler_skipped,
            exited_critic_warmup=False,
            non_finite_reason=reason,
        )

    # -- Core PPO Update ----------------------------------------------------

    def update(
        self,
        buffer: CSRRolloutBuffer,
        *,
        bootstrap_values: Mapping[tuple[int, int], float] | None = None,
        probe_batch: CSRMinibatch | Mapping[str, Any] | None = None,
        recompute_gae: bool = False,
    ) -> UpdateResult:
        """Run one multi-epoch CSR variable-length PPO update on ``buffer``.

        Automatically finalizes ``buffer`` and computes per-seat GAE (default
        ``gamma=1.0, gae_lambda=0.95``) if GAE has not yet been computed or if
        ``bootstrap_values`` / ``recompute_gae=True`` is supplied.
        """
        if len(buffer) == 0:
            raise ValueError("Cannot run PPO update on an empty CSRRolloutBuffer")

        if not buffer.is_finalized:
            buffer.finalize()

        need_gae = (
            recompute_gae
            or bootstrap_values is not None
            or buffer.returns is None
            or buffer.advantages is None
            or not getattr(buffer, "_gae_computed", False)
        )
        if need_gae:
            buffer.compute_per_seat_gae(
                gamma=float(self.config.gamma),
                gae_lambda=float(self.config.gae_lambda),
                normalize_adv=bool(self.config.normalize_advantages),
                bootstrap_values=bootstrap_values,
                adv_eps=float(self.config.adv_eps),
                normalize_by_regime=bool(self.config.normalize_adv_by_regime),
                min_regime_bucket_size=int(self.config.min_regime_bucket_size),
            )

        assert buffer.decision_mask is not None
        assert buffer.partner_mode is not None
        total_buf_steps = len(buffer)
        total_buf_decisions = int(buffer.decision_mask.sum())
        total_buf_wild = int((buffer.partner_mode == PARTNER_MODE_WILD).sum())
        was_in_warmup = self.in_critic_warmup

        # Layer 1 Non-Finite Guard: verify entire rollout buffer BEFORE any optimizer step!
        bad_buf_field = _check_buffer_finite(buffer)
        if bad_buf_field is not None:
            return self._abort_non_finite(
                reason=bad_buf_field,
                was_in_warmup=was_in_warmup,
                num_steps=total_buf_steps,
                num_decision_steps=total_buf_decisions,
                num_wild_steps=total_buf_wild,
                epochs_completed=0,
                num_minibatches=0,
                scaler_skipped=0,
            )

        # Layer 1 Discrete Index Validation ONCE on CPU (zero CUDA sync; protects OracleCritic
        # embeddings when oracle_debug_checks=False!).
        _validate_buffer_discrete_indices(
            buffer,
            num_partner_modes=int(self._raw_model.config.num_partner_modes),
            num_opponent_buckets=int(self._raw_model.config.num_opponent_buckets),
        )

        # TRUE out-of-sample pre-update OracleCritic Explained Variance (BEFORE any gradient step!).
        assert buffer.returns is not None
        assert buffer.old_value is not None
        returns_pre_cpu = torch.from_numpy(np.ascontiguousarray(buffer.returns)).float()
        old_value_pre_cpu = torch.from_numpy(np.ascontiguousarray(buffer.old_value)).float()
        oracle_ev_pre = _compute_explained_variance(returns_pre_cpu, old_value_pre_cpu)
        mc_returns_cpu = torch.from_numpy(
            _reconstruct_per_seat_mc_returns(buffer, gamma=float(self.config.gamma))
        ).float()
        oracle_ev_pre_mc = _compute_explained_variance(mc_returns_cpu, old_value_pre_cpu)

        # Configure Actor LR ramp BEFORE unfrozen epochs (critic warmup keeps actor completely frozen).
        if not was_in_warmup:
            self._apply_actor_lr_for_unfrozen_step()

        used_actor_lr = self.current_actor_lr
        used_v_pub_lr = self.current_v_pub_lr
        used_critic_lr = self.current_critic_lr
        used_ref_kl_coef = 0.0 if was_in_warmup else self.current_ref_kl_coef
        logit_l2_coef = float(self.config.logit_l2_coef)
        rollout_temp = float(self.config.rollout_temperature)
        ref_kl_fwd_weight = float(self.config.ref_kl_fwd_weight)

        self.model.train()
        if self.ref_model is not None and self.ref_model.training:
            self.ref_model.eval()

        # Optional GPU-resident upload ONCE per update (falls back cleanly to CPU streaming
        # on CPU or when free CUDA VRAM < gpu_resident_min_free_gb).
        was_already_resident = (
            buffer.is_gpu_resident
            and buffer.gpu_resident_device is not None
            and self.device.type == "cuda"
            and buffer.gpu_resident_device == _resolve_cuda_device(self.device)
        )
        use_gpu_resident = False
        uploaded_gpu_resident = False
        if self.device.type == "cuda" and torch.cuda.is_available():
            if self.config.gpu_resident_buffer is False:
                use_gpu_resident = False
            elif was_already_resident:
                use_gpu_resident = True
            elif self.config.gpu_resident_buffer is True:
                use_gpu_resident = buffer.to_gpu_resident(
                    self.device,
                    min_free_gb=float(self.config.gpu_resident_min_free_gb),
                    force=True,
                )
                uploaded_gpu_resident = use_gpu_resident
            else:
                use_gpu_resident = buffer.to_gpu_resident(
                    self.device,
                    min_free_gb=float(self.config.gpu_resident_min_free_gb),
                    force=False,
                )
                uploaded_gpu_resident = use_gpu_resident
        self.last_update_used_gpu_resident = bool(use_gpu_resident)
        self.last_update_cached_ref_log_probs = False

        try:
            # Precompute strict float32 ref_log_probs ONCE per update (reused across all epochs).
            cached_ref_log_probs: Tensor | None = None
            if (
                self.ref_model is not None
                and used_ref_kl_coef > 0.0
                and not was_in_warmup
                and total_buf_decisions > 0
                and bool(self.config.cache_ref_log_probs)
            ):
                cached_ref_log_probs, ref_nf_reason = self._precompute_ref_log_probs(
                    buffer
                )
                if ref_nf_reason is not None:
                    return self._abort_non_finite(
                        reason=ref_nf_reason,
                        was_in_warmup=was_in_warmup,
                        num_steps=total_buf_steps,
                        num_decision_steps=total_buf_decisions,
                        num_wild_steps=total_buf_wild,
                        epochs_completed=0,
                        num_minibatches=0,
                        scaler_skipped=0,
                    )
                self.last_update_cached_ref_log_probs = True

            # Running weighted GPU float64 accumulators (transferred ONCE at end of update).
            zero_f64 = torch.zeros((), dtype=torch.float64, device=self.device)
            true_t = torch.tensor(True, dtype=torch.bool, device=self.device)
            false_t = torch.tensor(False, dtype=torch.bool, device=self.device)

            policy_loss_sum_t = zero_f64.clone()
            norm_ent_sum_t = zero_f64.clone()
            raw_ent_sum_t = zero_f64.clone()
            approx_kl_sum_t = zero_f64.clone()
            clip_frac_sum_t = zero_f64.clone()
            ref_kl_sum_t = zero_f64.clone()
            ref_kl_rev_sum_t = zero_f64.clone()
            ref_kl_fwd_sum_t = zero_f64.clone()
            logit_l2_sum_t = zero_f64.clone()
            decision_weight_sum = 0

            critic_loss_sum_t = zero_f64.clone()
            belief_loss_sum_t = zero_f64.clone()
            belief_kl_sum_t = zero_f64.clone()
            belief_bce_sum_t = zero_f64.clone()
            belief_weight_sum = 0
            step_weight_sum = 0

            v_pub_loss_sum_t = zero_f64.clone()
            wild_weight_sum = 0

            actor_grad_norm_sum_t = zero_f64.clone()
            actor_step_count = 0
            v_pub_grad_norm_sum_t = zero_f64.clone()
            v_pub_step_count = 0
            critic_grad_norm_sum_t = zero_f64.clone()
            critic_step_count = 0

            max_abs_logit_t = zero_f64.clone()
            has_logit_obs = False

            epochs_completed = 0
            actor_epochs_completed = 0
            actor_minibatches_applied = 0
            critic_minibatches_applied = 0
            actor_early_stopped_kl = False
            early_stopped_kl = False
            num_minibatches = 0
            scaler_skipped = 0
            consecutive_scaler_skips = 0
            applied_minibatches = 0

            clip_eps = float(self.config.clip_eps)
            use_value_clip = (
                self.config.value_clip_eps is not None
                and float(self.config.value_clip_eps) > 0.0
                and (not was_in_warmup or bool(self.config.clip_value_during_warmup))
            )
            v_clip_eps = float(self.config.value_clip_eps) if use_value_clip else 0.0
            max_scaler_skips = int(self.config.max_consecutive_scaler_skips)

            for _epoch in range(int(self.config.ppo_epochs)):
                mb_seed: int | None = None
                if self.config.minibatch_seed is not None:
                    mb_seed = int(self.config.minibatch_seed) + self._minibatch_epoch_counter
                self._minibatch_epoch_counter += 1

                epoch_kl_sum_t = zero_f64.clone()
                epoch_dec_count = 0
                epoch_actor_ran = False

                for mb in buffer.iter_action_budget_minibatches(
                    max_action_tokens=int(self.config.max_action_tokens),
                    max_steps=int(self.config.max_steps_per_minibatch),
                    shuffle=bool(self.config.shuffle_minibatches),
                    seed=mb_seed,
                    device=self.device,
                    min_tail_steps=int(self.config.min_tail_steps),
                    gpu_resident=use_gpu_resident,
                    gpu_resident_min_free_gb=float(self.config.gpu_resident_min_free_gb),
                    ref_log_probs=cached_ref_log_probs,
                ):
                    assert mb.returns is not None
                    assert mb.advantages is not None

                    num_minibatches += 1
                    self._zero_all_grads()

                    b_steps = mb.num_steps
                    returns_f = mb.returns.float()
                    old_val_f = mb.old_value.float()
                    wild_mask = (mb.partner_mode == PARTNER_MODE_WILD).float()
                    wild_count = mb.num_wild_steps
                    skip_actor = was_in_warmup or actor_early_stopped_kl

                    active_losses: list[Tensor] = []
                    actor_active = False
                    v_pub_active = False
                    critic_active = False

                    layer2_finite = true_t
                    layer2_checks: list[tuple[str, Tensor]] = []

                    policy_loss_t: Tensor | None = None
                    mean_norm_ent_t: Tensor | None = None
                    mean_raw_ent_t: Tensor | None = None
                    approx_kl_t: Tensor | None = None
                    clip_t: Tensor | None = None
                    ref_kl_t: Tensor | None = None
                    rev_kl_t: Tensor | None = None
                    fwd_kl_t: Tensor | None = None
                    logit_l2_t: Tensor | None = None
                    belief_loss_t: Tensor | None = None
                    belief_kl_t: Tensor | None = None
                    belief_bce_t: Tensor | None = None
                    v_pub_loss_t: Tensor | None = None
                    mb_max_logit_t: Tensor | None = None
                    dec_count = 0

                    with self._autocast_context():
                        # 1. Disjoint PrivilegedOracleCritic forward (active across ALL epochs even if Actor KL stops).
                        oracle_val = self._call_oracle_critic(
                            mb.full_state,
                            mb.history,
                            mb.partner_mode,
                            getattr(mb, "opponent_bucket", None),
                        )

                        if skip_actor:
                            # Warmup or Actor KL early stop: ZERO backward through actor_backbone or belief_head!
                            # V_pub continues updating on wild-partner steps using detached no-grad state_emb.
                            v_pub_pred: Tensor | None = None
                            if wild_count > 0 and self.config.v_pub_coef > 0.0:
                                with torch.no_grad():
                                    h_s_detached = self.model.encode_public_state(
                                        mb.state_feats, mb.history
                                    ).detach()
                                v_pub_pred = self.model.v_pub_head(h_s_detached)
                            pub_out = None
                        else:
                            # Full public forward pass (Actor + isolated V_pub + BeliefHead).
                            pub_out = self.model.forward_public(
                                mb.state_feats,
                                mb.history,
                                mb.flat_actions,
                                mb.offsets,
                                return_belief=(self.config.belief_coef > 0.0),
                                detach_v_pub=bool(self.config.detach_v_pub),
                            )
                            v_pub_pred = pub_out.v_pub

                    # -- All loss computations strictly in float32 ----------------

                    # Layer 2 Non-Finite Guard (accumulated on GPU; ZERO scattered .item() syncs!)
                    oracle_val_f = oracle_val.float()
                    layer2_finite = layer2_finite & torch.isfinite(oracle_val_f).all()
                    layer2_checks.append(("oracle_value", oracle_val_f))

                    # OracleCritic loss
                    unclipped_sq = (oracle_val_f - returns_f).pow(2)
                    if use_value_clip:
                        v_clipped = old_val_f + torch.clamp(
                            oracle_val_f - old_val_f, -v_clip_eps, v_clip_eps
                        )
                        clipped_sq = (v_clipped - returns_f).pow(2)
                        critic_loss_t = 0.5 * torch.maximum(unclipped_sq, clipped_sq).mean()
                    else:
                        critic_loss_t = 0.5 * unclipped_sq.mean()

                    layer2_finite = layer2_finite & torch.isfinite(critic_loss_t)
                    layer2_checks.append(("critic_loss", critic_loss_t))
                    if self.config.critic_coef > 0.0:
                        active_losses.append(float(self.config.critic_coef) * critic_loss_t)
                        critic_active = True

                    # Isolated PublicValueHead (V_pub) loss strictly on partner_mode == 0
                    if wild_count > 0 and self.config.v_pub_coef > 0.0:
                        assert v_pub_pred is not None
                        v_pub_f = v_pub_pred.float()
                        layer2_finite = layer2_finite & torch.isfinite(v_pub_f).all()
                        layer2_checks.append(("v_pub_value", v_pub_f))
                        v_pub_loss_t = (
                            ((v_pub_f - returns_f).pow(2) * wild_mask).sum()
                            / float(wild_count)
                        )
                        layer2_finite = layer2_finite & torch.isfinite(v_pub_loss_t)
                        layer2_checks.append(("v_pub_loss", v_pub_loss_t))
                        active_losses.append(float(self.config.v_pub_coef) * v_pub_loss_t)
                        v_pub_active = True
                        # If detach_v_pub=False and actor active, V_pub gradients also flow into state_encoder.
                        if not skip_actor and not self.config.detach_v_pub:
                            actor_active = True

                    # Actor PPO policy + normalized entropy + conserved BeliefHead losses (when actor active)
                    if not skip_actor:
                        assert pub_out is not None
                        flat_logits_f = pub_out.flat_logits.float()
                        layer2_finite = layer2_finite & torch.isfinite(flat_logits_f).all()
                        layer2_checks.append(("policy_logits", flat_logits_f))
                        if flat_logits_f.numel() > 0:
                            mb_max_logit_t = (
                                flat_logits_f.detach().abs().amax().to(torch.float64)
                            )

                        decision_bool = mb.lengths > 1
                        dec_count = mb.num_decision_steps

                        actor_terms: list[Tensor] = []
                        if dec_count > 0:
                            # Temperature-aligned policy logits strictly for PPO sampling quantities
                            # (guarantees new_logp == old_logp & approx_kl == 0 when rollout uses T == rollout_temperature).
                            policy_logits_f = (
                                flat_logits_f
                                if rollout_temp == 1.0
                                else (flat_logits_f / rollout_temp)
                            )
                            log_probs = segment_log_softmax(policy_logits_f, mb.offsets)
                            new_logp = segment_gather_chosen(
                                log_probs,
                                mb.offsets,
                                mb.chosen_local_idx,
                                check_bounds=False,
                            )
                            raw_ent, norm_ent, decision_mask_f = (
                                segment_entropy_and_norm_entropy(
                                    policy_logits_f, mb.offsets
                                )
                            )

                            old_logp_f = mb.old_logp.float()
                            adv_f = mb.advantages.float()
                            zeros_b = torch.zeros_like(new_logp)

                            raw_log_ratio = torch.where(
                                decision_bool, new_logp - old_logp_f, zeros_b
                            )
                            log_ratio = torch.clamp(raw_log_ratio, -20.0, 20.0)
                            ratio = torch.exp(log_ratio)
                            masked_adv = torch.where(decision_bool, adv_f, zeros_b)

                            surr1 = ratio * masked_adv
                            surr2 = (
                                torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                                * masked_adv
                            )
                            policy_per_step = -torch.minimum(surr1, surr2)

                            denom = float(dec_count)
                            policy_loss_t = (policy_per_step * decision_mask_f).sum() / denom
                            mean_norm_ent_t = (norm_ent * decision_mask_f).sum() / denom
                            mean_raw_ent_t = (raw_ent * decision_mask_f).sum() / denom

                            with torch.no_grad():
                                # Schulman k3 unbiased non-negative KL estimator on decision steps.
                                kl_per_step = (ratio - 1.0) - log_ratio
                                approx_kl_t = (kl_per_step * decision_mask_f).sum() / denom
                                clip_t = (
                                    ((ratio - 1.0).abs() > clip_eps).float()
                                    * decision_mask_f
                                ).sum() / denom

                            layer2_finite = (
                                layer2_finite
                                & torch.isfinite(policy_loss_t)
                                & torch.isfinite(mean_norm_ent_t)
                                & torch.isfinite(approx_kl_t)
                            )
                            layer2_checks.append(("policy_or_entropy_loss", policy_loss_t))
                            layer2_checks.append(("policy_or_entropy_loss", mean_norm_ent_t))
                            layer2_checks.append(("policy_or_entropy_loss", approx_kl_t))

                            actor_terms.append(policy_loss_t)
                            if self.config.ent_coef > 0.0:
                                actor_terms.append(
                                    -float(self.config.ent_coef) * mean_norm_ent_t
                                )

                            need_ref_kl = (
                                self.ref_model is not None and used_ref_kl_coef > 0.0
                            )
                            need_logit_l2 = logit_l2_coef > 0.0
                            if need_ref_kl or need_logit_l2:
                                seg_ids, seg_lengths = offsets_to_seg_ids(
                                    mb.offsets, total_n=int(flat_logits_f.shape[0])
                                )
                                dec_tok_mask = decision_bool[seg_ids]

                                if need_ref_kl:
                                    if mb.ref_log_probs is not None:
                                        ref_log_probs = mb.ref_log_probs
                                    else:
                                        assert self.ref_model is not None
                                        with torch.no_grad():
                                            with self._autocast_context():
                                                ref_out = self.ref_model.forward_public(
                                                    mb.state_feats,
                                                    mb.history,
                                                    mb.flat_actions,
                                                    mb.offsets,
                                                    return_belief=False,
                                                    detach_v_pub=True,
                                                )
                                            ref_logits_f = ref_out.flat_logits.float()
                                            layer2_finite = (
                                                layer2_finite
                                                & torch.isfinite(ref_logits_f).all()
                                            )
                                            layer2_checks.append(
                                                ("ref_policy_logits", ref_logits_f)
                                            )
                                            ref_log_probs = segment_log_softmax(
                                                ref_logits_f, mb.offsets
                                            )
                                            layer2_finite = (
                                                layer2_finite
                                                & torch.isfinite(ref_log_probs).all()
                                            )
                                            layer2_checks.append(
                                                ("ref_log_probs", ref_log_probs)
                                            )

                                    # Strictly unscaled T=1.0 logits for ref_kl (both reverse and forward).
                                    unscaled_logp = (
                                        log_probs
                                        if rollout_temp == 1.0
                                        else segment_log_softmax(flat_logits_f, mb.offsets)
                                    )
                                    unscaled_probs = torch.exp(unscaled_logp)
                                    safe_diff_rev = (
                                        unscaled_logp - ref_log_probs
                                    ).masked_fill(unscaled_probs == 0.0, 0.0)
                                    rev_kl_tok = unscaled_probs * safe_diff_rev
                                    rev_kl_raw = (
                                        torch.where(
                                            dec_tok_mask,
                                            rev_kl_tok,
                                            torch.zeros_like(rev_kl_tok),
                                        ).sum()
                                        / denom
                                    )
                                    rev_kl_t = (
                                        rev_kl_raw
                                        + (rev_kl_raw.clamp(min=0.0) - rev_kl_raw).detach()
                                    )

                                    if ref_kl_fwd_weight > 0.0:
                                        ref_probs = torch.exp(ref_log_probs)
                                        safe_diff_fwd = (
                                            ref_log_probs - unscaled_logp
                                        ).masked_fill(ref_probs == 0.0, 0.0)
                                        fwd_kl_tok = ref_probs * safe_diff_fwd
                                        fwd_kl_raw = (
                                            torch.where(
                                                dec_tok_mask,
                                                fwd_kl_tok,
                                                torch.zeros_like(fwd_kl_tok),
                                            ).sum()
                                            / denom
                                        )
                                        fwd_kl_t = (
                                            fwd_kl_raw
                                            + (
                                                fwd_kl_raw.clamp(min=0.0) - fwd_kl_raw
                                            ).detach()
                                        )
                                        ref_kl_raw = (
                                            (1.0 - ref_kl_fwd_weight) * rev_kl_raw
                                            + ref_kl_fwd_weight * fwd_kl_raw
                                        )
                                        # Straight-through non-negativity: forward >= 0.0 (exact 0.0 when pi == pi_ref),
                                        # backward uses exact unclamped hybrid gradient.
                                        ref_kl_t = (
                                            ref_kl_raw
                                            + (
                                                ref_kl_raw.clamp(min=0.0) - ref_kl_raw
                                            ).detach()
                                        )
                                    else:
                                        fwd_kl_t = None
                                        ref_kl_t = rev_kl_t

                                    layer2_finite = (
                                        layer2_finite
                                        & torch.isfinite(ref_kl_t)
                                        & torch.isfinite(rev_kl_t)
                                    )
                                    layer2_checks.append(("ref_kl_loss", ref_kl_t))
                                    layer2_checks.append(("ref_kl_loss", rev_kl_t))
                                    if fwd_kl_t is not None:
                                        layer2_finite = layer2_finite & torch.isfinite(
                                            fwd_kl_t
                                        )
                                        layer2_checks.append(("ref_kl_loss", fwd_kl_t))
                                    actor_terms.append(used_ref_kl_coef * ref_kl_t)

                                if need_logit_l2:
                                    # Shift-invariant per-step mean-centered L2 on unscaled flat_logits_f:
                                    # equal 1x weight per decision step regardless of legal action count N_t.
                                    mean_z = segment_mean(
                                        flat_logits_f, seg_ids, seg_lengths
                                    )
                                    centered_z = flat_logits_f - mean_z[seg_ids]
                                    step_l2 = segment_mean(
                                        centered_z.pow(2), seg_ids, seg_lengths
                                    )
                                    logit_l2_t = (
                                        0.5 * (step_l2 * decision_mask_f).sum() / denom
                                    )
                                    layer2_finite = layer2_finite & torch.isfinite(
                                        logit_l2_t
                                    )
                                    layer2_checks.append(("logit_l2_loss", logit_l2_t))
                                    actor_terms.append(logit_l2_coef * logit_l2_t)

                        # Conserved 3x16+6 BeliefHead loss (active even on all-singleton minibatches!)
                        if self.config.belief_coef > 0.0:
                            assert pub_out.belief_dist_logits is not None
                            assert pub_out.belief_bomb_logits is not None
                            layer2_finite = (
                                layer2_finite
                                & torch.isfinite(pub_out.belief_dist_logits).all()
                                & torch.isfinite(pub_out.belief_bomb_logits).all()
                            )
                            layer2_checks.append(
                                ("belief_logits", pub_out.belief_dist_logits)
                            )
                            layer2_checks.append(
                                ("belief_logits", pub_out.belief_bomb_logits)
                            )
                            belief_loss_t, belief_m = compute_belief_loss(
                                pub_out.belief_dist_logits,
                                pub_out.belief_bomb_logits,
                                mb.belief_dist,
                                mb.belief_mask,
                                mb.belief_bombs,
                                dist_weight=float(self.config.belief_dist_weight),
                                bomb_weight=float(self.config.belief_bomb_weight),
                            )
                            layer2_finite = layer2_finite & torch.isfinite(belief_loss_t)
                            layer2_checks.append(("belief_loss", belief_loss_t))
                            belief_kl_t = belief_m["kl_loss"]
                            belief_bce_t = belief_m["bce_loss"]
                            actor_terms.append(
                                float(self.config.belief_coef) * belief_loss_t
                            )

                        if actor_terms:
                            actor_total_loss = actor_terms[0]
                            for term in actor_terms[1:]:
                                actor_total_loss = actor_total_loss + term
                            active_losses.append(actor_total_loss)
                            actor_active = True

                    if not active_losses:
                        if not bool(layer2_finite.item()):
                            nf_reason, bad_l, bad_gn = self._diagnose_non_finite_reason(
                                layer2_checks, [], zero_f64
                            )
                            return self._abort_non_finite(
                                reason=nf_reason,
                                was_in_warmup=was_in_warmup,
                                num_steps=total_buf_steps,
                                num_decision_steps=total_buf_decisions,
                                num_wild_steps=total_buf_wild,
                                epochs_completed=epochs_completed,
                                num_minibatches=num_minibatches,
                                scaler_skipped=scaler_skipped,
                                bad_loss=bad_l,
                                bad_grad_norm=bad_gn,
                            )
                        continue

                    total_loss = active_losses[0]
                    for loss_term in active_losses[1:]:
                        total_loss = total_loss + loss_term

                    layer2_finite = layer2_finite & torch.isfinite(total_loss)
                    layer2_checks.append(("total_loss", total_loss))

                    # Precompute minibatch KL early-stop condition on GPU (zero extra sync!).
                    kl_stop_t = false_t
                    if (
                        not skip_actor
                        and dec_count > 0
                        and approx_kl_t is not None
                        and self.config.target_kl is not None
                        and float(self.config.target_kl) > 0.0
                    ):
                        kl_limit = float(self.config.early_stop_kl_multiplier) * float(
                            self.config.target_kl
                        )
                        min_running_dec = max(1, total_buf_decisions // 4)
                        next_epoch_dec = epoch_dec_count + dec_count
                        next_epoch_kl_sum_t = epoch_kl_sum_t + (
                            approx_kl_t.detach().to(torch.float64) * float(dec_count)
                        )
                        if next_epoch_dec >= min_running_dec:
                            kl_stop_t = kl_stop_t | (
                                (next_epoch_kl_sum_t / float(next_epoch_dec)) > kl_limit
                            )
                        if dec_count >= 32:
                            kl_stop_t = kl_stop_t | (
                                approx_kl_t.detach() > (2.5 * kl_limit)
                            )

                    # Collect active (label, optimizer, params) tuples in deterministic order.
                    active_opts: list[
                        tuple[str, torch.optim.Optimizer, list[nn.Parameter]]
                    ] = []
                    if actor_active:
                        active_opts.append(
                            ("actor", self.actor_optimizer, self._actor_params)
                        )
                    if v_pub_active:
                        active_opts.append(
                            ("v_pub", self.v_pub_optimizer, self._v_pub_params)
                        )
                    if critic_active:
                        active_opts.append(
                            ("critic", self.critic_optimizer, self._critic_params)
                        )

                    max_gn = float(self.config.max_grad_norm)
                    mb_grad_norm_t: dict[str, Tensor] = {}
                    grad_norm_tensors: list[tuple[str, Tensor]] = []
                    kl_stop = False

                    if self._scaler_enabled:
                        # T4 FP16 + GradScaler: STRICTLY separate Layer 2 (pre-backward
                        # output/loss check -> immediate Watchdog halt) from Layer 3
                        # (GradScaler unscaled grad overflow -> normal skip & scale backoff).
                        if not bool(layer2_finite.item()):
                            nf_reason, bad_l, bad_gn = self._diagnose_non_finite_reason(
                                layer2_checks, [], total_loss
                            )
                            return self._abort_non_finite(
                                reason=nf_reason,
                                was_in_warmup=was_in_warmup,
                                num_steps=total_buf_steps,
                                num_decision_steps=total_buf_decisions,
                                num_wild_steps=total_buf_wild,
                                epochs_completed=epochs_completed,
                                num_minibatches=num_minibatches,
                                scaler_skipped=scaler_skipped,
                                bad_loss=bad_l,
                                bad_grad_norm=bad_gn,
                            )

                        if total_loss.requires_grad:
                            self.scaler.scale(total_loss).backward()

                        for _, opt, _ in active_opts:
                            self.scaler.unscale_(opt)

                        layer3_finite = true_t
                        for label, _, params in active_opts:
                            params_with_grad = [p for p in params if p.grad is not None]
                            if not params_with_grad:
                                mb_grad_norm_t[label] = zero_f64
                                continue
                            gn_t = torch.nn.utils.clip_grad_norm_(
                                params_with_grad, max_gn
                            )
                            mb_grad_norm_t[label] = gn_t.detach().to(torch.float64)
                            grad_norm_tensors.append((label, gn_t))
                            layer3_finite = layer3_finite & torch.isfinite(gn_t)

                        layer3_ok, kl_stop = torch.stack(
                            [layer3_finite, kl_stop_t]
                        ).tolist()
                        if not layer3_ok:
                            non_finite_grad_label = "grad_norm"
                            has_nan_grad_before_clip = False
                            for label, gn_t in grad_norm_tensors:
                                gn_val = float(gn_t.item())
                                if not math.isfinite(gn_val):
                                    has_nan_grad_before_clip = math.isnan(gn_val)
                                    non_finite_grad_label = f"{label}_grad_norm"
                                    break
                            prev_scale = float(self.scaler.get_scale())
                            self._zero_all_grads()
                            self.scaler.update()
                            new_scale = float(self.scaler.get_scale())
                            if has_nan_grad_before_clip and new_scale >= prev_scale:
                                self.scaler.update(max(1.0, prev_scale * 0.5))
                                new_scale = float(self.scaler.get_scale())
                            scaler_skipped += 1
                            consecutive_scaler_skips += 1
                            if (
                                (not has_nan_grad_before_clip and new_scale >= prev_scale)
                                or new_scale <= 1.0
                                or consecutive_scaler_skips >= max_scaler_skips
                            ):
                                return self._abort_non_finite(
                                    reason=non_finite_grad_label,
                                    was_in_warmup=was_in_warmup,
                                    num_steps=total_buf_steps,
                                    num_decision_steps=total_buf_decisions,
                                    num_wild_steps=total_buf_wild,
                                    epochs_completed=epochs_completed,
                                    num_minibatches=num_minibatches,
                                    scaler_skipped=scaler_skipped,
                                    bad_loss=float(total_loss.detach().item()),
                                    bad_grad_norm=float("nan"),
                                )
                            continue

                        # Atomic optimizer steps (ALL active optimizers verified finite!).
                        for _, opt, _ in active_opts:
                            self.scaler.step(opt)
                        self.scaler.update()
                    else:
                        # BF16 / FP32: combine Layer 2 + Layer 3 into ONE GPU bool `all_finite`
                        # and perform ONE pre-step sync before ANY optimizer.step().
                        if total_loss.requires_grad:
                            total_loss.backward()

                        layer3_finite = true_t
                        for label, _, params in active_opts:
                            params_with_grad = [p for p in params if p.grad is not None]
                            if not params_with_grad:
                                mb_grad_norm_t[label] = zero_f64
                                continue
                            gn_t = torch.nn.utils.clip_grad_norm_(
                                params_with_grad, max_gn
                            )
                            mb_grad_norm_t[label] = gn_t.detach().to(torch.float64)
                            grad_norm_tensors.append((label, gn_t))
                            layer3_finite = layer3_finite & torch.isfinite(gn_t)

                        all_finite = layer2_finite & layer3_finite
                        all_ok, kl_stop = torch.stack(
                            [all_finite, kl_stop_t]
                        ).tolist()
                        if not all_ok:
                            nf_reason, bad_l, bad_gn = self._diagnose_non_finite_reason(
                                layer2_checks, grad_norm_tensors, total_loss
                            )
                            return self._abort_non_finite(
                                reason=nf_reason,
                                was_in_warmup=was_in_warmup,
                                num_steps=total_buf_steps,
                                num_decision_steps=total_buf_decisions,
                                num_wild_steps=total_buf_wild,
                                epochs_completed=epochs_completed,
                                num_minibatches=num_minibatches,
                                scaler_skipped=scaler_skipped,
                                bad_loss=bad_l,
                                bad_grad_norm=bad_gn,
                            )

                        # Atomic optimizer steps (ALL active optimizers verified finite!).
                        for _, opt, _ in active_opts:
                            opt.step()

                    applied_minibatches += 1
                    consecutive_scaler_skips = 0
                    if actor_active:
                        actor_minibatches_applied += 1
                        epoch_actor_ran = True
                    if critic_active:
                        critic_minibatches_applied += 1

                    # Accumulate weighted metrics strictly on GPU tensors (zero per-MB syncs!).
                    if mb_max_logit_t is not None:
                        max_abs_logit_t = torch.maximum(max_abs_logit_t, mb_max_logit_t)
                        has_logit_obs = True

                    step_weight_sum += b_steps
                    critic_loss_sum_t = (
                        critic_loss_sum_t
                        + critic_loss_t.detach().to(torch.float64) * float(b_steps)
                    )
                    if not skip_actor:
                        belief_weight_sum += b_steps
                        if belief_loss_t is not None:
                            belief_loss_sum_t = (
                                belief_loss_sum_t
                                + belief_loss_t.detach().to(torch.float64) * float(b_steps)
                            )
                        if belief_kl_t is not None:
                            belief_kl_sum_t = (
                                belief_kl_sum_t
                                + belief_kl_t.detach().to(torch.float64) * float(b_steps)
                            )
                        if belief_bce_t is not None:
                            belief_bce_sum_t = (
                                belief_bce_sum_t
                                + belief_bce_t.detach().to(torch.float64) * float(b_steps)
                            )

                    if not skip_actor and dec_count > 0:
                        dec_w = float(dec_count)
                        decision_weight_sum += dec_count
                        if policy_loss_t is not None:
                            policy_loss_sum_t = (
                                policy_loss_sum_t
                                + policy_loss_t.detach().to(torch.float64) * dec_w
                            )
                        if mean_norm_ent_t is not None:
                            norm_ent_sum_t = (
                                norm_ent_sum_t
                                + mean_norm_ent_t.detach().to(torch.float64) * dec_w
                            )
                        if mean_raw_ent_t is not None:
                            raw_ent_sum_t = (
                                raw_ent_sum_t
                                + mean_raw_ent_t.detach().to(torch.float64) * dec_w
                            )
                        if approx_kl_t is not None:
                            kl_w = approx_kl_t.detach().to(torch.float64) * dec_w
                            approx_kl_sum_t = approx_kl_sum_t + kl_w
                            epoch_kl_sum_t = epoch_kl_sum_t + kl_w
                        if clip_t is not None:
                            clip_frac_sum_t = (
                                clip_frac_sum_t
                                + clip_t.detach().to(torch.float64) * dec_w
                            )
                        if ref_kl_t is not None:
                            ref_kl_sum_t = (
                                ref_kl_sum_t
                                + ref_kl_t.detach().to(torch.float64) * dec_w
                            )
                        if rev_kl_t is not None:
                            ref_kl_rev_sum_t = (
                                ref_kl_rev_sum_t
                                + rev_kl_t.detach().to(torch.float64) * dec_w
                            )
                        if fwd_kl_t is not None:
                            ref_kl_fwd_sum_t = (
                                ref_kl_fwd_sum_t
                                + fwd_kl_t.detach().to(torch.float64) * dec_w
                            )
                        if logit_l2_t is not None:
                            logit_l2_sum_t = (
                                logit_l2_sum_t
                                + logit_l2_t.detach().to(torch.float64) * dec_w
                            )
                        epoch_dec_count += dec_count

                        if kl_stop:
                            actor_early_stopped_kl = True
                            early_stopped_kl = True

                    if wild_count > 0 and v_pub_active and v_pub_loss_t is not None:
                        wild_weight_sum += wild_count
                        v_pub_loss_sum_t = (
                            v_pub_loss_sum_t
                            + v_pub_loss_t.detach().to(torch.float64) * float(wild_count)
                        )

                    if "actor" in mb_grad_norm_t:
                        actor_grad_norm_sum_t = (
                            actor_grad_norm_sum_t + mb_grad_norm_t["actor"]
                        )
                        actor_step_count += 1
                    if "v_pub" in mb_grad_norm_t:
                        v_pub_grad_norm_sum_t = (
                            v_pub_grad_norm_sum_t + mb_grad_norm_t["v_pub"]
                        )
                        v_pub_step_count += 1
                    if "critic" in mb_grad_norm_t:
                        critic_grad_norm_sum_t = (
                            critic_grad_norm_sum_t + mb_grad_norm_t["critic"]
                        )
                        critic_step_count += 1

                epochs_completed += 1
                if epoch_actor_ran:
                    actor_epochs_completed += 1

                # Optional epoch-end decoupled Actor KL early stop (Critic & V_pub continue all epochs!).
                if (
                    not was_in_warmup
                    and not actor_early_stopped_kl
                    and self.config.target_kl is not None
                    and float(self.config.target_kl) > 0.0
                    and epoch_dec_count > 0
                ):
                    epoch_mean_kl = float(epoch_kl_sum_t.item()) / float(epoch_dec_count)
                    kl_limit = float(self.config.early_stop_kl_multiplier) * float(
                        self.config.target_kl
                    )
                    if epoch_mean_kl > kl_limit:
                        actor_early_stopped_kl = True
                        early_stopped_kl = True

            # If fp16 GradScaler skipped EVERY minibatch (e.g., persistent NaN gradient hook), halt cleanly!
            if applied_minibatches == 0 and scaler_skipped > 0:
                return self._abort_non_finite(
                    reason="all_minibatches_non_finite_grad",
                    was_in_warmup=was_in_warmup,
                    num_steps=total_buf_steps,
                    num_decision_steps=total_buf_decisions,
                    num_wild_steps=total_buf_wild,
                    epochs_completed=epochs_completed,
                    num_minibatches=num_minibatches,
                    scaler_skipped=scaler_skipped,
                    bad_grad_norm=float("nan"),
                )

            # Single batched GPU->CPU transfer for all accumulated scalar metrics!
            (
                policy_loss_sum,
                norm_ent_sum,
                raw_ent_sum,
                approx_kl_sum,
                clip_frac_sum,
                ref_kl_sum,
                ref_kl_rev_sum,
                ref_kl_fwd_sum,
                logit_l2_sum,
                critic_loss_sum,
                belief_loss_sum,
                belief_kl_sum,
                belief_bce_sum,
                v_pub_loss_sum,
                actor_grad_norm_sum,
                v_pub_grad_norm_sum,
                critic_grad_norm_sum,
                max_abs_logit,
            ) = torch.stack(
                [
                    policy_loss_sum_t,
                    norm_ent_sum_t,
                    raw_ent_sum_t,
                    approx_kl_sum_t,
                    clip_frac_sum_t,
                    ref_kl_sum_t,
                    ref_kl_rev_sum_t,
                    ref_kl_fwd_sum_t,
                    logit_l2_sum_t,
                    critic_loss_sum_t,
                    belief_loss_sum_t,
                    belief_kl_sum_t,
                    belief_bce_sum_t,
                    v_pub_loss_sum_t,
                    actor_grad_norm_sum_t,
                    v_pub_grad_norm_sum_t,
                    critic_grad_norm_sum_t,
                    max_abs_logit_t,
                ]
            ).tolist()

            # Compute exact post-update OracleCritic & wild-only V_pub Explained Variance
            # (reusing GPU-resident buffer before releasing VRAM in finally!).
            oracle_ev, v_pub_ev, ev_finite = self._evaluate_buffer_explained_variance(
                buffer
            )
            if not ev_finite:
                return self._abort_non_finite(
                    reason="post_update_value_non_finite",
                    was_in_warmup=was_in_warmup,
                    num_steps=total_buf_steps,
                    num_decision_steps=total_buf_decisions,
                    num_wild_steps=total_buf_wild,
                    epochs_completed=epochs_completed,
                    num_minibatches=num_minibatches,
                    scaler_skipped=scaler_skipped,
                )
        finally:
            if uploaded_gpu_resident:
                buffer.release_gpu_resident()

        # Evaluate reference probe batch BEFORE mutating update_step / warmup state / schedulers
        # so a non-finite probe output never leaves mutated counters or off-by-one steps!
        action_change_rate: float | None = None
        curr_probe_argmax: list[int] | None = None
        if probe_batch is not None:
            curr_probe_argmax, probe_finite = self._eval_probe_internal(probe_batch)
            if not probe_finite:
                return self._abort_non_finite(
                    reason="probe_logits",
                    was_in_warmup=was_in_warmup,
                    num_steps=total_buf_steps,
                    num_decision_steps=total_buf_decisions,
                    num_wild_steps=total_buf_wild,
                    epochs_completed=epochs_completed,
                    num_minibatches=num_minibatches,
                    scaler_skipped=scaler_skipped,
                )
            if not self._ensure_initial_probe_argmax(probe_batch, curr_probe_argmax):
                return self._abort_non_finite(
                    reason="ref_probe_logits",
                    was_in_warmup=was_in_warmup,
                    num_steps=total_buf_steps,
                    num_decision_steps=total_buf_decisions,
                    num_wild_steps=total_buf_wild,
                    epochs_completed=epochs_completed,
                    num_minibatches=num_minibatches,
                    scaler_skipped=scaler_skipped,
                )

        # Advance update counters and evaluate critic-only warmup exit criteria.
        self.update_step += 1
        exited_warmup = False
        if was_in_warmup:
            warmup_ev_metric = (
                oracle_ev_pre_mc
                if bool(self.config.critic_warmup_use_oos_mc)
                else oracle_ev
            )
            should_exit = self.update_step >= self._warmup_end_step or (
                self.update_step >= self._warmup_min_end_step
                and math.isfinite(warmup_ev_metric)
                and warmup_ev_metric >= float(self.config.critic_warmup_target_ev)
            )
            if should_exit:
                self.in_critic_warmup = False
                self.actor_unfrozen_step = self.update_step
                self.actor_updates_since_unfreeze = 0
                exited_warmup = True
                # Synchronize Watchdog's critic_warmup_updates immediately on early exit so
                # critic_ev_floor activates on the very first unfrozen update!
                if int(self.watchdog.config.critic_warmup_updates) > self.update_step:
                    self.watchdog.config.critic_warmup_updates = int(self.update_step)
        else:
            self.actor_updates_since_unfreeze += 1

        # Commit probe tracking after step counter is finalized.
        if curr_probe_argmax is not None:
            if self.last_probe_argmax is not None:
                action_change_rate = compute_action_change_rate(
                    self.last_probe_argmax, curr_probe_argmax
                )
            self.last_probe_argmax = curr_probe_argmax
            self._last_probe_step = self.update_step

        # Step optional external schedulers ONLY for optimizers that actually stepped
        # (and for actor_scheduler, only after the linear actor LR warmup ramp finishes).
        if (
            self.actor_scheduler is not None
            and actor_step_count > 0
            and self.actor_updates_since_unfreeze > int(self.config.actor_lr_warmup_updates)
        ):
            self.actor_scheduler.step()
        if self.v_pub_scheduler is not None and v_pub_step_count > 0:
            self.v_pub_scheduler.step()
        if self.critic_scheduler is not None and critic_step_count > 0:
            self.critic_scheduler.step()

        # Finalize aggregate scalar metrics
        mean_policy_loss = (
            policy_loss_sum / float(decision_weight_sum) if decision_weight_sum > 0 else 0.0
        )
        mean_norm_ent = (
            norm_ent_sum / float(decision_weight_sum) if decision_weight_sum > 0 else 0.0
        )
        mean_raw_ent = (
            raw_ent_sum / float(decision_weight_sum) if decision_weight_sum > 0 else 0.0
        )
        mean_approx_kl = (
            approx_kl_sum / float(decision_weight_sum) if decision_weight_sum > 0 else 0.0
        )
        mean_clip_frac = (
            clip_frac_sum / float(decision_weight_sum) if decision_weight_sum > 0 else 0.0
        )
        mean_ref_kl = (
            ref_kl_sum / float(decision_weight_sum) if decision_weight_sum > 0 else 0.0
        )
        mean_ref_kl_rev = (
            ref_kl_rev_sum / float(decision_weight_sum) if decision_weight_sum > 0 else 0.0
        )
        mean_ref_kl_fwd = (
            ref_kl_fwd_sum / float(decision_weight_sum) if decision_weight_sum > 0 else 0.0
        )
        mean_logit_l2 = (
            logit_l2_sum / float(decision_weight_sum) if decision_weight_sum > 0 else 0.0
        )
        mean_critic_loss = (
            critic_loss_sum / float(step_weight_sum) if step_weight_sum > 0 else 0.0
        )
        mean_belief_loss = (
            belief_loss_sum / float(belief_weight_sum) if belief_weight_sum > 0 else 0.0
        )
        mean_belief_kl = (
            belief_kl_sum / float(belief_weight_sum) if belief_weight_sum > 0 else 0.0
        )
        mean_belief_bce = (
            belief_bce_sum / float(belief_weight_sum) if belief_weight_sum > 0 else 0.0
        )
        mean_v_pub_loss = (
            v_pub_loss_sum / float(wild_weight_sum) if wild_weight_sum > 0 else 0.0
        )

        mean_actor_gn = (
            actor_grad_norm_sum / float(actor_step_count) if actor_step_count > 0 else 0.0
        )
        mean_v_pub_gn = (
            v_pub_grad_norm_sum / float(v_pub_step_count) if v_pub_step_count > 0 else 0.0
        )
        mean_critic_gn = (
            critic_grad_norm_sum / float(critic_step_count) if critic_step_count > 0 else 0.0
        )

        # Consult TrainingWatchdog (suppress entropy/lock/EV breakers during critic warmup).
        combined_loss = (
            mean_policy_loss
            + used_ref_kl_coef * mean_ref_kl
            + logit_l2_coef * mean_logit_l2
            + float(self.config.critic_coef) * mean_critic_loss
            + float(self.config.v_pub_coef) * mean_v_pub_loss
            + float(self.config.belief_coef) * mean_belief_loss
        )
        peak_grad_norm = max(mean_actor_gn, mean_v_pub_gn, mean_critic_gn)

        watchdog_critic_ev: float | None = None
        if not was_in_warmup:
            if bool(self.config.critic_warmup_use_oos_mc) and math.isfinite(oracle_ev_pre):
                watchdog_critic_ev = oracle_ev_pre
            else:
                watchdog_critic_ev = oracle_ev

        watchdog_decision = self.watchdog.check_update(
            step=self.update_step,
            loss=combined_loss,
            grad_norm=peak_grad_norm,
            max_abs_logit=(max_abs_logit if has_logit_obs else None),
            norm_entropy=(
                mean_norm_ent if (not was_in_warmup and decision_weight_sum > 0) else None
            ),
            critic_ev=watchdog_critic_ev,
            action_change_rate=(None if was_in_warmup else action_change_rate),
            probe_argmax=(None if was_in_warmup else curr_probe_argmax),
            extra_finite_checks={
                "policy_loss": mean_policy_loss,
                "critic_loss": mean_critic_loss,
                "v_pub_loss": mean_v_pub_loss,
                "belief_loss": mean_belief_loss,
                "ref_kl": mean_ref_kl,
                "ref_kl_rev": mean_ref_kl_rev,
                "ref_kl_fwd": mean_ref_kl_fwd,
                "logit_l2_loss": mean_logit_l2,
                "oracle_ev": oracle_ev,
                "oracle_ev_pre": oracle_ev_pre,
                "oracle_ev_pre_mc": oracle_ev_pre_mc,
                "v_pub_ev": v_pub_ev,
                "actor_grad_norm": mean_actor_gn,
                "v_pub_grad_norm": mean_v_pub_gn,
                "critic_grad_norm": mean_critic_gn,
            },
        )

        did_auto_rollback = (
            self.config.auto_rollback_on_update
            and watchdog_decision.action == "rollback_and_reduce_lr"
        )
        if did_auto_rollback:
            self._perform_rollback(watchdog_decision)

        # Sliding EMA reference anchor update (ONLY after a real finite non-warmup actor step
        # and NEVER when Watchdog triggers rollback_and_reduce_lr or halt).
        if (
            self.ref_model is not None
            and float(self.config.ref_kl_ema_tau) > 0.0
            and not was_in_warmup
            and actor_minibatches_applied > 0
            and not did_auto_rollback
            and watchdog_decision.action not in ("rollback_and_reduce_lr", "halt")
        ):
            self._update_ref_model_ema()

        return UpdateResult(
            policy_loss=mean_policy_loss,
            critic_loss=mean_critic_loss,
            v_pub_loss=mean_v_pub_loss,
            belief_loss=mean_belief_loss,
            norm_entropy=mean_norm_ent,
            approx_kl=mean_approx_kl,
            clip_frac=mean_clip_frac,
            oracle_ev=oracle_ev,
            v_pub_ev=v_pub_ev,
            actor_grad_norm=mean_actor_gn,
            critic_grad_norm=mean_critic_gn,
            in_critic_warmup=was_in_warmup,
            is_finite=True,
            action_change_rate=action_change_rate,
            watchdog_decision=watchdog_decision,
            oracle_ev_pre=oracle_ev_pre,
            oracle_ev_pre_mc=oracle_ev_pre_mc,
            ref_kl=mean_ref_kl,
            ref_kl_rev=mean_ref_kl_rev,
            ref_kl_fwd=mean_ref_kl_fwd,
            ref_kl_coef_used=used_ref_kl_coef,
            logit_l2_loss=mean_logit_l2,
            v_pub_grad_norm=mean_v_pub_gn,
            belief_kl_loss=mean_belief_kl,
            belief_bce_loss=mean_belief_bce,
            raw_entropy=mean_raw_ent,
            update_step=self.update_step,
            epochs_completed=epochs_completed,
            actor_epochs_completed=actor_epochs_completed,
            actor_minibatches_applied=actor_minibatches_applied,
            critic_minibatches_applied=critic_minibatches_applied,
            early_stopped_kl=early_stopped_kl,
            num_minibatches=num_minibatches,
            num_steps=total_buf_steps,
            num_decision_steps=total_buf_decisions,
            num_wild_steps=total_buf_wild,
            actor_lr=used_actor_lr,
            v_pub_lr=used_v_pub_lr,
            critic_lr=used_critic_lr,
            scaler_skipped_minibatches=scaler_skipped,
            exited_critic_warmup=exited_warmup,
            non_finite_reason=None,
        )

    def rollback_to_best(
        self,
        lr_scale: float | None = None,
        *,
        fallback_to_remote: bool = True,
    ) -> dict[str, Any]:
        """Explicitly restore protected ``best_model.pt`` (if saved) and scale ``actor_optimizer`` LR."""
        scale = (
            float(lr_scale)
            if lr_scale is not None
            else float(self.watchdog.config.rollback_lr_factor)
        )
        dummy_decision = WatchdogDecision(
            action="rollback_and_reduce_lr",
            triggers=["manual_rollback"],
            metrics={"rollback_lr_factor": scale},
        )
        return self._perform_rollback(
            dummy_decision,
            fallback_to_remote=fallback_to_remote,
        )

    # -- Evaluation Hook, Protected Best Checkpointing & Rollback -----------

    def on_eval(
        self,
        eval_wr: float,
        eval_metrics: Mapping[str, Any] | None = None,
        *,
        probe_batch: CSRMinibatch | Mapping[str, Any] | None = None,
        sync_remote: bool = True,
    ) -> WatchdogDecision:
        """Process evaluation results, protect/update ``best_model.pt``, and auto-rollback on drawdown."""
        action_change_rate: float | None = None
        acr_vs_bc: float | None = None
        curr_probe_argmax: list[int] | None = None
        watchdog_acr: float | None = None
        watchdog_probe: list[int] | None = None
        extra_finite: dict[str, Any] = {}
        probe_finite = True

        if probe_batch is not None:
            curr_probe_argmax, probe_finite = self._eval_probe_internal(probe_batch)
            if not probe_finite:
                extra_finite["probe_logits"] = float("nan")
            else:
                if not self._ensure_initial_probe_argmax(probe_batch, curr_probe_argmax):
                    probe_finite = False
                    extra_finite["ref_probe_logits"] = float("nan")
                else:
                    assert self.initial_probe_argmax is not None
                    acr_vs_bc = compute_action_change_rate(
                        self.initial_probe_argmax, curr_probe_argmax
                    )
                    is_same_step = (
                        self._last_probe_step is not None
                        and self._last_probe_step == self.update_step
                    )
                    if self.in_critic_warmup or is_same_step:
                        # Suppress duplicate 0.0 action_change_rate / warmup frozen-actor lock checks!
                        if self.in_critic_warmup:
                            self.last_probe_argmax = curr_probe_argmax
                            self._last_probe_step = self.update_step
                    else:
                        if self.last_probe_argmax is not None:
                            action_change_rate = compute_action_change_rate(
                                self.last_probe_argmax, curr_probe_argmax
                            )
                        self.last_probe_argmax = curr_probe_argmax
                        self._last_probe_step = self.update_step
                        watchdog_acr = action_change_rate
                        watchdog_probe = curr_probe_argmax

        decision = self.watchdog.check_eval(
            step=self.update_step,
            eval_wr=eval_wr,
            action_change_rate=(watchdog_acr if probe_finite else None),
            probe_argmax=(watchdog_probe if probe_finite else None),
            acr_vs_bc=(None if self.in_critic_warmup else (acr_vs_bc if probe_finite else None)),
            extra_finite_checks=extra_finite if extra_finite else None,
        )

        if action_change_rate is not None:
            decision.metrics.setdefault("acr_delta", float(action_change_rate))
            decision.metrics.setdefault("action_change_rate", float(action_change_rate))
        if acr_vs_bc is not None:
            decision.metrics.setdefault("acr_vs_bc", float(acr_vs_bc))

        saved_best = False
        if decision.action == "rollback_and_reduce_lr":
            self._perform_rollback(decision)
        elif (
            not is_blocking_eval_decision(decision)
            and probe_finite
            and self.checkpoint_manager is not None
        ):
            merged_metrics = dict(eval_metrics or {})
            merged_metrics.setdefault(
                "eval_wr",
                float(eval_wr) if math.isfinite(float(eval_wr)) else eval_wr,
            )
            if action_change_rate is not None:
                merged_metrics["action_change_rate"] = float(action_change_rate)
                merged_metrics["acr_delta"] = float(action_change_rate)
            if acr_vs_bc is not None:
                merged_metrics["acr_vs_bc"] = float(acr_vs_bc)
            saved_best = self.checkpoint_manager.maybe_save_best(
                step=self.update_step,
                eval_score=eval_wr,
                model=self.model,
                metrics=merged_metrics,
                extra_metadata={
                    "in_critic_warmup": self.in_critic_warmup,
                    "actor_unfrozen_step": self.actor_unfrozen_step,
                    "actor_updates_since_unfreeze": int(self.actor_updates_since_unfreeze),
                    "initial_probe_argmax": (
                        [int(x) for x in self._initial_probe_argmax.detach().cpu().reshape(-1).tolist()]
                        if self._initial_probe_argmax is not None
                        else None
                    ),
                },
                sync_remote=sync_remote,
            )
            if (
                saved_best
                and self.ref_model is not None
                and float(self.config.ref_kl_ema_tau) > 0.0
            ):
                raw_ref_best = _eager_module(self.ref_model)
                self._best_ref_model_state_dict = {
                    str(k): v.detach().cpu().clone()
                    for k, v in raw_ref_best.state_dict().items()
                }

        decision.metrics["saved_best"] = bool(saved_best)
        return decision

    # -- Checkpoint Save/Resume & Full State Serialization ------------------

    def save_latest(
        self,
        *,
        extra_state: Mapping[str, Any] | None = None,
        include_rng: bool = True,
        sync_remote: bool = True,
    ) -> Path:
        """Atomically save full resumable trainer state via ``AtomicCheckpointManager``."""
        if self.checkpoint_manager is None:
            raise RuntimeError(
                "Cannot call save_latest() when checkpoint_manager is None"
            )
        payload_extra: dict[str, Any] = {
            "trainer_state_dict": self.state_dict(),
            "user_extra_state": dict(extra_state or {}),
        }
        return self.checkpoint_manager.save_latest(
            step=self.update_step,
            model=self.model,
            optimizer=None,
            scheduler=None,
            watchdog=self.watchdog,
            extra_state=payload_extra,
            include_rng=include_rng,
            sync_remote=sync_remote,
        )

    def load_latest(
        self,
        *,
        restore_rng: bool = True,
        strict: bool = True,
        fallback_to_remote: bool = True,
    ) -> dict[str, Any]:
        """Restore full resumable trainer state from ``latest_trainer_state.pt``."""
        if self.checkpoint_manager is None:
            raise RuntimeError(
                "Cannot call load_latest() when checkpoint_manager is None"
            )
        # Load on CPU first to avoid 2x VRAM spike and keep non-capturable AdamW step tensors on CPU.
        info = self.checkpoint_manager.load_latest(
            model=self.model,
            optimizer=None,
            scheduler=None,
            watchdog=self.watchdog,
            restore_rng=restore_rng,
            strict=strict,
            map_location="cpu",
            fallback_to_remote=fallback_to_remote,
        )
        extra = info.get("extra_state") or {}
        trainer_sd = extra.get("trainer_state_dict")
        if isinstance(trainer_sd, Mapping):
            self.load_state_dict(trainer_sd)
        info["user_extra_state"] = dict(extra.get("user_extra_state") or {})
        return info

    def state_dict(self) -> dict[str, Any]:
        """Serialize full trainer state (all 3 optimizers, schedulers, scaler, warmup, watchdog, probe)."""
        state_out: dict[str, Any] = {
            "schema": "danks_v4_ppo_trainer_state_v1",
            "config": self.config.to_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "v_pub_optimizer": self.v_pub_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "actor_scheduler": (
                self.actor_scheduler.state_dict()
                if self.actor_scheduler is not None
                else None
            ),
            "v_pub_scheduler": (
                self.v_pub_scheduler.state_dict()
                if self.v_pub_scheduler is not None
                else None
            ),
            "critic_scheduler": (
                self.critic_scheduler.state_dict()
                if self.critic_scheduler is not None
                else None
            ),
            "scaler": self.scaler.state_dict(),
            "in_critic_warmup": bool(self.in_critic_warmup),
            "warmup_end_step": int(self._warmup_end_step),
            "warmup_min_end_step": int(self._warmup_min_end_step),
            "update_step": int(self.update_step),
            "actor_unfrozen_step": (
                None if self.actor_unfrozen_step is None else int(self.actor_unfrozen_step)
            ),
            "actor_updates_since_unfreeze": int(self.actor_updates_since_unfreeze),
            "actor_base_lr": float(self._actor_base_lr),
            "v_pub_base_lr": float(self._v_pub_base_lr),
            "critic_base_lr": float(self._critic_base_lr),
            "lr_scale": float(self._lr_scale),
            "watchdog": self.watchdog.state_dict(),
            "last_probe_argmax": (
                list(self.last_probe_argmax)
                if self.last_probe_argmax is not None
                else None
            ),
            "initial_probe_argmax": (
                [int(x) for x in self._initial_probe_argmax.detach().cpu().reshape(-1).tolist()]
                if self._initial_probe_argmax is not None
                else None
            ),
            "last_probe_step": (
                None if self._last_probe_step is None else int(self._last_probe_step)
            ),
            "minibatch_epoch_counter": int(self._minibatch_epoch_counter),
        }
        if self.ref_model is not None and float(self.config.ref_kl_ema_tau) > 0.0:
            raw_ref = _eager_module(self.ref_model)
            state_out["ref_model_state_dict"] = {
                str(k): v.detach().cpu().clone()
                for k, v in raw_ref.state_dict().items()
            }
            state_out["best_ref_model_state_dict"] = (
                {
                    str(k): v.detach().cpu().clone()
                    for k, v in self._best_ref_model_state_dict.items()
                }
                if self._best_ref_model_state_dict is not None
                else None
            )
        return state_out

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore full trainer state produced by :meth:`state_dict`."""
        def _restore_opt(opt: torch.optim.Optimizer, opt_sd: Any) -> None:
            opt.load_state_dict(opt_sd)
            if self._adamw_supports_fused:
                for group in opt.param_groups:
                    group["fused"] = bool(self._use_fused_adamw)
                    if self._use_fused_adamw and group.get("foreach", None) is True:
                        group["foreach"] = None
            _normalize_optimizer_state_devices(opt)

        if "actor_optimizer" in state and state["actor_optimizer"] is not None:
            _restore_opt(self.actor_optimizer, state["actor_optimizer"])
        if "v_pub_optimizer" in state and state["v_pub_optimizer"] is not None:
            _restore_opt(self.v_pub_optimizer, state["v_pub_optimizer"])
        if "critic_optimizer" in state and state["critic_optimizer"] is not None:
            _restore_opt(self.critic_optimizer, state["critic_optimizer"])

        if self.actor_scheduler is not None and state.get("actor_scheduler") is not None:
            self.actor_scheduler.load_state_dict(state["actor_scheduler"])
        if self.v_pub_scheduler is not None and state.get("v_pub_scheduler") is not None:
            self.v_pub_scheduler.load_state_dict(state["v_pub_scheduler"])
        if self.critic_scheduler is not None and state.get("critic_scheduler") is not None:
            self.critic_scheduler.load_state_dict(state["critic_scheduler"])

        scaler_sd = state.get("scaler")
        if self._scaler_enabled and isinstance(scaler_sd, Mapping) and len(scaler_sd) > 0:
            self.scaler.load_state_dict(dict(scaler_sd))

        self.in_critic_warmup = bool(state.get("in_critic_warmup", self.in_critic_warmup))
        self._warmup_end_step = int(
            state.get("warmup_end_step", self.config.critic_warmup_updates)
        )
        self._warmup_min_end_step = int(
            state.get("warmup_min_end_step", self.config.critic_warmup_min_updates)
        )
        self.update_step = int(state.get("update_step", 0))
        unfrozen = state.get("actor_unfrozen_step")
        self.actor_unfrozen_step = None if unfrozen is None else int(unfrozen)
        self.actor_updates_since_unfreeze = int(state.get("actor_updates_since_unfreeze", 0))

        # Recompute base LRs from current self.config (honoring CLI --resume overrides!)
        # while preserving any prior Watchdog rollback _lr_scale.
        saved_cfg = state.get("config")
        saved_actor_base_lr = float(state.get("actor_base_lr", self.config.actor_lr))
        saved_cfg_actor_lr = (
            float(saved_cfg["actor_lr"])
            if isinstance(saved_cfg, Mapping) and saved_cfg.get("actor_lr") is not None
            else float(self.config.actor_lr)
        )
        default_lr_scale = (
            saved_actor_base_lr / saved_cfg_actor_lr
            if saved_cfg_actor_lr > 0.0
            else 1.0
        )
        self._lr_scale = float(state.get("lr_scale", default_lr_scale))
        self._actor_base_lr = float(self.config.actor_lr) * float(self._lr_scale)
        self._v_pub_base_lr = float(self.config.v_pub_lr)
        self._critic_base_lr = float(self.config.critic_lr)
        self._minibatch_epoch_counter = int(state.get("minibatch_epoch_counter", 0))

        # Re-sync config LRs and decayed-group weight_decay onto all 3 optimizers,
        # strictly keeping 1-D / no_decay param groups at weight_decay = 0.0.
        critic_wd = (
            float(self.config.critic_weight_decay)
            if self.config.critic_weight_decay is not None
            else float(self.config.weight_decay)
        )
        _sync_optimizer_hparams(
            self.v_pub_optimizer,
            lr=(self._v_pub_base_lr if self.v_pub_scheduler is None else None),
            weight_decay=float(self.config.weight_decay),
        )
        _sync_optimizer_hparams(
            self.critic_optimizer,
            lr=(self._critic_base_lr if self.critic_scheduler is None else None),
            weight_decay=critic_wd,
        )
        _sync_optimizer_hparams(
            self.actor_optimizer,
            lr=None,
            weight_decay=float(self.config.weight_decay),
        )
        if self.actor_scheduler is None:
            actor_schedule_overridden = (
                not isinstance(saved_cfg, Mapping)
                or saved_cfg.get("actor_lr") != self.config.actor_lr
                or saved_cfg.get("actor_lr_min") != self.config.actor_lr_min
                or saved_cfg.get("actor_lr_warmup_updates") != self.config.actor_lr_warmup_updates
                or saved_cfg.get("actor_lr_decay_updates") != self.config.actor_lr_decay_updates
            )
            if self.in_critic_warmup:
                for group in self.actor_optimizer.param_groups:
                    group["lr"] = self._actor_base_lr
            elif actor_schedule_overridden:
                self._apply_actor_lr()

        watchdog_sd = state.get("watchdog")
        if isinstance(watchdog_sd, Mapping):
            self.watchdog.load_state_dict(watchdog_sd)

        if self.in_critic_warmup:
            self.watchdog.config.critic_warmup_updates = max(
                int(self.watchdog.config.critic_warmup_updates),
                int(self._warmup_end_step),
            )
        elif self.actor_unfrozen_step is not None:
            if int(self.watchdog.config.critic_warmup_updates) > self.actor_unfrozen_step:
                self.watchdog.config.critic_warmup_updates = int(self.actor_unfrozen_step)

        probe = state.get("last_probe_argmax")
        self.last_probe_argmax = None if probe is None else [int(x) for x in probe]
        init_probe = state.get("initial_probe_argmax")
        if init_probe is None:
            self._initial_probe_argmax = None
        elif isinstance(init_probe, Tensor):
            self._initial_probe_argmax = (
                init_probe.detach().cpu().to(dtype=torch.int64).reshape(-1).clone()
            )
        else:
            self._initial_probe_argmax = torch.tensor(
                [int(x) for x in init_probe], dtype=torch.int64
            )
        probe_step = state.get("last_probe_step")
        self._last_probe_step = None if probe_step is None else int(probe_step)

        if self.ref_model is not None and float(self.config.ref_kl_ema_tau) > 0.0:
            ref_sd = state.get("ref_model_state_dict")
            restored_ref = False
            if isinstance(ref_sd, Mapping) and len(ref_sd) > 0:
                raw_ref = _eager_module(self.ref_model)
                try:
                    ref_dev = next(raw_ref.parameters()).device
                except StopIteration:
                    ref_dev = self.device
                raw_ref.load_state_dict(
                    {str(k): v.detach().to(device=ref_dev).clone() for k, v in ref_sd.items()},
                    strict=True,
                )
                raw_ref.eval()
                for p in raw_ref.parameters():
                    p.requires_grad_(False)
                restored_ref = True
            best_ref_sd = state.get("best_ref_model_state_dict")
            if isinstance(best_ref_sd, Mapping) and len(best_ref_sd) > 0:
                self._best_ref_model_state_dict = {
                    str(k): v.detach().cpu().clone()
                    for k, v in best_ref_sd.items()
                }
            elif "best_ref_model_state_dict" in state and best_ref_sd is None:
                self._best_ref_model_state_dict = None
            elif restored_ref:
                # Older EMA checkpoint without best_ref_model_state_dict: allow fallback to restored best_model.
                self._best_ref_model_state_dict = None

        self.assert_optimizer_disjoint()


__all__ = [
    "CSRVariableLengthPPOTrainer",
    "PPOConfig",
    "UpdateResult",
]
