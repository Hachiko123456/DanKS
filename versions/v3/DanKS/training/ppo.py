from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from DanKS.training.model import Top10Selector
from DanKS.training.accelerator import ACCELERATOR_TYPES
from DanKS.training.behavior_audit import compute_logit_l2_loss
from DanKS.training.schema import (
    TEAM_BELIEF_TARGET_DIM,
    TEAM_BELIEF_TARGET_NAMES,
)


@dataclass(frozen=True)
class PPOConfig:
    clip_ratio: float = 0.08
    value_coef: float = 0.5
    entropy_coef: float = 0.02
    team_belief_coef: float = 0.05
    team_belief_pos_weights: tuple[float, ...] = (
        1.0, 4.0, 12.0, 1.5, 1.0, 1.0, 6.0,
    )
    max_grad_norm: float = 5.0
    target_kl: float = 0.03
    train_iters: int = 4
    kl_check_interval: int = 1
    dual_clip: float | None = 3.0
    amp: bool = False
    amp_dtype: torch.dtype = torch.bfloat16
    ref_kl_coef: float = 0.0
    ref_kl_temperature: float = 1.0
    logit_l2_coef: float = 0.0
    stop_on_nonfinite: bool = True

    def __post_init__(self) -> None:
        if len(self.team_belief_pos_weights) != TEAM_BELIEF_TARGET_DIM or any(
            not math.isfinite(float(value)) or float(value) <= 0
            for value in self.team_belief_pos_weights
        ):
            raise ValueError(
                "team_belief_pos_weights must match every team-belief target "
                "with finite positive values"
            )
        if not math.isfinite(float(self.ref_kl_temperature)) or float(self.ref_kl_temperature) <= 0.0:
            raise ValueError("ref_kl_temperature must be positive and finite")
        if not math.isfinite(float(self.logit_l2_coef)) or float(self.logit_l2_coef) < 0.0:
            raise ValueError("logit_l2_coef must be nonnegative and finite")


def masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> torch.distributions.Categorical:
    if not bool((mask.sum(dim=-1) > 0).all()):
        raise ValueError("masked_categorical received a row with zero valid actions")
    mask_value = torch.finfo(logits.dtype).min
    return torch.distributions.Categorical(logits=logits.masked_fill(mask <= 0, mask_value))


def team_belief_classification_metrics(
    belief_logits: torch.Tensor,
    labels: torch.Tensor,
    effective: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Return zero-safe per-target diagnostics for masked belief labels."""

    target_metric_names = tuple(
        target.removesuffix("_response")
        for target in TEAM_BELIEF_TARGET_NAMES
    )
    predicted = (belief_logits >= 0).to(belief_logits.dtype) * effective
    positive = (labels >= 0.5).to(belief_logits.dtype) * effective
    correct = (
        (belief_logits >= 0) == (labels >= 0.5)
    ).to(belief_logits.dtype)
    effective_count = effective.sum(dim=(0, 1, 2)).expand(
        belief_logits.shape[-1],
    )
    positive_count = positive.sum(dim=(0, 1, 2))
    predicted_positive_count = predicted.sum(dim=(0, 1, 2))
    true_positive = (predicted * positive).sum(dim=(0, 1, 2))
    correct_count = (correct * effective).sum(dim=(0, 1, 2))
    squared_error_sum = (
        (belief_logits.sigmoid() - labels).square() * effective
    ).sum(dim=(0, 1, 2))
    values = {
        "accuracy": correct_count / effective_count.clamp_min(1.0),
        "positive_recall": true_positive / positive_count.clamp_min(1.0),
        "positive_precision": (
            true_positive / predicted_positive_count.clamp_min(1.0)
        ),
        "predicted_positive_rate": (
            predicted_positive_count / effective_count.clamp_min(1.0)
        ),
        "brier": squared_error_sum / effective_count.clamp_min(1.0),
        "correct_count": correct_count,
        "positive_count": positive_count,
        "predicted_positive_count": predicted_positive_count,
        "true_positive_count": true_positive,
        "effective_count": effective_count,
        "squared_error_sum": squared_error_sum,
    }
    return {
        f"team_belief_{target}_{metric}": value[index]
        for metric, value in values.items()
        for index, target in enumerate(target_metric_names)
    }


@torch.no_grad()
def policy_step(
    model: Top10Selector,
    state: torch.Tensor,
    candidates: torch.Tensor,
    mask: torch.Tensor,
    *,
    history: torch.Tensor | None = None,
    deterministic: bool = False,
) -> dict[str, torch.Tensor]:
    logits, value = model(state, candidates, mask, history)
    pi = masked_categorical(logits, mask)
    action = torch.argmax(logits, dim=1) if deterministic else pi.sample()
    logp = pi.log_prob(action)
    return {"action": action, "logp": logp, "value": value, "logits": logits}


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    *,
    gamma: float = 0.99,
    lam: float = 0.95,
    last_value: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    adv = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0
    next_value = float(last_value)
    for t in range(len(rewards) - 1, -1, -1):
        nonterminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last_gae = delta + gamma * lam * nonterminal * last_gae
        adv[t] = last_gae
        next_value = values[t]
    returns = adv + values
    return adv.astype(np.float32), returns.astype(np.float32)


class Top10PPOAgent:
    def __init__(self, model: Top10Selector, optimizer: torch.optim.Optimizer, config: PPOConfig | None = None) -> None:
        self.model = model
        self.optimizer = optimizer
        self.config = config or PPOConfig()

    def loss(
        self,
        state: torch.Tensor,
        candidates: torch.Tensor,
        mask: torch.Tensor,
        action: torch.Tensor,
        old_logp: torch.Tensor,
        advantage: torch.Tensor,
        returns: torch.Tensor,
        history: torch.Tensor | None = None,
        team_belief_labels: torch.Tensor | None = None,
        team_belief_mask: torch.Tensor | None = None,
        ref_logits: torch.Tensor | None = None,
        ref_kl_weights: torch.Tensor | None = None,
        value_only: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if not bool((mask.sum(dim=-1) > 0).all()):
            raise ValueError("PPO batch contains a row with zero valid candidates")
        if value_only:
            value_forward = getattr(self.model, "value_forward", None)
            if value_forward is not None:
                value = value_forward(state, candidates, mask, history)
            else:
                _logits, value = self.model(state, candidates, mask, history)
            value_loss = 0.5 * F.mse_loss(value, returns)
            loss = self.config.value_coef * value_loss
            zero = loss.new_zeros(())
            info = {
                "loss": loss.detach(),
                "policy_loss": zero,
                "value_loss": value_loss.detach(),
                "entropy": zero,
                "kl": zero,
                "ref_kl": zero,
                "logit_l2": zero,
                "clip_rate": zero,
                "team_belief_loss": zero,
                "team_belief_accuracy": zero,
            }
            return loss, info
        belief_logits = None
        if team_belief_labels is not None:
            if team_belief_mask is None:
                raise ValueError("team_belief_mask is required with team_belief_labels")
            forward_with_belief = getattr(self.model, "forward_with_team_belief", None)
            if forward_with_belief is None:
                raise ValueError("team-belief labels require a team-belief selector")
            logits, value, belief_logits = forward_with_belief(
                state, candidates, mask, history,
            )
        else:
            if (
                self.config.team_belief_coef > 0
                and bool(getattr(self.model, "requires_team_belief_labels", False))
            ):
                raise ValueError("team-tactics selector requires team-belief rollout labels")
            logits, value = self.model(state, candidates, mask, history)
        pi = masked_categorical(logits, mask)
        logp = pi.log_prob(action.long())
        ratio = torch.exp(logp - old_logp)
        clipped = torch.clamp(ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio) * advantage
        surrogate = torch.min(ratio * advantage, clipped)
        if self.config.dual_clip is not None:
            surrogate = torch.where(advantage < 0, torch.max(surrogate, self.config.dual_clip * advantage), surrogate)
        policy_loss = -surrogate.mean()
        value_loss = 0.5 * F.mse_loss(value, returns)
        entropy = pi.entropy().mean()
        ref_kl = logits.new_zeros(())
        if self.config.ref_kl_coef > 0.0 and ref_logits is not None:
            if ref_logits.shape != logits.shape:
                raise ValueError(f"ref_logits shape {tuple(ref_logits.shape)} != logits shape {tuple(logits.shape)}")
            valid_f = (mask > 0).to(logits.dtype)
            mask_value = torch.finfo(logits.dtype).min
            pi_log_probs = F.log_softmax(logits.masked_fill(mask <= 0, mask_value), dim=-1)
            ref_temp = float(self.config.ref_kl_temperature)
            ref_scaled = ref_logits.to(logits.dtype) / ref_temp if ref_temp != 1.0 else ref_logits.to(logits.dtype)
            ref_log_probs = F.log_softmax(ref_scaled.masked_fill(mask <= 0, mask_value), dim=-1)
            pi_probs = pi_log_probs.exp() * valid_f
            kl_terms = torch.where(mask > 0, pi_probs * (pi_log_probs - ref_log_probs), logits.new_zeros(()))
            row_kl = kl_terms.sum(dim=-1)
            if ref_kl_weights is not None:
                if ref_kl_weights.shape != row_kl.shape:
                    raise ValueError(
                        f"ref_kl_weights shape {tuple(ref_kl_weights.shape)} != row_kl shape {tuple(row_kl.shape)}"
                    )
                ref_kl = (row_kl * ref_kl_weights.to(logits.dtype)).mean()
            else:
                ref_kl = row_kl.mean()
        team_belief_loss = logits.new_zeros(())
        team_belief_accuracy = logits.new_zeros(())
        target_metric_names = tuple(
            target.removesuffix("_response")
            for target in TEAM_BELIEF_TARGET_NAMES
        )
        target_metrics = {
            f"team_belief_{target}_{metric}": logits.new_zeros(())
            for target in target_metric_names
            for metric in (
                "accuracy",
                "positive_recall",
                "positive_precision",
                "predicted_positive_rate",
                "brier",
                "correct_count",
                "positive_count",
                "predicted_positive_count",
                "true_positive_count",
                "effective_count",
                "squared_error_sum",
            )
        }
        if belief_logits is not None:
            assert team_belief_labels is not None and team_belief_mask is not None
            if belief_logits.shape != team_belief_labels.shape:
                raise ValueError(
                    "team-belief label shape mismatch: "
                    f"{tuple(team_belief_labels.shape)} != {tuple(belief_logits.shape)}"
                )
            effective = team_belief_mask.to(belief_logits.dtype).unsqueeze(-1)
            labels = team_belief_labels.to(belief_logits.dtype)
            pos_weight = belief_logits.new_tensor(
                self.config.team_belief_pos_weights,
            )
            element_loss = F.binary_cross_entropy_with_logits(
                belief_logits,
                labels,
                reduction="none",
                pos_weight=pos_weight,
            )
            denominator = (effective.sum() * belief_logits.shape[-1]).clamp_min(1.0)
            team_belief_loss = (element_loss * effective).sum() / denominator
            with torch.no_grad():
                correct = (
                    (belief_logits >= 0)
                    == (labels >= 0.5)
                ).to(belief_logits.dtype)
                team_belief_accuracy = (correct * effective).sum() / denominator
                target_metrics = team_belief_classification_metrics(
                    belief_logits, labels, effective,
                )
        logit_l2 = (
            compute_logit_l2_loss(logits, mask)
            if self.config.logit_l2_coef > 0.0
            else logits.new_zeros(())
        )
        loss = (
            policy_loss
            + self.config.value_coef * value_loss
            - self.config.entropy_coef * entropy
            + self.config.team_belief_coef * team_belief_loss
            + self.config.ref_kl_coef * ref_kl
            + self.config.logit_l2_coef * logit_l2
        )

        with torch.no_grad():
            approx_kl = (old_logp - logp).mean()
            clip_rate = ((ratio < 1.0 - self.config.clip_ratio) | (ratio > 1.0 + self.config.clip_ratio)).float().mean()
        info = {
            "loss": loss.detach(),
            "policy_loss": policy_loss.detach(),
            "value_loss": value_loss.detach(),
            "entropy": entropy.detach(),
            "kl": approx_kl.detach(),
            "ref_kl": ref_kl.detach(),
            "logit_l2": logit_l2.detach(),
            "clip_rate": clip_rate.detach(),
            "team_belief_loss": team_belief_loss.detach(),
            "team_belief_accuracy": team_belief_accuracy.detach(),
            **{key: value.detach() for key, value in target_metrics.items()},
        }
        return loss, info

    def update(
        self,
        batch: dict[str, torch.Tensor],
        *,
        value_only: bool = False,
        normalize_advantage: bool = True,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> dict[str, float]:
        active_opt = optimizer if optimizer is not None else self.optimizer
        adv = batch["advantage"]
        batch = dict(batch)
        if not value_only and normalize_advantage:
            batch["advantage"] = (adv - adv.mean()) / (adv.std(unbiased=False) + 1.0e-8)

        last_info: dict[str, torch.Tensor] | None = None
        iters_done = 0
        skipped_nonfinite = 0
        for iteration in range(self.config.train_iters):
            if type(active_opt).__module__.startswith("torch_npu.optim"):
                # torch_npu fused optimizers reject set_to_none=True.
                active_opt.zero_grad()
            else:
                active_opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=batch["state"].device.type,
                dtype=self.config.amp_dtype,
                enabled=self.config.amp and batch["state"].device.type in ACCELERATOR_TYPES,
            ):
                loss, info = self.loss(
                    batch["state"],
                    batch["candidates"],
                    batch["mask"],
                    batch["action"],
                    batch["logp"],
                    batch["advantage"],
                    batch["returns"],
                    batch.get("history"),
                    batch.get("team_belief_labels"),
                    batch.get("team_belief_mask"),
                    batch.get("ref_logits"),
                    batch.get("ref_kl_weights"),
                    value_only=value_only,
                )
            if self.config.stop_on_nonfinite and not bool(torch.isfinite(loss)):
                skipped_nonfinite += 1
                last_info = info
                break
            should_check_kl = (
                not value_only
                and (
                    (iteration + 1) % max(1, self.config.kl_check_interval) == 0
                    or iteration + 1 == self.config.train_iters
                )
            )
            if should_check_kl and float(info["kl"].detach().cpu()) > 1.5 * self.config.target_kl:
                last_info = info
                break
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            if self.config.stop_on_nonfinite and not bool(torch.isfinite(grad_norm)):
                if type(active_opt).__module__.startswith("torch_npu.optim"):
                    active_opt.zero_grad()
                else:
                    active_opt.zero_grad(set_to_none=True)
                skipped_nonfinite += 1
                last_info = info
                break
            active_opt.step()
            last_info = info
            iters_done += 1

        assert last_info is not None
        out = {key: float(value.detach().cpu().item()) for key, value in last_info.items()}
        out["iters"] = float(iters_done)
        out["skipped_nonfinite"] = float(skipped_nonfinite)
        return out

    def update_critic_replay(
        self,
        batch: dict[str, torch.Tensor],
        *,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> dict[str, float]:
        """Single safe gradient step on disjoint critic parameters from replay buffer."""
        active_opt = optimizer if optimizer is not None else self.optimizer
        if type(active_opt).__module__.startswith("torch_npu.optim"):
            active_opt.zero_grad()
        else:
            active_opt.zero_grad(set_to_none=True)
        value_forward = getattr(self.model, "value_forward", None)
        with torch.autocast(
            device_type=batch["state"].device.type,
            dtype=self.config.amp_dtype,
            enabled=self.config.amp and batch["state"].device.type in ACCELERATOR_TYPES,
        ):
            if value_forward is not None:
                value = value_forward(batch["state"], batch["candidates"], batch["mask"], batch.get("history"))
            else:
                _logits, value = self.model(batch["state"], batch["candidates"], batch["mask"], batch.get("history"))
            value_loss = 0.5 * F.mse_loss(value, batch["returns"])
            loss = self.config.value_coef * value_loss
        if self.config.stop_on_nonfinite and not bool(torch.isfinite(loss)):
            return {"critic_replay_loss": float("nan"), "skipped_nonfinite": 1.0}
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        if self.config.stop_on_nonfinite and not bool(torch.isfinite(grad_norm)):
            active_opt.zero_grad(set_to_none=True)
            return {"critic_replay_loss": float(value_loss.detach().cpu().item()), "skipped_nonfinite": 1.0}
        active_opt.step()
        return {"critic_replay_loss": float(value_loss.detach().cpu().item()), "skipped_nonfinite": 0.0}

    def update_kscb_anchor(
        self,
        batch: dict[str, torch.Tensor],
        *,
        coef: float = 0.08,
        label_smoothing: float = 0.05,
        value_coef: float = 0.15,
        optimizer: torch.optim.Optimizer | None = None,
    ) -> dict[str, float]:
        """Masked label-smoothed cross-entropy + value anchor step on KSCB human shards."""
        active_opt = optimizer if optimizer is not None else self.optimizer
        if type(active_opt).__module__.startswith("torch_npu.optim"):
            active_opt.zero_grad()
        else:
            active_opt.zero_grad(set_to_none=True)
        mask = batch["mask"]
        if not bool((mask.sum(dim=-1) > 0).all()):
            raise ValueError("KSCB batch contains a row with zero valid candidates")
        with torch.autocast(
            device_type=batch["state"].device.type,
            dtype=self.config.amp_dtype,
            enabled=self.config.amp and batch["state"].device.type in ACCELERATOR_TYPES,
        ):
            logits, value = self.model(batch["state"], batch["candidates"], mask, batch.get("history"))
            mask_value = torch.finfo(logits.dtype).min
            masked_logits = logits.masked_fill(mask <= 0, mask_value)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            target = batch["action"].long()
            valid = (mask > 0).to(logits.dtype)
            valid_counts = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            one_hot = F.one_hot(target, num_classes=logits.shape[-1]).to(logits.dtype)
            smooth = float(label_smoothing)
            if smooth > 0.0:
                target_dist = (1.0 - smooth) * one_hot + smooth * (valid / valid_counts)
            else:
                target_dist = one_hot
            row_nll = -(target_dist * torch.where(mask > 0, log_probs, logits.new_zeros(()))).sum(dim=-1)
            weights = batch.get("sample_weight")
            if weights is not None:
                weights = weights.to(logits.dtype)
                ce_loss = (row_nll * weights).sum() / weights.sum().clamp_min(1.0e-8)
            else:
                ce_loss = row_nll.mean()
            val_loss = logits.new_zeros(())
            if "returns" in batch and value_coef > 0.0:
                val_mask = batch.get("return_mask")
                sq_err = 0.5 * (value - batch["returns"].to(logits.dtype)).square()
                if val_mask is not None:
                    val_mask = val_mask.to(logits.dtype)
                    val_loss = (sq_err * val_mask).sum() / val_mask.sum().clamp_min(1.0)
                else:
                    val_loss = sq_err.mean()
            logit_l2 = (
                compute_logit_l2_loss(logits, mask)
                if self.config.logit_l2_coef > 0.0
                else logits.new_zeros(())
            )
            loss = float(coef) * (ce_loss + float(value_coef) * val_loss) + self.config.logit_l2_coef * logit_l2
        if self.config.stop_on_nonfinite and not bool(torch.isfinite(loss)):
            return {"kscb_ce": float("nan"), "kscb_top1": 0.0, "skipped_nonfinite": 1.0}
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        if self.config.stop_on_nonfinite and not bool(torch.isfinite(grad_norm)):
            active_opt.zero_grad(set_to_none=True)
            return {"kscb_ce": float(ce_loss.detach().cpu().item()), "kscb_top1": 0.0, "skipped_nonfinite": 1.0}
        active_opt.step()
        with torch.no_grad():
            pred = masked_logits.argmax(dim=-1)
            top1 = (pred == target).float().mean()
        return {
            "kscb_ce": float(ce_loss.detach().cpu().item()),
            "kscb_val_loss": float(val_loss.detach().cpu().item()),
            "kscb_top1": float(top1.detach().cpu().item()),
            "skipped_nonfinite": 0.0,
        }


def tensor_batch(data: dict[str, Any], device: torch.device) -> dict[str, torch.Tensor]:
    specs = {
        "state": torch.float32,
        "candidates": torch.float32,
        "mask": torch.float32,
        "history": torch.float32,
        "action": torch.long,
        "logp": torch.float32,
        "advantage": torch.float32,
        "returns": torch.float32,
        "team_belief_labels": torch.float32,
        "team_belief_mask": torch.float32,
        "ref_logits": torch.float32,
        "ref_kl_weights": torch.float32,
    }
    return {
        key: torch.as_tensor(data[key], dtype=dtype, device=device)
        for key, dtype in specs.items()
        if key in data
    }
