"""Anti-overfit supervised trainer, exact Platt temperature calibration + policy-head baking,
and shared public ``blind_47``/``blind_100`` + 9-case canary evaluators for DanKS v4 Phase 2.

Key invariants:
  1. **Strict Parameter Isolation**: ``SupervisedTrainer`` optimizes ONLY
     ``model.public_parameters()`` (actor backbone + ``V_pub`` + ``BeliefHead``) and NEVER
     invokes or modifies ``PrivilegedOracleCritic`` (zero grad, bit-identical weights).
  2. **Anti-Overfit Regularization for Small Tencent Room Data**: Supports L2-SP anchor
     regularization ``0.5 * anchor_l2_coef * sum(||theta - theta_anchor||^2)``,
     exact per-segment label smoothing over variable ``N_t``, logit L2 penalty,
     cosine LR with warmup, validation NLL early stopping, and protected ``best_model.pt``
     checkpointing via :class:`AtomicCheckpointManager`.
  3. **Exact Ragged CSR Masking & Non-Finite Guard**: Policy cross-entropy strictly masks
     forced singleton steps ``N_t == 1`` (zero ``0/0`` NaN/Inf). Any non-finite input,
     forward output, loss, or gradient cleanly skips the optimizer step without corrupting weights.
  4. **Exact 1D Convex Platt ``T*`` & Baking**: Minimizes exact multi-choice validation NLL
     in float64 via golden-section search + damped Newton refinement over inverse temperature
     ``beta = 1 / T`` (strictly convex, zero scipy dependency), and bakes ``T*`` directly
     into ``model.policy_head.out`` with ``< 1e-5`` logit parity.
  5. **Shared Public Evaluation Contract**: ``evaluate_blind_dataset`` and ``evaluate_canary_9``
     evaluate 100% of legal canonical actions (ZERO Top-K truncation), verify exact 108-card
     conservation on all 9 canaries, and output JSON-serializable dual metrics, 15-bin ECE,
     and 5D Turing behavioral alignment stats.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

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
    cards_to_count_vec,
    encode_actions_vectorized,
    encode_public_state,
)
from DanKS_v4.core.schema import (  # noqa: E402
    BOMB_KINDS,
    CARD_DIM,
    CARD_TO_IDX,
    card_to_engine,
    kind_to_engine,
    normalize_card,
    normalize_kind,
)
from DanKS_v4.data.canary_9_cases import (  # noqa: E402
    DEFAULT_OUT_PATH as DEFAULT_CANARY_PATH,
    check_canary_action,
    load_canary_9_fixture,
)
from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH, iter_canonical_games  # noqa: E402
from DanKS_v4.model.network import DanKSv4Net, compute_belief_loss  # noqa: E402
from DanKS_v4.rl.csr_ops import (  # noqa: E402
    offsets_to_seg_ids,
    segment_argmax,
    segment_gather_chosen,
    segment_log_softmax,
    segment_mean,
    segment_softmax,
    segment_sum,
)
from DanKS_v4.rl.watchdog import AtomicCheckpointManager  # noqa: E402
from DanKS_v4.training.bc_dataset import (  # noqa: E402
    BalancedCSRDataset,
    CSRSupervisedBatch,
    CSRSupervisedDataset,
    VALID_SEAT_FILTERS,
    _rank_to_engine,
    resolve_kept_seats,
)

_AMP_DTYPE_ALIASES: dict[str, str] = {
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
}

LEAD_KIND_BUCKETS: tuple[str, ...] = (
    "Single",
    "Pair",
    "Triple",
    "Straight",
    "TriplePlus",
    "StraightPair",
    "StraightTriple",
    "Bomb",
)


def _eager_module(module: nn.Module) -> nn.Module:
    return getattr(module, "_orig_mod", module)


def _normalize_optimizer_state_devices(opt: torch.optim.Optimizer) -> None:
    """Ensure restored optimizer state tensors reside on each param's device, keeping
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


def _compute_explained_variance(y_true: Tensor, y_pred: Tensor) -> float:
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


def compute_ece_15bin(
    confidences: np.ndarray | Tensor,
    correct: np.ndarray | Tensor,
    *,
    n_bins: int = 15,
) -> float:
    """Compute exact 15-bin Expected Calibration Error (Guo et al. 2017 convention)."""
    if isinstance(confidences, Tensor):
        conf = confidences.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    else:
        conf = np.asarray(confidences, dtype=np.float64).reshape(-1)
    if isinstance(correct, Tensor):
        corr = correct.detach().cpu().numpy().astype(np.float64, copy=False).reshape(-1)
    else:
        corr = np.asarray(correct, dtype=np.float64).reshape(-1)

    n = int(conf.size)
    if n == 0:
        return 0.0
    if corr.size != n:
        raise ValueError(f"confidences ({n}) and correct ({corr.size}) lengths must match")

    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for b in range(int(n_bins)):
        lo = edges[b]
        hi = edges[b + 1]
        if b == 0:
            in_bin = (conf >= lo) & (conf <= hi)
        else:
            in_bin = (conf > lo) & (conf <= hi)
        cnt = int(np.count_nonzero(in_bin))
        if cnt == 0:
            continue
        acc_b = float(corr[in_bin].mean())
        conf_b = float(conf[in_bin].mean())
        ece += (cnt / n) * abs(acc_b - conf_b)
    return float(ece)


def _lead_bucket(kind: str) -> str:
    norm_k = normalize_kind(kind)
    if norm_k in BOMB_KINDS:
        return "Bomb"
    if norm_k in LEAD_KIND_BUCKETS:
        return norm_k
    raise ValueError(f"Unexpected non-PASS lead action kind: {kind!r}")


# ---------------------------------------------------------------------------
# Configuration & Anti-Overfit Supervised Trainer
# ---------------------------------------------------------------------------


@dataclass
class SupervisedConfig:
    """Colab L4 ``bf16``-optimized configuration for :class:`SupervisedTrainer`."""

    use_amp: bool = True
    amp_dtype: str = "bfloat16"
    max_action_tokens: int = 32768
    max_steps_per_batch: int = 512

    # Optimizer & Cosine LR Schedule
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_ratio: float = 0.05
    weight_decay: float = 1e-2
    adam_betas: tuple[float, float] = (0.9, 0.999)
    adam_eps: float = 1e-8
    max_grad_norm: float = 1.0

    # Policy & Anti-Overfit Regularization
    label_smoothing: float = 0.0
    logit_l2_coef: float = 1e-4
    anchor_l2_coef: float = 0.0

    # Auxiliary Heads
    belief_coef: float = 0.15
    belief_dist_weight: float = 1.0
    belief_bomb_weight: float = 1.0
    v_pub_coef: float = 0.25
    detach_v_pub: bool = True

    # Epoch Loop & Early Stopping
    epochs: int = 10
    early_stop_patience: int = 3
    min_delta: float = 1e-4
    seed: int = 20261206
    pin_memory: bool = True

    def __post_init__(self) -> None:
        if self.amp_dtype not in _AMP_DTYPE_ALIASES:
            raise ValueError(
                f"Unsupported amp_dtype={self.amp_dtype!r}; expected one of {sorted(_AMP_DTYPE_ALIASES)}"
            )
        self.amp_dtype = _AMP_DTYPE_ALIASES[self.amp_dtype]
        if self.max_action_tokens < 1:
            raise ValueError(f"max_action_tokens must be >= 1, got {self.max_action_tokens}")
        if self.max_steps_per_batch < 1:
            raise ValueError(f"max_steps_per_batch must be >= 1, got {self.max_steps_per_batch}")
        if not (math.isfinite(self.lr) and self.lr > 0.0):
            raise ValueError(f"lr must be finite and > 0, got {self.lr}")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio}")
        if not (0.0 <= self.warmup_ratio < 1.0):
            raise ValueError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if self.weight_decay < 0.0 or not math.isfinite(self.weight_decay):
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay}")
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {self.label_smoothing}")
        if self.logit_l2_coef < 0.0 or not math.isfinite(self.logit_l2_coef):
            raise ValueError(f"logit_l2_coef must be finite and >= 0, got {self.logit_l2_coef}")
        if self.anchor_l2_coef < 0.0 or not math.isfinite(self.anchor_l2_coef):
            raise ValueError(f"anchor_l2_coef must be finite and >= 0, got {self.anchor_l2_coef}")
        if self.belief_coef < 0.0 or not math.isfinite(self.belief_coef):
            raise ValueError(f"belief_coef must be finite and >= 0, got {self.belief_coef}")
        if self.v_pub_coef < 0.0 or not math.isfinite(self.v_pub_coef):
            raise ValueError(f"v_pub_coef must be finite and >= 0, got {self.v_pub_coef}")
        if not (math.isfinite(self.max_grad_norm) and self.max_grad_norm > 0.0):
            raise ValueError(f"max_grad_norm must be finite and > 0, got {self.max_grad_norm}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {self.epochs}")
        if self.early_stop_patience < 1:
            raise ValueError(f"early_stop_patience must be >= 1, got {self.early_stop_patience}")

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["adam_betas"] = list(self.adam_betas)
        return raw


def _build_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_steps))
    warmup = max(0, min(int(warmup_steps), total))
    floor = float(min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return floor + (1.0 - floor) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


class SupervisedTrainer:
    """Supervised BC / HCO trainer strictly isolated to ``DanKSv4Net.public_parameters()``.

    Trains ``actor_backbone + belief_head + v_pub_head`` (NEVER touches ``oracle_critic``),
    supports L2-SP anchor regularization, per-segment label smoothing, logit L2, ``bf16`` AMP,
    non-finite step skipping, cosine LR with warmup, and ``AtomicCheckpointManager`` early stopping.
    """

    def __init__(
        self,
        model: DanKSv4Net,
        config: SupervisedConfig | None = None,
        *,
        device: str | torch.device | None = None,
        anchor_state_dict: Mapping[str, Tensor] | None = None,
    ) -> None:
        self.config: SupervisedConfig = config if config is not None else SupervisedConfig()
        raw_model = _eager_module(model)
        if not isinstance(raw_model, DanKSv4Net):
            raise TypeError(f"Expected DanKSv4Net, got {type(raw_model).__name__}")
        raw_model.assert_oracle_disjoint()

        if device is None:
            self.device = next(raw_model.state_encoder.parameters()).device
        else:
            self.device = torch.device(device)
            model.to(self.device)
        self.model: DanKSv4Net = model
        self._raw_model: DanKSv4Net = raw_model

        # Collect ONLY public parameters (NEVER oracle_critic!).
        public_modules: list[tuple[str, nn.Module]] = [
            ("state_encoder", raw_model.state_encoder),
            ("action_encoder", raw_model.action_encoder),
            ("interaction", raw_model.interaction),
            ("policy_head", raw_model.policy_head),
        ]
        if raw_model.belief_actor_proj is not None:
            public_modules.append(("belief_actor_proj", raw_model.belief_actor_proj))
        public_modules.append(("v_pub_head", raw_model.v_pub_head))
        if raw_model.belief_head is not None:
            public_modules.append(("belief_head", raw_model.belief_head))

        self._public_named_params: list[tuple[str, nn.Parameter]] = []
        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []
        for prefix, mod in public_modules:
            for pname, p in mod.named_parameters():
                full_name = f"{prefix}.{pname}"
                self._public_named_params.append((full_name, p))
                if p.ndim >= 2:
                    decay_params.append(p)
                else:
                    no_decay_params.append(p)

        self._public_params: list[nn.Parameter] = [p for _, p in self._public_named_params]
        expected_pub = set(raw_model.public_parameters())
        oracle_set = set(raw_model.oracle_critic_parameters())
        if set(self._public_params) != expected_pub:
            raise AssertionError("SupervisedTrainer parameter set does not match model.public_parameters()!")
        if not set(self._public_params).isdisjoint(oracle_set):
            raise AssertionError("SupervisedTrainer must NEVER optimize oracle_critic parameters!")

        param_groups = [
            {"params": decay_params, "weight_decay": float(self.config.weight_decay)},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        self.optimizer = torch.optim.AdamW(
            param_groups,
            lr=float(self.config.lr),
            betas=tuple(float(b) for b in self.config.adam_betas),
            eps=float(self.config.adam_eps),
        )
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None

        # AMP setup (Colab L4 bf16 default; GradScaler only enabled for fp16 on CUDA).
        self._amp_enabled: bool = bool(self.config.use_amp and self.device.type == "cuda")
        self._amp_torch_dtype: torch.dtype = (
            torch.bfloat16 if self.config.amp_dtype == "bfloat16" else torch.float16
        )
        self._use_grad_scaler: bool = bool(
            self._amp_enabled and self._amp_torch_dtype == torch.float16
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self._use_grad_scaler)

        # L2-SP anchor parameters (0.5 * anchor_l2_coef * sum(||theta - theta_anchor||^2)).
        self._anchor_pairs: list[tuple[nn.Parameter, Tensor]] = []
        self._anchor_params: list[nn.Parameter] = []
        self._anchor_tensors: list[Tensor] = []
        if self.config.anchor_l2_coef > 0.0 or anchor_state_dict is not None:
            for full_name, p in self._public_named_params:
                if anchor_state_dict is not None and full_name in anchor_state_dict:
                    anc = anchor_state_dict[full_name].detach().to(
                        device=self.device, dtype=torch.float32
                    ).clone()
                else:
                    anc = p.detach().to(device=self.device, dtype=torch.float32).clone()
                self._anchor_pairs.append((p, anc))
                self._anchor_params.append(p)
                self._anchor_tensors.append(anc)

        self.global_step: int = 0
        self.skipped_non_finite_steps: int = 0

    def _autocast_ctx(self):
        if self._amp_enabled:
            return torch.amp.autocast("cuda", dtype=self._amp_torch_dtype)
        return nullcontext()

    def compute_anchor_l2_loss(self) -> Tensor:
        """Compute L2-SP anchor penalty ``0.5 * anchor_l2_coef * sum(||theta - theta_anchor||^2)``."""
        if self.config.anchor_l2_coef <= 0.0 or not self._anchor_params:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        params_f = [
            p if p.dtype == torch.float32 else p.float()
            for p in self._anchor_params
        ]
        diffs = torch._foreach_sub(params_f, self._anchor_tensors)
        norms = torch._foreach_norm(diffs, 2.0)
        sq_sum = torch.stack(norms).square().sum()
        return (0.5 * float(self.config.anchor_l2_coef)) * sq_sum

    def _move_batch(self, batch: CSRSupervisedBatch) -> CSRSupervisedBatch:
        if batch.state_feats.device == self.device:
            return batch
        return CSRSupervisedBatch(
            state_feats=batch.state_feats.to(self.device),
            history=batch.history.to(self.device),
            flat_actions=batch.flat_actions.to(self.device),
            offsets=batch.offsets.to(self.device),
            lengths=batch.lengths.to(self.device),
            target_local_idx=batch.target_local_idx.to(self.device),
            returns=batch.returns.to(self.device),
            belief_dist=batch.belief_dist.to(self.device),
            belief_mask=batch.belief_mask.to(self.device),
            belief_bombs=batch.belief_bombs.to(self.device),
            decision_mask=batch.decision_mask.to(self.device),
            is_pass_target=batch.is_pass_target.to(self.device),
            is_free_lead=batch.is_free_lead.to(self.device),
            domain_id=batch.domain_id.to(self.device),
            step_indices=batch.step_indices.to(self.device),
        )

    @staticmethod
    def _batch_inputs_finite(batch: CSRSupervisedBatch) -> bool:
        checks = [
            torch.isfinite(t).all()
            for t in (
                batch.state_feats,
                batch.history,
                batch.flat_actions,
                batch.returns,
                batch.belief_dist,
                batch.belief_mask,
                batch.belief_bombs,
            )
            if t.numel() > 0
        ]
        if not checks:
            return True
        return bool(torch.stack(checks).all().item())

    def _compute_losses(
        self,
        batch: CSRSupervisedBatch,
        *,
        include_anchor: bool = True,
    ) -> tuple[Tensor, dict[str, Tensor], bool]:
        """Run public forward and compute exact ragged CSR policy + belief + V_pub + anchor losses."""
        want_belief = bool(
            self.config.belief_coef > 0.0 and self._raw_model.belief_head is not None
        )
        with self._autocast_ctx():
            out = self.model.forward_public(
                batch.state_feats,
                batch.history,
                batch.flat_actions,
                batch.offsets,
                return_belief=want_belief,
                detach_v_pub=self.config.detach_v_pub,
            )

        logits_f = out.flat_logits.float()
        v_pub_f = out.v_pub.float()

        offsets = batch.offsets
        total_n = int(logits_f.shape[0])
        seg_ids, lengths = offsets_to_seg_ids(offsets, total_n=total_n)
        decision_mask = lengths > 1
        dm_f = decision_mask.float()
        num_decisions = dm_f.sum()
        safe_num_decisions = num_decisions.clamp(min=1.0)

        log_probs = segment_log_softmax(logits_f, offsets)
        chosen_logp = segment_gather_chosen(
            log_probs, offsets, batch.target_local_idx, check_bounds=False
        )
        nll_per_step = -chosen_logp

        eps = float(self.config.label_smoothing)
        if eps > 0.0:
            mean_logp = segment_mean(log_probs, seg_ids, lengths)
            ce_per_step = (1.0 - eps) * nll_per_step - eps * mean_logp
        else:
            ce_per_step = nll_per_step

        # Branch-free masked reductions (zero CUDA-CPU syncs; exact 0.0 value & grad when num_decisions == 0).
        policy_loss = (ce_per_step * dm_f).sum() / safe_num_decisions
        raw_nll = (nll_per_step.detach() * dm_f).sum() / safe_num_decisions
        pred_local = segment_argmax(logits_f.detach(), offsets)
        mc_correct = ((pred_local == batch.target_local_idx) & decision_mask).float().sum()
        mc_top1_acc = mc_correct / safe_num_decisions

        if self.config.logit_l2_coef > 0.0:
            tok_mask = decision_mask[seg_ids].float()
            safe_tok_cnt = tok_mask.sum().clamp(min=1.0)
            logit_l2_loss = float(self.config.logit_l2_coef) * (
                (logits_f.square() * tok_mask).sum() / safe_tok_cnt
            )
        else:
            logit_l2_loss = torch.zeros((), device=self.device, dtype=torch.float32)

        if want_belief and out.belief_dist_logits is not None and out.belief_bomb_logits is not None:
            belief_loss, b_metrics = compute_belief_loss(
                out.belief_dist_logits,
                out.belief_bomb_logits,
                batch.belief_dist,
                batch.belief_mask,
                batch.belief_bombs,
                dist_weight=self.config.belief_dist_weight,
                bomb_weight=self.config.belief_bomb_weight,
            )
            belief_kl = b_metrics["kl_loss"]
            belief_bce = b_metrics["bce_loss"]
        else:
            belief_loss = torch.zeros((), device=self.device, dtype=torch.float32)
            belief_kl = belief_loss
            belief_bce = belief_loss

        if self.config.v_pub_coef > 0.0 and v_pub_f.numel() > 0:
            v_pub_loss = F.mse_loss(v_pub_f, batch.returns.float(), reduction="mean")
        else:
            v_pub_loss = torch.zeros((), device=self.device, dtype=torch.float32)

        anchor_loss = (
            self.compute_anchor_l2_loss()
            if include_anchor
            else torch.zeros((), device=self.device, dtype=torch.float32)
        )

        total_loss = (
            policy_loss
            + logit_l2_loss
            + float(self.config.belief_coef) * belief_loss
            + float(self.config.v_pub_coef) * v_pub_loss
            + anchor_loss
        )

        # Single fused CUDA-CPU finiteness check covering forward outputs + total_loss.
        finite_checks: list[Tensor] = [
            torch.isfinite(logits_f).all(),
            torch.isfinite(v_pub_f).all(),
            torch.isfinite(total_loss).all(),
        ]
        if want_belief and out.belief_dist_logits is not None and out.belief_bomb_logits is not None:
            finite_checks.append(torch.isfinite(out.belief_dist_logits).all())
            finite_checks.append(torch.isfinite(out.belief_bomb_logits).all())
        if not bool(torch.stack(finite_checks).all().item()):
            zero = torch.zeros((), device=self.device, dtype=torch.float32)
            return zero, {}, False

        stats = {
            "total_loss": total_loss.detach(),
            "policy_loss": policy_loss.detach(),
            "multi_choice_nll": raw_nll.detach(),
            "logit_l2_loss": logit_l2_loss.detach(),
            "belief_loss": belief_loss.detach(),
            "belief_kl": belief_kl.detach(),
            "belief_bce": belief_bce.detach(),
            "v_pub_loss": v_pub_loss.detach(),
            "anchor_l2_loss": anchor_loss.detach(),
            "multi_choice_top1_acc": mc_top1_acc.detach(),
            "multi_choice_steps": num_decisions.detach(),
        }
        return total_loss, stats, True

    def train_step(self, batch: CSRSupervisedBatch) -> dict[str, Any]:
        """Execute one atomic supervised optimization step with strict non-finite guarding."""
        self.model.train()
        batch = self._move_batch(batch)
        current_lr = float(self.optimizer.param_groups[0]["lr"])

        if not self._batch_inputs_finite(batch):
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_non_finite_steps += 1
            return {
                "is_finite": False,
                "skipped": True,
                "skip_reason": "non_finite_input",
                "global_step": self.global_step,
                "lr": current_lr,
                "num_steps": batch.num_steps,
                "num_action_tokens": batch.num_action_tokens,
            }

        self.optimizer.zero_grad(set_to_none=True)
        total_loss, stats, ok = self._compute_losses(batch, include_anchor=True)
        if not ok:
            self.optimizer.zero_grad(set_to_none=True)
            self.skipped_non_finite_steps += 1
            return {
                "is_finite": False,
                "skipped": True,
                "skip_reason": "non_finite_forward_or_loss",
                "global_step": self.global_step,
                "lr": current_lr,
                "num_steps": batch.num_steps,
                "num_action_tokens": batch.num_action_tokens,
            }

        if self._use_grad_scaler:
            self.scaler.scale(total_loss).backward()
            self.scaler.unscale_(self.optimizer)
        else:
            total_loss.backward()

        # clip_grad_norm_ computes the global L2 norm across all non-None grads in
        # self._public_params on-device; any NaN/+-Inf grad makes grad_norm non-finite in 1 sync!
        grad_norm_t = torch.nn.utils.clip_grad_norm_(
            self._public_params, float(self.config.max_grad_norm)
        )
        grad_norm = float(grad_norm_t.item()) if isinstance(grad_norm_t, Tensor) else float(grad_norm_t)

        if not math.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            if self._use_grad_scaler:
                self.scaler.update()
            self.skipped_non_finite_steps += 1
            return {
                "is_finite": False,
                "skipped": True,
                "skip_reason": "non_finite_grad",
                "global_step": self.global_step,
                "lr": current_lr,
                "grad_norm": grad_norm,
                "num_steps": batch.num_steps,
                "num_action_tokens": batch.num_action_tokens,
            }

        if self._use_grad_scaler:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        self.global_step += 1

        # Single stacked D2H scalar transfer instead of 11 synchronous .item() stalls.
        metric_vals = (
            torch.stack(
                [
                    stats["total_loss"],
                    stats["policy_loss"],
                    stats["multi_choice_nll"],
                    stats["logit_l2_loss"],
                    stats["belief_loss"],
                    stats["belief_kl"],
                    stats["belief_bce"],
                    stats["v_pub_loss"],
                    stats["anchor_l2_loss"],
                    stats["multi_choice_top1_acc"],
                    stats["multi_choice_steps"],
                ]
            )
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .tolist()
        )
        return {
            "is_finite": True,
            "skipped": False,
            "global_step": self.global_step,
            "lr": current_lr,
            "grad_norm": grad_norm,
            "total_loss": float(metric_vals[0]),
            "policy_loss": float(metric_vals[1]),
            "multi_choice_nll": float(metric_vals[2]),
            "logit_l2_loss": float(metric_vals[3]),
            "belief_loss": float(metric_vals[4]),
            "belief_kl": float(metric_vals[5]),
            "belief_bce": float(metric_vals[6]),
            "v_pub_loss": float(metric_vals[7]),
            "anchor_l2_loss": float(metric_vals[8]),
            "multi_choice_top1_acc": float(metric_vals[9]),
            "multi_choice_steps": int(round(metric_vals[10])),
            "num_steps": batch.num_steps,
            "num_action_tokens": batch.num_action_tokens,
        }

    def train_epoch(
        self,
        train_dataset: CSRSupervisedDataset | BalancedCSRDataset,
        *,
        epoch_seed: int | None = None,
        max_batches: int | None = None,
    ) -> dict[str, Any]:
        """Run one full epoch of action-budget CSR minibatches."""
        use_pin = bool(self.config.pin_memory and self.device.type == "cuda")
        batch_iter = train_dataset.iter_action_budget_batches(
            max_action_tokens=self.config.max_action_tokens,
            max_steps=self.config.max_steps_per_batch,
            shuffle=True,
            seed=epoch_seed,
            device=self.device,
            pin_memory=use_pin,
            non_blocking=use_pin,
        )

        num_batches = 0
        skipped_batches = 0
        total_steps = 0
        total_mc_steps = 0
        total_tokens = 0
        weighted_loss = 0.0
        weighted_policy = 0.0
        weighted_nll = 0.0
        weighted_mc_acc = 0.0
        weighted_belief_kl = 0.0
        weighted_belief_bce = 0.0
        weighted_v_pub = 0.0
        weighted_anchor = 0.0
        grad_norms: list[float] = []

        for batch in batch_iter:
            if max_batches is not None and num_batches >= max_batches:
                break
            res = self.train_step(batch)
            num_batches += 1
            if res["skipped"]:
                skipped_batches += 1
                continue
            b_steps = int(res["num_steps"])
            b_mc = int(res["multi_choice_steps"])
            total_steps += b_steps
            total_mc_steps += b_mc
            total_tokens += int(res["num_action_tokens"])
            weighted_loss += res["total_loss"] * b_steps
            weighted_policy += res["policy_loss"] * b_mc
            weighted_nll += res["multi_choice_nll"] * b_mc
            weighted_mc_acc += res["multi_choice_top1_acc"] * b_mc
            weighted_belief_kl += res["belief_kl"] * b_steps
            weighted_belief_bce += res["belief_bce"] * b_steps
            weighted_v_pub += res["v_pub_loss"] * b_steps
            weighted_anchor += res["anchor_l2_loss"] * b_steps
            grad_norms.append(float(res["grad_norm"]))

        denom_s = max(1, total_steps)
        denom_mc = max(1, total_mc_steps)
        return {
            "num_batches": num_batches,
            "skipped_batches": skipped_batches,
            "num_steps": total_steps,
            "multi_choice_steps": total_mc_steps,
            "num_action_tokens": total_tokens,
            "total_loss": weighted_loss / denom_s,
            "policy_loss": weighted_policy / denom_mc,
            "multi_choice_nll": weighted_nll / denom_mc,
            "multi_choice_top1_acc": weighted_mc_acc / denom_mc,
            "belief_kl": weighted_belief_kl / denom_s,
            "belief_bce": weighted_belief_bce / denom_s,
            "v_pub_loss": weighted_v_pub / denom_s,
            "anchor_l2_loss": weighted_anchor / denom_s,
            "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "global_step": self.global_step,
        }

    @torch.inference_mode()
    def evaluate_dataset(
        self,
        val_dataset: CSRSupervisedDataset | BalancedCSRDataset,
        *,
        max_batches: int | None = None,
    ) -> dict[str, Any]:
        """Evaluate model on a CSR shard dataset in float32 (no AMP noise)."""
        self.model.eval()
        want_belief = self._raw_model.belief_head is not None

        total_steps = 0
        total_mc_steps = 0
        all_top1_hits = 0
        mc_top1_hits = 0
        mc_nll_sum = 0.0
        belief_kl_sum = 0.0
        belief_bce_sum = 0.0
        v_pub_mse_sum = 0.0
        v_true_list: list[Tensor] = []
        v_pred_list: list[Tensor] = []
        conf_list: list[np.ndarray] = []
        corr_list: list[np.ndarray] = []

        batches_run = 0
        for batch in val_dataset.iter_action_budget_batches(
            max_action_tokens=self.config.max_action_tokens,
            max_steps=self.config.max_steps_per_batch,
            shuffle=False,
            device=self.device,
        ):
            if max_batches is not None and batches_run >= max_batches:
                break
            batches_run += 1
            batch = self._move_batch(batch)
            out = self.model.forward_public(
                batch.state_feats,
                batch.history,
                batch.flat_actions,
                batch.offsets,
                return_belief=want_belief,
                detach_v_pub=True,
            )
            logits_f = out.flat_logits.float()
            offsets = batch.offsets
            lengths = offsets[1:] - offsets[:-1]
            decision_mask = lengths > 1
            b_steps = int(lengths.shape[0])
            b_mc = int(decision_mask.sum().item())

            log_probs = segment_log_softmax(logits_f, offsets)
            probs = segment_softmax(logits_f, offsets)
            pred_local = segment_argmax(logits_f, offsets)
            chosen_logp = segment_gather_chosen(
                log_probs, offsets, batch.target_local_idx, check_bounds=False
            )
            top1_conf = segment_gather_chosen(probs, offsets, pred_local, check_bounds=False)
            is_correct = pred_local == batch.target_local_idx

            total_steps += b_steps
            total_mc_steps += b_mc
            all_top1_hits += int(is_correct.sum().item())
            if b_mc > 0:
                mc_top1_hits += int((is_correct & decision_mask).sum().item())
                mc_nll_sum += float((-chosen_logp[decision_mask]).sum().item())
                conf_list.append(top1_conf[decision_mask].cpu().numpy())
                corr_list.append(is_correct[decision_mask].float().cpu().numpy())

            v_pred_f = out.v_pub.float()
            v_true_f = batch.returns.float()
            v_pub_mse_sum += float(((v_pred_f - v_true_f).square().sum()).item())
            v_true_list.append(v_true_f.cpu())
            v_pred_list.append(v_pred_f.cpu())

            if want_belief and out.belief_dist_logits is not None and out.belief_bomb_logits is not None:
                _, b_metrics = compute_belief_loss(
                    out.belief_dist_logits,
                    out.belief_bomb_logits,
                    batch.belief_dist,
                    batch.belief_mask,
                    batch.belief_bombs,
                    dist_weight=self.config.belief_dist_weight,
                    bomb_weight=self.config.belief_bomb_weight,
                )
                belief_kl_sum += float(b_metrics["kl_loss"].item()) * b_steps
                belief_bce_sum += float(b_metrics["bce_loss"].item()) * b_steps

        v_pub_ev = (
            _compute_explained_variance(torch.cat(v_true_list), torch.cat(v_pred_list))
            if v_true_list
            else 0.0
        )
        ece_15bin = (
            compute_ece_15bin(np.concatenate(conf_list), np.concatenate(corr_list))
            if conf_list
            else 0.0
        )
        return {
            "num_steps": int(total_steps),
            "multi_choice_steps": int(total_mc_steps),
            "all_top1_acc": float(all_top1_hits / max(1, total_steps)),
            "multi_choice_top1_acc": float(mc_top1_hits / max(1, total_mc_steps)),
            "multi_choice_nll": float(mc_nll_sum / max(1, total_mc_steps)),
            "ece_15bin": float(ece_15bin),
            "belief_kl": float(belief_kl_sum / max(1, total_steps)),
            "belief_bce": float(belief_bce_sum / max(1, total_steps)),
            "v_pub_mse": float(v_pub_mse_sum / max(1, total_steps)),
            "v_pub_ev": float(v_pub_ev),
        }

    def _estimate_steps_per_epoch(
        self,
        train_dataset: CSRSupervisedDataset | BalancedCSRDataset,
        max_batches_per_epoch: int | None,
    ) -> int:
        if max_batches_per_epoch is not None:
            return max(1, int(max_batches_per_epoch))
        if isinstance(train_dataset, CSRSupervisedDataset):
            by_tok = math.ceil(
                max(1, train_dataset.total_action_tokens) / float(self.config.max_action_tokens)
            )
            by_step = math.ceil(
                max(1, len(train_dataset)) / float(self.config.max_steps_per_batch)
            )
            return max(1, by_tok, by_step)
        # BalancedCSRDataset: approximate conservatively using ~32 avg tokens/step.
        est_tok = max(1, len(train_dataset) * 32)
        by_tok = math.ceil(est_tok / float(self.config.max_action_tokens))
        by_step = math.ceil(max(1, len(train_dataset)) / float(self.config.max_steps_per_batch))
        return max(1, by_tok, by_step)

    def fit(
        self,
        train_dataset: CSRSupervisedDataset | BalancedCSRDataset,
        val_dataset: CSRSupervisedDataset | BalancedCSRDataset | None = None,
        *,
        ckpt_manager: AtomicCheckpointManager | None = None,
        resume: bool = False,
        max_batches_per_epoch: int | None = None,
        max_val_batches: int | None = None,
        run_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Train across epochs with cosine LR, validation NLL early stopping, and atomic checkpoints."""
        est_batches = self._estimate_steps_per_epoch(train_dataset, max_batches_per_epoch)
        total_opt_steps = max(1, est_batches * int(self.config.epochs))
        warmup_steps = int(round(total_opt_steps * float(self.config.warmup_ratio)))
        self.scheduler = _build_cosine_warmup_scheduler(
            self.optimizer,
            total_steps=total_opt_steps,
            warmup_steps=warmup_steps,
            min_lr_ratio=self.config.min_lr_ratio,
        )

        start_epoch = 0
        best_val_nll: float | None = None
        best_epoch: int | None = None
        epochs_no_improve = 0
        history: list[dict[str, Any]] = []
        best_saved_this_run = False
        resumed_from_ckpt = False
        run_meta_dict = dict(run_metadata) if run_metadata is not None else None

        if not resume and ckpt_manager is not None:
            # Fresh run MUST NOT inherit stale best_score / best_step from a prior run in the same dir.
            ckpt_manager.best_score = None
            ckpt_manager.best_step = None

        if resume and ckpt_manager is not None:
            try:
                loaded = ckpt_manager.load_latest(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    restore_rng=True,
                    strict=True,
                    map_location=self.device,
                    fallback_to_remote=True,
                )
                _normalize_optimizer_state_devices(self.optimizer)
                extra = loaded.get("extra_state") or {}
                if run_meta_dict is not None:
                    saved_rm = extra.get("run_metadata")
                    for k, expected_v in run_meta_dict.items():
                        actual_v = (
                            saved_rm.get(k)
                            if isinstance(saved_rm, Mapping) and k in saved_rm
                            else extra.get(k)
                        )
                        if actual_v != expected_v:
                            raise ValueError(
                                f"Refusing to resume trainer checkpoint with mismatched run_metadata[{k!r}]: "
                                f"checkpoint has {actual_v!r}, current run expects {expected_v!r}. "
                                f"Do not mix --smoke and full --resume runs in the same work_dir/drive_dir."
                            )
                if self._use_grad_scaler and extra.get("scaler_state_dict") is not None:
                    self.scaler.load_state_dict(extra["scaler_state_dict"])
                resumed_from_ckpt = True
                start_epoch = int(extra.get("next_epoch", 0))
                self.global_step = int(loaded.get("step", 0))
                self.skipped_non_finite_steps = int(extra.get("skipped_non_finite_steps", 0))
                best_val_nll = (
                    None
                    if extra.get("best_val_nll") is None
                    else float(extra["best_val_nll"])
                )
                best_epoch = (
                    None if extra.get("best_epoch") is None else int(extra["best_epoch"])
                )
                epochs_no_improve = int(extra.get("epochs_no_improve", 0))
                history = list(extra.get("history") or [])
            except FileNotFoundError:
                pass

        stopped_early = False
        if epochs_no_improve >= int(self.config.early_stop_patience):
            # Disconnected after early-stopping epoch: do NOT run an extra wasted epoch on resume.
            stopped_early = True
        else:
            for epoch in range(start_epoch, int(self.config.epochs)):
                train_metrics = self.train_epoch(
                    train_dataset,
                    epoch_seed=int(self.config.seed) + epoch * 1009,
                    max_batches=max_batches_per_epoch,
                )

                val_metrics = (
                    self.evaluate_dataset(val_dataset, max_batches=max_val_batches)
                    if val_dataset is not None
                    else None
                )
                monitor_nll = (
                    float(val_metrics["multi_choice_nll"])
                    if val_metrics is not None
                    else float(train_metrics["multi_choice_nll"])
                )

                improved = False
                if math.isfinite(monitor_nll):
                    if best_val_nll is None or (
                        monitor_nll < best_val_nll - float(self.config.min_delta)
                    ):
                        improved = True
                        best_val_nll = monitor_nll
                        best_epoch = epoch
                        epochs_no_improve = 0
                    else:
                        epochs_no_improve += 1

                if ckpt_manager is not None and math.isfinite(monitor_nll):
                    # AtomicCheckpointManager maximizes eval_score -> pass -monitor_nll.
                    best_extra: dict[str, Any] = {
                        "epoch": epoch,
                        "monitor_nll": monitor_nll,
                        "config": self.config.to_dict(),
                    }
                    if run_meta_dict is not None:
                        best_extra["run_metadata"] = dict(run_meta_dict)
                        if "smoke" in run_meta_dict:
                            best_extra["smoke"] = bool(run_meta_dict["smoke"])
                    saved_best = ckpt_manager.maybe_save_best(
                        step=self.global_step,
                        eval_score=-monitor_nll,
                        model=self.model,
                        metrics=val_metrics if val_metrics is not None else train_metrics,
                        extra_metadata=best_extra,
                    )
                    if saved_best:
                        best_saved_this_run = True

                epoch_record = {
                    "epoch": epoch,
                    "train": train_metrics,
                    "val": val_metrics,
                    "monitor_nll": monitor_nll,
                    "improved": improved,
                }
                history.append(epoch_record)

                if ckpt_manager is not None:
                    latest_extra: dict[str, Any] = {
                        "next_epoch": epoch + 1,
                        "best_val_nll": best_val_nll,
                        "best_epoch": best_epoch,
                        "epochs_no_improve": epochs_no_improve,
                        "skipped_non_finite_steps": self.skipped_non_finite_steps,
                        "history": history,
                        "scaler_state_dict": (
                            self.scaler.state_dict() if self._use_grad_scaler else None
                        ),
                    }
                    if run_meta_dict is not None:
                        latest_extra["run_metadata"] = dict(run_meta_dict)
                        if "smoke" in run_meta_dict:
                            latest_extra["smoke"] = bool(run_meta_dict["smoke"])
                    ckpt_manager.save_latest(
                        step=self.global_step,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        extra_state=latest_extra,
                    )

                if epochs_no_improve >= int(self.config.early_stop_patience):
                    stopped_early = True
                    break

        # Restore protected best weights ONLY if this run saved a best checkpoint OR resumed a valid run.
        # Prevents resume=False from ever silently reloading a stale best_model.pt from an earlier run!
        if ckpt_manager is not None and (best_saved_this_run or (resume and resumed_from_ckpt)):
            try:
                ckpt_manager.load_best_weights(
                    self.model,
                    strict=True,
                    map_location=self.device,
                    fallback_to_remote=True,
                )
            except FileNotFoundError:
                pass

        return {
            "epochs_completed": len(history),
            "global_step": self.global_step,
            "skipped_non_finite_steps": self.skipped_non_finite_steps,
            "best_val_nll": best_val_nll,
            "best_epoch": best_epoch,
            "stopped_early": stopped_early,
            "history": history,
        }


# ---------------------------------------------------------------------------
# Exact 1D Convex Platt Temperature Calibration & Policy-Head Weight Baking
# ---------------------------------------------------------------------------


def solve_platt_temperature_from_logits(
    flat_logits: Tensor,
    offsets: Tensor,
    targets: Tensor,
    *,
    t_min: float = 0.3,
    t_max: float = 3.0,
) -> dict[str, Any]:
    """Solve exact 1D convex Platt temperature ``T* in [t_min, t_max]`` in pure PyTorch float64.

    Optimizes over inverse temperature ``beta = 1 / T in [1 / t_max, 1 / t_min]`` where the
    segmented multi-choice cross-entropy ``L(beta)`` is strictly convex:
      - ``L'(beta) = mean_t (E_{p_t}[z_t] - z_{t, y_t})``
      - ``L''(beta) = mean_t Var_{p_t}(z_t) >= 0``
    Uses 48 golden-section iterations followed by damped Newton-Raphson refinement (zero scipy).
    """
    if not (math.isfinite(t_min) and math.isfinite(t_max) and 0.0 < t_min < t_max):
        raise ValueError(f"Require finite 0 < t_min < t_max, got t_min={t_min}, t_max={t_max}")

    z = flat_logits.detach().to(device="cpu", dtype=torch.float64)
    off = offsets.detach().to(device="cpu", dtype=torch.int64)
    tgt = targets.detach().to(device="cpu", dtype=torch.int64)

    lengths = off[1:] - off[:-1]
    num_segments = int(lengths.shape[0])
    if num_segments == 0 or z.numel() == 0:
        return {
            "temperature": 1.0,
            "inv_temperature": 1.0,
            "nll_before": 0.0,
            "nll_after": 0.0,
            "nll_delta": 0.0,
            "ece_before": 0.0,
            "ece_after": 0.0,
            "num_multi_choice_turns": 0,
            "t_min": float(t_min),
            "t_max": float(t_max),
        }

    # Filter strictly to multi-choice segments (N_t > 1) if any singletons slipped in.
    if bool((lengths <= 1).any().item()):
        keep_mask = lengths > 1
        if not bool(keep_mask.any().item()):
            return {
                "temperature": 1.0,
                "inv_temperature": 1.0,
                "nll_before": 0.0,
                "nll_after": 0.0,
                "nll_delta": 0.0,
                "ece_before": 0.0,
                "ece_after": 0.0,
                "num_multi_choice_turns": 0,
                "t_min": float(t_min),
                "t_max": float(t_max),
            }
        keep_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)
        new_lens = lengths[keep_idx]
        new_off = torch.zeros(int(keep_idx.shape[0]) + 1, dtype=torch.int64)
        torch.cumsum(new_lens, dim=0, out=new_off[1:])
        total_tok = int(new_off[-1].item())
        starts = off[:-1][keep_idx]
        gather_idx = torch.repeat_interleave(starts, new_lens) + (
            torch.arange(total_tok, dtype=torch.int64)
            - torch.repeat_interleave(new_off[:-1], new_lens)
        )
        z = z[gather_idx]
        off = new_off
        tgt = tgt[keep_idx]
        lengths = new_lens
        num_segments = int(lengths.shape[0])

    total_n = int(z.shape[0])
    seg_ids, _ = offsets_to_seg_ids(off, total_n=total_n)
    z_tgt = segment_gather_chosen(z, off, tgt, check_bounds=True)

    def _nll(beta: float) -> float:
        scaled = z * beta
        lp = segment_log_softmax(scaled, off)
        chosen_lp = segment_gather_chosen(lp, off, tgt, check_bounds=False)
        return float((-chosen_lp).mean().item())

    def _nll_grad_hess(beta: float) -> tuple[float, float, float]:
        scaled = z * beta
        lp = segment_log_softmax(scaled, off)
        chosen_lp = segment_gather_chosen(lp, off, tgt, check_bounds=False)
        nll = float((-chosen_lp).mean().item())
        probs = torch.exp(lp)
        mean_z = segment_sum(probs * z, seg_ids, num_segments)
        mean_z2 = segment_sum(probs * (z * z), seg_ids, num_segments)
        grad = float((mean_z - z_tgt).mean().item())
        hess = float((mean_z2 - mean_z * mean_z).clamp(min=0.0).mean().item())
        return nll, grad, hess

    def _ece_at(beta: float) -> float:
        scaled = z * beta
        probs = segment_softmax(scaled, off)
        pred_local = segment_argmax(scaled, off)
        top1_conf = segment_gather_chosen(probs, off, pred_local, check_bounds=False)
        correct = (pred_local == tgt).to(dtype=torch.float64)
        return compute_ece_15bin(top1_conf, correct)

    beta_lo = 1.0 / float(t_max)
    beta_hi = 1.0 / float(t_min)
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0  # ~0.6180339887

    a, b = beta_lo, beta_hi
    c = b - inv_phi * (b - a)
    d = a + inv_phi * (b - a)
    fc = _nll(c)
    fd = _nll(d)

    for _ in range(48):
        if fc <= fd:
            b = d
            d = c
            fd = fc
            c = b - inv_phi * (b - a)
            fc = _nll(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + inv_phi * (b - a)
            fd = _nll(d)

    # Check interior optimum + boundary points + beta=1.0 (if inside interval).
    cand_betas = [0.5 * (a + b), beta_lo, beta_hi]
    if beta_lo <= 1.0 <= beta_hi:
        cand_betas.append(1.0)
    best_beta = min(cand_betas, key=_nll)
    best_nll = _nll(best_beta)

    # Damped Newton-Raphson polishing inside [beta_lo, beta_hi].
    for _ in range(15):
        cur_nll, grad, hess = _nll_grad_hess(best_beta)
        if abs(grad) < 1e-12 or hess <= 1e-14:
            break
        raw_step = grad / hess
        step_scale = 1.0
        accepted = False
        while step_scale >= 1e-4:
            cand = min(beta_hi, max(beta_lo, best_beta - step_scale * raw_step))
            cand_nll = _nll(cand)
            if cand_nll < cur_nll - 1e-15:
                best_beta = cand
                best_nll = cand_nll
                accepted = True
                break
            step_scale *= 0.5
        if not accepted:
            break

    t_star = min(float(t_max), max(float(t_min), 1.0 / best_beta))
    best_beta = 1.0 / t_star
    nll_before = _nll(1.0)
    nll_after = _nll(best_beta)
    ece_before = _ece_at(1.0)
    ece_after = _ece_at(best_beta)

    return {
        "temperature": float(t_star),
        "inv_temperature": float(best_beta),
        "nll_before": float(nll_before),
        "nll_after": float(nll_after),
        "nll_delta": float(nll_after - nll_before),
        "ece_before": float(ece_before),
        "ece_after": float(ece_after),
        "num_multi_choice_turns": int(num_segments),
        "t_min": float(t_min),
        "t_max": float(t_max),
    }


@torch.inference_mode()
def calibrate_temperature_platt(
    model: DanKSv4Net,
    val_dataset: CSRSupervisedDataset | BalancedCSRDataset,
    *,
    device: str | torch.device = "cpu",
    max_action_tokens: int = 32768,
    max_steps: int = 512,
    t_min: float = 0.3,
    t_max: float = 3.0,
) -> dict[str, Any]:
    """Collect raw multi-choice validation logits in one pass and solve exact Platt ``T*``."""
    target_device = torch.device(device)
    model.to(target_device)
    model.eval()

    logit_chunks: list[Tensor] = []
    len_chunks: list[Tensor] = []
    tgt_chunks: list[Tensor] = []

    for batch in val_dataset.iter_action_budget_batches(
        max_action_tokens=max_action_tokens,
        max_steps=max_steps,
        shuffle=False,
        device=target_device,
    ):
        out = model.forward_public(
            batch.state_feats,
            batch.history,
            batch.flat_actions,
            batch.offsets,
            return_belief=False,
            detach_v_pub=True,
        )
        logits_f = out.flat_logits.float()
        lengths = batch.offsets[1:] - batch.offsets[:-1]
        mc_mask = lengths > 1
        if not bool(mc_mask.any().item()):
            continue

        mc_idx = torch.nonzero(mc_mask, as_tuple=False).squeeze(-1)
        mc_lens = lengths[mc_idx]
        starts = batch.offsets[:-1][mc_idx]
        mc_off = torch.zeros(int(mc_idx.shape[0]) + 1, dtype=torch.int64, device=target_device)
        torch.cumsum(mc_lens, dim=0, out=mc_off[1:])
        total_tok = int(mc_off[-1].item())
        gather_idx = torch.repeat_interleave(starts, mc_lens) + (
            torch.arange(total_tok, dtype=torch.int64, device=target_device)
            - torch.repeat_interleave(mc_off[:-1], mc_lens)
        )
        logit_chunks.append(logits_f[gather_idx].cpu().to(dtype=torch.float64))
        len_chunks.append(mc_lens.cpu())
        tgt_chunks.append(batch.target_local_idx[mc_idx].cpu())

    if not logit_chunks:
        return solve_platt_temperature_from_logits(
            torch.empty((0,), dtype=torch.float64),
            torch.zeros((1,), dtype=torch.int64),
            torch.empty((0,), dtype=torch.int64),
            t_min=t_min,
            t_max=t_max,
        )

    all_logits = torch.cat(logit_chunks, dim=0)
    all_lens = torch.cat(len_chunks, dim=0)
    all_targets = torch.cat(tgt_chunks, dim=0)
    all_offsets = torch.zeros(int(all_lens.shape[0]) + 1, dtype=torch.int64)
    torch.cumsum(all_lens, dim=0, out=all_offsets[1:])
    return solve_platt_temperature_from_logits(
        all_logits,
        all_offsets,
        all_targets,
        t_min=t_min,
        t_max=t_max,
    )


def bake_temperature_into_policy_head(
    model: DanKSv4Net,
    temperature: float,
) -> dict[str, float]:
    """Divide ``model.policy_head.out.weight`` and ``.bias`` by ``temperature`` in-place.

    Because ``policy_head.out`` is the final linear projection ``z = W x + b``, dividing
    both ``W`` and ``b`` by ``T*`` yields exact ``z / T*`` logits at zero runtime cost.
    """
    temp_f = float(temperature)
    if not (math.isfinite(temp_f) and temp_f > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    raw_model = _eager_module(model)
    out_layer = raw_model.policy_head.out
    with torch.no_grad():
        out_layer.weight.div_(temp_f)
        if out_layer.bias is not None:
            out_layer.bias.div_(temp_f)
    return {"temperature_baked": temp_f}


# ---------------------------------------------------------------------------
# Shared Public Evaluators: Blind Dual-Metric Evaluator & 9-Case Canary
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_blind_dataset(
    model: DanKSv4Net,
    jsonl_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    max_games: int | None = None,
    seat_filter: str = "human_seats",
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Evaluate ``model`` on a locked blind dataset (e.g. ``blind_47`` / ``blind_100``).

    STRICTLY evaluation-only (uses ``iter_canonical_games(..., allow_blind=True)``),
    evaluates 100% of legal canonical actions (ZERO Top-K truncation), and returns a
    JSON-serializable dict with dual accuracy/NLL metrics, 15-bin ECE, and behavioral
    alignment statistics (core of the 5D Turing Scorecard).
    """
    if seat_filter not in VALID_SEAT_FILTERS:
        raise ValueError(
            f"Invalid seat_filter={seat_filter!r}; expected one of {sorted(VALID_SEAT_FILTERS)}"
        )
    temp_f = float(temperature)
    if not (math.isfinite(temp_f) and temp_f > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")

    target_device = torch.device(device)
    model.to(target_device)
    model.eval()

    c2i = CARD_TO_IDX

    games_eval = 0
    canonical_miss_count = 0
    total_turns = 0
    mc_turns = 0
    mc_non_pass_turns = 0
    follow_turns = 0
    mc_follow_turns = 0
    free_lead_turns = 0

    all_top1_hits = 0
    mc_top1_hits = 0
    mc_non_pass_hits = 0
    pass_play_hits = 0
    mc_pass_play_hits = 0
    mc_nll_sum = 0.0

    mc_conf_list: list[float] = []
    mc_corr_list: list[float] = []

    # Behavioral alignment counters (human ground truth vs model greedy choice)
    human_pass_follow = 0
    model_pass_follow = 0
    human_bomb_cnt = 0
    model_bomb_cnt = 0
    human_sf_cnt = 0
    model_sf_cnt = 0
    human_lead_counts: dict[str, int] = {k: 0 for k in LEAD_KIND_BUCKETS}
    model_lead_counts: dict[str, int] = {k: 0 for k in LEAD_KIND_BUCKETS}

    for game in iter_canonical_games(
        jsonl_path,
        allow_blind=True,
        manifest_path=manifest_path,
    ):
        if max_games is not None and games_eval >= max_games:
            break
        games_eval += 1

        lvl = str(game["level"])
        wild_lbl = f"H{lvl}"
        kept_seats = resolve_kept_seats(game, seat_filter)
        hands: list[list[str]] = [list(h) for h in game["initial_hands"]]
        played_by_abs = np.zeros((4, CARD_DIM), dtype=np.float32)
        rem_counts: list[int] = [27, 27, 27, 27]
        history_events: list[dict[str, Any]] = []

        last_play_eng: list[Any] | None = None
        last_kind_canon: str | None = None
        last_rank_canon: str | None = None
        last_cards_canon: list[str] | None = None
        last_size: int = 0
        last_player_abs: int | None = None

        # Collect kept turns for this game, then score all multi-choice turns in 1 CSR forward pass.
        g_states: list[np.ndarray] = []
        g_hists: list[np.ndarray] = []
        g_acts: list[np.ndarray] = []
        g_lens: list[int] = []
        g_meta: list[dict[str, Any]] = []

        for act in game["actions"]:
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

                    if n_actions == 1:
                        # Forced singleton turn: deterministic choice == 0, skip NN forward.
                        total_turns += 1
                        all_top1_hits += 1
                        chosen_kind = canon_actions[0].kind
                        if not is_free_lead:
                            follow_turns += 1
                            if (chosen_kind == "PASS") == act_is_pass:
                                pass_play_hits += 1
                            if act_is_pass:
                                human_pass_follow += 1
                            if chosen_kind == "PASS":
                                model_pass_follow += 1
                        else:
                            free_lead_turns += 1
                            human_lead_counts[_lead_bucket(cname)] += 1
                            model_lead_counts[_lead_bucket(chosen_kind)] += 1
                        if cname in BOMB_KINDS:
                            human_bomb_cnt += 1
                        if chosen_kind in BOMB_KINDS:
                            model_bomb_cnt += 1
                        if cname == "StraightFlush":
                            human_sf_cnt += 1
                        if chosen_kind == "StraightFlush":
                            model_sf_cnt += 1
                    else:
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
                        )
                        act_mat = encode_actions_vectorized(
                            hands[p],
                            lvl,
                            canon_actions,
                            pub_counts_rel,
                            None if is_free_lead else last_kind_canon,
                        )
                        g_states.append(state_vec)
                        g_hists.append(hist_mat)
                        g_acts.append(act_mat)
                        g_lens.append(n_actions)
                        g_meta.append(
                            {
                                "target_idx": int(target_idx),
                                "is_free_lead": is_free_lead,
                                "human_kind": cname,
                                "action_kinds": [ca.kind for ca in canon_actions],
                            }
                        )

            # Advance game state
            if act_is_pass:
                history_events.append(
                    {
                        "player": p,
                        "kind": "PASS",
                        "rank": "PASS",
                        "cards": [],
                        "size": 0,
                        "is_free_lead": False,
                    }
                )
            else:
                for c in cards:
                    hands[p].remove(c)
                    c_idx = c2i.get(c)
                    if c_idx is None:
                        c_idx = c2i[normalize_card(c)]
                    played_by_abs[p, c_idx] += 1.0
                rem_counts[p] -= len(cards)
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
                    }
                )

        # Score all multi-choice turns of this game in one contiguous CSR forward pass.
        if g_states:
            s_t = torch.from_numpy(np.ascontiguousarray(np.stack(g_states, axis=0), dtype=np.float32)).to(target_device)
            h_t = torch.from_numpy(np.ascontiguousarray(np.stack(g_hists, axis=0), dtype=np.float32)).to(target_device)
            a_t = torch.from_numpy(np.ascontiguousarray(np.concatenate(g_acts, axis=0), dtype=np.float32)).to(target_device)
            lens_np = np.asarray(g_lens, dtype=np.int64)
            off_np = np.empty(len(g_lens) + 1, dtype=np.int64)
            off_np[0] = 0
            np.cumsum(lens_np, out=off_np[1:])
            off_t = torch.from_numpy(off_np).to(target_device)
            tgt_t = torch.tensor(
                [m["target_idx"] for m in g_meta], dtype=torch.int64, device=target_device
            )

            out = model.forward_public(s_t, h_t, a_t, off_t, return_belief=False, detach_v_pub=True)
            logits_f = out.flat_logits.float()
            if temp_f != 1.0:
                logits_f = logits_f / temp_f
            log_probs = segment_log_softmax(logits_f, off_t)
            probs = segment_softmax(logits_f, off_t)
            pred_local = segment_argmax(logits_f, off_t)
            chosen_logp = segment_gather_chosen(log_probs, off_t, tgt_t, check_bounds=False)
            top1_conf = segment_gather_chosen(probs, off_t, pred_local, check_bounds=False)

            pred_list = pred_local.cpu().tolist()
            nll_list = (-chosen_logp).cpu().tolist()
            conf_list_g = top1_conf.cpu().tolist()

            for m, pred_i, step_nll, step_conf in zip(g_meta, pred_list, nll_list, conf_list_g):
                target_i = m["target_idx"]
                is_fl = m["is_free_lead"]
                h_kind = m["human_kind"]
                m_kind = m["action_kinds"][pred_i]
                hit = pred_i == target_i

                total_turns += 1
                mc_turns += 1
                if hit:
                    all_top1_hits += 1
                    mc_top1_hits += 1
                if h_kind != "PASS":
                    mc_non_pass_turns += 1
                    if hit:
                        mc_non_pass_hits += 1

                mc_nll_sum += float(step_nll)
                mc_conf_list.append(float(step_conf))
                mc_corr_list.append(1.0 if hit else 0.0)

                if not is_fl:
                    follow_turns += 1
                    mc_follow_turns += 1
                    h_is_pass = h_kind == "PASS"
                    m_is_pass = m_kind == "PASS"
                    if h_is_pass == m_is_pass:
                        pass_play_hits += 1
                        mc_pass_play_hits += 1
                    if h_is_pass:
                        human_pass_follow += 1
                    if m_is_pass:
                        model_pass_follow += 1
                else:
                    free_lead_turns += 1
                    human_lead_counts[_lead_bucket(h_kind)] += 1
                    model_lead_counts[_lead_bucket(m_kind)] += 1

                if h_kind in BOMB_KINDS:
                    human_bomb_cnt += 1
                if m_kind in BOMB_KINDS:
                    model_bomb_cnt += 1
                if h_kind == "StraightFlush":
                    human_sf_cnt += 1
                if m_kind == "StraightFlush":
                    model_sf_cnt += 1

    if canonical_miss_count != 0:
        raise RuntimeError(
            f"Canonical action matching failed on {canonical_miss_count} turn(s) during blind evaluation of {jsonl_path}"
        )

    ece_15bin = (
        compute_ece_15bin(
            np.asarray(mc_conf_list, dtype=np.float64),
            np.asarray(mc_corr_list, dtype=np.float64),
        )
        if mc_conf_list
        else 0.0
    )

    denom_t = max(1, total_turns)
    denom_f = max(1, follow_turns)
    denom_fl = max(1, free_lead_turns)

    h_pass_rate = human_pass_follow / denom_f
    m_pass_rate = model_pass_follow / denom_f
    h_bomb_rate = human_bomb_cnt / denom_t
    m_bomb_rate = model_bomb_cnt / denom_t
    h_sf_rate = human_sf_cnt / denom_t
    m_sf_rate = model_sf_cnt / denom_t
    h_lead_dist = {k: float(human_lead_counts[k] / denom_fl) for k in LEAD_KIND_BUCKETS}
    m_lead_dist = {k: float(model_lead_counts[k] / denom_fl) for k in LEAD_KIND_BUCKETS}

    pass_abs_diff = abs(m_pass_rate - h_pass_rate)
    bomb_abs_diff = abs(m_bomb_rate - h_bomb_rate)
    sf_abs_diff = abs(m_sf_rate - h_sf_rate)
    lead_kind_l1 = float(sum(abs(m_lead_dist[k] - h_lead_dist[k]) for k in LEAD_KIND_BUCKETS))
    lead_kind_tv = 0.5 * lead_kind_l1
    behavioral_l1 = float(pass_abs_diff + bomb_abs_diff + sf_abs_diff + lead_kind_tv)

    return {
        "dataset_path": str(jsonl_path),
        "seat_filter": seat_filter,
        "temperature": temp_f,
        "games": int(games_eval),
        "canonical_miss_count": int(canonical_miss_count),
        "total_turns": int(total_turns),
        "multi_choice_turns": int(mc_turns),
        "multi_choice_non_pass_turns": int(mc_non_pass_turns),
        "follow_turns": int(follow_turns),
        "multi_choice_follow_turns": int(mc_follow_turns),
        "free_lead_turns": int(free_lead_turns),
        "all_top1_acc": float(all_top1_hits / denom_t),
        "multi_choice_top1_acc": float(mc_top1_hits / max(1, mc_turns)),
        "multi_choice_non_pass_top1_acc": float(
            mc_non_pass_hits / max(1, mc_non_pass_turns)
        ),
        "pass_play_acc": float(pass_play_hits / denom_f),
        "multi_choice_pass_play_acc": float(
            mc_pass_play_hits / max(1, mc_follow_turns)
        ),
        "multi_choice_nll": float(mc_nll_sum / max(1, mc_turns)),
        "ece_15bin": float(ece_15bin),
        "behavioral_alignment": {
            "human": {
                "pass_rate": float(h_pass_rate),
                "pass_rate_all_turns": float(human_pass_follow / denom_t),
                "bomb_rate": float(h_bomb_rate),
                "sf_rate": float(h_sf_rate),
                "lead_kind_dist": h_lead_dist,
            },
            "model": {
                "pass_rate": float(m_pass_rate),
                "pass_rate_all_turns": float(model_pass_follow / denom_t),
                "bomb_rate": float(m_bomb_rate),
                "sf_rate": float(m_sf_rate),
                "lead_kind_dist": m_lead_dist,
            },
            "pass_rate_abs_diff": float(pass_abs_diff),
            "bomb_rate_abs_diff": float(bomb_abs_diff),
            "sf_rate_abs_diff": float(sf_abs_diff),
            "lead_kind_l1": float(lead_kind_l1),
            "lead_kind_tv": float(lead_kind_tv),
            "l1_distance": float(behavioral_l1),
        },
    }


def _reconstruct_canary_state(
    case: Mapping[str, Any],
) -> tuple[np.ndarray, list[str] | None]:
    """Reconstruct exact ``played_by_rel_seat [4, 54]`` and ``current_cards`` from a canary case.

    Explicitly enforces complete two-deck 108-card conservation:
      - multiset of history-played cards == ``case["played_cards"]``
      - per-rel-seat ``played_count[rel] + public_counts[rel] == 27``
      - ``my_hand_54 + played_total_54 <= 2`` elementwise
      - ``sum(unseen_54) == sum(public_counts[1:])`` and total == 108.
    """
    case_id = str(case["case_id"])
    my_seat = int(case["danks_seat"])
    hand_cards = [normalize_card(c) for c in case["hand_cards"]]
    pub_counts = [int(x) for x in case["public_counts"]]
    is_free_lead = bool(case["is_free_lead"])
    history = list(case["history"])
    played_cards_ref = [normalize_card(c) for c in case["played_cards"]]

    played_by_rel = np.zeros((4, CARD_DIM), dtype=np.float32)
    hist_played_flat: list[str] = []
    last_play_ev: Mapping[str, Any] | None = None

    for ev in history:
        k = normalize_kind(ev.get("kind"))
        if k == "PASS":
            continue
        ev_seat = int(ev["pos"])
        rel = (ev_seat - my_seat) % 4
        ev_cards = [normalize_card(c) for c in (ev.get("cards") or ())]
        for c in ev_cards:
            played_by_rel[rel, CARD_TO_IDX[c]] += 1.0
        hist_played_flat.extend(ev_cards)
        last_play_ev = ev

    if Counter(hist_played_flat) != Counter(played_cards_ref):
        raise ValueError(
            f"Canary {case_id} played_cards mismatch between history ({len(hist_played_flat)}) "
            f"and snapshot ({len(played_cards_ref)})"
        )
    for rel in range(4):
        seat_total = int(round(float(played_by_rel[rel].sum()))) + pub_counts[rel]
        if seat_total != 27:
            raise ValueError(
                f"Canary {case_id} rel_seat={rel} failed 27-card conservation: "
                f"played={int(played_by_rel[rel].sum())}, rem={pub_counts[rel]}"
            )

    my_hand_54 = cards_to_count_vec(hand_cards, dtype=np.float32)
    if int(round(float(my_hand_54.sum()))) != pub_counts[0]:
        raise ValueError(
            f"Canary {case_id} hand length {int(my_hand_54.sum())} != public_counts[0]={pub_counts[0]}"
        )
    total_played_54 = played_by_rel.sum(axis=0)
    unseen_54 = 2.0 - my_hand_54 - total_played_54
    if float(unseen_54.min()) < -1e-5 or float(unseen_54.max()) > 2.0 + 1e-5:
        raise ValueError(
            f"Canary {case_id} violated double-deck unseen conservation: "
            f"min={float(unseen_54.min()):.3f}, max={float(unseen_54.max()):.3f}"
        )
    unseen_sum = int(round(float(unseen_54.sum())))
    expected_unseen = sum(pub_counts[1:])
    if unseen_sum != expected_unseen:
        raise ValueError(
            f"Canary {case_id} unseen total {unseen_sum} != sum(public_counts[1:])={expected_unseen}"
        )
    if int(round(float(my_hand_54.sum() + total_played_54.sum()))) + unseen_sum != 108:
        raise ValueError(f"Canary {case_id} total cards != 108")

    current_cards: list[str] | None = None
    if not is_free_lead:
        if last_play_ev is None:
            raise ValueError(f"Canary {case_id} non-free-lead turn missing prior play in history")
        current_cards = [normalize_card(c) for c in (last_play_ev.get("cards") or ())]
        if len(current_cards) != int(case["current_size"]):
            raise ValueError(
                f"Canary {case_id} last_play card count {len(current_cards)} != current_size={case['current_size']}"
            )
    return played_by_rel, current_cards


@torch.inference_mode()
def evaluate_canary_9(
    model: DanKSv4Net,
    canary_path: str | Path = DEFAULT_CANARY_PATH,
    *,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Run ``model`` greedily (``temperature=0.0``) on all 9 frozen real-game canary turns."""
    target_device = torch.device(device)
    model.to(target_device)
    model.eval()

    cases = load_canary_9_fixture(canary_path)
    case_results: list[dict[str, Any]] = []
    passed_count = 0

    for case in cases:
        played_by_rel, current_cards = _reconstruct_canary_state(case)

        my_seat = int(case["danks_seat"])
        lvl = str(case["level_label"])
        hand_cards = list(case["hand_cards"])
        pub_counts = [int(x) for x in case["public_counts"]]
        is_free_lead = bool(case["is_free_lead"])
        history = list(case["history"])

        canon_actions = deduplicate_legal_actions(hand_cards, lvl, case["legal_actions"])
        if not canon_actions:
            raise RuntimeError(f"Canary {case['case_id']} produced 0 canonical actions")

        state_vec, hist_mat = encode_public_state(
            my_seat=my_seat,
            level=lvl,
            my_hand=hand_cards,
            public_counts_rel=pub_counts,
            played_by_rel_seat=played_by_rel,
            current_kind="PASS" if is_free_lead else str(case["current_kind"]),
            current_rank=None if is_free_lead else case.get("current_rank"),
            current_size=0 if is_free_lead else int(case["current_size"]),
            current_cards=current_cards,
            last_player_rel=None if is_free_lead else str(case["last_player_rel"]),
            history_events=history,
        )
        act_mat = encode_actions_vectorized(
            hand_cards,
            lvl,
            canon_actions,
            pub_counts,
            None if is_free_lead else str(case["current_kind"]),
        )

        step = model.act_single_step(state_vec, hist_mat, act_mat, temperature=0.0)
        chosen = canon_actions[step.chosen_idx]
        check = check_canary_action(case, chosen.kind, list(chosen.cards), chosen.rank)
        if check["passed"]:
            passed_count += 1

        case_results.append(
            {
                **check,
                "category": str(case.get("category", "")),
                "conservation_ok": True,
                "num_canonical_actions": len(canon_actions),
                "chosen_idx": int(step.chosen_idx),
                "chosen_prob": float(math.exp(step.logp)),
                "v_pub": None if step.v_pub is None else float(step.v_pub),
            }
        )

    total = len(case_results)
    return {
        "canary_path": str(canary_path),
        "passed_count": int(passed_count),
        "total": int(total),
        "pass_rate": float(passed_count / max(1, total)),
        "all_conservation_ok": all(bool(r["conservation_ok"]) for r in case_results),
        "cases": case_results,
    }


__all__ = [
    "DEFAULT_CANARY_PATH",
    "LEAD_KIND_BUCKETS",
    "SupervisedConfig",
    "SupervisedTrainer",
    "bake_temperature_into_policy_head",
    "calibrate_temperature_platt",
    "compute_ece_15bin",
    "evaluate_blind_dataset",
    "evaluate_canary_9",
    "solve_platt_temperature_from_logits",
]
