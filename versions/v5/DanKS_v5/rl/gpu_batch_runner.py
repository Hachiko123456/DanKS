"""In-process CUDA/CPU 9-slot GPU batch runner for C++20 ``BatchedEnvPool`` (DanKS v5.0, Schema v3).

Architecture & Zero-Race Guarantees:
  1. **Model-Bucketed 9-Slot Execution (Matches ``danks_v5/env_pool.hpp``)**:
     - Slots ``0..6``: stripped ``DanKSv5Net(config, deploy_only=True)`` models in ``.eval()`` mode
       (retaining ``belief_head.*`` when ``config.use_belief_in_actor=True``, strictly excluding
       ``oracle_critic.*``).
     - Slot ``7`` (``SLOT_FABLEDAN``): optional batched GPU :class:`BatchedTorchFableModel`
       for high-throughput FableDan sparring & anti-regression vaccine rollouts.
     - Slot ``8`` (``SLOT_V46_CHAMP``): optional :class:`V46ZeroCopyPolicyAdapter` running
       deployed DanKS v4.6 checkpoints (e.g. ``v46_r2_iter03_best_cand.pt``) at full C++20
       GPU batch speed via zero-copy Schema v3 -> Schema v2 tensor views.
  2. **Adaptive Hardware AMP + TF32**:
     - ``amp_dtype="auto"`` / ``None`` delegates to ``resolve_amp_config(device, ...)``
       (native BF16 on Ampere+/L4/RTX 30xx, FP16 on Volta/Turing/T4, FP32 on CPU).
  3. **Ping-Pong Dual Pinned CPU Buffers + ``torch.cuda.Event`` Barrier**:
     - Two independent page-locked host staging sets (``cur in (0, 1)``).
     - Synchronizes ``h2d_events[cur]`` before C++ writes into set ``cur``; records
       ``h2d_events[cur]`` immediately after issuing ``non_blocking=True`` H2D DMA and
       toggles ``cur ^= 1``, eliminating any host-write vs DMA race.
  4. **Lossless Overflow Retry (Zero Action Truncation, Zero OOB)**:
     - Loops ``while req.overflow_required_n > 0:`` with dynamically sized temporary CPU
       buffers for the overflowing field only, preserving the pinned ping-pong pool intact.
  5. **Minimal D2H & Zero-Sync Float32 Mixed-Temperature Sampling**:
     - Runs forward pass under ``@torch.inference_mode()`` + AMP autocast and executes
       ``segment_sample_mixed_temp`` strictly in float32 on GPU.
     - Transfers ONLY ``chosen_idx [B] (int32)`` (and ``logp [B] (float32)`` for neural slots).
  6. **Sub-Millisecond In-Place Weight Hot-Reload + Rollout Collection Helper**:
     - ``update_slot_weights`` validates keys/shapes atomically and copies in-place via
       ``torch._foreach_copy_`` (same device/dtype fast path) or ``dst.copy_(..., non_blocking)``.
     - ``collect_rollout_batch`` drives ``BatchedEnvPool`` end-to-end into ``CSRRolloutBuffer``,
       optionally running batched GPU ``PrivilegedOracleCriticV5`` value backfill & per-seat GAE.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from DanKS_v5.core.schema import (
    ACTION_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    STATE_DIM,
)
from DanKS_v5.model.amp_utils import resolve_amp_config
from DanKS_v5.model.fabledan_gpu import BatchedTorchFableModel
from DanKS_v5.model.network import (
    DanKSv5Net,
    ModelConfig,
    forbidden_deploy_prefixes,
)
from DanKS_v5.model.v46_adapter import V46ZeroCopyPolicyAdapter, load_v46_adapter
from DanKS_v5.rl.csr_buffer import CSRRolloutBuffer
from DanKS_v5.rl.csr_ops import segment_sample_mixed_temp

# ---------------------------------------------------------------------------
# Locked 9-Slot Model Constants & Resolver (Matches C++ danks_v5/env_pool.hpp)
# ---------------------------------------------------------------------------

NUM_MODEL_SLOTS: int = 9
SLOT_V5_CURRENT: int = 0
SLOT_V5_HCO_AVG: int = 1
SLOT_V5_HCO_WINNER: int = 2
SLOT_PFSP_0: int = 3
SLOT_PFSP_1: int = 4
SLOT_PFSP_2: int = 5
SLOT_PFSP_3: int = 6
SLOT_FABLEDAN: int = 7
SLOT_V46_CHAMP: int = 8

SLOT_NAME_TO_ID: dict[str, int] = {
    "v5_current": SLOT_V5_CURRENT,
    "v5_hco_avg": SLOT_V5_HCO_AVG,
    "v5_hco_winner": SLOT_V5_HCO_WINNER,
    "v5_pfsp_0": SLOT_PFSP_0,
    "v5_pfsp_1": SLOT_PFSP_1,
    "v5_pfsp_2": SLOT_PFSP_2,
    "v5_pfsp_3": SLOT_PFSP_3,
    "v5_baseline": SLOT_PFSP_0,
    "fabledan": SLOT_FABLEDAN,
    "v46_champ": SLOT_V46_CHAMP,
    "v46_r2_iter03": SLOT_V46_CHAMP,
    "v46": SLOT_V46_CHAMP,
}

_FABLE_MAX_SEQ: int = 512
_FABLE_FEAT_DIM: int = 80


def resolve_slot_id(slot: int | str) -> int:
    """Resolve an integer slot ID (``0..8``) or canonical slot name to ``int``."""
    if isinstance(slot, bool):
        raise TypeError(f"slot must be int or str, not bool ({slot!r})")
    if isinstance(slot, (int, np.integer)):
        sid = int(slot)
        if sid < 0 or sid >= NUM_MODEL_SLOTS:
            raise ValueError(
                f"Model slot ID must be in [0, {NUM_MODEL_SLOTS - 1}], got {sid}"
            )
        return sid
    if isinstance(slot, str):
        key = slot.strip().lower()
        if key not in SLOT_NAME_TO_ID:
            raise ValueError(
                f"Unknown model slot name {slot!r}; expected one of {sorted(SLOT_NAME_TO_ID.keys())}"
            )
        return SLOT_NAME_TO_ID[key]
    raise TypeError(f"slot must be int or str, got {type(slot).__name__}")


def _resolve_device(device: str | torch.device) -> torch.device:
    if isinstance(device, torch.device):
        dev = device
    else:
        dev_s = str(device).strip().lower()
        if dev_s == "auto":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _resolve_amp_dtype(
    device: torch.device,
    amp_dtype: torch.dtype | str | None,
) -> tuple[torch.dtype, bool]:
    """Return ``(torch_dtype, amp_enabled)`` via unified ``amp_utils.resolve_amp_config``."""
    if amp_dtype is None:
        req = "auto"
    elif isinstance(amp_dtype, torch.dtype):
        if amp_dtype == torch.float32:
            req = "float32"
        elif amp_dtype == torch.bfloat16:
            req = "bfloat16"
        elif amp_dtype == torch.float16:
            req = "float16"
        else:
            raise ValueError(
                f"Unsupported amp_dtype {amp_dtype!r}; expected float32, bfloat16, or float16"
            )
    elif isinstance(amp_dtype, str):
        key = amp_dtype.strip().lower()
        if key == "auto":
            req = "auto"
        elif key in ("fp32", "float32"):
            req = "float32"
        elif key in ("bf16", "bfloat16"):
            req = "bfloat16"
        elif key in ("fp16", "float16"):
            req = "float16"
        else:
            raise ValueError(
                f"Unsupported amp_dtype string {amp_dtype!r}; expected 'auto', 'fp32', 'bf16', or 'fp16'"
            )
    else:
        raise TypeError(
            f"amp_dtype must be torch.dtype, str, or None, got {type(amp_dtype).__name__}"
        )

    amp_enabled, resolved_dtype, _ = resolve_amp_config(
        device,
        use_amp=(req != "float32"),
        requested_dtype=req,
    )
    return resolved_dtype, amp_enabled


def _extract_deploy_tensor_map_v5(
    model_or_sd: DanKSv5Net | Mapping[str, Tensor],
    *,
    model_config: ModelConfig | None = None,
) -> dict[str, Tensor]:
    """Extract live deploy-only tensors honoring ``forbidden_deploy_prefixes(model_config)``.

    Does NOT force a CPU copy so CUDA-to-CUDA hot weight reloads remain sub-millisecond.
    """
    orig_mod = getattr(model_or_sd, "_orig_mod", None)
    if isinstance(orig_mod, DanKSv5Net):
        model_or_sd = orig_mod

    if isinstance(model_or_sd, DanKSv5Net):
        raw_sd: Mapping[str, Any] = model_or_sd.state_dict()
        forbidden = forbidden_deploy_prefixes(model_or_sd.config)
    elif isinstance(model_or_sd, Mapping):
        raw_sd = model_or_sd
        forbidden = forbidden_deploy_prefixes(model_config)
    else:
        raise TypeError(
            f"model_or_sd must be a DanKSv5Net or Mapping[str, Tensor], got {type(model_or_sd).__name__}"
        )

    out: dict[str, Tensor] = {}
    for k, v in raw_sd.items():
        ks = str(k)
        if ks.startswith(forbidden):
            continue
        if not isinstance(v, Tensor):
            raise TypeError(
                f"state_dict entry {ks!r} must be a torch.Tensor, got {type(v).__name__}"
            )
        out[ks] = v
    return out


class _DeployLogitsModuleV5(torch.nn.Module):
    """Thin wrapper returning plain ``flat_logits`` tensor for clean eager/compiled execution."""

    def __init__(self, net: DanKSv5Net | V46ZeroCopyPolicyAdapter) -> None:
        super().__init__()
        self.net = net
        self._is_shared: bool = bool(
            isinstance(net, DanKSv5Net)
            and (net.config.shared_partner_hand or net.config.use_partner_belief_override)
        )

    def forward(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
        partner_state: Tensor | None = None,
        partner_belief_gt: Tensor | None = None,
        action_synergy: Tensor | None = None,
    ) -> Tensor:
        if self._is_shared:
            return self.net.forward_public(  # type: ignore[call-arg]
                state_vec,
                history_seq,
                flat_actions,
                action_offsets,
                return_belief=False,
                detach_v_pub=True,
                partner_state=partner_state,
                partner_belief_gt=partner_belief_gt,
                action_synergy=action_synergy,
            ).flat_logits
        return self.net.forward_public(
            state_vec,
            history_seq,
            flat_actions,
            action_offsets,
            return_belief=False,
            detach_v_pub=True,
        ).flat_logits


@torch.inference_mode()
def backfill_oracle_values(
    model: DanKSv5Net,
    full_state: np.ndarray,
    history: np.ndarray,
    partner_mode: np.ndarray,
    opponent_bucket: np.ndarray | None = None,
    *,
    device: str | torch.device | None = None,
    batch_size: int = 1024,
    amp_dtype: torch.dtype | str | None = "auto",
) -> np.ndarray:
    """Compute batched GPU/CPU ``PrivilegedOracleCriticV5`` values ``[T]`` in strict float32."""
    raw_model = getattr(model, "_orig_mod", model)
    if not isinstance(raw_model, DanKSv5Net) or raw_model.oracle_critic is None:
        raise ValueError(
            "backfill_oracle_values requires a full training DanKSv5Net (deploy_only=False with oracle_critic)"
        )

    num_steps = int(full_state.shape[0])
    if num_steps == 0:
        return np.empty((0,), dtype=np.float32)

    oracle = raw_model.oracle_critic
    if device is None:
        target_dev = next(oracle.parameters()).device
    else:
        target_dev = _resolve_device(device)
    resolved_dtype, amp_enabled = _resolve_amp_dtype(target_dev, amp_dtype)

    chunk_sz = max(1, int(batch_size))
    out = np.empty((num_steps,), dtype=np.float32)

    was_training = oracle.training
    oracle.eval()
    try:
        for start in range(0, num_steps, chunk_sz):
            end = min(start + chunk_sz, num_steps)
            fs_t = torch.from_numpy(np.ascontiguousarray(full_state[start:end], dtype=np.float32)).to(
                device=target_dev
            )
            hist_t = torch.from_numpy(np.ascontiguousarray(history[start:end], dtype=np.float32)).to(
                device=target_dev
            )
            pm_t = torch.from_numpy(np.ascontiguousarray(partner_mode[start:end], dtype=np.int64)).to(
                device=target_dev
            )
            ob_t = (
                torch.from_numpy(np.ascontiguousarray(opponent_bucket[start:end], dtype=np.int64)).to(
                    device=target_dev
                )
                if opponent_bucket is not None
                else None
            )
            with torch.amp.autocast(
                device_type=target_dev.type,
                dtype=resolved_dtype,
                enabled=amp_enabled,
            ):
                vals = oracle(fs_t, hist_t, pm_t, ob_t)
            out[start:end] = vals.float().cpu().numpy()
    finally:
        oracle.train(was_training)

    return out


class GPUBatchRunnerV5:
    """High-throughput 9-slot GPU/CPU inference runner driving C++20 ``BatchedEnvPool``."""

    def __init__(
        self,
        *,
        model_config: ModelConfig,
        initial_v5_slots: Mapping[int | str, DanKSv5Net | V46ZeroCopyPolicyAdapter | Mapping[str, Tensor]] | None = None,
        device: str | torch.device = "auto",
        max_batch: int = 256,
        max_actions_per_batch: int = 65536,
        fable_max_unique_per_batch: int = 32768,
        enable_fabledan: bool = False,
        fabledan_weights_path: str | Path = "",
        fabledan_source_dir: str | Path = "",
        fabledan_model: BatchedTorchFableModel | None = None,
        v46_champ_ckpt: str | Path | None = None,
        v46_adapter: V46ZeroCopyPolicyAdapter | None = None,
        amp_dtype: torch.dtype | str | None = "auto",
        allow_tf32: bool = True,
        use_compile: bool = False,
        enable_shared_hand: bool = False,
        seed: int = 20261211,
    ) -> None:
        if int(max_batch) < 1:
            raise ValueError(f"max_batch must be >= 1, got {max_batch!r}")
        if int(max_actions_per_batch) < 1:
            raise ValueError(
                f"max_actions_per_batch must be >= 1, got {max_actions_per_batch!r}"
            )
        if int(fable_max_unique_per_batch) < 1:
            raise ValueError(
                f"fable_max_unique_per_batch must be >= 1, got {fable_max_unique_per_batch!r}"
            )

        self.model_config: ModelConfig = model_config
        self.device: torch.device = _resolve_device(device)
        self._is_cuda: bool = self.device.type == "cuda"
        self.max_batch: int = int(max_batch)
        self.max_actions_per_batch: int = int(max_actions_per_batch)
        self.fable_max_unique_per_batch: int = int(fable_max_unique_per_batch)
        self.allow_tf32: bool = bool(allow_tf32)
        self.use_compile: bool = bool(use_compile)
        self._compile_active: bool = bool(use_compile)
        self._compile_fallback_reason: str | None = None
        self._closed: bool = False

        self.amp_dtype, self.amp_enabled = _resolve_amp_dtype(self.device, amp_dtype)

        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(int(seed))

        # Deploy-only v5 models (slots 0..6) + cached references for <0.2 ms hot-reload
        self._v5_models: dict[int, DanKSv5Net] = {}
        self._v5_slot_configs: dict[int, ModelConfig] = {}
        self._neural_callables: dict[int, Any] = {}
        self._v5_dst_keys: dict[int, tuple[str, ...]] = {}
        self._v5_dst_key_sets: dict[int, frozenset[str]] = {}
        self._v5_dst_tensors: dict[int, list[Tensor]] = {}
        self._v5_dst_shapes: dict[int, tuple[torch.Size, ...]] = {}
        self._v5_dst_dtypes: dict[int, tuple[torch.dtype, ...]] = {}
        self._v5_has_buffers: dict[int, bool] = {}
        self.enable_shared_hand: bool = bool(
            enable_shared_hand
            or model_config.shared_partner_hand
            or model_config.use_partner_belief_override
        )

        # Optional Slot 8: V46ZeroCopyPolicyAdapter (v4.6-r2 iter03 zero-copy sparring)
        self._v46_adapter: V46ZeroCopyPolicyAdapter | None = None
        self._v46_meta: dict[str, Any] = {}

        seen_init_slots: set[int] = set()
        if initial_v5_slots is not None:
            for raw_slot, model_or_sd in initial_v5_slots.items():
                sid = resolve_slot_id(raw_slot)
                if sid == SLOT_FABLEDAN:
                    raise ValueError(
                        "Slot 7 ('fabledan') cannot be passed in initial_v5_slots; "
                        "use enable_fabledan=True or fabledan_model=... instead."
                    )
                if sid in seen_init_slots:
                    raise ValueError(
                        f"Duplicate slot ID {sid} in initial_v5_slots (key={raw_slot!r})"
                    )
                seen_init_slots.add(sid)
                if sid == SLOT_V46_CHAMP:
                    if isinstance(model_or_sd, V46ZeroCopyPolicyAdapter):
                        self.set_v46_champ(adapter=model_or_sd)
                    elif isinstance(model_or_sd, (str, Path)):
                        self.set_v46_champ(ckpt_path=model_or_sd)
                    else:
                        raise TypeError(
                            "Slot 8 ('v46_champ') expects a V46ZeroCopyPolicyAdapter or checkpoint path, "
                            f"got {type(model_or_sd).__name__}"
                        )
                else:
                    self._init_or_replace_v5_slot(sid, model_or_sd)  # type: ignore[arg-type]

        if v46_adapter is not None:
            self.set_v46_champ(adapter=v46_adapter)
        elif v46_champ_ckpt is not None and str(v46_champ_ckpt).strip() != "":
            self.set_v46_champ(ckpt_path=v46_champ_ckpt)

        # Optional Slot 7: FableDan GPU model
        self.enable_fabledan: bool = bool(enable_fabledan or fabledan_model is not None)
        self._fabledan_model: BatchedTorchFableModel | None = None
        if fabledan_model is not None:
            self._fabledan_model = fabledan_model.to(self.device)
            self._fabledan_model.eval()
            for p in self._fabledan_model.parameters():
                p.requires_grad_(False)
        elif self.enable_fabledan:
            self._fabledan_model = BatchedTorchFableModel.from_npz(
                weights_path=str(fabledan_weights_path) if fabledan_weights_path else "",
                source_dir=str(fabledan_source_dir) if fabledan_source_dir else "",
                device=self.device,
            )
            self._fabledan_model.eval()

        # Ping-Pong dual pinned host buffers (cur in (0, 1))
        pin = self._is_cuda
        self._v5_state: list[Tensor] = [
            torch.empty((self.max_batch, STATE_DIM), dtype=torch.float32, pin_memory=pin)
            for _ in range(2)
        ]
        self._v5_hist: list[Tensor] = [
            torch.empty(
                (self.max_batch, HISTORY_LEN, HISTORY_DIM),
                dtype=torch.float32,
                pin_memory=pin,
            )
            for _ in range(2)
        ]
        self._v5_actions: list[Tensor] = [
            torch.empty(
                (self.max_actions_per_batch, ACTION_DIM),
                dtype=torch.float32,
                pin_memory=pin,
            )
            for _ in range(2)
        ]
        self._v5_offsets: list[Tensor] = [
            torch.empty((self.max_batch + 1,), dtype=torch.int64, pin_memory=pin)
            for _ in range(2)
        ]
        # Optional pinned buffers for Dual Shared-Hand slots (allocated iff enable_shared_hand=True)
        self._v5_partner_state: list[Tensor] | None = (
            [
                torch.empty((self.max_batch, PARTNER_STATE_DIM), dtype=torch.float32, pin_memory=pin)
                for _ in range(2)
            ]
            if self.enable_shared_hand
            else None
        )
        self._v5_partner_belief: list[Tensor] | None = (
            [
                torch.empty((self.max_batch, PARTNER_BELIEF_GT_DIM), dtype=torch.float32, pin_memory=pin)
                for _ in range(2)
            ]
            if self.enable_shared_hand
            else None
        )
        self._v5_action_synergy: list[Tensor] | None = (
            [
                torch.empty(
                    (self.max_actions_per_batch, PARTNER_SYNERGY_DIM),
                    dtype=torch.float32,
                    pin_memory=pin,
                )
                for _ in range(2)
            ]
            if self.enable_shared_hand
            else None
        )
        self._fable_tokens: list[Tensor] = [
            torch.empty(
                (self.max_batch, _FABLE_MAX_SEQ), dtype=torch.int32, pin_memory=pin
            )
            for _ in range(2)
        ]
        self._fable_lens: list[Tensor] = [
            torch.empty((self.max_batch,), dtype=torch.int32, pin_memory=pin)
            for _ in range(2)
        ]
        self._fable_feats: list[Tensor] = [
            torch.empty(
                (self.fable_max_unique_per_batch, _FABLE_FEAT_DIM),
                dtype=torch.float32,
                pin_memory=pin,
            )
            for _ in range(2)
        ]
        self._fable_offsets: list[Tensor] = [
            torch.empty((self.max_batch + 1,), dtype=torch.int64, pin_memory=pin)
            for _ in range(2)
        ]
        self._fable_sem_keys: list[Tensor] = [
            torch.empty(
                (self.fable_max_unique_per_batch,), dtype=torch.int32, pin_memory=pin
            )
            for _ in range(2)
        ]
        self._temps: list[Tensor] = [
            torch.empty((self.max_batch,), dtype=torch.float32, pin_memory=pin)
            for _ in range(2)
        ]

        # Pre-built zero-copy NumPy views into pinned host buffers
        self._np_v5_state: list[np.ndarray] = [t.numpy() for t in self._v5_state]
        self._np_v5_hist: list[np.ndarray] = [t.numpy() for t in self._v5_hist]
        self._np_v5_actions: list[np.ndarray] = [t.numpy() for t in self._v5_actions]
        self._np_v5_offsets: list[np.ndarray] = [t.numpy() for t in self._v5_offsets]
        self._np_v5_partner_state: list[np.ndarray] | None = (
            [t.numpy() for t in self._v5_partner_state]
            if self._v5_partner_state is not None
            else None
        )
        self._np_v5_partner_belief: list[np.ndarray] | None = (
            [t.numpy() for t in self._v5_partner_belief]
            if self._v5_partner_belief is not None
            else None
        )
        self._np_v5_action_synergy: list[np.ndarray] | None = (
            [t.numpy() for t in self._v5_action_synergy]
            if self._v5_action_synergy is not None
            else None
        )
        self._np_fable_tokens: list[np.ndarray] = [t.numpy() for t in self._fable_tokens]
        self._np_fable_lens: list[np.ndarray] = [t.numpy() for t in self._fable_lens]
        self._np_fable_feats: list[np.ndarray] = [t.numpy() for t in self._fable_feats]
        self._np_fable_offsets: list[np.ndarray] = [t.numpy() for t in self._fable_offsets]
        self._np_fable_sem_keys: list[np.ndarray] = [t.numpy() for t in self._fable_sem_keys]
        self._np_temps: list[np.ndarray] = [t.numpy() for t in self._temps]

        # Minimal pinned D2H staging buffers (only [B] int32 chosen + [B] float32 logp)
        self._d2h_chosen: Tensor = torch.empty(
            (self.max_batch,), dtype=torch.int32, pin_memory=pin
        )
        self._d2h_logp: Tensor = torch.empty(
            (self.max_batch,), dtype=torch.float32, pin_memory=pin
        )
        self._np_d2h_chosen: np.ndarray = self._d2h_chosen.numpy()
        self._np_d2h_logp: np.ndarray = self._d2h_logp.numpy()

        # Dual CUDA events for zero-race ping-pong H2D DMA + single D2H completion event
        self._h2d_events: list[torch.cuda.Event | None] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self._is_cuda else [None, None]
        )
        self._d2h_event: torch.cuda.Event | None = (
            torch.cuda.Event() if self._is_cuda else None
        )
        self._event_recorded: list[bool] = [False, False]
        self._cur: int = 0

        self.reset_stats()

    # -----------------------------------------------------------------------
    # Internal Slot Management & Compile Helpers
    # -----------------------------------------------------------------------

    def _build_neural_callable(self, net: DanKSv5Net | V46ZeroCopyPolicyAdapter) -> Any:
        wrapper = _DeployLogitsModuleV5(net)
        if not self._compile_active:
            return wrapper
        try:
            return torch.compile(wrapper, mode="default", dynamic=True)
        except Exception as exc:
            self._fallback_to_eager(
                f"torch.compile registration failed: {type(exc).__name__}: {exc}"
            )
            return wrapper

    def _fallback_to_eager(self, reason: str) -> None:
        self._compile_active = False
        if self._compile_fallback_reason is None:
            self._compile_fallback_reason = reason
        for sid, net in self._v5_models.items():
            self._neural_callables[sid] = _DeployLogitsModuleV5(net)
        if self._v46_adapter is not None:
            self._neural_callables[SLOT_V46_CHAMP] = _DeployLogitsModuleV5(self._v46_adapter)

    def set_v46_champ(
        self,
        *,
        ckpt_path: str | Path | None = None,
        adapter: V46ZeroCopyPolicyAdapter | None = None,
    ) -> dict[str, Any]:
        """Install or replace Slot 8 (``SLOT_V46_CHAMP``) with a ``V46ZeroCopyPolicyAdapter``."""
        if self._closed:
            raise RuntimeError("GPUBatchRunnerV5 is closed")
        if adapter is None and ckpt_path is None:
            raise ValueError("Provide either ckpt_path or adapter to set_v46_champ")

        meta: dict[str, Any]
        if adapter is not None:
            if not isinstance(adapter, V46ZeroCopyPolicyAdapter):
                raise TypeError(
                    f"adapter must be V46ZeroCopyPolicyAdapter, got {type(adapter).__name__}"
                )
            installed = adapter.to(self.device)
            meta = dict(installed.metadata)
        else:
            assert ckpt_path is not None
            installed, meta = load_v46_adapter(ckpt_path, map_location=self.device)

        installed.eval()
        for param in installed.parameters():
            param.requires_grad_(False)

        self._v46_adapter = installed
        self._v46_meta = meta
        self._neural_callables[SLOT_V46_CHAMP] = self._build_neural_callable(installed)
        return dict(meta)

    @property
    def has_v46_champ(self) -> bool:
        return self._v46_adapter is not None

    @property
    def has_fabledan(self) -> bool:
        return self._fabledan_model is not None

    def get_v5_slot_model(self, slot: int | str) -> DanKSv5Net:
        """Return the deploy-only ``DanKSv5Net`` currently resident in slot ``0..6``."""
        sid = resolve_slot_id(slot)
        if sid not in self._v5_models:
            raise KeyError(
                f"v5 slot {sid} is not registered (registered={sorted(self._v5_models.keys())})"
            )
        return self._v5_models[sid]

    def get_v46_adapter(self) -> V46ZeroCopyPolicyAdapter | None:
        return self._v46_adapter

    def get_fabledan_model(self) -> BatchedTorchFableModel | None:
        return self._fabledan_model

    def _resolve_slot_config(
        self,
        model_or_sd: DanKSv5Net | Mapping[str, Tensor],
        slot_config: ModelConfig | None = None,
    ) -> ModelConfig:
        if slot_config is not None:
            return slot_config
        orig_mod = getattr(model_or_sd, "_orig_mod", None)
        if isinstance(orig_mod, DanKSv5Net):
            return orig_mod.config
        if isinstance(model_or_sd, DanKSv5Net):
            return model_or_sd.config
        if isinstance(model_or_sd, Mapping):
            keys = set(model_or_sd.keys())
            has_ps = any(str(k).startswith("partner_state_encoder.") for k in keys)
            has_syn = any(str(k).startswith("partner_synergy_encoder.") for k in keys)
            si_w = model_or_sd.get("state_encoder.state_in.weight")
            is_native_4p = bool(
                isinstance(si_w, Tensor)
                and si_w.ndim == 2
                and int(si_w.shape[1]) == (STATE_DIM + PARTNER_STATE_DIM)
            )
            if is_native_4p:
                if not self.model_config.native_shared_4p:
                    cfg_d = self.model_config.to_dict()
                    cfg_d["shared_partner_hand"] = True
                    cfg_d["native_shared_4p"] = True
                    cfg_d["use_partner_belief_override"] = False
                    cfg_d["use_partner_action_synergy"] = True
                    return ModelConfig.from_dict(cfg_d)
                return self.model_config
            if (
                has_ps != self.model_config.shared_partner_hand
                or has_syn != self.model_config.use_partner_action_synergy
                or self.model_config.native_shared_4p
            ):
                cfg_d = self.model_config.to_dict()
                cfg_d["native_shared_4p"] = False
                cfg_d["shared_partner_hand"] = bool(has_ps)
                cfg_d["use_partner_action_synergy"] = bool(has_syn)
                if not has_ps:
                    cfg_d["use_partner_belief_override"] = False
                return ModelConfig.from_dict(cfg_d)
        return self.model_config

    def _init_or_replace_v5_slot(
        self,
        slot_id: int,
        model_or_sd: DanKSv5Net | Mapping[str, Tensor],
        *,
        slot_config: ModelConfig | None = None,
    ) -> None:
        eff_cfg = self._resolve_slot_config(model_or_sd, slot_config=slot_config)
        if (eff_cfg.shared_partner_hand or eff_cfg.use_partner_belief_override) and not self.enable_shared_hand:
            self._enable_shared_hand_buffers()
        src_map = _extract_deploy_tensor_map_v5(model_or_sd, model_config=eff_cfg)

        net = DanKSv5Net(eff_cfg, deploy_only=True).to(self.device)
        net.eval()
        for param in net.parameters():
            param.requires_grad_(False)

        dst_sd = net.state_dict()
        dst_keys = tuple(dst_sd.keys())
        dst_key_set = frozenset(dst_keys)
        live_params = dict(net.named_parameters())
        live_map: dict[str, Tensor] = dict(live_params)
        live_map.update(dict(net.named_buffers()))
        dst_tensors = [live_map.get(k, dst_sd[k]) for k in dst_keys]
        dst_shapes = tuple(t.shape for t in dst_tensors)
        dst_dtypes = tuple(t.dtype for t in dst_tensors)
        has_persistent_buffers = any(k not in live_params for k in dst_keys)
        deploy_params = net.deploy_parameters()
        can_use_param_fastpath = (
            (not has_persistent_buffers)
            and (len(deploy_params) == len(dst_tensors))
            and all(p is t for p, t in zip(deploy_params, dst_tensors))
        )

        self._validate_and_copy_in_place(
            src_map,
            dst_keys=dst_keys,
            dst_key_set=dst_key_set,
            dst_tensors=dst_tensors,
            dst_shapes=dst_shapes,
            dst_dtypes=dst_dtypes,
        )

        self._v5_models[slot_id] = net
        self._v5_slot_configs[slot_id] = eff_cfg
        self._v5_dst_keys[slot_id] = dst_keys
        self._v5_dst_key_sets[slot_id] = dst_key_set
        self._v5_dst_tensors[slot_id] = dst_tensors
        self._v5_dst_shapes[slot_id] = dst_shapes
        self._v5_dst_dtypes[slot_id] = dst_dtypes
        self._v5_has_buffers[slot_id] = not can_use_param_fastpath
        self._neural_callables[slot_id] = self._build_neural_callable(net)

    def _enable_shared_hand_buffers(self) -> None:
        if self.enable_shared_hand and self._v5_partner_state is not None:
            return
        pin = self._is_cuda
        self.enable_shared_hand = True
        self._v5_partner_state = [
            torch.empty((self.max_batch, PARTNER_STATE_DIM), dtype=torch.float32, pin_memory=pin)
            for _ in range(2)
        ]
        self._v5_partner_belief = [
            torch.empty((self.max_batch, PARTNER_BELIEF_GT_DIM), dtype=torch.float32, pin_memory=pin)
            for _ in range(2)
        ]
        self._v5_action_synergy = [
            torch.empty(
                (self.max_actions_per_batch, PARTNER_SYNERGY_DIM),
                dtype=torch.float32,
                pin_memory=pin,
            )
            for _ in range(2)
        ]
        self._np_v5_partner_state = [t.numpy() for t in self._v5_partner_state]
        self._np_v5_partner_belief = [t.numpy() for t in self._v5_partner_belief]
        self._np_v5_action_synergy = [t.numpy() for t in self._v5_action_synergy]

    def _copy_validated_tensor_lists(
        self,
        dst_tensors: list[Tensor],
        src_tensors: list[Tensor],
        dst_shapes: tuple[torch.Size, ...],
        dst_dtypes: tuple[torch.dtype, ...],
        dst_keys: tuple[str, ...],
    ) -> None:
        same_dev_dtype = True
        dst_dev = dst_tensors[0].device if dst_tensors else self.device
        for k, exp_shape, exp_dtype, src_t in zip(dst_keys, dst_shapes, dst_dtypes, src_tensors):
            if not isinstance(src_t, Tensor):
                raise TypeError(
                    f"state_dict entry {k!r} must be a torch.Tensor, got {type(src_t).__name__}"
                )
            if src_t.shape != exp_shape:
                raise ValueError(
                    f"Deploy state_dict shape mismatch for {k!r}: "
                    f"expected {tuple(exp_shape)}, got {tuple(src_t.shape)}"
                )
            if src_t.device != dst_dev or src_t.dtype != exp_dtype:
                same_dev_dtype = False

        with torch.no_grad():
            if same_dev_dtype and dst_tensors:
                torch._foreach_copy_(dst_tensors, src_tensors)
            else:
                for dst_t, src_t in zip(dst_tensors, src_tensors):
                    dst_t.copy_(src_t.detach(), non_blocking=self._is_cuda)

    def _validate_and_copy_in_place(
        self,
        src_map: Mapping[str, Tensor],
        *,
        dst_keys: tuple[str, ...],
        dst_key_set: frozenset[str],
        dst_tensors: list[Tensor],
        dst_shapes: tuple[torch.Size, ...],
        dst_dtypes: tuple[torch.dtype, ...],
    ) -> None:
        if len(src_map) != len(dst_keys):
            src_key_set = set(src_map.keys())
            missing = sorted(dst_key_set - src_key_set)
            extra = sorted(src_key_set - dst_key_set)
            raise ValueError(
                f"Deploy state_dict key mismatch (missing={missing[:5]}, extra={extra[:5]})"
            )

        try:
            src_tensors = [src_map[k] for k in dst_keys]
        except KeyError:
            src_key_set = set(src_map.keys())
            missing = sorted(dst_key_set - src_key_set)
            extra = sorted(src_key_set - dst_key_set)
            raise ValueError(
                f"Deploy state_dict key mismatch (missing={missing[:5]}, extra={extra[:5]})"
            ) from None

        self._copy_validated_tensor_lists(
            dst_tensors,
            src_tensors,
            dst_shapes,
            dst_dtypes,
            dst_keys,
        )

    def _run_neural_logits(
        self,
        slot_id: int,
        s_g: Tensor,
        h_g: Tensor,
        a_g: Tensor,
        off_g: Tensor,
        ps_g: Tensor | None = None,
        pb_g: Tensor | None = None,
        syn_g: Tensor | None = None,
    ) -> Tensor:
        fn = self._neural_callables[slot_id]
        if not self._compile_active:
            return fn(s_g, h_g, a_g, off_g, ps_g, pb_g, syn_g)
        try:
            return fn(s_g, h_g, a_g, off_g, ps_g, pb_g, syn_g)
        except Exception as exc:
            self._fallback_to_eager(
                f"torch.compile execution failed: {type(exc).__name__}: {exc}"
            )
            return self._neural_callables[slot_id](s_g, h_g, a_g, off_g, ps_g, pb_g, syn_g)

    # -----------------------------------------------------------------------
    # Public API: Sub-ms Hot Weight Reload, Pool Execution, Rollout Collector
    # -----------------------------------------------------------------------

    def update_slot_weights(
        self,
        slot: int | str,
        model_or_sd: DanKSv5Net | V46ZeroCopyPolicyAdapter | Mapping[str, Tensor] | str | Path,
        *,
        slot_config: ModelConfig | None = None,
    ) -> None:
        """Hot-reload a v5 deploy slot (0..6) in-place or replace Slot 8 (``SLOT_V46_CHAMP``)."""
        if self._closed:
            raise RuntimeError("GPUBatchRunnerV5 is closed")
        sid = resolve_slot_id(slot)
        if sid == SLOT_FABLEDAN:
            raise ValueError(
                "Slot 7 ('fabledan') is a frozen BatchedTorchFableModel and does not support weight reload."
            )
        if sid == SLOT_V46_CHAMP:
            t0 = time.perf_counter()
            if isinstance(model_or_sd, V46ZeroCopyPolicyAdapter):
                self.set_v46_champ(adapter=model_or_sd)
            elif isinstance(model_or_sd, (str, Path)):
                self.set_v46_champ(ckpt_path=model_or_sd)
            else:
                raise TypeError(
                    "Slot 8 ('v46_champ') update requires V46ZeroCopyPolicyAdapter or checkpoint path, "
                    f"got {type(model_or_sd).__name__}"
                )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self._weight_updates += 1
            self._last_weight_update_ms = dt_ms
            return

        t0 = time.perf_counter()
        eff_cfg = self._resolve_slot_config(model_or_sd, slot_config=slot_config)  # type: ignore[arg-type]
        if sid not in self._v5_models or self._v5_slot_configs.get(sid) != eff_cfg:
            self._init_or_replace_v5_slot(sid, model_or_sd, slot_config=eff_cfg)  # type: ignore[arg-type]
        else:
            dst_keys = self._v5_dst_keys[sid]
            dst_tensors = self._v5_dst_tensors[sid]
            dst_shapes = self._v5_dst_shapes[sid]
            dst_dtypes = self._v5_dst_dtypes[sid]

            orig_mod = getattr(model_or_sd, "_orig_mod", None)
            src_obj = orig_mod if isinstance(orig_mod, DanKSv5Net) else model_or_sd

            if (
                type(src_obj) is DanKSv5Net
                and not self._v5_has_buffers[sid]
                and src_obj.config == eff_cfg
            ):
                src_params = src_obj.deploy_parameters()
                if len(src_params) == len(dst_tensors):
                    self._copy_validated_tensor_lists(
                        dst_tensors,
                        src_params,
                        dst_shapes,
                        dst_dtypes,
                        dst_keys,
                    )
                else:
                    src_map = _extract_deploy_tensor_map_v5(
                        src_obj, model_config=eff_cfg
                    )
                    self._validate_and_copy_in_place(
                        src_map,
                        dst_keys=dst_keys,
                        dst_key_set=self._v5_dst_key_sets[sid],
                        dst_tensors=dst_tensors,
                        dst_shapes=dst_shapes,
                        dst_dtypes=dst_dtypes,
                    )
            elif isinstance(src_obj, Mapping) and len(src_obj) == len(dst_keys):
                self._validate_and_copy_in_place(
                    src_obj,
                    dst_keys=dst_keys,
                    dst_key_set=self._v5_dst_key_sets[sid],
                    dst_tensors=dst_tensors,
                    dst_shapes=dst_shapes,
                    dst_dtypes=dst_dtypes,
                )
            else:
                src_map = _extract_deploy_tensor_map_v5(
                    src_obj, model_config=eff_cfg  # type: ignore[arg-type]
                )
                self._validate_and_copy_in_place(
                    src_map,
                    dst_keys=dst_keys,
                    dst_key_set=self._v5_dst_key_sets[sid],
                    dst_tensors=dst_tensors,
                    dst_shapes=dst_shapes,
                    dst_dtypes=dst_dtypes,
                )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._weight_updates += 1
        self._last_weight_update_ms = dt_ms

    @contextmanager
    def precision_context(
        self,
        *,
        amp_dtype: torch.dtype | str | None = "float32",
        allow_tf32: bool = False,
    ) -> Iterator[GPUBatchRunnerV5]:
        """Temporarily override AMP/TF32 inference precision (e.g. deterministic FP32 eval) and restore on exit."""
        if self._closed:
            raise RuntimeError("GPUBatchRunnerV5 is closed")
        prev_amp_dtype = self.amp_dtype
        prev_amp_enabled = self.amp_enabled
        prev_allow_tf32 = self.allow_tf32
        prev_matmul_tf32 = (
            bool(torch.backends.cuda.matmul.allow_tf32) if self._is_cuda else None
        )
        prev_cudnn_tf32 = (
            bool(torch.backends.cudnn.allow_tf32) if self._is_cuda else None
        )
        try:
            self.amp_dtype, self.amp_enabled = _resolve_amp_dtype(self.device, amp_dtype)
            self.allow_tf32 = bool(allow_tf32)
            if self._is_cuda:
                eff_tf32 = bool(self.allow_tf32 and self.amp_enabled)
                torch.backends.cuda.matmul.allow_tf32 = eff_tf32
                torch.backends.cudnn.allow_tf32 = eff_tf32
            yield self
        finally:
            self.amp_dtype = prev_amp_dtype
            self.amp_enabled = prev_amp_enabled
            self.allow_tf32 = prev_allow_tf32
            if (
                self._is_cuda
                and prev_matmul_tf32 is not None
                and prev_cudnn_tf32 is not None
            ):
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    @torch.inference_mode()
    def run_pool(
        self,
        pool: Any,
        *,
        min_batch: int = 64,
        max_wait_us: int = 300,
    ) -> dict[str, Any]:
        """Drive a C++20 ``BatchedEnvPool`` until ``req.all_done`` and return telemetry."""
        if self._closed:
            raise RuntimeError("GPUBatchRunnerV5 is closed")

        prev_matmul_tf32: bool | None = None
        prev_cudnn_tf32: bool | None = None
        if self._is_cuda:
            prev_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
            prev_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
            eff_tf32 = bool(self.allow_tf32 and self.amp_enabled)
            torch.backends.cuda.matmul.allow_tf32 = eff_tf32
            torch.backends.cudnn.allow_tf32 = eff_tf32
        try:
            return self._run_pool_loop(
                pool, min_batch=min_batch, max_wait_us=max_wait_us
            )
        finally:
            if (
                self._is_cuda
                and prev_matmul_tf32 is not None
                and prev_cudnn_tf32 is not None
            ):
                torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
                torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    def _run_pool_loop(
        self,
        pool: Any,
        *,
        min_batch: int,
        max_wait_us: int,
    ) -> dict[str, Any]:
        t_run0 = time.perf_counter()

        call_v5_batches = 0
        call_v46_batches = 0
        call_fable_batches = 0
        call_v5_requests = 0
        call_v46_requests = 0
        call_fable_requests = 0
        call_v5_actions = 0
        call_v46_actions = 0
        call_fable_unique = 0
        call_overflow_retries = 0
        call_peak_overflow_n = 0
        call_max_batch = 0
        call_poll_s = 0.0
        call_gpu_s = 0.0
        call_submit_s = 0.0
        call_slot_reqs = [0] * NUM_MODEL_SLOTS
        call_slot_batches = [0] * NUM_MODEL_SLOTS

        is_cuda = self._is_cuda
        dev = self.device
        dev_type = dev.type
        amp_dtype = self.amp_dtype
        amp_enabled = self.amp_enabled

        while True:
            cur = self._cur
            # Synchronize prior async H2D DMA from staging set `cur` BEFORE C++ writes into `cur`.
            if is_cuda and self._event_recorded[cur]:
                ev = self._h2d_events[cur]
                assert ev is not None
                ev.synchronize()
                self._event_recorded[cur] = False

            act_v5_t = self._v5_actions[cur]
            act_v5_np = self._np_v5_actions[cur]
            ps_v5_t = self._v5_partner_state[cur] if self._v5_partner_state is not None else None
            ps_v5_np = self._np_v5_partner_state[cur] if self._np_v5_partner_state is not None else None
            pb_v5_t = self._v5_partner_belief[cur] if self._v5_partner_belief is not None else None
            pb_v5_np = self._np_v5_partner_belief[cur] if self._np_v5_partner_belief is not None else None
            syn_v5_t = self._v5_action_synergy[cur] if self._v5_action_synergy is not None else None
            syn_v5_np = self._np_v5_action_synergy[cur] if self._np_v5_action_synergy is not None else None
            fb_feats_t = self._fable_feats[cur]
            fb_feats_np = self._np_fable_feats[cur]
            fb_sem_t = self._fable_sem_keys[cur]
            fb_sem_np = self._np_fable_sem_keys[cur]

            t_p0 = time.perf_counter()
            req = pool.poll_next_bucket(
                self._np_v5_state[cur],
                self._np_v5_hist[cur],
                act_v5_np,
                self._np_v5_offsets[cur],
                self._np_fable_tokens[cur],
                self._np_fable_lens[cur],
                fb_feats_np,
                self._np_fable_offsets[cur],
                fb_sem_np,
                min_batch=min_batch,
                max_wait_us=max_wait_us,
                v5_partner_state=ps_v5_np,
                v5_partner_belief=pb_v5_np,
                v5_action_synergy=syn_v5_np,
            )

            # Lossless overflow retry: allocate temporary CPU buffer ONLY for the overflowing field.
            while req.overflow_required_n > 0:
                req_n = int(req.overflow_required_n)
                call_overflow_retries += 1
                self._overflow_retries += 1
                if req_n > call_peak_overflow_n:
                    call_peak_overflow_n = req_n
                if req_n > self._peak_overflow_n:
                    self._peak_overflow_n = req_n

                if req.is_fabledan:
                    alloc_u = max(req_n, int(fb_feats_t.shape[0]) + 1)
                    fb_feats_t = torch.empty(
                        (alloc_u, _FABLE_FEAT_DIM), dtype=torch.float32
                    )
                    fb_feats_np = fb_feats_t.numpy()
                    fb_sem_t = torch.empty((alloc_u,), dtype=torch.int32)
                    fb_sem_np = fb_sem_t.numpy()
                else:
                    alloc_a = max(req_n, int(act_v5_t.shape[0]) + 1)
                    act_v5_t = torch.empty((alloc_a, ACTION_DIM), dtype=torch.float32)
                    act_v5_np = act_v5_t.numpy()
                    if syn_v5_t is not None:
                        syn_v5_t = torch.empty((alloc_a, PARTNER_SYNERGY_DIM), dtype=torch.float32)
                        syn_v5_np = syn_v5_t.numpy()

                req = pool.poll_next_bucket(
                    self._np_v5_state[cur],
                    self._np_v5_hist[cur],
                    act_v5_np,
                    self._np_v5_offsets[cur],
                    self._np_fable_tokens[cur],
                    self._np_fable_lens[cur],
                    fb_feats_np,
                    self._np_fable_offsets[cur],
                    fb_sem_np,
                    min_batch=1,
                    max_wait_us=0,
                    v5_partner_state=ps_v5_np,
                    v5_partner_belief=pb_v5_np,
                    v5_action_synergy=syn_v5_np,
                )

            t_p1 = time.perf_counter()
            dt_poll = t_p1 - t_p0
            call_poll_s += dt_poll
            self._poll_time_s += dt_poll

            if req.all_done:
                break

            bsz = int(req.batch_size)
            if bsz <= 0:
                continue

            slot_id = int(req.slot_id)
            total_act = int(req.total_actions)
            if bsz > call_max_batch:
                call_max_batch = bsz
            if bsz > self._max_batch_size_seen:
                self._max_batch_size_seen = bsz

            call_slot_reqs[slot_id] += bsz
            call_slot_batches[slot_id] += 1
            self._per_slot_requests[slot_id] += bsz
            self._per_slot_batches[slot_id] += 1

            t_g0 = time.perf_counter()

            if req.is_fabledan:
                fable_model = self._fabledan_model
                if fable_model is None:
                    raise RuntimeError(
                        "Received FableDan bucket (slot 7) from pool, but GPUBatchRunnerV5 "
                        "was initialized with enable_fabledan=False."
                    )
                t_max = max(1, int(req.max_seq_len))
                all_greedy = bool(req.temps.size > 0 and float(req.temps.max()) <= 1e-6)

                tok_full_g = self._fable_tokens[cur][:bsz].to(dev, non_blocking=is_cuda)
                tok_g = tok_full_g[:, :t_max].contiguous()
                len_g = self._fable_lens[cur][:bsz].to(dev, non_blocking=is_cuda)
                feat_g = fb_feats_t[:total_act].to(
                    dev, non_blocking=(is_cuda and fb_feats_t.is_pinned())
                )
                off_g = self._fable_offsets[cur][: bsz + 1].to(dev, non_blocking=is_cuda)
                if not all_greedy:
                    np.copyto(self._np_temps[cur][:bsz], req.temps)
                    sem_g = fb_sem_t[:total_act].to(
                        dev, non_blocking=(is_cuda and fb_sem_t.is_pinned())
                    )
                    temps_g = self._temps[cur][:bsz].to(dev, non_blocking=is_cuda)
                else:
                    sem_g = None
                    temps_g = None

                if is_cuda:
                    ev = self._h2d_events[cur]
                    assert ev is not None
                    ev.record()
                    self._event_recorded[cur] = True
                self._cur = cur ^ 1

                if all_greedy:
                    chosen_i64, _ = fable_model.select_actions(
                        tok_g,
                        len_g,
                        feat_g,
                        off_g,
                        temperature=0.0,
                        semantic_keys=None,
                        amp_dtype=amp_dtype,
                        generator=self._rng,
                    )
                else:
                    assert temps_g is not None and sem_g is not None
                    chosen_i64, _ = fable_model.select_actions(
                        tok_g,
                        len_g,
                        feat_g,
                        off_g,
                        temperature=temps_g,
                        semantic_keys=sem_g,
                        amp_dtype=amp_dtype,
                        generator=self._rng,
                    )

                if is_cuda:
                    self._d2h_chosen[:bsz].copy_(
                        chosen_i64.to(dtype=torch.int32), non_blocking=True
                    )
                    assert self._d2h_event is not None
                    self._d2h_event.record()
                    self._d2h_event.synchronize()
                    chosen_cpu = self._np_d2h_chosen[:bsz]
                else:
                    chosen_cpu = chosen_i64.to(dtype=torch.int32).contiguous().numpy()

                t_g1 = time.perf_counter()
                dt_gpu = t_g1 - t_g0
                call_gpu_s += dt_gpu
                self._gpu_forward_time_s += dt_gpu

                t_s0 = time.perf_counter()
                pool.submit_actions(req.env_ids, chosen_cpu)
                dt_sub = time.perf_counter() - t_s0
                call_submit_s += dt_sub
                self._submit_time_s += dt_sub

                call_fable_batches += 1
                call_fable_requests += bsz
                call_fable_unique += total_act
                self._fabledan_batches += 1
                self._fabledan_requests += bsz
                self._fabledan_unique_scored += total_act
            else:
                if slot_id not in self._neural_callables:
                    raise KeyError(
                        f"Received unregistered neural model slot_id={slot_id}; "
                        f"registered slots={sorted(self._neural_callables.keys())}"
                    )

                np.copyto(self._np_temps[cur][:bsz], req.temps)

                s_g = self._v5_state[cur][:bsz].to(dev, non_blocking=is_cuda)
                h_g = self._v5_hist[cur][:bsz].to(dev, non_blocking=is_cuda)
                a_g = act_v5_t[:total_act].to(
                    dev, non_blocking=(is_cuda and act_v5_t.is_pinned())
                )
                off_g = self._v5_offsets[cur][: bsz + 1].to(dev, non_blocking=is_cuda)
                temps_g = self._temps[cur][:bsz].to(dev, non_blocking=is_cuda)

                slot_cfg = self._v5_slot_configs.get(slot_id)
                need_shared_g = bool(
                    slot_cfg is not None
                    and (slot_cfg.shared_partner_hand or slot_cfg.use_partner_belief_override)
                )
                ps_g = (
                    ps_v5_t[:bsz].to(dev, non_blocking=is_cuda)
                    if (need_shared_g and ps_v5_t is not None)
                    else None
                )
                pb_g = (
                    pb_v5_t[:bsz].to(dev, non_blocking=is_cuda)
                    if (need_shared_g and pb_v5_t is not None)
                    else None
                )
                syn_g = (
                    syn_v5_t[:total_act].to(dev, non_blocking=(is_cuda and syn_v5_t.is_pinned()))
                    if (need_shared_g and syn_v5_t is not None)
                    else None
                )

                if is_cuda:
                    ev = self._h2d_events[cur]
                    assert ev is not None
                    ev.record()
                    self._event_recorded[cur] = True
                self._cur = cur ^ 1

                with torch.amp.autocast(
                    device_type=dev_type,
                    dtype=amp_dtype,
                    enabled=amp_enabled,
                ):
                    flat_logits = self._run_neural_logits(
                        slot_id, s_g, h_g, a_g, off_g, ps_g, pb_g, syn_g
                    )

                chosen_i64, logp_f32 = segment_sample_mixed_temp(
                    flat_logits.float(),
                    off_g,
                    temps_g,
                    generator=self._rng,
                )

                if is_cuda:
                    self._d2h_chosen[:bsz].copy_(
                        chosen_i64.to(dtype=torch.int32), non_blocking=True
                    )
                    self._d2h_logp[:bsz].copy_(logp_f32, non_blocking=True)
                    assert self._d2h_event is not None
                    self._d2h_event.record()
                    self._d2h_event.synchronize()
                    chosen_cpu = self._np_d2h_chosen[:bsz]
                    logp_cpu = self._np_d2h_logp[:bsz]
                else:
                    chosen_cpu = chosen_i64.to(dtype=torch.int32).contiguous().numpy()
                    logp_cpu = logp_f32.to(dtype=torch.float32).contiguous().numpy()

                t_g1 = time.perf_counter()
                dt_gpu = t_g1 - t_g0
                call_gpu_s += dt_gpu
                self._gpu_forward_time_s += dt_gpu

                t_s0 = time.perf_counter()
                pool.submit_actions(req.env_ids, chosen_cpu, logp_cpu)
                dt_sub = time.perf_counter() - t_s0
                call_submit_s += dt_sub
                self._submit_time_s += dt_sub

                if slot_id == SLOT_V46_CHAMP:
                    call_v46_batches += 1
                    call_v46_requests += bsz
                    call_v46_actions += total_act
                    self._v46_batches += 1
                    self._v46_requests += bsz
                    self._v46_actions_scored += total_act
                else:
                    call_v5_batches += 1
                    call_v5_requests += bsz
                    call_v5_actions += total_act
                    self._v5_batches += 1
                    self._v5_requests += bsz
                    self._v5_actions_scored += total_act

        elapsed_s = time.perf_counter() - t_run0
        self._total_run_pool_calls += 1
        self._total_run_pool_time_s += elapsed_s

        neural_batches = call_v5_batches + call_v46_batches
        neural_requests = call_v5_requests + call_v46_requests
        return {
            "elapsed_s": elapsed_s,
            "total_batches": neural_batches + call_fable_batches,
            "v5_batches": call_v5_batches,
            "v46_batches": call_v46_batches,
            "fabledan_batches": call_fable_batches,
            "total_requests": neural_requests + call_fable_requests,
            "v5_requests": call_v5_requests,
            "v46_requests": call_v46_requests,
            "fabledan_requests": call_fable_requests,
            "v5_actions_scored": call_v5_actions,
            "v46_actions_scored": call_v46_actions,
            "fabledan_unique_scored": call_fable_unique,
            "avg_v5_batch_size": (
                float(call_v5_requests) / float(call_v5_batches)
                if call_v5_batches > 0
                else 0.0
            ),
            "avg_v46_batch_size": (
                float(call_v46_requests) / float(call_v46_batches)
                if call_v46_batches > 0
                else 0.0
            ),
            "avg_fabledan_batch_size": (
                float(call_fable_requests) / float(call_fable_batches)
                if call_fable_batches > 0
                else 0.0
            ),
            "max_batch_size_seen": call_max_batch,
            "overflow_retries": call_overflow_retries,
            "peak_overflow_n": call_peak_overflow_n,
            "poll_time_s": call_poll_s,
            "gpu_forward_time_s": call_gpu_s,
            "submit_time_s": call_submit_s,
            "per_slot_requests": {
                s: call_slot_reqs[s] for s in range(NUM_MODEL_SLOTS) if call_slot_reqs[s] > 0
            },
            "per_slot_batches": {
                s: call_slot_batches[s]
                for s in range(NUM_MODEL_SLOTS)
                if call_slot_batches[s] > 0
            },
        }

    def collect_rollout_batch(
        self,
        pool: Any,
        specs: Sequence[Any],
        *,
        buffer: CSRRolloutBuffer | None = None,
        oracle_model: DanKSv5Net | None = None,
        oracle_batch_size: int = 1024,
        compute_gae: bool = False,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        normalize_adv: bool = True,
        normalize_adv_by_regime: bool = False,
        min_regime_bucket_size: int = 256,
        adv_group_by_episode: Mapping[int, int] | None = None,
        adv_fallback_group_by_episode: Mapping[int, int] | None = None,
        min_batch: int = 64,
        max_wait_us: int = 300,
    ) -> dict[str, Any]:
        """Run ``specs`` through ``pool``, drain completed trajectories into ``CSRRolloutBuffer``,
        and optionally backfill ``PrivilegedOracleCriticV5`` values & compute per-seat GAE."""
        if self._closed:
            raise RuntimeError("GPUBatchRunnerV5 is closed")

        buf = buffer if buffer is not None else CSRRolloutBuffer.for_schema_v3()
        if not specs:
            if not buf.is_finalized:
                buf.finalize()
            return {
                "buffer": buf,
                "summaries": [],
                "runner_stats": {},
                "pool_stats": pool.get_stats(),
                "oracle_backfill_s": 0.0,
                "num_episodes": 0,
                "num_steps": len(buf),
                "total_action_tokens": buf.total_action_tokens,
            }

        pool.start_episodes(specs)
        runner_stats = self.run_pool(pool, min_batch=min_batch, max_wait_us=max_wait_us)
        packed, summaries = pool.drain_completed_rollout()
        pool_stats = pool.get_stats()

        oracle_backfill_s = 0.0
        if packed is not None and int(packed["lengths"].shape[0]) > 0:
            num_new = int(packed["lengths"].shape[0])
            if oracle_model is not None:
                t_o0 = time.perf_counter()
                old_val = backfill_oracle_values(
                    oracle_model,
                    packed["full_state"],
                    packed["history"],
                    packed["partner_mode"],
                    packed["opponent_bucket"],
                    device=self.device,
                    batch_size=oracle_batch_size,
                    amp_dtype=self.amp_dtype,
                )
                oracle_backfill_s = time.perf_counter() - t_o0
            else:
                old_val = np.zeros((num_new,), dtype=np.float32)

            buf.add_batch(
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
                old_value=old_val,
                reward=packed["reward"],
                done=packed["done"],
                belief_dist=packed["belief_dist"],
                belief_mask=packed["belief_mask"],
                belief_bombs=packed["belief_bombs"],
                opponent_bucket=packed["opponent_bucket"],
                partner_state=packed.get("partner_state"),
                partner_belief_gt=packed.get("partner_belief_gt"),
                action_synergy=packed.get("action_synergy"),
            )

        buf.finalize()
        gae_info: dict[str, Any] | None = None
        if compute_gae and len(buf) > 0:
            gae_info = buf.compute_per_seat_gae(
                gamma=float(gamma),
                gae_lambda=float(gae_lambda),
                normalize_adv=bool(normalize_adv),
                normalize_by_regime=bool(normalize_adv_by_regime),
                min_regime_bucket_size=int(min_regime_bucket_size),
                adv_group_by_episode=adv_group_by_episode,
                adv_fallback_group_by_episode=adv_fallback_group_by_episode,
            )

        return {
            "buffer": buf,
            "summaries": summaries,
            "runner_stats": runner_stats,
            "pool_stats": pool_stats,
            "oracle_backfill_s": oracle_backfill_s,
            "gae_info": gae_info,
            "num_episodes": len(summaries),
            "num_steps": len(buf),
            "total_action_tokens": buf.total_action_tokens,
        }

    def reset_stats(self) -> None:
        """Reset cumulative telemetry counters."""
        self._v5_batches: int = 0
        self._v46_batches: int = 0
        self._fabledan_batches: int = 0
        self._v5_requests: int = 0
        self._v46_requests: int = 0
        self._fabledan_requests: int = 0
        self._v5_actions_scored: int = 0
        self._v46_actions_scored: int = 0
        self._fabledan_unique_scored: int = 0
        self._max_batch_size_seen: int = 0
        self._overflow_retries: int = 0
        self._peak_overflow_n: int = 0
        self._weight_updates: int = 0
        self._last_weight_update_ms: float = 0.0
        self._poll_time_s: float = 0.0
        self._gpu_forward_time_s: float = 0.0
        self._submit_time_s: float = 0.0
        self._total_run_pool_calls: int = 0
        self._total_run_pool_time_s: float = 0.0
        self._per_slot_requests: list[int] = [0] * NUM_MODEL_SLOTS
        self._per_slot_batches: list[int] = [0] * NUM_MODEL_SLOTS

    def get_stats(self) -> dict[str, Any]:
        """Return cumulative telemetry and configuration snapshot."""
        return {
            "device": str(self.device),
            "amp_dtype": str(self.amp_dtype).replace("torch.", ""),
            "amp_enabled": self.amp_enabled,
            "allow_tf32": self.allow_tf32,
            "use_compile": self.use_compile,
            "compile_active": self._compile_active,
            "compile_fallback_reason": self._compile_fallback_reason,
            "registered_v5_slots": sorted(self._v5_models.keys()),
            "registered_neural_slots": sorted(self._neural_callables.keys()),
            "fabledan_enabled": self._fabledan_model is not None,
            "v46_champ_enabled": self._v46_adapter is not None,
            "run_pool_calls": self._total_run_pool_calls,
            "total_run_pool_time_s": self._total_run_pool_time_s,
            "total_batches": self._v5_batches + self._v46_batches + self._fabledan_batches,
            "v5_batches": self._v5_batches,
            "v46_batches": self._v46_batches,
            "fabledan_batches": self._fabledan_batches,
            "total_requests": self._v5_requests + self._v46_requests + self._fabledan_requests,
            "v5_requests": self._v5_requests,
            "v46_requests": self._v46_requests,
            "fabledan_requests": self._fabledan_requests,
            "total_actions_scored": (
                self._v5_actions_scored + self._v46_actions_scored + self._fabledan_unique_scored
            ),
            "v5_actions_scored": self._v5_actions_scored,
            "v46_actions_scored": self._v46_actions_scored,
            "fabledan_unique_scored": self._fabledan_unique_scored,
            "avg_v5_batch_size": (
                float(self._v5_requests) / float(self._v5_batches)
                if self._v5_batches > 0
                else 0.0
            ),
            "avg_v46_batch_size": (
                float(self._v46_requests) / float(self._v46_batches)
                if self._v46_batches > 0
                else 0.0
            ),
            "avg_fabledan_batch_size": (
                float(self._fabledan_requests) / float(self._fabledan_batches)
                if self._fabledan_batches > 0
                else 0.0
            ),
            "max_batch_size_seen": self._max_batch_size_seen,
            "overflow_retries": self._overflow_retries,
            "peak_overflow_n": self._peak_overflow_n,
            "weight_updates": self._weight_updates,
            "last_weight_update_ms": self._last_weight_update_ms,
            "poll_time_s": self._poll_time_s,
            "gpu_forward_time_s": self._gpu_forward_time_s,
            "submit_time_s": self._submit_time_s,
            "per_slot_requests": {
                s: self._per_slot_requests[s]
                for s in range(NUM_MODEL_SLOTS)
                if self._per_slot_requests[s] > 0
            },
            "per_slot_batches": {
                s: self._per_slot_batches[s]
                for s in range(NUM_MODEL_SLOTS)
                if self._per_slot_batches[s] > 0
            },
        }

    def close(self) -> None:
        """Idempotently synchronize outstanding CUDA events and mark runner closed."""
        if self._closed:
            return
        if self._is_cuda:
            for idx in (0, 1):
                if self._event_recorded[idx] and self._h2d_events[idx] is not None:
                    self._h2d_events[idx].synchronize()
                    self._event_recorded[idx] = False
        self._closed = True

    def __enter__(self) -> GPUBatchRunnerV5:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        self.close()
        return False


GPUBatchRunner = GPUBatchRunnerV5

__all__ = [
    "GPUBatchRunner",
    "GPUBatchRunnerV5",
    "NUM_MODEL_SLOTS",
    "SLOT_FABLEDAN",
    "SLOT_NAME_TO_ID",
    "SLOT_PFSP_0",
    "SLOT_PFSP_1",
    "SLOT_PFSP_2",
    "SLOT_PFSP_3",
    "SLOT_V46_CHAMP",
    "SLOT_V5_CURRENT",
    "SLOT_V5_HCO_AVG",
    "SLOT_V5_HCO_WINNER",
    "backfill_oracle_values",
    "resolve_slot_id",
]
