"""In-process CUDA/CPU GPU batch runner for C++20 ``VectorizedEnvPool`` (DanKS v4).

Architecture & Zero-Race Guarantees:
  1. **Model-Bucketed Deploy Execution (Slots 0..7)**:
     - Slots ``0..6`` hold stripped ``DanKSv4Net(config, deploy_only=True)`` models in
       ``.eval()`` mode (zero ``oracle_critic.*`` / ``belief_head.*`` weights).
     - Slot ``7`` optionally holds a batched GPU :class:`BatchedTorchFableModel`
       for high-throughput FableDan opponent / vaccine rollouts.
  2. **Adaptive Hardware AMP + TF32**:
     - ``amp_dtype="auto"`` / ``None`` delegates to ``resolve_amp_config(device, ...)``
       (BF16 on Ampere+/L4/RTX 30xx, FP16 on Volta/Turing/T4, FP32 on CPU).
     - Explicit ``"fp32"`` / ``"bf16"`` / ``"fp16"`` (or ``torch.dtype``) overrides
       are resolved via ``resolve_amp_config`` (CPU always stays FP32; CUDA GPUs
       without hardware BF16 fall back cleanly from BF16 to FP16 with warning).
  3. **Ping-Pong Dual Pinned CPU Buffers + ``torch.cuda.Event`` Barrier**:
     - Maintains two independent page-locked host staging sets (``cur in (0, 1)``).
     - Before ``pool.poll_next_bucket`` writes into staging set ``cur``, synchronizes
       ``h2d_events[cur]`` if an async H2D DMA from ``cur`` is still outstanding.
     - Records ``h2d_events[cur]`` immediately after issuing ``non_blocking=True``
       H2D transfers and toggles ``cur ^= 1``, preventing any host-write vs DMA race.
  4. **Lossless Overflow Retry (Zero Action Truncation, Zero OOB)**:
     - Loops ``while req.overflow_required_n > 0:`` with dynamically sized temporary
       CPU buffers for the overflowing field, leaving pinned ping-pong buffers intact.
  5. **Minimal D2H & Zero-Sync GPU Mixed-Temperature Sampling**:
     - Computes ``flat_logits`` under ``@torch.inference_mode()`` + AMP autocast and
       runs ``segment_sample_mixed_temp`` strictly in float32 on GPU.
     - Transfers ONLY ``chosen_idx [B] (int32)`` (and ``logp [B] (float32)`` for v4)
       back to host for ``pool.submit_actions``.
  6. **Sub-Millisecond In-Place Weight Hot-Reload**:
     - ``update_slot_weights`` validates keys/shapes atomically and copies weights
       in-place via ``torch._foreach_copy_`` (same device/dtype fast path) or
       ``dst.copy_(src.detach(), non_blocking=True)``.
"""
from __future__ import annotations

from collections.abc import Mapping
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from DanKS_v4.core.schema import (
    ACTION_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    STATE_DIM,
)
from DanKS_v4.model.amp_utils import resolve_amp_config
from DanKS_v4.model.fabledan_gpu import BatchedTorchFableModel
from DanKS_v4.model.network import (
    DanKSv4Net,
    ModelConfig,
    _infer_forbidden_prefixes_from_sd,
    forbidden_deploy_prefixes,
)
from DanKS_v4.rl.csr_ops import segment_sample_mixed_temp

# ---------------------------------------------------------------------------
# Locked Model-Slot Constants & Resolver (Matches C++ env_pool.hpp)
# ---------------------------------------------------------------------------

NUM_MODEL_SLOTS: int = 8
SLOT_V4_CURRENT: int = 0
SLOT_V4_HCO_AVG: int = 1
SLOT_V4_HCO_WINNER: int = 2
SLOT_PFSP_0: int = 3
SLOT_PFSP_1: int = 4
SLOT_PFSP_2: int = 5
SLOT_PFSP_3: int = 6
SLOT_FABLEDAN: int = 7

SLOT_NAME_TO_ID: dict[str, int] = {
    "v4_current": SLOT_V4_CURRENT,
    "v4_hco_avg": SLOT_V4_HCO_AVG,
    "v4_hco_winner": SLOT_V4_HCO_WINNER,
    "v4_pfsp_0": SLOT_PFSP_0,
    "v4_pfsp_1": SLOT_PFSP_1,
    "v4_pfsp_2": SLOT_PFSP_2,
    "v4_pfsp_3": SLOT_PFSP_3,
    "v4_baseline": SLOT_PFSP_0,
    "fabledan": SLOT_FABLEDAN,
}

_FABLE_MAX_SEQ: int = 512
_FABLE_FEAT_DIM: int = 80


def resolve_slot_id(slot: int | str) -> int:
    """Resolve an integer slot ID (``0..7``) or canonical slot name to ``int``."""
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


def _extract_deploy_tensor_map(
    model_or_sd: DanKSv4Net | Mapping[str, Tensor],
    *,
    model_config: ModelConfig | None = None,
) -> dict[str, Tensor]:
    """Extract live deploy-only tensors honoring ``forbidden_deploy_prefixes(model_config)``.

    Does NOT force a CPU copy so CUDA-to-CUDA hot weight reloads remain sub-millisecond.
    """
    orig_mod = getattr(model_or_sd, "_orig_mod", None)
    if isinstance(orig_mod, DanKSv4Net):
        model_or_sd = orig_mod

    if isinstance(model_or_sd, DanKSv4Net):
        raw_sd: Mapping[str, Any] = model_or_sd.state_dict()
        forbidden = forbidden_deploy_prefixes(model_or_sd.config)
    elif isinstance(model_or_sd, Mapping):
        raw_sd = model_or_sd
        forbidden = _infer_forbidden_prefixes_from_sd(raw_sd, model_config=model_config)
    else:
        raise TypeError(
            f"model_or_sd must be a DanKSv4Net or Mapping[str, Tensor], got {type(model_or_sd).__name__}"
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


def _forward_v4_flat_logits(
    model: DanKSv4Net,
    state_vec: Tensor,
    history_seq: Tensor,
    flat_actions: Tensor,
    action_offsets: Tensor,
) -> Tensor:
    return model.forward_public(
        state_vec,
        history_seq,
        flat_actions,
        action_offsets,
        return_belief=False,
    ).flat_logits


class _DeployLogitsModule(torch.nn.Module):
    """Thin wrapper returning plain ``flat_logits`` tensor for clean ``torch.compile``."""

    def __init__(self, net: DanKSv4Net) -> None:
        super().__init__()
        self.net = net

    def forward(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
    ) -> Tensor:
        return self.net.forward_public(
            state_vec,
            history_seq,
            flat_actions,
            action_offsets,
            return_belief=False,
        ).flat_logits


class GPUBatchRunner:
    """High-throughput batched GPU/CPU inference runner driving C++20 ``VectorizedEnvPool``."""

    def __init__(
        self,
        *,
        model_config: ModelConfig,
        initial_v4_slots: Mapping[int | str, DanKSv4Net | Mapping[str, Tensor]],
        device: str | torch.device = "auto",
        max_batch: int = 256,
        max_actions_per_batch: int = 65536,
        fable_max_unique_per_batch: int = 32768,
        enable_fabledan: bool = False,
        fabledan_weights_path: str = "",
        fabledan_source_dir: str = "",
        amp_dtype: torch.dtype | str | None = "auto",
        allow_tf32: bool = True,
        use_compile: bool = False,
        seed: int = 20261206,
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

        # Deploy-only v4 models (slots 0..6) + cached parameter/buffer references for <0.2ms hot-reload
        self._v4_models: dict[int, DanKSv4Net] = {}
        self._v4_callables: dict[int, Any] = {}
        self._v4_dst_keys: dict[int, tuple[str, ...]] = {}
        self._v4_dst_key_sets: dict[int, frozenset[str]] = {}
        self._v4_dst_tensors: dict[int, list[Tensor]] = {}
        self._v4_dst_shapes: dict[int, tuple[torch.Size, ...]] = {}
        self._v4_dst_dtypes: dict[int, tuple[torch.dtype, ...]] = {}
        self._v4_has_buffers: dict[int, bool] = {}

        seen_init_slots: set[int] = set()
        for raw_slot, model_or_sd in initial_v4_slots.items():
            sid = resolve_slot_id(raw_slot)
            if sid == SLOT_FABLEDAN:
                raise ValueError(
                    "Slot 7 ('fabledan') cannot be passed in initial_v4_slots; "
                    "use enable_fabledan=True instead."
                )
            if sid in seen_init_slots:
                raise ValueError(
                    f"Duplicate v4 slot ID {sid} in initial_v4_slots (key={raw_slot!r})"
                )
            seen_init_slots.add(sid)
            self._init_or_replace_v4_slot(sid, model_or_sd)

        # Optional FableDan GPU model (slot 7)
        self.enable_fabledan: bool = bool(enable_fabledan)
        self._fabledan_model: BatchedTorchFableModel | None = None
        if self.enable_fabledan:
            self._fabledan_model = BatchedTorchFableModel.from_npz(
                weights_path=fabledan_weights_path,
                source_dir=fabledan_source_dir,
                device=self.device,
            )
            self._fabledan_model.eval()

        # Ping-Pong dual pinned host buffers (cur in (0, 1))
        pin = self._is_cuda
        self._v4_state: list[Tensor] = [
            torch.empty((self.max_batch, STATE_DIM), dtype=torch.float32, pin_memory=pin)
            for _ in range(2)
        ]
        self._v4_hist: list[Tensor] = [
            torch.empty(
                (self.max_batch, HISTORY_LEN, HISTORY_DIM),
                dtype=torch.float32,
                pin_memory=pin,
            )
            for _ in range(2)
        ]
        self._v4_actions: list[Tensor] = [
            torch.empty(
                (self.max_actions_per_batch, ACTION_DIM),
                dtype=torch.float32,
                pin_memory=pin,
            )
            for _ in range(2)
        ]
        self._v4_offsets: list[Tensor] = [
            torch.empty((self.max_batch + 1,), dtype=torch.int64, pin_memory=pin)
            for _ in range(2)
        ]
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

        # Pre-built zero-copy NumPy views into the pinned host buffers
        self._np_v4_state: list[np.ndarray] = [t.numpy() for t in self._v4_state]
        self._np_v4_hist: list[np.ndarray] = [t.numpy() for t in self._v4_hist]
        self._np_v4_actions: list[np.ndarray] = [t.numpy() for t in self._v4_actions]
        self._np_v4_offsets: list[np.ndarray] = [t.numpy() for t in self._v4_offsets]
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

        # Cumulative telemetry counters
        self.reset_stats()

    # -----------------------------------------------------------------------
    # Internal Slot Management & Compile Helpers
    # -----------------------------------------------------------------------

    def _build_v4_callable(self, net: DanKSv4Net) -> Any:
        wrapper = _DeployLogitsModule(net)
        if not self._compile_active:
            return wrapper
        try:
            # Strictly mode="default", dynamic=True (NEVER "reduce-overhead" / CUDA Graphs
            # due to variable ragged CSR total_N and B across batches).
            return torch.compile(wrapper, mode="default", dynamic=True)
        except Exception as exc:
            self._fallback_to_eager(f"torch.compile registration failed: {type(exc).__name__}: {exc}")
            return wrapper

    def _fallback_to_eager(self, reason: str) -> None:
        self._compile_active = False
        if self._compile_fallback_reason is None:
            self._compile_fallback_reason = reason
        for sid, net in self._v4_models.items():
            self._v4_callables[sid] = _DeployLogitsModule(net)

    def _init_or_replace_v4_slot(
        self,
        slot_id: int,
        model_or_sd: DanKSv4Net | Mapping[str, Tensor],
    ) -> None:
        src_map = _extract_deploy_tensor_map(model_or_sd, model_config=self.model_config)

        net = DanKSv4Net(self.model_config, deploy_only=True).to(self.device)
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
        # Check ONLY persistent buffers (non-persistent constant buffers like level_perms are excluded from state_dict).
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

        self._v4_models[slot_id] = net
        self._v4_dst_keys[slot_id] = dst_keys
        self._v4_dst_key_sets[slot_id] = dst_key_set
        self._v4_dst_tensors[slot_id] = dst_tensors
        self._v4_dst_shapes[slot_id] = dst_shapes
        self._v4_dst_dtypes[slot_id] = dst_dtypes
        self._v4_has_buffers[slot_id] = not can_use_param_fastpath
        self._v4_callables[slot_id] = self._build_v4_callable(net)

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
        # Phase 1: Atomic key validation before mutating any destination parameter/buffer.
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

        # Phase 2: Shape validation + fast in-place copy (single fused CUDA kernel when same device/dtype).
        self._copy_validated_tensor_lists(
            dst_tensors,
            src_tensors,
            dst_shapes,
            dst_dtypes,
            dst_keys,
        )

    def _run_v4_logits(
        self,
        slot_id: int,
        s_g: Tensor,
        h_g: Tensor,
        a_g: Tensor,
        off_g: Tensor,
    ) -> Tensor:
        fn = self._v4_callables[slot_id]
        if not self._compile_active:
            return fn(s_g, h_g, a_g, off_g)
        try:
            return fn(s_g, h_g, a_g, off_g)
        except Exception as exc:
            # Handle lazy Inductor/Triton compilation failures on first call (e.g. Windows).
            self._fallback_to_eager(
                f"torch.compile execution failed: {type(exc).__name__}: {exc}"
            )
            return self._v4_callables[slot_id](s_g, h_g, a_g, off_g)

    # -----------------------------------------------------------------------
    # Public API: Hot Weight Reload, Pool Execution, Telemetry & Lifecycle
    # -----------------------------------------------------------------------

    def update_slot_weights(
        self,
        slot: int | str,
        model_or_sd: DanKSv4Net | Mapping[str, Tensor],
    ) -> None:
        """Hot-reload a v4 deploy slot (0..6) in-place with exact key/shape validation."""
        if self._closed:
            raise RuntimeError("GPUBatchRunner is closed")
        sid = resolve_slot_id(slot)
        if sid == SLOT_FABLEDAN:
            raise ValueError(
                "Slot 7 ('fabledan') is a frozen BatchedTorchFableModel and does not support v4 weight reload."
            )

        t0 = time.perf_counter()
        if sid not in self._v4_models:
            self._init_or_replace_v4_slot(sid, model_or_sd)
        else:
            dst_keys = self._v4_dst_keys[sid]
            dst_tensors = self._v4_dst_tensors[sid]
            dst_shapes = self._v4_dst_shapes[sid]
            dst_dtypes = self._v4_dst_dtypes[sid]

            orig_mod = getattr(model_or_sd, "_orig_mod", None)
            src_obj = orig_mod if isinstance(orig_mod, DanKSv4Net) else model_or_sd

            if (
                type(src_obj) is DanKSv4Net
                and not self._v4_has_buffers[sid]
                and src_obj.config == self.model_config
            ):
                # Ultra-fast zero-dict path for in-process DanKSv4Net -> deploy slot copy.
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
                    src_map = _extract_deploy_tensor_map(src_obj, model_config=self.model_config)
                    self._validate_and_copy_in_place(
                        src_map,
                        dst_keys=dst_keys,
                        dst_key_set=self._v4_dst_key_sets[sid],
                        dst_tensors=dst_tensors,
                        dst_shapes=dst_shapes,
                        dst_dtypes=dst_dtypes,
                    )
            elif isinstance(src_obj, Mapping) and len(src_obj) == len(dst_keys):
                # Fast zero-copy-dict path for already-stripped deploy state_dicts.
                self._validate_and_copy_in_place(
                    src_obj,
                    dst_keys=dst_keys,
                    dst_key_set=self._v4_dst_key_sets[sid],
                    dst_tensors=dst_tensors,
                    dst_shapes=dst_shapes,
                    dst_dtypes=dst_dtypes,
                )
            else:
                src_map = _extract_deploy_tensor_map(src_obj, model_config=self.model_config)
                self._validate_and_copy_in_place(
                    src_map,
                    dst_keys=dst_keys,
                    dst_key_set=self._v4_dst_key_sets[sid],
                    dst_tensors=dst_tensors,
                    dst_shapes=dst_shapes,
                    dst_dtypes=dst_dtypes,
                )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._weight_updates += 1
        self._last_weight_update_ms = dt_ms

    @torch.inference_mode()
    def run_pool(
        self,
        pool: Any,
        *,
        min_batch: int = 64,
        max_wait_us: int = 300,
    ) -> dict[str, Any]:
        """Drive a ``VectorizedEnvPool`` until ``req.all_done`` and return call telemetry."""
        if self._closed:
            raise RuntimeError("GPUBatchRunner is closed")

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

        call_v4_batches = 0
        call_fable_batches = 0
        call_v4_requests = 0
        call_fable_requests = 0
        call_v4_actions = 0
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
            # Strictly synchronize prior async H2D DMA from buffer `cur` BEFORE C++ writes into `cur`.
            if is_cuda and self._event_recorded[cur]:
                ev = self._h2d_events[cur]
                assert ev is not None
                ev.synchronize()
                self._event_recorded[cur] = False

            # Default staging tensors/views for this poll = pinned ping-pong set `cur`.
            act_v4_t = self._v4_actions[cur]
            act_v4_np = self._np_v4_actions[cur]
            fb_feats_t = self._fable_feats[cur]
            fb_feats_np = self._np_fable_feats[cur]
            fb_sem_t = self._fable_sem_keys[cur]
            fb_sem_np = self._np_fable_sem_keys[cur]

            t_p0 = time.perf_counter()
            req = pool.poll_next_bucket(
                self._np_v4_state[cur],
                self._np_v4_hist[cur],
                act_v4_np,
                self._np_v4_offsets[cur],
                self._np_fable_tokens[cur],
                self._np_fable_lens[cur],
                fb_feats_np,
                self._np_fable_offsets[cur],
                fb_sem_np,
                min_batch=min_batch,
                max_wait_us=max_wait_us,
            )

            # Lossless overflow retry: dynamically allocate temp CPU buffer ONLY for the overflowing field.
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
                    alloc_a = max(req_n, int(act_v4_t.shape[0]) + 1)
                    act_v4_t = torch.empty(
                        (alloc_a, ACTION_DIM), dtype=torch.float32
                    )
                    act_v4_np = act_v4_t.numpy()

                req = pool.poll_next_bucket(
                    self._np_v4_state[cur],
                    self._np_v4_hist[cur],
                    act_v4_np,
                    self._np_v4_offsets[cur],
                    self._np_fable_tokens[cur],
                    self._np_fable_lens[cur],
                    fb_feats_np,
                    self._np_fable_offsets[cur],
                    fb_sem_np,
                    min_batch=1,
                    max_wait_us=0,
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
                        "Received FableDan bucket (slot 7) from pool, but GPUBatchRunner "
                        "was initialized with enable_fabledan=False."
                    )
                t_max = max(1, int(req.max_seq_len))
                all_greedy = bool(req.temps.size > 0 and float(req.temps.max()) <= 1e-6)

                # Async H2D from pinned ping-pong set `cur` (or temp overflow tensor if overflowed).
                tok_full_g = self._fable_tokens[cur][:bsz].to(
                    dev, non_blocking=is_cuda
                )
                tok_g = tok_full_g[:, :t_max].contiguous()
                len_g = self._fable_lens[cur][:bsz].to(dev, non_blocking=is_cuda)
                feat_g = fb_feats_t[:total_act].to(
                    dev, non_blocking=(is_cuda and fb_feats_t.is_pinned())
                )
                off_g = self._fable_offsets[cur][: bsz + 1].to(
                    dev, non_blocking=is_cuda
                )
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

                # Minimal D2H copy: ONLY chosen_idx [B] int32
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
                if slot_id not in self._v4_models:
                    raise KeyError(
                        f"Received unregistered v4 model slot_id={slot_id}; "
                        f"registered slots={sorted(self._v4_models.keys())}"
                    )

                np.copyto(self._np_temps[cur][:bsz], req.temps)

                # Async H2D from pinned ping-pong set `cur` (or temp overflow tensor if overflowed).
                s_g = self._v4_state[cur][:bsz].to(dev, non_blocking=is_cuda)
                h_g = self._v4_hist[cur][:bsz].to(dev, non_blocking=is_cuda)
                a_g = act_v4_t[:total_act].to(
                    dev, non_blocking=(is_cuda and act_v4_t.is_pinned())
                )
                off_g = self._v4_offsets[cur][: bsz + 1].to(
                    dev, non_blocking=is_cuda
                )
                temps_g = self._temps[cur][:bsz].to(dev, non_blocking=is_cuda)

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
                    flat_logits = self._run_v4_logits(slot_id, s_g, h_g, a_g, off_g)

                chosen_i64, logp_f32 = segment_sample_mixed_temp(
                    flat_logits.float(),
                    off_g,
                    temps_g,
                    generator=self._rng,
                )

                # Minimal D2H copy: ONLY chosen_idx [B] int32 + logp [B] float32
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

                call_v4_batches += 1
                call_v4_requests += bsz
                call_v4_actions += total_act
                self._v4_batches += 1
                self._v4_requests += bsz
                self._v4_actions_scored += total_act

        elapsed_s = time.perf_counter() - t_run0
        self._total_run_pool_calls += 1
        self._total_run_pool_time_s += elapsed_s

        return {
            "elapsed_s": elapsed_s,
            "total_batches": call_v4_batches + call_fable_batches,
            "v4_batches": call_v4_batches,
            "fabledan_batches": call_fable_batches,
            "total_requests": call_v4_requests + call_fable_requests,
            "v4_requests": call_v4_requests,
            "fabledan_requests": call_fable_requests,
            "v4_actions_scored": call_v4_actions,
            "fabledan_unique_scored": call_fable_unique,
            "avg_v4_batch_size": (
                float(call_v4_requests) / float(call_v4_batches)
                if call_v4_batches > 0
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
            "per_slot_requests": {s: call_slot_reqs[s] for s in range(NUM_MODEL_SLOTS) if call_slot_reqs[s] > 0},
            "per_slot_batches": {s: call_slot_batches[s] for s in range(NUM_MODEL_SLOTS) if call_slot_batches[s] > 0},
        }

    def reset_stats(self) -> None:
        """Reset cumulative telemetry counters."""
        self._v4_batches: int = 0
        self._fabledan_batches: int = 0
        self._v4_requests: int = 0
        self._fabledan_requests: int = 0
        self._v4_actions_scored: int = 0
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
            "registered_v4_slots": sorted(self._v4_models.keys()),
            "fabledan_enabled": self._fabledan_model is not None,
            "run_pool_calls": self._total_run_pool_calls,
            "total_run_pool_time_s": self._total_run_pool_time_s,
            "total_batches": self._v4_batches + self._fabledan_batches,
            "v4_batches": self._v4_batches,
            "fabledan_batches": self._fabledan_batches,
            "total_requests": self._v4_requests + self._fabledan_requests,
            "v4_requests": self._v4_requests,
            "fabledan_requests": self._fabledan_requests,
            "total_actions_scored": self._v4_actions_scored + self._fabledan_unique_scored,
            "v4_actions_scored": self._v4_actions_scored,
            "fabledan_unique_scored": self._fabledan_unique_scored,
            "avg_v4_batch_size": (
                float(self._v4_requests) / float(self._v4_batches)
                if self._v4_batches > 0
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

    def __enter__(self) -> GPUBatchRunner:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        self.close()
        return False


__all__ = [
    "GPUBatchRunner",
    "NUM_MODEL_SLOTS",
    "SLOT_FABLEDAN",
    "SLOT_NAME_TO_ID",
    "SLOT_PFSP_0",
    "SLOT_PFSP_1",
    "SLOT_PFSP_2",
    "SLOT_PFSP_3",
    "SLOT_V4_CURRENT",
    "SLOT_V4_HCO_AVG",
    "SLOT_V4_HCO_WINNER",
    "resolve_slot_id",
]
