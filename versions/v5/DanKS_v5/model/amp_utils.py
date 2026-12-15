"""Hardware-aware AMP dtype selection and GradScaler policy utilities for DanKS v5.

Ensures Ampere+ GPUs (e.g. L4 sm_89, A100 sm_80, RTX 30xx sm_86) use native BF16
without GradScaler, Turing/Volta GPUs (e.g. T4 sm_75, V100 sm_70) use native FP16
with GradScaler (never slow software-emulated BF16), and CPU or pre-Volta GPUs
(e.g. Pascal sm_61) stay in FP32.
"""
from __future__ import annotations

from contextlib import nullcontext
import warnings

import torch

_REQUESTED_DTYPE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
    "float16": "float16",
    "fp16": "float16",
    "float32": "float32",
    "fp32": "float32",
}


def _normalize_device(device: torch.device | str) -> torch.device:
    return device if isinstance(device, torch.device) else torch.device(device)


def get_cuda_capability(device: torch.device | str) -> tuple[int, int] | None:
    """Return ``(major, minor)`` CUDA compute capability, or ``None`` for non-CUDA devices.

    Exposed as a top-level function so unit tests can cleanly monkeypatch GPU
    capabilities (e.g. T4 ``(7, 5)``, L4 ``(8, 9)``, A100 ``(8, 0)``, Pascal ``(6, 1)``).
    """
    dev = _normalize_device(device)
    if dev.type != "cuda":
        return None
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability(dev)
    return (int(major), int(minor))


def _is_hardware_bf16_supported(
    dev: torch.device,
    capability: tuple[int, int] | None,
) -> bool:
    """Return True iff ``dev`` supports native hardware BF16 (strictly excluding emulation)."""
    if dev.type != "cuda" or capability is None or capability < (8, 0):
        return False
    if torch.cuda.is_available():
        try:
            real_major, real_minor = torch.cuda.get_device_capability(dev)
            real_cap: tuple[int, int] | None = (int(real_major), int(real_minor))
        except Exception:
            real_cap = None
        if real_cap == capability:
            ctx = torch.cuda.device(dev) if dev.index is not None else nullcontext()
            with ctx:
                try:
                    return bool(torch.cuda.is_bf16_supported(including_emulation=False))
                except TypeError:
                    return bool(torch.cuda.is_bf16_supported())
    return True


def select_amp_dtype(device: torch.device | str) -> torch.dtype:
    """Select the optimal hardware-native AMP compute dtype for ``device``.

    - CPU or CUDA compute capability < ``(7, 0)`` -> ``torch.float32``
    - CUDA compute capability >= ``(8, 0)`` with hardware BF16 -> ``torch.bfloat16``
    - CUDA ``(7, 0) <= cc < (8, 0)`` (e.g. V100 sm_70, T4 sm_75) -> ``torch.float16``
    """
    dev = _normalize_device(device)
    if dev.type != "cuda":
        return torch.float32
    cap = get_cuda_capability(dev)
    if cap is None or cap < (7, 0):
        return torch.float32
    if cap >= (8, 0) and _is_hardware_bf16_supported(dev, cap):
        return torch.bfloat16
    return torch.float16


def amp_needs_grad_scaler(device: torch.device | str, dtype: torch.dtype) -> bool:
    """Return True iff ``torch.amp.GradScaler`` is needed (CUDA + ``torch.float16``)."""
    dev = _normalize_device(device)
    return bool(dev.type == "cuda" and dtype == torch.float16)


def resolve_amp_config(
    device: torch.device | str,
    *,
    use_amp: bool = True,
    requested_dtype: str | None = "auto",
) -> tuple[bool, torch.dtype, bool]:
    """Resolve ``(amp_enabled, amp_dtype, needs_grad_scaler)`` for ``device``.

    Preserves backward-compatible warning and fallback to ``(True, torch.float16, True)``
    when ``requested_dtype == "bfloat16"`` on a CUDA GPU without hardware BF16 support
    (such as T4 sm_75).
    """
    dev = _normalize_device(device)
    raw_req = "auto" if requested_dtype is None else str(requested_dtype).strip().lower()
    if raw_req not in _REQUESTED_DTYPE_ALIASES:
        raise ValueError(
            f"requested_dtype must be one of {sorted(_REQUESTED_DTYPE_ALIASES.keys())}, "
            f"got {requested_dtype!r}"
        )
    req = _REQUESTED_DTYPE_ALIASES[raw_req]

    if not use_amp or dev.type != "cuda" or req == "float32":
        return False, torch.float32, False

    if req == "auto":
        dtype = select_amp_dtype(dev)
        if dtype == torch.float32:
            return False, torch.float32, False
        return True, dtype, amp_needs_grad_scaler(dev, dtype)

    if req == "bfloat16":
        cap = get_cuda_capability(dev)
        if _is_hardware_bf16_supported(dev, cap):
            return True, torch.bfloat16, False
        warnings.warn(
            "CUDA bfloat16 is not supported on this GPU; falling back to float16 + GradScaler.",
            RuntimeWarning,
            stacklevel=2,
        )
        return True, torch.float16, True

    # req == "float16"
    return True, torch.float16, amp_needs_grad_scaler(dev, torch.float16)


__all__ = [
    "amp_needs_grad_scaler",
    "get_cuda_capability",
    "resolve_amp_config",
    "select_amp_dtype",
]
