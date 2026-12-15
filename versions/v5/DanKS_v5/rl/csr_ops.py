"""Zero-padding exact CSR segmented primitives in PyTorch (CPU & CUDA, autograd-exact).

Conventions:
- ``offsets`` is a 1-D ``int64`` tensor of shape ``[B + 1]`` with ``offsets[0] == 0``,
  ``offsets[-1] == total_N``, and segment lengths ``lengths = offsets[1:] - offsets[:-1] >= 1``.
- ``seg_ids`` is a 1-D ``int64`` tensor of shape ``[total_N]`` with values in ``0 .. B - 1``.
- All operations run in O(total_N) time and memory with zero static ``max_N`` padding.
"""
from __future__ import annotations

import torch
from torch import Tensor


def _normalize_offsets(offsets: Tensor) -> Tensor:
    if offsets.ndim != 1 or offsets.numel() < 1:
        raise ValueError(
            f"offsets must be a 1-D tensor with at least 1 element, got shape {tuple(offsets.shape)}"
        )
    if offsets.dtype != torch.int64:
        if offsets.dtype in (torch.int32, torch.int16, torch.int8, torch.uint8):
            offsets = offsets.to(torch.int64)
        else:
            raise TypeError(f"offsets must be an integer tensor, got dtype {offsets.dtype}")
    return offsets


def validate_offsets(
    offsets: Tensor,
    total_n: int | None = None,
    *,
    require_non_empty_segments: bool = True,
) -> Tensor:
    """Explicitly validate CSR offsets values (triggers host sync on CUDA; use in checks/tests)."""
    offsets = _normalize_offsets(offsets)
    if int(offsets[0].item()) != 0:
        raise ValueError(f"offsets[0] must be 0, got {int(offsets[0].item())}")
    lengths = offsets[1:] - offsets[:-1]
    if require_non_empty_segments and lengths.numel() > 0:
        if bool((lengths < 1).any().item()):
            raise ValueError("All CSR segments must have length >= 1")
    elif lengths.numel() > 0 and bool((lengths < 0).any().item()):
        raise ValueError("CSR offsets must be non-decreasing")
    end = int(offsets[-1].item())
    if total_n is not None and end != int(total_n):
        raise ValueError(f"offsets[-1] ({end}) does not match total_n ({int(total_n)})")
    return offsets


def offsets_to_seg_ids(
    offsets: Tensor,
    *,
    total_n: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Convert CSR ``offsets [B + 1]`` into ``(seg_ids [total_N], lengths [B])``.

    Passing ``total_n`` avoids a CUDA-CPU synchronization inside ``torch.repeat_interleave``.
    """
    offsets = _normalize_offsets(offsets)
    lengths = offsets[1:] - offsets[:-1]
    num_segments = int(lengths.shape[0])
    if num_segments == 0:
        empty = offsets.new_empty((0,), dtype=torch.int64)
        return empty, lengths
    seg_range = torch.arange(num_segments, device=offsets.device, dtype=torch.int64)
    if total_n is not None:
        seg_ids = torch.repeat_interleave(seg_range, lengths, output_size=int(total_n))
    else:
        seg_ids = torch.repeat_interleave(seg_range, lengths)
    return seg_ids, lengths


def segment_sum(x: Tensor, seg_ids: Tensor, num_segments: int) -> Tensor:
    """Compute exact segmented sum over dim 0: ``x [total_N, ...] -> Tensor[B, ...]``."""
    if num_segments < 0:
        raise ValueError(f"num_segments must be >= 0, got {num_segments}")
    if seg_ids.ndim != 1 or seg_ids.shape[0] != x.shape[0]:
        raise ValueError(
            f"seg_ids must have shape ({x.shape[0]},), got {tuple(seg_ids.shape)}"
        )
    if seg_ids.dtype != torch.int64:
        seg_ids = seg_ids.to(torch.int64)
    out = x.new_zeros((int(num_segments), *x.shape[1:]))
    if x.shape[0] == 0 or num_segments == 0:
        if x.requires_grad:
            out = out + (x.sum() * 0.0)
        return out
    return out.index_add(0, seg_ids, x)


def segment_mean(x: Tensor, seg_ids: Tensor, lengths: Tensor) -> Tensor:
    """Compute exact segmented mean over dim 0: ``x [total_N, ...] -> Tensor[B, ...]``."""
    if lengths.ndim != 1:
        raise ValueError(f"lengths must be 1-D, got shape {tuple(lengths.shape)}")
    num_segments = int(lengths.shape[0])
    work = x if x.is_floating_point() else x.float()
    summed = segment_sum(work, seg_ids, num_segments)
    if num_segments == 0:
        return summed
    denom = lengths.clamp(min=1).to(dtype=summed.dtype)
    if summed.ndim > 1:
        denom = denom.view(num_segments, *([1] * (summed.ndim - 1)))
    return summed / denom


def segment_max(x: Tensor, seg_ids: Tensor, num_segments: int) -> Tensor:
    """Compute exact segmented maximum over dim 0: ``x [total_N, ...] -> Tensor[B, ...]``.

    Uses out-of-place ``scatter_reduce(..., reduce='amax', include_self=False)``, which
    splits gradients evenly across tied maxima matching ``torch.amax``.
    """
    if num_segments < 0:
        raise ValueError(f"num_segments must be >= 0, got {num_segments}")
    if seg_ids.ndim != 1 or seg_ids.shape[0] != x.shape[0]:
        raise ValueError(
            f"seg_ids must have shape ({x.shape[0]},), got {tuple(seg_ids.shape)}"
        )
    if seg_ids.dtype != torch.int64:
        seg_ids = seg_ids.to(torch.int64)
    out = x.new_zeros((int(num_segments), *x.shape[1:]))
    if x.shape[0] == 0 or num_segments == 0:
        if x.requires_grad:
            out = out + (x.sum() * 0.0)
        return out
    index = seg_ids
    if x.ndim > 1:
        index = seg_ids.view(-1, *([1] * (x.ndim - 1))).expand_as(x)
    return out.scatter_reduce(0, index, x, reduce="amax", include_self=False)


def segment_argmax(flat_vals: Tensor, offsets: Tensor) -> Tensor:
    """Return local argmax index ``[B]`` (int64, first-index tie break) per CSR segment."""
    if flat_vals.ndim != 1:
        raise ValueError(f"flat_vals must be 1-D, got shape {tuple(flat_vals.shape)}")
    offsets = _normalize_offsets(offsets)
    total_n = int(flat_vals.shape[0])
    seg_ids, lengths = offsets_to_seg_ids(offsets, total_n=total_n)
    num_segments = int(lengths.shape[0])
    if num_segments == 0:
        return offsets.new_empty((0,), dtype=torch.int64)
    seg_max = segment_max(flat_vals, seg_ids, num_segments)
    is_max = flat_vals == seg_max[seg_ids]
    global_pos = torch.arange(total_n, device=flat_vals.device, dtype=torch.int64)
    sentinel = torch.full_like(global_pos, total_n)
    masked_pos = torch.where(is_max, global_pos, sentinel)
    best_global = torch.full(
        (num_segments,), total_n, device=flat_vals.device, dtype=torch.int64
    ).scatter_reduce(0, seg_ids, masked_pos, reduce="amin", include_self=False)
    local_idx = best_global - offsets[:-1]
    # Unconditional bounds invariant: if NaN poisons comparisons (best_global == total_n >= offsets[1:])
    # or segment is a singleton, fall back to 0 so downstream gather never triggers a CUDA OOB assert.
    invalid_or_singleton = (
        (best_global < offsets[:-1]) | (best_global >= offsets[1:]) | (lengths == 1)
    )
    return torch.where(invalid_or_singleton, torch.zeros_like(local_idx), local_idx)


def segment_log_softmax(flat_logits: Tensor, offsets: Tensor) -> Tensor:
    """Numerically stable segmented log-softmax along dim 0 (supports 1-D or multi-column).

    Subtracts per-segment detached max before exponentiation, avoiding overflow/underflow
    even at extreme logits (e.g. ``+-1e4``) while preserving exact gradients.
    """
    if flat_logits.ndim < 1:
        raise ValueError(
            f"flat_logits must be at least 1-D, got shape {tuple(flat_logits.shape)}"
        )
    offsets = _normalize_offsets(offsets)
    total_n = int(flat_logits.shape[0])
    seg_ids, lengths = offsets_to_seg_ids(offsets, total_n=total_n)
    num_segments = int(lengths.shape[0])
    if num_segments == 0:
        return flat_logits.clone()

    orig_dtype = flat_logits.dtype
    work = (
        flat_logits.float()
        if orig_dtype in (torch.float16, torch.bfloat16)
        else flat_logits
    )
    # Mathematically d(log_softmax)/d(shift) == 0; detaching seg_max avoids noisy cancellation.
    seg_max = segment_max(work, seg_ids, num_segments).detach()
    shifted = work - seg_max[seg_ids]
    sum_exp = segment_sum(torch.exp(shifted), seg_ids, num_segments)
    log_sum_exp = torch.log(sum_exp)
    log_probs = shifted - log_sum_exp[seg_ids]
    return log_probs.to(orig_dtype)


def segment_softmax(flat_logits: Tensor, offsets: Tensor) -> Tensor:
    """Numerically stable segmented softmax along dim 0 (supports 1-D or multi-column)."""
    if flat_logits.ndim < 1:
        raise ValueError(
            f"flat_logits must be at least 1-D, got shape {tuple(flat_logits.shape)}"
        )
    offsets = _normalize_offsets(offsets)
    total_n = int(flat_logits.shape[0])
    seg_ids, lengths = offsets_to_seg_ids(offsets, total_n=total_n)
    num_segments = int(lengths.shape[0])
    if num_segments == 0:
        return flat_logits.clone()

    orig_dtype = flat_logits.dtype
    work = (
        flat_logits.float()
        if orig_dtype in (torch.float16, torch.bfloat16)
        else flat_logits
    )
    seg_max = segment_max(work, seg_ids, num_segments).detach()
    exp_shifted = torch.exp(work - seg_max[seg_ids])
    sum_exp = segment_sum(exp_shifted, seg_ids, num_segments)
    probs = exp_shifted / sum_exp[seg_ids]
    return probs.to(orig_dtype)


def segment_entropy_and_norm_entropy(
    flat_logits: Tensor,
    offsets: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute ``(raw_entropy [B], norm_entropy [B], decision_mask [B])`` over CSR segments.

    For forced single-action steps (``lengths[t] == 1``):
    - ``raw_entropy[t] == 0.0``
    - ``norm_entropy[t] == 0.0``
    - ``decision_mask[t] == 0.0``
    - Zero ``0/0`` (NaN) or Inf in both forward and backward passes.

    For multi-action steps (``lengths[t] > 1``):
    - ``norm_entropy[t] = raw_entropy[t] / log(lengths[t]) in [0, 1]``
    - ``decision_mask[t] == 1.0``
    """
    if flat_logits.ndim != 1:
        raise ValueError(
            f"flat_logits must be 1-D [total_N], got shape {tuple(flat_logits.shape)}"
        )
    offsets = _normalize_offsets(offsets)
    total_n = int(flat_logits.shape[0])
    seg_ids, lengths = offsets_to_seg_ids(offsets, total_n=total_n)
    num_segments = int(lengths.shape[0])
    orig_dtype = flat_logits.dtype

    if num_segments == 0:
        empty = flat_logits.new_empty((0,), dtype=orig_dtype)
        if flat_logits.requires_grad:
            zero_link = flat_logits.sum() * 0.0
            return empty + zero_link, empty + zero_link, empty.clone()
        return empty, empty.clone(), empty.clone()

    work_dtype = (
        torch.float32
        if orig_dtype in (torch.float16, torch.bfloat16)
        else orig_dtype
    )
    work = flat_logits.to(work_dtype)
    # Use H = log(Z) - sum(p * shifted) where shifted = x - max(x) <= 0.
    # Algebraically identical to -sum(p * log_p) with exact gradients, while avoiding
    # sequential float32 summation drift on large uniform segments (e.g. N=1400).
    seg_max = segment_max(work, seg_ids, num_segments).detach()
    shifted = work - seg_max[seg_ids]
    exp_shifted = torch.exp(shifted)
    sum_exp = segment_sum(exp_shifted, seg_ids, num_segments)
    log_sum_exp = torch.log(sum_exp)
    probs = exp_shifted / sum_exp[seg_ids]
    # Zero out shifted where probs == 0 to avoid 0 * (-inf) = NaN in forward/backward.
    safe_shifted = shifted.masked_fill(probs == 0, 0.0)
    raw_entropy = log_sum_exp - segment_sum(probs * safe_shifted, seg_ids, num_segments)
    decision_mask = (lengths > 1).to(work_dtype)
    # Strictly zero forced steps and keep denominator >= log(2) > 0 to avoid 0/0 in autograd.
    raw_entropy = (raw_entropy * decision_mask) + 0.0
    safe_log_n = torch.log(lengths.clamp(min=2).to(work_dtype))
    norm_entropy = ((raw_entropy / safe_log_n) * decision_mask) + 0.0

    return (
        raw_entropy.to(orig_dtype),
        norm_entropy.to(orig_dtype),
        decision_mask.to(orig_dtype),
    )


def segment_gather_chosen(
    flat_vals: Tensor,
    offsets: Tensor,
    local_idx: Tensor,
    *,
    check_bounds: bool = True,
) -> Tensor:
    """Gather chosen element per segment: ``flat_vals [total_N, ...] -> Tensor[B, ...]``."""
    offsets = _normalize_offsets(offsets)
    if local_idx.ndim != 1:
        raise ValueError(f"local_idx must be 1-D [B], got shape {tuple(local_idx.shape)}")
    num_segments = int(offsets.shape[0]) - 1
    if int(local_idx.shape[0]) != num_segments:
        raise ValueError(
            f"local_idx length ({int(local_idx.shape[0])}) must match num_segments ({num_segments})"
        )
    if local_idx.dtype != torch.int64:
        local_idx = local_idx.to(torch.int64)
    if num_segments == 0:
        return flat_vals[:0]

    if check_bounds:
        lengths = offsets[1:] - offsets[:-1]
        if bool(((local_idx < 0) | (local_idx >= lengths)).any().item()):
            raise IndexError("local_idx out of bounds for one or more CSR segments")
        global_idx = offsets[:-1] + local_idx
        if bool(((global_idx < 0) | (global_idx >= flat_vals.shape[0])).any().item()):
            raise IndexError("computed global index out of bounds for flat_vals")
    else:
        global_idx = offsets[:-1] + local_idx

    return flat_vals[global_idx]


def segment_sample(
    flat_logits: Tensor,
    offsets: Tensor,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample one action per CSR segment without padding.

    Returns ``(local_idx [B] int64, logp [B] float)`` where:
    - If ``temperature <= 0``: deterministic argmax per segment, ``logp`` is the unscaled
      policy log-probability of the argmax action (exact ``0.0`` when ``N_t == 1``).
    - If ``temperature > 0``: exact categorical sample via Exponential/Gumbel-Max trick on
      ``flat_logits / temperature``, ``logp`` is the chosen log-probability under that
      sampling distribution (exact ``0.0`` when ``N_t == 1``).
    - When ``N_t == 1``: guaranteed exact ``local_idx == 0`` and ``logp == 0.0``.
    """
    if flat_logits.ndim != 1:
        raise ValueError(
            f"flat_logits must be 1-D [total_N], got shape {tuple(flat_logits.shape)}"
        )
    offsets = _normalize_offsets(offsets)
    total_n = int(flat_logits.shape[0])
    lengths = offsets[1:] - offsets[:-1]
    num_segments = int(lengths.shape[0])
    orig_dtype = flat_logits.dtype

    if num_segments == 0:
        return (
            offsets.new_empty((0,), dtype=torch.int64),
            flat_logits[:0],
        )

    work_dtype = (
        torch.float32
        if orig_dtype in (torch.float16, torch.bfloat16)
        else orig_dtype
    )
    work_logits = flat_logits.to(work_dtype)

    if temperature <= 0.0:
        log_probs_work = segment_log_softmax(work_logits, offsets)
        with torch.no_grad():
            local_idx = segment_argmax(work_logits.detach(), offsets)
    else:
        scaled_work = (
            work_logits if temperature == 1.0 else (work_logits / float(temperature))
        )
        log_probs_work = segment_log_softmax(scaled_work, offsets)
        with torch.no_grad():
            # If E ~ Exp(1), then -log(E) ~ Gumbel(0, 1); argmax(log_p + G) is exact categorical.
            exp_noise = torch.empty(
                (total_n,), device=flat_logits.device, dtype=work_dtype
            ).exponential_(1.0, generator=generator)
            exp_noise.clamp_(min=torch.finfo(work_dtype).tiny)
            gumbel = -torch.log(exp_noise)
            perturbed = log_probs_work.detach() + gumbel
            local_idx = segment_argmax(perturbed, offsets)

    logp_work = segment_gather_chosen(
        log_probs_work, offsets, local_idx, check_bounds=False
    )
    # Enforce exact 0.0 (avoid -0.0) on finite singleton segments; keep NaN visible to Watchdog.
    singleton = lengths == 1
    if not flat_logits.requires_grad:
        local_idx = torch.where(singleton, torch.zeros_like(local_idx), local_idx)
        logp_work = torch.where(
            singleton & torch.isfinite(logp_work),
            torch.zeros_like(logp_work),
            logp_work,
        )
    else:
        finite_singleton = singleton & torch.isfinite(logp_work.detach())
        mask = (~finite_singleton).to(logp_work.dtype)
        logp_work = (logp_work * mask) + 0.0
    return local_idx, logp_work.to(orig_dtype)


def segment_sample_mixed_temp(
    flat_logits: Tensor,
    offsets: Tensor,
    temps: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Vectorized per-segment mixed-temperature CSR sampler with zero CUDA host sync.

    Always computes strictly in ``torch.float32`` (even for ``bfloat16`` / ``float16``
    logits) and matches ``shm_inference_server._sample_group_mixed_temperatures``:
      - ``temps[i] <= 0.0``: deterministic argmax on unscaled logits; ``logp`` under
        unscaled ``segment_log_softmax``.
      - ``temps[i] > 0.0``: Gumbel-Max categorical sample on ``logits / temps[i]``;
        ``logp`` under scaled ``segment_log_softmax``.
      - Singleton segment (``lengths[i] == 1``): strictly ``(0, 0.0)`` while preserving
        NaN visibility when ``flat_logits`` contains non-finite values.

    Returns ``(local_idx [B] int64, logp [B] float32)``.
    """
    if flat_logits.ndim != 1:
        raise ValueError(
            f"flat_logits must be 1-D [total_N], got shape {tuple(flat_logits.shape)}"
        )
    offsets = _normalize_offsets(offsets)
    num_segments = int(offsets.shape[0]) - 1
    if temps.ndim != 1 or int(temps.shape[0]) != num_segments:
        raise ValueError(
            f"temps must be 1-D [{num_segments}], got shape {tuple(temps.shape)}"
        )

    device = flat_logits.device
    if num_segments == 0:
        return (
            torch.empty((0,), device=device, dtype=torch.int64),
            torch.empty((0,), device=device, dtype=torch.float32),
        )

    if offsets.device != device:
        offsets = offsets.to(device=device)

    total_n = int(flat_logits.shape[0])
    with torch.amp.autocast(device_type=device.type, enabled=False):
        work_logits = (
            flat_logits if flat_logits.dtype == torch.float32 else flat_logits.float()
        )
        temps_f32 = (
            temps
            if (temps.device == device and temps.dtype == torch.float32)
            else temps.to(device=device, dtype=torch.float32)
        )

        seg_ids, lengths = offsets_to_seg_ids(offsets, total_n=total_n)
        is_greedy = temps_f32 <= 0.0
        safe_temps = torch.where(is_greedy, torch.ones_like(temps_f32), temps_f32)
        scaled_logits = work_logits / safe_temps[seg_ids]
        log_probs = segment_log_softmax(scaled_logits, offsets)

        with torch.no_grad():
            greedy_idx = segment_argmax(work_logits.detach(), offsets)
            if generator is not None and generator.device != device:
                exp_noise = (
                    torch.empty(
                        (total_n,), device=generator.device, dtype=torch.float32
                    )
                    .exponential_(1.0, generator=generator)
                    .to(device=device)
                )
            else:
                exp_noise = torch.empty(
                    (total_n,), device=device, dtype=torch.float32
                ).exponential_(1.0, generator=generator)
            exp_noise.clamp_(min=torch.finfo(torch.float32).tiny)
            gumbel = -torch.log(exp_noise)
            sample_idx = segment_argmax(log_probs.detach() + gumbel, offsets)
            local_idx = torch.where(is_greedy, greedy_idx, sample_idx)

        logp = segment_gather_chosen(
            log_probs, offsets, local_idx, check_bounds=False
        )
        singleton = lengths == 1
        local_idx = torch.where(singleton, torch.zeros_like(local_idx), local_idx)
        if not work_logits.requires_grad:
            logp = torch.where(
                singleton & torch.isfinite(logp),
                torch.zeros_like(logp),
                logp,
            )
        else:
            finite_singleton = singleton & torch.isfinite(logp.detach())
            mask = (~finite_singleton).to(torch.float32)
            logp = (logp * mask) + 0.0

        return local_idx, logp


__all__ = [
    "offsets_to_seg_ids",
    "segment_argmax",
    "segment_entropy_and_norm_entropy",
    "segment_gather_chosen",
    "segment_log_softmax",
    "segment_max",
    "segment_mean",
    "segment_sample",
    "segment_sample_mixed_temp",
    "segment_softmax",
    "segment_sum",
    "validate_offsets",
]
