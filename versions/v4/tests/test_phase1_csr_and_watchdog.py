"""Comprehensive pytest suite for DanKS v4 Phase 1B:
- Zero-padding CSR segmented primitives (forward & backward parity < 1e-5, CPU & CUDA)
- Variable-length CSRRolloutBuffer, per-seat gamma=1.0 GAE, and action-budget minibatch packer
- 67%/33% wild-partner vs self-play EpisodeModeScheduler
- 6-breaker TrainingWatchdog + resume round-trip + AtomicCheckpointManager protected best_model.pt
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

V4_ROOT = Path(__file__).resolve().parents[1]
if str(V4_ROOT) not in sys.path:
    sys.path.insert(0, str(V4_ROOT))

from DanKS_v4.rl import (  # noqa: E402
    AtomicCheckpointManager,
    CSRRolloutBuffer,
    EpisodeModeScheduler,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
    TrainingWatchdog,
    WatchdogConfig,
    capture_rng_state,
    compute_action_change_rate,
    offsets_to_seg_ids,
    restore_rng_state,
    segment_argmax,
    segment_entropy_and_norm_entropy,
    segment_gather_chosen,
    segment_log_softmax,
    segment_max,
    segment_mean,
    segment_sample,
    segment_softmax,
    segment_sum,
    validate_offsets,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
RAGGED_LENGTHS = [1, 2, 7, 1, 128, 1400, 3]


def _make_offsets(lengths: list[int], device: str) -> torch.Tensor:
    arr = [0]
    for n in lengths:
        arr.append(arr[-1] + n)
    return torch.tensor(arr, dtype=torch.int64, device=device)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ===========================================================================
# 1. CSR Segmented Ops: Forward & Backward Numerical Parity (< 1e-5)
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_offsets_to_seg_ids_and_validation(device: str) -> None:
    offsets = _make_offsets(RAGGED_LENGTHS, device)
    validate_offsets(offsets, total_n=sum(RAGGED_LENGTHS))
    seg_ids, lengths = offsets_to_seg_ids(offsets, total_n=sum(RAGGED_LENGTHS))
    seg_ids_auto, lengths_auto = offsets_to_seg_ids(offsets)

    assert torch.equal(seg_ids, seg_ids_auto)
    assert torch.equal(lengths, lengths_auto)
    assert lengths.tolist() == RAGGED_LENGTHS
    expected = [i for i, n in enumerate(RAGGED_LENGTHS) for _ in range(n)]
    assert seg_ids.tolist() == expected

    # Empty batch B=0
    empty_off = torch.tensor([0], dtype=torch.int64, device=device)
    e_seg, e_len = offsets_to_seg_ids(empty_off)
    assert e_seg.numel() == 0 and e_len.numel() == 0

    # Invalid offsets rejected by validate_offsets
    with pytest.raises(ValueError):
        validate_offsets(torch.tensor([1, 3], dtype=torch.int64, device=device))
    with pytest.raises(ValueError):
        validate_offsets(torch.tensor([0, 2, 2], dtype=torch.int64, device=device))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("trailing_shape", [(), (5,), (2, 3)])
def test_segment_sum_and_mean_forward_backward_parity(
    device: str, dtype: torch.dtype, trailing_shape: tuple[int, ...]
) -> None:
    torch.manual_seed(101)
    offsets = _make_offsets(RAGGED_LENGTHS, device)
    total_n = sum(RAGGED_LENGTHS)
    num_seg = len(RAGGED_LENGTHS)
    seg_ids, lengths = offsets_to_seg_ids(offsets, total_n=total_n)

    x_csr = torch.randn(
        (total_n, *trailing_shape), device=device, dtype=dtype, requires_grad=True
    )
    x_ref = x_csr.detach().clone().requires_grad_(True)
    w_sum = torch.randn((num_seg, *trailing_shape), device=device, dtype=dtype)
    w_mean = torch.randn((num_seg, *trailing_shape), device=device, dtype=dtype)

    out_sum_csr = segment_sum(x_csr, seg_ids, num_seg)
    out_mean_csr = segment_mean(x_csr, seg_ids, lengths)
    loss_csr = (out_sum_csr * w_sum).sum() + (out_mean_csr * w_mean).sum()
    loss_csr.backward()

    ref_sums = []
    ref_means = []
    for i in range(num_seg):
        s, e = int(offsets[i]), int(offsets[i + 1])
        seg = x_ref[s:e]
        ref_sums.append(seg.sum(dim=0))
        ref_means.append(seg.mean(dim=0))
    out_sum_ref = torch.stack(ref_sums, dim=0)
    out_mean_ref = torch.stack(ref_means, dim=0)
    loss_ref = (out_sum_ref * w_sum).sum() + (out_mean_ref * w_mean).sum()
    loss_ref.backward()

    if dtype == torch.float64:
        assert (out_sum_csr - out_sum_ref).abs().max().item() < 1e-12
        assert (out_mean_csr - out_mean_ref).abs().max().item() < 1e-12
        assert (x_csr.grad - x_ref.grad).abs().max().item() < 1e-12
    else:
        # On N=1400, float32 sum magnitudes reach ~50-90 where sequential vs tree
        # reduction differs by ~1-3 ULPs (~5e-7 relative); rtol=1e-5 verifies parity.
        assert torch.allclose(out_sum_csr, out_sum_ref, rtol=1e-5, atol=1e-5)
        assert (out_mean_csr - out_mean_ref).abs().max().item() < 1e-5
        assert (x_csr.grad - x_ref.grad).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("trailing_shape", [(), (4,)])
def test_segment_max_ties_and_extreme_forward_backward_parity(
    device: str, dtype: torch.dtype, trailing_shape: tuple[int, ...]
) -> None:
    torch.manual_seed(202)
    lengths_list = [1, 2, 7, 128, 1400, 4]
    offsets = _make_offsets(lengths_list, device)
    total_n = sum(lengths_list)
    num_seg = len(lengths_list)
    seg_ids, _ = offsets_to_seg_ids(offsets, total_n=total_n)

    base = torch.randn((total_n, *trailing_shape), device=device, dtype=torch.float32) * 10.0
    # Inject deliberate ties & extreme values (+/-1000) across segments.
    base[1] = 1000.0
    base[2] = 1000.0  # 2-way tie in N=2 segment
    base[3] = -1000.0
    base[4] = -1000.0
    base[5] = -1000.0  # tie in N=7 segment
    base[3:10] = torch.clamp(base[3:10], max=-1000.0)
    # 3-way tie inside the N=1400 segment
    s_big = int(offsets[4])
    base[s_big + 10] = 500.0
    base[s_big + 500] = 500.0
    base[s_big + 1399] = 500.0

    x_csr = base.to(dtype).detach().clone().requires_grad_(True)
    x_ref = base.to(dtype).detach().clone().requires_grad_(True)
    grad_w = torch.randn((num_seg, *trailing_shape), device=device, dtype=dtype)

    out_csr = segment_max(x_csr, seg_ids, num_seg)
    (out_csr * grad_w).sum().backward()

    ref_maxes = [
        torch.amax(x_ref[int(offsets[i]) : int(offsets[i + 1])], dim=0)
        for i in range(num_seg)
    ]
    out_ref = torch.stack(ref_maxes, dim=0)
    (out_ref * grad_w).sum().backward()

    assert torch.isfinite(out_csr).all()
    assert torch.isfinite(x_csr.grad).all()
    tol = 1e-5 if dtype == torch.float32 else 1e-3
    assert (out_csr - out_ref).abs().max().item() < tol
    assert (x_csr.grad - x_ref.grad).abs().max().item() < tol


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("extreme_scale", [1.0, 1000.0, 10000.0])
def test_segment_log_softmax_and_softmax_forward_backward_parity(
    device: str, extreme_scale: float
) -> None:
    torch.manual_seed(303)
    offsets = _make_offsets(RAGGED_LENGTHS, device)
    total_n = sum(RAGGED_LENGTHS)
    num_seg = len(RAGGED_LENGTHS)

    # 1D logits (policy head) + extreme values
    raw_1d = torch.randn(total_n, device=device) * extreme_scale
    if extreme_scale >= 1000.0:
        # Put both +scale and -scale inside same segment
        raw_1d[1] = extreme_scale
        raw_1d[2] = -extreme_scale
        raw_1d[3] = extreme_scale
        raw_1d[4] = extreme_scale  # tied extreme max
    w_lp = torch.randn(total_n, device=device)
    w_p = torch.randn(total_n, device=device)

    x_csr = raw_1d.clone().requires_grad_(True)
    x_ref = raw_1d.clone().requires_grad_(True)

    lp_csr = segment_log_softmax(x_csr, offsets)
    p_csr = segment_softmax(x_csr, offsets)
    ((lp_csr * w_lp).sum() + (p_csr * w_p).sum()).backward()

    lp_ref_parts = []
    p_ref_parts = []
    for i in range(num_seg):
        s, e = int(offsets[i]), int(offsets[i + 1])
        seg = x_ref[s:e]
        lp_ref_parts.append(F.log_softmax(seg, dim=0))
        p_ref_parts.append(F.softmax(seg, dim=0))
    lp_ref = torch.cat(lp_ref_parts, dim=0)
    p_ref = torch.cat(p_ref_parts, dim=0)
    ((lp_ref * w_lp).sum() + (p_ref * w_p).sum()).backward()

    assert torch.isfinite(lp_csr).all()
    assert torch.isfinite(p_csr).all()
    assert torch.isfinite(x_csr.grad).all()
    assert (lp_csr - lp_ref).abs().max().item() < 1e-5
    assert (p_csr - p_ref).abs().max().item() < 1e-5
    assert (x_csr.grad - x_ref.grad).abs().max().item() < 1e-5

    # Verify per-segment probability sums == 1.0
    seg_ids, _ = offsets_to_seg_ids(offsets, total_n=total_n)
    prob_sums = segment_sum(p_csr.detach(), seg_ids, num_seg)
    assert (prob_sums - 1.0).abs().max().item() < 1e-5

    # Multi-column [total_N, 4] support for SingleQueryAttnPool
    raw_2d = torch.randn(total_n, 4, device=device) * min(extreme_scale, 1000.0)
    w_2d = torch.randn_like(raw_2d)
    a_csr = raw_2d.clone().requires_grad_(True)
    a_ref = raw_2d.clone().requires_grad_(True)

    sm_csr = segment_softmax(a_csr, offsets)
    (sm_csr * w_2d).sum().backward()

    sm_ref = torch.cat(
        [F.softmax(a_ref[int(offsets[i]) : int(offsets[i + 1])], dim=0) for i in range(num_seg)],
        dim=0,
    )
    (sm_ref * w_2d).sum().backward()

    assert torch.isfinite(sm_csr).all() and torch.isfinite(a_csr.grad).all()
    assert (sm_csr - sm_ref).abs().max().item() < 1e-5
    assert (a_csr.grad - a_ref.grad).abs().max().item() < 1e-5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ["normal", "extreme", "uniform"])
def test_segment_entropy_and_norm_entropy_parity_and_singleton_safety(
    device: str, mode: str
) -> None:
    torch.manual_seed(404)
    offsets = _make_offsets(RAGGED_LENGTHS, device)
    total_n = sum(RAGGED_LENGTHS)
    num_seg = len(RAGGED_LENGTHS)

    if mode == "normal":
        raw = torch.randn(total_n, device=device) * 2.0
    elif mode == "extreme":
        raw = torch.randn(total_n, device=device) * 1000.0
        raw[0] = 1000.0  # N=1 singleton with extreme logit
        raw[1] = 1000.0
        raw[2] = -1000.0  # N=2 deterministic peak
    else:
        raw = torch.zeros(total_n, device=device)

    x_csr = raw.clone().requires_grad_(True)
    x_ref = raw.clone().requires_grad_(True)
    w_raw = torch.randn(num_seg, device=device)
    w_norm = torch.randn(num_seg, device=device)

    raw_h_csr, norm_h_csr, mask_csr = segment_entropy_and_norm_entropy(x_csr, offsets)
    loss_csr = (raw_h_csr * w_raw).sum() + (norm_h_csr * w_norm).sum()
    loss_csr.backward()

    ref_raw = []
    ref_norm = []
    ref_mask = []
    for i, n in enumerate(RAGGED_LENGTHS):
        s, e = int(offsets[i]), int(offsets[i + 1])
        if n == 1:
            z = x_ref[s:e].sum() * 0.0
            ref_raw.append(z)
            ref_norm.append(z)
            ref_mask.append(0.0)
        else:
            lp = F.log_softmax(x_ref[s:e], dim=0)
            p = lp.exp()
            safe_lp = lp.masked_fill(p == 0, 0.0)
            h = -(p * safe_lp).sum()
            ref_raw.append(h)
            ref_norm.append(h / math.log(n))
            ref_mask.append(1.0)

    raw_h_ref = torch.stack(ref_raw)
    norm_h_ref = torch.stack(ref_norm)
    mask_ref = torch.tensor(ref_mask, device=device, dtype=x_ref.dtype)
    loss_ref = (raw_h_ref * w_raw).sum() + (norm_h_ref * w_norm).sum()
    loss_ref.backward()

    assert torch.isfinite(raw_h_csr).all()
    assert torch.isfinite(norm_h_csr).all()
    assert torch.isfinite(x_csr.grad).all()
    assert torch.equal(mask_csr, mask_ref)
    assert (raw_h_csr - raw_h_ref).abs().max().item() < 1e-5
    assert (norm_h_csr - norm_h_ref).abs().max().item() < 1e-5
    assert (x_csr.grad - x_ref.grad).abs().max().item() < 1e-5

    # Explicit N_t == 1 checks: exact 0.0 entropy, 0.0 norm_entropy, 0.0 mask, 0.0 gradient
    for i, n in enumerate(RAGGED_LENGTHS):
        if n == 1:
            assert raw_h_csr[i].item() == 0.0
            assert norm_h_csr[i].item() == 0.0
            assert mask_csr[i].item() == 0.0
            assert x_csr.grad[int(offsets[i])].item() == 0.0

    if mode == "uniform":
        for i, n in enumerate(RAGGED_LENGTHS):
            if n > 1:
                assert norm_h_csr[i].item() == pytest.approx(1.0, abs=1e-5)

    # All-singleton batch [1, 1, 1]: zero NaN/Inf in forward & backward
    single_off = _make_offsets([1, 1, 1], device)
    single_x = torch.tensor([10.0, -1000.0, 0.0], device=device, requires_grad=True)
    rh, nh, dm = segment_entropy_and_norm_entropy(single_x, single_off)
    (rh.sum() + nh.sum()).backward()
    assert torch.equal(rh, torch.zeros(3, device=device))
    assert torch.equal(nh, torch.zeros(3, device=device))
    assert torch.equal(dm, torch.zeros(3, device=device))
    assert torch.isfinite(single_x.grad).all()
    assert torch.equal(single_x.grad, torch.zeros(3, device=device))


@pytest.mark.parametrize("device", DEVICES)
def test_segment_gather_chosen_parity_and_bounds_check(device: str) -> None:
    torch.manual_seed(505)
    offsets = _make_offsets(RAGGED_LENGTHS, device)
    total_n = sum(RAGGED_LENGTHS)
    local_idx = torch.tensor(
        [0, 1, 6, 0, 100, 1399, 2], dtype=torch.int64, device=device
    )

    # 1D and 2D gather
    for shape in [(total_n,), (total_n, 8)]:
        v_csr = torch.randn(shape, device=device, requires_grad=True)
        v_ref = v_csr.detach().clone().requires_grad_(True)
        w = torch.randn((len(RAGGED_LENGTHS), *shape[1:]), device=device)

        g_csr = segment_gather_chosen(v_csr, offsets, local_idx)
        (g_csr * w).sum().backward()

        g_ref = torch.stack(
            [v_ref[int(offsets[i]) + int(local_idx[i])] for i in range(len(RAGGED_LENGTHS))],
            dim=0,
        )
        (g_ref * w).sum().backward()

        assert (g_csr - g_ref).abs().max().item() < 1e-5
        assert (v_csr.grad - v_ref.grad).abs().max().item() < 1e-5

    # Out-of-bounds checks
    vals = torch.zeros(total_n, device=device)
    bad_high = local_idx.clone()
    bad_high[0] = 1  # segment 0 has length 1
    with pytest.raises(IndexError):
        segment_gather_chosen(vals, offsets, bad_high)

    bad_neg = local_idx.clone()
    bad_neg[2] = -1
    with pytest.raises(IndexError):
        segment_gather_chosen(vals, offsets, bad_neg)


@pytest.mark.parametrize("device", DEVICES)
def test_segment_sample_deterministic_singleton_and_distribution(device: str) -> None:
    # 1. Deterministic argmax when temperature <= 0, including ties & N_t == 1
    offsets = _make_offsets([1, 4, 3, 1], device)
    logits = torch.tensor(
        [42.0, -1.0, 2.5, 2.5, 0.0, -5.0, -2.0, -9.0, -1000.0],
        device=device,
        dtype=torch.float32,
    )
    idx_det, logp_det = segment_sample(logits, offsets, temperature=0.0)
    assert idx_det.tolist() == [0, 1, 1, 0]  # tie at indices 1,2 -> first index 1
    assert logp_det[0].item() == 0.0
    assert logp_det[3].item() == 0.0
    expected_lp = segment_gather_chosen(segment_log_softmax(logits, offsets), offsets, idx_det)
    assert (logp_det - expected_lp).abs().max().item() < 1e-6

    # Negative temperature also behaves deterministically
    idx_neg, logp_neg = segment_sample(logits, offsets, temperature=-1.0)
    assert torch.equal(idx_neg, idx_det)
    assert torch.equal(logp_neg, logp_det)

    # 2. Stochastic sampling reproducibility with generator + exact N_t == 1
    gen1 = torch.Generator(device=device).manual_seed(777)
    gen2 = torch.Generator(device=device).manual_seed(777)
    idx1, lp1 = segment_sample(logits, offsets, temperature=1.0, generator=gen1)
    idx2, lp2 = segment_sample(logits, offsets, temperature=1.0, generator=gen2)
    assert torch.equal(idx1, idx2)
    assert torch.equal(lp1, lp2)
    assert idx1[0].item() == 0 and lp1[0].item() == 0.0
    assert idx1[3].item() == 0 and lp1[3].item() == 0.0

    # 3. Empirical categorical accuracy over 20,000 samples (vectorized single batch!)
    seg_logits = torch.tensor([0.2, 1.4, -0.5, 0.7], device=device)
    temp = 1.3
    true_probs = F.softmax(seg_logits / temp, dim=0)
    n_draws = 20_000
    rep_logits = seg_logits.repeat(n_draws)
    rep_offsets = torch.arange(0, (n_draws + 1) * 4, 4, dtype=torch.int64, device=device)
    gen = torch.Generator(device=device).manual_seed(12345)
    drawn, drawn_lp = segment_sample(rep_logits, rep_offsets, temperature=temp, generator=gen)
    counts = torch.bincount(drawn, minlength=4).float() / n_draws
    assert (counts - true_probs).abs().max().item() < 0.015
    expected_drawn_lp = F.log_softmax(seg_logits / temp, dim=0)[drawn]
    assert (drawn_lp - expected_drawn_lp).abs().max().item() < 1e-5

    # Verify segment_argmax directly
    assert segment_argmax(logits, offsets).tolist() == [0, 1, 1, 0]

    # 4. Autograd through segment_sample logp (including N_t == 1 -> exact 0 grad)
    logits_grad = logits.detach().clone().requires_grad_(True)
    gen_g = torch.Generator(device=device).manual_seed(99)
    idx_g, lp_g = segment_sample(logits_grad, offsets, temperature=1.0, generator=gen_g)
    lp_g.sum().backward()
    assert torch.isfinite(logits_grad.grad).all()
    assert logits_grad.grad[0].item() == 0.0
    assert logits_grad.grad[-1].item() == 0.0
    assert idx_g[0].item() == 0 and idx_g[-1].item() == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_csr_amp_fp16_bf16_stability(device: str, dtype: torch.dtype) -> None:
    """Verify AMP fp16/bf16 forward & backward produce zero NaN/Inf at +-1e4 and N_t==1."""
    offsets = _make_offsets([1, 2, 7, 1, 64], device)
    total_n = 1 + 2 + 7 + 1 + 64
    torch.manual_seed(606)
    raw = torch.randn(total_n, device=device, dtype=torch.float32) * 5.0
    raw[0] = 1e4
    raw[1] = 1e4
    raw[2] = -1e4
    x = raw.to(dtype).detach().clone().requires_grad_(True)

    lp = segment_log_softmax(x, offsets)
    p = segment_softmax(x, offsets)
    rh, nh, dm = segment_entropy_and_norm_entropy(x, offsets)
    (lp.sum() * 1e-4 + p.sum() + rh.sum() + nh.sum()).backward()

    assert lp.dtype == dtype and p.dtype == dtype
    assert rh.dtype == dtype and nh.dtype == dtype and dm.dtype == dtype
    assert torch.isfinite(lp).all()
    assert torch.isfinite(p).all()
    assert torch.isfinite(rh).all() and torch.isfinite(nh).all()
    assert torch.isfinite(x.grad).all()
    assert rh[0].item() == 0.0 and nh[0].item() == 0.0 and dm[0].item() == 0.0
    assert rh[3].item() == 0.0 and nh[3].item() == 0.0 and dm[3].item() == 0.0


# ===========================================================================
# 2. CSRRolloutBuffer: Per-Seat gamma=1.0 GAE & Action-Budget Minibatch Packer
# ===========================================================================


def _build_interleaved_buffer(
    *,
    seat1_reward_override: float = -1.0,
    forced_outlier_value: float = 0.0,
    state_dim: int = 17,
    action_dim: int = 9,
    full_state_dim: int = 31,
    history_len: int = 5,
    history_dim: int = 4,
) -> tuple[CSRRolloutBuffer, list[dict]]:
    """Construct a multi-episode, interleaved 4-seat rollout with ragged N_t including N_t==1."""
    rng = np.random.default_rng(2026)
    buf = CSRRolloutBuffer(
        state_dim=state_dim,
        action_dim=action_dim,
        full_state_dim=full_state_dim,
        history_len=history_len,
        history_dim=history_dim,
    )

    # Interleaved timeline across 2 episodes (ep 0 terminal, ep 1 has truncated seats)
    # Each tuple: (ep, seat, N_t, old_value, reward, done, next_value, partner_mode)
    timeline = [
        # Episode 0: 4 interleaved seats, all terminal at their last step
        (0, 0, 5, 0.10, 0.0, False, 0.0, PARTNER_MODE_WILD),
        (0, 1, 3, -0.20, 0.0, False, 0.0, PARTNER_MODE_WILD),
        (0, 2, 1, forced_outlier_value, 0.0, False, 0.0, PARTNER_MODE_WILD),  # N_t=1 forced!
        (0, 3, 4, -0.15, 0.0, False, 0.0, PARTNER_MODE_WILD),
        # Round 2 of ep 0 interleaved with start of ep 1
        (1, 0, 6, 0.30, 0.0, False, 0.0, PARTNER_MODE_SELFPLAY),
        (0, 0, 1, forced_outlier_value, 0.0, False, 0.0, PARTNER_MODE_WILD),  # N_t=1 forced!
        (0, 1, 2, -0.40, 0.0, False, 0.0, PARTNER_MODE_WILD),
        (1, 2, 8, 0.25, 0.0, False, 0.0, PARTNER_MODE_SELFPLAY),
        (0, 2, 7, 0.50, 0.0, False, 0.0, PARTNER_MODE_WILD),
        (0, 3, 2, -0.60, -1.0, True, 99.0, PARTNER_MODE_WILD),  # done=True MUST ignore next_value=99!
        # Round 3 of ep 0 (terminal)
        (0, 0, 3, 0.70, 1.0, True, 77.0, PARTNER_MODE_WILD),
        (0, 1, 4, -0.50, seat1_reward_override, True, 0.0, PARTNER_MODE_WILD),
        (0, 2, 2, 0.80, 1.0, True, 0.0, PARTNER_MODE_WILD),
        # Episode 1 continues and gets truncated (done=False) with non-zero next_value
        (1, 0, 12, 0.45, 0.0, False, 0.65, PARTNER_MODE_SELFPLAY),  # truncated bootstrap 0.65
        (1, 2, 1, 0.10, 0.0, False, 0.55, PARTNER_MODE_SELFPLAY),   # N_t=1 truncated bootstrap 0.55
    ]

    records = []
    for step_idx, (ep, seat, n_act, val, rew, done, nv, pmode) in enumerate(timeline):
        act = rng.standard_normal((n_act, action_dim)).astype(np.float32)
        # Stamp unique marker so minibatch slicing can verify exact action alignment
        act[:, 0] = float(step_idx)
        act[:, 1] = np.arange(n_act, dtype=np.float32)
        st = rng.standard_normal((state_dim,)).astype(np.float32)
        hist = rng.standard_normal((history_len, history_dim)).astype(np.float32)
        fst = rng.standard_normal((full_state_dim,)).astype(np.float32)
        chosen = n_act - 1
        b_dist = np.full((3, 16), 1.0 / 3.0, dtype=np.float32)
        b_mask = np.ones((16,), dtype=np.float32)
        b_bombs = np.zeros((6,), dtype=np.float32)

        buf.add(
            action_feats=act,
            state_feats=st,
            history=hist,
            full_state=fst,
            partner_mode=pmode,
            episode_id=ep,
            seat_id=seat,
            chosen_local_idx=chosen,
            old_logp=0.0 if n_act == 1 else -math.log(n_act),
            old_value=val,
            reward=rew,
            done=done,
            belief_dist=b_dist,
            belief_mask=b_mask,
            belief_bombs=b_bombs,
            next_value=nv,
        )
        records.append(
            {
                "idx": step_idx,
                "ep": ep,
                "seat": seat,
                "n_act": n_act,
                "val": val,
                "rew": rew,
                "done": done,
                "nv": nv,
                "act": act,
            }
        )
    return buf, records


def test_per_seat_gae_exact_hand_math_and_zero_cross_seat_bleeding() -> None:
    # 1. Exact hand-computed GAE check for gamma=1.0, gae_lambda=0.95
    buf, records = _build_interleaved_buffer(
        seat1_reward_override=-1.0, forced_outlier_value=0.25
    )
    res = buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=False)

    # Hand-compute (ep=0, seat=0): indices [0, 5, 10]
    # values=[0.10, 0.25, 0.70], rewards=[0, 0, 1.0], done=[F, F, T]
    lam = 0.95
    d2 = 1.0 + 0.0 - 0.70            # +0.30 (done=True ignores next_value=77.0!)
    d1 = 0.0 + 1.0 * 0.70 - 0.25     # +0.45
    d0 = 0.0 + 1.0 * 0.25 - 0.10     # +0.15
    gae2 = d2
    gae1 = d1 + lam * gae2
    gae0 = d0 + lam * gae1

    assert buf.raw_advantages[10] == pytest.approx(gae2, abs=1e-6)
    assert buf.raw_advantages[5] == pytest.approx(gae1, abs=1e-6)
    assert buf.raw_advantages[0] == pytest.approx(gae0, abs=1e-6)
    assert buf.returns[10] == pytest.approx(1.0, abs=1e-6)
    assert buf.returns[5] == pytest.approx(gae1 + 0.25, abs=1e-6)
    assert buf.returns[0] == pytest.approx(gae0 + 0.10, abs=1e-6)

    # Hand-compute truncated trajectory (ep=1, seat=0): indices [4, 13]
    # values=[0.30, 0.45], rewards=[0.0, 0.0], done=[F, F], next_value[13]=0.65
    td1 = 0.0 + 1.0 * 0.65 - 0.45    # +0.20
    td0 = 0.0 + 1.0 * 0.45 - 0.30    # +0.15
    tgae1 = td1
    tgae0 = td0 + lam * tgae1
    assert buf.raw_advantages[13] == pytest.approx(tgae1, abs=1e-6)
    assert buf.raw_advantages[4] == pytest.approx(tgae0, abs=1e-6)
    assert buf.returns[13] == pytest.approx(0.65, abs=1e-6)
    assert buf.returns[4] == pytest.approx(tgae0 + 0.30, abs=1e-6)

    # Verify bootstrap_values dict override on truncated trajectory (ep=1, seat=0)
    buf.compute_per_seat_gae(
        gamma=1.0,
        gae_lambda=0.95,
        normalize_adv=False,
        bootstrap_values={(1, 0): -0.80, (0, 0): 999.0},  # (0,0) is done=True -> MUST stay 0!
    )
    assert buf.returns[10] == pytest.approx(1.0, abs=1e-6)  # terminal still ignores bootstrap!
    assert buf.returns[13] == pytest.approx(-0.80, abs=1e-6)  # truncated uses override!

    # 2. Zero cross-seat bleeding: perturb seat 1 reward wildly and verify seat 0/2/3 unchanged
    buf_perturbed, _ = _build_interleaved_buffer(
        seat1_reward_override=+42.0, forced_outlier_value=0.25
    )
    buf_base, _ = _build_interleaved_buffer(
        seat1_reward_override=-1.0, forced_outlier_value=0.25
    )
    buf_base.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=False)
    buf_perturbed.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=False)

    for rec in records:
        idx = rec["idx"]
        if rec["ep"] == 0 and rec["seat"] == 1:
            assert buf_perturbed.raw_advantages[idx] != pytest.approx(
                buf_base.raw_advantages[idx]
            )
        else:
            assert buf_perturbed.raw_advantages[idx] == pytest.approx(
                buf_base.raw_advantages[idx], abs=1e-7
            )
            assert buf_perturbed.returns[idx] == pytest.approx(
                buf_base.returns[idx], abs=1e-7
            )

    # 3. gamma=1.0, lambda=1.0 assigns exact undiscounted terminal credit to step 0
    buf_mc, _ = _build_interleaved_buffer(
        seat1_reward_override=-1.0, forced_outlier_value=0.25
    )
    buf_mc.compute_per_seat_gae(gamma=1.0, gae_lambda=1.0, normalize_adv=False)
    # Seat 0 of ep 0 (indices 0, 5, 10) has terminal reward +1.0 -> every step return == 1.0!
    for i in (0, 5, 10):
        assert buf_mc.returns[i] == pytest.approx(1.0, abs=1e-6)
        assert buf_mc.raw_advantages[i] == pytest.approx(1.0 - buf_mc.old_value[i], abs=1e-6)
    # Seat 2 of ep 0 (indices 2, 8, 12) has terminal reward +1.0 -> step 0 return == 1.0!
    assert buf_mc.returns[2] == pytest.approx(1.0, abs=1e-6)
    # Seat 1 of ep 0 (indices 1, 6, 11) has terminal reward -1.0 -> step 0 return == -1.0!
    assert buf_mc.returns[1] == pytest.approx(-1.0, abs=1e-6)
    assert res["num_trajectories"] == 6


def test_per_seat_gae_excludes_forced_singleton_steps_from_normalization() -> None:
    # Give forced N_t==1 steps a massive outlier value (-500.0) so their raw_adv is ~+500.
    # Because decision_mask excludes N_t==1 steps from normalization, normalized advantages
    # of all N_t > 1 steps MUST match a buffer with normal forced values (0.25) when lambda=1.0
    # (note: with lambda=1.0 and gamma=1.0, forced step's old_value cancels out of earlier steps!).
    buf_normal, _ = _build_interleaved_buffer(forced_outlier_value=0.25)
    buf_extreme, _ = _build_interleaved_buffer(forced_outlier_value=-500.0)

    r1 = buf_normal.compute_per_seat_gae(gamma=1.0, gae_lambda=1.0, normalize_adv=True)
    r2 = buf_extreme.compute_per_seat_gae(gamma=1.0, gae_lambda=1.0, normalize_adv=True)

    mask = buf_extreme.decision_mask
    assert mask is not None
    assert not mask[2] and not mask[5] and not mask[14]  # all N_t == 1 steps
    assert r1["adv_mean"] == pytest.approx(r2["adv_mean"], abs=1e-5)
    assert r1["adv_std"] == pytest.approx(r2["adv_std"], abs=1e-5)

    # Decision steps have mean ~ 0 and std ~ 1, unaffected by forced outlier
    valid_adv = buf_extreme.advantages[mask]
    assert float(valid_adv.mean()) == pytest.approx(0.0, abs=1e-5)
    assert float(valid_adv.std()) == pytest.approx(1.0, abs=1e-4)
    assert np.allclose(buf_normal.advantages[mask], buf_extreme.advantages[mask], atol=1e-5)

    # Forced steps have normalized advantage == 0.0, while retaining exact critic returns
    assert np.all(buf_extreme.advantages[~mask] == 0.0)
    assert buf_extreme.returns[2] == pytest.approx(1.0, abs=1e-4)
    assert buf_extreme.returns[5] == pytest.approx(1.0, abs=1e-4)
    assert buf_extreme.returns[14] == pytest.approx(0.55, abs=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_action_budget_minibatches_completeness_budget_and_outlier(device: str) -> None:
    rng = np.random.default_rng(999)
    buf = CSRRolloutBuffer()  # dimension-agnostic auto-inference

    # Include varied lengths + ONE extreme outlier N_t=2500 > max_action_tokens=1024
    lengths = [1, 15, 200, 7, 512, 2500, 3, 64, 400, 1, 900, 12, 333, 50]
    raw_actions: list[np.ndarray] = []
    for i, n in enumerate(lengths):
        a = rng.standard_normal((n, 11)).astype(np.float32)
        a[:, 0] = float(i)
        a[:, 1] = np.arange(n, dtype=np.float32)
        raw_actions.append(a)
        buf.add(
            action_feats=a,
            state_feats=np.full((13,), float(i), dtype=np.float32),
            history=np.zeros((6, 3), dtype=np.float32),
            full_state=np.full((21,), float(i), dtype=np.float32),
            partner_mode=i % 2,
            episode_id=i // 4,
            seat_id=i % 4,
            chosen_local_idx=n - 1,
            old_logp=0.0 if n == 1 else -1.0,
            old_value=0.1 * i,
            reward=1.0 if i % 4 == 3 else 0.0,
            done=(i % 4 == 3),
        )

    buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=True)

    max_tokens = 1024
    max_steps = 4
    for shuffle, seed in [(False, None), (True, 11), (True, 22)]:
        visited: list[int] = []
        outlier_seen_solo = False
        for mb in buf.iter_action_budget_minibatches(
            max_action_tokens=max_tokens,
            max_steps=max_steps,
            shuffle=shuffle,
            seed=seed,
            device=device,
        ):
            assert mb.flat_actions.device.type == device
            assert mb.offsets.device.type == device
            assert mb.advantages is not None and mb.returns is not None
            assert mb.num_steps <= max_steps
            assert int(mb.offsets[0].item()) == 0
            assert int(mb.offsets[-1].item()) == mb.num_action_tokens

            step_ids = mb.step_indices.cpu().tolist()
            visited.extend(step_ids)

            if mb.num_action_tokens > max_tokens:
                # ONLY valid when batch is a single outlier step with N_t > max_action_tokens
                assert mb.num_steps == 1
                assert step_ids == [5]
                assert mb.num_action_tokens == 2500
                outlier_seen_solo = True
            else:
                assert mb.num_action_tokens <= max_tokens

            # Verify exact CSR action feature alignment for every step in minibatch
            fa_cpu = mb.flat_actions.cpu().numpy()
            off_cpu = mb.offsets.cpu().numpy()
            for local_i, orig_idx in enumerate(step_ids):
                s, e = int(off_cpu[local_i]), int(off_cpu[local_i + 1])
                np.testing.assert_allclose(fa_cpu[s:e], raw_actions[orig_idx], atol=0.0)
                assert float(mb.state_feats[local_i, 0].item()) == float(orig_idx)

        assert outlier_seen_solo
        assert sorted(visited) == list(range(len(lengths)))


def test_csr_buffer_add_batch_matches_single_add() -> None:
    rng = np.random.default_rng(321)
    buf_single = CSRRolloutBuffer()
    buf_batch = CSRRolloutBuffer()

    lens = [1, 4, 2, 9]
    acts = [rng.standard_normal((n, 6)).astype(np.float32) for n in lens]
    states = rng.standard_normal((4, 8)).astype(np.float32)
    hists = rng.standard_normal((4, 3, 5)).astype(np.float32)
    fulls = rng.standard_normal((4, 12)).astype(np.float32)
    pm = np.array([0, 1, 0, 1], dtype=np.int64)
    ep = np.array([0, 0, 1, 1], dtype=np.int64)
    seat = np.array([0, 2, 0, 2], dtype=np.int64)
    chosen = np.array([0, 3, 1, 5], dtype=np.int64)
    logp = np.array([0.0, -1.2, -0.7, -2.1], dtype=np.float32)
    val = np.array([0.1, 0.2, -0.1, 0.4], dtype=np.float32)
    rew = np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float32)
    done = np.array([False, True, False, True], dtype=np.bool_)

    for i in range(4):
        buf_single.add(
            action_feats=acts[i],
            state_feats=states[i],
            history=hists[i],
            full_state=fulls[i],
            partner_mode=int(pm[i]),
            episode_id=int(ep[i]),
            seat_id=int(seat[i]),
            chosen_local_idx=int(chosen[i]),
            old_logp=float(logp[i]),
            old_value=float(val[i]),
            reward=float(rew[i]),
            done=bool(done[i]),
        )

    buf_batch.add_batch(
        flat_actions=np.concatenate(acts, axis=0),
        lengths=np.asarray(lens, dtype=np.int64),
        state_feats=states,
        history=hists,
        full_state=fulls,
        partner_mode=pm,
        episode_id=ep,
        seat_id=seat,
        chosen_local_idx=chosen,
        old_logp=logp,
        old_value=val,
        reward=rew,
        done=done,
    )

    buf_single.finalize()
    buf_batch.finalize()
    assert len(buf_single) == len(buf_batch) == 4
    assert buf_single.total_action_tokens == buf_batch.total_action_tokens == sum(lens)
    np.testing.assert_array_equal(buf_single.flat_actions, buf_batch.flat_actions)
    np.testing.assert_array_equal(buf_single.offsets, buf_batch.offsets)
    np.testing.assert_array_equal(buf_single.state_feats, buf_batch.state_feats)
    np.testing.assert_array_equal(buf_single.done, buf_batch.done)


# ===========================================================================
# 3. EpisodeModeScheduler: Exact 67%/33% -> 50%/50% Trajectory Ratio
# ===========================================================================


def test_episode_mode_scheduler_50_50_and_54_46_and_resume() -> None:
    sched = EpisodeModeScheduler(target_wild_grad_ratio=0.50, seed=202604)
    assert sched.wild_game_prob == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert sched.self_play_game_prob == pytest.approx(1.0 / 3.0, abs=1e-12)

    modes = sched.sample_modes(3000)
    st = sched.stats()
    assert st["total_games"] == 3000
    assert st["wild_games"] == sum(1 for m in modes if m == PARTNER_MODE_WILD)
    assert st["self_play_games"] == sum(1 for m in modes if m == PARTNER_MODE_SELFPLAY)
    assert st["wild_trajectories"] == st["wild_games"] * 1
    assert st["self_play_trajectories"] == st["self_play_games"] * 2

    # Wild games ~ 66.7%, actual v4 seat-trajectories within 50.0% +/- 1.5%
    assert abs(st["observed_wild_game_ratio"] - (2.0 / 3.0)) < 0.02
    assert abs(st["observed_wild_trajectory_ratio"] - 0.50) < 0.015

    # Check configurable r=0.54 -> p_wild = 2*0.54 / 1.54 ~= 70.13%
    sched54 = EpisodeModeScheduler(target_wild_grad_ratio=0.54, seed=42)
    assert sched54.wild_game_prob == pytest.approx((2.0 * 0.54) / 1.54, abs=1e-12)
    sched54.sample_modes(3000)
    st54 = sched54.stats()
    assert abs(st54["observed_wild_trajectory_ratio"] - 0.54) < 0.015

    # Extreme ratios 0.0 and 1.0
    assert all(m == PARTNER_MODE_SELFPLAY for m in EpisodeModeScheduler(0.0, seed=1).sample_modes(50))
    assert all(m == PARTNER_MODE_WILD for m in EpisodeModeScheduler(1.0, seed=1).sample_modes(50))

    # state_dict / load_state_dict deterministic continuation
    saved = sched.state_dict()
    next_a = sched.sample_modes(100)
    sched_restored = EpisodeModeScheduler(target_wild_grad_ratio=0.10, seed=999)
    sched_restored.load_state_dict(saved)
    next_b = sched_restored.sample_modes(100)
    assert next_a == next_b
    assert sched_restored.stats() == sched.stats()


# ===========================================================================
# 4. TrainingWatchdog: All 6 Circuit Breakers + Resume Round-Trip
# ===========================================================================


def test_watchdog_breaker_1_nan_inf() -> None:
    wd = TrainingWatchdog()
    # Non-finite scalar loss
    d1 = wd.check_update(step=1, loss=float("nan"), grad_norm=1.0)
    assert d1.action == "halt" and "non_finite_loss" in d1.triggers
    # Non-finite grad_norm
    d2 = wd.check_update(step=2, loss=0.5, grad_norm=float("inf"))
    assert d2.action == "halt" and "non_finite_grad_norm" in d2.triggers
    # Non-finite logit tensor
    d3 = wd.check_update(step=3, logits=torch.tensor([1.0, float("-inf"), 2.0]))
    assert d3.action == "halt" and "non_finite_logits" in d3.triggers
    # Non-finite value tensor
    d4 = wd.check_update(step=4, values=torch.tensor([0.1, float("nan")]))
    assert d4.action == "halt" and "non_finite_values" in d4.triggers
    # Non-finite eval WR
    d5 = wd.check_eval(step=5, eval_wr=float("nan"))
    assert d5.action == "halt" and "non_finite_eval_wr" in d5.triggers


def test_watchdog_breaker_2_eval_wr_drawdown_and_max_rollbacks() -> None:
    cfg = WatchdogConfig(
        max_wr_drawdown=0.06,
        wr_drawdown_patience=2,
        max_plateau_evals=20,  # isolate drawdown breaker
        max_rollbacks=2,
        rollback_lr_factor=0.5,
    )
    wd = TrainingWatchdog(cfg)
    assert wd.check_eval(step=10, eval_wr=0.60).action == "continue"

    # Single dip warns, then recovery resets streak
    d = wd.check_eval(step=20, eval_wr=0.53)  # drop 0.07 >= 0.06, streak 1
    assert d.action == "warn" and "eval_wr_drawdown_warn" in d.triggers
    d = wd.check_eval(step=30, eval_wr=0.58)  # recovered -> streak 0
    assert d.action == "continue"

    # Two consecutive drops -> rollback #1
    assert wd.check_eval(step=40, eval_wr=0.53).action == "warn"
    d = wd.check_eval(step=50, eval_wr=0.52)
    assert d.action == "rollback_and_reduce_lr"
    assert "eval_wr_drawdown" in d.triggers
    assert d.metrics["rollback_lr_factor"] == 0.5
    assert wd.rollbacks_used == 1

    # Two more consecutive drops -> rollback #2
    assert wd.check_eval(step=60, eval_wr=0.53).action == "warn"
    d = wd.check_eval(step=70, eval_wr=0.52)
    assert d.action == "rollback_and_reduce_lr"
    assert wd.rollbacks_used == 2

    # Third failure after max_rollbacks exhausted -> HALT
    assert wd.check_eval(step=80, eval_wr=0.53).action == "warn"
    d = wd.check_eval(step=90, eval_wr=0.52)
    assert d.action == "halt"
    assert "eval_wr_drawdown" in d.triggers
    assert "max_rollbacks_exceeded" in d.triggers


def test_watchdog_breaker_3_plateau_stall() -> None:
    cfg = WatchdogConfig(
        max_plateau_evals=6,
        min_plateau_gain=0.005,
        max_wr_drawdown=0.20,
    )
    wd = TrainingWatchdog(cfg)
    assert wd.check_eval(step=1, eval_wr=0.550).action == "continue"

    # 5 evals with < 0.005 gain: still continuing
    for k in range(1, 6):
        d = wd.check_eval(step=k + 1, eval_wr=0.550 + 0.0005 * k)  # max +0.0025 < 0.005
        assert d.action == "continue"
        assert wd.evals_since_best == k

    # Meaningful gain (+0.006 >= 0.005) resets plateau counter!
    d = wd.check_eval(step=7, eval_wr=0.556)
    assert d.action == "continue"
    assert wd.evals_since_best == 0

    # Now 6 consecutive flat evals -> HALT
    for k in range(1, 6):
        assert wd.check_eval(step=7 + k, eval_wr=0.558).action == "continue"
    d_halt = wd.check_eval(step=13, eval_wr=0.559)  # +0.003 < 0.005 over anchor 0.556
    assert d_halt.action == "halt"
    assert "plateau_stall" in d_halt.triggers


def test_watchdog_breaker_4_norm_entropy_collapse_and_explosion() -> None:
    cfg = WatchdogConfig(
        min_norm_entropy=0.05,
        max_norm_entropy=0.95,
        entropy_ema_alpha=0.5,
        entropy_patience=3,
        max_rollbacks=1,
    )
    wd = TrainingWatchdog(cfg)
    # Healthy start
    assert wd.check_update(step=1, loss=0.5, norm_entropy=0.50).action == "continue"

    # Collapse toward 0.01: EMA drops below 0.05 and stays for 3 consecutive updates
    actions = []
    for s in range(2, 12):
        dec = wd.check_update(step=s, loss=0.5, norm_entropy=0.005)
        actions.append(dec.action)
        if dec.action == "rollback_and_reduce_lr":
            assert "norm_entropy_collapse" in dec.triggers
            break
    assert "rollback_and_reduce_lr" in actions
    assert wd.rollbacks_used == 1

    # Now test explosion (> 0.95) after rollback budget is exhausted -> HALT
    # (EMA was reset on rollback, so 0.99 immediately starts above 0.95)
    assert wd.check_update(step=20, loss=0.5, norm_entropy=0.99).action == "warn"
    assert wd.check_update(step=21, loss=0.5, norm_entropy=0.99).action == "warn"
    d_halt = wd.check_update(step=22, loss=0.5, norm_entropy=0.99)
    assert d_halt.action == "halt"
    assert "norm_entropy_explosion" in d_halt.triggers
    assert "max_rollbacks_exceeded" in d_halt.triggers


def test_watchdog_breaker_5_critic_ev_floor_post_warmup() -> None:
    cfg = WatchdogConfig(
        critic_warmup_updates=5,
        min_critic_ev=0.20,
        ev_patience=3,
        max_rollbacks=1,
    )
    wd = TrainingWatchdog(cfg)

    # During warmup (step <= 5), low EV MUST NOT trigger warnings or rollback
    for s in range(1, 6):
        dec = wd.check_update(step=s, loss=0.4, critic_ev=-0.50)
        assert dec.action == "continue"
        assert wd.low_ev_streak == 0

    # Post-warmup: 2 low EVs warn, 1 good EV resets, then 3 low EVs trigger rollback
    assert wd.check_update(step=6, loss=0.4, critic_ev=0.10).action == "warn"
    assert wd.check_update(step=7, loss=0.4, critic_ev=0.15).action == "warn"
    assert wd.check_update(step=8, loss=0.4, critic_ev=0.55).action == "continue"
    assert wd.low_ev_streak == 0

    assert wd.check_update(step=9, loss=0.4, critic_ev=0.10).action == "warn"
    assert wd.check_update(step=10, loss=0.4, critic_ev=0.05).action == "warn"
    d_rb = wd.check_update(step=11, loss=0.4, critic_ev=0.02)
    assert d_rb.action == "rollback_and_reduce_lr"
    assert "critic_ev_floor" in d_rb.triggers


def test_watchdog_breaker_6_action_change_rate_lock_and_spike() -> None:
    cfg = WatchdogConfig(
        min_change_rate=0.005,
        action_lock_patience=3,
        max_change_rate=0.45,
        action_spike_patience=1,
        max_plateau_evals=20,
        max_rollbacks=1,
    )
    wd = TrainingWatchdog(cfg)

    # Test with raw probe_argmax tensors (200 reference probe states)
    base_probe = torch.arange(200, dtype=torch.int64) % 7
    assert wd.check_eval(step=1, eval_wr=0.55, probe_argmax=base_probe).action == "continue"

    # Healthy change rate: 10% changed (20 / 200 = 0.10)
    probe_10pct = base_probe.clone()
    probe_10pct[:20] = (probe_10pct[:20] + 1) % 7
    assert compute_action_change_rate(base_probe, probe_10pct) == pytest.approx(0.10)
    d_ok = wd.check_eval(step=2, eval_wr=0.56, probe_argmax=probe_10pct)
    assert d_ok.action == "continue"
    assert d_ok.metrics["action_change_rate"] == pytest.approx(0.10)

    # Spike: 60% changed (120 / 200 = 0.60 > 0.45) -> immediate rollback
    probe_spike = probe_10pct.clone()
    probe_spike[:120] = (probe_spike[:120] + 2) % 7
    d_spike = wd.check_eval(step=3, eval_wr=0.56, probe_argmax=probe_spike)
    assert d_spike.action == "rollback_and_reduce_lr"
    assert "action_change_rate_spike" in d_spike.triggers
    # Post-rollback clears stale last_probe_argmax so next eval re-anchors cleanly
    assert wd.last_probe_argmax is None

    # First eval after rollback establishes fresh baseline without false-positive spike
    assert wd.check_eval(step=4, eval_wr=0.56, probe_argmax=probe_10pct).action == "continue"

    # Lock: 0% changed for 3 consecutive evals -> HALT
    assert wd.check_eval(step=5, eval_wr=0.56, probe_argmax=probe_10pct).action == "warn"
    assert wd.check_eval(step=6, eval_wr=0.56, probe_argmax=probe_10pct).action == "warn"
    d_lock = wd.check_eval(step=7, eval_wr=0.56, probe_argmax=probe_10pct)
    assert d_lock.action == "halt"
    assert "action_change_rate_lock" in d_lock.triggers


def test_watchdog_state_dict_resume_round_trip() -> None:
    cfg = WatchdogConfig(
        max_wr_drawdown=0.06,
        wr_drawdown_patience=2,
        entropy_patience=3,
        entropy_ema_alpha=0.5,
        critic_warmup_updates=2,
        ev_patience=3,
        action_lock_patience=3,
    )
    wd1 = TrainingWatchdog(cfg)
    wd1.check_eval(step=1, eval_wr=0.62, probe_argmax=[0, 1, 2, 3, 4])
    wd1.check_eval(step=2, eval_wr=0.55, probe_argmax=[0, 1, 2, 3, 4])  # drawdown streak=1, lock streak=1
    wd1.check_update(step=3, loss=0.3, norm_entropy=0.01, critic_ev=0.10)  # entropy streak=1, ev streak=1

    snap = wd1.state_dict()
    wd2 = TrainingWatchdog()
    wd2.load_state_dict(snap)
    assert wd2.state_dict() == snap

    # Continuing on both wd1 and wd2 produces identical decisions
    d1 = wd1.check_eval(step=4, eval_wr=0.54, probe_argmax=[0, 1, 2, 3, 4])
    d2 = wd2.check_eval(step=4, eval_wr=0.54, probe_argmax=[0, 1, 2, 3, 4])
    assert d1 == d2
    assert d1.action == "rollback_and_reduce_lr"


# ===========================================================================
# 5. AtomicCheckpointManager: Protected best_model.pt, Rollback & Drive Sync
# ===========================================================================


def _make_toy_model(seed: int) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))


def test_atomic_checkpoint_manager_protects_best_and_supports_rollback_and_drive_recovery(
    tmp_path: Path,
) -> None:
    local_dir = tmp_path / "local_ssd"
    drive_dir = tmp_path / "google_drive"

    mgr = AtomicCheckpointManager(local_dir, remote_dir=drive_dir, min_delta=0.002)
    model = _make_toy_model(1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.9)
    wd = TrainingWatchdog()

    # Step 10: initial best at WR = 0.550
    saved = mgr.maybe_save_best(
        step=10, eval_score=0.550, model=model, metrics={"eval_wr": 0.550}
    )
    assert saved is True
    assert mgr.best_score == pytest.approx(0.550)
    assert mgr.best_step == 10
    assert (local_dir / "best_model.pt").is_file()
    assert (drive_dir / "best_model.pt").is_file()

    # Take one optimizer step -> weights change -> improved eval WR = 0.600 -> new best!
    x = torch.randn(4, 8)
    loss = model(x).pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    wd.check_eval(step=20, eval_wr=0.600)

    best_weights_snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert mgr.maybe_save_best(step=20, eval_score=0.600, model=model) is True
    best_sha_local = _sha256(local_dir / "best_model.pt")
    best_sha_drive = _sha256(drive_dir / "best_model.pt")
    assert best_sha_local == best_sha_drive

    # Save immutable milestone at step 20
    ms_path = mgr.save_milestone(step=20, model=model, metrics={"eval_wr": 0.600})
    assert ms_path == local_dir / "milestones" / "u000020.pt"
    assert (drive_dir / "milestones" / "u000020.pt").is_file()
    with pytest.raises(FileExistsError):
        mgr.save_milestone(step=20, model=model)

    # Now degrade weights heavily and save latest + attempt best update with degraded/sub-delta scores
    with torch.no_grad():
        for p in model.parameters():
            p.add_(10.0)
    # Run another optimizer step so AdamW momentum is populated with corrupted state
    loss_bad = model(x).pow(2).mean()
    opt.zero_grad()
    loss_bad.backward()
    opt.step()
    sched.step()
    wd.check_eval(step=30, eval_wr=0.480)

    # Save latest trainer state
    mgr.save_latest(
        step=30,
        model=model,
        optimizer=opt,
        scheduler=sched,
        watchdog=wd,
        extra_state={"episodes": 12345},
    )
    assert (local_dir / "latest_trainer_state.pt").is_file()
    assert (drive_dir / "latest_trainer_state.pt").is_file()

    # Degraded score (0.480), equal score (0.600), sub-delta score (0.601 <= 0.600+0.002), NaN:
    # NONE of them may overwrite best_model.pt!
    for bad_score in (0.480, 0.600, 0.601, float("nan"), float("inf")):
        assert mgr.maybe_save_best(step=30, eval_score=bad_score, model=model) is False
    assert _sha256(local_dir / "best_model.pt") == best_sha_local
    assert _sha256(drive_dir / "best_model.pt") == best_sha_drive
    assert mgr.best_score == pytest.approx(0.600)
    assert mgr.best_step == 20

    # Zero leftover .tmp files in either directory
    assert not list(local_dir.rglob("*.tmp"))
    assert not list(drive_dir.rglob("*.tmp"))

    # Rollback to best: restores EXACT best weights, halves LR, clears stale AdamW state
    pre_lr = opt.param_groups[0]["lr"]
    assert len(opt.state) > 0
    rb_info = mgr.rollback_to_best(model, opt, lr_scale=0.5, clear_optimizer_state=True)
    assert rb_info["step"] == 20
    assert rb_info["eval_score"] == pytest.approx(0.600)
    assert opt.param_groups[0]["lr"] == pytest.approx(pre_lr * 0.5)
    assert len(opt.state) == 0
    for k, expected_t in best_weights_snapshot.items():
        assert torch.equal(model.state_dict()[k], expected_t)

    # Simulate Colab disconnect + wiped local SSD -> seamless resume from Google Drive!
    shutil.rmtree(local_dir)
    mgr_resumed = AtomicCheckpointManager(local_dir, remote_dir=drive_dir, min_delta=0.002)
    assert mgr_resumed.best_score == pytest.approx(0.600)
    assert mgr_resumed.best_step == 20

    model2 = _make_toy_model(999)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=99.0)
    sched2 = torch.optim.lr_scheduler.StepLR(opt2, step_size=5, gamma=0.9)
    wd2 = TrainingWatchdog()

    # Verify latest resumes full state from remote Drive
    random.seed(123)
    resumed = mgr_resumed.load_latest(
        model=model2, optimizer=opt2, scheduler=sched2, watchdog=wd2, restore_rng=True
    )
    assert resumed["step"] == 30
    assert resumed["extra_state"]["episodes"] == 12345
    assert wd2.best_eval_wr == pytest.approx(0.600)
    assert wd2.consecutive_drawdown_evals == 1

    # Verify best_model.pt also loads cleanly from remote Drive and matches exact best weights
    best_info = mgr_resumed.load_best_weights(model2)
    assert best_info["step"] == 20
    for k, expected_t in best_weights_snapshot.items():
        assert torch.equal(model2.state_dict()[k], expected_t)


def test_csr_buffer_empty_and_clear_and_post_finalize_append() -> None:
    buf = CSRRolloutBuffer(
        state_dim=4, action_dim=3, full_state_dim=6, history_len=2, history_dim=2
    )
    buf.finalize()
    res = buf.compute_per_seat_gae()
    assert len(buf) == 0 and buf.total_action_tokens == 0
    assert res["num_trajectories"] == 0
    assert list(buf.iter_action_budget_minibatches()) == []

    # Append after finalize invalidates cached finalization and works cleanly
    buf.add(
        action_feats=np.ones((2, 3), dtype=np.float32),
        state_feats=np.ones((4,), dtype=np.float32),
        history=np.ones((2, 2), dtype=np.float32),
        full_state=np.ones((6,), dtype=np.float32),
        partner_mode=0,
        episode_id=0,
        seat_id=0,
        chosen_local_idx=1,
        old_logp=-0.7,
        old_value=0.2,
        reward=1.0,
        done=True,
    )
    assert not buf.is_finalized
    buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=False)
    assert len(buf) == 1
    assert buf.returns[0] == pytest.approx(1.0)
    assert buf.raw_advantages[0] == pytest.approx(0.8)

    buf.clear()
    assert len(buf) == 0 and buf.total_action_tokens == 0


def test_atomic_checkpoint_crash_mid_write_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = AtomicCheckpointManager(tmp_path / "local")
    m1 = _make_toy_model(10)
    m2 = _make_toy_model(20)
    assert mgr.maybe_save_best(step=1, eval_score=0.50, model=m1) is True
    orig_sha = _sha256(mgr.best_path)

    # Simulate crash/disconnect mid-torch.save
    def _boom(*args, **kwargs):
        fh = args[1]
        fh.write(b"corrupted-partial-bytes")
        raise OSError("Simulated Colab disconnect mid-write")

    monkeypatch.setattr(torch, "save", _boom)
    with pytest.raises(OSError, match="Simulated Colab disconnect"):
        mgr.maybe_save_best(step=2, eval_score=0.70, model=m2)

    # Original best_model.pt MUST be completely untouched and zero .tmp left behind
    assert _sha256(mgr.best_path) == orig_sha
    assert mgr.best_score == pytest.approx(0.50)
    assert mgr.best_step == 1
    assert not list((tmp_path / "local").rglob("*.tmp"))


# ===========================================================================
# 6. Red-Line Audit Regression Suite (All 9 Fixes)
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_audit_high1_segment_argmax_and_sample_nan_safety_no_oob(device: str) -> None:
    """[HIGH #1] NaN logits must NEVER trigger OOB / CUDA device-side assert in argmax or sample."""
    lengths_list = [1, 4, 3, 2]
    offsets = _make_offsets(lengths_list, device)
    lengths = offsets[1:] - offsets[:-1]
    nan = float("nan")
    logits = torch.tensor(
        [nan, 1.0, nan, 2.0, 0.5, nan, nan, nan, -1.0, 3.0],
        device=device,
        dtype=torch.float32,
    )

    idx_am = segment_argmax(logits, offsets)
    assert bool(((idx_am >= 0) & (idx_am < lengths)).all().item())
    # Segment 3 has finite values [-1.0, 3.0] -> argmax is 1; NaN segments fall back safely to 0
    assert idx_am[3].item() == 1
    assert idx_am[0].item() == 0 and idx_am[2].item() == 0

    for temp in (0.0, 1.0):
        gen = torch.Generator(device=device).manual_seed(42)
        idx, logp = segment_sample(logits, offsets, temperature=temp, generator=gen)
        assert bool(((idx >= 0) & (idx < lengths)).all().item())
        # NaN segments surface NaN logp cleanly to Watchdog without poisoning CUDA context!
        assert torch.isnan(logp[1]).item()
        assert torch.isnan(logp[2]).item()
        assert torch.isfinite(logp[3]).item()
        # Watchdog cleanly catches the surfaced NaN and halts
        wd = TrainingWatchdog()
        dec = wd.check_update(step=1, extra_finite_checks={"sampled_logp": logp})
        assert dec.action == "halt" and "non_finite_sampled_logp" in dec.triggers

    # Confirm device context is completely healthy after NaN inputs
    if device == "cuda":
        torch.cuda.synchronize()
        assert (torch.ones(4, device="cuda") + 1.0).sum().item() == 8.0


@pytest.mark.parametrize("device", DEVICES)
def test_audit_high2_segment_sample_fp16_no_overflow_small_temperature(
    device: str,
) -> None:
    """[HIGH #2] fp16 [20000.0, 19999.0] with temperature=0.25 must not overflow before upcast."""
    offsets = _make_offsets([2], device)
    # 20000.0 / 0.25 = 80000.0 > fp16_max (65504): dividing before upcast produces inf/NaN!
    logits_fp16 = torch.tensor([20000.0, 19999.0], device=device, dtype=torch.float16)

    gen = torch.Generator(device=device).manual_seed(123)
    idx, logp = segment_sample(logits_fp16, offsets, temperature=0.25, generator=gen)
    assert idx.shape == (1,) and idx[0].item() in (0, 1)
    assert logp.dtype == torch.float16
    assert torch.isfinite(logp).all()

    # Also test exact non-uniform fp16 values that overflow fp16 if divided before upcast:
    # [2048.0, 2046.0] is exact in fp16; dividing by T=0.025 gives 81920 > 65504 in fp16,
    # and [1024.0, 1023.5] with T=0.015? Even cleaner: [20000.0, 19984.0] at T=0.25 (diff=16)
    # plus exact float32 softmax parity check on both [20000.0, 19999.0] and [20000.0, 19984.0]!
    n_draws = 10_000
    for pair, temp in [
        ([20000.0, 19999.0], 0.25),
        ([20000.0, 19984.0], 0.25),
        ([1024.0, 1023.5], 0.0125),  # 1024/0.0125=81920 > fp16_max; diff/T = 40.0
        ([1024.0, 1024.0 - 0.5], 0.125),
    ]:
        t16 = torch.tensor(pair, device=device, dtype=torch.float16)
        rep_logits = t16.repeat(n_draws)
        rep_off = torch.arange(0, (n_draws + 1) * 2, 2, dtype=torch.int64, device=device)
        gen_emp = torch.Generator(device=device).manual_seed(2026)
        drawn, drawn_lp = segment_sample(
            rep_logits, rep_off, temperature=temp, generator=gen_emp
        )
        assert drawn_lp.dtype == torch.float16
        assert torch.isfinite(drawn_lp).all()
        p0_emp = (drawn == 0).float().mean().item()
        p0_true = F.softmax(t16.float() / temp, dim=0)[0].item()
        assert abs(p0_emp - p0_true) < 0.015


def test_audit_high3_watchdog_rollback_clears_stale_probe_argmax_and_plateau() -> None:
    """[HIGH #3] After spike rollback from P_bad -> P_best, next eval on P_best must return continue."""
    cfg = WatchdogConfig(
        max_wr_drawdown=0.06,
        wr_drawdown_patience=2,
        max_plateau_evals=3,
        max_change_rate=0.45,
        action_spike_patience=1,
        max_rollbacks=2,
    )
    wd = TrainingWatchdog(cfg)
    p_best = [i % 5 for i in range(100)]
    p_bad = [(i + 1) % 5 for i in range(100)]  # 100% changed from p_best

    # Step 10: best checkpoint established
    d10 = wd.check_eval(step=10, eval_wr=0.60, probe_argmax=p_best)
    assert d10.action == "continue"

    # Simulate 2 flat evals so evals_since_best > 0 before the spike
    p_slight = list(p_best)
    p_slight[:5] = [(x + 1) % 5 for x in p_slight[:5]]  # 5% healthy change
    assert wd.check_eval(step=15, eval_wr=0.60, probe_argmax=p_slight).action == "continue"
    assert wd.evals_since_best == 1

    # Step 20: corrupted policy spikes (95% change -> rollback_and_reduce_lr)
    d20 = wd.check_eval(step=20, eval_wr=0.52, probe_argmax=p_bad)
    assert d20.action == "rollback_and_reduce_lr"
    assert "action_change_rate_spike" in d20.triggers
    assert wd.rollbacks_used == 1
    assert wd.last_probe_argmax is None
    assert wd.action_lock_streak == 0
    assert wd.evals_since_best == 0

    # Step 30: rolled back to best_model.pt -> produces P_best again -> MUST NOT false-positive rollback!
    d30 = wd.check_eval(step=30, eval_wr=0.60, probe_argmax=p_best)
    assert d30.action == "continue"
    assert wd.rollbacks_used == 1


def test_audit_high4_weights_only_sanitizes_numpy_scalars_and_paths(
    tmp_path: Path,
) -> None:
    """[HIGH #4] best_model.pt and milestones with numpy scalars & Path load under weights_only=True."""
    mgr = AtomicCheckpointManager(tmp_path / "local")
    model = _make_toy_model(7)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    rich_metrics = {
        "eval_wr": np.float64(0.62),
        "games": np.int64(2000),
        "ok": np.bool_(True),
        "per_seat": np.array([0.61, 0.63], dtype=np.float32),
    }
    rich_meta = {
        "dir": Path("a/b"),
        "nested": {"t": torch.tensor(3.5), "pair": (np.int32(7), Path("c/d"))},
    }

    assert mgr.maybe_save_best(
        step=10,
        eval_score=float(np.float64(0.62)),
        model=model,
        metrics=rich_metrics,
        extra_metadata=rich_meta,
    )
    ms_path = mgr.save_milestone(
        step=10, model=model, metrics=rich_metrics, extra_metadata=rich_meta
    )

    # Load under PyTorch 2.9 weights_only=True via load_best_weights, rollback_to_best, and direct torch.load
    info = mgr.load_best_weights(model)
    assert info["step"] == 10
    assert info["eval_score"] == pytest.approx(0.62)
    assert info["metrics"]["games"] == 2000 and type(info["metrics"]["games"]) is int
    assert info["metrics"]["eval_wr"] == pytest.approx(0.62)
    assert info["metadata"]["dir"] == str(Path("a/b"))

    rb_info = mgr.rollback_to_best(model, opt, lr_scale=0.5)
    assert rb_info["step"] == 10

    ms_payload = torch.load(ms_path, map_location="cpu", weights_only=True)
    assert ms_payload["step"] == 10
    assert ms_payload["metrics"]["games"] == 2000
    assert ms_payload["metadata"]["dir"] == str(Path("a/b"))


def test_audit_high5_load_latest_cuda_map_location_and_rng_coercion(
    tmp_path: Path,
) -> None:
    """[HIGH #5] load_latest(..., map_location='cuda', restore_rng=True) and non-uint8 coercion."""
    # 1. Explicit CPU coercion test with non-uint8 tensor (int64)
    saved_rng = capture_rng_state()
    corrupted_dtype_rng = dict(saved_rng)
    corrupted_dtype_rng["torch_cpu"] = saved_rng["torch_cpu"].to(dtype=torch.int64)
    restore_rng_state(corrupted_dtype_rng)
    expected_val = torch.randn(4)
    restore_rng_state(saved_rng)
    assert torch.equal(torch.randn(4), expected_val)

    # 2. Full load_latest(..., map_location="cuda", restore_rng=True) when CUDA is available
    if torch.cuda.is_available():
        mgr = AtomicCheckpointManager(tmp_path / "cuda_ckpt")
        model = _make_toy_model(11).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss = model(torch.randn(2, 8, device="cuda")).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        mgr.save_latest(step=5, model=model, optimizer=opt, include_rng=True)
        expected_cpu_draw = torch.randn(6)
        expected_cuda_draw = torch.randn(6, device="cuda")

        model2 = _make_toy_model(99).cuda()
        opt2 = torch.optim.AdamW(model2.parameters(), lr=99.0)
        resumed = mgr.load_latest(
            model=model2,
            optimizer=opt2,
            restore_rng=True,
            map_location="cuda",
        )
        assert resumed["step"] == 5
        assert torch.equal(torch.randn(6), expected_cpu_draw)
        assert torch.equal(torch.randn(6, device="cuda"), expected_cuda_draw)


def test_audit_medium6_rollback_to_best_scales_cosine_annealing_lr(
    tmp_path: Path,
) -> None:
    """[MEDIUM #6] rollback_to_best scales scheduler.base_lrs & initial_lr so CosineAnnealingLR stays reduced."""
    mgr = AtomicCheckpointManager(tmp_path / "sched_ckpt")
    model = _make_toy_model(12)
    assert mgr.maybe_save_best(step=1, eval_score=0.60, model=model) is True

    base_lr = 1e-3
    eta_min = 1e-5
    t_max = 20

    # Reference unscaled cosine trajectory
    m_ref = _make_toy_model(12)
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=base_lr)
    sched_ref = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_ref, T_max=t_max, eta_min=eta_min
    )

    opt = torch.optim.AdamW(model.parameters(), lr=base_lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=t_max, eta_min=eta_min
    )

    for _ in range(5):
        opt.step()
        sched.step()
        opt_ref.step()
        sched_ref.step()

    pre_rollback_lr = opt.param_groups[0]["lr"]
    mgr.rollback_to_best(model, opt, scheduler=sched, lr_scale=0.5)
    assert opt.param_groups[0]["lr"] == pytest.approx(pre_rollback_lr * 0.5)
    assert opt.param_groups[0]["initial_lr"] == pytest.approx(base_lr * 0.5)
    assert sched.base_lrs[0] == pytest.approx(base_lr * 0.5)

    # Step both schedulers 10 more times: rolled-back LR MUST stay exactly 0.5x of reference!
    for _ in range(10):
        opt.step()
        sched.step()
        opt_ref.step()
        sched_ref.step()
        assert opt.param_groups[0]["lr"] == pytest.approx(
            opt_ref.param_groups[0]["lr"] * 0.5, rel=1e-6
        )


def test_audit_medium7_drive_partial_sync_and_remote_milestone_immutability(
    tmp_path: Path,
) -> None:
    """[MEDIUM #7] Recover best_score directly from best_model.pt on partial Drive sync; protect remote milestones."""
    local_dir = tmp_path / "local"
    drive_dir = tmp_path / "drive"
    mgr = AtomicCheckpointManager(local_dir, remote_dir=drive_dir, min_delta=0.0)
    m_best = _make_toy_model(1)
    m_bad = _make_toy_model(2)

    assert mgr.maybe_save_best(step=25, eval_score=0.620, model=m_best) is True
    mgr.save_milestone(step=25, model=m_best)
    best_sha = _sha256(drive_dir / "best_model.pt")
    ms_sha = _sha256(drive_dir / "milestones" / "u000025.pt")

    # Case A: local SSD wiped + Drive missing best_meta.json (partial sync)
    shutil.rmtree(local_dir)
    (drive_dir / "best_meta.json").unlink()
    mgr_a = AtomicCheckpointManager(local_dir, remote_dir=drive_dir)
    assert mgr_a.best_score == pytest.approx(0.620)
    assert mgr_a.best_step == 25
    assert mgr_a.maybe_save_best(step=30, eval_score=0.550, model=m_bad) is False
    assert _sha256(drive_dir / "best_model.pt") == best_sha

    # Case B: local SSD wiped + Drive has stale/mismatched best_meta.json (wrong SHA & lower score 0.400)
    shutil.rmtree(local_dir)
    (drive_dir / "best_meta.json").write_text(
        json.dumps(
            {
                "best_step": 1,
                "best_score": 0.400,
                "best_model_sha256": "0" * 64,
            }
        ),
        encoding="utf-8",
    )
    mgr_b = AtomicCheckpointManager(local_dir, remote_dir=drive_dir)
    assert mgr_b.best_score == pytest.approx(0.620)
    assert mgr_b.best_step == 25
    assert mgr_b.maybe_save_best(step=30, eval_score=0.550, model=m_bad) is False
    assert _sha256(drive_dir / "best_model.pt") == best_sha

    # Case C: local SSD wiped, remote milestone u000025.pt exists -> save_milestone(25) MUST raise!
    with pytest.raises(FileExistsError):
        mgr_b.save_milestone(step=25, model=m_bad)
    assert _sha256(drive_dir / "milestones" / "u000025.pt") == ms_sha


def test_audit_medium8_csr_buffer_copy_on_ingest_immune_to_caller_mutation() -> None:
    """[MEDIUM #8] Mutating reused caller/shared-memory buffers after add()/add_batch() must not corrupt buffer."""
    buf = CSRRolloutBuffer()

    # Single add() with reusable scratch buffers
    act_s = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    st_s = np.array([7.0, 8.0, 9.0, 10.0], dtype=np.float32)
    hist_s = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)
    fst_s = np.array([11.0, 12.0, 13.0, 14.0, 15.0], dtype=np.float32)
    bd_s = np.full((3, 16), 0.25, dtype=np.float32)
    bm_s = np.ones((16,), dtype=np.float32)
    bb_s = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float32)

    snap_act_s = act_s.copy()
    snap_st_s = st_s.copy()
    snap_hist_s = hist_s.copy()
    snap_fst_s = fst_s.copy()
    snap_bd_s = bd_s.copy()
    snap_bm_s = bm_s.copy()
    snap_bb_s = bb_s.copy()

    buf.add(
        action_feats=act_s,
        state_feats=st_s,
        history=hist_s,
        full_state=fst_s,
        partner_mode=0,
        episode_id=0,
        seat_id=0,
        chosen_local_idx=1,
        old_logp=-0.5,
        old_value=0.1,
        reward=0.0,
        done=False,
        belief_dist=bd_s,
        belief_mask=bm_s,
        belief_bombs=bb_s,
    )
    # Overwrite all caller scratch buffers in place immediately
    for arr in (act_s, st_s, hist_s, fst_s, bd_s, bm_s, bb_s):
        arr[:] = -999.0

    # Batch add_batch() with reusable scratch buffers
    act_b = np.array([[21.0, 22.0, 23.0]], dtype=np.float32)
    lens_b = np.array([1], dtype=np.int64)
    st_b = np.array([[31.0, 32.0, 33.0, 34.0]], dtype=np.float32)
    hist_b = np.array([[[5.5, 6.5], [7.5, 8.5]]], dtype=np.float32)
    fst_b = np.array([[41.0, 42.0, 43.0, 44.0, 45.0]], dtype=np.float32)
    pm_b = np.array([1], dtype=np.int64)
    ep_b = np.array([0], dtype=np.int64)
    seat_b = np.array([0], dtype=np.int64)
    ch_b = np.array([0], dtype=np.int64)
    lp_b = np.array([0.0], dtype=np.float32)
    val_b = np.array([0.9], dtype=np.float32)
    rew_b = np.array([1.0], dtype=np.float32)
    dn_b = np.array([True], dtype=np.bool_)

    snap_act_b = act_b.copy()
    snap_st_b = st_b.copy()
    snap_rew_b = rew_b.copy()

    buf.add_batch(
        flat_actions=act_b,
        lengths=lens_b,
        state_feats=st_b,
        history=hist_b,
        full_state=fst_b,
        partner_mode=pm_b,
        episode_id=ep_b,
        seat_id=seat_b,
        chosen_local_idx=ch_b,
        old_logp=lp_b,
        old_value=val_b,
        reward=rew_b,
        done=dn_b,
    )
    # Overwrite all batch caller arrays in place immediately
    act_b[:] = -888.0
    lens_b[:] = 99
    st_b[:] = -888.0
    hist_b[:] = -888.0
    fst_b[:] = -888.0
    pm_b[:] = 9
    ep_b[:] = 9
    seat_b[:] = 9
    ch_b[:] = 9
    lp_b[:] = -888.0
    val_b[:] = -888.0
    rew_b[:] = -888.0
    dn_b[:] = False

    buf.finalize()
    np.testing.assert_array_equal(buf.flat_actions[:2], snap_act_s)
    np.testing.assert_array_equal(buf.flat_actions[2:3], snap_act_b)
    np.testing.assert_array_equal(buf.state_feats[0], snap_st_s)
    np.testing.assert_array_equal(buf.state_feats[1:2], snap_st_b)
    np.testing.assert_array_equal(buf.history[0], snap_hist_s)
    np.testing.assert_array_equal(buf.full_state[0], snap_fst_s)
    np.testing.assert_array_equal(buf.belief_dist[0], snap_bd_s)
    np.testing.assert_array_equal(buf.belief_mask[0], snap_bm_s)
    np.testing.assert_array_equal(buf.belief_bombs[0], snap_bb_s)
    np.testing.assert_array_equal(buf.lengths, np.array([2, 1], dtype=np.int64))
    np.testing.assert_array_equal(buf.reward[1:2], snap_rew_b)
    assert bool(buf.done[1]) is True


@pytest.mark.parametrize("device", DEVICES)
def test_audit_medium9_ulp_plateau_tolerance_and_empty_batch_autograd(
    device: str,
) -> None:
    """[MEDIUM #9] Plateau ULP boundary tolerance + B==0 autograd preservation across all CSR ops."""
    # 1. Watchdog plateau ULP boundary: 0.558 + 0.005 in IEEE-754 float64 is 0.56300000000000006 > 0.563!
    assert (0.558 + 0.005) > 0.563  # Confirm IEEE-754 ULP hazard exists!
    wd = TrainingWatchdog(WatchdogConfig(min_plateau_gain=0.005, max_plateau_evals=3))
    wd.check_eval(step=1, eval_wr=0.558)
    wd.check_eval(step=2, eval_wr=0.559)
    assert wd.evals_since_best == 1
    wd.check_eval(step=3, eval_wr=0.563)  # Exact +0.005 gain MUST reset evals_since_best!
    assert wd.evals_since_best == 0

    # 2. Empty B == 0 autograd preservation across all CSR ops
    empty_off = torch.tensor([0], dtype=torch.int64, device=device)
    empty_seg, empty_len = offsets_to_seg_ids(empty_off)
    empty_idx = torch.empty((0,), dtype=torch.int64, device=device)

    for op_name in (
        "sum",
        "mean",
        "max",
        "log_softmax",
        "softmax",
        "entropy",
        "gather",
        "sample",
    ):
        x = torch.empty((0,), dtype=torch.float32, device=device, requires_grad=True)
        if op_name == "sum":
            out = segment_sum(x, empty_seg, 0)
            loss = out.sum()
        elif op_name == "mean":
            out = segment_mean(x, empty_seg, empty_len)
            loss = out.sum()
        elif op_name == "max":
            out = segment_max(x, empty_seg, 0)
            loss = out.sum()
        elif op_name == "log_softmax":
            out = segment_log_softmax(x, empty_off)
            loss = out.sum()
        elif op_name == "softmax":
            out = segment_softmax(x, empty_off)
            loss = out.sum()
        elif op_name == "entropy":
            rh, nh, dm = segment_entropy_and_norm_entropy(x, empty_off)
            assert dm.shape == (0,)
            loss = rh.sum() + nh.sum()
        elif op_name == "gather":
            out = segment_gather_chosen(x, empty_off, empty_idx)
            loss = out.sum()
        else:
            li, lp = segment_sample(x, empty_off, temperature=1.0)
            assert li.shape == (0,)
            loss = lp.sum()
        loss.backward()
        assert x.grad is not None and x.grad.shape == (0,)
