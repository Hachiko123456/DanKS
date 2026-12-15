"""Comprehensive pytest suite for DanKS v4.5-Full pure-neural model architecture:
- Exact parameter budget (~9.15M deployable, >=2.0M O(N) stream, ~2.31M disjoint OracleCritic) + compact()
- Strict parameter & storage disjointness + two-way zero gradient cross-talk + policy->belief detach proofs
- GPUActionFeatureExpander (128->326) exact LEVEL_PERMS & upper_tri_15 verification
- Turn-0 all-zero padded history NaN-free forward & backward + exact zero readout
- Kind-balanced pooling cardinality invariance (1 PASS + 1 Single vs 1 PASS + 80 Singles)
- Ragged CSR forward & backward equivalence (< 1e-5 parity, zero cross-segment leakage) on CPU & CUDA
- Strictly O(N) compute & memory scaling + single-thread CPU & CUDA latency verification
- Stripped deploy checkpoint export/load (weights_only=True, strict=True, bit-exact parity) for both
  use_belief_in_actor=True (retains belief_head, strips oracle_critic) and False (strips both)
- Hard N==1 short-circuit in act_single_step
- Conserved 3x16+6 compute_belief_loss exactness, zero-safety, and analytic gradient verification
- PrivilegedOracleCritic explicit partner_mode & opponent_bucket sensitivity + Phase 1A/1B integration
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import time
import tracemalloc
import warnings

import numpy as np
import pytest
import torch
import torch.nn.functional as F

V4_ROOT = Path(__file__).resolve().parents[1]
if str(V4_ROOT) not in sys.path:
    sys.path.insert(0, str(V4_ROOT))

from DanKS_v4.core.canonical import deduplicate_legal_actions  # noqa: E402
from DanKS_v4.core.features import (  # noqa: E402
    encode_actions_vectorized,
    encode_belief_targets,
    encode_privileged_full_state,
    encode_public_state,
)
from DanKS_v4.core.schema import (  # noqa: E402
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_PASS,
    ACTION_DIM,
    ACTION_OFFSET_KIND_OH,
    ACTION_OFFSET_PLAYED_NAT,
    ACTION_OFFSET_RANK_LVL_OH,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_DIM,
    FULL_STATE_DIM,
    HIST_COL_IS_VALID_EVENT,
    HISTORY_DIM,
    HISTORY_LEN,
    IDX_TO_CARD,
    LEVEL_PERMS,
    LEVEL_TO_IDX,
    NUM_OPPONENT_BUCKETS,
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_ANCHOR,
    OPP_BUCKET_PFSP_HIST,
    STATE_DIM,
    STATE_OFFSET_MY_HAND_NAT,
    STATE_OFFSET_UNSEEN_LVL,
)
from DanKS_v4.model import (  # noqa: E402
    DEPLOY_CHECKPOINT_FORMAT,
    DanKSv4Net,
    GPUActionFeatureExpander,
    ModelConfig,
    SingleStepAction,
    compute_belief_loss,
    forbidden_deploy_prefixes,
    load_deploy_checkpoint,
)
from DanKS_v4.model import network as model_network  # noqa: E402
from DanKS_v4.rl.csr_buffer import CSRRolloutBuffer, PARTNER_MODE_SELFPLAY, PARTNER_MODE_WILD  # noqa: E402
from DanKS_v4.rl.csr_ops import segment_log_softmax  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
RAGGED_N = [1, 3, 15, 64, 1, 200, 12, 400]


def _make_offsets(lengths: list[int], device: str | torch.device) -> torch.Tensor:
    off = [0]
    for n in lengths:
        off.append(off[-1] + n)
    return torch.tensor(off, dtype=torch.int64, device=device)


def _make_synthetic_batch(
    lengths: list[int],
    device: str | torch.device,
    seed: int = 123,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    b = len(lengths)
    total_n = sum(lengths)
    state_vec = torch.randn((b, STATE_DIM), generator=g).to(device)
    history_seq = torch.randn((b, HISTORY_LEN, HISTORY_DIM), generator=g).to(device)
    flat_actions = torch.randn((total_n, ACTION_DIM), generator=g).to(device)
    offsets = _make_offsets(lengths, device)
    full_state = torch.randn((b, FULL_STATE_DIM), generator=g).to(device)
    partner_mode = torch.randint(0, 2, (b,), generator=g, dtype=torch.int64).to(device)

    # Valid conserved 3x16 belief targets with mixed active/inactive categories and exact zeros.
    raw_counts = torch.randint(0, 4, (b, BELIEF_SEATS, BELIEF_CATS), generator=g).float()
    # Force at least one inactive category per row and some single-seat categories.
    raw_counts[:, :, 0] = 0.0
    if b > 0:
        raw_counts[0, 1:, 1] = 0.0
        raw_counts[0, 0, 1] = 2.0
    totals = raw_counts.sum(dim=1, keepdim=True)
    target_mask = (totals.squeeze(1) > 0.0).float()
    target_dist = torch.where(totals > 0.0, raw_counts / totals.clamp(min=1.0), torch.zeros_like(raw_counts))
    target_bombs = torch.randint(0, 2, (b, BELIEF_BOMB_DIM), generator=g).float()

    return {
        "state_vec": state_vec,
        "history_seq": history_seq,
        "flat_actions": flat_actions,
        "offsets": offsets,
        "full_state": full_state,
        "partner_mode": partner_mode,
        "target_dist": target_dist.to(device),
        "target_mask": target_mask.to(device),
        "target_bombs": target_bombs.to(device),
    }


# ===========================================================================
# 1. Parameter Budget, Sub-module Proportions & Config Serialization
# ===========================================================================


def test_parameter_budget_and_module_proportions() -> None:
    model = DanKSv4Net(ModelConfig(), deploy_only=False)
    counts = model.parameter_counts()

    # Hard v4.5-Full budget assertions (~9.15M deployable, >=2.0M pure O(N) stream, ~2.31M OracleCritic)
    assert 8_000_000 <= counts["deploy_total"] <= 11_000_000, f"deploy={counts['deploy_total']}"
    assert counts["o_n_stream"] >= 2_000_000, f"o_n_stream={counts['o_n_stream']}"
    assert counts["action_interaction_policy"] >= 4_000_000, (
        f"action_interaction_policy={counts['action_interaction_policy']}"
    )
    assert 1_800_000 <= counts["oracle_critic"] <= 2_800_000, f"oracle={counts['oracle_critic']}"
    assert 10_000_000 <= counts["total"] <= 13_500_000, f"total={counts['total']}"

    # Sub-module proportion sanity checks
    assert 3_000_000 <= counts["state_encoder"] <= 4_500_000, f"state_encoder={counts['state_encoder']}"
    assert 550_000 <= counts["action_encoder"] <= 900_000, f"action_encoder={counts['action_encoder']}"
    assert 3_000_000 <= counts["interaction"] <= 4_500_000, f"interaction={counts['interaction']}"
    assert 350_000 <= counts["policy_head"] <= 600_000, f"policy_head={counts['policy_head']}"
    assert 100_000 <= counts["v_pub_head"] <= 200_000, f"v_pub={counts['v_pub_head']}"
    assert 250_000 <= counts["belief_head"] <= 450_000, f"belief={counts['belief_head']}"
    assert 120_000 <= counts["belief_actor_proj"] <= 250_000, f"belief_actor_proj={counts['belief_actor_proj']}"

    # Exact additive partitioning under use_belief_in_actor=True
    assert counts["deploy_total"] == counts["public_total"]
    assert counts["public_total"] + counts["oracle_critic"] == counts["total"]
    assert sum(p.numel() for p in model.parameters()) == counts["total"]
    assert sum(p.numel() for p in model.deploy_parameters()) == counts["deploy_total"]
    assert sum(p.numel() for p in model.public_parameters()) == counts["public_total"]
    assert sum(p.numel() for p in model.oracle_critic_parameters()) == counts["oracle_critic"]

    # Deploy-only instantiation matches deploy_total exactly (retains belief_head & belief_actor_proj)
    deploy_model = DanKSv4Net(ModelConfig(), deploy_only=True)
    d_counts = deploy_model.parameter_counts()
    assert d_counts["total"] == counts["deploy_total"]
    assert d_counts["oracle_critic"] == 0
    assert d_counts["belief_head"] == counts["belief_head"] > 0
    assert d_counts["belief_actor_proj"] == counts["belief_actor_proj"] > 0

    # Compact factory config (~2.5M deployable)
    compact_model = DanKSv4Net(ModelConfig.compact(), deploy_only=False)
    c_counts = compact_model.parameter_counts()
    assert 2_000_000 <= c_counts["deploy_total"] <= 3_200_000, f"compact deploy={c_counts['deploy_total']}"

    # Legacy use_belief_in_actor=False partitioning (belief_head stripped in deploy_only)
    legacy_cfg = ModelConfig(use_belief_in_actor=False)
    legacy_full = DanKSv4Net(legacy_cfg, deploy_only=False)
    legacy_dep = DanKSv4Net(legacy_cfg, deploy_only=True)
    lf_counts = legacy_full.parameter_counts()
    ld_counts = legacy_dep.parameter_counts()
    assert lf_counts["belief_actor_proj"] == 0
    assert lf_counts["deploy_total"] + lf_counts["belief_head"] == lf_counts["public_total"]
    assert ld_counts["total"] == lf_counts["deploy_total"]
    assert ld_counts["belief_head"] == 0
    assert ld_counts["oracle_critic"] == 0


def test_model_config_serialization_and_unclamped_value_heads() -> None:
    cfg = ModelConfig()
    assert cfg.arch_version == "v45"
    assert cfg.use_belief_in_actor is True
    assert cfg.use_card_conv is True
    assert cfg.history_encoder_type == "transformer"
    assert cfg.d_model == 384 and cfg.d_action == 256
    assert cfg.interaction_rounds == 2 and cfg.num_inducing_queries == 6

    d = cfg.to_dict()
    assert d["d_action"] == 256 and type(d["d_action"]) is int
    assert d["use_belief_in_actor"] is True and type(d["use_belief_in_actor"]) is bool
    assert d["use_card_conv"] is True and type(d["use_card_conv"]) is bool
    assert d["arch_version"] == "v45" and type(d["arch_version"]) is str
    assert all(isinstance(v, (bool, int, str)) for v in d.values())
    cfg2 = ModelConfig.from_dict(d)
    assert cfg2 == cfg

    # Backwards-compatible deserialization when new v4.5 fields are omitted
    trimmed = dict(d)
    for k in ("arch_version", "use_belief_in_actor", "use_card_conv", "history_encoder_type", "num_inducing_queries", "interaction_rounds"):
        trimmed.pop(k)
    assert ModelConfig.from_dict(trimmed) == cfg

    with pytest.raises(ValueError, match="d_action"):
        ModelConfig(d_action=127, attn_num_heads=4)
    with pytest.raises(ValueError, match="history_d_model"):
        ModelConfig(history_d_model=191, history_num_heads=6)
    with pytest.raises(ValueError):
        ModelConfig.from_dict({**d, "unknown_key": 1})

    # Verify V_pub and OracleCritic are unclamped linear heads (can output beyond +-1.0)
    model = DanKSv4Net(cfg)
    with torch.no_grad():
        model.v_pub_head.out.bias.fill_(2.5)
        assert model.oracle_critic is not None
        model.oracle_critic.out.bias.fill_(-2.5)
    batch = _make_synthetic_batch([4, 5], "cpu")
    out = model(
        batch["state_vec"],
        batch["history_seq"],
        batch["flat_actions"],
        batch["offsets"],
        full_state=batch["full_state"],
        partner_mode=batch["partner_mode"],
    )
    assert float(out.v_pub.min().item()) > 1.5
    assert out.oracle_value is not None
    assert float(out.oracle_value.max().item()) < -1.5


# ===========================================================================
# 2. Strict Disjointness & Two-Way Zero Gradient Cross-Talk
# ===========================================================================


def test_assert_oracle_disjoint_detects_violations() -> None:
    model = DanKSv4Net(ModelConfig())
    model.assert_oracle_disjoint()

    # Artificially share a parameter between public backbone and oracle_critic; must fail!
    assert model.oracle_critic is not None
    orig_param = model.oracle_critic.out.bias
    try:
        model.oracle_critic.out.bias = model.v_pub_head.out.bias
        with pytest.raises(AssertionError):
            model.assert_oracle_disjoint()
    finally:
        model.oracle_critic.out.bias = orig_param

    # Artificially share an OFFSET-SLICED storage view (different data_ptr(), same untyped_storage()); must fail!
    orig_weight = model.oracle_critic.out.bias
    try:
        sliced_view = torch.nn.Parameter(model.v_pub_head.fc2.bias[1:2])
        assert sliced_view.data_ptr() != model.v_pub_head.fc2.bias.data_ptr()
        assert sliced_view.untyped_storage().data_ptr() == model.v_pub_head.fc2.bias.untyped_storage().data_ptr()
        model.oracle_critic.out.bias = sliced_view
        with pytest.raises(AssertionError, match="storage"):
            model.assert_oracle_disjoint()
    finally:
        model.oracle_critic.out.bias = orig_weight

    model.assert_oracle_disjoint()


@pytest.mark.parametrize("device", DEVICES)
def test_detach_v_pub_isolates_state_encoder_gradients(device: str) -> None:
    torch.manual_seed(17)
    model = DanKSv4Net(ModelConfig()).to(device).train()
    batch = _make_synthetic_batch([2, 6, 4], device, seed=55)

    model.zero_grad(set_to_none=True)
    out = model(
        batch["state_vec"],
        batch["history_seq"],
        batch["flat_actions"],
        batch["offsets"],
        return_belief=False,
        detach_v_pub=True,
    )
    out.v_pub.sum().backward()

    for p in model.state_encoder.parameters():
        assert p.grad is None, "detach_v_pub=True leaked V_pub gradient into state_encoder!"
    vpub_grad_sum = sum(float(p.grad.abs().sum().item()) for p in model.v_pub_parameters() if p.grad is not None)
    assert vpub_grad_sum > 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_zero_gradient_crosstalk_both_directions(device: str) -> None:
    torch.manual_seed(7)
    model = DanKSv4Net(ModelConfig()).to(device)
    model.train()
    batch = _make_synthetic_batch([1, 5, 12, 30], device, seed=19)

    # Direction A: Backprop ONLY oracle_value.sum() -> EVERY public param must have grad=None
    model.zero_grad(set_to_none=True)
    out = model(
        batch["state_vec"],
        batch["history_seq"],
        batch["flat_actions"],
        batch["offsets"],
        full_state=batch["full_state"],
        partner_mode=batch["partner_mode"],
        return_belief=True,
    )
    assert out.oracle_value is not None
    out.oracle_value.sum().backward()

    for p in model.public_parameters():
        assert p.grad is None, "OracleCritic loss leaked gradient into a public parameter!"

    oracle_grad_norms = [float(p.grad.abs().sum().item()) for p in model.oracle_critic_parameters() if p.grad is not None]
    assert len(oracle_grad_norms) == len(model.oracle_critic_parameters())
    assert all(math.isfinite(g) for g in oracle_grad_norms)
    assert sum(oracle_grad_norms) > 0.0

    # Direction B: Backprop ONLY public losses (policy + V_pub + belief) -> EVERY oracle param must have grad=None
    model.zero_grad(set_to_none=True)
    out2 = model(
        batch["state_vec"],
        batch["history_seq"],
        batch["flat_actions"],
        batch["offsets"],
        full_state=batch["full_state"],
        partner_mode=batch["partner_mode"],
        return_belief=True,
    )
    assert out2.belief_dist_logits is not None and out2.belief_bomb_logits is not None
    belief_loss, _ = compute_belief_loss(
        out2.belief_dist_logits,
        out2.belief_bomb_logits,
        batch["target_dist"],
        batch["target_mask"],
        batch["target_bombs"],
    )
    public_loss = out2.flat_logits.pow(2).mean() + out2.v_pub.pow(2).mean() + belief_loss
    public_loss.backward()

    for p in model.oracle_critic_parameters():
        assert p.grad is None, "Public actor/V_pub/belief loss leaked gradient into PrivilegedOracleCritic!"

    # Every public parameter must receive a finite gradient, and every public module must have non-zero grad norm.
    for p in model.public_parameters():
        assert p.grad is not None, "Public parameter received None gradient under public loss!"
        assert torch.isfinite(p.grad).all()
    for name, mod in (
        ("state_encoder", model.state_encoder),
        ("action_encoder", model.action_encoder),
        ("interaction", model.interaction),
        ("policy_head", model.policy_head),
        ("belief_actor_proj", model.belief_actor_proj),
        ("v_pub_head", model.v_pub_head),
        ("belief_head", model.belief_head),
    ):
        assert mod is not None
        grad_sum = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
        assert grad_sum > 0.0, f"Public submodule {name} had zero total gradient!"


# ===========================================================================
# 3. Ragged CSR Forward & Backward Equivalence (Zero Cross-Batch Leakage)
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_ragged_csr_forward_and_backward_equivalence(device: str) -> None:
    torch.manual_seed(42)
    model = DanKSv4Net(ModelConfig()).to(device)
    model.eval()
    batch = _make_synthetic_batch(RAGGED_N, device, seed=314)
    offsets_cpu = batch["offsets"].cpu().tolist()

    # Temporarily disable cuDNN TF32 on Ampere+ GPUs across both 3A and 3B so we verify true
    # fp32 mathematical parity rather than 10-bit TF32 vs fp32 kernel differences between B=8 and B=1.
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    if device == "cuda":
        torch.backends.cudnn.allow_tf32 = False
    try:
        # 3A. Eval + no_grad forward parity (exercises B==1 fast path vs B==8 CSR path!)
        with torch.no_grad():
            batched_out = model(
                batch["state_vec"],
                batch["history_seq"],
                batch["flat_actions"],
                batch["offsets"],
                full_state=batch["full_state"],
                partner_mode=batch["partner_mode"],
                return_belief=True,
            )

            for i, n_i in enumerate(RAGGED_N):
                start, end = offsets_cpu[i], offsets_cpu[i + 1]
                single_off = torch.tensor([0, n_i], dtype=torch.int64, device=device)
                single_out = model(
                    batch["state_vec"][i : i + 1],
                    batch["history_seq"][i : i + 1],
                    batch["flat_actions"][start:end],
                    single_off,
                    full_state=batch["full_state"][i : i + 1],
                    partner_mode=batch["partner_mode"][i : i + 1],
                    return_belief=True,
                )
                diff_logits = (batched_out.flat_logits[start:end] - single_out.flat_logits).abs().max().item()
                diff_vpub = (batched_out.v_pub[i : i + 1] - single_out.v_pub).abs().max().item()
                assert batched_out.belief_dist_logits is not None and single_out.belief_dist_logits is not None
                assert batched_out.belief_bomb_logits is not None and single_out.belief_bomb_logits is not None
                assert batched_out.oracle_value is not None and single_out.oracle_value is not None
                diff_bdist = (
                    (batched_out.belief_dist_logits[i : i + 1] - single_out.belief_dist_logits).abs().max().item()
                )
                diff_bbomb = (
                    (batched_out.belief_bomb_logits[i : i + 1] - single_out.belief_bomb_logits).abs().max().item()
                )
                diff_oracle = (batched_out.oracle_value[i : i + 1] - single_out.oracle_value).abs().max().item()

                assert diff_logits < 1e-5, f"seg {i} (N={n_i}) logits diff={diff_logits}"
                assert diff_vpub < 1e-5, f"seg {i} (N={n_i}) v_pub diff={diff_vpub}"
                assert diff_bdist < 1e-5, f"seg {i} (N={n_i}) belief_dist diff={diff_bdist}"
                assert diff_bbomb < 1e-5, f"seg {i} (N={n_i}) belief_bomb diff={diff_bbomb}"
                assert diff_oracle < 1e-5, f"seg {i} (N={n_i}) oracle diff={diff_oracle}"

        # 3B. Autograd backward parity + explicit zero cross-segment input Jacobian check
        model.train()
        g = torch.Generator(device="cpu").manual_seed(99)
        w_logits = torch.randn((sum(RAGGED_N),), generator=g).to(device)
        w_vpub = torch.randn((len(RAGGED_N),), generator=g).to(device)
        w_oracle = torch.randn((len(RAGGED_N),), generator=g).to(device)

        model.zero_grad(set_to_none=True)
        out_batched = model(
            batch["state_vec"],
            batch["history_seq"],
            batch["flat_actions"],
            batch["offsets"],
            full_state=batch["full_state"],
            partner_mode=batch["partner_mode"],
            return_belief=True,
        )
        assert out_batched.oracle_value is not None
        loss_batched = (
            (out_batched.flat_logits * w_logits).sum()
            + (out_batched.v_pub * w_vpub).sum()
            + (out_batched.oracle_value * w_oracle).sum()
        )
        loss_batched.backward()
        grads_batched = {
            name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None
        }

        model.zero_grad(set_to_none=True)
        for i, n_i in enumerate(RAGGED_N):
            start, end = offsets_cpu[i], offsets_cpu[i + 1]
            single_off = torch.tensor([0, n_i], dtype=torch.int64, device=device)
            out_i = model(
                batch["state_vec"][i : i + 1],
                batch["history_seq"][i : i + 1],
                batch["flat_actions"][start:end],
                single_off,
                full_state=batch["full_state"][i : i + 1],
                partner_mode=batch["partner_mode"][i : i + 1],
                return_belief=True,
            )
            assert out_i.oracle_value is not None
            loss_i = (
                (out_i.flat_logits * w_logits[start:end]).sum()
                + (out_i.v_pub * w_vpub[i : i + 1]).sum()
                + (out_i.oracle_value * w_oracle[i : i + 1]).sum()
            )
            loss_i.backward()

        for name, g_b in grads_batched.items():
            p = dict(model.named_parameters())[name]
            assert p.grad is not None
            err_t = (g_b - p.grad).abs()
            max_err = err_t.max().item()
            rel_scale = max(1.0, float(g_b.abs().max().item()))
            # On CUDA fp32, cuBLAS tiling rounding (~2e-6) can flip a single near-tie argmax in
            # segment_max over N=400, shifting one subgradient entry by ~4e-4 while 99.9%+ match < 1e-5.
            tol = 1e-4 if device == "cpu" else 1e-3
            assert max_err / rel_scale < tol, f"grad mismatch on {name}: abs={max_err}, scale={rel_scale}"
            if err_t.numel() >= 16:
                assert float(torch.quantile(err_t.float().reshape(-1), 0.99).item()) / rel_scale < 1e-4
    finally:
        if device == "cuda":
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    # 3C. Cross-segment isolation proof: perturbing segment k MUST NOT affect segment b != k
    act_in = batch["flat_actions"].detach().clone().requires_grad_(True)
    st_in = batch["state_vec"].detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    out_iso = model.forward_public(st_in, batch["history_seq"], act_in, batch["offsets"], return_belief=False)
    # Backprop ONLY segment 3 (N=64) logits!
    seg_idx = 3
    s3, e3 = offsets_cpu[seg_idx], offsets_cpu[seg_idx + 1]
    out_iso.flat_logits[s3:e3].sum().backward()
    assert act_in.grad is not None and st_in.grad is not None
    # Every action outside [s3:e3] and every state != seg_idx must have EXACT 0.0 gradient!
    assert float(act_in.grad[:s3].abs().max().item()) == 0.0
    assert float(act_in.grad[e3:].abs().max().item()) == 0.0
    for j in range(len(RAGGED_N)):
        if j != seg_idx:
            assert float(st_in.grad[j].abs().max().item()) == 0.0
    assert float(act_in.grad[s3:e3].abs().sum().item()) > 0.0
    assert float(st_in.grad[seg_idx].abs().sum().item()) > 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_empty_batch_edge_case(device: str) -> None:
    model = DanKSv4Net(ModelConfig()).to(device)
    s = torch.empty((0, STATE_DIM), device=device)
    h = torch.empty((0, HISTORY_LEN, HISTORY_DIM), device=device)
    a = torch.empty((0, ACTION_DIM), device=device)
    off = torch.tensor([0], dtype=torch.int64, device=device)
    fs = torch.empty((0, FULL_STATE_DIM), device=device)
    pm = torch.empty((0,), dtype=torch.int64, device=device)

    out = model(s, h, a, off, full_state=fs, partner_mode=pm, return_belief=True)
    assert out.flat_logits.shape == (0,)
    assert out.v_pub.shape == (0,)
    assert out.state_emb.shape == (0, model.config.d_model)
    assert out.belief_dist_logits is not None and out.belief_dist_logits.shape == (0, BELIEF_SEATS, BELIEF_CATS)
    assert out.belief_bomb_logits is not None and out.belief_bomb_logits.shape == (0, BELIEF_BOMB_DIM)
    assert out.oracle_value is not None and out.oracle_value.shape == (0,)

    # Reject inconsistent (B == 0, total_N > 0) and (B > 0, total_N == 0) in BOTH forward_public & ActionSetInteraction
    non_empty_a = torch.randn((3, ACTION_DIM), device=device)
    with pytest.raises(ValueError, match="empty"):
        model.forward_public(s, h, non_empty_a, off, return_belief=False)

    empty_hs = torch.empty((0, model.config.d_model), device=device)
    non_empty_ha = torch.randn((3, model.config.d_action), device=device)
    with pytest.raises(ValueError, match="batch_size=0"):
        model.interaction(empty_hs, non_empty_ha, off)

    non_empty_s = torch.randn((1, STATE_DIM), device=device)
    non_empty_h = torch.randn((1, HISTORY_LEN, HISTORY_DIM), device=device)
    off_1_zero = torch.tensor([0, 0], dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="non-empty"):
        model.forward_public(non_empty_s, non_empty_h, a, off_1_zero, return_belief=False)
    with pytest.raises(ValueError, match="empty h_a"):
        model.interaction(
            torch.randn((1, model.config.d_model), device=device),
            torch.empty((0, model.config.d_action), device=device),
            off_1_zero,
        )


# ===========================================================================
# 4. O(N) Scaling & Single-Thread CPU Inference Latency Verification
# ===========================================================================


def test_o_n_scaling_and_single_thread_cpu_latency() -> None:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model = DanKSv4Net(ModelConfig(), deploy_only=True).eval()
        timings_ms: dict[int, float] = {}
        peak_mem_bytes: dict[int, int] = {}

        for n in (10, 50, 100, 200, 500, 1000, 1220, 2353):
            batch = _make_synthetic_batch([n], "cpu", seed=1000 + n)
            s = batch["state_vec"]
            h = batch["history_seq"]
            a = batch["flat_actions"]
            off = batch["offsets"]

            with torch.inference_mode():
                for _ in range(5):
                    model.forward_public(s, h, a, off, return_belief=False)

                iters = 30 if n <= 200 else 15
                t0 = time.perf_counter()
                for _ in range(iters):
                    out = model.forward_public(s, h, a, off, return_belief=False)
                dt_ms = (time.perf_counter() - t0) * 1000.0 / iters
                assert out.flat_logits.shape == (n,)
                timings_ms[n] = dt_ms

                tracemalloc.start()
                model.forward_public(s, h, a, off, return_belief=False)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mem_bytes[n] = peak

        # Strictly linear (sub-quadratic) time & Python allocation scaling checks:
        # An O(N^2) model would scale by 25x from N=200 -> N=1000 (and >138x from N=200 -> N=2353).
        ratio_1000_200 = timings_ms[1000] / max(timings_ms[200], 1e-6)
        assert ratio_1000_200 < 8.0, f"Non-linear scaling suspected: timings_ms={timings_ms}"
        py_mem_ratio = peak_mem_bytes[1000] / max(peak_mem_bytes[200], 1)
        assert py_mem_ratio < 8.0, f"Python peak memory grew super-linearly: {peak_mem_bytes}"

        # Single-thread CPU latency sanity caps for ~9.15M v4.5-Full pure-neural model (strictly O(N))
        assert timings_ms[10] < 35.0, f"N=10 too slow: {timings_ms[10]:.2f} ms"
        assert timings_ms[100] < 50.0, f"N=100 too slow: {timings_ms[100]:.2f} ms"
        assert timings_ms[500] < 120.0, f"N=500 too slow: {timings_ms[500]:.2f} ms"
        assert timings_ms[1000] < 200.0, f"N=1000 too slow: {timings_ms[1000]:.2f} ms"
        assert timings_ms[1220] < 250.0, f"N=1220 too slow: {timings_ms[1220]:.2f} ms"
        assert timings_ms[2353] < 450.0, f"N=2353 too slow: {timings_ms[2353]:.2f} ms"

        # If CUDA is available, also assert peak activation memory scales linearly with N (not O(N^2))
        if torch.cuda.is_available():
            cuda_model = DanKSv4Net(ModelConfig(), deploy_only=True).to("cuda").eval()
            cuda_peaks: dict[int, int] = {}
            for n in (50, 200, 500, 1000):
                b_cu = _make_synthetic_batch([n], "cuda", seed=2000 + n)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                with torch.inference_mode():
                    cuda_model.forward_public(
                        b_cu["state_vec"], b_cu["history_seq"], b_cu["flat_actions"], b_cu["offsets"], return_belief=False
                    )
                torch.cuda.synchronize()
                cuda_peaks[n] = torch.cuda.max_memory_allocated() - base
            # For O(N^2), N=1000 vs N=200 would need 25x activation memory; linear is <= ~6x.
            mem_ratio = cuda_peaks[1000] / max(cuda_peaks[200], 1)
            assert mem_ratio < 8.0, f"CUDA activation peak not O(N): {cuda_peaks}"
    finally:
        torch.set_num_threads(prev_threads)


# ===========================================================================
# 5. Deploy Checkpoint Stripping, weights_only=True Safe Load & Bit-Exact Parity
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_export_and_load_deploy_checkpoint_exact_parity(tmp_path: Path, device: str) -> None:
    torch.manual_seed(2026)
    full_model = DanKSv4Net(ModelConfig(), deploy_only=False).to(device).eval()

    ckpt_path = tmp_path / "danks_v4_deploy.pt"
    info = full_model.export_deploy_checkpoint(
        ckpt_path,
        metadata={
            "step": np.int64(42),
            "eval_wr": np.float64(0.585),
            "eval_wr_f32": np.float32(0.6125),
            "is_best": np.bool_(True),
            "wr_vec": np.array([0.55, 0.60], dtype=np.float64),
            "source_path": tmp_path / "train.pt",
            "tag": "phase1c_test",
        },
    )
    assert ckpt_path.exists()

    # Check deploy file size (~34.9 MB for ~9.15M fp32 params)
    size_mb = info["file_size_bytes"] / (1024.0 * 1024.0)
    assert 30.0 <= size_mb <= 44.0, f"Unexpected deploy checkpoint size: {size_mb:.2f} MB"
    assert info["num_params"] == full_model.parameter_counts()["deploy_total"]

    # Raw PyTorch 2.9 weights_only=True inspection: ZERO oracle_critic keys, retains belief_head & belief_actor_proj!
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert raw["checkpoint_format"] == DEPLOY_CHECKPOINT_FORMAT
    assert raw["deploy_only"] is True
    sd_keys = list(raw["state_dict"].keys())
    assert len(sd_keys) > 0
    assert not any(k.startswith("oracle_critic.") for k in sd_keys)
    assert not any("oracle" in k for k in sd_keys)
    assert any(k.startswith("belief_head.") for k in sd_keys)
    assert any(k.startswith("belief_actor_proj.") for k in sd_keys)

    # Load into deploy_only=True model via load_deploy_checkpoint & from_deploy_checkpoint
    deploy_model, meta = load_deploy_checkpoint(ckpt_path, map_location=device)
    assert meta["step"] == 42 and type(meta["step"]) is int
    assert meta["eval_wr"] == pytest.approx(0.585, abs=1e-12) and type(meta["eval_wr"]) is float
    assert meta["eval_wr_f32"] == pytest.approx(0.6125, abs=1e-6) and type(meta["eval_wr_f32"]) is float
    assert meta["is_best"] is True and type(meta["is_best"]) is bool
    assert meta["wr_vec"] == [pytest.approx(0.55), pytest.approx(0.60)]
    assert all(type(x) is float for x in meta["wr_vec"])
    assert meta["source_path"] == str(tmp_path / "train.pt")
    assert meta["tag"] == "phase1c_test"
    assert deploy_model.deploy_only is True
    assert deploy_model.oracle_critic is None
    assert deploy_model.belief_head is not None
    assert deploy_model.belief_actor_proj is not None
    deploy_model.assert_oracle_disjoint()

    deploy_model_2 = DanKSv4Net.from_deploy_checkpoint(ckpt_path, map_location=device)
    assert deploy_model_2.deploy_only is True

    # Calling oracle critic on deploy_only model must fail loudly
    batch = _make_synthetic_batch(RAGGED_N, device, seed=777)
    with pytest.raises(RuntimeError):
        deploy_model.forward_oracle_critic(batch["full_state"], batch["history_seq"], batch["partner_mode"])
    with pytest.raises(RuntimeError):
        deploy_model(
            batch["state_vec"],
            batch["history_seq"],
            batch["flat_actions"],
            batch["offsets"],
            full_state=batch["full_state"],
            partner_mode=batch["partner_mode"],
        )

    # BIT-EXACT logit, V_pub, and belief parity between full training model and stripped deploy model!
    with torch.no_grad():
        full_out = full_model.forward_public(
            batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=True
        )
        dep_out = deploy_model.forward_public(
            batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=True
        )
        assert dep_out.belief_dist_logits is not None and full_out.belief_dist_logits is not None
        assert dep_out.belief_bomb_logits is not None and full_out.belief_bomb_logits is not None

        logit_diff = float((full_out.flat_logits - dep_out.flat_logits).abs().max().item())
        vpub_diff = float((full_out.v_pub - dep_out.v_pub).abs().max().item())
        bdist_diff = float((full_out.belief_dist_logits - dep_out.belief_dist_logits).abs().max().item())
        bbomb_diff = float((full_out.belief_bomb_logits - dep_out.belief_bomb_logits).abs().max().item())
        if device == "cpu":
            assert logit_diff == 0.0, f"Expected bit-exact CPU logits, got diff={logit_diff}"
            assert vpub_diff == 0.0, f"Expected bit-exact CPU v_pub, got diff={vpub_diff}"
            assert bdist_diff == 0.0, f"Expected bit-exact CPU belief_dist, got diff={bdist_diff}"
            assert bbomb_diff == 0.0, f"Expected bit-exact CPU belief_bomb, got diff={bbomb_diff}"
        else:
            assert logit_diff < 1e-6, f"CUDA logit diff={logit_diff}"
            assert vpub_diff < 1e-6, f"CUDA v_pub diff={vpub_diff}"
            assert bdist_diff < 1e-6, f"CUDA belief_dist diff={bdist_diff}"
            assert bbomb_diff < 1e-6, f"CUDA belief_bomb diff={bbomb_diff}"

    # Verify tampered checkpoint with leaked oracle_critic key is rejected loudly
    bad_path = tmp_path / "tampered.pt"
    raw_bad_key = {**raw, "state_dict": {**raw["state_dict"], "oracle_critic.out.bias": torch.zeros(1)}}
    torch.save(raw_bad_key, bad_path)
    with pytest.raises(ValueError, match="forbidden"):
        load_deploy_checkpoint(bad_path, map_location="cpu")

    # Verify schema_version mismatches (payload and config) are rejected loudly
    bad_schema_path = tmp_path / "bad_schema.pt"
    torch.save({**raw, "schema_version": "danks_v99_wrong"}, bad_schema_path)
    with pytest.raises(ValueError, match="schema_version"):
        load_deploy_checkpoint(bad_schema_path, map_location="cpu")

    bad_cfg_schema_path = tmp_path / "bad_cfg_schema.pt"
    torch.save({**raw, "config": {**raw["config"], "schema_version": "danks_v99_wrong"}}, bad_cfg_schema_path)
    with pytest.raises(ValueError, match="schema_version"):
        load_deploy_checkpoint(bad_cfg_schema_path, map_location="cpu")


# ===========================================================================
# 6. Hard N == 1 Short-Circuit in act_single_step
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_act_single_step_singleton_short_circuit_and_sampling(device: str) -> None:
    torch.manual_seed(11)
    model = DanKSv4Net(ModelConfig(), deploy_only=True).to(device).eval()

    state_1d = torch.randn((STATE_DIM,), device=device)
    hist_2d = torch.randn((HISTORY_LEN, HISTORY_DIM), device=device)
    act_1 = torch.randn((1, ACTION_DIM), device=device)

    # Wrap state_encoder and action_encoder to prove ZERO neural calls happen for N == 1!
    calls = {"state": 0, "action": 0}
    orig_state_fwd = model.state_encoder.forward
    orig_act_fwd = model.action_encoder.forward

    def counted_state_fwd(*args, **kwargs):
        calls["state"] += 1
        return orig_state_fwd(*args, **kwargs)

    def counted_act_fwd(*args, **kwargs):
        calls["action"] += 1
        return orig_act_fwd(*args, **kwargs)

    model.state_encoder.forward = counted_state_fwd  # type: ignore[method-assign]
    model.action_encoder.forward = counted_act_fwd  # type: ignore[method-assign]

    # Default N == 1 short-circuit (both greedy and stochastic temperatures, Tensor & NumPy)
    res_greedy = model.act_single_step(state_1d, hist_2d, act_1, temperature=0.0)
    assert isinstance(res_greedy, SingleStepAction)
    assert res_greedy == (0, 0.0, None, True)
    chosen_idx, logp, v_pub, skipped_nn = res_greedy
    assert chosen_idx == 0 and logp == 0.0 and v_pub is None and skipped_nn is True
    assert calls["state"] == 0 and calls["action"] == 0

    res_stoch = model.act_single_step(
        state_1d.cpu().numpy(), hist_2d.cpu().numpy(), act_1.cpu().numpy(), temperature=1.0
    )
    assert res_stoch == (0, 0.0, None, True)
    assert calls["state"] == 0 and calls["action"] == 0

    # Optional compute_v_pub_if_singleton=True runs ONLY state_encoder + V_pub (still skips action_encoder!)
    res_vpub = model.act_single_step(
        state_1d, hist_2d, act_1, temperature=0.0, compute_v_pub_if_singleton=True
    )
    assert res_vpub.chosen_idx == 0
    assert res_vpub.logp == 0.0
    assert res_vpub.skipped_nn is False
    assert res_vpub.v_pub is not None
    assert calls["state"] == 1 and calls["action"] == 0

    expected_vpub = float(model.forward_v_pub(state_1d.unsqueeze(0), hist_2d.unsqueeze(0))[0].item())
    assert abs(res_vpub.v_pub - expected_vpub) < 1e-6

    # Multi-action N = 25 greedy matches exact argmax and segment_log_softmax
    act_25 = torch.randn((25, ACTION_DIM), device=device)
    res_25 = model.act_single_step(state_1d, hist_2d, act_25, temperature=0.0)
    assert res_25.skipped_nn is False
    assert res_25.v_pub is not None
    assert 0 <= res_25.chosen_idx < 25
    assert calls["action"] == 1

    with torch.no_grad():
        off_25 = torch.tensor([0, 25], dtype=torch.int64, device=device)
        out_25 = model.forward_public(
            state_1d.unsqueeze(0), hist_2d.unsqueeze(0), act_25, off_25, return_belief=False
        )
        ref_idx = int(out_25.flat_logits.argmax().item())
        ref_logp = float(segment_log_softmax(out_25.flat_logits, off_25)[ref_idx].item())
        ref_vpub = float(out_25.v_pub[0].item())
    assert res_25.chosen_idx == ref_idx
    assert abs(res_25.logp - ref_logp) < 1e-6
    assert abs(res_25.v_pub - ref_vpub) < 1e-6

    # Stochastic sampling with fixed generator is reproducible
    g1 = torch.Generator(device=device).manual_seed(555)
    g2 = torch.Generator(device=device).manual_seed(555)
    r1 = model.act_single_step(state_1d, hist_2d, act_25, temperature=1.0, generator=g1)
    r2 = model.act_single_step(state_1d, hist_2d, act_25, temperature=1.0, generator=g2)
    assert r1 == r2

    # Batched state_vec / history_seq rejected cleanly (both N == 1 and N > 1)
    batched_s = torch.randn((2, STATE_DIM), device=device)
    batched_h = torch.randn((2, HISTORY_LEN, HISTORY_DIM), device=device)
    with pytest.raises(ValueError, match="single-step state_vec"):
        model.act_single_step(batched_s, hist_2d, act_1, temperature=0.0)
    with pytest.raises(ValueError, match="single-step state_vec"):
        model.act_single_step(batched_s, hist_2d, act_25, temperature=0.0)
    with pytest.raises(ValueError, match="single-step history_seq"):
        model.act_single_step(state_1d, batched_h, act_25, temperature=0.0)

    # Non-finite temperatures (NaN / +-Inf) rejected cleanly
    for bad_temp in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="finite"):
            model.act_single_step(state_1d, hist_2d, act_25, temperature=bad_temp)
        with pytest.raises(ValueError, match="finite"):
            model.act_single_step(state_1d, hist_2d, act_1, temperature=bad_temp)

    # Read-only NumPy arrays (e.g. shared_memory / mmap views) emit ZERO PyTorch warnings
    s_ro = state_1d.cpu().numpy().copy()
    h_ro = hist_2d.cpu().numpy().copy()
    a_ro = act_25.cpu().numpy().copy()
    s_ro.flags.writeable = False
    h_ro.flags.writeable = False
    a_ro.flags.writeable = False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res_ro = model.act_single_step(s_ro, h_ro, a_ro, temperature=0.0)
    assert len(caught) == 0, f"Unexpected warnings on read-only NumPy input: {[str(w.message) for w in caught]}"
    assert res_ro.chosen_idx == res_25.chosen_idx
    assert abs(res_ro.logp - res_25.logp) < 1e-6


# ===========================================================================
# 7. Conserved 3x16+6 Belief Loss Exactness, Zero-Safety & Analytic Gradients
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_compute_belief_loss_exactness_and_edge_cases(device: str) -> None:
    # 7A. Exact distribution match -> KL == 0.0 (including interior fractions & exact zeros!)
    target_dist = torch.zeros((2, BELIEF_SEATS, BELIEF_CATS), dtype=torch.float64, device=device)
    target_mask = torch.zeros((2, BELIEF_CATS), dtype=torch.float64, device=device)
    # Cat 0: uniform [1/3, 1/3, 1/3]
    target_dist[0, :, 0] = 1.0 / 3.0
    target_mask[0, 0] = 1.0
    # Cat 1: exact one-hot [1, 0, 0]
    target_dist[0, 0, 1] = 1.0
    target_mask[0, 1] = 1.0
    # Cat 2: two-seat split [0.25, 0.75, 0.0]
    target_dist[1, 0, 2] = 0.25
    target_dist[1, 1, 2] = 0.75
    target_mask[1, 2] = 1.0
    # Cat 3..15 remain inactive (target_mask == 0, target_dist == 0)

    dist_logits = torch.full((2, BELIEF_SEATS, BELIEF_CATS), -50.0, dtype=torch.float64, device=device)
    dist_logits[0, :, 0] = 0.0
    dist_logits[0, 0, 1] = 50.0
    dist_logits[1, 0, 2] = math.log(0.25)
    dist_logits[1, 1, 2] = math.log(0.75)
    dist_logits[1, 2, 2] = -50.0
    dist_logits.requires_grad_(True)

    target_bombs = torch.tensor(
        [[1, 0, 1, 0, 0, 1], [0, 1, 0, 1, 0, 0]], dtype=torch.float64, device=device
    )
    bomb_logits = torch.where(target_bombs > 0.5, 40.0, -40.0).requires_grad_(True)

    total, metrics = compute_belief_loss(dist_logits, bomb_logits, target_dist, target_mask, target_bombs)
    assert float(metrics["kl_loss"]) == pytest.approx(0.0, abs=1e-12)
    assert float(metrics["bce_loss"]) == pytest.approx(0.0, abs=1e-12)
    assert float(total.detach()) == pytest.approx(0.0, abs=1e-12)
    assert float(metrics["active_entries"]) == 3.0
    total.backward()
    assert dist_logits.grad is not None and torch.isfinite(dist_logits.grad).all()
    assert bomb_logits.grad is not None and torch.isfinite(bomb_logits.grad).all()

    # 7B. Analytic gradient check: d(KL)/dz_s = (q_s - p_s) / active_entries for active (b, c), 0 for inactive!
    z = torch.randn((2, BELIEF_SEATS, BELIEF_CATS), dtype=torch.float64, device=device, requires_grad=True)
    b_z = torch.randn((2, BELIEF_BOMB_DIM), dtype=torch.float64, device=device, requires_grad=True)
    loss_kl_only, m2 = compute_belief_loss(
        z, b_z, target_dist, target_mask, target_bombs, dist_weight=1.0, bomb_weight=0.0
    )
    assert float(m2["kl_loss"]) >= 0.0
    loss_kl_only.backward()
    assert z.grad is not None
    q = F.softmax(z.detach(), dim=1)
    expected_grad = ((q - target_dist) * target_mask.unsqueeze(1)) / target_mask.sum()
    assert float((z.grad - expected_grad).abs().max().item()) < 1e-12

    # 7C. All-zero target_mask (e.g., endgame where no unseen cards remain): ZERO NaN in forward & backward!
    z_zero = torch.randn((3, BELIEF_SEATS, BELIEF_CATS), device=device, requires_grad=True)
    bz_zero = torch.randn((3, BELIEF_BOMB_DIM), device=device, requires_grad=True)
    zero_dist = torch.zeros_like(z_zero)
    zero_mask = torch.zeros((3, BELIEF_CATS), device=device)
    zero_bombs = torch.zeros_like(bz_zero)

    loss_zm, m_zm = compute_belief_loss(z_zero, bz_zero, zero_dist, zero_mask, zero_bombs)
    assert float(m_zm["kl_loss"]) == 0.0
    assert torch.isfinite(loss_zm)
    loss_zm.backward()
    assert z_zero.grad is not None and torch.isfinite(z_zero.grad).all()
    assert float(z_zero.grad.abs().max().item()) == 0.0
    assert bz_zero.grad is not None and torch.isfinite(bz_zero.grad).all()

    # 7D. Extreme logits (+-1e4) with zero-probability seats: ZERO NaN!
    z_ext = torch.tensor([[[1e4], [-1e4], [-1e4]]], device=device).expand(1, BELIEF_SEATS, BELIEF_CATS).clone()
    z_ext.requires_grad_(True)
    bz_ext = torch.zeros((1, BELIEF_BOMB_DIM), device=device, requires_grad=True)
    p_ext = torch.zeros((1, BELIEF_SEATS, BELIEF_CATS), device=device)
    p_ext[:, 0, :] = 0.5
    p_ext[:, 1, :] = 0.5
    mask_ext = torch.ones((1, BELIEF_CATS), device=device)
    bombs_ext = torch.zeros((1, BELIEF_BOMB_DIM), device=device)
    loss_ext, _ = compute_belief_loss(z_ext, bz_ext, p_ext, mask_ext, bombs_ext)
    assert torch.isfinite(loss_ext)
    loss_ext.backward()
    assert z_ext.grad is not None and torch.isfinite(z_ext.grad).all()

    # 7E. Float32 rounded targets [1/6, 5/6, 0.0] near q ≈ p: straight-through non-negativity prevents dead-zone!
    p_sixth = torch.zeros((1, BELIEF_SEATS, BELIEF_CATS), dtype=torch.float32, device=device)
    p_sixth[0, 0, 0] = 1.0 / 6.0
    p_sixth[0, 1, 0] = 5.0 / 6.0
    mask_sixth = torch.zeros((1, BELIEF_CATS), dtype=torch.float32, device=device)
    mask_sixth[0, 0] = 1.0
    # Perturb logits slightly around log(p) so q != p while kl_raw is tiny / near fp32 roundoff
    z_sixth = torch.full((1, BELIEF_SEATS, BELIEF_CATS), -30.0, dtype=torch.float32, device=device)
    z_sixth[0, 0, 0] = math.log(1.0 / 6.0) + 1e-4
    z_sixth[0, 1, 0] = math.log(5.0 / 6.0) - 1e-4
    z_sixth.requires_grad_(True)
    bz_sixth = torch.zeros((1, BELIEF_BOMB_DIM), dtype=torch.float32, device=device, requires_grad=True)
    bombs_sixth = torch.zeros((1, BELIEF_BOMB_DIM), dtype=torch.float32, device=device)

    loss_sixth, m_sixth = compute_belief_loss(
        z_sixth, bz_sixth, p_sixth, mask_sixth, bombs_sixth, dist_weight=1.0, bomb_weight=0.0
    )
    assert float(m_sixth["kl_loss"]) >= 0.0
    loss_sixth.backward()
    assert z_sixth.grad is not None
    p_norm_ref = p_sixth / p_sixth.sum(dim=1, keepdim=True).clamp(min=1e-12)
    q_sixth = F.softmax(z_sixth.detach(), dim=1)
    expected_g_sixth = (q_sixth - p_norm_ref) * mask_sixth.unsqueeze(1)
    assert float(z_sixth.grad[0, :2, 0].abs().min().item()) > 1e-6, "Clamp dead-zone killed gradient near q ≈ p!"
    assert float((z_sixth.grad - expected_g_sixth).abs().max().item()) < 1e-6

    # 7F. fp16 large-batch (active_entries = 80,000 > fp16 max 65,504) + extreme logits: stays finite float32!
    b_large = 5000
    z_fp16 = torch.randn((b_large, BELIEF_SEATS, BELIEF_CATS), dtype=torch.float16, device=device)
    z_fp16[0, 0, :] = 1e4
    z_fp16[0, 1:, :] = -1e4
    z_fp16.requires_grad_(True)
    bz_fp16 = torch.randn((b_large, BELIEF_BOMB_DIM), dtype=torch.float16, device=device, requires_grad=True)
    p_fp16 = torch.full((b_large, BELIEF_SEATS, BELIEF_CATS), 1.0 / 3.0, dtype=torch.float16, device=device)
    mask_fp16 = torch.ones((b_large, BELIEF_CATS), dtype=torch.float16, device=device)
    bombs_fp16 = torch.zeros((b_large, BELIEF_BOMB_DIM), dtype=torch.float16, device=device)

    loss_fp16, m_fp16 = compute_belief_loss(z_fp16, bz_fp16, p_fp16, mask_fp16, bombs_fp16)
    assert loss_fp16.dtype == torch.float32
    assert m_fp16["kl_loss"].dtype == torch.float32
    assert m_fp16["bce_loss"].dtype == torch.float32
    assert m_fp16["total_loss"].dtype == torch.float32
    assert m_fp16["active_entries"].dtype == torch.float32
    assert float(m_fp16["active_entries"]) == float(b_large * BELIEF_CATS)
    assert torch.isfinite(loss_fp16)
    assert all(torch.isfinite(v) for v in m_fp16.values())
    loss_fp16.backward()
    assert z_fp16.grad is not None and torch.isfinite(z_fp16.grad).all()
    assert bz_fp16.grad is not None and torch.isfinite(bz_fp16.grad).all()


# ===========================================================================
# 8. PrivilegedOracleCritic partner_mode Sensitivity & Phase 1A/1B Integration
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_oracle_critic_partner_mode_sensitivity(device: str) -> None:
    torch.manual_seed(88)
    model = DanKSv4Net(ModelConfig()).to(device)
    model.train()
    batch = _make_synthetic_batch([5, 8, 12, 7], device, seed=909)

    pm0 = torch.zeros((4,), dtype=torch.int64, device=device)
    pm1 = torch.ones((4,), dtype=torch.int64, device=device)

    v0 = model.forward_oracle_critic(batch["full_state"], batch["history_seq"], pm0)
    v1 = model.forward_oracle_critic(batch["full_state"], batch["history_seq"], pm1)

    diff = (v0 - v1).abs()
    assert float(diff.min().item()) > 1e-4, f"OracleCritic insensitive to partner_mode: diff={diff.tolist()}"

    # Both partner_mode embedding rows receive non-zero finite gradients
    model.zero_grad(set_to_none=True)
    pm_mixed = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=device)
    v_mixed = model.forward_oracle_critic(batch["full_state"], batch["history_seq"], pm_mixed)
    v_mixed.sum().backward()
    assert model.oracle_critic is not None
    emb_grad = model.oracle_critic.partner_mode_emb.weight.grad
    assert emb_grad is not None and torch.isfinite(emb_grad).all()
    assert float(emb_grad[0].abs().sum().item()) > 0.0
    assert float(emb_grad[1].abs().sum().item()) > 0.0

    # Boolean, float, or complex partner_mode must be rejected cleanly with TypeError
    with pytest.raises(TypeError):
        model.forward_oracle_critic(
            batch["full_state"], batch["history_seq"], torch.tensor([False, True, False, True], device=device)
        )
    with pytest.raises(TypeError):
        model.forward_oracle_critic(
            batch["full_state"], batch["history_seq"], torch.zeros((4,), dtype=torch.float32, device=device)
        )
    with pytest.raises(TypeError):
        model.forward_oracle_critic(
            batch["full_state"], batch["history_seq"], torch.zeros((4,), dtype=torch.complex64, device=device)
        )

    # Out-of-range integer partner_mode (-1 or 2) must raise ValueError BEFORE embedding lookup (no CUDA assert!)
    with pytest.raises(ValueError, match="partner_mode values"):
        model.forward_oracle_critic(
            batch["full_state"], batch["history_seq"], torch.tensor([0, -1, 1, 0], dtype=torch.int64, device=device)
        )
    with pytest.raises(ValueError, match="partner_mode values"):
        model.forward_oracle_critic(
            batch["full_state"], batch["history_seq"], torch.tensor([0, 1, 2, 0], dtype=torch.int64, device=device)
        )
    # Confirm CUDA context remains clean and operational after rejected OOB calls
    v_ok = model.forward_oracle_critic(batch["full_state"], batch["history_seq"], pm0)
    assert torch.isfinite(v_ok).all()


@pytest.mark.parametrize("amp_dtype", [torch.float16, torch.bfloat16])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for AMP fp16/bf16 test")
def test_cuda_amp_forward_backward_stability_and_b1_parity(amp_dtype: torch.dtype) -> None:
    torch.manual_seed(33)
    model = DanKSv4Net(ModelConfig()).to("cuda").train()
    batch = _make_synthetic_batch(RAGGED_N, "cuda", seed=44)

    model.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=amp_dtype):
        out = model(
            batch["state_vec"],
            batch["history_seq"],
            batch["flat_actions"],
            batch["offsets"],
            full_state=batch["full_state"],
            partner_mode=batch["partner_mode"],
            return_belief=True,
        )
        assert out.belief_dist_logits is not None and out.belief_bomb_logits is not None
        assert out.oracle_value is not None
        b_loss, b_metrics = compute_belief_loss(
            out.belief_dist_logits,
            out.belief_bomb_logits,
            batch["target_dist"],
            batch["target_mask"],
            batch["target_bombs"],
        )
        assert b_loss.dtype == torch.float32
        assert b_metrics["active_entries"].dtype == torch.float32
        loss = out.flat_logits.float().pow(2).mean() + out.v_pub.float().pow(2).mean() + out.oracle_value.float().pow(2).mean() + b_loss

    assert torch.isfinite(loss)
    loss.backward()
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # AMP B == 1 fast path vs B > 1 CSR path parity (SingleQueryAttnPool + ActionSetInteraction)
    model.eval()
    offsets_cpu = batch["offsets"].cpu().tolist()
    tol = 5e-3 if amp_dtype == torch.float16 else 2e-2
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dtype):
        batched_pub = model.forward_public(
            batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=False
        )
        for i, n_i in enumerate(RAGGED_N):
            start, end = offsets_cpu[i], offsets_cpu[i + 1]
            single_off = torch.tensor([0, n_i], dtype=torch.int64, device="cuda")
            single_pub = model.forward_public(
                batch["state_vec"][i : i + 1],
                batch["history_seq"][i : i + 1],
                batch["flat_actions"][start:end],
                single_off,
                return_belief=False,
            )
            diff_l = float((batched_pub.flat_logits[start:end] - single_pub.flat_logits).abs().max().item())
            assert diff_l < tol, f"AMP {amp_dtype} seg {i} (N={n_i}) B=1 vs B=8 diff={diff_l}"

        # Direct SingleQueryAttnPool parity under AMP fp16/bf16 on identical inputs
        h_s_amp = torch.randn((len(RAGGED_N), model.config.d_model), device="cuda", dtype=amp_dtype)
        u_amp = torch.randn((sum(RAGGED_N), model.config.d_action), device="cuda", dtype=amp_dtype)
        pooled_batched = model.interaction.attn_pool(h_s_amp, u_amp, batch["offsets"])
        attn_tol = 2e-3 if amp_dtype == torch.float16 else 1e-2
        for i, n_i in enumerate(RAGGED_N):
            start, end = offsets_cpu[i], offsets_cpu[i + 1]
            single_off = torch.tensor([0, n_i], dtype=torch.int64, device="cuda")
            pooled_single = model.interaction.attn_pool(h_s_amp[i : i + 1], u_amp[start:end], single_off)
            diff_p = float((pooled_batched[i : i + 1] - pooled_single).abs().max().item())
            assert diff_p < attn_tol, f"SingleQueryAttnPool AMP {amp_dtype} seg {i} (N={n_i}) diff={diff_p}"


@pytest.mark.parametrize("device", DEVICES)
def test_end_to_end_phase1a_and_phase1b_integration(device: str) -> None:
    """Verify Phase 1A encoders -> Phase 1B CSRRolloutBuffer -> Phase 1C DanKSv4Net seamless pipeline."""
    rng = np.random.default_rng(2026)
    deck = [c for c in IDX_TO_CARD for _ in range(2)]
    assert len(deck) == 108
    perm = rng.permutation(108)
    all_4_hands = [
        [deck[int(idx)] for idx in perm[s * 27 : (s + 1) * 27]]
        for s in range(4)
    ]
    level = "5"
    model = DanKSv4Net(ModelConfig()).to(device)
    buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
    )

    for seat, pm_mode in ((0, PARTNER_MODE_WILD), (2, PARTNER_MODE_SELFPLAY)):
        my_hand = all_4_hands[seat]
        played_4 = [[], [], [], []]
        public_counts = [27, 27, 27, 27]
        state_vec, hist_seq = encode_public_state(
            my_seat=seat,
            level=level,
            my_hand=my_hand,
            public_counts_rel=public_counts,
            played_by_rel_seat=played_4,
            current_kind=None,
            current_rank=None,
            current_size=0,
            current_cards=None,
            last_player_rel=None,
            history_events=[],
        )
        # Build a few legal single-card plays using deduplicate_legal_actions
        raw_actions = [("Single", None, [c]) for c in my_hand[:10]]
        canon_actions = deduplicate_legal_actions(my_hand, level, raw_actions)
        act_mat = encode_actions_vectorized(my_hand, level, canon_actions, public_counts, current_kind=None)
        full_state = encode_privileged_full_state(seat, level, all_4_hands, pm_mode, state_vec)
        b_dist, b_mask, b_bombs = encode_belief_targets(seat, level, all_4_hands)

        step_res = model.act_single_step(state_vec, hist_seq, act_mat, temperature=0.0)
        assert step_res.skipped_nn is False
        assert step_res.v_pub is not None

        buf.add(
            action_feats=act_mat,
            state_feats=state_vec,
            history=hist_seq,
            full_state=full_state,
            partner_mode=pm_mode,
            episode_id=1,
            seat_id=seat,
            chosen_local_idx=step_res.chosen_idx,
            old_logp=step_res.logp,
            old_value=0.0,
            reward=1.0 if seat == 0 else -1.0,
            done=True,
            belief_dist=b_dist,
            belief_mask=b_mask,
            belief_bombs=b_bombs,
        )

    buf.finalize()
    buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95)
    mbs = list(buf.iter_action_budget_minibatches(max_action_tokens=1024, device=device, shuffle=False))
    assert len(mbs) == 1
    mb = mbs[0]

    out = model(
        mb.state_feats,
        mb.history,
        mb.flat_actions,
        mb.offsets,
        full_state=mb.full_state,
        partner_mode=mb.partner_mode,
        return_belief=True,
    )
    assert out.flat_logits.shape == (mb.num_action_tokens,)
    assert out.v_pub.shape == (mb.num_steps,)
    assert out.oracle_value is not None and out.oracle_value.shape == (mb.num_steps,)
    assert out.belief_dist_logits is not None and out.belief_bomb_logits is not None

    b_loss, b_metrics = compute_belief_loss(
        out.belief_dist_logits,
        out.belief_bomb_logits,
        mb.belief_dist,
        mb.belief_mask,
        mb.belief_bombs,
    )
    assert torch.isfinite(b_loss)
    assert float(b_metrics["kl_loss"]) >= 0.0


# ===========================================================================
# 9. Wave 5 Rev2: PrivilegedOracleCritic opponent_bucket Conditioning
# ===========================================================================


def test_opponent_bucket_constants_and_legacy_config_compat() -> None:
    assert NUM_OPPONENT_BUCKETS == 4
    assert OPP_BUCKET_HCO_WINNER == 0
    assert OPP_BUCKET_FABLEDAN == 1
    assert OPP_BUCKET_PFSP_ANCHOR == 2
    assert OPP_BUCKET_PFSP_HIST == 3

    # Verify re-exports in DanKS_v4.model.network
    assert model_network.NUM_OPPONENT_BUCKETS == NUM_OPPONENT_BUCKETS
    assert model_network.OPP_BUCKET_HCO_WINNER == OPP_BUCKET_HCO_WINNER
    assert model_network.OPP_BUCKET_FABLEDAN == OPP_BUCKET_FABLEDAN
    assert model_network.OPP_BUCKET_PFSP_ANCHOR == OPP_BUCKET_PFSP_ANCHOR
    assert model_network.OPP_BUCKET_PFSP_HIST == OPP_BUCKET_PFSP_HIST

    # Legacy serialized ModelConfig dict without num_opponent_buckets deserializes cleanly to default 4
    legacy_dict = ModelConfig().to_dict()
    assert legacy_dict.pop("num_opponent_buckets") == 4
    restored = ModelConfig.from_dict(legacy_dict)
    assert restored.num_opponent_buckets == NUM_OPPONENT_BUCKETS
    assert restored == ModelConfig()

    with pytest.raises(ValueError, match="num_opponent_buckets"):
        ModelConfig(num_opponent_buckets=0)


@pytest.mark.parametrize("device", DEVICES)
def test_oracle_critic_opponent_bucket_validation_zero_init_and_legacy_load(
    tmp_path: Path, device: str
) -> None:
    torch.manual_seed(505)
    model = DanKSv4Net(ModelConfig()).to(device).eval()
    assert model.oracle_critic is not None

    # Zero-initialized training-only embeddings
    assert float(model.oracle_critic.opp_bucket_emb.weight.abs().max().item()) == 0.0
    assert float(model.oracle_critic.opp_bucket_bias.weight.abs().max().item()) == 0.0
    assert model.oracle_critic.opp_bucket_emb.weight.shape == (NUM_OPPONENT_BUCKETS, model.config.oracle_hidden_dim)
    assert model.oracle_critic.opp_bucket_bias.weight.shape == (NUM_OPPONENT_BUCKETS, 1)

    batch = _make_synthetic_batch([4, 6, 3, 5], device, seed=606)
    fs = batch["full_state"]
    hs = batch["history_seq"]
    pm = batch["partner_mode"]

    with torch.no_grad():
        v_none = model.forward_oracle_critic(fs, hs, pm)
        v_none_explicit = model.forward_oracle_critic(fs, hs, pm, opponent_bucket=None)
        assert torch.equal(v_none, v_none_explicit)

        # At zero-init, EVERY valid bucket 0..3 produces bit-exact 0.0 identical output to None / legacy!
        for b_id in range(NUM_OPPONENT_BUCKETS):
            opp_t = torch.full((4,), b_id, dtype=torch.int64, device=device)
            v_b = model.forward_oracle_critic(fs, hs, pm, opponent_bucket=opp_t)
            assert float((v_b - v_none).abs().max().item()) == 0.0

        opp_all = torch.tensor(
            [OPP_BUCKET_HCO_WINNER, OPP_BUCKET_FABLEDAN, OPP_BUCKET_PFSP_ANCHOR, OPP_BUCKET_PFSP_HIST],
            dtype=torch.int64,
            device=device,
        )
        out_full = model(
            batch["state_vec"],
            hs,
            batch["flat_actions"],
            batch["offsets"],
            full_state=fs,
            partner_mode=pm,
            opponent_bucket=opp_all,
            return_belief=False,
        )
        assert out_full.oracle_value is not None
        assert float((out_full.oracle_value - v_none).abs().max().item()) == 0.0

    # Validation: reject invalid dtype, shape, and out-of-range values before embedding lookup!
    for bad_dtype_t in (
        torch.tensor([False, True, False, True], device=device),
        torch.zeros((4,), dtype=torch.float32, device=device),
        torch.zeros((4,), dtype=torch.complex64, device=device),
    ):
        with pytest.raises(TypeError, match="opponent_bucket"):
            model.forward_oracle_critic(fs, hs, pm, opponent_bucket=bad_dtype_t)

    for bad_shape_t in (
        torch.zeros((4, 1), dtype=torch.int64, device=device),
        torch.zeros((3,), dtype=torch.int64, device=device),
    ):
        with pytest.raises(ValueError, match="opponent_bucket must have shape"):
            model.forward_oracle_critic(fs, hs, pm, opponent_bucket=bad_shape_t)

    for oob_vals in ([0, -1, 1, 2], [0, 1, 2, NUM_OPPONENT_BUCKETS]):
        with pytest.raises(ValueError, match="opponent_bucket values"):
            model.forward_oracle_critic(
                fs, hs, pm, opponent_bucket=torch.tensor(oob_vals, dtype=torch.int64, device=device)
            )

    with pytest.raises(ValueError, match="full_state must be provided"):
        model(
            batch["state_vec"],
            hs,
            batch["flat_actions"],
            batch["offsets"],
            opponent_bucket=opp_all,
        )

    # Empty batch with opponent_bucket=None and empty opponent_bucket=[0] works; bad dtype/shape rejected
    e_fs = torch.empty((0, FULL_STATE_DIM), device=device)
    e_hs = torch.empty((0, HISTORY_LEN, HISTORY_DIM), device=device)
    e_pm = torch.empty((0,), dtype=torch.int64, device=device)
    e_opp = torch.empty((0,), dtype=torch.int64, device=device)
    assert model.forward_oracle_critic(e_fs, e_hs, e_pm, opponent_bucket=e_opp).shape == (0,)
    with pytest.raises(TypeError, match="opponent_bucket"):
        model.forward_oracle_critic(
            e_fs, e_hs, e_pm, opponent_bucket=torch.empty((0,), dtype=torch.float32, device=device)
        )

    # Legacy state_dict compatibility (missing opp_bucket_emb / opp_bucket_bias):
    # loads cleanly with strict=False, keeps zero-init embeddings, and yields exact 0.0 identical output!
    legacy_sd = {
        k: v.clone()
        for k, v in model.state_dict().items()
        if "opp_bucket_emb" not in k and "opp_bucket_bias" not in k
    }
    loaded_model = DanKSv4Net(ModelConfig()).to(device).eval()
    incompatible = loaded_model.load_state_dict(legacy_sd, strict=False)
    assert set(incompatible.missing_keys) == {
        "oracle_critic.opp_bucket_emb.weight",
        "oracle_critic.opp_bucket_bias.weight",
    }
    assert incompatible.unexpected_keys == []
    with torch.no_grad():
        v_loaded = loaded_model.forward_oracle_critic(fs, hs, pm, opponent_bucket=opp_all)
        assert float((v_loaded - v_none).abs().max().item()) == 0.0

    # Deploy param count and stripping invariants remain 100% intact!
    expected_deploy_total = model.parameter_counts()["deploy_total"]
    assert 8_000_000 <= expected_deploy_total <= 11_000_000
    deploy_sd = model.deploy_state_dict()
    assert not any("opp_bucket" in k or "oracle_critic" in k for k in deploy_sd.keys())

    ckpt_path = tmp_path / "deploy_wave5.pt"
    info = model.export_deploy_checkpoint(ckpt_path)
    assert info["num_params"] == expected_deploy_total
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert not any("opp_bucket" in k or "oracle_critic" in k for k in raw["state_dict"].keys())
    # Also confirm legacy deploy checkpoint lacking num_opponent_buckets in config loads cleanly
    legacy_deploy_path = tmp_path / "legacy_deploy_wave5.pt"
    legacy_cfg = dict(raw["config"])
    legacy_cfg.pop("num_opponent_buckets")
    torch.save({**raw, "config": legacy_cfg}, legacy_deploy_path)
    dep_loaded, _ = load_deploy_checkpoint(legacy_deploy_path, map_location=device)
    assert dep_loaded.config.num_opponent_buckets == NUM_OPPONENT_BUCKETS
    assert dep_loaded.parameter_counts()["deploy_total"] == expected_deploy_total


@pytest.mark.parametrize("device", DEVICES)
def test_oracle_critic_opponent_bucket_gradients_and_regime_separation(device: str) -> None:
    torch.manual_seed(707)
    model = DanKSv4Net(ModelConfig()).to(device).train()
    assert model.oracle_critic is not None
    model.assert_oracle_disjoint()

    batch = _make_synthetic_batch([3, 5, 4, 6], device, seed=808)
    fs = batch["full_state"]
    hs = batch["history_seq"]
    pm = batch["partner_mode"]
    opp = torch.tensor(
        [OPP_BUCKET_HCO_WINNER, OPP_BUCKET_FABLEDAN, OPP_BUCKET_PFSP_ANCHOR, OPP_BUCKET_PFSP_HIST],
        dtype=torch.int64,
        device=device,
    )
    targets = torch.tensor([0.2, 0.8, -0.3, -0.9], dtype=torch.float32, device=device)

    model.zero_grad(set_to_none=True)
    v_pred = model.forward_oracle_critic(fs, hs, pm, opponent_bucket=opp)
    loss = F.mse_loss(v_pred, targets)
    loss.backward()

    # Gradients flow cleanly into BOTH opp_bucket_emb and opp_bucket_bias across all 4 buckets
    emb_g = model.oracle_critic.opp_bucket_emb.weight.grad
    bias_g = model.oracle_critic.opp_bucket_bias.weight.grad
    assert emb_g is not None and torch.isfinite(emb_g).all()
    assert bias_g is not None and torch.isfinite(bias_g).all()
    for b_id in range(NUM_OPPONENT_BUCKETS):
        assert float(emb_g[b_id].abs().sum().item()) > 0.0
        assert float(bias_g[b_id].abs().sum().item()) > 0.0

    # Zero gradient leakage into ANY actor / V_pub / belief parameter!
    for p in model.public_parameters():
        assert p.grad is None, "opponent_bucket oracle critic loss leaked gradient into public parameter!"

    # After updating embeddings, distinct opponent buckets cleanly separate predicted values
    with torch.no_grad():
        model.oracle_critic.opp_bucket_emb.weight.sub_(0.1 * emb_g)
        model.oracle_critic.opp_bucket_bias.weight.sub_(0.1 * bias_g)

        v_by_bucket = [
            model.forward_oracle_critic(
                fs, hs, pm, opponent_bucket=torch.full((4,), b_id, dtype=torch.int64, device=device)
            )
            for b_id in range(NUM_OPPONENT_BUCKETS)
        ]
        # Distinct target buckets (e.g. FableDan +0.8 vs PFSP_HIST -0.9) separate clearly
        sep = float((v_by_bucket[OPP_BUCKET_FABLEDAN] - v_by_bucket[OPP_BUCKET_PFSP_HIST]).abs().min().item())
        assert sep > 1e-3, f"Opponent buckets failed to separate after update: sep={sep}"


# ===========================================================================
# 10. DanKS v4.5-Full Architectural Invariants & Edge Cases
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_v45_legacy_use_belief_in_actor_false_strips_and_rejects_belief_head(
    tmp_path: Path, device: str
) -> None:
    torch.manual_seed(1001)
    cfg = ModelConfig(use_belief_in_actor=False)
    assert forbidden_deploy_prefixes(cfg) == ("oracle_critic.", "belief_head.")
    assert forbidden_deploy_prefixes(ModelConfig(use_belief_in_actor=True)) == ("oracle_critic.",)

    full_model = DanKSv4Net(cfg, deploy_only=False).to(device).eval()
    assert full_model.belief_head is not None
    assert full_model.belief_actor_proj is None

    ckpt_path = tmp_path / "legacy_no_actor_belief_deploy.pt"
    full_model.export_deploy_checkpoint(ckpt_path)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd_keys = list(raw["state_dict"].keys())
    assert not any(k.startswith("oracle_critic.") for k in sd_keys)
    assert not any(k.startswith("belief_head.") for k in sd_keys)
    assert not any(k.startswith("belief_actor_proj.") for k in sd_keys)

    dep_model, _ = load_deploy_checkpoint(ckpt_path, map_location=device)
    assert dep_model.deploy_only is True
    assert dep_model.oracle_critic is None
    assert dep_model.belief_head is None
    assert dep_model.belief_actor_proj is None

    batch = _make_synthetic_batch([1, 7, 25], device, seed=1002)
    with torch.no_grad():
        fo = full_model.forward_public(
            batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=False
        )
        do = dep_model.forward_public(
            batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=True
        )
        assert do.belief_dist_logits is None and do.belief_bomb_logits is None
        diff_l = float((fo.flat_logits - do.flat_logits).abs().max().item())
        diff_v = float((fo.v_pub - do.v_pub).abs().max().item())
        if device == "cpu":
            assert diff_l == 0.0 and diff_v == 0.0
        else:
            assert diff_l < 1e-6 and diff_v < 1e-6

    # Tampering a legacy deploy checkpoint with a belief_head key must fail loudly!
    bad_belief_path = tmp_path / "tampered_belief.pt"
    torch.save(
        {**raw, "state_dict": {**raw["state_dict"], "belief_head.bomb_out.bias": torch.zeros(6)}},
        bad_belief_path,
    )
    with pytest.raises(ValueError, match="forbidden"):
        load_deploy_checkpoint(bad_belief_path, map_location="cpu")


@pytest.mark.parametrize("device", DEVICES)
def test_v45_gpu_action_feature_expander_exact_level_perms_and_unseen_dominance(device: str) -> None:
    expander = GPUActionFeatureExpander().to(device)
    assert sum(p.numel() for p in expander.parameters()) == 0
    assert len(expander.state_dict()) == 0, "GPUActionFeatureExpander buffers must be non-persistent!"
    assert expander.expanded_dim == ACTION_DIM + 198 == 326

    # Build real multi-level game turns spanning 4 distinct levels (2, 5, T, A)
    rng = np.random.default_rng(4545)
    deck = [c for c in IDX_TO_CARD for _ in range(2)]
    states_list: list[np.ndarray] = []
    actions_list: list[np.ndarray] = []
    lengths: list[int] = []
    levels_used = ["2", "5", "T", "A"]

    for lvl in levels_used:
        perm = rng.permutation(108)
        all_4_hands = [[deck[int(idx)] for idx in perm[s * 27 : (s + 1) * 27]] for s in range(4)]
        my_hand = list(all_4_hands[0])
        # Guarantee RJ and a low card are present for dominance checks, and make RJ unseen=0 by putting both in played/hand
        played_self: list[str] = []
        played_others = [[], [], []]
        # Move any RJ from opponents into played_others[0] so my_hand's BJ (if present) or RJ has exact known unseen higher!
        for opp_i in range(1, 4):
            while "RJ" in all_4_hands[opp_i]:
                all_4_hands[opp_i].remove("RJ")
                played_others[opp_i - 1].append("RJ")
        pub_counts = [len(h) for h in all_4_hands]
        state_vec, _ = encode_public_state(
            my_seat=0,
            level=lvl,
            my_hand=my_hand,
            public_counts_rel=pub_counts,
            played_by_rel_seat=[played_self, *played_others],
            current_kind="Single",
            current_rank="2" if lvl != "2" else "3",
            current_size=1,
            current_cards=["S2" if lvl != "2" else "S3"],
            last_player_rel=1,
            history_events=[],
        )
        raw_actions = [("PASS", "PASS", [])]
        for c in sorted(set(my_hand))[:12]:
            raw_actions.append(("Single", None, [c]))
        # Add a synthetic 4-bomb if hand has 4 of any rank
        canon_actions = deduplicate_legal_actions(my_hand, lvl, raw_actions)
        act_mat = encode_actions_vectorized(my_hand, lvl, canon_actions, pub_counts, current_kind="Single")
        states_list.append(state_vec)
        actions_list.append(act_mat)
        lengths.append(len(canon_actions))

    state_t = torch.from_numpy(np.stack(states_list, axis=0)).to(device)
    flat_a_t = torch.from_numpy(np.concatenate(actions_list, axis=0)).to(device)
    offsets_t = _make_offsets(lengths, device)
    offsets_cpu = offsets_t.cpu().tolist()

    expanded_batched = expander(state_t, flat_a_t, action_offsets=offsets_t)
    assert expanded_batched.shape == (sum(lengths), 326)
    assert torch.isfinite(expanded_batched).all()

    upper_np = np.triu(np.ones((15, 15), dtype=np.float32), k=1)

    for b_idx, lvl in enumerate(levels_used):
        s0, s1 = offsets_cpu[b_idx], offsets_cpu[b_idx + 1]
        single_off = torch.tensor([0, s1 - s0], dtype=torch.int64, device=device)
        expanded_single = expander(state_t[b_idx : b_idx + 1], flat_a_t[s0:s1], action_offsets=single_off)

        # Bit-exact parity between B==1 fast path and B>1 batched path!
        assert float((expanded_batched[s0:s1] - expanded_single).abs().max().item()) == 0.0

        exp_np = expanded_single.cpu().numpy()
        st_np = states_list[b_idx]
        act_np = actions_list[b_idx]
        lvl_idx = LEVEL_TO_IDX[lvl]
        perm_lvl = LEVEL_PERMS[lvl_idx]

        # 1. Original 128 dims preserved identically
        np.testing.assert_allclose(exp_np[:, :128], act_np, atol=0.0, rtol=0.0)

        # 2. played_lvl [128:182], after_nat [182:236], after_lvl [236:290]
        played_nat_ref = act_np[:, ACTION_OFFSET_PLAYED_NAT : ACTION_OFFSET_PLAYED_NAT + CARD_DIM]
        my_hand_nat_ref = st_np[STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + CARD_DIM]
        after_nat_ref = np.clip(my_hand_nat_ref[None, :] - played_nat_ref, 0.0, 1.0)
        played_lvl_ref = played_nat_ref[:, perm_lvl]
        after_lvl_ref = after_nat_ref[:, perm_lvl]

        np.testing.assert_allclose(exp_np[:, 128:182], played_lvl_ref, atol=1e-6)
        np.testing.assert_allclose(exp_np[:, 182:236], after_nat_ref, atol=1e-6)
        np.testing.assert_allclose(exp_np[:, 236:290], after_lvl_ref, atol=1e-6)

        # 3. Rank & suit summaries [290:305], [305:320], [320:324]
        after_rank_ref = np.concatenate(
            [after_lvl_ref[:, :52].reshape(-1, 4, 13).sum(axis=1) * 0.25, after_lvl_ref[:, 52:54]], axis=-1
        )
        played_rank_ref = np.concatenate(
            [played_lvl_ref[:, :52].reshape(-1, 4, 13).sum(axis=1) * 0.25, played_lvl_ref[:, 52:54]], axis=-1
        )
        after_suit_ref = after_lvl_ref[:, :52].reshape(-1, 4, 13).sum(axis=2) * (2.0 / 13.0)
        np.testing.assert_allclose(exp_np[:, 290:305], after_rank_ref, atol=1e-6)
        np.testing.assert_allclose(exp_np[:, 305:320], played_rank_ref, atol=1e-6)
        np.testing.assert_allclose(exp_np[:, 320:324], after_suit_ref, atol=1e-6)

        # 4. Exact unseen higher-card dominance [324:326] against explicit sum_{k > r}
        unseen_lvl_ref = st_np[STATE_OFFSET_UNSEEN_LVL : STATE_OFFSET_UNSEEN_LVL + CARD_DIM]
        unseen_rank_raw = np.concatenate(
            [unseen_lvl_ref[:52].reshape(4, 13).sum(axis=0) * 2.0, unseen_lvl_ref[52:54] * 2.0]
        )
        higher_by_rank = np.array([unseen_rank_raw[r + 1 :].sum() for r in range(15)], dtype=np.float32)
        np.testing.assert_allclose(unseen_rank_raw @ upper_np.T, higher_by_rank, atol=1e-5)

        rank_oh_15 = act_np[:, ACTION_OFFSET_RANK_LVL_OH : ACTION_OFFSET_RANK_LVL_OH + 15]
        higher_cnt_ref = (rank_oh_15 * higher_by_rank[None, :]).sum(axis=-1)
        higher_norm_ref = np.clip(higher_cnt_ref / 16.0, 0.0, 2.0)
        is_highest_ref = (
            (1.0 - act_np[:, ACTION_COL_IS_PASS])
            * (1.0 - act_np[:, ACTION_COL_IS_BOMB_FAMILY])
            * (higher_cnt_ref < 0.5).astype(np.float32)
        )
        np.testing.assert_allclose(exp_np[:, 324], higher_norm_ref, atol=1e-6)
        np.testing.assert_allclose(exp_np[:, 325], is_highest_ref, atol=1e-6)
        # PASS row (index 0) must have higher_unseen_norm == 0.0 and is_highest_unseen_nonbomb == 0.0
        assert exp_np[0, 324] == 0.0
        assert exp_np[0, 325] == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_v45_turn0_all_zero_history_nan_free_forward_and_backward(device: str) -> None:
    torch.manual_seed(4501)
    model = DanKSv4Net(ModelConfig(), deploy_only=False).to(device).train()

    # Batch with rows 0 & 2 completely all-zero turn-0 history, row 1 with 1 valid event, row 3 with 64 valid events
    lens = [3, 10, 1, 15]
    batch = _make_synthetic_batch(lens, device, seed=4502)
    hist = torch.zeros((4, HISTORY_LEN, HISTORY_DIM), device=device)
    hist[1, -1, :31] = 0.5
    hist[1, -1, HIST_COL_IS_VALID_EVENT] = 1.0
    hist[3, :, :31] = 0.25
    hist[3, :, HIST_COL_IS_VALID_EVENT] = 1.0

    assert model.state_encoder.history_encoder is not None
    h_emb = model.state_encoder.history_encoder(hist)
    assert torch.isfinite(h_emb).all()
    # Turn-0 all-zero rows MUST produce exact 0.0 history embedding!
    assert float(h_emb[0].abs().max().item()) == 0.0
    assert float(h_emb[2].abs().max().item()) == 0.0
    assert float(h_emb[1].abs().sum().item()) > 0.0
    assert float(h_emb[3].abs().sum().item()) > 0.0

    # All-zero entire batch forward + backward (including AMP on CUDA!)
    hist_all_zero = torch.zeros_like(hist)
    amp_dtypes: list[torch.dtype | None] = [None]
    if device == "cuda":
        amp_dtypes.extend([torch.float16, torch.bfloat16])

    for amp_dt in amp_dtypes:
        model.zero_grad(set_to_none=True)
        ctx = torch.autocast("cuda", dtype=amp_dt) if amp_dt is not None else torch.enable_grad()
        with ctx:
            out = model(
                batch["state_vec"],
                hist_all_zero,
                batch["flat_actions"],
                batch["offsets"],
                full_state=batch["full_state"],
                partner_mode=batch["partner_mode"],
                return_belief=True,
            )
            assert out.belief_dist_logits is not None and out.belief_bomb_logits is not None
            assert out.oracle_value is not None
            b_loss, _ = compute_belief_loss(
                out.belief_dist_logits,
                out.belief_bomb_logits,
                batch["target_dist"],
                batch["target_mask"],
                batch["target_bombs"],
            )
            loss = (
                out.flat_logits.float().pow(2).mean()
                + out.v_pub.float().pow(2).mean()
                + out.oracle_value.float().pow(2).mean()
                + b_loss
            )
        assert torch.isfinite(loss), f"Non-finite loss on turn-0 zero history (dev={device}, amp={amp_dt})"
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), (
                f"Non-finite/None grad on {name} under turn-0 zero history (dev={device}, amp={amp_dt})"
            )


@pytest.mark.parametrize("device", DEVICES)
def test_v45_kind_balanced_pooling_cardinality_invariance(device: str) -> None:
    torch.manual_seed(4510)
    d_a = 64
    u_pass = torch.randn((1, d_a), device=device)
    u_single = torch.randn((1, d_a), device=device) + 2.5

    # Case A: 1 PASS (kind=0) + 1 Single (kind=1)
    u_small = torch.cat([u_pass, u_single], dim=0)
    k_small = torch.tensor([0, 1], dtype=torch.int64, device=device)
    seg_small = torch.zeros((2,), dtype=torch.int64, device=device)

    # Case B: 1 PASS (kind=0) + 80 identical copies of Single (kind=1)
    u_skewed = torch.cat([u_pass, u_single.expand(80, -1).clone()], dim=0)
    k_skewed = torch.tensor([0] + [1] * 80, dtype=torch.int64, device=device)
    seg_skewed = torch.zeros((81,), dtype=torch.int64, device=device)

    expected = 0.5 * (u_pass + u_single)

    # B == 1 path
    p_small_b1 = model_network._kind_balanced_pool(u_small, None, 1, k_small)
    p_skewed_b1 = model_network._kind_balanced_pool(u_skewed, None, 1, k_skewed)
    assert float((p_small_b1 - expected).abs().max().item()) < 1e-6
    assert float((p_skewed_b1 - expected).abs().max().item()) < 1e-6
    assert float((p_small_b1 - p_skewed_b1).abs().max().item()) < 1e-6

    # Batched B == 2 path (seg 0 = small, seg 1 = skewed) with autograd backward!
    u_both = torch.cat([u_small, u_skewed], dim=0).detach().requires_grad_(True)
    k_both = torch.cat([k_small, k_skewed], dim=0)
    seg_both = torch.cat([seg_small, torch.ones_like(seg_skewed)], dim=0)
    p_both = model_network._kind_balanced_pool(u_both, seg_both, 2, k_both)
    assert p_both.shape == (2, d_a)
    assert float((p_both[0] - p_both[1]).abs().max().item()) < 1e-6
    assert float((p_both[0:1] - expected).abs().max().item()) < 1e-6

    p_both.sum().backward()
    assert u_both.grad is not None and torch.isfinite(u_both.grad).all()


@pytest.mark.parametrize("device", DEVICES)
def test_v45_belief_actor_proj_zero_init_identity_and_policy_detach(device: str) -> None:
    torch.manual_seed(4520)
    model = DanKSv4Net(ModelConfig(), deploy_only=False).to(device).train()
    assert model.belief_head is not None and model.belief_actor_proj is not None

    batch = _make_synthetic_batch([4, 9, 12], device, seed=4521)

    # 1. Step-0 exact identity: final linear of belief_actor_proj is zero-init, so perturbing belief_head
    #    must produce zero change in flat_logits (0.0 on CPU, <1e-7 on CUDA allowing 1-ULP cuDNN noise)!
    with torch.no_grad():
        out_before = model.forward_public(
            batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=False
        )
        # Non-constant per-seat shifts so softmax(dim=1) actually changes sharply!
        model.belief_head.dist_out.bias[:16].add_(3.0)
        model.belief_head.dist_out.bias[16:32].sub_(3.0)
        model.belief_head.bomb_out.bias.add_(2.0)
        out_after_b = model.forward_public(
            batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=False
        )
        step0_diff = float((out_before.flat_logits - out_after_b.flat_logits).abs().max().item())
        if device == "cpu":
            assert step0_diff == 0.0
        else:
            assert step0_diff < 1e-7, f"Expected step-0 identity, got diff={step0_diff}"

    # 2. Once belief_actor_proj has non-zero weights, belief_head outputs DO modulate actor logits,
    #    while policy-only loss STILL sends ZERO gradient into belief_head (strict .detach() barrier)!
    with torch.no_grad():
        final_lin = model.belief_actor_proj[-1]
        assert isinstance(final_lin, torch.nn.Linear)
        final_lin.weight.fill_(0.05)

        out_b1 = model.forward_public(
            batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=False
        )
        model.belief_head.dist_out.bias.mul_(-1.0)
        model.belief_head.bomb_out.bias.mul_(-1.0)
        out_b2 = model.forward_public(
            batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=False
        )
        assert float((out_b1.flat_logits - out_b2.flat_logits).abs().max().item()) > 1e-4

    # Policy-only backward: belief_head MUST receive grad is None, while belief_actor_proj gets non-zero grad!
    model.zero_grad(set_to_none=True)
    out_pol = model.forward_public(
        batch["state_vec"], batch["history_seq"], batch["flat_actions"], batch["offsets"], return_belief=False
    )
    out_pol.flat_logits.pow(2).mean().backward()

    for p in model.belief_parameters():
        assert p.grad is None, "Policy-only loss leaked gradient into BeliefHead (missing .detach())!"
    bap_grad = sum(float(p.grad.abs().sum().item()) for p in model.belief_actor_proj.parameters() if p.grad is not None)
    assert bap_grad > 0.0
