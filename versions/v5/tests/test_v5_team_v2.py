"""Unit tests for DanKS-TeamV2 (4-partition side tower + 2-enemy belief + downstream logit-advantage head)."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
import torch

_V5_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _V5_ROOT.parents[1]
for _p in (str(_V5_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge
from DanKS_v5.core.schema import (
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    HISTORY_DIM,
    HISTORY_LEN,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    STATE_DIM,
    STATE_OFFSET_PUBLIC_COUNTS,
)
from DanKS_v5.model.network import DanKSv5Net, ModelConfig, load_deploy_checkpoint
from DanKS_v5.model.team_v2 import (
    DanKSTeamV2Net,
    TEAM_V2_ARCH_VERSION,
    TeamV2Config,
    build_team_v2_from_base_deploy,
    compute_2enemy_belief_loss,
)
from DanKS_v5.rl.diag_dual_shared_step1_3 import DEFAULT_U0080_CKPT, make_deals_v5
from DanKS_v5.rl.train_team_v2_distill import (
    _train_distill_epochs,
    collect_counterfactual_dataset,
    eval_paired_fp32_vs_u0080,
)


def _make_base_net() -> DanKSv5Net:
    if DEFAULT_U0080_CKPT.is_file():
        m, _ = load_deploy_checkpoint(DEFAULT_U0080_CKPT, map_location="cpu")
        return m
    return DanKSv5Net(ModelConfig.compact(), deploy_only=True).eval()


def test_team_v2_step0_lossless_parity_and_single_vs_batched() -> None:
    cpp = native_bridge.require_native_module()
    base = _make_base_net().eval()
    v2 = DanKSTeamV2Net(base, TeamV2Config()).eval()

    t = cpp.FastTable()
    t.reset_seeded(810_000_001)
    st_list, hi_list, ac_list, ps_list, pb_list, syn_list = [], [], [], [], [], []
    for _ in range(15):
        if t.done:
            break
        s = int(t.current_seat)
        na = int(t.num_legal_actions)
        if na > 1:
            st = np.empty((STATE_DIM,), np.float32)
            hi = np.empty((HISTORY_LEN, HISTORY_DIM), np.float32)
            ac = np.empty((na, ACTION_DIM), np.float32)
            ps = np.empty((PARTNER_STATE_DIM,), np.float32)
            pb = np.empty((PARTNER_BELIEF_GT_DIM,), np.float32)
            sy = np.empty((na, PARTNER_SYNERGY_DIM), np.float32)
            t.encode_public_state_into(s, st, hi)
            t.encode_actions_into(s, ac)
            t.encode_shared_partner_into(s, ps, pb, sy)
            st_list.append(st); hi_list.append(hi); ac_list.append(ac)
            ps_list.append(ps); pb_list.append(pb); syn_list.append(sy)
        t.step(0)

    assert len(st_list) >= 4
    # 1) Step-0 lossless parity (B=1 single-step)
    with torch.no_grad():
        for i in range(4):
            na = ac_list[i].shape[0]
            off = torch.tensor([0, na], dtype=torch.int64)
            st_t = torch.from_numpy(st_list[i][None])
            hi_t = torch.from_numpy(hi_list[i][None])
            ac_t = torch.from_numpy(ac_list[i])
            ps_t = torch.from_numpy(ps_list[i][None])
            pb_t = torch.from_numpy(pb_list[i][None])
            sy_t = torch.from_numpy(syn_list[i])
            l_base = base.forward_public(st_t, hi_t, ac_t, off, return_belief=False).flat_logits
            o_v2 = v2.forward_team_v2(
                st_t, hi_t, ac_t, off, partner_state=ps_t, partner_belief_gt=pb_t, action_synergy=sy_t
            )
            assert float((o_v2.flat_logits - l_base).abs().max().item()) == 0.0
            assert float(o_v2.raw_adv.abs().max().item()) == 0.0

    # 2) Perturb adv_out deterministically and verify single-step == batched parity!
    with torch.no_grad():
        g = torch.Generator().manual_seed(1234)
        v2.side_tower.adv_out.weight.copy_(torch.randn(v2.side_tower.adv_out.weight.shape, generator=g) * 0.25)
        v2.set_logit_scale(2.0)

        offs = [0]
        for ac in ac_list[:4]:
            offs.append(offs[-1] + ac.shape[0])
        b_out = v2.forward_public(
            torch.from_numpy(np.stack(st_list[:4])),
            torch.from_numpy(np.stack(hi_list[:4])),
            torch.from_numpy(np.concatenate(ac_list[:4], axis=0)),
            torch.tensor(offs, dtype=torch.int64),
            partner_state=torch.from_numpy(np.stack(ps_list[:4])),
            partner_belief_gt=torch.from_numpy(np.stack(pb_list[:4])),
            action_synergy=torch.from_numpy(np.concatenate(syn_list[:4], axis=0)),
        ).flat_logits
        for i in range(4):
            na = ac_list[i].shape[0]
            s_out = v2.forward_public(
                torch.from_numpy(st_list[i][None]),
                torch.from_numpy(hi_list[i][None]),
                torch.from_numpy(ac_list[i]),
                torch.tensor([0, na], dtype=torch.int64),
                partner_state=torch.from_numpy(ps_list[i][None]),
                partner_belief_gt=torch.from_numpy(pb_list[i][None]),
                action_synergy=torch.from_numpy(syn_list[i]),
            ).flat_logits
            seg = b_out[offs[i] : offs[i + 1]]
            assert float((s_out - seg).abs().max().item()) < 2e-4


def test_team_v2_2enemy_belief_exact_3p_endgame_boundary() -> None:
    base = DanKSv5Net(ModelConfig.compact(), deploy_only=True).eval()
    v2 = DanKSTeamV2Net(base, TeamV2Config()).eval()

    st = torch.zeros((3, STATE_DIM), dtype=torch.float32)
    # Case 0: both enemies alive; Case 1: next dead (prev only); Case 2: prev dead (next only)
    st[0, STATE_OFFSET_PUBLIC_COUNTS : STATE_OFFSET_PUBLIC_COUNTS + 4] = torch.tensor([0.5, 0.4, 0.5, 0.3])
    st[1, STATE_OFFSET_PUBLIC_COUNTS : STATE_OFFSET_PUBLIC_COUNTS + 4] = torch.tensor([0.5, 0.0, 0.5, 0.3])
    st[2, STATE_OFFSET_PUBLIC_COUNTS : STATE_OFFSET_PUBLIC_COUNTS + 4] = torch.tensor([0.5, 0.4, 0.5, 0.0])
    hi = torch.zeros((3, HISTORY_LEN, HISTORY_DIM), dtype=torch.float32)
    ac = torch.zeros((6, ACTION_DIM), dtype=torch.float32)
    off = torch.tensor([0, 2, 4, 6], dtype=torch.int64)
    ps = torch.zeros((3, PARTNER_STATE_DIM), dtype=torch.float32)
    sy = torch.zeros((6, PARTNER_SYNERGY_DIM), dtype=torch.float32)

    with torch.no_grad():
        out = v2.forward_team_v2(st, hi, ac, off, partner_state=ps, action_synergy=sy)
        # Case 0: conserved sum == 1.0
        assert torch.allclose(out.p_next_cards[0] + out.p_prev_cards[0], torch.ones(16), atol=1e-6)
        # Case 1 (next finished -> 3p exact): p_next == 0, p_prev == 1!
        assert torch.equal(out.p_next_cards[1], torch.zeros(16))
        assert torch.equal(out.p_prev_cards[1], torch.ones(16))
        # Case 2 (prev finished -> 3p exact): p_next == 1, p_prev == 0!
        assert torch.equal(out.p_next_cards[2], torch.ones(16))
        assert torch.equal(out.p_prev_cards[2], torch.zeros(16))


def test_team_v2_frozen_base_zero_drift_and_distill_smoke() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = DanKSv5Net(ModelConfig.compact(), deploy_only=True).to(dev).eval()
    v2 = DanKSTeamV2Net(base, TeamV2Config()).to(dev)

    deals = make_deals_v5(810_000_000, 8)
    samples = collect_counterfactual_dataset(
        deals=deals,
        team_model=base,
        base_u0080=base,
        opp_models=[base],
        opp_probs=[1.0],
        device=dev,
        team_uses_shared=False,
        seed=2026,
        max_batch=16,
        top_k=4,
        max_k=6,
        p_late=1.0,
        p_midgame=0.5,
        max_3p_per_deal=4,
        max_late_per_deal=2,
        max_mid_per_deal=1,
        amp_enabled=False,
    )
    assert len(samples) >= 4
    n_tr = max(2, len(samples) - 2)
    tr_s = samples[:n_tr]
    va_s = samples[n_tr:]

    base_before = {k: v.detach().cpu().clone() for k, v in v2.base_net.state_dict().items()}
    adv_before = v2.side_tower.adv_out.weight.detach().cpu().clone()

    _, hist = _train_distill_epochs(
        v2, tr_s, va_s, dev, epochs=2, batch_size=4, lr=1e-3, seed=2026
    )
    assert len(hist) == 2

    # Frozen base tower MUST have strictly 0.000000 drift!
    for k, v0 in base_before.items():
        assert float((v2.base_net.state_dict()[k].detach().cpu() - v0).abs().max().item()) == 0.0
    # Downstream advantage head MUST update!
    assert float((v2.side_tower.adv_out.weight.detach().cpu() - adv_before).abs().max().item()) > 1e-5

    # Save & reload via unified load_deploy_checkpoint
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "team_v2_smoke.pt"
        v2.set_logit_scale(1.5)
        v2.save_deploy_checkpoint(p, metadata={"test": True})
        loaded, meta = load_deploy_checkpoint(p, map_location="cpu")
        assert isinstance(loaded, DanKSTeamV2Net)
        assert meta.get("test") is True
        assert abs(loaded.get_logit_scale() - 1.5) < 1e-6

    # FP32 paired eval smoke
    ev = eval_paired_fp32_vs_u0080(v2, base, deals[:2], dev, max_batch=8)
    assert ev["n_deals"] == 2 and np.isfinite(ev["ev_mean"])


def test_team_v2_onnx_export_if_available() -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from DanKS_v5.model.onnx_export import export_danks_v5_onnx

    base = DanKSv5Net(ModelConfig.compact(), deploy_only=True).eval()
    v2 = DanKSTeamV2Net(base, TeamV2Config()).eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(77)
        v2.side_tower.adv_out.weight.copy_(torch.randn(v2.side_tower.adv_out.weight.shape, generator=g) * 0.2)
        v2.set_logit_scale(1.75)

    with tempfile.TemporaryDirectory() as td:
        out_onnx = Path(td) / "team_v2.onnx"
        info = export_danks_v5_onnx(v2, out_onnx, opset_version=18, verify_parity=True, bench_latency=False)
        assert info["semantic_metadata"]["arch_version"] == TEAM_V2_ARCH_VERSION
        assert info["parity"]["top1_match_rate"] == 1.0
        assert info["parity"]["max_logit_diff"] < 1e-4
