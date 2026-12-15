"""Comprehensive unit & integration tests for 3.9M Compact Native-4P Twin verification.

Covers:
  1. Matched deployable parameter budget (~3.9M) & strict OracleCritic disjointness
  2. Exact bit-zero `enemy_unseen` derivation & hard 0/1 3-player endgame belief clamping
  3. Strict information isolation (Blind invariant to partner swap) & zero opponent peeking
     (BOTH models bit-exact invariant to 2-enemy hidden card swaps)
  4. Single-step (B=1) == batched (B=4) parity & deploy checkpoint roundtrip
  5. Single-graph opset-18 ONNX export & real-game ORT parity for BOTH twins
  6. Exact 50/50 first-player balance & split-RNG identical deal/opponent pairing
  7. End-to-end streaming KL distillation + PPO with sliding EMA ref-KL + mixed-config GPUBatchRunnerV5
  8. Fail-closed twin verdict logic
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[1]
_REPO_ROOT = _V5_ROOT.parents[1]
for _p in (str(_V5_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge
from DanKS_v5.core.schema import (
    ACTION_DIM,
    CARD_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    OPP_BUCKET_PFSP_ANCHOR,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_STATE_OFFSET_HAND_NAT,
    PARTNER_SYNERGY_DIM,
    STATE_DIM,
    STATE_OFFSET_PUBLIC_COUNTS,
    STATE_OFFSET_UNSEEN_NAT,
)
from DanKS_v5.model.amp_utils import resolve_amp_config
from DanKS_v5.model.network import (
    DanKSv5Net,
    ModelConfig,
    apply_native_2enemy_belief,
    load_deploy_checkpoint,
)
from DanKS_v5.rl.gpu_batch_runner import (
    GPUBatchRunnerV5,
    SLOT_PFSP_0,
    SLOT_PFSP_1,
    SLOT_V5_CURRENT,
)
from DanKS_v5.rl.ppo_trainer import PPOConfigV5, PPOTrainerV5
from DanKS_v5.rl.train_compact_native_twin import (
    _precompute_teacher_targets,
    build_distill_specs,
    build_twin_rl_specs,
    compute_distill_kl_step,
    evaluate_twin_verdict,
    run_counterfactual_partner_audit,
)

HAS_ONNX = (
    importlib.util.find_spec("onnx") is not None
    and importlib.util.find_spec("onnxruntime") is not None
)


def _encode_single(tbl, seat: int):
    n_act = int(tbl.num_legal_actions)
    s = np.empty((STATE_DIM,), dtype=np.float32)
    h = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    a = np.empty((n_act, ACTION_DIM), dtype=np.float32)
    ps = np.empty((PARTNER_STATE_DIM,), dtype=np.float32)
    pb = np.empty((PARTNER_BELIEF_GT_DIM,), dtype=np.float32)
    syn = np.empty((n_act, PARTNER_SYNERGY_DIM), dtype=np.float32)
    tbl.encode_public_state_into(seat, s, h)
    tbl.encode_actions_into(seat, a)
    tbl.encode_shared_partner_into(seat, ps, pb, syn)
    return s, h, a, ps, pb, syn


def test_twin_compact_param_parity_and_disjoint_oracle() -> None:
    cfg_sh = ModelConfig.twin_compact(native_shared_4p=True)
    cfg_bl = ModelConfig.twin_compact(native_shared_4p=False)

    m_sh = DanKSv5Net(cfg_sh, deploy_only=False)
    m_bl = DanKSv5Net(cfg_bl, deploy_only=False)
    m_sh.assert_oracle_disjoint()
    m_bl.assert_oracle_disjoint()

    c_sh = m_sh.parameter_counts()
    c_bl = m_bl.parameter_counts()
    assert 3_000_000 <= c_bl["deploy_total"] <= 4_500_000
    assert 3_000_000 <= c_sh["deploy_total"] <= 4_500_000
    rel_diff = abs(c_sh["deploy_total"] - c_bl["deploy_total"]) / float(c_bl["deploy_total"])
    assert rel_diff < 0.025, f"Twin deploy param mismatch too large: sh={c_sh['deploy_total']} bl={c_bl['deploy_total']}"

    # Native 4P skips legacy side residual encoders and uses native Layer-1 channels
    assert m_sh.partner_state_encoder is None
    assert m_sh.partner_synergy_encoder is None
    assert m_sh.state_encoder.state_in.in_features == STATE_DIM + PARTNER_STATE_DIM
    assert m_bl.state_encoder.state_in.in_features == STATE_DIM
    assert m_sh.state_encoder.card_conv1.in_channels == 36
    assert m_bl.state_encoder.card_conv1.in_channels == 28
    assert m_sh.action_expander.expanded_dim == m_bl.action_expander.expanded_dim + PARTNER_SYNERGY_DIM


def test_native_4p_exact_enemy_unseen_and_3p_endgame_belief_clamping() -> None:
    cpp = native_bridge.require_native_module()
    t = cpp.FastTable()
    saw_4p = False
    saw_3p_next_only = False
    saw_3p_prev_only = False
    max_enemy_err = 0.0

    for seed in range(810_000_001, 810_000_040):
        t.reset_seeded(seed)
        while not t.done:
            seat = int(t.current_seat)
            s, h, a, ps, pb, syn = _encode_single(t, seat)
            hands54 = t.hands_54()
            e1 = (seat + 1) & 3
            e2 = (seat + 3) & 3

            # Verify bit-exact enemy_unseen derivation
            unseen_nat = s[STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + CARD_DIM]
            partner_nat = ps[PARTNER_STATE_OFFSET_HAND_NAT : PARTNER_STATE_OFFSET_HAND_NAT + CARD_DIM]
            derived_enemy = np.clip(unseen_nat - partner_nat, 0.0, 1.0)
            true_enemy = (hands54[e1].astype(np.float32) + hands54[e2].astype(np.float32)) * 0.5
            max_enemy_err = max(max_enemy_err, float(np.max(np.abs(derived_enemy - true_enemy))))

            next_cnt = float(s[STATE_OFFSET_PUBLIC_COUNTS + 1])
            prev_cnt = float(s[STATE_OFFSET_PUBLIC_COUNTS + 3])
            st_t = torch.from_numpy(s[None])
            pb_t = torch.from_numpy(pb[None])
            fake_dist = torch.randn((1, 3, 16), dtype=torch.float32)
            fake_bomb = torch.randn((1, 15), dtype=torch.float32)
            bd, bb = apply_native_2enemy_belief(st_t, fake_dist, fake_bomb, pb_t)

            if next_cnt > 1e-4 and prev_cnt > 1e-4:
                saw_4p = True
                assert torch.allclose(bd[:, 0, :] + bd[:, 2, :], torch.ones((1, 16)), atol=1e-6)
                assert torch.allclose(bd[:, 1, :], pb_t[:, :16], atol=1e-6)
            elif next_cnt > 1e-4 and prev_cnt <= 1e-4:
                saw_3p_next_only = True
                assert torch.allclose(bd[:, 0, :], torch.ones((1, 16)), atol=1e-6)
                assert torch.allclose(bd[:, 2, :], torch.zeros((1, 16)), atol=1e-6)
                # prev enemy threat bits (cols 2, 5, 8, 11, 14) must be strictly zero
                assert float(bb[:, [2, 5, 8, 11, 14]].abs().max().item()) == 0.0
            elif prev_cnt > 1e-4 and next_cnt <= 1e-4:
                saw_3p_prev_only = True
                assert torch.allclose(bd[:, 2, :], torch.ones((1, 16)), atol=1e-6)
                assert torch.allclose(bd[:, 0, :], torch.zeros((1, 16)), atol=1e-6)
                # next enemy threat bits (cols 0, 3, 6, 9, 12) must be strictly zero
                assert float(bb[:, [0, 3, 6, 9, 12]].abs().max().item()) == 0.0

            t.step(0)
        if saw_4p and saw_3p_next_only and saw_3p_prev_only:
            break

    assert max_enemy_err == 0.0, f"enemy_unseen mismatch: {max_enemy_err}"
    assert saw_4p and saw_3p_next_only and saw_3p_prev_only


def test_strict_information_isolation_and_zero_enemy_peeking() -> None:
    torch.manual_seed(42)
    m_sh = DanKSv5Net(ModelConfig.twin_compact(native_shared_4p=True), deploy_only=True).eval()
    m_bl = DanKSv5Net(ModelConfig.twin_compact(native_shared_4p=False), deploy_only=True).eval()

    audit = run_counterfactual_partner_audit(m_sh, m_bl, n_states=20, seed_base=810_010_000, device="cpu")
    assert audit["states_checked"] == 20
    assert audit["state_vec_swap_max_diff"] == 0.0
    assert audit["blind_partner_swap_max_dlogit"] == 0.0
    assert audit["shared_2enemy_swap_max_dlogit"] == 0.0
    assert audit["blind_2enemy_swap_max_dlogit"] == 0.0
    assert audit["shared_partner_swap_max_dlogit"] > 1e-5
    assert audit["strict_isolation_passed"] is True


def test_single_step_batched_parity_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    cpp = native_bridge.require_native_module()
    t = cpp.FastTable()
    t.reset_seeded(810_020_001)
    states, hists, acts, pss, pbs, syns = [], [], [], [], [], []
    while not t.done and len(states) < 4:
        seat = int(t.current_seat)
        if int(t.num_legal_actions) > 1:
            s, h, a, ps, pb, syn = _encode_single(t, seat)
            states.append(s)
            hists.append(h)
            acts.append(a)
            pss.append(ps)
            pbs.append(pb)
            syns.append(syn)
        t.step(0)
    assert len(states) == 4

    s_b = torch.from_numpy(np.stack(states, axis=0))
    h_b = torch.from_numpy(np.stack(hists, axis=0))
    a_b = torch.from_numpy(np.concatenate(acts, axis=0))
    offs_list = [0]
    for a in acts:
        offs_list.append(offs_list[-1] + a.shape[0])
    off_b = torch.tensor(offs_list, dtype=torch.int64)
    ps_b = torch.from_numpy(np.stack(pss, axis=0))
    pb_b = torch.from_numpy(np.stack(pbs, axis=0))
    syn_b = torch.from_numpy(np.concatenate(syns, axis=0))

    for is_native in (True, False):
        torch.manual_seed(123)
        mdl = DanKSv5Net(ModelConfig.twin_compact(native_shared_4p=is_native), deploy_only=False).eval()
        ckpt = tmp_path / f"deploy_{'sh' if is_native else 'bl'}.pt"
        mdl.export_deploy_checkpoint(ckpt, metadata={"native_shared_4p": is_native})
        loaded, meta = load_deploy_checkpoint(ckpt, map_location="cpu")
        assert loaded.config.native_shared_4p is is_native
        assert meta["native_shared_4p"] is is_native

        with torch.no_grad():
            batched = loaded.forward_public(
                s_b,
                h_b,
                a_b,
                off_b,
                return_belief=False,
                partner_state=(ps_b if is_native else None),
                partner_belief_gt=(pb_b if is_native else None),
                action_synergy=(syn_b if is_native else None),
            )
            for i in range(4):
                s0, e0 = offs_list[i], offs_list[i + 1]
                single = loaded.forward_public(
                    s_b[i : i + 1],
                    h_b[i : i + 1],
                    a_b[s0:e0],
                    torch.tensor([0, e0 - s0], dtype=torch.int64),
                    return_belief=False,
                    partner_state=(ps_b[i : i + 1] if is_native else None),
                    partner_belief_gt=(pb_b[i : i + 1] if is_native else None),
                    action_synergy=(syn_b[s0:e0] if is_native else None),
                )
                d_logit = float((batched.flat_logits[s0:e0] - single.flat_logits).abs().max().item())
                d_vpub = float((batched.v_pub[i] - single.v_pub[0]).abs().item())
                assert d_logit < 1e-4, f"B=1 vs B=4 logit mismatch (native={is_native}): {d_logit}"
                assert d_vpub < 1e-4, f"B=1 vs B=4 v_pub mismatch (native={is_native}): {d_vpub}"


@pytest.mark.skipif(not HAS_ONNX, reason="onnx/onnxruntime not installed in this Python environment")
def test_onnx_opset18_export_and_ort_parity_both_twins(tmp_path: Path) -> None:
    import onnx
    from DanKS_v5.rl.eval_dual_shared_acceptance import _verify_onnx_real_states

    for is_native in (True, False):
        torch.manual_seed(99)
        mdl = DanKSv5Net(ModelConfig.twin_compact(native_shared_4p=is_native), deploy_only=True).eval()
        out_onnx = tmp_path / f"twin_{'native4p' if is_native else 'blind'}.onnx"
        info = _verify_onnx_real_states(mdl, out_onnx, n_states=30)
        assert info["real_game_parity"]["top1_match_rate"] == 1.0
        assert info["real_game_parity"]["max_logit_diff"] < 1e-4
        props = {p.key: p.value for p in onnx.load(str(out_onnx)).metadata_props}
        if is_native:
            assert props["arch_version"] == "v50_native_shared_4p"
            assert props["native_shared_4p"] == "true"
        else:
            assert props["arch_version"] == "v50"


def test_spec_50_50_first_player_balance_and_split_rng_parity() -> None:
    cpp = native_bridge.require_native_module()

    d_specs = build_distill_specs(
        cpp=cpp,
        chunk_idx=0,
        chunk_games=64,
        seed_base=100_000_000,
        deal_rng=np.random.default_rng(11),
        rollout_temp=0.65,
    )
    fps = [int(sp.fp_opt) for sp in d_specs]
    assert [fps.count(s) for s in range(4)] == [16, 16, 16, 16]
    assert all(int(sp.record_seat_mask) == 0b1111 and int(sp.team_shared_mask) == 0b11 for sp in d_specs)

    opps = [("u0080", SLOT_PFSP_0, OPP_BUCKET_PFSP_ANCHOR, 0.6), ("alt", SLOT_PFSP_1, OPP_BUCKET_PFSP_ANCHOR, 0.4)]
    sh_specs, sh_cnt = build_twin_rl_specs(
        cpp=cpp,
        update_idx=1,
        games_per_update=64,
        seed_base=200_000_000,
        deal_rng=np.random.default_rng(101),
        opp_rng=np.random.default_rng(202),
        is_shared=True,
        rollout_temp=0.7,
        opp_temp=0.2,
        available_opps=opps,
    )
    bl_specs, bl_cnt = build_twin_rl_specs(
        cpp=cpp,
        update_idx=1,
        games_per_update=64,
        seed_base=200_000_000,
        deal_rng=np.random.default_rng(101),
        opp_rng=np.random.default_rng(202),
        is_shared=False,
        rollout_temp=0.7,
        opp_temp=0.2,
        available_opps=opps,
    )
    assert sh_cnt == bl_cnt
    rl_fps = [int(sp.fp_opt) for sp in sh_specs]
    assert [rl_fps.count(s) for s in range(4)] == [16, 16, 16, 16]
    for s1, s2 in zip(sh_specs, bl_specs):
        assert s1.seed == s2.seed
        assert s1.level_opt == s2.level_opt
        assert s1.fp_opt == s2.fp_opt
        assert s1.seat_slot_id == s2.seat_slot_id
        assert int(s1.team_shared_mask) == 0b01
        assert int(s2.team_shared_mask) == 0b00


def test_end_to_end_streaming_kl_distill_and_ppo_ema_mixed_runner() -> None:
    cpp = native_bridge.require_native_module()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled, amp_dtype, needs_scaler = resolve_amp_config(device, use_amp=True, requested_dtype="auto")

    torch.manual_seed(7)
    teacher = DanKSv5Net(ModelConfig.compact(), deploy_only=True).to(device).eval()
    m_sh = DanKSv5Net(ModelConfig.twin_compact(native_shared_4p=True), deploy_only=False).to(device)
    m_bl = DanKSv5Net(ModelConfig.twin_compact(native_shared_4p=False), deploy_only=False).to(device)

    pool = cpp.VectorizedEnvPool(num_envs=8, num_threads=2)
    runner = GPUBatchRunnerV5(
        model_config=teacher.config,
        initial_v5_slots={SLOT_V5_CURRENT: teacher, SLOT_PFSP_0: teacher, SLOT_PFSP_1: m_bl},
        device=device,
        max_batch=32,
        max_actions_per_batch=8192,
        enable_shared_hand=True,
        amp_dtype="auto",
        seed=7,
    )
    try:
        # 1. Streaming KL distillation step on identical minibatch for both twins
        specs = build_distill_specs(
            cpp=cpp,
            chunk_idx=0,
            chunk_games=8,
            seed_base=810_030_000,
            deal_rng=np.random.default_rng(7),
            rollout_temp=0.7,
        )
        rollout = runner.collect_rollout_batch(pool, specs, oracle_model=None, compute_gae=False)
        buf = rollout["buffer"]
        assert len(buf) > 0
        assert buf.partner_state is not None and buf.partner_belief_gt is not None and buf.action_synergy is not None

        t_logp, t_vpub, t_ent = _precompute_teacher_targets(
            teacher, buf, device=device, amp_enabled=amp_enabled, amp_dtype=amp_dtype, kd_teacher_temp=1.35
        )
        assert t_ent >= 0.0
        buf.old_value[:] = t_vpub

        opt_sh = torch.optim.AdamW(m_sh.deploy_parameters(), lr=3e-4)
        opt_bl = torch.optim.AdamW(m_bl.deploy_parameters(), lr=3e-4)
        for mb in buf.iter_action_budget_minibatches(max_action_tokens=4096, max_steps=64, shuffle=True, seed=1, device=device, ref_log_probs=t_logp):
            for mdl, opt in ((m_sh, opt_sh), (m_bl, opt_bl)):
                opt.zero_grad(set_to_none=True)
                loss, m = compute_distill_kl_step(mdl, mb, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
                assert torch.isfinite(loss)
                assert m["kl_loss"] >= 0.0
                loss.backward()
                opt.step()
            break

        # 2. Mixed-config slot hot-reload (tiny teacher -> 3.97M NativeShared) + PPO with sliding EMA ref-KL
        ref_sh = DanKSv5Net(m_sh.config, deploy_only=True).to(device).eval()
        ref_sh.load_state_dict(m_sh.deploy_state_dict(), strict=True)
        ref_before = {k: v.detach().cpu().clone() for k, v in ref_sh.state_dict().items()}

        ppo_cfg = PPOConfigV5(
            actor_lr=6e-5,
            actor_lr_min=2e-5,
            actor_lr_decay_updates=4,
            critic_lr=3e-4,
            belief_lr=1e-4,
            ppo_epochs=1,
            critic_warmup_updates=1,
            critic_warmup_min_updates=1,
            critic_warmup_strict=False,
            ref_kl_coef=0.008,
            ref_kl_coef_end=0.004,
            ref_kl_ema_tau=0.05,
            ent_coef=0.001,
            belief_coef=0.25,
            max_action_tokens=4096,
            max_steps_per_batch=64,
            amp_dtype="auto",
        )
        trainer = PPOTrainerV5(m_sh, config=ppo_cfg, ref_model=ref_sh, device=device)

        opps = [("teacher", SLOT_PFSP_0, OPP_BUCKET_PFSP_ANCHOR, 0.5), ("blind", SLOT_PFSP_1, OPP_BUCKET_PFSP_ANCHOR, 0.5)]
        deal_rng = np.random.default_rng(101)
        opp_rng = np.random.default_rng(202)
        for upd in range(1, 3):
            runner.update_slot_weights(SLOT_V5_CURRENT, m_sh)
            rl_specs, _ = build_twin_rl_specs(
                cpp=cpp,
                update_idx=upd,
                games_per_update=8,
                seed_base=810_040_000,
                deal_rng=deal_rng,
                opp_rng=opp_rng,
                is_shared=True,
                rollout_temp=0.7,
                opp_temp=0.2,
                available_opps=opps,
            )
            rl_out = runner.collect_rollout_batch(pool, rl_specs, oracle_model=m_sh, compute_gae=True)
            res = trainer.update(rl_out["buffer"])
            assert res.is_finite is True
            assert np.isfinite(res.belief_loss) and res.belief_loss >= 0.0

        # Confirm sliding EMA updated ref_model after post-warmup actor step
        max_ref_move = max(
            float((ref_sh.state_dict()[k].detach().cpu() - ref_before[k]).abs().max().item())
            for k in ref_before
            if ref_before[k].is_floating_point()
        )
        assert max_ref_move > 0.0, "Sliding EMA ref_model failed to move after post-warmup actor update!"
    finally:
        runner.close()
        pool.close()


def test_twin_verdict_fail_closed_on_missing_guardrails() -> None:
    pos_h2h = {"ev": {"mean": 0.12, "ci95": [0.04, 0.20]}}
    pos_u = {"delta_ev": {"mean": 0.10, "ci95": [0.02, 0.18]}}
    ok_cf = {"strict_isolation_passed": True, "shared_partner_swap_top1_flip_pct": 12.5}

    verdict, checks, missing = evaluate_twin_verdict(
        h2h_shared_vs_blind=pos_h2h,
        paired_vs_u0080=pos_u,
        guardrails={},
        counterfactual=ok_cf,
    )
    assert verdict == "INCOMPLETE_GUARDRAILS"
    assert set(missing) == {"vs_v46", "vs_hco_avg", "vs_fabledan"}

    full_g = {
        g: {"paired_shared_minus_blind": {"delta_ev": {"mean": 0.08, "ci95": [0.01, 0.15], "n_deals": 1000}}}
        for g in ("vs_v46", "vs_hco_avg", "vs_fabledan")
    }
    v2, _, m2 = evaluate_twin_verdict(
        h2h_shared_vs_blind=pos_h2h,
        paired_vs_u0080=pos_u,
        guardrails=full_g,
        counterfactual=ok_cf,
    )
    assert v2 == "SHARED_WIN_CONFIRMED"
    assert m2 == []

    bad_cf = {"strict_isolation_passed": False, "shared_partner_swap_top1_flip_pct": 0.0}
    v3, _, _ = evaluate_twin_verdict(
        h2h_shared_vs_blind=pos_h2h,
        paired_vs_u0080=pos_u,
        guardrails=full_g,
        counterfactual=bad_cf,
    )
    assert v3 == "SHARED_REGRESSION"
