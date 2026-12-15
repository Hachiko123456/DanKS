"""Comprehensive tests for DanKS v5 Dual Shared-Hand (`danks_v5_dual_shared_v1`).

Verifies:
  1. C++20 `encode_shared_partner_into` exact parity with `encode_belief_targets` and
     deterministic endgame assertions (1-turn finish feed, enemy-only top card, bomb bounds).
  2. Strict Step-0 lossless warmstart equivalence (`max|dlogit| < 1e-5`) from v5 deploy ckpt
     (including real `v51-dual-u0080` when available).
  3. Exact conservation & NaN-freedom of `apply_partner_belief_override` and `enemy_only` belief loss.
  4. End-to-end mixed-slot `BatchedEnvPool` + `GPUBatchRunnerV5` + `CSRRolloutBuffer` +
     `PPOTrainerV5` (Shared-Hand vs Blind opponent AND Shared-Hand vs Shared-Hand PFSP) with
     non-zero gradients into both partner residual branches.
  5. ONNX opset-18 export & PyTorch<->ORT parity for `shared_partner_hand=True` (when `onnx` installed).
"""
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
    KIND_PAIR_IDX,
    KIND_SINGLE_IDX,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_COL_CAN_FINISH_1TURN,
    PARTNER_STATE_COL_PARTNER_ACTIVE,
    PARTNER_STATE_COL_PERFECT_INFO_ENDGAME,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    SHARED_SCHEMA_SHA256,
    SHARED_SCHEMA_VERSION,
    STATE_DIM,
    SYN_COL_HIGHEST_VS_OPPS_ONLY,
    SYN_COL_PARTNER_BEATS_NB,
    SYN_COL_PARTNER_FINISH_1T_NB,
)
from DanKS_v5.model.network import (
    DanKSv5Net,
    ModelConfig,
    apply_partner_belief_override,
    compute_belief_loss,
    load_deploy_checkpoint,
    load_v5_deploy_into_shared,
)
from DanKS_v5.rl.csr_buffer import CSRRolloutBuffer
from DanKS_v5.rl.gpu_batch_runner import GPUBatchRunnerV5, SLOT_PFSP_0, SLOT_V5_CURRENT
from DanKS_v5.rl.ppo_trainer import PPOConfigV5, PPOTrainerV5


def _require_cpp():
    return native_bridge.require_native_module()


def test_cpp_shared_schema_and_belief_gt_parity() -> None:
    cpp = _require_cpp()
    assert cpp.SHARED_SCHEMA_VERSION == SHARED_SCHEMA_VERSION
    assert cpp.SHARED_SCHEMA_SHA256 == SHARED_SCHEMA_SHA256
    assert cpp.PARTNER_STATE_DIM == PARTNER_STATE_DIM
    assert cpp.PARTNER_BELIEF_GT_DIM == PARTNER_BELIEF_GT_DIM
    assert cpp.PARTNER_SYNERGY_DIM == PARTNER_SYNERGY_DIM

    t = cpp.FastTable()
    for seed in (800000001, 800000002, 800000003):
        t.reset_seeded(seed)
        for _ in range(25):
            if t.done:
                break
            seat = int(t.current_seat)
            n_act = len(t.legal_actions_arrays()[0])
            ps = np.empty((PARTNER_STATE_DIM,), dtype=np.float32)
            pb = np.empty((PARTNER_BELIEF_GT_DIM,), dtype=np.float32)
            syn = np.empty((n_act, PARTNER_SYNERGY_DIM), dtype=np.float32)
            t.encode_shared_partner_into(seat, ps, pb, syn)

            b_dist = np.empty((BELIEF_SEATS, BELIEF_CATS), dtype=np.float32)
            b_mask = np.empty((BELIEF_CATS,), dtype=np.float32)
            b_bombs = np.empty((BELIEF_BOMB_DIM,), dtype=np.float32)
            t.encode_belief_into(seat, b_dist, b_mask, b_bombs)

            assert np.isfinite(ps).all()
            assert np.isfinite(pb).all()
            assert np.isfinite(syn).all()
            np.testing.assert_allclose(pb[:16], b_dist[1, :], atol=1e-6)
            np.testing.assert_allclose(pb[16:21], b_bombs[[1, 4, 7, 10, 13]], atol=1e-6)
            assert ps[PARTNER_STATE_COL_PARTNER_ACTIVE] in (0.0, 1.0)
            t.step(0)


def test_cpp_shared_endgame_1turn_finish_and_enemy_top_card() -> None:
    cpp = _require_cpp()
    # Play forward a deterministic game until partner has <= 2 cards or construct directly by stepping
    t = cpp.FastTable()
    found_1t_feed = False
    found_enemy_top_diff = False
    for seed in range(800001000, 800001080):
        t.reset_seeded(seed)
        while not t.done:
            seat = int(t.current_seat)
            meta, _cards, _offs = t.legal_actions_arrays()
            n_act = int(meta.shape[0])
            ps = np.empty((PARTNER_STATE_DIM,), dtype=np.float32)
            pb = np.empty((PARTNER_BELIEF_GT_DIM,), dtype=np.float32)
            syn = np.empty((n_act, PARTNER_SYNERGY_DIM), dtype=np.float32)
            t.encode_shared_partner_into(seat, ps, pb, syn)
            if ps[PARTNER_STATE_COL_CAN_FINISH_1TURN] > 0.5:
                if (syn[:, SYN_COL_PARTNER_FINISH_1T_NB] > 0.5).any():
                    found_1t_feed = True
            # Check case where action is highest vs opps only
            if (syn[:, SYN_COL_HIGHEST_VS_OPPS_ONLY] > 0.5).any():
                found_enemy_top_diff = True
            # Check perfect-info endgame flag matches opponent finishing
            hands = t.hands_54()
            opp1_tot = int(hands[(seat + 1) % 4].sum())
            opp2_tot = int(hands[(seat + 3) % 4].sum())
            exp_pi = 1.0 if (opp1_tot == 0 or opp2_tot == 0) else 0.0
            assert ps[PARTNER_STATE_COL_PERFECT_INFO_ENDGAME] == exp_pi
            # Step with last non-pass action to empty hands quickly
            t.step(n_act - 1)
        if found_1t_feed and found_enemy_top_diff:
            break
    assert found_1t_feed, "Expected at least one 1-turn partner finish feed across 80 games"
    assert found_enemy_top_diff


def test_apply_partner_belief_override_and_enemy_only_loss() -> None:
    torch.manual_seed(7)
    B = 8
    dist_logits = torch.randn(B, 3, 16, requires_grad=True)
    bomb_logits = torch.randn(B, 15, requires_grad=True)
    # Include extreme edge cases: partner owns 100% of a category (1.0) and 0% (0.0)
    pb_gt = torch.rand(B, 21)
    pb_gt[0, :16] = 1.0
    pb_gt[1, :16] = 0.0
    pb_gt[:, 16:21] = (pb_gt[:, 16:21] > 0.5).float()

    b_dist, b_bomb = apply_partner_belief_override(dist_logits, bomb_logits, pb_gt)
    assert torch.isfinite(b_dist).all()
    assert torch.isfinite(b_bomb).all()
    assert torch.allclose(b_dist.sum(dim=1), torch.ones(B, 16), atol=1e-5)
    assert torch.allclose(b_dist[:, 1, :], pb_gt[:, :16], atol=1e-6)
    assert torch.allclose(b_bomb[:, [1, 4, 7, 10, 13]], pb_gt[:, 16:21], atol=1e-6)
    assert not b_dist.requires_grad and not b_bomb.requires_grad

    # Enemy-only belief loss must remain finite even when partner owns 100% of some categories
    target_dist = torch.zeros(B, 3, 16)
    target_dist[:, 1, :] = pb_gt[:, :16]
    target_dist[:, 0, :] = (1.0 - pb_gt[:, :16]) * 0.4
    target_dist[:, 2, :] = (1.0 - pb_gt[:, :16]) * 0.6
    target_mask = torch.ones(B, 16)
    target_bombs = (torch.rand(B, 15) > 0.5).float()
    loss, m = compute_belief_loss(
        dist_logits, bomb_logits, target_dist, target_mask, target_bombs, enemy_only=True
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert dist_logits.grad is not None and torch.isfinite(dist_logits.grad).all()
    # Partner seat (seat 1) logits must receive exact zero gradient in enemy_only mode!
    assert float(dist_logits.grad[:, 1, :].abs().max().item()) == 0.0
    assert bomb_logits.grad is not None
    assert float(bomb_logits.grad[:, [1, 4, 7, 10, 13]].abs().max().item()) == 0.0


def test_step0_lossless_warmstart_parity() -> None:
    cpp = _require_cpp()
    u0080_path = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
    with tempfile.TemporaryDirectory() as td:
        if u0080_path.is_file():
            ckpt_path = u0080_path
        else:
            base = DanKSv5Net(ModelConfig.compact(), deploy_only=True).eval()
            ckpt_path = Path(td) / "base_deploy.pt"
            base.export_deploy_checkpoint(ckpt_path)

        base_net, _ = load_deploy_checkpoint(ckpt_path, map_location="cpu")
        shared_no_ovr, _ = load_v5_deploy_into_shared(
            ckpt_path,
            use_partner_belief_override=False,
            use_partner_action_synergy=True,
            deploy_only=True,
            map_location="cpu",
        )
        shared_no_ovr.eval()

        t = cpp.FastTable()
        t.reset_seeded(800002001)
        for _ in range(10):
            if t.done:
                break
            seat = int(t.current_seat)
            meta, _, _ = t.legal_actions_arrays()
            n_act = int(meta.shape[0])
            s = np.empty((STATE_DIM,), dtype=np.float32)
            h = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
            a = np.empty((n_act, ACTION_DIM), dtype=np.float32)
            ps = np.empty((PARTNER_STATE_DIM,), dtype=np.float32)
            pb = np.empty((PARTNER_BELIEF_GT_DIM,), dtype=np.float32)
            syn = np.empty((n_act, PARTNER_SYNERGY_DIM), dtype=np.float32)
            t.encode_public_state_into(seat, s, h)
            t.encode_actions_into(seat, a)
            t.encode_shared_partner_into(seat, ps, pb, syn)

            off = torch.tensor([0, n_act], dtype=torch.int64)
            with torch.no_grad():
                out_base = base_net.forward_public(
                    torch.from_numpy(s[None]),
                    torch.from_numpy(h[None]),
                    torch.from_numpy(a),
                    off,
                    return_belief=False,
                )
                out_sh = shared_no_ovr.forward_public(
                    torch.from_numpy(s[None]),
                    torch.from_numpy(h[None]),
                    torch.from_numpy(a),
                    off,
                    return_belief=False,
                    partner_state=torch.from_numpy(ps[None]),
                    partner_belief_gt=torch.from_numpy(pb[None]),
                    action_synergy=torch.from_numpy(syn),
                )
            max_l = float((out_base.flat_logits - out_sh.flat_logits).abs().max().item())
            max_v = float((out_base.v_pub - out_sh.v_pub).abs().max().item())
            assert max_l < 1e-6, f"Step-0 logit drift {max_l}"
            assert max_v < 1e-6, f"Step-0 v_pub drift {max_v}"
            t.step(0)


def test_end_to_end_mixed_pool_runner_buffer_and_ppo_update() -> None:
    cpp = _require_cpp()
    torch.manual_seed(42)
    base_cfg = ModelConfig.compact()
    sh_cfg_d = base_cfg.to_dict()
    sh_cfg_d["shared_partner_hand"] = True
    sh_cfg_d["use_partner_belief_override"] = True
    sh_cfg_d["use_partner_action_synergy"] = True
    sh_cfg = ModelConfig.from_dict(sh_cfg_d)

    shared_model = DanKSv5Net(sh_cfg, deploy_only=False)
    blind_opp = DanKSv5Net(base_cfg, deploy_only=True).eval()

    pool = cpp.VectorizedEnvPool(num_envs=4, num_threads=2)
    runner = GPUBatchRunnerV5(
        model_config=sh_cfg,
        initial_v5_slots={
            SLOT_V5_CURRENT: shared_model,
            SLOT_PFSP_0: blind_opp,
        },
        device="cpu",
        max_batch=16,
        max_actions_per_batch=8192,
        amp_dtype="float32",
    )
    try:
        # 2 games Shared vs Blind (team_shared_mask=1), 2 games Shared vs Shared (team_shared_mask=3)
        specs = []
        for i in range(4):
            is_mirror = i >= 2
            specs.append(
                cpp.EpisodeSpec(
                    episode_id=i,
                    seed=800003000 + i,
                    partner_mode=1,
                    opponent_bucket=0,
                    record_seat_mask=0b0101,
                    team_shared_mask=0b11 if is_mirror else 0b01,
                    seat_slot_id=(
                        (SLOT_V5_CURRENT, SLOT_V5_CURRENT, SLOT_V5_CURRENT, SLOT_V5_CURRENT)
                        if is_mirror
                        else (SLOT_V5_CURRENT, SLOT_PFSP_0, SLOT_V5_CURRENT, SLOT_PFSP_0)
                    ),
                    seat_temp=(0.7, 0.0, 0.7, 0.0),
                )
            )

        res = runner.collect_rollout_batch(
            pool,
            specs,
            oracle_model=shared_model,
            compute_gae=True,
        )
        buf: CSRRolloutBuffer = res["buffer"]
        assert len(buf) > 20
        assert buf.partner_state is not None
        assert buf.partner_belief_gt is not None
        assert buf.action_synergy is not None
        assert buf.partner_state.shape == (len(buf), PARTNER_STATE_DIM)
        assert buf.partner_belief_gt.shape == (len(buf), PARTNER_BELIEF_GT_DIM)
        assert buf.action_synergy.shape == (buf.total_action_tokens, PARTNER_SYNERGY_DIM)
        assert np.isfinite(buf.partner_state).all()
        assert np.isfinite(buf.partner_belief_gt).all()
        assert np.isfinite(buf.action_synergy).all()

        # Run 2 PPO updates: 1 warmup + 1 actor+belief+critic update with BLIND ref_model
        ppo_cfg = PPOConfigV5(
            actor_lr=1e-4,
            critic_lr=3e-4,
            belief_lr=3e-4,
            v_pub_lr=3e-4,
            ppo_epochs=1,
            critic_warmup_updates=1,
            critic_warmup_min_updates=1,
            critic_warmup_strict=False,
            ref_kl_coef=0.01,
            belief_coef=0.25,
            max_action_tokens=4096,
            max_steps_per_batch=64,
            amp_dtype="float32",
            rollout_temperature=0.7,
        )
        trainer = PPOTrainerV5(
            shared_model,
            config=ppo_cfg,
            ref_model=blind_opp,
            device="cpu",
        )
        w_ps_before = shared_model.partner_state_encoder.out_proj.weight.detach().clone()  # type: ignore[union-attr]
        w_syn_before = shared_model.partner_synergy_encoder.out_proj.weight.detach().clone()  # type: ignore[union-attr]

        m1 = trainer.update(buf)
        assert m1.is_finite is True
        assert m1.in_critic_warmup is True
        # Warmup must NOT touch partner residual weights
        assert torch.equal(
            shared_model.partner_state_encoder.out_proj.weight.detach(), w_ps_before  # type: ignore[union-attr]
        )

        m2 = trainer.update(buf)
        assert m2.is_finite is True
        assert m2.in_critic_warmup is False
        # Actor update MUST move both zero-init partner residual branches!
        ps_delta = float(
            (shared_model.partner_state_encoder.out_proj.weight.detach() - w_ps_before).abs().max().item()  # type: ignore[union-attr]
        )
        syn_delta = float(
            (shared_model.partner_synergy_encoder.out_proj.weight.detach() - w_syn_before).abs().max().item()  # type: ignore[union-attr]
        )
        assert ps_delta > 0.0, "partner_state_encoder did not receive actor gradient!"
        assert syn_delta > 0.0, "partner_synergy_encoder did not receive actor gradient!"
    finally:
        runner.close()
        pool.close()


def test_split_rng_identical_deals_between_shared_and_control() -> None:
    """Verify Step 5 E02 invariant: shared_full and blind_control receive bit-exact deals."""
    cpp = _require_cpp()
    from DanKS_v5.rl.train_dual_shared_v5 import _build_update_specs

    opps = [("anchor", SLOT_PFSP_0, 2, 1.0)]
    specs_sh, _ = _build_update_specs(
        cpp=cpp,
        update_idx=1,
        games_per_update=32,
        seed_base=200_000_000,
        deal_rng=np.random.default_rng(12345),
        opp_rng=np.random.default_rng(67890),
        arm="shared_full",
        rollout_temp=0.7,
        opp_temp=0.2,
        available_opps=opps,
        shared_pfsp_slots=[3],
        shared_pfsp_prob=0.5,  # even with PFSP consuming opp_rng differently!
    )
    specs_ctrl, _ = _build_update_specs(
        cpp=cpp,
        update_idx=1,
        games_per_update=32,
        seed_base=200_000_000,
        deal_rng=np.random.default_rng(12345),
        opp_rng=np.random.default_rng(99999),  # completely different opp_rng!
        arm="blind_control",
        rollout_temp=0.7,
        opp_temp=0.2,
        available_opps=opps,
        shared_pfsp_slots=[],
        shared_pfsp_prob=0.0,
    )
    for s_sh, s_ct in zip(specs_sh, specs_ctrl):
        assert s_sh.seed == s_ct.seed
        assert s_sh.level_opt == s_ct.level_opt
        assert s_sh.fp_opt == s_ct.fp_opt
        assert s_sh.team_shared_mask in (1, 3)
        assert s_ct.team_shared_mask == 0


def test_shared_onnx_export_if_available() -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    _ = onnx
    from DanKS_v5.model.onnx_export import export_danks_v5_onnx

    for belief_override in (False, True):
        cfg_d = ModelConfig.compact().to_dict()
        cfg_d["shared_partner_hand"] = True
        cfg_d["use_partner_belief_override"] = belief_override
        cfg_d["use_partner_action_synergy"] = True
        model = DanKSv5Net(ModelConfig.from_dict(cfg_d), deploy_only=True).eval()
        with tempfile.TemporaryDirectory() as td:
            info = export_danks_v5_onnx(
                model,
                Path(td) / f"shared_compact_ov{int(belief_override)}.onnx",
                verify_parity=True,
                bench_latency=False,
            )
            assert info["semantic_metadata"]["shared_schema_sha256"] == SHARED_SCHEMA_SHA256
            assert info["parity"]["top1_match_rate"] == 1.0
            assert info["parity"]["max_logit_diff"] < 1e-4
