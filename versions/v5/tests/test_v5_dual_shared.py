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


def _make_paired_isolation_deals(fixed_seat: int) -> tuple[np.ndarray, np.ndarray]:
    """Build two valid 108-card deals where `fixed_seat` has the exact same 27 cards while the other 3 seats swap cards."""
    deck = np.repeat(np.arange(54, dtype=np.uint8), 2)
    rng = np.random.default_rng(20261215 + fixed_seat)
    perm = rng.permutation(108)
    dealt_a = deck[perm].reshape(4, 27).copy()
    dealt_b = dealt_a.copy()
    other_seats = [s for s in range(4) if s != fixed_seat]
    # Rotate the other 3 seats' entire hands (guaranteed valid 108-card conservation and different partner hand!)
    dealt_b[other_seats[0]] = dealt_a[other_seats[1]]
    dealt_b[other_seats[1]] = dealt_a[other_seats[2]]
    dealt_b[other_seats[2]] = dealt_a[other_seats[0]]
    assert np.array_equal(dealt_a[fixed_seat], dealt_b[fixed_seat])
    assert not np.array_equal(dealt_a[(fixed_seat + 2) % 4], dealt_b[(fixed_seat + 2) % 4])
    return dealt_a, dealt_b


def test_shared_and_blind_information_isolation() -> None:
    """Verify strict 3-layer information isolation between Shared-Hand Team 0 and Blind Team 1."""
    cpp = _require_cpp()

    # 1) PyTorch model layer: adversarial non-zero partner tensors must have ZERO effect on a blind model
    blind_cfg = ModelConfig.compact()
    blind_net = DanKSv5Net(blind_cfg, deploy_only=True).eval()
    t_tmp = cpp.FastTable()
    t_tmp.reset_seeded(812_000_001)
    n_act = int(t_tmp.legal_actions_arrays()[0].shape[0])
    s = np.empty((STATE_DIM,), dtype=np.float32)
    h = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    a = np.empty((n_act, ACTION_DIM), dtype=np.float32)
    t_tmp.encode_public_state_into(int(t_tmp.current_seat), s, h)
    t_tmp.encode_actions_into(int(t_tmp.current_seat), a)
    off = torch.tensor([0, n_act], dtype=torch.int64)
    rng_t = torch.Generator().manual_seed(77)
    adv_ps = torch.randn((1, PARTNER_STATE_DIM), generator=rng_t)
    adv_pb = torch.rand((1, PARTNER_BELIEF_GT_DIM), generator=rng_t)
    adv_syn = torch.randn((n_act, PARTNER_SYNERGY_DIM), generator=rng_t)
    with torch.no_grad():
        out_none = blind_net.forward_public(
            torch.from_numpy(s[None]), torch.from_numpy(h[None]), torch.from_numpy(a), off, return_belief=False
        )
        out_adv = blind_net.forward_public(
            torch.from_numpy(s[None]),
            torch.from_numpy(h[None]),
            torch.from_numpy(a),
            off,
            return_belief=False,
            partner_state=adv_ps,
            partner_belief_gt=adv_pb,
            action_synergy=adv_syn,
        )
    assert torch.equal(out_none.flat_logits, out_adv.flat_logits)
    assert torch.equal(out_none.v_pub, out_adv.v_pub)

    # 2) C++ BatchedEnvPool transport layer: under team_shared_mask=0b01, Team 1 (blind) gets strict zeros
    #    even when caller pre-fills staging buffers with non-zero canary floats!
    dealt_b1_a, dealt_b1_b = _make_paired_isolation_deals(fixed_seat=1)
    dealt_s0_a, dealt_s0_b = _make_paired_isolation_deals(fixed_seat=0)

    def _poll_first_step(dealt: np.ndarray, fp: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pool = cpp.VectorizedEnvPool(num_envs=1, num_threads=1)
        try:
            spec = cpp.EpisodeSpec(
                episode_id=0,
                seed=812_000_010,
                level_opt=0,
                fp_opt=fp,
                seat_shift=0,
                partner_mode=1,
                opponent_bucket=0,
                record_seat_mask=0,
                team_shared_mask=0b01,  # ONLY Team 0 (seats 0 & 2) has shared hand!
                seat_slot_id=(SLOT_V5_CURRENT, SLOT_PFSP_0, SLOT_V5_CURRENT, SLOT_PFSP_0),
                seat_temp=(0.0, 0.0, 0.0, 0.0),
                dealt_hands=dealt,
            )
            pool.start_episodes([spec])
            st_buf = np.full((2, STATE_DIM), 7.0, dtype=np.float32)
            hi_buf = np.full((2, HISTORY_LEN, HISTORY_DIM), 7.0, dtype=np.float32)
            ac_buf = np.full((4096, ACTION_DIM), 7.0, dtype=np.float32)
            of_buf = np.zeros((3,), dtype=np.int64)
            ps_buf = np.full((2, PARTNER_STATE_DIM), 99.0, dtype=np.float32)
            pb_buf = np.full((2, PARTNER_BELIEF_GT_DIM), 99.0, dtype=np.float32)
            sy_buf = np.full((4096, PARTNER_SYNERGY_DIM), 99.0, dtype=np.float32)
            fb_tok = np.zeros((2, 512), dtype=np.int32)
            fb_len = np.zeros((2,), dtype=np.int32)
            fb_fea = np.zeros((16, 80), dtype=np.float32)
            fb_off = np.zeros((3,), dtype=np.int64)
            fb_sem = np.zeros((16,), dtype=np.int32)
            req = pool.poll_next_bucket(
                st_buf, hi_buf, ac_buf, of_buf,
                fb_tok, fb_len, fb_fea, fb_off, fb_sem,
                min_batch=1, max_wait_us=0,
                v5_partner_state=ps_buf, v5_partner_belief=pb_buf, v5_action_synergy=sy_buf,
            )
            assert req.batch_size == 1
            na = int(req.total_actions)
            return (
                st_buf[0].copy(),
                ac_buf[:na].copy(),
                ps_buf[0].copy(),
                pb_buf[0].copy(),
                sy_buf[:na].copy(),
            )
        finally:
            pool.close()

    # Blind seat 1 (Team 1): partner buffers MUST be overwritten to all zeros, and public state is identical
    st1_a, ac1_a, ps1_a, pb1_a, sy1_a = _poll_first_step(dealt_b1_a, fp=1)
    st1_b, ac1_b, ps1_b, pb1_b, sy1_b = _poll_first_step(dealt_b1_b, fp=1)
    assert np.all(ps1_a == 0.0) and np.all(pb1_a == 0.0) and np.all(sy1_a == 0.0)
    assert np.all(ps1_b == 0.0) and np.all(pb1_b == 0.0) and np.all(sy1_b == 0.0)
    assert np.array_equal(st1_a, st1_b)
    assert np.array_equal(ac1_a, ac1_b)

    # Shared seat 0 (Team 0): public state is bit-exact identical, while partner_state strictly reflects partner hand change!
    st0_a, ac0_a, ps0_a, pb0_a, sy0_a = _poll_first_step(dealt_s0_a, fp=0)
    st0_b, ac0_b, ps0_b, pb0_b, sy0_b = _poll_first_step(dealt_s0_b, fp=0)
    assert np.array_equal(st0_a, st0_b)
    assert np.array_equal(ac0_a, ac0_b)
    assert np.any(ps0_a != 0.0) and not np.array_equal(ps0_a, ps0_b)
    assert not np.array_equal(pb0_a, pb0_b)

    # 3) Model decision isolation: non-zero shared branch reacts strictly to partner hand; blind model is invariant
    sh_cfg_d = ModelConfig.compact().to_dict()
    sh_cfg_d["shared_partner_hand"] = True
    sh_cfg_d["use_partner_belief_override"] = False
    sh_cfg_d["use_partner_action_synergy"] = True
    sh_net = DanKSv5Net(ModelConfig.from_dict(sh_cfg_d), deploy_only=True).eval()
    with torch.no_grad():
        # Give partner branches deterministic non-degenerate weights (simulating post-training state)
        g_init = torch.Generator().manual_seed(2026)
        assert sh_net.partner_state_encoder is not None
        sh_net.partner_state_encoder.out_proj.weight.copy_(
            torch.randn(sh_net.partner_state_encoder.out_proj.weight.shape, generator=g_init) * 0.2
        )
        assert sh_net.partner_synergy_encoder is not None
        sh_net.partner_synergy_encoder.out_proj.weight.copy_(
            torch.randn(sh_net.partner_synergy_encoder.out_proj.weight.shape, generator=g_init) * 0.2
        )
        h_zero = torch.zeros((1, HISTORY_LEN, HISTORY_DIM), dtype=torch.float32)
        off0 = torch.tensor([0, ac0_a.shape[0]], dtype=torch.int64)
        l_sh_a = sh_net.forward_public(
            torch.from_numpy(st0_a[None]), h_zero, torch.from_numpy(ac0_a), off0, return_belief=False,
            partner_state=torch.from_numpy(ps0_a[None]),
            partner_belief_gt=torch.from_numpy(pb0_a[None]),
            action_synergy=torch.from_numpy(sy0_a),
        ).flat_logits
        l_sh_b = sh_net.forward_public(
            torch.from_numpy(st0_b[None]), h_zero, torch.from_numpy(ac0_b), off0, return_belief=False,
            partner_state=torch.from_numpy(ps0_b[None]),
            partner_belief_gt=torch.from_numpy(pb0_b[None]),
            action_synergy=torch.from_numpy(sy0_b),
        ).flat_logits
        assert float((l_sh_a - l_sh_b).abs().max().item()) > 1e-4

        off1 = torch.tensor([0, ac1_a.shape[0]], dtype=torch.int64)
        l_bl_a = blind_net.forward_public(
            torch.from_numpy(st1_a[None]), h_zero, torch.from_numpy(ac1_a), off1, return_belief=False,
            partner_state=torch.from_numpy(ps1_a[None]),
            partner_belief_gt=torch.from_numpy(pb1_a[None]),
            action_synergy=torch.from_numpy(sy1_a),
        ).flat_logits
        l_bl_b = blind_net.forward_public(
            torch.from_numpy(st1_b[None]), h_zero, torch.from_numpy(ac1_b), off1, return_belief=False,
            partner_state=torch.from_numpy(ps1_b[None]),
            partner_belief_gt=torch.from_numpy(pb1_b[None]),
            action_synergy=torch.from_numpy(sy1_b),
        ).flat_logits
        assert torch.equal(l_bl_a, l_bl_b)


def test_u0080_sha256_lock_and_no_silent_fallback() -> None:
    """Verify P0-1: missing checkpoint or wrong SHA-256 fails closed without falling back to A100."""
    from DanKS_v5.rl.diag_dual_shared_step1_3 import (
        DEFAULT_U0080_CKPT,
        EXPECTED_U0080_SHA256,
        verify_checkpoint_sha256,
    )

    with tempfile.TemporaryDirectory() as td:
        missing = Path(td) / "does_not_exist.pt"
        with pytest.raises(FileNotFoundError):
            verify_checkpoint_sha256(missing, EXPECTED_U0080_SHA256, label="u0080")

        fake = Path(td) / "fake_a100.pt"
        fake.write_bytes(b"not-u0080-weights")
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            verify_checkpoint_sha256(fake, EXPECTED_U0080_SHA256, label="u0080")

    if DEFAULT_U0080_CKPT.is_file():
        actual = verify_checkpoint_sha256(DEFAULT_U0080_CKPT, EXPECTED_U0080_SHA256, label="u0080")
        assert actual == EXPECTED_U0080_SHA256


def test_formal_acceptance_gates_and_seed_isolation() -> None:
    """Verify P0-3 seed isolation (no 630M/700M) and Extra #4 fail-closed PROMOTE blocking."""
    from DanKS_v5.rl.eval_dual_shared_acceptance import (
        SPLIT_SEED_BASE,
        evaluate_acceptance_gates,
    )

    # P0-3: zero overlap between dev_select and dev_val, and 630M / 700M strictly untouched!
    assert SPLIT_SEED_BASE["dev_select"] == 615_000_000
    assert SPLIT_SEED_BASE["dev_val"] == 615_100_000
    assert SPLIT_SEED_BASE["shared_final_locked"] == 640_000_000
    assert 630_000_000 not in SPLIT_SEED_BASE.values()
    assert 700_000_000 not in SPLIT_SEED_BASE.values()

    strong_primary = {"ev": {"ci95": [0.20, 0.40]}}
    strong_pkg = {"delta_ev": {"ci95": [0.15, 0.35]}}
    strong_guards = {
        "vs_v46": {"paired_cand_minus_base": {"delta_ev": {"ci95": [0.05, 0.25]}}},
        "vs_hco_avg": {"paired_cand_minus_base": {"delta_ev": {"ci95": [0.02, 0.22]}}},
        "vs_fabledan": {"cand": {"wr_pct": 82.0}},
    }

    # Complete passing suite -> PROMOTE
    gates, missing, verdict, allowed = evaluate_acceptance_gates(
        primary_h2h=strong_primary,
        paired_shared_pkg=strong_pkg,
        guardrails=strong_guards,
    )
    assert verdict == "PROMOTE" and allowed is True and missing == []

    # Missing control -> NEVER PROMOTE
    gates_nc, missing_nc, verdict_nc, allowed_nc = evaluate_acceptance_gates(
        primary_h2h=strong_primary,
        paired_shared_pkg=None,
        guardrails=strong_guards,
    )
    assert verdict_nc != "PROMOTE" and allowed_nc is False and "control" in missing_nc
    assert gates_nc["gate_shared_pkg_vs_control"] == "MISSING"

    # Missing any single third-party guardrail -> NEVER PROMOTE
    for drop_k in ("vs_v46", "vs_hco_avg", "vs_fabledan"):
        sub_g = {k: v for k, v in strong_guards.items() if k != drop_k}
        _, miss_sub, verd_sub, allow_sub = evaluate_acceptance_gates(
            primary_h2h=strong_primary,
            paired_shared_pkg=strong_pkg,
            guardrails=sub_g,
        )
        assert verd_sub != "PROMOTE" and allow_sub is False and drop_k in miss_sub

    # Failing FableDan floor -> REJECT even if others pass
    bad_fb = dict(strong_guards, vs_fabledan={"cand": {"wr_pct": 68.0}})
    _, _, verd_fb, allow_fb = evaluate_acceptance_gates(
        primary_h2h=strong_primary,
        paired_shared_pkg=strong_pkg,
        guardrails=bad_fb,
    )
    assert verd_fb == "REJECT" and allow_fb is False

    # 0-deal guardrail entry MUST be treated as MISSING (NEVER PROMOTE!)
    zero_v46 = dict(
        strong_guards,
        vs_v46={"paired_cand_minus_base": {"delta_ev": {"n_deals": 0, "ci95": [0.0, 0.0]}}},
    )
    gates_z, miss_z, verd_z, allow_z = evaluate_acceptance_gates(
        primary_h2h=strong_primary,
        paired_shared_pkg=strong_pkg,
        guardrails=zero_v46,
    )
    assert verd_z != "PROMOTE" and allow_z is False and "vs_v46" in miss_z and gates_z["gate2_vs_v46"] == "MISSING"


def test_runner_precision_context_restores_training_config() -> None:
    """Verify Extra #2: eval FP32+TF32-off context restores exact training AMP/TF32 on normal & error exit."""
    cfg = ModelConfig.compact()
    net = DanKSv5Net(cfg, deploy_only=True).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    runner = GPUBatchRunnerV5(
        model_config=cfg,
        initial_v5_slots={SLOT_V5_CURRENT: net},
        device=dev,
        max_batch=8,
        max_actions_per_batch=1024,
        amp_dtype="auto",
        allow_tf32=True,
    )
    prev_global_matmul = bool(torch.backends.cuda.matmul.allow_tf32) if dev == "cuda" else None
    prev_global_cudnn = bool(torch.backends.cudnn.allow_tf32) if dev == "cuda" else None
    try:
        orig_amp_dtype = runner.amp_dtype
        orig_amp_enabled = runner.amp_enabled
        orig_allow_tf32 = runner.allow_tf32
        if dev == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        with runner.precision_context(amp_dtype="float32", allow_tf32=False):
            assert runner.amp_dtype == torch.float32
            assert runner.amp_enabled is False
            assert runner.allow_tf32 is False
            if dev == "cuda":
                assert bool(torch.backends.cuda.matmul.allow_tf32) is False
                assert bool(torch.backends.cudnn.allow_tf32) is False

        assert runner.amp_dtype == orig_amp_dtype
        assert runner.amp_enabled == orig_amp_enabled
        assert runner.allow_tf32 == orig_allow_tf32
        if dev == "cuda":
            assert bool(torch.backends.cuda.matmul.allow_tf32) is True
            assert bool(torch.backends.cudnn.allow_tf32) is True

        # Also verify restoration on exception
        with pytest.raises(ValueError, match="boom"):
            with runner.precision_context(amp_dtype="float32", allow_tf32=False):
                raise ValueError("boom")
        assert runner.amp_dtype == orig_amp_dtype
        assert runner.amp_enabled == orig_amp_enabled
        assert runner.allow_tf32 == orig_allow_tf32
        if dev == "cuda":
            assert bool(torch.backends.cuda.matmul.allow_tf32) is True
            assert bool(torch.backends.cudnn.allow_tf32) is True
    finally:
        if dev == "cuda" and prev_global_matmul is not None and prev_global_cudnn is not None:
            torch.backends.cuda.matmul.allow_tf32 = prev_global_matmul
            torch.backends.cudnn.allow_tf32 = prev_global_cudnn
        runner.close()


def test_fp32_eval_per_game_determinism_across_batch_and_envs() -> None:
    """Verify P0-2 + Extra #1: per-game bit-exact consistency across min_batch, num_envs, num_threads, and repeats."""
    cpp = _require_cpp()
    from DanKS_v5.rl.diag_dual_shared_step1_3 import make_deals_v5
    from DanKS_v5.rl.eval_dual_shared_acceptance import _run_match

    u0080_path = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if u0080_path.is_file():
        base_m, _ = load_deploy_checkpoint(u0080_path, map_location="cpu")
        cand_m, _ = load_v5_deploy_into_shared(
            u0080_path,
            use_partner_belief_override=False,
            use_partner_action_synergy=True,
            deploy_only=True,
            map_location="cpu",
        )
        # Perturb zero-init partner weights slightly so candidate differs from anchor!
        with torch.no_grad():
            assert cand_m.partner_state_encoder is not None
            cand_m.partner_state_encoder.out_proj.weight.fill_(1e-3)
    else:
        base_m = DanKSv5Net(ModelConfig.compact(), deploy_only=True).eval()
        sh_d = ModelConfig.compact().to_dict()
        sh_d["shared_partner_hand"] = True
        sh_d["use_partner_action_synergy"] = True
        cand_m = DanKSv5Net(ModelConfig.from_dict(sh_d), deploy_only=True).eval()

    deals = make_deals_v5(810_000_000, 4)
    for i, d in enumerate(deals):
        d["seed"] = 810_000_000 + i

    configs = [
        (1, 1, 1),   # single env, min_batch=1
        (4, 2, 4),   # 4 envs, 2 threads, min_batch=4
        (8, 2, 32),  # 8 envs, 2 threads, min_batch=32 (run 1)
        (8, 2, 32),  # 8 envs, 2 threads, min_batch=32 (repeat run 2)
    ]
    baseline_records: list[dict[str, object]] | None = None
    baseline_digest: str | None = None
    for ne, nt, mb in configs:
        pool = cpp.VectorizedEnvPool(num_envs=ne, num_threads=nt)
        runner = GPUBatchRunnerV5(
            model_config=cand_m.config,
            initial_v5_slots={SLOT_V5_CURRENT: cand_m, SLOT_PFSP_0: base_m},
            device=dev,
            max_batch=128,
            max_actions_per_batch=32768,
            enable_shared_hand=True,
            amp_dtype="float32",
            allow_tf32=False,
        )
        try:
            res = _run_match(
                deals=deals,
                team0_model=cand_m,
                team1_slot=SLOT_PFSP_0,
                runner=runner,
                pool=pool,
                team_shared_mask=0b01,
                min_batch=mb,
            )
            if baseline_records is None:
                baseline_records = res["per_game_records"]
                baseline_digest = res["per_game_digest_sha256"]
            else:
                assert res["per_game_digest_sha256"] == baseline_digest
                assert res["per_game_records"] == baseline_records
        finally:
            runner.close()
            pool.close()


def test_frozen_backbone_zero_drift_and_partner_differential_lr() -> None:
    """Verify Stage 1B: strict 0.000000 backbone+belief drift when frozen, and 60x differential partner LR."""
    cpp = _require_cpp()
    base_cfg = ModelConfig.compact()
    sh_cfg_d = base_cfg.to_dict()
    sh_cfg_d["shared_partner_hand"] = True
    sh_cfg_d["use_partner_belief_override"] = False
    sh_cfg_d["use_partner_action_synergy"] = True
    sh_cfg = ModelConfig.from_dict(sh_cfg_d)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # Collect a real shared-hand rollout buffer once (reused for both Stage 1B regimes)
    roll_model = DanKSv5Net(sh_cfg, deploy_only=False)
    blind_opp = DanKSv5Net(base_cfg, deploy_only=True).eval()
    pool = cpp.VectorizedEnvPool(num_envs=4, num_threads=2)
    runner = GPUBatchRunnerV5(
        model_config=sh_cfg,
        initial_v5_slots={SLOT_V5_CURRENT: roll_model, SLOT_PFSP_0: blind_opp},
        device="cpu",
        max_batch=16,
        max_actions_per_batch=8192,
        amp_dtype="float32",
    )
    try:
        specs = [
            cpp.EpisodeSpec(
                episode_id=i,
                seed=800009000 + i,
                partner_mode=1,
                opponent_bucket=0,
                record_seat_mask=0b0101,
                team_shared_mask=0b01,
                seat_slot_id=(SLOT_V5_CURRENT, SLOT_PFSP_0, SLOT_V5_CURRENT, SLOT_PFSP_0),
                seat_temp=(0.7, 0.0, 0.7, 0.0),
            )
            for i in range(4)
        ]
        buf: CSRRolloutBuffer = runner.collect_rollout_batch(
            pool, specs, oracle_model=roll_model, compute_gae=True
        )["buffer"]
    finally:
        runner.close()
        pool.close()

    # Regime A: freeze_base_backbone=True + freeze_belief_head=True + partner_lr=3e-4 (test FP16 GradScaler on CUDA!)
    m_frozen = DanKSv5Net(sh_cfg, deploy_only=False)
    m_frozen.load_state_dict(roll_model.state_dict())
    ref_frozen = DanKSv5Net(base_cfg, deploy_only=True).eval()
    ref_frozen.load_state_dict(blind_opp.state_dict())

    base_snap = [p.detach().cpu().clone() for p in m_frozen.base_actor_backbone_parameters()]
    belief_snap = [p.detach().cpu().clone() for p in m_frozen.belief_parameters()]
    ps_w0 = m_frozen.partner_state_encoder.out_proj.weight.detach().cpu().clone()  # type: ignore[union-attr]
    syn_w0 = m_frozen.partner_synergy_encoder.out_proj.weight.detach().cpu().clone()  # type: ignore[union-attr]

    cfg_a = PPOConfigV5(
        actor_lr=0.0,
        actor_lr_min=0.0,
        partner_lr=3e-4,
        partner_lr_min=7.5e-5,
        freeze_base_backbone=True,
        freeze_belief_head=True,
        belief_lr=0.0,
        belief_coef=0.0,
        critic_lr=3e-4,
        v_pub_lr=2e-4,
        ppo_epochs=2,
        clip_eps=0.15,
        ent_coef=0.0005,
        ref_kl_coef=0.005,
        ref_kl_coef_end=0.005,
        critic_warmup_updates=0,
        critic_warmup_min_updates=0,
        actor_lr_warmup_updates=2,
        actor_lr_decay_updates=10,
        max_action_tokens=4096,
        max_steps_per_batch=64,
        amp_dtype="float16" if dev == "cuda" else "float32",
        rollout_temperature=0.7,
    )
    tr_a = PPOTrainerV5(m_frozen, config=cfg_a, ref_model=ref_frozen, device=dev)
    tr_a.assert_optimizer_disjoint()

    r1 = tr_a.update(buf)
    r2 = tr_a.update(buf)
    assert r1.is_finite and r2.is_finite
    assert r1.actor_lr == 0.0 and r2.actor_lr == 0.0
    assert r1.belief_loss == 0.0 and r2.belief_loss == 0.0
    assert abs(r1.partner_lr - 1.5e-4) < 1e-8  # warmup step 1/2
    assert abs(r2.partner_lr - 3.0e-4) < 1e-8  # warmup step 2/2

    # STRICT 0.000000 drift across ALL base backbone and BeliefHead parameters!
    for p0, p1 in zip(base_snap, m_frozen.base_actor_backbone_parameters()):
        assert float((p1.detach().cpu() - p0).abs().max().item()) == 0.0
    for p0, p1 in zip(belief_snap, m_frozen.belief_parameters()):
        assert float((p1.detach().cpu() - p0).abs().max().item()) == 0.0

    # Both partner residual adapters MUST move substantially!
    ps_drift = float((m_frozen.partner_state_encoder.out_proj.weight.detach().cpu() - ps_w0).abs().max().item())  # type: ignore[union-attr]
    syn_drift = float((m_frozen.partner_synergy_encoder.out_proj.weight.detach().cpu() - syn_w0).abs().max().item())  # type: ignore[union-attr]
    assert ps_drift > 1e-5, f"partner_state_encoder did not wake up under frozen backbone: {ps_drift}"
    assert syn_drift > 1e-5, f"partner_synergy_encoder did not wake up under frozen backbone: {syn_drift}"

    # Regime B: freeze_belief_head=True + 60x differential LR (actor_lr=5e-6, partner_lr=3e-4)
    m_diff = DanKSv5Net(sh_cfg, deploy_only=False)
    m_diff.load_state_dict(roll_model.state_dict())
    ref_diff = DanKSv5Net(base_cfg, deploy_only=True).eval()
    ref_diff.load_state_dict(blind_opp.state_dict())

    base_snap_b = [p.detach().cpu().clone() for p in m_diff.base_actor_backbone_parameters()]
    belief_snap_b = [p.detach().cpu().clone() for p in m_diff.belief_parameters()]

    cfg_b = PPOConfigV5(
        actor_lr=5e-6,
        actor_lr_min=2e-6,
        partner_lr=3e-4,
        partner_lr_min=7.5e-5,
        freeze_base_backbone=False,
        freeze_belief_head=True,
        belief_lr=0.0,
        belief_coef=0.0,
        critic_lr=3e-4,
        v_pub_lr=2e-4,
        ppo_epochs=2,
        clip_eps=0.15,
        ent_coef=0.0005,
        ref_kl_coef=0.02,
        ref_kl_coef_end=0.02,
        critic_warmup_updates=0,
        critic_warmup_min_updates=0,
        actor_lr_warmup_updates=2,
        actor_lr_decay_updates=10,
        max_action_tokens=4096,
        max_steps_per_batch=64,
        amp_dtype="float16" if dev == "cuda" else "float32",
        rollout_temperature=0.7,
    )
    tr_b = PPOTrainerV5(m_diff, config=cfg_b, ref_model=ref_diff, device=dev)
    tr_b.assert_optimizer_disjoint()

    rb1 = tr_b.update(buf)
    rb2 = tr_b.update(buf)
    assert rb1.is_finite and rb2.is_finite
    assert abs(rb1.actor_lr - 2.5e-6) < 1e-10 and abs(rb1.partner_lr - 1.5e-4) < 1e-8
    assert abs(rb2.actor_lr - 5.0e-6) < 1e-10 and abs(rb2.partner_lr - 3.0e-4) < 1e-8
    assert abs((rb2.partner_lr / rb2.actor_lr) - 60.0) < 1e-6

    # BeliefHead strictly frozen (0.0 drift), base backbone gently moves (> 0)
    for p0, p1 in zip(belief_snap_b, m_diff.belief_parameters()):
        assert float((p1.detach().cpu() - p0).abs().max().item()) == 0.0
    max_bb_move = max(
        float((p1.detach().cpu() - p0).abs().max().item())
        for p0, p1 in zip(base_snap_b, m_diff.base_actor_backbone_parameters())
    )
    assert 0.0 < max_bb_move < 1e-3, f"Unexpected base backbone drift in diff-LR regime: {max_bb_move}"

