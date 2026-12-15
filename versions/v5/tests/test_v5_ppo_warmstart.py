"""Comprehensive CUDA verification suite for DanKS v5.0 Stage 2A Fast PPO Warmstart
and the 9-slot ``GPUBatchRunnerV5`` (with real ``v4.6-r2 iter03`` zero-copy sparring).

Tests:
  1. ``test_gpu_batch_runner_all_9_slots_and_overflow_cuda``:
     - Loads all 9 slots (`0..6` DanKSv5Net, `7` BatchedTorchFableModel, `8` real
       `v46_r2_iter03_best_cand.pt` via `V46ZeroCopyPolicyAdapter`) on CUDA.
     - Steps `BatchedEnvPool` through `GPUBatchRunnerV5.collect_rollout_batch(...)`
       hitting every single slot `0..8`, verifying Schema v3 rollout tensors,
       1:2:4 payouts, `OPP_BUCKET_V46_CHAMP = 4`, GPU OracleCritic backfill,
       per-seat GAE, lossless overflow retry, and fast in-place `update_slot_weights`.
  2. ``test_ppo_trainer_v5_disjoint_oracle_and_belief_isolation_cuda``:
     - Verifies 4-optimizer strict disjointness (`actor`, `belief`, `v_pub`, `critic`).
     - Verifies finite losses & gradients with bidirectional Ref-KL, entropy, logit L2,
       `opponent_bucket in 0..4`, and 4GB-safe micro-batching (`max_action_tokens=8192`).
     - Verifies ZERO `OracleCritic` gradient leakage into actor/belief/`V_pub` +
       bit-identical frozen actor/belief during critic warmup.
     - Verifies `BeliefHeadV5` receives ZERO gradient from PPO policy loss (both via
       direct autograd check and `belief_coef=0.0` bit-identity test), while updating
       cleanly from true `3x16 + 15` belief targets when `belief_coef=0.25`.
     - Verifies `V_pub` wild-partner-only domain isolation.
  3. ``test_stage2a_auto_handoff_and_watchdog_guards``:
     - Unit-tests exact Stage 2A auto-handoff thresholds (`H2H WR > 51.5%` after >= 40k games,
       2-eval plateau `delta_composite < 0.015`) and hard watchdog guards (`blind_nll > 1.25`,
       `fabledan_wr < 0.68`).
  4. ``test_train_ppo_warmstart_v50_smoke_and_resume_cuda``:
     - End-to-end CLI execution of `train_ppo_warmstart_v50.py --smoke` on CUDA with
       real `v46_r2_iter03_best_cand.pt`, real `room_blind_test_47.jsonl`, and `--drive-dir`.
     - Runs Leg 1 (0 -> 8 games) and Leg 2 (`--resume`, 8 -> 12 games), verifying
       `best_deploy.pt`, `handoff_to_cfpi_deploy.pt`, `ppo_metrics.jsonl`, Drive mirroring,
       and deploy-checkpoint reloadability.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_V5_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _V5_ROOT.parents[1]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_ANCHOR,
    OPP_BUCKET_PFSP_HIST,
    OPP_BUCKET_V46_CHAMP,
    STATE_DIM,
)
from DanKS_v5.model.fabledan_gpu import _resolve_default_fabledan_weights  # noqa: E402
from DanKS_v5.model.network import (  # noqa: E402
    DanKSv5Net,
    ModelConfig,
    load_deploy_checkpoint,
)
from DanKS_v5.rl.csr_buffer import (  # noqa: E402
    CSRRolloutBuffer,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v5.rl.csr_ops import (  # noqa: E402
    segment_entropy_and_norm_entropy,
    segment_gather_chosen,
    segment_log_softmax,
)
from DanKS_v5.rl.gpu_batch_runner import (  # noqa: E402
    GPUBatchRunnerV5,
    NUM_MODEL_SLOTS,
    SLOT_FABLEDAN,
    SLOT_PFSP_0,
    SLOT_PFSP_1,
    SLOT_PFSP_2,
    SLOT_PFSP_3,
    SLOT_V5_CURRENT,
    SLOT_V5_HCO_AVG,
    SLOT_V5_HCO_WINNER,
    SLOT_V46_CHAMP,
)
from DanKS_v5.rl.ppo_trainer import (  # noqa: E402
    PPOConfigV5,
    PPOTrainerV5,
    resolve_ppo_batch_budget,
)
from DanKS_v5.rl.train_ppo_warmstart_v50 import (  # noqa: E402
    evaluate_handoff_and_guards,
)

_V46_CHAMP_CKPT = _REPO_ROOT / "runs" / "v46_cf_pi_eval" / "v46_r2_iter03_best_cand.pt"
_DATA_DIR = _V4_ROOT / "data_clean"
_TRAIN_SCRIPT = _V5_ROOT / "DanKS_v5" / "rl" / "train_ppo_warmstart_v50.py"


def _require_cuda_and_native() -> tuple[torch.device, Any]:
    assert torch.cuda.is_available(), "CUDA GPU is required for Stage 2A CUDA verification"
    assert native_bridge.is_native_available(), f"Native C++20 module missing: {native_bridge.native_status()}"
    assert _V46_CHAMP_CKPT.is_file(), f"Missing real v4.6-r2 iter03 checkpoint: {_V46_CHAMP_CKPT}"
    return torch.device("cuda"), native_bridge.require_native_module()


def _collect_real_rollout_buffer(
    device: torch.device,
    cpp: Any,
    model: DanKSv5Net,
    *,
    num_games: int = 10,
    seed_base: int = 42000,
    partner_modes: tuple[int, ...] = (PARTNER_MODE_WILD, PARTNER_MODE_SELFPLAY),
) -> CSRRolloutBuffer:
    """Collect a small real Schema v3 rollout buffer via C++20 BatchedEnvPool + GPUBatchRunnerV5."""
    runner = GPUBatchRunnerV5(
        model_config=model.config,
        initial_v5_slots={
            SLOT_V5_CURRENT: model,
            SLOT_V5_HCO_AVG: model,
            SLOT_V5_HCO_WINNER: model,
            SLOT_PFSP_0: model,
        },
        v46_champ_ckpt=_V46_CHAMP_CKPT,
        device=device,
        max_batch=32,
        max_actions_per_batch=32768,
        amp_dtype="auto",
        seed=seed_base,
    )
    try:
        specs: list[dict[str, Any]] = []
        buckets = (
            OPP_BUCKET_HCO_WINNER,
            OPP_BUCKET_PFSP_ANCHOR,
            OPP_BUCKET_PFSP_HIST,
            OPP_BUCKET_V46_CHAMP,
        )
        for i in range(num_games):
            pm = partner_modes[i % len(partner_modes)]
            opp_b = buckets[i % len(buckets)]
            opp_slot = (
                SLOT_V46_CHAMP
                if opp_b == OPP_BUCKET_V46_CHAMP
                else (SLOT_V5_HCO_WINNER if opp_b == OPP_BUCKET_HCO_WINNER else SLOT_PFSP_0)
            )
            if pm == PARTNER_MODE_WILD:
                slots = [SLOT_V5_CURRENT, opp_slot, SLOT_V5_HCO_AVG, opp_slot]
                rec_mask = 0b0001
            else:
                slots = [SLOT_V5_CURRENT, opp_slot, SLOT_V5_CURRENT, opp_slot]
                rec_mask = 0b0101
            specs.append(
                {
                    "episode_id": i + 1,
                    "seed": seed_base + i * 17 + 3,
                    "level_opt": i % 13,
                    "fp_opt": i % 4,
                    "seat_shift": i % 4,
                    "partner_mode": pm,
                    "regime_id": i % 4,
                    "opponent_bucket": opp_b,
                    "is_vaccine": 0,
                    "record_seat_mask": rec_mask,
                    "seat_slot_id": slots,
                    "seat_temp": [0.85, 0.3, 0.7, 0.3],
                }
            )
        with cpp.BatchedEnvPool(num_envs=min(num_games, 8), num_threads=2) as pool:
            res = runner.collect_rollout_batch(
                pool,
                specs,
                oracle_model=model,
                oracle_batch_size=256,
                compute_gae=True,
                gamma=1.0,
                gae_lambda=0.95,
                min_batch=4,
                max_wait_us=200,
            )
        return res["buffer"]
    finally:
        runner.close()


# ---------------------------------------------------------------------------
# Test 1: 9-Slot GPUBatchRunnerV5 + Real v4.6-r2 iter03 + Overflow Retry (CUDA)
# ---------------------------------------------------------------------------


def test_gpu_batch_runner_all_9_slots_and_overflow_cuda() -> None:
    device, cpp = _require_cuda_and_native()
    fable_weights = _resolve_default_fabledan_weights()
    assert fable_weights.is_file(), f"Missing fabledan_weights.npz at {fable_weights}"

    torch.manual_seed(20261211)
    cfg = ModelConfig.compact()
    train_net = DanKSv5Net(cfg, deploy_only=False).to(device)
    alt_net = DanKSv5Net(cfg, deploy_only=True).to(device)

    initial_slots = {
        SLOT_V5_CURRENT: train_net,
        SLOT_V5_HCO_AVG: alt_net,
        SLOT_V5_HCO_WINNER: alt_net,
        SLOT_PFSP_0: alt_net,
        SLOT_PFSP_1: alt_net,
        SLOT_PFSP_2: alt_net,
        SLOT_PFSP_3: alt_net,
    }

    # Intentionally use small max_actions_per_batch=64 to exercise lossless overflow retry too!
    with GPUBatchRunnerV5(
        model_config=cfg,
        initial_v5_slots=initial_slots,
        device=device,
        max_batch=32,
        max_actions_per_batch=64,
        fable_max_unique_per_batch=64,
        enable_fabledan=True,
        fabledan_weights_path=fable_weights,
        v46_champ_ckpt=_V46_CHAMP_CKPT,
        amp_dtype="auto",
        seed=20261211,
    ) as runner:
        assert runner.has_v46_champ
        assert runner.has_fabledan
        assert runner.get_stats()["registered_neural_slots"] == [0, 1, 2, 3, 4, 5, 6, 8]

        # Build 16 episodes covering ALL 9 slots (0..8) and all 5 opponent buckets (0..4)
        specs: list[dict[str, Any]] = []
        matchups: list[tuple[list[int], int, int, int]] = [
            ([SLOT_V5_CURRENT, SLOT_V46_CHAMP, SLOT_V5_CURRENT, SLOT_V46_CHAMP], 1, OPP_BUCKET_V46_CHAMP, 0b0101),
            ([SLOT_V5_CURRENT, SLOT_V46_CHAMP, SLOT_V5_HCO_AVG, SLOT_V46_CHAMP], 0, OPP_BUCKET_V46_CHAMP, 0b0001),
            ([SLOT_V5_CURRENT, SLOT_FABLEDAN, SLOT_V5_HCO_AVG, SLOT_FABLEDAN], 0, OPP_BUCKET_FABLEDAN, 0b0001),
            ([SLOT_V5_CURRENT, SLOT_V5_HCO_WINNER, SLOT_V5_HCO_AVG, SLOT_V5_HCO_WINNER], 0, OPP_BUCKET_HCO_WINNER, 0b0001),
            ([SLOT_V5_CURRENT, SLOT_PFSP_0, SLOT_V5_CURRENT, SLOT_PFSP_0], 1, OPP_BUCKET_PFSP_ANCHOR, 0b0101),
            ([SLOT_V5_CURRENT, SLOT_PFSP_1, SLOT_V5_CURRENT, SLOT_PFSP_1], 1, OPP_BUCKET_PFSP_HIST, 0b0101),
            ([SLOT_V5_CURRENT, SLOT_PFSP_2, SLOT_V5_CURRENT, SLOT_PFSP_2], 1, OPP_BUCKET_PFSP_HIST, 0b0101),
            ([SLOT_V5_CURRENT, SLOT_PFSP_3, SLOT_V5_CURRENT, SLOT_PFSP_3], 1, OPP_BUCKET_PFSP_HIST, 0b0101),
        ]
        for rep in range(2):
            for idx, (slots, pm, opp_b, rec_m) in enumerate(matchups):
                ep_i = rep * len(matchups) + idx
                specs.append(
                    {
                        "episode_id": ep_i + 1,
                        "seed": 700_000 + ep_i * 31,
                        "level_opt": ep_i % 13,
                        "fp_opt": ep_i % 4,
                        "seat_shift": ep_i % 4,
                        "partner_mode": pm,
                        "regime_id": idx,
                        "opponent_bucket": opp_b,
                        "is_vaccine": 1 if opp_b == OPP_BUCKET_FABLEDAN else 0,
                        "record_seat_mask": rec_m,
                        "seat_slot_id": slots,
                        "seat_temp": [0.85, 0.25, 0.70, 0.25],
                    }
                )

        with cpp.BatchedEnvPool(num_envs=16, num_threads=4, max_actions_per_batch=65536) as pool:
            col = runner.collect_rollout_batch(
                pool,
                specs,
                oracle_model=train_net,
                oracle_batch_size=256,
                compute_gae=True,
                gamma=1.0,
                gae_lambda=0.95,
                min_batch=8,
                max_wait_us=300,
            )

        stats = runner.get_stats()
        assert col["num_episodes"] == len(specs)
        assert col["num_steps"] > 0
        assert stats["v46_requests"] > 0
        assert stats["fabledan_requests"] > 0
        assert stats["v5_requests"] > 0
        assert stats["overflow_retries"] > 0, "Expected lossless overflow retry with tiny 64-token buffer"

        # Every single one of the 9 model slots (0..8) must have served GPU requests!
        polled_slots = set(stats["per_slot_requests"].keys())
        assert polled_slots == set(range(NUM_MODEL_SLOTS)), (
            f"Expected all 9 slots {set(range(NUM_MODEL_SLOTS))} active, got {polled_slots}"
        )

        buf: CSRRolloutBuffer = col["buffer"]
        assert buf.is_finalized
        assert buf.state_feats is not None and buf.state_feats.shape[1] == STATE_DIM
        assert buf.history is not None and buf.history.shape[1:] == (HISTORY_LEN, HISTORY_DIM)
        assert buf.flat_actions is not None and buf.flat_actions.shape[1] == ACTION_DIM
        assert buf.full_state is not None and buf.full_state.shape[1] == FULL_STATE_DIM
        assert buf.belief_dist is not None and buf.belief_dist.shape[1:] == (BELIEF_SEATS, BELIEF_CATS)
        assert buf.belief_mask is not None and buf.belief_mask.shape[1] == BELIEF_CATS
        assert buf.belief_bombs is not None and buf.belief_bombs.shape[1] == BELIEF_BOMB_DIM
        assert buf.opponent_bucket is not None
        assert set(int(x) for x in np.unique(buf.opponent_bucket)) == {0, 1, 2, 3, 4}
        assert buf.old_value is not None and np.isfinite(buf.old_value).all()
        assert buf.advantages is not None and np.isfinite(buf.advantages).all()
        assert buf.returns is not None and np.isfinite(buf.returns).all()

        # Verify valid 1:2:4 payouts across all completed games
        for s in col["summaries"]:
            bm = s["bean_mult"]
            assert sum(bm) == 0 and abs(bm[0]) in (1, 2, 4)

        # Verify fast in-place hot-reload of SLOT_V5_CURRENT on CUDA
        with torch.no_grad():
            for p in train_net.policy_head.parameters():
                p.add_(0.01)
        runner.update_slot_weights(SLOT_V5_CURRENT, train_net)
        slot0 = runner.get_v5_slot_model(SLOT_V5_CURRENT)
        for p_src, p_dst in zip(train_net.policy_head.parameters(), slot0.policy_head.parameters()):
            assert torch.allclose(p_src, p_dst, atol=1e-6), "Hot-reload mismatch on SLOT_V5_CURRENT"

        print(
            f"[PASS] GPUBatchRunnerV5 9-slot CUDA test: episodes={col['num_episodes']}, "
            f"steps={col['num_steps']}, v5_reqs={stats['v5_requests']}, "
            f"v46_reqs={stats['v46_requests']}, fable_reqs={stats['fabledan_requests']}, "
            f"overflow_retries={stats['overflow_retries']}, hot_reload_ms={stats['last_weight_update_ms']:.2f}"
        )


# ---------------------------------------------------------------------------
# Test 2: PPOTrainerV5 Disjointness, Zero Oracle Leakage & Belief Isolation
# ---------------------------------------------------------------------------


def test_ppo_trainer_v5_disjoint_oracle_and_belief_isolation_cuda() -> None:
    device, cpp = _require_cuda_and_native()
    torch.manual_seed(20261211)
    cfg = ModelConfig.compact()
    model = DanKSv5Net(cfg, deploy_only=False).to(device)

    ref_model = DanKSv5Net(cfg, deploy_only=True).to(device)
    ref_model.load_state_dict(model.deploy_state_dict(), strict=True)
    ref_model.eval()

    buf = _collect_real_rollout_buffer(device, cpp, model, num_games=10, seed_base=51000)
    assert len(buf) > 20

    # A. Verify VRAM-aware micro-batch budget helper
    tok_auto, step_auto = resolve_ppo_batch_budget(device)
    assert tok_auto in (8192, 32768) and step_auto in (128, 512)

    # B. Direct autograd proof #1: OracleCritic loss has ZERO gradient into public params
    model.zero_grad(set_to_none=True)
    fs_t = torch.from_numpy(buf.full_state[:16]).to(device)
    hist_t = torch.from_numpy(buf.history[:16]).to(device)
    pm_t = torch.from_numpy(buf.partner_mode[:16]).to(device)
    ob_t = torch.from_numpy(buf.opponent_bucket[:16]).to(device)
    assert model.oracle_critic is not None
    v_orc = model.oracle_critic(fs_t, hist_t, pm_t, ob_t)
    v_orc.pow(2).mean().backward()
    for p in model.public_parameters():
        assert p.grad is None, "OracleCritic leaked gradient into public/actor parameters!"
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.oracle_critic_parameters())

    # C. Direct autograd proof #2: PPO policy + entropy loss sends ZERO gradient to BeliefHeadV5!
    model.zero_grad(set_to_none=True)
    mb0 = next(
        buf.iter_action_budget_minibatches(
            max_action_tokens=8192, max_steps=64, shuffle=False, device=device
        )
    )
    pub_out = model.forward_public(
        mb0.state_feats,
        mb0.history,
        mb0.flat_actions,
        mb0.offsets,
        return_belief=True,
        detach_v_pub=True,
    )
    lp = segment_log_softmax(pub_out.flat_logits.float(), mb0.offsets)
    chosen_lp = segment_gather_chosen(lp, mb0.offsets, mb0.chosen_local_idx, check_bounds=False)
    _, norm_ent, dm_f = segment_entropy_and_norm_entropy(pub_out.flat_logits.float(), mb0.offsets)
    ppo_only_loss = (-(chosen_lp * mb0.advantages.float()) * dm_f).sum() / dm_f.sum().clamp(min=1.0) - 0.01 * (
        norm_ent * dm_f
    ).sum() / dm_f.sum().clamp(min=1.0)
    ppo_only_loss.backward()
    for p in model.belief_parameters():
        assert p.grad is None, "PPO policy/entropy loss leaked gradient into BeliefHeadV5!"
    for p in model.oracle_critic_parameters():
        assert p.grad is None, "PPO policy/entropy loss leaked gradient into PrivilegedOracleCriticV5!"
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.actor_backbone_parameters())
    model.zero_grad(set_to_none=True)

    # D. Critic-warmup test: actor_backbone & belief_head stay BIT-IDENTICAL while OracleCritic updates!
    ppo_cfg = PPOConfigV5(
        actor_lr=1e-4,
        belief_lr=2e-4,
        v_pub_lr=2e-4,
        critic_lr=5e-4,
        ppo_epochs=2,
        belief_coef=0.25,
        ref_kl_coef=0.03,
        ref_kl_fwd_weight=0.25,
        logit_l2_coef=1e-4,
        rollout_temperature=0.85,
        max_action_tokens=8192,
        max_steps_per_batch=128,
        min_tail_steps=4,
        critic_warmup_updates=1,
        critic_warmup_min_updates=1,
        actor_lr_warmup_updates=1,
        amp_dtype="auto",
        detach_v_pub=True,
    )
    trainer = PPOTrainerV5(model, ppo_cfg, device=device, ref_model=ref_model)
    trainer.assert_optimizer_disjoint()

    actor_before_wu = [p.detach().clone() for p in model.actor_backbone_parameters()]
    belief_before_wu = [p.detach().clone() for p in model.belief_parameters()]
    critic_before_wu = [p.detach().clone() for p in model.oracle_critic_parameters()]

    res_wu = trainer.update(buf)
    assert res_wu.is_finite
    assert res_wu.in_critic_warmup is True
    assert res_wu.exited_critic_warmup is True
    assert res_wu.critic_minibatches_applied > 0
    assert res_wu.actor_minibatches_applied == 0
    assert res_wu.belief_minibatches_applied == 0
    assert all(torch.equal(a, b) for a, b in zip(actor_before_wu, model.actor_backbone_parameters()))
    assert all(torch.equal(a, b) for a, b in zip(belief_before_wu, model.belief_parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(critic_before_wu, model.oracle_critic_parameters()))

    # E. Unfrozen update with belief_coef=0.0: actor updates, BeliefHeadV5 remains BIT-IDENTICAL!
    trainer.config.belief_coef = 0.0
    actor_before_b0 = [p.detach().clone() for p in model.actor_backbone_parameters()]
    belief_before_b0 = [p.detach().clone() for p in model.belief_parameters()]

    res_b0 = trainer.update(buf)
    assert res_b0.is_finite
    assert res_b0.in_critic_warmup is False
    assert res_b0.actor_minibatches_applied > 0
    assert res_b0.belief_minibatches_applied == 0
    assert res_b0.belief_grad_norm == 0.0
    assert any(not torch.equal(a, b) for a, b in zip(actor_before_b0, model.actor_backbone_parameters()))
    assert all(
        torch.equal(a, b) for a, b in zip(belief_before_b0, model.belief_parameters())
    ), "BeliefHeadV5 mutated when belief_coef=0.0!"

    # F. Unfrozen update with belief_coef=0.25: BeliefHeadV5 updates cleanly from 3x16+15 targets!
    trainer.config.belief_coef = 0.25
    belief_before_b25 = [p.detach().clone() for p in model.belief_parameters()]
    res_b25 = trainer.update(buf)
    assert res_b25.is_finite
    assert res_b25.belief_minibatches_applied > 0
    assert res_b25.belief_grad_norm > 0.0
    assert math.isfinite(res_b25.belief_loss) and res_b25.belief_loss > 0.0
    assert math.isfinite(res_b25.policy_loss)
    assert math.isfinite(res_b25.ref_kl) and res_b25.ref_kl >= 0.0
    assert math.isfinite(res_b25.ref_kl_rev) and math.isfinite(res_b25.ref_kl_fwd)
    assert math.isfinite(res_b25.logit_l2_loss) and res_b25.logit_l2_loss >= 0.0
    assert math.isfinite(res_b25.actor_grad_norm) and res_b25.actor_grad_norm > 0.0
    assert math.isfinite(res_b25.critic_grad_norm) and res_b25.critic_grad_norm > 0.0
    assert any(
        not torch.equal(a, b) for a, b in zip(belief_before_b25, model.belief_parameters())
    ), "BeliefHeadV5 failed to update from belief targets when belief_coef=0.25!"

    # G. V_pub strict wild-partner-only isolation: self-play-only buffer leaves v_pub_head BIT-IDENTICAL!
    sp_buf = _collect_real_rollout_buffer(
        device, cpp, model, num_games=4, seed_base=61000, partner_modes=(PARTNER_MODE_SELFPLAY,)
    )
    v_pub_before_sp = [p.detach().clone() for p in model.v_pub_parameters()]
    res_sp = trainer.update(sp_buf)
    assert res_sp.is_finite
    assert res_sp.num_wild_steps == 0
    assert res_sp.v_pub_loss == 0.0
    assert res_sp.v_pub_grad_norm == 0.0
    assert all(
        torch.equal(a, b) for a, b in zip(v_pub_before_sp, model.v_pub_parameters())
    ), "V_pub mutated on self-play-only buffer!"

    # H. Trainer state_dict round-trip verification
    sd = trainer.state_dict()
    assert "belief_optimizer" in sd and "actor_optimizer" in sd and "critic_optimizer" in sd
    trainer.load_state_dict(sd)
    trainer.assert_optimizer_disjoint()

    print(
        f"[PASS] PPOTrainerV5 CUDA test: policy={res_b25.policy_loss:+.4f}, "
        f"critic={res_b25.critic_loss:.4f} (ev={res_b25.oracle_ev:.3f}), "
        f"belief={res_b25.belief_loss:.4f} (gn={res_b25.belief_grad_norm:.4f}), "
        f"ref_kl={res_b25.ref_kl:.5f} (rev={res_b25.ref_kl_rev:.5f}, fwd={res_b25.ref_kl_fwd:.5f})"
    )


# ---------------------------------------------------------------------------
# Test 3: Stage 2A Auto-Handoff & Watchdog Domain Guard Thresholds
# ---------------------------------------------------------------------------


def test_stage2a_auto_handoff_and_watchdog_guards() -> None:
    # 1. H2H WR > 51.5% before 40,000 games must NOT stop early
    r_early = evaluate_handoff_and_guards(
        games_completed=20_000,
        composite=0.60,
        h2h_v46_wr=0.55,
        blind_nll=1.10,
        fabledan_wr=0.75,
        plateau_anchor=0.50,
        plateau_streak=0,
        smoke=False,
    )
    assert r_early["should_stop"] is False

    # 2. H2H WR > 51.5% at >= 40,000 games triggers clean early handoff
    r_target = evaluate_handoff_and_guards(
        games_completed=40_000,
        composite=0.62,
        h2h_v46_wr=0.520,
        blind_nll=1.10,
        fabledan_wr=0.75,
        plateau_anchor=0.50,
        plateau_streak=0,
        smoke=False,
    )
    assert r_target["should_stop"] is True
    assert r_target["stop_reason"] == "auto_handoff_h2h_target_reached"

    # 3. 2 consecutive plateau evals (delta_composite < 0.015) triggers clean plateau handoff
    r_p1 = evaluate_handoff_and_guards(
        games_completed=20_000,
        composite=0.510,
        h2h_v46_wr=0.49,
        blind_nll=1.10,
        fabledan_wr=0.75,
        plateau_anchor=0.500,
        plateau_streak=0,
        smoke=False,
    )
    assert r_p1["should_stop"] is False and r_p1["plateau_streak"] == 1
    r_p2 = evaluate_handoff_and_guards(
        games_completed=40_000,
        composite=0.512,
        h2h_v46_wr=0.50,
        blind_nll=1.10,
        fabledan_wr=0.75,
        plateau_anchor=r_p1["plateau_anchor"],
        plateau_streak=r_p1["plateau_streak"],
        smoke=False,
    )
    assert r_p2["should_stop"] is True
    assert r_p2["stop_reason"] == "auto_handoff_plateau"

    # 4. Blind-47 NLL > 1.25 trips watchdog guard immediately
    r_nll = evaluate_handoff_and_guards(
        games_completed=20_000,
        composite=0.60,
        h2h_v46_wr=0.50,
        blind_nll=1.28,
        fabledan_wr=0.75,
        plateau_anchor=0.50,
        plateau_streak=0,
        smoke=False,
    )
    assert r_nll["should_stop"] is True
    assert r_nll["stop_reason"] == "watchdog_blind_nll_exceeded"

    # 5. FableDan WR < 0.68 trips watchdog guard immediately
    r_fb = evaluate_handoff_and_guards(
        games_completed=20_000,
        composite=0.60,
        h2h_v46_wr=0.50,
        blind_nll=1.10,
        fabledan_wr=0.65,
        plateau_anchor=0.50,
        plateau_streak=0,
        smoke=False,
    )
    assert r_fb["should_stop"] is True
    assert r_fb["stop_reason"] == "watchdog_fabledan_wr_below_floor"


# ---------------------------------------------------------------------------
# Test 4: End-to-End train_ppo_warmstart_v50.py --smoke + --resume on CUDA
# ---------------------------------------------------------------------------


def test_train_ppo_warmstart_v50_smoke_and_resume_cuda(tmp_path: Path) -> None:
    _require_cuda_and_native()
    assert (_DATA_DIR / "room_blind_test_47.jsonl").is_file()

    work_dir = tmp_path / "work_stage2a"
    drive_dir = tmp_path / "drive_stage2a"

    # Create a tiny valid v5_bc_init.pt full checkpoint to exercise --bc-init-ckpt loading path too
    cfg = ModelConfig.compact()
    init_net = DanKSv5Net(cfg, deploy_only=False)
    bc_init_ckpt = tmp_path / "v5_bc_init_compact.pt"
    from DanKS_v5.training.phase2_pipeline import save_full_checkpoint

    save_full_checkpoint(init_net, bc_init_ckpt, metadata={"smoke": True})
    hco_win_ckpt = tmp_path / "v5_hco_winner_compact.pt"
    init_net.export_deploy_checkpoint(hco_win_ckpt, metadata={"smoke": True})

    # Leg 1: 0 -> 8 games (2 updates of 4 games each, eval every 4 games)
    cmd_leg1 = [
        sys.executable,
        str(_TRAIN_SCRIPT),
        "--work-dir",
        str(work_dir),
        "--drive-dir",
        str(drive_dir),
        "--bc-init-ckpt",
        str(bc_init_ckpt),
        "--hco-winner-ckpt",
        str(hco_win_ckpt),
        "--v46-champ-ckpt",
        str(_V46_CHAMP_CKPT),
        "--data-dir",
        str(_DATA_DIR),
        "--total-games",
        "8",
        "--games-per-update",
        "4",
        "--eval-every-games",
        "4",
        "--num-envs",
        "8",
        "--eval-pairs",
        "2",
        "--device",
        "cuda",
        "--amp-dtype",
        "auto",
        "--seed",
        "20261211",
        "--smoke",
    ]
    proc1 = subprocess.run(cmd_leg1, capture_output=True, text=True, timeout=300)
    assert proc1.returncode == 0, (
        f"Leg 1 smoke failed (rc={proc1.returncode}):\nSTDOUT:\n{proc1.stdout}\nSTDERR:\n{proc1.stderr}"
    )

    best_deploy = work_dir / "best_deploy.pt"
    handoff_deploy = work_dir / "handoff_to_cfpi_deploy.pt"
    metrics_file = work_dir / "ppo_metrics.jsonl"
    summary_file = work_dir / "handoff_summary.json"
    latest_ckpt = work_dir / "checkpoints" / "latest_trainer_state.pt"

    for p in (best_deploy, handoff_deploy, metrics_file, summary_file, latest_ckpt):
        assert p.is_file(), f"Missing expected Stage 2A artifact: {p}"
    # Verify Drive mirroring
    assert (drive_dir / "best_deploy.pt").is_file()
    assert (drive_dir / "handoff_to_cfpi_deploy.pt").is_file()
    assert (drive_dir / "ppo_metrics.jsonl").is_file()
    assert (drive_dir / "checkpoints" / "latest_trainer_state.pt").is_file()

    sum1 = json.loads(summary_file.read_text(encoding="utf-8"))
    assert sum1["games_completed"] == 8
    assert sum1["update_step"] == 2
    assert sum1["runner_stats"]["v46_champ_enabled"] is True
    assert sum1["runner_stats"]["v46_requests"] > 0

    lines1 = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_lines1 = [r for r in lines1 if r.get("event") == "eval"]
    upd_lines1 = [r for r in lines1 if r.get("event") == "update"]
    assert len(upd_lines1) == 2
    assert len(eval_lines1) >= 2
    for key in (
        "mc_nll",
        "mc_top1",
        "gt64_nll",
        "gt64_top1",
        "belief_kl",
        "belief_auc15",
        "early_bomb",
        "free_straight",
        "h2h_v46_wr",
        "het_v46_wr",
    ):
        assert key in eval_lines1[-1], f"Missing eval telemetry key {key!r}"
    assert eval_lines1[-1]["mc_nll"] is not None and math.isfinite(eval_lines1[-1]["mc_nll"])
    assert eval_lines1[-1]["h2h_v46_wr"] is not None and 0.0 <= eval_lines1[-1]["h2h_v46_wr"] <= 1.0

    # Verify both deploy checkpoints load cleanly as pure deploy-only DanKSv5Net (zero oracle_critic!)
    loaded_best, _ = load_deploy_checkpoint(best_deploy, map_location="cpu")
    loaded_handoff, handoff_meta = load_deploy_checkpoint(handoff_deploy, map_location="cpu")
    assert loaded_best.deploy_only is True and loaded_best.oracle_critic is None
    assert loaded_handoff.deploy_only is True and loaded_handoff.oracle_critic is None
    assert handoff_meta["games_completed"] == 8

    # Leg 2 (--resume): 8 -> 12 games (1 additional update + eval)
    cmd_leg2 = [
        sys.executable,
        str(_TRAIN_SCRIPT),
        "--work-dir",
        str(work_dir),
        "--drive-dir",
        str(drive_dir),
        "--bc-init-ckpt",
        str(bc_init_ckpt),
        "--hco-winner-ckpt",
        str(hco_win_ckpt),
        "--v46-champ-ckpt",
        str(_V46_CHAMP_CKPT),
        "--data-dir",
        str(_DATA_DIR),
        "--total-games",
        "12",
        "--games-per-update",
        "4",
        "--eval-every-games",
        "4",
        "--num-envs",
        "8",
        "--eval-pairs",
        "2",
        "--device",
        "cuda",
        "--amp-dtype",
        "auto",
        "--seed",
        "20261211",
        "--resume",
        "--smoke",
    ]
    proc2 = subprocess.run(cmd_leg2, capture_output=True, text=True, timeout=300)
    assert proc2.returncode == 0, (
        f"Leg 2 --resume smoke failed (rc={proc2.returncode}):\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
    )

    sum2 = json.loads(summary_file.read_text(encoding="utf-8"))
    assert sum2["resumed"] is True
    assert sum2["games_completed"] == 12
    assert sum2["update_step"] == 3

    lines2 = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    upd_lines2 = [r for r in lines2 if r.get("event") == "update"]
    assert len(upd_lines2) == 3
    assert [u["update_step"] for u in upd_lines2] == [1, 2, 3]
    assert [u["games_completed"] for u in upd_lines2] == [4, 8, 12]

    loaded_handoff2, handoff_meta2 = load_deploy_checkpoint(handoff_deploy, map_location="cpu")
    assert loaded_handoff2.deploy_only is True
    assert handoff_meta2["games_completed"] == 12

    print(
        f"[PASS] train_ppo_warmstart_v50.py --smoke + --resume CUDA test: "
        f"leg1=8g/2u -> leg2=12g/3u, v46_reqs={sum2['runner_stats']['v46_requests']}, "
        f"handoff={handoff_deploy.name}"
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main(["-v", "-s", __file__]))
