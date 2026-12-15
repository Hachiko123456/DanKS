"""Comprehensive CPU + CUDA pytest suite for DanKS v4 Phase 1D-PPO:
CSRVariableLengthPPOTrainer integrating DanKSv4Net, CSRRolloutBuffer,
TrainingWatchdog, and AtomicCheckpointManager.

Test coverage:
  1. Param group completeness, disjointness, config round-trip, & refusal of deploy_only=True.
  2. Critic-only warmup (bit-identical actor_backbone & belief_head, rising oracle_ev,
     automatic unfreeze via EV target & max updates, linear Actor LR ramp).
  3. Strict V_pub domain isolation (partner_mode == 1 -> grad is None & bit-identical weights;
     partner_mode == 0 -> updates V_pub while detach_v_pub=True keeps state_encoder zero-grad).
  4. All-singleton (N_t == 1) minibatch (zero NaN/Inf, exact 0.0 policy_loss & norm_entropy,
     finite critic/belief/V_pub updates).
  5. Non-finite (NaN) loss/grad guard (buffer returns, input features, and backward grad hook ->
     100% bit-identical weights, zero leftover NaN grads, immediate Watchdog halt).
  6. Probe action-change-rate & automatic rollback integration (eval_wr drawdown -> restores
     best_model.pt bit-identically and scales actor_optimizer LR cleanly).
  7. End-to-end mini smoke (CPU + CUDA AMP bf16 & fp16): 8 synthetic variable-length multi-seat
     episodes -> CSRRolloutBuffer + compute_per_seat_gae(gamma=1.0) -> 4 PPO updates spanning
     warmup -> unfrozen -> AtomicCheckpointManager save & resume -> full restored state parity.
  8. Early KL epoch stopping & singleton-invariance of PPO policy/entropy losses.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

V4_ROOT = Path(__file__).resolve().parents[1]
if str(V4_ROOT) not in sys.path:
    sys.path.insert(0, str(V4_ROOT))

from DanKS_v4.core.schema import (  # noqa: E402
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    STATE_DIM,
)
from DanKS_v4.model.network import DanKSv4Net, ModelConfig  # noqa: E402
from DanKS_v4.rl.csr_buffer import (  # noqa: E402
    CSRRolloutBuffer,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v4.rl.csr_ops import segment_sample  # noqa: E402
from DanKS_v4.rl.ppo_trainer import (  # noqa: E402
    CSRVariableLengthPPOTrainer,
    PPOConfig,
    UpdateResult,
)
from DanKS_v4.rl.watchdog import (  # noqa: E402
    AtomicCheckpointManager,
    TrainingWatchdog,
    WatchdogConfig,
    compute_action_change_rate,
    is_blocking_eval_decision,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


# ---------------------------------------------------------------------------
# Helpers & Synthetic Rollout Builders
# ---------------------------------------------------------------------------


def _compact_model_config() -> ModelConfig:
    """Fast DanKSv4Net config with exact production schema dims (506/271/598/24x35/3x16+6)."""
    return ModelConfig(
        d_model=64,
        state_hidden_dim=96,
        state_res_hidden_dim=64,
        state_num_res_blocks=1,
        history_gru_hidden=48,
        action_num_res_blocks=1,
        film_hidden_dim=64,
        attn_num_heads=4,
        ctx_hidden_dim=64,
        policy_res_blocks=1,
        policy_head_hidden=32,
        v_pub_hidden_1=64,
        v_pub_hidden_2=32,
        belief_hidden_dim=64,
        oracle_partner_emb_dim=16,
        oracle_gru_hidden=32,
        oracle_hidden_dim=96,
        oracle_res_hidden_dim=64,
        oracle_num_res_blocks=1,
        oracle_head_hidden=48,
    )


def _snapshot_params(params: list[nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().clone() for p in params]


def _all_params_equal(before: list[torch.Tensor], params: list[nn.Parameter]) -> bool:
    return len(before) == len(params) and all(
        torch.equal(b, p.detach()) for b, p in zip(before, params)
    )


def _any_param_changed(before: list[torch.Tensor], params: list[nn.Parameter]) -> bool:
    return any(not torch.equal(b, p.detach()) for b, p in zip(before, params))


def _make_valid_belief_targets(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = rng.integers(0, 4, size=(BELIEF_SEATS, BELIEF_CATS)).astype(np.float32)
    counts[:, 0] = 0.0  # guaranteed inactive category
    totals = counts.sum(axis=0, keepdims=True)
    mask = (totals[0] > 0.0).astype(np.float32)
    dist = np.where(totals > 0.0, counts / np.maximum(totals, 1.0), 0.0).astype(np.float32)
    bombs = rng.integers(0, 2, size=(BELIEF_BOMB_DIM,)).astype(np.float32)
    return dist, mask, bombs


def _build_synthetic_buffer(
    model: DanKSv4Net,
    device: str | torch.device,
    *,
    num_episodes: int = 8,
    steps_per_seat: int = 6,
    partner_modes: list[int] | None = None,
    opponent_buckets: list[int] | None = None,
    lengths_pattern: list[int] | None = None,
    seed: int = 42,
    learnable_value_signal: bool = True,
    compute_gae: bool = True,
    temperature: float = 1.0,
) -> CSRRolloutBuffer:
    """Generate multi-seat variable-length episodes collected under ``model``."""
    rng = np.random.default_rng(seed)
    dev = torch.device(device)
    buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
        belief_seats=BELIEF_SEATS,
        belief_cats=BELIEF_CATS,
        belief_bombs_dim=BELIEF_BOMB_DIM,
    )

    # Fixed linear signal vector so OracleCritic & V_pub can reliably learn high EV!
    signal_rng = np.random.default_rng(9999)
    signal_w = signal_rng.standard_normal(FULL_STATE_DIM).astype(np.float32)
    signal_w /= np.linalg.norm(signal_w) + 1e-8

    if lengths_pattern is None:
        lengths_pattern = [1, 3, 12, 1, 25, 7, 40, 2]

    was_training = model.training
    model.eval()
    t_gen = torch.Generator(device=dev).manual_seed(seed + 1000)
    try:
        step_counter = 0
        for ep in range(num_episodes):
            if partner_modes is not None:
                pm = int(partner_modes[ep % len(partner_modes)])
            else:
                # ~67% wild (mode 0, 1 v4 seat), ~33% self-play (mode 1, 2 v4 seats)
                pm = PARTNER_MODE_WILD if (ep % 3 != 2) else PARTNER_MODE_SELFPLAY
            ob = int(opponent_buckets[ep % len(opponent_buckets)]) if opponent_buckets is not None else 0

            seats = [0] if pm == PARTNER_MODE_WILD else [0, 2]
            # 1:2:4 normalized terminal reward in {-1.0, -0.5, -0.25, +0.25, +0.5, +1.0}
            outcome_choices = np.array([-1.0, -0.5, -0.25, 0.25, 0.5, 1.0], dtype=np.float32)
            ep_reward = float(outcome_choices[ep % len(outcome_choices)])

            for seat in seats:
                # Encode strong predictable signal into state & full_state when learnable_value_signal=True.
                for t in range(steps_per_seat):
                    n_act = int(lengths_pattern[step_counter % len(lengths_pattern)])
                    step_counter += 1

                    state_feats = rng.standard_normal(STATE_DIM).astype(np.float32) * 0.25
                    history = rng.standard_normal((HISTORY_LEN, HISTORY_DIM)).astype(np.float32) * 0.25
                    full_state = rng.standard_normal(FULL_STATE_DIM).astype(np.float32) * 0.25
                    if learnable_value_signal:
                        # Inject strong episode outcome signal so critic EV climbs quickly and cleanly.
                        full_state += (ep_reward * 2.5) * signal_w
                        state_feats[:64] += ep_reward * 1.5
                    action_feats = rng.standard_normal((n_act, ACTION_DIM)).astype(np.float32) * 0.5

                    with torch.no_grad():
                        st_t = torch.from_numpy(state_feats).unsqueeze(0).to(dev)
                        hi_t = torch.from_numpy(history).unsqueeze(0).to(dev)
                        ac_t = torch.from_numpy(action_feats).to(dev)
                        off_t = torch.tensor([0, n_act], dtype=torch.int64, device=dev)
                        fs_t = torch.from_numpy(full_state).unsqueeze(0).to(dev)
                        pm_t = torch.tensor([pm], dtype=torch.int64, device=dev)
                        ob_t = torch.tensor([ob], dtype=torch.int64, device=dev)

                        out = model(
                            st_t,
                            hi_t,
                            ac_t,
                            off_t,
                            full_state=fs_t,
                            partner_mode=pm_t,
                            opponent_bucket=ob_t,
                            return_belief=False,
                            detach_v_pub=True,
                        )
                        chosen_idx_t, logp_t = segment_sample(
                            out.flat_logits.float(), off_t, temperature=temperature, generator=t_gen
                        )
                        chosen_idx = int(chosen_idx_t[0].item())
                        old_logp = float(logp_t[0].item())
                        assert out.oracle_value is not None
                        old_value = float(out.oracle_value[0].item())

                    is_done = t == (steps_per_seat - 1)
                    reward = ep_reward if is_done else 0.0
                    b_dist, b_mask, b_bombs = _make_valid_belief_targets(rng)

                    buf.add(
                        action_feats=action_feats,
                        state_feats=state_feats,
                        history=history,
                        full_state=full_state,
                        partner_mode=pm,
                        episode_id=ep,
                        seat_id=seat,
                        chosen_local_idx=chosen_idx,
                        old_logp=old_logp,
                        old_value=old_value,
                        reward=reward,
                        done=is_done,
                        belief_dist=b_dist,
                        belief_mask=b_mask,
                        belief_bombs=b_bombs,
                        next_value=0.0,
                        opponent_bucket=ob,
                    )
    finally:
        model.train(was_training)

    buf.finalize()
    if compute_gae:
        buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=True)
    return buf


def _make_probe_batch(
    lengths: list[int] | None = None,
    seed: int = 777,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    lens = lengths if lengths is not None else [5, 12, 3, 20, 8, 16, 4, 10]
    b = len(lens)
    total_n = sum(lens)
    offsets = np.zeros(b + 1, dtype=np.int64)
    np.cumsum(np.asarray(lens, dtype=np.int64), out=offsets[1:])
    return {
        "state_feats": rng.standard_normal((b, STATE_DIM)).astype(np.float32),
        "history": rng.standard_normal((b, HISTORY_LEN, HISTORY_DIM)).astype(np.float32),
        "flat_actions": rng.standard_normal((total_n, ACTION_DIM)).astype(np.float32),
        "offsets": offsets,
    }


# ===========================================================================
# Test 1: Param Group Completeness, Disjointness & Deploy-Only Refusal
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_1_param_groups_completeness_disjointness_and_deploy_refusal(device: str) -> None:
    # PPOConfig serialization round-trip & validation
    cfg = PPOConfig()
    cfg_dict = cfg.to_dict()
    cfg_restored = PPOConfig.from_dict(cfg_dict)
    assert cfg_restored == cfg
    with pytest.raises(ValueError):
        PPOConfig(actor_lr=-1e-4)
    with pytest.raises(ValueError):
        PPOConfig(amp_dtype="float8")

    # Full default DanKSv4Net (verifies exact production model compatibility)
    model = DanKSv4Net(ModelConfig(), deploy_only=False)
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)
    trainer.assert_optimizer_disjoint()

    actor_params = [p for g in trainer.actor_optimizer.param_groups for p in g["params"]]
    v_pub_params = [p for g in trainer.v_pub_optimizer.param_groups for p in g["params"]]
    critic_params = [p for g in trainer.critic_optimizer.param_groups for p in g["params"]]

    s_actor = set(actor_params)
    s_vpub = set(v_pub_params)
    s_critic = set(critic_params)
    s_all = set(model.parameters())

    assert len(actor_params) == len(s_actor) > 0
    assert len(v_pub_params) == len(s_vpub) > 0
    assert len(critic_params) == len(s_critic) > 0
    assert s_actor.isdisjoint(s_vpub)
    assert s_actor.isdisjoint(s_critic)
    assert s_vpub.isdisjoint(s_critic)
    assert (s_actor | s_vpub | s_critic) == s_all

    # Verify exact semantic assignment
    assert s_actor == set(model.actor_backbone_parameters() + model.belief_parameters())
    assert s_vpub == set(model.v_pub_parameters())
    assert s_critic == set(model.oracle_critic_parameters())

    # Verify AMP / GradScaler policy
    if device == "cpu":
        assert trainer.amp_enabled is False
        assert trainer.scaler_enabled is False
    else:
        assert trainer.amp_enabled is True
        if torch.cuda.is_bf16_supported():
            assert trainer.amp_torch_dtype == torch.bfloat16
            assert trainer.scaler_enabled is False
        trainer_fp16 = CSRVariableLengthPPOTrainer(
            DanKSv4Net(_compact_model_config(), deploy_only=False),
            config=PPOConfig(use_amp=True, amp_dtype="float16"),
            device=device,
        )
        assert trainer_fp16.amp_torch_dtype == torch.float16
        assert trainer_fp16.scaler_enabled is True

    # Must refuse deploy_only=True model immediately
    deploy_model = DanKSv4Net(_compact_model_config(), deploy_only=True)
    with pytest.raises(ValueError, match="deploy_only=False"):
        CSRVariableLengthPPOTrainer(deploy_model, config=cfg, device=device)

    # Must refuse a corrupted model where oracle_critic shares a Parameter with state_encoder
    corrupted = DanKSv4Net(_compact_model_config(), deploy_only=False)
    corrupted.oracle_critic.out.bias = corrupted.policy_head.out.bias  # type: ignore[union-attr]
    with pytest.raises(AssertionError):
        CSRVariableLengthPPOTrainer(corrupted, config=cfg, device=device)


# ===========================================================================
# Test 2: Critic-Only Warmup + Bit-Identical Actor + Unfreeze + LR Linear Ramp
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_2_critic_only_warmup_bit_identical_actor_and_lr_ramp(device: str) -> None:
    torch.manual_seed(2025)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        actor_lr=3e-4,
        v_pub_lr=5e-4,
        critic_lr=2e-3,
        weight_decay=1e-2,  # deliberately large weight decay to prove ZERO decay drift on frozen actor!
        ppo_epochs=4,
        critic_warmup_updates=5,
        critic_warmup_min_updates=2,
        critic_warmup_target_ev=0.45,
        actor_lr_warmup_updates=5,
        use_amp=(device == "cuda"),
        amp_dtype="bfloat16",
        minibatch_seed=11,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)
    assert trainer.in_critic_warmup is True
    assert trainer.actor_unfrozen_step is None

    actor_belief_params = model.actor_backbone_parameters() + model.belief_parameters()
    critic_params = model.oracle_critic_parameters()
    v_pub_params = model.v_pub_parameters()
    actor_before = _snapshot_params(actor_belief_params)
    critic_before = _snapshot_params(critic_params)
    v_pub_before = _snapshot_params(v_pub_params)

    probe = _make_probe_batch(seed=202)
    warmup_evs: list[float] = []
    warmup_updates_run = 0

    # Run until warmup exits automatically (must exit early via EV >= 0.45 once step >= 2, or by step 5).
    for step_idx in range(6):
        buf = _build_synthetic_buffer(
            model,
            device,
            num_episodes=12,
            steps_per_seat=4,
            seed=100 + step_idx,
            learnable_value_signal=True,
        )
        res = trainer.update(buf, probe_batch=probe)
        assert res.is_finite is True
        assert res.in_critic_warmup is True
        warmup_updates_run += 1
        warmup_evs.append(res.oracle_ev)

        # CRITICAL INVARIANT: EVERY actor_backbone & belief_head tensor MUST stay BIT-IDENTICAL!
        assert _all_params_equal(actor_before, actor_belief_params), (
            f"actor_backbone/belief_head drifted during warmup update {warmup_updates_run}!"
        )
        assert all(p.grad is None for p in actor_belief_params)
        assert len(trainer.actor_optimizer.state) == 0
        assert res.policy_loss == 0.0
        assert res.belief_loss == 0.0
        assert res.actor_grad_norm == 0.0

        # Meanwhile oracle_critic and v_pub_head MUST have updated!
        assert _any_param_changed(critic_before, critic_params)
        assert _any_param_changed(v_pub_before, v_pub_params)
        assert res.critic_grad_norm > 0.0

        if not trainer.in_critic_warmup:
            assert res.exited_critic_warmup is True
            break

    assert trainer.in_critic_warmup is False
    assert warmup_updates_run >= cfg.critic_warmup_min_updates
    assert warmup_updates_run <= cfg.critic_warmup_updates
    assert trainer.actor_unfrozen_step == warmup_updates_run
    # Oracle EV must have climbed significantly on the learnable value signal
    assert max(warmup_evs) >= cfg.critic_warmup_target_ev, f"warmup_evs={warmup_evs}"
    assert warmup_evs[-1] > 0.3

    # Verify Actor LR linear ramp across actor_lr_warmup_updates=5 unfrozen updates + plateau at 1.0x!
    expected_factors = [0.2, 0.4, 0.6, 0.8, 1.0, 1.0]
    for i, factor in enumerate(expected_factors):
        buf = _build_synthetic_buffer(
            model,
            device,
            num_episodes=6,
            steps_per_seat=4,
            seed=500 + i,
            learnable_value_signal=True,
        )
        res = trainer.update(buf, probe_batch=probe)
        assert res.is_finite is True
        assert res.in_critic_warmup is False
        assert math.isclose(res.actor_lr, cfg.actor_lr * factor, rel_tol=1e-6, abs_tol=1e-12), (
            f"step {i + 1}: expected actor_lr={cfg.actor_lr * factor}, got {res.actor_lr}"
        )
        assert math.isclose(trainer.current_actor_lr, cfg.actor_lr * factor, rel_tol=1e-6)
        # Critic and V_pub keep full base LR throughout!
        assert math.isclose(res.critic_lr, cfg.critic_lr, rel_tol=1e-6)
        assert math.isclose(res.v_pub_lr, cfg.v_pub_lr, rel_tol=1e-6)

    # Actor & belief weights MUST have changed once unfrozen!
    assert _any_param_changed(actor_before, actor_belief_params)

    # Also verify max-step warmup exit when target EV is unreachable.
    model2 = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg2 = PPOConfig(
        critic_warmup_updates=3,
        critic_warmup_min_updates=1,
        critic_warmup_target_ev=0.999999,
        ppo_epochs=1,
        use_amp=False,
    )
    trainer2 = CSRVariableLengthPPOTrainer(model2, config=cfg2, device=device)
    for k in range(3):
        buf = _build_synthetic_buffer(
            model2, device, num_episodes=4, steps_per_seat=3, seed=700 + k, learnable_value_signal=False
        )
        r = trainer2.update(buf)
        assert r.in_critic_warmup is True
        if k < 2:
            assert trainer2.in_critic_warmup is True
        else:
            assert trainer2.in_critic_warmup is False
            assert r.exited_critic_warmup is True
            assert trainer2.actor_unfrozen_step == 3


# ===========================================================================
# Test 3: Strict V_pub Domain Isolation (partner_mode == 0 ONLY)
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_3_strict_v_pub_domain_isolation(device: str) -> None:
    torch.manual_seed(303)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        critic_warmup_updates=0,  # unfrozen immediately
        actor_lr_warmup_updates=0,
        weight_decay=1e-2,  # strong weight decay to prove ZERO decay on unstepped V_pub!
        ppo_epochs=2,
        v_pub_coef=0.5,
        detach_v_pub=True,
        use_amp=(device == "cuda"),
        amp_dtype="bfloat16",
        minibatch_seed=33,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    v_pub_params = model.v_pub_parameters()
    v_pub_before = _snapshot_params(v_pub_params)
    critic_before = _snapshot_params(model.oracle_critic_parameters())
    actor_before = _snapshot_params(model.actor_backbone_parameters())

    # Part A: Self-play ONLY batch (partner_mode == 1) -> ZERO V_pub grad, BIT-IDENTICAL V_pub!
    buf_selfplay = _build_synthetic_buffer(
        model,
        device,
        num_episodes=6,
        steps_per_seat=4,
        partner_modes=[PARTNER_MODE_SELFPLAY],
        seed=301,
    )
    assert int((buf_selfplay.partner_mode == PARTNER_MODE_WILD).sum()) == 0

    res_sp = trainer.update(buf_selfplay)
    assert res_sp.is_finite is True
    assert res_sp.num_wild_steps == 0
    assert res_sp.v_pub_loss == 0.0
    assert res_sp.v_pub_ev == 0.0
    assert res_sp.v_pub_grad_norm == 0.0
    assert all(p.grad is None for p in v_pub_params), "V_pub must have grad is None on partner_mode==1!"
    assert _all_params_equal(v_pub_before, v_pub_params), "V_pub weights drifted on partner_mode==1!"
    assert len(trainer.v_pub_optimizer.state) == 0
    # Actor and OracleCritic still train normally on self-play batch!
    assert _any_param_changed(critic_before, model.oracle_critic_parameters())
    assert _any_param_changed(actor_before, model.actor_backbone_parameters())

    # Part B: Wild-partner batch (partner_mode == 0) -> V_pub updates, state_encoder gets ZERO grad from V_pub!
    # Proof 1: Compare identical cloned models with v_pub_coef=0.5 vs 0.0 vs 500.0 on the exact same wild batch.
    model_a = DanKSv4Net(_compact_model_config(), deploy_only=False)
    model_b = copy.deepcopy(model_a)
    model_c = copy.deepcopy(model_a)

    def _make_wild_cfg(v_pub_coef: float) -> PPOConfig:
        return PPOConfig(
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=2,
            v_pub_coef=v_pub_coef,
            detach_v_pub=True,
            use_amp=False,
            shuffle_minibatches=False,
        )

    tr_a = CSRVariableLengthPPOTrainer(model_a, config=_make_wild_cfg(0.5), device=device)
    tr_b = CSRVariableLengthPPOTrainer(model_b, config=_make_wild_cfg(0.0), device=device)
    tr_c = CSRVariableLengthPPOTrainer(model_c, config=_make_wild_cfg(500.0), device=device)

    buf_wild = _build_synthetic_buffer(
        model_a,
        device,
        num_episodes=8,
        steps_per_seat=4,
        partner_modes=[PARTNER_MODE_WILD],
        seed=302,
    )
    assert int((buf_wild.partner_mode == PARTNER_MODE_WILD).sum()) == len(buf_wild)

    v_pub_a_before = _snapshot_params(model_a.v_pub_parameters())
    prev_threads = torch.get_num_threads()
    if device == "cpu":
        # Eliminate OpenMP multi-thread reduction jitter so CPU equality is bit-exact (0.0 diff).
        torch.set_num_threads(1)
    try:
        res_a = tr_a.update(buf_wild)
        res_b = tr_b.update(buf_wild)
        res_c = tr_c.update(buf_wild)
    finally:
        if device == "cpu":
            torch.set_num_threads(prev_threads)

    assert res_a.is_finite is True and res_b.is_finite is True and res_c.is_finite is True
    assert res_a.v_pub_loss > 0.0
    assert res_a.v_pub_grad_norm > 0.0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model_a.v_pub_parameters())
    assert _any_param_changed(v_pub_a_before, model_a.v_pub_parameters())

    # state_encoder weights & grads must be invariant to v_pub_coef (0.0 vs 0.5 vs 500.0):
    # bit-identical on CPU, <= 1e-6 (1-ULP CUDA index_add_/cuDNN GRU reduction order) on CUDA.
    for pa, pb, pc in zip(
        model_a.state_encoder.parameters(),
        model_b.state_encoder.parameters(),
        model_c.state_encoder.parameters(),
    ):
        assert pa.grad is not None and pb.grad is not None and pc.grad is not None
        if device == "cpu":
            assert torch.equal(pa.detach(), pb.detach()), (
                "detach_v_pub=True leaked V_pub gradient into state_encoder!"
            )
            assert torch.equal(pa.detach(), pc.detach()), (
                "detach_v_pub=True leaked 500x V_pub gradient into state_encoder!"
            )
            assert torch.equal(pa.grad, pb.grad)
            assert torch.equal(pa.grad, pc.grad)
        else:
            assert torch.allclose(pa.detach(), pb.detach(), atol=1e-6, rtol=1e-6)
            assert torch.allclose(pa.detach(), pc.detach(), atol=1e-6, rtol=1e-6)
            assert torch.allclose(pa.grad, pb.grad, atol=1e-6, rtol=1e-6)
            assert torch.allclose(pa.grad, pc.grad, atol=1e-6, rtol=1e-6)

    # Proof 2: On all-singleton batch with belief_coef=0.0, detach_v_pub=True leaves state_encoder.grad is None,
    # while detach_v_pub=False produces non-None state_encoder gradients from V_pub!
    model_det = DanKSv4Net(_compact_model_config(), deploy_only=False)
    model_att = copy.deepcopy(model_det)
    tr_det = CSRVariableLengthPPOTrainer(
        model_det,
        config=PPOConfig(
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=1,
            belief_coef=0.0,
            v_pub_coef=0.5,
            detach_v_pub=True,
            use_amp=False,
        ),
        device=device,
    )
    tr_att = CSRVariableLengthPPOTrainer(
        model_att,
        config=PPOConfig(
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=1,
            belief_coef=0.0,
            v_pub_coef=0.5,
            detach_v_pub=False,
            use_amp=False,
        ),
        device=device,
    )
    buf_single_wild = _build_synthetic_buffer(
        model_det,
        device,
        num_episodes=4,
        steps_per_seat=4,
        partner_modes=[PARTNER_MODE_WILD],
        lengths_pattern=[1],
        seed=303,
    )
    se_det_before = _snapshot_params(list(model_det.state_encoder.parameters()))
    se_att_before = _snapshot_params(list(model_att.state_encoder.parameters()))

    tr_det.update(buf_single_wild)
    tr_att.update(buf_single_wild)

    assert all(p.grad is None for p in model_det.state_encoder.parameters())
    assert _all_params_equal(se_det_before, list(model_det.state_encoder.parameters()))
    assert any(p.grad is not None for p in model_att.state_encoder.parameters())
    assert _any_param_changed(se_att_before, list(model_att.state_encoder.parameters()))


# ===========================================================================
# Test 4: All-Singleton (N_t == 1) Minibatch Safety
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_4_all_singleton_minibatch_zero_nan_exact_zero_policy_entropy(device: str) -> None:
    torch.manual_seed(404)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        critic_warmup_updates=0,  # unfrozen
        actor_lr_warmup_updates=0,
        ppo_epochs=3,
        ent_coef=0.01,
        belief_coef=0.15,
        v_pub_coef=0.5,
        critic_coef=1.0,
        use_amp=(device == "cuda"),
        amp_dtype="bfloat16",
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    buf = _build_synthetic_buffer(
        model,
        device,
        num_episodes=6,
        steps_per_seat=5,
        lengths_pattern=[1],  # EVERY step has N_t == 1!
        seed=404,
    )
    assert buf.decision_mask is not None and int(buf.decision_mask.sum()) == 0

    critic_before = _snapshot_params(model.oracle_critic_parameters())
    belief_before = _snapshot_params(model.belief_parameters())
    v_pub_before = _snapshot_params(model.v_pub_parameters())
    policy_head_before = _snapshot_params(list(model.policy_head.parameters()))

    res = trainer.update(buf)
    assert res.is_finite is True
    assert res.num_decision_steps == 0
    assert res.policy_loss == 0.0
    assert res.norm_entropy == 0.0
    assert res.raw_entropy == 0.0
    assert res.approx_kl == 0.0
    assert res.clip_frac == 0.0

    # Critic, BeliefHead, and V_pub must still produce finite non-zero updates!
    assert math.isfinite(res.critic_loss) and res.critic_loss > 0.0
    assert math.isfinite(res.belief_loss) and res.belief_loss > 0.0
    assert math.isfinite(res.v_pub_loss) and res.v_pub_loss > 0.0
    assert math.isfinite(res.oracle_ev)
    assert math.isfinite(res.v_pub_ev)
    assert _any_param_changed(critic_before, model.oracle_critic_parameters())
    assert _any_param_changed(belief_before, model.belief_parameters())
    assert _any_param_changed(v_pub_before, model.v_pub_parameters())

    # PolicyHead receives zero gradients on N_t == 1 and stays bit-identical!
    assert all(p.grad is None for p in model.policy_head.parameters())
    assert _all_params_equal(policy_head_before, list(model.policy_head.parameters()))

    # All model weights strictly finite, Watchdog did not falsely trigger entropy collapse!
    assert all(torch.isfinite(p).all() for p in model.parameters())
    assert res.watchdog_decision.action in ("continue", "warn")
    assert "norm_entropy_collapse" not in res.watchdog_decision.triggers
    assert "norm_entropy_collapse_warn" not in res.watchdog_decision.triggers


# ===========================================================================
# Test 5: Non-Finite (NaN) Loss & Grad Guard -> Zero Weight Corruption + Halt
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("inject_mode", ["returns_nan", "state_feats_nan", "grad_hook_nan"])
def test_5_non_finite_guard_skips_all_steps_and_halts(device: str, inject_mode: str) -> None:
    torch.manual_seed(505)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=2,
        max_steps_per_minibatch=8,  # force multiple minibatches to test atomic protection!
        use_amp=(device == "cuda"),
        amp_dtype="float16" if device == "cuda" else "bfloat16",
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    buf = _build_synthetic_buffer(model, device, num_episodes=6, steps_per_seat=4, seed=505)
    all_params = list(model.parameters())
    weights_before = _snapshot_params(all_params)
    step_before = trainer.update_step

    hook_handle = None
    try:
        if inject_mode == "returns_nan":
            assert buf.returns is not None
            buf.returns[-1] = np.nan
        elif inject_mode == "state_feats_nan":
            assert buf.state_feats is not None
            buf.state_feats[-1, 0] = np.nan
        elif inject_mode == "grad_hook_nan":
            # Inject NaN into oracle_critic gradient during backward on finite buffer/losses!
            def _poison_grad(grad: torch.Tensor) -> torch.Tensor:
                out = grad.clone()
                out.view(-1)[0] = float("nan")
                return out

            assert model.oracle_critic is not None
            hook_handle = model.oracle_critic.out.weight.register_hook(_poison_grad)

        res = trainer.update(buf)
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    assert res.is_finite is False
    assert res.watchdog_decision.action == "halt"
    assert any(t.startswith("non_finite_") for t in res.watchdog_decision.triggers), (
        f"Expected non_finite_* trigger, got {res.watchdog_decision.triggers}"
    )
    assert trainer.update_step == step_before

    # CRITICAL INVARIANT: 100% of ALL model weights (actor, v_pub, belief, oracle_critic) MUST be bit-identical!
    assert _all_params_equal(weights_before, all_params), (
        f"Weight corruption occurred under inject_mode={inject_mode}!"
    )
    # Zero poisoned gradients left attached to any parameter!
    assert all(p.grad is None for p in all_params)


# ===========================================================================
# Test 6: Probe Action-Change-Rate & Automatic Rollback Integration
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_6_probe_action_change_rate_and_auto_rollback(device: str, tmp_path: Path) -> None:
    torch.manual_seed(606)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    ckpt_mgr = AtomicCheckpointManager(
        local_dir=tmp_path / "local_ckpt",
        remote_dir=tmp_path / "remote_ckpt",
        min_delta=0.0,
    )
    wd = TrainingWatchdog(
        WatchdogConfig(
            max_wr_drawdown=0.06,
            wr_drawdown_patience=2,
            max_rollbacks=2,
            rollback_lr_factor=0.5,
            min_change_rate=0.0,  # isolate drawdown rollback from synthetic lock
            max_change_rate=1.0,
            critic_warmup_updates=0,
        )
    )
    cfg = PPOConfig(
        actor_lr=4e-4,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=2,
        use_amp=False,
    )
    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=cfg,
        device=device,
        watchdog=wd,
        checkpoint_manager=ckpt_mgr,
    )

    probe = _make_probe_batch(lengths=[10, 20, 15, 30, 8, 12], seed=606)

    # First eval establishes baseline probe argmax & saves best_model.pt at eval_wr=0.62
    d0 = trainer.on_eval(0.62, {"avg_grade": 1.35}, probe_batch=probe)
    assert d0.action == "continue"
    assert d0.metrics["saved_best"] is True
    assert ckpt_mgr.best_path.is_file()
    assert ckpt_mgr.best_score == pytest.approx(0.62)

    best_weights_snapshot = _snapshot_params(list(model.parameters()))
    probe_argmax_0 = list(trainer.last_probe_argmax or [])
    assert len(probe_argmax_0) == 6

    # Run a genuine update that mutates weights and shifts probe argmax
    buf = _build_synthetic_buffer(model, device, num_episodes=6, steps_per_seat=4, seed=607)
    res_u = trainer.update(buf, probe_batch=probe)
    assert res_u.is_finite is True
    assert res_u.action_change_rate is not None
    expected_acr = compute_action_change_rate(probe_argmax_0, trainer.evaluate_probe_argmax(probe))
    assert res_u.action_change_rate == pytest.approx(expected_acr)
    assert _any_param_changed(best_weights_snapshot, list(model.parameters()))

    # Perturb weights further to simulate degraded policy collapse
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1)
    assert _any_param_changed(best_weights_snapshot, list(model.parameters()))
    lr_before_rollback = trainer.current_actor_lr
    assert math.isclose(lr_before_rollback, 4e-4, rel_tol=1e-6)

    # Drawdown eval #1 (0.62 - 0.54 = 0.08 >= 0.06, patience=2) -> "warn", best_model.pt untouched!
    d1 = trainer.on_eval(0.54, {"avg_grade": 0.80}, probe_batch=probe)
    assert d1.action == "warn"
    assert "eval_wr_drawdown_warn" in d1.triggers
    assert d1.metrics["saved_best"] is False
    assert ckpt_mgr.best_score == pytest.approx(0.62)

    # Drawdown eval #2 (0.62 - 0.52 = 0.10 >= 0.06, hits patience=2) -> automatic rollback + LR * 0.5!
    d2 = trainer.on_eval(0.52, {"avg_grade": 0.70}, probe_batch=probe)
    assert d2.action == "rollback_and_reduce_lr"
    assert "eval_wr_drawdown" in d2.triggers
    assert d2.metrics["rolled_back"] is True
    assert d2.metrics["saved_best"] is False

    # Verify EVERY model parameter is restored BIT-IDENTICAL to best_model.pt!
    assert _all_params_equal(best_weights_snapshot, list(model.parameters()))
    # Verify actor_optimizer LR scaled by 0.5 and optimizer momentum cleared!
    assert math.isclose(trainer.current_actor_lr, lr_before_rollback * 0.5, rel_tol=1e-6)
    assert len(trainer.actor_optimizer.state) == 0
    assert len(trainer.v_pub_optimizer.state) == 0
    assert len(trainer.critic_optimizer.state) == 0
    # Verify probe baseline reset cleanly after rollback
    assert trainer.last_probe_argmax is None

    # Verify reduced Actor LR persists on the next PPO update (NOT clobbered back to 4e-4!)
    buf_after = _build_synthetic_buffer(model, device, num_episodes=4, steps_per_seat=3, seed=608)
    res_after = trainer.update(buf_after, probe_batch=probe)
    assert res_after.is_finite is True
    assert math.isclose(res_after.actor_lr, 2e-4, rel_tol=1e-6)
    assert math.isclose(trainer.current_actor_lr, 2e-4, rel_tol=1e-6)
    # First probe after rollback establishes fresh baseline cleanly (None -> no false spike)
    assert res_after.action_change_rate is None
    assert trainer.last_probe_argmax is not None


# ===========================================================================
# Test 7: End-to-End Mini Smoke (CPU + CUDA AMP bf16 & fp16) + Save/Resume
# ===========================================================================


def _smoke_modes() -> list[tuple[str, bool, str]]:
    modes: list[tuple[str, bool, str]] = [("cpu", False, "bfloat16")]
    if torch.cuda.is_available():
        modes.append(("cuda", True, "bfloat16"))
        modes.append(("cuda", True, "float16"))
    return modes


@pytest.mark.parametrize("device,use_amp,amp_dtype", _smoke_modes())
def test_7_end_to_end_smoke_amp_and_checkpoint_resume(
    device: str,
    use_amp: bool,
    amp_dtype: str,
    tmp_path: Path,
) -> None:
    torch.manual_seed(707)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False)

    ckpt_dir = tmp_path / f"ckpt_{device}_{amp_dtype}"
    ckpt_mgr = AtomicCheckpointManager(local_dir=ckpt_dir)
    ppo_cfg = PPOConfig(
        actor_lr=3e-4,
        v_pub_lr=3e-4,
        critic_lr=1e-3,
        ppo_epochs=2,
        gamma=1.0,
        gae_lambda=0.95,
        max_action_tokens=256,
        max_steps_per_minibatch=32,
        critic_warmup_updates=2,
        critic_warmup_min_updates=2,
        critic_warmup_target_ev=0.45,
        actor_lr_warmup_updates=3,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        detach_v_pub=True,
        minibatch_seed=77,
    )
    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=ppo_cfg,
        device=device,
        checkpoint_manager=ckpt_mgr,
    )
    if device == "cuda" and amp_dtype == "float16":
        assert trainer.scaler_enabled is True
    else:
        assert trainer.scaler_enabled is False

    probe = _make_probe_batch(lengths=[2, 9, 15, 4, 24, 6], seed=707)
    results: list[UpdateResult] = []

    # 4 PPO updates spanning critic warmup (updates 1-2) -> unfrozen (updates 3-4)
    for upd_idx in range(4):
        buf = _build_synthetic_buffer(
            model,
            device,
            num_episodes=8,
            steps_per_seat=5,
            lengths_pattern=[1, 4, 15, 2, 32, 1, 9, 18],
            seed=800 + upd_idx,
            learnable_value_signal=True,
            compute_gae=False,  # let trainer invoke compute_per_seat_gae(gamma=1.0) or do explicitly below
        )
        # Explicit compute_per_seat_gae(gamma=1.0) on even updates, automatic inside update() on odd updates
        if upd_idx % 2 == 0:
            buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=True)

        res = trainer.update(buf, probe_batch=probe)
        results.append(res)
        assert res.is_finite is True
        assert math.isfinite(res.critic_loss)
        assert math.isfinite(res.oracle_ev)
        assert math.isfinite(res.v_pub_ev)
        assert all(torch.isfinite(p).all() for p in model.parameters())

    # Updates 1 & 2 ran in critic warmup; updates 3 & 4 ran unfrozen with Actor LR linear ramp (1/3, 2/3)
    assert results[0].in_critic_warmup is True
    assert results[1].in_critic_warmup is True
    assert results[1].exited_critic_warmup is True
    assert results[2].in_critic_warmup is False
    assert results[3].in_critic_warmup is False
    assert trainer.update_step == 4
    assert trainer.actor_unfrozen_step == 2
    assert trainer.actor_updates_since_unfreeze == 2
    assert math.isclose(results[2].actor_lr, ppo_cfg.actor_lr * (1.0 / 3.0), rel_tol=1e-6)
    assert math.isclose(results[3].actor_lr, ppo_cfg.actor_lr * (2.0 / 3.0), rel_tol=1e-6)

    # Save eval best + latest full resumable checkpoint
    eval_dec = trainer.on_eval(0.58, {"avg_grade": 1.15}, probe_batch=probe)
    assert eval_dec.metrics["saved_best"] is True
    saved_path = trainer.save_latest(extra_state={"episode_counter": 32})
    assert saved_path.is_file()

    # Construct brand-new model + trainer and resume completely from AtomicCheckpointManager
    model_resumed = DanKSv4Net(model_cfg, deploy_only=False)
    ckpt_mgr_resumed = AtomicCheckpointManager(local_dir=ckpt_dir)
    trainer_resumed = CSRVariableLengthPPOTrainer(
        model_resumed,
        config=PPOConfig.from_dict(ppo_cfg.to_dict()),
        device=device,
        checkpoint_manager=ckpt_mgr_resumed,
    )
    resume_info = trainer_resumed.load_latest(restore_rng=True)
    assert resume_info["step"] == 4
    assert resume_info["user_extra_state"] == {"episode_counter": 32}

    # Verify bit-identical weights and exact trainer/watchdog/optimizer/scaler state restoration
    for (k1, v1), (k2, v2) in zip(
        model.state_dict().items(), model_resumed.state_dict().items()
    ):
        assert k1 == k2
        assert torch.equal(v1, v2), f"Resumed tensor mismatch on {k1}"

    assert trainer_resumed.update_step == trainer.update_step == 4
    assert trainer_resumed.in_critic_warmup == trainer.in_critic_warmup is False
    assert trainer_resumed.actor_unfrozen_step == trainer.actor_unfrozen_step == 2
    assert trainer_resumed.actor_updates_since_unfreeze == trainer.actor_updates_since_unfreeze == 2
    assert math.isclose(trainer_resumed.current_actor_lr, trainer.current_actor_lr, rel_tol=1e-9)
    assert math.isclose(trainer_resumed.current_v_pub_lr, trainer.current_v_pub_lr, rel_tol=1e-9)
    assert math.isclose(trainer_resumed.current_critic_lr, trainer.current_critic_lr, rel_tol=1e-9)
    assert trainer_resumed.last_probe_argmax == trainer.last_probe_argmax
    assert trainer_resumed._last_probe_step == trainer._last_probe_step == 4
    assert trainer_resumed.watchdog.state_dict() == trainer.watchdog.state_dict()
    assert trainer_resumed.scaler.state_dict() == trainer.scaler.state_dict()
    assert len(trainer_resumed.actor_optimizer.state) == len(trainer.actor_optimizer.state)
    assert len(trainer_resumed.v_pub_optimizer.state) == len(trainer.v_pub_optimizer.state)
    assert len(trainer_resumed.critic_optimizer.state) == len(trainer.critic_optimizer.state)

    # [HIGH #1] Verify AdamW state["step"] device matches fused/capturable contract while moments stay on param.device!
    def _assert_opt_state_devices(tr: CSRVariableLengthPPOTrainer) -> None:
        for opt in (tr.actor_optimizer, tr.v_pub_optimizer, tr.critic_optimizer):
            assert len(opt.state) > 0
            for group in opt.param_groups:
                expect_param_dev = bool(group.get("fused", False)) or bool(
                    group.get("capturable", False)
                )
                for p in group["params"]:
                    p_state = opt.state.get(p)
                    if not isinstance(p_state, dict):
                        continue
                    if expect_param_dev:
                        assert p_state["step"].device == p.device, (
                            f"Expected fused/capturable AdamW step tensor on {p.device}, "
                            f"got {p_state['step'].device}"
                        )
                    else:
                        assert p_state["step"].device.type == "cpu", (
                            f"Expected non-fused AdamW step tensor on CPU after load_latest(), "
                            f"got {p_state['step'].device}"
                        )
                    assert p_state["exp_avg"].device == p.device
                    assert p_state["exp_avg_sq"].device == p.device

    _assert_opt_state_devices(trainer_resumed)

    # Verify load_state_dict() defensively normalizes poisoned step tensors back to the required device
    # (for fused=True on CUDA: CPU-poisoned -> CUDA; for use_fused_adamw=False on CUDA: CUDA-poisoned -> CPU).
    if device == "cuda":
        if trainer_resumed.fused_adamw_enabled:
            cpu_poisoned_sd = copy.deepcopy(trainer_resumed.state_dict())
            for opt_key in ("actor_optimizer", "v_pub_optimizer", "critic_optimizer"):
                for entry in cpu_poisoned_sd[opt_key]["state"].values():
                    if isinstance(entry.get("step"), torch.Tensor):
                        entry["step"] = entry["step"].to("cpu")
            trainer_resumed.load_state_dict(cpu_poisoned_sd)
            _assert_opt_state_devices(trainer_resumed)

            # Also verify non-fused CUDA trainer strictly normalizes CUDA-poisoned step back to CPU!
            non_fused_cfg = PPOConfig.from_dict(
                {**ppo_cfg.to_dict(), "use_fused_adamw": False}
            )
            tr_non_fused = CSRVariableLengthPPOTrainer(
                DanKSv4Net(model_cfg, deploy_only=False),
                config=non_fused_cfg,
                device="cuda",
            )
            assert tr_non_fused.fused_adamw_enabled is False
            cuda_poisoned_sd = copy.deepcopy(trainer_resumed.state_dict())
            for opt_key in ("actor_optimizer", "v_pub_optimizer", "critic_optimizer"):
                for entry in cuda_poisoned_sd[opt_key]["state"].values():
                    if isinstance(entry.get("step"), torch.Tensor):
                        entry["step"] = entry["step"].to("cuda")
            tr_non_fused.load_state_dict(cuda_poisoned_sd)
            _assert_opt_state_devices(tr_non_fused)
        else:
            cuda_poisoned_sd = copy.deepcopy(trainer_resumed.state_dict())
            for opt_key in ("actor_optimizer", "v_pub_optimizer", "critic_optimizer"):
                for entry in cuda_poisoned_sd[opt_key]["state"].values():
                    if isinstance(entry.get("step"), torch.Tensor):
                        entry["step"] = entry["step"].to("cuda")
            trainer_resumed.load_state_dict(cuda_poisoned_sd)
            _assert_opt_state_devices(trainer_resumed)

    # Continue training seamlessly on resumed trainer (step 5 completes Actor LR ramp -> 1.0x)
    buf_next = _build_synthetic_buffer(
        model_resumed, device, num_episodes=8, steps_per_seat=4, seed=999
    )
    res_next = trainer_resumed.update(buf_next, probe_batch=probe)
    assert res_next.is_finite is True
    assert trainer_resumed.update_step == 5
    assert math.isclose(res_next.actor_lr, ppo_cfg.actor_lr * 1.0, rel_tol=1e-6)
    _assert_opt_state_devices(trainer_resumed)


# ===========================================================================
# Test 8: Early KL Stop & Exact Singleton Masking Invariance
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_8_early_kl_stop_and_empty_buffer_guard(device: str) -> None:
    torch.manual_seed(808)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        actor_lr=5e-3,  # high LR + tiny target_kl forces deterministic early epoch stop
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=6,
        target_kl=1e-6,
        use_amp=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    # Empty buffer must raise ValueError cleanly
    empty_buf = CSRRolloutBuffer()
    with pytest.raises(ValueError, match="empty"):
        trainer.update(empty_buf)

    # Tiny target_kl must trigger decoupled Actor KL stop before ppo_epochs=6,
    # while Critic & V_pub STILL complete all ppo_epochs=6!
    buf = _build_synthetic_buffer(
        model, device, num_episodes=6, steps_per_seat=4, lengths_pattern=[4, 8, 12], seed=808
    )
    res = trainer.update(buf)
    assert res.is_finite is True
    assert res.early_stopped_kl is True
    assert res.epochs_completed == cfg.ppo_epochs
    assert 1 <= res.actor_epochs_completed < cfg.ppo_epochs
    assert res.actor_minibatches_applied < res.critic_minibatches_applied
    assert res.approx_kl > 0.0

    # Exact N_t == 1 masking invariance: appending forced singleton steps must NOT alter
    # policy_loss, norm_entropy, or policy_head gradients when belief_coef == 0!
    model_base = DanKSv4Net(_compact_model_config(), deploy_only=False)
    model_plus = copy.deepcopy(model_base)
    cfg_mask = PPOConfig(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=1,
        belief_coef=0.0,
        v_pub_coef=0.0,
        critic_coef=0.0,
        target_kl=None,
        use_amp=False,
        shuffle_minibatches=False,
    )
    tr_base = CSRVariableLengthPPOTrainer(model_base, config=cfg_mask, device=device)
    tr_plus = CSRVariableLengthPPOTrainer(model_plus, config=cfg_mask, device=device)

    buf_base = _build_synthetic_buffer(
        model_base, device, num_episodes=4, steps_per_seat=3, lengths_pattern=[5, 9, 14], seed=809
    )
    # Build identical buffer + 10 extra forced singleton (N_t == 1) transitions in separate episode IDs!
    buf_plus = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
    )
    assert buf_base.flat_actions is not None and buf_base.lengths is not None
    assert buf_base.state_feats is not None and buf_base.history is not None
    assert buf_base.full_state is not None and buf_base.partner_mode is not None
    assert buf_base.episode_id is not None and buf_base.seat_id is not None
    assert buf_base.chosen_local_idx is not None and buf_base.old_logp is not None
    assert buf_base.old_value is not None and buf_base.reward is not None and buf_base.done is not None
    buf_plus.add_batch(
        flat_actions=buf_base.flat_actions,
        lengths=buf_base.lengths,
        state_feats=buf_base.state_feats,
        history=buf_base.history,
        full_state=buf_base.full_state,
        partner_mode=buf_base.partner_mode,
        episode_id=buf_base.episode_id,
        seat_id=buf_base.seat_id,
        chosen_local_idx=buf_base.chosen_local_idx,
        old_logp=buf_base.old_logp,
        old_value=buf_base.old_value,
        reward=buf_base.reward,
        done=buf_base.done,
    )
    rng = np.random.default_rng(810)
    for k in range(10):
        buf_plus.add(
            action_feats=rng.standard_normal((1, ACTION_DIM)).astype(np.float32),
            state_feats=rng.standard_normal(STATE_DIM).astype(np.float32),
            history=rng.standard_normal((HISTORY_LEN, HISTORY_DIM)).astype(np.float32),
            full_state=rng.standard_normal(FULL_STATE_DIM).astype(np.float32),
            partner_mode=PARTNER_MODE_WILD,
            episode_id=1000 + k,
            seat_id=0,
            chosen_local_idx=0,
            old_logp=0.0,
            old_value=0.0,
            reward=1.0,
            done=True,
        )
    buf_plus.finalize()
    buf_plus.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=True)

    r_base = tr_base.update(buf_base)
    r_plus = tr_plus.update(buf_plus)
    assert r_base.num_decision_steps == r_plus.num_decision_steps == len(buf_base)
    assert r_plus.num_steps == len(buf_base) + 10
    assert math.isclose(r_base.policy_loss, r_plus.policy_loss, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(r_base.norm_entropy, r_plus.norm_entropy, rel_tol=1e-5, abs_tol=1e-6)
    for pb, pp in zip(model_base.policy_head.parameters(), model_plus.policy_head.parameters()):
        assert torch.allclose(pb.detach(), pp.detach(), atol=1e-5, rtol=1e-5)


# ===========================================================================
# Test 9 [HIGH #2]: Warmup Probe, Same-Step Double-Probe & Manual Rollback
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_9_probe_warmup_same_step_and_manual_rollback_regression(
    device: str,
    tmp_path: Path,
) -> None:
    torch.manual_seed(909)
    probe = _make_probe_batch(lengths=[10, 14, 8, 12, 16, 6], seed=909)

    # (a) 3 evals with probe_batch during critic warmup -> ZERO false action_change_rate_lock!
    model_w = DanKSv4Net(_compact_model_config(), deploy_only=False)
    wd_w = TrainingWatchdog(
        WatchdogConfig(
            min_change_rate=0.01,
            action_lock_patience=2,
            max_plateau_evals=10,
            critic_warmup_updates=5,
        )
    )
    tr_w = CSRVariableLengthPPOTrainer(
        model_w,
        config=PPOConfig(critic_warmup_updates=5, critic_warmup_min_updates=5, use_amp=False),
        device=device,
        watchdog=wd_w,
    )
    assert tr_w.in_critic_warmup is True
    for wr in (0.50, 0.52, 0.54):
        dec = tr_w.on_eval(wr, {"wr": wr}, probe_batch=probe)
        assert dec.action == "continue", f"Unexpected warmup eval decision: {dec}"
        assert wd_w.action_lock_streak == 0
        assert "action_change_rate_lock" not in dec.triggers
        assert "action_change_rate_lock_warn" not in dec.triggers

    # (b) Post-warmup same-step update(probe) + on_eval(probe) -> ZERO duplicate 0.0 lock warn!
    model_s = DanKSv4Net(_compact_model_config(), deploy_only=False)
    ckpt_mgr = AtomicCheckpointManager(local_dir=tmp_path / f"ckpt_{device}")
    wd_s = TrainingWatchdog(
        WatchdogConfig(
            min_change_rate=0.005,
            action_lock_patience=1,  # strict: ANY 0.0 passed to watchdog immediately halts!
            max_change_rate=0.45,
            action_spike_patience=1,
            max_plateau_evals=10,
            critic_warmup_updates=0,
        )
    )
    tr_s = CSRVariableLengthPPOTrainer(
        model_s,
        config=PPOConfig(
            actor_lr=1e-3,
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=2,
            use_amp=False,
        ),
        device=device,
        watchdog=wd_s,
        checkpoint_manager=ckpt_mgr,
    )

    buf1 = _build_synthetic_buffer(model_s, device, num_episodes=6, steps_per_seat=4, seed=911)
    res1 = tr_s.update(buf1, probe_batch=probe)
    assert res1.is_finite is True
    assert tr_s._last_probe_step == tr_s.update_step == 1

    # Immediate same-step on_eval(probe) MUST NOT pass duplicate 0.0 into Watchdog!
    dec_same = tr_s.on_eval(0.60, {"wr": 0.60}, probe_batch=probe)
    assert dec_same.action == "continue", f"Same-step double-probe triggered false lock: {dec_same}"
    assert wd_s.action_lock_streak == 0
    assert dec_same.metrics["saved_best"] is True

    # (c) Manual rollback_to_best() clears BOTH trainer AND watchdog last_probe_argmax -> ZERO false spike!
    # Allow 1 spike warn without automatic Watchdog reset so wd_s.last_probe_argmax stays populated
    # with the diverged model's argmax right before we call manual tr_s.rollback_to_best()!
    wd_s.config.action_spike_patience = 2
    with torch.no_grad():
        model_s.policy_head.out.weight.mul_(-10.0)
        model_s.policy_head.out.bias.fill_(0.0)
    buf2 = _build_synthetic_buffer(model_s, device, num_episodes=6, steps_per_seat=4, seed=912)
    res2 = tr_s.update(buf2, probe_batch=probe)
    assert res2.is_finite is True
    assert tr_s.last_probe_argmax is not None
    assert wd_s.last_probe_argmax is not None

    rb_info = tr_s.rollback_to_best(lr_scale=0.5)
    assert rb_info["weights_restored"] is True
    assert tr_s.last_probe_argmax is None
    assert tr_s._last_probe_step is None
    assert wd_s.last_probe_argmax is None
    assert wd_s.action_spike_streak == 0
    assert wd_s.action_lock_streak == 0

    # Re-tighten spike patience to 1: next update(probe) establishes fresh baseline on restored weights
    # -> action_change_rate is None and ZERO false spike!
    wd_s.config.action_spike_patience = 1
    buf3 = _build_synthetic_buffer(model_s, device, num_episodes=6, steps_per_seat=4, seed=913)
    res3 = tr_s.update(buf3, probe_batch=probe)
    assert res3.is_finite is True
    assert res3.action_change_rate is None
    assert "action_change_rate_spike" not in res3.watchdog_decision.triggers
    assert res3.watchdog_decision.action != "rollback_and_reduce_lr"


# ===========================================================================
# Test 10 [HIGH #3]: Extreme Log-Ratio Clamp (old_logp = -200.0)
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_10_extreme_log_ratio_clamp_regression(device: str) -> None:
    torch.manual_seed(1010)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=2,
        target_kl=None,
        use_amp=(device == "cuda"),
        amp_dtype="bfloat16",
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    buf = _build_synthetic_buffer(
        model, device, num_episodes=6, steps_per_seat=4, lengths_pattern=[4, 8, 12], seed=1010
    )
    assert buf.old_logp is not None
    # Extreme off-policy log-probs: new_logp - old_logp ~ +198 (unclamped exp(+198) == +inf!)
    buf.old_logp[:] = -200.0
    buf.old_logp[0] = 200.0

    res = trainer.update(buf)
    assert res.is_finite is True
    assert math.isfinite(res.policy_loss)
    assert math.isfinite(res.approx_kl)
    assert math.isfinite(res.actor_grad_norm)
    assert res.clip_frac > 0.0
    assert all(torch.isfinite(p).all() for p in model.parameters())


# ===========================================================================
# Test 11 [HIGH #4]: Minibatch-#2 NaN, fp16 L2-Norm Overflow & Probe-NaN Order
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_11_minibatch2_nan_fp16_l2_overflow_and_probe_nan_ordering(device: str) -> None:
    # (a) FP32/BF16 Minibatch-#2 NaN grad hook: minibatch #1 succeeds, minibatch #2 aborts immediately
    #     with is_finite=False, Watchdog halt, update_step untouched, and ZERO steps on minibatch #2!
    torch.manual_seed(1111)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=2,
        max_steps_per_minibatch=4,  # guarantees >= 6 minibatches per epoch
        use_amp=False,
        amp_dtype="bfloat16",
        shuffle_minibatches=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)
    buf = _build_synthetic_buffer(model, device, num_episodes=6, steps_per_seat=4, seed=1111)

    all_params = list(model.parameters())
    initial_snapshot = _snapshot_params(all_params)
    mb_call = {"count": 0, "poisoned_at": 0}
    post_applied_snapshot: list[torch.Tensor] = []

    def _mb2_poison_hook(grad: torch.Tensor) -> torch.Tensor:
        mb_call["count"] += 1
        if mb_call["poisoned_at"] == 0 and _any_param_changed(initial_snapshot, all_params):
            mb_call["poisoned_at"] = mb_call["count"]
            post_applied_snapshot.extend(_snapshot_params(all_params))
            bad = grad.clone()
            bad.view(-1)[0] = float("nan")
            return bad
        return grad

    assert model.oracle_critic is not None
    h = model.oracle_critic.out.weight.register_hook(_mb2_poison_hook)
    try:
        res = trainer.update(buf)
    finally:
        h.remove()

    assert mb_call["poisoned_at"] >= 2
    assert mb_call["count"] == mb_call["poisoned_at"], (
        f"Expected immediate abort at poisoned minibatch #{mb_call['poisoned_at']}, ran {mb_call['count']}"
    )
    assert res.is_finite is False
    assert res.watchdog_decision.action == "halt"
    assert trainer.update_step == 0
    assert all(p.grad is None for p in all_params)
    assert len(post_applied_snapshot) == len(all_params)
    assert _all_params_equal(post_applied_snapshot, all_params)

    # (a2) Wave 5 [M3] CUDA fp16 GradScaler benign backward NaN backoff & recovery vs 8-consecutive-NaN halt!
    if device == "cuda":
        # Single transient backward NaN under fp16 GradScaler -> backs off scale & recovers cleanly!
        torch.manual_seed(1111)
        model_fp16 = DanKSv4Net(_compact_model_config(), deploy_only=False)
        cfg_fp16 = PPOConfig(
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=2,
            max_steps_per_minibatch=4,
            min_tail_steps=0,
            use_amp=True,
            amp_dtype="float16",
            shuffle_minibatches=False,
        )
        tr_fp16 = CSRVariableLengthPPOTrainer(model_fp16, config=cfg_fp16, device="cuda")
        assert tr_fp16.scaler_enabled is True
        buf_fp16 = _build_synthetic_buffer(model_fp16, "cuda", num_episodes=6, steps_per_seat=4, seed=1111)
        scale_before = float(tr_fp16.scaler.get_scale())
        injected_once = {"done": False}

        def _single_nan_hook(grad: torch.Tensor) -> torch.Tensor:
            if not injected_once["done"]:
                injected_once["done"] = True
                bad = grad.clone()
                bad.view(-1)[0] = float("nan")
                return bad
            return grad

        assert model_fp16.oracle_critic is not None
        h1 = model_fp16.oracle_critic.out.weight.register_hook(_single_nan_hook)
        try:
            res_recover = tr_fp16.update(buf_fp16)
        finally:
            h1.remove()

        assert res_recover.is_finite is True
        assert res_recover.scaler_skipped_minibatches >= 1
        assert float(tr_fp16.scaler.get_scale()) < scale_before
        assert tr_fp16.update_step == 1
        assert all(torch.isfinite(p).all() for p in model_fp16.parameters())

        # Persistent >= 8 consecutive backward NaNs under fp16 GradScaler -> MUST abort & halt!
        torch.manual_seed(1114)
        model_fp16_halt = DanKSv4Net(_compact_model_config(), deploy_only=False)
        tr_fp16_halt = CSRVariableLengthPPOTrainer(model_fp16_halt, config=cfg_fp16, device="cuda")
        buf_fp16_halt = _build_synthetic_buffer(
            model_fp16_halt, "cuda", num_episodes=8, steps_per_seat=5, seed=1114
        )
        all_p_h = list(model_fp16_halt.parameters())
        before_h = _snapshot_params(all_p_h)

        def _always_nan_hook(grad: torch.Tensor) -> torch.Tensor:
            bad = grad.clone()
            bad.view(-1)[0] = float("nan")
            return bad

        assert model_fp16_halt.oracle_critic is not None
        h_all = model_fp16_halt.oracle_critic.out.weight.register_hook(_always_nan_hook)
        try:
            res_halt = tr_fp16_halt.update(buf_fp16_halt)
        finally:
            h_all.remove()

        assert res_halt.is_finite is False
        assert res_halt.watchdog_decision.action == "halt"
        assert res_halt.scaler_skipped_minibatches == 8
        assert tr_fp16_halt.update_step == 0
        assert _all_params_equal(before_h, all_p_h)
        assert all(p.grad is None for p in all_p_h)

    # (b) CUDA fp16 GradScaler finite-element L2-norm overflow (found_inf==0 -> scale does NOT back off!)
    if device == "cuda":
        torch.manual_seed(1112)
        model_l2 = DanKSv4Net(_compact_model_config(), deploy_only=False)
        cfg_l2 = PPOConfig(
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=2,
            use_amp=True,
            amp_dtype="float16",
        )
        tr_l2 = CSRVariableLengthPPOTrainer(model_l2, config=cfg_l2, device="cuda")
        assert tr_l2.scaler_enabled is True
        buf_l2 = _build_synthetic_buffer(model_l2, "cuda", num_episodes=4, steps_per_seat=4, seed=1112)
        all_p_l2 = list(model_l2.parameters())
        before_l2 = _snapshot_params(all_p_l2)

        # Produce strictly finite gradients (1e25 -> unscaled ~1.5e20) so GradScaler sees
        # found_inf==0 (scale does NOT back off!), while float32 L2 norm sqrt(sum((1.5e20)^2))
        # overflows to +inf!
        def _finite_l2_overflow_hook(grad: torch.Tensor) -> torch.Tensor:
            return torch.full_like(grad, 1e25)

        assert model_l2.oracle_critic is not None
        h_l2 = model_l2.oracle_critic.in_proj.weight.register_hook(_finite_l2_overflow_hook)
        try:
            res_l2 = tr_l2.update(buf_l2)
        finally:
            h_l2.remove()

        assert res_l2.is_finite is False
        assert res_l2.watchdog_decision.action == "halt"
        assert tr_l2.update_step == 0
        assert _all_params_equal(before_l2, all_p_l2)
        assert all(p.grad is None for p in all_p_l2)

    # (c) Non-finite probe_batch evaluated BEFORE update_step / warmup exit / scheduler.step()!
    torch.manual_seed(1113)
    model_p = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg_p = PPOConfig(
        critic_warmup_updates=1,
        critic_warmup_min_updates=1,
        critic_warmup_target_ev=0.0,
        ppo_epochs=1,
        use_amp=False,
    )
    tr_p = CSRVariableLengthPPOTrainer(model_p, config=cfg_p, device=device)
    critic_sched = torch.optim.lr_scheduler.StepLR(tr_p.critic_optimizer, step_size=1, gamma=0.5)
    tr_p.critic_scheduler = critic_sched
    sched_epoch_before = critic_sched.last_epoch

    buf_p = _build_synthetic_buffer(model_p, device, num_episodes=4, steps_per_seat=4, seed=1113)
    bad_probe = _make_probe_batch(seed=1113)
    bad_probe["state_feats"][0, 0] = np.nan

    res_p = tr_p.update(buf_p, probe_batch=bad_probe)
    assert res_p.is_finite is False
    assert res_p.non_finite_reason == "probe_logits"
    assert res_p.watchdog_decision.action == "halt"
    assert tr_p.update_step == 0, "update_step must NOT mutate on non-finite probe!"
    assert tr_p.in_critic_warmup is True, "warmup state must NOT exit on non-finite probe!"
    assert tr_p.actor_unfrozen_step is None
    assert tr_p.last_probe_argmax is None
    assert tr_p._last_probe_step is None
    assert critic_sched.last_epoch == sched_epoch_before, "scheduler must NOT step on non-finite probe!"


# ===========================================================================
# Test 12 [MEDIUM #5]: Early Critic Warmup Exit Syncs Watchdog EV Floor
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_12_early_warmup_exit_syncs_watchdog_ev_floor(device: str) -> None:
    torch.manual_seed(1212)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    wd = TrainingWatchdog(
        WatchdogConfig(
            critic_warmup_updates=5,
            min_critic_ev=0.20,
            ev_patience=1,  # trigger immediately on first low-EV post-warmup step
            min_norm_entropy=0.0,
            max_norm_entropy=1.0,
        )
    )
    cfg = PPOConfig(
        critic_lr=2e-3,
        ppo_epochs=4,
        critic_warmup_updates=5,
        critic_warmup_min_updates=2,
        critic_warmup_target_ev=0.45,
        actor_lr_warmup_updates=2,
        use_amp=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device, watchdog=wd)
    assert wd.config.critic_warmup_updates == 5

    # Run 2 high-signal warmup updates -> early exit at step 2 (< 5)!
    for k in range(2):
        buf = _build_synthetic_buffer(
            model, device, num_episodes=12, steps_per_seat=4, seed=1200 + k, learnable_value_signal=True
        )
        r = trainer.update(buf)
        assert r.is_finite is True
        assert r.in_critic_warmup is True

    assert trainer.in_critic_warmup is False
    assert trainer.update_step == 2
    assert trainer.actor_unfrozen_step == 2
    assert wd.config.critic_warmup_updates == 2, (
        f"Expected watchdog.config.critic_warmup_updates synced to 2, got {wd.config.critic_warmup_updates}"
    )

    # Update 3 (step 3 < original 5!): feed anti-correlated returns with tiny critic LR so oracle_ev < 0.20!
    for grp in trainer.critic_optimizer.param_groups:
        grp["lr"] = 1e-8
    buf_bad_ev = _build_synthetic_buffer(
        model, device, num_episodes=12, steps_per_seat=4, seed=1299, learnable_value_signal=True
    )
    assert buf_bad_ev.returns is not None
    # Flip sign of returns so trained critic predicts -returns -> oracle_ev << 0 < 0.20!
    buf_bad_ev.returns[:] = -buf_bad_ev.returns
    r3 = trainer.update(buf_bad_ev)
    assert r3.is_finite is True
    assert r3.oracle_ev < 0.20
    assert "critic_ev_floor" in r3.watchdog_decision.triggers, (
        f"Watchdog EV floor stayed blind on step 3 after early warmup exit! decision={r3.watchdog_decision}"
    )

    # Verify state_dict() / load_state_dict() preserves synced watchdog.config.critic_warmup_updates!
    sd = trainer.state_dict()
    model2 = DanKSv4Net(_compact_model_config(), deploy_only=False)
    trainer2 = CSRVariableLengthPPOTrainer(model2, config=cfg, device=device)
    assert trainer2.watchdog.config.critic_warmup_updates == 5
    trainer2.load_state_dict(sd)
    assert trainer2.watchdog.config.critic_warmup_updates == 2


# ===========================================================================
# Test 13 [MEDIUM #6]: on_eval() Halt Must NEVER Overwrite best_model.pt
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_13_on_eval_halt_never_overwrites_best_model(device: str, tmp_path: Path) -> None:
    torch.manual_seed(1313)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    ckpt_mgr = AtomicCheckpointManager(local_dir=tmp_path / f"ckpt_halt_{device}", min_delta=0.0)
    wd = TrainingWatchdog(
        WatchdogConfig(
            max_plateau_evals=1,    # halt immediately when improvement < min_plateau_gain!
            min_plateau_gain=0.05,  # 0.61 > 0.60 (new best_score!) yet < 0.60 + 0.05 -> plateau_stall halt!
            critic_warmup_updates=0,
        )
    )
    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=PPOConfig(critic_warmup_updates=0, use_amp=False),
        device=device,
        watchdog=wd,
        checkpoint_manager=ckpt_mgr,
    )

    # Save legitimate best_model.pt at eval_wr = 0.60
    d0 = trainer.on_eval(0.60, {"wr": 0.60})
    assert d0.action == "continue"
    assert d0.metrics["saved_best"] is True
    assert ckpt_mgr.best_score == pytest.approx(0.60)
    best_bytes_before = ckpt_mgr.best_path.read_bytes()
    best_weights_before = _snapshot_params(list(model.parameters()))

    # Mutate weights and evaluate at eval_wr = 0.61 (strictly > 0.60, but triggers plateau_stall "halt"!)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.25)
    assert _any_param_changed(best_weights_before, list(model.parameters()))

    d1 = trainer.on_eval(0.61, {"wr": 0.61})
    assert d1.action == "halt"
    assert "plateau_stall" in d1.triggers
    assert d1.metrics["saved_best"] is False
    assert ckpt_mgr.best_score == pytest.approx(0.60)
    assert ckpt_mgr.best_path.read_bytes() == best_bytes_before, (
        "on_eval() overwrote best_model.pt despite Watchdog returning 'halt'!"
    )


# ===========================================================================
# Test 14: Frozen Reference-Policy KL Trust Region, Parity & Annealing
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_14_ref_kl_parity_zero_at_identity_restoring_grad_and_annealing(
    device: str,
    tmp_path: Path,
) -> None:
    # PPOConfig new field validation & serialization round-trip
    cfg_val = PPOConfig(
        ref_kl_coef=0.05,
        ref_kl_coef_end=0.01,
        ref_kl_decay_updates=100,
        logit_l2_coef=1e-3,
        critic_weight_decay=1e-2,
    )
    assert PPOConfig.from_dict(cfg_val.to_dict()) == cfg_val
    with pytest.raises(ValueError):
        PPOConfig(ref_kl_coef=-0.01)
    with pytest.raises(ValueError):
        PPOConfig(ref_kl_coef_end=-0.01)
    with pytest.raises(ValueError):
        PPOConfig(ref_kl_decay_updates=0)
    with pytest.raises(ValueError):
        PPOConfig(logit_l2_coef=-1e-4)
    with pytest.raises(ValueError):
        PPOConfig(critic_weight_decay=-1e-4)

    torch.manual_seed(1414)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False)

    # Must reject aliased ref_model=model BEFORE mutating model's requires_grad!
    with pytest.raises(ValueError, match="shares Parameter"):
        CSRVariableLengthPPOTrainer(model, config=PPOConfig(), device=device, ref_model=model)
    assert all(p.requires_grad for p in model.parameters())

    # Also reject a ref_model sharing Parameter object OR underlying tensor storage with model
    bad_ref_param = copy.deepcopy(model)
    bad_ref_param.policy_head.out.weight = model.policy_head.out.weight
    with pytest.raises(ValueError, match="shares Parameter"):
        CSRVariableLengthPPOTrainer(model, config=PPOConfig(), device=device, ref_model=bad_ref_param)

    bad_ref_storage = copy.deepcopy(model)
    bad_ref_storage.policy_head.out.weight = nn.Parameter(
        model.policy_head.out.weight.detach().view_as(model.policy_head.out.weight)
    )
    with pytest.raises(ValueError, match="shares underlying tensor storage"):
        CSRVariableLengthPPOTrainer(model, config=PPOConfig(), device=device, ref_model=bad_ref_storage)

    # Build a deploy_only=True reference model with exact identical public weights!
    ref_deploy = DanKSv4Net(model_cfg, deploy_only=True)
    ref_deploy.load_state_dict(model.deploy_state_dict(), strict=True)

    # Part A: Identity check (model == ref_model -> ref_kl == 0.0 and zero grad from ref_kl!)
    cfg_id = PPOConfig(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=1,
        ent_coef=0.0,
        belief_coef=0.0,
        v_pub_coef=0.0,
        critic_coef=0.0,
        ref_kl_coef=0.2,
        target_kl=None,
        max_steps_per_minibatch=512,
        use_amp=False,
        shuffle_minibatches=False,
    )
    tr_id = CSRVariableLengthPPOTrainer(model, config=cfg_id, device=device, ref_model=ref_deploy)
    ref_before = _snapshot_params(list(ref_deploy.parameters()))
    assert tr_id.ref_model is ref_deploy
    assert ref_deploy.training is False
    assert all(not p.requires_grad for p in ref_deploy.parameters())
    assert "ref_model" not in tr_id.state_dict()

    buf_id = _build_synthetic_buffer(
        model, device, num_episodes=6, steps_per_seat=4, lengths_pattern=[1, 4, 9, 1, 15], seed=1401
    )
    assert buf_id.advantages is not None
    buf_id.advantages[:] = 0.0  # isolate ref_kl objective cleanly!

    res_id = tr_id.update(buf_id)
    assert res_id.is_finite is True
    if device == "cpu":
        assert res_id.ref_kl == 0.0
    else:
        # cuDNN GRU training vs inference kernel can differ by 1 float32 ULP (~1e-7 -> KL ~1e-8)
        assert 0.0 <= res_id.ref_kl < 1e-6
    assert res_id.ref_kl_coef_used == pytest.approx(0.2)
    assert res_id.actor_grad_norm < 1e-5
    for p in model.policy_head.parameters():
        assert p.grad is not None
        assert float(p.grad.abs().max().item()) < 1e-6
    assert _all_params_equal(ref_before, list(ref_deploy.parameters()))
    assert ref_deploy.training is False

    # Part B: Perturbed model -> exact parity with naive per-segment KL loop + restoring gradient!
    with torch.no_grad():
        for p in model.policy_head.parameters():
            p.add_(torch.randn_like(p) * 0.5)

    # Compute exact naive per-segment forward KL D_KL(pi_theta || pi_ref) on decision steps (N_t > 1)
    mb_all = next(
        buf_id.iter_action_budget_minibatches(
            max_action_tokens=100_000, max_steps=10_000, shuffle=False, device=device
        )
    )
    with torch.no_grad():
        z_curr = model.forward_public(
            mb_all.state_feats, mb_all.history, mb_all.flat_actions, mb_all.offsets, return_belief=False
        ).flat_logits.float()
        z_ref = ref_deploy.forward_public(
            mb_all.state_feats, mb_all.history, mb_all.flat_actions, mb_all.offsets, return_belief=False
        ).flat_logits.float()
        offs = mb_all.offsets.cpu().tolist()
        naive_kls: list[float] = []
        for s_i in range(len(offs) - 1):
            a, b = offs[s_i], offs[s_i + 1]
            if b - a <= 1:
                continue
            lp_c = torch.log_softmax(z_curr[a:b], dim=0)
            lp_r = torch.log_softmax(z_ref[a:b], dim=0)
            p_c = torch.exp(lp_c)
            naive_kls.append(float((p_c * (lp_c - lp_r)).sum().item()))
        expected_ref_kl = float(np.mean(naive_kls))

    assert expected_ref_kl > 1e-3
    # Measure exact single-minibatch ref_kl reported by update() BEFORE weights move!
    tr_pert = CSRVariableLengthPPOTrainer(
        model,
        config=PPOConfig(
            actor_lr=5e-3,
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=1,
            ent_coef=0.0,
            belief_coef=0.0,
            v_pub_coef=0.0,
            critic_coef=0.0,
            ref_kl_coef=0.5,
            target_kl=None,
            max_steps_per_minibatch=512,
            use_amp=False,
            shuffle_minibatches=False,
        ),
        device=device,
        ref_model=ref_deploy,
    )
    res_p0 = tr_pert.update(buf_id)
    assert res_p0.is_finite is True
    assert math.isclose(res_p0.ref_kl, expected_ref_kl, rel_tol=1e-4, abs_tol=1e-5), (
        f"ref_kl={res_p0.ref_kl} vs naive={expected_ref_kl}"
    )
    assert res_p0.actor_grad_norm > 0.0

    # Multiple updates under pure ref_kl MUST pull pi_theta strictly closer to pi_ref!
    kl_after = res_p0.ref_kl
    for _ in range(10):
        res_k = tr_pert.update(buf_id)
        assert res_k.is_finite is True
        kl_after = res_k.ref_kl
    assert kl_after < res_p0.ref_kl * 0.5, f"ref_kl failed to shrink: {res_p0.ref_kl} -> {kl_after}"
    assert _all_params_equal(ref_before, list(ref_deploy.parameters()))
    assert ref_deploy.training is False

    # Part C: Linear annealing across warmup -> unfrozen -> save_latest/load_latest -> clamped floor!
    model_ann = DanKSv4Net(model_cfg, deploy_only=False)
    ref_full = copy.deepcopy(model_ann)  # also tests deploy_only=False ref_model!
    ckpt_mgr = AtomicCheckpointManager(local_dir=tmp_path / f"ckpt_ref_kl_{device}")
    cfg_ann = PPOConfig(
        critic_warmup_updates=1,
        critic_warmup_min_updates=1,
        critic_warmup_target_ev=0.0,
        actor_lr_warmup_updates=0,
        ppo_epochs=1,
        ref_kl_coef=0.10,
        ref_kl_coef_end=0.02,
        ref_kl_decay_updates=4,
        use_amp=(device == "cuda"),
        amp_dtype="bfloat16",
    )
    tr_ann = CSRVariableLengthPPOTrainer(
        model_ann,
        config=cfg_ann,
        device=device,
        checkpoint_manager=ckpt_mgr,
        ref_model=ref_full,
    )
    ref_full_before = _snapshot_params(list(ref_full.parameters()))
    buf_ann = _build_synthetic_buffer(model_ann, device, num_episodes=4, steps_per_seat=4, seed=1402)

    # Update 1: critic warmup -> current_ref_kl_coef == 0.0, ref_kl_coef_used == 0.0, ref_kl == 0.0
    assert tr_ann.in_critic_warmup is True
    assert tr_ann.current_ref_kl_coef == 0.0
    r_w = tr_ann.update(buf_ann)
    assert r_w.in_critic_warmup is True
    assert r_w.ref_kl_coef_used == 0.0
    assert r_w.ref_kl == 0.0
    assert tr_ann.in_critic_warmup is False

    # Unfrozen updates 1 & 2: frac=0/4 (0.10), frac=1/4 (0.08)
    assert tr_ann.current_ref_kl_coef == pytest.approx(0.10)
    r_u1 = tr_ann.update(buf_ann)
    assert r_u1.ref_kl_coef_used == pytest.approx(0.10)
    assert tr_ann.current_ref_kl_coef == pytest.approx(0.08)
    r_u2 = tr_ann.update(buf_ann)
    assert r_u2.ref_kl_coef_used == pytest.approx(0.08)
    assert tr_ann.current_ref_kl_coef == pytest.approx(0.06)

    # Save checkpoint, verify ref_model is NOT in latest_trainer_state.pt, and resume!
    tr_ann.on_eval(0.55)
    tr_ann.save_latest()
    model_ann_resumed = DanKSv4Net(model_cfg, deploy_only=False)
    tr_ann_resumed = CSRVariableLengthPPOTrainer(
        model_ann_resumed,
        config=PPOConfig.from_dict(cfg_ann.to_dict()),
        device=device,
        checkpoint_manager=AtomicCheckpointManager(local_dir=tmp_path / f"ckpt_ref_kl_{device}"),
        ref_model=ref_full,
    )
    tr_ann_resumed.load_latest()
    assert tr_ann_resumed.current_ref_kl_coef == pytest.approx(0.06)

    # Unfrozen updates 3, 4, 5, 6: 0.06 -> 0.04 -> 0.02 -> 0.02 (clamped!)
    for expected_beta in (0.06, 0.04, 0.02, 0.02):
        assert tr_ann_resumed.current_ref_kl_coef == pytest.approx(expected_beta)
        rk = tr_ann_resumed.update(buf_ann)
        assert rk.is_finite is True
        assert rk.ref_kl_coef_used == pytest.approx(expected_beta)

    # Manual rollback_to_best() must leave ref_model untouched and bit-identical!
    tr_ann_resumed.rollback_to_best(lr_scale=0.5)
    assert _all_params_equal(ref_full_before, list(ref_full.parameters()))
    assert ref_full.training is False


# ===========================================================================
# Test 15: Decision-Step Logit L2 Regularization Parity & Norm Shrinkage
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_15_logit_l2_exact_value_and_norm_shrinkage(device: str) -> None:
    torch.manual_seed(1515)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    # Amplify policy_head logits so initial logit L2 norm is substantial
    with torch.no_grad():
        model.policy_head.out.weight.mul_(50.0)
        model.policy_head.out.bias.fill_(1.5)

    cfg = PPOConfig(
        actor_lr=1e-2,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=1,
        ent_coef=0.0,
        belief_coef=0.0,
        v_pub_coef=0.0,
        critic_coef=0.0,
        logit_l2_coef=0.5,
        target_kl=None,
        max_steps_per_minibatch=512,
        use_amp=False,
        shuffle_minibatches=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    buf = _build_synthetic_buffer(
        model, device, num_episodes=6, steps_per_seat=4, lengths_pattern=[1, 5, 1, 9, 3], seed=1515
    )
    assert buf.advantages is not None
    buf.advantages[:] = 0.0  # isolate logit_l2_loss cleanly!

    # Compute exact expected shift-invariant per-step mean-centered L2 strictly over decision steps (N_t > 1)
    mb_all = next(
        buf.iter_action_budget_minibatches(
            max_action_tokens=100_000, max_steps=10_000, shuffle=False, device=device
        )
    )
    with torch.no_grad():
        z0 = model.forward_public(
            mb_all.state_feats, mb_all.history, mb_all.flat_actions, mb_all.offsets, return_belief=False
        ).flat_logits.float()
        offs = mb_all.offsets.cpu().tolist()
        step_l2s: list[float] = []
        for s_i in range(len(offs) - 1):
            a, b = offs[s_i], offs[s_i + 1]
            if b - a > 1:
                seg = z0[a:b]
                centered = seg - seg.mean()
                step_l2s.append(float(centered.pow(2).mean().item()))
        expected_l2 = 0.5 * (sum(step_l2s) / len(step_l2s))

    assert expected_l2 > 0.01
    # Verify exact shift invariance: adding +100.0 to policy_head.out.bias MUST NOT change logit_l2_loss!
    model_shifted = copy.deepcopy(model)
    with torch.no_grad():
        model_shifted.policy_head.out.bias.add_(100.0)
    tr_shifted = CSRVariableLengthPPOTrainer(model_shifted, config=cfg, device=device)

    res0 = trainer.update(buf)
    res0_shifted = tr_shifted.update(buf)
    assert res0.is_finite is True and res0_shifted.is_finite is True
    assert math.isclose(res0.logit_l2_loss, expected_l2, rel_tol=1e-5, abs_tol=1e-5), (
        f"logit_l2_loss={res0.logit_l2_loss} vs expected={expected_l2}"
    )
    assert math.isclose(res0_shifted.logit_l2_loss, expected_l2, rel_tol=1e-4, abs_tol=1e-4), (
        f"logit_l2_loss not shift-invariant: {res0_shifted.logit_l2_loss} vs {expected_l2}"
    )

    # Verify equal 1x per-step weighting between N=2 and N=200 decision steps!
    model_eq = copy.deepcopy(model)
    tr_eq = CSRVariableLengthPPOTrainer(model_eq, config=cfg, device=device)
    buf_eq = _build_synthetic_buffer(
        model_eq, device, num_episodes=2, steps_per_seat=1, lengths_pattern=[2, 200], seed=1519
    )
    assert buf_eq.advantages is not None
    buf_eq.advantages[:] = 0.0
    mb_eq = next(
        buf_eq.iter_action_budget_minibatches(
            max_action_tokens=100_000, max_steps=10_000, shuffle=False, device=device
        )
    )
    with torch.no_grad():
        z_eq = model_eq.forward_public(
            mb_eq.state_feats, mb_eq.history, mb_eq.flat_actions, mb_eq.offsets, return_belief=False
        ).flat_logits.float()
        offs_eq = mb_eq.offsets.cpu().tolist()
        per_step_eq = [
            float((z_eq[offs_eq[i] : offs_eq[i + 1]] - z_eq[offs_eq[i] : offs_eq[i + 1]].mean()).pow(2).mean().item())
            for i in range(len(offs_eq) - 1)
            if offs_eq[i + 1] - offs_eq[i] > 1
        ]
        expected_eq = 0.5 * (sum(per_step_eq) / len(per_step_eq))
    res_eq = tr_eq.update(buf_eq)
    assert math.isclose(res_eq.logit_l2_loss, expected_eq, rel_tol=1e-5, abs_tol=1e-5)

    # Subsequent updates under pure logit_l2 MUST shrink centered logit L2 variance significantly!
    last_l2 = res0.logit_l2_loss
    for _ in range(5):
        rk = trainer.update(buf)
        assert rk.is_finite is True
        last_l2 = rk.logit_l2_loss
    assert last_l2 < res0.logit_l2_loss * 0.5, f"logit_l2 failed to shrink: {res0.logit_l2_loss} -> {last_l2}"

    # All-singleton minibatch MUST yield exact 0.0 logit_l2_loss (zero 0/0 NaN!)
    buf_single = _build_synthetic_buffer(
        model, device, num_episodes=4, steps_per_seat=3, lengths_pattern=[1], seed=1516
    )
    res_s = trainer.update(buf_single)
    assert res_s.is_finite is True
    assert res_s.logit_l2_loss == 0.0


# ===========================================================================
# Test 16: Critic-Only Weight Decay Isolation
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_16_critic_weight_decay_isolation(device: str) -> None:
    torch.manual_seed(1616)
    # Default: critic_weight_decay=None inherits weight_decay
    m_def = DanKSv4Net(_compact_model_config(), deploy_only=False)
    tr_def = CSRVariableLengthPPOTrainer(
        m_def, config=PPOConfig(weight_decay=3e-4, critic_weight_decay=None), device=device
    )
    assert tr_def.actor_optimizer.param_groups[0]["weight_decay"] == pytest.approx(3e-4)
    assert tr_def.v_pub_optimizer.param_groups[0]["weight_decay"] == pytest.approx(3e-4)
    assert tr_def.critic_optimizer.param_groups[0]["weight_decay"] == pytest.approx(3e-4)

    # Explicit critic_weight_decay applies ONLY to critic_optimizer!
    m_low = DanKSv4Net(_compact_model_config(), deploy_only=False)
    m_high = copy.deepcopy(m_low)

    cfg_low = PPOConfig(
        weight_decay=1e-4,
        critic_weight_decay=0.0,
        critic_lr=1e-2,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=4,
        use_amp=False,
        shuffle_minibatches=False,
    )
    cfg_high = PPOConfig(
        weight_decay=1e-4,
        critic_weight_decay=0.5,
        critic_lr=1e-2,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=4,
        use_amp=False,
        shuffle_minibatches=False,
    )
    tr_low = CSRVariableLengthPPOTrainer(m_low, config=cfg_low, device=device)
    tr_high = CSRVariableLengthPPOTrainer(m_high, config=cfg_high, device=device)

    assert tr_high.actor_optimizer.param_groups[0]["weight_decay"] == pytest.approx(1e-4)
    assert tr_high.v_pub_optimizer.param_groups[0]["weight_decay"] == pytest.approx(1e-4)
    assert tr_high.critic_optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.5)

    buf = _build_synthetic_buffer(m_low, device, num_episodes=6, steps_per_seat=4, seed=1616)
    prev_threads = torch.get_num_threads()
    if device == "cpu":
        torch.set_num_threads(1)
    try:
        tr_low.update(buf)
        tr_high.update(buf)
    finally:
        if device == "cpu":
            torch.set_num_threads(prev_threads)

    # OracleCritic weight L2 norm MUST be strictly smaller with critic_weight_decay=0.5!
    norm_low = sum(float(p.detach().pow(2).sum().item()) for p in m_low.oracle_critic_parameters())
    norm_high = sum(float(p.detach().pow(2).sum().item()) for p in m_high.oracle_critic_parameters())
    assert norm_high < norm_low * 0.99, f"Expected smaller critic weight norm: {norm_high} vs {norm_low}"

    # Actor backbone weights MUST be completely unaffected by critic_weight_decay!
    for pa, pb in zip(m_low.actor_backbone_parameters(), m_high.actor_backbone_parameters()):
        if device == "cpu":
            assert torch.equal(pa.detach(), pb.detach())
        else:
            # Allow tiny CUDA scatter_add_/index_add_ atomicAdd rounding across 4 PPO epochs.
            assert torch.allclose(pa.detach(), pb.detach(), atol=2e-5, rtol=1e-5)


# ===========================================================================
# Test 17: Pre-Update Out-of-Sample EV (oracle_ev_pre & oracle_ev_pre_mc)
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_17_oracle_ev_pre_and_oracle_ev_pre_mc_exact_oos_verification(device: str) -> None:
    torch.manual_seed(1717)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        critic_lr=3e-3,
        ppo_epochs=6,
        gamma=1.0,
        gae_lambda=0.95,
        critic_warmup_updates=1,
        critic_warmup_min_updates=1,
        critic_warmup_target_ev=0.45,
        use_amp=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    # Build a multi-seat buffer with interleaved seats + back-to-back done=True trajectories
    # sharing (episode_id, seat_id), known old_value != returns, and strong learnable full_state signal!
    rng = np.random.default_rng(1717)
    signal_w = rng.standard_normal(FULL_STATE_DIM).astype(np.float32)
    signal_w /= np.linalg.norm(signal_w) + 1e-8

    buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
    )

    # Define trajectories: list of (ep_id, seat_id, step_rewards, step_dones, step_old_values, expected_mc)
    traj_specs: list[tuple[int, int, list[float], list[bool], list[float], list[float]]] = [
        # Episode 0, seat 0: 4 steps, terminal +1.0
        (0, 0, [0.0, 0.0, 0.0, 1.0], [False, False, False, True], [0.4, -0.2, 0.1, 0.2], [1.0, 1.0, 1.0, 1.0]),
        # Episode 0, seat 2: 4 steps, terminal -1.0 (interleaved with seat 0!)
        (0, 2, [0.0, 0.0, 0.0, -1.0], [False, False, False, True], [0.3, 0.2, -0.1, -0.3], [-1.0, -1.0, -1.0, -1.0]),
        # Episode 1, seat 0: back-to-back two done segments in same (ep, seat): +0.5 then -0.5!
        (1, 0, [0.0, 0.5, 0.0, -0.5], [False, True, False, True], [-0.2, 0.1, 0.4, 0.1], [0.5, 0.5, -0.5, -0.5]),
        # Episode 2, seat 0: intermediate + terminal rewards -> MC = [0.6, 0.4, 0.25, 0.25]
        (2, 0, [0.2, 0.15, 0.0, 0.25], [False, False, False, True], [-0.1, 0.0, 0.3, 0.0], [0.6, 0.4, 0.25, 0.25]),
        # Episode 3, seat 0: negative terminal -0.75
        (3, 0, [0.0, 0.0, 0.0, -0.75], [False, False, False, True], [0.25, 0.15, -0.1, -0.2], [-0.75, -0.75, -0.75, -0.75]),
    ]

    expected_mc_list: list[float] = []
    # Interleave step index t=0..3 across all trajectories to test exact per-(ep, seat) reconstruction!
    for t in range(4):
        for ep_id, seat_id, rews, dones, old_vals, mc_vals in traj_specs:
            target_mc = mc_vals[t]
            fs = rng.standard_normal(FULL_STATE_DIM).astype(np.float32) * 0.15 + (target_mc * 3.0) * signal_w
            st = rng.standard_normal(STATE_DIM).astype(np.float32) * 0.25
            hist = rng.standard_normal((HISTORY_LEN, HISTORY_DIM)).astype(np.float32) * 0.25
            acts = rng.standard_normal((3, ACTION_DIM)).astype(np.float32) * 0.25
            buf.add(
                action_feats=acts,
                state_feats=st,
                history=hist,
                full_state=fs,
                partner_mode=PARTNER_MODE_WILD,
                episode_id=ep_id,
                seat_id=seat_id,
                chosen_local_idx=0,
                old_logp=-math.log(3.0),
                old_value=old_vals[t],
                reward=rews[t],
                done=dones[t],
            )
            expected_mc_list.append(target_mc)

    buf.finalize()
    buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=True)
    assert buf.returns is not None and buf.old_value is not None

    # Compute exact reference pre-update EVs in float64 BEFORE any gradient step!
    y_gae = buf.returns.astype(np.float64)
    y_mc = np.asarray(expected_mc_list, dtype=np.float64)
    v_old = buf.old_value.astype(np.float64)
    ref_ev_pre = float(1.0 - np.var(y_gae - v_old) / np.var(y_gae))
    ref_ev_pre_mc = float(1.0 - np.var(y_mc - v_old) / np.var(y_mc))

    # GAE TD(0.95) returns differ strictly from pure MC returns when old_value is noisy!
    assert abs(ref_ev_pre - ref_ev_pre_mc) > 1e-3

    res = trainer.update(buf)
    assert res.is_finite is True
    assert math.isclose(res.oracle_ev_pre, ref_ev_pre, rel_tol=1e-5, abs_tol=1e-5), (
        f"oracle_ev_pre={res.oracle_ev_pre} vs expected={ref_ev_pre}"
    )
    assert math.isclose(res.oracle_ev_pre_mc, ref_ev_pre_mc, rel_tol=1e-5, abs_tol=1e-5), (
        f"oracle_ev_pre_mc={res.oracle_ev_pre_mc} vs expected={ref_ev_pre_mc}"
    )
    assert not math.isclose(res.oracle_ev_pre, res.oracle_ev_pre_mc, rel_tol=1e-4)
    # Post-update in-sample oracle_ev MUST climb far above pre-update OOS EVs on the learnable signal!
    assert res.oracle_ev > res.oracle_ev_pre + 0.30, (
        f"Expected post-update EV ({res.oracle_ev}) >> pre-update OOS EV ({res.oracle_ev_pre})"
    )
    assert res.oracle_ev > res.oracle_ev_pre_mc + 0.30


# ===========================================================================
# Test 18 [HIGH #1 & LOW #3]: Rollback to Warmup / u=0 best_model.pt Re-Enters
# Critic-Only Warmup + Extreme-Logit & All-Singleton ref_kl Stability
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_18_rollback_to_step0_warmup_best_reenters_critic_warmup(
    device: str,
    tmp_path: Path,
) -> None:
    torch.manual_seed(1818)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False)
    ref_deploy = DanKSv4Net(model_cfg, deploy_only=True)
    ref_deploy.load_state_dict(model.deploy_state_dict(), strict=True)

    ckpt_dir = tmp_path / f"ckpt_re_warmup_{device}"
    ckpt_mgr = AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0)
    wd = TrainingWatchdog(
        WatchdogConfig(
            max_wr_drawdown=0.06,
            wr_drawdown_patience=2,
            min_critic_ev=0.20,
            ev_patience=1,
            min_change_rate=0.0,
            max_change_rate=1.0,
            critic_warmup_updates=4,
            max_rollbacks=2,
            rollback_lr_factor=0.5,
        )
    )
    cfg = PPOConfig(
        actor_lr=4e-4,
        critic_lr=2e-3,
        weight_decay=1e-2,  # strong decay proves ZERO drift on frozen actor during re-warmup!
        ppo_epochs=4,
        critic_warmup_updates=4,
        critic_warmup_min_updates=2,
        critic_warmup_target_ev=0.45,
        actor_lr_warmup_updates=3,
        ref_kl_coef=0.10,
        ref_kl_coef_end=0.02,
        ref_kl_decay_updates=10,
        use_amp=(device == "cuda"),
        amp_dtype="bfloat16",
        minibatch_seed=18,
    )
    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=cfg,
        device=device,
        watchdog=wd,
        checkpoint_manager=ckpt_mgr,
        ref_model=ref_deploy,
    )

    actor_belief_params = model.actor_backbone_parameters() + model.belief_parameters()
    actor_step0 = _snapshot_params(actor_belief_params)

    # At u=0 (in_critic_warmup=True): current_ref_kl_coef must be 0.0, on_eval saves step=0 best_model.pt!
    assert trainer.in_critic_warmup is True
    assert trainer.current_ref_kl_coef == 0.0
    d0 = trainer.on_eval(0.65, {"wr": 0.65})
    assert d0.action == "continue"
    assert d0.metrics["saved_best"] is True
    assert ckpt_mgr.best_step == 0

    # Run 2 high-signal warmup updates -> early exit at u=2
    for k in range(2):
        buf_w = _build_synthetic_buffer(
            model, device, num_episodes=12, steps_per_seat=4, seed=1800 + k, learnable_value_signal=True
        )
        rw = trainer.update(buf_w)
        assert rw.is_finite is True
        assert rw.in_critic_warmup is True
        assert rw.ref_kl_coef_used == 0.0
    assert trainer.in_critic_warmup is False
    assert trainer.update_step == 2
    assert trainer.current_ref_kl_coef == pytest.approx(0.10)

    # Run 2 unfrozen updates (u=3, 4) so actor weights diverge from step=0
    for k in range(2):
        buf_u = _build_synthetic_buffer(
            model, device, num_episodes=8, steps_per_seat=4, seed=1810 + k, learnable_value_signal=True
        )
        ru = trainer.update(buf_u)
        assert ru.is_finite is True
        assert ru.in_critic_warmup is False
    assert trainer.update_step == 4
    assert _any_param_changed(actor_step0, actor_belief_params)

    # Trigger eval_wr drawdown -> rollback restores step=0 best_model.pt (untrained OracleCritic!)
    d1 = trainer.on_eval(0.55, {"wr": 0.55})
    assert d1.action == "warn"
    d2 = trainer.on_eval(0.54, {"wr": 0.54})
    assert d2.action == "rollback_and_reduce_lr"
    assert d2.metrics["rolled_back"] is True
    assert d2.metrics["reentered_critic_warmup"] is True
    assert trainer.in_critic_warmup is True
    assert trainer._warmup_end_step == 8   # 4 + critic_warmup_updates(4)
    assert trainer._warmup_min_end_step == 6  # 4 + critic_warmup_min_updates(2)
    assert trainer.watchdog.config.critic_warmup_updates == 8
    assert trainer.current_ref_kl_coef == 0.0
    assert _all_params_equal(actor_step0, actor_belief_params)

    # Post-rollback re-warmup update #1 (u=5): feed low-EV unlearnable buffer ->
    # actor MUST stay BIT-IDENTICAL and Watchdog critic_ev_floor MUST stay muted!
    buf_low_ev = _build_synthetic_buffer(
        model, device, num_episodes=8, steps_per_seat=4, seed=1820, learnable_value_signal=False
    )
    r5 = trainer.update(buf_low_ev)
    assert r5.is_finite is True
    assert r5.in_critic_warmup is True
    assert r5.exited_critic_warmup is False
    assert r5.ref_kl_coef_used == 0.0
    assert r5.ref_kl == 0.0
    assert trainer.update_step == 5
    assert trainer.in_critic_warmup is True
    assert trainer.current_ref_kl_coef == 0.0
    assert _all_params_equal(actor_step0, actor_belief_params)
    assert "critic_ev_floor" not in r5.watchdog_decision.triggers
    assert trainer.watchdog.low_ev_streak == 0

    # Save & resume mid-re-warmup via AtomicCheckpointManager -> _warmup_end_step must survive!
    trainer.save_latest()
    model_resumed = DanKSv4Net(model_cfg, deploy_only=False)
    ref_deploy_2 = DanKSv4Net(model_cfg, deploy_only=True)
    ref_deploy_2.load_state_dict(ref_deploy.state_dict(), strict=True)
    trainer_resumed = CSRVariableLengthPPOTrainer(
        model_resumed,
        config=PPOConfig.from_dict(cfg.to_dict()),
        device=device,
        checkpoint_manager=AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0),
        ref_model=ref_deploy_2,
    )
    trainer_resumed.load_latest()
    assert trainer_resumed.update_step == 5
    assert trainer_resumed.in_critic_warmup is True
    assert trainer_resumed._warmup_end_step == 8
    assert trainer_resumed._warmup_min_end_step == 6
    assert trainer_resumed.watchdog.config.critic_warmup_updates == 8
    assert trainer_resumed.current_ref_kl_coef == 0.0

    # Verify legacy state_dict without warmup_end_step keys falls back cleanly to config defaults
    legacy_sd = trainer_resumed.state_dict()
    legacy_sd.pop("warmup_end_step", None)
    legacy_sd.pop("warmup_min_end_step", None)
    m_leg = DanKSv4Net(model_cfg, deploy_only=False)
    tr_leg = CSRVariableLengthPPOTrainer(m_leg, config=cfg, device=device)
    tr_leg.load_state_dict(legacy_sd)
    assert tr_leg._warmup_end_step == cfg.critic_warmup_updates
    assert tr_leg._warmup_min_end_step == cfg.critic_warmup_min_updates

    # Post-rollback re-warmup update #2 (u=6) on resumed trainer with learnable signal ->
    # actor stays bit-identical during u=6, oracle_ev >= 0.45 triggers clean re-warmup exit at u=6!
    actor_belief_resumed = model_resumed.actor_backbone_parameters() + model_resumed.belief_parameters()
    buf_rec = _build_synthetic_buffer(
        model_resumed, device, num_episodes=12, steps_per_seat=4, seed=1830, learnable_value_signal=True
    )
    r6 = trainer_resumed.update(buf_rec)
    assert r6.is_finite is True
    assert r6.in_critic_warmup is True
    assert r6.oracle_ev >= cfg.critic_warmup_target_ev
    assert r6.exited_critic_warmup is True
    assert trainer_resumed.in_critic_warmup is False
    assert trainer_resumed.actor_unfrozen_step == 6
    assert trainer_resumed.watchdog.config.critic_warmup_updates == 6
    assert trainer_resumed.current_ref_kl_coef == pytest.approx(0.10)
    assert _all_params_equal(actor_step0, actor_belief_resumed)

    # Post-recovery unfrozen update (u=7): actor unfreezes cleanly with active ref_kl!
    buf_u7 = _build_synthetic_buffer(
        model_resumed, device, num_episodes=8, steps_per_seat=4, seed=1840, learnable_value_signal=True
    )
    r7 = trainer_resumed.update(buf_u7)
    assert r7.is_finite is True
    assert r7.in_critic_warmup is False
    assert r7.ref_kl_coef_used == pytest.approx(0.10)
    assert _any_param_changed(actor_step0, actor_belief_resumed)

    # Edge-case stability: all-singleton minibatch AND extreme logits (probs == 0.0 under AMP)
    # with active ref_model must NEVER produce NaN in ref_kl or gradients!
    buf_single = _build_synthetic_buffer(
        model_resumed, device, num_episodes=4, steps_per_seat=3, lengths_pattern=[1], seed=1850
    )
    r_single = trainer_resumed.update(buf_single)
    assert r_single.is_finite is True
    assert r_single.ref_kl == 0.0

    # Extreme logits (scaling policy_head weights so logits span +-500 -> softmax probs underflow to 0.0!)
    m_ext = DanKSv4Net(model_cfg, deploy_only=False)
    ref_ext = DanKSv4Net(model_cfg, deploy_only=True)
    ref_ext.load_state_dict(m_ext.deploy_state_dict(), strict=True)
    with torch.no_grad():
        m_ext.policy_head.out.weight.mul_(2000.0)
        ref_ext.policy_head.out.weight.mul_(-2000.0)
    tr_ext = CSRVariableLengthPPOTrainer(
        m_ext,
        config=PPOConfig(
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=1,
            ref_kl_coef=0.1,
            target_kl=None,
            use_amp=(device == "cuda"),
            amp_dtype="bfloat16",
        ),
        device=device,
        ref_model=ref_ext,
    )
    buf_ext = _build_synthetic_buffer(
        m_ext, device, num_episodes=4, steps_per_seat=4, lengths_pattern=[4, 8, 12], seed=1860
    )
    r_ext = tr_ext.update(buf_ext)
    assert r_ext.is_finite is True
    assert math.isfinite(r_ext.ref_kl) and r_ext.ref_kl >= 0.0
    assert all(torch.isfinite(p).all() for p in m_ext.parameters())


# ===========================================================================
# Test 19 [Wave 5 Rev 2 #2 / S5]: Strict Temperature–KL Decoupling Hard Gate
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_19_temperature_kl_decoupling_hard_gate(device: str) -> None:
    """HARD GATE: rollout_temperature=0.80, ref_kl_coef=0.025, ref_kl_fwd_weight=0.20,
    model == ref_model (z == z_ref) -> BOTH approx_kl < 1e-7 AND ref_kl/rev/fwd < 1e-7!
    """
    torch.manual_seed(1919)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False)
    # Give policy_head substantial logit spread so T=0.80 vs T=1.0 mismatch would be huge if broken!
    with torch.no_grad():
        model.policy_head.out.weight.mul_(25.0)

    ref_model = DanKSv4Net(model_cfg, deploy_only=True)
    ref_model.load_state_dict(model.deploy_state_dict(), strict=True)

    # Aligned trainer: rollout_temperature=0.80, single minibatch, epoch 0 step 0
    cfg_aligned = PPOConfig(
        actor_lr=1e-4,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=1,
        max_action_tokens=100_000,
        max_steps_per_minibatch=10_000,
        rollout_temperature=0.80,
        ref_kl_coef=0.025,
        ref_kl_fwd_weight=0.20,
        target_kl=None,
        use_amp=False,
        shuffle_minibatches=False,
    )
    trainer = CSRVariableLengthPPOTrainer(
        model, config=cfg_aligned, device=device, ref_model=ref_model
    )

    # Collect rollout strictly at temperature=0.80 under identical initial model
    buf = _build_synthetic_buffer(
        model,
        device,
        num_episodes=8,
        steps_per_seat=4,
        lengths_pattern=[2, 6, 15, 30, 1, 9],
        seed=1919,
        temperature=0.80,
    )
    res = trainer.update(buf)
    assert res.is_finite is True
    assert res.approx_kl < 1e-7, f"Expected approx_kl < 1e-7 at T=0.80, got {res.approx_kl}"
    assert res.ref_kl < 1e-7, f"Expected ref_kl < 1e-7 at z==z_ref, got {res.ref_kl}"
    assert res.ref_kl_rev < 1e-7, f"Expected ref_kl_rev < 1e-7, got {res.ref_kl_rev}"
    assert res.ref_kl_fwd < 1e-7, f"Expected ref_kl_fwd < 1e-7, got {res.ref_kl_fwd}"

    # Contrast: wrong rollout_temperature=1.0 on the SAME T=0.80 rollout buffer causes large artificial approx_kl!
    torch.manual_seed(1919)
    model_unaligned = DanKSv4Net(model_cfg, deploy_only=False)
    with torch.no_grad():
        model_unaligned.policy_head.out.weight.mul_(25.0)
    cfg_unaligned = PPOConfig(
        actor_lr=1e-4,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=1,
        max_action_tokens=100_000,
        max_steps_per_minibatch=10_000,
        rollout_temperature=1.0,  # mismatched vs T=0.80 rollout!
        ref_kl_coef=0.025,
        ref_kl_fwd_weight=0.20,
        target_kl=None,
        use_amp=False,
        shuffle_minibatches=False,
    )
    tr_unaligned = CSRVariableLengthPPOTrainer(
        model_unaligned, config=cfg_unaligned, device=device, ref_model=ref_model
    )
    res_unaligned = tr_unaligned.update(buf)
    assert res_unaligned.is_finite is True
    assert res_unaligned.approx_kl > 1e-4, (
        f"Expected large artificial KL mismatch when rollout_temperature=1.0 on T=0.80 data, got {res_unaligned.approx_kl}"
    )


# ===========================================================================
# Test 20 [Wave 5 R4]: Hybrid Reverse+Forward ref_kl Exact Parity & Mode Cover
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_20_hybrid_reverse_forward_ref_kl_parity_and_unscaled_t1(device: str) -> None:
    """Verify hybrid (1-w)*KL(pi||pi_ref) + w*KL(pi_ref||pi) exact parity on unscaled T=1.0
    logits even when rollout_temperature != 1.0, and verify mode-covering gradient."""
    torch.manual_seed(2020)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False)
    ref_model = DanKSv4Net(model_cfg, deploy_only=True)
    ref_model.load_state_dict(model.deploy_state_dict(), strict=True)

    # Perturb policy_head weights so pi != pi_ref with substantial asymmetry between rev_kl & fwd_kl
    with torch.no_grad():
        model.policy_head.out.weight.mul_(-3.5)
        model.policy_head.out.weight.add_(0.25)

    w_fwd = 0.25
    cfg = PPOConfig(
        actor_lr=5e-3,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=1,
        ent_coef=0.0,
        belief_coef=0.0,
        v_pub_coef=0.0,
        critic_coef=0.0,
        rollout_temperature=0.75,  # != 1.0 to verify ref_kl stays strictly T=1.0!
        ref_kl_coef=0.5,
        ref_kl_fwd_weight=w_fwd,
        target_kl=None,
        max_action_tokens=100_000,
        max_steps_per_minibatch=10_000,
        use_amp=False,
        shuffle_minibatches=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device, ref_model=ref_model)
    buf = _build_synthetic_buffer(
        model,
        device,
        num_episodes=6,
        steps_per_seat=4,
        lengths_pattern=[1, 4, 8, 1, 12],
        seed=2020,
        temperature=0.75,
    )
    assert buf.advantages is not None
    buf.advantages[:] = 0.0  # isolate pure hybrid ref_kl

    # Compute exact reference rev_kl and fwd_kl via naive per-segment loop on UNSCALED T=1.0 logits
    mb = next(
        buf.iter_action_budget_minibatches(
            max_action_tokens=100_000, max_steps=10_000, shuffle=False, device=device
        )
    )
    with torch.no_grad():
        model.eval()
        z_cur = model.forward_public(
            mb.state_feats, mb.history, mb.flat_actions, mb.offsets, return_belief=False
        ).flat_logits.float()
        z_ref = ref_model.forward_public(
            mb.state_feats, mb.history, mb.flat_actions, mb.offsets, return_belief=False
        ).flat_logits.float()
        offs = mb.offsets.cpu().tolist()
        rev_vals: list[float] = []
        fwd_vals: list[float] = []
        for i in range(len(offs) - 1):
            a, b = offs[i], offs[i + 1]
            if b - a > 1:
                lp = torch.log_softmax(z_cur[a:b], dim=0)
                lq = torch.log_softmax(z_ref[a:b], dim=0)
                p = torch.exp(lp)
                q = torch.exp(lq)
                rev_vals.append(float((p * (lp - lq)).sum().item()))
                fwd_vals.append(float((q * (lq - lp)).sum().item()))
        exp_rev = sum(rev_vals) / len(rev_vals)
        exp_fwd = sum(fwd_vals) / len(fwd_vals)
        exp_mix = (1.0 - w_fwd) * exp_rev + w_fwd * exp_fwd

    assert exp_rev > 1e-4 and exp_fwd > 1e-4
    res = trainer.update(buf)
    assert res.is_finite is True
    assert math.isclose(res.ref_kl_rev, exp_rev, rel_tol=1e-4, abs_tol=1e-5), (
        f"ref_kl_rev={res.ref_kl_rev} vs expected={exp_rev}"
    )
    assert math.isclose(res.ref_kl_fwd, exp_fwd, rel_tol=1e-4, abs_tol=1e-5), (
        f"ref_kl_fwd={res.ref_kl_fwd} vs expected={exp_fwd}"
    )
    assert math.isclose(res.ref_kl, exp_mix, rel_tol=1e-4, abs_tol=1e-5), (
        f"ref_kl={res.ref_kl} vs expected={exp_mix}"
    )

    # Multiple pure hybrid ref_kl updates MUST pull BOTH rev_kl and fwd_kl monotonically down!
    prev_fwd = res.ref_kl_fwd
    for _ in range(4):
        rk = trainer.update(buf)
        assert rk.is_finite is True
    assert rk.ref_kl_fwd < prev_fwd * 0.6, (
        f"Hybrid ref_kl failed to shrink mode-covering fwd_kl: {prev_fwd} -> {rk.ref_kl_fwd}"
    )


# ===========================================================================
# Test 21 [Wave 5 H5]: Decoupled Minibatch-Level Actor KL Early Stop
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_21_decoupled_minibatch_kl_stop_keeps_critic_and_vpub_running(device: str) -> None:
    """Verify minibatch-level KL early stop (both single-MB spike and running epoch KL)
    freezes ONLY Actor+Belief while OracleCritic & V_pub keep stepping for all ppo_epochs."""
    torch.manual_seed(2121)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        actor_lr=1e-3,
        critic_lr=2e-3,
        v_pub_lr=2e-3,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=4,
        max_steps_per_minibatch=32,  # >= 32 decision steps per minibatch so single-MB spike triggers!
        min_tail_steps=0,
        target_kl=0.01,
        early_stop_kl_multiplier=1.5,
        use_amp=False,
        shuffle_minibatches=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    # 16 episodes * 6 steps >= 96 steps (>= 3 minibatches/epoch -> >= 12 minibatches across 4 epochs)
    buf = _build_synthetic_buffer(
        model,
        device,
        num_episodes=16,
        steps_per_seat=6,
        lengths_pattern=[4, 6, 8],
        seed=2121,
    )
    assert buf.old_logp is not None
    # Force huge off-policy KL spike on the very first minibatch (dec_count == 32, approx_kl >> 2.5 * 0.015)!
    buf.old_logp[:32] -= 5.0

    critic_before = _snapshot_params(model.oracle_critic_parameters())
    v_pub_before = _snapshot_params(model.v_pub_parameters())

    res = trainer.update(buf)
    assert res.is_finite is True
    assert res.early_stopped_kl is True
    # Critic & V_pub MUST complete ALL 4 epochs (NEVER aborted by Actor KL stop!)
    assert res.epochs_completed == cfg.ppo_epochs == 4
    assert res.actor_epochs_completed == 1
    assert res.actor_minibatches_applied == 1, (
        f"Expected single-minibatch KL spike to stop Actor after 1 MB, applied {res.actor_minibatches_applied}"
    )
    assert res.critic_minibatches_applied >= 12
    assert res.actor_minibatches_applied < res.critic_minibatches_applied
    assert _any_param_changed(critic_before, model.oracle_critic_parameters())
    assert _any_param_changed(v_pub_before, model.v_pub_parameters())


# ===========================================================================
# Test 22 [Wave 5 C2 / M5]: Cosine Actor LR Schedule & Rollback Re-Alignment
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_22_cosine_actor_lr_schedule_and_rollback_alignment(
    device: str, tmp_path: Path
) -> None:
    """Verify linear warmup -> smooth cosine decay -> floor clamp, AND verify rollback
    scales the entire cosine curve by rollback_lr_factor AND restores actor_updates_since_unfreeze
    from best_model.pt so both cosine LR and ref_kl annealing stay aligned."""
    torch.manual_seed(2222)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False)
    ref_model = DanKSv4Net(model_cfg, deploy_only=True)
    ref_model.load_state_dict(model.deploy_state_dict(), strict=True)

    ckpt_dir = tmp_path / "cosine_ckpt"
    ckpt_mgr = AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0)
    wd = TrainingWatchdog(
        WatchdogConfig(
            max_wr_drawdown=0.06,
            wr_drawdown_patience=1,
            max_rollbacks=2,
            rollback_lr_factor=0.5,
            min_change_rate=0.0,
            max_change_rate=1.0,
            max_cumulative_change_rate=1.0,
            critic_warmup_updates=0,
        )
    )
    cfg = PPOConfig(
        actor_lr=2e-4,
        actor_lr_min=2e-5,
        actor_lr_warmup_updates=2,
        actor_lr_decay_updates=6,
        critic_warmup_updates=0,
        ppo_epochs=1,
        ref_kl_coef=0.10,
        ref_kl_coef_end=0.02,
        ref_kl_decay_updates=10,
        target_kl=None,
        use_amp=False,
    )
    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=cfg,
        device=device,
        watchdog=wd,
        checkpoint_manager=ckpt_mgr,
        ref_model=ref_model,
    )

    def _expected_cosine_lr(u: int, scale: float) -> float:
        if u < cfg.actor_lr_warmup_updates:
            return cfg.actor_lr * scale * ((u + 1) / float(cfg.actor_lr_warmup_updates))
        lr_max = cfg.actor_lr * scale
        lr_min = float(cfg.actor_lr_min or 0.0) * scale
        progress = min(1.0, max(0, u - cfg.actor_lr_warmup_updates) / float(cfg.actor_lr_decay_updates))
        return lr_min + 0.5 * (1.0 + math.cos(math.pi * progress)) * (lr_max - lr_min)

    # Run 9 unfrozen updates spanning: warmup (u=0,1), cosine decay (u=2..7), floor clamp (u=8)
    saved_u_best = 3
    for u in range(9):
        buf = _build_synthetic_buffer(model, device, num_episodes=4, steps_per_seat=3, seed=2200 + u)
        res = trainer.update(buf)
        assert res.is_finite is True
        exp_lr = _expected_cosine_lr(u, scale=1.0)
        assert math.isclose(res.actor_lr, exp_lr, rel_tol=1e-6), (
            f"u={u}: got actor_lr={res.actor_lr} vs expected={exp_lr}"
        )
        # Verify BOTH decay and no_decay param groups share exact LR!
        for grp in trainer.actor_optimizer.param_groups:
            assert math.isclose(float(grp["lr"]), exp_lr, rel_tol=1e-6)

        if trainer.actor_updates_since_unfreeze == saved_u_best:
            d_best = trainer.on_eval(0.65)
            assert d_best.action == "continue"
            assert d_best.metrics["saved_best"] is True

    # At u=8 (after 9 updates), actor_updates_since_unfreeze == 9 and LR clamped at actor_lr_min=2e-5
    assert trainer.actor_updates_since_unfreeze == 9
    assert math.isclose(trainer.current_actor_lr, 2e-5, rel_tol=1e-6)

    # Trigger drawdown rollback -> restores u=3 best_model.pt, scales entire cosine schedule by 0.5!
    d_rb = trainer.on_eval(0.50)
    assert d_rb.action == "rollback_and_reduce_lr"
    assert d_rb.metrics["rolled_back"] is True
    assert trainer.actor_updates_since_unfreeze == saved_u_best
    assert math.isclose(trainer._lr_scale, 0.5, rel_tol=1e-9)

    # ref_kl annealing MUST be re-aligned to actor_updates_since_unfreeze == 3 (0.10 + 0.3 * (0.02 - 0.10) = 0.076)!
    expected_ref_kl_3 = 0.10 + (3.0 / 10.0) * (0.02 - 0.10)
    assert math.isclose(trainer.current_ref_kl_coef, expected_ref_kl_3, rel_tol=1e-6)

    # Actor LR immediately after rollback AND on next updates follows 0.5x scaled cosine from u=3!
    assert math.isclose(trainer.current_actor_lr, _expected_cosine_lr(saved_u_best, scale=0.5), rel_tol=1e-6)

    # Save & resume after rollback -> _lr_scale and cosine position persist identically!
    trainer.save_latest()
    model2 = DanKSv4Net(model_cfg, deploy_only=False)
    ref2 = DanKSv4Net(model_cfg, deploy_only=True)
    ref2.load_state_dict(ref_model.state_dict(), strict=True)
    tr2 = CSRVariableLengthPPOTrainer(
        model2,
        config=PPOConfig.from_dict(cfg.to_dict()),
        device=device,
        checkpoint_manager=AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0),
        ref_model=ref2,
    )
    tr2.load_latest()
    assert math.isclose(tr2._lr_scale, 0.5, rel_tol=1e-9)
    assert tr2.actor_updates_since_unfreeze == saved_u_best

    for next_u in range(saved_u_best, saved_u_best + 7):
        buf = _build_synthetic_buffer(model2, device, num_episodes=4, steps_per_seat=3, seed=2300 + next_u)
        res = tr2.update(buf)
        assert math.isclose(res.actor_lr, _expected_cosine_lr(next_u, scale=0.5), rel_tol=1e-6)
    # Clamped at 0.5 * actor_lr_min = 1e-5!
    assert math.isclose(tr2.current_actor_lr, 1e-5, rel_tol=1e-6)


# ===========================================================================
# Test 23 [Wave 5 L4]: 1-D Parameter Weight Decay Exemption Across All 3 Optimizers
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_23_1d_weight_decay_exemption_all_optimizers(device: str) -> None:
    """Every optimizer splits cleanly into 2-D+ weight-decayed params and 1-D (bias/LN) weight_decay=0.0."""
    torch.manual_seed(2323)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(weight_decay=3e-4, critic_weight_decay=7e-4, use_amp=False)
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    for opt, expected_wd in (
        (trainer.actor_optimizer, 3e-4),
        (trainer.v_pub_optimizer, 3e-4),
        (trainer.critic_optimizer, 7e-4),
    ):
        assert len(opt.param_groups) == 2
        decay_grp, no_decay_grp = opt.param_groups[0], opt.param_groups[1]
        assert decay_grp["weight_decay"] == pytest.approx(expected_wd)
        assert no_decay_grp["weight_decay"] == pytest.approx(0.0)
        assert len(decay_grp["params"]) > 0
        assert len(no_decay_grp["params"]) > 0
        assert all(p.ndim >= 2 for p in decay_grp["params"])
        assert all(p.ndim < 2 for p in no_decay_grp["params"])


# ===========================================================================
# Test 24 [Wave 5 C2 / H2]: True Out-of-Sample critic_warmup_use_oos_mc & Watchdog EV
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_24_true_oos_critic_warmup_and_watchdog_ev(device: str) -> None:
    """With critic_warmup_use_oos_mc=True:
    - Warmup exit requires oracle_ev_pre_mc >= critic_warmup_target_ev (NOT overfitted post-update oracle_ev!).
    - Post-warmup Watchdog critic_ev checks oracle_ev_pre (true OOS EV)!"""
    torch.manual_seed(2424)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    wd = TrainingWatchdog(
        WatchdogConfig(
            critic_warmup_updates=5,
            min_critic_ev=0.25,
            ev_patience=1,
            min_norm_entropy=0.0,
            max_norm_entropy=1.0,
        )
    )
    cfg = PPOConfig(
        critic_lr=3e-3,
        ppo_epochs=4,
        critic_warmup_updates=5,
        critic_warmup_min_updates=1,
        critic_warmup_target_ev=0.50,
        critic_warmup_use_oos_mc=True,
        actor_lr_warmup_updates=1,
        use_amp=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device, watchdog=wd)

    # Update 1: high learnable signal -> post-update oracle_ev climbs > 0.50,
    # BUT pre-update old_value is zero -> oracle_ev_pre_mc == 0.0 < 0.50 -> MUST stay in warmup!
    buf1 = _build_synthetic_buffer(
        model, device, num_episodes=12, steps_per_seat=4, seed=2401, learnable_value_signal=True
    )
    assert buf1.old_value is not None
    buf1.old_value[:] = 0.0
    buf1.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=True)

    r1 = trainer.update(buf1)
    assert r1.is_finite is True
    assert r1.oracle_ev >= 0.50, f"Expected high in-sample post-update EV, got {r1.oracle_ev}"
    assert r1.oracle_ev_pre_mc < 0.10
    assert r1.in_critic_warmup is True
    assert r1.exited_critic_warmup is False
    assert trainer.in_critic_warmup is True

    # Update 2: fresh buffer collected under now-trained critic -> true OOS oracle_ev_pre_mc >= 0.50 -> exits warmup!
    buf2 = _build_synthetic_buffer(
        model, device, num_episodes=12, steps_per_seat=4, seed=2402, learnable_value_signal=True
    )
    r2 = trainer.update(buf2)
    assert r2.is_finite is True
    assert r2.oracle_ev_pre_mc >= 0.50
    assert r2.in_critic_warmup is True
    assert r2.exited_critic_warmup is True
    assert trainer.in_critic_warmup is False

    # Update 3 (post-warmup): poison old_value to be anti-correlated with returns so OOS oracle_ev_pre < 0.25,
    # even though post-update in-sample oracle_ev stays > 0.50 -> Watchdog MUST trigger critic_ev_floor on OOS EV!
    buf3 = _build_synthetic_buffer(
        model, device, num_episodes=12, steps_per_seat=4, seed=2403, learnable_value_signal=True
    )
    assert buf3.old_value is not None and buf3.returns is not None
    buf3.old_value[:] = -buf3.returns
    buf3.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=True)
    r3 = trainer.update(buf3)
    assert r3.is_finite is True
    assert r3.oracle_ev >= 0.40
    assert r3.oracle_ev_pre < 0.25
    assert "critic_ev_floor" in r3.watchdog_decision.triggers


# ===========================================================================
# Test 25 [Wave 5 Rev 2 #3 / M5 / Audit Blocker+High]: Dual ACR, Blocking vs
# Non-Blocking Eval Warnings, and seed_initial_probe_argmax
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_25_dual_acr_vs_bc_and_strict_continue_best_gate(
    device: str, tmp_path: Path
) -> None:
    """Verify:
    (a) seed_initial_probe_argmax() seeds & freezes 1-D int64 Tensor from anchor_model
        (including CPU anchor_model on CUDA trainer), exposes read-only initial_probe_argmax,
        and is strictly idempotent.
    (b) On action_change_rate_spike_warn (blocking warn), maybe_save_best is blocked AND
        watchdog.best_eval_wr == ckpt_mgr.best_score (ZERO desync!).
    (c) On pure cumulative_drift_vs_bc_warn (non-blocking warn: acr_vs_bc > 0.50 with clean
        acr_delta), decision.action == 'warn', 'cumulative_drift_vs_bc_warn' is triggered,
        AND maybe_save_best STILL advances cleanly!
    (d) initial_probe_argmax survives rollback and save_latest()/load_latest().
    """
    torch.manual_seed(2525)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False)
    # Keep anchor_model on CPU intentionally to verify cross-device safety on CUDA trainers!
    cpu_anchor = DanKSv4Net(model_cfg, deploy_only=True)
    cpu_anchor.load_state_dict(model.deploy_state_dict(), strict=True)
    ref_model = DanKSv4Net(model_cfg, deploy_only=True)
    ref_model.load_state_dict(model.deploy_state_dict(), strict=True)

    ckpt_dir = tmp_path / "dual_acr_ckpt"
    ckpt_mgr = AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0)
    wd = TrainingWatchdog(
        WatchdogConfig(
            max_change_rate=0.45,
            action_spike_patience=2,  # 1st spike -> blocking action_change_rate_spike_warn
            min_change_rate=0.0,
            max_cumulative_change_rate=0.50,
            critic_warmup_updates=0,
        )
    )
    cfg = PPOConfig(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=1,
        use_amp=False,
    )
    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=cfg,
        device=device,
        watchdog=wd,
        checkpoint_manager=ckpt_mgr,
        ref_model=ref_model,
    )

    probe = _make_probe_batch(lengths=[12] * 30, seed=2525)

    # (a) Explicit public seed_initial_probe_argmax() helper + read-only property
    assert trainer.initial_probe_argmax is None
    seeded = trainer.seed_initial_probe_argmax(probe, anchor_model=cpu_anchor)
    assert isinstance(seeded, torch.Tensor)
    assert seeded.dtype == torch.int64 and seeded.ndim == 1 and seeded.shape == (30,)
    assert trainer.initial_probe_argmax is not None
    assert torch.equal(trainer.initial_probe_argmax, seeded)
    frozen_bc_probe = seeded.clone()

    # Idempotence: calling seed_initial_probe_argmax again with a mutated model MUST NOT overwrite!
    mutated_anchor = copy.deepcopy(cpu_anchor)
    with torch.no_grad():
        mutated_anchor.policy_head.out.weight.mul_(-10.0)
    seeded_again = trainer.seed_initial_probe_argmax(probe, anchor_model=mutated_anchor)
    assert torch.equal(seeded_again, frozen_bc_probe)

    # Baseline eval at u=0: acr_vs_bc == 0.0 -> continue & saves best_model.pt at 0.55!
    d0 = trainer.on_eval(0.55, probe_batch=probe)
    assert d0.action == "continue"
    assert is_blocking_eval_decision(d0) is False
    assert d0.metrics["acr_vs_bc"] == pytest.approx(0.0)
    assert d0.metrics["saved_best"] is True
    assert wd.best_eval_wr == pytest.approx(0.55)
    assert ckpt_mgr.best_score == pytest.approx(0.55)

    # (b) Blocking action_change_rate_spike_warn (1st spike, inflated eval_wr=0.92 > 0.55):
    #     MUST block maybe_save_best AND keep watchdog.best_eval_wr == ckpt_mgr.best_score == 0.55!
    with torch.no_grad():
        model.policy_head.out.weight.mul_(-10.0)
        model.policy_head.out.bias.zero_()
    trainer.update_step = 1  # simulate intervening update

    d_spike_warn = trainer.on_eval(0.92, probe_batch=probe)
    assert d_spike_warn.action == "warn"
    assert "action_change_rate_spike_warn" in d_spike_warn.triggers
    assert is_blocking_eval_decision(d_spike_warn) is True
    assert d_spike_warn.metrics["acr_delta"] > 0.45
    assert d_spike_warn.metrics["acr_vs_bc"] > 0.50
    assert d_spike_warn.metrics["saved_best"] is False, (
        "Blocking action_change_rate_spike_warn MUST NOT overwrite best_model.pt!"
    )
    assert trainer.watchdog.best_eval_wr == pytest.approx(0.55)
    assert ckpt_mgr.best_score == pytest.approx(0.55)
    assert trainer.watchdog.best_eval_wr == pytest.approx(ckpt_mgr.best_score)

    # (c) Pure cumulative_drift_vs_bc_warn (acr_vs_bc > 0.50 with clean acr_delta <= 0.45):
    #     decision.action == 'warn', trigger present, is_blocking == False, AND maybe_save_best ADVANCES!
    with torch.no_grad():
        # Tiny perturbation from current drifted weights -> small acr_delta (<= 0.45), high acr_vs_bc (> 0.50)
        model.policy_head.out.weight.add_(0.01)
    trainer.update_step = 2

    d_drift = trainer.on_eval(0.85, probe_batch=probe)
    assert d_drift.action == "warn"
    assert "cumulative_drift_vs_bc_warn" in d_drift.triggers
    assert "action_change_rate_spike_warn" not in d_drift.triggers
    assert is_blocking_eval_decision(d_drift) is False
    assert d_drift.metrics["acr_delta"] <= 0.45
    assert d_drift.metrics["acr_vs_bc"] > 0.50
    assert d_drift.metrics["saved_best"] is True, (
        "Non-blocking cumulative_drift_vs_bc_warn MUST allow best_model.pt to advance!"
    )
    assert trainer.watchdog.best_eval_wr == pytest.approx(0.85)
    assert ckpt_mgr.best_score == pytest.approx(0.85)

    # (d) Manual rollback clears last_probe_argmax, but MUST PRESERVE frozen initial_probe_argmax!
    trainer.rollback_to_best(lr_scale=0.5)
    assert trainer.last_probe_argmax is None
    assert trainer.initial_probe_argmax is not None
    assert torch.equal(trainer.initial_probe_argmax, frozen_bc_probe)

    # Save & resume MUST preserve initial_probe_argmax cleanly as 1-D int64 Tensor!
    trainer.save_latest()
    model2 = DanKSv4Net(model_cfg, deploy_only=False)
    ref2 = DanKSv4Net(model_cfg, deploy_only=True)
    ref2.load_state_dict(ref_model.state_dict(), strict=True)
    tr2 = CSRVariableLengthPPOTrainer(
        model2,
        config=cfg,
        device=device,
        checkpoint_manager=AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0),
        ref_model=ref2,
    )
    tr2.load_latest()
    assert tr2.initial_probe_argmax is not None
    assert isinstance(tr2.initial_probe_argmax, torch.Tensor)
    assert tr2.initial_probe_argmax.dtype == torch.int64
    assert torch.equal(tr2.initial_probe_argmax, frozen_bc_probe)


# ===========================================================================
# Test 26 [Wave 5 Rev 2 #1]: opponent_bucket OracleCritic Forwarding & Regime GAE E2E
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_26_opponent_bucket_oracle_forwarding_and_regime_gae_e2e(device: str) -> None:
    """Verify trainer forwards mb.opponent_bucket (0..3) into forward_oracle_critic in BOTH
    training minibatches and post-update EV evaluation, and runs normalize_adv_by_regime=True cleanly."""
    torch.manual_seed(2626)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=2,
        normalize_adv_by_regime=True,
        min_regime_bucket_size=8,
        min_tail_steps=4,
        max_steps_per_minibatch=16,
        use_amp=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    buf = _build_synthetic_buffer(
        model,
        device,
        num_episodes=12,
        steps_per_seat=4,
        partner_modes=[0, 0, 1],
        opponent_buckets=[0, 1, 2, 3],
        lengths_pattern=[1, 4, 8, 3],
        seed=2626,
        compute_gae=False,  # let trainer run compute_per_seat_gae with normalize_by_regime=True!
    )

    seen_buckets: list[torch.Tensor] = []
    orig_forward_oracle = model.forward_oracle_critic

    def _spy_oracle(full_state, history_seq, partner_mode, opponent_bucket=None):
        assert opponent_bucket is not None, "Expected trainer to pass non-None opponent_bucket!"
        seen_buckets.append(opponent_bucket.detach().cpu())
        return orig_forward_oracle(full_state, history_seq, partner_mode, opponent_bucket)

    model.forward_oracle_critic = _spy_oracle  # type: ignore[method-assign]
    try:
        res = trainer.update(buf)
    finally:
        model.forward_oracle_critic = orig_forward_oracle  # type: ignore[method-assign]

    assert res.is_finite is True
    assert len(seen_buckets) >= 3  # minibatches across 2 epochs + post-update EV eval chunks
    all_seen = set(torch.cat(seen_buckets, dim=0).tolist())
    assert all_seen == {0, 1, 2, 3}, f"Expected all 4 opponent buckets forwarded, got {all_seen}"


# ===========================================================================
# Test 27 [Wave 5 Audit Medium]: --resume Optimizer LR & Weight-Decay Override Sync
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_27_resume_optimizer_lr_and_weight_decay_override_sync(
    device: str, tmp_path: Path
) -> None:
    """Loading a checkpoint into a trainer constructed with overridden actor_lr, actor_lr_min,
    v_pub_lr, critic_lr, weight_decay, and critic_weight_decay MUST immediately apply those
    overrides onto all 3 optimizers while preserving prior Watchdog rollback _lr_scale and
    strictly keeping 1-D no_decay param groups at weight_decay == 0.0."""
    torch.manual_seed(2727)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False)
    ckpt_dir = tmp_path / "resume_override_ckpt"
    ckpt_mgr = AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0)
    wd = TrainingWatchdog(
        WatchdogConfig(
            max_wr_drawdown=0.06,
            wr_drawdown_patience=1,
            max_rollbacks=2,
            rollback_lr_factor=0.5,
            critic_warmup_updates=0,
        )
    )

    cfg_orig = PPOConfig(
        actor_lr=4e-4,
        actor_lr_min=4e-5,
        actor_lr_warmup_updates=0,
        actor_lr_decay_updates=10,
        v_pub_lr=3e-4,
        critic_lr=5e-4,
        weight_decay=1e-4,
        critic_weight_decay=2e-4,
        critic_warmup_updates=0,
        ppo_epochs=1,
        use_amp=False,
    )
    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=cfg_orig,
        device=device,
        watchdog=wd,
        checkpoint_manager=ckpt_mgr,
    )

    # Run 4 updates, save best at u=4, then advance & trigger drawdown rollback -> _lr_scale == 0.5!
    for u in range(4):
        buf = _build_synthetic_buffer(model, device, num_episodes=4, steps_per_seat=3, seed=2700 + u)
        assert trainer.update(buf).is_finite is True
    assert trainer.on_eval(0.65).metrics["saved_best"] is True
    assert trainer.actor_updates_since_unfreeze == 4

    buf_extra = _build_synthetic_buffer(model, device, num_episodes=4, steps_per_seat=3, seed=2710)
    assert trainer.update(buf_extra).is_finite is True
    d_rb = trainer.on_eval(0.50)
    assert d_rb.action == "rollback_and_reduce_lr"
    assert math.isclose(trainer._lr_scale, 0.5, rel_tol=1e-9)
    assert trainer.actor_updates_since_unfreeze == 4

    trainer.save_latest()

    # Resume into a brand-new trainer with CLI-overridden LRs & weight decays!
    cfg_override = PPOConfig(
        actor_lr=1e-4,          # overridden from 4e-4
        actor_lr_min=1e-5,      # overridden from 4e-5
        actor_lr_warmup_updates=0,
        actor_lr_decay_updates=10,
        v_pub_lr=8e-5,          # overridden from 3e-4
        critic_lr=2e-4,         # overridden from 5e-4
        weight_decay=3e-4,      # overridden from 1e-4
        critic_weight_decay=2e-3,  # overridden from 2e-4
        critic_warmup_updates=0,
        ppo_epochs=1,
        use_amp=False,
    )
    model_res = DanKSv4Net(model_cfg, deploy_only=False)
    tr_res = CSRVariableLengthPPOTrainer(
        model_res,
        config=cfg_override,
        device=device,
        checkpoint_manager=AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0),
    )
    tr_res.load_latest()

    # Preserve prior rollback _lr_scale == 0.5 while recomputing _actor_base_lr from overridden actor_lr!
    assert math.isclose(tr_res._lr_scale, 0.5, rel_tol=1e-9)
    assert math.isclose(tr_res._actor_base_lr, 1e-4 * 0.5, rel_tol=1e-9)

    # Expected immediate scheduled actor LR at u=4 under overridden cosine curve scaled by 0.5:
    progress = 4.0 / 10.0
    exp_actor_lr = (1e-5 * 0.5) + 0.5 * (1.0 + math.cos(math.pi * progress)) * (
        (1e-4 * 0.5) - (1e-5 * 0.5)
    )
    assert math.isclose(tr_res.current_actor_lr, exp_actor_lr, rel_tol=1e-6)
    assert math.isclose(tr_res.current_v_pub_lr, 8e-5, rel_tol=1e-9)
    assert math.isclose(tr_res.current_critic_lr, 2e-4, rel_tol=1e-9)

    # Verify BOTH param groups on all 3 optimizers: exact LR, overridden decay WD, and 1-D no_decay == 0.0!
    for opt, exp_lr, exp_wd in (
        (tr_res.actor_optimizer, exp_actor_lr, 3e-4),
        (tr_res.v_pub_optimizer, 8e-5, 3e-4),
        (tr_res.critic_optimizer, 2e-4, 2e-3),
    ):
        assert len(opt.param_groups) == 2
        decay_grp, no_decay_grp = opt.param_groups[0], opt.param_groups[1]
        assert math.isclose(float(decay_grp["lr"]), exp_lr, rel_tol=1e-6)
        assert math.isclose(float(no_decay_grp["lr"]), exp_lr, rel_tol=1e-6)
        assert math.isclose(float(decay_grp["weight_decay"]), exp_wd, rel_tol=1e-9)
        assert float(no_decay_grp["weight_decay"]) == 0.0
        assert all(p.ndim >= 2 for p in decay_grp["params"])
        assert all(p.ndim < 2 for p in no_decay_grp["params"])

    # Confirm resumed update runs cleanly with the exact overridden LR!
    buf_post = _build_synthetic_buffer(model_res, device, num_episodes=4, steps_per_seat=3, seed=2799)
    res_post = tr_res.update(buf_post)
    assert res_post.is_finite is True
    assert math.isclose(res_post.actor_lr, exp_actor_lr, rel_tol=1e-6)
    assert math.isclose(res_post.v_pub_lr, 8e-5, rel_tol=1e-9)
    assert math.isclose(res_post.critic_lr, 2e-4, rel_tol=1e-9)


# ===========================================================================
# Test 28 [v4.5-League]: Sliding EMA Reference Anchor & Zero-Wild Safety
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_28_sliding_ema_ref_anchor_and_zero_wild_safety(
    device: str, tmp_path: Path
) -> None:
    """Verify ref_kl_ema_tau validation, critic-warmup freeze, exact EMA update formula,
    state_dict/checkpoint round-trip, legacy checkpoint backwards compatibility, and
    zero-wild (partner_mode == 1 only) numerical safety."""
    # 1. PPOConfig validation & serialization round-trip
    cfg_default = PPOConfig()
    assert cfg_default.ref_kl_ema_tau == 0.0
    cfg_ema = PPOConfig(ref_kl_ema_tau=0.1)
    assert PPOConfig.from_dict(cfg_ema.to_dict()) == cfg_ema
    for bad_tau in (-0.01, 1.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ref_kl_ema_tau"):
            PPOConfig(ref_kl_ema_tau=bad_tau)

    torch.manual_seed(2828)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False)
    ref_model = DanKSv4Net(model_cfg, deploy_only=True)
    ref_model.load_state_dict(model.deploy_state_dict(), strict=True)
    ref_model.eval()

    ckpt_dir = tmp_path / f"ema_ckpt_{device}"
    ckpt_mgr = AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0)
    tau = 0.1
    cfg = PPOConfig(
        actor_lr=5e-4,
        v_pub_lr=3e-4,
        critic_lr=5e-4,
        ppo_epochs=2,
        critic_warmup_updates=1,
        critic_warmup_min_updates=1,
        actor_lr_warmup_updates=0,
        ref_kl_coef=0.035,
        ref_kl_fwd_weight=0.30,
        ref_kl_ema_tau=tau,
        use_amp=False,
        shuffle_minibatches=False,
    )
    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=cfg,
        device=device,
        checkpoint_manager=ckpt_mgr,
        ref_model=ref_model,
    )

    ref_init_snap = {
        k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()
    }

    # 2. Critic warmup update (u=1): ref_model MUST remain 100% bit-identical!
    buf_w = _build_synthetic_buffer(
        model,
        device,
        num_episodes=6,
        steps_per_seat=4,
        partner_modes=[PARTNER_MODE_SELFPLAY],  # also exercises zero-wild during warmup
        seed=2801,
    )
    res_w = trainer.update(buf_w)
    assert res_w.is_finite is True
    assert res_w.in_critic_warmup is True
    assert res_w.exited_critic_warmup is True
    assert res_w.num_wild_steps == 0
    assert res_w.v_pub_loss == 0.0
    assert res_w.v_pub_ev == 0.0
    for k, orig_t in ref_init_snap.items():
        assert torch.equal(ref_model.state_dict()[k].detach().cpu(), orig_t), (
            f"ref_model tensor {k!r} moved during critic warmup!"
        )

    # 3. Unfrozen finite update (u=2, zero-wild self-play only): ref_model MUST move via exact EMA!
    v_pub_before = _snapshot_params(model.v_pub_parameters())
    buf_u2 = _build_synthetic_buffer(
        model,
        device,
        num_episodes=6,
        steps_per_seat=4,
        partner_modes=[PARTNER_MODE_SELFPLAY],
        seed=2802,
    )
    res_u2 = trainer.update(buf_u2)
    assert res_u2.is_finite is True
    assert res_u2.in_critic_warmup is False
    assert res_u2.num_wild_steps == 0
    assert res_u2.v_pub_loss == 0.0
    assert res_u2.v_pub_ev == 0.0
    assert res_u2.v_pub_grad_norm == 0.0
    assert _all_params_equal(v_pub_before, model.v_pub_parameters())

    assert ref_model.training is False
    assert all(not p.requires_grad for p in ref_model.parameters())
    trainer.assert_optimizer_disjoint()

    model_after_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    any_moved = False
    for k, ref_t in ref_model.state_dict().items():
        ref_cpu = ref_t.detach().cpu()
        if not ref_cpu.is_floating_point():
            continue
        expected = (1.0 - tau) * ref_init_snap[k] + tau * model_after_sd[k]
        assert torch.allclose(ref_cpu, expected, atol=1e-6, rtol=1e-6), (
            f"EMA mismatch on ref_model tensor {k!r}: max_diff={(ref_cpu - expected).abs().max().item()}"
        )
        if not torch.equal(ref_cpu, ref_init_snap[k]):
            any_moved = True
    assert any_moved, "Expected ref_model weights to move smoothly toward actor after unfrozen step!"

    # 4. Non-finite update MUST NOT move ref_model!
    ref_after_u2 = {
        k: v.detach().cpu().clone() for k, v in ref_model.state_dict().items()
    }
    buf_nan = _build_synthetic_buffer(model, device, num_episodes=4, steps_per_seat=3, seed=2803)
    assert buf_nan.returns is not None
    buf_nan.returns[0] = np.nan
    res_nan = trainer.update(buf_nan)
    assert res_nan.is_finite is False
    for k, snap_t in ref_after_u2.items():
        assert torch.equal(ref_model.state_dict()[k].detach().cpu(), snap_t), (
            f"ref_model tensor {k!r} mutated on non-finite update!"
        )

    # 5. state_dict() & AtomicCheckpointManager save/load MUST round-trip EMA ref_model bit-identically!
    tr_sd = trainer.state_dict()
    assert "ref_model_state_dict" in tr_sd
    trainer.save_latest()

    torch.manual_seed(9999)
    model_res = DanKSv4Net(model_cfg, deploy_only=False)
    ref_res = DanKSv4Net(model_cfg, deploy_only=True)  # deliberately different initial weights!
    assert any(
        not torch.equal(ref_res.state_dict()[k].cpu(), ref_after_u2[k])
        for k in ref_after_u2
        if ref_after_u2[k].is_floating_point()
    )
    tr_res = CSRVariableLengthPPOTrainer(
        model_res,
        config=cfg,
        device=device,
        checkpoint_manager=AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0),
        ref_model=ref_res,
    )
    tr_res.load_latest()
    assert ref_res.training is False
    assert all(not p.requires_grad for p in ref_res.parameters())
    for k, expected_t in ref_after_u2.items():
        assert torch.equal(ref_res.state_dict()[k].detach().cpu(), expected_t), (
            f"EMA ref_model tensor {k!r} did not round-trip bit-identically via load_latest()!"
        )

    # 6. Backwards compatibility: loading a legacy state_dict WITHOUT ref_model_state_dict succeeds cleanly!
    legacy_sd = {k: v for k, v in tr_sd.items() if k != "ref_model_state_dict"}
    torch.manual_seed(7777)
    ref_leg = DanKSv4Net(model_cfg, deploy_only=True)
    ref_leg_init = {k: v.detach().cpu().clone() for k, v in ref_leg.state_dict().items()}
    tr_leg = CSRVariableLengthPPOTrainer(
        DanKSv4Net(model_cfg, deploy_only=False),
        config=cfg,
        device=device,
        ref_model=ref_leg,
    )
    tr_leg.load_state_dict(legacy_sd)
    for k, orig_t in ref_leg_init.items():
        assert torch.equal(ref_leg.state_dict()[k].detach().cpu(), orig_t)

    # 7. Legacy ref_kl_ema_tau == 0.0: ref_model stays 100% frozen & excluded from state_dict!
    model_frz = DanKSv4Net(model_cfg, deploy_only=False)
    ref_frz = DanKSv4Net(model_cfg, deploy_only=True)
    ref_frz.load_state_dict(model_frz.deploy_state_dict(), strict=True)
    ref_frz_snap = {k: v.detach().cpu().clone() for k, v in ref_frz.state_dict().items()}
    tr_frz = CSRVariableLengthPPOTrainer(
        model_frz,
        config=PPOConfig(
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=1,
            ref_kl_coef=0.035,
            ref_kl_ema_tau=0.0,
            use_amp=False,
        ),
        device=device,
        ref_model=ref_frz,
    )
    buf_frz = _build_synthetic_buffer(model_frz, device, num_episodes=4, steps_per_seat=3, seed=2804)
    assert tr_frz.update(buf_frz).is_finite is True
    assert "ref_model_state_dict" not in tr_frz.state_dict()
    for k, orig_t in ref_frz_snap.items():
        assert torch.equal(ref_frz.state_dict()[k].detach().cpu(), orig_t)


# ===========================================================================
# Test 29 [v4.5-League Audit]: EMA Guard on Rollback/Halt & Best-Ref Restore
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_29_ema_ref_guard_on_rollback_halt_and_best_ref_rollback_resume(
    device: str, tmp_path: Path
) -> None:
    """Verify:
    (a) With auto_rollback_on_update=False & ref_kl_ema_tau > 0, ref_model stays 100%
        bit-identical when watchdog returns rollback_and_reduce_lr OR halt.
    (b) Multi-step EMA drift followed by save/resume and _perform_rollback() restores
        ref_model bit-identically back to the best_model epoch's EMA anchor (plus fallback
        to restored best_model deploy weights when best_ref snapshot is absent)."""
    torch.manual_seed(2929)
    model_cfg = _compact_model_config()

    # Part A: auto_rollback_on_update=False + real Watchdog rollback_and_reduce_lr & halt -> ZERO EMA drift!
    model_guard = DanKSv4Net(model_cfg, deploy_only=False)
    ref_guard = DanKSv4Net(model_cfg, deploy_only=True)
    ref_guard.load_state_dict(model_guard.deploy_state_dict(), strict=True)
    ref_guard_snap = {k: v.detach().cpu().clone() for k, v in ref_guard.state_dict().items()}

    wd_guard = TrainingWatchdog(
        WatchdogConfig(
            critic_warmup_updates=0,
            min_critic_ev=0.999999,  # guaranteed EV floor breach on synthetic random targets
            ev_patience=1,
            max_rollbacks=1,
        )
    )
    tr_guard = CSRVariableLengthPPOTrainer(
        model_guard,
        config=PPOConfig(
            actor_lr=5e-4,
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=1,
            ref_kl_coef=0.035,
            ref_kl_ema_tau=0.20,
            auto_rollback_on_update=False,  # production train_rl_v4.py setting!
            use_amp=False,
        ),
        device=device,
        watchdog=wd_guard,
        ref_model=ref_guard,
    )

    # Update 1 triggers rollback_and_reduce_lr (1st rollback of budget=1)
    buf_g1 = _build_synthetic_buffer(
        model_guard, device, num_episodes=4, steps_per_seat=3, learnable_value_signal=False, seed=2901
    )
    r_g1 = tr_guard.update(buf_g1)
    assert r_g1.is_finite is True
    assert r_g1.watchdog_decision.action == "rollback_and_reduce_lr"
    for k, orig_t in ref_guard_snap.items():
        assert torch.equal(ref_guard.state_dict()[k].detach().cpu(), orig_t), (
            f"ref_model tensor {k!r} drifted on rollback_and_reduce_lr with auto_rollback_on_update=False!"
        )

    # Update 2 triggers halt (max_rollbacks_exceeded)
    buf_g2 = _build_synthetic_buffer(
        model_guard, device, num_episodes=4, steps_per_seat=3, learnable_value_signal=False, seed=2902
    )
    r_g2 = tr_guard.update(buf_g2)
    assert r_g2.is_finite is True
    assert r_g2.watchdog_decision.action == "halt"
    for k, orig_t in ref_guard_snap.items():
        assert torch.equal(ref_guard.state_dict()[k].detach().cpu(), orig_t), (
            f"ref_model tensor {k!r} drifted on halt with auto_rollback_on_update=False!"
        )

    # Part B: Multi-step EMA drift -> save best -> drift further -> save/resume -> rollback restores best ref_model!
    model_rb = DanKSv4Net(model_cfg, deploy_only=False)
    ref_rb = DanKSv4Net(model_cfg, deploy_only=True)
    ref_rb.load_state_dict(model_rb.deploy_state_dict(), strict=True)

    ckpt_dir = tmp_path / f"ema_rb_ckpt_{device}"
    ckpt_mgr = AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0)
    wd_rb = TrainingWatchdog(
        WatchdogConfig(
            max_wr_drawdown=0.06,
            wr_drawdown_patience=1,
            max_rollbacks=2,
            rollback_lr_factor=0.5,
            critic_warmup_updates=0,
            min_critic_ev=-10.0,
        )
    )
    cfg_rb = PPOConfig(
        actor_lr=1e-3,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=2,
        ref_kl_coef=0.035,
        ref_kl_ema_tau=0.25,
        auto_rollback_on_update=False,
        use_amp=False,
        shuffle_minibatches=False,
    )
    tr_rb = CSRVariableLengthPPOTrainer(
        model_rb,
        config=cfg_rb,
        device=device,
        watchdog=wd_rb,
        checkpoint_manager=ckpt_mgr,
        ref_model=ref_rb,
    )

    # Step 1: advance actor + EMA ref_model, then save best at eval_wr=0.65
    buf1 = _build_synthetic_buffer(model_rb, device, num_episodes=6, steps_per_seat=4, seed=2911)
    assert tr_rb.update(buf1).is_finite is True
    d_best = tr_rb.on_eval(0.65)
    assert d_best.metrics["saved_best"] is True
    ref_at_best = {k: v.detach().cpu().clone() for k, v in ref_rb.state_dict().items()}

    # Steps 2 & 3: drift actor & EMA ref_model further away from ref_at_best
    for s_i in (2912, 2913):
        buf_d = _build_synthetic_buffer(model_rb, device, num_episodes=6, steps_per_seat=4, seed=s_i)
        assert tr_rb.update(buf_d).is_finite is True
    ref_drifted = {k: v.detach().cpu().clone() for k, v in ref_rb.state_dict().items()}
    assert any(
        not torch.equal(ref_drifted[k], ref_at_best[k])
        for k in ref_at_best
        if ref_at_best[k].is_floating_point()
    )

    # Save & resume into brand-new trainer (must preserve BOTH ref_model_state_dict & best_ref_model_state_dict!)
    tr_sd = tr_rb.state_dict()
    assert "best_ref_model_state_dict" in tr_sd and tr_sd["best_ref_model_state_dict"] is not None
    tr_rb.save_latest()

    model_res = DanKSv4Net(model_cfg, deploy_only=False)
    ref_res = DanKSv4Net(model_cfg, deploy_only=True)
    tr_res = CSRVariableLengthPPOTrainer(
        model_res,
        config=cfg_rb,
        device=device,
        watchdog=TrainingWatchdog(
            WatchdogConfig(
                max_wr_drawdown=0.06,
                wr_drawdown_patience=1,
                max_rollbacks=2,
                rollback_lr_factor=0.5,
                critic_warmup_updates=0,
                min_critic_ev=-10.0,
            )
        ),
        checkpoint_manager=AtomicCheckpointManager(local_dir=ckpt_dir, min_delta=0.0),
        ref_model=ref_res,
    )
    tr_res.load_latest()
    for k, drifted_t in ref_drifted.items():
        assert torch.equal(ref_res.state_dict()[k].detach().cpu(), drifted_t)

    # Trigger drawdown rollback on resumed trainer -> MUST restore ref_model bit-identically to ref_at_best!
    d_rb = tr_res.on_eval(0.50)
    assert d_rb.action == "rollback_and_reduce_lr"
    assert d_rb.metrics["rolled_back"] is True
    assert d_rb.metrics["ref_model_restored"] is True
    assert ref_res.training is False
    assert all(not p.requires_grad for p in ref_res.parameters())
    for k, best_t in ref_at_best.items():
        assert torch.equal(ref_res.state_dict()[k].detach().cpu(), best_t), (
            f"ref_model tensor {k!r} was not restored to best_model epoch EMA anchor on rollback!"
        )

    # Fallback path: when _best_ref_model_state_dict is None, rollback syncs ref_model from restored best_model
    tr_res._best_ref_model_state_dict = None
    with torch.no_grad():
        for p in ref_res.parameters():
            p.add_(1.234)
    rb_manual = tr_res.rollback_to_best(lr_scale=0.5)
    assert rb_manual["weights_restored"] is True
    assert rb_manual["ref_model_restored"] is True
    assert ref_res.training is False
    assert all(not p.requires_grad for p in ref_res.parameters())
    restored_model_sd = model_res.state_dict()
    for k, ref_t in ref_res.state_dict().items():
        assert torch.equal(ref_t.detach().cpu(), restored_model_sd[k].detach().cpu())
