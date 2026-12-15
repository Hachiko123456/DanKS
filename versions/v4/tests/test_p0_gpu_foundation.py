"""Phase P0 GPU Foundation & PPO Trainer Optimizer test suite.

Covers:
  1. Hardware-aware AMP dtype selection (`amp_utils`) across L4/A100/T4/V100/Pascal/CPU,
     Layer 2 `loss=NaN` injection with ZERO mutation to weights & AdamW moments, and
     simulated T4 FP16 `GradScaler` benign grad overflow backoff without Watchdog halt.
  2. GPU-resident `CSRRolloutBuffer` slicing vs CPU streaming equivalence (`max_abs_diff < 1e-5`)
     plus low-VRAM (< 10 GB) automatic fallback to CPU streaming.
  3. Strict `float32` `ref_log_probs` cache across 4 shuffled variable-length CSR epochs vs
     uncached baseline (`max_abs_diff < 1e-6`), single `ref_model.forward_public` call per
     update, and hard identity bound `z == z_ref => ref_kl, ref_kl_rev, ref_kl_fwd < 1e-7`.
  4. `PrivilegedOracleCritic.debug_checks` toggle, Layer 1 CPU discrete index validation,
     CUDA `AdamW(fused=True)` verification, and L4 minibatch preset updates.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import warnings

import numpy as np
import pytest
import torch

_V4_ROOT = Path(__file__).resolve().parents[1]
if str(_V4_ROOT) not in sys.path:
    sys.path.insert(0, str(_V4_ROOT))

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
from DanKS_v4.model import amp_utils  # noqa: E402
from DanKS_v4.model.network import DanKSv4Net, ModelConfig  # noqa: E402
from DanKS_v4.rl import csr_buffer as csr_buffer_mod  # noqa: E402
from DanKS_v4.rl.csr_buffer import (  # noqa: E402
    CSRRolloutBuffer,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v4.rl.csr_ops import segment_sample  # noqa: E402
from DanKS_v4.rl.ppo_trainer import CSRVariableLengthPPOTrainer, PPOConfig  # noqa: E402
from DanKS_v4.rl.train_rl_v4 import make_preset_config  # noqa: E402

DEVICES: list[str] = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _compact_model_config() -> ModelConfig:
    return ModelConfig(
        d_model=64,
        d_action=32,
        state_hidden_dim=64,
        state_res_hidden_dim=64,
        state_num_res_blocks=1,
        history_gru_hidden=32,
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
        oracle_hidden_dim=64,
        oracle_res_hidden_dim=64,
        oracle_num_res_blocks=1,
        oracle_head_hidden=32,
    )


def _snapshot_params(params: list[torch.nn.Parameter]) -> list[torch.Tensor]:
    return [p.detach().cpu().clone() for p in params]


def _all_params_equal(
    before: list[torch.Tensor],
    params: list[torch.nn.Parameter],
) -> bool:
    return all(torch.equal(b, p.detach().cpu()) for b, p in zip(before, params))


def _max_param_abs_diff(
    params_a: list[torch.nn.Parameter],
    params_b: list[torch.nn.Parameter],
) -> float:
    max_diff = 0.0
    for pa, pb in zip(params_a, params_b):
        d = float((pa.detach().float() - pb.detach().float()).abs().max().item())
        if d > max_diff:
            max_diff = d
    return max_diff


def _snapshot_optimizer_states(
    trainer: CSRVariableLengthPPOTrainer,
) -> dict[str, list[dict[str, torch.Tensor]]]:
    snap: dict[str, list[dict[str, torch.Tensor]]] = {}
    for name, opt in (
        ("actor", trainer.actor_optimizer),
        ("v_pub", trainer.v_pub_optimizer),
        ("critic", trainer.critic_optimizer),
    ):
        entries: list[dict[str, torch.Tensor]] = []
        for group in opt.param_groups:
            for p in group["params"]:
                st = opt.state.get(p)
                if isinstance(st, dict):
                    entries.append(
                        {
                            k: v.detach().cpu().clone()
                            for k, v in st.items()
                            if isinstance(v, torch.Tensor)
                        }
                    )
                else:
                    entries.append({})
        snap[name] = entries
    return snap


def _build_synthetic_buffer(
    model: DanKSv4Net,
    device: str | torch.device,
    *,
    num_episodes: int = 8,
    steps_per_seat: int = 4,
    partner_modes: list[int] | None = None,
    opponent_buckets: list[int] | None = None,
    lengths_pattern: list[int] | None = None,
    seed: int = 123,
    temperature: float = 1.0,
) -> CSRRolloutBuffer:
    rng = np.random.default_rng(seed)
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
    modes = (
        partner_modes
        if partner_modes is not None
        else [PARTNER_MODE_WILD, PARTNER_MODE_WILD, PARTNER_MODE_SELFPLAY]
    )
    buckets = opponent_buckets if opponent_buckets is not None else [0, 1, 2, 3]
    lens_pat = (
        lengths_pattern
        if lengths_pattern is not None
        else [1, 4, 12, 2, 18, 7, 1, 9]
    )

    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    torch_gen = torch.Generator(device=dev)
    torch_gen.manual_seed(seed + 1000)

    step_counter = 0
    try:
        with torch.no_grad():
            for ep in range(num_episodes):
                pm = modes[ep % len(modes)]
                ob = buckets[ep % len(buckets)]
                seats = [0] if pm == PARTNER_MODE_WILD else [0, 2]
                terminal_r = float(rng.choice([-1.0, -0.5, 0.5, 1.0]))
                for seat in seats:
                    for t in range(steps_per_seat):
                        n_act = int(lens_pat[step_counter % len(lens_pat)])
                        step_counter += 1
                        st = rng.standard_normal(STATE_DIM).astype(np.float32) * 0.4
                        hist = (
                            rng.standard_normal((HISTORY_LEN, HISTORY_DIM)).astype(
                                np.float32
                            )
                            * 0.4
                        )
                        fs = rng.standard_normal(FULL_STATE_DIM).astype(np.float32) * 0.4
                        acts = (
                            rng.standard_normal((n_act, ACTION_DIM)).astype(np.float32)
                            * 0.4
                        )

                        st_t = torch.from_numpy(st).unsqueeze(0).to(dev)
                        hist_t = torch.from_numpy(hist).unsqueeze(0).to(dev)
                        fs_t = torch.from_numpy(fs).unsqueeze(0).to(dev)
                        acts_t = torch.from_numpy(acts).to(dev)
                        offs_t = torch.tensor([0, n_act], dtype=torch.int64, device=dev)
                        pm_t = torch.tensor([pm], dtype=torch.int64, device=dev)
                        ob_t = torch.tensor([ob], dtype=torch.int64, device=dev)

                        pub = model.forward_public(
                            st_t, hist_t, acts_t, offs_t, return_belief=False
                        )
                        v_star = model.forward_oracle_critic(fs_t, hist_t, pm_t, ob_t)
                        if n_act == 1:
                            chosen_idx = 0
                            old_lp = 0.0
                        else:
                            chosen_t, lp_t = segment_sample(
                                pub.flat_logits.float(),
                                offs_t,
                                temperature=float(temperature),
                                generator=torch_gen,
                            )
                            chosen_idx = int(chosen_t[0].item())
                            old_lp = float(lp_t[0].item())

                        b_raw = rng.random((BELIEF_SEATS, BELIEF_CATS)).astype(np.float32)
                        b_dist = b_raw / np.maximum(
                            b_raw.sum(axis=0, keepdims=True), 1e-8
                        )
                        b_mask = (rng.random(BELIEF_CATS) > 0.25).astype(np.float32)
                        b_bombs = (rng.random(BELIEF_BOMB_DIM) > 0.5).astype(np.float32)

                        is_done = t == steps_per_seat - 1
                        r = terminal_r if is_done else 0.0
                        buf.add(
                            action_feats=acts,
                            state_feats=st,
                            history=hist,
                            full_state=fs,
                            partner_mode=pm,
                            episode_id=ep,
                            seat_id=seat,
                            chosen_local_idx=chosen_idx,
                            old_logp=old_lp,
                            old_value=float(v_star[0].item()),
                            reward=r,
                            done=is_done,
                            belief_dist=b_dist,
                            belief_mask=b_mask,
                            belief_bombs=b_bombs,
                            opponent_bucket=ob,
                        )
    finally:
        model.train(was_training)

    buf.finalize()
    buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95, normalize_adv=True)
    return buf


# ===========================================================================
# Test 1: AMP Hardware Matrix, Layer 2 NaN Zero-Mutation, & T4 FP16 Backoff
# ===========================================================================


def test_1a_amp_dtype_selection_and_resolve_config_matrix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify select_amp_dtype & resolve_amp_config across L4, A100, T4, V100, Pascal, and CPU."""
    # CPU -> always FP32, AMP disabled, no GradScaler
    assert amp_utils.get_cuda_capability("cpu") is None
    assert amp_utils.select_amp_dtype("cpu") == torch.float32
    assert amp_utils.amp_needs_grad_scaler("cpu", torch.float16) is False
    assert amp_utils.resolve_amp_config("cpu", use_amp=True, requested_dtype="auto") == (
        False,
        torch.float32,
        False,
    )

    # Simulated GPU capabilities matrix
    cases = [
        ("L4", (8, 9), torch.bfloat16, (True, torch.bfloat16, False)),
        ("A100", (8, 0), torch.bfloat16, (True, torch.bfloat16, False)),
        ("T4", (7, 5), torch.float16, (True, torch.float16, True)),
        ("V100", (7, 0), torch.float16, (True, torch.float16, True)),
        ("Pascal", (6, 1), torch.float32, (False, torch.float32, False)),
    ]
    for label, cap, expected_auto_dtype, expected_auto_cfg in cases:
        monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev, c=cap: c)
        got_dtype = amp_utils.select_amp_dtype("cuda")
        assert got_dtype == expected_auto_dtype, f"{label} ({cap}): got {got_dtype}"
        got_cfg = amp_utils.resolve_amp_config(
            "cuda", use_amp=True, requested_dtype="auto"
        )
        assert got_cfg == expected_auto_cfg, f"{label} ({cap}): got {got_cfg}"
        assert amp_utils.amp_needs_grad_scaler("cuda", torch.float16) is True
        assert amp_utils.amp_needs_grad_scaler("cuda", torch.bfloat16) is False
        assert amp_utils.amp_needs_grad_scaler("cuda", torch.float32) is False
        assert amp_utils.resolve_amp_config(
            "cuda", use_amp=False, requested_dtype="auto"
        ) == (False, torch.float32, False)

    # Backward-compatible warning + fallback on T4 (7, 5) when requesting bfloat16
    monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev: (7, 5))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t4_bf16_cfg = amp_utils.resolve_amp_config(
            "cuda", use_amp=True, requested_dtype="bfloat16"
        )
    assert t4_bf16_cfg == (True, torch.float16, True)
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)

    # Explicit invalid requested_dtype raises ValueError
    with pytest.raises(ValueError):
        amp_utils.resolve_amp_config("cuda", use_amp=True, requested_dtype="float8")


def _layer2_modes() -> list[tuple[str, bool, str]]:
    modes: list[tuple[str, bool, str]] = [("cpu", False, "auto")]
    if torch.cuda.is_available():
        modes.append(("cuda", True, "bfloat16"))
        modes.append(("cuda", True, "float16"))
    return modes


@pytest.mark.parametrize("device,use_amp,amp_dtype", _layer2_modes())
def test_1b_layer2_nan_injection_zero_weight_and_adamw_state_corruption(
    device: str,
    use_amp: bool,
    amp_dtype: str,
) -> None:
    """Layer 2 loss=NaN injection MUST abort via _abort_non_finite with ZERO mutation to
    model weights AND ZERO mutation to AdamW exp_avg / exp_avg_sq / step."""
    torch.manual_seed(101)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=2,
        max_steps_per_minibatch=8,
        min_tail_steps=0,
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        shuffle_minibatches=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device=device)

    # 1. Run one clean update so ALL 3 AdamW optimizers have populated non-zero exp_avg / exp_avg_sq!
    buf = _build_synthetic_buffer(model, device, num_episodes=6, steps_per_seat=4, seed=101)
    res_clean = trainer.update(buf)
    assert res_clean.is_finite is True
    assert trainer.update_step == 1
    for opt in (trainer.actor_optimizer, trainer.v_pub_optimizer, trainer.critic_optimizer):
        assert len(opt.state) > 0
        assert any(
            float(st["exp_avg"].abs().sum().item()) > 0.0
            and float(st["exp_avg_sq"].abs().sum().item()) > 0.0
            for st in opt.state.values()
        )

    # 2. Snapshot weights, AdamW exp_avg/exp_avg_sq/step, update_step, and GradScaler scale.
    all_params = list(model.parameters())
    weights_before = _snapshot_params(all_params)
    opt_states_before = _snapshot_optimizer_states(trainer)
    step_before = trainer.update_step
    scale_before = float(trainer.scaler.get_scale())

    # 3. Inject Layer 2 NaN directly into policy_head output (causes NaN policy_logits & total_loss).
    def _nan_forward_hook(_mod, _inp, out):
        poisoned = out.clone()
        poisoned.view(-1)[0] = float("nan")
        return poisoned

    handle = model.policy_head.out.register_forward_hook(_nan_forward_hook)
    try:
        res_nan = trainer.update(buf)
    finally:
        handle.remove()

    # 4. Verify immediate Watchdog halt, zero weight drift, zero AdamW state corruption!
    assert res_nan.is_finite is False
    assert res_nan.watchdog_decision.action == "halt"
    assert res_nan.non_finite_reason == "policy_logits"
    assert trainer.update_step == step_before
    assert all(p.grad is None for p in all_params)
    assert _all_params_equal(weights_before, all_params), "Model weights mutated on Layer 2 NaN!"

    opt_states_after = _snapshot_optimizer_states(trainer)
    for opt_name in ("actor", "v_pub", "critic"):
        assert len(opt_states_after[opt_name]) == len(opt_states_before[opt_name])
        for st_b, st_a in zip(opt_states_before[opt_name], opt_states_after[opt_name]):
            assert set(st_b.keys()) == set(st_a.keys())
            for k in st_b:
                assert torch.equal(st_b[k], st_a[k]), (
                    f"AdamW {opt_name} state[{k!r}] mutated on Layer 2 NaN!"
                )
    if trainer.scaler_enabled:
        assert float(trainer.scaler.get_scale()) == pytest.approx(scale_before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for T4 FP16 GradScaler test")
def test_1c_t4_fp16_grad_scaler_benign_overflow_skips_and_halves_scale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulated T4 (7, 5) FP16 + GradScaler benign grad overflow MUST skip the step,
    halve GradScaler scale, keep weights/AdamW clean, and NOT trigger Watchdog halt."""
    monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev: (7, 5))

    torch.manual_seed(103)
    model = DanKSv4Net(_compact_model_config(), deploy_only=False)
    cfg = PPOConfig(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=2,
        max_steps_per_minibatch=8,
        min_tail_steps=0,
        use_amp=True,
        amp_dtype="auto",  # auto-selects FP16 + GradScaler on simulated T4 (7, 5)!
        shuffle_minibatches=False,
    )
    trainer = CSRVariableLengthPPOTrainer(model, config=cfg, device="cuda")
    assert trainer.amp_enabled is True
    assert trainer.amp_torch_dtype == torch.float16
    assert trainer.scaler_enabled is True

    buf = _build_synthetic_buffer(model, "cuda", num_episodes=6, steps_per_seat=4, seed=103)
    scale_before = float(trainer.scaler.get_scale())

    # Inject a single benign +inf gradient overflow on minibatch #1 while forward losses are finite.
    overflow_fired = {"count": 0}

    def _benign_inf_grad_hook(grad: torch.Tensor) -> torch.Tensor:
        if overflow_fired["count"] == 0:
            overflow_fired["count"] += 1
            out = grad.clone()
            out.view(-1)[0] = float("inf")
            return out
        return grad

    assert model.oracle_critic is not None
    handle = model.oracle_critic.out.weight.register_hook(_benign_inf_grad_hook)
    try:
        res = trainer.update(buf)
    finally:
        handle.remove()

    assert overflow_fired["count"] == 1
    assert res.is_finite is True
    assert res.scaler_skipped_minibatches == 1
    assert res.watchdog_decision.action != "halt", (
        f"Benign T4 FP16 grad overflow falsely triggered Watchdog halt: {res.watchdog_decision}"
    )
    assert float(trainer.scaler.get_scale()) == pytest.approx(scale_before * 0.5)
    assert trainer.update_step == 1
    assert all(torch.isfinite(p).all() for p in model.parameters())


# ===========================================================================
# Test 2: GPU-Resident CSRRolloutBuffer Equivalence & Low-VRAM Auto Fallback
# ===========================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU-resident buffer test")
def test_2_gpu_resident_buffer_equivalence_and_low_vram_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GPU-resident CSR slicing matches CPU streaming across 4 shuffled epochs
    (minibatch bit-equality, loss & updated weights max_abs_diff < 1e-5) and auto falls
    back cleanly to CPU streaming when free VRAM < 10 GB."""
    torch.manual_seed(202)
    model_cfg = _compact_model_config()
    model_gpu = DanKSv4Net(model_cfg, deploy_only=False)
    model_cpu = copy.deepcopy(model_gpu)

    buf = _build_synthetic_buffer(
        model_gpu,
        "cuda",
        num_episodes=10,
        steps_per_seat=4,
        lengths_pattern=[1, 4, 15, 2, 27, 7, 1, 11],
        seed=202,
    )

    # Part A: Exact minibatch equivalence (including flat float32 ref_log_probs) across 4 shuffled epochs!
    fake_ref_lp = torch.randn(buf.total_action_tokens, dtype=torch.float32, device="cuda")
    for epoch_seed in range(4):
        mbs_gpu = list(
            buf.iter_action_budget_minibatches(
                max_action_tokens=160,
                max_steps=16,
                shuffle=True,
                seed=700 + epoch_seed,
                device="cuda",
                min_tail_steps=4,
                gpu_resident=True,
                ref_log_probs=fake_ref_lp,
            )
        )
        mbs_cpu = list(
            buf.iter_action_budget_minibatches(
                max_action_tokens=160,
                max_steps=16,
                shuffle=True,
                seed=700 + epoch_seed,
                device="cuda",
                min_tail_steps=4,
                gpu_resident=False,
                ref_log_probs=fake_ref_lp,
            )
        )
        assert len(mbs_gpu) == len(mbs_cpu) >= 2
        for mg, mc in zip(mbs_gpu, mbs_cpu):
            assert torch.equal(mg.step_indices, mc.step_indices)
            assert torch.equal(mg.offsets, mc.offsets)
            assert torch.equal(mg.lengths, mc.lengths)
            assert torch.equal(mg.flat_actions, mc.flat_actions)
            assert torch.equal(mg.state_feats, mc.state_feats)
            assert torch.equal(mg.history, mc.history)
            assert torch.equal(mg.full_state, mc.full_state)
            assert torch.equal(mg.partner_mode, mc.partner_mode)
            assert torch.equal(mg.opponent_bucket, mc.opponent_bucket)  # type: ignore[arg-type]
            assert torch.equal(mg.advantages, mc.advantages)  # type: ignore[arg-type]
            assert torch.equal(mg.returns, mc.returns)  # type: ignore[arg-type]
            assert mg.ref_log_probs is not None and mc.ref_log_probs is not None
            assert torch.equal(mg.ref_log_probs, mc.ref_log_probs)
            assert mg.num_decision_steps == mc.num_decision_steps
            assert mg.num_wild_steps == mc.num_wild_steps

    # Part B: Full 4-epoch shuffled trainer update equivalence (max_abs_diff < 1e-5)!
    common_kwargs = dict(
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=4,
        max_action_tokens=200,
        max_steps_per_minibatch=16,
        min_tail_steps=4,
        shuffle_minibatches=True,
        minibatch_seed=2026,
        use_amp=False,
        target_kl=None,
    )
    tr_gpu = CSRVariableLengthPPOTrainer(
        model_gpu,
        config=PPOConfig(**common_kwargs, gpu_resident_buffer=True),
        device="cuda",
    )
    tr_cpu = CSRVariableLengthPPOTrainer(
        model_cpu,
        config=PPOConfig(**common_kwargs, gpu_resident_buffer=False),
        device="cuda",
    )

    res_gpu = tr_gpu.update(buf)
    assert tr_gpu.last_update_used_gpu_resident is True
    assert buf.is_gpu_resident is False  # cleanly released after update!

    res_cpu = tr_cpu.update(buf)
    assert tr_cpu.last_update_used_gpu_resident is False

    assert res_gpu.is_finite is True and res_cpu.is_finite is True
    for field_name in (
        "policy_loss",
        "critic_loss",
        "v_pub_loss",
        "belief_loss",
        "norm_entropy",
        "approx_kl",
    ):
        diff = abs(float(getattr(res_gpu, field_name)) - float(getattr(res_cpu, field_name)))
        assert diff < 1e-5, f"{field_name} mismatch: gpu={getattr(res_gpu, field_name)} cpu={getattr(res_cpu, field_name)}"

    w_diff = _max_param_abs_diff(list(model_gpu.parameters()), list(model_cpu.parameters()))
    assert w_diff < 1e-5, f"GPU-resident vs CPU-streaming weight max_abs_diff={w_diff:.3e}"

    # Part C: Low-VRAM auto fallback branch (free_vram < 10 GB -> CPU streaming; >= 10 GB -> GPU resident)
    monkeypatch.setattr(csr_buffer_mod, "get_cuda_free_memory_gb", lambda _dev: 4.5)
    assert buf.to_gpu_resident("cuda", min_free_gb=10.0, force=False) is False
    assert buf.is_gpu_resident is False

    tr_auto = CSRVariableLengthPPOTrainer(
        copy.deepcopy(model_cpu),
        config=PPOConfig(**common_kwargs, gpu_resident_buffer=None, gpu_resident_min_free_gb=10.0),
        device="cuda",
    )
    res_low = tr_auto.update(buf)
    assert res_low.is_finite is True
    assert tr_auto.last_update_used_gpu_resident is False

    monkeypatch.setattr(csr_buffer_mod, "get_cuda_free_memory_gb", lambda _dev: 18.0)
    res_high = tr_auto.update(buf)
    assert res_high.is_finite is True
    assert tr_auto.last_update_used_gpu_resident is True
    assert buf.is_gpu_resident is False


# ===========================================================================
# Test 3: float32 ref_log_probs Cache Across 4 Shuffled Epochs & Identity KL
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_3_ref_log_probs_fp32_cache_parity_single_call_and_zero_kl(device: str) -> None:
    """Verify:
    (a) 4 shuffled variable-length CSR epochs with cache_ref_log_probs=True vs False match
        within max_abs_diff < 1e-6 while invoking ref_model.forward_public ONLY ONCE per update!
    (b) Cached ref_log_probs tensor is strictly torch.float32.
    (c) Hard identity assertion: z == z_ref => ref_kl < 1e-7, ref_kl_rev < 1e-7, ref_kl_fwd < 1e-7
        across FP32 (CPU & CUDA) and CUDA BF16 / FP16 AMP!
    """
    torch.manual_seed(303)
    model_cfg = _compact_model_config()
    base_model = DanKSv4Net(model_cfg, deploy_only=False)
    ref_model_a = DanKSv4Net(model_cfg, deploy_only=True)
    ref_model_a.load_state_dict(base_model.deploy_state_dict(), strict=True)
    ref_model_b = copy.deepcopy(ref_model_a)

    # Perturb policy_head so ref_kl (both reverse and forward) is substantial & active.
    model_cached = copy.deepcopy(base_model)
    with torch.no_grad():
        model_cached.policy_head.out.weight.mul_(-3.0)
        model_cached.policy_head.out.weight.add_(0.2)
    model_uncached = copy.deepcopy(model_cached)

    buf = _build_synthetic_buffer(
        model_cached,
        device,
        num_episodes=8,
        steps_per_seat=4,
        lengths_pattern=[1, 3, 9, 17, 2, 11, 1, 6],
        seed=303,
        temperature=0.80,
    )

    common_cfg = dict(
        actor_lr=2e-4,
        critic_warmup_updates=0,
        actor_lr_warmup_updates=0,
        ppo_epochs=4,
        max_action_tokens=200,
        max_steps_per_minibatch=12,
        min_tail_steps=2,
        shuffle_minibatches=True,
        minibatch_seed=909,
        rollout_temperature=0.80,
        ref_kl_coef=0.25,
        ref_kl_fwd_weight=0.25,
        target_kl=None,
        use_amp=False,
        gpu_resident_buffer=False,
    )
    tr_cached = CSRVariableLengthPPOTrainer(
        model_cached,
        config=PPOConfig(**common_cfg, cache_ref_log_probs=True),
        device=device,
        ref_model=ref_model_a,
    )
    tr_uncached = CSRVariableLengthPPOTrainer(
        model_uncached,
        config=PPOConfig(**common_cfg, cache_ref_log_probs=False),
        device=device,
        ref_model=ref_model_b,
    )

    # Spy on ref_model.forward_public call counts
    cached_calls = {"n": 0}
    orig_ref_a = ref_model_a.forward_public

    def _spy_ref_a(*args, **kwargs):
        cached_calls["n"] += 1
        return orig_ref_a(*args, **kwargs)

    uncached_calls = {"n": 0}
    orig_ref_b = ref_model_b.forward_public

    def _spy_ref_b(*args, **kwargs):
        uncached_calls["n"] += 1
        return orig_ref_b(*args, **kwargs)

    ref_model_a.forward_public = _spy_ref_a  # type: ignore[method-assign]
    ref_model_b.forward_public = _spy_ref_b  # type: ignore[method-assign]

    prev_threads = torch.get_num_threads()
    if device == "cpu":
        torch.set_num_threads(1)
    try:
        res_c = tr_cached.update(buf)
        res_u = tr_uncached.update(buf)
    finally:
        ref_model_a.forward_public = orig_ref_a  # type: ignore[method-assign]
        ref_model_b.forward_public = orig_ref_b  # type: ignore[method-assign]
        if device == "cpu":
            torch.set_num_threads(prev_threads)

    assert res_c.is_finite is True and res_u.is_finite is True
    assert tr_cached.last_update_cached_ref_log_probs is True
    assert tr_uncached.last_update_cached_ref_log_probs is False
    assert cached_calls["n"] == 1, (
        f"Expected ref_model.forward_public called ONLY once per update, got {cached_calls['n']}"
    )
    assert uncached_calls["n"] >= 4 * 2, (
        f"Expected uncached ref_model.forward_public called across all 4 epochs, got {uncached_calls['n']}"
    )

    for metric in ("policy_loss", "ref_kl", "ref_kl_rev", "ref_kl_fwd", "norm_entropy", "approx_kl"):
        diff = abs(float(getattr(res_c, metric)) - float(getattr(res_u, metric)))
        assert diff < 1e-6, f"Cached vs uncached {metric} diff={diff:.3e}"

    w_diff = _max_param_abs_diff(
        list(model_cached.parameters()), list(model_uncached.parameters())
    )
    assert w_diff < 1e-6, f"Cached vs uncached weight max_abs_diff={w_diff:.3e}"

    # Verify _precompute_ref_log_probs returns strict float32 even under CUDA AMP!
    amp_check_modes: list[tuple[bool, str]] = [(False, "auto")]
    if device == "cuda":
        amp_check_modes.extend([(True, "bfloat16"), (True, "float16")])

    for use_amp_m, amp_dt in amp_check_modes:
        m_id = copy.deepcopy(base_model)
        ref_id = DanKSv4Net(model_cfg, deploy_only=True)
        ref_id.load_state_dict(m_id.deploy_state_dict(), strict=True)
        tr_id = CSRVariableLengthPPOTrainer(
            m_id,
            config=PPOConfig(
                critic_warmup_updates=0,
                actor_lr_warmup_updates=0,
                ppo_epochs=1,
                ent_coef=0.0,
                belief_coef=0.0,
                v_pub_coef=0.0,
                critic_coef=0.0,
                ref_kl_coef=0.3,
                ref_kl_fwd_weight=0.25,
                target_kl=None,
                max_action_tokens=100_000,
                max_steps_per_minibatch=10_000,
                use_amp=use_amp_m,
                amp_dtype=amp_dt,
                cache_ref_log_probs=True,
                shuffle_minibatches=False,
            ),
            device=device,
            ref_model=ref_id,
        )
        ref_lp_t, nf_reason = tr_id._precompute_ref_log_probs(buf)
        assert nf_reason is None and ref_lp_t is not None
        assert ref_lp_t.dtype == torch.float32, (
            f"ref_log_probs cache MUST be float32 under ({use_amp_m}, {amp_dt}), got {ref_lp_t.dtype}"
        )

        buf_id = _build_synthetic_buffer(
            m_id, device, num_episodes=6, steps_per_seat=4, lengths_pattern=[1, 4, 9, 12], seed=333
        )
        assert buf_id.advantages is not None
        buf_id.advantages[:] = 0.0
        res_id = tr_id.update(buf_id)
        assert res_id.is_finite is True
        assert 0.0 <= res_id.ref_kl < 1e-7, f"({device}, {use_amp_m}, {amp_dt}) ref_kl={res_id.ref_kl}"
        assert 0.0 <= res_id.ref_kl_rev < 1e-7, (
            f"({device}, {use_amp_m}, {amp_dt}) ref_kl_rev={res_id.ref_kl_rev}"
        )
        assert 0.0 <= res_id.ref_kl_fwd < 1e-7, (
            f"({device}, {use_amp_m}, {amp_dt}) ref_kl_fwd={res_id.ref_kl_fwd}"
        )


# ===========================================================================
# Test 4: OracleCritic debug_checks, Layer 1 CPU Check, Fused AdamW & Presets
# ===========================================================================


@pytest.mark.parametrize("device", DEVICES)
def test_4_oracle_debug_checks_layer1_fused_adamw_and_presets(device: str) -> None:
    """Verify:
    (a) PrivilegedOracleCritic.debug_checks defaults True (standalone raises ValueError on OOB
        partner_mode & opponent_bucket); trainer sets it to False by default while Layer 1
        CPU buffer check still raises ValueError on OOB partner_mode & opponent_bucket BEFORE GPU!
    (b) AdamW(fused=True) auto-enabled on CUDA (and False on CPU / use_fused_adamw=False).
    (c) L4 presets use max_action_tokens=32768 and max_steps_per_minibatch=1024.
    """
    torch.manual_seed(404)
    model_cfg = _compact_model_config()
    model = DanKSv4Net(model_cfg, deploy_only=False).to(device)
    assert model.oracle_critic is not None
    assert model.oracle_critic.debug_checks is True

    # Standalone debug_checks=True catches OOB partner_mode & opponent_bucket
    b = 4
    fs = torch.randn(b, FULL_STATE_DIM, device=device)
    hist = torch.randn(b, HISTORY_LEN, HISTORY_DIM, device=device)
    pm_ok = torch.tensor([0, 1, 0, 1], dtype=torch.int64, device=device)
    ob_ok = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)

    with pytest.raises(ValueError, match="partner_mode values"):
        model.forward_oracle_critic(
            fs, hist, torch.tensor([0, 2, 1, 0], dtype=torch.int64, device=device), ob_ok
        )
    with pytest.raises(ValueError, match="opponent_bucket values"):
        model.forward_oracle_critic(
            fs, hist, pm_ok, torch.tensor([0, 1, 4, 0], dtype=torch.int64, device=device)
        )

    # Trainer sets oracle_critic.debug_checks = False by default (no hot-path sync!)
    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=PPOConfig(critic_warmup_updates=0, actor_lr_warmup_updates=0, ppo_epochs=1),
        device=device,
    )
    assert model.oracle_critic.debug_checks is False

    # Verify debug_checks=False skips .item() sync on valid forward pass!
    orig_item = torch.Tensor.item
    item_calls = {"n": 0}

    def _counting_item(self_t: torch.Tensor):
        item_calls["n"] += 1
        return orig_item(self_t)

    torch.Tensor.item = _counting_item  # type: ignore[method-assign]
    try:
        with torch.no_grad():
            v_fast = model.forward_oracle_critic(fs, hist, pm_ok, ob_ok)
    finally:
        torch.Tensor.item = orig_item  # type: ignore[method-assign]
    assert item_calls["n"] == 0, f"Expected ZERO .item() syncs when debug_checks=False, got {item_calls['n']}"
    assert torch.isfinite(v_fast).all()

    # Layer 1 CPU buffer validation STILL catches OOB partner_mode & opponent_bucket before GPU!
    buf_bad_pm = _build_synthetic_buffer(model, device, num_episodes=4, steps_per_seat=3, seed=405)
    assert buf_bad_pm.partner_mode is not None
    buf_bad_pm.partner_mode[0] = 2
    with pytest.raises(ValueError, match="partner_mode values"):
        trainer.update(buf_bad_pm)

    buf_bad_ob = _build_synthetic_buffer(model, device, num_episodes=4, steps_per_seat=3, seed=406)
    assert buf_bad_ob.opponent_bucket is not None
    buf_bad_ob.opponent_bucket[-1] = 4
    with pytest.raises(ValueError, match="opponent_bucket values"):
        trainer.update(buf_bad_ob)

    # Confirm CUDA context & trainer remain 100% healthy after rejected OOB buffers!
    buf_good = _build_synthetic_buffer(model, device, num_episodes=4, steps_per_seat=3, seed=407)
    res_ok = trainer.update(buf_good)
    assert res_ok.is_finite is True

    # Explicit oracle_debug_checks=True preserves debug_checks=True on oracle_critic
    m_dbg = DanKSv4Net(model_cfg, deploy_only=False)
    CSRVariableLengthPPOTrainer(
        m_dbg, config=PPOConfig(oracle_debug_checks=True), device=device
    )
    assert m_dbg.oracle_critic is not None and m_dbg.oracle_critic.debug_checks is True

    # AdamW(fused=True) verification
    if device == "cuda":
        assert trainer.fused_adamw_enabled is True
        for opt in (trainer.actor_optimizer, trainer.v_pub_optimizer, trainer.critic_optimizer):
            for grp in opt.param_groups:
                assert grp.get("fused") is True
            for p, st in opt.state.items():
                assert st["step"].device == p.device

        # Explicit use_fused_adamw=False disables fused on CUDA
        m_nofused = DanKSv4Net(model_cfg, deploy_only=False)
        tr_nofused = CSRVariableLengthPPOTrainer(
            m_nofused,
            config=PPOConfig(
                critic_warmup_updates=0,
                actor_lr_warmup_updates=0,
                ppo_epochs=1,
                use_fused_adamw=False,
            ),
            device="cuda",
        )
        assert tr_nofused.fused_adamw_enabled is False
        for opt in (
            tr_nofused.actor_optimizer,
            tr_nofused.v_pub_optimizer,
            tr_nofused.critic_optimizer,
        ):
            for grp in opt.param_groups:
                assert not grp.get("fused", False)
        assert tr_nofused.update(buf_good).is_finite is True
    else:
        assert trainer.fused_adamw_enabled is False
        for opt in (trainer.actor_optimizer, trainer.v_pub_optimizer, trainer.critic_optimizer):
            for grp in opt.param_groups:
                assert not grp.get("fused", False)

    # Verify L4 preset minibatch scaling and hardware-adaptive AMP in train_rl_v4.py
    l4_preset_mb = {
        "phase25_l4_50k": (32768, 1024),
        "phase3_l4_500k": (32768, 1024),
        "phase3_l4_1m": (32768, 1024),
        "phase3_l4_v2_500k": (65536, 2048),
        "phase3_l4_gen2_500k": (65536, 2048),
        "phase3_l4_gen2b_500k": (65536, 2048),
    }
    for preset_name, (exp_toks, exp_steps) in l4_preset_mb.items():
        p_cfg = make_preset_config(preset_name)
        assert p_cfg.max_action_tokens == exp_toks, preset_name
        assert p_cfg.max_steps_per_minibatch == exp_steps, preset_name
        assert p_cfg.amp_dtype == "auto", preset_name
    smoke_cfg = make_preset_config("smoke_local")
    assert smoke_cfg.max_action_tokens == 4096
    assert smoke_cfg.max_steps_per_minibatch == 128
