"""Wave 5 + Rev 2 unit tests for CSRRolloutBuffer, opponent_bucket, per-regime
bucketed advantage normalization, min_tail_steps packing, and TrainingWatchdog
eval-spike / cumulative BC drift guards.

Run with:
    d:\\project\\DanKS\\.venv_cuda\\Scripts\\python.exe -m pytest versions/v4/tests/test_phase1_csr_ops.py -v
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

V4_ROOT = Path(__file__).resolve().parents[1]
if str(V4_ROOT) not in sys.path:
    sys.path.insert(0, str(V4_ROOT))

from DanKS_v4.rl.csr_buffer import (  # noqa: E402
    CSRRolloutBuffer,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v4.rl.watchdog import (  # noqa: E402
    NON_BLOCKING_EVAL_WARNINGS,
    TrainingWatchdog,
    WatchdogConfig,
    WatchdogDecision,
    is_blocking_eval_decision,
)

STATE_DIM = 8
ACTION_DIM = 6
FULL_STATE_DIM = 12
HISTORY_LEN = 4
HISTORY_DIM = 5


def _add_step(
    buf: CSRRolloutBuffer,
    *,
    n_actions: int,
    partner_mode: int,
    opponent_bucket: int,
    episode_id: int,
    seat_id: int,
    reward: float,
    old_value: float = 0.0,
    done: bool = True,
) -> None:
    buf.add(
        action_feats=np.ones((n_actions, ACTION_DIM), dtype=np.float32),
        state_feats=np.zeros((STATE_DIM,), dtype=np.float32),
        history=np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32),
        full_state=np.zeros((FULL_STATE_DIM,), dtype=np.float32),
        partner_mode=partner_mode,
        episode_id=episode_id,
        seat_id=seat_id,
        chosen_local_idx=0,
        old_logp=-math.log(max(n_actions, 1)),
        old_value=old_value,
        reward=reward,
        done=done,
        opponent_bucket=opponent_bucket,
    )


# ===========================================================================
# 1. opponent_bucket storage across add, add_batch, finalize, clear, Minibatch
# ===========================================================================


def test_csr_buffer_opponent_bucket_roundtrip_and_validation() -> None:
    buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
    )

    # Single-step add(): explicit buckets 0..3 + default 0
    _add_step(buf, n_actions=3, partner_mode=0, opponent_bucket=0, episode_id=0, seat_id=0, reward=1.0)
    _add_step(buf, n_actions=4, partner_mode=0, opponent_bucket=2, episode_id=1, seat_id=0, reward=-1.0)
    _add_step(buf, n_actions=2, partner_mode=1, opponent_bucket=3, episode_id=2, seat_id=1, reward=2.0)

    # Invalid opponent_bucket must raise ValueError
    with pytest.raises(ValueError, match="opponent_bucket"):
        _add_step(buf, n_actions=2, partner_mode=0, opponent_bucket=4, episode_id=9, seat_id=0, reward=0.0)
    with pytest.raises(ValueError, match="opponent_bucket"):
        _add_step(buf, n_actions=2, partner_mode=0, opponent_bucket=-1, episode_id=9, seat_id=0, reward=0.0)

    # Batch add with explicit opponent_bucket
    b = 3
    lengths = np.array([2, 5, 1], dtype=np.int64)
    buf.add_batch(
        flat_actions=np.ones((int(lengths.sum()), ACTION_DIM), dtype=np.float32),
        lengths=lengths,
        state_feats=np.zeros((b, STATE_DIM), dtype=np.float32),
        history=np.zeros((b, HISTORY_LEN, HISTORY_DIM), dtype=np.float32),
        full_state=np.zeros((b, FULL_STATE_DIM), dtype=np.float32),
        partner_mode=np.array([0, 1, 1], dtype=np.int64),
        episode_id=np.array([3, 4, 5], dtype=np.int64),
        seat_id=np.array([0, 0, 2], dtype=np.int64),
        chosen_local_idx=np.zeros((b,), dtype=np.int64),
        old_logp=np.zeros((b,), dtype=np.float32),
        old_value=np.zeros((b,), dtype=np.float32),
        reward=np.array([1.0, -2.0, 0.5], dtype=np.float32),
        done=np.ones((b,), dtype=np.bool_),
        opponent_bucket=np.array([1, 3, 2], dtype=np.int64),
    )

    # Batch add with opponent_bucket=None defaults to zeros
    buf.add_batch(
        flat_actions=np.ones((4, ACTION_DIM), dtype=np.float32),
        lengths=np.array([2, 2], dtype=np.int64),
        state_feats=np.zeros((2, STATE_DIM), dtype=np.float32),
        history=np.zeros((2, HISTORY_LEN, HISTORY_DIM), dtype=np.float32),
        full_state=np.zeros((2, FULL_STATE_DIM), dtype=np.float32),
        partner_mode=np.array([0, 1], dtype=np.int64),
        episode_id=np.array([6, 7], dtype=np.int64),
        seat_id=np.array([0, 0], dtype=np.int64),
        chosen_local_idx=np.zeros((2,), dtype=np.int64),
        old_logp=np.zeros((2,), dtype=np.float32),
        old_value=np.zeros((2,), dtype=np.float32),
        reward=np.array([0.0, 1.0], dtype=np.float32),
        done=np.ones((2,), dtype=np.bool_),
    )

    # Batch add out-of-range opponent_bucket raises ValueError
    with pytest.raises(ValueError, match="opponent_bucket"):
        buf.add_batch(
            flat_actions=np.ones((2, ACTION_DIM), dtype=np.float32),
            lengths=np.array([2], dtype=np.int64),
            state_feats=np.zeros((1, STATE_DIM), dtype=np.float32),
            history=np.zeros((1, HISTORY_LEN, HISTORY_DIM), dtype=np.float32),
            full_state=np.zeros((1, FULL_STATE_DIM), dtype=np.float32),
            partner_mode=np.array([0], dtype=np.int64),
            episode_id=np.array([10], dtype=np.int64),
            seat_id=np.array([0], dtype=np.int64),
            chosen_local_idx=np.zeros((1,), dtype=np.int64),
            old_logp=np.zeros((1,), dtype=np.float32),
            old_value=np.zeros((1,), dtype=np.float32),
            reward=np.array([0.0], dtype=np.float32),
            done=np.ones((1,), dtype=np.bool_),
            opponent_bucket=np.array([4], dtype=np.int64),
        )

    buf.finalize()
    expected = np.array([0, 2, 3, 1, 3, 2, 0, 0], dtype=np.int64)
    assert buf.opponent_bucket is not None
    assert buf.opponent_bucket.dtype == np.int64
    assert np.array_equal(buf.opponent_bucket, expected)

    mb = next(buf.iter_action_budget_minibatches(max_action_tokens=1000, max_steps=100, shuffle=False))
    assert mb.opponent_bucket is not None
    assert mb.opponent_bucket.dtype == torch.int64
    assert mb.opponent_bucket.tolist() == expected.tolist()

    buf.clear()
    buf.finalize()
    assert buf.opponent_bucket is not None and buf.opponent_bucket.shape == (0,)


# ===========================================================================
# 2. Rev 2 Per-Regime Bucketed Advantage Normalization (NO per-bucket std!)
# ===========================================================================


def test_rev2_regime_advantage_normalization_large_bucket_demean_and_no_small_bucket_std_blowup() -> None:
    """Verify Wave 5 Rev 2 advantage normalization:
    (a) Large composite buckets (count >= 256 decision steps) have EXACT mean == 0.0.
    (b) Small buckets (count < 256, e.g., 24 steps of wild_fabledan) fall back to
        partner_mode de-mean and divide by ONE single global std — ZERO variance blowup!
    (c) Forced N_t == 1 steps stay exact 0.0 and returns are completely untouched.
    """
    rng = np.random.default_rng(2026)
    buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
    )

    # Construct 4 buckets with wildly different means AND different within-bucket variances:
    # - Large bucket A: (partner_mode=0, opponent_bucket=0), N=300, mean=+10.0, std=2.0
    # - Large bucket B: (partner_mode=1, opponent_bucket=1), N=300, mean=-6.0, std=2.5
    # - Small bucket C: (partner_mode=0, opponent_bucket=3) [e.g. wild_fabledan], N=24 (< 256!),
    #   tiny within-bucket std=0.05 around mean=+9.8 (close to partner_mode=0 mean ~10.0).
    #   If per-bucket std were ever used, C's std would blow up from 0.05 -> 1.0 (20x amplification!).
    #   With Rev 2 single global std (~2.2), C's normalized std MUST remain ~0.05 / global_std << 0.1!
    # - Singleton steps (N_t == 1): 20 steps with huge raw rewards (+50.0) that MUST be masked to 0.0.
    n_a, n_b, n_c, n_single = 300, 300, 24, 20
    adv_a = rng.normal(loc=10.0, scale=2.0, size=n_a).astype(np.float32)
    adv_b = rng.normal(loc=-6.0, scale=2.5, size=n_b).astype(np.float32)
    adv_c = rng.normal(loc=9.8, scale=0.05, size=n_c).astype(np.float32)
    adv_s = np.full(n_single, 50.0, dtype=np.float32)

    all_rewards = np.concatenate([adv_a, adv_b, adv_c, adv_s])
    all_pm = np.concatenate([
        np.full(n_a, PARTNER_MODE_WILD, dtype=np.int64),
        np.full(n_b, PARTNER_MODE_SELFPLAY, dtype=np.int64),
        np.full(n_c, PARTNER_MODE_WILD, dtype=np.int64),
        np.full(n_single, PARTNER_MODE_WILD, dtype=np.int64),
    ])
    all_ob = np.concatenate([
        np.full(n_a, 0, dtype=np.int64),
        np.full(n_b, 1, dtype=np.int64),
        np.full(n_c, 3, dtype=np.int64),
        np.full(n_single, 0, dtype=np.int64),
    ])
    all_lengths = np.concatenate([
        np.full(n_a + n_b + n_c, 4, dtype=np.int64),
        np.ones(n_single, dtype=np.int64),
    ])
    total_steps = int(all_lengths.shape[0])
    buf.add_batch(
        flat_actions=np.ones((int(all_lengths.sum()), ACTION_DIM), dtype=np.float32),
        lengths=all_lengths,
        state_feats=np.zeros((total_steps, STATE_DIM), dtype=np.float32),
        history=np.zeros((total_steps, HISTORY_LEN, HISTORY_DIM), dtype=np.float32),
        full_state=np.zeros((total_steps, FULL_STATE_DIM), dtype=np.float32),
        partner_mode=all_pm,
        episode_id=np.arange(total_steps, dtype=np.int64),
        seat_id=np.zeros(total_steps, dtype=np.int64),
        chosen_local_idx=np.zeros(total_steps, dtype=np.int64),
        old_logp=np.zeros(total_steps, dtype=np.float32),
        old_value=np.zeros(total_steps, dtype=np.float32),  # raw_adv == reward, returns == reward
        reward=all_rewards,
        done=np.ones(total_steps, dtype=np.bool_),
        opponent_bucket=all_ob,
    )

    out = buf.compute_per_seat_gae(
        gamma=1.0,
        gae_lambda=0.95,
        normalize_adv=True,
        normalize_by_regime=True,
        min_regime_bucket_size=256,
    )
    adv = out["advantages"]
    rets = out["returns"]

    sl_a = slice(0, n_a)
    sl_b = slice(n_a, n_a + n_b)
    sl_c = slice(n_a + n_b, n_a + n_b + n_c)
    sl_s = slice(n_a + n_b + n_c, total_steps)

    # (a) Large buckets (>= 256 decision steps) have EXACT zero mean!
    assert abs(float(adv[sl_a].mean())) < 1e-6, f"Large bucket A mean != 0: {adv[sl_a].mean()}"
    assert abs(float(adv[sl_b].mean())) < 1e-6, f"Large bucket B mean != 0: {adv[sl_b].mean()}"

    # (b) Small bucket C (< 256) uses partner_mode=0 mean fallback and SINGLE global std!
    pm0_raw = np.concatenate([adv_a, adv_c]).astype(np.float64)
    pm0_mean = float(pm0_raw.mean())
    dm_a = adv_a.astype(np.float64) - float(adv_a.astype(np.float64).mean())
    dm_b = adv_b.astype(np.float64) - float(adv_b.astype(np.float64).mean())
    dm_c = adv_c.astype(np.float64) - pm0_mean
    expected_global_std = float(np.concatenate([dm_a, dm_b, dm_c]).std()) + 1e-8

    assert np.allclose(adv[sl_a], dm_a / expected_global_std, atol=1e-5)
    assert np.allclose(adv[sl_b], dm_b / expected_global_std, atol=1e-5)
    assert np.allclose(adv[sl_c], dm_c / expected_global_std, atol=1e-5)

    # Verify ZERO small-bucket variance blowup (std of C remains tiny << 0.1, NOT 1.0!)
    assert float(adv[sl_c].std()) < 0.08, (
        f"Small bucket variance blew up (per-bucket std leak!): std={adv[sl_c].std()}"
    )
    # Also verify large buckets A and B preserve their relative variance ratio (2.0 vs 2.5 -> NO per-bucket std!)
    ratio_raw = float(adv_a.std() / adv_b.std())
    ratio_norm = float(adv[sl_a].std() / adv[sl_b].std())
    assert math.isclose(ratio_norm, ratio_raw, rel_tol=1e-4)

    # Overall decision-step std across ALL decision steps is ~1.0
    dec_adv = adv[: n_a + n_b + n_c]
    assert math.isclose(float(dec_adv.std()), 1.0, rel_tol=1e-4)

    # (c) Singleton steps have EXACT 0.0 normalized advantage, while returns are untouched!
    assert np.all(adv[sl_s] == 0.0)
    assert np.allclose(rets[sl_s], 50.0)


def test_rev2_regime_advantage_single_partner_mode_step_falls_back_to_global_mean() -> None:
    """When a partner_mode has only 1 decision step (< 2), fallback uses global decision mean."""
    buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
    )
    # 10 steps of (pm=0, ob=0) with rewards 1..10, and 1 solo step of (pm=1, ob=2) with reward 20.0
    for ep in range(10):
        _add_step(
            buf,
            n_actions=3,
            partner_mode=PARTNER_MODE_WILD,
            opponent_bucket=0,
            episode_id=ep,
            seat_id=0,
            reward=float(ep + 1),
        )
    _add_step(
        buf,
        n_actions=3,
        partner_mode=PARTNER_MODE_SELFPLAY,
        opponent_bucket=2,
        episode_id=99,
        seat_id=0,
        reward=20.0,
    )

    out = buf.compute_per_seat_gae(
        normalize_adv=True,
        normalize_by_regime=True,
        min_regime_bucket_size=256,
    )
    adv = out["advantages"]
    assert np.all(np.isfinite(adv))
    raw = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 20], dtype=np.float64)
    pm0_mean = raw[:10].mean()
    global_mean = raw.mean()
    de_meaned = np.concatenate([raw[:10] - pm0_mean, [raw[10] - global_mean]])
    expected = de_meaned / (de_meaned.std() + 1e-8)
    assert np.allclose(adv, expected, atol=1e-5)


# ===========================================================================
# 3. min_tail_steps Tail-Merge Minibatch Packing (M2)
# ===========================================================================


def test_iter_action_budget_minibatches_merges_small_tail_within_125pct_budget() -> None:
    """Tiny final tail (< min_tail_steps) merges into previous minibatch when <= 1.25x caps."""
    buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
    )
    # 68 steps * 10 tokens = 680 tokens; max_steps=64, max_tokens=1000 ->
    # raw packing yields [64 steps (640 tok), 4 steps (40 tok)].
    # With min_tail_steps=16: 4 < 16, 64+4=68 <= int(1.25*64)=80, 640+40=680 <= 1250 -> MERGE into 1 batch of 68!
    for i in range(68):
        _add_step(buf, n_actions=10, partner_mode=0, opponent_bucket=i % 4, episode_id=i, seat_id=0, reward=1.0)
    buf.compute_per_seat_gae()

    mbs_merged = list(
        buf.iter_action_budget_minibatches(
            max_action_tokens=1000, max_steps=64, shuffle=True, seed=42, min_tail_steps=16
        )
    )
    assert len(mbs_merged) == 1
    assert mbs_merged[0].num_steps == 68
    assert mbs_merged[0].num_action_tokens == 680
    assert sorted(mbs_merged[0].step_indices.tolist()) == list(range(68))

    # Determinism with identical seed
    mbs_merged_2 = list(
        buf.iter_action_budget_minibatches(
            max_action_tokens=1000, max_steps=64, shuffle=True, seed=42, min_tail_steps=16
        )
    )
    assert mbs_merged[0].step_indices.tolist() == mbs_merged_2[0].step_indices.tolist()

    # With min_tail_steps=0 (disabled), stays unmerged [64, 4]
    mbs_unmerged = list(
        buf.iter_action_budget_minibatches(
            max_action_tokens=1000, max_steps=64, shuffle=True, seed=42, min_tail_steps=0
        )
    )
    assert [mb.num_steps for mb in mbs_unmerged] == [64, 4]


def test_iter_action_budget_minibatches_refuses_tail_merge_when_over_125pct_cap() -> None:
    """Refuse tail merge if merged tokens > int(1.25 * max_tokens) or merged steps > int(1.25 * max_steps)."""
    buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
    )
    # 20 normal steps of 10 tokens (200 tok) + 1 giant tail step of 60 tokens ->
    # max_action_tokens=200 (1.25x = 250): 200 + 60 = 260 > 250 -> MUST NOT merge!
    for i in range(20):
        _add_step(buf, n_actions=10, partner_mode=0, opponent_bucket=0, episode_id=i, seat_id=0, reward=0.0)
    _add_step(buf, n_actions=60, partner_mode=0, opponent_bucket=0, episode_id=20, seat_id=0, reward=0.0)
    buf.compute_per_seat_gae()

    mbs_tok_cap = list(
        buf.iter_action_budget_minibatches(
            max_action_tokens=200, max_steps=64, shuffle=False, min_tail_steps=16
        )
    )
    assert [mb.num_steps for mb in mbs_tok_cap] == [20, 1]
    seen_tok = [idx for mb in mbs_tok_cap for idx in mb.step_indices.tolist()]
    assert sorted(seen_tok) == list(range(21))

    # Step-cap refusal: max_steps=20 (1.25x = 25), 20 + 6 = 26 > 25 -> MUST NOT merge!
    buf2 = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
    )
    for i in range(26):
        _add_step(buf2, n_actions=2, partner_mode=0, opponent_bucket=0, episode_id=i, seat_id=0, reward=0.0)
    buf2.compute_per_seat_gae()

    mbs_step_cap = list(
        buf2.iter_action_budget_minibatches(
            max_action_tokens=1000, max_steps=20, shuffle=False, min_tail_steps=16
        )
    )
    assert [mb.num_steps for mb in mbs_step_cap] == [20, 6]
    seen_step = [idx for mb in mbs_step_cap for idx in mb.step_indices.tolist()]
    assert sorted(seen_step) == list(range(26))


# ===========================================================================
# 4. Watchdog M5 (Spike-Before-Best) & Rev 2 #3 (acr_delta + acr_vs_bc)
# ===========================================================================


def test_watchdog_check_eval_spike_does_not_overwrite_best_eval_wr() -> None:
    """[M5] Spiked action_change_rate with inflated eval_wr MUST rollback WITHOUT raising best_eval_wr."""
    cfg = WatchdogConfig(
        max_change_rate=0.45,
        action_spike_patience=1,
        max_rollbacks=2,
        max_wr_drawdown=0.06,
    )
    wd = TrainingWatchdog(cfg)

    p0 = [i % 5 for i in range(100)]
    d1 = wd.check_eval(step=10, eval_wr=0.60, probe_argmax=p0, acr_vs_bc=0.0)
    assert d1.action == "continue"
    assert wd.best_eval_wr == pytest.approx(0.60)
    assert wd.plateau_anchor_wr == pytest.approx(0.60)
    assert d1.metrics["acr_vs_bc"] == pytest.approx(0.0)

    # Corrupt/spiked policy reports inflated eval_wr=0.92 alongside 80% action spike!
    p_spike = [(i + 1) % 5 if i < 80 else i % 5 for i in range(100)]
    d2 = wd.check_eval(step=20, eval_wr=0.92, probe_argmax=p_spike, acr_vs_bc=0.80)
    assert d2.action == "rollback_and_reduce_lr"
    assert "action_change_rate_spike" in d2.triggers
    assert d2.metrics["acr_delta"] == pytest.approx(0.80)
    assert d2.metrics["acr_vs_bc"] == pytest.approx(0.80)

    # CRITICAL M5 INVARIANT: best_eval_wr & plateau_anchor_wr MUST remain 0.60 (NOT 0.92!)
    assert wd.best_eval_wr == pytest.approx(0.60)
    assert wd.plateau_anchor_wr == pytest.approx(0.60)
    assert d2.metrics["best_eval_wr"] == pytest.approx(0.60)

    # After rollback, evaluating restored policy at 0.60 must NOT falsely detect a 0.32 drawdown!
    d3 = wd.check_eval(step=30, eval_wr=0.60, probe_argmax=p0, acr_vs_bc=0.0)
    assert d3.action == "continue"
    assert d3.metrics["wr_drawdown"] == pytest.approx(0.0)


def test_watchdog_cumulative_drift_vs_bc_warn_and_non_finite_halt() -> None:
    """[Rev 2 #3 + Blocker Fix]
    - Pure cumulative_drift_vs_bc_warn is non-blocking (escalates continue -> warn,
      is_blocking_eval_decision == False, allows best_eval_wr to advance cleanly).
    - Blocking ACR warnings (action_change_rate_spike_warn, action_change_rate_lock_warn)
      return is_blocking_eval_decision == True and NEVER advance best_eval_wr / plateau_anchor_wr!
    - NaN acr_vs_bc halts immediately.
    """
    assert "cumulative_drift_vs_bc_warn" in NON_BLOCKING_EVAL_WARNINGS
    assert is_blocking_eval_decision(WatchdogDecision(action="continue")) is False
    assert is_blocking_eval_decision(
        WatchdogDecision(action="warn", triggers=["cumulative_drift_vs_bc_warn"])
    ) is False
    assert is_blocking_eval_decision(
        WatchdogDecision(action="warn", triggers=["action_change_rate_spike_warn"])
    ) is True
    assert is_blocking_eval_decision(
        WatchdogDecision(action="warn", triggers=["action_change_rate_lock_warn"])
    ) is True
    assert is_blocking_eval_decision(
        WatchdogDecision(
            action="warn",
            triggers=["cumulative_drift_vs_bc_warn", "action_change_rate_spike_warn"],
        )
    ) is True
    assert is_blocking_eval_decision(WatchdogDecision(action="rollback_and_reduce_lr")) is True
    assert is_blocking_eval_decision(WatchdogDecision(action="halt")) is True

    cfg = WatchdogConfig(
        max_change_rate=0.45,
        action_spike_patience=2,  # 1st spike -> action_change_rate_spike_warn
        min_change_rate=0.005,
        action_lock_patience=3,   # 1st lock -> action_change_rate_lock_warn
        max_cumulative_change_rate=0.50,
    )
    wd = TrainingWatchdog(cfg)

    p0 = [i % 6 for i in range(100)]
    d0 = wd.check_eval(step=0, eval_wr=0.55, probe_argmax=p0, acr_vs_bc=0.0)
    assert d0.action == "continue"
    assert d0.metrics["acr_vs_bc"] == pytest.approx(0.0)
    assert wd.best_eval_wr == pytest.approx(0.55)

    # Small delta (0.10 <= 0.45) and safe cumulative drift (0.40 <= 0.50) -> continue
    p1 = [(x + 1) % 6 if i < 10 else x for i, x in enumerate(p0)]
    d1 = wd.check_eval(step=10, eval_wr=0.58, probe_argmax=p1, acr_vs_bc=0.40)
    assert d1.action == "continue"
    assert d1.metrics["acr_delta"] == pytest.approx(0.10)
    assert d1.metrics["acr_vs_bc"] == pytest.approx(0.40)
    assert "cumulative_drift_vs_bc_warn" not in d1.triggers
    assert wd.best_eval_wr == pytest.approx(0.58)

    # Small delta (0.10 <= 0.45) with cumulative drift vs BC = 0.55 > 0.50 -> NON-BLOCKING warn!
    # best_eval_wr MUST still advance cleanly to 0.62!
    p2 = [(x + 1) % 6 if 10 <= i < 20 else x for i, x in enumerate(p1)]
    d2 = wd.check_eval(step=20, eval_wr=0.62, probe_argmax=p2, acr_vs_bc=0.55)
    assert d2.action == "warn"
    assert "cumulative_drift_vs_bc_warn" in d2.triggers
    assert is_blocking_eval_decision(d2) is False
    assert d2.metrics["acr_delta"] == pytest.approx(0.10)
    assert d2.metrics["acr_vs_bc"] == pytest.approx(0.55)
    assert wd.best_eval_wr == pytest.approx(0.62)
    assert wd.plateau_anchor_wr == pytest.approx(0.62)

    # 1st ACR spike warn (acr_delta=0.80 > 0.45, patience=2) with inflated eval_wr=0.90 ->
    # BLOCKING warn, MUST NOT advance best_eval_wr / plateau_anchor_wr above 0.62!
    p_spike_warn = [(x + 2) % 6 if i < 80 else x for i, x in enumerate(p2)]
    d_sw = wd.check_eval(step=25, eval_wr=0.90, probe_argmax=p_spike_warn, acr_vs_bc=0.80)
    assert d_sw.action == "warn"
    assert "action_change_rate_spike_warn" in d_sw.triggers
    assert is_blocking_eval_decision(d_sw) is True
    assert wd.best_eval_wr == pytest.approx(0.62)
    assert wd.plateau_anchor_wr == pytest.approx(0.62)
    assert wd.evals_since_best == 0

    # 1st ACR lock warn (acr_delta=0.0 < 0.005) with inflated eval_wr=0.95 ->
    # BLOCKING warn, MUST NOT advance best_eval_wr / plateau_anchor_wr above 0.62!
    d_lw = wd.check_eval(step=28, eval_wr=0.95, probe_argmax=p_spike_warn, acr_vs_bc=0.40)
    assert d_lw.action == "warn"
    assert "action_change_rate_lock_warn" in d_lw.triggers
    assert is_blocking_eval_decision(d_lw) is True
    assert wd.best_eval_wr == pytest.approx(0.62)
    assert wd.plateau_anchor_wr == pytest.approx(0.62)
    assert wd.evals_since_best == 0

    # Backward compatibility: acr_vs_bc=None with clean delta advances cleanly
    p3 = [(x + 1) % 6 if 20 <= i < 30 else x for i, x in enumerate(p_spike_warn)]
    d3 = wd.check_eval(step=30, eval_wr=0.65, probe_argmax=p3, acr_vs_bc=None)
    assert d3.action == "continue"
    assert "acr_vs_bc" not in d3.metrics
    assert wd.best_eval_wr == pytest.approx(0.65)

    # Non-finite acr_vs_bc immediately halts
    d_nan = wd.check_eval(step=40, eval_wr=0.65, acr_vs_bc=float("nan"))
    assert d_nan.action == "halt"
    assert "non_finite_acr_vs_bc" in d_nan.triggers
