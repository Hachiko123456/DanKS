"""Phase 2.5 end-to-end RL pipeline verification suite (< 35s local, ZERO heavy training).

Tests:
  1. ``V4GuandanEnv`` across levels ``"2", "8", "A"``: 108-card conservation, exact
     ``1:2:4`` normalized rewards (``+-0.25/+-0.50/+-1.00``), bit-identical mirrored deals,
     fast singleton skip, and ZERO ``NewRet`` / ``versions/v3`` imports.
  2. ``V4FableDanAgent``: ``_FastTorchFableModel`` vs ``model_np.NumpyModel`` parity
     (``max_abs_diff < 1e-5``) + complete legal 4-seat game inside ``V4GuandanEnv``.
  3. ``RolloutCollector`` under BOTH ``cpu_workers`` and ``shm_gpu`` (2 workers each, 12 games):
     exact wild/self-play recording (``partner_mode`` 0 & 1 both present), batched
     ``OracleCritic`` ``old_value`` backfill, ``compute_per_seat_gae(gamma=1.0)``, finite
     tensors, and ``PFSPPool`` prioritization & serialization.
  4. ``eval_arena.py``: ``paired_bootstrap_ci`` exactness, Tier-1 fast mirrored eval
     (4 pairs = 8 games + ``canary_9``), and Tier-2 Colab GPU ``RuntimeError`` refusal guard.
  5. ``train_rl_v4.py --preset smoke_local``: 2-update / 12-game run -> simulated VM wipe
     -> ``--resume`` 1 more update (18 games) -> verifies stripped ``best_deploy.pt``,
     ``rl_metrics.jsonl``, ``PFSPPool`` resume, consistent ``probe_batch.pt``, and watchdog wiring.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import shutil
import sys

import numpy as np
import pytest
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_V4_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _V4_ROOT.parents[1]
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v4.core.schema import (  # noqa: E402
    ACTION_COL_CARD_COUNT,
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_PASS,
    ACTION_COL_NONBOMB_WILD_WASTE,
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    STATE_COL_HAND_SIZE,
    STATE_COL_IS_FREE_LEAD,
    STATE_DIM,
    STATE_OFFSET_LAST_PLAYER,
)
from DanKS_v4.data import check_double_deck_conservation, compute_bean_rewards  # noqa: E402
from DanKS_v4.model.network import (  # noqa: E402
    DanKSv4Net,
    ModelConfig,
    load_deploy_checkpoint,
)
from DanKS_v4.rl.csr_buffer import (  # noqa: E402
    CSRRolloutBuffer,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v4.rl.env_v4 import (  # noqa: E402
    V4FableDanAgent,
    V4GuandanEnv,
    fabledan_assets_available,
)
from DanKS_v4.rl.eval_arena import (  # noqa: E402
    evaluate_canary_9,
    paired_bootstrap_ci,
    run_tier1_online_eval,
    run_tier2_local_v3_duel,
)
from DanKS_v4.rl.rollout_collector import (  # noqa: E402
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_ANCHOR,
    OPP_BUCKET_PFSP_HIST,
    PFSPPool,
    REGIME_SP_FABLEDAN,
    REGIME_SP_PFSP,
    REGIME_WILD_FABLEDAN,
    REGIME_WILD_HCO,
    RolloutCollector,
    RolloutConfig,
    VALID_STYLE_PROFILES,
    apply_style_reward_shaping,
)
from DanKS_v4.rl.train_rl_v4 import (  # noqa: E402
    RLTrainConfig,
    _load_any_v4_state_dict,
    _resolve_blind_paths,
    _resolve_eval_use_shm,
    _sync_pfsp_dir,
    _validate_resume_preset,
    build_fixed_probe_batch,
    compute_composite_eval_score,
    config_from_cli_args,
    load_warmstart_into_training_model,
    make_preset_config,
    run_rl_training,
)
from DanKS_v4.rl.watchdog import AtomicCheckpointManager  # noqa: E402


def _assert_no_v3_or_newret_loaded() -> None:
    bad = [
        name
        for name in sys.modules
        if name == "DanKS" or name.startswith("DanKS.") or "NewRet" in name
    ]
    assert bad == [], f"Forbidden v3/NewRet modules imported into v4 runtime: {bad}"


def _tiny_model_config() -> ModelConfig:
    """Compact ModelConfig for ultra-fast unit tests while preserving exact schema dims."""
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


# ---------------------------------------------------------------------------
# Test 1: V4GuandanEnv across levels "2", "8", "A"
# ---------------------------------------------------------------------------


def test_env_v4_games_conservation_rewards_mirrored_and_zero_v3() -> None:
    _assert_no_v3_or_newret_loaded()
    env = V4GuandanEnv()

    for idx, lvl in enumerate(("2", "8", "A")):
        seed = 10001 + idx * 37
        env.reset(seed=seed, level=lvl, first_player=idx)
        assert env.level == lvl
        assert env.first_player == idx

        # Exact 108-card two-deck conservation at deal (27 per seat).
        ok, reason = check_double_deck_conservation(env.initial_hands_canonical)
        assert ok, f"Double-deck conservation failed for level={lvl}: {reason}"
        assert env.public_counts == [27, 27, 27, 27]
        assert int(env.hands_54.sum()) == 108

        rng = random.Random(seed + 999)
        saw_singleton = False
        done = False
        outcome = None

        while not done:
            # Verify exact running card conservation across all 4 seats + played piles.
            total_per_card = env.hands_54.sum(axis=0) + env.played_by_seat.sum(axis=0).astype(
                np.int64
            )
            assert np.all(total_per_card == 2)
            assert [int(env.hands_54[s].sum()) for s in range(4)] == env.public_counts

            # Check fast singleton skip when recording=False
            obs_eval = env.get_observation(recording=False)
            if len(obs_eval.canonical_actions) == 1:
                saw_singleton = True
                assert obs_eval.state_vec is None
                assert obs_eval.history_mat is None
                assert obs_eval.action_mat is None

            # Full 7-tuple unpacking when recording=True (always encodes even N == 1)
            (
                seat,
                state_vec,
                history_mat,
                canon_actions,
                action_mat,
                full_state_fn,
                belief_targets_fn,
            ) = env.get_observation(recording=True)

            assert 0 <= seat <= 3
            assert state_vec is not None and state_vec.shape == (STATE_DIM,)
            assert history_mat is not None and history_mat.shape == (HISTORY_LEN, HISTORY_DIM)
            assert action_mat is not None and action_mat.shape == (len(canon_actions), ACTION_DIM)
            assert np.isfinite(state_vec).all()
            assert np.isfinite(history_mat).all()
            assert np.isfinite(action_mat).all()

            if env.step_count < 3 or env.step_count % 25 == 0:
                fs = full_state_fn(0)
                b_dist, b_mask, b_bombs = belief_targets_fn()
                assert fs.shape == (FULL_STATE_DIM,) and np.isfinite(fs).all()
                assert b_dist.shape == (BELIEF_SEATS, BELIEF_CATS)
                assert b_mask.shape == (BELIEF_CATS,)
                assert b_bombs.shape == (BELIEF_BOMB_DIM,)

            chosen = canon_actions[rng.randrange(len(canon_actions))]
            done, outcome = env.step(chosen)

        assert saw_singleton, "Expected at least one forced N == 1 step during a full game"
        assert outcome is not None
        assert env.done is True
        assert sorted(outcome.ranks_by_seat) == [1, 2, 3, 4]
        assert sorted(outcome.finish_order) == [0, 1, 2, 3]

        # Verify exact Tencent 1:2:4 bean multipliers & normalized rewards.
        exp_bean, exp_norm = compute_bean_rewards(outcome.ranks_by_seat)
        assert list(outcome.bean_mult_by_seat) == exp_bean
        assert list(outcome.reward_norm_by_seat) == exp_norm
        assert set(abs(m) for m in outcome.bean_mult_by_seat) <= {1, 2, 4}
        assert set(abs(r) for r in outcome.reward_norm_by_seat) <= {0.25, 0.5, 1.0}
        assert sum(outcome.bean_mult_by_seat) == 0
        assert abs(sum(outcome.reward_norm_by_seat)) < 1e-9

    # Bit-identical mirrored deals verification (same seed + seat_shift=0 vs seat_shift=1)
    e0 = V4GuandanEnv().reset(seed=424242, level="8", first_player=2, seat_shift=0)
    e0_dup = V4GuandanEnv().reset(seed=424242, level="8", first_player=2, seat_shift=0)
    e1 = V4GuandanEnv().reset(seed=424242, level="8", first_player=2, seat_shift=1)

    assert e0.initial_hands_canonical == e0_dup.initial_hands_canonical
    assert e0.first_player == e0_dup.first_player == 2
    assert e1.first_player == 3
    for s in range(4):
        assert sorted(e1.initial_hands_canonical[(s + 1) % 4]) == sorted(
            e0.initial_hands_canonical[s]
        )

    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# Test 2: V4FableDanAgent Torch vs NumPy parity (< 1e-5) + complete legal game
# ---------------------------------------------------------------------------


def test_fabledan_agent_torch_vs_numpy_parity_and_full_game() -> None:
    if not fabledan_assets_available():
        pytest.skip("FableDan external assets not found on this machine")

    _assert_no_v3_or_newret_loaded()
    agent_torch = V4FableDanAgent(backend="torch")
    agent_numpy = V4FableDanAgent(backend="numpy")
    assert agent_torch.engine_name == "torch"
    assert agent_numpy.engine_name == "numpy"

    env = V4GuandanEnv().reset(seed=777123, level="T", first_player=1)
    checked_turns = 0
    max_diff_seen = 0.0
    done = False
    outcome = None

    while not done:
        n_raw = len(env.raw_legal_actions)
        if n_raw > 1 and checked_turns < 5:
            tokens, feats = agent_torch.encode_env_decision(env)
            q_torch = agent_torch.q_values_from_encoded(tokens, feats)
            q_numpy = agent_numpy.q_values_from_encoded(tokens, feats)
            assert q_torch.shape == q_numpy.shape == (n_raw,)
            diff = float(np.max(np.abs(q_torch - q_numpy)))
            max_diff_seen = max(max_diff_seen, diff)
            assert diff < 1e-5, f"Torch vs NumPy FableDan parity exceeded 1e-5: {diff}"
            it = int(np.argmax(q_torch))
            in_ = int(np.argmax(q_numpy))
            # Suit-symmetric raw actions have identical FableDan feature rows; allow exact feature ties.
            assert it == in_ or (
                np.array_equal(feats[it], feats[in_])
                and abs(float(q_torch[it]) - float(q_torch[in_])) < 1e-6
            )
            checked_turns += 1

        eng_idx = agent_torch.select_action(env, temperature=0.0)
        assert 0 <= eng_idx < n_raw
        done, outcome = env.step(eng_idx)

    assert checked_turns == 5
    assert max_diff_seen < 1e-5
    assert outcome is not None
    assert sum(outcome.bean_mult_by_seat) == 0
    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# Test 3: RolloutCollector under BOTH cpu_workers and shm_gpu (2 workers, 12 games)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["cpu_workers", "shm_gpu"])
def test_rollout_collector_cpu_and_shm_backends(backend: str, tmp_path: Path) -> None:
    _assert_no_v3_or_newret_loaded()
    cfg_m = _tiny_model_config()
    oracle_device = torch.device("cuda" if (backend == "shm_gpu" and torch.cuda.is_available()) else "cpu")
    model = DanKSv4Net(cfg_m, deploy_only=False).to(oracle_device)

    pfsp_pool = PFSPPool(
        max_pool_size=4,
        pfsp_p=2.0,
        pfsp_eps=0.05,
        pool_dir=tmp_path / f"pfsp_{backend}",
        model_config=cfg_m,
    )
    e0 = pfsp_pool.add_snapshot(model, step=0)
    e1 = pfsp_pool.add_snapshot(model, step=1)
    # Give e0 lower v4_current win rate so PFSP prioritizes sampling e0 over e1.
    pfsp_pool.update_win_rate(e0.entry_id, 0.0)
    pfsp_pool.update_win_rate(e1.entry_id, 1.0)
    probs = pfsp_pool.sampling_probabilities()
    assert probs[0] > probs[1] and math.isclose(float(probs.sum()), 1.0, rel_tol=1e-6)

    # Verify PFSPPool state_dict / load_state_dict roundtrip
    pool_sd = pfsp_pool.state_dict()
    pool_restored = PFSPPool(
        max_pool_size=4,
        pool_dir=tmp_path / f"pfsp_{backend}",
        model_config=cfg_m,
    )
    pool_restored.load_state_dict(pool_sd)
    assert len(pool_restored) == 2
    assert math.isclose(pool_restored.entries[0].ema_wr, e0.ema_wr, rel_tol=1e-6)

    rcfg = RolloutConfig(
        backend=backend,  # type: ignore[arg-type]
        num_workers=2,
        envs_per_worker=2 if backend == "shm_gpu" else 1,
        max_shm_n=512,
        max_batch_wait_ms=1.0,
        server_device=str(oracle_device),
        target_wild_grad_ratio=0.50,
        fabledan_vaccine_prob=0.0,
        pfsp_server_slots=2,
        gamma=1.0,
        gae_lambda=0.95,
        seed=20261206,
    )

    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    if oracle_device.type == "cuda":
        # Disable cuDNN TF32 so 64-step GRU B=500 backfill vs B=16 check verifies true fp32 (< 1e-5) parity.
        torch.backends.cudnn.allow_tf32 = False
    try:
        with RolloutCollector(
            current_model=model,
            model_config=cfg_m,
            config=rcfg,
        ) as collector:
            buffer, stats = collector.collect(
                12,
                oracle_model=model,
                oracle_device=oracle_device,
                pfsp_pool=pfsp_pool,
                episode_id_start=0,
            )
            # Exercise live hot weight reload too.
            collector.update_policy_weights(model)

        assert stats["games"] == 12
        assert stats["wild_games"] >= 1 and stats["self_play_games"] >= 1
        assert stats["wild_games"] + stats["self_play_games"] == 12
        # Wild games record 1 seat; self-play games record 2 seats.
        assert stats["wild_trajectories"] == stats["wild_games"]
        assert stats["self_play_trajectories"] == 2 * stats["self_play_games"]
        assert len(buffer) > 0

        assert buffer.partner_mode is not None
        assert buffer.episode_id is not None
        assert buffer.seat_id is not None
        assert buffer.old_value is not None
        assert buffer.advantages is not None
        assert buffer.raw_advantages is not None
        assert buffer.returns is not None
        assert buffer.decision_mask is not None

        # Verify BOTH partner modes recorded & exact per-episode seat count invariant.
        assert bool((buffer.partner_mode == PARTNER_MODE_WILD).any())
        assert bool((buffer.partner_mode == PARTNER_MODE_SELFPLAY).any())
        for ep_id in np.unique(buffer.episode_id):
            mask = buffer.episode_id == ep_id
            pm_vals = set(buffer.partner_mode[mask].tolist())
            assert len(pm_vals) == 1
            pm = next(iter(pm_vals))
            n_seats = len(set(buffer.seat_id[mask].tolist()))
            assert n_seats == (1 if pm == PARTNER_MODE_WILD else 2)

        # Verify GPU/CPU OracleCritic old_value backfill matches direct model evaluation (< 1e-5).
        assert np.isfinite(buffer.old_value).all()
        assert np.isfinite(buffer.advantages).all()
        assert np.isfinite(buffer.returns).all()
        check_n = min(16, len(buffer))
        model.eval()
        with torch.inference_mode():
            v_ref = model.forward_oracle_critic(
                torch.from_numpy(buffer.full_state[:check_n]).to(oracle_device),  # type: ignore[index]
                torch.from_numpy(buffer.history[:check_n]).to(oracle_device),  # type: ignore[index]
                torch.from_numpy(buffer.partner_mode[:check_n]).to(oracle_device),
            ).cpu().numpy()
        assert float(np.max(np.abs(buffer.old_value[:check_n] - v_ref))) < 1e-5
    finally:
        if oracle_device.type == "cuda":
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    # Forced N == 1 steps must receive exact 0.0 normalized advantage.
    singleton_mask = ~buffer.decision_mask
    if bool(singleton_mask.any()):
        assert float(np.max(np.abs(buffer.advantages[singleton_mask]))) == 0.0

    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# Test 4: eval_arena.py — Bootstrap CI, Tier-1 fast mirrored eval, Tier-2 Colab guard
# ---------------------------------------------------------------------------


def test_eval_arena_bootstrap_tier1_and_tier2_colab_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_no_v3_or_newret_loaded()

    # 4A. Paired bootstrap CI exactness
    const_ci = paired_bootstrap_ci([4.0, 4.0, 4.0, 4.0], B=500, seed=42)
    assert const_ci["mean"] == 4.0
    assert const_ci["ci95"] == [4.0, 4.0]
    assert const_ci["win_rate"] == 1.0
    assert const_ci["win_rate_ci95"] == [1.0, 1.0]

    # Asymmetric 2-D legs: (+4, -1) => mean=+1.5, exact win_rate=0.50!
    asym_legs = np.array([[4.0, -1.0]] * 20, dtype=np.float64)
    asym_ci = paired_bootstrap_ci(asym_legs, B=1000, seed=42)
    assert math.isclose(asym_ci["mean"], 1.5, abs_tol=1e-9)
    assert math.isclose(asym_ci["win_rate"], 0.5, abs_tol=1e-9)
    assert asym_ci["ci_low"] > 0.0
    assert asym_ci["p_gt_zero"] == 1.0

    # Symmetric zero-mean pairs straddle 0
    sym = paired_bootstrap_ci([-2.0, 2.0] * 25, B=2000, seed=42)
    assert math.isclose(sym["mean"], 0.0, abs_tol=1e-9)
    assert sym["ci_low"] < 0.0 < sym["ci_high"]

    # 4B. Tier-1 fast mirrored eval (4 pairs = 8 games, ZERO NewRet)
    cfg_m = _tiny_model_config()
    net_a = DanKSv4Net(cfg_m, deploy_only=True).eval()
    net_b = DanKSv4Net(cfg_m, deploy_only=True).eval()

    t1 = run_tier1_online_eval(
        current_model=net_a,
        hco_avg_model=net_b,
        hco_winner_model=net_b,
        baseline_model=net_b,
        model_config=cfg_m,
        n_pairs=4,
        n_pairs_baseline=2,
        num_workers=1,
        run_fabledan=False,
        run_canary_9=True,
        run_blind=False,
        bootstrap_B=500,
    )
    assert t1["tier"] == 1 and t1["uses_newret"] is False
    for key, exp_pairs in (("wild_vs_hco", 4), ("team_vs_baseline", 2)):
        m = t1[key]
        assert m is not None
        assert m["n_pairs"] == exp_pairs and m["n_games"] == 2 * exp_pairs
        assert 0.0 <= m["win_rate"] <= 1.0
        assert m["win_rate_ci95"][0] <= m["win_rate"] <= m["win_rate_ci95"][1]
        assert m["bean_ev_ci95"][0] <= m["bean_ev"] <= m["bean_ev_ci95"][1]
        grade_sum = (
            m["double_win_rate"]
            + m["single_win_rate"]
            + m["small_win_rate"]
            + m["small_loss_rate"]
            + m["single_loss_rate"]
            + m["double_loss_rate"]
        )
        assert math.isclose(grade_sum, 1.0, abs_tol=1e-9)

    assert t1["canary_9"] is not None
    assert t1["canary_9"]["num_cases"] == 9
    assert 0.0 <= t1["canary_9"]["pass_rate"] <= 1.0
    _assert_no_v3_or_newret_loaded()

    # 4C. Tier-2 Colab GPU refusal guard
    monkeypatch.setenv("COLAB_GPU", "1")
    with pytest.raises(RuntimeError, match="REFUSED: Tier-2 NewRet-v3 duel is forbidden on Colab GPU"):
        run_tier2_local_v3_duel(
            v4_deploy_ckpt="dummy_v4.pt",
            v3_ckpt="dummy_v3.pt",
            n_pairs=1,
        )


# ---------------------------------------------------------------------------
# Test 5: train_rl_v4.py --preset smoke_local -> crash wipe -> --resume
# ---------------------------------------------------------------------------


def test_train_rl_v4_smoke_local_crash_and_resume(tmp_path: Path) -> None:
    _assert_no_v3_or_newret_loaded()

    # Verify all 7 CLI presets parse cleanly & L4 presets enforce probe_size=256 (Finding #3)
    assert RLTrainConfig().probe_size == 256
    for p_name in (
        "smoke_local",
        "phase25_l4_50k",
        "phase3_l4_500k",
        "phase3_l4_1m",
        "phase3_l4_v2_500k",
        "phase3_l4_gen2_500k",
        "phase3_l4_gen2b_500k",
    ):
        p_cfg = make_preset_config(p_name)
        assert p_cfg.preset == p_name
        if p_name == "smoke_local":
            assert p_cfg.probe_size == 16
        else:
            assert p_cfg.probe_size == 256

    # Export a tiny warmstart deploy checkpoint so --bc-init & fast local smoke run in ~6-10s
    cfg_m = _tiny_model_config()
    bc_path = tmp_path / "tiny_bc_deploy.pt"
    DanKSv4Net(cfg_m, deploy_only=True).export_deploy_checkpoint(bc_path)

    work_dir = tmp_path / "work_ssd"
    drive_dir = tmp_path / "drive_mirror"

    # Run 1: 2 updates (12 games) under smoke_local
    cfg1 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(bc_path),
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "12",
            "--games-per-update",
            "6",
            "--eval-every-games",
            "12",
            "--eval-pairs",
            "2",
            "--save-every-minutes",
            "999.0",
            "--num-workers",
            "2",
            "--fixed-probe-seed",
            "12345",
        ]
    )
    sum1 = run_rl_training(cfg1)

    assert sum1["update_step"] == 2
    assert sum1["updates_this_session"] == 2
    assert sum1["games_collected"] == 12
    assert sum1["halted"] is False
    assert sum1["best_deploy_path"] is not None
    assert sum1["pfsp_pool_size"] >= 1

    # Finding #7: Even with save_every_minutes=999, eval immediately synced latest_trainer_state & rl_metrics.jsonl
    assert (drive_dir / "latest_trainer_state.pt").is_file()
    assert (drive_dir / "rl_metrics.jsonl").is_file()
    drive_rows1 = [
        json.loads(line)
        for line in (drive_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(drive_rows1) == 2 and drive_rows1[1]["eval_wr"] is not None

    # Finding #8: eval_arena._resolve_deploy_model loads latest_trainer_state.pt via weights_only=False fallback
    canary_from_latest = evaluate_canary_9(work_dir / "latest_trainer_state.pt")
    assert canary_from_latest["num_cases"] == 9
    assert 0.0 <= canary_from_latest["pass_rate"] <= 1.0

    # Verify stripped best_deploy.pt loads cleanly under weights_only=True with ZERO oracle_critic keys
    best_deploy_p = Path(sum1["best_deploy_path"])
    assert best_deploy_p.is_file()
    assert (drive_dir / "best_deploy.pt").is_file()
    raw_deploy_payload = torch.load(best_deploy_p, map_location="cpu", weights_only=True)
    loaded_deploy, deploy_meta = load_deploy_checkpoint(best_deploy_p, map_location="cpu")
    forbidden = ("oracle_critic.",) if loaded_deploy.config.use_belief_in_actor else ("oracle_critic.", "belief_head.")
    for k in raw_deploy_payload["state_dict"]:
        assert not k.startswith(forbidden)
    assert loaded_deploy.deploy_only is True
    assert loaded_deploy.oracle_critic is None
    assert "eval_wr" in deploy_meta

    # Verify rl_metrics.jsonl has 2 valid rows; Finding #3: non-eval update row has action_change_rate=None
    rows1 = [
        json.loads(line)
        for line in (work_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows1) == 2
    for row in rows1:
        assert row["games_per_hour"] > 0.0
        assert math.isfinite(row["oracle_ev"])
        assert math.isfinite(row["v_pub_ev"])
        assert math.isfinite(row["norm_entropy"])
    assert rows1[0]["eval_wr"] is None
    assert rows1[0]["action_change_rate"] is None
    assert rows1[1]["eval_wr"] is not None
    assert rows1[1]["eval_bean_ev"] is not None
    assert rows1[1]["canary_pass_rate"] is not None

    # Record probe_batch before simulated Colab VM crash
    probe_before = torch.load(work_dir / "probe_batch.pt", map_location="cpu", weights_only=True)

    # Simulate total Colab local SSD crash (delete work_dir completely; only drive_dir survives!)
    shutil.rmtree(work_dir)
    assert not work_dir.exists()

    # Run 2: --resume for 1 more update (12 -> 18 games) restoring everything from drive_dir
    cfg2 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(bc_path),
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "18",
            "--games-per-update",
            "6",
            "--eval-every-games",
            "12",
            "--eval-pairs",
            "2",
            "--num-workers",
            "2",
            "--fixed-probe-seed",
            "12345",
            "--resume",
        ]
    )
    sum2 = run_rl_training(cfg2)

    assert sum2["resumed_from"] is not None
    assert sum2["update_step"] == 3
    assert sum2["updates_this_session"] == 1
    assert sum2["games_collected"] == 18
    assert sum2["halted"] is False
    assert sum2["pfsp_pool_size"] >= sum1["pfsp_pool_size"]
    assert sum2["best_deploy_path"] is not None and Path(sum2["best_deploy_path"]).is_file()

    # Verify probe_batch.pt was restored bit-identically across crash/resume
    probe_after = torch.load(work_dir / "probe_batch.pt", map_location="cpu", weights_only=True)
    assert torch.equal(probe_before["state_feats"], probe_after["state_feats"])
    assert torch.equal(probe_before["flat_actions"], probe_after["flat_actions"])
    assert torch.equal(probe_before["offsets"], probe_after["offsets"])

    # Verify unbroken 3-row rl_metrics.jsonl and post-warmup action_change_rate + watchdog wiring
    rows2 = [
        json.loads(line)
        for line in (work_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows2) == 3
    assert [r["update_step"] for r in rows2] == [1, 2, 3]
    assert [r["games_collected"] for r in rows2] == [6, 12, 18]
    # Update 3 is post-warmup (critic_warmup_updates=1), so action_change_rate is tracked!
    assert rows2[2]["in_critic_warmup"] is False
    assert rows2[2]["action_change_rate"] is not None
    assert 0.0 <= float(rows2[2]["action_change_rate"]) <= 1.0

    # Verify latest_trainer_state.pt carries restored Watchdog best_eval_wr & PFSPPool
    latest_payload = torch.load(
        work_dir / "latest_trainer_state.pt", map_location="cpu", weights_only=False
    )
    wd_state = latest_payload["watchdog_state_dict"]
    assert wd_state["best_eval_wr"] is not None
    assert math.isclose(float(wd_state["best_eval_wr"]), float(sum2["best_score"]), abs_tol=1e-9)
    assert len(latest_payload["extra_state"]["user_extra_state"]["pfsp_pool"]["entries"]) == sum2["pfsp_pool_size"]

    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# Audit Regression Tests (Findings #1, #2, #4, #5)
# ---------------------------------------------------------------------------


def test_resume_bc_init_fresh_and_preserved_opponents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #2 regression: --resume --bc-init on empty dir loads bc_init (not random),
    and resuming with omitted --hco-avg/--hco-winner preserves exact bc_init opponents."""
    _assert_no_v3_or_newret_loaded()
    cfg_m = _tiny_model_config()
    torch.manual_seed(9999)
    bc_net = DanKSv4Net(cfg_m, deploy_only=True)
    bc_sd = bc_net.deploy_state_dict()
    bc_path = tmp_path / "distinct_bc.pt"
    bc_net.export_deploy_checkpoint(bc_path)

    captured_opps: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = []
    orig_init = RolloutCollector.__init__

    def _spy_init(self: RolloutCollector, *args: object, **kwargs: object) -> None:
        orig_init(self, *args, **kwargs)  # type: ignore[misc]
        captured_opps.append(
            (
                {k: v.clone() for k, v in self._initial_slots["v4_hco_avg"].items()},
                {k: v.clone() for k, v in self._initial_slots["v4_hco_winner"].items()},
            )
        )

    monkeypatch.setattr(RolloutCollector, "__init__", _spy_init)

    work_dir = tmp_path / "resume_empty_work"

    # (a) --resume + --bc-init on EMPTY work_dir MUST warm-start from bc_init (actor frozen during 1-step warmup)
    cfg_a = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(bc_path),
            "--work-dir",
            str(work_dir),
            "--target-games",
            "4",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "999",
            "--eval-pairs",
            "1",
            "--critic-warmup-updates",
            "1",
            "--num-workers",
            "1",
            "--seed",
            "777",
            "--resume",
        ]
    )
    sum_a = run_rl_training(cfg_a)
    assert sum_a["resumed_from"] is None
    assert sum_a["update_step"] == 1

    # Actor weights stayed frozen during critic warmup -> MUST match bc_init bit-identically!
    latest_a = torch.load(work_dir / "latest_trainer_state.pt", map_location="cpu", weights_only=False)
    for k, expected_t in bc_sd.items():
        if not k.startswith("v_pub_head."):
            assert torch.equal(latest_a["model_state_dict"][k], expected_t), (
                f"Actor tensor {k} did not warm-start from bc_init under --resume on empty dir!"
            )

    # Opponents in Run (a) must match bc_init bit-identically.
    assert len(captured_opps) == 1
    for k, expected_t in bc_sd.items():
        assert torch.equal(captured_opps[0][0][k], expected_t)
        assert torch.equal(captured_opps[0][1][k], expected_t)

    # Mutate saved latest actor weights to simulate post-warmup RL policy drift before Run (b).
    for k in latest_a["model_state_dict"]:
        if k.startswith("policy_head."):
            latest_a["model_state_dict"][k] = latest_a["model_state_dict"][k] + 0.25
    torch.save(latest_a, work_dir / "latest_trainer_state.pt")

    # (b) --resume on existing run with omitted --hco-avg/--hco-winner and given --bc-init
    #     MUST still preserve exact bc_init opponent weights (not random init and not drifted RL weights).
    cfg_b = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(bc_path),
            "--work-dir",
            str(work_dir),
            "--target-games",
            "8",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "999",
            "--eval-pairs",
            "1",
            "--critic-warmup-updates",
            "1",
            "--num-workers",
            "1",
            "--seed",
            "777",
            "--resume",
        ]
    )
    sum_b = run_rl_training(cfg_b)
    assert sum_b["resumed_from"] is not None
    assert sum_b["update_step"] == 2
    assert len(captured_opps) == 2
    for k, expected_t in bc_sd.items():
        assert torch.equal(captured_opps[1][0][k], expected_t)
        assert torch.equal(captured_opps[1][1][k], expected_t)

    _assert_no_v3_or_newret_loaded()


def test_pfsp_eviction_unlink_and_no_double_weighting(tmp_path: Path) -> None:
    """Finding #5 regression: evicted PFSP .pt files are unlinked locally & pruned on remote sync,
    and when len(pool) > pfsp_server_slots episodes sample uniformly across the active hot slots."""
    _assert_no_v3_or_newret_loaded()
    cfg_m = _tiny_model_config()
    net = DanKSv4Net(cfg_m, deploy_only=True)

    local_dir = tmp_path / "pfsp_local"
    remote_dir = tmp_path / "pfsp_remote"
    pool = PFSPPool(max_pool_size=2, pool_dir=local_dir, model_config=cfg_m)

    e0 = pool.add_snapshot(net, step=1)
    e1 = pool.add_snapshot(net, step=2)
    pool.update_win_rate(e0.entry_id, 1.0)  # easiest -> will be evicted
    pool.update_win_rate(e1.entry_id, 0.0)
    _sync_pfsp_dir(local_dir, remote_dir, active_names=pool.active_checkpoint_filenames(), prune_stale=True)
    assert len(list(local_dir.glob("*.pt"))) == 2
    assert len(list(remote_dir.glob("*.pt"))) == 2

    assert e0.checkpoint_path is not None
    evicted_name = Path(e0.checkpoint_path).name
    pool.add_snapshot(net, step=3)
    # Evicted .pt file must be deleted locally and pruned from remote mirror.
    assert not (local_dir / evicted_name).exists()
    assert len(list(local_dir.glob("*.pt"))) == 2
    _sync_pfsp_dir(local_dir, remote_dir, active_names=pool.active_checkpoint_filenames(), prune_stale=True)
    assert not (remote_dir / evicted_name).exists()
    assert len(list(remote_dir.glob("*.pt"))) == 2

    # Double-weighting check: when already_weighted_subset=True (len(pool) > pfsp_server_slots),
    # _build_episode_specs must distribute self-play episodes uniformly (~50/50) across active slots
    # even when the two loaded entries have extreme win-rate differences (0.0 vs 1.0)!
    pool_big = PFSPPool(max_pool_size=6, pfsp_p=2.0, pfsp_eps=0.01, model_config=cfg_m)
    entries = [pool_big.add_snapshot(net, step=i) for i in range(4)]
    pool_big.update_win_rate(entries[0].entry_id, 0.0)  # weight ~ 1.01
    pool_big.update_win_rate(entries[1].entry_id, 1.0)  # weight ~ 0.01 (100x smaller!)

    rcfg = RolloutConfig(
        backend="cpu_workers",
        num_workers=1,
        pfsp_server_slots=2,
        target_wild_grad_ratio=0.0,  # 100% self-play for sharp statistical check
        fabledan_vaccine_prob=0.0,
        seed=42,
    )
    collector = RolloutCollector(current_model=net, model_config=cfg_m, config=rcfg)
    active_pair = [("v4_pfsp_0", entries[0].entry_id), ("v4_pfsp_1", entries[1].entry_id)]

    # Case 1: already_weighted_subset=True -> uniform (~50/50) across the 2 active hot slots
    specs_uniform = collector._build_episode_specs(
        400,
        episode_id_start=0,
        active_pfsp=active_pair,
        pfsp_pool=pool_big,
        already_weighted_subset=True,
    )
    cnt_e1_uniform = sum(1 for s in specs_uniform if s.pfsp_entry_id == entries[1].entry_id)
    assert 150 <= cnt_e1_uniform <= 250, f"Expected ~200/400 uniform picks, got {cnt_e1_uniform}"

    # Case 2: already_weighted_subset=False (all entries fit) -> weighted by (1 - wr)^p + eps (~1% for e1)
    specs_weighted = collector._build_episode_specs(
        400,
        episode_id_start=400,
        active_pfsp=active_pair,
        pfsp_pool=pool_big,
        already_weighted_subset=False,
    )
    cnt_e1_weighted = sum(1 for s in specs_weighted if s.pfsp_entry_id == entries[1].entry_id)
    assert cnt_e1_weighted < 30, f"Expected <30/400 PFSP-weighted picks for wr=1.0 entry, got {cnt_e1_weighted}"


def test_tier1_shm_eval_lifecycle_and_error_cleanup() -> None:
    """Finding #4 regression: Tier-1 SHM eval runs cleanly & cleans up workers/SHM on failure."""
    import multiprocessing as mp

    _assert_no_v3_or_newret_loaded()
    cfg_m = _tiny_model_config()
    net = DanKSv4Net(cfg_m, deploy_only=True).eval()

    # Happy path with SHM server on CPU (2 workers, 2 pairs -> genuinely uses SHMInferenceServer!)
    t1_shm = run_tier1_online_eval(
        current_model=net,
        hco_avg_model=net,
        hco_winner_model=net,
        model_config=cfg_m,
        n_pairs=2,
        num_workers=2,
        use_shm_server=True,
        server_device="cpu",
        run_fabledan=False,
        run_canary_9=False,
        run_blind=False,
        bootstrap_B=200,
    )
    assert t1_shm["wild_vs_hco"]["n_pairs"] == 2
    assert t1_shm["wild_vs_hco"]["n_games"] == 4
    assert mp.active_children() == []

    # Error path: invalid hco_avg_temp (NaN) triggers worker-side SHM error; verify clean
    # exception propagation AND zero surviving child processes after try/finally cleanup!
    with pytest.raises(RuntimeError, match="Tier-1 SHM eval worker"):
        run_tier1_online_eval(
            current_model=net,
            hco_avg_model=net,
            hco_winner_model=net,
            model_config=cfg_m,
            n_pairs=2,
            num_workers=2,
            use_shm_server=True,
            server_device="cpu",
            hco_avg_temp=float("nan"),
            run_fabledan=False,
            run_canary_9=False,
            run_blind=False,
            bootstrap_B=100,
        )
    assert mp.active_children() == []
    _assert_no_v3_or_newret_loaded()


def test_tier2_local_v3_duel_real_smoke(tmp_path: Path) -> None:
    """Finding #1 regression: real local 1-pair Tier-2 duel against v3 + NewRet-v3 runs to
    clean settlement with exact v3 IncrementalHistoryFeaturizer / build_context parity
    and ZERO v3 leakage into the parent process."""
    _assert_no_v3_or_newret_loaded()
    v3_root = _REPO_ROOT / "versions" / "v3"
    v3_ckpt_candidates = (
        _REPO_ROOT / "checkpoints" / "top10_selector_v3_online.pt",
        _REPO_ROOT / "build" / "kaggle_cpu_eval_phase1" / "isolated" / "weights" / "top10_selector_v3_online.pt",
    )
    v3_ckpt = next((p for p in v3_ckpt_candidates if p.is_file()), None)
    if not (v3_root / "DanKS").is_dir() or v3_ckpt is None:
        pytest.skip("versions/v3 or local v3 checkpoint not present on disk")

    cfg_m = _tiny_model_config()
    v4_ckpt = tmp_path / "v4_tiny_deploy.pt"
    DanKSv4Net(cfg_m, deploy_only=True).export_deploy_checkpoint(v4_ckpt)

    res = run_tier2_local_v3_duel(
        v4_deploy_ckpt=v4_ckpt,
        v3_ckpt=v3_ckpt,
        n_pairs=1,
        num_workers=1,
        max_partitions=8,
        budget_sec=0.05,
        bootstrap_B=200,
        allow_colab_override=False,
    )
    assert res["tier"] == 2 and res["uses_newret"] is True
    duel = res["duel"]
    assert duel["n_pairs"] == 1
    assert duel["n_games"] == 2
    assert 0.0 <= duel["win_rate"] <= 1.0
    assert -4.0 <= duel["bean_ev"] <= 4.0
    assert duel["avg_steps"] > 10.0

    # Running Tier-2 in spawn worker keeps parent process 100% free of versions/v3 imports!
    _assert_no_v3_or_newret_loaded()


def test_fresh_run_dir_guard_preset_mismatch_and_resume_without_bc_init(tmp_path: Path) -> None:
    """Round 2 audit regressions:
    1. resume=False fails fast with FileExistsError if work_dir OR drive_dir has stale state.
    2. resume=True refuses smoke_local <-> L4 preset mismatch (while allowing L4->L4 continuation).
    3. resume=True WITHOUT --bc-init recovers non-default ModelConfig from latest_trainer_state.pt.
    """
    _assert_no_v3_or_newret_loaded()

    # Verify L4 -> L4 preset continuation is allowed while smoke_local <-> L4 is blocked
    _validate_resume_preset("phase3_l4_500k", "phase3_l4_1m")
    _validate_resume_preset("smoke_local", "smoke_local")
    with pytest.raises(ValueError, match="incompatible preset"):
        _validate_resume_preset("phase25_l4_50k", "smoke_local")

    # 1. Fail-fast on stale state artifacts in work_dir OR drive_dir when resume=False
    for stale_rel in (
        "best_model.pt",
        "latest_trainer_state.pt",
        "rl_metrics.jsonl",
        "milestones/u000001.pt",
        "pfsp_pool/pfsp_001.pt",
    ):
        # Test conflict in work_dir
        w_dirty = tmp_path / f"w_{stale_rel.replace('/', '_')}"
        (w_dirty / stale_rel).parent.mkdir(parents=True, exist_ok=True)
        (w_dirty / stale_rel).write_text("stale", encoding="utf-8")
        cfg_w = config_from_cli_args(
            ["--preset", "smoke_local", "--work-dir", str(w_dirty), "--target-games", "4"]
        )
        with pytest.raises(FileExistsError, match="Refusing fresh run"):
            run_rl_training(cfg_w)

        # Test conflict in drive_dir (with clean work_dir)
        w_clean = tmp_path / f"wc_{stale_rel.replace('/', '_')}"
        d_dirty = tmp_path / f"d_{stale_rel.replace('/', '_')}"
        (d_dirty / stale_rel).parent.mkdir(parents=True, exist_ok=True)
        (d_dirty / stale_rel).write_text("stale", encoding="utf-8")
        cfg_d = config_from_cli_args(
            [
                "--preset",
                "smoke_local",
                "--work-dir",
                str(w_clean),
                "--drive-dir",
                str(d_dirty),
                "--target-games",
                "4",
            ]
        )
        with pytest.raises(FileExistsError, match="Refusing fresh run"):
            run_rl_training(cfg_d)

    # 2 & 3. Run 1 with tiny non-default ModelConfig (d_model=64, d_action=32) via --bc-init
    cfg_m = _tiny_model_config()
    bc_path = tmp_path / "tiny_arch_bc.pt"
    DanKSv4Net(cfg_m, deploy_only=True).export_deploy_checkpoint(bc_path)

    work_dir = tmp_path / "r2_work"
    drive_dir = tmp_path / "r2_drive"
    cfg1 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(bc_path),
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "4",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "999",
            "--eval-pairs",
            "1",
            "--num-workers",
            "1",
        ]
    )
    sum1 = run_rl_training(cfg1)
    assert sum1["update_step"] == 1

    # Calling resume=False into the completed work_dir / drive_dir must now fail fast!
    with pytest.raises(FileExistsError, match="Refusing fresh run"):
        run_rl_training(cfg1)

    # Attempting to resume smoke_local checkpoint under phase25_l4_50k must raise ValueError!
    cfg_bad_preset = config_from_cli_args(
        [
            "--preset",
            "phase25_l4_50k",
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--resume",
        ]
    )
    with pytest.raises(ValueError, match="incompatible preset"):
        run_rl_training(cfg_bad_preset)

    # Wipe local work_dir and resume WITHOUT --bc-init: must recover tiny ModelConfig
    # (d_model=64, d_action=32) from drive_dir/latest_trainer_state.pt cleanly with zero shape mismatch!
    shutil.rmtree(work_dir)
    cfg_resume_no_bc = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "8",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "999",
            "--eval-pairs",
            "1",
            "--num-workers",
            "1",
            "--resume",
        ]
    )
    assert cfg_resume_no_bc.bc_init is None
    sum2 = run_rl_training(cfg_resume_no_bc)
    assert sum2["resumed_from"] is not None
    assert sum2["update_step"] == 2
    assert sum2["games_collected"] == 8

    resumed_payload = torch.load(
        work_dir / "latest_trainer_state.pt", map_location="cpu", weights_only=False
    )
    saved_mc = resumed_payload["extra_state"]["user_extra_state"]["model_config"]
    assert saved_mc["d_model"] == 64 and saved_mc["d_action"] == 32
    _assert_no_v3_or_newret_loaded()


def test_eval_use_shm_cli_flags_and_cpu_workers_gating() -> None:
    """Wave 3B/5 audit: --eval-use-shm / --no-eval-use-shm CLI wiring and cpu_workers gating."""
    cuda_dev = torch.device("cuda")
    cpu_dev = torch.device("cpu")

    # Wave 5 L4 preset defaults eval_use_shm=False (avoids L1 dual-SHM VRAM doubling)
    cfg_l4 = config_from_cli_args(["--preset", "phase25_l4_50k"])
    assert cfg_l4.eval_use_shm is False
    assert _resolve_eval_use_shm(cfg_l4, cuda_dev) is False

    # Explicit --eval-use-shm enables SHM eval on shm_gpu + CUDA (never on CPU)
    cfg_shm_on = config_from_cli_args(["--preset", "phase25_l4_50k", "--eval-use-shm"])
    assert cfg_shm_on.eval_use_shm is True
    assert _resolve_eval_use_shm(cfg_shm_on, cuda_dev) is True
    assert _resolve_eval_use_shm(cfg_shm_on, cpu_dev) is False

    # --no-eval-use-shm disables SHM eval even on shm_gpu + CUDA
    cfg_no_shm = config_from_cli_args(["--preset", "phase25_l4_50k", "--no-eval-use-shm"])
    assert cfg_no_shm.eval_use_shm is False
    assert _resolve_eval_use_shm(cfg_no_shm, cuda_dev) is False

    # --backend cpu_workers forces use_shm_server=False even if --eval-use-shm is True on CUDA
    cfg_cpu_w = config_from_cli_args(
        ["--preset", "phase25_l4_50k", "--backend", "cpu_workers", "--eval-use-shm"]
    )
    assert cfg_cpu_w.eval_use_shm is True
    assert cfg_cpu_w.backend == "cpu_workers"
    assert _resolve_eval_use_shm(cfg_cpu_w, cuda_dev) is False


def test_wave4_presets_rollout_temps_cli_and_selfplay_vaccine() -> None:
    """Wave 5 Rev 2: verify all 4 presets, rollout temps, self-play FableDan vaccine, and CLI flags."""
    _assert_no_v3_or_newret_loaded()

    # 1. RolloutConfig default rollout temperatures & max_shm_n
    rc_default = RolloutConfig()
    assert rc_default.max_shm_n == 2048
    assert rc_default.hco_avg_temperature == pytest.approx(0.7)
    assert rc_default.hco_winner_temperature == pytest.approx(0.7)
    assert rc_default.pfsp_opp_temperature == pytest.approx(0.85)
    assert rc_default.v4_current_temperature == pytest.approx(1.0)
    assert rc_default.fabledan_temperature == pytest.approx(0.08)

    # 2. All 4 presets exact Wave 5 Rev 2 hyperparameters
    c_smoke = make_preset_config("smoke_local")
    assert c_smoke.eval_at_step_zero is False
    assert c_smoke.seed_pfsp_with_bc is False
    assert c_smoke.seed_pfsp_with_hco_winner is False
    assert c_smoke.v4_current_temperature == pytest.approx(1.0)
    assert c_smoke.ref_kl_coef == pytest.approx(0.0)
    assert c_smoke.ref_kl_coef_end is None
    assert c_smoke.ref_kl_fwd_weight == pytest.approx(0.0)
    assert c_smoke.logit_l2_coef == pytest.approx(0.0)
    assert c_smoke.critic_weight_decay == pytest.approx(1e-4)
    assert c_smoke.critic_warmup_use_oos_mc is False
    assert c_smoke.normalize_adv_by_regime is True
    assert c_smoke.target_wild_grad_ratio == pytest.approx(0.50)
    assert c_smoke.fabledan_vaccine_prob == pytest.approx(0.0)
    assert c_smoke.ent_coef == pytest.approx(0.0015)
    assert c_smoke.target_kl == pytest.approx(0.015)
    assert c_smoke.eval_blind is False
    assert c_smoke.max_shm_n == 512
    assert c_smoke.max_plateau_evals == 10
    assert c_smoke.max_change_rate == pytest.approx(0.55)
    assert c_smoke.action_spike_patience == 2

    c_50k = make_preset_config("phase25_l4_50k")
    c_500k = make_preset_config("phase3_l4_500k")
    c_1m = make_preset_config("phase3_l4_1m")

    for c_l4 in (c_50k, c_500k, c_1m):
        assert c_l4.max_shm_n == 2048
        assert c_l4.games_per_update == 256
        assert c_l4.target_wild_grad_ratio == pytest.approx(0.45)
        assert c_l4.fabledan_vaccine_prob == pytest.approx(0.20)
        assert c_l4.v4_current_temperature == pytest.approx(0.80)
        assert c_l4.hco_avg_temperature == pytest.approx(0.70)
        assert c_l4.hco_winner_temperature == pytest.approx(0.25)
        assert c_l4.pfsp_opp_temperature == pytest.approx(0.0)
        assert c_l4.fabledan_temperature == pytest.approx(0.08)
        assert c_l4.actor_lr == pytest.approx(4e-5)
        assert c_l4.actor_lr_min == pytest.approx(1e-5)
        assert c_l4.v_pub_lr == pytest.approx(2e-4)
        assert c_l4.critic_lr == pytest.approx(2e-4)
        assert c_l4.critic_weight_decay == pytest.approx(1e-3)
        assert c_l4.critic_warmup_updates == 12
        assert c_l4.critic_warmup_min_updates == 6
        assert c_l4.critic_warmup_target_ev == pytest.approx(0.22)
        assert c_l4.critic_warmup_use_oos_mc is True
        assert c_l4.normalize_adv_by_regime is True
        assert c_l4.ent_coef == pytest.approx(0.0015)
        assert c_l4.target_kl == pytest.approx(0.015)
        assert c_l4.ref_kl_coef == pytest.approx(0.025)
        assert c_l4.ref_kl_fwd_weight == pytest.approx(0.20)
        assert c_l4.logit_l2_coef == pytest.approx(1e-4)
        assert c_l4.eval_at_step_zero is True
        assert c_l4.eval_blind is True
        assert c_l4.eval_use_shm is False
        assert c_l4.seed_pfsp_with_bc is True
        assert c_l4.seed_pfsp_with_hco_winner is True
        assert c_l4.pfsp_ema_alpha == pytest.approx(0.03)
        assert c_l4.pfsp_admit_max_drop == pytest.approx(0.03)
        assert c_l4.max_plateau_evals == 10
        assert c_l4.max_change_rate == pytest.approx(0.55)
        assert c_l4.action_spike_patience == 2

    assert c_50k.target_games == 50_000
    assert c_50k.eval_every_games == 10_000
    assert c_50k.eval_pairs == 120
    assert c_50k.milestone_every_games == 10_000
    assert c_50k.ref_kl_coef_end == pytest.approx(0.015)
    assert c_50k.ref_kl_decay_updates == 200
    assert c_50k.actor_lr_decay_updates == 200

    assert c_500k.target_games == 500_000
    assert c_500k.eval_every_games == 20_000
    assert c_500k.eval_pairs == 150
    assert c_500k.milestone_every_games == 50_000
    assert c_500k.ref_kl_coef_end == pytest.approx(0.008)
    assert c_500k.ref_kl_decay_updates == 1000
    assert c_500k.actor_lr_decay_updates == 1954

    assert c_1m.target_games == 1_000_000
    assert c_1m.eval_every_games == 25_000
    assert c_1m.eval_pairs == 150
    assert c_1m.milestone_every_games == 50_000
    assert c_1m.ref_kl_coef_end == pytest.approx(0.008)
    assert c_1m.ref_kl_decay_updates == 2000
    assert c_1m.actor_lr_decay_updates == 3907

    # 3. CLI flag parsing for all Wave 5 knobs
    cfg_cli = config_from_cli_args(
        [
            "--preset",
            "phase25_l4_50k",
            "--ref-anchor",
            "/tmp/anchor.pt",
            "--ent-coef",
            "0.002",
            "--target-kl",
            "0.012",
            "--ref-kl-coef",
            "0.03",
            "--ref-kl-coef-end",
            "0.005",
            "--ref-kl-fwd-weight",
            "0.35",
            "--ref-kl-decay-updates",
            "250",
            "--actor-lr-min",
            "0.000005",
            "--actor-lr-decay-updates",
            "300",
            "--logit-l2-coef",
            "0.0002",
            "--critic-weight-decay",
            "0.02",
            "--critic-warmup-min-updates",
            "4",
            "--critic-warmup-target-ev",
            "0.25",
            "--no-critic-warmup-use-oos-mc",
            "--no-normalize-adv-by-regime",
            "--target-wild-grad-ratio",
            "0.3",
            "--v4-current-temp",
            "0.75",
            "--hco-avg-temp",
            "0.65",
            "--hco-winner-temp",
            "0.20",
            "--pfsp-opp-temp",
            "0.10",
            "--fabledan-temp",
            "0.05",
            "--pfsp-ema-alpha",
            "0.05",
            "--pfsp-admit-max-drop",
            "0.04",
            "--max-shm-n",
            "3072",
            "--blind-path",
            "/tmp/blind47.jsonl",
            "--manifest-path",
            "/tmp/manifest.json",
            "--no-eval-at-step-zero",
            "--no-seed-pfsp-with-bc",
            "--no-seed-pfsp-with-hco-winner",
            "--no-eval-blind",
        ]
    )
    assert cfg_cli.ref_anchor == "/tmp/anchor.pt"
    assert cfg_cli.ent_coef == pytest.approx(0.002)
    assert cfg_cli.target_kl == pytest.approx(0.012)
    assert cfg_cli.ref_kl_coef == pytest.approx(0.03)
    assert cfg_cli.ref_kl_coef_end == pytest.approx(0.005)
    assert cfg_cli.ref_kl_fwd_weight == pytest.approx(0.35)
    assert cfg_cli.ref_kl_decay_updates == 250
    assert cfg_cli.actor_lr_min == pytest.approx(5e-6)
    assert cfg_cli.actor_lr_decay_updates == 300
    assert cfg_cli.logit_l2_coef == pytest.approx(0.0002)
    assert cfg_cli.critic_weight_decay == pytest.approx(0.02)
    assert cfg_cli.critic_warmup_min_updates == 4
    assert cfg_cli.critic_warmup_target_ev == pytest.approx(0.25)
    assert cfg_cli.critic_warmup_use_oos_mc is False
    assert cfg_cli.normalize_adv_by_regime is False
    assert cfg_cli.target_wild_grad_ratio == pytest.approx(0.3)
    assert cfg_cli.v4_current_temperature == pytest.approx(0.75)
    assert cfg_cli.hco_avg_temperature == pytest.approx(0.65)
    assert cfg_cli.hco_winner_temperature == pytest.approx(0.20)
    assert cfg_cli.pfsp_opp_temperature == pytest.approx(0.10)
    assert cfg_cli.fabledan_temperature == pytest.approx(0.05)
    assert cfg_cli.pfsp_ema_alpha == pytest.approx(0.05)
    assert cfg_cli.pfsp_admit_max_drop == pytest.approx(0.04)
    assert cfg_cli.max_shm_n == 3072
    assert cfg_cli.blind_path == "/tmp/blind47.jsonl"
    assert cfg_cli.manifest_path == "/tmp/manifest.json"
    assert cfg_cli.eval_at_step_zero is False
    assert cfg_cli.seed_pfsp_with_bc is False
    assert cfg_cli.seed_pfsp_with_hco_winner is False
    assert cfg_cli.eval_blind is False

    cfg_cli_on = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--eval-at-step-zero",
            "--seed-pfsp-with-bc",
            "--seed-pfsp-with-hco-winner",
            "--critic-warmup-use-oos-mc",
            "--normalize-adv-by-regime",
            "--eval-blind",
        ]
    )
    assert cfg_cli_on.eval_at_step_zero is True
    assert cfg_cli_on.seed_pfsp_with_bc is True
    assert cfg_cli_on.seed_pfsp_with_hco_winner is True
    assert cfg_cli_on.critic_warmup_use_oos_mc is True
    assert cfg_cli_on.normalize_adv_by_regime is True
    assert cfg_cli_on.eval_blind is True

    # 4. Self-play FableDan vaccine & rollout temperatures in RolloutCollector._build_episode_specs
    tiny_cfg = _tiny_model_config()
    tiny_net = DanKSv4Net(tiny_cfg, deploy_only=True)
    pfsp = PFSPPool(max_pool_size=4, pool_dir=None, model_config=tiny_cfg)
    entry = pfsp.add_snapshot(tiny_net, step=0)
    collector = RolloutCollector(
        current_model=tiny_net,
        model_config=tiny_cfg,
        config=RolloutConfig(
            backend="cpu_workers",
            num_workers=1,
            target_wild_grad_ratio=0.25,
            fabledan_vaccine_prob=0.50,
            enable_fabledan_vaccine=True,
            seed=20261207,
        ),
    )
    collector.fabledan_available = True  # Deterministic unit test without spawning workers
    specs = collector._build_episode_specs(
        200,
        episode_id_start=0,
        active_pfsp=[("v4_pfsp_0", entry.entry_id)],
        pfsp_pool=pfsp,
        already_weighted_subset=True,
    )
    wild_specs = [s for s in specs if s.partner_mode == PARTNER_MODE_WILD]
    sp_specs = [s for s in specs if s.partner_mode == PARTNER_MODE_SELFPLAY]
    sp_vac = [s for s in sp_specs if s.is_vaccine]
    sp_pfsp = [s for s in sp_specs if not s.is_vaccine]
    wild_non_vac = [s for s in wild_specs if not s.is_vaccine]

    # 25% wild grad ratio -> ~40% wild games / ~60% self-play games
    assert 60 <= len(wild_specs) <= 100
    assert 100 <= len(sp_specs) <= 140
    assert len(sp_vac) >= 10, f"Expected self-play vaccine games, got {len(sp_vac)}"
    assert len(sp_pfsp) >= 50
    assert len(wild_non_vac) >= 20

    for s in sp_vac:
        assert s.pfsp_entry_id is None
        assert len(s.record_seats) == 2
        opp_seats = [i for i in range(4) if i not in s.record_seats]
        for rs in s.record_seats:
            assert s.seat_policies[rs] == ("v4", "v4_current", 1.0)
        for os_ in opp_seats:
            assert s.seat_policies[os_] == ("fabledan", "fabledan", 0.08)

    for s in sp_pfsp:
        assert s.pfsp_entry_id == entry.entry_id
        opp_seats = [i for i in range(4) if i not in s.record_seats]
        for os_ in opp_seats:
            assert s.seat_policies[os_] == ("v4", "v4_pfsp_0", 0.85)

    for s in wild_non_vac:
        v4_s = s.record_seats[0]
        partner_s = (v4_s + 2) % 4
        assert s.seat_policies[partner_s] == ("v4", "v4_hco_avg", 0.7)
        for os_ in ((v4_s + 1) % 4, (v4_s + 3) % 4):
            assert s.seat_policies[os_] == ("v4", "v4_hco_winner", 0.7)


def test_wave4_trust_region_step0_eval_pfsp_seed_and_resume(tmp_path: Path) -> None:
    """Wave 4 Step 2 end-to-end mini smoke:
    - Step-0 baseline eval writes update_step=0 row & seeds best_deploy.pt;
    - PFSPPool seeded at step 0 with bc_init_anchor (pfsp_pool_size >= 1 at u=0);
    - Frozen ref_model KL, logit L2, oracle_ev_pre, oracle_ev_pre_mc active and finite
      BOTH before AND after VM wipe + --resume --bc-init ...!
    """
    _assert_no_v3_or_newret_loaded()

    cfg_m = _tiny_model_config()
    bc_path = tmp_path / "wave4_bc_init.pt"
    DanKSv4Net(cfg_m, deploy_only=True).export_deploy_checkpoint(bc_path)

    work_dir = tmp_path / "w4_work"
    drive_dir = tmp_path / "w4_drive"

    common_args = [
        "--preset",
        "smoke_local",
        "--bc-init",
        str(bc_path),
        "--work-dir",
        str(work_dir),
        "--drive-dir",
        str(drive_dir),
        "--games-per-update",
        "4",
        "--eval-every-games",
        "999",
        "--eval-pairs",
        "1",
        "--num-workers",
        "1",
        "--critic-warmup-updates",
        "1",
        "--ref-kl-coef",
        "0.02",
        "--ref-kl-coef-end",
        "0.003",
        "--ref-kl-decay-updates",
        "10",
        "--logit-l2-coef",
        "0.0001",
        "--critic-weight-decay",
        "0.01",
        "--eval-at-step-zero",
        "--seed-pfsp-with-bc",
    ]

    # Run 1: u=0 baseline eval + u=1 (critic warmup) + u=2 (post-warmup actor w/ ref_kl)
    cfg1 = config_from_cli_args([*common_args, "--target-games", "8"])
    sum1 = run_rl_training(cfg1)
    assert sum1["update_step"] == 2
    assert sum1["games_collected"] == 8
    assert sum1["pfsp_pool_size"] >= 1
    assert (work_dir / "best_deploy.pt").is_file()
    assert (drive_dir / "best_deploy.pt").is_file()
    best_net, best_meta = load_deploy_checkpoint(work_dir / "best_deploy.pt", map_location="cpu")
    assert best_net.deploy_only is True
    assert "eval_wr" in best_meta

    rows1 = [
        json.loads(line)
        for line in (work_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["update_step"] for r in rows1] == [0, 1, 2]

    # Verify u=0 baseline row
    r0 = rows1[0]
    assert r0["games_collected"] == 0
    assert r0["eval_wr"] is not None and 0.0 <= r0["eval_wr"] <= 1.0
    assert r0["saved_best"] is True
    assert r0["pfsp_pool_size"] == 1
    assert r0["oracle_ev_pre"] is None
    assert r0["oracle_ev_pre_mc"] is None
    assert r0["ref_kl"] == 0.0
    assert r0["ref_kl_coef"] == 0.0
    assert r0["logit_l2_loss"] == 0.0

    # Verify u=1 (critic warmup) & u=2 (post-warmup actor with active ref_kl & logit_l2)
    r1, r2 = rows1[1], rows1[2]
    assert r1["in_critic_warmup"] is True
    assert r1["ref_kl_coef"] == 0.0
    for r in (r1, r2):
        for k in ("oracle_ev_pre", "oracle_ev_pre_mc", "ref_kl", "ref_kl_coef", "logit_l2_loss"):
            assert k in r and r[k] is not None and math.isfinite(float(r[k]))

    assert r2["in_critic_warmup"] is False
    assert r2["ref_kl_coef"] == pytest.approx(0.02, abs=1e-6)
    assert r2["ref_kl"] >= 0.0
    assert r2["logit_l2_loss"] > 0.0

    # Simulate Colab VM wipe and resume with --resume --bc-init ... for u=3
    shutil.rmtree(work_dir)
    cfg2 = config_from_cli_args([*common_args, "--target-games", "12", "--resume"])
    sum2 = run_rl_training(cfg2)
    assert sum2["resumed_from"] is not None
    assert sum2["update_step"] == 3
    assert sum2["games_collected"] == 12
    assert sum2["pfsp_pool_size"] >= 1

    rows2 = [
        json.loads(line)
        for line in (work_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # No duplicate u=0 row on resume; u=3 cleanly appended
    assert [r["update_step"] for r in rows2] == [0, 1, 2, 3]
    r3 = rows2[3]
    assert r3["in_critic_warmup"] is False
    for k in ("oracle_ev_pre", "oracle_ev_pre_mc", "ref_kl", "ref_kl_coef", "logit_l2_loss"):
        assert k in r3 and r3[k] is not None and math.isfinite(float(r3[k]))
    # Decayed beta_1 = 0.02 + (1 / 10) * (0.003 - 0.02) = 0.0183 -> proves ref_model re-wired on resume!
    assert r3["ref_kl_coef"] > 0.0
    assert r3["ref_kl_coef"] == pytest.approx(0.0183, abs=1e-5)
    assert r3["ref_kl"] >= 0.0
    assert r3["logit_l2_loss"] > 0.0
    _assert_no_v3_or_newret_loaded()


def test_wave4_resume_overrides_watchdog_wild_ratio_and_no_bc_init_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 4 Red-Line Audit [MEDIUM #2] regression:
    1. Resuming an older checkpoint (WatchdogConfig 6/0.45/1, target_wild_grad_ratio=0.50)
       under Wave 4 defaults + --target-wild-grad-ratio 0.25 re-applies WatchdogConfig
       (10/0.55/2, preserving critic_warmup_updates) AND live EpisodeModeScheduler
       (target_wild_grad_ratio=0.25, wild_game_prob=0.40, preserving prior game counters).
    2. Resuming WITHOUT --bc-init when ref_kl_coef > 0 logs a clear warning and continues
       cleanly with ref_kl == 0.0 and ref_kl_coef == 0.0 (no crash).
    """
    _assert_no_v3_or_newret_loaded()

    cfg_m = _tiny_model_config()
    bc_path = tmp_path / "legacy_bc.pt"
    DanKSv4Net(cfg_m, deploy_only=True).export_deploy_checkpoint(bc_path)

    work_dir = tmp_path / "w4_ov_work"
    drive_dir = tmp_path / "w4_ov_drive"

    # 1. Produce an older-style checkpoint with WatchdogConfig(6, 0.45, 1) & wild ratio 0.50
    cfg1 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(bc_path),
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "4",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "999",
            "--eval-pairs",
            "1",
            "--num-workers",
            "1",
            "--critic-warmup-updates",
            "1",
            "--target-wild-grad-ratio",
            "0.50",
        ]
    )
    cfg1.max_plateau_evals = 6
    cfg1.max_change_rate = 0.45
    cfg1.action_spike_patience = 1
    sum1 = run_rl_training(cfg1)
    assert sum1["update_step"] == 1
    assert sum1["games_collected"] == 4

    # Verify old values are indeed persisted inside latest_trainer_state.pt before resume
    ckpt1 = torch.load(work_dir / "latest_trainer_state.pt", map_location="cpu", weights_only=False)
    old_wd_cfg = ckpt1["extra_state"]["trainer_state_dict"]["watchdog"]["config"]
    assert old_wd_cfg["max_plateau_evals"] == 6
    assert old_wd_cfg["max_change_rate"] == pytest.approx(0.45)
    assert old_wd_cfg["action_spike_patience"] == 1
    old_ms = ckpt1["extra_state"]["user_extra_state"]["mode_scheduler"]
    assert old_ms["target_wild_grad_ratio"] == pytest.approx(0.50)
    assert old_ms["wild_games"] + old_ms["self_play_games"] == 4

    # 2. Spy on live RolloutCollector.collect during resumed run to verify in-flight scheduler state
    observed_live_sched: list[tuple[float, float, int]] = []
    orig_collect = RolloutCollector.collect

    def _spy_collect(self: RolloutCollector, *args, **kwargs):
        ms = self.mode_scheduler
        observed_live_sched.append(
            (
                float(ms.target_wild_grad_ratio),
                float(ms.wild_game_prob),
                int(ms.wild_games + ms.self_play_games),
            )
        )
        return orig_collect(self, *args, **kwargs)

    monkeypatch.setattr(RolloutCollector, "collect", _spy_collect)
    capsys.readouterr()  # Clear prior stdout

    # Resume WITHOUT --bc-init while requesting ref_kl_coef=0.02 & target_wild_grad_ratio=0.25
    cfg2 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "8",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "999",
            "--eval-pairs",
            "1",
            "--num-workers",
            "1",
            "--critic-warmup-updates",
            "5",  # Must NOT clobber checkpoint's already-unfrozen critic_warmup_updates!
            "--target-wild-grad-ratio",
            "0.25",
            "--ref-kl-coef",
            "0.02",
            "--resume",
        ]
    )
    assert cfg2.bc_init is None
    assert cfg2.max_plateau_evals == 10
    assert cfg2.max_change_rate == pytest.approx(0.55)
    assert cfg2.action_spike_patience == 2

    sum2 = run_rl_training(cfg2)
    out = capsys.readouterr().out
    assert sum2["resumed_from"] is not None
    assert sum2["update_step"] == 2
    assert sum2["games_collected"] == 8

    # Wave 5 M6: omitting --bc-init on --resume recovers bc_init from run_config.json so
    # frozen ref_model stays ACTIVE (ref_kl_coef == 0.02)!
    assert "Recovered --bc-init from run_config.json" in out
    rows = [
        json.loads(line)
        for line in (work_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["update_step"] for r in rows] == [1, 2]
    assert rows[-1]["ref_kl_coef"] == pytest.approx(0.02, abs=1e-6)
    assert rows[-1]["ref_kl"] >= 0.0

    # Verify live EpisodeModeScheduler had target=0.25, wild_game_prob=0.40, and preserved prior 4 games!
    assert len(observed_live_sched) == 1
    live_r, live_p_wild, live_prior_games = observed_live_sched[0]
    assert live_r == pytest.approx(0.25)
    assert live_p_wild == pytest.approx(0.40)
    assert live_prior_games == 4

    # Verify persisted resumed checkpoint has updated WatchdogConfig (10/0.55/2, warmup=1 intact)
    # and updated EpisodeModeScheduler (0.25, cumulative 8 games)
    ckpt2 = torch.load(work_dir / "latest_trainer_state.pt", map_location="cpu", weights_only=False)
    new_wd_cfg = ckpt2["extra_state"]["trainer_state_dict"]["watchdog"]["config"]
    assert new_wd_cfg["max_plateau_evals"] == 10
    assert new_wd_cfg["max_change_rate"] == pytest.approx(0.55)
    assert new_wd_cfg["action_spike_patience"] == 2
    assert new_wd_cfg["critic_warmup_updates"] == 1

    new_ms = ckpt2["extra_state"]["user_extra_state"]["mode_scheduler"]
    assert new_ms["target_wild_grad_ratio"] == pytest.approx(0.25)
    assert new_ms["wild_games"] + new_ms["self_play_games"] == 8

    # Wave 5 M6 fail-fast guard: if bc_init file is missing on --resume AND ref_kl_coef > 0,
    # refusing to silently disable KL anchor must raise RuntimeError!
    bc_path.unlink()
    cfg3_fail = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "12",
            "--games-per-update",
            "4",
            "--ref-kl-coef",
            "0.02",
            "--resume",
        ]
    )
    with pytest.raises(RuntimeError, match="Refusing to resume with ref_kl_coef"):
        run_rl_training(cfg3_fail)
    _assert_no_v3_or_newret_loaded()


def test_wave5_fabledan_dedup_top3_boltzmann() -> None:
    """Wave 5 M4: V4FableDanAgent deduplicates suit-isomorphic moves before Top-3 Boltzmann sampling."""
    _assert_no_v3_or_newret_loaded()

    class _DummyEnv:
        raw_legal_actions = [
            ("Single", "A", ["SA"]),  # idx 0: best of semantic ("Single", "A", 1)
            ("Single", "A", ["HA"]),  # idx 1: suit-isomorphic dup
            ("Single", "A", ["CA"]),  # idx 2: suit-isomorphic dup
            ("Single", "A", ["DA"]),  # idx 3: suit-isomorphic dup
            ("Pair", "K", ["SK", "HK"]),  # idx 4: #2 distinct move
            ("Bomb", "5", ["S5", "H5", "C5", "D5"]),  # idx 5: #3 distinct move
            ("PASS", "PASS", []),  # idx 6: #4 distinct move (outside top-3)
        ]

    # Instantiate without touching disk weights via __new__ and stub q_values.
    agent = V4FableDanAgent.__new__(V4FableDanAgent)
    q_arr = np.array([10.0, 9.99, 9.98, 9.97, 9.95, 9.90, 1.0], dtype=np.float32)
    agent.q_values = lambda _env: q_arr  # type: ignore[method-assign]

    env = _DummyEnv()
    # Greedy (T <= 1e-6) remains bit-exact argmax -> 0
    assert agent.select_action(env, temperature=0.0) == 0  # type: ignore[arg-type]

    # Stochastic T=0.25 must sample ONLY from top-3 distinct semantic moves {0, 4, 5},
    # NEVER from duplicate slots {1, 2, 3} or rank-4 move {6}.
    rng = random.Random(20261207)
    draws = [
        agent.select_action(env, temperature=0.25, rng=rng)  # type: ignore[arg-type]
        for _ in range(250)
    ]
    drawn_set = set(draws)
    assert drawn_set.issubset({0, 4, 5}), f"Unexpected indices sampled: {drawn_set}"
    assert drawn_set == {0, 4, 5}, f"Expected all 3 distinct top moves sampled, got {drawn_set}"


def test_wave5_opponent_bucket_tagging_and_oracle_backfill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 5 Rev 2 #1: verify opponent_bucket (0..3) tagging + OracleCritic backfill wiring."""
    _assert_no_v3_or_newret_loaded()

    tiny_cfg = _tiny_model_config()
    tiny_net = DanKSv4Net(tiny_cfg, deploy_only=False)
    pfsp = PFSPPool(max_pool_size=6, pool_dir=None, model_config=tiny_cfg)
    e_pin = pfsp.add_snapshot(tiny_net, step=0, entry_id="anchor_bc", pinned=True)
    e_hist = pfsp.add_snapshot(tiny_net, step=10, entry_id="hist_u10", pinned=False)

    collector = RolloutCollector(
        current_model=tiny_net,
        model_config=tiny_cfg,
        config=RolloutConfig(
            backend="cpu_workers",
            num_workers=1,
            target_wild_grad_ratio=0.45,
            fabledan_vaccine_prob=0.40,
            enable_fabledan_vaccine=True,
            normalize_adv_by_regime=True,
            seed=20261207,
        ),
    )
    collector.fabledan_available = True
    specs = collector._build_episode_specs(
        240,
        episode_id_start=0,
        active_pfsp=[("v4_pfsp_0", e_pin.entry_id), ("v4_pfsp_1", e_hist.entry_id)],
        pfsp_pool=pfsp,
        already_weighted_subset=True,
    )

    buckets_seen = {s.opponent_bucket for s in specs}
    regimes_seen = {s.regime_id for s in specs}
    assert buckets_seen == {
        OPP_BUCKET_HCO_WINNER,
        OPP_BUCKET_FABLEDAN,
        OPP_BUCKET_PFSP_ANCHOR,
        OPP_BUCKET_PFSP_HIST,
    }
    assert regimes_seen == {
        REGIME_WILD_HCO,
        REGIME_WILD_FABLEDAN,
        REGIME_SP_PFSP,
        REGIME_SP_FABLEDAN,
    }
    for s in specs:
        if s.partner_mode == PARTNER_MODE_WILD:
            if s.is_vaccine:
                assert s.opponent_bucket == OPP_BUCKET_FABLEDAN
                assert s.regime_id == REGIME_WILD_FABLEDAN
            else:
                assert s.opponent_bucket == OPP_BUCKET_HCO_WINNER
                assert s.regime_id == REGIME_WILD_HCO
        else:
            if s.is_vaccine:
                assert s.opponent_bucket == OPP_BUCKET_FABLEDAN
                assert s.regime_id == REGIME_SP_FABLEDAN
            elif s.pfsp_entry_id == e_pin.entry_id:
                assert s.opponent_bucket == OPP_BUCKET_PFSP_ANCHOR
                assert s.regime_id == REGIME_SP_PFSP
            else:
                assert s.opponent_bucket == OPP_BUCKET_PFSP_HIST
                assert s.regime_id == REGIME_SP_PFSP

    # Run real CPU-worker collect with normalize_adv_by_regime=True and spy on forward_oracle_critic
    seen_opp_tensors: list[torch.Tensor | None] = []
    orig_fwd_oracle = DanKSv4Net.forward_oracle_critic

    def _spy_oracle(self, fs, hist, pm, opponent_bucket=None):
        seen_opp_tensors.append(opponent_bucket)
        return orig_fwd_oracle(self, fs, hist, pm, opponent_bucket)

    monkeypatch.setattr(DanKSv4Net, "forward_oracle_critic", _spy_oracle)
    with RolloutCollector(
        current_model=tiny_net,
        model_config=tiny_cfg,
        config=RolloutConfig(
            backend="cpu_workers",
            num_workers=1,
            target_wild_grad_ratio=0.45,
            fabledan_vaccine_prob=0.0,
            enable_fabledan_vaccine=False,
            normalize_adv_by_regime=True,
            seed=20261207,
        ),
    ) as live_col:
        buf, stats = live_col.collect(
            6,
            oracle_model=tiny_net,
            oracle_device="cpu",
            pfsp_pool=pfsp,
            episode_id_start=0,
        )
    assert len(buf) > 0
    assert buf.opponent_bucket is not None
    assert set(int(x) for x in buf.opponent_bucket.tolist()).issubset(
        {OPP_BUCKET_HCO_WINNER, OPP_BUCKET_PFSP_ANCHOR, OPP_BUCKET_PFSP_HIST}
    )
    assert len(seen_opp_tensors) >= 1
    assert all(t is not None and t.dtype == torch.int64 for t in seen_opp_tensors)
    assert buf.advantages is not None and bool(np.isfinite(buf.advantages).all())
    assert stats["shm_overflow_requests"] == 0


def test_wave5_pfsp_pinned_anchors_recency_boost_and_prune_after_step(tmp_path: Path) -> None:
    """Wave 5 PFSP hardening: ema_alpha=0.03, pinned protection, recency boost, prune_after_step."""
    _assert_no_v3_or_newret_loaded()

    tiny_cfg = _tiny_model_config()
    tiny_net = DanKSv4Net(tiny_cfg, deploy_only=True)
    pool_dir = tmp_path / "pfsp_hard"
    pool = PFSPPool(max_pool_size=3, pool_dir=pool_dir, model_config=tiny_cfg)
    assert pool.ema_alpha == pytest.approx(0.03)

    # Pin 2 anchors and make their ema_wr=0.99 (easiest!) so unpinned eviction would target them if unprotected
    a1 = pool.add_snapshot(tiny_net, step=0, entry_id="anchor_bc", pinned=True)
    a2 = pool.add_snapshot(tiny_net, step=0, entry_id="anchor_hco", pinned=True)
    for _ in range(20):
        pool.update_win_rate(a1.entry_id, 1.0)
        pool.update_win_rate(a2.entry_id, 1.0)

    # Add unpinned snapshots past max_pool_size=3 -> pinned anchors MUST NEVER be evicted!
    u1 = pool.add_snapshot(tiny_net, step=10, entry_id="u10", pinned=False)
    pool.update_win_rate(u1.entry_id, 0.95)
    u2 = pool.add_snapshot(tiny_net, step=20, entry_id="u20", pinned=False)
    u3 = pool.add_snapshot(tiny_net, step=30, entry_id="u30", pinned=False)
    ids = [e.entry_id for e in pool.entries]
    assert "anchor_bc" in ids and "anchor_hco" in ids
    assert len(pool) == 3

    # If ALL existing entries are pinned, pool retains them instead of evicting any pinned anchor
    pin_only = PFSPPool(max_pool_size=2, pool_dir=None, model_config=tiny_cfg)
    pin_only.add_snapshot(tiny_net, step=0, entry_id="p1", pinned=True)
    pin_only.add_snapshot(tiny_net, step=0, entry_id="p2", pinned=True)
    pin_only.add_snapshot(tiny_net, step=5, entry_id="p3", pinned=True)
    assert [e.entry_id for e in pin_only.entries] == ["p1", "p2", "p3"]

    # Cold-slot recency boost: entry unsampled for >= 8 rounds gets weight floor 0.5 * mean_w
    boost_pool = PFSPPool(max_pool_size=8, pool_dir=None, model_config=tiny_cfg)
    cold = boost_pool.add_snapshot(tiny_net, step=0, entry_id="cold_entry")
    for i in range(4):
        e_i = boost_pool.add_snapshot(tiny_net, step=i + 1, entry_id=f"hard_{i}")
        e_i.ema_wr = 0.05
    cold.ema_wr = 0.99
    cold.last_sampled_update = 0
    boost_pool._sample_round = 10
    p_no_boost = boost_pool.sampling_probabilities(apply_recency_boost=False)
    p_boosted = boost_pool.sampling_probabilities(apply_recency_boost=True)
    assert p_boosted[0] > p_no_boost[0] * 3.0

    # Post-rollback prune_after_step removes unpinned entries > max_step & unlinks .pt files, keeping pinned
    pr_pool = PFSPPool(max_pool_size=6, pool_dir=tmp_path / "pfsp_prune", model_config=tiny_cfg)
    pr_pool.add_snapshot(tiny_net, step=0, entry_id="pin0", pinned=True)
    pr_pool.add_snapshot(tiny_net, step=5, entry_id="u5", pinned=False)
    e12 = pr_pool.add_snapshot(tiny_net, step=12, entry_id="u12", pinned=False)
    e15 = pr_pool.add_snapshot(tiny_net, step=15, entry_id="u15", pinned=False)
    e20_pin = pr_pool.add_snapshot(tiny_net, step=20, entry_id="pin20", pinned=True)
    assert e12.checkpoint_path is not None and Path(e12.checkpoint_path).is_file()
    assert e15.checkpoint_path is not None and Path(e15.checkpoint_path).is_file()

    pruned = pr_pool.prune_after_step(10)
    assert pruned == 2
    assert [e.entry_id for e in pr_pool.entries] == ["pin0", "u5", "pin20"]
    assert not Path(e12.checkpoint_path).is_file()
    assert not Path(e15.checkpoint_path).is_file()
    assert e20_pin.checkpoint_path is not None and Path(e20_pin.checkpoint_path).is_file()

    # state_dict / load_state_dict preserves pinned & last_sampled_update
    sd = pr_pool.state_dict()
    restored = PFSPPool(max_pool_size=6, pool_dir=tmp_path / "pfsp_prune", model_config=tiny_cfg)
    restored.load_state_dict(sd)
    assert [(e.entry_id, e.pinned) for e in restored.entries] == [
        ("pin0", True),
        ("u5", False),
        ("pin20", True),
    ]


def test_wave5_wild_vs_fabledan_arena_and_composite_score() -> None:
    """Wave 5 Rev 2 #2: single-queue-dominant composite_score (0.35/0.25/0.20/0.20) & wild_vs_fabledan."""
    _assert_no_v3_or_newret_loaded()

    # Exact composite weighting & renormalization over non-None arenas
    assert compute_composite_eval_score(0.60, 0.40, 0.50, 0.70) == pytest.approx(
        0.35 * 0.60 + 0.25 * 0.40 + 0.20 * 0.50 + 0.20 * 0.70
    )
    assert compute_composite_eval_score(0.60, None, None, 0.40) == pytest.approx(
        (0.35 * 0.60 + 0.20 * 0.40) / 0.55
    )
    assert compute_composite_eval_score(0.75, None, None, None) == pytest.approx(0.75)

    tiny_cfg = _tiny_model_config()
    cur_net = DanKSv4Net(tiny_cfg, deploy_only=True)
    avg_net = DanKSv4Net(tiny_cfg, deploy_only=True)
    win_net = DanKSv4Net(tiny_cfg, deploy_only=True)
    base_net = DanKSv4Net(tiny_cfg, deploy_only=True)

    has_fable = fabledan_assets_available()
    res = run_tier1_online_eval(
        current_model=cur_net,
        hco_avg_model=avg_net,
        hco_winner_model=win_net,
        baseline_model=base_net,
        model_config=tiny_cfg,
        n_pairs=1,
        num_workers=1,
        hco_avg_temperature=0.7,
        run_fabledan=has_fable,
        run_canary_9=False,
        run_blind=False,
        bootstrap_B=200,
    )
    assert res["hco_avg_temperature"] == pytest.approx(0.7)
    assert res["wild_vs_hco"] is not None and res["wild_vs_hco"]["n_pairs"] == 1
    assert res["team_vs_baseline"] is not None and res["team_vs_baseline"]["n_pairs"] == 1
    if has_fable:
        assert res["wild_vs_fabledan"] is not None
        assert res["wild_vs_fabledan"]["n_pairs"] == 1
        assert res["wild_vs_fabledan"]["n_games"] == 2
        assert 0.0 <= res["wild_vs_fabledan"]["win_rate"] <= 1.0
        assert res["team_vs_fabledan"] is not None and res["team_vs_fabledan"]["n_pairs"] == 1
    _assert_no_v3_or_newret_loaded()


def test_wave5_dual_anchors_admission_gate_acr_ref_anchor_and_real_bc_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 5 Rev 2 end-to-end:
    - Real-BC probe batch differs from random rollout probe & stays deterministic;
    - Dual pinned PFSP anchors (bc_init_anchor + hco_winner_anchor) seeded at u=0;
    - Separate --ref-anchor wired & recovered on --resume;
    - acr_delta, acr_vs_bc, ref_kl_rev, ref_kl_fwd, composite_score logged in rl_metrics.jsonl & best_meta.json;
    - PFSP admission gate rejects collapsed snapshots dropping > pfsp_admit_max_drop below best composite.
    """
    _assert_no_v3_or_newret_loaded()

    cfg_m = _tiny_model_config()
    torch.manual_seed(11)
    bc_net = DanKSv4Net(cfg_m, deploy_only=True)
    torch.manual_seed(22)
    hco_win_net = DanKSv4Net(cfg_m, deploy_only=True)
    # Build ref_anchor close to bc_init (tiny 1e-3 perturbation, realistic for rebased anchor)
    ref_anc_net = DanKSv4Net(cfg_m, deploy_only=True)
    ref_sd = {k: v.detach().clone() for k, v in bc_net.deploy_state_dict().items()}
    with torch.no_grad():
        for k, v in ref_sd.items():
            if v.is_floating_point():
                v.add_(1e-3)
    ref_anc_net.load_state_dict(ref_sd, strict=True)

    bc_path = tmp_path / "w5_bc.pt"
    hco_win_path = tmp_path / "w5_hco_winner.pt"
    ref_anc_path = tmp_path / "w5_ref_anchor.pt"
    bc_net.export_deploy_checkpoint(bc_path)
    hco_win_net.export_deploy_checkpoint(hco_win_path)
    ref_anc_net.export_deploy_checkpoint(ref_anc_path)

    # 1. Real-BC probe batch determinism
    pb_bc_1 = build_fixed_probe_batch(num_states=8, seed=12345, policy_model=bc_net)
    pb_bc_2 = build_fixed_probe_batch(num_states=8, seed=12345, policy_model=bc_net)
    assert torch.equal(pb_bc_1["state_feats"], pb_bc_2["state_feats"])
    assert torch.equal(pb_bc_1["offsets"], pb_bc_2["offsets"])

    # 2. Stub run_tier1_online_eval across:
    #    - u=0 (baseline eval): 0.60 -> saved_best=True (best=0.60), dual pinned anchors (pfsp=2)
    #    - u=2 (post-warmup eval #1): 0.65 -> saved_best=True (best=0.65), admitted (pfsp=3)
    #    - u=4 (post-warmup eval #2): 0.61 -> drop 0.04 (< 0.06 drawdown -> wd="continue",
    #      but > pfsp_admit_max_drop=0.03 -> REJECTED specifically by PFSP admission gate -> pfsp stays 3!)
    eval_calls = [0]
    scripted_scores = [0.60, 0.65, 0.61]

    def _stub_tier1(**kwargs):
        idx = min(eval_calls[0], len(scripted_scores) - 1)
        eval_calls[0] += 1
        wr = scripted_scores[idx]
        # Verify hco_avg_temperature is forwarded from RLTrainConfig
        assert kwargs.get("hco_avg_temperature") == pytest.approx(0.70)
        return {
            "tier": 1,
            "uses_newret": False,
            "base_seed": 900_000_000,
            "hco_avg_temperature": float(kwargs.get("hco_avg_temperature", 1.0)),
            "arena_wall_s": 0.01,
            "shm_overflow_requests": 0,
            "shm_peak_overflow_n": 0,
            "wild_vs_hco": {
                "win_rate": wr,
                "win_rate_ci95": [max(0.0, wr - 0.05), min(1.0, wr + 0.05)],
                "bean_ev": (wr - 0.5) * 4.0,
                "bean_ev_ci95": [-0.5, 0.5],
            },
            "wild_vs_fabledan": {"win_rate": wr},
            "team_vs_fabledan": {"win_rate": wr},
            "team_vs_baseline": {"win_rate": wr},
            "canary_9": {"pass_rate": 1.0},
            "blind_eval": None,
        }

    import DanKS_v4.rl.train_rl_v4 as tr_mod

    monkeypatch.setattr(tr_mod, "run_tier1_online_eval", _stub_tier1)

    work_dir = tmp_path / "w5_work"
    drive_dir = tmp_path / "w5_drive"
    cfg1 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(bc_path),
            "--ref-anchor",
            str(ref_anc_path),
            "--hco-winner",
            str(hco_win_path),
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "16",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "8",
            "--eval-pairs",
            "1",
            "--num-workers",
            "1",
            "--critic-warmup-updates",
            "1",
            "--actor-lr",
            "3e-5",
            "--v4-current-temp",
            "0.80",
            "--hco-avg-temp",
            "0.70",
            "--ref-kl-coef",
            "0.025",
            "--ref-kl-coef-end",
            "0.015",
            "--ref-kl-fwd-weight",
            "0.20",
            "--ref-kl-decay-updates",
            "10",
            "--pfsp-admit-max-drop",
            "0.03",
            "--eval-at-step-zero",
            "--seed-pfsp-with-bc",
            "--seed-pfsp-with-hco-winner",
        ]
    )
    sum1 = run_rl_training(cfg1)
    assert sum1["update_step"] == 4
    assert sum1["best_score"] == pytest.approx(0.65, abs=1e-5)

    rows = [
        json.loads(line)
        for line in (work_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["update_step"] for r in rows] == [0, 1, 2, 3, 4]

    # u=0: dual pinned anchors -> pfsp_pool_size == 2; composite_score == 0.60; acr_vs_bc present
    assert rows[0]["pfsp_pool_size"] == 2
    assert rows[0]["composite_score"] == pytest.approx(0.60, abs=1e-5)
    assert rows[0]["wild_fabledan_wr"] == pytest.approx(0.60, abs=1e-5)
    assert rows[0]["acr_vs_bc"] is not None

    # u=2: post-warmup eval #1, composite_score == 0.65 (new best!) -> admitted -> pfsp_pool_size == 3
    assert rows[2]["watchdog_action"] == "continue"
    assert rows[2]["saved_best"] is True
    assert rows[2]["pfsp_pool_size"] == 3
    assert rows[2]["ref_kl_coef"] == pytest.approx(0.025, abs=1e-6)
    assert rows[2]["ref_kl_rev"] is not None and math.isfinite(float(rows[2]["ref_kl_rev"]))
    assert rows[2]["ref_kl_fwd"] is not None and math.isfinite(float(rows[2]["ref_kl_fwd"]))
    assert rows[2]["acr_delta"] is not None and 0.0 <= float(rows[2]["acr_delta"]) <= 1.0
    assert rows[2]["acr_vs_bc"] is not None and 0.0 <= float(rows[2]["acr_vs_bc"]) <= 1.0

    # u=4: post-warmup eval #2, composite_score == 0.61 (drop 0.04 > 0.03, wd == "continue")
    #      -> REJECTED specifically by PFSP admission gate -> pfsp_pool_size remains 3!
    assert rows[4]["watchdog_action"] == "continue"
    assert rows[4]["saved_best"] is False
    assert rows[4]["pfsp_pool_size"] == 3

    # Verify best_meta.json, best_model.pt, and best_deploy.pt record composite_score, wild_fabledan_wr, acr_vs_bc
    best_meta = json.loads((work_dir / "best_meta.json").read_text(encoding="utf-8"))
    assert best_meta["best_score"] == pytest.approx(0.65, abs=1e-5)
    assert best_meta["best_step"] == 2
    _, best_deploy_meta = load_deploy_checkpoint(work_dir / "best_deploy.pt", map_location="cpu")
    assert best_deploy_meta["composite_score"] == pytest.approx(0.65, abs=1e-5)
    assert best_deploy_meta["wild_fabledan_wr"] == pytest.approx(0.65, abs=1e-5)
    assert "acr_delta" in best_deploy_meta
    assert "acr_vs_bc" in best_deploy_meta

    # Verify both initial anchors in persisted PFSP pool are pinned=True
    ckpt = torch.load(work_dir / "latest_trainer_state.pt", map_location="cpu", weights_only=False)
    pfsp_entries = ckpt["extra_state"]["user_extra_state"]["pfsp_pool"]["entries"]
    pinned_ids = {e["entry_id"] for e in pfsp_entries if e["pinned"]}
    assert pinned_ids == {"pfsp_anchor_bc_init", "pfsp_anchor_hco_winner"}
    _assert_no_v3_or_newret_loaded()


def test_wave5_audit_r1_bc_probe_seed_nonblocking_drift_pfsp_and_resume_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Wave 5 Rev 2 Red-Line Audit Round 1 regressions:
    1. [HIGH] With --bc-init, ref_kl_coef=0.0, and eval_at_step_zero=False,
       trainer.initial_probe_argmax is seeded from BC before any update so post-training
       acr_vs_bc is > 0.0 (NOT silently overwritten to 0.0).
    2. [BLOCKER] Pure cumulative_drift_vs_bc_warn does NOT block PFSP admission, whereas
       action_change_rate_spike_warn DOES block PFSP admission.
    3. [BLOCKER + MEDIUM] --max-cumulative-change-rate CLI + resume re-apply, and
       pfsp_pool.max_pool_size + ema_alpha re-applied cleanly on --resume.
    """
    _assert_no_v3_or_newret_loaded()

    from DanKS_v4.rl.ppo_trainer import CSRVariableLengthPPOTrainer
    from DanKS_v4.rl.watchdog import WatchdogDecision, is_blocking_eval_decision

    # Direct unit assertions on is_blocking_eval_decision contract
    assert is_blocking_eval_decision(WatchdogDecision(action="continue", triggers=[])) is False
    assert (
        is_blocking_eval_decision(
            WatchdogDecision(action="warn", triggers=["cumulative_drift_vs_bc_warn"])
        )
        is False
    )
    assert (
        is_blocking_eval_decision(
            WatchdogDecision(action="warn", triggers=["action_change_rate_spike_warn"])
        )
        is True
    )
    assert (
        is_blocking_eval_decision(
            WatchdogDecision(
                action="warn",
                triggers=["cumulative_drift_vs_bc_warn", "action_change_rate_spike_warn"],
            )
        )
        is True
    )

    cfg_m = _tiny_model_config()
    torch.manual_seed(77)
    bc_net = DanKSv4Net(cfg_m, deploy_only=True)
    bc_path = tmp_path / "r1_bc.pt"
    bc_net.export_deploy_checkpoint(bc_path)

    def _stub_tier1(**kwargs):
        return {
            "tier": 1,
            "uses_newret": False,
            "base_seed": 900_000_000,
            "hco_avg_temperature": float(kwargs.get("hco_avg_temperature", 1.0)),
            "arena_wall_s": 0.01,
            "shm_overflow_requests": 0,
            "shm_peak_overflow_n": 0,
            "wild_vs_hco": {
                "win_rate": 0.62,
                "win_rate_ci95": [0.55, 0.69],
                "bean_ev": 0.5,
                "bean_ev_ci95": [-0.2, 1.2],
            },
            "wild_vs_fabledan": {"win_rate": 0.62},
            "team_vs_fabledan": {"win_rate": 0.62},
            "team_vs_baseline": {"win_rate": 0.62},
            "canary_9": {"pass_rate": 1.0},
            "blind_eval": None,
        }

    import DanKS_v4.rl.train_rl_v4 as tr_mod

    monkeypatch.setattr(tr_mod, "run_tier1_online_eval", _stub_tier1)

    work_dir = tmp_path / "r1_work"
    drive_dir = tmp_path / "r1_drive"

    # Run 1: --bc-init WITH ref_kl_coef=0.0 AND --no-eval-at-step-zero AND tiny
    # --max-cumulative-change-rate 0.0001 (with large actor_lr=0.05 so u=2 drifts > 0.0001).
    # u=2 fires pure cumulative_drift_vs_bc_warn -> MUST still admit into PFSP (pool 1 -> 2)!
    cfg1 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(bc_path),
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "8",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "8",
            "--eval-pairs",
            "1",
            "--num-workers",
            "1",
            "--critic-warmup-updates",
            "1",
            "--actor-lr",
            "0.05",
            "--ref-kl-coef",
            "0.0",
            "--no-eval-at-step-zero",
            "--seed-pfsp-with-bc",
            "--max-cumulative-change-rate",
            "0.0001",
            "--pfsp-ema-alpha",
            "0.03",
        ]
    )
    assert cfg1.max_cumulative_change_rate == pytest.approx(0.0001)
    assert cfg1.eval_at_step_zero is False
    assert cfg1.ref_kl_coef == pytest.approx(0.0)

    sum1 = run_rl_training(cfg1)
    assert sum1["update_step"] == 2
    rows1 = [
        json.loads(line)
        for line in (work_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["update_step"] for r in rows1] == [1, 2]
    r2 = rows1[1]
    # [HIGH] initial_probe_argmax was seeded from BC BEFORE u=1/u=2, so acr_vs_bc > 0.0!
    assert r2["acr_vs_bc"] is not None and float(r2["acr_vs_bc"]) > 0.0
    # [BLOCKER] pure cumulative_drift_vs_bc_warn did NOT block saved_best or PFSP admission!
    assert r2["watchdog_action"] == "warn"
    assert r2["watchdog_triggers"] == ["cumulative_drift_vs_bc_warn"]
    assert r2["saved_best"] is True
    assert r2["pfsp_pool_size"] == 2  # 1 pinned bc_init_anchor + 1 newly admitted snapshot!

    # Run 2 (--resume): verify (a) action_change_rate_spike_warn DOES block PFSP admission,
    # and (b) --max-cumulative-change-rate & pfsp_max_pool_size & pfsp_ema_alpha re-apply on resume!
    orig_on_eval = CSRVariableLengthPPOTrainer.on_eval

    def _spike_on_eval(self, eval_wr, eval_metrics=None, *, probe_batch=None, sync_remote=True):
        dec = orig_on_eval(
            self, eval_wr, eval_metrics, probe_batch=probe_batch, sync_remote=sync_remote
        )
        return WatchdogDecision(
            action="warn",
            triggers=["action_change_rate_spike_warn"],
            metrics={**dec.metrics, "saved_best": False},
        )

    monkeypatch.setattr(CSRVariableLengthPPOTrainer, "on_eval", _spike_on_eval)

    cfg2 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "12",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "4",
            "--eval-pairs",
            "1",
            "--num-workers",
            "1",
            "--ref-kl-coef",
            "0.0",
            "--max-cumulative-change-rate",
            "0.65",
            "--pfsp-ema-alpha",
            "0.07",
            "--resume",
        ]
    )
    cfg2.pfsp_max_pool_size = 9

    sum2 = run_rl_training(cfg2)
    assert sum2["resumed_from"] is not None
    assert sum2["update_step"] == 3
    rows2 = [
        json.loads(line)
        for line in (work_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [r["update_step"] for r in rows2] == [1, 2, 3]
    r3 = rows2[2]
    # [BLOCKER] action_change_rate_spike_warn MUST block PFSP admission (pool stays 2!)
    assert r3["watchdog_action"] == "warn"
    assert r3["watchdog_triggers"] == ["action_change_rate_spike_warn"]
    assert r3["pfsp_pool_size"] == 2

    # [MEDIUM + BLOCKER] Verify resumed checkpoint persisted overridden max_cumulative_change_rate,
    # pfsp_pool.max_pool_size, and pfsp_pool.ema_alpha!
    ckpt2 = torch.load(work_dir / "latest_trainer_state.pt", map_location="cpu", weights_only=False)
    wd_cfg2 = ckpt2["extra_state"]["trainer_state_dict"]["watchdog"]["config"]
    assert wd_cfg2["max_cumulative_change_rate"] == pytest.approx(0.65)
    pfsp_sd2 = ckpt2["extra_state"]["user_extra_state"]["pfsp_pool"]
    assert pfsp_sd2["max_pool_size"] == 9
    assert pfsp_sd2["ema_alpha"] == pytest.approx(0.07)

    # Pre-package manifest priority: default resolution picks room_blind_test_47.jsonl + data_manifest.json,
    # and prefers data_manifest.json over split_manifest.json when both exist in a directory.
    cfg_l4_blind = make_preset_config("phase25_l4_50k")
    def_bp, def_mp = _resolve_blind_paths(cfg_l4_blind, "", "")
    if (_V4_ROOT / "data_clean" / "room_blind_test_47.jsonl").is_file():
        assert def_bp is not None and def_bp.name == "room_blind_test_47.jsonl"
        assert def_mp is not None and def_mp.name == "data_manifest.json"
    m_dir = tmp_path / "manifest_prio"
    m_dir.mkdir(parents=True, exist_ok=True)
    fake_blind = m_dir / "room_blind_test_47.jsonl"
    fake_blind.write_text("", encoding="utf-8")
    (m_dir / "split_manifest.json").write_text("{}", encoding="utf-8")
    bp_fb, mp_fb = _resolve_blind_paths(cfg_l4_blind, str(fake_blind), "")
    assert bp_fb == fake_blind and mp_fb == (m_dir / "split_manifest.json")
    (m_dir / "data_manifest.json").write_text("{}", encoding="utf-8")
    bp_dm, mp_dm = _resolve_blind_paths(cfg_l4_blind, str(fake_blind), "")
    assert bp_dm == fake_blind and mp_dm == (m_dir / "data_manifest.json")
    _assert_no_v3_or_newret_loaded()


def test_phase3_l4_v2_500k_preset_cli_and_resume_guard() -> None:
    """Verify exact phase3_l4_v2_500k preset fields, CLI parsing, and resume preset guard."""
    _assert_no_v3_or_newret_loaded()

    c_v2 = make_preset_config("phase3_l4_v2_500k")
    c_cli = config_from_cli_args(["--preset", "phase3_l4_v2_500k"])
    assert c_cli == c_v2

    # Explicit phase3_l4_v2_500k overrides
    assert c_v2.preset == "phase3_l4_v2_500k"
    assert c_v2.target_games == 500_000
    assert c_v2.games_per_update == 512
    assert c_v2.eval_every_games == 20_000
    assert c_v2.eval_pairs == 250
    assert c_v2.milestone_every_games == 50_000
    assert c_v2.max_steps_per_minibatch == 2048
    assert c_v2.max_action_tokens == 65536
    assert c_v2.ppo_epochs == 2
    assert c_v2.actor_lr == pytest.approx(2.0e-5)
    assert c_v2.actor_lr_min == pytest.approx(5.0e-6)
    assert c_v2.actor_lr_decay_updates == 977
    assert c_v2.actor_lr_warmup_updates == 4
    assert c_v2.critic_warmup_updates == 6
    assert c_v2.critic_warmup_min_updates == 3
    assert c_v2.ref_kl_coef == pytest.approx(0.05)
    assert c_v2.ref_kl_coef_end == pytest.approx(0.025)
    assert c_v2.ref_kl_fwd_weight == pytest.approx(0.30)
    assert c_v2.ref_kl_decay_updates == 500
    assert c_v2.target_wild_grad_ratio == pytest.approx(0.25)
    assert c_v2.hco_avg_temperature == pytest.approx(0.70)
    assert c_v2.hco_winner_temperature == pytest.approx(0.0)
    assert c_v2.fabledan_vaccine_prob == pytest.approx(0.40)
    assert c_v2.fabledan_temperature == pytest.approx(0.0)
    assert c_v2.v4_current_temperature == pytest.approx(0.65)
    assert c_v2.ent_coef == pytest.approx(0.0005)

    # Preserved phase3_l4_500k invariants
    assert c_v2.critic_lr == pytest.approx(2.0e-4)
    assert c_v2.v_pub_lr == pytest.approx(2.0e-4)
    assert c_v2.target_kl == pytest.approx(0.015)
    assert c_v2.amp_dtype == "auto"
    assert c_v2.cpp_rollout_amp_dtype == "fp32"
    assert c_v2.eval_amp_dtype == "fp32"
    assert c_v2.backend == "cpp_envpool"
    assert c_v2.eval_blind is True
    assert c_v2.eval_canary is True
    assert c_v2.eval_fabledan is True
    assert c_v2.eval_at_step_zero is True
    assert c_v2.probe_size == 256

    # Resume guard: allow self-resume & L4->L4 continuation, block smoke_local <-> phase3_l4_v2_500k
    _validate_resume_preset("phase3_l4_v2_500k", "phase3_l4_v2_500k")
    _validate_resume_preset("phase3_l4_500k", "phase3_l4_v2_500k")
    _validate_resume_preset("phase3_l4_v2_500k", "phase3_l4_1m")
    with pytest.raises(ValueError, match="incompatible preset"):
        _validate_resume_preset("smoke_local", "phase3_l4_v2_500k")
    with pytest.raises(ValueError, match="incompatible preset"):
        _validate_resume_preset("phase3_l4_v2_500k", "smoke_local")

    _assert_no_v3_or_newret_loaded()


def test_phase3_l4_gen2_500k_preset_cli_and_best_model_warmstart(tmp_path: Path) -> None:
    """Verify exact phase3_l4_gen2_500k preset fields, CLI parsing, resume guard, and
    warm-starting a training model from a Gen 1 ``danks_v4_best_model_v1`` ``best_model.pt``
    alongside ``--ref-anchor best_deploy.pt`` and ``--baseline best_deploy.pt``."""
    _assert_no_v3_or_newret_loaded()

    c_gen2 = make_preset_config("phase3_l4_gen2_500k")
    c_cli = config_from_cli_args(["--preset", "phase3_l4_gen2_500k"])
    assert c_cli == c_gen2

    # Explicit phase3_l4_gen2_500k overrides
    assert c_gen2.preset == "phase3_l4_gen2_500k"
    assert c_gen2.target_games == 500_000
    assert c_gen2.games_per_update == 512
    assert c_gen2.eval_every_games == 20_000
    assert c_gen2.eval_pairs == 250
    assert c_gen2.milestone_every_games == 50_000
    assert c_gen2.max_steps_per_minibatch == 2048
    assert c_gen2.max_action_tokens == 65536
    assert c_gen2.ppo_epochs == 2
    assert c_gen2.actor_lr == pytest.approx(1.2e-5)
    assert c_gen2.actor_lr_min == pytest.approx(3.0e-6)
    assert c_gen2.actor_lr_decay_updates == 977
    assert c_gen2.actor_lr_warmup_updates == 3
    assert c_gen2.critic_warmup_updates == 2
    assert c_gen2.critic_warmup_min_updates == 2
    assert c_gen2.ref_kl_coef == pytest.approx(0.05)
    assert c_gen2.ref_kl_coef_end == pytest.approx(0.03)
    assert c_gen2.ref_kl_fwd_weight == pytest.approx(0.30)
    assert c_gen2.ref_kl_decay_updates == 500
    assert c_gen2.target_wild_grad_ratio == pytest.approx(0.15)
    assert c_gen2.fabledan_vaccine_prob == pytest.approx(0.20)
    assert c_gen2.seed_pfsp_with_bc is True
    assert c_gen2.seed_pfsp_with_hco_winner is False
    assert c_gen2.hco_avg_temperature == pytest.approx(0.70)
    assert c_gen2.hco_winner_temperature == pytest.approx(0.0)
    assert c_gen2.fabledan_temperature == pytest.approx(0.0)
    assert c_gen2.v4_current_temperature == pytest.approx(0.70)
    assert c_gen2.ent_coef == pytest.approx(0.0008)

    # Preserved phase3_l4_v2_500k / phase3_l4_500k invariants
    assert c_gen2.critic_lr == pytest.approx(2.0e-4)
    assert c_gen2.v_pub_lr == pytest.approx(2.0e-4)
    assert c_gen2.target_kl == pytest.approx(0.015)
    assert c_gen2.amp_dtype == "auto"
    assert c_gen2.cpp_rollout_amp_dtype == "fp32"
    assert c_gen2.eval_amp_dtype == "fp32"
    assert c_gen2.backend == "cpp_envpool"
    assert c_gen2.eval_blind is True
    assert c_gen2.eval_canary is True
    assert c_gen2.eval_fabledan is True
    assert c_gen2.eval_at_step_zero is True
    assert c_gen2.probe_size == 256

    # Resume guard: allow self-resume & L4->L4 continuation, block smoke_local <-> phase3_l4_gen2_500k
    _validate_resume_preset("phase3_l4_gen2_500k", "phase3_l4_gen2_500k")
    _validate_resume_preset("phase3_l4_v2_500k", "phase3_l4_gen2_500k")
    _validate_resume_preset("phase3_l4_gen2_500k", "phase3_l4_1m")
    with pytest.raises(ValueError, match="incompatible preset"):
        _validate_resume_preset("smoke_local", "phase3_l4_gen2_500k")
    with pytest.raises(ValueError, match="incompatible preset"):
        _validate_resume_preset("phase3_l4_gen2_500k", "smoke_local")

    # Warm-start verification from a real danks_v4_best_model_v1 best_model.pt + best_deploy.pt
    cfg_m = _tiny_model_config()
    torch.manual_seed(20261208)
    gen1_model = DanKSv4Net(cfg_m, deploy_only=False)
    gen1_sd = {k: v.detach().cpu().clone() for k, v in gen1_model.state_dict().items()}

    gen1_dir = tmp_path / "gen1_ckpt"
    mgr = AtomicCheckpointManager(local_dir=gen1_dir)
    saved = mgr.maybe_save_best(
        step=500,
        eval_score=0.612,
        model=gen1_model,
        metrics={"composite_score": 0.612, "eval_wr": 0.65},
    )
    assert saved is True
    best_model_path = mgr.best_path
    assert best_model_path.is_file()
    raw_best = torch.load(best_model_path, map_location="cpu", weights_only=True)
    assert raw_best["schema"] == "danks_v4_best_model_v1"

    best_deploy_path = gen1_dir / "best_deploy.pt"
    gen1_model.export_deploy_checkpoint(best_deploy_path, metadata={"eval_wr": 0.65})
    hco_win_path = gen1_dir / "hco_winner.pt"
    torch.manual_seed(7777)
    DanKSv4Net(cfg_m, deploy_only=True).export_deploy_checkpoint(hco_win_path)

    # 1. Direct _load_any_v4_state_dict + load_warmstart_into_training_model on best_model.pt
    loaded_sd, _ = _load_any_v4_state_dict(best_model_path)
    assert any(k.startswith("oracle_critic.") for k in loaded_sd)
    assert any(k.startswith("belief_head.") for k in loaded_sd)

    torch.manual_seed(99999)
    fresh_net = DanKSv4Net(cfg_m, deploy_only=False)
    ws_info = load_warmstart_into_training_model(fresh_net, best_model_path)
    assert ws_info["missing_training_only_tensors"] == 0
    assert ws_info["skipped_training_shape_tensors"] == 0
    assert ws_info["loaded_tensors"] == len(gen1_sd)
    for k, expected_t in gen1_sd.items():
        assert torch.equal(fresh_net.state_dict()[k], expected_t), (
            f"best_model.pt warm-start mismatch on tensor {k!r}"
        )

    # 2. Full run_rl_training warm-start: --bc-init best_model.pt + --ref-anchor/--baseline best_deploy.pt
    gen2_work = tmp_path / "gen2_work"
    run_cfg = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(best_model_path),
            "--ref-anchor",
            str(best_deploy_path),
            "--baseline",
            str(best_deploy_path),
            "--hco-winner",
            str(hco_win_path),
            "--work-dir",
            str(gen2_work),
            "--target-games",
            "4",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "999",
            "--eval-pairs",
            "1",
            "--critic-warmup-updates",
            "1",
            "--ref-kl-coef",
            "0.05",
            "--ref-kl-fwd-weight",
            "0.30",
            "--seed-pfsp-with-bc",
            "--no-seed-pfsp-with-hco-winner",
            "--num-workers",
            "1",
            "--seed",
            "2026",
        ]
    )
    summary = run_rl_training(run_cfg)
    assert summary["halted"] is False
    assert summary["update_step"] == 1
    assert summary["pfsp_pool_size"] >= 1

    latest = torch.load(
        gen2_work / "latest_trainer_state.pt", map_location="cpu", weights_only=False
    )
    # Actor was frozen during 1-step critic warmup -> deploy actor weights MUST match Gen 1 best_model.pt!
    for k in gen1_model.deploy_state_dict():
        if not k.startswith("v_pub_head."):
            assert torch.equal(latest["model_state_dict"][k], gen1_sd[k]), (
                f"Gen 2 warm-start actor weight mismatch on {k!r}"
            )
    pfsp_entries = latest["extra_state"]["user_extra_state"]["pfsp_pool"]["entries"]
    pinned_entries = [e for e in pfsp_entries if e["pinned"]]
    assert [e["entry_id"] for e in pinned_entries] == ["pfsp_anchor_bc_init"]
    assert all(e["entry_id"] != "pfsp_anchor_hco_winner" for e in pfsp_entries)

    _assert_no_v3_or_newret_loaded()


def test_phase3_l4_gen2b_500k_preset_cli_and_resume_guard() -> None:
    """Verify exact phase3_l4_gen2b_500k preset fields, CLI parsing, and resume preset guard."""
    _assert_no_v3_or_newret_loaded()

    c_gen2b = make_preset_config("phase3_l4_gen2b_500k")
    c_cli = config_from_cli_args(["--preset", "phase3_l4_gen2b_500k"])
    assert c_cli == c_gen2b

    # Explicit phase3_l4_gen2b_500k overrides
    assert c_gen2b.preset == "phase3_l4_gen2b_500k"
    assert c_gen2b.actor_lr == pytest.approx(2.0e-5)
    assert c_gen2b.actor_lr_min == pytest.approx(5.0e-6)
    assert c_gen2b.ref_kl_coef == pytest.approx(0.018)
    assert c_gen2b.ref_kl_coef_end == pytest.approx(0.008)
    assert c_gen2b.v4_current_temperature == pytest.approx(0.95)
    assert c_gen2b.ent_coef == pytest.approx(0.0012)

    # Inherited phase3_l4_gen2_500k invariants
    assert c_gen2b.target_games == 500_000
    assert c_gen2b.games_per_update == 512
    assert c_gen2b.eval_every_games == 20_000
    assert c_gen2b.eval_pairs == 250
    assert c_gen2b.milestone_every_games == 50_000
    assert c_gen2b.max_steps_per_minibatch == 2048
    assert c_gen2b.max_action_tokens == 65536
    assert c_gen2b.ppo_epochs == 2
    assert c_gen2b.actor_lr_decay_updates == 977
    assert c_gen2b.actor_lr_warmup_updates == 3
    assert c_gen2b.critic_warmup_updates == 2
    assert c_gen2b.critic_warmup_min_updates == 2
    assert c_gen2b.ref_kl_fwd_weight == pytest.approx(0.30)
    assert c_gen2b.ref_kl_decay_updates == 500
    assert c_gen2b.target_wild_grad_ratio == pytest.approx(0.15)
    assert c_gen2b.fabledan_vaccine_prob == pytest.approx(0.20)
    assert c_gen2b.seed_pfsp_with_bc is True
    assert c_gen2b.seed_pfsp_with_hco_winner is False
    assert c_gen2b.hco_avg_temperature == pytest.approx(0.70)
    assert c_gen2b.hco_winner_temperature == pytest.approx(0.0)
    assert c_gen2b.fabledan_temperature == pytest.approx(0.0)
    assert c_gen2b.critic_lr == pytest.approx(2.0e-4)
    assert c_gen2b.v_pub_lr == pytest.approx(2.0e-4)
    assert c_gen2b.target_kl == pytest.approx(0.015)
    assert c_gen2b.amp_dtype == "auto"
    assert c_gen2b.cpp_rollout_amp_dtype == "fp32"
    assert c_gen2b.eval_amp_dtype == "fp32"
    assert c_gen2b.backend == "cpp_envpool"
    assert c_gen2b.eval_blind is True
    assert c_gen2b.eval_canary is True
    assert c_gen2b.eval_fabledan is True
    assert c_gen2b.eval_at_step_zero is True
    assert c_gen2b.probe_size == 256

    # Resume guard: allow self-resume & L4->L4 continuation, block smoke_local <-> phase3_l4_gen2b_500k
    _validate_resume_preset("phase3_l4_gen2b_500k", "phase3_l4_gen2b_500k")
    _validate_resume_preset("phase3_l4_gen2_500k", "phase3_l4_gen2b_500k")
    _validate_resume_preset("phase3_l4_gen2b_500k", "phase3_l4_1m")
    with pytest.raises(ValueError, match="incompatible preset"):
        _validate_resume_preset("smoke_local", "phase3_l4_gen2b_500k")
    with pytest.raises(ValueError, match="incompatible preset"):
        _validate_resume_preset("phase3_l4_gen2b_500k", "smoke_local")

    _assert_no_v3_or_newret_loaded()



def test_phase3_l4_v45_500k_preset_and_cli_contract() -> None:
    """Verify phase3_l4_v45_500k preset defaults, CLI parsing, and resume guards."""
    c_v45 = make_preset_config("phase3_l4_v45_500k")
    c_cli = config_from_cli_args(["--preset", "phase3_l4_v45_500k"])
    assert c_cli == c_v45

    assert c_v45.preset == "phase3_l4_v45_500k"
    assert c_v45.target_games == 500_000
    assert c_v45.games_per_update == 512
    assert c_v45.max_steps_per_minibatch == 2048
    assert c_v45.max_action_tokens == 65536
    assert c_v45.ppo_epochs == 2
    assert c_v45.actor_lr == pytest.approx(1.5e-5)
    assert c_v45.actor_lr_min == pytest.approx(4.0e-6)
    assert c_v45.ref_kl_coef == pytest.approx(0.05)
    assert c_v45.ref_kl_coef_end == pytest.approx(0.025)
    assert c_v45.ref_kl_fwd_weight == pytest.approx(0.30)
    assert c_v45.logit_l2_coef == pytest.approx(2e-4)
    assert c_v45.v4_current_temperature == pytest.approx(0.70)
    assert c_v45.ent_coef == pytest.approx(0.0010)
    assert c_v45.fabledan_vaccine_prob == pytest.approx(0.40)
    assert c_v45.fabledan_temperature == pytest.approx(0.0)
    assert c_v45.target_wild_grad_ratio == pytest.approx(0.25)
    assert c_v45.hco_avg_temperature == pytest.approx(0.70)
    assert c_v45.hco_winner_temperature == pytest.approx(0.0)
    assert c_v45.seed_pfsp_with_bc is True
    assert c_v45.seed_pfsp_with_hco_winner is True
    assert c_v45.critic_warmup_updates == 6
    assert c_v45.critic_warmup_games_per_update == 256
    assert c_v45.eval_every_games == 20_000
    assert c_v45.eval_pairs == 250
    assert c_v45.cpp_rollout_amp_dtype == "fp32"
    assert c_v45.eval_amp_dtype == "fp32"
    assert c_v45.amp_dtype == "auto"

    c_override = config_from_cli_args(
        ["--preset", "phase3_l4_v45_500k", "--critic-warmup-games-per-update", "128"]
    )
    assert c_override.critic_warmup_games_per_update == 128

    _validate_resume_preset("phase3_l4_v45_500k", "phase3_l4_v45_500k")
    with pytest.raises(ValueError, match="incompatible preset"):
        _validate_resume_preset("smoke_local", "phase3_l4_v45_500k")
    with pytest.raises(ValueError, match="incompatible preset"):
        _validate_resume_preset("phase3_l4_v45_500k", "smoke_local")

    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# DanKS v4.5-League Tests: Style Reward Shaping, 4 Presets, FCP & EMA Resume
# ---------------------------------------------------------------------------


def _make_shaping_test_buffer(
    step_specs: list[dict[str, object]],
) -> CSRRolloutBuffer:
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
    for idx, sp in enumerate(step_specs):
        n_act = int(sp["n_act"])  # type: ignore[arg-type]
        chosen = int(sp.get("chosen", 0))  # type: ignore[arg-type]
        acts = np.zeros((n_act, ACTION_DIM), dtype=np.float32)
        acts[chosen, ACTION_COL_IS_PASS] = 1.0 if sp.get("is_pass", False) else 0.0
        acts[chosen, ACTION_COL_CARD_COUNT] = float(sp.get("card_count", 0.0)) / 8.0  # type: ignore[arg-type]
        acts[chosen, ACTION_COL_IS_BOMB_FAMILY] = 1.0 if sp.get("is_bomb", False) else 0.0
        acts[chosen, ACTION_COL_NONBOMB_WILD_WASTE] = float(sp.get("wild_waste", 0.0))  # type: ignore[arg-type]

        st = np.zeros((STATE_DIM,), dtype=np.float32)
        st[STATE_COL_IS_FREE_LEAD] = 1.0 if sp.get("is_free_lead", False) else 0.0
        lp_idx = int(sp.get("last_player_oh", 0))  # type: ignore[arg-type]
        st[STATE_OFFSET_LAST_PLAYER + lp_idx] = 1.0
        st[STATE_COL_HAND_SIZE] = float(sp.get("hand_cards", 14.0)) / 27.0  # type: ignore[arg-type]

        buf.add(
            action_feats=acts,
            state_feats=st,
            history=np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32),
            full_state=np.zeros((FULL_STATE_DIM,), dtype=np.float32),
            partner_mode=PARTNER_MODE_SELFPLAY,
            episode_id=int(sp.get("ep", idx)),  # type: ignore[arg-type]
            seat_id=0,
            chosen_local_idx=chosen,
            old_logp=-0.5,
            old_value=0.0,
            reward=float(sp.get("reward", 0.0)),  # type: ignore[arg-type]
            done=bool(sp.get("done", False)),
        )
    buf.finalize()
    return buf


def test_style_reward_shaping_exact_math() -> None:
    """Verify exact math for balanced/exploiter (NO-OP), aggro, and control reward shaping."""
    _assert_no_v3_or_newret_loaded()

    assert VALID_STYLE_PROFILES == ("balanced", "aggro", "control", "exploiter")
    with pytest.raises(ValueError, match="style_profile"):
        RolloutConfig(style_profile="hyper_aggro")
    with pytest.raises(ValueError, match="league_partner_prob"):
        RolloutConfig(league_partner_prob=1.5)

    aggro_specs: list[dict[str, object]] = [
        # 0: decision, non-PASS 5 cards, non-done -> +0.020
        {"n_act": 3, "chosen": 1, "is_pass": False, "card_count": 5, "reward": 0.0, "done": False},
        # 1: decision, PASS, follow, next_opp led (oh=2) -> -0.004
        {"n_act": 2, "chosen": 0, "is_pass": True, "is_free_lead": False, "last_player_oh": 2, "reward": 0.0, "done": False},
        # 2: decision, PASS, follow, prev_opp led (oh=4) -> -0.004
        {"n_act": 2, "chosen": 1, "is_pass": True, "is_free_lead": False, "last_player_oh": 4, "reward": 0.0, "done": False},
        # 3: decision, PASS, follow, partner led (oh=3) -> 0.0 (no penalty on partner lead!)
        {"n_act": 2, "chosen": 0, "is_pass": True, "is_free_lead": False, "last_player_oh": 3, "reward": 0.0, "done": False},
        # 4: singleton (N=1), non-PASS 3 cards, done & win (+0.50) -> +0.30 ONLY
        {"n_act": 1, "chosen": 0, "is_pass": False, "card_count": 3, "reward": 0.50, "done": True},
        # 5: decision (N=2), non-PASS 2 cards, done & win (+0.25) -> +0.30 + 0.008 = +0.308
        {"n_act": 2, "chosen": 1, "is_pass": False, "card_count": 2, "reward": 0.25, "done": True},
        # 6: decision (N=2), PASS, follow, opp led (oh=2), done & loss (-1.0) -> -0.004 ONLY
        {"n_act": 2, "chosen": 0, "is_pass": True, "is_free_lead": False, "last_player_oh": 2, "reward": -1.0, "done": True},
    ]

    # balanced & exploiter: strict NO-OP
    for noop_style in ("balanced", "exploiter"):
        b_noop = _make_shaping_test_buffer(aggro_specs)
        assert b_noop.reward is not None
        orig = b_noop.reward.copy()
        info = apply_style_reward_shaping(b_noop, noop_style)
        assert info == {"shaping_abs_mean": 0.0}
        assert np.array_equal(b_noop.reward, orig)

    # Invalid profile raises ValueError
    with pytest.raises(ValueError, match="style_profile"):
        apply_style_reward_shaping(_make_shaping_test_buffer(aggro_specs), "unknown")

    # aggro exact deltas + GAE invalidation
    b_aggro = _make_shaping_test_buffer(aggro_specs)
    b_aggro.compute_per_seat_gae()
    assert b_aggro._gae_computed is True
    assert b_aggro.reward is not None
    orig_aggro = b_aggro.reward.copy()
    info_aggro = apply_style_reward_shaping(b_aggro, "aggro")
    assert b_aggro._gae_computed is False
    exp_aggro_delta = np.array(
        [0.020, -0.004, -0.004, 0.0, 0.30, 0.308, -0.004], dtype=np.float32
    )
    assert np.allclose(b_aggro.reward, orig_aggro + exp_aggro_delta, atol=1e-6)
    assert info_aggro["shaping_abs_mean"] == pytest.approx(
        float(np.mean(np.abs(exp_aggro_delta))), abs=1e-6
    )

    # control exact deltas
    control_specs: list[dict[str, object]] = [
        # 0: decision, early bomb (20 cards >= 17.5) -> -0.05
        {"n_act": 3, "chosen": 2, "is_bomb": True, "hand_cards": 20.0, "reward": 0.0, "done": False},
        # 1: decision, mid bomb (14 cards in (10.5, 17.5)) -> 0.0
        {"n_act": 3, "chosen": 1, "is_bomb": True, "hand_cards": 14.0, "reward": 0.0, "done": False},
        # 2: decision, late bomb (8 cards <= 10.5) -> +0.03
        {"n_act": 3, "chosen": 0, "is_bomb": True, "hand_cards": 8.0, "reward": 0.0, "done": False},
        # 3: decision, 1 wild wasted (0.5) -> -0.02
        {"n_act": 3, "chosen": 1, "is_bomb": False, "wild_waste": 0.5, "hand_cards": 18.0, "reward": 0.0, "done": False},
        # 4: decision, 2 wilds wasted (1.0) -> -0.04
        {"n_act": 3, "chosen": 2, "is_bomb": False, "wild_waste": 1.0, "hand_cards": 12.0, "reward": 0.0, "done": False},
        # 5: singleton (N=1), early bomb, done & double-loss (-1.0) -> -0.40 ONLY (turns -1.0 into -1.4)
        {"n_act": 1, "chosen": 0, "is_bomb": True, "hand_cards": 20.0, "reward": -1.0, "done": True},
        # 6: singleton (N=1), done & single-loss (-0.50 > -0.9) -> 0.0
        {"n_act": 1, "chosen": 0, "is_bomb": False, "hand_cards": 5.0, "reward": -0.50, "done": True},
        # 7: decision (N=2), late bomb (6 cards), done & double-loss (-1.0) -> -0.40 + 0.03 = -0.37
        {"n_act": 2, "chosen": 1, "is_bomb": True, "hand_cards": 6.0, "reward": -1.0, "done": True},
    ]
    b_ctrl = _make_shaping_test_buffer(control_specs)
    b_ctrl.compute_per_seat_gae()
    assert b_ctrl._gae_computed is True
    assert b_ctrl.reward is not None
    orig_ctrl = b_ctrl.reward.copy()
    info_ctrl = apply_style_reward_shaping(b_ctrl, "control")
    assert b_ctrl._gae_computed is False
    exp_ctrl_delta = np.array(
        [-0.05, 0.0, 0.03, -0.02, -0.04, -0.40, 0.0, -0.37], dtype=np.float32
    )
    assert np.allclose(b_ctrl.reward, orig_ctrl + exp_ctrl_delta, atol=1e-6)
    assert b_ctrl.reward[5] == pytest.approx(-1.4, abs=1e-6)
    assert info_ctrl["shaping_abs_mean"] == pytest.approx(
        float(np.mean(np.abs(exp_ctrl_delta))), abs=1e-6
    )

    _assert_no_v3_or_newret_loaded()


def test_v45_league_four_new_presets_cli_and_legacy_untouched() -> None:
    """Verify exact contract for all 4 v4.5-League presets, new CLI overrides, and all 8 legacy presets."""
    _assert_no_v3_or_newret_loaded()

    # 1. All 8 legacy presets remain untouched with default balanced / tau=0.0 / empty league lists
    legacy_presets = (
        "smoke_local",
        "phase25_l4_50k",
        "phase3_l4_500k",
        "phase3_l4_1m",
        "phase3_l4_v2_500k",
        "phase3_l4_gen2_500k",
        "phase3_l4_gen2b_500k",
        "phase3_l4_v45_500k",
    )
    for lp in legacy_presets:
        c_leg = make_preset_config(lp)
        assert config_from_cli_args(["--preset", lp]) == c_leg
        assert c_leg.style_profile == "balanced"
        assert c_leg.ref_kl_ema_tau == pytest.approx(0.0)
        assert c_leg.league_opponents == ()
        assert c_leg.league_partners == ()
        assert c_leg.pfsp_snapshot_every_games is None
        assert c_leg.max_wr_drawdown == pytest.approx(0.06)
        assert c_leg.wr_drawdown_patience == 2

    # 2. Preset 1: phase3_l4_v45_style_aggro
    c_aggro = make_preset_config("phase3_l4_v45_style_aggro")
    assert config_from_cli_args(["--preset", "phase3_l4_v45_style_aggro"]) == c_aggro
    assert c_aggro.preset == "phase3_l4_v45_style_aggro"
    assert c_aggro.style_profile == "aggro"
    assert c_aggro.target_games == 30_000
    assert c_aggro.games_per_update == 512
    assert c_aggro.critic_warmup_updates == 2
    assert c_aggro.critic_warmup_min_updates == 2
    assert c_aggro.critic_warmup_games_per_update == 256
    assert c_aggro.actor_lr == pytest.approx(1.8e-5)
    assert c_aggro.actor_lr_min == pytest.approx(6.0e-6)
    assert c_aggro.actor_lr_decay_updates == 65
    assert c_aggro.ref_kl_coef == pytest.approx(0.025)
    assert c_aggro.ref_kl_coef_end == pytest.approx(0.015)
    assert c_aggro.ref_kl_decay_updates == 65
    assert c_aggro.ref_kl_ema_tau == pytest.approx(0.0)
    assert c_aggro.logit_l2_coef == pytest.approx(2e-4)
    assert c_aggro.v4_current_temperature == pytest.approx(0.80)
    assert c_aggro.ent_coef == pytest.approx(0.0012)
    assert c_aggro.target_wild_grad_ratio == pytest.approx(0.10)
    assert c_aggro.fabledan_vaccine_prob == pytest.approx(0.15)
    assert c_aggro.seed_pfsp_with_bc is True
    assert c_aggro.seed_pfsp_with_hco_winner is False
    assert c_aggro.pfsp_snapshot_every_games == 15_000
    assert c_aggro.eval_every_games == 15_000
    assert c_aggro.eval_pairs == 150
    assert c_aggro.max_plateau_evals == 10
    assert c_aggro.max_wr_drawdown == pytest.approx(0.25)
    assert c_aggro.wr_drawdown_patience == 10

    # 3. Preset 2: phase3_l4_v45_style_control
    c_ctrl = make_preset_config("phase3_l4_v45_style_control")
    assert config_from_cli_args(["--preset", "phase3_l4_v45_style_control"]) == c_ctrl
    assert c_ctrl.preset == "phase3_l4_v45_style_control"
    assert c_ctrl.style_profile == "control"
    assert c_ctrl.target_games == 30_000
    assert c_ctrl.pfsp_snapshot_every_games == 15_000
    assert c_ctrl.actor_lr == pytest.approx(1.8e-5)
    assert c_ctrl.max_wr_drawdown == pytest.approx(0.25)
    assert c_ctrl.wr_drawdown_patience == 10

    # 4. Preset 3: phase3_l4_v45_style_exploiter
    c_exp = make_preset_config("phase3_l4_v45_style_exploiter")
    assert config_from_cli_args(["--preset", "phase3_l4_v45_style_exploiter"]) == c_exp
    assert c_exp.preset == "phase3_l4_v45_style_exploiter"
    assert c_exp.style_profile == "exploiter"
    assert c_exp.target_games == 30_000
    assert c_exp.target_wild_grad_ratio == pytest.approx(0.0)
    assert c_exp.fabledan_vaccine_prob == pytest.approx(0.0)
    assert c_exp.seed_pfsp_with_bc is True
    assert c_exp.seed_pfsp_with_hco_winner is False
    assert c_exp.pfsp_snapshot_every_games == 10_000_000
    assert c_exp.ref_kl_coef == pytest.approx(0.020)
    assert c_exp.ref_kl_coef_end == pytest.approx(0.010)
    assert c_exp.v4_current_temperature == pytest.approx(0.85)
    assert c_exp.ref_kl_ema_tau == pytest.approx(0.0)
    assert c_exp.max_wr_drawdown == pytest.approx(0.25)
    assert c_exp.wr_drawdown_patience == 10

    # 5. Preset 4: phase3_l4_v45_league_500k
    c_lg = make_preset_config("phase3_l4_v45_league_500k")
    assert config_from_cli_args(["--preset", "phase3_l4_v45_league_500k"]) == c_lg
    assert c_lg.preset == "phase3_l4_v45_league_500k"
    assert c_lg.style_profile == "balanced"
    assert c_lg.target_games == 500_000
    assert c_lg.games_per_update == 512
    assert c_lg.max_steps_per_minibatch == 2048
    assert c_lg.max_action_tokens == 65536
    assert c_lg.ppo_epochs == 2
    assert c_lg.actor_lr == pytest.approx(1.2e-5)
    assert c_lg.actor_lr_min == pytest.approx(3.5e-6)
    assert c_lg.actor_lr_decay_updates == 977
    assert c_lg.ref_kl_coef == pytest.approx(0.035)
    assert c_lg.ref_kl_coef_end == pytest.approx(0.020)
    assert c_lg.ref_kl_fwd_weight == pytest.approx(0.30)
    assert c_lg.ref_kl_decay_updates == 500
    assert c_lg.ref_kl_ema_tau == pytest.approx(0.005)
    assert c_lg.logit_l2_coef == pytest.approx(2.5e-4)
    assert c_lg.v4_current_temperature == pytest.approx(0.80)
    assert c_lg.ent_coef == pytest.approx(0.0012)
    assert c_lg.target_wild_grad_ratio == pytest.approx(0.12)
    assert c_lg.fabledan_vaccine_prob == pytest.approx(0.12)
    assert c_lg.fabledan_temperature == pytest.approx(0.0)
    assert c_lg.hco_avg_temperature == pytest.approx(0.70)
    assert c_lg.hco_winner_temperature == pytest.approx(0.0)
    assert c_lg.seed_pfsp_with_bc is True
    assert c_lg.seed_pfsp_with_hco_winner is True
    assert c_lg.pfsp_max_pool_size == 18
    assert c_lg.critic_warmup_updates == 3
    assert c_lg.critic_warmup_min_updates == 3
    assert c_lg.critic_warmup_games_per_update == 256
    assert c_lg.eval_every_games == 20_000
    assert c_lg.eval_pairs == 250
    assert c_lg.max_plateau_evals == 6
    assert c_lg.max_wr_drawdown == pytest.approx(0.06)
    assert c_lg.wr_drawdown_patience == 2
    assert c_lg.league_partner_prob == pytest.approx(0.50)
    assert c_lg.league_partner_temperature == pytest.approx(0.35)

    # 6. CLI overrides & resume guard for all 4 new presets
    c_cli = config_from_cli_args(
        [
            "--preset",
            "phase3_l4_v45_league_500k",
            "--style-profile",
            "control",
            "--ref-kl-ema-tau",
            "0.01",
            "--league-opponents",
            "aggro.pt",
            "ctrl.pt",
            "--league-partners",
            "p1.pt",
            "p2.pt",
            "--league-partner-prob",
            "0.40",
            "--league-partner-temp",
            "0.25",
            "--pfsp-max-pool-size",
            "20",
            "--pfsp-snapshot-every-games",
            "25000",
            "--max-plateau-evals",
            "8",
        ]
    )
    assert c_cli.style_profile == "control"
    assert c_cli.ref_kl_ema_tau == pytest.approx(0.01)
    assert c_cli.league_opponents == ("aggro.pt", "ctrl.pt")
    assert c_cli.league_partners == ("p1.pt", "p2.pt")
    assert c_cli.league_partner_prob == pytest.approx(0.40)
    assert c_cli.league_partner_temperature == pytest.approx(0.25)
    assert c_cli.pfsp_max_pool_size == 20
    assert c_cli.pfsp_snapshot_every_games == 25_000
    assert c_cli.max_plateau_evals == 8

    # CLI override re-validation via RLTrainConfig.__post_init__()
    with pytest.raises(ValueError, match="league_partner_temperature"):
        config_from_cli_args(
            ["--preset", "phase3_l4_v45_league_500k", "--league-partner-temp", "-1.0"]
        )
    with pytest.raises(ValueError, match="ref_kl_ema_tau"):
        config_from_cli_args(
            ["--preset", "phase3_l4_v45_league_500k", "--ref-kl-ema-tau", "1.5"]
        )
    with pytest.raises(ValueError, match="max_wr_drawdown"):
        config_from_cli_args(
            ["--preset", "phase3_l4_v45_league_500k", "--max-wr-drawdown", "0.0"]
        )
    with pytest.raises(ValueError, match="wr_drawdown_patience"):
        config_from_cli_args(
            ["--preset", "phase3_l4_v45_league_500k", "--wr-drawdown-patience", "0"]
        )

    for new_p in (
        "phase3_l4_v45_style_aggro",
        "phase3_l4_v45_style_control",
        "phase3_l4_v45_style_exploiter",
        "phase3_l4_v45_league_500k",
    ):
        _validate_resume_preset(new_p, new_p)
        _validate_resume_preset("phase3_l4_v45_500k", new_p)
        with pytest.raises(ValueError, match="incompatible preset"):
            _validate_resume_preset("smoke_local", new_p)
        with pytest.raises(ValueError, match="incompatible preset"):
            _validate_resume_preset(new_p, "smoke_local")

    _assert_no_v3_or_newret_loaded()


def test_v45_league_seeding_fcp_isolation_final_deploy_exploiter_and_resume(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify league_opponents PFSP pinning, FCP partner isolation from Tier-1 eval,
    final_deploy.pt export/sync, sliding EMA ref_model + league_partners --resume recovery,
    and exploiter (target_wild_grad_ratio=0.0, pfsp_snapshot_every_games=10_000_000) E2E."""
    import DanKS_v4.rl.train_rl_v4 as train_mod

    _assert_no_v3_or_newret_loaded()
    cfg_m = _tiny_model_config()

    def _export_seeded(seed: int, dst: Path) -> dict[str, torch.Tensor]:
        torch.manual_seed(seed)
        net = DanKSv4Net(cfg_m, deploy_only=True)
        net.export_deploy_checkpoint(dst)
        return net.deploy_state_dict()

    ckpts = tmp_path / "ckpts"
    ckpts.mkdir(parents=True, exist_ok=True)
    bc_path = ckpts / "bc_init.pt"
    hco_avg_path = ckpts / "hco_avg.pt"
    opp_aggro_path = ckpts / "aggro" / "final_deploy.pt"
    opp_ctrl_path = ckpts / "control" / "final_deploy.pt"
    opp_aggro_path.parent.mkdir(parents=True, exist_ok=True)
    opp_ctrl_path.parent.mkdir(parents=True, exist_ok=True)
    bc_sd = _export_seeded(4101, bc_path)
    hco_avg_sd = _export_seeded(4102, hco_avg_path)
    _export_seeded(4103, opp_aggro_path)
    _export_seeded(4104, opp_ctrl_path)

    # Spy on Tier-1 eval to guarantee hco_avg_model is NEVER replaced by a league partner,
    # and spy on RolloutCollector.__init__ to verify league_partner_models wiring + resume recovery!
    tier1_hco_avg_checks: list[bool] = []
    orig_tier1 = train_mod.run_tier1_online_eval

    def _spy_tier1(*args: object, **kwargs: object) -> dict[str, object]:
        passed_avg = kwargs.get("hco_avg_model")
        assert isinstance(passed_avg, dict)
        is_exact_hco_avg = all(
            torch.equal(passed_avg[k].cpu(), hco_avg_sd[k].cpu()) for k in hco_avg_sd
        )
        tier1_hco_avg_checks.append(is_exact_hco_avg)
        return orig_tier1(*args, **kwargs)  # type: ignore[arg-type,return-value]

    seen_league_partner_names: list[list[str]] = []
    orig_rc_init = RolloutCollector.__init__

    def _spy_rc_init(self: RolloutCollector, *args: object, **kwargs: object) -> None:
        orig_rc_init(self, *args, **kwargs)  # type: ignore[misc]
        seen_league_partner_names.append([name for name, _, _ in self._league_partners])

    monkeypatch.setattr(train_mod, "run_tier1_online_eval", _spy_tier1)
    monkeypatch.setattr(RolloutCollector, "__init__", _spy_rc_init)

    work_dir = tmp_path / "league_work"
    drive_dir = tmp_path / "league_drive"

    # Part A: Fresh league run (2 updates = 8 games; u=1 warmup, u=2 unfrozen EMA step!)
    cfg1 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--bc-init",
            str(bc_path),
            "--hco-avg",
            str(hco_avg_path),
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "8",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "8",
            "--eval-pairs",
            "1",
            "--critic-warmup-updates",
            "1",
            "--critic-warmup-min-updates",
            "1",
            "--ref-kl-coef",
            "0.035",
            "--ref-kl-ema-tau",
            "0.10",
            "--seed-pfsp-with-bc",
            "--no-seed-pfsp-with-hco-winner",
            "--league-opponents",
            str(opp_aggro_path),
            str(opp_ctrl_path),
            "--league-partners",
            str(opp_aggro_path),
            str(opp_ctrl_path),
            "--league-partner-prob",
            "1.0",
            "--league-partner-temp",
            "0.35",
            "--num-workers",
            "1",
            "--seed",
            "4141",
        ]
    )
    sum1 = run_rl_training(cfg1)
    assert sum1["halted"] is False
    assert sum1["update_step"] == 2
    assert sum1["games_collected"] == 8
    assert sum1["final_deploy_path"] == str(work_dir / "final_deploy.pt")
    assert (work_dir / "final_deploy.pt").is_file()
    assert (drive_dir / "final_deploy.pt").is_file()
    loaded_final, final_meta = load_deploy_checkpoint(
        work_dir / "final_deploy.pt", map_location="cpu"
    )
    assert loaded_final.deploy_only is True
    assert final_meta["games_collected"] == 8
    assert final_meta["style_profile"] == "balanced"
    assert final_meta["rollback_count"] == 0

    # Tier-1 eval strictly kept frozen hco_avg_sd (never swapped to league partner)
    assert len(tier1_hco_avg_checks) >= 1 and all(tier1_hco_avg_checks)
    assert seen_league_partner_names == [
        ["league_partner_0_aggro_final_deploy", "league_partner_1_control_final_deploy"]
    ]

    # Verify pinned league opponents in PFSP pool & Drive sync (parent_stem distinguishes aggro vs control)
    latest1 = torch.load(
        work_dir / "latest_trainer_state.pt", map_location="cpu", weights_only=False
    )
    pfsp_entries1 = latest1["extra_state"]["user_extra_state"]["pfsp_pool"]["entries"]
    pinned_ids = [e["entry_id"] for e in pfsp_entries1 if e["pinned"]]
    assert pinned_ids == [
        "pfsp_anchor_bc_init",
        "pfsp_league_0_aggro_final_deploy",
        "pfsp_league_1_control_final_deploy",
    ]
    assert (drive_dir / "pfsp_pool" / "pfsp_league_0_aggro_final_deploy.pt").is_file()
    assert (drive_dir / "pfsp_pool" / "pfsp_league_1_control_final_deploy.pt").is_file()

    # Verify sliding EMA ref_model_state_dict persisted and drifted smoothly from bc_init!
    tr_sd1 = latest1["extra_state"]["trainer_state_dict"]
    assert "ref_model_state_dict" in tr_sd1
    ema_ref_sd1 = tr_sd1["ref_model_state_dict"]
    assert any(
        not torch.equal(ema_ref_sd1[k], bc_sd[k])
        for k in bc_sd
        if bc_sd[k].is_floating_point()
    )

    # Verify run_config.json persisted league_opponents, league_partners, ref_kl_ema_tau
    run_cfg1 = json.loads((drive_dir / "run_config.json").read_text(encoding="utf-8"))
    assert run_cfg1["league_opponents"] == [str(opp_aggro_path), str(opp_ctrl_path)]
    assert run_cfg1["league_partners"] == [str(opp_aggro_path), str(opp_ctrl_path)]
    assert run_cfg1["ref_kl_ema_tau"] == pytest.approx(0.10)

    # Part B: Simulated VM wipe -> --resume WITHOUT passing --league-partners/--league-opponents!
    shutil.rmtree(work_dir)
    cfg2 = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--target-games",
            "12",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "8",
            "--eval-pairs",
            "1",
            "--critic-warmup-updates",
            "1",
            "--ref-kl-coef",
            "0.035",
            "--ref-kl-ema-tau",
            "0.10",
            "--num-workers",
            "1",
            "--seed",
            "4141",
            "--resume",
        ]
    )
    sum2 = run_rl_training(cfg2)
    assert sum2["resumed_from"] is not None
    assert sum2["halted"] is False
    assert sum2["update_step"] == 3
    assert sum2["games_collected"] == 12
    assert (work_dir / "final_deploy.pt").is_file()
    assert (drive_dir / "final_deploy.pt").is_file()
    # league_partners automatically recovered from run_config.json on --resume!
    assert seen_league_partner_names[-1] == [
        "league_partner_0_aggro_final_deploy",
        "league_partner_1_control_final_deploy",
    ]
    assert all(tier1_hco_avg_checks)

    # Part C: Exploiter pure self-play (target_wild_grad_ratio=0.0, pfsp_snapshot_every_games=10_000_000)
    exp_work = tmp_path / "exploiter_work"
    cfg_exp = config_from_cli_args(
        [
            "--preset",
            "smoke_local",
            "--style-profile",
            "exploiter",
            "--bc-init",
            str(bc_path),
            "--work-dir",
            str(exp_work),
            "--target-games",
            "8",
            "--games-per-update",
            "4",
            "--eval-every-games",
            "4",
            "--eval-pairs",
            "1",
            "--target-wild-grad-ratio",
            "0.0",
            "--fabledan-vaccine-prob",
            "0.0",
            "--seed-pfsp-with-bc",
            "--no-seed-pfsp-with-hco-winner",
            "--pfsp-snapshot-every-games",
            "10000000",
            "--critic-warmup-updates",
            "1",
            "--num-workers",
            "1",
            "--seed",
            "4242",
        ]
    )
    sum_exp = run_rl_training(cfg_exp)
    assert sum_exp["halted"] is False
    assert sum_exp["games_collected"] == 8
    assert sum_exp["pfsp_pool_size"] == 1  # ONLY pinned bc_init; self-snapshots blocked by 10M cadence!
    assert sum_exp["final_deploy_path"] == str(exp_work / "final_deploy.pt")
    assert (exp_work / "final_deploy.pt").is_file()

    exp_rows = [
        json.loads(line)
        for line in (exp_work / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(exp_rows) == 2
    for row in exp_rows:
        assert row["style_profile"] == "exploiter"
        assert row["shaping_abs_mean"] == 0.0
        assert row["wild_games"] == 0
        assert row["num_wild_steps"] == 0
        assert row["v_pub_loss"] == 0.0
        assert row["v_pub_ev"] == 0.0
        assert row["is_finite"] is True

    _assert_no_v3_or_newret_loaded()
