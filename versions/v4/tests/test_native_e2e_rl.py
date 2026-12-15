"""L5 End-to-End RL Verification Suite for DanKS v4 C++20 Vectorized EnvPool.

Covers Phase P3 L5 acceptance checklist (< 30s on local RTX 3050 Ti / CPU):
  1. ``test_l5_segment_sample_mixed_temp_logp_parity``:
     Exact parity of ``csr_ops.segment_sample_mixed_temp`` vs legacy
     ``shm_inference_server._sample_group_mixed_temperatures`` across mixed
     temperatures (``<= 0.0`` greedy, ``0.25``, ``0.7``, ``1.0``), singleton
     ``N == 1`` segments, CPU/CUDA, and FP32/BF16/FP16 logit promotion.
  2. ``test_l5_tier1_eval_cpp_vs_legacy_fp32_exact_and_gpu_amp_parity``:
     - Part A: 100% exact FP32 CPU ``temp=0.0`` per-game parity between
       ``backend="cpp_envpool"`` and ``backend="cpu_workers"`` (configurable via
       ``DANKS_V4_TIER1_PARITY_PAIRS``, default 8 pairs = 32 games across 2 matchups;
       set ``120`` for full 240-game/matchup verification).
     - Part B: ``hco_avg_temperature=0.70`` passthrough & ``eval_backend="cpp_envpool"``.
     - Part C: Cross-precision GPU AMP (``"auto"`` BF16/FP16 vs ``"fp32"``) mirrored
       statistical parity (20 pairs = 40 games, 95% paired bootstrap CI covers 0).
  3. ``test_l5_short_e2e_rl_cpp_envpool_regression_and_fallback``:
     - Full ``run_rl_training`` with ``backend="cpp_envpool"``, 50-game startup native
       parity guard, ``eval_at_step_zero=True``, ``ref_kl_coef=0.025``, Watchdog
       health, checkpoints, and JSONL telemetry.
     - Direct ``z == z_ref => ref_kl < 1e-7`` invariant on ``CSRVariableLengthPPOTrainer``
       over real ``cpp_envpool`` trajectories.
     - ``RolloutCollector(backend="cpp_envpool", cpp_use_python_deals=True)`` vs
       ``RolloutCollector(backend="cpu_workers")`` schema/GAE consistency and clean
       ``DANKS_V4_DISABLE_CPP=1`` automatic fallback.
  4. ``test_l5_t4_fp16_gradscaler_and_gpu_runner_smoke``:
     CUDA T4-equivalent ``amp_dtype="fp16"`` smoke combining ``GPUBatchRunner`` +
     ``VectorizedEnvPool`` (including FableDan slot 7 when assets exist) +
     ``CSRVariableLengthPPOTrainer`` with active ``GradScaler`` and zero spurious halt.
"""
from __future__ import annotations

import inspect
import json
import math
import os
from pathlib import Path
import sys
from typing import Any
import warnings

import numpy as np
import pytest
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_V4_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _V4_ROOT.parents[1]
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v4.core import native_bridge  # noqa: E402
from DanKS_v4.core.schema import (  # noqa: E402
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_TO_IDX,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    NATURAL_RANKS,
    STATE_DIM,
    normalize_card,
)
from DanKS_v4.model import amp_utils  # noqa: E402
from DanKS_v4.model.fabledan_gpu import BatchedTorchFableModel  # noqa: E402
from DanKS_v4.model.network import DanKSv4Net, ModelConfig  # noqa: E402
from DanKS_v4.rl import eval_arena as eval_arena_mod  # noqa: E402
from DanKS_v4.rl import train_rl_v4 as train_rl_v4_mod  # noqa: E402
from DanKS_v4.rl.csr_buffer import (  # noqa: E402
    CSRRolloutBuffer,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v4.rl.csr_ops import segment_sample_mixed_temp  # noqa: E402
from DanKS_v4.rl.env_v4 import (  # noqa: E402
    fabledan_assets_available,
    generate_deterministic_deal,
)
from DanKS_v4.rl.eval_arena import (  # noqa: E402
    paired_bootstrap_ci,
    run_tier1_online_eval,
)
from DanKS_v4.rl.gpu_batch_runner import (  # noqa: E402
    GPUBatchRunner,
    SLOT_FABLEDAN,
    SLOT_PFSP_0,
    SLOT_V4_CURRENT,
    SLOT_V4_HCO_AVG,
    SLOT_V4_HCO_WINNER,
    _resolve_amp_dtype as runner_resolve_amp_dtype,
)
from DanKS_v4.rl.ppo_trainer import CSRVariableLengthPPOTrainer, PPOConfig  # noqa: E402
from DanKS_v4.rl.rollout_collector import (  # noqa: E402
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_HIST,
    REGIME_SP_FABLEDAN,
    REGIME_SP_PFSP,
    REGIME_WILD_FABLEDAN,
    REGIME_WILD_HCO,
    RolloutCollector,
    RolloutConfig,
    backfill_oracle_values,
)
from DanKS_v4.rl.shm_inference_server import (  # noqa: E402
    _PendingInferReq,
    _sample_group_mixed_temperatures,
)
from DanKS_v4.rl.train_rl_v4 import (  # noqa: E402
    RLTrainConfig,
    config_from_cli_args,
    make_preset_config,
    run_rl_training,
    run_startup_native_parity_guard,
)


def _assert_no_v3_or_newret_loaded() -> None:
    bad = [
        name
        for name in sys.modules
        if name == "DanKS" or name.startswith("DanKS.") or "newret" in name.lower()
    ]
    assert bad == [], f"Forbidden v3/NewRet modules imported into v4 runtime: {bad}"


def _tiny_model_config() -> ModelConfig:
    """Compact ModelConfig preserving exact DanKS v4 schema dimensions."""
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


def _make_seeded_model(
    cfg: ModelConfig,
    *,
    seed: int,
    deploy_only: bool = True,
) -> DanKSv4Net:
    torch.manual_seed(int(seed))
    net = DanKSv4Net(cfg, deploy_only=deploy_only)
    net.eval()
    return net


def _packed_to_buffer(packed: dict[str, np.ndarray]) -> CSRRolloutBuffer:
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
    n_steps = int(packed["lengths"].shape[0])
    buf.add_batch(
        flat_actions=packed["flat_actions"],
        lengths=packed["lengths"],
        state_feats=packed["state_feats"],
        history=packed["history"],
        full_state=packed["full_state"],
        partner_mode=packed["partner_mode"],
        episode_id=packed["episode_id"],
        seat_id=packed["seat_id"],
        chosen_local_idx=packed["chosen_local_idx"],
        old_logp=packed["old_logp"],
        old_value=np.zeros((n_steps,), dtype=np.float32),
        reward=packed["reward"],
        done=packed["done"],
        belief_dist=packed["belief_dist"],
        belief_mask=packed["belief_mask"],
        belief_bombs=packed["belief_bombs"],
        opponent_bucket=packed["opponent_bucket"],
    )
    buf.finalize()
    return buf


# ---------------------------------------------------------------------------
# L5 Test 1: Mixed-Temperature CSR GPU/CPU Sampling & Log-Prob Parity
# ---------------------------------------------------------------------------


def test_l5_segment_sample_mixed_temp_logp_parity() -> None:
    """Verify exact logp (< 1e-6), greedy argmax, singleton (0, 0.0), and FP16/BF16 promotion."""
    _assert_no_v3_or_newret_loaded()

    lengths_list = [1, 5, 1, 12, 3, 64, 1, 8, 2, 19, 1, 7]
    temps_list = [0.0, 0.0, 0.7, 0.7, 1.0, 0.25, 1.0, -0.5, 0.7, 0.25, 0.0, 1.0]
    assert len(lengths_list) == len(temps_list)
    b_sz = len(lengths_list)
    total_n = sum(lengths_list)

    offsets_np = np.zeros((b_sz + 1,), dtype=np.int64)
    np.cumsum(lengths_list, out=offsets_np[1:])

    rng = np.random.default_rng(20261208)
    raw_logits_np = (rng.standard_normal(total_n) * 2.5).astype(np.float32)
    # Include an extreme-magnitude segment to verify numerical stability under FP16/BF16 promotion.
    s5, e5 = int(offsets_np[5]), int(offsets_np[6])
    raw_logits_np[s5:e5] = np.linspace(-20.0, 20.0, e5 - s5, dtype=np.float32)

    reqs = [
        _PendingInferReq(
            req_id=i,
            worker_id=i,
            model_slot_id=0,
            n_actions=lengths_list[i],
            temperature=temps_list[i],
            seed=0,
            has_seed=False,
            need_v_pub=False,
            overflow_shm_name="",
        )
        for i in range(b_sz)
    ]

    def _ref_chosen_logp_cpu(
        logits_f32_cpu: torch.Tensor,
        chosen_cpu: torch.Tensor,
    ) -> torch.Tensor:
        ref = torch.empty((b_sz,), dtype=torch.float32)
        for i in range(b_sz):
            lo, hi = int(offsets_np[i]), int(offsets_np[i + 1])
            n_i = hi - lo
            if n_i == 1:
                ref[i] = 0.0
            else:
                t_i = temps_list[i]
                seg = logits_f32_cpu[lo:hi].double()
                if t_i > 0.0:
                    seg = seg / float(t_i)
                lp_vec = torch.log_softmax(seg, dim=0)
                ref[i] = float(lp_vec[int(chosen_cpu[i].item())].item())
        return ref

    # 1. CPU exact parity vs legacy _sample_group_mixed_temperatures
    offsets_cpu = torch.from_numpy(offsets_np)
    temps_cpu = torch.tensor(temps_list, dtype=torch.float32)
    logits_cpu = torch.from_numpy(raw_logits_np.copy())

    g_new = torch.Generator(device="cpu").manual_seed(77777)
    g_ref = torch.Generator(device="cpu").manual_seed(77777)
    idx_new, logp_new = segment_sample_mixed_temp(
        logits_cpu, offsets_cpu, temps_cpu, generator=g_new
    )
    idx_ref, logp_ref = _sample_group_mixed_temperatures(
        logits_cpu, offsets_cpu, reqs, server_rng=g_ref
    )

    assert idx_new.dtype == torch.int64 and idx_new.shape == (b_sz,)
    assert logp_new.dtype == torch.float32 and logp_new.shape == (b_sz,)
    assert torch.isfinite(logp_new).all()
    assert torch.equal(idx_new, idx_ref), (
        f"CPU mixed-temp index mismatch: new={idx_new.tolist()} vs ref={idx_ref.tolist()}"
    )
    assert float((logp_new - logp_ref).abs().max().item()) < 1e-6
    ref_lp_exact = _ref_chosen_logp_cpu(logits_cpu, idx_new)
    assert float((logp_new - ref_lp_exact).abs().max().item()) < 1e-6

    for i, (n_i, t_i) in enumerate(zip(lengths_list, temps_list)):
        assert 0 <= int(idx_new[i].item()) < n_i
        if n_i == 1:
            assert int(idx_new[i].item()) == 0
            assert float(logp_new[i].item()) == 0.0
        elif t_i <= 0.0:
            lo, hi = int(offsets_np[i]), int(offsets_np[i + 1])
            expected_argmax = int(torch.argmax(logits_cpu[lo:hi]).item())
            assert int(idx_new[i].item()) == expected_argmax

    # 2. Empty batch edge case
    empty_idx, empty_lp = segment_sample_mixed_temp(
        torch.empty((0,), dtype=torch.float32),
        torch.tensor([0], dtype=torch.int64),
        torch.empty((0,), dtype=torch.float32),
    )
    assert empty_idx.shape == (0,) and empty_idx.dtype == torch.int64
    assert empty_lp.shape == (0,) and empty_lp.dtype == torch.float32

    # 3. CPU + CUDA (when available) across float32, bfloat16, float16 logit promotion to float32
    test_cases: list[tuple[str, torch.dtype]] = [
        ("cpu", torch.float32),
        ("cpu", torch.bfloat16),
        ("cpu", torch.float16),
    ]
    if torch.cuda.is_available():
        test_cases.extend(
            [
                ("cuda", torch.float32),
                ("cuda", torch.float16),
            ]
        )
        if amp_utils.select_amp_dtype("cuda") == torch.bfloat16:
            test_cases.append(("cuda", torch.bfloat16))

    for dev_str, in_dtype in test_cases:
        dev = torch.device(dev_str)
        logits_in = torch.from_numpy(raw_logits_np.copy()).to(device=dev, dtype=in_dtype)
        logits_f32_cpu = logits_in.detach().to(device="cpu", dtype=torch.float32)
        off_dev = offsets_cpu.to(device=dev)
        tmp_dev = temps_cpu.to(device=dev)

        gen_dev = torch.Generator(device=dev).manual_seed(98765)
        chosen_dev, lp_dev = segment_sample_mixed_temp(
            logits_in, off_dev, tmp_dev, generator=gen_dev
        )
        assert chosen_dev.device == logits_in.device and chosen_dev.dtype == torch.int64
        assert lp_dev.device == logits_in.device and lp_dev.dtype == torch.float32
        assert bool(torch.isfinite(lp_dev).all().item()), f"Non-finite logp on ({dev_str}, {in_dtype})"

        chosen_c = chosen_dev.cpu()
        lp_c = lp_dev.cpu()

        # Reference legacy CPU greedy comparison on the exact promoted FP32 logits
        g_leg = torch.Generator(device="cpu").manual_seed(12345)
        idx_leg_cpu, lp_leg_cpu = _sample_group_mixed_temperatures(
            logits_f32_cpu, offsets_cpu, reqs, server_rng=g_leg
        )
        ref_lp_c = _ref_chosen_logp_cpu(logits_f32_cpu, chosen_c)
        max_lp_diff = float((lp_c - ref_lp_c).abs().max().item())
        assert max_lp_diff < 1e-6, (
            f"({dev_str}, {in_dtype}) logp max_abs_diff={max_lp_diff:.3e} >= 1e-6"
        )

        for i, (n_i, t_i) in enumerate(zip(lengths_list, temps_list)):
            assert 0 <= int(chosen_c[i].item()) < n_i
            if n_i == 1:
                assert int(chosen_c[i].item()) == 0
                assert float(lp_c[i].item()) == 0.0
            elif t_i <= 0.0:
                assert int(chosen_c[i].item()) == int(idx_leg_cpu[i].item()), (
                    f"({dev_str}, {in_dtype}) greedy mismatch on seg {i}"
                )
                assert abs(float(lp_c[i].item()) - float(lp_leg_cpu[i].item())) < 1e-6


# ---------------------------------------------------------------------------
# L5 Test 2: Tier-1 Eval C++ vs Legacy Exact FP32 Parity & GPU AMP Statistical Parity
# ---------------------------------------------------------------------------


def test_l5_tier1_eval_cpp_vs_legacy_fp32_exact_and_gpu_amp_parity() -> None:
    """Verify exact FP32 CPU parity, hco_avg_temperature=0.70 passthrough, and GPU AMP parity."""
    _assert_no_v3_or_newret_loaded()
    native_bridge.require_native_module()

    cfg = _tiny_model_config()
    cur_net = _make_seeded_model(cfg, seed=101, deploy_only=True)
    avg_net = _make_seeded_model(cfg, seed=202, deploy_only=True)
    win_net = _make_seeded_model(cfg, seed=303, deploy_only=True)
    base_net = _make_seeded_model(cfg, seed=404, deploy_only=True)

    # Part A: Exact FP32 CPU temp=0.0 per-game parity (configurable via DANKS_V4_TIER1_PARITY_PAIRS)
    n_pairs_a = int(os.environ.get("DANKS_V4_TIER1_PARITY_PAIRS", "6"))
    common_a: dict[str, Any] = dict(
        current_model=cur_net,
        hco_avg_model=avg_net,
        hco_winner_model=win_net,
        baseline_model=base_net,
        model_config=cfg,
        n_pairs=n_pairs_a,
        hco_avg_temperature=0.0,
        run_fabledan=False,
        run_canary_9=False,
        run_blind=False,
        server_device="cpu",
        amp_dtype="fp32",
        base_seed=910_000_000,
        bootstrap_B=400,
    )
    rep_cpp = run_tier1_online_eval(
        **common_a, backend="cpp_envpool", num_workers=2, cpp_num_threads=2
    )
    rep_py = run_tier1_online_eval(
        **common_a, backend="cpu_workers", num_workers=1
    )

    assert rep_cpp["eval_backend"] == "cpp_envpool"
    assert rep_py["eval_backend"] == "cpu_workers"
    assert rep_cpp["uses_newret"] is False

    exact_keys = (
        "n_pairs",
        "n_games",
        "win_rate",
        "bean_ev",
        "reward_norm_ev",
        "double_win_rate",
        "single_win_rate",
        "small_win_rate",
        "small_loss_rate",
        "single_loss_rate",
        "double_loss_rate",
        "avg_steps",
    )
    for m_name in ("wild_vs_hco", "team_vs_baseline"):
        mc = rep_cpp[m_name]
        mp_ = rep_py[m_name]
        assert mc is not None and mp_ is not None
        assert int(mc["n_pairs"]) == n_pairs_a and int(mc["n_games"]) == 2 * n_pairs_a
        for k in exact_keys:
            assert mc[k] == pytest.approx(mp_[k], abs=1e-12), (
                f"Tier-1 FP32 exact parity mismatch on {m_name}.{k}: "
                f"cpp={mc[k]!r} vs py={mp_[k]!r}"
            )

    # Part B: hco_avg_temperature=0.70 passthrough & eval_backend metadata check
    rep_temp = run_tier1_online_eval(
        current_model=cur_net,
        hco_avg_model=avg_net,
        hco_winner_model=win_net,
        baseline_model=None,
        model_config=cfg,
        n_pairs=2,
        hco_avg_temperature=0.70,
        run_fabledan=False,
        run_canary_9=False,
        run_blind=False,
        server_device="cpu",
        amp_dtype="fp32",
        backend="cpp_envpool",
        cpp_num_threads=2,
        base_seed=911_000_000,
        bootstrap_B=200,
    )
    assert rep_temp["hco_avg_temperature"] == pytest.approx(0.70)
    assert rep_temp["eval_backend"] == "cpp_envpool"
    assert rep_temp["wild_vs_hco"] is not None
    assert rep_temp["wild_vs_hco"]["n_games"] == 4

    # Part C: Cross-precision GPU AMP ("auto" BF16/FP16) vs "fp32" mirrored statistical parity
    if torch.cuda.is_available():
        cpp = native_bridge.require_native_module()
        n_pairs_c = 20
        base_seed_c = 912_000_000

        # C1: Full run_tier1_online_eval API smoke under CUDA amp_dtype="auto" vs "fp32"
        rep_auto = run_tier1_online_eval(
            current_model=cur_net,
            hco_avg_model=avg_net,
            hco_winner_model=win_net,
            baseline_model=None,
            model_config=cfg,
            n_pairs=n_pairs_c,
            hco_avg_temperature=0.70,
            run_fabledan=False,
            run_canary_9=False,
            run_blind=False,
            server_device="cuda",
            amp_dtype="auto",
            backend="cpp_envpool",
            cpp_num_threads=4,
            base_seed=base_seed_c,
            bootstrap_B=500,
        )
        rep_fp32 = run_tier1_online_eval(
            current_model=cur_net,
            hco_avg_model=avg_net,
            hco_winner_model=win_net,
            baseline_model=None,
            model_config=cfg,
            n_pairs=n_pairs_c,
            hco_avg_temperature=0.70,
            run_fabledan=False,
            run_canary_9=False,
            run_blind=False,
            server_device="cuda",
            amp_dtype="fp32",
            backend="cpp_envpool",
            cpp_num_threads=4,
            base_seed=base_seed_c,
            bootstrap_B=500,
        )
        assert rep_auto["eval_backend"] == "cpp_envpool"
        assert rep_fp32["eval_backend"] == "cpp_envpool"
        ma, mf = rep_auto["wild_vs_hco"], rep_fp32["wild_vs_hco"]
        assert ma is not None and mf is not None
        assert math.isfinite(float(ma["win_rate"])) and math.isfinite(float(ma["bean_ev"]))
        assert math.isfinite(float(mf["win_rate"])) and math.isfinite(float(mf["bean_ev"]))

        # C2: Exact per-pair mirrored bean delta CI (amp_dtype="auto" vs "fp32" on identical deals)
        c2i = CARD_TO_IDX
        pair_specs: list[dict[str, Any]] = []
        for p_idx in range(n_pairs_c):
            lvl_idx = p_idx % len(NATURAL_RANKS)
            lvl = NATURAL_RANKS[lvl_idx]
            fp = p_idx % 4
            deal_seed = base_seed_c + 50_000 + p_idx
            _, eff_fp, hands_eng, _ = generate_deterministic_deal(
                seed=deal_seed, level=lvl, first_player=fp, seat_shift=0
            )
            dealt_u8 = np.empty((4, 27), dtype=np.uint8)
            for s_i in range(4):
                for k_i, card_s in enumerate(hands_eng[s_i]):
                    dealt_u8[s_i, k_i] = c2i[normalize_card(card_s)]
            for leg in (0, 1):
                slots = (
                    [SLOT_V4_CURRENT, SLOT_V4_HCO_WINNER, SLOT_V4_HCO_AVG, SLOT_V4_HCO_WINNER]
                    if leg == 0
                    else [SLOT_V4_HCO_WINNER, SLOT_V4_CURRENT, SLOT_V4_HCO_WINNER, SLOT_V4_HCO_AVG]
                )
                pair_specs.append(
                    {
                        "episode_id": p_idx * 2 + leg,
                        "seed": (deal_seed * 2 + leg) & 0xFFFFFFFFFFFFFFFF,
                        "level_opt": lvl_idx,
                        "fp_opt": int(eff_fp),
                        "seat_shift": 0,
                        "partner_mode": PARTNER_MODE_WILD,
                        "regime_id": REGIME_WILD_HCO,
                        "opponent_bucket": OPP_BUCKET_HCO_WINNER,
                        "is_vaccine": 0,
                        "record_seat_mask": 0,
                        "pfsp_entry_idx": -1,
                        "seat_slot_id": slots,
                        "seat_temp": [0.0, 0.0, 0.0, 0.0],
                        "dealt_hands": dealt_u8,
                    }
                )

        def _run_mirrored_pair_beans(amp_mode: str) -> np.ndarray:
            slots_map = {
                "v4_current": cur_net,
                "v4_hco_avg": avg_net,
                "v4_hco_winner": win_net,
            }
            with GPUBatchRunner(
                model_config=cfg,
                initial_v4_slots=slots_map,
                device="cuda",
                max_batch=64,
                max_actions_per_batch=32768,
                enable_fabledan=False,
                amp_dtype=amp_mode,
                seed=20261208,
            ) as runner, cpp.VectorizedEnvPool(
                num_envs=len(pair_specs), num_threads=2, max_actions_per_batch=32768
            ) as pool:
                pool.start_episodes(pair_specs)
                runner.run_pool(pool, min_batch=16, max_wait_us=200)
                _, sums = pool.drain_completed_rollout()
            by_eid = {int(s["episode_id"]): s for s in sums}
            pair_beans = np.empty((n_pairs_c,), dtype=np.float64)
            for p_idx in range(n_pairs_c):
                s0 = by_eid[p_idx * 2]
                s1 = by_eid[p_idx * 2 + 1]
                b0 = float(s0["bean_mult"][0])
                b1 = float(s1["bean_mult"][1])
                pair_beans[p_idx] = 0.5 * (b0 + b1)
            return pair_beans

        beans_auto = _run_mirrored_pair_beans("auto")
        beans_fp32 = _run_mirrored_pair_beans("fp32")
        assert np.isfinite(beans_auto).all() and np.isfinite(beans_fp32).all()

        paired_deltas = beans_auto - beans_fp32
        ci_rep = paired_bootstrap_ci(paired_deltas, B=2000, seed=20261208)
        assert ci_rep["ci_low"] <= 0.0 <= ci_rep["ci_high"], (
            f"GPU AMP vs FP32 paired bean delta 95% CI does not cover 0: "
            f"mean={ci_rep['mean']:.4f}, ci95={ci_rep['ci95']}"
        )

    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# L5 Test 3: Short E2E RL Regression (cpp_envpool), ref_kl < 1e-7 & Fallback
# ---------------------------------------------------------------------------


def test_l5_short_e2e_rl_cpp_envpool_regression_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify full run_rl_training on cpp_envpool, z==z_ref ref_kl<1e-7, and DISABLE_CPP fallback."""
    _assert_no_v3_or_newret_loaded()
    native_bridge.require_native_module()

    # 1. Explicit startup 50-game C++ vs Python parity guard check
    guard_rep = run_startup_native_parity_guard(num_games=50, seed=20261208)
    assert guard_rep["passed"] is True
    assert guard_rep["num_games"] == 50
    assert guard_rep["levels_covered"] == 13
    assert guard_rep["max_state_diff"] < 1e-5
    assert guard_rep["max_hist_diff"] < 1e-5
    assert guard_rep["max_action_diff"] < 1e-5

    # 2. Short E2E run_rl_training with tiny ModelConfig on backend="cpp_envpool"
    tiny_cfg = _tiny_model_config()
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"

    ckpt_dir = tmp_path / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    bc_path = ckpt_dir / "tiny_bc_init.pt"
    hco_avg_path = ckpt_dir / "tiny_hco_avg.pt"
    hco_win_path = ckpt_dir / "tiny_hco_winner.pt"
    base_path = ckpt_dir / "tiny_baseline.pt"

    _make_seeded_model(tiny_cfg, seed=11, deploy_only=True).export_deploy_checkpoint(bc_path)
    _make_seeded_model(tiny_cfg, seed=22, deploy_only=True).export_deploy_checkpoint(hco_avg_path)
    _make_seeded_model(tiny_cfg, seed=33, deploy_only=True).export_deploy_checkpoint(hco_win_path)
    _make_seeded_model(tiny_cfg, seed=44, deploy_only=True).export_deploy_checkpoint(base_path)

    work_dir = tmp_path / "e2e_work"
    drive_dir = tmp_path / "e2e_drive"

    rl_cfg = make_preset_config("smoke_local")
    rl_cfg.work_dir = str(work_dir)
    rl_cfg.drive_dir = str(drive_dir)
    rl_cfg.bc_init = str(bc_path)
    rl_cfg.hco_avg = str(hco_avg_path)
    rl_cfg.hco_winner = str(hco_win_path)
    rl_cfg.baseline = str(base_path)
    rl_cfg.target_games = 16
    rl_cfg.games_per_update = 8
    rl_cfg.eval_every_games = 16
    rl_cfg.eval_pairs = 2
    rl_cfg.milestone_every_games = 16
    rl_cfg.backend = "cpp_envpool"
    rl_cfg.cpp_num_threads = 4
    rl_cfg.skip_native_parity_guard = False
    rl_cfg.eval_at_step_zero = True
    rl_cfg.eval_fabledan = False
    rl_cfg.eval_canary = False
    rl_cfg.eval_blind = False
    rl_cfg.ref_kl_coef = 0.025
    rl_cfg.ref_kl_fwd_weight = 0.20
    rl_cfg.critic_warmup_updates = 1
    rl_cfg.critic_warmup_min_updates = 1
    rl_cfg.device = dev_str
    rl_cfg.use_amp = torch.cuda.is_available()
    rl_cfg.amp_dtype = "auto"

    summary = run_rl_training(rl_cfg)
    assert summary["halted"] is False, f"Watchdog unexpectedly halted: {summary}"
    assert summary["games_collected"] == 16
    assert summary["update_step"] == 2
    assert summary["evals_this_session"] >= 2

    metrics_path = work_dir / "rl_metrics.jsonl"
    assert metrics_path.is_file()
    assert (work_dir / "best_deploy.pt").is_file()
    assert (work_dir / "latest_trainer_state.pt").is_file()
    assert (work_dir / "probe_batch.pt").is_file()
    assert (drive_dir / "rl_metrics.jsonl").is_file()
    assert (drive_dir / "latest_trainer_state.pt").is_file()

    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    u0_rows = [r for r in rows if int(r["update_step"]) == 0]
    upd_rows = [r for r in rows if int(r["update_step"]) > 0]
    assert len(u0_rows) == 1 and u0_rows[0]["eval_wr"] is not None
    assert [int(r["update_step"]) for r in upd_rows] == [1, 2]
    for r in upd_rows:
        assert r["watchdog_action"] != "halt"
        assert r["oracle_ev"] is not None and math.isfinite(float(r["oracle_ev"]))
        assert r["oracle_ev_pre"] is not None and math.isfinite(float(r["oracle_ev_pre"]))
        assert r["v_pub_ev"] is not None and math.isfinite(float(r["v_pub_ev"]))
        assert r["ref_kl"] is not None and float(r["ref_kl"]) >= 0.0

    # 3. Compare RolloutCollector(cpp_envpool, cpp_use_python_deals=True) vs cpu_workers
    #    AND directly verify z == z_ref => ref_kl < 1e-7 on CSRVariableLengthPPOTrainer!
    torch.manual_seed(555)
    model_tr = DanKSv4Net(tiny_cfg, deploy_only=False).to(dev_str)
    ref_tr = DanKSv4Net(tiny_cfg, deploy_only=True)
    ref_tr.load_state_dict(model_tr.deploy_state_dict(), strict=True)
    ref_tr.eval()

    col_cfg_common: dict[str, Any] = dict(
        num_workers=2,
        envs_per_worker=1,
        server_device=dev_str,
        target_wild_grad_ratio=0.50,
        fabledan_vaccine_prob=0.0,
        enable_fabledan_vaccine=False,
        v4_current_temperature=0.80,
        hco_avg_temperature=0.70,
        hco_winner_temperature=0.25,
        pfsp_opp_temperature=0.0,
        pfsp_server_slots=2,
        seed=20261208,
    )
    with RolloutCollector(
        current_model=model_tr,
        model_config=tiny_cfg,
        config=RolloutConfig(
            backend="cpp_envpool",
            cpp_num_envs=6,
            cpp_num_threads=2,
            cpp_use_python_deals=True,
            **col_cfg_common,
        ),
    ) as col_cpp:
        assert col_cpp.effective_backend == "cpp_envpool"
        buf_cpp, stats_cpp = col_cpp.collect(
            6, oracle_model=model_tr, oracle_device=dev_str, episode_id_start=0
        )

    with RolloutCollector(
        current_model=model_tr,
        model_config=tiny_cfg,
        config=RolloutConfig(backend="cpu_workers", **col_cfg_common),
    ) as col_py:
        assert col_py.effective_backend == "cpu_workers"
        buf_py, stats_py = col_py.collect(
            6, oracle_model=model_tr, oracle_device=dev_str, episode_id_start=0
        )

    for label, buf, stats in (("cpp_envpool", buf_cpp, stats_cpp), ("cpu_workers", buf_py, stats_py)):
        assert stats["games"] == 6, label
        assert 0.0 <= float(stats["wild_traj_ratio"]) <= 1.0, label
        assert len(buf) > 0, label
        assert buf.state_feats is not None and buf.state_feats.shape[1] == STATE_DIM
        assert buf.flat_actions is not None and buf.flat_actions.shape[1] == ACTION_DIM
        assert buf.full_state is not None and buf.full_state.shape[1] == FULL_STATE_DIM
        assert buf.history is not None and buf.history.shape[1:] == (HISTORY_LEN, HISTORY_DIM)
        assert buf.lengths is not None and buf.decision_mask is not None
        assert np.array_equal(buf.decision_mask, buf.lengths > 1)
        assert buf.advantages is not None and np.isfinite(buf.advantages).all()
        assert buf.returns is not None and np.isfinite(buf.returns).all()
        assert buf.old_logp is not None and np.isfinite(buf.old_logp).all()

    # Direct z == z_ref => ref_kl < 1e-7 check on trainer over real cpp_envpool buffer
    assert buf_cpp.advantages is not None
    buf_cpp.advantages[:] = 0.0
    trainer_id = CSRVariableLengthPPOTrainer(
        model_tr,
        config=PPOConfig(
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=1,
            ent_coef=0.0,
            belief_coef=0.0,
            v_pub_coef=0.0,
            critic_coef=0.0,
            ref_kl_coef=0.025,
            ref_kl_fwd_weight=0.20,
            target_kl=None,
            max_action_tokens=100_000,
            max_steps_per_minibatch=10_000,
            use_amp=torch.cuda.is_available(),
            amp_dtype="auto",
            cache_ref_log_probs=True,
            shuffle_minibatches=False,
        ),
        device=dev_str,
        ref_model=ref_tr,
    )
    res_id = trainer_id.update(buf_cpp)
    assert res_id.is_finite is True
    assert 0.0 <= res_id.ref_kl < 1e-7, f"Expected z==z_ref => ref_kl < 1e-7, got {res_id.ref_kl}"
    assert 0.0 <= res_id.ref_kl_rev < 1e-7, f"ref_kl_rev={res_id.ref_kl_rev}"
    assert 0.0 <= res_id.ref_kl_fwd < 1e-7, f"ref_kl_fwd={res_id.ref_kl_fwd}"

    # 4. DANKS_V4_DISABLE_CPP=1 clean automatic fallback to legacy backend
    monkeypatch.setenv("DANKS_V4_DISABLE_CPP", "1")
    assert native_bridge.is_native_available() is False
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        with RolloutCollector(
            current_model=model_tr,
            model_config=tiny_cfg,
            config=RolloutConfig(
                backend="cpp_envpool",
                num_workers=1,
                envs_per_worker=1,
                server_device="cpu",
                fabledan_vaccine_prob=0.0,
                enable_fabledan_vaccine=False,
                pfsp_server_slots=1,
                seed=20261209,
            ),
        ) as col_fb:
            assert col_fb.effective_backend == "cpu_workers"
            buf_fb, stats_fb = col_fb.collect(
                2, oracle_model=model_tr, oracle_device=dev_str, episode_id_start=100
            )
    assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert stats_fb["games"] == 2
    assert len(buf_fb) > 0
    assert buf_fb.advantages is not None and np.isfinite(buf_fb.advantages).all()

    monkeypatch.delenv("DANKS_V4_DISABLE_CPP", raising=False)
    assert native_bridge.is_native_available() is True
    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# L5 Test 4: T4 FP16 GradScaler + GPUBatchRunner + VectorizedEnvPool Smoke
# ---------------------------------------------------------------------------


def test_l5_t4_fp16_gradscaler_and_gpu_runner_smoke() -> None:
    """Verify FP16 GPUBatchRunner (+ FableDan slot 7) + FP16 GradScaler PPO Trainer on CUDA."""
    _assert_no_v3_or_newret_loaded()
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable; skipping T4 FP16 GradScaler + GPUBatchRunner smoke")

    cpp = native_bridge.require_native_module()
    tiny_cfg = _tiny_model_config()
    torch.manual_seed(20261208)
    model = DanKSv4Net(tiny_cfg, deploy_only=False).to("cuda")
    ref_model = DanKSv4Net(tiny_cfg, deploy_only=True)
    ref_model.load_state_dict(model.deploy_state_dict(), strict=True)
    ref_model.eval()

    fable_ok = fabledan_assets_available()

    def _make_mixed_specs(ep_start: int, n_games: int) -> list[dict[str, Any]]:
        specs: list[dict[str, Any]] = []
        for i in range(n_games):
            eid = ep_start + i
            m = i % 4
            if m == 0:
                specs.append(
                    {
                        "episode_id": eid,
                        "seed": 700_000 + eid,
                        "partner_mode": PARTNER_MODE_WILD,
                        "regime_id": REGIME_WILD_HCO,
                        "opponent_bucket": OPP_BUCKET_HCO_WINNER,
                        "is_vaccine": 0,
                        "record_seat_mask": 0b0001,
                        "seat_slot_id": [
                            SLOT_V4_CURRENT,
                            SLOT_V4_HCO_WINNER,
                            SLOT_V4_HCO_AVG,
                            SLOT_V4_HCO_WINNER,
                        ],
                        "seat_temp": [0.80, 0.25, 0.70, 0.25],
                    }
                )
            elif m == 1 and fable_ok:
                specs.append(
                    {
                        "episode_id": eid,
                        "seed": 700_000 + eid,
                        "partner_mode": PARTNER_MODE_WILD,
                        "regime_id": REGIME_WILD_FABLEDAN,
                        "opponent_bucket": OPP_BUCKET_FABLEDAN,
                        "is_vaccine": 1,
                        "record_seat_mask": 0b0001,
                        "seat_slot_id": [
                            SLOT_V4_CURRENT,
                            SLOT_FABLEDAN,
                            SLOT_V4_HCO_AVG,
                            SLOT_FABLEDAN,
                        ],
                        "seat_temp": [0.80, 0.08, 0.70, 0.08],
                    }
                )
            elif m == 2 and fable_ok:
                specs.append(
                    {
                        "episode_id": eid,
                        "seed": 700_000 + eid,
                        "partner_mode": PARTNER_MODE_SELFPLAY,
                        "regime_id": REGIME_SP_FABLEDAN,
                        "opponent_bucket": OPP_BUCKET_FABLEDAN,
                        "is_vaccine": 1,
                        "record_seat_mask": 0b0101,
                        "seat_slot_id": [
                            SLOT_V4_CURRENT,
                            SLOT_FABLEDAN,
                            SLOT_V4_CURRENT,
                            SLOT_FABLEDAN,
                        ],
                        "seat_temp": [0.80, 0.08, 0.80, 0.08],
                    }
                )
            else:
                specs.append(
                    {
                        "episode_id": eid,
                        "seed": 700_000 + eid,
                        "partner_mode": PARTNER_MODE_SELFPLAY,
                        "regime_id": REGIME_SP_PFSP,
                        "opponent_bucket": OPP_BUCKET_PFSP_HIST,
                        "is_vaccine": 0,
                        "record_seat_mask": 0b0101,
                        "seat_slot_id": [
                            SLOT_V4_CURRENT,
                            SLOT_PFSP_0,
                            SLOT_V4_CURRENT,
                            SLOT_PFSP_0,
                        ],
                        "seat_temp": [0.80, 0.0, 0.80, 0.0],
                    }
                )
        return specs

    trainer = CSRVariableLengthPPOTrainer(
        model,
        config=PPOConfig(
            actor_lr=4e-5,
            v_pub_lr=2e-4,
            critic_lr=2e-4,
            ppo_epochs=2,
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ref_kl_coef=0.025,
            ref_kl_fwd_weight=0.20,
            logit_l2_coef=1e-4,
            max_action_tokens=8192,
            max_steps_per_minibatch=256,
            target_kl=None,
            use_amp=True,
            amp_dtype="float16",
            cache_ref_log_probs=True,
        ),
        device="cuda",
        ref_model=ref_model,
    )
    assert trainer.amp_enabled is True
    assert trainer.amp_torch_dtype == torch.float16
    assert trainer.scaler_enabled is True
    assert trainer.scaler.is_enabled() is True

    with GPUBatchRunner(
        model_config=tiny_cfg,
        initial_v4_slots={
            "v4_current": model,
            "v4_hco_avg": model,
            "v4_hco_winner": model,
            "v4_pfsp_0": model,
        },
        device="cuda",
        max_batch=32,
        max_actions_per_batch=32768,
        fable_max_unique_per_batch=16384,
        enable_fabledan=fable_ok,
        amp_dtype="fp16",
        seed=20261208,
    ) as runner, cpp.VectorizedEnvPool(
        num_envs=12, num_threads=2, max_actions_per_batch=32768
    ) as pool:
        assert runner.amp_dtype == torch.float16
        assert runner.amp_enabled is True

        for wave_idx in range(2):
            specs = _make_mixed_specs(wave_idx * 12, 12)
            pool.start_episodes(specs)
            run_stats = runner.run_pool(pool, min_batch=8, max_wait_us=200)
            packed, summaries = pool.drain_completed_rollout()

            assert len(summaries) == 12
            assert run_stats["v4_batches"] > 0
            assert run_stats["v4_requests"] > 0
            if fable_ok:
                assert run_stats["fabledan_batches"] > 0
                assert run_stats["fabledan_requests"] > 0
            assert packed is not None
            assert np.isfinite(packed["old_logp"]).all(), "Non-finite old_logp under FP16 runner"
            assert np.isfinite(packed["state_feats"]).all()
            assert np.isfinite(packed["flat_actions"]).all()

            # Direct FP16 logits finiteness audit on a slice from this wave
            k_chk = min(8, int(packed["lengths"].shape[0]))
            n_tok_chk = int(packed["lengths"][:k_chk].sum())
            offs_chk = np.zeros((k_chk + 1,), dtype=np.int64)
            np.cumsum(packed["lengths"][:k_chk], out=offs_chk[1:])
            with torch.inference_mode(), torch.amp.autocast(
                device_type="cuda", dtype=torch.float16, enabled=True
            ):
                pub_chk = model.forward_public(
                    torch.from_numpy(packed["state_feats"][:k_chk]).to("cuda"),
                    torch.from_numpy(packed["history"][:k_chk]).to("cuda"),
                    torch.from_numpy(packed["flat_actions"][:n_tok_chk]).to("cuda"),
                    torch.from_numpy(offs_chk).to("cuda"),
                    return_belief=False,
                )
            assert bool(torch.isfinite(pub_chk.flat_logits).all().item()), (
                "Non-finite FP16 forward_public logits!"
            )

            buf = _packed_to_buffer(packed)
            backfill_oracle_values(buf, model, device="cuda", batch_size=512)
            buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95)
            assert buf.advantages is not None and np.isfinite(buf.advantages).all()
            assert buf.returns is not None and np.isfinite(buf.returns).all()

            upd = trainer.update(buf)
            assert upd.is_finite is True, f"FP16 PPO update non-finite: {upd.non_finite_reason}"
            assert upd.watchdog_decision.action != "halt", (
                f"Spurious Watchdog halt under FP16 GradScaler: {upd.watchdog_decision.triggers}"
            )
            for field_name in (
                "policy_loss",
                "critic_loss",
                "v_pub_loss",
                "belief_loss",
                "norm_entropy",
                "approx_kl",
                "ref_kl",
            ):
                assert math.isfinite(float(getattr(upd, field_name))), (
                    f"Non-finite {field_name}={getattr(upd, field_name)!r}"
                )
            assert trainer.scaler.get_scale() > 0.0

            # In-place GPU hot weight reload into GPUBatchRunner slot 0
            runner.update_slot_weights("v4_current", model)

        runner_stats = runner.get_stats()
        assert runner_stats["amp_dtype"] == "float16"
        assert runner_stats["weight_updates"] == 2
        if fable_ok:
            assert runner_stats["fabledan_enabled"] is True
            assert runner_stats["fabledan_requests"] > 0

    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# L5 Regression Tests: AMP Contract, FP32 Rollout/Eval Defaults, Greedy FableDan,
# and Safe External cpp_runner Reuse
# ---------------------------------------------------------------------------


def test_l5_amp_resolution_contract_runner_and_fabledan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify GPUBatchRunner & BatchedTorchFableModel unify AMP resolution via amp_utils."""
    _assert_no_v3_or_newret_loaded()

    cpu_dev = torch.device("cpu")
    cuda_dev = torch.device("cuda")
    fable_dummy = BatchedTorchFableModel.__new__(BatchedTorchFableModel)

    # 1. CPU ALWAYS stays float32 / amp_enabled=False even when fp16 or bf16 is requested
    for req in (
        None,
        "auto",
        "fp32",
        "float32",
        "bf16",
        "bfloat16",
        "fp16",
        "float16",
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        assert runner_resolve_amp_dtype(cpu_dev, req) == (torch.float32, False), (
            f"GPUBatchRunner CPU failed for {req!r}"
        )
        assert fable_dummy._resolve_amp_dtype(cpu_dev, req) == torch.float32, (
            f"BatchedTorchFableModel CPU failed for {req!r}"
        )

    # Live GPUBatchRunner on CPU with amp_dtype="fp16" must resolve to (float32, False)
    tiny_cfg = _tiny_model_config()
    net = _make_seeded_model(tiny_cfg, seed=71, deploy_only=True)
    with GPUBatchRunner(
        model_config=tiny_cfg,
        initial_v4_slots={"v4_current": net},
        device="cpu",
        max_batch=8,
        amp_dtype="fp16",
    ) as cpu_runner:
        assert cpu_runner.amp_dtype == torch.float32
        assert cpu_runner.amp_enabled is False

    # 2. Mocked Turing/T4 sm_75: auto & explicit bf16 both fall back cleanly to FP16
    monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev: (7, 5))
    assert runner_resolve_amp_dtype(cuda_dev, None) == (torch.float16, True)
    assert runner_resolve_amp_dtype(cuda_dev, "auto") == (torch.float16, True)
    assert runner_resolve_amp_dtype(cuda_dev, "fp32") == (torch.float32, False)
    assert runner_resolve_amp_dtype(cuda_dev, torch.float32) == (torch.float32, False)
    assert runner_resolve_amp_dtype(cuda_dev, "fp16") == (torch.float16, True)
    assert fable_dummy._resolve_amp_dtype(cuda_dev, None) == torch.float16
    assert fable_dummy._resolve_amp_dtype(cuda_dev, "auto") == torch.float16
    assert fable_dummy._resolve_amp_dtype(cuda_dev, torch.float32) == torch.float32

    for bf16_req in ("bf16", "bfloat16", torch.bfloat16):
        with warnings.catch_warnings(record=True) as w_run:
            warnings.simplefilter("always")
            res_run = runner_resolve_amp_dtype(cuda_dev, bf16_req)
        assert res_run == (torch.float16, True), f"T4 runner {bf16_req!r} -> {res_run!r}"
        assert any(issubclass(w.category, RuntimeWarning) for w in w_run)

        with warnings.catch_warnings(record=True) as w_fb:
            warnings.simplefilter("always")
            res_fb = fable_dummy._resolve_amp_dtype(cuda_dev, bf16_req)
        assert res_fb == torch.float16, f"T4 fabledan {bf16_req!r} -> {res_fb!r}"
        assert any(issubclass(w.category, RuntimeWarning) for w in w_fb)

    if torch.cuda.is_available():
        with warnings.catch_warnings(record=True) as w_live:
            warnings.simplefilter("always")
            with GPUBatchRunner(
                model_config=tiny_cfg,
                initial_v4_slots={"v4_current": net},
                device="cuda",
                max_batch=8,
                amp_dtype="bf16",
            ) as t4_runner:
                assert t4_runner.amp_dtype == torch.float16
                assert t4_runner.amp_enabled is True
        assert any(issubclass(w.category, RuntimeWarning) for w in w_live)

    # 3. Mocked L4 sm_89: native hardware BF16
    monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev: (8, 9))
    assert runner_resolve_amp_dtype(cuda_dev, "auto") == (torch.bfloat16, True)
    assert runner_resolve_amp_dtype(cuda_dev, "bf16") == (torch.bfloat16, True)
    assert runner_resolve_amp_dtype(cuda_dev, "fp16") == (torch.float16, True)
    assert fable_dummy._resolve_amp_dtype(cuda_dev, "auto") == torch.bfloat16
    assert fable_dummy._resolve_amp_dtype(cuda_dev, torch.bfloat16) == torch.bfloat16

    # 4. Invalid inputs preserve ValueError / TypeError behavior
    with pytest.raises(ValueError):
        runner_resolve_amp_dtype(cpu_dev, torch.int32)
    with pytest.raises(ValueError):
        runner_resolve_amp_dtype(cpu_dev, "fp8")
    with pytest.raises(TypeError):
        runner_resolve_amp_dtype(cpu_dev, 123)  # type: ignore[arg-type]

    _assert_no_v3_or_newret_loaded()


def test_l5_default_fp32_rollout_eval_and_use_amp_false_enforcement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify FP32 rollout/eval defaults, CLI flags, and cfg.use_amp=False enforcement."""
    _assert_no_v3_or_newret_loaded()
    native_bridge.require_native_module()

    # 1. Defaults across RolloutConfig, run_tier1_online_eval, RLTrainConfig, and all 7 presets
    assert RolloutConfig().cpp_amp_dtype == "fp32"
    assert inspect.signature(run_tier1_online_eval).parameters["amp_dtype"].default == "fp32"

    default_rl = RLTrainConfig()
    assert default_rl.amp_dtype == "auto"
    assert default_rl.cpp_rollout_amp_dtype == "fp32"
    assert default_rl.eval_amp_dtype == "fp32"

    for preset_name in (
        "smoke_local",
        "phase25_l4_50k",
        "phase3_l4_500k",
        "phase3_l4_1m",
        "phase3_l4_v2_500k",
        "phase3_l4_gen2_500k",
        "phase3_l4_gen2b_500k",
    ):
        p_cfg = make_preset_config(preset_name)
        assert p_cfg.cpp_rollout_amp_dtype == "fp32", preset_name
        assert p_cfg.eval_amp_dtype == "fp32", preset_name

    # 2. Optional CLI flags wire cleanly
    cli_cfg = config_from_cli_args(
        [
            "--preset",
            "phase25_l4_50k",
            "--cpp-rollout-amp-dtype",
            "bf16",
            "--eval-amp-dtype",
            "fp16",
        ]
    )
    assert cli_cfg.cpp_rollout_amp_dtype == "bf16"
    assert cli_cfg.eval_amp_dtype == "fp16"
    assert cli_cfg.amp_dtype == "auto"

    # 3. Runtime enforcement of cfg.use_amp=False (even if cpp_rollout_amp_dtype & eval_amp_dtype are set!)
    tiny_cfg = _tiny_model_config()
    bc_path = tmp_path / "bc.pt"
    _make_seeded_model(tiny_cfg, seed=81, deploy_only=True).export_deploy_checkpoint(bc_path)

    observed_rollout_amp: list[str] = []
    observed_eval_amp: list[Any] = []

    orig_collector_init = RolloutCollector.__init__

    def _spy_collector_init(self: RolloutCollector, *args: Any, **kwargs: Any) -> None:
        cfg_arg = kwargs.get("config")
        if cfg_arg is not None:
            observed_rollout_amp.append(str(cfg_arg.cpp_amp_dtype))
        orig_collector_init(self, *args, **kwargs)

    orig_tier1 = train_rl_v4_mod.run_tier1_online_eval

    def _spy_tier1(*args: Any, **kwargs: Any) -> dict[str, Any]:
        observed_eval_amp.append(kwargs.get("amp_dtype"))
        return orig_tier1(*args, **kwargs)

    monkeypatch.setattr(RolloutCollector, "__init__", _spy_collector_init)
    monkeypatch.setattr(train_rl_v4_mod, "run_tier1_online_eval", _spy_tier1)

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_no_amp = make_preset_config("smoke_local")
    cfg_no_amp.work_dir = str(tmp_path / "work_no_amp")
    cfg_no_amp.bc_init = str(bc_path)
    cfg_no_amp.target_games = 4
    cfg_no_amp.games_per_update = 4
    cfg_no_amp.eval_every_games = 4
    cfg_no_amp.eval_pairs = 1
    cfg_no_amp.milestone_every_games = 999
    cfg_no_amp.backend = "cpp_envpool"
    cfg_no_amp.cpp_num_threads = 2
    cfg_no_amp.skip_native_parity_guard = True
    cfg_no_amp.eval_at_step_zero = True
    cfg_no_amp.eval_fabledan = False
    cfg_no_amp.eval_canary = False
    cfg_no_amp.eval_blind = False
    cfg_no_amp.device = dev_str
    cfg_no_amp.use_amp = False
    cfg_no_amp.cpp_rollout_amp_dtype = "bf16"
    cfg_no_amp.eval_amp_dtype = "fp16"

    summary = run_rl_training(cfg_no_amp)
    assert summary["halted"] is False
    assert observed_rollout_amp == ["fp32"]
    # Both u=0 and periodic Tier-1 eval calls MUST receive "fp32" when use_amp=False!
    assert len(observed_eval_amp) == 2
    assert observed_eval_amp == ["fp32", "fp32"]

    # 4. On CUDA with use_amp=True, explicit overrides propagate to both rollout and eval
    if torch.cuda.is_available():
        observed_rollout_amp.clear()
        observed_eval_amp.clear()
        cfg_with_amp = make_preset_config("smoke_local")
        cfg_with_amp.work_dir = str(tmp_path / "work_with_amp")
        cfg_with_amp.bc_init = str(bc_path)
        cfg_with_amp.target_games = 4
        cfg_with_amp.games_per_update = 4
        cfg_with_amp.eval_every_games = 4
        cfg_with_amp.eval_pairs = 1
        cfg_with_amp.milestone_every_games = 999
        cfg_with_amp.backend = "cpp_envpool"
        cfg_with_amp.cpp_num_threads = 2
        cfg_with_amp.skip_native_parity_guard = True
        cfg_with_amp.eval_at_step_zero = True
        cfg_with_amp.eval_fabledan = False
        cfg_with_amp.eval_canary = False
        cfg_with_amp.eval_blind = False
        cfg_with_amp.device = "cuda"
        cfg_with_amp.use_amp = True
        cfg_with_amp.cpp_rollout_amp_dtype = "fp16"
        cfg_with_amp.eval_amp_dtype = "fp16"

        summary_amp = run_rl_training(cfg_with_amp)
        assert summary_amp["halted"] is False
        assert observed_rollout_amp == ["fp16"]
        assert observed_eval_amp == ["fp16", "fp16"]

    _assert_no_v3_or_newret_loaded()


def test_l5_fabledan_greedy_fast_path_skips_torch_unique(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All-greedy FableDan batches must skip torch.unique (zero-sync segment_argmax fast path)."""
    _assert_no_v3_or_newret_loaded()
    if not fabledan_assets_available():
        pytest.skip("FableDan external assets not found on this machine")

    cpp = native_bridge.require_native_module()
    tiny_cfg = _tiny_model_config()
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    net = _make_seeded_model(tiny_cfg, seed=91, deploy_only=True)

    greedy_specs = [
        {
            "episode_id": i,
            "seed": 880_000 + i,
            "partner_mode": PARTNER_MODE_SELFPLAY,
            "regime_id": REGIME_SP_FABLEDAN,
            "opponent_bucket": OPP_BUCKET_FABLEDAN,
            "is_vaccine": 1,
            "record_seat_mask": 0,
            "seat_slot_id": [SLOT_V4_CURRENT, SLOT_FABLEDAN, SLOT_V4_CURRENT, SLOT_FABLEDAN],
            "seat_temp": [0.0, 0.0, 0.0, 0.0],
        }
        for i in range(4)
    ]

    def _forbid_torch_unique(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "torch.unique must NOT be called on all-greedy FableDan batches!"
        )

    with GPUBatchRunner(
        model_config=tiny_cfg,
        initial_v4_slots={"v4_current": net},
        device=dev_str,
        max_batch=16,
        max_actions_per_batch=32768,
        fable_max_unique_per_batch=16384,
        enable_fabledan=True,
        amp_dtype="fp32",
        seed=20261208,
    ) as runner, cpp.VectorizedEnvPool(
        num_envs=4, num_threads=2, max_actions_per_batch=32768
    ) as pool:
        # 1. Greedy FableDan batch MUST NOT invoke torch.unique!
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(torch, "unique", _forbid_torch_unique)
            pool.start_episodes(greedy_specs)
            greedy_stats = runner.run_pool(pool, min_batch=4, max_wait_us=200)
            _, greedy_sums = pool.drain_completed_rollout()

        assert len(greedy_sums) == 4
        assert greedy_stats["fabledan_batches"] > 0
        assert greedy_stats["fabledan_requests"] > 0

        # 2. Stochastic FableDan batch (T=0.08) still exercises semantic dedup & Top-3 Boltzmann cleanly
        stoch_specs = [
            {
                **spec,
                "episode_id": 100 + idx,
                "seat_temp": [0.0, 0.08, 0.0, 0.08],
            }
            for idx, spec in enumerate(greedy_specs[:2])
        ]
        unique_calls = {"n": 0}
        orig_unique = torch.unique

        def _spy_unique(*args: Any, **kwargs: Any) -> Any:
            unique_calls["n"] += 1
            return orig_unique(*args, **kwargs)

        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(torch, "unique", _spy_unique)
            pool.start_episodes(stoch_specs)
            stoch_stats = runner.run_pool(pool, min_batch=2, max_wait_us=200)
            _, stoch_sums = pool.drain_completed_rollout()

        assert len(stoch_sums) == 2
        assert stoch_stats["fabledan_batches"] > 0
        assert unique_calls["n"] > 0

    _assert_no_v3_or_newret_loaded()


def test_l5_tier1_eval_external_cpp_runner_slot_preservation_and_fabledan_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """External cpp_runner reuse must preserve SLOT_PFSP_0 weights and guard enable_fabledan=False."""
    _assert_no_v3_or_newret_loaded()
    native_bridge.require_native_module()

    tiny_cfg = _tiny_model_config()
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"

    # Distinct initial runner weights (including SLOT_PFSP_0 which aliases v4_baseline!)
    orig_cur = _make_seeded_model(tiny_cfg, seed=1001, deploy_only=True)
    orig_avg = _make_seeded_model(tiny_cfg, seed=1002, deploy_only=True)
    orig_win = _make_seeded_model(tiny_cfg, seed=1003, deploy_only=True)
    orig_pfsp0 = _make_seeded_model(tiny_cfg, seed=1004, deploy_only=True)

    # Distinct eval weights (especially eval_base -> overwrites slot 3 during eval!)
    eval_cur = _make_seeded_model(tiny_cfg, seed=2001, deploy_only=True)
    eval_avg = _make_seeded_model(tiny_cfg, seed=2002, deploy_only=True)
    eval_win = _make_seeded_model(tiny_cfg, seed=2003, deploy_only=True)
    eval_base = _make_seeded_model(tiny_cfg, seed=2004, deploy_only=True)

    with GPUBatchRunner(
        model_config=tiny_cfg,
        initial_v4_slots={
            "v4_current": orig_cur,
            "v4_hco_avg": orig_avg,
            "v4_hco_winner": orig_win,
            "v4_pfsp_0": orig_pfsp0,
        },
        device=dev_str,
        max_batch=16,
        max_actions_per_batch=32768,
        enable_fabledan=False,
        amp_dtype="fp32",
        seed=20261208,
    ) as runner:
        def _snapshot_slots() -> dict[int, dict[str, torch.Tensor]]:
            return {
                sid: {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                for sid, net in runner._v4_models.items()
            }

        before_snap = _snapshot_slots()
        assert SLOT_PFSP_0 in before_snap

        # Verify eval_base truly differs from orig_pfsp0
        eval_base_sd = eval_base.deploy_state_dict()
        assert any(
            not torch.equal(before_snap[SLOT_PFSP_0][k], eval_base_sd[k])
            for k in before_snap[SLOT_PFSP_0]
        )

        # 1. Normal external cpp_runner eval: MUST restore SLOT_PFSP_0 and slots 0..2 bit-identically!
        rep = run_tier1_online_eval(
            current_model=eval_cur,
            hco_avg_model=eval_avg,
            hco_winner_model=eval_win,
            baseline_model=eval_base,
            model_config=tiny_cfg,
            n_pairs=1,
            n_pairs_baseline=1,
            hco_avg_temperature=0.0,
            run_fabledan=False,
            run_canary_9=False,
            run_blind=False,
            backend="cpp_envpool",
            server_device=dev_str,
            amp_dtype="fp32",
            cpp_num_threads=2,
            cpp_runner=runner,
            bootstrap_B=100,
        )
        assert rep["eval_backend"] == "cpp_envpool"
        assert rep["team_vs_baseline"] is not None

        after_snap = _snapshot_slots()
        for sid, orig_sd in before_snap.items():
            for k, orig_t in orig_sd.items():
                assert torch.equal(after_snap[sid][k], orig_t), (
                    f"External cpp_runner slot {sid} key {k!r} was clobbered after Tier-1 eval!"
                )

        # 2. Exception during run_pool: finally MUST still restore SLOT_PFSP_0 and slots 0..2!
        with monkeypatch.context() as mp_ctx:
            def _boom(*args: Any, **kwargs: Any) -> Any:
                raise RuntimeError("injected_run_pool_failure")

            mp_ctx.setattr(runner, "run_pool", _boom)
            with pytest.raises(RuntimeError, match="injected_run_pool_failure"):
                run_tier1_online_eval(
                    current_model=eval_cur,
                    hco_avg_model=eval_avg,
                    hco_winner_model=eval_win,
                    baseline_model=eval_base,
                    model_config=tiny_cfg,
                    n_pairs=1,
                    n_pairs_baseline=1,
                    run_fabledan=False,
                    run_canary_9=False,
                    run_blind=False,
                    backend="cpp_envpool",
                    server_device=dev_str,
                    amp_dtype="fp32",
                    cpp_num_threads=2,
                    cpp_runner=runner,
                    bootstrap_B=100,
                )

        after_err_snap = _snapshot_slots()
        for sid, orig_sd in before_snap.items():
            for k, orig_t in orig_sd.items():
                assert torch.equal(after_err_snap[sid][k], orig_t), (
                    f"External cpp_runner slot {sid} key {k!r} not restored after exception!"
                )

        # 3. enable_fabledan=False with FableDan matchups MUST raise ValueError immediately!
        with monkeypatch.context() as mp_ctx:
            mp_ctx.setattr(eval_arena_mod, "fabledan_assets_available", lambda **_kw: True)
            with pytest.raises(
                ValueError,
                match=r"External cpp_runner has enable_fabledan=False, but Tier-1 eval requires FableDan matchups\.",
            ):
                run_tier1_online_eval(
                    current_model=eval_cur,
                    hco_avg_model=eval_avg,
                    hco_winner_model=eval_win,
                    baseline_model=eval_base,
                    model_config=tiny_cfg,
                    n_pairs=1,
                    n_pairs_fabledan=1,
                    n_pairs_wild_fabledan=1,
                    run_fabledan=True,
                    run_canary_9=False,
                    run_blind=False,
                    backend="cpp_envpool",
                    server_device=dev_str,
                    amp_dtype="fp32",
                    cpp_num_threads=2,
                    cpp_runner=runner,
                    bootstrap_B=100,
                )

        after_guard_snap = _snapshot_slots()
        for sid, orig_sd in before_snap.items():
            for k, orig_t in orig_sd.items():
                assert torch.equal(after_guard_snap[sid][k], orig_t)

    _assert_no_v3_or_newret_loaded()


def test_l5_v45_league_fcp_partner_rotation_style_shaping_and_exploiter_zero_wild() -> None:
    """Verify C++20 RolloutCollector FCP league_partner_models hot-reload of SLOT_V4_HCO_AVG,
    aggro/control style shaping on real games, and exploiter target_wild_grad_ratio=0.0 zero-NaN."""
    _assert_no_v3_or_newret_loaded()
    native_bridge.require_native_module()

    tiny_cfg = _tiny_model_config()
    dev_str = "cuda" if torch.cuda.is_available() else "cpu"

    cur_model = _make_seeded_model(tiny_cfg, seed=5101, deploy_only=False).to(dev_str)
    hco_avg_net = _make_seeded_model(tiny_cfg, seed=5102, deploy_only=True)
    partner_aggro_net = _make_seeded_model(tiny_cfg, seed=5103, deploy_only=True)
    partner_ctrl_net = _make_seeded_model(tiny_cfg, seed=5104, deploy_only=True)

    expected_sds: dict[str, dict[str, torch.Tensor]] = {
        "hco_avg": hco_avg_net.deploy_state_dict(),
        "partner_aggro": partner_aggro_net.deploy_state_dict(),
        "partner_control": partner_ctrl_net.deploy_state_dict(),
    }

    # 1. FCP league_partner_models rotation on SLOT_V4_HCO_AVG (cpp_envpool)
    rcfg_fcp = RolloutConfig(
        backend="cpp_envpool",
        cpp_num_envs=4,
        cpp_num_threads=2,
        server_device=dev_str,
        target_wild_grad_ratio=1.0,  # guarantee wild games on every batch
        fabledan_vaccine_prob=0.0,
        enable_fabledan_vaccine=False,
        pfsp_server_slots=2,
        league_partner_prob=0.50,
        style_profile="balanced",
        seed=20261210,
    )
    seen_partners: set[str] = set()
    with RolloutCollector(
        current_model=cur_model,
        model_config=tiny_cfg,
        hco_avg_model=hco_avg_net,
        league_partner_models=[
            ("partner_aggro", partner_aggro_net.deploy_state_dict(), 0.35),
            ("partner_control", partner_ctrl_net.deploy_state_dict(), 0.35),
        ],
        config=rcfg_fcp,
    ) as collector:
        assert collector.effective_backend == "cpp_envpool"
        assert collector._cpp_runner is not None
        for b_idx in range(16):
            buf, stats = collector.collect(
                2,
                oracle_model=cur_model,
                oracle_device=dev_str,
                episode_id_start=b_idx * 2,
            )
            pname = str(stats["active_wild_partner_name"])
            assert pname in expected_sds
            seen_partners.add(pname)
            assert stats["shaping_abs_mean"] == 0.0
            assert buf.advantages is not None and np.isfinite(buf.advantages).all()

            # Verify SLOT_V4_HCO_AVG on _cpp_runner matches active partner weights bit-identically!
            slot_sd = collector._cpp_runner._v4_models[SLOT_V4_HCO_AVG].state_dict()
            for k, exp_t in expected_sds[pname].items():
                assert torch.equal(slot_sd[k].detach().cpu(), exp_t), (
                    f"SLOT_V4_HCO_AVG mismatch for active partner {pname!r} on key {k!r}"
                )
            if len(seen_partners) == 3:
                break

    assert "hco_avg" in seen_partners, f"Expected hco_avg in FCP rotation, got {seen_partners}"
    assert seen_partners & {"partner_aggro", "partner_control"}, (
        f"Expected league partner in FCP rotation, got {seen_partners}"
    )

    # 2. Style shaping ("aggro" and "control") on real C++ EnvPool rollouts -> finite non-zero shaping
    for style_name in ("aggro", "control"):
        rcfg_st = RolloutConfig(
            backend="cpp_envpool",
            cpp_num_envs=4,
            cpp_num_threads=2,
            server_device=dev_str,
            target_wild_grad_ratio=0.50,
            fabledan_vaccine_prob=0.0,
            enable_fabledan_vaccine=False,
            pfsp_server_slots=2,
            style_profile=style_name,
            seed=20261211,
        )
        with RolloutCollector(
            current_model=cur_model,
            model_config=tiny_cfg,
            config=rcfg_st,
        ) as col_st:
            buf_st, st_stats = col_st.collect(
                6, oracle_model=cur_model, oracle_device=dev_str, episode_id_start=0
            )
        assert st_stats["style_profile"] == style_name
        assert st_stats["shaping_abs_mean"] > 0.0
        assert buf_st.reward is not None and np.isfinite(buf_st.reward).all()
        assert buf_st.advantages is not None and np.isfinite(buf_st.advantages).all()
        assert buf_st.returns is not None and np.isfinite(buf_st.returns).all()

    # 3. Exploiter target_wild_grad_ratio=0.0 -> zero wild steps, zero NaN across collector + PPOTrainer!
    rcfg_exp = RolloutConfig(
        backend="cpp_envpool",
        cpp_num_envs=6,
        cpp_num_threads=2,
        server_device=dev_str,
        target_wild_grad_ratio=0.0,
        fabledan_vaccine_prob=0.0,
        enable_fabledan_vaccine=False,
        pfsp_server_slots=2,
        style_profile="exploiter",
        normalize_adv_by_regime=True,
        seed=20261212,
    )
    with RolloutCollector(
        current_model=cur_model,
        model_config=tiny_cfg,
        league_partner_models=[("partner_aggro", partner_aggro_net, 0.35)],
        config=rcfg_exp,
    ) as col_exp:
        buf_exp, exp_stats = col_exp.collect(
            6, oracle_model=cur_model, oracle_device=dev_str, episode_id_start=0
        )

    assert exp_stats["wild_games"] == 0
    assert exp_stats["self_play_games"] == 6
    assert exp_stats["wild_traj_ratio"] == 0.0
    assert exp_stats["shaping_abs_mean"] == 0.0
    assert exp_stats["active_wild_partner_name"] == "none"
    assert buf_exp.partner_mode is not None
    assert int((buf_exp.partner_mode == PARTNER_MODE_WILD).sum()) == 0

    trainer_exp = CSRVariableLengthPPOTrainer(
        cur_model,
        config=PPOConfig(
            critic_warmup_updates=0,
            actor_lr_warmup_updates=0,
            ppo_epochs=2,
            v_pub_coef=0.5,
            normalize_adv_by_regime=True,
            use_amp=torch.cuda.is_available(),
            amp_dtype="auto",
        ),
        device=dev_str,
    )
    upd_exp = trainer_exp.update(buf_exp)
    assert upd_exp.is_finite is True
    assert upd_exp.num_wild_steps == 0
    assert upd_exp.v_pub_loss == 0.0
    assert upd_exp.v_pub_ev == 0.0
    assert upd_exp.v_pub_grad_norm == 0.0
    assert math.isfinite(upd_exp.policy_loss)
    assert math.isfinite(upd_exp.critic_loss)
    assert math.isfinite(upd_exp.oracle_ev)

    _assert_no_v3_or_newret_loaded()
