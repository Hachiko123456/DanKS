"""End-to-end CUDA tests for DanKS v5.0 Stage 2B:
  - M=4 Multi-World Determinized CRN collection (`collect_multiworld_crn_dataset`)
  - Arm B Unbiased Policy-Baseline Closed-Form Mirror Descent + Continuous BeliefHead
    update + strict `.detach()` isolation (`train_unbiased_cf_pi_step`)
  - Upgraded 7-Gate Anti-Regression Pareto Evaluator (`ParetoGateEvaluatorV5`) with real
    zero-copy `v46_r2_iter03_best_cand.pt`, real `room_blind_test_47.jsonl`, synthetic
    FableDan GPU model, and Model Soup interpolation (`interpolate_model_soup_v5`)
  - End-to-end CLI `train_counterfactual_pi_m4.py --smoke` (iter 1 + `--resume` iter 2)
    writing `cf_pi_metrics.jsonl`, `best_deploy.pt`, `run_state.json`, `final_summary.json`.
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

_THIS = Path(__file__).resolve()
_V5_ROOT = _THIS.parents[1]
_REPO_ROOT = _THIS.parents[3]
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
    HISTORY_DIM,
    HISTORY_LEN,
    SCHEMA_VERSION,
    STATE_DIM,
)
from DanKS_v5.model.fabledan_gpu import BatchedTorchFableModel  # noqa: E402
from DanKS_v5.model.network import (  # noqa: E402
    DanKSv5Net,
    ModelConfig,
    load_deploy_checkpoint,
)
from DanKS_v5.model.v46_adapter import V46ZeroCopyPolicyAdapter, load_v46_adapter  # noqa: E402
from DanKS_v5.rl.pareto_gate import (  # noqa: E402
    ParetoGateEvaluatorV5,
    ParetoGateThresholdsV5,
    compute_seven_gates,
    run_batched_policy_tables_v5,
    strip_raw_caches,
    verify_table_108_conservation,
)
from DanKS_v5.rl.train_counterfactual_pi_m4 import (  # noqa: E402
    SOUP_ALPHAS,
    build_v5_room_pool,
    collect_multiworld_crn_dataset,
    interpolate_model_soup_v5,
    train_unbiased_cf_pi_step,
)

V46_ITER03_CKPT = _REPO_ROOT / "runs" / "v46_cf_pi_eval" / "v46_r2_iter03_best_cand.pt"
BLIND_47_PATH = _V4_ROOT / "data_clean" / "room_blind_test_47.jsonl"
MANIFEST_PATH = _V4_ROOT / "data_clean" / "data_manifest.json"
CLI_SCRIPT = _V5_ROOT / "DanKS_v5" / "rl" / "train_counterfactual_pi_m4.py"


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_compact_v5(device: torch.device, seed: int = 101) -> DanKSv5Net:
    torch.manual_seed(seed)
    net = DanKSv5Net(ModelConfig.compact(), deploy_only=True).to(device)
    net.eval()
    return net


def _make_synthetic_fable_model(device: torch.device, seed: int = 7) -> BatchedTorchFableModel:
    cpp = native_bridge.require_native_module()
    vocab = int(cpp.FABLE_VOCAB)
    max_seq = int(cpp.FABLE_MAX_SEQ)
    feat_d = int(cpp.FABLE_FEAT_DIM)
    d_m, n_heads, qk_d, v_d = 32, 2, 16, 16
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {
        "__config__": np.array(
            [f"n_blocks=1", f"n_heads={n_heads}", f"qk_dim={qk_d}", f"v_dim={v_d}"]
        ),
        "token_emb.weight": rng.normal(0, 0.1, (vocab, d_m)).astype(np.float32),
        "rope_cos": np.ones((max_seq, qk_d // 2), dtype=np.float32),
        "rope_sin": np.zeros((max_seq, qk_d // 2), dtype=np.float32),
        "final_norm.weight": np.ones((d_m,), dtype=np.float32),
        "blocks.0.attn_norm.weight": np.ones((d_m,), dtype=np.float32),
        "blocks.0.attn.q_proj.weight": rng.normal(0, 0.1, (n_heads * qk_d, d_m)).astype(np.float32),
        "blocks.0.attn.k_proj.weight": rng.normal(0, 0.1, (n_heads * qk_d, d_m)).astype(np.float32),
        "blocks.0.attn.v_proj.weight": rng.normal(0, 0.1, (n_heads * v_d, d_m)).astype(np.float32),
        "blocks.0.attn.q_norm.weight": np.ones((qk_d,), dtype=np.float32),
        "blocks.0.attn.k_norm.weight": np.ones((qk_d,), dtype=np.float32),
        "blocks.0.attn.out_proj.weight": rng.normal(0, 0.1, (d_m, n_heads * v_d)).astype(np.float32),
        "blocks.0.ffn_norm.weight": np.ones((d_m,), dtype=np.float32),
        "blocks.0.ffn.gate_proj.weight": rng.normal(0, 0.1, (d_m * 2, d_m)).astype(np.float32),
        "blocks.0.ffn.up_proj.weight": rng.normal(0, 0.1, (d_m * 2, d_m)).astype(np.float32),
        "blocks.0.ffn.down_proj.weight": rng.normal(0, 0.1, (d_m, d_m * 2)).astype(np.float32),
        "hand_mlp.0.weight": rng.normal(0, 0.1, (32, feat_d)).astype(np.float32),
        "hand_mlp.0.bias": np.zeros((32,), dtype=np.float32),
        "q_head.0.weight": rng.normal(0, 0.1, (16, d_m + 32)).astype(np.float32),
        "q_head.0.bias": np.zeros((16,), dtype=np.float32),
        "q_head.2.weight": rng.normal(0, 0.1, (1, 16)).astype(np.float32),
        "q_head.2.bias": np.zeros((1,), dtype=np.float32),
    }
    model = BatchedTorchFableModel(arrays).to(device)
    model.eval()
    return model


def test_multiworld_crn_collection_m4_cuda() -> None:
    """Verify M=4 CRN collection on CUDA: exact K averaged q_mean, 108-card conservation,
    valid true hidden-hand belief_dist/mask/bombs, and real-time SNR telemetry."""
    dev = _device()
    assert dev.type == "cuda", "Expected RTX 3050 Ti CUDA device for Stage 2B test"
    assert V46_ITER03_CKPT.is_file(), f"Missing v4.6 checkpoint: {V46_ITER03_CKPT}"

    # Verify balanced 6-room pool construction
    rooms_full = build_v5_room_pool(["v46_champ", "v5_hco_winner"], has_fabledan=True)
    assert len(rooms_full) == 6
    assert sum(1 for r in rooms_full if r == ["champ", "champ", "champ", "champ"]) == 2
    assert sum(1 for r in rooms_full if "v46_champ" in r and "v5_hco_winner" not in r) == 2
    assert sum(1 for r in rooms_full if "v5_hco_winner" in r) == 1
    assert sum(1 for r in rooms_full if "fabledan" in r) == 1

    # Verify C++20 FastTable.redeal_hidden_hands preserves acting hand, counts & 108-card deck
    cpp = native_bridge.require_native_module()
    t0 = cpp.FastTable(512)
    t0.reset_seeded(12345, 0, 0, 0)
    for _ in range(12):
        if t0.done:
            break
        t0.step(0)
    seat = int(t0.current_seat)
    orig_h54 = t0.hands_54().copy()
    orig_pub = tuple(t0.public_counts)
    w1 = t0.clone()
    w1.redeal_hidden_hands(seat, 987654321)
    assert verify_table_108_conservation(w1)
    assert np.array_equal(w1.hands_54()[seat], orig_h54[seat])
    assert tuple(w1.public_counts) == orig_pub
    assert not np.array_equal(w1.hands_54(), orig_h54), "Expected hidden hands to change on redeal"

    # Collect M=4 CRN dataset with native v5 champ + zero-copy v4.6-r2 iter03 ref on CUDA
    champ = _make_compact_v5(dev, seed=42)
    v46_adapter, _ = load_v46_adapter(V46_ITER03_CKPT, map_location=dev)
    v46_adapter.eval()

    dataset, stats = collect_multiworld_crn_dataset(
        champ,
        {"v46_champ": v46_adapter},
        target_states=10,
        num_worlds=4,
        k_max=5,
        n_parallel_games=8,
        flush_branches=64,
        chunk_size=64,
        seed=920123,
        host_temp=0.35,
        max_samples_per_game=3,
        verify_conservation=True,
        device=dev,
    )

    assert len(dataset) == 10
    assert stats["n_states"] == 10
    assert stats["num_worlds"] == 4
    assert stats["conservation_checks_passed"] == 10 * 3

    for key in ("nonzero_q_pct", "mean_bean_spread", "cross_world_corr", "top1_world_agree"):
        assert key in stats and math.isfinite(float(stats[key])), f"Bad SNR key {key}: {stats}"
    assert -1.0 <= float(stats["cross_world_corr"]) <= 1.0
    assert 0.0 <= float(stats["top1_world_agree"]) <= 1.0

    for item in dataset:
        assert item["state_vec"].shape == (STATE_DIM,)
        assert item["hist_mat"].shape == (HISTORY_LEN, HISTORY_DIM)
        n_act = int(item["act_mat"].shape[0])
        assert item["act_mat"].shape == (n_act, ACTION_DIM)
        assert item["old_logits"].shape == (n_act,)
        k_c = int(item["cand_idxs"].shape[0])
        assert 2 <= k_c <= 5
        assert item["q_worlds"].shape == (4, k_c)
        assert item["q_mean"].shape == (k_c,)
        assert np.all(np.isfinite(item["q_worlds"]))
        assert np.all((item["q_worlds"] >= -1.0 - 1e-6) & (item["q_worlds"] <= 1.0 + 1e-6))
        np.testing.assert_allclose(
            item["q_mean"], item["q_worlds"].mean(axis=0), rtol=1e-5, atol=1e-6
        )

        # True hidden-hand belief targets validity
        b_dist = item["belief_dist"]
        b_mask = item["belief_mask"]
        b_bombs = item["belief_bombs"]
        assert b_dist.shape == (BELIEF_SEATS, BELIEF_CATS)
        assert b_mask.shape == (BELIEF_CATS,)
        assert b_bombs.shape == (BELIEF_BOMB_DIM,)
        assert np.all(np.isfinite(b_dist)) and np.all(b_dist >= -1e-6)
        active_cats = b_mask > 0.5
        if bool(active_cats.any()):
            np.testing.assert_allclose(
                b_dist[:, active_cats].sum(axis=0),
                np.ones(int(active_cats.sum()), dtype=np.float32),
                atol=1e-5,
            )
        assert set(np.unique(b_bombs).tolist()).issubset({0.0, 1.0})


def test_unbiased_cf_pi_step_and_belief_detach_isolation_cuda() -> None:
    """Verify Arm B unbiased update (`epochs=1`, finite grads, continuous BeliefHead update
    when `belief_coef > 0`, AND strictly ZERO BeliefHead gradient/update when `belief_coef == 0`)."""
    dev = _device()
    assert dev.type == "cuda"

    orig_anchor = _make_compact_v5(dev, seed=202)
    prev_champ = _make_compact_v5(dev, seed=203)  # Distinct moving R-NaD outer anchor

    dataset, _ = collect_multiworld_crn_dataset(
        prev_champ,
        {},
        target_states=12,
        num_worlds=4,
        k_max=4,
        n_parallel_games=8,
        flush_branches=64,
        chunk_size=64,
        seed=930001,
        device=dev,
    )

    prev_sd_before = {k: v.detach().cpu().clone() for k, v in prev_champ.state_dict().items()}
    orig_sd_before = {k: v.detach().cpu().clone() for k, v in orig_anchor.state_dict().items()}

    # 1. Direct autograd `.detach()` check: policy-only loss -> ZERO grad in belief_head!
    probe_net = DanKSv5Net(prev_champ.config, deploy_only=True).to(dev)
    probe_net.load_state_dict(prev_champ.state_dict(), strict=True)
    probe_net.train()
    sample = dataset[0]
    s_t = torch.from_numpy(sample["state_vec"].astype(np.float32)[None]).to(dev)
    h_t = torch.from_numpy(sample["hist_mat"].astype(np.float32)[None]).to(dev)
    a_t = torch.from_numpy(sample["act_mat"].astype(np.float32)).to(dev)
    off_t = torch.tensor([0, int(a_t.shape[0])], dtype=torch.int64, device=dev)
    out = probe_net.forward_public(s_t, h_t, a_t, off_t, return_belief=True, detach_v_pub=True)
    assert out.belief_dist_logits is not None and out.belief_bomb_logits is not None
    policy_only_loss = out.flat_logits.float().square().mean()
    policy_only_loss.backward()
    assert probe_net.belief_head is not None
    for pname, p in probe_net.belief_head.named_parameters():
        assert p.grad is None, f"Policy loss leaked gradient into belief_head.{pname}!"
    actor_has_grad = any(
        p.grad is not None and float(p.grad.abs().max().item()) > 0.0
        for p in probe_net.actor_backbone_parameters()
    )
    assert actor_has_grad, "Expected non-zero gradients on actor backbone"

    # 2. Case A: belief_coef = 0.25 -> BeliefHead updates & finite grads, epochs = 1
    upd_with_b, stats_b = train_unbiased_cf_pi_step(
        prev_champ,
        orig_anchor,
        dataset,
        tau=0.25,
        kl_beta=0.06,
        anchor_kl_beta=0.02,
        anc_weight=0.40,
        belief_coef=0.25,
        lr=1e-4,
        epochs=1,
        batch_size=6,
        grad_accum=2,
        seed=777,
        device=dev,
    )
    assert stats_b["epoch"] == 1 and stats_b["epochs_total"] == 1
    assert stats_b["skipped_nonfinite"] == 0
    assert stats_b["actor_grad_norm"] > 0.0
    assert stats_b["belief_grad_norm"] > 0.0
    assert stats_b["max_belief_grad_norm"] > 0.0
    assert stats_b["belief_loss"] > 0.0
    assert stats_b["anchor_kl"] > 0.0  # Distinct prev_champ vs orig_anchor

    b_diffs_pos = [
        float((p_new.detach().cpu() - prev_sd_before[f"belief_head.{name}"]).abs().max().item())
        for name, p_new in upd_with_b.belief_head.named_parameters()  # type: ignore[union-attr]
    ]
    assert max(b_diffs_pos) > 0.0, "Expected BeliefHead weights to update when belief_coef > 0"

    # 3. Case B: belief_coef = 0.0 -> ZERO BeliefHead gradient & bit-identical BeliefHead weights!
    upd_no_b, stats_nob = train_unbiased_cf_pi_step(
        prev_champ,
        orig_anchor,
        dataset,
        tau=0.25,
        kl_beta=0.06,
        anchor_kl_beta=0.02,
        anc_weight=0.40,
        belief_coef=0.0,
        lr=1e-4,
        epochs=1,
        batch_size=6,
        grad_accum=2,
        seed=777,
        device=dev,
    )
    assert stats_nob["epoch"] == 1 and stats_nob["epochs_total"] == 1
    assert stats_nob["skipped_nonfinite"] == 0
    assert stats_nob["actor_grad_norm"] > 0.0
    assert stats_nob["belief_grad_norm"] == 0.0
    assert stats_nob["max_belief_grad_norm"] == 0.0
    assert stats_nob["belief_loss"] == 0.0

    for name, p_new in upd_no_b.belief_head.named_parameters():  # type: ignore[union-attr]
        diff = float((p_new.detach().cpu() - prev_sd_before[f"belief_head.{name}"]).abs().max().item())
        assert diff == 0.0, f"belief_head.{name} changed ({diff}) despite belief_coef=0.0!"

    actor_diffs_nob = [
        float((p_new.detach().cpu() - prev_sd_before[k]).abs().max().item())
        for k, p_new in upd_no_b.named_parameters()
        if not k.startswith("belief_head.") and not k.startswith("v_pub_head.")
    ]
    assert max(actor_diffs_nob) > 0.0, "Expected actor weights to update when belief_coef=0.0"

    # Confirm prev_champ and orig_anchor were NEVER mutated
    for k, v in prev_champ.state_dict().items():
        assert torch.equal(v.detach().cpu(), prev_sd_before[k])
    for k, v in orig_anchor.state_dict().items():
        assert torch.equal(v.detach().cpu(), orig_sd_before[k])


def test_pareto_gate_v5_with_real_v46_iter03_and_model_soup_cuda() -> None:
    """Verify 7-Gate ParetoGateEvaluatorV5 with real zero-copy `v46_r2_iter03_best_cand.pt`,
    real `room_blind_test_47.jsonl`, BatchedTorchFableModel, and Model Soup interpolation."""
    dev = _device()
    assert dev.type == "cuda"
    assert V46_ITER03_CKPT.is_file(), f"Missing v4.6 checkpoint: {V46_ITER03_CKPT}"
    assert BLIND_47_PATH.is_file(), f"Missing Blind-47 file: {BLIND_47_PATH}"

    anchor = _make_compact_v5(dev, seed=301)
    updated = _make_compact_v5(dev, seed=302)
    v46_adapter, _ = load_v46_adapter(V46_ITER03_CKPT, map_location=dev)
    assert isinstance(v46_adapter, V46ZeroCopyPolicyAdapter)
    fable_syn = _make_synthetic_fable_model(dev, seed=19)

    # 1. Verify mixed 3-model execution (DanKSv5Net + V46ZeroCopyPolicyAdapter + BatchedTorchFableModel)
    cpp = native_bridge.require_native_module()
    t_mix = cpp.FastTable(512)
    t_mix.reset_seeded(55501, 0, 0, 0)
    run_batched_policy_tables_v5(
        [t_mix],
        [["v5", "v46", "fabledan", "v46"]],
        {"v5": anchor, "v46": v46_adapter},
        fable_model=fable_syn,
        device=dev,
        chunk_size=16,
    )
    assert t_mix.done and verify_table_108_conservation(t_mix)

    # 2. Verify exact Model Soup interpolation for all alphas
    for alpha in SOUP_ALPHAS:
        soup = interpolate_model_soup_v5(anchor, updated, alpha, dev)
        sd_a = anchor.state_dict()
        sd_u = updated.state_dict()
        for k, v_s in soup.state_dict().items():
            if torch.is_floating_point(v_s):
                expected = (1.0 - alpha) * sd_a[k] + alpha * sd_u[k]
                diff = float((v_s - expected).abs().max().item())
                assert diff <= 1e-6, f"Soup alpha={alpha} param {k} diff={diff}"

    # 3. Verify 7-Gate ParetoGateEvaluatorV5 end-to-end with real v4.6-r2 iter03 + real Blind-47
    evaluator = ParetoGateEvaluatorV5(
        anchor,
        v46_champ_net=v46_adapter,
        fable_model=fable_syn,
        device=dev,
        blind_path=BLIND_47_PATH,
        manifest_path=MANIFEST_PATH,
        max_blind_games=3,
        n_h2h_pairs=4,
        n_v46_pairs=4,
        n_het_per_arch=4,
        n_fable_pairs=2,
        chunk_size=64,
    )
    base_sum = evaluator.baseline_summary()
    json.dumps(base_sum, allow_nan=False)
    assert base_sum["h2h_vs_v46"] is not None
    assert base_sum["h2h_vs_v46"]["n_games"] == 8
    assert base_sum["fable_2v2"] is not None
    assert base_sum["blind_47"]["mc_turns"] > 0
    assert base_sum["belief_calib"]["belief_kl"] is not None
    assert base_sum["belief_calib"]["belief_auc_15_mean"] is not None

    # Evaluate anchor against itself -> all anti-regression gates (G2, G3, G5, G6, G7) must PASS
    rep_self = evaluator.evaluate_candidate("self_check", anchor, keep_raw_cache=False)
    json.dumps(strip_raw_caches(rep_self), allow_nan=False)
    g = rep_self["gates"]
    for gk in (
        "G1_H2H",
        "G1_HetWin",
        "G1_DualWin",
        "G1_HetNonReg",
        "G1_DualProgress",
        "G2_V46Bench",
        "G3_Buckets",
        "G4_FableFloor",
        "G5_BlindStyle",
        "G6_BeliefCalib",
        "G7_TacticalWatch",
        "ALL_PASS",
    ):
        assert gk in g and isinstance(g[gk], bool)
    assert g["G2_V46Bench"] is True
    assert g["G3_Buckets"] is True
    assert g["G5_BlindStyle"] is True
    assert g["G6_BeliefCalib"] is True
    assert g["G7_TacticalWatch"] is True
    assert rep_self["h2h_vs_v46"]["delta_prev"] == 0.0
    assert rep_self["belief_calib"]["delta_kl_prev"] == 0.0
    assert rep_self["belief_calib"]["delta_auc15_prev"] == 0.0

    # Evaluate 50/50 soup candidate -> verify all 4 tactical watch fields reported cleanly
    soup50 = interpolate_model_soup_v5(anchor, updated, 0.50, dev)
    rep_soup = evaluator.evaluate_candidate("soup50", soup50, keep_raw_cache=True)
    clean_soup = strip_raw_caches(rep_soup)
    json.dumps(clean_soup, allow_nan=False)
    for scope in ("in_game", "blind_47"):
        tw = clean_soup["tactical_watch"][scope]
        for tk in (
            "fl_straight_when_legal_pct",
            "urgent_opp_le5_bomb_pass_pct",
            "partner_low_heavy_dump_pct",
            "early_bomb_rate_pct",
        ):
            assert tk in tw and math.isfinite(float(tw[tk]))

    # 4. Unit test 7-gate logic directly (dual-channel G1 + G4/G6 enforcement)
    th = ParetoGateThresholdsV5()
    pass_ch_a = compute_seven_gates(
        h2h_bean_ev=0.05,
        h2h_p_gt_zero=0.92,
        het_delta_prev=0.01,
        het_p_gt_zero=0.60,
        g1_het_nonreg=True,
        g2_v46_bench=True,
        g3_buckets=True,
        g4_fable_floor=True,
        g5_blind_style=True,
        g6_belief_calib=True,
        g7_tactical_watch=True,
        thresholds=th,
    )
    assert pass_ch_a["G1_H2H"] is True and pass_ch_a["ALL_PASS"] is True

    pass_ch_b = compute_seven_gates(
        h2h_bean_ev=-0.01,
        h2h_p_gt_zero=0.40,
        het_delta_prev=0.08,
        het_p_gt_zero=0.95,
        g1_het_nonreg=True,
        g2_v46_bench=True,
        g3_buckets=True,
        g4_fable_floor=True,
        g5_blind_style=True,
        g6_belief_calib=True,
        g7_tactical_watch=True,
        thresholds=th,
    )
    assert pass_ch_b["G1_H2H"] is False and pass_ch_b["G1_HetWin"] is True and pass_ch_b["ALL_PASS"] is True

    fail_g6 = compute_seven_gates(
        h2h_bean_ev=0.10,
        h2h_p_gt_zero=0.99,
        het_delta_prev=0.10,
        het_p_gt_zero=0.99,
        g1_het_nonreg=True,
        g2_v46_bench=True,
        g3_buckets=True,
        g4_fable_floor=True,
        g5_blind_style=True,
        g6_belief_calib=False,
        g7_tactical_watch=True,
        thresholds=th,
    )
    assert fail_g6["G6_BeliefCalib"] is False and fail_g6["ALL_PASS"] is False

    # 5. Verify Round 4 Channel C (G1_DualBoth) + balanced_2v2 room profile
    th_dual = ParetoGateThresholdsV5(
        min_dual_h2h_ev=0.015,
        min_dual_het_ev=0.010,
        min_dual_h2h_p=0.70,
        min_dual_het_p=0.70,
        max_abs_early_bomb_pct=7.2,
    )
    pass_ch_c = compute_seven_gates(
        h2h_bean_ev=0.020,
        h2h_p_gt_zero=0.75,
        het_delta_prev=0.025,
        het_p_gt_zero=0.80,
        g1_het_nonreg=True,
        g2_v46_bench=True,
        g3_buckets=True,
        g4_fable_floor=True,
        g5_blind_style=True,
        g6_belief_calib=True,
        g7_tactical_watch=True,
        thresholds=th_dual,
    )
    assert (
        pass_ch_c["G1_H2H"] is False
        and pass_ch_c["G1_HetWin"] is False
        and pass_ch_c["G1_DualBoth"] is True
        and pass_ch_c["ALL_PASS"] is True
    )

    rooms_b2v2 = build_v5_room_pool(
        ["v46_champ", "v5_hco_winner", "v5_hco_avg"],
        has_fabledan=True,
        room_profile="balanced_2v2",
    )
    assert len(rooms_b2v2) == 6
    assert sum(1 for r in rooms_b2v2 if r == ["champ", "champ", "champ", "champ"]) == 1
    assert sum(1 for r in rooms_b2v2 if r == ["champ", "v46_champ", "champ", "v46_champ"]) == 2
    assert sum(1 for r in rooms_b2v2 if r == ["champ", "v46_champ", "v46_champ", "v46_champ"]) == 1
    assert sum(1 for r in rooms_b2v2 if "v5_hco_winner" in r and "v5_hco_avg" in r) == 1
    assert sum(1 for r in rooms_b2v2 if "fabledan" in r) == 1


def test_cli_smoke_end_to_end_and_resume_cuda(tmp_path: Path) -> None:
    """Run `train_counterfactual_pi_m4.py --smoke` end-to-end on CUDA (iter 1 + `--resume` iter 2)
    verifying `cf_pi_metrics.jsonl`, `best_deploy.pt`, `run_state.json`, `final_summary.json`,
    and `--drive-dir` mirroring."""
    dev = _device()
    assert dev.type == "cuda"
    assert CLI_SCRIPT.is_file(), f"Missing CLI script: {CLI_SCRIPT}"
    assert V46_ITER03_CKPT.is_file(), f"Missing v4.6 checkpoint: {V46_ITER03_CKPT}"

    base_ckpt = tmp_path / "compact_v5_base.pt"
    init_net = _make_compact_v5(torch.device("cpu"), seed=404)
    init_net.export_deploy_checkpoint(base_ckpt, metadata={"tag": "smoke_base"})

    work_dir = tmp_path / "work"
    drive_dir = tmp_path / "drive"

    common_cmd = [
        sys.executable,
        str(CLI_SCRIPT),
        "--smoke",
        "--base-ckpt",
        str(base_ckpt),
        "--v46-champ-ckpt",
        str(V46_ITER03_CKPT),
        "--blind-path",
        str(BLIND_47_PATH),
        "--manifest-path",
        str(MANIFEST_PATH),
        "--work-dir",
        str(work_dir),
        "--drive-dir",
        str(drive_dir),
        "--device",
        "cuda",
        "--max-consecutive-rejects",
        "3",
    ]

    # ---- Run 1: Iter 1 ----
    res1 = subprocess.run(
        common_cmd + ["--num-iters", "1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res1.returncode == 0, f"Run 1 failed:\nSTDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}"

    for fname in ("cf_pi_metrics.jsonl", "best_deploy.pt", "run_state.json", "final_summary.json"):
        assert (work_dir / fname).is_file(), f"Missing {fname} in work_dir"
        assert (drive_dir / fname).is_file(), f"Missing mirrored {fname} in drive_dir"

    lines1 = [
        json.loads(line)
        for line in (work_dir / "cf_pi_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines1) == 1
    r1 = lines1[0]
    assert r1["iter"] == 1
    assert r1["num_worlds"] == 4
    assert len(r1["all_soup_evals"]) == len(SOUP_ALPHAS)
    assert [e["alpha"] for e in r1["all_soup_evals"]] == list(SOUP_ALPHAS)
    assert r1["collect_stats"]["num_worlds"] == 4
    assert r1["collect_stats"]["conservation_checks_passed"] == r1["collect_stats"]["n_states"] * 3
    assert r1["train_stats"]["epoch"] == 1
    assert r1["train_stats"]["belief_grad_norm"] > 0.0
    assert r1["chosen_eval"]["h2h_vs_v46"] is not None
    assert r1["chosen_eval"]["belief_calib"]["belief_kl"] is not None
    if r1["promoted"]:
        assert (work_dir / "iter_01_deploy.pt").is_file()
    else:
        assert (work_dir / "iter_01_best_cand.pt").is_file()
        assert (drive_dir / "iter_01_best_cand.pt").is_file()

    st1 = json.loads((work_dir / "run_state.json").read_text(encoding="utf-8"))
    assert st1["completed_iters"] == 1
    assert st1["schema_version"] == SCHEMA_VERSION

    # Verify best_deploy.pt is cleanly loadable
    loaded_best, _ = load_deploy_checkpoint(work_dir / "best_deploy.pt", map_location="cpu")
    assert isinstance(loaded_best, DanKSv5Net)

    # ---- Run 2: Resume to Iter 2 ----
    res2 = subprocess.run(
        common_cmd + ["--num-iters", "2", "--resume"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res2.returncode == 0, f"Run 2 (--resume) failed:\nSTDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}"
    assert "[RESUMED] next_iter=2/2" in res2.stdout

    lines2 = [
        json.loads(line)
        for line in (work_dir / "cf_pi_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines2) == 2
    assert [row["iter"] for row in lines2] == [1, 2]

    st2 = json.loads((work_dir / "run_state.json").read_text(encoding="utf-8"))
    assert st2["completed_iters"] == 2

    fin2 = json.loads((work_dir / "final_summary.json").read_text(encoding="utf-8"))
    assert fin2["completed_iters"] == 2
    assert fin2["history_len_this_run"] == 1
    assert (drive_dir / "final_summary.json").is_file()


def test_cli_smoke_decoupled_anchor_and_balanced_2v2_cuda(tmp_path: Path) -> None:
    """Verify Round 4 CLI flags: decoupled --anchor-ckpt (anchor_kl > 0 on iter 1),
    --room-profile balanced_2v2, --loss-mode mse, --tau-backoff 0.85, --max-abs-early-bomb-pct."""
    dev = _device()
    assert dev.type == "cuda"
    base_ckpt = tmp_path / "base.pt"
    anc_ckpt = tmp_path / "clean_anchor.pt"
    _make_compact_v5(torch.device("cpu"), seed=501).export_deploy_checkpoint(base_ckpt)
    _make_compact_v5(torch.device("cpu"), seed=502).export_deploy_checkpoint(anc_ckpt)
    work_dir = tmp_path / "work_r4"

    cmd = [
        sys.executable,
        str(CLI_SCRIPT),
        "--smoke",
        "--base-ckpt",
        str(base_ckpt),
        "--anchor-ckpt",
        str(anc_ckpt),
        "--v46-champ-ckpt",
        str(V46_ITER03_CKPT),
        "--work-dir",
        str(work_dir),
        "--num-iters",
        "1",
        "--num-worlds",
        "1",
        "--loss-mode",
        "mse",
        "--room-profile",
        "balanced_2v2",
        "--tau",
        "0.50",
        "--tau-backoff",
        "0.85",
        "--min-dual-h2h-ev",
        "0.015",
        "--min-dual-het-ev",
        "0.010",
        "--max-abs-early-bomb-pct",
        "15.0",
        "--device",
        "cuda",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Round 4 smoke failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "Loaded decoupled clean KL anchor" in res.stdout
    rows = [
        json.loads(l)
        for l in (work_dir / "cf_pi_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    assert len(rows) == 1
    assert rows[0]["train_stats"]["loss_mode"] == "mse"
    assert rows[0]["train_stats"]["anchor_kl"] > 0.0, "Expected non-zero anchor_kl on iter 1 with decoupled anchor"
    assert rows[0]["collect_stats"]["num_worlds"] == 1
    if not rows[0]["promoted"]:
        assert abs(float(rows[0]["next_tau"]) - round(0.50 / 0.85, 4)) < 1e-4
