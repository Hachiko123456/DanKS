"""Comprehensive tests for retrieval Bug A/B/C fixes, seat parity, KSCB clean filtering,
policy-head softening, logit L2 reg, live behavior audit, and Kaggle fast-val cloud chaining."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest
import torch

from cpu_eval import package
from DanKS.retrieval.action_generator import ActionGenerator
from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.context import build_context
from DanKS.retrieval.models import ActionCandidate
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.rules import normalize_kind
from DanKS.retrieval.scoring import action_spend_penalty
from DanKS.training.behavior_audit import (
    audit_behavior_from_arrays,
    compute_logit_l2_loss,
    format_behavior_scorecard,
    policy_head_weight_norms,
    run_retrieval_regression_checks,
    soften_policy_head,
)
from DanKS.training.checkpoint_manager import build_selector_checkpoint_payload
from DanKS.training.featurizer import featurize_topk
from DanKS.training.kaggle_online_ppo import build_arg_parser as ppo_arg_parser, run_training
from DanKS.training.kscb_gpu_align import build_arg_parser as align_arg_parser, run_alignment
from DanKS.training.kscb_shards import (
    FLAG_BOMB,
    FLAG_LEAD,
    FLAG_NON_LEVEL2,
    FLAG_NON_TRIVIAL,
    FLAG_PLAY,
    FLAG_TRIBUTE,
    SHARD_MANIFEST_SCHEMA,
    _match_human_slot,
    _train_quality_reject_reason,
)
from DanKS.training.model import EfficientTeamBeliefTop10Selector
from DanKS.training.ppo import PPOConfig, Top10PPOAgent
from DanKS.training.schema import CANDIDATE_DIM, HISTORY_EVENT_DIM, HISTORY_LENGTH, STATE_DIM, TOPK


def test_retrieval_regression_checks_pass():
    report = run_retrieval_regression_checks()
    assert report["passed"] is True
    assert all(item["passed"] for item in report["checks"].values())


def test_lead_top5_does_not_force_two_singles_and_respects_opp1():
    # Rich opening hand with Plate (999TTT), Straight, Pairs, and low Singles
    hand = [
        "S9", "H9", "C9", "ST", "HT", "CT",
        "S3", "C4", "D5", "S6", "H7",
        "SJ", "CJ", "DQ", "CQ", "SK", "DK", "SA", "DA", "BJ", "RJ",
    ]
    ctx_normal = build_context(dict(my_seat=0, curRank="2", current_kind="Lead", public_counts=[len(hand), 27, 27, 27]))
    legal = list(ActionGenerator().generate(hand, ctx_normal))
    ranker = StructuralCandidateRanker(max_partitions=8, budget=RetrievalBudget.realtime(1.0))
    rows = ranker.rank(hand, legal, ctx_normal, top_k=10)
    top5_singles = sum(1 for r in rows[:5] if normalize_kind(r.action.kind) == "Single")
    assert top5_singles <= 1
    # Top slot must be a multi-card combo, not a Single
    assert normalize_kind(rows[0].action.kind) != "Single"

    # When opponent has 1 card left, Top-5 must NOT force a low Single ahead of combos
    ctx_opp1 = build_context(dict(my_seat=3, curRank="2", current_kind="Lead", public_counts=[len(hand), 1, 10, 15]))
    rows_opp1 = ranker.rank(hand, legal, ctx_opp1, top_k=10)
    top5_opp1_singles = sum(1 for r in rows_opp1[:5] if normalize_kind(r.action.kind) == "Single")
    assert top5_opp1_singles == 0


def test_wildcard_spend_penalty_prefers_natural_combo():
    ctx = build_context(dict(my_seat=0, curRank="5", current_kind="Lead", public_counts=[10, 10, 10, 10]))
    natural_pair = ActionCandidate(0, "Pair", ("S7", "C7"), "7")
    wild_pair = ActionCandidate(1, "Pair", ("S7", "H5"), "7")
    assert action_spend_penalty(wild_pair, ctx) > action_spend_penalty(natural_pair, ctx)
    natural_bomb = ActionCandidate(2, "Bomb", ("S7", "C7", "D7", "H7"), "7")
    wild_bomb = ActionCandidate(3, "Bomb", ("S7", "C7", "D7", "H5"), "7")
    assert action_spend_penalty(wild_bomb, ctx) > action_spend_penalty(natural_bomb, ctx)


def test_structural_human_slot_match_and_quality_filter():
    # Suit-deduped Pair Q kept ('CQ', 'DQ'), human played ('HQ', 'DQ') -> must still match slot 0
    row_pair = SimpleNamespace(action=ActionCandidate(0, "Pair", ("CQ", "DQ"), "Q"))
    human_pair = ActionCandidate(99, "Pair", ("DQ", "HQ"), "Q")
    assert _match_human_slot([row_pair], human_pair, cur_rank="2") == 0

    # Wildcard Pair Q must NOT structurally match natural Pair Q
    wild_pair = ActionCandidate(98, "Pair", ("DQ", "H2"), "Q")
    assert _match_human_slot([row_pair], wild_pair, cur_rank="2") is None

    # Quality filter checks: short partner (<=8) overcall is rejected; long partner (>=10) small card 顺牌 is kept
    ctx_partner_short = build_context(dict(my_seat=0, curRank="2", current_kind="Pair", current_rank="3", current_size=2, last_player=2, public_counts=[15, 15, 6, 15]))
    dec_partner_oc = SimpleNamespace(
        value_valid=True,
        value_target=2.0,
        hand=["S5"] * 15,
        level="2",
        context=ctx_partner_short,
        human_action=ActionCandidate(1, "Pair", ("S5", "C5"), "5"),
        legal_actions=[ActionCandidate(0, "PASS", (), "PASS"), ActionCandidate(1, "Pair", ("S5", "C5"), "5")],
    )
    assert _train_quality_reject_reason(dec_partner_oc) == "partner_oc"

    ctx_partner_smooth = build_context(dict(my_seat=0, curRank="2", current_kind="Pair", current_rank="3", current_size=2, last_player=2, public_counts=[15, 15, 12, 15]))
    dec_partner_smooth = SimpleNamespace(
        value_valid=True,
        value_target=2.0,
        hand=["S5"] * 15,
        level="2",
        context=ctx_partner_smooth,
        human_action=ActionCandidate(1, "Pair", ("S5", "C5"), "5"),
        legal_actions=[ActionCandidate(0, "PASS", (), "PASS"), ActionCandidate(1, "Pair", ("S5", "C5"), "5")],
    )
    assert _train_quality_reject_reason(dec_partner_smooth) is None

    dec_loser = SimpleNamespace(value_valid=True, value_target=-1.0)
    assert _train_quality_reject_reason(dec_loser) == "loser"

    ctx_early_bomb = build_context(dict(my_seat=1, curRank="2", current_kind="Single", current_rank="A", current_size=1, last_player=0, public_counts=[22, 18, 20, 16]))
    dec_early_bomb = SimpleNamespace(
        value_valid=True,
        value_target=1.0,
        hand=["S4"] * 22,
        level="2",
        context=ctx_early_bomb,
        human_action=ActionCandidate(1, "Bomb", ("S4", "C4", "D4", "H4"), "4"),
        legal_actions=[ActionCandidate(0, "PASS", (), "PASS"), ActionCandidate(1, "Bomb", ("S4", "C4", "D4", "H4"), "4")],
    )
    assert _train_quality_reject_reason(dec_early_bomb) == "early_bomb"


def test_soften_policy_head_and_logit_l2_loss():
    torch.manual_seed(42)
    model = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=32, candidate_hidden_dim=24).eval()
    with torch.no_grad():
        model.policy_head[0].weight.mul_(40.0)
        model.policy_head[2].weight.mul_(5.0)
    before_norm = policy_head_weight_norms(model)["policy_head_0_w_norm"]
    assert before_norm > 50.0

    s = torch.randn(8, STATE_DIM)
    c = torch.randn(8, TOPK, CANDIDATE_DIM)
    m = torch.ones(8, TOPK)
    h = torch.zeros(8, HISTORY_LENGTH, HISTORY_EVENT_DIM)
    with torch.no_grad():
        logits_before, val_before = model(s, c, m, h)

    info = soften_policy_head(model, hidden_max_norm=10.0, output_scale=0.5)
    after_norm = policy_head_weight_norms(model)["policy_head_0_w_norm"]
    assert after_norm == pytest.approx(10.0, rel=1e-3)
    assert info["applied_output_scale"] == pytest.approx(0.5)

    with torch.no_grad():
        logits_after, val_after = model(s, c, m, h)
    # Critic must be bit-identical
    assert torch.allclose(val_before, val_after)
    # Logit scale must be dramatically reduced
    assert float(logits_after.abs().mean()) < 0.25 * float(logits_before.abs().mean())

    l2 = compute_logit_l2_loss(logits_before, m)
    assert float(l2) > float(compute_logit_l2_loss(logits_after, m)) > 0.0


def test_align_and_ppo_v2_end_to_end_with_behavior_audit_and_logit_l2(tmp_path: Path):
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Build real featurized samples from a synthetic hand so behavior_audit decodes realistic states
    hand = ["S9", "H9", "C9", "ST", "HT", "CT", "S3", "C4", "D5", "S6", "H7", "SJ", "CJ", "DQ", "CQ", "SK", "DK", "SA", "DA"]
    ctx = build_context(dict(my_seat=0, curRank="2", current_kind="Lead", public_counts=[len(hand), 20, 20, 20]))
    legal = list(ActionGenerator().generate(hand, ctx))
    ranked = StructuralCandidateRanker(max_partitions=4, budget=RetrievalBudget.realtime(0.5)).rank(hand, legal, ctx, top_k=TOPK)
    s0, c0, m0 = featurize_topk(hand, ctx, ranked, top_k=TOPK)

    files_meta = []
    for split, n in (("train", 48), ("val", 24)):
        fp = shard_dir / f"{split}_0000.npz"
        np.savez_compressed(
            fp,
            state=np.repeat(s0[None, :], n, axis=0).astype(np.float16),
            candidates=np.repeat(c0[None, :, :], n, axis=0).astype(np.float16),
            mask=np.repeat((m0 > 0.5)[None, :], n, axis=0).astype(np.uint8),
            history=np.zeros((n, HISTORY_LENGTH, HISTORY_EVENT_DIM), dtype=np.float16),
            action=np.zeros(n, dtype=np.int8),
            returns=np.ones(n, dtype=np.float32),
            return_mask=np.ones(n, dtype=np.uint8),
            flags=np.full(n, FLAG_LEAD | FLAG_PLAY | FLAG_NON_TRIVIAL, dtype=np.uint8),
        )
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        files_meta.append({"file": fp.name, "split": split, "rows": n, "bytes": fp.stat().st_size, "sha256": sha})
    (shard_dir / "shards_manifest.json").write_text(
        json.dumps({"schema": SHARD_MANIFEST_SCHEMA, "files": files_meta, "splits": {"train": {"rows": 48}, "val": {"rows": 24}}}),
        encoding="utf-8",
    )

    init_path = tmp_path / "v1_tiny.pt"
    tiny = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=32, candidate_hidden_dim=24)
    torch.save(build_selector_checkpoint_payload(tiny), init_path)

    # Stage 2A align with softening + logit_l2 + behavior audit
    align_out = tmp_path / "aligned"
    a_args = align_arg_parser().parse_args([
        "--shard-dir", str(shard_dir),
        "--init-checkpoint", str(init_path),
        "--output", str(align_out),
        "--device", "cpu",
        "--multi-gpu", "off",
        "--epochs", "2",
        "--batch-size", "24",
        "--eval-batch-size", "24",
        "--lr", "5e-4",
        "--ref-kl-coef", "0.0",
        "--bomb-weight", "1.0",
        "--play-weight", "1.0",
        "--lead-weight", "1.25",
        "--logit-l2-coef", "2e-4",
        "--policy-head-hidden-max-norm", "10.0",
        "--policy-head-output-scale", "0.5",
    ])
    report = run_alignment(a_args)
    assert report["hparams"]["value_target_mode"] == "ref_distill"
    assert "behavior" in report["baseline_val"]
    assert "behavior" in report["best_val"]
    assert report["best_val"]["behavior"]["opening_lead_n"] == 24
    line = format_behavior_scorecard(report["best_val"]["behavior"], label="test")
    assert "open_1=" in line and "headW=" in line

    # Stage 2B PPO with ref_kl_use_init, aligned_anchor_prob, logit_l2, stochastic_league_opponents, behavior audit
    ppo_out = tmp_path / "ppo_fast"
    p_args = ppo_arg_parser().parse_args([
        "--init-checkpoint", str(report["best_checkpoint"]),
        "--anchor-checkpoint", str(init_path),
        "--output", str(ppo_out),
        "--train-device", "cpu",
        "--opponent-device", "cpu",
        "--num-workers", "0",
        "--tables-per-worker", "2",
        "--rollout-fast-budget",
        "--max-partitions", "4",
        "--retrieval-budget-sec", "0.25",
        "--min-update-steps", "40",
        "--batch-size", "32",
        "--epochs", "1",
        "--train-iters", "1",
        "--lr", "1e-4",
        "--ref-kl-coef", "0.005",
        "--ref-kl-use-init",
        "--ref-kl-anneal-updates", "10",
        "--ref-kl-min-coef", "0.001",
        "--logit-l2-coef", "2e-4",
        "--tactical-bomb-share", "0.05",
        "--critic-warmup-updates", "1",
        "--critic-replay-capacity", "128",
        "--critic-replay-samples", "40",
        "--critic-replay-epochs", "1",
        "--critic-replay-batch-size", "16",
        "--kscb-shard-dir", str(shard_dir),
        "--kscb-aux-coef", "0.04",
        "--kscb-aux-steps", "1",
        "--kscb-aux-batch-size", "16",
        "--kscb-bomb-weight", "1.0",
        "--kscb-lead-weight", "1.25",
        "--kscb-play-weight", "1.0",
        "--stochastic-league-opponents",
        "--aligned-anchor-prob", "0.15",
        "--anchor-prob", "0.15",
        "--self-play-prob", "0.35",
        "--historical-prob", "0.25",
        "--retrieval-prob", "0.10",
        "--max-updates", "2",
        "--save-every-updates", "1",
        "--seed", "77",
    ])
    summary = run_training(p_args)
    assert summary["global_update"] == 2
    assert "aligned_init" in summary["league"]
    rows = [json.loads(ln) for ln in (ppo_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "behavior" in rows[1]
    assert "logit_l2" in rows[1]["train"]
    assert "non_sp_first_place_rate" in rows[1]["collect"]


def test_kaggle_cloud_candidate_discovery_and_fast_presets(tmp_path: Path):
    # Verify _discover_cloud_candidate picks best.json -> latest.json -> best_aligned.pt in order
    entry_path = Path(__file__).parents[1] / "kaggle/cpu_evaluation.py"
    spec = importlib.util.spec_from_file_location("cpu_eval_cloud_test", entry_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    inp = tmp_path / "kaggle_input"
    aligned_pt = inp / "align_kernel/aligned/best_aligned.pt"
    aligned_pt.parent.mkdir(parents=True)
    aligned_pt.write_bytes(b"aligned")
    cand, label = mod._discover_cloud_candidate(inp)
    assert cand == aligned_pt and label == "stage2a_best_aligned"

    snap_pt = inp / "train_kernel/training/snapshots/u000040/model.pt"
    snap_pt.parent.mkdir(parents=True)
    snap_pt.write_bytes(b"ppo-u40")
    (inp / "train_kernel/training/best.json").write_text(
        json.dumps({"schema": "danks_phase2_snapshot_pointer_v1", "update": 40, "snapshot_dir": "u000040"}),
        encoding="utf-8",
    )
    cand2, label2 = mod._discover_cloud_candidate(inp)
    assert cand2 == snap_pt and label2 == "best_u000040"

    # Verify fast config presets exist and hold intended small-batch values
    assert package.KSCB_EXTRACT_FAST_CONFIG["max_train_decisions"] == 40000
    assert package.KSCB_EXTRACT_FAST_CONFIG["quality_filter"] == "winner_clean"
    assert package.PHASE2_GPU_ALIGN_FAST_CONFIG["bomb_weight"] == 1.35
    assert package.PHASE2_GPU_ALIGN_FAST_CONFIG["opening_single_weight"] == 0.40
    assert package.PHASE2_GPU_ALIGN_FAST_CONFIG["policy_head_hidden_max_norm"] == 25.0
    assert package.PHASE2_GPU_ALIGN_FAST_CONFIG["policy_head_output_scale"] == 0.5
    assert package.PHASE2_GPU_FAST_TRAIN_CONFIG["max_updates"] == 80
    assert package.PHASE2_GPU_FAST_TRAIN_CONFIG["ref_kl_use_init"] is True
    assert package.PHASE2_GPU_FAST_TRAIN_CONFIG["logit_l2_coef"] == 2.0e-4
    assert package.PHASE2_GPU_FAST_TRAIN_CONFIG["tactical_bomb_share"] == 0.05
