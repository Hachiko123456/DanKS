from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cpu_eval import package
from DanKS.retrieval import native_actor_core
from DanKS.retrieval.context import build_context
from DanKS.retrieval.models import ActionCandidate, CardGroup, Partition
from DanKS.retrieval.scoring import (
    DEFAULT_BREAK_PENALTY_PROFILE,
    break_group_penalty,
    break_group_penalty_indexed,
    break_group_penalty_table,
    teammate_overcall_penalty,
)
from DanKS.training.behavior_audit import (
    audit_behavior_from_arrays,
    format_behavior_scorecard,
    run_endgame_2to3_audit,
    run_retrieval_regression_checks,
)
from DanKS.training.env_adapter import GuandanTrainingEnv
from DanKS.training.kaggle_online_ppo import build_arg_parser as build_ppo_parser, run_training
from DanKS.training.kscb_shards import _train_quality_reject_reason
from DanKS.training.model import EfficientTeamBeliefTop10Selector
from DanKS.training.schema import (
    ACTION_KINDS,
    CANDIDATE_BASE_SCALAR_FIELDS,
    CANDIDATE_DIM,
    CANDIDATE_SCALAR_OFFSET,
    CARD_DIM,
    LEVEL_RANKS,
    RANKS,
    STATE_DIM,
    STATE_LAST_PLAYER_OFFSET,
    STATE_PUBLIC_COUNTS_OFFSET,
    STATE_TRICK_KIND_OFFSET,
    TEAM_BELIEF_SEAT_COUNT,
    TEAM_BELIEF_TARGET_DIM,
    TOPK,
    TRICK_KINDS,
    TRICK_KIND_DIM,
)
from DanKS.training.train_ppo import (
    TACTICAL_CATEGORY_NAMES,
    TACTICAL_MUST_BLOCK,
    stratified_epoch_indices,
    tactical_row_categories,
)


def test_dynamic_teammate_overcall_and_cpp_parity():
    actions = [
        ActionCandidate(0, "PASS", (), "PASS"),
        ActionCandidate(1, "Single", ("S9",), "9"),
        ActionCandidate(2, "Bomb", ("SQ", "HQ", "CQ", "DQ"), "Q"),
    ]
    ctx_short = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="3",
        current_size=1, last_player=2, public_counts=[14, 10, 4, 10],
    ))
    ctx_long_small = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="3",
        current_size=1, last_player=2, public_counts=[14, 10, 18, 10],
    ))
    ctx_long_fast_runner = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="3",
        current_size=1, last_player=2, public_counts=[8, 10, 18, 10],
    ))
    ctx_long_high = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="A",
        current_size=1, last_player=2, public_counts=[14, 10, 18, 10],
    ))
    assert teammate_overcall_penalty(actions[1], ctx_short) == pytest.approx(1.25)
    assert teammate_overcall_penalty(actions[2], ctx_short) == pytest.approx(1.50)
    assert teammate_overcall_penalty(actions[1], ctx_long_small) == pytest.approx(0.20)
    assert teammate_overcall_penalty(actions[1], ctx_long_fast_runner) == pytest.approx(0.10)
    assert teammate_overcall_penalty(actions[1], ctx_long_high) == pytest.approx(1.15)
    assert teammate_overcall_penalty(actions[2], ctx_long_small) == pytest.approx(1.25)

    if native_actor_core.available():
        for ctx in (ctx_short, ctx_long_small, ctx_long_fast_runner, ctx_long_high):
            py_vals = [teammate_overcall_penalty(a, ctx) for a in actions]
            cpp_rows = native_actor_core.batch_action_static_features(
                [(a.kind, a.cards, a.rank or "") for a in actions], ctx
            )
            for pv, cv in zip(py_vals, (r[5] for r in cpp_rows)):
                assert math.isclose(pv, cv, abs_tol=1e-9)


def test_nonphantom_break_group_penalty_and_cpp_parity():
    tp1 = CardGroup("TriplePlus", ("S7", "H7", "C7", "D8", "C8"), "7")
    p99 = CardGroup("Pair", ("D9", "C9"), "9")
    tp2 = CardGroup("TriplePlus", ("S7", "H7", "C7", "D9", "C9"), "7")
    p88 = CardGroup("Pair", ("D8", "C8"), "8")
    s3 = CardGroup("Single", ("S3",), "3")
    part0 = Partition((tp1, p99, s3))
    part1 = Partition((tp2, p88, s3))
    bomb_q = CardGroup("Bomb", ("SQ", "HQ", "CQ", "DQ"), "Q")
    phantom_sp = CardGroup("StraightPair", ("S3", "H3", "S4", "H4", "S5", "H5"), "5")
    part2 = Partition((bomb_q, phantom_sp, p88, p99))

    actions = [
        ActionCandidate(0, "Single", ("D8",), "8"),
        ActionCandidate(1, "Pair", ("D8", "C8"), "8"),
        ActionCandidate(2, "Single", ("S7",), "7"),
        ActionCandidate(3, "Single", ("S3",), "3"),
        ActionCandidate(4, "Single", ("SQ",), "Q"),
    ]
    parts = [part0, part1, part2]
    single = {a.index: break_group_penalty(a, parts) for a in actions}
    table = break_group_penalty_table(actions, parts)
    indexed = break_group_penalty_indexed(actions, parts)
    assert single[0] < 2.0
    assert single[1] == 0.0
    assert single[2] > 7.0
    assert single[3] == 0.0
    assert single[4] > 14.0
    for aid in single:
        assert math.isclose(single[aid], table[aid], abs_tol=1e-9)
        assert math.isclose(single[aid], indexed[aid], abs_tol=1e-9)
    if native_actor_core.available():
        cpp_vals = native_actor_core.batch_break_group_penalties(actions, parts, DEFAULT_BREAK_PENALTY_PROFILE)
        for a, cv in zip(actions, cpp_vals):
            assert math.isclose(single[a.index], cv, abs_tol=1e-9)


def test_smart_winner_clean_keeps_smooth_partner_follow():
    pass_act = ActionCandidate(0, "PASS", (), "PASS")
    follow_9 = ActionCandidate(1, "Single", ("S9",), "9")
    bomb_q = ActionCandidate(2, "Bomb", ("SQ", "HQ", "CQ", "DQ"), "Q")
    legal = [pass_act, follow_9, bomb_q]

    def _dec(partner_cnt: int, cur_rank: str, action: ActionCandidate, my_cards: int = 15):
        ctx = build_context(dict(
            my_seat=0, curRank="2", current_kind="Single", current_rank=cur_rank,
            current_size=1, last_player=2, public_counts=[my_cards, 12, partner_cnt, 12],
        ))
        return SimpleNamespace(
            value_valid=True,
            value_target=2.0,
            human_action=action,
            hand=["S3"] * my_cards,
            context=ctx,
            legal_actions=legal,
            level="2",
        )

    # Smooth 顺牌 on partner's D3 when partner has 18 cards -> KEPT
    assert _train_quality_reject_reason(_dec(18, "3", follow_9)) is None
    # Bombing partner -> REJECTED
    assert _train_quality_reject_reason(_dec(18, "3", bomb_q)) == "partner_oc"
    # Stepping on short partner (<=8 cards) -> REJECTED
    assert _train_quality_reject_reason(_dec(6, "3", follow_9)) == "partner_oc"
    # Topping partner's high Ace -> REJECTED
    assert _train_quality_reject_reason(_dec(18, "A", follow_9)) == "partner_oc"
    # Racing clearly ahead (my=8, partner=16) on mid card T -> KEPT
    assert _train_quality_reject_reason(_dec(16, "T", follow_9, my_cards=8)) is None


def test_tactical_must_block_category_and_compat():
    n = 12
    state = np.zeros((n, STATE_DIM), dtype=np.float32)
    cands = np.zeros((n, TOPK, CANDIDATE_DIM), dtype=np.float32)
    mask = np.zeros((n, TOPK), dtype=np.float32)
    belief = np.zeros((n, TOPK, TEAM_BELIEF_SEAT_COUNT, TEAM_BELIEF_TARGET_DIM), dtype=np.float32)

    mask[:, :2] = 1.0
    cands[:, 0, CARD_DIM + ACTION_KINDS.index("PASS")] = 1.0
    cands[:, 1, CARD_DIM + ACTION_KINDS.index("Single")] = 1.0
    # Rows 0..3: opponent trick with must_block = 0.9
    state[:4, STATE_LAST_PLAYER_OFFSET + 1] = 1.0
    mb_idx = CANDIDATE_SCALAR_OFFSET + CANDIDATE_BASE_SCALAR_FIELDS.index("must_block")
    cands[:4, 1, mb_idx] = 0.9

    cats = tactical_row_categories(state, cands, mask, belief)
    assert len(TACTICAL_CATEGORY_NAMES) == 6
    assert (cats[:4] == TACTICAL_MUST_BLOCK).all()

    # 6-element shares and legacy 5-element shares both work cleanly
    idx6 = stratified_epoch_indices(cats, n, seed=7, target_shares=np.array([0.45, 0.1, 0.05, 0.1, 0.1, 0.2]))
    idx5 = stratified_epoch_indices(cats, n, seed=7, target_shares=np.array([0.60, 0.1, 0.05, 0.1, 0.15]))
    assert idx6.shape == (n,) and idx5.shape == (n,)


def test_behavior_audit_v4_gates_and_endgame_audit():
    n = 4
    state = np.zeros((n, STATE_DIM), dtype=np.float32)
    cands = np.zeros((n, TOPK, CANDIDATE_DIM), dtype=np.float32)
    mask = np.zeros((n, TOPK), dtype=np.float32)
    logits = np.full((n, TOPK), -10.0, dtype=np.float32)

    idx_pass = ACTION_KINDS.index("PASS")
    idx_single = ACTION_KINDS.index("Single")
    idx_bomb = ACTION_KINDS.index("Bomb")
    idx_mb = CANDIDATE_SCALAR_OFFSET + CANDIDATE_BASE_SCALAR_FIELDS.index("must_block")
    idx_brk = CANDIDATE_SCALAR_OFFSET + CANDIDATE_BASE_SCALAR_FIELDS.index("break_group")
    rank_off = STATE_TRICK_KIND_OFFSET + TRICK_KIND_DIM

    # Level 2, Single trick
    state[:, CARD_DIM + LEVEL_RANKS.index("2")] = 1.0
    state[:, STATE_TRICK_KIND_OFFSET + TRICK_KINDS.index("Single")] = 1.0
    state[:, rank_off + RANKS.index("3")] = 1.0

    # Row 0: Opponent trick, must_block=0.9, vote-split PASS (P(PASS)=0.40, Bomb1=0.32, Bomb2=0.28)
    state[0, STATE_PUBLIC_COUNTS_OFFSET : STATE_PUBLIC_COUNTS_OFFSET + 4] = [10 / 27, 5 / 27, 10 / 27, 10 / 27]
    state[0, STATE_LAST_PLAYER_OFFSET + 1] = 1.0
    mask[0, :3] = 1.0
    cands[0, 0, CARD_DIM + idx_pass] = 1.0
    cands[0, 1, CARD_DIM + idx_bomb] = 1.0
    cands[0, 2, CARD_DIM + idx_bomb] = 1.0
    cands[0, 1, idx_mb] = 0.9
    logits[0, :3] = np.log(np.array([0.40, 0.32, 0.28], dtype=np.float32))

    # Row 1: Partner has 4 cards (<=5), PASS chosen -> partner_le5_oc_rate = 0.0
    state[1, STATE_PUBLIC_COUNTS_OFFSET : STATE_PUBLIC_COUNTS_OFFSET + 4] = [12 / 27, 10 / 27, 4 / 27, 10 / 27]
    state[1, STATE_LAST_PLAYER_OFFSET + 2] = 1.0
    mask[1, :2] = 1.0
    cands[1, 0, CARD_DIM + idx_pass] = 1.0
    cands[1, 1, CARD_DIM + idx_single] = 1.0
    logits[1, :2] = [2.0, -1.0]

    # Row 2: Partner has 16 cards (>=12) on D3, Single chosen with brk=0 -> partner_ge12_small_follow_rate = 1.0
    state[2, STATE_PUBLIC_COUNTS_OFFSET : STATE_PUBLIC_COUNTS_OFFSET + 4] = [12 / 27, 10 / 27, 16 / 27, 10 / 27]
    state[2, STATE_LAST_PLAYER_OFFSET + 2] = 1.0
    mask[2, :2] = 1.0
    cands[2, 0, CARD_DIM + idx_pass] = 1.0
    cands[2, 1, CARD_DIM + idx_single] = 1.0
    cands[2, 1, idx_brk] = 0.0
    logits[2, :2] = [-1.0, 2.0]

    # Row 3: Partner has 16 cards on D3, Single has brk=8.0, PASS chosen
    state[3, STATE_PUBLIC_COUNTS_OFFSET : STATE_PUBLIC_COUNTS_OFFSET + 4] = [12 / 27, 10 / 27, 16 / 27, 10 / 27]
    state[3, STATE_LAST_PLAYER_OFFSET + 2] = 1.0
    mask[3, :2] = 1.0
    cands[3, 0, CARD_DIM + idx_pass] = 1.0
    cands[3, 1, CARD_DIM + idx_single] = 1.0
    cands[3, 1, idx_brk] = 8.0 / 40.0
    logits[3, :2] = [2.0, -1.0]

    chosen = np.array([0, 0, 1, 0], dtype=np.int64)
    audit = audit_behavior_from_arrays(state, cands, mask, chosen, logits=logits)
    assert audit["opp_vote_split_pass_n"] == 1
    assert audit["opp_vote_split_pass_rate"] == 1.0
    assert audit["must_block_pass_rate"] == 1.0
    assert audit["must_block_bomb_pass_rate"] == 1.0
    assert audit["partner_le5_oc_rate"] == 0.0
    assert audit["partner_ge12_small_follow_rate"] == 0.5
    assert audit["partner_card_sensitivity"] == 0.5
    # Both Row 1 (PASS) and Row 2 (PLAY) have brk=0 -> 1/2 = 0.5
    assert audit["partner_brk0_follow_rate"] == 0.5
    assert audit["partner_brk_ge7_follow_rate"] == 0.0
    card_str = format_behavior_scorecard(audit, label="test_v4")
    assert "vsplit=" in card_str and "mb_pass=" in card_str and "le5=" in card_str

    # Retrieval regression gate includes V4 overcall & non-phantom break checks
    checks = run_retrieval_regression_checks()
    assert checks["passed"] is True
    assert checks["checks"]["v4_dynamic_teammate_overcall"]["passed"] is True
    assert checks["checks"]["v4_nonphantom_break_penalty"]["passed"] is True

    # Endgame 2-3 card audit runs cleanly on a fresh selector
    model = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=64, candidate_hidden_dim=48)
    eg = run_endgame_2to3_audit(model, device="cpu")
    assert eg["total"] == 10 and 0.0 <= eg["endgame_2to3_keep_high_acc"] <= 1.0


def test_v4_ppo_smoke_with_shaping_annealing_and_aggressive_opponent(tmp_path: Path):
    out_dir = tmp_path / "v4_ppo_smoke"
    parser = build_ppo_parser()
    args = parser.parse_args([
        "--output", str(out_dir),
        "--train-device", "cpu",
        "--opponent-device", "cpu",
        "--num-workers", "0",
        "--tables-per-worker", "2",
        "--retrieval-budget-sec", "0.2",
        "--rollout-fast-budget",
        "--max-partitions", "4",
        "--min-update-steps", "48",
        "--batch-size", "24",
        "--epochs", "1",
        "--train-iters", "1",
        "--critic-warmup-updates", "1",
        "--critic-replay-epochs", "0",
        "--first-place-bonus", "0.25",
        "--last-place-penalty", "0.25",
        "--double-down-scale", "1.20",
        "--double-up-scale", "1.07",
        "--entropy-coef", "0.012",
        "--entropy-min-coef", "0.004",
        "--entropy-anneal-updates", "4",
        "--rollout-temp", "1.0",
        "--rollout-min-temp", "0.85",
        "--rollout-temp-anneal-updates", "4",
        "--tactical-must-block-share", "0.10",
        "--self-play-prob", "0.40",
        "--anchor-prob", "0.0",
        "--historical-prob", "0.0",
        "--retrieval-prob", "0.20",
        "--aggressive-retrieval-prob", "0.40",
        "--hidden-dim", "64",
        "--candidate-hidden-dim", "48",
        "--max-updates", "3",
        "--save-every-updates", "3",
        "--seed", "42",
    ])
    summary = run_training(args)
    assert summary["global_update"] == 3
    assert "aggressive_retrieval" in summary["league"]
    rows = [json.loads(ln) for ln in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    # Verify rollout_logits flowed into behavior audit & annealing stepped down by update 3
    assert "vote_split_pass_rate" in rows[-1]["behavior"]
    assert rows[2]["train"]["active_entropy_coef"] < rows[1]["train"]["active_entropy_coef"]
    assert rows[2]["train"]["active_rollout_temp"] < rows[1]["train"]["active_rollout_temp"]


def test_v4_package_presets():
    assert package.PHASE2_GPU_V4_ALIGN_CONFIG["label_smoothing"] == 0.01
    assert package.PHASE2_GPU_V4_ALIGN_CONFIG["logit_l2_coef"] == 5.0e-5
    assert package.PHASE2_GPU_V4_TRAIN_CONFIG["first_place_bonus"] == 0.25
    assert package.PHASE2_GPU_V4_TRAIN_CONFIG["last_place_penalty"] == 0.25
    assert package.PHASE2_GPU_V4_TRAIN_CONFIG["double_down_scale"] == 1.20
    assert package.PHASE2_GPU_V4_TRAIN_CONFIG["tactical_must_block_share"] == 0.10
    assert package.PHASE2_GPU_V4_TRAIN_CONFIG["aggressive_retrieval_prob"] == 0.10
    assert package.PHASE2_GPU_V4_TRAIN_CONFIG["entropy_min_coef"] == 0.004
    assert package.PHASE2_GPU_V4_TRAIN_CONFIG["rollout_min_temp"] == 0.85
    probs_sum = (
        package.PHASE2_GPU_V4_TRAIN_CONFIG["self_play_prob"]
        + package.PHASE2_GPU_V4_TRAIN_CONFIG["anchor_prob"]
        + package.PHASE2_GPU_V4_TRAIN_CONFIG["aligned_anchor_prob"]
        + package.PHASE2_GPU_V4_TRAIN_CONFIG["historical_prob"]
        + package.PHASE2_GPU_V4_TRAIN_CONFIG["retrieval_prob"]
        + package.PHASE2_GPU_V4_TRAIN_CONFIG["aggressive_retrieval_prob"]
    )
    assert math.isclose(probs_sum, 1.0, abs_tol=1e-9)
