"""Unit and contract tests for Phase 1 RetrievalBudget and intent-preserving prefilter."""
from __future__ import annotations

from collections import Counter
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("DanKS") is None,
    reason="DanKS V3 package is not on PYTHONPATH",
)


def _double_wild_lead_hand():
    return [
        "H2", "C2", "S2", "D2",
        "H3", "S3", "C3", "D3", "H3",
        "S4", "H4", "D4",
        "D5", "C5", "S5",
        "H6", "C7", "D7", "C8", "H9", "D9", "HT", "HA", "CA", "RJ",
    ]


def _lead_ctx(hand, level="3"):
    from DanKS.retrieval.context import build_context

    return build_context(
        dict(
            my_seat=1,
            curRank=level,
            public_counts=[len(hand), 25, 26, 26],
            current_kind="Lead",
            current_rank=None,
            current_size=0,
            last_player=None,
            played_cards=[],
            history=[],
        )
    )


def test_budget_validation_rejects_invalid_values():
    from DanKS.retrieval.budget import RetrievalBudget

    with pytest.raises(ValueError):
        RetrievalBudget(time_budget_sec=-1.0)
    with pytest.raises(ValueError):
        RetrievalBudget(time_budget_sec=float("nan"))
    with pytest.raises(ValueError):
        RetrievalBudget(soft_budget_ratio=0.95, hard_budget_ratio=0.90)
    with pytest.raises(ValueError):
        RetrievalBudget(chunk_size=0)


def test_masked_super_groups_matches_fresh_generation():
    from DanKS.retrieval.context import build_context
    from DanKS.retrieval.partitioner import FullSearchPartitioner

    hand = ["H2", "S3", "H3", "C3", "D4", "H4", "S5", "H5", "S6", "H7", "S8", "H9"]
    sub = ["H2", "S3", "H3", "D4", "S5", "S6", "H7", "S8"]
    ctx = build_context(dict(my_seat=0, curRank="2", public_counts=[len(hand), 10, 10, 10]))
    part = FullSearchPartitioner(use_native=False)
    masked = part.prepare_masked_super_groups(hand, ctx)
    filtered = part.filter_masked_super_groups(masked, sub)
    fresh = part._generate_groups(sub, ctx)

    def sig(groups):
        return {
            (g.kind, g.rank, g.cards, tuple(g.meta.get("wild_as", ())))
            for g in groups
        }

    assert sig(filtered) == sig(fresh)


def test_intent_prefilter_prevents_bomb_and_lead_saturation():
    from DanKS.retrieval.action_generator import ActionGenerator
    from DanKS.retrieval.budget import RetrievalBudget
    from DanKS.retrieval.ranker import StructuralCandidateRanker
    from DanKS.retrieval.rules import is_bomb_kind, normalize_kind

    hand = _double_wild_lead_hand()
    ctx = _lead_ctx(hand, level="3")
    gen = ActionGenerator()
    legal = list(gen.generate(hand, ctx))
    assert len(legal) > 200

    budget = RetrievalBudget.realtime(time_budget_sec=1.5, action_limit=96)
    ranker = StructuralCandidateRanker(max_partitions=8, budget=budget)
    rows = ranker.rank(hand, legal, ctx, top_k=10)
    assert 1 <= len(rows) <= 10
    legal_ids = {a.index for a in legal}
    assert all(r.action.index in legal_ids for r in rows)
    # Ordinary plays must NOT be starved out by wildcard StraightFlush/Bomb variants.
    ordinary_kinds = {
        normalize_kind(r.action.kind)
        for r in rows
        if not is_bomb_kind(r.action.kind)
    }
    assert len(ordinary_kinds) >= 2
    assert ranker.last_rank_stats["elapsed_sec"] < 2.0


def test_hard_deadline_degradation_returns_valid_legal_finite_topk():
    import numpy as np
    from DanKS.retrieval.action_generator import ActionGenerator
    from DanKS.retrieval.budget import RetrievalBudget
    from DanKS.retrieval.ranker import StructuralCandidateRanker
    from DanKS.training.featurizer import featurize_topk

    hand = _double_wild_lead_hand()
    ctx = _lead_ctx(hand, level="3")
    legal = list(ActionGenerator().generate(hand, ctx))
    # Force an immediate hard deadline to exercise Stage-2 residual fallback.
    budget = RetrievalBudget.realtime(time_budget_sec=1e-4, action_limit=80)
    ranker = StructuralCandidateRanker(max_partitions=8, budget=budget)
    rows = ranker.rank(hand, legal, ctx, top_k=10)

    assert len(rows) == 10
    assert ranker.last_rank_stats["degradation_stage"] == 2
    assert ranker.last_rank_stats["budget_hit"] is True
    legal_ids = {a.index for a in legal}
    for row in rows:
        assert row.action.index in legal_ids
        after = Counter(hand) - Counter(row.action.cards)
        assert Counter(row.partition.cards) == after
    state, cands, mask = featurize_topk(hand, ctx, rows)
    assert np.isfinite(state).all()
    assert np.isfinite(cands).all()
    assert np.isfinite(mask).all()
    assert np.any(mask > 0)


def test_budget_none_preserves_legacy_ranker_outputs():
    from DanKS.retrieval.context import build_context
    from DanKS.retrieval.models import ActionCandidate
    from DanKS.retrieval.ranker import StructuralCandidateRanker

    hand = ["S3", "H3", "C4", "D5", "S6", "H7", "C8"]
    ctx = build_context(dict(my_seat=0, curRank="2", public_counts=[7, 6, 6, 6]))
    actions = [
        ActionCandidate(0, "Single", ("S3",), "3"),
        ActionCandidate(1, "Pair", ("S3", "H3"), "3"),
        ActionCandidate(2, "Single", ("C8",), "8"),
    ]
    r1 = StructuralCandidateRanker(max_partitions=8, budget=None)
    r2 = StructuralCandidateRanker(max_partitions=8)
    out1 = r1.rank(hand, actions, ctx, top_k=10)
    out2 = r2.rank(hand, actions, ctx, top_k=10)
    assert [(r.action.index, r.score) for r in out1] == [(r.action.index, r.score) for r in out2]
