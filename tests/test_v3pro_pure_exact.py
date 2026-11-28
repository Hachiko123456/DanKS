"""Unit and contract tests for Phase 1 V3Pro pure-exact search, timeout, and table bridge."""
from __future__ import annotations

from collections import Counter
import importlib.util
import time

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("DanKSPro") is None,
    reason="optional V3Pro package is not on PYTHONPATH",
)


def _small_table(hands=(("S3", "S5"), ("S4",), ("S6",), ("S7",)), level="2"):
    from guandan.engine import Environment
    from guandan.engine.types import Card, Phase

    env = Environment(allow_step_back=True, first_player=0)
    for seat in range(4):
        env.add_player(str(seat), seat)
    env.start()
    env.state.update_order("2", level)
    env.set_rank(Card.RANKS.index(level), belongs=0)
    for player, hand in zip(env.players, hands):
        player.rank = Card.RANKS.index(level)
        player.hand_cards = []
        player.hearts_num = 0
        for card in hand:
            player.add_card(card, level)
            if card == f"H{level}":
                player.hearts_num += 1
    env.state.reset()
    env.settlement.clear()
    for seat, hand in enumerate(hands):
        if not hand:
            env.settlement.add(seat)
    env.first_action(0)
    env.action_first = True
    env.act([], 0, Phase.PLAY)
    env.state.current_pos = 0
    env.loop = env.play
    env.trace.clear()
    return env


def _public_history_for(env):
    from DanKSPro.endgame import information

    remaining = Counter(str(c) for p in env.players for c in p.hand_cards)
    played = list((Counter(information.canonical_double_deck()) - remaining).elements())
    history, offset = [], 0
    for seat, player in enumerate(env.players):
        need = 27 - len(player.hand_cards)
        for card in played[offset : offset + need]:
            history.append(
                dict(
                    pos=seat,
                    cards=[card],
                    kind="Single",
                    rank=card if card in {"BJ", "RJ"} else card[1:],
                )
            )
        offset += need
    return played, history


def test_exact_solver_wall_clock_timeout_restores_and_hides_partial_values():
    from DanKSPro.endgame import exact, runtime

    env = _small_table((("S3", "S5", "S8"), ("S4", "S9"), ("S6",), ("S7",)))
    before = exact.restoration_key(env, 0)
    result = exact.solve_root_actions_transactional(
        env,
        (0, 1, 2),
        500_000,
        exact.ExactTranspositionTable(),
        runtime.reward_by_order,
        True,
        deadline=time.perf_counter() - 1.0,
    )
    assert result["status"] == "time_budget_exceeded"
    assert "values" not in result
    assert exact.restoration_key(env, 0) == before


def test_pro_policy_pure_exact_opt_in_bypasses_expert_lock_and_fixes_blunder():
    torch = pytest.importorskip("torch")
    from DanKSPro import ProPolicy, PureExactConfig
    from DanKSPro.adapter import public_context, wire_actions
    from DanKSPro.endgame import exact
    from DanKSPro.endgame.runtime import public_observation

    # Seat 0 holds S3 and SA; opponents hold S4 and S7, partner holds S6.
    # Playing S3 loses lead to S4/S7 (partner S6 may not win first), whereas SA wins
    # trick immediately and guarantees finishing first with S3!
    # Force dummy model to prefer S3 (wrong) over SA (winning) so pure-exact must fix it.
    env = _small_table((("S3", "SA"), ("S4",), ("S6",), ("S7",)))
    played, history = _public_history_for(env)
    obs = public_observation(env)
    actions = wire_actions(env.legal_moves.action_list)
    ctx, events = public_context(obs, history, actions)

    class AlwaysFirstSlotModel(torch.nn.Module):
        def forward(self, state, cands, mask, hist):
            logits = torch.full((1, 10), -100.0)
            logits[0, 0] = 5.0
            logits[0, 1] = 1.0
            return logits, torch.zeros(1)

    # First verify default (no PureExactConfig) stays locked.
    locked = ProPolicy(AlwaysFirstSlotModel())
    _, rec_locked = locked.act(obs["hand"], ctx, actions, history=events)
    res_locked = locked.refine_endgame(
        env,
        actor_seat=0,
        actor_hand=obs["hand"],
        played_cards=played,
        public_counts=obs["public_counts"],
        record=rec_locked,
    )
    assert rec_locked["trace"]["endgame"]["reason"] == "expert_unavailable"
    assert res_locked == rec_locked["trace"]["rules_action"]

    # Now enable PureExactConfig (no specialist weights!) and confirm exact search runs.
    cfg = PureExactConfig(
        enabled=True,
        max_total_remaining=8,
        max_allocations=128,
        time_budget_sec=1.0,
    )
    policy = ProPolicy(AlwaysFirstSlotModel(), pure_exact_config=cfg)
    baseline, record = policy.act(obs["hand"], ctx, actions, history=events)
    before = exact.restoration_key(env, 0)
    final = policy.refine_endgame(
        env,
        actor_seat=0,
        actor_hand=obs["hand"],
        played_cards=played,
        public_counts=obs["public_counts"],
        record=record,
    )
    assert exact.restoration_key(env, 0) == before
    eg = record["trace"]["endgame"]
    assert eg["mode"] == "pure_exact"
    assert eg["status"] == "complete"
    # Playing SA guarantees seat 0 goes out first in ALL 6 hidden allocations.
    sa_index = next(a.index for a in actions if a.cards == ("SA",))
    assert final == sa_index
    if baseline != sa_index:
        assert eg["applied"] is True
        assert eg["reason"] == "pure_exact_verified"


def test_pro_policy_pure_exact_timeout_fails_closed_and_restores():
    torch = pytest.importorskip("torch")
    from DanKSPro import ProPolicy, PureExactConfig
    from DanKSPro.adapter import public_context, wire_actions
    from DanKSPro.endgame import exact
    from DanKSPro.endgame.runtime import public_observation

    env = _small_table((("S3", "S5", "S8"), ("S4", "S9"), ("S6",), ("S7",)))
    played, history = _public_history_for(env)
    obs = public_observation(env)
    actions = wire_actions(env.legal_moves.action_list)
    ctx, events = public_context(obs, history, actions)

    class DummyModel(torch.nn.Module):
        def forward(self, state, cands, mask, hist):
            return torch.zeros((1, 10)), torch.zeros(1)

    cfg = PureExactConfig(
        enabled=True,
        max_total_remaining=10,
        max_allocations=128,
        time_budget_sec=1e-6,
    )
    policy = ProPolicy(DummyModel(), pure_exact_config=cfg)
    baseline, record = policy.act(obs["hand"], ctx, actions, history=events)
    before = exact.restoration_key(env, 0)
    final = policy.refine_endgame(
        env,
        actor_seat=0,
        actor_hand=obs["hand"],
        played_cards=played,
        public_counts=obs["public_counts"],
        record=record,
    )
    assert final == baseline
    assert exact.restoration_key(env, 0) == before
    assert record["trace"]["endgame"]["applied"] is False
    assert record["trace"]["endgame"]["reason"] == "time_budget_exceeded"


def test_reconstruct_public_table_matches_lead_follow_and_finished_seats():
    from DanKSPro.adapter import wire_actions
    from DanKSPro.endgame.public_table import reconstruct_public_table
    from DanKSPro.endgame import information

    # Level K, seat 1 already finished, seat 2 leading with 3 cards, seats 0 and 3 hold 2 cards each.
    actor_hand = ["S5", "H5", "RK".replace("RK", "RJ")]
    unseen_rem = Counter(["S3", "D4", "C7", "S9"])
    all_rem = Counter(actor_hand) + unseen_rem
    played = list((Counter(information.canonical_double_deck()) - all_rem).elements())

    env_lead = reconstruct_public_table(
        level="K",
        actor_seat=2,
        actor_hand=actor_hand,
        played_cards=played,
        public_counts=[2, 0, 3, 2],
        finished_players=[1],
        following=False,
    )
    assert env_lead.rank == "K"
    assert env_lead.settlement.order == [1]
    assert env_lead.state.current_pos == 2
    assert env_lead.action_first is True
    lead_moves = wire_actions(env_lead.legal_moves.action_list)
    assert any(m.kind == "Pair" and m.rank == "5" for m in lead_moves)
    assert not any(m.kind == "PASS" for m in lead_moves)

    env_follow = reconstruct_public_table(
        level="K",
        actor_seat=2,
        actor_hand=actor_hand,
        played_cards=played,
        public_counts=[2, 0, 3, 2],
        finished_players=[1],
        following=True,
        greater_pos=0,
        greater_action=("Single", "4", ("S4",)),
    )
    assert env_follow.action_first is False
    assert env_follow.state.greater_pos == 0
    follow_moves = wire_actions(env_follow.legal_moves.action_list)
    assert any(m.kind == "PASS" for m in follow_moves)
    assert any(m.kind == "Single" and m.rank == "RJ" for m in follow_moves)
