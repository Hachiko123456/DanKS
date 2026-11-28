"""Unit tests for M2.1 KSCB human-data strict replay, split isolation, and format variants."""
from __future__ import annotations

import copy
import random

import pytest

from guandan import Environment
from guandan.engine.types import Card, Move
from DanKS.training.env_adapter import GuandanTrainingEnv
from DanKS.training.kscb_replay import (
    kscb_level_to_rank,
    kscb_tile_to_engine_card,
    match_split,
    replay_kscb_round,
)


_NIBBLE_BY_SUIT = {"S": 1, "H": 2, "C": 3, "D": 4}
_NIBBLE_BY_RANK = {
    "A": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7,
    "8": 8, "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13,
}


def _engine_to_kscb_tile(card_str: str) -> int:
    if card_str == "SB":
        return 94
    if card_str == "HR":
        return 95
    return (_NIBBLE_BY_SUIT[card_str[0]] << 4) | _NIBBLE_BY_RANK[card_str[1]]


def _synthetic_round(*, level: str = "7", level_format: str = "data", with_tribute: bool = False, missing_score: bool = False):
    """Simulate a real legal round via guandan.engine.Table and serialize to KSCB JSON format."""
    env = GuandanTrainingEnv(mode="single_random_level", levels=(level,), seed=42)
    obs = env.reset_segment(level=level, first_player=1)
    assert env.game is not None
    # Capture initial hands BEFORE play (and optionally synthesize a valid pre-play tribute exchange).
    final_hands = [[str(c) for c in env.game.players[s].hand_cards] for s in range(4)]
    dealt_hands = copy.deepcopy(final_hands)
    tribute_events = []
    if with_tribute:
        # Seat 0 gave card_a to seat 1, seat 1 returned card_b to seat 0 -> invert to get dealt hands.
        card_a = final_hands[1][0]
        card_b = final_hands[0][0]
        dealt_hands[1].remove(card_a)
        dealt_hands[0].append(card_a)
        dealt_hands[0].remove(card_b)
        dealt_hands[1].append(card_b)
        tribute_events.append({
            "event_id": 8,
            "uid": "A5",
            "data": [
                {"from": "U0", "uid": "U1", "tile": _engine_to_kscb_tile(card_a), "type": 2},
                {"from": "U1", "uid": "U0", "tile": _engine_to_kscb_tile(card_b), "type": 1},
            ],
        })

    # Deliberately scramble players order to verify chair_id mapping.
    players = [
        {"chair_id": 3, "uid": "U2"},
        {"chair_id": 1, "uid": "U0"},
        {"chair_id": 4, "uid": "U3"},
        {"chair_id": 2, "uid": "U1"},
    ]
    uid_of = {0: "U0", 1: "U1", 2: "U2", 3: "U3"}
    lvl_int = _NIBBLE_BY_RANK[level]
    if level_format == "tiles":
        e1 = {"event_id": 1, "tiles": [lvl_int, 2], "uid": "U1"}
    else:
        e1 = {"event_id": 1, "data": {"hostteam": {"level": lvl_int, "toptimes": 0}, "guestteam": {"level": 2, "toptimes": 0}}, "uid": "U1"}

    events = [e1]
    for s in range(4):
        events.append({"event_id": 2, "uid": uid_of[s], "tiles": [_engine_to_kscb_tile(c) for c in dealt_hands[s]]})
    events.extend(tribute_events)

    rng = random.Random(99)
    outcome = None
    while obs is not None:
        non_pass = [a for a in obs.legal_actions if a.kind != "PASS"]
        choice = max(non_pass, key=lambda a: (len(a.cards), rng.random())) if non_pass else obs.legal_actions[0]
        if choice.kind == "PASS":
            events.append({"event_id": 4, "uid": uid_of[obs.seat]})
        else:
            eng_cards = env.game.legal_moves.action_list[choice.index][2]
            events.append({"event_id": 3, "uid": uid_of[obs.seat], "tiles": [_engine_to_kscb_tile(c) for c in eng_cards]})
        obs, outcome = env.step(choice)

    assert outcome is not None
    result_players = []
    for s in range(4):
        win_idx = 1.0 if s == outcome.first_seat else (0.0 if missing_score else 2.0)
        result_players.append({"uid": uid_of[s], "win_index": win_idx, "is_banker": s % 2 == 0, "hand": None})
    result = {"levelup": float(outcome.rank_inc) if not missing_score else None, "players": result_players}
    return {"players": players, "events": events, "result": result}, outcome


def test_kscb_tile_and_level_mapping():
    assert kscb_tile_to_engine_card(94) == "SB"
    assert kscb_tile_to_engine_card(95) == "HR"
    assert kscb_tile_to_engine_card(0x27) == "H7"
    assert kscb_tile_to_engine_card(0x11) == "SA"
    assert kscb_tile_to_engine_card(0x4D) == "DK"
    assert kscb_level_to_rank(1) == "A"
    assert kscb_level_to_rank(10) == "T"
    assert kscb_level_to_rank(13) == "K"


def test_kscb_match_split_deterministic_and_balanced():
    splits = [match_split(f"GD_MATCH_{i:04d}") for i in range(500)]
    assert splits == [match_split(f"GD_MATCH_{i:04d}") for i in range(500)]
    assert 350 <= splits.count("train") <= 450
    assert 25 <= splits.count("val") <= 75
    assert 25 <= splits.count("test") <= 75


@pytest.mark.parametrize("level,fmt,tri", [("2", "tiles", False), ("7", "data", True), ("A", "data", False)])
def test_replay_kscb_round_accepts_both_formats_and_tribute(level, fmt, tri):
    round_obj, outcome = _synthetic_round(level=level, level_format=fmt, with_tribute=tri)
    res = replay_kscb_round("GD_TEST_001", 0, round_obj, build_observations=True)
    assert res.ok, res.reason
    assert res.level == level
    assert res.tribute_kind == ("single" if tri else "none")
    assert res.value_valid is True
    assert len(res.decisions) == outcome.steps
    for d in res.decisions:
        assert not d.context.known_hand_cards
        assert len(d.all_hands) == 4
        assert abs(d.value_target) == pytest.approx(float(outcome.rank_inc))


def test_replay_kscb_round_masks_missing_value_and_rejects_illegal_or_swapped():
    round_obj, _ = _synthetic_round(level="5", missing_score=True)
    res = replay_kscb_round("GD_TEST_002", 0, round_obj, build_observations=True)
    assert res.ok and res.value_valid is False
    assert all(d.value_target is None and not d.value_valid for d in res.decisions)

    # Illegal card play rejected
    bad = copy.deepcopy(round_obj)
    first_play = next(e for e in bad["events"] if e["event_id"] == 3)
    first_play["tiles"] = [94, 94, 95, 95, 0x12]  # illegal 5-card combo
    bad_res = replay_kscb_round("GD_TEST_003", 0, bad, build_observations=False)
    assert not bad_res.ok and bad_res.reason == "illegal_human_action"

    # Seat-swap event_id=14 cleanly rejected
    swapped = copy.deepcopy(round_obj)
    swapped["events"].insert(1, {"event_id": 14, "data": {"swap1chair": 4, "swap2chair": 3}})
    swap_res = replay_kscb_round("GD_TEST_004", 0, swapped, build_observations=False)
    assert not swap_res.ok and swap_res.reason == "seat_swap_event14"
