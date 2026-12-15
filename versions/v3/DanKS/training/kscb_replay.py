"""Strict engine-verified replay and match-level splitting for CardKS/KSCB human Guandan data."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from guandan import Environment
from guandan.engine.types import Card, DIGITAL, parse, cmp_hand

from DanKS.retrieval.cards import normalize_cards
from DanKS.retrieval.context import RetrievalContext, build_context
from DanKS.retrieval.models import ActionCandidate
from DanKS.training.env_adapter import (
    ALL_LEVELS,
    engine_card_to_v3,
    engine_hand_v3,
    engine_legal_actions,
    _trick_fields,
)
from DanKS.training.featurizer import IncrementalHistoryFeaturizer


PINNED_KSCB_COMMIT = "1e5c5d1b7634a4eb973ad3364a46ef494074e205"
PINNED_KSCB_SHA256 = "72377a12553c85c2f3ecdc7fede553ef1382ac5465179606a623bc61f9648cfa"

_SUIT_BY_NIBBLE = {1: "S", 2: "H", 3: "C", 4: "D"}
_RANK_BY_NIBBLE = {
    1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7",
    8: "8", 9: "9", 10: "T", 11: "J", 12: "Q", 13: "K",
}
# Best-effort KSCB pattern -> V3 normalized kind hints for disambiguating identical card multisets.
_KSCB_PATTERN_HINTS: dict[int, tuple[str, ...]] = {
    1: ("Single",),
    2: ("Pair",),
    3: ("Triple",),
    4: ("TriplePlus",),
    5: ("Straight",),
    6: ("StraightPair",),
    7: ("StraightTriple",),
    8: ("StraightFlush", "Bomb"),
    9: ("Bomb",),
    10: ("FourKings", "Bomb"),
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def kscb_tile_to_engine_card(tile: int) -> str:
    """Convert KSCB integer card code into guandan.engine string card code."""
    if type(tile) is not int:
        raise ValueError(f"KSCB tile must be int, got {tile!r}")
    if tile == 94:
        return "SB"
    if tile == 95:
        return "HR"
    suit = _SUIT_BY_NIBBLE.get(tile >> 4)
    rank = _RANK_BY_NIBBLE.get(tile & 0x0F)
    if suit is None or rank is None:
        raise ValueError(f"unknown KSCB tile code: {tile}")
    return suit + rank


def kscb_level_to_rank(value: int) -> str:
    rank = _RANK_BY_NIBBLE.get(int(value))
    if rank is None or rank not in ALL_LEVELS:
        raise ValueError(f"invalid KSCB level value: {value!r}")
    return rank


def match_split(sample_id: str) -> str:
    """Deterministic match-level 80/10/10 split preventing cross-split round leakage."""
    bucket = int(hashlib.sha256(f"kscb-split-v1:{sample_id}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < 80:
        return "train"
    if bucket < 90:
        return "val"
    return "test"


@dataclass
class ReplayedDecision:
    sample_id: str
    split: str
    round_index: int
    step_index: int
    seat: int
    level: str
    tribute_kind: str
    hand: list[str]
    legal_actions: list[ActionCandidate]
    human_action: ActionCandidate
    context: RetrievalContext
    history: Any  # np.ndarray (15, 61)
    all_hands: list[list[str]]  # privileged, ONLY for team_belief labels
    value_target: float | None
    value_valid: bool
    finish_rank: int | None = None


@dataclass
class RoundReplayResult:
    ok: bool
    reason: str
    sample_id: str
    split: str
    round_index: int
    level: str = ""
    tribute_kind: str = "none"
    value_valid: bool = False
    decisions: list[ReplayedDecision] = field(default_factory=list)


def _extract_level(events: list[dict[str, Any]]) -> str | None:
    e1 = next((e for e in events if e.get("event_id") == 1), None)
    if e1 is None:
        return None
    if isinstance(e1.get("tiles"), list) and len(e1["tiles"]) >= 1:
        return kscb_level_to_rank(int(e1["tiles"][0]))
    data = e1.get("data")
    if isinstance(data, dict):
        host = data.get("hostteam")
        if isinstance(host, dict) and host.get("level") is not None:
            return kscb_level_to_rank(int(host["level"]))
    return None


def _extract_finish_ranks(
    round_obj: dict[str, Any],
    uid_to_seat: dict[str, int],
) -> dict[int, int]:
    """Extract per-seat finishing rank (1..4) when present in round result."""
    result = round_obj.get("result")
    if not isinstance(result, dict):
        return {}
    players = result.get("players")
    if not isinstance(players, list) or len(players) != 4:
        return {}
    ranks: dict[int, int] = {}
    for p in players:
        uid = p.get("uid")
        win_idx = p.get("win_index")
        if uid in uid_to_seat and win_idx is not None:
            try:
                r = int(round(float(win_idx)))
            except (TypeError, ValueError):
                continue
            if 1 <= r <= 4:
                ranks[uid_to_seat[uid]] = r
    return ranks


def _extract_value_targets(
    round_obj: dict[str, Any],
    uid_to_seat: dict[str, int],
) -> tuple[dict[int, float] | None, bool]:
    """Derive raw grade-gain value targets (±1/±2/±3) only when unambiguous."""
    result = round_obj.get("result")
    if not isinstance(result, dict):
        return None, False
    levelup = result.get("levelup")
    players = result.get("players")
    if levelup is None or not isinstance(players, list) or len(players) != 4:
        return None, False
    try:
        inc = int(round(float(levelup)))
    except (TypeError, ValueError):
        return None, False
    if inc not in {1, 2, 3}:
        return None, False
    first_seats = []
    for p in players:
        uid = p.get("uid")
        if uid not in uid_to_seat:
            return None, False
        win_idx = p.get("win_index")
        if win_idx is not None and int(round(float(win_idx))) == 1:
            first_seats.append(uid_to_seat[uid])
    if len(first_seats) != 1:
        return None, False
    winner_team = first_seats[0] % 2
    targets = {
        seat: float(inc if seat % 2 == winner_team else -inc)
        for seat in range(4)
    }
    return targets, True


def _build_engine_from_hands(
    *,
    hands_engine: list[list[str]],
    level: str,
    first_player: int,
) -> Environment:
    game = Environment(first_player=first_player)
    for seat in range(4):
        game.add_player(f"p{seat}", seat)
    rank_idx = Card.RANKS.index(level)
    game.state.update_order(game.rank, level)
    game.set_rank(rank=rank_idx, belongs=first_player % 2)
    for seat in range(4):
        player = game.players[seat]
        player.reset(play_area=None, stuck_times=0, rank=rank_idx, hearts_num=0)
        player.hand_cards = []
        for label in hands_engine[seat]:
            card = Card(label[0], label[1], DIGITAL[label])
            if card.rank == level and card.suit == "H":
                player.hearts_num += 1
            idx = 0
            while idx != len(player.hand_cards):
                if cmp_hand(card, player.hand_cards[idx], level, False):
                    player.hand_cards.insert(idx, card)
                    break
                idx += 1
            if idx == len(player.hand_cards):
                player.hand_cards.append(card)
    game.settlement.clear()
    game.state.reset()
    game.first_action(first_player)
    game.action_first = True
    game.state.current_pos = first_player
    game.loop = game.play
    return game


def _match_human_action(
    ev: dict[str, Any],
    legal: list[ActionCandidate],
) -> ActionCandidate | None:
    eid = ev.get("event_id")
    if eid == 4:
        return next((a for a in legal if a.kind == "PASS"), None)
    if eid != 3:
        return None
    raw_tiles = ev.get("tiles")
    if not isinstance(raw_tiles, list) or not raw_tiles:
        return None
    try:
        target_cards = Counter(
            normalize_cards([engine_card_to_v3(kscb_tile_to_engine_card(int(t))) for t in raw_tiles])
        )
    except (TypeError, ValueError):
        return None
    matches = [a for a in legal if a.kind != "PASS" and Counter(a.cards) == target_cards]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    pat = ev.get("pattern")
    hints = _KSCB_PATTERN_HINTS.get(int(pat), ()) if pat is not None else ()
    for hint in hints:
        for cand in matches:
            if cand.kind == hint:
                return cand
    return matches[0]


def replay_kscb_round(
    sample_id: str,
    round_index: int,
    round_obj: dict[str, Any],
    *,
    build_observations: bool = True,
) -> RoundReplayResult:
    """Strictly replay one KSCB round through guandan.engine.Table."""
    split = match_split(sample_id)
    players = round_obj.get("players")
    events = round_obj.get("events")
    if not isinstance(players, list) or len(players) != 4 or not isinstance(events, list):
        return RoundReplayResult(False, "malformed_round", sample_id, split, round_index)

    # Reject seat-swap (event_id=14 with nonzero swap chairs) cleanly rather than guessing chair remap.
    for ev in events:
        if ev.get("event_id") == 14:
            data = ev.get("data") or {}
            if isinstance(data, dict) and (data.get("swap1chair") or data.get("swap2chair")):
                return RoundReplayResult(False, "seat_swap_event14", sample_id, split, round_index)

    uid_to_seat: dict[str, int] = {}
    for p in players:
        uid = p.get("uid")
        chair = p.get("chair_id")
        if not isinstance(uid, str) or chair not in (1, 2, 3, 4):
            return RoundReplayResult(False, "invalid_players", sample_id, split, round_index)
        uid_to_seat[uid] = int(chair) - 1
    if set(uid_to_seat.values()) != {0, 1, 2, 3}:
        return RoundReplayResult(False, "duplicate_chair_id", sample_id, split, round_index)

    level = _extract_level(events)
    if level is None:
        return RoundReplayResult(False, "missing_level", sample_id, split, round_index)

    # Reconstruct dealt 27-card hands (event_id=2).
    dealt: dict[int, list[str]] = {}
    for ev in events:
        if ev.get("event_id") == 2:
            uid = ev.get("uid")
            tiles = ev.get("tiles")
            if uid not in uid_to_seat or not isinstance(tiles, list) or len(tiles) != 27:
                return RoundReplayResult(False, "invalid_deal_event", sample_id, split, round_index)
            seat = uid_to_seat[uid]
            try:
                dealt[seat] = [kscb_tile_to_engine_card(int(t)) for t in tiles]
            except (TypeError, ValueError):
                return RoundReplayResult(False, "unknown_card_code", sample_id, split, round_index)
    if len(dealt) != 4:
        return RoundReplayResult(False, "missing_deal_seats", sample_id, split, round_index)

    hands = [list(dealt[s]) for s in range(4)]

    # Verify exact double-deck 108-card conservation before tribute.
    deck_counts = Counter(c for h in hands for c in h)
    if sum(deck_counts.values()) != 108 or len(deck_counts) != 54 or any(v != 2 for v in deck_counts.values()):
        return RoundReplayResult(False, "deck_conservation_failed", sample_id, split, round_index)

    # Apply tribute / back transfers once from canonical event_id=8 (or mark anti-tribute from event_id=5).
    tribute_kind = "none"
    has_anti = any(e.get("event_id") == 5 for e in events)
    e8_list = [e for e in events if e.get("event_id") == 8]
    if has_anti and not e8_list:
        tribute_kind = "anti"
    elif e8_list:
        tri_count = 0
        for e8 in e8_list:
            transfers = e8.get("data")
            if not isinstance(transfers, list):
                return RoundReplayResult(False, "invalid_tribute_event8", sample_id, split, round_index)
            for item in transfers:
                if not isinstance(item, dict):
                    return RoundReplayResult(False, "invalid_tribute_item", sample_id, split, round_index)
                uid_from = item.get("from")
                uid_to = item.get("uid")
                tile = item.get("tile")
                if uid_from not in uid_to_seat or uid_to not in uid_to_seat or tile is None:
                    return RoundReplayResult(False, "invalid_tribute_endpoints", sample_id, split, round_index)
                try:
                    card_str = kscb_tile_to_engine_card(int(tile))
                except (TypeError, ValueError):
                    return RoundReplayResult(False, "unknown_tribute_card", sample_id, split, round_index)
                s_from = uid_to_seat[uid_from]
                s_to = uid_to_seat[uid_to]
                if card_str not in hands[s_from]:
                    return RoundReplayResult(False, "tribute_card_not_in_hand", sample_id, split, round_index)
                hands[s_from].remove(card_str)
                hands[s_to].append(card_str)
                if item.get("type") == 2:
                    tri_count += 1
        tribute_kind = "double" if tri_count >= 2 else ("single" if tri_count == 1 else "none")
        if any(len(h) != 27 for h in hands):
            return RoundReplayResult(False, "post_tribute_hand_size_mismatch", sample_id, split, round_index)

    play_events = [e for e in events if e.get("event_id") in (3, 4)]
    if not play_events or play_events[0].get("event_id") != 3:
        return RoundReplayResult(False, "no_opening_play", sample_id, split, round_index)
    first_uid = play_events[0].get("uid")
    if first_uid not in uid_to_seat:
        return RoundReplayResult(False, "invalid_first_uid", sample_id, split, round_index)
    first_seat = uid_to_seat[first_uid]

    value_targets, value_valid = _extract_value_targets(round_obj, uid_to_seat)
    finish_ranks = _extract_finish_ranks(round_obj, uid_to_seat)

    game = _build_engine_from_hands(hands_engine=hands, level=level, first_player=first_seat)
    history: list[dict[str, Any]] = []
    played_cards: list[str] = []
    encoder = IncrementalHistoryFeaturizer()
    encoder.reset()
    decisions: list[ReplayedDecision] = []

    for step_idx, ev in enumerate(play_events):
        if game.loop.__func__ is not Environment.play:
            return RoundReplayResult(False, "events_after_round_over", sample_id, split, round_index, level, tribute_kind)
        uid = ev.get("uid")
        if uid not in uid_to_seat:
            return RoundReplayResult(False, "invalid_event_uid", sample_id, split, round_index, level, tribute_kind)
        seat = uid_to_seat[uid]
        if seat != int(game.state.current_pos):
            return RoundReplayResult(False, "turn_order_mismatch", sample_id, split, round_index, level, tribute_kind)

        legal = engine_legal_actions(game)
        matched = _match_human_action(ev, legal)
        if matched is None:
            return RoundReplayResult(False, "illegal_human_action", sample_id, split, round_index, level, tribute_kind)

        if build_observations:
            hand_v3 = engine_hand_v3(game, seat)
            current_kind, current_rank, current_size, last_player = _trick_fields(game)
            counts = [len(p.hand_cards) for p in game.players]
            rel_counts = [counts[(seat + offset) % 4] for offset in range(4)]
            ctx = build_context(
                {
                    "my_seat": seat,
                    "history_my_seat": seat,
                    "curRank": game.rank,
                    "public_counts": rel_counts,
                    "current_kind": current_kind,
                    "current_rank": current_rank,
                    "current_size": current_size,
                    "last_player": last_player,
                    "played_cards": list(played_cards),
                    "history": history,
                }
            )
            hist_arr = encoder.features(history, my_seat=seat)
            all_hands = [engine_hand_v3(game, s) for s in range(4)]
            decisions.append(
                ReplayedDecision(
                    sample_id=sample_id,
                    split=split,
                    round_index=round_index,
                    step_index=step_idx,
                    seat=seat,
                    level=level,
                    tribute_kind=tribute_kind,
                    hand=hand_v3,
                    legal_actions=legal,
                    human_action=matched,
                    context=ctx,
                    history=hist_arr,
                    all_hands=all_hands,
                    value_target=value_targets[seat] if value_targets is not None else None,
                    value_valid=value_valid,
                    finish_rank=finish_ranks.get(seat),
                )
            )

        game.loop({"actIndex": matched.index})
        history.append(
            {
                "pos": seat,
                "kind": matched.kind,
                "rank": matched.rank,
                "cards": list(matched.cards),
            }
        )
        played_cards.extend(matched.cards)

    finished = (
        game.loop.__func__ is not Environment.play
        or (bool(game.settlement.order) and game.settlement.episode_over())
    )
    if not finished:
        return RoundReplayResult(False, "incomplete_round", sample_id, split, round_index, level, tribute_kind)

    return RoundReplayResult(
        ok=True,
        reason="ok",
        sample_id=sample_id,
        split=split,
        round_index=round_index,
        level=level,
        tribute_kind=tribute_kind,
        value_valid=value_valid,
        decisions=decisions,
    )


def iter_kscb_matches(
    path: str | Path,
    *,
    expected_sha256: str | None = PINNED_KSCB_SHA256,
    splits: set[str] | None = None,
    max_matches: int | None = None,
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    path = Path(path)
    if expected_sha256 is not None:
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise ValueError(f"KSCB SHA-256 mismatch: {actual} != {expected_sha256}")
    yielded = 0
    with path.open("rb") as probe:
        is_gz = probe.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gz else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            match = json.loads(line)
            sample_id = str(match["sample_id"])
            split = match_split(sample_id)
            if splits is not None and split not in splits:
                continue
            yield sample_id, split, match
            yielded += 1
            if max_matches is not None and yielded >= max_matches:
                break
