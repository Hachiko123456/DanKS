"""Public-information-only reconstruction of a reversible ``guandan.engine`` table.

Never reads or accepts opponent private hands. Hidden seats receive deterministic
placeholder cards drawn solely from the public unseen card pool so that
``EndgameRefiner`` / ``exhaustive_determinization_action`` can overwrite them
with every publicly consistent hidden allocation.
"""
from __future__ import annotations

from typing import Sequence

from guandan.engine import Environment
from guandan.engine.types import Card, Move, Phase

from . import information

_WIRE_KIND_TO_ENGINE = {
    "PASS": "PASS",
    "Single": "Single",
    "Pair": "Pair",
    "Triple": "Trips",
    "Trips": "Trips",
    "TriplePlus": "ThreeWithTwo",
    "ThreeWithTwo": "ThreeWithTwo",
    "StraightPair": "ThreePair",
    "ThreePair": "ThreePair",
    "StraightTriple": "TwoTrips",
    "TwoTrips": "TwoTrips",
    "Straight": "Straight",
    "Bomb": "Bomb",
    "StraightFlush": "StraightFlush",
    "FourKings": "FourKings",
}


def to_engine_move(
    kind: str,
    rank: str | None,
    cards: Sequence[str],
) -> Move:
    """Convert a retrieval/adapter action (high-rank sequence convention) to ``Move``."""

    engine_kind = _WIRE_KIND_TO_ENGINE.get(str(kind))
    if engine_kind is None:
        raise ValueError(f"unsupported action kind for engine reconstruction: {kind!r}")
    if engine_kind == "PASS":
        return Move("PASS", "PASS", "PASS")
    engine_cards = [
        information._to_engine_card(information._to_retrieval_card(card))
        for card in cards
    ]
    if str(kind) == "FourKings":
        engine_rank = "R"
    else:
        if rank is None:
            raise ValueError(f"non-PASS move {kind!r} requires a rank")
        engine_rank = {"BJ": "B", "RJ": "R"}.get(str(rank), str(rank))
    return Move(engine_kind, engine_rank, engine_cards)


def reconstruct_public_table(
    *,
    level: str,
    actor_seat: int,
    actor_hand: Sequence[str],
    played_cards: Sequence[str],
    public_counts: Sequence[int],
    finished_players: Sequence[int],
    following: bool,
    greater_pos: int | None = None,
    greater_action: tuple[str, str | None, Sequence[str]] | None = None,
) -> Environment:
    """Build a reversible public ``Table`` root matching only public observables."""

    level = str(level).strip().upper().replace("10", "T")
    if level not in Card.RANKS[2:]:
        raise ValueError(f"invalid Guandan level rank: {level!r}")
    if type(actor_seat) is not int or actor_seat not in range(4):
        raise ValueError("actor_seat must be an integer in [0, 3]")
    counts = [int(c) for c in public_counts]
    normalized_actor, unseen = information._validated_public_unseen(
        actor_seat,
        list(actor_hand),
        list(played_cards),
        counts,
    )
    if not normalized_actor:
        raise ValueError("actor must still hold at least one card")

    finished = [int(s) for s in finished_players]
    if len(set(finished)) != len(finished) or any(s not in range(4) for s in finished):
        raise ValueError("finished_players must contain distinct seats in [0, 3]")
    empty_seats = {seat for seat, count in enumerate(counts) if count == 0}
    if set(finished) != empty_seats:
        raise ValueError("finished_players disagrees with zero-card seats in public_counts")

    # Deterministically slice placeholder hands from the public unseen pool.
    unseen_pool = sorted(unseen.elements())
    offset = 0
    placeholder_hands: list[list[str]] = [[] for _ in range(4)]
    for seat in range(4):
        if seat == actor_seat:
            placeholder_hands[seat] = list(normalized_actor)
        else:
            need = counts[seat]
            placeholder_hands[seat] = unseen_pool[offset : offset + need]
            offset += need
    if offset != len(unseen_pool):
        raise ValueError("public unseen card pool size mismatch")

    rank_idx = Card.RANKS.index(level)
    env = Environment(allow_step_back=True, first_player=actor_seat)
    for seat in range(4):
        env.add_player(str(seat), seat)
    env.start()
    env.state.update_order("2", level)
    env.set_rank(rank_idx, belongs=0)

    heart_level = f"H{level}"
    for seat, player in enumerate(env.players):
        player.rank = rank_idx
        player.hand_cards = []
        player.hearts_num = 0
        player.play_area = None
        player.stuck_times = 0
        for card in placeholder_hands[seat]:
            engine_card = information._to_engine_card(card)
            player.add_card(engine_card, level)
            if engine_card == heart_level:
                player.hearts_num += 1

    env.settlement.clear()
    for seat in finished:
        env.settlement.add(seat)
    if finished and env.settlement.episode_over():
        raise ValueError("reconstructed public state is already terminal")

    env.state.reset()
    env.trace.clear()
    env.loop = env.play
    if following:
        if type(greater_pos) is not int or greater_pos not in range(4) or greater_pos == actor_seat:
            raise ValueError("following state requires a valid opponent/partner greater_pos")
        if greater_action is None:
            raise ValueError("following state requires greater_action")
        kind, rank, cards = greater_action
        move = to_engine_move(kind, rank, cards)
        if move.type == Move.PASS:
            raise ValueError("following state requires a non-PASS greater_action")
        env.state.greater_pos = int(greater_pos)
        env.state.greater_action = move
        env.state.current_action = Move()
        env.second_action(actor_seat)
        env.action_first = False
    else:
        env.first_action(actor_seat)
        env.action_first = True

    env.act([], actor_seat, Phase.PLAY)
    env.state.current_pos = actor_seat
    return env
