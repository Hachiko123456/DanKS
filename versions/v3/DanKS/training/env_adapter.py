"""Unified Guandan training environment adapter: all 13 levels, tribute/back, and strict public boundary."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import random
from typing import Any

from guandan import Environment
from guandan.engine.types import Card, Move, Phase, fmt

from DanKS.retrieval.cards import card_rank, card_suit, normalize_card, normalize_cards, rank_strength
from DanKS.retrieval.context import RetrievalContext, build_context
from DanKS.retrieval.models import ActionCandidate
from DanKS.retrieval.rules import normalize_kind, normalize_rank
from DanKS.training.featurizer import IncrementalHistoryFeaturizer


ALL_LEVELS: tuple[str, ...] = tuple("23456789TJQKA")
BEAN_REWARD_MAP: dict[int, float] = {1: 1.0, 2: 1.5, 3: 2.0}
_ENGINE_CARD_ALIAS = {"SB": "BJ", "HR": "RJ"}
_SEQ_POS = {r: i for i, r in enumerate("A23456789TJQKA")}


def engine_card_to_v3(card: object) -> str:
    label = str(card)
    return normalize_card(_ENGINE_CARD_ALIAS.get(label, label))


def engine_cards_to_v3(cards: object) -> list[str]:
    if cards in (None, Move.PASS, "PASS"):
        return []
    if not isinstance(cards, (list, tuple)):
        raise TypeError(f"engine cards must be sequence, got {type(cards).__name__}")
    return [engine_card_to_v3(card) for card in cards]


def engine_hand_v3(game: Environment, seat: int) -> list[str]:
    return [engine_card_to_v3(card) for card in game.players[seat].hand_cards]


def engine_legal_actions(game: Environment) -> list[ActionCandidate]:
    actions: list[ActionCandidate] = []
    for index, raw in enumerate(game.legal_moves.action_list):
        if not isinstance(raw, (list, tuple)) or len(raw) != 3:
            raise ValueError(f"invalid engine action row: {raw!r}")
        kind_raw, rank_raw, cards_raw = raw
        if kind_raw == Move.PASS:
            actions.append(ActionCandidate(index=index, kind="PASS", cards=(), rank="PASS"))
            continue
        kind = normalize_kind(str(kind_raw))
        if kind == "PASS":
            raise ValueError(f"non-PASS engine row normalized to PASS: {raw!r}")
        rank = normalize_rank(rank_raw)
        if rank is None:
            raise ValueError(f"engine action missing rank: {raw!r}")
        cards = tuple(normalize_cards(engine_cards_to_v3(cards_raw)))
        if not cards:
            raise ValueError(f"engine action missing cards: {raw!r}")
        actions.append(ActionCandidate(index=index, kind=kind, cards=cards, rank=rank))
    if not actions:
        raise ValueError("engine legal action list is empty during play")
    return actions


def match_engine_action_index(selected: ActionCandidate, legal: list[ActionCandidate]) -> int:
    selected_cards = Counter(selected.cards)
    if 0 <= selected.index < len(legal):
        cand = legal[selected.index]
        if cand.kind == selected.kind and Counter(cand.cards) == selected_cards:
            return selected.index
    for action in legal:
        if action.kind == selected.kind and Counter(action.cards) == selected_cards:
            return action.index
    raise ValueError(
        f"selected action not found in legal list: kind={selected.kind} cards={selected.cards}"
    )


class RuleTributePolicy:
    """Deterministic structure-preserving rule policy for tribute and return-tribute."""

    @staticmethod
    def _suit_sequence_neighbors(card_str: str, hand_strs: list[str]) -> int:
        if card_str in {"SB", "HR", "BJ", "RJ"}:
            return 0
        suit = card_str[0]
        rank = card_str[1]
        pos_list = [1, 14] if rank == "A" else [_SEQ_POS.get(rank, -10)]
        same_suit_ranks = {c[1] for c in hand_strs if len(c) == 2 and c[0] == suit and c != card_str}
        count = 0
        for other in same_suit_ranks:
            other_pos = [1, 14] if other == "A" else [_SEQ_POS.get(other, -10)]
            if any(abs(p1 - p2) <= 4 for p1 in pos_list for p2 in other_pos):
                count += 1
        return count

    @staticmethod
    def _any_sequence_neighbors(card_str: str, hand_strs: list[str]) -> int:
        if card_str in {"SB", "HR", "BJ", "RJ"}:
            return 0
        rank = card_str[1]
        pos_list = [1, 14] if rank == "A" else [_SEQ_POS.get(rank, -10)]
        other_ranks = {c[1] for c in hand_strs if len(c) == 2 and c not in {"SB", "HR"} and c[1] != rank}
        count = 0
        for other in other_ranks:
            other_pos = [1, 14] if other == "A" else [_SEQ_POS.get(other, -10)]
            if any(abs(p1 - p2) <= 2 for p1 in pos_list for p2 in other_pos):
                count += 1
        return count

    def choose_tribute(self, game: Environment, seat: int) -> int:
        actions = game.legal_moves.action_list
        if not actions:
            raise ValueError("empty tribute action list")
        if len(actions) == 1:
            return 0
        hand_strs = [str(c) for c in game.players[seat].hand_cards]
        rank_counts = Counter(c[1] for c in hand_strs if c not in {"SB", "HR"})

        def key(idx: int) -> tuple[int, int, str]:
            card_str = str(actions[idx][2][0])
            # Prefer card with fewest same-suit straight-flush neighbors and smallest rank multiplicity.
            sf_nb = self._suit_sequence_neighbors(card_str, hand_strs)
            mult = rank_counts.get(card_str[1], 1) if card_str not in {"SB", "HR"} else 1
            return (sf_nb, mult, card_str)

        return min(range(len(actions)), key=key)

    def choose_back(self, game: Environment, seat: int) -> int:
        actions = game.legal_moves.action_list
        if not actions:
            raise ValueError("empty back action list")
        if len(actions) == 1:
            return 0
        level = game.rank
        wild_engine = f"H{level}"
        hand_strs = [str(c) for c in game.players[seat].hand_cards]
        rank_counts = Counter(c[1] for c in hand_strs if c not in {"SB", "HR"})

        indices = list(range(len(actions)))
        non_wild = [i for i in indices if str(actions[i][2][0]) != wild_engine]
        pool = non_wild if non_wild else indices

        def key(idx: int) -> tuple[int, int, int, int, float, str]:
            card_str = str(actions[idx][2][0])
            is_wild = 1 if card_str == wild_engine else 0
            is_level = 1 if (len(card_str) == 2 and card_str[1] == level) else 0
            mult = rank_counts.get(card_str[1], 1) if card_str not in {"SB", "HR"} else 1
            # Strongly prefer isolated singletons (mult==1), then pair (2), avoid breaking triples/bombs (>=3).
            break_tier = 0 if mult == 1 else (1 if mult == 2 else 2 + mult)
            sf_nb = self._suit_sequence_neighbors(card_str, hand_strs)
            seq_nb = self._any_sequence_neighbors(card_str, hand_strs)
            v3_rank = card_rank(engine_card_to_v3(card_str))
            strength = rank_strength(v3_rank, level)
            return (is_wild, is_level, break_tier, sf_nb, seq_nb + 0.05 * strength, card_str)

        return min(pool, key=key)


@dataclass
class RoundOutcome:
    winner_team: int
    first_seat: int
    rank_inc: int
    rewards: tuple[float, float, float, float]
    level: str
    tribute_kind: str
    steps: int
    match_over: bool
    round_index: int


@dataclass
class PlayObservation:
    seat: int
    level: str
    hand: list[str]
    legal_actions: list[ActionCandidate]
    context: RetrievalContext
    history: Any  # np.ndarray shape (15, 61)
    tribute_kind: str
    round_index: int
    step_index: int


def _full_ordered_deck_labels() -> list[str]:
    cards: list[str] = []
    for _ in range(2):
        for suit in Card.SUITS:
            for rank in Card.RANKS[2:]:
                cards.append(suit + rank)
        cards.append("SB")
        cards.append("HR")
    return cards


def _start_table_at_level(
    *,
    level: str,
    first_player: int,
    owner_seat: int,
    rng: random.Random,
) -> Environment:
    if level not in ALL_LEVELS:
        raise ValueError(f"invalid level: {level!r}")
    if first_player not in range(4) or owner_seat not in range(4):
        raise ValueError("seat must be in 0..3")
    deck = _full_ordered_deck_labels()
    rng.shuffle(deck)
    game = Environment(deck_data=deck, first_player=first_player)
    for seat in range(4):
        game.add_player(f"p{seat}", seat)
    rank_idx = Card.RANKS.index(level)
    for player in game.players:
        player.reset(play_area=None, stuck_times=0, rank=rank_idx, hearts_num=0)
    game.state.update_order(game.rank, level)
    game.set_rank(rank=rank_idx, belongs=owner_seat)
    game.deal()
    game.settlement.clear()
    game.state.reset()
    game.first_action(first_player)
    game.action_first = True
    game.state.current_pos = first_player
    game.loop = game.play
    return game


def _trick_fields(game: Environment) -> tuple[str, str | None, int, int | None]:
    move = game.state.greater_action
    if game.action_first or move.type in (None, Move.PASS):
        return "Lead", None, 0, None
    kind = normalize_kind(str(move.type))
    if kind == "PASS":
        raise ValueError("follow target normalized to PASS")
    rank = normalize_rank(move.rank)
    cards = engine_cards_to_v3(move.cards)
    if not cards:
        raise ValueError("follow target has no cards")
    gpos = int(game.state.greater_pos)
    if gpos not in range(4):
        raise ValueError(f"invalid greater_pos={gpos}")
    return kind, rank, len(cards), gpos


def _count_unplayed_natural_bombs(cards: list[str], cur_rank: str) -> int:
    """Count natural FourKings, 4+ rank bombs, and disjoint 5-card StraightFlushes."""
    if len(cards) < 4:
        return 0
    wild_label = f"H{cur_rank}"
    bj = sum(1 for c in cards if c == "BJ")
    rj = sum(1 for c in cards if c == "RJ")
    count = 1 if (bj >= 2 and rj >= 2) else 0
    rank_counts: dict[str, int] = {}
    by_suit: dict[str, set[int]] = {}
    rank_order = "A23456789TJQKA"
    for c in cards:
        if c in ("BJ", "RJ") or c == wild_label or len(c) != 2:
            continue
        r = c[1]
        rank_counts[r] = rank_counts.get(r, 0) + 1
    bomb_ranks = {r for r, n in rank_counts.items() if n >= 4}
    count += len(bomb_ranks)
    # Count disjoint natural StraightFlushes (cards not already in a 4+ rank bomb).
    for c in cards:
        if c in ("BJ", "RJ") or c == wild_label or len(c) != 2:
            continue
        suit, r = c[0], c[1]
        if r in bomb_ranks:
            continue
        for idx, ch in enumerate(rank_order):
            if ch == r:
                by_suit.setdefault(suit, set()).add(idx)
    for suit_indices in by_suit.values():
        used: set[int] = set()
        for start in range(10):  # A2345 .. TJQKA
            window = set(range(start, start + 5))
            if window.issubset(suit_indices) and not (window & used):
                count += 1
                used.update(window)
    return min(3, count)


def _count_unplayed_wild_bombs(cards: list[str], cur_rank: str) -> int:
    """Count additional wild-completable 4+ bombs or 1-wild StraightFlushes not already natural."""
    if len(cards) < 4:
        return 0
    wild_label = f"H{cur_rank}"
    wc = sum(1 for c in cards if c == wild_label)
    if wc <= 0:
        return 0
    rank_counts: dict[str, int] = {}
    by_suit: dict[str, set[int]] = {}
    rank_order = "A23456789TJQKA"
    for c in cards:
        if c in ("BJ", "RJ") or c == wild_label or len(c) != 2:
            continue
        suit, r = c[0], c[1]
        rank_counts[r] = rank_counts.get(r, 0) + 1
        for idx, ch in enumerate(rank_order):
            if ch == r:
                by_suit.setdefault(suit, set()).add(idx)
    # Check 1-wild StraightFlush on non-bomb cards first
    nat_bomb_ranks = {r for r, n in rank_counts.items() if n >= 4}
    for suit, suit_indices in by_suit.items():
        avail = {idx for idx in suit_indices if rank_order[idx] not in nat_bomb_ranks}
        for start in range(10):
            window = set(range(start, start + 5))
            missing = len(window - avail)
            if missing == 1 and wc >= 1:
                return 1
    # Otherwise check if wild + 3-of-a-kind forms a 4-card wild bomb
    for r, n in rank_counts.items():
        if n < 4 and n + wc >= 4:
            return 1
    return 0


class GuandanTrainingEnv:
    """Training table supporting all 13 levels, multi-round tribute/back, and strict public boundary.

    Reward scale defaults to ``1.0`` (raw grade gain ``±1 / ±2 / ±3``), matching
    the pre-trained ``v0.1.1`` critic value scale verified empirically.
    """

    def __init__(
        self,
        *,
        mode: str = "single_random_level",
        levels: tuple[str, ...] = ALL_LEVELS,
        rounds_per_segment: int = 3,
        max_steps_per_round: int = 400,
        reward_scale: float = 1.0,
        reward_mode: str = "grade",
        first_place_bonus: float = 0.0,
        last_place_penalty: float = 0.0,
        double_down_scale: float = 1.0,
        double_up_scale: float = 1.0,
        unplayed_bomb_penalty: float = 0.0,
        seed: int = 2026,
        tribute_policy: RuleTributePolicy | None = None,
    ) -> None:
        if mode not in {"single_random_level", "multi_round_tribute", "full_upgrade_match"}:
            raise ValueError(f"unsupported env mode: {mode!r}")
        if reward_mode not in {"grade", "bean_ev"}:
            raise ValueError(f"unsupported reward_mode: {reward_mode!r}; expected 'grade' or 'bean_ev'")
        if not levels or any(lvl not in ALL_LEVELS for lvl in levels):
            raise ValueError("levels must be a nonempty subset of 2..A")
        if rounds_per_segment < 1:
            raise ValueError("rounds_per_segment must be >= 1")
        if max_steps_per_round < 10:
            raise ValueError("max_steps_per_round must be >= 10")
        if first_place_bonus < 0.0 or last_place_penalty < 0.0:
            raise ValueError("first_place_bonus and last_place_penalty must be >= 0")
        if double_down_scale <= 0.0 or double_up_scale <= 0.0:
            raise ValueError("double_down_scale and double_up_scale must be > 0")
        if unplayed_bomb_penalty < 0.0:
            raise ValueError("unplayed_bomb_penalty must be >= 0")
        self.mode = mode
        self.levels = tuple(levels)
        self.rounds_per_segment = int(rounds_per_segment)
        self.max_steps_per_round = int(max_steps_per_round)
        self.reward_scale = float(reward_scale)
        self.reward_mode = str(reward_mode)
        self.first_place_bonus = float(first_place_bonus)
        self.last_place_penalty = float(last_place_penalty)
        self.double_down_scale = float(double_down_scale)
        self.double_up_scale = float(double_up_scale)
        self.unplayed_bomb_penalty = float(unplayed_bomb_penalty)
        self.rng = random.Random(seed)
        self.tribute_policy = tribute_policy or RuleTributePolicy()

        self.game: Environment | None = None
        self.history: list[dict[str, Any]] = []
        self.played_cards: list[str] = []
        self.encoder = IncrementalHistoryFeaturizer()
        self.round_index: int = 0
        self.round_steps: int = 0
        self.tribute_kind: str = "none"
        self.tribute_events: list[dict[str, Any]] = []
        self._segment_done: bool = True

    def reset_segment(self, *, level: str | None = None, first_player: int | None = None) -> PlayObservation:
        if self.mode == "full_upgrade_match":
            start_level = "2" if level is None else level
        else:
            start_level = self.rng.choice(self.levels) if level is None else level
        opener = self.rng.randrange(4) if first_player is None else int(first_player)
        owner = opener % 2
        self.game = _start_table_at_level(
            level=start_level,
            first_player=opener,
            owner_seat=owner,
            rng=self.rng,
        )
        self.round_index = 0
        self.tribute_kind = "none"
        self.tribute_events = []
        self._segment_done = False
        self._reset_round_trackers()
        self._assert_hand_invariants()
        return self.observe()

    def _reset_round_trackers(self) -> None:
        self.history = []
        self.played_cards = []
        self.encoder.reset()
        self.round_steps = 0

    def _assert_hand_invariants(self) -> None:
        assert self.game is not None
        wild_label = f"H{self.game.rank}"
        total = 0
        for player in self.game.players:
            actual_hearts = sum(1 for c in player.hand_cards if str(c) == wild_label)
            if player.hearts_num != actual_hearts:
                raise RuntimeError(
                    f"seat {player.pos} hearts_num={player.hearts_num} != actual {actual_hearts} at rank {self.game.rank}"
                )
            total += len(player.hand_cards)
        if total + len(self.played_cards) != 108:
            raise RuntimeError(
                f"card conservation violated: hands={total} played={len(self.played_cards)}"
            )

    def _advance_to_next_round_play(self) -> bool:
        """Advance engine from post-episode settlement through tribute/back into next PLAY."""
        assert self.game is not None
        if self.game.results is not None:
            self._segment_done = True
            return False
        if self.game.loop.__func__ not in (Environment.enter_tribute_stage, Environment.start_new_episode_back_2):
            self._segment_done = True
            return False
        # Re-seed global shuffle via our deterministic RNG by temporarily seeding? No: keep table deterministic
        # by injecting a fresh RNG-shuffled deck right after enter_tribute_stage if needed; standard reshuffle
        # uses Python random, which is fine, and we verify hand conservation right after.
        messages = self.game.loop()
        self.tribute_events = []
        tribute_kind = "none"
        for msg in messages:
            if msg.seat == 0 and msg.body.get("type") == "notify":
                stage = msg.body.get("stage")
                if stage == "anti-tribute":
                    tribute_kind = "anti"
                    self.tribute_events.append(dict(msg.body))

        guard = 0
        while self.game.loop.__func__ in (Environment.tribute, Environment.back):
            guard += 1
            if guard > 16:
                raise RuntimeError("tribute/back phase exceeded safety bound")
            seat = int(self.game.state.current_pos)
            if self.game.loop.__func__ is Environment.tribute:
                idx = self.tribute_policy.choose_tribute(self.game, seat)
            else:
                idx = self.tribute_policy.choose_back(self.game, seat)
            step_msgs = self.game.loop({"actIndex": idx})
            for msg in step_msgs:
                if msg.seat == 0 and msg.body.get("type") == "notify":
                    stage = msg.body.get("stage")
                    if stage == "tribute":
                        n_tri = len(msg.body.get("result") or ())
                        tribute_kind = "double" if n_tri >= 2 else "single"
                        self.tribute_events.append(dict(msg.body))
                    elif stage == "back":
                        self.tribute_events.append(dict(msg.body))

        if self.game.loop.__func__ is not Environment.play:
            self._segment_done = True
            return False
        self.round_index += 1
        self.tribute_kind = tribute_kind
        self._reset_round_trackers()
        self._assert_hand_invariants()
        return True

    def privileged_all_hands(self) -> list[list[str]]:
        """Return all 4 hands strictly for privileged team-belief label construction."""
        assert self.game is not None
        return [engine_hand_v3(self.game, seat) for seat in range(4)]

    def observe(self) -> PlayObservation:
        if self.game is None or self._segment_done:
            raise RuntimeError("call reset_segment() before observe()")
        if self.game.loop.__func__ is not Environment.play:
            raise RuntimeError("environment is not in PLAY phase")
        seat = int(self.game.state.current_pos)
        if seat not in range(4):
            raise ValueError(f"invalid current_pos={seat}")
        legal = engine_legal_actions(self.game)
        hand = engine_hand_v3(self.game, seat)
        current_kind, current_rank, current_size, last_player = _trick_fields(self.game)
        counts = [len(player.hand_cards) for player in self.game.players]
        # Strictly relative public counts (self, next, partner, prev); ZERO opponent hand cards.
        rel_counts = [counts[(seat + offset) % 4] for offset in range(4)]
        ctx = build_context(
            {
                "my_seat": seat,
                "history_my_seat": seat,
                "curRank": self.game.rank,
                "public_counts": rel_counts,
                "current_kind": current_kind,
                "current_rank": current_rank,
                "current_size": current_size,
                "last_player": last_player,
                "played_cards": list(self.played_cards),
                "history": self.history,
            }
        )
        history_arr = self.encoder.features(self.history, my_seat=seat)
        return PlayObservation(
            seat=seat,
            level=self.game.rank,
            hand=hand,
            legal_actions=legal,
            context=ctx,
            history=history_arr,
            tribute_kind=self.tribute_kind,
            round_index=self.round_index,
            step_index=self.round_steps,
        )

    def step(self, action: ActionCandidate) -> tuple[PlayObservation | None, RoundOutcome | None]:
        """Apply one legal action. Returns ``(next_obs, round_outcome)``.

        When a round ends, ``round_outcome`` is returned. In ``multi_round_tribute``
        or ``full_upgrade_match`` mode, the adapter automatically runs tribute/back
        and returns the opening ``next_obs`` of the next round unless the segment or
        match is finished (in which case ``next_obs is None``).
        """
        if self.game is None or self._segment_done:
            raise RuntimeError("cannot step finished or uninitialized environment")
        seat = int(self.game.state.current_pos)
        legal = engine_legal_actions(self.game)
        act_index = match_engine_action_index(action, legal)
        level_before = self.game.rank
        tribute_before = self.tribute_kind
        round_before = self.round_index

        self.game.loop({"actIndex": act_index})
        self.history.append(
            {
                "pos": seat,
                "kind": action.kind,
                "rank": action.rank,
                "cards": list(action.cards),
            }
        )
        self.played_cards.extend(action.cards)
        self.round_steps += 1

        finished = (
            self.game.loop.__func__ is not Environment.play
            or (bool(self.game.settlement.order) and self.game.settlement.episode_over())
        )
        if not finished:
            if self.round_steps >= self.max_steps_per_round:
                # Truncate abnormally long round cleanly with zero terminal reward.
                self._segment_done = True
                outcome = RoundOutcome(
                    winner_team=-1,
                    first_seat=-1,
                    rank_inc=0,
                    rewards=(0.0, 0.0, 0.0, 0.0),
                    level=level_before,
                    tribute_kind=tribute_before,
                    steps=self.round_steps,
                    match_over=True,
                    round_index=round_before,
                )
                return None, outcome
            return self.observe(), None

        # Round ended normally.
        order = [int(s) for s in self.game.settlement.order]
        first_pos = order[0]
        winner_team = first_pos % 2
        if self.game.rank_inc is not None:
            inc = int(self.game.rank_inc)
        else:
            # Ace victory cleared via one_times_over (rank_inc not set on table).
            partner_place = next(p for p, s in enumerate(order, 1) if p > 1 and s % 2 == winner_team)
            inc = {2: 3, 3: 2, 4: 1}[partner_place]
        winners = {winner_team, winner_team + 2}
        last_pos: int | None = None
        if inc != 3 and len(order) >= 3:
            remaining_seats = [s for s in range(4) if s not in order[:3]]
            if len(remaining_seats) == 1:
                last_pos = remaining_seats[0]
        base_mag = BEAN_REWARD_MAP.get(int(inc), float(inc)) if self.reward_mode == "bean_ev" else float(inc)
        seat_rewards: list[float] = []
        for s in range(4):
            if s in winners:
                base = base_mag * (self.double_up_scale if inc == 3 else 1.0)
            else:
                base = -base_mag * (self.double_down_scale if inc == 3 else 1.0)
                if self.unplayed_bomb_penalty > 0.0:
                    left_cards = engine_hand_v3(self.game, s)
                    rotted = float(_count_unplayed_natural_bombs(left_cards, level_before))
                    if self.reward_mode == "bean_ev":
                        rotted += 0.5 * float(_count_unplayed_wild_bombs(left_cards, level_before))
                    if rotted > 0.0:
                        base -= self.unplayed_bomb_penalty * rotted
            if s == first_pos:
                base += self.first_place_bonus
            if last_pos is not None and s == last_pos:
                base -= self.last_place_penalty
            seat_rewards.append(base * self.reward_scale)
        rewards = tuple(seat_rewards)
        match_over = self.game.results is not None

        if self.mode == "single_random_level":
            self._segment_done = True
            next_obs = None
        elif self.mode == "multi_round_tribute" and (self.round_index + 1 >= self.rounds_per_segment or match_over):
            self._segment_done = True
            next_obs = None
        elif match_over:
            self._segment_done = True
            next_obs = None
        else:
            has_next = self._advance_to_next_round_play()
            next_obs = self.observe() if has_next else None

        outcome = RoundOutcome(
            winner_team=winner_team,
            first_seat=first_pos,
            rank_inc=inc,
            rewards=rewards,
            level=level_before,
            tribute_kind=tribute_before,
            steps=self.round_steps,
            match_over=match_over or next_obs is None,
            round_index=round_before,
        )
        return next_obs, outcome
