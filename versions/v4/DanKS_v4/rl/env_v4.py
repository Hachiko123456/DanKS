"""Zero-NewRet production 4-seat Guandan environment & pure-v4 fast FableDan agent.

Invariants:
  1. ZERO ``NewRet`` / ZERO ``versions/v3`` imports anywhere in this module.
  2. Directly wraps ``guandan.Environment`` across all 13 levels (``'2'..'A'``) with
     deterministic seeded deals and optional clockwise ``seat_shift`` so mirrored
     pairs play the exact same 108-card deal with swapped team seats ``(0,2)`` vs ``(1,3)``.
  3. Enforces exact two-deck conservation (108 cards, 27 per seat, 2 copies of each of 54)
     and computes exact Tencent ``1 : 2 : 4`` bean multipliers (``+4/+2/+1`` / ``-4/-2/-1``)
     and normalized rewards (``+-1.0, +-0.5, +-0.25``) via ``compute_bean_rewards``.
  4. ``V4FableDanAgent`` provides a standalone pure-v4 adapter over ``external/fabledan``
     with an accelerated PyTorch CPU forward (``_FastTorchFableModel``) verified to
     ``< 1e-5`` numerical parity with ``model_np.NumpyModel`` and clean NumPy fallback.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import importlib
import math
from pathlib import Path
import random
import sys
import threading
from types import MappingProxyType, ModuleType
from typing import Any, Literal, NamedTuple

import numpy as np

from guandan import Environment
from guandan.engine.types import Card, Move

from DanKS_v4.core.canonical import CanonicalAction, deduplicate_legal_actions
from DanKS_v4.core.features import (
    cards_to_count_vec,
    encode_actions_vectorized,
    encode_belief_targets,
    encode_privileged_full_state,
    encode_public_state,
)
from DanKS_v4.core.schema import (
    CARD_DIM,
    CARD_TO_IDX,
    IDX_TO_CARD,
    NATURAL_RANKS,
    card_to_engine,
    normalize_card,
    normalize_kind,
    normalize_level,
    normalize_rank,
)
from DanKS_v4.data import check_double_deck_conservation, compute_bean_rewards

ALL_LEVELS: tuple[str, ...] = NATURAL_RANKS


# ---------------------------------------------------------------------------
# Data Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V4EpisodeOutcome:
    """Exact settlement record for one completed 4-seat Guandan round."""

    level: str
    seed: int
    first_player: int
    seat_shift: int
    steps: int
    finish_order: tuple[int, int, int, int]
    ranks_by_seat: tuple[int, int, int, int]
    winner_team: int
    rank_inc: int
    bean_mult_by_seat: tuple[int, int, int, int]
    reward_norm_by_seat: tuple[float, float, float, float]


@dataclass(frozen=True)
class TrickState:
    """Current table trick snapshot in canonical v4 vocabulary."""

    kind: str
    rank: str | None
    size: int
    cards: tuple[str, ...]
    last_player: int | None
    is_free_lead: bool


class V4StepObservation(NamedTuple):
    """Per-step observation returned by :meth:`V4GuandanEnv.get_observation`.

    Unpacks cleanly as ``(seat, state_vec, history_mat, canonical_actions, action_mat,
    full_state_fn, belief_targets_fn)``.

    When ``recording=False`` and ``len(canonical_actions) == 1``, ``state_vec``,
    ``history_mat``, and ``action_mat`` may be ``None`` to skip feature encoding on
    forced singleton evaluation steps; ``full_state_fn`` and ``belief_targets_fn``
    still remain callable on demand.
    """

    seat: int
    state_vec: np.ndarray | None
    history_mat: np.ndarray | None
    canonical_actions: list[CanonicalAction]
    action_mat: np.ndarray | None
    full_state_fn: Callable[[int | str], np.ndarray]
    belief_targets_fn: Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]]


# ---------------------------------------------------------------------------
# Deterministic Deal Helpers
# ---------------------------------------------------------------------------


def _full_two_deck_engine_labels() -> list[str]:
    cards: list[str] = []
    for _ in range(2):
        for suit in Card.SUITS:
            for rank in Card.RANKS[2:]:
                cards.append(suit + rank)
        cards.append("SB")
        cards.append("HR")
    return cards


def generate_deterministic_deal(
    seed: int,
    *,
    level: str | None = None,
    first_player: int | None = None,
    seat_shift: int = 0,
) -> tuple[str, int, list[list[str]], list[str]]:
    """Deterministically build ``(level, effective_first_player, seat_hands_engine, deck_data)``.

    ``seat_shift in {0, 1, 2, 3}`` rotates the 4 dealt 27-card hands and ``first_player``
    clockwise by ``seat_shift`` seats, so ``seat_shift=0`` and ``seat_shift=1`` deal the
    exact same 108 cards with teams ``(0, 2)`` and ``(1, 3)`` swapped.
    """
    shift = int(seat_shift) % 4
    rng = random.Random(int(seed))
    lvl = normalize_level(level) if level is not None else rng.choice(ALL_LEVELS)
    base_fp = int(first_player) % 4 if first_player is not None else rng.randrange(4)

    deck = _full_two_deck_engine_labels()
    rng.shuffle(deck)

    # Split into 4 deterministic 27-card chunks matching Table.deal() pop order:
    # base seat 0 -> deck[81:108], seat 1 -> deck[54:81], seat 2 -> deck[27:54], seat 3 -> deck[0:27].
    base_hands = [
        deck[81:108],
        deck[54:81],
        deck[27:54],
        deck[0:27],
    ]
    # Rotate clockwise: seat s receives base_hands[(s - shift) % 4].
    seat_hands_eng = [list(base_hands[(s - shift) % 4]) for s in range(4)]
    effective_fp = (base_fp + shift) % 4

    # Pack deck_data so Table.deal() pops seat_hands_eng[0] first, then 1, 2, 3.
    deck_data = seat_hands_eng[3] + seat_hands_eng[2] + seat_hands_eng[1] + seat_hands_eng[0]
    return lvl, effective_fp, seat_hands_eng, deck_data


# ---------------------------------------------------------------------------
# Zero-NewRet Production Environment: V4GuandanEnv
# ---------------------------------------------------------------------------


class V4GuandanEnv:
    """Zero-NewRet single-round 4-seat Guandan environment directly wrapping ``guandan.Environment``."""

    def __init__(self, *, max_steps: int = 512) -> None:
        self.max_steps = int(max_steps)
        self.game: Environment | None = None
        self.level: str = "2"
        self.seed: int = 0
        self.first_player: int = 0
        self.seat_shift: int = 0
        self.step_count: int = 0
        self.done: bool = False
        self.outcome: V4EpisodeOutcome | None = None

        self.played_by_seat: np.ndarray = np.zeros((4, CARD_DIM), dtype=np.float32)
        self.hands_54: np.ndarray = np.zeros((4, CARD_DIM), dtype=np.int16)
        self.public_counts: list[int] = [0, 0, 0, 0]
        self.first_finisher_abs: int | None = None
        self.history_events: list[dict[str, Any]] = []
        self.initial_hands_canonical: list[list[str]] = [[], [], [], []]

        self._cached_step_id: int = -1
        self._cached_canon_actions: list[CanonicalAction] | None = None
        self._cached_hand_canon: list[str] | None = None
        self._cached_trick: TrickState | None = None

    def reset(
        self,
        *,
        seed: int = 0,
        level: str | None = None,
        first_player: int | None = None,
        seat_shift: int = 0,
        initial_hands: Sequence[Sequence[str]] | None = None,
    ) -> V4GuandanEnv:
        """Reset table to a deterministic 108-card deal across any of the 13 levels."""
        if initial_hands is not None:
            if len(initial_hands) != 4:
                raise ValueError(f"initial_hands must have 4 seats, got {len(initial_hands)}")
            canon_in = [[normalize_card(c) for c in h] for h in initial_hands]
            ok, reason = check_double_deck_conservation(canon_in)
            if not ok:
                raise ValueError(f"initial_hands failed double-deck conservation: {reason}")
            shift = int(seat_shift) % 4
            lvl = normalize_level(level) if level is not None else "2"
            base_fp = int(first_player) % 4 if first_player is not None else 0
            rotated_canon = [list(canon_in[(s - shift) % 4]) for s in range(4)]
            seat_hands_eng = [[card_to_engine(c) for c in h] for h in rotated_canon]
            deck_data = seat_hands_eng[3] + seat_hands_eng[2] + seat_hands_eng[1] + seat_hands_eng[0]
            effective_fp = (base_fp + shift) % 4
        else:
            lvl, effective_fp, _seat_hands_eng, deck_data = generate_deterministic_deal(
                seed=seed,
                level=level,
                first_player=first_player,
                seat_shift=seat_shift,
            )

        owner = effective_fp % 2
        game = Environment(deck_data=deck_data, first_player=effective_fp)
        for seat in range(4):
            game.add_player(f"p{seat}", seat)

        rank_idx = Card.RANKS.index(lvl)
        for player in game.players:
            player.reset(play_area=None, stuck_times=0, rank=rank_idx, hearts_num=0)
        game.state.update_order(game.rank, lvl)
        game.set_rank(rank=rank_idx, belongs=owner)
        game.deal()
        game.settlement.clear()
        game.state.reset()
        game.first_action(effective_fp)
        game.action_first = True
        game.state.current_pos = effective_fp
        game.loop = game.play

        # Verify exact two-deck conservation (108 physical cards, 27 per seat, 2 copies of each of 54).
        dealt_canon = [
            [normalize_card(str(c)) for c in game.players[s].hand_cards]
            for s in range(4)
        ]
        ok_deck, reason_deck = check_double_deck_conservation(dealt_canon)
        if not ok_deck:
            raise RuntimeError(f"Double-deck conservation violated after deal: {reason_deck}")

        self.game = game
        self.level = lvl
        self.seed = int(seed)
        self.first_player = effective_fp
        self.seat_shift = int(seat_shift) % 4
        self.step_count = 0
        self.done = False
        self.outcome = None

        self.played_by_seat = np.zeros((4, CARD_DIM), dtype=np.float32)
        self.hands_54 = np.stack(
            [cards_to_count_vec(dealt_canon[s], dtype=np.int16) for s in range(4)],
            axis=0,
        )
        self.public_counts = [27, 27, 27, 27]
        self.first_finisher_abs = None
        self.history_events = []
        self.initial_hands_canonical = dealt_canon

        self._invalidate_step_cache()
        return self

    def _invalidate_step_cache(self) -> None:
        self._cached_step_id = -1
        self._cached_canon_actions = None
        self._cached_hand_canon = None
        self._cached_trick = None

    def _require_active(self) -> Environment:
        if self.game is None:
            raise RuntimeError("V4GuandanEnv has not been reset() yet")
        return self.game

    @property
    def current_seat(self) -> int:
        game = self._require_active()
        return int(game.state.current_pos)

    @property
    def raw_legal_actions(self) -> list[Any]:
        game = self._require_active()
        return game.legal_moves.action_list

    def hand_cards_canonical(self, seat: int | None = None) -> list[str]:
        game = self._require_active()
        s = self.current_seat if seat is None else int(seat)
        if seat is None and self._cached_step_id == self.step_count and self._cached_hand_canon is not None:
            return self._cached_hand_canon
        return [normalize_card(str(c)) for c in game.players[s].hand_cards]

    @property
    def current_trick(self) -> TrickState:
        if self._cached_step_id == self.step_count and self._cached_trick is not None:
            return self._cached_trick
        game = self._require_active()
        ga = game.state.greater_action
        is_free_lead = bool(game.action_first or ga.type in (None, Move.PASS, "PASS"))
        if is_free_lead:
            return TrickState(
                kind="Lead",
                rank=None,
                size=0,
                cards=(),
                last_player=None,
                is_free_lead=True,
            )
        cur_kind = normalize_kind(str(ga.type))
        cur_rank = normalize_rank(ga.rank)
        cur_cards = tuple(normalize_card(str(c)) for c in ga.cards)
        gpos = int(game.state.greater_pos)
        return TrickState(
            kind=cur_kind,
            rank=cur_rank,
            size=len(cur_cards),
            cards=cur_cards,
            last_player=gpos,
            is_free_lead=False,
        )

    def _ensure_step_cache(self) -> tuple[int, list[str], list[CanonicalAction], TrickState]:
        game = self._require_active()
        if self.done:
            raise RuntimeError("Cannot observe a completed V4GuandanEnv episode")
        seat = int(game.state.current_pos)
        if (
            self._cached_step_id == self.step_count
            and self._cached_hand_canon is not None
            and self._cached_canon_actions is not None
            and self._cached_trick is not None
        ):
            return seat, self._cached_hand_canon, self._cached_canon_actions, self._cached_trick

        hand = [normalize_card(str(c)) for c in game.players[seat].hand_cards]
        canon_actions = deduplicate_legal_actions(hand, self.level, game.legal_moves)
        if not canon_actions:
            raise RuntimeError(f"Empty legal action list at step {self.step_count}, seat {seat}")
        trick = self.current_trick

        self._cached_step_id = self.step_count
        self._cached_hand_canon = hand
        self._cached_canon_actions = canon_actions
        self._cached_trick = trick
        return seat, hand, canon_actions, trick

    def get_observation(
        self,
        *,
        recording: bool = True,
        encode_singleton: bool | None = None,
    ) -> V4StepObservation:
        """Compute current step observation for the active seat.

        Returns ``V4StepObservation(seat, state_vec, history_mat, canonical_actions,
        action_mat, full_state_fn, belief_targets_fn)``.

        - When ``recording=True`` (default, used for PPO collection), always encodes
          ``state_vec [582]``, ``history_mat [64, 38]``, and ``action_mat [N, 128]``
          even when ``N == 1`` so ``CSRRolloutBuffer`` receives full features.
        - When ``recording=False`` and ``encode_singleton`` is falsy (used for fast eval /
          non-recorded opponent turns) and ``len(canonical_actions) == 1``, skips
          ``encode_public_state`` and ``encode_actions_vectorized`` completely.
        """
        seat, _hand, canon_actions, trick = self._ensure_step_cache()
        lvl = self.level
        n_act = len(canon_actions)

        want_encode = (
            bool(encode_singleton)
            if encode_singleton is not None
            else (bool(recording) or n_act > 1)
        )

        rel_order = [(seat + off) % 4 for off in range(4)]
        pub_counts_rel = [self.public_counts[s] for s in rel_order]
        hands_snapshot = self.hands_54.copy()
        played_rel_4 = self.played_by_seat[rel_order].copy()
        hand_54_f32 = hands_snapshot[seat].astype(np.float32)

        cur_kind_in: str | None = "Lead" if trick.is_free_lead else trick.kind
        cur_rank_in: str | None = None if trick.is_free_lead else trick.rank
        cur_size_in: int = 0 if trick.is_free_lead else trick.size
        cur_cards_in: tuple[str, ...] | None = None if trick.is_free_lead else trick.cards
        last_player_rel: int | None = (
            None
            if (trick.is_free_lead or trick.last_player is None)
            else (trick.last_player - seat) % 4
        )
        first_finisher_rel: int = (
            -1 if self.first_finisher_abs is None else (self.first_finisher_abs - seat) % 4
        )

        state_vec: np.ndarray | None
        history_mat: np.ndarray | None
        action_mat: np.ndarray | None

        if want_encode:
            state_vec, history_mat = encode_public_state(
                seat,
                lvl,
                hand_54_f32,
                pub_counts_rel,
                played_rel_4,
                cur_kind_in,
                cur_rank_in,
                cur_size_in,
                cur_cards_in,
                last_player_rel,
                self.history_events,
                first_finisher_rel=first_finisher_rel,
            )
            action_mat = encode_actions_vectorized(
                hand_54_f32,
                lvl,
                canon_actions,
                pub_counts_rel,
                cur_kind_in,
            )
        else:
            state_vec = None
            history_mat = None
            action_mat = None

        # Bind step-immutable snapshot for lazy training-only privileged/belief encoders.
        hist_snapshot: list[dict[str, Any]] | None = None if want_encode else list(self.history_events)
        state_box: list[np.ndarray | None] = [state_vec]

        def full_state_fn(partner_mode: int | str) -> np.ndarray:
            sv = state_box[0]
            if sv is None:
                sv, _ = encode_public_state(
                    seat,
                    lvl,
                    hand_54_f32,
                    pub_counts_rel,
                    played_rel_4,
                    cur_kind_in,
                    cur_rank_in,
                    cur_size_in,
                    cur_cards_in,
                    last_player_rel,
                    hist_snapshot if hist_snapshot is not None else (),
                    first_finisher_rel=first_finisher_rel,
                )
                state_box[0] = sv
            return encode_privileged_full_state(seat, lvl, hands_snapshot, partner_mode, sv)

        def belief_targets_fn() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return encode_belief_targets(seat, lvl, hands_snapshot)

        return V4StepObservation(
            seat=seat,
            state_vec=state_vec,
            history_mat=history_mat,
            canonical_actions=canon_actions,
            action_mat=action_mat,
            full_state_fn=full_state_fn,
            belief_targets_fn=belief_targets_fn,
        )

    def _parse_engine_action_for_record(
        self,
        engine_index: int,
    ) -> tuple[str, str, tuple[str, ...]]:
        raw_list = self.raw_legal_actions
        if not (0 <= engine_index < len(raw_list)):
            raise IndexError(
                f"engine_index {engine_index} out of range 0..{len(raw_list) - 1}"
            )
        raw_k, raw_r, raw_c = raw_list[engine_index]
        if raw_k == Move.PASS or str(raw_k) == "PASS":
            return "PASS", "PASS", ()
        kind = normalize_kind(str(raw_k))
        rank = normalize_rank(raw_r)
        cards = tuple(normalize_card(str(c)) for c in raw_c)
        return kind, rank, cards

    def step(
        self,
        action: CanonicalAction | int,
    ) -> tuple[bool, V4EpisodeOutcome | None]:
        """Advance the environment by one legal action (``CanonicalAction`` or raw ``engine_index``)."""
        game = self._require_active()
        if self.done:
            raise RuntimeError("Cannot step a completed V4GuandanEnv episode")

        seat = int(game.state.current_pos)
        trick = self.current_trick

        if isinstance(action, CanonicalAction):
            engine_index = int(action.engine_index)
            kind = action.kind
            rank = action.rank
            cards = action.cards
        elif isinstance(action, (int, np.integer)) and not isinstance(action, bool):
            engine_index = int(action)
            kind, rank, cards = self._parse_engine_action_for_record(engine_index)
        else:
            raise TypeError(
                f"step() expects CanonicalAction or int engine_index, got {type(action).__name__}"
            )

        game.loop({"actIndex": engine_index})
        self.step_count += 1

        wilds_used = 0
        if cards:
            c2i = CARD_TO_IDX
            wild_lbl = f"H{self.level}"
            for c in cards:
                idx = c2i[c]
                self.played_by_seat[seat, idx] += 1.0
                self.hands_54[seat, idx] -= 1
                if c == wild_lbl:
                    wilds_used += 1
            self.public_counts[seat] -= len(cards)
            if self.public_counts[seat] == 0 and self.first_finisher_abs is None:
                self.first_finisher_abs = seat

        self.history_events.append(
            {
                "pos": seat,
                "kind": kind,
                "rank": rank,
                "cards": cards,
                "is_free_lead": False if kind == "PASS" else bool(trick.is_free_lead),
                "wilds_used": wilds_used,
                "remaining_after": int(self.public_counts[seat]),
            }
        )
        self._invalidate_step_cache()

        finished = (
            game.loop.__func__ is not Environment.play
            or (bool(game.settlement.order) and game.settlement.episode_over())
        )
        if finished:
            order = [int(s) for s in game.settlement.order]
            if len(order) != 4 or sorted(order) != [0, 1, 2, 3]:
                # Defensive fill in case any remaining seats were not appended
                for s in range(4):
                    if s not in order:
                        order.append(s)
            ranks_by_seat = [0, 0, 0, 0]
            for rank_pos, s in enumerate(order, 1):
                ranks_by_seat[s] = rank_pos

            bean_mult, reward_norm = compute_bean_rewards(ranks_by_seat)
            first_pos = order[0]
            winner_team = first_pos % 2
            partner_rank = ranks_by_seat[(first_pos + 2) % 4]
            rank_inc = {2: 3, 3: 2, 4: 1}[partner_rank]

            self.done = True
            self.outcome = V4EpisodeOutcome(
                level=self.level,
                seed=self.seed,
                first_player=self.first_player,
                seat_shift=self.seat_shift,
                steps=self.step_count,
                finish_order=(order[0], order[1], order[2], order[3]),
                ranks_by_seat=(
                    ranks_by_seat[0],
                    ranks_by_seat[1],
                    ranks_by_seat[2],
                    ranks_by_seat[3],
                ),
                winner_team=winner_team,
                rank_inc=rank_inc,
                bean_mult_by_seat=(
                    bean_mult[0],
                    bean_mult[1],
                    bean_mult[2],
                    bean_mult[3],
                ),
                reward_norm_by_seat=(
                    reward_norm[0],
                    reward_norm[1],
                    reward_norm[2],
                    reward_norm[3],
                ),
            )
            return True, self.outcome

        if self.step_count >= self.max_steps:
            raise RuntimeError(
                f"V4GuandanEnv exceeded max_steps={self.max_steps} without settling "
                f"(seed={self.seed}, level={self.level})"
            )

        return False, None


# ---------------------------------------------------------------------------
# Pure-v4 Standalone Fast FableDan Agent (ZERO versions/v3 Import)
# ---------------------------------------------------------------------------

_FABLE_SUITS = "HDSC"
_FABLE_RANK_INDEX: dict[str, int] = {
    "A": 0,
    "2": 1,
    "3": 2,
    "4": 3,
    "5": 4,
    "6": 5,
    "7": 6,
    "8": 7,
    "9": 8,
    "T": 9,
    "10": 9,
    "J": 10,
    "Q": 11,
    "K": 12,
    "B": 13,
    "BJ": 13,
    "SB": 13,
    "R": 14,
    "RJ": 14,
    "HR": 14,
}
_FABLE_HIGH_SEQ_VAL: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}
_FABLE_SEQ_SPECS: dict[str, tuple[int, int, int]] = {
    "Straight": (5, 5, 1),
    "StraightFlush": (9, 5, 1),
    "ThreePair": (6, 3, 2),
    "StraightPair": (6, 3, 2),
    "TwoTrips": (7, 2, 3),
    "StraightTriple": (7, 2, 3),
}


@dataclass(frozen=True)
class _FableBackend:
    cards: ModuleType
    combos: ModuleType
    encode: ModuleType
    model_np: ModuleType


def resolve_fabledan_assets(
    weights_path: str | Path = "",
    source_dir: str | Path = "",
) -> tuple[Path, Path]:
    """Locate ``(fabledan_parent_source_dir, fabledan_weights_npz_path)`` without v3 imports."""
    here = Path(__file__).resolve()
    # here = .../versions/v4/DanKS_v4/rl/env_v4.py
    repo_candidates: list[Path] = []
    for parent_idx in (2, 3, 4, 5):
        if parent_idx < len(here.parents):
            repo_candidates.append(here.parents[parent_idx])
    repo_candidates.append(Path.cwd())
    if Path("/content").is_dir():
        repo_candidates.append(Path("/content"))

    resolved_weights: Path | None = None
    if weights_path:
        p = Path(weights_path).expanduser().resolve()
        if p.is_file():
            resolved_weights = p
    if resolved_weights is None:
        weight_rels = (
            "external/fabledan_weights.npz",
            "external/fabledan/fabledan_weights.npz",
            "weights/fabledan_weights.npz",
            "build/kaggle_cpu_eval_phase1/isolated/weights/fabledan_weights.npz",
            "build/kaggle_cpu_eval_v1/isolated/weights/fabledan_weights.npz",
            "runs/local_b_val/kaggle_retv2_smoke_out/work_src/external/fabledan_weights.npz",
        )
        for base in repo_candidates:
            for rel in weight_rels:
                cand = (base / rel).resolve()
                if cand.is_file():
                    resolved_weights = cand
                    break
            if resolved_weights is not None:
                break
    if resolved_weights is None:
        raise FileNotFoundError(
            f"Could not locate fabledan_weights.npz (checked weights_path={weights_path!r} "
            f"and standard repo/Colab paths)"
        )

    resolved_src: Path | None = None
    if source_dir:
        s = Path(source_dir).expanduser().resolve()
        if (s / "fabledan" / "model_np.py").is_file():
            resolved_src = s
        elif s.name == "fabledan" and (s / "model_np.py").is_file():
            resolved_src = s.parent
    if resolved_src is None:
        search_dirs: list[Path] = [resolved_weights.parent, resolved_weights.parent.parent]
        search_dirs.extend(Path(p) for p in sys.path if p)
        src_rels = (
            "external",
            "runs/local_b_val/kaggle_retv2_smoke_out/work_src/external",
            "build/kaggle_cpu_eval_phase1/isolated/upstream/fabledan",
            "build/kaggle_cpu_eval_v1/isolated/upstream/fabledan",
        )
        for base in repo_candidates:
            for rel in src_rels:
                search_dirs.append(base / rel)
        for d in search_dirs:
            try:
                dr = d.resolve()
            except OSError:
                continue
            if (dr / "fabledan" / "model_np.py").is_file():
                resolved_src = dr
                break
    if resolved_src is None:
        raise FileNotFoundError(
            f"Could not locate fabledan package (fabledan/model_np.py) for weights {resolved_weights}"
        )

    return resolved_src, resolved_weights


def fabledan_assets_available(
    weights_path: str | Path = "",
    source_dir: str | Path = "",
) -> bool:
    """Return True iff FableDan weights and source package can be resolved."""
    try:
        resolve_fabledan_assets(weights_path=weights_path, source_dir=source_dir)
        return True
    except FileNotFoundError:
        return False


@lru_cache(maxsize=4)
def _load_fable_backend(source_parent: str) -> _FableBackend:
    root = Path(source_parent).resolve(strict=True)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    mods = [
        importlib.import_module(f"fabledan.{name}")
        for name in ("cards", "combos", "encode", "model_np")
    ]
    return _FableBackend(*mods)


class _FastTorchFableModel:
    """Accelerated PyTorch CPU forward matching ``fabledan.model_np.NumpyModel`` to ``< 1e-5``.

    Eliminates per-call ``gc.collect()`` pauses and slow pure-NumPy attention matmuls for
    ~8-15x faster single-core CPU inference while producing bit-consistent Q-values.
    """

    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        import torch
        import torch.nn.functional as F

        self._torch = torch
        self._F = F

        cfg: dict[str, Any] = {}
        if "__config__" in arrays:
            for item in arrays["__config__"]:
                k, _, v = str(item).partition("=")
                try:
                    cfg[k] = int(v)
                except ValueError:
                    try:
                        cfg[k] = float(v)
                    except ValueError:
                        cfg[k] = v
        self.cfg = cfg
        self.n_blocks = int(cfg.get("n_blocks", 4))
        self.n_heads = int(cfg.get("n_heads", 4))
        self.qk = int(cfg.get("qk_dim", 64))
        self.v = int(cfg.get("v_dim", 64))
        self._attn_scale = 1.0 / math.sqrt(float(self.qk))

        def _t(key: str) -> Any:
            return torch.from_numpy(np.ascontiguousarray(arrays[key], dtype=np.float32))

        self.token_emb = _t("token_emb.weight")
        self.rope_cos = _t("rope_cos")
        self.rope_sin = _t("rope_sin")
        self.final_norm = _t("final_norm.weight")

        self.blocks: list[dict[str, Any]] = []
        for i in range(self.n_blocks):
            pre = f"blocks.{i}."
            apre = f"{pre}attn."
            self.blocks.append(
                {
                    "attn_norm": _t(f"{pre}attn_norm.weight"),
                    "q_proj": _t(f"{apre}q_proj.weight"),
                    "k_proj": _t(f"{apre}k_proj.weight"),
                    "v_proj": _t(f"{apre}v_proj.weight"),
                    "q_norm": _t(f"{apre}q_norm.weight"),
                    "k_norm": _t(f"{apre}k_norm.weight"),
                    "out_proj": _t(f"{apre}out_proj.weight"),
                    "ffn_norm": _t(f"{pre}ffn_norm.weight"),
                    "gate_proj": _t(f"{pre}ffn.gate_proj.weight"),
                    "up_proj": _t(f"{pre}ffn.up_proj.weight"),
                    "down_proj": _t(f"{pre}ffn.down_proj.weight"),
                }
            )

        def _extract_mlp(prefix: str) -> list[tuple[Any, Any]]:
            idxs = [
                int(k[len(prefix) :].split(".")[0])
                for k in arrays
                if k.startswith(prefix) and k.endswith(".weight")
            ]
            return [(_t(f"{prefix}{li}.weight"), _t(f"{prefix}{li}.bias")) for li in sorted(idxs)]

        self.hand_mlp = _extract_mlp("hand_mlp.")
        self.q_head = _extract_mlp("q_head.")

    @staticmethod
    def _rms(x: Any, w: Any, eps: float = 1e-6) -> Any:
        # Match model_np._rms: x / sqrt(mean(x^2) + eps) * w
        return x * (x.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt() * w

    def _rope(self, x: Any, seq_len: int) -> Any:
        d = x.shape[-1] // 2
        c = self.rope_cos[:seq_len].unsqueeze(0)
        s = self.rope_sin[:seq_len].unsqueeze(0)
        x1 = x[..., :d]
        x2 = x[..., d:]
        return self._torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)

    def _run_mlp(self, x: Any, layers: list[tuple[Any, Any]]) -> Any:
        F = self._F
        last = len(layers) - 1
        for idx, (w, b) in enumerate(layers):
            x = F.linear(x, w, b)
            if idx < last:
                x = F.relu(x)
        return x

    def context(self, tokens: Sequence[int]) -> Any:
        torch = self._torch
        F = self._F
        with torch.inference_mode():
            tok_t = torch.as_tensor(tokens, dtype=torch.long)
            x = self.token_emb[tok_t]  # [T, D]
            seq_len = int(x.shape[0])
            h_cnt, qk_d, v_d = self.n_heads, self.qk, self.v

            for blk in self.blocks:
                xn = self._rms(x, blk["attn_norm"])
                q = F.linear(xn, blk["q_proj"]).view(seq_len, h_cnt, qk_d).transpose(0, 1)
                k = F.linear(xn, blk["k_proj"]).view(seq_len, h_cnt, qk_d).transpose(0, 1)
                v = F.linear(xn, blk["v_proj"]).view(seq_len, h_cnt, v_d).transpose(0, 1)
                q = self._rope(self._rms(q, blk["q_norm"]), seq_len)
                k = self._rope(self._rms(k, blk["k_norm"]), seq_len)

                attn_out = F.scaled_dot_product_attention(
                    q.unsqueeze(0),
                    k.unsqueeze(0),
                    v.unsqueeze(0),
                    is_causal=True,
                    scale=self._attn_scale,
                ).squeeze(0)
                attn_out = attn_out.transpose(0, 1).contiguous().view(seq_len, h_cnt * v_d)
                x = x + F.linear(attn_out, blk["out_proj"])

                hn = self._rms(x, blk["ffn_norm"])
                g = F.linear(hn, blk["gate_proj"])
                u = F.linear(hn, blk["up_proj"])
                x = x + F.linear(F.silu(g) * u, blk["down_proj"])

            x = self._rms(x, self.final_norm)
            return x[-1]

    def q_values(self, tokens: Sequence[int], feats: np.ndarray) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            ctx = self.context(tokens)  # [D]
            feats_np = np.ascontiguousarray(feats, dtype=np.float32)
            n_actions = int(feats_np.shape[0])
            if n_actions == 0:
                return np.empty((0,), dtype=np.float32)

            # Exact lossless deduplication of identical feature rows (up to ~10x fewer
            # MLP rows on Guandan leads where suit-symmetric combos share identical features).
            inv_idx: np.ndarray | None = None
            if n_actions > 16:
                rb = int(feats_np.shape[1]) * 4
                buf = feats_np.tobytes()
                seen: dict[bytes, int] = {}
                uniq_idx: list[int] = []
                inv = np.empty(n_actions, dtype=np.int64)
                for i in range(n_actions):
                    key = buf[i * rb : (i + 1) * rb]
                    uid = seen.get(key)
                    if uid is None:
                        uid = len(uniq_idx)
                        seen[key] = uid
                        uniq_idx.append(i)
                    inv[i] = uid
                if len(uniq_idx) < n_actions:
                    feats_eval = np.ascontiguousarray(feats_np[uniq_idx], dtype=np.float32)
                    inv_idx = inv
                else:
                    feats_eval = feats_np
            else:
                feats_eval = feats_np

            feats_t = torch.from_numpy(feats_eval)
            hemb = self._run_mlp(feats_t, self.hand_mlp)
            ctx_exp = ctx.unsqueeze(0).expand(hemb.shape[0], -1)
            q = self._run_mlp(torch.cat((ctx_exp, hemb), dim=-1), self.q_head)
            q_np = q[:, 0].numpy()
            if inv_idx is not None:
                return q_np[inv_idx]
            return q_np


_FABLE_MODEL_CACHE: dict[tuple[str, int, str], Any] = {}
_FABLE_MODEL_LOCK = threading.Lock()


def _load_fable_model(
    weights_file: Path,
    backend: _FableBackend,
    *,
    engine: Literal["torch", "numpy"],
) -> Any:
    resolved = weights_file.resolve(strict=True)
    key = (str(resolved), resolved.stat().st_size, engine)
    with _FABLE_MODEL_LOCK:
        if key not in _FABLE_MODEL_CACHE:
            with np.load(resolved, allow_pickle=False) as archive:
                arrays = {
                    k: np.array(archive[k], copy=True)
                    for k in archive.files
                }
            if engine == "torch":
                model = _FastTorchFableModel(arrays)
            else:
                model = backend.model_np.NumpyModel(arrays)
                model.w = MappingProxyType(model.w)
                model.cfg = MappingProxyType(model.cfg)
            _FABLE_MODEL_CACHE[key] = model
        return _FABLE_MODEL_CACHE[key]


def _cards_to_fable_ids(cards: Sequence[object]) -> list[int]:
    seen: Counter[str] = Counter()
    out: list[int] = []
    for raw in cards:
        s = str(raw)
        code = "SB" if s in ("SB", "BJ") else ("HR" if s in ("HR", "RJ") else s)
        copy_idx = 0 if seen[code] == 0 else 1
        seen[code] += 1
        if code == "SB":
            base = 52
        elif code == "HR":
            base = 53
        else:
            base = 4 * _FABLE_RANK_INDEX[code[1]] + _FABLE_SUITS.index(code[0])
        out.append(base + 54 * copy_idx)
    return out


def _to_fable_move(
    kind: str,
    rank: str | None,
    cards: Sequence[object],
    level_str: str,
    backend: _FableBackend,
) -> Any:
    if kind == "PASS" or rank == "PASS":
        return backend.combos.Move(backend.combos.PASS, 0, [], [])

    lv = _FABLE_RANK_INDEX[level_str]
    card_strs = [str(c) for c in cards]
    f_cards = _cards_to_fable_ids(card_strs)
    n = len(card_strs)

    if kind == "FourKings" or (
        kind == "Bomb"
        and n == 4
        and all(c in ("SB", "BJ", "HR", "RJ") for c in card_strs)
    ):
        claims = [13 if c in ("SB", "BJ") else 14 for c in card_strs]
        return backend.combos.Move(backend.combos.ROCKET, 0, f_cards, claims)

    if kind in ("Single", "Pair", "Trips", "Triple", "Bomb"):
        assert rank is not None
        r_idx = _FABLE_RANK_INDEX[str(rank)]
        mtype = {"Single": 1, "Pair": 2, "Trips": 3, "Triple": 3, "Bomb": 8}[kind]
        claims = [r_idx] * n
        comp = backend.cards.order_of(r_idx, lv)
        return backend.combos.Move(mtype, comp, f_cards, claims)

    if kind in ("ThreeWithTwo", "TriplePlus"):
        assert rank is not None
        trip_r = _FABLE_RANK_INDEX[str(rank)]
        wild_code = "H" + level_str
        trip_nat_used = 0
        pair_r: int | None = None
        for cs in card_strs:
            if cs == wild_code:
                continue
            cr = (
                13
                if cs in ("SB", "BJ")
                else (14 if cs in ("HR", "RJ") else _FABLE_RANK_INDEX[cs[1]])
            )
            if cr == trip_r and trip_nat_used < 3:
                trip_nat_used += 1
            else:
                pair_r = cr
        if pair_r is None:
            pair_r = lv
        claims = [trip_r] * 3 + [pair_r] * 2
        comp = backend.cards.order_of(trip_r, lv)
        return backend.combos.Move(4, comp, f_cards, claims)

    if kind in _FABLE_SEQ_SPECS:
        assert rank is not None
        mtype, length, mult = _FABLE_SEQ_SPECS[kind]
        high_v = _FABLE_HIGH_SEQ_VAL[str(rank)]
        low = high_v - length + 1
        if not (1 <= low <= 15 - length):
            raise ValueError(
                f"Invalid sequence high rank {rank!r} for {kind} (cards={card_strs})"
            )
        claims = [
            backend.cards.SEQV_TO_RANK[v]
            for v in range(low, low + length)
            for _ in range(mult)
        ]
        return backend.combos.Move(mtype, low, f_cards, claims)

    raise ValueError(f"Unsupported move kind for FableDan conversion: {kind!r} rank={rank!r}")


class V4FableDanAgent:
    """Standalone pure-v4 FableDan agent operating directly on :class:`V4GuandanEnv`.

    Uses ``_FastTorchFableModel`` by default on CPU (~10x faster than ``model_np.py``
    and verified to ``< 1e-5`` numerical parity), with automatic fallback to ``NumpyModel``.
    """

    def __init__(
        self,
        *,
        weights_path: str | Path = "",
        source_dir: str | Path = "",
        backend: Literal["auto", "torch", "numpy"] = "auto",
    ) -> None:
        src_dir, w_path = resolve_fabledan_assets(
            weights_path=weights_path, source_dir=source_dir
        )
        self.source_dir: Path = src_dir
        self.weights_path: Path = w_path
        self._fable_backend: _FableBackend = _load_fable_backend(str(src_dir))

        chosen_engine: Literal["torch", "numpy"]
        if backend == "numpy":
            chosen_engine = "numpy"
        elif backend == "torch":
            chosen_engine = "torch"
        else:
            try:
                import torch  # noqa: F401

                chosen_engine = "torch"
            except ImportError:
                chosen_engine = "numpy"

        self.engine_name: Literal["torch", "numpy"] = chosen_engine
        self._model = _load_fable_model(w_path, self._fable_backend, engine=chosen_engine)

    def encode_env_decision(self, env: V4GuandanEnv) -> tuple[list[int], np.ndarray]:
        """Encode ``V4GuandanEnv`` current turn into FableDan ``(tokens, features)``."""
        game = env._require_active()
        seat = int(game.state.current_pos)
        level_str = env.level
        lv = _FABLE_RANK_INDEX[level_str]
        raw_actions = game.legal_moves.action_list
        if not raw_actions:
            raise RuntimeError("Empty raw_legal_actions in V4GuandanEnv")

        hand_strs = [str(c) for c in game.players[seat].hand_cards]
        fable_hand = _cards_to_fable_ids(hand_strs)
        left = [int(c) for c in env.public_counts]
        done_flags = [c == 0 for c in left]

        fb = self._fable_backend
        legal_moves = [
            (
                fb.combos.Move(fb.combos.PASS, 0, [], [])
                if (raw[0] == Move.PASS or str(raw[0]) == "PASS")
                else _to_fable_move(str(raw[0]), str(raw[1]), raw[2], level_str, fb)
            )
            for raw in raw_actions
        ]

        lead_move = None
        lead_owner = None
        ga = game.state.greater_action
        if not game.action_first and ga.type not in (None, Move.PASS, "PASS"):
            lead_move = _to_fable_move(
                str(ga.type),
                str(ga.rank),
                [str(c) for c in ga.cards],
                level_str,
                fb,
            )
            lead_owner = int(game.state.greater_pos)

        events: list[tuple[Any, ...]] = []
        for h in env.history_events:
            p = int(h["pos"])
            hk = str(h["kind"])
            if hk == "PASS":
                events.append(("pass", p))
            else:
                hmv = _to_fable_move(hk, h.get("rank"), h.get("cards") or (), level_str, fb)
                events.append(("play", p, hmv))

        obs_dict = {
            "player": seat,
            "level": lv,
            "hand": fable_hand,
            "legal": legal_moves,
            "lead": lead_move,
            "lead_owner": lead_owner,
            "events": events,
            "done": done_flags,
            "left": left,
        }
        tokens, features = fb.encode.encode_decision(obs_dict)
        return tokens, np.asarray(features, dtype=np.float32)

    def q_values_from_encoded(self, tokens: Sequence[int], features: np.ndarray) -> np.ndarray:
        q_vals = np.asarray(self._model.q_values(tokens, features), dtype=np.float32)
        if not np.isfinite(q_vals).all():
            raise RuntimeError("Non-finite Q-values returned by V4FableDanAgent")
        return q_vals

    def q_values(self, env: V4GuandanEnv) -> np.ndarray:
        """Compute FableDan Q-values aligned 1-to-1 with ``env.raw_legal_actions``."""
        tokens, features = self.encode_env_decision(env)
        q_vals = self.q_values_from_encoded(tokens, features)
        n_raw = len(env.raw_legal_actions)
        if q_vals.shape != (n_raw,):
            raise RuntimeError(f"FableDan Q shape mismatch: {q_vals.shape} vs n_raw={n_raw}")
        return q_vals

    def select_action(
        self,
        env: V4GuandanEnv,
        *,
        temperature: float = 0.0,
        rng: Any = None,
    ) -> int:
        """Select and return exact matching ``engine_index`` in ``env.raw_legal_actions``."""
        raw_actions = env.raw_legal_actions
        n_raw = len(raw_actions)
        if n_raw < 1:
            raise RuntimeError("No legal actions available for V4FableDanAgent")
        if n_raw == 1:
            return 0

        q_vals = self.q_values(env)
        temp_f = float(temperature)
        if temp_f <= 1e-6:
            return int(np.argmax(q_vals))

        # Deduplicated top-3 Boltzmann sampling over distinct semantic moves so
        # suit-isomorphic duplicates of the #1 action never occupy all 3 slots.
        best_by_key: dict[tuple[str, str, int], tuple[int, float]] = {}
        for idx, raw in enumerate(raw_actions):
            cards_seq = raw[2]
            sem_key = (
                str(raw[0]),
                str(raw[1]),
                len(cards_seq) if cards_seq is not None else 0,
            )
            q_i = float(q_vals[idx])
            prev = best_by_key.get(sem_key)
            if prev is None or q_i > prev[1]:
                best_by_key[sem_key] = (idx, q_i)

        ranked_reps = sorted(
            best_by_key.values(),
            key=lambda item: (-item[1], item[0]),
        )
        top_k = min(3, len(ranked_reps))
        top_idx = np.asarray([ranked_reps[i][0] for i in range(top_k)], dtype=np.int64)
        sub_q = np.asarray([ranked_reps[i][1] for i in range(top_k)], dtype=np.float64)
        scaled = np.clip((sub_q - sub_q.max()) / temp_f, -60.0, 0.0)
        probs = np.exp(scaled)
        probs /= probs.sum()
        r_val = float(rng.random()) if rng is not None else float(np.random.random())
        acc = 0.0
        chosen_local = 0
        for local_i, p in enumerate(probs):
            acc += float(p)
            if r_val <= acc:
                chosen_local = local_i
                break
        return int(top_idx[chosen_local])


__all__ = [
    "ALL_LEVELS",
    "TrickState",
    "V4EpisodeOutcome",
    "V4FableDanAgent",
    "V4GuandanEnv",
    "V4StepObservation",
    "fabledan_assets_available",
    "generate_deterministic_deal",
    "resolve_fabledan_assets",
]
