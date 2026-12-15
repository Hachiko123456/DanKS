"""Pure deterministic Phase 0.5b opening-hand doubling policy for DanKS v4.

Zero Qt, NumPy, Torch, OpenCV, Win32, or external package dependencies (< 0.1 ms/hand).
Evaluates ONLY the observer's confirmed 27-card dealt hand and current level card;
never inspects hidden opponent hands. All ambiguous, incomplete, or exchange-active
inputs fail closed to ``no_double``.

Calibrated 2x rule (Phase 0.5b ``R6``, validated jointly on 1,652 real Tencent seats
via 5-fold game-grouped CV and 1,750 independent stratified u000050 vs 3x FableDan
games under exact 1:2:4 Tencent GM):
    score >= 7.00
    OR (score >= 6.00 AND n_bombs >= 1 AND (n_wild + n_joker) >= 2)

4x Super-Double remains disabled/gated by default (``allow_4x=False``) pending
paid-card cost confirmation and 4x UI template support.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Literal

DoubleMode = Literal["manual", "always_no_double", "selective_2x_dry_run", "selective_2x"]
DoubleAction = Literal["none", "no_double", "double_2x", "double_4x"]
DoubleDecisionKind = Literal[
    "manual",
    "no_double",
    "double_2x",
    "double_4x",
    "dry_run_would_double",
    "dry_run_would_double_4x",
    "fallback_no_double",
]

POLICY_VERSION: str = "phase05b_r6"
DOUBLE_MODES: tuple[DoubleMode, ...] = (
    "manual",
    "always_no_double",
    "selective_2x_dry_run",
    "selective_2x",
)
DEFAULT_DOUBLE_MODE: DoubleMode = "selective_2x"
DEFAULT_DOUBLE_THRESHOLD: float = 7.00
DOUBLE_2X_THRESHOLD: float = DEFAULT_DOUBLE_THRESHOLD
CONTROL_GUARD_SCORE_THRESHOLD: float = 6.00
CONTROL_GUARD_MIN_BOMBS: int = 1
CONTROL_GUARD_MIN_CONTROL: int = 2

DEFAULT_ALLOW_4X: bool = False
DEFAULT_4X_THRESHOLD: float = 9.00
DEFAULT_4X_MIN_BOMBS: int = 2
DEFAULT_4X_MIN_CONTROL: int = 2

LOOSE_LOW_SINGLE_FREE_LIMIT: int = 4
LOOSE_LOW_SINGLE_PENALTY: float = 0.35
NO_TOP_CONTROL_PENALTY: float = 0.50

# Standard 5-card straight windows in rank numbers (1=A, 2..13=2..K, 14=A-high).
_STRAIGHT_WINDOWS: tuple[tuple[int, int, int, int, int], ...] = (
    (1, 2, 3, 4, 5),
    (2, 3, 4, 5, 6),
    (3, 4, 5, 6, 7),
    (4, 5, 6, 7, 8),
    (5, 6, 7, 8, 9),
    (6, 7, 8, 9, 10),
    (7, 8, 9, 10, 11),
    (8, 9, 10, 11, 12),
    (9, 10, 11, 12, 13),
    (10, 11, 12, 13, 14),
)


class WireCardError(ValueError):
    """Raised when a wire card code is not a valid physical two-deck card."""


def encode_card(suit: int, rank: int, copy: int = 0) -> int:
    """Encode ``(suit, rank, copy)`` into Tencent two-deck wire integer code."""
    if type(suit) is not int or suit not in (0, 1, 2, 3, 4):
        raise WireCardError(f"invalid suit: {suit!r}")
    if type(copy) is not int or copy not in (0, 1):
        raise WireCardError(f"invalid copy index: {copy!r}")
    if type(rank) is not int:
        raise WireCardError(f"invalid rank: {rank!r}")
    if suit == 0:
        if rank not in (14, 15):
            raise WireCardError(f"invalid joker rank: {rank!r}")
    elif not (1 <= rank <= 13):
        raise WireCardError(f"invalid rank: {rank!r}")
    return (copy << 8) | (suit << 4) | rank


def card_parts(code: int) -> tuple[int, int, int]:
    """Decode Tencent wire card integer into ``(suit, rank, copy)``."""
    if type(code) is not int or code < 0:
        raise WireCardError(f"invalid card code: {code!r}")
    rank = code & 0x0F
    suit = (code >> 4) & 0x0F
    copy = code >> 8
    if suit not in (0, 1, 2, 3, 4):
        raise WireCardError(f"invalid suit: {suit}")
    if copy not in (0, 1):
        raise WireCardError(f"invalid copy index: {copy}")
    if suit == 0:
        if rank not in (14, 15):
            raise WireCardError(f"invalid joker rank: {rank}")
    elif not (1 <= rank <= 13):
        raise WireCardError(f"invalid rank: {rank}")
    return suit, rank, copy


@dataclass(frozen=True, slots=True)
class OpeningHandFeatures:
    """Deterministic Formula-A opening-hand arsenal, control, and structure counts."""

    nat_4: int
    nat_5: int
    nat_6p: int
    four_kings: int
    has_nat_sf: int
    n_wild: int
    eff_rj: int
    eff_bj: int
    n_plain_level: int
    score: float
    loose_low_singles: int = 0
    no_top_control: int = 0
    structure_penalty: float = 0.0

    @property
    def n_bombs(self) -> int:
        """Total natural bombs (4-bomb, 5-bomb, 6+ bomb, straight flush, four kings)."""
        return self.nat_4 + self.nat_5 + self.nat_6p + self.has_nat_sf + self.four_kings

    @property
    def n_joker(self) -> int:
        """Total raw jokers in hand (4 when Four Kings is present, else eff_rj + eff_bj)."""
        return 4 if self.four_kings else (self.eff_rj + self.eff_bj)

    @property
    def n_control(self) -> int:
        """Total top control cards (heart-level wilds + jokers)."""
        return self.n_wild + self.n_joker


@dataclass(frozen=True, slots=True)
class Phase05DoubleDecision:
    """Result of evaluating opening-hand doubling under Phase 0.5b calibrated policy."""

    mode: DoubleMode
    action: DoubleAction
    decision: DoubleDecisionKind
    reason: str
    score: float | None
    threshold: float
    would_double: bool
    multiplier: int = 1
    policy_version: str = POLICY_VERSION
    features: OpeningHandFeatures | None = None


def normalize_double_mode(value: object) -> DoubleMode:
    """Validate and normalize a doubling mode string; unknown values fail closed."""
    text = str(value or "").strip().lower()
    if text in DOUBLE_MODES:
        return text  # type: ignore[return-value]
    return "always_no_double"


def extract_opening_hand_features(hand: Sequence[int], level: int) -> OpeningHandFeatures:
    """Extract deterministic Formula-A features from a confirmed 27-card dealt hand.

    Parity invariant: bit-for-bit identical to
    ``guance.domain.opening_strength.extract_opening_hand_features``.
    Red-wild detection uses ``card_parts(code)[:2] == (2, level)`` so both
    physical copies (``copy=0`` and ``copy=1``) are counted accurately.
    """
    if type(level) is not int or not (1 <= level <= 13):
        raise ValueError("level must be an integer in 1..13")
    if isinstance(hand, (str, bytes)) or not isinstance(hand, Sequence):
        raise TypeError("hand must be a sequence of wire card integers")
    if len(hand) != 27:
        raise ValueError("opening hand must contain exactly 27 cards")

    seen_codes: set[int] = set()
    n_wild = 0
    n_rj = 0
    n_bj = 0
    suit_ranks: dict[int, set[int]] = {1: set(), 2: set(), 3: set(), 4: set()}
    rank_counts: Counter[int] = Counter()

    for code in hand:
        parts = card_parts(code)
        if code in seen_codes:
            raise ValueError("opening hand contains duplicate wire card codes")
        seen_codes.add(code)
        suit, rank, _copy = parts
        if suit == 0:
            if rank == 15:
                n_rj += 1
            elif rank == 14:
                n_bj += 1
            else:
                raise ValueError("invalid joker rank")
        elif parts[:2] == (2, level):
            # Heart level card (copy=0 and copy=1) -> wild card.
            n_wild += 1
        else:
            suit_ranks[suit].add(rank)
            rank_counts[rank] += 1

    four_kings = 1 if (n_rj == 2 and n_bj == 2) else 0
    eff_rj = 0 if four_kings else n_rj
    eff_bj = 0 if four_kings else n_bj
    no_top_control = 1 if (n_rj + n_bj + n_wild == 0) else 0
    fixed_control = 3.8 * four_kings + 1.6 * n_wild + 0.9 * eff_rj + 0.45 * eff_bj

    def _eval_arsenal(
        rc: Counter[int],
        *,
        has_sf: int,
    ) -> tuple[float, int, int, int, int, int, int, float]:
        n4 = 0
        n5 = 0
        n6p = 0
        eff_plain_level = 0
        raw_low_singles = 0
        for rank, count in rc.items():
            if count <= 0:
                continue
            if count == 4:
                n4 += 1
            elif count == 5:
                n5 += 1
            elif count >= 6:
                n6p += 1
            elif rank == level:
                # Only plain level cards NOT consumed by a natural bomb or a
                # natural straight flush contribute +0.45 each.
                eff_plain_level = count
            elif count == 1 and rank not in (1, 2):
                # Unpairable low isolated singles (excluding jokers, level, 2, A).
                raw_low_singles += 1
        arsenal = (2.5 if has_sf else 0.0) + 1.7 * n4 + 2.8 * n5 + 3.8 * n6p
        loose_low = max(0, raw_low_singles - n_wild)
        excess_singles = max(0, loose_low - LOOSE_LOW_SINGLE_FREE_LIMIT)
        penalty = round(
            LOOSE_LOW_SINGLE_PENALTY * excess_singles
            + (NO_TOP_CONTROL_PENALTY if no_top_control else 0.0),
            4,
        )
        raw_total = arsenal + fixed_control + 0.45 * eff_plain_level - penalty
        return raw_total, n4, n5, n6p, has_sf, eff_plain_level, loose_low, penalty

    # Strictly disjoint valuation: a card cannot simultaneously score as part of
    # a natural straight flush, a natural bomb, a plain level card, or a loose single.
    best = _eval_arsenal(rank_counts, has_sf=0)
    for s in (1, 2, 3, 4):
        present = suit_ranks[s]
        if len(present) < 5:
            continue
        for win in _STRAIGHT_WINDOWS:
            rrs = tuple(1 if r == 14 else r for r in win)
            if all(r in present for r in rrs):
                rem = Counter(rank_counts)
                for r in rrs:
                    rem[r] -= 1
                cand = _eval_arsenal(rem, has_sf=1)
                if cand[0] > best[0] + 1e-9 or (
                    abs(cand[0] - best[0]) <= 1e-9 and cand[6] < best[6]
                ):
                    best = cand

    (
        raw_total,
        nat_4,
        nat_5,
        nat_6p,
        has_nat_sf,
        eff_plain_level,
        loose_low_singles,
        structure_penalty,
    ) = best
    score = round(max(0.0, raw_total), 4)
    return OpeningHandFeatures(
        nat_4=nat_4,
        nat_5=nat_5,
        nat_6p=nat_6p,
        four_kings=four_kings,
        has_nat_sf=has_nat_sf,
        n_wild=n_wild,
        eff_rj=eff_rj,
        eff_bj=eff_bj,
        n_plain_level=eff_plain_level,
        score=score,
        loose_low_singles=loose_low_singles,
        no_top_control=no_top_control,
        structure_penalty=structure_penalty,
    )


def _parse_finite_float(value: object) -> float | None:
    """Parse finite numeric threshold, strictly rejecting bool, NaN, Inf, and non-numbers."""
    if isinstance(value, bool):
        return None
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return round(num, 4)


def _parse_nonneg_int(value: object) -> int | None:
    """Parse non-negative int guard, strictly rejecting bool, float, None, str, and negatives."""
    if type(value) is not int or value < 0:
        return None
    return value


def evaluate_phase05_double(
    hand: Sequence[int] | None,
    level: int | None,
    *,
    mode: DoubleMode | str = DEFAULT_DOUBLE_MODE,
    exchange_status: str = "none",
    threshold: float = DEFAULT_DOUBLE_THRESHOLD,
    use_control_guard: bool = True,
    control_guard_threshold: float = CONTROL_GUARD_SCORE_THRESHOLD,
    control_guard_min_bombs: int = CONTROL_GUARD_MIN_BOMBS,
    control_guard_min_control: int = CONTROL_GUARD_MIN_CONTROL,
    allow_4x: bool = DEFAULT_ALLOW_4X,
    threshold_4x: float = DEFAULT_4X_THRESHOLD,
    min_bombs_4x: int = DEFAULT_4X_MIN_BOMBS,
    min_control_4x: int = DEFAULT_4X_MIN_CONTROL,
) -> Phase05DoubleDecision:
    """Decide pre-play doubling action with strict fail-closed fallbacks to ``no_double``.

    Default calibrated 2x rule (``R6``):
        ``score >= 7.00`` OR ``(score >= 6.00 AND n_bombs >= 1 AND n_wild + n_joker >= 2)``.

    4x Super-Double is disabled by default (``allow_4x=False``) and only considered
    when explicitly opted in via ``allow_4x=True``.
    """
    resolved_mode = normalize_double_mode(mode)
    parsed_cutoff = _parse_finite_float(threshold)
    safe_cutoff = parsed_cutoff if parsed_cutoff is not None else DEFAULT_DOUBLE_THRESHOLD

    # Handle manual mode FIRST: manual always takes no action regardless of threshold values.
    if resolved_mode == "manual":
        return Phase05DoubleDecision(
            mode="manual",
            action="none",
            decision="manual",
            reason="manual",
            score=None,
            threshold=safe_cutoff,
            would_double=False,
            multiplier=1,
        )

    if resolved_mode == "always_no_double":
        passive_feats: OpeningHandFeatures | None = None
        if (
            hand is not None
            and not isinstance(hand, (str, bytes))
            and isinstance(hand, Sequence)
            and type(level) is int
            and 1 <= level <= 13
            and len(hand) == 27
        ):
            try:
                passive_feats = extract_opening_hand_features(hand, level)
            except (ValueError, TypeError):
                passive_feats = None
        return Phase05DoubleDecision(
            mode="always_no_double",
            action="no_double",
            decision="no_double",
            reason="always_no_double",
            score=passive_feats.score if passive_feats is not None else None,
            threshold=safe_cutoff,
            would_double=False,
            multiplier=1,
            features=passive_feats,
        )

    # Selective modes (dry_run or live selective_2x): validate active config strictly & fail closed.
    if parsed_cutoff is None:
        return Phase05DoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="invalid_threshold",
            score=None,
            threshold=DEFAULT_DOUBLE_THRESHOLD,
            would_double=False,
            multiplier=1,
        )
    cutoff = parsed_cutoff

    guard_enabled = bool(use_control_guard)
    guard_cutoff = CONTROL_GUARD_SCORE_THRESHOLD
    guard_min_bombs = CONTROL_GUARD_MIN_BOMBS
    guard_min_control = CONTROL_GUARD_MIN_CONTROL
    if guard_enabled:
        parsed_guard_cutoff = _parse_finite_float(control_guard_threshold)
        parsed_guard_bombs = _parse_nonneg_int(control_guard_min_bombs)
        parsed_guard_ctrl = _parse_nonneg_int(control_guard_min_control)
        if parsed_guard_cutoff is None or parsed_guard_bombs is None or parsed_guard_ctrl is None:
            return Phase05DoubleDecision(
                mode=resolved_mode,
                action="no_double",
                decision="fallback_no_double",
                reason="invalid_threshold",
                score=None,
                threshold=cutoff,
                would_double=False,
                multiplier=1,
            )
        guard_cutoff = parsed_guard_cutoff
        guard_min_bombs = parsed_guard_bombs
        guard_min_control = parsed_guard_ctrl

    # Only validate 4x parameters when explicitly opted in via `allow_4x is True`.
    cutoff_4x = DEFAULT_4X_THRESHOLD
    parsed_4x_bombs = DEFAULT_4X_MIN_BOMBS
    parsed_4x_ctrl = DEFAULT_4X_MIN_CONTROL
    if allow_4x is True:
        parsed_4x_cutoff = _parse_finite_float(threshold_4x)
        p4b = _parse_nonneg_int(min_bombs_4x)
        p4c = _parse_nonneg_int(min_control_4x)
        if parsed_4x_cutoff is None or p4b is None or p4c is None:
            return Phase05DoubleDecision(
                mode=resolved_mode,
                action="no_double",
                decision="fallback_no_double",
                reason="invalid_threshold",
                score=None,
                threshold=cutoff,
                would_double=False,
                multiplier=1,
            )
        cutoff_4x = parsed_4x_cutoff
        parsed_4x_bombs = p4b
        parsed_4x_ctrl = p4c

    # Selective modes: every game-state ambiguity fails closed to no_double.
    norm_exchange = str(exchange_status or "none").strip().lower()
    if norm_exchange != "none":
        return Phase05DoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="exchange_active",
            score=None,
            threshold=cutoff,
            would_double=False,
            multiplier=1,
        )

    if type(level) is not int or not (1 <= level <= 13):
        return Phase05DoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="level_unconfirmed",
            score=None,
            threshold=cutoff,
            would_double=False,
            multiplier=1,
        )

    if hand is None or isinstance(hand, (str, bytes)) or not isinstance(hand, Sequence) or len(hand) != 27:
        return Phase05DoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="hand_incomplete",
            score=None,
            threshold=cutoff,
            would_double=False,
            multiplier=1,
        )

    if any(type(c) is not int for c in hand):
        return Phase05DoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="invalid_hand_card",
            score=None,
            threshold=cutoff,
            would_double=False,
            multiplier=1,
        )

    if len(set(hand)) != 27:
        return Phase05DoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="hand_incomplete",
            score=None,
            threshold=cutoff,
            would_double=False,
            multiplier=1,
        )

    try:
        feats = extract_opening_hand_features(hand, level)
    except (ValueError, TypeError):
        return Phase05DoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="fallback_no_double",
            reason="invalid_hand_card",
            score=None,
            threshold=cutoff,
            would_double=False,
            multiplier=1,
        )

    # Optional gated 4x Super-Double (strictly disabled by default).
    if (
        allow_4x is True
        and feats.score >= cutoff_4x
        and feats.n_bombs >= parsed_4x_bombs
        and feats.n_control >= parsed_4x_ctrl
    ):
        reason_4x = f"4x:score>={cutoff_4x:.2f}&b>={parsed_4x_bombs}&ctrl>={parsed_4x_ctrl}"
        if resolved_mode == "selective_2x_dry_run":
            return Phase05DoubleDecision(
                mode="selective_2x_dry_run",
                action="no_double",
                decision="dry_run_would_double_4x",
                reason=reason_4x,
                score=feats.score,
                threshold=cutoff_4x,
                would_double=True,
                multiplier=1,
                features=feats,
            )
        return Phase05DoubleDecision(
            mode="selective_2x",
            action="double_4x",
            decision="double_4x",
            reason=reason_4x,
            score=feats.score,
            threshold=cutoff_4x,
            would_double=True,
            multiplier=4,
            features=feats,
        )

    # Calibrated Phase 0.5b 2x rule (R6):
    #   Primary branch: score >= 7.00
    #   Control-guarded branch: score >= 6.00 AND n_bombs >= 1 AND n_wild + n_joker >= 2
    reason_2x: str | None = None
    if feats.score >= cutoff:
        reason_2x = f"score>={cutoff:.2f}"
    elif (
        guard_enabled
        and feats.score >= guard_cutoff
        and feats.n_bombs >= guard_min_bombs
        and feats.n_control >= guard_min_control
    ):
        reason_2x = (
            f"score>={guard_cutoff:.2f}"
            f"&b>={guard_min_bombs}"
            f"&ctrl>={guard_min_control}"
        )

    if reason_2x is None:
        return Phase05DoubleDecision(
            mode=resolved_mode,
            action="no_double",
            decision="no_double",
            reason="below_threshold",
            score=feats.score,
            threshold=cutoff,
            would_double=False,
            multiplier=1,
            features=feats,
        )

    if resolved_mode == "selective_2x_dry_run":
        return Phase05DoubleDecision(
            mode="selective_2x_dry_run",
            action="no_double",
            decision="dry_run_would_double",
            reason=reason_2x,
            score=feats.score,
            threshold=cutoff,
            would_double=True,
            multiplier=1,
            features=feats,
        )

    return Phase05DoubleDecision(
        mode="selective_2x",
        action="double_2x",
        decision="double_2x",
        reason=reason_2x,
        score=feats.score,
        threshold=cutoff,
        would_double=True,
        multiplier=2,
        features=feats,
    )


__all__ = [
    "CONTROL_GUARD_MIN_BOMBS",
    "CONTROL_GUARD_MIN_CONTROL",
    "CONTROL_GUARD_SCORE_THRESHOLD",
    "DEFAULT_4X_MIN_BOMBS",
    "DEFAULT_4X_MIN_CONTROL",
    "DEFAULT_4X_THRESHOLD",
    "DEFAULT_ALLOW_4X",
    "DEFAULT_DOUBLE_MODE",
    "DEFAULT_DOUBLE_THRESHOLD",
    "DOUBLE_2X_THRESHOLD",
    "DOUBLE_MODES",
    "DoubleAction",
    "DoubleDecisionKind",
    "DoubleMode",
    "LOOSE_LOW_SINGLE_FREE_LIMIT",
    "LOOSE_LOW_SINGLE_PENALTY",
    "NO_TOP_CONTROL_PENALTY",
    "OpeningHandFeatures",
    "POLICY_VERSION",
    "Phase05DoubleDecision",
    "WireCardError",
    "card_parts",
    "encode_card",
    "evaluate_phase05_double",
    "extract_opening_hand_features",
    "normalize_double_mode",
]
