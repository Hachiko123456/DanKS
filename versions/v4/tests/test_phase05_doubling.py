"""Unit and parity tests for DanKS v4 Phase 0.5b opening-hand doubling policy."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time

import pytest

# Ensure read-only guance domain module and DanKS_v4 are importable.
_ROOTS = [r"d:\project\DanKS\versions\v4", r"D:\project\guance\src"]
for _r in reversed(_ROOTS):
    if _r not in sys.path:
        sys.path.insert(0, _r)

from guance.domain.cards import full_deck as guance_full_deck
from guance.domain.opening_strength import (
    extract_opening_hand_features as guance_extract_features,
)

from DanKS_v4.doubling import (
    CONTROL_GUARD_MIN_BOMBS,
    CONTROL_GUARD_MIN_CONTROL,
    CONTROL_GUARD_SCORE_THRESHOLD,
    DEFAULT_4X_THRESHOLD,
    DEFAULT_ALLOW_4X,
    DEFAULT_DOUBLE_MODE,
    DEFAULT_DOUBLE_THRESHOLD,
    DOUBLE_2X_THRESHOLD,
    POLICY_VERSION,
    card_parts,
    encode_card,
    evaluate_phase05_double,
    extract_opening_hand_features,
    normalize_double_mode,
)

CALIBRATION_JSON = Path(
    r"d:\project\DanKS\versions\v4\artifacts\phase05_doubling_calibration.json"
)
PHASE05_REAL_DATA = Path(
    r"C:\Users\yhx\.gemini\antigravity\brain\72db86dd-4653-4433-ba47-53420bdf5f27"
    r"\scratch\phase05_4seat_doubling_data.json"
)


def _pad_to_27(cards: list[int], *, level: int = 2) -> tuple[int, ...]:
    """Pad partial hand to 27 distinct wire codes without creating accidental bombs or SFs."""
    chosen = set(cards)
    rank_used: dict[int, int] = {}
    for c in cards:
        suit, rank, _copy = card_parts(c)
        if suit in (1, 2, 3, 4):
            rank_used[rank] = rank_used.get(rank, 0) + 1

    # Alternate suit pairs by rank parity so filler cards can never form a 5-card same-suit SF,
    # and cap multiplicity at 3 so filler cards never form an accidental 4-bomb.
    for rank in (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1, 2):
        if rank == level:
            continue
        if rank_used.get(rank, 0) >= 3:
            continue
        suits = (1, 3) if (rank % 2 == 1) else (2, 4)
        for suit in suits:
            if rank_used.get(rank, 0) >= 3:
                break
            for copy in (0, 1):
                if len(chosen) >= 27:
                    return tuple(sorted(chosen))
                if rank_used.get(rank, 0) >= 3:
                    break
                code = encode_card(suit, rank, copy)
                if code not in chosen:
                    chosen.add(code)
                    rank_used[rank] = rank_used.get(rank, 0) + 1
    assert len(chosen) == 27
    return tuple(sorted(chosen))


def _hand_r6_exact_600_b1_ctrl2(level: int = 2) -> tuple[int, ...]:
    """1 five-bomb (9s = 2.80) + 2 wilds (2H copy 0 & 1 = 3.20) = 6.00 exactly, b=1, ctrl=2."""
    cards = [
        encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0),
        encode_card(4, 9, 0), encode_card(1, 9, 1),
        encode_card(2, level, 0), encode_card(2, level, 1),
    ]
    return _pad_to_27(cards, level=level)


def _hand_580_b1_ctrl2(level: int = 2) -> tuple[int, ...]:
    """1 four-bomb (9s = 1.70) + 2 wilds (3.20) + 2 plain level (0.90) = 5.80 (< 6.00)."""
    cards = [
        encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0), encode_card(4, 9, 0),
        encode_card(2, level, 0), encode_card(2, level, 1),
        encode_card(1, level, 0), encode_card(3, level, 0),
    ]
    return _pad_to_27(cards, level=level)


def _hand_690_b1_ctrl2(level: int = 2) -> tuple[int, ...]:
    """1 five-bomb (2.80) + 2 wilds (3.20) + 2 plain level (0.90) = 6.90, b=1, ctrl=2."""
    cards = [
        encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0),
        encode_card(4, 9, 0), encode_card(1, 9, 1),
        encode_card(2, level, 0), encode_card(2, level, 1),
        encode_card(1, level, 0), encode_card(3, level, 0),
    ]
    return _pad_to_27(cards, level=level)


def _hand_645_low_control(level: int = 2) -> tuple[int, ...]:
    """3 four-bombs (5.10) + 1 RJ (0.90) + 1 plain level (0.45) = 6.45, b=3, ctrl=1 (NO DOUBLE)."""
    cards = [
        encode_card(1, 7, 0), encode_card(2, 7, 0), encode_card(3, 7, 0), encode_card(4, 7, 0),
        encode_card(1, 9, 0), encode_card(2, 9, 0), encode_card(3, 9, 0), encode_card(4, 9, 0),
        encode_card(1, 13, 0), encode_card(2, 13, 0), encode_card(3, 13, 0), encode_card(4, 13, 0),
        encode_card(0, 15, 0),
        encode_card(1, level, 0),
    ]
    return _pad_to_27(cards, level=level)


def _hand_635_bombless_high_ctrl(level: int = 2) -> tuple[int, ...]:
    """2 wilds (3.20) + 2 RJ (1.80) + 1 BJ (0.45) + 2 plain level (0.90) = 6.35, b=0, ctrl=5."""
    cards = [
        encode_card(2, level, 0), encode_card(2, level, 1),
        encode_card(0, 15, 0), encode_card(0, 15, 1),
        encode_card(0, 14, 0),
        encode_card(1, level, 0), encode_card(3, level, 0),
    ]
    return _pad_to_27(cards, level=level)


def _hand_710_low_control(level: int = 2) -> tuple[int, ...]:
    """1 six-bomb (3.80) + 1 five-bomb (2.80) + 1 BJ (0.45) + 1 plain level (0.45) = 7.50;
    use 1 six-bomb (3.80) + 1 four-bomb (1.70) + 1 wild (1.60) = 7.10, b=2, ctrl=1 (>= 7.00!)."""
    cards = [
        encode_card(1, 6, 0), encode_card(2, 6, 0), encode_card(3, 6, 0),
        encode_card(4, 6, 0), encode_card(1, 6, 1), encode_card(2, 6, 1),
        encode_card(1, 12, 0), encode_card(2, 12, 0), encode_card(3, 12, 0), encode_card(4, 12, 0),
        encode_card(2, level, 1),  # Deliberately use copy=1 wild!
    ]
    return _pad_to_27(cards, level=level)


def _hand_monster_1090(level: int = 2) -> tuple[int, ...]:
    """Four Kings (3.80) + six-bomb (3.80) + 2 wilds (3.20) + 1 plain level (0.45) = 11.25."""
    cards = [
        encode_card(0, 14, 0), encode_card(0, 14, 1),
        encode_card(0, 15, 0), encode_card(0, 15, 1),
        encode_card(1, 8, 0), encode_card(2, 8, 0), encode_card(3, 8, 0),
        encode_card(4, 8, 0), encode_card(1, 8, 1), encode_card(2, 8, 1),
        encode_card(2, level, 0), encode_card(2, level, 1),
        encode_card(1, level, 0),
    ]
    return _pad_to_27(cards, level=level)


def test_100pct_feature_parity_against_guance_on_400_full_deck_hands() -> None:
    """Verify exact field-for-field parity on 400 two-deck deals across all 13 levels."""
    rng = random.Random(20261206)
    base_deck = list(guance_full_deck())
    assert len(base_deck) == 108 and len(set(base_deck)) == 108

    checked = 0
    for deal_idx in range(100):
        deck = list(base_deck)
        rng.shuffle(deck)
        level = (deal_idx % 13) + 1
        for seat in range(4):
            hand = deck[seat * 27 : (seat + 1) * 27]
            f_v4 = extract_opening_hand_features(hand, level)
            f_gc = guance_extract_features(hand, level)
            assert f_v4.nat_4 == f_gc.nat_4
            assert f_v4.nat_5 == f_gc.nat_5
            assert f_v4.nat_6p == f_gc.nat_6p
            assert f_v4.four_kings == f_gc.four_kings
            assert f_v4.has_nat_sf == f_gc.has_nat_sf
            assert f_v4.n_wild == f_gc.n_wild
            assert f_v4.eff_rj == f_gc.eff_rj
            assert f_v4.eff_bj == f_gc.eff_bj
            assert f_v4.n_plain_level == f_gc.n_plain_level
            assert f_v4.loose_low_singles == f_gc.loose_low_singles
            assert f_v4.no_top_control == f_gc.no_top_control
            assert f_v4.structure_penalty == f_gc.structure_penalty
            assert f_v4.score == f_gc.score
            checked += 1
    assert checked == 400

    # Also verify exact parity on crafted edge hands (SF, Four Kings, copy=1 wilds, low-control).
    for hand in (
        _hand_r6_exact_600_b1_ctrl2(2),
        _hand_580_b1_ctrl2(2),
        _hand_690_b1_ctrl2(2),
        _hand_645_low_control(2),
        _hand_635_bombless_high_ctrl(2),
        _hand_710_low_control(2),
        _hand_monster_1090(2),
    ):
        f_v4 = extract_opening_hand_features(hand, 2)
        f_gc = guance_extract_features(hand, 2)
        assert f_v4.score == f_gc.score
        assert (
            f_v4.nat_4, f_v4.nat_5, f_v4.nat_6p, f_v4.four_kings, f_v4.has_nat_sf,
            f_v4.n_wild, f_v4.eff_rj, f_v4.eff_bj, f_v4.n_plain_level,
            f_v4.loose_low_singles, f_v4.no_top_control, f_v4.structure_penalty,
        ) == (
            f_gc.nat_4, f_gc.nat_5, f_gc.nat_6p, f_gc.four_kings, f_gc.has_nat_sf,
            f_gc.n_wild, f_gc.eff_rj, f_gc.eff_bj, f_gc.n_plain_level,
            f_gc.loose_low_singles, f_gc.no_top_control, f_gc.structure_penalty,
        )


def test_red_wild_detection_for_both_copy0_and_copy1_all_levels() -> None:
    """Red wild check must detect BOTH copy=0 and copy=1 heart level cards across levels 1..13."""
    for level in range(1, 14):
        w0 = encode_card(2, level, 0)
        w1 = encode_card(2, level, 1)
        assert card_parts(w0)[:2] == (2, level)
        assert card_parts(w1)[:2] == (2, level)
        assert w0 != w1

        h_c0 = _pad_to_27([w0], level=level)
        h_c1 = _pad_to_27([w1], level=level)
        h_both = _pad_to_27([w0, w1, encode_card(1, level, 1)], level=level)

        f0 = extract_opening_hand_features(h_c0, level)
        f1 = extract_opening_hand_features(h_c1, level)
        fb = extract_opening_hand_features(h_both, level)

        assert f0.n_wild == 1 and f0.n_plain_level == 0 and f0.no_top_control == 0
        assert f1.n_wild == 1 and f1.n_plain_level == 0 and f1.no_top_control == 0
        assert f0.score == f1.score
        assert fb.n_wild == 2 and fb.n_plain_level == 1 and fb.n_control == 2


def test_calibrated_r6_boundary_and_control_guard_rules() -> None:
    """Verify exact Phase 0.5b R6 boundaries: score>=7.00 OR (score>=6.00 & b>=1 & ctrl>=2)."""
    assert POLICY_VERSION == "phase05b_r6"
    assert DEFAULT_DOUBLE_MODE == "selective_2x"
    assert DEFAULT_DOUBLE_THRESHOLD == 7.00
    assert DOUBLE_2X_THRESHOLD == 7.00
    assert CONTROL_GUARD_SCORE_THRESHOLD == 6.00
    assert CONTROL_GUARD_MIN_BOMBS == 1
    assert CONTROL_GUARD_MIN_CONTROL == 2

    # 1. Exact control-guarded boundary: score=6.00, n_bombs=1, n_control=2 -> double_2x
    h600 = _hand_r6_exact_600_b1_ctrl2(level=2)
    d600 = evaluate_phase05_double(h600, 2, mode="selective_2x")
    assert d600.score == pytest.approx(6.00)
    assert d600.features is not None
    assert d600.features.n_bombs == 1 and d600.features.n_control == 2
    assert d600.action == "double_2x" and d600.decision == "double_2x"
    assert d600.reason == "score>=6.00&b>=1&ctrl>=2"
    assert d600.would_double is True and d600.multiplier == 2

    # 2. Below 6.00 even with b>=1 & ctrl>=2 -> no_double
    h580 = _hand_580_b1_ctrl2(level=2)
    d580 = evaluate_phase05_double(h580, 2, mode="selective_2x")
    assert d580.score == pytest.approx(5.80)
    assert d580.action == "no_double" and d580.decision == "no_double"
    assert d580.reason == "below_threshold" and d580.would_double is False

    # 3. Mid-zone [6.0, 7.0) WITH b>=1 & ctrl>=2 (score=6.90) -> double_2x
    h690 = _hand_690_b1_ctrl2(level=2)
    d690 = evaluate_phase05_double(h690, 2, mode="selective_2x")
    assert d690.score == pytest.approx(6.90)
    assert d690.action == "double_2x" and d690.reason == "score>=6.00&b>=1&ctrl>=2"

    # Disabling control guard restores pure >= 7.00 threshold
    d690_pure = evaluate_phase05_double(h690, 2, mode="selective_2x", use_control_guard=False)
    assert d690_pure.action == "no_double" and d690_pure.reason == "below_threshold"

    # 4. Mid-zone [6.0, 7.0) with low control (score=6.45, b=3, ctrl=1) -> NO DOUBLE (avoids -0.978 EV trap!)
    h645 = _hand_645_low_control(level=2)
    d645 = evaluate_phase05_double(h645, 2, mode="selective_2x")
    assert d645.score == pytest.approx(6.45)
    assert d645.features is not None and d645.features.n_bombs == 3 and d645.features.n_control == 1
    assert d645.action == "no_double" and d645.reason == "below_threshold"

    # 5. Mid-zone [6.0, 7.0) bombless high-control (score=6.35, b=0, ctrl=5) -> NO DOUBLE (n_bombs>=1 guard!)
    h635 = _hand_635_bombless_high_ctrl(level=2)
    d635 = evaluate_phase05_double(h635, 2, mode="selective_2x")
    assert d635.score == pytest.approx(6.35)
    assert d635.features is not None and d635.features.n_bombs == 0 and d635.features.n_control == 5
    assert d635.action == "no_double" and d635.reason == "below_threshold"

    # 6. Primary branch >= 7.00 even with ctrl=1 (score=7.10, copy=1 wild) -> double_2x via primary branch!
    h710 = _hand_710_low_control(level=2)
    d710 = evaluate_phase05_double(h710, 2, mode="selective_2x")
    assert d710.score == pytest.approx(7.10)
    assert d710.features is not None and d710.features.n_wild == 1 and d710.features.n_control == 1
    assert d710.action == "double_2x" and d710.reason == "score>=7.00"


def test_fail_closed_gates_and_modes() -> None:
    """Every ambiguous, incomplete, malformed, or exchange-active input fails closed to no_double."""
    strong = _hand_710_low_control(level=2)

    assert normalize_double_mode("invalid_mode") == "always_no_double"
    assert normalize_double_mode("") == "always_no_double"
    assert normalize_double_mode(None) == "always_no_double"

    # Manual & always_no_double & dry_run modes
    d_man = evaluate_phase05_double(strong, 2, mode="manual")
    assert d_man.action == "none" and d_man.decision == "manual" and d_man.would_double is False

    # Manual mode handles bad thresholds cleanly (never fails closed to fallback_no_double!)
    d_man_nan = evaluate_phase05_double(
        strong, 2, mode="manual", threshold=float("nan"), control_guard_min_bombs=None  # type: ignore[arg-type]
    )
    assert d_man_nan.action == "none" and d_man_nan.decision == "manual" and d_man_nan.reason == "manual"

    d_no = evaluate_phase05_double(strong, 2, mode="always_no_double")
    assert d_no.action == "no_double" and d_no.decision == "no_double"
    assert d_no.score == pytest.approx(7.10) and d_no.would_double is False

    d_no_nan = evaluate_phase05_double(strong, 2, mode="always_no_double", threshold=float("nan"))
    assert d_no_nan.action == "no_double" and d_no_nan.decision == "no_double" and d_no_nan.reason == "always_no_double"

    d_dry = evaluate_phase05_double(strong, 2, mode="selective_2x_dry_run")
    assert d_dry.action == "no_double" and d_dry.decision == "dry_run_would_double"
    assert d_dry.would_double is True and d_dry.multiplier == 1

    # Disabled 4x parameters MUST NOT break default allow_4x=False 2x decisions
    d_bad4x_ignored = evaluate_phase05_double(
        strong,
        2,
        mode="selective_2x",
        allow_4x=False,
        threshold_4x=float("nan"),
        min_bombs_4x=None,  # type: ignore[arg-type]
        min_control_4x=-1,
    )
    assert d_bad4x_ignored.action == "double_2x" and d_bad4x_ignored.multiplier == 2

    # Disabled control guard parameters MUST NOT break pure threshold evaluation
    d_badguard_ignored = evaluate_phase05_double(
        strong,
        2,
        mode="selective_2x",
        use_control_guard=False,
        control_guard_threshold=float("nan"),
        control_guard_min_bombs=None,  # type: ignore[arg-type]
    )
    assert d_badguard_ignored.action == "double_2x" and d_badguard_ignored.reason == "score>=7.00"

    # Fail-closed matrix (including bool thresholds, non-int/None/negative int guards, active bad 4x params)
    cases = [
        ({"hand": None, "level": 2}, "hand_incomplete"),
        ({"hand": strong[:26], "level": 2}, "hand_incomplete"),
        ({"hand": (*strong, encode_card(4, 1, 1)), "level": 2}, "hand_incomplete"),
        ({"hand": (*strong[:26], strong[0]), "level": 2}, "hand_incomplete"),
        ({"hand": "not-a-hand-of-27-characters", "level": 2}, "hand_incomplete"),
        ({"hand": strong, "level": None}, "level_unconfirmed"),
        ({"hand": strong, "level": 0}, "level_unconfirmed"),
        ({"hand": strong, "level": 14}, "level_unconfirmed"),
        ({"hand": strong, "level": True}, "level_unconfirmed"),
        ({"hand": strong, "level": "2"}, "level_unconfirmed"),
        ({"hand": strong, "level": 2, "exchange_status": "pending"}, "exchange_active"),
        ({"hand": strong, "level": 2, "exchange_status": "resolved"}, "exchange_active"),
        ({"hand": strong, "level": 2, "exchange_status": "TRIBUTE"}, "exchange_active"),
        ({"hand": (*strong[:26], 0xFF), "level": 2}, "invalid_hand_card"),
        ({"hand": (*strong[:26], -1), "level": 2}, "invalid_hand_card"),
        ({"hand": (*strong[:26], (2 << 8) | 0x11), "level": 2}, "invalid_hand_card"),
        ({"hand": (*strong[:26], True), "level": 2}, "invalid_hand_card"),
        ({"hand": strong, "level": 2, "threshold": float("nan")}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "threshold": True}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "threshold": False}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "control_guard_threshold": float("inf")}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "control_guard_threshold": True}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "control_guard_min_bombs": None}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "control_guard_min_bombs": True}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "control_guard_min_bombs": -1}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "control_guard_min_control": None}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "control_guard_min_control": 1.5}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "allow_4x": True, "threshold_4x": float("nan")}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "allow_4x": True, "threshold_4x": True}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "allow_4x": True, "min_bombs_4x": None}, "invalid_threshold"),
        ({"hand": strong, "level": 2, "allow_4x": True, "min_control_4x": -1}, "invalid_threshold"),
    ]
    for kwargs, expected_reason in cases:
        res = evaluate_phase05_double(mode="selective_2x", **kwargs)  # type: ignore[arg-type]
        assert res.action == "no_double", f"failed on {kwargs}"
        assert res.decision == "fallback_no_double", f"failed on {kwargs}"
        assert res.reason == expected_reason, f"got {res.reason!r}, expected {expected_reason!r}"
        assert res.would_double is False and res.multiplier == 1


def test_allow_4x_disabled_by_default_and_gated_opt_in() -> None:
    """4x Super-Double MUST stay disabled by default even on monster 11.25-score hands."""
    assert DEFAULT_ALLOW_4X is False
    assert DEFAULT_4X_THRESHOLD == 9.00

    monster = _hand_monster_1090(level=2)
    f = extract_opening_hand_features(monster, 2)
    assert f.score == pytest.approx(11.25)
    assert f.four_kings == 1 and f.n_bombs == 2 and f.n_joker == 4 and f.n_control == 6

    # Default call: MUST cap at double_2x
    d_def = evaluate_phase05_double(monster, 2, mode="selective_2x")
    assert d_def.action == "double_2x" and d_def.decision == "double_2x" and d_def.multiplier == 2

    # Non-bool truthy value fails safe to 2x (strict `allow_4x is True` check)
    d_truthy = evaluate_phase05_double(monster, 2, mode="selective_2x", allow_4x=1)  # type: ignore[arg-type]
    assert d_truthy.action == "double_2x" and d_truthy.multiplier == 2

    # Explicit opt-in allow_4x=True triggers double_4x on monster hand
    d_4x = evaluate_phase05_double(monster, 2, mode="selective_2x", allow_4x=True)
    assert d_4x.action == "double_4x" and d_4x.decision == "double_4x" and d_4x.multiplier == 4
    assert d_4x.would_double is True and d_4x.reason.startswith("4x:score>=9.00")

    # Dry-run with allow_4x=True does not click 4x live
    d_4x_dry = evaluate_phase05_double(monster, 2, mode="selective_2x_dry_run", allow_4x=True)
    assert d_4x_dry.action == "no_double" and d_4x_dry.decision == "dry_run_would_double_4x"
    assert d_4x_dry.would_double is True and d_4x_dry.multiplier == 1

    # Hand with score=7.10 (< 9.00) stays double_2x even when allow_4x=True
    d_710 = evaluate_phase05_double(_hand_710_low_control(level=2), 2, mode="selective_2x", allow_4x=True)
    assert d_710.action == "double_2x" and d_710.multiplier == 2


def test_bt89_solvency_conserving_counterfactual_payoffs() -> None:
    """Verify zero phantom beans from bankrupt opponents on game-0056, game-0046, and game-0017."""
    from DanKS_v4.doubling.calibrate_phase05 import counterfactual_bt89_payoff

    # game-0056: won at d_self=2, theo=48000, real=38350 (opponent solvency ceiling=38350).
    g56 = {
        "won": 1, "stake": 4000, "gm": 4, "d_self": 2, "d_opp_avg": 1.5,
        "theo_beans": 48000, "real_beans": 38350, "cap_ratio": 38350 / 48000,
    }
    assert counterfactual_bt89_payoff(g56, 1) == pytest.approx(24000.0)
    assert counterfactual_bt89_payoff(g56, 2) == pytest.approx(38350.0)
    assert counterfactual_bt89_payoff(g56, 2) - counterfactual_bt89_payoff(g56, 1) == pytest.approx(14350.0)

    # game-0046: won at d_self=1, real=0 (cap_ratio=0.0) -> 0 at both d=1 and d=2!
    g46 = {
        "won": 1, "stake": 4000, "gm": 2, "d_self": 1, "d_opp_avg": 1.0,
        "theo_beans": 8000, "real_beans": 0, "cap_ratio": 0.0,
    }
    assert counterfactual_bt89_payoff(g46, 1) == pytest.approx(0.0)
    assert counterfactual_bt89_payoff(g46, 2) == pytest.approx(0.0)

    # game-0017: won at d_self=1, opponent already capped at 22850 -> d=2 MUST stay 22850!
    g17 = {
        "won": 1, "stake": 4000, "gm": 4, "d_self": 1, "d_opp_avg": 1.5,
        "theo_beans": 24000, "real_beans": 22850, "cap_ratio": 22850 / 24000,
    }
    assert counterfactual_bt89_payoff(g17, 1) == pytest.approx(22850.0)
    assert counterfactual_bt89_payoff(g17, 2) == pytest.approx(22850.0)

    # Uncapped win at d_self=1 -> counterfactual d=2 applies conservative win_cap=0.93 total-2x cap.
    g_uncapped = {
        "won": 1, "stake": 4000, "gm": 2, "d_self": 1, "d_opp_avg": 1.0,
        "theo_beans": 8000, "real_beans": 8000, "cap_ratio": 1.0,
    }
    assert counterfactual_bt89_payoff(g_uncapped, 1) == pytest.approx(8000.0)
    assert counterfactual_bt89_payoff(g_uncapped, 2, win_cap=0.93) == pytest.approx(16000.0 * 0.93)


def test_real_dataset_r6_consistency_and_calibration_artifact() -> None:
    """Verify calibration JSON integrity, solvency audit, HT & Cov-adj sim tables, and R6 trigger parity."""
    assert CALIBRATION_JSON.is_file()
    cal = json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))
    emp = cal["empirical"]
    sim = cal["stratified_simulation"]
    assert emp["dataset_meta"]["total_seats"] == 1652
    assert emp["dataset_meta"]["unique_4seat_games"] == 413
    assert emp["rake_sensitivity_4k_320g"]["max_marginal_ev_diff_across_rakes"] == 0.0
    assert emp["rake_sensitivity_4k_320g"]["fixed_rake_affects_doubling_threshold"] is False
    # Solvency audit checks
    g56 = emp["bt89_solvency_audit"]["danks-v3-newretv3-hco-u000050:game-0056"]
    assert g56["cf_d1"] == 24000.0 and g56["cf_d2"] == 38350.0 and g56["cf_marginal_d2_minus_d1"] == 14350.0
    g46 = emp["bt89_solvency_audit"]["danks-v3-newretv3-hco-u000050:game-0046"]
    assert g46["cf_d1"] == 0.0 and g46["cf_d2"] == 0.0
    assert emp["backtest_320_and_89"]["R0_cur_7.30"]["bt89_delta_vs_actual"] == 0.0
    # Artifact-backed boundary slices & dual-haircut 4x table
    assert "[6.0, 6.8) & ctrl<=1" in emp["empirical_boundary_slices"]
    assert "total4x_cap85_breakeven_4k" in emp["fourx_breakeven_empirical"]["str >= 9.0"]
    # Simulation HT-reweighted & Cov-adjusted fields
    assert sim is not None and sim["sim_meta"]["total_games"] == 1750
    for b_stats in emp["empirical_bins"].values():
        assert b_stats["d_opp_win_minus_loss"] < 0.0
    for key in ("b1_and_ctrl2_vs_complement", "ctrl2_vs_ctrl_le1", "wild_ge1_vs_wild_0"):
        lt = sim["mid_zone_lift_tests"][key]
        assert "ht_population_reweighted" in lt and "unweighted" in lt
        assert "strat_perm_p_two_sided" in lt["ht_population_reweighted"]
        assert "wr_z_p_two_sided" in lt["ht_population_reweighted"]
    r6_sim = sim["population_weighted_rules"]["R6_7.0_or_6.0+b1+ctrl2"]
    assert "est_marg_gain_cov_adj_100g_4k" in r6_sim
    assert r6_sim["cov_bias_removed_100g_4k"] < 0.0
    assert "total4x_cap85_eff_marg77_cov_adj_4k" in sim["fourx_breakeven_sim"]["str >= 9.0"]

    if PHASE05_REAL_DATA.is_file():
        rows = json.loads(PHASE05_REAL_DATA.read_text(encoding="utf-8"))
        assert len(rows) == 1652
        n_r6 = sum(
            1
            for r in rows
            if r["str"] >= DEFAULT_DOUBLE_THRESHOLD
            or (
                r["str"] >= CONTROL_GUARD_SCORE_THRESHOLD
                and r["n_bombs"] >= CONTROL_GUARD_MIN_BOMBS
                and (r["n_wild"] + r["n_joker"]) >= CONTROL_GUARD_MIN_CONTROL
            )
        )
        assert n_r6 == emp["cv_rules_win93"]["R6_7.0_or_6.0+b1+ctrl2"]["n_doubled"]


def test_policy_latency_is_sub_millisecond() -> None:
    """Policy evaluation must stay well below 0.5 ms/hand on CPU."""
    hand = _hand_690_b1_ctrl2(level=2)
    t0 = time.perf_counter()
    for _ in range(500):
        res = evaluate_phase05_double(hand, 2, mode="selective_2x")
        assert res.action == "double_2x"
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 500.0
    assert math.isfinite(avg_ms) and avg_ms < 0.5, f"expected <0.5ms/hand, got {avg_ms:.3f}ms"
