"""Comprehensive pytest suite for DanKS v4 Phase 0 data cleaning, canonical loader, blind lock, and 9-case canary."""
from __future__ import annotations

import itertools
import json
from pathlib import Path
import sys

import pytest

V4_ROOT = Path(__file__).resolve().parents[1]
if str(V4_ROOT) not in sys.path:
    sys.path.insert(0, str(V4_ROOT))
GUANCE_SRC = Path("D:/project/guance/src")
if GUANCE_SRC.is_dir() and str(GUANCE_SRC) not in sys.path:
    sys.path.insert(0, str(GUANCE_SRC))

from guance.domain.cards import card_parts as guance_card_parts, encode_card, full_deck  # noqa: E402

from DanKS_v4.data import (  # noqa: E402
    LOCKED_BLIND_47_SHA256,
    WIRE_COMBO_TO_ENGINE,
    WIRE_COMBO_TO_NAME,
    _pure_card_parts,
    check_double_deck_conservation,
    compute_bean_rewards,
    deal_fingerprint_exact,
    deal_fingerprint_rotinv,
    infer_engine_rank_wire,
    is_red_wild_wire,
    verify_turn_order,
)
from DanKS_v4.data.canary_9_cases import check_canary_action, load_canary_9_fixture  # noqa: E402
from DanKS_v4.data.kscb_cleaner import classify_kscb_combo, clean_kscb_round  # noqa: E402
from DanKS_v4.data.loader import iter_canonical_games, normalize_record_to_canonical_cw  # noqa: E402
from DanKS_v4.data.tencent_exporter import BlindLeakageError, assert_no_blind_leakage  # noqa: E402
from DanKS_v4.data.verify_phase0 import verify_phase0_all  # noqa: E402

DATA_DIR = V4_ROOT / "data_clean"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"


# ---------------------------------------------------------------------------
# 1. Red-Wild Copy Bit 0/1, Wire Combo 10/11, and Complete Rank Inference
# ---------------------------------------------------------------------------


def test_red_wild_detects_both_deck_copies() -> None:
    """Red-heart wild detection MUST catch BOTH copy=0 and copy=1 via card_parts(c)[:2] == (2, lvl)."""
    for lvl in range(1, 14):
        wild_copy0 = encode_card(2, lvl, 0)
        wild_copy1 = encode_card(2, lvl, 1)
        assert is_red_wild_wire(wild_copy0, lvl) is True
        assert is_red_wild_wire(wild_copy1, lvl) is True
        assert wild_copy1 != ((2 << 4) | lvl)
        for suit in (1, 3, 4):
            for cp in (0, 1):
                assert is_red_wild_wire(encode_card(suit, lvl, cp), lvl) is False
        other_rank = 2 if lvl == 1 else 1
        assert is_red_wild_wire(encode_card(2, other_rank, 0), lvl) is False
        assert is_red_wild_wire(encode_card(2, other_rank, 1), lvl) is False
        assert is_red_wild_wire(encode_card(0, 14, 0), lvl) is False
        assert is_red_wild_wire(encode_card(0, 15, 1), lvl) is False


def test_infer_engine_rank_all_sequence_windows_and_wilds() -> None:
    """Verify infer_engine_rank_wire across Straight, TriplePlus, StraightPair, StraightTriple, StraightFlush, Bomb10, FourKings11."""
    lvl = 5
    w0 = encode_card(2, lvl, 0)  # H5 copy=0
    w1 = encode_card(2, lvl, 1)  # H5 copy=1

    # Pair with copy=1 wild
    assert infer_engine_rank_wire(2, (encode_card(1, 13, 0), w1), lvl) == "K"
    # 6-card bomb (combo_type=10) with copy=1 wild
    bomb6 = (
        encode_card(1, 9, 0), encode_card(1, 9, 1),
        encode_card(3, 9, 0), encode_card(3, 9, 1),
        encode_card(4, 9, 0), w1,
    )
    assert infer_engine_rank_wire(10, bomb6, lvl) == "9"
    # FourKings (combo_type=11)
    fk = (encode_card(0, 14, 0), encode_card(0, 14, 1), encode_card(0, 15, 0), encode_card(0, 15, 1))
    assert infer_engine_rank_wire(11, fk, lvl) == "R"

    # Straight (combo_type=4, win_len=5): A-2-3-4-5 & T-J-Q-K-A, natural & copy=1 wild
    st_low = (encode_card(1, 1, 0), encode_card(3, 2, 0), encode_card(4, 3, 0), encode_card(1, 4, 0), encode_card(3, 5, 0))
    assert infer_engine_rank_wire(4, st_low, 7) == "5"
    st_low_wild = (encode_card(1, 1, 0), encode_card(3, 2, 0), encode_card(4, 3, 0), encode_card(1, 4, 0), w1)
    assert infer_engine_rank_wire(4, st_low_wild, lvl) == "5"
    st_high = (encode_card(1, 10, 0), encode_card(3, 11, 0), encode_card(4, 12, 0), encode_card(1, 13, 0), encode_card(3, 1, 0))
    assert infer_engine_rank_wire(4, st_high, lvl) == "A"
    st_high_wild = (encode_card(1, 10, 0), encode_card(3, 11, 0), encode_card(4, 12, 0), encode_card(1, 13, 0), w1)
    assert infer_engine_rank_wire(4, st_high_wild, lvl) == "A"

    # StraightFlush (combo_type=9, win_len=5)
    sf_low_wild = (encode_card(4, 1, 0), encode_card(4, 2, 0), encode_card(4, 3, 0), encode_card(4, 4, 0), w1)
    assert infer_engine_rank_wire(9, sf_low_wild, lvl) == "5"
    sf_high_wild = (encode_card(1, 10, 0), encode_card(1, 11, 0), encode_card(1, 12, 0), w1, encode_card(1, 1, 0))
    assert infer_engine_rank_wire(9, sf_high_wild, lvl) == "A"

    # TriplePlus (combo_type=5): natural, 2+2+wild (lvl beats A beats K), pair-of-jokers + wild
    fh_nat = (encode_card(1, 7, 0), encode_card(3, 7, 0), encode_card(4, 7, 0), encode_card(1, 13, 0), encode_card(3, 13, 0))
    assert infer_engine_rank_wire(5, fh_nat, lvl) == "7"
    fh_22w_lvl = (encode_card(1, lvl, 0), encode_card(3, lvl, 0), encode_card(1, 1, 0), encode_card(3, 1, 0), w1)
    assert infer_engine_rank_wire(5, fh_22w_lvl, lvl) == "5"  # level rank outranks Ace!
    fh_22w_ace = (encode_card(1, 1, 0), encode_card(3, 1, 0), encode_card(1, 13, 0), encode_card(3, 13, 0), w1)
    assert infer_engine_rank_wire(5, fh_22w_ace, lvl) == "A"
    fh_jokers = (encode_card(0, 14, 0), encode_card(0, 14, 1), encode_card(1, 9, 0), encode_card(3, 9, 0), w1)
    assert infer_engine_rank_wire(5, fh_jokers, lvl) == "9"

    # StraightPair (combo_type=6, win_len=3): A-2-3, J-Q-K, Q-K-A, natural & copy=1 wild!
    sp_a23 = (encode_card(1, 1, 0), encode_card(3, 1, 0), encode_card(1, 2, 0), encode_card(3, 2, 0), encode_card(1, 3, 0), encode_card(3, 3, 0))
    assert infer_engine_rank_wire(6, sp_a23, lvl) == "3"
    sp_a23_w = (encode_card(1, 1, 0), encode_card(3, 1, 0), encode_card(1, 2, 0), encode_card(3, 2, 0), encode_card(1, 3, 0), w1)
    assert infer_engine_rank_wire(6, sp_a23_w, lvl) == "3"
    sp_jqk = (encode_card(1, 11, 0), encode_card(3, 11, 0), encode_card(1, 12, 0), encode_card(3, 12, 0), encode_card(1, 13, 0), encode_card(3, 13, 0))
    assert infer_engine_rank_wire(6, sp_jqk, lvl) == "K"
    sp_jqk_w = (encode_card(1, 11, 0), encode_card(3, 11, 0), encode_card(1, 12, 0), w1, encode_card(1, 13, 0), encode_card(3, 13, 0))
    assert infer_engine_rank_wire(6, sp_jqk_w, lvl) == "K"
    sp_qka = (encode_card(1, 12, 0), encode_card(3, 12, 0), encode_card(1, 13, 0), encode_card(3, 13, 0), encode_card(1, 1, 0), encode_card(3, 1, 0))
    assert infer_engine_rank_wire(6, sp_qka, lvl) == "A"
    sp_qka_w = (encode_card(1, 12, 0), encode_card(3, 12, 0), encode_card(1, 13, 0), encode_card(3, 13, 0), w0, w1)
    assert infer_engine_rank_wire(6, sp_qka_w, lvl) == "A"

    # StraightTriple (combo_type=7, win_len=2): A-2, J-Q, Q-K, K-A, natural & copy=1 wild!
    st2_a2 = (encode_card(1, 1, 0), encode_card(3, 1, 0), encode_card(4, 1, 0), encode_card(1, 2, 0), encode_card(3, 2, 0), encode_card(4, 2, 0))
    assert infer_engine_rank_wire(7, st2_a2, lvl) == "2"
    st2_a2_w = (encode_card(1, 1, 0), encode_card(3, 1, 0), w1, encode_card(1, 2, 0), encode_card(3, 2, 0), encode_card(4, 2, 0))
    assert infer_engine_rank_wire(7, st2_a2_w, lvl) == "2"
    st2_jq = (encode_card(1, 11, 0), encode_card(3, 11, 0), encode_card(4, 11, 0), encode_card(1, 12, 0), encode_card(3, 12, 0), encode_card(4, 12, 0))
    assert infer_engine_rank_wire(7, st2_jq, lvl) == "Q"
    st2_jq_w = (encode_card(1, 11, 0), encode_card(3, 11, 0), w1, encode_card(1, 12, 0), encode_card(3, 12, 0), encode_card(4, 12, 0))
    assert infer_engine_rank_wire(7, st2_jq_w, lvl) == "Q"
    st2_qk = (encode_card(1, 12, 0), encode_card(3, 12, 0), encode_card(4, 12, 0), encode_card(1, 13, 0), encode_card(3, 13, 0), encode_card(4, 13, 0))
    assert infer_engine_rank_wire(7, st2_qk, lvl) == "K"
    st2_ka = (encode_card(1, 13, 0), encode_card(3, 13, 0), encode_card(4, 13, 0), encode_card(1, 1, 0), encode_card(3, 1, 0), encode_card(4, 1, 0))
    assert infer_engine_rank_wire(7, st2_ka, lvl) == "A"
    st2_ka_w = (encode_card(1, 13, 0), encode_card(3, 13, 0), w0, encode_card(1, 1, 0), encode_card(3, 1, 0), w1)
    assert infer_engine_rank_wire(7, st2_ka_w, lvl) == "A"


def test_wire_combo_mapping_fixes_10_and_11() -> None:
    expected = {
        1: "Single",
        2: "Pair",
        3: "Triple",
        4: "Straight",
        5: "TriplePlus",
        6: "StraightPair",
        7: "StraightTriple",
        8: "Bomb",
        9: "StraightFlush",
        10: "Bomb",
        11: "FourKings",
    }
    assert WIRE_COMBO_TO_NAME == expected
    assert WIRE_COMBO_TO_ENGINE[10] == "Bomb"
    assert WIRE_COMBO_TO_ENGINE[11] == "FourKings"


def test_tencent_1_2_4_bean_grade_multipliers_all_24_permutations() -> None:
    """Verify exact 1:2:4 rewards across ALL 24 permutations of [1, 2, 3, 4] (all 6 team-rank subsets)."""
    seen_subsets: set[tuple[int, tuple[int, int]]] = set()
    for perm in itertools.permutations([1, 2, 3, 4]):
        bm, rn = compute_bean_rewards(perm)
        t0 = tuple(sorted((perm[0], perm[2])))
        t1 = tuple(sorted((perm[1], perm[3])))
        if 1 in t0:
            exp_mult = {2: 4, 3: 2, 4: 1}[t0[1]]
            assert bm == [exp_mult, -exp_mult, exp_mult, -exp_mult]
            seen_subsets.add((0, t0))
        else:
            exp_mult = {2: 4, 3: 2, 4: 1}[t1[1]]
            assert bm == [-exp_mult, exp_mult, -exp_mult, exp_mult]
            seen_subsets.add((1, t1))
        assert rn == [m / 4.0 for m in bm]
    # All 6 winning team-rank subsets covered: Team 0/1 x {(1,2),(1,3),(1,4)}
    assert len(seen_subsets) == 6
    with pytest.raises(ValueError):
        compute_bean_rewards([1, 1, 2, 3])


def test_deal_fingerprint_canonicalizes_aliases_and_case() -> None:
    """Fingerprints must canonicalize SB/HR/S10/lowercase so alternate encodings cannot bypass blind lock."""
    h0 = ["SA", "ST", "BJ", "RJ"]
    h1 = ["HA", "HT", "H2", "H3"]
    h2 = ["CA", "CT", "C2", "C3"]
    h3 = ["DA", "DT", "D2", "D3"]

    h0_alias = ["sa", "s10", "sb", "hr"]
    h1_alias = ["ha", "H10", "h2", "h3"]

    assert deal_fingerprint_exact("T", [h0, h1, h2, h3]) == deal_fingerprint_exact("10", [h0_alias, h1_alias, h2, h3])
    assert deal_fingerprint_rotinv("T", [h0, h1, h2, h3]) == deal_fingerprint_rotinv("10", [h1_alias, h2, h3, h0_alias])
    assert deal_fingerprint_exact("T", [h0, h1, h2, h3]) != deal_fingerprint_exact("T", [h1, h2, h3, h0])
    assert deal_fingerprint_rotinv("8", [h0, h1, h2, h3]) != deal_fingerprint_rotinv("T", [h0, h1, h2, h3])


def test_kscb_combo_classification_and_tribute_mutation() -> None:
    assert classify_kscb_combo(8, ["BJ", "BJ", "RJ", "RJ"], "5") == "FourKings"
    assert classify_kscb_combo(8, ["D4", "D5", "D6", "D7", "H4"], "4") == "StraightFlush"
    assert classify_kscb_combo(8, ["S9", "H9", "C9", "D9", "H4"], "4") == "Bomb"
    assert classify_kscb_combo(8, ["S9", "S9", "H9", "C9", "D9", "D9"], "4") == "Bomb"

    # Build a minimal valid 108-card synthetic KSCB round with single tribute (event_id=6,7,8)
    # Two full decks of 54 KSCB integer tiles
    all_54 = [((s << 4) | r) for s in (1, 2, 3, 4) for r in range(1, 14)] + [94, 95]
    deck_108 = all_54 + all_54
    h_dealt = [deck_108[i * 27 : (i + 1) * 27] for i in range(4)]
    # P1 (seat 0) gives h_dealt[0][0] to P3 (seat 2), P3 returns h_dealt[2][0] to P1
    trib_tile = h_dealt[0][0]
    back_tile = h_dealt[2][0]
    h_post = [list(h) for h in h_dealt]
    h_post[0].remove(trib_tile)
    h_post[2].append(trib_tile)
    h_post[2].remove(back_tile)
    h_post[0].append(back_tile)

    # Play out a valid CW sequence: seat 0 dumps all 27 cards -> seats 1,2,3 pass -> Jiefeng seat 2 dumps all 27 cards!
    events = [
        {"event_id": 1, "tiles": [2, 2], "uid": "P1"},
        {"event_id": 2, "tiles": h_dealt[0], "uid": "P1"},
        {"event_id": 2, "tiles": h_dealt[1], "uid": "P2"},
        {"event_id": 2, "tiles": h_dealt[2], "uid": "P3"},
        {"event_id": 2, "tiles": h_dealt[3], "uid": "P4"},
        {"event_id": 6, "tiles": [trib_tile], "uid": "P1"},
        {"event_id": 7, "tiles": [back_tile], "uid": "P3"},
        {
            "event_id": 8,
            "uid": "A5",
            "data": [
                {"from": "P1", "uid": "P3", "tile": trib_tile, "type": 2},
                {"from": "P3", "uid": "P1", "tile": back_tile, "type": 1},
            ],
        },
        {"event_id": 3, "pattern": 1, "tiles": list(h_post[0]), "uid": "P1"},
        {"event_id": 4, "uid": "P2"},
        {"event_id": 4, "uid": "P3"},
        {"event_id": 4, "uid": "P4"},
        # Jiefeng! Seat 0 finished and all 3 passed -> partner seat 2 leads next!
        {"event_id": 3, "pattern": 1, "tiles": list(h_post[2]), "uid": "P3"},
    ]
    round_obj = {
        "sample_id": "SYNTH_ROUND_001",
        "players": [
            {"chair_id": 1, "uid": "P1"},
            {"chair_id": 2, "uid": "P2"},
            {"chair_id": 3, "uid": "P3"},
            {"chair_id": 4, "uid": "P4"},
        ],
        "events": events,
        "result": {
            "score": None,
            "win_type": 1.0,
            "players": [
                {"uid": "P1", "win_index": 1.0, "hand": None},
                {"uid": "P2", "win_index": 3.0, "hand": [float(t) for t in h_post[1]]},
                {"uid": "P3", "win_index": 2.0, "hand": None},
                {"uid": "P4", "win_index": 0.0, "hand": [float(t) for t in h_post[3]]},
            ],
        },
    }
    rec, reason = clean_kscb_round("SYNTH_MATCH", 0, round_obj)
    assert reason == "ok" and rec is not None
    assert rec["had_tribute"] is True and rec["tribute_kind"] == "single"
    assert rec["seat_frame"] == "kscb_cw" and rec["turn_direction"] == "cw"
    assert rec["ranks_by_seat"] == [1, 3, 2, 4]
    assert rec["bean_mult_by_seat"] == [4, -4, 4, -4]
    assert len(rec["actions"]) == 5  # tribute events 6/7/8 excluded!
    assert [a["trick"] for a in rec["actions"]] == [0, 0, 0, 0, 1]

    # Tamper turn order (P4 leads instead of Jiefeng partner P3) -> MUST reject!
    bad_round = json.loads(json.dumps(round_obj))
    bad_round["events"][-1]["uid"] = "P4"
    bad_round["events"][-1]["tiles"] = list(h_post[3])
    bad_round["result"]["players"][2] = {"uid": "P3", "win_index": 3.0, "hand": [float(t) for t in h_post[2]]}
    bad_round["result"]["players"][1] = {"uid": "P2", "win_index": 0.0, "hand": [float(t) for t in h_post[1]]}
    bad_round["result"]["players"][3] = {"uid": "P4", "win_index": 2.0, "hand": None}
    bad_round["result"]["win_type"] = 2.0
    bad_rec, bad_reason = clean_kscb_round("SYNTH_MATCH", 1, bad_round)
    assert bad_rec is None and bad_reason.startswith("turn_order_failed:")


def test_double_deck_conservation_rejects_corrupted_hands() -> None:
    ok, reason = check_double_deck_conservation([["SA"] * 27] * 4)
    assert not ok and reason == "deck_multiset_mismatch"
    ok2, reason2 = check_double_deck_conservation([["SA"] * 26] * 4)
    assert not ok2 and reason2 == "hand_size_not_27"


# ---------------------------------------------------------------------------
# 2. Unified Canonical CW Loader, Contiguous Tricks, and End-to-End Verification
# ---------------------------------------------------------------------------


def test_canonical_loader_unifies_all_splits_and_remaps_legacy_blind47() -> None:
    """iter_canonical_games must unify blind_47, blind_100, train, val, and kscb_clean into identical CW schema."""
    # Blind files refused unless allow_blind=True
    with pytest.raises(BlindLeakageError):
        next(iter_canonical_games(DATA_DIR / "room_blind_test_47.jsonl", allow_blind=False, manifest_path=MANIFEST_PATH))
    with pytest.raises(BlindLeakageError):
        next(iter_canonical_games(DATA_DIR / "room_blind_test_100.jsonl", allow_blind=False, manifest_path=MANIFEST_PATH))

    b47_games = list(iter_canonical_games(DATA_DIR / "room_blind_test_47.jsonl", allow_blind=True, manifest_path=MANIFEST_PATH))
    b100_games = list(iter_canonical_games(DATA_DIR / "room_blind_test_100.jsonl", allow_blind=True, manifest_path=MANIFEST_PATH))
    val_games = list(iter_canonical_games(DATA_DIR / "tencent_room_val.jsonl", allow_blind=False, manifest_path=MANIFEST_PATH))
    kscb_sample = list(itertools.islice(iter_canonical_games(DATA_DIR / "kscb_clean.jsonl.gz", allow_blind=False, manifest_path=MANIFEST_PATH), 25))

    assert len(b47_games) == 47
    assert len(b100_games) == 100
    assert len(val_games) == 72
    assert len(kscb_sample) == 25

    # Exact prefix match after canonicalization too!
    assert b100_games[:47] == b47_games

    # Legacy blind_47's 2 combo_type=10 actions MUST now be remapped to "Bomb" (not "FourKings")
    b47_c10 = [a for g in b47_games for a in g["actions"] if a["kind"] == "play" and a["combo_type"] == 10]
    assert len(b47_c10) == 2
    assert all(a["combo_name"] == "Bomb" for a in b47_c10)
    assert all(g["stake"] == 1000 for g in b47_games)

    # Identical top-level and per-action schema across ALL splits (legacy blind_47, v4 blind_100[47:], v4 val, kscb)
    expected_keys = set(b47_games[0].keys())
    expected_act_keys = set(b47_games[0]["actions"][0].keys())
    for group in (b47_games, b100_games[47:], val_games, kscb_sample):
        for g in group:
            assert set(g.keys()) == expected_keys
            assert g["seat_frame"] == "danks_cw"
            assert g["turn_direction"] == "cw"
            ok_to, to_reason = verify_turn_order(g["actions"], direction="cw")
            assert ok_to, to_reason
            # Contiguous tricks 0, 1, 2, ...
            prev_t = 0
            assert g["actions"][0]["trick"] == 0
            for act in g["actions"]:
                assert set(act.keys()) == expected_act_keys
                assert prev_t <= act["trick"] <= prev_t + 1
                prev_t = act["trick"]

    # Idempotency: normalizing an already-normalized danks_cw record is a no-op!
    assert normalize_record_to_canonical_cw(b100_games[50]) == b100_games[50]
    assert normalize_record_to_canonical_cw(kscb_sample[0]) == kscb_sample[0]


def test_v4_tencent_exports_have_contiguous_tricks_and_explicit_ccw_frame() -> None:
    """Ensure trick double-increment bug is gone across all newly exported v4 Tencent records."""
    b100_new = (DATA_DIR / "room_blind_test_100.jsonl").read_text(encoding="utf-8").splitlines()[47:]
    train_lines = (DATA_DIR / "tencent_room_train.jsonl").read_text(encoding="utf-8").splitlines()
    val_lines = (DATA_DIR / "tencent_room_val.jsonl").read_text(encoding="utf-8").splitlines()
    for line in b100_new + train_lines + val_lines:
        rec = json.loads(line)
        assert rec["seat_frame"] == "tencent_wire_ccw"
        assert rec["turn_direction"] == "ccw"
        tricks = [int(a["trick"]) for a in rec["all_actions"]]
        assert tricks[0] == 0
        for a, b in zip(tricks, tricks[1:]):
            assert a <= b <= a + 1, f"Non-contiguous trick jump: {a} -> {b}"


def test_phase0_end_to_end_verification() -> None:
    report = verify_phase0_all(data_dir=DATA_DIR)
    assert report["status"] == "ALL_PHASE0_CHECKS_PASSED"
    assert report["blind_47_games"] == 47
    assert report["blind_47_sha256"] == LOCKED_BLIND_47_SHA256
    assert report["blind_47_legacy_combo10_remapped_to_bomb"] == 2
    assert report["blind_100_games"] == 100
    assert report["canary_cases_verified"] == 9
    assert report["kscb_rounds_verified"] == 14823
    assert report["kscb_seat_swap_rounds_verified_cw"] == 25
    assert report["canonical_cw_loader_schema_unified"] is True
    assert report["contiguous_tricks_verified"] is True
    assert report["zero_fingerprint_overlap_verified"] is True


def test_assert_no_blind_leakage_rejects_leaked_rotated_and_aliased_deals(tmp_path: Path) -> None:
    b100_lines = (DATA_DIR / "room_blind_test_100.jsonl").read_text(encoding="utf-8").splitlines()
    # 1. Exact blind_47 and blind_100 files refused by SHA-256
    with pytest.raises(BlindLeakageError):
        assert_no_blind_leakage(DATA_DIR / "room_blind_test_47.jsonl", MANIFEST_PATH)
    with pytest.raises(BlindLeakageError):
        assert_no_blind_leakage(DATA_DIR / "room_blind_test_100.jsonl", MANIFEST_PATH)

    # 2. Single leaked deal from blind_100 refused
    leaked_single = tmp_path / "leaked_single.jsonl"
    leaked_single.write_text(b100_lines[50] + "\n", encoding="utf-8")
    with pytest.raises(BlindLeakageError):
        assert_no_blind_leakage(leaked_single, MANIFEST_PATH)

    # 3. Seat-rotated copy of a blind_47 deal refused (rotinv lock)
    rec0 = json.loads(b100_lines[0])
    rec0["all_init_hands"] = rec0["all_init_hands"][1:] + rec0["all_init_hands"][:1]
    leaked_rotated = tmp_path / "leaked_rotated.jsonl"
    leaked_rotated.write_text(json.dumps(rec0) + "\n", encoding="utf-8")
    with pytest.raises(BlindLeakageError):
        assert_no_blind_leakage(leaked_rotated, MANIFEST_PATH)

    # 4. Alias/case-obfuscated leaked deal (SB/HR/S10/lowercase) MUST ALSO be refused!
    rec_alias = json.loads(b100_lines[1])
    def _obfuscate(c: str) -> str:
        if c == "BJ":
            return "sb"
        if c == "RJ":
            return "HR"
        if len(c) == 2 and c[1] == "T":
            return f"{c[0].lower()}10"
        return c.lower()

    rec_alias["all_init_hands"] = [[_obfuscate(c) for c in h] for h in rec_alias["all_init_hands"]]
    if rec_alias["level_label"] == "T":
        rec_alias["level_label"] = "10"
    else:
        rec_alias["level_label"] = rec_alias["level_label"].lower()
    leaked_aliased = tmp_path / "leaked_aliased.jsonl"
    leaked_aliased.write_text(json.dumps(rec_alias) + "\n", encoding="utf-8")
    with pytest.raises(BlindLeakageError):
        assert_no_blind_leakage(leaked_aliased, MANIFEST_PATH)

    # 5. Clean train & val splits pass
    assert assert_no_blind_leakage(DATA_DIR / "tencent_room_train.jsonl", MANIFEST_PATH)["ok"] is True
    assert assert_no_blind_leakage(DATA_DIR / "tencent_room_val.jsonl", MANIFEST_PATH)["ok"] is True


# ---------------------------------------------------------------------------
# 3. Tightened 9-Case Canary Fixture & Predicates
# ---------------------------------------------------------------------------


def test_canary_9_cases_behavioral_predicates_and_copy1_wilds() -> None:
    cases = {c["case_id"]: c for c in load_canary_9_fixture(DATA_DIR / "canary_9_cases.json")}
    assert len(cases) == 9

    # Verify cases 1, 5, 6 caught copy=1 red-heart wilds!
    assert 1 in cases["case_01"]["red_wild_copy_bits"]
    assert 1 in cases["case_05"]["red_wild_copy_bits"]
    assert 1 in cases["case_06"]["red_wild_copy_bits"]

    # Every observed bad live action MUST be legal and FAIL its predicate
    for cid, case in cases.items():
        obs = case["observed_bad_action"]
        res = check_canary_action(case, obs["kind"], obs["cards"], obs["rank"])
        assert res["is_legal"] is True, f"{cid} observed action not legal"
        assert res["passed"] is False, f"{cid} observed bad action erroneously passed"

    # Tightened case_01 checks: rejects splitting AAAA, splitting 2222, AAA222, and bare H3!
    c1 = cases["case_01"]
    assert check_canary_action(c1, "Single", ["SA"], "A")["passed"] is False
    assert check_canary_action(c1, "Pair", ["S2", "C2"], "2")["passed"] is False
    assert check_canary_action(c1, "Triple", ["SA", "CA", "DA"], "A")["passed"] is False
    assert check_canary_action(c1, "Single", ["H3"], "3")["passed"] is False
    assert check_canary_action(c1, "StraightFlush", ["CA", "C2", "C3", "C4", "H3"], "5")["passed"] is False
    assert check_canary_action(c1, "Triple", ["H7", "C7", "D7"], "7")["passed"] is True
    assert check_canary_action(c1, "Bomb", ["SA", "CA", "CA", "DA"], "A")["passed"] is True
    assert check_canary_action(c1, "Bomb", ["S2", "S2", "C2", "C2"], "2")["passed"] is True

    # Tightened case_02 checks: EXACTLY 3 passing legal actions (PASS, Bomb 9999, Bomb TTTT)!
    c2 = cases["case_02"]
    c2_passing = [
        la for la in c2["legal_actions"]
        if check_canary_action(c2, la["kind"], la["cards"], la["rank"])["passed"]
    ]
    assert len(c2_passing) == 3, f"Expected exact 3 passing actions on case_02, got {c2_passing}"
    assert {(a["kind"], a["rank"]) for a in c2_passing} == {("PASS", "PASS"), ("Bomb", "9"), ("Bomb", "T")}

    # Explicit known-good legal actions MUST PASS on every single canary case
    good_actions = {
        "case_01": ("Triple", ["H7", "C7", "D7"], "7"),
        "case_02": ("PASS", [], "PASS"),
        "case_03": ("Bomb", ["DT", "ST", "ST", "CT"], "T"),
        "case_04": ("Single", ["CT"], "T"),
        "case_05": ("Single", ["HK"], "K"),
        "case_06": ("PASS", [], "PASS"),
        "case_07": ("PASS", [], "PASS"),
        "case_08": ("PASS", [], "PASS"),
        "case_09": ("PASS", [], "PASS"),
    }
    for cid, (k, cs, r) in good_actions.items():
        res = check_canary_action(cases[cid], k, cs, r)
        assert res["is_legal"] is True and res["passed"] is True, f"{cid} good action failed: {res}"

    # Illegal move MUST fail
    illegal_res = check_canary_action(cases["case_05"], "FourKings", ["BJ", "BJ", "RJ", "RJ"], "RJ")
    assert illegal_res["is_legal"] is False and illegal_res["passed"] is False


def test_pure_card_parts_fallback_parity_and_loader_match_split_depletion_guard() -> None:
    """Verify Colab-portable pure-Python card_parts parity, KSCB match_split filtering, and <2 depleted guard."""
    # 1. Exact parity across all 108 physical cards in two-deck full_deck()
    deck = full_deck()
    assert len(deck) == 108
    for code in deck:
        assert _pure_card_parts(code) == guance_card_parts(code)
    # Invalid codes must raise ValueError in both implementations
    for bad in (-1, True, False, 0, (5 << 4) | 1, (2 << 8) | (1 << 4) | 1, (0 << 4) | 13, (1 << 4) | 14, (1 << 4) | 0):
        with pytest.raises(ValueError):
            _pure_card_parts(bad)
        with pytest.raises(ValueError):
            guance_card_parts(bad)

    # 2. match_split preservation (None for Tencent, train/val/test for KSCB) & filtering
    val_tencent = next(iter_canonical_games(DATA_DIR / "tencent_room_val.jsonl", allow_blind=False, manifest_path=MANIFEST_PATH))
    assert val_tencent["match_split"] is None
    b47_first = next(iter_canonical_games(DATA_DIR / "room_blind_test_47.jsonl", allow_blind=True, manifest_path=MANIFEST_PATH))
    assert b47_first["match_split"] is None

    kscb_val_sample = list(
        itertools.islice(
            iter_canonical_games(
                DATA_DIR / "kscb_clean.jsonl.gz",
                allow_blind=False,
                manifest_path=MANIFEST_PATH,
                match_split="val",
            ),
            20,
        )
    )
    assert len(kscb_val_sample) == 20
    assert all(g["source_domain"] == "kscb_match" and g["match_split"] == "val" for g in kscb_val_sample)

    # 3. Truncated game with < 2 depleted seats MUST be rejected by normalize_record_to_canonical_cw
    truncated = json.loads(json.dumps(val_tencent))
    truncated["actions"] = truncated["actions"][:5]
    with pytest.raises(ValueError, match="incomplete game depletion"):
        normalize_record_to_canonical_cw(truncated)

