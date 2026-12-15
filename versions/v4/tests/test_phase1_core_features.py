"""Comprehensive pytest suite for DanKS v4 Phase 1A: schema, window-level flush-preserving dedup, and NumPy vectorized features."""
from __future__ import annotations

from collections import Counter
import itertools
from pathlib import Path
import random
import sys
import time

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
V4_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(V4_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guandan.engine.moves import Moves  # noqa: E402
from guandan.engine.types import Move  # noqa: E402

from DanKS_v4.core.canonical import (  # noqa: E402
    CanonicalAction,
    _canonical_output_sort_key,
    _parse_raw_legal_action,
    canonical_action_key,
    compute_protected_cards,
    deduplicate_legal_actions,
    infer_action_rank,
    match_human_action_to_canonical,
)
from DanKS_v4.core.features import (  # noqa: E402
    cards_to_count_vec,
    encode_actions_vectorized,
    encode_belief_targets,
    encode_privileged_full_state,
    encode_public_state,
    hands_to_belief_cat_counts,
)
from DanKS_v4.core.schema import (  # noqa: E402
    ACTION_COL_AFTER_CONTROL_CARDS,
    ACTION_COL_AFTER_PAIR_RANKS,
    ACTION_COL_AFTER_SINGLE_RANKS,
    ACTION_COL_AFTER_STRAIGHT_WINDOWS,
    ACTION_COL_AFTER_TRIPLE_RANKS,
    ACTION_COL_BREAKS_ANY_NATURAL_BOMB,
    ACTION_COL_BREAKS_WILD_BOMB_OR_SF,
    ACTION_COL_BROKEN_NATURAL_BOMBS,
    ACTION_COL_DELTA_PAIR_RANKS,
    ACTION_COL_DELTA_SINGLE_RANKS,
    ACTION_COL_DELTA_STRAIGHT_WINDOWS,
    ACTION_COL_DELTA_TRIPLE_RANKS,
    ACTION_COL_FEASIBLE_SF_AFTER,
    ACTION_COL_FEASIBLE_SF_BEFORE,
    ACTION_COL_FK_AFTER,
    ACTION_COL_FK_BEFORE,
    ACTION_COL_IS_FINISHING,
    ACTION_COL_IS_PASS,
    ACTION_COL_MONOTONIC_BEAT_KEY,
    ACTION_COL_NAT4_AFTER,
    ACTION_COL_NAT4_BEFORE,
    ACTION_COL_NAT5P_AFTER,
    ACTION_COL_NAT5P_BEFORE,
    ACTION_COL_NEXT_LE2_PAIR,
    ACTION_COL_NONBOMB_WILD_WASTE,
    ACTION_COL_ONLY_BOMB_RESPONSE,
    ACTION_COL_OPP_EQ1_FREE_SINGLE,
    ACTION_COL_PARTNER_EQ1_FREE_SINGLE,
    ACTION_COL_PARTNER_EQ1_NONPASS,
    ACTION_COL_PARTNER_EQ2_FREE_PAIR,
    ACTION_COL_SPENT_CONTROL_CARDS,
    ACTION_COL_WILD_BOMB4P_AFTER,
    ACTION_COL_WILD_BOMB4P_BEFORE,
    ACTION_DIM,
    ACTION_KINDS,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    BOMB_KINDS,
    CARD_DIM,
    CARD_TIEBREAK_KEY,
    CARD_TO_IDX,
    FLUSH_WINDOW_MAT,
    FLUSH_WINDOW_MAT_BY_LEVEL,
    FULL_STATE_DIM,
    FULL_STATE_OFFSET_PARTNER_MODE,
    FULL_STATE_OFFSET_PUBLIC_SUMMARY,
    HIST_COL_IS_VALID_EVENT,
    HIST_COL_REMAINING_AFTER,
    HIST_COL_WILDS_USED,
    HISTORY_DIM,
    HISTORY_LEN,
    IDX_TO_CARD,
    LEVEL_INV_PERMS,
    LEVEL_PERMS,
    LEVEL_RANK_STRENGTH,
    NATURAL_RANKS,
    SCHEMA_VERSION,
    SEAT_PASS_VOID_DIM,
    SEAT_STAT_DIM,
    STATE_COL_ANY_OPP_EQ1,
    STATE_COL_ANY_OPP_LE2,
    STATE_COL_LAST_TEAM_PLAY_WAS_BOMB,
    STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY,
    STATE_COL_OPP_CONSEC_CONTROLS,
    STATE_COL_PARTNER_LE2,
    STATE_COL_TEAM_CONSEC_PASSES,
    STATE_DIM,
    STATE_OFFSET_CURRENT_RANK,
    STATE_OFFSET_FIRST_FINISHER,
    STATE_OFFSET_MY_HAND_LVL,
    STATE_OFFSET_MY_HAND_NAT,
    STATE_OFFSET_PASS_VOID,
    STATE_OFFSET_SEAT_STATS,
    STATE_OFFSET_UNSEEN_NAT,
    STATE_PUBLIC_SUMMARY_DIM,
    STATE_PUBLIC_SUMMARY_OFFSET,
    card_to_engine,
    kind_to_engine,
    level_to_idx,
    wild_card_idx,
)
from DanKS_v4.data.canary_9_cases import load_canary_9_fixture  # noqa: E402
from DanKS_v4.data.loader import iter_canonical_games  # noqa: E402

DATA_DIR = V4_ROOT / "data_clean"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
TRAIN_JSONL = DATA_DIR / "tencent_room_train.jsonl"
CANARY_JSON = DATA_DIR / "canary_9_cases.json"


# ---------------------------------------------------------------------------
# 1. Schema Constants & Precomputed Coordinate Tables
# ---------------------------------------------------------------------------


def test_schema_dual_coordinates_and_tables() -> None:
    assert SCHEMA_VERSION == "danks_v4_schema_v2"
    assert CARD_DIM == 54
    assert HISTORY_LEN == 64
    assert HISTORY_DIM == 38
    assert STATE_DIM == 582
    assert STATE_PUBLIC_SUMMARY_DIM == 204
    assert ACTION_DIM == 128
    assert FULL_STATE_DIM == 674
    assert SEAT_STAT_DIM == 12
    assert SEAT_PASS_VOID_DIM == 4
    assert BELIEF_SEATS == 3
    assert BELIEF_CATS == 16
    assert BELIEF_BOMB_DIM == 6
    assert ACTION_KINDS == (
        "PASS",
        "Single",
        "Pair",
        "Triple",
        "Straight",
        "TriplePlus",
        "StraightPair",
        "StraightTriple",
        "Bomb",
        "StraightFlush",
        "FourKings",
    )
    assert BOMB_KINDS == frozenset({"Bomb", "StraightFlush", "FourKings"})
    assert len(CARD_TO_IDX) == 54 and len(IDX_TO_CARD) == 54
    assert CARD_TO_IDX["S2"] == 0
    assert CARD_TO_IDX["SA"] == 12
    assert CARD_TO_IDX["H2"] == 13
    assert CARD_TO_IDX["C2"] == 26
    assert CARD_TO_IDX["D2"] == 39
    assert CARD_TO_IDX["BJ"] == 52
    assert CARD_TO_IDX["RJ"] == 53

    # LEVEL_PERMS: exact bijection placing each suit's level card at slot s*13 + 12
    assert LEVEL_PERMS.shape == (13, 54)
    assert LEVEL_PERMS.dtype == np.int64
    for lvl_idx, lvl_lbl in enumerate(NATURAL_RANKS):
        perm = LEVEL_PERMS[lvl_idx]
        inv = LEVEL_INV_PERMS[lvl_idx]
        assert sorted(perm.tolist()) == list(range(54))
        assert np.array_equal(perm[inv], np.arange(54))
        assert np.array_equal(inv[perm], np.arange(54))
        for s_idx, suit in enumerate(("S", "H", "C", "D")):
            lvl_card_nat = CARD_TO_IDX[f"{suit}{lvl_lbl}"]
            assert perm[s_idx * 13 + 12] == lvl_card_nat
        # Slot 25 is ALWAYS red-heart wild H{level} across all 13 levels
        assert perm[25] == wild_card_idx(lvl_idx)
        assert perm[52] == 52 and perm[53] == 53

        # LEVEL_RANK_STRENGTH: 0..11 non-level ascending, 12=level, 13=BJ, 14=RJ, 15=PASS
        rs = LEVEL_RANK_STRENGTH[lvl_idx]
        assert rs[lvl_idx] == 12
        non_lvl_strengths = [int(rs[r]) for r in range(13) if r != lvl_idx]
        assert non_lvl_strengths == list(range(12))
        assert rs[13] == 13 and rs[14] == 14 and rs[15] == 15

    # FLUSH_WINDOW_MAT: [40, 54], exactly 5 cards per window; per-level version zeros H{level}
    assert FLUSH_WINDOW_MAT.shape == (40, 54)
    assert np.all(FLUSH_WINDOW_MAT.sum(axis=1) == 5.0)
    assert FLUSH_WINDOW_MAT_BY_LEVEL.shape == (13, 40, 54)
    for lvl_idx in range(13):
        w_col = wild_card_idx(lvl_idx)
        assert np.all(FLUSH_WINDOW_MAT_BY_LEVEL[lvl_idx, :, w_col] == 0.0)
        # Non-heart suits retain exact 5 cards per window
        assert np.all(FLUSH_WINDOW_MAT_BY_LEVEL[lvl_idx, 0:10].sum(axis=1) == 5.0)
        assert np.all(FLUSH_WINDOW_MAT_BY_LEVEL[lvl_idx, 20:40].sum(axis=1) == 5.0)


# ---------------------------------------------------------------------------
# 2. Window-Level Flush-Preserving Dedup & Deterministic S<H<C<D Tie-Break
# ---------------------------------------------------------------------------


def test_window_level_flush_protection_and_unprotected_merging() -> None:
    # (a) Natural 5-card Spade flush window (S5..S9) + isolated SA in same suit + DA
    hand_nat = ["S5", "S6", "S7", "S8", "S9", "SA", "DA", "C7"]
    prot_nat = compute_protected_cards(hand_nat, "2")
    assert prot_nat == frozenset({"S5", "S6", "S7", "S8", "S9"})
    assert "SA" not in prot_nat  # Isolated SA in same suit MUST remain unprotected!
    assert "C7" not in prot_nat

    # Isolated SA and DA merge into ONE canonical Single(A), while S7 and C7 stay DISTINCT!
    legal_nat = [
        ["Single", "A", ["DA"]],
        ["Single", "A", ["SA"]],
        ["Single", "7", ["C7"]],
        ["Single", "7", ["S7"]],
        ["StraightFlush", "9", ["S5", "S6", "S7", "S8", "S9"]],
    ]
    canon_nat = deduplicate_legal_actions(hand_nat, "2", legal_nat)
    assert len(canon_nat) == 4  # DA/SA merged; S7 protected != C7; SF kept
    a_acts = [a for a in canon_nat if a.kind == "Single" and a.rank == "A"]
    assert len(a_acts) == 1
    assert a_acts[0].cards == ("SA",)  # Deterministic S < D tie-break!
    seven_acts = [a for a in canon_nat if a.kind == "Single" and a.rank == "7"]
    assert len(seven_acts) == 2
    assert {a.cards for a in seven_acts} == {("S7",), ("C7",)}

    # (b1) 4-card + 1 red-wild feasible window (level=3, H3 wild, CA/C2/C3/C4 + isolated CK)
    hand_1w = ["CA", "C2", "C3", "C4", "CK", "SK", "H3"]
    prot_1w = compute_protected_cards(hand_1w, "3")
    assert prot_1w == frozenset({"CA", "C2", "C3", "C4"})
    assert "CK" not in prot_1w
    assert "H3" not in prot_1w  # H3 is wild (always kept explicitly by canonical_action_key)
    assert canonical_action_key("Single", "3", ["H3"], "3", prot_1w) == ("Single", "3", ("H3",))
    assert canonical_action_key("Single", "K", ["CK"], "3", prot_1w) == canonical_action_key(
        "Single", "K", ["SK"], "3", prot_1w
    )
    assert canonical_action_key("Single", "A", ["CA"], "3", prot_1w) != canonical_action_key(
        "Single", "A", ["SA"], "3", prot_1w
    )

    # (b2) 3-card + 2 red-wilds feasible window (level=5, H5, H5 + D8, D9, DJ + isolated D2)
    hand_2w = ["H5", "H5", "D8", "D9", "DJ", "D2", "S2"]
    prot_2w = compute_protected_cards(hand_2w, "5")
    assert prot_2w == frozenset({"D8", "D9", "DJ"})
    assert "D2" not in prot_2w

    # (b3) Heart suit with H{level}: 3 non-wild hearts + 1 H{level} = 4 cards -> NOT a feasible SF!
    hand_heart_4 = ["H2", "H3", "H4", "H5", "S2"]  # level=3 -> H3 is wild, only 3 non-wild hearts + 1 wild = 4 < 5
    assert compute_protected_cards(hand_heart_4, "3") == frozenset()

    # 3 non-wild hearts + 2 H{level} = 5 cards -> IS a feasible heart SF!
    hand_heart_5 = ["H2", "H3", "H3", "H4", "H5", "HT"]  # HT is isolated!
    assert compute_protected_cards(hand_heart_5, "3") == frozenset({"H2", "H4", "H5"})

    # 4 non-wild hearts + 1 H{level} = 5 cards -> IS a feasible heart SF!
    hand_heart_4n1w = ["H2", "H3", "H4", "H5", "H6", "HA"]  # HA isolated (cannot join 2..6; A2345 has {A,2,4,5}+1w=5!)
    # Check: A2345 has {A,2,4,5} (4 non-wild) + 1 wild H3 = 5! So HA IS in A2345 window!
    assert compute_protected_cards(hand_heart_4n1w, "3") == frozenset({"H2", "H4", "H5", "H6", "HA"})
    hand_heart_iso = ["H2", "H3", "H4", "H5", "H6", "HK"]  # HK cannot reach 5 in any window (only {6,K} -> 2+1=3 < 5)
    assert compute_protected_cards(hand_heart_iso, "3") == frozenset({"H2", "H4", "H5", "H6"})


def test_deterministic_shcd_tiebreak_shuffle_invariance_and_bc_matcher() -> None:
    cases = {c["case_id"]: c for c in load_canary_9_fixture(CANARY_JSON)}
    c1 = cases["case_01"]
    hand = c1["hand_cards"]
    lvl = c1["level_label"]
    legal_dicts = c1["legal_actions"]

    # Reference dedup from original order (both as dicts and as raw [kind, rank, cards] tuples)
    raw_tuples = [[a["kind"], a["rank"], list(a["cards"])] for a in legal_dicts]
    ref_canon = deduplicate_legal_actions(hand, lvl, raw_tuples)
    assert len(ref_canon) < len(raw_tuples)
    assert [a.canonical_idx for a in ref_canon] == list(range(len(ref_canon)))

    # Shuffle legal_actions 10 times with different RNG seeds: keys, cards, kinds, ranks, order MUST be identical!
    rng = random.Random(20261206)
    for _ in range(10):
        shuffled_tuples = list(raw_tuples)
        rng.shuffle(shuffled_tuples)
        shuf_canon = deduplicate_legal_actions(hand, lvl, shuffled_tuples)
        assert len(shuf_canon) == len(ref_canon)
        for a, b in zip(ref_canon, shuf_canon):
            assert a.canonical_idx == b.canonical_idx
            assert a.kind == b.kind
            assert a.rank == b.rank
            assert a.cards == b.cards
            assert a.key == b.key
            # And engine_index must point to the exact representative in shuffled_tuples!
            raw_hit = shuffled_tuples[b.engine_index]
            assert Counter(raw_hit[2]) == Counter(b.cards)

        # Also test shuffling dicts that preserve original Moves "index"
        shuffled_dicts = list(legal_dicts)
        rng.shuffle(shuffled_dicts)
        shuf_dict_canon = deduplicate_legal_actions(hand, lvl, shuffled_dicts)
        assert shuf_dict_canon == deduplicate_legal_actions(hand, lvl, legal_dicts)

    # Test BC matcher on suit-equivalent unprotected plays!
    # In case_01, H7/C7/D7 are all unprotected (level=3, only club window CA/C2/C3/C4+H3 is feasible).
    # Representative for Single(7) must be H7 (H < C < D); human playing D7 or C7 must match the same canonical_idx!
    idx_h7 = match_human_action_to_canonical("Single", "7", ["H7"], lvl, hand, ref_canon)
    idx_c7 = match_human_action_to_canonical("Single", "7", ["C7"], lvl, hand, ref_canon)
    idx_d7 = match_human_action_to_canonical("Single", "7", ["D7"], lvl, hand, ref_canon)
    assert idx_h7 >= 0 and idx_h7 == idx_c7 == idx_d7
    assert ref_canon[idx_h7].cards == ("H7",)  # S not held, so H < C < D picks H7!

    # Meanwhile CA IS protected (in Club A2345 window with H3 wild), while SA and DA are unprotected!
    idx_sa = match_human_action_to_canonical("Single", "A", ["SA"], lvl, hand, ref_canon)
    idx_da = match_human_action_to_canonical("Single", "A", ["DA"], lvl, hand, ref_canon)
    idx_ca = match_human_action_to_canonical("Single", "A", ["CA"], lvl, hand, ref_canon)
    assert idx_sa >= 0 and idx_sa == idx_da
    assert idx_ca >= 0 and idx_ca != idx_sa
    assert ref_canon[idx_sa].cards == ("SA",)
    assert ref_canon[idx_ca].cards == ("CA",)

    # Illegal move returns -1
    assert match_human_action_to_canonical("FourKings", "RJ", ["BJ", "BJ", "RJ", "RJ"], lvl, hand, ref_canon) == -1


# ---------------------------------------------------------------------------
# 3. 100 Real Tencent Games: 100% Canonical Match, Compression Stats, & Speed
# ---------------------------------------------------------------------------


def _pct_stats(arr: list[int]) -> dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "avg": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": int(a.max()),
        "gt128_pct": float((a > 128).mean() * 100.0),
    }


def test_real_room_100_games_dedup_losslessness_and_vectorized_speed() -> None:
    games = list(
        itertools.islice(
            iter_canonical_games(TRAIN_JSONL, allow_blind=False, manifest_path=MANIFEST_PATH),
            100,
        )
    )
    assert len(games) == 100

    all_raw_cnts: list[int] = []
    all_ded_cnts: list[int] = []
    lead_raw_cnts: list[int] = []
    lead_ded_cnts: list[int] = []
    dedup_all_ms: list[float] = []
    dedup_lead_ms: list[float] = []
    vec_times_ms: list[float] = []
    vec_times_100plus_ms: list[float] = []

    total_turns = 0
    matched_turns = 0
    rank_infer_mismatches = 0

    for g in games:
        lvl = g["level"]
        wild_lbl = f"H{lvl}"
        hands = [list(h) for h in g["initial_hands"]]
        rem_counts = [27, 27, 27, 27]
        last_play_eng: list[object] | None = None
        last_kind_canon: str | None = None

        for act in g["actions"]:
            p = int(act["player"])
            is_free_lead = bool(act["free_lead_before"])
            if is_free_lead:
                last_play_eng = None
                last_kind_canon = None

            eng_hand = [card_to_engine(c) for c in hands[p]]
            hearts = eng_hand.count(wild_lbl)
            mv = Moves()
            if last_play_eng is None:
                mv.parse_first_action(eng_hand, hearts, lvl)
            else:
                mv.parse_second_action(eng_hand, hearts, lvl, last_play_eng, None, None)

            raw_n = len(mv.action_list)
            td0 = time.perf_counter()
            canon_actions = deduplicate_legal_actions(hands[p], lvl, mv)
            td_ms = (time.perf_counter() - td0) * 1000.0
            ded_n = len(canon_actions)
            dedup_all_ms.append(td_ms)
            if is_free_lead:
                dedup_lead_ms.append(td_ms)

            # ZERO Top-K truncation: exact 1-to-1 with unique keys
            assert ded_n <= raw_n and ded_n >= 1
            assert len({ca.key for ca in canon_actions}) == ded_n
            if not is_free_lead:
                assert canon_actions[0].kind == "PASS"

            all_raw_cnts.append(raw_n)
            all_ded_cnts.append(ded_n)
            if is_free_lead:
                lead_raw_cnts.append(raw_n)
                lead_ded_cnts.append(ded_n)

            # Match human/bot action using inferred rank (as in real offline BC training!)
            total_turns += 1
            if act["kind"] == "pass":
                m_idx = match_human_action_to_canonical("PASS", "PASS", [], lvl, hands[p], canon_actions)
            else:
                cname = str(act["combo_name"])
                cards = list(act["cards"])
                inferred_r = infer_action_rank(cname, cards, lvl)
                m_idx = match_human_action_to_canonical(cname, inferred_r, cards, lvl, hands[p], canon_actions)

                # Also verify rank parity against Moves directly
                ek = kind_to_engine(cname)
                ec = [card_to_engine(c) for c in cards]
                cc = Counter(ec)
                eng_hits = [a for a in mv.action_list if a[0] == ek and Counter(a[2]) == cc]
                assert eng_hits, f"Moves missing legal play {(cname, cards, lvl)}"
                last_play_eng = eng_hits[0]
                last_kind_canon = cname
                eng_norm_rank = "BJ" if eng_hits[0][1] == "B" else ("RJ" if eng_hits[0][1] == "R" else eng_hits[0][1])
                if inferred_r != eng_norm_rank:
                    rank_infer_mismatches += 1

            if m_idx >= 0:
                matched_turns += 1

            # Benchmark vectorized action encoding on every turn
            pub_counts_rel = [rem_counts[(p + off) % 4] for off in range(4)]
            hand_54 = cards_to_count_vec(hands[p], dtype=np.int16)
            t0 = time.perf_counter()
            act_mat = encode_actions_vectorized(
                hand_54,
                lvl,
                canon_actions,
                pub_counts_rel,
                "Lead" if is_free_lead else last_kind_canon,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            vec_times_ms.append(dt_ms)
            if ded_n >= 100:
                vec_times_100plus_ms.append(dt_ms)

            assert act_mat.shape == (ded_n, ACTION_DIM)
            assert act_mat.dtype == np.float32
            assert np.isfinite(act_mat).all()

            # Advance hand state
            if act["kind"] == "play":
                for c in act["cards"]:
                    hands[p].remove(c)
                rem_counts[p] -= len(act["cards"])

    assert total_turns > 7000
    assert matched_turns == total_turns, f"Missed {total_turns - matched_turns}/{total_turns} canonical matches!"
    assert rank_infer_mismatches == 0, f"Rank inference mismatches vs Moves: {rank_infer_mismatches}"

    all_raw_s = _pct_stats(all_raw_cnts)
    all_ded_s = _pct_stats(all_ded_cnts)
    lead_raw_s = _pct_stats(lead_raw_cnts)
    lead_ded_s = _pct_stats(lead_ded_cnts)
    vt = np.asarray(vec_times_ms, dtype=np.float64)
    vt100 = np.asarray(vec_times_100plus_ms, dtype=np.float64) if vec_times_100plus_ms else np.zeros(1)
    da = np.asarray(dedup_all_ms, dtype=np.float64)
    dl = np.asarray(dedup_lead_ms, dtype=np.float64)

    print(
        f"\n[100-Game Real-Room Benchmark] turns={total_turns}, match={matched_turns}/{total_turns} (100.00%)\n"
        f"  ALL  RAW : avg={all_raw_s['avg']:.2f}, P50={all_raw_s['p50']:.0f}, P95={all_raw_s['p95']:.0f}, "
        f"P99={all_raw_s['p99']:.0f}, max={all_raw_s['max']}, >128={all_raw_s['gt128_pct']:.2f}%\n"
        f"  ALL  DED : avg={all_ded_s['avg']:.2f}, P50={all_ded_s['p50']:.0f}, P95={all_ded_s['p95']:.0f}, "
        f"P99={all_ded_s['p99']:.0f}, max={all_ded_s['max']}, >128={all_ded_s['gt128_pct']:.2f}%\n"
        f"  LEAD RAW : avg={lead_raw_s['avg']:.2f}, P50={lead_raw_s['p50']:.0f}, P95={lead_raw_s['p95']:.0f}, "
        f"P99={lead_raw_s['p99']:.0f}, max={lead_raw_s['max']}, >128={lead_raw_s['gt128_pct']:.2f}%\n"
        f"  LEAD DED : avg={lead_ded_s['avg']:.2f}, P50={lead_ded_s['p50']:.0f}, P95={lead_ded_s['p95']:.0f}, "
        f"P99={lead_ded_s['p99']:.0f}, max={lead_ded_s['max']}, >128={lead_ded_s['gt128_pct']:.2f}%\n"
        f"  DEDUP ALL: avg={da.mean():.4f} ms, P50={np.percentile(da, 50):.4f}, P95={np.percentile(da, 95):.4f}, "
        f"P99={np.percentile(da, 99):.4f}, max={da.max():.4f} ms\n"
        f"  DEDUP LD : avg={dl.mean():.4f} ms, P50={np.percentile(dl, 50):.4f}, P95={np.percentile(dl, 95):.4f}, "
        f"P99={np.percentile(dl, 99):.4f}, max={dl.max():.4f} ms\n"
        f"  VEC SPEED: avg={vt.mean():.4f} ms/turn, P50={np.percentile(vt, 50):.4f} ms, "
        f"P95={np.percentile(vt, 95):.4f} ms, P99={np.percentile(vt, 99):.4f} ms, "
        f"N>=100 avg={vt100.mean():.4f} ms (count={len(vec_times_100plus_ms)})"
    )
    # Vectorized encoder must stay well under 2 ms/turn on average on CPU
    assert vt.mean() < 2.0


# ---------------------------------------------------------------------------
# 4. broken_natural_bombs & Canary 9 Cases Objective Feature Checks
# ---------------------------------------------------------------------------


def test_broken_natural_bombs_on_canary_cases_and_edge_cases() -> None:
    cases = {c["case_id"]: c for c in load_canary_9_fixture(CANARY_JSON)}

    def _encode_canary(case: dict) -> tuple[list[CanonicalAction], np.ndarray]:
        hand = case["hand_cards"]
        lvl = case["level_label"]
        canon = deduplicate_legal_actions(hand, lvl, case["legal_actions"])
        mat = encode_actions_vectorized(
            cards_to_count_vec(hand, dtype=np.int16),
            lvl,
            canon,
            case["public_counts"],
            case["current_kind"],
        )
        assert mat.shape == (len(canon), ACTION_DIM)
        assert np.isfinite(mat).all()
        return canon, mat

    # case_01 (game-0009): hand has AAAA + 2222 + 777 + C3/C4/H3(wild)
    c1 = cases["case_01"]
    canon1, mat1 = _encode_canary(c1)
    obs1 = c1["observed_bad_action"]
    idx_obs1 = match_human_action_to_canonical(obs1["kind"], obs1["rank"], obs1["cards"], c1["level_label"], c1["hand_cards"], canon1)
    assert idx_obs1 >= 0
    assert mat1[idx_obs1, ACTION_COL_BROKEN_NATURAL_BOMBS] == 2.0
    assert mat1[idx_obs1, ACTION_COL_BREAKS_ANY_NATURAL_BOMB] == 1.0

    # SF using CA/C2/C3/C4/H3 ALSO breaks both AAAA and 2222 -> 2.0
    idx_sf1 = match_human_action_to_canonical("StraightFlush", "5", ["CA", "C2", "C3", "C4", "H3"], c1["level_label"], c1["hand_cards"], canon1)
    assert idx_sf1 >= 0 and mat1[idx_sf1, ACTION_COL_BROKEN_NATURAL_BOMBS] == 2.0

    # Intact Bomb(A), intact Bomb(2), and Triple(7) break 0 natural bombs!
    for k, r, cs in (
        ("Bomb", "A", ["SA", "CA", "CA", "DA"]),
        ("Bomb", "2", ["S2", "S2", "C2", "C2"]),
        ("Triple", "7", ["H7", "C7", "D7"]),
    ):
        idx = match_human_action_to_canonical(k, r, cs, c1["level_label"], c1["hand_cards"], canon1)
        assert idx >= 0
        assert mat1[idx, ACTION_COL_BROKEN_NATURAL_BOMBS] == 0.0
        assert mat1[idx, ACTION_COL_BREAKS_ANY_NATURAL_BOMB] == 0.0

    # case_02 (game-0074): hand has 9999 + TTTT + D8..DQ SF
    c2 = cases["case_02"]
    canon2, mat2 = _encode_canary(c2)
    obs2 = c2["observed_bad_action"]
    idx_obs2 = match_human_action_to_canonical(obs2["kind"], obs2["rank"], obs2["cards"], c2["level_label"], c2["hand_cards"], canon2)
    assert idx_obs2 >= 0
    assert mat2[idx_obs2, ACTION_COL_BROKEN_NATURAL_BOMBS] == 2.0
    for k, r, cs in (
        ("PASS", "PASS", []),
        ("Bomb", "9", ["S9", "H9", "C9", "D9"]),
        ("Bomb", "T", ["ST", "HT", "CT", "DT"]),
    ):
        idx = match_human_action_to_canonical(k, r, cs, c2["level_label"], c2["hand_cards"], canon2)
        assert idx >= 0 and mat2[idx, ACTION_COL_BROKEN_NATURAL_BOMBS] == 0.0

    # case_03 (game-0077): hand has TTTT (level=T, non-wild) + D7..DJ SF
    c3 = cases["case_03"]
    canon3, mat3 = _encode_canary(c3)
    obs3 = c3["observed_bad_action"]
    idx_obs3 = match_human_action_to_canonical(obs3["kind"], obs3["rank"], obs3["cards"], c3["level_label"], c3["hand_cards"], canon3)
    assert idx_obs3 >= 0
    assert mat3[idx_obs3, ACTION_COL_BROKEN_NATURAL_BOMBS] == 1.0
    idx_b3 = match_human_action_to_canonical("Bomb", "T", ["DT", "ST", "ST", "CT"], c3["level_label"], c3["hand_cards"], canon3)
    idx_p3 = match_human_action_to_canonical("PASS", "PASS", [], c3["level_label"], c3["hand_cards"], canon3)
    assert idx_b3 >= 0 and mat3[idx_b3, ACTION_COL_BROKEN_NATURAL_BOMBS] == 0.0
    assert idx_p3 >= 0 and mat3[idx_p3, ACTION_COL_BROKEN_NATURAL_BOMBS] == 0.0

    # case_04: next_opp has 2 cards -> Pair(22) sets next_le2_and_pair == 1, Single sets 0
    c4 = cases["case_04"]
    canon4, mat4 = _encode_canary(c4)
    idx_pair4 = match_human_action_to_canonical("Pair", "2", ["D2", "C2"], c4["level_label"], c4["hand_cards"], canon4)
    idx_sgl4 = match_human_action_to_canonical("Single", "T", ["CT"], c4["level_label"], c4["hand_cards"], canon4)
    assert mat4[idx_pair4, ACTION_COL_NEXT_LE2_PAIR] == 1.0
    assert mat4[idx_sgl4, ACTION_COL_NEXT_LE2_PAIR] == 0.0

    # case_09: partner has 1 card -> non-PASS sets partner_eq1_and_nonpass == 1, PASS sets 0
    c9 = cases["case_09"]
    canon9, mat9 = _encode_canary(c9)
    idx_pass9 = match_human_action_to_canonical("PASS", "PASS", [], c9["level_label"], c9["hand_cards"], canon9)
    idx_sgl9 = match_human_action_to_canonical("Single", "J", ["HJ"], c9["level_label"], c9["hand_cards"], canon9)
    assert mat9[idx_pass9, ACTION_COL_PARTNER_EQ1_NONPASS] == 0.0
    assert mat9[idx_sgl9, ACTION_COL_PARTNER_EQ1_NONPASS] == 1.0

    # Synthetic edge cases: FourKings breaking, 5-bomb downgrade, 4-bomb + wild played as 5-bomb
    synth_hand = ["BJ", "BJ", "RJ", "RJ", "S8", "S8", "H8", "C8", "D8", "S4", "H4", "C4", "D4", "H2"]
    synth_lvl = "2"
    synth_acts = deduplicate_legal_actions(
        synth_hand,
        synth_lvl,
        [
            ["FourKings", "RJ", ["BJ", "BJ", "RJ", "RJ"]],
            ["Pair", "BJ", ["BJ", "BJ"]],
            ["Bomb", "8", ["S8", "S8", "H8", "C8", "D8"]],
            ["Bomb", "8", ["S8", "S8", "H8", "C8"]],  # splits 5-bomb leaving orphan D8!
            ["Bomb", "4", ["S4", "H4", "C4", "D4", "H2"]],  # intact 4-bomb boosted with wild -> 0 broken!
            ["Bomb", "4", ["S4", "H4", "C4", "H2"]],  # breaks natural 4-bomb leaving orphan D4!
        ],
    )
    smat = encode_actions_vectorized(cards_to_count_vec(synth_hand, dtype=np.int16), synth_lvl, synth_acts, [14, 10, 10, 10], "Lead")
    by_cards = {a.cards: smat[a.canonical_idx] for a in synth_acts}
    assert by_cards[("BJ", "BJ", "RJ", "RJ")][ACTION_COL_BROKEN_NATURAL_BOMBS] == 0.0
    assert by_cards[("BJ", "BJ", "RJ", "RJ")][ACTION_COL_FK_BEFORE] == 1.0
    assert by_cards[("BJ", "BJ", "RJ", "RJ")][ACTION_COL_FK_AFTER] == 0.0
    assert by_cards[("BJ", "BJ")][ACTION_COL_BROKEN_NATURAL_BOMBS] == 1.0
    assert by_cards[("S8", "S8", "H8", "C8", "D8")][ACTION_COL_BROKEN_NATURAL_BOMBS] == 0.0
    assert by_cards[("S8", "S8", "H8", "C8", "D8")][ACTION_COL_NAT5P_BEFORE] == 0.25
    assert by_cards[("S8", "S8", "H8", "C8", "D8")][ACTION_COL_NAT5P_AFTER] == 0.0
    assert by_cards[("S8", "S8", "H8", "C8")][ACTION_COL_BROKEN_NATURAL_BOMBS] == 1.0
    assert by_cards[("S4", "H2", "H4", "C4", "D4")][ACTION_COL_BROKEN_NATURAL_BOMBS] == 0.0
    assert by_cards[("S4", "H2", "H4", "C4")][ACTION_COL_BROKEN_NATURAL_BOMBS] == 1.0

    # Empty action list & illegal action guard
    empty_mat = encode_actions_vectorized(cards_to_count_vec(synth_hand, dtype=np.int16), synth_lvl, [], [14, 10, 10, 10], "Lead")
    assert empty_mat.shape == (0, ACTION_DIM)
    bad_act = CanonicalAction(0, 0, "Single", "A", ("SA",), ("Single", "A", ("A",)))
    with pytest.raises(ValueError, match="uses cards not in my_hand_54"):
        encode_actions_vectorized(cards_to_count_vec(synth_hand, dtype=np.int16), synth_lvl, [bad_act], [14, 10, 10, 10], "Lead")


# ---------------------------------------------------------------------------
# 5. Conserved 3 x 16 + 6 Belief Targets & 108-Card Double-Deck Audit
# ---------------------------------------------------------------------------


def test_belief_targets_exact_conservation_all_13_levels_and_bombs() -> None:
    full_108 = list(IDX_TO_CARD) * 2
    rng = random.Random(42)
    rng.shuffle(full_108)
    hands_4 = [full_108[i * 27 : (i + 1) * 27] for i in range(4)]

    # Verify exact 108-card conservation across ALL 13 levels!
    for lvl_idx, lvl in enumerate(NATURAL_RANKS):
        cat_counts_4x16 = hands_to_belief_cat_counts(hands_4, lvl)
        assert cat_counts_4x16.shape == (4, 16)
        total_16 = cat_counts_4x16.sum(axis=0)
        expected_16 = np.full(16, 8.0, dtype=np.float32)
        expected_16[lvl_idx] = 6.0  # 3 non-heart suits x 2 copies
        expected_16[13] = 2.0  # 2 copies of H{level} red wild
        expected_16[14] = 2.0  # 2 copies of BJ
        expected_16[15] = 2.0  # 2 copies of RJ
        assert np.array_equal(total_16, expected_16)
        assert float(total_16.sum()) == 108.0

        for my_seat in range(4):
            dist, mask, bombs = encode_belief_targets(my_seat, lvl, hands_4)
            assert dist.shape == (3, 16) and dist.dtype == np.float32
            assert mask.shape == (16,) and mask.dtype == np.float32
            assert bombs.shape == (6,) and bombs.dtype == np.float32
            # Exact conservation: columns with mask > 0 sum to 1.0, columns with mask == 0 are all 0.0
            active = mask > 0.0
            assert np.allclose(dist[:, active].sum(axis=0), 1.0, atol=1e-6)
            assert np.all(dist[:, ~active] == 0.0)
            # has_sf => has_bomb identically for every seat
            assert np.all(bombs[3:6] <= bombs[0:3])

    # Mid-game depleted categories & explicit bomb/SF target flags
    # lvl="5", my_seat=0:
    #   next_opp (seat 1): natural 4-bomb of 9s (has_bomb=1, has_sf=0)
    #   partner  (seat 2): 3 non-wild clubs (C6,C7,C8) + 2 red wilds (H5,H5) -> feasible SF (has_bomb=1, has_sf=1)
    #   prev_opp (seat 3): FourKings (BJ,BJ,RJ,RJ) + 3xK (has_bomb=1, has_sf=0)
    partial_hands = [
        ["SA", "DA"],
        ["S9", "H9", "C9", "D9", "S2"],
        ["C6", "C7", "C8", "H5", "H5"],
        ["BJ", "BJ", "RJ", "RJ", "SK", "HK", "CK"],
    ]
    dist, mask, bombs = encode_belief_targets(0, "5", partial_hands)
    assert np.allclose(dist[:, mask > 0].sum(axis=0), 1.0, atol=1e-6)
    assert np.all(dist[:, mask == 0] == 0.0)
    # Category 12 (A) is only in seat 0 (self), so unseen_total[12] == 0 -> mask[12] == 0
    assert mask[12] == 0.0 and np.all(dist[:, 12] == 0.0)
    # Category 13 (wild H5) is 100% in partner (rel seat 1 in hidden = index 1)
    assert mask[13] == 1.0 and np.allclose(dist[:, 13], [0.0, 1.0, 0.0])
    # Category 14 (BJ) and 15 (RJ) are 100% in prev_opp (index 2)
    assert np.allclose(dist[:, 14], [0.0, 0.0, 1.0])
    assert np.allclose(dist[:, 15], [0.0, 0.0, 1.0])
    # Exact bomb & SF flags: [next_b, part_b, prev_b, next_sf, part_sf, prev_sf]
    assert np.array_equal(bombs, np.array([1.0, 1.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float32))

    # Wild-assisted rank bombs (3+1, 2+2, and 3 non-wild level + 1 red wild) MUST set has_bomb=1!
    wild_bomb_hands = [
        ["SA"],
        ["S9", "H9", "C9", "H5"],  # 3x9 + 1 wild -> legal 4-bomb (has_bomb=1, has_sf=0)
        ["S5", "C5", "D5", "H5"],  # 3 non-wild level + 1 red wild -> legal 4-bomb of level 5 (has_bomb=1, has_sf=0)
        ["S8", "H8", "H5", "H5"],  # 2x8 + 2 wilds -> legal 4-bomb (has_bomb=1, has_sf=0)
    ]
    _, _, bombs_wild = encode_belief_targets(0, "5", wild_bomb_hands)
    assert np.array_equal(bombs_wild, np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    # Singletons + 2 wilds (max rank_cnt + wilds == 3 < 4 and no SF) -> has_bomb=0, has_sf=0
    no_bomb_hands = [
        ["SA"],
        ["S9", "D2", "H5", "H5"],  # 1+2=3 < 4, non-consecutive -> no bomb, no SF
        ["D2", "C3", "H5"],  # 1+1=2 < 4 -> no bomb, no SF
        ["S7", "D8", "CK"],  # no wild, no bomb, no SF
    ]
    _, _, bombs_no = encode_belief_targets(0, "5", no_bomb_hands)
    assert np.array_equal(bombs_no, np.zeros(6, dtype=np.float32))


# ---------------------------------------------------------------------------
# 6. Bit-Exact Seat-Rotation Invariance Across All Encoders
# ---------------------------------------------------------------------------


def test_seat_rotation_invariance_bit_identical() -> None:
    # Extract a real mid-game state from tencent_room_train.jsonl (after >= 30 actions)
    game = next(iter_canonical_games(TRAIN_JSONL, allow_blind=False, manifest_path=MANIFEST_PATH))
    lvl = game["level"]
    hands_cw = [list(h) for h in game["initial_hands"]]
    played_cw = [[] for _ in range(4)]
    rem_cw = [27, 27, 27, 27]
    history_so_far: list[dict] = []
    last_play_act: dict | None = None

    target_step = min(35, len(game["actions"]) - 5)
    for step_i in range(target_step):
        act = game["actions"][step_i]
        p = int(act["player"])
        history_so_far.append(dict(act))
        if act["kind"] == "play":
            for c in act["cards"]:
                hands_cw[p].remove(c)
                played_cw[p].append(c)
            rem_cw[p] -= len(act["cards"])
            last_play_act = act

    next_act = game["actions"][target_step]
    base_my_seat = int(next_act["player"])
    is_free_lead = bool(next_act["free_lead_before"])
    if is_free_lead or last_play_act is None:
        cur_kind: str | None = "Lead"
        cur_rank: str | None = None
        cur_size = 0
        cur_cards: list[str] = []
        base_last_player_abs: int | None = None
    else:
        cur_kind = str(last_play_act["combo_name"])
        cur_cards = list(last_play_act["cards"])
        cur_rank = infer_action_rank(cur_kind, cur_cards, lvl)
        cur_size = len(cur_cards)
        base_last_player_abs = int(last_play_act["player"])

    # Generate canonical actions for base_my_seat
    mv = Moves()
    eng_hand = [card_to_engine(c) for c in hands_cw[base_my_seat]]
    hearts = eng_hand.count(f"H{lvl}")
    if is_free_lead or last_play_act is None:
        mv.parse_first_action(eng_hand, hearts, lvl)
    else:
        ek = kind_to_engine(cur_kind)
        ec = [card_to_engine(c) for c in cur_cards]
        er = "B" if cur_rank == "BJ" else ("R" if cur_rank == "RJ" else cur_rank)
        mv.parse_second_action(eng_hand, hearts, lvl, [ek, er, ec], None, None)

    def _encode_rotated(rot: int, partner_mode: int) -> tuple:
        rot_my_seat = (base_my_seat + rot) % 4
        rot_hands_cw = [None] * 4
        rot_played_cw = [None] * 4
        rot_rem_cw = [0] * 4
        for s in range(4):
            ns = (s + rot) % 4
            rot_hands_cw[ns] = list(hands_cw[s])
            rot_played_cw[ns] = list(played_cw[s])
            rot_rem_cw[ns] = rem_cw[s]

        rot_history = []
        for ev in history_so_far:
            ev2 = dict(ev)
            ev2["player"] = (int(ev["player"]) + rot) % 4
            rot_history.append(ev2)

        pub_counts_rel = [rot_rem_cw[(rot_my_seat + off) % 4] for off in range(4)]
        played_rel = [rot_played_cw[(rot_my_seat + off) % 4] for off in range(4)]
        lp_rel = None if base_last_player_abs is None else ((base_last_player_abs + rot) - rot_my_seat) % 4

        state_vec, hist_mat = encode_public_state(
            rot_my_seat,
            lvl,
            rot_hands_cw[rot_my_seat],
            pub_counts_rel,
            played_rel,
            cur_kind,
            cur_rank,
            cur_size,
            cur_cards,
            lp_rel,
            rot_history,
        )
        canon = deduplicate_legal_actions(rot_hands_cw[rot_my_seat], lvl, mv)
        act_mat = encode_actions_vectorized(
            cards_to_count_vec(rot_hands_cw[rot_my_seat], dtype=np.int16),
            lvl,
            canon,
            pub_counts_rel,
            cur_kind,
        )
        full_state = encode_privileged_full_state(
            rot_my_seat,
            lvl,
            rot_hands_cw,
            partner_mode,
            state_vec,
        )
        b_dist, b_mask, b_bombs = encode_belief_targets(rot_my_seat, lvl, rot_hands_cw)
        return state_vec, hist_mat, act_mat, full_state, b_dist, b_mask, b_bombs

    for pm in (0, 1):
        ref = _encode_rotated(0, pm)
        assert ref[0].shape == (STATE_DIM,)
        assert ref[1].shape == (HISTORY_LEN, HISTORY_DIM)
        assert ref[3].shape == (FULL_STATE_DIM,)
        # Verify exact partner_mode encoding ([1,0] for wild_partner=0, [0,1] for self_play=1)
        expected_pm = np.array([1.0, 0.0], dtype=np.float32) if pm == 0 else np.array([0.0, 1.0], dtype=np.float32)
        assert np.array_equal(ref[3][FULL_STATE_OFFSET_PARTNER_MODE : FULL_STATE_OFFSET_PARTNER_MODE + 2], expected_pm)

        # Verify exact double-deck unseen conservation in public_state_vec!
        my_h_sum = float(ref[0][STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + 54].sum() * 2.0)
        unseen_sum = float(ref[0][STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + 54].sum() * 2.0)
        played_sum = float(sum(len(x) for x in played_cw))
        assert abs((my_h_sum + unseen_sum + played_sum) - 108.0) < 1e-4

        for rot in (1, 2, 3):
            cur = _encode_rotated(rot, pm)
            for name, arr_ref, arr_cur in zip(
                ("state_vec", "history_mat", "action_mat", "full_state", "belief_dist", "belief_mask", "belief_bombs"),
                ref,
                cur,
            ):
                assert np.array_equal(arr_ref, arr_cur), f"Rotation +{rot} (pm={pm}) mismatch on {name}!"

    # Also verify history right-alignment when < 24 events
    short_hist = history_so_far[:5]
    _, h_short = encode_public_state(
        base_my_seat,
        lvl,
        hands_cw[base_my_seat],
        [rem_cw[(base_my_seat + off) % 4] for off in range(4)],
        [played_cw[(base_my_seat + off) % 4] for off in range(4)],
        cur_kind,
        cur_rank,
        cur_size,
        cur_cards,
        None if base_last_player_abs is None else (base_last_player_abs - base_my_seat) % 4,
        short_hist,
    )
    assert np.all(h_short[: HISTORY_LEN - 5] == 0.0)
    assert np.all(h_short[HISTORY_LEN - 5 :].sum(axis=1) > 0.0)


def test_public_state_canary_integration_and_played_3row_4row_equivalence() -> None:
    """Verify encode_public_state on all 9 frozen canary turns (including >24 history & 3-row vs 4-row played)."""
    cases = load_canary_9_fixture(CANARY_JSON)
    assert len(cases) == 9
    for c in cases:
        my_seat = int(c["danks_seat"])
        lvl = str(c["level_label"])
        played_abs: list[list[str]] = [[] for _ in range(4)]
        for ev in c["history"]:
            if ev["kind"] != "PASS":
                played_abs[int(ev["pos"])].extend(ev["cards"])
        played_rel_4 = [played_abs[(my_seat + off) % 4] for off in range(4)]
        cur_cards = []
        if not c["is_free_lead"]:
            for ev in reversed(c["history"]):
                if ev["kind"] != "PASS":
                    cur_cards = list(ev["cards"])
                    break

        s4, h4 = encode_public_state(
            my_seat,
            lvl,
            c["hand_cards"],
            c["public_counts"],
            played_rel_4,
            c["current_kind"],
            c["current_rank"],
            c["current_size"],
            cur_cards,
            c["last_player_rel"],
            c["history"],
        )
        s3, h3 = encode_public_state(
            my_seat,
            lvl,
            c["hand_cards"],
            c["public_counts"],
            played_rel_4[1:4],
            c["current_kind"],
            c["current_rank"],
            c["current_size"],
            cur_cards,
            c["last_player_rel"],
            c["history"],
            played_by_self=played_rel_4[0],
        )
        assert s4.shape == (STATE_DIM,) and h4.shape == (HISTORY_LEN, HISTORY_DIM)
        assert np.isfinite(s4).all() and np.isfinite(h4).all()
        assert np.array_equal(s4, s3)
        assert np.array_equal(h4, h3)

        # Verify exact unseen sum == sum(other 3 public counts) on every canary turn!
        unseen_sum = float(s4[STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + 54].sum() * 2.0)
        assert abs(unseen_sum - sum(c["public_counts"][1:4])) < 1e-4

        # Verify every canary's observed bad action matches a canonical action cleanly
        canon = deduplicate_legal_actions(c["hand_cards"], lvl, c["legal_actions"])
        obs = c["observed_bad_action"]
        idx = match_human_action_to_canonical(obs["kind"], obs["rank"], obs["cards"], lvl, c["hand_cards"], canon)
        assert idx >= 0


# ---------------------------------------------------------------------------
# 7. Red-Line Audit Defenses: Conservation Guards, Jiefeng Fallback, & Strict Validation
# ---------------------------------------------------------------------------


def test_public_state_conservation_and_played_by_self_strict_guards() -> None:
    hand = ["SA", "S2", "H5"]
    counts = [3, 10, 10, 10]
    p4_lists = [["D3"], ["C4"], ["H6"], ["S7"]]
    p4_arr = np.stack([cards_to_count_vec(x) for x in p4_lists], axis=0)

    # 1. 3-seat played_by_rel_seat WITHOUT played_by_self MUST raise ValueError (list & ndarray)
    with pytest.raises(ValueError, match="played_by_self is required"):
        encode_public_state(0, "5", hand, counts, p4_lists[1:4], "Lead", None, 0, [], None, [])
    with pytest.raises(ValueError, match="played_by_self is required"):
        encode_public_state(0, "5", hand, counts, p4_arr[1:4], "Lead", None, 0, [], None, [])

    # 2. 4-seat played_by_rel_seat WITH played_by_self MUST raise ValueError (list & ndarray)
    with pytest.raises(ValueError, match="played_by_self must be None"):
        encode_public_state(
            0, "5", hand, counts, p4_lists, "Lead", None, 0, [], None, [], played_by_self=["D3"]
        )
    with pytest.raises(ValueError, match="played_by_self must be None"):
        encode_public_state(
            0, "5", hand, counts, p4_arr, "Lead", None, 0, [], None, [], played_by_self=["D3"]
        )

    # 3. my_hand + total_played > 2.0 (double-deck violation: 3 copies of SA) MUST raise ValueError
    bad_played_over = [["SA"], ["SA"], [], []]  # + SA in my_hand -> 3 copies of SA -> unseen = -1!
    with pytest.raises(ValueError, match="double-deck conservation violated"):
        encode_public_state(0, "5", hand, counts, bad_played_over, "Lead", None, 0, [], None, [])

    # Negative count in array (both cancelling a held card AND causing raw_unseen > 2.0) MUST raise ValueError
    for neg_col in (0, 1):
        bad_arr_neg = p4_arr.copy()
        bad_arr_neg[1, neg_col] = -1.0
        with pytest.raises(ValueError, match="double-deck conservation violated"):
            encode_public_state(0, "5", hand, counts, bad_arr_neg, "Lead", None, 0, [], None, [])


def test_history_fallback_jiefeng_and_non_beating_free_lead_inference() -> None:
    # Simulate a Jiefeng sequence WITHOUT explicit is_free_lead/free_lead_before flags (level="5"):
    #   0: seat 0 leads Single(K) and finishes! (free_lead=True)
    #   1: seat 1 PASS
    #   2: seat 2 (partner) PASS -> only 2 passes (say seat 3 already finished earlier!)
    #   3: seat 2 Jiefeng leads Single(3) -> same kind Single, strength(3) <= strength(K) -> MUST be free_lead=True!
    #   4: seat 1 follows Single(7) -> beats Single(3) -> free_lead=False
    #   5: seat 2 follows Bomb(4-card 8) -> beats Single(7) -> free_lead=False
    #   6: seat 1 PASS -> seat 2 finishes!
    #   7: seat 0 Jiefeng leads Single(A) -> non-bomb after bomb -> MUST be free_lead=True!
    #   8: seat 1 follows Straight(7) (cards 3,4,5,6,7) -> different kind after 0 passes? Wait: test after pass!
    hist_events = [
        {"pos": 0, "kind": "Single", "rank": "K", "cards": ["SK"]},
        {"pos": 1, "kind": "PASS", "rank": None, "cards": []},
        {"pos": 2, "kind": "PASS", "rank": None, "cards": []},
        {"pos": 2, "kind": "Single", "rank": "3", "cards": ["S3"]},  # Jiefeng same-kind weaker!
        {"pos": 1, "kind": "Single", "rank": "7", "cards": ["S7"]},  # legal follow!
        {"pos": 2, "kind": "Bomb", "rank": "8", "cards": ["S8", "H8", "C8", "D8"]},  # bomb over Single!
        {"pos": 1, "kind": "PASS", "rank": None, "cards": []},
        {"pos": 0, "kind": "Single", "rank": "A", "cards": ["SA"]},  # Jiefeng non-bomb after bomb!
        {"pos": 1, "kind": "PASS", "rank": None, "cards": []},
        {"pos": 2, "kind": "Straight", "rank": "7", "cards": ["S3", "D4", "C5", "S6", "H7"]},  # Jiefeng diff kind
        {"pos": 1, "kind": "PASS", "rank": None, "cards": []},
        # Level="5": Straight A2345 has natural rank 5 < 7 (even though level strength of 5 is 12 > 7)!
        {"pos": 0, "kind": "Straight", "rank": "5", "cards": ["SA", "S2", "C3", "D4", "S5"]},  # Jiefeng weaker Straight!
        {"pos": 1, "kind": "Straight", "rank": "8", "cards": ["S4", "C5", "D6", "S7", "H8"]},  # legal follow Straight!
        {"pos": 2, "kind": "Bomb", "rank": "9", "cards": ["S9", "S9", "H9", "C9", "D9"]},  # 5-bomb follow!
        {"pos": 1, "kind": "PASS", "rank": None, "cards": []},
        {"pos": 0, "kind": "Bomb", "rank": "T", "cards": ["ST", "HT", "CT", "DT"]},  # Jiefeng 4-bomb <= 5-bomb!
    ]
    _, hmat = encode_public_state(
        0,
        "5",
        ["D2"],
        [1, 5, 5, 0],
        [[], [], [], []],
        "Lead",
        None,
        0,
        [],
        None,
        hist_events,
    )
    offset = HISTORY_LEN - len(hist_events)
    fl_flags = [int(hmat[offset + i, 34]) for i in range(len(hist_events))]
    expected_fl = [
        1,  # 0: opening Single(K)
        0,  # 1: PASS
        0,  # 2: PASS
        1,  # 3: Jiefeng Single(3) <= Single(K)
        0,  # 4: follow Single(7) > Single(3)
        0,  # 5: follow Bomb(8) over Single(7)
        0,  # 6: PASS
        1,  # 7: Jiefeng Single(A) after Bomb
        0,  # 8: PASS
        1,  # 9: Jiefeng Straight(7) after Single
        0,  # 10: PASS
        1,  # 11: Jiefeng Straight(5) <= Straight(7) at level=5!
        0,  # 12: follow Straight(8) > Straight(5)
        0,  # 13: follow 5-Bomb(9) over Straight(8)
        0,  # 14: PASS
        1,  # 15: Jiefeng 4-Bomb(T) <= 5-Bomb(9)
    ]
    assert fl_flags == expected_fl


def test_defensive_input_validation_partner_mode_and_missing_ranks() -> None:
    hand = ["SA", "S2", "C7", "D7"]
    hands_4 = [hand, ["H3", "H4"], ["C8", "D8"], ["S9", "C9"]]
    p4 = [[], [], [], []]
    state_ok, _ = encode_public_state(0, "5", hand, [4, 2, 2, 2], p4, "Lead", None, 0, [], None, [])

    # 1. partner_mode strict validation: reject bool and float, accept int 0/1, np.int64, and exact strings
    for bad_pm in (True, False, 0.0, 1.0, 2, -1, "unknown"):
        with pytest.raises(ValueError, match="invalid partner_mode"):
            encode_privileged_full_state(0, "5", hands_4, bad_pm, state_ok)  # type: ignore[arg-type]
    for good_pm, exp in (
        (0, [1.0, 0.0]),
        (1, [0.0, 1.0]),
        (np.int64(0), [1.0, 0.0]),
        (np.int32(1), [0.0, 1.0]),
        ("wild_partner", [1.0, 0.0]),
        ("self_play", [0.0, 1.0]),
    ):
        fs = encode_privileged_full_state(0, "5", hands_4, good_pm, state_ok)
        assert np.array_equal(fs[FULL_STATE_OFFSET_PARTNER_MODE : FULL_STATE_OFFSET_PARTNER_MODE + 2], exp)

    # 2. encode_public_state missing current_rank on non-free-lead:
    #    infers from BOTH list AND (54,) ndarray; raises ValueError if current_cards is None or empty!
    cur_list = ["H9", "D9"]
    cur_vec = cards_to_count_vec(cur_list, dtype=np.float32)
    s_ref, _ = encode_public_state(0, "5", hand, [4, 2, 2, 2], p4, "Pair", "9", 2, cur_list, 1, [])
    for missing_r in (None, "", "NONE", "none"):
        s_from_list, _ = encode_public_state(0, "5", hand, [4, 2, 2, 2], p4, "Pair", missing_r, 2, cur_list, 1, [])
        s_from_arr, _ = encode_public_state(0, "5", hand, [4, 2, 2, 2], p4, "Pair", missing_r, 2, cur_vec, 1, [])
        assert np.array_equal(s_from_list, s_ref)
        assert np.array_equal(s_from_arr, s_ref)
        # Ensure PASS rank slot (index 15) is NOT set!
        assert s_from_list[STATE_OFFSET_CURRENT_RANK + 15] == 0.0
        with pytest.raises(ValueError, match="current_rank is missing"):
            encode_public_state(0, "5", hand, [4, 2, 2, 2], p4, "Pair", missing_r, 2, None, 1, [])
        with pytest.raises(ValueError, match="current_rank is missing"):
            encode_public_state(0, "5", hand, [4, 2, 2, 2], p4, "Pair", missing_r, 2, [], 1, [])

    # 3. canonical_action_key, deduplicate_legal_actions, and _encode_history treat "", "NONE", "none" as missing!
    prot = frozenset()
    for missing_r in (None, "", "NONE", "none"):
        assert canonical_action_key("Pair", missing_r, ["C7", "D7"], "5", prot) == ("Pair", "7", ("7", "7"))
        ded = deduplicate_legal_actions(hand, "5", [{"index": 0, "kind": "Pair", "rank": missing_r, "cards": ["C7", "D7"]}])
        assert len(ded) == 1 and ded[0].rank == "7"
        _, hm = encode_public_state(
            0,
            "5",
            hand,
            [4, 2, 2, 2],
            p4,
            "Lead",
            None,
            0,
            [],
            None,
            [{"pos": 1, "kind": "Pair", "rank": missing_r, "cards": ["H9", "D9"]}],
        )
        # Rank "9" at level "5": nat idx 7 > lvl idx 3 -> lvl strength = 6 -> col 15 + 6 = 21 (NOT PASS col 15+15=30!)
        assert hm[-1, 15 + 6] == 1.0
        assert hm[-1, 15 + 15] == 0.0


def _reference_deduplicate_legal_actions(
    hand_cards: list[str],
    level: str,
    legal_actions: object,
) -> list[CanonicalAction]:
    """Exact pre-optimization reference algorithm for bit-exact parity verification."""
    wild = f"H{level}"
    protected = compute_protected_cards(hand_cards, level)
    raw_list = legal_actions.action_list if hasattr(legal_actions, "action_list") else legal_actions
    best_by_key: dict[tuple, tuple] = {}
    for pos, raw_act in enumerate(raw_list):  # type: ignore[arg-type]
        eng_idx, kind, rank, sorted_cards = _parse_raw_legal_action(raw_act, pos, level)
        if kind == "PASS":
            key = ("PASS", "PASS", ())
            tb = ((), eng_idx)
        elif kind == "StraightFlush":
            key = ("StraightFlush", rank, tuple(sorted(sorted_cards)))
            tb = (tuple(CARD_TIEBREAK_KEY[c] for c in sorted_cards), eng_idx)
        else:
            mapped = [
                c if (c in ("BJ", "RJ") or c == wild or c in protected) else c[1]
                for c in sorted_cards
            ]
            key = (kind, rank, tuple(sorted(mapped)))
            tb = (tuple(CARD_TIEBREAK_KEY[c] for c in sorted_cards), eng_idx)
        prev = best_by_key.get(key)
        if prev is None or tb < prev[0]:
            best_by_key[key] = (tb, eng_idx, kind, rank, sorted_cards)
    ordered_keys = sorted(best_by_key.keys(), key=_canonical_output_sort_key)
    out: list[CanonicalAction] = []
    for canon_idx, key in enumerate(ordered_keys):
        _, eng_idx, kind, rank, sorted_cards = best_by_key[key]
        out.append(CanonicalAction(canon_idx, eng_idx, kind, rank, sorted_cards, key))
    return out


def test_dedup_fastpath_bit_exact_parity_vs_reference_and_fallbacks() -> None:
    """Verify 100% bit-exact parity of optimized deduplicate_legal_actions across large leads, canaries, and fallbacks."""
    rng = random.Random(20261206)

    # 1. All 9 canary cases (dict format, tuple format, and shuffled tuple format)
    for c in load_canary_9_fixture(CANARY_JSON):
        hand = list(c["hand_cards"])
        lvl = str(c["level_label"])
        raw_dicts = c["legal_actions"]
        raw_tuples = [[a["kind"], a["rank"], list(a["cards"])] for a in raw_dicts]
        shuf_tuples = list(raw_tuples)
        rng.shuffle(shuf_tuples)
        for inp in (raw_dicts, raw_tuples, shuf_tuples):
            assert deduplicate_legal_actions(hand, lvl, inp) == _reference_deduplicate_legal_actions(hand, lvl, inp)

    # 2. 100+ real turns from tencent_room_train.jsonl INCLUDING ALL N>=1000 large double-wild leads!
    games = list(
        itertools.islice(
            iter_canonical_games(TRAIN_JSONL, allow_blind=False, manifest_path=MANIFEST_PATH),
            100,
        )
    )
    checked_regular = 0
    checked_large = 0
    for g in games:
        lvl = g["level"]
        wild_lbl = f"H{lvl}"
        hands = [list(h) for h in g["initial_hands"]]
        last_play_eng: list[object] | None = None
        for act in g["actions"]:
            p = int(act["player"])
            if act["free_lead_before"]:
                last_play_eng = None
            eng_hand = [card_to_engine(c) for c in hands[p]]
            mv = Moves()
            if last_play_eng is None:
                mv.parse_first_action(eng_hand, eng_hand.count(wild_lbl), lvl)
            else:
                mv.parse_second_action(eng_hand, eng_hand.count(wild_lbl), lvl, last_play_eng, None, None)

            if len(mv.action_list) >= 1000:
                got = deduplicate_legal_actions(hands[p], lvl, mv)
                ref = _reference_deduplicate_legal_actions(hands[p], lvl, mv)
                assert got == ref, f"Bit-exact parity failed on N={len(mv.action_list)}, lvl={lvl}"
                checked_large += 1
            elif checked_regular < 100:
                got = deduplicate_legal_actions(hands[p], lvl, mv)
                ref = _reference_deduplicate_legal_actions(hands[p], lvl, mv)
                assert got == ref
                checked_regular += 1

            if act["kind"] == "play":
                ek = kind_to_engine(str(act["combo_name"]))
                ec = [card_to_engine(c) for c in act["cards"]]
                cc = Counter(ec)
                last_play_eng = next(a for a in mv.action_list if a[0] == ek and Counter(a[2]) == cc)
                for c in act["cards"]:
                    hands[p].remove(c)

    assert checked_regular == 100
    assert checked_large >= 50  # covers all large double-wild leads including N=3226

    # 3. Fallback edge cases: Move objects, aliases ("s10", "sb", "hr"), missing ranks, jokers in TriplePlus/FourKings,
    #    mixed list/dict inputs, and >27-card synthetic hand
    joker_hand = ["BJ", "BJ", "RJ", "RJ", "S7", "H7", "C7", "ST", "HT", "CT", "D7", "D8", "D9", "DT", "DJ"]
    joker_acts = [
        ["PASS", "PASS", "PASS"],
        ["Single", "B", ["SB"]],
        ["Single", "R", ["HR"]],
        ["Pair", "B", ["SB", "SB"]],
        ["Pair", "R", ["HR", "HR"]],
        ["ThreeWithTwo", "7", ["S7", "H7", "C7", "SB", "SB"]],
        ["ThreeWithTwo", "7", ["H7", "C7", "D7", "SB", "SB"]],
        ["FourKings", "R", ["SB", "SB", "HR", "HR"]],
        ["StraightFlush", "J", ["D7", "D8", "D9", "DT", "DJ"]],
    ]
    assert deduplicate_legal_actions(joker_hand, "5", joker_acts) == _reference_deduplicate_legal_actions(
        joker_hand, "5", joker_acts
    )
    move_objs = [Move(*a) for a in joker_acts]
    assert deduplicate_legal_actions(joker_hand, "5", move_objs) == _reference_deduplicate_legal_actions(
        joker_hand, "5", move_objs
    )

    alias_acts = [
        ["Single", "10", ["s10"]],
        ["Single", "", ["DT"]],
        ["Single", "NONE", ["c10"]],
        ["Single", None, ["sb"]],
        ["Single", "R", ["hr"]],
        {"index": 5, "kind": "Pair", "rank": "none", "cards": ["S7", "d7"]},
    ]
    assert deduplicate_legal_actions(joker_hand, "5", alias_acts) == _reference_deduplicate_legal_actions(
        joker_hand, "5", alias_acts
    )

    # Synthetic >27-card hand forcing shift > 28 general fallback
    oversized_hand = list(IDX_TO_CARD[:32])
    oversized_acts = [["Single", c[1], [c]] for c in oversized_hand]
    assert deduplicate_legal_actions(oversized_hand, "2", oversized_acts) == _reference_deduplicate_legal_actions(
        oversized_hand, "2", oversized_acts
    )


def test_schema_v2_history_persistent_stats_and_action_enrichments() -> None:
    """Verify Schema v2 features: 64x38 history, first_finisher, >64 persistent stats, monotonic beat key, wild/SF/deltas."""
    # 1. Long (>64) history persistent stats, pass-void, pressure, wilds_used, remaining_after, is_valid_event
    # Build 76 synthetic events at level="5" (wild="H5") from seat 0's perspective:
    # - Events 0..63 (roll off partially before tail): 16x4 turns where seat 1 plays Singles and seats 2,3,0 pass
    # - Events 64..75 (inside 64-step tail): wild play, bomb, pass-on-bomb, and seat 2 finishing!
    long_hist: list[dict] = []
    for k in range(16):
        long_hist.append({"pos": 1, "kind": "Single", "rank": "7", "cards": ["S7"], "is_free_lead": True})
        long_hist.append({"pos": 2, "kind": "PASS", "rank": "PASS", "cards": [], "is_free_lead": False})
        long_hist.append({"pos": 3, "kind": "PASS", "rank": "PASS", "cards": [], "is_free_lead": False})
        long_hist.append({"pos": 0, "kind": "PASS", "rank": "PASS", "cards": [], "is_free_lead": False})
    # Turn 64: seat 2 (partner) plays a 4-bomb using 1 red wild H5 -> last_team_play_was_bomb=1!
    long_hist.append(
        {"pos": 2, "kind": "Bomb", "rank": "8", "cards": ["S8", "C8", "D8", "H5"], "is_free_lead": True}
    )
    # Turn 65: seat 3 passes on bomb -> pass_on_bomb[3] += 1
    long_hist.append({"pos": 3, "kind": "PASS", "rank": "PASS", "cards": [], "is_free_lead": False})
    # Turn 66: seat 0 passes on bomb -> team_consec_passes=1, pass_on_bomb[0] += 1
    long_hist.append({"pos": 0, "kind": "PASS", "rank": "PASS", "cards": [], "is_free_lead": False})
    # Turn 67: seat 1 plays 5-bomb over 4-bomb -> opp_consec_controls=1, opp_cards_since_team_play=5
    long_hist.append(
        {"pos": 1, "kind": "Bomb", "rank": "9", "cards": ["S9", "S9", "H9", "C9", "D9"], "is_free_lead": False}
    )
    # Turn 68: seat 2 passes on bomb -> team_consec_passes=2
    long_hist.append({"pos": 2, "kind": "PASS", "rank": "PASS", "cards": [], "is_free_lead": False})
    # Turn 69: seat 3 plays Pair(A) (free lead) -> opp_consec_controls=2, opp_cards=7
    long_hist.append({"pos": 3, "kind": "Pair", "rank": "A", "cards": ["SA", "DA"], "is_free_lead": True})

    # Note: 70 events total (> 64), so first 6 events roll off the 64-step history window!
    played_rel_4 = [
        [],
        ["S7"],
        ["H5"],  # 1 wild played by partner (rel=2)
        ["SA", "DA"],
    ]
    pub_counts = [10, 2, 0, 5]  # partner (rel=2) has 0 cards, next_opp (rel=1) has 2 cards
    s_vec, h_mat = encode_public_state(
        my_seat=0,
        level="5",
        my_hand=["S2", "H2", "C2", "D2", "S3", "H3", "C3", "D3", "S4", "H4"],
        public_counts_rel=pub_counts,
        played_by_rel_seat=played_rel_4,
        current_kind="Pair",
        current_rank="A",
        current_size=2,
        current_cards=["SA", "DA"],
        last_player_rel=3,
        history_events=long_hist,
        first_finisher_rel=2,
    )
    assert s_vec.shape == (582,) and h_mat.shape == (64, 38)
    # Full window of 64 events: every row has is_valid_event == 1.0
    assert np.all(h_mat[:, HIST_COL_IS_VALID_EVENT] == 1.0)
    # Event index 64 sits at row (64 - (70 - 64)) = 58: 1 wild used (0.5)
    assert np.isclose(h_mat[58, HIST_COL_WILDS_USED], 0.5, atol=1e-6)
    # Event index 69 sits at row 63: seat 3 remaining_after == pub_counts[3] == 5 -> 5/27
    assert np.isclose(h_mat[63, HIST_COL_REMAINING_AFTER], 5.0 / 27.0, atol=1e-6)
    # Event index 67 sits at row 61: seat 1 played 5 cards and didn't play after -> remaining_after == pub_counts[1] == 2 -> 2/27
    assert np.isclose(h_mat[61, HIST_COL_REMAINING_AFTER], 2.0 / 27.0, atol=1e-6)

    # First finisher one-hot at rel=2 (slot 3) & carried into privileged full_state!
    assert np.array_equal(
        s_vec[STATE_OFFSET_FIRST_FINISHER : STATE_OFFSET_FIRST_FINISHER + 5],
        np.array([0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32),
    )
    fs = encode_privileged_full_state(
        0, "5", [["S2"], ["S3", "H3"], [], ["S4"]], 1, s_vec
    )
    ff_in_full = FULL_STATE_OFFSET_PUBLIC_SUMMARY + (STATE_OFFSET_FIRST_FINISHER - STATE_PUBLIC_SUMMARY_OFFSET)
    assert np.array_equal(fs[ff_in_full : ff_in_full + 5], s_vec[STATE_OFFSET_FIRST_FINISHER : STATE_OFFSET_FIRST_FINISHER + 5])

    # Persistent stats MUST reflect all 70 events (including the 6 events before the 64-step window!):
    # Seat 1 (rel=1): 16 Singles + 1 5-bomb = 17 plays, 16 free leads, 16 singles, 1 bomb5p
    sb1 = STATE_OFFSET_SEAT_STATS + 1 * SEAT_STAT_DIM
    assert np.isclose(s_vec[sb1 + 0], 17.0 / 20.0, atol=1e-6)
    assert np.isclose(s_vec[sb1 + 2], 16.0 / 10.0, atol=1e-6)
    assert np.isclose(s_vec[sb1 + 3], 16.0 / 15.0, atol=1e-6)
    assert np.isclose(s_vec[sb1 + 8], 1.0 / 4.0, atol=1e-6)
    # Seat 2 (rel=2): 1 wild played -> sb2 + 11 == 0.5, 1 bomb4 -> sb2 + 7 == 0.25
    sb2 = STATE_OFFSET_SEAT_STATS + 2 * SEAT_STAT_DIM
    assert np.isclose(s_vec[sb2 + 7], 1.0 / 4.0, atol=1e-6)
    assert np.isclose(s_vec[sb2 + 11], 0.5, atol=1e-6)
    # Pass-void: seat 0 passed 16 times on Single and 1 time on Bomb!
    pb0 = STATE_OFFSET_PASS_VOID + 0 * SEAT_PASS_VOID_DIM
    assert np.isclose(s_vec[pb0 + 0], 16.0 / 8.0, atol=1e-6)
    assert np.isclose(s_vec[pb0 + 3], 1.0 / 4.0, atol=1e-6)
    # Pressure flags
    assert np.isclose(s_vec[STATE_COL_OPP_CONSEC_CONTROLS], 2.0 / 8.0, atol=1e-6)
    assert np.isclose(s_vec[STATE_COL_TEAM_CONSEC_PASSES], 2.0 / 6.0, atol=1e-6)
    assert np.isclose(s_vec[STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY], 7.0 / 20.0, atol=1e-6)
    assert s_vec[STATE_COL_LAST_TEAM_PLAY_WAS_BOMB] == 1.0
    assert s_vec[STATE_COL_ANY_OPP_LE2] == 1.0
    assert s_vec[STATE_COL_ANY_OPP_EQ1] == 0.0
    assert s_vec[STATE_COL_PARTNER_LE2] == 0.0  # partner has 0 cards, NOT in 1..2!

    # Auto-inferred first_finisher_rel when omitted: unique zero seat (rel=2)
    s_auto, _ = encode_public_state(
        my_seat=0,
        level="5",
        my_hand=["S2", "H2", "C2", "D2", "S3", "H3", "C3", "D3", "S4", "H4"],
        public_counts_rel=pub_counts,
        played_by_rel_seat=played_rel_4,
        current_kind="Pair",
        current_rank="A",
        current_size=2,
        current_cards=["SA", "DA"],
        last_player_rel=3,
        history_events=long_hist,
    )
    assert np.array_equal(s_auto, s_vec)

    # 2. Monotonic beat key strict ordering: PASS < non-bomb < 4B < 5B < SF < 6B < 7B < 8B < FK
    # Use a synthetic hand holding cards for every bomb tier at level="5"
    tier_hand = (
        ["BJ", "BJ", "RJ", "RJ"]
        + ["S2", "S2", "H2", "H2", "C2", "C2", "D2", "D2"]  # 8 copies of 2 (4B..8B!)
        + ["S6", "S7", "S8", "S9", "ST"]  # SF(T)
        + ["SA"]
    )
    tier_raw = [
        ["PASS", "PASS", []],
        ["Single", "2", ["S2"]],
        ["Single", "A", ["SA"]],
        ["Single", "RJ", ["RJ"]],
        ["Bomb", "2", ["S2", "H2", "C2", "D2"]],
        ["Bomb", "2", ["S2", "S2", "H2", "C2", "D2"]],
        ["StraightFlush", "T", ["S6", "S7", "S8", "S9", "ST"]],
        ["Bomb", "2", ["S2", "S2", "H2", "H2", "C2", "D2"]],
        ["Bomb", "2", ["S2", "S2", "H2", "H2", "C2", "C2", "D2"]],
        ["Bomb", "2", ["S2", "S2", "H2", "H2", "C2", "C2", "D2", "D2"]],
        ["FourKings", "RJ", ["BJ", "BJ", "RJ", "RJ"]],
    ]
    tier_canon = deduplicate_legal_actions(tier_hand, "5", tier_raw)
    tier_mat = encode_actions_vectorized(tier_hand, "5", tier_canon, [18, 10, 10, 10], "Single")
    keys_ordered: list[float] = []
    for k, r, cs in tier_raw:
        idx = match_human_action_to_canonical(k, r, cs, "5", tier_hand, tier_canon)
        assert idx >= 0
        keys_ordered.append(float(tier_mat[idx, ACTION_COL_MONOTONIC_BEAT_KEY]))
    assert keys_ordered[0] == 0.0
    assert keys_ordered[-1] == 1.0
    for a, b in zip(keys_ordered, keys_ordered[1:]):
        assert a < b, f"Monotonic beat key not strictly increasing: {keys_ordered}"

    # 3. Wild-bomb breaking, nonbomb_wild_waste, hand-structure deltas, control cards (incl. level='A'), and endgame flags
    wb_hand = ["S7", "H7", "C7", "H2", "S9", "D9", "SA", "BJ", "RJ", "S2"]  # level="2" -> H2 wild, S2 non-wild level
    wb_raw = [
        ["Single", "7", ["S7"]],               # breaks 3+1 wild bomb of 7s! 7s go 3->2 (delta_triple=-1, delta_pair=+1)
        ["Pair", "9", ["S9", "D9"]],           # intact pair play, keeps 3+1 wild bomb intact! (delta_pair=-1)
        ["Pair", "A", ["SA", "H2"]],           # wastes wild on non-bomb, spends SA control card!
        ["Bomb", "7", ["S7", "H7", "C7", "H2"]],  # bomb play -> NOT breaking wild bomb, NOT waste!
    ]
    wb_canon = deduplicate_legal_actions(wb_hand, "2", wb_raw)
    # Free lead with next_opp==1, partner==2
    wb_mat = encode_actions_vectorized(wb_hand, "2", wb_canon, [10, 1, 2, 5], "Lead")
    idx_s7 = match_human_action_to_canonical("Single", "7", ["S7"], "2", wb_hand, wb_canon)
    idx_p9 = match_human_action_to_canonical("Pair", "9", ["S9", "D9"], "2", wb_hand, wb_canon)
    idx_pa = match_human_action_to_canonical("Pair", "A", ["SA", "H2"], "2", wb_hand, wb_canon)
    idx_b7 = match_human_action_to_canonical("Bomb", "7", ["S7", "H7", "C7", "H2"], "2", wb_hand, wb_canon)

    assert wb_mat[idx_s7, ACTION_COL_WILD_BOMB4P_BEFORE] == 0.25
    assert wb_mat[idx_s7, ACTION_COL_WILD_BOMB4P_AFTER] == 0.0
    assert wb_mat[idx_s7, ACTION_COL_BREAKS_WILD_BOMB_OR_SF] == 1.0
    assert wb_mat[idx_s7, ACTION_COL_NONBOMB_WILD_WASTE] == 0.0
    assert np.isclose(wb_mat[idx_s7, ACTION_COL_DELTA_TRIPLE_RANKS], -1.0 / 4.0, atol=1e-6)
    assert np.isclose(wb_mat[idx_s7, ACTION_COL_DELTA_PAIR_RANKS], 1.0 / 6.0, atol=1e-6)
    assert wb_mat[idx_s7, ACTION_COL_OPP_EQ1_FREE_SINGLE] == 1.0
    assert wb_mat[idx_s7, ACTION_COL_PARTNER_EQ1_FREE_SINGLE] == 0.0
    assert wb_mat[idx_p9, ACTION_COL_PARTNER_EQ2_FREE_PAIR] == 1.0
    assert wb_mat[idx_p9, ACTION_COL_BREAKS_WILD_BOMB_OR_SF] == 0.0
    assert wb_mat[idx_pa, ACTION_COL_BREAKS_WILD_BOMB_OR_SF] == 1.0
    assert wb_mat[idx_pa, ACTION_COL_NONBOMB_WILD_WASTE] == 0.5
    assert wb_mat[idx_b7, ACTION_COL_BREAKS_WILD_BOMB_OR_SF] == 0.0
    assert wb_mat[idx_b7, ACTION_COL_NONBOMB_WILD_WASTE] == 0.0
    # Control cards at level="2": RJ(1) + BJ(1) + non-wild 2s(S2=1) + Aces(SA=1) = 4
    # Playing Pair(A) = [SA, H2] spends SA (1 control card), leaving 3 -> after=3/8, spent=1/4!
    assert np.isclose(wb_mat[idx_pa, ACTION_COL_AFTER_CONTROL_CARDS], 3.0 / 8.0, atol=1e-6)
    assert np.isclose(wb_mat[idx_pa, ACTION_COL_SPENT_CONTROL_CARDS], 1.0 / 4.0, atol=1e-6)

    # Control cards at level="A": SA is BOTH level and Ace -> MUST NOT double-count!
    lvl_a_hand = ["SA", "HA", "BJ", "S5"]  # SA=non-wild level/Ace (1), HA=wild (excluded), BJ=1 -> total ctrl = 2
    lvl_a_canon = deduplicate_legal_actions(lvl_a_hand, "A", [["Single", "A", ["SA"]], ["Single", "5", ["S5"]]])
    lvl_a_mat = encode_actions_vectorized(lvl_a_hand, "A", lvl_a_canon, [4, 5, 1, 5], "Lead")
    idx_sa_a = match_human_action_to_canonical("Single", "A", ["SA"], "A", lvl_a_hand, lvl_a_canon)
    assert np.isclose(lvl_a_mat[idx_sa_a, ACTION_COL_AFTER_CONTROL_CARDS], 1.0 / 8.0, atol=1e-6)
    assert np.isclose(lvl_a_mat[idx_sa_a, ACTION_COL_SPENT_CONTROL_CARDS], 1.0 / 4.0, atol=1e-6)
    assert lvl_a_mat[idx_sa_a, ACTION_COL_PARTNER_EQ1_FREE_SINGLE] == 1.0

    # ACTION_COL_ONLY_BOMB_RESPONSE: 1.0 on follow when only PASS + Bomb(s) exist; 0.0 if non-bomb follow exists
    ob_canon = deduplicate_legal_actions(
        wb_hand, "2", [["PASS", "PASS", []], ["Bomb", "7", ["S7", "H7", "C7", "H2"]]]
    )
    ob_mat = encode_actions_vectorized(wb_hand, "2", ob_canon, [10, 5, 5, 5], "Pair")
    assert np.all(ob_mat[:, ACTION_COL_ONLY_BOMB_RESPONSE] == 1.0)
    ob_mat_mixed = encode_actions_vectorized(wb_hand, "2", wb_canon, [10, 5, 5, 5], "Pair")
    assert np.all(ob_mat_mixed[:, ACTION_COL_ONLY_BOMB_RESPONSE] == 0.0)
    ob_mat_pass_only = encode_actions_vectorized(
        wb_hand, "2", deduplicate_legal_actions(wb_hand, "2", [["PASS", "PASS", []]]), [10, 5, 5, 5], "Pair"
    )
    assert np.all(ob_mat_pass_only[:, ACTION_COL_ONLY_BOMB_RESPONSE] == 0.0)




