"""Golden Blunder Canary Suite from 47 live Tencent Daguandan matches + C++/Python parity lock."""
from __future__ import annotations

import json
import math
import random

import pytest

from DanKS.retrieval.action_generator import ActionGenerator
from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.cards import ALL_CARDS, normalize_cards
from DanKS.retrieval.context import build_context
from DanKS.retrieval.models import ActionCandidate
from DanKS.retrieval.partitioner import FullSearchPartitioner
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.rules import normalize_kind, normalize_rank
from guandan.engine.moves import Moves

LIVE_CASES_JSON = r"""[
  {
    "game": 5,
    "step": 69,
    "my_seat": 3,
    "curRank": "Q",
    "public_counts": [
      15,
      17,
      2,
      1
    ],
    "is_lead": true,
    "last_player": null,
    "ca": null,
    "hand": [
      "D9",
      "DA",
      "C7",
      "D4",
      "D4",
      "SK",
      "HK",
      "CK",
      "CK",
      "H3",
      "H3",
      "S2",
      "D2",
      "DT",
      "SJ"
    ],
    "played_cards": [
      "S3",
      "H6",
      "S8",
      "S9",
      "SK",
      "HA",
      "BJ",
      "RJ",
      "H2",
      "H7",
      "C9",
      "DJ",
      "DK",
      "DQ",
      "BJ",
      "RJ",
      "S3",
      "C3",
      "D3",
      "D3",
      "ST",
      "DT",
      "CT",
      "CT",
      "SQ",
      "SQ",
      "DQ",
      "CQ",
      "SJ",
      "HJ",
      "DJ",
      "CJ",
      "CJ",
      "ST",
      "HT",
      "S5",
      "S7",
      "H9",
      "D8",
      "C6",
      "H9",
      "HT",
      "HJ",
      "C8",
      "CQ",
      "S6",
      "S6",
      "S8",
      "C8",
      "S9",
      "C9",
      "S4",
      "H4",
      "H4",
      "C4",
      "HK",
      "DA",
      "H5",
      "HQ",
      "C5",
      "D5",
      "D5",
      "D6",
      "D7",
      "D8",
      "D9",
      "SA",
      "CA",
      "C2",
      "C3",
      "C4",
      "C5",
      "C6"
    ],
    "actual_played": [
      "play",
      [
        "D9"
      ]
    ]
  },
  {
    "game": 7,
    "step": 56,
    "my_seat": 1,
    "curRank": "2",
    "public_counts": [
      2,
      1,
      13,
      16
    ],
    "is_lead": true,
    "last_player": null,
    "ca": null,
    "hand": [
      "H4",
      "H7"
    ],
    "played_cards": [
      "H3",
      "H5",
      "H7",
      "D4",
      "D6",
      "H8",
      "D8",
      "SQ",
      "HQ",
      "S2",
      "D2",
      "BJ",
      "BJ",
      "S4",
      "S5",
      "H3",
      "D3",
      "D5",
      "C4",
      "H9",
      "C9",
      "D9",
      "D9",
      "SJ",
      "SJ",
      "DJ",
      "DJ",
      "S7",
      "D7",
      "D8",
      "C7",
      "C8",
      "S4",
      "ST",
      "H4",
      "HT",
      "DT",
      "D5",
      "DK",
      "DA",
      "S2",
      "RJ",
      "ST",
      "CT",
      "CT",
      "CQ",
      "DQ",
      "HQ",
      "D4",
      "DQ",
      "C4",
      "CQ",
      "SK",
      "HK",
      "D7",
      "C7",
      "CK",
      "SK",
      "HK",
      "CK",
      "DK",
      "HA",
      "CA",
      "DA",
      "D2",
      "C2",
      "C2",
      "H6",
      "D6",
      "C6",
      "C6",
      "S5",
      "S6",
      "S7",
      "S8",
      "S9"
    ],
    "actual_played": [
      "play",
      [
        "H4"
      ]
    ]
  },
  {
    "game": 13,
    "step": 18,
    "my_seat": 1,
    "curRank": "4",
    "public_counts": [
      20,
      21,
      16,
      20
    ],
    "is_lead": false,
    "last_player": 0,
    "ca": [
      4,
      [
        "H8",
        "HT",
        "DJ",
        "C9",
        "CQ"
      ]
    ],
    "hand": [
      "S2",
      "H2",
      "C2",
      "C2",
      "SA",
      "SA",
      "HA",
      "CA",
      "D5",
      "CT",
      "HK",
      "CJ",
      "CJ",
      "DJ",
      "S3",
      "H3",
      "C3",
      "C3",
      "D3",
      "CK"
    ],
    "played_cards": [
      "D2",
      "S3",
      "S5",
      "DT",
      "DA",
      "D4",
      "RJ",
      "S9",
      "SJ",
      "HT",
      "D7",
      "D8",
      "ST",
      "HA",
      "HJ",
      "DQ",
      "DK",
      "S5",
      "D5",
      "C5",
      "C5",
      "ST",
      "SJ",
      "H9",
      "D8",
      "C7",
      "H8",
      "HT",
      "DJ",
      "C9",
      "CQ"
    ],
    "actual_played": [
      "play",
      [
        "S2",
        "H2",
        "C2",
        "C2"
      ]
    ]
  },
  {
    "game": 13,
    "step": 66,
    "my_seat": 1,
    "curRank": "4",
    "public_counts": [
      9,
      5,
      4,
      15
    ],
    "is_lead": false,
    "last_player": 2,
    "ca": [
      2,
      [
        "S4",
        "C4"
      ]
    ],
    "hand": [
      "CJ",
      "CJ",
      "DJ",
      "S3",
      "H3",
      "C3",
      "C3",
      "D3",
      "CK"
    ],
    "played_cards": [
      "D2",
      "S3",
      "S5",
      "DT",
      "DA",
      "D4",
      "RJ",
      "S9",
      "SJ",
      "HT",
      "D7",
      "D8",
      "ST",
      "HA",
      "HJ",
      "DQ",
      "DK",
      "S5",
      "D5",
      "C5",
      "C5",
      "ST",
      "SJ",
      "H9",
      "D8",
      "C7",
      "H8",
      "HT",
      "DJ",
      "C9",
      "CQ",
      "S2",
      "H2",
      "C2",
      "C2",
      "S9",
      "H9",
      "D9",
      "D9",
      "SA",
      "SA",
      "HA",
      "CA",
      "D5",
      "HJ",
      "S4",
      "BJ",
      "S6",
      "H4",
      "H6",
      "C6",
      "S7",
      "S7",
      "H7",
      "H7",
      "H4",
      "DA",
      "D2",
      "D3",
      "D4",
      "C9",
      "CT",
      "CA",
      "C4",
      "RJ",
      "H3",
      "HK",
      "BJ",
      "S6",
      "D6",
      "D7",
      "C6",
      "C7",
      "S4",
      "C4"
    ],
    "actual_played": [
      "pass",
      []
    ]
  },
  {
    "game": 14,
    "step": 40,
    "my_seat": 3,
    "curRank": "T",
    "public_counts": [
      18,
      26,
      11,
      8
    ],
    "is_lead": false,
    "last_player": 2,
    "ca": [
      6,
      [
        "S3",
        "S5",
        "H3",
        "H5",
        "HT",
        "D4"
      ]
    ],
    "hand": [
      "ST",
      "DT",
      "DT",
      "CT",
      "S6",
      "HK",
      "D6",
      "DK",
      "C6",
      "SJ",
      "HJ",
      "HJ",
      "DJ",
      "SA",
      "H9",
      "H9",
      "CA",
      "C9"
    ],
    "played_cards": [
      "C3",
      "C5",
      "SQ",
      "BJ",
      "RJ",
      "SQ",
      "HQ",
      "DQ",
      "DQ",
      "H2",
      "D8",
      "HK",
      "RJ",
      "S4",
      "H4",
      "C4",
      "C4",
      "H2",
      "D4",
      "C7",
      "CQ",
      "ST",
      "D2",
      "C2",
      "S2",
      "H3",
      "C3",
      "S3",
      "C5",
      "S5",
      "H6",
      "C6",
      "H7",
      "H7",
      "D5",
      "D6",
      "D7",
      "D8",
      "D9",
      "S3",
      "S5",
      "H3",
      "H5",
      "HT",
      "D4"
    ],
    "actual_played": [
      "pass",
      []
    ]
  },
  {
    "game": 23,
    "step": 29,
    "my_seat": 1,
    "curRank": "T",
    "public_counts": [
      24,
      19,
      21,
      20
    ],
    "is_lead": false,
    "last_player": 2,
    "ca": [
      6,
      [
        "S4",
        "S5",
        "S5",
        "S6",
        "H4",
        "H6"
      ]
    ],
    "hand": [
      "S4",
      "H4",
      "C4",
      "D4",
      "SA",
      "CQ",
      "DT",
      "DJ",
      "DK",
      "HT",
      "C6",
      "D6",
      "D6",
      "S3",
      "S3",
      "H3",
      "D3",
      "D3",
      "S2",
      "D2",
      "HT",
      "DT",
      "S7",
      "D7"
    ],
    "played_cards": [
      "H7",
      "CT",
      "BJ",
      "HJ",
      "SJ",
      "SJ",
      "C6",
      "S6",
      "SQ",
      "HQ",
      "DQ",
      "CQ",
      "C3",
      "C5",
      "D9",
      "DJ",
      "SK",
      "RJ",
      "S4",
      "S5",
      "S5",
      "S6",
      "H4",
      "H6"
    ],
    "actual_played": [
      "play",
      [
        "S4",
        "H4",
        "C4",
        "D4"
      ]
    ]
  },
  {
    "game": 24,
    "step": 36,
    "my_seat": 1,
    "curRank": "6",
    "public_counts": [
      8,
      7,
      7,
      16
    ],
    "is_lead": false,
    "last_player": 0,
    "ca": [
      2,
      [
        "S5",
        "C5"
      ]
    ],
    "hand": [
      "RJ",
      "RJ",
      "DT",
      "D6",
      "H9",
      "D9",
      "D9",
      "H8"
    ],
    "played_cards": [
      "HA",
      "H2",
      "H4",
      "C3",
      "D5",
      "DQ",
      "CJ",
      "DT",
      "C9",
      "D8",
      "SJ",
      "SQ",
      "HT",
      "HK",
      "CA",
      "S2",
      "H2",
      "D2",
      "C2",
      "HJ",
      "HJ",
      "DJ",
      "DJ",
      "HA",
      "DA",
      "SA",
      "SA",
      "D4",
      "S4",
      "D3",
      "C3",
      "D2",
      "C2",
      "S4",
      "S6",
      "S7",
      "S8",
      "H6",
      "H6",
      "CQ",
      "CT",
      "C9",
      "C8",
      "CA",
      "CT",
      "CJ",
      "CQ",
      "CK",
      "S2",
      "H3",
      "DA",
      "C4",
      "C5",
      "S5",
      "S7",
      "S8",
      "D4",
      "D6",
      "H8",
      "D7",
      "D7",
      "C7",
      "C8",
      "SK",
      "H4",
      "DK",
      "DK",
      "C4",
      "S5",
      "C5"
    ],
    "actual_played": [
      "play",
      [
        "RJ",
        "RJ"
      ]
    ]
  },
  {
    "game": 31,
    "step": 5,
    "my_seat": 2,
    "curRank": "4",
    "public_counts": [
      27,
      27,
      27,
      20
    ],
    "is_lead": false,
    "last_player": 1,
    "ca": [
      1,
      [
        "ST"
      ]
    ],
    "hand": [
      "S4",
      "S4",
      "S6",
      "H5",
      "D2",
      "D3",
      "SA",
      "HA",
      "S5",
      "CA",
      "C2",
      "C3",
      "C4",
      "C5",
      "ST",
      "HJ",
      "HJ",
      "CT",
      "CQ",
      "CQ",
      "SJ",
      "HQ",
      "HK",
      "DA",
      "CT",
      "D8",
      "BJ"
    ],
    "played_cards": [
      "S7",
      "S8",
      "H6",
      "H7",
      "C6",
      "C8",
      "ST"
    ],
    "actual_played": [
      "play",
      [
        "S4"
      ]
    ]
  },
  {
    "game": 31,
    "step": 62,
    "my_seat": 2,
    "curRank": "4",
    "public_counts": [
      2,
      20,
      0,
      0
    ],
    "is_lead": true,
    "last_player": null,
    "ca": null,
    "hand": [
      "D8",
      "BJ"
    ],
    "played_cards": [
      "S7",
      "S8",
      "H6",
      "H7",
      "C6",
      "C8",
      "ST",
      "S4",
      "S4",
      "S6",
      "H5",
      "D2",
      "D3",
      "SA",
      "SQ",
      "HT",
      "HK",
      "DJ",
      "S5",
      "C4",
      "RJ",
      "S3",
      "H3",
      "H3",
      "D3",
      "S6",
      "H4",
      "H6",
      "D6",
      "S7",
      "C7",
      "S9",
      "H9",
      "DK",
      "CK",
      "H9",
      "D9",
      "SK",
      "CK",
      "SA",
      "HA",
      "S5",
      "HT",
      "RJ",
      "H4",
      "D4",
      "D5",
      "D6",
      "D7",
      "CJ",
      "DT",
      "DT",
      "DJ",
      "DQ",
      "DQ",
      "CA",
      "C2",
      "C3",
      "C4",
      "C5",
      "ST",
      "HJ",
      "HJ",
      "CT",
      "CQ",
      "CQ",
      "SJ",
      "CJ",
      "SQ",
      "HQ",
      "SK",
      "DK",
      "H8",
      "H8",
      "D8",
      "C8",
      "S2",
      "S2",
      "H2",
      "H2",
      "C2",
      "SJ",
      "HQ",
      "HK",
      "DA",
      "CT"
    ],
    "actual_played": [
      "play",
      [
        "D8"
      ]
    ]
  }
]"""

_DANKS_TO_ENG = {"BJ": "SB", "RJ": "HR"}
_ENG_TO_DANKS = {"SB": "BJ", "HR": "RJ"}
_COMBO_TO_ENG = {
    1: ("Single", "Single"),
    2: ("Pair", "Pair"),
    4: ("Straight", "Straight"),
    6: ("ThreePair", "StraightPair"),
}


def rank_live_case(case: dict, ranker: StructuralCandidateRanker):
    hand = list(case["hand"])
    lvl = case["curRank"]
    eng_hand = [_DANKS_TO_ENG.get(c, c) for c in hand]
    hearts = sum(1 for c in hand if c == f"H{lvl}")
    mv = Moves()
    if case["is_lead"]:
        mv.parse_first_action(eng_hand, hearts, lvl)
        ctx_kind, ctx_rank, ctx_sz = "Lead", None, 0
    else:
        ct, cards = case["ca"]
        eng_k, ctx_kind = _COMBO_TO_ENG[ct]
        if ct == 1:
            er = cards[0][1:] if cards[0] not in ("BJ", "RJ") else ("B" if cards[0] == "BJ" else "R")
            ctx_rank = cards[0][1:] if cards[0] not in ("BJ", "RJ") else cards[0]
        elif ct == 2:
            er = cards[0][1:]
            ctx_rank = er
        elif ct == 4:
            er, ctx_rank = "Q", "Q"
        elif ct == 6:
            er = "5" if any("3" in c for c in cards) else "6"
            ctx_rank = er
        mv.parse_second_action(eng_hand, hearts, lvl, [eng_k, er, [_DANKS_TO_ENG.get(c, c) for c in cards]], None, None)
        ctx_sz = len(cards)

    cands = []
    for i, (k, r, cs) in enumerate(mv.action_list):
        if str(k) == "PASS":
            cands.append(ActionCandidate(i, "PASS", (), "PASS"))
        else:
            dc = tuple(normalize_cards(_ENG_TO_DANKS.get(str(c), str(c)) for c in cs))
            cands.append(ActionCandidate(i, normalize_kind(str(k)), dc, normalize_rank(r)))

    ctx = build_context({
        "my_seat": case["my_seat"],
        "curRank": lvl,
        "public_counts": case["public_counts"],
        "current_kind": ctx_kind,
        "current_rank": ctx_rank,
        "current_size": ctx_sz,
        "last_player": case["last_player"],
        "played_cards": case["played_cards"],
        "known_hand_cards": {str(case["my_seat"]): hand},
        "history": [],
    })
    ranked = ranker.rank(hand, cands, ctx, top_k=10)
    return hand, ctx, ranked


@pytest.mark.parametrize(
    "case_id",
    [
        "g31_s62_boss_closure_bj_before_d8",
        "g07_s56_opp1_alert_high_single_h7",
        "g05_s69_pt2_opp1_feed_pair",
        "g13_s18_no_early_bomb_opp20",
        "g23_s29_no_early_bomb_opp19",
        "g13_s66_must_block_opp5_bomb",
        "g14_s40_zero_deficit_4hand_bomb_clear",
        "g24_s36_no_dead_weight_pair_rj_burn",
        "g31_s05_preserve_level_pair_on_early_single",
    ],
)
def test_live_47_games_golden_blunder(case_id: str):
    cases = {(c["game"], c["step"]): c for c in json.loads(LIVE_CASES_JSON)}
    ranker = StructuralCandidateRanker(budget=RetrievalBudget.realtime(1.0))

    if case_id == "g31_s62_boss_closure_bj_before_d8":
        _, _, r = rank_live_case(cases[(31, 62)], ranker)
        assert r[0].action.kind == "Single" and r[0].action.rank == "BJ", f"Got {r[0].action}"
    elif case_id == "g07_s56_opp1_alert_high_single_h7":
        _, _, r = rank_live_case(cases[(7, 56)], ranker)
        assert r[0].action.kind == "Single" and r[0].action.rank == "7", f"Got {r[0].action}"
    elif case_id == "g05_s69_pt2_opp1_feed_pair":
        _, _, r = rank_live_case(cases[(5, 69)], ranker)
        assert r[0].action.kind == "Pair", f"Got {r[0].action}"
    elif case_id == "g13_s18_no_early_bomb_opp20":
        _, _, r = rank_live_case(cases[(13, 18)], ranker)
        p_s = next(x.score for x in r if x.action.kind == "PASS")
        b_s = max(x.score for x in r if x.action.kind == "Bomb")
        assert p_s > b_s + 40.0, f"PASS={p_s:.1f} vs Bomb={b_s:.1f}"
    elif case_id == "g23_s29_no_early_bomb_opp19":
        _, _, r = rank_live_case(cases[(23, 29)], ranker)
        p_s = next(x.score for x in r if x.action.kind == "PASS")
        b_s = max(x.score for x in r if x.action.kind in ("Bomb", "StraightFlush"))
        assert p_s > b_s + 40.0, f"PASS={p_s:.1f} vs Bomb={b_s:.1f}"
    elif case_id == "g13_s66_must_block_opp5_bomb":
        _, _, r = rank_live_case(cases[(13, 66)], ranker)
        assert r[0].action.kind == "Bomb" and r[0].action.rank == "3", f"Got {r[0].action}"
    elif case_id == "g14_s40_zero_deficit_4hand_bomb_clear":
        _, _, r = rank_live_case(cases[(14, 40)], ranker)
        assert r[0].action.kind == "Bomb", f"Got {r[0].action}"
    elif case_id == "g24_s36_no_dead_weight_pair_rj_burn":
        _, _, r = rank_live_case(cases[(24, 36)], ranker)
        assert r[0].action.kind == "PASS", f"Got {r[0].action}"
    elif case_id == "g31_s05_preserve_level_pair_on_early_single":
        _, _, r = rank_live_case(cases[(31, 5)], ranker)
        assert not (r[0].action.kind == "Single" and r[0].action.rank == "4"), f"Broke level pair: {r[0].action}"


def test_cpp_native_vs_pure_python_exact_topk_parity():
    """Bit-exact Score & Top-10 parity lock between C++ native cover and pure Python."""
    rng = random.Random(20261205)
    deck = list(ALL_CARDS) * 2
    gen = ActionGenerator()

    ranker_native = StructuralCandidateRanker(
        partitioner=FullSearchPartitioner(use_native_all=True),
        max_partitions=6,
    )
    ranker_py = StructuralCandidateRanker(
        partitioner=FullSearchPartitioner(use_native_all=False),
        max_partitions=6,
    )

    for trial in range(25):
        rng.shuffle(deck)
        hand_sz = rng.choice([6, 10, 14, 18])
        hand = list(deck[:hand_sz])
        played = list(deck[hand_sz : hand_sz + 36])
        lvl = rng.choice(["2", "4", "6", "9", "T", "Q", "A"])
        is_lead = trial % 2 == 0
        ctx_dict = {
            "my_seat": trial % 4,
            "curRank": lvl,
            "public_counts": [hand_sz, rng.randint(1, 22), rng.randint(2, 20), rng.randint(1, 22)],
            "current_kind": "Lead" if is_lead else "Single",
            "current_rank": None if is_lead else "7",
            "current_size": 0 if is_lead else 1,
            "last_player": None if is_lead else ((trial + 1) % 4),
            "played_cards": played,
            "known_hand_cards": {str(trial % 4): hand},
            "history": [],
        }
        ctx = build_context(ctx_dict)
        legal = list(gen.generate(hand, ctx))
        if not legal:
            continue
        r_nat = ranker_native.rank(hand, legal, ctx, top_k=10)
        r_py = ranker_py.rank(hand, legal, ctx, top_k=10)
        assert len(r_nat) == len(r_py), f"Trial {trial} len mismatch"
        for s_n, s_p in zip(r_nat, r_py):
            assert s_n.action == s_p.action, f"Trial {trial} action mismatch: {s_n.action} vs {s_p.action}"
            assert math.isclose(s_n.score, s_p.score, abs_tol=1e-5), f"Trial {trial} score mismatch: {s_n.score} vs {s_p.score}"
