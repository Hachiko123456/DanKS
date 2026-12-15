"""Single source of truth for DanKS v4 schema dimensions, card/rank/kind indices, and precomputed tables.

Canonical 54-card natural layout:
  - Suits: ``S=0, H=1, C=2, D=3``
  - Natural ranks: ``2, 3, 4, 5, 6, 7, 8, 9, T, J, Q, K, A`` (``0..12``)
  - Card indices: ``0..51 = suit * 13 + rank``, ``52 = BJ``, ``53 = RJ``

Dual-coordinate level-aligned layout (via ``LEVEL_PERMS[lvl_idx]``):
  - For each suit ``s in 0..3``, the 12 non-level ranks sit in ascending natural
    order in slots ``s*13 + 0 .. s*13 + 11``, and the level card sits at slot
    ``s*13 + 12``. Slots ``52`` and ``53`` remain ``BJ`` and ``RJ``.
  - Consequently, slot ``25`` (``1*13 + 12``) is ALWAYS the red-heart wild card
    ``H{level}`` across all 13 levels.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

SCHEMA_VERSION: str = "danks_v4_schema_v2"

# ---------------------------------------------------------------------------
# Core Card, Suit, Rank, and Action-Kind Vocabularies
# ---------------------------------------------------------------------------

SUITS: tuple[str, ...] = ("S", "H", "C", "D")
SUIT_TO_IDX: dict[str, int] = {s: i for i, s in enumerate(SUITS)}

NATURAL_RANKS: tuple[str, ...] = (
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "T",
    "J",
    "Q",
    "K",
    "A",
)
RANK_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(NATURAL_RANKS)}
LEVEL_TO_IDX: dict[str, int] = RANK_TO_IDX
NUM_LEVELS: int = len(NATURAL_RANKS)  # 13

ALL_RANKS: tuple[str, ...] = (*NATURAL_RANKS, "BJ", "RJ", "PASS")
ALL_RANK_TO_IDX: dict[str, int] = {r: i for i, r in enumerate(ALL_RANKS)}
RANK_DIM: int = len(ALL_RANKS)  # 16
ACE_RANK_IDX: int = 12
BJ_RANK_IDX: int = 13
RJ_RANK_IDX: int = 14
PASS_RANK_IDX: int = 15

IDX_TO_CARD: tuple[str, ...] = tuple(f"{s}{r}" for s in SUITS for r in NATURAL_RANKS) + (
    "BJ",
    "RJ",
)
CARD_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(IDX_TO_CARD)}
CARD_DIM: int = len(IDX_TO_CARD)  # 54
BJ_CARD_IDX: int = 52
RJ_CARD_IDX: int = 53
HEART_SUIT_IDX: int = 1

# Deterministic S < H < C < D tie-break order (with BJ=4, RJ=5), then natural rank order.
CARD_SUIT_PRIORITY: dict[str, int] = {"S": 0, "H": 1, "C": 2, "D": 3}
CARD_TIEBREAK_KEY: dict[str, tuple[int, int]] = {
    **{f"{s}{r}": (SUIT_TO_IDX[s], RANK_TO_IDX[r]) for s in SUITS for r in NATURAL_RANKS},
    "BJ": (4, BJ_RANK_IDX),
    "RJ": (5, RJ_RANK_IDX),
}

# Exact 11 canonical v4 action kinds (index 0=PASS, 1..10 match Tencent wire combo order).
ACTION_KINDS: tuple[str, ...] = (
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
ACTION_KIND_TO_IDX: dict[str, int] = {k: i for i, k in enumerate(ACTION_KINDS)}
ACTION_KIND_DIM: int = len(ACTION_KINDS)  # 11

KIND_PASS_IDX: int = ACTION_KIND_TO_IDX["PASS"]
KIND_SINGLE_IDX: int = ACTION_KIND_TO_IDX["Single"]
KIND_PAIR_IDX: int = ACTION_KIND_TO_IDX["Pair"]
KIND_TRIPLE_IDX: int = ACTION_KIND_TO_IDX["Triple"]
KIND_STRAIGHT_IDX: int = ACTION_KIND_TO_IDX["Straight"]
KIND_TRIPLE_PLUS_IDX: int = ACTION_KIND_TO_IDX["TriplePlus"]
KIND_STRAIGHT_PAIR_IDX: int = ACTION_KIND_TO_IDX["StraightPair"]
KIND_STRAIGHT_TRIPLE_IDX: int = ACTION_KIND_TO_IDX["StraightTriple"]
KIND_BOMB_IDX: int = ACTION_KIND_TO_IDX["Bomb"]
KIND_STRAIGHT_FLUSH_IDX: int = ACTION_KIND_TO_IDX["StraightFlush"]
KIND_FOUR_KINGS_IDX: int = ACTION_KIND_TO_IDX["FourKings"]

BOMB_KINDS: frozenset[str] = frozenset({"Bomb", "StraightFlush", "FourKings"})
BOMB_KIND_INDICES: frozenset[int] = frozenset(
    {KIND_BOMB_IDX, KIND_STRAIGHT_FLUSH_IDX, KIND_FOUR_KINGS_IDX}
)
SEQUENCE_KINDS: frozenset[str] = frozenset(
    {"Straight", "StraightPair", "StraightTriple", "StraightFlush"}
)
SEQUENCE_KIND_INDICES: frozenset[int] = frozenset(
    {
        KIND_STRAIGHT_IDX,
        KIND_STRAIGHT_PAIR_IDX,
        KIND_STRAIGHT_TRIPLE_IDX,
        KIND_STRAIGHT_FLUSH_IDX,
    }
)

# Relative seat perspective: strictly actor-relative clockwise order (my_seat + off) % 4.
REL_SEAT_NAMES: tuple[str, ...] = ("self", "next_opp", "partner", "prev_opp")
LAST_PLAYER_NAMES: tuple[str, ...] = ("none", "self", "next_opp", "partner", "prev_opp")
LAST_PLAYER_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(LAST_PLAYER_NAMES)}

# ---------------------------------------------------------------------------
# Precomputed Constant Matrices (All Read-Only)
# ---------------------------------------------------------------------------

FULL_DECK_54: np.ndarray = np.full(CARD_DIM, 2, dtype=np.int16)
FULL_DECK_54.flags.writeable = False


def _build_level_perms() -> tuple[np.ndarray, np.ndarray]:
    perms = np.zeros((NUM_LEVELS, CARD_DIM), dtype=np.int64)
    inv_perms = np.zeros((NUM_LEVELS, CARD_DIM), dtype=np.int64)
    for lvl_idx in range(NUM_LEVELS):
        ordered_ranks = [r for r in range(NUM_LEVELS) if r != lvl_idx] + [lvl_idx]
        for s in range(4):
            base = s * NUM_LEVELS
            for dst_slot, nat_rank in enumerate(ordered_ranks):
                perms[lvl_idx, base + dst_slot] = base + nat_rank
                inv_perms[lvl_idx, base + nat_rank] = base + dst_slot
        perms[lvl_idx, BJ_CARD_IDX] = BJ_CARD_IDX
        perms[lvl_idx, RJ_CARD_IDX] = RJ_CARD_IDX
        inv_perms[lvl_idx, BJ_CARD_IDX] = BJ_CARD_IDX
        inv_perms[lvl_idx, RJ_CARD_IDX] = RJ_CARD_IDX
    perms.flags.writeable = False
    inv_perms.flags.writeable = False
    return perms, inv_perms


def _build_level_rank_strength() -> np.ndarray:
    table = np.zeros((NUM_LEVELS, RANK_DIM), dtype=np.int64)
    for lvl_idx in range(NUM_LEVELS):
        for r in range(NUM_LEVELS):
            if r < lvl_idx:
                table[lvl_idx, r] = r
            elif r == lvl_idx:
                table[lvl_idx, r] = 12
            else:
                table[lvl_idx, r] = r - 1
        table[lvl_idx, BJ_RANK_IDX] = 13
        table[lvl_idx, RJ_RANK_IDX] = 14
        table[lvl_idx, PASS_RANK_IDX] = 15
    table.flags.writeable = False
    return table


# 10 standard 5-card straight windows: (A,2,3,4,5) .. (T,J,Q,K,A)
STRAIGHT_WINDOWS_RANKS: tuple[tuple[str, str, str, str, str], ...] = (
    ("A", "2", "3", "4", "5"),
    ("2", "3", "4", "5", "6"),
    ("3", "4", "5", "6", "7"),
    ("4", "5", "6", "7", "8"),
    ("5", "6", "7", "8", "9"),
    ("6", "7", "8", "9", "T"),
    ("7", "8", "9", "T", "J"),
    ("8", "9", "T", "J", "Q"),
    ("9", "T", "J", "Q", "K"),
    ("T", "J", "Q", "K", "A"),
)
STRAIGHT_WINDOWS_IDX: tuple[tuple[int, int, int, int, int], ...] = tuple(
    tuple(RANK_TO_IDX[r] for r in win)  # type: ignore[misc]
    for win in STRAIGHT_WINDOWS_RANKS
)
NUM_FLUSH_WINDOWS: int = 4 * len(STRAIGHT_WINDOWS_RANKS)  # 40


def _build_flush_window_mats() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base = np.zeros((NUM_FLUSH_WINDOWS, CARD_DIM), dtype=np.float32)
    for s in range(4):
        suit_base = s * NUM_LEVELS
        for w_idx, rank_idxs in enumerate(STRAIGHT_WINDOWS_IDX):
            row = s * 10 + w_idx
            for r_idx in rank_idxs:
                base[row, suit_base + r_idx] = 1.0
    by_level = np.repeat(base[None, :, :], NUM_LEVELS, axis=0)
    for lvl_idx in range(NUM_LEVELS):
        # Zero out the heart red-wild slot H{level} so non-wild distinct ranks are counted cleanly.
        by_level[lvl_idx, :, HEART_SUIT_IDX * NUM_LEVELS + lvl_idx] = 0.0
    by_level_t = np.ascontiguousarray(np.transpose(by_level, (0, 2, 1)))
    base.flags.writeable = False
    by_level.flags.writeable = False
    by_level_t.flags.writeable = False
    return base, by_level, by_level_t


def _build_belief_cat_mats() -> np.ndarray:
    """Build [13, 54, 16] indicator matrices for conserved 16-category belief decomposition.

    Categories:
      - ``0..12``: 13 non-wild ordinary ranks ``2..A`` (excluding ``H{level}``)
      - ``13``: ``H{level}`` (red-heart wild)
      - ``14``: ``BJ``
      - ``15``: ``RJ``
    """
    mats = np.zeros((NUM_LEVELS, CARD_DIM, 16), dtype=np.float32)
    for lvl_idx in range(NUM_LEVELS):
        for s in range(4):
            for r in range(NUM_LEVELS):
                c_idx = s * NUM_LEVELS + r
                if s == HEART_SUIT_IDX and r == lvl_idx:
                    mats[lvl_idx, c_idx, 13] = 1.0
                else:
                    mats[lvl_idx, c_idx, r] = 1.0
        mats[lvl_idx, BJ_CARD_IDX, 14] = 1.0
        mats[lvl_idx, RJ_CARD_IDX, 15] = 1.0
    mats.flags.writeable = False
    return mats


def _build_straight_window_rank_mat_t() -> np.ndarray:
    """Build [13, 10] float32 indicator matrix mapping natural ranks to the 10 5-card straight windows."""
    mat = np.zeros((NUM_LEVELS, len(STRAIGHT_WINDOWS_IDX)), dtype=np.float32)
    for w_idx, rank_idxs in enumerate(STRAIGHT_WINDOWS_IDX):
        for r_idx in rank_idxs:
            mat[r_idx, w_idx] = 1.0
    mat.flags.writeable = False
    return mat


LEVEL_PERMS, LEVEL_INV_PERMS = _build_level_perms()
LEVEL_RANK_STRENGTH: np.ndarray = _build_level_rank_strength()
FLUSH_WINDOW_MAT, FLUSH_WINDOW_MAT_BY_LEVEL, FLUSH_WINDOW_MAT_BY_LEVEL_T = (
    _build_flush_window_mats()
)
STRAIGHT_WINDOW_RANK_MAT_T: np.ndarray = _build_straight_window_rank_mat_t()
BELIEF_CAT_MAT_BY_LEVEL: np.ndarray = _build_belief_cat_mats()


def _build_action_norm_strength_lut() -> np.ndarray:
    """Precompute [13, 11, 16] normalized comparison strength lookup table."""
    lut = np.zeros((NUM_LEVELS, ACTION_KIND_DIM, RANK_DIM), dtype=np.float32)
    for lvl_idx in range(NUM_LEVELS):
        for k_idx in range(1, ACTION_KIND_DIM):  # PASS stays 0.0
            if k_idx in SEQUENCE_KIND_INDICES:
                for r_idx in range(RANK_DIM):
                    lut[lvl_idx, k_idx, r_idx] = float(r_idx) / 14.0
            else:
                for r_idx in range(RANK_DIM):
                    lut[lvl_idx, k_idx, r_idx] = float(LEVEL_RANK_STRENGTH[lvl_idx, r_idx]) / 14.0
    lut.flags.writeable = False
    return lut


ACTION_NORM_STRENGTH_LUT: np.ndarray = _build_action_norm_strength_lut()
IS_BOMB_KIND_LUT: np.ndarray = np.array(
    [i in BOMB_KIND_INDICES for i in range(ACTION_KIND_DIM)], dtype=np.bool_
)
IS_BOMB_KIND_LUT.flags.writeable = False


def _build_ascii_token_rank() -> tuple[tuple[str, ...], np.ndarray]:
    """Build exact 67-token sorted ASCII vocabulary and ``[2, 54]`` rank lookup table (``1..67``).

    Row 0 = unprotected token rank (normal cards map to rank char ``'2'..'A'`` with 10 as ``'T'``,
    jokers map to ``'BJ'``/``'RJ'``); Row 1 = protected token rank (physical card label ``IDX_TO_CARD[c]``).
    Rank ``0`` is reserved for unused trailing slots in fixed-width 128-bit ``CanonKey``.
    """
    vocab_set = set(IDX_TO_CARD) | set(NATURAL_RANKS)
    vocab = tuple(sorted(vocab_set))
    assert len(vocab) == 67, f"Expected 67 canonical ASCII tokens, got {len(vocab)}"
    tok_to_rank = {tok: idx + 1 for idx, tok in enumerate(vocab)}
    table = np.zeros((2, CARD_DIM), dtype=np.int64)
    for c_idx, card_lbl in enumerate(IDX_TO_CARD):
        prot_tok = card_lbl
        unprot_tok = card_lbl if c_idx >= BJ_CARD_IDX else card_lbl[1]
        table[0, c_idx] = tok_to_rank[unprot_tok]
        table[1, c_idx] = tok_to_rank[prot_tok]
    table.flags.writeable = False
    return vocab, table


ASCII_TOKEN_VOCAB, ASCII_TOKEN_RANK = _build_ascii_token_rank()

# ---------------------------------------------------------------------------
# Exact Feature Dimensions & Slice Offsets
# ---------------------------------------------------------------------------

HISTORY_LEN: int = 64
# Per history row: rel_actor(4) + kind(11) + rank_lvl(16) + size/10(1) +
#                  is_pass(1) + is_bomb_family(1) + is_free_lead(1) +
#                  wilds_used/2(1) + remaining_after/27(1) + is_valid_event(1) = 38
HIST_COL_SIZE: int = 31
HIST_COL_IS_PASS: int = 32
HIST_COL_IS_BOMB_FAMILY: int = 33
HIST_COL_IS_FREE_LEAD: int = 34
HIST_COL_WILDS_USED: int = 35
HIST_COL_REMAINING_AFTER: int = 36
HIST_COL_IS_VALID_EVENT: int = 37
HISTORY_DIM: int = 4 + ACTION_KIND_DIM + RANK_DIM + 7  # 38

# Public state vector layout (582 dims):
#   [0:506] Schema v1 layout (100% preserved):
#     my_hand_nat (54) + my_hand_lvl (54)
#   + unseen_nat (54) + unseen_lvl (54)
#   + played_by_rel_seat [next, partner, prev] (162)
#   + current_cards (54) + current_kind (11) + current_rank_rel (16)
#   + current_size/10 (1) + is_free_lead (1) + last_player_rel (5)
#   + public_counts_rel/27 (4) + low_count_indicators [==0..4 x 4] (20)
#   + level_oh (13) + my_wild_count/2 (1) + total_played/108 (1) + hand_size/27 (1)
#   [506:582] Schema v2 persistent game-memory & pressure features (+76 dims):
#   + first_finisher_rel_oh [none, self, next, partner, prev] (5)
#   + per_seat_persistent_stats [4 x 12] (48)
#   + per_seat_pass_void [4 x 4] (16)
#   + pressure_and_endgame_flags (7)
STATE_OFFSET_MY_HAND_NAT: int = 0
STATE_OFFSET_MY_HAND_LVL: int = 54
STATE_OFFSET_UNSEEN_NAT: int = 108
STATE_OFFSET_UNSEEN_LVL: int = 162
STATE_OFFSET_PLAYED_OTHERS: int = 216  # 3 * 54 = 162
STATE_OFFSET_CURRENT_CARDS: int = 378  # 54
STATE_OFFSET_CURRENT_KIND: int = 432  # 11
STATE_OFFSET_CURRENT_RANK: int = 443  # 16
STATE_COL_CURRENT_SIZE: int = 459
STATE_COL_IS_FREE_LEAD: int = 460
STATE_OFFSET_LAST_PLAYER: int = 461  # 5
STATE_OFFSET_PUBLIC_COUNTS: int = 466  # 4
STATE_OFFSET_LOW_COUNTS: int = 470  # 20
STATE_OFFSET_LEVEL_OH: int = 490  # 13
STATE_COL_MY_WILD_COUNT: int = 503
STATE_COL_TOTAL_PLAYED: int = 504
STATE_COL_HAND_SIZE: int = 505
STATE_OFFSET_FIRST_FINISHER: int = 506  # 5
SEAT_STAT_DIM: int = 12
STATE_OFFSET_SEAT_STATS: int = 511  # 4 * 12 = 48
SEAT_PASS_VOID_DIM: int = 4
STATE_OFFSET_PASS_VOID: int = 559  # 4 * 4 = 16
STATE_OFFSET_PRESSURE: int = 575  # 7
STATE_COL_OPP_CONSEC_CONTROLS: int = 575
STATE_COL_TEAM_CONSEC_PASSES: int = 576
STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY: int = 577
STATE_COL_LAST_TEAM_PLAY_WAS_BOMB: int = 578
STATE_COL_ANY_OPP_LE2: int = 579
STATE_COL_ANY_OPP_EQ1: int = 580
STATE_COL_PARTNER_LE2: int = 581
STATE_DIM: int = 582

# Compact public summary appended to OracleCritic privileged full state:
# current_cards .. partner_le2 (204 dims; excludes my_hand/unseen/played_others already superseded by exact 4 hands).
STATE_PUBLIC_SUMMARY_OFFSET: int = STATE_OFFSET_CURRENT_CARDS  # 378
STATE_PUBLIC_SUMMARY_DIM: int = STATE_DIM - STATE_PUBLIC_SUMMARY_OFFSET  # 204

# Vectorized compressed & enriched action feature layout (128 dims):
ACTION_OFFSET_PLAYED_NAT: int = 0  # 54
ACTION_OFFSET_KIND_OH: int = 54  # 11
ACTION_OFFSET_RANK_LVL_OH: int = 65  # 16
ACTION_COL_NORM_STRENGTH: int = 81
ACTION_COL_MONOTONIC_BEAT_KEY: int = 82
ACTION_COL_CARD_COUNT: int = 83
ACTION_COL_WILDS_USED: int = 84
ACTION_COL_IS_PASS: int = 85
ACTION_COL_IS_BOMB_FAMILY: int = 86
ACTION_COL_IS_FINISHING: int = 87
ACTION_COL_NAT4_BEFORE: int = 88
ACTION_COL_NAT4_AFTER: int = 89
ACTION_COL_NAT5P_BEFORE: int = 90
ACTION_COL_NAT5P_AFTER: int = 91
ACTION_COL_FK_BEFORE: int = 92
ACTION_COL_FK_AFTER: int = 93
ACTION_COL_BROKEN_NATURAL_BOMBS: int = 94
ACTION_COL_BREAKS_ANY_NATURAL_BOMB: int = 95
ACTION_COL_FEASIBLE_SF_BEFORE: int = 96
ACTION_COL_FEASIBLE_SF_AFTER: int = 97
ACTION_COL_NATURAL_SF_BEFORE: int = 98
ACTION_COL_NATURAL_SF_AFTER: int = 99
ACTION_COL_AFTER_WILDS: int = 100
ACTION_COL_AFTER_TOTAL: int = 101
ACTION_COL_WILD_BOMB4P_BEFORE: int = 102
ACTION_COL_WILD_BOMB4P_AFTER: int = 103
ACTION_COL_BREAKS_WILD_BOMB_OR_SF: int = 104
ACTION_COL_NONBOMB_WILD_WASTE: int = 105
ACTION_COL_AFTER_SINGLE_RANKS: int = 106
ACTION_COL_AFTER_PAIR_RANKS: int = 107
ACTION_COL_AFTER_TRIPLE_RANKS: int = 108
ACTION_COL_DELTA_SINGLE_RANKS: int = 109
ACTION_COL_DELTA_PAIR_RANKS: int = 110
ACTION_COL_DELTA_TRIPLE_RANKS: int = 111
ACTION_COL_AFTER_STRAIGHT_WINDOWS: int = 112
ACTION_COL_DELTA_STRAIGHT_WINDOWS: int = 113
ACTION_COL_AFTER_CONTROL_CARDS: int = 114
ACTION_COL_SPENT_CONTROL_CARDS: int = 115
ACTION_COL_LEN_EQ_NEXT: int = 116
ACTION_COL_LEN_EQ_PREV: int = 117
ACTION_COL_LEN_EQ_PARTNER: int = 118
ACTION_COL_NEXT_LE2_PAIR: int = 119
ACTION_COL_PARTNER_EQ1_NONPASS: int = 120
ACTION_COL_IS_FREE_LEAD_CTX: int = 121
ACTION_COL_IS_BOMB_OVER_NONBOMB: int = 122
ACTION_COL_IS_SAME_KIND_FOLLOW: int = 123
ACTION_COL_OPP_EQ1_FREE_SINGLE: int = 124
ACTION_COL_PARTNER_EQ1_FREE_SINGLE: int = 125
ACTION_COL_PARTNER_EQ2_FREE_PAIR: int = 126
ACTION_COL_ONLY_BOMB_RESPONSE: int = 127
ACTION_DIM: int = 128

# Privileged OracleCritic full-state layout (674 dims):
#   all_4_hands_nat [self, next, partner, prev] (216)
# + all_4_hands_lvl [self, next, partner, prev] (216)
# + per_seat_stats [4 x 9] (36)
# + partner_mode_oh [wild_partner=0, self_play=1] (2)
# + public_summary [current_cards..partner_le2] (204)
PRIVILEGED_PER_SEAT_STATS_DIM: int = 9
PARTNER_MODE_DIM: int = 2
NUM_OPPONENT_BUCKETS: int = 4
OPP_BUCKET_HCO_WINNER: int = 0   # wild vs v4_hco_winner
OPP_BUCKET_FABLEDAN: int = 1     # wild or self-play vs FableDan vaccine
OPP_BUCKET_PFSP_ANCHOR: int = 2  # self-play vs pinned anchor (BC / hco_winner)
OPP_BUCKET_PFSP_HIST: int = 3    # self-play vs historical evolved PFSP snapshot
FULL_STATE_OFFSET_HANDS_NAT: int = 0  # 216
FULL_STATE_OFFSET_HANDS_LVL: int = 216  # 216
FULL_STATE_OFFSET_SEAT_STATS: int = 432  # 36
FULL_STATE_OFFSET_PARTNER_MODE: int = 468  # 2
FULL_STATE_OFFSET_PUBLIC_SUMMARY: int = 470  # 204
FULL_STATE_DIM: int = (
    4 * CARD_DIM + 4 * CARD_DIM + 4 * PRIVILEGED_PER_SEAT_STATS_DIM + PARTNER_MODE_DIM + STATE_PUBLIC_SUMMARY_DIM
)  # 674

# Conserved BeliefHead target dimensions
BELIEF_SEATS: int = 3
BELIEF_CATS: int = 16
BELIEF_BOMB_DIM: int = 6

# ---------------------------------------------------------------------------
# Fast Normalization & Conversion Helpers
# ---------------------------------------------------------------------------

_CARD_NORMALIZE_MAP: dict[str, str] = {}
for _c in IDX_TO_CARD:
    _CARD_NORMALIZE_MAP[_c] = _c
    _CARD_NORMALIZE_MAP[_c.lower()] = _c
for _s in SUITS:
    _CARD_NORMALIZE_MAP[f"{_s}10"] = f"{_s}T"
    _CARD_NORMALIZE_MAP[f"{_s.lower()}10"] = f"{_s}T"
for _alias, _canon in (
    ("SB", "BJ"),
    ("sb", "BJ"),
    ("JOKER_SMALL", "BJ"),
    ("HR", "RJ"),
    ("hr", "RJ"),
    ("JOKER_BIG", "RJ"),
):
    _CARD_NORMALIZE_MAP[_alias] = _canon

_CARD_TO_ENGINE_MAP: dict[str, str] = {
    **{c: c for c in IDX_TO_CARD},
    "BJ": "SB",
    "RJ": "HR",
}

_LEVEL_NORMALIZE_MAP: dict[str, str] = {
    **{r: r for r in NATURAL_RANKS},
    **{r.lower(): r for r in NATURAL_RANKS},
    "10": "T",
}

_KIND_NORMALIZE_MAP: dict[str, str] = {
    "PASS": "PASS",
    "pass": "PASS",
    "LEAD": "PASS",
    "Lead": "PASS",
    "lead": "PASS",
    "UNKNOWN": "PASS",
    "Unknown": "PASS",
    "NONE": "PASS",
    "Single": "Single",
    "SINGLE": "Single",
    "single": "Single",
    "Pair": "Pair",
    "PAIR": "Pair",
    "pair": "Pair",
    "Triple": "Triple",
    "TRIPLE": "Triple",
    "triple": "Triple",
    "Trips": "Triple",
    "TRIPS": "Triple",
    "trips": "Triple",
    "Straight": "Straight",
    "STRAIGHT": "Straight",
    "straight": "Straight",
    "TriplePlus": "TriplePlus",
    "TRIPLEPLUS": "TriplePlus",
    "ThreeWithTwo": "TriplePlus",
    "THREEWITHTWO": "TriplePlus",
    "FULL_HOUSE": "TriplePlus",
    "StraightPair": "StraightPair",
    "STRAIGHTPAIR": "StraightPair",
    "ThreePair": "StraightPair",
    "THREEPAIR": "StraightPair",
    "StraightTriple": "StraightTriple",
    "STRAIGHTTRIPLE": "StraightTriple",
    "TwoTrips": "StraightTriple",
    "TWOTRIPS": "StraightTriple",
    "Bomb": "Bomb",
    "BOMB": "Bomb",
    "bomb": "Bomb",
    "StraightFlush": "StraightFlush",
    "STRAIGHTFLUSH": "StraightFlush",
    "FourKings": "FourKings",
    "FOURKINGS": "FourKings",
}

_KIND_TO_ENGINE_MAP: dict[str, str] = {
    "PASS": "PASS",
    "Single": "Single",
    "Pair": "Pair",
    "Triple": "Trips",
    "Straight": "Straight",
    "TriplePlus": "ThreeWithTwo",
    "StraightPair": "ThreePair",
    "StraightTriple": "TwoTrips",
    "Bomb": "Bomb",
    "StraightFlush": "StraightFlush",
    "FourKings": "FourKings",
}

_RANK_NORMALIZE_MAP: dict[str, str] = {
    **{r: r for r in NATURAL_RANKS},
    **{r.lower(): r for r in NATURAL_RANKS},
    "10": "T",
    "B": "BJ",
    "b": "BJ",
    "SB": "BJ",
    "sb": "BJ",
    "BJ": "BJ",
    "bj": "BJ",
    "R": "RJ",
    "r": "RJ",
    "HR": "RJ",
    "hr": "RJ",
    "RJ": "RJ",
    "rj": "RJ",
    "PASS": "PASS",
    "pass": "PASS",
    "NONE": "PASS",
    "none": "PASS",
    "": "PASS",
}


def normalize_card(card: str) -> str:
    """Normalize any card label (including engine ``SB``/``HR`` or ``S10``) to canonical v4 label."""
    res = _CARD_NORMALIZE_MAP.get(card)
    if res is not None:
        return res
    cleaned = str(card).strip().upper()
    res = _CARD_NORMALIZE_MAP.get(cleaned)
    if res is not None:
        return res
    raise ValueError(f"invalid card label: {card!r}")


def card_to_engine(card: str) -> str:
    """Convert canonical card label to ``guandan.engine.moves`` label (``BJ->SB``, ``RJ->HR``)."""
    canon = normalize_card(card)
    return _CARD_TO_ENGINE_MAP[canon]


def normalize_level(level: str) -> str:
    """Normalize level label to canonical ``'2'..'9','T','J','Q','K','A'``."""
    res = _LEVEL_NORMALIZE_MAP.get(level)
    if res is not None:
        return res
    cleaned = str(level).strip().upper()
    res = _LEVEL_NORMALIZE_MAP.get(cleaned)
    if res is not None:
        return res
    raise ValueError(f"invalid level label: {level!r}")


def level_to_idx(level: str) -> int:
    """Return natural rank index ``0..12`` for a level label."""
    return LEVEL_TO_IDX[normalize_level(level)]


def wild_card_label(level: str) -> str:
    """Return canonical red-heart wild label ``f'H{level}'``."""
    return f"H{normalize_level(level)}"


def wild_card_idx(level: str | int) -> int:
    """Return canonical 54-card index of ``H{level}`` (``13 + lvl_idx``)."""
    lvl_idx = int(level) if isinstance(level, (int, np.integer)) else level_to_idx(level)
    if not (0 <= lvl_idx < NUM_LEVELS):
        raise ValueError(f"level_idx out of range: {lvl_idx}")
    return HEART_SUIT_IDX * NUM_LEVELS + lvl_idx


def normalize_kind(kind: str | None) -> str:
    """Normalize canonical or engine action kind name into exact v4 ``ACTION_KINDS``."""
    if kind is None:
        return "PASS"
    res = _KIND_NORMALIZE_MAP.get(kind)
    if res is not None:
        return res
    cleaned = str(kind).strip().upper().replace(" ", "").replace("-", "")
    res = _KIND_NORMALIZE_MAP.get(cleaned)
    if res is not None:
        return res
    raise ValueError(f"invalid action kind: {kind!r}")


def kind_to_engine(kind: str) -> str:
    """Convert canonical v4 action kind to ``guandan.engine.moves`` kind name."""
    return _KIND_TO_ENGINE_MAP[normalize_kind(kind)]


def normalize_rank(rank: str | None) -> str:
    """Normalize canonical or engine action rank into exact v4 ``ALL_RANKS``."""
    if rank is None:
        return "PASS"
    res = _RANK_NORMALIZE_MAP.get(rank)
    if res is not None:
        return res
    cleaned = str(rank).strip().upper()
    res = _RANK_NORMALIZE_MAP.get(cleaned)
    if res is not None:
        return res
    raise ValueError(f"invalid rank label: {rank!r}")


def rank_to_level_strength(rank: str | None, level: str) -> int:
    """Map rank label under ``level`` to level-aligned strength index ``0..15``."""
    lvl_idx = level_to_idx(level)
    raw_idx = ALL_RANK_TO_IDX[normalize_rank(rank)]
    return int(LEVEL_RANK_STRENGTH[lvl_idx, raw_idx])


def _compute_schema_sha256() -> str:
    """Compute canonical SHA-256 fingerprint across all v4 schema constants, offsets, and LUTs."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "suits": list(SUITS),
        "natural_ranks": list(NATURAL_RANKS),
        "all_ranks": list(ALL_RANKS),
        "idx_to_card": list(IDX_TO_CARD),
        "action_kinds": list(ACTION_KINDS),
        "dims": {
            "CARD_DIM": CARD_DIM,
            "NUM_LEVELS": NUM_LEVELS,
            "ACTION_KIND_DIM": ACTION_KIND_DIM,
            "RANK_DIM": RANK_DIM,
            "BJ_CARD_IDX": BJ_CARD_IDX,
            "RJ_CARD_IDX": RJ_CARD_IDX,
            "ACE_RANK_IDX": ACE_RANK_IDX,
            "BJ_RANK_IDX": BJ_RANK_IDX,
            "RJ_RANK_IDX": RJ_RANK_IDX,
            "PASS_RANK_IDX": PASS_RANK_IDX,
            "HEART_SUIT_IDX": HEART_SUIT_IDX,
            "HISTORY_LEN": HISTORY_LEN,
            "HISTORY_DIM": HISTORY_DIM,
            "SEAT_STAT_DIM": SEAT_STAT_DIM,
            "SEAT_PASS_VOID_DIM": SEAT_PASS_VOID_DIM,
            "STATE_DIM": STATE_DIM,
            "STATE_PUBLIC_SUMMARY_OFFSET": STATE_PUBLIC_SUMMARY_OFFSET,
            "STATE_PUBLIC_SUMMARY_DIM": STATE_PUBLIC_SUMMARY_DIM,
            "ACTION_DIM": ACTION_DIM,
            "PRIVILEGED_PER_SEAT_STATS_DIM": PRIVILEGED_PER_SEAT_STATS_DIM,
            "PARTNER_MODE_DIM": PARTNER_MODE_DIM,
            "NUM_OPPONENT_BUCKETS": NUM_OPPONENT_BUCKETS,
            "FULL_STATE_DIM": FULL_STATE_DIM,
            "BELIEF_SEATS": BELIEF_SEATS,
            "BELIEF_CATS": BELIEF_CATS,
            "BELIEF_BOMB_DIM": BELIEF_BOMB_DIM,
        },
        "offsets": {
            "HIST_COL_SIZE": HIST_COL_SIZE,
            "HIST_COL_IS_PASS": HIST_COL_IS_PASS,
            "HIST_COL_IS_BOMB_FAMILY": HIST_COL_IS_BOMB_FAMILY,
            "HIST_COL_IS_FREE_LEAD": HIST_COL_IS_FREE_LEAD,
            "HIST_COL_WILDS_USED": HIST_COL_WILDS_USED,
            "HIST_COL_REMAINING_AFTER": HIST_COL_REMAINING_AFTER,
            "HIST_COL_IS_VALID_EVENT": HIST_COL_IS_VALID_EVENT,
            "STATE_OFFSET_MY_HAND_NAT": STATE_OFFSET_MY_HAND_NAT,
            "STATE_OFFSET_MY_HAND_LVL": STATE_OFFSET_MY_HAND_LVL,
            "STATE_OFFSET_UNSEEN_NAT": STATE_OFFSET_UNSEEN_NAT,
            "STATE_OFFSET_UNSEEN_LVL": STATE_OFFSET_UNSEEN_LVL,
            "STATE_OFFSET_PLAYED_OTHERS": STATE_OFFSET_PLAYED_OTHERS,
            "STATE_OFFSET_CURRENT_CARDS": STATE_OFFSET_CURRENT_CARDS,
            "STATE_OFFSET_CURRENT_KIND": STATE_OFFSET_CURRENT_KIND,
            "STATE_OFFSET_CURRENT_RANK": STATE_OFFSET_CURRENT_RANK,
            "STATE_COL_CURRENT_SIZE": STATE_COL_CURRENT_SIZE,
            "STATE_COL_IS_FREE_LEAD": STATE_COL_IS_FREE_LEAD,
            "STATE_OFFSET_LAST_PLAYER": STATE_OFFSET_LAST_PLAYER,
            "STATE_OFFSET_PUBLIC_COUNTS": STATE_OFFSET_PUBLIC_COUNTS,
            "STATE_OFFSET_LOW_COUNTS": STATE_OFFSET_LOW_COUNTS,
            "STATE_OFFSET_LEVEL_OH": STATE_OFFSET_LEVEL_OH,
            "STATE_COL_MY_WILD_COUNT": STATE_COL_MY_WILD_COUNT,
            "STATE_COL_TOTAL_PLAYED": STATE_COL_TOTAL_PLAYED,
            "STATE_COL_HAND_SIZE": STATE_COL_HAND_SIZE,
            "STATE_OFFSET_FIRST_FINISHER": STATE_OFFSET_FIRST_FINISHER,
            "STATE_OFFSET_SEAT_STATS": STATE_OFFSET_SEAT_STATS,
            "STATE_OFFSET_PASS_VOID": STATE_OFFSET_PASS_VOID,
            "STATE_OFFSET_PRESSURE": STATE_OFFSET_PRESSURE,
            "STATE_COL_OPP_CONSEC_CONTROLS": STATE_COL_OPP_CONSEC_CONTROLS,
            "STATE_COL_TEAM_CONSEC_PASSES": STATE_COL_TEAM_CONSEC_PASSES,
            "STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY": STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY,
            "STATE_COL_LAST_TEAM_PLAY_WAS_BOMB": STATE_COL_LAST_TEAM_PLAY_WAS_BOMB,
            "STATE_COL_ANY_OPP_LE2": STATE_COL_ANY_OPP_LE2,
            "STATE_COL_ANY_OPP_EQ1": STATE_COL_ANY_OPP_EQ1,
            "STATE_COL_PARTNER_LE2": STATE_COL_PARTNER_LE2,
            "ACTION_OFFSET_PLAYED_NAT": ACTION_OFFSET_PLAYED_NAT,
            "ACTION_OFFSET_KIND_OH": ACTION_OFFSET_KIND_OH,
            "ACTION_OFFSET_RANK_LVL_OH": ACTION_OFFSET_RANK_LVL_OH,
            "ACTION_COL_NORM_STRENGTH": ACTION_COL_NORM_STRENGTH,
            "ACTION_COL_MONOTONIC_BEAT_KEY": ACTION_COL_MONOTONIC_BEAT_KEY,
            "ACTION_COL_CARD_COUNT": ACTION_COL_CARD_COUNT,
            "ACTION_COL_WILDS_USED": ACTION_COL_WILDS_USED,
            "ACTION_COL_IS_PASS": ACTION_COL_IS_PASS,
            "ACTION_COL_IS_BOMB_FAMILY": ACTION_COL_IS_BOMB_FAMILY,
            "ACTION_COL_IS_FINISHING": ACTION_COL_IS_FINISHING,
            "ACTION_COL_NAT4_BEFORE": ACTION_COL_NAT4_BEFORE,
            "ACTION_COL_NAT4_AFTER": ACTION_COL_NAT4_AFTER,
            "ACTION_COL_NAT5P_BEFORE": ACTION_COL_NAT5P_BEFORE,
            "ACTION_COL_NAT5P_AFTER": ACTION_COL_NAT5P_AFTER,
            "ACTION_COL_FK_BEFORE": ACTION_COL_FK_BEFORE,
            "ACTION_COL_FK_AFTER": ACTION_COL_FK_AFTER,
            "ACTION_COL_BROKEN_NATURAL_BOMBS": ACTION_COL_BROKEN_NATURAL_BOMBS,
            "ACTION_COL_BREAKS_ANY_NATURAL_BOMB": ACTION_COL_BREAKS_ANY_NATURAL_BOMB,
            "ACTION_COL_FEASIBLE_SF_BEFORE": ACTION_COL_FEASIBLE_SF_BEFORE,
            "ACTION_COL_FEASIBLE_SF_AFTER": ACTION_COL_FEASIBLE_SF_AFTER,
            "ACTION_COL_NATURAL_SF_BEFORE": ACTION_COL_NATURAL_SF_BEFORE,
            "ACTION_COL_NATURAL_SF_AFTER": ACTION_COL_NATURAL_SF_AFTER,
            "ACTION_COL_AFTER_WILDS": ACTION_COL_AFTER_WILDS,
            "ACTION_COL_AFTER_TOTAL": ACTION_COL_AFTER_TOTAL,
            "ACTION_COL_WILD_BOMB4P_BEFORE": ACTION_COL_WILD_BOMB4P_BEFORE,
            "ACTION_COL_WILD_BOMB4P_AFTER": ACTION_COL_WILD_BOMB4P_AFTER,
            "ACTION_COL_BREAKS_WILD_BOMB_OR_SF": ACTION_COL_BREAKS_WILD_BOMB_OR_SF,
            "ACTION_COL_NONBOMB_WILD_WASTE": ACTION_COL_NONBOMB_WILD_WASTE,
            "ACTION_COL_AFTER_SINGLE_RANKS": ACTION_COL_AFTER_SINGLE_RANKS,
            "ACTION_COL_AFTER_PAIR_RANKS": ACTION_COL_AFTER_PAIR_RANKS,
            "ACTION_COL_AFTER_TRIPLE_RANKS": ACTION_COL_AFTER_TRIPLE_RANKS,
            "ACTION_COL_DELTA_SINGLE_RANKS": ACTION_COL_DELTA_SINGLE_RANKS,
            "ACTION_COL_DELTA_PAIR_RANKS": ACTION_COL_DELTA_PAIR_RANKS,
            "ACTION_COL_DELTA_TRIPLE_RANKS": ACTION_COL_DELTA_TRIPLE_RANKS,
            "ACTION_COL_AFTER_STRAIGHT_WINDOWS": ACTION_COL_AFTER_STRAIGHT_WINDOWS,
            "ACTION_COL_DELTA_STRAIGHT_WINDOWS": ACTION_COL_DELTA_STRAIGHT_WINDOWS,
            "ACTION_COL_AFTER_CONTROL_CARDS": ACTION_COL_AFTER_CONTROL_CARDS,
            "ACTION_COL_SPENT_CONTROL_CARDS": ACTION_COL_SPENT_CONTROL_CARDS,
            "ACTION_COL_LEN_EQ_NEXT": ACTION_COL_LEN_EQ_NEXT,
            "ACTION_COL_LEN_EQ_PREV": ACTION_COL_LEN_EQ_PREV,
            "ACTION_COL_LEN_EQ_PARTNER": ACTION_COL_LEN_EQ_PARTNER,
            "ACTION_COL_NEXT_LE2_PAIR": ACTION_COL_NEXT_LE2_PAIR,
            "ACTION_COL_PARTNER_EQ1_NONPASS": ACTION_COL_PARTNER_EQ1_NONPASS,
            "ACTION_COL_IS_FREE_LEAD_CTX": ACTION_COL_IS_FREE_LEAD_CTX,
            "ACTION_COL_IS_BOMB_OVER_NONBOMB": ACTION_COL_IS_BOMB_OVER_NONBOMB,
            "ACTION_COL_IS_SAME_KIND_FOLLOW": ACTION_COL_IS_SAME_KIND_FOLLOW,
            "ACTION_COL_OPP_EQ1_FREE_SINGLE": ACTION_COL_OPP_EQ1_FREE_SINGLE,
            "ACTION_COL_PARTNER_EQ1_FREE_SINGLE": ACTION_COL_PARTNER_EQ1_FREE_SINGLE,
            "ACTION_COL_PARTNER_EQ2_FREE_PAIR": ACTION_COL_PARTNER_EQ2_FREE_PAIR,
            "ACTION_COL_ONLY_BOMB_RESPONSE": ACTION_COL_ONLY_BOMB_RESPONSE,
            "FULL_STATE_OFFSET_HANDS_NAT": FULL_STATE_OFFSET_HANDS_NAT,
            "FULL_STATE_OFFSET_HANDS_LVL": FULL_STATE_OFFSET_HANDS_LVL,
            "FULL_STATE_OFFSET_SEAT_STATS": FULL_STATE_OFFSET_SEAT_STATS,
            "FULL_STATE_OFFSET_PARTNER_MODE": FULL_STATE_OFFSET_PARTNER_MODE,
            "FULL_STATE_OFFSET_PUBLIC_SUMMARY": FULL_STATE_OFFSET_PUBLIC_SUMMARY,
        },
        "tables": {
            "LEVEL_PERMS": LEVEL_PERMS.tolist(),
            "LEVEL_INV_PERMS": LEVEL_INV_PERMS.tolist(),
            "LEVEL_RANK_STRENGTH": LEVEL_RANK_STRENGTH.tolist(),
            "STRAIGHT_WINDOWS_IDX": [list(w) for w in STRAIGHT_WINDOWS_IDX],
            "ACTION_NORM_STRENGTH_LUT": [
                [[round(float(v), 7) for v in row] for row in mat]
                for mat in ACTION_NORM_STRENGTH_LUT.tolist()
            ],
            "IS_BOMB_KIND_LUT": [bool(x) for x in IS_BOMB_KIND_LUT.tolist()],
            "BELIEF_CAT_LUT": [
                [int(np.argmax(BELIEF_CAT_MAT_BY_LEVEL[lvl, c])) for c in range(CARD_DIM)]
                for lvl in range(NUM_LEVELS)
            ],
            "ASCII_TOKEN_VOCAB": list(ASCII_TOKEN_VOCAB),
            "ASCII_TOKEN_RANK": ASCII_TOKEN_RANK.tolist(),
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


SCHEMA_SHA256: str = _compute_schema_sha256()


__all__ = [
    "ACE_RANK_IDX",
    "ACTION_COL_AFTER_CONTROL_CARDS",
    "ACTION_COL_AFTER_PAIR_RANKS",
    "ACTION_COL_AFTER_SINGLE_RANKS",
    "ACTION_COL_AFTER_STRAIGHT_WINDOWS",
    "ACTION_COL_AFTER_TOTAL",
    "ACTION_COL_AFTER_TRIPLE_RANKS",
    "ACTION_COL_AFTER_WILDS",
    "ACTION_COL_BREAKS_ANY_NATURAL_BOMB",
    "ACTION_COL_BREAKS_WILD_BOMB_OR_SF",
    "ACTION_COL_BROKEN_NATURAL_BOMBS",
    "ACTION_COL_CARD_COUNT",
    "ACTION_COL_DELTA_PAIR_RANKS",
    "ACTION_COL_DELTA_SINGLE_RANKS",
    "ACTION_COL_DELTA_STRAIGHT_WINDOWS",
    "ACTION_COL_DELTA_TRIPLE_RANKS",
    "ACTION_COL_FEASIBLE_SF_AFTER",
    "ACTION_COL_FEASIBLE_SF_BEFORE",
    "ACTION_COL_FK_AFTER",
    "ACTION_COL_FK_BEFORE",
    "ACTION_COL_IS_BOMB_FAMILY",
    "ACTION_COL_IS_BOMB_OVER_NONBOMB",
    "ACTION_COL_IS_FINISHING",
    "ACTION_COL_IS_FREE_LEAD_CTX",
    "ACTION_COL_IS_PASS",
    "ACTION_COL_IS_SAME_KIND_FOLLOW",
    "ACTION_COL_LEN_EQ_NEXT",
    "ACTION_COL_LEN_EQ_PARTNER",
    "ACTION_COL_LEN_EQ_PREV",
    "ACTION_COL_MONOTONIC_BEAT_KEY",
    "ACTION_COL_NAT4_AFTER",
    "ACTION_COL_NAT4_BEFORE",
    "ACTION_COL_NAT5P_AFTER",
    "ACTION_COL_NAT5P_BEFORE",
    "ACTION_COL_NATURAL_SF_AFTER",
    "ACTION_COL_NATURAL_SF_BEFORE",
    "ACTION_COL_NEXT_LE2_PAIR",
    "ACTION_COL_NONBOMB_WILD_WASTE",
    "ACTION_COL_NORM_STRENGTH",
    "ACTION_COL_ONLY_BOMB_RESPONSE",
    "ACTION_COL_OPP_EQ1_FREE_SINGLE",
    "ACTION_COL_PARTNER_EQ1_FREE_SINGLE",
    "ACTION_COL_PARTNER_EQ1_NONPASS",
    "ACTION_COL_PARTNER_EQ2_FREE_PAIR",
    "ACTION_COL_SPENT_CONTROL_CARDS",
    "ACTION_COL_WILDS_USED",
    "ACTION_COL_WILD_BOMB4P_AFTER",
    "ACTION_COL_WILD_BOMB4P_BEFORE",
    "ACTION_DIM",
    "ACTION_KINDS",
    "ACTION_KIND_DIM",
    "ACTION_KIND_TO_IDX",
    "ACTION_NORM_STRENGTH_LUT",
    "ACTION_OFFSET_KIND_OH",
    "ACTION_OFFSET_PLAYED_NAT",
    "ACTION_OFFSET_RANK_LVL_OH",
    "ALL_RANKS",
    "ALL_RANK_TO_IDX",
    "ASCII_TOKEN_RANK",
    "ASCII_TOKEN_VOCAB",
    "BELIEF_BOMB_DIM",
    "BELIEF_CATS",
    "BELIEF_CAT_MAT_BY_LEVEL",
    "BELIEF_SEATS",
    "BJ_CARD_IDX",
    "BJ_RANK_IDX",
    "BOMB_KINDS",
    "BOMB_KIND_INDICES",
    "CARD_DIM",
    "CARD_SUIT_PRIORITY",
    "CARD_TIEBREAK_KEY",
    "CARD_TO_IDX",
    "FLUSH_WINDOW_MAT",
    "FLUSH_WINDOW_MAT_BY_LEVEL",
    "FLUSH_WINDOW_MAT_BY_LEVEL_T",
    "FULL_DECK_54",
    "FULL_STATE_DIM",
    "FULL_STATE_OFFSET_HANDS_LVL",
    "FULL_STATE_OFFSET_HANDS_NAT",
    "FULL_STATE_OFFSET_PARTNER_MODE",
    "FULL_STATE_OFFSET_PUBLIC_SUMMARY",
    "FULL_STATE_OFFSET_SEAT_STATS",
    "HEART_SUIT_IDX",
    "HISTORY_DIM",
    "HISTORY_LEN",
    "HIST_COL_IS_BOMB_FAMILY",
    "HIST_COL_IS_FREE_LEAD",
    "HIST_COL_IS_PASS",
    "HIST_COL_IS_VALID_EVENT",
    "HIST_COL_REMAINING_AFTER",
    "HIST_COL_SIZE",
    "HIST_COL_WILDS_USED",
    "IDX_TO_CARD",
    "IS_BOMB_KIND_LUT",
    "KIND_BOMB_IDX",
    "KIND_FOUR_KINGS_IDX",
    "KIND_PAIR_IDX",
    "KIND_PASS_IDX",
    "KIND_SINGLE_IDX",
    "KIND_STRAIGHT_FLUSH_IDX",
    "KIND_STRAIGHT_IDX",
    "KIND_STRAIGHT_PAIR_IDX",
    "KIND_STRAIGHT_TRIPLE_IDX",
    "KIND_TRIPLE_IDX",
    "KIND_TRIPLE_PLUS_IDX",
    "LAST_PLAYER_NAMES",
    "LAST_PLAYER_TO_IDX",
    "LEVEL_INV_PERMS",
    "LEVEL_PERMS",
    "LEVEL_RANK_STRENGTH",
    "LEVEL_TO_IDX",
    "NATURAL_RANKS",
    "NUM_FLUSH_WINDOWS",
    "NUM_LEVELS",
    "NUM_OPPONENT_BUCKETS",
    "OPP_BUCKET_FABLEDAN",
    "OPP_BUCKET_HCO_WINNER",
    "OPP_BUCKET_PFSP_ANCHOR",
    "OPP_BUCKET_PFSP_HIST",
    "PARTNER_MODE_DIM",
    "PASS_RANK_IDX",
    "PRIVILEGED_PER_SEAT_STATS_DIM",
    "RANK_DIM",
    "RANK_TO_IDX",
    "REL_SEAT_NAMES",
    "RJ_CARD_IDX",
    "RJ_RANK_IDX",
    "SCHEMA_SHA256",
    "SCHEMA_VERSION",
    "SEAT_PASS_VOID_DIM",
    "SEAT_STAT_DIM",
    "SEQUENCE_KINDS",
    "SEQUENCE_KIND_INDICES",
    "STATE_COL_ANY_OPP_EQ1",
    "STATE_COL_ANY_OPP_LE2",
    "STATE_COL_CURRENT_SIZE",
    "STATE_COL_HAND_SIZE",
    "STATE_COL_IS_FREE_LEAD",
    "STATE_COL_LAST_TEAM_PLAY_WAS_BOMB",
    "STATE_COL_MY_WILD_COUNT",
    "STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY",
    "STATE_COL_OPP_CONSEC_CONTROLS",
    "STATE_COL_PARTNER_LE2",
    "STATE_COL_TEAM_CONSEC_PASSES",
    "STATE_COL_TOTAL_PLAYED",
    "STATE_DIM",
    "STATE_OFFSET_CURRENT_CARDS",
    "STATE_OFFSET_CURRENT_KIND",
    "STATE_OFFSET_CURRENT_RANK",
    "STATE_OFFSET_FIRST_FINISHER",
    "STATE_OFFSET_LAST_PLAYER",
    "STATE_OFFSET_LEVEL_OH",
    "STATE_OFFSET_LOW_COUNTS",
    "STATE_OFFSET_MY_HAND_LVL",
    "STATE_OFFSET_MY_HAND_NAT",
    "STATE_OFFSET_PASS_VOID",
    "STATE_OFFSET_PLAYED_OTHERS",
    "STATE_OFFSET_PRESSURE",
    "STATE_OFFSET_PUBLIC_COUNTS",
    "STATE_OFFSET_SEAT_STATS",
    "STATE_OFFSET_UNSEEN_LVL",
    "STATE_OFFSET_UNSEEN_NAT",
    "STATE_PUBLIC_SUMMARY_DIM",
    "STATE_PUBLIC_SUMMARY_OFFSET",
    "STRAIGHT_WINDOWS_IDX",
    "STRAIGHT_WINDOWS_RANKS",
    "STRAIGHT_WINDOW_RANK_MAT_T",
    "SUITS",
    "SUIT_TO_IDX",
    "card_to_engine",
    "kind_to_engine",
    "level_to_idx",
    "normalize_card",
    "normalize_kind",
    "normalize_level",
    "normalize_rank",
    "rank_to_level_strength",
    "wild_card_idx",
    "wild_card_label",
]
