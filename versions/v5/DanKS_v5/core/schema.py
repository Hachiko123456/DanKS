"""Single source of truth for DanKS v5.0 (`danks_v5_schema_v3`) dimensions, offsets, and LUTs.

Strict Prefix Superset Invariant (enables zero-copy `v4.6-r2 iter03` interoperability):
  - ``state_v3[0:582]`` == bit-identical ``danks_v4_schema_v2`` state vector
  - ``history_v3[-64:, 0:38]`` == bit-identical ``danks_v4_schema_v2`` history tensor
  - ``action_v3[0:128]`` == bit-identical ``danks_v4_schema_v2`` action vector
  - ``belief_bombs_v3[0:6]`` == bit-identical ``danks_v4_schema_v2`` bomb/SF belief targets

Upgrades in Schema v3:
  - ``HISTORY_LEN: 64 -> 128`` (eliminates 17.7% live-loss truncation), ``HISTORY_DIM: 38 -> 42``
  - ``STATE_DIM: 582 -> 606`` (+24 urgency <=5, hand-partition shape, and full-game tempo dims)
  - ``ACTION_DIM: 128 -> 144`` (+16 hand-turn efficiency, <=5 urgent defense, bomb tier, partner feed dims)
  - ``BELIEF_BOMB_DIM: 6 -> 15`` (3 seats x 5 threats: bomb, SF, big-bomb 5+/FK, high-control, 5-card combo)
  - ``BELIEF_TO_LVL_RANK_MAT [13, 16, 15]`` for zero-parameter O(N) per-action belief coupling.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

SCHEMA_VERSION: str = "danks_v5_schema_v3"

# ---------------------------------------------------------------------------
# Core Card, Suit, Rank, and Action-Kind Vocabularies (bit-exact with v4)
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

CARD_SUIT_PRIORITY: dict[str, int] = {"S": 0, "H": 1, "C": 2, "D": 3}
CARD_TIEBREAK_KEY: dict[str, tuple[int, int]] = {
    **{f"{s}{r}": (SUIT_TO_IDX[s], RANK_TO_IDX[r]) for s in SUITS for r in NATURAL_RANKS},
    "BJ": (4, BJ_RANK_IDX),
    "RJ": (5, RJ_RANK_IDX),
}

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
FIVE_PLUS_NONBOMB_INDICES: frozenset[int] = frozenset(
    {
        KIND_STRAIGHT_IDX,
        KIND_TRIPLE_PLUS_IDX,
        KIND_STRAIGHT_PAIR_IDX,
        KIND_STRAIGHT_TRIPLE_IDX,
    }
)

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
        by_level[lvl_idx, :, HEART_SUIT_IDX * NUM_LEVELS + lvl_idx] = 0.0
    by_level_t = np.ascontiguousarray(np.transpose(by_level, (0, 2, 1)))
    base.flags.writeable = False
    by_level.flags.writeable = False
    by_level_t.flags.writeable = False
    return base, by_level, by_level_t


def _build_belief_cat_mats() -> np.ndarray:
    """Build [13, 54, 16] indicator matrices mapping 54 cards -> 16 conserved belief categories."""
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


def _build_belief_to_lvl_rank_mats(level_rank_strength: np.ndarray) -> np.ndarray:
    """Build [13, 16, 15] mapping conserved 16 belief categories -> 15 level-aligned rank slots.

    - Categories 0..12 (ordinary natural ranks) -> LEVEL_RANK_STRENGTH[lvl, r] in 0..12
    - Category 13 (red wild H{level}) -> slot 12 (level rank)
    - Category 14 (BJ) -> slot 13
    - Category 15 (RJ) -> slot 14
    """
    mats = np.zeros((NUM_LEVELS, 16, 15), dtype=np.float32)
    for lvl_idx in range(NUM_LEVELS):
        for r in range(NUM_LEVELS):
            dst = int(level_rank_strength[lvl_idx, r])
            mats[lvl_idx, r, dst] = 1.0
        mats[lvl_idx, 13, 12] = 1.0
        mats[lvl_idx, 14, 13] = 1.0
        mats[lvl_idx, 15, 14] = 1.0
    mats.flags.writeable = False
    return mats


def _build_straight_window_rank_mat_t() -> np.ndarray:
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
BELIEF_TO_LVL_RANK_MAT: np.ndarray = _build_belief_to_lvl_rank_mats(LEVEL_RANK_STRENGTH)


def _build_action_norm_strength_lut() -> np.ndarray:
    lut = np.zeros((NUM_LEVELS, ACTION_KIND_DIM, RANK_DIM), dtype=np.float32)
    for lvl_idx in range(NUM_LEVELS):
        for k_idx in range(1, ACTION_KIND_DIM):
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
# Exact Schema v3 Feature Dimensions & Slice Offsets (Prefix-Exact with v2)
# ---------------------------------------------------------------------------

HISTORY_LEN: int = 128
V4_HISTORY_LEN: int = 64
V4_HISTORY_DIM: int = 38
# Per history row (42 dims; [0:38] bit-exact with Schema v2):
#   [0:38]:  rel_actor(4) + kind(11) + rank_lvl(16) + size/10(1) +
#            is_pass(1) + is_bomb_family(1) + is_free_lead(1) +
#            wilds_used/2(1) + remaining_after/27(1) + is_valid_event(1)
#   [38:42]: is_beat_partner(1) + is_beat_opp(1) + is_pass_on_opp_nonbomb(1) + spent_ctrl_cards/4(1)
HIST_COL_SIZE: int = 31
HIST_COL_IS_PASS: int = 32
HIST_COL_IS_BOMB_FAMILY: int = 33
HIST_COL_IS_FREE_LEAD: int = 34
HIST_COL_WILDS_USED: int = 35
HIST_COL_REMAINING_AFTER: int = 36
HIST_COL_IS_VALID_EVENT: int = 37
HIST_COL_IS_BEAT_PARTNER: int = 38
HIST_COL_IS_BEAT_OPP: int = 39
HIST_COL_IS_PASS_ON_OPP_NONBOMB: int = 40
HIST_COL_SPENT_CTRL_CARDS: int = 41
HISTORY_DIM: int = 42

# Public state vector layout (606 dims; [0:582] bit-exact with Schema v2):
V4_STATE_DIM: int = 582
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

# Schema v3 State Extensions [582:606] (+24 dims):
STATE_OFFSET_CNT_EQ5: int = 582  # 4 dims: [self, next, partner, prev] == 5
STATE_COL_ANY_OPP_LE5: int = 586
STATE_COL_CTRL_OPP_LE5: int = 587
STATE_COL_CTRL_OPP_LE3: int = 588
STATE_COL_PARTNER_LE5: int = 589
STATE_COL_PARTNER_IN_CTRL: int = 590
STATE_COL_MIN_OPP_CARDS: int = 591
STATE_COL_PARTNER_MINUS_OPP: int = 592
STATE_COL_MY_EST_TURNS: int = 593
STATE_COL_MY_STRANDED_LOW_SINGLES: int = 594
STATE_COL_MY_NAT_STRAIGHTS: int = 595
STATE_COL_MY_TRIPLE_PLUS_FEAS: int = 596
STATE_COL_MY_TOTAL_BOMBS_SF: int = 597
STATE_COL_MY_MAX_BOMB_TIER: int = 598
STATE_COL_MY_OPEN_STRENGTH: int = 599
STATE_COL_UNSEEN_JOKERS: int = 600
STATE_COL_UNSEEN_LEVEL_CARDS: int = 601
STATE_COL_TOTAL_EVENTS_NORM: int = 602
STATE_COL_EVENTS_GT64: int = 603
STATE_COL_TEAM_CTRL_RATIO: int = 604
STATE_COL_OPP_BOMBS_PLAYED: int = 605
STATE_DIM: int = 606

STATE_PUBLIC_SUMMARY_OFFSET: int = STATE_OFFSET_CURRENT_CARDS  # 378
STATE_PUBLIC_SUMMARY_DIM: int = STATE_DIM - STATE_PUBLIC_SUMMARY_OFFSET  # 228

# Vectorized action feature layout (144 dims; [0:128] bit-exact with Schema v2):
V4_ACTION_DIM: int = 128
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

# Schema v3 Action Extensions [128:144] (+16 dims):
ACTION_COL_EST_TURNS_BEFORE: int = 128
ACTION_COL_EST_TURNS_AFTER: int = 129
ACTION_COL_DELTA_EST_TURNS: int = 130
ACTION_COL_STRANDED_LOW_SINGLES_AFTER: int = 131
ACTION_COL_DELTA_STRANDED_LOW_SINGLES: int = 132
ACTION_COL_AFTER_CAN_FINISH_2TURNS: int = 133
ACTION_COL_IS_5PLUS_NONBOMB_FREE_LEAD: int = 134
ACTION_COL_IS_PASS_WHEN_CTRL_OPP_LE5: int = 135
ACTION_COL_IS_PASS_CTRL_OPP_LE5_HAVE_BOMB: int = 136
ACTION_COL_IS_BOMB_INTERCEPT_CTRL_OPP_LE5: int = 137
ACTION_COL_IS_BOMB_EARLY_NON_URGENT: int = 138
ACTION_COL_BOMB_TIER_NORM: int = 139
ACTION_COL_FREE_LEAD_MATCH_PARTNER_LOW: int = 140
ACTION_COL_IS_OVERRIDE_PARTNER_CTRL: int = 141
ACTION_COL_PASS_PRESERVE_PARTNER_LE5: int = 142
ACTION_COL_FREE_LEAD_BLOCK_NEXT_OPP_LE5: int = 143
ACTION_DIM: int = 144

# Privileged OracleCritic full-state layout (698 dims):
PRIVILEGED_PER_SEAT_STATS_DIM: int = 9
PARTNER_MODE_DIM: int = 2
NUM_OPPONENT_BUCKETS: int = 5
OPP_BUCKET_HCO_WINNER: int = 0
OPP_BUCKET_FABLEDAN: int = 1
OPP_BUCKET_PFSP_ANCHOR: int = 2
OPP_BUCKET_PFSP_HIST: int = 3
OPP_BUCKET_V46_CHAMP: int = 4
FULL_STATE_OFFSET_HANDS_NAT: int = 0  # 216
FULL_STATE_OFFSET_HANDS_LVL: int = 216  # 216
FULL_STATE_OFFSET_SEAT_STATS: int = 432  # 36
FULL_STATE_OFFSET_PARTNER_MODE: int = 468  # 2
FULL_STATE_OFFSET_PUBLIC_SUMMARY: int = 470  # 228
FULL_STATE_DIM: int = (
    4 * CARD_DIM + 4 * CARD_DIM + 4 * PRIVILEGED_PER_SEAT_STATS_DIM + PARTNER_MODE_DIM + STATE_PUBLIC_SUMMARY_DIM
)  # 698

# Conserved BeliefHead target dimensions (3x16 + 15; [0:6] bit-exact with Schema v2)
BELIEF_SEATS: int = 3
BELIEF_CATS: int = 16
V4_BELIEF_BOMB_DIM: int = 6
BELIEF_BOMB_DIM: int = 15
BELIEF_THREAT_NAMES: tuple[str, ...] = (
    "next_has_bomb",
    "partner_has_bomb",
    "prev_has_bomb",
    "next_has_sf",
    "partner_has_sf",
    "prev_has_sf",
    "next_has_big_bomb",
    "partner_has_big_bomb",
    "prev_has_big_bomb",
    "next_has_high_ctrl",
    "partner_has_high_ctrl",
    "prev_has_high_ctrl",
    "next_has_5card_combo",
    "partner_has_5card_combo",
    "prev_has_5card_combo",
)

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
    **{c: c for c in IDX_TO_CARD[:52]},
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
    "Pass": "PASS",
    "Single": "Single",
    "SINGLE": "Single",
    "Pair": "Pair",
    "PAIR": "Pair",
    "Triple": "Triple",
    "TRIPLE": "Triple",
    "Trips": "Triple",
    "TRIPS": "Triple",
    "Straight": "Straight",
    "STRAIGHT": "Straight",
    "TriplePlus": "TriplePlus",
    "TRIPLEPLUS": "TriplePlus",
    "ThreeWithTwo": "TriplePlus",
    "THREEWITHTWO": "TriplePlus",
    "FullHouse": "TriplePlus",
    "FULLHOUSE": "TriplePlus",
    "StraightPair": "StraightPair",
    "STRAIGHTPAIR": "StraightPair",
    "ThreePair": "StraightPair",
    "THREEPAIR": "StraightPair",
    "Tube": "StraightPair",
    "TUBE": "StraightPair",
    "StraightTriple": "StraightTriple",
    "STRAIGHTTRIPLE": "StraightTriple",
    "TwoTrips": "StraightTriple",
    "TWOTRIPS": "StraightTriple",
    "Plate": "StraightTriple",
    "PLATE": "StraightTriple",
    "Bomb": "Bomb",
    "BOMB": "Bomb",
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
    res = _CARD_NORMALIZE_MAP.get(card)
    if res is not None:
        return res
    cleaned = str(card).strip().upper()
    res = _CARD_NORMALIZE_MAP.get(cleaned)
    if res is not None:
        return res
    raise ValueError(f"invalid card label: {card!r}")


def card_to_engine(card: str) -> str:
    return _CARD_TO_ENGINE_MAP[normalize_card(card)]


def normalize_level(level: str) -> str:
    res = _LEVEL_NORMALIZE_MAP.get(level)
    if res is not None:
        return res
    cleaned = str(level).strip().upper()
    res = _LEVEL_NORMALIZE_MAP.get(cleaned)
    if res is not None:
        return res
    raise ValueError(f"invalid level label: {level!r}")


def level_to_idx(level: str) -> int:
    return LEVEL_TO_IDX[normalize_level(level)]


def wild_card_label(level: str) -> str:
    return f"H{normalize_level(level)}"


def wild_card_idx(level: str | int) -> int:
    lvl_idx = int(level) if isinstance(level, (int, np.integer)) else level_to_idx(level)
    if not (0 <= lvl_idx < NUM_LEVELS):
        raise ValueError(f"level_idx out of range: {lvl_idx}")
    return HEART_SUIT_IDX * NUM_LEVELS + lvl_idx


def normalize_kind(kind: str | None) -> str:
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
    return _KIND_TO_ENGINE_MAP[normalize_kind(kind)]


def normalize_rank(rank: str | None) -> str:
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
    lvl_idx = level_to_idx(level)
    raw_idx = ALL_RANK_TO_IDX[normalize_rank(rank)]
    return int(LEVEL_RANK_STRENGTH[lvl_idx, raw_idx])


def _compute_schema_sha256() -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "dims": {
            "CARD_DIM": CARD_DIM,
            "NUM_LEVELS": NUM_LEVELS,
            "ACTION_KIND_DIM": ACTION_KIND_DIM,
            "RANK_DIM": RANK_DIM,
            "HISTORY_LEN": HISTORY_LEN,
            "HISTORY_DIM": HISTORY_DIM,
            "STATE_DIM": STATE_DIM,
            "ACTION_DIM": ACTION_DIM,
            "FULL_STATE_DIM": FULL_STATE_DIM,
            "BELIEF_SEATS": BELIEF_SEATS,
            "BELIEF_CATS": BELIEF_CATS,
            "BELIEF_BOMB_DIM": BELIEF_BOMB_DIM,
            "NUM_OPPONENT_BUCKETS": NUM_OPPONENT_BUCKETS,
        },
        "v3_offsets": {
            "HIST_COL_IS_BEAT_PARTNER": HIST_COL_IS_BEAT_PARTNER,
            "HIST_COL_IS_BEAT_OPP": HIST_COL_IS_BEAT_OPP,
            "HIST_COL_IS_PASS_ON_OPP_NONBOMB": HIST_COL_IS_PASS_ON_OPP_NONBOMB,
            "HIST_COL_SPENT_CTRL_CARDS": HIST_COL_SPENT_CTRL_CARDS,
            "STATE_OFFSET_CNT_EQ5": STATE_OFFSET_CNT_EQ5,
            "STATE_COL_OPP_BOMBS_PLAYED": STATE_COL_OPP_BOMBS_PLAYED,
            "ACTION_COL_EST_TURNS_BEFORE": ACTION_COL_EST_TURNS_BEFORE,
            "ACTION_COL_FREE_LEAD_BLOCK_NEXT_OPP_LE5": ACTION_COL_FREE_LEAD_BLOCK_NEXT_OPP_LE5,
        },
        "belief_threats": list(BELIEF_THREAT_NAMES),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


SCHEMA_SHA256: str = _compute_schema_sha256()

# ---------------------------------------------------------------------------
# Dual Shared-Hand Extension (`danks_v5_dual_shared_v1`, zero-OOD additive)
# Strictly preserves base `SCHEMA_VERSION` and `SCHEMA_SHA256` bit-exact.
# ---------------------------------------------------------------------------

SHARED_SCHEMA_VERSION: str = "danks_v5_dual_shared_v1"

# Partner state feature vector [132]:
PARTNER_STATE_OFFSET_HAND_NAT: int = 0       # 54
PARTNER_STATE_OFFSET_HAND_LVL: int = 54      # 54
PARTNER_STATE_OFFSET_STRUCT: int = 108       # 12
PARTNER_STATE_COL_WILD_COUNT: int = 108
PARTNER_STATE_COL_EST_TURNS: int = 109
PARTNER_STATE_COL_STRANDED_LOW_SINGLES: int = 110
PARTNER_STATE_COL_NAT_STRAIGHTS: int = 111
PARTNER_STATE_COL_TRIPLE_PLUS_FEAS: int = 112
PARTNER_STATE_COL_TOTAL_BOMBS_SF: int = 113
PARTNER_STATE_COL_MAX_BOMB_TIER: int = 114
PARTNER_STATE_COL_OPEN_STRENGTH: int = 115
PARTNER_STATE_COL_JOKERS: int = 116
PARTNER_STATE_COL_LEVEL_CARDS: int = 117
PARTNER_STATE_COL_CAN_FINISH_1TURN: int = 118
PARTNER_STATE_COL_CAN_FINISH_2TURNS: int = 119
PARTNER_STATE_OFFSET_TEAM: int = 120         # 12
PARTNER_STATE_COL_TURNS_DIFF: int = 120
PARTNER_STATE_COL_MIN_TEAM_TURNS: int = 121
PARTNER_STATE_COL_TEAM_BOMBS_SF: int = 122
PARTNER_STATE_COL_TEAM_CTRL_ADV: int = 123
PARTNER_STATE_COL_OPP_CAN_FK: int = 124
PARTNER_STATE_COL_OPP_MAX_BOMB_TIER: int = 125
PARTNER_STATE_COL_TEAM_UNBEATABLE_BOMB: int = 126
PARTNER_STATE_COL_OPP_ALIVE_SF_WIN: int = 127
PARTNER_STATE_COL_PARTNER_BEATS_TRICK_NB: int = 128
PARTNER_STATE_COL_PARTNER_BEATS_TRICK_BOMB: int = 129
PARTNER_STATE_COL_PERFECT_INFO_ENDGAME: int = 130
PARTNER_STATE_COL_PARTNER_ACTIVE: int = 131
PARTNER_STATE_DIM: int = 132

# Exact ground-truth partner belief override vector [21]:
#   [0:16]  partner_cat_frac[16] = partner_cat_cnt[c] / unseen_total[c] (0 if unseen == 0)
#   [16:21] partner 5 threats: [has_bomb, has_sf, has_big_bomb, has_high_ctrl, has_5card_combo]
PARTNER_BELIEF_OFFSET_CAT_FRAC: int = 0
PARTNER_BELIEF_OFFSET_THREATS: int = 16
PARTNER_BELIEF_GT_DIM: int = 21

# Per-action exact O(N) partner synergy vector [N, 16]:
SYN_COL_PARTNER_BEATS_NB: int = 0
SYN_COL_PARTNER_BEAT_GAP: int = 1
SYN_COL_EXACT_FEED_WEAK: int = 2
SYN_COL_PARTNER_FINISH_1T_NB: int = 3
SYN_COL_PARTNER_FINISH_1T_BOMB: int = 4
SYN_COL_PASS_PARTNER_BEATS_NB: int = 5
SYN_COL_PASS_PARTNER_NEEDS_BOMB: int = 6
SYN_COL_PASS_PARTNER_CTRL_2T: int = 7
SYN_COL_PASS_PARTNER_CTRL_STUCK: int = 8
SYN_COL_OVERRIDE_PARTNER_FASTER: int = 9
SYN_COL_HIGHEST_VS_OPPS_ONLY: int = 10
SYN_COL_OPP_HIGHER_NORM: int = 11
SYN_COL_BOMB_GT_OPP_MAX: int = 12
SYN_COL_BOMB_PARTNER_CHEAPER: int = 13
SYN_COL_FINISH_JIEFENG_READY: int = 14
SYN_COL_TEAM_MIN_TURNS_AFTER: int = 15
PARTNER_SYNERGY_DIM: int = 16


def _compute_shared_schema_sha256() -> str:
    payload = {
        "base_schema_sha256": SCHEMA_SHA256,
        "shared_schema_version": SHARED_SCHEMA_VERSION,
        "dims": {
            "PARTNER_STATE_DIM": PARTNER_STATE_DIM,
            "PARTNER_BELIEF_GT_DIM": PARTNER_BELIEF_GT_DIM,
            "PARTNER_SYNERGY_DIM": PARTNER_SYNERGY_DIM,
        },
        "offsets": {
            "PARTNER_STATE_OFFSET_HAND_NAT": PARTNER_STATE_OFFSET_HAND_NAT,
            "PARTNER_STATE_OFFSET_HAND_LVL": PARTNER_STATE_OFFSET_HAND_LVL,
            "PARTNER_STATE_OFFSET_STRUCT": PARTNER_STATE_OFFSET_STRUCT,
            "PARTNER_STATE_OFFSET_TEAM": PARTNER_STATE_OFFSET_TEAM,
            "PARTNER_BELIEF_OFFSET_THREATS": PARTNER_BELIEF_OFFSET_THREATS,
            "SYN_COL_TEAM_MIN_TURNS_AFTER": SYN_COL_TEAM_MIN_TURNS_AFTER,
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


SHARED_SCHEMA_SHA256: str = _compute_shared_schema_sha256()
