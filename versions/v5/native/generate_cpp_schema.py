"""Auto-generate C++20 ``schema_constants.hpp`` directly from ``DanKS_v5.core.schema``.

Single source of truth guard:
  - Never hand-edit ``versions/v5/native/include/danks_v5/schema_constants.hpp``.
  - Run ``python versions/v5/native/generate_cpp_schema.py`` to regenerate.
  - Run ``python versions/v5/native/generate_cpp_schema.py --check`` in CI / tests
    to assert zero byte drift between Python ``schema.py`` and C++ headers.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_NATIVE_DIR = _THIS_FILE.parent
_V5_ROOT = _NATIVE_DIR.parent
_REPO_ROOT = _V5_ROOT.parents[1] if len(_V5_ROOT.parents) >= 2 else _V5_ROOT
for _p in (str(_V5_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import DanKS_v5.core.schema as S  # noqa: E402

DEFAULT_OUTPUT_PATH: Path = (
    _NATIVE_DIR / "include" / "danks_v5" / "schema_constants.hpp"
)


def _fmt_u8_1d(values: list[int], per_line: int = 16, indent: str = "    ") -> str:
    lines: list[str] = []
    for i in range(0, len(values), per_line):
        chunk = ", ".join(str(int(v)) for v in values[i : i + per_line])
        lines.append(f"{indent}{chunk}")
    return ",\n".join(lines)


def _fmt_u8_2d(mat: np.ndarray, per_row_inline: bool = True) -> str:
    rows: list[str] = []
    for r in range(mat.shape[0]):
        vals = [int(x) for x in mat[r].tolist()]
        if per_row_inline and len(vals) <= 20:
            rows.append("    {" + ", ".join(str(v) for v in vals) + "}")
        else:
            inner = _fmt_u8_1d(vals, per_line=18, indent="        ")
            rows.append("    {\n" + inner + "\n    }")
    return ",\n".join(rows)


def _fmt_float_3d(arr: np.ndarray) -> str:
    d0, d1, d2 = arr.shape
    blocks: list[str] = []
    for i in range(d0):
        rows: list[str] = []
        for j in range(d1):
            vals = ", ".join(f"{float(arr[i, j, k]):.8f}f" for k in range(d2))
            rows.append("        {" + vals + "}")
        blocks.append("    {\n" + ",\n".join(rows) + "\n    }")
    return ",\n".join(blocks)


def render_schema_header() -> str:
    """Render deterministic LF-normalized C++20 ``schema_constants.hpp`` text."""
    flush_masks: list[int] = []
    for win in S.STRAIGHT_WINDOWS_IDX:
        m = 0
        for r_idx in win:
            m |= 1 << int(r_idx)
        flush_masks.append(m)

    low_rank_masks: list[int] = []
    for lvl_idx in range(S.NUM_LEVELS):
        m = 0
        for r_idx in range(S.NUM_LEVELS):
            if int(S.LEVEL_RANK_STRENGTH[lvl_idx, r_idx]) < 8:
                m |= 1 << r_idx
        low_rank_masks.append(m)

    straight_win_mat = np.asarray(S.STRAIGHT_WINDOWS_IDX, dtype=np.int64)

    belief_cat_lut = np.zeros((S.NUM_LEVELS, S.CARD_DIM), dtype=np.int64)
    for lvl_idx in range(S.NUM_LEVELS):
        for c in range(S.CARD_DIM):
            belief_cat_lut[lvl_idx, c] = int(np.argmax(S.BELIEF_CAT_MAT_BY_LEVEL[lvl_idx, c]))

    is_seq_lut = [i in S.SEQUENCE_KIND_INDICES for i in range(S.ACTION_KIND_DIM)]
    is_five_plus_nonbomb_lut = [i in S.FIVE_PLUS_NONBOMB_INDICES for i in range(S.ACTION_KIND_DIM)]

    scalar_consts: list[tuple[str, int]] = [
        ("CARD_DIM", S.CARD_DIM),
        ("NUM_LEVELS", S.NUM_LEVELS),
        ("ACTION_KIND_DIM", S.ACTION_KIND_DIM),
        ("RANK_DIM", S.RANK_DIM),
        ("BJ_CARD_IDX", S.BJ_CARD_IDX),
        ("RJ_CARD_IDX", S.RJ_CARD_IDX),
        ("ACE_RANK_IDX", S.ACE_RANK_IDX),
        ("BJ_RANK_IDX", S.BJ_RANK_IDX),
        ("RJ_RANK_IDX", S.RJ_RANK_IDX),
        ("PASS_RANK_IDX", S.PASS_RANK_IDX),
        ("HEART_SUIT_IDX", S.HEART_SUIT_IDX),
        ("NUM_FLUSH_WINDOWS", S.NUM_FLUSH_WINDOWS),
        ("KIND_PASS_IDX", S.KIND_PASS_IDX),
        ("KIND_SINGLE_IDX", S.KIND_SINGLE_IDX),
        ("KIND_PAIR_IDX", S.KIND_PAIR_IDX),
        ("KIND_TRIPLE_IDX", S.KIND_TRIPLE_IDX),
        ("KIND_STRAIGHT_IDX", S.KIND_STRAIGHT_IDX),
        ("KIND_TRIPLE_PLUS_IDX", S.KIND_TRIPLE_PLUS_IDX),
        ("KIND_STRAIGHT_PAIR_IDX", S.KIND_STRAIGHT_PAIR_IDX),
        ("KIND_STRAIGHT_TRIPLE_IDX", S.KIND_STRAIGHT_TRIPLE_IDX),
        ("KIND_BOMB_IDX", S.KIND_BOMB_IDX),
        ("KIND_STRAIGHT_FLUSH_IDX", S.KIND_STRAIGHT_FLUSH_IDX),
        ("KIND_FOUR_KINGS_IDX", S.KIND_FOUR_KINGS_IDX),
        # v4 prefix constants
        ("V4_HISTORY_LEN", S.V4_HISTORY_LEN),
        ("V4_HISTORY_DIM", S.V4_HISTORY_DIM),
        ("V4_STATE_DIM", S.V4_STATE_DIM),
        ("V4_ACTION_DIM", S.V4_ACTION_DIM),
        ("V4_BELIEF_BOMB_DIM", S.V4_BELIEF_BOMB_DIM),
        # History layout [128, 42]
        ("HISTORY_LEN", S.HISTORY_LEN),
        ("HIST_COL_SIZE", S.HIST_COL_SIZE),
        ("HIST_COL_IS_PASS", S.HIST_COL_IS_PASS),
        ("HIST_COL_IS_BOMB_FAMILY", S.HIST_COL_IS_BOMB_FAMILY),
        ("HIST_COL_IS_FREE_LEAD", S.HIST_COL_IS_FREE_LEAD),
        ("HIST_COL_WILDS_USED", S.HIST_COL_WILDS_USED),
        ("HIST_COL_REMAINING_AFTER", S.HIST_COL_REMAINING_AFTER),
        ("HIST_COL_IS_VALID_EVENT", S.HIST_COL_IS_VALID_EVENT),
        ("HIST_COL_IS_BEAT_PARTNER", S.HIST_COL_IS_BEAT_PARTNER),
        ("HIST_COL_IS_BEAT_OPP", S.HIST_COL_IS_BEAT_OPP),
        ("HIST_COL_IS_PASS_ON_OPP_NONBOMB", S.HIST_COL_IS_PASS_ON_OPP_NONBOMB),
        ("HIST_COL_SPENT_CTRL_CARDS", S.HIST_COL_SPENT_CTRL_CARDS),
        ("HISTORY_DIM", S.HISTORY_DIM),
        # Public state layout [606] ([0:582] bit-exact v2 + [582:606] v3)
        ("STATE_OFFSET_MY_HAND_NAT", S.STATE_OFFSET_MY_HAND_NAT),
        ("STATE_OFFSET_MY_HAND_LVL", S.STATE_OFFSET_MY_HAND_LVL),
        ("STATE_OFFSET_UNSEEN_NAT", S.STATE_OFFSET_UNSEEN_NAT),
        ("STATE_OFFSET_UNSEEN_LVL", S.STATE_OFFSET_UNSEEN_LVL),
        ("STATE_OFFSET_PLAYED_OTHERS", S.STATE_OFFSET_PLAYED_OTHERS),
        ("STATE_OFFSET_CURRENT_CARDS", S.STATE_OFFSET_CURRENT_CARDS),
        ("STATE_OFFSET_CURRENT_KIND", S.STATE_OFFSET_CURRENT_KIND),
        ("STATE_OFFSET_CURRENT_RANK", S.STATE_OFFSET_CURRENT_RANK),
        ("STATE_COL_CURRENT_SIZE", S.STATE_COL_CURRENT_SIZE),
        ("STATE_COL_IS_FREE_LEAD", S.STATE_COL_IS_FREE_LEAD),
        ("STATE_OFFSET_LAST_PLAYER", S.STATE_OFFSET_LAST_PLAYER),
        ("STATE_OFFSET_PUBLIC_COUNTS", S.STATE_OFFSET_PUBLIC_COUNTS),
        ("STATE_OFFSET_LOW_COUNTS", S.STATE_OFFSET_LOW_COUNTS),
        ("STATE_OFFSET_LEVEL_OH", S.STATE_OFFSET_LEVEL_OH),
        ("STATE_COL_MY_WILD_COUNT", S.STATE_COL_MY_WILD_COUNT),
        ("STATE_COL_TOTAL_PLAYED", S.STATE_COL_TOTAL_PLAYED),
        ("STATE_COL_HAND_SIZE", S.STATE_COL_HAND_SIZE),
        ("STATE_OFFSET_FIRST_FINISHER", S.STATE_OFFSET_FIRST_FINISHER),
        ("SEAT_STAT_DIM", S.SEAT_STAT_DIM),
        ("STATE_OFFSET_SEAT_STATS", S.STATE_OFFSET_SEAT_STATS),
        ("SEAT_PASS_VOID_DIM", S.SEAT_PASS_VOID_DIM),
        ("STATE_OFFSET_PASS_VOID", S.STATE_OFFSET_PASS_VOID),
        ("STATE_OFFSET_PRESSURE", S.STATE_OFFSET_PRESSURE),
        ("STATE_COL_OPP_CONSEC_CONTROLS", S.STATE_COL_OPP_CONSEC_CONTROLS),
        ("STATE_COL_TEAM_CONSEC_PASSES", S.STATE_COL_TEAM_CONSEC_PASSES),
        ("STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY", S.STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY),
        ("STATE_COL_LAST_TEAM_PLAY_WAS_BOMB", S.STATE_COL_LAST_TEAM_PLAY_WAS_BOMB),
        ("STATE_COL_ANY_OPP_LE2", S.STATE_COL_ANY_OPP_LE2),
        ("STATE_COL_ANY_OPP_EQ1", S.STATE_COL_ANY_OPP_EQ1),
        ("STATE_COL_PARTNER_LE2", S.STATE_COL_PARTNER_LE2),
        # Schema v3 State Extensions [582:606]
        ("STATE_OFFSET_CNT_EQ5", S.STATE_OFFSET_CNT_EQ5),
        ("STATE_COL_ANY_OPP_LE5", S.STATE_COL_ANY_OPP_LE5),
        ("STATE_COL_CTRL_OPP_LE5", S.STATE_COL_CTRL_OPP_LE5),
        ("STATE_COL_CTRL_OPP_LE3", S.STATE_COL_CTRL_OPP_LE3),
        ("STATE_COL_PARTNER_LE5", S.STATE_COL_PARTNER_LE5),
        ("STATE_COL_PARTNER_IN_CTRL", S.STATE_COL_PARTNER_IN_CTRL),
        ("STATE_COL_MIN_OPP_CARDS", S.STATE_COL_MIN_OPP_CARDS),
        ("STATE_COL_PARTNER_MINUS_OPP", S.STATE_COL_PARTNER_MINUS_OPP),
        ("STATE_COL_MY_EST_TURNS", S.STATE_COL_MY_EST_TURNS),
        ("STATE_COL_MY_STRANDED_LOW_SINGLES", S.STATE_COL_MY_STRANDED_LOW_SINGLES),
        ("STATE_COL_MY_NAT_STRAIGHTS", S.STATE_COL_MY_NAT_STRAIGHTS),
        ("STATE_COL_MY_TRIPLE_PLUS_FEAS", S.STATE_COL_MY_TRIPLE_PLUS_FEAS),
        ("STATE_COL_MY_TOTAL_BOMBS_SF", S.STATE_COL_MY_TOTAL_BOMBS_SF),
        ("STATE_COL_MY_MAX_BOMB_TIER", S.STATE_COL_MY_MAX_BOMB_TIER),
        ("STATE_COL_MY_OPEN_STRENGTH", S.STATE_COL_MY_OPEN_STRENGTH),
        ("STATE_COL_UNSEEN_JOKERS", S.STATE_COL_UNSEEN_JOKERS),
        ("STATE_COL_UNSEEN_LEVEL_CARDS", S.STATE_COL_UNSEEN_LEVEL_CARDS),
        ("STATE_COL_TOTAL_EVENTS_NORM", S.STATE_COL_TOTAL_EVENTS_NORM),
        ("STATE_COL_EVENTS_GT64", S.STATE_COL_EVENTS_GT64),
        ("STATE_COL_TEAM_CTRL_RATIO", S.STATE_COL_TEAM_CTRL_RATIO),
        ("STATE_COL_OPP_BOMBS_PLAYED", S.STATE_COL_OPP_BOMBS_PLAYED),
        ("STATE_DIM", S.STATE_DIM),
        ("STATE_PUBLIC_SUMMARY_OFFSET", S.STATE_PUBLIC_SUMMARY_OFFSET),
        ("STATE_PUBLIC_SUMMARY_DIM", S.STATE_PUBLIC_SUMMARY_DIM),
        # Action feature layout [144] ([0:128] bit-exact v2 + [128:144] v3)
        ("ACTION_OFFSET_PLAYED_NAT", S.ACTION_OFFSET_PLAYED_NAT),
        ("ACTION_OFFSET_KIND_OH", S.ACTION_OFFSET_KIND_OH),
        ("ACTION_OFFSET_RANK_LVL_OH", S.ACTION_OFFSET_RANK_LVL_OH),
        ("ACTION_COL_NORM_STRENGTH", S.ACTION_COL_NORM_STRENGTH),
        ("ACTION_COL_MONOTONIC_BEAT_KEY", S.ACTION_COL_MONOTONIC_BEAT_KEY),
        ("ACTION_COL_CARD_COUNT", S.ACTION_COL_CARD_COUNT),
        ("ACTION_COL_WILDS_USED", S.ACTION_COL_WILDS_USED),
        ("ACTION_COL_IS_PASS", S.ACTION_COL_IS_PASS),
        ("ACTION_COL_IS_BOMB_FAMILY", S.ACTION_COL_IS_BOMB_FAMILY),
        ("ACTION_COL_IS_FINISHING", S.ACTION_COL_IS_FINISHING),
        ("ACTION_COL_NAT4_BEFORE", S.ACTION_COL_NAT4_BEFORE),
        ("ACTION_COL_NAT4_AFTER", S.ACTION_COL_NAT4_AFTER),
        ("ACTION_COL_NAT5P_BEFORE", S.ACTION_COL_NAT5P_BEFORE),
        ("ACTION_COL_NAT5P_AFTER", S.ACTION_COL_NAT5P_AFTER),
        ("ACTION_COL_FK_BEFORE", S.ACTION_COL_FK_BEFORE),
        ("ACTION_COL_FK_AFTER", S.ACTION_COL_FK_AFTER),
        ("ACTION_COL_BROKEN_NATURAL_BOMBS", S.ACTION_COL_BROKEN_NATURAL_BOMBS),
        ("ACTION_COL_BREAKS_ANY_NATURAL_BOMB", S.ACTION_COL_BREAKS_ANY_NATURAL_BOMB),
        ("ACTION_COL_FEASIBLE_SF_BEFORE", S.ACTION_COL_FEASIBLE_SF_BEFORE),
        ("ACTION_COL_FEASIBLE_SF_AFTER", S.ACTION_COL_FEASIBLE_SF_AFTER),
        ("ACTION_COL_NATURAL_SF_BEFORE", S.ACTION_COL_NATURAL_SF_BEFORE),
        ("ACTION_COL_NATURAL_SF_AFTER", S.ACTION_COL_NATURAL_SF_AFTER),
        ("ACTION_COL_AFTER_WILDS", S.ACTION_COL_AFTER_WILDS),
        ("ACTION_COL_AFTER_TOTAL", S.ACTION_COL_AFTER_TOTAL),
        ("ACTION_COL_WILD_BOMB4P_BEFORE", S.ACTION_COL_WILD_BOMB4P_BEFORE),
        ("ACTION_COL_WILD_BOMB4P_AFTER", S.ACTION_COL_WILD_BOMB4P_AFTER),
        ("ACTION_COL_BREAKS_WILD_BOMB_OR_SF", S.ACTION_COL_BREAKS_WILD_BOMB_OR_SF),
        ("ACTION_COL_NONBOMB_WILD_WASTE", S.ACTION_COL_NONBOMB_WILD_WASTE),
        ("ACTION_COL_AFTER_SINGLE_RANKS", S.ACTION_COL_AFTER_SINGLE_RANKS),
        ("ACTION_COL_AFTER_PAIR_RANKS", S.ACTION_COL_AFTER_PAIR_RANKS),
        ("ACTION_COL_AFTER_TRIPLE_RANKS", S.ACTION_COL_AFTER_TRIPLE_RANKS),
        ("ACTION_COL_DELTA_SINGLE_RANKS", S.ACTION_COL_DELTA_SINGLE_RANKS),
        ("ACTION_COL_DELTA_PAIR_RANKS", S.ACTION_COL_DELTA_PAIR_RANKS),
        ("ACTION_COL_DELTA_TRIPLE_RANKS", S.ACTION_COL_DELTA_TRIPLE_RANKS),
        ("ACTION_COL_AFTER_STRAIGHT_WINDOWS", S.ACTION_COL_AFTER_STRAIGHT_WINDOWS),
        ("ACTION_COL_DELTA_STRAIGHT_WINDOWS", S.ACTION_COL_DELTA_STRAIGHT_WINDOWS),
        ("ACTION_COL_AFTER_CONTROL_CARDS", S.ACTION_COL_AFTER_CONTROL_CARDS),
        ("ACTION_COL_SPENT_CONTROL_CARDS", S.ACTION_COL_SPENT_CONTROL_CARDS),
        ("ACTION_COL_LEN_EQ_NEXT", S.ACTION_COL_LEN_EQ_NEXT),
        ("ACTION_COL_LEN_EQ_PREV", S.ACTION_COL_LEN_EQ_PREV),
        ("ACTION_COL_LEN_EQ_PARTNER", S.ACTION_COL_LEN_EQ_PARTNER),
        ("ACTION_COL_NEXT_LE2_PAIR", S.ACTION_COL_NEXT_LE2_PAIR),
        ("ACTION_COL_PARTNER_EQ1_NONPASS", S.ACTION_COL_PARTNER_EQ1_NONPASS),
        ("ACTION_COL_IS_FREE_LEAD_CTX", S.ACTION_COL_IS_FREE_LEAD_CTX),
        ("ACTION_COL_IS_BOMB_OVER_NONBOMB", S.ACTION_COL_IS_BOMB_OVER_NONBOMB),
        ("ACTION_COL_IS_SAME_KIND_FOLLOW", S.ACTION_COL_IS_SAME_KIND_FOLLOW),
        ("ACTION_COL_OPP_EQ1_FREE_SINGLE", S.ACTION_COL_OPP_EQ1_FREE_SINGLE),
        ("ACTION_COL_PARTNER_EQ1_FREE_SINGLE", S.ACTION_COL_PARTNER_EQ1_FREE_SINGLE),
        ("ACTION_COL_PARTNER_EQ2_FREE_PAIR", S.ACTION_COL_PARTNER_EQ2_FREE_PAIR),
        ("ACTION_COL_ONLY_BOMB_RESPONSE", S.ACTION_COL_ONLY_BOMB_RESPONSE),
        # Schema v3 Action Extensions [128:144]
        ("ACTION_COL_EST_TURNS_BEFORE", S.ACTION_COL_EST_TURNS_BEFORE),
        ("ACTION_COL_EST_TURNS_AFTER", S.ACTION_COL_EST_TURNS_AFTER),
        ("ACTION_COL_DELTA_EST_TURNS", S.ACTION_COL_DELTA_EST_TURNS),
        ("ACTION_COL_STRANDED_LOW_SINGLES_AFTER", S.ACTION_COL_STRANDED_LOW_SINGLES_AFTER),
        ("ACTION_COL_DELTA_STRANDED_LOW_SINGLES", S.ACTION_COL_DELTA_STRANDED_LOW_SINGLES),
        ("ACTION_COL_AFTER_CAN_FINISH_2TURNS", S.ACTION_COL_AFTER_CAN_FINISH_2TURNS),
        ("ACTION_COL_IS_5PLUS_NONBOMB_FREE_LEAD", S.ACTION_COL_IS_5PLUS_NONBOMB_FREE_LEAD),
        ("ACTION_COL_IS_PASS_WHEN_CTRL_OPP_LE5", S.ACTION_COL_IS_PASS_WHEN_CTRL_OPP_LE5),
        ("ACTION_COL_IS_PASS_CTRL_OPP_LE5_HAVE_BOMB", S.ACTION_COL_IS_PASS_CTRL_OPP_LE5_HAVE_BOMB),
        ("ACTION_COL_IS_BOMB_INTERCEPT_CTRL_OPP_LE5", S.ACTION_COL_IS_BOMB_INTERCEPT_CTRL_OPP_LE5),
        ("ACTION_COL_IS_BOMB_EARLY_NON_URGENT", S.ACTION_COL_IS_BOMB_EARLY_NON_URGENT),
        ("ACTION_COL_BOMB_TIER_NORM", S.ACTION_COL_BOMB_TIER_NORM),
        ("ACTION_COL_FREE_LEAD_MATCH_PARTNER_LOW", S.ACTION_COL_FREE_LEAD_MATCH_PARTNER_LOW),
        ("ACTION_COL_IS_OVERRIDE_PARTNER_CTRL", S.ACTION_COL_IS_OVERRIDE_PARTNER_CTRL),
        ("ACTION_COL_PASS_PRESERVE_PARTNER_LE5", S.ACTION_COL_PASS_PRESERVE_PARTNER_LE5),
        ("ACTION_COL_FREE_LEAD_BLOCK_NEXT_OPP_LE5", S.ACTION_COL_FREE_LEAD_BLOCK_NEXT_OPP_LE5),
        ("ACTION_DIM", S.ACTION_DIM),
        # Privileged OracleCritic full-state layout [698]
        ("PRIVILEGED_PER_SEAT_STATS_DIM", S.PRIVILEGED_PER_SEAT_STATS_DIM),
        ("PARTNER_MODE_DIM", S.PARTNER_MODE_DIM),
        ("NUM_OPPONENT_BUCKETS", S.NUM_OPPONENT_BUCKETS),
        ("OPP_BUCKET_HCO_WINNER", S.OPP_BUCKET_HCO_WINNER),
        ("OPP_BUCKET_FABLEDAN", S.OPP_BUCKET_FABLEDAN),
        ("OPP_BUCKET_PFSP_ANCHOR", S.OPP_BUCKET_PFSP_ANCHOR),
        ("OPP_BUCKET_PFSP_HIST", S.OPP_BUCKET_PFSP_HIST),
        ("OPP_BUCKET_V46_CHAMP", S.OPP_BUCKET_V46_CHAMP),
        ("FULL_STATE_OFFSET_HANDS_NAT", S.FULL_STATE_OFFSET_HANDS_NAT),
        ("FULL_STATE_OFFSET_HANDS_LVL", S.FULL_STATE_OFFSET_HANDS_LVL),
        ("FULL_STATE_OFFSET_SEAT_STATS", S.FULL_STATE_OFFSET_SEAT_STATS),
        ("FULL_STATE_OFFSET_PARTNER_MODE", S.FULL_STATE_OFFSET_PARTNER_MODE),
        ("FULL_STATE_OFFSET_PUBLIC_SUMMARY", S.FULL_STATE_OFFSET_PUBLIC_SUMMARY),
        ("FULL_STATE_DIM", S.FULL_STATE_DIM),
        # Belief targets (3 x 16 + 15)
        ("BELIEF_SEATS", S.BELIEF_SEATS),
        ("BELIEF_CATS", S.BELIEF_CATS),
        ("BELIEF_BOMB_DIM", S.BELIEF_BOMB_DIM),
        # Dual Shared-Hand Extension (`danks_v5_dual_shared_v1`)
        ("PARTNER_STATE_OFFSET_HAND_NAT", S.PARTNER_STATE_OFFSET_HAND_NAT),
        ("PARTNER_STATE_OFFSET_HAND_LVL", S.PARTNER_STATE_OFFSET_HAND_LVL),
        ("PARTNER_STATE_OFFSET_STRUCT", S.PARTNER_STATE_OFFSET_STRUCT),
        ("PARTNER_STATE_COL_WILD_COUNT", S.PARTNER_STATE_COL_WILD_COUNT),
        ("PARTNER_STATE_COL_EST_TURNS", S.PARTNER_STATE_COL_EST_TURNS),
        ("PARTNER_STATE_COL_STRANDED_LOW_SINGLES", S.PARTNER_STATE_COL_STRANDED_LOW_SINGLES),
        ("PARTNER_STATE_COL_NAT_STRAIGHTS", S.PARTNER_STATE_COL_NAT_STRAIGHTS),
        ("PARTNER_STATE_COL_TRIPLE_PLUS_FEAS", S.PARTNER_STATE_COL_TRIPLE_PLUS_FEAS),
        ("PARTNER_STATE_COL_TOTAL_BOMBS_SF", S.PARTNER_STATE_COL_TOTAL_BOMBS_SF),
        ("PARTNER_STATE_COL_MAX_BOMB_TIER", S.PARTNER_STATE_COL_MAX_BOMB_TIER),
        ("PARTNER_STATE_COL_OPEN_STRENGTH", S.PARTNER_STATE_COL_OPEN_STRENGTH),
        ("PARTNER_STATE_COL_JOKERS", S.PARTNER_STATE_COL_JOKERS),
        ("PARTNER_STATE_COL_LEVEL_CARDS", S.PARTNER_STATE_COL_LEVEL_CARDS),
        ("PARTNER_STATE_COL_CAN_FINISH_1TURN", S.PARTNER_STATE_COL_CAN_FINISH_1TURN),
        ("PARTNER_STATE_COL_CAN_FINISH_2TURNS", S.PARTNER_STATE_COL_CAN_FINISH_2TURNS),
        ("PARTNER_STATE_OFFSET_TEAM", S.PARTNER_STATE_OFFSET_TEAM),
        ("PARTNER_STATE_COL_TURNS_DIFF", S.PARTNER_STATE_COL_TURNS_DIFF),
        ("PARTNER_STATE_COL_MIN_TEAM_TURNS", S.PARTNER_STATE_COL_MIN_TEAM_TURNS),
        ("PARTNER_STATE_COL_TEAM_BOMBS_SF", S.PARTNER_STATE_COL_TEAM_BOMBS_SF),
        ("PARTNER_STATE_COL_TEAM_CTRL_ADV", S.PARTNER_STATE_COL_TEAM_CTRL_ADV),
        ("PARTNER_STATE_COL_OPP_CAN_FK", S.PARTNER_STATE_COL_OPP_CAN_FK),
        ("PARTNER_STATE_COL_OPP_MAX_BOMB_TIER", S.PARTNER_STATE_COL_OPP_MAX_BOMB_TIER),
        ("PARTNER_STATE_COL_TEAM_UNBEATABLE_BOMB", S.PARTNER_STATE_COL_TEAM_UNBEATABLE_BOMB),
        ("PARTNER_STATE_COL_OPP_ALIVE_SF_WIN", S.PARTNER_STATE_COL_OPP_ALIVE_SF_WIN),
        ("PARTNER_STATE_COL_PARTNER_BEATS_TRICK_NB", S.PARTNER_STATE_COL_PARTNER_BEATS_TRICK_NB),
        ("PARTNER_STATE_COL_PARTNER_BEATS_TRICK_BOMB", S.PARTNER_STATE_COL_PARTNER_BEATS_TRICK_BOMB),
        ("PARTNER_STATE_COL_PERFECT_INFO_ENDGAME", S.PARTNER_STATE_COL_PERFECT_INFO_ENDGAME),
        ("PARTNER_STATE_COL_PARTNER_ACTIVE", S.PARTNER_STATE_COL_PARTNER_ACTIVE),
        ("PARTNER_STATE_DIM", S.PARTNER_STATE_DIM),
        ("PARTNER_BELIEF_OFFSET_CAT_FRAC", S.PARTNER_BELIEF_OFFSET_CAT_FRAC),
        ("PARTNER_BELIEF_OFFSET_THREATS", S.PARTNER_BELIEF_OFFSET_THREATS),
        ("PARTNER_BELIEF_GT_DIM", S.PARTNER_BELIEF_GT_DIM),
        ("SYN_COL_PARTNER_BEATS_NB", S.SYN_COL_PARTNER_BEATS_NB),
        ("SYN_COL_PARTNER_BEAT_GAP", S.SYN_COL_PARTNER_BEAT_GAP),
        ("SYN_COL_EXACT_FEED_WEAK", S.SYN_COL_EXACT_FEED_WEAK),
        ("SYN_COL_PARTNER_FINISH_1T_NB", S.SYN_COL_PARTNER_FINISH_1T_NB),
        ("SYN_COL_PARTNER_FINISH_1T_BOMB", S.SYN_COL_PARTNER_FINISH_1T_BOMB),
        ("SYN_COL_PASS_PARTNER_BEATS_NB", S.SYN_COL_PASS_PARTNER_BEATS_NB),
        ("SYN_COL_PASS_PARTNER_NEEDS_BOMB", S.SYN_COL_PASS_PARTNER_NEEDS_BOMB),
        ("SYN_COL_PASS_PARTNER_CTRL_2T", S.SYN_COL_PASS_PARTNER_CTRL_2T),
        ("SYN_COL_PASS_PARTNER_CTRL_STUCK", S.SYN_COL_PASS_PARTNER_CTRL_STUCK),
        ("SYN_COL_OVERRIDE_PARTNER_FASTER", S.SYN_COL_OVERRIDE_PARTNER_FASTER),
        ("SYN_COL_HIGHEST_VS_OPPS_ONLY", S.SYN_COL_HIGHEST_VS_OPPS_ONLY),
        ("SYN_COL_OPP_HIGHER_NORM", S.SYN_COL_OPP_HIGHER_NORM),
        ("SYN_COL_BOMB_GT_OPP_MAX", S.SYN_COL_BOMB_GT_OPP_MAX),
        ("SYN_COL_BOMB_PARTNER_CHEAPER", S.SYN_COL_BOMB_PARTNER_CHEAPER),
        ("SYN_COL_FINISH_JIEFENG_READY", S.SYN_COL_FINISH_JIEFENG_READY),
        ("SYN_COL_TEAM_MIN_TURNS_AFTER", S.SYN_COL_TEAM_MIN_TURNS_AFTER),
        ("PARTNER_SYNERGY_DIM", S.PARTNER_SYNERGY_DIM),
    ]

    lines: list[str] = [
        "// AUTO-GENERATED FILE — DO NOT EDIT BY HAND.",
        "// Generated from DanKS_v5/core/schema.py by versions/v5/native/generate_cpp_schema.py.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "namespace danks_v5 {",
        "",
        f'inline constexpr const char* SCHEMA_VERSION = "{S.SCHEMA_VERSION}";',
        f'inline constexpr const char* SCHEMA_SHA256 = "{S.SCHEMA_SHA256}";',
        f'inline constexpr const char* SHARED_SCHEMA_VERSION = "{S.SHARED_SCHEMA_VERSION}";',
        f'inline constexpr const char* SHARED_SCHEMA_SHA256 = "{S.SHARED_SCHEMA_SHA256}";',
        "",
    ]

    for name, val in scalar_consts:
        lines.append(f"inline constexpr int {name} = {int(val)};")

    lines.extend(
        [
            "",
            "inline constexpr uint8_t wild_card_idx(uint8_t lvl_idx) noexcept {",
            "    return static_cast<uint8_t>(HEART_SUIT_IDX * NUM_LEVELS + lvl_idx);",
            "}",
            "",
            "inline constexpr bool IS_BOMB_KIND_LUT[ACTION_KIND_DIM] = {",
            "    " + ", ".join("true" if bool(x) else "false" for x in S.IS_BOMB_KIND_LUT.tolist()),
            "};",
            "",
            "inline constexpr bool IS_SEQUENCE_KIND_LUT[ACTION_KIND_DIM] = {",
            "    " + ", ".join("true" if x else "false" for x in is_seq_lut),
            "};",
            "",
            "inline constexpr bool IS_FIVE_PLUS_NONBOMB_LUT[ACTION_KIND_DIM] = {",
            "    " + ", ".join("true" if x else "false" for x in is_five_plus_nonbomb_lut),
            "};",
            "",
            "inline constexpr uint16_t FLUSH_WINDOW_MASK[10] = {",
            "    " + ", ".join(f"0x{m:04X}u" for m in flush_masks),
            "};",
            "",
            "inline constexpr uint8_t STRAIGHT_WINDOWS_IDX[10][5] = {",
            _fmt_u8_2d(straight_win_mat, per_row_inline=True),
            "};",
            "",
            "// Per-level 13-bit mask of natural ranks with LEVEL_RANK_STRENGTH[lvl][r] < 8 (strictly below top-5).",
            "inline constexpr uint16_t LOW_RANK_MASK_BY_LEVEL[NUM_LEVELS] = {",
            "    " + ", ".join(f"0x{m:04X}u" for m in low_rank_masks),
            "};",
            "",
            "inline constexpr uint8_t LEVEL_PERMS[NUM_LEVELS][CARD_DIM] = {",
            _fmt_u8_2d(S.LEVEL_PERMS, per_row_inline=False),
            "};",
            "",
            "inline constexpr uint8_t LEVEL_INV_PERMS[NUM_LEVELS][CARD_DIM] = {",
            _fmt_u8_2d(S.LEVEL_INV_PERMS, per_row_inline=False),
            "};",
            "",
            "inline constexpr uint8_t LEVEL_RANK_STRENGTH[NUM_LEVELS][RANK_DIM] = {",
            _fmt_u8_2d(S.LEVEL_RANK_STRENGTH, per_row_inline=True),
            "};",
            "",
            "inline constexpr uint8_t BELIEF_CAT_LUT[NUM_LEVELS][CARD_DIM] = {",
            _fmt_u8_2d(belief_cat_lut, per_row_inline=False),
            "};",
            "",
            "// 67-token sorted ASCII rank table (1..67; 0 reserved for empty CanonKey slots).",
            "// Row 0 = unprotected token rank ('2'..'A' with 10='T', 'BJ', 'RJ');",
            "// Row 1 = protected physical card ASCII rank ('S2'..'SA','H2'..'HA','C2'..'CA','D2'..'DA','BJ','RJ').",
            "inline constexpr uint8_t ASCII_TOKEN_RANK[2][CARD_DIM] = {",
            _fmt_u8_2d(S.ASCII_TOKEN_RANK, per_row_inline=False),
            "};",
            "",
            "inline constexpr float ACTION_NORM_STRENGTH_LUT[NUM_LEVELS][ACTION_KIND_DIM][RANK_DIM] = {",
            _fmt_float_3d(S.ACTION_NORM_STRENGTH_LUT),
            "};",
            "",
            "}  // namespace danks_v5",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or check C++20 schema_constants.hpp from DanKS_v5.core.schema."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output header path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing output header matches generated content byte-for-byte.",
    )
    args = parser.parse_args(argv)
    out_path: Path = args.output.resolve()
    rendered = render_schema_header()
    rendered_bytes = rendered.encode("utf-8")

    if args.check:
        if not out_path.is_file():
            sys.stderr.write(f"ERROR: schema header missing: {out_path}\n")
            return 1
        existing_bytes = out_path.read_bytes()
        if existing_bytes != rendered_bytes:
            sys.stderr.write(
                f"ERROR: schema header drift detected at {out_path}; "
                f"run `python versions/v5/native/generate_cpp_schema.py` to regenerate.\n"
            )
            return 1
        print(f"OK: {out_path} matches DanKS_v5.core.schema (SHA256={S.SCHEMA_SHA256[:16]}...)")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(rendered_bytes)
    print(f"Generated {out_path} ({len(rendered_bytes)} bytes, SHA256={S.SCHEMA_SHA256[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
