// AUTO-GENERATED FILE — DO NOT EDIT BY HAND.
// Generated from DanKS_v5/core/schema.py by versions/v5/native/generate_cpp_schema.py.
#pragma once

#include <cstdint>

namespace danks_v5 {

inline constexpr const char* SCHEMA_VERSION = "danks_v5_schema_v3";
inline constexpr const char* SCHEMA_SHA256 = "8a1edd3c6aa144435dceee3e28a4414e0c1fb32c2aa0f40e8ccdb7210d2df133";
inline constexpr const char* SHARED_SCHEMA_VERSION = "danks_v5_dual_shared_v1";
inline constexpr const char* SHARED_SCHEMA_SHA256 = "ec55c9d669e254cbfa77f50a95a41925f7c5d4c4041aa12a0f4c3c22ef76ac48";

inline constexpr int CARD_DIM = 54;
inline constexpr int NUM_LEVELS = 13;
inline constexpr int ACTION_KIND_DIM = 11;
inline constexpr int RANK_DIM = 16;
inline constexpr int BJ_CARD_IDX = 52;
inline constexpr int RJ_CARD_IDX = 53;
inline constexpr int ACE_RANK_IDX = 12;
inline constexpr int BJ_RANK_IDX = 13;
inline constexpr int RJ_RANK_IDX = 14;
inline constexpr int PASS_RANK_IDX = 15;
inline constexpr int HEART_SUIT_IDX = 1;
inline constexpr int NUM_FLUSH_WINDOWS = 40;
inline constexpr int KIND_PASS_IDX = 0;
inline constexpr int KIND_SINGLE_IDX = 1;
inline constexpr int KIND_PAIR_IDX = 2;
inline constexpr int KIND_TRIPLE_IDX = 3;
inline constexpr int KIND_STRAIGHT_IDX = 4;
inline constexpr int KIND_TRIPLE_PLUS_IDX = 5;
inline constexpr int KIND_STRAIGHT_PAIR_IDX = 6;
inline constexpr int KIND_STRAIGHT_TRIPLE_IDX = 7;
inline constexpr int KIND_BOMB_IDX = 8;
inline constexpr int KIND_STRAIGHT_FLUSH_IDX = 9;
inline constexpr int KIND_FOUR_KINGS_IDX = 10;
inline constexpr int V4_HISTORY_LEN = 64;
inline constexpr int V4_HISTORY_DIM = 38;
inline constexpr int V4_STATE_DIM = 582;
inline constexpr int V4_ACTION_DIM = 128;
inline constexpr int V4_BELIEF_BOMB_DIM = 6;
inline constexpr int HISTORY_LEN = 128;
inline constexpr int HIST_COL_SIZE = 31;
inline constexpr int HIST_COL_IS_PASS = 32;
inline constexpr int HIST_COL_IS_BOMB_FAMILY = 33;
inline constexpr int HIST_COL_IS_FREE_LEAD = 34;
inline constexpr int HIST_COL_WILDS_USED = 35;
inline constexpr int HIST_COL_REMAINING_AFTER = 36;
inline constexpr int HIST_COL_IS_VALID_EVENT = 37;
inline constexpr int HIST_COL_IS_BEAT_PARTNER = 38;
inline constexpr int HIST_COL_IS_BEAT_OPP = 39;
inline constexpr int HIST_COL_IS_PASS_ON_OPP_NONBOMB = 40;
inline constexpr int HIST_COL_SPENT_CTRL_CARDS = 41;
inline constexpr int HISTORY_DIM = 42;
inline constexpr int STATE_OFFSET_MY_HAND_NAT = 0;
inline constexpr int STATE_OFFSET_MY_HAND_LVL = 54;
inline constexpr int STATE_OFFSET_UNSEEN_NAT = 108;
inline constexpr int STATE_OFFSET_UNSEEN_LVL = 162;
inline constexpr int STATE_OFFSET_PLAYED_OTHERS = 216;
inline constexpr int STATE_OFFSET_CURRENT_CARDS = 378;
inline constexpr int STATE_OFFSET_CURRENT_KIND = 432;
inline constexpr int STATE_OFFSET_CURRENT_RANK = 443;
inline constexpr int STATE_COL_CURRENT_SIZE = 459;
inline constexpr int STATE_COL_IS_FREE_LEAD = 460;
inline constexpr int STATE_OFFSET_LAST_PLAYER = 461;
inline constexpr int STATE_OFFSET_PUBLIC_COUNTS = 466;
inline constexpr int STATE_OFFSET_LOW_COUNTS = 470;
inline constexpr int STATE_OFFSET_LEVEL_OH = 490;
inline constexpr int STATE_COL_MY_WILD_COUNT = 503;
inline constexpr int STATE_COL_TOTAL_PLAYED = 504;
inline constexpr int STATE_COL_HAND_SIZE = 505;
inline constexpr int STATE_OFFSET_FIRST_FINISHER = 506;
inline constexpr int SEAT_STAT_DIM = 12;
inline constexpr int STATE_OFFSET_SEAT_STATS = 511;
inline constexpr int SEAT_PASS_VOID_DIM = 4;
inline constexpr int STATE_OFFSET_PASS_VOID = 559;
inline constexpr int STATE_OFFSET_PRESSURE = 575;
inline constexpr int STATE_COL_OPP_CONSEC_CONTROLS = 575;
inline constexpr int STATE_COL_TEAM_CONSEC_PASSES = 576;
inline constexpr int STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY = 577;
inline constexpr int STATE_COL_LAST_TEAM_PLAY_WAS_BOMB = 578;
inline constexpr int STATE_COL_ANY_OPP_LE2 = 579;
inline constexpr int STATE_COL_ANY_OPP_EQ1 = 580;
inline constexpr int STATE_COL_PARTNER_LE2 = 581;
inline constexpr int STATE_OFFSET_CNT_EQ5 = 582;
inline constexpr int STATE_COL_ANY_OPP_LE5 = 586;
inline constexpr int STATE_COL_CTRL_OPP_LE5 = 587;
inline constexpr int STATE_COL_CTRL_OPP_LE3 = 588;
inline constexpr int STATE_COL_PARTNER_LE5 = 589;
inline constexpr int STATE_COL_PARTNER_IN_CTRL = 590;
inline constexpr int STATE_COL_MIN_OPP_CARDS = 591;
inline constexpr int STATE_COL_PARTNER_MINUS_OPP = 592;
inline constexpr int STATE_COL_MY_EST_TURNS = 593;
inline constexpr int STATE_COL_MY_STRANDED_LOW_SINGLES = 594;
inline constexpr int STATE_COL_MY_NAT_STRAIGHTS = 595;
inline constexpr int STATE_COL_MY_TRIPLE_PLUS_FEAS = 596;
inline constexpr int STATE_COL_MY_TOTAL_BOMBS_SF = 597;
inline constexpr int STATE_COL_MY_MAX_BOMB_TIER = 598;
inline constexpr int STATE_COL_MY_OPEN_STRENGTH = 599;
inline constexpr int STATE_COL_UNSEEN_JOKERS = 600;
inline constexpr int STATE_COL_UNSEEN_LEVEL_CARDS = 601;
inline constexpr int STATE_COL_TOTAL_EVENTS_NORM = 602;
inline constexpr int STATE_COL_EVENTS_GT64 = 603;
inline constexpr int STATE_COL_TEAM_CTRL_RATIO = 604;
inline constexpr int STATE_COL_OPP_BOMBS_PLAYED = 605;
inline constexpr int STATE_DIM = 606;
inline constexpr int STATE_PUBLIC_SUMMARY_OFFSET = 378;
inline constexpr int STATE_PUBLIC_SUMMARY_DIM = 228;
inline constexpr int ACTION_OFFSET_PLAYED_NAT = 0;
inline constexpr int ACTION_OFFSET_KIND_OH = 54;
inline constexpr int ACTION_OFFSET_RANK_LVL_OH = 65;
inline constexpr int ACTION_COL_NORM_STRENGTH = 81;
inline constexpr int ACTION_COL_MONOTONIC_BEAT_KEY = 82;
inline constexpr int ACTION_COL_CARD_COUNT = 83;
inline constexpr int ACTION_COL_WILDS_USED = 84;
inline constexpr int ACTION_COL_IS_PASS = 85;
inline constexpr int ACTION_COL_IS_BOMB_FAMILY = 86;
inline constexpr int ACTION_COL_IS_FINISHING = 87;
inline constexpr int ACTION_COL_NAT4_BEFORE = 88;
inline constexpr int ACTION_COL_NAT4_AFTER = 89;
inline constexpr int ACTION_COL_NAT5P_BEFORE = 90;
inline constexpr int ACTION_COL_NAT5P_AFTER = 91;
inline constexpr int ACTION_COL_FK_BEFORE = 92;
inline constexpr int ACTION_COL_FK_AFTER = 93;
inline constexpr int ACTION_COL_BROKEN_NATURAL_BOMBS = 94;
inline constexpr int ACTION_COL_BREAKS_ANY_NATURAL_BOMB = 95;
inline constexpr int ACTION_COL_FEASIBLE_SF_BEFORE = 96;
inline constexpr int ACTION_COL_FEASIBLE_SF_AFTER = 97;
inline constexpr int ACTION_COL_NATURAL_SF_BEFORE = 98;
inline constexpr int ACTION_COL_NATURAL_SF_AFTER = 99;
inline constexpr int ACTION_COL_AFTER_WILDS = 100;
inline constexpr int ACTION_COL_AFTER_TOTAL = 101;
inline constexpr int ACTION_COL_WILD_BOMB4P_BEFORE = 102;
inline constexpr int ACTION_COL_WILD_BOMB4P_AFTER = 103;
inline constexpr int ACTION_COL_BREAKS_WILD_BOMB_OR_SF = 104;
inline constexpr int ACTION_COL_NONBOMB_WILD_WASTE = 105;
inline constexpr int ACTION_COL_AFTER_SINGLE_RANKS = 106;
inline constexpr int ACTION_COL_AFTER_PAIR_RANKS = 107;
inline constexpr int ACTION_COL_AFTER_TRIPLE_RANKS = 108;
inline constexpr int ACTION_COL_DELTA_SINGLE_RANKS = 109;
inline constexpr int ACTION_COL_DELTA_PAIR_RANKS = 110;
inline constexpr int ACTION_COL_DELTA_TRIPLE_RANKS = 111;
inline constexpr int ACTION_COL_AFTER_STRAIGHT_WINDOWS = 112;
inline constexpr int ACTION_COL_DELTA_STRAIGHT_WINDOWS = 113;
inline constexpr int ACTION_COL_AFTER_CONTROL_CARDS = 114;
inline constexpr int ACTION_COL_SPENT_CONTROL_CARDS = 115;
inline constexpr int ACTION_COL_LEN_EQ_NEXT = 116;
inline constexpr int ACTION_COL_LEN_EQ_PREV = 117;
inline constexpr int ACTION_COL_LEN_EQ_PARTNER = 118;
inline constexpr int ACTION_COL_NEXT_LE2_PAIR = 119;
inline constexpr int ACTION_COL_PARTNER_EQ1_NONPASS = 120;
inline constexpr int ACTION_COL_IS_FREE_LEAD_CTX = 121;
inline constexpr int ACTION_COL_IS_BOMB_OVER_NONBOMB = 122;
inline constexpr int ACTION_COL_IS_SAME_KIND_FOLLOW = 123;
inline constexpr int ACTION_COL_OPP_EQ1_FREE_SINGLE = 124;
inline constexpr int ACTION_COL_PARTNER_EQ1_FREE_SINGLE = 125;
inline constexpr int ACTION_COL_PARTNER_EQ2_FREE_PAIR = 126;
inline constexpr int ACTION_COL_ONLY_BOMB_RESPONSE = 127;
inline constexpr int ACTION_COL_EST_TURNS_BEFORE = 128;
inline constexpr int ACTION_COL_EST_TURNS_AFTER = 129;
inline constexpr int ACTION_COL_DELTA_EST_TURNS = 130;
inline constexpr int ACTION_COL_STRANDED_LOW_SINGLES_AFTER = 131;
inline constexpr int ACTION_COL_DELTA_STRANDED_LOW_SINGLES = 132;
inline constexpr int ACTION_COL_AFTER_CAN_FINISH_2TURNS = 133;
inline constexpr int ACTION_COL_IS_5PLUS_NONBOMB_FREE_LEAD = 134;
inline constexpr int ACTION_COL_IS_PASS_WHEN_CTRL_OPP_LE5 = 135;
inline constexpr int ACTION_COL_IS_PASS_CTRL_OPP_LE5_HAVE_BOMB = 136;
inline constexpr int ACTION_COL_IS_BOMB_INTERCEPT_CTRL_OPP_LE5 = 137;
inline constexpr int ACTION_COL_IS_BOMB_EARLY_NON_URGENT = 138;
inline constexpr int ACTION_COL_BOMB_TIER_NORM = 139;
inline constexpr int ACTION_COL_FREE_LEAD_MATCH_PARTNER_LOW = 140;
inline constexpr int ACTION_COL_IS_OVERRIDE_PARTNER_CTRL = 141;
inline constexpr int ACTION_COL_PASS_PRESERVE_PARTNER_LE5 = 142;
inline constexpr int ACTION_COL_FREE_LEAD_BLOCK_NEXT_OPP_LE5 = 143;
inline constexpr int ACTION_DIM = 144;
inline constexpr int PRIVILEGED_PER_SEAT_STATS_DIM = 9;
inline constexpr int PARTNER_MODE_DIM = 2;
inline constexpr int NUM_OPPONENT_BUCKETS = 5;
inline constexpr int OPP_BUCKET_HCO_WINNER = 0;
inline constexpr int OPP_BUCKET_FABLEDAN = 1;
inline constexpr int OPP_BUCKET_PFSP_ANCHOR = 2;
inline constexpr int OPP_BUCKET_PFSP_HIST = 3;
inline constexpr int OPP_BUCKET_V46_CHAMP = 4;
inline constexpr int FULL_STATE_OFFSET_HANDS_NAT = 0;
inline constexpr int FULL_STATE_OFFSET_HANDS_LVL = 216;
inline constexpr int FULL_STATE_OFFSET_SEAT_STATS = 432;
inline constexpr int FULL_STATE_OFFSET_PARTNER_MODE = 468;
inline constexpr int FULL_STATE_OFFSET_PUBLIC_SUMMARY = 470;
inline constexpr int FULL_STATE_DIM = 698;
inline constexpr int BELIEF_SEATS = 3;
inline constexpr int BELIEF_CATS = 16;
inline constexpr int BELIEF_BOMB_DIM = 15;
inline constexpr int PARTNER_STATE_OFFSET_HAND_NAT = 0;
inline constexpr int PARTNER_STATE_OFFSET_HAND_LVL = 54;
inline constexpr int PARTNER_STATE_OFFSET_STRUCT = 108;
inline constexpr int PARTNER_STATE_COL_WILD_COUNT = 108;
inline constexpr int PARTNER_STATE_COL_EST_TURNS = 109;
inline constexpr int PARTNER_STATE_COL_STRANDED_LOW_SINGLES = 110;
inline constexpr int PARTNER_STATE_COL_NAT_STRAIGHTS = 111;
inline constexpr int PARTNER_STATE_COL_TRIPLE_PLUS_FEAS = 112;
inline constexpr int PARTNER_STATE_COL_TOTAL_BOMBS_SF = 113;
inline constexpr int PARTNER_STATE_COL_MAX_BOMB_TIER = 114;
inline constexpr int PARTNER_STATE_COL_OPEN_STRENGTH = 115;
inline constexpr int PARTNER_STATE_COL_JOKERS = 116;
inline constexpr int PARTNER_STATE_COL_LEVEL_CARDS = 117;
inline constexpr int PARTNER_STATE_COL_CAN_FINISH_1TURN = 118;
inline constexpr int PARTNER_STATE_COL_CAN_FINISH_2TURNS = 119;
inline constexpr int PARTNER_STATE_OFFSET_TEAM = 120;
inline constexpr int PARTNER_STATE_COL_TURNS_DIFF = 120;
inline constexpr int PARTNER_STATE_COL_MIN_TEAM_TURNS = 121;
inline constexpr int PARTNER_STATE_COL_TEAM_BOMBS_SF = 122;
inline constexpr int PARTNER_STATE_COL_TEAM_CTRL_ADV = 123;
inline constexpr int PARTNER_STATE_COL_OPP_CAN_FK = 124;
inline constexpr int PARTNER_STATE_COL_OPP_MAX_BOMB_TIER = 125;
inline constexpr int PARTNER_STATE_COL_TEAM_UNBEATABLE_BOMB = 126;
inline constexpr int PARTNER_STATE_COL_OPP_ALIVE_SF_WIN = 127;
inline constexpr int PARTNER_STATE_COL_PARTNER_BEATS_TRICK_NB = 128;
inline constexpr int PARTNER_STATE_COL_PARTNER_BEATS_TRICK_BOMB = 129;
inline constexpr int PARTNER_STATE_COL_PERFECT_INFO_ENDGAME = 130;
inline constexpr int PARTNER_STATE_COL_PARTNER_ACTIVE = 131;
inline constexpr int PARTNER_STATE_DIM = 132;
inline constexpr int PARTNER_BELIEF_OFFSET_CAT_FRAC = 0;
inline constexpr int PARTNER_BELIEF_OFFSET_THREATS = 16;
inline constexpr int PARTNER_BELIEF_GT_DIM = 21;
inline constexpr int SYN_COL_PARTNER_BEATS_NB = 0;
inline constexpr int SYN_COL_PARTNER_BEAT_GAP = 1;
inline constexpr int SYN_COL_EXACT_FEED_WEAK = 2;
inline constexpr int SYN_COL_PARTNER_FINISH_1T_NB = 3;
inline constexpr int SYN_COL_PARTNER_FINISH_1T_BOMB = 4;
inline constexpr int SYN_COL_PASS_PARTNER_BEATS_NB = 5;
inline constexpr int SYN_COL_PASS_PARTNER_NEEDS_BOMB = 6;
inline constexpr int SYN_COL_PASS_PARTNER_CTRL_2T = 7;
inline constexpr int SYN_COL_PASS_PARTNER_CTRL_STUCK = 8;
inline constexpr int SYN_COL_OVERRIDE_PARTNER_FASTER = 9;
inline constexpr int SYN_COL_HIGHEST_VS_OPPS_ONLY = 10;
inline constexpr int SYN_COL_OPP_HIGHER_NORM = 11;
inline constexpr int SYN_COL_BOMB_GT_OPP_MAX = 12;
inline constexpr int SYN_COL_BOMB_PARTNER_CHEAPER = 13;
inline constexpr int SYN_COL_FINISH_JIEFENG_READY = 14;
inline constexpr int SYN_COL_TEAM_MIN_TURNS_AFTER = 15;
inline constexpr int PARTNER_SYNERGY_DIM = 16;

inline constexpr uint8_t wild_card_idx(uint8_t lvl_idx) noexcept {
    return static_cast<uint8_t>(HEART_SUIT_IDX * NUM_LEVELS + lvl_idx);
}

inline constexpr bool IS_BOMB_KIND_LUT[ACTION_KIND_DIM] = {
    false, false, false, false, false, false, false, false, true, true, true
};

inline constexpr bool IS_SEQUENCE_KIND_LUT[ACTION_KIND_DIM] = {
    false, false, false, false, true, false, true, true, false, true, false
};

inline constexpr bool IS_FIVE_PLUS_NONBOMB_LUT[ACTION_KIND_DIM] = {
    false, false, false, false, true, true, true, true, false, false, false
};

inline constexpr uint16_t FLUSH_WINDOW_MASK[10] = {
    0x100Fu, 0x001Fu, 0x003Eu, 0x007Cu, 0x00F8u, 0x01F0u, 0x03E0u, 0x07C0u, 0x0F80u, 0x1F00u
};

inline constexpr uint8_t STRAIGHT_WINDOWS_IDX[10][5] = {
    {12, 0, 1, 2, 3},
    {0, 1, 2, 3, 4},
    {1, 2, 3, 4, 5},
    {2, 3, 4, 5, 6},
    {3, 4, 5, 6, 7},
    {4, 5, 6, 7, 8},
    {5, 6, 7, 8, 9},
    {6, 7, 8, 9, 10},
    {7, 8, 9, 10, 11},
    {8, 9, 10, 11, 12}
};

// Per-level 13-bit mask of natural ranks with LEVEL_RANK_STRENGTH[lvl][r] < 8 (strictly below top-5).
inline constexpr uint16_t LOW_RANK_MASK_BY_LEVEL[NUM_LEVELS] = {
    0x01FEu, 0x01FDu, 0x01FBu, 0x01F7u, 0x01EFu, 0x01DFu, 0x01BFu, 0x017Fu, 0x00FFu, 0x00FFu, 0x00FFu, 0x00FFu, 0x00FFu
};

inline constexpr uint8_t LEVEL_PERMS[NUM_LEVELS][CARD_DIM] = {
    {
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 14, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 24, 25, 13, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36,
        37, 38, 26, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 39, 52, 53
    },
    {
        0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 13, 15, 16, 17, 18,
        19, 20, 21, 22, 23, 24, 25, 14, 26, 28, 29, 30, 31, 32, 33, 34, 35, 36,
        37, 38, 27, 39, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 40, 52, 53
    },
    {
        0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 2, 13, 14, 16, 17, 18,
        19, 20, 21, 22, 23, 24, 25, 15, 26, 27, 29, 30, 31, 32, 33, 34, 35, 36,
        37, 38, 28, 39, 40, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 41, 52, 53
    },
    {
        0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 3, 13, 14, 15, 17, 18,
        19, 20, 21, 22, 23, 24, 25, 16, 26, 27, 28, 30, 31, 32, 33, 34, 35, 36,
        37, 38, 29, 39, 40, 41, 43, 44, 45, 46, 47, 48, 49, 50, 51, 42, 52, 53
    },
    {
        0, 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 4, 13, 14, 15, 16, 18,
        19, 20, 21, 22, 23, 24, 25, 17, 26, 27, 28, 29, 31, 32, 33, 34, 35, 36,
        37, 38, 30, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 43, 52, 53
    },
    {
        0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 5, 13, 14, 15, 16, 17,
        19, 20, 21, 22, 23, 24, 25, 18, 26, 27, 28, 29, 30, 32, 33, 34, 35, 36,
        37, 38, 31, 39, 40, 41, 42, 43, 45, 46, 47, 48, 49, 50, 51, 44, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 6, 13, 14, 15, 16, 17,
        18, 20, 21, 22, 23, 24, 25, 19, 26, 27, 28, 29, 30, 31, 33, 34, 35, 36,
        37, 38, 32, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 45, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 7, 13, 14, 15, 16, 17,
        18, 19, 21, 22, 23, 24, 25, 20, 26, 27, 28, 29, 30, 31, 32, 34, 35, 36,
        37, 38, 33, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50, 51, 46, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 8, 13, 14, 15, 16, 17,
        18, 19, 20, 22, 23, 24, 25, 21, 26, 27, 28, 29, 30, 31, 32, 33, 35, 36,
        37, 38, 34, 39, 40, 41, 42, 43, 44, 45, 46, 48, 49, 50, 51, 47, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 9, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 23, 24, 25, 22, 26, 27, 28, 29, 30, 31, 32, 33, 34, 36,
        37, 38, 35, 39, 40, 41, 42, 43, 44, 45, 46, 47, 49, 50, 51, 48, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 10, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 24, 25, 23, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
        37, 38, 36, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50, 51, 49, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 25, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
        36, 38, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 51, 50, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
        36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53
    }
};

inline constexpr uint8_t LEVEL_INV_PERMS[NUM_LEVELS][CARD_DIM] = {
    {
        12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 25, 13, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 38, 26, 27, 28, 29, 30, 31, 32, 33, 34,
        35, 36, 37, 51, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52, 53
    },
    {
        0, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 25, 14, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 26, 38, 27, 28, 29, 30, 31, 32, 33, 34,
        35, 36, 37, 39, 51, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52, 53
    },
    {
        0, 1, 12, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 25, 15, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 38, 28, 29, 30, 31, 32, 33, 34,
        35, 36, 37, 39, 40, 51, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52, 53
    },
    {
        0, 1, 2, 12, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 25, 16,
        17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 38, 29, 30, 31, 32, 33, 34,
        35, 36, 37, 39, 40, 41, 51, 42, 43, 44, 45, 46, 47, 48, 49, 50, 52, 53
    },
    {
        0, 1, 2, 3, 12, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 25,
        17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 38, 30, 31, 32, 33, 34,
        35, 36, 37, 39, 40, 41, 42, 51, 43, 44, 45, 46, 47, 48, 49, 50, 52, 53
    },
    {
        0, 1, 2, 3, 4, 12, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17,
        25, 18, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 38, 31, 32, 33, 34,
        35, 36, 37, 39, 40, 41, 42, 43, 51, 44, 45, 46, 47, 48, 49, 50, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17,
        18, 25, 19, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 31, 38, 32, 33, 34,
        35, 36, 37, 39, 40, 41, 42, 43, 44, 51, 45, 46, 47, 48, 49, 50, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 12, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17,
        18, 19, 25, 20, 21, 22, 23, 24, 26, 27, 28, 29, 30, 31, 32, 38, 33, 34,
        35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 51, 46, 47, 48, 49, 50, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 10, 11, 13, 14, 15, 16, 17,
        18, 19, 20, 25, 21, 22, 23, 24, 26, 27, 28, 29, 30, 31, 32, 33, 38, 34,
        35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 51, 47, 48, 49, 50, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 9, 10, 11, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 25, 22, 23, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 38,
        35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 51, 48, 49, 50, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 10, 11, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 25, 23, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
        38, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 51, 49, 50, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 25, 24, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
        36, 38, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 51, 50, 52, 53
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
        18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35,
        36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53
    }
};

inline constexpr uint8_t LEVEL_RANK_STRENGTH[NUM_LEVELS][RANK_DIM] = {
    {12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15},
    {0, 12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15},
    {0, 1, 12, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15},
    {0, 1, 2, 12, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15},
    {0, 1, 2, 3, 12, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15},
    {0, 1, 2, 3, 4, 12, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 12, 7, 8, 9, 10, 11, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 7, 12, 8, 9, 10, 11, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 9, 10, 11, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 10, 11, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 11, 13, 14, 15},
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}
};

inline constexpr uint8_t BELIEF_CAT_LUT[NUM_LEVELS][CARD_DIM] = {
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1, 2, 3, 4,
        5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 13, 2, 3, 4,
        5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 13, 3, 4,
        5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 13, 4,
        5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 13,
        5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4,
        13, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4,
        5, 13, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4,
        5, 6, 13, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4,
        5, 6, 7, 13, 9, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4,
        5, 6, 7, 8, 13, 10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4,
        5, 6, 7, 8, 9, 13, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4,
        5, 6, 7, 8, 9, 10, 13, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    },
    {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 2, 3, 4,
        5, 6, 7, 8, 9, 10, 11, 13, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
        10, 11, 12, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15
    }
};

// 67-token sorted ASCII rank table (1..67; 0 reserved for empty CanonKey slots).
// Row 0 = unprotected token rank ('2'..'A' with 10='T', 'BJ', 'RJ');
// Row 1 = protected physical card ASCII rank ('S2'..'SA','H2'..'HA','C2'..'CA','D2'..'DA','BJ','RJ').
inline constexpr uint8_t ASCII_TOKEN_RANK[2][CARD_DIM] = {
    {
        1, 2, 3, 4, 5, 6, 7, 8, 67, 50, 52, 51, 9, 1, 2, 3, 4, 5,
        6, 7, 8, 67, 50, 52, 51, 9, 1, 2, 3, 4, 5, 6, 7, 8, 67, 50,
        52, 51, 9, 1, 2, 3, 4, 5, 6, 7, 8, 67, 50, 52, 51, 9, 10, 53
    },
    {
        54, 55, 56, 57, 58, 59, 60, 61, 66, 63, 65, 64, 62, 37, 38, 39, 40, 41,
        42, 43, 44, 49, 46, 48, 47, 45, 11, 12, 13, 14, 15, 16, 17, 18, 23, 20,
        22, 21, 19, 24, 25, 26, 27, 28, 29, 30, 31, 36, 33, 35, 34, 32, 10, 53
    }
};

inline constexpr float ACTION_NORM_STRENGTH_LUT[NUM_LEVELS][ACTION_KIND_DIM][RANK_DIM] = {
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.85714287f, 0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.85714287f, 0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.85714287f, 0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.85714287f, 0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.85714287f, 0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.85714287f, 0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.85714287f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.85714287f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.85714287f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.85714287f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.85714287f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.85714287f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.85714287f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.85714287f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.85714287f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.85714287f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.85714287f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.85714287f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.85714287f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.85714287f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.85714287f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.85714287f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.85714287f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.85714287f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.85714287f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.85714287f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.85714287f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.85714287f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.85714287f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.85714287f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.85714287f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.85714287f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.85714287f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.85714287f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.85714287f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.85714287f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.85714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.85714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.85714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.85714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.85714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.85714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.85714287f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.85714287f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.85714287f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.85714287f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.85714287f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.85714287f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.85714287f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.85714287f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.85714287f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.85714287f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.85714287f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.85714287f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.85714287f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.85714287f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.85714287f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.85714287f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.85714287f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.85714287f, 0.64285713f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.85714287f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.85714287f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.85714287f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.85714287f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.85714287f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.85714287f, 0.71428573f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.85714287f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.85714287f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.85714287f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.85714287f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.85714287f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.85714287f, 0.78571427f, 0.92857140f, 1.00000000f, 1.07142854f}
    },
    {
        {0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f},
        {0.00000000f, 0.07142857f, 0.14285715f, 0.21428572f, 0.28571430f, 0.35714287f, 0.42857143f, 0.50000000f, 0.57142860f, 0.64285713f, 0.71428573f, 0.78571427f, 0.85714287f, 0.92857140f, 1.00000000f, 1.07142854f}
    }
};

}  // namespace danks_v5
