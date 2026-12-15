// Lightweight 4-seat Guandan state machine (FastTable) matching guandan/engine/table.py
// and DanKS_v4/rl/env_v4.py (Jiefeng, exact settlement order, 1:2:4 payouts, max_steps guard).
#pragma once

#include <cstdint>

#include "danks_v4/card_repr.hpp"

namespace danks_v4 {

struct TrickSnapshot {
    uint8_t kind = KIND_PASS_IDX;    // 0=PASS/Lead, 1..10=active play kind
    uint8_t rank = PASS_RANK_IDX;    // 0..15 (ALL_RANKS)
    uint8_t size = 0;                // 0..10
    uint8_t cards[10]{};             // physical card IDs of greater_action
    int8_t greater_pos = -1;         // 0..3 or -1 when free lead
    bool is_free_lead = true;
};

inline constexpr uint8_t HIST_REM_UNKNOWN = 0xFFu;

struct CompactHistoryEvent {
    uint8_t abs_seat = 0;
    uint8_t kind = KIND_PASS_IDX;
    uint8_t rank = PASS_RANK_IDX;    // canonical raw rank index (0..15)
    uint8_t size = 0;
    uint8_t is_free_lead = 0;        // 1 if table was free lead before this play, else 0
    uint8_t wilds_used = 0;          // count of H{lvl} in played cards (0 for PASS)
    uint8_t remaining_after = 27;    // hand count of acting seat immediately after event (0..27 or HIST_REM_UNKNOWN)
    uint8_t cards[10]{};             // played physical cards (retained for FableDan encoder)
    uint8_t n_cards = 0;
};

// O(1) incremental persistent game-memory statistics (Schema v2: state[511:582]).
struct FastTablePersistentStats {
    uint16_t play_actions[4]{};
    uint16_t pass_actions[4]{};
    uint16_t free_leads_taken[4]{};
    uint16_t single_plays[4]{};
    uint16_t pair_plays[4]{};
    uint16_t triple_or_3p2_plays[4]{};
    uint16_t seq_plays[4]{};
    uint16_t bomb4_plays[4]{};
    uint16_t bomb5p_plays[4]{};
    uint16_t sf_plays[4]{};
    uint16_t fk_plays[4]{};

    uint16_t pass_on_single[4]{};
    uint16_t pass_on_pair[4]{};
    uint16_t pass_on_combo[4]{};
    uint16_t pass_on_bomb[4]{};

    uint16_t opp_consec_controls[2]{};
    uint16_t team_consec_passes[2]{};
    uint16_t opp_cards_since_team_play[2]{};
    uint8_t last_team_play_was_bomb[2]{};
    uint8_t active_kind = KIND_PASS_IDX;

    inline void clear() noexcept {
        std::memset(this, 0, sizeof(*this));
        active_kind = KIND_PASS_IDX;
    }

    inline void record_event(
        uint8_t abs_seat,
        uint8_t kind,
        uint8_t size,
        bool is_free_lead
    ) noexcept {
        const uint8_t s = abs_seat & 3u;
        const uint8_t team = s & 1u;
        const uint8_t opp_team = team ^ 1u;
        if (kind == KIND_PASS_IDX) {
            ++pass_actions[s];
            ++team_consec_passes[team];
            if (active_kind == KIND_SINGLE_IDX) {
                ++pass_on_single[s];
            } else if (active_kind == KIND_PAIR_IDX) {
                ++pass_on_pair[s];
            } else if (active_kind == KIND_TRIPLE_IDX ||
                       active_kind == KIND_TRIPLE_PLUS_IDX ||
                       active_kind == KIND_STRAIGHT_IDX ||
                       active_kind == KIND_STRAIGHT_PAIR_IDX ||
                       active_kind == KIND_STRAIGHT_TRIPLE_IDX) {
                ++pass_on_combo[s];
            } else if (active_kind < ACTION_KIND_DIM && IS_BOMB_KIND_LUT[active_kind]) {
                ++pass_on_bomb[s];
            }
        } else {
            ++play_actions[s];
            if (is_free_lead) {
                ++free_leads_taken[s];
            }
            switch (kind) {
                case KIND_SINGLE_IDX:
                    ++single_plays[s];
                    break;
                case KIND_PAIR_IDX:
                    ++pair_plays[s];
                    break;
                case KIND_TRIPLE_IDX:
                case KIND_TRIPLE_PLUS_IDX:
                    ++triple_or_3p2_plays[s];
                    break;
                case KIND_STRAIGHT_IDX:
                case KIND_STRAIGHT_PAIR_IDX:
                case KIND_STRAIGHT_TRIPLE_IDX:
                    ++seq_plays[s];
                    break;
                case KIND_BOMB_IDX:
                    if (size == 4) {
                        ++bomb4_plays[s];
                    } else if (size >= 5) {
                        ++bomb5p_plays[s];
                    }
                    break;
                case KIND_STRAIGHT_FLUSH_IDX:
                    ++sf_plays[s];
                    break;
                case KIND_FOUR_KINGS_IDX:
                    ++fk_plays[s];
                    break;
                default:
                    break;
            }
            active_kind = kind;
            opp_consec_controls[team] = 0;
            team_consec_passes[team] = 0;
            opp_cards_since_team_play[team] = 0;
            last_team_play_was_bomb[team] =
                (kind < ACTION_KIND_DIM && IS_BOMB_KIND_LUT[kind]) ? 1u : 0u;
            ++opp_consec_controls[opp_team];
            opp_cards_since_team_play[opp_team] =
                static_cast<uint16_t>(opp_cards_since_team_play[opp_team] + size);
        }
    }
};

struct FastTable {
    static constexpr uint16_t HISTORY_CAP = 512;

    uint8_t lvl_idx = 0;
    uint8_t first_player = 0;
    uint8_t seat_shift = 0;
    uint8_t current_seat = 0;
    uint16_t step_count = 0;
    uint16_t max_steps = 512;
    bool done = false;

    HandState hands[4]{};
    uint8_t played_by_seat[4][CARD_DIM]{};
    TrickSnapshot trick{};
    uint8_t finish_order[4]{};
    uint8_t finish_count = 0;

    CompactHistoryEvent history[HISTORY_CAP]{};
    uint16_t history_len = 0;
    FastTablePersistentStats stats{};

    // Settlement outputs (valid when done == true)
    int8_t winner_team = -1;
    int8_t rank_inc = 0;
    uint8_t ranks_by_seat[4]{};  // 1..4 per seat
    int8_t bean_mult[4]{};       // +-4, +-2, +-1
    float reward_norm[4]{};      // bean_mult / 4.0f

    // Current turn's deduplicated canonical legal actions
    ActionList legal_actions;

    // Reset from explicit 4x27 physical card IDs (0..53); verifies exact 108-card double-deck conservation.
    void reset_from_hands(
        uint8_t lvl,
        uint8_t fp,
        const uint8_t dealt_hands[4][27],
        uint8_t shift = 0
    );

    // Reset with deterministic SplitMix64 Fisher-Yates deal; lvl_opt/fp_opt < 0 selects from seed.
    void reset_seeded(
        uint64_t seed,
        int8_t lvl_opt = -1,
        int8_t fp_opt = -1,
        uint8_t shift = 0
    );

    // Advance by one canonical legal action index in [0, legal_actions.size() - 1].
    // Throws std::runtime_error if table is already done, action_idx is out of range,
    // or step_count >= max_steps without settling (strictly matching env_v4.py).
    void step(int action_idx);

    // Recompute legal_actions for current_seat (called internally on reset and step).
    void refresh_legal_actions();
};

}  // namespace danks_v4
