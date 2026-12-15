// Lightweight 4-seat Guandan state machine (FastTable) for DanKS v5.0 (`danks_v5_schema_v3`):
//   - Jiefeng, exact settlement order, 1:2:4 payouts, max_steps guard
//   - Incremental Schema v3 persistent statistics & per-event tactical flags
//   - Multi-world CRN support: clone(), redeal_hidden_hands(), sample_consistent_world()
#pragma once

#include <cstdint>
#include <cstring>

#include "danks_v5/card_repr.hpp"

namespace danks_v5 {

struct TrickSnapshot {
    uint8_t kind = KIND_PASS_IDX;    // 0=PASS/Lead, 1..10=active play kind
    uint8_t rank = PASS_RANK_IDX;    // 0..15 (ALL_RANKS)
    uint8_t size = 0;                // 0..10
    uint8_t cards[10]{};             // physical card IDs of greater_action
    int8_t greater_pos = -1;         // 0..3 or -1 when free lead
    bool is_free_lead = true;
};

inline constexpr uint8_t HIST_REM_UNKNOWN = 0xFFu;
inline constexpr uint8_t HIST_TACTICAL_BEAT_PARTNER = 0x01u;
inline constexpr uint8_t HIST_TACTICAL_BEAT_OPP = 0x02u;
inline constexpr uint8_t HIST_TACTICAL_PASS_ON_OPP_NONBOMB = 0x04u;
inline constexpr uint8_t HIST_TACTICAL_VALID = 0x80u;

// Count history control cards (BJ, RJ, or any suit of lvl_idx including wild H{lvl}) matching features.py.
inline uint8_t count_history_spent_ctrl_cards(
    const uint8_t* cards,
    uint8_t n_cards,
    uint8_t lvl_idx
) noexcept {
    uint8_t sc = 0;
    const uint8_t nc = (n_cards <= 10) ? n_cards : static_cast<uint8_t>(10);
    for (uint8_t k = 0; k < nc; ++k) {
        const uint8_t c = cards[k];
        if (c == BJ_CARD_IDX || c == RJ_CARD_IDX || (c < 52 && (c % NUM_LEVELS) == lvl_idx)) {
            ++sc;
        }
    }
    return sc;
}

struct CompactHistoryEvent {
    uint8_t abs_seat = 0;
    uint8_t kind = KIND_PASS_IDX;
    uint8_t rank = PASS_RANK_IDX;    // canonical raw rank index (0..15)
    uint8_t size = 0;
    uint8_t is_free_lead = 0;        // 1 if table was free lead before this play, else 0
    uint8_t wilds_used = 0;          // count of H{lvl} in played cards (0 for PASS)
    uint8_t remaining_after = 27;    // hand count of acting seat immediately after event (0..27 or HIST_REM_UNKNOWN)
    uint8_t spent_ctrl_cards = 0;    // count of BJ/RJ/lvl_idx cards (incl. wild) played (0 for PASS)
    uint8_t tactical_flags = 0;      // HIST_TACTICAL_* bitmask (seat-perspective invariant)
    uint8_t cards[10]{};             // played physical cards (retained for FableDan encoder)
    uint8_t n_cards = 0;
};

// O(1) incremental persistent game-memory statistics (Schema v3: state[511:582], [604:606], hist[38:41]).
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
    int8_t active_owner_abs = -1;

    inline void clear() noexcept {
        std::memset(this, 0, sizeof(*this));
        active_kind = KIND_PASS_IDX;
        active_owner_abs = -1;
    }

    // Update persistent stats for one event and return seat-invariant HIST_TACTICAL_* flags.
    inline uint8_t record_event(
        uint8_t abs_seat,
        uint8_t kind,
        uint8_t size,
        bool is_free_lead
    ) noexcept {
        const uint8_t s = abs_seat & 3u;
        const uint8_t team = s & 1u;
        const uint8_t opp_team = team ^ 1u;
        uint8_t flags = HIST_TACTICAL_VALID;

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
            if (active_owner_abs >= 0 &&
                ((static_cast<uint8_t>(active_owner_abs) & 1u) != team) &&
                active_kind != KIND_PASS_IDX &&
                active_kind < ACTION_KIND_DIM &&
                !IS_BOMB_KIND_LUT[active_kind]) {
                flags |= HIST_TACTICAL_PASS_ON_OPP_NONBOMB;
            }
        } else {
            ++play_actions[s];
            if (is_free_lead) {
                ++free_leads_taken[s];
            } else if (active_owner_abs >= 0) {
                const uint8_t owner_team = static_cast<uint8_t>(active_owner_abs) & 1u;
                if (owner_team == team && active_owner_abs != static_cast<int8_t>(s)) {
                    flags |= HIST_TACTICAL_BEAT_PARTNER;
                } else if (owner_team != team) {
                    flags |= HIST_TACTICAL_BEAT_OPP;
                }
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
            active_owner_abs = static_cast<int8_t>(s);
            opp_consec_controls[team] = 0;
            team_consec_passes[team] = 0;
            opp_cards_since_team_play[team] = 0;
            last_team_play_was_bomb[team] =
                (kind < ACTION_KIND_DIM && IS_BOMB_KIND_LUT[kind]) ? 1u : 0u;
            ++opp_consec_controls[opp_team];
            opp_cards_since_team_play[opp_team] =
                static_cast<uint16_t>(opp_cards_since_team_play[opp_team] + size);
        }
        return flags;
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

    // Return an exact independent deep copy of this table state (for M=4 CRN rollouts).
    FastTable clone() const;

    // Multi-world CRN hidden-hand redeal (in-place):
    //   - Keeps hands[my_seat] and played_by_seat[0..3] strictly intact.
    //   - Preserves exact card count hands[s].total for each of the 3 hidden seats s != my_seat.
    //   - Builds the exact unseen card pool (2 - my_hand - total_played), shuffles via
    //     deterministic SplitMix64 Fisher-Yates seeded by `seed`, redistributes to the 3
    //     hidden seats, verifies 108-card conservation, and refreshes legal_actions if needed.
    void redeal_hidden_hands(uint8_t my_seat, uint64_t seed);

    // Non-mutating helper returning a cloned table with hidden hands redealt for `my_seat`.
    FastTable sample_consistent_world(uint8_t my_seat, uint64_t seed) const;

    // Shared-hand CRN multi-world redeal: preserves BOTH `my_seat` AND `partner_seat = (my_seat + 2) & 3`
    // exactly, and deterministically redeals ONLY the 2 opposing seats preserving their exact counts.
    void redeal_two_enemies(uint8_t my_seat, uint64_t seed);
    FastTable sample_consistent_2enemy_world(uint8_t my_seat, uint64_t seed) const;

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
    // or step_count >= max_steps without settling.
    void step(int action_idx);

    // Recompute legal_actions for current_seat (called internally on reset, step, and redeal).
    void refresh_legal_actions();
};

}  // namespace danks_v5
