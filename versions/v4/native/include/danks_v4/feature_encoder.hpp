// Zero-heap in-place feature encoders matching DanKS_v4/core/features.py (< 1e-6 parity).
#pragma once

#include <cstdint>

#include "danks_v4/card_repr.hpp"
#include "danks_v4/fast_table.hpp"

namespace danks_v4 {

inline constexpr int8_t FIRST_FINISHER_AUTO = -2;

// Encode public state [STATE_DIM=582] and right-aligned history [HISTORY_LEN=64, HISTORY_DIM=38]
// for `seat` from a FastTable snapshot (writes directly into caller buffers, zero heap allocs).
void encode_public_state(
    const FastTable& table,
    uint8_t seat,
    float* out_state,
    float* out_hist
) noexcept;

// Stateless raw public state + history encoder (supports real-game replay & parity tests).
// Processes ALL `num_history_events` for persistent state stats [511:582] and right-aligns the
// last `HISTORY_LEN=64` events into `out_hist`. Pass `first_finisher_rel = FIRST_FINISHER_AUTO`
// to auto-infer from `public_counts_rel` and history identically to Python `first_finisher_rel=None`.
void encode_public_state_raw(
    uint8_t my_seat,
    uint8_t lvl_idx,
    const uint8_t my_hand_54[CARD_DIM],
    const int32_t public_counts_rel[4],
    const uint8_t played_rel_4x54[4][CARD_DIM],
    bool is_free_lead,
    uint8_t trick_kind,
    uint8_t trick_rank,
    uint8_t trick_size,
    const uint8_t trick_cards_54[CARD_DIM],
    int8_t last_player_rel,  // -1 when none/free lead, else 0..3
    const CompactHistoryEvent* history_events,
    int num_history_events,
    float* out_state,
    float* out_hist,
    int8_t first_finisher_rel = FIRST_FINISHER_AUTO,
    const FastTablePersistentStats* precomputed_stats = nullptr
) noexcept;

// Encode all legal actions in `table.legal_actions` into caller buffer `[N, ACTION_DIM=128]`.
void encode_actions_batch(
    const FastTable& table,
    uint8_t seat,
    float* out_actions
) noexcept;

// Stateless raw action batch encoder for any HandState + ActionList.
void encode_actions_raw(
    const HandState& hand,
    uint8_t lvl_idx,
    const CompactAction* actions,
    int num_actions,
    const int32_t public_counts_rel[4],
    bool is_free_lead,
    uint8_t trick_kind,
    float* out_actions
) noexcept;

// Encode training-only privileged full state [FULL_STATE_DIM=674] for OracleCritic.
void encode_privileged_full_state(
    const FastTable& table,
    uint8_t seat,
    uint8_t partner_mode,  // 0=wild_partner, 1=self_play
    const float* state_vec,
    float* out_full
) noexcept;

// Stateless raw privileged full state encoder.
void encode_privileged_full_state_raw(
    uint8_t my_seat,
    uint8_t lvl_idx,
    const uint8_t all_4_hands_cw[4][CARD_DIM],
    uint8_t partner_mode,
    const float* state_vec,
    float* out_full
) noexcept;

// Encode conserved 3x16 + 6 belief targets for [next_opp, partner, prev_opp].
void encode_belief_targets(
    const FastTable& table,
    uint8_t seat,
    float* out_dist_3x16,
    float* out_mask_16,
    float* out_bombs_6
) noexcept;

// Stateless raw belief target encoder.
void encode_belief_targets_raw(
    uint8_t my_seat,
    uint8_t lvl_idx,
    const uint8_t all_4_hands_cw[4][CARD_DIM],
    float* out_dist_3x16,
    float* out_mask_16,
    float* out_bombs_6
) noexcept;

}  // namespace danks_v4
