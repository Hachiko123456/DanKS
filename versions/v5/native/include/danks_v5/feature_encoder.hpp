// Zero-heap in-place Schema v3 feature encoders matching DanKS_v5/core/features.py (< 1e-6 parity).
#pragma once

#include <cstdint>

#include "danks_v5/card_repr.hpp"
#include "danks_v5/fast_table.hpp"

namespace danks_v5 {

inline constexpr int8_t FIRST_FINISHER_AUTO = -2;

// Result of the deterministic O(13) greedy hand-turns & stranded-low-singles estimator.
struct HandTurnEstimate {
    float est_turns = 0.0f;
    int stranded_low_singles = 0;
    int nat_straights_extracted = 0;
};

// Exact C++20 port of DanKS_v5/core/features.py::estimate_hand_turns_batch for one hand.
HandTurnEstimate estimate_hand_turns(
    const uint8_t nat_rank_cnt[NUM_LEVELS],
    int bj_cnt,
    int rj_cnt,
    int wild_cnt,
    int total_cards,
    uint8_t lvl_idx
) noexcept;

// Encode public state [STATE_DIM=606] and right-aligned history [HISTORY_LEN=128, HISTORY_DIM=42]
// for `seat` from a FastTable snapshot (writes directly into caller buffers, zero heap allocs).
void encode_public_state(
    const FastTable& table,
    uint8_t seat,
    float* out_state,
    float* out_hist
) noexcept;

// Stateless raw public state + history encoder (supports real-game replay & parity tests).
// Processes ALL `num_history_events` for persistent state stats [511:582], [602:606], and right-aligns
// the last `HISTORY_LEN=128` events into `out_hist` ([128, 42]).
// Pass `first_finisher_rel = FIRST_FINISHER_AUTO` to auto-infer identically to Python `None`.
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

// Encode all legal actions in `table.legal_actions` into caller buffer `[N, ACTION_DIM=144]`.
void encode_actions_batch(
    const FastTable& table,
    uint8_t seat,
    float* out_actions
) noexcept;

// Stateless raw action batch encoder for any HandState + CompactAction array ([N, ACTION_DIM=144]).
void encode_actions_raw(
    const HandState& hand,
    uint8_t lvl_idx,
    const CompactAction* actions,
    int num_actions,
    const int32_t public_counts_rel[4],
    bool is_free_lead,
    uint8_t trick_kind,
    float* out_actions,
    int8_t last_player_rel = -1
) noexcept;

// Encode training-only privileged full state [FULL_STATE_DIM=698] for OracleCritic.
void encode_privileged_full_state(
    const FastTable& table,
    uint8_t seat,
    uint8_t partner_mode,  // 0=wild_partner, 1=self_play
    const float* state_vec,
    float* out_full
) noexcept;

// Stateless raw privileged full state encoder ([FULL_STATE_DIM=698]).
void encode_privileged_full_state_raw(
    uint8_t my_seat,
    uint8_t lvl_idx,
    const uint8_t all_4_hands_cw[4][CARD_DIM],
    uint8_t partner_mode,
    const float* state_vec,
    float* out_full
) noexcept;

// Encode conserved 3x16 + 15 belief targets for [next_opp, partner, prev_opp].
void encode_belief_targets(
    const FastTable& table,
    uint8_t seat,
    float* out_dist_3x16,
    float* out_mask_16,
    float* out_bombs_15
) noexcept;

// Stateless raw belief target encoder (3x16 + 15).
void encode_belief_targets_raw(
    uint8_t my_seat,
    uint8_t lvl_idx,
    const uint8_t all_4_hands_cw[4][CARD_DIM],
    float* out_dist_3x16,
    float* out_mask_16,
    float* out_bombs_15
) noexcept;

// Encode Dual Shared-Hand extension (`danks_v5_dual_shared_v1`) from a FastTable snapshot:
//   - `out_partner_state_132` : [PARTNER_STATE_DIM=132] partner hand + struct + team/opp bounds (optional if nullptr)
//   - `out_partner_belief_21` : [PARTNER_BELIEF_GT_DIM=21] exact partner cat fractions [16] + 5 threats (optional if nullptr)
//   - `out_action_synergy_Nx16`: [N, PARTNER_SYNERGY_DIM=16] per-action exact O(N) synergy features (optional if nullptr;
//                                requires `seat == table.current_seat` when non-null)
void encode_shared_partner_features(
    const FastTable& table,
    uint8_t seat,
    float* out_partner_state_132,
    float* out_partner_belief_21,
    float* out_action_synergy_Nx16
) noexcept;

}  // namespace danks_v5
