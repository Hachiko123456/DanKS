// Thread-safe Schema v3 rollout trajectory storage and C++20 offline BC CSR game extractor
// matching DanKS_v5/training/bc_dataset.py (with `step_hist_len` uint16 array).
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "danks_v5/card_repr.hpp"
#include "danks_v5/fast_table.hpp"
#include "danks_v5/schema_constants.hpp"

namespace danks_v5 {

// Per-seat scratch trajectory inside one EnvSlot (reused across episodes to avoid reallocations).
struct SeatTrajectoryBuffer {
    std::vector<float> flat_actions;     // [sum_N * ACTION_DIM]
    std::vector<int64_t> lengths;        // [T]
    std::vector<float> state_feats;      // [T * STATE_DIM]
    std::vector<float> history;          // [T * HISTORY_LEN * HISTORY_DIM]
    std::vector<float> full_state;       // [T * FULL_STATE_DIM]
    std::vector<int64_t> chosen_local_idx;  // [T]
    std::vector<float> old_logp;         // [T]
    std::vector<float> reward;           // [T]
    std::vector<uint8_t> done;           // [T] (0/1, maps directly to np.bool_)
    std::vector<float> belief_dist;      // [T * BELIEF_SEATS * BELIEF_CATS]
    std::vector<float> belief_mask;      // [T * BELIEF_CATS]
    std::vector<float> belief_bombs;     // [T * BELIEF_BOMB_DIM]
    std::vector<int32_t> step_idx;       // [T] global FastTable::step_count at decision time

    // Optional Dual Shared-Hand buffers (populated only when record_shared_partner == true)
    bool has_shared_partner = false;
    std::vector<float> partner_state;     // [T * PARTNER_STATE_DIM]
    std::vector<float> partner_belief_gt; // [T * PARTNER_BELIEF_GT_DIM]
    std::vector<float> action_synergy;    // [sum_N * PARTNER_SYNERGY_DIM]

    int32_t decision_steps = 0;

    SeatTrajectoryBuffer();

    void clear() noexcept;

    inline int32_t num_steps() const noexcept {
        return static_cast<int32_t>(lengths.size());
    }
    inline bool empty() const noexcept { return lengths.empty(); }

    // Append one recorded turn directly from `table` into this trajectory buffer.
    // Returns pointers to the newly appended state [STATE_DIM], history [HISTORY_LEN*HISTORY_DIM],
    // and actions [N*ACTION_DIM] so EnvPool can copy them straight into Pinned Tensor buffers.
    void append_from_table(
        const FastTable& table,
        uint8_t seat,
        uint8_t partner_mode,
        int64_t chosen_idx,
        float logp,
        float** out_state_ptr = nullptr,
        float** out_hist_ptr = nullptr,
        float** out_actions_ptr = nullptr,
        bool record_shared_partner = false,
        float** out_partner_state_ptr = nullptr,
        float** out_partner_belief_ptr = nullptr,
        float** out_action_synergy_ptr = nullptr
    );

    // Patch chosen_local_idx and old_logp for the most recently appended step after GPU inference.
    void patch_last_action(int64_t chosen_idx, float logp);

    // Backfill terminal reward and done=1 on the final recorded step of this seat's trajectory.
    void backfill_terminal(float final_reward) noexcept;
};

// Complete per-episode settlement & telemetry record (used by both RL RolloutCollector and Eval).
struct EpisodeSummary {
    int64_t episode_id = 0;
    uint64_t seed = 0;
    uint8_t level_idx = 0;
    uint8_t first_player = 0;
    uint8_t seat_shift = 0;
    uint8_t partner_mode = 0;
    uint8_t regime_id = 0;
    uint8_t opponent_bucket = 0;
    uint8_t is_vaccine = 0;
    uint8_t record_seat_mask = 0;
    uint8_t team_shared_mask = 0;
    int32_t pfsp_entry_idx = -1;
    int32_t steps = 0;
    int32_t recorded_trajs = 0;
    int32_t recorded_steps = 0;
    int32_t decision_steps = 0;
    int32_t n1_short_circuits = 0;
    uint8_t finish_order[4]{};
    uint8_t ranks_by_seat[4]{};
    int8_t winner_team = -1;
    int8_t rank_inc = 0;
    int8_t bean_mult[4]{};
    float reward_norm[4]{};
};

// Contiguous flattened CSR rollout batch ready for zero-copy transfer to NumPy / CSRRolloutBuffer.
struct RolloutData {
    std::vector<float> flat_actions;     // [total_A * ACTION_DIM]
    std::vector<int64_t> lengths;        // [total_T]
    std::vector<float> state_feats;      // [total_T * STATE_DIM]
    std::vector<float> history;          // [total_T * HISTORY_LEN * HISTORY_DIM]
    std::vector<float> full_state;       // [total_T * FULL_STATE_DIM]
    std::vector<int64_t> partner_mode;   // [total_T]
    std::vector<int64_t> regime_id;      // [total_T]
    std::vector<int64_t> opponent_bucket;// [total_T]
    std::vector<int64_t> episode_id;     // [total_T]
    std::vector<int64_t> seat_id;        // [total_T]
    std::vector<int64_t> chosen_local_idx;  // [total_T]
    std::vector<float> old_logp;         // [total_T]
    std::vector<float> reward;           // [total_T]
    std::vector<uint8_t> done;           // [total_T]
    std::vector<float> belief_dist;      // [total_T * BELIEF_SEATS * BELIEF_CATS]
    std::vector<float> belief_mask;      // [total_T * BELIEF_CATS]
    std::vector<float> belief_bombs;     // [total_T * BELIEF_BOMB_DIM]
    std::vector<int32_t> step_idx;       // [total_T] global table step_count
    std::vector<float> partner_state;     // empty or [total_T * PARTNER_STATE_DIM]
    std::vector<float> partner_belief_gt; // empty or [total_T * PARTNER_BELIEF_GT_DIM]
    std::vector<float> action_synergy;    // empty or [total_A * PARTNER_SYNERGY_DIM]
    std::vector<EpisodeSummary> summaries;

    inline int64_t num_steps() const noexcept {
        return static_cast<int64_t>(lengths.size());
    }
    inline int64_t total_action_tokens() const noexcept {
        return static_cast<int64_t>(flat_actions.size() / static_cast<size_t>(ACTION_DIM));
    }
    void clear() noexcept;
};

// Thread-safe global rollout accumulator committed once per completed episode.
class RolloutStorage {
public:
    RolloutStorage() = default;

    // Atomically append all non-empty recorded seat trajectories and the EpisodeSummary.
    void commit_episode(
        const EpisodeSummary& summary,
        const SeatTrajectoryBuffer seat_trajs[4]
    );

    // Move out all accumulated rollout data & summaries and reset storage to empty.
    RolloutData drain();

    // Discard all accumulated rollout data & summaries.
    void clear();

    size_t completed_episodes() const;

private:
    mutable std::mutex mu_;
    RolloutData data_;
};

// ---------------------------------------------------------------------------
// Offline BC CSR Game Extractor (accelerates DanKS_v5/training/bc_dataset.py)
// ---------------------------------------------------------------------------

struct BCActionInput {
    uint8_t player = 0;            // 0..3
    uint8_t free_lead_before = 0;  // 0/1
    uint8_t is_pass = 0;           // 0/1
    uint8_t kind = 0;              // 0..10 (ACTION_KINDS)
    uint8_t rank = PASS_RANK_IDX;  // 0..15 (ALL_RANKS)
    uint8_t n_cards = 0;           // 0..10
    uint8_t cards[10]{};           // physical card IDs 0..53
};

struct BCGameResult {
    int32_t turns_seen = 0;
    int32_t num_steps = 0;
    int32_t canonical_miss_count = 0;
    std::vector<float> state_feats;        // [num_steps * STATE_DIM]
    std::vector<float> history;            // [num_steps * HISTORY_LEN * HISTORY_DIM]
    std::vector<float> flat_actions;       // [total_A * ACTION_DIM]
    std::vector<int64_t> lengths;          // [num_steps]
    std::vector<int64_t> target_local_idx; // [num_steps]
    std::vector<float> returns;            // [num_steps]
    std::vector<float> belief_dist;        // [num_steps * BELIEF_SEATS * BELIEF_CATS]
    std::vector<uint8_t> belief_mask;      // [num_steps * BELIEF_CATS]
    std::vector<uint8_t> belief_bombs;     // [num_steps * BELIEF_BOMB_DIM]
    std::vector<uint8_t> decision_mask;    // [num_steps]
    std::vector<uint8_t> is_pass_target;   // [num_steps]
    std::vector<uint8_t> is_free_lead;     // [num_steps]
    std::vector<uint16_t> step_hist_len;   // [num_steps]
    std::vector<uint8_t> domain_id;        // [num_steps]
};

// Replay one canonical CW game in C++20 and extract exact lossless Schema v3 CSR arrays
// matching DanKS_v5/training/bc_dataset.py::_extract_single_game_v5 (< 1e-6 float32 parity).
BCGameResult extract_bc_game(
    uint8_t lvl_idx,
    const uint8_t initial_hands[4][27],
    const float reward_norm[4],
    uint8_t kept_seat_mask,
    uint8_t domain_id_val,
    const BCActionInput* actions,
    int num_actions
);

}  // namespace danks_v5
