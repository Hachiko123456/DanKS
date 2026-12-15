// In-process multi-threaded VectorizedEnvPool (also exposed as BatchedEnvPool) for DanKS v5.0:
//   - Zero-GIL C++20 worker pool driving FastTable + Schema v3 encoding + FableDan encoding
//   - Automatic N==1 short-circuit (zero N==1 requests ever enter GPU inference queues)
//   - Model-bucketed staging (slots 0..6, 8 = v5/v4.6 neural models, slot 7 = FableDan)
//   - Zero-idle & anti-PFSP-starvation dynamic flush scheduling
//   - Strict capacity overflow guard (zero out-of-bounds writes, zero action truncation)
//   - Exception-safe RAII destructor (clean wakeup & join, zero std::terminate / deadlock)
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "danks_v5/card_repr.hpp"
#include "danks_v5/fabledan_encoder.hpp"
#include "danks_v5/fast_table.hpp"
#include "danks_v5/rollout_storage.hpp"
#include "danks_v5/schema_constants.hpp"

namespace danks_v5 {

inline constexpr int NUM_MODEL_SLOTS = 9;
inline constexpr uint8_t SLOT_V5_CURRENT = 0;
inline constexpr uint8_t SLOT_V5_HCO_AVG = 1;
inline constexpr uint8_t SLOT_V5_HCO_WINNER = 2;
inline constexpr uint8_t SLOT_PFSP_0 = 3;
inline constexpr uint8_t SLOT_PFSP_1 = 4;
inline constexpr uint8_t SLOT_PFSP_2 = 5;
inline constexpr uint8_t SLOT_PFSP_3 = 6;
inline constexpr uint8_t SLOT_FABLEDAN = 7;
inline constexpr uint8_t SLOT_V46_CHAMP = 8;

struct EpisodeSpec {
    int64_t episode_id = 0;
    uint64_t seed = 0;
    int8_t level_opt = -1;                // -1 => derived from seed, else 0..12
    int8_t fp_opt = -1;                   // -1 => derived from seed, else 0..3
    uint8_t seat_shift = 0;               // 0..3
    uint8_t partner_mode = 0;             // 0=wild_partner, 1=self_play
    uint8_t regime_id = 0;                // 0..255
    uint8_t opponent_bucket = 0;          // 0..NUM_OPPONENT_BUCKETS-1 (0..4)
    uint8_t is_vaccine = 0;               // 0/1
    uint8_t record_seat_mask = 0;         // bit s => record trajectories for seat s
    uint8_t team_shared_mask = 0;         // bit (seat&1) => seat sees partner hand (0=blind, 1=team0, 2=team1, 3=both)
    int32_t pfsp_entry_idx = -1;          // caller-assigned PFSP entry index (-1 if none)
    uint8_t seat_slot_id[4]{0, 0, 0, 0};  // 0..NUM_MODEL_SLOTS-1 per seat
    float seat_temp[4]{1.0f, 1.0f, 1.0f, 1.0f};
    bool has_explicit_hands = false;
    uint8_t dealt_hands[4][27]{};         // physical card IDs 0..53 when has_explicit_hands == true
};

// Caller-provided zero-copy output views (pointing into PyTorch Pinned Tensors via .numpy()).
struct PollOutputBuffers {
    // v5 Schema v3 neural buffers (all slots except SLOT_FABLEDAN)
    float* v5_state = nullptr;            // [v5_max_batch, STATE_DIM]
    float* v5_hist = nullptr;             // [v5_max_batch, HISTORY_LEN, HISTORY_DIM]
    float* v5_actions = nullptr;          // [v5_max_actions, ACTION_DIM]
    int64_t* v5_offsets = nullptr;        // [v5_max_batch + 1]
    float* v5_partner_state = nullptr;    // optional [v5_max_batch, PARTNER_STATE_DIM]
    float* v5_partner_belief = nullptr;   // optional [v5_max_batch, PARTNER_BELIEF_GT_DIM]
    float* v5_action_synergy = nullptr;   // optional [v5_max_actions, PARTNER_SYNERGY_DIM]
    int32_t v5_max_batch = 0;
    int32_t v5_max_actions = 0;

    // FableDan buffers (slot 7)
    int32_t* fable_tokens = nullptr;      // [fable_max_batch, FABLE_MAX_SEQ]
    int32_t* fable_lens = nullptr;        // [fable_max_batch]
    float* fable_feats = nullptr;         // [fable_max_unique, FABLE_FEAT_DIM]
    int64_t* fable_offsets = nullptr;     // [fable_max_batch + 1]
    int32_t* fable_sem_keys = nullptr;    // optional [fable_max_unique] packed semantic keys
    int32_t fable_max_batch = 0;
    int32_t fable_max_unique = 0;
};

struct PollResult {
    int32_t slot_id = -1;                 // 0..NUM_MODEL_SLOTS-1 when batch_size > 0 or overflow_required_n > 0
    bool is_fabledan = false;             // true iff slot_id == SLOT_FABLEDAN
    bool all_done = false;                // true iff all submitted episodes have finished
    int32_t batch_size = 0;               // number of envs packed into output buffers
    int32_t total_actions = 0;            // sum of N (v5) or sum of U (FableDan) packed
    int32_t max_seq_len = 0;              // max valid token length in batch (FableDan only)
    int32_t overflow_required_n = 0;      // > 0 iff head env alone exceeds caller buffer capacity
    std::vector<int32_t> env_ids;         // [batch_size]
    std::vector<float> temps;             // [batch_size] per-env sampling temperature
};

struct PoolStats {
    uint64_t total_episodes_completed = 0;
    uint64_t total_steps_executed = 0;
    uint64_t total_n1_short_circuits = 0;
    uint64_t total_infer_requests = 0;
    uint64_t total_fabledan_requests = 0;
    uint64_t total_overflow_signals = 0;
    int32_t active_envs = 0;
    int32_t pending_episodes = 0;
    int32_t in_flight_envs = 0;
    int32_t waiting_gpu_envs = 0;
};

class VectorizedEnvPool {
public:
    VectorizedEnvPool(
        int num_envs,
        int num_threads,
        int max_actions_per_batch = 65536,
        uint16_t max_steps_per_game = 512
    );

    ~VectorizedEnvPool() noexcept;

    VectorizedEnvPool(const VectorizedEnvPool&) = delete;
    VectorizedEnvPool& operator=(const VectorizedEnvPool&) = delete;

    // Enqueue a batch of episodes (re-usable across multiple RL updates).
    // Throws std::runtime_error if pool is closed, has an unhandled worker error, or specs are invalid.
    void start_episodes(const std::vector<EpisodeSpec>& specs);

    // Poll the next ready model bucket and write features zero-copy into `out`.
    // Never writes out of bounds; never truncates legal actions.
    PollResult poll_next_bucket(
        const PollOutputBuffers& out,
        int min_batch = 64,
        int max_wait_us = 300
    );

    // Submit GPU-selected action indices (canonical idx for neural slots; unique row idx for slot 7)
    // and log-probabilities (ignored for non-recorded seats / slot 7) back to worker threads.
    void submit_actions(
        const int32_t* env_ids,
        const int32_t* chosen_indices,
        const float* logps,
        int count
    );

    // Drain all completed episodes' trajectories and summaries from RolloutStorage.
    RolloutData drain_completed_rollout();

    // Return live telemetry counters (thread-safe).
    PoolStats get_stats() const;

    // Idempotent shutdown: wakes and joins all C++ worker threads cleanly.
    void close() noexcept;

    inline int num_envs() const noexcept { return num_envs_; }
    inline int num_threads() const noexcept { return num_threads_; }
    inline int max_actions_per_batch() const noexcept { return max_actions_per_batch_; }

private:
    enum class SlotState : uint8_t {
        IDLE = 0,
        IN_WORKER = 1,
        READY_INFER = 2,
        WAITING_GPU = 3,
    };

    struct EnvSlot {
        FastTable table;
        EpisodeSpec spec{};
        SeatTrajectoryBuffer seat_trajs[4];
        FableDanScratch fable_scratch;

        // Staging buffers for non-recorded v5 turns (recorded turns encode directly into seat_trajs)
        float nonrec_state[STATE_DIM]{};
        float nonrec_hist[HISTORY_LEN * HISTORY_DIM]{};
        std::vector<float> nonrec_actions;
        float nonrec_partner_state[PARTNER_STATE_DIM]{};
        float nonrec_partner_belief[PARTNER_BELIEF_GT_DIM]{};
        std::vector<float> nonrec_action_synergy;

        // Pointers valid while state == READY_INFER / WAITING_GPU (v5 neural slots)
        const float* staged_state_ptr = nullptr;
        const float* staged_hist_ptr = nullptr;
        const float* staged_actions_ptr = nullptr;
        const float* staged_partner_state_ptr = nullptr;
        const float* staged_partner_belief_ptr = nullptr;
        const float* staged_action_synergy_ptr = nullptr;

        SlotState state = SlotState::IDLE;
        uint16_t active_slot_mask = 0;    // bitmask of distinct model slots present in current spec
        uint8_t staged_seat = 0;
        uint8_t staged_slot_id = 0;
        bool staged_recorded = false;
        int32_t staged_n_actions = 0;     // N for v5 slots, U for FableDan slot
        float staged_temp = 1.0f;

        // Pending action delivered by submit_actions()
        bool has_pending_action = false;
        int32_t pending_chosen_idx = -1;
        float pending_logp = 0.0f;

        // Per-episode counters
        int32_t ep_n1_short_circuits = 0;

        EnvSlot() {
            nonrec_actions.reserve(512u * static_cast<size_t>(ACTION_DIM));
        }
    };

    struct ReadyItem {
        int32_t env_id = -1;
        std::chrono::steady_clock::time_point enqueued_at{};
    };

    void worker_main();
    void process_env(int32_t env_id);
    void reset_env_with_spec(EnvSlot& env, const EpisodeSpec& spec);
    void rethrow_if_error_locked() const;

    int num_envs_ = 0;
    int num_threads_ = 0;
    int max_actions_per_batch_ = 65536;
    uint16_t max_steps_per_game_ = 512;

    std::vector<EnvSlot> envs_;
    std::vector<std::thread> workers_;
    RolloutStorage storage_;

    // Work queue (protected by work_mu_)
    // Lock ordering rule (strictly enforced everywhere): work_mu_ BEFORE ready_mu_ if both held.
    mutable std::mutex work_mu_;
    std::condition_variable work_cv_;
    std::deque<int32_t> work_queue_;
    std::deque<EpisodeSpec> pending_specs_;

    // Ready inference queues & lifecycle counters (protected by ready_mu_)
    mutable std::mutex ready_mu_;
    std::condition_variable ready_cv_;
    std::deque<ReadyItem> ready_queues_[NUM_MODEL_SLOTS];
    int32_t slot_active_games_[NUM_MODEL_SLOTS]{};
    int32_t total_ready_ = 0;
    int32_t active_envs_ = 0;
    int32_t in_flight_envs_ = 0;
    int32_t waiting_gpu_envs_ = 0;
    bool stop_ = false;
    bool closed_ = false;
    std::exception_ptr worker_error_ = nullptr;

    // Telemetry counters
    std::atomic<uint64_t> total_episodes_completed_{0};
    std::atomic<uint64_t> total_steps_executed_{0};
    std::atomic<uint64_t> total_n1_short_circuits_{0};
    std::atomic<uint64_t> total_infer_requests_{0};
    std::atomic<uint64_t> total_fabledan_requests_{0};
    std::atomic<uint64_t> total_overflow_signals_{0};
};

using BatchedEnvPool = VectorizedEnvPool;

}  // namespace danks_v5
