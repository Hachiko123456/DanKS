// In-process multi-threaded VectorizedEnvPool (BatchedEnvPool) implementation for DanKS v5.0.
// Strict lock ordering rule: whenever both work_mu_ and ready_mu_ are acquired together,
// ALWAYS lock work_mu_ BEFORE ready_mu_ (via std::scoped_lock(work_mu_, ready_mu_)).
// RolloutStorage::mu_ is never acquired while holding work_mu_ or ready_mu_.

#include "danks_v5/env_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "danks_v5/feature_encoder.hpp"

namespace danks_v5 {

namespace {

inline uint16_t compute_active_slot_mask(const EpisodeSpec& spec) noexcept {
    uint16_t mask = 0;
    for (int s = 0; s < 4; ++s) {
        if (spec.seat_slot_id[s] < NUM_MODEL_SLOTS) {
            mask |= static_cast<uint16_t>(1u << spec.seat_slot_id[s]);
        }
    }
    return mask;
}

inline void adjust_slot_active_games(
    int32_t slot_active_games[NUM_MODEL_SLOTS],
    uint16_t mask,
    int32_t delta
) noexcept {
    for (int s = 0; s < NUM_MODEL_SLOTS; ++s) {
        if ((mask & static_cast<uint16_t>(1u << s)) != 0) {
            slot_active_games[s] += delta;
        }
    }
}

void validate_episode_spec(const EpisodeSpec& sp) {
    if (sp.level_opt < -1 || sp.level_opt >= NUM_LEVELS) {
        throw std::invalid_argument("EpisodeSpec::level_opt must be in [-1, 12]");
    }
    if (sp.fp_opt < -1 || sp.fp_opt > 3) {
        throw std::invalid_argument("EpisodeSpec::fp_opt must be in [-1, 3]");
    }
    if (sp.seat_shift > 3) {
        throw std::invalid_argument("EpisodeSpec::seat_shift must be in [0, 3]");
    }
    if (sp.partner_mode >= PARTNER_MODE_DIM) {
        throw std::invalid_argument("EpisodeSpec::partner_mode must be in [0, 1]");
    }
    if (sp.opponent_bucket >= NUM_OPPONENT_BUCKETS) {
        throw std::invalid_argument("EpisodeSpec::opponent_bucket out of range [0, NUM_OPPONENT_BUCKETS-1]");
    }
    for (int s = 0; s < 4; ++s) {
        if (sp.seat_slot_id[s] >= NUM_MODEL_SLOTS) {
            throw std::invalid_argument("EpisodeSpec::seat_slot_id out of range [0, NUM_MODEL_SLOTS-1]");
        }
        if (!std::isfinite(sp.seat_temp[s]) || sp.seat_temp[s] < 0.0f) {
            throw std::invalid_argument("EpisodeSpec::seat_temp must be finite and >= 0.0");
        }
    }
    if (sp.has_explicit_hands) {
        if (sp.level_opt < 0 || sp.fp_opt < 0) {
            throw std::invalid_argument(
                "EpisodeSpec with has_explicit_hands=true requires level_opt in [0, 12] and fp_opt in [0, 3]"
            );
        }
        uint8_t total_cnt[CARD_DIM]{};
        for (int s = 0; s < 4; ++s) {
            for (int k = 0; k < 27; ++k) {
                const uint8_t c = sp.dealt_hands[s][k];
                if (c >= CARD_DIM) {
                    throw std::invalid_argument(
                        "EpisodeSpec::dealt_hands card ID out of range [0, 53]"
                    );
                }
                ++total_cnt[c];
            }
        }
        for (int c = 0; c < CARD_DIM; ++c) {
            if (total_cnt[c] != 2) {
                throw std::invalid_argument(
                    "EpisodeSpec::dealt_hands violates 108-card double-deck conservation"
                );
            }
        }
    }
}

void backfill_and_commit_episode(
    const EpisodeSpec& spec,
    const FastTable& table,
    SeatTrajectoryBuffer seat_trajs[4],
    int32_t ep_n1_short_circuits,
    RolloutStorage& storage
) {
    EpisodeSummary summary{};
    summary.episode_id = spec.episode_id;
    summary.seed = spec.seed;
    summary.level_idx = table.lvl_idx;
    summary.first_player = table.first_player;
    summary.seat_shift = table.seat_shift;
    summary.partner_mode = spec.partner_mode;
    summary.regime_id = spec.regime_id;
    summary.opponent_bucket = spec.opponent_bucket;
    summary.is_vaccine = spec.is_vaccine;
    summary.record_seat_mask = spec.record_seat_mask;
    summary.team_shared_mask = spec.team_shared_mask;
    summary.pfsp_entry_idx = spec.pfsp_entry_idx;
    summary.steps = static_cast<int32_t>(table.step_count);
    summary.n1_short_circuits = ep_n1_short_circuits;

    int32_t rec_trajs = 0;
    int32_t rec_steps = 0;
    int32_t dec_steps = 0;
    for (int s = 0; s < 4; ++s) {
        if (!seat_trajs[s].empty()) {
            seat_trajs[s].backfill_terminal(table.reward_norm[s]);
            ++rec_trajs;
            rec_steps += seat_trajs[s].num_steps();
            dec_steps += seat_trajs[s].decision_steps;
        }
    }
    summary.recorded_trajs = rec_trajs;
    summary.recorded_steps = rec_steps;
    summary.decision_steps = dec_steps;

    std::memcpy(summary.finish_order, table.finish_order, sizeof(summary.finish_order));
    std::memcpy(summary.ranks_by_seat, table.ranks_by_seat, sizeof(summary.ranks_by_seat));
    summary.winner_team = table.winner_team;
    summary.rank_inc = table.rank_inc;
    std::memcpy(summary.bean_mult, table.bean_mult, sizeof(summary.bean_mult));
    std::memcpy(summary.reward_norm, table.reward_norm, sizeof(summary.reward_norm));

    storage.commit_episode(summary, seat_trajs);
}

}  // namespace

VectorizedEnvPool::VectorizedEnvPool(
    int num_envs,
    int num_threads,
    int max_actions_per_batch,
    uint16_t max_steps_per_game
)
    : num_envs_(num_envs),
      num_threads_(num_threads),
      max_actions_per_batch_(max_actions_per_batch),
      max_steps_per_game_(max_steps_per_game) {
    if (num_envs < 1) {
        throw std::invalid_argument("VectorizedEnvPool: num_envs must be >= 1");
    }
    if (num_threads < 1) {
        throw std::invalid_argument("VectorizedEnvPool: num_threads must be >= 1");
    }
    if (max_actions_per_batch < 1) {
        throw std::invalid_argument("VectorizedEnvPool: max_actions_per_batch must be >= 1");
    }
    if (max_steps_per_game < 1) {
        throw std::invalid_argument("VectorizedEnvPool: max_steps_per_game must be >= 1");
    }

    envs_.resize(static_cast<size_t>(num_envs_));
    for (EnvSlot& env : envs_) {
        env.table.max_steps = max_steps_per_game_;
    }

    workers_.reserve(static_cast<size_t>(num_threads_));
    try {
        for (int i = 0; i < num_threads_; ++i) {
            workers_.emplace_back(&VectorizedEnvPool::worker_main, this);
        }
    } catch (...) {
        close();
        throw;
    }
}

VectorizedEnvPool::~VectorizedEnvPool() noexcept {
    close();
}

void VectorizedEnvPool::close() noexcept {
    std::vector<std::thread> to_join;
    {
        std::scoped_lock lk(work_mu_, ready_mu_);
        if (closed_) {
            return;
        }
        stop_ = true;
        closed_ = true;
        to_join.swap(workers_);
    }
    work_cv_.notify_all();
    ready_cv_.notify_all();

    for (std::thread& t : to_join) {
        if (t.joinable()) {
            try {
                t.join();
            } catch (...) {
                // Must never throw from noexcept close()/destructor
            }
        }
    }
}

void VectorizedEnvPool::rethrow_if_error_locked() const {
    if (worker_error_ != nullptr) {
        std::rethrow_exception(worker_error_);
    }
}

void VectorizedEnvPool::reset_env_with_spec(EnvSlot& env, const EpisodeSpec& spec) {
    for (int s = 0; s < 4; ++s) {
        env.seat_trajs[s].clear();
    }
    env.ep_n1_short_circuits = 0;
    env.staged_state_ptr = nullptr;
    env.staged_hist_ptr = nullptr;
    env.staged_actions_ptr = nullptr;
    env.staged_seat = 0;
    env.staged_slot_id = 0;
    env.staged_recorded = false;
    env.staged_n_actions = 0;
    env.staged_temp = 1.0f;
    env.has_pending_action = false;
    env.pending_chosen_idx = -1;
    env.pending_logp = 0.0f;
    env.table.max_steps = max_steps_per_game_;

    if (spec.has_explicit_hands) {
        env.table.reset_from_hands(
            static_cast<uint8_t>(spec.level_opt),
            static_cast<uint8_t>(spec.fp_opt),
            spec.dealt_hands,
            spec.seat_shift
        );
    } else {
        env.table.reset_seeded(
            spec.seed,
            spec.level_opt,
            spec.fp_opt,
            spec.seat_shift
        );
    }
}

void VectorizedEnvPool::start_episodes(const std::vector<EpisodeSpec>& specs) {
    for (const EpisodeSpec& sp : specs) {
        validate_episode_spec(sp);
    }

    bool pushed_work = false;
    {
        std::scoped_lock lk(work_mu_, ready_mu_);
        if (closed_ || stop_) {
            throw std::runtime_error("VectorizedEnvPool::start_episodes: pool is closed");
        }
        rethrow_if_error_locked();

        for (const EpisodeSpec& sp : specs) {
            pending_specs_.push_back(sp);
        }

        for (int32_t env_id = 0; env_id < num_envs_ && !pending_specs_.empty(); ++env_id) {
            EnvSlot& env = envs_[static_cast<size_t>(env_id)];
            if (env.state != SlotState::IDLE) {
                continue;
            }
            env.spec = pending_specs_.front();
            pending_specs_.pop_front();
            env.has_pending_action = false;
            env.pending_chosen_idx = -1;
            env.pending_logp = 0.0f;
            env.active_slot_mask = compute_active_slot_mask(env.spec);
            adjust_slot_active_games(slot_active_games_, env.active_slot_mask, +1);
            env.state = SlotState::IN_WORKER;
            ++active_envs_;
            ++in_flight_envs_;
            work_queue_.push_back(env_id);
            pushed_work = true;
        }
    }

    if (pushed_work) {
        work_cv_.notify_all();
    }
}

void VectorizedEnvPool::worker_main() {
    while (true) {
        int32_t env_id = -1;
        {
            std::unique_lock<std::mutex> lk(work_mu_);
            work_cv_.wait(lk, [this]() { return stop_ || !work_queue_.empty(); });
            if (stop_) {
                return;
            }
            env_id = work_queue_.front();
            work_queue_.pop_front();
        }

        try {
            process_env(env_id);
        } catch (...) {
            {
                std::scoped_lock lk(work_mu_, ready_mu_);
                if (!worker_error_) {
                    worker_error_ = std::current_exception();
                }
                EnvSlot& env = envs_[static_cast<size_t>(env_id)];
                if (env.state == SlotState::IN_WORKER) {
                    adjust_slot_active_games(slot_active_games_, env.active_slot_mask, -1);
                    env.active_slot_mask = 0;
                    env.has_pending_action = false;
                    env.pending_chosen_idx = -1;
                    env.pending_logp = 0.0f;
                    env.state = SlotState::IDLE;
                    --in_flight_envs_;
                    --active_envs_;
                }
            }
            ready_cv_.notify_all();
        }
    }
}

void VectorizedEnvPool::process_env(int32_t env_id) {
    EnvSlot& env = envs_[static_cast<size_t>(env_id)];

    if (env.has_pending_action) {
        const int32_t chosen_idx = env.pending_chosen_idx;
        const float chosen_logp = env.pending_logp;
        env.has_pending_action = false;
        env.pending_chosen_idx = -1;
        env.pending_logp = 0.0f;

        if (env.staged_recorded) {
            env.seat_trajs[env.staged_seat].patch_last_action(
                static_cast<int64_t>(chosen_idx),
                chosen_logp
            );
        }
        env.table.step(chosen_idx);
        total_steps_executed_.fetch_add(1, std::memory_order_relaxed);
    } else {
        reset_env_with_spec(env, env.spec);
    }

    while (true) {
        while (!env.table.done) {
            const uint8_t seat = env.table.current_seat;
            const uint8_t slot_id = env.spec.seat_slot_id[seat];
            const int32_t n_act = env.table.legal_actions.size();
            if (n_act < 1) {
                throw std::runtime_error(
                    "VectorizedEnvPool::process_env: FastTable produced 0 legal actions on non-terminal state"
                );
            }

            const bool is_rec =
                ((env.spec.record_seat_mask & static_cast<uint8_t>(1u << seat)) != 0) &&
                (slot_id != SLOT_FABLEDAN);
            const bool has_shared =
                (((env.spec.team_shared_mask >> (seat & 1u)) & 1u) != 0) &&
                (slot_id != SLOT_FABLEDAN);

            if (n_act == 1) {
                if (is_rec) {
                    env.seat_trajs[seat].append_from_table(
                        env.table,
                        seat,
                        env.spec.partner_mode,
                        0,
                        0.0f,
                        nullptr,
                        nullptr,
                        nullptr,
                        has_shared
                    );
                }
                ++env.ep_n1_short_circuits;
                total_n1_short_circuits_.fetch_add(1, std::memory_order_relaxed);
                env.table.step(0);
                total_steps_executed_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }

            env.staged_seat = seat;
            env.staged_slot_id = slot_id;
            env.staged_recorded = is_rec;
            env.staged_temp = env.spec.seat_temp[seat];
            env.staged_partner_state_ptr = nullptr;
            env.staged_partner_belief_ptr = nullptr;
            env.staged_action_synergy_ptr = nullptr;

            if (slot_id == SLOT_FABLEDAN) {
                encode_fabledan_table(env.table, seat, env.fable_scratch);
                if (env.fable_scratch.num_unique < 1) {
                    throw std::runtime_error(
                        "VectorizedEnvPool::process_env: encode_fabledan_table produced 0 unique actions"
                    );
                }
                env.staged_n_actions = env.fable_scratch.num_unique;
                env.staged_state_ptr = nullptr;
                env.staged_hist_ptr = nullptr;
                env.staged_actions_ptr = nullptr;
                total_fabledan_requests_.fetch_add(1, std::memory_order_relaxed);
            } else {
                env.staged_n_actions = n_act;
                if (is_rec) {
                    float* sp = nullptr;
                    float* hp = nullptr;
                    float* ap = nullptr;
                    float* psp = nullptr;
                    float* pbp = nullptr;
                    float* synp = nullptr;
                    env.seat_trajs[seat].append_from_table(
                        env.table,
                        seat,
                        env.spec.partner_mode,
                        -1,
                        0.0f,
                        &sp,
                        &hp,
                        &ap,
                        has_shared,
                        &psp,
                        &pbp,
                        &synp
                    );
                    env.staged_state_ptr = sp;
                    env.staged_hist_ptr = hp;
                    env.staged_actions_ptr = ap;
                    env.staged_partner_state_ptr = psp;
                    env.staged_partner_belief_ptr = pbp;
                    env.staged_action_synergy_ptr = synp;
                } else {
                    env.nonrec_actions.resize(
                        static_cast<size_t>(n_act) * static_cast<size_t>(ACTION_DIM)
                    );
                    encode_public_state(env.table, seat, env.nonrec_state, env.nonrec_hist);
                    encode_actions_batch(env.table, seat, env.nonrec_actions.data());
                    env.staged_state_ptr = env.nonrec_state;
                    env.staged_hist_ptr = env.nonrec_hist;
                    env.staged_actions_ptr = env.nonrec_actions.data();
                    if (has_shared) {
                        env.nonrec_action_synergy.resize(
                            static_cast<size_t>(n_act) * static_cast<size_t>(PARTNER_SYNERGY_DIM)
                        );
                        encode_shared_partner_features(
                            env.table,
                            seat,
                            env.nonrec_partner_state,
                            env.nonrec_partner_belief,
                            env.nonrec_action_synergy.data()
                        );
                        env.staged_partner_state_ptr = env.nonrec_partner_state;
                        env.staged_partner_belief_ptr = env.nonrec_partner_belief;
                        env.staged_action_synergy_ptr = env.nonrec_action_synergy.data();
                    }
                }
            }

            total_infer_requests_.fetch_add(1, std::memory_order_relaxed);

            {
                std::lock_guard<std::mutex> lk(ready_mu_);
                ready_queues_[slot_id].push_back(
                    ReadyItem{env_id, std::chrono::steady_clock::now()}
                );
                env.state = SlotState::READY_INFER;
                ++total_ready_;
                --in_flight_envs_;
            }
            ready_cv_.notify_one();
            return;
        }

        backfill_and_commit_episode(
            env.spec,
            env.table,
            env.seat_trajs,
            env.ep_n1_short_circuits,
            storage_
        );
        total_episodes_completed_.fetch_add(1, std::memory_order_relaxed);

        bool continue_in_place = false;
        bool should_notify_ready = false;
        {
            std::scoped_lock lk(work_mu_, ready_mu_);
            adjust_slot_active_games(slot_active_games_, env.active_slot_mask, -1);
            if (!stop_ && !pending_specs_.empty()) {
                env.spec = pending_specs_.front();
                pending_specs_.pop_front();
                env.active_slot_mask = compute_active_slot_mask(env.spec);
                adjust_slot_active_games(slot_active_games_, env.active_slot_mask, +1);
                continue_in_place = true;
                should_notify_ready = (total_ready_ > 0);
            } else {
                env.active_slot_mask = 0;
                env.has_pending_action = false;
                env.pending_chosen_idx = -1;
                env.pending_logp = 0.0f;
                env.state = SlotState::IDLE;
                --active_envs_;
                --in_flight_envs_;
            }
        }

        if (continue_in_place) {
            if (should_notify_ready) {
                ready_cv_.notify_one();
            }
            reset_env_with_spec(env, env.spec);
            continue;
        }

        ready_cv_.notify_all();
        return;
    }
}

PollResult VectorizedEnvPool::poll_next_bucket(
    const PollOutputBuffers& out,
    int min_batch,
    int max_wait_us
) {
    const int32_t eff_min_batch = std::max<int32_t>(1, static_cast<int32_t>(min_batch));
    const int eff_wait_us = std::max(0, max_wait_us);
    const auto wait_dur = std::chrono::microseconds(eff_wait_us);

    int32_t chosen_slot = -1;
    std::vector<int32_t> selected_ids;

    {
        std::unique_lock<std::mutex> lk(ready_mu_);
        while (true) {
            rethrow_if_error_locked();

            if (closed_ || stop_) {
                PollResult res;
                res.all_done = true;
                return res;
            }

            if (total_ready_ == 0) {
                if (active_envs_ == 0) {
                    PollResult res;
                    res.all_done = true;
                    return res;
                }
                if (in_flight_envs_ == 0) {
                    PollResult res;
                    res.all_done = false;
                    res.batch_size = 0;
                    return res;
                }
                ready_cv_.wait(lk);
                continue;
            }

            const auto now = std::chrono::steady_clock::now();

            int32_t best_slot = -1;
            size_t best_qsz = 0;
            std::chrono::steady_clock::time_point best_head{};

            // Priority 1: Timeout Starvation Preemption FIRST
            if (eff_wait_us > 0) {
                for (int s = 0; s < NUM_MODEL_SLOTS; ++s) {
                    const auto& q = ready_queues_[s];
                    if (q.empty()) {
                        continue;
                    }
                    const auto head_ts = q.front().enqueued_at;
                    if (now - head_ts >= wait_dur) {
                        const size_t q_sz = q.size();
                        if (best_slot < 0 || head_ts < best_head ||
                            (head_ts == best_head && q_sz > best_qsz)) {
                            best_slot = s;
                            best_head = head_ts;
                            best_qsz = q_sz;
                        }
                    }
                }
            }

            // Priority 2: Dynamic Active-Game Threshold
            if (best_slot < 0) {
                for (int s = 0; s < NUM_MODEL_SLOTS; ++s) {
                    const auto& q = ready_queues_[s];
                    if (q.empty()) {
                        continue;
                    }
                    const int32_t half_active = std::max<int32_t>(1, slot_active_games_[s] / 2);
                    const int32_t thresh = std::min<int32_t>(eff_min_batch, half_active);
                    const size_t q_sz = q.size();
                    if (static_cast<int32_t>(q_sz) >= thresh) {
                        const auto head_ts = q.front().enqueued_at;
                        if (best_slot < 0 || q_sz > best_qsz ||
                            (q_sz == best_qsz && head_ts < best_head)) {
                            best_slot = s;
                            best_qsz = q_sz;
                            best_head = head_ts;
                        }
                    }
                }
            }

            // Priority 3: Zero-Idle Flush
            if (best_slot < 0 && in_flight_envs_ == 0) {
                for (int s = 0; s < NUM_MODEL_SLOTS; ++s) {
                    const auto& q = ready_queues_[s];
                    if (q.empty()) {
                        continue;
                    }
                    const size_t q_sz = q.size();
                    const auto head_ts = q.front().enqueued_at;
                    if (best_slot < 0 || q_sz > best_qsz ||
                        (q_sz == best_qsz && head_ts < best_head)) {
                        best_slot = s;
                        best_qsz = q_sz;
                        best_head = head_ts;
                    }
                }
            }

            // Priority 4: Immediate largest-queue flush when max_wait_us == 0
            if (best_slot < 0 && eff_wait_us == 0) {
                for (int s = 0; s < NUM_MODEL_SLOTS; ++s) {
                    const auto& q = ready_queues_[s];
                    if (q.empty()) {
                        continue;
                    }
                    const size_t q_sz = q.size();
                    const auto head_ts = q.front().enqueued_at;
                    if (best_slot < 0 || q_sz > best_qsz ||
                        (q_sz == best_qsz && head_ts < best_head)) {
                        best_slot = s;
                        best_qsz = q_sz;
                        best_head = head_ts;
                    }
                }
            }

            if (best_slot < 0) {
                bool has_deadline = false;
                std::chrono::steady_clock::time_point earliest_deadline{};
                for (int s = 0; s < NUM_MODEL_SLOTS; ++s) {
                    const auto& q = ready_queues_[s];
                    if (q.empty()) {
                        continue;
                    }
                    const auto dl = q.front().enqueued_at + wait_dur;
                    if (!has_deadline || dl < earliest_deadline) {
                        earliest_deadline = dl;
                        has_deadline = true;
                    }
                }
                if (has_deadline) {
                    ready_cv_.wait_until(lk, earliest_deadline);
                } else {
                    ready_cv_.wait(lk);
                }
                continue;
            }

            chosen_slot = best_slot;
            const bool is_fable = (chosen_slot == static_cast<int32_t>(SLOT_FABLEDAN));
            const int32_t cap_b = is_fable ? out.fable_max_batch : out.v5_max_batch;
            const int32_t caller_buf_cap = is_fable ? out.fable_max_unique : out.v5_max_actions;
            const int32_t pack_cap_a = std::min<int32_t>(caller_buf_cap, max_actions_per_batch_);

            auto& q = ready_queues_[chosen_slot];
            const int32_t head_env_id = q.front().env_id;
            const int32_t head_n = envs_[static_cast<size_t>(head_env_id)].staged_n_actions;

            if (cap_b < 1 || head_n > caller_buf_cap) {
                total_overflow_signals_.fetch_add(1, std::memory_order_relaxed);
                PollResult res;
                res.slot_id = chosen_slot;
                res.is_fabledan = is_fable;
                res.all_done = false;
                res.batch_size = 0;
                res.total_actions = 0;
                res.max_seq_len = 0;
                res.overflow_required_n = head_n;
                return res;
            }

            if (is_fable) {
                if (!out.fable_tokens || !out.fable_lens || !out.fable_feats || !out.fable_offsets) {
                    throw std::invalid_argument(
                        "VectorizedEnvPool::poll_next_bucket: null FableDan output buffer pointer"
                    );
                }
            } else {
                if (!out.v5_state || !out.v5_hist || !out.v5_actions || !out.v5_offsets) {
                    throw std::invalid_argument(
                        "VectorizedEnvPool::poll_next_bucket: null v5 output buffer pointer"
                    );
                }
            }

            const size_t max_take = static_cast<size_t>(
                std::min<int32_t>(cap_b, static_cast<int32_t>(q.size()))
            );
            selected_ids.reserve(max_take);

            int32_t packed_actions = 0;
            while (!q.empty() && static_cast<int32_t>(selected_ids.size()) < cap_b) {
                const int32_t eid = q.front().env_id;
                const int32_t n_a = envs_[static_cast<size_t>(eid)].staged_n_actions;
                if (!selected_ids.empty() && packed_actions + n_a > pack_cap_a) {
                    break;
                }
                q.pop_front();
                envs_[static_cast<size_t>(eid)].state = SlotState::WAITING_GPU;
                --total_ready_;
                ++waiting_gpu_envs_;
                selected_ids.push_back(eid);
                packed_actions += n_a;
            }
            break;
        }
    }

    PollResult result;
    result.slot_id = chosen_slot;
    const bool is_fable = (chosen_slot == static_cast<int32_t>(SLOT_FABLEDAN));
    result.is_fabledan = is_fable;
    result.all_done = false;
    const int32_t B = static_cast<int32_t>(selected_ids.size());
    result.batch_size = B;
    result.env_ids = std::move(selected_ids);
    result.temps.resize(static_cast<size_t>(B));

    if (is_fable) {
        int64_t act_cursor = 0;
        int32_t max_seq = 0;
        out.fable_offsets[0] = 0;
        for (int32_t i = 0; i < B; ++i) {
            const EnvSlot& env =
                envs_[static_cast<size_t>(result.env_ids[static_cast<size_t>(i)])];
            const FableDanScratch& fs = env.fable_scratch;
            result.temps[static_cast<size_t>(i)] = env.staged_temp;

            const int32_t slen = fs.seq_len;
            if (slen > max_seq) {
                max_seq = slen;
            }
            out.fable_lens[i] = slen;
            std::memcpy(
                out.fable_tokens + static_cast<size_t>(i) * static_cast<size_t>(FABLE_MAX_SEQ),
                fs.tokens,
                static_cast<size_t>(FABLE_MAX_SEQ) * sizeof(int32_t)
            );

            const int32_t u = fs.num_unique;
            if (u > 0) {
                std::memcpy(
                    out.fable_feats +
                        static_cast<size_t>(act_cursor) * static_cast<size_t>(FABLE_FEAT_DIM),
                    fs.unique_feats.data(),
                    static_cast<size_t>(u) * static_cast<size_t>(FABLE_FEAT_DIM) * sizeof(float)
                );
                if (out.fable_sem_keys != nullptr) {
                    std::memcpy(
                        out.fable_sem_keys + static_cast<size_t>(act_cursor),
                        fs.unique_sem_keys.data(),
                        static_cast<size_t>(u) * sizeof(int32_t)
                    );
                }
            }
            act_cursor += static_cast<int64_t>(u);
            out.fable_offsets[i + 1] = act_cursor;
        }
        result.total_actions = static_cast<int32_t>(act_cursor);
        result.max_seq_len = max_seq;
    } else {
        int64_t act_cursor = 0;
        out.v5_offsets[0] = 0;
        for (int32_t i = 0; i < B; ++i) {
            const EnvSlot& env =
                envs_[static_cast<size_t>(result.env_ids[static_cast<size_t>(i)])];
            result.temps[static_cast<size_t>(i)] = env.staged_temp;

            std::memcpy(
                out.v5_state + static_cast<size_t>(i) * static_cast<size_t>(STATE_DIM),
                env.staged_state_ptr,
                static_cast<size_t>(STATE_DIM) * sizeof(float)
            );
            std::memcpy(
                out.v5_hist +
                    static_cast<size_t>(i) * static_cast<size_t>(HISTORY_LEN * HISTORY_DIM),
                env.staged_hist_ptr,
                static_cast<size_t>(HISTORY_LEN * HISTORY_DIM) * sizeof(float)
            );

            const int32_t n_act = env.staged_n_actions;
            if (n_act > 0) {
                std::memcpy(
                    out.v5_actions +
                        static_cast<size_t>(act_cursor) * static_cast<size_t>(ACTION_DIM),
                    env.staged_actions_ptr,
                    static_cast<size_t>(n_act) * static_cast<size_t>(ACTION_DIM) * sizeof(float)
                );
            }
            if (out.v5_partner_state != nullptr) {
                float* dst = out.v5_partner_state + static_cast<size_t>(i) * static_cast<size_t>(PARTNER_STATE_DIM);
                if (env.staged_partner_state_ptr != nullptr) {
                    std::memcpy(dst, env.staged_partner_state_ptr, static_cast<size_t>(PARTNER_STATE_DIM) * sizeof(float));
                } else {
                    std::memset(dst, 0, static_cast<size_t>(PARTNER_STATE_DIM) * sizeof(float));
                }
            }
            if (out.v5_partner_belief != nullptr) {
                float* dst = out.v5_partner_belief + static_cast<size_t>(i) * static_cast<size_t>(PARTNER_BELIEF_GT_DIM);
                if (env.staged_partner_belief_ptr != nullptr) {
                    std::memcpy(dst, env.staged_partner_belief_ptr, static_cast<size_t>(PARTNER_BELIEF_GT_DIM) * sizeof(float));
                } else {
                    std::memset(dst, 0, static_cast<size_t>(PARTNER_BELIEF_GT_DIM) * sizeof(float));
                }
            }
            if (out.v5_action_synergy != nullptr && n_act > 0) {
                float* dst = out.v5_action_synergy + static_cast<size_t>(act_cursor) * static_cast<size_t>(PARTNER_SYNERGY_DIM);
                if (env.staged_action_synergy_ptr != nullptr) {
                    std::memcpy(dst, env.staged_action_synergy_ptr, static_cast<size_t>(n_act) * static_cast<size_t>(PARTNER_SYNERGY_DIM) * sizeof(float));
                } else {
                    std::memset(dst, 0, static_cast<size_t>(n_act) * static_cast<size_t>(PARTNER_SYNERGY_DIM) * sizeof(float));
                }
            }
            act_cursor += static_cast<int64_t>(n_act);
            out.v5_offsets[i + 1] = act_cursor;
        }
        result.total_actions = static_cast<int32_t>(act_cursor);
        result.max_seq_len = 0;
    }

    return result;
}

void VectorizedEnvPool::submit_actions(
    const int32_t* env_ids,
    const int32_t* chosen_indices,
    const float* logps,
    int count
) {
    if (count < 0) {
        throw std::invalid_argument("VectorizedEnvPool::submit_actions: count must be >= 0");
    }
    if (count == 0) {
        return;
    }
    if (env_ids == nullptr || chosen_indices == nullptr) {
        throw std::invalid_argument(
            "VectorizedEnvPool::submit_actions: env_ids and chosen_indices must be non-null"
        );
    }

    {
        std::scoped_lock lk(work_mu_, ready_mu_);
        if (closed_ || stop_) {
            throw std::runtime_error("VectorizedEnvPool::submit_actions: pool is closed");
        }
        rethrow_if_error_locked();

        uint64_t seen_small[16]{};
        std::vector<uint8_t> seen_large;
        const bool use_small = (num_envs_ <= 1024);
        if (!use_small) {
            seen_large.assign(static_cast<size_t>(num_envs_), 0u);
        }

        for (int i = 0; i < count; ++i) {
            const int32_t eid = env_ids[i];
            if (eid < 0 || eid >= num_envs_) {
                throw std::invalid_argument(
                    "VectorizedEnvPool::submit_actions: env_id out of range"
                );
            }
            if (use_small) {
                const uint64_t bit = 1ULL << (eid & 63);
                if ((seen_small[eid >> 6] & bit) != 0ULL) {
                    throw std::invalid_argument(
                        "VectorizedEnvPool::submit_actions: duplicate env_id in batch"
                    );
                }
                seen_small[eid >> 6] |= bit;
            } else {
                if (seen_large[static_cast<size_t>(eid)] != 0u) {
                    throw std::invalid_argument(
                        "VectorizedEnvPool::submit_actions: duplicate env_id in batch"
                    );
                }
                seen_large[static_cast<size_t>(eid)] = 1u;
            }

            const EnvSlot& env = envs_[static_cast<size_t>(eid)];
            if (env.state != SlotState::WAITING_GPU) {
                throw std::runtime_error(
                    "VectorizedEnvPool::submit_actions: env is not in WAITING_GPU state"
                );
            }

            const int32_t chosen = chosen_indices[i];
            if (env.staged_slot_id == SLOT_FABLEDAN) {
                if (chosen < 0 || chosen >= env.fable_scratch.num_unique) {
                    throw std::out_of_range(
                        "VectorizedEnvPool::submit_actions: FableDan unique action index out of range"
                    );
                }
            } else {
                if (chosen < 0 || chosen >= env.table.legal_actions.size()) {
                    throw std::out_of_range(
                        "VectorizedEnvPool::submit_actions: canonical action index out of range"
                    );
                }
            }

            if (logps != nullptr && !std::isfinite(logps[i])) {
                throw std::invalid_argument(
                    "VectorizedEnvPool::submit_actions: logps contains non-finite value (NaN or Inf)"
                );
            }
        }

        for (int i = 0; i < count; ++i) {
            const int32_t eid = env_ids[i];
            EnvSlot& env = envs_[static_cast<size_t>(eid)];
            int32_t canon_idx = chosen_indices[i];
            if (env.staged_slot_id == SLOT_FABLEDAN) {
                canon_idx = env.fable_scratch.unique_to_canon[static_cast<size_t>(canon_idx)];
            }
            env.pending_chosen_idx = canon_idx;
            env.pending_logp = (logps != nullptr) ? logps[i] : 0.0f;
            env.has_pending_action = true;
            env.state = SlotState::IN_WORKER;
            work_queue_.push_back(eid);
        }
        waiting_gpu_envs_ -= count;
        in_flight_envs_ += count;
    }

    work_cv_.notify_all();
}

RolloutData VectorizedEnvPool::drain_completed_rollout() {
    {
        std::lock_guard<std::mutex> lk(ready_mu_);
        rethrow_if_error_locked();
    }
    return storage_.drain();
}

PoolStats VectorizedEnvPool::get_stats() const {
    PoolStats st{};
    st.total_episodes_completed = total_episodes_completed_.load(std::memory_order_relaxed);
    st.total_steps_executed = total_steps_executed_.load(std::memory_order_relaxed);
    st.total_n1_short_circuits = total_n1_short_circuits_.load(std::memory_order_relaxed);
    st.total_infer_requests = total_infer_requests_.load(std::memory_order_relaxed);
    st.total_fabledan_requests = total_fabledan_requests_.load(std::memory_order_relaxed);
    st.total_overflow_signals = total_overflow_signals_.load(std::memory_order_relaxed);
    {
        std::scoped_lock lk(work_mu_, ready_mu_);
        st.active_envs = active_envs_;
        st.pending_episodes = static_cast<int32_t>(pending_specs_.size());
        st.in_flight_envs = in_flight_envs_;
        st.waiting_gpu_envs = waiting_gpu_envs_;
    }
    return st;
}

}  // namespace danks_v5
