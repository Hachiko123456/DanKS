// Standalone L4 C++20 multi-threaded stress, canary overflow, RAII destructor,
// and determinism / seat_shift symmetry test suite for DanKS v5.0 VectorizedEnvPool.
// Zero external dependencies; GCC 11.2 portable C++20 only.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "danks_v5/card_repr.hpp"
#include "danks_v5/env_pool.hpp"
#include "danks_v5/fabledan_encoder.hpp"
#include "danks_v5/rollout_storage.hpp"
#include "danks_v5/schema_constants.hpp"

using namespace danks_v5;

namespace {

int g_passed = 0;
int g_failed = 0;

void record_check(bool cond, const char* name, int line) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::printf("[FAIL] line %d: %s\n", line, name);
    }
}

#define CHECK(cond, name) record_check((cond), (name), __LINE__)

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

struct GuardedPollBuffers {
    static constexpr size_t GUARD = 64u;
    static constexpr float CANARY_F = -9999.0f;
    static constexpr int64_t CANARY_I64 = -999999LL;
    static constexpr int32_t CANARY_I32 = -999999;

    int32_t v5_max_batch = 0;
    int32_t v5_max_actions = 0;
    int32_t fable_max_batch = 0;
    int32_t fable_max_unique = 0;

    std::vector<float> v5_state;
    std::vector<float> v5_hist;
    std::vector<float> v5_actions;
    std::vector<int64_t> v5_offsets;

    std::vector<int32_t> fable_tokens;
    std::vector<int32_t> fable_lens;
    std::vector<float> fable_feats;
    std::vector<int64_t> fable_offsets;
    std::vector<int32_t> fable_sem_keys;

    GuardedPollBuffers(int32_t v5_b, int32_t v5_a, int32_t fb_b, int32_t fb_u) {
        allocate(v5_b, v5_a, fb_b, fb_u);
    }

    void allocate(int32_t v5_b, int32_t v5_a, int32_t fb_b, int32_t fb_u) {
        v5_max_batch = v5_b;
        v5_max_actions = v5_a;
        fable_max_batch = fb_b;
        fable_max_unique = fb_u;

        v5_state.assign(
            2u * GUARD + static_cast<size_t>(v5_b) * static_cast<size_t>(STATE_DIM), CANARY_F
        );
        v5_hist.assign(
            2u * GUARD + static_cast<size_t>(v5_b) * static_cast<size_t>(HISTORY_LEN * HISTORY_DIM),
            CANARY_F
        );
        v5_actions.assign(
            2u * GUARD + static_cast<size_t>(v5_a) * static_cast<size_t>(ACTION_DIM), CANARY_F
        );
        v5_offsets.assign(2u * GUARD + static_cast<size_t>(v5_b) + 1u, CANARY_I64);

        fable_tokens.assign(
            2u * GUARD + static_cast<size_t>(fb_b) * static_cast<size_t>(FABLE_MAX_SEQ), CANARY_I32
        );
        fable_lens.assign(2u * GUARD + static_cast<size_t>(fb_b), CANARY_I32);
        fable_feats.assign(
            2u * GUARD + static_cast<size_t>(fb_u) * static_cast<size_t>(FABLE_FEAT_DIM), CANARY_F
        );
        fable_offsets.assign(2u * GUARD + static_cast<size_t>(fb_b) + 1u, CANARY_I64);
        fable_sem_keys.assign(2u * GUARD + static_cast<size_t>(fb_u), CANARY_I32);
    }

    PollOutputBuffers view() noexcept {
        PollOutputBuffers out{};
        out.v5_state = v5_state.data() + GUARD;
        out.v5_hist = v5_hist.data() + GUARD;
        out.v5_actions = v5_actions.data() + GUARD;
        out.v5_offsets = v5_offsets.data() + GUARD;
        out.v5_max_batch = v5_max_batch;
        out.v5_max_actions = v5_max_actions;

        out.fable_tokens = fable_tokens.data() + GUARD;
        out.fable_lens = fable_lens.data() + GUARD;
        out.fable_feats = fable_feats.data() + GUARD;
        out.fable_offsets = fable_offsets.data() + GUARD;
        out.fable_sem_keys = fable_sem_keys.data() + GUARD;
        out.fable_max_batch = fable_max_batch;
        out.fable_max_unique = fable_max_unique;
        return out;
    }

    template <typename T>
    static bool check_vec_guards(const std::vector<T>& v, T sentinel) noexcept {
        if (v.size() < 2u * GUARD) {
            return false;
        }
        for (size_t i = 0; i < GUARD; ++i) {
            if (v[i] != sentinel || v[v.size() - GUARD + i] != sentinel) {
                return false;
            }
        }
        return true;
    }

    bool guards_intact() const noexcept {
        return check_vec_guards(v5_state, CANARY_F) &&
               check_vec_guards(v5_hist, CANARY_F) &&
               check_vec_guards(v5_actions, CANARY_F) &&
               check_vec_guards(v5_offsets, CANARY_I64) &&
               check_vec_guards(fable_tokens, CANARY_I32) &&
               check_vec_guards(fable_lens, CANARY_I32) &&
               check_vec_guards(fable_feats, CANARY_F) &&
               check_vec_guards(fable_offsets, CANARY_I64) &&
               check_vec_guards(fable_sem_keys, CANARY_I32);
    }
};

EpisodeSpec make_mixed_spec(int idx, int64_t ep_id, uint64_t seed) {
    EpisodeSpec spec{};
    spec.episode_id = ep_id;
    spec.seed = seed;
    spec.level_opt = -1;
    spec.fp_opt = -1;
    spec.seat_shift = static_cast<uint8_t>(idx % 4);
    spec.has_explicit_hands = false;

    const int mode = idx % 5;
    if (mode == 0) {
        const uint8_t cur = static_cast<uint8_t>(idx % 4);
        const uint8_t partner = static_cast<uint8_t>((cur + 2) % 4);
        const uint8_t opp0 = static_cast<uint8_t>((cur + 1) % 4);
        const uint8_t opp1 = static_cast<uint8_t>((cur + 3) % 4);
        spec.partner_mode = 0;
        spec.regime_id = 1;
        spec.opponent_bucket = OPP_BUCKET_FABLEDAN;
        spec.is_vaccine = 1;
        spec.pfsp_entry_idx = -1;
        spec.record_seat_mask = static_cast<uint8_t>(1u << cur);
        spec.seat_slot_id[cur] = SLOT_V5_CURRENT;
        spec.seat_slot_id[partner] = SLOT_V5_HCO_AVG;
        spec.seat_slot_id[opp0] = SLOT_FABLEDAN;
        spec.seat_slot_id[opp1] = SLOT_FABLEDAN;
        spec.seat_temp[cur] = 1.0f;
        spec.seat_temp[partner] = 0.7f;
        spec.seat_temp[opp0] = 0.08f;
        spec.seat_temp[opp1] = 0.08f;
    } else if (mode == 1) {
        const uint8_t team = static_cast<uint8_t>(idx % 2);
        const int pfsp_idx = (idx / 5) % 4;
        const uint8_t pfsp_slot = static_cast<uint8_t>(SLOT_PFSP_0 + pfsp_idx);
        spec.partner_mode = 1;
        spec.regime_id = 2;
        spec.opponent_bucket = OPP_BUCKET_PFSP_HIST;
        spec.is_vaccine = 0;
        spec.pfsp_entry_idx = pfsp_idx;
        spec.record_seat_mask = static_cast<uint8_t>((1u << team) | (1u << (team + 2)));
        for (uint8_t s = 0; s < 4; ++s) {
            if ((s % 2) == team) {
                spec.seat_slot_id[s] = SLOT_V5_CURRENT;
                spec.seat_temp[s] = 1.0f;
            } else {
                spec.seat_slot_id[s] = pfsp_slot;
                spec.seat_temp[s] = 0.85f;
            }
        }
    } else if (mode == 2) {
        const uint8_t team = static_cast<uint8_t>((idx / 5) % 2);
        spec.partner_mode = 1;
        spec.regime_id = 3;
        spec.opponent_bucket = OPP_BUCKET_FABLEDAN;
        spec.is_vaccine = 1;
        spec.pfsp_entry_idx = -1;
        spec.record_seat_mask = static_cast<uint8_t>((1u << team) | (1u << (team + 2)));
        for (uint8_t s = 0; s < 4; ++s) {
            if ((s % 2) == team) {
                spec.seat_slot_id[s] = SLOT_V5_CURRENT;
                spec.seat_temp[s] = 1.0f;
            } else {
                spec.seat_slot_id[s] = SLOT_FABLEDAN;
                spec.seat_temp[s] = 0.08f;
            }
        }
    } else if (mode == 3) {
        const uint8_t cur = static_cast<uint8_t>(idx % 4);
        const uint8_t partner = static_cast<uint8_t>((cur + 2) % 4);
        const uint8_t opp0 = static_cast<uint8_t>((cur + 1) % 4);
        const uint8_t opp1 = static_cast<uint8_t>((cur + 3) % 4);
        spec.partner_mode = 0;
        spec.regime_id = 0;
        spec.opponent_bucket = OPP_BUCKET_HCO_WINNER;
        spec.is_vaccine = 0;
        spec.pfsp_entry_idx = -1;
        spec.record_seat_mask = static_cast<uint8_t>(1u << cur);
        spec.seat_slot_id[cur] = SLOT_V5_CURRENT;
        spec.seat_slot_id[partner] = SLOT_V5_HCO_AVG;
        spec.seat_slot_id[opp0] = SLOT_V5_HCO_WINNER;
        spec.seat_slot_id[opp1] = SLOT_V5_HCO_WINNER;
        spec.seat_temp[cur] = 1.0f;
        spec.seat_temp[partner] = 0.7f;
        spec.seat_temp[opp0] = 0.7f;
        spec.seat_temp[opp1] = 0.7f;
    } else {
        // v5.0 vs v4.6-r2 champion anchor (bucket 4, slot 8)
        const uint8_t team = static_cast<uint8_t>(idx % 2);
        spec.partner_mode = 1;
        spec.regime_id = 4;
        spec.opponent_bucket = OPP_BUCKET_V46_CHAMP;
        spec.is_vaccine = 0;
        spec.pfsp_entry_idx = -1;
        spec.record_seat_mask = static_cast<uint8_t>((1u << team) | (1u << (team + 2)));
        for (uint8_t s = 0; s < 4; ++s) {
            if ((s % 2) == team) {
                spec.seat_slot_id[s] = SLOT_V5_CURRENT;
                spec.seat_temp[s] = 1.0f;
            } else {
                spec.seat_slot_id[s] = SLOT_V46_CHAMP;
                spec.seat_temp[s] = 0.5f;
            }
        }
    }

    return spec;
}

bool validate_episode_summary(const EpisodeSummary& s) noexcept {
    if (s.winner_team != 0 && s.winner_team != 1) {
        return false;
    }
    if (s.rank_inc < 1 || s.rank_inc > 3 || s.steps <= 0 || s.steps >= 512) {
        return false;
    }
    uint8_t perm_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const uint8_t seat = s.finish_order[k];
        if (seat >= 4 || s.ranks_by_seat[seat] != static_cast<uint8_t>(k + 1)) {
            return false;
        }
        perm_mask |= static_cast<uint8_t>(1u << seat);
    }
    if (perm_mask != 0x0Fu) {
        return false;
    }
    const int8_t expected_abs_mult = (s.rank_inc == 3) ? 4 : ((s.rank_inc == 2) ? 2 : 1);
    for (int seat = 0; seat < 4; ++seat) {
        const int8_t expected_bm =
            (static_cast<int8_t>(seat % 2) == s.winner_team)
                ? expected_abs_mult
                : static_cast<int8_t>(-expected_abs_mult);
        if (s.bean_mult[seat] != expected_bm) {
            return false;
        }
        const float expected_rew = static_cast<float>(expected_bm) / 4.0f;
        if (!std::isfinite(s.reward_norm[seat]) ||
            std::fabs(s.reward_norm[seat] - expected_rew) > 1e-6f) {
            return false;
        }
    }
    return true;
}

struct DrainValidationStats {
    int64_t summaries_seen = 0;
    int64_t steps_seen = 0;
    int64_t trajs_seen = 0;
    bool all_summaries_valid = true;
    bool no_duplicate_ep = true;
    bool all_shapes_valid = true;
    bool all_features_finite = true;
    bool all_actions_valid = true;
    bool all_terminals_valid = true;
};

void validate_drained_rollout(
    const RolloutData& data,
    int total_games,
    std::vector<uint8_t>& seen_eps,
    DrainValidationStats& out_stats
) {
    std::unordered_map<int64_t, const EpisodeSummary*> ep_map;
    ep_map.reserve(data.summaries.size() * 2u + 16u);

    for (const EpisodeSummary& s : data.summaries) {
        ++out_stats.summaries_seen;
        if (!validate_episode_summary(s)) {
            out_stats.all_summaries_valid = false;
        }
        if (s.episode_id < 1 || s.episode_id > static_cast<int64_t>(total_games)) {
            out_stats.all_summaries_valid = false;
        } else {
            const size_t idx = static_cast<size_t>(s.episode_id - 1);
            if (seen_eps[idx] != 0u) {
                out_stats.no_duplicate_ep = false;
            }
            seen_eps[idx] = 1u;
        }
        ep_map[s.episode_id] = &s;
    }

    const int64_t T = data.num_steps();
    out_stats.steps_seen += T;

    const size_t t_sz = static_cast<size_t>(T);
    if (data.state_feats.size() != t_sz * static_cast<size_t>(STATE_DIM) ||
        data.history.size() != t_sz * static_cast<size_t>(HISTORY_LEN * HISTORY_DIM) ||
        data.full_state.size() != t_sz * static_cast<size_t>(FULL_STATE_DIM) ||
        data.belief_dist.size() != t_sz * static_cast<size_t>(BELIEF_SEATS * BELIEF_CATS) ||
        data.belief_mask.size() != t_sz * static_cast<size_t>(BELIEF_CATS) ||
        data.belief_bombs.size() != t_sz * static_cast<size_t>(BELIEF_BOMB_DIM)) {
        out_stats.all_shapes_valid = false;
        return;
    }

    int64_t act_cursor = 0;
    for (int64_t t = 0; t < T; ++t) {
        const size_t ti = static_cast<size_t>(t);
        const int64_t len = data.lengths[ti];
        const int64_t chosen = data.chosen_local_idx[ti];
        if (len < 1 || chosen < 0 || chosen >= len) {
            out_stats.all_actions_valid = false;
        }
        const auto it = ep_map.find(data.episode_id[ti]);
        if (it == ep_map.end()) {
            out_stats.all_terminals_valid = false;
        } else {
            const EpisodeSummary* sum = it->second;
            const int64_t seat = data.seat_id[ti];
            const bool is_run_end =
                (t + 1 == T) ||
                (data.episode_id[ti + 1] != data.episode_id[ti]) ||
                (data.seat_id[ti + 1] != data.seat_id[ti]);
            if (is_run_end) {
                ++out_stats.trajs_seen;
                if (data.done[ti] != 1u ||
                    std::fabs(data.reward[ti] - sum->reward_norm[seat]) > 1e-6f) {
                    out_stats.all_terminals_valid = false;
                }
            } else if (data.done[ti] != 0u || data.reward[ti] != 0.0f) {
                out_stats.all_terminals_valid = false;
            }
        }

        const float* st = data.state_feats.data() + ti * static_cast<size_t>(STATE_DIM);
        for (int k = 0; k < STATE_DIM; ++k) {
            if (!std::isfinite(st[k])) {
                out_stats.all_features_finite = false;
                break;
            }
        }
        const float* bb = data.belief_bombs.data() + ti * static_cast<size_t>(BELIEF_BOMB_DIM);
        for (int k = 0; k < BELIEF_BOMB_DIM; ++k) {
            if (!std::isfinite(bb[k])) {
                out_stats.all_features_finite = false;
                break;
            }
        }
        act_cursor += len;
    }

    if (static_cast<size_t>(act_cursor) * static_cast<size_t>(ACTION_DIM) != data.flat_actions.size()) {
        out_stats.all_shapes_valid = false;
    }
}

void test_high_concurrency_stress(int games, int threads) {
    std::printf("\n=== Test 1: DanKS v5.0 9-Slot Stress (games=%d, threads=%d) ===\n", games, threads);

    const int num_envs = std::max(1, std::min(128, games));
    VectorizedEnvPool pool(num_envs, threads, 65536, 512);

    std::vector<EpisodeSpec> specs;
    specs.reserve(static_cast<size_t>(games));
    for (int i = 0; i < games; ++i) {
        const uint64_t seed = 0x20261211ULL + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
        specs.push_back(make_mixed_spec(i, static_cast<int64_t>(i + 1), seed));
    }

    GuardedPollBuffers bufs(num_envs, 65536, num_envs, 65536);
    std::vector<int32_t> chosen(static_cast<size_t>(num_envs), 0);
    std::vector<float> logps(static_cast<size_t>(num_envs), 0.0f);
    std::vector<uint8_t> seen_eps(static_cast<size_t>(games), 0u);
    DrainValidationStats dstats{};

    uint64_t rng = 0xCAFEBABE12345678ULL;
    uint64_t poll_iters = 0;
    bool any_n1_polled = false;
    bool any_bad_poll = false;
    bool any_guard_corrupt = false;
    std::array<uint64_t, NUM_MODEL_SLOTS> slot_batches{};

    const auto t0 = std::chrono::steady_clock::now();
    pool.start_episodes(specs);

    while (true) {
        const PollOutputBuffers out_view = bufs.view();
        const PollResult res = pool.poll_next_bucket(out_view, 32, 300);
        ++poll_iters;

        if (!bufs.guards_intact()) {
            any_guard_corrupt = true;
        }
        if (res.all_done) {
            break;
        }
        if (res.overflow_required_n > 0) {
            const int32_t new_v5_a = res.is_fabledan
                                         ? bufs.v5_max_actions
                                         : std::max(bufs.v5_max_actions * 2, res.overflow_required_n);
            const int32_t new_fb_u = res.is_fabledan
                                         ? std::max(bufs.fable_max_unique * 2, res.overflow_required_n)
                                         : bufs.fable_max_unique;
            bufs.allocate(num_envs, new_v5_a, num_envs, new_fb_u);
            continue;
        }
        if (res.batch_size <= 0 || res.slot_id < 0 || res.slot_id >= NUM_MODEL_SLOTS) {
            any_bad_poll = true;
            break;
        }
        ++slot_batches[static_cast<size_t>(res.slot_id)];

        if (!res.is_fabledan) {
            for (int32_t b = 0; b < res.batch_size; ++b) {
                const int64_t len = out_view.v5_offsets[b + 1] - out_view.v5_offsets[b];
                if (len <= 1) {
                    any_n1_polled = true;
                }
                const int64_t safe_len = (len > 0) ? len : 1;
                chosen[static_cast<size_t>(b)] =
                    static_cast<int32_t>(splitmix64_next(rng) % static_cast<uint64_t>(safe_len));
                logps[static_cast<size_t>(b)] = -std::log(static_cast<float>(safe_len));
            }
        } else {
            for (int32_t b = 0; b < res.batch_size; ++b) {
                const int64_t u_len = out_view.fable_offsets[b + 1] - out_view.fable_offsets[b];
                const int64_t safe_u = (u_len > 0) ? u_len : 1;
                chosen[static_cast<size_t>(b)] =
                    static_cast<int32_t>(splitmix64_next(rng) % static_cast<uint64_t>(safe_u));
                logps[static_cast<size_t>(b)] = 0.0f;
            }
        }

        pool.submit_actions(res.env_ids.data(), chosen.data(), logps.data(), res.batch_size);

        if ((poll_iters & 255ULL) == 0ULL) {
            RolloutData chunk = pool.drain_completed_rollout();
            if (!chunk.summaries.empty() || chunk.num_steps() > 0) {
                validate_drained_rollout(chunk, games, seen_eps, dstats);
            }
        }
    }

    const double elapsed_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    RolloutData tail = pool.drain_completed_rollout();
    validate_drained_rollout(tail, games, seen_eps, dstats);

    const PoolStats stats = pool.get_stats();
    std::printf("  Completed %llu games, %llu steps in %.3fs (%.1f games/s)\n",
                static_cast<unsigned long long>(stats.total_episodes_completed),
                static_cast<unsigned long long>(stats.total_steps_executed),
                elapsed_s,
                static_cast<double>(games) / std::max(elapsed_s, 1e-6));

    CHECK(!any_bad_poll, "stress: all polled buckets valid");
    CHECK(!any_guard_corrupt, "stress: all canary guards intact");
    CHECK(!any_n1_polled, "stress: ZERO N==1 actions ever polled");
    CHECK(stats.total_episodes_completed == static_cast<uint64_t>(games), "stress: exact games completed");
    CHECK(dstats.summaries_seen == static_cast<int64_t>(games), "stress: exact summaries drained");
    CHECK(dstats.all_summaries_valid && dstats.no_duplicate_ep, "stress: all summaries valid & unique");
    CHECK(dstats.all_shapes_valid && dstats.all_features_finite, "stress: all v3 shapes & values finite");
    CHECK(dstats.all_actions_valid && dstats.all_terminals_valid, "stress: all actions & terminals valid");
    if (games >= 25) {
        bool all_9_slots_hit = true;
        for (int s = 0; s < NUM_MODEL_SLOTS; ++s) {
            if (slot_batches[static_cast<size_t>(s)] == 0) {
                all_9_slots_hit = false;
            }
        }
        CHECK(all_9_slots_hit, "stress: all 9 model slots (0..8 incl. SLOT_V46_CHAMP) exercised");
    }
}

void test_abrupt_raii_destructor(int threads) {
    const int n_threads = std::max(1, std::min(threads, 4));
    const auto t0 = std::chrono::steady_clock::now();
    {
        VectorizedEnvPool pool(16, n_threads, 65536, 512);
        std::vector<EpisodeSpec> specs;
        for (int i = 0; i < 32; ++i) {
            specs.push_back(make_mixed_spec(i, static_cast<int64_t>(3000 + i), 0x777000ULL + static_cast<uint64_t>(i)));
        }
        GuardedPollBuffers bufs(16, 65536, 16, 65536);
        pool.start_episodes(specs);
        (void)pool.poll_next_bucket(bufs.view(), 4, 5000);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(ms < 10000.0, "raii_abort: abrupt destructor exited cleanly without hang");
}

}  // namespace

int main(int argc, char** argv) {
    int games = 500;
    int threads = 4;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--games") == 0 && i + 1 < argc) {
            games = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        }
    }
    if (games < 1) games = 1;
    if (threads < 1) threads = 1;

    test_high_concurrency_stress(games, threads);
    test_abrupt_raii_destructor(threads);

    std::printf("\nDanKS v5.0 EnvPool Stress Summary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
