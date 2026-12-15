// Standalone L4 C++20 multi-threaded stress, canary overflow, RAII destructor,
// and determinism / seat_shift symmetry test suite for VectorizedEnvPool.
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

#include "danks_v4/card_repr.hpp"
#include "danks_v4/env_pool.hpp"
#include "danks_v4/fabledan_encoder.hpp"
#include "danks_v4/rollout_storage.hpp"
#include "danks_v4/schema_constants.hpp"

using namespace danks_v4;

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

// Guarded output buffers with canary sentinels strictly before and after every exposed slice.
struct GuardedPollBuffers {
    static constexpr size_t GUARD = 64u;
    static constexpr float CANARY_F = -9999.0f;
    static constexpr int64_t CANARY_I64 = -999999LL;
    static constexpr int32_t CANARY_I32 = -999999;

    int32_t v4_max_batch = 0;
    int32_t v4_max_actions = 0;
    int32_t fable_max_batch = 0;
    int32_t fable_max_unique = 0;

    std::vector<float> v4_state;
    std::vector<float> v4_hist;
    std::vector<float> v4_actions;
    std::vector<int64_t> v4_offsets;

    std::vector<int32_t> fable_tokens;
    std::vector<int32_t> fable_lens;
    std::vector<float> fable_feats;
    std::vector<int64_t> fable_offsets;
    std::vector<int32_t> fable_sem_keys;

    GuardedPollBuffers(int32_t v4_b, int32_t v4_a, int32_t fb_b, int32_t fb_u) {
        allocate(v4_b, v4_a, fb_b, fb_u);
    }

    void allocate(int32_t v4_b, int32_t v4_a, int32_t fb_b, int32_t fb_u) {
        v4_max_batch = v4_b;
        v4_max_actions = v4_a;
        fable_max_batch = fb_b;
        fable_max_unique = fb_u;

        v4_state.assign(
            2u * GUARD + static_cast<size_t>(v4_b) * static_cast<size_t>(STATE_DIM), CANARY_F
        );
        v4_hist.assign(
            2u * GUARD + static_cast<size_t>(v4_b) * static_cast<size_t>(HISTORY_LEN * HISTORY_DIM),
            CANARY_F
        );
        v4_actions.assign(
            2u * GUARD + static_cast<size_t>(v4_a) * static_cast<size_t>(ACTION_DIM), CANARY_F
        );
        v4_offsets.assign(2u * GUARD + static_cast<size_t>(v4_b) + 1u, CANARY_I64);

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
        out.v4_state = v4_state.data() + GUARD;
        out.v4_hist = v4_hist.data() + GUARD;
        out.v4_actions = v4_actions.data() + GUARD;
        out.v4_offsets = v4_offsets.data() + GUARD;
        out.v4_max_batch = v4_max_batch;
        out.v4_max_actions = v4_max_actions;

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
            if (v[i] != sentinel) {
                return false;
            }
            if (v[v.size() - GUARD + i] != sentinel) {
                return false;
            }
        }
        return true;
    }

    bool guards_intact() const noexcept {
        return check_vec_guards(v4_state, CANARY_F) &&
               check_vec_guards(v4_hist, CANARY_F) &&
               check_vec_guards(v4_actions, CANARY_F) &&
               check_vec_guards(v4_offsets, CANARY_I64) &&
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

    const int mode = idx % 4;
    if (mode == 0) {
        // Wild-partner with FableDan vaccine (slots 0, 1, 7)
        const uint8_t cur = static_cast<uint8_t>(idx % 4);
        const uint8_t partner = static_cast<uint8_t>((cur + 2) % 4);
        const uint8_t opp0 = static_cast<uint8_t>((cur + 1) % 4);
        const uint8_t opp1 = static_cast<uint8_t>((cur + 3) % 4);
        spec.partner_mode = 0;
        spec.regime_id = 1;
        spec.opponent_bucket = 1;
        spec.is_vaccine = 1;
        spec.pfsp_entry_idx = -1;
        spec.record_seat_mask = static_cast<uint8_t>(1u << cur);
        spec.seat_slot_id[cur] = SLOT_V4_CURRENT;
        spec.seat_slot_id[partner] = SLOT_V4_HCO_AVG;
        spec.seat_slot_id[opp0] = SLOT_FABLEDAN;
        spec.seat_slot_id[opp1] = SLOT_FABLEDAN;
        spec.seat_temp[cur] = 1.0f;
        spec.seat_temp[partner] = 0.7f;
        spec.seat_temp[opp0] = 0.08f;
        spec.seat_temp[opp1] = 0.08f;
    } else if (mode == 1) {
        // Self-play with 4 PFSP slots (slots 0, 3..6)
        const uint8_t team = static_cast<uint8_t>(idx % 2);
        const int pfsp_idx = (idx / 4) % 4;
        const uint8_t pfsp_slot = static_cast<uint8_t>(SLOT_PFSP_0 + pfsp_idx);
        spec.partner_mode = 1;
        spec.regime_id = 2;
        spec.opponent_bucket = 3;
        spec.is_vaccine = 0;
        spec.pfsp_entry_idx = pfsp_idx;
        spec.record_seat_mask = static_cast<uint8_t>((1u << team) | (1u << (team + 2)));
        for (uint8_t s = 0; s < 4; ++s) {
            if ((s % 2) == team) {
                spec.seat_slot_id[s] = SLOT_V4_CURRENT;
                spec.seat_temp[s] = 1.0f;
            } else {
                spec.seat_slot_id[s] = pfsp_slot;
                spec.seat_temp[s] = 0.85f;
            }
        }
    } else if (mode == 2) {
        // Self-play with FableDan opponents (slots 0, 7)
        const uint8_t team = static_cast<uint8_t>((idx / 4) % 2);
        spec.partner_mode = 1;
        spec.regime_id = 3;
        spec.opponent_bucket = 1;
        spec.is_vaccine = 1;
        spec.pfsp_entry_idx = -1;
        spec.record_seat_mask = static_cast<uint8_t>((1u << team) | (1u << (team + 2)));
        for (uint8_t s = 0; s < 4; ++s) {
            if ((s % 2) == team) {
                spec.seat_slot_id[s] = SLOT_V4_CURRENT;
                spec.seat_temp[s] = 1.0f;
            } else {
                spec.seat_slot_id[s] = SLOT_FABLEDAN;
                spec.seat_temp[s] = 0.08f;
            }
        }
    } else {
        // Wild-partner with HCO winner opponents (slots 0, 1, 2)
        const uint8_t cur = static_cast<uint8_t>(idx % 4);
        const uint8_t partner = static_cast<uint8_t>((cur + 2) % 4);
        const uint8_t opp0 = static_cast<uint8_t>((cur + 1) % 4);
        const uint8_t opp1 = static_cast<uint8_t>((cur + 3) % 4);
        spec.partner_mode = 0;
        spec.regime_id = 0;
        spec.opponent_bucket = 0;
        spec.is_vaccine = 0;
        spec.pfsp_entry_idx = -1;
        spec.record_seat_mask = static_cast<uint8_t>(1u << cur);
        spec.seat_slot_id[cur] = SLOT_V4_CURRENT;
        spec.seat_slot_id[partner] = SLOT_V4_HCO_AVG;
        spec.seat_slot_id[opp0] = SLOT_V4_HCO_WINNER;
        spec.seat_slot_id[opp1] = SLOT_V4_HCO_WINNER;
        spec.seat_temp[cur] = 1.0f;
        spec.seat_temp[partner] = 0.7f;
        spec.seat_temp[opp0] = 0.7f;
        spec.seat_temp[opp1] = 0.7f;
    }

    return spec;
}

bool validate_episode_summary(const EpisodeSummary& s) noexcept {
    if (s.winner_team != 0 && s.winner_team != 1) {
        return false;
    }
    if (s.rank_inc < 1 || s.rank_inc > 3) {
        return false;
    }
    if (s.steps <= 0 || s.steps >= 512) {
        return false;
    }
    uint8_t perm_mask = 0;
    for (int k = 0; k < 4; ++k) {
        const uint8_t seat = s.finish_order[k];
        if (seat >= 4) {
            return false;
        }
        perm_mask |= static_cast<uint8_t>(1u << seat);
        if (s.ranks_by_seat[seat] != static_cast<uint8_t>(k + 1)) {
            return false;
        }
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
        data.partner_mode.size() != t_sz ||
        data.regime_id.size() != t_sz ||
        data.opponent_bucket.size() != t_sz ||
        data.episode_id.size() != t_sz ||
        data.seat_id.size() != t_sz ||
        data.chosen_local_idx.size() != t_sz ||
        data.old_logp.size() != t_sz ||
        data.reward.size() != t_sz ||
        data.done.size() != t_sz ||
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
        if (!std::isfinite(data.old_logp[ti]) || !std::isfinite(data.reward[ti])) {
            out_stats.all_features_finite = false;
        }

        const auto it = ep_map.find(data.episode_id[ti]);
        if (it == ep_map.end()) {
            out_stats.all_terminals_valid = false;
        } else {
            const EpisodeSummary* sum = it->second;
            const int64_t seat = data.seat_id[ti];
            if (seat < 0 || seat >= 4 ||
                (sum->record_seat_mask & static_cast<uint8_t>(1u << seat)) == 0u ||
                data.partner_mode[ti] != static_cast<int64_t>(sum->partner_mode) ||
                data.regime_id[ti] != static_cast<int64_t>(sum->regime_id) ||
                data.opponent_bucket[ti] != static_cast<int64_t>(sum->opponent_bucket)) {
                out_stats.all_terminals_valid = false;
            }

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
            } else {
                if (data.done[ti] != 0u || data.reward[ti] != 0.0f) {
                    out_stats.all_terminals_valid = false;
                }
            }
        }

        // Verify finiteness of state, history, full_state, belief targets, and actions.
        const float* st = data.state_feats.data() + ti * static_cast<size_t>(STATE_DIM);
        for (int k = 0; k < STATE_DIM; ++k) {
            if (!std::isfinite(st[k])) {
                out_stats.all_features_finite = false;
                break;
            }
        }
        const float* fs = data.full_state.data() + ti * static_cast<size_t>(FULL_STATE_DIM);
        for (int k = 0; k < FULL_STATE_DIM; ++k) {
            if (!std::isfinite(fs[k])) {
                out_stats.all_features_finite = false;
                break;
            }
        }
        const float* hm = data.history.data() + ti * static_cast<size_t>(HISTORY_LEN * HISTORY_DIM);
        for (int k = 0; k < HISTORY_LEN * HISTORY_DIM; ++k) {
            if (!std::isfinite(hm[k])) {
                out_stats.all_features_finite = false;
                break;
            }
        }
        const float* bd = data.belief_dist.data() + ti * static_cast<size_t>(BELIEF_SEATS * BELIEF_CATS);
        for (int k = 0; k < BELIEF_SEATS * BELIEF_CATS; ++k) {
            if (!std::isfinite(bd[k])) {
                out_stats.all_features_finite = false;
                break;
            }
        }
        const float* bm = data.belief_mask.data() + ti * static_cast<size_t>(BELIEF_CATS);
        for (int k = 0; k < BELIEF_CATS; ++k) {
            if (!std::isfinite(bm[k])) {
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

        if (len > 0 && static_cast<size_t>(act_cursor + len) * static_cast<size_t>(ACTION_DIM) <=
                           data.flat_actions.size()) {
            const float* act_base =
                data.flat_actions.data() + static_cast<size_t>(act_cursor) * static_cast<size_t>(ACTION_DIM);
            const size_t n_floats = static_cast<size_t>(len) * static_cast<size_t>(ACTION_DIM);
            for (size_t k = 0; k < n_floats; ++k) {
                if (!std::isfinite(act_base[k])) {
                    out_stats.all_features_finite = false;
                    break;
                }
            }
        } else {
            out_stats.all_shapes_valid = false;
        }
        act_cursor += len;
    }

    if (static_cast<size_t>(act_cursor) * static_cast<size_t>(ACTION_DIM) != data.flat_actions.size()) {
        out_stats.all_shapes_valid = false;
    }
}

// ---------------------------------------------------------------------------
// Test 1: High-Concurrency Multi-Slot Stress Test
// ---------------------------------------------------------------------------
void test_high_concurrency_stress(int games, int threads) {
    std::printf("\n=== Test 1: High-Concurrency Multi-Slot Stress (games=%d, threads=%d) ===\n",
                games, threads);

    const int num_envs = std::max(1, std::min(256, games));
    VectorizedEnvPool pool(num_envs, threads, 65536, 512);

    std::vector<EpisodeSpec> specs;
    specs.reserve(static_cast<size_t>(games));
    for (int i = 0; i < games; ++i) {
        const uint64_t seed = 0x20261207ULL + static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL;
        specs.push_back(make_mixed_spec(i, static_cast<int64_t>(i + 1), seed));
    }

    GuardedPollBuffers bufs(num_envs, 65536, num_envs, 65536);
    std::vector<int32_t> chosen(static_cast<size_t>(num_envs), 0);
    std::vector<float> logps(static_cast<size_t>(num_envs), 0.0f);
    std::vector<uint8_t> seen_eps(static_cast<size_t>(games), 0u);
    DrainValidationStats dstats{};

    uint64_t rng = 0xCAFEBABE12345678ULL;
    uint64_t v4_batches = 0;
    uint64_t fable_batches = 0;
    uint64_t poll_iters = 0;
    bool any_n1_polled_v4 = false;
    bool any_bad_poll = false;
    bool any_nonfinite_polled = false;
    bool any_guard_corrupt = false;
    std::array<uint64_t, NUM_MODEL_SLOTS> slot_batches{};

    const auto t0 = std::chrono::steady_clock::now();
    pool.start_episodes(specs);

    while (true) {
        const PollOutputBuffers out_view = bufs.view();
        const PollResult res = pool.poll_next_bucket(out_view, 64, 300);
        ++poll_iters;

        if (!bufs.guards_intact()) {
            any_guard_corrupt = true;
        }
        if (res.all_done) {
            break;
        }
        if (res.overflow_required_n > 0) {
            const int32_t new_v4_a = res.is_fabledan
                                         ? bufs.v4_max_actions
                                         : std::max(bufs.v4_max_actions * 2, res.overflow_required_n);
            const int32_t new_fb_u = res.is_fabledan
                                         ? std::max(bufs.fable_max_unique * 2, res.overflow_required_n)
                                         : bufs.fable_max_unique;
            bufs.allocate(num_envs, new_v4_a, num_envs, new_fb_u);
            continue;
        }

        if (res.batch_size <= 0 || res.slot_id < 0 || res.slot_id >= NUM_MODEL_SLOTS ||
            static_cast<int32_t>(res.env_ids.size()) != res.batch_size ||
            static_cast<int32_t>(res.temps.size()) != res.batch_size ||
            res.is_fabledan != (res.slot_id == SLOT_FABLEDAN)) {
            any_bad_poll = true;
            break;
        }
        ++slot_batches[static_cast<size_t>(res.slot_id)];

        if (!res.is_fabledan) {
            ++v4_batches;
            if (out_view.v4_offsets[0] != 0 ||
                out_view.v4_offsets[res.batch_size] != static_cast<int64_t>(res.total_actions)) {
                any_bad_poll = true;
            }
            for (int32_t b = 0; b < res.batch_size; ++b) {
                const int64_t len = out_view.v4_offsets[b + 1] - out_view.v4_offsets[b];
                if (len <= 1) {
                    any_n1_polled_v4 = true;
                }
                const float* st_row = out_view.v4_state + static_cast<size_t>(b) * STATE_DIM;
                if (!std::isfinite(st_row[0]) || !std::isfinite(st_row[STATE_DIM - 1])) {
                    any_nonfinite_polled = true;
                }
                const int64_t safe_len = (len > 0) ? len : 1;
                chosen[static_cast<size_t>(b)] =
                    static_cast<int32_t>(splitmix64_next(rng) % static_cast<uint64_t>(safe_len));
                logps[static_cast<size_t>(b)] = -std::log(static_cast<float>(safe_len));
            }
        } else {
            ++fable_batches;
            if (out_view.fable_offsets[0] != 0 ||
                out_view.fable_offsets[res.batch_size] != static_cast<int64_t>(res.total_actions) ||
                res.max_seq_len < 2 || res.max_seq_len > FABLE_MAX_SEQ) {
                any_bad_poll = true;
            }
            for (int32_t b = 0; b < res.batch_size; ++b) {
                const int64_t u_len = out_view.fable_offsets[b + 1] - out_view.fable_offsets[b];
                if (u_len < 1 || out_view.fable_lens[b] < 2 ||
                    out_view.fable_lens[b] > res.max_seq_len ||
                    out_view.fable_tokens[static_cast<size_t>(b) * FABLE_MAX_SEQ] != FABLE_BOS_TOK) {
                    any_bad_poll = true;
                }
                const int64_t safe_u = (u_len > 0) ? u_len : 1;
                chosen[static_cast<size_t>(b)] =
                    static_cast<int32_t>(splitmix64_next(rng) % static_cast<uint64_t>(safe_u));
                logps[static_cast<size_t>(b)] = 0.0f;
            }
        }

        pool.submit_actions(res.env_ids.data(), chosen.data(), logps.data(), res.batch_size);

        // Periodically drain completed trajectories while workers are active to keep RAM bounded
        // and stress-test concurrent RolloutStorage commit_episode vs drain.
        if ((poll_iters & 255ULL) == 0ULL) {
            RolloutData chunk = pool.drain_completed_rollout();
            if (!chunk.summaries.empty() || chunk.num_steps() > 0) {
                validate_drained_rollout(chunk, games, seen_eps, dstats);
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s =
        std::chrono::duration<double>(t1 - t0).count();

    RolloutData tail = pool.drain_completed_rollout();
    validate_drained_rollout(tail, games, seen_eps, dstats);

    const PoolStats stats = pool.get_stats();
    bool all_eps_seen = true;
    for (int i = 0; i < games; ++i) {
        if (seen_eps[static_cast<size_t>(i)] != 1u) {
            all_eps_seen = false;
            break;
        }
    }

    std::printf(
        "  Completed %llu games, %llu steps in %.3fs (%.1f games/s, %.1f steps/s)\n"
        "  v4_batches=%llu fable_batches=%llu n1_short_circuits=%llu recorded_steps=%lld trajs=%lld\n",
        static_cast<unsigned long long>(stats.total_episodes_completed),
        static_cast<unsigned long long>(stats.total_steps_executed),
        elapsed_s,
        static_cast<double>(games) / std::max(elapsed_s, 1e-6),
        static_cast<double>(stats.total_steps_executed) / std::max(elapsed_s, 1e-6),
        static_cast<unsigned long long>(v4_batches),
        static_cast<unsigned long long>(fable_batches),
        static_cast<unsigned long long>(stats.total_n1_short_circuits),
        static_cast<long long>(dstats.steps_seen),
        static_cast<long long>(dstats.trajs_seen)
    );

    CHECK(!any_bad_poll, "stress: all polled buckets structurally valid");
    CHECK(!any_guard_corrupt, "stress: all canary guards intact");
    CHECK(!any_nonfinite_polled, "stress: all polled features finite");
    CHECK(!any_n1_polled_v4, "stress: ZERO N==1 actions ever appeared in any polled v4 bucket");
    CHECK(stats.total_n1_short_circuits > 0, "stress: total_n1_short_circuits > 0");
    CHECK(stats.total_episodes_completed == static_cast<uint64_t>(games),
          "stress: exact games completed in PoolStats");
    CHECK(stats.active_envs == 0 && stats.pending_episodes == 0 &&
              stats.in_flight_envs == 0 && stats.waiting_gpu_envs == 0,
          "stress: all pool counters return to 0 after completion");
    CHECK(dstats.summaries_seen == static_cast<int64_t>(games),
          "stress: exact games summaries returned across drains");
    CHECK(all_eps_seen && dstats.no_duplicate_ep,
          "stress: every episode_id 1..games observed exactly once");
    CHECK(dstats.all_summaries_valid,
          "stress: all EpisodeSummary fields valid (winner_team, bean_mult, finish_order, steps<512)");
    CHECK(dstats.all_shapes_valid, "stress: all RolloutData vector shapes consistent");
    CHECK(dstats.all_features_finite, "stress: all recorded trajectory features finite");
    CHECK(dstats.all_actions_valid, "stress: all recorded chosen_local_idx < length");
    CHECK(dstats.all_terminals_valid,
          "stress: all seat trajectories terminate with done==1 and exact reward_norm[seat]");
    CHECK(dstats.steps_seen > 0 && dstats.trajs_seen > 0,
          "stress: non-empty recorded trajectories collected");

    if (games >= 8) {
        CHECK(v4_batches > 0 && fable_batches > 0,
              "stress: both v4 and FableDan buckets exercised");
    }
    if (games >= 16) {
        bool all_slots_hit = true;
        for (int s = 0; s < NUM_MODEL_SLOTS; ++s) {
            if (slot_batches[static_cast<size_t>(s)] == 0) {
                all_slots_hit = false;
            }
        }
        CHECK(all_slots_hit, "stress: all 8 model slots (0..7) exercised concurrently");
    }
}

// ---------------------------------------------------------------------------
// Test 2: Capacity Splitting & Overflow Signal Test
// ---------------------------------------------------------------------------
void test_capacity_splitting_and_overflow(int threads) {
    std::printf("\n=== Test 2: Capacity Splitting & Overflow Signal (canary-guarded) ===\n");

    const int n_threads = std::max(1, std::min(threads, 4));

    // Sub-test 2A: Tiny v4_max_actions=4 & fable_max_unique=4 overflow + canary integrity + retry.
    {
        constexpr int NUM_GAMES = 16;
        constexpr int32_t TINY_CAP = 4;
        VectorizedEnvPool pool(NUM_GAMES, n_threads, 65536, 512);

        std::vector<EpisodeSpec> specs;
        specs.reserve(NUM_GAMES);
        for (int i = 0; i < NUM_GAMES; ++i) {
            specs.push_back(make_mixed_spec(i, static_cast<int64_t>(1000 + i), 0xABC000ULL + static_cast<uint64_t>(i)));
        }

        GuardedPollBuffers tiny_bufs(NUM_GAMES, TINY_CAP, NUM_GAMES, TINY_CAP);
        GuardedPollBuffers full_bufs(NUM_GAMES, 65536, NUM_GAMES, 65536);
        std::vector<int32_t> chosen(NUM_GAMES, 0);
        std::vector<float> logps(NUM_GAMES, 0.0f);

        uint64_t v4_overflows = 0;
        uint64_t fable_overflows = 0;
        uint64_t tiny_batches_ok = 0;
        bool tiny_guards_ok = true;
        bool full_guards_ok = true;
        bool overflow_contract_ok = true;
        bool cap_respected = true;

        pool.start_episodes(specs);

        while (true) {
            const PollOutputBuffers tiny_view = tiny_bufs.view();
            const PollResult res = pool.poll_next_bucket(tiny_view, 8, 500);
            if (!tiny_bufs.guards_intact()) {
                tiny_guards_ok = false;
            }
            if (res.all_done) {
                break;
            }
            if (res.overflow_required_n > 0) {
                if (res.batch_size != 0 || res.overflow_required_n <= TINY_CAP) {
                    overflow_contract_ok = false;
                }
                if (res.is_fabledan) {
                    ++fable_overflows;
                } else {
                    ++v4_overflows;
                }

                // Retry immediately with full canary-guarded buffer capacity.
                const PollOutputBuffers full_view = full_bufs.view();
                const PollResult full_res = pool.poll_next_bucket(full_view, 8, 500);
                if (!full_bufs.guards_intact()) {
                    full_guards_ok = false;
                }
                if (full_res.all_done) {
                    break;
                }
                if (full_res.overflow_required_n != 0 || full_res.batch_size <= 0) {
                    overflow_contract_ok = false;
                    break;
                }
                for (int32_t b = 0; b < full_res.batch_size; ++b) {
                    chosen[static_cast<size_t>(b)] = 0;
                    logps[static_cast<size_t>(b)] = 0.0f;
                }
                pool.submit_actions(full_res.env_ids.data(), chosen.data(), logps.data(), full_res.batch_size);
            } else {
                if (res.batch_size <= 0 || res.total_actions > TINY_CAP) {
                    cap_respected = false;
                    break;
                }
                ++tiny_batches_ok;
                for (int32_t b = 0; b < res.batch_size; ++b) {
                    chosen[static_cast<size_t>(b)] = 0;
                    logps[static_cast<size_t>(b)] = 0.0f;
                }
                pool.submit_actions(res.env_ids.data(), chosen.data(), logps.data(), res.batch_size);
            }
        }

        const PoolStats stats = pool.get_stats();
        const RolloutData data = pool.drain_completed_rollout();
        std::printf(
            "  Sub-test 2A: v4_overflows=%llu fable_overflows=%llu tiny_batches_ok=%llu total_overflow_signals=%llu\n",
            static_cast<unsigned long long>(v4_overflows),
            static_cast<unsigned long long>(fable_overflows),
            static_cast<unsigned long long>(tiny_batches_ok),
            static_cast<unsigned long long>(stats.total_overflow_signals)
        );

        CHECK(v4_overflows > 0, "overflow: v4 tiny buffer triggered overflow_required_n > 0");
        CHECK(fable_overflows > 0, "overflow: FableDan tiny buffer triggered overflow_required_n > 0");
        CHECK(stats.total_overflow_signals >= v4_overflows + fable_overflows,
              "overflow: PoolStats::total_overflow_signals accounted for all overflows");
        CHECK(overflow_contract_ok, "overflow: batch_size==0 & overflow_required_n>cap & retry succeeded");
        CHECK(cap_respected, "overflow: non-overflow tiny batches strictly respected total_actions <= 4");
        CHECK(tiny_guards_ok, "overflow: ZERO OOB writes in tiny canary-guarded buffers");
        CHECK(full_guards_ok, "overflow: ZERO OOB writes in full retry canary-guarded buffers");
        CHECK(data.summaries.size() == NUM_GAMES, "overflow: all 16 games completed cleanly after retry");
    }

    // Sub-test 2B: Medium capacity splitting (v4_max_actions = 300, fable_max_unique = 128).
    {
        constexpr int NUM_GAMES = 24;
        constexpr int32_t MID_V4_A = 300;
        constexpr int32_t MID_FB_U = 128;
        VectorizedEnvPool pool(NUM_GAMES, n_threads, 65536, 512);

        std::vector<EpisodeSpec> specs;
        specs.reserve(NUM_GAMES);
        for (int i = 0; i < NUM_GAMES; ++i) {
            specs.push_back(make_mixed_spec(i, static_cast<int64_t>(2000 + i), 0xDEF000ULL + static_cast<uint64_t>(i)));
        }

        GuardedPollBuffers mid_bufs(NUM_GAMES, MID_V4_A, NUM_GAMES, MID_FB_U);
        GuardedPollBuffers full_bufs(NUM_GAMES, 65536, NUM_GAMES, 65536);
        std::vector<int32_t> chosen(NUM_GAMES, 0);
        std::vector<float> logps(NUM_GAMES, 0.0f);

        bool guards_ok = true;
        bool cap_ok = true;
        uint64_t split_batches = 0;

        pool.start_episodes(specs);
        while (true) {
            const PollOutputBuffers mid_view = mid_bufs.view();
            const PollResult res = pool.poll_next_bucket(mid_view, NUM_GAMES, 500);
            if (!mid_bufs.guards_intact()) {
                guards_ok = false;
            }
            if (res.all_done) {
                break;
            }
            if (res.overflow_required_n > 0) {
                const PollOutputBuffers full_view = full_bufs.view();
                const PollResult full_res = pool.poll_next_bucket(full_view, NUM_GAMES, 500);
                if (!full_bufs.guards_intact()) {
                    guards_ok = false;
                }
                if (full_res.all_done) {
                    break;
                }
                if (full_res.batch_size <= 0) {
                    cap_ok = false;
                    break;
                }
                pool.submit_actions(full_res.env_ids.data(), chosen.data(), logps.data(), full_res.batch_size);
            } else {
                const int32_t limit = res.is_fabledan ? MID_FB_U : MID_V4_A;
                if (res.batch_size <= 0 || res.total_actions > limit) {
                    cap_ok = false;
                    break;
                }
                if (res.batch_size < NUM_GAMES) {
                    ++split_batches;
                }
                pool.submit_actions(res.env_ids.data(), chosen.data(), logps.data(), res.batch_size);
            }
        }

        const RolloutData data = pool.drain_completed_rollout();
        std::printf("  Sub-test 2B: split_batches=%llu completed=%zu\n",
                    static_cast<unsigned long long>(split_batches), data.summaries.size());
        CHECK(guards_ok, "capacity_split: all medium/full buffer canaries intact");
        CHECK(cap_ok, "capacity_split: every polled batch strictly <= medium action limit");
        CHECK(data.summaries.size() == NUM_GAMES, "capacity_split: all 24 games completed cleanly");
    }
}

// ---------------------------------------------------------------------------
// Test 3: Abrupt RAII Destructor Mid-Rollout Test
// ---------------------------------------------------------------------------
void test_abrupt_raii_destructor(int threads) {
    std::printf("\n=== Test 3: Abrupt RAII Destructor Mid-Rollout ===\n");
    const int n_threads = std::max(1, std::min(threads, 8));

    // Case A: Submit 64 games, poll 1 batch (leaving envs in WAITING_GPU + workers active), destroy immediately.
    bool polled_nonempty = false;
    const auto t0 = std::chrono::steady_clock::now();
    {
        VectorizedEnvPool pool(32, n_threads, 65536, 512);
        std::vector<EpisodeSpec> specs;
        specs.reserve(64);
        for (int i = 0; i < 64; ++i) {
            specs.push_back(make_mixed_spec(i, static_cast<int64_t>(3000 + i), 0x777000ULL + static_cast<uint64_t>(i)));
        }
        GuardedPollBuffers bufs(32, 65536, 32, 65536);

        pool.start_episodes(specs);
        const PollResult res = pool.poll_next_bucket(bufs.view(), 8, 5000);
        polled_nonempty = (!res.all_done && res.batch_size > 0);
        // Intentionally do NOT submit_actions and do NOT call close(): test ~VectorizedEnvPool().
    }

    // Case B: Submit 64 games and destroy pool immediately while workers are racing.
    {
        VectorizedEnvPool pool(32, n_threads, 65536, 512);
        std::vector<EpisodeSpec> specs;
        specs.reserve(64);
        for (int i = 0; i < 64; ++i) {
            specs.push_back(make_mixed_spec(i, static_cast<int64_t>(4000 + i), 0x888000ULL + static_cast<uint64_t>(i)));
        }
        pool.start_episodes(specs);
        // Immediate RAII destruction mid-flight.
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("  Abrupt RAII destructor cases A+B returned cleanly in %.2f ms\n", ms);

    CHECK(polled_nonempty, "raii_abort: polled non-empty batch leaving envs in WAITING_GPU");
    CHECK(ms < 10000.0, "raii_abort: RAII destructor exited promptly without deadlock/hang");
}

// ---------------------------------------------------------------------------
// Test 4: Determinism & seat_shift Symmetry Test
// ---------------------------------------------------------------------------
std::vector<EpisodeSummary> run_greedy_batch(
    const std::vector<uint64_t>& seeds,
    uint8_t seat_shift,
    int threads
) {
    const int n = static_cast<int>(seeds.size());
    VectorizedEnvPool pool(n, std::max(1, std::min(threads, 4)), 65536, 512);

    std::vector<EpisodeSpec> specs;
    specs.reserve(seeds.size());
    for (int i = 0; i < n; ++i) {
        EpisodeSpec spec{};
        spec.episode_id = static_cast<int64_t>(i + 1);
        spec.seed = seeds[static_cast<size_t>(i)];
        spec.level_opt = -1;
        spec.fp_opt = -1;
        spec.seat_shift = seat_shift;
        spec.partner_mode = 1;
        spec.regime_id = 2;
        spec.opponent_bucket = 2;
        spec.is_vaccine = 0;
        spec.record_seat_mask = 0;  // eval-style unrecorded run
        spec.pfsp_entry_idx = -1;
        for (int s = 0; s < 4; ++s) {
            spec.seat_slot_id[s] = SLOT_V4_CURRENT;
            spec.seat_temp[s] = 0.0f;
        }
        specs.push_back(spec);
    }

    GuardedPollBuffers bufs(n, 65536, n, 65536);
    std::vector<int32_t> chosen(static_cast<size_t>(n), 0);
    std::vector<float> logps(static_cast<size_t>(n), 0.0f);

    pool.start_episodes(specs);
    while (true) {
        const PollResult res = pool.poll_next_bucket(bufs.view(), n, 500);
        if (res.all_done) {
            break;
        }
        if (res.overflow_required_n > 0) {
            bufs.allocate(n, std::max(bufs.v4_max_actions * 2, res.overflow_required_n), n, 65536);
            continue;
        }
        if (res.batch_size > 0) {
            std::fill(chosen.begin(), chosen.begin() + res.batch_size, 0);
            std::fill(logps.begin(), logps.begin() + res.batch_size, 0.0f);
            pool.submit_actions(res.env_ids.data(), chosen.data(), logps.data(), res.batch_size);
        }
    }

    RolloutData data = pool.drain_completed_rollout();
    std::sort(
        data.summaries.begin(),
        data.summaries.end(),
        [](const EpisodeSummary& a, const EpisodeSummary& b) noexcept {
            return a.episode_id < b.episode_id;
        }
    );
    return data.summaries;
}

void test_determinism_and_seat_shift_symmetry(int threads) {
    std::printf("\n=== Test 4: Determinism & seat_shift Symmetry (16 seeds) ===\n");

    constexpr int N_SEEDS = 16;
    std::vector<uint64_t> seeds;
    seeds.reserve(N_SEEDS);
    for (int i = 0; i < N_SEEDS; ++i) {
        seeds.push_back(0x55AA001122334400ULL + static_cast<uint64_t>(i) * 977ULL);
    }

    const std::vector<EpisodeSummary> run0_a = run_greedy_batch(seeds, 0, threads);
    const std::vector<EpisodeSummary> run0_b = run_greedy_batch(seeds, 0, threads);
    const std::vector<EpisodeSummary> run2 = run_greedy_batch(seeds, 2, threads);
    const std::vector<EpisodeSummary> run1 = run_greedy_batch(seeds, 1, threads);

    CHECK(run0_a.size() == N_SEEDS && run0_b.size() == N_SEEDS &&
              run2.size() == N_SEEDS && run1.size() == N_SEEDS,
          "symmetry: all 4 greedy batches completed 16 seeds");

    bool det_exact = true;
    bool shift2_ok = true;
    bool shift1_ok = true;

    for (int i = 0; i < N_SEEDS; ++i) {
        const EpisodeSummary& a = run0_a[static_cast<size_t>(i)];
        const EpisodeSummary& b = run0_b[static_cast<size_t>(i)];
        const EpisodeSummary& s2 = run2[static_cast<size_t>(i)];
        const EpisodeSummary& s1 = run1[static_cast<size_t>(i)];

        // Exact multi-threaded determinism for shift=0 repeated run.
        if (a.steps != b.steps || a.level_idx != b.level_idx || a.first_player != b.first_player ||
            a.winner_team != b.winner_team || a.rank_inc != b.rank_inc) {
            det_exact = false;
        }
        for (int s = 0; s < 4; ++s) {
            if (a.finish_order[s] != b.finish_order[s] ||
                a.ranks_by_seat[s] != b.ranks_by_seat[s] ||
                a.bean_mult[s] != b.bean_mult[s] ||
                a.reward_norm[s] != b.reward_norm[s]) {
                det_exact = false;
            }
        }

        // seat_shift=2 symmetry: identical steps, same team wins, identical rank_inc, shifted bean_mult.
        if (s2.steps != a.steps ||
            s2.level_idx != a.level_idx ||
            s2.first_player != static_cast<uint8_t>((a.first_player + 2) % 4) ||
            s2.winner_team != a.winner_team ||
            s2.rank_inc != a.rank_inc) {
            shift2_ok = false;
        }
        for (int s = 0; s < 4; ++s) {
            const int shifted = (s + 2) % 4;
            if (s2.bean_mult[shifted] != a.bean_mult[s] ||
                std::fabs(s2.reward_norm[shifted] - a.reward_norm[s]) > 1e-6f) {
                shift2_ok = false;
            }
        }

        // seat_shift=1 symmetry: identical steps, flipped team wins, identical rank_inc, shifted bean_mult.
        if (s1.steps != a.steps ||
            s1.level_idx != a.level_idx ||
            s1.first_player != static_cast<uint8_t>((a.first_player + 1) % 4) ||
            s1.winner_team != static_cast<int8_t>(1 - a.winner_team) ||
            s1.rank_inc != a.rank_inc) {
            shift1_ok = false;
        }
        for (int s = 0; s < 4; ++s) {
            const int shifted = (s + 1) % 4;
            if (s1.bean_mult[shifted] != a.bean_mult[s] ||
                std::fabs(s1.reward_norm[shifted] - a.reward_norm[s]) > 1e-6f) {
                shift1_ok = false;
            }
        }
    }

    CHECK(det_exact, "determinism: repeated multi-thread shift=0 runs are 100% identical");
    CHECK(shift2_ok, "symmetry: shift=0 vs shift=2 match steps, winner_team, rank_inc, shifted bean_mult");
    CHECK(shift1_ok, "symmetry: shift=0 vs shift=1 match steps, flipped winner_team, rank_inc, shifted bean_mult");
}

}  // namespace

int main(int argc, char** argv) {
    int games = 5000;
    int threads = 8;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--games") == 0 && i + 1 < argc) {
            games = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: %s [--games N] [--threads T]\n", argv[0]);
            return 0;
        }
    }

    if (games < 1) {
        games = 1;
    }
    if (threads < 1) {
        threads = 1;
    }

    try {
        test_high_concurrency_stress(games, threads);
        test_capacity_splitting_and_overflow(threads);
        test_abrupt_raii_destructor(threads);
        test_determinism_and_seat_shift_symmetry(threads);
    } catch (const std::exception& ex) {
        std::printf("[FATAL] Unhandled std::exception: %s\n", ex.what());
        return 1;
    }

    std::printf("\nSummary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
