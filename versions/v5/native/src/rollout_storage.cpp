// Thread-safe Schema v3 rollout trajectory storage and C++20 offline BC CSR game extractor
// matching DanKS_v5/training/bc_dataset.py (with `step_hist_len` uint16 array).

#include "danks_v5/rollout_storage.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "danks_v5/feature_encoder.hpp"
#include "danks_v5/move_gen.hpp"

namespace danks_v5 {

namespace {

template <typename T>
inline void append_pod_vec(std::vector<T>& dst, const std::vector<T>& src) {
    if (src.empty()) {
        return;
    }
    const size_t old_sz = dst.size();
    dst.resize(old_sz + src.size());
    std::memcpy(dst.data() + old_sz, src.data(), src.size() * sizeof(T));
}

}  // namespace

// ---------------------------------------------------------------------------
// SeatTrajectoryBuffer
// ---------------------------------------------------------------------------

SeatTrajectoryBuffer::SeatTrajectoryBuffer() {
    constexpr size_t INIT_STEPS = 4u;
    constexpr size_t INIT_ACTIONS = 32u;

    flat_actions.reserve(INIT_ACTIONS * static_cast<size_t>(ACTION_DIM));
    lengths.reserve(INIT_STEPS);
    state_feats.reserve(INIT_STEPS * static_cast<size_t>(STATE_DIM));
    history.reserve(INIT_STEPS * static_cast<size_t>(HISTORY_LEN * HISTORY_DIM));
    full_state.reserve(INIT_STEPS * static_cast<size_t>(FULL_STATE_DIM));
    chosen_local_idx.reserve(INIT_STEPS);
    old_logp.reserve(INIT_STEPS);
    reward.reserve(INIT_STEPS);
    done.reserve(INIT_STEPS);
    belief_dist.reserve(INIT_STEPS * static_cast<size_t>(BELIEF_SEATS * BELIEF_CATS));
    belief_mask.reserve(INIT_STEPS * static_cast<size_t>(BELIEF_CATS));
    belief_bombs.reserve(INIT_STEPS * static_cast<size_t>(BELIEF_BOMB_DIM));
    step_idx.reserve(INIT_STEPS);
}

void SeatTrajectoryBuffer::clear() noexcept {
    flat_actions.clear();
    lengths.clear();
    state_feats.clear();
    history.clear();
    full_state.clear();
    chosen_local_idx.clear();
    old_logp.clear();
    reward.clear();
    done.clear();
    belief_dist.clear();
    belief_mask.clear();
    belief_bombs.clear();
    step_idx.clear();
    has_shared_partner = false;
    partner_state.clear();
    partner_belief_gt.clear();
    action_synergy.clear();
    decision_steps = 0;
}

void SeatTrajectoryBuffer::append_from_table(
    const FastTable& table,
    uint8_t seat,
    uint8_t partner_mode,
    int64_t chosen_idx,
    float logp,
    float** out_state_ptr,
    float** out_hist_ptr,
    float** out_actions_ptr,
    bool record_shared_partner,
    float** out_partner_state_ptr,
    float** out_partner_belief_ptr,
    float** out_action_synergy_ptr
) {
    const int n_act = table.legal_actions.size();
    if (n_act <= 0) {
        throw std::runtime_error("SeatTrajectoryBuffer::append_from_table: empty legal_actions");
    }

    if (lengths.empty()) {
        constexpr size_t EP_STEPS = 64u;
        constexpr size_t EP_ACTIONS = 1536u;
        if (lengths.capacity() < EP_STEPS) {
            lengths.reserve(EP_STEPS);
            state_feats.reserve(EP_STEPS * static_cast<size_t>(STATE_DIM));
            history.reserve(EP_STEPS * static_cast<size_t>(HISTORY_LEN * HISTORY_DIM));
            full_state.reserve(EP_STEPS * static_cast<size_t>(FULL_STATE_DIM));
            chosen_local_idx.reserve(EP_STEPS);
            old_logp.reserve(EP_STEPS);
            reward.reserve(EP_STEPS);
            done.reserve(EP_STEPS);
            belief_dist.reserve(EP_STEPS * static_cast<size_t>(BELIEF_SEATS * BELIEF_CATS));
            belief_mask.reserve(EP_STEPS * static_cast<size_t>(BELIEF_CATS));
            belief_bombs.reserve(EP_STEPS * static_cast<size_t>(BELIEF_BOMB_DIM));
            step_idx.reserve(EP_STEPS);
        }
        if (flat_actions.capacity() < EP_ACTIONS * static_cast<size_t>(ACTION_DIM)) {
            flat_actions.reserve(EP_ACTIONS * static_cast<size_t>(ACTION_DIM));
        }
        if (record_shared_partner) {
            if (partner_state.capacity() < EP_STEPS * static_cast<size_t>(PARTNER_STATE_DIM)) {
                partner_state.reserve(EP_STEPS * static_cast<size_t>(PARTNER_STATE_DIM));
                partner_belief_gt.reserve(EP_STEPS * static_cast<size_t>(PARTNER_BELIEF_GT_DIM));
            }
            if (action_synergy.capacity() < EP_ACTIONS * static_cast<size_t>(PARTNER_SYNERGY_DIM)) {
                action_synergy.reserve(EP_ACTIONS * static_cast<size_t>(PARTNER_SYNERGY_DIM));
            }
        }
    }

    const size_t act_off = flat_actions.size();
    const size_t st_off = state_feats.size();
    const size_t hist_off = history.size();
    const size_t full_off = full_state.size();
    const size_t bd_off = belief_dist.size();
    const size_t bm_off = belief_mask.size();
    const size_t bb_off = belief_bombs.size();

    flat_actions.resize(act_off + static_cast<size_t>(n_act) * static_cast<size_t>(ACTION_DIM));
    state_feats.resize(st_off + static_cast<size_t>(STATE_DIM));
    history.resize(hist_off + static_cast<size_t>(HISTORY_LEN * HISTORY_DIM));
    full_state.resize(full_off + static_cast<size_t>(FULL_STATE_DIM));
    belief_dist.resize(bd_off + static_cast<size_t>(BELIEF_SEATS * BELIEF_CATS));
    belief_mask.resize(bm_off + static_cast<size_t>(BELIEF_CATS));
    belief_bombs.resize(bb_off + static_cast<size_t>(BELIEF_BOMB_DIM));

    float* const state_ptr = state_feats.data() + st_off;
    float* const hist_ptr = history.data() + hist_off;
    float* const act_ptr = flat_actions.data() + act_off;
    float* const full_ptr = full_state.data() + full_off;
    float* const bd_ptr = belief_dist.data() + bd_off;
    float* const bm_ptr = belief_mask.data() + bm_off;
    float* const bb_ptr = belief_bombs.data() + bb_off;

    encode_public_state(table, seat, state_ptr, hist_ptr);
    encode_actions_batch(table, seat, act_ptr);
    encode_privileged_full_state(table, seat, partner_mode, state_ptr, full_ptr);
    encode_belief_targets(table, seat, bd_ptr, bm_ptr, bb_ptr);

    float* ps_ptr = nullptr;
    float* pb_ptr = nullptr;
    float* syn_ptr = nullptr;
    if (record_shared_partner) {
        has_shared_partner = true;
        const size_t ps_off = partner_state.size();
        const size_t pb_off = partner_belief_gt.size();
        const size_t syn_off = action_synergy.size();
        partner_state.resize(ps_off + static_cast<size_t>(PARTNER_STATE_DIM));
        partner_belief_gt.resize(pb_off + static_cast<size_t>(PARTNER_BELIEF_GT_DIM));
        action_synergy.resize(syn_off + static_cast<size_t>(n_act) * static_cast<size_t>(PARTNER_SYNERGY_DIM));
        ps_ptr = partner_state.data() + ps_off;
        pb_ptr = partner_belief_gt.data() + pb_off;
        syn_ptr = action_synergy.data() + syn_off;
        encode_shared_partner_features(table, seat, ps_ptr, pb_ptr, syn_ptr);
    }

    lengths.push_back(static_cast<int64_t>(n_act));
    chosen_local_idx.push_back(chosen_idx);
    old_logp.push_back(logp);
    reward.push_back(0.0f);
    done.push_back(0u);
    step_idx.push_back(static_cast<int32_t>(table.step_count));

    if (n_act > 1) {
        ++decision_steps;
    }

    if (out_state_ptr != nullptr) {
        *out_state_ptr = state_ptr;
    }
    if (out_hist_ptr != nullptr) {
        *out_hist_ptr = hist_ptr;
    }
    if (out_actions_ptr != nullptr) {
        *out_actions_ptr = act_ptr;
    }
    if (out_partner_state_ptr != nullptr) {
        *out_partner_state_ptr = ps_ptr;
    }
    if (out_partner_belief_ptr != nullptr) {
        *out_partner_belief_ptr = pb_ptr;
    }
    if (out_action_synergy_ptr != nullptr) {
        *out_action_synergy_ptr = syn_ptr;
    }
}

void SeatTrajectoryBuffer::patch_last_action(int64_t chosen_idx, float logp) {
    if (lengths.empty()) {
        throw std::runtime_error("SeatTrajectoryBuffer::patch_last_action: empty trajectory");
    }
    const int64_t last_n = lengths.back();
    if (chosen_idx < 0 || chosen_idx >= last_n) {
        throw std::runtime_error("SeatTrajectoryBuffer::patch_last_action: chosen_idx out of range");
    }
    chosen_local_idx.back() = chosen_idx;
    old_logp.back() = logp;
}

void SeatTrajectoryBuffer::backfill_terminal(float final_reward) noexcept {
    if (!lengths.empty()) {
        reward.back() = final_reward;
        done.back() = 1u;
    }
}

// ---------------------------------------------------------------------------
// RolloutData & RolloutStorage
// ---------------------------------------------------------------------------

void RolloutData::clear() noexcept {
    flat_actions.clear();
    lengths.clear();
    state_feats.clear();
    history.clear();
    full_state.clear();
    partner_mode.clear();
    regime_id.clear();
    opponent_bucket.clear();
    episode_id.clear();
    seat_id.clear();
    chosen_local_idx.clear();
    old_logp.clear();
    reward.clear();
    done.clear();
    belief_dist.clear();
    belief_mask.clear();
    belief_bombs.clear();
    step_idx.clear();
    partner_state.clear();
    partner_belief_gt.clear();
    action_synergy.clear();
    summaries.clear();
}

void RolloutStorage::commit_episode(
    const EpisodeSummary& summary,
    const SeatTrajectoryBuffer seat_trajs[4]
) {
    std::lock_guard<std::mutex> lock(mu_);
    data_.summaries.push_back(summary);

    const int64_t pm = static_cast<int64_t>(summary.partner_mode);
    const int64_t reg = static_cast<int64_t>(summary.regime_id);
    const int64_t opp = static_cast<int64_t>(summary.opponent_bucket);
    const int64_t ep_id = summary.episode_id;

    for (int s = 0; s < 4; ++s) {
        const SeatTrajectoryBuffer& traj = seat_trajs[s];
        if (traj.empty()) {
            continue;
        }
        const size_t prev_steps = data_.lengths.size();
        const size_t prev_actions = data_.flat_actions.size() / static_cast<size_t>(ACTION_DIM);
        const size_t n_steps = traj.lengths.size();
        const size_t n_actions = traj.flat_actions.size() / static_cast<size_t>(ACTION_DIM);

        append_pod_vec(data_.flat_actions, traj.flat_actions);
        append_pod_vec(data_.lengths, traj.lengths);
        append_pod_vec(data_.state_feats, traj.state_feats);
        append_pod_vec(data_.history, traj.history);
        append_pod_vec(data_.full_state, traj.full_state);

        data_.partner_mode.insert(data_.partner_mode.end(), n_steps, pm);
        data_.regime_id.insert(data_.regime_id.end(), n_steps, reg);
        data_.opponent_bucket.insert(data_.opponent_bucket.end(), n_steps, opp);
        data_.episode_id.insert(data_.episode_id.end(), n_steps, ep_id);
        data_.seat_id.insert(data_.seat_id.end(), n_steps, static_cast<int64_t>(s));

        append_pod_vec(data_.chosen_local_idx, traj.chosen_local_idx);
        append_pod_vec(data_.old_logp, traj.old_logp);
        append_pod_vec(data_.reward, traj.reward);
        append_pod_vec(data_.done, traj.done);
        append_pod_vec(data_.belief_dist, traj.belief_dist);
        append_pod_vec(data_.belief_mask, traj.belief_mask);
        append_pod_vec(data_.belief_bombs, traj.belief_bombs);
        append_pod_vec(data_.step_idx, traj.step_idx);

        if (traj.has_shared_partner) {
            if (data_.partner_state.empty() && prev_steps > 0) {
                data_.partner_state.assign(prev_steps * static_cast<size_t>(PARTNER_STATE_DIM), 0.0f);
                data_.partner_belief_gt.assign(prev_steps * static_cast<size_t>(PARTNER_BELIEF_GT_DIM), 0.0f);
                data_.action_synergy.assign(prev_actions * static_cast<size_t>(PARTNER_SYNERGY_DIM), 0.0f);
            }
            append_pod_vec(data_.partner_state, traj.partner_state);
            append_pod_vec(data_.partner_belief_gt, traj.partner_belief_gt);
            append_pod_vec(data_.action_synergy, traj.action_synergy);
        } else if (!data_.partner_state.empty()) {
            data_.partner_state.insert(
                data_.partner_state.end(), n_steps * static_cast<size_t>(PARTNER_STATE_DIM), 0.0f
            );
            data_.partner_belief_gt.insert(
                data_.partner_belief_gt.end(), n_steps * static_cast<size_t>(PARTNER_BELIEF_GT_DIM), 0.0f
            );
            data_.action_synergy.insert(
                data_.action_synergy.end(), n_actions * static_cast<size_t>(PARTNER_SYNERGY_DIM), 0.0f
            );
        }
    }
}

RolloutData RolloutStorage::drain() {
    std::lock_guard<std::mutex> lock(mu_);
    RolloutData out = std::move(data_);
    data_ = RolloutData{};
    return out;
}

void RolloutStorage::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    data_.clear();
}

size_t RolloutStorage::completed_episodes() const {
    std::lock_guard<std::mutex> lock(mu_);
    return data_.summaries.size();
}

// ---------------------------------------------------------------------------
// Offline BC CSR Game Extractor (Schema v3 + step_hist_len uint16)
// ---------------------------------------------------------------------------

BCGameResult extract_bc_game(
    uint8_t lvl_idx,
    const uint8_t initial_hands[4][27],
    const float reward_norm[4],
    uint8_t kept_seat_mask,
    uint8_t domain_id_val,
    const BCActionInput* actions,
    int num_actions
) {
    if (lvl_idx >= NUM_LEVELS) {
        throw std::invalid_argument("extract_bc_game: lvl_idx out of range [0, 12]");
    }
    if (num_actions < 0 || (num_actions > 0 && actions == nullptr)) {
        throw std::invalid_argument("extract_bc_game: invalid actions pointer or count");
    }

    HandState hands[4]{};
    for (int s = 0; s < 4; ++s) {
        hands[s].clear();
        for (int k = 0; k < 27; ++k) {
            const uint8_t c = initial_hands[s][k];
            if (c >= CARD_DIM) {
                throw std::invalid_argument("extract_bc_game: initial card id out of range [0, 53]");
            }
            ++hands[s].cnt[c];
        }
        hands[s].rebuild_from_counts(lvl_idx);
    }

    uint8_t played_by_abs[4][CARD_DIM]{};
    int32_t rem_counts[4] = {27, 27, 27, 27};
    int8_t first_finisher_abs = -1;
    std::vector<CompactHistoryEvent> history_events;
    history_events.reserve(static_cast<size_t>(num_actions));
    FastTablePersistentStats stats{};

    bool has_last_play = false;
    uint8_t last_kind = KIND_PASS_IDX;
    uint8_t last_rank = PASS_RANK_IDX;
    uint8_t last_size = 0;
    uint8_t last_cards_54[CARD_DIM]{};
    int8_t last_player_abs = -1;

    ActionList legal_actions;
    const uint8_t w_idx = wild_card_idx(lvl_idx);

    BCGameResult res{};
    if (kept_seat_mask != 0 && num_actions > 0) {
        const size_t est_steps = static_cast<size_t>(num_actions);
        res.lengths.reserve(est_steps);
        res.target_local_idx.reserve(est_steps);
        res.returns.reserve(est_steps);
        res.decision_mask.reserve(est_steps);
        res.is_pass_target.reserve(est_steps);
        res.is_free_lead.reserve(est_steps);
        res.step_hist_len.reserve(est_steps);
        res.domain_id.reserve(est_steps);
    }

    for (int i = 0; i < num_actions; ++i) {
        const BCActionInput& act = actions[i];
        ++res.turns_seen;

        const uint8_t p = act.player;
        if (p >= 4) {
            throw std::invalid_argument("extract_bc_game: player index out of range [0, 3]");
        }

        const bool is_free_lead = (act.free_lead_before != 0);
        if (is_free_lead) {
            has_last_play = false;
            last_kind = KIND_PASS_IDX;
            last_rank = PASS_RANK_IDX;
            last_size = 0;
            std::memset(last_cards_54, 0, sizeof(last_cards_54));
            last_player_abs = -1;
        }

        const bool act_is_pass = (act.is_pass != 0) || (act.kind == KIND_PASS_IDX);
        if (!act_is_pass) {
            if (act.n_cards > 10) {
                throw std::invalid_argument("extract_bc_game: action n_cards exceeds 10");
            }
            for (uint8_t k = 0; k < act.n_cards; ++k) {
                if (act.cards[k] >= CARD_DIM) {
                    throw std::invalid_argument("extract_bc_game: action card id out of range [0, 53]");
                }
            }
        }

        if ((kept_seat_mask & static_cast<uint8_t>(1u << p)) != 0u) {
            const bool eff_free_lead = is_free_lead || !has_last_play;
            generate_canonical_actions(
                hands[p],
                lvl_idx,
                eff_free_lead,
                eff_free_lead ? static_cast<uint8_t>(KIND_PASS_IDX) : last_kind,
                eff_free_lead ? static_cast<uint8_t>(PASS_RANK_IDX) : last_rank,
                eff_free_lead ? static_cast<uint8_t>(0) : last_size,
                legal_actions
            );
            const int n_actions = legal_actions.size();
            if (n_actions < 1) {
                throw std::runtime_error("extract_bc_game: generate_canonical_actions produced 0 legal actions");
            }

            CanonKey target_key{0ULL, 0ULL};
            if (!act_is_pass) {
                const uint64_t prot_mask = compute_protected_mask(hands[p], lvl_idx);
                target_key = pack_canon_key(act.kind, act.rank, act.cards, act.n_cards, w_idx, prot_mask);
            }

            const auto it = std::lower_bound(
                legal_actions.items.begin(),
                legal_actions.items.end(),
                target_key,
                [](const CompactAction& a, const CanonKey& key) noexcept {
                    return a.canon_key < key;
                }
            );

            if (it == legal_actions.items.end() || it->canon_key != target_key) {
                ++res.canonical_miss_count;
            } else {
                const int64_t target_idx = static_cast<int64_t>(it - legal_actions.items.begin());

                int32_t pub_counts_rel[4];
                uint8_t played_rel[4][CARD_DIM];
                for (int rel = 0; rel < 4; ++rel) {
                    const int abs_s = (static_cast<int>(p) + rel) & 3;
                    pub_counts_rel[rel] = rem_counts[abs_s];
                    std::memcpy(played_rel[rel], played_by_abs[abs_s], CARD_DIM);
                }

                const int8_t last_player_rel =
                    (eff_free_lead || last_player_abs < 0)
                        ? static_cast<int8_t>(-1)
                        : static_cast<int8_t>((static_cast<int>(last_player_abs) + 4 - static_cast<int>(p)) & 3);
                const int8_t first_finisher_rel =
                    (first_finisher_abs < 0)
                        ? static_cast<int8_t>(-1)
                        : static_cast<int8_t>((static_cast<int>(first_finisher_abs) + 4 - static_cast<int>(p)) & 3);

                const int total_hist = static_cast<int>(history_events.size());
                const CompactHistoryEvent* hist_ptr =
                    (total_hist > 0) ? history_events.data() : nullptr;

                const size_t st_off = res.state_feats.size();
                res.state_feats.resize(st_off + static_cast<size_t>(STATE_DIM));
                const size_t h_off = res.history.size();
                res.history.resize(h_off + static_cast<size_t>(HISTORY_LEN * HISTORY_DIM));

                encode_public_state_raw(
                    p,
                    lvl_idx,
                    hands[p].cnt,
                    pub_counts_rel,
                    played_rel,
                    eff_free_lead,
                    eff_free_lead ? static_cast<uint8_t>(KIND_PASS_IDX) : last_kind,
                    eff_free_lead ? static_cast<uint8_t>(PASS_RANK_IDX) : last_rank,
                    eff_free_lead ? static_cast<uint8_t>(0) : last_size,
                    eff_free_lead ? nullptr : last_cards_54,
                    last_player_rel,
                    hist_ptr,
                    total_hist,
                    res.state_feats.data() + st_off,
                    res.history.data() + h_off,
                    first_finisher_rel,
                    &stats
                );

                const size_t act_off = res.flat_actions.size();
                res.flat_actions.resize(act_off + static_cast<size_t>(n_actions) * static_cast<size_t>(ACTION_DIM));
                encode_actions_raw(
                    hands[p],
                    lvl_idx,
                    legal_actions.items.data(),
                    n_actions,
                    pub_counts_rel,
                    eff_free_lead,
                    eff_free_lead ? static_cast<uint8_t>(KIND_PASS_IDX) : last_kind,
                    res.flat_actions.data() + act_off,
                    last_player_rel
                );

                uint8_t all_4_hands_cw[4][CARD_DIM];
                for (int s = 0; s < 4; ++s) {
                    std::memcpy(all_4_hands_cw[s], hands[s].cnt, CARD_DIM);
                }

                const size_t bd_off = res.belief_dist.size();
                res.belief_dist.resize(bd_off + static_cast<size_t>(BELIEF_SEATS * BELIEF_CATS));
                float b_mask_f[BELIEF_CATS]{};
                float b_bombs_f[BELIEF_BOMB_DIM]{};
                encode_belief_targets_raw(
                    p,
                    lvl_idx,
                    all_4_hands_cw,
                    res.belief_dist.data() + bd_off,
                    b_mask_f,
                    b_bombs_f
                );

                const size_t bm_off = res.belief_mask.size();
                res.belief_mask.resize(bm_off + static_cast<size_t>(BELIEF_CATS));
                for (int k = 0; k < BELIEF_CATS; ++k) {
                    res.belief_mask[bm_off + static_cast<size_t>(k)] = (b_mask_f[k] > 0.5f) ? 1u : 0u;
                }

                const size_t bb_off = res.belief_bombs.size();
                res.belief_bombs.resize(bb_off + static_cast<size_t>(BELIEF_BOMB_DIM));
                for (int k = 0; k < BELIEF_BOMB_DIM; ++k) {
                    res.belief_bombs[bb_off + static_cast<size_t>(k)] = (b_bombs_f[k] > 0.5f) ? 1u : 0u;
                }

                res.lengths.push_back(static_cast<int64_t>(n_actions));
                res.target_local_idx.push_back(target_idx);
                res.returns.push_back(reward_norm[p]);
                res.decision_mask.push_back((n_actions > 1) ? 1u : 0u);
                res.is_pass_target.push_back(act_is_pass ? 1u : 0u);
                res.is_free_lead.push_back(is_free_lead ? 1u : 0u);
                res.step_hist_len.push_back(
                    static_cast<uint16_t>(total_hist > 65535 ? 65535 : total_hist)
                );
                res.domain_id.push_back(domain_id_val);
                ++res.num_steps;
            }
        }

        // Always advance full game state (even for filtered-out seats or canonical misses).
        if (act_is_pass) {
            const int32_t rc = rem_counts[p];
            const uint8_t t_flags = stats.record_event(p, KIND_PASS_IDX, 0, false);
            CompactHistoryEvent ev{};
            ev.abs_seat = p;
            ev.kind = KIND_PASS_IDX;
            ev.rank = PASS_RANK_IDX;
            ev.size = 0;
            ev.is_free_lead = 0;
            ev.wilds_used = 0;
            ev.remaining_after = static_cast<uint8_t>(rc < 0 ? 0 : (rc > 27 ? 27 : rc));
            ev.spent_ctrl_cards = 0;
            ev.tactical_flags = t_flags;
            ev.n_cards = 0;
            history_events.push_back(ev);
        } else {
            hands[p].remove_cards(act.cards, act.n_cards, lvl_idx);
            std::memset(last_cards_54, 0, sizeof(last_cards_54));
            uint8_t act_wilds = 0;
            uint8_t act_spent_ctrl = 0;
            for (uint8_t k = 0; k < act.n_cards; ++k) {
                const uint8_t c = act.cards[k];
                ++played_by_abs[p][c];
                ++last_cards_54[c];
                if (c == w_idx) {
                    ++act_wilds;
                }
                if (c == BJ_CARD_IDX || c == RJ_CARD_IDX || (c < 52 && (c % NUM_LEVELS) == lvl_idx)) {
                    ++act_spent_ctrl;
                }
            }
            rem_counts[p] -= static_cast<int32_t>(act.n_cards);
            if (rem_counts[p] == 0 && first_finisher_abs < 0) {
                first_finisher_abs = static_cast<int8_t>(p);
            }
            const int32_t rc = rem_counts[p];
            has_last_play = true;
            last_kind = act.kind;
            last_rank = act.rank;
            last_size = act.n_cards;
            last_player_abs = static_cast<int8_t>(p);

            const uint8_t t_flags = stats.record_event(p, act.kind, act.n_cards, is_free_lead);
            CompactHistoryEvent ev{};
            ev.abs_seat = p;
            ev.kind = act.kind;
            ev.rank = act.rank;
            ev.size = act.n_cards;
            ev.is_free_lead = is_free_lead ? 1u : 0u;
            ev.wilds_used = act_wilds;
            ev.remaining_after = static_cast<uint8_t>(rc < 0 ? 0 : (rc > 27 ? 27 : rc));
            ev.spent_ctrl_cards = act_spent_ctrl;
            ev.tactical_flags = t_flags;
            ev.n_cards = act.n_cards;
            for (uint8_t k = 0; k < act.n_cards; ++k) {
                ev.cards[k] = act.cards[k];
            }
            history_events.push_back(ev);
        }
    }

    return res;
}

}  // namespace danks_v5
