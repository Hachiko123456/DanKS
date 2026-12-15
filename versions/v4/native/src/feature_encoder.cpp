// Zero-heap in-place C++20 feature encoders for DanKS v4.
// Exact numerical parity (< 1e-6) with DanKS_v4/core/features.py.
#include "danks_v4/feature_encoder.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace danks_v4 {

namespace {

inline int rel_seat_from_abs(uint8_t abs_seat, uint8_t my_seat) noexcept {
    return static_cast<int>((static_cast<unsigned>(abs_seat) + 4u - (static_cast<unsigned>(my_seat) & 3u)) & 3u);
}

inline int abs_seat_from_rel(uint8_t my_seat, int rel_offset) noexcept {
    return static_cast<int>((static_cast<unsigned>(my_seat) + static_cast<unsigned>(rel_offset)) & 3u);
}

inline void write_privileged_seat_stats(
    const uint8_t nat_rank_cnt[NUM_LEVELS],
    const uint16_t suit_mask[4],
    uint8_t wilds,
    uint8_t bj,
    uint8_t rj,
    int total,
    float* out_stats_9
) noexcept {
    int nat4 = 0;
    int nat5p = 0;
    for (int r = 0; r < NUM_LEVELS; ++r) {
        const uint8_t rc = nat_rank_cnt[r];
        if (rc == 4) {
            ++nat4;
        } else if (rc >= 5) {
            ++nat5p;
        }
    }

    const int w = static_cast<int>(wilds);
    int feasible_sf = 0;
    int natural_sf = 0;
    for (int s = 0; s < 4; ++s) {
        const uint16_t sm = suit_mask[s];
        for (int win = 0; win < 10; ++win) {
            const int pc = std::popcount(static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[win]));
            if (pc + w >= 5) {
                ++feasible_sf;
                if (pc >= 5) {
                    ++natural_sf;
                }
            }
        }
    }

    out_stats_9[0] = static_cast<float>(nat4) * 0.25f;
    out_stats_9[1] = static_cast<float>(nat5p) * 0.25f;
    out_stats_9[2] = (bj == 2 && rj == 2) ? 1.0f : 0.0f;
    out_stats_9[3] = static_cast<float>(feasible_sf) / 10.0f;
    out_stats_9[4] = static_cast<float>(natural_sf) * 0.25f;
    out_stats_9[5] = static_cast<float>(w) * 0.5f;
    out_stats_9[6] = static_cast<float>(bj) * 0.5f;
    out_stats_9[7] = static_cast<float>(rj) * 0.5f;
    out_stats_9[8] = static_cast<float>(total) / 27.0f;
}

inline void write_belief_normalized(
    const int counts[BELIEF_SEATS][BELIEF_CATS],
    const int unseen_total[BELIEF_CATS],
    float* out_dist_3x16,
    float* out_mask_16
) noexcept {
    for (int cat = 0; cat < BELIEF_CATS; ++cat) {
        const int tot = unseen_total[cat];
        if (tot > 0) {
            out_mask_16[cat] = 1.0f;
            const float denom = static_cast<float>(tot);
            out_dist_3x16[0 * BELIEF_CATS + cat] = static_cast<float>(counts[0][cat]) / denom;
            out_dist_3x16[1 * BELIEF_CATS + cat] = static_cast<float>(counts[1][cat]) / denom;
            out_dist_3x16[2 * BELIEF_CATS + cat] = static_cast<float>(counts[2][cat]) / denom;
        } else {
            out_mask_16[cat] = 0.0f;
            out_dist_3x16[0 * BELIEF_CATS + cat] = 0.0f;
            out_dist_3x16[1 * BELIEF_CATS + cat] = 0.0f;
            out_dist_3x16[2 * BELIEF_CATS + cat] = 0.0f;
        }
    }
}

inline int clamp_hand_cnt(int v) noexcept {
    return (v < 0) ? 0 : ((v > 27) ? 27 : v);
}

inline float compute_monotonic_beat_key(
    uint8_t kind,
    int card_count,
    uint8_t raw_rank,
    uint8_t lvl_rank,
    float norm_strength
) noexcept {
    if (kind == KIND_PASS_IDX) {
        return 0.0f;
    }
    if (!IS_BOMB_KIND_LUT[kind]) {
        return 0.05f + 0.35f * norm_strength;
    }
    if (kind == KIND_FOUR_KINGS_IDX) {
        return 1.0f;
    }
    if (kind == KIND_STRAIGHT_FLUSH_IDX) {
        return 0.66f + 0.08f * (static_cast<float>(raw_rank) / 14.0f);
    }
    const float lr = static_cast<float>(lvl_rank) / 14.0f;
    if (card_count <= 4) {
        return 0.45f + 0.08f * lr;
    }
    if (card_count == 5) {
        return 0.55f + 0.08f * lr;
    }
    if (card_count == 6) {
        return 0.76f + 0.06f * lr;
    }
    if (card_count == 7) {
        return 0.83f + 0.05f * lr;
    }
    return 0.90f + 0.05f * lr;
}

}  // namespace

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
    int8_t last_player_rel,
    const CompactHistoryEvent* history_events,
    int num_history_events,
    float* out_state,
    float* out_hist,
    int8_t first_finisher_rel,
    const FastTablePersistentStats* precomputed_stats
) noexcept {
    std::memset(out_state, 0, static_cast<size_t>(STATE_DIM) * sizeof(float));
    std::memset(out_hist, 0, static_cast<size_t>(HISTORY_LEN * HISTORY_DIM) * sizeof(float));

    const uint8_t* perm = LEVEL_PERMS[lvl_idx];
    const uint8_t w_idx = wild_card_idx(lvl_idx);

    int total_played_sum = 0;
    int hand_size = 0;

    for (int c = 0; c < CARD_DIM; ++c) {
        const int h_cnt = static_cast<int>(my_hand_54[c]);
        hand_size += h_cnt;
        out_state[STATE_OFFSET_MY_HAND_NAT + c] = static_cast<float>(h_cnt) * 0.5f;

        const int p0 = static_cast<int>(played_rel_4x54[0][c]);
        const int p1 = static_cast<int>(played_rel_4x54[1][c]);
        const int p2 = static_cast<int>(played_rel_4x54[2][c]);
        const int p3 = static_cast<int>(played_rel_4x54[3][c]);
        const int tp = p0 + p1 + p2 + p3;
        total_played_sum += tp;

        int unseen = 2 - h_cnt - tp;
        if (unseen < 0) {
            unseen = 0;
        } else if (unseen > 2) {
            unseen = 2;
        }
        out_state[STATE_OFFSET_UNSEEN_NAT + c] = static_cast<float>(unseen) * 0.5f;
        out_state[STATE_OFFSET_PLAYED_OTHERS + c] = static_cast<float>(p1) * 0.5f;
        out_state[STATE_OFFSET_PLAYED_OTHERS + CARD_DIM + c] = static_cast<float>(p2) * 0.5f;
        out_state[STATE_OFFSET_PLAYED_OTHERS + 2 * CARD_DIM + c] = static_cast<float>(p3) * 0.5f;
    }

    for (int j = 0; j < CARD_DIM; ++j) {
        const uint8_t src = perm[j];
        out_state[STATE_OFFSET_MY_HAND_LVL + j] = out_state[STATE_OFFSET_MY_HAND_NAT + src];
        out_state[STATE_OFFSET_UNSEEN_LVL + j] = out_state[STATE_OFFSET_UNSEEN_NAT + src];
    }

    const bool effective_free_lead = is_free_lead || (trick_kind == KIND_PASS_IDX) || (trick_size == 0);
    if (effective_free_lead) {
        out_state[STATE_OFFSET_CURRENT_KIND + KIND_PASS_IDX] = 1.0f;
        out_state[STATE_OFFSET_CURRENT_RANK + PASS_RANK_IDX] = 1.0f;
        out_state[STATE_COL_CURRENT_SIZE] = 0.0f;
        out_state[STATE_COL_IS_FREE_LEAD] = 1.0f;
        out_state[STATE_OFFSET_LAST_PLAYER + 0] = 1.0f;
    } else {
        if (trick_cards_54 != nullptr) {
            for (int c = 0; c < CARD_DIM; ++c) {
                out_state[STATE_OFFSET_CURRENT_CARDS + c] = static_cast<float>(trick_cards_54[c]) * 0.5f;
            }
        }
        if (trick_kind < ACTION_KIND_DIM) {
            out_state[STATE_OFFSET_CURRENT_KIND + trick_kind] = 1.0f;
        }
        if (trick_rank < RANK_DIM) {
            const uint8_t cr_lvl = LEVEL_RANK_STRENGTH[lvl_idx][trick_rank];
            out_state[STATE_OFFSET_CURRENT_RANK + cr_lvl] = 1.0f;
        }
        out_state[STATE_COL_CURRENT_SIZE] = static_cast<float>(trick_size) / 10.0f;
        out_state[STATE_COL_IS_FREE_LEAD] = 0.0f;
        const int lp_idx =
            (last_player_rel < 0 || last_player_rel > 3) ? 0 : (static_cast<int>(last_player_rel) + 1);
        out_state[STATE_OFFSET_LAST_PLAYER + lp_idx] = 1.0f;
    }

    for (int rel_s = 0; rel_s < 4; ++rel_s) {
        const int32_t cnt = public_counts_rel[rel_s];
        out_state[STATE_OFFSET_PUBLIC_COUNTS + rel_s] = static_cast<float>(cnt) / 27.0f;
        if (cnt >= 0 && cnt <= 4) {
            out_state[STATE_OFFSET_LOW_COUNTS + rel_s * 5 + cnt] = 1.0f;
        }
    }

    out_state[STATE_OFFSET_LEVEL_OH + lvl_idx] = 1.0f;
    out_state[STATE_COL_MY_WILD_COUNT] = static_cast<float>(my_hand_54[w_idx]) * 0.5f;
    out_state[STATE_COL_TOTAL_PLAYED] = static_cast<float>(total_played_sum) / 108.0f;
    out_state[STATE_COL_HAND_SIZE] = static_cast<float>(hand_size) / 27.0f;

    // Schema v2: persistent game-memory stats [511:582], first_finisher [506:511], and [64, 38] history.
    const int n_hist = (history_events != nullptr && num_history_events > 0) ? num_history_events : 0;
    const int win_len = (n_hist < HISTORY_LEN) ? n_hist : HISTORY_LEN;
    const int start_idx = n_hist - win_len;

    FastTablePersistentStats local_stats{};
    const FastTablePersistentStats* st_ptr = precomputed_stats;
    if (st_ptr == nullptr) {
        for (int i = 0; i < n_hist; ++i) {
            const CompactHistoryEvent& ev = history_events[i];
            const uint8_t k_idx =
                (ev.kind < ACTION_KIND_DIM) ? ev.kind : static_cast<uint8_t>(KIND_PASS_IDX);
            const bool is_pass = (k_idx == KIND_PASS_IDX);
            const uint8_t sz = is_pass ? static_cast<uint8_t>(0) : ev.size;
            const bool ev_fl = is_pass ? false : (ev.is_free_lead != 0);
            local_stats.record_event(ev.abs_seat, k_idx, sz, ev_fl);
        }
        st_ptr = &local_stats;
    }

    // Reconstruct window remaining_after (when any window event lacks explicit remaining_after)
    // and auto-infer first_finisher_rel (when FIRST_FINISHER_AUTO) in a single zero-heap backward pass.
    uint8_t win_rem[HISTORY_LEN]{};
    bool need_rem_reconstruct = false;
    for (int i = 0; i < win_len; ++i) {
        const uint8_t ra = history_events[start_idx + i].remaining_after;
        if (ra == HIST_REM_UNKNOWN) {
            need_rem_reconstruct = true;
            break;
        }
        win_rem[i] = static_cast<uint8_t>(clamp_hand_cnt(static_cast<int>(ra)));
    }

    int8_t eff_ff = first_finisher_rel;
    const bool auto_ff = (first_finisher_rel == FIRST_FINISHER_AUTO);
    int zero_count = 0;
    int unique_zero_rel = -1;
    if (auto_ff) {
        eff_ff = -1;
        for (int r = 0; r < 4; ++r) {
            if (public_counts_rel[r] == 0) {
                ++zero_count;
                unique_zero_rel = r;
            }
        }
    }

    const bool need_backward_full = (auto_ff && zero_count > 0 && n_hist > 0);
    if (need_backward_full || need_rem_reconstruct) {
        const int stop_idx = need_backward_full ? 0 : start_idx;
        int cur_cnt[4]{
            clamp_hand_cnt(public_counts_rel[0]),
            clamp_hand_cnt(public_counts_rel[1]),
            clamp_hand_cnt(public_counts_rel[2]),
            clamp_hand_cnt(public_counts_rel[3]),
        };
        int8_t earliest_ff = -1;
        for (int i = n_hist - 1; i >= stop_idx; --i) {
            const CompactHistoryEvent& ev = history_events[i];
            const int rel_s = rel_seat_from_abs(ev.abs_seat, my_seat);
            const uint8_t k_idx =
                (ev.kind < ACTION_KIND_DIM) ? ev.kind : static_cast<uint8_t>(KIND_PASS_IDX);
            const bool is_pass = (k_idx == KIND_PASS_IDX);

            int rem_i = 0;
            if (ev.remaining_after != HIST_REM_UNKNOWN) {
                rem_i = clamp_hand_cnt(static_cast<int>(ev.remaining_after));
                cur_cnt[rel_s] = rem_i;
            } else {
                rem_i = cur_cnt[rel_s];
            }
            if (i >= start_idx) {
                win_rem[i - start_idx] = static_cast<uint8_t>(rem_i);
            }
            if (need_backward_full && !is_pass && rem_i == 0 && public_counts_rel[rel_s] == 0) {
                earliest_ff = static_cast<int8_t>(rel_s);
            }
            if (!is_pass) {
                const int nxt = cur_cnt[rel_s] + static_cast<int>(ev.size);
                cur_cnt[rel_s] = (nxt > 27) ? 27 : nxt;
            }
        }
        if (need_backward_full) {
            eff_ff = earliest_ff;
        }
    }
    if (auto_ff && eff_ff < 0 && zero_count == 1) {
        eff_ff = static_cast<int8_t>(unique_zero_rel);
    }

    const int ff_slot = (eff_ff < 0 || eff_ff > 3) ? 0 : (static_cast<int>(eff_ff) + 1);
    out_state[STATE_OFFSET_FIRST_FINISHER + ff_slot] = 1.0f;

    const FastTablePersistentStats& st = *st_ptr;
    for (int rel_s = 0; rel_s < 4; ++rel_s) {
        const int abs_s = abs_seat_from_rel(my_seat, rel_s);
        const int sb = STATE_OFFSET_SEAT_STATS + rel_s * SEAT_STAT_DIM;
        out_state[sb + 0] = static_cast<float>(st.play_actions[abs_s]) / 20.0f;
        out_state[sb + 1] = static_cast<float>(st.pass_actions[abs_s]) / 20.0f;
        out_state[sb + 2] = static_cast<float>(st.free_leads_taken[abs_s]) / 10.0f;
        out_state[sb + 3] = static_cast<float>(st.single_plays[abs_s]) / 15.0f;
        out_state[sb + 4] = static_cast<float>(st.pair_plays[abs_s]) / 10.0f;
        out_state[sb + 5] = static_cast<float>(st.triple_or_3p2_plays[abs_s]) * 0.125f;
        out_state[sb + 6] = static_cast<float>(st.seq_plays[abs_s]) / 6.0f;
        out_state[sb + 7] = static_cast<float>(st.bomb4_plays[abs_s]) * 0.25f;
        out_state[sb + 8] = static_cast<float>(st.bomb5p_plays[abs_s]) * 0.25f;
        out_state[sb + 9] = static_cast<float>(st.sf_plays[abs_s]) * 0.5f;
        out_state[sb + 10] = static_cast<float>(st.fk_plays[abs_s]);
        out_state[sb + 11] = static_cast<float>(played_rel_4x54[rel_s][w_idx]) * 0.5f;

        const int pb = STATE_OFFSET_PASS_VOID + rel_s * SEAT_PASS_VOID_DIM;
        out_state[pb + 0] = static_cast<float>(st.pass_on_single[abs_s]) * 0.125f;
        out_state[pb + 1] = static_cast<float>(st.pass_on_pair[abs_s]) * 0.125f;
        out_state[pb + 2] = static_cast<float>(st.pass_on_combo[abs_s]) * 0.125f;
        out_state[pb + 3] = static_cast<float>(st.pass_on_bomb[abs_s]) * 0.25f;
    }

    const uint8_t my_team = my_seat & 1u;
    const int32_t next_cnt = public_counts_rel[1];
    const int32_t partner_cnt = public_counts_rel[2];
    const int32_t prev_cnt = public_counts_rel[3];

    out_state[STATE_COL_OPP_CONSEC_CONTROLS] = static_cast<float>(st.opp_consec_controls[my_team]) * 0.125f;
    out_state[STATE_COL_TEAM_CONSEC_PASSES] = static_cast<float>(st.team_consec_passes[my_team]) / 6.0f;
    out_state[STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY] =
        static_cast<float>(st.opp_cards_since_team_play[my_team]) / 20.0f;
    out_state[STATE_COL_LAST_TEAM_PLAY_WAS_BOMB] = static_cast<float>(st.last_team_play_was_bomb[my_team]);
    out_state[STATE_COL_ANY_OPP_LE2] =
        ((next_cnt >= 1 && next_cnt <= 2) || (prev_cnt >= 1 && prev_cnt <= 2)) ? 1.0f : 0.0f;
    out_state[STATE_COL_ANY_OPP_EQ1] = (next_cnt == 1 || prev_cnt == 1) ? 1.0f : 0.0f;
    out_state[STATE_COL_PARTNER_LE2] = (partner_cnt >= 1 && partner_cnt <= 2) ? 1.0f : 0.0f;

    if (win_len > 0) {
        const int row_offset = HISTORY_LEN - win_len;
        const uint8_t* lvl_rank_row = LEVEL_RANK_STRENGTH[lvl_idx];

        for (int i = 0; i < win_len; ++i) {
            const CompactHistoryEvent& ev = history_events[start_idx + i];
            float* row = out_hist + static_cast<size_t>(row_offset + i) * HISTORY_DIM;

            const int rel_s = rel_seat_from_abs(ev.abs_seat, my_seat);
            const uint8_t k_idx =
                (ev.kind < ACTION_KIND_DIM) ? ev.kind : static_cast<uint8_t>(KIND_PASS_IDX);
            const bool is_pass = (k_idx == KIND_PASS_IDX);
            const uint8_t raw_r = (ev.rank < RANK_DIM) ? ev.rank : static_cast<uint8_t>(PASS_RANK_IDX);
            const uint8_t r_lvl = is_pass ? static_cast<uint8_t>(PASS_RANK_IDX) : lvl_rank_row[raw_r];
            const uint8_t sz = is_pass ? static_cast<uint8_t>(0) : ev.size;
            const bool ev_fl = is_pass ? false : (ev.is_free_lead != 0);
            const uint8_t wu = is_pass ? static_cast<uint8_t>(0) : ev.wilds_used;

            row[rel_s] = 1.0f;
            row[4 + k_idx] = 1.0f;
            row[15 + r_lvl] = 1.0f;
            row[HIST_COL_SIZE] = static_cast<float>(sz) / 10.0f;
            row[HIST_COL_IS_PASS] = is_pass ? 1.0f : 0.0f;
            row[HIST_COL_IS_BOMB_FAMILY] = IS_BOMB_KIND_LUT[k_idx] ? 1.0f : 0.0f;
            row[HIST_COL_IS_FREE_LEAD] = ev_fl ? 1.0f : 0.0f;
            row[HIST_COL_WILDS_USED] = static_cast<float>(wu) * 0.5f;
            row[HIST_COL_REMAINING_AFTER] = static_cast<float>(win_rem[i]) / 27.0f;
            row[HIST_COL_IS_VALID_EVENT] = 1.0f;
        }
    }
}

void encode_public_state(
    const FastTable& table,
    uint8_t seat,
    float* out_state,
    float* out_hist
) noexcept {
    uint8_t played_rel[4][CARD_DIM];
    int32_t public_counts_rel[4];
    for (int rel = 0; rel < 4; ++rel) {
        const int abs_s = abs_seat_from_rel(seat, rel);
        std::memcpy(played_rel[rel], table.played_by_seat[abs_s], CARD_DIM);
        public_counts_rel[rel] = static_cast<int32_t>(table.hands[abs_s].total);
    }

    uint8_t trick_cards_54[CARD_DIM]{};
    const bool fl = table.trick.is_free_lead || (table.trick.kind == KIND_PASS_IDX) || (table.trick.size == 0);
    if (!fl) {
        const uint8_t n = (table.trick.size <= 10) ? table.trick.size : static_cast<uint8_t>(10);
        for (uint8_t k = 0; k < n; ++k) {
            const uint8_t c = table.trick.cards[k];
            if (c < CARD_DIM) {
                ++trick_cards_54[c];
            }
        }
    }

    const int8_t last_player_rel =
        (fl || table.trick.greater_pos < 0)
            ? static_cast<int8_t>(-1)
            : static_cast<int8_t>(rel_seat_from_abs(static_cast<uint8_t>(table.trick.greater_pos), seat));

    const int8_t first_finisher_rel =
        (table.finish_count == 0)
            ? static_cast<int8_t>(-1)
            : static_cast<int8_t>(rel_seat_from_abs(table.finish_order[0], seat));

    encode_public_state_raw(
        seat,
        table.lvl_idx,
        table.hands[seat].cnt,
        public_counts_rel,
        played_rel,
        fl,
        table.trick.kind,
        table.trick.rank,
        table.trick.size,
        fl ? nullptr : trick_cards_54,
        last_player_rel,
        table.history,
        static_cast<int>(table.history_len),
        out_state,
        out_hist,
        first_finisher_rel,
        &table.stats
    );
}

void encode_actions_raw(
    const HandState& hand,
    uint8_t lvl_idx,
    const CompactAction* actions,
    int num_actions,
    const int32_t public_counts_rel[4],
    bool is_free_lead,
    uint8_t trick_kind,
    float* out_actions
) noexcept {
    if (num_actions <= 0 || actions == nullptr) {
        return;
    }

    const uint8_t* lvl_rank_row = LEVEL_RANK_STRENGTH[lvl_idx];
    const uint8_t w_idx = wild_card_idx(lvl_idx);

    // Precompute before-hand natural/wild bombs, hand-structure counts, straight windows, and control cards.
    int nat4_before = 0;
    int nat5p_before = 0;
    int wild_bomb4p_before = 0;
    int before_single_ranks = 0;
    int before_pair_ranks = 0;
    int before_triple_ranks = 0;
    uint16_t before_rank_mask = 0;
    const int before_wilds = static_cast<int>(hand.wild_cnt);

    for (int r = 0; r < NUM_LEVELS; ++r) {
        const int rc = static_cast<int>(hand.nat_rank_cnt[r]);
        if (rc > 0) {
            before_rank_mask |= static_cast<uint16_t>(1u << r);
            if (rc == 1) {
                ++before_single_ranks;
            } else if (rc == 2) {
                ++before_pair_ranks;
            } else if (rc == 3) {
                ++before_triple_ranks;
            } else if (rc == 4) {
                ++nat4_before;
            } else {
                ++nat5p_before;
            }
            if (rc + before_wilds >= 4) {
                ++wild_bomb4p_before;
            }
        }
    }
    const int fk_before = (hand.bj_cnt == 2 && hand.rj_cnt == 2) ? 1 : 0;

    int before_straight_windows = 0;
    for (int win = 0; win < 10; ++win) {
        if (std::popcount(static_cast<uint16_t>(before_rank_mask & FLUSH_WINDOW_MASK[win])) + before_wilds >= 5) {
            ++before_straight_windows;
        }
    }

    const int before_ctrl =
        static_cast<int>(hand.rj_cnt) +
        static_cast<int>(hand.bj_cnt) +
        static_cast<int>(hand.nat_rank_cnt[lvl_idx]) +
        ((lvl_idx != ACE_RANK_IDX) ? static_cast<int>(hand.nat_rank_cnt[ACE_RANK_IDX]) : 0);

    // Precompute per-suit and total flush-window feasibility for wild count 0..min(wild_cnt, 5).
    const int max_w = (hand.wild_cnt < 5) ? static_cast<int>(hand.wild_cnt) : 5;
    int suit_feas[4][6]{};
    int total_feas[6]{};
    for (int s = 0; s < 4; ++s) {
        const uint16_t sm = hand.suit_mask[s];
        for (int win = 0; win < 10; ++win) {
            const int pc = std::popcount(static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[win]));
            for (int w = 0; w <= max_w; ++w) {
                if (pc + w >= 5) {
                    ++suit_feas[s][w];
                }
            }
        }
        for (int w = 0; w <= max_w; ++w) {
            total_feas[w] += suit_feas[s][w];
        }
    }

    const int feasible_sf_before_int = total_feas[max_w];
    const float nat4_before_f = static_cast<float>(nat4_before) * 0.25f;
    const float nat5p_before_f = static_cast<float>(nat5p_before) * 0.25f;
    const float fk_before_f = static_cast<float>(fk_before);
    const float feasible_sf_before_f = static_cast<float>(feasible_sf_before_int) / 10.0f;
    const float natural_sf_before_f = static_cast<float>(total_feas[0]) * 0.25f;
    const float wild_bomb4p_before_f = static_cast<float>(wild_bomb4p_before) * 0.25f;

    const int32_t next_cnt = public_counts_rel[1];
    const int32_t partner_cnt = public_counts_rel[2];
    const int32_t prev_cnt = public_counts_rel[3];

    const bool is_free_lead_ctx = is_free_lead || (trick_kind == KIND_PASS_IDX);
    const bool trick_is_nonbomb =
        (!is_free_lead_ctx) && (trick_kind < ACTION_KIND_DIM) && !IS_BOMB_KIND_LUT[trick_kind];

    bool only_bomb_response = false;
    if (!is_free_lead_ctx) {
        bool has_any_nonpass = false;
        bool has_any_nonbomb_nonpass = false;
        for (int i = 0; i < num_actions; ++i) {
            const uint8_t k = actions[i].kind;
            if (k != KIND_PASS_IDX) {
                has_any_nonpass = true;
                if (k < ACTION_KIND_DIM && !IS_BOMB_KIND_LUT[k]) {
                    has_any_nonbomb_nonpass = true;
                    break;
                }
            }
        }
        only_bomb_response = has_any_nonpass && !has_any_nonbomb_nonpass;
    }

    constexpr size_t ROW_BYTES = static_cast<size_t>(ACTION_DIM) * sizeof(float);

    for (int i = 0; i < num_actions; ++i) {
        const CompactAction& a = actions[i];
        float* const row = out_actions + static_cast<size_t>(i) * ACTION_DIM;

        std::memset(row, 0, ROW_BYTES);

        uint8_t dec_rank[NUM_LEVELS]{};
        uint8_t touched_ranks[10]{};
        int n_touched = 0;
        uint8_t wilds_used = 0;
        uint8_t bj_used = 0;
        uint8_t rj_used = 0;
        uint8_t dirty_suits = 0;
        uint16_t cleared_mask[4]{};

        const uint8_t n_cards = (a.n_cards <= 10) ? a.n_cards : static_cast<uint8_t>(10);
        for (uint8_t k = 0; k < n_cards; ++k) {
            const uint8_t c = a.cards[k];
            const float p_val = row[ACTION_OFFSET_PLAYED_NAT + c] + 0.5f;
            row[ACTION_OFFSET_PLAYED_NAT + c] = p_val;

            if (c == BJ_CARD_IDX) {
                ++bj_used;
            } else if (c == RJ_CARD_IDX) {
                ++rj_used;
            } else if (c == w_idx) {
                ++wilds_used;
            } else {
                const int s = static_cast<int>(c) / NUM_LEVELS;
                const int r = static_cast<int>(c) % NUM_LEVELS;
                if (dec_rank[r] == 0) {
                    touched_ranks[n_touched++] = static_cast<uint8_t>(r);
                }
                ++dec_rank[r];
                if (p_val >= static_cast<float>(hand.cnt[c]) * 0.5f) {
                    dirty_suits |= static_cast<uint8_t>(1u << s);
                    cleared_mask[s] |= static_cast<uint16_t>(1u << r);
                }
            }
        }

        const uint8_t kind = a.kind;
        const uint8_t raw_rank = a.rank;
        const uint8_t lvl_rank = lvl_rank_row[raw_rank];
        const float norm_str = ACTION_NORM_STRENGTH_LUT[lvl_idx][kind][raw_rank];

        const bool is_pass = (kind == KIND_PASS_IDX);
        const bool non_pass = !is_pass;
        const int card_count = static_cast<int>(n_cards);
        const int after_total = static_cast<int>(hand.total) - card_count;
        const int after_wilds = before_wilds - static_cast<int>(wilds_used);
        const bool is_bomb_family = IS_BOMB_KIND_LUT[kind];
        const bool is_rank_bomb = (kind == KIND_BOMB_IDX);
        const bool is_finishing = (after_total == 0);

        row[ACTION_OFFSET_KIND_OH + kind] = 1.0f;
        row[ACTION_OFFSET_RANK_LVL_OH + lvl_rank] = 1.0f;
        row[ACTION_COL_NORM_STRENGTH] = norm_str;
        row[ACTION_COL_MONOTONIC_BEAT_KEY] =
            compute_monotonic_beat_key(kind, card_count, raw_rank, lvl_rank, norm_str);

        int nat4_after = nat4_before;
        int nat5p_after = nat5p_before;
        int broken_natural_bombs = 0;

        for (int t = 0; t < n_touched; ++t) {
            const uint8_t r = touched_ranks[t];
            const int before_c = static_cast<int>(hand.nat_rank_cnt[r]);
            const int after_c = before_c - static_cast<int>(dec_rank[r]);
            if (before_c == 4) {
                --nat4_after;
            } else if (before_c >= 5) {
                --nat5p_after;
            }
            if (after_c == 4) {
                ++nat4_after;
            } else if (after_c >= 5) {
                ++nat5p_after;
            }
            if (before_c >= 4 && after_c < 4 && !(is_rank_bomb && after_c == 0)) {
                ++broken_natural_bombs;
            }
        }

        const int after_bj = static_cast<int>(hand.bj_cnt) - static_cast<int>(bj_used);
        const int after_rj = static_cast<int>(hand.rj_cnt) - static_cast<int>(rj_used);
        const int fk_after = (after_bj == 2 && after_rj == 2) ? 1 : 0;
        if (fk_before != 0 && fk_after == 0 && kind != KIND_FOUR_KINGS_IDX) {
            ++broken_natural_bombs;
        }

        const int aw_idx = (after_wilds <= 0) ? 0 : ((after_wilds < 5) ? after_wilds : 5);
        int feasible_sf_after = total_feas[aw_idx];
        int natural_sf_after = total_feas[0];

        if (dirty_suits != 0) {
            for (int s = 0; s < 4; ++s) {
                if ((dirty_suits & static_cast<uint8_t>(1u << s)) == 0) {
                    continue;
                }
                const uint16_t after_sm = static_cast<uint16_t>(hand.suit_mask[s] & ~cleared_mask[s]);
                int s_feas = 0;
                int s_nat = 0;
                if (aw_idx == 0) {
                    for (int win = 0; win < 10; ++win) {
                        if (std::popcount(static_cast<uint16_t>(after_sm & FLUSH_WINDOW_MASK[win])) >= 5) {
                            ++s_nat;
                        }
                    }
                    s_feas = s_nat;
                } else {
                    for (int win = 0; win < 10; ++win) {
                        const int pc = std::popcount(static_cast<uint16_t>(after_sm & FLUSH_WINDOW_MASK[win]));
                        if (pc + aw_idx >= 5) {
                            ++s_feas;
                            if (pc >= 5) {
                                ++s_nat;
                            }
                        }
                    }
                }
                feasible_sf_after += (s_feas - suit_feas[s][aw_idx]);
                natural_sf_after += (s_nat - suit_feas[s][0]);
            }
        }

        int wild_bomb4p_after = 0;
        int after_single_ranks = 0;
        int after_pair_ranks = 0;
        int after_triple_ranks = 0;
        uint16_t after_rank_mask = 0;
        for (int r = 0; r < NUM_LEVELS; ++r) {
            const int ac = static_cast<int>(hand.nat_rank_cnt[r]) - static_cast<int>(dec_rank[r]);
            if (ac > 0) {
                after_rank_mask |= static_cast<uint16_t>(1u << r);
                if (ac == 1) {
                    ++after_single_ranks;
                } else if (ac == 2) {
                    ++after_pair_ranks;
                } else if (ac == 3) {
                    ++after_triple_ranks;
                }
                if (ac + after_wilds >= 4) {
                    ++wild_bomb4p_after;
                }
            }
        }

        int after_straight_windows = 0;
        for (int win = 0; win < 10; ++win) {
            if (std::popcount(static_cast<uint16_t>(after_rank_mask & FLUSH_WINDOW_MASK[win])) + after_wilds >= 5) {
                ++after_straight_windows;
            }
        }

        const int after_ctrl =
            after_rj +
            after_bj +
            (static_cast<int>(hand.nat_rank_cnt[lvl_idx]) - static_cast<int>(dec_rank[lvl_idx])) +
            ((lvl_idx != ACE_RANK_IDX)
                 ? (static_cast<int>(hand.nat_rank_cnt[ACE_RANK_IDX]) - static_cast<int>(dec_rank[ACE_RANK_IDX]))
                 : 0);

        row[ACTION_COL_CARD_COUNT] = static_cast<float>(card_count) * 0.125f;
        row[ACTION_COL_WILDS_USED] = static_cast<float>(wilds_used) * 0.5f;
        row[ACTION_COL_IS_PASS] = is_pass ? 1.0f : 0.0f;
        row[ACTION_COL_IS_BOMB_FAMILY] = is_bomb_family ? 1.0f : 0.0f;
        row[ACTION_COL_IS_FINISHING] = is_finishing ? 1.0f : 0.0f;

        row[ACTION_COL_NAT4_BEFORE] = nat4_before_f;
        row[ACTION_COL_NAT4_AFTER] = static_cast<float>(nat4_after) * 0.25f;
        row[ACTION_COL_NAT5P_BEFORE] = nat5p_before_f;
        row[ACTION_COL_NAT5P_AFTER] = static_cast<float>(nat5p_after) * 0.25f;
        row[ACTION_COL_FK_BEFORE] = fk_before_f;
        row[ACTION_COL_FK_AFTER] = static_cast<float>(fk_after);
        row[ACTION_COL_BROKEN_NATURAL_BOMBS] = static_cast<float>(broken_natural_bombs);
        row[ACTION_COL_BREAKS_ANY_NATURAL_BOMB] = (broken_natural_bombs > 0) ? 1.0f : 0.0f;
        row[ACTION_COL_FEASIBLE_SF_BEFORE] = feasible_sf_before_f;
        row[ACTION_COL_FEASIBLE_SF_AFTER] = static_cast<float>(feasible_sf_after) / 10.0f;
        row[ACTION_COL_NATURAL_SF_BEFORE] = natural_sf_before_f;
        row[ACTION_COL_NATURAL_SF_AFTER] = static_cast<float>(natural_sf_after) * 0.25f;
        row[ACTION_COL_AFTER_WILDS] = static_cast<float>(after_wilds) * 0.5f;
        row[ACTION_COL_AFTER_TOTAL] = static_cast<float>(after_total) / 27.0f;

        row[ACTION_COL_WILD_BOMB4P_BEFORE] = wild_bomb4p_before_f;
        row[ACTION_COL_WILD_BOMB4P_AFTER] = static_cast<float>(wild_bomb4p_after) * 0.25f;
        const bool breaks_wild_or_sf =
            (!is_bomb_family) && (!is_finishing) && non_pass &&
            ((wilds_used > 0) || (wild_bomb4p_after < wild_bomb4p_before) ||
             (feasible_sf_after < feasible_sf_before_int));
        row[ACTION_COL_BREAKS_WILD_BOMB_OR_SF] = breaks_wild_or_sf ? 1.0f : 0.0f;
        row[ACTION_COL_NONBOMB_WILD_WASTE] =
            ((!is_bomb_family) && (!is_finishing) && (wilds_used > 0))
                ? (static_cast<float>(wilds_used) * 0.5f)
                : 0.0f;

        row[ACTION_COL_AFTER_SINGLE_RANKS] = static_cast<float>(after_single_ranks) / 13.0f;
        row[ACTION_COL_AFTER_PAIR_RANKS] = static_cast<float>(after_pair_ranks) / 13.0f;
        row[ACTION_COL_AFTER_TRIPLE_RANKS] = static_cast<float>(after_triple_ranks) * 0.125f;
        row[ACTION_COL_DELTA_SINGLE_RANKS] =
            static_cast<float>(after_single_ranks - before_single_ranks) / 6.0f;
        row[ACTION_COL_DELTA_PAIR_RANKS] =
            static_cast<float>(after_pair_ranks - before_pair_ranks) / 6.0f;
        row[ACTION_COL_DELTA_TRIPLE_RANKS] =
            static_cast<float>(after_triple_ranks - before_triple_ranks) * 0.25f;
        row[ACTION_COL_AFTER_STRAIGHT_WINDOWS] = static_cast<float>(after_straight_windows) / 10.0f;
        row[ACTION_COL_DELTA_STRAIGHT_WINDOWS] =
            static_cast<float>(after_straight_windows - before_straight_windows) / 10.0f;
        row[ACTION_COL_AFTER_CONTROL_CARDS] = static_cast<float>(after_ctrl) * 0.125f;
        row[ACTION_COL_SPENT_CONTROL_CARDS] = static_cast<float>(before_ctrl - after_ctrl) * 0.25f;

        if (next_cnt > 0) {
            if (non_pass && card_count == next_cnt) {
                row[ACTION_COL_LEN_EQ_NEXT] = 1.0f;
            }
            if (next_cnt <= 2 && kind == KIND_PAIR_IDX) {
                row[ACTION_COL_NEXT_LE2_PAIR] = 1.0f;
            }
        }
        if (prev_cnt > 0 && non_pass && card_count == prev_cnt) {
            row[ACTION_COL_LEN_EQ_PREV] = 1.0f;
        }
        if (partner_cnt > 0) {
            if (non_pass && card_count == partner_cnt) {
                row[ACTION_COL_LEN_EQ_PARTNER] = 1.0f;
            }
            if (partner_cnt == 1 && non_pass) {
                row[ACTION_COL_PARTNER_EQ1_NONPASS] = 1.0f;
            }
        }

        if (is_free_lead_ctx) {
            row[ACTION_COL_IS_FREE_LEAD_CTX] = 1.0f;
            if ((next_cnt == 1 || prev_cnt == 1) && kind == KIND_SINGLE_IDX) {
                row[ACTION_COL_OPP_EQ1_FREE_SINGLE] = 1.0f;
            }
            if (partner_cnt == 1 && kind == KIND_SINGLE_IDX) {
                row[ACTION_COL_PARTNER_EQ1_FREE_SINGLE] = 1.0f;
            }
            if (partner_cnt == 2 && kind == KIND_PAIR_IDX) {
                row[ACTION_COL_PARTNER_EQ2_FREE_PAIR] = 1.0f;
            }
        } else {
            if (trick_is_nonbomb && is_bomb_family) {
                row[ACTION_COL_IS_BOMB_OVER_NONBOMB] = 1.0f;
            }
            if (non_pass && kind == trick_kind) {
                row[ACTION_COL_IS_SAME_KIND_FOLLOW] = 1.0f;
            }
            if (only_bomb_response) {
                row[ACTION_COL_ONLY_BOMB_RESPONSE] = 1.0f;
            }
        }
    }
}

void encode_actions_batch(
    const FastTable& table,
    uint8_t seat,
    float* out_actions
) noexcept {
    int32_t public_counts_rel[4];
    for (int rel = 0; rel < 4; ++rel) {
        const int abs_s = abs_seat_from_rel(seat, rel);
        public_counts_rel[rel] = static_cast<int32_t>(table.hands[abs_s].total);
    }
    const bool fl = table.trick.is_free_lead || (table.trick.kind == KIND_PASS_IDX) || (table.trick.size == 0);
    encode_actions_raw(
        table.hands[seat],
        table.lvl_idx,
        table.legal_actions.items.data(),
        table.legal_actions.size(),
        public_counts_rel,
        fl,
        fl ? static_cast<uint8_t>(KIND_PASS_IDX) : table.trick.kind,
        out_actions
    );
}

void encode_privileged_full_state_raw(
    uint8_t my_seat,
    uint8_t lvl_idx,
    const uint8_t all_4_hands_cw[4][CARD_DIM],
    uint8_t partner_mode,
    const float* state_vec,
    float* out_full
) noexcept {
    std::memset(out_full, 0, static_cast<size_t>(FULL_STATE_DIM) * sizeof(float));

    const uint8_t* perm = LEVEL_PERMS[lvl_idx];
    const uint8_t w_idx = wild_card_idx(lvl_idx);

    for (int rel = 0; rel < 4; ++rel) {
        const int abs_s = abs_seat_from_rel(my_seat, rel);
        const uint8_t* h = all_4_hands_cw[abs_s];

        float* const nat_dst = out_full + FULL_STATE_OFFSET_HANDS_NAT + rel * CARD_DIM;
        float* const lvl_dst = out_full + FULL_STATE_OFFSET_HANDS_LVL + rel * CARD_DIM;
        float* const st_dst = out_full + FULL_STATE_OFFSET_SEAT_STATS + rel * PRIVILEGED_PER_SEAT_STATS_DIM;

        uint8_t rank_cnt[NUM_LEVELS]{};
        uint16_t suit_mask[4]{};
        int total = 0;

        for (int s = 0; s < 4; ++s) {
            uint16_t sm = 0;
            const int base = s * NUM_LEVELS;
            for (int r = 0; r < NUM_LEVELS; ++r) {
                const int c = base + r;
                const uint8_t n = h[c];
                nat_dst[c] = static_cast<float>(n) * 0.5f;
                total += static_cast<int>(n);
                if (n > 0 && c != w_idx) {
                    rank_cnt[r] = static_cast<uint8_t>(rank_cnt[r] + n);
                    sm |= static_cast<uint16_t>(1u << r);
                }
            }
            suit_mask[s] = sm;
        }
        const uint8_t bj = h[BJ_CARD_IDX];
        const uint8_t rj = h[RJ_CARD_IDX];
        nat_dst[BJ_CARD_IDX] = static_cast<float>(bj) * 0.5f;
        nat_dst[RJ_CARD_IDX] = static_cast<float>(rj) * 0.5f;
        total += static_cast<int>(bj) + static_cast<int>(rj);

        for (int j = 0; j < CARD_DIM; ++j) {
            lvl_dst[j] = nat_dst[perm[j]];
        }

        write_privileged_seat_stats(rank_cnt, suit_mask, h[w_idx], bj, rj, total, st_dst);
    }

    if (partner_mode < PARTNER_MODE_DIM) {
        out_full[FULL_STATE_OFFSET_PARTNER_MODE + partner_mode] = 1.0f;
    }

    std::memcpy(
        out_full + FULL_STATE_OFFSET_PUBLIC_SUMMARY,
        state_vec + STATE_PUBLIC_SUMMARY_OFFSET,
        static_cast<size_t>(STATE_PUBLIC_SUMMARY_DIM) * sizeof(float)
    );
}

void encode_privileged_full_state(
    const FastTable& table,
    uint8_t seat,
    uint8_t partner_mode,
    const float* state_vec,
    float* out_full
) noexcept {
    std::memset(out_full, 0, static_cast<size_t>(FULL_STATE_DIM) * sizeof(float));

    const uint8_t* perm = LEVEL_PERMS[table.lvl_idx];

    for (int rel = 0; rel < 4; ++rel) {
        const int abs_s = abs_seat_from_rel(seat, rel);
        const HandState& h = table.hands[abs_s];

        float* const nat_dst = out_full + FULL_STATE_OFFSET_HANDS_NAT + rel * CARD_DIM;
        float* const lvl_dst = out_full + FULL_STATE_OFFSET_HANDS_LVL + rel * CARD_DIM;
        float* const st_dst = out_full + FULL_STATE_OFFSET_SEAT_STATS + rel * PRIVILEGED_PER_SEAT_STATS_DIM;

        for (int c = 0; c < CARD_DIM; ++c) {
            nat_dst[c] = static_cast<float>(h.cnt[c]) * 0.5f;
        }
        for (int j = 0; j < CARD_DIM; ++j) {
            lvl_dst[j] = nat_dst[perm[j]];
        }

        write_privileged_seat_stats(
            h.nat_rank_cnt,
            h.suit_mask,
            h.wild_cnt,
            h.bj_cnt,
            h.rj_cnt,
            static_cast<int>(h.total),
            st_dst
        );
    }

    if (partner_mode < PARTNER_MODE_DIM) {
        out_full[FULL_STATE_OFFSET_PARTNER_MODE + partner_mode] = 1.0f;
    }

    std::memcpy(
        out_full + FULL_STATE_OFFSET_PUBLIC_SUMMARY,
        state_vec + STATE_PUBLIC_SUMMARY_OFFSET,
        static_cast<size_t>(STATE_PUBLIC_SUMMARY_DIM) * sizeof(float)
    );
}

void encode_belief_targets_raw(
    uint8_t my_seat,
    uint8_t lvl_idx,
    const uint8_t all_4_hands_cw[4][CARD_DIM],
    float* out_dist_3x16,
    float* out_mask_16,
    float* out_bombs_6
) noexcept {
    const uint8_t* cat_lut = BELIEF_CAT_LUT[lvl_idx];
    const uint8_t w_idx = wild_card_idx(lvl_idx);

    int counts[BELIEF_SEATS][BELIEF_CATS]{};
    int unseen_total[BELIEF_CATS]{};

    for (int i = 0; i < BELIEF_SEATS; ++i) {
        const int abs_s = abs_seat_from_rel(my_seat, i + 1);
        const uint8_t* h = all_4_hands_cw[abs_s];

        uint8_t rank_cnt[NUM_LEVELS]{};
        uint16_t suit_mask[4]{};

        for (int s = 0; s < 4; ++s) {
            uint16_t sm = 0;
            const int base = s * NUM_LEVELS;
            for (int r = 0; r < NUM_LEVELS; ++r) {
                const int c = base + r;
                const uint8_t n = h[c];
                if (n > 0) {
                    const uint8_t cat = cat_lut[c];
                    counts[i][cat] += static_cast<int>(n);
                    unseen_total[cat] += static_cast<int>(n);
                    if (c != w_idx) {
                        rank_cnt[r] = static_cast<uint8_t>(rank_cnt[r] + n);
                        sm |= static_cast<uint16_t>(1u << r);
                    }
                }
            }
            suit_mask[s] = sm;
        }

        const uint8_t bj = h[BJ_CARD_IDX];
        const uint8_t rj = h[RJ_CARD_IDX];
        if (bj > 0) {
            const uint8_t cat = cat_lut[BJ_CARD_IDX];
            counts[i][cat] += static_cast<int>(bj);
            unseen_total[cat] += static_cast<int>(bj);
        }
        if (rj > 0) {
            const uint8_t cat = cat_lut[RJ_CARD_IDX];
            counts[i][cat] += static_cast<int>(rj);
            unseen_total[cat] += static_cast<int>(rj);
        }

        const int wilds = static_cast<int>(h[w_idx]);
        bool has_rank_bomb = false;
        for (int r = 0; r < NUM_LEVELS; ++r) {
            if (static_cast<int>(rank_cnt[r]) + wilds >= 4) {
                has_rank_bomb = true;
                break;
            }
        }
        const bool has_fk = (bj == 2 && rj == 2);
        bool has_sf = false;
        for (int s = 0; s < 4 && !has_sf; ++s) {
            const uint16_t sm = suit_mask[s];
            for (int win = 0; win < 10; ++win) {
                if (std::popcount(static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[win])) + wilds >= 5) {
                    has_sf = true;
                    break;
                }
            }
        }
        const bool has_bomb = has_rank_bomb || has_fk || has_sf;
        out_bombs_6[i] = has_bomb ? 1.0f : 0.0f;
        out_bombs_6[BELIEF_SEATS + i] = has_sf ? 1.0f : 0.0f;
    }

    write_belief_normalized(counts, unseen_total, out_dist_3x16, out_mask_16);
}

void encode_belief_targets(
    const FastTable& table,
    uint8_t seat,
    float* out_dist_3x16,
    float* out_mask_16,
    float* out_bombs_6
) noexcept {
    int counts[BELIEF_SEATS][BELIEF_CATS]{};
    int unseen_total[BELIEF_CATS]{};

    for (int i = 0; i < BELIEF_SEATS; ++i) {
        const int abs_s = abs_seat_from_rel(seat, i + 1);
        const HandState& h = table.hands[abs_s];

        for (int r = 0; r < NUM_LEVELS; ++r) {
            const int n = static_cast<int>(h.nat_rank_cnt[r]);
            counts[i][r] = n;
            unseen_total[r] += n;
        }
        counts[i][13] = static_cast<int>(h.wild_cnt);
        unseen_total[13] += static_cast<int>(h.wild_cnt);
        counts[i][14] = static_cast<int>(h.bj_cnt);
        unseen_total[14] += static_cast<int>(h.bj_cnt);
        counts[i][15] = static_cast<int>(h.rj_cnt);
        unseen_total[15] += static_cast<int>(h.rj_cnt);

        const int wilds = static_cast<int>(h.wild_cnt);
        bool has_rank_bomb = false;
        for (int r = 0; r < NUM_LEVELS; ++r) {
            if (static_cast<int>(h.nat_rank_cnt[r]) + wilds >= 4) {
                has_rank_bomb = true;
                break;
            }
        }
        const bool has_fk = (h.bj_cnt == 2 && h.rj_cnt == 2);
        bool has_sf = false;
        for (int s = 0; s < 4 && !has_sf; ++s) {
            const uint16_t sm = h.suit_mask[s];
            for (int win = 0; win < 10; ++win) {
                if (std::popcount(static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[win])) + wilds >= 5) {
                    has_sf = true;
                    break;
                }
            }
        }
        const bool has_bomb = has_rank_bomb || has_fk || has_sf;
        out_bombs_6[i] = has_bomb ? 1.0f : 0.0f;
        out_bombs_6[BELIEF_SEATS + i] = has_sf ? 1.0f : 0.0f;
    }

    write_belief_normalized(counts, unseen_total, out_dist_3x16, out_mask_16);
}

}  // namespace danks_v4
