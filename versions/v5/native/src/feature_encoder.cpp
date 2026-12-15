// Zero-heap in-place C++20 Schema v3 feature encoders for DanKS v5.0.
// Exact numerical parity (< 1e-6) with DanKS_v5/core/features.py.
#include "danks_v5/feature_encoder.hpp"
#include "danks_v5/move_gen.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace danks_v5 {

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

inline void write_belief_seat_threats(
    const uint8_t rank_cnt[NUM_LEVELS],
    const uint16_t suit_mask[4],
    int wilds,
    int bj,
    int rj,
    int total_cards,
    uint8_t lvl_idx,
    int seat_i,
    float* out_bombs_15
) noexcept {
    // [0..2]: has_bomb, [3..5]: has_sf (bit-exact with Schema v2)
    bool has_rank_bomb = false;
    bool has_rank_5p = false;
    uint16_t rank_mask = 0;
    for (int r = 0; r < NUM_LEVELS; ++r) {
        const int rc = static_cast<int>(rank_cnt[r]);
        if (rc + wilds >= 4) {
            has_rank_bomb = true;
        }
        if (rc > 0) {
            rank_mask |= static_cast<uint16_t>(1u << r);
            if (rc + wilds >= 5) {
                has_rank_5p = true;
            }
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

    // [6..8]: has_big_bomb (5+ bomb incl. wild, feasible SF, or FourKings)
    const bool has_big_bomb = has_rank_5p || has_sf || has_fk;

    // [9..11]: has_high_ctrl (BJ >= 1, RJ >= 1, or total level cards incl. wild >= 2)
    const int total_lvl_cards = static_cast<int>(rank_cnt[lvl_idx]) + wilds;
    const bool has_high_ctrl = (bj >= 1) || (rj >= 1) || (total_lvl_cards >= 2);

    // [12..14]: has_5card_combo (feasible 5-card Straight or TriplePlus using own wilds)
    bool has_straight = false;
    for (int win = 0; win < 10; ++win) {
        if (std::popcount(static_cast<uint16_t>(rank_mask & FLUSH_WINDOW_MASK[win])) + wilds >= 5) {
            has_straight = true;
            break;
        }
    }
    bool has_triple_plus = false;
    if (!has_straight && total_cards >= 5) {
        for (int r_t = 0; r_t < NUM_LEVELS && !has_triple_plus; ++r_t) {
            const int c_t = static_cast<int>(rank_cnt[r_t]);
            if (c_t == 0 && wilds < 3) {
                continue;
            }
            const int need_t = (3 > c_t) ? (3 - c_t) : 0;
            if (need_t > wilds) {
                continue;
            }
            const int rem_w = wilds - need_t;
            if (bj == 2 || rj == 2) {
                has_triple_plus = true;
                break;
            }
            for (int r_p = 0; r_p < NUM_LEVELS; ++r_p) {
                if (r_p == r_t) {
                    continue;
                }
                const int c_p = static_cast<int>(rank_cnt[r_p]);
                if (c_p >= 2 || (c_p >= 1 && rem_w >= 1) || (rem_w >= 2)) {
                    has_triple_plus = true;
                    break;
                }
            }
        }
    }
    const bool has_5card_combo = has_straight || has_triple_plus;

    out_bombs_15[0 * BELIEF_SEATS + seat_i] = has_bomb ? 1.0f : 0.0f;
    out_bombs_15[1 * BELIEF_SEATS + seat_i] = has_sf ? 1.0f : 0.0f;
    out_bombs_15[2 * BELIEF_SEATS + seat_i] = has_big_bomb ? 1.0f : 0.0f;
    out_bombs_15[3 * BELIEF_SEATS + seat_i] = has_high_ctrl ? 1.0f : 0.0f;
    out_bombs_15[4 * BELIEF_SEATS + seat_i] = has_5card_combo ? 1.0f : 0.0f;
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

HandTurnEstimate estimate_hand_turns(
    const uint8_t nat_rank_cnt[NUM_LEVELS],
    int bj_cnt,
    int rj_cnt,
    int wild_cnt,
    int total_cards,
    uint8_t lvl_idx
) noexcept {
    uint8_t rem[NUM_LEVELS];
    const bool has_fk = (bj_cnt == 2 && rj_cnt == 2);
    int bomb_turns = has_fk ? 1 : 0;

    uint16_t rem_mask = 0;
    uint16_t single_mask = 0;
    for (int r = 0; r < NUM_LEVELS; ++r) {
        const uint8_t c = nat_rank_cnt[r];
        if (c >= 4) {
            ++bomb_turns;
            rem[r] = 0;
        } else {
            rem[r] = c;
            if (c >= 1) {
                rem_mask |= static_cast<uint16_t>(1u << r);
                if (c == 1) {
                    single_mask |= static_cast<uint16_t>(1u << r);
                }
            }
        }
    }

    int straight_turns = 0;
    for (int iter = 0; iter < 2; ++iter) {
        int best_w = -1;
        int best_sc = -1;
        for (int w = 0; w < 10; ++w) {
            const uint16_t wm = FLUSH_WINDOW_MASK[w];
            if ((rem_mask & wm) == wm) {
                const int sc = std::popcount(static_cast<uint16_t>(single_mask & wm));
                if (sc > best_sc) {
                    best_sc = sc;
                    best_w = w;
                }
            }
        }
        if (best_w < 0) {
            break;
        }
        ++straight_turns;
        for (int k = 0; k < 5; ++k) {
            const uint8_t r = STRAIGHT_WINDOWS_IDX[best_w][k];
            const uint8_t nv = static_cast<uint8_t>(rem[r] - 1);
            rem[r] = nv;
            const uint16_t bit = static_cast<uint16_t>(1u << r);
            if (nv == 0) {
                rem_mask = static_cast<uint16_t>(rem_mask & ~bit);
                single_mask = static_cast<uint16_t>(single_mask & ~bit);
            } else if (nv == 1) {
                single_mask = static_cast<uint16_t>(single_mask | bit);
            }
        }
    }

    int triples = 0;
    int pairs = 0;
    int singles = 0;
    for (int r = 0; r < NUM_LEVELS; ++r) {
        const uint8_t c = rem[r];
        if (c == 3) {
            ++triples;
        } else if (c == 2) {
            ++pairs;
        } else if (c == 1) {
            ++singles;
        }
    }
    const int paired_triples = (triples < pairs) ? triples : pairs;
    const int joker_turns = has_fk ? 0 : ((bj_cnt > 0 ? 1 : 0) + (rj_cnt > 0 ? 1 : 0));

    const int raw_turns =
        bomb_turns + straight_turns + triples + (pairs - paired_triples) + singles + joker_turns;

    float est_turns = 0.0f;
    if (total_cards > 0) {
        const float adj = static_cast<float>(raw_turns) - 0.5f * static_cast<float>(wild_cnt);
        est_turns = (adj > 1.0f) ? adj : 1.0f;
    }

    const int stranded_low =
        std::popcount(static_cast<uint16_t>(single_mask & LOW_RANK_MASK_BY_LEVEL[lvl_idx]));

    return HandTurnEstimate{est_turns, stranded_low, straight_turns};
}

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
    int unseen_jokers = 0;
    int unseen_lvl_cards = 0;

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

        if (c == BJ_CARD_IDX || c == RJ_CARD_IDX) {
            unseen_jokers += unseen;
        } else if ((c % NUM_LEVELS) == static_cast<int>(lvl_idx)) {
            unseen_lvl_cards += unseen;
        }
    }

    for (int j = 0; j < CARD_DIM; ++j) {
        const uint8_t src = perm[j];
        out_state[STATE_OFFSET_MY_HAND_LVL + j] = out_state[STATE_OFFSET_MY_HAND_NAT + src];
        out_state[STATE_OFFSET_UNSEEN_LVL + j] = out_state[STATE_OFFSET_UNSEEN_NAT + src];
    }

    const bool effective_free_lead = is_free_lead || (trick_kind == KIND_PASS_IDX) || (trick_size == 0);
    int lp_idx = 0;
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
        lp_idx = (last_player_rel < 0 || last_player_rel > 3) ? 0 : (static_cast<int>(last_player_rel) + 1);
        out_state[STATE_OFFSET_LAST_PLAYER + lp_idx] = 1.0f;
    }

    for (int rel_s = 0; rel_s < 4; ++rel_s) {
        const int32_t cnt = public_counts_rel[rel_s];
        out_state[STATE_OFFSET_PUBLIC_COUNTS + rel_s] = static_cast<float>(cnt) / 27.0f;
        if (cnt >= 0 && cnt <= 4) {
            out_state[STATE_OFFSET_LOW_COUNTS + rel_s * 5 + cnt] = 1.0f;
        }
        if (cnt == 5) {
            out_state[STATE_OFFSET_CNT_EQ5 + rel_s] = 1.0f;
        }
    }

    out_state[STATE_OFFSET_LEVEL_OH + lvl_idx] = 1.0f;
    out_state[STATE_COL_MY_WILD_COUNT] = static_cast<float>(my_hand_54[w_idx]) * 0.5f;
    out_state[STATE_COL_TOTAL_PLAYED] = static_cast<float>(total_played_sum) / 108.0f;
    out_state[STATE_COL_HAND_SIZE] = static_cast<float>(hand_size) / 27.0f;

    // Persistent game-memory stats [511:582], first_finisher [506:511], and right-aligned [128, 42] history.
    const int n_hist = (history_events != nullptr && num_history_events > 0) ? num_history_events : 0;
    const int win_len = (n_hist < HISTORY_LEN) ? n_hist : HISTORY_LEN;
    const int start_idx = n_hist - win_len;

    uint8_t win_rem[HISTORY_LEN]{};
    uint8_t win_tactical[HISTORY_LEN]{};
    bool need_rem_reconstruct = false;
    bool need_tactical_reconstruct = (precomputed_stats == nullptr);
    for (int i = 0; i < win_len; ++i) {
        const CompactHistoryEvent& ev = history_events[start_idx + i];
        const uint8_t ra = ev.remaining_after;
        if (ra == HIST_REM_UNKNOWN) {
            need_rem_reconstruct = true;
        } else {
            win_rem[i] = static_cast<uint8_t>(clamp_hand_cnt(static_cast<int>(ra)));
        }
        if ((ev.tactical_flags & HIST_TACTICAL_VALID) != 0u) {
            win_tactical[i] = ev.tactical_flags;
        } else {
            need_tactical_reconstruct = true;
        }
    }

    FastTablePersistentStats local_stats{};
    const FastTablePersistentStats* st_ptr = precomputed_stats;
    if (st_ptr == nullptr || need_tactical_reconstruct) {
        for (int i = 0; i < n_hist; ++i) {
            const CompactHistoryEvent& ev = history_events[i];
            const uint8_t k_idx =
                (ev.kind < ACTION_KIND_DIM) ? ev.kind : static_cast<uint8_t>(KIND_PASS_IDX);
            const bool is_pass = (k_idx == KIND_PASS_IDX);
            const uint8_t sz = is_pass ? static_cast<uint8_t>(0) : ev.size;
            const bool ev_fl = is_pass ? false : (ev.is_free_lead != 0);
            const uint8_t tf = local_stats.record_event(ev.abs_seat, k_idx, sz, ev_fl);
            if (i >= start_idx) {
                win_tactical[i - start_idx] = tf;
            }
        }
        if (st_ptr == nullptr) {
            st_ptr = &local_stats;
        }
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

    // Right-aligned full-game history [128, 42] ([0:38] bit-exact v2 + [38:42] v3)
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
            const uint8_t sc = is_pass ? static_cast<uint8_t>(0) : ev.spent_ctrl_cards;
            const uint8_t tf = win_tactical[i];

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
            // Schema v3 columns [38:42]
            row[HIST_COL_IS_BEAT_PARTNER] = ((tf & HIST_TACTICAL_BEAT_PARTNER) != 0u) ? 1.0f : 0.0f;
            row[HIST_COL_IS_BEAT_OPP] = ((tf & HIST_TACTICAL_BEAT_OPP) != 0u) ? 1.0f : 0.0f;
            row[HIST_COL_IS_PASS_ON_OPP_NONBOMB] =
                ((tf & HIST_TACTICAL_PASS_ON_OPP_NONBOMB) != 0u) ? 1.0f : 0.0f;
            row[HIST_COL_SPENT_CTRL_CARDS] = static_cast<float>(sc) * 0.25f;
        }
    }

    // ---- Schema v3 State Extensions [586:606] (CNT_EQ5 [582:586] already populated above) ----
    int32_t min_opp_cnt = 0;
    if (next_cnt > 0 && prev_cnt > 0) {
        min_opp_cnt = (next_cnt < prev_cnt) ? next_cnt : prev_cnt;
    } else if (next_cnt > 0) {
        min_opp_cnt = next_cnt;
    } else if (prev_cnt > 0) {
        min_opp_cnt = prev_cnt;
    }
    const int32_t ctrl_opp_cnt = (lp_idx == 2) ? next_cnt : ((lp_idx == 4) ? prev_cnt : 0);

    out_state[STATE_COL_ANY_OPP_LE5] =
        ((next_cnt >= 1 && next_cnt <= 5) || (prev_cnt >= 1 && prev_cnt <= 5)) ? 1.0f : 0.0f;
    out_state[STATE_COL_CTRL_OPP_LE5] = (ctrl_opp_cnt >= 1 && ctrl_opp_cnt <= 5) ? 1.0f : 0.0f;
    out_state[STATE_COL_CTRL_OPP_LE3] = (ctrl_opp_cnt >= 1 && ctrl_opp_cnt <= 3) ? 1.0f : 0.0f;
    out_state[STATE_COL_PARTNER_LE5] = (partner_cnt >= 1 && partner_cnt <= 5) ? 1.0f : 0.0f;
    out_state[STATE_COL_PARTNER_IN_CTRL] = (lp_idx == 3) ? 1.0f : 0.0f;
    out_state[STATE_COL_MIN_OPP_CARDS] = static_cast<float>(min_opp_cnt) / 27.0f;
    out_state[STATE_COL_PARTNER_MINUS_OPP] = static_cast<float>(partner_cnt - min_opp_cnt) / 27.0f;

    // Hand-partition structure summary [593:600]
    uint8_t my_rank_cnt[NUM_LEVELS]{};
    uint16_t my_suit_mask[4]{};
    for (int s = 0; s < 4; ++s) {
        uint16_t sm = 0;
        const int base = s * NUM_LEVELS;
        for (int r = 0; r < NUM_LEVELS; ++r) {
            const int c = base + r;
            const uint8_t n = my_hand_54[c];
            if (n > 0 && c != static_cast<int>(w_idx)) {
                my_rank_cnt[r] = static_cast<uint8_t>(my_rank_cnt[r] + n);
                sm |= static_cast<uint16_t>(1u << r);
            }
        }
        my_suit_mask[s] = sm;
    }
    const int my_wilds = static_cast<int>(my_hand_54[w_idx]);
    const int my_bj = static_cast<int>(my_hand_54[BJ_CARD_IDX]);
    const int my_rj = static_cast<int>(my_hand_54[RJ_CARD_IDX]);

    const HandTurnEstimate hte =
        estimate_hand_turns(my_rank_cnt, my_bj, my_rj, my_wilds, hand_size, lvl_idx);

    int nat4 = 0;
    int nat5 = 0;
    int nat6p = 0;
    int triples_cnt = 0;
    int pairs_cnt = 0;
    bool has_wild_5p = false;
    bool has_wild_4p = false;
    for (int r = 0; r < NUM_LEVELS; ++r) {
        const int rc = static_cast<int>(my_rank_cnt[r]);
        if (rc == 2) {
            ++pairs_cnt;
        } else if (rc == 3) {
            ++triples_cnt;
        } else if (rc == 4) {
            ++nat4;
        } else if (rc == 5) {
            ++nat5;
        } else if (rc >= 6) {
            ++nat6p;
        }
        if (rc > 0) {
            if (rc + my_wilds >= 5) {
                has_wild_5p = true;
            }
            if (rc + my_wilds >= 4) {
                has_wild_4p = true;
            }
        }
    }
    const int has_fk = (my_bj == 2 && my_rj == 2) ? 1 : 0;

    int nat_sf = 0;
    int feas_sf = 0;
    for (int s = 0; s < 4; ++s) {
        const uint16_t sm = my_suit_mask[s];
        for (int win = 0; win < 10; ++win) {
            const int pc = std::popcount(static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[win]));
            if (pc >= 5) {
                ++nat_sf;
            }
            if (pc + my_wilds >= 5) {
                ++feas_sf;
            }
        }
    }

    const int tp_feas = std::min(triples_cnt + my_wilds, pairs_cnt + triples_cnt);

    int max_tier = 0;
    if (has_fk != 0) {
        max_tier = 5;
    } else if (nat6p > 0) {
        max_tier = 4;
    } else if (feas_sf > 0) {
        max_tier = 3;
    } else if (nat5 > 0 || has_wild_5p) {
        max_tier = 2;
    } else if (nat4 > 0 || has_wild_4p) {
        max_tier = 1;
    }

    const int eff_rj = (has_fk != 0) ? 0 : my_rj;
    const int eff_bj = (has_fk != 0) ? 0 : my_bj;
    const bool no_top_ctrl = (my_rj + my_bj + my_wilds == 0);
    const int plain_lvl = (my_rank_cnt[lvl_idx] < 4) ? static_cast<int>(my_rank_cnt[lvl_idx]) : 0;
    const double loose_low =
        std::max(0.0, static_cast<double>(hte.stranded_low_singles) - static_cast<double>(my_wilds));
    const double excess_singles = std::max(0.0, loose_low - 4.0);
    const double open_strength =
        3.8 * static_cast<double>(has_fk)
        + 1.6 * static_cast<double>(my_wilds)
        + 0.9 * static_cast<double>(eff_rj)
        + 0.45 * static_cast<double>(eff_bj)
        + (nat_sf > 0 ? 2.5 : 0.0)
        + 1.7 * static_cast<double>(nat4)
        + 2.8 * static_cast<double>(nat5)
        + 3.8 * static_cast<double>(nat6p)
        + 0.45 * static_cast<double>(plain_lvl)
        - 0.35 * excess_singles
        - (no_top_ctrl ? 0.50 : 0.0);

    const int total_bombs_sf = nat4 + nat5 + nat6p + has_fk + (feas_sf > 0 ? 1 : 0);

    out_state[STATE_COL_MY_EST_TURNS] = hte.est_turns / 15.0f;
    out_state[STATE_COL_MY_STRANDED_LOW_SINGLES] =
        static_cast<float>(hte.stranded_low_singles) / 15.0f;
    out_state[STATE_COL_MY_NAT_STRAIGHTS] =
        static_cast<float>(std::min(hte.nat_straights_extracted, 6)) / 6.0f;
    out_state[STATE_COL_MY_TRIPLE_PLUS_FEAS] =
        static_cast<float>(std::min(tp_feas, 6)) / 6.0f;
    out_state[STATE_COL_MY_TOTAL_BOMBS_SF] =
        static_cast<float>(std::min(total_bombs_sf, 6)) / 6.0f;
    out_state[STATE_COL_MY_MAX_BOMB_TIER] = static_cast<float>(max_tier) / 5.0f;
    out_state[STATE_COL_MY_OPEN_STRENGTH] = static_cast<float>(open_strength) / 10.0f;

    // Unseen high cards & full-game tempo [600:606]
    const int abs_self = abs_seat_from_rel(my_seat, 0);
    const int abs_next = abs_seat_from_rel(my_seat, 1);
    const int abs_part = abs_seat_from_rel(my_seat, 2);
    const int abs_prev = abs_seat_from_rel(my_seat, 3);

    const int team_fl =
        static_cast<int>(st.free_leads_taken[abs_self]) + static_cast<int>(st.free_leads_taken[abs_part]);
    const int total_fl =
        team_fl + static_cast<int>(st.free_leads_taken[abs_next]) + static_cast<int>(st.free_leads_taken[abs_prev]);
    const float team_ctrl_ratio =
        (total_fl > 0)
            ? static_cast<float>(static_cast<double>(team_fl) / static_cast<double>(total_fl))
            : 0.5f;

    const int opp_bombs_played =
        static_cast<int>(st.bomb4_plays[abs_next]) +
        static_cast<int>(st.bomb5p_plays[abs_next]) +
        static_cast<int>(st.sf_plays[abs_next]) +
        static_cast<int>(st.fk_plays[abs_next]) +
        static_cast<int>(st.bomb4_plays[abs_prev]) +
        static_cast<int>(st.bomb5p_plays[abs_prev]) +
        static_cast<int>(st.sf_plays[abs_prev]) +
        static_cast<int>(st.fk_plays[abs_prev]);

    out_state[STATE_COL_UNSEEN_JOKERS] = static_cast<float>(unseen_jokers) * 0.25f;
    out_state[STATE_COL_UNSEEN_LEVEL_CARDS] = static_cast<float>(unseen_lvl_cards) * 0.125f;
    out_state[STATE_COL_TOTAL_EVENTS_NORM] = static_cast<float>(std::min(n_hist, 160)) / 128.0f;
    out_state[STATE_COL_EVENTS_GT64] = (n_hist > 64) ? 1.0f : 0.0f;
    out_state[STATE_COL_TEAM_CTRL_RATIO] = team_ctrl_ratio;
    out_state[STATE_COL_OPP_BOMBS_PLAYED] = static_cast<float>(std::min(opp_bombs_played, 6)) / 6.0f;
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
    float* out_actions,
    int8_t last_player_rel
) noexcept {
    if (num_actions <= 0 || actions == nullptr) {
        return;
    }

    const uint8_t* lvl_rank_row = LEVEL_RANK_STRENGTH[lvl_idx];
    const uint8_t w_idx = wild_card_idx(lvl_idx);

    // Precompute before-hand natural/wild bombs, hand-structure counts, straight windows, control cards, and turns.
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

    const HandTurnEstimate before_hte = estimate_hand_turns(
        hand.nat_rank_cnt,
        static_cast<int>(hand.bj_cnt),
        static_cast<int>(hand.rj_cnt),
        before_wilds,
        static_cast<int>(hand.total),
        lvl_idx
    );
    const float est_before = before_hte.est_turns;
    const float est_before_div15 = est_before / 15.0f;
    const float strand_before = static_cast<float>(before_hte.stranded_low_singles);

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
    bool has_any_bomb_legal = false;
    if (!is_free_lead_ctx) {
        bool has_any_nonpass = false;
        bool has_any_nonbomb_nonpass = false;
        for (int i = 0; i < num_actions; ++i) {
            const uint8_t k = actions[i].kind;
            if (k != KIND_PASS_IDX) {
                has_any_nonpass = true;
                if (k < ACTION_KIND_DIM && IS_BOMB_KIND_LUT[k]) {
                    has_any_bomb_legal = true;
                } else {
                    has_any_nonbomb_nonpass = true;
                }
            }
        }
        only_bomb_response = has_any_nonpass && !has_any_nonbomb_nonpass;
    }

    const int lp_idx =
        (is_free_lead_ctx || last_player_rel < 0 || last_player_rel > 3)
            ? 0
            : (static_cast<int>(last_player_rel) + 1);
    const int32_t ctrl_opp_cnt = (lp_idx == 2) ? next_cnt : ((lp_idx == 4) ? prev_cnt : 0);
    const bool ctrl_opp_le5 = (!is_free_lead_ctx) && (ctrl_opp_cnt >= 1 && ctrl_opp_cnt <= 5);

    const int32_t total_played_ctx =
        108 - (public_counts_rel[0] + next_cnt + partner_cnt + prev_cnt);
    int32_t min_opp_cnt_act = 27;
    if (next_cnt > 0 && prev_cnt > 0) {
        min_opp_cnt_act = (next_cnt < prev_cnt) ? next_cnt : prev_cnt;
    } else if (next_cnt > 0) {
        min_opp_cnt_act = next_cnt;
    } else if (prev_cnt > 0) {
        min_opp_cnt_act = prev_cnt;
    }
    const bool early_non_urgent = (total_played_ctx < 32 && min_opp_cnt_act > 8);
    const bool partner_in_ctrl = (!is_free_lead_ctx) && (lp_idx == 3);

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

        uint8_t after_rc[NUM_LEVELS];
        int wild_bomb4p_after = 0;
        int after_single_ranks = 0;
        int after_pair_ranks = 0;
        int after_triple_ranks = 0;
        uint16_t after_rank_mask = 0;
        for (int r = 0; r < NUM_LEVELS; ++r) {
            const int ac = static_cast<int>(hand.nat_rank_cnt[r]) - static_cast<int>(dec_rank[r]);
            after_rc[r] = static_cast<uint8_t>(ac > 0 ? ac : 0);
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

        // ---- Schema v3 Action Extensions [128:144] ----
        const HandTurnEstimate after_hte = is_pass
            ? before_hte
            : estimate_hand_turns(after_rc, after_bj, after_rj, after_wilds, after_total, lvl_idx);
        const float est_after = after_hte.est_turns;
        const float strand_after = static_cast<float>(after_hte.stranded_low_singles);

        row[ACTION_COL_EST_TURNS_BEFORE] = est_before_div15;
        row[ACTION_COL_EST_TURNS_AFTER] = est_after / 15.0f;
        row[ACTION_COL_DELTA_EST_TURNS] = (est_before - est_after) / 5.0f;
        row[ACTION_COL_STRANDED_LOW_SINGLES_AFTER] = strand_after / 15.0f;
        row[ACTION_COL_DELTA_STRANDED_LOW_SINGLES] = (strand_before - strand_after) / 5.0f;

        const bool has_after_bomb =
            ((nat4_after + nat5p_after + feasible_sf_after) > 0) || (fk_after != 0);
        const bool can_finish_2t =
            is_finishing ||
            (est_after <= 1.01f) ||
            ((est_after <= 2.01f) && (has_after_bomb || (after_ctrl >= 1)));
        row[ACTION_COL_AFTER_CAN_FINISH_2TURNS] = can_finish_2t ? 1.0f : 0.0f;

        if (is_free_lead_ctx && IS_FIVE_PLUS_NONBOMB_LUT[kind]) {
            row[ACTION_COL_IS_5PLUS_NONBOMB_FREE_LEAD] = 1.0f;
        }

        if (ctrl_opp_le5) {
            if (is_pass) {
                row[ACTION_COL_IS_PASS_WHEN_CTRL_OPP_LE5] = 1.0f;
                if (has_any_bomb_legal) {
                    row[ACTION_COL_IS_PASS_CTRL_OPP_LE5_HAVE_BOMB] = 1.0f;
                }
            }
            if (is_bomb_family) {
                row[ACTION_COL_IS_BOMB_INTERCEPT_CTRL_OPP_LE5] = 1.0f;
            }
        }

        if (early_non_urgent && is_bomb_family) {
            row[ACTION_COL_IS_BOMB_EARLY_NON_URGENT] = 1.0f;
        }

        float bomb_tier = 0.0f;
        if (is_rank_bomb) {
            if (card_count <= 4) {
                bomb_tier = 0.25f;
            } else if (card_count == 5) {
                bomb_tier = 0.45f;
            } else {
                bomb_tier = 0.85f;
            }
        } else if (kind == KIND_STRAIGHT_FLUSH_IDX) {
            bomb_tier = 0.65f;
        } else if (kind == KIND_FOUR_KINGS_IDX) {
            bomb_tier = 1.0f;
        }
        row[ACTION_COL_BOMB_TIER_NORM] = bomb_tier;

        if (is_free_lead_ctx && partner_cnt >= 1 && partner_cnt <= 5) {
            if (non_pass && !is_bomb_family && card_count == partner_cnt && norm_str <= 0.45f) {
                row[ACTION_COL_FREE_LEAD_MATCH_PARTNER_LOW] = 1.0f;
            }
        }
        if (partner_in_ctrl) {
            if (non_pass) {
                row[ACTION_COL_IS_OVERRIDE_PARTNER_CTRL] = 1.0f;
            }
            if (partner_cnt >= 1 && partner_cnt <= 5 && is_pass) {
                row[ACTION_COL_PASS_PRESERVE_PARTNER_LE5] = 1.0f;
            }
        }
        if (is_free_lead_ctx && next_cnt >= 1 && next_cnt <= 5) {
            if (non_pass && card_count != next_cnt) {
                row[ACTION_COL_FREE_LEAD_BLOCK_NEXT_OPP_LE5] = 1.0f;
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
    const int8_t last_player_rel =
        (fl || table.trick.greater_pos < 0)
            ? static_cast<int8_t>(-1)
            : static_cast<int8_t>(rel_seat_from_abs(static_cast<uint8_t>(table.trick.greater_pos), seat));
    encode_actions_raw(
        table.hands[seat],
        table.lvl_idx,
        table.legal_actions.items.data(),
        table.legal_actions.size(),
        public_counts_rel,
        fl,
        fl ? static_cast<uint8_t>(KIND_PASS_IDX) : table.trick.kind,
        out_actions,
        last_player_rel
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
    float* out_bombs_15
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
        int tot_s = 0;

        for (int s = 0; s < 4; ++s) {
            uint16_t sm = 0;
            const int base = s * NUM_LEVELS;
            for (int r = 0; r < NUM_LEVELS; ++r) {
                const int c = base + r;
                const uint8_t n = h[c];
                if (n > 0) {
                    tot_s += static_cast<int>(n);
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
            tot_s += static_cast<int>(bj);
            const uint8_t cat = cat_lut[BJ_CARD_IDX];
            counts[i][cat] += static_cast<int>(bj);
            unseen_total[cat] += static_cast<int>(bj);
        }
        if (rj > 0) {
            tot_s += static_cast<int>(rj);
            const uint8_t cat = cat_lut[RJ_CARD_IDX];
            counts[i][cat] += static_cast<int>(rj);
            unseen_total[cat] += static_cast<int>(rj);
        }

        write_belief_seat_threats(
            rank_cnt,
            suit_mask,
            static_cast<int>(h[w_idx]),
            static_cast<int>(bj),
            static_cast<int>(rj),
            tot_s,
            lvl_idx,
            i,
            out_bombs_15
        );
    }

    write_belief_normalized(counts, unseen_total, out_dist_3x16, out_mask_16);
}

void encode_belief_targets(
    const FastTable& table,
    uint8_t seat,
    float* out_dist_3x16,
    float* out_mask_16,
    float* out_bombs_15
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

        write_belief_seat_threats(
            h.nat_rank_cnt,
            h.suit_mask,
            static_cast<int>(h.wild_cnt),
            static_cast<int>(h.bj_cnt),
            static_cast<int>(h.rj_cnt),
            static_cast<int>(h.total),
            table.lvl_idx,
            i,
            out_bombs_15
        );
    }

    write_belief_normalized(counts, unseen_total, out_dist_3x16, out_mask_16);
}

namespace {

inline constexpr uint8_t SP_WINDOWS_LOCAL[12][3] = {
    {12, 0, 1}, {0, 1, 2}, {1, 2, 3}, {2, 3, 4},
    {3, 4, 5}, {4, 5, 6}, {5, 6, 7}, {6, 7, 8},
    {7, 8, 9}, {8, 9, 10}, {9, 10, 11}, {10, 11, 12},
};

inline constexpr uint8_t ST_WINDOWS_LOCAL[13][2] = {
    {12, 0}, {0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 6},
    {6, 7}, {7, 8}, {8, 9}, {9, 10}, {10, 11}, {11, 12},
};

struct HandStructMetrics {
    float est_turns = 0.0f;
    int stranded_low_singles = 0;
    int nat_straights = 0;
    int tp_feas = 0;
    int total_bombs_sf = 0;
    int max_bomb_tier = 0;
    double open_strength = 0.0;
};

inline HandStructMetrics compute_hand_struct_metrics(
    const HandState& h,
    uint8_t lvl_idx
) noexcept {
    HandStructMetrics m{};
    if (h.total == 0) {
        return m;
    }
    const int w = static_cast<int>(h.wild_cnt);
    const int bj = static_cast<int>(h.bj_cnt);
    const int rj = static_cast<int>(h.rj_cnt);

    const HandTurnEstimate hte =
        estimate_hand_turns(h.nat_rank_cnt, bj, rj, w, static_cast<int>(h.total), lvl_idx);
    m.est_turns = hte.est_turns;
    m.stranded_low_singles = hte.stranded_low_singles;
    m.nat_straights = hte.nat_straights_extracted;

    int nat4 = 0, nat5 = 0, nat6p = 0, triples_cnt = 0, pairs_cnt = 0;
    bool has_wild_5p = false, has_wild_4p = false;
    for (int r = 0; r < NUM_LEVELS; ++r) {
        const int rc = static_cast<int>(h.nat_rank_cnt[r]);
        if (rc == 2) ++pairs_cnt;
        else if (rc == 3) ++triples_cnt;
        else if (rc == 4) ++nat4;
        else if (rc == 5) ++nat5;
        else if (rc >= 6) ++nat6p;
        if (rc > 0) {
            if (rc + w >= 5) has_wild_5p = true;
            if (rc + w >= 4) has_wild_4p = true;
        }
    }
    const int has_fk = (bj == 2 && rj == 2) ? 1 : 0;

    int nat_sf = 0, feas_sf = 0;
    for (int s = 0; s < 4; ++s) {
        const uint16_t sm = h.suit_mask[s];
        for (int win = 0; win < 10; ++win) {
            const int pc = std::popcount(static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[win]));
            if (pc >= 5) ++nat_sf;
            if (pc + w >= 5) ++feas_sf;
        }
    }

    m.tp_feas = std::min(triples_cnt + w, pairs_cnt + triples_cnt);
    if (has_fk != 0) m.max_bomb_tier = 5;
    else if (nat6p > 0) m.max_bomb_tier = 4;
    else if (feas_sf > 0) m.max_bomb_tier = 3;
    else if (nat5 > 0 || has_wild_5p) m.max_bomb_tier = 2;
    else if (nat4 > 0 || has_wild_4p) m.max_bomb_tier = 1;

    const int eff_rj = (has_fk != 0) ? 0 : rj;
    const int eff_bj = (has_fk != 0) ? 0 : bj;
    const bool no_top_ctrl = (rj + bj + w == 0);
    const int plain_lvl = (h.nat_rank_cnt[lvl_idx] < 4) ? static_cast<int>(h.nat_rank_cnt[lvl_idx]) : 0;
    const double loose_low = std::max(0.0, static_cast<double>(hte.stranded_low_singles) - static_cast<double>(w));
    const double excess_singles = std::max(0.0, loose_low - 4.0);
    m.open_strength =
        3.8 * static_cast<double>(has_fk)
        + 1.6 * static_cast<double>(w)
        + 0.9 * static_cast<double>(eff_rj)
        + 0.45 * static_cast<double>(eff_bj)
        + (nat_sf > 0 ? 2.5 : 0.0)
        + 1.7 * static_cast<double>(nat4)
        + 2.8 * static_cast<double>(nat5)
        + 3.8 * static_cast<double>(nat6p)
        + 0.45 * static_cast<double>(plain_lvl)
        - 0.35 * excess_singles
        - (no_top_ctrl ? 0.50 : 0.0);

    m.total_bombs_sf = nat4 + nat5 + nat6p + has_fk + (feas_sf > 0 ? 1 : 0);
    return m;
}

inline int action_bomb_tier_from_meta(uint8_t kind, uint8_t size) noexcept {
    if (kind == KIND_FOUR_KINGS_IDX) return 5;
    if (kind == KIND_STRAIGHT_FLUSH_IDX) return 3;
    if (kind == KIND_BOMB_IDX) {
        if (size >= 6) return 4;
        if (size == 5) return 2;
        return 1;
    }
    return 0;
}

}  // namespace

void encode_shared_partner_features(
    const FastTable& table,
    uint8_t seat,
    float* out_partner_state_132,
    float* out_partner_belief_21,
    float* out_action_synergy_Nx16
) noexcept {
    const uint8_t lvl_idx = table.lvl_idx;
    const uint8_t w_idx = wild_card_idx(lvl_idx);
    const int abs_self = abs_seat_from_rel(seat, 0);
    const int abs_next = abs_seat_from_rel(seat, 1);
    const int abs_part = abs_seat_from_rel(seat, 2);
    const int abs_prev = abs_seat_from_rel(seat, 3);

    const HandState& my_h = table.hands[abs_self];
    const HandState& part_h = table.hands[abs_part];
    const HandState& next_h = table.hands[abs_next];
    const HandState& prev_h = table.hands[abs_prev];

    // 1. Exact partner belief ground-truth [21]: 16 category fractions + 5 threats
    if (out_partner_belief_21 != nullptr) {
        std::memset(out_partner_belief_21, 0, static_cast<size_t>(PARTNER_BELIEF_GT_DIM) * sizeof(float));
        int part_cat[BELIEF_CATS]{};
        int unseen_cat[BELIEF_CATS]{};
        for (int r = 0; r < NUM_LEVELS; ++r) {
            part_cat[r] = static_cast<int>(part_h.nat_rank_cnt[r]);
            unseen_cat[r] = part_cat[r]
                + static_cast<int>(next_h.nat_rank_cnt[r])
                + static_cast<int>(prev_h.nat_rank_cnt[r]);
        }
        part_cat[13] = static_cast<int>(part_h.wild_cnt);
        unseen_cat[13] = part_cat[13] + static_cast<int>(next_h.wild_cnt) + static_cast<int>(prev_h.wild_cnt);
        part_cat[14] = static_cast<int>(part_h.bj_cnt);
        unseen_cat[14] = part_cat[14] + static_cast<int>(next_h.bj_cnt) + static_cast<int>(prev_h.bj_cnt);
        part_cat[15] = static_cast<int>(part_h.rj_cnt);
        unseen_cat[15] = part_cat[15] + static_cast<int>(next_h.rj_cnt) + static_cast<int>(prev_h.rj_cnt);

        for (int c = 0; c < BELIEF_CATS; ++c) {
            if (unseen_cat[c] > 0) {
                out_partner_belief_21[PARTNER_BELIEF_OFFSET_CAT_FRAC + c] =
                    static_cast<float>(part_cat[c]) / static_cast<float>(unseen_cat[c]);
            }
        }
        float tmp_bombs_15[BELIEF_BOMB_DIM]{};
        write_belief_seat_threats(
            part_h.nat_rank_cnt,
            part_h.suit_mask,
            static_cast<int>(part_h.wild_cnt),
            static_cast<int>(part_h.bj_cnt),
            static_cast<int>(part_h.rj_cnt),
            static_cast<int>(part_h.total),
            lvl_idx,
            1,
            tmp_bombs_15
        );
        for (int t = 0; t < 5; ++t) {
            out_partner_belief_21[PARTNER_BELIEF_OFFSET_THREATS + t] = tmp_bombs_15[t * BELIEF_SEATS + 1];
        }
    }

    if (out_partner_state_132 == nullptr && out_action_synergy_Nx16 == nullptr) {
        return;
    }

    // 2. Partner & Self structural metrics + Opponent unseen pool bounds
    const HandStructMetrics my_m = compute_hand_struct_metrics(my_h, lvl_idx);
    const HandStructMetrics part_m = compute_hand_struct_metrics(part_h, lvl_idx);
    const bool part_active = (part_h.total > 0);

    // Build exact opp_unseen (next_h + prev_h)
    uint8_t opp_nat_rank[NUM_LEVELS]{};
    uint16_t opp_suit_mask[4]{};
    int opp_wild = static_cast<int>(next_h.wild_cnt) + static_cast<int>(prev_h.wild_cnt);
    int opp_bj = static_cast<int>(next_h.bj_cnt) + static_cast<int>(prev_h.bj_cnt);
    int opp_rj = static_cast<int>(next_h.rj_cnt) + static_cast<int>(prev_h.rj_cnt);
    for (int s = 0; s < 4; ++s) {
        uint16_t sm = 0;
        const int base = s * NUM_LEVELS;
        for (int r = 0; r < NUM_LEVELS; ++r) {
            const int cid = base + r;
            const int cnt = static_cast<int>(next_h.cnt[cid]) + static_cast<int>(prev_h.cnt[cid]);
            if (cnt > 0 && cid != static_cast<int>(w_idx)) {
                opp_nat_rank[r] = static_cast<uint8_t>(opp_nat_rank[r] + cnt);
                sm |= static_cast<uint16_t>(1u << r);
            }
        }
        opp_suit_mask[s] = sm;
    }

    // Opp level-aligned rank counts [15] and suffix higher counts [15]
    int opp_lvl_rank_cnt[15]{};
    for (int r = 0; r < NUM_LEVELS; ++r) {
        opp_lvl_rank_cnt[LEVEL_RANK_STRENGTH[lvl_idx][r]] += static_cast<int>(opp_nat_rank[r]);
    }
    opp_lvl_rank_cnt[12] += opp_wild;
    opp_lvl_rank_cnt[13] = opp_bj;
    opp_lvl_rank_cnt[14] = opp_rj;

    int opp_higher_by_lvl_rank[15]{};
    int run_hi = 0;
    for (int s = 14; s >= 0; --s) {
        opp_higher_by_lvl_rank[s] = run_hi;
        run_hi += opp_lvl_rank_cnt[s];
    }
    int opp_higher_by_nat_rank[NUM_LEVELS]{};
    int run_nat_hi = 0;
    for (int r = NUM_LEVELS - 1; r >= 0; --r) {
        opp_higher_by_nat_rank[r] = (r == ACE_RANK_IDX) ? 0 : (run_nat_hi + opp_wild);
        run_nat_hi += static_cast<int>(opp_nat_rank[r]);
    }

    // Opp deterministic max possible bomb tier & alive SF windows
    const bool opp_can_fk = (opp_bj == 2 && opp_rj == 2);
    int opp_alive_sf = 0;
    for (int s = 0; s < 4; ++s) {
        const uint16_t sm = opp_suit_mask[s];
        for (int win = 0; win < 10; ++win) {
            if (std::popcount(static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[win])) + opp_wild >= 5) {
                ++opp_alive_sf;
            }
        }
    }
    int opp_max_rank_bomb = 0;
    for (int r = 0; r < NUM_LEVELS; ++r) {
        const int rc = static_cast<int>(opp_nat_rank[r]);
        if (rc > 0) {
            const int tot = rc + opp_wild;
            if (tot > opp_max_rank_bomb) {
                opp_max_rank_bomb = tot;
            }
        }
    }
    int opp_max_bomb_tier = 0;
    if (opp_can_fk) opp_max_bomb_tier = 5;
    else if (opp_max_rank_bomb >= 6) opp_max_bomb_tier = 4;
    else if (opp_alive_sf > 0) opp_max_bomb_tier = 3;
    else if (opp_max_rank_bomb >= 5) opp_max_bomb_tier = 2;
    else if (opp_max_rank_bomb >= 4) opp_max_bomb_tier = 1;

    // 3. Partner per-kind non-bomb strength bitmasks + bomb key range + exact 1-turn finish moves
    uint16_t part_kind_mask[8]{};  // indexed by kind 1..7 (bit = strength in 0..14)
    uint32_t part_min_bomb_key = 0xFFFFFFFFu;
    uint32_t part_max_bomb_key = 0u;
    bool part_has_any_bomb = false;

    if (part_active) {
        const int pw = static_cast<int>(part_h.wild_cnt);
        uint16_t part_nat_mask = 0;
        for (int r = 0; r < NUM_LEVELS; ++r) {
            const int rc = static_cast<int>(part_h.nat_rank_cnt[r]);
            const int ls = static_cast<int>(LEVEL_RANK_STRENGTH[lvl_idx][r]);
            if (rc > 0) {
                part_nat_mask |= static_cast<uint16_t>(1u << r);
                part_kind_mask[KIND_SINGLE_IDX] |= static_cast<uint16_t>(1u << ls);
            }
            if (rc + pw >= 2 && (rc > 0 || r == static_cast<int>(lvl_idx))) {
                part_kind_mask[KIND_PAIR_IDX] |= static_cast<uint16_t>(1u << ls);
            }
            if (rc + pw >= 3 && (rc > 0 || pw >= 3)) {
                part_kind_mask[KIND_TRIPLE_IDX] |= static_cast<uint16_t>(1u << ls);
                // Check if another rank can form a pair using remaining wilds
                const int need_t = (3 > rc) ? (3 - rc) : 0;
                const int rem_w = pw - need_t;
                bool has_pair_kick = (part_h.bj_cnt >= 2 || part_h.rj_cnt >= 2);
                for (int rp = 0; rp < NUM_LEVELS && !has_pair_kick; ++rp) {
                    if (rp == r) continue;
                    const int cp = static_cast<int>(part_h.nat_rank_cnt[rp]);
                    if (cp >= 2 || (cp >= 1 && rem_w >= 1) || (rem_w >= 2)) {
                        has_pair_kick = true;
                    }
                }
                if (has_pair_kick) {
                    part_kind_mask[KIND_TRIPLE_PLUS_IDX] |= static_cast<uint16_t>(1u << ls);
                }
            }
            if (rc > 0 && rc + pw >= 4) {
                const int max_sz = std::min(10, rc + pw);
                for (int sz = 4; sz <= max_sz; ++sz) {
                    const uint32_t bk = bomb_beat_key(KIND_BOMB_IDX, static_cast<uint8_t>(sz), static_cast<uint8_t>(r), lvl_idx);
                    part_has_any_bomb = true;
                    if (bk < part_min_bomb_key) part_min_bomb_key = bk;
                    if (bk > part_max_bomb_key) part_max_bomb_key = bk;
                }
            }
        }
        if (pw > 0) {
            part_kind_mask[KIND_SINGLE_IDX] |= static_cast<uint16_t>(1u << 12);
        }
        if (part_h.bj_cnt >= 1) part_kind_mask[KIND_SINGLE_IDX] |= static_cast<uint16_t>(1u << 13);
        if (part_h.rj_cnt >= 1) part_kind_mask[KIND_SINGLE_IDX] |= static_cast<uint16_t>(1u << 14);
        if (part_h.bj_cnt >= 2) part_kind_mask[KIND_PAIR_IDX] |= static_cast<uint16_t>(1u << 13);
        if (part_h.rj_cnt >= 2) part_kind_mask[KIND_PAIR_IDX] |= static_cast<uint16_t>(1u << 14);

        // Straight [3..12]
        for (int w = 0; w < 10; ++w) {
            if (std::popcount(static_cast<uint16_t>(part_nat_mask & FLUSH_WINDOW_MASK[w])) + pw >= 5) {
                part_kind_mask[KIND_STRAIGHT_IDX] |= static_cast<uint16_t>(1u << (w + 3));
            }
        }
        // StraightPair [1..12]
        for (int w = 0; w < 12; ++w) {
            int need = 0;
            for (int k = 0; k < 3; ++k) {
                const int c = static_cast<int>(part_h.nat_rank_cnt[SP_WINDOWS_LOCAL[w][k]]);
                if (c < 2) need += (2 - c);
            }
            if (need <= pw) {
                part_kind_mask[KIND_STRAIGHT_PAIR_IDX] |= static_cast<uint16_t>(1u << (w + 1));
            }
        }
        // StraightTriple [0..12]
        for (int w = 0; w < 13; ++w) {
            int need = 0;
            for (int k = 0; k < 2; ++k) {
                const int c = static_cast<int>(part_h.nat_rank_cnt[ST_WINDOWS_LOCAL[w][k]]);
                if (c < 3) need += (3 - c);
            }
            if (need <= pw) {
                part_kind_mask[KIND_STRAIGHT_TRIPLE_IDX] |= static_cast<uint16_t>(1u << w);
            }
        }
        // StraightFlush & FourKings bomb keys
        for (int s = 0; s < 4; ++s) {
            const uint16_t sm = part_h.suit_mask[s];
            for (int w = 0; w < 10; ++w) {
                if (std::popcount(static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[w])) + pw >= 5) {
                    const uint32_t bk = bomb_beat_key(
                        KIND_STRAIGHT_FLUSH_IDX, 5, static_cast<uint8_t>(w + 3), lvl_idx
                    );
                    part_has_any_bomb = true;
                    if (bk < part_min_bomb_key) part_min_bomb_key = bk;
                    if (bk > part_max_bomb_key) part_max_bomb_key = bk;
                }
            }
        }
        if (part_h.bj_cnt == 2 && part_h.rj_cnt == 2) {
            const uint32_t bk = bomb_beat_key(KIND_FOUR_KINGS_IDX, 4, RJ_RANK_IDX, lvl_idx);
            part_has_any_bomb = true;
            if (bk < part_min_bomb_key) part_min_bomb_key = bk;
            if (bk > part_max_bomb_key) part_max_bomb_key = bk;
        }
    }

    // Exact 1-turn finishing moves for partner when partner.total <= 10
    CompactAction part_finish_acts[32]{};
    int part_finish_cnt = 0;
    if (part_active && part_h.total <= 10) {
        ActionList tmp_al;
        generate_canonical_actions(part_h, lvl_idx, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, tmp_al);
        for (int i = 0; i < tmp_al.size() && part_finish_cnt < 32; ++i) {
            if (tmp_al[i].n_cards == part_h.total) {
                part_finish_acts[part_finish_cnt++] = tmp_al[i];
            }
        }
    }
    const bool part_can_finish_1t = (part_finish_cnt > 0);
    const bool part_can_finish_2t = part_active && (part_can_finish_1t || part_m.est_turns <= 2.0f);

    // Helper: check if partner can beat (kind, rank, size) with non-bomb, plus min strength gap
    auto partner_beats_nonbomb = [&](uint8_t k, uint8_t r, uint8_t sz, float& out_gap) noexcept -> bool {
        out_gap = 0.0f;
        if (!part_active || k == KIND_PASS_IDX || IS_BOMB_KIND_LUT[k]) {
            return false;
        }
        if (k == KIND_STRAIGHT_IDX && sz != 5) return false;
        if (k == KIND_TRIPLE_PLUS_IDX && sz != 5) return false;
        if ((k == KIND_STRAIGHT_PAIR_IDX || k == KIND_STRAIGHT_TRIPLE_IDX) && sz != 6) return false;
        const int str = IS_SEQUENCE_KIND_LUT[k]
            ? static_cast<int>(r)
            : static_cast<int>(LEVEL_RANK_STRENGTH[lvl_idx][r]);
        if (str < 0 || str >= 15) {
            return false;
        }
        const uint16_t hi_mask = static_cast<uint16_t>(
            part_kind_mask[k] & static_cast<uint16_t>(~((1u << (str + 1)) - 1u))
        );
        if (hi_mask == 0) {
            return false;
        }
        const int min_beat = std::countr_zero(hi_mask);
        out_gap = static_cast<float>(min_beat - str) / 14.0f;
        return true;
    };

    // Current trick answerability by partner
    bool part_beats_trick_nb = false;
    bool part_beats_trick_bomb = false;
    bool part_beats_trick_bomb_only = false;
    if (!table.trick.is_free_lead && table.trick.kind != KIND_PASS_IDX && part_active) {
        float dummy_gap = 0.0f;
        part_beats_trick_nb = partner_beats_nonbomb(
            table.trick.kind, table.trick.rank, table.trick.size, dummy_gap
        );
        if (part_has_any_bomb) {
            if (!IS_BOMB_KIND_LUT[table.trick.kind]) {
                part_beats_trick_bomb = true;
            } else {
                const uint32_t tk = bomb_beat_key(
                    table.trick.kind, table.trick.size, table.trick.rank, lvl_idx
                );
                part_beats_trick_bomb = (part_max_bomb_key > tk);
            }
        }
        part_beats_trick_bomb_only = (!part_beats_trick_nb && part_beats_trick_bomb);
    }

    // 4. Write Partner State Vector [132]
    if (out_partner_state_132 != nullptr) {
        std::memset(out_partner_state_132, 0, static_cast<size_t>(PARTNER_STATE_DIM) * sizeof(float));
        const uint8_t* perm = LEVEL_PERMS[lvl_idx];
        for (int c = 0; c < CARD_DIM; ++c) {
            out_partner_state_132[PARTNER_STATE_OFFSET_HAND_NAT + c] =
                static_cast<float>(part_h.cnt[c]) * 0.5f;
            out_partner_state_132[PARTNER_STATE_OFFSET_HAND_LVL + c] =
                static_cast<float>(part_h.cnt[perm[c]]) * 0.5f;
        }

        const int part_jokers = static_cast<int>(part_h.bj_cnt) + static_cast<int>(part_h.rj_cnt);
        const int part_lvl_cards = static_cast<int>(part_h.nat_rank_cnt[lvl_idx]) + static_cast<int>(part_h.wild_cnt);
        const int my_ctrl = static_cast<int>(my_h.bj_cnt) + static_cast<int>(my_h.rj_cnt)
            + static_cast<int>(my_h.nat_rank_cnt[lvl_idx]) + static_cast<int>(my_h.wild_cnt);
        const int part_ctrl = part_jokers + part_lvl_cards;
        const int opp_ctrl = opp_bj + opp_rj + static_cast<int>(opp_nat_rank[lvl_idx]) + opp_wild;

        out_partner_state_132[PARTNER_STATE_COL_WILD_COUNT] = static_cast<float>(part_h.wild_cnt) * 0.5f;
        out_partner_state_132[PARTNER_STATE_COL_EST_TURNS] = part_m.est_turns / 15.0f;
        out_partner_state_132[PARTNER_STATE_COL_STRANDED_LOW_SINGLES] =
            static_cast<float>(part_m.stranded_low_singles) / 15.0f;
        out_partner_state_132[PARTNER_STATE_COL_NAT_STRAIGHTS] =
            static_cast<float>(std::min(part_m.nat_straights, 6)) / 6.0f;
        out_partner_state_132[PARTNER_STATE_COL_TRIPLE_PLUS_FEAS] =
            static_cast<float>(std::min(part_m.tp_feas, 6)) / 6.0f;
        out_partner_state_132[PARTNER_STATE_COL_TOTAL_BOMBS_SF] =
            static_cast<float>(std::min(part_m.total_bombs_sf, 6)) / 6.0f;
        out_partner_state_132[PARTNER_STATE_COL_MAX_BOMB_TIER] =
            static_cast<float>(part_m.max_bomb_tier) / 5.0f;
        out_partner_state_132[PARTNER_STATE_COL_OPEN_STRENGTH] =
            static_cast<float>(part_m.open_strength) / 10.0f;
        out_partner_state_132[PARTNER_STATE_COL_JOKERS] = static_cast<float>(part_jokers) * 0.25f;
        out_partner_state_132[PARTNER_STATE_COL_LEVEL_CARDS] = static_cast<float>(part_lvl_cards) * 0.125f;
        out_partner_state_132[PARTNER_STATE_COL_CAN_FINISH_1TURN] = part_can_finish_1t ? 1.0f : 0.0f;
        out_partner_state_132[PARTNER_STATE_COL_CAN_FINISH_2TURNS] = part_can_finish_2t ? 1.0f : 0.0f;

        const float turns_diff = part_active
            ? std::clamp((my_m.est_turns - part_m.est_turns) / 10.0f, -1.0f, 1.0f)
            : 0.0f;
        const float min_team_turns = part_active
            ? std::min(my_m.est_turns, part_m.est_turns)
            : my_m.est_turns;
        const int team_max_bomb_tier = std::max(my_m.max_bomb_tier, part_m.max_bomb_tier);
        const bool team_unbeatable_bomb = (team_max_bomb_tier > opp_max_bomb_tier)
            || (my_m.max_bomb_tier == 5 || part_m.max_bomb_tier == 5);
        const bool perfect_info_endgame = (next_h.total == 0 || prev_h.total == 0);

        out_partner_state_132[PARTNER_STATE_COL_TURNS_DIFF] = turns_diff;
        out_partner_state_132[PARTNER_STATE_COL_MIN_TEAM_TURNS] = min_team_turns / 15.0f;
        out_partner_state_132[PARTNER_STATE_COL_TEAM_BOMBS_SF] =
            static_cast<float>(std::min(my_m.total_bombs_sf + part_m.total_bombs_sf, 8)) / 8.0f;
        out_partner_state_132[PARTNER_STATE_COL_TEAM_CTRL_ADV] =
            std::clamp(static_cast<float>((my_ctrl + part_ctrl) - opp_ctrl) / 12.0f, -1.0f, 1.0f);
        out_partner_state_132[PARTNER_STATE_COL_OPP_CAN_FK] = opp_can_fk ? 1.0f : 0.0f;
        out_partner_state_132[PARTNER_STATE_COL_OPP_MAX_BOMB_TIER] =
            static_cast<float>(opp_max_bomb_tier) / 5.0f;
        out_partner_state_132[PARTNER_STATE_COL_TEAM_UNBEATABLE_BOMB] = team_unbeatable_bomb ? 1.0f : 0.0f;
        out_partner_state_132[PARTNER_STATE_COL_OPP_ALIVE_SF_WIN] =
            static_cast<float>(std::min(opp_alive_sf, 10)) / 10.0f;
        out_partner_state_132[PARTNER_STATE_COL_PARTNER_BEATS_TRICK_NB] = part_beats_trick_nb ? 1.0f : 0.0f;
        out_partner_state_132[PARTNER_STATE_COL_PARTNER_BEATS_TRICK_BOMB] =
            part_beats_trick_bomb_only ? 1.0f : 0.0f;
        out_partner_state_132[PARTNER_STATE_COL_PERFECT_INFO_ENDGAME] = perfect_info_endgame ? 1.0f : 0.0f;
        out_partner_state_132[PARTNER_STATE_COL_PARTNER_ACTIVE] = part_active ? 1.0f : 0.0f;
    }

    // 5. Write Per-Action Exact O(N) Synergy Matrix [N, 16]
    if (out_action_synergy_Nx16 != nullptr) {
        const int n_act = table.legal_actions.size();
        std::memset(
            out_action_synergy_Nx16,
            0,
            static_cast<size_t>(n_act) * static_cast<size_t>(PARTNER_SYNERGY_DIM) * sizeof(float)
        );
        const bool is_free_lead = table.trick.is_free_lead;
        const bool trick_by_partner = (!is_free_lead && table.trick.greater_pos == abs_part);
        const bool part_stuck = part_active && (part_m.est_turns >= 5.0f || part_m.stranded_low_singles >= 3);

        // Quick helper: does partner have weak/dumpable cards in non-bomb kind k?
        auto partner_has_weak_in_kind = [&](uint8_t k) noexcept -> bool {
            if (!part_active || k == KIND_PASS_IDX || IS_BOMB_KIND_LUT[k]) return false;
            if (IS_SEQUENCE_KIND_LUT[k]) {
                return part_kind_mask[k] != 0;
            }
            return (part_kind_mask[k] & 0x00FFu) != 0;  // lvl strength < 8
        };

        for (int i = 0; i < n_act; ++i) {
            const CompactAction& a = table.legal_actions[i];
            float* row = out_action_synergy_Nx16 + static_cast<size_t>(i) * PARTNER_SYNERGY_DIM;

            const bool is_pass = (a.kind == KIND_PASS_IDX);
            const bool is_bomb = (!is_pass && IS_BOMB_KIND_LUT[a.kind]);
            const bool is_finish = (!is_pass && a.n_cards == my_h.total);

            // Estimate my turns after playing action `a`
            float my_turns_after = my_m.est_turns;
            if (is_finish) {
                my_turns_after = 0.0f;
            } else if (!is_pass) {
                uint8_t rem_rank[NUM_LEVELS];
                std::memcpy(rem_rank, my_h.nat_rank_cnt, NUM_LEVELS);
                int rem_bj = static_cast<int>(my_h.bj_cnt);
                int rem_rj = static_cast<int>(my_h.rj_cnt);
                int rem_w = static_cast<int>(my_h.wild_cnt);
                for (uint8_t k = 0; k < a.n_cards; ++k) {
                    const uint8_t c = a.cards[k];
                    if (c == BJ_CARD_IDX) --rem_bj;
                    else if (c == RJ_CARD_IDX) --rem_rj;
                    else if (c == w_idx) --rem_w;
                    else --rem_rank[c % NUM_LEVELS];
                }
                const int rem_tot = static_cast<int>(my_h.total) - static_cast<int>(a.n_cards);
                const HandTurnEstimate hte_a =
                    estimate_hand_turns(rem_rank, rem_bj, rem_rj, rem_w, rem_tot, lvl_idx);
                my_turns_after = hte_a.est_turns;
            }

            if (!is_pass) {
                if (!is_bomb) {
                    float beat_gap = 0.0f;
                    const bool p_beats = partner_beats_nonbomb(a.kind, a.rank, a.n_cards, beat_gap);
                    row[SYN_COL_PARTNER_BEATS_NB] = p_beats ? 1.0f : 0.0f;
                    row[SYN_COL_PARTNER_BEAT_GAP] = p_beats ? beat_gap : 0.0f;
                    if (is_free_lead && p_beats && partner_has_weak_in_kind(a.kind)) {
                        row[SYN_COL_EXACT_FEED_WEAK] = 1.0f;
                    }

                    // Enemy-only higher cards check (natural rank for sequences, level-strength for non-sequences)
                    int opp_hi = 0;
                    if (IS_SEQUENCE_KIND_LUT[a.kind]) {
                        opp_hi = (a.rank < NUM_LEVELS) ? opp_higher_by_nat_rank[a.rank] : 0;
                    } else {
                        const int lvl_r = static_cast<int>(LEVEL_RANK_STRENGTH[lvl_idx][a.rank]);
                        opp_hi = (lvl_r >= 0 && lvl_r < 15) ? opp_higher_by_lvl_rank[lvl_r] : 0;
                    }
                    row[SYN_COL_HIGHEST_VS_OPPS_ONLY] = (opp_hi == 0) ? 1.0f : 0.0f;
                    row[SYN_COL_OPP_HIGHER_NORM] =
                        std::min(2.0f, static_cast<float>(opp_hi) / 16.0f);
                } else {
                    const int a_tier = action_bomb_tier_from_meta(a.kind, a.n_cards);
                    row[SYN_COL_BOMB_GT_OPP_MAX] =
                        (a_tier > opp_max_bomb_tier || a.kind == KIND_FOUR_KINGS_IDX) ? 1.0f : 0.0f;
                    if (!is_free_lead && !trick_by_partner && part_active) {
                        bool cheaper_part = part_beats_trick_nb;
                        if (!cheaper_part && part_beats_trick_bomb) {
                            const uint32_t my_bk = bomb_beat_key(a.kind, a.n_cards, a.rank, lvl_idx);
                            if (part_min_bomb_key < my_bk) {
                                // Only if partner's smaller bomb actually beats the trick
                                if (!IS_BOMB_KIND_LUT[table.trick.kind] ||
                                    part_min_bomb_key > bomb_beat_key(
                                        table.trick.kind, table.trick.size, table.trick.rank, lvl_idx
                                    )) {
                                    cheaper_part = true;
                                }
                            }
                        }
                        row[SYN_COL_BOMB_PARTNER_CHEAPER] = cheaper_part ? 1.0f : 0.0f;
                    }
                }

                // Exact 1-turn finish handoff check (both non-bomb and bomb!)
                if (part_finish_cnt > 0) {
                    bool fin_nb = false;
                    bool fin_bomb = false;
                    for (int f = 0; f < part_finish_cnt; ++f) {
                        const CompactAction& fa = part_finish_acts[f];
                        if (can_beat(fa.kind, fa.rank, fa.n_cards, a.kind, a.rank, a.n_cards, lvl_idx)) {
                            if (IS_BOMB_KIND_LUT[fa.kind]) fin_bomb = true;
                            else fin_nb = true;
                        }
                    }
                    row[SYN_COL_PARTNER_FINISH_1T_NB] = fin_nb ? 1.0f : 0.0f;
                    row[SYN_COL_PARTNER_FINISH_1T_BOMB] = fin_bomb ? 1.0f : 0.0f;
                }

                if (trick_by_partner && part_active && (my_turns_after + 1.0f < part_m.est_turns)) {
                    row[SYN_COL_OVERRIDE_PARTNER_FASTER] = 1.0f;
                }
                if (is_finish && part_active && part_can_finish_2t) {
                    row[SYN_COL_FINISH_JIEFENG_READY] = 1.0f;
                }
            } else {
                // PASS action synergy
                if (!trick_by_partner && !is_free_lead) {
                    row[SYN_COL_PASS_PARTNER_BEATS_NB] = part_beats_trick_nb ? 1.0f : 0.0f;
                    row[SYN_COL_PASS_PARTNER_NEEDS_BOMB] = part_beats_trick_bomb_only ? 1.0f : 0.0f;
                } else if (trick_by_partner) {
                    row[SYN_COL_PASS_PARTNER_CTRL_2T] = part_can_finish_2t ? 1.0f : 0.0f;
                    row[SYN_COL_PASS_PARTNER_CTRL_STUCK] = part_stuck ? 1.0f : 0.0f;
                }
            }

            const float team_min_after = part_active
                ? std::min(my_turns_after, part_m.est_turns)
                : my_turns_after;
            row[SYN_COL_TEAM_MIN_TURNS_AFTER] = team_min_after / 15.0f;
        }
    }
}

}  // namespace danks_v5
