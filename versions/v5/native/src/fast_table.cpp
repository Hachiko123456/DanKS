// Lightweight 4-seat Guandan state machine (FastTable) for DanKS v5.0 (`danks_v5_schema_v3`):
//   - Jiefeng, exact settlement order, 1:2:4 payouts, max_steps guard
//   - Incremental Schema v3 persistent statistics & per-event tactical flags
//   - Multi-world CRN support: clone(), redeal_hidden_hands(), sample_consistent_world()

#include "danks_v5/fast_table.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

#include "danks_v5/move_gen.hpp"

namespace danks_v5 {

namespace {

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline void reset_trick_free_lead(TrickSnapshot& trick) noexcept {
    trick.kind = KIND_PASS_IDX;
    trick.rank = PASS_RANK_IDX;
    trick.size = 0;
    std::memset(trick.cards, 0, sizeof(trick.cards));
    trick.greater_pos = -1;
    trick.is_free_lead = true;
}

inline uint8_t next_seat_with_cards(const HandState hands[4], uint8_t from_seat) noexcept {
    for (uint8_t i = 1; i <= 3; ++i) {
        const uint8_t cand = static_cast<uint8_t>((from_seat + i) % 4);
        if (hands[cand].total > 0) {
            return cand;
        }
    }
    return from_seat;
}

}  // namespace

FastTable FastTable::clone() const {
    return *this;
}

void FastTable::redeal_hidden_hands(uint8_t my_seat, uint64_t seed) {
    if (my_seat >= 4) {
        throw std::invalid_argument("FastTable::redeal_hidden_hands: my_seat out of range [0, 3]");
    }

    uint8_t target_cnt[4]{
        hands[0].total,
        hands[1].total,
        hands[2].total,
        hands[3].total,
    };
    int expected_unseen = 0;
    for (int s = 0; s < 4; ++s) {
        if (s != static_cast<int>(my_seat)) {
            expected_unseen += static_cast<int>(target_cnt[s]);
        }
    }

    // Reconstruct the exact unseen card pool: 2 - my_hand - sum_s played_by_seat[s].
    uint8_t pool[108]{};
    int pool_len = 0;
    for (int c = 0; c < CARD_DIM; ++c) {
        int played_sum = 0;
        for (int s = 0; s < 4; ++s) {
            played_sum += static_cast<int>(played_by_seat[s][c]);
        }
        const int unseen = 2 - static_cast<int>(hands[my_seat].cnt[c]) - played_sum;
        if (unseen < 0 || unseen > 2) {
            throw std::runtime_error(
                "FastTable::redeal_hidden_hands: 108-card double-deck conservation violated"
            );
        }
        for (int k = 0; k < unseen; ++k) {
            pool[pool_len++] = static_cast<uint8_t>(c);
        }
    }
    if (pool_len != expected_unseen) {
        throw std::runtime_error(
            "FastTable::redeal_hidden_hands: unseen card pool count disagrees with hidden seat totals"
        );
    }

    // Deterministic SplitMix64 Fisher-Yates shuffle over the unseen pool.
    uint64_t rng = seed;
    for (int i = pool_len - 1; i > 0; --i) {
        const int j = static_cast<int>(splitmix64_next(rng) % static_cast<uint64_t>(i + 1));
        std::swap(pool[i], pool[j]);
    }

    // Redistribute to the 3 hidden seats in relative order (next_opp, partner, prev_opp),
    // preserving each hidden seat's exact card count.
    int cursor = 0;
    for (int off = 1; off <= 3; ++off) {
        const uint8_t s = static_cast<uint8_t>((my_seat + static_cast<uint8_t>(off)) & 3u);
        hands[s].clear();
        const int need = static_cast<int>(target_cnt[s]);
        for (int k = 0; k < need; ++k) {
            ++hands[s].cnt[pool[cursor++]];
        }
        hands[s].rebuild_from_counts(lvl_idx);
    }

    if (!done && current_seat != my_seat) {
        refresh_legal_actions();
    }
}

FastTable FastTable::sample_consistent_world(uint8_t my_seat, uint64_t seed) const {
    FastTable world = clone();
    world.redeal_hidden_hands(my_seat, seed);
    return world;
}

void FastTable::redeal_two_enemies(uint8_t my_seat, uint64_t seed) {
    if (my_seat >= 4) {
        throw std::invalid_argument("FastTable::redeal_two_enemies: my_seat out of range [0, 3]");
    }
    const uint8_t partner_seat = static_cast<uint8_t>((my_seat + 2u) & 3u);
    const uint8_t e1 = static_cast<uint8_t>((my_seat + 1u) & 3u);
    const uint8_t e2 = static_cast<uint8_t>((my_seat + 3u) & 3u);
    const int need_e1 = static_cast<int>(hands[e1].total);
    const int need_e2 = static_cast<int>(hands[e2].total);
    const int expected_enemy = need_e1 + need_e2;

    uint8_t pool[108]{};
    int pool_len = 0;
    for (int c = 0; c < CARD_DIM; ++c) {
        int played_sum = 0;
        for (int s = 0; s < 4; ++s) {
            played_sum += static_cast<int>(played_by_seat[s][c]);
        }
        const int rem = 2 - static_cast<int>(hands[my_seat].cnt[c])
                          - static_cast<int>(hands[partner_seat].cnt[c])
                          - played_sum;
        if (rem < 0 || rem > 2) {
            throw std::runtime_error(
                "FastTable::redeal_two_enemies: 108-card double-deck conservation violated"
            );
        }
        for (int k = 0; k < rem; ++k) {
            pool[pool_len++] = static_cast<uint8_t>(c);
        }
    }
    if (pool_len != expected_enemy) {
        throw std::runtime_error(
            "FastTable::redeal_two_enemies: enemy card pool count disagrees with enemy seat totals"
        );
    }

    uint64_t rng = seed;
    for (int i = pool_len - 1; i > 0; --i) {
        const int j = static_cast<int>(splitmix64_next(rng) % static_cast<uint64_t>(i + 1));
        std::swap(pool[i], pool[j]);
    }

    int cursor = 0;
    const uint8_t enemies[2]{e1, e2};
    const int needs[2]{need_e1, need_e2};
    for (int idx = 0; idx < 2; ++idx) {
        const uint8_t s = enemies[idx];
        hands[s].clear();
        for (int k = 0; k < needs[idx]; ++k) {
            ++hands[s].cnt[pool[cursor++]];
        }
        hands[s].rebuild_from_counts(lvl_idx);
    }

    if (!done && (current_seat == e1 || current_seat == e2)) {
        refresh_legal_actions();
    }
}

FastTable FastTable::sample_consistent_2enemy_world(uint8_t my_seat, uint64_t seed) const {
    FastTable world = clone();
    world.redeal_two_enemies(my_seat, seed);
    return world;
}

void FastTable::reset_from_hands(
    uint8_t lvl,
    uint8_t fp,
    const uint8_t dealt_hands[4][27],
    uint8_t shift
) {
    if (lvl >= NUM_LEVELS) {
        throw std::invalid_argument("FastTable::reset_from_hands: lvl_idx out of range [0, 12]");
    }
    if (fp >= 4) {
        throw std::invalid_argument("FastTable::reset_from_hands: first_player out of range [0, 3]");
    }

    uint8_t total_cnt[CARD_DIM]{};
    for (int s = 0; s < 4; ++s) {
        for (int k = 0; k < 27; ++k) {
            const uint8_t c = dealt_hands[s][k];
            if (c >= CARD_DIM) {
                throw std::invalid_argument("FastTable::reset_from_hands: card id out of range [0, 53]");
            }
            ++total_cnt[c];
        }
    }
    for (int c = 0; c < CARD_DIM; ++c) {
        if (total_cnt[c] != 2) {
            throw std::invalid_argument(
                "FastTable::reset_from_hands: 108-card double-deck conservation violated"
            );
        }
    }

    const uint8_t eff_shift = static_cast<uint8_t>(shift % 4);
    lvl_idx = lvl;
    seat_shift = eff_shift;
    first_player = static_cast<uint8_t>((fp + eff_shift) % 4);
    current_seat = first_player;
    step_count = 0;
    done = false;

    for (uint8_t s = 0; s < 4; ++s) {
        hands[s].clear();
        const uint8_t src_seat = static_cast<uint8_t>((s + 4 - eff_shift) % 4);
        for (int k = 0; k < 27; ++k) {
            ++hands[s].cnt[dealt_hands[src_seat][k]];
        }
        hands[s].rebuild_from_counts(lvl_idx);
    }

    std::memset(played_by_seat, 0, sizeof(played_by_seat));
    reset_trick_free_lead(trick);
    std::memset(finish_order, 0, sizeof(finish_order));
    finish_count = 0;
    history_len = 0;
    stats.clear();

    winner_team = -1;
    rank_inc = 0;
    std::memset(ranks_by_seat, 0, sizeof(ranks_by_seat));
    std::memset(bean_mult, 0, sizeof(bean_mult));
    std::memset(reward_norm, 0, sizeof(reward_norm));

    refresh_legal_actions();
}

void FastTable::reset_seeded(
    uint64_t seed,
    int8_t lvl_opt,
    int8_t fp_opt,
    uint8_t shift
) {
    uint64_t rng = seed;
    // Always advance PRNG for level and first_player unconditionally so the 108-card
    // base deal for a given `seed` is strictly invariant to explicit lvl_opt / fp_opt overrides.
    const uint64_t r_lvl = splitmix64_next(rng);
    const uint64_t r_fp = splitmix64_next(rng);

    uint8_t lvl = 0;
    if (lvl_opt < 0) {
        lvl = static_cast<uint8_t>(r_lvl % static_cast<uint64_t>(NUM_LEVELS));
    } else if (lvl_opt >= NUM_LEVELS) {
        throw std::invalid_argument("FastTable::reset_seeded: lvl_opt out of range [-1, 12]");
    } else {
        lvl = static_cast<uint8_t>(lvl_opt);
    }

    uint8_t base_fp = 0;
    if (fp_opt < 0) {
        base_fp = static_cast<uint8_t>(r_fp & 3ULL);
    } else {
        base_fp = static_cast<uint8_t>(fp_opt % 4);
    }

    uint8_t deck[108]{};
    for (int c = 0; c < CARD_DIM; ++c) {
        deck[2 * c] = static_cast<uint8_t>(c);
        deck[2 * c + 1] = static_cast<uint8_t>(c);
    }
    for (int i = 107; i > 0; --i) {
        const int j = static_cast<int>(splitmix64_next(rng) % static_cast<uint64_t>(i + 1));
        std::swap(deck[i], deck[j]);
    }

    uint8_t base_hands[4][27]{};
    for (int s = 0; s < 4; ++s) {
        for (int k = 0; k < 27; ++k) {
            base_hands[s][k] = deck[s * 27 + k];
        }
    }

    reset_from_hands(lvl, base_fp, base_hands, shift);
}

void FastTable::refresh_legal_actions() {
    if (done) {
        legal_actions.clear();
        return;
    }
    generate_canonical_actions(
        hands[current_seat],
        lvl_idx,
        trick.is_free_lead,
        trick.kind,
        trick.rank,
        trick.size,
        legal_actions
    );
}

void FastTable::step(int action_idx) {
    if (done) {
        throw std::runtime_error("FastTable::step: cannot step a completed episode");
    }
    if (action_idx < 0 || action_idx >= legal_actions.size()) {
        throw std::runtime_error("FastTable::step: action_idx out of range");
    }

    const CompactAction act = legal_actions[action_idx];
    const uint8_t w_idx = wild_card_idx(lvl_idx);
    uint8_t act_wilds = 0;
    uint8_t act_spent_ctrl = 0;
    if (act.kind != KIND_PASS_IDX) {
        for (uint8_t k = 0; k < act.n_cards; ++k) {
            const uint8_t c = act.cards[k];
            if (c == w_idx) {
                ++act_wilds;
            }
            if (c == BJ_CARD_IDX || c == RJ_CARD_IDX || (c < 52 && (c % NUM_LEVELS) == lvl_idx)) {
                ++act_spent_ctrl;
            }
        }
    }
    const uint8_t rem_after = (act.kind == KIND_PASS_IDX)
        ? hands[current_seat].total
        : static_cast<uint8_t>(hands[current_seat].total - act.n_cards);
    const bool ev_fl = (act.kind != KIND_PASS_IDX) && trick.is_free_lead;
    const uint8_t t_flags = stats.record_event(current_seat, act.kind, act.n_cards, ev_fl);

    if (history_len < HISTORY_CAP) {
        CompactHistoryEvent& ev = history[history_len++];
        ev.abs_seat = current_seat;
        ev.kind = act.kind;
        ev.rank = act.rank;
        ev.size = act.n_cards;
        ev.is_free_lead = ev_fl ? 1 : 0;
        ev.wilds_used = act_wilds;
        ev.remaining_after = rem_after;
        ev.spent_ctrl_cards = act_spent_ctrl;
        ev.tactical_flags = t_flags;
        ev.n_cards = act.n_cards;
        std::memset(ev.cards, 0, sizeof(ev.cards));
        for (uint8_t k = 0; k < act.n_cards; ++k) {
            ev.cards[k] = act.cards[k];
        }
    }

    ++step_count;

    if (act.kind == KIND_PASS_IDX) {
        const uint8_t c_pos = current_seat;
        const int8_t g_pos = trick.greater_pos;
        const bool jiefeng =
            (g_pos >= 0) &&
            ((((c_pos + 1) % 4 == g_pos) && (hands[g_pos].total == 0)) ||
             (((c_pos + 2) % 4 == g_pos) && (hands[g_pos].total == 0) &&
              (hands[(c_pos + 1) % 4].total == 0)));

        if (jiefeng) {
            current_seat = static_cast<uint8_t>((g_pos + 2) % 4);
            reset_trick_free_lead(trick);
        } else {
            const uint8_t next_seat = next_seat_with_cards(hands, c_pos);
            if (static_cast<int8_t>(next_seat) == g_pos) {
                reset_trick_free_lead(trick);
            } else {
                trick.is_free_lead = false;
            }
            current_seat = next_seat;
        }
    } else {
        hands[current_seat].remove_cards(act.cards, act.n_cards, lvl_idx);
        for (uint8_t k = 0; k < act.n_cards; ++k) {
            ++played_by_seat[current_seat][act.cards[k]];
        }

        trick.kind = act.kind;
        trick.rank = act.rank;
        trick.size = act.n_cards;
        std::memset(trick.cards, 0, sizeof(trick.cards));
        for (uint8_t k = 0; k < act.n_cards; ++k) {
            trick.cards[k] = act.cards[k];
        }
        trick.greater_pos = static_cast<int8_t>(current_seat);
        trick.is_free_lead = false;

        if (hands[current_seat].total == 0) {
            finish_order[finish_count++] = current_seat;
            const uint8_t partner = static_cast<uint8_t>((current_seat + 2) % 4);
            bool partner_finished = false;
            for (uint8_t i = 0; i < finish_count; ++i) {
                if (finish_order[i] == partner) {
                    partner_finished = true;
                    break;
                }
            }
            if (partner_finished) {
                // Exact match to guandan/engine/table.py lines 253-255:
                // append remaining seats with cards in ascending seat order 0..3.
                for (uint8_t i = 0; i < 4; ++i) {
                    if (hands[i].total > 0) {
                        finish_order[finish_count++] = i;
                    }
                }
                for (uint8_t pos = 0; pos < 4; ++pos) {
                    ranks_by_seat[finish_order[pos]] = static_cast<uint8_t>(pos + 1);
                }
                const uint8_t first_pos = finish_order[0];
                winner_team = static_cast<int8_t>(first_pos % 2);
                const uint8_t partner_rank = ranks_by_seat[(first_pos + 2) % 4];
                rank_inc = (partner_rank == 2) ? 3 : ((partner_rank == 3) ? 2 : 1);
                const int8_t mult = (partner_rank == 2) ? 4 : ((partner_rank == 3) ? 2 : 1);
                for (uint8_t s = 0; s < 4; ++s) {
                    bean_mult[s] =
                        (static_cast<int8_t>(s % 2) == winner_team) ? mult : static_cast<int8_t>(-mult);
                    reward_norm[s] = static_cast<float>(bean_mult[s]) / 4.0f;
                }
                done = true;
                legal_actions.clear();
                return;
            }
        }

        current_seat = next_seat_with_cards(hands, current_seat);
    }

    if (step_count >= max_steps) {
        throw std::runtime_error("FastTable exceeded max_steps without settling");
    }

    refresh_legal_actions();
}

}  // namespace danks_v5
