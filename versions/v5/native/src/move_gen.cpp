// Bitmask-accelerated legal move generation fused with lossless window-level
// flush-preserving canonical deduplication for DanKS v5.0.
//
// Guarantees 100% bit-for-bit equivalence (action set, representative cards,
// and deterministic output order) with:
//   guandan/engine/python_rules.py (first_actions / second_actions)
//   + DanKS_v5/core/canonical.py::deduplicate_legal_actions.

#include "danks_v5/move_gen.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace danks_v5 {

namespace {

// 10 standard 5-card straight windows in natural rank index (2=0 .. K=11, A=12).
inline constexpr uint8_t STRAIGHT_WINDOWS[10][5] = {
    {12, 0, 1, 2, 3},   // A,2,3,4,5 (end = 3 = '5')
    {0, 1, 2, 3, 4},    // 2,3,4,5,6 (end = 4 = '6')
    {1, 2, 3, 4, 5},    // 3,4,5,6,7 (end = 5 = '7')
    {2, 3, 4, 5, 6},    // 4,5,6,7,8 (end = 6 = '8')
    {3, 4, 5, 6, 7},    // 5,6,7,8,9 (end = 7 = '9')
    {4, 5, 6, 7, 8},    // 6,7,8,9,T (end = 8 = 'T')
    {5, 6, 7, 8, 9},    // 7,8,9,T,J (end = 9 = 'J')
    {6, 7, 8, 9, 10},   // 8,9,T,J,Q (end = 10 = 'Q')
    {7, 8, 9, 10, 11},  // 9,T,J,Q,K (end = 11 = 'K')
    {8, 9, 10, 11, 12}, // T,J,Q,K,A (end = 12 = 'A')
};

// 12 consecutive 3-pair windows in natural rank index (2=0 .. K=11, A=12).
inline constexpr uint8_t STRAIGHT_PAIR_WINDOWS[12][3] = {
    {12, 0, 1},   // A,2,3
    {0, 1, 2},    // 2,3,4
    {1, 2, 3},    // 3,4,5
    {2, 3, 4},    // 4,5,6
    {3, 4, 5},    // 5,6,7
    {4, 5, 6},    // 6,7,8
    {5, 6, 7},    // 7,8,9
    {6, 7, 8},    // 8,9,T
    {7, 8, 9},    // 9,T,J
    {8, 9, 10},   // T,J,Q
    {9, 10, 11},  // J,Q,K
    {10, 11, 12}, // Q,K,A
};

// 13 consecutive 2-triple windows in natural rank index (2=0 .. K=11, A=12).
inline constexpr uint8_t STRAIGHT_TRIPLE_WINDOWS[13][2] = {
    {12, 0},  // A,2
    {0, 1},   // 2,3
    {1, 2},   // 3,4
    {2, 3},   // 4,5
    {3, 4},   // 5,6
    {4, 5},   // 6,7
    {5, 6},   // 7,8
    {6, 7},   // 8,9
    {7, 8},   // 9,T
    {8, 9},   // T,J
    {9, 10},  // J,Q
    {10, 11}, // Q,K
    {11, 12}, // K,A
};

struct ProtSlot {
    uint8_t card_id = 0;
    uint8_t cap = 0;
};

// Lossless per-rank decomposition into protected suit slots + sorted unprotected pool (S < H < C < D).
struct RankSlots {
    ProtSlot prot[4]{};
    uint8_t prot_n = 0;
    uint8_t unprot[10]{};
    uint8_t unprot_n = 0;
    uint8_t suffix_cap[5]{};  // suffix_cap[i] = sum_{j=i}^{prot_n-1} prot[j].cap + unprot_n
};

inline void build_rank_slots(
    const HandState& hand,
    uint8_t w_idx,
    uint64_t prot_mask,
    RankSlots out_slots[NUM_LEVELS]
) noexcept {
    for (uint8_t r = 0; r < NUM_LEVELS; ++r) {
        RankSlots& rs = out_slots[r];
        rs.prot_n = 0;
        rs.unprot_n = 0;
        for (uint8_t s = 0; s < 4; ++s) {
            const uint8_t cid = static_cast<uint8_t>(s * NUM_LEVELS + r);
            if (cid == w_idx) {
                continue;
            }
            const uint8_t c = hand.cnt[cid];
            if (c == 0) {
                continue;
            }
            const uint8_t capped = (c > 10) ? static_cast<uint8_t>(10) : c;
            if (((prot_mask >> cid) & 1ULL) != 0ULL) {
                rs.prot[rs.prot_n].card_id = cid;
                rs.prot[rs.prot_n].cap = capped;
                ++rs.prot_n;
            } else {
                for (uint8_t copy = 0; copy < capped && rs.unprot_n < 10; ++copy) {
                    rs.unprot[rs.unprot_n++] = cid;
                }
            }
        }
        rs.suffix_cap[rs.prot_n] = rs.unprot_n;
        for (int i = static_cast<int>(rs.prot_n) - 1; i >= 0; --i) {
            rs.suffix_cap[i] = static_cast<uint8_t>(rs.prot[i].cap + rs.suffix_cap[i + 1]);
        }
    }
}

template <typename Fn>
inline void for_each_rank_pick_impl(
    const RankSlots& rs,
    uint8_t slot_idx,
    uint8_t rem,
    uint8_t* dst,
    uint8_t pos,
    Fn&& fn
) {
    if (slot_idx == rs.prot_n) {
        if (rem <= rs.unprot_n) {
            for (uint8_t u = 0; u < rem; ++u) {
                dst[pos + u] = rs.unprot[u];
            }
            fn();
        }
        return;
    }
    const uint8_t next_max = rs.suffix_cap[slot_idx + 1];
    const uint8_t min_take = (rem > next_max) ? static_cast<uint8_t>(rem - next_max) : 0;
    const uint8_t cap = rs.prot[slot_idx].cap;
    const uint8_t max_take = (rem < cap) ? rem : cap;
    const uint8_t cid = rs.prot[slot_idx].card_id;
    for (uint8_t t = min_take; t <= max_take; ++t) {
        for (uint8_t j = 0; j < t; ++j) {
            dst[pos + j] = cid;
        }
        for_each_rank_pick_impl(
            rs,
            static_cast<uint8_t>(slot_idx + 1),
            static_cast<uint8_t>(rem - t),
            dst,
            static_cast<uint8_t>(pos + t),
            fn
        );
    }
}

template <typename Fn>
inline void for_each_rank_pick(const RankSlots& rs, uint8_t k, uint8_t* dst, Fn&& fn) {
    if (k == 0) {
        fn();
        return;
    }
    if (k > rs.suffix_cap[0]) {
        return;
    }
    if (rs.prot_n == 0) {
        for (uint8_t u = 0; u < k; ++u) {
            dst[u] = rs.unprot[u];
        }
        fn();
        return;
    }
    for_each_rank_pick_impl(rs, 0, k, dst, 0, fn);
}

inline void append_wilds(uint8_t* dst, uint8_t n_wilds, uint8_t w_idx) noexcept {
    for (uint8_t i = 0; i < n_wilds; ++i) {
        dst[i] = w_idx;
    }
}

// Recursive generator for 5-card Straight (excludes plain StraightFlush interpretations).
void gen_straight_dfs(
    const uint8_t win[5],
    const RankSlots slots[NUM_LEVELS],
    const uint8_t rem_nat[6],
    uint8_t pos,
    uint8_t used_wilds,
    uint8_t max_wilds,
    uint8_t suit_bits,
    uint8_t counts_nat[NUM_LEVELS],
    uint8_t chosen[5],
    uint8_t w_idx,
    uint64_t prot_mask,
    uint8_t lvl_idx,
    bool free_lead,
    uint8_t trick_kind,
    uint8_t trick_rank,
    uint8_t trick_size,
    ActionList& out
) {
    if (pos == 5) {
        // Plain StraightFlush exclusion: non_wild_count > 0 and all non-wild cards share 1 suit.
        if (suit_bits == 0 || (suit_bits & static_cast<uint8_t>(suit_bits - 1)) == 0) {
            return;
        }
        const uint8_t canon_rank = infer_sequence_high_rank(counts_nat, used_wilds, 1);
        if (canon_rank == 255) {
            return;
        }
        if (free_lead || can_beat(KIND_STRAIGHT_IDX, canon_rank, 5, trick_kind, trick_rank, trick_size, lvl_idx)) {
            out.push(make_compact_action(KIND_STRAIGHT_IDX, canon_rank, chosen, 5, w_idx, prot_mask));
        }
        return;
    }

    const uint8_t r = win[pos];
    const RankSlots& rs = slots[r];
    const uint8_t slots_after = static_cast<uint8_t>(4 - pos);
    const uint8_t wilds_left = static_cast<uint8_t>(max_wilds - used_wilds);

    // Branch 1: pick 1 natural card of rank r (each protected suit + at most 1 lowest unprotected).
    if (rem_nat[pos + 1] + wilds_left >= slots_after) {
        counts_nat[r] = 1;
        for (uint8_t p = 0; p < rs.prot_n; ++p) {
            const uint8_t cid = rs.prot[p].card_id;
            chosen[pos] = cid;
            const uint8_t next_suits = static_cast<uint8_t>(suit_bits | (1u << (cid / NUM_LEVELS)));
            gen_straight_dfs(
                win, slots, rem_nat, static_cast<uint8_t>(pos + 1),
                used_wilds, max_wilds, next_suits, counts_nat, chosen,
                w_idx, prot_mask, lvl_idx, free_lead, trick_kind, trick_rank, trick_size, out
            );
        }
        if (rs.unprot_n > 0) {
            const uint8_t cid = rs.unprot[0];
            chosen[pos] = cid;
            const uint8_t next_suits = static_cast<uint8_t>(suit_bits | (1u << (cid / NUM_LEVELS)));
            gen_straight_dfs(
                win, slots, rem_nat, static_cast<uint8_t>(pos + 1),
                used_wilds, max_wilds, next_suits, counts_nat, chosen,
                w_idx, prot_mask, lvl_idx, free_lead, trick_kind, trick_rank, trick_size, out
            );
        }
        counts_nat[r] = 0;
    }

    // Branch 2: use 1 wild card at this window slot.
    if (used_wilds < max_wilds && rem_nat[pos + 1] + static_cast<uint8_t>(wilds_left - 1) >= slots_after) {
        chosen[pos] = w_idx;
        gen_straight_dfs(
            win, slots, rem_nat, static_cast<uint8_t>(pos + 1),
            static_cast<uint8_t>(used_wilds + 1), max_wilds, suit_bits, counts_nat, chosen,
            w_idx, prot_mask, lvl_idx, free_lead, trick_kind, trick_rank, trick_size, out
        );
    }
}

// Recursive generator for 5-card StraightFlush in a fixed suit `suit`.
void gen_sf_dfs(
    const uint8_t win[5],
    uint8_t suit,
    uint16_t suit_mask,
    const uint8_t rem_nat[6],
    uint8_t pos,
    uint8_t used_wilds,
    uint8_t max_wilds,
    uint8_t counts_nat[NUM_LEVELS],
    uint8_t chosen[5],
    uint8_t w_idx,
    uint64_t prot_mask,
    uint8_t lvl_idx,
    bool free_lead,
    uint8_t trick_kind,
    uint8_t trick_rank,
    uint8_t trick_size,
    ActionList& out
) {
    if (pos == 5) {
        const uint8_t canon_rank = infer_sequence_high_rank(counts_nat, used_wilds, 1);
        if (canon_rank == 255) {
            return;
        }
        if (free_lead || can_beat(KIND_STRAIGHT_FLUSH_IDX, canon_rank, 5, trick_kind, trick_rank, trick_size, lvl_idx)) {
            out.push(make_compact_action(KIND_STRAIGHT_FLUSH_IDX, canon_rank, chosen, 5, w_idx, prot_mask));
        }
        return;
    }

    const uint8_t r = win[pos];
    const uint8_t slots_after = static_cast<uint8_t>(4 - pos);
    const uint8_t wilds_left = static_cast<uint8_t>(max_wilds - used_wilds);

    // Branch 1: pick the natural card of (suit, r) if held.
    if (((suit_mask >> r) & 1u) != 0u && rem_nat[pos + 1] + wilds_left >= slots_after) {
        counts_nat[r] = 1;
        chosen[pos] = static_cast<uint8_t>(suit * NUM_LEVELS + r);
        gen_sf_dfs(
            win, suit, suit_mask, rem_nat, static_cast<uint8_t>(pos + 1),
            used_wilds, max_wilds, counts_nat, chosen,
            w_idx, prot_mask, lvl_idx, free_lead, trick_kind, trick_rank, trick_size, out
        );
        counts_nat[r] = 0;
    }

    // Branch 2: use 1 wild card at this window slot.
    if (used_wilds < max_wilds && rem_nat[pos + 1] + static_cast<uint8_t>(wilds_left - 1) >= slots_after) {
        chosen[pos] = w_idx;
        gen_sf_dfs(
            win, suit, suit_mask, rem_nat, static_cast<uint8_t>(pos + 1),
            static_cast<uint8_t>(used_wilds + 1), max_wilds, counts_nat, chosen,
            w_idx, prot_mask, lvl_idx, free_lead, trick_kind, trick_rank, trick_size, out
        );
    }
}

}  // namespace

uint8_t infer_sequence_high_rank(
    const uint8_t counts_nat[NUM_LEVELS],
    uint8_t wild_cnt,
    uint8_t group_size
) noexcept {
    if (group_size == 0) {
        return 255;
    }

    // Natural indices: 0='2', 1='3', ..., 11='K', 12='A'.
    // Matches python_rules._sequence_value_from_counts(counts, laizi, group_size).
    int min_idx = 0;
    while (min_idx <= 11 && counts_nat[min_idx] == 0) {
        ++min_idx;
    }
    if (min_idx > 11) {
        return 255;
    }

    int max_idx = 11;
    while (max_idx > min_idx && counts_nat[max_idx] == 0) {
        --max_idx;
    }

    int wild_left = static_cast<int>(wild_cnt);
    const int g = static_cast<int>(group_size);

    for (int idx = min_idx; idx <= max_idx; ++idx) {
        const int c = static_cast<int>(counts_nat[idx]);
        if (c > g) {
            return 255;
        }
        const int need = g - c;
        if (wild_left < need) {
            return 255;
        }
        wild_left -= need;
    }

    if (counts_nat[12] > 0) {
        const int c_a = static_cast<int>(counts_nat[12]);
        if (c_a > g) {
            return 255;
        }
        const int need_a = g - c_a;
        if (wild_left < need_a) {
            return 255;
        }
        wild_left -= need_a;

        // Check A-high first (T-J-Q-K-A / Q-K-A / K-A).
        if ((11 - max_idx) * g <= wild_left) {
            return 12;
        }

        // Otherwise must close A-low down to '2' (index 0).
        const int short_low = min_idx * g;
        if (short_low > wild_left) {
            return 255;
        }
        wild_left -= short_low;
        if (wild_left > 0) {
            max_idx += wild_left / g;
        }
    } else if (wild_left > 0) {
        // Without natural 'A', reaching 'A'-high requires filling (max_idx+1 .. 11, 12).
        const int short_to_a = (12 - max_idx) * g;
        if (short_to_a <= wild_left) {
            return 12;
        }
        max_idx += wild_left / g;
    }

    if (max_idx < 0 || max_idx > 11) {
        return 255;
    }
    return static_cast<uint8_t>(max_idx);
}

void generate_canonical_actions(
    const HandState& hand,
    uint8_t lvl_idx,
    bool is_free_lead,
    uint8_t trick_kind,
    uint8_t trick_rank,
    uint8_t trick_size,
    ActionList& out
) {
    if (lvl_idx >= NUM_LEVELS) {
        throw std::invalid_argument("generate_canonical_actions: lvl_idx out of range [0, 12]");
    }

    out.clear();

    if (!is_free_lead) {
        out.push(make_pass_action());
    }

    if (hand.total == 0) {
        return;
    }

    const bool free_lead = is_free_lead || (trick_kind == KIND_PASS_IDX);
    const uint8_t w_idx = wild_card_idx(lvl_idx);
    const uint64_t prot_mask = compute_protected_mask(hand, lvl_idx);

    RankSlots slots[NUM_LEVELS]{};
    build_rank_slots(hand, w_idx, prot_mask, slots);

    uint8_t buf[10]{};

    // -----------------------------------------------------------------------
    // 1. Single
    // -----------------------------------------------------------------------
    if (free_lead || trick_kind == KIND_SINGLE_IDX) {
        for (uint8_t r = 0; r < NUM_LEVELS; ++r) {
            if (hand.nat_rank_cnt[r] == 0) {
                continue;
            }
            if (!free_lead && !can_beat(KIND_SINGLE_IDX, r, 1, trick_kind, trick_rank, trick_size, lvl_idx)) {
                continue;
            }
            const RankSlots& rs = slots[r];
            for (uint8_t p = 0; p < rs.prot_n; ++p) {
                buf[0] = rs.prot[p].card_id;
                out.push(make_compact_action(KIND_SINGLE_IDX, r, buf, 1, w_idx, prot_mask));
            }
            if (rs.unprot_n > 0) {
                buf[0] = rs.unprot[0];
                out.push(make_compact_action(KIND_SINGLE_IDX, r, buf, 1, w_idx, prot_mask));
            }
        }
        if (hand.wild_cnt > 0) {
            if (free_lead || can_beat(KIND_SINGLE_IDX, lvl_idx, 1, trick_kind, trick_rank, trick_size, lvl_idx)) {
                buf[0] = w_idx;
                out.push(make_compact_action(KIND_SINGLE_IDX, lvl_idx, buf, 1, w_idx, prot_mask));
            }
        }
        if (hand.bj_cnt > 0) {
            if (free_lead || can_beat(KIND_SINGLE_IDX, BJ_RANK_IDX, 1, trick_kind, trick_rank, trick_size, lvl_idx)) {
                buf[0] = BJ_CARD_IDX;
                out.push(make_compact_action(KIND_SINGLE_IDX, BJ_RANK_IDX, buf, 1, w_idx, prot_mask));
            }
        }
        if (hand.rj_cnt > 0) {
            if (free_lead || can_beat(KIND_SINGLE_IDX, RJ_RANK_IDX, 1, trick_kind, trick_rank, trick_size, lvl_idx)) {
                buf[0] = RJ_CARD_IDX;
                out.push(make_compact_action(KIND_SINGLE_IDX, RJ_RANK_IDX, buf, 1, w_idx, prot_mask));
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Pair
    // -----------------------------------------------------------------------
    if (free_lead || trick_kind == KIND_PAIR_IDX) {
        const uint8_t nat_min = (hand.wild_cnt >= 1) ? 1 : 2;
        for (uint8_t r = 0; r < NUM_LEVELS; ++r) {
            if (hand.nat_rank_cnt[r] == 0) {
                continue;
            }
            if (!free_lead && !can_beat(KIND_PAIR_IDX, r, 2, trick_kind, trick_rank, trick_size, lvl_idx)) {
                continue;
            }
            const uint8_t nat_max = (hand.nat_rank_cnt[r] < 2) ? hand.nat_rank_cnt[r] : 2;
            for (uint8_t k = nat_min; k <= nat_max; ++k) {
                const uint8_t w_used = static_cast<uint8_t>(2 - k);
                for_each_rank_pick(slots[r], k, buf, [&]() {
                    append_wilds(buf + k, w_used, w_idx);
                    out.push(make_compact_action(KIND_PAIR_IDX, r, buf, 2, w_idx, prot_mask));
                });
            }
        }
        if (hand.wild_cnt >= 2) {
            if (free_lead || can_beat(KIND_PAIR_IDX, lvl_idx, 2, trick_kind, trick_rank, trick_size, lvl_idx)) {
                buf[0] = w_idx;
                buf[1] = w_idx;
                out.push(make_compact_action(KIND_PAIR_IDX, lvl_idx, buf, 2, w_idx, prot_mask));
            }
        }
        if (hand.bj_cnt >= 2) {
            if (free_lead || can_beat(KIND_PAIR_IDX, BJ_RANK_IDX, 2, trick_kind, trick_rank, trick_size, lvl_idx)) {
                buf[0] = BJ_CARD_IDX;
                buf[1] = BJ_CARD_IDX;
                out.push(make_compact_action(KIND_PAIR_IDX, BJ_RANK_IDX, buf, 2, w_idx, prot_mask));
            }
        }
        if (hand.rj_cnt >= 2) {
            if (free_lead || can_beat(KIND_PAIR_IDX, RJ_RANK_IDX, 2, trick_kind, trick_rank, trick_size, lvl_idx)) {
                buf[0] = RJ_CARD_IDX;
                buf[1] = RJ_CARD_IDX;
                out.push(make_compact_action(KIND_PAIR_IDX, RJ_RANK_IDX, buf, 2, w_idx, prot_mask));
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Triple
    // -----------------------------------------------------------------------
    if (free_lead || trick_kind == KIND_TRIPLE_IDX) {
        const uint8_t nat_min = (hand.wild_cnt >= 2) ? 1 : static_cast<uint8_t>(3 - hand.wild_cnt);
        for (uint8_t r = 0; r < NUM_LEVELS; ++r) {
            if (hand.nat_rank_cnt[r] == 0) {
                continue;
            }
            if (!free_lead && !can_beat(KIND_TRIPLE_IDX, r, 3, trick_kind, trick_rank, trick_size, lvl_idx)) {
                continue;
            }
            const uint8_t nat_max = (hand.nat_rank_cnt[r] < 3) ? hand.nat_rank_cnt[r] : 3;
            for (uint8_t k = nat_min; k <= nat_max; ++k) {
                const uint8_t w_used = static_cast<uint8_t>(3 - k);
                for_each_rank_pick(slots[r], k, buf, [&]() {
                    append_wilds(buf + k, w_used, w_idx);
                    out.push(make_compact_action(KIND_TRIPLE_IDX, r, buf, 3, w_idx, prot_mask));
                });
            }
        }
        if (hand.wild_cnt >= 3) {
            if (free_lead || can_beat(KIND_TRIPLE_IDX, lvl_idx, 3, trick_kind, trick_rank, trick_size, lvl_idx)) {
                append_wilds(buf, 3, w_idx);
                out.push(make_compact_action(KIND_TRIPLE_IDX, lvl_idx, buf, 3, w_idx, prot_mask));
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. TriplePlus (ThreeWithTwo, 5 cards)
    // -----------------------------------------------------------------------
    if (hand.total >= 5 && (free_lead || trick_kind == KIND_TRIPLE_PLUS_IDX)) {
        // Subcase A: normal rank triple (1..3 nat + wilds) + joker pair (2 BJ or 2 RJ).
        const uint8_t joker_pairs[2] = {BJ_CARD_IDX, RJ_CARD_IDX};
        const bool has_joker_pair[2] = {hand.bj_cnt >= 2, hand.rj_cnt >= 2};
        const uint8_t nat_min_trip = (hand.wild_cnt >= 2) ? 1 : static_cast<uint8_t>(3 - hand.wild_cnt);

        for (int jp = 0; jp < 2; ++jp) {
            if (!has_joker_pair[jp]) {
                continue;
            }
            const uint8_t j_card = joker_pairs[jp];
            for (uint8_t r = 0; r < NUM_LEVELS; ++r) {
                if (hand.nat_rank_cnt[r] == 0) {
                    continue;
                }
                if (!free_lead && !can_beat(KIND_TRIPLE_PLUS_IDX, r, 5, trick_kind, trick_rank, trick_size, lvl_idx)) {
                    continue;
                }
                const uint8_t nat_max = (hand.nat_rank_cnt[r] < 3) ? hand.nat_rank_cnt[r] : 3;
                for (uint8_t k = nat_min_trip; k <= nat_max; ++k) {
                    const uint8_t w_used = static_cast<uint8_t>(3 - k);
                    for_each_rank_pick(slots[r], k, buf, [&]() {
                        append_wilds(buf + k, w_used, w_idx);
                        buf[3] = j_card;
                        buf[4] = j_card;
                        out.push(make_compact_action(KIND_TRIPLE_PLUS_IDX, r, buf, 5, w_idx, prot_mask));
                    });
                }
            }
        }

        // Subcase B: two distinct normal ranks r1 < r2.
        for (uint8_t r1 = 0; r1 < NUM_LEVELS - 1; ++r1) {
            if (hand.nat_rank_cnt[r1] == 0) {
                continue;
            }
            const uint8_t max_c1 = (hand.nat_rank_cnt[r1] < 3) ? hand.nat_rank_cnt[r1] : 3;
            for (uint8_t r2 = static_cast<uint8_t>(r1 + 1); r2 < NUM_LEVELS; ++r2) {
                if (hand.nat_rank_cnt[r2] == 0) {
                    continue;
                }
                const uint8_t max_c2 = (hand.nat_rank_cnt[r2] < 3) ? hand.nat_rank_cnt[r2] : 3;
                if (static_cast<int>(max_c1) + static_cast<int>(max_c2) + static_cast<int>(hand.wild_cnt) < 5) {
                    continue;
                }
                const uint8_t stronger =
                    (LEVEL_RANK_STRENGTH[lvl_idx][r2] > LEVEL_RANK_STRENGTH[lvl_idx][r1]) ? r2 : r1;
                for (uint8_t c1 = 1; c1 <= max_c1; ++c1) {
                    for (uint8_t c2 = 1; c2 <= max_c2; ++c2) {
                        const int sum_nat = static_cast<int>(c1) + static_cast<int>(c2);
                        if (sum_nat > 5) {
                            continue;
                        }
                        const int w_used = 5 - sum_nat;
                        if (w_used > static_cast<int>(hand.wild_cnt)) {
                            continue;
                        }
                        const uint8_t rank = (c1 == 3) ? r1 : ((c2 == 3) ? r2 : stronger);
                        if (!free_lead &&
                            !can_beat(KIND_TRIPLE_PLUS_IDX, rank, 5, trick_kind, trick_rank, trick_size, lvl_idx)) {
                            continue;
                        }
                        for_each_rank_pick(slots[r1], c1, buf, [&]() {
                            for_each_rank_pick(slots[r2], c2, buf + c1, [&]() {
                                append_wilds(buf + sum_nat, static_cast<uint8_t>(w_used), w_idx);
                                out.push(make_compact_action(KIND_TRIPLE_PLUS_IDX, rank, buf, 5, w_idx, prot_mask));
                            });
                        });
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 5. StraightTriple (TwoTrips, 6 cards)
    // -----------------------------------------------------------------------
    if (hand.total >= 6 && (free_lead || trick_kind == KIND_STRAIGHT_TRIPLE_IDX)) {
        uint8_t counts_nat[NUM_LEVELS]{};
        for (int w = 0; w < 13; ++w) {
            const uint8_t r0 = STRAIGHT_TRIPLE_WINDOWS[w][0];
            const uint8_t r1 = STRAIGHT_TRIPLE_WINDOWS[w][1];
            if (!free_lead && r1 <= trick_rank) {
                continue;
            }
            const uint8_t max0 = (hand.nat_rank_cnt[r0] < 3) ? hand.nat_rank_cnt[r0] : 3;
            const uint8_t max1 = (hand.nat_rank_cnt[r1] < 3) ? hand.nat_rank_cnt[r1] : 3;
            if (static_cast<int>(max0) + static_cast<int>(max1) + static_cast<int>(hand.wild_cnt) < 6) {
                continue;
            }
            for (uint8_t c0 = 0; c0 <= max0; ++c0) {
                for (uint8_t c1 = 0; c1 <= max1; ++c1) {
                    const int sum_nat = static_cast<int>(c0) + static_cast<int>(c1);
                    const int w_used = 6 - sum_nat;
                    if (w_used < 0 || w_used > static_cast<int>(hand.wild_cnt)) {
                        continue;
                    }
                    counts_nat[r0] = c0;
                    counts_nat[r1] = c1;
                    const uint8_t canon_rank = infer_sequence_high_rank(counts_nat, static_cast<uint8_t>(w_used), 3);
                    counts_nat[r0] = 0;
                    counts_nat[r1] = 0;
                    if (canon_rank == 255) {
                        continue;
                    }
                    if (!free_lead &&
                        !can_beat(KIND_STRAIGHT_TRIPLE_IDX, canon_rank, 6, trick_kind, trick_rank, trick_size, lvl_idx)) {
                        continue;
                    }
                    for_each_rank_pick(slots[r0], c0, buf, [&]() {
                        for_each_rank_pick(slots[r1], c1, buf + c0, [&]() {
                            append_wilds(buf + sum_nat, static_cast<uint8_t>(w_used), w_idx);
                            out.push(make_compact_action(
                                KIND_STRAIGHT_TRIPLE_IDX, canon_rank, buf, 6, w_idx, prot_mask
                            ));
                        });
                    });
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 6. StraightPair (ThreePair, 6 cards)
    // -----------------------------------------------------------------------
    if (hand.total >= 6 && (free_lead || trick_kind == KIND_STRAIGHT_PAIR_IDX)) {
        uint8_t counts_nat[NUM_LEVELS]{};
        for (int w = 0; w < 12; ++w) {
            const uint8_t r0 = STRAIGHT_PAIR_WINDOWS[w][0];
            const uint8_t r1 = STRAIGHT_PAIR_WINDOWS[w][1];
            const uint8_t r2 = STRAIGHT_PAIR_WINDOWS[w][2];
            if (!free_lead && r2 <= trick_rank) {
                continue;
            }
            const uint8_t max0 = (hand.nat_rank_cnt[r0] < 2) ? hand.nat_rank_cnt[r0] : 2;
            const uint8_t max1 = (hand.nat_rank_cnt[r1] < 2) ? hand.nat_rank_cnt[r1] : 2;
            const uint8_t max2 = (hand.nat_rank_cnt[r2] < 2) ? hand.nat_rank_cnt[r2] : 2;
            if (static_cast<int>(max0) + static_cast<int>(max1) + static_cast<int>(max2) +
                    static_cast<int>(hand.wild_cnt) < 6) {
                continue;
            }
            for (uint8_t c0 = 0; c0 <= max0; ++c0) {
                for (uint8_t c1 = 0; c1 <= max1; ++c1) {
                    for (uint8_t c2 = 0; c2 <= max2; ++c2) {
                        const int sum_nat = static_cast<int>(c0) + static_cast<int>(c1) + static_cast<int>(c2);
                        const int w_used = 6 - sum_nat;
                        if (w_used < 0 || w_used > static_cast<int>(hand.wild_cnt)) {
                            continue;
                        }
                        counts_nat[r0] = c0;
                        counts_nat[r1] = c1;
                        counts_nat[r2] = c2;
                        const uint8_t canon_rank =
                            infer_sequence_high_rank(counts_nat, static_cast<uint8_t>(w_used), 2);
                        counts_nat[r0] = 0;
                        counts_nat[r1] = 0;
                        counts_nat[r2] = 0;
                        if (canon_rank == 255) {
                            continue;
                        }
                        if (!free_lead &&
                            !can_beat(KIND_STRAIGHT_PAIR_IDX, canon_rank, 6, trick_kind, trick_rank, trick_size, lvl_idx)) {
                            continue;
                        }
                        for_each_rank_pick(slots[r0], c0, buf, [&]() {
                            for_each_rank_pick(slots[r1], c1, buf + c0, [&]() {
                                for_each_rank_pick(slots[r2], c2, buf + c0 + c1, [&]() {
                                    append_wilds(buf + sum_nat, static_cast<uint8_t>(w_used), w_idx);
                                    out.push(make_compact_action(
                                        KIND_STRAIGHT_PAIR_IDX, canon_rank, buf, 6, w_idx, prot_mask
                                    ));
                                });
                            });
                        });
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 7. Straight (5 cards, excluding plain StraightFlush)
    // -----------------------------------------------------------------------
    if (hand.total >= 5 && (free_lead || trick_kind == KIND_STRAIGHT_IDX)) {
        uint8_t counts_nat[NUM_LEVELS]{};
        uint8_t chosen[5]{};
        for (int w = 0; w < 10; ++w) {
            const uint8_t* win = STRAIGHT_WINDOWS[w];
            if (!free_lead && win[4] <= trick_rank) {
                continue;
            }
            uint8_t rem_nat[6]{};
            for (int i = 4; i >= 0; --i) {
                rem_nat[i] = static_cast<uint8_t>(rem_nat[i + 1] + (hand.nat_rank_cnt[win[i]] > 0 ? 1 : 0));
            }
            if (static_cast<int>(rem_nat[0]) + static_cast<int>(hand.wild_cnt) < 5) {
                continue;
            }
            gen_straight_dfs(
                win, slots, rem_nat, 0, 0, hand.wild_cnt, 0, counts_nat, chosen,
                w_idx, prot_mask, lvl_idx, free_lead, trick_kind, trick_rank, trick_size, out
            );
        }
    }

    // -----------------------------------------------------------------------
    // 8. Bomb (4..10 cards, always eligible unless trick is FourKings)
    // -----------------------------------------------------------------------
    if (hand.total >= 4 && (free_lead || trick_kind != KIND_FOUR_KINGS_IDX)) {
        int min_size = 4;
        if (!free_lead) {
            if (trick_kind == KIND_BOMB_IDX && trick_size > 4) {
                min_size = static_cast<int>(trick_size);
            } else if (trick_kind == KIND_STRAIGHT_FLUSH_IDX) {
                min_size = 6;
            }
        }
        for (uint8_t r = 0; r < NUM_LEVELS; ++r) {
            if (hand.nat_rank_cnt[r] == 0) {
                continue;
            }
            const int avail = static_cast<int>(hand.nat_rank_cnt[r]) + static_cast<int>(hand.wild_cnt);
            const int max_size = (avail < 10) ? avail : 10;
            for (int size = min_size; size <= max_size; ++size) {
                if (!free_lead &&
                    !can_beat(KIND_BOMB_IDX, r, static_cast<uint8_t>(size), trick_kind, trick_rank, trick_size, lvl_idx)) {
                    continue;
                }
                const int nat_min_i = size - static_cast<int>(hand.wild_cnt);
                const uint8_t nat_min = (nat_min_i > 1) ? static_cast<uint8_t>(nat_min_i) : 1;
                const uint8_t nat_max =
                    (static_cast<int>(hand.nat_rank_cnt[r]) < size) ? hand.nat_rank_cnt[r] : static_cast<uint8_t>(size);
                const uint8_t sz = static_cast<uint8_t>(size);
                for (uint8_t k = nat_min; k <= nat_max; ++k) {
                    const uint8_t w_used = static_cast<uint8_t>(sz - k);
                    for_each_rank_pick(slots[r], k, buf, [&, r, k, w_used, sz]() {
                        append_wilds(buf + k, w_used, w_idx);
                        const uint8_t n_emit = (sz <= 10) ? sz : static_cast<uint8_t>(10);
                        out.push(make_compact_action(
                            KIND_BOMB_IDX, r, buf, n_emit, w_idx, prot_mask
                        ));
                    });
                }
            }
        }
        // Pure-wild Bomb (possible only on synthetic hands with wild_cnt >= 4).
        if (hand.wild_cnt >= 4) {
            const int max_pw = (hand.wild_cnt < 10) ? static_cast<int>(hand.wild_cnt) : 10;
            for (int size = min_size; size <= max_pw; ++size) {
                const uint8_t sz = static_cast<uint8_t>(size);
                if (!free_lead &&
                    !can_beat(KIND_BOMB_IDX, lvl_idx, sz, trick_kind, trick_rank, trick_size, lvl_idx)) {
                    continue;
                }
                const uint8_t n_emit = (sz <= 10) ? sz : static_cast<uint8_t>(10);
                append_wilds(buf, n_emit, w_idx);
                out.push(make_compact_action(
                    KIND_BOMB_IDX, lvl_idx, buf, n_emit, w_idx, prot_mask
                ));
            }
        }
    }

    // -----------------------------------------------------------------------
    // 9. StraightFlush (5 cards, beats non-bombs and 4B/5B/smaller SF)
    // -----------------------------------------------------------------------
    if (hand.total >= 5 &&
        (free_lead || (trick_kind != KIND_FOUR_KINGS_IDX && !(trick_kind == KIND_BOMB_IDX && trick_size >= 6)))) {
        uint8_t counts_nat[NUM_LEVELS]{};
        uint8_t chosen[5]{};
        for (uint8_t s = 0; s < 4; ++s) {
            const uint16_t sm = hand.suit_mask[s];
            if (std::popcount(sm) + static_cast<int>(hand.wild_cnt) < 5) {
                continue;
            }
            for (int w = 0; w < 10; ++w) {
                const uint8_t* win = STRAIGHT_WINDOWS[w];
                if (!free_lead && trick_kind == KIND_STRAIGHT_FLUSH_IDX && win[4] <= trick_rank) {
                    continue;
                }
                const uint16_t ov = static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[w]);
                if (std::popcount(ov) + static_cast<int>(hand.wild_cnt) < 5) {
                    continue;
                }
                uint8_t rem_nat[6]{};
                for (int i = 4; i >= 0; --i) {
                    rem_nat[i] = static_cast<uint8_t>(rem_nat[i + 1] + (((sm >> win[i]) & 1u) != 0u ? 1 : 0));
                }
                gen_sf_dfs(
                    win, s, sm, rem_nat, 0, 0, hand.wild_cnt, counts_nat, chosen,
                    w_idx, prot_mask, lvl_idx, free_lead, trick_kind, trick_rank, trick_size, out
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // 10. FourKings (4 cards, beats everything except another FourKings)
    // -----------------------------------------------------------------------
    if (hand.bj_cnt >= 2 && hand.rj_cnt >= 2) {
        if (free_lead || can_beat(KIND_FOUR_KINGS_IDX, RJ_RANK_IDX, 4, trick_kind, trick_rank, trick_size, lvl_idx)) {
            buf[0] = BJ_CARD_IDX;
            buf[1] = BJ_CARD_IDX;
            buf[2] = RJ_CARD_IDX;
            buf[3] = RJ_CARD_IDX;
            out.push(make_compact_action(KIND_FOUR_KINGS_IDX, RJ_RANK_IDX, buf, 4, w_idx, prot_mask));
        }
    }

    // -----------------------------------------------------------------------
    // Final deterministic sort by (canon_key, tiebreak) + in-place dedup
    // -----------------------------------------------------------------------
    std::sort(
        out.items.begin(),
        out.items.end(),
        [](const CompactAction& a, const CompactAction& b) noexcept {
            if (a.canon_key != b.canon_key) {
                return a.canon_key < b.canon_key;
            }
            return a.tiebreak < b.tiebreak;
        }
    );

    size_t write = 0;
    const size_t total_n = out.items.size();
    for (size_t i = 0; i < total_n; ++i) {
        if (write == 0 || out.items[i].canon_key != out.items[write - 1].canon_key) {
            if (write != i) {
                out.items[write] = out.items[i];
            }
            ++write;
        }
    }
    out.items.resize(write);
}

}  // namespace danks_v5
