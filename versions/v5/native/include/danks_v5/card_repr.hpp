// Core card representation, 128-bit zero-overflow CanonKey, 60-bit tiebreak,
// flush-window protection mask, and exact Guandan beat comparison helpers for DanKS v5.0.
#pragma once

#include <algorithm>
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "danks_v5/schema_constants.hpp"

namespace danks_v5 {

// Strictly aligned with DanKS_v5/core/schema.py:
//   card_id 0..51 = suit * 13 + nat_rank (suit: S=0, H=1, C=2, D=3; nat_rank: 2=0..A=12)
//   card_id 52 = BJ, 53 = RJ
struct HandState {
    uint8_t cnt[CARD_DIM]{};             // physical card counts (0/1/2 in standard double-deck)
    uint8_t nat_rank_cnt[NUM_LEVELS]{};  // non-wild natural rank counts (excludes H{lvl})
    uint16_t suit_mask[4]{};             // per-suit 13-bit presence mask (H excludes lvl bit)
    uint8_t wild_cnt = 0;                // count of H{lvl}
    uint8_t bj_cnt = 0;                  // count of BJ
    uint8_t rj_cnt = 0;                  // count of RJ
    uint8_t total = 0;                   // total cards in hand

    inline void clear() noexcept {
        std::memset(cnt, 0, sizeof(cnt));
        std::memset(nat_rank_cnt, 0, sizeof(nat_rank_cnt));
        std::memset(suit_mask, 0, sizeof(suit_mask));
        wild_cnt = 0;
        bj_cnt = 0;
        rj_cnt = 0;
        total = 0;
    }

    inline void rebuild_from_counts(uint8_t lvl_idx) noexcept {
        std::memset(nat_rank_cnt, 0, sizeof(nat_rank_cnt));
        std::memset(suit_mask, 0, sizeof(suit_mask));
        const uint8_t w_idx = wild_card_idx(lvl_idx);
        uint8_t tot = 0;
        for (int s = 0; s < 4; ++s) {
            uint16_t sm = 0;
            const int base = s * NUM_LEVELS;
            for (int r = 0; r < NUM_LEVELS; ++r) {
                const int c = base + r;
                const uint8_t n = cnt[c];
                tot = static_cast<uint8_t>(tot + n);
                if (n > 0 && c != w_idx) {
                    nat_rank_cnt[r] = static_cast<uint8_t>(nat_rank_cnt[r] + n);
                    sm |= static_cast<uint16_t>(1u << r);
                }
            }
            suit_mask[s] = sm;
        }
        wild_cnt = cnt[w_idx];
        bj_cnt = cnt[BJ_CARD_IDX];
        rj_cnt = cnt[RJ_CARD_IDX];
        tot = static_cast<uint8_t>(tot + bj_cnt + rj_cnt);
        total = tot;
    }

    inline void remove_cards(const uint8_t* cards, uint8_t n, uint8_t lvl_idx) {
        const uint8_t w_idx = wild_card_idx(lvl_idx);
        for (uint8_t i = 0; i < n; ++i) {
            const uint8_t c = cards[i];
            if (c >= CARD_DIM || cnt[c] == 0) {
                throw std::runtime_error("HandState::remove_cards: card not present in hand");
            }
            --cnt[c];
            --total;
            if (c == BJ_CARD_IDX) {
                --bj_cnt;
            } else if (c == RJ_CARD_IDX) {
                --rj_cnt;
            } else if (c == w_idx) {
                --wild_cnt;
            } else {
                const int s = c / NUM_LEVELS;
                const int r = c % NUM_LEVELS;
                --nat_rank_cnt[r];
                if (cnt[c] == 0) {
                    suit_mask[s] &= static_cast<uint16_t>(~(1u << r));
                }
            }
        }
    }
};

// 128-bit overflow-free canonical sort & dedup key.
// 67 protected/unprotected ASCII tokens need 7 bits each; 10-card bomb needs 70 bits + 12 header bits = 82 bits.
struct CanonKey {
    uint64_t hi = 0;  // [63..60]=kind(4), [59..56]=rank(4), [55..52]=n_cards(4), [51..3]=tok[0..6](7x7), [2..0]=0
    uint64_t lo = 0;  // [63..57]=tok[7](7), [56..50]=tok[8](7), [49..43]=tok[9](7), [42..0]=0

    constexpr bool operator==(const CanonKey& o) const noexcept = default;
    constexpr auto operator<=>(const CanonKey& o) const noexcept = default;
};

// Fixed 40-byte POD action, stack-friendly and directly sortable.
struct alignas(8) CompactAction {
    CanonKey canon_key{};   // 128-bit exact canonical equivalence & output-order key (PASS = {0, 0})
    uint64_t tiebreak = 0;  // 60-bit MSB-first tiebreak: sum_{k=0}^{n-1} (cards[k] << (54 - 6*k))
    uint8_t kind = 0;       // 0..10 (ACTION_KINDS)
    uint8_t rank = PASS_RANK_IDX;  // 0..15 (ALL_RANKS)
    uint8_t n_cards = 0;    // 0..10
    uint8_t cards[10]{};    // physical card IDs sorted ascending (S < H < C < D < BJ < RJ)
    uint8_t _pad[3]{};
};

static_assert(sizeof(CompactAction) == 40, "CompactAction must remain a compact 40-byte POD");

// Contiguous pre-reserved action buffer (zero heap allocs on normal hands; dynamic growth on extreme synthetic hands).
struct ActionList {
    static constexpr size_t INITIAL_RESERVE = 4096;
    std::vector<CompactAction> items;

    ActionList() { items.reserve(INITIAL_RESERVE); }
    inline void clear() noexcept { items.clear(); }
    inline void push(const CompactAction& a) { items.push_back(a); }
    inline int size() const noexcept { return static_cast<int>(items.size()); }
    inline bool empty() const noexcept { return items.empty(); }
    inline const CompactAction& operator[](int i) const noexcept {
        return items[static_cast<size_t>(i)];
    }
    inline CompactAction& operator[](int i) noexcept {
        return items[static_cast<size_t>(i)];
    }
};

// Exact replica of DanKS_v5/core/canonical.py::compute_protected_cards (< 50 ns).
inline uint64_t compute_protected_mask(const HandState& h, uint8_t /*lvl_idx*/) noexcept {
    if (h.total < 5) {
        return 0ULL;
    }
    const int min_nonwild = 5 - static_cast<int>(h.wild_cnt);
    uint64_t prot = 0ULL;
    if (min_nonwild <= 0) {
        for (int s = 0; s < 4; ++s) {
            prot |= (static_cast<uint64_t>(h.suit_mask[s]) << (s * NUM_LEVELS));
        }
        return prot;
    }
    for (int s = 0; s < 4; ++s) {
        const uint16_t sm = h.suit_mask[s];  // H suit already excludes H{lvl}
        if (std::popcount(sm) < min_nonwild) {
            continue;
        }
        uint16_t suit_prot = 0;
        for (int w = 0; w < 10; ++w) {
            const uint16_t ov = static_cast<uint16_t>(sm & FLUSH_WINDOW_MASK[w]);
            if (std::popcount(ov) + static_cast<int>(h.wild_cnt) >= 5) {
                suit_prot = static_cast<uint16_t>(suit_prot | ov);
            }
        }
        prot |= (static_cast<uint64_t>(suit_prot) << (s * NUM_LEVELS));
    }
    return prot;
}

inline void sort_small_u8(uint8_t* arr, uint8_t n) noexcept {
    for (uint8_t i = 1; i < n; ++i) {
        const uint8_t v = arr[i];
        int j = static_cast<int>(i) - 1;
        while (j >= 0 && arr[j] > v) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = v;
    }
}

// 60-bit overflow-free MSB-first tiebreak (sorted_cards[0..n_cards-1] sorted ascending in 0..53).
inline uint64_t pack_tiebreak(const uint8_t* sorted_cards, uint8_t n_cards) noexcept {
    uint64_t tb = 0;
    for (uint8_t k = 0; k < n_cards; ++k) {
        tb |= (static_cast<uint64_t>(sorted_cards[k]) << (54 - 6 * k));
    }
    return tb;
}

// 128-bit overflow-free CanonKey matching canonical.py (kind_idx, rank_idx, n_cards, sorted ASCII tokens).
inline CanonKey pack_canon_key(
    uint8_t kind,
    uint8_t rank,
    const uint8_t* cards,
    uint8_t n_cards,
    uint8_t wild_idx,
    uint64_t prot_mask
) noexcept {
    if (kind == KIND_PASS_IDX) {
        return CanonKey{0ULL, 0ULL};
    }
    uint8_t tok[10]{};
    const bool is_sf = (kind == KIND_STRAIGHT_FLUSH_IDX);
    for (uint8_t k = 0; k < n_cards; ++k) {
        const uint8_t c = cards[k];
        const int is_prot =
            (is_sf || c >= BJ_CARD_IDX || c == wild_idx || ((prot_mask >> c) & 1ULL) != 0ULL)
                ? 1
                : 0;
        tok[k] = ASCII_TOKEN_RANK[is_prot][c];
    }
    sort_small_u8(tok, n_cards);

    uint64_t hi = (static_cast<uint64_t>(kind) << 60) |
                  (static_cast<uint64_t>(rank) << 56) |
                  (static_cast<uint64_t>(n_cards) << 52);
    uint64_t lo = 0ULL;
    const uint8_t hi_cnt = n_cards < 7 ? n_cards : 7;
    for (uint8_t k = 0; k < hi_cnt; ++k) {
        hi |= (static_cast<uint64_t>(tok[k]) << (45 - 7 * k));
    }
    for (uint8_t k = 7; k < n_cards; ++k) {
        lo |= (static_cast<uint64_t>(tok[k]) << (57 - 7 * (k - 7)));
    }
    return CanonKey{hi, lo};
}

inline CompactAction make_pass_action() noexcept {
    CompactAction a{};
    a.canon_key = CanonKey{0ULL, 0ULL};
    a.tiebreak = 0ULL;
    a.kind = KIND_PASS_IDX;
    a.rank = PASS_RANK_IDX;
    a.n_cards = 0;
    return a;
}

inline CompactAction make_compact_action(
    uint8_t kind,
    uint8_t rank,
    const uint8_t* raw_cards,
    uint8_t n_cards,
    uint8_t wild_idx,
    uint64_t prot_mask
) noexcept {
    CompactAction a{};
    a.kind = kind;
    a.rank = rank;
    a.n_cards = n_cards;
    for (uint8_t k = 0; k < n_cards; ++k) {
        a.cards[k] = raw_cards[k];
    }
    sort_small_u8(a.cards, n_cards);
    a.tiebreak = pack_tiebreak(a.cards, n_cards);
    a.canon_key = pack_canon_key(kind, rank, a.cards, n_cards, wild_idx, prot_mask);
    return a;
}

// Packed bomb-family total-order comparison key matching python_rules._bomb_key & features._bomb_beat_key.
inline uint32_t bomb_beat_key(uint8_t kind, uint8_t size, uint8_t rank, uint8_t lvl_idx) noexcept {
    if (kind == KIND_FOUR_KINGS_IDX) {
        return 100u << 16;
    }
    if (kind == KIND_STRAIGHT_FLUSH_IDX) {
        return (70u << 16) | static_cast<uint32_t>(rank);
    }
    const uint32_t lvl_str = static_cast<uint32_t>(LEVEL_RANK_STRENGTH[lvl_idx][rank]);
    if (size >= 6) {
        const uint32_t tier = 80u + (size < 10u ? static_cast<uint32_t>(size) : 10u);
        return (tier << 16) | (static_cast<uint32_t>(size) << 8) | lvl_str;
    }
    if (size == 5) {
        return (60u << 16) | (5u << 8) | lvl_str;
    }
    return (50u << 16) | (static_cast<uint32_t>(size) << 8) | lvl_str;
}

// Exact replica of guandan/engine/python_rules.py::can_beat.
inline bool can_beat(
    uint8_t a_kind,
    uint8_t a_rank,
    uint8_t a_size,
    uint8_t g_kind,
    uint8_t g_rank,
    uint8_t g_size,
    uint8_t lvl_idx
) noexcept {
    if (g_kind == KIND_PASS_IDX) {
        return a_kind != KIND_PASS_IDX;
    }
    if (a_kind == KIND_PASS_IDX) {
        return false;
    }
    const bool a_bomb = IS_BOMB_KIND_LUT[a_kind];
    const bool g_bomb = IS_BOMB_KIND_LUT[g_kind];
    if (a_bomb) {
        if (!g_bomb) {
            return true;
        }
        return bomb_beat_key(a_kind, a_size, a_rank, lvl_idx) >
               bomb_beat_key(g_kind, g_size, g_rank, lvl_idx);
    }
    if (g_bomb) {
        return false;
    }
    if (a_kind != g_kind || a_size != g_size) {
        return false;
    }
    if (IS_SEQUENCE_KIND_LUT[a_kind]) {
        return a_rank > g_rank;  // natural rank order: 2=0 .. A=12
    }
    return LEVEL_RANK_STRENGTH[lvl_idx][a_rank] > LEVEL_RANK_STRENGTH[lvl_idx][g_rank];
}

}  // namespace danks_v5
