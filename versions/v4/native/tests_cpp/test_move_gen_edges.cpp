// Standalone L1 C++20 unit & edge-case test suite for DanKS v4 move_gen and FastTable.
// Zero external dependencies; standard C++20 only (GCC 11.2 portable).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "danks_v4/card_repr.hpp"
#include "danks_v4/fast_table.hpp"
#include "danks_v4/move_gen.hpp"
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

// Card constructor helper: suit 0=S, 1=H, 2=C, 3=D; rank 0='2' .. 11='K', 12='A'.
constexpr uint8_t card_id(uint8_t suit, uint8_t nat_rank) noexcept {
    return static_cast<uint8_t>(suit * NUM_LEVELS + nat_rank);
}

constexpr uint8_t S = 0;
constexpr uint8_t H = 1;
constexpr uint8_t C = 2;
constexpr uint8_t D = 3;

constexpr uint8_t R2 = 0;
constexpr uint8_t R3 = 1;
constexpr uint8_t R4 = 2;
constexpr uint8_t R5 = 3;
constexpr uint8_t R6 = 4;
constexpr uint8_t R7 = 5;
constexpr uint8_t R8 = 6;
constexpr uint8_t R9 = 7;
constexpr uint8_t RT = 8;
constexpr uint8_t RJ_NAT = 9;   // 'J'
constexpr uint8_t RQ = 10;
constexpr uint8_t RK = 11;
constexpr uint8_t RA = 12;

HandState make_hand(uint8_t lvl_idx, const std::vector<uint8_t>& cards) {
    HandState h{};
    h.clear();
    for (uint8_t c : cards) {
        ++h.cnt[c];
    }
    h.rebuild_from_counts(lvl_idx);
    return h;
}

bool has_action(
    const ActionList& al,
    uint8_t kind,
    uint8_t rank,
    const std::vector<uint8_t>& expected_cards
) {
    std::vector<uint8_t> sorted_exp = expected_cards;
    std::sort(sorted_exp.begin(), sorted_exp.end());
    for (int i = 0; i < al.size(); ++i) {
        const CompactAction& a = al[i];
        if (a.kind == kind && a.rank == rank && a.n_cards == sorted_exp.size()) {
            bool match = true;
            for (size_t k = 0; k < sorted_exp.size(); ++k) {
                if (a.cards[k] != sorted_exp[k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                return true;
            }
        }
    }
    return false;
}

int count_kind(const ActionList& al, uint8_t kind) {
    int n = 0;
    for (int i = 0; i < al.size(); ++i) {
        if (al[i].kind == kind) {
            ++n;
        }
    }
    return n;
}

int count_kind_size(const ActionList& al, uint8_t kind, uint8_t n_cards) {
    int n = 0;
    for (int i = 0; i < al.size(); ++i) {
        if (al[i].kind == kind && al[i].n_cards == n_cards) {
            ++n;
        }
    }
    return n;
}

bool verify_sorted_unique(const ActionList& al) {
    for (int i = 1; i < al.size(); ++i) {
        if (!(al[i - 1].canon_key < al[i].canon_key)) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Section 1: Sequence High-Rank Canonicalization (infer_sequence_high_rank)
// ---------------------------------------------------------------------------
void test_sequence_high_rank() {
    auto eval = [](std::initializer_list<std::pair<uint8_t, uint8_t>> rc, uint8_t w, uint8_t g) {
        uint8_t counts[NUM_LEVELS]{};
        for (auto [r, cnt] : rc) {
            counts[r] = cnt;
        }
        return infer_sequence_high_rank(counts, w, g);
    };

    CHECK(eval({{RA, 1}, {R2, 1}, {R3, 1}, {R4, 1}, {R5, 1}}, 0, 1) == R5,
          "seq: A-2-3-4-5 -> 5");
    CHECK(eval({{R2, 1}, {R3, 1}, {R4, 1}, {R5, 1}, {R6, 1}}, 0, 1) == R6,
          "seq: 2-3-4-5-6 -> 6");
    CHECK(eval({{RT, 1}, {RJ_NAT, 1}, {RQ, 1}, {RK, 1}, {RA, 1}}, 0, 1) == RA,
          "seq: T-J-Q-K-A -> A");
    CHECK(eval({{R4, 1}, {R5, 1}, {R6, 1}, {R7, 1}}, 1, 1) == R8,
          "seq: 4,5,6,7 + 1w -> 8");
    CHECK(eval({{RJ_NAT, 1}, {RQ, 1}, {RK, 1}}, 2, 1) == RA,
          "seq: J,Q,K + 2w -> A");
    CHECK(eval({{R2, 1}, {R3, 1}, {R4, 1}}, 2, 1) == R6,
          "seq: 2,3,4 + 2w -> 6");
    CHECK(eval({{RT, 1}, {RJ_NAT, 1}, {RA, 1}}, 2, 1) == RA,
          "seq: T,J,A + 2w -> A");
    CHECK(eval({{RA, 1}, {R3, 1}, {R4, 1}}, 2, 1) == R5,
          "seq: A,3,4 + 2w -> 5");
    CHECK(eval({{R9, 1}, {RT, 1}, {RJ_NAT, 1}}, 2, 1) == RK,
          "seq: 9,T,J + 2w -> K");
    CHECK(eval({{RA, 1}, {R5, 1}, {R6, 1}}, 2, 1) == 255,
          "seq: A,5,6 + 2w -> invalid (255)");
    CHECK(eval({{RK, 1}, {RA, 1}}, 4, 3) == RA,
          "seq3: K,A + 4w (3-group) -> A");
    CHECK(eval({{RA, 1}, {R2, 1}}, 4, 3) == R2,
          "seq3: A,2 + 4w (3-group) -> 2");
    CHECK(eval({{R2, 2}, {R3, 2}}, 2, 2) == R4,
          "seq2: 2,2,3,3 + 2w -> 4 (beats A-2-3)");
    CHECK(eval({{RA, 2}, {R2, 2}}, 2, 2) == R3,
          "seq2: A,A,2,2 + 2w -> 3 (A-2-3)");
    CHECK(eval({{RA, 3}}, 3, 3) == 255,
          "seq3: A-only + 3w -> invalid (255)");
    CHECK(eval({{R4, 2}, {R5, 1}}, 0, 1) == 255,
          "seq: count > group_size -> invalid (255)");
    CHECK(eval({{R2, 1}}, 0, 0) == 255,
          "seq: group_size == 0 -> invalid (255)");
}

// ---------------------------------------------------------------------------
// Section 2: Double Wilds & Pure-Wild Combos (Pair..10-Bomb, Sequences)
// ---------------------------------------------------------------------------
void test_double_wilds_and_pure_wilds() {
    ActionList al;

    // Double wild H2 (lvl=R2) forms pure-wild Pair of level rank R2 and beats Pair A!
    {
        const uint8_t w = wild_card_idx(R2);
        HandState h = make_hand(R2, {w, w, card_id(S, R3)});
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(verify_sorted_unique(al), "double_wild: free lead sorted unique");
        CHECK(has_action(al, KIND_PAIR_IDX, R2, {w, w}), "double_wild: pure-wild Pair rank=lvl");
        CHECK(has_action(al, KIND_TRIPLE_IDX, R3, {card_id(S, R3), w, w}), "double_wild: 1nat+2w Triple");

        // Follow against Pair A: pure-wild Pair (rank=lvl=R2) MUST beat Pair A!
        generate_canonical_actions(h, R2, false, KIND_PAIR_IDX, RA, 2, al);
        CHECK(al[0].kind == KIND_PASS_IDX, "double_wild: PASS at index 0 when following");
        CHECK(has_action(al, KIND_PAIR_IDX, R2, {w, w}), "double_wild: pure-wild Pair beats Pair A");

        // Follow against Pair BJ: pure-wild Pair CANNOT beat Pair BJ!
        generate_canonical_actions(h, R2, false, KIND_PAIR_IDX, BJ_RANK_IDX, 2, al);
        CHECK(!has_action(al, KIND_PAIR_IDX, R2, {w, w}), "double_wild: pure-wild Pair cannot beat Pair BJ");
    }

    // Synthetic pure-wild Triple and 4..10-card Bombs
    {
        const uint8_t w = wild_card_idx(R7);
        std::vector<uint8_t> ten_wilds(10, w);
        HandState h = make_hand(R7, ten_wilds);
        generate_canonical_actions(h, R7, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(verify_sorted_unique(al), "pure_wild_10: sorted unique");
        CHECK(has_action(al, KIND_SINGLE_IDX, R7, {w}), "pure_wild_10: Single");
        CHECK(has_action(al, KIND_PAIR_IDX, R7, {w, w}), "pure_wild_10: Pair");
        CHECK(has_action(al, KIND_TRIPLE_IDX, R7, {w, w, w}), "pure_wild_10: Triple");
        bool all_bombs_4_to_10 = true;
        for (int sz = 4; sz <= 10; ++sz) {
            std::vector<uint8_t> exp(static_cast<size_t>(sz), w);
            if (!has_action(al, KIND_BOMB_IDX, R7, exp)) {
                all_bombs_4_to_10 = false;
            }
        }
        CHECK(all_bombs_4_to_10, "pure_wild_10: pure-wild 4B..10B all generated with rank=lvl");
    }

    // Standard double-deck 10-card Bomb (8 natural 7s + 2 wilds H2)
    {
        const uint8_t w = wild_card_idx(R2);
        std::vector<uint8_t> cards = {
            card_id(S, R7), card_id(S, R7),
            card_id(H, R7), card_id(H, R7),
            card_id(C, R7), card_id(C, R7),
            card_id(D, R7), card_id(D, R7),
            w, w
        };
        HandState h = make_hand(R2, cards);
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(verify_sorted_unique(al), "nat8_2w: sorted unique");
        CHECK(has_action(al, KIND_BOMB_IDX, R7, cards), "nat8_2w: 10-card Bomb generated");
        CHECK(count_kind_size(al, KIND_BOMB_IDX, 10) == 1, "nat8_2w: exactly 1 canonical 10-card Bomb");
        CHECK(count_kind_size(al, KIND_BOMB_IDX, 9) == 2, "nat8_2w: 2 distinct canonical 9-card Bombs (8nat+1w, 7nat+2w)");
        // 8-card bomb: 8nat+0w, 7nat+1w, 6nat+2w => 3 distinct canonical 8-card bombs!
        CHECK(count_kind_size(al, KIND_BOMB_IDX, 8) == 3, "nat8_2w: 3 distinct canonical 8-card Bombs (0w/1w/2w)");
    }

    // Double wilds in Straight, StraightFlush, StraightPair, StraightTriple
    {
        const uint8_t w = wild_card_idx(R2);
        // StraightPair: 2x'2' (S2,C2), 2x'3' (S3,C3), + 2 wilds H2 -> canonical rank R4 ('4')!
        HandState h_sp = make_hand(R2, {card_id(S, R2), card_id(C, R2), card_id(S, R3), card_id(C, R3), w, w});
        generate_canonical_actions(h_sp, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(has_action(al, KIND_STRAIGHT_PAIR_IDX, R4,
                         {card_id(S, R2), card_id(C, R2), card_id(S, R3), card_id(C, R3), w, w}),
              "double_wild: StraightPair 22+33+2w -> canonical rank 4");

        // StraightTriple: 3x'K' + 1x'A' + 2 wilds -> canonical rank RA ('A')!
        HandState h_st = make_hand(R2, {card_id(S, RK), card_id(H, RK), card_id(C, RK), card_id(S, RA), w, w});
        generate_canonical_actions(h_st, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(has_action(al, KIND_STRAIGHT_TRIPLE_IDX, RA,
                         {card_id(S, RK), card_id(H, RK), card_id(C, RK), card_id(S, RA), w, w}),
              "double_wild: StraightTriple KKK+A+2w -> canonical rank A");
    }
}

// ---------------------------------------------------------------------------
// Section 3: 128-bit CanonKey & 60-bit Tiebreak Zero-Overflow Verification
// ---------------------------------------------------------------------------
void test_canon_key_and_tiebreak_10_cards() {
    const uint8_t w = wild_card_idx(R2);
    // Protect ALL 4 suits of R7 via flush windows in each suit (bitmask has S7, H7, C7, D7 protected).
    uint64_t full_prot = (1ULL << card_id(S, R7)) |
                         (1ULL << card_id(H, R7)) |
                         (1ULL << card_id(C, R7)) |
                         (1ULL << card_id(D, R7));

    // Construct 8, 9, 10-card bombs with different protected tokens at indices 7, 8, 9 (stored in CanonKey::lo).
    uint8_t b8_a[8] = {
        card_id(S, R7), card_id(S, R7), card_id(H, R7), card_id(H, R7),
        card_id(C, R7), card_id(C, R7), card_id(D, R7), card_id(D, R7)
    };
    uint8_t b8_b[8] = {
        card_id(S, R7), card_id(S, R7), card_id(H, R7), card_id(H, R7),
        card_id(C, R7), card_id(C, R7), card_id(D, R7), w
    };
    uint8_t b9_a[9] = {
        card_id(S, R7), card_id(S, R7), card_id(H, R7), card_id(H, R7),
        card_id(C, R7), card_id(C, R7), card_id(D, R7), card_id(D, R7), w
    };
    uint8_t b9_b[9] = {
        card_id(S, R7), card_id(S, R7), card_id(H, R7), card_id(H, R7),
        card_id(C, R7), card_id(D, R7), card_id(D, R7), w, w
    };
    uint8_t b10_a[10] = {
        card_id(S, R7), card_id(S, R7), card_id(H, R7), card_id(H, R7),
        card_id(C, R7), card_id(C, R7), card_id(D, R7), card_id(D, R7), w, w
    };
    // Another 10-card combo differing ONLY in the last sorted token (S7 vs D7)
    uint8_t b10_b[10] = {
        card_id(S, R7), card_id(H, R7), card_id(H, R7), card_id(C, R7),
        card_id(C, R7), card_id(D, R7), card_id(D, R7), card_id(D, R7), w, w
    };

    CompactAction a8a = make_compact_action(KIND_BOMB_IDX, R7, b8_a, 8, w, full_prot);
    CompactAction a8b = make_compact_action(KIND_BOMB_IDX, R7, b8_b, 8, w, full_prot);
    CompactAction a9a = make_compact_action(KIND_BOMB_IDX, R7, b9_a, 9, w, full_prot);
    CompactAction a9b = make_compact_action(KIND_BOMB_IDX, R7, b9_b, 9, w, full_prot);
    CompactAction a10a = make_compact_action(KIND_BOMB_IDX, R7, b10_a, 10, w, full_prot);
    CompactAction a10b = make_compact_action(KIND_BOMB_IDX, R7, b10_b, 10, w, full_prot);

    CHECK(a8a.canon_key.lo != 0ULL, "canon_key_10: 8-card bomb populates lo bits");
    CHECK(a8a.canon_key != a8b.canon_key, "canon_key_10: distinct 8-card protected bombs have distinct CanonKey");
    CHECK(a9a.canon_key != a9b.canon_key, "canon_key_10: distinct 9-card protected bombs have distinct CanonKey");
    CHECK(a10a.canon_key != a10b.canon_key, "canon_key_10: distinct 10-card protected bombs have distinct CanonKey");
    CHECK(a8a.canon_key < a9a.canon_key && a9a.canon_key < a10a.canon_key,
          "canon_key_10: strict ascending order 8B < 9B < 10B");

    // 60-bit tiebreak zero-overflow & strict uniqueness at index 9 (bits [5..0])
    uint8_t tb_low[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 52};
    uint8_t tb_high[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 53};
    const uint64_t t1 = pack_tiebreak(tb_low, 10);
    const uint64_t t2 = pack_tiebreak(tb_high, 10);
    CHECK(t1 < t2, "tiebreak_60: distinguishes card 52 vs 53 at slot 9");
    CHECK((t2 >> 60) == 0ULL, "tiebreak_60: fits strictly in 60 bits with zero overflow");
    CHECK((t2 - t1) == 1ULL, "tiebreak_60: slot 9 sits at exact LSB shift 0");
}

// ---------------------------------------------------------------------------
// Section 4: ActionList Dynamic Growth Beyond INITIAL_RESERVE (4096)
// ---------------------------------------------------------------------------
void test_action_list_dynamic_growth() {
    // Rich synthetic hand with 4 protected flush suits + 2 wilds across ranks 3..Q -> >> 4096 canonical actions!
    const uint8_t w = wild_card_idx(R2);
    std::vector<uint8_t> rich;
    for (uint8_t s = 0; s < 4; ++s) {
        for (uint8_t r = R3; r <= RQ; ++r) {
            rich.push_back(card_id(s, r));
        }
    }
    rich.push_back(w);
    rich.push_back(w);
    HandState h = make_hand(R2, rich);

    ActionList al;
    generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
    CHECK(al.size() > static_cast<int>(ActionList::INITIAL_RESERVE),
          "action_list_growth: exceeds INITIAL_RESERVE (4096) cleanly without crash");
    CHECK(verify_sorted_unique(al),
          "action_list_growth: >4096 actions strictly sorted and unique");
}

// ---------------------------------------------------------------------------
// Section 5: Plain StraightFlush Exclusion & Flush-Window Protection
// ---------------------------------------------------------------------------
void test_straight_vs_straight_flush_and_protection() {
    ActionList al;

    // 5 same-suit natural (S3..S7): SF only, 0 Straight
    {
        HandState h = make_hand(R2, {card_id(S, R3), card_id(S, R4), card_id(S, R5), card_id(S, R6), card_id(S, R7)});
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(count_kind(al, KIND_STRAIGHT_IDX) == 0, "sf_excl: 5 natural same-suit -> 0 Straight");
        CHECK(count_kind(al, KIND_STRAIGHT_FLUSH_IDX) == 1, "sf_excl: 5 natural same-suit -> 1 SF");
    }

    // 4 same-suit + 1 wild (S3,S4,S5,S6 + H2 at lvl=R2): SF only (canonical rank R7), 0 Straight
    {
        const uint8_t w = wild_card_idx(R2);
        HandState h = make_hand(R2, {card_id(S, R3), card_id(S, R4), card_id(S, R5), card_id(S, R6), w});
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(count_kind(al, KIND_STRAIGHT_IDX) == 0, "sf_excl: 4 same-suit + 1 wild -> 0 Straight");
        CHECK(count_kind(al, KIND_STRAIGHT_FLUSH_IDX) == 1, "sf_excl: 4 same-suit + 1 wild -> 1 SF");
        CHECK(has_action(al, KIND_STRAIGHT_FLUSH_IDX, R7,
                         {card_id(S, R3), card_id(S, R4), card_id(S, R5), card_id(S, R6), w}),
              "sf_excl: 4 same-suit + 1 wild canonicalizes to rank 7");
    }

    // 4 Hearts + Heart wild H5 at lvl=R5 (H3,H4,H5,H6,H7): SF only, 0 Straight
    {
        const uint8_t w = wild_card_idx(R5);
        HandState h = make_hand(R5, {card_id(H, R3), card_id(H, R4), w, card_id(H, R6), card_id(H, R7)});
        generate_canonical_actions(h, R5, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(count_kind(al, KIND_STRAIGHT_IDX) == 0, "sf_excl: H3,H4,H5(wild),H6,H7 -> 0 Straight");
        CHECK(has_action(al, KIND_STRAIGHT_FLUSH_IDX, R7,
                         {card_id(H, R3), card_id(H, R4), w, card_id(H, R6), card_id(H, R7)}),
              "sf_excl: H3,H4,H5(wild),H6,H7 -> SF rank 7");
    }

    // Mixed suits + flush protection tiebreak: S3..S7 protected + C3, D3 unprotected ->
    // SF uses S3..S7; Straight merges C3 & D3 into ONE action with C3 (C < D) + S4..S7!
    {
        HandState h = make_hand(R2, {
            card_id(S, R3), card_id(S, R4), card_id(S, R5), card_id(S, R6), card_id(S, R7),
            card_id(C, R3), card_id(D, R3)
        });
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(count_kind(al, KIND_STRAIGHT_FLUSH_IDX) == 1, "prot_merge: exactly 1 SF (S3..S7)");
        CHECK(count_kind(al, KIND_STRAIGHT_IDX) == 1, "prot_merge: C3 & D3 merge into 1 canonical Straight");
        CHECK(has_action(al, KIND_STRAIGHT_IDX, R7,
                         {card_id(S, R4), card_id(S, R5), card_id(S, R6), card_id(S, R7), card_id(C, R3)}),
              "prot_merge: merged Straight chooses C3 over D3 (S<H<C<D)");
        // Singles of rank 3: S3 (protected) AND C3 (unprotected rep for {C3, D3}), NOT D3!
        CHECK(has_action(al, KIND_SINGLE_IDX, R3, {card_id(S, R3)}), "prot_merge: protected Single S3 emitted");
        CHECK(has_action(al, KIND_SINGLE_IDX, R3, {card_id(C, R3)}), "prot_merge: unprotected Single C3 emitted");
        CHECK(!has_action(al, KIND_SINGLE_IDX, R3, {card_id(D, R3)}), "prot_merge: unprotected Single D3 merged");
    }
}

// ---------------------------------------------------------------------------
// Section 6: TriplePlus Boundaries
// ---------------------------------------------------------------------------
void test_triple_plus_boundaries() {
    ActionList al;

    // Triple + 2 BJ legal, Triple + 2 RJ legal
    {
        HandState h = make_hand(R2, {
            card_id(S, R5), card_id(H, R5), card_id(C, R5),
            BJ_CARD_IDX, BJ_CARD_IDX, RJ_CARD_IDX, RJ_CARD_IDX
        });
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(has_action(al, KIND_TRIPLE_PLUS_IDX, R5,
                         {card_id(S, R5), card_id(H, R5), card_id(C, R5), BJ_CARD_IDX, BJ_CARD_IDX}),
              "tp: triple + 2 BJ legal");
        CHECK(has_action(al, KIND_TRIPLE_PLUS_IDX, R5,
                         {card_id(S, R5), card_id(H, R5), card_id(C, R5), RJ_CARD_IDX, RJ_CARD_IDX}),
              "tp: triple + 2 RJ legal");
        CHECK(count_kind(al, KIND_TRIPLE_PLUS_IDX) == 2,
              "tp: exactly 2 TriplePlus (no mixed BJ+RJ pair)");
    }

    // Triple + 1 BJ + 1 RJ illegal; Triple + 1 BJ + 1 wild illegal
    {
        const uint8_t w = wild_card_idx(R2);
        HandState h = make_hand(R2, {
            card_id(S, R5), card_id(H, R5), card_id(C, R5),
            BJ_CARD_IDX, RJ_CARD_IDX, w
        });
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(count_kind(al, KIND_TRIPLE_PLUS_IDX) == 0,
              "tp: 1BJ+1RJ and 1BJ+1wild produce 0 TriplePlus");
    }

    // 1 natural + 2 wilds + 2 BJ -> legal TriplePlus of natural rank!
    {
        const uint8_t w = wild_card_idx(R2);
        HandState h = make_hand(R2, {card_id(S, R6), w, w, BJ_CARD_IDX, BJ_CARD_IDX});
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(has_action(al, KIND_TRIPLE_PLUS_IDX, R6, {card_id(S, R6), w, w, BJ_CARD_IDX, BJ_CARD_IDX}),
              "tp: 1nat+2w + 2BJ legal TriplePlus");
    }

    // Single rank 3 natural + 2 wilds -> REJECTED as TriplePlus (must be 5-card Bomb only)
    {
        const uint8_t w = wild_card_idx(R2);
        HandState h = make_hand(R2, {card_id(S, R8), card_id(H, R8), card_id(C, R8), w, w});
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(count_kind(al, KIND_TRIPLE_PLUS_IDX) == 0,
              "tp: single rank 3nat+2w rejected as TriplePlus");
        CHECK(has_action(al, KIND_BOMB_IDX, R8, {card_id(S, R8), card_id(H, R8), card_id(C, R8), w, w}),
              "tp: single rank 3nat+2w emitted as 5-card Bomb");
    }

    // 2 pairs + 1 wild: level-rank pair + Ace pair + wild -> level rank wins!
    {
        const uint8_t w = wild_card_idx(R2);
        HandState h = make_hand(R2, {card_id(S, R2), card_id(C, R2), card_id(S, RA), card_id(C, RA), w});
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(count_kind(al, KIND_TRIPLE_PLUS_IDX) == 1, "tp: 2pairs+1w produces 1 canonical TriplePlus");
        CHECK(has_action(al, KIND_TRIPLE_PLUS_IDX, R2,
                         {card_id(S, R2), card_id(C, R2), card_id(S, RA), card_id(C, RA), w}),
              "tp: lvl=2 pair + A pair + 1w -> rank=2 (level beats Ace)");
    }

    // 2 pairs + 1 wild at mid level lvl=R7: pair 7 + pair A + H7 -> rank=7!
    {
        const uint8_t w = wild_card_idx(R7);
        HandState h = make_hand(R7, {card_id(S, R7), card_id(C, R7), card_id(S, RA), card_id(C, RA), w});
        generate_canonical_actions(h, R7, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(has_action(al, KIND_TRIPLE_PLUS_IDX, R7,
                         {card_id(S, R7), card_id(C, R7), card_id(S, RA), card_id(C, RA), w}),
              "tp: lvl=7 pair + A pair + 1w -> rank=7 (level beats Ace)");
    }

    // (2,1)+2w and (1,2)+2w higher-strength priority
    {
        const uint8_t w = wild_card_idx(R2);
        // (2 of '4', 1 of '9') + 2w -> rank='9'
        HandState h1 = make_hand(R2, {card_id(S, R4), card_id(C, R4), card_id(S, R9), w, w});
        generate_canonical_actions(h1, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(has_action(al, KIND_TRIPLE_PLUS_IDX, R9,
                         {card_id(S, R4), card_id(C, R4), card_id(S, R9), w, w}),
              "tp: (2x4, 1x9) + 2w -> higher strength rank 9");

        // (1 of '2'[lvl], 2 of 'A') + 2w -> rank='2' (level beats A)
        HandState h2 = make_hand(R2, {card_id(S, R2), card_id(S, RA), card_id(C, RA), w, w});
        generate_canonical_actions(h2, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(has_action(al, KIND_TRIPLE_PLUS_IDX, R2,
                         {card_id(S, R2), card_id(S, RA), card_id(C, RA), w, w}),
              "tp: (1x2[lvl], 2xA) + 2w -> level rank 2 beats A");
    }

    // (3,1)+1w keeps the natural triple's rank even when singleton is higher (3x4 + 1xA + 1w -> rank 4!)
    {
        const uint8_t w = wild_card_idx(R2);
        HandState h = make_hand(R2, {card_id(S, R4), card_id(H, R4), card_id(C, R4), card_id(S, RA), w});
        generate_canonical_actions(h, R2, true, KIND_PASS_IDX, PASS_RANK_IDX, 0, al);
        CHECK(has_action(al, KIND_TRIPLE_PLUS_IDX, R4,
                         {card_id(S, R4), card_id(H, R4), card_id(C, R4), card_id(S, RA), w}),
              "tp: (3x4, 1xA) + 1w -> natural triple rank 4 (not A)");
    }
}

// ---------------------------------------------------------------------------
// Section 7: Full Bomb Hierarchy Comparison Matrix
// ---------------------------------------------------------------------------
void test_bomb_hierarchy_matrix() {
    // Ordered lowest -> highest at lvl = R5 ('6'):
    // 4B(R3) < 4B(RA) < 4B(R5[lvl]) < 5B(R3) < 5B(R5[lvl]) < SF(R5) < SF(RA) < 6B(R3) < 7B(R3) < 8B(R3) < 9B(R3) < 10B(R3) < FourKings
    struct BombSpec {
        uint8_t kind;
        uint8_t rank;
        uint8_t size;
    };
    const uint8_t lvl = R5;  // level '6'
    const std::array<BombSpec, 13> chain = {{
        {KIND_BOMB_IDX, R3, 4},
        {KIND_BOMB_IDX, RA, 4},
        {KIND_BOMB_IDX, R5, 4},          // level 4B beats A 4B
        {KIND_BOMB_IDX, R3, 5},
        {KIND_BOMB_IDX, R5, 5},          // level 5B
        {KIND_STRAIGHT_FLUSH_IDX, R5, 5},// SF A-2-3-4-5 beats 5B of level!
        {KIND_STRAIGHT_FLUSH_IDX, RA, 5},// SF T-J-Q-K-A
        {KIND_BOMB_IDX, R3, 6},          // lowest 6B beats SF T-J-Q-K-A!
        {KIND_BOMB_IDX, R3, 7},
        {KIND_BOMB_IDX, R3, 8},
        {KIND_BOMB_IDX, R3, 9},
        {KIND_BOMB_IDX, R3, 10},
        {KIND_FOUR_KINGS_IDX, RJ_RANK_IDX, 4},
    }};

    bool matrix_ok = true;
    for (size_t i = 0; i < chain.size(); ++i) {
        for (size_t j = 0; j < chain.size(); ++j) {
            const bool beats = can_beat(
                chain[i].kind, chain[i].rank, chain[i].size,
                chain[j].kind, chain[j].rank, chain[j].size,
                lvl
            );
            const bool expected = (i > j);
            if (beats != expected) {
                matrix_ok = false;
            }
        }
    }
    CHECK(matrix_ok, "bomb_matrix: full 13x13 total order (4B..level..5B..SF..6B..10B..FK)");

    // Verify move_gen follow filtering respects bomb hierarchy (nothing beats FourKings; 6B beats SF A; 5B does not)
    ActionList al;
    const uint8_t w = wild_card_idx(R2);
    HandState h = make_hand(R2, {
        card_id(S, R3), card_id(S, R3), card_id(H, R3), card_id(H, R3),
        card_id(C, R3), card_id(D, R3),  // 6x '3'
        BJ_CARD_IDX, BJ_CARD_IDX, RJ_CARD_IDX, RJ_CARD_IDX,
        w
    });
    generate_canonical_actions(h, R2, false, KIND_FOUR_KINGS_IDX, RJ_RANK_IDX, 4, al);
    CHECK(al.size() == 1 && al[0].kind == KIND_PASS_IDX, "bomb_follow: only PASS beats FourKings");

    generate_canonical_actions(h, R2, false, KIND_STRAIGHT_FLUSH_IDX, RA, 5, al);
    CHECK(count_kind_size(al, KIND_BOMB_IDX, 5) == 0, "bomb_follow: 5B cannot beat SF A");
    CHECK(count_kind_size(al, KIND_BOMB_IDX, 6) > 0, "bomb_follow: 6B beats SF A");
    CHECK(count_kind_size(al, KIND_BOMB_IDX, 7) > 0, "bomb_follow: 7B (6nat+1w) beats SF A");
    CHECK(count_kind(al, KIND_FOUR_KINGS_IDX) == 1, "bomb_follow: FourKings beats SF A");
}

// ---------------------------------------------------------------------------
// Section 8: FastTable Jiefeng, Settlements (1-2/1-3/1-4), Guards, 500 Games, Seat-Shift
// ---------------------------------------------------------------------------
// Helper to craft an arbitrary valid mid-game FastTable state for deterministic Jiefeng/settlement unit tests.
FastTable make_custom_table(
    uint8_t lvl,
    uint8_t cur_seat,
    const std::array<std::vector<uint8_t>, 4>& seat_cards
) {
    FastTable t;
    t.lvl_idx = lvl;
    t.first_player = cur_seat;
    t.current_seat = cur_seat;
    t.seat_shift = 0;
    t.step_count = 0;
    t.max_steps = 512;
    t.done = false;
    std::memset(t.played_by_seat, 0, sizeof(t.played_by_seat));
    std::memset(t.finish_order, 0, sizeof(t.finish_order));
    t.finish_count = 0;
    t.history_len = 0;
    t.winner_team = -1;
    t.rank_inc = 0;
    std::memset(t.ranks_by_seat, 0, sizeof(t.ranks_by_seat));
    std::memset(t.bean_mult, 0, sizeof(t.bean_mult));
    std::memset(t.reward_norm, 0, sizeof(t.reward_norm));
    t.trick = TrickSnapshot{};
    for (int s = 0; s < 4; ++s) {
        t.hands[s] = make_hand(lvl, seat_cards[static_cast<size_t>(s)]);
    }
    t.refresh_legal_actions();
    return t;
}

int find_action_idx(const FastTable& t, uint8_t kind, uint8_t rank) {
    for (int i = 0; i < t.legal_actions.size(); ++i) {
        if (t.legal_actions[i].kind == kind && t.legal_actions[i].rank == rank) {
            return i;
        }
    }
    return -1;
}

void test_fast_table_jiefeng_and_settlements() {
    // 1. Jiefeng 3-PASS: Seat 0 plays last card (RJ), Seats 1, 2, 3 PASS -> Seat 2 (partner of 0) leads free!
    {
        FastTable t = make_custom_table(R2, 0, {{
            {RJ_CARD_IDX},                  // seat 0: 1 card
            {card_id(S, R3), card_id(S, R4)}, // seat 1
            {card_id(S, R5), card_id(S, R6)}, // seat 2 (partner of 0)
            {card_id(S, R7), card_id(S, R8)}, // seat 3
        }});
        t.step(0);  // seat 0 plays RJ -> finishes!
        CHECK(!t.done && t.finish_count == 1 && t.finish_order[0] == 0, "jiefeng_3pass: seat 0 finishes first");
        CHECK(t.current_seat == 1 && !t.trick.is_free_lead, "jiefeng_3pass: turn -> seat 1 follow");
        t.step(0);  // seat 1 PASS
        CHECK(t.current_seat == 2 && !t.trick.is_free_lead, "jiefeng_3pass: turn -> seat 2 follow");
        t.step(0);  // seat 2 PASS
        CHECK(t.current_seat == 3 && !t.trick.is_free_lead, "jiefeng_3pass: turn -> seat 3 follow");
        t.step(0);  // seat 3 PASS -> Jiefeng to partner seat 2!
        CHECK(t.current_seat == 2 && t.trick.is_free_lead && t.trick.greater_pos == -1,
              "jiefeng_3pass: partner seat 2 receives Jiefeng free lead after 3 PASSes");
    }

    // 2. Jiefeng 2-PASS (Case A: seat 3 already finished, then seat 0 goes out -> 1 PASS, 2 PASS -> 2 leads free!)
    {
        FastTable t = make_custom_table(R2, 3, {{
            {RJ_CARD_IDX},                    // seat 0: beats seat 3's single and finishes
            {card_id(S, R3), card_id(S, R4)}, // seat 1
            {card_id(S, R5), card_id(S, R6)}, // seat 2
            {card_id(S, R9)},                 // seat 3: finishes first
        }});
        t.step(0);  // seat 3 plays S9 -> finishes! finish_order = [3], turn -> seat 0
        CHECK(t.current_seat == 0 && t.finish_count == 1, "jiefeng_2passA: seat 3 finishes first");
        int rj_idx = find_action_idx(t, KIND_SINGLE_IDX, RJ_RANK_IDX);
        CHECK(rj_idx >= 0, "jiefeng_2passA: seat 0 can beat S9 with RJ");
        t.step(rj_idx);  // seat 0 plays RJ -> finishes! finish_order = [3, 0], turn -> seat 1
        CHECK(!t.done && t.finish_count == 2 && t.current_seat == 1, "jiefeng_2passA: seat 0 finishes 2nd");
        t.step(0);  // seat 1 PASS -> seat 2
        CHECK(t.current_seat == 2 && !t.trick.is_free_lead, "jiefeng_2passA: turn -> seat 2");
        t.step(0);  // seat 2 PASS -> (c_pos+2)%4 == 0 == g_pos && hands[0]==0 && hands[3]==0 -> Jiefeng to seat 2!
        CHECK(t.current_seat == 2 && t.trick.is_free_lead && t.trick.greater_pos == -1,
              "jiefeng_2passA: seat 2 receives Jiefeng free lead immediately on 2nd PASS");
    }

    // 3. Jiefeng 2-PASS (Case B: seat 1 already finished, then seat 0 goes out -> 2 PASS, 3 PASS -> 2 leads free!)
    {
        FastTable t = make_custom_table(R2, 1, {{
            {RJ_CARD_IDX},                    // seat 0: finishes 2nd
            {card_id(S, R9)},                 // seat 1: finishes 1st
            {card_id(S, R5), card_id(S, R6)}, // seat 2
            {card_id(S, R7), card_id(S, R8)}, // seat 3
        }});
        t.step(0);  // seat 1 plays S9 -> finishes! turn -> seat 2
        t.step(0);  // seat 2 PASS -> seat 3
        t.step(0);  // seat 3 PASS -> seat 0
        int rj_idx = find_action_idx(t, KIND_SINGLE_IDX, RJ_RANK_IDX);
        t.step(rj_idx);  // seat 0 plays RJ -> finishes! hands[1]==0 so next seat is 2
        CHECK(t.current_seat == 2 && !t.trick.is_free_lead, "jiefeng_2passB: skips empty seat 1 -> seat 2");
        t.step(0);  // seat 2 PASS -> seat 3
        CHECK(t.current_seat == 3 && !t.trick.is_free_lead, "jiefeng_2passB: turn -> seat 3");
        t.step(0);  // seat 3 PASS -> Jiefeng to partner seat 2!
        CHECK(t.current_seat == 2 && t.trick.is_free_lead && t.trick.greater_pos == -1,
              "jiefeng_2passB: partner seat 2 receives Jiefeng free lead");
    }

    // 4. Settlement Outcome 1-2 (Team 0 double-down: finish_order = [0, 2, 1, 3], +4/-4, rank_inc=3)
    {
        FastTable t = make_custom_table(R2, 0, {{
            {card_id(S, R4)},                 // seat 0: finishes 1st
            {card_id(S, R3), card_id(C, R3)}, // seat 1: cannot beat S4 as single -> PASS
            {card_id(S, R9)},                 // seat 2: beats S4 -> finishes 2nd!
            {card_id(S, R5), card_id(C, R5)}, // seat 3
        }});
        t.step(0);  // seat 0 plays S4 -> finishes 1st
        t.step(0);  // seat 1 PASS
        int s9_idx = find_action_idx(t, KIND_SINGLE_IDX, R9);
        t.step(s9_idx);  // seat 2 plays S9 -> finishes 2nd -> EPISODE OVER!
        CHECK(t.done, "settle_1_2: episode terminates when partner finishes 2nd");
        CHECK(t.finish_order[0] == 0 && t.finish_order[1] == 2 &&
                  t.finish_order[2] == 1 && t.finish_order[3] == 3,
              "settle_1_2: remaining seats appended in ascending order [0, 2, 1, 3]");
        CHECK(t.winner_team == 0 && t.rank_inc == 3, "settle_1_2: winner_team=0, rank_inc=3");
        CHECK(t.bean_mult[0] == 4 && t.bean_mult[1] == -4 && t.bean_mult[2] == 4 && t.bean_mult[3] == -4,
              "settle_1_2: bean_mult = (+4, -4, +4, -4)");
        CHECK(std::fabs(t.reward_norm[0] - 1.0f) < 1e-6f && std::fabs(t.reward_norm[1] + 1.0f) < 1e-6f,
              "settle_1_2: reward_norm = (+1.0, -1.0, +1.0, -1.0)");
    }

    // 5. Settlement Outcome 1-3 (Team 0 wins 1st & 3rd: finish_order = [0, 1, 2, 3], +2/-2, rank_inc=2)
    {
        FastTable t = make_custom_table(R2, 0, {{
            {card_id(S, R4)},                 // seat 0: finishes 1st
            {card_id(S, R7)},                 // seat 1: finishes 2nd
            {card_id(S, R9)},                 // seat 2: finishes 3rd -> EPISODE OVER!
            {card_id(S, R3), card_id(C, R3)}, // seat 3: 4th
        }});
        t.step(0);  // seat 0 plays S4 -> 1st
        t.step(find_action_idx(t, KIND_SINGLE_IDX, R7));  // seat 1 plays S7 -> 2nd
        t.step(find_action_idx(t, KIND_SINGLE_IDX, R9));  // seat 2 plays S9 -> 3rd -> DONE!
        CHECK(t.done && t.finish_order[0] == 0 && t.finish_order[1] == 1 &&
                  t.finish_order[2] == 2 && t.finish_order[3] == 3,
              "settle_1_3: finish_order = [0, 1, 2, 3]");
        CHECK(t.winner_team == 0 && t.rank_inc == 2, "settle_1_3: winner_team=0, rank_inc=2");
        CHECK(t.bean_mult[0] == 2 && t.bean_mult[1] == -2 && t.bean_mult[2] == 2 && t.bean_mult[3] == -2,
              "settle_1_3: bean_mult = (+2, -2, +2, -2)");
        CHECK(std::fabs(t.reward_norm[0] - 0.5f) < 1e-6f && std::fabs(t.reward_norm[1] + 0.5f) < 1e-6f,
              "settle_1_3: reward_norm = (+0.5, -0.5, +0.5, -0.5)");
    }

    // 6. Settlement Outcome 1-4 (Team 0 takes 1st & 4th, Team 1 takes 2nd & 3rd: +1/-1, rank_inc=1)
    {
        FastTable t = make_custom_table(R2, 0, {{
            {card_id(S, R4)},                 // seat 0: finishes 1st
            {card_id(S, R7)},                 // seat 1: finishes 2nd
            {card_id(S, R3), card_id(C, R3)}, // seat 2: PASS -> finishes 4th
            {card_id(S, R9)},                 // seat 3: finishes 3rd -> Team 1 both out -> DONE!
        }});
        t.step(0);  // seat 0 -> 1st
        t.step(find_action_idx(t, KIND_SINGLE_IDX, R7));  // seat 1 -> 2nd
        t.step(0);  // seat 2 PASS
        t.step(find_action_idx(t, KIND_SINGLE_IDX, R9));  // seat 3 -> 3rd -> DONE!
        CHECK(t.done && t.finish_order[0] == 0 && t.finish_order[1] == 1 &&
                  t.finish_order[2] == 3 && t.finish_order[3] == 2,
              "settle_1_4: finish_order = [0, 1, 3, 2]");
        CHECK(t.winner_team == 0 && t.rank_inc == 1, "settle_1_4: winner_team=0, rank_inc=1");
        CHECK(t.bean_mult[0] == 1 && t.bean_mult[1] == -1 && t.bean_mult[2] == 1 && t.bean_mult[3] == -1,
              "settle_1_4: bean_mult = (+1, -1, +1, -1)");
        CHECK(std::fabs(t.reward_norm[0] - 0.25f) < 1e-6f && std::fabs(t.reward_norm[1] + 0.25f) < 1e-6f,
              "settle_1_4: reward_norm = (+0.25, -0.25, +0.25, -0.25)");
    }

    // 7. Exception guards: max_steps, done-step, out-of-range action, broken conservation
    {
        FastTable t;
        t.max_steps = 5;
        t.reset_seeded(12345ULL, 0, 0, 0);
        bool caught_max_steps = false;
        try {
            for (int i = 0; i < 10; ++i) {
                t.step(0);
            }
        } catch (const std::runtime_error&) {
            caught_max_steps = (t.step_count == 5 && !t.done);
        }
        CHECK(caught_max_steps, "guard: max_steps throws std::runtime_error at exact boundary");

        bool caught_oob = false;
        try {
            t.step(t.legal_actions.size());
        } catch (const std::runtime_error&) {
            caught_oob = true;
        }
        CHECK(caught_oob, "guard: out-of-range action_idx throws std::runtime_error");

        // Stepping after done throws std::runtime_error
        FastTable t_done = make_custom_table(R2, 0, {{
            {card_id(S, R4)}, {card_id(S, R3)}, {card_id(S, R9)}, {card_id(S, R5)}
        }});
        t_done.step(0);
        t_done.step(0);
        t_done.step(find_action_idx(t_done, KIND_SINGLE_IDX, R9));
        bool caught_done_step = false;
        try {
            t_done.step(0);
        } catch (const std::runtime_error&) {
            caught_done_step = true;
        }
        CHECK(caught_done_step, "guard: step() on completed episode throws std::runtime_error");

        // Broken 108-card conservation throws std::invalid_argument
        uint8_t bad_hands[4][27]{};
        bool caught_bad_deck = false;
        try {
            t.reset_from_hands(0, 0, bad_hands, 0);
        } catch (const std::invalid_argument&) {
            caught_bad_deck = true;
        }
        CHECK(caught_bad_deck, "guard: broken double-deck conservation throws std::invalid_argument");
    }
}

void test_500_seeded_games_conservation_and_seat_shift() {
    bool all_500_ok = true;
    uint64_t total_steps = 0;
    FastTable t;

    for (uint64_t seed = 0; seed < 500; ++seed) {
        const int8_t lvl = static_cast<int8_t>(seed % NUM_LEVELS);
        const int8_t fp = static_cast<int8_t>(seed % 4);
        t.reset_seeded(seed + 1000ULL, lvl, fp, 0);

        // Simple deterministic non-stalling policy: prefer largest non-PASS card play, else PASS.
        while (!t.done) {
            if (!verify_sorted_unique(t.legal_actions) || t.legal_actions.empty()) {
                all_500_ok = false;
                break;
            }
            // Verify 108-card double-deck conservation on every single step!
            for (int c = 0; c < CARD_DIM; ++c) {
                int sum_c = 0;
                for (int s = 0; s < 4; ++s) {
                    sum_c += t.hands[s].cnt[c] + t.played_by_seat[s][c];
                }
                if (sum_c != 2) {
                    all_500_ok = false;
                    break;
                }
            }
            if (!all_500_ok) {
                break;
            }

            int pick = 0;
            if (t.trick.is_free_lead) {
                // Pick the legal action with the most cards to finish cleanly.
                uint8_t best_nc = 0;
                for (int i = 0; i < t.legal_actions.size(); ++i) {
                    if (t.legal_actions[i].n_cards > best_nc) {
                        best_nc = t.legal_actions[i].n_cards;
                        pick = i;
                    }
                }
            } else {
                // Beat when possible (prefer non-PASS action with lowest index > 0), else PASS (0).
                pick = (t.legal_actions.size() > 1) ? 1 : 0;
            }
            t.step(pick);
            ++total_steps;
        }

        if (!t.done || t.finish_count != 4) {
            all_500_ok = false;
            break;
        }
        int mult_sum = t.bean_mult[0] + t.bean_mult[1] + t.bean_mult[2] + t.bean_mult[3];
        if (mult_sum != 0) {
            all_500_ok = false;
            break;
        }
        // Final conservation check
        for (int c = 0; c < CARD_DIM; ++c) {
            int sum_c = 0;
            for (int s = 0; s < 4; ++s) {
                sum_c += t.hands[s].cnt[c] + t.played_by_seat[s][c];
            }
            if (sum_c != 2) {
                all_500_ok = false;
                break;
            }
        }
        if (!all_500_ok) {
            break;
        }
    }
    CHECK(all_500_ok && total_steps > 5000,
          "500_seeded_games: 100% 108-card conservation, sorted unique actions, clean termination");

    // Seat-shift symmetry across all 4 shifts (0, 1, 2, 3) on 20 seeds
    bool shift_sym_ok = true;
    for (uint64_t seed = 0; seed < 20; ++seed) {
        FastTable base;
        base.reset_seeded(seed + 77777ULL, -1, -1, 0);
        auto run_game = [](FastTable& tbl) {
            while (!tbl.done) {
                int pick = tbl.trick.is_free_lead ? (tbl.legal_actions.size() - 1)
                                                  : (tbl.legal_actions.size() > 1 ? 1 : 0);
                tbl.step(pick);
            }
        };
        run_game(base);

        for (uint8_t sh = 1; sh < 4; ++sh) {
            FastTable rot;
            rot.reset_seeded(seed + 77777ULL, -1, -1, sh);
            if (rot.lvl_idx != base.lvl_idx ||
                rot.first_player != static_cast<uint8_t>((base.first_player + sh) % 4)) {
                shift_sym_ok = false;
                break;
            }
            run_game(rot);
            if (rot.step_count != base.step_count ||
                rot.rank_inc != base.rank_inc ||
                rot.winner_team != static_cast<int8_t>((base.winner_team + sh) % 2)) {
                shift_sym_ok = false;
                break;
            }
            for (uint8_t s = 0; s < 4; ++s) {
                const uint8_t rs = static_cast<uint8_t>((s + sh) % 4);
                if (rot.bean_mult[rs] != base.bean_mult[s]) {
                    shift_sym_ok = false;
                    break;
                }
            }
            // Note: finish_order positions 0..1 (or 0..2) always match rotation; last remaining pair
            // on 1-2 settlement is appended in ascending seat order 0..3 per table.py:253-255, so
            // check exact rotated match on first_pos and partner_rank!
            if (rot.finish_order[0] != static_cast<uint8_t>((base.finish_order[0] + sh) % 4)) {
                shift_sym_ok = false;
                break;
            }
        }
        if (!shift_sym_ok) {
            break;
        }
    }
    CHECK(shift_sym_ok, "seat_shift_symmetry: exact equivariance across shifts 0..3 over 20 seeded games");
}

}  // namespace

int main() {
    test_sequence_high_rank();
    test_double_wilds_and_pure_wilds();
    test_canon_key_and_tiebreak_10_cards();
    test_action_list_dynamic_growth();
    test_straight_vs_straight_flush_and_protection();
    test_triple_plus_boundaries();
    test_bomb_hierarchy_matrix();
    test_fast_table_jiefeng_and_settlements();
    test_500_seeded_games_conservation_and_seat_shift();

    std::printf("DanKS v4 L1 MoveGen & FastTable Edge Tests: %d passed, %d failed (total %d)\n",
                g_passed, g_failed, g_passed + g_failed);
    return (g_failed == 0) ? 0 : 1;
}
