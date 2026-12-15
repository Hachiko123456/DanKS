// Standalone L1 C++20 unit & edge-case test suite for DanKS v5.0 move_gen, FastTable, and CRN redeal.
// Zero external dependencies; standard C++20 only (GCC 11.2 portable).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "danks_v5/card_repr.hpp"
#include "danks_v5/fast_table.hpp"
#include "danks_v5/move_gen.hpp"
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
constexpr uint8_t RJ_NAT = 9;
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

bool verify_108_conservation(const FastTable& t) {
    for (int c = 0; c < CARD_DIM; ++c) {
        int sum_c = 0;
        for (int s = 0; s < 4; ++s) {
            sum_c += t.hands[s].cnt[c] + t.played_by_seat[s][c];
        }
        if (sum_c != 2) {
            return false;
        }
    }
    return true;
}

void test_sequence_high_rank() {
    auto eval = [](std::initializer_list<std::pair<uint8_t, uint8_t>> rc, uint8_t w, uint8_t g) {
        uint8_t counts[NUM_LEVELS]{};
        for (auto [r, cnt] : rc) {
            counts[r] = cnt;
        }
        return infer_sequence_high_rank(counts, w, g);
    };

    CHECK(eval({{RA, 1}, {R2, 1}, {R3, 1}, {R4, 1}, {R5, 1}}, 0, 1) == R5, "seq: A-2-3-4-5 -> 5");
    CHECK(eval({{RT, 1}, {RJ_NAT, 1}, {RQ, 1}, {RK, 1}, {RA, 1}}, 0, 1) == RA, "seq: T-J-Q-K-A -> A");
    CHECK(eval({{RJ_NAT, 1}, {RQ, 1}, {RK, 1}}, 2, 1) == RA, "seq: J,Q,K + 2w -> A");
    CHECK(eval({{RA, 1}, {R3, 1}, {R4, 1}}, 2, 1) == R5, "seq: A,3,4 + 2w -> 5");
    CHECK(eval({{RA, 1}, {R5, 1}, {R6, 1}}, 2, 1) == 255, "seq: A,5,6 + 2w -> invalid (255)");
    CHECK(eval({{R2, 2}, {R3, 2}}, 2, 2) == R4, "seq2: 2,2,3,3 + 2w -> 4");
}

void test_double_wilds_and_bomb_matrix() {
    ActionList al;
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
    CHECK(count_kind_size(al, KIND_BOMB_IDX, 10) == 1, "nat8_2w: 1 canonical 10-card Bomb");
    CHECK(count_kind_size(al, KIND_BOMB_IDX, 9) == 2, "nat8_2w: 2 canonical 9-card Bombs");

    struct BombSpec { uint8_t kind; uint8_t rank; uint8_t size; };
    const uint8_t lvl = R5;
    const std::array<BombSpec, 13> chain = {{
        {KIND_BOMB_IDX, R3, 4},
        {KIND_BOMB_IDX, RA, 4},
        {KIND_BOMB_IDX, R5, 4},
        {KIND_BOMB_IDX, R3, 5},
        {KIND_BOMB_IDX, R5, 5},
        {KIND_STRAIGHT_FLUSH_IDX, R5, 5},
        {KIND_STRAIGHT_FLUSH_IDX, RA, 5},
        {KIND_BOMB_IDX, R3, 6},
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
            if (beats != (i > j)) {
                matrix_ok = false;
            }
        }
    }
    CHECK(matrix_ok, "bomb_matrix: full 13x13 total order");
}

void test_200_seeded_games_and_crn_redeal() {
    bool all_ok = true;
    uint64_t total_steps = 0;
    FastTable t;

    for (uint64_t seed = 0; seed < 200; ++seed) {
        const int8_t lvl = static_cast<int8_t>(seed % NUM_LEVELS);
        const int8_t fp = static_cast<int8_t>(seed % 4);
        t.reset_seeded(seed + 1000ULL, lvl, fp, 0);

        while (!t.done) {
            if (!verify_sorted_unique(t.legal_actions) || t.legal_actions.empty() || !verify_108_conservation(t)) {
                all_ok = false;
                break;
            }
            // Test CRN clone + redeal_hidden_hands at mid-game step 20 and late-game step 50
            if (t.step_count == 20 || t.step_count == 50) {
                const uint8_t me = t.current_seat;
                FastTable w1 = t.sample_consistent_world(me, seed * 100ULL + 1ULL);
                FastTable w2 = t.sample_consistent_world(me, seed * 100ULL + 2ULL);
                FastTable w1_dup = t.clone();
                w1_dup.redeal_hidden_hands(me, seed * 100ULL + 1ULL);

                if (!verify_108_conservation(w1) || !verify_108_conservation(w2)) {
                    all_ok = false;
                    break;
                }
                if (std::memcmp(w1.hands[me].cnt, t.hands[me].cnt, CARD_DIM) != 0 ||
                    std::memcmp(w1.played_by_seat, t.played_by_seat, sizeof(t.played_by_seat)) != 0) {
                    all_ok = false;
                    break;
                }
                for (int s = 0; s < 4; ++s) {
                    if (w1.hands[s].total != t.hands[s].total ||
                        w2.hands[s].total != t.hands[s].total ||
                        std::memcmp(w1.hands[s].cnt, w1_dup.hands[s].cnt, CARD_DIM) != 0) {
                        all_ok = false;
                        break;
                    }
                }
                if (!all_ok) {
                    break;
                }
                // Verify clone is independent: stepping w1 does not mutate t
                w1.step(0);
                if (t.step_count == w1.step_count) {
                    all_ok = false;
                    break;
                }
            }

            int pick = 0;
            if (t.trick.is_free_lead) {
                uint8_t best_nc = 0;
                for (int i = 0; i < t.legal_actions.size(); ++i) {
                    if (t.legal_actions[i].n_cards > best_nc) {
                        best_nc = t.legal_actions[i].n_cards;
                        pick = i;
                    }
                }
            } else {
                pick = (t.legal_actions.size() > 1) ? 1 : 0;
            }
            t.step(pick);
            ++total_steps;
        }
        if (!all_ok || !t.done || t.finish_count != 4 || !verify_108_conservation(t)) {
            all_ok = false;
            break;
        }
    }
    CHECK(all_ok && total_steps > 2000,
          "200_seeded_games_and_crn: 100% 108-card conservation, CRN clone/redeal exact & deterministic");

    // Verify redealing for non-current seat refreshes legal_actions properly
    FastTable t2;
    t2.reset_seeded(99999ULL, 3, 0, 0);
    for (int k = 0; k < 15 && !t2.done; ++k) {
        t2.step(t2.legal_actions.size() > 1 ? 1 : 0);
    }
    const uint8_t viewer = static_cast<uint8_t>((t2.current_seat + 1) % 4);
    FastTable w_a = t2.sample_consistent_world(viewer, 111ULL);
    FastTable w_b = t2.sample_consistent_world(viewer, 222ULL);
    CHECK(verify_108_conservation(w_a) && verify_108_conservation(w_b),
          "crn_noncurrent: 108-card conservation when my_seat != current_seat");
    CHECK(verify_sorted_unique(w_a.legal_actions) && !w_a.legal_actions.empty(),
          "crn_noncurrent: legal_actions refreshed for redealt current_seat");
    bool diff_hidden = false;
    for (int s = 0; s < 4; ++s) {
        if (s != static_cast<int>(viewer) && std::memcmp(w_a.hands[s].cnt, w_b.hands[s].cnt, CARD_DIM) != 0) {
            diff_hidden = true;
        }
    }
    CHECK(diff_hidden, "crn_distinct_seeds: different seeds yield distinct hidden-hand deals");
}

}  // namespace

int main() {
    test_sequence_high_rank();
    test_double_wilds_and_bomb_matrix();
    test_200_seeded_games_and_crn_redeal();

    std::printf("DanKS v5.0 L1 MoveGen, FastTable & CRN Tests: %d passed, %d failed (total %d)\n",
                g_passed, g_failed, g_passed + g_failed);
    return (g_failed == 0) ? 0 : 1;
}
