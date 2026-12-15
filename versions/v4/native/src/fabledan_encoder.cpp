// Zero-heap-hot-path FableDan 48-vocab tokenizer and 80-dim feature encoder with
// exact FNV-1a 64-bit + memcmp deduplication for DanKS v4.
// Strictly aligned with external/fabledan/encode.py and DanKS_v4/rl/env_v4.py::_to_fable_move.

#include "danks_v4/fabledan_encoder.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace danks_v4 {

namespace {

// Sequence value (1..14) -> FableDan rank index (0=A, 1=2, ..., 12=K, 0=A).
inline constexpr uint8_t FABLE_SEQV_TO_RANK[15] = {
    0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0
};

struct FableMove {
    uint8_t mtype = FABLE_MTYPE_PASS;
    uint8_t key = 0;       // 0..14
    uint8_t n_claims = 0;  // 0..10
    uint8_t claims[10]{};  // FableDan ranks 0..14
};

inline FableMove danks_action_to_fable(
    uint8_t kind,
    uint8_t rank,
    const uint8_t* cards,
    uint8_t n_cards,
    uint8_t lvl_idx
) noexcept {
    FableMove mv{};
    if (kind == KIND_PASS_IDX || rank == PASS_RANK_IDX) {
        return mv;
    }

    const uint8_t nc = (n_cards <= 10) ? n_cards : static_cast<uint8_t>(10);
    const uint8_t safe_lvl = (lvl_idx < NUM_LEVELS) ? lvl_idx : static_cast<uint8_t>(0);
    const uint8_t safe_rank = (rank < RANK_DIM) ? rank : static_cast<uint8_t>(0);

    // FourKings or 4-joker Bomb -> ROCKET
    if (kind == KIND_FOUR_KINGS_IDX) {
        mv.mtype = FABLE_MTYPE_ROCKET;
        mv.key = 0;
        mv.n_claims = 4;
        mv.claims[0] = 13;
        mv.claims[1] = 13;
        mv.claims[2] = 14;
        mv.claims[3] = 14;
        return mv;
    }

    if (kind == KIND_BOMB_IDX && nc == 4 && cards != nullptr) {
        bool all_jokers = true;
        for (uint8_t k = 0; k < 4; ++k) {
            if (cards[k] < BJ_CARD_IDX) {
                all_jokers = false;
                break;
            }
        }
        if (all_jokers) {
            mv.mtype = FABLE_MTYPE_ROCKET;
            mv.key = 0;
            mv.n_claims = 4;
            mv.claims[0] = 13;
            mv.claims[1] = 13;
            mv.claims[2] = 14;
            mv.claims[3] = 14;
            return mv;
        }
    }

    // Single / Pair / Triple / regular Bomb
    if (kind == KIND_SINGLE_IDX || kind == KIND_PAIR_IDX ||
        kind == KIND_TRIPLE_IDX || kind == KIND_BOMB_IDX) {
        if (kind == KIND_SINGLE_IDX) {
            mv.mtype = FABLE_MTYPE_SINGLE;
        } else if (kind == KIND_PAIR_IDX) {
            mv.mtype = FABLE_MTYPE_PAIR;
        } else if (kind == KIND_TRIPLE_IDX) {
            mv.mtype = FABLE_MTYPE_TRIPLE;
        } else {
            mv.mtype = FABLE_MTYPE_BOMB;
        }
        mv.key = LEVEL_RANK_STRENGTH[safe_lvl][safe_rank];
        const uint8_t fr = danks_rank_to_fable(safe_rank);
        mv.n_claims = nc;
        for (uint8_t k = 0; k < nc; ++k) {
            mv.claims[k] = fr;
        }
        return mv;
    }

    // TriplePlus -> FULL (三带二)
    if (kind == KIND_TRIPLE_PLUS_IDX) {
        const uint8_t trip_r = danks_rank_to_fable(safe_rank);
        const uint8_t lv_fable = danks_rank_to_fable(safe_lvl);
        const uint8_t w_idx = wild_card_idx(safe_lvl);

        int trip_nat_used = 0;
        int pair_r = -1;
        if (cards != nullptr) {
            for (uint8_t k = 0; k < nc; ++k) {
                const uint8_t c = cards[k];
                if (c == w_idx) {
                    continue;
                }
                const uint8_t cr = danks_card_to_fable_rank(c);
                if (cr == trip_r && trip_nat_used < 3) {
                    ++trip_nat_used;
                } else {
                    pair_r = static_cast<int>(cr);
                }
            }
        }
        if (pair_r < 0) {
            pair_r = static_cast<int>(lv_fable);
        }

        mv.mtype = FABLE_MTYPE_FULL;
        mv.key = LEVEL_RANK_STRENGTH[safe_lvl][safe_rank];
        mv.n_claims = 5;
        mv.claims[0] = trip_r;
        mv.claims[1] = trip_r;
        mv.claims[2] = trip_r;
        mv.claims[3] = static_cast<uint8_t>(pair_r);
        mv.claims[4] = static_cast<uint8_t>(pair_r);
        return mv;
    }

    // Sequence kinds: Straight, StraightFlush, StraightPair (PLATE), StraightTriple (TUBE)
    uint8_t seq_mtype = FABLE_MTYPE_PASS;
    int seq_len = 0;
    int seq_mult = 0;
    if (kind == KIND_STRAIGHT_IDX) {
        seq_mtype = FABLE_MTYPE_STRAIGHT;
        seq_len = 5;
        seq_mult = 1;
    } else if (kind == KIND_STRAIGHT_FLUSH_IDX) {
        seq_mtype = FABLE_MTYPE_SFLUSH;
        seq_len = 5;
        seq_mult = 1;
    } else if (kind == KIND_STRAIGHT_PAIR_IDX) {
        seq_mtype = FABLE_MTYPE_PLATE;
        seq_len = 3;
        seq_mult = 2;
    } else if (kind == KIND_STRAIGHT_TRIPLE_IDX) {
        seq_mtype = FABLE_MTYPE_TUBE;
        seq_len = 2;
        seq_mult = 3;
    }

    if (seq_len > 0) {
        const int high_v = static_cast<int>(safe_rank) + 2;
        int low = high_v - seq_len + 1;
        const int max_low = 15 - seq_len;
        if (low < 1) {
            low = 1;
        } else if (low > max_low) {
            low = max_low;
        }
        mv.mtype = seq_mtype;
        mv.key = static_cast<uint8_t>(low);
        uint8_t pos = 0;
        for (int v = low; v < low + seq_len; ++v) {
            const uint8_t r = FABLE_SEQV_TO_RANK[v];
            for (int m = 0; m < seq_mult; ++m) {
                mv.claims[pos++] = r;
            }
        }
        mv.n_claims = pos;
        return mv;
    }

    return mv;
}

inline uint64_t fnv1a_fable_feat(const float feat[FABLE_FEAT_DIM]) noexcept {
    const auto* bytes = reinterpret_cast<const uint8_t*>(feat);
    constexpr size_t N_BYTES = static_cast<size_t>(FABLE_FEAT_DIM) * sizeof(float);
    uint64_t h = 14695981039346656037ULL;
    for (size_t b = 0; b < N_BYTES; ++b) {
        h ^= static_cast<uint64_t>(bytes[b]);
        h *= 1099511628211ULL;
    }
    // Avalanche mix to spread entropy into low bits for power-of-2 bucket indexing.
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdULL;
    h ^= (h >> 33);
    return h;
}

inline void fill_action_fable_feat(
    const float base_feat[FABLE_FEAT_DIM],
    const CompactAction& a,
    uint8_t lvl_idx,
    uint8_t w_idx,
    float out_feat[FABLE_FEAT_DIM]
) noexcept {
    std::memcpy(out_feat, base_feat, static_cast<size_t>(FABLE_FEAT_DIM) * sizeof(float));

    const uint8_t nc = (a.n_cards <= 10) ? a.n_cards : static_cast<uint8_t>(10);
    const FableMove mv = danks_action_to_fable(a.kind, a.rank, a.cards, nc, lvl_idx);

    // [38 .. 48]: action move type one-hot (FABLE_N_TYPES = 11)
    if (mv.mtype < FABLE_N_TYPES) {
        out_feat[38 + mv.mtype] = 1.0f;
    }

    // [49 .. 63]: action claim rank counts / 4
    for (uint8_t k = 0; k < mv.n_claims; ++k) {
        const uint8_t cr = mv.claims[k];
        if (cr < 15) {
            out_feat[49 + cr] += 0.25f;
        }
    }

    // [64]: action size / 27
    out_feat[64] = static_cast<float>(nc) / 27.0f;

    // [65]: action wildcards used / 2
    int wild_used = 0;
    for (uint8_t k = 0; k < nc; ++k) {
        if (a.cards[k] == w_idx) {
            ++wild_used;
        }
    }
    out_feat[65] = static_cast<float>(wild_used) * 0.5f;

    // [66]: action comparison key / 15 (0 for PASS)
    out_feat[66] = (mv.mtype != FABLE_MTYPE_PASS)
                       ? (static_cast<float>(mv.key) / 15.0f)
                       : 0.0f;
}

}  // namespace

int32_t encode_fabledan_tokens(
    const CompactHistoryEvent* events,
    int num_events,
    uint8_t viewer,
    uint8_t lvl_idx,
    int32_t* out_tokens_512
) noexcept {
    const uint8_t safe_lvl = (lvl_idx < NUM_LEVELS) ? lvl_idx : static_cast<uint8_t>(0);
    const uint8_t fable_lv = danks_rank_to_fable(safe_lvl);

    out_tokens_512[0] = FABLE_BOS_TOK;
    out_tokens_512[1] = FABLE_LEVEL_BASE + static_cast<int32_t>(fable_lv);

    constexpr int MAX_TAIL = FABLE_MAX_SEQ - 2;  // 510
    int32_t ring[MAX_TAIL];
    int ring_head = 0;
    int ring_count = 0;

    auto push_tok = [&](int32_t tok) noexcept {
        ring[ring_head] = tok;
        ++ring_head;
        if (ring_head == MAX_TAIL) {
            ring_head = 0;
        }
        if (ring_count < MAX_TAIL) {
            ++ring_count;
        }
    };

    if (events != nullptr && num_events > 0) {
        const unsigned viewer_u = static_cast<unsigned>(viewer) & 3u;
        for (int i = 0; i < num_events; ++i) {
            const CompactHistoryEvent& ev = events[i];
            const int32_t rel = static_cast<int32_t>((static_cast<unsigned>(ev.abs_seat) + 4u - viewer_u) & 3u);
            if (ev.kind == KIND_PASS_IDX || ev.rank == PASS_RANK_IDX) {
                push_tok(FABLE_PLAYER_BASE + rel);
                push_tok(FABLE_TYPE_BASE + FABLE_MTYPE_PASS);
            } else {
                const uint8_t ev_nc = (ev.n_cards > 0) ? ev.n_cards : ev.size;
                const uint8_t* ev_cards_ptr = (ev.n_cards > 0) ? ev.cards : nullptr;
                FableMove mv = danks_action_to_fable(ev.kind, ev.rank, ev_cards_ptr, ev_nc, safe_lvl);
                sort_small_u8(mv.claims, mv.n_claims);
                push_tok(FABLE_PLAYER_BASE + rel);
                push_tok(FABLE_TYPE_BASE + static_cast<int32_t>(mv.mtype));
                for (uint8_t k = 0; k < mv.n_claims; ++k) {
                    push_tok(FABLE_RANK_BASE + static_cast<int32_t>(mv.claims[k]));
                }
            }
        }
    }

    if (ring_count < MAX_TAIL) {
        if (ring_count > 0) {
            std::memcpy(
                out_tokens_512 + 2,
                ring,
                static_cast<size_t>(ring_count) * sizeof(int32_t)
            );
        }
    } else {
        const int first_part = MAX_TAIL - ring_head;
        std::memcpy(
            out_tokens_512 + 2,
            ring + ring_head,
            static_cast<size_t>(first_part) * sizeof(int32_t)
        );
        if (ring_head > 0) {
            std::memcpy(
                out_tokens_512 + 2 + first_part,
                ring,
                static_cast<size_t>(ring_head) * sizeof(int32_t)
            );
        }
    }

    const int32_t seq_len = static_cast<int32_t>(2 + ring_count);
    if (seq_len < FABLE_MAX_SEQ) {
        std::memset(
            out_tokens_512 + seq_len,
            0,
            static_cast<size_t>(FABLE_MAX_SEQ - seq_len) * sizeof(int32_t)
        );
    }
    return seq_len;
}

void encode_fabledan_raw(
    uint8_t viewer,
    uint8_t lvl_idx,
    const uint8_t my_hand_54[CARD_DIM],
    const int32_t left_abs_4[4],
    bool is_free_lead,
    uint8_t lead_kind,
    uint8_t lead_rank,
    uint8_t lead_size,
    const uint8_t lead_cards[10],
    const CompactHistoryEvent* events,
    int num_events,
    const CompactAction* actions,
    int num_actions,
    bool deduplicate,
    FableDanScratch& scratch
) {
    scratch.unique_feats.clear();
    scratch.unique_to_canon.clear();
    scratch.canon_to_unique.clear();
    scratch.unique_sem_keys.clear();
    scratch.num_unique = 0;

    const uint8_t safe_lvl = (lvl_idx < NUM_LEVELS) ? lvl_idx : static_cast<uint8_t>(0);
    const uint8_t fable_lv = danks_rank_to_fable(safe_lvl);
    const uint8_t w_idx = wild_card_idx(safe_lvl);

    scratch.seq_len = encode_fabledan_tokens(events, num_events, viewer, safe_lvl, scratch.tokens);

    if (num_actions <= 0 || actions == nullptr) {
        return;
    }

    // Precompute the static 80-dim template once per turn ([0..37] and [67..79]).
    float base_feat[FABLE_FEAT_DIM]{};

    int hand_rank_cnt[15]{};
    int hand_total = 0;
    for (int c = 0; c < CARD_DIM; ++c) {
        const uint8_t cnt = my_hand_54[c];
        if (cnt > 0) {
            const uint8_t fr = danks_card_to_fable_rank(static_cast<uint8_t>(c));
            hand_rank_cnt[fr] += static_cast<int>(cnt);
            hand_total += static_cast<int>(cnt);
        }
    }
    // [0 .. 14]: hand rank counts / 4
    for (int r = 0; r < 15; ++r) {
        base_feat[r] = static_cast<float>(hand_rank_cnt[r]) * 0.25f;
    }
    // [15]: wildcards in hand / 2
    base_feat[15] = static_cast<float>(my_hand_54[w_idx]) * 0.5f;
    // [16]: hand size / 27
    base_feat[16] = static_cast<float>(hand_total) / 27.0f;

    // [17 .. 20]: cards left per relative player / 27
    // [21 .. 24]: done flags per relative player
    const unsigned viewer_u = static_cast<unsigned>(viewer) & 3u;
    for (int rel = 0; rel < 4; ++rel) {
        const unsigned abs_s = (viewer_u + static_cast<unsigned>(rel)) & 3u;
        const int32_t left_c = (left_abs_4[abs_s] > 0) ? left_abs_4[abs_s] : 0;
        base_feat[17 + rel] = static_cast<float>(left_c) / 27.0f;
        base_feat[21 + rel] = (left_c == 0) ? 1.0f : 0.0f;
    }

    // [25 .. 37]: level one-hot
    base_feat[25 + fable_lv] = 1.0f;

    // [67 .. 79]: lead type one-hot [67..77], lead key / 15 [78], leading flag [79]
    const bool eff_free_lead = is_free_lead || (lead_kind == KIND_PASS_IDX) || (lead_size == 0);
    if (!eff_free_lead) {
        const FableMove lead_mv = danks_action_to_fable(lead_kind, lead_rank, lead_cards, lead_size, safe_lvl);
        if (lead_mv.mtype != FABLE_MTYPE_PASS && lead_mv.mtype < FABLE_N_TYPES) {
            base_feat[67 + lead_mv.mtype] = 1.0f;
            base_feat[78] = static_cast<float>(lead_mv.key) / 15.0f;
            base_feat[79] = 0.0f;
        } else {
            base_feat[79] = 1.0f;
        }
    } else {
        base_feat[79] = 1.0f;
    }

    const size_t n_act_sz = static_cast<size_t>(num_actions);
    scratch.canon_to_unique.resize(n_act_sz);

    if (!deduplicate) {
        scratch.unique_feats.resize(n_act_sz * static_cast<size_t>(FABLE_FEAT_DIM));
        scratch.unique_to_canon.resize(n_act_sz);
        scratch.unique_sem_keys.resize(n_act_sz);
        for (int i = 0; i < num_actions; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const CompactAction& a = actions[i];
            float* dst = scratch.unique_feats.data() + idx * static_cast<size_t>(FABLE_FEAT_DIM);
            fill_action_fable_feat(base_feat, a, safe_lvl, w_idx, dst);
            scratch.unique_to_canon[idx] = static_cast<int32_t>(i);
            scratch.canon_to_unique[idx] = static_cast<int32_t>(i);
            scratch.unique_sem_keys[idx] = pack_fable_semantic_key(a.kind, a.rank, a.n_cards);
        }
        scratch.num_unique = static_cast<int32_t>(num_actions);
        return;
    }

    // Power-of-2 open-addressing hash table with guaranteed load factor <= 0.5.
    size_t cap = 256u;
    const size_t min_cap = n_act_sz * 2u;
    while (cap < min_cap) {
        cap <<= 1u;
    }
    scratch.hash_buckets.assign(cap, -1);
    const size_t mask = cap - 1u;

    float feat[FABLE_FEAT_DIM];
    constexpr size_t FEAT_BYTES = static_cast<size_t>(FABLE_FEAT_DIM) * sizeof(float);

    for (int i = 0; i < num_actions; ++i) {
        const CompactAction& a = actions[i];
        fill_action_fable_feat(base_feat, a, safe_lvl, w_idx, feat);

        const uint64_t h = fnv1a_fable_feat(feat);
        size_t slot = static_cast<size_t>(h) & mask;
        int32_t found_uid = -1;

        while (true) {
            const int32_t existing = scratch.hash_buckets[slot];
            if (existing < 0) {
                break;
            }
            const float* existing_ptr =
                scratch.unique_feats.data() + static_cast<size_t>(existing) * static_cast<size_t>(FABLE_FEAT_DIM);
            if (std::memcmp(existing_ptr, feat, FEAT_BYTES) == 0) {
                found_uid = existing;
                break;
            }
            slot = (slot + 1u) & mask;
        }

        if (found_uid < 0) {
            found_uid = scratch.num_unique++;
            const size_t old_sz = scratch.unique_feats.size();
            scratch.unique_feats.resize(old_sz + static_cast<size_t>(FABLE_FEAT_DIM));
            std::memcpy(scratch.unique_feats.data() + old_sz, feat, FEAT_BYTES);
            scratch.unique_to_canon.push_back(static_cast<int32_t>(i));
            scratch.unique_sem_keys.push_back(pack_fable_semantic_key(a.kind, a.rank, a.n_cards));
            scratch.hash_buckets[slot] = found_uid;
        }

        scratch.canon_to_unique[static_cast<size_t>(i)] = found_uid;
    }
}

void encode_fabledan_table(
    const FastTable& table,
    uint8_t seat,
    FableDanScratch& scratch
) {
    int32_t left_abs[4];
    for (int s = 0; s < 4; ++s) {
        left_abs[s] = static_cast<int32_t>(table.hands[s].total);
    }
    const bool fl = table.trick.is_free_lead || (table.trick.kind == KIND_PASS_IDX) || (table.trick.size == 0);
    encode_fabledan_raw(
        seat,
        table.lvl_idx,
        table.hands[seat].cnt,
        left_abs,
        fl,
        fl ? static_cast<uint8_t>(KIND_PASS_IDX) : table.trick.kind,
        fl ? static_cast<uint8_t>(PASS_RANK_IDX) : table.trick.rank,
        fl ? static_cast<uint8_t>(0) : table.trick.size,
        table.trick.cards,
        table.history,
        static_cast<int>(table.history_len),
        table.legal_actions.items.data(),
        table.legal_actions.size(),
        true,
        scratch
    );
}

}  // namespace danks_v4
