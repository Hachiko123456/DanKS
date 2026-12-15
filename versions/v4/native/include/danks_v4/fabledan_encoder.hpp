// Zero-heap-hot-path FableDan 48-vocab tokenizer and 80-dim feature encoder with
// exact FNV-1a 64-bit + memcmp deduplication for DanKS v4.
// Strictly aligned with external/fabledan/encode.py and DanKS_v4/rl/env_v4.py::V4FableDanAgent.
#pragma once

#include <cstdint>
#include <vector>

#include "danks_v4/card_repr.hpp"
#include "danks_v4/fast_table.hpp"

namespace danks_v4 {

inline constexpr int FABLE_VOCAB = 48;
inline constexpr int FABLE_PAD_TOK = 0;
inline constexpr int FABLE_BOS_TOK = 1;
inline constexpr int FABLE_LEVEL_BASE = 2;     // + fable_lv (0..12)
inline constexpr int FABLE_PLAYER_BASE = 15;   // + rel_seat (0..3)
inline constexpr int FABLE_TYPE_BASE = 19;     // + fable_mtype (0..10)
inline constexpr int FABLE_TRIBUTE_TOK = 30;
inline constexpr int FABLE_RETURN_TOK = 31;
inline constexpr int FABLE_RANK_BASE = 32;     // + fable_rank (0..14)
inline constexpr int FABLE_MAX_SEQ = 512;
inline constexpr int FABLE_N_TYPES = 11;
inline constexpr int FABLE_FEAT_DIM = 80;

// FableDan move type enum (matching external/fabledan/combos.py)
inline constexpr uint8_t FABLE_MTYPE_PASS = 0;
inline constexpr uint8_t FABLE_MTYPE_SINGLE = 1;
inline constexpr uint8_t FABLE_MTYPE_PAIR = 2;
inline constexpr uint8_t FABLE_MTYPE_TRIPLE = 3;
inline constexpr uint8_t FABLE_MTYPE_FULL = 4;
inline constexpr uint8_t FABLE_MTYPE_STRAIGHT = 5;
inline constexpr uint8_t FABLE_MTYPE_PLATE = 6;
inline constexpr uint8_t FABLE_MTYPE_TUBE = 7;
inline constexpr uint8_t FABLE_MTYPE_BOMB = 8;
inline constexpr uint8_t FABLE_MTYPE_SFLUSH = 9;
inline constexpr uint8_t FABLE_MTYPE_ROCKET = 10;

// DanKS v4 rank (2=0..K=11, A=12, BJ=13, RJ=14) -> FableDan rank (A=0, 2=1..K=12, sj=13, BJ=14).
inline constexpr uint8_t danks_rank_to_fable(uint8_t r) noexcept {
    if (r == 12) {
        return 0;
    }
    if (r < 12) {
        return static_cast<uint8_t>(r + 1);
    }
    return r;
}

// DanKS v4 physical card ID (0..53) -> FableDan rank (0..14).
inline constexpr uint8_t danks_card_to_fable_rank(uint8_t card_id) noexcept {
    if (card_id == BJ_CARD_IDX) {
        return 13;
    }
    if (card_id == RJ_CARD_IDX) {
        return 14;
    }
    return danks_rank_to_fable(static_cast<uint8_t>(card_id % NUM_LEVELS));
}

// Pack DanKS (kind, rank, size) into a unique semantic group ID matching V4FableDanAgent's
// `(kind, rank, len(cards))` deduplication key for Top-3 Boltzmann sampling.
inline constexpr int32_t pack_fable_semantic_key(
    uint8_t kind,
    uint8_t rank,
    uint8_t n_cards
) noexcept {
    return (static_cast<int32_t>(kind) << 12) |
           (static_cast<int32_t>(rank) << 4) |
           static_cast<int32_t>(n_cards);
}

// Reusable per-slot scratch buffers for allocation-free FableDan encoding and deduplication.
struct FableDanScratch {
    std::vector<float> unique_feats;       // [num_unique * FABLE_FEAT_DIM]
    std::vector<int32_t> unique_to_canon;  // [num_unique] earliest input action idx for each unique row
    std::vector<int32_t> canon_to_unique;  // [num_actions] unique row idx for each input action
    std::vector<int32_t> unique_sem_keys;  // [num_unique] packed (kind, rank, n_cards) semantic keys
    std::vector<int32_t> hash_buckets;     // dynamic power-of-2 open-addressing table (load <= 0.5)
    int32_t tokens[FABLE_MAX_SEQ]{};       // right-padded with FABLE_PAD_TOK (0)
    int32_t seq_len = 0;                   // valid token count in [2, FABLE_MAX_SEQ]
    int32_t num_unique = 0;                // U <= num_actions

    FableDanScratch() {
        unique_feats.reserve(512u * static_cast<size_t>(FABLE_FEAT_DIM));
        unique_to_canon.reserve(512u);
        canon_to_unique.reserve(4096u);
        unique_sem_keys.reserve(512u);
        hash_buckets.reserve(2048u);
    }
};

// Tokenize history events for `viewer` under `lvl_idx`, writing into `out_tokens_512`.
// Truncates sequences longer than FABLE_MAX_SEQ as `toks[0..1] + tail[510]` and zero-pads trailing slots.
// Returns valid sequence length in [2, FABLE_MAX_SEQ].
int32_t encode_fabledan_tokens(
    const CompactHistoryEvent* events,
    int num_events,
    uint8_t viewer,
    uint8_t lvl_idx,
    int32_t* out_tokens_512
) noexcept;

// Encode a FastTable decision for `seat` into `scratch` (tokens + deduplicated [U, 80] features + mappings).
void encode_fabledan_table(
    const FastTable& table,
    uint8_t seat,
    FableDanScratch& scratch
);

// Stateless raw encoder for arbitrary action lists (used by L2 parity tests against external/fabledan/encode.py).
// When `deduplicate == false`, emits all N rows verbatim (U == N, identity index mappings).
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
);

}  // namespace danks_v4
