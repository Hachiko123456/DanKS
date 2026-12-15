// Bitmask-accelerated legal move generation fused with lossless window-level
// flush-preserving canonical deduplication for DanKS v5.0.
#pragma once

#include <cstdint>

#include "danks_v5/card_repr.hpp"

namespace danks_v5 {

// Generate the complete, deduplicated, deterministically sorted canonical legal action list
// into `out` (cleared on entry).
//
// Guarantees 100% equivalence (set, representative cards, and exact output order) with:
//   guandan/engine/python_rules.py (first_actions / second_actions)
//   + DanKS_v5/core/canonical.py::deduplicate_legal_actions.
void generate_canonical_actions(
    const HandState& hand,
    uint8_t lvl_idx,
    bool is_free_lead,
    uint8_t trick_kind,
    uint8_t trick_rank,
    uint8_t trick_size,
    ActionList& out
);

// Canonical sequence-rank inference matching python_rules._sequence_value_from_counts.
// `counts_nat[0..12]` is indexed in natural order 2=0, 3=1, ..., K=11, A=12.
// Returns natural rank index (0..12) of the highest valid endpoint, or 255 if invalid.
uint8_t infer_sequence_high_rank(
    const uint8_t counts_nat[NUM_LEVELS],
    uint8_t wild_cnt,
    uint8_t group_size
) noexcept;

}  // namespace danks_v5
