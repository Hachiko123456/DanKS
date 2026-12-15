// Pure pybind11 + NumPy C-ABI bindings for DanKS v5.0 (`danks_v5_schema_v3`) C++20 native engine (ZERO libtorch).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "danks_v5/card_repr.hpp"
#include "danks_v5/env_pool.hpp"
#include "danks_v5/fabledan_encoder.hpp"
#include "danks_v5/fast_table.hpp"
#include "danks_v5/feature_encoder.hpp"
#include "danks_v5/move_gen.hpp"
#include "danks_v5/rollout_storage.hpp"
#include "danks_v5/schema_constants.hpp"

namespace py = pybind11;

namespace {

using namespace danks_v5;

inline void check_range(int val, int lo, int hi, const char* name) {
    if (val < lo || val > hi) {
        throw py::value_error(
            std::string(name) + " must be in [" + std::to_string(lo) + ", " +
            std::to_string(hi) + "], got " + std::to_string(val)
        );
    }
}

template <typename T>
inline void validate_array(
    const py::array& arr,
    const char* name,
    std::initializer_list<py::ssize_t> expected_shape,
    bool require_writeable
) {
    if (!arr.dtype().equal(py::dtype::of<T>())) {
        throw py::value_error(
            std::string(name) + " has wrong dtype (expected " +
            std::string(py::str(py::dtype::of<T>())) + ", got " +
            std::string(py::str(arr.dtype())) + ")"
        );
    }
    if ((arr.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(name) + " must be C-contiguous (c_style)");
    }
    if (require_writeable && !arr.writeable()) {
        throw py::value_error(std::string(name) + " must be writeable");
    }
    const py::ssize_t exp_ndim = static_cast<py::ssize_t>(expected_shape.size());
    if (arr.ndim() != exp_ndim) {
        throw py::value_error(
            std::string(name) + " must have ndim=" + std::to_string(exp_ndim) +
            ", got ndim=" + std::to_string(arr.ndim())
        );
    }
    py::ssize_t axis = 0;
    for (py::ssize_t exp_dim : expected_shape) {
        if (exp_dim >= 0 && arr.shape(axis) != exp_dim) {
            throw py::value_error(
                std::string(name) + " axis " + std::to_string(axis) +
                " must be " + std::to_string(exp_dim) +
                ", got " + std::to_string(arr.shape(axis))
            );
        }
        ++axis;
    }
}

template <typename T>
inline const T* require_input_ptr(
    const py::array& arr,
    const char* name,
    std::initializer_list<py::ssize_t> expected_shape
) {
    validate_array<T>(arr, name, expected_shape, false);
    return static_cast<const T*>(arr.data());
}

template <typename T>
inline T* require_output_ptr(
    py::array& arr,
    const char* name,
    std::initializer_list<py::ssize_t> expected_shape
) {
    validate_array<T>(arr, name, expected_shape, true);
    return static_cast<T*>(arr.mutable_data());
}

py::tuple pack_action_list(const ActionList& al) {
    const py::ssize_t n = static_cast<py::ssize_t>(al.size());
    py::ssize_t total_cards = 0;
    for (int i = 0; i < al.size(); ++i) {
        total_cards += static_cast<py::ssize_t>(al[i].n_cards);
    }

    py::array_t<uint8_t> meta({n, static_cast<py::ssize_t>(3)});
    py::array_t<uint8_t> cards_flat({total_cards});
    py::array_t<int32_t> card_offsets({n + 1});

    uint8_t* meta_ptr = meta.mutable_data();
    uint8_t* cards_ptr = cards_flat.mutable_data();
    int32_t* off_ptr = card_offsets.mutable_data();

    int32_t cursor = 0;
    off_ptr[0] = 0;
    for (int i = 0; i < al.size(); ++i) {
        const CompactAction& a = al[i];
        const size_t mbase = static_cast<size_t>(i) * 3u;
        meta_ptr[mbase + 0] = a.kind;
        meta_ptr[mbase + 1] = a.rank;
        meta_ptr[mbase + 2] = a.n_cards;
        for (uint8_t k = 0; k < a.n_cards; ++k) {
            cards_ptr[cursor++] = a.cards[k];
        }
        off_ptr[i + 1] = cursor;
    }

    return py::make_tuple(std::move(meta), std::move(cards_flat), std::move(card_offsets));
}

py::tuple py_generate_canonical_actions(
    const py::array& hand_54_u8,
    int level_idx,
    bool is_free_lead,
    int trick_kind,
    int trick_rank,
    int trick_size
) {
    check_range(level_idx, 0, NUM_LEVELS - 1, "level_idx");
    check_range(trick_kind, 0, ACTION_KIND_DIM - 1, "trick_kind");
    check_range(trick_rank, 0, RANK_DIM - 1, "trick_rank");
    check_range(trick_size, 0, 10, "trick_size");

    const uint8_t* hand_ptr = require_input_ptr<uint8_t>(
        hand_54_u8, "hand_54_u8", {static_cast<py::ssize_t>(CARD_DIM)}
    );

    HandState hand{};
    std::memcpy(hand.cnt, hand_ptr, CARD_DIM);
    hand.rebuild_from_counts(static_cast<uint8_t>(level_idx));

    ActionList out;
    {
        py::gil_scoped_release release;
        generate_canonical_actions(
            hand,
            static_cast<uint8_t>(level_idx),
            is_free_lead,
            static_cast<uint8_t>(trick_kind),
            static_cast<uint8_t>(trick_rank),
            static_cast<uint8_t>(trick_size),
            out
        );
    }
    return pack_action_list(out);
}

void table_encode_public_state_into(
    const FastTable& table,
    int seat,
    py::array out_state,
    py::array out_hist
) {
    check_range(seat, 0, 3, "seat");
    float* state_ptr = require_output_ptr<float>(
        out_state, "out_state", {static_cast<py::ssize_t>(STATE_DIM)}
    );
    float* hist_ptr = require_output_ptr<float>(
        out_hist,
        "out_hist",
        {static_cast<py::ssize_t>(HISTORY_LEN), static_cast<py::ssize_t>(HISTORY_DIM)}
    );
    encode_public_state(table, static_cast<uint8_t>(seat), state_ptr, hist_ptr);
}

void table_encode_actions_into(
    const FastTable& table,
    int seat,
    py::array out_actions
) {
    check_range(seat, 0, 3, "seat");
    if (seat != static_cast<int>(table.current_seat)) {
        throw py::value_error(
            "encode_actions_into: seat (" + std::to_string(seat) +
            ") must match table.current_seat (" + std::to_string(static_cast<int>(table.current_seat)) + ")"
        );
    }
    const py::ssize_t n_act = static_cast<py::ssize_t>(table.legal_actions.size());
    float* act_ptr = require_output_ptr<float>(
        out_actions, "out_actions", {n_act, static_cast<py::ssize_t>(ACTION_DIM)}
    );
    encode_actions_batch(table, static_cast<uint8_t>(seat), act_ptr);
}

void table_encode_full_state_into(
    const FastTable& table,
    int seat,
    int partner_mode,
    const py::array& state_vec,
    py::array out_full
) {
    check_range(seat, 0, 3, "seat");
    check_range(partner_mode, 0, PARTNER_MODE_DIM - 1, "partner_mode");
    const float* state_ptr = require_input_ptr<float>(
        state_vec, "state_vec", {static_cast<py::ssize_t>(STATE_DIM)}
    );
    float* full_ptr = require_output_ptr<float>(
        out_full, "out_full", {static_cast<py::ssize_t>(FULL_STATE_DIM)}
    );
    encode_privileged_full_state(
        table,
        static_cast<uint8_t>(seat),
        static_cast<uint8_t>(partner_mode),
        state_ptr,
        full_ptr
    );
}

void table_encode_belief_into(
    const FastTable& table,
    int seat,
    py::array out_dist_3x16,
    py::array out_mask_16,
    py::array out_bombs_15
) {
    check_range(seat, 0, 3, "seat");
    float* dist_ptr = require_output_ptr<float>(
        out_dist_3x16,
        "out_dist_3x16",
        {static_cast<py::ssize_t>(BELIEF_SEATS), static_cast<py::ssize_t>(BELIEF_CATS)}
    );
    float* mask_ptr = require_output_ptr<float>(
        out_mask_16, "out_mask_16", {static_cast<py::ssize_t>(BELIEF_CATS)}
    );
    float* bombs_ptr = require_output_ptr<float>(
        out_bombs_15, "out_bombs_15", {static_cast<py::ssize_t>(BELIEF_BOMB_DIM)}
    );
    encode_belief_targets(table, static_cast<uint8_t>(seat), dist_ptr, mask_ptr, bombs_ptr);
}

void table_encode_shared_partner_into(
    const FastTable& table,
    int seat,
    const py::object& out_partner_state,
    const py::object& out_partner_belief,
    const py::object& out_action_synergy
) {
    check_range(seat, 0, 3, "seat");
    float* ps_ptr = nullptr;
    py::array ps_arr;
    if (!out_partner_state.is_none()) {
        if (!py::isinstance<py::array>(out_partner_state)) {
            throw py::value_error("out_partner_state must be None or float32 ndarray [132]");
        }
        ps_arr = py::reinterpret_borrow<py::array>(out_partner_state);
        ps_ptr = require_output_ptr<float>(
            ps_arr, "out_partner_state", {static_cast<py::ssize_t>(PARTNER_STATE_DIM)}
        );
    }
    float* pb_ptr = nullptr;
    py::array pb_arr;
    if (!out_partner_belief.is_none()) {
        if (!py::isinstance<py::array>(out_partner_belief)) {
            throw py::value_error("out_partner_belief must be None or float32 ndarray [21]");
        }
        pb_arr = py::reinterpret_borrow<py::array>(out_partner_belief);
        pb_ptr = require_output_ptr<float>(
            pb_arr, "out_partner_belief", {static_cast<py::ssize_t>(PARTNER_BELIEF_GT_DIM)}
        );
    }
    float* syn_ptr = nullptr;
    py::array syn_arr;
    if (!out_action_synergy.is_none()) {
        if (seat != static_cast<int>(table.current_seat)) {
            throw py::value_error(
                "encode_shared_partner_into: seat must match table.current_seat when out_action_synergy is provided"
            );
        }
        if (!py::isinstance<py::array>(out_action_synergy)) {
            throw py::value_error("out_action_synergy must be None or float32 ndarray [N, 16]");
        }
        syn_arr = py::reinterpret_borrow<py::array>(out_action_synergy);
        const py::ssize_t n_act = static_cast<py::ssize_t>(table.legal_actions.size());
        syn_ptr = require_output_ptr<float>(
            syn_arr, "out_action_synergy", {n_act, static_cast<py::ssize_t>(PARTNER_SYNERGY_DIM)}
        );
    }
    encode_shared_partner_features(table, static_cast<uint8_t>(seat), ps_ptr, pb_ptr, syn_ptr);
}

void py_encode_public_state_raw_into(
    int my_seat,
    int lvl_idx,
    const py::array& my_hand_54_u8,
    const py::array& public_counts_rel_4_i32,
    const py::array& played_rel_4x54_u8,
    bool is_free_lead,
    int trick_kind,
    int trick_rank,
    int trick_size,
    const py::object& trick_cards_54_u8,
    int last_player_rel,
    const py::object& history_i32,
    py::array out_state,
    py::array out_hist,
    const py::object& first_finisher_rel
) {
    check_range(my_seat, 0, 3, "my_seat");
    check_range(lvl_idx, 0, NUM_LEVELS - 1, "lvl_idx");
    check_range(trick_kind, 0, ACTION_KIND_DIM - 1, "trick_kind");
    check_range(trick_rank, 0, RANK_DIM - 1, "trick_rank");
    check_range(trick_size, 0, 10, "trick_size");
    check_range(last_player_rel, -1, 3, "last_player_rel");

    int8_t ff_rel = FIRST_FINISHER_AUTO;
    if (!first_finisher_rel.is_none()) {
        if (py::isinstance<py::bool_>(first_finisher_rel)) {
            throw py::value_error("first_finisher_rel must be None or int in [-1, 3], not bool");
        }
        const int ff_val = first_finisher_rel.cast<int>();
        check_range(ff_val, -1, 3, "first_finisher_rel");
        ff_rel = static_cast<int8_t>(ff_val);
    }

    const uint8_t* hand_ptr = require_input_ptr<uint8_t>(
        my_hand_54_u8, "my_hand_54_u8", {static_cast<py::ssize_t>(CARD_DIM)}
    );
    const int32_t* pub_ptr = require_input_ptr<int32_t>(
        public_counts_rel_4_i32, "public_counts_rel_4_i32", {static_cast<py::ssize_t>(4)}
    );
    const uint8_t* played_ptr = require_input_ptr<uint8_t>(
        played_rel_4x54_u8,
        "played_rel_4x54_u8",
        {static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(CARD_DIM)}
    );

    const uint8_t* trick_cards_ptr = nullptr;
    py::array trick_cards_arr;
    if (!trick_cards_54_u8.is_none()) {
        if (!py::isinstance<py::array>(trick_cards_54_u8)) {
            throw py::value_error("trick_cards_54_u8 must be None or a uint8 ndarray of shape (54,)");
        }
        trick_cards_arr = py::reinterpret_borrow<py::array>(trick_cards_54_u8);
        trick_cards_ptr = require_input_ptr<uint8_t>(
            trick_cards_arr, "trick_cards_54_u8", {static_cast<py::ssize_t>(CARD_DIM)}
        );
    }

    std::vector<CompactHistoryEvent> ev_buf;
    if (!history_i32.is_none()) {
        if (!py::isinstance<py::array>(history_i32)) {
            throw py::value_error(
                "history_i32 must be None or an int32 ndarray of shape (H, 5), (H, 7), or (H, 8)"
            );
        }
        py::array hist_arr = py::reinterpret_borrow<py::array>(history_i32);
        const int32_t* h_ptr = require_input_ptr<int32_t>(
            hist_arr, "history_i32", {static_cast<py::ssize_t>(-1), static_cast<py::ssize_t>(-1)}
        );
        const py::ssize_t total_h = hist_arr.shape(0);
        const py::ssize_t h_cols = hist_arr.shape(1);
        if (h_cols != 5 && h_cols != 7 && h_cols != 8) {
            throw py::value_error(
                "history_i32 axis 1 must be 5, 7, or 8, got " + std::to_string(h_cols)
            );
        }
        if (total_h > static_cast<py::ssize_t>(std::numeric_limits<int>::max())) {
            throw py::value_error("history_i32 length exceeds int maximum");
        }
        ev_buf.resize(static_cast<size_t>(total_h));
        for (py::ssize_t i = 0; i < total_h; ++i) {
            const int32_t* r = h_ptr + static_cast<size_t>(i) * static_cast<size_t>(h_cols);
            check_range(r[0], 0, 3, "history[abs_seat]");
            check_range(r[1], 0, ACTION_KIND_DIM - 1, "history[kind]");
            check_range(r[2], 0, RANK_DIM - 1, "history[rank]");
            check_range(r[3], 0, 10, "history[size]");
            check_range(r[4], 0, 1, "history[is_free_lead]");
            CompactHistoryEvent& ev = ev_buf[static_cast<size_t>(i)];
            ev.abs_seat = static_cast<uint8_t>(r[0]);
            ev.kind = static_cast<uint8_t>(r[1]);
            ev.rank = static_cast<uint8_t>(r[2]);
            ev.size = static_cast<uint8_t>(r[3]);
            ev.is_free_lead = static_cast<uint8_t>(r[4]);
            if (h_cols >= 7) {
                check_range(r[5], 0, 10, "history[wilds_used]");
                check_range(r[6], -1, 27, "history[remaining_after]");
                ev.wilds_used = static_cast<uint8_t>(r[5]);
                ev.remaining_after =
                    (r[6] < 0) ? HIST_REM_UNKNOWN : static_cast<uint8_t>(r[6]);
            } else {
                ev.wilds_used = 0;
                ev.remaining_after = HIST_REM_UNKNOWN;
            }
            if (h_cols == 8) {
                check_range(r[7], 0, 10, "history[spent_ctrl_cards]");
                ev.spent_ctrl_cards = static_cast<uint8_t>(r[7]);
            } else {
                ev.spent_ctrl_cards = 0;
            }
            ev.tactical_flags = 0;
            ev.n_cards = 0;
        }
    }

    float* state_ptr = require_output_ptr<float>(
        out_state, "out_state", {static_cast<py::ssize_t>(STATE_DIM)}
    );
    float* hist_ptr = require_output_ptr<float>(
        out_hist,
        "out_hist",
        {static_cast<py::ssize_t>(HISTORY_LEN), static_cast<py::ssize_t>(HISTORY_DIM)}
    );

    encode_public_state_raw(
        static_cast<uint8_t>(my_seat),
        static_cast<uint8_t>(lvl_idx),
        hand_ptr,
        pub_ptr,
        reinterpret_cast<const uint8_t (*)[CARD_DIM]>(played_ptr),
        is_free_lead,
        static_cast<uint8_t>(trick_kind),
        static_cast<uint8_t>(trick_rank),
        static_cast<uint8_t>(trick_size),
        trick_cards_ptr,
        static_cast<int8_t>(last_player_rel),
        ev_buf.empty() ? nullptr : ev_buf.data(),
        static_cast<int>(ev_buf.size()),
        state_ptr,
        hist_ptr,
        ff_rel
    );
}

void py_encode_actions_raw_into(
    const py::array& hand_54_u8,
    int lvl_idx,
    const py::array& actions_meta_Nx3_u8,
    const py::array& cards_flat_u8,
    const py::array& card_offsets_Np1_i32,
    const py::array& public_counts_rel_4_i32,
    bool is_free_lead,
    int trick_kind,
    py::array out_actions,
    int last_player_rel
) {
    check_range(lvl_idx, 0, NUM_LEVELS - 1, "lvl_idx");
    check_range(trick_kind, 0, ACTION_KIND_DIM - 1, "trick_kind");
    check_range(last_player_rel, -1, 3, "last_player_rel");

    const uint8_t* hand_ptr = require_input_ptr<uint8_t>(
        hand_54_u8, "hand_54_u8", {static_cast<py::ssize_t>(CARD_DIM)}
    );
    const uint8_t* meta_ptr = require_input_ptr<uint8_t>(
        actions_meta_Nx3_u8,
        "actions_meta_Nx3_u8",
        {static_cast<py::ssize_t>(-1), static_cast<py::ssize_t>(3)}
    );
    const py::ssize_t n_act = actions_meta_Nx3_u8.shape(0);

    const uint8_t* cards_ptr = require_input_ptr<uint8_t>(
        cards_flat_u8, "cards_flat_u8", {static_cast<py::ssize_t>(-1)}
    );
    const py::ssize_t m_cards = cards_flat_u8.shape(0);

    const int32_t* off_ptr = require_input_ptr<int32_t>(
        card_offsets_Np1_i32, "card_offsets_Np1_i32", {n_act + 1}
    );
    const int32_t* pub_ptr = require_input_ptr<int32_t>(
        public_counts_rel_4_i32, "public_counts_rel_4_i32", {static_cast<py::ssize_t>(4)}
    );
    float* out_ptr = require_output_ptr<float>(
        out_actions, "out_actions", {n_act, static_cast<py::ssize_t>(ACTION_DIM)}
    );

    if (off_ptr[0] != 0) {
        throw py::value_error("card_offsets_Np1_i32[0] must be 0");
    }
    if (n_act == 0) {
        return;
    }

    HandState hand{};
    std::memcpy(hand.cnt, hand_ptr, CARD_DIM);
    hand.rebuild_from_counts(static_cast<uint8_t>(lvl_idx));

    std::vector<CompactAction> actions(static_cast<size_t>(n_act));
    for (py::ssize_t i = 0; i < n_act; ++i) {
        const size_t mb = static_cast<size_t>(i) * 3u;
        const uint8_t kind = meta_ptr[mb + 0];
        const uint8_t rank = meta_ptr[mb + 1];
        const uint8_t n_cards = meta_ptr[mb + 2];
        if (kind >= ACTION_KIND_DIM) {
            throw py::value_error("actions_meta kind out of range [0, 10]");
        }
        if (rank >= RANK_DIM) {
            throw py::value_error("actions_meta rank out of range [0, 15]");
        }
        if (n_cards > 10) {
            throw py::value_error("actions_meta n_cards exceeds maximum 10");
        }
        const int32_t start = off_ptr[i];
        const int32_t end = off_ptr[i + 1];
        if (end < start || static_cast<py::ssize_t>(end) > m_cards) {
            throw py::value_error("card_offsets_Np1_i32 out of bounds for cards_flat_u8");
        }
        if (end - start != static_cast<int32_t>(n_cards)) {
            throw py::value_error("card_offsets span does not match actions_meta n_cards");
        }

        CompactAction& a = actions[static_cast<size_t>(i)];
        a.kind = kind;
        a.rank = rank;
        a.n_cards = n_cards;
        for (uint8_t k = 0; k < n_cards; ++k) {
            const uint8_t c = cards_ptr[start + k];
            if (c >= CARD_DIM) {
                throw py::value_error("cards_flat_u8 contains card ID >= 54");
            }
            int seen = 1;
            for (uint8_t p = 0; p < k; ++p) {
                if (a.cards[p] == c) {
                    ++seen;
                }
            }
            if (seen > static_cast<int>(hand.cnt[c])) {
                throw py::value_error("action uses cards not present in hand_54_u8");
            }
            a.cards[k] = c;
        }
    }

    encode_actions_raw(
        hand,
        static_cast<uint8_t>(lvl_idx),
        actions.data(),
        static_cast<int>(n_act),
        pub_ptr,
        is_free_lead,
        static_cast<uint8_t>(trick_kind),
        out_ptr,
        static_cast<int8_t>(last_player_rel)
    );
}

void py_encode_full_state_raw_into(
    int my_seat,
    int lvl_idx,
    const py::array& all_4_hands_cw_4x54_u8,
    int partner_mode,
    const py::array& state_vec,
    py::array out_full
) {
    check_range(my_seat, 0, 3, "my_seat");
    check_range(lvl_idx, 0, NUM_LEVELS - 1, "lvl_idx");
    check_range(partner_mode, 0, PARTNER_MODE_DIM - 1, "partner_mode");

    const uint8_t* hands_ptr = require_input_ptr<uint8_t>(
        all_4_hands_cw_4x54_u8,
        "all_4_hands_cw_4x54_u8",
        {static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(CARD_DIM)}
    );
    const float* state_ptr = require_input_ptr<float>(
        state_vec, "state_vec", {static_cast<py::ssize_t>(STATE_DIM)}
    );
    float* full_ptr = require_output_ptr<float>(
        out_full, "out_full", {static_cast<py::ssize_t>(FULL_STATE_DIM)}
    );

    encode_privileged_full_state_raw(
        static_cast<uint8_t>(my_seat),
        static_cast<uint8_t>(lvl_idx),
        reinterpret_cast<const uint8_t (*)[CARD_DIM]>(hands_ptr),
        static_cast<uint8_t>(partner_mode),
        state_ptr,
        full_ptr
    );
}

void py_encode_belief_raw_into(
    int my_seat,
    int lvl_idx,
    const py::array& all_4_hands_cw_4x54_u8,
    py::array out_dist_3x16,
    py::array out_mask_16,
    py::array out_bombs_15
) {
    check_range(my_seat, 0, 3, "my_seat");
    check_range(lvl_idx, 0, NUM_LEVELS - 1, "lvl_idx");

    const uint8_t* hands_ptr = require_input_ptr<uint8_t>(
        all_4_hands_cw_4x54_u8,
        "all_4_hands_cw_4x54_u8",
        {static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(CARD_DIM)}
    );
    float* dist_ptr = require_output_ptr<float>(
        out_dist_3x16,
        "out_dist_3x16",
        {static_cast<py::ssize_t>(BELIEF_SEATS), static_cast<py::ssize_t>(BELIEF_CATS)}
    );
    float* mask_ptr = require_output_ptr<float>(
        out_mask_16, "out_mask_16", {static_cast<py::ssize_t>(BELIEF_CATS)}
    );
    float* bombs_ptr = require_output_ptr<float>(
        out_bombs_15, "out_bombs_15", {static_cast<py::ssize_t>(BELIEF_BOMB_DIM)}
    );

    encode_belief_targets_raw(
        static_cast<uint8_t>(my_seat),
        static_cast<uint8_t>(lvl_idx),
        reinterpret_cast<const uint8_t (*)[CARD_DIM]>(hands_ptr),
        dist_ptr,
        mask_ptr,
        bombs_ptr
    );
}

// ---------------------------------------------------------------------------
// Zero-Copy NumPy Ownership Helpers
// ---------------------------------------------------------------------------

template <typename T>
py::array_t<T> vector_to_numpy_zero_copy(
    std::vector<T>&& vec,
    std::initializer_list<py::ssize_t> shape
) {
    std::vector<py::ssize_t> dims(shape);
    if (vec.empty()) {
        return py::array_t<T>(dims);
    }
    auto up = std::make_unique<std::vector<T>>(std::move(vec));
    std::vector<T>* raw = up.get();
    py::capsule owner(raw, [](void* p) {
        delete static_cast<std::vector<T>*>(p);
    });
    up.release();
    return py::array_t<T>(dims, {}, raw->data(), owner);
}

py::array vector_u8_to_bool_numpy_zero_copy(
    std::vector<uint8_t>&& vec,
    std::initializer_list<py::ssize_t> shape
) {
    static_assert(sizeof(bool) == sizeof(uint8_t), "bool must be 1 byte for zero-copy np.bool_ view");
    std::vector<py::ssize_t> dims(shape);
    if (vec.empty()) {
        return py::array_t<bool>(dims);
    }
    auto up = std::make_unique<std::vector<uint8_t>>(std::move(vec));
    std::vector<uint8_t>* raw = up.get();
    py::capsule owner(raw, [](void* p) {
        delete static_cast<std::vector<uint8_t>*>(p);
    });
    up.release();
    return py::array(
        py::dtype::of<bool>(),
        dims,
        {},
        static_cast<const void*>(raw->data()),
        owner
    );
}

// ---------------------------------------------------------------------------
// FableDan Encoder Bindings
// ---------------------------------------------------------------------------

py::tuple pack_fabledan_scratch(FableDanScratch&& scratch) {
    py::array_t<int32_t> tokens({static_cast<py::ssize_t>(FABLE_MAX_SEQ)});
    std::memcpy(
        tokens.mutable_data(),
        scratch.tokens,
        static_cast<size_t>(FABLE_MAX_SEQ) * sizeof(int32_t)
    );
    const int seq_len = static_cast<int>(scratch.seq_len);
    const py::ssize_t u = static_cast<py::ssize_t>(scratch.num_unique);
    const py::ssize_t n = static_cast<py::ssize_t>(scratch.canon_to_unique.size());

    py::array_t<float> unique_feats = vector_to_numpy_zero_copy<float>(
        std::move(scratch.unique_feats),
        {u, static_cast<py::ssize_t>(FABLE_FEAT_DIM)}
    );
    py::array_t<int32_t> unique_to_canon = vector_to_numpy_zero_copy<int32_t>(
        std::move(scratch.unique_to_canon),
        {u}
    );
    py::array_t<int32_t> canon_to_unique = vector_to_numpy_zero_copy<int32_t>(
        std::move(scratch.canon_to_unique),
        {n}
    );
    py::array_t<int32_t> unique_sem_keys = vector_to_numpy_zero_copy<int32_t>(
        std::move(scratch.unique_sem_keys),
        {u}
    );
    return py::make_tuple(
        std::move(tokens),
        seq_len,
        std::move(unique_feats),
        std::move(unique_to_canon),
        std::move(canon_to_unique),
        std::move(unique_sem_keys)
    );
}

py::tuple py_encode_fabledan_table(const FastTable& table, int seat) {
    check_range(seat, 0, 3, "seat");
    if (seat != static_cast<int>(table.current_seat)) {
        throw py::value_error(
            "encode_fabledan_table: seat (" + std::to_string(seat) +
            ") must match table.current_seat (" + std::to_string(static_cast<int>(table.current_seat)) + ")"
        );
    }
    FableDanScratch scratch;
    {
        py::gil_scoped_release release;
        encode_fabledan_table(table, static_cast<uint8_t>(seat), scratch);
    }
    return pack_fabledan_scratch(std::move(scratch));
}

py::tuple py_encode_fabledan_raw(
    int viewer,
    int lvl_idx,
    const py::array& my_hand_54_u8,
    const py::array& left_abs_4_i32,
    bool is_free_lead,
    int lead_kind,
    int lead_rank,
    int lead_size,
    const py::object& lead_cards_u8,
    const py::object& history_meta_Hx5_i32,
    const py::object& history_cards_flat_u8,
    const py::object& history_card_offsets_i32,
    const py::array& actions_meta_Nx3_u8,
    const py::array& actions_cards_flat_u8,
    const py::array& actions_card_offsets_i32,
    bool deduplicate
) {
    check_range(viewer, 0, 3, "viewer");
    check_range(lvl_idx, 0, NUM_LEVELS - 1, "lvl_idx");
    check_range(lead_kind, 0, ACTION_KIND_DIM - 1, "lead_kind");
    check_range(lead_rank, 0, RANK_DIM - 1, "lead_rank");
    check_range(lead_size, 0, 10, "lead_size");

    const uint8_t* hand_ptr = require_input_ptr<uint8_t>(
        my_hand_54_u8, "my_hand_54_u8", {static_cast<py::ssize_t>(CARD_DIM)}
    );
    const int32_t* left_ptr = require_input_ptr<int32_t>(
        left_abs_4_i32, "left_abs_4_i32", {static_cast<py::ssize_t>(4)}
    );

    uint8_t my_hand[CARD_DIM]{};
    std::memcpy(my_hand, hand_ptr, CARD_DIM);
    int32_t left_abs[4]{};
    std::memcpy(left_abs, left_ptr, sizeof(left_abs));

    uint8_t lead_cards[10]{};
    bool has_lead_cards = false;
    if (!lead_cards_u8.is_none()) {
        if (!py::isinstance<py::array>(lead_cards_u8)) {
            throw py::value_error("lead_cards_u8 must be None or a 1-D uint8 ndarray");
        }
        py::array lc_arr = py::reinterpret_borrow<py::array>(lead_cards_u8);
        const uint8_t* lc_ptr = require_input_ptr<uint8_t>(
            lc_arr, "lead_cards_u8", {static_cast<py::ssize_t>(-1)}
        );
        const py::ssize_t lc_len = lc_arr.shape(0);
        if (lc_len > 10) {
            throw py::value_error("lead_cards_u8 length exceeds maximum 10");
        }
        if (!is_free_lead && lead_size > 0 && lc_len < static_cast<py::ssize_t>(lead_size)) {
            throw py::value_error("lead_cards_u8 length is smaller than lead_size");
        }
        for (py::ssize_t k = 0; k < lc_len; ++k) {
            if (lc_ptr[k] >= CARD_DIM) {
                throw py::value_error("lead_cards_u8 contains card ID >= 54");
            }
            lead_cards[k] = lc_ptr[k];
        }
        has_lead_cards = (lc_len > 0);
    }

    std::vector<CompactHistoryEvent> events;
    if (!history_meta_Hx5_i32.is_none()) {
        if (!py::isinstance<py::array>(history_meta_Hx5_i32)) {
            throw py::value_error("history_meta_Hx5_i32 must be None or an int32 ndarray of shape (H, 5)");
        }
        py::array hm_arr = py::reinterpret_borrow<py::array>(history_meta_Hx5_i32);
        const int32_t* hm_ptr = require_input_ptr<int32_t>(
            hm_arr,
            "history_meta_Hx5_i32",
            {static_cast<py::ssize_t>(-1), static_cast<py::ssize_t>(5)}
        );
        const py::ssize_t h_cnt = hm_arr.shape(0);
        events.resize(static_cast<size_t>(h_cnt));

        const bool has_hcards = !history_cards_flat_u8.is_none();
        const bool has_hoffs = !history_card_offsets_i32.is_none();
        if (has_hcards != has_hoffs) {
            throw py::value_error(
                "history_cards_flat_u8 and history_card_offsets_i32 must both be None or both provided"
            );
        }

        const uint8_t* hc_ptr = nullptr;
        py::ssize_t hc_len = 0;
        const int32_t* ho_ptr = nullptr;
        py::array hc_arr;
        py::array ho_arr;
        if (has_hcards) {
            if (!py::isinstance<py::array>(history_cards_flat_u8) ||
                !py::isinstance<py::array>(history_card_offsets_i32)) {
                throw py::value_error(
                    "history_cards_flat_u8 and history_card_offsets_i32 must be ndarrays"
                );
            }
            hc_arr = py::reinterpret_borrow<py::array>(history_cards_flat_u8);
            ho_arr = py::reinterpret_borrow<py::array>(history_card_offsets_i32);
            hc_ptr = require_input_ptr<uint8_t>(
                hc_arr, "history_cards_flat_u8", {static_cast<py::ssize_t>(-1)}
            );
            hc_len = hc_arr.shape(0);
            ho_ptr = require_input_ptr<int32_t>(
                ho_arr, "history_card_offsets_i32", {h_cnt + 1}
            );
            if (ho_ptr[0] != 0) {
                throw py::value_error("history_card_offsets_i32[0] must be 0");
            }
        }

        for (py::ssize_t i = 0; i < h_cnt; ++i) {
            const int32_t* r = hm_ptr + static_cast<size_t>(i) * 5u;
            check_range(r[0], 0, 3, "history[abs_seat]");
            check_range(r[1], 0, ACTION_KIND_DIM - 1, "history[kind]");
            check_range(r[2], 0, RANK_DIM - 1, "history[rank]");
            check_range(r[3], 0, 10, "history[size]");
            check_range(r[4], 0, 1, "history[is_free_lead]");

            CompactHistoryEvent& ev = events[static_cast<size_t>(i)];
            ev.abs_seat = static_cast<uint8_t>(r[0]);
            ev.kind = static_cast<uint8_t>(r[1]);
            ev.rank = static_cast<uint8_t>(r[2]);
            ev.size = static_cast<uint8_t>(r[3]);
            ev.is_free_lead = static_cast<uint8_t>(r[4]);
            ev.n_cards = 0;
            if (has_hcards) {
                const int32_t st = ho_ptr[i];
                const int32_t en = ho_ptr[i + 1];
                if (en < st || static_cast<py::ssize_t>(en) > hc_len) {
                    throw py::value_error("history_card_offsets_i32 out of bounds for history_cards_flat_u8");
                }
                const int32_t span = en - st;
                if (span > 10) {
                    throw py::value_error("history event card count exceeds maximum 10");
                }
                ev.n_cards = static_cast<uint8_t>(span);
                for (int32_t k = 0; k < span; ++k) {
                    const uint8_t c = hc_ptr[st + k];
                    if (c >= CARD_DIM) {
                        throw py::value_error("history_cards_flat_u8 contains card ID >= 54");
                    }
                    ev.cards[k] = c;
                }
            }
        }
    } else if (!history_cards_flat_u8.is_none() || !history_card_offsets_i32.is_none()) {
        throw py::value_error(
            "history_cards_flat_u8 / history_card_offsets_i32 cannot be provided when history_meta_Hx5_i32 is None"
        );
    }

    const uint8_t* ameta_ptr = require_input_ptr<uint8_t>(
        actions_meta_Nx3_u8,
        "actions_meta_Nx3_u8",
        {static_cast<py::ssize_t>(-1), static_cast<py::ssize_t>(3)}
    );
    const py::ssize_t n_act = actions_meta_Nx3_u8.shape(0);

    const uint8_t* acards_ptr = require_input_ptr<uint8_t>(
        actions_cards_flat_u8, "actions_cards_flat_u8", {static_cast<py::ssize_t>(-1)}
    );
    const py::ssize_t m_cards = actions_cards_flat_u8.shape(0);

    const int32_t* aoff_ptr = require_input_ptr<int32_t>(
        actions_card_offsets_i32, "actions_card_offsets_i32", {n_act + 1}
    );
    if (aoff_ptr[0] != 0) {
        throw py::value_error("actions_card_offsets_i32[0] must be 0");
    }

    std::vector<CompactAction> actions(static_cast<size_t>(n_act));
    for (py::ssize_t i = 0; i < n_act; ++i) {
        const size_t mb = static_cast<size_t>(i) * 3u;
        const uint8_t kind = ameta_ptr[mb + 0];
        const uint8_t rank = ameta_ptr[mb + 1];
        const uint8_t n_cards = ameta_ptr[mb + 2];
        if (kind >= ACTION_KIND_DIM) {
            throw py::value_error("actions_meta_Nx3_u8 kind out of range [0, 10]");
        }
        if (rank >= RANK_DIM) {
            throw py::value_error("actions_meta_Nx3_u8 rank out of range [0, 15]");
        }
        if (n_cards > 10) {
            throw py::value_error("actions_meta_Nx3_u8 n_cards exceeds maximum 10");
        }
        const int32_t st = aoff_ptr[i];
        const int32_t en = aoff_ptr[i + 1];
        if (en < st || static_cast<py::ssize_t>(en) > m_cards) {
            throw py::value_error("actions_card_offsets_i32 out of bounds for actions_cards_flat_u8");
        }
        if (en - st != static_cast<int32_t>(n_cards)) {
            throw py::value_error("actions_card_offsets_i32 span does not match actions_meta n_cards");
        }
        CompactAction& a = actions[static_cast<size_t>(i)];
        a.kind = kind;
        a.rank = rank;
        a.n_cards = n_cards;
        for (uint8_t k = 0; k < n_cards; ++k) {
            const uint8_t c = acards_ptr[st + k];
            if (c >= CARD_DIM) {
                throw py::value_error("actions_cards_flat_u8 contains card ID >= 54");
            }
            a.cards[k] = c;
        }
    }

    FableDanScratch scratch;
    {
        py::gil_scoped_release release;
        encode_fabledan_raw(
            static_cast<uint8_t>(viewer),
            static_cast<uint8_t>(lvl_idx),
            my_hand,
            left_abs,
            is_free_lead,
            static_cast<uint8_t>(lead_kind),
            static_cast<uint8_t>(lead_rank),
            static_cast<uint8_t>(lead_size),
            has_lead_cards ? lead_cards : nullptr,
            events.empty() ? nullptr : events.data(),
            static_cast<int>(events.size()),
            actions.empty() ? nullptr : actions.data(),
            static_cast<int>(actions.size()),
            deduplicate,
            scratch
        );
    }
    return pack_fabledan_scratch(std::move(scratch));
}

// ---------------------------------------------------------------------------
// Offline BC CSR Game Extractor Binding (Schema v3 + step_hist_len uint16)
// ---------------------------------------------------------------------------

py::dict py_extract_bc_game(
    int lvl_idx,
    const py::array& initial_hands_4x27_u8,
    const py::array& reward_norm_4_f32,
    int kept_seat_mask,
    int domain_id,
    const py::array& actions_Tx16_u8
) {
    check_range(lvl_idx, 0, NUM_LEVELS - 1, "lvl_idx");
    check_range(kept_seat_mask, 0, 15, "kept_seat_mask");
    check_range(domain_id, 0, 255, "domain_id");

    const uint8_t* init_ptr = require_input_ptr<uint8_t>(
        initial_hands_4x27_u8,
        "initial_hands_4x27_u8",
        {static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(27)}
    );
    const float* rew_ptr = require_input_ptr<float>(
        reward_norm_4_f32,
        "reward_norm_4_f32",
        {static_cast<py::ssize_t>(4)}
    );
    const uint8_t* acts_ptr = require_input_ptr<uint8_t>(
        actions_Tx16_u8,
        "actions_Tx16_u8",
        {static_cast<py::ssize_t>(-1), static_cast<py::ssize_t>(16)}
    );

    uint8_t init_hands[4][27]{};
    for (int s = 0; s < 4; ++s) {
        for (int k = 0; k < 27; ++k) {
            const uint8_t c = init_ptr[static_cast<size_t>(s) * 27u + static_cast<size_t>(k)];
            if (c >= CARD_DIM) {
                throw py::value_error("initial_hands_4x27_u8 contains card ID >= 54");
            }
            init_hands[s][k] = c;
        }
    }

    float rew[4]{rew_ptr[0], rew_ptr[1], rew_ptr[2], rew_ptr[3]};

    const py::ssize_t num_acts = actions_Tx16_u8.shape(0);
    std::vector<BCActionInput> bc_acts(static_cast<size_t>(num_acts));
    for (py::ssize_t i = 0; i < num_acts; ++i) {
        const uint8_t* row = acts_ptr + static_cast<size_t>(i) * 16u;
        BCActionInput& a = bc_acts[static_cast<size_t>(i)];
        if (row[0] > 3) {
            throw py::value_error("actions_Tx16_u8[player] out of range [0, 3]");
        }
        if (row[1] > 1) {
            throw py::value_error("actions_Tx16_u8[free_lead_before] must be 0 or 1");
        }
        if (row[2] > 1) {
            throw py::value_error("actions_Tx16_u8[is_pass] must be 0 or 1");
        }
        if (row[3] >= ACTION_KIND_DIM) {
            throw py::value_error("actions_Tx16_u8[kind] out of range [0, 10]");
        }
        if (row[4] >= RANK_DIM) {
            throw py::value_error("actions_Tx16_u8[rank] out of range [0, 15]");
        }
        if (row[5] > 10) {
            throw py::value_error("actions_Tx16_u8[n_cards] exceeds maximum 10");
        }
        a.player = row[0];
        a.free_lead_before = row[1];
        a.is_pass = row[2];
        a.kind = row[3];
        a.rank = row[4];
        a.n_cards = row[5];
        for (uint8_t k = 0; k < a.n_cards; ++k) {
            const uint8_t c = row[6 + k];
            if (c >= CARD_DIM) {
                throw py::value_error("actions_Tx16_u8 card ID >= 54");
            }
            a.cards[k] = c;
        }
    }

    BCGameResult res;
    {
        py::gil_scoped_release release;
        res = extract_bc_game(
            static_cast<uint8_t>(lvl_idx),
            init_hands,
            rew,
            static_cast<uint8_t>(kept_seat_mask),
            static_cast<uint8_t>(domain_id),
            bc_acts.empty() ? nullptr : bc_acts.data(),
            static_cast<int>(bc_acts.size())
        );
    }

    py::dict out;
    out["turns_seen"] = static_cast<int>(res.turns_seen);
    out["num_steps"] = static_cast<int>(res.num_steps);
    out["canonical_miss_count"] = static_cast<int>(res.canonical_miss_count);
    if (res.num_steps == 0) {
        out["arrays"] = py::none();
        return out;
    }

    const py::ssize_t t_steps = static_cast<py::ssize_t>(res.num_steps);
    const py::ssize_t total_a = static_cast<py::ssize_t>(
        res.flat_actions.size() / static_cast<size_t>(ACTION_DIM)
    );
    py::dict arrs;
    arrs["state_feats"] = vector_to_numpy_zero_copy<float>(
        std::move(res.state_feats),
        {t_steps, static_cast<py::ssize_t>(STATE_DIM)}
    );
    arrs["history"] = vector_to_numpy_zero_copy<float>(
        std::move(res.history),
        {t_steps, static_cast<py::ssize_t>(HISTORY_LEN), static_cast<py::ssize_t>(HISTORY_DIM)}
    );
    arrs["flat_actions"] = vector_to_numpy_zero_copy<float>(
        std::move(res.flat_actions),
        {total_a, static_cast<py::ssize_t>(ACTION_DIM)}
    );
    arrs["lengths"] = vector_to_numpy_zero_copy<int64_t>(
        std::move(res.lengths),
        {t_steps}
    );
    arrs["target_local_idx"] = vector_to_numpy_zero_copy<int64_t>(
        std::move(res.target_local_idx),
        {t_steps}
    );
    arrs["returns"] = vector_to_numpy_zero_copy<float>(
        std::move(res.returns),
        {t_steps}
    );
    arrs["belief_dist"] = vector_to_numpy_zero_copy<float>(
        std::move(res.belief_dist),
        {t_steps, static_cast<py::ssize_t>(BELIEF_SEATS), static_cast<py::ssize_t>(BELIEF_CATS)}
    );
    arrs["belief_mask"] = vector_to_numpy_zero_copy<uint8_t>(
        std::move(res.belief_mask),
        {t_steps, static_cast<py::ssize_t>(BELIEF_CATS)}
    );
    arrs["belief_bombs"] = vector_to_numpy_zero_copy<uint8_t>(
        std::move(res.belief_bombs),
        {t_steps, static_cast<py::ssize_t>(BELIEF_BOMB_DIM)}
    );
    arrs["decision_mask"] = vector_to_numpy_zero_copy<uint8_t>(
        std::move(res.decision_mask),
        {t_steps}
    );
    arrs["is_pass_target"] = vector_to_numpy_zero_copy<uint8_t>(
        std::move(res.is_pass_target),
        {t_steps}
    );
    arrs["is_free_lead"] = vector_to_numpy_zero_copy<uint8_t>(
        std::move(res.is_free_lead),
        {t_steps}
    );
    arrs["step_hist_len"] = vector_to_numpy_zero_copy<uint16_t>(
        std::move(res.step_hist_len),
        {t_steps}
    );
    arrs["domain_id"] = vector_to_numpy_zero_copy<uint8_t>(
        std::move(res.domain_id),
        {t_steps}
    );
    out["arrays"] = std::move(arrs);
    return out;
}

// ---------------------------------------------------------------------------
// EpisodeSpec & VectorizedEnvPool (BatchedEnvPool) Helpers
// ---------------------------------------------------------------------------

void set_spec_seat_slot_id(EpisodeSpec& sp, const py::object& obj) {
    py::sequence seq = py::cast<py::sequence>(obj);
    if (py::len(seq) != 4) {
        throw py::value_error("seat_slot_id must be a sequence of length 4");
    }
    for (int s = 0; s < 4; ++s) {
        const int v = seq[s].cast<int>();
        check_range(v, 0, NUM_MODEL_SLOTS - 1, "seat_slot_id[s]");
        sp.seat_slot_id[s] = static_cast<uint8_t>(v);
    }
}

void set_spec_seat_temp(EpisodeSpec& sp, const py::object& obj) {
    py::sequence seq = py::cast<py::sequence>(obj);
    if (py::len(seq) != 4) {
        throw py::value_error("seat_temp must be a sequence of length 4");
    }
    for (int s = 0; s < 4; ++s) {
        const float v = seq[s].cast<float>();
        if (!std::isfinite(v) || v < 0.0f) {
            throw py::value_error("seat_temp[s] must be finite and >= 0.0");
        }
        sp.seat_temp[s] = v;
    }
}

void set_spec_dealt_hands(EpisodeSpec& sp, const py::object& obj) {
    if (obj.is_none()) {
        sp.has_explicit_hands = false;
        std::memset(sp.dealt_hands, 0, sizeof(sp.dealt_hands));
        return;
    }
    if (!py::isinstance<py::array>(obj)) {
        throw py::value_error("dealt_hands must be None or a uint8 ndarray of shape (4, 27)");
    }
    py::array arr = py::reinterpret_borrow<py::array>(obj);
    const uint8_t* ptr = require_input_ptr<uint8_t>(
        arr,
        "dealt_hands",
        {static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(27)}
    );
    std::memcpy(sp.dealt_hands, ptr, sizeof(sp.dealt_hands));
    sp.has_explicit_hands = true;
}

EpisodeSpec episode_spec_from_py(const py::handle& obj) {
    if (py::isinstance<EpisodeSpec>(obj)) {
        return obj.cast<EpisodeSpec>();
    }
    if (!py::isinstance<py::dict>(obj)) {
        throw py::type_error("Each episode spec must be an EpisodeSpec instance or a dict");
    }
    py::dict d = py::reinterpret_borrow<py::dict>(obj);
    EpisodeSpec sp{};
    if (d.contains("episode_id")) {
        sp.episode_id = d["episode_id"].cast<int64_t>();
    }
    if (d.contains("seed")) {
        sp.seed = d["seed"].cast<uint64_t>();
    }
    if (d.contains("level_opt")) {
        const int v = d["level_opt"].cast<int>();
        check_range(v, -1, NUM_LEVELS - 1, "level_opt");
        sp.level_opt = static_cast<int8_t>(v);
    }
    if (d.contains("fp_opt")) {
        const int v = d["fp_opt"].cast<int>();
        check_range(v, -1, 3, "fp_opt");
        sp.fp_opt = static_cast<int8_t>(v);
    }
    if (d.contains("seat_shift")) {
        const int v = d["seat_shift"].cast<int>();
        check_range(v, 0, 3, "seat_shift");
        sp.seat_shift = static_cast<uint8_t>(v);
    }
    if (d.contains("partner_mode")) {
        const int v = d["partner_mode"].cast<int>();
        check_range(v, 0, PARTNER_MODE_DIM - 1, "partner_mode");
        sp.partner_mode = static_cast<uint8_t>(v);
    }
    if (d.contains("regime_id")) {
        const int v = d["regime_id"].cast<int>();
        check_range(v, 0, 255, "regime_id");
        sp.regime_id = static_cast<uint8_t>(v);
    }
    if (d.contains("opponent_bucket")) {
        const int v = d["opponent_bucket"].cast<int>();
        check_range(v, 0, NUM_OPPONENT_BUCKETS - 1, "opponent_bucket");
        sp.opponent_bucket = static_cast<uint8_t>(v);
    }
    if (d.contains("is_vaccine")) {
        const int v = d["is_vaccine"].cast<int>();
        check_range(v, 0, 1, "is_vaccine");
        sp.is_vaccine = static_cast<uint8_t>(v);
    }
    if (d.contains("record_seat_mask")) {
        const int v = d["record_seat_mask"].cast<int>();
        check_range(v, 0, 15, "record_seat_mask");
        sp.record_seat_mask = static_cast<uint8_t>(v);
    }
    if (d.contains("team_shared_mask")) {
        const int v = d["team_shared_mask"].cast<int>();
        check_range(v, 0, 3, "team_shared_mask");
        sp.team_shared_mask = static_cast<uint8_t>(v);
    }
    if (d.contains("pfsp_entry_idx")) {
        sp.pfsp_entry_idx = d["pfsp_entry_idx"].cast<int32_t>();
    }
    if (d.contains("seat_slot_id")) {
        set_spec_seat_slot_id(sp, d["seat_slot_id"]);
    }
    if (d.contains("seat_temp")) {
        set_spec_seat_temp(sp, d["seat_temp"]);
    }
    if (d.contains("dealt_hands")) {
        set_spec_dealt_hands(sp, d["dealt_hands"]);
    } else if (d.contains("dealt_hands_4x27_u8")) {
        set_spec_dealt_hands(sp, d["dealt_hands_4x27_u8"]);
    }
    if (d.contains("has_explicit_hands")) {
        sp.has_explicit_hands = d["has_explicit_hands"].cast<bool>();
    }
    return sp;
}

const int32_t* extract_i32_1d_input(
    const py::array& arr,
    const char* name,
    std::vector<int32_t>& converted_tmp
) {
    if ((arr.flags() & py::array::c_style) == 0) {
        throw py::value_error(std::string(name) + " must be C-contiguous (c_style)");
    }
    if (arr.ndim() != 1) {
        throw py::value_error(std::string(name) + " must have ndim=1, got ndim=" + std::to_string(arr.ndim()));
    }
    const py::ssize_t n = arr.shape(0);
    if (arr.dtype().equal(py::dtype::of<int32_t>())) {
        return static_cast<const int32_t*>(arr.data());
    }
    if (arr.dtype().equal(py::dtype::of<int64_t>())) {
        const int64_t* src = static_cast<const int64_t*>(arr.data());
        converted_tmp.resize(static_cast<size_t>(n));
        for (py::ssize_t i = 0; i < n; ++i) {
            if (src[i] < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
                src[i] > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
                throw py::value_error(std::string(name) + " int64 element overflows int32");
            }
            converted_tmp[static_cast<size_t>(i)] = static_cast<int32_t>(src[i]);
        }
        return converted_tmp.data();
    }
    throw py::value_error(
        std::string(name) + " must have dtype int32 or int64, got " +
        std::string(py::str(arr.dtype()))
    );
}

py::dict episode_summary_to_py(const EpisodeSummary& s) {
    py::dict d;
    d["episode_id"] = s.episode_id;
    d["seed"] = s.seed;
    d["level_idx"] = static_cast<int>(s.level_idx);
    d["first_player"] = static_cast<int>(s.first_player);
    d["seat_shift"] = static_cast<int>(s.seat_shift);
    d["partner_mode"] = static_cast<int>(s.partner_mode);
    d["regime_id"] = static_cast<int>(s.regime_id);
    d["opponent_bucket"] = static_cast<int>(s.opponent_bucket);
    d["is_vaccine"] = static_cast<bool>(s.is_vaccine != 0);
    d["record_seat_mask"] = static_cast<int>(s.record_seat_mask);
    d["team_shared_mask"] = static_cast<int>(s.team_shared_mask);
    d["pfsp_entry_idx"] = static_cast<int>(s.pfsp_entry_idx);
    d["steps"] = static_cast<int>(s.steps);
    d["recorded_trajs"] = static_cast<int>(s.recorded_trajs);
    d["recorded_steps"] = static_cast<int>(s.recorded_steps);
    d["decision_steps"] = static_cast<int>(s.decision_steps);
    d["n1_short_circuits"] = static_cast<int>(s.n1_short_circuits);
    d["finish_order"] = py::make_tuple(
        static_cast<int>(s.finish_order[0]),
        static_cast<int>(s.finish_order[1]),
        static_cast<int>(s.finish_order[2]),
        static_cast<int>(s.finish_order[3])
    );
    d["ranks_by_seat"] = py::make_tuple(
        static_cast<int>(s.ranks_by_seat[0]),
        static_cast<int>(s.ranks_by_seat[1]),
        static_cast<int>(s.ranks_by_seat[2]),
        static_cast<int>(s.ranks_by_seat[3])
    );
    d["winner_team"] = static_cast<int>(s.winner_team);
    d["rank_inc"] = static_cast<int>(s.rank_inc);
    d["bean_mult"] = py::make_tuple(
        static_cast<int>(s.bean_mult[0]),
        static_cast<int>(s.bean_mult[1]),
        static_cast<int>(s.bean_mult[2]),
        static_cast<int>(s.bean_mult[3])
    );
    d["reward_norm"] = py::make_tuple(
        static_cast<float>(s.reward_norm[0]),
        static_cast<float>(s.reward_norm[1]),
        static_cast<float>(s.reward_norm[2]),
        static_cast<float>(s.reward_norm[3])
    );
    return d;
}

PollResult pool_poll_next_bucket(
    VectorizedEnvPool& self,
    py::array v5_state,
    py::array v5_hist,
    py::array v5_actions,
    py::array v5_offsets,
    py::array fable_tokens,
    py::array fable_lens,
    py::array fable_feats,
    py::array fable_offsets,
    const py::object& fable_sem_keys,
    int min_batch,
    int max_wait_us,
    const py::object& v5_partner_state,
    const py::object& v5_partner_belief,
    const py::object& v5_action_synergy
) {
    float* v5_state_ptr = require_output_ptr<float>(
        v5_state, "v5_state", {static_cast<py::ssize_t>(-1), static_cast<py::ssize_t>(STATE_DIM)}
    );
    const py::ssize_t v5_max_b = v5_state.shape(0);

    float* v5_hist_ptr = require_output_ptr<float>(
        v5_hist,
        "v5_hist",
        {v5_max_b, static_cast<py::ssize_t>(HISTORY_LEN), static_cast<py::ssize_t>(HISTORY_DIM)}
    );
    float* v5_actions_ptr = require_output_ptr<float>(
        v5_actions, "v5_actions", {static_cast<py::ssize_t>(-1), static_cast<py::ssize_t>(ACTION_DIM)}
    );
    const py::ssize_t v5_max_a = v5_actions.shape(0);

    int64_t* v5_offsets_ptr = require_output_ptr<int64_t>(
        v5_offsets, "v5_offsets", {static_cast<py::ssize_t>(-1)}
    );
    if (v5_offsets.shape(0) < v5_max_b + 1) {
        throw py::value_error(
            "v5_offsets length must be >= v5_state.shape[0] + 1 (" +
            std::to_string(v5_max_b + 1) + "), got " + std::to_string(v5_offsets.shape(0))
        );
    }

    int32_t* fable_tokens_ptr = require_output_ptr<int32_t>(
        fable_tokens,
        "fable_tokens",
        {static_cast<py::ssize_t>(-1), static_cast<py::ssize_t>(FABLE_MAX_SEQ)}
    );
    const py::ssize_t fable_max_b = fable_tokens.shape(0);

    int32_t* fable_lens_ptr = require_output_ptr<int32_t>(
        fable_lens, "fable_lens", {fable_max_b}
    );
    float* fable_feats_ptr = require_output_ptr<float>(
        fable_feats,
        "fable_feats",
        {static_cast<py::ssize_t>(-1), static_cast<py::ssize_t>(FABLE_FEAT_DIM)}
    );
    const py::ssize_t fable_max_u = fable_feats.shape(0);

    int64_t* fable_offsets_ptr = require_output_ptr<int64_t>(
        fable_offsets, "fable_offsets", {static_cast<py::ssize_t>(-1)}
    );
    if (fable_offsets.shape(0) < fable_max_b + 1) {
        throw py::value_error(
            "fable_offsets length must be >= fable_tokens.shape[0] + 1 (" +
            std::to_string(fable_max_b + 1) + "), got " + std::to_string(fable_offsets.shape(0))
        );
    }

    int32_t* fable_sem_keys_ptr = nullptr;
    py::array fable_sem_keys_arr;
    if (!fable_sem_keys.is_none()) {
        if (!py::isinstance<py::array>(fable_sem_keys)) {
            throw py::value_error("fable_sem_keys must be None or a 1-D int32 ndarray");
        }
        fable_sem_keys_arr = py::reinterpret_borrow<py::array>(fable_sem_keys);
        fable_sem_keys_ptr = require_output_ptr<int32_t>(
            fable_sem_keys_arr, "fable_sem_keys", {static_cast<py::ssize_t>(-1)}
        );
        if (fable_sem_keys_arr.shape(0) < fable_max_u) {
            throw py::value_error(
                "fable_sem_keys length must be >= fable_feats.shape[0] (" +
                std::to_string(fable_max_u) + "), got " +
                std::to_string(fable_sem_keys_arr.shape(0))
            );
        }
    }

    constexpr py::ssize_t kMaxI32 = static_cast<py::ssize_t>(std::numeric_limits<int32_t>::max());
    if (v5_max_b > kMaxI32 || v5_max_a > kMaxI32 || fable_max_b > kMaxI32 || fable_max_u > kMaxI32) {
        throw py::value_error("Buffer dimension exceeds int32 maximum");
    }

    float* v5_ps_ptr = nullptr;
    py::array v5_ps_arr;
    if (!v5_partner_state.is_none()) {
        if (!py::isinstance<py::array>(v5_partner_state)) {
            throw py::value_error("v5_partner_state must be None or a 2-D float32 ndarray");
        }
        v5_ps_arr = py::reinterpret_borrow<py::array>(v5_partner_state);
        v5_ps_ptr = require_output_ptr<float>(
            v5_ps_arr, "v5_partner_state", {v5_max_b, static_cast<py::ssize_t>(PARTNER_STATE_DIM)}
        );
    }
    float* v5_pb_ptr = nullptr;
    py::array v5_pb_arr;
    if (!v5_partner_belief.is_none()) {
        if (!py::isinstance<py::array>(v5_partner_belief)) {
            throw py::value_error("v5_partner_belief must be None or a 2-D float32 ndarray");
        }
        v5_pb_arr = py::reinterpret_borrow<py::array>(v5_partner_belief);
        v5_pb_ptr = require_output_ptr<float>(
            v5_pb_arr, "v5_partner_belief", {v5_max_b, static_cast<py::ssize_t>(PARTNER_BELIEF_GT_DIM)}
        );
    }
    float* v5_syn_ptr = nullptr;
    py::array v5_syn_arr;
    if (!v5_action_synergy.is_none()) {
        if (!py::isinstance<py::array>(v5_action_synergy)) {
            throw py::value_error("v5_action_synergy must be None or a 2-D float32 ndarray");
        }
        v5_syn_arr = py::reinterpret_borrow<py::array>(v5_action_synergy);
        v5_syn_ptr = require_output_ptr<float>(
            v5_syn_arr, "v5_action_synergy", {v5_max_a, static_cast<py::ssize_t>(PARTNER_SYNERGY_DIM)}
        );
    }

    PollOutputBuffers out{};
    out.v5_state = v5_state_ptr;
    out.v5_hist = v5_hist_ptr;
    out.v5_actions = v5_actions_ptr;
    out.v5_offsets = v5_offsets_ptr;
    out.v5_partner_state = v5_ps_ptr;
    out.v5_partner_belief = v5_pb_ptr;
    out.v5_action_synergy = v5_syn_ptr;
    out.v5_max_batch = static_cast<int32_t>(v5_max_b);
    out.v5_max_actions = static_cast<int32_t>(v5_max_a);

    out.fable_tokens = fable_tokens_ptr;
    out.fable_lens = fable_lens_ptr;
    out.fable_feats = fable_feats_ptr;
    out.fable_offsets = fable_offsets_ptr;
    out.fable_sem_keys = fable_sem_keys_ptr;
    out.fable_max_batch = static_cast<int32_t>(fable_max_b);
    out.fable_max_unique = static_cast<int32_t>(fable_max_u);

    py::gil_scoped_release release;
    return self.poll_next_bucket(out, min_batch, max_wait_us);
}

void pool_submit_actions(
    VectorizedEnvPool& self,
    const py::array& env_ids,
    const py::array& chosen_indices,
    const py::object& logps
) {
    std::vector<int32_t> env_ids_tmp;
    std::vector<int32_t> chosen_tmp;
    const int32_t* eids_ptr = extract_i32_1d_input(env_ids, "env_ids", env_ids_tmp);
    const int32_t* chosen_ptr = extract_i32_1d_input(chosen_indices, "chosen_indices", chosen_tmp);

    const py::ssize_t count = env_ids.shape(0);
    if (chosen_indices.shape(0) != count) {
        throw py::value_error(
            "chosen_indices length (" + std::to_string(chosen_indices.shape(0)) +
            ") must match env_ids length (" + std::to_string(count) + ")"
        );
    }

    const float* logps_ptr = nullptr;
    py::array logps_arr;
    if (!logps.is_none()) {
        if (!py::isinstance<py::array>(logps)) {
            throw py::value_error("logps must be None or a 1-D float32 ndarray");
        }
        logps_arr = py::reinterpret_borrow<py::array>(logps);
        logps_ptr = require_input_ptr<float>(logps_arr, "logps", {count});
    }

    if (count > static_cast<py::ssize_t>(std::numeric_limits<int>::max())) {
        throw py::value_error("submit_actions count exceeds int maximum");
    }

    py::gil_scoped_release release;
    self.submit_actions(eids_ptr, chosen_ptr, logps_ptr, static_cast<int>(count));
}

py::tuple pool_drain_completed_rollout(VectorizedEnvPool& self) {
    RolloutData data;
    {
        py::gil_scoped_release release;
        data = self.drain_completed_rollout();
    }

    py::list summaries;
    for (const EpisodeSummary& s : data.summaries) {
        summaries.append(episode_summary_to_py(s));
    }

    const py::ssize_t total_t = static_cast<py::ssize_t>(data.num_steps());
    if (total_t == 0) {
        return py::make_tuple(py::none(), std::move(summaries));
    }

    const py::ssize_t total_a = static_cast<py::ssize_t>(data.total_action_tokens());
    py::dict packed;
    packed["flat_actions"] = vector_to_numpy_zero_copy<float>(
        std::move(data.flat_actions),
        {total_a, static_cast<py::ssize_t>(ACTION_DIM)}
    );
    packed["lengths"] = vector_to_numpy_zero_copy<int64_t>(
        std::move(data.lengths),
        {total_t}
    );
    packed["state_feats"] = vector_to_numpy_zero_copy<float>(
        std::move(data.state_feats),
        {total_t, static_cast<py::ssize_t>(STATE_DIM)}
    );
    packed["history"] = vector_to_numpy_zero_copy<float>(
        std::move(data.history),
        {total_t, static_cast<py::ssize_t>(HISTORY_LEN), static_cast<py::ssize_t>(HISTORY_DIM)}
    );
    packed["full_state"] = vector_to_numpy_zero_copy<float>(
        std::move(data.full_state),
        {total_t, static_cast<py::ssize_t>(FULL_STATE_DIM)}
    );
    packed["partner_mode"] = vector_to_numpy_zero_copy<int64_t>(
        std::move(data.partner_mode),
        {total_t}
    );
    packed["regime_id"] = vector_to_numpy_zero_copy<int64_t>(
        std::move(data.regime_id),
        {total_t}
    );
    packed["opponent_bucket"] = vector_to_numpy_zero_copy<int64_t>(
        std::move(data.opponent_bucket),
        {total_t}
    );
    packed["episode_id"] = vector_to_numpy_zero_copy<int64_t>(
        std::move(data.episode_id),
        {total_t}
    );
    packed["seat_id"] = vector_to_numpy_zero_copy<int64_t>(
        std::move(data.seat_id),
        {total_t}
    );
    packed["chosen_local_idx"] = vector_to_numpy_zero_copy<int64_t>(
        std::move(data.chosen_local_idx),
        {total_t}
    );
    packed["old_logp"] = vector_to_numpy_zero_copy<float>(
        std::move(data.old_logp),
        {total_t}
    );
    packed["reward"] = vector_to_numpy_zero_copy<float>(
        std::move(data.reward),
        {total_t}
    );
    packed["done"] = vector_u8_to_bool_numpy_zero_copy(
        std::move(data.done),
        {total_t}
    );
    packed["belief_dist"] = vector_to_numpy_zero_copy<float>(
        std::move(data.belief_dist),
        {total_t, static_cast<py::ssize_t>(BELIEF_SEATS), static_cast<py::ssize_t>(BELIEF_CATS)}
    );
    packed["belief_mask"] = vector_to_numpy_zero_copy<float>(
        std::move(data.belief_mask),
        {total_t, static_cast<py::ssize_t>(BELIEF_CATS)}
    );
    packed["belief_bombs"] = vector_to_numpy_zero_copy<float>(
        std::move(data.belief_bombs),
        {total_t, static_cast<py::ssize_t>(BELIEF_BOMB_DIM)}
    );
    packed["step_idx"] = vector_to_numpy_zero_copy<int32_t>(
        std::move(data.step_idx),
        {total_t}
    );
    if (!data.partner_state.empty()) {
        packed["partner_state"] = vector_to_numpy_zero_copy<float>(
            std::move(data.partner_state),
            {total_t, static_cast<py::ssize_t>(PARTNER_STATE_DIM)}
        );
        packed["partner_belief_gt"] = vector_to_numpy_zero_copy<float>(
            std::move(data.partner_belief_gt),
            {total_t, static_cast<py::ssize_t>(PARTNER_BELIEF_GT_DIM)}
        );
        packed["action_synergy"] = vector_to_numpy_zero_copy<float>(
            std::move(data.action_synergy),
            {total_a, static_cast<py::ssize_t>(PARTNER_SYNERGY_DIM)}
        );
    }
    return py::make_tuple(std::move(packed), std::move(summaries));
}

py::dict pool_get_stats(const VectorizedEnvPool& self) {
    const PoolStats st = self.get_stats();
    py::dict d;
    d["total_episodes_completed"] = st.total_episodes_completed;
    d["total_steps_executed"] = st.total_steps_executed;
    d["total_n1_short_circuits"] = st.total_n1_short_circuits;
    d["total_infer_requests"] = st.total_infer_requests;
    d["total_fabledan_requests"] = st.total_fabledan_requests;
    d["total_overflow_signals"] = st.total_overflow_signals;
    d["active_envs"] = static_cast<int>(st.active_envs);
    d["pending_episodes"] = static_cast<int>(st.pending_episodes);
    d["in_flight_envs"] = static_cast<int>(st.in_flight_envs);
    d["waiting_gpu_envs"] = static_cast<int>(st.waiting_gpu_envs);
    return d;
}

}  // namespace

PYBIND11_MODULE(_danks_v5_cpp, m) {
    m.doc() = "DanKS v5.0 (Schema v3) C++20 native move generator, FastTable, CRN world redeal, and zero-heap encoders";

    m.attr("SCHEMA_VERSION") = danks_v5::SCHEMA_VERSION;
    m.attr("SCHEMA_SHA256") = danks_v5::SCHEMA_SHA256;
    m.attr("SHARED_SCHEMA_VERSION") = danks_v5::SHARED_SCHEMA_VERSION;
    m.attr("SHARED_SCHEMA_SHA256") = danks_v5::SHARED_SCHEMA_SHA256;
    m.attr("STATE_DIM") = danks_v5::STATE_DIM;
    m.attr("PARTNER_STATE_DIM") = danks_v5::PARTNER_STATE_DIM;
    m.attr("PARTNER_BELIEF_GT_DIM") = danks_v5::PARTNER_BELIEF_GT_DIM;
    m.attr("PARTNER_SYNERGY_DIM") = danks_v5::PARTNER_SYNERGY_DIM;
    m.attr("HISTORY_LEN") = danks_v5::HISTORY_LEN;
    m.attr("HISTORY_DIM") = danks_v5::HISTORY_DIM;
    m.attr("ACTION_DIM") = danks_v5::ACTION_DIM;
    m.attr("FULL_STATE_DIM") = danks_v5::FULL_STATE_DIM;
    m.attr("BELIEF_SEATS") = danks_v5::BELIEF_SEATS;
    m.attr("BELIEF_CATS") = danks_v5::BELIEF_CATS;
    m.attr("BELIEF_BOMB_DIM") = danks_v5::BELIEF_BOMB_DIM;
    m.attr("NUM_OPPONENT_BUCKETS") = danks_v5::NUM_OPPONENT_BUCKETS;

    // EnvPool & FableDan constants
    m.attr("NUM_MODEL_SLOTS") = danks_v5::NUM_MODEL_SLOTS;
    m.attr("SLOT_V5_CURRENT") = static_cast<int>(danks_v5::SLOT_V5_CURRENT);
    m.attr("SLOT_V5_HCO_AVG") = static_cast<int>(danks_v5::SLOT_V5_HCO_AVG);
    m.attr("SLOT_V5_HCO_WINNER") = static_cast<int>(danks_v5::SLOT_V5_HCO_WINNER);
    m.attr("SLOT_PFSP_0") = static_cast<int>(danks_v5::SLOT_PFSP_0);
    m.attr("SLOT_PFSP_1") = static_cast<int>(danks_v5::SLOT_PFSP_1);
    m.attr("SLOT_PFSP_2") = static_cast<int>(danks_v5::SLOT_PFSP_2);
    m.attr("SLOT_PFSP_3") = static_cast<int>(danks_v5::SLOT_PFSP_3);
    m.attr("SLOT_FABLEDAN") = static_cast<int>(danks_v5::SLOT_FABLEDAN);
    m.attr("SLOT_V46_CHAMP") = static_cast<int>(danks_v5::SLOT_V46_CHAMP);
    m.attr("FABLE_VOCAB") = danks_v5::FABLE_VOCAB;
    m.attr("FABLE_MAX_SEQ") = danks_v5::FABLE_MAX_SEQ;
    m.attr("FABLE_FEAT_DIM") = danks_v5::FABLE_FEAT_DIM;

    m.def(
        "generate_canonical_actions",
        &py_generate_canonical_actions,
        py::arg("hand_54_u8"),
        py::arg("level_idx"),
        py::arg("is_free_lead"),
        py::arg("trick_kind"),
        py::arg("trick_rank"),
        py::arg("trick_size"),
        "Generate deduplicated, canonically ordered legal actions as (meta [N,3] u8, cards_flat [M] u8, card_offsets [N+1] i32)."
    );

    py::class_<FastTable>(m, "FastTable")
        .def(
            py::init([](int max_steps) {
                check_range(max_steps, 1, 65535, "max_steps");
                FastTable t;
                t.max_steps = static_cast<uint16_t>(max_steps);
                return t;
            }),
            py::arg("max_steps") = 512
        )
        .def("clone", &FastTable::clone, "Return an independent deep copy of this FastTable.")
        .def("__copy__", [](const FastTable& self) { return self.clone(); })
        .def("__deepcopy__", [](const FastTable& self, const py::dict&) { return self.clone(); })
        .def(
            "redeal_hidden_hands",
            [](FastTable& self, int my_seat, uint64_t seed) {
                check_range(my_seat, 0, 3, "my_seat");
                self.redeal_hidden_hands(static_cast<uint8_t>(my_seat), seed);
            },
            py::arg("my_seat"),
            py::arg("seed"),
            "In-place CRN multi-world redeal of the 3 hidden seats preserving my_seat hand, played cards, and hidden seat card counts."
        )
        .def(
            "sample_consistent_world",
            [](const FastTable& self, int my_seat, uint64_t seed) {
                check_range(my_seat, 0, 3, "my_seat");
                return self.sample_consistent_world(static_cast<uint8_t>(my_seat), seed);
            },
            py::arg("my_seat"),
            py::arg("seed"),
            "Return a cloned FastTable with hidden hands deterministically redealt consistent with my_seat's public/private observation."
        )
        .def(
            "redeal_two_enemies",
            [](FastTable& self, int my_seat, uint64_t seed) {
                check_range(my_seat, 0, 3, "my_seat");
                self.redeal_two_enemies(static_cast<uint8_t>(my_seat), seed);
            },
            py::arg("my_seat"),
            py::arg("seed"),
            "Shared-hand CRN redeal: preserves BOTH my_seat and partner hands exactly, reshuffling ONLY the 2 enemies."
        )
        .def(
            "sample_consistent_2enemy_world",
            [](const FastTable& self, int my_seat, uint64_t seed) {
                check_range(my_seat, 0, 3, "my_seat");
                return self.sample_consistent_2enemy_world(static_cast<uint8_t>(my_seat), seed);
            },
            py::arg("my_seat"),
            py::arg("seed"),
            "Return a cloned FastTable preserving my_seat and partner hands exactly while deterministically reshuffling ONLY the 2 enemies."
        )
        .def(
            "reset_from_hands",
            [](FastTable& self,
               int level_idx,
               int first_player,
               const py::array& dealt_hands_4x27_u8,
               int seat_shift) {
                check_range(level_idx, 0, NUM_LEVELS - 1, "level_idx");
                check_range(first_player, 0, 3, "first_player");
                check_range(seat_shift, 0, 3, "seat_shift");
                const uint8_t* dealt_ptr = require_input_ptr<uint8_t>(
                    dealt_hands_4x27_u8,
                    "dealt_hands_4x27_u8",
                    {static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(27)}
                );
                uint8_t dealt[4][27];
                std::memcpy(dealt, dealt_ptr, sizeof(dealt));
                self.reset_from_hands(
                    static_cast<uint8_t>(level_idx),
                    static_cast<uint8_t>(first_player),
                    dealt,
                    static_cast<uint8_t>(seat_shift)
                );
            },
            py::arg("level_idx"),
            py::arg("first_player"),
            py::arg("dealt_hands_4x27_u8"),
            py::arg("seat_shift") = 0
        )
        .def(
            "reset_seeded",
            [](FastTable& self, uint64_t seed, int lvl_opt, int fp_opt, int seat_shift) {
                check_range(lvl_opt, -1, NUM_LEVELS - 1, "lvl_opt");
                check_range(fp_opt, -1, 3, "fp_opt");
                check_range(seat_shift, 0, 3, "seat_shift");
                self.reset_seeded(
                    seed,
                    static_cast<int8_t>(lvl_opt),
                    static_cast<int8_t>(fp_opt),
                    static_cast<uint8_t>(seat_shift)
                );
            },
            py::arg("seed"),
            py::arg("lvl_opt") = -1,
            py::arg("fp_opt") = -1,
            py::arg("seat_shift") = 0
        )
        .def("step", &FastTable::step, py::arg("action_idx"))
        .def(
            "legal_actions_arrays",
            [](const FastTable& self) { return pack_action_list(self.legal_actions); }
        )
        .def(
            "hands_54",
            [](const FastTable& self) {
                py::array_t<uint8_t> out({static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(CARD_DIM)});
                uint8_t* ptr = out.mutable_data();
                for (int s = 0; s < 4; ++s) {
                    std::memcpy(ptr + static_cast<size_t>(s) * CARD_DIM, self.hands[s].cnt, CARD_DIM);
                }
                return out;
            }
        )
        .def(
            "played_by_seat",
            [](const FastTable& self) {
                py::array_t<uint8_t> out({static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(CARD_DIM)});
                uint8_t* ptr = out.mutable_data();
                for (int s = 0; s < 4; ++s) {
                    std::memcpy(ptr + static_cast<size_t>(s) * CARD_DIM, self.played_by_seat[s], CARD_DIM);
                }
                return out;
            }
        )
        .def(
            "encode_public_state_into",
            &table_encode_public_state_into,
            py::arg("seat"),
            py::arg("out_state"),
            py::arg("out_hist")
        )
        .def(
            "encode_actions_into",
            &table_encode_actions_into,
            py::arg("seat"),
            py::arg("out_actions")
        )
        .def(
            "encode_full_state_into",
            &table_encode_full_state_into,
            py::arg("seat"),
            py::arg("partner_mode"),
            py::arg("state_vec"),
            py::arg("out_full")
        )
        .def(
            "encode_shared_partner_into",
            &table_encode_shared_partner_into,
            py::arg("seat"),
            py::arg("out_partner_state") = py::none(),
            py::arg("out_partner_belief") = py::none(),
            py::arg("out_action_synergy") = py::none()
        )
        .def(
            "encode_belief_into",
            &table_encode_belief_into,
            py::arg("seat"),
            py::arg("out_dist_3x16"),
            py::arg("out_mask_16"),
            py::arg("out_bombs_15")
        )
        .def_property_readonly("done", [](const FastTable& self) { return self.done; })
        .def_property_readonly("current_seat", [](const FastTable& self) { return static_cast<int>(self.current_seat); })
        .def_property_readonly("step_count", [](const FastTable& self) { return static_cast<int>(self.step_count); })
        .def_property_readonly("max_steps", [](const FastTable& self) { return static_cast<int>(self.max_steps); })
        .def_property_readonly("level_idx", [](const FastTable& self) { return static_cast<int>(self.lvl_idx); })
        .def_property_readonly("first_player", [](const FastTable& self) { return static_cast<int>(self.first_player); })
        .def_property_readonly("seat_shift", [](const FastTable& self) { return static_cast<int>(self.seat_shift); })
        .def_property_readonly("num_legal_actions", [](const FastTable& self) { return self.legal_actions.size(); })
        .def_property_readonly("history_len", [](const FastTable& self) { return static_cast<int>(self.history_len); })
        .def_property_readonly("winner_team", [](const FastTable& self) { return static_cast<int>(self.winner_team); })
        .def_property_readonly("rank_inc", [](const FastTable& self) { return static_cast<int>(self.rank_inc); })
        .def_property_readonly("finish_order", [](const FastTable& self) {
            return py::make_tuple(
                static_cast<int>(self.finish_order[0]),
                static_cast<int>(self.finish_order[1]),
                static_cast<int>(self.finish_order[2]),
                static_cast<int>(self.finish_order[3])
            );
        })
        .def_property_readonly("ranks_by_seat", [](const FastTable& self) {
            return py::make_tuple(
                static_cast<int>(self.ranks_by_seat[0]),
                static_cast<int>(self.ranks_by_seat[1]),
                static_cast<int>(self.ranks_by_seat[2]),
                static_cast<int>(self.ranks_by_seat[3])
            );
        })
        .def_property_readonly("bean_mult", [](const FastTable& self) {
            return py::make_tuple(
                static_cast<int>(self.bean_mult[0]),
                static_cast<int>(self.bean_mult[1]),
                static_cast<int>(self.bean_mult[2]),
                static_cast<int>(self.bean_mult[3])
            );
        })
        .def_property_readonly("reward_norm", [](const FastTable& self) {
            return py::make_tuple(
                static_cast<float>(self.reward_norm[0]),
                static_cast<float>(self.reward_norm[1]),
                static_cast<float>(self.reward_norm[2]),
                static_cast<float>(self.reward_norm[3])
            );
        })
        .def_property_readonly("public_counts", [](const FastTable& self) {
            return py::make_tuple(
                static_cast<int>(self.hands[0].total),
                static_cast<int>(self.hands[1].total),
                static_cast<int>(self.hands[2].total),
                static_cast<int>(self.hands[3].total)
            );
        })
        .def_property_readonly("is_free_lead", [](const FastTable& self) { return self.trick.is_free_lead; })
        .def_property_readonly("trick_kind", [](const FastTable& self) { return static_cast<int>(self.trick.kind); })
        .def_property_readonly("trick_rank", [](const FastTable& self) { return static_cast<int>(self.trick.rank); })
        .def_property_readonly("trick_size", [](const FastTable& self) { return static_cast<int>(self.trick.size); })
        .def_property_readonly("trick_greater_pos", [](const FastTable& self) {
            return static_cast<int>(self.trick.greater_pos);
        });

    // Module-level FastTable wrappers
    m.def(
        "encode_public_state_into",
        &table_encode_public_state_into,
        py::arg("table"),
        py::arg("seat"),
        py::arg("out_state"),
        py::arg("out_hist")
    );
    m.def(
        "encode_actions_into",
        &table_encode_actions_into,
        py::arg("table"),
        py::arg("seat"),
        py::arg("out_actions")
    );
    m.def(
        "encode_full_state_into",
        &table_encode_full_state_into,
        py::arg("table"),
        py::arg("seat"),
        py::arg("partner_mode"),
        py::arg("state_vec"),
        py::arg("out_full")
    );
    m.def(
        "encode_belief_into",
        &table_encode_belief_into,
        py::arg("table"),
        py::arg("seat"),
        py::arg("out_dist_3x16"),
        py::arg("out_mask_16"),
        py::arg("out_bombs_15")
    );

    // Stateless raw Schema v3 encoders for real-game replay parity
    m.def(
        "encode_public_state_raw_into",
        &py_encode_public_state_raw_into,
        py::arg("my_seat"),
        py::arg("lvl_idx"),
        py::arg("my_hand_54_u8"),
        py::arg("public_counts_rel_4_i32"),
        py::arg("played_rel_4x54_u8"),
        py::arg("is_free_lead"),
        py::arg("trick_kind"),
        py::arg("trick_rank"),
        py::arg("trick_size"),
        py::arg("trick_cards_54_u8"),
        py::arg("last_player_rel"),
        py::arg("history_i32"),
        py::arg("out_state"),
        py::arg("out_hist"),
        py::arg("first_finisher_rel") = py::none()
    );
    m.def(
        "encode_actions_raw_into",
        &py_encode_actions_raw_into,
        py::arg("hand_54_u8"),
        py::arg("lvl_idx"),
        py::arg("actions_meta_Nx3_u8"),
        py::arg("cards_flat_u8"),
        py::arg("card_offsets_Np1_i32"),
        py::arg("public_counts_rel_4_i32"),
        py::arg("is_free_lead"),
        py::arg("trick_kind"),
        py::arg("out_actions"),
        py::arg("last_player_rel") = -1
    );
    m.def(
        "encode_full_state_raw_into",
        &py_encode_full_state_raw_into,
        py::arg("my_seat"),
        py::arg("lvl_idx"),
        py::arg("all_4_hands_cw_4x54_u8"),
        py::arg("partner_mode"),
        py::arg("state_vec"),
        py::arg("out_full")
    );
    m.def(
        "encode_belief_raw_into",
        &py_encode_belief_raw_into,
        py::arg("my_seat"),
        py::arg("lvl_idx"),
        py::arg("all_4_hands_cw_4x54_u8"),
        py::arg("out_dist_3x16"),
        py::arg("out_mask_16"),
        py::arg("out_bombs_15")
    );

    // FableDan C++20 encoders
    m.def(
        "encode_fabledan_table",
        &py_encode_fabledan_table,
        py::arg("table"),
        py::arg("seat"),
        "Encode FastTable decision for FableDan -> (tokens [512] i32, seq_len, unique_feats [U,80] f32, unique_to_canon [U] i32, canon_to_unique [N] i32, unique_sem_keys [U] i32)."
    );
    m.def(
        "encode_fabledan_raw",
        &py_encode_fabledan_raw,
        py::arg("viewer"),
        py::arg("lvl_idx"),
        py::arg("my_hand_54_u8"),
        py::arg("left_abs_4_i32"),
        py::arg("is_free_lead"),
        py::arg("lead_kind"),
        py::arg("lead_rank"),
        py::arg("lead_size"),
        py::arg("lead_cards_u8"),
        py::arg("history_meta_Hx5_i32"),
        py::arg("history_cards_flat_u8"),
        py::arg("history_card_offsets_i32"),
        py::arg("actions_meta_Nx3_u8"),
        py::arg("actions_cards_flat_u8"),
        py::arg("actions_card_offsets_i32"),
        py::arg("deduplicate") = true,
        "Stateless raw FableDan encoder returning (tokens [512] i32, seq_len, unique_feats [U,80] f32, unique_to_canon [U] i32, canon_to_unique [N] i32, unique_sem_keys [U] i32)."
    );

    // Offline BC CSR game extractor (Schema v3 + step_hist_len uint16)
    m.def(
        "extract_bc_game",
        &py_extract_bc_game,
        py::arg("lvl_idx"),
        py::arg("initial_hands_4x27_u8"),
        py::arg("reward_norm_4_f32"),
        py::arg("kept_seat_mask"),
        py::arg("domain_id"),
        py::arg("actions_Tx16_u8"),
        "Replay one canonical CW game in C++20 and extract zero-copy Schema v3 CSR supervised arrays (including step_hist_len uint16)."
    );

    // EpisodeSpec
    py::class_<EpisodeSpec>(m, "EpisodeSpec")
        .def(
            py::init([](
                int64_t episode_id,
                uint64_t seed,
                int level_opt,
                int fp_opt,
                int seat_shift,
                int partner_mode,
                int regime_id,
                int opponent_bucket,
                int is_vaccine,
                int record_seat_mask,
                int32_t pfsp_entry_idx,
                const py::object& seat_slot_id,
                const py::object& seat_temp,
                const py::object& dealt_hands,
                int team_shared_mask
            ) {
                check_range(level_opt, -1, NUM_LEVELS - 1, "level_opt");
                check_range(fp_opt, -1, 3, "fp_opt");
                check_range(seat_shift, 0, 3, "seat_shift");
                check_range(partner_mode, 0, PARTNER_MODE_DIM - 1, "partner_mode");
                check_range(regime_id, 0, 255, "regime_id");
                check_range(opponent_bucket, 0, NUM_OPPONENT_BUCKETS - 1, "opponent_bucket");
                check_range(is_vaccine, 0, 1, "is_vaccine");
                check_range(record_seat_mask, 0, 15, "record_seat_mask");
                check_range(team_shared_mask, 0, 3, "team_shared_mask");
                EpisodeSpec sp{};
                sp.episode_id = episode_id;
                sp.seed = seed;
                sp.level_opt = static_cast<int8_t>(level_opt);
                sp.fp_opt = static_cast<int8_t>(fp_opt);
                sp.seat_shift = static_cast<uint8_t>(seat_shift);
                sp.partner_mode = static_cast<uint8_t>(partner_mode);
                sp.regime_id = static_cast<uint8_t>(regime_id);
                sp.opponent_bucket = static_cast<uint8_t>(opponent_bucket);
                sp.is_vaccine = static_cast<uint8_t>(is_vaccine);
                sp.record_seat_mask = static_cast<uint8_t>(record_seat_mask);
                sp.team_shared_mask = static_cast<uint8_t>(team_shared_mask);
                sp.pfsp_entry_idx = pfsp_entry_idx;
                if (!seat_slot_id.is_none()) {
                    set_spec_seat_slot_id(sp, seat_slot_id);
                }
                if (!seat_temp.is_none()) {
                    set_spec_seat_temp(sp, seat_temp);
                }
                if (!dealt_hands.is_none()) {
                    set_spec_dealt_hands(sp, dealt_hands);
                }
                return sp;
            }),
            py::arg("episode_id") = 0,
            py::arg("seed") = 0,
            py::arg("level_opt") = -1,
            py::arg("fp_opt") = -1,
            py::arg("seat_shift") = 0,
            py::arg("partner_mode") = 0,
            py::arg("regime_id") = 0,
            py::arg("opponent_bucket") = 0,
            py::arg("is_vaccine") = 0,
            py::arg("record_seat_mask") = 0,
            py::arg("pfsp_entry_idx") = -1,
            py::arg("seat_slot_id") = py::none(),
            py::arg("seat_temp") = py::none(),
            py::arg("dealt_hands") = py::none(),
            py::arg("team_shared_mask") = 0
        )
        .def_readwrite("episode_id", &EpisodeSpec::episode_id)
        .def_readwrite("seed", &EpisodeSpec::seed)
        .def_property(
            "level_opt",
            [](const EpisodeSpec& s) { return static_cast<int>(s.level_opt); },
            [](EpisodeSpec& s, int v) {
                check_range(v, -1, NUM_LEVELS - 1, "level_opt");
                s.level_opt = static_cast<int8_t>(v);
            }
        )
        .def_property(
            "fp_opt",
            [](const EpisodeSpec& s) { return static_cast<int>(s.fp_opt); },
            [](EpisodeSpec& s, int v) {
                check_range(v, -1, 3, "fp_opt");
                s.fp_opt = static_cast<int8_t>(v);
            }
        )
        .def_property(
            "seat_shift",
            [](const EpisodeSpec& s) { return static_cast<int>(s.seat_shift); },
            [](EpisodeSpec& s, int v) {
                check_range(v, 0, 3, "seat_shift");
                s.seat_shift = static_cast<uint8_t>(v);
            }
        )
        .def_property(
            "partner_mode",
            [](const EpisodeSpec& s) { return static_cast<int>(s.partner_mode); },
            [](EpisodeSpec& s, int v) {
                check_range(v, 0, PARTNER_MODE_DIM - 1, "partner_mode");
                s.partner_mode = static_cast<uint8_t>(v);
            }
        )
        .def_property(
            "regime_id",
            [](const EpisodeSpec& s) { return static_cast<int>(s.regime_id); },
            [](EpisodeSpec& s, int v) {
                check_range(v, 0, 255, "regime_id");
                s.regime_id = static_cast<uint8_t>(v);
            }
        )
        .def_property(
            "opponent_bucket",
            [](const EpisodeSpec& s) { return static_cast<int>(s.opponent_bucket); },
            [](EpisodeSpec& s, int v) {
                check_range(v, 0, NUM_OPPONENT_BUCKETS - 1, "opponent_bucket");
                s.opponent_bucket = static_cast<uint8_t>(v);
            }
        )
        .def_property(
            "is_vaccine",
            [](const EpisodeSpec& s) { return static_cast<int>(s.is_vaccine); },
            [](EpisodeSpec& s, int v) {
                check_range(v, 0, 1, "is_vaccine");
                s.is_vaccine = static_cast<uint8_t>(v);
            }
        )
        .def_property(
            "record_seat_mask",
            [](const EpisodeSpec& s) { return static_cast<int>(s.record_seat_mask); },
            [](EpisodeSpec& s, int v) {
                check_range(v, 0, 15, "record_seat_mask");
                s.record_seat_mask = static_cast<uint8_t>(v);
            }
        )
        .def_property(
            "team_shared_mask",
            [](const EpisodeSpec& s) { return static_cast<int>(s.team_shared_mask); },
            [](EpisodeSpec& s, int v) {
                check_range(v, 0, 3, "team_shared_mask");
                s.team_shared_mask = static_cast<uint8_t>(v);
            }
        )
        .def_readwrite("pfsp_entry_idx", &EpisodeSpec::pfsp_entry_idx)
        .def_property(
            "seat_slot_id",
            [](const EpisodeSpec& s) {
                return py::make_tuple(
                    static_cast<int>(s.seat_slot_id[0]),
                    static_cast<int>(s.seat_slot_id[1]),
                    static_cast<int>(s.seat_slot_id[2]),
                    static_cast<int>(s.seat_slot_id[3])
                );
            },
            &set_spec_seat_slot_id
        )
        .def_property(
            "seat_temp",
            [](const EpisodeSpec& s) {
                return py::make_tuple(
                    static_cast<float>(s.seat_temp[0]),
                    static_cast<float>(s.seat_temp[1]),
                    static_cast<float>(s.seat_temp[2]),
                    static_cast<float>(s.seat_temp[3])
                );
            },
            &set_spec_seat_temp
        )
        .def_readwrite("has_explicit_hands", &EpisodeSpec::has_explicit_hands)
        .def_property(
            "dealt_hands",
            [](const EpisodeSpec& s) -> py::object {
                if (!s.has_explicit_hands) {
                    return py::none();
                }
                py::array_t<uint8_t> out({static_cast<py::ssize_t>(4), static_cast<py::ssize_t>(27)});
                std::memcpy(out.mutable_data(), s.dealt_hands, sizeof(s.dealt_hands));
                return out;
            },
            &set_spec_dealt_hands
        )
        .def("set_dealt_hands", &set_spec_dealt_hands, py::arg("dealt_hands_4x27_u8"));

    // PollResult
    py::class_<PollResult>(m, "PollResult")
        .def_readonly("slot_id", &PollResult::slot_id)
        .def_readonly("is_fabledan", &PollResult::is_fabledan)
        .def_readonly("all_done", &PollResult::all_done)
        .def_readonly("batch_size", &PollResult::batch_size)
        .def_readonly("total_actions", &PollResult::total_actions)
        .def_readonly("max_seq_len", &PollResult::max_seq_len)
        .def_readonly("overflow_required_n", &PollResult::overflow_required_n)
        .def_property_readonly("env_ids", [](const PollResult& self) {
            const py::ssize_t n = static_cast<py::ssize_t>(self.env_ids.size());
            if (n == 0) {
                return py::array_t<int32_t>({static_cast<py::ssize_t>(0)});
            }
            return py::array_t<int32_t>({n}, self.env_ids.data());
        })
        .def_property_readonly("temps", [](const PollResult& self) {
            const py::ssize_t n = static_cast<py::ssize_t>(self.temps.size());
            if (n == 0) {
                return py::array_t<float>({static_cast<py::ssize_t>(0)});
            }
            return py::array_t<float>({n}, self.temps.data());
        });

    // VectorizedEnvPool (and BatchedEnvPool alias)
    py::class_<VectorizedEnvPool>(m, "VectorizedEnvPool")
        .def(
            py::init([](int num_envs, int num_threads, int max_actions_per_batch, int max_steps_per_game) {
                check_range(max_steps_per_game, 1, 65535, "max_steps_per_game");
                return std::make_unique<VectorizedEnvPool>(
                    num_envs,
                    num_threads,
                    max_actions_per_batch,
                    static_cast<uint16_t>(max_steps_per_game)
                );
            }),
            py::arg("num_envs"),
            py::arg("num_threads"),
            py::arg("max_actions_per_batch") = 65536,
            py::arg("max_steps_per_game") = 512
        )
        .def(
            "start_episodes",
            [](VectorizedEnvPool& self, const py::sequence& specs) {
                const size_t n = static_cast<size_t>(py::len(specs));
                std::vector<EpisodeSpec> c_specs;
                c_specs.reserve(n);
                for (size_t i = 0; i < n; ++i) {
                    c_specs.push_back(episode_spec_from_py(specs[i]));
                }
                py::gil_scoped_release release;
                self.start_episodes(c_specs);
            },
            py::arg("specs")
        )
        .def(
            "poll_next_bucket",
            &pool_poll_next_bucket,
            py::arg("v5_state"),
            py::arg("v5_hist"),
            py::arg("v5_actions"),
            py::arg("v5_offsets"),
            py::arg("fable_tokens"),
            py::arg("fable_lens"),
            py::arg("fable_feats"),
            py::arg("fable_offsets"),
            py::arg("fable_sem_keys") = py::none(),
            py::arg("min_batch") = 64,
            py::arg("max_wait_us") = 300,
            py::arg("v5_partner_state") = py::none(),
            py::arg("v5_partner_belief") = py::none(),
            py::arg("v5_action_synergy") = py::none()
        )
        .def(
            "submit_actions",
            &pool_submit_actions,
            py::arg("env_ids"),
            py::arg("chosen_indices"),
            py::arg("logps") = py::none()
        )
        .def("drain_completed_rollout", &pool_drain_completed_rollout)
        .def("get_stats", &pool_get_stats)
        .def("close", [](VectorizedEnvPool& self) {
            py::gil_scoped_release release;
            self.close();
        })
        .def("__enter__", [](py::object self) { return self; })
        .def(
            "__exit__",
            [](VectorizedEnvPool& self,
               const py::object&,
               const py::object&,
               const py::object&) {
                py::gil_scoped_release release;
                self.close();
                return false;
            }
        )
        .def_property_readonly("num_envs", &VectorizedEnvPool::num_envs)
        .def_property_readonly("num_threads", &VectorizedEnvPool::num_threads)
        .def_property_readonly("max_actions_per_batch", &VectorizedEnvPool::max_actions_per_batch);

    m.attr("BatchedEnvPool") = m.attr("VectorizedEnvPool");
}
