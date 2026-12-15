"""Auto-generate C++20 ``schema_constants.hpp`` directly from ``DanKS_v4.core.schema``.

Single source of truth guard:
  - Never hand-edit ``versions/v4/native/include/danks_v4/schema_constants.hpp``.
  - Run ``python versions/v4/native/generate_cpp_schema.py`` to regenerate.
  - Run ``python versions/v4/native/generate_cpp_schema.py --check`` in CI / tests
    to assert zero byte drift between Python ``schema.py`` and C++ headers.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_NATIVE_DIR = _THIS_FILE.parent
_V4_ROOT = _NATIVE_DIR.parent
_REPO_ROOT = _V4_ROOT.parents[1] if len(_V4_ROOT.parents) >= 2 else _V4_ROOT
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import DanKS_v4.core.schema as S  # noqa: E402

DEFAULT_OUTPUT_PATH: Path = (
    _NATIVE_DIR / "include" / "danks_v4" / "schema_constants.hpp"
)


def _fmt_u8_1d(values: list[int], per_line: int = 16, indent: str = "    ") -> str:
    lines: list[str] = []
    for i in range(0, len(values), per_line):
        chunk = ", ".join(str(int(v)) for v in values[i : i + per_line])
        lines.append(f"{indent}{chunk}")
    return ",\n".join(lines)


def _fmt_u8_2d(mat: np.ndarray, per_row_inline: bool = True) -> str:
    rows: list[str] = []
    for r in range(mat.shape[0]):
        vals = [int(x) for x in mat[r].tolist()]
        if per_row_inline and len(vals) <= 20:
            rows.append("    {" + ", ".join(str(v) for v in vals) + "}")
        else:
            inner = _fmt_u8_1d(vals, per_line=18, indent="        ")
            rows.append("    {\n" + inner + "\n    }")
    return ",\n".join(rows)


def _fmt_float_3d(arr: np.ndarray) -> str:
    d0, d1, d2 = arr.shape
    blocks: list[str] = []
    for i in range(d0):
        rows: list[str] = []
        for j in range(d1):
            vals = ", ".join(f"{float(arr[i, j, k]):.8f}f" for k in range(d2))
            rows.append("        {" + vals + "}")
        blocks.append("    {\n" + ",\n".join(rows) + "\n    }")
    return ",\n".join(blocks)


def render_schema_header() -> str:
    """Render deterministic LF-normalized C++20 ``schema_constants.hpp`` text."""
    flush_masks: list[int] = []
    for win in S.STRAIGHT_WINDOWS_IDX:
        m = 0
        for r_idx in win:
            m |= 1 << int(r_idx)
        flush_masks.append(m)

    belief_cat_lut = np.zeros((S.NUM_LEVELS, S.CARD_DIM), dtype=np.int64)
    for lvl_idx in range(S.NUM_LEVELS):
        for c in range(S.CARD_DIM):
            belief_cat_lut[lvl_idx, c] = int(np.argmax(S.BELIEF_CAT_MAT_BY_LEVEL[lvl_idx, c]))

    is_seq_lut = [i in S.SEQUENCE_KIND_INDICES for i in range(S.ACTION_KIND_DIM)]

    scalar_consts: list[tuple[str, int]] = [
        ("CARD_DIM", S.CARD_DIM),
        ("NUM_LEVELS", S.NUM_LEVELS),
        ("ACTION_KIND_DIM", S.ACTION_KIND_DIM),
        ("RANK_DIM", S.RANK_DIM),
        ("BJ_CARD_IDX", S.BJ_CARD_IDX),
        ("RJ_CARD_IDX", S.RJ_CARD_IDX),
        ("ACE_RANK_IDX", S.ACE_RANK_IDX),
        ("BJ_RANK_IDX", S.BJ_RANK_IDX),
        ("RJ_RANK_IDX", S.RJ_RANK_IDX),
        ("PASS_RANK_IDX", S.PASS_RANK_IDX),
        ("HEART_SUIT_IDX", S.HEART_SUIT_IDX),
        ("NUM_FLUSH_WINDOWS", S.NUM_FLUSH_WINDOWS),
        ("KIND_PASS_IDX", S.KIND_PASS_IDX),
        ("KIND_SINGLE_IDX", S.KIND_SINGLE_IDX),
        ("KIND_PAIR_IDX", S.KIND_PAIR_IDX),
        ("KIND_TRIPLE_IDX", S.KIND_TRIPLE_IDX),
        ("KIND_STRAIGHT_IDX", S.KIND_STRAIGHT_IDX),
        ("KIND_TRIPLE_PLUS_IDX", S.KIND_TRIPLE_PLUS_IDX),
        ("KIND_STRAIGHT_PAIR_IDX", S.KIND_STRAIGHT_PAIR_IDX),
        ("KIND_STRAIGHT_TRIPLE_IDX", S.KIND_STRAIGHT_TRIPLE_IDX),
        ("KIND_BOMB_IDX", S.KIND_BOMB_IDX),
        ("KIND_STRAIGHT_FLUSH_IDX", S.KIND_STRAIGHT_FLUSH_IDX),
        ("KIND_FOUR_KINGS_IDX", S.KIND_FOUR_KINGS_IDX),
        ("HISTORY_LEN", S.HISTORY_LEN),
        ("HIST_COL_SIZE", S.HIST_COL_SIZE),
        ("HIST_COL_IS_PASS", S.HIST_COL_IS_PASS),
        ("HIST_COL_IS_BOMB_FAMILY", S.HIST_COL_IS_BOMB_FAMILY),
        ("HIST_COL_IS_FREE_LEAD", S.HIST_COL_IS_FREE_LEAD),
        ("HIST_COL_WILDS_USED", S.HIST_COL_WILDS_USED),
        ("HIST_COL_REMAINING_AFTER", S.HIST_COL_REMAINING_AFTER),
        ("HIST_COL_IS_VALID_EVENT", S.HIST_COL_IS_VALID_EVENT),
        ("HISTORY_DIM", S.HISTORY_DIM),
        ("STATE_OFFSET_MY_HAND_NAT", S.STATE_OFFSET_MY_HAND_NAT),
        ("STATE_OFFSET_MY_HAND_LVL", S.STATE_OFFSET_MY_HAND_LVL),
        ("STATE_OFFSET_UNSEEN_NAT", S.STATE_OFFSET_UNSEEN_NAT),
        ("STATE_OFFSET_UNSEEN_LVL", S.STATE_OFFSET_UNSEEN_LVL),
        ("STATE_OFFSET_PLAYED_OTHERS", S.STATE_OFFSET_PLAYED_OTHERS),
        ("STATE_OFFSET_CURRENT_CARDS", S.STATE_OFFSET_CURRENT_CARDS),
        ("STATE_OFFSET_CURRENT_KIND", S.STATE_OFFSET_CURRENT_KIND),
        ("STATE_OFFSET_CURRENT_RANK", S.STATE_OFFSET_CURRENT_RANK),
        ("STATE_COL_CURRENT_SIZE", S.STATE_COL_CURRENT_SIZE),
        ("STATE_COL_IS_FREE_LEAD", S.STATE_COL_IS_FREE_LEAD),
        ("STATE_OFFSET_LAST_PLAYER", S.STATE_OFFSET_LAST_PLAYER),
        ("STATE_OFFSET_PUBLIC_COUNTS", S.STATE_OFFSET_PUBLIC_COUNTS),
        ("STATE_OFFSET_LOW_COUNTS", S.STATE_OFFSET_LOW_COUNTS),
        ("STATE_OFFSET_LEVEL_OH", S.STATE_OFFSET_LEVEL_OH),
        ("STATE_COL_MY_WILD_COUNT", S.STATE_COL_MY_WILD_COUNT),
        ("STATE_COL_TOTAL_PLAYED", S.STATE_COL_TOTAL_PLAYED),
        ("STATE_COL_HAND_SIZE", S.STATE_COL_HAND_SIZE),
        ("STATE_OFFSET_FIRST_FINISHER", S.STATE_OFFSET_FIRST_FINISHER),
        ("SEAT_STAT_DIM", S.SEAT_STAT_DIM),
        ("STATE_OFFSET_SEAT_STATS", S.STATE_OFFSET_SEAT_STATS),
        ("SEAT_PASS_VOID_DIM", S.SEAT_PASS_VOID_DIM),
        ("STATE_OFFSET_PASS_VOID", S.STATE_OFFSET_PASS_VOID),
        ("STATE_OFFSET_PRESSURE", S.STATE_OFFSET_PRESSURE),
        ("STATE_COL_OPP_CONSEC_CONTROLS", S.STATE_COL_OPP_CONSEC_CONTROLS),
        ("STATE_COL_TEAM_CONSEC_PASSES", S.STATE_COL_TEAM_CONSEC_PASSES),
        ("STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY", S.STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY),
        ("STATE_COL_LAST_TEAM_PLAY_WAS_BOMB", S.STATE_COL_LAST_TEAM_PLAY_WAS_BOMB),
        ("STATE_COL_ANY_OPP_LE2", S.STATE_COL_ANY_OPP_LE2),
        ("STATE_COL_ANY_OPP_EQ1", S.STATE_COL_ANY_OPP_EQ1),
        ("STATE_COL_PARTNER_LE2", S.STATE_COL_PARTNER_LE2),
        ("STATE_DIM", S.STATE_DIM),
        ("STATE_PUBLIC_SUMMARY_OFFSET", S.STATE_PUBLIC_SUMMARY_OFFSET),
        ("STATE_PUBLIC_SUMMARY_DIM", S.STATE_PUBLIC_SUMMARY_DIM),
        ("ACTION_OFFSET_PLAYED_NAT", S.ACTION_OFFSET_PLAYED_NAT),
        ("ACTION_OFFSET_KIND_OH", S.ACTION_OFFSET_KIND_OH),
        ("ACTION_OFFSET_RANK_LVL_OH", S.ACTION_OFFSET_RANK_LVL_OH),
        ("ACTION_COL_NORM_STRENGTH", S.ACTION_COL_NORM_STRENGTH),
        ("ACTION_COL_MONOTONIC_BEAT_KEY", S.ACTION_COL_MONOTONIC_BEAT_KEY),
        ("ACTION_COL_CARD_COUNT", S.ACTION_COL_CARD_COUNT),
        ("ACTION_COL_WILDS_USED", S.ACTION_COL_WILDS_USED),
        ("ACTION_COL_IS_PASS", S.ACTION_COL_IS_PASS),
        ("ACTION_COL_IS_BOMB_FAMILY", S.ACTION_COL_IS_BOMB_FAMILY),
        ("ACTION_COL_IS_FINISHING", S.ACTION_COL_IS_FINISHING),
        ("ACTION_COL_NAT4_BEFORE", S.ACTION_COL_NAT4_BEFORE),
        ("ACTION_COL_NAT4_AFTER", S.ACTION_COL_NAT4_AFTER),
        ("ACTION_COL_NAT5P_BEFORE", S.ACTION_COL_NAT5P_BEFORE),
        ("ACTION_COL_NAT5P_AFTER", S.ACTION_COL_NAT5P_AFTER),
        ("ACTION_COL_FK_BEFORE", S.ACTION_COL_FK_BEFORE),
        ("ACTION_COL_FK_AFTER", S.ACTION_COL_FK_AFTER),
        ("ACTION_COL_BROKEN_NATURAL_BOMBS", S.ACTION_COL_BROKEN_NATURAL_BOMBS),
        ("ACTION_COL_BREAKS_ANY_NATURAL_BOMB", S.ACTION_COL_BREAKS_ANY_NATURAL_BOMB),
        ("ACTION_COL_FEASIBLE_SF_BEFORE", S.ACTION_COL_FEASIBLE_SF_BEFORE),
        ("ACTION_COL_FEASIBLE_SF_AFTER", S.ACTION_COL_FEASIBLE_SF_AFTER),
        ("ACTION_COL_NATURAL_SF_BEFORE", S.ACTION_COL_NATURAL_SF_BEFORE),
        ("ACTION_COL_NATURAL_SF_AFTER", S.ACTION_COL_NATURAL_SF_AFTER),
        ("ACTION_COL_AFTER_WILDS", S.ACTION_COL_AFTER_WILDS),
        ("ACTION_COL_AFTER_TOTAL", S.ACTION_COL_AFTER_TOTAL),
        ("ACTION_COL_WILD_BOMB4P_BEFORE", S.ACTION_COL_WILD_BOMB4P_BEFORE),
        ("ACTION_COL_WILD_BOMB4P_AFTER", S.ACTION_COL_WILD_BOMB4P_AFTER),
        ("ACTION_COL_BREAKS_WILD_BOMB_OR_SF", S.ACTION_COL_BREAKS_WILD_BOMB_OR_SF),
        ("ACTION_COL_NONBOMB_WILD_WASTE", S.ACTION_COL_NONBOMB_WILD_WASTE),
        ("ACTION_COL_AFTER_SINGLE_RANKS", S.ACTION_COL_AFTER_SINGLE_RANKS),
        ("ACTION_COL_AFTER_PAIR_RANKS", S.ACTION_COL_AFTER_PAIR_RANKS),
        ("ACTION_COL_AFTER_TRIPLE_RANKS", S.ACTION_COL_AFTER_TRIPLE_RANKS),
        ("ACTION_COL_DELTA_SINGLE_RANKS", S.ACTION_COL_DELTA_SINGLE_RANKS),
        ("ACTION_COL_DELTA_PAIR_RANKS", S.ACTION_COL_DELTA_PAIR_RANKS),
        ("ACTION_COL_DELTA_TRIPLE_RANKS", S.ACTION_COL_DELTA_TRIPLE_RANKS),
        ("ACTION_COL_AFTER_STRAIGHT_WINDOWS", S.ACTION_COL_AFTER_STRAIGHT_WINDOWS),
        ("ACTION_COL_DELTA_STRAIGHT_WINDOWS", S.ACTION_COL_DELTA_STRAIGHT_WINDOWS),
        ("ACTION_COL_AFTER_CONTROL_CARDS", S.ACTION_COL_AFTER_CONTROL_CARDS),
        ("ACTION_COL_SPENT_CONTROL_CARDS", S.ACTION_COL_SPENT_CONTROL_CARDS),
        ("ACTION_COL_LEN_EQ_NEXT", S.ACTION_COL_LEN_EQ_NEXT),
        ("ACTION_COL_LEN_EQ_PREV", S.ACTION_COL_LEN_EQ_PREV),
        ("ACTION_COL_LEN_EQ_PARTNER", S.ACTION_COL_LEN_EQ_PARTNER),
        ("ACTION_COL_NEXT_LE2_PAIR", S.ACTION_COL_NEXT_LE2_PAIR),
        ("ACTION_COL_PARTNER_EQ1_NONPASS", S.ACTION_COL_PARTNER_EQ1_NONPASS),
        ("ACTION_COL_IS_FREE_LEAD_CTX", S.ACTION_COL_IS_FREE_LEAD_CTX),
        ("ACTION_COL_IS_BOMB_OVER_NONBOMB", S.ACTION_COL_IS_BOMB_OVER_NONBOMB),
        ("ACTION_COL_IS_SAME_KIND_FOLLOW", S.ACTION_COL_IS_SAME_KIND_FOLLOW),
        ("ACTION_COL_OPP_EQ1_FREE_SINGLE", S.ACTION_COL_OPP_EQ1_FREE_SINGLE),
        ("ACTION_COL_PARTNER_EQ1_FREE_SINGLE", S.ACTION_COL_PARTNER_EQ1_FREE_SINGLE),
        ("ACTION_COL_PARTNER_EQ2_FREE_PAIR", S.ACTION_COL_PARTNER_EQ2_FREE_PAIR),
        ("ACTION_COL_ONLY_BOMB_RESPONSE", S.ACTION_COL_ONLY_BOMB_RESPONSE),
        ("ACTION_DIM", S.ACTION_DIM),
        ("PRIVILEGED_PER_SEAT_STATS_DIM", S.PRIVILEGED_PER_SEAT_STATS_DIM),
        ("PARTNER_MODE_DIM", S.PARTNER_MODE_DIM),
        ("NUM_OPPONENT_BUCKETS", S.NUM_OPPONENT_BUCKETS),
        ("FULL_STATE_OFFSET_HANDS_NAT", S.FULL_STATE_OFFSET_HANDS_NAT),
        ("FULL_STATE_OFFSET_HANDS_LVL", S.FULL_STATE_OFFSET_HANDS_LVL),
        ("FULL_STATE_OFFSET_SEAT_STATS", S.FULL_STATE_OFFSET_SEAT_STATS),
        ("FULL_STATE_OFFSET_PARTNER_MODE", S.FULL_STATE_OFFSET_PARTNER_MODE),
        ("FULL_STATE_OFFSET_PUBLIC_SUMMARY", S.FULL_STATE_OFFSET_PUBLIC_SUMMARY),
        ("FULL_STATE_DIM", S.FULL_STATE_DIM),
        ("BELIEF_SEATS", S.BELIEF_SEATS),
        ("BELIEF_CATS", S.BELIEF_CATS),
        ("BELIEF_BOMB_DIM", S.BELIEF_BOMB_DIM),
    ]

    lines: list[str] = [
        "// AUTO-GENERATED FILE — DO NOT EDIT BY HAND.",
        "// Generated from DanKS_v4/core/schema.py by versions/v4/native/generate_cpp_schema.py.",
        "#pragma once",
        "",
        "#include <cstdint>",
        "",
        "namespace danks_v4 {",
        "",
        f'inline constexpr const char* SCHEMA_VERSION = "{S.SCHEMA_VERSION}";',
        f'inline constexpr const char* SCHEMA_SHA256 = "{S.SCHEMA_SHA256}";',
        "",
    ]

    for name, val in scalar_consts:
        lines.append(f"inline constexpr int {name} = {int(val)};")

    lines.extend(
        [
            "",
            "inline constexpr uint8_t wild_card_idx(uint8_t lvl_idx) noexcept {",
            "    return static_cast<uint8_t>(HEART_SUIT_IDX * NUM_LEVELS + lvl_idx);",
            "}",
            "",
            "inline constexpr bool IS_BOMB_KIND_LUT[ACTION_KIND_DIM] = {",
            "    " + ", ".join("true" if bool(x) else "false" for x in S.IS_BOMB_KIND_LUT.tolist()),
            "};",
            "",
            "inline constexpr bool IS_SEQUENCE_KIND_LUT[ACTION_KIND_DIM] = {",
            "    " + ", ".join("true" if x else "false" for x in is_seq_lut),
            "};",
            "",
            "inline constexpr uint16_t FLUSH_WINDOW_MASK[10] = {",
            "    " + ", ".join(f"0x{m:04X}u" for m in flush_masks),
            "};",
            "",
            "inline constexpr uint8_t LEVEL_PERMS[NUM_LEVELS][CARD_DIM] = {",
            _fmt_u8_2d(S.LEVEL_PERMS, per_row_inline=False),
            "};",
            "",
            "inline constexpr uint8_t LEVEL_INV_PERMS[NUM_LEVELS][CARD_DIM] = {",
            _fmt_u8_2d(S.LEVEL_INV_PERMS, per_row_inline=False),
            "};",
            "",
            "inline constexpr uint8_t LEVEL_RANK_STRENGTH[NUM_LEVELS][RANK_DIM] = {",
            _fmt_u8_2d(S.LEVEL_RANK_STRENGTH, per_row_inline=True),
            "};",
            "",
            "inline constexpr uint8_t BELIEF_CAT_LUT[NUM_LEVELS][CARD_DIM] = {",
            _fmt_u8_2d(belief_cat_lut, per_row_inline=False),
            "};",
            "",
            "// 67-token sorted ASCII rank table (1..67; 0 reserved for empty CanonKey slots).",
            "// Row 0 = unprotected token rank ('2'..'A' with 10='T', 'BJ', 'RJ');",
            "// Row 1 = protected physical card ASCII rank ('S2'..'SA','H2'..'HA','C2'..'CA','D2'..'DA','BJ','RJ').",
            "inline constexpr uint8_t ASCII_TOKEN_RANK[2][CARD_DIM] = {",
            _fmt_u8_2d(S.ASCII_TOKEN_RANK, per_row_inline=False),
            "};",
            "",
            "inline constexpr float ACTION_NORM_STRENGTH_LUT[NUM_LEVELS][ACTION_KIND_DIM][RANK_DIM] = {",
            _fmt_float_3d(S.ACTION_NORM_STRENGTH_LUT),
            "};",
            "",
            "}  // namespace danks_v4",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or check C++20 schema_constants.hpp from DanKS_v4.core.schema."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output header path (default: {DEFAULT_OUTPUT_PATH})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing output header matches generated content byte-for-byte.",
    )
    args = parser.parse_args(argv)
    out_path: Path = args.output.resolve()
    rendered = render_schema_header()
    rendered_bytes = rendered.encode("utf-8")

    if args.check:
        if not out_path.is_file():
            sys.stderr.write(f"ERROR: schema header missing: {out_path}\n")
            return 1
        existing_bytes = out_path.read_bytes()
        if existing_bytes != rendered_bytes:
            sys.stderr.write(
                f"ERROR: schema header drift detected at {out_path}; "
                f"run `python versions/v4/native/generate_cpp_schema.py` to regenerate.\n"
            )
            return 1
        print(f"OK: {out_path} matches DanKS_v4.core.schema (SHA256={S.SCHEMA_SHA256[:16]}...)")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(rendered_bytes)
    print(f"Generated {out_path} ({len(rendered_bytes)} bytes, SHA256={S.SCHEMA_SHA256[:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
