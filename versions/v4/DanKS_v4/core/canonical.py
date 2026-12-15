"""Window-level lossless flush-preserving action deduplication & BC canonical matcher for DanKS v4.

Key properties:
  1. **Window-Level Flush Protection**: Only cards participating in at least one feasible
     5-card straight-flush window (``|R_s ∩ w| + W >= 5``, where ``W`` is the hand's count of
     red-heart wilds ``H{level}`` and ``R_H`` excludes ``H{level}``) keep their suit in the
     canonical key. Isolated cards of the same suit outside all feasible windows remain
     unprotected and merge cleanly across suits.
  2. **Deterministic ``S < H < C < D`` Tie-Break**: Within each equivalence class, the
     representative is uniquely selected by sorting its cards under
     ``S=0 < H=1 < C=2 < D=3 < BJ=4 < RJ=5`` (then natural rank order ``2..A``), then
     ``engine_index``. Output canonical actions are deterministically ordered (``PASS`` first
     if present, then by canonical key) completely independent of input list ordering.
  3. **ZERO Top-K Truncation**: Every deduplicated canonical action is returned.
  4. **Low-Latency 39-Bit Integer Hot Path**: For standard ``Moves`` list/tuple action lists
     drawn from any ``<= 27``-card hand, per-turn MSB-first bit-packed weights encode BOTH
     exact canonical output order and exact ``S < H < C < D`` tiebreaks into single integers
     (zero per-action sorting or temporary list allocations during deduplication), with
     transparent fallback for dicts, ``Move`` objects, non-canonical aliases, and missing ranks.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any, NamedTuple

from DanKS_v4.core.schema import (
    ACTION_KINDS,
    ACTION_KIND_TO_IDX,
    ALL_RANKS,
    ALL_RANK_TO_IDX,
    BJ_CARD_IDX,
    CARD_TIEBREAK_KEY,
    IDX_TO_CARD,
    LEVEL_RANK_STRENGTH,
    NATURAL_RANKS,
    RANK_TO_IDX,
    RJ_CARD_IDX,
    STRAIGHT_WINDOWS_RANKS,
    SUITS,
    level_to_idx,
    normalize_card,
    normalize_kind,
    normalize_level,
    normalize_rank,
    wild_card_label,
)

# 14-rank circular sequence order for A-low and A-high Guandan sequences.
_SEQUENCE_ORDER: tuple[str, ...] = (
    "A",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "T",
    "J",
    "Q",
    "K",
    "A",
)

_SEQ_WINDOW_SPECS: dict[str, tuple[int, int]] = {
    "Straight": (5, 1),
    "StraightFlush": (5, 1),
    "StraightPair": (3, 2),
    "StraightTriple": (2, 3),
}

_SPECIAL_KEEP_JOKERS: frozenset[str] = frozenset({"BJ", "RJ"})
_MISSING_RANK_STRINGS: frozenset[str] = frozenset({"", "NONE"})

# ---------------------------------------------------------------------------
# Precomputed Hot-Path Lookup Tables (Zero strip()/upper() on canonical/Moves inputs)
# ---------------------------------------------------------------------------

# Maps all 54 canonical labels + engine joker aliases ("SB", "HR") -> (canon_str, tiebreak_int).
# tiebreak_int == CARD_TO_IDX[canon_str] (0..53) is an exact order-preserving isomorphism of
# CARD_TIEBREAK_KEY: S(0..12) < H(13..25) < C(26..38) < D(39..51) < BJ(52) < RJ(53).
_RAW_CARD_TO_CANON: dict[str, tuple[str, int]] = {
    **{c: (c, i) for i, c in enumerate(IDX_TO_CARD)},
    "SB": ("BJ", BJ_CARD_IDX),
    "HR": ("RJ", RJ_CARD_IDX),
}
_RAW_CARD_TO_STR: dict[str, str] = {k: v[0] for k, v in _RAW_CARD_TO_CANON.items()}
_RAW_CARD_TO_TB: dict[str, int] = {k: v[1] for k, v in _RAW_CARD_TO_CANON.items()}

# Base 56-entry key-token map (unprotected normal cards -> rank char; jokers -> "BJ"/"RJ").
_BASE_CARD_TO_KEY_TOKEN: dict[str, str] = {
    **{c: (c if c in _SPECIAL_KEEP_JOKERS else c[1]) for c in IDX_TO_CARD},
    "SB": "BJ",
    "HR": "RJ",
}

_RAW_KIND_FAST: dict[str, str] = {
    "PASS": "PASS",
    "Single": "Single",
    "Pair": "Pair",
    "Triple": "Triple",
    "Trips": "Triple",
    "Straight": "Straight",
    "TriplePlus": "TriplePlus",
    "ThreeWithTwo": "TriplePlus",
    "StraightPair": "StraightPair",
    "ThreePair": "StraightPair",
    "StraightTriple": "StraightTriple",
    "TwoTrips": "StraightTriple",
    "Bomb": "Bomb",
    "StraightFlush": "StraightFlush",
    "FourKings": "FourKings",
}

_RAW_RANK_FAST: dict[str, str] = {
    **{r: r for r in NATURAL_RANKS},
    "B": "BJ",
    "SB": "BJ",
    "BJ": "BJ",
    "R": "RJ",
    "HR": "RJ",
    "RJ": "RJ",
    "PASS": "PASS",
}

# Pre-shifted kind/rank integer keys for the 39-bit integer hot path:
#   bits 39..36 = kind_idx (0..10), bits 35..32 = rank_idx (0..15),
#   bits 31..28 = card_count (0..15), bits 27..0 = inverted MSB-first multiset weight.
_KIND_SHIFT_FAST: dict[str, int] = {k: ACTION_KIND_TO_IDX[v] << 36 for k, v in _RAW_KIND_FAST.items()}
_RANK_SHIFT_FAST: dict[str, int] = {k: ALL_RANK_TO_IDX[v] << 32 for k, v in _RAW_RANK_FAST.items()}
_SF_SHIFT: int = ACTION_KIND_TO_IDX["StraightFlush"] << 36


def is_missing_rank(rank: Any) -> bool:
    """Return True when ``rank`` is absent/empty (``None``, ``''``, ``'none'``, ``'NONE'``)."""
    if rank is None:
        return True
    if isinstance(rank, str) and rank.strip().upper() in _MISSING_RANK_STRINGS:
        return True
    return False


class CanonicalAction(NamedTuple):
    """Immutable, slot-backed lossless canonical action representative with engine index."""

    canonical_idx: int
    engine_index: int
    kind: str
    rank: str
    cards: tuple[str, ...]
    key: tuple[str, str, tuple[str, ...]]


def compute_protected_cards(hand_cards: Sequence[str], level: str) -> frozenset[str]:
    """Return suit-specific cards belonging to at least one feasible 5-card flush window.

    For each suit ``s in ('S', 'H', 'C', 'D')``:
      - ``W = count(H{level})`` in ``hand_cards``.
      - ``R_s`` is the set of distinct non-wild ranks held in suit ``s`` (for ``s == 'H'``,
        ``H{level}`` is EXCLUDED from ``R_H`` because it is already counted in ``W``).
      - For every 5-card straight window ``w in ((A,2,3,4,5), ..., (T,J,Q,K,A))``:
        if ``len(R_s ∩ w) + W >= 5``, every held card ``f"{s}{r}"`` for ``r in (R_s ∩ w)``
        is added to ``ProtectedCards``.
    """
    lvl = normalize_level(level)
    if len(hand_cards) < 5:
        return frozenset()
    wild = f"H{lvl}"
    wild_count = 0
    suit_ranks: dict[str, set[str]] = {"S": set(), "H": set(), "C": set(), "D": set()}
    raw_to_str = _RAW_CARD_TO_STR

    for raw_c in hand_cards:
        c = raw_to_str.get(raw_c)
        if c is None:
            c = normalize_card(raw_c)
        if c == wild:
            wild_count += 1
        elif c != "BJ" and c != "RJ":
            suit_ranks[c[0]].add(c[1])

    protected: set[str] = set()
    min_nonwild = 5 - wild_count
    if min_nonwild <= 0:
        # Impossible in standard 2-deck Guandan (W <= 2), but guard cleanly.
        for s in SUITS:
            for r in suit_ranks[s]:
                protected.add(f"{s}{r}")
        return frozenset(protected)

    for s in SUITS:
        rs = suit_ranks[s]
        if len(rs) < min_nonwild:
            continue
        for win in STRAIGHT_WINDOWS_RANKS:
            overlap = rs.intersection(win)
            if len(overlap) + wild_count >= 5:
                for r in overlap:
                    protected.add(f"{s}{r}")

    return frozenset(protected)


def infer_action_rank(kind: str, cards: Sequence[str], level: str) -> str:
    """Infer canonical v4 comparison rank from ``(kind, cards, level)`` matching ``Moves``."""
    norm_k = normalize_kind(kind)
    if norm_k == "PASS":
        return "PASS"
    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    wild = f"H{lvl}"
    norm_cards = [normalize_card(c) for c in cards]
    if not norm_cards:
        return "PASS"

    if norm_k == "FourKings":
        return "RJ"

    if norm_k == "Single":
        c0 = norm_cards[0]
        return c0 if c0 in _SPECIAL_KEEP_JOKERS else c0[1]

    non_wild = [c for c in norm_cards if c != wild]
    n_wild = len(norm_cards) - len(non_wild)
    if not non_wild:
        return lvl

    if norm_k in ("Pair", "Triple", "Bomb"):
        c0 = non_wild[0]
        if c0 in _SPECIAL_KEEP_JOKERS:
            return c0
        counts = Counter(c[1] for c in non_wild if c not in _SPECIAL_KEEP_JOKERS)
        if not counts:
            return lvl
        return counts.most_common(1)[0][0]

    if norm_k == "TriplePlus":
        non_jw = [c for c in non_wild if c not in _SPECIAL_KEEP_JOKERS]
        rc = Counter(c[1] for c in non_jw)
        if len(non_jw) < len(non_wild):
            # Pair of jokers + triple of normal rank
            if rc:
                return rc.most_common(1)[0][0]
            return lvl
        for r, cnt in rc.most_common():
            if cnt == 3:
                return r
        cands = [r for r, cnt in rc.items() if cnt + n_wild >= 3]
        if not cands:
            return lvl
        cands.sort(
            key=lambda r: int(LEVEL_RANK_STRENGTH[lvl_idx, RANK_TO_IDX[r]]),
            reverse=True,
        )
        return cands[0]

    if norm_k in _SEQ_WINDOW_SPECS:
        win_len, group_size = _SEQ_WINDOW_SPECS[norm_k]
        rc = Counter(c[1] for c in non_wild if c not in _SPECIAL_KEEP_JOKERS)
        present = set(rc.keys())
        # Scan from highest sequence window (T-J-Q-K-A / Q-K-A / K-A) down to A-low.
        for start in range(len(_SEQUENCE_ORDER) - win_len, -1, -1):
            win = _SEQUENCE_ORDER[start : start + win_len]
            if not present.issubset(win):
                continue
            if all(rc.get(r, 0) <= group_size for r in win):
                needed = sum(group_size - rc.get(r, 0) for r in win)
                if needed == n_wild:
                    return win[-1]
        # Permissive fallback matching infer_engine_rank_wire if counts are non-standard.
        for start in range(len(_SEQUENCE_ORDER) - win_len, -1, -1):
            win = _SEQUENCE_ORDER[start : start + win_len]
            if present.issubset(win):
                return win[-1]
        return non_wild[-1][1] if non_wild[-1] not in _SPECIAL_KEEP_JOKERS else lvl

    raise ValueError(f"unsupported action kind for rank inference: {kind!r}")


def canonical_action_key(
    kind: str,
    rank: str | None,
    cards: Sequence[str],
    level: str,
    protected: frozenset[str],
) -> tuple[str, str, tuple[str, ...]]:
    """Compute window-level flush-preserving canonical equivalence key for one action."""
    norm_k = _RAW_KIND_FAST.get(kind)
    if norm_k is None:
        norm_k = normalize_kind(kind)
    if norm_k == "PASS":
        return ("PASS", "PASS", ())

    lvl = normalize_level(level)
    wild = f"H{lvl}"
    raw_to_str = _RAW_CARD_TO_STR
    norm_cards = [raw_to_str[c] if c in raw_to_str else normalize_card(c) for c in cards]
    if is_missing_rank(rank):
        norm_r = infer_action_rank(norm_k, norm_cards, lvl)
    else:
        norm_r = _RAW_RANK_FAST.get(rank)  # type: ignore[arg-type]
        if norm_r is None:
            norm_r = normalize_rank(rank)

    if norm_k == "StraightFlush":
        return ("StraightFlush", norm_r, tuple(sorted(norm_cards)))

    mapped = [
        c if (c in _SPECIAL_KEEP_JOKERS or c == wild or c in protected) else c[1]
        for c in norm_cards
    ]
    return (norm_k, norm_r, tuple(sorted(mapped)))


def _parse_raw_legal_action(
    raw: Any,
    fallback_idx: int,
    level: str,
) -> tuple[int, str, str, tuple[str, ...]]:
    """General parser for dicts, Move objects, non-canonical aliases, or missing ranks."""
    if isinstance(raw, dict):
        eng_idx = int(raw.get("index", fallback_idx))
        raw_kind = raw["kind"]
        raw_rank = raw.get("rank")
        raw_cards = raw.get("cards", ())
    elif hasattr(raw, "type") and hasattr(raw, "cards"):
        eng_idx = fallback_idx
        raw_kind = raw.type
        raw_rank = getattr(raw, "rank", None)
        raw_cards = raw.cards
    elif isinstance(raw, (list, tuple)) and len(raw) == 3:
        eng_idx = fallback_idx
        raw_kind, raw_rank, raw_cards = raw
    else:
        raise TypeError(f"unsupported legal action representation: {raw!r}")

    kind = _RAW_KIND_FAST.get(raw_kind) if isinstance(raw_kind, str) else None
    if kind is None:
        kind = normalize_kind(raw_kind)
    if kind == "PASS":
        return eng_idx, "PASS", "PASS", ()

    if raw_cards is None or raw_cards == "PASS":
        cards_norm: list[str] = []
    else:
        raw_to_str = _RAW_CARD_TO_STR
        cards_norm = [
            raw_to_str[c] if (isinstance(c, str) and c in raw_to_str) else normalize_card(str(c))
            for c in raw_cards
        ]

    # Sort representative cards deterministically by S < H < C < D (BJ=4, RJ=5), then rank order.
    cards_norm.sort(key=_RAW_CARD_TO_TB.__getitem__)
    if is_missing_rank(raw_rank):
        rank = infer_action_rank(kind, cards_norm, level)
    else:
        rank = _RAW_RANK_FAST.get(raw_rank) if isinstance(raw_rank, str) else None
        if rank is None:
            rank = normalize_rank(raw_rank)
    return eng_idx, kind, rank, tuple(cards_norm)


def _canonical_output_sort_key(key: tuple[str, str, tuple[str, ...]]) -> tuple[int, int, int, int, tuple[str, ...]]:
    kind, rank, mapped = key
    return (
        0 if kind == "PASS" else 1,
        ACTION_KIND_TO_IDX[kind],
        ALL_RANK_TO_IDX[rank],
        len(mapped),
        mapped,
    )


def _deduplicate_general(
    lvl: str,
    card_to_key_token: dict[str, str],
    raw_list: Sequence[Any],
) -> list[CanonicalAction]:
    """General exact deduplicator handling dicts, Move objects, exotic aliases, and synthetic hands."""
    tok_getitem = card_to_key_token.__getitem__
    tb_getitem = _RAW_CARD_TO_TB.__getitem__
    best_by_key: dict[
        tuple[str, str, tuple[str, ...]],
        tuple[list[int], int, str, str, tuple[str, ...]],
    ] = {}
    best_get = best_by_key.get
    _sorted = sorted
    _tuple = tuple
    _list = list
    _map = map

    for pos, raw_act in enumerate(raw_list):
        eng_idx, kind, rank, sorted_cards = _parse_raw_legal_action(raw_act, pos, lvl)
        if kind == "PASS":
            key: tuple[str, str, tuple[str, ...]] = ("PASS", "PASS", ())
            tb: list[int] = []
        elif kind == "StraightFlush":
            key = ("StraightFlush", rank, _tuple(_sorted(sorted_cards)))
            tb = _list(_map(tb_getitem, sorted_cards))
        else:
            key = (kind, rank, _tuple(_sorted(_map(tok_getitem, sorted_cards))))
            tb = _list(_map(tb_getitem, sorted_cards))

        prev = best_get(key)
        if prev is None or tb < prev[0] or (tb == prev[0] and eng_idx < prev[1]):
            best_by_key[key] = (tb, eng_idx, kind, rank, sorted_cards)

    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    sort_entries = [
        (k2i[k[0]], r2i[k[1]], len(k[2]), k[2], k, v)
        for k, v in best_by_key.items()
    ]
    sort_entries.sort()

    _tnew = tuple.__new__
    return [
        _tnew(CanonicalAction, (canon_idx, val[1], val[2], val[3], val[4], key))
        for canon_idx, (_, _, _, _, key, val) in enumerate(sort_entries)
    ]


def deduplicate_legal_actions(
    hand_cards: Sequence[str],
    level: str,
    legal_actions: Any,
) -> list[CanonicalAction]:
    """Deduplicate engine legal actions using window-level flush-preserving equivalence.

    Guarantees:
      - Exact lossless flush preservation via ``compute_protected_cards(hand_cards, level)``.
      - Deterministic ``S < H < C < D`` representative selection completely independent of
        input ordering.
      - Deterministic output ordering (``PASS`` first if present, then sorted by canonical key).
      - ZERO Top-K truncation (every equivalence class is returned).
    """
    lvl = normalize_level(level)
    wild = wild_card_label(lvl)
    protected = compute_protected_cards(hand_cards, lvl)

    raw_list = legal_actions.action_list if hasattr(legal_actions, "action_list") else legal_actions
    if not raw_list:
        return []

    # Build 56-entry per-turn key-token map once (canonical cards + SB/HR -> key token string).
    tok = _BASE_CARD_TO_KEY_TOKEN.copy()
    tok[wild] = wild
    if protected:
        for pc in protected:
            tok[pc] = pc

    # Dict / Move inputs skip directly to the general path without throwing on element 0.
    first_type = type(raw_list[0])
    if first_type is not list and first_type is not tuple:
        return _deduplicate_general(lvl, tok, raw_list)

    # Build compact per-hand MSB-first bit-packed weights (sum(cnt.bit_length()) <= 27 bits
    # for every <= 27-card Guandan hand):
    #   - tok_w (negative MSB-first by ASCII token): exact collision-free key & output order!
    #   - sf_w  (negative MSB-first by ASCII card):  exact key & output order for StraightFlush!
    #   - tb_w  (positive MSB-first by S<H<C<D, 2 bits/card): exact O(nc) tiebreak without sorting!
    raw_to_str = _RAW_CARD_TO_STR
    tb_map = _RAW_CARD_TO_TB
    card_cnt: dict[str, int] = {}
    tok_cnt: dict[str, int] = {}
    n_bj = 0
    n_rj = 0
    for c in hand_cards:
        cc = raw_to_str.get(c)
        if cc is None:
            cc = normalize_card(c)
        if cc == "BJ":
            n_bj += 1
        elif cc == "RJ":
            n_rj += 1
        card_cnt[cc] = card_cnt.get(cc, 0) + 1
        t = tok[cc]
        tok_cnt[t] = tok_cnt.get(t, 0) + 1

    shift = 0
    tok_w_by_tok: dict[str, int] = {}
    for t in sorted(tok_cnt, reverse=True):
        tok_w_by_tok[t] = -(1 << shift)
        shift += tok_cnt[t].bit_length()
    if shift > 28:
        return _deduplicate_general(lvl, tok, raw_list)
    mask_tok = (1 << shift) - 1
    tok_w: dict[str, int] = {c: tok_w_by_tok[tok[c]] for c in card_cnt}

    shift_sf = 0
    sf_w: dict[str, int] = {}
    for c in sorted(card_cnt, reverse=True):
        sf_w[c] = -(1 << shift_sf)
        shift_sf += card_cnt[c].bit_length()
    if shift_sf > 28:
        return _deduplicate_general(lvl, tok, raw_list)
    mask_sf = (1 << shift_sf) - 1

    # Give every distinct card 2 bits (supports up to 3 copies safely) in MSB-first S<H<C<D order.
    shift_tb = 0
    tb_w: dict[str, int] = {}
    for c in sorted(card_cnt, key=tb_map.__getitem__, reverse=True):
        tb_w[c] = 1 << shift_tb
        shift_tb += 2

    has_jokers = (n_bj + n_rj) > 0
    if has_jokers:
        if n_bj:
            tok_w["SB"] = tok_w["BJ"]
            sf_w["SB"] = sf_w["BJ"]
            tb_w["SB"] = tb_w["BJ"]
        if n_rj:
            tok_w["HR"] = tok_w["RJ"]
            sf_w["HR"] = sf_w["RJ"]
            tb_w["HR"] = tb_w["RJ"]

    k_sh = _KIND_SHIFT_FAST
    r_sh = _RANK_SHIFT_FAST
    sf_sh = _SF_SHIFT
    base_sf = (5 << 28) | mask_sf
    base_5 = (5 << 28) | mask_tok
    base_6 = (6 << 28) | mask_tok
    base_1 = (1 << 28) | mask_tok
    base_2 = (2 << 28) | mask_tok
    base_3 = (3 << 28) | mask_tok
    base_4 = (4 << 28) | mask_tok

    best: dict[int, int] = {}
    pos = -1
    try:
        for rk, rr, rc in raw_list:
            pos += 1
            ks = k_sh[rk]
            if ks == 0:
                if 0 not in best or pos < best[0]:
                    best[0] = pos
                continue
            nc = len(rc)
            if nc == 5:
                c0, c1, c2, c3, c4 = rc
                if ks != sf_sh:
                    ikey = ks + r_sh[rr] + base_5 + tok_w[c0] + tok_w[c1] + tok_w[c2] + tok_w[c3] + tok_w[c4]
                else:
                    ikey = sf_sh + r_sh[rr] + base_sf + sf_w[c0] + sf_w[c1] + sf_w[c2] + sf_w[c3] + sf_w[c4]
                if ikey not in best:
                    best[ikey] = pos
                else:
                    prev_pos = best[ikey]
                    p0, p1, p2, p3, p4 = raw_list[prev_pos][2]
                    ctb = tb_w[c0] + tb_w[c1] + tb_w[c2] + tb_w[c3] + tb_w[c4]
                    ptb = tb_w[p0] + tb_w[p1] + tb_w[p2] + tb_w[p3] + tb_w[p4]
                    if ctb > ptb or (ctb == ptb and pos < prev_pos):
                        best[ikey] = pos
            elif nc == 6:
                if ks == sf_sh:
                    raise ValueError
                c0, c1, c2, c3, c4, c5 = rc
                ikey = ks + r_sh[rr] + base_6 + tok_w[c0] + tok_w[c1] + tok_w[c2] + tok_w[c3] + tok_w[c4] + tok_w[c5]
                if ikey not in best:
                    best[ikey] = pos
                else:
                    prev_pos = best[ikey]
                    p0, p1, p2, p3, p4, p5 = raw_list[prev_pos][2]
                    ctb = tb_w[c0] + tb_w[c1] + tb_w[c2] + tb_w[c3] + tb_w[c4] + tb_w[c5]
                    ptb = tb_w[p0] + tb_w[p1] + tb_w[p2] + tb_w[p3] + tb_w[p4] + tb_w[p5]
                    if ctb > ptb or (ctb == ptb and pos < prev_pos):
                        best[ikey] = pos
            elif nc == 1:
                if ks == sf_sh:
                    raise ValueError
                c0 = rc[0]
                ikey = ks + r_sh[rr] + base_1 + tok_w[c0]
                if ikey not in best:
                    best[ikey] = pos
                else:
                    prev_pos = best[ikey]
                    ctb = tb_w[c0]
                    ptb = tb_w[raw_list[prev_pos][2][0]]
                    if ctb > ptb or (ctb == ptb and pos < prev_pos):
                        best[ikey] = pos
            elif nc == 2:
                if ks == sf_sh:
                    raise ValueError
                c0, c1 = rc
                ikey = ks + r_sh[rr] + base_2 + tok_w[c0] + tok_w[c1]
                if ikey not in best:
                    best[ikey] = pos
                else:
                    prev_pos = best[ikey]
                    p0, p1 = raw_list[prev_pos][2]
                    ctb = tb_w[c0] + tb_w[c1]
                    ptb = tb_w[p0] + tb_w[p1]
                    if ctb > ptb or (ctb == ptb and pos < prev_pos):
                        best[ikey] = pos
            elif nc == 3:
                if ks == sf_sh:
                    raise ValueError
                c0, c1, c2 = rc
                ikey = ks + r_sh[rr] + base_3 + tok_w[c0] + tok_w[c1] + tok_w[c2]
                if ikey not in best:
                    best[ikey] = pos
                else:
                    prev_pos = best[ikey]
                    p0, p1, p2 = raw_list[prev_pos][2]
                    ctb = tb_w[c0] + tb_w[c1] + tb_w[c2]
                    ptb = tb_w[p0] + tb_w[p1] + tb_w[p2]
                    if ctb > ptb or (ctb == ptb and pos < prev_pos):
                        best[ikey] = pos
            elif nc == 4:
                if ks == sf_sh:
                    raise ValueError
                c0, c1, c2, c3 = rc
                ikey = ks + r_sh[rr] + base_4 + tok_w[c0] + tok_w[c1] + tok_w[c2] + tok_w[c3]
                if ikey not in best:
                    best[ikey] = pos
                else:
                    prev_pos = best[ikey]
                    p0, p1, p2, p3 = raw_list[prev_pos][2]
                    ctb = tb_w[c0] + tb_w[c1] + tb_w[c2] + tb_w[c3]
                    ptb = tb_w[p0] + tb_w[p1] + tb_w[p2] + tb_w[p3]
                    if ctb > ptb or (ctb == ptb and pos < prev_pos):
                        best[ikey] = pos
            else:
                if nc >= 16 or ks == sf_sh:
                    raise ValueError
                s = 0
                for c in rc:
                    s += tok_w[c]
                ikey = ks + r_sh[rr] + ((nc << 28) | mask_tok) + s
                if ikey not in best:
                    best[ikey] = pos
                else:
                    prev_pos = best[ikey]
                    ctb = 0
                    for c in rc:
                        ctb += tb_w[c]
                    ptb = 0
                    for c in raw_list[prev_pos][2]:
                        ptb += tb_w[c]
                    if ctb > ptb or (ctb == ptb and pos < prev_pos):
                        best[ikey] = pos
    except (KeyError, TypeError, ValueError):
        return _deduplicate_general(lvl, tok, raw_list)

    # Sort unique winning 39-bit keys purely in C (exact deterministic output ordering).
    ordered = sorted(best)
    kinds = ACTION_KINDS
    ranks = ALL_RANKS
    tb_g = tb_map.__getitem__
    _sorted = sorted
    _tuple = tuple
    _tnew = tuple.__new__
    out: list[CanonicalAction] = [None] * len(ordered)  # type: ignore[list-item]
    ci = 0

    for ikey in ordered:
        ep = best[ikey]
        if ikey == 0:
            out[ci] = _tnew(CanonicalAction, (ci, ep, "PASS", "PASS", (), ("PASS", "PASS", ())))
            ci += 1
            continue

        ki = ikey >> 36
        ri = (ikey >> 32) & 15
        nc = (ikey >> 28) & 15
        k = kinds[ki]
        r = ranks[ri]
        rc = raw_list[ep][2]

        if nc == 5:
            if has_jokers and ki == 5 and ("SB" in rc or "HR" in rc):
                fc_l = [raw_to_str[c] for c in rc]
                fc_l.sort(key=tb_g)
            else:
                fc_l = _sorted(rc, key=tb_g)
            fc = _tuple(fc_l)
            if ki == 9:
                fc_l.sort()
                m = _tuple(fc_l)
            else:
                fc_l[0] = tok[fc_l[0]]
                fc_l[1] = tok[fc_l[1]]
                fc_l[2] = tok[fc_l[2]]
                fc_l[3] = tok[fc_l[3]]
                fc_l[4] = tok[fc_l[4]]
                fc_l.sort()
                m = _tuple(fc_l)
        elif nc == 6:
            fc_l = _sorted(rc, key=tb_g)
            fc = _tuple(fc_l)
            fc_l[0] = tok[fc_l[0]]
            fc_l[1] = tok[fc_l[1]]
            fc_l[2] = tok[fc_l[2]]
            fc_l[3] = tok[fc_l[3]]
            fc_l[4] = tok[fc_l[4]]
            fc_l[5] = tok[fc_l[5]]
            fc_l.sort()
            m = _tuple(fc_l)
        elif nc == 1:
            c0 = raw_to_str[rc[0]] if has_jokers else rc[0]
            fc = (c0,)
            m = (tok[c0],)
        elif nc == 2:
            c0, c1 = rc
            if has_jokers:
                c0 = raw_to_str[c0]
                c1 = raw_to_str[c1]
            fc = (c0, c1) if tb_map[c0] <= tb_map[c1] else (c1, c0)
            t0 = tok[fc[0]]
            t1 = tok[fc[1]]
            m = (t0, t1) if t0 <= t1 else (t1, t0)
        else:
            if has_jokers and ("SB" in rc or "HR" in rc):
                fc_l = [raw_to_str[c] for c in rc]
                fc_l.sort(key=tb_g)
            else:
                fc_l = _sorted(rc, key=tb_g)
            fc = _tuple(fc_l)
            for idx_c in range(nc):
                fc_l[idx_c] = tok[fc_l[idx_c]]
            fc_l.sort()
            m = _tuple(fc_l)

        out[ci] = _tnew(CanonicalAction, (ci, ep, k, r, fc, (k, r, m)))
        ci += 1

    return out


def match_human_action_to_canonical(
    kind: str,
    rank: str | None,
    cards: Sequence[str],
    level: str,
    hand_cards: Sequence[str],
    canonical_actions: Sequence[CanonicalAction],
    *,
    protected: frozenset[str] | None = None,
) -> int:
    """Match an observed human/expert action to its canonical index (or ``-1`` if not found)."""
    lvl = normalize_level(level)
    prot = compute_protected_cards(hand_cards, lvl) if protected is None else protected
    target_key = canonical_action_key(kind, rank, cards, lvl, prot)
    for ca in canonical_actions:
        if ca.key == target_key:
            return ca.canonical_idx
    return -1


__all__ = [
    "CanonicalAction",
    "canonical_action_key",
    "compute_protected_cards",
    "deduplicate_legal_actions",
    "infer_action_rank",
    "is_missing_rank",
    "match_human_action_to_canonical",
]
