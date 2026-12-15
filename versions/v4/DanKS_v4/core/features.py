"""Strictly relative-seat, zero-NewRet, NumPy-vectorized encoders for DanKS v4.

Seat perspective invariant:
  ALL multi-seat arrays are strictly actor-relative clockwise order
  ``(self=0, next_opp=1, partner=2, prev_opp=3)`` corresponding to absolute CW
  seats ``(my_seat + off) % 4``. Rotating all 4 seats and ``my_seat`` by any
  offset produces bit-identical tensors across every encoder in this module.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from DanKS_v4.core.canonical import CanonicalAction, infer_action_rank, is_missing_rank
from DanKS_v4.core.schema import (
    ACE_RANK_IDX,
    ACTION_COL_AFTER_CONTROL_CARDS,
    ACTION_COL_AFTER_PAIR_RANKS,
    ACTION_COL_AFTER_SINGLE_RANKS,
    ACTION_COL_AFTER_STRAIGHT_WINDOWS,
    ACTION_COL_AFTER_TOTAL,
    ACTION_COL_AFTER_TRIPLE_RANKS,
    ACTION_COL_AFTER_WILDS,
    ACTION_COL_BREAKS_ANY_NATURAL_BOMB,
    ACTION_COL_BREAKS_WILD_BOMB_OR_SF,
    ACTION_COL_BROKEN_NATURAL_BOMBS,
    ACTION_COL_CARD_COUNT,
    ACTION_COL_DELTA_PAIR_RANKS,
    ACTION_COL_DELTA_SINGLE_RANKS,
    ACTION_COL_DELTA_STRAIGHT_WINDOWS,
    ACTION_COL_DELTA_TRIPLE_RANKS,
    ACTION_COL_FEASIBLE_SF_AFTER,
    ACTION_COL_FEASIBLE_SF_BEFORE,
    ACTION_COL_FK_AFTER,
    ACTION_COL_FK_BEFORE,
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_BOMB_OVER_NONBOMB,
    ACTION_COL_IS_FINISHING,
    ACTION_COL_IS_FREE_LEAD_CTX,
    ACTION_COL_IS_PASS,
    ACTION_COL_IS_SAME_KIND_FOLLOW,
    ACTION_COL_LEN_EQ_NEXT,
    ACTION_COL_LEN_EQ_PARTNER,
    ACTION_COL_LEN_EQ_PREV,
    ACTION_COL_MONOTONIC_BEAT_KEY,
    ACTION_COL_NAT4_AFTER,
    ACTION_COL_NAT4_BEFORE,
    ACTION_COL_NAT5P_AFTER,
    ACTION_COL_NAT5P_BEFORE,
    ACTION_COL_NATURAL_SF_AFTER,
    ACTION_COL_NATURAL_SF_BEFORE,
    ACTION_COL_NEXT_LE2_PAIR,
    ACTION_COL_NONBOMB_WILD_WASTE,
    ACTION_COL_NORM_STRENGTH,
    ACTION_COL_ONLY_BOMB_RESPONSE,
    ACTION_COL_OPP_EQ1_FREE_SINGLE,
    ACTION_COL_PARTNER_EQ1_FREE_SINGLE,
    ACTION_COL_PARTNER_EQ1_NONPASS,
    ACTION_COL_PARTNER_EQ2_FREE_PAIR,
    ACTION_COL_SPENT_CONTROL_CARDS,
    ACTION_COL_WILDS_USED,
    ACTION_COL_WILD_BOMB4P_AFTER,
    ACTION_COL_WILD_BOMB4P_BEFORE,
    ACTION_DIM,
    ACTION_KIND_TO_IDX,
    ACTION_NORM_STRENGTH_LUT,
    ACTION_OFFSET_KIND_OH,
    ACTION_OFFSET_PLAYED_NAT,
    ACTION_OFFSET_RANK_LVL_OH,
    ALL_RANK_TO_IDX,
    BELIEF_CAT_MAT_BY_LEVEL,
    BJ_CARD_IDX,
    BOMB_KINDS,
    BOMB_KIND_INDICES,
    CARD_DIM,
    CARD_TO_IDX,
    FLUSH_WINDOW_MAT_BY_LEVEL_T,
    FULL_STATE_DIM,
    FULL_STATE_OFFSET_HANDS_LVL,
    FULL_STATE_OFFSET_HANDS_NAT,
    FULL_STATE_OFFSET_PARTNER_MODE,
    FULL_STATE_OFFSET_PUBLIC_SUMMARY,
    FULL_STATE_OFFSET_SEAT_STATS,
    HIST_COL_IS_BOMB_FAMILY,
    HIST_COL_IS_FREE_LEAD,
    HIST_COL_IS_PASS,
    HIST_COL_IS_VALID_EVENT,
    HIST_COL_REMAINING_AFTER,
    HIST_COL_SIZE,
    HIST_COL_WILDS_USED,
    HISTORY_DIM,
    HISTORY_LEN,
    IDX_TO_CARD,
    IS_BOMB_KIND_LUT,
    KIND_BOMB_IDX,
    KIND_FOUR_KINGS_IDX,
    KIND_PAIR_IDX,
    KIND_PASS_IDX,
    KIND_SINGLE_IDX,
    KIND_STRAIGHT_FLUSH_IDX,
    KIND_STRAIGHT_IDX,
    KIND_STRAIGHT_PAIR_IDX,
    KIND_STRAIGHT_TRIPLE_IDX,
    KIND_TRIPLE_IDX,
    KIND_TRIPLE_PLUS_IDX,
    LAST_PLAYER_TO_IDX,
    LEVEL_PERMS,
    LEVEL_RANK_STRENGTH,
    PASS_RANK_IDX,
    PRIVILEGED_PER_SEAT_STATS_DIM,
    RJ_CARD_IDX,
    SEAT_PASS_VOID_DIM,
    SEAT_STAT_DIM,
    SEQUENCE_KINDS,
    STATE_COL_ANY_OPP_EQ1,
    STATE_COL_ANY_OPP_LE2,
    STATE_COL_CURRENT_SIZE,
    STATE_COL_HAND_SIZE,
    STATE_COL_IS_FREE_LEAD,
    STATE_COL_LAST_TEAM_PLAY_WAS_BOMB,
    STATE_COL_MY_WILD_COUNT,
    STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY,
    STATE_COL_OPP_CONSEC_CONTROLS,
    STATE_COL_PARTNER_LE2,
    STATE_COL_TEAM_CONSEC_PASSES,
    STATE_COL_TOTAL_PLAYED,
    STATE_DIM,
    STATE_OFFSET_CURRENT_CARDS,
    STATE_OFFSET_CURRENT_KIND,
    STATE_OFFSET_CURRENT_RANK,
    STATE_OFFSET_FIRST_FINISHER,
    STATE_OFFSET_LAST_PLAYER,
    STATE_OFFSET_LEVEL_OH,
    STATE_OFFSET_LOW_COUNTS,
    STATE_OFFSET_MY_HAND_LVL,
    STATE_OFFSET_MY_HAND_NAT,
    STATE_OFFSET_PASS_VOID,
    STATE_OFFSET_PLAYED_OTHERS,
    STATE_OFFSET_PRESSURE,
    STATE_OFFSET_PUBLIC_COUNTS,
    STATE_OFFSET_SEAT_STATS,
    STATE_OFFSET_UNSEEN_LVL,
    STATE_OFFSET_UNSEEN_NAT,
    STATE_PUBLIC_SUMMARY_OFFSET,
    STRAIGHT_WINDOW_RANK_MAT_T,
    level_to_idx,
    normalize_card,
    normalize_kind,
    normalize_level,
    normalize_rank,
    wild_card_idx,
)

_COMBO_KIND_INDICES: frozenset[int] = frozenset(
    {
        KIND_TRIPLE_IDX,
        KIND_TRIPLE_PLUS_IDX,
        KIND_STRAIGHT_IDX,
        KIND_STRAIGHT_PAIR_IDX,
        KIND_STRAIGHT_TRIPLE_IDX,
    }
)


def cards_to_count_vec(
    cards: Sequence[str] | np.ndarray,
    *,
    dtype: np.dtype[Any] | type = np.float32,
) -> np.ndarray:
    """Convert a sequence of card labels or a ``(54,)`` count array to a ``(54,)`` vector."""
    if isinstance(cards, np.ndarray):
        if cards.shape != (CARD_DIM,):
            raise ValueError(f"expected card vector shape ({CARD_DIM},), got {cards.shape}")
        return cards.astype(dtype, copy=False)
    vec = np.zeros(CARD_DIM, dtype=dtype)
    c2i = CARD_TO_IDX
    for c in cards:
        idx = c2i.get(c)
        if idx is None:
            idx = c2i[normalize_card(c)]
        vec[idx] += 1
    return vec


def _parse_last_player_rel(last_player_rel: int | str | None, is_free_lead: bool) -> int:
    """Map relative trick leader into 5-way one-hot index ``0=none, 1=self, 2=next, 3=partner, 4=prev``."""
    if is_free_lead or last_player_rel is None:
        return 0
    if isinstance(last_player_rel, str):
        key = last_player_rel.strip().lower()
        if key not in LAST_PLAYER_TO_IDX:
            raise ValueError(f"invalid last_player_rel string: {last_player_rel!r}")
        return LAST_PLAYER_TO_IDX[key]
    if isinstance(last_player_rel, (int, np.integer)):
        val = int(last_player_rel)
        if val < 0:
            return 0
        if 0 <= val <= 3:
            return val + 1
    raise ValueError(f"invalid last_player_rel: {last_player_rel!r}")


def _count_vec_to_cards(vec: np.ndarray) -> list[str]:
    """Reconstruct canonical card labels from a non-negative integer ``(54,)`` count array."""
    cards: list[str] = []
    for idx in np.flatnonzero(vec > 0):
        raw_cnt = float(vec[idx])
        cnt = int(round(raw_cnt))
        if cnt < 0 or abs(raw_cnt - cnt) > 1e-4:
            raise ValueError(f"current_cards ndarray must contain non-negative integer counts, got {raw_cnt!r}")
        cards.extend([IDX_TO_CARD[int(idx)]] * cnt)
    return cards


def _parse_played_by_rel_seat(
    played_by_rel_seat: np.ndarray | Sequence[Any],
    played_by_self: Sequence[str] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(played_rel_4x54, total_played_54)`` in float32.

    Strict contract (eliminates silent unseen-card corruption):
      - Either pass 4 relative seats ``[self, next_opp, partner, prev_opp]`` (shape ``(4, 54)``
        or 4 card lists) with ``played_by_self=None``, OR
      - Pass 3 relative seats ``[next_opp, partner, prev_opp]`` (shape ``(3, 54)`` or 3 card lists)
        together with explicit ``played_by_self``.
    """
    if isinstance(played_by_rel_seat, np.ndarray):
        if played_by_rel_seat.shape == (4, CARD_DIM):
            if played_by_self is not None:
                raise ValueError(
                    "played_by_self must be None when played_by_rel_seat already provides 4 seats "
                    "[self, next_opp, partner, prev_opp]"
                )
            p4 = played_by_rel_seat.astype(np.float32, copy=False)
            return p4, p4.sum(axis=0)
        if played_by_rel_seat.shape == (3, CARD_DIM):
            if played_by_self is None:
                raise ValueError(
                    "played_by_self is required when played_by_rel_seat only provides 3 seats "
                    "[next_opp, partner, prev_opp]"
                )
            p0 = cards_to_count_vec(played_by_self, dtype=np.float32)
            p3 = played_by_rel_seat.astype(np.float32, copy=False)
            p4 = np.concatenate([p0[None, :], p3], axis=0)
            return p4, p4.sum(axis=0)
        raise ValueError(
            f"played_by_rel_seat ndarray must have shape (4, {CARD_DIM}) or (3, {CARD_DIM}), "
            f"got {played_by_rel_seat.shape}"
        )

    n_rows = len(played_by_rel_seat)
    if n_rows == 4:
        if played_by_self is not None:
            raise ValueError(
                "played_by_self must be None when played_by_rel_seat already provides 4 seats "
                "[self, next_opp, partner, prev_opp]"
            )
        p4 = np.stack([cards_to_count_vec(row, dtype=np.float32) for row in played_by_rel_seat], axis=0)
        return p4, p4.sum(axis=0)
    if n_rows == 3:
        if played_by_self is None:
            raise ValueError(
                "played_by_self is required when played_by_rel_seat only provides 3 seats "
                "[next_opp, partner, prev_opp]"
            )
        p0 = cards_to_count_vec(played_by_self, dtype=np.float32)
        p3 = np.stack([cards_to_count_vec(row, dtype=np.float32) for row in played_by_rel_seat], axis=0)
        p4 = np.concatenate([p0[None, :], p3], axis=0)
        return p4, p4.sum(axis=0)
    raise ValueError(f"played_by_rel_seat must have 3 or 4 seat entries, got {n_rows}")


def _extract_event_rel_seat(ev: dict[str, Any], my_seat: int) -> int:
    if "rel_seat" in ev and ev["rel_seat"] is not None:
        return int(ev["rel_seat"]) % 4
    if "rel_pos" in ev and ev["rel_pos"] is not None:
        return int(ev["rel_pos"]) % 4
    if "player" in ev and ev["player"] is not None:
        return (int(ev["player"]) - my_seat) % 4
    if "pos" in ev and ev["pos"] is not None:
        return (int(ev["pos"]) - my_seat) % 4
    raise KeyError(f"history event missing actor seat key: {ev!r}")


def _bomb_beat_key(kind: str, size: int, lvl_strength: int, nat_rank_idx: int) -> tuple[int, int, int]:
    """Exact Guandan bomb comparison key matching ``guandan.engine.python_rules._bomb_key``."""
    if kind == "FourKings":
        return (100, 0, 0)
    if kind == "StraightFlush":
        return (70, 0, nat_rank_idx)
    if size >= 6:
        return (80 + min(size, 10), size, lvl_strength)
    if size == 5:
        return (60, 5, lvl_strength)
    return (50, size, lvl_strength)


def _can_beat_play(
    cur_kind: str,
    cur_size: int,
    cur_lvl_str: int,
    cur_nat_idx: int,
    prev_kind: str,
    prev_size: int,
    prev_lvl_str: int,
    prev_nat_idx: int,
) -> bool:
    """Return True iff ``cur`` can legally beat ``prev`` under Guandan rules."""
    cur_is_bomb = cur_kind in BOMB_KINDS
    prev_is_bomb = prev_kind in BOMB_KINDS
    if cur_is_bomb:
        if not prev_is_bomb:
            return True
        return _bomb_beat_key(cur_kind, cur_size, cur_lvl_str, cur_nat_idx) > _bomb_beat_key(
            prev_kind, prev_size, prev_lvl_str, prev_nat_idx
        )
    if prev_is_bomb:
        return False
    if cur_kind != prev_kind or cur_size != prev_size:
        return False
    if cur_kind in SEQUENCE_KINDS:
        return cur_nat_idx > prev_nat_idx
    return cur_lvl_str > prev_lvl_str


def _encode_history_and_persistent_state(
    my_seat: int,
    lvl: str,
    lvl_idx: int,
    w_idx: int,
    public_counts_rel: Sequence[int],
    played_rel_4x54: np.ndarray,
    history_events: Sequence[dict[str, Any]],
    first_finisher_rel: int | None,
    state: np.ndarray,
) -> np.ndarray:
    """Populate schema v2 persistent state slices ``state[506:582]`` and return right-aligned ``[64, 38]`` history.

    - Processes ALL events in ``history_events`` for persistent per-seat stats (``[511:559]``),
      pass-void counters (``[559:575]``), and momentum/pressure flags (``[575:582]``).
    - Reconstructs exact ``remaining_after`` backward from ``public_counts_rel`` whenever an event
      omits explicit ``remaining_after``, ensuring exact parity even on truncated history tails.
    - Right-aligns the most recent ``HISTORY_LEN=64`` events into ``[64, 38]`` with ``is_valid_event=1.0``.
    """
    hist = np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    total_ev = len(history_events)

    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    lvl_rank_row = LEVEL_RANK_STRENGTH[lvl_idx]

    rel_seats: list[int] = [0] * total_ev
    kind_idxs: list[int] = [0] * total_ev
    raw_rank_idxs: list[int] = [PASS_RANK_IDX] * total_ev
    sizes: list[int] = [0] * total_ev
    fl_flags: list[bool] = [False] * total_ev
    wilds_list: list[int] = [0] * total_ev
    rem_explicit: list[int | None] = [None] * total_ev

    has_all_explicit_fl = all(
        ("is_free_lead" in ev or "free_lead_before" in ev) for ev in history_events
    )

    last_play_rel: int | None = None
    last_play_kind: str | None = None
    last_play_size: int = 0
    last_play_lvl_str: int = -1
    last_play_nat_idx: int = -1
    consec_passes = 0

    for idx_ev, ev in enumerate(history_events):
        rel_s = _extract_event_rel_seat(ev, my_seat)
        raw_k = ev["combo_name"] if "combo_name" in ev else ev["kind"]
        k = normalize_kind(raw_k)
        k_idx = k2i[k]
        rel_seats[idx_ev] = rel_s
        kind_idxs[idx_ev] = k_idx

        rem_val = ev.get("remaining_after")
        if rem_val is not None:
            rv = int(rem_val)
            rem_explicit[idx_ev] = 0 if rv < 0 else (27 if rv > 27 else rv)

        if k_idx == KIND_PASS_IDX:
            raw_rank_idxs[idx_ev] = PASS_RANK_IDX
            sizes[idx_ev] = 0
            fl_flags[idx_ev] = False
            wilds_list[idx_ev] = 0
            consec_passes += 1
        else:
            cards = ev.get("cards") or ()
            size = int(ev.get("size", len(cards)))
            raw_r = ev.get("rank")
            if is_missing_rank(raw_r):
                norm_r = infer_action_rank(k, cards, lvl)
            else:
                norm_r = normalize_rank(raw_r)
            nat_idx = r2i[norm_r]
            lvl_str = int(lvl_rank_row[nat_idx])

            if has_all_explicit_fl:
                ev_fl = bool(ev["is_free_lead"]) if "is_free_lead" in ev else bool(ev["free_lead_before"])
            elif "is_free_lead" in ev or "free_lead_before" in ev:
                ev_fl = bool(ev["is_free_lead"]) if "is_free_lead" in ev else bool(ev["free_lead_before"])
            else:
                if idx_ev == 0 or last_play_rel is None or last_play_kind is None:
                    ev_fl = True
                elif consec_passes >= 3:
                    ev_fl = True
                elif consec_passes > 0 and rel_s == last_play_rel:
                    ev_fl = True
                elif not _can_beat_play(
                    k,
                    size,
                    lvl_str,
                    nat_idx,
                    last_play_kind,
                    last_play_size,
                    last_play_lvl_str,
                    last_play_nat_idx,
                ):
                    ev_fl = True
                else:
                    ev_fl = False

            if not has_all_explicit_fl:
                last_play_rel = rel_s
                last_play_kind = k
                last_play_size = size
                last_play_lvl_str = lvl_str
                last_play_nat_idx = nat_idx
                consec_passes = 0

            wu_raw = ev.get("wilds_used")
            if wu_raw is not None:
                wu = int(wu_raw)
            else:
                wu = 0
                for c in cards:
                    ci = c2i.get(c)
                    if ci is None:
                        ci = c2i[normalize_card(c)]
                    if ci == w_idx:
                        wu += 1

            raw_rank_idxs[idx_ev] = nat_idx
            sizes[idx_ev] = size
            fl_flags[idx_ev] = ev_fl
            wilds_list[idx_ev] = wu

    # Exact backward reconstruction of remaining_after (honors explicit values when present).
    rem_after: list[int] = [0] * total_ev
    cur_cnt = [max(0, min(27, int(public_counts_rel[r]))) for r in range(4)]
    for i in range(total_ev - 1, -1, -1):
        rs = rel_seats[i]
        ex = rem_explicit[i]
        if ex is not None:
            rem_i = ex
            cur_cnt[rs] = rem_i
        else:
            rem_i = cur_cnt[rs]
        rem_after[i] = rem_i
        if kind_idxs[i] != KIND_PASS_IDX:
            nxt = cur_cnt[rs] + sizes[i]
            cur_cnt[rs] = 27 if nxt > 27 else nxt

    # 1. first_finisher_rel one-hot [506:511]
    if first_finisher_rel is not None:
        if isinstance(first_finisher_rel, bool):
            raise ValueError(f"invalid first_finisher_rel: {first_finisher_rel!r}")
        eff_ff = int(first_finisher_rel)
        if eff_ff < -1 or eff_ff > 3:
            raise ValueError(
                f"first_finisher_rel must be in -1..3 or None, got {first_finisher_rel!r}"
            )
    else:
        zero_seats = [r for r in range(4) if int(public_counts_rel[r]) == 0]
        eff_ff = -1
        if zero_seats:
            zero_set = set(zero_seats)
            for i in range(total_ev):
                if kind_idxs[i] != KIND_PASS_IDX and rem_after[i] == 0 and rel_seats[i] in zero_set:
                    eff_ff = rel_seats[i]
                    break
            if eff_ff < 0 and len(zero_seats) == 1:
                eff_ff = zero_seats[0]
    state[STATE_OFFSET_FIRST_FINISHER + (0 if eff_ff < 0 else 1 + eff_ff)] = 1.0

    # 2. Persistent full-history seat stats [511:559], pass-void [559:575], and pressure [575:582]
    play_actions = [0, 0, 0, 0]
    pass_actions = [0, 0, 0, 0]
    free_leads_taken = [0, 0, 0, 0]
    single_plays = [0, 0, 0, 0]
    pair_plays = [0, 0, 0, 0]
    triple_or_3p2_plays = [0, 0, 0, 0]
    seq_plays = [0, 0, 0, 0]
    bomb4_plays = [0, 0, 0, 0]
    bomb5p_plays = [0, 0, 0, 0]
    sf_plays = [0, 0, 0, 0]
    fk_plays = [0, 0, 0, 0]

    pass_on_single = [0, 0, 0, 0]
    pass_on_pair = [0, 0, 0, 0]
    pass_on_combo = [0, 0, 0, 0]
    pass_on_bomb = [0, 0, 0, 0]

    active_kind = KIND_PASS_IDX
    opp_consec_controls = 0
    team_consec_passes = 0
    opp_cards_since_team_play = 0
    last_team_play_was_bomb = 0

    for i in range(total_ev):
        rs = rel_seats[i]
        ki = kind_idxs[i]
        is_our_team = rs == 0 or rs == 2
        if ki == KIND_PASS_IDX:
            pass_actions[rs] += 1
            if is_our_team:
                team_consec_passes += 1
            if active_kind == KIND_SINGLE_IDX:
                pass_on_single[rs] += 1
            elif active_kind == KIND_PAIR_IDX:
                pass_on_pair[rs] += 1
            elif active_kind in _COMBO_KIND_INDICES:
                pass_on_combo[rs] += 1
            elif active_kind in BOMB_KIND_INDICES:
                pass_on_bomb[rs] += 1
        else:
            sz = sizes[i]
            play_actions[rs] += 1
            if fl_flags[i]:
                free_leads_taken[rs] += 1
            if ki == KIND_SINGLE_IDX:
                single_plays[rs] += 1
            elif ki == KIND_PAIR_IDX:
                pair_plays[rs] += 1
            elif ki == KIND_TRIPLE_IDX or ki == KIND_TRIPLE_PLUS_IDX:
                triple_or_3p2_plays[rs] += 1
            elif (
                ki == KIND_STRAIGHT_IDX
                or ki == KIND_STRAIGHT_PAIR_IDX
                or ki == KIND_STRAIGHT_TRIPLE_IDX
            ):
                seq_plays[rs] += 1
            elif ki == KIND_BOMB_IDX:
                if sz == 4:
                    bomb4_plays[rs] += 1
                elif sz >= 5:
                    bomb5p_plays[rs] += 1
            elif ki == KIND_STRAIGHT_FLUSH_IDX:
                sf_plays[rs] += 1
            elif ki == KIND_FOUR_KINGS_IDX:
                fk_plays[rs] += 1

            active_kind = ki
            if is_our_team:
                opp_consec_controls = 0
                team_consec_passes = 0
                opp_cards_since_team_play = 0
                last_team_play_was_bomb = 1 if (ki in BOMB_KIND_INDICES) else 0
            else:
                opp_consec_controls += 1
                opp_cards_since_team_play += sz

    for rel_s in range(4):
        sb = STATE_OFFSET_SEAT_STATS + rel_s * SEAT_STAT_DIM
        state[sb + 0] = np.float32(play_actions[rel_s]) / np.float32(20.0)
        state[sb + 1] = np.float32(pass_actions[rel_s]) / np.float32(20.0)
        state[sb + 2] = np.float32(free_leads_taken[rel_s]) / np.float32(10.0)
        state[sb + 3] = np.float32(single_plays[rel_s]) / np.float32(15.0)
        state[sb + 4] = np.float32(pair_plays[rel_s]) / np.float32(10.0)
        state[sb + 5] = np.float32(triple_or_3p2_plays[rel_s]) * np.float32(0.125)
        state[sb + 6] = np.float32(seq_plays[rel_s]) / np.float32(6.0)
        state[sb + 7] = np.float32(bomb4_plays[rel_s]) * np.float32(0.25)
        state[sb + 8] = np.float32(bomb5p_plays[rel_s]) * np.float32(0.25)
        state[sb + 9] = np.float32(sf_plays[rel_s]) * np.float32(0.5)
        state[sb + 10] = np.float32(fk_plays[rel_s])
        state[sb + 11] = played_rel_4x54[rel_s, w_idx] * np.float32(0.5)

        pb = STATE_OFFSET_PASS_VOID + rel_s * SEAT_PASS_VOID_DIM
        state[pb + 0] = np.float32(pass_on_single[rel_s]) * np.float32(0.125)
        state[pb + 1] = np.float32(pass_on_pair[rel_s]) * np.float32(0.125)
        state[pb + 2] = np.float32(pass_on_combo[rel_s]) * np.float32(0.125)
        state[pb + 3] = np.float32(pass_on_bomb[rel_s]) * np.float32(0.25)

    next_cnt = int(public_counts_rel[1])
    partner_cnt = int(public_counts_rel[2])
    prev_cnt = int(public_counts_rel[3])
    state[STATE_COL_OPP_CONSEC_CONTROLS] = np.float32(opp_consec_controls) * np.float32(0.125)
    state[STATE_COL_TEAM_CONSEC_PASSES] = np.float32(team_consec_passes) / np.float32(6.0)
    state[STATE_COL_OPP_CARDS_SINCE_TEAM_PLAY] = np.float32(opp_cards_since_team_play) / np.float32(20.0)
    state[STATE_COL_LAST_TEAM_PLAY_WAS_BOMB] = np.float32(last_team_play_was_bomb)
    state[STATE_COL_ANY_OPP_LE2] = 1.0 if ((1 <= next_cnt <= 2) or (1 <= prev_cnt <= 2)) else 0.0
    state[STATE_COL_ANY_OPP_EQ1] = 1.0 if (next_cnt == 1 or prev_cnt == 1) else 0.0
    state[STATE_COL_PARTNER_LE2] = 1.0 if (1 <= partner_cnt <= 2) else 0.0

    # 3. Right-aligned recent history [64, 38]
    if total_ev > 0:
        start_idx = max(0, total_ev - HISTORY_LEN)
        win_len = total_ev - start_idx
        row_offset = HISTORY_LEN - win_len
        for j in range(win_len):
            idx = start_idx + j
            row = row_offset + j
            rs = rel_seats[idx]
            ki = kind_idxs[idx]
            is_pass = ki == KIND_PASS_IDX
            r_lvl_idx = PASS_RANK_IDX if is_pass else int(lvl_rank_row[raw_rank_idxs[idx]])

            hist[row, rs] = 1.0
            hist[row, 4 + ki] = 1.0
            hist[row, 15 + r_lvl_idx] = 1.0
            hist[row, HIST_COL_SIZE] = np.float32(sizes[idx]) / np.float32(10.0)
            hist[row, HIST_COL_IS_PASS] = 1.0 if is_pass else 0.0
            hist[row, HIST_COL_IS_BOMB_FAMILY] = 1.0 if (ki in BOMB_KIND_INDICES) else 0.0
            hist[row, HIST_COL_IS_FREE_LEAD] = 1.0 if fl_flags[idx] else 0.0
            hist[row, HIST_COL_WILDS_USED] = np.float32(wilds_list[idx]) * np.float32(0.5)
            hist[row, HIST_COL_REMAINING_AFTER] = np.float32(rem_after[idx]) / np.float32(27.0)
            hist[row, HIST_COL_IS_VALID_EVENT] = 1.0

    return hist


def encode_public_state(
    my_seat: int,
    level: str,
    my_hand: Sequence[str] | np.ndarray,
    public_counts_rel: Sequence[int],
    played_by_rel_seat: np.ndarray | Sequence[Any],
    current_kind: str | None,
    current_rank: str | None,
    current_size: int,
    current_cards: Sequence[str] | np.ndarray | None,
    last_player_rel: int | str | None,
    history_events: Sequence[dict[str, Any]],
    *,
    played_by_self: Sequence[str] | np.ndarray | None = None,
    first_finisher_rel: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode strictly relative-seat public state (``[582]``) and right-aligned history (``[64, 38]``).

    Zero ``NewRet`` features, zero hand-crafted heuristics, pure objective card & game state.
    """
    seat = int(my_seat)
    if not (0 <= seat <= 3):
        raise ValueError(f"my_seat must be in 0..3, got {my_seat!r}")
    if len(public_counts_rel) != 4:
        raise ValueError(f"public_counts_rel must have length 4, got {len(public_counts_rel)}")

    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    perm = LEVEL_PERMS[lvl_idx]
    w_idx = wild_card_idx(lvl_idx)

    my_hand_54 = cards_to_count_vec(my_hand, dtype=np.float32)
    played_rel_4x54, total_played_54 = _parse_played_by_rel_seat(
        played_by_rel_seat,
        played_by_self=played_by_self,
    )
    played_others_3x54 = played_rel_4x54[1:4]
    if (
        float(my_hand_54.min()) < -1e-6
        or float(played_rel_4x54.min()) < -1e-6
        or float(total_played_54.min()) < -1e-6
    ):
        raise ValueError("double-deck conservation violated in encode_public_state: negative card counts")
    raw_unseen = 2.0 - my_hand_54 - total_played_54
    min_unseen = float(raw_unseen.min())
    max_unseen = float(raw_unseen.max())
    if min_unseen < -1e-6 or max_unseen > 2.0 + 1e-6:
        raise ValueError(
            f"double-deck conservation violated in encode_public_state: "
            f"2 - my_hand - total_played out of [0, 2] (min={min_unseen:.4f}, max={max_unseen:.4f})"
        )
    unseen_54 = np.clip(raw_unseen, 0.0, 2.0)

    state = np.zeros(STATE_DIM, dtype=np.float32)
    state[STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + CARD_DIM] = my_hand_54 * 0.5
    state[STATE_OFFSET_MY_HAND_LVL : STATE_OFFSET_MY_HAND_LVL + CARD_DIM] = my_hand_54[perm] * 0.5
    state[STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + CARD_DIM] = unseen_54 * 0.5
    state[STATE_OFFSET_UNSEEN_LVL : STATE_OFFSET_UNSEEN_LVL + CARD_DIM] = unseen_54[perm] * 0.5
    state[STATE_OFFSET_PLAYED_OTHERS : STATE_OFFSET_PLAYED_OTHERS + 3 * CARD_DIM] = (
        played_others_3x54.reshape(-1) * 0.5
    )

    norm_ck = normalize_kind(current_kind)
    cur_sz = int(current_size or 0)
    is_free_lead = (norm_ck == "PASS") or (cur_sz <= 0)

    if is_free_lead:
        state[STATE_OFFSET_CURRENT_KIND + KIND_PASS_IDX] = 1.0
        state[STATE_OFFSET_CURRENT_RANK + PASS_RANK_IDX] = 1.0
        state[STATE_COL_CURRENT_SIZE] = 0.0
        state[STATE_COL_IS_FREE_LEAD] = 1.0
        state[STATE_OFFSET_LAST_PLAYER + 0] = 1.0
    else:
        cur_cards_54: np.ndarray | None = None
        if current_cards is not None:
            cur_cards_54 = cards_to_count_vec(current_cards, dtype=np.float32)
            state[STATE_OFFSET_CURRENT_CARDS : STATE_OFFSET_CURRENT_CARDS + CARD_DIM] = cur_cards_54 * 0.5
        state[STATE_OFFSET_CURRENT_KIND + ACTION_KIND_TO_IDX[norm_ck]] = 1.0
        if is_missing_rank(current_rank):
            if current_cards is None:
                raise ValueError(
                    f"current_rank is missing ({current_rank!r}) on non-free-lead turn "
                    f"(kind={norm_ck!r}) and current_cards is None"
                )
            if isinstance(current_cards, np.ndarray):
                assert cur_cards_54 is not None
                inferred_cards = _count_vec_to_cards(cur_cards_54)
            else:
                inferred_cards = list(current_cards)
            if not inferred_cards:
                raise ValueError(
                    f"current_rank is missing ({current_rank!r}) on non-free-lead turn "
                    f"(kind={norm_ck!r}) and current_cards is empty"
                )
            norm_cr = infer_action_rank(norm_ck, inferred_cards, lvl)
        else:
            norm_cr = normalize_rank(current_rank)
            if norm_cr == "PASS":
                raise ValueError(f"invalid PASS rank for non-free-lead turn (kind={norm_ck!r})")
        cr_lvl_idx = int(LEVEL_RANK_STRENGTH[lvl_idx, ALL_RANK_TO_IDX[norm_cr]])
        state[STATE_OFFSET_CURRENT_RANK + cr_lvl_idx] = 1.0
        state[STATE_COL_CURRENT_SIZE] = float(cur_sz) / 10.0
        state[STATE_COL_IS_FREE_LEAD] = 0.0
        lp_idx = _parse_last_player_rel(last_player_rel, is_free_lead=False)
        state[STATE_OFFSET_LAST_PLAYER + lp_idx] = 1.0

    for rel_s in range(4):
        cnt = int(public_counts_rel[rel_s])
        state[STATE_OFFSET_PUBLIC_COUNTS + rel_s] = float(cnt) / 27.0
        if 0 <= cnt <= 4:
            state[STATE_OFFSET_LOW_COUNTS + rel_s * 5 + cnt] = 1.0

    state[STATE_OFFSET_LEVEL_OH + lvl_idx] = 1.0
    state[STATE_COL_MY_WILD_COUNT] = float(my_hand_54[w_idx]) * 0.5
    state[STATE_COL_TOTAL_PLAYED] = float(total_played_54.sum()) / 108.0
    state[STATE_COL_HAND_SIZE] = float(my_hand_54.sum()) / 27.0

    hist = _encode_history_and_persistent_state(
        seat,
        lvl,
        lvl_idx,
        w_idx,
        public_counts_rel,
        played_rel_4x54,
        history_events,
        first_finisher_rel,
        state,
    )
    return state, hist


def encode_actions_vectorized(
    my_hand_54: np.ndarray | Sequence[str],
    level: str,
    canonical_actions: Sequence[CanonicalAction],
    public_counts_rel: Sequence[int],
    current_kind: str | None,
) -> np.ndarray:
    """Strictly NumPy-vectorized objective action feature encoder returning ``[N, 128]`` float32.

    Drops redundant ``played_lvl``/``after_nat``/``after_lvl`` slices (reconstructed on GPU) and
    encodes exact ``played_nat``, kind/rank/strength/monotonic beat key, natural & wild-assisted
    bomb/SF preservation deltas, post-play hand-structure deltas, control-card tracking, and
    endgame tactical context indicators.
    """
    n = len(canonical_actions)
    if n == 0:
        return np.zeros((0, ACTION_DIM), dtype=np.float32)
    if len(public_counts_rel) != 4:
        raise ValueError(f"public_counts_rel must have length 4, got {len(public_counts_rel)}")

    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    w_idx = wild_card_idx(lvl_idx)
    w_mat_t = FLUSH_WINDOW_MAT_BY_LEVEL_T[lvl_idx]

    hand_54 = cards_to_count_vec(my_hand_54, dtype=np.int64)

    # Single tight index extraction pass (no NumPy / bomb / flush computation per action).
    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    kind_list: list[int] = []
    rank_list: list[int] = []
    flat_indices: list[int] = []
    append_k = kind_list.append
    append_r = rank_list.append
    append_f = flat_indices.append

    for i, act in enumerate(canonical_actions):
        append_k(k2i[act.kind])
        append_r(r2i[act.rank])
        if act.cards:
            base = i * CARD_DIM
            for c in act.cards:
                append_f(base + c2i[c])

    kind_idxs = np.array(kind_list, dtype=np.int64)
    raw_rank_idxs = np.array(rank_list, dtype=np.int64)

    if flat_indices:
        played_mat = np.bincount(
            np.asarray(flat_indices, dtype=np.int64),
            minlength=n * CARD_DIM,
        ).reshape(n, CARD_DIM)
    else:
        played_mat = np.zeros((n, CARD_DIM), dtype=np.int64)

    after_mat = hand_54[None, :] - played_mat
    if after_mat.min() < 0:
        bad_row = int(np.argmax(np.any(after_mat < 0, axis=1)))
        raise ValueError(
            f"canonical action {bad_row} ({canonical_actions[bad_row]}) uses cards not in my_hand_54"
        )

    out = np.zeros((n, ACTION_DIM), dtype=np.float32)

    # 1. Played cards in natural 54-card coordinate (0..53)
    played_view = out[:, ACTION_OFFSET_PLAYED_NAT : ACTION_OFFSET_PLAYED_NAT + CARD_DIM]
    played_view[:] = played_mat
    played_view *= 0.5

    # 2. Vectorized kind & level-aligned rank one-hot, normalized strength, and monotonic beat key
    rows = np.arange(n, dtype=np.int64)
    lvl_rank_idxs = LEVEL_RANK_STRENGTH[lvl_idx, raw_rank_idxs]
    norm_str = ACTION_NORM_STRENGTH_LUT[lvl_idx, kind_idxs, raw_rank_idxs]
    out[rows, ACTION_OFFSET_KIND_OH + kind_idxs] = 1.0
    out[rows, ACTION_OFFSET_RANK_LVL_OH + lvl_rank_idxs] = 1.0
    out[:, ACTION_COL_NORM_STRENGTH] = norm_str

    is_pass = kind_idxs == KIND_PASS_IDX
    non_pass = ~is_pass
    card_counts = played_mat.sum(axis=1)
    after_totals = int(hand_54.sum()) - card_counts
    wilds_used = played_mat[:, w_idx]
    after_wilds = after_mat[:, w_idx]
    is_bomb_family = IS_BOMB_KIND_LUT[kind_idxs]
    is_finishing = after_totals == 0

    lvl_rank_div14 = lvl_rank_idxs.astype(np.float32) / np.float32(14.0)
    raw_rank_div14 = raw_rank_idxs.astype(np.float32) / np.float32(14.0)
    beat_key = np.zeros(n, dtype=np.float32)
    nonbomb_play = non_pass & (~is_bomb_family)
    if np.any(nonbomb_play):
        beat_key[nonbomb_play] = np.float32(0.05) + np.float32(0.35) * norm_str[nonbomb_play]
    is_bomb = kind_idxs == KIND_BOMB_IDX
    if np.any(is_bomb):
        b4 = is_bomb & (card_counts <= 4)
        b5 = is_bomb & (card_counts == 5)
        b6 = is_bomb & (card_counts == 6)
        b7 = is_bomb & (card_counts == 7)
        b8 = is_bomb & (card_counts >= 8)
        if np.any(b4):
            beat_key[b4] = np.float32(0.45) + np.float32(0.08) * lvl_rank_div14[b4]
        if np.any(b5):
            beat_key[b5] = np.float32(0.55) + np.float32(0.08) * lvl_rank_div14[b5]
        if np.any(b6):
            beat_key[b6] = np.float32(0.76) + np.float32(0.06) * lvl_rank_div14[b6]
        if np.any(b7):
            beat_key[b7] = np.float32(0.83) + np.float32(0.05) * lvl_rank_div14[b7]
        if np.any(b8):
            beat_key[b8] = np.float32(0.90) + np.float32(0.05) * lvl_rank_div14[b8]
    is_sf = kind_idxs == KIND_STRAIGHT_FLUSH_IDX
    if np.any(is_sf):
        beat_key[is_sf] = np.float32(0.66) + np.float32(0.08) * raw_rank_div14[is_sf]
    is_fk = kind_idxs == KIND_FOUR_KINGS_IDX
    if np.any(is_fk):
        beat_key[is_fk] = np.float32(1.0)
    out[:, ACTION_COL_MONOTONIC_BEAT_KEY] = beat_key

    out[:, ACTION_COL_CARD_COUNT] = card_counts * np.float32(0.125)
    out[:, ACTION_COL_WILDS_USED] = wilds_used * np.float32(0.5)
    out[:, ACTION_COL_IS_PASS] = is_pass
    out[:, ACTION_COL_IS_BOMB_FAMILY] = is_bomb_family
    out[:, ACTION_COL_IS_FINISHING] = is_finishing

    # 3. Vectorized natural & wild-assisted bomb counts BEFORE & AFTER + broken_natural_bombs
    before_wilds = int(hand_54[w_idx])
    before_rank_cnt = hand_54[:52].reshape(4, 13).sum(axis=0)  # (13,)
    if before_wilds:
        before_rank_cnt[lvl_idx] -= before_wilds
    nat_4_before = float(np.count_nonzero(before_rank_cnt == 4))
    nat_5p_before = float(np.count_nonzero(before_rank_cnt >= 5))
    fk_before = 1 if (hand_54[BJ_CARD_IDX] == 2 and hand_54[RJ_CARD_IDX] == 2) else 0

    after_rank_cnt = after_mat[:, :52].reshape(n, 4, 13).sum(axis=1)  # (N, 13)
    if before_wilds:
        after_rank_cnt[:, lvl_idx] -= after_wilds

    nat_4_after = (after_rank_cnt == 4).sum(axis=1)
    nat_5p_after = (after_rank_cnt >= 5).sum(axis=1)
    fk_after = (after_mat[:, BJ_CARD_IDX] == 2) & (after_mat[:, RJ_CARD_IDX] == 2)

    has_rank_bomb_before = before_rank_cnt >= 4
    if np.any(has_rank_bomb_before):
        is_rank_bomb = kind_idxs == KIND_BOMB_IDX
        broken_natural_bombs = (
            has_rank_bomb_before[None, :]
            & (after_rank_cnt < 4)
            & ~(is_rank_bomb[:, None] & (after_rank_cnt == 0))
        ).sum(axis=1)
    else:
        broken_natural_bombs = np.zeros(n, dtype=np.int64)

    if fk_before:
        broken_natural_bombs = broken_natural_bombs + ((~fk_after) & (kind_idxs != KIND_FOUR_KINGS_IDX))

    # Single BLAS matmul for feasible & natural 5-card flush windows BEFORE & AFTER.
    before_sf_scores = (hand_54 > 0).astype(np.float32) @ w_mat_t
    feasible_sf_before_int = int(np.count_nonzero(before_sf_scores + float(before_wilds) >= 5.0))
    natural_sf_before_int = int(np.count_nonzero(before_sf_scores >= 5.0))

    after_sf_scores = (after_mat > 0).astype(np.float32) @ w_mat_t
    feasible_sf_after = (after_sf_scores + after_wilds[:, None].astype(np.float32) >= 5.0).sum(axis=1)
    natural_sf_after = (after_sf_scores >= 5.0).sum(axis=1)

    out[:, ACTION_COL_NAT4_BEFORE] = nat_4_before * 0.25
    out[:, ACTION_COL_NAT4_AFTER] = nat_4_after * np.float32(0.25)
    out[:, ACTION_COL_NAT5P_BEFORE] = nat_5p_before * 0.25
    out[:, ACTION_COL_NAT5P_AFTER] = nat_5p_after * np.float32(0.25)
    out[:, ACTION_COL_FK_BEFORE] = float(fk_before)
    out[:, ACTION_COL_FK_AFTER] = fk_after
    out[:, ACTION_COL_BROKEN_NATURAL_BOMBS] = broken_natural_bombs
    out[:, ACTION_COL_BREAKS_ANY_NATURAL_BOMB] = broken_natural_bombs > 0
    out[:, ACTION_COL_FEASIBLE_SF_BEFORE] = np.float32(feasible_sf_before_int) / np.float32(10.0)
    out[:, ACTION_COL_FEASIBLE_SF_AFTER] = feasible_sf_after.astype(np.float32) / np.float32(10.0)
    out[:, ACTION_COL_NATURAL_SF_BEFORE] = np.float32(natural_sf_before_int) * np.float32(0.25)
    out[:, ACTION_COL_NATURAL_SF_AFTER] = natural_sf_after * np.float32(0.25)
    out[:, ACTION_COL_AFTER_WILDS] = after_wilds * np.float32(0.5)
    out[:, ACTION_COL_AFTER_TOTAL] = after_totals.astype(np.float32) / np.float32(27.0)

    # 4. Wild-assisted bomb/SF preservation, non-bomb hand-structure deltas, and control cards
    wild_bomb4p_before = int(
        np.count_nonzero((before_rank_cnt > 0) & (before_rank_cnt + before_wilds >= 4))
    )
    wild_bomb4p_after = ((after_rank_cnt > 0) & (after_rank_cnt + after_wilds[:, None] >= 4)).sum(axis=1)
    out[:, ACTION_COL_WILD_BOMB4P_BEFORE] = np.float32(wild_bomb4p_before) * np.float32(0.25)
    out[:, ACTION_COL_WILD_BOMB4P_AFTER] = wild_bomb4p_after.astype(np.float32) * np.float32(0.25)

    nonbomb_nonfin = (~is_bomb_family) & (~is_finishing)
    out[:, ACTION_COL_BREAKS_WILD_BOMB_OR_SF] = (
        nonbomb_nonfin
        & non_pass
        & (
            (wilds_used > 0)
            | (wild_bomb4p_after < wild_bomb4p_before)
            | (feasible_sf_after < feasible_sf_before_int)
        )
    )
    out[:, ACTION_COL_NONBOMB_WILD_WASTE] = np.where(
        nonbomb_nonfin & (wilds_used > 0),
        wilds_used.astype(np.float32) * np.float32(0.5),
        np.float32(0.0),
    )

    before_single_ranks = int(np.count_nonzero(before_rank_cnt == 1))
    before_pair_ranks = int(np.count_nonzero(before_rank_cnt == 2))
    before_triple_ranks = int(np.count_nonzero(before_rank_cnt == 3))
    after_single_ranks = (after_rank_cnt == 1).sum(axis=1)
    after_pair_ranks = (after_rank_cnt == 2).sum(axis=1)
    after_triple_ranks = (after_rank_cnt == 3).sum(axis=1)

    out[:, ACTION_COL_AFTER_SINGLE_RANKS] = after_single_ranks.astype(np.float32) / np.float32(13.0)
    out[:, ACTION_COL_AFTER_PAIR_RANKS] = after_pair_ranks.astype(np.float32) / np.float32(13.0)
    out[:, ACTION_COL_AFTER_TRIPLE_RANKS] = after_triple_ranks.astype(np.float32) * np.float32(0.125)
    out[:, ACTION_COL_DELTA_SINGLE_RANKS] = (
        (after_single_ranks - before_single_ranks).astype(np.float32) / np.float32(6.0)
    )
    out[:, ACTION_COL_DELTA_PAIR_RANKS] = (
        (after_pair_ranks - before_pair_ranks).astype(np.float32) / np.float32(6.0)
    )
    out[:, ACTION_COL_DELTA_TRIPLE_RANKS] = (
        (after_triple_ranks - before_triple_ranks).astype(np.float32) * np.float32(0.25)
    )

    before_sw_scores = (before_rank_cnt > 0).astype(np.float32) @ STRAIGHT_WINDOW_RANK_MAT_T
    before_straight_windows = int(np.count_nonzero(before_sw_scores + float(before_wilds) >= 5.0))
    after_sw_scores = (after_rank_cnt > 0).astype(np.float32) @ STRAIGHT_WINDOW_RANK_MAT_T
    after_straight_windows = (
        after_sw_scores + after_wilds[:, None].astype(np.float32) >= 5.0
    ).sum(axis=1)
    out[:, ACTION_COL_AFTER_STRAIGHT_WINDOWS] = (
        after_straight_windows.astype(np.float32) / np.float32(10.0)
    )
    out[:, ACTION_COL_DELTA_STRAIGHT_WINDOWS] = (
        (after_straight_windows - before_straight_windows).astype(np.float32) / np.float32(10.0)
    )

    before_ctrl = int(hand_54[RJ_CARD_IDX]) + int(hand_54[BJ_CARD_IDX]) + int(before_rank_cnt[lvl_idx])
    after_ctrl = after_mat[:, RJ_CARD_IDX] + after_mat[:, BJ_CARD_IDX] + after_rank_cnt[:, lvl_idx]
    if lvl_idx != ACE_RANK_IDX:
        before_ctrl += int(before_rank_cnt[ACE_RANK_IDX])
        after_ctrl = after_ctrl + after_rank_cnt[:, ACE_RANK_IDX]
    out[:, ACTION_COL_AFTER_CONTROL_CARDS] = after_ctrl.astype(np.float32) * np.float32(0.125)
    out[:, ACTION_COL_SPENT_CONTROL_CARDS] = (before_ctrl - after_ctrl).astype(np.float32) * np.float32(0.25)

    # 5. Exact objective opponent/partner count-match & table-context indicators
    next_cnt = int(public_counts_rel[1])
    partner_cnt = int(public_counts_rel[2])
    prev_cnt = int(public_counts_rel[3])

    if next_cnt > 0:
        out[:, ACTION_COL_LEN_EQ_NEXT] = non_pass & (card_counts == next_cnt)
        if next_cnt <= 2:
            out[:, ACTION_COL_NEXT_LE2_PAIR] = kind_idxs == KIND_PAIR_IDX
    if prev_cnt > 0:
        out[:, ACTION_COL_LEN_EQ_PREV] = non_pass & (card_counts == prev_cnt)
    if partner_cnt > 0:
        out[:, ACTION_COL_LEN_EQ_PARTNER] = non_pass & (card_counts == partner_cnt)
        if partner_cnt == 1:
            out[:, ACTION_COL_PARTNER_EQ1_NONPASS] = non_pass

    norm_ck = normalize_kind(current_kind)
    is_free_lead_ctx = norm_ck == "PASS"
    if is_free_lead_ctx:
        out[:, ACTION_COL_IS_FREE_LEAD_CTX] = 1.0
        if next_cnt == 1 or prev_cnt == 1:
            out[:, ACTION_COL_OPP_EQ1_FREE_SINGLE] = kind_idxs == KIND_SINGLE_IDX
        if partner_cnt == 1:
            out[:, ACTION_COL_PARTNER_EQ1_FREE_SINGLE] = kind_idxs == KIND_SINGLE_IDX
        if partner_cnt == 2:
            out[:, ACTION_COL_PARTNER_EQ2_FREE_PAIR] = kind_idxs == KIND_PAIR_IDX
    else:
        if norm_ck not in BOMB_KINDS:
            out[:, ACTION_COL_IS_BOMB_OVER_NONBOMB] = is_bomb_family
        ck_idx = k2i[norm_ck]
        out[:, ACTION_COL_IS_SAME_KIND_FOLLOW] = non_pass & (kind_idxs == ck_idx)
        has_any_nonpass = bool(np.any(non_pass))
        has_any_nonbomb_nonpass = bool(np.any(non_pass & (~is_bomb_family)))
        if has_any_nonpass and (not has_any_nonbomb_nonpass):
            out[:, ACTION_COL_ONLY_BOMB_RESPONSE] = 1.0

    return out


def _hands_to_rel_matrix(
    my_seat: int,
    all_4_hands_cw: Sequence[Sequence[str] | np.ndarray],
    *,
    offsets: tuple[int, ...] = (0, 1, 2, 3),
) -> np.ndarray:
    """Stack hands in clockwise absolute order into actor-relative ``[len(offsets), 54]`` int16."""
    seat = int(my_seat)
    if not (0 <= seat <= 3):
        raise ValueError(f"my_seat must be in 0..3, got {my_seat!r}")
    if len(all_4_hands_cw) != 4:
        raise ValueError(f"all_4_hands_cw must have length 4, got {len(all_4_hands_cw)}")
    return np.stack(
        [cards_to_count_vec(all_4_hands_cw[(seat + off) % 4], dtype=np.int16) for off in offsets],
        axis=0,
    )


def encode_privileged_full_state(
    my_seat: int,
    level: str,
    all_4_hands_cw: Sequence[Sequence[str] | np.ndarray],
    partner_mode: int | str,
    public_state_vec: np.ndarray,
) -> np.ndarray:
    """Encode training-only privileged full state (``[FULL_STATE_DIM]`` float32) for OracleCritic.

    All 4 hands are ordered strictly relative to ``my_seat``: ``[self, next_opp, partner, prev_opp]``.
    ``partner_mode`` encodes ``[1, 0]`` for ``wild_partner=0`` and ``[0, 1]`` for ``self_play=1``.
    """
    if public_state_vec.shape != (STATE_DIM,):
        raise ValueError(
            f"public_state_vec must have shape ({STATE_DIM},), got {public_state_vec.shape}"
        )

    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    perm = LEVEL_PERMS[lvl_idx]
    w_idx = wild_card_idx(lvl_idx)
    w_mat_t = FLUSH_WINDOW_MAT_BY_LEVEL_T[lvl_idx]

    rel_hands = _hands_to_rel_matrix(my_seat, all_4_hands_cw, offsets=(0, 1, 2, 3))  # (4, 54)
    rel_f = rel_hands.astype(np.float32) * 0.5

    # Vectorized exact objective per-seat bomb, flush-window, wild, joker, and size stats
    nw = rel_hands.copy()
    nw[:, w_idx] = 0
    rank_cnt = nw[:, :52].reshape(4, 4, 13).sum(axis=1)  # (4, 13)
    wilds = rel_hands[:, w_idx].astype(np.float32)
    sf_scores = (nw > 0).astype(np.float32) @ w_mat_t  # (4, 40)

    seat_stats = np.empty((4, PRIVILEGED_PER_SEAT_STATS_DIM), dtype=np.float32)
    seat_stats[:, 0] = (rank_cnt == 4).sum(axis=1).astype(np.float32) / 4.0
    seat_stats[:, 1] = (rank_cnt >= 5).sum(axis=1).astype(np.float32) / 4.0
    seat_stats[:, 2] = ((rel_hands[:, BJ_CARD_IDX] == 2) & (rel_hands[:, RJ_CARD_IDX] == 2)).astype(
        np.float32
    )
    seat_stats[:, 3] = (sf_scores + wilds[:, None] >= 5.0).sum(axis=1).astype(np.float32) / 10.0
    seat_stats[:, 4] = (sf_scores >= 5.0).sum(axis=1).astype(np.float32) / 4.0
    seat_stats[:, 5] = wilds * 0.5
    seat_stats[:, 6] = rel_hands[:, BJ_CARD_IDX].astype(np.float32) * 0.5
    seat_stats[:, 7] = rel_hands[:, RJ_CARD_IDX].astype(np.float32) * 0.5
    seat_stats[:, 8] = rel_hands.sum(axis=1).astype(np.float32) / 27.0

    if isinstance(partner_mode, bool):
        raise ValueError(
            f"invalid partner_mode: {partner_mode!r} (bool not allowed; expected int 0/1 or 'wild_partner'/'self_play')"
        )
    if isinstance(partner_mode, (int, np.integer)):
        pm_val = int(partner_mode)
        if pm_val not in (0, 1):
            raise ValueError(f"invalid partner_mode: {partner_mode!r} (expected 0 or 1)")
        pm_idx = pm_val
    elif isinstance(partner_mode, str) and partner_mode in ("wild_partner", "self_play"):
        pm_idx = 0 if partner_mode == "wild_partner" else 1
    else:
        raise ValueError(
            f"invalid partner_mode: {partner_mode!r} (expected int 0/1 or 'wild_partner'/'self_play')"
        )

    full = np.zeros(FULL_STATE_DIM, dtype=np.float32)
    full[FULL_STATE_OFFSET_HANDS_NAT : FULL_STATE_OFFSET_HANDS_NAT + 4 * CARD_DIM] = rel_f.reshape(-1)
    full[FULL_STATE_OFFSET_HANDS_LVL : FULL_STATE_OFFSET_HANDS_LVL + 4 * CARD_DIM] = rel_f[
        :, perm
    ].reshape(-1)
    full[
        FULL_STATE_OFFSET_SEAT_STATS : FULL_STATE_OFFSET_SEAT_STATS + 4 * PRIVILEGED_PER_SEAT_STATS_DIM
    ] = seat_stats.reshape(-1)
    full[FULL_STATE_OFFSET_PARTNER_MODE + pm_idx] = 1.0
    full[FULL_STATE_OFFSET_PUBLIC_SUMMARY:] = public_state_vec[STATE_PUBLIC_SUMMARY_OFFSET:].astype(
        np.float32, copy=False
    )
    return full


def hands_to_belief_cat_counts(
    all_4_hands_cw: Sequence[Sequence[str] | np.ndarray],
    level: str,
) -> np.ndarray:
    """Compute exact ``[4, 16]`` counts per absolute CW seat across the 16 belief categories."""
    if len(all_4_hands_cw) != 4:
        raise ValueError(f"all_4_hands_cw must have length 4, got {len(all_4_hands_cw)}")
    lvl_idx = level_to_idx(level)
    h4 = np.stack([cards_to_count_vec(h, dtype=np.float32) for h in all_4_hands_cw], axis=0)
    return (h4 @ BELIEF_CAT_MAT_BY_LEVEL[lvl_idx]).astype(np.float32)


def encode_belief_targets(
    my_seat: int,
    level: str,
    all_4_hands_cw: Sequence[Sequence[str] | np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute conserved ``3 x 16 + 6`` ground-truth belief targets for ``[next_opp, partner, prev_opp]``.

    Returns ``(belief_dist [3, 16], belief_mask [16], belief_bombs [6])`` all ``float32``:
      - 16 mutually exclusive categories: ``0..12`` = 13 non-wild ordinary ranks (excluding ``H{level}``),
        ``13`` = ``H{level}`` (red wild), ``14`` = ``BJ``, ``15`` = ``RJ``.
      - ``belief_dist[:, c]`` sums to ``1.0`` across the 3 hidden seats whenever ``belief_mask[c] == 1.0``,
        and is all ``0.0`` when ``belief_mask[c] == 0.0``.
      - ``belief_bombs = [next_has_bomb, partner_has_bomb, prev_has_bomb, next_has_sf, partner_has_sf, prev_has_sf]``,
        where ``has_bomb`` is any legal 4+ rank bomb (including wild-assisted ``rank_cnt + wilds >= 4``)
        OR FourKings OR feasible 5-card SF using that seat's own cards + wilds, and ``has_sf`` is any
        feasible 5-card SF window using that seat's own cards + wilds.
    """
    lvl = normalize_level(level)
    lvl_idx = level_to_idx(lvl)
    w_idx = wild_card_idx(lvl_idx)
    w_mat_t = FLUSH_WINDOW_MAT_BY_LEVEL_T[lvl_idx]

    hidden = _hands_to_rel_matrix(my_seat, all_4_hands_cw, offsets=(1, 2, 3))  # (3, 54) int16
    counts_3x16 = hidden.astype(np.float32) @ BELIEF_CAT_MAT_BY_LEVEL[lvl_idx]  # (3, 16)
    unseen_total = counts_3x16.sum(axis=0)  # (16,)

    belief_mask = (unseen_total > 0.0).astype(np.float32)
    belief_dist = np.zeros((3, 16), dtype=np.float32)
    np.divide(counts_3x16, unseen_total[None, :], out=belief_dist, where=unseen_total[None, :] > 0.0)

    nw = hidden.copy()
    nw[:, w_idx] = 0
    rank_cnt = nw[:, :52].reshape(3, 4, 13).sum(axis=1)  # (3, 13)
    wilds_int = hidden[:, w_idx]  # (3,)
    wilds = wilds_int.astype(np.float32)  # (3,)

    has_rank_bomb = ((rank_cnt + wilds_int[:, None]) >= 4).any(axis=1)
    has_fk = (hidden[:, BJ_CARD_IDX] == 2) & (hidden[:, RJ_CARD_IDX] == 2)
    sf_scores = (nw > 0).astype(np.float32) @ w_mat_t  # (3, 40)
    has_sf = (sf_scores + wilds[:, None] >= 5.0).any(axis=1)
    has_bomb = has_rank_bomb | has_fk | has_sf

    belief_bombs = np.concatenate([has_bomb, has_sf]).astype(np.float32)
    return belief_dist, belief_mask, belief_bombs


__all__ = [
    "cards_to_count_vec",
    "encode_actions_vectorized",
    "encode_belief_targets",
    "encode_privileged_full_state",
    "encode_public_state",
    "hands_to_belief_cat_counts",
]
