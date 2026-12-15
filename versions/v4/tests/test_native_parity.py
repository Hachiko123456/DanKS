"""L2 Python Golden Oracle 100% Equivalence Parity Suite for DanKS v4 C++20 Native Engine.

Verifies bit-exact action list / representative / output-order parity and < 1e-5 tensor parity
against pure Python golden references (`guandan/engine`, `canonical.py`, `features.py`, `env_v4.py`):
  1. All 9 frozen real-game turns in `data_clean/canary_9_cases.json`.
  2. First 200 real Tencent games (`tencent_room_train.jsonl`) + ALL validation games
     (`tencent_room_val.jsonl`): every turn's legal actions, exact index order, canonical_miss_count == 0,
     and all 5 feature tensors (`state_vec`, `history`, `action_mat`, `full_state`, `belief`).
  3. All 13 levels ('2'..'A') mirrored random fuzz games driving Python `V4GuandanEnv` and C++
     `FastTable` in lockstep (default 100 games/level = 1,300 games in pytest; set env var
     `DANKS_V4_PARITY_GAMES_PER_LEVEL=1000` for the full 13,000-game / ~1.6M-step gate).
  4. `FastTable.reset_seeded` 108-card conservation, determinism, and 4-way `seat_shift` symmetry.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_V4_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _V4_ROOT.parents[1]
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guandan.engine.moves import Moves  # noqa: E402

from DanKS_v4.core import native_bridge  # noqa: E402
from DanKS_v4.core.canonical import (  # noqa: E402
    CanonicalAction,
    deduplicate_legal_actions,
    infer_action_rank,
    is_missing_rank,
    match_human_action_to_canonical,
)
from DanKS_v4.core.features import (  # noqa: E402
    _can_beat_play,
    encode_actions_vectorized,
    encode_belief_targets,
    encode_privileged_full_state,
    encode_public_state,
)
from DanKS_v4.core.schema import (  # noqa: E402
    ACTION_DIM,
    ACTION_KINDS,
    ACTION_KIND_TO_IDX,
    ALL_RANKS,
    ALL_RANK_TO_IDX,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_DIM,
    CARD_TO_IDX,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    IDX_TO_CARD,
    KIND_PASS_IDX,
    LEVEL_RANK_STRENGTH,
    NATURAL_RANKS,
    PASS_RANK_IDX,
    STATE_DIM,
    card_to_engine,
    kind_to_engine,
    level_to_idx,
    normalize_card,
    normalize_kind,
    normalize_level,
    normalize_rank,
)
from DanKS_v4.data.canary_9_cases import DEFAULT_OUT_PATH as DEFAULT_CANARY_PATH, load_canary_9_fixture  # noqa: E402
from DanKS_v4.data.loader import iter_canonical_games  # noqa: E402
from DanKS_v4.rl.env_v4 import V4GuandanEnv, generate_deterministic_deal  # noqa: E402

_DATA_CLEAN_DIR = _V4_ROOT / "data_clean"
_TENCENT_TRAIN_PATH = _DATA_CLEAN_DIR / "tencent_room_train.jsonl"
_TENCENT_VAL_PATH = _DATA_CLEAN_DIR / "tencent_room_val.jsonl"

_TOL_FEAT = 1e-6


def _rank_to_engine(rank: str) -> str:
    if rank == "BJ":
        return "B"
    if rank == "RJ":
        return "R"
    return rank


def _decode_cpp_actions(
    meta: np.ndarray,
    cards_flat: np.ndarray,
    offsets: np.ndarray,
) -> list[tuple[str, str, tuple[str, ...]]]:
    n = int(meta.shape[0])
    out: list[tuple[str, str, tuple[str, ...]]] = []
    for i in range(n):
        k = ACTION_KINDS[int(meta[i, 0])]
        r = ALL_RANKS[int(meta[i, 1])]
        lo = int(offsets[i])
        hi = int(offsets[i + 1])
        cs = tuple(IDX_TO_CARD[int(cards_flat[j])] for j in range(lo, hi))
        out.append((k, r, cs))
    return out


def _py_actions_tuples(canon: list[CanonicalAction]) -> list[tuple[str, str, tuple[str, ...]]]:
    return [(ca.kind, ca.rank, ca.cards) for ca in canon]


def _hand_labels_to_u8(cards: list[str]) -> np.ndarray:
    arr = np.zeros(CARD_DIM, dtype=np.uint8)
    c2i = CARD_TO_IDX
    for c in cards:
        arr[c2i[normalize_card(c)]] += 1
    return arr


def _infer_history_rows_i32(
    history_events: list[dict[str, Any]],
    lvl: str,
    lvl_idx: int,
) -> np.ndarray:
    """Convert Python history dict list into C++ ``[H, 7] int32`` rows (inferring free_lead & wilds_used)."""
    if not history_events:
        return np.zeros((0, 7), dtype=np.int32)

    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    lvl_row = LEVEL_RANK_STRENGTH[lvl_idx]
    w_idx = 13 + lvl_idx

    has_explicit_fl = all(("is_free_lead" in ev or "free_lead_before" in ev) for ev in history_events)
    rows = np.zeros((len(history_events), 7), dtype=np.int32)

    last_play_abs: int | None = None
    last_play_kind: str | None = None
    last_play_size = 0
    last_play_lvl_str = -1
    last_play_nat_idx = -1
    consec_passes = 0

    for idx_ev, ev in enumerate(history_events):
        abs_s = int(ev["pos"] if "pos" in ev else ev["player"]) % 4
        raw_k = ev["combo_name"] if "combo_name" in ev else ev["kind"]
        k = normalize_kind(raw_k)
        k_idx = k2i[k]
        rem_after_val = -1 if ev.get("remaining_after") is None else int(ev["remaining_after"])
        if k == "PASS":
            r_idx = PASS_RANK_IDX
            sz = 0
            fl = 0
            wu = 0
            consec_passes += 1
        else:
            cards = ev.get("cards") or ()
            sz = int(ev.get("size", len(cards)))
            raw_r = ev.get("rank")
            norm_r = infer_action_rank(k, cards, lvl) if is_missing_rank(raw_r) else normalize_rank(raw_r)
            r_idx = r2i[norm_r]
            lvl_str = int(lvl_row[r_idx])
            if has_explicit_fl:
                fl = 1 if bool(ev["is_free_lead"] if "is_free_lead" in ev else ev["free_lead_before"]) else 0
            else:
                if idx_ev == 0 or last_play_abs is None or last_play_kind is None:
                    fl = 1
                elif consec_passes >= 3:
                    fl = 1
                elif consec_passes > 0 and abs_s == last_play_abs:
                    fl = 1
                elif not _can_beat_play(
                    k, sz, lvl_str, r_idx, last_play_kind, last_play_size, last_play_lvl_str, last_play_nat_idx
                ):
                    fl = 1
                else:
                    fl = 0
            if ev.get("wilds_used") is not None:
                wu = int(ev["wilds_used"])
            else:
                wu = sum(1 for c in cards if c2i[normalize_card(c)] == w_idx)
            last_play_abs = abs_s
            last_play_kind = k
            last_play_size = sz
            last_play_lvl_str = lvl_str
            last_play_nat_idx = r_idx
            consec_passes = 0

        rows[idx_ev, 0] = abs_s
        rows[idx_ev, 1] = k_idx
        rows[idx_ev, 2] = r_idx
        rows[idx_ev, 3] = sz
        rows[idx_ev, 4] = fl
        rows[idx_ev, 5] = wu
        rows[idx_ev, 6] = rem_after_val

    return rows


# ---------------------------------------------------------------------------
# Multiprocessing Workers (Top-Level Picklable for Windows `spawn`)
# ---------------------------------------------------------------------------


def _verify_real_games_chunk(
    games: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify exact action & feature parity on a batch of canonical CW real Tencent games."""
    cpp = native_bridge.require_native_module()
    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX

    state_buf = np.empty((STATE_DIM,), dtype=np.float32)
    hist_buf = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    full_buf = np.empty((FULL_STATE_DIM,), dtype=np.float32)
    bdist_buf = np.empty((BELIEF_SEATS, BELIEF_CATS), dtype=np.float32)
    bmask_buf = np.empty((BELIEF_CATS,), dtype=np.float32)
    bbomb_buf = np.empty((BELIEF_BOMB_DIM,), dtype=np.float32)

    total_turns = 0
    total_actions = 0
    canonical_misses = 0
    max_diffs: dict[str, float] = {
        "state": 0.0,
        "hist": 0.0,
        "act": 0.0,
        "full": 0.0,
        "bdist": 0.0,
        "bmask": 0.0,
        "bbomb": 0.0,
    }

    for game_idx, game in enumerate(games):
        lvl = str(game["level"])
        lvl_idx = level_to_idx(lvl)
        wild_lbl = f"H{lvl}"

        hands: list[list[str]] = [list(h) for h in game["initial_hands"]]
        hands_u8 = np.zeros((4, CARD_DIM), dtype=np.uint8)
        for s in range(4):
            for c in hands[s]:
                hands_u8[s, c2i[c]] += 1
        played_abs_u8 = np.zeros((4, CARD_DIM), dtype=np.uint8)
        played_abs_f32 = np.zeros((4, CARD_DIM), dtype=np.float32)
        rem_counts = [27, 27, 27, 27]
        first_finisher_abs: int | None = None

        history_events: list[dict[str, Any]] = []
        history_rows: list[tuple[int, int, int, int, int, int, int]] = []

        last_play_eng: list[Any] | None = None
        last_kind_canon: str | None = None
        last_rank_canon: str | None = None
        last_cards_canon: list[str] | None = None
        last_size = 0
        last_player_abs: int | None = None

        for step_i, act in enumerate(game["actions"]):
            total_turns += 1
            p = int(act["player"])
            is_free_lead = bool(act["free_lead_before"])
            if is_free_lead:
                last_play_eng = None
                last_kind_canon = None
                last_rank_canon = None
                last_cards_canon = None
                last_size = 0
                last_player_abs = None

            act_is_pass = str(act["kind"]) == "pass"
            cname = "PASS" if act_is_pass else str(act["combo_name"])
            cards = [] if act_is_pass else list(act["cards"])
            inferred_r = "PASS" if act_is_pass else infer_action_rank(cname, cards, lvl)

            # 1. Python Golden Oracle move generation + deduplication
            eng_hand = [card_to_engine(c) for c in hands[p]]
            hearts = eng_hand.count(wild_lbl)
            mv = Moves()
            if last_play_eng is None:
                mv.parse_first_action(eng_hand, hearts, lvl)
            else:
                mv.parse_second_action(eng_hand, hearts, lvl, last_play_eng, None, None)
            py_canon = deduplicate_legal_actions(hands[p], lvl, mv)

            # 2. C++20 fused canonical action generation
            t_kind = KIND_PASS_IDX if is_free_lead else k2i[last_kind_canon]  # type: ignore[index]
            t_rank = PASS_RANK_IDX if is_free_lead else r2i[last_rank_canon]  # type: ignore[index]
            t_size = 0 if is_free_lead else last_size

            meta_u8, cards_flat_u8, offs_i32 = cpp.generate_canonical_actions(
                hands_u8[p], lvl_idx, is_free_lead, t_kind, t_rank, t_size
            )
            cpp_tups = _decode_cpp_actions(meta_u8, cards_flat_u8, offs_i32)
            py_tups = _py_actions_tuples(py_canon)
            if cpp_tups != py_tups:
                raise AssertionError(
                    f"Real-game action mismatch game_idx={game_idx} step={step_i} lvl={lvl} "
                    f"seat={p} fl={is_free_lead} trick=({last_kind_canon},{last_rank_canon},{last_size}): "
                    f"len(cpp)={len(cpp_tups)} vs len(py)={len(py_tups)}"
                )
            n_act = len(py_canon)
            total_actions += n_act

            # Verify human observed action matches canonical list (canonical_miss_count == 0)
            target_idx = match_human_action_to_canonical(
                "PASS" if act_is_pass else cname,
                "PASS" if act_is_pass else inferred_r,
                [] if act_is_pass else cards,
                lvl,
                hands[p],
                py_canon,
            )
            if target_idx < 0:
                canonical_misses += 1

            # 3. Feature parity on all 5 tensor groups (every turn!)
            rel_order = [(p + off) % 4 for off in range(4)]
            pub_counts_rel = [rem_counts[s] for s in rel_order]
            pub_counts_i32 = np.asarray(pub_counts_rel, dtype=np.int32)
            played_rel_f32 = played_abs_f32[rel_order]
            played_rel_u8 = np.ascontiguousarray(played_abs_u8[rel_order])
            last_player_rel = (
                None if (is_free_lead or last_player_abs is None) else (last_player_abs - p) % 4
            )
            lp_rel_cpp = -1 if last_player_rel is None else int(last_player_rel)
            ff_rel = -1 if first_finisher_abs is None else (first_finisher_abs - p) % 4

            py_state, py_hist = encode_public_state(
                my_seat=p,
                level=lvl,
                my_hand=hands[p],
                public_counts_rel=pub_counts_rel,
                played_by_rel_seat=played_rel_f32,
                current_kind=None if is_free_lead else last_kind_canon,
                current_rank=None if is_free_lead else last_rank_canon,
                current_size=0 if is_free_lead else last_size,
                current_cards=None if is_free_lead else last_cards_canon,
                last_player_rel=last_player_rel,
                history_events=history_events,
                first_finisher_rel=ff_rel,
            )
            py_act = encode_actions_vectorized(
                hands[p], lvl, py_canon, pub_counts_rel, None if is_free_lead else last_kind_canon
            )
            pm = step_i & 1
            py_full = encode_privileged_full_state(p, lvl, hands, pm, py_state)
            py_bdist, py_bmask, py_bbomb = encode_belief_targets(p, lvl, hands)

            trick_cards_u8: np.ndarray | None = None
            if not is_free_lead and last_cards_canon:
                trick_cards_u8 = np.zeros((CARD_DIM,), dtype=np.uint8)
                for c in last_cards_canon:
                    trick_cards_u8[c2i[c]] += 1
            hist_arr_i32 = (
                np.asarray(history_rows, dtype=np.int32)
                if history_rows
                else np.zeros((0, 7), dtype=np.int32)
            )
            cpp.encode_public_state_raw_into(
                p,
                lvl_idx,
                hands_u8[p],
                pub_counts_i32,
                played_rel_u8,
                is_free_lead,
                t_kind,
                t_rank,
                t_size,
                trick_cards_u8,
                lp_rel_cpp,
                hist_arr_i32,
                state_buf,
                hist_buf,
                ff_rel,
            )
            act_buf = np.empty((n_act, ACTION_DIM), dtype=np.float32)
            cpp.encode_actions_raw_into(
                hands_u8[p],
                lvl_idx,
                meta_u8,
                cards_flat_u8,
                offs_i32,
                pub_counts_i32,
                is_free_lead,
                t_kind,
                act_buf,
            )
            cpp.encode_full_state_raw_into(p, lvl_idx, hands_u8, pm, state_buf, full_buf)
            cpp.encode_belief_raw_into(p, lvl_idx, hands_u8, bdist_buf, bmask_buf, bbomb_buf)

            for key, c_arr, p_arr in (
                ("state", state_buf, py_state),
                ("hist", hist_buf, py_hist),
                ("act", act_buf, py_act),
                ("full", full_buf, py_full),
                ("bdist", bdist_buf, py_bdist),
                ("bmask", bmask_buf, py_bmask),
                ("bbomb", bbomb_buf, py_bbomb),
            ):
                if not np.isfinite(c_arr).all():
                    raise AssertionError(f"Non-finite C++ {key} at game_idx={game_idx}, step={step_i}")
                d = float(np.max(np.abs(c_arr - p_arr))) if c_arr.size > 0 else 0.0
                if d > max_diffs[key]:
                    max_diffs[key] = d
                if d >= _TOL_FEAT:
                    raise AssertionError(
                        f"Real-game {key} mismatch ({d:.3e} >= {_TOL_FEAT}) at "
                        f"game_idx={game_idx}, step={step_i}, lvl={lvl}"
                    )

            # Advance replay state
            wilds_used = 0
            if not act_is_pass:
                w_idx = 13 + lvl_idx
                for c in cards:
                    hands[p].remove(c)
                    ci = c2i[c]
                    hands_u8[p, ci] -= 1
                    played_abs_u8[p, ci] += 1
                    played_abs_f32[p, ci] += 1.0
                    if ci == w_idx:
                        wilds_used += 1
                rem_counts[p] -= len(cards)
                if rem_counts[p] == 0 and first_finisher_abs is None:
                    first_finisher_abs = p
                last_kind_canon = cname
                last_rank_canon = inferred_r
                last_cards_canon = list(cards)
                last_size = len(cards)
                last_player_abs = p
                last_play_eng = [
                    kind_to_engine(cname),
                    _rank_to_engine(inferred_r),
                    [card_to_engine(c) for c in cards],
                ]
            history_events.append(
                {
                    "pos": p,
                    "kind": cname,
                    "rank": inferred_r,
                    "cards": tuple(cards),
                    "is_free_lead": False if act_is_pass else is_free_lead,
                    "wilds_used": wilds_used,
                    "remaining_after": int(rem_counts[p]),
                }
            )
            history_rows.append(
                (
                    p,
                    k2i[cname],
                    r2i[inferred_r],
                    len(cards),
                    0 if act_is_pass else (1 if is_free_lead else 0),
                    wilds_used,
                    int(rem_counts[p]),
                )
            )

    return {
        "games": len(games),
        "turns": total_turns,
        "actions": total_actions,
        "canonical_misses": canonical_misses,
        "max_diffs": max_diffs,
    }


def _run_level_fuzz_worker(args: tuple[int, int, int]) -> dict[str, Any]:
    """Run `n_games` lockstep V4GuandanEnv vs C++ FastTable random games for one level."""
    lvl_idx, n_games, base_seed = args
    lvl = NATURAL_RANKS[lvl_idx]
    cpp = native_bridge.require_native_module()
    c2i = CARD_TO_IDX

    py_env = V4GuandanEnv(max_steps=512)
    cpp_table = cpp.FastTable(max_steps=512)

    state_buf = np.empty((STATE_DIM,), dtype=np.float32)
    hist_buf = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    full_buf = np.empty((FULL_STATE_DIM,), dtype=np.float32)
    bdist_buf = np.empty((BELIEF_SEATS, BELIEF_CATS), dtype=np.float32)
    bmask_buf = np.empty((BELIEF_CATS,), dtype=np.float32)
    bbomb_buf = np.empty((BELIEF_BOMB_DIM,), dtype=np.float32)

    total_steps = 0
    feat_checks = 0
    max_diffs: dict[str, float] = {
        "state": 0.0,
        "hist": 0.0,
        "act": 0.0,
        "full": 0.0,
        "bdist": 0.0,
        "bmask": 0.0,
        "bbomb": 0.0,
    }

    for g in range(n_games):
        seed = base_seed + lvl_idx * 100_000 + g
        shift = g & 3
        deal_lvl, eff_fp, _eng_hands, _deck = generate_deterministic_deal(
            seed=seed, level=lvl, first_player=None, seat_shift=shift
        )
        assert deal_lvl == lvl
        py_env.reset(seed=seed, level=lvl, first_player=None, seat_shift=shift)

        # Load exact same 4x27 canonical hands directly into C++ FastTable
        dealt_u8 = np.empty((4, 27), dtype=np.uint8)
        for s in range(4):
            dealt_u8[s] = [c2i[c] for c in py_env.initial_hands_canonical[s]]
        cpp_table.reset_from_hands(lvl_idx, eff_fp, dealt_u8, 0)

        rng = random.Random(seed ^ 0x5A5A5A5A)
        step_i = 0
        while not py_env.done:
            if cpp_table.done:
                raise AssertionError(f"C++ finished early: lvl={lvl} seed={seed} step={step_i}")
            if int(cpp_table.current_seat) != int(py_env.current_seat):
                raise AssertionError(
                    f"Seat mismatch: lvl={lvl} seed={seed} step={step_i} "
                    f"cpp={cpp_table.current_seat} py={py_env.current_seat}"
                )

            check_feats = (step_i == 0) or ((step_i % 10) == 0)
            obs = py_env.get_observation(recording=check_feats, encode_singleton=check_feats)
            py_canon = obs.canonical_actions

            meta_u8, cards_flat_u8, offs_i32 = cpp_table.legal_actions_arrays()
            cpp_tups = _decode_cpp_actions(meta_u8, cards_flat_u8, offs_i32)
            py_tups = _py_actions_tuples(py_canon)
            if cpp_tups != py_tups:
                raise AssertionError(
                    f"Fuzz action mismatch lvl={lvl} seed={seed} step={step_i} seat={obs.seat}: "
                    f"len(cpp)={len(cpp_tups)} vs len(py)={len(py_tups)}"
                )

            if check_feats:
                feat_checks += 1
                seat = obs.seat
                pm = (g + step_i) & 1
                assert obs.state_vec is not None
                assert obs.history_mat is not None
                assert obs.action_mat is not None
                py_full = obs.full_state_fn(pm)
                py_bdist, py_bmask, py_bbomb = obs.belief_targets_fn()

                cpp_table.encode_public_state_into(seat, state_buf, hist_buf)
                act_buf = np.empty((len(py_canon), ACTION_DIM), dtype=np.float32)
                cpp_table.encode_actions_into(seat, act_buf)
                cpp_table.encode_full_state_into(seat, pm, state_buf, full_buf)
                cpp_table.encode_belief_into(seat, bdist_buf, bmask_buf, bbomb_buf)

                for key, c_arr, p_arr in (
                    ("state", state_buf, obs.state_vec),
                    ("hist", hist_buf, obs.history_mat),
                    ("act", act_buf, obs.action_mat),
                    ("full", full_buf, py_full),
                    ("bdist", bdist_buf, py_bdist),
                    ("bmask", bmask_buf, py_bmask),
                    ("bbomb", bbomb_buf, py_bbomb),
                ):
                    if not np.isfinite(c_arr).all():
                        raise AssertionError(f"Non-finite C++ {key}: lvl={lvl} seed={seed} step={step_i}")
                    d = float(np.max(np.abs(c_arr - p_arr))) if c_arr.size > 0 else 0.0
                    if d > max_diffs[key]:
                        max_diffs[key] = d
                    if d >= _TOL_FEAT:
                        raise AssertionError(
                            f"Fuzz {key} diff {d:.3e} >= {_TOL_FEAT}: lvl={lvl} seed={seed} step={step_i}"
                        )

            chosen_idx = rng.randrange(len(py_canon))
            py_env.step(py_canon[chosen_idx])
            cpp_table.step(chosen_idx)
            step_i += 1
            total_steps += 1

        # Exact end-of-game settlement verification
        assert cpp_table.done is True, f"C++ did not finish: lvl={lvl} seed={seed}"
        out = py_env.outcome
        assert out is not None
        assert int(cpp_table.step_count) == int(out.steps)
        assert tuple(cpp_table.finish_order) == tuple(out.finish_order), (
            f"finish_order mismatch lvl={lvl} seed={seed}: cpp={cpp_table.finish_order} py={out.finish_order}"
        )
        assert tuple(cpp_table.ranks_by_seat) == tuple(out.ranks_by_seat)
        assert int(cpp_table.winner_team) == int(out.winner_team)
        assert int(cpp_table.rank_inc) == int(out.rank_inc)
        assert tuple(cpp_table.bean_mult) == tuple(out.bean_mult_by_seat)
        for s in range(4):
            assert abs(float(cpp_table.reward_norm[s]) - float(out.reward_norm_by_seat[s])) < 1e-6

    return {
        "level": lvl,
        "games": n_games,
        "steps": total_steps,
        "feat_checks": feat_checks,
        "max_diffs": max_diffs,
    }


# ---------------------------------------------------------------------------
# L2 Tests
# ---------------------------------------------------------------------------


def test_l2_canary_9_cases_exact_parity() -> None:
    """All 9 frozen real-game canary turns must match Python 100% on actions & < 1e-5 on features."""
    if not DEFAULT_CANARY_PATH.is_file():
        pytest.skip(f"Canary fixture not found: {DEFAULT_CANARY_PATH}")

    cpp = native_bridge.require_native_module()
    cases = load_canary_9_fixture(DEFAULT_CANARY_PATH)
    assert len(cases) == 9

    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    state_buf = np.empty((STATE_DIM,), dtype=np.float32)
    hist_buf = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)

    for case in cases:
        seat = int(case["danks_seat"])
        lvl = normalize_level(str(case["level_label"]))
        lvl_idx = level_to_idx(lvl)
        hand = [normalize_card(c) for c in case["hand_cards"]]
        hand_u8 = _hand_labels_to_u8(hand)
        pub_counts_rel = [int(x) for x in case["public_counts"]]
        pub_counts_i32 = np.asarray(pub_counts_rel, dtype=np.int32)
        history = list(case["history"])

        played_abs_u8 = np.zeros((4, CARD_DIM), dtype=np.uint8)
        played_abs_f32 = np.zeros((4, CARD_DIM), dtype=np.float32)
        last_cards: list[str] | None = None
        for h in history:
            h_cards = h.get("cards") or ()
            if h_cards:
                pos = int(h["pos"])
                norm_hc = [normalize_card(c) for c in h_cards]
                for c in norm_hc:
                    ci = c2i[c]
                    played_abs_u8[pos, ci] += 1
                    played_abs_f32[pos, ci] += 1.0
                last_cards = norm_hc

        rel_order = [(seat + off) % 4 for off in range(4)]
        played_rel_f32 = played_abs_f32[rel_order]
        played_rel_u8 = np.ascontiguousarray(played_abs_u8[rel_order])
        is_free_lead = bool(case["is_free_lead"])
        cur_cards = None if is_free_lead else last_cards

        t_kind_str = "PASS" if is_free_lead else normalize_kind(case["current_kind"])
        t_kind = k2i[t_kind_str]
        if is_free_lead:
            t_rank = PASS_RANK_IDX
            t_size = 0
        else:
            raw_r = case["current_rank"]
            r_str = (
                infer_action_rank(t_kind_str, cur_cards or [], lvl)
                if is_missing_rank(raw_r)
                else normalize_rank(raw_r)
            )
            t_rank = r2i[r_str]
            t_size = int(case["current_size"])

        # Action list 100% exact parity (set, reps, and output index order)
        py_canon = deduplicate_legal_actions(hand, lvl, case["legal_actions"])
        meta_u8, cards_flat_u8, offs_i32 = cpp.generate_canonical_actions(
            hand_u8, lvl_idx, is_free_lead, t_kind, t_rank, t_size
        )
        assert _decode_cpp_actions(meta_u8, cards_flat_u8, offs_i32) == _py_actions_tuples(py_canon), (
            f"Canary {case['case_id']} action list mismatch!"
        )

        # Public state, history, and action feature matrix parity
        py_state, py_hist = encode_public_state(
            seat,
            lvl,
            hand,
            pub_counts_rel,
            played_rel_f32,
            case["current_kind"],
            case["current_rank"],
            int(case["current_size"]),
            cur_cards,
            case["last_player_rel"],
            history,
        )
        py_act = encode_actions_vectorized(hand, lvl, py_canon, pub_counts_rel, case["current_kind"])

        trick_cards_u8: np.ndarray | None = None
        if cur_cards:
            trick_cards_u8 = _hand_labels_to_u8(cur_cards)
        lp_raw = case["last_player_rel"]
        if is_free_lead or lp_raw is None:
            lp_rel_cpp = -1
        elif isinstance(lp_raw, str):
            lp_map = {"none": -1, "self": 0, "next_opp": 1, "partner": 2, "prev_opp": 3}
            lp_rel_cpp = lp_map[lp_raw.strip().lower()]
        else:
            lp_rel_cpp = int(lp_raw)

        hist_i32 = _infer_history_rows_i32(history, lvl, lvl_idx)
        cpp.encode_public_state_raw_into(
            seat,
            lvl_idx,
            hand_u8,
            pub_counts_i32,
            played_rel_u8,
            is_free_lead,
            t_kind,
            t_rank,
            t_size,
            trick_cards_u8,
            lp_rel_cpp,
            hist_i32,
            state_buf,
            hist_buf,
        )
        act_buf = np.empty((len(py_canon), ACTION_DIM), dtype=np.float32)
        cpp.encode_actions_raw_into(
            hand_u8, lvl_idx, meta_u8, cards_flat_u8, offs_i32, pub_counts_i32, is_free_lead, t_kind, act_buf
        )

        assert float(np.max(np.abs(state_buf - py_state))) < _TOL_FEAT, f"{case['case_id']} state diff"
        assert float(np.max(np.abs(hist_buf - py_hist))) < _TOL_FEAT, f"{case['case_id']} hist diff"
        assert float(np.max(np.abs(act_buf - py_act))) < _TOL_FEAT, f"{case['case_id']} act diff"


def test_l2_real_tencent_games_exact_parity() -> None:
    """First 200 Tencent train games + ALL Tencent val games: 100% exact action & < 1e-5 feature parity."""
    if not _TENCENT_TRAIN_PATH.is_file() or not _TENCENT_VAL_PATH.is_file():
        pytest.skip("Tencent room JSONL fixtures not found under versions/v4/data_clean/")

    native_bridge.require_native_module()

    games: list[dict[str, Any]] = []
    for idx, g in enumerate(iter_canonical_games(_TENCENT_TRAIN_PATH, allow_blind=False)):
        games.append(g)
        if idx + 1 >= 200:
            break
    val_games = list(iter_canonical_games(_TENCENT_VAL_PATH, allow_blind=False))
    games.extend(val_games)
    assert len(games) > 200, f"Expected > 200 real Tencent games, got {len(games)}"

    n_workers = min(8, os.cpu_count() or 4)
    chunks: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
    for i, g in enumerate(games):
        chunks[i % n_workers].append(g)
    chunks = [c for c in chunks if c]

    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        results = list(pool.map(_verify_real_games_chunk, chunks))

    tot_games = sum(r["games"] for r in results)
    tot_turns = sum(r["turns"] for r in results)
    tot_actions = sum(r["actions"] for r in results)
    tot_misses = sum(r["canonical_misses"] for r in results)
    assert tot_games == len(games)
    assert tot_turns > 10_000
    assert tot_actions > 100_000
    assert tot_misses == 0, f"Unexpected canonical misses on real Tencent games: {tot_misses}"

    for key in ("state", "hist", "act", "full", "bdist", "bmask", "bbomb"):
        peak = max(r["max_diffs"][key] for r in results)
        assert peak < _TOL_FEAT, f"Real Tencent games {key} peak diff {peak:.3e} >= {_TOL_FEAT}"


def test_l2_13_level_random_fuzz_parity() -> None:
    """Mirrored random 4-seat games across all 13 levels ('2'..'A') matching V4GuandanEnv 100%."""
    native_bridge.require_native_module()
    games_per_level = int(os.environ.get("DANKS_V4_PARITY_GAMES_PER_LEVEL", "100"))
    assert games_per_level >= 1

    base_seed = 20261208
    tasks = [(lvl_idx, games_per_level, base_seed) for lvl_idx in range(len(NATURAL_RANKS))]
    n_workers = min(len(tasks), max(1, min(8, os.cpu_count() or 4)))

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_level_fuzz_worker, tasks))

    tot_games = sum(r["games"] for r in results)
    tot_steps = sum(r["steps"] for r in results)
    tot_feat_checks = sum(r["feat_checks"] for r in results)
    assert tot_games == 13 * games_per_level
    assert tot_steps > tot_games * 30
    assert tot_feat_checks >= tot_games

    for key in ("state", "hist", "act", "full", "bdist", "bmask", "bbomb"):
        peak = max(r["max_diffs"][key] for r in results)
        assert peak < _TOL_FEAT, f"13-level fuzz {key} peak diff {peak:.3e} >= {_TOL_FEAT}"


def test_l2_seeded_conservation_determinism_and_seat_shift_symmetry() -> None:
    """Verify FastTable.reset_seeded 108-card conservation, determinism, and 4-way seat_shift symmetry."""
    cpp = native_bridge.require_native_module()
    t1 = cpp.FastTable()
    t2 = cpp.FastTable()

    for seed in range(1, 51):
        t1.reset_seeded(seed, -1, -1, 0)
        t2.reset_seeded(seed, -1, -1, 0)
        h1 = t1.hands_54()
        h2 = t2.hands_54()
        assert np.array_equal(h1, h2)
        assert int(h1.sum()) == 108
        assert all(int(h1[s].sum()) == 27 for s in range(4))
        assert np.all(h1.sum(axis=0) == 2)

        # Clockwise seat_shift=1 rotates hands by +1 seat and first_player by +1
        t2.reset_seeded(seed, int(t1.level_idx), int(t1.first_player), 1)
        h_rot = t2.hands_54()
        for s in range(4):
            assert np.array_equal(h_rot[(s + 1) % 4], h1[s])
        assert int(t2.first_player) == (int(t1.first_player) + 1) % 4

        # Deterministic greedy play produces exact symmetric bean outcomes under seat_shift=1
        while not t1.done:
            t1.step(t1.num_legal_actions - 1)
        while not t2.done:
            t2.step(t2.num_legal_actions - 1)
        assert int(t1.step_count) == int(t2.step_count)
        assert int(t2.winner_team) == 1 - int(t1.winner_team)
        for s in range(4):
            assert int(t2.bean_mult[(s + 1) % 4]) == int(t1.bean_mult[s])


def _extract_env_hands_4x27_u8(env: V4GuandanEnv) -> np.ndarray:
    game = env._require_active()
    c2i = CARD_TO_IDX
    dealt = np.empty((4, 27), dtype=np.uint8)
    for s in range(4):
        cards = [normalize_card(str(c)) for c in game.players[s].hand_cards]
        assert len(cards) == 27
        for k, c in enumerate(cards):
            dealt[s, k] = c2i[c]
    return dealt


def _pack_raw_actions_for_fable(
    raw_actions: list[tuple[Any, Any, Any]],
    lvl: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack V4GuandanEnv.raw_legal_actions into C++ (meta [N,3] u8, cards_flat u8, offsets [N+1] i32)."""
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    c2i = CARD_TO_IDX
    n = len(raw_actions)
    meta = np.zeros((n, 3), dtype=np.uint8)
    cards_flat_list: list[int] = []
    offsets = np.zeros((n + 1,), dtype=np.int32)
    cursor = 0
    for i, raw in enumerate(raw_actions):
        raw_k = str(raw[0])
        if raw_k == "PASS":
            meta[i, 0] = KIND_PASS_IDX
            meta[i, 1] = PASS_RANK_IDX
            meta[i, 2] = 0
        else:
            norm_k = normalize_kind(raw_k)
            raw_r = str(raw[1])
            norm_cards = [normalize_card(str(c)) for c in raw[2]]
            norm_r = (
                "BJ"
                if raw_r in ("B", "BJ", "SB")
                else ("RJ" if raw_r in ("R", "RJ", "HR") else ("T" if raw_r == "10" else raw_r))
            )
            if norm_r not in r2i:
                norm_r = infer_action_rank(norm_k, norm_cards, lvl)
            meta[i, 0] = k2i[norm_k]
            meta[i, 1] = r2i[norm_r]
            meta[i, 2] = len(norm_cards)
            for c in norm_cards:
                cards_flat_list.append(c2i[c])
            cursor += len(norm_cards)
        offsets[i + 1] = cursor
    cards_flat = np.asarray(cards_flat_list, dtype=np.uint8)
    return meta, cards_flat, offsets


def _pack_env_history_for_fable(
    history_events: list[dict[str, Any]],
    lvl: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack V4GuandanEnv.history_events into C++ (meta [H,5] i32, cards_flat u8, offsets [H+1] i32)."""
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX
    c2i = CARD_TO_IDX
    h_len = len(history_events)
    meta = np.zeros((h_len, 5), dtype=np.int32)
    cards_flat_list: list[int] = []
    offsets = np.zeros((h_len + 1,), dtype=np.int32)
    cursor = 0
    for i, ev in enumerate(history_events):
        p = int(ev["pos"])
        hk = str(ev["kind"])
        is_fl = 1 if bool(ev.get("is_free_lead", False)) else 0
        if hk == "PASS":
            meta[i] = (p, KIND_PASS_IDX, PASS_RANK_IDX, 0, is_fl)
        else:
            norm_k = normalize_kind(hk)
            raw_cards = ev.get("cards") or ()
            norm_cards = [normalize_card(str(c)) for c in raw_cards]
            raw_r = str(ev.get("rank", ""))
            norm_r = (
                "BJ"
                if raw_r in ("B", "BJ", "SB")
                else ("RJ" if raw_r in ("R", "RJ", "HR") else ("T" if raw_r == "10" else raw_r))
            )
            if norm_r not in r2i:
                norm_r = infer_action_rank(norm_k, norm_cards, lvl)
            meta[i] = (p, k2i[norm_k], r2i[norm_r], len(norm_cards), is_fl)
            for c in norm_cards:
                cards_flat_list.append(c2i[c])
            cursor += len(norm_cards)
        offsets[i + 1] = cursor
    cards_flat = np.asarray(cards_flat_list, dtype=np.uint8)
    return meta, cards_flat, offsets


def test_l2_fabledan_cpp_encoder_exact_parity() -> None:
    """L2 Item 3: FableDan C++ encoder vs external/fabledan/encode.py on 500+ turns & >512 truncation."""
    from DanKS_v4.rl.env_v4 import V4FableDanAgent, fabledan_assets_available

    if not fabledan_assets_available():
        pytest.skip("FableDan assets not available on this machine")

    cpp = native_bridge.require_native_module()
    fable_agent = V4FableDanAgent(backend="numpy")

    env = V4GuandanEnv()
    table = cpp.FastTable()
    rng = np.random.default_rng(20261209)
    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX

    checked_turns = 0
    max_raw_feat_diff = 0.0
    max_dedup_feat_diff = 0.0
    saw_truncated_seq = False
    target_turns = 500

    game_idx = 0
    while checked_turns < target_turns:
        lvl_idx = game_idx % len(NATURAL_RANKS)
        lvl = NATURAL_RANKS[lvl_idx]
        fp = game_idx % 4
        seed = 880_000 + game_idx
        game_idx += 1

        env.reset(seed=seed, level=lvl, first_player=fp)
        dealt = _extract_env_hands_4x27_u8(env)
        table.reset_from_hands(lvl_idx, fp, dealt, 0)

        while not env.done and checked_turns < target_turns:
            seat = env.current_seat
            assert seat == int(table.current_seat)

            # Sample ~50% of turns (always include lead turns and long-history turns)
            do_check = (
                (int(table.step_count) == 0)
                or (int(table.history_len) >= 120)
                or (float(rng.random()) < 0.45)
            )
            if do_check:
                py_tokens, py_feats = fable_agent.encode_env_decision(env)
                if len(py_tokens) == 512:
                    saw_truncated_seq = True

                # 1. Exact raw-action parity via encode_fabledan_raw(..., deduplicate=False)
                raw_meta, raw_cards, raw_offs = _pack_raw_actions_for_fable(
                    env.raw_legal_actions, lvl
                )
                hist_meta, hist_cards, hist_offs = _pack_env_history_for_fable(
                    env.history_events, lvl
                )
                hand_u8 = table.hands_54()[seat]
                left_i32 = np.asarray(env.public_counts, dtype=np.int32)
                is_fl = bool(table.is_free_lead)
                lead_k = KIND_PASS_IDX if is_fl else int(table.trick_kind)
                lead_r = PASS_RANK_IDX if is_fl else int(table.trick_rank)
                lead_s = 0 if is_fl else int(table.trick_size)
                lead_cards_u8: np.ndarray | None = None
                if not is_fl:
                    ga = env._require_active().state.greater_action
                    lead_cards_u8 = np.asarray(
                        [c2i[normalize_card(str(c))] for c in ga.cards], dtype=np.uint8
                    )

                c_toks, c_len, c_feats, c_u2c, c_c2u, _c_sem = cpp.encode_fabledan_raw(
                    seat,
                    lvl_idx,
                    hand_u8,
                    left_i32,
                    is_fl,
                    lead_k,
                    lead_r,
                    lead_s,
                    lead_cards_u8,
                    hist_meta,
                    hist_cards,
                    hist_offs,
                    raw_meta,
                    raw_cards,
                    raw_offs,
                    False,
                )
                assert int(c_len) == len(py_tokens), (
                    f"Token len mismatch game={game_idx} step={table.step_count}: "
                    f"cpp={c_len} vs py={len(py_tokens)}"
                )
                assert c_toks[: int(c_len)].tolist() == list(py_tokens), (
                    f"Token content mismatch game={game_idx} step={table.step_count}"
                )
                assert np.all(c_toks[int(c_len) :] == 0), "Trailing FableDan tokens must be PAD=0"
                assert c_feats.shape == py_feats.shape
                raw_diff = float(np.max(np.abs(c_feats - py_feats)))
                if raw_diff > max_raw_feat_diff:
                    max_raw_feat_diff = raw_diff
                assert raw_diff < 1e-6, f"Raw FableDan feat diff {raw_diff:.3e} >= 1e-6"

                # 2. Exact canonical table deduplicated encoding parity vs raw unique feature set
                t_toks, t_len, t_ufeats, t_u2c, t_c2u, t_sem = cpp.encode_fabledan_table(
                    table, seat
                )
                assert int(t_len) == len(py_tokens)
                assert t_toks[: int(t_len)].tolist() == list(py_tokens)
                assert t_c2u.shape == (int(table.num_legal_actions),)
                assert t_u2c.shape == (int(t_ufeats.shape[0]),)
                assert t_sem.shape == (int(t_ufeats.shape[0]),)
                # Earliest-index invariant: unique_to_canon is strictly ascending
                assert np.all(np.diff(t_u2c) > 0)
                assert np.array_equal(t_c2u[t_u2c], np.arange(len(t_u2c), dtype=np.int32))

                # Compare unique 80-dim feature vector SETS between raw_legal_actions and C++ FastTable!
                py_unique_map: dict[bytes, np.ndarray] = {}
                for row in py_feats:
                    key = np.ascontiguousarray(row, dtype=np.float32).tobytes()
                    if key not in py_unique_map:
                        py_unique_map[key] = row

                assert int(t_ufeats.shape[0]) == len(py_unique_map), (
                    f"Unique 80-dim feature set size mismatch game={game_idx} step={table.step_count}: "
                    f"cpp_canon={t_ufeats.shape[0]} vs py_raw={len(py_unique_map)}"
                )
                cpp_unique_bytes = {
                    np.ascontiguousarray(row, dtype=np.float32).tobytes() for row in t_ufeats
                }
                if cpp_unique_bytes != set(py_unique_map.keys()):
                    # Fall back to exact <1e-6 nearest-row check if float rounding differed by 1 ULP
                    py_mat = np.stack(list(py_unique_map.values()), axis=0)
                    for row in t_ufeats:
                        d_min = float(np.min(np.max(np.abs(py_mat - row[None, :]), axis=1)))
                        max_dedup_feat_diff = max(max_dedup_feat_diff, d_min)
                        assert d_min < 1e-6, f"Unmatched FableDan unique row diff={d_min:.3e}"

                checked_turns += 1

            obs = env.get_observation(recording=False)
            n_act = len(obs.canonical_actions)
            assert n_act == int(table.num_legal_actions)
            chosen = int(rng.integers(0, n_act))
            env.step(obs.canonical_actions[chosen])
            table.step(chosen)

    # Also explicitly verify >512-token truncation parity on a synthetic 200-event history!
    long_events_py: list[dict[str, Any]] = []
    for k in range(200):
        long_events_py.append(
            {
                "pos": k % 4,
                "kind": "Single",
                "rank": NATURAL_RANKS[k % 13],
                "cards": (f"S{NATURAL_RANKS[k % 13]}",),
                "is_free_lead": (k % 4 == 0),
            }
        )
    env.reset(seed=999_001, level="7", first_player=0)
    env.history_events[:] = long_events_py
    py_trunc_toks, py_trunc_feats = fable_agent.encode_env_decision(env)
    assert len(py_trunc_toks) == 512

    h_meta, h_cards, h_offs = _pack_env_history_for_fable(long_events_py, "7")
    r_meta, r_cards, r_offs = _pack_raw_actions_for_fable(env.raw_legal_actions, "7")
    t_hand = np.zeros((CARD_DIM,), dtype=np.uint8)
    for c in env._require_active().players[env.current_seat].hand_cards:
        t_hand[c2i[normalize_card(str(c))]] += 1
    c_toks, c_len, c_feats, _, _, _ = cpp.encode_fabledan_raw(
        env.current_seat,
        NATURAL_RANKS.index("7"),
        t_hand,
        np.asarray(env.public_counts, dtype=np.int32),
        True,
        KIND_PASS_IDX,
        PASS_RANK_IDX,
        0,
        None,
        h_meta,
        h_cards,
        h_offs,
        r_meta,
        r_cards,
        r_offs,
        False,
    )
    assert int(c_len) == 512
    assert c_toks.tolist() == list(py_trunc_toks), ">512-token truncation mismatch!"
    assert float(np.max(np.abs(c_feats - py_trunc_feats))) < 1e-6

    assert checked_turns >= target_turns
    assert max_raw_feat_diff < 1e-6
    assert max_dedup_feat_diff < 1e-6


def test_l2_fabledan_canonical_vs_raw_mirrored_statistical_parity() -> None:
    """L2 Item 4b: Mirrored self-play between BatchedTorchFableModel(C++ canonical) vs (Python raw).

    Verifies via ``paired_bootstrap_ci`` that canonical suit tie-breaking introduces zero
    statistically significant strength drift (95% CI covers 0 bean delta and 0.50 win rate; p > 0.05).
    Set ``DANKS_V4_FABLE_MIRROR_PAIRS=250`` to run the full 500-game mirrored parity check.
    """
    import torch

    from DanKS_v4.model.fabledan_gpu import BatchedTorchFableModel
    from DanKS_v4.rl.env_v4 import V4FableDanAgent, fabledan_assets_available
    from DanKS_v4.rl.eval_arena import paired_bootstrap_ci

    if not fabledan_assets_available():
        pytest.skip("FableDan assets not available on this machine")

    cpp = native_bridge.require_native_module()
    n_pairs = int(os.environ.get("DANKS_V4_FABLE_MIRROR_PAIRS", "20"))
    assert n_pairs >= 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fable_model = BatchedTorchFableModel.from_npz(device=device)
    py_encoder = V4FableDanAgent(backend="numpy")

    # Run batches of concurrent games so GPU BatchedTorchFableModel evaluates both sides fast.
    total_games = n_pairs * 2
    pair_leg_beans = np.zeros((n_pairs, 2), dtype=np.float64)

    batch_games = min(32, total_games)
    next_game_idx = 0

    class _MirrorGame:
        __slots__ = ("pair_idx", "leg_idx", "canon_team", "lvl_idx", "env", "outcome")

        def __init__(self, g_idx: int) -> None:
            self.pair_idx = g_idx // 2
            self.leg_idx = g_idx % 2
            # Leg 0: canonical plays Team 0 {0,2}, raw plays Team 1 {1,3}.
            # Leg 1: same exact deal, canonical plays Team 1 {1,3}, raw plays Team 0 {0,2}.
            self.canon_team = self.leg_idx
            self.lvl_idx = self.pair_idx % len(NATURAL_RANKS)
            lvl = NATURAL_RANKS[self.lvl_idx]
            fp = self.pair_idx % 4
            seed = 770_000 + self.pair_idx
            self.env = V4GuandanEnv()
            self.env.reset(seed=seed, level=lvl, first_player=fp)
            self.outcome: Any = None

    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX

    active: list[_MirrorGame] = []
    while len(active) < batch_games and next_game_idx < total_games:
        active.append(_MirrorGame(next_game_idx))
        next_game_idx += 1

    with torch.inference_mode():
        while active:
            # Advance any N==1 turns immediately without GPU call
            pending_gpu: list[
                tuple[_MirrorGame, bool, list[int], np.ndarray, Any, Any]
            ] = []
            still_active: list[_MirrorGame] = []

            for g in active:
                while not g.env.done:
                    seat = g.env.current_seat
                    use_canon = (seat % 2) == g.canon_team
                    if use_canon:
                        obs = g.env.get_observation(recording=False)
                        n_act = len(obs.canonical_actions)
                        if n_act == 1:
                            _, g.outcome = g.env.step(obs.canonical_actions[0])
                            continue
                        # Encode canonical actions with C++ FableDan encoder + dedup
                        game = g.env._require_active()
                        hand_u8 = np.zeros((CARD_DIM,), dtype=np.uint8)
                        for c in game.players[seat].hand_cards:
                            hand_u8[c2i[normalize_card(str(c))]] += 1
                        left_i32 = np.asarray(g.env.public_counts, dtype=np.int32)
                        ga = game.state.greater_action
                        is_fl = bool(game.action_first) or (ga.type in (None, "PASS"))
                        if is_fl:
                            lead_k, lead_r, lead_s, lead_cards_u8 = (
                                KIND_PASS_IDX,
                                PASS_RANK_IDX,
                                0,
                                None,
                            )
                        else:
                            lk_str = normalize_kind(str(ga.type))
                            lc_norm = [normalize_card(str(c)) for c in ga.cards]
                            lr_str = infer_action_rank(lk_str, lc_norm, g.env.level)
                            lead_k = k2i[lk_str]
                            lead_r = r2i[lr_str]
                            lead_s = len(lc_norm)
                            lead_cards_u8 = np.asarray([c2i[c] for c in lc_norm], dtype=np.uint8)

                        h_meta, h_cards, h_offs = _pack_env_history_for_fable(
                            g.env.history_events, g.env.level
                        )
                        c_meta = np.zeros((n_act, 3), dtype=np.uint8)
                        c_cards_list: list[int] = []
                        c_offs = np.zeros((n_act + 1,), dtype=np.int32)
                        cur_c = 0
                        for ci_i, ca in enumerate(obs.canonical_actions):
                            if ca.kind == "PASS":
                                c_meta[ci_i] = (KIND_PASS_IDX, PASS_RANK_IDX, 0)
                            else:
                                c_meta[ci_i] = (k2i[ca.kind], r2i[ca.rank], len(ca.cards))
                                for cc in ca.cards:
                                    c_cards_list.append(c2i[cc])
                                cur_c += len(ca.cards)
                            c_offs[ci_i + 1] = cur_c

                        toks, slen, ufeats, u2c, _c2u, _sem = cpp.encode_fabledan_raw(
                            seat,
                            g.lvl_idx,
                            hand_u8,
                            left_i32,
                            is_fl,
                            lead_k,
                            lead_r,
                            lead_s,
                            lead_cards_u8,
                            h_meta,
                            h_cards,
                            h_offs,
                            c_meta,
                            np.asarray(c_cards_list, dtype=np.uint8),
                            c_offs,
                            True,
                        )
                        if ufeats.shape[0] == 1:
                            _, g.outcome = g.env.step(obs.canonical_actions[int(u2c[0])])
                            continue
                        pending_gpu.append(
                            (g, True, toks[: int(slen)].tolist(), ufeats, u2c, obs.canonical_actions)
                        )
                        break
                    else:
                        n_raw = len(g.env.raw_legal_actions)
                        if n_raw == 1:
                            _, g.outcome = g.env.step(0)
                            continue
                        py_toks, py_feats = py_encoder.encode_env_decision(g.env)
                        # Deduplicate raw features preserving earliest raw index (exact V4FableDanAgent tiebreak)
                        uniq_rows: list[np.ndarray] = []
                        uniq_raw_idx: list[int] = []
                        seen_b: dict[bytes, int] = {}
                        for ri, row in enumerate(py_feats):
                            key = row.tobytes()
                            if key not in seen_b:
                                seen_b[key] = len(uniq_rows)
                                uniq_rows.append(row)
                                uniq_raw_idx.append(ri)
                        if len(uniq_rows) == 1:
                            _, g.outcome = g.env.step(uniq_raw_idx[0])
                            continue
                        pending_gpu.append(
                            (
                                g,
                                False,
                                list(py_toks),
                                np.ascontiguousarray(np.stack(uniq_rows, axis=0), dtype=np.float32),
                                uniq_raw_idx,
                                None,
                            )
                        )
                        break

                if g.env.done:
                    outcome = g.outcome
                    assert outcome is not None
                    pair_leg_beans[g.pair_idx, g.leg_idx] = float(
                        outcome.bean_mult_by_seat[g.canon_team]
                    )
                    if next_game_idx < total_games:
                        still_active.append(_MirrorGame(next_game_idx))
                        next_game_idx += 1
                else:
                    still_active.append(g)

            if pending_gpu:
                bsz = len(pending_gpu)
                t_max = max(len(item[2]) for item in pending_gpu)
                tok_mat = np.zeros((bsz, t_max), dtype=np.int64)
                lens_arr = np.zeros((bsz,), dtype=np.int64)
                offsets = np.zeros((bsz + 1,), dtype=np.int64)
                feat_chunks: list[np.ndarray] = []
                cur = 0
                for bi, item in enumerate(pending_gpu):
                    tlist = item[2]
                    tok_mat[bi, : len(tlist)] = tlist
                    lens_arr[bi] = len(tlist)
                    fmat = item[3]
                    feat_chunks.append(fmat)
                    cur += int(fmat.shape[0])
                    offsets[bi + 1] = cur

                flat_feats = np.ascontiguousarray(np.concatenate(feat_chunks, axis=0), dtype=np.float32)
                chosen_u, _ = fable_model.select_actions(
                    torch.from_numpy(tok_mat).to(device),
                    torch.from_numpy(lens_arr).to(device),
                    torch.from_numpy(flat_feats).to(device),
                    torch.from_numpy(offsets).to(device),
                    temperature=0.0,
                )
                chosen_u_cpu = chosen_u.cpu().tolist()

                for bi, (g, use_canon, _tl, _fm, idx_map, canon_acts) in enumerate(pending_gpu):
                    u_pick = int(chosen_u_cpu[bi])
                    if use_canon:
                        c_idx = int(idx_map[u_pick])
                        _, g.outcome = g.env.step(canon_acts[c_idx])
                    else:
                        _, g.outcome = g.env.step(int(idx_map[u_pick]))

            active = still_active

    ci = paired_bootstrap_ci(pair_leg_beans, B=2000, seed=20261209)
    # Two-sided p > 0.05 equivalence: 95% CI covers 0 bean delta AND 0.50 win rate.
    assert ci["ci_low"] <= 0.0 <= ci["ci_high"], (
        f"Canonical vs Raw FableDan bean delta CI {ci['ci95']} excludes 0 "
        f"(mean={ci['mean']:.4f}, wr={ci['win_rate']:.4f}, n_pairs={n_pairs})"
    )
    assert ci["win_rate_ci_low"] <= 0.50 <= ci["win_rate_ci_high"], (
        f"Canonical vs Raw FableDan win-rate CI {ci['win_rate_ci95']} excludes 0.50 "
        f"(wr={ci['win_rate']:.4f}, mean={ci['mean']:.4f}, n_pairs={n_pairs})"
    )


def test_l2_schema_v2_specific_features_bit_exact_parity() -> None:
    """Explicit < 1e-6 Python <-> C++20 parity on every Schema v2 feature (history, stats>64, first_finisher, actions)."""
    from DanKS_v4.core import schema as S

    cpp = native_bridge.require_native_module()
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX

    # 1. Persistent stats & pass-void beyond 64 turns + backward remaining_after + first_finisher auto & explicit
    long_hist: list[dict[str, Any]] = []
    for _ in range(18):
        long_hist.append({"pos": 1, "kind": "Single", "rank": "7", "cards": ("S7",), "is_free_lead": True})
        long_hist.append({"pos": 2, "kind": "PASS", "rank": "PASS", "cards": (), "is_free_lead": False})
        long_hist.append({"pos": 3, "kind": "PASS", "rank": "PASS", "cards": (), "is_free_lead": False})
        long_hist.append({"pos": 0, "kind": "PASS", "rank": "PASS", "cards": (), "is_free_lead": False})
    long_hist.append({"pos": 2, "kind": "Bomb", "rank": "8", "cards": ("S8", "C8", "D8", "H5"), "is_free_lead": True})
    long_hist.append({"pos": 3, "kind": "PASS", "rank": "PASS", "cards": (), "is_free_lead": False})
    long_hist.append({"pos": 0, "kind": "PASS", "rank": "PASS", "cards": (), "is_free_lead": False})
    long_hist.append({"pos": 1, "kind": "StraightFlush", "rank": "T", "cards": ("S6", "S7", "S8", "S9", "ST"), "is_free_lead": False})
    long_hist.append({"pos": 2, "kind": "FourKings", "rank": "RJ", "cards": ("BJ", "BJ", "RJ", "RJ"), "is_free_lead": False})
    long_hist.append({"pos": 3, "kind": "PASS", "rank": "PASS", "cards": (), "is_free_lead": False})
    long_hist.append({"pos": 0, "kind": "PASS", "rank": "PASS", "cards": (), "is_free_lead": False})
    long_hist.append({"pos": 1, "kind": "PASS", "rank": "PASS", "cards": (), "is_free_lead": False})
    assert len(long_hist) == 80  # > HISTORY_LEN=64!

    lvl = "5"
    lvl_idx = level_to_idx(lvl)
    hand = ["S2", "H2", "C2", "D2", "SA", "H5"]
    hand_u8 = _hand_labels_to_u8(hand)
    pub_counts_rel = [6, 1, 0, 2]
    pub_counts_i32 = np.asarray(pub_counts_rel, dtype=np.int32)
    played_rel_lists = [[], ["S7", "S6"], ["H5", "BJ", "RJ"], ["D4"]]
    played_rel_u8 = np.stack([_hand_labels_to_u8(x) for x in played_rel_lists], axis=0)
    played_rel_f32 = played_rel_u8.astype(np.float32)

    hist_hx7 = _infer_history_rows_i32(long_hist, lvl, lvl_idx)
    assert hist_hx7.shape == (80, 7)
    st_cpp = np.empty((STATE_DIM,), dtype=np.float32)
    hi_cpp = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    full_cpp = np.empty((FULL_STATE_DIM,), dtype=np.float32)
    all_hands = [hand, ["S3"], [], ["S4", "D4"]]
    all_hands_u8 = np.stack([_hand_labels_to_u8(h) for h in all_hands], axis=0)

    for my_seat in range(4):
        for ff_arg in (None, -1, 0, 1, 2, 3):
            py_s, py_h = encode_public_state(
                my_seat,
                lvl,
                hand,
                pub_counts_rel,
                played_rel_f32,
                "Lead",
                None,
                0,
                None,
                None,
                long_hist,
                first_finisher_rel=ff_arg,
            )
            py_f = encode_privileged_full_state(my_seat, lvl, all_hands, 1, py_s)
            cpp.encode_public_state_raw_into(
                my_seat,
                lvl_idx,
                hand_u8,
                pub_counts_i32,
                played_rel_u8,
                True,
                KIND_PASS_IDX,
                PASS_RANK_IDX,
                0,
                None,
                -1,
                hist_hx7,
                st_cpp,
                hi_cpp,
                ff_arg,
            )
            cpp.encode_full_state_raw_into(my_seat, lvl_idx, all_hands_u8, 1, st_cpp, full_cpp)
            assert float(np.max(np.abs(st_cpp - py_s))) < _TOL_FEAT
            assert float(np.max(np.abs(hi_cpp - py_h))) < _TOL_FEAT
            assert float(np.max(np.abs(full_cpp - py_f))) < _TOL_FEAT

    # Also test (H, 5) backward remaining_after parity when history has no wilds
    no_wild_hist = [ev for ev in long_hist if "H5" not in (ev.get("cards") or ())]
    hist_hx5 = _infer_history_rows_i32(no_wild_hist, lvl, lvl_idx)[:, :5].copy()
    py_s5, py_h5 = encode_public_state(
        0, lvl, hand, pub_counts_rel, played_rel_f32, "Lead", None, 0, None, None, no_wild_hist
    )
    cpp.encode_public_state_raw_into(
        0, lvl_idx, hand_u8, pub_counts_i32, played_rel_u8, True, KIND_PASS_IDX, PASS_RANK_IDX, 0, None, -1, hist_hx5, st_cpp, hi_cpp
    )
    assert float(np.max(np.abs(st_cpp - py_s5))) < _TOL_FEAT
    assert float(np.max(np.abs(hi_cpp - py_h5))) < _TOL_FEAT

    # 2. All Schema v2 action features across normal levels & level='A'
    for test_lvl in ("2", "5", "A"):
        tl_idx = level_to_idx(test_lvl)
        w_lbl = f"H{test_lvl}"
        act_hand = [
            "BJ", "BJ", "RJ", "RJ",
            "S3", "S3", "H3", "H3", "C3", "C3", "D3", "D3",
            "S6", "S7", "S8", "S9", "ST",
            "S4", "H4", "C4",
            w_lbl, "SA", "DA", "S2",
        ]
        clean_hand: list[str] = []
        seen_c: dict[str, int] = {}
        for c in act_hand:
            if seen_c.get(c, 0) < 2:
                seen_c[c] = seen_c.get(c, 0) + 1
                clean_hand.append(c)
        ch_u8 = _hand_labels_to_u8(clean_hand)

        for is_fl, tk_str, tr_str, tsz, pub_rel in (
            (True, "Lead", "PASS", 0, [len(clean_hand), 1, 2, 5]),
            (True, "Lead", "PASS", 0, [len(clean_hand), 5, 1, 1]),
            (False, "Pair", "RJ", 2, [len(clean_hand), 2, 1, 3]),  # only bomb response!
            (False, "Single", "3", 1, [len(clean_hand), 2, 5, 1]),  # mixed follow
        ):
            tk = KIND_PASS_IDX if is_fl else k2i[tk_str]
            tr = PASS_RANK_IDX if is_fl else r2i[tr_str]
            meta_u8, cards_flat_u8, offs_i32 = cpp.generate_canonical_actions(
                ch_u8, tl_idx, is_fl, tk, tr, tsz
            )
            cpp_tups = _decode_cpp_actions(meta_u8, cards_flat_u8, offs_i32)
            py_canon = [
                CanonicalAction(i, i, k, r, cs, (k, r, cs))
                for i, (k, r, cs) in enumerate(cpp_tups)
            ]
            py_act = encode_actions_vectorized(clean_hand, test_lvl, py_canon, pub_rel, tk_str)
            act_cpp = np.empty((len(py_canon), ACTION_DIM), dtype=np.float32)
            cpp.encode_actions_raw_into(
                ch_u8,
                tl_idx,
                meta_u8,
                cards_flat_u8,
                offs_i32,
                np.asarray(pub_rel, dtype=np.int32),
                is_fl,
                tk,
                act_cpp,
            )
            assert float(np.max(np.abs(act_cpp - py_act))) < _TOL_FEAT

            if (not is_fl) and tk_str == "Pair" and tr_str == "RJ":
                assert np.all(act_cpp[:, S.ACTION_COL_ONLY_BOMB_RESPONSE] == 1.0)
                assert np.all(py_act[:, S.ACTION_COL_ONLY_BOMB_RESPONSE] == 1.0)
                tier_max: dict[str, float] = {}
                for row_i, (k, _r, cs) in enumerate(cpp_tups):
                    if k == "Bomb":
                        tag = f"{len(cs)}B"
                    elif k in ("StraightFlush", "FourKings"):
                        tag = k
                    else:
                        continue
                    v = float(act_cpp[row_i, S.ACTION_COL_MONOTONIC_BEAT_KEY])
                    tier_max[tag] = max(tier_max.get(tag, -1.0), v)
                for lo_t, hi_t in (
                    ("4B", "5B"),
                    ("5B", "StraightFlush"),
                    ("StraightFlush", "6B"),
                    ("6B", "7B"),
                    ("7B", "8B"),
                    ("8B", "FourKings"),
                ):
                    assert lo_t in tier_max and hi_t in tier_max
                    assert tier_max[lo_t] < tier_max[hi_t], f"Order broken: {lo_t}={tier_max[lo_t]} vs {hi_t}={tier_max[hi_t]}"

    # 3. FastTable incremental stats + first_finisher_rel parity vs Python V4GuandanEnv across a >64-step game!
    py_env = V4GuandanEnv(max_steps=512)
    table = cpp.FastTable(max_steps=512)
    saw_gt64_and_finisher = False
    for seed in range(9000, 9020):
        py_env.reset(seed=seed, level="5", first_player=0)
        dealt = _extract_env_hands_4x27_u8(py_env)
        table.reset_from_hands(level_to_idx("5"), 0, dealt, 0)
        rng_g = random.Random(seed)
        while not py_env.done:
            seat = py_env.current_seat
            obs = py_env.get_observation(recording=True)
            assert obs.state_vec is not None and obs.history_mat is not None and obs.action_mat is not None
            py_full = obs.full_state_fn(0)
            table.encode_public_state_into(seat, st_cpp, hi_cpp)
            act_cpp = np.empty((len(obs.canonical_actions), ACTION_DIM), dtype=np.float32)
            table.encode_actions_into(seat, act_cpp)
            table.encode_full_state_into(seat, 0, st_cpp, full_cpp)

            assert float(np.max(np.abs(st_cpp - obs.state_vec))) < _TOL_FEAT
            assert float(np.max(np.abs(hi_cpp - obs.history_mat))) < _TOL_FEAT
            assert float(np.max(np.abs(act_cpp - obs.action_mat))) < _TOL_FEAT
            assert float(np.max(np.abs(full_cpp - py_full))) < _TOL_FEAT

            if int(table.history_len) > 64 and py_env.first_finisher_abs is not None:
                saw_gt64_and_finisher = True
                ff_rel = (py_env.first_finisher_abs - seat) % 4
                assert st_cpp[S.STATE_OFFSET_FIRST_FINISHER + 1 + ff_rel] == 1.0
                ff_in_full = S.FULL_STATE_OFFSET_PUBLIC_SUMMARY + (
                    S.STATE_OFFSET_FIRST_FINISHER - S.STATE_PUBLIC_SUMMARY_OFFSET
                )
                assert full_cpp[ff_in_full + 1 + ff_rel] == 1.0

            pick = rng_g.randrange(len(obs.canonical_actions))
            py_env.step(obs.canonical_actions[pick])
            table.step(pick)
        if saw_gt64_and_finisher:
            break
    assert saw_gt64_and_finisher, "Expected at least one game with >64 turns and an active first_finisher"


