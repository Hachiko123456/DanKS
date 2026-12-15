"""Comprehensive parity & verification suite for DanKS v5.0 (`danks_v5_schema_v3`) C++20 native engine.

Verifies:
  1. `generate_cpp_schema.py --check` passes with zero byte drift.
  2. `native_bridge.is_native_available()` is True, `SCHEMA_SHA256` & `SCHEMA_VERSION` match,
     and the loaded binary lives strictly under `<repo_root>/build/native_v5/`.
  3. Across 45+ real games from `versions/v4/data_clean/tencent_room_val.jsonl` (including `>64` and
     `>128`-step turns), C++20 matches Python `DanKS_v5.core.features` with `max_abs_diff < 1e-5`
     (target `< 1e-6`) on ALL 7 outputs:
     `state [606]`, `history [128, 42]`, `actions [N, 144]`, `belief_dist [3, 16]`,
     `belief_mask [16]`, `belief_bombs [15]`, `full_state [698]`, PLUS bit-exact canonical action lists.
  4. `FastTable` lockstep feature parity vs Python `DanKS_v5.core.features` across full seeded games
     (including games exceeding 64 and 128 turns).
  5. `extract_bc_game` C++20 matches Python `_extract_single_game_v5` on `state_feats`, `history`,
     `flat_actions`, `lengths`, `target_local_idx`, `belief_dist`, `belief_mask`, `belief_bombs [15]`,
     `step_hist_len [uint16]`, and `canonical_miss_count == 0`.
  6. `BatchedEnvPool` (`VectorizedEnvPool`) steps 32 concurrent games cleanly to completion with
     valid 1:2:4 payouts and finite Schema v3 tensors across all neural + FableDan + v4.6 champ slots.
  7. `FastTable.clone()` + `redeal_hidden_hands(my_seat, seed)` + `sample_consistent_world(my_seat, seed)`
     preserve 108-card conservation, exact `my_seat` hand, exact 3 hidden seat card counts (incl.
     finished seats), clone isolation, determinism, and distinct deals across different seeds.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

_TESTS_DIR = Path(__file__).resolve().parent
_V5_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _V5_ROOT.parents[1]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guandan.engine.moves import Moves  # noqa: E402
from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH, iter_canonical_games  # noqa: E402

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.canonical import (  # noqa: E402
    CanonicalAction,
    deduplicate_legal_actions,
    infer_action_rank,
    match_human_action_to_canonical,
)
from DanKS_v5.core.features import (  # noqa: E402
    encode_actions_vectorized,
    encode_belief_targets,
    encode_privileged_full_state,
    encode_public_state,
)
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_DIM,
    ACTION_KINDS,
    ACTION_KIND_TO_IDX,
    ALL_RANKS,
    ALL_RANK_TO_IDX,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    BJ_CARD_IDX,
    CARD_DIM,
    CARD_TO_IDX,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    IDX_TO_CARD,
    KIND_PASS_IDX,
    NATURAL_RANKS,
    NUM_LEVELS,
    PASS_RANK_IDX,
    RJ_CARD_IDX,
    SCHEMA_SHA256,
    SCHEMA_VERSION,
    STATE_DIM,
    card_to_engine,
    kind_to_engine,
    level_to_idx,
    normalize_card,
    normalize_kind,
)
from DanKS_v5.training.bc_dataset import (  # noqa: E402
    DOMAIN_KSCB,
    DOMAIN_TENCENT,
    _extract_single_game_v5,
    resolve_kept_seats,
)

_TENCENT_VAL_PATH = _V4_ROOT / "data_clean" / "tencent_room_val.jsonl"
_TOL = 1e-5
_STRICT_TOL = 1e-6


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


def _decode_cpp_to_canonical_actions(
    meta: np.ndarray,
    cards_flat: np.ndarray,
    offsets: np.ndarray,
) -> list[CanonicalAction]:
    n = int(meta.shape[0])
    out: list[CanonicalAction] = []
    for i in range(n):
        k = ACTION_KINDS[int(meta[i, 0])]
        r = ALL_RANKS[int(meta[i, 1])]
        lo = int(offsets[i])
        hi = int(offsets[i + 1])
        cs = tuple(IDX_TO_CARD[int(cards_flat[j])] for j in range(lo, hi))
        out.append(CanonicalAction(i, i, k, r, cs, (k, r, cs)))
    return out


def _u8_vec_to_card_list(vec_u8: np.ndarray) -> list[str]:
    cards: list[str] = []
    for c_idx in range(CARD_DIM):
        cnt = int(vec_u8[c_idx])
        if cnt > 0:
            cards.extend([IDX_TO_CARD[c_idx]] * cnt)
    return cards


def test_schema_sync_and_native_bridge() -> None:
    """1. Verify `generate_cpp_schema.py --check` & `native_bridge` load + SHA256 guard."""
    gen_script = _V5_ROOT / "native" / "generate_cpp_schema.py"
    proc = subprocess.run(
        [sys.executable, str(gen_script), "--check"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"generate_cpp_schema.py --check failed:\n{proc.stderr}\n{proc.stdout}"

    assert native_bridge.is_native_available(), f"Native module unavailable: {native_bridge.native_status()}"
    mod = native_bridge.require_native_module()
    status = native_bridge.native_status()
    assert status["available"] is True
    assert status["schema_version"] == SCHEMA_VERSION == mod.SCHEMA_VERSION
    assert status["schema_sha256"] == SCHEMA_SHA256 == mod.SCHEMA_SHA256
    assert mod.STATE_DIM == STATE_DIM == 606
    assert mod.HISTORY_LEN == HISTORY_LEN == 128
    assert mod.HISTORY_DIM == HISTORY_DIM == 42
    assert mod.ACTION_DIM == ACTION_DIM == 144
    assert mod.FULL_STATE_DIM == FULL_STATE_DIM == 698
    assert mod.BELIEF_BOMB_DIM == BELIEF_BOMB_DIM == 15
    assert mod.NUM_OPPONENT_BUCKETS == 5
    assert hasattr(mod, "BatchedEnvPool") and mod.BatchedEnvPool is mod.VectorizedEnvPool

    mod_path = Path(status["module_path"]).resolve()
    expected_dir = (_REPO_ROOT / "build" / "native_v5").resolve()
    assert mod_path.parent == expected_dir, f"Unexpected binary dir: {mod_path} (expected {expected_dir})"
    print(f"[PASS] Schema sync & native_bridge: {mod_path.name} SHA256={SCHEMA_SHA256[:16]}...")


def test_real_games_7_tensor_parity() -> None:
    """2. Verify C++20 vs Python parity (< 1e-6) across 45 real Tencent val games incl. >64 & >128 steps."""
    assert _TENCENT_VAL_PATH.is_file(), f"Missing {_TENCENT_VAL_PATH}"
    cpp = native_bridge.require_native_module()

    games: list[dict[str, Any]] = []
    for g in iter_canonical_games(_TENCENT_VAL_PATH, manifest_path=DEFAULT_MANIFEST_PATH, allow_blind=False):
        games.append(g)
        if len(games) >= 50:
            break

    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX

    state_buf = np.empty((STATE_DIM,), dtype=np.float32)
    hist_buf = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    full_buf = np.empty((FULL_STATE_DIM,), dtype=np.float32)
    bdist_buf = np.empty((BELIEF_SEATS, BELIEF_CATS), dtype=np.float32)
    bmask_buf = np.empty((BELIEF_CATS,), dtype=np.float32)
    bbomb_buf = np.empty((BELIEF_BOMB_DIM,), dtype=np.float32)

    turns_checked = 0
    turns_gt64 = 0
    turns_gt128 = 0
    total_actions = 0
    canonical_misses = 0
    max_diffs: dict[str, float] = {
        "state": 0.0,
        "history": 0.0,
        "actions": 0.0,
        "belief_dist": 0.0,
        "belief_mask": 0.0,
        "belief_bombs": 0.0,
        "full_state": 0.0,
    }

    for g_idx, game in enumerate(games):
        lvl = str(game["level"])
        lvl_idx = level_to_idx(lvl)
        wild_lbl = f"H{lvl}"
        w_idx = c2i[wild_lbl]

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
        history_rows_8: list[tuple[int, int, int, int, int, int, int, int]] = []

        last_play_eng: list[Any] | None = None
        last_kind_canon: str | None = None
        last_rank_canon: str | None = None
        last_cards_canon: list[str] | None = None
        last_size = 0
        last_player_abs: int | None = None

        for step_i, act in enumerate(game["actions"]):
            p = int(act["player"])
            is_fl = bool(act["free_lead_before"])
            if is_fl:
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

            # Check every 3rd step + ALL steps > 64 (covers full >64 and >128 trajectories thoroughly)
            h_len = len(history_events)
            should_check = (step_i % 3 == 0) or (h_len > 64)
            if should_check:
                eng_hand = [card_to_engine(c) for c in hands[p]]
                mv = Moves()
                if last_play_eng is None:
                    mv.parse_first_action(eng_hand, eng_hand.count(wild_lbl), lvl)
                else:
                    mv.parse_second_action(eng_hand, eng_hand.count(wild_lbl), lvl, last_play_eng, None, None)
                py_canon = deduplicate_legal_actions(hands[p], lvl, mv)

                t_kind = KIND_PASS_IDX if is_fl else k2i[last_kind_canon]  # type: ignore[index]
                t_rank = PASS_RANK_IDX if is_fl else r2i[last_rank_canon]  # type: ignore[index]
                t_size = 0 if is_fl else last_size

                meta_u8, cards_flat_u8, offs_i32 = cpp.generate_canonical_actions(
                    hands_u8[p], lvl_idx, is_fl, t_kind, t_rank, t_size
                )
                cpp_tups = _decode_cpp_actions(meta_u8, cards_flat_u8, offs_i32)
                py_tups = [(ca.kind, ca.rank, ca.cards) for ca in py_canon]
                assert cpp_tups == py_tups, (
                    f"Action list mismatch game={g_idx} step={step_i} lvl={lvl}: "
                    f"len(cpp)={len(cpp_tups)} vs len(py)={len(py_tups)}"
                )
                n_act = len(py_canon)
                total_actions += n_act

                t_idx = match_human_action_to_canonical(
                    "PASS" if act_is_pass else cname,
                    "PASS" if act_is_pass else inferred_r,
                    [] if act_is_pass else cards,
                    lvl,
                    hands[p],
                    py_canon,
                )
                if t_idx < 0:
                    canonical_misses += 1

                rel_order = [(p + off) % 4 for off in range(4)]
                pub_counts_rel = [rem_counts[s] for s in rel_order]
                pub_counts_i32 = np.asarray(pub_counts_rel, dtype=np.int32)
                played_rel_f32 = played_abs_f32[rel_order]
                played_rel_u8 = np.ascontiguousarray(played_abs_u8[rel_order])
                last_player_rel = (
                    None if (is_fl or last_player_abs is None) else (last_player_abs - p) % 4
                )
                lp_rel_cpp = -1 if last_player_rel is None else int(last_player_rel)
                ff_rel = -1 if first_finisher_abs is None else (first_finisher_abs - p) % 4

                py_state, py_hist = encode_public_state(
                    my_seat=p,
                    level=lvl,
                    my_hand=hands[p],
                    public_counts_rel=pub_counts_rel,
                    played_by_rel_seat=played_rel_f32,
                    current_kind=None if is_fl else last_kind_canon,
                    current_rank=None if is_fl else last_rank_canon,
                    current_size=0 if is_fl else last_size,
                    current_cards=None if is_fl else last_cards_canon,
                    last_player_rel=last_player_rel,
                    history_events=history_events,
                    first_finisher_rel=ff_rel,
                )
                py_act = encode_actions_vectorized(
                    hands[p],
                    lvl,
                    py_canon,
                    pub_counts_rel,
                    None if is_fl else last_kind_canon,
                    last_player_rel=last_player_rel,
                )
                pm = step_i & 1
                py_full = encode_privileged_full_state(p, lvl, hands, pm, py_state)
                py_bdist, py_bmask, py_bbomb = encode_belief_targets(p, lvl, hands)

                trick_cards_u8: np.ndarray | None = None
                if not is_fl and last_cards_canon:
                    trick_cards_u8 = np.zeros((CARD_DIM,), dtype=np.uint8)
                    for c in last_cards_canon:
                        trick_cards_u8[c2i[c]] += 1

                hist_arr_i32 = (
                    np.asarray(history_rows_8, dtype=np.int32)
                    if history_rows_8
                    else np.zeros((0, 8), dtype=np.int32)
                )
                cpp.encode_public_state_raw_into(
                    p,
                    lvl_idx,
                    hands_u8[p],
                    pub_counts_i32,
                    played_rel_u8,
                    is_fl,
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
                    is_fl,
                    t_kind,
                    act_buf,
                    lp_rel_cpp,
                )
                cpp.encode_full_state_raw_into(p, lvl_idx, hands_u8, pm, state_buf, full_buf)
                cpp.encode_belief_raw_into(p, lvl_idx, hands_u8, bdist_buf, bmask_buf, bbomb_buf)

                d_state = float(np.max(np.abs(state_buf - py_state)))
                d_hist = float(np.max(np.abs(hist_buf - py_hist)))
                d_act = float(np.max(np.abs(act_buf - py_act)))
                d_bdist = float(np.max(np.abs(bdist_buf - py_bdist)))
                d_bmask = float(np.max(np.abs(bmask_buf - py_bmask)))
                d_bbomb = float(np.max(np.abs(bbomb_buf - py_bbomb)))
                d_full = float(np.max(np.abs(full_buf - py_full)))

                max_diffs["state"] = max(max_diffs["state"], d_state)
                max_diffs["history"] = max(max_diffs["history"], d_hist)
                max_diffs["actions"] = max(max_diffs["actions"], d_act)
                max_diffs["belief_dist"] = max(max_diffs["belief_dist"], d_bdist)
                max_diffs["belief_mask"] = max(max_diffs["belief_mask"], d_bmask)
                max_diffs["belief_bombs"] = max(max_diffs["belief_bombs"], d_bbomb)
                max_diffs["full_state"] = max(max_diffs["full_state"], d_full)

                if max(d_state, d_hist, d_act, d_bdist, d_bmask, d_bbomb, d_full) >= _TOL:
                    raise AssertionError(
                        f"Feature drift game={g_idx} step={step_i} h_len={h_len}: "
                        f"state={d_state:.2e}, hist={d_hist:.2e}, act={d_act:.2e}, "
                        f"bdist={d_bdist:.2e}, bmask={d_bmask:.2e}, bbomb={d_bbomb:.2e}, full={d_full:.2e}"
                    )

                turns_checked += 1
                if h_len > 64:
                    turns_gt64 += 1
                if h_len > 128:
                    turns_gt128 += 1

            # Advance game state
            if act_is_pass:
                history_events.append(
                    {
                        "player": p,
                        "kind": "PASS",
                        "rank": "PASS",
                        "cards": [],
                        "size": 0,
                        "is_free_lead": False,
                        "wilds_used": 0,
                        "remaining_after": int(rem_counts[p]),
                    }
                )
                history_rows_8.append((p, KIND_PASS_IDX, PASS_RANK_IDX, 0, 0, 0, int(rem_counts[p]), 0))
            else:
                wu = 0
                sc = 0
                for c in cards:
                    hands[p].remove(c)
                    ci = c2i[c]
                    hands_u8[p, ci] -= 1
                    played_abs_u8[p, ci] += 1
                    played_abs_f32[p, ci] += 1.0
                    if ci == w_idx:
                        wu += 1
                    if ci == BJ_CARD_IDX or ci == RJ_CARD_IDX or (ci < 52 and (ci % 13) == lvl_idx):
                        sc += 1
                rem_counts[p] -= len(cards)
                if rem_counts[p] == 0 and first_finisher_abs is None:
                    first_finisher_abs = p
                last_kind_canon = cname
                last_rank_canon = inferred_r
                last_cards_canon = cards
                last_size = len(cards)
                last_player_abs = p
                last_play_eng = [
                    kind_to_engine(cname),
                    _rank_to_engine(inferred_r),
                    [card_to_engine(c) for c in cards],
                ]
                history_events.append(
                    {
                        "player": p,
                        "kind": cname,
                        "rank": inferred_r,
                        "cards": cards,
                        "size": len(cards),
                        "is_free_lead": is_fl,
                        "wilds_used": wu,
                        "remaining_after": int(rem_counts[p]),
                    }
                )
                history_rows_8.append(
                    (p, k2i[cname], r2i[inferred_r], len(cards), 1 if is_fl else 0, wu, int(rem_counts[p]), sc)
                )

    assert len(games) >= 45
    assert canonical_misses == 0, f"Non-zero canonical_misses={canonical_misses}"
    assert turns_gt64 > 500, f"Expected >500 >64-step turns, got {turns_gt64}"
    for k, v in max_diffs.items():
        assert v < _STRICT_TOL, f"max_abs_diff[{k}] = {v:.3e} >= {_STRICT_TOL}"

    print(
        f"[PASS] Real-game 7-tensor parity ({len(games)} games, {turns_checked} turns, "
        f"{turns_gt64} >64-step, {total_actions:,} actions, 0 misses):\n"
        f"       max_abs_diff: "
        + ", ".join(f"{k}={v:.2e}" for k, v in max_diffs.items())
    )


def test_extract_bc_game_parity() -> None:
    """3. Verify C++ `extract_bc_game` vs Python `_extract_single_game_v5` including `step_hist_len` uint16."""
    cpp = native_bridge.require_native_module()
    c2i = CARD_TO_IDX
    k2i = ACTION_KIND_TO_IDX
    r2i = ALL_RANK_TO_IDX

    games_checked = 0
    total_steps = 0
    gt64_steps = 0
    gt128_steps = 0
    max_state_diff = 0.0
    max_hist_diff = 0.0
    max_act_diff = 0.0
    max_bdist_diff = 0.0

    for g_idx, game in enumerate(
        iter_canonical_games(_TENCENT_VAL_PATH, manifest_path=DEFAULT_MANIFEST_PATH, allow_blind=False)
    ):
        if games_checked >= 20:
            break

        seat_filter = "all_seats" if (g_idx % 2 == 0) else "human_seats"
        py_res = _extract_single_game_v5(game, seat_filter)
        assert py_res["canonical_miss_count"] == 0

        lvl = str(game["level"])
        lvl_idx = level_to_idx(lvl)
        kept = resolve_kept_seats(game, seat_filter)
        kept_mask = 0
        for s in kept:
            kept_mask |= 1 << s
        domain_id = DOMAIN_KSCB if game["source_domain"] == "kscb_match" else DOMAIN_TENCENT
        rew = np.asarray([float(x) for x in game["reward_norm_by_seat"]], dtype=np.float32)

        init_hands = np.empty((4, 27), dtype=np.uint8)
        for s in range(4):
            for k, c in enumerate(game["initial_hands"][s]):
                init_hands[s, k] = c2i[normalize_card(c)]

        acts = game["actions"]
        actions_u8 = np.zeros((len(acts), 16), dtype=np.uint8)
        for i, act in enumerate(acts):
            actions_u8[i, 0] = int(act["player"])
            actions_u8[i, 1] = 1 if bool(act["free_lead_before"]) else 0
            if str(act["kind"]) == "pass":
                actions_u8[i, 2] = 1
                actions_u8[i, 3] = KIND_PASS_IDX
                actions_u8[i, 4] = PASS_RANK_IDX
                actions_u8[i, 5] = 0
            else:
                cname = str(act["combo_name"])
                cards = act["cards"]
                inferred_r = infer_action_rank(cname, cards, lvl)
                actions_u8[i, 2] = 0
                actions_u8[i, 3] = k2i[normalize_kind(cname)]
                actions_u8[i, 4] = r2i[inferred_r]
                actions_u8[i, 5] = len(cards)
                for k, c in enumerate(cards):
                    actions_u8[i, 6 + k] = c2i[normalize_card(c)]

        cpp_res = cpp.extract_bc_game(lvl_idx, init_hands, rew, kept_mask, domain_id, actions_u8)
        assert cpp_res["turns_seen"] == py_res["turns_seen"]
        assert cpp_res["num_steps"] == py_res["num_steps"]
        assert cpp_res["canonical_miss_count"] == 0

        py_a = py_res["arrays"]
        cpp_a = cpp_res["arrays"]
        if py_a is None:
            assert cpp_a is None
            continue

        assert cpp_a["step_hist_len"].dtype == np.uint16
        assert np.array_equal(cpp_a["step_hist_len"], py_a["step_hist_len"])
        assert np.array_equal(cpp_a["lengths"], py_a["lengths"])
        assert np.array_equal(cpp_a["target_local_idx"], py_a["target_local_idx"])
        assert np.array_equal(cpp_a["belief_mask"], py_a["belief_mask"])
        assert np.array_equal(cpp_a["belief_bombs"], py_a["belief_bombs"])
        assert cpp_a["belief_bombs"].shape[1] == BELIEF_BOMB_DIM == 15
        assert np.array_equal(cpp_a["decision_mask"], py_a["decision_mask"])
        assert np.array_equal(cpp_a["is_pass_target"], py_a["is_pass_target"])
        assert np.array_equal(cpp_a["is_free_lead"], py_a["is_free_lead"])
        assert np.array_equal(cpp_a["domain_id"], py_a["domain_id"])
        assert float(np.max(np.abs(cpp_a["returns"] - py_a["returns"]))) < 1e-6

        # Compare after fp16 round-trip (exact match to _extract_single_game_v5's fp16 storage)
        # Note: py_a stores fp16, cpp_a returns fp32 -> cast cpp_a to fp16 for exact parity check!
        d_s = float(np.max(np.abs(cpp_a["state_feats"].astype(np.float16).astype(np.float32) - py_a["state_feats"].astype(np.float32))))
        d_h = float(np.max(np.abs(cpp_a["history"].astype(np.float16).astype(np.float32) - py_a["history"].astype(np.float32))))
        d_a = float(np.max(np.abs(cpp_a["flat_actions"].astype(np.float16).astype(np.float32) - py_a["flat_actions"].astype(np.float32))))
        d_b = float(np.max(np.abs(cpp_a["belief_dist"].astype(np.float16).astype(np.float32) - py_a["belief_dist"].astype(np.float32))))
        max_state_diff = max(max_state_diff, d_s)
        max_hist_diff = max(max_hist_diff, d_h)
        max_act_diff = max(max_act_diff, d_a)
        max_bdist_diff = max(max_bdist_diff, d_b)

        total_steps += int(cpp_res["num_steps"])
        gt64_steps += int((cpp_a["step_hist_len"] > 64).sum())
        gt128_steps += int((cpp_a["step_hist_len"] > 128).sum())
        games_checked += 1

    assert max_state_diff == 0.0, f"extract_bc_game fp16 state diff={max_state_diff}"
    assert max_hist_diff == 0.0, f"extract_bc_game fp16 hist diff={max_hist_diff}"
    assert max_act_diff == 0.0, f"extract_bc_game fp16 actions diff={max_act_diff}"
    assert max_bdist_diff == 0.0, f"extract_bc_game fp16 belief_dist diff={max_bdist_diff}"
    print(
        f"[PASS] extract_bc_game parity ({games_checked} games, {total_steps} steps, "
        f"{gt64_steps} >64-step, {gt128_steps} >128-step, 0 misses): "
        f"fp16 max_diff=0.0 across state/hist/actions/belief_dist, exact target_local_idx/belief_bombs[15]/step_hist_len[u16]!"
    )


def test_fast_table_lockstep_and_crn_redeal() -> None:
    """4. Verify FastTable incremental encoder parity & M=4 Multi-World CRN clone + redeal_hidden_hands."""
    cpp = native_bridge.require_native_module()

    # Part A: FastTable incremental encoder parity vs Python across 4 full seeded games
    state_buf = np.empty((STATE_DIM,), dtype=np.float32)
    hist_buf = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    full_buf = np.empty((FULL_STATE_DIM,), dtype=np.float32)
    bdist_buf = np.empty((BELIEF_SEATS, BELIEF_CATS), dtype=np.float32)
    bmask_buf = np.empty((BELIEF_CATS,), dtype=np.float32)
    bbomb_buf = np.empty((BELIEF_BOMB_DIM,), dtype=np.float32)

    max_ft_diff = 0.0
    max_ft_gt128_diff = 0.0
    ft_steps = 0
    ft_gt64 = 0
    ft_gt128 = 0
    ft_gt160 = 0
    for idx_s, seed in enumerate((101, 202, 303, 404)):
        slow_mode = (idx_s >= 2)  # slow_mode plays small singles & frequent passes to exercise >128 & >160 steps!
        tbl = cpp.FastTable(512)
        tbl.reset_seeded(seed, seed % NUM_LEVELS, seed % 4, 0)
        lvl = NATURAL_RANKS[tbl.level_idx]
        w_idx = 13 + tbl.level_idx
        py_history: list[dict[str, Any]] = []
        first_finisher_abs: int | None = None
        last_cards_canon: list[str] | None = None
        last_kind_canon: str | None = None
        last_rank_canon: str | None = None
        last_size = 0
        last_player_abs: int | None = None

        while not tbl.done:
            seat = tbl.current_seat
            meta, cflat, coffs = tbl.legal_actions_arrays()
            n_act = int(meta.shape[0])
            act_buf = np.empty((n_act, ACTION_DIM), dtype=np.float32)

            tbl.encode_public_state_into(seat, state_buf, hist_buf)
            tbl.encode_actions_into(seat, act_buf)
            tbl.encode_full_state_into(seat, 1, state_buf, full_buf)
            tbl.encode_belief_into(seat, bdist_buf, bmask_buf, bbomb_buf)

            hands_u8 = tbl.hands_54()
            played_u8 = tbl.played_by_seat()
            hands_lists = [_u8_vec_to_card_list(hands_u8[s]) for s in range(4)]
            rel_order = [(seat + off) % 4 for off in range(4)]
            pub_rel = [int(hands_u8[s].sum()) for s in rel_order]
            played_rel_f32 = played_u8[rel_order].astype(np.float32)
            is_fl = bool(tbl.is_free_lead)
            lp_rel = None if (is_fl or last_player_abs is None) else (last_player_abs - seat) % 4
            ff_rel = -1 if first_finisher_abs is None else (first_finisher_abs - seat) % 4

            py_s, py_h = encode_public_state(
                seat, lvl, hands_lists[seat], pub_rel, played_rel_f32,
                None if is_fl else last_kind_canon,
                None if is_fl else last_rank_canon,
                0 if is_fl else last_size,
                None if is_fl else last_cards_canon,
                lp_rel, py_history, first_finisher_rel=ff_rel,
            )
            py_ca = _decode_cpp_to_canonical_actions(meta, cflat, coffs)
            py_a = encode_actions_vectorized(
                hands_lists[seat], lvl, py_ca, pub_rel,
                None if is_fl else last_kind_canon, last_player_rel=lp_rel,
            )
            py_f = encode_privileged_full_state(seat, lvl, hands_lists, 1, py_s)
            py_bd, py_bm, py_bb = encode_belief_targets(seat, lvl, hands_lists)

            d_all = max(
                float(np.max(np.abs(state_buf - py_s))),
                float(np.max(np.abs(hist_buf - py_h))),
                float(np.max(np.abs(act_buf - py_a))),
                float(np.max(np.abs(full_buf - py_f))),
                float(np.max(np.abs(bdist_buf - py_bd))),
                float(np.max(np.abs(bmask_buf - py_bm))),
                float(np.max(np.abs(bbomb_buf - py_bb))),
            )
            max_ft_diff = max(max_ft_diff, d_all)
            if len(py_history) > 64:
                ft_gt64 += 1
            if len(py_history) > 128:
                ft_gt128 += 1
                max_ft_gt128_diff = max(max_ft_gt128_diff, d_all)
            if len(py_history) > 160:
                ft_gt160 += 1
            assert d_all < _STRICT_TOL, f"FastTable lockstep diff={d_all:.3e} at seed={seed} step={tbl.step_count}"

            # Pick deterministic non-stalling action
            if slow_mode:
                pick = 0 if is_fl else (1 if (n_act > 1 and (tbl.step_count % 3 == 0)) else 0)
            else:
                pick = (n_act - 1) if is_fl else (1 if n_act > 1 else 0)
            chosen_ca = py_ca[pick]
            tbl.step(pick)
            ft_steps += 1

            if chosen_ca.kind == "PASS":
                py_history.append({
                    "player": seat, "kind": "PASS", "rank": "PASS", "cards": [], "size": 0,
                    "is_free_lead": False, "wilds_used": 0, "remaining_after": int(tbl.public_counts[seat]),
                })
                if tbl.is_free_lead:
                    last_kind_canon = None
                    last_rank_canon = None
                    last_cards_canon = None
                    last_size = 0
                    last_player_abs = None
            else:
                wu = sum(1 for c in chosen_ca.cards if CARD_TO_IDX[c] == w_idx)
                rem_after = int(tbl.public_counts[seat])
                if rem_after == 0 and first_finisher_abs is None:
                    first_finisher_abs = seat
                last_kind_canon = chosen_ca.kind
                last_rank_canon = chosen_ca.rank
                last_cards_canon = list(chosen_ca.cards)
                last_size = len(chosen_ca.cards)
                last_player_abs = seat
                py_history.append({
                    "player": seat, "kind": chosen_ca.kind, "rank": chosen_ca.rank,
                    "cards": list(chosen_ca.cards), "size": len(chosen_ca.cards),
                    "is_free_lead": is_fl, "wilds_used": wu, "remaining_after": rem_after,
                })

    # Part B: M=4 Multi-World CRN clone() + redeal_hidden_hands() + sample_consistent_world()
    crn_checks = 0
    finished_seat_crn_checked = False
    for seed in range(10, 30):
        tbl = cpp.FastTable(512)
        tbl.reset_seeded(seed * 997 + 17, seed % NUM_LEVELS, seed % 4, 0)
        while not tbl.done:
            if tbl.step_count in (0, 25, 60) or (min(tbl.public_counts) == 0 and not finished_seat_crn_checked):
                if min(tbl.public_counts) == 0:
                    finished_seat_crn_checked = True
                me = tbl.current_seat
                orig_hands = tbl.hands_54().copy()
                orig_played = tbl.played_by_seat().copy()
                orig_counts = tbl.public_counts
                orig_step = tbl.step_count

                # Sample M=4 consistent worlds using both clone()+redeal and sample_consistent_world
                worlds = []
                for m_idx in range(4):
                    w = tbl.clone()
                    w.redeal_hidden_hands(me, 100000 + seed * 16 + m_idx)
                    w2 = tbl.sample_consistent_world(me, 100000 + seed * 16 + m_idx)
                    assert np.array_equal(w.hands_54(), w2.hands_54()), "redeal_hidden_hands determinism mismatch"
                    worlds.append(w)

                for w in worlds:
                    wh = w.hands_54()
                    wp = w.played_by_seat()
                    # Exact 108-card conservation
                    assert np.all(wh.sum(axis=0) + wp.sum(axis=0) == 2), "108-card conservation violated!"
                    # Exact my_seat hand & played_by_seat preserved
                    assert np.array_equal(wh[me], orig_hands[me]), "my_seat hand mutated by redeal!"
                    assert np.array_equal(wp, orig_played), "played_by_seat mutated by redeal!"
                    # Exact hidden seat card counts preserved
                    assert w.public_counts == orig_counts, f"Hidden counts changed: {w.public_counts} vs {orig_counts}"

                # Pairwise distinct deals across the 4 seeds whenever >=2 hidden seats have cards
                active_hidden = [s for s in range(4) if s != me and orig_counts[s] > 0]
                if len(active_hidden) >= 2 and sum(orig_counts[s] for s in active_hidden) >= 8:
                    distinct_hands = {w.hands_54().tobytes() for w in worlds}
                    assert len(distinct_hands) == 4, f"Expected 4 distinct CRN deals, got {len(distinct_hands)}"

                # Verify clone isolation: stepping world 0 does not affect parent tbl
                worlds[0].step(0)
                assert tbl.step_count == orig_step
                assert np.array_equal(tbl.hands_54(), orig_hands)

                # Also test redealing for a non-current seat refreshes legal_actions cleanly
                other_seat = (me + 1) % 4
                w_other = tbl.sample_consistent_world(other_seat, 99999 + seed)
                assert np.all(w_other.hands_54().sum(axis=0) + w_other.played_by_seat().sum(axis=0) == 2)
                assert np.array_equal(w_other.hands_54()[other_seat], orig_hands[other_seat])
                assert w_other.public_counts == orig_counts
                # Step w_other with legal action 0 to confirm refreshed legal_actions are valid
                w_other.step(0)

                crn_checks += 1

            pick = (tbl.num_legal_actions - 1) if tbl.is_free_lead else (1 if tbl.num_legal_actions > 1 else 0)
            tbl.step(pick)

    assert ft_gt128 > 50 and ft_gt160 > 0, f"Expected >128 and >160 step turns in lockstep: gt128={ft_gt128}, gt160={ft_gt160}"
    assert finished_seat_crn_checked, "Never tested CRN redeal with a finished hidden seat (count==0)!"
    print(
        f"[PASS] FastTable lockstep ({ft_steps} steps, {ft_gt64} >64-step, {ft_gt128} >128-step, {ft_gt160} >160-step, "
        f"max_diff={max_ft_diff:.2e}, >128_diff={max_ft_gt128_diff:.2e}) & "
        f"M=4 CRN clone/redeal ({crn_checks} snapshots incl. finished-seat, 100% 108-card conservation)!"
    )


def test_batched_env_pool_32_concurrent_games() -> None:
    """5. Verify BatchedEnvPool (VectorizedEnvPool) steps 32 concurrent games to completion with finite v3 tensors."""
    cpp = native_bridge.require_native_module()
    num_games = 32
    rng = np.random.default_rng(20261211)

    v5_state = np.empty((num_games, STATE_DIM), dtype=np.float32)
    v5_hist = np.empty((num_games, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    v5_actions = np.empty((65536, ACTION_DIM), dtype=np.float32)
    v5_offsets = np.empty((num_games + 1,), dtype=np.int64)
    fable_tokens = np.empty((num_games, 512), dtype=np.int32)
    fable_lens = np.empty((num_games,), dtype=np.int32)
    fable_feats = np.empty((32768, 80), dtype=np.float32)
    fable_offsets = np.empty((num_games + 1,), dtype=np.int64)
    fable_sem_keys = np.empty((32768,), dtype=np.int32)

    specs: list[dict[str, Any]] = []
    for i in range(num_games):
        m = i % 4
        if m == 0:
            slots = [cpp.SLOT_V5_CURRENT, cpp.SLOT_V46_CHAMP, cpp.SLOT_V5_CURRENT, cpp.SLOT_V46_CHAMP]
            opp_b = 4  # OPP_BUCKET_V46_CHAMP
            rec_mask = 0b0101
            pm = 1
        elif m == 1:
            slots = [cpp.SLOT_V5_CURRENT, cpp.SLOT_FABLEDAN, cpp.SLOT_V5_HCO_AVG, cpp.SLOT_FABLEDAN]
            opp_b = 1
            rec_mask = 0b0001
            pm = 0
        elif m == 2:
            pfsp_slot = cpp.SLOT_PFSP_0 + (i % 4)
            slots = [cpp.SLOT_V5_CURRENT, pfsp_slot, cpp.SLOT_V5_CURRENT, pfsp_slot]
            opp_b = 3
            rec_mask = 0b0101
            pm = 1
        else:
            slots = [cpp.SLOT_V5_CURRENT, cpp.SLOT_V5_HCO_WINNER, cpp.SLOT_V5_HCO_AVG, cpp.SLOT_V5_HCO_WINNER]
            opp_b = 0
            rec_mask = 0b0001
            pm = 0

        specs.append(
            {
                "episode_id": i + 1,
                "seed": 500000 + i,
                "seat_shift": i % 4,
                "partner_mode": pm,
                "regime_id": m,
                "opponent_bucket": opp_b,
                "is_vaccine": 1 if m == 1 else 0,
                "record_seat_mask": rec_mask,
                "seat_slot_id": slots,
                "seat_temp": [1.0, 0.7, 0.8, 0.7],
            }
        )

    polled_v5 = 0
    polled_fable = 0
    with cpp.BatchedEnvPool(num_envs=num_games, num_threads=4, max_actions_per_batch=65536) as pool:
        pool.start_episodes(specs)
        while True:
            req = pool.poll_next_bucket(
                v5_state, v5_hist, v5_actions, v5_offsets,
                fable_tokens, fable_lens, fable_feats, fable_offsets,
                fable_sem_keys,
                min_batch=16,
                max_wait_us=300,
            )
            if req.all_done:
                break
            if req.overflow_required_n > 0:
                if req.is_fabledan:
                    fable_feats = np.empty((max(fable_feats.shape[0] * 2, req.overflow_required_n), 80), dtype=np.float32)
                    fable_sem_keys = np.empty((fable_feats.shape[0],), dtype=np.int32)
                else:
                    v5_actions = np.empty((max(v5_actions.shape[0] * 2, req.overflow_required_n), ACTION_DIM), dtype=np.float32)
                continue

            b = req.batch_size
            assert b > 0
            if req.is_fabledan:
                polled_fable += b
                offs = fable_offsets[: b + 1]
                assert np.isfinite(fable_feats[: int(offs[-1])]).all()
                lens = offs[1:] - offs[:-1]
                chosen = np.array([int(rng.integers(0, int(l))) for l in lens], dtype=np.int32)
                pool.submit_actions(req.env_ids, chosen, None)
            else:
                polled_v5 += b
                offs = v5_offsets[: b + 1]
                assert np.isfinite(v5_state[:b]).all()
                assert np.isfinite(v5_hist[:b]).all()
                assert np.isfinite(v5_actions[: int(offs[-1])]).all()
                lens = offs[1:] - offs[:-1]
                assert np.all(lens > 1), "N==1 turn leaked into GPU poll bucket!"
                chosen = np.array([int(rng.integers(0, int(l))) for l in lens], dtype=np.int32)
                logps = (-np.log(lens.astype(np.float32))).astype(np.float32)
                pool.submit_actions(req.env_ids, chosen, logps)

        packed, summaries = pool.drain_completed_rollout()
        stats = pool.get_stats()

    assert len(summaries) == num_games
    assert stats["total_episodes_completed"] == num_games
    assert stats["total_n1_short_circuits"] > 0
    assert packed is not None

    t_steps = int(packed["lengths"].shape[0])
    total_a = int(packed["lengths"].sum())
    assert packed["state_feats"].shape == (t_steps, STATE_DIM)
    assert packed["history"].shape == (t_steps, HISTORY_LEN, HISTORY_DIM)
    assert packed["flat_actions"].shape == (total_a, ACTION_DIM)
    assert packed["full_state"].shape == (t_steps, FULL_STATE_DIM)
    assert packed["belief_dist"].shape == (t_steps, BELIEF_SEATS, BELIEF_CATS)
    assert packed["belief_mask"].shape == (t_steps, BELIEF_CATS)
    assert packed["belief_bombs"].shape == (t_steps, BELIEF_BOMB_DIM)

    for key in ("state_feats", "history", "flat_actions", "full_state", "belief_dist", "belief_mask", "belief_bombs", "old_logp", "reward"):
        assert np.isfinite(packed[key]).all(), f"Non-finite values in drained {key}!"

    # Verify exact 1:2:4 payouts on all 32 completed games
    for s in summaries:
        bm = s["bean_mult"]
        rn = s["reward_norm"]
        assert sum(bm) == 0, f"Non-zero-sum bean_mult: {bm}"
        assert abs(bm[0]) in (1, 2, 4), f"Invalid 1:2:4 payout: {bm}"
        assert bm[0] == bm[2] and bm[1] == bm[3] and bm[0] == -bm[1]
        for seat in range(4):
            assert abs(rn[seat] - bm[seat] / 4.0) < 1e-6

    print(
        f"[PASS] BatchedEnvPool 32 concurrent games: {stats['total_steps_executed']} steps, "
        f"{t_steps} recorded steps, {stats['total_n1_short_circuits']} N==1 short-circuits, "
        f"v5_reqs={polled_v5}, fable_reqs={polled_fable}, all 1:2:4 payouts & v3 tensors valid!"
    )


if __name__ == "__main__":
    test_schema_sync_and_native_bridge()
    test_real_games_7_tensor_parity()
    test_extract_bc_game_parity()
    test_fast_table_lockstep_and_crn_redeal()
    test_batched_env_pool_32_concurrent_games()
    print("=== ALL DANKS V5.0 NATIVE PARITY TESTS PASSED ===")
