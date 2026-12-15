"""P0 Offline Experiment: Frozen V5.1 Bomb-Reduction Full-Game Paired Evaluation (620M Unseen Domain).

Uses Exact First-Divergence Branching CRN:
  - Runs `baseline` identically to eval_acceptance.py (bit-exact parity, max_ev_diff=0.0).
  - Along each baseline trajectory, on the FIRST turn t* where a deterministic public-info arm
    would override baseline's action, clones FastTable at t*, applies the arm's override, and runs
    the full arm policy (including all subsequent overrides in that game) to settlement.
  - By induction, any game where baseline never enters an arm's trigger set has mathematically
    identical trajectory (overrides_cnt=0, Delta_G=0), completely eliminating spurious CUDA FP16
    batch-composition drift on untouched games while giving ~2.5x speedup (full N=2,000 deals
    across Solo-Avg + Solo-V46 + Dual-V46 = 100,000 effective games in ~13 minutes!).

Pre-registered strictly on 610M diagnostic data BEFORE touching any 620M deal:
  - baseline : Raw frozen V5.1 u0080 (0 overrides; exact greedy argmax).
  - A_early  : Early non-urgent following rank-bomb -> PASS
               (not is_free_lead, PASS legal, top1==Bomb, my_rem>=18, min_opp_rem>5,
                my_rem>card_count, top1_p<0.85).
  - B_5plus  : 5+-card non-urgent following rank-bomb -> PASS
               (not is_free_lead, PASS legal, top1==Bomb, card_count>=5, my_rem>=10,
                min_opp_rem>5, my_rem>card_count, top1_p<0.90).
  - C_union  : A_early OR B_5plus (strictly preserves all urgent min_opp_rem<=5 interceptions,
               free-lead bombs, late-game my_rem<=9 bombs, finishing bombs, StraightFlush,
               FourKings, and high-confidence bombs).
  - C_nocap  : Sensitivity arm (A_early OR B_5plus without top1_p cap; still strictly preserves
               min_opp_rem<=5, free-lead, my_rem<10 for 5+, my_rem<18 for 4-bomb, finishing,
               StraightFlush, FourKings).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[3]
_V5_ROOT = _REPO_ROOT / "versions" / "v5"
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_COL_CARD_COUNT,
    ACTION_DIM,
    ACTION_OFFSET_KIND_OH,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_BOMB_IDX,
    KIND_FOUR_KINGS_IDX,
    KIND_PASS_IDX,
    KIND_STRAIGHT_FLUSH_IDX,
    STATE_DIM,
)
from DanKS_v5.model.amp_utils import resolve_amp_config  # noqa: E402
from DanKS_v5.model.network import load_deploy_checkpoint  # noqa: E402
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402
from DanKS_v5.rl.pareto_gate import (  # noqa: E402
    _iter_token_bounded_chunks,
    make_deals_v5,
)

DEFAULT_V51_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
MIDDLE_FEE = 0.15
MIDDLE_CAP_B = 17.5

ALL_ARMS = ("baseline", "A_early", "B_5plus", "C_union", "C_nocap")
ALL_ENVS = ("solo_avg", "solo_v46", "dual_v46")
CELL_NAMES = [f"S{i+1}" for i in range(9)]

GAME_FIELDS = [
    "deal_idx", "seed", "env", "arm", "shift", "first_player", "first_team",
    "self_os", "partner_os", "left_os", "right_os", "self_tier", "partner_tier", "cell_id",
    "finish_order", "hero_rank", "partner_rank", "g", "won", "dw", "dl", "opp1_grab2",
    "step_count", "s_mult", "m_mult", "net_uncapped", "net_capped", "net_s1_uncapped",
    "net_sym2x", "cap_hit",
    "overrides_cnt", "override_A_cnt", "override_B_cnt",
    "bombs_played_cnt", "bombs_overbombed_cnt", "urg_le5_bomb_opp", "urg_le5_bomb_play",
    "urg_le5_override_guard_hits",
]


def _guard_seed_range(seed_base: int, n_deals: int) -> None:
    lo = int(seed_base)
    hi = int(seed_base) + int(n_deals) - 1
    forbidden = (
        ("TRAIN [100M, 500M)", 100_000_000, 499_999_999),
        ("OLD_DEV [600M, 601M)", 600_000_000, 600_999_999),
        ("DIAG_610M [610M, 611M)", 610_000_000, 610_999_999),
        ("SEALED_FINAL [700M, 800M)", 700_000_000, 799_999_999),
    )
    for name, f_lo, f_hi in forbidden:
        if not (hi < f_lo or lo > f_hi):
            raise ValueError(
                f"REFUSED: seed range [{lo}, {hi}] overlaps forbidden domain {name} [{f_lo}, {f_hi}]!"
            )


def _tier_of(os_val: float) -> tuple[int, str]:
    if os_val < 3.5:
        return 0, "weak"
    if os_val < 5.5:
        return 1, "mid"
    return 2, "strong"


def _deal_digest(d: dict[str, Any]) -> bytes:
    return hashlib.sha256(bytes([int(d["lvl_idx"]), int(d["fp"])]) + d["dealt"].tobytes()).digest()


def _clustered_ci(deal_ids: list[int], vals: list[float]) -> dict[str, Any]:
    if not deal_ids:
        return {"n_obs": 0, "n_deals": 0, "mean": None, "se": None, "ci95": [None, None]}
    by_d: dict[int, list[float]] = defaultdict(list)
    for d, v in zip(deal_ids, vals):
        by_d[int(d)].append(float(v))
    sums = np.array([sum(vs) for vs in by_d.values()], dtype=np.float64)
    cnts = np.array([len(vs) for vs in by_d.values()], dtype=np.float64)
    k = len(sums)
    n_obs = int(cnts.sum())
    mu = float(sums.sum() / n_obs)
    if k <= 1:
        se = 0.0
    else:
        resid = sums - mu * cnts
        m_bar = n_obs / float(k)
        se = math.sqrt(max(0.0, float(np.sum(resid * resid)) / (k * (k - 1) * m_bar * m_bar)))
    return {
        "n_obs": n_obs,
        "n_deals": k,
        "mean": round(mu, 5),
        "se": round(se, 5),
        "ci95": [round(mu - 1.96 * se, 5), round(mu + 1.96 * se, 5)],
    }


def decide_public_bomb_override(
    arm: str,
    *,
    is_free_lead: bool,
    my_rem: int,
    min_opp_rem: int,
    top1_kind: int,
    top1_card_count: int,
    pass_idx: int,
    top1_p: float,
) -> tuple[int | None, str]:
    """Strictly public-information bomb override policy (ZERO access to hidden hands)."""
    if arm == "baseline":
        return None, ""
    if is_free_lead or pass_idx < 0:
        return None, ""
    if top1_kind != KIND_BOMB_IDX:
        return None, ""
    if my_rem <= top1_card_count:
        return None, ""
    if min_opp_rem <= 5:
        return None, "guard_urg"

    if arm == "A_early":
        if my_rem >= 18 and top1_p < 0.85:
            return pass_idx, "A"
        return None, ""
    if arm == "B_5plus":
        if top1_card_count >= 5 and my_rem >= 10 and top1_p < 0.90:
            return pass_idx, "B"
        return None, ""
    if arm == "C_union":
        hit_a = (my_rem >= 18) and (top1_p < 0.85)
        hit_b = (top1_card_count >= 5) and (my_rem >= 10) and (top1_p < 0.90)
        if hit_a and hit_b:
            return pass_idx, "AB"
        if hit_a:
            return pass_idx, "A"
        if hit_b:
            return pass_idx, "B"
        return None, ""
    if arm == "C_nocap":
        hit_a = my_rem >= 18
        hit_b = (top1_card_count >= 5) and (my_rem >= 10)
        if hit_a and hit_b:
            return pass_idx, "AB"
        if hit_a:
            return pass_idx, "A"
        if hit_b:
            return pass_idx, "B"
        return None, ""
    raise ValueError(f"Unknown arm: {arm!r}")


def _update_overbomb_trackers(t: Any, trackers: list[dict[str, Any]]) -> None:
    if not trackers:
        return
    is_done = bool(t.done)
    is_fl = bool(t.is_free_lead)
    gpos = int(t.trick_greater_pos)
    cur_seat = int(t.current_seat)
    for tr in trackers:
        if tr["resolved"]:
            continue
        b_seat = tr["seat"]
        b_team = b_seat % 2
        if is_done:
            tr["overbombed"] = 0 if (gpos == b_seat or (is_fl and (cur_seat % 2 == b_team))) else 1
            tr["resolved"] = True
        else:
            if gpos != b_seat and gpos >= 0 and not is_fl:
                tr["overbombed"] = 1
                tr["resolved"] = True
            elif is_fl:
                tr["overbombed"] = 0 if (cur_seat % 2 == b_team) else 1
                tr["resolved"] = True


def _finalize_row(t: Any, meta: dict[str, Any], arm: str, trackers: list[dict[str, Any]]) -> dict[str, Any]:
    if not bool(t.done):
        raise RuntimeError(f"Table did not settle for {meta['env']}/{arm} d={meta['deal_idx']} r={meta['shift']}!")
    order = tuple(int(x) for x in t.finish_order)
    g = float(t.bean_mult[0])
    opp_first = int(order[0] in (1, 3))
    opp1_grab2 = int(opp_first and (order[1] in (0, 2))) if opp_first else -1

    u_nets, c_nets, s1_nets, sym_nets = [], [], [], []
    any_cap = 0
    for ms, mo in meta["seat_sm_mid"]:
        raw = ms * mo * g
        if abs(raw) > MIDDLE_CAP_B + 1e-9:
            any_cap = 1
        u_nets.append(raw - MIDDLE_FEE)
        c_nets.append(max(-MIDDLE_CAP_B, min(MIDDLE_CAP_B, raw)) - MIDDLE_FEE)
        s1_nets.append(mo * g - MIDDLE_FEE)
    for ms, mo in meta["seat_sm_sym"]:
        sym_nets.append(ms * mo * g - MIDDLE_FEE)

    overbombed_cnt = sum(int(tr["overbombed"]) for tr in trackers)
    return {
        "deal_idx": meta["deal_idx"],
        "seed": meta["seed"],
        "env": meta["env"],
        "arm": arm,
        "shift": meta["shift"],
        "first_player": meta["first_player"],
        "first_team": meta["first_team"],
        "self_os": meta["self_os"],
        "partner_os": meta["partner_os"],
        "left_os": meta["left_os"],
        "right_os": meta["right_os"],
        "self_tier": meta["self_tier"],
        "partner_tier": meta["partner_tier"],
        "cell_id": meta["cell_id"],
        "finish_order": "-".join(str(x) for x in order),
        "hero_rank": order.index(0) + 1,
        "partner_rank": order.index(2) + 1,
        "g": int(g),
        "won": int(g > 0),
        "dw": int(g == 4.0),
        "dl": int(g == -4.0),
        "opp1_grab2": opp1_grab2,
        "step_count": int(t.step_count),
        "s_mult": meta["s_mult"],
        "m_mult": meta["m_mult"],
        "net_uncapped": round(float(np.mean(u_nets)), 6),
        "net_capped": round(float(np.mean(c_nets)), 6),
        "net_s1_uncapped": round(float(np.mean(s1_nets)), 6),
        "net_sym2x": round(float(np.mean(sym_nets)), 6),
        "cap_hit": any_cap,
        "overrides_cnt": meta["overrides_cnt"],
        "override_A_cnt": meta["override_A_cnt"],
        "override_B_cnt": meta["override_B_cnt"],
        "bombs_played_cnt": meta["bombs_played_cnt"],
        "bombs_overbombed_cnt": overbombed_cnt,
        "urg_le5_bomb_opp": meta["urg_le5_bomb_opp"],
        "urg_le5_bomb_play": meta["urg_le5_bomb_play"],
        "urg_le5_override_guard_hits": meta["urg_le5_override_guard_hits"],
    }


def _run_tables_under_arm(
    tables: list[Any],
    pol_template: list[str],
    controlled_seats: tuple[int, ...],
    meta_list: list[dict[str, Any]],
    trackers_by_table: list[list[dict[str, Any]]],
    arm: str,
    branch_arms: list[str],
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str,
    chunk_size: int,
    max_action_tokens: int = 16384,
) -> tuple[dict[str, list[dict[str, Any]]], float]:
    """Run a batch of tables under `arm`. When `branch_arms` is non-empty (baseline pass),
    spawns exact first-divergence branch clones for each arm in `branch_arms`."""
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    n_tables = len(tables)
    spawned: dict[str, list[dict[str, Any]]] = {a: [] for a in branch_arms}
    already_branched: dict[str, set[int]] = {a: set() for a in branch_arms}
    guard_hits_by_arm: dict[str, list[int]] = {a: [0] * n_tables for a in branch_arms}

    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    active = [i for i, t in enumerate(tables) if not t.done]

    t0 = time.perf_counter()
    while active:
        by_model: dict[str, list[int]] = {}
        next_active: list[int] = []

        for idx in active:
            t = tables[idx]
            while (not t.done) and t.num_legal_actions == 1:
                t.step(0)
                _update_overbomb_trackers(t, trackers_by_table[idx])
            if not t.done:
                m_key = pol_template[int(t.current_seat)]
                by_model.setdefault(m_key, []).append(idx)
                next_active.append(idx)

        if not next_active:
            break

        for m_key, idxs in by_model.items():
            net = models[m_key]
            for chunk_ids in _iter_token_bounded_chunks(
                tables, idxs, chunk_size=max_c, max_action_tokens=max_action_tokens
            ):
                bsz = len(chunk_ids)
                total_act = sum(int(tables[i].num_legal_actions) for i in chunk_ids)
                am_buf = np.empty((total_act, ACTION_DIM), dtype=np.float32)
                offs = np.empty(bsz + 1, dtype=np.int64)
                offs[0] = 0
                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    s = int(t.current_seat)
                    na = int(t.num_legal_actions)
                    t.encode_public_state_into(s, sv_buf[bi], hm_buf[bi])
                    a0 = int(offs[bi])
                    a1 = a0 + na
                    t.encode_actions_into(s, am_buf[a0:a1])
                    offs[bi + 1] = a1

                with torch.inference_mode(), torch.amp.autocast(
                    device_type=device.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    out = net.forward_public(
                        torch.from_numpy(sv_buf[:bsz]).to(device),
                        torch.from_numpy(hm_buf[:bsz]).to(device),
                        torch.from_numpy(am_buf).to(device),
                        torch.from_numpy(offs).to(device),
                        return_belief=False,
                        detach_v_pub=True,
                    )
                lg_all = out.flat_logits.float().cpu().numpy()

                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    act_seat = int(t.current_seat)
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    lg_m = lg_all[a0:a1]
                    am_i = am_buf[a0:a1]
                    chosen = int(np.argmax(lg_m))
                    meta = meta_list[tid]

                    played_bomb_tracker = None
                    if act_seat in controlled_seats:
                        kinds = np.argmax(
                            am_i[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11], axis=1
                        )
                        top1_k = int(kinds[chosen])
                        is_fl = bool(t.is_free_lead)
                        pub = t.public_counts
                        my_rem = int(pub[act_seat])
                        next_rem = int(pub[(act_seat + 1) % 4])
                        prev_rem = int(pub[(act_seat + 3) % 4])
                        min_opp_rem = min(next_rem, prev_rem)
                        gpos = int(t.trick_greater_pos)
                        ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - act_seat) % 4)
                        ctrl_opp_rem = (
                            next_rem if ctrl_rel == 1 else (prev_rem if ctrl_rel == 3 else -1)
                        )
                        is_urg_ctrl_le5 = (not is_fl) and (ctrl_rel in (1, 3)) and (1 <= ctrl_opp_rem <= 5)

                        has_bomb = bool(
                            np.any(
                                (kinds == KIND_BOMB_IDX)
                                | (kinds == KIND_STRAIGHT_FLUSH_IDX)
                                | (kinds == KIND_FOUR_KINGS_IDX)
                            )
                        )
                        if is_urg_ctrl_le5 and has_bomb:
                            meta["urg_le5_bomb_opp"] += 1

                        if top1_k == KIND_BOMB_IDX:
                            pass_idxs = np.flatnonzero(kinds == KIND_PASS_IDX)
                            pass_idx = int(pass_idxs[0]) if len(pass_idxs) > 0 else -1
                            cc = int(round(float(am_i[chosen, ACTION_COL_CARD_COUNT]) * 8.0))
                            pr = np.exp(lg_m - float(lg_m.max()))
                            top1_p = float(pr[chosen] / float(pr.sum()))

                            # 1) If this is the baseline pass, check whether any branch arm diverges here!
                            if branch_arms:
                                for b_arm in branch_arms:
                                    if tid in already_branched[b_arm]:
                                        continue
                                    ov_idx, trig = decide_public_bomb_override(
                                        b_arm,
                                        is_free_lead=is_fl,
                                        my_rem=my_rem,
                                        min_opp_rem=min_opp_rem,
                                        top1_kind=top1_k,
                                        top1_card_count=cc,
                                        pass_idx=pass_idx,
                                        top1_p=top1_p,
                                    )
                                    if trig == "guard_urg":
                                        guard_hits_by_arm[b_arm][tid] += 1
                                    elif ov_idx is not None:
                                        already_branched[b_arm].add(tid)
                                        bt = t.clone()
                                        b_meta = copy.deepcopy(meta)
                                        b_meta["arm"] = b_arm
                                        b_meta["urg_le5_override_guard_hits"] = guard_hits_by_arm[b_arm][tid]
                                        b_meta["overrides_cnt"] += 1
                                        if "A" in trig:
                                            b_meta["override_A_cnt"] += 1
                                        if "B" in trig:
                                            b_meta["override_B_cnt"] += 1
                                        b_trackers = copy.deepcopy(trackers_by_table[tid])
                                        bt.step(int(ov_idx))
                                        _update_overbomb_trackers(bt, b_trackers)
                                        spawned[b_arm].append(
                                            {
                                                "tid": tid,
                                                "table": bt,
                                                "meta": b_meta,
                                                "trackers": b_trackers,
                                            }
                                        )

                            # 2) If running a branched arm itself, apply arm's own policy on subsequent turns!
                            if arm != "baseline":
                                ov_idx, trig = decide_public_bomb_override(
                                    arm,
                                    is_free_lead=is_fl,
                                    my_rem=my_rem,
                                    min_opp_rem=min_opp_rem,
                                    top1_kind=top1_k,
                                    top1_card_count=cc,
                                    pass_idx=pass_idx,
                                    top1_p=top1_p,
                                )
                                if trig == "guard_urg":
                                    meta["urg_le5_override_guard_hits"] += 1
                                elif ov_idx is not None:
                                    chosen = int(ov_idx)
                                    top1_k = int(kinds[chosen])
                                    meta["overrides_cnt"] += 1
                                    if "A" in trig:
                                        meta["override_A_cnt"] += 1
                                    if "B" in trig:
                                        meta["override_B_cnt"] += 1

                        final_is_bomb = top1_k in (
                            KIND_BOMB_IDX,
                            KIND_STRAIGHT_FLUSH_IDX,
                            KIND_FOUR_KINGS_IDX,
                        )
                        if is_urg_ctrl_le5 and has_bomb and final_is_bomb:
                            meta["urg_le5_bomb_play"] += 1
                        if final_is_bomb:
                            meta["bombs_played_cnt"] += 1
                            played_bomb_tracker = {
                                "seat": act_seat,
                                "resolved": False,
                                "overbombed": 0,
                            }

                    t.step(chosen)
                    _update_overbomb_trackers(t, trackers_by_table[tid])
                    if played_bomb_tracker is not None:
                        if bool(t.done):
                            played_bomb_tracker["resolved"] = True
                            played_bomb_tracker["overbombed"] = 0
                        trackers_by_table[tid].append(played_bomb_tracker)

        active = next_active

    elapsed_s = time.perf_counter() - t0
    if branch_arms:
        return {"spawned": spawned, "guard_hits": guard_hits_by_arm}, elapsed_s
    return {}, elapsed_s


def run_env_all_arms_block(
    cpp: Any,
    env_name: str,
    arms: list[str],
    deals: list[dict[str, Any]],
    deal_strengths: np.ndarray,
    deal_offset: int,
    seed_base: int,
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str = "fp16",
    chunk_size: int = 128,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, float], dict[str, int]]:
    """Run baseline + exact first-divergence branched continuations for all arms in one deal-block."""
    if env_name == "solo_avg":
        shifts = (0, 1, 2, 3)
        pol_template = ["v51", "v46", "hco_avg", "v46"]
        controlled_seats = (0,)
    elif env_name == "solo_v46":
        shifts = (0, 1, 2, 3)
        pol_template = ["v51", "v46", "v46", "v46"]
        controlled_seats = (0,)
    elif env_name == "dual_v46":
        shifts = (0, 1)
        pol_template = ["v51", "v46", "v51", "v46"]
        controlled_seats = (0, 2)
    else:
        raise ValueError(f"Unknown env: {env_name!r}")

    tables: list[Any] = []
    meta_list: list[dict[str, Any]] = []
    for local_i, d in enumerate(deals):
        d_idx = deal_offset + local_i
        base_str = deal_strengths[local_i]
        for shift in shifts:
            t = cpp.FastTable(512)
            t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], shift)
            tables.append(t)
            seat_str = np.array([base_str[(s + 4 - shift) % 4] for s in range(4)], dtype=np.float64)
            s_i, s_t = _tier_of(float(seat_str[0]))
            p_i, p_t = _tier_of(float(seat_str[2]))
            seat_sm_mid = [ev._mult_for_scenario(seat_str, "middle_opp_2x4x", cs) for cs in controlled_seats]
            seat_sm_sym = [ev._mult_for_scenario(seat_str, "sym_sel_2x", cs) for cs in controlled_seats]
            ms0, mo0 = seat_sm_mid[0]
            meta_list.append(
                {
                    "deal_idx": d_idx,
                    "seed": int(seed_base + d_idx),
                    "env": env_name,
                    "arm": "baseline",
                    "shift": int(shift),
                    "first_player": int(t.first_player),
                    "first_team": "my_team" if int(t.first_player) in (0, 2) else "opp_team",
                    "self_os": round(float(seat_str[0]), 4),
                    "partner_os": round(float(seat_str[2]), 4),
                    "left_os": round(float(seat_str[1]), 4),
                    "right_os": round(float(seat_str[3]), 4),
                    "self_tier": s_t,
                    "partner_tier": p_t,
                    "cell_id": CELL_NAMES[s_i * 3 + p_i],
                    "s_mult": float(ms0),
                    "m_mult": float(mo0),
                    "seat_sm_mid": seat_sm_mid,
                    "seat_sm_sym": seat_sm_sym,
                    "overrides_cnt": 0,
                    "override_A_cnt": 0,
                    "override_B_cnt": 0,
                    "bombs_played_cnt": 0,
                    "urg_le5_bomb_opp": 0,
                    "urg_le5_bomb_play": 0,
                    "urg_le5_override_guard_hits": 0,
                }
            )

    n_tables = len(tables)
    base_trackers: list[list[dict[str, Any]]] = [[] for _ in range(n_tables)]
    non_base_arms = [a for a in arms if a != "baseline"]

    # 1. Run exact baseline pass (bit-identical to eval_acceptance.py) + spawn first-divergence branches
    info, el_base = _run_tables_under_arm(
        tables,
        pol_template,
        controlled_seats,
        meta_list,
        base_trackers,
        "baseline",
        non_base_arms,
        models,
        device=device,
        amp_dtype=amp_dtype,
        chunk_size=chunk_size,
    )
    base_rows = [_finalize_row(tables[i], meta_list[i], "baseline", base_trackers[i]) for i in range(n_tables)]
    rows_by_arm: dict[str, list[dict[str, Any]]] = {"baseline": base_rows}
    elapsed_by_arm: dict[str, float] = {"baseline": el_base}
    branched_cnt: dict[str, int] = {"baseline": 0}

    del tables, meta_list, base_trackers
    gc.collect()

    # 2. Run ONLY the diverged branches for each non-baseline arm to settlement; untouched games inherit exact baseline row!
    spawned_map = info["spawned"]
    guard_map = info["guard_hits"]
    for b_arm in non_base_arms:
        br_items = spawned_map[b_arm]
        branched_cnt[b_arm] = len(br_items)
        # Start with exact copies of baseline rows (with arm renamed and pre-branch guard hits recorded)
        arm_rows = []
        for tid, br in enumerate(base_rows):
            rc = dict(br)
            rc["arm"] = b_arm
            rc["urg_le5_override_guard_hits"] = int(guard_map[b_arm][tid])
            arm_rows.append(rc)

        if br_items:
            br_tables = [x["table"] for x in br_items]
            br_metas = [x["meta"] for x in br_items]
            br_trackers = [x["trackers"] for x in br_items]
            _, el_arm = _run_tables_under_arm(
                br_tables,
                pol_template,
                controlled_seats,
                br_metas,
                br_trackers,
                b_arm,
                [],
                models,
                device=device,
                amp_dtype=amp_dtype,
                chunk_size=chunk_size,
            )
            for idx_b, item in enumerate(br_items):
                arm_rows[item["tid"]] = _finalize_row(
                    br_tables[idx_b], br_metas[idx_b], b_arm, br_trackers[idx_b]
                )
            elapsed_by_arm[b_arm] = el_arm
            del br_tables, br_metas, br_trackers, br_items
            gc.collect()
        else:
            elapsed_by_arm[b_arm] = 0.0
        rows_by_arm[b_arm] = arm_rows

    return rows_by_arm, elapsed_by_arm, branched_cnt


def build_summary(
    all_rows: list[dict[str, Any]],
    envs: list[str],
    arms: list[str],
    n_deals: int,
) -> dict[str, Any]:
    by_key: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for r in all_rows:
        by_key[(r["env"], r["arm"], int(r["deal_idx"]), int(r["shift"]))] = r

    def _compare(env: str, arm: str, pred: Any = None) -> dict[str, Any]:
        shifts = (0, 1) if env == "dual_v46" else (0, 1, 2, 3)
        d_all, dg, ddw, ddl, dnu, dnc, dns1, dnsym = [], [], [], [], [], [], [], []
        d_trig, dg_trig, ddl_trig, dnu_trig = [], [], [], []
        g_arm, g_base = [], []
        ov_total, ov_a_tot, ov_b_tot = 0, 0, 0
        b_arm, b_base, ob_arm, ob_base = 0, 0, 0, 0
        urg_opp_a, urg_play_a, urg_opp_b, urg_play_b, guard_hits = 0, 0, 0, 0, 0
        g2_a, g2_b = [], []
        zero_ov_identical, zero_ov_total = 0, 0

        for d in range(n_deals):
            for sh in shifts:
                ra = by_key[(env, arm, d, sh)]
                rb = by_key[(env, "baseline", d, sh)]
                if pred is not None and not pred(rb):
                    continue
                d_all.append(d)
                ga, gb = float(ra["g"]), float(rb["g"])
                g_arm.append(ga)
                g_base.append(gb)
                dg.append(ga - gb)
                ddw.append(float(ra["dw"]) - float(rb["dw"]))
                ddl.append(float(ra["dl"]) - float(rb["dl"]))
                dnu.append(float(ra["net_uncapped"]) - float(rb["net_uncapped"]))
                dnc.append(float(ra["net_capped"]) - float(rb["net_capped"]))
                dns1.append(float(ra["net_s1_uncapped"]) - float(rb["net_s1_uncapped"]))
                dnsym.append(float(ra["net_sym2x"]) - float(rb["net_sym2x"]))
                if int(ra["opp1_grab2"]) >= 0:
                    g2_a.append(int(ra["opp1_grab2"]))
                if int(rb["opp1_grab2"]) >= 0:
                    g2_b.append(int(rb["opp1_grab2"]))

                ov = int(ra["overrides_cnt"])
                ov_total += ov
                ov_a_tot += int(ra["override_A_cnt"])
                ov_b_tot += int(ra["override_B_cnt"])
                b_arm += int(ra["bombs_played_cnt"])
                b_base += int(rb["bombs_played_cnt"])
                ob_arm += int(ra["bombs_overbombed_cnt"])
                ob_base += int(rb["bombs_overbombed_cnt"])
                urg_opp_a += int(ra["urg_le5_bomb_opp"])
                urg_play_a += int(ra["urg_le5_bomb_play"])
                urg_opp_b += int(rb["urg_le5_bomb_opp"])
                urg_play_b += int(rb["urg_le5_bomb_play"])
                guard_hits += int(ra["urg_le5_override_guard_hits"])

                if ov > 0:
                    d_trig.append(d)
                    dg_trig.append(ga - gb)
                    ddl_trig.append(float(ra["dl"]) - float(rb["dl"]))
                    dnu_trig.append(float(ra["net_uncapped"]) - float(rb["net_uncapped"]))
                else:
                    zero_ov_total += 1
                    if ra["finish_order"] == rb["finish_order"]:
                        zero_ov_identical += 1

        n_g = len(d_all)
        return {
            "n_games": n_g,
            "n_triggered_games": len(d_trig),
            "triggered_game_pct": round(len(d_trig) / max(1, n_g) * 100.0, 2),
            "mean_overrides_per_game": round(ov_total / max(1, n_g), 4),
            "overrides_breakdown": {"total": ov_total, "A": ov_a_tot, "B": ov_b_tot},
            "zero_override_exact_match_pct": round(
                zero_ov_identical / max(1, zero_ov_total) * 100.0, 2
            ),
            "arm_ev": round(float(np.mean(g_arm)), 5) if g_arm else None,
            "base_ev": round(float(np.mean(g_base)), 5) if g_base else None,
            "delta_ev": _clustered_ci(d_all, dg),
            "delta_dw_pct": _clustered_ci(d_all, [x * 100.0 for x in ddw]),
            "delta_dl_pct": _clustered_ci(d_all, [x * 100.0 for x in ddl]),
            "arm_opp1_grab2_pct": round(float(np.mean(g2_a) * 100.0), 2) if g2_a else None,
            "base_opp1_grab2_pct": round(float(np.mean(g2_b) * 100.0), 2) if g2_b else None,
            "delta_net_uncapped_SMdG": _clustered_ci(d_all, dnu),
            "delta_net_capped_17_5B": _clustered_ci(d_all, dnc),
            "delta_net_S1_MdG": _clustered_ci(d_all, dns1),
            "delta_net_sym2x": _clustered_ci(d_all, dnsym),
            "triggered_only_delta_ev": _clustered_ci(d_trig, dg_trig),
            "triggered_only_delta_dl_pct": _clustered_ci(d_trig, [x * 100.0 for x in ddl_trig]),
            "triggered_only_delta_net_uncapped": _clustered_ci(d_trig, dnu_trig),
            "bombs_per_game": {
                "arm": round(b_arm / max(1, n_g), 4),
                "base": round(b_base / max(1, n_g), 4),
            },
            "overbombed_pct": {
                "arm": round(ob_arm / max(1, b_arm) * 100.0, 2),
                "base": round(ob_base / max(1, b_base) * 100.0, 2),
            },
            "urg_le5_intercept_pct": {
                "arm": round(urg_play_a / max(1, urg_opp_a) * 100.0, 2),
                "base": round(urg_play_b / max(1, urg_opp_b) * 100.0, 2),
                "guard_hits": guard_hits,
            },
        }

    out: dict[str, Any] = {"by_env": {}, "pooled_solo": {}}
    for env in envs:
        out["by_env"][env] = {}
        for arm in arms:
            if arm == "baseline":
                continue
            out["by_env"][env][arm] = {
                "all": _compare(env, arm, None),
                "partner_weak": _compare(env, arm, lambda r: r["partner_tier"] == "weak"),
                "partner_mid": _compare(env, arm, lambda r: r["partner_tier"] == "mid"),
                "partner_strong": _compare(env, arm, lambda r: r["partner_tier"] == "strong"),
                "opp_lead": _compare(env, arm, lambda r: r["first_team"] == "opp_team"),
                "my_lead": _compare(env, arm, lambda r: r["first_team"] == "my_team"),
                "opp_M_ge_2": _compare(env, arm, lambda r: float(r["m_mult"]) >= 2.0),
            }

    if "solo_avg" in envs and "solo_v46" in envs:
        for arm in arms:
            if arm == "baseline":
                continue
            d_ids, dg_p, ddl_p, dnu_p, dnc_p = [], [], [], [], []
            for d in range(n_deals):
                for env in ("solo_avg", "solo_v46"):
                    for sh in range(4):
                        ra = by_key[(env, arm, d, sh)]
                        rb = by_key[(env, "baseline", d, sh)]
                        d_ids.append(d)
                        dg_p.append(float(ra["g"]) - float(rb["g"]))
                        ddl_p.append((float(ra["dl"]) - float(rb["dl"])) * 100.0)
                        dnu_p.append(float(ra["net_uncapped"]) - float(rb["net_uncapped"]))
                        dnc_p.append(float(ra["net_capped"]) - float(rb["net_capped"]))
            out["pooled_solo"][arm] = {
                "delta_ev": _clustered_ci(d_ids, dg_p),
                "delta_dl_pct": _clustered_ci(d_ids, ddl_p),
                "delta_net_uncapped_SMdG": _clustered_ci(d_ids, dnu_p),
                "delta_net_capped_17_5B": _clustered_ci(d_ids, dnc_p),
            }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="P0 Frozen V5.1 Bomb-Reduction Full-Game Paired Evaluation (620M, Exact Branching CRN)."
    )
    parser.add_argument("--preset", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--n-deals", type=int, default=0)
    parser.add_argument("--block-deals", type=int, default=500)
    parser.add_argument("--envs", type=str, default="solo_avg,solo_v46,dual_v46")
    parser.add_argument("--arms", type=str, default="baseline,A_early,B_5plus,C_union,C_nocap")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp-dtype", type=str, default="fp16")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args(argv)

    if args.preset == "smoke":
        seed_base = args.seed_base or 620_010_000
        n_deals = args.n_deals or 50
    else:
        seed_base = args.seed_base or 620_000_000
        n_deals = args.n_deals or 2000

    envs = [x.strip() for x in args.envs.split(",") if x.strip()]
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    if "baseline" not in arms:
        raise ValueError("'baseline' must be included in --arms")
    for e in envs:
        if e not in ALL_ENVS:
            raise ValueError(f"Unsupported env {e!r}")
    for a in arms:
        if a not in ALL_ARMS:
            raise ValueError(f"Unsupported arm {a!r}")

    _guard_seed_range(seed_base, n_deals)

    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else (_THIS_FILE.parent / f"out_{args.preset}_{seed_base}_{n_deals}").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    ckpts = {
        "v51": DEFAULT_V51_CKPT.resolve(strict=True),
        "v46": ev.DEFAULT_V46_CKPT.resolve(strict=True),
        "hco_avg": ev.DEFAULT_HCO_AVG_CKPT.resolve(strict=True),
    }
    sha_map = {k: ev._file_sha256(p) for k, p in ckpts.items()}
    sha_map["eval_acceptance_py"] = ev._file_sha256(Path(ev.__file__).resolve())
    sha_map["run_bomb_policy_620m_py"] = ev._file_sha256(_THIS_FILE)

    print(
        f"[BOMB-EXP-620M] preset={args.preset} seed_base={seed_base} n_deals={n_deals} "
        f"block={args.block_deals} envs={envs} arms={arms} device={device} amp={args.amp_dtype}",
        flush=True,
    )

    t_start = time.perf_counter()
    v51_net, _ = load_deploy_checkpoint(ckpts["v51"], map_location=device)
    v46_net, _ = load_v46_adapter(ckpts["v46"], map_location=device)
    avg_net, _ = load_deploy_checkpoint(ckpts["hco_avg"], map_location=device)
    for m in (v51_net, v46_net, avg_net):
        m.eval()
    models = {"v51": v51_net, "v46": v46_net, "hco_avg": avg_net}

    deals = make_deals_v5(seed_base, n_deals)
    for i, d in enumerate(deals):
        if not np.all(np.bincount(d["dealt"].ravel(), minlength=54) == 2):
            raise RuntimeError(f"108-card conservation violated on deal {i} (seed={seed_base+i})")
    deal_manifest_sha = hashlib.sha256(b"".join(_deal_digest(d) for d in deals)).hexdigest()
    deal_strengths = np.stack([ev._deal_strengths_4(d) for d in deals], axis=0)

    all_rows: list[dict[str, Any]] = []
    timings: dict[str, Any] = {}
    block_sz = max(1, int(args.block_deals))
    n_blocks = int(math.ceil(n_deals / float(block_sz)))

    with (out_dir / "games.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=GAME_FIELDS)
        writer.writeheader()
        for env_name in envs:
            env_el = defaultdict(float)
            env_br = defaultdict(int)
            env_ov = defaultdict(int)
            env_games = 0
            for blk in range(n_blocks):
                d0 = blk * block_sz
                d1 = min(n_deals, d0 + block_sz)
                rows_by_arm, el_by_arm, br_by_arm = run_env_all_arms_block(
                    cpp,
                    env_name,
                    arms,
                    deals[d0:d1],
                    deal_strengths[d0:d1],
                    d0,
                    seed_base,
                    models,
                    device=device,
                    amp_dtype=args.amp_dtype,
                    chunk_size=args.chunk_size,
                )
                env_games += len(rows_by_arm["baseline"])
                for arm in arms:
                    writer.writerows(rows_by_arm[arm])
                    all_rows.extend(rows_by_arm[arm])
                    env_el[arm] += el_by_arm[arm]
                    env_br[arm] += br_by_arm[arm]
                    env_ov[arm] += sum(int(r["overrides_cnt"]) for r in rows_by_arm[arm])
                del rows_by_arm
                gc.collect()
                if n_blocks > 1:
                    cum_blk = sum(env_el.values())
                    print(
                        f"    [{env_name:8s}] block {blk+1}/{n_blocks} ({d1}/{n_deals} deals) cum={cum_blk:6.1f}s",
                        flush=True,
                    )
            fh.flush()
            for arm in arms:
                tag = f"{env_name}/{arm}"
                timings[tag] = {
                    "n_effective_games": env_games,
                    "n_branched_games": env_br[arm],
                    "elapsed_s": round(env_el[arm], 2),
                    "overrides_total": env_ov[arm],
                }
                print(
                    f"  [{tag:18s}] eff={env_games:5d} br={env_br[arm]:5d} in {env_el[arm]:6.2f}s | overrides={env_ov[arm]}",
                    flush=True,
                )

    summary = build_summary(all_rows, envs, arms, n_deals)
    total_elapsed = round(time.perf_counter() - t_start, 2)
    total_games = len(all_rows)
    play_elapsed = sum(v["elapsed_s"] for v in timings.values())

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "preset": args.preset,
        "method": "exact_first_divergence_branching_crn",
        "seed_base": seed_base,
        "seed_end": seed_base + n_deals - 1,
        "n_deals": n_deals,
        "block_deals": block_sz,
        "envs": envs,
        "arms": arms,
        "n_effective_games": total_games,
        "deal_manifest_sha256": deal_manifest_sha,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "amp_dtype": args.amp_dtype,
        "chunk_size": args.chunk_size,
        "sha256": sha_map,
        "timings": timings,
        "play_elapsed_s": round(play_elapsed, 2),
        "total_elapsed_s": total_elapsed,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[DONE] Saved {out_dir} (total {total_elapsed}s, {total_games} effective games)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
