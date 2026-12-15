"""S-Pre1: Micro-Action Anatomy of V5.1 vs A100 Partner-Policy Mismatch on P_MID (S2/S5/S8).

Uses Exact First-Divergence Branching CRN on the 610M diagnostic domain (N=2,000 deals,
all 3,201 P_MID rotations including all 1,304 S5 Mid/Mid rotations) to:
  1. Compare full-trajectory behavioral profiles of frozen V5.1 u0080 vs frozen A100
     under RoomAvg (hco_avg) vs V4.6 partners against V4.6+V4.6 opponents.
  2. Attribute Delta_G(V5.1 - A100) and DiD(V4.6 partner - RoomAvg partner) to the
     EXACT first-divergence action category, game phase, and partner-pass context.

Strictly read-only on business code, model weights, and sealed 700M final deals.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
    ACTION_KINDS,
    ACTION_OFFSET_KIND_OH,
    HISTORY_DIM,
    HISTORY_LEN,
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
BOMB_SET = {KIND_BOMB_IDX, KIND_STRAIGHT_FLUSH_IDX, KIND_FOUR_KINGS_IDX}
MIDDLE_FEE = 0.15
MIDDLE_CAP_B = 17.5


def _guard_seed_range(seed_base: int, n_deals: int) -> None:
    lo = int(seed_base)
    hi = int(seed_base) + int(n_deals) - 1
    forbidden = (
        ("TRAIN [100M, 500M)", 100_000_000, 499_999_999),
        ("OLD_DEV [600M, 601M)", 600_000_000, 600_999_999),
        ("SEALED_FINAL [700M, 800M)", 700_000_000, 799_999_999),
    )
    for name, f_lo, f_hi in forbidden:
        if not (hi < f_lo or lo > f_hi):
            raise ValueError(f"REFUSED: seed range [{lo}, {hi}] overlaps forbidden domain {name}!")


def _tier_of(os_val: float) -> tuple[int, str]:
    if os_val < 3.5:
        return 0, "weak"
    if os_val < 5.5:
        return 1, "mid"
    return 2, "strong"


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


def _new_beh_stats() -> dict[str, int]:
    return {
        "hero_turns": 0,
        "fl_cnt": 0,
        "fl_single": 0,
        "fl_pair": 0,
        "fl_triple": 0,
        "fl_straight": 0,
        "fl_triple_plus": 0,
        "fl_tube": 0,
        "fl_plate": 0,
        "fl_bomb": 0,
        "fol_opp_cnt": 0,
        "fol_opp_pass": 0,
        "fol_opp_nonbomb_play": 0,
        "fol_opp_bomb": 0,
        "fol_partner_cnt": 0,
        "fol_partner_pass": 0,
        "fol_partner_override": 0,
        "fol_partner_override_gt2": 0,
        "p2pass_opp_cnt": 0,
        "p2pass_opp_play": 0,
        "p2pass_opp_bomb": 0,
        "urg_opp_le5_cnt": 0,
        "urg_opp_le5_play": 0,
        "urg_opp_le5_bomb": 0,
        "partner_turns": 0,
        "partner_fol_cnt": 0,
        "partner_fol_pass": 0,
        "partner_override_hero": 0,
        "partner_bombs": 0,
    }


def _update_beh(
    beh: dict[str, int],
    *,
    seat: int,
    is_fl: bool,
    ctrl_rel: int,
    chosen_kind: int,
    partner_rem: int,
    ctrl_opp_rem: int,
    partner_consec_pass: int,
) -> int:
    """Update behavior stats and return updated partner_consec_pass."""
    is_pass = chosen_kind == KIND_PASS_IDX
    is_bomb = chosen_kind in BOMB_SET

    if seat == 0:
        beh["hero_turns"] += 1
        if is_fl:
            beh["fl_cnt"] += 1
            if chosen_kind == KIND_SINGLE_IDX:
                beh["fl_single"] += 1
            elif chosen_kind == KIND_PAIR_IDX:
                beh["fl_pair"] += 1
            elif chosen_kind == KIND_TRIPLE_IDX:
                beh["fl_triple"] += 1
            elif chosen_kind == KIND_STRAIGHT_IDX:
                beh["fl_straight"] += 1
            elif chosen_kind == KIND_TRIPLE_PLUS_IDX:
                beh["fl_triple_plus"] += 1
            elif chosen_kind == KIND_STRAIGHT_PAIR_IDX:
                beh["fl_tube"] += 1
            elif chosen_kind == KIND_STRAIGHT_TRIPLE_IDX:
                beh["fl_plate"] += 1
            elif is_bomb:
                beh["fl_bomb"] += 1
        elif ctrl_rel == 2:
            beh["fol_partner_cnt"] += 1
            if is_pass:
                beh["fol_partner_pass"] += 1
            else:
                beh["fol_partner_override"] += 1
                if partner_rem > 2:
                    beh["fol_partner_override_gt2"] += 1
        elif ctrl_rel in (1, 3):
            beh["fol_opp_cnt"] += 1
            if is_pass:
                beh["fol_opp_pass"] += 1
            elif is_bomb:
                beh["fol_opp_bomb"] += 1
            else:
                beh["fol_opp_nonbomb_play"] += 1

            if partner_consec_pass >= 2:
                beh["p2pass_opp_cnt"] += 1
                if not is_pass:
                    beh["p2pass_opp_play"] += 1
                if is_bomb:
                    beh["p2pass_opp_bomb"] += 1

            if 1 <= ctrl_opp_rem <= 5:
                beh["urg_opp_le5_cnt"] += 1
                if not is_pass:
                    beh["urg_opp_le5_play"] += 1
                if is_bomb:
                    beh["urg_opp_le5_bomb"] += 1
    elif seat == 2:
        beh["partner_turns"] += 1
        if not is_fl:
            beh["partner_fol_cnt"] += 1
            if is_pass:
                beh["partner_fol_pass"] += 1
                if ctrl_rel in (1, 3):
                    partner_consec_pass += 1
            else:
                partner_consec_pass = 0
                if ctrl_rel == 2:  # seat 0 is partner of seat 2
                    beh["partner_override_hero"] += 1
        else:
            partner_consec_pass = 0
        if not is_pass and is_bomb:
            beh["partner_bombs"] += 1

    return partner_consec_pass


def _classify_divergence(
    is_fl: bool,
    ctrl_rel: int,
    a100_k: int,
    v51_k: int,
) -> str:
    if is_fl:
        if a100_k == v51_k:
            return "FL_same_kind_rank"
        return "FL_diff_kind"
    if ctrl_rel == 2:
        if a100_k == KIND_PASS_IDX and v51_k != KIND_PASS_IDX:
            return "FOL_partner_v51_override"
        if v51_k == KIND_PASS_IDX and a100_k != KIND_PASS_IDX:
            return "FOL_partner_a100_override"
        return "FOL_partner_both_override"
    # Following opponent
    a_pass = a100_k == KIND_PASS_IDX
    v_pass = v51_k == KIND_PASS_IDX
    a_bomb = a100_k in BOMB_SET
    v_bomb = v51_k in BOMB_SET
    if v_bomb and not a_bomb:
        return "FOL_opp_v51_bomb"
    if a_bomb and not v_bomb:
        return "FOL_opp_a100_bomb"
    if v_pass and not a_pass:
        return "FOL_opp_v51_pass"
    if a_pass and not v_pass:
        return "FOL_opp_v51_play"
    return "FOL_opp_both_play_diff"


def _step_forced_single_action(
    t: Any,
    beh: dict[str, int],
    partner_consec_pass: int,
) -> int:
    """Advance forced 1-action turns while preserving accurate partner_consec_pass & behavior stats."""
    while (not t.done) and int(t.num_legal_actions) == 1:
        s = int(t.current_seat)
        is_fl = bool(t.is_free_lead)
        gpos = int(t.trick_greater_pos)
        ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - s) % 4)
        pub = t.public_counts
        if s in (0, 2):
            am1 = np.empty((1, ACTION_DIM), dtype=np.float32)
            t.encode_actions_into(s, am1)
            k0 = int(np.argmax(am1[0, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))
            partner_rem = int(pub[(s + 2) % 4])
            ctrl_opp_rem = int(pub[(s + 1) % 4]) if ctrl_rel == 1 else (int(pub[(s + 3) % 4]) if ctrl_rel == 3 else -1)
            partner_consec_pass = _update_beh(
                beh,
                seat=s,
                is_fl=is_fl,
                ctrl_rel=ctrl_rel,
                chosen_kind=k0,
                partner_rem=partner_rem,
                ctrl_opp_rem=ctrl_opp_rem,
                partner_consec_pass=partner_consec_pass,
            )
        t.step(0)
    return partner_consec_pass


def _run_branch_v51(
    branch_items: list[dict[str, Any]],
    partner_key: str,
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str,
    chunk_size: int,
    max_action_tokens: int = 16384,
) -> None:
    """Finish cloned V5.1 tables from first-divergence step to settlement."""
    if not branch_items:
        return
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    pol = ["v51", "v46", partner_key, "v46"]
    tables = [it["table"] for it in branch_items]
    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    active = list(range(len(tables)))

    while active:
        by_model: dict[str, list[int]] = {}
        next_active: list[int] = []
        for idx in active:
            it = branch_items[idx]
            t = tables[idx]
            it["p_cpass"] = _step_forced_single_action(t, it["beh"], it["p_cpass"])
            if not t.done:
                m_key = pol[int(t.current_seat)]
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
                    it = branch_items[tid]
                    s = int(t.current_seat)
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    chosen = int(np.argmax(lg_all[a0:a1]))
                    if s in (0, 2):
                        am_i = am_buf[a0:a1]
                        k = int(np.argmax(am_i[chosen, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))
                        is_fl = bool(t.is_free_lead)
                        gpos = int(t.trick_greater_pos)
                        ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - s) % 4)
                        pub = t.public_counts
                        partner_rem = int(pub[(s + 2) % 4])
                        ctrl_opp_rem = (
                            int(pub[(s + 1) % 4]) if ctrl_rel == 1 else (int(pub[(s + 3) % 4]) if ctrl_rel == 3 else -1)
                        )
                        it["p_cpass"] = _update_beh(
                            it["beh"],
                            seat=s,
                            is_fl=is_fl,
                            ctrl_rel=ctrl_rel,
                            chosen_kind=k,
                            partner_rem=partner_rem,
                            ctrl_opp_rem=ctrl_opp_rem,
                            partner_consec_pass=it["p_cpass"],
                        )
                    t.step(chosen)

        active = [i for i in next_active if not tables[i].done]


def run_paired_block(
    cpp: Any,
    block_rots: list[dict[str, Any]],
    partner_key: str,
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str,
    chunk_size: int,
    max_action_tokens: int = 16384,
) -> list[dict[str, Any]]:
    """Run A100 base trajectory and exact first-divergence V5.1 branch on block_rots."""
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    n = len(block_rots)
    tables = []
    behs_a100 = [_new_beh_stats() for _ in range(n)]
    p_cpass = [0] * n
    diverged = [False] * n
    div_info: list[dict[str, Any]] = [{} for _ in range(n)]
    branch_items: list[dict[str, Any]] = []
    branch_map: dict[int, dict[str, Any]] = {}

    for r in block_rots:
        t = cpp.FastTable(512)
        t.reset_from_hands(r["lvl_idx"], r["base_fp"], r["dealt"], r["shift"])
        tables.append(t)

    pol = ["a100", "v46", partner_key, "v46"]
    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    active = list(range(n))

    while active:
        by_model: dict[str, list[int]] = {}
        next_active: list[int] = []
        for idx in active:
            t = tables[idx]
            p_cpass[idx] = _step_forced_single_action(t, behs_a100[idx], p_cpass[idx])
            if not t.done:
                m_key = pol[int(t.current_seat)]
                by_model.setdefault(m_key, []).append(idx)
                next_active.append(idx)
        if not next_active:
            break

        for m_key, idxs in by_model.items():
            net = models[m_key]
            is_hero_group = m_key == "a100"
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

                sv_t = torch.from_numpy(sv_buf[:bsz]).to(device)
                hm_t = torch.from_numpy(hm_buf[:bsz]).to(device)
                am_t = torch.from_numpy(am_buf).to(device)
                of_t = torch.from_numpy(offs).to(device)

                with torch.inference_mode(), torch.amp.autocast(
                    device_type=device.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    out = net.forward_public(
                        sv_t, hm_t, am_t, of_t, return_belief=False, detach_v_pub=True
                    )
                    lg_all = out.flat_logits.float().cpu().numpy()

                    # Query V5.1 on exact same states for undiverged hero turns
                    v51_lg_all = None
                    if is_hero_group and any(not diverged[tid] for tid in chunk_ids):
                        out_v51 = models["v51"].forward_public(
                            sv_t, hm_t, am_t, of_t, return_belief=False, detach_v_pub=True
                        )
                        v51_lg_all = out_v51.flat_logits.float().cpu().numpy()

                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    s = int(t.current_seat)
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    lg_m = lg_all[a0:a1]
                    chosen = int(np.argmax(lg_m))
                    am_i = am_buf[a0:a1]
                    k_a100 = int(np.argmax(am_i[chosen, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))

                    is_fl = bool(t.is_free_lead)
                    gpos = int(t.trick_greater_pos)
                    ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - s) % 4)
                    pub = t.public_counts
                    partner_rem = int(pub[(s + 2) % 4])
                    ctrl_opp_rem = (
                        int(pub[(s + 1) % 4]) if ctrl_rel == 1 else (int(pub[(s + 3) % 4]) if ctrl_rel == 3 else -1)
                    )

                    if is_hero_group and (not diverged[tid]) and v51_lg_all is not None:
                        v_lg = v51_lg_all[a0:a1]
                        v_chosen = int(np.argmax(v_lg))
                        if v_chosen != chosen:
                            diverged[tid] = True
                            k_v51 = int(np.argmax(am_i[v_chosen, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))
                            my_rem = int(pub[0])
                            min_opp_rem = min(int(pub[1]), int(pub[3]))
                            pr_a = np.exp(lg_m - float(lg_m.max()))
                            p_a100 = float(pr_a[chosen] / float(pr_a.sum()))
                            pr_v = np.exp(v_lg - float(v_lg.max()))
                            p_v51 = float(pr_v[v_chosen] / float(pr_v.sum()))
                            cc_a = int(round(float(am_i[chosen, ACTION_COL_CARD_COUNT]) * 8.0))
                            cc_v = int(round(float(am_i[v_chosen, ACTION_COL_CARD_COUNT]) * 8.0))
                            cat = _classify_divergence(is_fl, ctrl_rel, k_a100, k_v51)
                            div_info[tid] = {
                                "div_step": int(t.step_count),
                                "div_hero_turn": int(behs_a100[tid]["hero_turns"]) + 1,
                                "div_my_rem": my_rem,
                                "div_partner_rem": partner_rem,
                                "div_min_opp_rem": min_opp_rem,
                                "div_is_fl": int(is_fl),
                                "div_ctrl_rel": int(ctrl_rel),
                                "div_p_cpass": int(p_cpass[tid]),
                                "div_a100_kind": ACTION_KINDS[k_a100],
                                "div_v51_kind": ACTION_KINDS[k_v51],
                                "div_a100_cc": cc_a,
                                "div_v51_cc": cc_v,
                                "div_a100_p": round(p_a100, 4),
                                "div_v51_p": round(p_v51, 4),
                                "div_cat": cat,
                            }
                            bt = t.clone()
                            b_beh = copy.deepcopy(behs_a100[tid])
                            b_cpass = _update_beh(
                                b_beh,
                                seat=0,
                                is_fl=is_fl,
                                ctrl_rel=ctrl_rel,
                                chosen_kind=k_v51,
                                partner_rem=partner_rem,
                                ctrl_opp_rem=ctrl_opp_rem,
                                partner_consec_pass=p_cpass[tid],
                            )
                            bt.step(v_chosen)
                            b_item = {"tid": tid, "table": bt, "beh": b_beh, "p_cpass": b_cpass}
                            branch_items.append(b_item)
                            branch_map[tid] = b_item

                    if s in (0, 2):
                        p_cpass[tid] = _update_beh(
                            behs_a100[tid],
                            seat=s,
                            is_fl=is_fl,
                            ctrl_rel=ctrl_rel,
                            chosen_kind=k_a100,
                            partner_rem=partner_rem,
                            ctrl_opp_rem=ctrl_opp_rem,
                            partner_consec_pass=p_cpass[tid],
                        )
                    t.step(chosen)

        active = [i for i in next_active if not tables[i].done]

    # Finish all branched V5.1 games
    _run_branch_v51(
        branch_items,
        partner_key,
        models,
        device=device,
        amp_dtype=amp_dtype,
        chunk_size=chunk_size,
        max_action_tokens=max_action_tokens,
    )

    out_rows: list[dict[str, Any]] = []
    for i, r in enumerate(block_rots):
        ta = tables[i]
        assert bool(ta.done), f"A100 table unfinished d={r['deal_idx']} r={r['shift']}"
        ga = int(round(float(ta.bean_mult[0])))
        oa = tuple(int(x) for x in ta.finish_order)
        if diverged[i]:
            bi = branch_map[i]
            tv = bi["table"]
            assert bool(tv.done), f"V5.1 branch unfinished d={r['deal_idx']} r={r['shift']}"
            gv = int(round(float(tv.bean_mult[0])))
            ov = tuple(int(x) for x in tv.finish_order)
            bv = bi["beh"]
            di = div_info[i]
        else:
            gv = ga
            ov = oa
            bv = behs_a100[i]
            di = {
                "div_step": -1,
                "div_hero_turn": -1,
                "div_my_rem": -1,
                "div_partner_rem": -1,
                "div_min_opp_rem": -1,
                "div_is_fl": -1,
                "div_ctrl_rel": -1,
                "div_p_cpass": -1,
                "div_a100_kind": "",
                "div_v51_kind": "",
                "div_a100_cc": -1,
                "div_v51_cc": -1,
                "div_a100_p": -1.0,
                "div_v51_p": -1.0,
                "div_cat": "NO_DIVERGE",
            }
        ba = behs_a100[i]
        row = {
            "deal_idx": r["deal_idx"],
            "seed": r["seed"],
            "shift": r["shift"],
            "cell_id": r["cell_id"],
            "first_team": r["first_team"],
            "partner": partner_key,
            "self_os": r["self_os"],
            "partner_os": r["partner_os"],
            "s_mult": r["s_mult"],
            "m_mult": r["m_mult"],
            "diverged": int(diverged[i]),
            "g_a100": ga,
            "g_v51": gv,
            "delta_g": gv - ga,
            "hero_1st_a100": int(oa[0] == 0),
            "hero_1st_v51": int(ov[0] == 0),
            "partner_1st_a100": int(oa[0] == 2),
            "partner_1st_v51": int(ov[0] == 2),
            "dw_a100": int(ga == 4),
            "dw_v51": int(gv == 4),
            "dl_a100": int(ga == -4),
            "dl_v51": int(gv == -4),
            "opp1_grab2_a100": int(oa[1] in (0, 2)) if oa[0] in (1, 3) else -1,
            "opp1_grab2_v51": int(ov[1] in (0, 2)) if ov[0] in (1, 3) else -1,
            **di,
        }
        for k, v in ba.items():
            row[f"a100_{k}"] = v
        for k, v in bv.items():
            row[f"v51_{k}"] = v
        out_rows.append(row)
    return out_rows


def _summarize_beh(rows: list[dict[str, Any]], prefix: str) -> dict[str, float]:
    n = max(1, len(rows))
    s = lambda col: sum(int(r[f"{prefix}_{col}"]) for r in rows)
    fl = max(1, s("fl_cnt"))
    fo = max(1, s("fol_opp_cnt"))
    fp = max(1, s("fol_partner_cnt"))
    p2 = max(1, s("p2pass_opp_cnt"))
    ug = max(1, s("urg_opp_le5_cnt"))
    o1_rows = [r for r in rows if int(r[f"opp1_grab2_{prefix}"]) >= 0]
    return {
        "n_games": len(rows),
        "ev": round(float(np.mean([int(r[f"g_{prefix}"]) for r in rows])), 4),
        "wr_pct": round(100.0 * float(np.mean([int(r[f"g_{prefix}"]) > 0 for r in rows])), 2),
        "dw_pct": round(100.0 * float(np.mean([int(r[f"dw_{prefix}"]) for r in rows])), 2),
        "dl_pct": round(100.0 * float(np.mean([int(r[f"dl_{prefix}"]) for r in rows])), 2),
        "hero_1st_pct": round(100.0 * float(np.mean([int(r[f"hero_1st_{prefix}"]) for r in rows])), 2),
        "partner_1st_pct": round(100.0 * float(np.mean([int(r[f"partner_1st_{prefix}"]) for r in rows])), 2),
        "opp1_grab2_pct": round(
            100.0 * float(np.mean([int(r[f"opp1_grab2_{prefix}"]) for r in o1_rows])) if o1_rows else 0.0, 2
        ),
        "fl_per_game": round(s("fl_cnt") / n, 3),
        "fl_single_pct": round(100.0 * s("fl_single") / fl, 2),
        "fl_pair_pct": round(100.0 * s("fl_pair") / fl, 2),
        "fl_straight_pct": round(100.0 * s("fl_straight") / fl, 2),
        "fl_triple_plus_pct": round(100.0 * s("fl_triple_plus") / fl, 2),
        "fl_tube_plate_pct": round(100.0 * (s("fl_tube") + s("fl_plate")) / fl, 2),
        "fl_bomb_pct": round(100.0 * s("fl_bomb") / fl, 2),
        "fol_opp_pass_pct": round(100.0 * s("fol_opp_pass") / fo, 2),
        "fol_opp_bomb_pct": round(100.0 * s("fol_opp_bomb") / fo, 2),
        "fol_partner_override_pct": round(100.0 * s("fol_partner_override") / fp, 2),
        "fol_partner_override_gt2_pct": round(100.0 * s("fol_partner_override_gt2") / fp, 2),
        "p2pass_takeover_pct": round(100.0 * s("p2pass_opp_play") / p2, 2),
        "p2pass_bomb_pct": round(100.0 * s("p2pass_opp_bomb") / p2, 2),
        "urg_le5_play_pct": round(100.0 * s("urg_opp_le5_play") / ug, 2),
        "urg_le5_bomb_pct": round(100.0 * s("urg_opp_le5_bomb") / ug, 2),
        "hero_bombs_per_game": round((s("fl_bomb") + s("fol_opp_bomb")) / n, 3),
    }


def _build_subset_analysis(
    rows_avg: list[dict[str, Any]],
    rows_v46: list[dict[str, Any]],
) -> dict[str, Any]:
    # Verify exact rotation alignment
    assert len(rows_avg) == len(rows_v46)
    by_key_avg = {(int(r["deal_idx"]), int(r["shift"])): r for r in rows_avg}
    by_key_v46 = {(int(r["deal_idx"]), int(r["shift"])): r for r in rows_v46}
    keys = sorted(by_key_avg.keys())
    assert keys == sorted(by_key_v46.keys())

    dids = [k[0] for k in keys]
    dg_avg = [float(by_key_avg[k]["delta_g"]) for k in keys]
    dg_v46 = [float(by_key_v46[k]["delta_g"]) for k in keys]
    did_vals = [v - a for v, a in zip(dg_v46, dg_avg)]

    # Category-level breakdown for each partner + contribution to total mean Delta_G
    n_tot = max(1, len(keys))
    cats = sorted(set(r["div_cat"] for r in rows_avg) | set(r["div_cat"] for r in rows_v46))
    by_cat: dict[str, Any] = {}
    for cat in cats:
        sub_a = [r for r in rows_avg if r["div_cat"] == cat]
        sub_v = [r for r in rows_v46 if r["div_cat"] == cat]
        ci_a = _clustered_ci([int(r["deal_idx"]) for r in sub_a], [float(r["delta_g"]) for r in sub_a])
        ci_v = _clustered_ci([int(r["deal_idx"]) for r in sub_v], [float(r["delta_g"]) for r in sub_v])
        contrib_a = sum(float(r["delta_g"]) for r in sub_a) / n_tot
        contrib_v = sum(float(r["delta_g"]) for r in sub_v) / n_tot
        by_cat[cat] = {
            "avg_partner": {
                "n": len(sub_a),
                "share_pct": round(100.0 * len(sub_a) / n_tot, 2),
                "cond_delta_g": ci_a,
                "contrib_to_total_delta_g": round(contrib_a, 5),
            },
            "v46_partner": {
                "n": len(sub_v),
                "share_pct": round(100.0 * len(sub_v) / n_tot, 2),
                "cond_delta_g": ci_v,
                "contrib_to_total_delta_g": round(contrib_v, 5),
            },
            "contrib_did_v46_minus_avg": round(contrib_v - contrib_a, 5),
        }

    # Phase breakdown (by div_my_rem)
    def _phase(r: dict[str, Any]) -> str:
        if not int(r["diverged"]):
            return "NO_DIVERGE"
        rem = int(r["div_my_rem"])
        if rem >= 18:
            return "early_ge18"
        if rem >= 10:
            return "mid_10_17"
        return "late_le9"

    by_phase: dict[str, Any] = {}
    for ph in ("early_ge18", "mid_10_17", "late_le9", "NO_DIVERGE"):
        sub_a = [r for r in rows_avg if _phase(r) == ph]
        sub_v = [r for r in rows_v46 if _phase(r) == ph]
        contrib_a = sum(float(r["delta_g"]) for r in sub_a) / n_tot
        contrib_v = sum(float(r["delta_g"]) for r in sub_v) / n_tot
        by_phase[ph] = {
            "avg_n": len(sub_a),
            "avg_cond_dg": _clustered_ci([int(r["deal_idx"]) for r in sub_a], [float(r["delta_g"]) for r in sub_a]),
            "avg_contrib": round(contrib_a, 5),
            "v46_n": len(sub_v),
            "v46_cond_dg": _clustered_ci([int(r["deal_idx"]) for r in sub_v], [float(r["delta_g"]) for r in sub_v]),
            "v46_contrib": round(contrib_v, 5),
            "contrib_did": round(contrib_v - contrib_a, 5),
        }

    # FL diff_kind top pairs (a100_kind -> v51_kind)
    fl_pairs_avg = defaultdict(list)
    fl_pairs_v46 = defaultdict(list)
    for r in rows_avg:
        if r["div_cat"] == "FL_diff_kind":
            fl_pairs_avg[f"{r['div_a100_kind']}->{r['div_v51_kind']}"].append(float(r["delta_g"]))
    for r in rows_v46:
        if r["div_cat"] == "FL_diff_kind":
            fl_pairs_v46[f"{r['div_a100_kind']}->{r['div_v51_kind']}"].append(float(r["delta_g"]))
    all_fl_keys = sorted(
        set(fl_pairs_avg.keys()) | set(fl_pairs_v46.keys()),
        key=lambda k: -(len(fl_pairs_avg[k]) + len(fl_pairs_v46[k])),
    )[:12]
    fl_diff_top = {}
    for fk in all_fl_keys:
        va = fl_pairs_avg[fk]
        vv = fl_pairs_v46[fk]
        fl_diff_top[fk] = {
            "avg_n": len(va),
            "avg_mean_dg": round(float(np.mean(va)), 4) if va else None,
            "avg_contrib": round(sum(va) / n_tot, 5),
            "v46_n": len(vv),
            "v46_mean_dg": round(float(np.mean(vv)), 4) if vv else None,
            "v46_contrib": round(sum(vv) / n_tot, 5),
        }

    return {
        "n_rotations": len(keys),
        "n_deals": len(set(dids)),
        "delta_ev_avg_partner": _clustered_ci(dids, dg_avg),
        "delta_ev_v46_partner": _clustered_ci(dids, dg_v46),
        "did_v46_minus_avg": _clustered_ci(dids, did_vals),
        "behavior": {
            "avg_partner": {
                "a100": _summarize_beh(rows_avg, "a100"),
                "v51": _summarize_beh(rows_avg, "v51"),
            },
            "v46_partner": {
                "a100": _summarize_beh(rows_v46, "a100"),
                "v51": _summarize_beh(rows_v46, "v51"),
            },
        },
        "first_divergence_by_cat": by_cat,
        "first_divergence_by_phase": by_phase,
        "fl_diff_kind_top": fl_diff_top,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S-Pre1: Micro-action anatomy on P_MID (S2/S5/S8).")
    parser.add_argument("--seed-base", type=int, default=610_000_000)
    parser.add_argument("--n-deals", type=int, default=2000)
    parser.add_argument("--block-rots", type=int, default=512)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--amp-dtype", type=str, default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args(argv)

    _guard_seed_range(args.seed_base, args.n_deals)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    t0 = time.perf_counter()
    v51_net, _ = load_deploy_checkpoint(DEFAULT_V51_CKPT, map_location=device)
    a100_net, _ = load_deploy_checkpoint(ev.DEFAULT_A100_CKPT, map_location=device)
    avg_net, _ = load_deploy_checkpoint(ev.DEFAULT_HCO_AVG_CKPT, map_location=device)
    v46_net, _ = load_v46_adapter(ev.DEFAULT_V46_CKPT, map_location=device)
    for m in (v51_net, a100_net, avg_net, v46_net):
        m.eval()
    models = {"v51": v51_net, "a100": a100_net, "hco_avg": avg_net, "v46": v46_net}

    deals = make_deals_v5(args.seed_base, args.n_deals)
    strengths = np.stack([ev._deal_strengths_4(d) for d in deals], axis=0)

    # Filter all P_MID rotations (partner_tier == "mid" => cells S2, S5, S8)
    pmid_rots: list[dict[str, Any]] = []
    for di, d in enumerate(deals):
        bstr = strengths[di]
        for sh in range(4):
            sstr = np.array([bstr[(s + 4 - sh) % 4] for s in range(4)], dtype=np.float64)
            st_i, st_name = _tier_of(float(sstr[0]))
            pt_i, pt_name = _tier_of(float(sstr[2]))
            if pt_i != 1:
                continue
            cell_id = f"S{st_i * 3 + pt_i + 1}"
            fp = (int(d["fp"]) + sh) % 4
            ms, mo = ev._mult_for_scenario(sstr, "middle_opp_2x4x", 0)
            pmid_rots.append(
                {
                    "deal_idx": di,
                    "seed": int(args.seed_base) + di,
                    "lvl_idx": int(d["lvl_idx"]),
                    "base_fp": int(d["fp"]),
                    "dealt": d["dealt"],
                    "shift": sh,
                    "first_team": "my_team" if (fp % 2 == 0) else "opp_team",
                    "self_os": round(float(sstr[0]), 2),
                    "partner_os": round(float(sstr[2]), 2),
                    "cell_id": cell_id,
                    "s_mult": float(ms),
                    "m_mult": float(mo),
                }
            )
    print(
        f"[S-Pre1] Loaded models & filtered P_MID rotations: {len(pmid_rots)} "
        f"(S2={sum(r['cell_id']=='S2' for r in pmid_rots)}, "
        f"S5={sum(r['cell_id']=='S5' for r in pmid_rots)}, "
        f"S8={sum(r['cell_id']=='S8' for r in pmid_rots)})",
        flush=True,
    )

    all_rows: dict[str, list[dict[str, Any]]] = {"hco_avg": [], "v46": []}
    for partner_key in ("hco_avg", "v46"):
        tp = time.perf_counter()
        for b0 in range(0, len(pmid_rots), int(args.block_rots)):
            blk = pmid_rots[b0 : b0 + int(args.block_rots)]
            rows_blk = run_paired_block(
                cpp,
                blk,
                partner_key,
                models,
                device=device,
                amp_dtype=args.amp_dtype,
                chunk_size=args.chunk_size,
            )
            all_rows[partner_key].extend(rows_blk)
            gc.collect()
        print(
            f"[S-Pre1] partner={partner_key:7s} done ({len(all_rows[partner_key])} rots) "
            f"in {time.perf_counter() - tp:.1f}s",
            flush=True,
        )

    # Save rotations.csv
    combined_rows = all_rows["hco_avg"] + all_rows["v46"]
    csv_path = out_dir / "rotations.csv"
    fieldnames = list(combined_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(combined_rows)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed_base": int(args.seed_base),
        "n_deals": int(args.n_deals),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "weights_sha256": {
            "v51": ev._file_sha256(DEFAULT_V51_CKPT),
            "a100": ev._file_sha256(ev.DEFAULT_A100_CKPT),
            "hco_avg": ev._file_sha256(ev.DEFAULT_HCO_AVG_CKPT),
            "v46": ev._file_sha256(ev.DEFAULT_V46_CKPT),
        },
        "P_MID_all": _build_subset_analysis(all_rows["hco_avg"], all_rows["v46"]),
        "by_cell": {},
    }
    for cid in ("S2", "S5", "S8"):
        ra = [r for r in all_rows["hco_avg"] if r["cell_id"] == cid]
        rv = [r for r in all_rows["v46"] if r["cell_id"] == cid]
        summary["by_cell"][cid] = _build_subset_analysis(ra, rv)

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[S-Pre1] COMPLETE in {summary['elapsed_s']}s -> {out_dir / 'summary.json'}", flush=True)
    for label, blk in [("P_MID", summary["P_MID_all"]), ("S5", summary["by_cell"]["S5"])]:
        print(
            f"  [{label}] Avg dEV={blk['delta_ev_avg_partner']['mean']:+.4f} {blk['delta_ev_avg_partner']['ci95']} | "
            f"V46 dEV={blk['delta_ev_v46_partner']['mean']:+.4f} {blk['delta_ev_v46_partner']['ci95']} | "
            f"DiD={blk['did_v46_minus_avg']['mean']:+.4f} {blk['did_v46_minus_avg']['ci95']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
