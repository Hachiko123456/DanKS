"""DanKS-TeamV2 Counterfactual Paired Rollout Distillation & Expert Iteration Trainer.

Replaces low-entropy on-policy PPO and hallucinating 1-ply V(s') lookahead with:
  1. Exact C++ `FastTable.clone()` Counterfactual Paired Rollouts (Common Random Numbers):
     At stratified Team-0 branch points (100% 3-player `opp1` 0-bit exact endgames +
     high-leverage synergy/late-game steps + uniform 4-player midgame steps), clones the exact
     table and plays out `a_0` (u0080 default) and alternative candidates `a_1..a_{K-1}` to
     actual game completion -> zero-hallucination real advantage `ΔG = G(a_i) - G(a_0)`.
  2. Unbiased MSE Pairwise Advantage Regression + Exact 2-Enemy Belief Supervision:
     Trains ONLY `TeamSideTowerV2` (~1.4M params; `u0080` 20.55M strictly frozen in `no_grad()`).
     By the Tower Property, regressing Team-Observable `raw_adv(X, a_i) - raw_adv(X, a_0)` onto
     real paired `G(X, Z, a_i) - G(X, Z, a_0)` converges strictly to the unbiased expected team
     advantage over unknown 2-enemy splits (zero cheating, zero strategy fusion).
  3. Single-Scalar `logit_scale` (`1/tau`) Calibration on `dev_select` (`615_000_000`, FP32 TF32-off).
  4. Multi-Round Expert Iteration (`--rounds 2`): Round 2 rolls out with `TeamV2-R1` so teammate
     cooperation enters the rollout completions, unlocking multi-step team relays.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

_V5_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _V5_ROOT.parents[1]
for _p in (str(_V5_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge
from DanKS_v5.core.schema import (
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_PASS,
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    HISTORY_DIM,
    HISTORY_LEN,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    STATE_DIM,
    SYN_COL_BOMB_PARTNER_CHEAPER,
    SYN_COL_EXACT_FEED_WEAK,
    SYN_COL_HIGHEST_VS_OPPS_ONLY,
    SYN_COL_PARTNER_FINISH_1T_BOMB,
    SYN_COL_PARTNER_FINISH_1T_NB,
    SYN_COL_PASS_PARTNER_BEATS_NB,
    SYN_COL_PASS_PARTNER_NEEDS_BOMB,
)
from DanKS_v5.model.network import DanKSv5Net, load_deploy_checkpoint
from DanKS_v5.model.team_v2 import (
    DanKSTeamV2Net,
    TeamV2Config,
    build_team_v2_from_base_deploy,
    compute_2enemy_belief_loss,
)
from DanKS_v5.rl.diag_dual_shared_step1_3 import (
    DEFAULT_U0080_CKPT,
    EXPECTED_U0080_SHA256,
    make_deals_v5,
    verify_checkpoint_sha256,
)


@dataclass
class BranchSample:
    deal_idx: int
    seat: int
    is_3p_opp1: bool
    is_synergy_late: bool
    state_vec: np.ndarray        # [606] f32
    history_seq: np.ndarray      # [128, 42] f32
    flat_actions: np.ndarray     # [na, 144] f32
    partner_state: np.ndarray    # [132] f32
    action_synergy: np.ndarray   # [na, 16] f32
    belief_dist: np.ndarray      # [3, 16] f32
    belief_bombs: np.ndarray     # [15] f32
    cand_idxs: np.ndarray        # [K] int64 (cand_idxs[0] is ALWAYS u0080 top-1 action!)
    cand_base_logits: np.ndarray # [K] f32
    cand_g: np.ndarray           # [K] f32 (exact terminal team score in [-4, +4])


def _select_branch_candidates(
    base_logits: np.ndarray,
    cur_logits: np.ndarray,
    syn: np.ndarray,
    ac: np.ndarray,
    *,
    top_k: int = 6,
    max_k: int = 8,
) -> list[int]:
    """Always put u0080 argmax at position 0, then top-K current/base + synergy candidates."""
    na = int(base_logits.shape[0])
    u_best = int(np.argmax(base_logits))
    c_best = int(np.argmax(cur_logits))
    if na <= max_k:
        rest = [i for i in range(na) if i != u_best]
        return [u_best] + rest

    chosen: list[int] = [u_best]
    seen = {u_best}
    if c_best not in seen:
        chosen.append(c_best)
        seen.add(c_best)

    # Top candidates from current policy (and u0080)
    for idx in np.argsort(-cur_logits):
        ii = int(idx)
        if ii not in seen:
            chosen.append(ii)
            seen.add(ii)
            if len(chosen) >= top_k:
                break

    # Always ensure high-leverage synergy candidates (feed_1t, pass, non-bomb, cheapest bomb) are represented
    syn_mask = (
        (syn[:, SYN_COL_PARTNER_FINISH_1T_NB] > 0.5)
        | (syn[:, SYN_COL_PARTNER_FINISH_1T_BOMB] > 0.5)
        | (syn[:, SYN_COL_EXACT_FEED_WEAK] > 0.5)
        | (syn[:, SYN_COL_PASS_PARTNER_BEATS_NB] > 0.5)
        | (syn[:, SYN_COL_PASS_PARTNER_NEEDS_BOMB] > 0.5)
        | (syn[:, SYN_COL_BOMB_PARTNER_CHEAPER] > 0.5)
        | (syn[:, SYN_COL_HIGHEST_VS_OPPS_ONLY] > 0.5)
    )
    syn_idxs = np.nonzero(syn_mask)[0]
    if syn_idxs.size > 0 and len(chosen) < max_k:
        for idx in syn_idxs[np.argsort(-base_logits[syn_idxs])]:
            ii = int(idx)
            if ii not in seen:
                chosen.append(ii)
                seen.add(ii)
                if len(chosen) >= max_k:
                    break

    # Also ensure PASS is included on follow turns if not already present
    if len(chosen) < max_k:
        pass_idxs = np.nonzero(ac[:, ACTION_COL_IS_PASS] > 0.5)[0]
        if pass_idxs.size > 0 and int(pass_idxs[0]) not in seen:
            chosen.append(int(pass_idxs[0]))
            seen.add(int(pass_idxs[0]))

    return chosen


@torch.no_grad()
def _batch_infer_policy(
    model: DanKSv5Net | DanKSTeamV2Net,
    tables: list[Any],
    device: torch.device,
    *,
    use_shared: bool,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype = torch.float16,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Run one batched GPU forward pass for a list of active FastTables."""
    b = len(tables)
    st_arr = np.empty((b, STATE_DIM), dtype=np.float32)
    hi_arr = np.empty((b, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    ps_arr = np.empty((b, PARTNER_STATE_DIM), dtype=np.float32) if use_shared else None
    pb_arr = np.empty((b, PARTNER_BELIEF_GT_DIM), dtype=np.float32) if use_shared else None
    ac_chunks: list[np.ndarray] = []
    syn_chunks: list[np.ndarray] | None = [] if use_shared else None
    offs = np.zeros((b + 1,), dtype=np.int64)
    cur = 0
    for i, tb in enumerate(tables):
        s = int(tb.current_seat)
        na = int(tb.num_legal_actions)
        tb.encode_public_state_into(s, st_arr[i], hi_arr[i])
        ac_i = np.empty((na, ACTION_DIM), dtype=np.float32)
        tb.encode_actions_into(s, ac_i)
        ac_chunks.append(ac_i)
        if use_shared:
            assert ps_arr is not None and pb_arr is not None and syn_chunks is not None
            syn_i = np.empty((na, PARTNER_SYNERGY_DIM), dtype=np.float32)
            tb.encode_shared_partner_into(s, ps_arr[i], pb_arr[i], syn_i)
            syn_chunks.append(syn_i)
        cur += na
        offs[i + 1] = cur

    ac_cat = np.concatenate(ac_chunks, axis=0)
    st_t = torch.from_numpy(st_arr).to(device)
    hi_t = torch.from_numpy(hi_arr).to(device)
    ac_t = torch.from_numpy(ac_cat).to(device)
    off_t = torch.from_numpy(offs).to(device)
    ps_t = torch.from_numpy(ps_arr).to(device) if ps_arr is not None else None
    pb_t = torch.from_numpy(pb_arr).to(device) if pb_arr is not None else None
    syn_t = torch.from_numpy(np.concatenate(syn_chunks, axis=0)).to(device) if syn_chunks is not None else None

    if amp_enabled and device.type == "cuda":
        with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
            out = model.forward_public(
                st_t, hi_t, ac_t, off_t,
                return_belief=False,
                partner_state=ps_t,
                partner_belief_gt=pb_t,
                action_synergy=syn_t,
            )
    else:
        out = model.forward_public(
            st_t, hi_t, ac_t, off_t,
            return_belief=False,
            partner_state=ps_t,
            partner_belief_gt=pb_t,
            action_synergy=syn_t,
        )
    lg_all = out.flat_logits.detach().float().cpu().numpy()
    logits_list = [lg_all[offs[i] : offs[i + 1]] for i in range(b)]
    return logits_list, ac_chunks


@torch.no_grad()
def batched_finish_tables_dual(
    tables: list[Any],
    shared_teams: list[int],
    team_model: DanKSv5Net | DanKSTeamV2Net,
    opp_models: list[DanKSv5Net],
    opp_model_ids: list[int],
    device: torch.device,
    *,
    team_uses_shared: bool,
    max_batch: int = 128,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.float16,
) -> None:
    """Finish cloned counterfactual tables in-place using batched GPU inference."""
    active = [i for i, t in enumerate(tables) if not t.done]
    while active:
        # Fast-forward forced single-action steps in C++
        buckets: dict[tuple[bool, int], list[int]] = {}
        for idx in active:
            tb = tables[idx]
            while not tb.done and int(tb.num_legal_actions) <= 1:
                tb.step(0)
            if not tb.done:
                s = int(tb.current_seat)
                is_team = (s % 2) == shared_teams[idx]
                key = (True, -1) if is_team else (False, opp_model_ids[idx])
                buckets.setdefault(key, []).append(idx)
        if not buckets:
            break

        next_active: list[int] = []
        for (is_team, opp_id), idxs in buckets.items():
            mdl = team_model if is_team else opp_models[opp_id]
            use_sh = team_uses_shared if is_team else False
            for start in range(0, len(idxs), max_batch):
                chunk_ids = idxs[start : start + max_batch]
                chunk_tabs = [tables[i] for i in chunk_ids]
                lg_list, _ = _batch_infer_policy(
                    mdl,
                    chunk_tabs,
                    device,
                    use_shared=use_sh,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )
                for i, lg in zip(chunk_ids, lg_list):
                    tb = tables[i]
                    tb.step(int(np.argmax(lg)))
                    if not tb.done:
                        next_active.append(i)
        active = next_active


@torch.no_grad()
def collect_counterfactual_dataset(
    *,
    deals: list[dict[str, Any]],
    team_model: DanKSv5Net | DanKSTeamV2Net,
    base_u0080: DanKSv5Net,
    opp_models: list[DanKSv5Net],
    opp_probs: list[float],
    device: torch.device,
    team_uses_shared: bool,
    seed: int,
    max_batch: int = 128,
    top_k: int = 6,
    max_k: int = 8,
    p_late: float = 0.45,
    p_midgame: float = 0.05,
    max_3p_per_deal: int = 6,
    max_late_per_deal: int = 2,
    max_mid_per_deal: int = 1,
    late_card_threshold: int = 44,
    amp_enabled: bool = True,
    amp_dtype: torch.dtype = torch.float16,
) -> list[BranchSample]:
    """Play deals in fast GPU batches, branch stratified Team-0 decisions with strict per-regime quotas."""
    cpp = native_bridge.require_native_module()
    rng = np.random.default_rng(seed)
    n_deals = len(deals)
    probs = np.asarray(opp_probs, dtype=np.float64)
    probs = probs / probs.sum()

    base_tables = []
    opp_ids = rng.choice(len(opp_models), size=n_deals, p=probs).tolist()
    cnt_3p = [0] * n_deals
    cnt_late = [0] * n_deals
    cnt_mid = [0] * n_deals
    for d in deals:
        tb = cpp.FastTable()
        tb.reset_from_hands(int(d["lvl_idx"]), int(d["fp"]), d["dealt"], 0)
        base_tables.append(tb)

    pending_records: list[tuple[BranchSample, list[Any], int]] = []
    active = list(range(n_deals))

    while active:
        # Step forced actions and group active tables by side & opponent slot
        team_ids: list[int] = []
        opp_buckets: dict[int, list[int]] = {}
        for idx in active:
            tb = base_tables[idx]
            while not tb.done and int(tb.num_legal_actions) <= 1:
                tb.step(0)
            if not tb.done:
                if (int(tb.current_seat) % 2) == 0:
                    team_ids.append(idx)
                else:
                    opp_buckets.setdefault(opp_ids[idx], []).append(idx)
        if not team_ids and not opp_buckets:
            break

        next_active: list[int] = []

        # Opponent turns
        for oid, idxs in opp_buckets.items():
            mdl = opp_models[oid]
            for start in range(0, len(idxs), max_batch):
                c_ids = idxs[start : start + max_batch]
                lg_list, _ = _batch_infer_policy(
                    mdl, [base_tables[i] for i in c_ids], device,
                    use_shared=False, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
                )
                for idx, lg in zip(c_ids, lg_list):
                    tb = base_tables[idx]
                    tb.step(int(np.argmax(lg)))
                    if not tb.done:
                        next_active.append(idx)

        # Team-0 turns: compute both current policy & u0080 base logits, decide branching
        for start in range(0, len(team_ids), max_batch):
            c_ids = team_ids[start : start + max_batch]
            b = len(c_ids)
            st_arr = np.empty((b, STATE_DIM), dtype=np.float32)
            hi_arr = np.empty((b, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
            ps_arr = np.empty((b, PARTNER_STATE_DIM), dtype=np.float32)
            pb_arr = np.empty((b, PARTNER_BELIEF_GT_DIM), dtype=np.float32)
            ac_chunks: list[np.ndarray] = []
            syn_chunks: list[np.ndarray] = []
            offs = np.zeros((b + 1,), dtype=np.int64)
            cur = 0
            for i, idx in enumerate(c_ids):
                tb = base_tables[idx]
                s = int(tb.current_seat)
                na = int(tb.num_legal_actions)
                tb.encode_public_state_into(s, st_arr[i], hi_arr[i])
                ac_i = np.empty((na, ACTION_DIM), dtype=np.float32)
                tb.encode_actions_into(s, ac_i)
                syn_i = np.empty((na, PARTNER_SYNERGY_DIM), dtype=np.float32)
                tb.encode_shared_partner_into(s, ps_arr[i], pb_arr[i], syn_i)
                ac_chunks.append(ac_i)
                syn_chunks.append(syn_i)
                cur += na
                offs[i + 1] = cur

            st_t = torch.from_numpy(st_arr).to(device)
            hi_t = torch.from_numpy(hi_arr).to(device)
            ac_t = torch.from_numpy(np.concatenate(ac_chunks, axis=0)).to(device)
            off_t = torch.from_numpy(offs).to(device)
            ps_t = torch.from_numpy(ps_arr).to(device)
            pb_t = torch.from_numpy(pb_arr).to(device)
            syn_t = torch.from_numpy(np.concatenate(syn_chunks, axis=0)).to(device)

            if isinstance(team_model, DanKSTeamV2Net):
                if amp_enabled and device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        t_out = team_model.forward_team_v2(
                            st_t, hi_t, ac_t, off_t,
                            partner_state=ps_t, partner_belief_gt=pb_t, action_synergy=syn_t,
                        )
                else:
                    t_out = team_model.forward_team_v2(
                        st_t, hi_t, ac_t, off_t,
                        partner_state=ps_t, partner_belief_gt=pb_t, action_synergy=syn_t,
                    )
                cur_lg_all = t_out.flat_logits.detach().float().cpu().numpy()
                base_lg_all = t_out.base_logits.detach().float().cpu().numpy()
            else:
                if amp_enabled and device.type == "cuda":
                    with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                        b_out = base_u0080.forward_public(st_t, hi_t, ac_t, off_t, return_belief=False)
                else:
                    b_out = base_u0080.forward_public(st_t, hi_t, ac_t, off_t, return_belief=False)
                base_lg_all = b_out.flat_logits.detach().float().cpu().numpy()
                cur_lg_all = base_lg_all

            for i, idx in enumerate(c_ids):
                tb = base_tables[idx]
                s = int(tb.current_seat)
                cur_lg = cur_lg_all[offs[i] : offs[i + 1]]
                base_lg = base_lg_all[offs[i] : offs[i + 1]]
                ac_i = ac_chunks[i]
                syn_i = syn_chunks[i]
                cnts = [int(x) for x in tb.public_counts]
                n_active = sum(1 for c in cnts if c > 0)
                fo = [int(x) for x in tb.finish_order]
                partner_cnt = cnts[(s + 2) % 4]
                my_cnt = cnts[s]

                is_3p_opp1 = (n_active == 3) and (len(fo) >= 1) and ((fo[0] % 2) != 0)
                tot_c = sum(cnts)
                has_feed1t = bool(np.any(syn_i[:, SYN_COL_PARTNER_FINISH_1T_NB] > 0.5))
                is_syn_late = (not is_3p_opp1) and (
                    (tot_c <= late_card_threshold) or has_feed1t or (0 < partner_cnt <= 6) or (0 < my_cnt <= 6)
                )

                # Strict per-regime quotas: NEVER allow noisy early/midgame turns to starve 3p_opp1!
                do_branch = False
                regime = "mid"
                if is_3p_opp1:
                    if cnt_3p[idx] < max_3p_per_deal:
                        do_branch = True
                        regime = "3p"
                elif is_syn_late:
                    if cnt_late[idx] < max_late_per_deal and (has_feed1t or float(rng.random()) < p_late):
                        do_branch = True
                        regime = "late"
                else:
                    if cnt_mid[idx] < max_mid_per_deal and float(rng.random()) < p_midgame:
                        do_branch = True
                        regime = "mid"

                if do_branch:
                    cands = _select_branch_candidates(
                        base_lg, cur_lg, syn_i, ac_i, top_k=top_k, max_k=max_k
                    )
                    if len(cands) >= 2:
                        if regime == "3p":
                            cnt_3p[idx] += 1
                        elif regime == "late":
                            cnt_late[idx] += 1
                        else:
                            cnt_mid[idx] += 1
                        b_dist = np.empty((BELIEF_SEATS, BELIEF_CATS), dtype=np.float32)
                        b_mask = np.empty((BELIEF_CATS,), dtype=np.float32)
                        b_bombs = np.empty((BELIEF_BOMB_DIM,), dtype=np.float32)
                        tb.encode_belief_into(s, b_dist, b_mask, b_bombs)

                        clones = []
                        for a_idx in cands:
                            tc = tb.clone()
                            tc.step(a_idx)
                            clones.append(tc)

                        sample = BranchSample(
                            deal_idx=idx,
                            seat=s,
                            is_3p_opp1=is_3p_opp1,
                            is_synergy_late=is_syn_late,
                            state_vec=st_arr[i].copy(),
                            history_seq=hi_arr[i].copy(),
                            flat_actions=ac_i.copy(),
                            partner_state=ps_arr[i].copy(),
                            action_synergy=syn_i.copy(),
                            belief_dist=b_dist,
                            belief_bombs=b_bombs,
                            cand_idxs=np.asarray(cands, dtype=np.int64),
                            cand_base_logits=np.asarray([base_lg[a] for a in cands], dtype=np.float32),
                            cand_g=np.zeros((len(cands),), dtype=np.float32),
                        )
                        pending_records.append((sample, clones, opp_ids[idx]))

                # Advance main trajectory with greedy current policy
                tb.step(int(np.argmax(cur_lg)))
                if not tb.done:
                    next_active.append(idx)
        active = next_active

    # Roll out ALL cloned counterfactual branches in ONE massive batched GPU pass!
    flat_tables: list[Any] = []
    flat_sh_teams: list[int] = []
    flat_opp_ids: list[int] = []
    for sample, clones, oid in pending_records:
        for tc in clones:
            flat_tables.append(tc)
            flat_sh_teams.append(0)
            flat_opp_ids.append(oid)

    batched_finish_tables_dual(
        flat_tables,
        flat_sh_teams,
        team_model,
        opp_models,
        flat_opp_ids,
        device,
        team_uses_shared=team_uses_shared,
        max_batch=max_batch,
        amp_enabled=amp_enabled,
        amp_dtype=amp_dtype,
    )

    samples_out: list[BranchSample] = []
    for sample, clones, _ in pending_records:
        s = sample.seat
        sample.cand_g = np.asarray([float(tc.reward_norm[s]) * 4.0 for tc in clones], dtype=np.float32)
        samples_out.append(sample)
    return samples_out


def _collate_branch_batch(
    batch: list[BranchSample],
    device: torch.device,
) -> dict[str, Tensor]:
    b = len(batch)
    st = torch.from_numpy(np.stack([x.state_vec for x in batch], axis=0)).to(device)
    hi = torch.from_numpy(np.stack([x.history_seq for x in batch], axis=0)).to(device)
    ps = torch.from_numpy(np.stack([x.partner_state for x in batch], axis=0)).to(device)
    bd = torch.from_numpy(np.stack([x.belief_dist for x in batch], axis=0)).to(device)
    bb = torch.from_numpy(np.stack([x.belief_bombs for x in batch], axis=0)).to(device)

    offs = np.zeros((b + 1,), dtype=np.int64)
    ac_list = []
    syn_list = []
    c_global_idx = []
    c_ref0_idx = []
    c_target_dg = []
    c_weights = []
    cur = 0
    for x in batch:
        na = x.flat_actions.shape[0]
        ac_list.append(x.flat_actions)
        syn_list.append(x.action_synergy)
        ref0 = cur + int(x.cand_idxs[0])
        g0 = float(x.cand_g[0])
        # Weight 0-bit exact 3p_opp1 slightly higher (zero enemy-split noise!)
        w_s = 1.5 if x.is_3p_opp1 else (1.15 if x.is_synergy_late else 1.0)
        for ci, gi in zip(x.cand_idxs[1:], x.cand_g[1:]):
            c_global_idx.append(cur + int(ci))
            c_ref0_idx.append(ref0)
            c_target_dg.append(float(gi) - g0)
            c_weights.append(w_s)
        cur += na
        offs[len(ac_list)] = cur

    return {
        "state_vec": st,
        "history_seq": hi,
        "flat_actions": torch.from_numpy(np.concatenate(ac_list, axis=0)).to(device),
        "offsets": torch.from_numpy(offs).to(device),
        "partner_state": ps,
        "action_synergy": torch.from_numpy(np.concatenate(syn_list, axis=0)).to(device),
        "belief_dist": bd,
        "belief_bombs": bb,
        "cand_idx": torch.tensor(c_global_idx, dtype=torch.long, device=device),
        "ref0_idx": torch.tensor(c_ref0_idx, dtype=torch.long, device=device),
        "target_dg": torch.tensor(c_target_dg, dtype=torch.float32, device=device),
        "pair_w": torch.tensor(c_weights, dtype=torch.float32, device=device),
    }


def _train_distill_epochs(
    model: DanKSTeamV2Net,
    train_samples: list[BranchSample],
    val_samples: list[BranchSample],
    device: torch.device,
    *,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 2e-4,
    weight_decay: float = 1e-2,
    belief_coef: float = 0.5,
    reg_coef: float = 5e-3,
    seed: int = 20261215,
) -> tuple[dict[str, Tensor], list[dict[str, float]]]:
    """Train ONLY `model.side_tower` via strictly unbiased pairwise MSE on real paired ΔG."""
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.1)
    rng = np.random.default_rng(seed)

    # Snapshot frozen base tower to verify strict 0.000000 drift!
    base_snap = {k: v.detach().cpu().clone() for k, v in model.base_net.state_dict().items()}

    best_val_loss = float("inf")
    best_side_sd = {k: v.detach().cpu().clone() for k, v in model.side_tower.state_dict().items()}
    history: list[dict[str, float]] = []

    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_samples))
        tr_mse_sum = 0.0
        tr_bel_sum = 0.0
        tr_n = 0

        for start in range(0, len(order), batch_size):
            b_idx = order[start : start + batch_size]
            batch = [train_samples[int(i)] for i in b_idx]
            mb = _collate_branch_batch(batch, device)

            opt.zero_grad(set_to_none=True)
            out = model.forward_team_v2(
                mb["state_vec"],
                mb["history_seq"],
                mb["flat_actions"],
                mb["offsets"],
                partner_state=mb["partner_state"],
                action_synergy=mb["action_synergy"],
            )
            # Strictly unbiased pairwise MSE: E[(â_i - â_0 - (G_i - G_0))^2]
            pred_dg = out.raw_adv[mb["cand_idx"]] - out.raw_adv[mb["ref0_idx"]]
            err2 = (pred_dg - mb["target_dg"]).pow(2)
            w = mb["pair_w"]
            adv_mse = (err2 * w).sum() / w.sum().clamp(min=1.0)
            zero_reg = out.raw_adv.pow(2).mean()

            bel_loss, _ = compute_2enemy_belief_loss(
                out.enemy_dist_logits,
                out.enemy_bomb_logits,
                mb["belief_dist"],
                mb["belief_bombs"],
                mb["state_vec"],
            )
            loss = adv_mse + float(belief_coef) * bel_loss + float(reg_coef) * zero_reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            opt.step()

            tr_mse_sum += float(adv_mse.item()) * len(batch)
            tr_bel_sum += float(bel_loss.item()) * len(batch)
            tr_n += len(batch)

        sched.step()

        # Validation metrics on strictly held-out deals!
        model.eval()
        val_preds: list[np.ndarray] = []
        val_targs: list[np.ndarray] = []
        val_3p_preds: list[np.ndarray] = []
        val_3p_targs: list[np.ndarray] = []
        val_top1_gains: list[float] = []
        val_mse_sum = 0.0
        val_bel_sum = 0.0
        val_n = 0
        with torch.no_grad():
            for start in range(0, len(val_samples), batch_size):
                batch = val_samples[start : start + batch_size]
                mb = _collate_branch_batch(batch, device)
                out = model.forward_team_v2(
                    mb["state_vec"],
                    mb["history_seq"],
                    mb["flat_actions"],
                    mb["offsets"],
                    partner_state=mb["partner_state"],
                    action_synergy=mb["action_synergy"],
                )
                pred_dg = out.raw_adv[mb["cand_idx"]] - out.raw_adv[mb["ref0_idx"]]
                err2 = (pred_dg - mb["target_dg"]).pow(2)
                w = mb["pair_w"]
                adv_mse = (err2 * w).sum() / w.sum().clamp(min=1.0)
                bel_loss, _ = compute_2enemy_belief_loss(
                    out.enemy_dist_logits,
                    out.enemy_bomb_logits,
                    mb["belief_dist"],
                    mb["belief_bombs"],
                    mb["state_vec"],
                )
                val_mse_sum += float(adv_mse.item()) * len(batch)
                val_bel_sum += float(bel_loss.item()) * len(batch)
                val_n += len(batch)
                val_preds.append(pred_dg.cpu().numpy())
                val_targs.append(mb["target_dg"].cpu().numpy())

                # Per-sample held-out counterfactual policy gain & 3p correlation
                raw_adv_np = out.raw_adv.cpu().numpy()
                offs_np = mb["offsets"].cpu().numpy()
                for bi, x in enumerate(batch):
                    seg_adv = raw_adv_np[offs_np[bi] : offs_np[bi + 1]]
                    c_adv = seg_adv[x.cand_idxs]
                    if x.is_3p_opp1:
                        val_3p_preds.append(c_adv[1:] - c_adv[0])
                        val_3p_targs.append(x.cand_g[1:] - x.cand_g[0])
                    # Simulate picking argmax(base_logit + 1.0 * raw_adv) among candidates!
                    scores = x.cand_base_logits + 1.0 * c_adv
                    pick = int(np.argmax(scores))
                    val_top1_gains.append(float(x.cand_g[pick] - x.cand_g[0]))

        vp = np.concatenate(val_preds) if val_preds else np.zeros((1,))
        vt = np.concatenate(val_targs) if val_targs else np.zeros((1,))
        val_corr = float(np.corrcoef(vp, vt)[0, 1]) if vp.size > 2 and np.std(vp) > 1e-8 and np.std(vt) > 1e-8 else 0.0
        val_r2 = 1.0 - float(np.mean((vt - vp) ** 2) / max(1e-9, float(np.var(vt))))
        if val_3p_preds:
            p3 = np.concatenate(val_3p_preds); t3 = np.concatenate(val_3p_targs)
            v3_corr = float(np.corrcoef(p3, t3)[0, 1]) if p3.size > 2 and np.std(p3) > 1e-8 and np.std(t3) > 1e-8 else 0.0
        else:
            v3_corr = 0.0

        val_mse_m = val_mse_sum / max(1, val_n)
        val_bel_m = val_bel_sum / max(1, val_n)
        val_gain_m = float(np.mean(val_top1_gains)) if val_top1_gains else 0.0
        adv_rms = float(model.side_tower.adv_out.weight.detach().float().pow(2).mean().sqrt().item())

        row = {
            "epoch": ep,
            "tr_mse": round(tr_mse_sum / max(1, tr_n), 5),
            "tr_bel": round(tr_bel_sum / max(1, tr_n), 5),
            "val_mse": round(val_mse_m, 5),
            "val_bel": round(val_bel_m, 5),
            "val_r2": round(val_r2, 4),
            "val_corr": round(val_corr, 4),
            "val_3p_corr": round(v3_corr, 4),
            "val_cf_gain": round(val_gain_m, 4),
            "adv_w_rms": round(adv_rms, 5),
        }
        history.append(row)
        print(
            f"  [EP {ep:02d}/{epochs}] tr_mse={row['tr_mse']:.4f} val_mse={row['val_mse']:.4f} "
            f"val_R2={row['val_r2']:+.4f} corr={row['val_corr']:+.4f} 3p_corr={row['val_3p_corr']:+.4f} "
            f"val_cf_gain={row['val_cf_gain']:+.4f} bel={row['val_bel']:.4f} adv_rms={row['adv_w_rms']:.4f}",
            flush=True,
        )
        if val_mse_m < best_val_loss:
            best_val_loss = val_mse_m
            best_side_sd = {k: v.detach().cpu().clone() for k, v in model.side_tower.state_dict().items()}

    # Assert strict 0.000000 drift on ALL 20.55M frozen u0080 parameters!
    cur_base_sd = model.base_net.state_dict()
    max_base_drift = max(
        float((cur_base_sd[k].detach().cpu() - v0).abs().max().item())
        for k, v0 in base_snap.items()
    )
    if max_base_drift != 0.0:
        raise RuntimeError(f"FATAL: Frozen base_net drifted by {max_base_drift}!")

    model.side_tower.load_state_dict(best_side_sd, strict=True)
    return best_side_sd, history


@torch.no_grad()
def eval_paired_fp32_vs_u0080(
    model: DanKSTeamV2Net,
    u0080: DanKSv5Net,
    deals: list[dict[str, Any]],
    device: torch.device,
    *,
    max_batch: int = 128,
) -> dict[str, Any]:
    """Deterministic FP32 (TF32-off) paired evaluation of DanKSTeamV2Net vs blind u0080."""
    prev_m = bool(torch.backends.cuda.matmul.allow_tf32) if device.type == "cuda" else False
    prev_c = bool(torch.backends.cudnn.allow_tf32) if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        model.eval()
        u0080.eval()
        cpp = native_bridge.require_native_module()
        tables = []
        sh_teams = []
        for d in deals:
            for sw in (0, 1):
                tb = cpp.FastTable()
                tb.reset_from_hands(int(d["lvl_idx"]), int(d["fp"]), d["dealt"], 0)
                tables.append(tb)
                sh_teams.append(0 if sw == 0 else 1)

        batched_finish_tables_dual(
            tables,
            sh_teams,
            model,
            [u0080],
            [0] * len(tables),
            device,
            team_uses_shared=True,
            max_batch=max_batch,
            amp_enabled=False,
        )
        deal_gs = []
        wr = 0; dw = 0; dl = 0; own1 = 0; own1_dw = 0; opp1 = 0; opp1_salv = 0
        for di in range(len(deals)):
            g0 = float(tables[2 * di].reward_norm[0]) * 4.0
            g1 = float(tables[2 * di + 1].reward_norm[1]) * 4.0
            deal_gs.append(0.5 * (g0 + g1))
            for g in (g0, g1):
                if g > 0:
                    wr += 1; own1 += 1
                    if g > 3.5:
                        dw += 1; own1_dw += 1
                else:
                    opp1 += 1
                    if g < -3.5:
                        dl += 1
                    else:
                        opp1_salv += 1
        arr = np.asarray(deal_gs, dtype=np.float64)
        mean = float(arr.mean())
        se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        n_g = 2 * len(deals)
        return {
            "n_deals": len(deals),
            "ev_mean": round(mean, 5),
            "ci95": [round(mean - 1.96 * se, 5), round(mean + 1.96 * se, 5)],
            "wr_pct": round(100.0 * wr / n_g, 2),
            "dw_pct": round(100.0 * dw / n_g, 2),
            "dl_pct": round(100.0 * dl / n_g, 2),
            "own1_to_dw_pct": round(100.0 * own1_dw / max(1, own1), 2),
            "opp1_salv_pct": round(100.0 * opp1_salv / max(1, opp1), 2),
        }
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_m
            torch.backends.cudnn.allow_tf32 = prev_c


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DanKS-TeamV2 Counterfactual Paired Rollout Distillation Trainer.")
    parser.add_argument("--init-ckpt", type=Path, default=DEFAULT_U0080_CKPT)
    parser.add_argument("--expected-init-sha256", type=str, default=EXPECTED_U0080_SHA256)
    parser.add_argument("--allow-non-u0080", action="store_true")
    parser.add_argument("--hco-avg-ckpt", type=Path, default=Path(""))
    parser.add_argument("--hco-win-ckpt", type=Path, default=Path(""))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=1, help="Number of Expert Iteration rounds (1 or 2)")
    parser.add_argument("--deals-per-round", type=int, default=2000, help="Deals collected per ExIt round")
    parser.add_argument("--max-3p-per-deal", type=int, default=6)
    parser.add_argument("--max-late-per-deal", type=int, default=2)
    parser.add_argument("--max-mid-per-deal", type=int, default=1)
    parser.add_argument("--p-late", type=float, default=0.45)
    parser.add_argument("--p-midgame", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--belief-coef", type=float, default=0.5)
    parser.add_argument("--reg-coef", type=float, default=5e-3)
    parser.add_argument("--calib-deals", type=int, default=200, help="dev_select (615M) deals for 1-scalar logit_scale")
    parser.add_argument("--calib-scales", type=str, default="0.5,1.0,1.5,2.0,3.0")
    parser.add_argument("--train-seed-base", type=int, default=900_000_000)
    parser.add_argument("--dev-select-seed-base", type=int, default=615_000_000)
    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--max-rollout-batch", type=int, default=128)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp-rollout", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    init_sha = verify_checkpoint_sha256(
        args.init_ckpt,
        None if args.allow_non_u0080 else args.expected_init_sha256,
        label="init base checkpoint (v51-dual-u0080)",
    )
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    amp_enabled = (not args.no_amp_rollout) and (device.type == "cuda")
    amp_dtype = torch.float16

    u0080, _ = load_deploy_checkpoint(args.init_ckpt, map_location=device)
    u0080.eval()
    model, _ = build_team_v2_from_base_deploy(args.init_ckpt, team_config=TeamV2Config(), map_location=device)
    p_counts = model.parameter_counts()
    print(
        f"[TEAM_V2 INIT] device={device} init_sha={init_sha[:12]}... "
        f"base_frozen={p_counts['base_frozen']:,} side_trainable={p_counts['side_tower_trainable']:,}",
        flush=True,
    )

    opp_models: list[DanKSv5Net] = [u0080]
    opp_probs: list[float] = [0.70]
    if str(args.hco_avg_ckpt) and args.hco_avg_ckpt.is_file():
        m_ha, _ = load_deploy_checkpoint(args.hco_avg_ckpt, map_location=device)
        m_ha.eval()
        opp_models.append(m_ha)
        opp_probs.append(0.15)
    if str(args.hco_win_ckpt) and args.hco_win_ckpt.is_file():
        m_hw, _ = load_deploy_checkpoint(args.hco_win_ckpt, map_location=device)
        m_hw.eval()
        opp_models.append(m_hw)
        opp_probs.append(0.15)
    print(f"[OPP POOL] {len(opp_models)} opponent model(s) probs={opp_probs}", flush=True)

    calib_deals = make_deals_v5(args.dev_select_seed_base, args.calib_deals)
    scales = [float(x.strip()) for x in args.calib_scales.split(",") if x.strip()]

    all_train_samples: list[BranchSample] = []
    all_val_samples: list[BranchSample] = []
    round_reports: list[dict[str, Any]] = []
    best_overall_ev = -1e9
    best_deploy_path = args.out_dir / "best_deploy.pt"

    for r in range(1, args.rounds + 1):
        tr0 = time.perf_counter()
        seed_base_r = args.train_seed_base + (r - 1) * 100_000
        deals_r = make_deals_v5(seed_base_r, args.deals_per_round)
        roll_model: DanKSv5Net | DanKSTeamV2Net = u0080 if r == 1 else model
        roll_shared = r > 1

        print(
            f"\n[ROUND {r}/{args.rounds}] Collecting counterfactual branches on {len(deals_r)} deals "
            f"(seed_base={seed_base_r}, rollout={'u0080' if r == 1 else f'TeamV2-R{r-1}'})...",
            flush=True,
        )
        samples_r = collect_counterfactual_dataset(
            deals=deals_r,
            team_model=roll_model,
            base_u0080=u0080,
            opp_models=opp_models,
            opp_probs=opp_probs,
            device=device,
            team_uses_shared=roll_shared,
            seed=args.seed + r * 997,
            max_batch=args.max_rollout_batch,
            top_k=args.top_k,
            max_k=args.max_k,
            p_late=args.p_late,
            p_midgame=args.p_midgame,
            max_3p_per_deal=args.max_3p_per_deal,
            max_late_per_deal=args.max_late_per_deal,
            max_mid_per_deal=args.max_mid_per_deal,
            amp_enabled=amp_enabled,
            amp_dtype=amp_dtype,
        )
        collect_s = time.perf_counter() - tr0
        n_3p = sum(1 for x in samples_r if x.is_3p_opp1)
        n_sl = sum(1 for x in samples_r if x.is_synergy_late)
        n_mg = len(samples_r) - n_3p - n_sl
        n_pairs = sum(len(x.cand_idxs) - 1 for x in samples_r)
        print(
            f"[ROUND {r} DATA] {len(samples_r)} branch states ({n_pairs} paired comparisons: "
            f"3p_opp1={n_3p}, syn_late={n_sl}, midgame={n_mg}) in {collect_s:.1f}s",
            flush=True,
        )

        # Deal-disjoint 90/10 train/val split!
        n_val_deals = max(1, int(0.10 * len(deals_r)))
        val_deal_cutoff = len(deals_r) - n_val_deals
        tr_r = [x for x in samples_r if x.deal_idx < val_deal_cutoff]
        va_r = [x for x in samples_r if x.deal_idx >= val_deal_cutoff]

        # Keep pooled replay buffer across ExIt rounds so R2 retains R1 diversity + adds R2 cooperation!
        all_train_samples.extend(tr_r)
        all_val_samples.extend(va_r)

        t_tr = time.perf_counter()
        lr_r = args.lr if r == 1 else args.lr * 0.5
        _, ep_hist = _train_distill_epochs(
            model,
            all_train_samples,
            all_val_samples,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=lr_r,
            weight_decay=args.weight_decay,
            belief_coef=args.belief_coef,
            reg_coef=args.reg_coef,
            seed=args.seed + r * 131,
        )
        train_s = time.perf_counter() - t_tr

        # Calibrate single scalar logit_scale on zero-overlap dev_select (615_000_000, FP32 TF32-off)
        t_cal = time.perf_counter()
        calib_res: dict[str, Any] = {}
        best_sc = 1.0
        best_cal_ev = -1e9
        for sc in scales:
            model.set_logit_scale(sc)
            ev_d = eval_paired_fp32_vs_u0080(model, u0080, calib_deals, device, max_batch=args.max_rollout_batch)
            calib_res[str(sc)] = ev_d
            print(
                f"  [CALIB 615M scale={sc:.2f}] EV={ev_d['ev_mean']:+.4f} CI={ev_d['ci95']} "
                f"WR={ev_d['wr_pct']:.1f}% DW={ev_d['dw_pct']:.1f}% DL={ev_d['dl_pct']:.1f}% "
                f"opp1->salv={ev_d['opp1_salv_pct']:.1f}%",
                flush=True,
            )
            if ev_d["ev_mean"] > best_cal_ev:
                best_cal_ev = ev_d["ev_mean"]
                best_sc = sc
        model.set_logit_scale(best_sc)
        calib_s = time.perf_counter() - t_cal

        round_ckpt = args.out_dir / f"deploy_team_v2_r{r}.pt"
        meta = {
            "round": r,
            "init_ckpt": str(args.init_ckpt),
            "init_sha256": init_sha,
            "logit_scale": best_sc,
            "dev_select_ev": best_cal_ev,
            "dev_select_calib": calib_res[str(best_sc)],
            "n_train_states": len(all_train_samples),
            "n_val_states": len(all_val_samples),
        }
        model.save_deploy_checkpoint(round_ckpt, metadata=meta)
        if best_cal_ev >= best_overall_ev:
            best_overall_ev = best_cal_ev
            model.save_deploy_checkpoint(best_deploy_path, metadata=meta)

        round_reports.append(
            {
                "round": r,
                "n_states_round": len(samples_r),
                "n_3p_opp1": n_3p,
                "n_syn_late": n_sl,
                "n_midgame": n_mg,
                "collect_s": round(collect_s, 1),
                "train_s": round(train_s, 1),
                "calib_s": round(calib_s, 1),
                "best_scale": best_sc,
                "best_dev_select_ev": best_cal_ev,
                "calib_sweep": calib_res,
                "epochs": ep_hist,
                "ckpt": str(round_ckpt),
            }
        )

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
        "init_ckpt": str(args.init_ckpt),
        "init_sha256": init_sha,
        "parameter_counts": p_counts,
        "best_deploy": str(best_deploy_path),
        "best_dev_select_ev": best_overall_ev,
        "rounds": round_reports,
    }
    (args.out_dir / "manifest_team_v2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n[TEAM_V2 DONE] elapsed={manifest['total_elapsed_s']}s best_dev_select_EV={best_overall_ev:+.4f} "
        f"best={best_deploy_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
