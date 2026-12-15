"""Stage 1 - Exp 1.4: Post-Opponent-First-Out 3-Player Anti-Double-Loss Endgame Audit & Branching Test.

Plugs the exact gap not covered by 620M (which only tested early/mid bomb reduction) and
2-player exact endgame search (which can only change 1-4<->1-3 or 2-4<->2-3, never -4 DL):
  - Triggers ONLY AFTER one opponent has already finished 1st (rank1_seat in {1, 3}),
    leaving 3 active players (Hero, Partner, Remaining Opponent) fighting for 2nd place (-1/-2 vs -4 DL).
  - Part 4A: Full behavioral anatomy of V5.1 u0080 (and A100 reference) inside opp1_finished states.
  - Part 4B: Exact First-Divergence Branching CRN on 610M (N=1,000 deals x 4 rots x 2 partners
    {hco_avg, v46} = 8,000 games/arm across 6 arms = 48,000 effective games) testing purely
    public-information post-opp1 anti-DL interventions:
      * baseline          : Frozen V5.1 u0080 (0 overrides)
      * arm1_bomb_opp_le8 : opp1_finished + rem_opp controls + rem_opp_rem<=8 + top1==PASS + legal bomb -> best_bomb
      * arm2_bomb_gap2    : opp1_finished + rem_opp controls + top1==PASS + legal bomb + (logit_PASS - logit_bomb < 2.0) -> best_bomb
      * arm3_protect_p    : opp1_finished + partner controls + partner_rem<=6 + partner_rem<my_rem + non-finishing override -> PASS
      * arm4_active_nb    : opp1_finished + rem_opp controls + top1==PASS + legal non-bomb beat + (logit_PASS - logit_nb < 1.5) -> best_nonbomb
      * arm5_combined     : arm1 OR arm3 OR arm4

Strictly read-only on versions/v5/, weights, 615M, 630M, and sealed 700M.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gc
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
_AUDIT_DIR = _REPO_ROOT / "reports/guance_v51_middle_independent_20261214/solo_pretrain_audit"
_V5_ROOT = _REPO_ROOT / "versions/v5"
_V4_ROOT = _REPO_ROOT / "versions/v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT), str(_AUDIT_DIR)):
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
from DanKS_v5.rl.pareto_gate import _iter_token_bounded_chunks, make_deals_v5  # noqa: E402
import run_spre2_headroom_temp_ruin as sp2  # noqa: E402

DEFAULT_V51_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
BOMB_SET = {KIND_BOMB_IDX, KIND_STRAIGHT_FLUSH_IDX, KIND_FOUR_KINGS_IDX}
ARMS = ("baseline", "arm1_bomb_opp_le8", "arm2_bomb_gap2", "arm3_protect_p", "arm4_active_nb", "arm5_combined")
BRANCH_ARMS = tuple(a for a in ARMS if a != "baseline")
MIDDLE_FEE = 0.15
MIDDLE_CAP_B = 17.5


def _opp1_context(t: Any) -> tuple[bool, int]:
    """Return (is_3p_post_opp1, rem_opp_rem) purely from public card counts."""
    pub = t.public_counts
    # Exactly one opponent has 0 cards, hero & partner & other opponent all have >0 cards
    c0, c1, c2, c3 = int(pub[0]), int(pub[1]), int(pub[2]), int(pub[3])
    if c0 <= 0 or c2 <= 0:
        return False, -1
    if c1 == 0 and c3 > 0:
        return True, c3
    if c3 == 0 and c1 > 0:
        return True, c1
    return False, -1


def decide_3p_anti_dl_override(
    arm: str,
    *,
    is_3p_opp1: bool,
    is_free_lead: bool,
    ctrl_rel: int,
    my_rem: int,
    partner_rem: int,
    rem_opp_rem: int,
    kinds: np.ndarray,
    card_counts: np.ndarray,
    logits: np.ndarray,
    top1_idx: int,
) -> int | None:
    """Strictly public-information post-opp1 3-player override."""
    if arm == "baseline" or (not is_3p_opp1) or is_free_lead:
        return None
    top1_k = int(kinds[top1_idx])
    top1_cc = int(card_counts[top1_idx])
    if top1_k != KIND_PASS_IDX and top1_cc >= my_rem:
        return None  # Never override a finishing move!

    pass_idxs = np.flatnonzero(kinds == KIND_PASS_IDX)
    pass_idx = int(pass_idxs[0]) if len(pass_idxs) > 0 else -1
    bomb_idxs = np.flatnonzero(
        (kinds == KIND_BOMB_IDX) | (kinds == KIND_STRAIGHT_FLUSH_IDX) | (kinds == KIND_FOUR_KINGS_IDX)
    )
    nb_idxs = np.flatnonzero(
        (kinds != KIND_PASS_IDX)
        & (kinds != KIND_BOMB_IDX)
        & (kinds != KIND_STRAIGHT_FLUSH_IDX)
        & (kinds != KIND_FOUR_KINGS_IDX)
    )
    best_bomb = int(bomb_idxs[int(np.argmax(logits[bomb_idxs]))]) if len(bomb_idxs) > 0 else -1
    best_nb = int(nb_idxs[int(np.argmax(logits[nb_idxs]))]) if len(nb_idxs) > 0 else -1

    pr = np.exp(logits - float(logits.max()))
    top1_p = float(pr[top1_idx] / float(pr.sum()))

    def _hit_arm1() -> int | None:
        if ctrl_rel in (1, 3) and rem_opp_rem <= 8 and top1_k == KIND_PASS_IDX and best_bomb >= 0 and top1_p < 0.98:
            return best_bomb
        return None

    def _hit_arm2() -> int | None:
        if ctrl_rel in (1, 3) and top1_k == KIND_PASS_IDX and best_bomb >= 0:
            if float(logits[top1_idx] - logits[best_bomb]) < 2.0:
                return best_bomb
        return None

    def _hit_arm3() -> int | None:
        if ctrl_rel == 2 and partner_rem <= 6 and partner_rem < my_rem and top1_k != KIND_PASS_IDX and pass_idx >= 0:
            return pass_idx
        return None

    def _hit_arm4() -> int | None:
        if ctrl_rel in (1, 3) and top1_k == KIND_PASS_IDX and best_nb >= 0:
            if float(logits[top1_idx] - logits[best_nb]) < 1.5:
                return best_nb
        return None

    if arm == "arm1_bomb_opp_le8":
        return _hit_arm1()
    if arm == "arm2_bomb_gap2":
        return _hit_arm2()
    if arm == "arm3_protect_p":
        return _hit_arm3()
    if arm == "arm4_active_nb":
        return _hit_arm4()
    if arm == "arm5_combined":
        for fn in (_hit_arm1, _hit_arm3, _hit_arm4):
            hit = fn()
            if hit is not None:
                return hit
        return None
    raise ValueError(f"Unknown arm: {arm!r}")


def _run_3p_tables(
    tables: list[Any],
    hero_key: str,
    partner_key: str,
    arm: str,
    branch_arms: tuple[str, ...],
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str,
    chunk_size: int = 128,
) -> tuple[list[int], list[int], dict[str, list[dict[str, Any]]], Counter]:
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    n = len(tables)
    ov_cnt = [0] * n
    already_branched: dict[str, set[int]] = {a: set() for a in branch_arms}
    spawned: dict[str, list[dict[str, Any]]] = {a: [] for a in branch_arms}
    diag = Counter()

    pol = [hero_key, "v46", partner_key, "v46"]
    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    active = [i for i, t in enumerate(tables) if not t.done]

    while active:
        by_model: dict[str, list[int]] = {}
        next_active: list[int] = []
        for idx in active:
            t = tables[idx]
            while (not t.done) and int(t.num_legal_actions) == 1:
                t.step(0)
            if not t.done:
                by_model.setdefault(pol[int(t.current_seat)], []).append(idx)
                next_active.append(idx)
        if not next_active:
            break

        for m_key, idxs in by_model.items():
            net = models[m_key]
            for chunk_ids in _iter_token_bounded_chunks(
                tables, idxs, chunk_size=max_c, max_action_tokens=16384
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
                    s = int(t.current_seat)
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    lg_m = lg_all[a0:a1]
                    chosen = int(np.argmax(lg_m))

                    if s == 0:
                        is_3p, rem_opp_rem = _opp1_context(t)
                        if is_3p:
                            am_i = am_buf[a0:a1]
                            kinds = np.argmax(am_i[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11], axis=1)
                            ccs = np.rint(am_i[:, ACTION_COL_CARD_COUNT] * 8.0).astype(np.int32)
                            is_fl = bool(t.is_free_lead)
                            gpos = int(t.trick_greater_pos)
                            ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - 0) % 4)
                            my_rem = int(t.public_counts[0])
                            p_rem = int(t.public_counts[2])

                            # Baseline diagnostic counters
                            if arm == "baseline":
                                diag["3p_hero_turns"] += 1
                                top1_k = int(kinds[chosen])
                                has_b = bool(np.any((kinds == KIND_BOMB_IDX) | (kinds == KIND_STRAIGHT_FLUSH_IDX) | (kinds == KIND_FOUR_KINGS_IDX)))
                                has_nb = bool(np.any((kinds != KIND_PASS_IDX) & (kinds != KIND_BOMB_IDX) & (kinds != KIND_STRAIGHT_FLUSH_IDX) & (kinds != KIND_FOUR_KINGS_IDX)))
                                if (not is_fl) and ctrl_rel in (1, 3):
                                    diag["opp_ctrl_turns"] += 1
                                    if top1_k == KIND_PASS_IDX:
                                        diag["opp_ctrl_pass"] += 1
                                    if has_b:
                                        diag["opp_ctrl_has_bomb"] += 1
                                        if top1_k == KIND_PASS_IDX:
                                            diag["opp_ctrl_has_bomb_pass"] += 1
                                    if rem_opp_rem <= 8 and has_b:
                                        diag["opp_le8_has_bomb"] += 1
                                        if top1_k == KIND_PASS_IDX:
                                            diag["opp_le8_has_bomb_pass"] += 1
                                    if has_nb:
                                        diag["opp_ctrl_has_nb"] += 1
                                        if top1_k == KIND_PASS_IDX:
                                            diag["opp_ctrl_has_nb_pass"] += 1
                                elif (not is_fl) and ctrl_rel == 2:
                                    diag["p_ctrl_turns"] += 1
                                    if top1_k != KIND_PASS_IDX:
                                        diag["p_ctrl_override"] += 1
                                    if p_rem <= 6 and p_rem < my_rem:
                                        diag["p_low_ctrl_turns"] += 1
                                        if top1_k != KIND_PASS_IDX and int(ccs[chosen]) < my_rem:
                                            diag["p_low_ctrl_override"] += 1

                            if branch_arms:
                                for b_arm in branch_arms:
                                    if tid in already_branched[b_arm]:
                                        continue
                                    ov_idx = decide_3p_anti_dl_override(
                                        b_arm,
                                        is_3p_opp1=True,
                                        is_free_lead=is_fl,
                                        ctrl_rel=ctrl_rel,
                                        my_rem=my_rem,
                                        partner_rem=p_rem,
                                        rem_opp_rem=rem_opp_rem,
                                        kinds=kinds,
                                        card_counts=ccs,
                                        logits=lg_m,
                                        top1_idx=chosen,
                                    )
                                    if ov_idx is not None and ov_idx != chosen:
                                        already_branched[b_arm].add(tid)
                                        bt = t.clone()
                                        bt.step(ov_idx)
                                        spawned[b_arm].append({"tid": tid, "table": bt})
                            else:
                                ov_idx = decide_3p_anti_dl_override(
                                    arm,
                                    is_3p_opp1=True,
                                    is_free_lead=is_fl,
                                    ctrl_rel=ctrl_rel,
                                    my_rem=my_rem,
                                    partner_rem=p_rem,
                                    rem_opp_rem=rem_opp_rem,
                                    kinds=kinds,
                                    card_counts=ccs,
                                    logits=lg_m,
                                    top1_idx=chosen,
                                )
                                if ov_idx is not None and ov_idx != chosen:
                                    chosen = ov_idx
                                    ov_cnt[tid] += 1
                    t.step(chosen)

        active = [i for i in next_active if not tables[i].done]

    g_out = []
    for t in tables:
        assert bool(t.done)
        g_out.append(int(round(float(t.bean_mult[0]))))
    return g_out, ov_cnt, spawned, diag


def _eval_partner_3p(
    cpp: Any,
    hero_key: str,
    partner_key: str,
    deals: list[dict[str, Any]],
    strengths: np.ndarray,
    models: dict[str, Any],
    *,
    run_branches: bool,
    device: torch.device,
    amp_dtype: str,
    chunk_size: int = 128,
    block_deals: int = 250,
) -> dict[str, Any]:
    n_deals = len(deals)
    arms_use = ARMS if run_branches else ("baseline",)
    g_mats = {a: np.empty((n_deals, 4), dtype=np.float64) for a in arms_use}
    ov_mats = {a: np.zeros((n_deals, 4), dtype=np.int32) for a in arms_use}
    diag_total = Counter()

    for b0 in range(0, n_deals, int(block_deals)):
        b1 = min(n_deals, b0 + int(block_deals))
        base_tables = []
        meta_idx = []
        for di in range(b0, b1):
            d = deals[di]
            for sh in range(4):
                t = cpp.FastTable(512)
                t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], sh)
                base_tables.append(t)
                meta_idx.append((di, sh))

        g_base, _, spawned, diag_blk = _run_3p_tables(
            base_tables, hero_key, partner_key, "baseline",
            BRANCH_ARMS if run_branches else (),
            models, device=device, amp_dtype=amp_dtype, chunk_size=chunk_size,
        )
        diag_total.update(diag_blk)
        for tid, (di, sh) in enumerate(meta_idx):
            g_mats["baseline"][di, sh] = g_base[tid]
            for a in (BRANCH_ARMS if run_branches else ()):
                g_mats[a][di, sh] = g_base[tid]

        if run_branches:
            for a in BRANCH_ARMS:
                items = spawned[a]
                if not items:
                    continue
                btabs = [it["table"] for it in items]
                ga, ova, _, _ = _run_3p_tables(
                    btabs, hero_key, partner_key, a, (), models,
                    device=device, amp_dtype=amp_dtype, chunk_size=chunk_size,
                )
                for k_i, it in enumerate(items):
                    di, sh = meta_idx[it["tid"]]
                    g_mats[a][di, sh] = ga[k_i]
                    ov_mats[a][di, sh] = 1 + ova[k_i]
        del base_tables, spawned
        gc.collect()

    # Build paired report
    base_g = g_mats["baseline"]
    base_sm, base_ra = sp2._compute_econ_summary(base_g, strengths, (0, 1, 2, 3), (0,))
    opp1_mask = base_g < 0  # Exactly games where opponent took 1st place!
    out: dict[str, Any] = {
        "n_deals": n_deals,
        "n_games": n_deals * 4,
        "opp1_games_baseline": int(opp1_mask.sum()),
        "baseline": base_sm,
        "baseline_3p_diagnostics": dict(diag_total),
        "arms": {},
    }
    if run_branches:
        base_dl_deal = (base_g == -4.0).mean(axis=1) * 100.0
        base_cap_deal = base_ra["flat_mid_cap"].reshape(n_deals, 4).mean(axis=1)
        base_unc_deal = base_ra["flat_mid_unc"].reshape(n_deals, 4).mean(axis=1)

        for a in BRANCH_ARMS:
            ag = g_mats[a]
            asm, ara = sp2._compute_econ_summary(ag, strengths, (0, 1, 2, 3), (0,))
            ovm = ov_mats[a]
            trig_mask = ovm > 0
            # Verify exact zero-override parity
            zero_diff_bad = int(np.sum((~trig_mask) & (ag != base_g)))
            assert zero_diff_bad == 0, f"Zero-override parity broken on {a}!"

            d_ev_deal = (ag - base_g).mean(axis=1)
            d_dl_deal = ((ag == -4.0).mean(axis=1) * 100.0) - base_dl_deal
            d_cap_deal = ara["flat_mid_cap"].reshape(n_deals, 4).mean(axis=1) - base_cap_deal
            d_unc_deal = ara["flat_mid_unc"].reshape(n_deals, 4).mean(axis=1) - base_unc_deal

            # Triggered-only deal-clustered CI
            t_dids, t_dgs = [], []
            for di in range(n_deals):
                for sh in range(4):
                    if trig_mask[di, sh]:
                        t_dids.append(di)
                        t_dgs.append(float(ag[di, sh] - base_g[di, sh]))
            # Deal-clustered mean over triggered games
            by_d = defaultdict(list)
            for d_i, v in zip(t_dids, t_dgs):
                by_d[d_i].append(v)
            if by_d:
                sums = np.array([sum(vs) for vs in by_d.values()], dtype=np.float64)
                cnts = np.array([len(vs) for vs in by_d.values()], dtype=np.float64)
                k = len(sums)
                n_obs = int(cnts.sum())
                mu_t = float(sums.sum() / n_obs)
                m_bar = n_obs / float(k)
                resid = sums - mu_t * cnts
                se_t = math.sqrt(max(0.0, float(np.sum(resid * resid)) / (k * (k - 1) * m_bar * m_bar))) if k > 1 else 0.0
                trig_ci = {"n_obs": n_obs, "n_deals": k, "mean": round(mu_t, 5), "se": round(se_t, 5), "ci95": [round(mu_t - 1.96 * se_t, 5), round(mu_t + 1.96 * se_t, 5)]}
            else:
                trig_ci = {"n_obs": 0, "n_deals": 0, "mean": 0.0, "se": 0.0, "ci95": [0.0, 0.0]}

            # DL saved vs DL newly caused
            dl_saved = int(np.sum((base_g == -4.0) & (ag > -4.0)))
            dl_new = int(np.sum((base_g > -4.0) & (ag == -4.0)))
            out["arms"][a] = {
                "trig_games": int(trig_mask.sum()),
                "trig_pct_all_games": round(100.0 * float(trig_mask.mean()), 2),
                "trig_pct_opp1_games": round(100.0 * float(trig_mask.sum()) / max(1, int(opp1_mask.sum())), 2),
                "mean_overrides_per_game": round(float(ovm.mean()), 4),
                "zero_override_mismatches": zero_diff_bad,
                "dl_saved_cnt": dl_saved,
                "dl_newly_caused_cnt": dl_new,
                "delta_ev": sp2._ci_deal(d_ev_deal),
                "delta_ev_trig_only": trig_ci,
                "delta_dl_pct": sp2._ci_deal(d_dl_deal),
                "delta_mid_2x4x_cap17_5": sp2._ci_deal(d_cap_deal),
                "delta_mid_2x4x_uncapped": sp2._ci_deal(d_unc_deal),
                "arm_summary": asm,
            }
            print(
                f"    [{partner_key:7s}/{a:17s}] trig={out['arms'][a]['trig_pct_all_games']:5.2f}% "
                f"(opp1:{out['arms'][a]['trig_pct_opp1_games']:5.2f}%) | "
                f"dEV={out['arms'][a]['delta_ev']['mean']:+.4f} {out['arms'][a]['delta_ev']['ci95']} | "
                f"trig_dEV={trig_ci['mean']:+.3f} | dDL={out['arms'][a]['delta_dl_pct']['mean']:+.2f}% "
                f"(saved={dl_saved}, new={dl_new}) | dCap={out['arms'][a]['delta_mid_2x4x_cap17_5']['mean']:+.4f}",
                flush=True,
            )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Exp 1.4: Post-opp1 3-player anti-DL experiment.")
    parser.add_argument("--seed-base", type=int, default=610_000_000)
    parser.add_argument("--n-deals", type=int, default=1000)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--amp-dtype", type=str, default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args(argv)

    sp2._guard_seed_range(args.seed_base, args.n_deals)
    assert args.seed_base == 610_000_000 and args.n_deals <= 2000
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    v51_net, _ = load_deploy_checkpoint(DEFAULT_V51_CKPT, map_location=device)
    a100_net, _ = load_deploy_checkpoint(ev.DEFAULT_A100_CKPT, map_location=device)
    avg_net, _ = load_deploy_checkpoint(ev.DEFAULT_HCO_AVG_CKPT, map_location=device)
    v46_net, _ = load_v46_adapter(ev.DEFAULT_V46_CKPT, map_location=device)
    for m in (v51_net, a100_net, avg_net, v46_net):
        m.eval()
    models = {"v51": v51_net, "a100": a100_net, "hco_avg": avg_net, "v46": v46_net}

    deals = make_deals_v5(args.seed_base, args.n_deals)
    strengths = np.stack([ev._deal_strengths_4(d) for d in deals], axis=0)

    print(f"[Exp1.4] Running 3-Player Post-Opp1 Anti-DL Audit & Branching (N={args.n_deals} deals)...", flush=True)
    res_v51_avg = _eval_partner_3p(cpp, "v51", "hco_avg", deals, strengths, models, run_branches=True, device=device, amp_dtype=args.amp_dtype, chunk_size=args.chunk_size)
    res_v51_v46 = _eval_partner_3p(cpp, "v51", "v46", deals, strengths, models, run_branches=True, device=device, amp_dtype=args.amp_dtype, chunk_size=args.chunk_size)
    res_a100_avg_diag = _eval_partner_3p(cpp, "a100", "hco_avg", deals, strengths, models, run_branches=False, device=device, amp_dtype=args.amp_dtype, chunk_size=args.chunk_size)

    out = {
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
        "v51_solo_avg": res_v51_avg,
        "v51_solo_v46": res_v51_v46,
        "a100_solo_avg_diag_ref": res_a100_avg_diag,
    }
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Exp1.4] COMPLETE in {out['elapsed_s']}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
