"""Deep Statistical Cross-Analysis for Formal 2,000-Deal 610M Diagnostic Outputs.

Streams 448,727 bomb_states.csv rows in O(1) RAM and computes deal-clustered 95% CIs for:
  1. Full 9x2 Weak-Partner Matrix + 3-column Economics + Partner-Sensitivity DiD
  2. First-Player x Partner-Tier & High-Multiplier (M>=2, S=2) Interactions
  3. 4-Layer Bidirectional Bomb Funnel (by phase, urgency, tier, partner)
  4. Joint Weak-Partner x Bomb Management Behavioral Matrix (V5.1 vs A100)
  5. Layer-4 1,000-State Split-World Bidirectional CF Breakdown (by partner_tier, phase,
     urgency, M4 >=0.97 filter status, M4 candidate-coverage status, and redeal optimism gap).
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

OUT_DIR = Path(
    "D:/project/DanKS/reports/guance_v51_middle_independent_20261214/diag_610m/out_formal_610000000_2000"
)
CELLS = [f"S{i+1}" for i in range(9)]
CELL_LABELS = {
    "S1": "弱/弱", "S2": "弱/中", "S3": "弱/强",
    "S4": "中/弱", "S5": "中/中", "S6": "中/强",
    "S7": "强/弱", "S8": "强/中", "S9": "强/强",
}


def clustered_ci(deal_ids: list[int], vals: list[float]) -> dict[str, Any]:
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


def fmt_ci(st: dict[str, Any], scale: float = 1.0, digits: int = 4) -> str:
    if st["mean"] is None:
        return "N/A"
    m = st["mean"] * scale
    lo = st["ci95"][0] * scale
    hi = st["ci95"][1] * scale
    return f"{m:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def main() -> int:
    summary = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT_DIR / "manifest.json").read_text(encoding="utf-8"))

    # Load games.csv (32,000 rows)
    games: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    with (OUT_DIR / "games.csv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            games[(r["hero"], r["partner"], int(r["deal_idx"]), int(r["shift"]))] = r
    n_deals = int(manifest["n_deals"])

    out: dict[str, Any] = {}

    # 1. Print 9x2 summary + DiD across all 9 cells
    print("=== 1. 9x2 WEAK-PARTNER PAIRED EV & 3-COLUMN ECON (N=2,000 deals / 32,000 games) ===")
    did_all_cells: dict[str, Any] = {}
    for label, cset in (
        [("GLOBAL", None), ("P_WEAK(S1,S4,S7)", {"S1", "S4", "S7"}),
         ("P_MID(S2,S5,S8)", {"S2", "S5", "S8"}), ("P_STRONG(S3,S6,S9)", {"S3", "S6", "S9"})]
        + [(f"{c}({CELL_LABELS[c]})", {c}) for c in CELLS]
    ):
        d_did, v_did = [], []
        for d in range(n_deals):
            for sh in range(4):
                rv1 = games[("v51", "hco_avg", d, sh)]
                ra1 = games[("a100", "hco_avg", d, sh)]
                rv2 = games[("v51", "v46", d, sh)]
                ra2 = games[("a100", "v46", d, sh)]
                if cset is not None and rv1["cell_id"] not in cset:
                    continue
                d_did.append(d)
                v_did.append((float(rv2["g"]) - float(ra2["g"])) - (float(rv1["g"]) - float(ra1["g"])))
        did_all_cells[label] = clustered_ci(d_did, v_did)

    out["did_all_cells"] = did_all_cells
    wp = summary["weak_partner_9x2"]
    print(f"{'Slice':18s} | {'Rots/D':10s} | {'Avg dEV [95%CI]':27s} | {'V46 dEV [95%CI]':27s} | {'DiD(V46-Avg) [95%CI]':27s}")
    for key_lbl, s_key, is_cell in [
        ("GLOBAL", "global", False),
        ("P_WEAK(S1,S4,S7)", "partner_weak_all", False),
        ("P_MID(S2,S5,S8)", "partner_mid_all", False),
        ("P_STRONG(S3,S6,S9)", "partner_strong_all", False),
    ] + [(f"{c}({CELL_LABELS[c]})", c, True) for c in CELLS]:
        a = wp["hco_avg"]["cells"][s_key] if is_cell else wp["hco_avg"][s_key]
        b = wp["v46"]["cells"][s_key] if is_cell else wp["v46"][s_key]
        print(
            f"{key_lbl:18s} | {a['n_rotations']:4d}/{a['n_deals']:4d} | "
            f"{fmt_ci(a['delta_ev_v51_minus_a100']):27s} | "
            f"{fmt_ci(b['delta_ev_v51_minus_a100']):27s} | "
            f"{fmt_ci(did_all_cells[key_lbl]):27s}"
        )

    print("\n=== 1b. ABSOLUTE EV, DW%, DL%, OPP1_GRAB2%, AND 3-COLUMN ECON DELTA ===")
    for partner in ("hco_avg", "v46"):
        print(f"\n--- Partner = {partner} (Opps = V4.6+V4.6) ---")
        for key_lbl, s_key, is_cell in [
            ("GLOBAL", "global", False),
            ("P_WEAK", "partner_weak_all", False),
            ("P_MID", "partner_mid_all", False),
            ("P_STRONG", "partner_strong_all", False),
            ("S1(弱/弱)", "S1", True),
            ("S4(中/弱)", "S4", True),
            ("S7(强/弱)", "S7", True),
            ("S3(弱/强)", "S3", True),
            ("S9(强/强)", "S9", True),
        ]:
            a = wp[partner]["cells"][s_key] if is_cell else wp[partner][s_key]
            print(
                f"  {key_lbl:10s}: V51={a['v51_ev']['mean']:+.4f} A100={a['a100_ev']['mean']:+.4f} "
                f"DW={a['v51_dw_pct']:5.2f}/{a['a100_dw_pct']:5.2f}% "
                f"DL={a['v51_dl_pct']:5.2f}/{a['a100_dl_pct']:5.2f}% "
                f"Grab2={a['v51_opp1_grab2_pct']:5.2f}/{a['a100_opp1_grab2_pct']:5.2f}% | "
                f"SMdG={fmt_ci(a['delta_net_uncapped_SMdG'], 1, 3)} | "
                f"Cap17.5={fmt_ci(a['delta_net_capped_17_5B'], 1, 3)} | "
                f"S1_MdG={fmt_ci(a['delta_net_S1_MdG'], 1, 3)} | capHits={a['cap_hits']}"
            )

    # 2. First-player x Partner-Tier & High-Multiplier Interactions
    print("\n=== 2. FIRST-PLAYER x PARTNER-TIER & HIGH-MULT SLICES ===")
    fp_mult: dict[str, Any] = {}
    for partner in ("hco_avg", "v46"):
        for slice_name, pred in (
            ("my_lead_all", lambda r: r["first_team"] == "my_team"),
            ("opp_lead_all", lambda r: r["first_team"] == "opp_team"),
            ("my_lead_p_weak", lambda r: r["first_team"] == "my_team" and r["partner_tier"] == "weak"),
            ("opp_lead_p_weak", lambda r: r["first_team"] == "opp_team" and r["partner_tier"] == "weak"),
            ("opp_M_ge_2", lambda r: float(r["m_mult"]) >= 2.0),
            ("opp_M_ge_2_p_weak", lambda r: float(r["m_mult"]) >= 2.0 and r["partner_tier"] == "weak"),
            ("self_S_eq_2", lambda r: float(r["s_mult"]) >= 2.0),
            ("cap_eligible_SM4_gt_17.5", lambda r: float(r["s_mult"]) * float(r["m_mult"]) * 4.0 > 17.5),
        ):
            d_ids, dg, dnu, dnc, vg, ag = [], [], [], [], [], []
            v_dl, a_dl = [], []
            for d in range(n_deals):
                for sh in range(4):
                    rv = games[("v51", partner, d, sh)]
                    ra = games[("a100", partner, d, sh)]
                    if not pred(rv):
                        continue
                    d_ids.append(d)
                    vg.append(float(rv["g"]))
                    ag.append(float(ra["g"]))
                    dg.append(float(rv["g"]) - float(ra["g"]))
                    dnu.append(float(rv["net_uncapped"]) - float(ra["net_uncapped"]))
                    dnc.append(float(rv["net_capped"]) - float(ra["net_capped"]))
                    v_dl.append(int(rv["dl"]))
                    a_dl.append(int(ra["dl"]))
            st = {
                "n_obs": len(d_ids),
                "v51_ev": round(float(np.mean(vg)), 4) if vg else None,
                "a100_ev": round(float(np.mean(ag)), 4) if ag else None,
                "delta_ev": clustered_ci(d_ids, dg),
                "delta_net_uncapped": clustered_ci(d_ids, dnu),
                "delta_net_capped": clustered_ci(d_ids, dnc),
                "v51_dl_pct": round(float(np.mean(v_dl) * 100.0), 2) if v_dl else None,
                "a100_dl_pct": round(float(np.mean(a_dl) * 100.0), 2) if a_dl else None,
            }
            fp_mult[f"{partner}_{slice_name}"] = st
            print(
                f"  {partner:7s} {slice_name:24s} (n={len(d_ids):4d}): "
                f"V51={st['v51_ev']:+.4f} A100={st['a100_ev']:+.4f} dEV={fmt_ci(st['delta_ev'])} "
                f"DL={st['v51_dl_pct']:5.2f}/{st['a100_dl_pct']:5.2f}% dNet_u={fmt_ci(st['delta_net_uncapped'],1,3)}"
            )
    out["fp_and_mult_slices"] = fp_mult

    # 3. Stream bomb_states.csv (448,727 rows) for Layers 1-3 + Joint Weak-Partner x Bomb Matrix
    print("\n=== 3. STREAMING 448,727 BOMB-LEGAL TURNS (LAYERS 1-3 & WEAK-PARTNER x BOMB JOINT) ===")
    b_agg: dict[tuple[str, ...], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    l2_urg: dict[tuple[str, ...], dict[str, float]] = defaultdict(lambda: defaultdict(float))

    with (OUT_DIR / "bomb_states.csv").open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            hero = r["hero"]
            partner = r["partner"]
            ptier = r["partner_tier"]
            phase = r["phase"]
            is_fl = int(r["is_free_lead"])
            ctrl_rel = int(r["ctrl_rel"])
            ctrl_opp_rem = int(r["ctrl_opp_rem"])
            urg_le5 = int((is_fl == 0) and (ctrl_rel in (1, 3)) and (1 <= ctrl_opp_rem <= 5))
            p_consec2 = int(int(r["partner_consec_passes_exact"]) >= 2 and is_fl == 0 and ctrl_rel in (1, 3))
            is_b = int(r["top1_is_bomb"])
            is_pass = int(r["top1_kind"] == "PASS")
            filt097 = int(int(r["m4_pass_top1_lt_097"]) == 0)
            has_best_b = int(r["m4_has_best_bomb"])
            has_sf = int(r["m4_has_sflush"])
            has_b5 = int(r["m4_has_bomb5p"])
            has_pass_c = int(r["m4_has_pass"])
            has_nb_c = int(r["m4_has_best_nonbomb"])

            for grp_key in (
                ("hp", hero, partner),
                ("hpt", hero, partner, ptier),
                ("hpp", hero, partner, phase),
            ):
                d = b_agg[grp_key]
                d["n"] += 1
                d["play_b"] += is_b
                d["pass"] += is_pass
                d["filt097"] += filt097
                if is_b == 0:
                    d["n_under"] += 1
                    d["filt097_under"] += filt097
                    d["m4_best_b"] += has_best_b
                else:
                    d["n_over"] += 1
                    d["filt097_over"] += filt097
                    d["won_trick"] += int(r["bomb_won_trick"])
                    d["overbombed"] += int(r["bomb_overbombed"])
                    d["override_p"] += int(r["bomb_override_partner_ctrl"])
                    d["shed2_sum"] += float(r["bomb_cards_shed_2turns"])
                    if has_pass_c >= 0:
                        d["ov_pass_opp"] += 1
                        d["ov_pass_cov"] += has_pass_c
                    if has_nb_c >= 0:
                        d["ov_nb_opp"] += 1
                        d["ov_nb_cov"] += has_nb_c
                if has_sf >= 0:
                    d["sf_opp"] += 1
                    d["sf_cov"] += has_sf
                if has_b5 >= 0:
                    d["b5_opp"] += 1
                    d["b5_cov"] += has_b5
                if phase == "mid":
                    d["mid_opp"] += 1
                    d["mid_play_b"] += is_b
                    d["mid_pass"] += is_pass
                if urg_le5:
                    d["urg_opp"] += 1
                    d["urg_play_b"] += is_b
                    d["urg_pass"] += is_pass
                if p_consec2:
                    d["pcon2_opp"] += 1
                    d["pcon2_play_b"] += is_b
                    d["pcon2_pass"] += is_pass

            # Layer 2 urgent vs non-urgent breakdown for V5.1
            if hero == "v51" and is_b == 0:
                uk = (partner, "urg_le5" if urg_le5 else "non_urg", phase)
                u = l2_urg[uk]
                u["n"] += 1
                u["best_b"] += has_best_b
                u["filt097"] += filt097
                if has_sf >= 0:
                    u["sf_opp"] += 1
                    u["sf_cov"] += has_sf
                if has_b5 >= 0:
                    u["b5_opp"] += 1
                    u["b5_cov"] += has_b5

    print("\n--- Joint Weak-Partner x Bomb Behavior (V5.1 vs A100 by Partner Policy x Partner Hand Tier) ---")
    print(f"{'Model/Part/PTier':22s} | {'N_turns':7s} | {'Bomb%':6s} | {'MidPass%':8s} | {'MidB%':6s} | {'UrgPass%':8s} | {'UrgB%':6s} | {'PCon2B%':7s} | {'OverBmb%':8s} | {'Shed2':5s}")
    joint_table: dict[str, Any] = {}
    for partner in ("hco_avg", "v46"):
        for ptier in ("weak", "mid", "strong"):
            for hero in ("v51", "a100"):
                d = b_agg[("hpt", hero, partner, ptier)]
                row = {
                    "n": int(d["n"]),
                    "bomb_pct": round(d["play_b"] / max(1, d["n"]) * 100.0, 2),
                    "mid_pass_pct": round(d["mid_pass"] / max(1, d["mid_opp"]) * 100.0, 2),
                    "mid_bomb_pct": round(d["mid_play_b"] / max(1, d["mid_opp"]) * 100.0, 2),
                    "urg_pass_pct": round(d["urg_pass"] / max(1, d["urg_opp"]) * 100.0, 2),
                    "urg_bomb_pct": round(d["urg_play_b"] / max(1, d["urg_opp"]) * 100.0, 2),
                    "pcon2_bomb_pct": round(d["pcon2_play_b"] / max(1, d["pcon2_opp"]) * 100.0, 2),
                    "overbombed_pct": round(d["overbombed"] / max(1, d["n_over"]) * 100.0, 2),
                    "won_trick_pct": round(d["won_trick"] / max(1, d["n_over"]) * 100.0, 2),
                    "override_p_pct": round(d["override_p"] / max(1, d["n_over"]) * 100.0, 2),
                    "shed2_mean": round(d["shed2_sum"] / max(1, d["n_over"]), 3),
                }
                joint_table[f"{hero}_{partner}_{ptier}"] = row
                print(
                    f"{hero:4s}/{partner:7s}/{ptier:6s}    | {row['n']:7d} | {row['bomb_pct']:5.2f}% | "
                    f"{row['mid_pass_pct']:7.2f}% | {row['mid_bomb_pct']:5.2f}% | "
                    f"{row['urg_pass_pct']:7.2f}% | {row['urg_bomb_pct']:5.2f}% | "
                    f"{row['pcon2_bomb_pct']:6.2f}% | {row['overbombed_pct']:7.2f}% | {row['shed2_mean']:5.2f}"
                )
    out["joint_partner_bomb"] = joint_table

    print("\n--- Layer 1 & 2 Funnel by Phase & Urgency (V5.1 Under-Bombing States) ---")
    l2_summary: dict[str, Any] = {}
    for k in sorted(l2_urg.keys()):
        u = l2_urg[k]
        r_u = {
            "n": int(u["n"]),
            "filt097_pct": round(u["filt097"] / max(1, u["n"]) * 100.0, 2),
            "best_bomb_cov_pct": round(u["best_b"] / max(1, u["n"]) * 100.0, 2),
            "sflush_cov_pct": round(u["sf_cov"] / max(1, u["sf_opp"]) * 100.0, 2) if u["sf_opp"] else None,
            "bomb5p_cov_pct": round(u["b5_cov"] / max(1, u["b5_opp"]) * 100.0, 2) if u["b5_opp"] else None,
        }
        l2_summary["_".join(k)] = r_u
        print(
            f"  {k[0]:7s} {k[1]:7s} {k[2]:5s} (n={r_u['n']:6d}): "
            f"L1_filt>=.97={r_u['filt097_pct']:5.2f}% | L2_bestB={r_u['best_bomb_cov_pct']:5.2f}% "
            f"SF={r_u['sflush_cov_pct']} B5+={r_u['bomb5p_cov_pct']}"
        )
    out["l2_by_urgency_phase"] = l2_summary

    # 4. Layer 4 1,000-State Split-World Bidirectional CF Deep Breakdown
    print("\n=== 4. LAYER 4: 1,000-STATE SPLIT-WORLD BIDIRECTIONAL CF BREAKDOWN ===")
    cf_rows = list(csv.DictReader((OUT_DIR / "cf_bidirectional.csv").open(encoding="utf-8")))
    cf_deep: dict[str, Any] = {}

    def summarize_cf_subset(sub: list[dict[str, Any]], tau: float = 0.30) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        d_all = [int(r["deal_idx"]) for r in sub]
        ov_mask = [float(r["sel_delta_g"]) > tau for r in sub]
        all_eval = [float(r["eval_delta_g"]) if m else 0.0 for r, m in zip(sub, ov_mask)]
        all_true = [float(r["true_delta_g"]) if m else 0.0 for r, m in zip(sub, ov_mask)]
        all_ddl = [float(r["eval_delta_dl"]) if m else 0.0 for r, m in zip(sub, ov_mask)]
        ov_d = [int(r["deal_idx"]) for r, m in zip(sub, ov_mask) if m]
        ov_sel = [float(r["sel_delta_g"]) for r, m in zip(sub, ov_mask) if m]
        ov_eval = [float(r["eval_delta_g"]) for r, m in zip(sub, ov_mask) if m]
        ov_true = [float(r["true_delta_g"]) for r, m in zip(sub, ov_mask) if m]
        ov_ddl = [float(r["eval_delta_dl"]) for r, m in zip(sub, ov_mask) if m]
        # Unconditional mean delta_g across ALL states (without W_sel filtering)
        unc_eval = [float(r["eval_delta_g"]) for r in sub]
        unc_true = [float(r["true_delta_g"]) for r in sub]
        gap_g0 = [float(r["eval_g_top1"]) - float(r["true_g_top1"]) for r in sub]
        return {
            "n": len(sub),
            "n_ov": len(ov_d),
            "ov_pct": round(len(ov_d) / len(sub) * 100.0, 2),
            "eval_g0": round(float(np.mean([float(r["eval_g_top1"]) for r in sub])), 4),
            "true_g0": round(float(np.mean([float(r["true_g_top1"]) for r in sub])), 4),
            "redeal_gap_g0": clustered_ci(d_all, gap_g0),
            "uncond_eval_dg": clustered_ci(d_all, unc_eval),
            "uncond_true_dg": clustered_ci(d_all, unc_true),
            "all_eval_dg": clustered_ci(d_all, all_eval),
            "all_true_dg": clustered_ci(d_all, all_true),
            "all_eval_ddl": clustered_ci(d_all, all_ddl),
            "ov_sel_dg": clustered_ci(ov_d, ov_sel),
            "ov_eval_dg": clustered_ci(ov_d, ov_eval),
            "ov_true_dg": clustered_ci(ov_d, ov_true),
            "ov_eval_ddl": clustered_ci(ov_d, ov_ddl),
        }

    for direction in ("under_bomb", "over_bomb"):
        d_sub = [r for r in cf_rows if r["direction"] == direction]
        print(f"\n--- Direction = {direction} (n={len(d_sub)}) ---")
        for tau in (0.0, 0.15, 0.30, 0.60):
            st = summarize_cf_subset(d_sub, tau=tau)
            cf_deep[f"{direction}_tau{tau:.2f}"] = st
            print(
                f"  tau={tau:.2f} ov={st['n_ov']:3d}/{st['n']} ({st['ov_pct']:5.1f}%) | "
                f"ALL_eval={fmt_ci(st['all_eval_dg'],1,3)} ALL_true={fmt_ci(st['all_true_dg'],1,3)} | "
                f"OV_sel={fmt_ci(st['ov_sel_dg'],1,3)} OV_eval={fmt_ci(st['ov_eval_dg'],1,3)} OV_true={fmt_ci(st['ov_true_dg'],1,3)}"
            )
        print("  Subgroup breakdown at tau=0.30:")
        for s_lbl, pred in (
            ("p_weak", lambda r: r["partner_tier"] == "weak"),
            ("p_mid", lambda r: r["partner_tier"] == "mid"),
            ("p_strong", lambda r: r["partner_tier"] == "strong"),
            ("part_hco_avg", lambda r: r["partner"] == "hco_avg"),
            ("part_v46", lambda r: r["partner"] == "v46"),
            ("phase_early", lambda r: r["phase"] == "early"),
            ("phase_mid", lambda r: r["phase"] == "mid"),
            ("phase_late", lambda r: r["phase"] == "late"),
            ("opp_le5", lambda r: int(r["min_opp_rem"]) <= 5),
            ("opp_gt5", lambda r: int(r["min_opp_rem"]) > 5),
            ("m4_filt_ge97", lambda r: int(r["m4_pass_top1_lt_097"]) == 0),
            ("m4_kept_lt97", lambda r: int(r["m4_pass_top1_lt_097"]) == 1),
            ("m4_miss_alt", lambda r: int(r["m4_has_best_alt"]) == 0),
            ("m4_has_alt", lambda r: int(r["m4_has_best_alt"]) == 1),
        ):
            sub_s = [r for r in d_sub if pred(r)]
            st = summarize_cf_subset(sub_s, tau=0.30)
            cf_deep[f"{direction}_{s_lbl}"] = st
            if st["n"] > 0:
                print(
                    f"    {s_lbl:14s} (n={st['n']:3d}, ov={st['n_ov']:3d}): "
                    f"gap_g0={st['eval_g0']:+.2f}-{st['true_g0']:+.2f}={st['redeal_gap_g0']['mean']:+.2f} | "
                    f"OV_eval={fmt_ci(st['ov_eval_dg'],1,3)} | OV_true={fmt_ci(st['ov_true_dg'],1,3)} | "
                    f"ALL_eval={fmt_ci(st['all_eval_dg'],1,3)}"
                )

    out["cf_deep"] = cf_deep
    out["bomb_layers_1_to_3"] = summary["bomb_layers_1_to_3"]
    (OUT_DIR / "analysis_tables.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"\nSaved {OUT_DIR / 'analysis_tables.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
