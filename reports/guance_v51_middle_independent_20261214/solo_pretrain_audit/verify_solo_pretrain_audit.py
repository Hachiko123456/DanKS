"""Independent Verification Suite for Solo Pre-Train Audit (S-Pre1 + S-Pre2 + S-Pre3).

Checks 7 strict invariants across all outputs:
  1. Strict seed isolation (disjoint from Train, 600M Dev, 630M reserved Canary, 700M sealed Final).
  2. Disk SHA-256 parity across all 5 frozen model checkpoints.
  3. S-Pre1 exact zero-divergence parity, additive category attribution closure, and 610M cross-check.
  4. S-Pre2A exact 4-seat symmetric mirror conservation (|EV(v46+v46 vs v46+v46)| < 1e-9) & econ closure.
  5. S-Pre2B real human replay parsing & temperature agreement monotonicity.
  6. S-Pre2C bankroll ruin probability monotonicity in horizon & cushion.
  7. S-Pre3 zero-leakage controls (pturns==0 AUC ~ 0.50 & deal-permutation null AUC ~ 0.50).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[3]
_V5_ROOT = _REPO_ROOT / "versions" / "v5"
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402

DEFAULT_V51_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
DIAG_610M_GAMES = _REPO_ROOT / "reports/guance_v51_middle_independent_20261214/diag_610m/out_formal_610000000_2000/games.csv"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Solo Pre-Train Audit outputs.")
    parser.add_argument("--audit-dir", type=str, required=True)
    args = parser.parse_args(argv)

    root = Path(args.audit_dir).expanduser().resolve()
    s1 = json.loads((root / "out_spre1" / "summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((root / "out_spre2" / "summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((root / "out_spre3" / "summary.json").read_text(encoding="utf-8"))

    checks: list[tuple[str, bool, str]] = []

    # Check 1: Seed isolation
    seed_ok = (
        s1["seed_base"] == 610_000_000 and s1["n_deals"] == 2000
        and s2["seed_base"] == 610_000_000 and s2["n_deals_core"] <= 2000
        and s3["seed_base"] == 610_000_000 and s3["n_deals"] <= 2000
    )
    checks.append(("1_seed_isolation", seed_ok, f"s1={s1['seed_base']}+{s1['n_deals']}, s2={s2['seed_base']}+{s2['n_deals_core']}, s3={s3['seed_base']}+{s3['n_deals']}"))

    # Check 2: Disk weight SHA-256 parity
    disk_shas = {
        "v51": _sha256(DEFAULT_V51_CKPT),
        "a100": _sha256(ev.DEFAULT_A100_CKPT),
        "hco_avg": _sha256(ev.DEFAULT_HCO_AVG_CKPT),
        "hco_win": _sha256(ev.DEFAULT_HCO_WIN_CKPT),
        "v46": _sha256(ev.DEFAULT_V46_CKPT),
    }
    sha_mismatches = []
    for tag, obj in [("s1", s1), ("s2", s2), ("s3", s3)]:
        for k, v in obj["weights_sha256"].items():
            if disk_shas.get(k) != v:
                sha_mismatches.append(f"{tag}.{k}")
    checks.append(("2_weight_sha256_parity", len(sha_mismatches) == 0, f"mismatches={sha_mismatches}"))

    # Check 3: S-Pre1 zero-divergence parity, additive attribution closure, 610M cross-check
    rot_rows = list(csv.DictReader((root / "out_spre1" / "rotations.csv").open("r", encoding="utf-8")))
    valid_g = {-4, -2, -1, 1, 2, 4}
    bad_g = sum(1 for r in rot_rows if int(r["g_a100"]) not in valid_g or int(r["g_v51"]) not in valid_g)
    bad_zero_div = sum(1 for r in rot_rows if int(r["diverged"]) == 0 and int(r["delta_g"]) != 0)
    bad_dg = sum(1 for r in rot_rows if int(r["g_v51"]) - int(r["g_a100"]) != int(r["delta_g"]))
    # Additive category attribution closure
    pm = s1["P_MID_all"]
    sum_avg_cat = sum(v["avg_partner"]["contrib_to_total_delta_g"] for v in pm["first_divergence_by_cat"].values())
    sum_v46_cat = sum(v["v46_partner"]["contrib_to_total_delta_g"] for v in pm["first_divergence_by_cat"].values())
    err_cat_avg = abs(sum_avg_cat - pm["delta_ev_avg_partner"]["mean"])
    err_cat_v46 = abs(sum_v46_cat - pm["delta_ev_v46_partner"]["mean"])
    # Cross-check against 610M games.csv
    g610_map = {}
    with DIAG_610M_GAMES.open("r", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["cell_id"] in ("S2", "S5", "S8"):
                g610_map[(r["hero"], r["partner"], int(r["deal_idx"]), int(r["shift"]))] = float(r["g"])
    d610_avg = np.mean([g610_map[("v51", "hco_avg", int(r["deal_idx"]), int(r["shift"]))] - g610_map[("a100", "hco_avg", int(r["deal_idx"]), int(r["shift"]))] for r in rot_rows if r["partner"] == "hco_avg"])
    d610_v46 = np.mean([g610_map[("v51", "v46", int(r["deal_idx"]), int(r["shift"]))] - g610_map[("a100", "v46", int(r["deal_idx"]), int(r["shift"]))] for r in rot_rows if r["partner"] == "v46"])
    did_610 = float(d610_v46 - d610_avg)
    did_s1 = float(pm["did_v46_minus_avg"]["mean"])
    c3_ok = (
        len(rot_rows) == 6402
        and bad_g == 0
        and bad_zero_div == 0
        and bad_dg == 0
        and err_cat_avg < 2e-4
        and err_cat_v46 < 2e-4
        and abs(did_s1 - did_610) < 0.05
    )
    checks.append((
        "3_spre1_parity_and_closure",
        c3_ok,
        f"rows={len(rot_rows)} bad_g={bad_g} bad_0div={bad_zero_div} cat_err=({err_cat_avg:.5f},{err_cat_v46:.5f}) DiD_s1={did_s1:+.4f} vs 610M={did_610:+.4f}",
    ))

    # Check 4: S-Pre2A symmetric mirror zero-EV & econ decomposition closure
    sym_ev = abs(float(s2["part_2a_headroom"]["pV46_oV46"]["v46"]["ev"]["mean"]))
    max_decomp_err = 0.0
    for sl_name, hdict in s2["part_2a_headroom"].items():
        for h_key, blk in hdict.items():
            dc = blk["decomp_middle_2x4x"]
            recon = dc["E_G"] + dc["opp_dbl_E_Mminus1_G"] + dc["self_dbl_E_Sminus1_MG"] + dc["fee"]
            actual = float(blk["econ"]["middle_2x4x_uncapped"]["mean"])
            max_decomp_err = max(max_decomp_err, abs(recon - actual))
    c4_ok = sym_ev < 1e-9 and max_decomp_err < 2e-4
    checks.append(("4_spre2a_symmetry_and_econ", c4_ok, f"sym_v46_ev={sym_ev:.2e} max_decomp_err={max_decomp_err:.5f}"))

    # Check 5: S-Pre2B real human replay bench & temperature monotonicity
    hb = s2["part_2b_temp_calibration"]["real_classic_middle_human_bench"]
    bt = s2["part_2b_temp_calibration"]["by_temperature"]
    agrs = [bt[f"T_{t:.2f}"]["hco_avg_behavior_2v2"]["top1_agree_vs_greedy_pct"] for t in (0.0, 0.25, 0.45, 0.70)]
    c5_ok = (
        hb["n_parsed_replays"] == 121
        and agrs[0] == 100.0
        and agrs[0] > agrs[1] > agrs[2] > agrs[3]
    )
    checks.append(("5_spre2b_human_and_temp_mono", c5_ok, f"replays={hb['n_parsed_replays']} top1_agrs={agrs}"))

    # Check 6: S-Pre2C bankroll ruin monotonicity
    mono_viol = 0
    for k, blk in s2["part_2c_bankroll_ruin"].items():
        for scen in ("middle_opp_2x4x_cap17_5", "middle_sym_2x"):
            rp = blk[scen]["ruin_prob_pct"]
            for c_key in ("C25B", "C50B", "C100B"):
                if rp["H50"][c_key] > rp["H100"][c_key] + 0.01:
                    mono_viol += 1
            for h_key in ("H50", "H100"):
                if not (rp[h_key]["C100B"] <= rp[h_key]["C50B"] + 0.01 <= rp[h_key]["C25B"] + 0.02):
                    mono_viol += 1
    checks.append(("6_spre2c_ruin_monotonicity", mono_viol == 0, f"violations={mono_viol}"))

    # Check 7: S-Pre3 zero-leakage controls
    leak_notes = []
    c7_ok = True
    for mk in ("a100", "v51"):
        pr = s3["models"][mk]["probes"]
        auc_t0 = float(pr["state_emb_512d"]["by_partner_turns"]["pturns_0_leak_check"]["auc"])
        auc_perm = float(pr["perm_null_control"]["by_partner_turns"]["all_pturns_ge1"]["auc"])
        leak_notes.append(f"{mk}:pt0={auc_t0:.4f},perm={auc_perm:.4f}")
        if not (0.45 <= auc_t0 <= 0.55 and 0.45 <= auc_perm <= 0.55):
            c7_ok = False
    checks.append(("7_spre3_zero_leakage_controls", c7_ok, " | ".join(leak_notes)))

    n_pass = sum(1 for _, ok, _ in checks if ok)
    print(f"=== SOLO PRE-TRAIN AUDIT VERIFICATION: {n_pass}/{len(checks)} PASS ===")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:30s} : {detail}")
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
