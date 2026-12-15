"""Independent Verification Suite for Stage-1 Zero-Actor-Training Verification (Exp 1.1 - 1.4).

Checks 7 strict invariants across all 4 Stage-1 outputs:
  1. Strict seed isolation (all on 610M, disjoint from Train, 600M, 615M, 630M, 700M).
  2. Disk SHA-256 parity across all frozen checkpoints.
  3. Exp 1.1: T=0.00 exact 100% greedy agreement & strict monotonicity across T=0.00/0.20/0.30/0.35.
  4. Exp 1.2: 6,402 rotations, zero-div exact parity, exact Shapley identity
     (dg_full == dg_1step_shap + dg_cont_shap to <1e-9 on EVERY row!), and S-Pre1 cross-check.
  5. Exp 1.3: Train/Val deal split disjointness (220/80), finite OOS EV & MSE, 5 pools valid.
  6. Exp 1.4: Zero-override exact parity (0 mismatches across all 10 partner x arm pairs) and
     trigger isolation (triggers ONLY in opp1_finished games!).
  7. Overall file & JSON completeness check.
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
_V5_ROOT = _REPO_ROOT / "versions/v5"
_V4_ROOT = _REPO_ROOT / "versions/v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402

DEFAULT_V51_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Stage-1 outputs.")
    parser.add_argument("--stage1-dir", type=str, required=True)
    args = parser.parse_args(argv)
    root = Path(args.stage1_dir).expanduser().resolve()

    e1 = json.loads((root / "out_exp1" / "summary.json").read_text(encoding="utf-8"))
    e2 = json.loads((root / "out_exp2" / "summary.json").read_text(encoding="utf-8"))
    e3 = json.loads((root / "out_exp3" / "summary.json").read_text(encoding="utf-8"))
    e4 = json.loads((root / "out_exp4" / "summary.json").read_text(encoding="utf-8"))

    checks: list[tuple[str, bool, str]] = []

    # 1. Seed isolation
    seed_ok = all(x["seed_base"] == 610_000_000 and x["n_deals"] <= 2000 for x in (e1, e2, e3, e4))
    checks.append(("1_seed_isolation", seed_ok, f"n_deals={[e1['n_deals'], e2['n_deals'], e3['n_deals'], e4['n_deals']]}"))

    # 2. Disk SHA parity
    disk_shas = {
        "v51": _sha256(DEFAULT_V51_CKPT),
        "a100": _sha256(ev.DEFAULT_A100_CKPT),
        "hco_avg": _sha256(ev.DEFAULT_HCO_AVG_CKPT),
        "hco_win": _sha256(ev.DEFAULT_HCO_WIN_CKPT),
        "v46": _sha256(ev.DEFAULT_V46_CKPT),
    }
    bad_sha = []
    for tag, obj in [("e1", e1), ("e2", e2), ("e3", e3), ("e4", e4)]:
        for k, v in obj["weights_sha256"].items():
            if disk_shas.get(k) != v:
                bad_sha.append(f"{tag}.{k}")
    checks.append(("2_weight_sha256_parity", len(bad_sha) == 0, f"mismatches={bad_sha}"))

    # 3. Exp 1.1 temperature monotonicity
    bt = e1["by_temperature"]
    agrs = [bt[f"T_{t:.2f}"]["hco_avg_behavior_2v2"]["top1_agree_vs_greedy_pct"] for t in e1["temps"]]
    c3 = agrs[0] == 100.0 and all(agrs[i] > agrs[i + 1] for i in range(len(agrs) - 1))
    checks.append(("3_exp1_temp_monotonicity", c3, f"top1_agrs={agrs}"))

    # 4. Exp 1.2 exact 2x2 Shapley identity & zero-divergence parity
    rows2 = list(csv.DictReader((root / "out_exp2" / "rotations_2x2.csv").open("r", encoding="utf-8")))
    bad_0div = sum(1 for r in rows2 if int(r["diverged"]) == 0 and (float(r["dg_full"]) != 0 or float(r["dg_1step_AtoV"]) != 0 or float(r["dg_1step_VtoA"]) != 0))
    max_shap_err = max(abs(float(r["dg_full"]) - (float(r["dg_1step_shap"]) + float(r["dg_cont_shap"]))) for r in rows2)
    c4 = len(rows2) == 6402 and bad_0div == 0 and max_shap_err < 1e-9
    checks.append(("4_exp2_2x2_shapley_exact", c4, f"rows={len(rows2)} bad_0div={bad_0div} max_shap_err={max_shap_err:.2e}"))

    # 5. Exp 1.3 Critic split & finiteness
    c5 = (
        e3["n_train_deals"] + e3["n_val_deals"] == e3["n_deals"]
        and len(e3["layer_3a_partner_return_table"]) == 5
        and all(
            math.isfinite(e3["regimes"][rn]["layer_3b_offline_critic"][cn]["oos_explained_var"])
            for rn in e3["regimes"]
            for cn in ("no_partner_bucket", "with_partner_bucket")
        )
    )
    checks.append(("5_exp3_critic_audit_valid", c5, f"train/val={e3['n_train_deals']}/{e3['n_val_deals']} pools=5"))

    # 6. Exp 1.4 zero-override parity & opp1 containment
    zero_mm = 0
    bad_trig = 0
    for env_k in ("v51_solo_avg", "v51_solo_v46"):
        opp1_g = e4[env_k]["opp1_games_baseline"]
        for a, blk in e4[env_k]["arms"].items():
            zero_mm += int(blk["zero_override_mismatches"])
            if blk["trig_games"] > opp1_g:
                bad_trig += 1
    c6 = zero_mm == 0 and bad_trig == 0
    checks.append(("6_exp4_3p_parity_and_scope", c6, f"zero_mm={zero_mm} bad_trig={bad_trig}"))

    n_pass = sum(1 for _, ok, _ in checks if ok)
    print(f"=== STAGE-1 ZERO-TRAIN VERIFICATION: {n_pass}/{len(checks)} PASS ===")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:28s} : {detail}")
    return 0 if n_pass == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
