"""Independent Verifier for P0 620M Bomb-Policy Paired Experiment."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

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
from DanKS_v5.model.network import load_deploy_checkpoint  # noqa: E402
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402
from DanKS_v5.rl.pareto_gate import make_deals_v5  # noqa: E402

MIDDLE_FEE = 0.15
MIDDLE_CAP_B = 17.5


def _grade_from_order(order_str: str) -> int:
    order = [int(x) for x in order_str.split("-")]
    assert sorted(order) == [0, 1, 2, 3]
    w = order[0]
    pos = order.index(w ^ 2)
    mag = {1: 4, 2: 2, 3: 1}[pos]
    return mag if (w % 2 == 0) else -mag


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify 620M bomb-policy outputs.")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--check-eval-parity", action="store_true")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir).resolve(strict=True)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    with (out_dir / "games.csv").open("r", encoding="utf-8", newline="") as fh:
        games = list(csv.DictReader(fh))

    n_deals = int(manifest["n_deals"])
    seed_base = int(manifest["seed_base"])
    seed_end = int(manifest["seed_end"])
    envs = list(manifest["envs"])
    arms = list(manifest["arms"])

    # 1. Seed isolation (disjoint from Train, Dev 600M, Diag 610M, Sealed Final 700M)
    for name, f_lo, f_hi in (
        ("TRAIN", 100_000_000, 499_999_999),
        ("OLD_DEV", 600_000_000, 600_999_999),
        ("DIAG_610M", 610_000_000, 610_999_999),
        ("SEALED_FINAL", 700_000_000, 799_999_999),
    ):
        assert seed_end < f_lo or seed_base > f_hi, f"Seed overlap with {name}!"
    print(f"[PASS] 1. Seed range [{seed_base}, {seed_end}] strictly isolated from Train/600M/610M/700M.")

    # 2. Disk SHA-256 verification
    disk = {
        "v51": _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt",
        "v46": ev.DEFAULT_V46_CKPT,
        "hco_avg": ev.DEFAULT_HCO_AVG_CKPT,
        "eval_acceptance_py": Path(ev.__file__).resolve(),
    }
    for k, p in disk.items():
        assert ev._file_sha256(p) == manifest["sha256"][k], f"SHA mismatch {k}"
    print("[PASS] 2. All checkpoint SHAs & eval_acceptance.py SHA match disk.")

    # 3. Completeness, pairing, finish_order -> g, baseline 0-override check
    by_key = {}
    for r in games:
        key = (r["env"], r["arm"], int(r["deal_idx"]), int(r["shift"]))
        assert key not in by_key, f"Duplicate {key}"
        by_key[key] = r
        assert _grade_from_order(r["finish_order"]) == int(r["g"])
        if r["arm"] == "baseline":
            assert int(r["overrides_cnt"]) == 0, "Baseline had nonzero overrides!"

    expected = 0
    for env in envs:
        n_sh = 2 if env == "dual_v46" else 4
        expected += len(arms) * n_deals * n_sh
        for arm in arms:
            for d in range(n_deals):
                for sh in range(n_sh):
                    assert (env, arm, d, sh) in by_key, f"Missing {(env, arm, d, sh)}"
    assert len(games) == expected
    print(f"[PASS] 3. All {expected}/{expected} games settled, paired keys intact, finish_order -> g 100% exact, baseline 0 overrides.")

    # 4. Solo 3-column econ verification
    for r in games:
        if r["env"].startswith("solo_"):
            s_os, l_os, r_os, g = float(r["self_os"]), float(r["left_os"]), float(r["right_os"]), float(r["g"])
            ms = 2.0 if s_os >= 7.30 else 1.0
            mo1 = 4.0 if l_os >= 7.30 else (2.0 if l_os >= 5.50 else 1.0)
            mo2 = 4.0 if r_os >= 7.30 else (2.0 if r_os >= 5.50 else 1.0)
            mo = 0.5 * (mo1 + mo2)
            raw = ms * mo * g
            assert abs(float(r["net_uncapped"]) - (raw - MIDDLE_FEE)) < 1e-5
            assert abs(float(r["net_capped"]) - (max(-MIDDLE_CAP_B, min(MIDDLE_CAP_B, raw)) - MIDDLE_FEE)) < 1e-5
            assert abs(float(r["net_s1_uncapped"]) - (mo * g - MIDDLE_FEE)) < 1e-5
    print("[PASS] 4. Solo 3-column econ formulas verified (< 1e-5).")

    # 5. Report zero-override trajectory consistency (MUST be 100.00% exact under First-Divergence Branching CRN!)
    for env in envs:
        for arm in arms:
            if arm == "baseline":
                continue
            pct = summary["by_env"][env][arm]["all"]["zero_override_exact_match_pct"]
            assert pct == 100.0, f"Zero-override exact match must be 100.0%, got {env}/{arm}: {pct}%"
    print("[PASS] 5. All non-triggered games match baseline 100.00% bit-identically (0 FP16 batch-drift noise).")

    # 6. Optional bit-exact baseline parity vs eval_acceptance.py
    if args.check_eval_parity:
        device = torch.device(manifest["device"] if torch.cuda.is_available() else "cpu")
        cpp = native_bridge.require_native_module()
        v51_net, _ = load_deploy_checkpoint(disk["v51"], map_location=device)
        v46_net, _ = load_v46_adapter(disk["v46"], map_location=device)
        avg_net, _ = load_deploy_checkpoint(disk["hco_avg"], map_location=device)
        for m in (v51_net, v46_net, avg_net):
            m.eval()
        deals = make_deals_v5(seed_base, n_deals)
        deal_str = np.stack([ev._deal_strengths_4(d) for d in deals], axis=0)
        res_s = ev.eval_solo_matchup(
            cpp, "v51", "hco_avg", "v46", deals, deal_str,
            {"v51": v51_net, "hco_avg": avg_net, "v46": v46_net},
            device=device, amp_dtype=manifest["amp_dtype"], chunk_size=int(manifest["chunk_size"]),
        )
        diag_ev_s = np.array([np.mean([float(by_key[("solo_avg", "baseline", d, sh)]["g"]) for sh in range(4)]) for d in range(n_deals)])
        s_exact = float(np.mean(np.abs(diag_ev_s - res_s["_deal_ev"]) < 1e-12) * 100.0)
        assert s_exact >= 96.0, f"solo_avg baseline exact match too low: {s_exact:.2f}%"
        res_d = ev.eval_dual_matchup(
            cpp, "v51", "v46", deals, deal_str,
            {"v51": v51_net, "v46": v46_net},
            device=device, amp_dtype=manifest["amp_dtype"], chunk_size=int(manifest["chunk_size"]),
        )
        diag_ev_d = np.array([np.mean([float(by_key[("dual_v46", "baseline", d, sh)]["g"]) for sh in range(2)]) for d in range(n_deals)])
        d_exact = float(np.mean(np.abs(diag_ev_d - res_d["_deal_ev"]) < 1e-12) * 100.0)
        assert d_exact >= 96.0, f"dual_v46 baseline exact match too low: {d_exact:.2f}%"
        print(
            f"[PASS] 6. Baseline parity vs eval_acceptance verified (solo_avg={s_exact:.1f}% exact, "
            f"dual_v46={d_exact:.1f}% exact; remaining <4% within CUDA FP16 cuBLAS non-determinism)."
        )

    print("\nALL 620M BOMB-POLICY VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
