"""Stage 1 - Exp 1.1: Precision Temperature Sweep for hco_avg (T in {0.00, 0.20, 0.30, 0.35}).

Evaluates on 610M deals (N=500 deals = 1,000 games/T for 2v2 vs V4.6 and 2,000 games/T for
A100+hco_avg(T) vs V4.6+V4.6, exact deal-paired difference vs T=0.00) and compares behavioral
alignment against 121 parsed real classic_middle human replays from guance.db.

Strictly read-only on business code, weights, guance.db, 615M, 630M, and sealed 700M.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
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
from DanKS_v5.model.network import load_deploy_checkpoint  # noqa: E402
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402
from DanKS_v5.rl.pareto_gate import make_deals_v5  # noqa: E402
import run_spre2_headroom_temp_ruin as sp2  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Exp 1.1: hco_avg temperature sweep.")
    parser.add_argument("--seed-base", type=int, default=610_000_000)
    parser.add_argument("--n-deals", type=int, default=500)
    parser.add_argument("--temps", type=str, default="0.00,0.20,0.30,0.35")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--amp-dtype", type=str, default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args(argv)

    sp2._guard_seed_range(args.seed_base, args.n_deals)
    assert args.seed_base == 610_000_000 and args.n_deals <= 2000
    temps = [float(x.strip()) for x in args.temps.split(",") if x.strip()]
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0_all = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    a100_net, _ = load_deploy_checkpoint(ev.DEFAULT_A100_CKPT, map_location=device)
    avg_net, _ = load_deploy_checkpoint(ev.DEFAULT_HCO_AVG_CKPT, map_location=device)
    v46_net, _ = load_v46_adapter(ev.DEFAULT_V46_CKPT, map_location=device)
    for m in (a100_net, avg_net, v46_net):
        m.eval()
    models = {"a100": a100_net, "hco_avg": avg_net, "v46": v46_net}

    deals = make_deals_v5(args.seed_base, args.n_deals)
    strengths = np.stack([ev._deal_strengths_4(d) for d in deals], axis=0)
    human_bench = sp2._extract_real_middle_human_bench()

    by_temp: dict[str, Any] = {}
    base_2v2_ev: np.ndarray | None = None
    base_solo_ev: np.ndarray | None = None
    base_solo_dl: np.ndarray | None = None

    for ti, temp in enumerate(temps):
        t_key = f"T_{temp:.2f}"
        t0 = time.perf_counter()
        gm_2v2, beh_avg = sp2._run_batched_matchup(
            cpp,
            ["hco_avg", "v46", "hco_avg", "v46"],
            [temp, 0.0, temp, 0.0],
            deals,
            (0, 1),
            models,
            device=device,
            amp_dtype=args.amp_dtype,
            chunk_size=args.chunk_size,
            track_seats=(0, 2),
            rng_seed=20261500 + ti * 31,
        )
        sm_2v2, ra_2v2 = sp2._compute_econ_summary(gm_2v2, strengths, (0, 1), (0, 2))

        gm_solo, beh_p = sp2._run_batched_matchup(
            cpp,
            ["a100", "v46", "hco_avg", "v46"],
            [0.0, 0.0, temp, 0.0],
            deals,
            (0, 1, 2, 3),
            models,
            device=device,
            amp_dtype=args.amp_dtype,
            chunk_size=args.chunk_size,
            track_seats=(2,),
            rng_seed=20261600 + ti * 31,
        )
        sm_solo, ra_solo = sp2._compute_econ_summary(gm_solo, strengths, (0, 1, 2, 3), (0,))
        solo_dl_by_deal = (gm_solo == -4.0).mean(axis=1) * 100.0

        if abs(temp) < 1e-9:
            base_2v2_ev = ra_2v2["deal_ev"].copy()
            base_solo_ev = ra_solo["deal_ev"].copy()
            base_solo_dl = solo_dl_by_deal.copy()

        diff_2v2 = sp2._ci_deal(ra_2v2["deal_ev"] - base_2v2_ev) if base_2v2_ev is not None else None
        diff_solo = sp2._ci_deal(ra_solo["deal_ev"] - base_solo_ev) if base_solo_ev is not None else None
        diff_dl = sp2._ci_deal(solo_dl_by_deal - base_solo_dl) if base_solo_dl is not None else None

        l1_3s = sp2._beh_l1_distance(beh_avg, human_bench["human_3seats"])
        l1_opp = sp2._beh_l1_distance(beh_avg, human_bench["opp_all"])

        by_temp[t_key] = {
            "temp": temp,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hco_avg_2v2_vs_v46": sm_2v2,
            "hco_avg_behavior_2v2": beh_avg,
            "a100_solo_vs_v46": sm_solo,
            "partner_behavior_solo": beh_p,
            "paired_vs_T0": {
                "delta_2v2_ev": diff_2v2,
                "delta_solo_ev": diff_solo,
                "delta_solo_dl_pct": diff_dl,
            },
            "l1_dist_vs_human_3seats": l1_3s,
            "l1_dist_vs_human_opp": l1_opp,
        }
        d2 = diff_2v2["mean"] if diff_2v2 else 0.0
        ds = diff_solo["mean"] if diff_solo else 0.0
        print(
            f"  [Exp1.1 {t_key}] 2v2_vs_V46={sm_2v2['ev']['mean']:+.4f} (dT0={d2:+.4f}, WR={sm_2v2['wr_pct']['mean']:.1f}%) | "
            f"A100_solo={sm_solo['ev']['mean']:+.4f} (dT0={ds:+.4f}, DL={sm_solo['dl_pct']:.1f}%) | "
            f"top1={beh_avg['top1_agree_vs_greedy_pct']:.1f}% ent={beh_avg['mean_sampled_entropy']:.3f} "
            f"pass={beh_avg['fol_pass_pct']:.1f}% bombs={beh_avg['bombs_per_player_game']:.2f} L1={l1_3s:.2f}",
            flush=True,
        )

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed_base": int(args.seed_base),
        "n_deals": int(args.n_deals),
        "temps": temps,
        "elapsed_s": round(time.perf_counter() - t0_all, 2),
        "weights_sha256": {
            "a100": ev._file_sha256(ev.DEFAULT_A100_CKPT),
            "hco_avg": ev._file_sha256(ev.DEFAULT_HCO_AVG_CKPT),
            "v46": ev._file_sha256(ev.DEFAULT_V46_CKPT),
        },
        "real_classic_middle_human_bench": human_bench,
        "by_temperature": by_temp,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[Exp1.1] COMPLETE in {out['elapsed_s']}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
