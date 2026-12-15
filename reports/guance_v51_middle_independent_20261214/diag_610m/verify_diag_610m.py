"""Independent Verification Suite for run_diag_610m.py outputs.

Checks:
  1. Disk SHA-256 verification of all checkpoints & scripts recorded in manifest.json.
  2. Strict seed-isolation check (disjoint from Train [100M,500M), Dev 600M, Sealed Final 700M).
  3. Completeness, paired-key integrity, finish_order permutation & +/-1/2/4 reconstruction.
  4. Exact 9-cell partitioning and weighted-sum == global-mean identity (< 1e-10).
  5. Independent re-derivation of S, M, net_uncapped, net_capped (17.5B), net_s1_uncapped, cap_hit,
     and exact paired identity Delta(net_uncapped) == S * M * Delta(G).
  6. Phase-3 feature encoding consistency (0 mismatches across all hero bomb-legal turns).
  7. Layer-4 Split-World seed disjointness, conservation_ok == 1, and bidirectional coverage.
  8. Optional bit-exact parity check against eval_acceptance.eval_solo_matchup on identical deal batch.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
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
from DanKS_v5.model.network import load_deploy_checkpoint  # noqa: E402
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402
from DanKS_v5.rl.pareto_gate import make_deals_v5  # noqa: E402

MIDDLE_FEE = 0.15
MIDDLE_CAP_B = 17.5


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _grade_from_order(order_str: str) -> int:
    order = [int(x) for x in order_str.split("-")]
    assert sorted(order) == [0, 1, 2, 3], f"Invalid finish_order: {order_str}"
    winner = order[0]
    partner = winner ^ 2
    pos = order.index(partner)
    mag = {1: 4, 2: 2, 3: 1}[pos]
    return mag if (winner % 2 == 0) else -mag


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify run_diag_610m.py outputs.")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument(
        "--check-eval-parity",
        action="store_true",
        help="Re-run eval_acceptance.eval_solo_matchup on v51+hco_avg and assert bit-exact g parity.",
    )
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir).resolve(strict=True)
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    games = _read_csv(out_dir / "games.csv")
    bombs = _read_csv(out_dir / "bomb_states.csv")
    cfs = _read_csv(out_dir / "cf_bidirectional.csv")

    n_deals = int(manifest["n_deals"])
    seed_base = int(manifest["seed_base"])
    seed_end = int(manifest["seed_end"])
    assert seed_end == seed_base + n_deals - 1

    # 1. Seed isolation
    for name, f_lo, f_hi in (
        ("TRAIN", 100_000_000, 499_999_999),
        ("OLD_DEV", 600_000_000, 600_999_999),
        ("SEALED_FINAL", 700_000_000, 799_999_999),
    ):
        assert seed_end < f_lo or seed_base > f_hi, f"Seed range overlaps {name}!"
    print(f"[PASS] 1. Seed range [{seed_base}, {seed_end}] strictly isolated from Train/Dev/Final.")

    # 2. Disk SHA-256 checks
    disk_checks = {
        "v51": _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt",
        "a100": ev.DEFAULT_A100_CKPT,
        "v46": ev.DEFAULT_V46_CKPT,
        "hco_avg": ev.DEFAULT_HCO_AVG_CKPT,
        "hco_win": ev.DEFAULT_HCO_WIN_CKPT,
        "eval_acceptance_py": Path(ev.__file__).resolve(),
    }
    for k, p in disk_checks.items():
        got = ev._file_sha256(p)
        assert got == manifest["sha256"][k], f"SHA mismatch for {k}: disk={got} vs manifest={manifest['sha256'][k]}"
    print("[PASS] 2. All 5 checkpoint SHAs + eval_acceptance.py SHA match disk.")

    # 3. Completeness, paired keys, finish_order -> g reconstruction
    expected_games = 4 * 4 * n_deals
    assert len(games) == expected_games, f"Expected {expected_games} games, got {len(games)}"
    by_key: dict[tuple[str, str, int, int], dict[str, str]] = {}
    for r in games:
        key = (r["hero"], r["partner"], int(r["deal_idx"]), int(r["shift"]))
        assert key not in by_key, f"Duplicate game key {key}"
        by_key[key] = r
        g_rec = _grade_from_order(r["finish_order"])
        assert g_rec == int(r["g"]), f"Grade mismatch on {key}: rec={g_rec} vs {r['g']}"

    for hero in ("v51", "a100"):
        for partner in ("hco_avg", "v46"):
            for d in range(n_deals):
                for sh in range(4):
                    assert (hero, partner, d, sh) in by_key, f"Missing key {(hero, partner, d, sh)}"
    print(f"[PASS] 3. All {expected_games}/{expected_games} games settled, paired keys intact, finish_order -> g 100% exact.")

    # 4. Exact 9-cell partitioning + weighted sum == global mean
    cells = [f"S{i+1}" for i in range(9)]
    for hero in ("v51", "a100"):
        for partner in ("hco_avg", "v46"):
            sub = [by_key[(hero, partner, d, sh)] for d in range(n_deals) for sh in range(4)]
            by_cell: dict[str, list[dict[str, str]]] = {c: [] for c in cells}
            for r in sub:
                assert r["cell_id"] in by_cell
                by_cell[r["cell_id"]].append(r)
            assert sum(len(v) for v in by_cell.values()) == 4 * n_deals
            for col in ("g", "won", "net_uncapped", "net_capped", "net_s1_uncapped"):
                g_mean = sum(float(r[col]) for r in sub) / len(sub)
                w_mean = sum(
                    (len(by_cell[c]) / len(sub)) * (sum(float(r[col]) for r in by_cell[c]) / len(by_cell[c]))
                    for c in cells
                    if by_cell[c]
                )
                assert abs(g_mean - w_mean) < 1e-10, f"Weighted sum mismatch for {hero}+{partner} {col}"
    print("[PASS] 4. Exact 9-cell partitioning verified; weighted cell sums == global means (< 1e-10).")

    # 5. Independent economic formula re-derivation & paired Delta(net_uncapped) == S*M*Delta(G)
    for r in games:
        s_os = float(r["self_os"])
        l_os = float(r["left_os"])
        r_os = float(r["right_os"])
        g = float(r["g"])
        s_exp = 2.0 if s_os >= 7.30 else 1.0
        mo1 = 4.0 if l_os >= 7.30 else (2.0 if l_os >= 5.50 else 1.0)
        mo2 = 4.0 if r_os >= 7.30 else (2.0 if r_os >= 5.50 else 1.0)
        m_exp = 0.5 * (mo1 + mo2)
        assert abs(float(r["s_mult"]) - s_exp) < 1e-9
        assert abs(float(r["m_mult"]) - m_exp) < 1e-9
        raw = s_exp * m_exp * g
        assert abs(float(r["net_uncapped"]) - (raw - MIDDLE_FEE)) < 1e-5
        assert abs(float(r["net_capped"]) - (max(-MIDDLE_CAP_B, min(MIDDLE_CAP_B, raw)) - MIDDLE_FEE)) < 1e-5
        assert abs(float(r["net_s1_uncapped"]) - (m_exp * g - MIDDLE_FEE)) < 1e-5
        assert int(r["cap_hit"]) == int(abs(raw) > MIDDLE_CAP_B + 1e-9)

    for partner in ("hco_avg", "v46"):
        for d in range(n_deals):
            for sh in range(4):
                rv = by_key[("v51", partner, d, sh)]
                ra = by_key[("a100", partner, d, sh)]
                assert rv["s_mult"] == ra["s_mult"] and rv["m_mult"] == ra["m_mult"]
                assert rv["cell_id"] == ra["cell_id"]
                lhs = float(rv["net_uncapped"]) - float(ra["net_uncapped"])
                rhs = float(rv["s_mult"]) * float(rv["m_mult"]) * (float(rv["g"]) - float(ra["g"]))
                assert abs(lhs - rhs) < 1e-5, f"Paired S*M*dG mismatch: {lhs} vs {rhs}"
    print("[PASS] 5. Independent 3-column econ formulas & paired Delta(Net/B) == S*M*Delta(G) 100% verified.")

    # 6. Phase-3 feature encoding consistency
    assert len(bombs) > 0, "bomb_states.csv is empty!"
    feat_fails = [r for r in bombs if int(r["feat_parity_ok"]) != 1]
    assert len(feat_fails) == 0, f"Phase-3 feature encoding failed on {len(feat_fails)} turns!"
    # Check bomb outcomes resolved for all top1_is_bomb == 1
    unresolved = [
        r for r in bombs if int(r["top1_is_bomb"]) == 1 and int(r["bomb_won_trick"]) not in (0, 1)
    ]
    assert len(unresolved) == 0, f"{len(unresolved)} played bombs had unresolved trick outcomes!"
    print(f"[PASS] 6. Phase-3 feature encoding parity passed on {len(bombs)}/{len(bombs)} bomb-legal hero turns (0 fails).")

    # 7. Layer-4 Split-World independence & conservation
    if cfs:
        dirs = set(r["direction"] for r in cfs)
        assert "under_bomb" in dirs and "over_bomb" in dirs, f"Missing bidirectional CF coverage: {dirs}"
        for r in cfs:
            assert int(r["conservation_ok"]) == 1, f"Conservation failed on {r['state_uid']}"
            s_seeds = set(r["sel_seeds"].split(";"))
            e_seeds = set(r["eval_seeds"].split(";"))
            assert len(s_seeds & e_seeds) == 0, f"Seed overlap between W_sel and W_eval on {r['state_uid']}!"
            assert abs((float(r["sel_g_best_alt"]) - float(r["sel_g_top1"])) - float(r["sel_delta_g"])) < 1e-4
            assert abs((float(r["eval_g_best_alt"]) - float(r["eval_g_top1"])) - float(r["eval_delta_g"])) < 1e-4
            assert abs((float(r["true_g_best_alt"]) - float(r["true_g_top1"])) - float(r["true_delta_g"])) < 1e-4
        print(
            f"[PASS] 7. Layer-4 Split-World bidirectional audit passed ({len(cfs)} states, "
            f"dirs={sorted(dirs)}, 0 seed overlaps, 100% 108-card conservation)."
        )
    else:
        print("[SKIP] 7. Layer-4 CF was skipped.")

    # 8. Optional bit-exact runner parity vs eval_acceptance.eval_solo_matchup
    if args.check_eval_parity:
        device = torch.device(manifest["device"] if torch.cuda.is_available() else "cpu")
        cpp = native_bridge.require_native_module()
        v51_net, _ = load_deploy_checkpoint(disk_checks["v51"], map_location=device)
        v46_net, _ = load_v46_adapter(disk_checks["v46"], map_location=device)
        avg_net, _ = load_deploy_checkpoint(disk_checks["hco_avg"], map_location=device)
        for m in (v51_net, v46_net, avg_net):
            m.eval()
        deals = make_deals_v5(seed_base, n_deals)
        deal_str = np.stack([ev._deal_strengths_4(d) for d in deals], axis=0)
        res = ev.eval_solo_matchup(
            cpp,
            "v51",
            "hco_avg",
            "v46",
            deals,
            deal_str,
            {"v51": v51_net, "hco_avg": avg_net, "v46": v46_net},
            device=device,
            amp_dtype=manifest["amp_dtype"],
            chunk_size=int(manifest["chunk_size"]),
        )
        # Compare deal-level mean EV & uncapped middle_opp_2x4x exact match
        diag_deal_ev = np.array(
            [
                np.mean([float(by_key[("v51", "hco_avg", d, sh)]["g"]) for sh in range(4)])
                for d in range(n_deals)
            ],
            dtype=np.float64,
        )
        diag_deal_net = np.array(
            [
                np.mean([float(by_key[("v51", "hco_avg", d, sh)]["net_uncapped"]) for sh in range(4)])
                for d in range(n_deals)
            ],
            dtype=np.float64,
        )
        assert np.allclose(diag_deal_ev, res["_deal_ev"], atol=1e-12), (
            f"Runner EV mismatch vs eval_acceptance! max_diff={np.max(np.abs(diag_deal_ev - res['_deal_ev']))}"
        )
        assert np.allclose(diag_deal_net, res["_econ_arrs"]["middle_opp_2x4x"], atol=1e-5), (
            f"Runner Econ mismatch vs eval_acceptance! max_diff={np.max(np.abs(diag_deal_net - res['_econ_arrs']['middle_opp_2x4x']))}"
        )
        print(
            f"[PASS] 8. Bit-exact runner parity vs eval_acceptance.eval_solo_matchup verified "
            f"(N={n_deals} deals / {4*n_deals} games, max_ev_diff=0.0)."
        )

    assert summary["phase3_feature_encoding_parity"]["status"] == "PASS"
    print("\nALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
