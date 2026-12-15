"""DanKS NEXT Unified Paired Acceptance Evaluator (Dual & Solo, Pure EV + Dynamic Net Beans).

Design principles:
  - Strict physical seed isolation:
      * dev   : seed_base = 600_000_000 (disjoint from Train [100M, 500M))
      * final : seed_base = 700_000_000 (run ONCE prior to promotion)
  - Exact mirrored CRN pairing:
      * Dual : 2 rotations (shift in {0, 1}) with fixed team seats [0, 2]
      * Solo : 4 rotations (shift in {0, 1, 2, 3}) with candidate at seat 0,
               paired deal-by-deal against frozen A100 on the exact same deals
  - Deal-clustered two-sided 95% CIs (never treating mirrored games as independent)
  - Dual reporting on every matchup:
      * Pure card-play grade EV: E[G] (1:2:4)
      * Dynamic multi-scenario net bean EV: E[Net/B] (Entry & Middle fees + doubling models)
  - Single unambiguous significance rule: two-sided 95% CI lower bound > 0
  - Strict 3-state verdict: PROMOTE / REJECT / INCONCLUSIVE
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4] if len(_THIS_FILE.parents) > 4 else _V5_ROOT
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.model.fabledan_gpu import (  # noqa: E402
    BatchedTorchFableModel,
    _resolve_default_fabledan_weights,
)
from DanKS_v5.model.network import load_deploy_checkpoint  # noqa: E402
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl.pareto_gate import (  # noqa: E402
    make_deals_v5,
    opening_strength_from_h54,
    run_batched_policy_tables_v5,
)

SPLIT_SEED_BASE: dict[str, int] = {
    "dev": 600_000_000,
    "final": 700_000_000,
}

DEFAULT_A100_CKPT = _REPO_ROOT / "runs/v50_final_eval/r4_ckpts/r4_i03_a100_exact.pt"
DEFAULT_V46_CKPT = _REPO_ROOT / "runs/v46_cf_pi_eval/v46_r2_iter03_best_cand.pt"
DEFAULT_HCO_AVG_CKPT = _REPO_ROOT / "runs/v50_final_eval/ckpts/v5_hco_room_avg_deploy.pt"
DEFAULT_HCO_WIN_CKPT = _REPO_ROOT / "runs/v50_final_eval/ckpts/v5_hco_winner_deploy.pt"


def _file_sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _deal_strengths_4(deal: dict[str, Any]) -> np.ndarray:
    """Compute opening_strength for each base dealt seat 0..3."""
    lvl_idx = int(deal["lvl_idx"])
    dealt = deal["dealt"]
    out = np.empty(4, dtype=np.float64)
    for s in range(4):
        h54 = np.zeros(54, dtype=np.int32)
        for c in dealt[s]:
            h54[int(c)] += 1
        out[s] = float(opening_strength_from_h54(h54, lvl_idx))
    return out


def _mult_for_scenario(strengths_seat: np.ndarray, scenario: str, seat: int) -> tuple[float, float]:
    """Return (m_self, m_opp_avg) for a given seat (0..3) under a doubling scenario."""
    s_self = float(strengths_seat[seat])
    s_o1 = float(strengths_seat[(seat + 1) % 4])
    s_o2 = float(strengths_seat[(seat + 3) % 4])
    if scenario == "no_double":
        return 1.0, 1.0
    if scenario == "sym_sel_2x":
        m_self = 2.0 if s_self >= 7.30 else 1.0
        m_o1 = 2.0 if s_o1 >= 7.30 else 1.0
        m_o2 = 2.0 if s_o2 >= 7.30 else 1.0
        return m_self, 0.5 * (m_o1 + m_o2)
    if scenario == "middle_opp_2x4x":
        m_self = 2.0 if s_self >= 7.30 else 1.0
        m_o1 = 4.0 if s_o1 >= 7.30 else (2.0 if s_o1 >= 5.50 else 1.0)
        m_o2 = 4.0 if s_o2 >= 7.30 else (2.0 if s_o2 >= 5.50 else 1.0)
        return m_self, 0.5 * (m_o1 + m_o2)
    raise ValueError(f"Unknown economic scenario: {scenario!r}")


def _ci_stats(deal_vals: np.ndarray) -> dict[str, float | list[float]]:
    n = int(len(deal_vals))
    mean = float(np.mean(deal_vals))
    sd = float(np.std(deal_vals, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    return {
        "n_deals": n,
        "mean": round(mean, 5),
        "sd_deal": round(sd, 5),
        "se": round(se, 5),
        "ci95": [round(mean - 1.96 * se, 5), round(mean + 1.96 * se, 5)],
    }


def _econ_from_game_matrix(
    g_mat: np.ndarray,
    deal_base_strengths: np.ndarray,
    shifts: tuple[int, ...],
    eval_seats: tuple[int, ...],
) -> dict[str, dict[str, Any]]:
    """Compute deal-clustered Net/B under standard Entry/Middle doubling scenarios.

    For seat ``s`` under ``seat_shift = shift``, its dealt hand came from
    ``src_seat = (s + 4 - shift) % 4`` (exact match to ``fast_table.cpp:166``).
    """
    n_deals = g_mat.shape[0]
    configs = (
        ("entry_no_double", "no_double", 0.10),
        ("entry_sym_2x", "sym_sel_2x", 0.10),
        ("middle_sym_2x", "sym_sel_2x", 0.15),
        ("middle_opp_2x4x", "middle_opp_2x4x", 0.15),
    )
    out: dict[str, dict[str, Any]] = {}
    for name, scen, fee in configs:
        deal_per_seat = np.empty(n_deals, dtype=np.float64)
        for i in range(n_deals):
            base_str = deal_base_strengths[i]
            rot_vals = []
            for r_idx, shift in enumerate(shifts):
                # Map seat -> base dealt strength
                seat_str = np.array([base_str[(s + 4 - shift) % 4] for s in range(4)], dtype=np.float64)
                g = float(g_mat[i, r_idx])
                seat_nets = []
                for seat in eval_seats:
                    ms, mo = _mult_for_scenario(seat_str, scen, seat)
                    seat_nets.append(ms * mo * g - fee)
                rot_vals.append(float(np.mean(seat_nets)))
            deal_per_seat[i] = float(np.mean(rot_vals))
        out[name] = {
            "per_seat": _ci_stats(deal_per_seat),
            "per_seat_arr": deal_per_seat,
        }
        if len(eval_seats) == 2:
            out[name]["team_total"] = _ci_stats(2.0 * deal_per_seat)
    return out


def eval_dual_matchup(
    cpp: Any,
    team0_key: str,
    team1_key: str,
    deals: list[dict[str, Any]],
    deal_strengths: np.ndarray,
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str = "auto",
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Run exact 2-rotation mirrored 2v2 evaluation (team0 at seats 0,2 vs team1 at 1,3)."""
    shifts = (0, 1)
    tables = []
    pols = []
    for d in deals:
        for shift in shifts:
            t = cpp.FastTable(512)
            t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], shift)
            tables.append(t)
            pols.append([team0_key, team1_key, team0_key, team1_key])

    t0 = time.perf_counter()
    run_batched_policy_tables_v5(
        tables, pols, models, device=device, amp_dtype=amp_dtype, chunk_size=chunk_size
    )
    elapsed_s = time.perf_counter() - t0

    n = len(deals)
    g_mat = np.empty((n, 2), dtype=np.float64)
    for i in range(n):
        g_mat[i, 0] = float(tables[2 * i].bean_mult[0])
        g_mat[i, 1] = float(tables[2 * i + 1].bean_mult[0])

    deal_ev = g_mat.mean(axis=1)
    deal_wr = (g_mat > 0).mean(axis=1) * 100.0
    econ = _econ_from_game_matrix(g_mat, deal_strengths, shifts=shifts, eval_seats=(0, 2))
    return {
        "lineup": f"{team0_key}+{team0_key} vs {team1_key}+{team1_key}",
        "n_deals": n,
        "n_games": 2 * n,
        "elapsed_s": round(elapsed_s, 2),
        "ev": _ci_stats(deal_ev),
        "wr_pct": _ci_stats(deal_wr),
        "dw_pct": round(float((g_mat == 4).mean() * 100.0), 2),
        "dl_pct": round(float((g_mat == -4).mean() * 100.0), 2),
        "econ": {k: {ek: ev for ek, ev in v.items() if ek != "per_seat_arr"} for k, v in econ.items()},
        "_deal_ev": deal_ev,
        "_econ_arrs": {k: v["per_seat_arr"] for k, v in econ.items()},
    }


def eval_solo_matchup(
    cpp: Any,
    hero_key: str,
    partner_key: str,
    opp_key: str,
    deals: list[dict[str, Any]],
    deal_strengths: np.ndarray,
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str = "auto",
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Run exact 4-rotation mirrored 1v3 Solo evaluation (hero at seat 0)."""
    shifts = (0, 1, 2, 3)
    tables = []
    pols = []
    for d in deals:
        for shift in shifts:
            t = cpp.FastTable(512)
            t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], shift)
            tables.append(t)
            pols.append([hero_key, opp_key, partner_key, opp_key])

    t0 = time.perf_counter()
    run_batched_policy_tables_v5(
        tables, pols, models, device=device, amp_dtype=amp_dtype, chunk_size=chunk_size
    )
    elapsed_s = time.perf_counter() - t0

    n = len(deals)
    g_mat = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        for r in range(4):
            g_mat[i, r] = float(tables[4 * i + r].bean_mult[0])

    deal_ev = g_mat.mean(axis=1)
    deal_wr = (g_mat > 0).mean(axis=1) * 100.0
    econ = _econ_from_game_matrix(g_mat, deal_strengths, shifts=shifts, eval_seats=(0,))
    return {
        "lineup": f"{hero_key}+{partner_key} vs {opp_key}+{opp_key}",
        "n_deals": n,
        "n_games": 4 * n,
        "elapsed_s": round(elapsed_s, 2),
        "ev": _ci_stats(deal_ev),
        "wr_pct": _ci_stats(deal_wr),
        "dw_pct": round(float((g_mat == 4).mean() * 100.0), 2),
        "dl_pct": round(float((g_mat == -4).mean() * 100.0), 2),
        "econ": {k: {ek: ev for ek, ev in v.items() if ek != "per_seat_arr"} for k, v in econ.items()},
        "_deal_ev": deal_ev,
        "_econ_arrs": {k: v["per_seat_arr"] for k, v in econ.items()},
    }


def _strip_private(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_strip_private(v) for v in obj]
    return obj


def _paired_diff_summary(a_res: dict[str, Any], b_res: dict[str, Any]) -> dict[str, Any]:
    ev_diff = _ci_stats(a_res["_deal_ev"] - b_res["_deal_ev"])
    econ_diff = {
        k: _ci_stats(a_res["_econ_arrs"][k] - b_res["_econ_arrs"][k])
        for k in a_res["_econ_arrs"]
    }
    return {"delta_ev": ev_diff, "delta_econ_per_seat": econ_diff}


def classify_primary_ev(ci_low: float, ci_high: float) -> str:
    """Gate 1: Pure card-play EV vs baseline (two-sided 95% CI)."""
    if ci_low > 0.0:
        return "PASS"
    if ci_high < 0.0:
        return "FAIL"
    return "INCONCLUSIVE"


def classify_noninf_guardrail(ci_low: float, ci_high: float, eps: float) -> str:
    """Gate 2: True 3-state non-inferiority check (never conflates wide CI with confirmed regression)."""
    if ci_low > -eps:
        return "PASS"
    if ci_high < -eps:
        return "FAIL"
    return "INCONCLUSIVE"


def classify_entry_econ_delta(mean: float, ci_high: float) -> str:
    """Gate 3a: Primary room (Entry sym_2x) paired ΔNet vs baseline on common opponents."""
    if ci_high < 0.0:
        return "FAIL"
    if mean > 0.0:
        return "PASS"
    return "INCONCLUSIVE"


def classify_stress_econ_delta(ci_high: float) -> str:
    """Gate 3b: Middle-room high-multiplier stress check (reject only on confirmed deterioration)."""
    return "FAIL" if ci_high < 0.0 else "PASS"


def decide_acceptance_verdict(gates: dict[str, str]) -> tuple[str, list[str], list[str]]:
    """Gate 4: Strict 3-state verdict (PROMOTE / REJECT / INCONCLUSIVE)."""
    fails = [k for k, v in gates.items() if v == "FAIL"]
    inconclusives = [k for k, v in gates.items() if v == "INCONCLUSIVE"]
    if fails:
        return "REJECT", fails, inconclusives
    if gates and not inconclusives and all(v == "PASS" for v in gates.values()):
        return "PROMOTE", fails, inconclusives
    return "INCONCLUSIVE", fails, inconclusives


def _annotate_absolute_profitability(econ_dict: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scen, val in econ_dict.items():
        ps = val["per_seat"]
        out[scen] = {
            "per_seat_mean": ps["mean"],
            "per_seat_ci95": ps["ci95"],
            "statistically_profitable": bool(float(ps["ci95"][0]) > 0.0),
        }
    return out


def validate_and_acquire_final_lock(
    lock_path: Path,
    *,
    mode: str,
    cand_sha: str,
    base_sha: str,
    seed_base: int,
    n_deals: int,
    guard_deals: int,
    guardrails_enabled: bool,
) -> dict[str, Any]:
    """Enforce single-use pre-registered Final-Test lock file."""
    if not guardrails_enabled:
        raise ValueError("Final-Test (--split final) requires --with-guardrails.")
    if not lock_path.is_file():
        raise FileNotFoundError(
            f"Final-Test requires an existing pre-registered lock file (--final-lock-file): {lock_path}"
        )
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    status = str(lock.get("status", "")).upper()
    if status == "COMPLETED":
        raise RuntimeError(
            f"Final-Test lock {lock_path} is already COMPLETED (verdict={lock.get('verdict')}); "
            "refusing to re-run or overwrite locked Final-Test."
        )
    if status not in ("LOCKED", "RUNNING"):
        raise ValueError(f"Unsupported Final-Test lock status={status!r} in {lock_path}")

    expected_pairs = [
        ("mode", mode),
        ("candidate_sha256", cand_sha),
        ("baseline_sha256", base_sha),
        ("split", "final"),
        ("seed_base", int(seed_base)),
        ("n_deals", int(n_deals)),
        ("guardrail_deals", int(guard_deals)),
        ("guardrails_enabled", True),
    ]
    for key, actual in expected_pairs:
        if lock.get(key) != actual:
            raise ValueError(
                f"Final-Test lock mismatch on {key!r}: lock={lock.get(key)!r} vs run={actual!r}"
            )

    lock["status"] = "RUNNING"
    lock["started_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return lock


def finalize_final_lock(lock_path: Path, lock: dict[str, Any], *, verdict: str, out_json: str) -> None:
    lock["status"] = "COMPLETED"
    lock["completed_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lock["verdict"] = verdict
    if out_json:
        lock["out_json"] = str(out_json)
    lock_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DanKS NEXT Unified Paired Acceptance Evaluator (Dual & Solo)."
    )
    parser.add_argument("--cand-ckpt", type=str, required=True, help="Candidate deploy checkpoint (.pt).")
    parser.add_argument("--a100-ckpt", type=str, default=str(DEFAULT_A100_CKPT), help="Frozen A100 baseline (.pt).")
    parser.add_argument("--v46-ckpt", type=str, default=str(DEFAULT_V46_CKPT))
    parser.add_argument("--hco-avg-ckpt", type=str, default=str(DEFAULT_HCO_AVG_CKPT))
    parser.add_argument("--hco-win-ckpt", type=str, default=str(DEFAULT_HCO_WIN_CKPT))
    parser.add_argument("--fabledan-weights", type=str, default="", help="Optional explicit fabledan_weights.npz path.")
    parser.add_argument("--mode", type=str, choices=("dual", "solo"), required=True)
    parser.add_argument("--split", type=str, choices=("dev", "final"), default="dev")
    parser.add_argument("--n-deals", type=int, default=0, help="0 = default (1000 dev / 2500 final).")
    parser.add_argument(
        "--with-guardrails",
        action="store_true",
        help="Also run paired third-party guardrails (V4.6, HCO-RoomAvg, FableDan).",
    )
    parser.add_argument("--guardrail-deals", type=int, default=0, help="0 = use --n-deals (or cap 500 on dev).")
    parser.add_argument("--noninf-eps", type=float, default=0.10, help="Guardrail non-inferiority margin.")
    parser.add_argument("--fabledan-min-wr", type=float, default=72.0, help="Minimum FableDan 2v2 WR pct.")
    parser.add_argument(
        "--final-lock-file",
        type=str,
        default="",
        help="Required pre-registered lock JSON file when --split final.",
    )
    parser.add_argument("--amp-dtype", type=str, default="auto")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-json", type=str, default="", help="Optional output JSON path.")
    args = parser.parse_args(argv)

    seed_base = SPLIT_SEED_BASE[args.split]
    n_deals = int(args.n_deals) if int(args.n_deals) > 0 else (1000 if args.split == "dev" else 2500)
    guard_n = int(args.guardrail_deals) if int(args.guardrail_deals) > 0 else (min(n_deals, 500) if args.split == "dev" else n_deals)

    cand_path = Path(args.cand_ckpt).expanduser().resolve(strict=True)
    a100_path = Path(args.a100_ckpt).expanduser().resolve(strict=True)
    cand_sha = _file_sha256(cand_path)
    a100_sha = _file_sha256(a100_path)

    lock_path: Path | None = None
    lock_state: dict[str, Any] | None = None
    if args.split == "final":
        if not args.final_lock_file:
            raise ValueError("--split final requires --final-lock-file <pre-registered lock.json>.")
        lock_path = Path(args.final_lock_file).expanduser().resolve()
        lock_state = validate_and_acquire_final_lock(
            lock_path,
            mode=args.mode,
            cand_sha=cand_sha,
            base_sha=a100_sha,
            seed_base=seed_base,
            n_deals=n_deals,
            guard_deals=guard_n,
            guardrails_enabled=bool(args.with_guardrails),
        )
        print(
            f"[FINAL-LOCK] Verified and acquired {lock_path} "
            f"(candidate={lock_state.get('candidate')}, N={n_deals}, guard_N={guard_n}).",
            flush=True,
        )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    cand_net, _ = load_deploy_checkpoint(cand_path, map_location=device)
    a100_net, _ = load_deploy_checkpoint(a100_path, map_location=device)
    cand_net.eval()
    a100_net.eval()
    models: dict[str, Any] = {"cand": cand_net, "a100": a100_net}

    v46_path = Path(args.v46_ckpt).expanduser().resolve() if args.v46_ckpt else None
    avg_path = Path(args.hco_avg_ckpt).expanduser().resolve() if args.hco_avg_ckpt else None
    win_path = Path(args.hco_win_ckpt).expanduser().resolve() if args.hco_win_ckpt else None

    need_v46 = bool(args.with_guardrails or args.mode == "solo")
    need_avg = bool(args.with_guardrails or args.mode == "solo")
    need_win = bool(args.mode == "solo")
    need_fable = bool(args.with_guardrails)

    if need_v46:
        assert v46_path is not None and v46_path.is_file(), f"Missing v46_ckpt: {v46_path}"
        v46_net, _ = load_v46_adapter(v46_path, map_location=device)
        v46_net.eval()
        models["v46"] = v46_net
    if need_avg:
        assert avg_path is not None and avg_path.is_file(), f"Missing hco_avg_ckpt: {avg_path}"
        avg_net, _ = load_deploy_checkpoint(avg_path, map_location=device)
        avg_net.eval()
        models["hco_avg"] = avg_net
    if need_win:
        assert win_path is not None and win_path.is_file(), f"Missing hco_win_ckpt: {win_path}"
        win_net, _ = load_deploy_checkpoint(win_path, map_location=device)
        win_net.eval()
        models["hco_win"] = win_net
    if need_fable:
        fb_w = (
            str(Path(args.fabledan_weights).expanduser().resolve(strict=True))
            if args.fabledan_weights
            else _resolve_default_fabledan_weights()
        )
        fb_net = BatchedTorchFableModel.from_npz(fb_w, device=device)
        models["fabledan"] = fb_net

    deals = make_deals_v5(seed_base, n_deals)
    deal_strengths = np.stack([_deal_strengths_4(d) for d in deals], axis=0)
    guard_deals = deals[:guard_n]
    guard_strengths = deal_strengths[:guard_n]

    t_all = time.perf_counter()
    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": args.mode,
        "split": args.split,
        "seed_base": seed_base,
        "n_deals": n_deals,
        "guardrail_deals": guard_n if args.with_guardrails else 0,
        "weights": {
            "cand": {"path": str(cand_path), "sha256": cand_sha},
            "a100": {"path": str(a100_path), "sha256": a100_sha},
        },
        "guardrails": {},
        "economics": {},
    }

    gates: dict[str, str] = {}

    if args.mode == "dual":
        primary_res = eval_dual_matchup(
            cpp, "cand", "a100", deals, deal_strengths, models, device=device, amp_dtype=args.amp_dtype
        )
        report["primary"] = _strip_private(primary_res)
        prim_ev = primary_res["ev"]
        ci_low, ci_high = float(prim_ev["ci95"][0]), float(prim_ev["ci95"][1])
        gates["gate1_primary_ev"] = classify_primary_ev(ci_low, ci_high)
        print(
            f"[PRIMARY DUAL {args.split} N={n_deals}] cand vs a100 | "
            f"EV={prim_ev['mean']:+.4f}±{prim_ev['se']:.4f} CI95={prim_ev['ci95']} "
            f"WR={primary_res['wr_pct']['mean']:.2f}% DW={primary_res['dw_pct']:.2f}% DL={primary_res['dl_pct']:.2f}% "
            f"-> {gates['gate1_primary_ev']} | {primary_res['elapsed_s']}s",
            flush=True,
        )
        # Informational only: direct H2H gross return vs A100 (NOT used as net-bean promotion criterion)
        report["economics"]["h2h_info_only_per_seat"] = _annotate_absolute_profitability(primary_res["econ"])

        if args.with_guardrails:
            econ_keys = ("entry_no_double", "entry_sym_2x", "middle_sym_2x", "middle_opp_2x4x")
            common_opp_delta_econ: dict[str, list[np.ndarray]] = {ek: [] for ek in econ_keys}
            abs_prof_by_opp: dict[str, Any] = {}

            for opp_key in ("v46", "hco_avg"):
                c_r = eval_dual_matchup(
                    cpp, "cand", opp_key, guard_deals, guard_strengths, models, device=device, amp_dtype=args.amp_dtype
                )
                a_r = eval_dual_matchup(
                    cpp, "a100", opp_key, guard_deals, guard_strengths, models, device=device, amp_dtype=args.amp_dtype
                )
                diff = _paired_diff_summary(c_r, a_r)
                d_ev = diff["delta_ev"]
                g_status = classify_noninf_guardrail(
                    float(d_ev["ci95"][0]), float(d_ev["ci95"][1]), float(args.noninf_eps)
                )
                gates[f"gate2_guard_vs_{opp_key}"] = g_status
                report["guardrails"][f"vs_{opp_key}"] = {
                    "cand": _strip_private(c_r),
                    "a100": _strip_private(a_r),
                    "paired_cand_minus_a100": diff,
                    "status": g_status,
                }
                abs_prof_by_opp[f"vs_{opp_key}"] = {
                    "cand": _annotate_absolute_profitability(c_r["econ"]),
                    "a100": _annotate_absolute_profitability(a_r["econ"]),
                }
                for ek in econ_keys:
                    common_opp_delta_econ[ek].append(c_r["_econ_arrs"][ek] - a_r["_econ_arrs"][ek])
                print(
                    f"  [GUARD vs_{opp_key:7s} N={guard_n}] cand={c_r['ev']['mean']:+.4f} a100={a_r['ev']['mean']:+.4f} "
                    f"diff={d_ev['mean']:+.4f} CI95={d_ev['ci95']} -> {g_status}",
                    flush=True,
                )

            # Paired FableDan check (business floor WR >= 72% + paired cand vs a100 reference)
            fb_c = eval_dual_matchup(
                cpp, "cand", "fabledan", guard_deals, guard_strengths, models, device=device, amp_dtype=args.amp_dtype
            )
            fb_a = eval_dual_matchup(
                cpp, "a100", "fabledan", guard_deals, guard_strengths, models, device=device, amp_dtype=args.amp_dtype
            )
            fb_diff = _paired_diff_summary(fb_c, fb_a)
            fb_wr = float(fb_c["wr_pct"]["mean"])
            fb_status = "PASS" if fb_wr >= float(args.fabledan_min_wr) else "FAIL"
            gates["gate2_guard_fabledan_floor"] = fb_status
            report["guardrails"]["vs_fabledan"] = {
                "cand": _strip_private(fb_c),
                "a100": _strip_private(fb_a),
                "paired_cand_minus_a100": fb_diff,
                "status": fb_status,
            }
            print(
                f"  [GUARD vs_fabledan N={guard_n}] cand WR={fb_wr:.2f}% CI95={fb_c['wr_pct']['ci95']} "
                f"(a100 WR={fb_a['wr_pct']['mean']:.2f}%, ΔEV={fb_diff['delta_ev']['mean']:+.4f} "
                f"CI95={fb_diff['delta_ev']['ci95']}) -> {fb_status}",
                flush=True,
            )

            # Gate 3: Common-opponent (50% V4.6 + 50% HCO-Avg) deal-clustered paired ΔNet + separate absolute E[Net]
            pooled_dnet = {
                ek: _ci_stats(np.mean(np.stack(arrs, axis=0), axis=0))
                for ek, arrs in common_opp_delta_econ.items()
            }
            ent_d = pooled_dnet["entry_sym_2x"]
            mid_d = pooled_dnet["middle_opp_2x4x"]
            gates["gate3_entry_delta_net"] = classify_entry_econ_delta(
                float(ent_d["mean"]), float(ent_d["ci95"][1])
            )
            gates["gate3_middle_stress_risk"] = classify_stress_econ_delta(float(mid_d["ci95"][1]))
            report["economics"]["common_opp_pooled_delta_net_per_seat"] = {
                "opponents": ["v46", "hco_avg"],
                "weights": [0.5, 0.5],
                "scenarios": pooled_dnet,
            }
            report["economics"]["absolute_net_profitability"] = abs_prof_by_opp
            print(
                f"  [ECON POOLED ΔNet (V4.6+HCO-Avg)/2] "
                f"entry_sym_2x={ent_d['mean']:+.4f} CI95={ent_d['ci95']} ({gates['gate3_entry_delta_net']}) | "
                f"middle_opp_2x4x={mid_d['mean']:+.4f} CI95={mid_d['ci95']} ({gates['gate3_middle_stress_risk']})",
                flush=True,
            )
        else:
            gates["gate3_entry_delta_net"] = "INCONCLUSIVE"
    else:
        # Solo 1v3 paired comparison across 4 balanced partner/opp slices on exact same deals
        slices = (
            ("pAvg_oAvg", "hco_avg", "hco_avg"),
            ("pWin_oWin", "hco_win", "hco_win"),
            ("pV46_oV46", "v46", "v46"),
            ("pAvg_oV46", "hco_avg", "v46"),
        )
        per_slice = {}
        diff_ev_stack = []
        diff_econ_stacks: dict[str, list[np.ndarray]] = {
            k: [] for k in ("entry_no_double", "entry_sym_2x", "middle_sym_2x", "middle_opp_2x4x")
        }
        abs_prof_by_slice: dict[str, Any] = {}
        for s_name, p_k, o_k in slices:
            c_r = eval_solo_matchup(
                cpp, "cand", p_k, o_k, deals, deal_strengths, models, device=device, amp_dtype=args.amp_dtype
            )
            a_r = eval_solo_matchup(
                cpp, "a100", p_k, o_k, deals, deal_strengths, models, device=device, amp_dtype=args.amp_dtype
            )
            diff = _paired_diff_summary(c_r, a_r)
            d_ev = diff["delta_ev"]
            s_status = classify_noninf_guardrail(
                float(d_ev["ci95"][0]), float(d_ev["ci95"][1]), float(args.noninf_eps)
            )
            per_slice[s_name] = {
                "cand": _strip_private(c_r),
                "a100": _strip_private(a_r),
                "paired_cand_minus_a100": diff,
                "status": s_status,
            }
            abs_prof_by_slice[s_name] = {
                "cand": _annotate_absolute_profitability(c_r["econ"]),
                "a100": _annotate_absolute_profitability(a_r["econ"]),
            }
            diff_ev_stack.append(c_r["_deal_ev"] - a_r["_deal_ev"])
            for ek in diff_econ_stacks:
                diff_econ_stacks[ek].append(c_r["_econ_arrs"][ek] - a_r["_econ_arrs"][ek])
            print(
                f"  [SOLO {s_name:9s} N={n_deals}] cand={c_r['ev']['mean']:+.4f} a100={a_r['ev']['mean']:+.4f} "
                f"diff={d_ev['mean']:+.4f}±{d_ev['se']:.4f} CI95={d_ev['ci95']} -> {s_status}",
                flush=True,
            )
            if args.with_guardrails:
                gates[f"gate2_solo_{s_name}"] = s_status

        agg_deal_diff = np.mean(np.stack(diff_ev_stack, axis=0), axis=0)
        prim_ev = _ci_stats(agg_deal_diff)
        agg_econ_diff = {
            ek: _ci_stats(np.mean(np.stack(arrs, axis=0), axis=0))
            for ek, arrs in diff_econ_stacks.items()
        }
        gates["gate1_primary_ev"] = classify_primary_ev(
            float(prim_ev["ci95"][0]), float(prim_ev["ci95"][1])
        )
        gates["gate3_entry_delta_net"] = classify_entry_econ_delta(
            float(agg_econ_diff["entry_sym_2x"]["mean"]),
            float(agg_econ_diff["entry_sym_2x"]["ci95"][1]),
        )
        gates["gate3_middle_stress_risk"] = classify_stress_econ_delta(
            float(agg_econ_diff["middle_opp_2x4x"]["ci95"][1])
        )
        report["primary"] = {
            "delta_ev_pooled_4slice": prim_ev,
            "delta_econ_pooled_4slice": agg_econ_diff,
            "by_slice": per_slice,
        }
        report["economics"]["pooled_4slice_delta_net_per_seat"] = agg_econ_diff
        report["economics"]["absolute_net_profitability"] = abs_prof_by_slice
        print(
            f"[PRIMARY SOLO {args.split} N={n_deals}] pooled 4-slice (cand - a100) | "
            f"ΔEV={prim_ev['mean']:+.4f}±{prim_ev['se']:.4f} CI95={prim_ev['ci95']} -> {gates['gate1_primary_ev']}",
            flush=True,
        )
        for ek in ("entry_sym_2x", "middle_sym_2x", "middle_opp_2x4x"):
            ed = agg_econ_diff[ek]
            print(f"  [ΔECON {ek:15s}] ΔNet/B={ed['mean']:+.4f} CI95={ed['ci95']}", flush=True)

        if args.with_guardrails:
            fb_c = eval_dual_matchup(
                cpp, "cand", "fabledan", guard_deals, guard_strengths, models, device=device, amp_dtype=args.amp_dtype
            )
            fb_a = eval_dual_matchup(
                cpp, "a100", "fabledan", guard_deals, guard_strengths, models, device=device, amp_dtype=args.amp_dtype
            )
            fb_diff = _paired_diff_summary(fb_c, fb_a)
            fb_wr = float(fb_c["wr_pct"]["mean"])
            fb_status = "PASS" if fb_wr >= float(args.fabledan_min_wr) else "FAIL"
            gates["gate2_guard_fabledan_floor"] = fb_status
            report["guardrails"]["vs_fabledan_2v2"] = {
                "cand": _strip_private(fb_c),
                "a100": _strip_private(fb_a),
                "paired_cand_minus_a100": fb_diff,
                "status": fb_status,
            }
            print(
                f"  [GUARD vs_fabledan_2v2 N={guard_n}] cand WR={fb_wr:.2f}% CI95={fb_c['wr_pct']['ci95']} -> {fb_status}",
                flush=True,
            )

    verdict, gate_failures, gate_inconclusives = decide_acceptance_verdict(gates)
    report["gates"] = gates
    report["verdict"] = verdict
    report["guardrail_failures"] = gate_failures
    report["gate_inconclusives"] = gate_inconclusives
    report["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)

    print(
        f"\n=== VERDICT ({args.mode.upper()} / {args.split.upper()}): {verdict} "
        f"| fails={gate_failures} | inconclusives={gate_inconclusives} | elapsed={report['total_elapsed_s']}s ===",
        flush=True,
    )

    out_written = ""
    if args.out_json:
        out_p = Path(args.out_json).expanduser().resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        out_written = str(out_p)
        print(f"Saved {out_p}", flush=True)

    if lock_path is not None and lock_state is not None:
        finalize_final_lock(lock_path, lock_state, verdict=verdict, out_json=out_written)
        print(f"[FINAL-LOCK] Finalized {lock_path} -> COMPLETED (verdict={verdict}).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
