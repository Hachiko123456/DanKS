"""Stage 6 Paired Acceptance Evaluator & ONNX Verifier for DanKS v5 Dual Shared-Hand.

Enforces strict 4-segment seed isolation (never touches normal solo/dual 630M or archived 700M):
  - ``--split dev_select``          : seed_base = 615_000_000 (300 deals: training monitoring & selection)
  - ``--split dev_val``             : seed_base = 615_100_000 (1,000 deals: zero-overlap Stage-1 validation)
  - ``--split shared_final_locked`` : seed_base = 640_000_000 (dedicated Dual Shared-Hand one-shot lock;
                                      requires ``--lock-file`` transitioning LOCKED -> RUNNING -> COMPLETED)
  - ``--split smoke``               : seed_base = 810_000_000 (local engineering smoke)

Evaluates (strictly in deterministic FP32 with TF32 disabled by default):
  1. Direct H2H: Candidate (Shared-Hand) vs Frozen Baseline (`v51-dual-u0080`, full SHA-256 verified)
  2. Required Paired Package Gain: Candidate vs Blind-Control (`ΔG_shared_pkg = Shared - Control`,
     measuring the combined package gain of shared info + 341,992 residual params + 16d synergy +
     training variance relative to equal-budget blind continuation)
  3. Required Common-Opponent Guardrails: Candidate vs Baseline against `V4.6`, `HCO-Avg`, `FableDan`
     (missing control or any required third-party weight strictly forbids `PROMOTE`)
  4. 4 Cooperation Mechanism Metrics (1-turn finish feed hit%, weak feed%, redundant bomb%,
     pass-forces-partner-bomb%) + Own-1st->DW% + Opp-1st->Salvage% + per-game digest SHA-256
  5. Optional self-contained FP32 ONNX opset-18 export & real-game parity verification.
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
_REPO_ROOT = _V5_ROOT.parents[1] if _V5_ROOT.parent.name == "versions" else _V5_ROOT.parent
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge
from DanKS_v5.core.schema import (
    ACTION_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    STATE_DIM,
)
from DanKS_v5.model.fabledan_gpu import _resolve_default_fabledan_weights
from DanKS_v5.model.network import DanKSv5Net, load_deploy_checkpoint
from DanKS_v5.model.v46_adapter import load_v46_adapter
from DanKS_v5.rl.diag_dual_shared_step1_3 import (
    EXPECTED_U0080_SHA256,
    _ci_stats,
    compute_coop_defect_metrics,
    verify_checkpoint_sha256,
)
from DanKS_v5.rl.gpu_batch_runner import (
    GPUBatchRunnerV5,
    SLOT_FABLEDAN,
    SLOT_PFSP_0,
    SLOT_V5_CURRENT,
    SLOT_V5_HCO_AVG,
    SLOT_V46_CHAMP,
)
from DanKS_v5.rl.pareto_gate import make_deals_v5

SPLIT_SEED_BASE = {
    "dev_select": 615_000_000,
    "dev_val": 615_100_000,
    "shared_final_locked": 640_000_000,
    "smoke": 810_000_000,
}

REQUIRED_FORMAL_COMPONENTS = ("control", "vs_v46", "vs_hco_avg", "vs_fabledan")


def evaluate_acceptance_gates(
    *,
    primary_h2h: dict[str, Any],
    paired_shared_pkg: dict[str, Any] | None,
    guardrails: dict[str, dict[str, Any]],
) -> tuple[dict[str, str], list[str], str, bool]:
    """Evaluate acceptance gates with fail-closed PROMOTE protection.

    Missing required control arm or any required third-party guardrail (`vs_v46`, `vs_hco_avg`,
    `vs_fabledan`) strictly forbids `PROMOTE`.
    """
    gates: dict[str, str] = {}
    missing_required: list[str] = []

    p_lo, p_hi = primary_h2h["ev"]["ci95"]
    gates["gate1_primary_ev"] = "PASS" if p_lo > 0.0 else ("FAIL" if p_hi < 0.0 else "INCONCLUSIVE")

    if paired_shared_pkg is None:
        missing_required.append("control")
        gates["gate_shared_pkg_vs_control"] = "MISSING"
    else:
        c_lo, c_hi = paired_shared_pkg["delta_ev"]["ci95"]
        gates["gate_shared_pkg_vs_control"] = (
            "PASS" if c_lo > 0.0 else ("FAIL" if c_hi < 0.0 else "INCONCLUSIVE")
        )

    for g_name in ("vs_v46", "vs_hco_avg"):
        if g_name not in guardrails or int(guardrails[g_name]["paired_cand_minus_base"]["delta_ev"].get("n_deals", 1)) <= 0:
            missing_required.append(g_name)
            gates[f"gate2_{g_name}"] = "MISSING"
        else:
            lo, hi = guardrails[g_name]["paired_cand_minus_base"]["delta_ev"]["ci95"]
            gates[f"gate2_{g_name}"] = "PASS" if lo > -0.10 else ("FAIL" if hi < -0.10 else "INCONCLUSIVE")

    if "vs_fabledan" not in guardrails or int(guardrails["vs_fabledan"]["cand"].get("n_games", 1)) <= 0:
        missing_required.append("vs_fabledan")
        gates["gate2_fabledan_floor"] = "MISSING"
    else:
        wr = float(guardrails["vs_fabledan"]["cand"]["wr_pct"])
        gates["gate2_fabledan_floor"] = "PASS" if wr >= 72.0 else "FAIL"

    if any(v == "FAIL" for v in gates.values()):
        verdict = "REJECT"
        promote_allowed = False
    elif missing_required:
        # Fail-closed: NEVER emit PROMOTE when any required control or third-party guardrail is absent
        verdict = "INCONCLUSIVE"
        promote_allowed = False
    elif all(v == "PASS" for v in gates.values()):
        verdict = "PROMOTE"
        promote_allowed = True
    else:
        verdict = "INCONCLUSIVE"
        promote_allowed = False

    return gates, missing_required, verdict, promote_allowed

DEFAULT_U0080_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
DEFAULT_V46_CKPT = _REPO_ROOT / "runs/v46_cf_pi_eval/v46_r2_iter03_best_cand.pt"
DEFAULT_HCO_AVG_CKPT = _REPO_ROOT / "runs/v50_final_eval/ckpts/v5_hco_room_avg_deploy.pt"


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_match(
    *,
    deals: list[dict[str, Any]],
    team0_model: DanKSv5Net,
    team1_slot: int,
    runner: GPUBatchRunnerV5,
    pool: Any,
    team_shared_mask: int,
    record_team0: bool = True,
    min_batch: int = 32,
) -> dict[str, Any]:
    cpp = native_bridge.require_native_module()
    runner.update_slot_weights(SLOT_V5_CURRENT, team0_model)
    specs = []
    ep_id = 0
    for idx_d, d in enumerate(deals):
        dealt = np.asarray(d["dealt"], dtype=np.uint8)
        lvl = int(d["lvl_idx"])
        fp = int(d["fp"])
        seed = int(d["seed"])
        for shift in (0, 1):
            specs.append(
                cpp.EpisodeSpec(
                    episode_id=ep_id,
                    seed=seed,
                    level_opt=lvl,
                    fp_opt=fp,
                    seat_shift=shift,
                    partner_mode=1,
                    opponent_bucket=0,
                    record_seat_mask=0b0101 if record_team0 else 0,
                    team_shared_mask=team_shared_mask,
                    seat_slot_id=(SLOT_V5_CURRENT, team1_slot, SLOT_V5_CURRENT, team1_slot),
                    seat_temp=(0.0, 0.0, 0.0, 0.0),
                    dealt_hands=dealt,
                )
            )
            ep_id += 1
    pool.start_episodes(specs)
    runner.run_pool(pool, min_batch=min_batch, max_wait_us=250)
    packed, summaries = pool.drain_completed_rollout()
    return compute_coop_defect_metrics(packed, summaries)


def _verify_onnx_real_states(model: DanKSv5Net, onnx_path: Path, n_states: int = 200) -> dict[str, Any]:
    from DanKS_v5.model.onnx_export import export_danks_v5_onnx
    import onnxruntime as ort

    export_info = export_danks_v5_onnx(model, onnx_path, verify_parity=True, bench_latency=True)
    raw_bytes = onnx_path.read_bytes()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    sess = ort.InferenceSession(raw_bytes, sess_options=so, providers=["CPUExecutionProvider"])

    cpp = native_bridge.require_native_module()
    cpu_m = DanKSv5Net(model.config, deploy_only=True).to("cpu").eval()
    cpu_m.load_state_dict(model.deploy_state_dict(), strict=True)
    is_shared = bool(cpu_m.config.shared_partner_hand or cpu_m.config.use_partner_belief_override)

    t = cpp.FastTable()
    checked = 0
    top1_ok = 0
    max_diff = 0.0
    seed = 820_000_000
    while checked < n_states:
        t.reset_seeded(seed)
        seed += 1
        while not t.done and checked < n_states:
            seat = int(t.current_seat)
            n_act = int(t.legal_actions_arrays()[0].shape[0])
            if n_act > 1:
                s = np.empty((STATE_DIM,), dtype=np.float32)
                h = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
                a = np.empty((n_act, ACTION_DIM), dtype=np.float32)
                t.encode_public_state_into(seat, s, h)
                t.encode_actions_into(seat, a)
                off = torch.tensor([0, n_act], dtype=torch.int64)
                if is_shared:
                    ps = np.empty((PARTNER_STATE_DIM,), dtype=np.float32)
                    pb = np.empty((PARTNER_BELIEF_GT_DIM,), dtype=np.float32)
                    syn = np.empty((n_act, PARTNER_SYNERGY_DIM), dtype=np.float32)
                    t.encode_shared_partner_into(seat, ps, pb, syn)
                    with torch.no_grad():
                        pt_out = cpu_m.forward_public(
                            torch.from_numpy(s[None]),
                            torch.from_numpy(h[None]),
                            torch.from_numpy(a),
                            off,
                            return_belief=False,
                            partner_state=torch.from_numpy(ps[None]),
                            partner_belief_gt=torch.from_numpy(pb[None]),
                            action_synergy=torch.from_numpy(syn),
                        )
                    ort_l, _ = sess.run(
                        ["logits", "v_pub"],
                        {
                            "state_vec": s[None],
                            "history_seq": h[None],
                            "flat_actions": a,
                            "partner_state": ps[None],
                            "partner_belief_gt": pb[None],
                            "action_synergy": syn,
                        },
                    )
                else:
                    with torch.no_grad():
                        pt_out = cpu_m.forward_public(
                            torch.from_numpy(s[None]),
                            torch.from_numpy(h[None]),
                            torch.from_numpy(a),
                            off,
                            return_belief=False,
                        )
                    ort_l, _ = sess.run(
                        ["logits", "v_pub"],
                        {"state_vec": s[None], "history_seq": h[None], "flat_actions": a},
                    )
                pt_np = pt_out.flat_logits.numpy()
                diff = float(np.max(np.abs(pt_np - ort_l)))
                max_diff = max(max_diff, diff)
                best_idx = int(np.argmax(pt_np))
                if best_idx == int(np.argmax(ort_l)):
                    top1_ok += 1
                checked += 1
                t.step(best_idx)
            else:
                t.step(0)

    export_info["real_game_parity"] = {
        "states_checked": checked,
        "top1_match": top1_ok,
        "top1_match_rate": round(top1_ok / max(1, checked), 6),
        "max_logit_diff": round(max_diff, 7),
    }
    return export_info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DanKS v5 Dual Shared-Hand Acceptance Evaluator.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_U0080_CKPT)
    parser.add_argument(
        "--expected-baseline-sha256",
        type=str,
        default=EXPECTED_U0080_SHA256,
        help="Required full SHA-256 of --baseline (default: frozen v51-dual-u0080).",
    )
    parser.add_argument("--allow-non-u0080", action="store_true")
    parser.add_argument(
        "--control",
        type=Path,
        default=None,
        help="Equal-budget Blind-Control ckpt for ΔG_shared_pkg (required for PROMOTE).",
    )
    parser.add_argument("--v46-ckpt", type=Path, default=DEFAULT_V46_CKPT)
    parser.add_argument("--hco-avg-ckpt", type=Path, default=DEFAULT_HCO_AVG_CKPT)
    parser.add_argument("--fabledan-weights", type=str, default="")
    parser.add_argument("--disable-fabledan", action="store_true")
    parser.add_argument(
        "--split",
        choices=("dev_select", "dev_val", "shared_final_locked", "smoke"),
        default="dev_val",
    )
    parser.add_argument("--n-deals", type=int, default=1000)
    parser.add_argument("--guardrail-deals", type=int, default=1000)
    parser.add_argument("--lock-file", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--export-onnx", type=Path, default=None)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--min-batch", type=int, default=32)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp-dtype", type=str, default="float32")
    parser.add_argument("--allow-tf32", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    cand_sha = verify_checkpoint_sha256(args.candidate, None, label="candidate checkpoint")
    base_sha = verify_checkpoint_sha256(
        args.baseline,
        None if args.allow_non_u0080 else args.expected_baseline_sha256,
        label="baseline checkpoint (--baseline)",
    )
    seed_base = SPLIT_SEED_BASE[args.split]

    fable_w = args.fabledan_weights.strip() or _resolve_default_fabledan_weights()
    has_fable = (not args.disable_fabledan) and bool(fable_w) and Path(fable_w).is_file()
    has_ctrl = bool(args.control is not None and args.control.is_file())
    has_v46 = bool(args.v46_ckpt.is_file())
    has_hco = bool(args.hco_avg_ckpt.is_file())

    # Enforce one-shot lock + full formal completeness BEFORE consuming shared_final_locked!
    lock_data: dict[str, Any] | None = None
    if args.split == "shared_final_locked":
        if args.n_deals <= 0 or args.guardrail_deals <= 0:
            raise RuntimeError("shared_final_locked requires --n-deals > 0 and --guardrail-deals > 0")
        missing_pre = [
            name
            for name, ok in (
                ("control", has_ctrl),
                ("vs_v46", has_v46),
                ("vs_hco_avg", has_hco),
                ("vs_fabledan", has_fable),
            )
            if not ok
        ]
        if missing_pre:
            raise RuntimeError(
                f"shared_final_locked requires complete control + third-party guardrails; missing={missing_pre}"
            )
        if args.lock_file is None or not args.lock_file.is_file():
            raise RuntimeError("shared_final_locked split requires an existing pre-registered --lock-file")
        lock_data = json.loads(args.lock_file.read_text(encoding="utf-8"))
        if lock_data.get("status") == "COMPLETED":
            raise RuntimeError(f"Lock file {args.lock_file} is already COMPLETED; refusing rerun.")
        if lock_data.get("candidate_sha256") != cand_sha:
            raise RuntimeError("Candidate SHA-256 mismatch with lock file")
        if lock_data.get("baseline_sha256") and lock_data.get("baseline_sha256") != base_sha:
            raise RuntimeError("Baseline SHA-256 mismatch with lock file")
        lock_data["status"] = "RUNNING"
        lock_data["started_utc"] = datetime.now(timezone.utc).isoformat()
        args.lock_file.write_text(json.dumps(lock_data, indent=2), encoding="utf-8")

    cpp = native_bridge.require_native_module()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)

    cand_m, _ = load_deploy_checkpoint(args.candidate, map_location="cpu")
    base_m, _ = load_deploy_checkpoint(args.baseline, map_location="cpu")
    ctrl_m = load_deploy_checkpoint(args.control, map_location="cpu")[0] if has_ctrl else None

    init_slots: dict[int, Any] = {
        SLOT_V5_CURRENT: cand_m,
        SLOT_PFSP_0: base_m,
    }
    if has_hco:
        init_slots[SLOT_V5_HCO_AVG] = load_deploy_checkpoint(args.hco_avg_ckpt, map_location="cpu")[0]
    v46_adapter = load_v46_adapter(args.v46_ckpt, map_location=device)[0] if has_v46 else None

    pool = cpp.VectorizedEnvPool(num_envs=args.num_envs, num_threads=args.num_threads)
    runner = GPUBatchRunnerV5(
        model_config=cand_m.config,
        initial_v5_slots=init_slots,
        v46_adapter=v46_adapter,
        enable_fabledan=has_fable,
        fabledan_weights_path=fable_w if has_fable else "",
        device=device,
        max_batch=128,
        max_actions_per_batch=32768,
        enable_shared_hand=True,
        amp_dtype=args.amp_dtype,
        allow_tf32=bool(args.allow_tf32),
    )

    deals_primary = make_deals_v5(seed_base, args.n_deals)
    for i, d in enumerate(deals_primary):
        d["seed"] = int(seed_base + i)
    deals_guard = deals_primary[: args.guardrail_deals]

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("deal_g_means", "per_game_records")}

    try:
        print(
            f"[EVAL] Primary H2H: Candidate vs Baseline ({args.n_deals} deals, split={args.split}, "
            f"seed={seed_base}, amp={args.amp_dtype}, tf32={bool(args.allow_tf32)})...",
            flush=True,
        )
        h2h = _run_match(
            deals=deals_primary,
            team0_model=cand_m,
            team1_slot=SLOT_PFSP_0,
            runner=runner,
            pool=pool,
            team_shared_mask=0b01,
            min_batch=args.min_batch,
        )

        ctrl_res: dict[str, Any] | None = None
        delta_shared_pkg: dict[str, Any] | None = None
        if ctrl_m is not None:
            print(
                f"[EVAL] Blind-Control vs Baseline ({args.n_deals} deals) for ΔG_shared_pkg (Shared - Control)...",
                flush=True,
            )
            ctrl_res = _run_match(
                deals=deals_primary,
                team0_model=ctrl_m,
                team1_slot=SLOT_PFSP_0,
                runner=runner,
                pool=pool,
                team_shared_mask=0b01,  # passive synergy recording only (ctrl_m ignores shared)
                min_batch=args.min_batch,
            )
            diff_pkg = h2h["deal_g_means"] - ctrl_res["deal_g_means"]
            delta_shared_pkg = {
                "metric_definition": (
                    "Combined package gain of shared_full (shared partner hand info + 341,992 residual "
                    "parameters + 16d synergy features + training variance) over equal-budget blind_control."
                ),
                "delta_ev": _ci_stats(diff_pkg),
                "deals_improved": int((diff_pkg > 1e-6).sum()),
                "deals_worsened": int((diff_pkg < -1e-6).sum()),
            }

        guardrails: dict[str, Any] = {}
        for g_name, g_slot, enabled in (
            ("vs_v46", SLOT_V46_CHAMP, v46_adapter is not None),
            ("vs_hco_avg", SLOT_V5_HCO_AVG, has_hco),
            ("vs_fabledan", SLOT_FABLEDAN, has_fable),
        ):
            if not enabled or not deals_guard:
                continue
            print(f"[EVAL] Guardrail {g_name} ({len(deals_guard)} deals)...", flush=True)
            c_g = _run_match(
                deals=deals_guard,
                team0_model=cand_m,
                team1_slot=g_slot,
                runner=runner,
                pool=pool,
                team_shared_mask=0b01,
                min_batch=args.min_batch,
            )
            b_g = _run_match(
                deals=deals_guard,
                team0_model=base_m,
                team1_slot=g_slot,
                runner=runner,
                pool=pool,
                team_shared_mask=0b01,
                min_batch=args.min_batch,
            )
            d_g = c_g["deal_g_means"] - b_g["deal_g_means"]
            guardrails[g_name] = {
                "cand": _strip(c_g),
                "base": _strip(b_g),
                "paired_cand_minus_base": {
                    "delta_ev": _ci_stats(d_g),
                    "deals_improved": int((d_g > 1e-6).sum()),
                    "deals_worsened": int((d_g < -1e-6).sum()),
                },
            }
    finally:
        runner.close()
        pool.close()

    gates, missing_required, verdict, promote_allowed = evaluate_acceptance_gates(
        primary_h2h=h2h,
        paired_shared_pkg=delta_shared_pkg,
        guardrails=guardrails,
    )

    onnx_info: dict[str, Any] | None = None
    if args.export_onnx is not None:
        onnx_info = _verify_onnx_real_states(cand_m, args.export_onnx, n_states=200)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "seed_base": seed_base,
        "n_deals": args.n_deals,
        "guardrail_deals": len(deals_guard),
        "eval_amp_dtype": args.amp_dtype,
        "eval_allow_tf32": bool(args.allow_tf32),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "weights": {
            "candidate": str(args.candidate),
            "candidate_sha256": cand_sha,
            "baseline": str(args.baseline),
            "baseline_sha256": base_sha,
            "control": str(args.control) if has_ctrl else None,
            "control_sha256": _sha256_file(args.control) if has_ctrl else None,
        },
        "primary_h2h": _strip(h2h),
        "control_h2h": _strip(ctrl_res) if ctrl_res is not None else None,
        "paired_delta_shared_pkg_minus_control": delta_shared_pkg,
        "guardrails": guardrails,
        "missing_required_components": missing_required,
        "promote_allowed": promote_allowed,
        "gates": gates,
        "verdict": verdict,
        "onnx_export": onnx_info,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if lock_data is not None and args.lock_file is not None:
        lock_data["status"] = "COMPLETED"
        lock_data["verdict"] = verdict
        lock_data["completed_utc"] = datetime.now(timezone.utc).isoformat()
        lock_data["report_sha256"] = _sha256_file(args.out_json)
        args.lock_file.write_text(json.dumps(lock_data, indent=2), encoding="utf-8")

    print(
        f"[EVAL DONE] verdict={verdict} promote_allowed={promote_allowed} "
        f"missing={missing_required} gates={gates} out={args.out_json}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
