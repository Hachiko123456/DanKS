# %% [code]
"""Kaggle T4x2 Dual-Arm Runner: DanKS v5 Dual Shared-Hand (`danks_v5_dual_shared_v1`).

Runs the complete controlled workflow end-to-end on Kaggle T4x2 (or single GPU):
  1. Stages code from GitHub branch `feat/v5-dual-shared-hand` (or local `DUAL_SHARED_REPO_DIR`)
     and attaches frozen benchmark weights from `hachiko123/danks-v51-step2-payload`
     (plus `deploy_actor_u0080.pt` if attached in any `/kaggle/input` dataset).
  2. Installs `pybind11` (+ `onnx`/`onnxruntime` for export), compiles C++20 `_danks_v5_cpp`,
     and runs `test_v5_dual_shared.py` preflight (verifying Step-0 lossless parity).
  3. Runs Steps 1-3 Zero-Training Defect Diagnostic & Oracle Partner-Belief Probe on 615M Dev.
  4. Launches Step 5 Controlled Dual-Arm PPO in parallel across T4x2:
       - GPU 0 (`cuda:0`): `shared_full` (132d partner state + 16d synergy; hard belief override off by default)
       - GPU 1 (`cuda:1`): `blind_control` (identical deals, identical budget, blind dual)
     (Automatically runs sequentially if only 1 GPU is visible.)
  5. Runs paired 615M Dev evaluation (`ΔG_total`, `ΔG_info = Shared - Control`, guardrails vs
     V4.6/HCO-Avg/FableDan, 4 cooperation defect metrics) and exports verified opset-18 ONNX.

Environment overrides (optional):
  DUAL_SHARED_GIT_URL     : git repo URL (default: https://github.com/Hachiko123456/DanKS.git)
  DUAL_SHARED_GIT_BRANCH  : git branch (default: feat/v5-dual-shared-hand)
  DUAL_SHARED_SEED        : paired RNG seed (default: 20261215)
  DUAL_SHARED_GPU_GAMES   : games per update (default: 512)
  DUAL_SHARED_WARMUP_UPDS : Critic warmup updates (default: 4)
  DUAL_SHARED_ACTOR_UPDS  : post-warmup Actor updates (default: 40 -> ~22.5k games; set 100 for 53k)
  DUAL_SHARED_PFSP_PROB   : Stage 2 Shared-PFSP mix (default: 0.0; set 0.35 for Stage 2)
  DUAL_SHARED_EVAL_DEALS  : 615M paired eval deals (default: 1000 -> 2,000 games/matchup)
  DUAL_SHARED_DIAG_DEALS  : Step 1-3 zero-train probe deals (default: 500)
  DUAL_SHARED_SKIP_CTRL   : "1" to skip blind_control arm (single-arm run)
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

GIT_URL = os.environ.get("DUAL_SHARED_GIT_URL", "https://github.com/Hachiko123456/DanKS.git")
GIT_BRANCH = os.environ.get("DUAL_SHARED_GIT_BRANCH", "feat/v5-dual-shared-hand")
SEED = int(os.environ.get("DUAL_SHARED_SEED", "20261215"))
GAMES_PER_UPDATE = int(os.environ.get("DUAL_SHARED_GPU_GAMES", "512"))
WARMUP_UPDATES = int(os.environ.get("DUAL_SHARED_WARMUP_UPDS", "4"))
ACTOR_UPDATES = int(os.environ.get("DUAL_SHARED_ACTOR_UPDS", "40"))
PFSP_PROB = float(os.environ.get("DUAL_SHARED_PFSP_PROB", "0.0"))
EVAL_DEALS = int(os.environ.get("DUAL_SHARED_EVAL_DEALS", "1000"))
DIAG_DEALS = int(os.environ.get("DUAL_SHARED_DIAG_DEALS", "500"))
SKIP_CONTROL = os.environ.get("DUAL_SHARED_SKIP_CTRL", "0").strip() == "1"

WORK_ROOT = Path(os.environ.get("DUAL_SHARED_WORK_ROOT", "/kaggle/working")).resolve()
OUT_ROOT = WORK_ROOT / "out_dual_shared"
REPO_DIR = Path(os.environ.get("DUAL_SHARED_REPO_DIR", str(WORK_ROOT / "DanKS"))).resolve()


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: list[str], *, cwd: Path, log_path: Path, env: dict[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[RUN] {' '.join(cmd)}\n      cwd={cwd} log={log_path}", flush=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            sys.stdout.write(line)
        rc = proc.wait()
    print(f"[DONE] rc={rc} elapsed={time.perf_counter() - t0:.1f}s ({log_path.name})", flush=True)
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {' '.join(cmd)}")


def _find_weight(filename: str) -> Path | None:
    search_roots = [Path("/kaggle/input"), WORK_ROOT, REPO_DIR / "runs"]
    for root in search_roots:
        if not root.exists():
            continue
        for hit in root.rglob(filename):
            if hit.is_file():
                return hit.resolve()
    return None


def main() -> int:
    t0 = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    _run(["nvidia-smi"], cwd=WORK_ROOT, log_path=OUT_ROOT / "00_nvidia_smi.log")

    # 1. Stage code from fork branch if not already present
    if not (REPO_DIR / "versions/v5/DanKS_v5/rl/train_dual_shared_v5.py").is_file():
        if REPO_DIR.exists():
            shutil.rmtree(REPO_DIR)
        _run(
            ["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_URL, str(REPO_DIR)],
            cwd=WORK_ROOT,
            log_path=OUT_ROOT / "01_git_clone.log",
        )

    # 2. Ensure pybind11, onnx, onnxruntime
    deps_needed = []
    for pkg in ("pybind11", "onnx", "onnxruntime"):
        try:
            __import__(pkg)
        except ImportError:
            deps_needed.append(pkg)
    if deps_needed:
        _run(
            [sys.executable, "-m", "pip", "install", "-q", *deps_needed],
            cwd=REPO_DIR,
            log_path=OUT_ROOT / "02_pip_deps.log",
        )

    # 3. Build C++20 native extension + verify shared-hand unit tests
    _run(
        [sys.executable, "versions/v5/native/build_native.py", "--verify"],
        cwd=REPO_DIR,
        log_path=OUT_ROOT / "03_build_native.log",
    )
    _run(
        [sys.executable, "-m", "pytest", "versions/v5/tests/test_v5_dual_shared.py", "-v"],
        cwd=REPO_DIR,
        log_path=OUT_ROOT / "04_preflight_tests.log",
    )

    # 4. Locate frozen weights (prefer u0080 if attached, else A100)
    u0080_p = _find_weight("deploy_actor_u0080.pt")
    a100_p = _find_weight("r4_i03_a100_exact.pt")
    v46_p = _find_weight("v46_r2_iter03_best_cand.pt")
    hco_avg_p = _find_weight("v5_hco_room_avg_deploy.pt")
    hco_win_p = _find_weight("v5_hco_winner_deploy.pt")
    fable_p = _find_weight("fabledan_weights.npz")

    init_ckpt = u0080_p if u0080_p is not None else a100_p
    if init_ckpt is None:
        raise FileNotFoundError("Could not find deploy_actor_u0080.pt or r4_i03_a100_exact.pt in /kaggle/input")

    print(
        f"[WEIGHTS] init={init_ckpt} ({_sha256(init_ckpt)[:12]}) | v46={v46_p} | "
        f"hco_avg={hco_avg_p} | hco_win={hco_win_p} | fable={fable_p}",
        flush=True,
    )

    # 5. Step 1-3 Zero-Training Defect Diagnostic & Partner-Belief Probe
    if DIAG_DEALS > 0 and v46_p is not None:
        _run(
            [
                sys.executable,
                "versions/v5/DanKS_v5/rl/diag_dual_shared_step1_3.py",
                "--u0080-ckpt",
                str(init_ckpt),
                "--v46-ckpt",
                str(v46_p),
                "--n-deals",
                str(DIAG_DEALS),
                "--num-envs",
                "64",
                "--num-threads",
                "4",
                "--out-json",
                str(OUT_ROOT / "step1_3_zero_train_probe_615m.json"),
            ],
            cwd=REPO_DIR,
            log_path=OUT_ROOT / "05_step1_3_probe.log",
        )

    # 6. Step 5 Dual-Arm Controlled PPO Training (parallel on T4x2!)
    import torch

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[GPU] Detected {n_gpus} CUDA device(s)", flush=True)

    def _build_train_cmd(arm: str, out_dir: Path) -> list[str]:
        cmd = [
            sys.executable,
            "versions/v5/DanKS_v5/rl/train_dual_shared_v5.py",
            "--arm",
            arm,
            "--out-dir",
            str(out_dir),
            "--init-ckpt",
            str(init_ckpt),
            "--seed",
            str(SEED),
            "--games-per-update",
            str(GAMES_PER_UPDATE),
            "--warmup-updates",
            str(WARMUP_UPDATES),
            "--actor-updates",
            str(ACTOR_UPDATES),
            "--eval-every",
            "10",
            "--eval-deals",
            "300",
            "--milestone-every",
            "10",
            "--shared-pfsp-prob",
            str(PFSP_PROB if arm != "blind_control" else 0.0),
            "--num-envs",
            "64",
            "--num-threads",
            "2" if (n_gpus >= 2 and not SKIP_CONTROL) else "4",
            "--save-full-state",
        ]
        if v46_p is not None:
            cmd += ["--v46-ckpt", str(v46_p)]
        if hco_avg_p is not None:
            cmd += ["--hco-avg-ckpt", str(hco_avg_p)]
        if hco_win_p is not None:
            cmd += ["--hco-win-ckpt", str(hco_win_p)]
        if fable_p is not None:
            cmd += ["--fabledan-weights", str(fable_p)]
        else:
            cmd += ["--disable-fabledan"]
        return cmd

    shared_dir = OUT_ROOT / "arm_shared_full"
    ctrl_dir = OUT_ROOT / "arm_blind_control"
    cmd_shared = _build_train_cmd("shared_full", shared_dir)
    cmd_ctrl = _build_train_cmd("blind_control", ctrl_dir)

    if SKIP_CONTROL:
        _run(cmd_shared, cwd=REPO_DIR, log_path=OUT_ROOT / "06_train_shared_full.log")
    elif n_gpus >= 2:
        print("[PARALLEL T4x2] Launching shared_full (GPU 0) + blind_control (GPU 1) simultaneously!", flush=True)
        env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
        env1 = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
        log0 = OUT_ROOT / "06a_train_shared_full_gpu0.log"
        log1 = OUT_ROOT / "06b_train_blind_control_gpu1.log"
        f0 = log0.open("w", encoding="utf-8")
        f1 = log1.open("w", encoding="utf-8")

        def _tail(path: Path) -> str:
            try:
                lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
                return lines[-1] if lines else "(starting...)"
            except OSError:
                return "(starting...)"

        t_par = time.perf_counter()
        try:
            p0 = subprocess.Popen(cmd_shared, cwd=str(REPO_DIR), env=env0, stdout=f0, stderr=subprocess.STDOUT)
            p1 = subprocess.Popen(cmd_ctrl, cwd=str(REPO_DIR), env=env1, stdout=f1, stderr=subprocess.STDOUT)
            while p0.poll() is None or p1.poll() is None:
                time.sleep(60)
                f0.flush()
                f1.flush()
                dt_m = (time.perf_counter() - t_par) / 60.0
                print(
                    f"[HEARTBEAT {dt_m:.1f}m]\n"
                    f"  GPU0(shared): {_tail(log0)}\n"
                    f"  GPU1(ctrl)  : {_tail(log1)}",
                    flush=True,
                )
            rc0 = p0.wait()
            rc1 = p1.wait()
        finally:
            f0.close()
            f1.close()
        print(
            f"[PARALLEL DONE {(time.perf_counter() - t_par)/60.0:.1f}m] rc0={rc0} rc1={rc1}\n"
            f"  GPU0 final: {_tail(log0)}\n"
            f"  GPU1 final: {_tail(log1)}",
            flush=True,
        )
        if rc0 != 0 or rc1 != 0:
            raise RuntimeError(f"Parallel training failed: shared_rc={rc0}, control_rc={rc1}")
    else:
        _run(cmd_shared, cwd=REPO_DIR, log_path=OUT_ROOT / "06a_train_shared_full.log")
        _run(cmd_ctrl, cwd=REPO_DIR, log_path=OUT_ROOT / "06b_train_blind_control.log")

    # 7. Paired 615M Dev Acceptance & ONNX Export
    best_shared = shared_dir / "best_deploy.pt"
    if not best_shared.is_file():
        best_shared = shared_dir / "final_deploy_shared_full.pt"
    best_ctrl = ctrl_dir / "best_deploy.pt"
    if not best_ctrl.is_file():
        best_ctrl = ctrl_dir / "final_deploy_blind_control.pt"

    eval_cmd = [
        sys.executable,
        "versions/v5/DanKS_v5/rl/eval_dual_shared_acceptance.py",
        "--candidate",
        str(best_shared),
        "--baseline",
        str(init_ckpt),
        "--split",
        "dev",
        "--n-deals",
        str(EVAL_DEALS),
        "--guardrail-deals",
        str(EVAL_DEALS),
        "--out-json",
        str(OUT_ROOT / "eval_615m_paired_dual_shared.json"),
        "--export-onnx",
        str(OUT_ROOT / "danks_v5_dual_shared.onnx"),
    ]
    if not SKIP_CONTROL and best_ctrl.is_file():
        eval_cmd += ["--control", str(best_ctrl)]
    if v46_p is not None:
        eval_cmd += ["--v46-ckpt", str(v46_p)]
    if hco_avg_p is not None:
        eval_cmd += ["--hco-avg-ckpt", str(hco_avg_p)]
    if fable_p is not None:
        eval_cmd += ["--fabledan-weights", str(fable_p)]
    else:
        eval_cmd += ["--disable-fabledan"]

    _run(eval_cmd, cwd=REPO_DIR, log_path=OUT_ROOT / "07_eval_615m_and_onnx.log")

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
        "init_ckpt": str(init_ckpt),
        "best_shared_pt": str(best_shared),
        "best_shared_sha256": _sha256(best_shared),
        "onnx_path": str(OUT_ROOT / "danks_v5_dual_shared.onnx"),
        "onnx_sha256": _sha256(OUT_ROOT / "danks_v5_dual_shared.onnx"),
    }
    (OUT_ROOT / "session_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ALL DONE] elapsed={summary['total_elapsed_s']}s summary={OUT_ROOT / 'session_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
