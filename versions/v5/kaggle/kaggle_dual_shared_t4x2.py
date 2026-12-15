# %% [code]
"""Kaggle T4x2 Dual-Arm Runner: DanKS v5 Dual Shared-Hand (`danks_v5_dual_shared_v1`).

Supports two controlled experimental stages via `DUAL_SHARED_STAGE`:
  - `1b` (DEFAULT — Stage 1B Root-Cause Fix Ablation):
      Directly tests the two remedies diagnosed from Stage 1A (where unconstrained backbone +
      BeliefHead drift caused 92% of policy shift while zero-init partner adapters barely moved):
        * GPU 0 (`cuda:0`): `arm_frozen_adapter`
            Freezes ALL 20.55M base `v51-dual-u0080` backbone + `BeliefHeadV5` weights
            (strict `0.00000` backbone drift), trains ONLY the 341,992 partner residual adapter
            parameters (`partner_lr = 3e-4 -> 7.5e-5`) + `OracleCritic`, `ppo_epochs = 2`,
            `clip_eps = 0.15`, `ent_coef = 0.0005`, `ref_kl = 0.005` constant, `6w + 40a x 512g`.
        * GPU 1 (`cuda:1`): `arm_diff_lr_joint`
            Freezes `BeliefHeadV5`, trains base backbone at ultra-gentle `actor_lr = 5e-6 -> 2e-6`
            and partner residual adapters at `partner_lr = 3e-4 -> 7.5e-5` (60x differential LR),
            `ppo_epochs = 2`, `clip_eps = 0.15`, `ent_coef = 0.0005`, `ref_kl = 0.02` constant,
            identical `6w + 40a x 512g` and identical dealt hands / opponent schedule.
      After parallel training, evaluates BOTH arms in parallel on zero-overlap `dev_val`
      (`615_100_000`, 1,000 deals = 2,000 games/matchup, strictly FP32 with TF32 disabled) against
      `u0080`, `V4.6`, `HCO-Avg`, `FableDan`, and exports the winning arm to verified opset-18 ONNX.

  - `1a` (LEGACY — Stage 1A Shared vs Equal-Budget Blind-Control):
      * GPU 0 (`cuda:0`): `arm_shared_full`
      * GPU 1 (`cuda:1`): `arm_blind_control`

Common invariants enforced in EVERY stage:
  1. Stages code into `/tmp/DanKS` from GitHub branch `feat/v5-dual-shared-hand` (keeps
     `/kaggle/working` clean of `.git` files), attaches frozen benchmark weights from
     `hachiko123/danks-v51-step2-payload`, and strictly mounts & SHA-256-verifies
     `v51-dual-u0080` (`deploy_actor_u0080.pt`, full SHA-256
     `c1c0f2fc9d7f8f831dfb69e7f2954b538974fdabfd370cab4166d63b70d5b760`) from
     `hachiko123/danks-v51-step3-dual-50k-solo-20k` (fail-closed; NEVER falls back to A100).
  2. Builds C++20 `_danks_v5_cpp` (`--march native`) and runs `test_v5_dual_shared.py` preflight.
  3. Zero-overlap 4-segment seeds: `dev_select = 615_000_000` (300 deals),
     `dev_val = 615_100_000` (1,000 deals), `shared_final_locked = 640_000_000` (untouched),
     never touches normal solo/dual `630M` or archived `700M`.

Environment overrides (optional):
  DUAL_SHARED_STAGE       : "1b" (default) or "1a"
  DUAL_SHARED_GIT_URL     : git repo URL (default: https://github.com/Hachiko123456/DanKS.git)
  DUAL_SHARED_GIT_BRANCH  : git branch (default: feat/v5-dual-shared-hand)
  DUAL_SHARED_SEED        : paired RNG seed (default: 20261215)
  DUAL_SHARED_GPU_GAMES   : games per update (default: 512)
  DUAL_SHARED_WARMUP_UPDS : Critic warmup updates (default: 6 in 1b, 4 in 1a)
  DUAL_SHARED_ACTOR_UPDS  : post-warmup Actor updates (default: 40)
  DUAL_SHARED_PFSP_PROB   : Shared-PFSP mix (default: 0.0)
  DUAL_SHARED_EVAL_DEALS  : dev_val paired eval deals (default: 1000 -> 2,000 games/matchup)
  DUAL_SHARED_DIAG_DEALS  : Step 1-3 zero-train probe deals (default: 0 in 1b, 500 in 1a)
  DUAL_SHARED_SKIP_CTRL   : "1" to run only the primary GPU 0 arm (single-arm debug)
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

STAGE = os.environ.get("DUAL_SHARED_STAGE", "1b").strip().lower()
if STAGE not in ("1a", "1b"):
    raise ValueError(f"Unsupported DUAL_SHARED_STAGE={STAGE!r}; expected '1a' or '1b'")

GIT_URL = os.environ.get("DUAL_SHARED_GIT_URL", "https://github.com/Hachiko123456/DanKS.git")
GIT_BRANCH = os.environ.get("DUAL_SHARED_GIT_BRANCH", "feat/v5-dual-shared-hand")
SEED = int(os.environ.get("DUAL_SHARED_SEED", "20261215"))
GAMES_PER_UPDATE = int(os.environ.get("DUAL_SHARED_GPU_GAMES", "512"))
WARMUP_UPDATES = int(
    os.environ.get("DUAL_SHARED_WARMUP_UPDS", "6" if STAGE == "1b" else "4")
)
ACTOR_UPDATES = int(os.environ.get("DUAL_SHARED_ACTOR_UPDS", "40"))
PFSP_PROB = float(os.environ.get("DUAL_SHARED_PFSP_PROB", "0.0"))
EVAL_DEALS = int(os.environ.get("DUAL_SHARED_EVAL_DEALS", "1000"))
DIAG_DEALS = int(
    os.environ.get("DUAL_SHARED_DIAG_DEALS", "0" if STAGE == "1b" else "500")
)
SKIP_SECOND_ARM = os.environ.get("DUAL_SHARED_SKIP_CTRL", "0").strip() == "1"
EXPECTED_U0080_SHA256 = "c1c0f2fc9d7f8f831dfb69e7f2954b538974fdabfd370cab4166d63b70d5b760"

WORK_ROOT = Path(os.environ.get("DUAL_SHARED_WORK_ROOT", "/kaggle/working")).resolve()
OUT_ROOT = WORK_ROOT / "out_dual_shared"
# Clone into /tmp so /kaggle/working stays clean (avoids polluting Kaggle's 500-file output limit with .git files)
REPO_DIR = Path(os.environ.get("DUAL_SHARED_REPO_DIR", "/tmp/DanKS")).resolve()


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


def _tail(path: Path) -> str:
    try:
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        return lines[-1] if lines else "(starting...)"
    except OSError:
        return "(starting...)"


def _run_parallel_pair(
    *,
    tag: str,
    label0: str,
    cmd0: list[str],
    log0: Path,
    label1: str,
    cmd1: list[str],
    log1: Path,
    cwd: Path,
    heartbeat_sec: int = 60,
) -> None:
    print(f"[PARALLEL {tag}] Launching {label0} (GPU 0) + {label1} (GPU 1) simultaneously!", flush=True)
    log0.parent.mkdir(parents=True, exist_ok=True)
    log1.parent.mkdir(parents=True, exist_ok=True)
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    env1 = dict(os.environ, CUDA_VISIBLE_DEVICES="1")
    f0 = log0.open("w", encoding="utf-8")
    f1 = log1.open("w", encoding="utf-8")
    t_par = time.perf_counter()
    try:
        p0 = subprocess.Popen(cmd0, cwd=str(cwd), env=env0, stdout=f0, stderr=subprocess.STDOUT)
        p1 = subprocess.Popen(cmd1, cwd=str(cwd), env=env1, stdout=f1, stderr=subprocess.STDOUT)
        while p0.poll() is None or p1.poll() is None:
            time.sleep(heartbeat_sec)
            f0.flush()
            f1.flush()
            dt_m = (time.perf_counter() - t_par) / 60.0
            print(
                f"[HEARTBEAT {tag} {dt_m:.1f}m]\n"
                f"  GPU0({label0}): {_tail(log0)}\n"
                f"  GPU1({label1}): {_tail(log1)}",
                flush=True,
            )
        rc0 = p0.wait()
        rc1 = p1.wait()
    finally:
        f0.close()
        f1.close()
    print(
        f"[PARALLEL {tag} DONE {(time.perf_counter() - t_par)/60.0:.1f}m] rc0={rc0} rc1={rc1}\n"
        f"  GPU0({label0}) final: {_tail(log0)}\n"
        f"  GPU1({label1}) final: {_tail(log1)}",
        flush=True,
    )
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Parallel {tag} failed: {label0}_rc={rc0}, {label1}_rc={rc1}")


def _find_weight(filename: str, *, prefer_substr: str = "") -> Path | None:
    search_roots = [Path("/kaggle/input"), WORK_ROOT, REPO_DIR / "runs"]
    hits: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for hit in root.rglob(filename):
            if hit.is_file():
                hits.append(hit.resolve())
    if not hits:
        return None
    if prefer_substr:
        for h in hits:
            if prefer_substr in str(h).replace("\\", "/"):
                return h
    return hits[0]


def _resolve_arm_ckpt(out_dir: Path, fallback_name: str) -> Path:
    best_p = out_dir / "best_deploy.pt"
    if best_p.is_file():
        return best_p
    fb = out_dir / fallback_name
    if fb.is_file():
        return fb
    raise FileNotFoundError(f"No deploy checkpoint found under {out_dir} (checked best_deploy.pt and {fallback_name})")


def main() -> int:
    t0 = time.perf_counter()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(
        f"[CONFIG] stage={STAGE} seed={SEED} gpu_games={GAMES_PER_UPDATE} "
        f"updates={WARMUP_UPDATES}w+{ACTOR_UPDATES}a diag_deals={DIAG_DEALS} eval_deals={EVAL_DEALS}",
        flush=True,
    )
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

    # 3. Build C++20 native extension + verify shared-hand unit tests (including Stage 1B zero-drift tests)
    _run(
        [sys.executable, "versions/v5/native/build_native.py", "--march", "native", "--verify"],
        cwd=REPO_DIR,
        log_path=OUT_ROOT / "03_build_native.log",
    )
    _run(
        [sys.executable, "-m", "pytest", "versions/v5/tests/test_v5_dual_shared.py", "-v"],
        cwd=REPO_DIR,
        log_path=OUT_ROOT / "04_preflight_tests.log",
    )

    # 4. Strictly locate & SHA-256-verify frozen v51-dual-u0080 (NEVER fall back to A100!)
    u0080_p = _find_weight("deploy_actor_u0080.pt", prefer_substr="dual_50k_s1")
    if u0080_p is None:
        raise FileNotFoundError(
            "FATAL: deploy_actor_u0080.pt not found in /kaggle/input or workspace. "
            "Mount kernel output `hachiko123/danks-v51-step3-dual-50k-solo-20k` (or a dataset "
            "containing deploy_actor_u0080.pt). Automatic fallback to A100 is strictly forbidden."
        )
    u0080_sha = _sha256(u0080_p)
    if u0080_sha.lower() != EXPECTED_U0080_SHA256:
        raise RuntimeError(
            f"FATAL: deploy_actor_u0080.pt SHA-256 mismatch at {u0080_p}: "
            f"expected {EXPECTED_U0080_SHA256}, got {u0080_sha}"
        )
    init_ckpt = u0080_p

    v46_p = _find_weight("v46_r2_iter03_best_cand.pt")
    hco_avg_p = _find_weight("v5_hco_room_avg_deploy.pt")
    hco_win_p = _find_weight("v5_hco_winner_deploy.pt")
    fable_p = _find_weight("fabledan_weights.npz")

    print(
        f"[WEIGHTS VERIFIED] u0080={init_ckpt} (sha256={u0080_sha[:12]}... OK) | v46={v46_p} | "
        f"hco_avg={hco_avg_p} | hco_win={hco_win_p} | fable={fable_p}",
        flush=True,
    )

    # 5. Optional Step 1-3 Zero-Training Defect Diagnostic & Partner-Belief Probe (default 0 in Stage 1B)
    if DIAG_DEALS > 0 and v46_p is not None:
        _run(
            [
                sys.executable,
                "versions/v5/DanKS_v5/rl/diag_dual_shared_step1_3.py",
                "--u0080-ckpt",
                str(init_ckpt),
                "--expected-u0080-sha256",
                EXPECTED_U0080_SHA256,
                "--v46-ckpt",
                str(v46_p),
                "--seed-base",
                "615000000",
                "--n-deals",
                str(DIAG_DEALS),
                "--amp-dtype",
                "float32",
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

    # 6. Parallel T4x2 Controlled PPO Training
    import torch

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    print(f"[GPU] Detected {n_gpus} CUDA device(s)", flush=True)
    run_parallel = (n_gpus >= 2) and (not SKIP_SECOND_ARM)
    threads_per_proc = "2" if run_parallel else "4"

    def _build_train_cmd(
        *,
        arm: str,
        out_dir: Path,
        extra_args: list[str] | None = None,
    ) -> list[str]:
        cmd = [
            sys.executable,
            "versions/v5/DanKS_v5/rl/train_dual_shared_v5.py",
            "--arm",
            arm,
            "--out-dir",
            str(out_dir),
            "--init-ckpt",
            str(init_ckpt),
            "--expected-init-sha256",
            EXPECTED_U0080_SHA256,
            "--dev-seed-base",
            "615000000",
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
            threads_per_proc,
            "--save-full-state",
        ]
        if extra_args:
            cmd += extra_args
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

    def _build_eval_cmd(
        *,
        candidate: Path,
        out_json: Path,
        export_onnx: Path | None,
        control: Path | None = None,
        num_threads: str = "4",
    ) -> list[str]:
        cmd = [
            sys.executable,
            "versions/v5/DanKS_v5/rl/eval_dual_shared_acceptance.py",
            "--candidate",
            str(candidate),
            "--baseline",
            str(init_ckpt),
            "--expected-baseline-sha256",
            EXPECTED_U0080_SHA256,
            "--split",
            "dev_val",
            "--amp-dtype",
            "float32",
            "--n-deals",
            str(EVAL_DEALS),
            "--guardrail-deals",
            str(EVAL_DEALS),
            "--num-envs",
            "64",
            "--num-threads",
            num_threads,
            "--out-json",
            str(out_json),
        ]
        if export_onnx is not None:
            cmd += ["--export-onnx", str(export_onnx)]
        if control is not None and control.is_file():
            cmd += ["--control", str(control)]
        if v46_p is not None:
            cmd += ["--v46-ckpt", str(v46_p)]
        if hco_avg_p is not None:
            cmd += ["--hco-avg-ckpt", str(hco_avg_p)]
        if fable_p is not None:
            cmd += ["--fabledan-weights", str(fable_p)]
        else:
            cmd += ["--disable-fabledan"]
        return cmd

    if STAGE == "1b":
        # Stage 1B: Frozen-Backbone Adapter vs Differential-LR Joint Fine-Tuning
        arm0_name = "frozen_adapter"
        arm1_name = "diff_lr_joint"
        arm0_dir = OUT_ROOT / f"arm_{arm0_name}"
        arm1_dir = OUT_ROOT / f"arm_{arm1_name}"

        cmd0 = _build_train_cmd(
            arm="shared_full",
            out_dir=arm0_dir,
            extra_args=[
                "--freeze-base-backbone",
                "--freeze-belief-head",
                "--partner-lr",
                "3e-4",
                "--partner-lr-min",
                "7.5e-5",
                "--ppo-epochs",
                "2",
                "--clip-eps",
                "0.15",
                "--ent-coef",
                "0.0005",
                "--ref-kl-coef",
                "0.005",
                "--ref-kl-coef-end",
                "0.005",
            ],
        )
        cmd1 = _build_train_cmd(
            arm="shared_full",
            out_dir=arm1_dir,
            extra_args=[
                "--freeze-belief-head",
                "--actor-lr",
                "5e-6",
                "--actor-lr-min",
                "2e-6",
                "--partner-lr",
                "3e-4",
                "--partner-lr-min",
                "7.5e-5",
                "--ppo-epochs",
                "2",
                "--clip-eps",
                "0.15",
                "--ent-coef",
                "0.0005",
                "--ref-kl-coef",
                "0.02",
                "--ref-kl-coef-end",
                "0.02",
            ],
        )

        if SKIP_SECOND_ARM:
            _run(cmd0, cwd=REPO_DIR, log_path=OUT_ROOT / f"06a_train_{arm0_name}.log")
        elif run_parallel:
            _run_parallel_pair(
                tag="TRAIN_STAGE1B",
                label0=arm0_name,
                cmd0=cmd0,
                log0=OUT_ROOT / f"06a_train_{arm0_name}_gpu0.log",
                label1=arm1_name,
                cmd1=cmd1,
                log1=OUT_ROOT / f"06b_train_{arm1_name}_gpu1.log",
                cwd=REPO_DIR,
            )
        else:
            _run(cmd0, cwd=REPO_DIR, log_path=OUT_ROOT / f"06a_train_{arm0_name}.log")
            _run(cmd1, cwd=REPO_DIR, log_path=OUT_ROOT / f"06b_train_{arm1_name}.log")

        # 7. Zero-Overlap dev_val Evaluation (1,000 deals, FP32 TF32-off) for BOTH arms in parallel!
        ckpt0 = _resolve_arm_ckpt(arm0_dir, "final_deploy_shared_full.pt")
        eval0_json = OUT_ROOT / f"eval_dev_val_{arm0_name}.json"
        onnx0_tmp = OUT_ROOT / f"_tmp_{arm0_name}.onnx"

        if SKIP_SECOND_ARM:
            ev0_cmd = _build_eval_cmd(
                candidate=ckpt0,
                out_json=eval0_json,
                export_onnx=onnx0_tmp,
                num_threads="4",
            )
            _run(ev0_cmd, cwd=REPO_DIR, log_path=OUT_ROOT / f"07a_eval_{arm0_name}.log")
            arm_results = {arm0_name: (ckpt0, eval0_json, onnx0_tmp)}
        else:
            ckpt1 = _resolve_arm_ckpt(arm1_dir, "final_deploy_shared_full.pt")
            eval1_json = OUT_ROOT / f"eval_dev_val_{arm1_name}.json"
            onnx1_tmp = OUT_ROOT / f"_tmp_{arm1_name}.onnx"

            ev0_cmd = _build_eval_cmd(
                candidate=ckpt0,
                out_json=eval0_json,
                export_onnx=onnx0_tmp,
                num_threads=threads_per_proc,
            )
            ev1_cmd = _build_eval_cmd(
                candidate=ckpt1,
                out_json=eval1_json,
                export_onnx=onnx1_tmp,
                num_threads=threads_per_proc,
            )
            if run_parallel:
                _run_parallel_pair(
                    tag="EVAL_STAGE1B",
                    label0=arm0_name,
                    cmd0=ev0_cmd,
                    log0=OUT_ROOT / f"07a_eval_{arm0_name}_gpu0.log",
                    label1=arm1_name,
                    cmd1=ev1_cmd,
                    log1=OUT_ROOT / f"07b_eval_{arm1_name}_gpu1.log",
                    cwd=REPO_DIR,
                )
            else:
                _run(ev0_cmd, cwd=REPO_DIR, log_path=OUT_ROOT / f"07a_eval_{arm0_name}.log")
                _run(ev1_cmd, cwd=REPO_DIR, log_path=OUT_ROOT / f"07b_eval_{arm1_name}.log")
            arm_results = {
                arm0_name: (ckpt0, eval0_json, onnx0_tmp),
                arm1_name: (ckpt1, eval1_json, onnx1_tmp),
            }

        # Select winning arm by primary H2H EV vs u0080 on zero-overlap dev_val and finalize ONNX
        arm_metrics: dict[str, dict[str, object]] = {}
        best_arm = arm0_name
        best_ev = -1e9
        for name, (ckpt_p, ev_json_p, _) in arm_results.items():
            rep = json.loads(ev_json_p.read_text(encoding="utf-8"))
            h2h = rep["primary_h2h"]
            ev_mean = float(h2h["ev"]["mean"])
            g_v46 = rep.get("guardrails", {}).get("vs_v46", {}).get("paired_cand_minus_base", {}).get("delta_ev", {})
            g_hco = rep.get("guardrails", {}).get("vs_hco_avg", {}).get("paired_cand_minus_base", {}).get("delta_ev", {})
            g_fb = rep.get("guardrails", {}).get("vs_fabledan", {}).get("cand", {})
            arm_metrics[name] = {
                "ckpt": str(ckpt_p),
                "ckpt_sha256": _sha256(ckpt_p),
                "eval_json": str(ev_json_p),
                "primary_h2h_ev": ev_mean,
                "primary_h2h_ci95": h2h["ev"]["ci95"],
                "primary_h2h_wr_pct": h2h["wr_pct"],
                "feed_1t_hit_pct": h2h["defects"]["feed_1t_hit_pct"],
                "redundant_bomb_pct": h2h["defects"]["redundant_bomb_pct"],
                "vs_v46_delta_ev": g_v46.get("mean"),
                "vs_hco_avg_delta_ev": g_hco.get("mean"),
                "vs_fabledan_wr_pct": g_fb.get("wr_pct"),
                "verdict": rep.get("verdict"),
            }
            if ev_mean > best_ev:
                best_ev = ev_mean
                best_arm = name

        final_onnx = OUT_ROOT / "danks_v5_dual_shared_stage1b.onnx"
        winner_ckpt, winner_eval, winner_tmp_onnx = arm_results[best_arm]
        shutil.copy2(winner_tmp_onnx, final_onnx)
        for _, (_, _, tmp_onnx) in arm_results.items():
            if tmp_onnx.is_file():
                tmp_onnx.unlink()

        summary = {
            "stage": "1b",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "total_elapsed_s": round(time.perf_counter() - t0, 1),
            "init_ckpt": str(init_ckpt),
            "init_ckpt_sha256": u0080_sha,
            "winner_arm": best_arm,
            "winner_ckpt": str(winner_ckpt),
            "winner_ckpt_sha256": _sha256(winner_ckpt),
            "winner_eval_json": str(winner_eval),
            "onnx_path": str(final_onnx),
            "onnx_sha256": _sha256(final_onnx),
            "arms": arm_metrics,
        }
        (OUT_ROOT / "session_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"\n[ALL DONE STAGE 1B] elapsed={summary['total_elapsed_s']}s winner={best_arm} "
            f"(dev_val EV={best_ev:+.4f}) summary={OUT_ROOT / 'session_summary.json'}",
            flush=True,
        )
        return 0

    # Legacy Stage 1A path: shared_full vs blind_control
    shared_dir = OUT_ROOT / "arm_shared_full"
    ctrl_dir = OUT_ROOT / "arm_blind_control"
    cmd_shared = _build_train_cmd(arm="shared_full", out_dir=shared_dir)
    cmd_ctrl = _build_train_cmd(arm="blind_control", out_dir=ctrl_dir)

    if SKIP_SECOND_ARM:
        _run(cmd_shared, cwd=REPO_DIR, log_path=OUT_ROOT / "06_train_shared_full.log")
    elif run_parallel:
        _run_parallel_pair(
            tag="TRAIN_STAGE1A",
            label0="shared",
            cmd0=cmd_shared,
            log0=OUT_ROOT / "06a_train_shared_full_gpu0.log",
            label1="ctrl",
            cmd1=cmd_ctrl,
            log1=OUT_ROOT / "06b_train_blind_control_gpu1.log",
            cwd=REPO_DIR,
        )
    else:
        _run(cmd_shared, cwd=REPO_DIR, log_path=OUT_ROOT / "06a_train_shared_full.log")
        _run(cmd_ctrl, cwd=REPO_DIR, log_path=OUT_ROOT / "06b_train_blind_control.log")

    best_shared = _resolve_arm_ckpt(shared_dir, "final_deploy_shared_full.pt")
    best_ctrl = (
        _resolve_arm_ckpt(ctrl_dir, "final_deploy_blind_control.pt")
        if not SKIP_SECOND_ARM
        else None
    )
    eval_cmd = _build_eval_cmd(
        candidate=best_shared,
        out_json=OUT_ROOT / "eval_615m_dev_val_paired_dual_shared.json",
        export_onnx=OUT_ROOT / "danks_v5_dual_shared.onnx",
        control=best_ctrl,
        num_threads="4",
    )
    _run(eval_cmd, cwd=REPO_DIR, log_path=OUT_ROOT / "07_eval_615m_and_onnx.log")

    summary = {
        "stage": "1a",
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
