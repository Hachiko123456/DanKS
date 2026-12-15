# %% [code]
"""One-Click L4 / T4x2 Parallel Runner for the 3.9M Compact Native Twin Verification Experiment.

Runs the full Route-3 pure-neural verification end-to-end:
  1. Hardware detection:
       - Single L4 / A100 (>= 16 GB VRAM): launches BOTH 3.9M twins concurrently on `cuda:0`
       - Multi-GPU (e.g. Kaggle T4x2): launches `native_shared` on GPU 0 and `compact_blind` on GPU 1
       - Smaller single GPU / CPU: runs both arms sequentially
  2. Weight discovery & strict SHA-256 verification of frozen `v51-dual-u0080`
     (`c1c0f2fc9d7f8f831dfb69e7f2954b538974fdabfd370cab4166d63b70d5b760`; fail-closed, zero A100 fallback),
     with optional automatic Kaggle CLI download if Kaggle credentials are configured.
  3. Native C++20 `_danks_v5_cpp` build (`--march native --verify`) + `test_v5_compact_native_twin.py` preflight.
  4. Phase 1: Shared Streaming KL Distillation cold-start from `u0080` (`< 1.5 GB` RAM, identical minibatches).
  5. Phase 2: Parallel Controlled Native PPO RL (`Compact-NativeShared` vs `Compact-Blind`, identical deals/opps,
     sliding EMA Ref-KL `tau=0.05`).
  6. Phase 3: Zero-overlap `dev_val` (`615_100_000`, 1,000 deals, FP32 TF32-off) direct H2H + `vs u0080` +
     unseen third-party guardrails (`V4.6`, `HCO-Avg`, `FableDan`) + 200-state counterfactual partner-swap &
     2-enemy invariance audit + opset-18 ONNX export & ORT parity.

Profiles (`--profile` or `TWIN_PROFILE` env var):
  - `standard` (DEFAULT, ~35-45 min on single L4): 15,360g distill + 40,960g RL (6w+80a x 512g) + 1,000-deal dev_val
  - `fast`     (~22-30 min on single L4):          10,240g distill + 25,600g RL (6w+50a x 512g) + 1,000-deal dev_val
  - `smoke`    (~3-5 min local verification):         512g distill +     96g RL (1w+2a  x  32g) +    32-deal smoke
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

EXPECTED_U0080_SHA256 = "c1c0f2fc9d7f8f831dfb69e7f2954b538974fdabfd370cab4166d63b70d5b760"
DEFAULT_GIT_URL = "https://github.com/Hachiko123456/DanKS.git"
DEFAULT_GIT_BRANCH = "feat/v5-dual-shared-hand"

PROFILES: dict[str, dict[str, Any]] = {
    "standard": {
        "distill_games": 15360,
        "distill_chunk_games": 512,
        "distill_eval_deals": 300,
        "games_per_update": 512,
        "warmup_updates": 6,
        "actor_updates": 80,
        "dev_eval_every": 10,
        "dev_eval_deals": 300,
        "milestone_every": 20,
        "eval_split": "dev_val",
        "eval_deals": 1000,
        "guardrail_deals": 1000,
        "audit_states": 200,
    },
    "fast": {
        "distill_games": 10240,
        "distill_chunk_games": 512,
        "distill_eval_deals": 300,
        "games_per_update": 512,
        "warmup_updates": 6,
        "actor_updates": 50,
        "dev_eval_every": 10,
        "dev_eval_deals": 300,
        "milestone_every": 10,
        "eval_split": "dev_val",
        "eval_deals": 1000,
        "guardrail_deals": 1000,
        "audit_states": 200,
    },
    "smoke": {
        "distill_games": 512,
        "distill_chunk_games": 256,
        "distill_eval_deals": 16,
        "games_per_update": 32,
        "warmup_updates": 1,
        "actor_updates": 2,
        "dev_eval_every": 2,
        "dev_eval_deals": 16,
        "milestone_every": 2,
        "eval_split": "smoke",
        "eval_deals": 32,
        "guardrail_deals": 32,
        "audit_states": 32,
    },
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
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


def _run_parallel_twins(
    *,
    tag: str,
    label0: str,
    cmd0: list[str],
    log0: Path,
    env0: dict[str, str],
    label1: str,
    cmd1: list[str],
    log1: Path,
    env1: dict[str, str],
    cwd: Path,
    heartbeat_sec: int = 60,
) -> None:
    print(f"\n[PARALLEL {tag}] Launching {label0} + {label1} simultaneously!", flush=True)
    log0.parent.mkdir(parents=True, exist_ok=True)
    log1.parent.mkdir(parents=True, exist_ok=True)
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
                f"  {label0}: {_tail(log0)}\n"
                f"  {label1}: {_tail(log1)}",
                flush=True,
            )
        rc0 = p0.wait()
        rc1 = p1.wait()
    finally:
        f0.close()
        f1.close()
    print(
        f"[PARALLEL {tag} DONE {(time.perf_counter() - t_par) / 60.0:.1f}m] rc0={rc0} rc1={rc1}\n"
        f"  {label0} final: {_tail(log0)}\n"
        f"  {label1} final: {_tail(log1)}",
        flush=True,
    )
    if rc0 != 0 or rc1 != 0:
        raise RuntimeError(f"Parallel {tag} failed: {label0}_rc={rc0}, {label1}_rc={rc1}")


def _detect_repo_root(explicit_repo: Path | None) -> Path:
    if explicit_repo is not None:
        return explicit_repo.resolve()
    this_file = Path(__file__).resolve()
    cand = this_file.parents[3] if len(this_file.parents) >= 4 else Path.cwd()
    if (cand / "versions/v5/DanKS_v5/rl/train_compact_native_twin.py").is_file():
        return cand
    env_repo = os.environ.get("TWIN_REPO_DIR", "").strip()
    if env_repo:
        return Path(env_repo).resolve()
    if Path("/kaggle/working").exists():
        return Path("/tmp/DanKS")
    return Path("/content/DanKS") if Path("/content").exists() else (Path.cwd() / "DanKS")


def _search_roots(repo_dir: Path, work_root: Path, weights_dir: Path | None) -> list[Path]:
    roots: list[Path] = []
    if weights_dir is not None:
        roots.append(weights_dir.resolve())
    env_w = os.environ.get("DANKS_WEIGHTS_DIR", "").strip()
    if env_w:
        roots.append(Path(env_w).resolve())
    for p in (
        work_root / "weights_cache",
        Path("/kaggle/input"),
        Path("/content/drive/MyDrive/DanKS_weights"),
        Path("/content/drive/MyDrive/DanKS"),
        Path("/content/drive/MyDrive"),
        repo_dir / "runs",
        work_root,
    ):
        if p.exists() and p not in roots:
            roots.append(p)
    return roots


def _find_weight(filename: str, roots: list[Path], *, prefer_substr: str = "") -> Path | None:
    hits: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        # Guard against scanning giant Drive roots deeper than 4 levels
        is_drive_root = root == Path("/content/drive/MyDrive")
        if is_drive_root:
            for depth_pat in (filename, f"*/{filename}", f"*/*/{filename}", f"*/*/*/{filename}"):
                for hit in root.glob(depth_pat):
                    if hit.is_file():
                        hits.append(hit.resolve())
        else:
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


def _has_kaggle_creds() -> bool:
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    cfg_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle")))
    return (cfg_dir / "kaggle.json").is_file()


def _try_kaggle_download_weights(cache_dir: Path, log_dir: Path, *, need_u0080: bool, need_payload: bool) -> None:
    if not _has_kaggle_creds():
        return
    kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        _run(
            [sys.executable, "-m", "pip", "install", "-q", "kaggle"],
            cwd=cache_dir.parent,
            log_path=log_dir / "02b_pip_kaggle.log",
        )
        kaggle_exe = shutil.which("kaggle")
    if kaggle_exe is None:
        return
    cache_dir.mkdir(parents=True, exist_ok=True)
    if need_u0080:
        u_dir = cache_dir / "step3_u0080"
        u_dir.mkdir(parents=True, exist_ok=True)
        print("[WEIGHTS] Downloading frozen v51-dual-u0080 from Kaggle kernel output...", flush=True)
        _run(
            [kaggle_exe, "kernels", "output", "hachiko123/danks-v51-step3-dual-50k-solo-20k", "-p", str(u_dir)],
            cwd=cache_dir,
            log_path=log_dir / "02c_kaggle_dl_u0080.log",
        )
    if need_payload:
        p_dir = cache_dir / "step2_payload"
        p_dir.mkdir(parents=True, exist_ok=True)
        print("[WEIGHTS] Downloading frozen benchmark guardrails from Kaggle dataset...", flush=True)
        _run(
            [kaggle_exe, "datasets", "download", "-d", "hachiko123/danks-v51-step2-payload", "-p", str(p_dir), "--unzip"],
            cwd=cache_dir,
            log_path=log_dir / "02d_kaggle_dl_payload.log",
        )


def _resolve_arm_ckpt(out_dir: Path, fallback_name: str) -> Path:
    best_p = out_dir / "best_deploy.pt"
    if best_p.is_file():
        return best_p
    fb = out_dir / fallback_name
    if fb.is_file():
        return fb
    raise FileNotFoundError(f"No deploy checkpoint found under {out_dir}")


def _detect_execution_topology(force_sequential: bool) -> dict[str, Any]:
    import torch

    cpu_count = max(2, int(os.cpu_count() or 4))
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    vram_gbs: list[float] = []
    gpu_names: list[str] = []
    for i in range(n_gpus):
        props = torch.cuda.get_device_properties(i)
        vram_gbs.append(round(float(props.total_memory) / float(1024**3), 2))
        gpu_names.append(str(props.name))

    if force_sequential or n_gpus == 0:
        mode = "sequential"
        threads_rl = max(2, min(8, cpu_count))
    elif n_gpus >= 2:
        mode = "parallel_multi_gpu"
        threads_rl = max(2, min(6, cpu_count // 2))
    elif vram_gbs[0] >= 16.0:
        # Single L4 (24 GB) / A100 (40-80 GB): BOTH 3.9M twins fit easily (~6-8 GB total VRAM)!
        mode = "parallel_single_gpu"
        threads_rl = max(2, min(6, cpu_count // 2))
    else:
        mode = "sequential"
        threads_rl = max(2, min(6, cpu_count))

    return {
        "cpu_count": cpu_count,
        "n_gpus": n_gpus,
        "gpu_names": gpu_names,
        "vram_gbs": vram_gbs,
        "rl_mode": mode,
        "threads_single": max(2, min(8, cpu_count)),
        "threads_rl": threads_rl,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="L4 / T4x2 Parallel Runner for 3.9M Compact Native Twin Verification."
    )
    parser.add_argument(
        "--profile",
        choices=("standard", "fast", "smoke"),
        default=os.environ.get("TWIN_PROFILE", "standard").strip().lower(),
    )
    parser.add_argument("--repo-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--git-url", type=str, default=os.environ.get("TWIN_GIT_URL", DEFAULT_GIT_URL))
    parser.add_argument("--git-branch", type=str, default=os.environ.get("TWIN_GIT_BRANCH", DEFAULT_GIT_BRANCH))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("TWIN_SEED", "20261216")))
    parser.add_argument("--distill-games", type=int, default=None)
    parser.add_argument("--actor-updates", type=int, default=None)
    parser.add_argument("--eval-deals", type=int, default=None)
    parser.add_argument("--skip-build", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--skip-onnx", action="store_true")
    parser.add_argument("--force-sequential", action="store_true", default=(os.environ.get("TWIN_FORCE_SEQUENTIAL", "0") == "1"))
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    prof = dict(PROFILES[args.profile])
    if args.distill_games is not None or os.environ.get("TWIN_DISTILL_GAMES"):
        prof["distill_games"] = int(args.distill_games or os.environ["TWIN_DISTILL_GAMES"])
    if args.actor_updates is not None or os.environ.get("TWIN_ACTOR_UPDATES"):
        prof["actor_updates"] = int(args.actor_updates or os.environ["TWIN_ACTOR_UPDATES"])
    if args.eval_deals is not None or os.environ.get("TWIN_EVAL_DEALS"):
        val_d = int(args.eval_deals or os.environ["TWIN_EVAL_DEALS"])
        prof["eval_deals"] = val_d
        prof["guardrail_deals"] = val_d

    repo_dir = _detect_repo_root(args.repo_dir)
    if args.out_dir is not None:
        out_root = args.out_dir.resolve()
    elif os.environ.get("TWIN_OUT_DIR"):
        out_root = Path(os.environ["TWIN_OUT_DIR"]).resolve()
    elif Path("/kaggle/working").exists():
        out_root = Path("/kaggle/working/out_compact_twin_l4")
    elif Path("/content").exists():
        out_root = Path("/content/out_compact_twin_l4")
    else:
        out_root = (repo_dir / "runs" / f"compact_native_twin_{args.profile}").resolve()

    work_root = out_root.parent
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir = out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[TWIN L4 RUNNER] profile={args.profile} seed={args.seed} "
        f"distill={prof['distill_games']}g rl={prof['warmup_updates']}w+{prof['actor_updates']}a x {prof['games_per_update']}g "
        f"eval={prof['eval_split']}({prof['eval_deals']} deals) out={out_root}",
        flush=True,
    )

    if shutil.which("nvidia-smi"):
        _run(["nvidia-smi"], cwd=work_root, log_path=log_dir / "00_nvidia_smi.log")

    # 1. Stage repository if not already cloned
    trainer_rel = Path("versions/v5/DanKS_v5/rl/train_compact_native_twin.py")
    if not (repo_dir / trainer_rel).is_file():
        if repo_dir.exists():
            shutil.rmtree(repo_dir)
        _run(
            ["git", "clone", "--depth", "1", "--branch", args.git_branch, args.git_url, str(repo_dir)],
            cwd=work_root,
            log_path=log_dir / "01_git_clone.log",
        )

    # 2. Ensure required Python packages
    needed_pkgs = []
    check_pkgs = ("pybind11", "pytest") if args.skip_onnx else ("pybind11", "pytest", "onnx", "onnxruntime")
    for pkg in check_pkgs:
        try:
            __import__(pkg)
        except ImportError:
            needed_pkgs.append(pkg)
    if needed_pkgs:
        _run(
            [sys.executable, "-m", "pip", "install", "-q", *needed_pkgs],
            cwd=repo_dir,
            log_path=log_dir / "02_pip_deps.log",
        )

    # 3. Build C++20 native extension + preflight unit tests
    if not args.skip_build:
        _run(
            [sys.executable, "versions/v5/native/build_native.py", "--march", "native", "--verify"],
            cwd=repo_dir,
            log_path=log_dir / "03_build_native.log",
        )
    if not args.skip_tests:
        _run(
            [sys.executable, "-m", "pytest", "versions/v5/tests/test_v5_compact_native_twin.py", "-v"],
            cwd=repo_dir,
            log_path=log_dir / "04_preflight_tests.log",
        )

    # 4. Locate & strictly SHA-256 verify frozen weights (auto-download via Kaggle CLI if available)
    roots = _search_roots(repo_dir, work_root, args.weights_dir)
    u0080_p = _find_weight("deploy_actor_u0080.pt", roots, prefer_substr="dual_50k_s1")
    v46_p = _find_weight("v46_r2_iter03_best_cand.pt", roots)
    hco_avg_p = _find_weight("v5_hco_room_avg_deploy.pt", roots)
    hco_win_p = _find_weight("v5_hco_winner_deploy.pt", roots)
    fable_p = _find_weight("fabledan_weights.npz", roots)

    if u0080_p is None or v46_p is None or hco_avg_p is None or fable_p is None:
        _try_kaggle_download_weights(
            work_root / "weights_cache",
            log_dir,
            need_u0080=(u0080_p is None),
            need_payload=(v46_p is None or hco_avg_p is None or hco_win_p is None or fable_p is None),
        )
        roots = _search_roots(repo_dir, work_root, args.weights_dir)
        u0080_p = u0080_p or _find_weight("deploy_actor_u0080.pt", roots, prefer_substr="dual_50k_s1")
        v46_p = v46_p or _find_weight("v46_r2_iter03_best_cand.pt", roots)
        hco_avg_p = hco_avg_p or _find_weight("v5_hco_room_avg_deploy.pt", roots)
        hco_win_p = hco_win_p or _find_weight("v5_hco_winner_deploy.pt", roots)
        fable_p = fable_p or _find_weight("fabledan_weights.npz", roots)

    if u0080_p is None:
        raise FileNotFoundError(
            "FATAL: deploy_actor_u0080.pt not found. Set DANKS_WEIGHTS_DIR, mount Google Drive / "
            "Kaggle inputs, or configure ~/.kaggle/kaggle.json. Silent fallback to A100 is forbidden."
        )
    u0080_sha = _sha256(u0080_p)
    if u0080_sha.lower() != EXPECTED_U0080_SHA256:
        raise RuntimeError(
            f"FATAL: deploy_actor_u0080.pt SHA-256 mismatch at {u0080_p}: "
            f"expected {EXPECTED_U0080_SHA256}, got {u0080_sha}"
        )

    topo = _detect_execution_topology(force_sequential=bool(args.force_sequential))
    print(
        f"[TOPOLOGY] {topo}\n"
        f"[WEIGHTS VERIFIED] u0080={u0080_p} (sha256={u0080_sha[:12]}... OK)\n"
        f"  v46={v46_p}\n  hco_avg={hco_avg_p}\n  hco_win={hco_win_p}\n  fable={fable_p}",
        flush=True,
    )

    trainer_script = str(trainer_rel)
    distill_dir = out_root / "phase1_distill"
    sh_rl_dir = out_root / "phase2_rl_native_shared"
    bl_rl_dir = out_root / "phase2_rl_compact_blind"

    # 5. Phase 1: Shared Streaming KL Distillation
    distill_cmd = [
        sys.executable,
        trainer_script,
        "--mode",
        "distill",
        "--out-dir",
        str(distill_dir),
        "--u0080-ckpt",
        str(u0080_p),
        "--expected-u0080-sha256",
        EXPECTED_U0080_SHA256,
        "--seed",
        str(args.seed),
        "--distill-games",
        str(prof["distill_games"]),
        "--distill-chunk-games",
        str(prof["distill_chunk_games"]),
        "--distill-eval-deals",
        str(prof["distill_eval_deals"]),
        "--num-envs",
        "64",
        "--num-threads",
        str(topo["threads_single"]),
    ]
    _run(distill_cmd, cwd=repo_dir, log_path=log_dir / "05_phase1_distill.log")

    distilled_sh = distill_dir / "distilled_native_shared_deploy.pt"
    distilled_bl = distill_dir / "distilled_compact_blind_deploy.pt"

    # 6. Phase 2: Controlled Identical-Deal Native PPO RL (Parallel on L4 / T4x2!)
    def _build_rl_cmd(arm: str, dist_ckpt: Path, arm_out: Path) -> list[str]:
        cmd = [
            sys.executable,
            trainer_script,
            "--mode",
            "rl",
            "--arm",
            arm,
            "--out-dir",
            str(arm_out),
            "--distilled-ckpt",
            str(dist_ckpt),
            "--u0080-ckpt",
            str(u0080_p),
            "--expected-u0080-sha256",
            EXPECTED_U0080_SHA256,
            "--seed",
            str(args.seed),
            "--games-per-update",
            str(prof["games_per_update"]),
            "--warmup-updates",
            str(prof["warmup_updates"]),
            "--actor-updates",
            str(prof["actor_updates"]),
            "--eval-every",
            str(prof["dev_eval_every"]),
            "--eval-deals",
            str(prof["dev_eval_deals"]),
            "--milestone-every",
            str(prof["milestone_every"]),
            "--num-envs",
            "64",
            "--num-threads",
            str(topo["threads_rl"]),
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

    cmd_sh = _build_rl_cmd("native_shared", distilled_sh, sh_rl_dir)
    cmd_bl = _build_rl_cmd("compact_blind", distilled_bl, bl_rl_dir)

    if topo["rl_mode"] == "parallel_multi_gpu":
        _run_parallel_twins(
            tag="PHASE2_TWIN_RL_MULTI_GPU",
            label0="native_shared(GPU0)",
            cmd0=cmd_sh,
            log0=log_dir / "06a_rl_native_shared.log",
            env0=dict(os.environ, CUDA_VISIBLE_DEVICES="0"),
            label1="compact_blind(GPU1)",
            cmd1=cmd_bl,
            log1=log_dir / "06b_rl_compact_blind.log",
            env1=dict(os.environ, CUDA_VISIBLE_DEVICES="1"),
            cwd=repo_dir,
        )
    elif topo["rl_mode"] == "parallel_single_gpu":
        env_shared = dict(os.environ)
        _run_parallel_twins(
            tag="PHASE2_TWIN_RL_SINGLE_L4",
            label0="native_shared(cuda:0)",
            cmd0=cmd_sh,
            log0=log_dir / "06a_rl_native_shared.log",
            env0=env_shared,
            label1="compact_blind(cuda:0)",
            cmd1=cmd_bl,
            log1=log_dir / "06b_rl_compact_blind.log",
            env1=env_shared,
            cwd=repo_dir,
        )
    else:
        _run(cmd_sh, cwd=repo_dir, log_path=log_dir / "06a_rl_native_shared.log")
        _run(cmd_bl, cwd=repo_dir, log_path=log_dir / "06b_rl_compact_blind.log")

    # 7. Phase 3: Zero-Overlap dev_val Evaluation + Counterfactual Audit + Opset-18 ONNX Export
    best_sh = _resolve_arm_ckpt(sh_rl_dir, "final_deploy_native_shared.pt")
    best_bl = _resolve_arm_ckpt(bl_rl_dir, "final_deploy_compact_blind.pt")
    eval_json = out_root / f"eval_twins_{prof['eval_split']}.json"

    eval_cmd = [
        sys.executable,
        trainer_script,
        "--mode",
        "eval_twins",
        "--shared-ckpt",
        str(best_sh),
        "--blind-ckpt",
        str(best_bl),
        "--u0080-ckpt",
        str(u0080_p),
        "--expected-u0080-sha256",
        EXPECTED_U0080_SHA256,
        "--split",
        str(prof["eval_split"]),
        "--n-deals",
        str(prof["eval_deals"]),
        "--guardrail-deals",
        str(prof["guardrail_deals"]),
        "--audit-states",
        str(prof["audit_states"]),
        "--num-envs",
        "64",
        "--num-threads",
        str(topo["threads_single"]),
        "--out-json",
        str(eval_json),
    ]
    if not args.skip_onnx:
        eval_cmd += ["--export-onnx-dir", str(out_root / "onnx")]
    if v46_p is not None:
        eval_cmd += ["--v46-ckpt", str(v46_p)]
    if hco_avg_p is not None:
        eval_cmd += ["--hco-avg-ckpt", str(hco_avg_p)]
    if fable_p is not None:
        eval_cmd += ["--fabledan-weights", str(fable_p)]
    else:
        eval_cmd += ["--disable-fabledan"]

    _run(eval_cmd, cwd=repo_dir, log_path=log_dir / "07_phase3_eval_twins.log")

    eval_rep = json.loads(eval_json.read_text(encoding="utf-8"))
    distill_rep = json.loads((distill_dir / "distill_summary.json").read_text(encoding="utf-8"))
    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "profile": args.profile,
        "seed": int(args.seed),
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
        "topology": topo,
        "u0080_sha256": u0080_sha,
        "distill_eval": distill_rep.get("distill_eval"),
        "selected_ckpts": {
            "native_shared": str(best_sh),
            "native_shared_sha256": _sha256(best_sh),
            "compact_blind": str(best_bl),
            "compact_blind_sha256": _sha256(best_bl),
        },
        "eval_json": str(eval_json),
        "verdict": eval_rep["verdict"],
        "checks": eval_rep["checks"],
        "direct_h2h_shared_vs_blind": eval_rep["direct_h2h_shared_vs_blind"],
        "paired_vs_u0080": eval_rep["paired_vs_u0080"],
        "guardrails": eval_rep["guardrails"],
        "counterfactual_audit": eval_rep["counterfactual_audit"],
        "onnx_exports": eval_rep.get("onnx_exports"),
    }
    summary_path = out_root / "twin_l4_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    h2h = eval_rep["direct_h2h_shared_vs_blind"]
    pu = eval_rep["paired_vs_u0080"]
    cf = eval_rep["counterfactual_audit"]
    print(
        "\n========================================================================\n"
        f"[TWIN L4 COMPLETE] profile={args.profile} elapsed={summary['total_elapsed_s'] / 60.0:.1f} min\n"
        f"  VERDICT: {eval_rep['verdict']}  (checks={eval_rep['checks']})\n"
        f"  Direct H2H (NativeShared vs CompactBlind): EV={h2h['ev']['mean']:+.4f} CI={h2h['ev']['ci95']} "
        f"WR={h2h['wr_pct']:.1f}% DW={h2h['dw_pct']:.1f}% DL={h2h['dl_pct']:.1f}%\n"
        f"  vs u0080: SH={pu['shared_vs_u0080']['ev']['mean']:+.4f} | BL={pu['blind_vs_u0080']['ev']['mean']:+.4f} | "
        f"Paired Δ(SH-BL)={pu['delta_ev']['mean']:+.4f} CI={pu['delta_ev']['ci95']}\n"
        f"  Counterfactual: SH_flip={cf['shared_partner_swap_top1_flip_pct']:.1f}% "
        f"SH_KL={cf['shared_partner_swap_mean_kl']:.4f} BL_dlogit={cf['blind_partner_swap_max_dlogit']:.1e}\n"
        f"  Summary JSON: {summary_path}\n"
        "========================================================================",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
