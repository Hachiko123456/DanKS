# %% [code]
"""Kaggle T4x2 Entrypoint: 4.0M Compact Native-4P Twin Verification (`Compact-NativeShared` vs `Compact-Blind`).

Clones `feat/v5-dual-shared-hand` into `/tmp/DanKS` (keeping `/kaggle/working` clean of `.git` files
to stay far under Kaggle's 500-file output limit) and delegates to `run_compact_native_twin_l4.py`, which:
  1. Auto-detects Kaggle T4x2 (`parallel_multi_gpu`: GPU 0 = NativeShared, GPU 1 = CompactBlind)
     or single GPU fallback (`sequential`), with native FP16 + GradScaler on T4 (`sm_75`).
  2. Verifies frozen `v51-dual-u0080` full SHA-256 (`c1c0f2fc9d7f...`) from `/kaggle/input`
     (`hachiko123/danks-v51-step3-dual-50k-solo-20k`) and benchmark weights from
     `hachiko123/danks-v51-step2-payload` (fail-closed; zero fallback to A100).
  3. Builds C++20 `_danks_v5_cpp` (`--march native --verify`) + runs `test_v5_compact_native_twin.py`.
  4. Runs Phase 1 streaming KL distillation (`15,360g`), Phase 2 parallel twin PPO (`6w+80a x 512g`
     = `40,960g` each, sliding EMA Ref-KL `tau=0.05`), and Phase 3 zero-overlap `dev_val`
     (`615_100_000`, 1,000 deals, FP32 TF32-off) H2H + guardrails + 200-state counterfactual
     attribution + opset-18 ONNX export.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

GIT_URL = os.environ.get("TWIN_GIT_URL", "https://github.com/Hachiko123456/DanKS.git")
GIT_BRANCH = os.environ.get("TWIN_GIT_BRANCH", "feat/v5-dual-shared-hand")
PROFILE = os.environ.get("TWIN_PROFILE", "standard").strip().lower()
SEED = os.environ.get("TWIN_SEED", "20261216").strip()

REPO_DIR = Path(os.environ.get("TWIN_REPO_DIR", "/tmp/DanKS")).resolve()
OUT_DIR = Path(os.environ.get("TWIN_OUT_DIR", "/kaggle/working/out_compact_twin")).resolve()


def main() -> int:
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    print(f"[KAGGLE ENTRY] Cloning {GIT_URL} ({GIT_BRANCH}) -> {REPO_DIR}", flush=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", "--branch", GIT_BRANCH, GIT_URL, str(REPO_DIR)],
        check=True,
    )
    subprocess.run(["git", "-C", str(REPO_DIR), "log", "-n", "3", "--oneline"], check=True)

    runner = REPO_DIR / "versions/v5/kaggle/run_compact_native_twin_l4.py"
    cmd = [
        sys.executable,
        str(runner),
        "--profile",
        PROFILE,
        "--seed",
        SEED,
        "--repo-dir",
        str(REPO_DIR),
        "--out-dir",
        str(OUT_DIR),
    ]
    print(f"[KAGGLE ENTRY] Executing: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(REPO_DIR))
    return int(res.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
