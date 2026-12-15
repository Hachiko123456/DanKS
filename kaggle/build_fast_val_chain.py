"""Build the end-to-end cloud-chained Kaggle bundle set (fast-val or full) in one shot.

Produces 5 chained bundles under ``<output>/`` where every downstream kernel
automatically mounts upstream kernel outputs via ``kernel_sources`` (zero local
training, zero manual multi-GB shard downloads):

  1. step1_kscb_extract   (0-GPU CPU: Bug A/B/C checks + clean winner KSCB shards)
  2. step2_gpu_align      (T4x2 GPU: policy-head softening + clean align + behavior scorecard)
  3. step3a_cpu_eval_align (0-GPU CPU: paired fast eval of Stage 2A aligned model vs V1 & DanZero)
  4. step4_gpu_ppo        (T4x2 GPU: online PPO sprint/full with live behavior audit)
  5. step4b_cpu_eval_ppo  (0-GPU CPU: paired eval of Stage 2B PPO model vs V1 & DanZero)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cpu_eval import package


def build_chain(
    output_dir: str | Path,
    *,
    owner: str = "hachiko123",
    mode: str = "fast",
    danks_checkpoint: str | None = None,
    skip_cpu_eval: bool = False,
) -> dict[str, object]:
    if mode not in ("fast", "full"):
        raise ValueError("mode must be 'fast' or 'full'")
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    if danks_checkpoint is None:
        local_ckpt = PROJECT_ROOT / "checkpoints/top10_selector_v3_online.pt"
        if local_ckpt.is_file():
            danks_checkpoint = str(local_ckpt)

    step1 = package.build_kscb_extract(
        out_root / f"step1_kscb_extract_{mode}",
        owner=owner,
        mode=mode,
    )
    step2 = package.build_phase2_align(
        out_root / f"step2_gpu_align_{mode}",
        owner=owner,
        danks_checkpoint=danks_checkpoint,
        mode=mode,
        extra_kernel_sources=[step1["kernel_id"]],
    )
    step4 = package.build_phase2_train(
        out_root / f"step4_gpu_ppo_{mode}",
        owner=owner,
        danks_checkpoint=danks_checkpoint,
        mode=mode,
        extra_kernel_sources=[step1["kernel_id"], step2["kernel_id"]],
    )

    result: dict[str, object] = {
        "mode": mode,
        "owner": owner,
        "step1_kscb_extract": step1,
        "step2_gpu_align": step2,
        "step4_gpu_ppo": step4,
    }

    if not skip_cpu_eval:
        step3a = package.build_phase2_eval(
            out_root / f"step3a_cpu_eval_align_{mode}",
            owner=owner,
            danks_checkpoint=danks_checkpoint,
            cloud_candidate=True,
            candidate_label=f"stage2a_align_{mode}",
            mode=mode,
            extra_kernel_sources=[step2["kernel_id"], step1["kernel_id"]],
        )
        step4b = package.build_phase2_eval(
            out_root / f"step4b_cpu_eval_ppo_{mode}",
            owner=owner,
            danks_checkpoint=danks_checkpoint,
            cloud_candidate=True,
            candidate_label=f"stage2b_ppo_{mode}",
            mode=mode,
            extra_kernel_sources=[step4["kernel_id"], step1["kernel_id"]],
        )
        result["step3a_cpu_eval_align"] = step3a
        result["step4b_cpu_eval_ppo"] = step4b

    (out_root / "chain_manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        f"# DanKS Kaggle Cloud-Chained Runbook ({mode})",
        "",
        "Run each step in order. Wait for each Kaggle kernel to finish (`complete`) before pushing the next kernel that mounts its output.",
        "",
    ]
    ordered_steps = [
        ("Step 1: 0-GPU CPU 抽干净人类牌谱 + Bug A/B/C 检查 (~15-20 min)", step1),
        ("Step 2: T4x2 GPU 放软权重洗底子 + 首份牌风体检单 (~5-10 min)", step2),
    ]
    if not skip_cpu_eval:
        ordered_steps.append(
            ("Step 3A: 0-GPU CPU 机器快考（验收洗底子不降智，~25-35 min）", result["step3a_cpu_eval_align"]),
        )
    ordered_steps.append(
        (
            "Step 4: T4x2 GPU 自我对弈短跑 80 轮 (~2.5-3h)" if mode == "fast" else "Step 4: T4x2 GPU 自我对弈全量长跑 (~10.5h/轮)",
            step4,
        )
    )
    if not skip_cpu_eval:
        ordered_steps.append(
            ("Step 4B: 0-GPU CPU 机器快考（验收短跑成果，~25-35 min）", result["step4b_cpu_eval_ppo"]),
        )

    for title, bundle in ordered_steps:
        bdir = Path(bundle["output"]).resolve()
        lines.extend([
            f"## {title}",
            "```powershell",
            f'kaggle datasets create -p "{bdir / "dataset"}"',
            f'kaggle datasets status {bundle["dataset_id"]}',
            f'kaggle kernels push -p "{bdir / "kernel"}"',
            f'kaggle kernels status {bundle["kernel_id"]}',
            "```",
            "",
        ])
    lines.extend([
        "## 下载最终模型（仅十几 MB，用于腾讯实测）",
        "```powershell",
        f'kaggle kernels output {step4["kernel_id"]} -p "{out_root.resolve() / "downloaded_ppo"}"',
        "```",
        "",
    ])
    (out_root / "KAGGLE_RUNBOOK.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="Output directory for the chained Kaggle bundles.")
    parser.add_argument("--owner", default="hachiko123")
    parser.add_argument("--mode", choices=("fast", "full"), default="fast")
    parser.add_argument("--danks-checkpoint", default=None)
    parser.add_argument("--skip-cpu-eval", action="store_true", help="Build only extract/align/train bundles without external arena/rlcard/fabledan repos.")
    args = parser.parse_args(argv)
    res = build_chain(args.output, owner=args.owner, mode=args.mode, danks_checkpoint=args.danks_checkpoint, skip_cpu_eval=args.skip_cpu_eval)
    summary = {k: v["kernel_id"] for k, v in res.items() if isinstance(v, dict) and "kernel_id" in v}
    print(json.dumps({"mode": args.mode, "kernels": summary, "runbook": str(Path(args.output) / "KAGGLE_RUNBOOK.md")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
