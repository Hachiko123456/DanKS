"""Private Kaggle T4x2 GPU entry for Phase 2 incremental PPO training & probe."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import time
import traceback
import zipfile


PAYLOAD_SHA256 = "__PAYLOAD_SHA256__"
MANIFEST_SHA256 = "__MANIFEST_SHA256__"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def note(event, **values):
    row = dict(time_utc=datetime.now(timezone.utc).isoformat(), event=event, **values)
    print("【GPU训练入口】" + json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
    if "WORK" in globals():
        with (WORK / "entry_events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def safe_name(value):
    if (not value or "\\" in value or ":" in value or any(v in ("", ".", "..") for v in value.split("/"))
            or PurePosixPath(value).is_absolute()):
        raise ValueError("Unsafe archive path")
    return PurePosixPath(value)


def extract(archive, destination):
    if digest(archive) != PAYLOAD_SHA256:
        raise ValueError("Payload archive SHA256 mismatch")
    if destination.exists():
        raise ValueError("Payload destination must be fresh")
    destination.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zipped:
        names = set()
        for member in zipped.infolist():
            name = safe_name(member.filename)
            if str(name) in names or member.is_dir() or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("Duplicate/directory/link in payload")
            names.add(str(name))
            target = destination.joinpath(*name.parts)
            if not target.resolve().is_relative_to(destination.resolve()):
                raise ValueError("Archive escapes root")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipped.open(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)
    manifest = destination / "payload_manifest.json"
    if digest(manifest) != MANIFEST_SHA256:
        raise ValueError("Payload manifest SHA256 mismatch")
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    if names != set(files) | {"payload_manifest.json"}:
        raise ValueError("Payload members do not match manifest")
    for name, expected in files.items():
        path = destination.joinpath(*safe_name(name).parts)
        if digest(path) != expected:
            raise ValueError(f"Payload content mismatch: {name}")
    return destination


def load_payload(input_root, destination):
    archives = [p for p in input_root.rglob("payload.zip") if p.is_file() and digest(p) == PAYLOAD_SHA256]
    if len(archives) == 1:
        return extract(archives[0], destination), "archive"
    if len(archives) > 1:
        raise ValueError("Multiple bound archives")
    manifests = {p.resolve(): p for p in input_root.rglob("payload_manifest.json")
                 if p.is_file() and digest(p) == MANIFEST_SHA256}
    if not manifests:
        visible = [str(p.relative_to(input_root)) for p in input_root.rglob("*") if p.is_file()][:25]
        raise ValueError(f"Bound archive/expanded manifest missing; visible={visible}")
    manifest = sorted(manifests)[0]
    source = manifest.parent
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    expected = set(files) | {"payload_manifest.json"}
    actual = {p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("Expanded payload has unknown or missing members")
    if destination.exists():
        raise ValueError("Payload destination must be fresh")
    destination.mkdir(parents=True)
    for name in sorted(expected):
        src_file = source.joinpath(*safe_name(name).parts)
        target = destination.joinpath(*safe_name(name).parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        with src_file.open("rb") as incoming, target.open("xb") as outgoing:
            shutil.copyfileobj(incoming, outgoing)
        expected_sha = MANIFEST_SHA256 if name == "payload_manifest.json" else files[name]
        if digest(target) != expected_sha:
            raise ValueError(f"Expanded content SHA mismatch: {name}")
    return destination, "expanded"


def command(args, *, env, cwd, log_name):
    started = time.monotonic()
    note("command_start", command=args, log=log_name)
    log = WORK / log_name
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            args, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        for line in process.stdout:
            handle.write(line)
            handle.flush()
            print(line, end="", flush=True)
        returncode = process.wait()
    result = dict(command=args, returncode=returncode, seconds=time.monotonic() - started, log=log_name)
    note("command_complete", **result)
    if returncode:
        raise RuntimeError(f"Command failed: {log_name} (exit {returncode})")
    return result


def main():
    global WORK
    started = time.monotonic()
    WORK = Path(os.environ.get("DANKS_GPU_WORK", "/kaggle/working/danks_phase2_train"))
    WORK.mkdir(parents=True, exist_ok=True)
    input_root = Path(os.environ.get("DANKS_GPU_INPUT", "/kaggle/input"))
    root, input_mode = load_payload(input_root, WORK / "payload")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config.get("schema") != "danks_gpu_phase2_train_v1":
        raise ValueError(f"Unexpected schema: {config.get('schema')!r}")

    env = dict(
        os.environ,
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    paths = [
        root / "application",
        root / config["sources"]["danks"],
        root / config["sources"]["guandan"],
    ]
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    note("payload_verified", payload_sha256=PAYLOAD_SHA256, manifest_sha256=MANIFEST_SHA256, input_mode=input_mode)

    # Ensure pybind11 is available for building Linux C++ native kernels.
    probe = "import importlib.util,json; print(json.dumps([m for m in ['numpy','torch','pybind11'] if importlib.util.find_spec(m) is None]))"
    missing = json.loads(subprocess.check_output([sys.executable, "-c", probe], env=env, text=True).strip())
    if "torch" in missing or "numpy" in missing:
        raise RuntimeError("Kaggle GPU image is missing torch/numpy")
    if "pybind11" in missing:
        command([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "pybind11==3.0.4"],
                env=env, cwd=root, log_name="dependencies.log")

    # 1. Build Linux C++ native extensions (danks_cover + danks_actor_core).
    native_dir = root / config["sources"]["danks"] / "DanKS/retrieval/native_cpp"
    command([sys.executable, "setup.py", "build_ext", "--inplace"], env=env, cwd=native_dir, log_name="native_build.log")

    # 2. GPU + native C++ preflight self-check (real CUDA FP32 forward+backward+finite grad).
    ckpt = root / config["weights"]["danks"]["path"]
    if digest(ckpt) != config["weights"]["danks"]["sha256"]:
        raise ValueError("Init checkpoint SHA256 mismatch")
    gpu_check = f"""
import json, torch
from DanKS.retrieval import native_cover, native_actor_core
from DanKS.training.behavior_audit import run_retrieval_regression_checks
from DanKS.training.model import build_selector_from_checkpoint
from DanKS.training.schema import STATE_DIM, CANDIDATE_DIM, TOPK, HISTORY_LENGTH, HISTORY_EVENT_DIM
assert native_cover.available() and native_actor_core.available(), "C++ native kernels unavailable"
checks = run_retrieval_regression_checks()
assert checks["passed"], "Retrieval regression checks failed"
assert torch.cuda.is_available(), "CUDA GPU unavailable"
dev = torch.device("cuda:0")
payload = torch.load({str(ckpt)!r}, map_location="cpu", weights_only=True)
model = build_selector_from_checkpoint(payload, device=dev).train()
B = 64
s = torch.randn(B, STATE_DIM, device=dev)
c = torch.randn(B, TOPK, CANDIDATE_DIM, device=dev)
m = torch.ones(B, TOPK, device=dev)
h = torch.zeros(B, HISTORY_LENGTH, HISTORY_EVENT_DIM, device=dev)
logits, val, belief = model.forward_with_team_belief(s, c, m, h)
loss = logits.mean() + val.mean() + belief.mean()
loss.backward()
assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
torch.cuda.synchronize(dev)
info = dict(
    cuda_count=torch.cuda.device_count(),
    devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    peak_vram_mb=round(torch.cuda.max_memory_allocated(dev)/(1024*1024), 1),
    native_cover=True, native_actor_core=True, fp32_smoke_ok=True, retrieval_checks_passed=True,
)
print(json.dumps(info))
"""
    preflight_out = subprocess.check_output([sys.executable, "-c", gpu_check], env=env, cwd=root, text=True).strip()
    preflight_info = json.loads(preflight_out.splitlines()[-1])
    write(WORK / "gpu_preflight.json", preflight_info)
    note("gpu_preflight_passed", **preflight_info)

    # 3. Launch incremental PPO training (supports optional attached KSCB shards, Stage 2A aligned init, & resume).
    train_cfg = config["train"]
    train_out = WORK / "training"
    resume_src = os.environ.get("DANKS_PHASE2_RESUME", "").strip()

    # Auto-discover optional Stage 2A aligned checkpoint (init & ref-KL / aligned_init opponent anchor)
    # even during auto-resume so ref_kl_use_init and aligned_anchor_prob never fall back to raw V1.
    init_ckpt = ckpt
    if train_cfg.get("use_aligned_init", False):
        bundled_aligned = config.get("weights", {}).get("aligned_init")
        if bundled_aligned:
            bundled_path = root / bundled_aligned["path"]
            if digest(bundled_path) != bundled_aligned["sha256"]:
                raise ValueError("Bundled aligned_init checkpoint SHA256 mismatch")
            init_ckpt = bundled_path
            note("aligned_init_bundled", init_checkpoint=str(init_ckpt), sha256=bundled_aligned["sha256"])
        else:
            aligned_hits = sorted(
                (p for p in input_root.rglob("best_aligned.pt") if p.is_file()),
                key=lambda p: (len(p.parts), str(p)),
            )
            if aligned_hits:
                init_ckpt = aligned_hits[0]
                note("aligned_init_discovered", init_checkpoint=str(init_ckpt))

    kscb_shard_dir = ""
    if train_cfg.get("use_kscb_anchor", False):
        for mpath in sorted(input_root.rglob("shards_manifest.json")):
            if not mpath.is_file():
                continue
            try:
                if json.loads(mpath.read_text(encoding="utf-8")).get("schema") == "danks_kscb_shards_v1":
                    kscb_shard_dir = str(mpath.parent)
                    note("kscb_shards_discovered", shard_dir=kscb_shard_dir)
                    break
            except Exception:
                continue

    if not resume_src and train_cfg.get("auto_resume", False):
        for lpath in sorted(input_root.rglob("latest.json")):
            if not lpath.is_file():
                continue
            try:
                if json.loads(lpath.read_text(encoding="utf-8")).get("schema") == "danks_phase2_snapshot_pointer_v1":
                    resume_src = str(lpath.parent)
                    note("resume_dir_discovered", resume_dir=resume_src)
                    break
            except Exception:
                continue

    args = [
        sys.executable, "-m", "DanKS.training.kaggle_online_ppo",
        "--anchor-checkpoint", str(ckpt),
        "--output", str(train_out),
        "--train-device", "cuda:0",
        "--opponent-device", "auto",
        "--num-workers", str(train_cfg["num_workers"]),
        "--tables-per-worker", str(train_cfg["tables_per_worker"]),
        "--infer-batch", str(train_cfg["infer_batch"]),
        "--infer-coalesce-ms", str(train_cfg.get("infer_coalesce_ms", 8.0)),
        "--retrieval-budget-sec", str(train_cfg["retrieval_budget_sec"]),
        "--max-partitions", str(train_cfg.get("max_partitions", 6)),
        "--tribute-ratio", str(train_cfg["tribute_ratio"]),
        "--rounds-per-segment", str(train_cfg["rounds_per_segment"]),
        "--min-update-steps", str(train_cfg["min_update_steps"]),
        "--batch-size", str(train_cfg["batch_size"]),
        "--epochs", str(train_cfg["epochs"]),
        "--train-iters", str(train_cfg["train_iters"]),
        "--lr", str(train_cfg["lr"]),
        "--clip-ratio", str(train_cfg["clip_ratio"]),
        "--target-kl", str(train_cfg["target_kl"]),
        "--entropy-coef", str(train_cfg["entropy_coef"]),
        "--entropy-min-coef", str(train_cfg.get("entropy_min_coef", -1.0)),
        "--entropy-anneal-updates", str(train_cfg.get("entropy_anneal_updates", 0)),
        "--rollout-temp", str(train_cfg.get("rollout_temp", 1.0)),
        "--rollout-min-temp", str(train_cfg.get("rollout_min_temp", 1.0)),
        "--rollout-temp-anneal-updates", str(train_cfg.get("rollout_temp_anneal_updates", 0)),
        "--first-place-bonus", str(train_cfg.get("first_place_bonus", 0.0)),
        "--last-place-penalty", str(train_cfg.get("last_place_penalty", 0.0)),
        "--double-down-scale", str(train_cfg.get("double_down_scale", 1.0)),
        "--double-up-scale", str(train_cfg.get("double_up_scale", 1.0)),
        "--team-belief-coef", str(train_cfg["team_belief_coef"]),
        "--ref-kl-coef", str(train_cfg["ref_kl_coef"]),
        "--ref-kl-temperature", str(train_cfg.get("ref_kl_temperature", 1.5)),
        "--ref-kl-anneal-updates", str(train_cfg.get("ref_kl_anneal_updates", 0)),
        "--ref-kl-min-coef", str(train_cfg.get("ref_kl_min_coef", 0.0)),
        "--logit-l2-coef", str(train_cfg.get("logit_l2_coef", 0.0)),
        "--tactical-bomb-share", str(train_cfg.get("tactical_bomb_share", 0.05)),
        "--tactical-must-block-share", str(train_cfg.get("tactical_must_block_share", 0.0)),
        "--critic-warmup-updates", str(train_cfg["critic_warmup_updates"]),
        "--critic-replay-capacity", str(train_cfg.get("critic_replay_capacity", 65536)),
        "--critic-replay-samples", str(train_cfg.get("critic_replay_samples", 16384)),
        "--critic-replay-epochs", str(train_cfg.get("critic_replay_epochs", 2)),
        "--critic-replay-batch-size", str(train_cfg.get("critic_replay_batch_size", 1024)),
        "--min-best-anchor-games", str(train_cfg.get("min_best_anchor_games", 80)),
        "--self-play-prob", str(train_cfg.get("self_play_prob", 0.40)),
        "--anchor-prob", str(train_cfg.get("anchor_prob", 0.25)),
        "--aligned-anchor-prob", str(train_cfg.get("aligned_anchor_prob", 0.0)),
        "--historical-prob", str(train_cfg.get("historical_prob", 0.25)),
        "--retrieval-prob", str(train_cfg.get("retrieval_prob", 0.10)),
        "--aggressive-retrieval-prob", str(train_cfg.get("aggressive_retrieval_prob", 0.0)),
        "--league-add-every", str(train_cfg["league_add_every"]),
        "--save-every-updates", str(train_cfg["save_every_updates"]),
        "--keep-snapshots", str(train_cfg["keep_snapshots"]),
        "--max-updates", str(train_cfg["max_updates"]),
        "--max-hours", str(train_cfg["max_hours"]),
        "--seed", str(train_cfg["seed"]),
    ]
    if train_cfg.get("ref_kl_use_init", False):
        args.append("--ref-kl-use-init")
    if train_cfg.get("stochastic_league_opponents", False):
        args.append("--stochastic-league-opponents")
    if train_cfg.get("rollout_fast_budget", False):
        args.append("--rollout-fast-budget")
    if kscb_shard_dir:
        args.extend([
            "--kscb-shard-dir", kscb_shard_dir,
            "--kscb-aux-coef", str(train_cfg.get("kscb_aux_coef", 0.08)),
            "--kscb-aux-steps", str(train_cfg.get("kscb_aux_steps", 4)),
            "--kscb-aux-batch-size", str(train_cfg.get("kscb_aux_batch_size", 512)),
            "--kscb-label-smoothing", str(train_cfg.get("kscb_label_smoothing", 0.05)),
            "--kscb-bomb-weight", str(train_cfg.get("kscb_bomb_weight", 1.0)),
            "--kscb-lead-weight", str(train_cfg.get("kscb_lead_weight", 1.25)),
            "--kscb-play-weight", str(train_cfg.get("kscb_play_weight", 1.0)),
            "--kscb-opening-single-weight", str(train_cfg.get("kscb_opening_single_weight", 1.0)),
        ])
    if resume_src:
        res_path = Path(resume_src).resolve(strict=True)
        if not res_path.is_relative_to(input_root.resolve()):
            raise ValueError("Resume directory must reside under Kaggle input root")
        shutil.copytree(res_path, train_out, symlinks=False)
        args.extend(["--resume-dir", str(train_out), "--allow-lr-override"])
        if init_ckpt != ckpt:
            args.extend(["--init-checkpoint", str(init_ckpt)])
    else:
        args.extend(["--init-checkpoint", str(init_ckpt)])

    command(args, env=env, cwd=root, log_name="train.log")
    summary = json.loads((train_out / "session_summary.json").read_text(encoding="utf-8"))
    write(WORK / "delivery.json", dict(status="ok", payload_sha256=PAYLOAD_SHA256, **summary))
    shutil.rmtree(WORK / "payload", ignore_errors=True)
    note("training_saved", **summary)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if "WORK" in globals():
            write(WORK / "entry_failure.json", dict(error=traceback.format_exc()))
        raise
    finally:
        if "WORK" in globals() and WORK.exists():
            archive = WORK.parent / "danks-phase2-train-output.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
                for folder in ("training",):
                    target = WORK / folder
                    if target.exists():
                        for path in target.rglob("*"):
                            if path.is_file():
                                zipped.write(path, str(path.relative_to(WORK)))
                for path in WORK.iterdir():
                    if path.is_file():
                        zipped.write(path, path.name)
            note("results_archive", path=str(archive), bytes=archive.stat().st_size)
