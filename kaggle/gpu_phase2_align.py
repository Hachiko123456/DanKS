"""Private Kaggle T4x2 GPU entry for Stage 2A KSCB human calibration & alignment.

Pure GPU-bound training saturating both Tesla T4 GPUs via DataParallel on the
pre-extracted KSCB .npz shards (attached via Kaggle kernel_sources or
dataset_sources). Outputs /kaggle/working/aligned/best_aligned.pt (directly
mountable in Stage 2B online PPO kernels) plus danks-phase2-align-output.zip.
"""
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
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def note(event, **values):
    row = dict(time_utc=datetime.now(timezone.utc).isoformat(), event=event, **values)
    print("【Stage2A双卡校准】" + json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
    if "WORK" in globals():
        with (WORK / "entry_events.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def safe_name(value):
    if (
        not value
        or "\\" in value
        or ":" in value
        or any(v in ("", ".", "..") for v in value.split("/"))
        or PurePosixPath(value).is_absolute()
    ):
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
    manifests = {
        p.resolve(): p
        for p in input_root.rglob("payload_manifest.json")
        if p.is_file() and digest(p) == MANIFEST_SHA256
    }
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


def discover_kscb_shards(input_root):
    candidates = []
    for mpath in sorted(input_root.rglob("shards_manifest.json")):
        if not mpath.is_file():
            continue
        try:
            data = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            continue
        if data.get("schema") == "danks_kscb_shards_v1":
            candidates.append(mpath.parent)
    if not candidates:
        raise FileNotFoundError(f"No KSCB shards_manifest.json found under {input_root}")
    return candidates[0]


def command(args, *, env, cwd, log_name):
    started = time.monotonic()
    note("command_start", command=args, log=log_name)
    log = WORK / log_name
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            args,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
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
    WORK = Path(os.environ.get("DANKS_ALIGN_WORK", "/kaggle/working/danks_phase2_align"))
    WORK.mkdir(parents=True, exist_ok=True)
    aligned_out = Path(os.environ.get("DANKS_ALIGN_OUT", "/kaggle/working/aligned"))
    input_root = Path(os.environ.get("DANKS_ALIGN_INPUT", "/kaggle/input"))

    root, input_mode = load_payload(input_root, WORK / "payload")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config.get("schema") != "danks_gpu_phase2_align_v1":
        raise ValueError(f"Unexpected schema: {config.get('schema')!r}")

    env = dict(
        os.environ,
        PYTHONHASHSEED="0",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
    )
    paths = [
        root / config["sources"]["danks"],
        root / config["sources"]["guandan"],
    ]
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    note("payload_verified", payload_sha256=PAYLOAD_SHA256, manifest_sha256=MANIFEST_SHA256, input_mode=input_mode)

    ckpt = root / config["weights"]["danks"]["path"]
    if digest(ckpt) != config["weights"]["danks"]["sha256"]:
        raise ValueError("Init checkpoint SHA256 mismatch")

    shard_dir = discover_kscb_shards(input_root)
    note("shards_discovered", shard_dir=str(shard_dir))

    acfg = config["align"]
    args = [
        sys.executable, "-m", "DanKS.training.kscb_gpu_align",
        "--shard-dir", str(shard_dir),
        "--init-checkpoint", str(ckpt),
        "--output", str(aligned_out),
        "--device", "cuda:0",
        "--multi-gpu", str(acfg.get("multi_gpu", "auto")),
        "--epochs", str(acfg["epochs"]),
        "--batch-size", str(acfg["batch_size"]),
        "--eval-batch-size", str(acfg["eval_batch_size"]),
        "--lr", str(acfg["lr"]),
        "--min-lr-ratio", str(acfg["min_lr_ratio"]),
        "--weight-decay", str(acfg["weight_decay"]),
        "--label-smoothing", str(acfg["label_smoothing"]),
        "--ref-kl-coef", str(acfg["ref_kl_coef"]),
        "--ref-kl-temperature", str(acfg["ref_kl_temperature"]),
        "--value-coef", str(acfg["value_coef"]),
        "--bomb-weight", str(acfg["bomb_weight"]),
        "--lead-weight", str(acfg["lead_weight"]),
        "--play-weight", str(acfg["play_weight"]),
        "--non-level2-weight", str(acfg["non_level2_weight"]),
        "--tribute-weight", str(acfg["tribute_weight"]),
        "--opening-single-weight", str(acfg.get("opening_single_weight", 1.0)),
        "--logit-l2-coef", str(acfg.get("logit_l2_coef", 0.0)),
        "--policy-head-hidden-max-norm", str(acfg.get("policy_head_hidden_max_norm", 0.0)),
        "--policy-head-output-scale", str(acfg.get("policy_head_output_scale", 1.0)),
        "--seed", str(acfg["seed"]),
    ]
    command(args, env=env, cwd=root, log_name="align.log")
    report = json.loads((aligned_out / "align_report.json").read_text(encoding="utf-8"))
    delivery = dict(status="ok", payload_sha256=PAYLOAD_SHA256, **report)
    write(WORK / "delivery.json", delivery)
    write(aligned_out / "delivery.json", delivery)
    shutil.rmtree(WORK / "payload", ignore_errors=True)
    note(
        "align_complete",
        best_epoch=report["best_epoch"],
        best_val=report["best_val"]["overall"],
        baseline_behavior=report["baseline_val"].get("behavior"),
        best_behavior=report["best_val"].get("behavior"),
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if "WORK" in globals():
            write(WORK / "entry_failure.json", dict(error=traceback.format_exc()))
        raise
    finally:
        if "WORK" in globals() and WORK.exists():
            aligned_out = Path(os.environ.get("DANKS_ALIGN_OUT", "/kaggle/working/aligned"))
            archive = WORK.parent / "danks-phase2-align-output.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zipped:
                if aligned_out.exists():
                    for path in aligned_out.rglob("*"):
                        if path.is_file():
                            zipped.write(path, str(Path("aligned") / path.relative_to(aligned_out)))
                for path in WORK.iterdir():
                    if path.is_file():
                        zipped.write(path, path.name)
            note("results_archive", path=str(archive), bytes=archive.stat().st_size)
