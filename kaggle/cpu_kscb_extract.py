"""Private Kaggle 0-GPU CPU entry for Stage 2A KSCB feature shard extraction.

Consumes 0.0 hours of weekly GPU quota. Compiles Linux C++ native retrieval
kernels (danks_cover + danks_actor_core), replays the pinned KSCB dataset
through the exact guandan engine, and writes SHA-256 verified .npz shards
directly into /kaggle/working/kscb_shards/ (directly mountable via Kaggle
kernel_sources in downstream T4x2 GPU kernels).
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
    print("【0-GPU分片抽取】" + json.dumps(row, ensure_ascii=False, sort_keys=True), flush=True)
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
        missing = sorted(expected - actual)[:10]
        extra = sorted(actual - expected)[:10]
        raise ValueError(f"Expanded payload has unknown or missing members: missing={missing}, extra={extra}")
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
    WORK = Path(os.environ.get("DANKS_KSCB_WORK", "/kaggle/working/kscb_extract_work"))
    WORK.mkdir(parents=True, exist_ok=True)
    shards_out = Path(os.environ.get("DANKS_KSCB_OUT", "/kaggle/working/kscb_shards"))
    input_root = Path(os.environ.get("DANKS_KSCB_INPUT", "/kaggle/input"))

    root, input_mode = load_payload(input_root, WORK / "payload")
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config.get("schema") != "danks_cpu_kscb_extract_v1":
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
        root / config["sources"]["danks"],
        root / config["sources"]["guandan"],
    ]
    env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    note("payload_verified", payload_sha256=PAYLOAD_SHA256, manifest_sha256=MANIFEST_SHA256, input_mode=input_mode)

    # Ensure pybind11 is available for building Linux C++ native kernels.
    probe = "import importlib.util,json; print(json.dumps([m for m in ['numpy','pybind11'] if importlib.util.find_spec(m) is None]))"
    missing = json.loads(subprocess.check_output([sys.executable, "-c", probe], env=env, text=True).strip())
    if "numpy" in missing:
        raise RuntimeError("Kaggle CPU image is missing numpy")
    if "pybind11" in missing:
        command(
            [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "pybind11==3.0.4"],
            env=env,
            cwd=root,
            log_name="dependencies.log",
        )

    native_dir = root / config["sources"]["danks"] / "DanKS/retrieval/native_cpp"
    command([sys.executable, "setup.py", "build_ext", "--inplace"], env=env, cwd=native_dir, log_name="native_build.log")

    # Verify both C++ kernels load cleanly AND Bug A/B/C + seat perspective parity pass
    native_check = (
        "import json; from DanKS.retrieval import native_cover, native_actor_core; "
        "from DanKS.training.behavior_audit import run_retrieval_regression_checks; "
        "assert native_cover.available() and native_actor_core.available(); "
        "checks = run_retrieval_regression_checks(); "
        "print(json.dumps({'native_cover': True, 'native_actor_core': True, 'retrieval_checks': checks}))"
    )
    native_info = json.loads(subprocess.check_output([sys.executable, "-c", native_check], env=env, text=True).strip())
    write(WORK / "retrieval_checks.json", native_info["retrieval_checks"])
    note("native_preflight_passed", native_cover=True, native_actor_core=True, retrieval_checks_passed=True)

    dataset_path = root / config["kscb"]["path"]
    if digest(dataset_path) != config["kscb"]["sha256"]:
        raise ValueError("Pinned KSCB dataset SHA256 mismatch")

    ecfg = config["extract"]
    args = [
        sys.executable, "-m", "DanKS.training.kscb_shards",
        "--dataset", str(dataset_path),
        "--output", str(shards_out),
        "--splits", str(ecfg["splits"]),
        "--max-train-decisions", str(ecfg["max_train_decisions"]),
        "--max-val-decisions", str(ecfg["max_val_decisions"]),
        "--max-test-decisions", str(ecfg.get("max_test_decisions", 0)),
        "--shard-size", str(ecfg["shard_size"]),
        "--num-workers", str(ecfg["num_workers"]),
        "--matches-per-task", str(ecfg["matches_per_task"]),
        "--retrieval-budget-sec", str(ecfg["retrieval_budget_sec"]),
        "--max-partitions", str(ecfg["max_partitions"]),
        "--quality-filter", str(ecfg.get("quality_filter", "none")),
        "--max-hours", str(ecfg["max_hours"]),
    ]
    if ecfg.get("keep_trivial", False):
        args.append("--keep-trivial")

    command(args, env=env, cwd=root, log_name="extract.log")
    manifest = json.loads((shards_out / "shards_manifest.json").read_text(encoding="utf-8"))
    delivery = dict(
        status="ok",
        payload_sha256=PAYLOAD_SHA256,
        shards_dir=str(shards_out),
        splits=manifest["splits"],
        elapsed_sec=manifest["elapsed_sec"],
        stopped_early=manifest["stopped_early"],
        shard_files=len(manifest["files"]),
    )
    write(shards_out / "delivery.json", delivery)
    write(WORK / "delivery.json", delivery)
    # Remove extracted payload copy inside working dir so Kaggle output stays clean & compact
    shutil.rmtree(WORK / "payload", ignore_errors=True)
    note("kscb_shards_ready", **delivery)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        if "WORK" in globals():
            write(WORK / "entry_failure.json", dict(error=traceback.format_exc()))
        raise
