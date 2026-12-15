"""Deterministic generator for DanKS v5.0 (``danks_v5_schema_v3`` | 20.55M) Colab NVIDIA L4 Notebooks.

Generates 3 valid ``nbformat 4.5`` Colab L4 notebooks with 100% pure Python in every code cell
(ZERO IPython ``%`` or ``!`` shell magics; every code cell validated by
``ast.parse(..., feature_version=(3, 10))``):
  1. ``DanKS_v50_Phase2_SchemaV3_L4.ipynb``
  2. ``DanKS_v50_Stage2A_PPO_Warmstart_L4.ipynb``
  3. ``DanKS_v50_Stage2B_MultiWorld_M4_CFPI_L4.ipynb``

Writes all 3 notebooks atomically to BOTH:
  - ``D:\\project\\DanKS\\versions\\v5\\colab\\``
  - ``D:\\project\\DanKS\\runs\\colab_v50_l4\\``
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
from typing import Any

try:
    from .build_colab_l4_bundle_v50 import (
        BLIND_47_REL_PATH,
        BUNDLE_SCHEMA,
        DEFAULT_REPO_ROOT,
        FORBIDDEN_ENTRY_PATTERNS,
        LOCKED_BLIND_47_SHA256,
        MANIFEST_FILENAME,
        REQUIRED_CORE_PATHS,
        SCHEMA_SHA256,
        SCHEMA_VERSION,
    )
except ImportError:
    from build_colab_l4_bundle_v50 import (  # type: ignore[import-not-found,no-redef]
        BLIND_47_REL_PATH,
        BUNDLE_SCHEMA,
        DEFAULT_REPO_ROOT,
        FORBIDDEN_ENTRY_PATTERNS,
        LOCKED_BLIND_47_SHA256,
        MANIFEST_FILENAME,
        REQUIRED_CORE_PATHS,
        SCHEMA_SHA256,
        SCHEMA_VERSION,
    )

COLAB_DIR: Path = Path(__file__).resolve().parent
DEFAULT_RUNS_OUT_DIR: Path = DEFAULT_REPO_ROOT / "runs" / "colab_v50_l4"

PHASE2_NOTEBOOK_NAME: str = "DanKS_v50_Phase2_SchemaV3_L4.ipynb"
STAGE2A_NOTEBOOK_NAME: str = "DanKS_v50_Stage2A_PPO_Warmstart_L4.ipynb"
STAGE2B_NOTEBOOK_NAME: str = "DanKS_v50_Stage2B_MultiWorld_M4_CFPI_L4.ipynb"
STAGE2B_R4_NOTEBOOK_NAME: str = "DanKS_v50_Stage2B_R4_CleanAnchor_L4.ipynb"

ALL_NOTEBOOK_NAMES: tuple[str, ...] = (
    PHASE2_NOTEBOOK_NAME,
    STAGE2A_NOTEBOOK_NAME,
    STAGE2B_NOTEBOOK_NAME,
    STAGE2B_R4_NOTEBOOK_NAME,
)

_REQUIRED_CORE_PATHS: tuple[str, ...] = tuple(sorted(set(REQUIRED_CORE_PATHS)))


def _lines(source: str) -> list[str]:
    """Convert multi-line text into canonical nbformat ``source`` line list."""
    cleaned = source.strip("\n")
    if not cleaned:
        return []
    parts = cleaned.split("\n")
    return [line + "\n" for line in parts[:-1]] + [parts[-1]]


def _md_cell(cell_id: str, text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": _lines(text),
    }


def _code_cell(cell_id: str, code: str) -> dict[str, Any]:
    cleaned = code.strip("\n")
    for line in cleaned.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("%") or stripped.startswith("!"):
            raise ValueError(f"Forbidden IPython/shell magic in {cell_id}: {line!r}")
    ast.parse(cleaned, filename=f"<{cell_id}>", feature_version=(3, 10))
    return {
        "cell_type": "code",
        "id": cell_id,
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(cleaned),
    }


def _wrap_notebook(name: str, cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": name,
                "provenance": [],
                "gpuType": "L4",
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def _make_verify_bundle_helper_snippet() -> str:
    """Self-contained pure-Python zip & extracted-bundle verifier embedded in Cell 1."""
    req_tuple_repr = repr(_REQUIRED_CORE_PATHS)
    forb_tuple_repr = repr(tuple(FORBIDDEN_ENTRY_PATTERNS))
    return f'''
EXPECTED_BUNDLE_SCHEMA = {BUNDLE_SCHEMA!r}
EXPECTED_SCHEMA_VERSION = {SCHEMA_VERSION!r}
EXPECTED_SCHEMA_SHA256 = {SCHEMA_SHA256!r}
EXPECTED_BLIND_47_SHA256 = {LOCKED_BLIND_47_SHA256!r}
BLIND_47_REL = {BLIND_47_REL_PATH!r}
MANIFEST_NAME = {MANIFEST_FILENAME!r}
REQUIRED_CORE_PATHS = {req_tuple_repr}
FORBIDDEN_PATTERNS = {forb_tuple_repr}


def _assert_rel_posix_allowed(entry_name: str, *, allow_trailing_slash: bool = False) -> None:
    if not entry_name or entry_name.strip() != entry_name:
        raise RuntimeError(f"Invalid empty/whitespace bundle entry: {{entry_name!r}}")
    if "\\\\" in entry_name:
        raise RuntimeError(f"Forbidden backslash in bundle entry: {{entry_name!r}}")
    if entry_name.startswith("/"):
        raise RuntimeError(f"Forbidden absolute path in bundle entry: {{entry_name!r}}")
    if not allow_trailing_slash and entry_name.endswith("/"):
        raise RuntimeError(f"Forbidden trailing slash in bundle entry: {{entry_name!r}}")
    if "//" in entry_name:
        raise RuntimeError(f"Forbidden duplicate slash in bundle entry: {{entry_name!r}}")
    trimmed = entry_name.rstrip("/") if allow_trailing_slash else entry_name
    parts = trimmed.split("/") if trimmed else []
    if any(p in ("..", ".", "") for p in parts):
        raise RuntimeError(f"Forbidden path traversal segment in bundle entry: {{entry_name!r}}")
    low = entry_name.lower()
    parts_low = [p.lower() for p in parts]
    dir_parts_low = parts_low if allow_trailing_slash else parts_low[:-1]
    suffixes_low = (
        set()
        if (allow_trailing_slash and entry_name.endswith("/")) or not parts_low
        else set(Path(parts_low[-1]).suffixes)
    )
    for pat in FORBIDDEN_PATTERNS:
        if pat == "build/":
            matched = "build" in dir_parts_low
        elif pat.startswith(".") and pat != ".ds_store":
            matched = pat in suffixes_low
        else:
            matched = pat in low
        if matched:
            raise RuntimeError(f"Forbidden pattern {{pat!r}} in bundle entry: {{entry_name!r}}")


def _validate_manifest_dict(manifest: dict) -> dict:
    if not isinstance(manifest, dict):
        raise RuntimeError("bundle_manifest.json must be a JSON object")
    if manifest.get("bundle_schema") != EXPECTED_BUNDLE_SCHEMA:
        raise RuntimeError(f"bundle_schema mismatch: {{manifest.get('bundle_schema')!r}}")
    if manifest.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        raise RuntimeError(
            f"schema_version mismatch: {{manifest.get('schema_version')!r}} != {{EXPECTED_SCHEMA_VERSION!r}}"
        )
    if manifest.get("schema_sha256") != EXPECTED_SCHEMA_SHA256:
        raise RuntimeError(
            f"schema_sha256 mismatch: {{manifest.get('schema_sha256')!r}} != {{EXPECTED_SCHEMA_SHA256!r}}"
        )
    if manifest.get("blind_47_sha256") != EXPECTED_BLIND_47_SHA256:
        raise RuntimeError(f"manifest blind_47_sha256 mismatch: {{manifest.get('blind_47_sha256')!r}}")

    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        raise RuntimeError("manifest 'files' mapping must be a non-empty dict")
    if int(manifest.get("file_count", -1)) != len(files):
        raise RuntimeError(f"file_count mismatch: {{manifest.get('file_count')}} != {{len(files)}}")
    if BLIND_47_REL not in files:
        raise RuntimeError(f"manifest missing required blind_47 entry: {{BLIND_47_REL!r}}")
    missing_core = sorted(set(REQUIRED_CORE_PATHS) - set(files.keys()))
    if missing_core:
        raise RuntimeError(f"manifest missing required core files: {{missing_core}}")
    for rel_posix in files:
        _assert_rel_posix_allowed(rel_posix)
    return files


def verify_zip_before_extract(zip_path: Path) -> dict:
    zpath = Path(zip_path).resolve()
    with zipfile.ZipFile(zpath, mode="r") as zf:
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise RuntimeError("Duplicate entries detected in bundle zip")
        non_dir_entries = []
        for member in names:
            is_dir = member.endswith("/")
            _assert_rel_posix_allowed(member, allow_trailing_slash=is_dir)
            if not is_dir:
                non_dir_entries.append(member)
        if MANIFEST_NAME not in non_dir_entries:
            raise RuntimeError(f"Bundle zip missing root {{MANIFEST_NAME!r}}")
        manifest = json.loads(zf.read(MANIFEST_NAME).decode("utf-8"))
        files = _validate_manifest_dict(manifest)
        expected_entries = set(files.keys()) | {{MANIFEST_NAME}}
        actual_entries = set(non_dir_entries)
        if actual_entries != expected_entries:
            extra = sorted(actual_entries - expected_entries)
            missing = sorted(expected_entries - actual_entries)
            raise RuntimeError(
                f"Zip entries vs manifest mismatch before extract: extra={{extra[:5]}}, missing={{missing[:5]}}"
            )
    return manifest


def verify_extracted_bundle(bundle_root: Path) -> dict:
    root = Path(bundle_root).resolve()
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing {{manifest_path}}")
    if (root / "versions" / "v3").exists():
        raise RuntimeError(f"FORBIDDEN versions/v3 directory detected under {{root}}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = _validate_manifest_dict(manifest)

    actual_files = set()
    for p in root.rglob("*"):
        if p.is_file():
            rel_posix = p.relative_to(root).as_posix()
            _assert_rel_posix_allowed(rel_posix)
            actual_files.add(rel_posix)

    expected_files = set(files.keys()) | {{MANIFEST_NAME}}
    if actual_files != expected_files:
        extra = sorted(actual_files - expected_files)
        missing = sorted(expected_files - actual_files)
        raise RuntimeError(
            f"Extracted bundle file set mismatch: extra={{extra[:5]}}, missing={{missing[:5]}}"
        )

    total_bytes = 0
    for rel_posix, meta in files.items():
        disk_path = (root / rel_posix).resolve()
        disk_path.relative_to(root)
        if not disk_path.is_file():
            raise FileNotFoundError(f"Missing extracted file: {{rel_posix}}")
        h = hashlib.sha256()
        sz = 0
        with disk_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
                sz += len(chunk)
        digest = h.hexdigest()
        if sz != int(meta["size_bytes"]):
            raise RuntimeError(f"Size mismatch for {{rel_posix}}: {{sz}} != {{meta['size_bytes']}}")
        if digest != str(meta["sha256"]):
            raise RuntimeError(f"SHA-256 mismatch for {{rel_posix}}: {{digest}} != {{meta['sha256']}}")
        if rel_posix == BLIND_47_REL and digest != EXPECTED_BLIND_47_SHA256:
            raise RuntimeError(f"blind_47 SHA-256 mismatch on disk: {{digest}}")
        total_bytes += sz

    if total_bytes != int(manifest["total_uncompressed_bytes"]):
        raise RuntimeError(
            f"total_uncompressed_bytes mismatch: {{total_bytes}} != {{manifest['total_uncompressed_bytes']}}"
        )
    return {{
        "verified": True,
        "file_count": len(files),
        "total_uncompressed_bytes": total_bytes,
        "schema_version": manifest["schema_version"],
        "schema_sha256": manifest["schema_sha256"],
        "blind_47_sha256": manifest["blind_47_sha256"],
    }}
'''


def _make_stream_subprocess_snippet() -> str:
    return '''
def run_streaming_subprocess(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> int:
    cmd_str = " ".join(cmd)
    print("Launching command:", cmd_str, flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    except KeyboardInterrupt:
        print("\\n[Colab] KeyboardInterrupt caught -- forwarding SIGINT for clean atomic save...", flush=True)
        try:
            proc.send_signal(signal.SIGINT)
            rc = proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            print("[Colab] Subprocess did not exit in 45s -- terminating...", flush=True)
            proc.terminate()
            try:
                rc = proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
        raise
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass
    if rc != 0:
        raise RuntimeError(f"Subprocess failed with exit code {rc}: {cmd_str}")
    return rc
'''


def _make_native_build_cell_v50() -> str:
    """Pure-Python Cell 2: compile C++20 ``_danks_v5_cpp`` into ``/content/danks_v50_bundle/build/native_v5``."""
    return '''
# Cell 2: Compile & verify DanKS v5.0 C++20 native extension (_danks_v5_cpp) with Drive binary cache
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

NATIVE_OUT_DIR = Path("/content/danks_v50_bundle/build/native_v5")
NATIVE_CACHE_DIR = DRIVE_ROOT / "native_cache"
BUILD_NATIVE_SCRIPT = LOCAL_BUNDLE / "versions" / "v5" / "native" / "build_native.py"

if importlib.util.find_spec("pybind11") is None:
    print("Installing pybind11 for C++20 _danks_v5_cpp build...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pybind11"],
        check=True,
    )

NATIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
NATIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)

native_env = os.environ.copy()
native_env["PYTHONPATH"] = os.pathsep.join(
    [str(V5_CODE_ROOT), str(V4_CODE_ROOT), str(LOCAL_BUNDLE)]
)

build_native_cmd = [
    sys.executable,
    str(BUILD_NATIVE_SCRIPT),
    "--out-dir",
    str(NATIVE_OUT_DIR),
    "--cache-dir",
    str(NATIVE_CACHE_DIR),
    "--verify",
]

t_native0 = time.perf_counter()
print("Building / restoring C++20 _danks_v5_cpp:", " ".join(build_native_cmd), flush=True)
subprocess.run(build_native_cmd, cwd=str(LOCAL_BUNDLE), env=native_env, check=True)

os.environ["DANKS_V5_NATIVE_DIR"] = str(NATIVE_OUT_DIR)
os.environ.pop("DANKS_V5_DISABLE_CPP", None)

from DanKS_v5.core import native_bridge, schema as v5_schema

native_bridge.get_native_module(force_reload=True)
native_info = native_bridge.native_status()
assert native_info["available"] is True, f"C++20 _danks_v5_cpp unavailable: {native_info}"
assert native_info["schema_version"] == v5_schema.SCHEMA_VERSION
assert native_info["schema_sha256"] == v5_schema.SCHEMA_SHA256

print(
    f"C++20 _danks_v5_cpp ready in {time.perf_counter() - t_native0:.1f}s | "
    f"DANKS_V5_NATIVE_DIR={os.environ['DANKS_V5_NATIVE_DIR']} | "
    f"module={native_info['module_path']} | "
    f"SCHEMA_VERSION={native_info['schema_version']} | "
    f"SCHEMA_SHA256={native_info['schema_sha256']}"
)
'''


# ---------------------------------------------------------------------------
# Notebook 1: DanKS v5.0 Stage 1 — Full Phase 2 HCO-BC + Gate 1
# ---------------------------------------------------------------------------


def build_phase2_v50_notebook() -> dict[str, Any]:
    title_md = """# DanKS v5.0 (`danks_v5_schema_v3` | 20.55M) — Stage 1: Full Phase 2 HCO-BC + Gate 1

> **Architecture & Contract**: **100% pure zero-search neural network** (`DanKSv5Net`, `20.55M` deployable params, `danks_v5_schema_v3`: `STATE_DIM=606`, `HISTORY=[128, 42]`, `ACTION_DIM=144`, `FULL_STATE_DIM=698`, `BELIEF=3x16+15` with O(N) 16-ch per-action belief coupling). **ZERO inference-time search, ZERO NewRet, ZERO heuristic action pruning.**

### Quickstart (Google Colab NVIDIA L4 24 GB)
1. Upload the verified bundle to Google Drive:
   `/content/drive/MyDrive/danks_v50/danks_v50_colab_l4_bundle.zip`
2. Select **Runtime -> Change runtime type -> `L4 GPU`**, then click **Run All**.
3. **Google Drive Output Directory**: `/content/drive/MyDrive/danks_v50/phase2_v50` (100% physically isolated from `MyDrive/danks_v4/`).
4. **Resumable (`--resume`)**: All Phase 2 exports (`v5_kscb_pretrain.pt`, `v5_hco_room_avg_deploy.pt`, `v5_hco_winner_deploy.pt`, `v5_bc_init.pt`, `v5_bc_deploy.pt`) and `phase2_scorecard_v50.json` are atomically synced to Drive.
"""

    cell1_code = f'''
# Cell 1: Verify CUDA GPU + Mount Drive + Verify & Extract DanKS v5.0 Bundle
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
import torch
{_make_verify_bundle_helper_snippet()}

BANNER = "DanKS v5.0 (danks_v5_schema_v3 | 20.55M) — Stage 1: Full Phase 2 HCO-BC + Gate 1"
print("=" * len(BANNER))
print(BANNER)
print("=" * len(BANNER))

if not torch.cuda.is_available():
    raise RuntimeError(
        "No CUDA GPU detected! Go to Runtime -> Change runtime type -> NVIDIA L4 GPU."
    )

props = torch.cuda.get_device_properties(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = props.total_memory / (1024.0 ** 3)
try:
    bf16_ok = bool(cap >= (8, 0) and torch.cuda.is_bf16_supported(including_emulation=False))
except TypeError:
    bf16_ok = bool(cap >= (8, 0) and torch.cuda.is_bf16_supported())

print(f"Python  : {{sys.version.split()[0]}} | PyTorch: {{torch.__version__}}")
print(f"GPU     : {{props.name}} (sm_{{cap[0]}}{{cap[1]}}) | VRAM: {{vram_gb:.2f}} GB | bf16_native={{bf16_ok}}")

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

try:
    from google.colab import drive  # type: ignore[import-not-found]
except ImportError as exc:
    raise RuntimeError("google.colab.drive is unavailable; open this notebook in Google Colab.") from exc

drive.mount("/content/drive", force_remount=False)

DRIVE_ROOT = Path("/content/drive/MyDrive/danks_v50")
BUNDLE_ZIP = DRIVE_ROOT / "danks_v50_colab_l4_bundle.zip"
LOCAL_ZIP = Path("/content/danks_v50_colab_l4_bundle.zip")
LOCAL_BUNDLE = Path("/content/danks_v50_bundle")
WORK_DIR = Path("/content/danks_v50_work/phase2_v50")
DRIVE_DIR = Path("/content/drive/MyDrive/danks_v50/phase2_v50")
SEED = 20261211
EXTRACT_WORKERS = min(8, max(2, os.cpu_count() or 4))

if not BUNDLE_ZIP.is_file():
    raise FileNotFoundError(
        f"Bundle zip not found on Google Drive: {{BUNDLE_ZIP}}\\n"
        "Upload danks_v50_colab_l4_bundle.zip to /content/drive/MyDrive/danks_v50/ and re-run."
    )

WORK_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_DIR.mkdir(parents=True, exist_ok=True)

content_usage = shutil.disk_usage("/content")
free_gb = content_usage.free / (1024.0 ** 3)
print(f"/content SSD free: {{free_gb:.1f}} GB | EXTRACT_WORKERS={{EXTRACT_WORKERS}}")

t0 = time.perf_counter()
shutil.copy2(BUNDLE_ZIP, LOCAL_ZIP)
verify_zip_before_extract(LOCAL_ZIP)

if LOCAL_BUNDLE.exists():
    shutil.rmtree(LOCAL_BUNDLE)
LOCAL_BUNDLE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(LOCAL_ZIP, mode="r") as zf:
    zf.extractall(LOCAL_BUNDLE)

verify_report = verify_extracted_bundle(LOCAL_BUNDLE)
print(
    f"Bundle verified & extracted in {{time.perf_counter() - t0:.1f}}s | "
    f"files={{verify_report['file_count']}} | "
    f"uncompressed={{verify_report['total_uncompressed_bytes'] / (1024**2):.2f}} MB"
)

V5_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v5"
V4_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v4"
DATA_DIR = V4_CODE_ROOT / "data_clean"
PIPELINE_SCRIPT = V5_CODE_ROOT / "DanKS_v5" / "training" / "phase2_pipeline.py"

for p_str in (str(LOCAL_BUNDLE), str(V4_CODE_ROOT), str(V5_CODE_ROOT)):
    if p_str in sys.path:
        sys.path.remove(p_str)
    sys.path.insert(0, p_str)

import DanKS_v5
from DanKS_v5.core.schema import SCHEMA_SHA256, SCHEMA_VERSION

assert SCHEMA_VERSION == EXPECTED_SCHEMA_VERSION, (SCHEMA_VERSION, EXPECTED_SCHEMA_VERSION)
assert SCHEMA_SHA256 == EXPECTED_SCHEMA_SHA256, (SCHEMA_SHA256, EXPECTED_SCHEMA_SHA256)
assert str(Path(DanKS_v5.__file__).resolve()).startswith(str(LOCAL_BUNDLE.resolve()))

print(f"SCHEMA_VERSION : {{SCHEMA_VERSION}}")
print(f"SCHEMA_SHA256  : {{SCHEMA_SHA256}}")
print(f"blind_47_sha256: {{verify_report['blind_47_sha256']}} (LOCKED MATCH)")
print(f"Drive Dir      = {{DRIVE_DIR}}")
print(f"Work Dir (SSD) = {{WORK_DIR}}")
'''

    cell2_code = _make_native_build_cell_v50()

    cell3_code = f'''
# Cell 3: Stream live stdout running DanKS v5.0 Phase 2 Pipeline (--stage all --resume)
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
{_make_stream_subprocess_snippet()}

SUBPROC_ENV = os.environ.copy()
SUBPROC_ENV["OMP_NUM_THREADS"] = "1"
SUBPROC_ENV["MKL_NUM_THREADS"] = "1"
SUBPROC_ENV["OPENBLAS_NUM_THREADS"] = "1"
SUBPROC_ENV["NUMEXPR_NUM_THREADS"] = "1"
SUBPROC_ENV["PYTHONUNBUFFERED"] = "1"
SUBPROC_ENV["PYTHONPATH"] = os.pathsep.join(
    [str(V5_CODE_ROOT), str(V4_CODE_ROOT), str(LOCAL_BUNDLE)]
)
SUBPROC_ENV["DANKS_V5_NATIVE_DIR"] = os.environ.get(
    "DANKS_V5_NATIVE_DIR", "/content/danks_v50_bundle/build/native_v5"
)

phase2_cmd = [
    sys.executable,
    "-u",
    str(PIPELINE_SCRIPT),
    "--stage",
    "all",
    "--resume",
    "--work-dir",
    "/content/danks_v50_work/phase2_v50",
    "--drive-dir",
    "/content/drive/MyDrive/danks_v50/phase2_v50",
    "--data-dir",
    "/content/danks_v50_bundle/versions/v4/data_clean",
    "--amp-dtype",
    "auto",
    "--num-workers",
    str(EXTRACT_WORKERS),
    "--seed",
    "20261211",
]

t_start = time.perf_counter()
print("=== Launching DanKS v5.0 (danks_v5_schema_v3 | 20.55M) Phase 2 Pipeline ===", flush=True)
run_streaming_subprocess(phase2_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
print(
    f"=== DanKS v5.0 Phase 2 Pipeline Finished in {{(time.perf_counter() - t_start) / 60.0:.1f}} min ===",
    flush=True,
)
'''

    cell4_code = '''
# Cell 4: Display phase2_scorecard_v50.json Gate 1 Summary & Verify All 5 Drive Exports
import json
from pathlib import Path


def _fmt_f(val, digits: int = 4) -> str:
    return "N/A" if val is None else f"{float(val):.{digits}f}"


def _fmt_pct(val, digits: int = 2) -> str:
    return "N/A" if val is None else f"{float(val) * 100.0:.{digits}f}%"


local_sc = WORK_DIR / "phase2_scorecard_v50.json"
drive_sc = DRIVE_DIR / "phase2_scorecard_v50.json"
scorecard_path = local_sc if local_sc.is_file() else drive_sc
if not scorecard_path.is_file():
    raise FileNotFoundError(
        f"phase2_scorecard_v50.json not found at {local_sc} or {drive_sc}."
    )

scorecard = json.loads(scorecard_path.read_text(encoding="utf-8"))
models = scorecard.get("models") or {}
print(
    f"Loaded {scorecard_path} | schema_version={scorecard.get('schema_version')} | "
    f"smoke={scorecard.get('smoke')} | device={scorecard.get('device')}"
)
print()

hdr = (
    f"{'Model':<17} {'Split':<9} {'MC_NLL':>7} {'MC_T1':>7} {'MC_T3':>7} "
    f"{'<=64NLL':>8} {'<=64T1':>7} {'>64NLL':>8} {'>64T1':>7} "
    f"{'BelKL':>7} {'AUC15':>7} {'B16RMS':>8} {'Canary9':>8}"
)
print(hdr)
print("-" * len(hdr))

for m_name in ("v5_hco_room_avg", "v5_hco_winner", "v5_bc_deploy"):
    info = models.get(m_name)
    if not info:
        print(f"{m_name:<17} [MISSING]")
        continue
    canary = info.get("canary_9") or {}
    canary_s = f"{canary.get('passed_count', 0)}/{canary.get('total', 9)}"
    bdiag = info.get("per_action_belief_diagnostics") or {}
    b16_rms = _fmt_f(bdiag.get("belief_16_weight_rms"), 5)

    for sp_key in ("blind_47", "blind_100"):
        sp = info.get(sp_key) or {}
        hs = sp.get("history_slices") or {}
        bm = sp.get("belief_metrics") or {}
        print(
            f"{m_name:<17} {sp_key:<9} "
            f"{_fmt_f(sp.get('multi_choice_nll'), 4):>7} "
            f"{_fmt_pct(sp.get('multi_choice_top1_acc'), 2):>7} "
            f"{_fmt_pct(sp.get('multi_choice_top3_acc'), 2):>7} "
            f"{_fmt_f(hs.get('le64_nll'), 4):>8} "
            f"{_fmt_pct(hs.get('le64_top1'), 2):>7} "
            f"{_fmt_f(hs.get('gt64_nll'), 4):>8} "
            f"{_fmt_pct(hs.get('gt64_top1'), 2):>7} "
            f"{_fmt_f(bm.get('belief_kl'), 4):>7} "
            f"{_fmt_f(bm.get('belief_auc_15_mean'), 4):>7} "
            f"{b16_rms:>8} "
            f"{canary_s:>8}"
        )

print("\\n=== 16-Channel Per-Action Belief Weight Diagnostics ===")
for m_name in ("v5_hco_room_avg", "v5_hco_winner", "v5_bc_deploy"):
    info = models.get(m_name) or {}
    bdiag = info.get("per_action_belief_diagnostics") or {}
    print(
        f"  {m_name:<17}: enabled={bdiag.get('enabled')} | "
        f"belief_16_rms={bdiag.get('belief_16_weight_rms')} | "
        f"base_rms={bdiag.get('base_weight_rms')} | "
        f"ratio={bdiag.get('ratio_belief_to_base')}"
    )

print("\\n=== Verifying All 5 Phase 2 Google Drive Exports ===")
expected_exports = (
    "v5_kscb_pretrain.pt",
    "v5_hco_room_avg_deploy.pt",
    "v5_hco_winner_deploy.pt",
    "v5_bc_init.pt",
    "v5_bc_deploy.pt",
)
missing_exports = []
for fname in expected_exports:
    p = DRIVE_DIR / "exports" / fname
    if not p.is_file() or p.stat().st_size <= 0:
        missing_exports.append(str(p))
        print(f"  [MISSING] {p}")
    else:
        print(f"  [OK]      {p} ({p.stat().st_size / (1024**2):.2f} MB)")

if missing_exports:
    raise RuntimeError(f"Missing Phase 2 Drive exports: {missing_exports}")
print("\\nGate 1 scorecard displayed & all 5 Drive exports verified. Ready for Stage 2A PPO Warmstart!")
'''

    cells = [
        _md_cell("p2-v50-title", title_md),
        _code_cell("p2-v50-cell-1-gpu-drive-bundle", cell1_code),
        _code_cell("p2-v50-cell-2-build-native", cell2_code),
        _code_cell("p2-v50-cell-3-run-phase2", cell3_code),
        _code_cell("p2-v50-cell-4-scorecard-gate1", cell4_code),
    ]
    return _wrap_notebook(PHASE2_NOTEBOOK_NAME, cells)


# ---------------------------------------------------------------------------
# Notebook 2: DanKS v5.0 Stage 2A — Fast PPO Warmstart w/ v4.6-r2 iter03 Sparring
# ---------------------------------------------------------------------------


def build_stage2a_ppo_v50_notebook() -> dict[str, Any]:
    title_md = """# DanKS v5.0 (`danks_v5_schema_v3` | 20.55M) — Stage 2A: Fast PPO Warmstart w/ v4.6-r2 iter03 Sparring

> **Architecture & Contract**: **100% pure zero-search neural network** (`DanKSv5Net`, `20.55M` deployable params, `danks_v5_schema_v3`). Runs 9-slot C++20 `BatchedEnvPool` + `GPUBatchRunnerV5` with Slot 8 running `v4.6-r2 iter03` at full C++20 GPU batch speed via zero-copy `V46ZeroCopyPolicyAdapter`, 4-optimizer disjoint `PPOTrainerV5` (`belief_coef=0.25`, fresh `PrivilegedOracleCriticV5`), and auto-exports `handoff_to_cfpi_deploy.pt`. **ZERO search, ZERO NewRet, ZERO heuristic pruning.**

### Quickstart (Google Colab NVIDIA L4 24 GB)
1. Prerequisites on Drive:
   - `/content/drive/MyDrive/danks_v50/danks_v50_colab_l4_bundle.zip`
   - `/content/drive/MyDrive/danks_v50/phase2_v50/exports/v5_bc_init.pt` & `v5_hco_winner_deploy.pt`
   - `v4.6-r2 iter03` sparring checkpoint (auto-located at `/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt` or fallback `/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt`)
2. Select **Runtime -> Change runtime type -> `L4 GPU`**, then click **Run All**.
3. **Google Drive Output Directory**: `/content/drive/MyDrive/danks_v50/ppo_warmstart_v50`.
"""

    cell1_code = f'''
# Cell 1: Verify GPU + Mount Drive + Verify & Extract Bundle + Locate Phase 2 & v4.6-r2 iter03 Checkpoints
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
import torch
{_make_verify_bundle_helper_snippet()}

BANNER = "DanKS v5.0 (danks_v5_schema_v3 | 20.55M) — Stage 2A: Fast PPO Warmstart w/ v4.6-r2 iter03 Sparring"
print("=" * len(BANNER))
print(BANNER)
print("=" * len(BANNER))

if not torch.cuda.is_available():
    raise RuntimeError(
        "No CUDA GPU detected! Go to Runtime -> Change runtime type -> NVIDIA L4 GPU."
    )

props = torch.cuda.get_device_properties(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = props.total_memory / (1024.0 ** 3)
print(f"Python  : {{sys.version.split()[0]}} | PyTorch: {{torch.__version__}}")
print(f"GPU     : {{props.name}} (sm_{{cap[0]}}{{cap[1]}}) | VRAM: {{vram_gb:.2f}} GB")

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

try:
    from google.colab import drive  # type: ignore[import-not-found]
except ImportError as exc:
    raise RuntimeError("google.colab.drive is unavailable; open this notebook in Google Colab.") from exc

drive.mount("/content/drive", force_remount=False)

DRIVE_ROOT = Path("/content/drive/MyDrive/danks_v50")
BUNDLE_ZIP = DRIVE_ROOT / "danks_v50_colab_l4_bundle.zip"
LOCAL_ZIP = Path("/content/danks_v50_colab_l4_bundle.zip")
LOCAL_BUNDLE = Path("/content/danks_v50_bundle")
WORK_DIR = Path("/content/danks_v50_work/ppo_warmstart_v50")
DRIVE_DIR = Path("/content/drive/MyDrive/danks_v50/ppo_warmstart_v50")
PHASE2_EXPORTS_DIR = DRIVE_ROOT / "phase2_v50" / "exports"
STAGED_CKPTS_DIR = WORK_DIR / "staged_ckpts"
SEED = 20261211

if not BUNDLE_ZIP.is_file():
    raise FileNotFoundError(f"Bundle zip not found on Google Drive: {{BUNDLE_ZIP}}")

WORK_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_DIR.mkdir(parents=True, exist_ok=True)
STAGED_CKPTS_DIR.mkdir(parents=True, exist_ok=True)

t0 = time.perf_counter()
shutil.copy2(BUNDLE_ZIP, LOCAL_ZIP)
verify_zip_before_extract(LOCAL_ZIP)

if LOCAL_BUNDLE.exists():
    shutil.rmtree(LOCAL_BUNDLE)
LOCAL_BUNDLE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(LOCAL_ZIP, mode="r") as zf:
    zf.extractall(LOCAL_BUNDLE)

verify_report = verify_extracted_bundle(LOCAL_BUNDLE)
print(
    f"Bundle verified & extracted in {{time.perf_counter() - t0:.1f}}s | "
    f"files={{verify_report['file_count']}}"
)

V5_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v5"
V4_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v4"
DATA_DIR = V4_CODE_ROOT / "data_clean"
FABLE_WEIGHTS = LOCAL_BUNDLE / "external" / "fabledan_weights.npz"
PPO_SCRIPT = V5_CODE_ROOT / "DanKS_v5" / "rl" / "train_ppo_warmstart_v50.py"

for p_str in (str(LOCAL_BUNDLE), str(V4_CODE_ROOT), str(V5_CODE_ROOT)):
    if p_str in sys.path:
        sys.path.remove(p_str)
    sys.path.insert(0, p_str)

import DanKS_v5
from DanKS_v5.core.schema import SCHEMA_SHA256, SCHEMA_VERSION
from DanKS_v5.model.v46_adapter import V46ZeroCopyPolicyAdapter

assert SCHEMA_VERSION == EXPECTED_SCHEMA_VERSION, (SCHEMA_VERSION, EXPECTED_SCHEMA_VERSION)
assert SCHEMA_SHA256 == EXPECTED_SCHEMA_SHA256, (SCHEMA_SHA256, EXPECTED_SCHEMA_SHA256)
assert V46ZeroCopyPolicyAdapter is not None

print(f"SCHEMA_VERSION : {{SCHEMA_VERSION}}")
print(f"SCHEMA_SHA256  : {{SCHEMA_SHA256}}")
print(f"Drive Dir      = {{DRIVE_DIR}}")
print(f"Work Dir (SSD) = {{WORK_DIR}}")

# Locate & stage Phase 2 exports onto local NVMe SSD
DRIVE_BC_INIT = PHASE2_EXPORTS_DIR / "v5_bc_init.pt"
DRIVE_HCO_WINNER = PHASE2_EXPORTS_DIR / "v5_hco_winner_deploy.pt"
DRIVE_HCO_AVG = PHASE2_EXPORTS_DIR / "v5_hco_room_avg_deploy.pt"

if not DRIVE_BC_INIT.is_file():
    raise FileNotFoundError(
        f"Required Phase 2 checkpoint missing: {{DRIVE_BC_INIT}}. Run Stage 1 Phase 2 notebook first."
    )
LOCAL_BC_INIT = STAGED_CKPTS_DIR / "v5_bc_init.pt"
shutil.copy2(DRIVE_BC_INIT, LOCAL_BC_INIT)
print(f"  [REQUIRED] bc_init    -> {{LOCAL_BC_INIT}} ({{LOCAL_BC_INIT.stat().st_size / (1024**2):.2f}} MB)")

LOCAL_HCO_WINNER = None
if DRIVE_HCO_WINNER.is_file():
    LOCAL_HCO_WINNER = STAGED_CKPTS_DIR / "v5_hco_winner_deploy.pt"
    shutil.copy2(DRIVE_HCO_WINNER, LOCAL_HCO_WINNER)
    print(f"  [STAGED]   hco_winner -> {{LOCAL_HCO_WINNER}} ({{LOCAL_HCO_WINNER.stat().st_size / (1024**2):.2f}} MB)")
else:
    print(f"  [WARN]     v5_hco_winner_deploy.pt not found at {{DRIVE_HCO_WINNER}} (will fallback to bc_init)")

LOCAL_HCO_AVG = None
if DRIVE_HCO_AVG.is_file():
    LOCAL_HCO_AVG = STAGED_CKPTS_DIR / "v5_hco_room_avg_deploy.pt"
    shutil.copy2(DRIVE_HCO_AVG, LOCAL_HCO_AVG)
    print(f"  [STAGED]   hco_avg    -> {{LOCAL_HCO_AVG}} ({{LOCAL_HCO_AVG.stat().st_size / (1024**2):.2f}} MB)")
else:
    print(f"  [OPTIONAL] v5_hco_room_avg_deploy.pt not found at {{DRIVE_HCO_AVG}}")

# Auto-locate v4.6-r2 iter03 sparring checkpoint (primary v4 Drive path, then v5 refs fallback)
V46_CANDIDATES = (
    Path("/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt"),
    Path("/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt"),
)
DRIVE_V46_CHAMP = None
for cand in V46_CANDIDATES:
    if cand.is_file() and cand.stat().st_size > 0:
        DRIVE_V46_CHAMP = cand
        break

LOCAL_V46_CHAMP = None
if DRIVE_V46_CHAMP is not None:
    LOCAL_V46_CHAMP = STAGED_CKPTS_DIR / "v46_r2_iter03_best_cand.pt"
    shutil.copy2(DRIVE_V46_CHAMP, LOCAL_V46_CHAMP)
    print(
        f"  [STAGED]   v46_champ  -> {{LOCAL_V46_CHAMP}} "
        f"(from {{DRIVE_V46_CHAMP}}, {{LOCAL_V46_CHAMP.stat().st_size / (1024**2):.2f}} MB)"
    )
else:
    print(
        "  [WARNING]  v4.6-r2 iter03 checkpoint not found at either "
        "/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt or "
        "/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt; "
        "proceeding without SLOT_V46_CHAMP."
    )

assert FABLE_WEIGHTS.is_file(), f"Missing FableDan weights: {{FABLE_WEIGHTS}}"
print(f"  [STAGED]   fabledan   -> {{FABLE_WEIGHTS}}")
'''

    cell2_code = _make_native_build_cell_v50()

    cell3_code = f'''
# Cell 3: Stream live stdout running DanKS v5.0 Stage 2A Fast PPO Warmstart (--resume)
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
{_make_stream_subprocess_snippet()}

SUBPROC_ENV = os.environ.copy()
SUBPROC_ENV["OMP_NUM_THREADS"] = "1"
SUBPROC_ENV["MKL_NUM_THREADS"] = "1"
SUBPROC_ENV["OPENBLAS_NUM_THREADS"] = "1"
SUBPROC_ENV["NUMEXPR_NUM_THREADS"] = "1"
SUBPROC_ENV["PYTHONUNBUFFERED"] = "1"
SUBPROC_ENV["PYTHONPATH"] = os.pathsep.join(
    [str(V5_CODE_ROOT), str(V4_CODE_ROOT), str(LOCAL_BUNDLE)]
)
SUBPROC_ENV["DANKS_V5_NATIVE_DIR"] = os.environ.get(
    "DANKS_V5_NATIVE_DIR", "/content/danks_v50_bundle/build/native_v5"
)

ppo_cmd = [
    sys.executable,
    "-u",
    str(PPO_SCRIPT),
    "--work-dir",
    "/content/danks_v50_work/ppo_warmstart_v50",
    "--drive-dir",
    "/content/drive/MyDrive/danks_v50/ppo_warmstart_v50",
    "--bc-init-ckpt",
    str(LOCAL_BC_INIT),
    "--fabledan-weights",
    str(FABLE_WEIGHTS),
    "--fabledan-source-dir",
    str(LOCAL_BUNDLE / "external"),
    "--data-dir",
    str(DATA_DIR),
    "--total-games",
    "120000",
    "--games-per-update",
    "512",
    "--eval-every-games",
    "20000",
    "--num-envs",
    "128",
    "--amp-dtype",
    "auto",
    "--seed",
    "20261211",
    "--resume",
]

if LOCAL_HCO_WINNER is not None:
    ppo_cmd.extend(["--hco-winner-ckpt", str(LOCAL_HCO_WINNER)])
if LOCAL_HCO_AVG is not None:
    ppo_cmd.extend(["--hco-avg-ckpt", str(LOCAL_HCO_AVG)])
if LOCAL_V46_CHAMP is not None:
    ppo_cmd.extend(["--v46-champ-ckpt", str(LOCAL_V46_CHAMP)])

t_start = time.perf_counter()
print("=== Launching DanKS v5.0 Stage 2A Fast PPO Warmstart ===", flush=True)
run_streaming_subprocess(ppo_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
print(
    f"=== DanKS v5.0 Stage 2A PPO Warmstart Finished in {{(time.perf_counter() - t_start) / 60.0:.1f}} min ===",
    flush=True,
)
'''

    cell4_code = '''
# Cell 4: Display ppo_metrics.jsonl & Verify handoff_to_cfpi_deploy.pt on Google Drive
import json
from pathlib import Path

metrics_path = WORK_DIR / "ppo_metrics.jsonl"
if not metrics_path.is_file():
    metrics_path = DRIVE_DIR / "ppo_metrics.jsonl"

if not metrics_path.is_file():
    raise FileNotFoundError(f"ppo_metrics.jsonl not found under {WORK_DIR} or {DRIVE_DIR}.")

rows = [json.loads(ln) for ln in metrics_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
eval_rows = [r for r in rows if r.get("event") == "eval"]
upd_rows = [r for r in rows if r.get("event") == "update"]

print(f"Loaded {metrics_path}: {len(upd_rows)} updates, {len(eval_rows)} eval checkpoints")
print()
print("=== Stage 2A Evaluation Progression ===")
for r in eval_rows:
    print(
        f"Eval {int(r.get('eval_idx', 0)):02d} @ {int(r.get('games_completed', 0)):>6d}g "
        f"(u={int(r.get('update_step', 0)):04d}) | "
        f"comp={r.get('composite')} | h2h_wr={r.get('h2h_wr')} (ev={r.get('h2h_bean_ev')}) | "
        f"het_wr={r.get('het_wr')} | fb_wr={r.get('fabledan_wr')} | "
        f"mc_nll={r.get('mc_nll')} | gt64_nll={r.get('gt64_nll')} | "
        f"bKL={r.get('belief_kl')} auc15={r.get('belief_auc15')} | "
        f"eb={r.get('early_bomb')} fl_str={r.get('free_straight')} | "
        f"wd={r.get('watchdog_action')} best={r.get('saved_best')}"
    )

if upd_rows:
    last_u = upd_rows[-1]
    print("\\nLatest update row:")
    print(
        f"  u={last_u.get('update_step')} games={last_u.get('games_completed')} "
        f"gps={last_u.get('games_per_sec')} pol={last_u.get('policy_loss')} "
        f"crit={last_u.get('critic_loss')} ev={last_u.get('oracle_ev')} "
        f"bel={last_u.get('belief_loss')} rkl={last_u.get('ref_kl')} ent={last_u.get('norm_entropy')}"
    )

summary_path = DRIVE_DIR / "handoff_summary.json"
if not summary_path.is_file():
    summary_path = WORK_DIR / "handoff_summary.json"
if summary_path.is_file():
    print(f"\\n=== {summary_path.name} ===")
    print(summary_path.read_text(encoding="utf-8"))

drive_handoff = DRIVE_DIR / "handoff_to_cfpi_deploy.pt"
drive_best = DRIVE_DIR / "best_deploy.pt"
if not drive_handoff.is_file() or drive_handoff.stat().st_size <= 0:
    raise FileNotFoundError(
        f"Required Stage 2A handoff checkpoint missing on Drive: {drive_handoff}"
    )
print(f"[OK] Drive handoff_to_cfpi_deploy.pt : {drive_handoff} ({drive_handoff.stat().st_size / (1024**2):.2f} MB)")
if drive_best.is_file():
    print(f"[OK] Drive best_deploy.pt            : {drive_best} ({drive_best.stat().st_size / (1024**2):.2f} MB)")
print("\\nStage 2A handoff verified on Drive! Ready for Stage 2B M=4 Multi-World CF-PI.")
'''

    cells = [
        _md_cell("s2a-v50-title", title_md),
        _code_cell("s2a-v50-cell-1-gpu-drive-bundle-ckpts", cell1_code),
        _code_cell("s2a-v50-cell-2-build-native", cell2_code),
        _code_cell("s2a-v50-cell-3-run-ppo", cell3_code),
        _code_cell("s2a-v50-cell-4-metrics-handoff", cell4_code),
    ]
    return _wrap_notebook(STAGE2A_NOTEBOOK_NAME, cells)


# ---------------------------------------------------------------------------
# Notebook 3: DanKS v5.0 Stage 2B — M=4 Multi-World Unbiased CF-PI
# ---------------------------------------------------------------------------


def build_stage2b_cfpi_m4_v50_notebook() -> dict[str, Any]:
    title_md = """# DanKS v5.0 (`danks_v5_schema_v3` | 20.55M) — Stage 2B: M=4 Multi-World Unbiased CF-PI (7-Gate + Model Soup)

> **Architecture & Contract**: **100% pure zero-search neural network** (`DanKSv5Net`, `20.55M` deployable params, `danks_v5_schema_v3`). Runs M=4 Multi-World Determinized CRN unbiased Counterfactual Policy Improvement (locally proven Arm B recipe: policy-weighted baseline, closed-form Mirror Descent, strict `epochs=1`, continuous `BeliefHeadV5` update `belief_coef=0.25`), evaluated by the upgraded **7-Gate Anti-Regression Pareto Acceptance** + automatic **Model Soup** (`1.0 / 0.75 / 0.50 / 0.25`). **ZERO search, ZERO NewRet, ZERO heuristic pruning.**

### Quickstart (Google Colab NVIDIA L4 24 GB)
1. Prerequisites on Drive:
   - `/content/drive/MyDrive/danks_v50/danks_v50_colab_l4_bundle.zip`
   - Stage 2A `/content/drive/MyDrive/danks_v50/ppo_warmstart_v50/handoff_to_cfpi_deploy.pt` (fallback `best_deploy.pt`, fallback Phase 2 `v5_bc_deploy.pt`)
   - Phase 2 `/content/drive/MyDrive/danks_v50/phase2_v50/exports/v5_hco_winner_deploy.pt` & `v5_bc_deploy.pt`
   - `v4.6-r2 iter03` benchmark/sparring checkpoint (auto-located at `/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt` or fallback `/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt`)
2. Select **Runtime -> Change runtime type -> `L4 GPU`**, then click **Run All**.
3. **Google Drive Output Directory**: `/content/drive/MyDrive/danks_v50/cf_pi_m1_mse_v50_r3` (Round 3: `M=1` true Bayesian posterior, linear unbiased `MSE`, `tau=0.3333 [eta=3.0]`, `lr=2.5e-5`, `25,000` states/iter on T4 / `30,000` on L4, `--min-fable-wr 0.68`).
"""

    cell1_code = f'''
# Cell 1: Verify GPU + Mount Drive + Verify & Extract Bundle + Auto-Locate Stage 2A, Phase 2 & v4.6-r2 iter03 Checkpoints
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
import torch
{_make_verify_bundle_helper_snippet()}

BANNER = "DanKS v5.0 (danks_v5_schema_v3 | 20.55M) — Stage 2B: M=1 True-Posterior Linear MSE CF-PI (7-Gate + Model Soup) [Round 3]"
print("=" * len(BANNER))
print(BANNER)
print("=" * len(BANNER))

if not torch.cuda.is_available():
    raise RuntimeError(
        "No CUDA GPU detected! Go to Runtime -> Change runtime type -> NVIDIA L4 GPU."
    )

props = torch.cuda.get_device_properties(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = props.total_memory / (1024.0 ** 3)
print(f"Python  : {{sys.version.split()[0]}} | PyTorch: {{torch.__version__}}")
print(f"GPU     : {{props.name}} (sm_{{cap[0]}}{{cap[1]}}) | VRAM: {{vram_gb:.2f}} GB")

if vram_gb >= 18.0:
    GRAD_ACCUM = 1
    MAX_MICRO_TOKENS = 32768
    STATES_PER_ITER = 30000
    GPU_PROFILE = "L4/HighVRAM (>=18GB)"
elif vram_gb >= 12.0:
    GRAD_ACCUM = 2
    MAX_MICRO_TOKENS = 16384
    STATES_PER_ITER = 25000
    GPU_PROFILE = "T4/MidVRAM (12-18GB)"
else:
    GRAD_ACCUM = 4
    MAX_MICRO_TOKENS = 8192
    STATES_PER_ITER = 4000
    GPU_PROFILE = "Local/LowVRAM (<12GB)"

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

try:
    from google.colab import drive  # type: ignore[import-not-found]
except ImportError as exc:
    raise RuntimeError("google.colab.drive is unavailable; open this notebook in Google Colab.") from exc

drive.mount("/content/drive", force_remount=False)

DRIVE_ROOT = Path("/content/drive/MyDrive/danks_v50")
BUNDLE_ZIP = DRIVE_ROOT / "danks_v50_colab_l4_bundle.zip"
LOCAL_ZIP = Path("/content/danks_v50_colab_l4_bundle.zip")
LOCAL_BUNDLE = Path("/content/danks_v50_bundle")
WORK_DIR = Path("/content/danks_v50_work/cf_pi_m1_mse_v50_r3")
DRIVE_DIR = Path("/content/drive/MyDrive/danks_v50/cf_pi_m1_mse_v50_r3")
STAGE2A_DRIVE_DIR = DRIVE_ROOT / "ppo_warmstart_v50"
PHASE2_EXPORTS_DIR = DRIVE_ROOT / "phase2_v50" / "exports"
STAGED_CKPTS_DIR = WORK_DIR / "staged_ckpts"
SEED = 20261213

if not BUNDLE_ZIP.is_file():
    raise FileNotFoundError(f"Bundle zip not found on Google Drive: {{BUNDLE_ZIP}}")

WORK_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_DIR.mkdir(parents=True, exist_ok=True)
STAGED_CKPTS_DIR.mkdir(parents=True, exist_ok=True)

t0 = time.perf_counter()
shutil.copy2(BUNDLE_ZIP, LOCAL_ZIP)
verify_zip_before_extract(LOCAL_ZIP)

if LOCAL_BUNDLE.exists():
    shutil.rmtree(LOCAL_BUNDLE)
LOCAL_BUNDLE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(LOCAL_ZIP, mode="r") as zf:
    zf.extractall(LOCAL_BUNDLE)

verify_report = verify_extracted_bundle(LOCAL_BUNDLE)
print(
    f"Bundle verified & extracted in {{time.perf_counter() - t0:.1f}}s | "
    f"files={{verify_report['file_count']}}"
)

V5_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v5"
V4_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v4"
DATA_DIR = V4_CODE_ROOT / "data_clean"
CANARY_PATH = DATA_DIR / "canary_9_cases.json"
BLIND_47_PATH = DATA_DIR / "room_blind_test_47.jsonl"
DATA_MANIFEST_PATH = DATA_DIR / "data_manifest.json"
FABLE_WEIGHTS = LOCAL_BUNDLE / "external" / "fabledan_weights.npz"
CFPI_SCRIPT = V5_CODE_ROOT / "DanKS_v5" / "rl" / "train_counterfactual_pi_m4.py"

for p_str in (str(LOCAL_BUNDLE), str(V4_CODE_ROOT), str(V5_CODE_ROOT)):
    if p_str in sys.path:
        sys.path.remove(p_str)
    sys.path.insert(0, p_str)

import DanKS_v5
from DanKS_v5.core.schema import SCHEMA_SHA256, SCHEMA_VERSION
from DanKS_v5.model.v46_adapter import V46ZeroCopyPolicyAdapter

assert SCHEMA_VERSION == EXPECTED_SCHEMA_VERSION, (SCHEMA_VERSION, EXPECTED_SCHEMA_VERSION)
assert SCHEMA_SHA256 == EXPECTED_SCHEMA_SHA256, (SCHEMA_SHA256, EXPECTED_SCHEMA_SHA256)
assert V46ZeroCopyPolicyAdapter is not None

print(f"SCHEMA_VERSION : {{SCHEMA_VERSION}}")
print(f"SCHEMA_SHA256  : {{SCHEMA_SHA256}}")
print(f"Drive Dir      = {{DRIVE_DIR}}")
print(f"Work Dir (SSD) = {{WORK_DIR}}")
print(
    f"GPU Profile    : {{GPU_PROFILE}} | states_per_iter={{STATES_PER_ITER}} | "
    f"grad_accum={{GRAD_ACCUM}} | max_micro_tokens={{MAX_MICRO_TOKENS}}"
)

# 1. Auto-locate frozen Phase 2 v5_bc_deploy.pt (frozen orig anchor & fallback base)
DRIVE_BC_DEPLOY = PHASE2_EXPORTS_DIR / "v5_bc_deploy.pt"
LOCAL_BC_DEPLOY = None
if DRIVE_BC_DEPLOY.is_file() and DRIVE_BC_DEPLOY.stat().st_size > 0:
    LOCAL_BC_DEPLOY = STAGED_CKPTS_DIR / "v5_bc_deploy.pt"
    shutil.copy2(DRIVE_BC_DEPLOY, LOCAL_BC_DEPLOY)
    print(f"  [STAGED]   v5_bc_deploy  -> {{LOCAL_BC_DEPLOY}} ({{LOCAL_BC_DEPLOY.stat().st_size / (1024**2):.2f}} MB)")
else:
    print(f"  [OPTIONAL] v5_bc_deploy.pt not found at {{DRIVE_BC_DEPLOY}}")

# 2. Auto-locate Stage 2A handoff_to_cfpi_deploy.pt (fallback best_deploy.pt, fallback v5_bc_deploy.pt)
BASE_CANDIDATES = (
    STAGE2A_DRIVE_DIR / "handoff_to_cfpi_deploy.pt",
    STAGE2A_DRIVE_DIR / "best_deploy.pt",
    DRIVE_BC_DEPLOY,
)
DRIVE_BASE_CKPT = None
for cand in BASE_CANDIDATES:
    if cand.is_file() and cand.stat().st_size > 0:
        DRIVE_BASE_CKPT = cand
        break

if DRIVE_BASE_CKPT is None:
    searched = ", ".join(str(c) for c in BASE_CANDIDATES)
    raise FileNotFoundError(f"No starting v5.0 deploy checkpoint found! Checked: {{searched}}")

LOCAL_BASE_CKPT = STAGED_CKPTS_DIR / "stage2b_base_deploy.pt"
shutil.copy2(DRIVE_BASE_CKPT, LOCAL_BASE_CKPT)
print(
    f"  [REQUIRED] base_ckpt     -> {{LOCAL_BASE_CKPT}} "
    f"(from {{DRIVE_BASE_CKPT}}, {{LOCAL_BASE_CKPT.stat().st_size / (1024**2):.2f}} MB)"
)

# 3. Auto-locate Phase 2 HCO-winner & HCO-room-avg deploy checkpoints
DRIVE_HCO_WINNER = PHASE2_EXPORTS_DIR / "v5_hco_winner_deploy.pt"
LOCAL_HCO_WINNER = None
if DRIVE_HCO_WINNER.is_file() and DRIVE_HCO_WINNER.stat().st_size > 0:
    LOCAL_HCO_WINNER = STAGED_CKPTS_DIR / "v5_hco_winner_deploy.pt"
    shutil.copy2(DRIVE_HCO_WINNER, LOCAL_HCO_WINNER)
    print(f"  [STAGED]   v5_hco_winner -> {{LOCAL_HCO_WINNER}} ({{LOCAL_HCO_WINNER.stat().st_size / (1024**2):.2f}} MB)")
else:
    print(f"  [OPTIONAL] v5_hco_winner_deploy.pt not found at {{DRIVE_HCO_WINNER}}")

DRIVE_HCO_AVG = PHASE2_EXPORTS_DIR / "v5_hco_room_avg_deploy.pt"
LOCAL_HCO_AVG = None
if DRIVE_HCO_AVG.is_file() and DRIVE_HCO_AVG.stat().st_size > 0:
    LOCAL_HCO_AVG = STAGED_CKPTS_DIR / "v5_hco_room_avg_deploy.pt"
    shutil.copy2(DRIVE_HCO_AVG, LOCAL_HCO_AVG)
    print(f"  [STAGED]   v5_hco_avg    -> {{LOCAL_HCO_AVG}} ({{LOCAL_HCO_AVG.stat().st_size / (1024**2):.2f}} MB)")
else:
    print(f"  [OPTIONAL] v5_hco_room_avg_deploy.pt not found at {{DRIVE_HCO_AVG}}")

# 4. Auto-locate v4.6-r2 iter03 checkpoint (primary v4 Drive path, then v5 refs fallback)
V46_CANDIDATES = (
    Path("/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt"),
    Path("/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt"),
)
DRIVE_V46_CHAMP = None
for cand in V46_CANDIDATES:
    if cand.is_file() and cand.stat().st_size > 0:
        DRIVE_V46_CHAMP = cand
        break

LOCAL_V46_CHAMP = None
if DRIVE_V46_CHAMP is not None:
    LOCAL_V46_CHAMP = STAGED_CKPTS_DIR / "v46_r2_iter03_best_cand.pt"
    shutil.copy2(DRIVE_V46_CHAMP, LOCAL_V46_CHAMP)
    print(
        f"  [STAGED]   v46_champ     -> {{LOCAL_V46_CHAMP}} "
        f"(from {{DRIVE_V46_CHAMP}}, {{LOCAL_V46_CHAMP.stat().st_size / (1024**2):.2f}} MB)"
    )
else:
    print(
        "  [WARNING]  v4.6-r2 iter03 checkpoint not found at either "
        "/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt or "
        "/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt; "
        "G2 v4.6 H2H benchmark will be skipped."
    )

for lbl, path_obj in (
    ("CANARY_PATH", CANARY_PATH),
    ("BLIND_47_PATH", BLIND_47_PATH),
    ("DATA_MANIFEST_PATH", DATA_MANIFEST_PATH),
    ("FABLE_WEIGHTS", FABLE_WEIGHTS),
):
    assert path_obj.is_file(), f"Missing required bundle fixture {{lbl}}: {{path_obj}}"
print("All Stage 2B fixtures & staged checkpoints verified OK.")
'''

    cell2_code = _make_native_build_cell_v50()

    cell3_code = f'''
# Cell 3: Stream live stdout running DanKS v5.0 Stage 2B M=4 Multi-World Unbiased CF-PI (--resume)
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
{_make_stream_subprocess_snippet()}

SUBPROC_ENV = os.environ.copy()
SUBPROC_ENV["OMP_NUM_THREADS"] = "1"
SUBPROC_ENV["MKL_NUM_THREADS"] = "1"
SUBPROC_ENV["OPENBLAS_NUM_THREADS"] = "1"
SUBPROC_ENV["NUMEXPR_NUM_THREADS"] = "1"
SUBPROC_ENV["PYTHONUNBUFFERED"] = "1"
SUBPROC_ENV["PYTHONPATH"] = os.pathsep.join(
    [str(V5_CODE_ROOT), str(V4_CODE_ROOT), str(LOCAL_BUNDLE)]
)
SUBPROC_ENV["DANKS_V5_NATIVE_DIR"] = os.environ.get(
    "DANKS_V5_NATIVE_DIR", "/content/danks_v50_bundle/build/native_v5"
)

cfpi_cmd = [
    sys.executable,
    "-u",
    str(CFPI_SCRIPT),
    "--base-ckpt",
    str(LOCAL_BASE_CKPT),
    "--work-dir",
    "/content/danks_v50_work/cf_pi_m1_mse_v50_r3",
    "--drive-dir",
    "/content/drive/MyDrive/danks_v50/cf_pi_m1_mse_v50_r3",
    "--fabledan-weights",
    str(FABLE_WEIGHTS),
    "--canary-path",
    str(CANARY_PATH),
    "--blind-path",
    str(BLIND_47_PATH),
    "--manifest-path",
    str(DATA_MANIFEST_PATH),
    "--num-worlds",
    "1",
    "--loss-mode",
    "mse",
    "--states-per-iter",
    str(STATES_PER_ITER),
    "--num-iters",
    "6",
    "--tau",
    "0.3333",
    "--lr",
    "2.5e-5",
    "--epochs",
    "1",
    "--belief-coef",
    "0.25",
    "--min-fable-wr",
    "0.68",
    "--grad-accum",
    str(GRAD_ACCUM),
    "--max-micro-tokens",
    str(MAX_MICRO_TOKENS),
    "--amp-dtype",
    "auto",
    "--device",
    "auto",
    "--seed",
    "20261213",
    "--resume",
]

if LOCAL_V46_CHAMP is not None:
    cfpi_cmd.extend(["--v46-champ-ckpt", str(LOCAL_V46_CHAMP)])
if LOCAL_HCO_WINNER is not None:
    cfpi_cmd.extend(["--v5-hco-winner-ckpt", str(LOCAL_HCO_WINNER)])
if LOCAL_HCO_AVG is not None:
    cfpi_cmd.extend(["--v5-hco-avg-ckpt", str(LOCAL_HCO_AVG)])

t_start = time.perf_counter()
print("=== Launching DanKS v5.0 Stage 2B M=4 Multi-World Unbiased CF-PI ===", flush=True)
run_streaming_subprocess(cfpi_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
print(
    f"=== DanKS v5.0 Stage 2B M=4 CF-PI Finished in {{(time.perf_counter() - t_start) / 60.0:.1f}} min ===",
    flush=True,
)
'''

    cell4_code = '''
# Cell 4: Display cf_pi_metrics.jsonl & final_summary.json 7-Gate Summary
import json
from pathlib import Path

metrics_file = WORK_DIR / "cf_pi_metrics.jsonl"
if not metrics_file.is_file():
    metrics_file = DRIVE_DIR / "cf_pi_metrics.jsonl"

if not metrics_file.is_file():
    print(f"cf_pi_metrics.jsonl not found yet under {WORK_DIR} or {DRIVE_DIR}.")
else:
    rows = [json.loads(ln) for ln in metrics_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"=== DanKS v5.0 Stage 2B M=4 CF-PI Iteration Report ({len(rows)} iterations) ===")
    for r in rows:
        ev = r["chosen_eval"]
        cs = r.get("collect_stats") or {}
        h1 = ev["h2h_vs_prev"]
        v46 = ev.get("h2h_vs_v46")
        ho = ev["het_overall"]
        fb = ev.get("fable_2v2")
        b47 = ev["blind_47"]
        bc = ev.get("belief_calib") or {}
        cn = ev["canary"]
        tw = (ev.get("tactical_watch") or {}).get("checks") or {}
        status = f"PROMOTED(a={r['chosen_alpha']})" if r["promoted"] else f"REJECTED({r.get('archived_candidate')})"
        v46_s = f"G2_v46={v46['wr']*100:.1f}%({v46['bean_ev']:+.3f})" if v46 else "G2_v46=N/A"
        fb_s = f"G4_Fable={fb['wr']:.1f}%({fb['delta_prev']:+.2f})" if fb else "G4_Fable=N/A"
        print(
            f"Iter {r['iter']:02d} [{status}] M={r.get('num_worlds')} tau={r['tau_used']:.3f} "
            f"({r['iter_elapsed_s']:.0f}s) | "
            f"SNR: nzQ={cs.get('nonzero_q_pct')}% corr={cs.get('cross_world_corr')} agree={cs.get('top1_world_agree')}\\n"
            f"    G1_H2H={h1['wr']*100:.2f}%({h1['bean_ev']:+.3f},p={h1['p_gt_zero']*100:.1f}%) | "
            f"Het1v3={ho['wr']:.2f}%({ho['delta_prev']:+.3f},p={ho.get('p_gt_zero_prev', 0):.1f}%) | "
            f"{v46_s} | {fb_s}\\n"
            f"    G5_Blind47: NLL={b47.get('mc_nll')} gt64={b47.get('gt64_nll')} Top1={b47.get('mc_top1')}% "
            f"Canary={cn.get('passed')}/{cn.get('total')} | "
            f"G6_Belief: KL={bc.get('belief_kl')} AUC15={bc.get('belief_auc_15_mean')} | "
            f"G7_Checks={tw}\\n"
            f"    7-GATES={ev['gates']} | pareto_score={ev.get('pareto_score')}"
        )

summary_file = WORK_DIR / "final_summary.json"
if not summary_file.is_file():
    summary_file = DRIVE_DIR / "final_summary.json"

if summary_file.is_file():
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    print(f"\\n=== {summary_file.name} ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
else:
    print(f"final_summary.json not found yet under {WORK_DIR} or {DRIVE_DIR}.")

drive_best = DRIVE_DIR / "best_deploy.pt"
if drive_best.is_file() and drive_best.stat().st_size > 0:
    print(f"\\n[OK] Verified Drive best_deploy.pt: {drive_best} ({drive_best.stat().st_size / (1024**2):.2f} MB)")
else:
    print(f"\\n[INFO] Drive best_deploy.pt not yet present at {drive_best}.")
'''

    cells = [
        _md_cell("s2b-v50-title", title_md),
        _code_cell("s2b-v50-cell-1-gpu-drive-bundle-ckpts", cell1_code),
        _code_cell("s2b-v50-cell-2-build-native", cell2_code),
        _code_cell("s2b-v50-cell-3-run-cfpi-m4", cell3_code),
        _code_cell("s2b-v50-cell-4-summary-7gate", cell4_code),
    ]
    return _wrap_notebook(STAGE2B_NOTEBOOK_NAME, cells)


# ---------------------------------------------------------------------------
# Notebook 4: DanKS v5.0 Stage 2B Round 4 — Clean-Anchor Balanced-2v2 CF-PI
# ---------------------------------------------------------------------------


def build_stage2b_r4_clean_anchor_v50_notebook() -> dict[str, Any]:
    title_md = """# DanKS v5.0 (`danks_v5_schema_v3` | 20.55M) — Stage 2B Round 4: Clean-Anchor M=1 Linear MSE + Balanced-2v2 CF-PI

> **Architecture & Contract**: **100% pure zero-search neural network** (`DanKSv5Net`, `20.55M` deployable params, `danks_v5_schema_v3`). Round 4 applies all 4 locally verified fixes on top of the clean detoxed base (`v50_r4_clean_base.pt` = `80% r3_iter03_a075 + 20% v5_hco_room_avg`, verified `51.60% / +0.070` over 4,000 dual-seed unseen games vs `v4.6-r2 iter03`, `IG_EB=7.00%`, `Blind-47 NLL=0.9279`):
> 1. **Decoupled Clean KL Anchor**: `--anchor-ckpt v5_hco_room_avg_deploy.pt` (`--anchor-kl-beta 0.03`), permanently severing poisoned `handoff` early-bomb pull;
> 2. **Balanced 2v2 Room Mix**: `--room-profile balanced_2v2` (`50%` strong 2v2 incl. `33.3%` 2v2 vs `v4.6-r2 iter03` + `50%` 4-archetype 1v3);
> 3. **High-Precision Eval + Gentle Anneal**: `2,000g` H2H vs prev (`--eval-h2h-pairs 1000`), `1,000g` H2H vs `v4.6` (`--eval-v46-pairs 500`), `--tau 0.50 [eta=2.0]`, `--tau-backoff 0.85`, Channel-C dual progress (`--min-dual-h2h-ev 0.015 --min-dual-het-ev 0.010`);
> 4. **Absolute Early-Bomb Ceiling**: `--max-abs-early-bomb-pct 7.35` + auto-stop at `consecutive_rejects=2`.
>
> **ZERO search, ZERO NewRet, ZERO heuristic pruning.**

### Quickstart (Google Colab NVIDIA L4 24 GB)
1. Prerequisites on Drive:
   - `/content/drive/MyDrive/danks_v50/danks_v50_colab_l4_bundle.zip`
   - Clean base `/content/drive/MyDrive/danks_v50/cf_pi_m1_mse_v50_r4/init_base/v50_r4_clean_base.pt`
   - Phase 2 `/content/drive/MyDrive/danks_v50/phase2_v50/exports/v5_hco_room_avg_deploy.pt` (decoupled clean KL anchor) & `v5_hco_winner_deploy.pt`
   - `v4.6-r2 iter03` sparring checkpoint (`/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt` or fallback `/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt`)
2. Select **Runtime -> Change runtime type -> `L4 GPU`**, then click **Run All**.
3. **Google Drive Output Directory**: `/content/drive/MyDrive/danks_v50/cf_pi_m1_mse_v50_r4` (max 5 iters, ~40 min/iter on L4, auto-stops after 2 consecutive rejects).
"""

    cell1_code = f'''
# Cell 1: Verify GPU + Mount Drive + Verify & Extract Bundle + Stage Round 4 Clean Base, Clean Anchor & Refs
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
import torch
{_make_verify_bundle_helper_snippet()}

BANNER = "DanKS v5.0 (danks_v5_schema_v3 | 20.55M) — Stage 2B Round 4: Clean-Anchor M=1 Linear MSE + Balanced-2v2 CF-PI"
print("=" * len(BANNER))
print(BANNER)
print("=" * len(BANNER))

if not torch.cuda.is_available():
    raise RuntimeError(
        "No CUDA GPU detected! Go to Runtime -> Change runtime type -> NVIDIA L4 GPU."
    )

props = torch.cuda.get_device_properties(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = props.total_memory / (1024.0 ** 3)
print(f"Python  : {{sys.version.split()[0]}} | PyTorch: {{torch.__version__}}")
print(f"GPU     : {{props.name}} (sm_{{cap[0]}}{{cap[1]}}) | VRAM: {{vram_gb:.2f}} GB")

if vram_gb >= 18.0:
    GRAD_ACCUM = 1
    MAX_MICRO_TOKENS = 32768
    STATES_PER_ITER = 30000
    GPU_PROFILE = "L4/HighVRAM (>=18GB)"
elif vram_gb >= 12.0:
    GRAD_ACCUM = 2
    MAX_MICRO_TOKENS = 16384
    STATES_PER_ITER = 25000
    GPU_PROFILE = "T4/MidVRAM (12-18GB)"
else:
    GRAD_ACCUM = 4
    MAX_MICRO_TOKENS = 8192
    STATES_PER_ITER = 4000
    GPU_PROFILE = "Local/LowVRAM (<12GB)"

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

try:
    from google.colab import drive  # type: ignore[import-not-found]
except ImportError as exc:
    raise RuntimeError("google.colab.drive is unavailable; open this notebook in Google Colab.") from exc

drive.mount("/content/drive", force_remount=False)

DRIVE_ROOT = Path("/content/drive/MyDrive/danks_v50")
BUNDLE_ZIP = DRIVE_ROOT / "danks_v50_colab_l4_bundle.zip"
LOCAL_ZIP = Path("/content/danks_v50_colab_l4_bundle.zip")
LOCAL_BUNDLE = Path("/content/danks_v50_bundle")
WORK_DIR = Path("/content/danks_v50_work/cf_pi_m1_mse_v50_r4")
DRIVE_DIR = Path("/content/drive/MyDrive/danks_v50/cf_pi_m1_mse_v50_r4")
PHASE2_EXPORTS_DIR = DRIVE_ROOT / "phase2_v50" / "exports"
STAGED_CKPTS_DIR = WORK_DIR / "staged_ckpts"
SEED = 20261215

if not BUNDLE_ZIP.is_file():
    raise FileNotFoundError(f"Bundle zip not found on Google Drive: {{BUNDLE_ZIP}}")

WORK_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_DIR.mkdir(parents=True, exist_ok=True)
STAGED_CKPTS_DIR.mkdir(parents=True, exist_ok=True)

t0 = time.perf_counter()
shutil.copy2(BUNDLE_ZIP, LOCAL_ZIP)
verify_zip_before_extract(LOCAL_ZIP)

if LOCAL_BUNDLE.exists():
    shutil.rmtree(LOCAL_BUNDLE)
LOCAL_BUNDLE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(LOCAL_ZIP, mode="r") as zf:
    zf.extractall(LOCAL_BUNDLE)

verify_report = verify_extracted_bundle(LOCAL_BUNDLE)
print(
    f"Bundle verified & extracted in {{time.perf_counter() - t0:.1f}}s | "
    f"files={{verify_report['file_count']}}"
)

V5_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v5"
V4_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v4"
DATA_DIR = V4_CODE_ROOT / "data_clean"
CANARY_PATH = DATA_DIR / "canary_9_cases.json"
BLIND_47_PATH = DATA_DIR / "room_blind_test_47.jsonl"
DATA_MANIFEST_PATH = DATA_DIR / "data_manifest.json"
FABLE_WEIGHTS = LOCAL_BUNDLE / "external" / "fabledan_weights.npz"
CFPI_SCRIPT = V5_CODE_ROOT / "DanKS_v5" / "rl" / "train_counterfactual_pi_m4.py"

for p_str in (str(LOCAL_BUNDLE), str(V4_CODE_ROOT), str(V5_CODE_ROOT)):
    if p_str in sys.path:
        sys.path.remove(p_str)
    sys.path.insert(0, p_str)

import DanKS_v5
from DanKS_v5.core.schema import SCHEMA_SHA256, SCHEMA_VERSION
from DanKS_v5.model.v46_adapter import V46ZeroCopyPolicyAdapter

assert SCHEMA_VERSION == EXPECTED_SCHEMA_VERSION, (SCHEMA_VERSION, EXPECTED_SCHEMA_VERSION)
assert SCHEMA_SHA256 == EXPECTED_SCHEMA_SHA256, (SCHEMA_SHA256, EXPECTED_SCHEMA_SHA256)
assert V46ZeroCopyPolicyAdapter is not None

print(f"SCHEMA_VERSION : {{SCHEMA_VERSION}}")
print(f"SCHEMA_SHA256  : {{SCHEMA_SHA256}}")
print(f"Drive Dir      = {{DRIVE_DIR}}")
print(f"Work Dir (SSD) = {{WORK_DIR}}")
print(
    f"GPU Profile    : {{GPU_PROFILE}} | states_per_iter={{STATES_PER_ITER}} | "
    f"grad_accum={{GRAD_ACCUM}} | max_micro_tokens={{MAX_MICRO_TOKENS}}"
)

# 1. REQUIRED clean Round 4 starting checkpoint (detox_avg20) — fail loudly if missing
DRIVE_R4_BASE = DRIVE_DIR / "init_base" / "v50_r4_clean_base.pt"
if not (DRIVE_R4_BASE.is_file() and DRIVE_R4_BASE.stat().st_size > 0):
    raise FileNotFoundError(
        f"Missing required Round 4 clean base checkpoint: {{DRIVE_R4_BASE}}"
    )
LOCAL_BASE_CKPT = STAGED_CKPTS_DIR / "v50_r4_clean_base.pt"
shutil.copy2(DRIVE_R4_BASE, LOCAL_BASE_CKPT)
print(
    f"  [REQUIRED] base_ckpt     -> {{LOCAL_BASE_CKPT}} "
    f"({{LOCAL_BASE_CKPT.stat().st_size / (1024**2):.2f}} MB)"
)

# 2. REQUIRED clean decoupled KL anchor (v5_hco_room_avg_deploy.pt)
DRIVE_HCO_AVG = PHASE2_EXPORTS_DIR / "v5_hco_room_avg_deploy.pt"
if not (DRIVE_HCO_AVG.is_file() and DRIVE_HCO_AVG.stat().st_size > 0):
    raise FileNotFoundError(
        f"Missing required clean KL anchor checkpoint: {{DRIVE_HCO_AVG}}"
    )
LOCAL_HCO_AVG = STAGED_CKPTS_DIR / "v5_hco_room_avg_deploy.pt"
shutil.copy2(DRIVE_HCO_AVG, LOCAL_HCO_AVG)
print(
    f"  [REQUIRED] kl_anchor     -> {{LOCAL_HCO_AVG}} "
    f"({{LOCAL_HCO_AVG.stat().st_size / (1024**2):.2f}} MB)"
)

# 3. Phase 2 HCO-winner deploy checkpoint
DRIVE_HCO_WINNER = PHASE2_EXPORTS_DIR / "v5_hco_winner_deploy.pt"
LOCAL_HCO_WINNER = None
if DRIVE_HCO_WINNER.is_file() and DRIVE_HCO_WINNER.stat().st_size > 0:
    LOCAL_HCO_WINNER = STAGED_CKPTS_DIR / "v5_hco_winner_deploy.pt"
    shutil.copy2(DRIVE_HCO_WINNER, LOCAL_HCO_WINNER)
    print(f"  [STAGED]   v5_hco_winner -> {{LOCAL_HCO_WINNER}} ({{LOCAL_HCO_WINNER.stat().st_size / (1024**2):.2f}} MB)")
else:
    print(f"  [OPTIONAL] v5_hco_winner_deploy.pt not found at {{DRIVE_HCO_WINNER}}")

# 4. v4.6-r2 iter03 checkpoint (primary v4 Drive path, then v5 refs fallback)
V46_CANDIDATES = (
    Path("/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt"),
    Path("/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt"),
)
DRIVE_V46_CHAMP = None
for cand in V46_CANDIDATES:
    if cand.is_file() and cand.stat().st_size > 0:
        DRIVE_V46_CHAMP = cand
        break

if DRIVE_V46_CHAMP is None:
    raise FileNotFoundError(
        "Missing required v4.6-r2 iter03 sparring checkpoint at "
        "/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt or "
        "/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt"
    )
LOCAL_V46_CHAMP = STAGED_CKPTS_DIR / "v46_r2_iter03_best_cand.pt"
shutil.copy2(DRIVE_V46_CHAMP, LOCAL_V46_CHAMP)
print(
    f"  [REQUIRED] v46_champ     -> {{LOCAL_V46_CHAMP}} "
    f"(from {{DRIVE_V46_CHAMP}}, {{LOCAL_V46_CHAMP.stat().st_size / (1024**2):.2f}} MB)"
)

for lbl, path_obj in (
    ("CANARY_PATH", CANARY_PATH),
    ("BLIND_47_PATH", BLIND_47_PATH),
    ("DATA_MANIFEST_PATH", DATA_MANIFEST_PATH),
    ("FABLE_WEIGHTS", FABLE_WEIGHTS),
):
    assert path_obj.is_file(), f"Missing required bundle fixture {{lbl}}: {{path_obj}}"
print("All Stage 2B Round 4 fixtures & clean checkpoints verified OK.")
'''

    cell2_code = _make_native_build_cell_v50()

    cell3_code = f'''
# Cell 3: Stream live stdout running DanKS v5.0 Stage 2B Round 4 Clean-Anchor Balanced-2v2 CF-PI (--resume)
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
{_make_stream_subprocess_snippet()}

SUBPROC_ENV = os.environ.copy()
SUBPROC_ENV["OMP_NUM_THREADS"] = "1"
SUBPROC_ENV["MKL_NUM_THREADS"] = "1"
SUBPROC_ENV["OPENBLAS_NUM_THREADS"] = "1"
SUBPROC_ENV["NUMEXPR_NUM_THREADS"] = "1"
SUBPROC_ENV["PYTHONUNBUFFERED"] = "1"
SUBPROC_ENV["PYTHONPATH"] = os.pathsep.join(
    [str(V5_CODE_ROOT), str(V4_CODE_ROOT), str(LOCAL_BUNDLE)]
)
SUBPROC_ENV["DANKS_V5_NATIVE_DIR"] = os.environ.get(
    "DANKS_V5_NATIVE_DIR", "/content/danks_v50_bundle/build/native_v5"
)

cfpi_cmd = [
    sys.executable,
    "-u",
    str(CFPI_SCRIPT),
    "--base-ckpt",
    str(LOCAL_BASE_CKPT),
    "--anchor-ckpt",
    str(LOCAL_HCO_AVG),
    "--work-dir",
    "/content/danks_v50_work/cf_pi_m1_mse_v50_r4",
    "--drive-dir",
    "/content/drive/MyDrive/danks_v50/cf_pi_m1_mse_v50_r4",
    "--v46-champ-ckpt",
    str(LOCAL_V46_CHAMP),
    "--v5-hco-avg-ckpt",
    str(LOCAL_HCO_AVG),
    "--fabledan-weights",
    str(FABLE_WEIGHTS),
    "--canary-path",
    str(CANARY_PATH),
    "--blind-path",
    str(BLIND_47_PATH),
    "--manifest-path",
    str(DATA_MANIFEST_PATH),
    "--num-worlds",
    "1",
    "--loss-mode",
    "mse",
    "--room-profile",
    "balanced_2v2",
    "--states-per-iter",
    str(STATES_PER_ITER),
    "--num-iters",
    "5",
    "--tau",
    "0.50",
    "--tau-backoff",
    "0.85",
    "--anchor-kl-beta",
    "0.03",
    "--lr",
    "2.5e-5",
    "--epochs",
    "1",
    "--belief-coef",
    "0.25",
    "--eval-h2h-pairs",
    "1000",
    "--eval-v46-pairs",
    "500",
    "--min-dual-h2h-ev",
    "0.015",
    "--min-dual-het-ev",
    "0.010",
    "--min-dual-h2h-p",
    "0.70",
    "--min-dual-het-p",
    "0.70",
    "--max-abs-early-bomb-pct",
    "7.35",
    "--min-fable-wr",
    "0.68",
    "--max-consecutive-rejects",
    "2",
    "--grad-accum",
    str(GRAD_ACCUM),
    "--max-micro-tokens",
    str(MAX_MICRO_TOKENS),
    "--amp-dtype",
    "auto",
    "--device",
    "auto",
    "--seed",
    "20261215",
    "--resume",
]

if LOCAL_HCO_WINNER is not None:
    cfpi_cmd.extend(["--v5-hco-winner-ckpt", str(LOCAL_HCO_WINNER)])

t_start = time.perf_counter()
print("=== Launching DanKS v5.0 Stage 2B Round 4 Clean-Anchor Balanced-2v2 CF-PI ===", flush=True)
run_streaming_subprocess(cfpi_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
print(
    f"=== DanKS v5.0 Stage 2B Round 4 CF-PI Finished in {{(time.perf_counter() - t_start) / 60.0:.1f}} min ===",
    flush=True,
)
'''

    cell4_code = '''
# Cell 4: Display Round 4 cf_pi_metrics.jsonl & final_summary.json 7-Gate Summary
import json
from pathlib import Path

metrics_file = WORK_DIR / "cf_pi_metrics.jsonl"
if not metrics_file.is_file():
    metrics_file = DRIVE_DIR / "cf_pi_metrics.jsonl"

if not metrics_file.is_file():
    print(f"cf_pi_metrics.jsonl not found yet under {WORK_DIR} or {DRIVE_DIR}.")
else:
    rows = [json.loads(ln) for ln in metrics_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"=== DanKS v5.0 Stage 2B Round 4 Iteration Report ({len(rows)} iterations) ===")
    for r in rows:
        ev = r["chosen_eval"]
        cs = r.get("collect_stats") or {}
        h1 = ev["h2h_vs_prev"]
        v46 = ev.get("h2h_vs_v46")
        ho = ev["het_overall"]
        fb = ev.get("fable_2v2")
        b47 = ev["blind_47"]
        bc = ev.get("belief_calib") or {}
        cn = ev["canary"]
        tw = (ev.get("tactical_watch") or {}).get("checks") or {}
        status = f"PROMOTED(a={r['chosen_alpha']})" if r["promoted"] else f"REJECTED({r.get('archived_candidate')})"
        v46_s = f"v46={v46['wr']*100:.1f}%({v46['bean_ev']:+.3f})" if v46 else "v46=N/A"
        fb_s = f"fable={fb['wr']:.1f}%({fb['bean_ev']:+.2f})" if fb else "fable=N/A"
        print(
            f"  iter={r['iter']:02d} {status:28s} | tau={r['tau_used']:.4f} | "
            f"H2H={h1['wr']*100:.1f}%({h1['bean_ev']:+.3f},p={h1['p_gt_zero']*100:.0f}%) | "
            f"{v46_s} | Het={ho['wr']:.1f}%({ho['delta_prev']:+.3f}) | {fb_s} | "
            f"NLL={b47['mc_nll']} gt64={b47['gt64_nll']} EB={ev['in_game_telem']['eb_rate']}% | "
            f"bKL={bc.get('belief_kl')} bAUC15={bc.get('belief_auc_15_mean')} | "
            f"canary={cn['passed']}/{cn['total']} | G7={tw} | ALL_PASS={ev['gates']['ALL_PASS']}"
        )

summary_file = WORK_DIR / "final_summary.json"
if not summary_file.is_file():
    summary_file = DRIVE_DIR / "final_summary.json"

if summary_file.is_file():
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    print(f"\\n=== {summary_file.name} ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
else:
    print(f"final_summary.json not found yet under {WORK_DIR} or {DRIVE_DIR}.")

drive_best = DRIVE_DIR / "best_deploy.pt"
if drive_best.is_file() and drive_best.stat().st_size > 0:
    print(f"\\n[OK] Verified Drive best_deploy.pt: {drive_best} ({drive_best.stat().st_size / (1024**2):.2f} MB)")
else:
    print(f"\\n[INFO] Drive best_deploy.pt not yet present at {drive_best}.")
'''

    cells = [
        _md_cell("s2b-r4-v50-title", title_md),
        _code_cell("s2b-r4-v50-cell-1-gpu-drive-bundle-ckpts", cell1_code),
        _code_cell("s2b-r4-v50-cell-2-build-native", cell2_code),
        _code_cell("s2b-r4-v50-cell-3-run-cfpi-r4", cell3_code),
        _code_cell("s2b-r4-v50-cell-4-summary-7gate", cell4_code),
    ]
    return _wrap_notebook(STAGE2B_R4_NOTEBOOK_NAME, cells)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def build_all_notebooks() -> dict[str, dict[str, Any]]:
    """Build and return all 4 DanKS v5.0 Colab L4 notebook JSON payloads."""
    return {
        PHASE2_NOTEBOOK_NAME: build_phase2_v50_notebook(),
        STAGE2A_NOTEBOOK_NAME: build_stage2a_ppo_v50_notebook(),
        STAGE2B_NOTEBOOK_NAME: build_stage2b_cfpi_m4_v50_notebook(),
        STAGE2B_R4_NOTEBOOK_NAME: build_stage2b_r4_clean_anchor_v50_notebook(),
    }


def generate_all_notebooks(
    out_dirs: tuple[Path | str, ...] | list[Path | str] | None = None,
) -> dict[str, list[Path]]:
    """Atomically write all 3 notebooks to both ``versions/v5/colab/`` and ``runs/colab_v50_l4/``."""
    target_dirs = (
        [Path(d).resolve() for d in out_dirs]
        if out_dirs is not None
        else [COLAB_DIR.resolve(), DEFAULT_RUNS_OUT_DIR.resolve()]
    )
    notebooks = build_all_notebooks()
    written: dict[str, list[Path]] = {name: [] for name in notebooks}
    for name, payload in notebooks.items():
        for dst_dir in target_dirs:
            out_path = dst_dir / name
            _atomic_write_json(out_path, payload)
            written[name].append(out_path)
    return written


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Generate all 3 DanKS v5.0 (danks_v5_schema_v3) Colab L4 notebooks."
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        action="append",
        default=None,
        help=(
            "Optional output directory (repeatable). Defaults to writing to BOTH "
            "versions/v5/colab/ and runs/colab_v50_l4/."
        ),
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    written = generate_all_notebooks(out_dirs=args.out_dir)
    for name, paths in written.items():
        for p in paths:
            print(f"Generated {name}: {p} ({p.stat().st_size:,} bytes)")
    return 0


__all__ = [
    "ALL_NOTEBOOK_NAMES",
    "COLAB_DIR",
    "DEFAULT_RUNS_OUT_DIR",
    "PHASE2_NOTEBOOK_NAME",
    "STAGE2A_NOTEBOOK_NAME",
    "STAGE2B_NOTEBOOK_NAME",
    "STAGE2B_R4_NOTEBOOK_NAME",
    "build_all_notebooks",
    "build_arg_parser",
    "build_phase2_v50_notebook",
    "build_stage2a_ppo_v50_notebook",
    "build_stage2b_cfpi_m4_v50_notebook",
    "build_stage2b_r4_clean_anchor_v50_notebook",
    "generate_all_notebooks",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
