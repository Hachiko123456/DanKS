"""Deterministic generator for DanKS v4 Colab NVIDIA L4 One-Click Notebooks.

Generates valid nbformat 4.5 notebooks with 100% pure Python in every code cell
(zero IPython ``%`` or ``!`` shell magics; every cell passes ``ast.parse(..., feature_version=(3, 10))``):
  - ``DanKS_v4_Phase2_HCO_BC_L4.ipynb``
  - ``DanKS_v4_Phase25_3_RL_L4.ipynb``
"""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
from typing import Any

try:
    from .build_colab_l4_bundle import (
        BLIND_47_REL_PATH,
        BUNDLE_SCHEMA,
        FORBIDDEN_ENTRY_PATTERNS,
        LOCKED_BLIND_47_SHA256,
        MANIFEST_FILENAME,
        PHASE0_DATA_FILES,
        REQUIRED_CORE_PATHS,
        SCHEMA_VERSION,
    )
except ImportError:
    from build_colab_l4_bundle import (  # type: ignore[import-not-found,no-redef]
        BLIND_47_REL_PATH,
        BUNDLE_SCHEMA,
        FORBIDDEN_ENTRY_PATTERNS,
        LOCKED_BLIND_47_SHA256,
        MANIFEST_FILENAME,
        PHASE0_DATA_FILES,
        REQUIRED_CORE_PATHS,
        SCHEMA_VERSION,
    )

COLAB_DIR: Path = Path(__file__).resolve().parent
PHASE2_NOTEBOOK_NAME: str = "DanKS_v4_Phase2_HCO_BC_L4.ipynb"
RL_NOTEBOOK_NAME: str = "DanKS_v4_Phase25_3_RL_L4.ipynb"
CF_PI_NOTEBOOK_NAME: str = "DanKS_v46_Counterfactual_PI_L4.ipynb"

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
    # Compile-time safety check: guarantee 100% valid pure Python 3.10+ AST (no % / ! magics).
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
    """Pure-Python self-contained zip & extracted-bundle verifier embedded in both notebooks."""
    req_tuple_repr = repr(tuple(sorted(set(_REQUIRED_CORE_PATHS))))
    forb_tuple_repr = repr(tuple(FORBIDDEN_ENTRY_PATTERNS))
    return f'''
EXPECTED_BUNDLE_SCHEMA = {BUNDLE_SCHEMA!r}
EXPECTED_SCHEMA_VERSION = {SCHEMA_VERSION!r}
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
        print("\\n[Colab] KeyboardInterrupt caught — forwarding SIGINT for clean atomic save...", flush=True)
        try:
            proc.send_signal(signal.SIGINT)
            rc = proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            print("[Colab] Subprocess did not exit in 45s — terminating...", flush=True)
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


def _make_native_build_cell_snippet(cell_label: str) -> str:
    """Pure-Python C++20 native extension auto-build & Google Drive binary cache cell."""
    return f"""
# {cell_label}: C++20 原生扩展自动编译与 Google Drive 二进制缓存（首次约 8-12 秒，缓存命中 < 0.5 秒）
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

BUNDLE_DIR = LOCAL_BUNDLE
NATIVE_CACHE_DIR = DRIVE_ROOT / "native_cache"
NATIVE_OUT_DIR = Path("/content/danks_v4_work/native_v4")

if importlib.util.find_spec("pybind11") is None:
    print("Installing pybind11 for C++20 native extension build...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "pybind11"],
        check=True,
    )

NATIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
NATIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)
native_build_env = os.environ.copy()
native_build_env["PYTHONPATH"] = os.pathsep.join([str(V4_CODE_ROOT), str(BUNDLE_DIR)])

t_native0 = time.perf_counter()
native_build_cmd = [
    sys.executable,
    str(BUNDLE_DIR / "versions" / "v4" / "native" / "build_native.py"),
    "--out-dir",
    str(NATIVE_OUT_DIR),
    "--cache-dir",
    str(DRIVE_ROOT / "native_cache"),
    "--verify",
]
print("Building / restoring C++20 native extension:", " ".join(native_build_cmd), flush=True)
subprocess.run(native_build_cmd, cwd=str(BUNDLE_DIR), env=native_build_env, check=True)

os.environ["DANKS_V4_NATIVE_DIR"] = str(NATIVE_OUT_DIR)
os.environ.pop("DANKS_V4_DISABLE_CPP", None)

from DanKS_v4.core import native_bridge

native_bridge.get_native_module(force_reload=True)
native_status_info = native_bridge.native_status()
assert native_status_info["available"] is True, (
    f"C++20 native extension unavailable after build: {{native_status_info}}"
)
print(
    f"Native C++20 extension ready in {{time.perf_counter() - t_native0:.1f}}s | "
    f"module={{native_status_info['module_path']}} | "
    f"schema_sha256={{str(native_status_info['schema_sha256'])[:16]}}..."
)
"""


# ---------------------------------------------------------------------------
# Notebook A: Phase 2 Supervised HCO + BC Warm-Start on Colab NVIDIA L4
# ---------------------------------------------------------------------------


def build_phase2_notebook() -> dict[str, Any]:
    title_md = """
# DanKS v4.5-Full (Schema v2) — Phase 2 监督训练（KSCB 预训练 + HCO-RoomAvg + HCO-Winner + BC-Init）Colab NVIDIA L4 一键运行本

> **架构与 Schema 概览**：**DanKS v4.5-Full (`danks_v4_schema_v2`, ~9M pure zero-search neural net)**，特征维度升级为 `STATE_DIM=582`、`HISTORY=[64, 38]`、`ACTION_DIM=128`（较 Schema v1 压缩 `271 → 128`，2.12× 精简）、`FULL_STATE_DIM=674`。Cell 3b 编译的 C++20 原生扩展内置 `extract_bc_game`，可在多核 CPU 上极速提取全部 ~15k 局 KSCB + Tencent 牌谱为紧凑 CSR 分片（~18–20 GB），并将全部产物原子同步至独立目录 `MyDrive/danks_v4/phase2_v45/`（与旧版 Schema v1 `MyDrive/danks_v4/phase2/` 完全物理隔离，绝不混写或覆盖）。

### 一键使用步骤（中文快速上手）
1. **上传代码与数据包到 Google Drive**：将本地构建并校验好的 Schema v2 `danks_v4_colab_l4_bundle.zip` 上传至：
   `/content/drive/MyDrive/danks_v4/danks_v4_colab_l4_bundle.zip`
2. **切换云端算力**：右上角 **更改运行时类型 → 硬件加速器选择 `L4 GPU`**（24 GB VRAM，原生支持 `bfloat16`），点击保存并连接。
3. **一键运行**：直接点击菜单栏 **代码执行程序 → 全部运行（Run All）**。
4. **断点续训保障**：Cell 5 默认开启 `--resume`，所有阶段模型与断点都会原子同步到 `/content/drive/MyDrive/danks_v4/phase2_v45/`。若 Colab 意外断连或同一运行时重新点击 **全部运行**，已完成的本地分片、阶段与 epoch 会自动续跑。

### 产物清单（同步至 Google Drive `MyDrive/danks_v4/phase2_v45/`，完全隔离旧版 `phase2/`）
- `exports/v4_kscb_pretrain.pt`（KSCB 全量随机初始化预训练主干，~9M 纯神经网络零搜索架构，零 v3 遗产）
- `exports/v4_hco_room_avg_deploy.pt`（Platt `T*` 校准烘焙后的野队友模型）
- `exports/v4_hco_winner_deploy.pt`（Platt `T*` 校准烘焙后的高胜率真人对手模型）
- `exports/v4_bc_init.pt`（含热启动 `BeliefHead` + 全新独立 `OracleCritic` 的完整 RL 热启动权重）
- `exports/v4_bc_deploy.pt`（精简部署版 BC 基线，用于 Phase 3 `phase3_l4_v45_500k` 对比评估）
- `phase2_scorecard.json`（`blind_47` + `blind_100` 双盲测 + 9 局实盘金丝雀完整成绩单）
"""

    cell1_code = """
# Cell 1: 挂载 Google Drive 与 DanKS v4.5-Full (Schema v2) 独立路径/超参配置
from pathlib import Path

try:
    from google.colab import drive  # type: ignore[import-not-found]
except ImportError as exc:
    raise RuntimeError(
        "当前不在 Google Colab 环境中（无法导入 google.colab.drive）。"
        "请在 Google Colab NVIDIA L4 运行时中打开并运行本 Notebook。"
    ) from exc

drive.mount("/content/drive", force_remount=False)

# 严格 Schema v2 (danks_v4_schema_v2) 目录隔离：绝不触碰或覆盖旧版 Schema v1 MyDrive/danks_v4/phase2/！
DRIVE_ROOT = Path("/content/drive/MyDrive/danks_v4")
BUNDLE_ZIP = DRIVE_ROOT / "danks_v4_colab_l4_bundle.zip"
LOCAL_BUNDLE = Path("/content/danks_v4_bundle")
WORK_DIR = Path("/content/danks_v4_work/phase2_v45")
DRIVE_PHASE2_DIR = DRIVE_ROOT / "phase2_v45"

RUN_ISOLATED_SMOKE = False
MAX_ACTION_TOKENS = 32768
MAX_STEPS_PER_BATCH = 512
AMP_DTYPE = "bfloat16"
SEED = 20261206

if not BUNDLE_ZIP.is_file():
    raise FileNotFoundError(
        f"未在 Google Drive 找到数据包: {BUNDLE_ZIP}\\n"
        "请先上传本地构建的 danks_v4_colab_l4_bundle.zip 到 MyDrive/danks_v4/ 后重试。"
    )

WORK_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_PHASE2_DIR.mkdir(parents=True, exist_ok=True)

print("Drive mounted OK.")
print(f"BUNDLE_ZIP       : {BUNDLE_ZIP} ({BUNDLE_ZIP.stat().st_size / (1024**2):.2f} MB)")
print(f"LOCAL_BUNDLE     : {LOCAL_BUNDLE}")
print(f"WORK_DIR (SSD)   : {WORK_DIR}")
print(f"DRIVE_PHASE2_DIR : {DRIVE_PHASE2_DIR}")
print(f"RUN_ISOLATED_SMOKE={RUN_ISOLATED_SMOKE} | AMP_DTYPE={AMP_DTYPE} | SEED={SEED}")
"""

    cell2_code = """
# Cell 2: 核验 NVIDIA L4 GPU、显存、bf16 支持、/content NVMe 磁盘空间（兼容同机 --resume）与线程环境变量
import os
import shutil
import sys
import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "未检测到 CUDA GPU！请点击右上角 更改运行时类型 -> 选择 NVIDIA L4 GPU -> 重新连接。"
    )

props = torch.cuda.get_device_properties(0)
gpu_name = props.name
vram_gb = props.total_memory / (1024.0 ** 3)
cap = torch.cuda.get_device_capability(0)
try:
    bf16_ok = bool(cap >= (8, 0) and torch.cuda.is_bf16_supported(including_emulation=False))
except TypeError:
    bf16_ok = bool(cap >= (8, 0) and torch.cuda.is_bf16_supported())

print(f"Python  : {sys.version.split()[0]} | PyTorch: {torch.__version__}")
print(f"GPU     : {gpu_name} (sm_{cap[0]}{cap[1]}) | VRAM: {vram_gb:.2f} GB | bf16_supported: {bf16_ok}")
if "L4" not in gpu_name.upper():
    print(f"[WARNING] 当前 GPU 为 {gpu_name}（推荐使用 NVIDIA L4 24GB 以获得最佳 bf16 吞吐）。")

if AMP_DTYPE in ("bfloat16", "bf16") and not bf16_ok:
    print(
        "[WARNING] 当前 GPU 不支持原生 bfloat16，自动降级为 AMP_DTYPE='float16'！"
        "强烈建议切换为 NVIDIA L4 / Ampere+ GPU。"
    )
    AMP_DTYPE = "float16"

content_usage = shutil.disk_usage("/content")
free_gb = content_usage.free / (1024.0 ** 3)
total_gb = content_usage.total / (1024.0 ** 3)
existing_work_gb = (
    sum(p.stat().st_size for p in WORK_DIR.rglob("*") if p.is_file()) / (1024.0 ** 3)
    if WORK_DIR.exists()
    else 0.0
)
EXPECTED_SHARD_DIRS = (
    "kscb_train_all",
    "kscb_val_all",
    "kscb_train_winner",
    "tencent_train_human",
    "tencent_val_human",
    "tencent_train_clean_winner",
    "tencent_val_clean_winner",
)
shards_complete = all(
    (WORK_DIR / "shards" / d / "shards_manifest.json").is_file()
    for d in EXPECTED_SHARD_DIRS
)

print(
    f"/content SSD: free={free_gb:.1f} GB / total={total_gb:.1f} GB | "
    f"existing_work={existing_work_gb:.1f} GB | shards_complete={shards_complete}"
)
if shards_complete:
    if free_gb < 5.0:
        raise RuntimeError(
            f"检测到 7 组 CSR 分片已就绪，但 /content 剩余空间仅 {free_gb:.1f} GB (< 5.0 GB)。"
            "请清理 /content 中的无关大文件后再续跑。"
        )
    print("All 7 Phase 2 CSR shards already exist locally -> resume disk requirement lowered to >= 5.0 GB.")
else:
    effective_gb = free_gb + existing_work_gb
    if effective_gb < 30.0:
        raise RuntimeError(
            f"/content 可用本地磁盘 free+existing={effective_gb:.1f} GB "
            f"(free={free_gb:.1f} GB, existing_work={existing_work_gb:.1f} GB)，"
            "DanKS v4.5-Full (Schema v2, ACTION_DIM=128) Phase 2 全量 KSCB CSR 分片约 18-20 GB，"
            "至少需要 >= 30.0 GB 安全空间。请清理 /content 或重置运行时释放磁盘空间。"
        )

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

EXTRACT_WORKERS = min(8, max(2, os.cpu_count() or 4))
print(
    f"CPU cores: {os.cpu_count()} | EXTRACT_WORKERS: {EXTRACT_WORKERS} | "
    f"AMP_DTYPE: {AMP_DTYPE} | OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']}"
)
"""

    cell3_code = f"""
# Cell 3: 复制 Bundle 到本地 NVMe SSD、解压前红线审计、全量 SHA-256 校验与纯净导入核验
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path
{_make_verify_bundle_helper_snippet()}

LOCAL_ZIP = Path("/content/danks_v4_colab_l4_bundle.zip")
t0 = time.perf_counter()
print(f"Copying {{BUNDLE_ZIP}} -> {{LOCAL_ZIP}} (avoiding Drive FUSE random reads)...")
shutil.copy2(BUNDLE_ZIP, LOCAL_ZIP)
copy_s = time.perf_counter() - t0

# 解压前先行审计整个 Zip（拦截 zip-slip、违禁文件、未登记文件或缺失 manifest）
verify_zip_before_extract(LOCAL_ZIP)

if LOCAL_BUNDLE.exists():
    shutil.rmtree(LOCAL_BUNDLE)
LOCAL_BUNDLE.mkdir(parents=True, exist_ok=True)

t1 = time.perf_counter()
with zipfile.ZipFile(LOCAL_ZIP, mode="r") as zf:
    zf.extractall(LOCAL_BUNDLE)
unzip_s = time.perf_counter() - t1

t2 = time.perf_counter()
verify_report = verify_extracted_bundle(LOCAL_BUNDLE)
verify_s = time.perf_counter() - t2
print(
    f"Bundle staged & verified OK | files={{verify_report['file_count']}} | "
    f"uncompressed={{verify_report['total_uncompressed_bytes'] / (1024**2):.2f}} MB | "
    f"copy={{copy_s:.1f}}s unzip={{unzip_s:.1f}}s verify={{verify_s:.1f}}s"
)
print(f"schema_version : {{verify_report['schema_version']}}")
print(f"blind_47_sha256: {{verify_report['blind_47_sha256']}} (LOCKED MATCH)")

V4_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v4"
DATA_DIR = V4_CODE_ROOT / "data_clean"
PIPELINE_SCRIPT = V4_CODE_ROOT / "DanKS_v4" / "training" / "phase2_pipeline.py"

for p_str in (str(V4_CODE_ROOT), str(LOCAL_BUNDLE)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

import guandan
import DanKS_v4
from DanKS_v4.rl.env_v4 import fabledan_assets_available

assert not (LOCAL_BUNDLE / "versions" / "v3").exists(), "FORBIDDEN: versions/v3 exists in bundle!"
assert str(Path(DanKS_v4.__file__).resolve()).startswith(str(LOCAL_BUNDLE.resolve()))
assert str(Path(guandan.__file__).resolve()).startswith(str(LOCAL_BUNDLE.resolve()))
assert fabledan_assets_available(
    weights_path=LOCAL_BUNDLE / "external" / "fabledan_weights.npz",
    source_dir=LOCAL_BUNDLE / "external",
), "FableDan assets missing inside extracted bundle!"

bad_mods = [m for m in sys.modules if m == "DanKS" or m.startswith("DanKS.") or "newret" in m.lower()]
assert not bad_mods, f"Forbidden v3/NewRet modules loaded: {{bad_mods}}"

print("Clean imports verified:")
print(f"  DanKS_v4 : {{DanKS_v4.__file__}}")
print(f"  guandan  : {{guandan.__file__}}")
print("  FableDan : available=True | ZERO versions/v3")
"""

    cell4_code = f"""
# Cell 4: 可选 1 分钟隔离预检 Smoke Test（绝不污染正式 WORK_DIR 与 Drive 目录）
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path
{_make_stream_subprocess_snippet()}

SUBPROC_ENV = os.environ.copy()
SUBPROC_ENV["OMP_NUM_THREADS"] = "1"
SUBPROC_ENV["MKL_NUM_THREADS"] = "1"
SUBPROC_ENV["OPENBLAS_NUM_THREADS"] = "1"
SUBPROC_ENV["NUMEXPR_NUM_THREADS"] = "1"
SUBPROC_ENV["PYTHONUNBUFFERED"] = "1"
SUBPROC_ENV["PYTHONPATH"] = os.pathsep.join([str(V4_CODE_ROOT), str(LOCAL_BUNDLE)])
SUBPROC_ENV["DANKS_V4_NATIVE_DIR"] = os.environ.get(
    "DANKS_V4_NATIVE_DIR", "/content/danks_v4_work/native_v4"
)

if RUN_ISOLATED_SMOKE:
    SMOKE_WORK_DIR = Path("/content/danks_v4_work/phase2_smoke_isolated")
    if SMOKE_WORK_DIR.exists():
        shutil.rmtree(SMOKE_WORK_DIR)
    SMOKE_WORK_DIR.mkdir(parents=True, exist_ok=True)
    smoke_cmd = [
        sys.executable,
        "-u",
        str(PIPELINE_SCRIPT),
        "--work-dir",
        str(SMOKE_WORK_DIR),
        "--data-dir",
        str(DATA_DIR),
        "--stage",
        "all",
        "--smoke",
        "--amp-dtype",
        str(AMP_DTYPE),
        "--num-workers",
        "1",
        "--seed",
        str(SEED),
    ]
    print("=== Running Isolated Phase 2 Smoke Preflight (NO --drive-dir) ===", flush=True)
    run_streaming_subprocess(smoke_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
    print("=== Isolated Phase 2 Smoke PASSED ===", flush=True)
else:
    print("RUN_ISOLATED_SMOKE=False -> Skipping optional smoke preflight.")
"""

    cell5_code = """
# Cell 5: 启动 / 断点续跑 Phase 2 全流程训练与评测（NVIDIA L4 bfloat16 + 自动同步 Drive）
import os
import time

SUBPROC_ENV["DANKS_V4_NATIVE_DIR"] = os.environ.get(
    "DANKS_V4_NATIVE_DIR", "/content/danks_v4_work/native_v4"
)

phase2_cmd = [
    sys.executable,
    "-u",
    str(PIPELINE_SCRIPT),
    "--work-dir",
    str(WORK_DIR),
    "--drive-dir",
    str(DRIVE_PHASE2_DIR),
    "--data-dir",
    str(DATA_DIR),
    "--stage",
    "all",
    "--amp-dtype",
    str(AMP_DTYPE),
    "--max-action-tokens",
    str(MAX_ACTION_TOKENS),
    "--max-steps-per-batch",
    str(MAX_STEPS_PER_BATCH),
    "--num-workers",
    str(EXTRACT_WORKERS),
    "--seed",
    str(SEED),
    "--resume",
]

t_start = time.perf_counter()
print("=== Launching Full Resumable DanKS v4.5-Full (Schema v2) Phase 2 Pipeline ===", flush=True)
run_streaming_subprocess(phase2_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
elapsed_min = (time.perf_counter() - t_start) / 60.0
print(f"=== DanKS v4.5-Full Phase 2 Pipeline Finished Successfully in {elapsed_min:.1f} min ===", flush=True)
"""

    cell6_code = """
# Cell 6: Phase 2 双盲测成绩单（blind_47 + blind_100 + Canary-9）与 5 个 Drive 产物核验
import json
from pathlib import Path

local_scorecard = WORK_DIR / "phase2_scorecard.json"
drive_scorecard = DRIVE_PHASE2_DIR / "phase2_scorecard.json"
scorecard_path = local_scorecard if local_scorecard.is_file() else drive_scorecard
if not scorecard_path.is_file():
    raise FileNotFoundError(
        f"未找到 phase2_scorecard.json（已检查 {local_scorecard} 与 {drive_scorecard}）。"
    )

scorecard = json.loads(scorecard_path.read_text(encoding="utf-8"))
models = scorecard.get("models", {})
print(f"Loaded scorecard: {scorecard_path} (smoke={scorecard.get('smoke')}, device={scorecard.get('device')})")
print()

header = (
    f"{'Model':<18} {'Split':<10} {'AllTop1':>8} {'MC_Top1':>8} {'MC_NonP':>8} "
    f"{'MC_NLL':>8} {'PassPlay':>9} {'ECE15':>7} {'PlattT*':>8} {'BehL1':>7} {'Canary9':>8}"
)
print(header)
print("-" * len(header))

for model_name in ("v4_hco_room_avg", "v4_hco_winner", "v4_bc_deploy"):
    info = models.get(model_name)
    if not info:
        print(f"{model_name:<18} [MISSING]")
        continue
    dep_meta = info.get("deploy_metadata") or {}
    platt_info = dep_meta.get("platt_calibration") or {}
    platt_t = platt_info.get("temperature")
    platt_str = f"{float(platt_t):.4f}" if platt_t is not None else "N/A"

    canary = info.get("canary_9") or {}
    canary_str = f"{canary.get('passed_count', 0)}/{canary.get('total', 9)}"

    for split_key in ("blind_47", "blind_100"):
        sp = info.get(split_key) or {}
        beh = sp.get("behavioral_alignment") or {}
        print(
            f"{model_name:<18} {split_key:<10} "
            f"{float(sp.get('all_top1_acc', 0.0)) * 100.0:>7.2f}% "
            f"{float(sp.get('multi_choice_top1_acc', 0.0)) * 100.0:>7.2f}% "
            f"{float(sp.get('multi_choice_non_pass_top1_acc', 0.0)) * 100.0:>7.2f}% "
            f"{float(sp.get('multi_choice_nll', 0.0)):>8.4f} "
            f"{float(sp.get('pass_play_acc', 0.0)) * 100.0:>8.2f}% "
            f"{float(sp.get('ece_15bin', 0.0)):>7.4f} "
            f"{platt_str:>8} "
            f"{float(beh.get('l1_distance', 0.0)):>7.4f} "
            f"{canary_str:>8}"
        )

print("\\n=== Verifying All 5 Phase 2 Google Drive Exports ===")
expected_exports = (
    "v4_kscb_pretrain.pt",
    "v4_hco_room_avg_deploy.pt",
    "v4_hco_winner_deploy.pt",
    "v4_bc_init.pt",
    "v4_bc_deploy.pt",
)
missing_exports = []
for fname in expected_exports:
    p = DRIVE_PHASE2_DIR / "exports" / fname
    if not p.is_file() or p.stat().st_size <= 0:
        missing_exports.append(str(p))
        print(f"  [FAIL] {p} (missing or empty)")
    else:
        print(f"  [OK]   {p} ({p.stat().st_size / (1024**2):.2f} MB)")

if missing_exports:
    raise RuntimeError(f"Phase 2 Drive exports incomplete: {missing_exports}")
print(
    f"\\nALL 5 Phase 2 (DanKS v4.5-Full Schema v2) Drive exports verified under {DRIVE_PHASE2_DIR / 'exports'}! "
    "Ready for Notebook B (RUN_MODE = 'phase3_l4_v45_500k')."
)
"""

    cell3b_code = _make_native_build_cell_snippet("Cell 3b")

    cells = [
        _md_cell("phase2-title", title_md),
        _code_cell("phase2-cell-1-mount-config", cell1_code),
        _code_cell("phase2-cell-2-hardware-env", cell2_code),
        _code_cell("phase2-cell-3-unzip-verify", cell3_code),
        _code_cell("phase2-cell-3b-native-build", cell3b_code),
        _code_cell("phase2-cell-4-optional-smoke", cell4_code),
        _code_cell("phase2-cell-5-run-pipeline", cell5_code),
        _code_cell("phase2-cell-6-scorecard-exports", cell6_code),
    ]
    return _wrap_notebook(PHASE2_NOTEBOOK_NAME, cells)


# ---------------------------------------------------------------------------
# Notebook B: Phase 2.5 (50k Gate) & Phase 3 (500k -> 1M) RL on Colab L4
# ---------------------------------------------------------------------------


def build_phase25_3_rl_notebook() -> dict[str, Any]:
    title_md = """
# DanKS v4.5-League (PSRO Multi-Style League + FCP Partners + EMA Anchor) — Phase 2.5 / Phase 3 生产强化学习 Colab GPU 一键运行本（DanKS v4.5-Full Schema v2 ~9M Pure Zero-Search Neural Net + Wave 5 Rev 2 + C++20 EnvPool）

### 支持硬件（一套代码零修改即跑）
- **NVIDIA L4 (24 GB)（主战推荐）**：Rollout/Eval 推理固定 FP32 + PPO 更新原生 `bfloat16` AMP + 进程内 C++20 `VectorizedEnvPool`（`--backend cpp_envpool`），DanKS v4.5-Full（~9M 纯神经网络零搜索架构）100k 第一门控探针约 **40–50 分钟**，适合 30k×3 风格陪练 Bot + 500k PSRO 联盟生产强化学习。
- **Colab T4 High-RAM（性价比备用）**：精准识别 `sm_75` 非原生 BF16 硬件，Rollout/Eval 推理固定 FP32 + PPO 更新自动回退 `float16 + GradScaler`（内置 Wave 5 NaN 自动退避），C++20 EnvPool 同样即开即用，算力消耗仅约为 L4 的 **1/6 CU**。

### 推荐推进流程（DanKS v4.5-League PSRO 多风格联盟 + 完全目录隔离 + 100k 自动停靠体检）
1. **前置条件**：
   - 已跑完 Notebook A（`DanKS_v4_Phase2_HCO_BC_L4.ipynb`），Google Drive 中 `MyDrive/danks_v4/phase2_v45/exports/` 存在 4 个 Schema v2 监督导出权重（`v4_bc_init.pt`、`v4_bc_deploy.pt`、`v4_hco_room_avg_deploy.pt`、`v4_hco_winner_deploy.pt`）；
   - 已跑完基础 v4.5 RL（`RUN_MODE = "phase3_l4_v45_500k"`），Google Drive 中 `MyDrive/danks_v4/rl_phase3_v45_prod/` 存在基础冠军锚点 `best_model.pt` 与 `best_deploy.pt`；
   - 且最新版 Schema v2 + Wave 5 Rev 2 + C++20 + PSRO League `MyDrive/danks_v4/danks_v4_colab_l4_bundle.zip` 已上传到位。
2. **自动编译与缓存（Cell 2b）**：解压并完成全量 SHA-256 校验后，自动将 `_danks_v4_cpp` 编译输出至独立目录 `/content/danks_v4_work/native_v4`（绝不污染只读 `LOCAL_BUNDLE`，重跑 Cell 2 不会删除已编译 `.so`），并缓存至 `MyDrive/danks_v4/native_cache/`（按 `schema_sha256` 自动隔离缓存，首次约 8–12 秒，缓存命中 `< 0.5` 秒）；可选在 Cell 2c 开启 `RUN_NATIVE_SANITIZER_CHECK = True` 跑 Linux ASan / TSan 与 EnvPool 吞吐体检。
3. **默认主线 — DanKS v4.5-League（PSRO Multi-Style League + FCP Partners + EMA Anchor，默认 `RUN_MODE = "phase3_l4_v45_league_500k"`，`STOP_AT_GAMES = 100_000`，`LEAGUE_BOT_GAMES = 30_000`）**：
   - **严格目录隔离**：从 `MyDrive/danks_v4/phase2_v45/exports/`（HCO 陪练/考场）与 `MyDrive/danks_v4/rl_phase3_v45_prod/`（基础 v4.5 冠军 `best_model.pt` + `best_deploy.pt`）起步；3 个风格 Bot 写入 `MyDrive/danks_v4/league_v45_bots/{aggro,control,exploiter}/`，主 League 智能体写入全新完全隔离目录 `MyDrive/danks_v4/rl_phase3_v45_league_prod/`（本地 SSD `/content/danks_v4_work/rl_phase3_v45_league_prod`），绝不覆盖 `rl_phase3_v45_prod/`。
   - **Step 4A（自动编排 3 个风格特化陪练 Bot，100% 断点可续跑）**：自动检查 `league_v45_bots/{aggro,control,exploiter}/final_deploy.pt`，已存在则秒级复用跳过；缺失则按序自动训练 `phase3_l4_v45_style_aggro`、`phase3_l4_v45_style_control`、`phase3_l4_v45_style_exploiter`（每个默认 `LEAGUE_BOT_GAMES = 30_000` 局，支持 `--resume`）。
   - **Step 4B（启动 PSRO 多风格联盟主智能体）**：自动装配 `--league-opponents`（`aggro` + `control` + `exploiter`）与 `--league-partners`（`aggro` + `control` FCP 异质队友），以 `rl_phase3_v45_prod/best_deploy.pt` 作为直接 H2H `--baseline` 与慢速 EMA `--ref-anchor` 起点；先借 `STOP_AT_GAMES = 100_000` 跑完 100k League 第一门控探针并自动停靠体检，满意后在 **Cell 1** 将 `STOP_AT_GAMES` 改为 `None` 再点运行即可自动跳过已训练风格 Bot 并在同一 `rl_phase3_v45_league_prod/` 目录无缝 `--resume` 续跑到 500,000 局！
4. **基础 v4.5-Full 主线与历史兼容模式**：
   - **DanKS v4.5-Full 基础 RL（`RUN_MODE = "phase3_l4_v45_500k"`，`IS_GEN2_MODE = False`）**：直接从 `MyDrive/danks_v4/phase2_v45/exports/` 中的 Schema v2 监督导出权重（`v4_bc_init.pt`、`v4_bc_deploy.pt`、`v4_hco_room_avg_deploy.pt`、`v4_hco_winner_deploy.pt`）起步，产物写入独立目录 `MyDrive/danks_v4/rl_phase3_v45_prod/`（含 50 局 C++ vs Python 回归护栏 + `u=0` 起跑线 + 4 考场 + `--eval-blind` 47 局实盘风格/校准体检 + `canary_9`）。
   - **Gen 2b 校准迭代精炼（`RUN_MODE = "phase3_l4_gen2b_500k"`，Schema v1）**：从 Gen 1 `u=977` 锚点热启动（`rl_phase3_v4w5_v2_prod/best_model.pt` + `best_deploy.pt` 作为 `--ref-anchor` 与 `--baseline`），74% self-play mix，路由至 `MyDrive/danks_v4/rl_phase3_v4w5_gen2b_prod/`（`T=0.95, ent=0.0012, ref_kl=0.018->0.008, lr=2.0e-5->5.0e-6, seed_pfsp_with_hco_winner=False`）。
   - **Gen 2 初版精炼（`RUN_MODE = "phase3_l4_gen2_500k"`，Schema v1）**：同样从 Gen 1 `u=977` 热启动，路由至 `MyDrive/danks_v4/rl_phase3_v4w5_gen2_prod/`（`lr=1.2e-5->3e-6, ref_kl=0.05->0.03, v4_T=0.70, ent=0.0008`）。
   - **Gen 1 v2 稳健生产配方（`RUN_MODE = "phase3_l4_v2_500k"`，Schema v1）**：路由至 `MyDrive/danks_v4/rl_phase3_v4w5_v2_prod/`（`games_per_update=512, max_steps_per_minibatch=2048, ppo_epochs=2, actor_lr=2e-5, ref_kl=0.05->0.025, wild_grad=0.25, fabledan_vaccine=0.40 T=0, v4_T=0.65, eval_pairs=250`）。
   - **旧版 v1 生产目录（`RUN_MODE = "phase3_l4_500k"` / `"phase3_l4_1m"`，Schema v1）**：继续路由至 `MyDrive/danks_v4/rl_phase3_v4w5_prod/`（支持 500k → 1M 同目录无缝 `--resume`）。
   - **独立 50k 验证门控（`RUN_MODE = "phase25_l4_50k"`，Schema v1）**：切换时建议设 `STOP_AT_GAMES = None`，产物独立路由至 `MyDrive/danks_v4/rl_phase25_v4w5_cpp_50k/`（完全隔离此前已完成的 50k 历史目录）。

> **严禁红线**：**绝对不要在 Colab GPU 上运行 `NewRet` / Tier-2 对战！** 云端训练与 Tier-1 在线考场 100% 零 `NewRet`、零 `versions/v3`。将 Drive 中里程碑 `best_deploy.pt` 下载回本地后，使用 **Cell 6** 生成的 Windows PowerShell 命令在本地多核 CPU 上跑 2,000 局镜像 Tier-2 晋级赛（`v4` vs `v3 u000050 + NewRet-v3`）。
"""

    cell1_code = """
# Cell 1: 挂载 Google Drive 与 DanKS v4.5-League / v4.5-Full (Schema v2) / Wave 5 Rev 2 C++20 EnvPool 运行模式与独立目录路由配置
import os
from pathlib import Path

try:
    from google.colab import drive  # type: ignore[import-not-found]
except ImportError as exc:
    raise RuntimeError(
        "当前不在 Google Colab 环境中（无法导入 google.colab.drive）。"
        "请在 Google Colab T4 High-RAM 或 NVIDIA L4 运行时中打开并运行本 Notebook。"
    ) from exc

drive.mount("/content/drive", force_remount=False)

# 可选运行模式（T4 High-RAM 与 L4 均自动适配精度；Rollout/Eval 推理固定 FP32，PPO 更新自动 AMP）:
#   - "phase3_l4_v45_league_500k": 默认！DanKS v4.5-League (PSRO Multi-Style League + FCP Partners + EMA Anchor) 500,000 局生产 RL
#                                  严格隔离目录:
#                                    - Phase 2 exports  : MyDrive/danks_v4/phase2_v45/exports/
#                                    - v4.5 基础锚点     : MyDrive/danks_v4/rl_phase3_v45_prod/ (best_model.pt + best_deploy.pt)
#                                    - 3 个风格陪练 Bot : MyDrive/danks_v4/league_v45_bots/{aggro,control,exploiter}/ (各 LEAGUE_BOT_GAMES 局，已存在自动复用)
#                                    - League 主产物目录 : MyDrive/danks_v4/rl_phase3_v45_league_prod/ (绝不覆盖 rl_phase3_v45_prod/)
#                                  配合 STOP_AT_GAMES = 100_000 先跑 10 万局 League 探针，满意后改 None 无缝 --resume 续跑至 50 万局
#   - "phase3_l4_v45_500k"       : DanKS v4.5-Full (Schema v2, ~9M pure zero-search neural net) 500,000 局基础生产 RL
#                                  严格隔离目录: 读取 MyDrive/danks_v4/phase2_v45/exports/ -> 写入 MyDrive/danks_v4/rl_phase3_v45_prod/
#   - "phase3_l4_gen2b_500k"     : [Schema v1 历史模式] Gen 2b 校准迭代精炼（目录 rl_phase3_v4w5_gen2b_prod；从 Gen 1 u=977 热启动）
#   - "phase3_l4_gen2_500k"      : [Schema v1 历史模式] Gen 2 初版迭代精炼（目录 rl_phase3_v4w5_gen2_prod；从 Gen 1 u=977 热启动）
#   - "phase3_l4_v2_500k"        : [Schema v1 历史模式] Gen 1 v2 稳健配方 500,000 局生产训练（目录 rl_phase3_v4w5_v2_prod）
#   - "phase3_l4_500k"           : [Schema v1 历史模式] v1 500,000 局 Phase 3 生产训练（目录 rl_phase3_v4w5_prod）
#   - "phase25_l4_50k"           : [Schema v1 历史模式] 50,000 局 C++20 EnvPool 验证门控（目录 rl_phase25_v4w5_cpp_50k，切换时建议设 STOP_AT_GAMES = None）
#   - "phase3_l4_1m"             : [Schema v1 历史模式] 在 rl_phase3_v4w5_prod 目录无缝续跑至 1,000,000 局
RUN_MODE = "phase3_l4_v45_league_500k"
# RUN_MODE = "phase3_l4_v45_500k"
# RUN_MODE = "phase3_l4_gen2b_500k"
# RUN_MODE = "phase3_l4_gen2_500k"
# RUN_MODE = "phase3_l4_v2_500k"
# RUN_MODE = "phase3_l4_500k"
# RUN_MODE = "phase25_l4_50k"
# RUN_MODE = "phase3_l4_1m"

# 设为整数如 100_000 可在保留完整 50 万局退火曲线的前提下先跑 10 万局第一门控探针并自动停靠体检，防白烧 CU；
# 体检满意后改为 None 再点运行即可在同一目录无缝 --resume 续跑到 50 万局！
STOP_AT_GAMES = 100_000
# STOP_AT_GAMES = None
if STOP_AT_GAMES is not None and (isinstance(STOP_AT_GAMES, bool) or int(STOP_AT_GAMES) < 1):
    raise ValueError(
        f"STOP_AT_GAMES 必须为 None 或正整数 (>= 1)，当前值: {STOP_AT_GAMES!r}"
    )

# DanKS v4.5-League 专用：每个风格特化陪练 Bot（aggro / control / exploiter）的目标训练局数（已存在 final_deploy.pt 自动跳过）
LEAGUE_BOT_GAMES = 30_000
if isinstance(LEAGUE_BOT_GAMES, bool) or not isinstance(LEAGUE_BOT_GAMES, int) or LEAGUE_BOT_GAMES < 1:
    raise ValueError(
        f"LEAGUE_BOT_GAMES 必须为正整数 (>= 1)，当前值: {LEAGUE_BOT_GAMES!r}"
    )

VALID_RUN_MODES = (
    "phase3_l4_v45_league_500k",
    "phase3_l4_v45_500k",
    "phase25_l4_50k",
    "phase3_l4_500k",
    "phase3_l4_v2_500k",
    "phase3_l4_gen2_500k",
    "phase3_l4_gen2b_500k",
    "phase3_l4_1m",
)
if RUN_MODE not in VALID_RUN_MODES:
    raise ValueError(f"Unsupported RUN_MODE={RUN_MODE!r}; expected one of {VALID_RUN_MODES}")

IS_V45_LEAGUE_MODE = (RUN_MODE == "phase3_l4_v45_league_500k")
IS_GEN2_MODE = RUN_MODE in ("phase3_l4_gen2_500k", "phase3_l4_gen2b_500k")

DRIVE_ROOT = Path("/content/drive/MyDrive/danks_v4")
BUNDLE_ZIP = DRIVE_ROOT / "danks_v4_colab_l4_bundle.zip"
LOCAL_BUNDLE = Path("/content/danks_v4_bundle")
DRIVE_V45_BASE_DIR = DRIVE_ROOT / "rl_phase3_v45_prod"
LOCAL_V45_BASE = Path("/content/danks_v4_work/v45_base_anchor")
DRIVE_LEAGUE_BOTS_DIR = DRIVE_ROOT / "league_v45_bots"
LOCAL_LEAGUE_BOTS_DIR = Path("/content/danks_v4_work/league_v45_bots")
GEN1_ANCHOR_DRIVE_DIR = DRIVE_ROOT / "rl_phase3_v4w5_v2_prod"
LOCAL_GEN1_ANCHOR = Path("/content/danks_v4_work/gen1_anchor")

# 严格 Schema 隔离与独立目录路由：
#   - phase3_l4_v45_league_500k (Schema v2 League): phase2_v45/exports + rl_phase3_v45_prod + league_v45_bots -> rl_phase3_v45_league_prod
#   - phase3_l4_v45_500k (Schema v2 Base)         : phase2_v45/exports -> rl_phase3_v45_prod（与 Schema v1 phase2/ 及 rl_phase3_v4w5_* 完全隔离）
#   - 历史 Schema v1 模式                         : phase2/exports     -> 各自原有独立目录（gen2b / gen2 / v2 / v1 / 50k）
if RUN_MODE == "phase3_l4_v45_league_500k":
    DRIVE_PHASE2_DIR = DRIVE_ROOT / "phase2_v45"
    LOCAL_EXPORTS = Path("/content/danks_v4_work/phase2_v45_exports")
    DRIVE_V45_BASE_DIR = DRIVE_ROOT / "rl_phase3_v45_prod"
    LOCAL_V45_BASE = Path("/content/danks_v4_work/v45_base_anchor")
    DRIVE_LEAGUE_BOTS_DIR = DRIVE_ROOT / "league_v45_bots"
    LOCAL_LEAGUE_BOTS_DIR = Path("/content/danks_v4_work/league_v45_bots")
    DRIVE_RL_DIR = DRIVE_ROOT / "rl_phase3_v45_league_prod"
    WORK_DIR = Path("/content/danks_v4_work/rl_phase3_v45_league_prod")
elif RUN_MODE == "phase3_l4_v45_500k":
    DRIVE_PHASE2_DIR = DRIVE_ROOT / "phase2_v45"
    LOCAL_EXPORTS = Path("/content/danks_v4_work/phase2_v45_exports")
    DRIVE_RL_DIR = DRIVE_ROOT / "rl_phase3_v45_prod"
    WORK_DIR = Path("/content/danks_v4_work/rl_phase3_v45_prod")
elif RUN_MODE == "phase25_l4_50k":
    DRIVE_PHASE2_DIR = DRIVE_ROOT / "phase2"
    LOCAL_EXPORTS = Path("/content/danks_v4_work/phase2_exports")
    DRIVE_RL_DIR = DRIVE_ROOT / "rl_phase25_v4w5_cpp_50k"
    WORK_DIR = Path("/content/danks_v4_work/rl_phase25_v4w5_cpp_50k")
elif RUN_MODE == "phase3_l4_v2_500k":
    DRIVE_PHASE2_DIR = DRIVE_ROOT / "phase2"
    LOCAL_EXPORTS = Path("/content/danks_v4_work/phase2_exports")
    DRIVE_RL_DIR = DRIVE_ROOT / "rl_phase3_v4w5_v2_prod"
    WORK_DIR = Path("/content/danks_v4_work/rl_phase3_v4w5_v2_prod")
elif RUN_MODE == "phase3_l4_gen2_500k":
    DRIVE_PHASE2_DIR = DRIVE_ROOT / "phase2"
    LOCAL_EXPORTS = Path("/content/danks_v4_work/phase2_exports")
    DRIVE_RL_DIR = DRIVE_ROOT / "rl_phase3_v4w5_gen2_prod"
    WORK_DIR = Path("/content/danks_v4_work/rl_phase3_v4w5_gen2_prod")
elif RUN_MODE == "phase3_l4_gen2b_500k":
    DRIVE_PHASE2_DIR = DRIVE_ROOT / "phase2"
    LOCAL_EXPORTS = Path("/content/danks_v4_work/phase2_exports")
    DRIVE_RL_DIR = DRIVE_ROOT / "rl_phase3_v4w5_gen2b_prod"
    WORK_DIR = Path("/content/danks_v4_work/rl_phase3_v4w5_gen2b_prod")
elif RUN_MODE in ("phase3_l4_500k", "phase3_l4_1m"):
    DRIVE_PHASE2_DIR = DRIVE_ROOT / "phase2"
    LOCAL_EXPORTS = Path("/content/danks_v4_work/phase2_exports")
    DRIVE_RL_DIR = DRIVE_ROOT / "rl_phase3_v4w5_prod"
    WORK_DIR = Path("/content/danks_v4_work/rl_phase3_v4w5_prod")
else:
    raise ValueError(f"Unsupported RUN_MODE={RUN_MODE!r}; expected one of {VALID_RUN_MODES}")

DRIVE_PHASE2_EXPORTS = DRIVE_PHASE2_DIR / "exports"

# 推理与采集后端说明:
#   - "cpp_envpool" : 默认首选！进程内 C++20 多线程 VectorizedEnvPool + GPUBatchRunner（零多进程 SHM IPC，吞吐最高）
#   - "shm_gpu"     : 旧版多进程 SHM GPU 推理服回退选项（需 >= 128 MB /dev/shm）
#   - "cpu_workers" : 纯 CPU worker 回退选项（用于对照调试；Cell 4 显式传递 --no-eval-use-shm）
BACKEND = "cpp_envpool"
if BACKEND not in ("cpp_envpool", "shm_gpu", "cpu_workers"):
    raise ValueError(
        f"Unsupported BACKEND={BACKEND!r}; expected 'cpp_envpool', 'shm_gpu', or 'cpu_workers'"
    )

# 自适应并发：8-vCPU -> 12 workers, 12-vCPU -> 16 workers, 2-vCPU T4 -> 3 workers（避免过度争抢并提升 GPU 批处理吞吐）
NUM_WORKERS = min(16, max(2, int((os.cpu_count() or 8) * 1.5)))
EVAL_WORKERS = min(8, max(2, os.cpu_count() or 4))
SAVE_EVERY_MINUTES = 12.0
RUN_ISOLATED_SMOKE = False
RUN_NATIVE_SANITIZER_CHECK = False
SEED = 20261206

if not BUNDLE_ZIP.is_file():
    raise FileNotFoundError(f"未在 Google Drive 找到数据包: {BUNDLE_ZIP}")

WORK_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_RL_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_EXPORTS.mkdir(parents=True, exist_ok=True)
if IS_V45_LEAGUE_MODE:
    LOCAL_V45_BASE.mkdir(parents=True, exist_ok=True)
    DRIVE_LEAGUE_BOTS_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_LEAGUE_BOTS_DIR.mkdir(parents=True, exist_ok=True)
if IS_GEN2_MODE:
    LOCAL_GEN1_ANCHOR.mkdir(parents=True, exist_ok=True)

print(f"RUN_MODE                   : {RUN_MODE} (IS_V45_LEAGUE_MODE={IS_V45_LEAGUE_MODE}, IS_GEN2_MODE={IS_GEN2_MODE})")
print(f"STOP_AT_GAMES              : {STOP_AT_GAMES}")
if IS_V45_LEAGUE_MODE:
    print(f"LEAGUE_BOT_GAMES           : {LEAGUE_BOT_GAMES}")
print(f"DRIVE_PHASE2_DIR           : {DRIVE_PHASE2_DIR}")
print(f"DRIVE_PHASE2_EXPORTS       : {DRIVE_PHASE2_EXPORTS}")
print(f"LOCAL_EXPORTS (SSD)        : {LOCAL_EXPORTS}")
print(f"WORK_DIR (SSD)             : {WORK_DIR}")
print(f"DRIVE_RL_DIR               : {DRIVE_RL_DIR}")
if IS_V45_LEAGUE_MODE:
    print(f"DRIVE_V45_BASE_DIR         : {DRIVE_V45_BASE_DIR}")
    print(f"LOCAL_V45_BASE (SSD)       : {LOCAL_V45_BASE}")
    print(f"DRIVE_LEAGUE_BOTS_DIR      : {DRIVE_LEAGUE_BOTS_DIR}")
    print(f"LOCAL_LEAGUE_BOTS_DIR (SSD): {LOCAL_LEAGUE_BOTS_DIR}")
if IS_GEN2_MODE:
    print(f"GEN1_ANCHOR_DRIVE_DIR      : {GEN1_ANCHOR_DRIVE_DIR}")
    print(f"LOCAL_GEN1_ANCHOR (SSD)    : {LOCAL_GEN1_ANCHOR}")
print(f"BACKEND                    : {BACKEND} | NUM_WORKERS={NUM_WORKERS} | EVAL_WORKERS={EVAL_WORKERS}")
print(
    f"SAVE_EVERY_MINUTES={SAVE_EVERY_MINUTES} | RUN_ISOLATED_SMOKE={RUN_ISOLATED_SMOKE} | "
    f"RUN_NATIVE_SANITIZER_CHECK={RUN_NATIVE_SANITIZER_CHECK} | SEED={SEED}"
)
"""

    cell2_code = f"""
# Cell 2: 核验 T4/L4 GPU 自动精度、/dev/shm、解压前审计与全量 SHA-256 校验、盲测资产与 Phase 2 权重暂存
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

if not torch.cuda.is_available():
    raise RuntimeError(
        "未检测到 CUDA GPU！请点击右上角 更改运行时类型 -> 选择 T4 High-RAM 或 NVIDIA L4 GPU -> 重新连接。"
    )

props = torch.cuda.get_device_properties(0)
gpu_name = props.name
vram_gb = props.total_memory / (1024.0 ** 3)
cap = torch.cuda.get_device_capability(0)
try:
    bf16_ok = bool(cap >= (8, 0) and torch.cuda.is_bf16_supported(including_emulation=False))
except TypeError:
    bf16_ok = bool(cap >= (8, 0) and torch.cuda.is_bf16_supported())
print(f"Python: {{sys.version.split()[0]}} | PyTorch: {{torch.__version__}}")
print(f"GPU   : {{gpu_name}} (sm_{{cap[0]}}{{cap[1]}}) | VRAM: {{vram_gb:.2f}} GB | bf16_supported: {{bf16_ok}}")
if bf16_ok:
    print("[INFO] 原生 bfloat16 可用（如 NVIDIA L4 / A100），PPO 更新将使用原生 bfloat16 AMP（Rollout/Eval 推理保持 FP32）。")
else:
    print(
        f"[INFO] 当前 GPU ({{gpu_name}}, sm_{{cap[0]}}{{cap[1]}}) 不支持原生 bfloat16（典型如 Colab T4 High-RAM）："
        "PPO 更新将自动回退到 float16 + GradScaler（Rollout/Eval 推理保持 FP32，内置 Wave 5 NaN 自动退避），"
        "CU 成本约为 L4 的 1/6，可放心直接运行！"
    )

content_free_gb = shutil.disk_usage("/content").free / (1024.0 ** 3)
print(f"/content SSD free: {{content_free_gb:.1f}} GB")
if content_free_gb < 15.0:
    print(f"[WARNING] /content 剩余空间偏低 ({{content_free_gb:.1f}} GB)，建议保持 >= 15 GB。")

shm_path = Path("/dev/shm")
if shm_path.exists():
    shm_free_mb = shutil.disk_usage(str(shm_path)).free / (1024.0 ** 2)
    print(f"/dev/shm free    : {{shm_free_mb:.1f}} MB")
    if BACKEND != "cpp_envpool" and shm_free_mb < 128.0:
        raise RuntimeError(
            f"/dev/shm 仅剩 {{shm_free_mb:.1f}} MB (< 128 MB 硬红线)！"
            "旧版多进程后端至少需要 >= 128 MB /dev/shm，或切回默认 BACKEND='cpp_envpool'。"
        )
    if BACKEND != "cpp_envpool" and shm_free_mb < 512.0:
        print(
            f"[WARNING] /dev/shm 可用空间 {{shm_free_mb:.1f}} MB (< 512 MB)。"
            "稳态 ~40-90 MB 仍可运行，或优先使用进程内零 SHM 的 BACKEND='cpp_envpool'。"
        )
elif BACKEND != "cpp_envpool":
    raise RuntimeError(
        "未检测到 /dev/shm！旧版多进程后端需要 >= 128 MB /dev/shm，或切回默认 BACKEND='cpp_envpool'。"
    )

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# 1. 复制、解压前红线审计、解压并全量 SHA-256 校验 Bundle 到本地 SSD
LOCAL_ZIP = Path("/content/danks_v4_colab_l4_bundle.zip")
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
    f"Bundle verified OK in {{time.perf_counter() - t0:.1f}}s | "
    f"files={{verify_report['file_count']}} | blind_47={{verify_report['blind_47_sha256'][:16]}}..."
)

# 2. 校验并复制 Phase 2 四个权重到本地 SSD（确保训练进程绝不直接读 Drive FUSE）
REQUIRED_PHASE2_EXPORTS = (
    "v4_bc_init.pt",
    "v4_hco_room_avg_deploy.pt",
    "v4_hco_winner_deploy.pt",
    "v4_bc_deploy.pt",
)
for fname in REQUIRED_PHASE2_EXPORTS:
    src = DRIVE_PHASE2_EXPORTS / fname
    if not src.is_file() or src.stat().st_size <= 0:
        raise FileNotFoundError(
            f"缺少 Phase 2 必需导出权重: {{src}}\\n请先完整运行 Notebook A (DanKS_v4_Phase2_HCO_BC_L4.ipynb)。"
        )
    dst = LOCAL_EXPORTS / fname
    shutil.copy2(src, dst)
    print(f"  Staged to local SSD: {{dst}} ({{dst.stat().st_size / (1024**2):.2f}} MB)")

# 2b. 若为 Gen 2 迭代模式，额外校验并暂存 Gen 1 冠军权重到本地 SSD（绝不直接读 Drive FUSE）
if IS_GEN2_MODE:
    LOCAL_GEN1_ANCHOR.mkdir(parents=True, exist_ok=True)
    for fname in ("best_model.pt", "best_deploy.pt"):
        src = GEN1_ANCHOR_DRIVE_DIR / fname
        if not src.is_file() or src.stat().st_size <= 0:
            raise FileNotFoundError(
                f"缺少 Gen 1 冠军权重: {{src}}\\n"
                f"{{RUN_MODE}} 需要先完成 Gen 1 (rl_phase3_v4w5_v2_prod) 并确保存在 best_model.pt 与 best_deploy.pt！"
            )
        dst = LOCAL_GEN1_ANCHOR / fname
        shutil.copy2(src, dst)
        print(f"  Staged Gen 1 anchor to local SSD: {{dst}} ({{dst.stat().st_size / (1024**2):.2f}} MB)")
    gen1_meta_src = GEN1_ANCHOR_DRIVE_DIR / "best_meta.json"
    if gen1_meta_src.is_file() and gen1_meta_src.stat().st_size > 0:
        gen1_meta_dst = LOCAL_GEN1_ANCHOR / "best_meta.json"
        shutil.copy2(gen1_meta_src, gen1_meta_dst)
        gen1_meta = json.loads(gen1_meta_dst.read_text(encoding="utf-8"))
        print(
            f"  Gen 1 anchor meta confirmed: best_step={{gen1_meta.get('best_step')}} | "
            f"best_score={{gen1_meta.get('best_score')}}"
        )

# 2c. 若为 DanKS v4.5-League 模式，校验并暂存 v4.5 基础冠军权重与已有风格陪练 Bot 到本地 SSD
if IS_V45_LEAGUE_MODE:
    LOCAL_V45_BASE.mkdir(parents=True, exist_ok=True)
    for fname in ("best_model.pt", "best_deploy.pt"):
        src = DRIVE_V45_BASE_DIR / fname
        if not src.is_file() or src.stat().st_size <= 0:
            raise FileNotFoundError(
                f"缺少 DanKS v4.5 基础冠军权重: {{src}}\\n"
                f"{{RUN_MODE}} 需要先完成基础 v4.5 RL (MyDrive/danks_v4/rl_phase3_v45_prod) 并确保存在 best_model.pt 与 best_deploy.pt！"
            )
        dst = LOCAL_V45_BASE / fname
        shutil.copy2(src, dst)
        print(f"  Staged v4.5 base anchor to local SSD: {{dst}} ({{dst.stat().st_size / (1024**2):.2f}} MB)")
    v45_meta_src = DRIVE_V45_BASE_DIR / "best_meta.json"
    if v45_meta_src.is_file() and v45_meta_src.stat().st_size > 0:
        v45_meta_dst = LOCAL_V45_BASE / "best_meta.json"
        shutil.copy2(v45_meta_src, v45_meta_dst)
        v45_meta = json.loads(v45_meta_dst.read_text(encoding="utf-8"))
        print(
            f"  v4.5 base anchor meta confirmed: best_step={{v45_meta.get('best_step')}} | "
            f"best_score={{v45_meta.get('best_score')}}"
        )
    LOCAL_LEAGUE_BOTS_DIR.mkdir(parents=True, exist_ok=True)
    for style_name in ("aggro", "control", "exploiter"):
        bot_src = DRIVE_LEAGUE_BOTS_DIR / style_name / "final_deploy.pt"
        if bot_src.is_file() and bot_src.stat().st_size > 0:
            bot_dst_dir = LOCAL_LEAGUE_BOTS_DIR / style_name
            bot_dst_dir.mkdir(parents=True, exist_ok=True)
            bot_dst = bot_dst_dir / "final_deploy.pt"
            shutil.copy2(bot_src, bot_dst)
            print(
                f"  [League] Staged existing {{style_name}} bot to local SSD: "
                f"{{bot_dst}} ({{bot_dst.stat().st_size / (1024**2):.2f}} MB)"
            )
        else:
            print(
                f"  [League] Style bot '{{style_name}}' not yet in Drive ({{bot_src}}) -> "
                "will auto-train in Cell 4 Step 4A."
            )

# 3. 显式核验 --eval-blind 必需文件与纯净导入（严防盲测静默跳过，且绝无 versions/v3）
V4_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v4"
CANARY_PATH = V4_CODE_ROOT / "data_clean" / "canary_9_cases.json"
BLIND_47_PATH = LOCAL_BUNDLE / "versions" / "v4" / "data_clean" / "room_blind_test_47.jsonl"
DATA_MANIFEST_PATH = LOCAL_BUNDLE / "versions" / "v4" / "data_clean" / "data_manifest.json"
RL_SCRIPT = V4_CODE_ROOT / "DanKS_v4" / "rl" / "train_rl_v4.py"
FABLE_WEIGHTS = LOCAL_BUNDLE / "external" / "fabledan_weights.npz"
FABLE_SOURCE = LOCAL_BUNDLE / "external"

for req_label, req_path in (
    ("BLIND_47_PATH", BLIND_47_PATH),
    ("DATA_MANIFEST_PATH", DATA_MANIFEST_PATH),
    ("CANARY_PATH", CANARY_PATH),
):
    if not req_path.is_file() or req_path.stat().st_size <= 0:
        raise FileNotFoundError(
            f"解压后缺少必需评估资产 {{req_label}}: {{req_path}}（禁止 --eval-blind / canary 静默跳过！）"
        )
    print(f"  Verified eval asset {{req_label:<18}}: {{req_path}} ({{req_path.stat().st_size:,}} bytes)")

for p_str in (str(V4_CODE_ROOT), str(LOCAL_BUNDLE)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

import guandan
import DanKS_v4
from DanKS_v4.rl.env_v4 import fabledan_assets_available

assert not (LOCAL_BUNDLE / "versions" / "v3").exists(), "FORBIDDEN: versions/v3 detected in bundle!"
assert fabledan_assets_available(weights_path=FABLE_WEIGHTS, source_dir=FABLE_SOURCE), (
    "FableDan assets unavailable inside extracted bundle!"
)
bad_mods = [m for m in sys.modules if m == "DanKS" or m.startswith("DanKS.") or "newret" in m.lower()]
assert not bad_mods, f"Forbidden v3/NewRet modules loaded: {{bad_mods}}"

print("Environment & assets ready: DanKS_v4 + guandan + FableDan + blind_47 + data_manifest OK | ZERO versions/v3")
"""

    cell2b_code = _make_native_build_cell_snippet("Cell 2b")

    cell2c_code = f"""
# Cell 2c: 可选 Linux ASan / TSan 并发内存安全检验 & EnvPool 吞吐 Gate 预检（默认跳过，首次上云可设为 True）
import os
import signal
import subprocess
import sys
from pathlib import Path
{_make_stream_subprocess_snippet()}

SUBPROC_ENV = os.environ.copy()
SUBPROC_ENV["OMP_NUM_THREADS"] = "1"
SUBPROC_ENV["MKL_NUM_THREADS"] = "1"
SUBPROC_ENV["OPENBLAS_NUM_THREADS"] = "1"
SUBPROC_ENV["NUMEXPR_NUM_THREADS"] = "1"
SUBPROC_ENV["PYTHONUNBUFFERED"] = "1"
SUBPROC_ENV["PYTHONPATH"] = os.pathsep.join([str(V4_CODE_ROOT), str(LOCAL_BUNDLE)])
SUBPROC_ENV["DANKS_V4_NATIVE_DIR"] = os.environ.get(
    "DANKS_V4_NATIVE_DIR", "/content/danks_v4_work/native_v4"
)

if RUN_NATIVE_SANITIZER_CHECK:
    NATIVE_BUILD_SCRIPT = LOCAL_BUNDLE / "versions" / "v4" / "native" / "build_native.py"
    BENCH_NATIVE_SCRIPT = V4_CODE_ROOT / "DanKS_v4" / "bench" / "bench_native_v4.py"
    SANITIZER_THREADS = max(2, min(8, os.cpu_count() or 4))

    asan_cmd = [
        sys.executable,
        str(NATIVE_BUILD_SCRIPT),
        "--sanitize",
        "asan",
        "--skip-ext",
        "--out-dir",
        "/content/danks_v4_work/native_v4_asan",
        "--run-cpp-tests",
    ]
    tsan_cmd = [
        sys.executable,
        str(NATIVE_BUILD_SCRIPT),
        "--sanitize",
        "tsan",
        "--skip-ext",
        "--out-dir",
        "/content/danks_v4_work/native_v4_tsan",
        "--run-cpp-tests",
        "--stress-games",
        "5000",
        "--stress-threads",
        str(SANITIZER_THREADS),
    ]
    bench_cmd = [
        sys.executable,
        str(BENCH_NATIVE_SCRIPT),
        "--part",
        "envpool",
        "--games",
        "2000",
        "--threads",
        str(SANITIZER_THREADS),
    ]

    print("=== [Pre-Flight 1/3] Linux ASan / UBSan C++ Native Tests ===", flush=True)
    run_streaming_subprocess(asan_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
    print(f"=== [Pre-Flight 2/3] Linux TSan 5,000-Game {{SANITIZER_THREADS}}-Thread Stress Tests ===", flush=True)
    run_streaming_subprocess(tsan_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
    print(f"=== [Pre-Flight 3/3] VectorizedEnvPool Throughput Benchmark (2,000 games, {{SANITIZER_THREADS}} threads) ===", flush=True)
    run_streaming_subprocess(bench_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
    print("=== All Linux ASan / TSan & EnvPool Pre-Flight Checks PASSED ===", flush=True)
else:
    print("RUN_NATIVE_SANITIZER_CHECK=False -> Skipping optional Linux ASan/TSan & Gate pre-flight check.")
"""

    cell3_code = """
# Cell 3: 可选 15 秒隔离预检 Smoke（验证 C++20 EnvPool + PPO + Tier-1 考场，绝不污染 Drive）
import os
import shutil
import sys
from pathlib import Path

SUBPROC_ENV["DANKS_V4_NATIVE_DIR"] = os.environ.get(
    "DANKS_V4_NATIVE_DIR", "/content/danks_v4_work/native_v4"
)

if RUN_ISOLATED_SMOKE:
    SMOKE_WORK_DIR = Path("/content/danks_v4_work/rl_smoke_isolated")
    if SMOKE_WORK_DIR.exists():
        shutil.rmtree(SMOKE_WORK_DIR)
    SMOKE_WORK_DIR.mkdir(parents=True, exist_ok=True)
    smoke_cmd = [
        sys.executable,
        "-u",
        str(RL_SCRIPT),
        "--preset",
        "smoke_local",
        "--backend",
        "cpp_envpool",
        "--work-dir",
        str(SMOKE_WORK_DIR),
        "--target-games",
        "4",
        "--games-per-update",
        "2",
        "--eval-every-games",
        "4",
        "--eval-pairs",
        "1",
        "--num-workers",
        "2",
        "--eval-workers",
        "1",
        "--canary-path",
        str(CANARY_PATH),
        "--no-eval-fabledan",
        "--seed",
        str(SEED),
    ]
    print("=== Running Isolated 15s RL Smoke Sanity Check (NO --drive-dir) ===", flush=True)
    run_streaming_subprocess(smoke_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
    print("=== Isolated RL Smoke PASSED ===", flush=True)
else:
    print("RUN_ISOLATED_SMOKE=False -> Skipping optional RL smoke check.")
"""

    cell4_code = """
# Cell 4: 启动 / 断点续跑 DanKS v4.5-League（自动编排 3 风格 Bot + 主 PSRO 联盟 RL）或其他生产 RL 模式（默认 --backend cpp_envpool + 显式 --eval-blind）
import os
import shutil
import sys
import time
from pathlib import Path

SUBPROC_ENV["DANKS_V4_NATIVE_DIR"] = os.environ.get(
    "DANKS_V4_NATIVE_DIR", "/content/danks_v4_work/native_v4"
)

if BACKEND == "cpp_envpool":
    _native_dir = Path(SUBPROC_ENV["DANKS_V4_NATIVE_DIR"])
    _native_bins = [
        p
        for pattern in ("_danks_v4_cpp*.so", "_danks_v4_cpp*.pyd")
        for p in _native_dir.glob(pattern)
        if p.is_file()
    ]
    if not _native_bins:
        raise RuntimeError(
            f"未在 {_native_dir} 找到已编译的 _danks_v4_cpp*.so / .pyd 二进制！"
            "请先运行 Cell 2b 编译/恢复 C++20 原生扩展，禁止静默退化回旧版 shm_gpu！"
        )

_league_bot_paths: dict[str, Path] = {}
if IS_V45_LEAGUE_MODE:
    # Step 4A: 自动检查并训练缺失的 3 个风格特化陪练 Bot（aggro / control / exploiter），100% 断点可续跑
    _LEAGUE_BOT_SPECS = (
        ("aggro", "phase3_l4_v45_style_aggro", 101),
        ("control", "phase3_l4_v45_style_control", 202),
        ("exploiter", "phase3_l4_v45_style_exploiter", 303),
    )
    print(
        f"=== [Step 4A] Auto-Orchestrating DanKS v4.5-League Style Bots "
        f"(target_games={int(LEAGUE_BOT_GAMES):,}, backend={BACKEND}) ===",
        flush=True,
    )
    for _style, _bot_preset, _seed_offset in _LEAGUE_BOT_SPECS:
        _bot_local_dir = LOCAL_LEAGUE_BOTS_DIR / _style
        _bot_drive_dir = DRIVE_LEAGUE_BOTS_DIR / _style
        _bot_local_dir.mkdir(parents=True, exist_ok=True)
        _bot_drive_dir.mkdir(parents=True, exist_ok=True)
        _bot_local_deploy = _bot_local_dir / "final_deploy.pt"
        _bot_drive_deploy = _bot_drive_dir / "final_deploy.pt"

        if _bot_local_deploy.is_file() and _bot_local_deploy.stat().st_size > 0:
            print(
                f"[League] Reusing existing {_style} bot: {_bot_local_deploy} "
                f"({_bot_local_deploy.stat().st_size / (1024**2):.2f} MB)",
                flush=True,
            )
        elif _bot_drive_deploy.is_file() and _bot_drive_deploy.stat().st_size > 0:
            shutil.copy2(_bot_drive_deploy, _bot_local_deploy)
            print(
                f"[League] Reusing existing {_style} bot: {_bot_local_deploy} "
                f"(staged from Drive, {_bot_local_deploy.stat().st_size / (1024**2):.2f} MB)",
                flush=True,
            )
        else:
            bot_cmd = [
                sys.executable,
                "-u",
                str(RL_SCRIPT),
                "--preset",
                _bot_preset,
                "--bc-init",
                str(LOCAL_V45_BASE / "best_model.pt"),
                "--ref-anchor",
                str(LOCAL_V45_BASE / "best_deploy.pt"),
                "--baseline",
                str(LOCAL_V45_BASE / "best_deploy.pt"),
                "--hco-avg",
                str(LOCAL_EXPORTS / "v4_hco_room_avg_deploy.pt"),
                "--hco-winner",
                str(LOCAL_EXPORTS / "v4_hco_winner_deploy.pt"),
                "--work-dir",
                str(_bot_local_dir),
                "--drive-dir",
                str(_bot_drive_dir),
                "--backend",
                str(BACKEND),
                "--target-games",
                str(int(LEAGUE_BOT_GAMES)),
                "--num-workers",
                str(NUM_WORKERS),
                "--eval-workers",
                str(EVAL_WORKERS),
                "--save-every-minutes",
                str(SAVE_EVERY_MINUTES),
                "--fabledan-weights",
                str(FABLE_WEIGHTS),
                "--fabledan-source",
                str(FABLE_SOURCE),
                "--canary-path",
                str(CANARY_PATH),
                "--seed",
                str(int(SEED) + _seed_offset),
                "--resume",
            ]
            if BACKEND != "shm_gpu":
                bot_cmd.append("--no-eval-use-shm")
            t_bot0 = time.perf_counter()
            print(
                f"=== [League Step 4A] Training missing {_style} style bot "
                f"(preset={_bot_preset}, target_games={int(LEAGUE_BOT_GAMES):,}) ===",
                flush=True,
            )
            run_streaming_subprocess(bot_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
            bot_min = (time.perf_counter() - t_bot0) / 60.0
            if not _bot_local_deploy.is_file() or _bot_local_deploy.stat().st_size <= 0:
                if _bot_drive_deploy.is_file() and _bot_drive_deploy.stat().st_size > 0:
                    shutil.copy2(_bot_drive_deploy, _bot_local_deploy)
                else:
                    raise FileNotFoundError(
                        f"[League] 训练完成 {_style} 风格 Bot 后未检测到有效的 final_deploy.pt！"
                        f"（已检查 {_bot_local_deploy} 与 {_bot_drive_deploy}）"
                    )
            print(
                f"[League] Completed {_style} bot in {bot_min:.1f} min -> {_bot_local_deploy} "
                f"({_bot_local_deploy.stat().st_size / (1024**2):.2f} MB)",
                flush=True,
            )
        _league_bot_paths[_style] = _bot_local_deploy

# Step 4B: 启动主智能体训练（League 模式自动接入 --league-opponents / --league-partners；历史模式保持 100% 原样）
if IS_V45_LEAGUE_MODE:
    _bc_init_path = LOCAL_V45_BASE / "best_model.pt"
    _baseline_path = LOCAL_V45_BASE / "best_deploy.pt"
    _ref_anchor_path = LOCAL_V45_BASE / "best_deploy.pt"
elif IS_GEN2_MODE:
    _bc_init_path = LOCAL_GEN1_ANCHOR / "best_model.pt"
    _baseline_path = LOCAL_GEN1_ANCHOR / "best_deploy.pt"
    _ref_anchor_path = LOCAL_GEN1_ANCHOR / "best_deploy.pt"
else:
    _bc_init_path = LOCAL_EXPORTS / "v4_bc_init.pt"
    _baseline_path = LOCAL_EXPORTS / "v4_bc_deploy.pt"
    _ref_anchor_path = None

rl_cmd = [
    sys.executable,
    "-u",
    str(RL_SCRIPT),
    "--preset",
    str(RUN_MODE),
    "--bc-init",
    str(_bc_init_path),
    "--hco-avg",
    str(LOCAL_EXPORTS / "v4_hco_room_avg_deploy.pt"),
    "--hco-winner",
    str(LOCAL_EXPORTS / "v4_hco_winner_deploy.pt"),
    "--baseline",
    str(_baseline_path),
    "--work-dir",
    str(WORK_DIR),
    "--drive-dir",
    str(DRIVE_RL_DIR),
    "--backend",
    str(BACKEND),
    "--num-workers",
    str(NUM_WORKERS),
    "--eval-workers",
    str(EVAL_WORKERS),
    "--save-every-minutes",
    str(SAVE_EVERY_MINUTES),
    "--fabledan-weights",
    str(FABLE_WEIGHTS),
    "--fabledan-source",
    str(FABLE_SOURCE),
    "--canary-path",
    str(CANARY_PATH),
    "--eval-blind",
    "--blind-path",
    str(BLIND_47_PATH),
    "--manifest-path",
    str(DATA_MANIFEST_PATH),
    "--seed",
    str(SEED),
    "--resume",
]
if _ref_anchor_path is not None:
    rl_cmd.extend(["--ref-anchor", str(_ref_anchor_path)])
if IS_V45_LEAGUE_MODE:
    rl_cmd.extend(
        [
            "--league-opponents",
            str(_league_bot_paths["aggro"]),
            str(_league_bot_paths["control"]),
            str(_league_bot_paths["exploiter"]),
        ]
    )
    rl_cmd.extend(
        [
            "--league-partners",
            str(_league_bot_paths["aggro"]),
            str(_league_bot_paths["control"]),
        ]
    )
if BACKEND != "shm_gpu":
    rl_cmd.append("--no-eval-use-shm")
if STOP_AT_GAMES is not None:
    rl_cmd.extend(["--target-games", str(int(STOP_AT_GAMES))])

t_rl0 = time.perf_counter()
_launch_label = (
    "[Step 4B] DanKS v4.5-League PSRO Main Agent"
    if IS_V45_LEAGUE_MODE
    else "DanKS v4.5-Full / Wave 5 Rev 2 RL Training"
)
print(
    f"=== Launching Resumable {_launch_label} "
    f"(preset={RUN_MODE}, stop_at_games={STOP_AT_GAMES}, backend={BACKEND}) ===",
    flush=True,
)
run_streaming_subprocess(rl_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
elapsed_hr = (time.perf_counter() - t_rl0) / 3600.0
print(f"=== RL Session Completed Cleanly in {elapsed_hr:.2f} hours ===", flush=True)
"""

    cell5_code = """
# Cell 5: DanKS v4.5-League (PSRO Multi-Style League + FCP Partners + EMA Anchor) 实时遥测看板（4-Arena Composite、Logit/Calibration Watch、2x3 曲线）与 Go/No-Go 门控诊断仪
import json
from pathlib import Path

local_metrics = WORK_DIR / "rl_metrics.jsonl"
drive_metrics = DRIVE_RL_DIR / "rl_metrics.jsonl"
metrics_path = local_metrics if local_metrics.is_file() else drive_metrics


def _get_logit_l2(rec: dict):
    val = rec.get("logit_l2_loss")
    if val is None:
        val = rec.get("logit_l2")
    return None if val is None else float(val)


def _fmt_pct(val, digits: int = 2) -> str:
    if val is None:
        return "-"
    return f"{float(val) * 100.0:.{digits}f}%"


def _fmt_num(val, digits: int = 4) -> str:
    if val is None:
        return "-"
    return f"{float(val):.{digits}f}"


if not metrics_path.is_file():
    print(f"尚未生成 rl_metrics.jsonl（已检查 {local_metrics} 与 {drive_metrics}）。")
else:
    rows = [
        json.loads(line)
        for line in metrics_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"Loaded {len(rows)} rows from {metrics_path}")
    if not rows:
        print("Telemetry file is currently empty.")
    else:
        print("\\n=== Last 15 Updates ===")
        hdr = (
            f"{'Upd':>5} {'Games':>7} {'GPH':>7} {'LogL2':>7} {'O_OOS':>6} {'O_MC':>6} "
            f"{'V_EV':>6} {'Ent':>6} {'KL':>8} {'RKL':>7} {'RKL_C':>7} {'ActorLR':>9} {'SHMOv':>5} {'WD':<10}"
        )
        print(hdr)
        print("-" * len(hdr))
        for r in rows[-15:]:
            u_step = int(r["update_step"])
            gph_s = "-" if (u_step == 0 or r.get("games_per_hour") is None) else f"{float(r['games_per_hour']):.0f}"
            ll2_val = _get_logit_l2(r)
            ll2_s = "-" if (u_step == 0 or ll2_val is None) else f"{ll2_val:.4f}"
            oos_s = "-" if r.get("oracle_ev_pre") is None else f"{float(r['oracle_ev_pre']):.3f}"
            omc_s = "-" if r.get("oracle_ev_pre_mc") is None else f"{float(r['oracle_ev_pre_mc']):.3f}"
            vev_s = "-" if r.get("v_pub_ev") is None else f"{float(r['v_pub_ev']):.3f}"
            ent_s = "-" if r.get("norm_entropy") is None else f"{float(r['norm_entropy']):.3f}"
            kl_s = "-" if r.get("approx_kl") is None else f"{float(r['approx_kl']):.5f}"
            rkl_s = "-" if r.get("ref_kl") is None else f"{float(r['ref_kl']):.4f}"
            rklc_s = "-" if r.get("ref_kl_coef") is None else f"{float(r['ref_kl_coef']):.4f}"
            lr_s = "-" if r.get("actor_lr") is None else f"{float(r['actor_lr']):.2e}"
            shmov_s = "-" if r.get("shm_overflow_requests") is None else str(int(r["shm_overflow_requests"]))
            print(
                f"{u_step:>5d} {int(r['games_collected']):>7d} "
                f"{gph_s:>7} {ll2_s:>7} {oos_s:>6} {omc_s:>6} "
                f"{vev_s:>6} {ent_s:>6} {kl_s:>8} {rkl_s:>7} {rklc_s:>7} {lr_s:>9} {shmov_s:>5} "
                f"{str(r.get('watchdog_action') or ''):<10}"
            )

        eval_rows = [r for r in rows if (r.get("eval_wr") is not None or r.get("composite_score") is not None)]
        u0_eval_rows = [r for r in eval_rows if int(r.get("update_step", 0)) == 0]
        u0_row = u0_eval_rows[-1] if u0_eval_rows else None
        u0_eval_wr = float(u0_row["eval_wr"]) if (u0_row is not None and u0_row.get("eval_wr") is not None) else None
        u0_comp = float(u0_row["composite_score"]) if (u0_row is not None and u0_row.get("composite_score") is not None) else None
        post_u0_eval_rows = [r for r in eval_rows if int(r.get("update_step", 0)) > 0]

        print(f"\\n=== All Tier-1 Eval Checkpoints ({len(eval_rows)}, incl. u=0 baseline={len(u0_eval_rows)}) ===")
        for r in eval_rows:
            u_step = int(r["update_step"])
            ewr = r.get("eval_wr")
            ci = r.get("eval_wr_ci95") or ([ewr, ewr] if ewr is not None else [0.0, 0.0])
            comp_s = _fmt_pct(r.get("composite_score"))
            ewr_s = _fmt_pct(ewr)
            wf_s = _fmt_pct(r.get("wild_fabledan_wr"))
            tf_s = _fmt_pct(r.get("fabledan_wr"))
            base_s = _fmt_pct(r.get("baseline_wr"))
            can_s = _fmt_pct(r.get("canary_pass_rate"), 1)
            acr_bc_s = _fmt_num(r.get("acr_vs_bc"), 4)
            acr_d_raw = r.get("acr_delta") if r.get("acr_delta") is not None else r.get("action_change_rate")
            acr_d_s = _fmt_num(acr_d_raw, 4)
            ece_s = _fmt_num(r.get("blind_ece"), 4)
            bomb_s = _fmt_num(r.get("blind_bomb_rate"), 4)
            pass_s = _fmt_num(r.get("blind_pass_rate"), 4)
            nll_s = _fmt_num(r.get("blind_nll"), 4)
            u0_tag = " [u=0 BASELINE]" if u_step == 0 else ""
            print(
                f"  u={u_step:05d} games={int(r['games_collected']):>7d} | "
                f"composite_score={comp_s} | wild_wr={ewr_s} [{float(ci[0]) * 100.0:.1f}%, {float(ci[1]) * 100.0:.1f}%] | "
                f"wild_fabledan_wr={wf_s} | team_fabledan_wr={tf_s} | base_wr={base_s} | "
                f"canary={can_s} | saved_best={r.get('saved_best')}{u0_tag}"
            )
            print(
                f"                       | acr_vs_bc={acr_bc_s} acr_delta={acr_d_s} | "
                f"blind_ece={ece_s} blind_bomb_rate={bomb_s} blind_pass_rate={pass_s} blind_nll={nll_s}"
            )

        # 严格排除 u=0 起跑线与 warmup 步，计算真实更新统计与 Wave 5 Rev 2 Go/No-Go 门控
        update_rows = [r for r in rows if int(r.get("update_step", 0)) > 0]
        post_warmup_rows = [r for r in update_rows if not bool(r.get("in_critic_warmup", False))]

        # Gate 1: 吞吐（严格统计 update_step > 0 且非 warmup 步）
        gph_vals = [float(r["games_per_hour"]) for r in post_warmup_rows if r.get("games_per_hour") is not None]
        mean_gph = (sum(gph_vals) / len(gph_vals)) if gph_vals else None
        gate1 = (mean_gph is not None) and (mean_gph >= 10000.0)

        # Gate 2: 真实样本外 Critic EV（优先 oracle_ev_pre >= 0.35；旧日志回退 oracle_ev >= 0.45）
        tail_pw = post_warmup_rows[-5:]
        tail_oos_vals = [float(r["oracle_ev_pre"]) for r in tail_pw if r.get("oracle_ev_pre") is not None]
        tail_insample_vals = [float(r["oracle_ev"]) for r in tail_pw if r.get("oracle_ev") is not None]
        if tail_oos_vals:
            recent_ev = sum(tail_oos_vals) / len(tail_oos_vals)
            ev_thresh = 0.35
            ev_label = "OOS oracle_ev_pre >= 0.35"
            gate2 = recent_ev >= ev_thresh
        elif tail_insample_vals:
            recent_ev = sum(tail_insample_vals) / len(tail_insample_vals)
            ev_thresh = 0.45
            ev_label = "oracle_ev fallback >= 0.45"
            gate2 = recent_ev >= ev_thresh
        else:
            recent_ev = None
            ev_thresh = 0.35
            ev_label = "OOS oracle_ev_pre >= 0.35"
            gate2 = False

        # Gate 3: 策略健康（严格统计 update_step > 0 且非 warmup 步）
        post_warmup_ent_rows = [r for r in post_warmup_rows if r.get("norm_entropy") is not None]
        latest_ent = float(post_warmup_ent_rows[-1]["norm_entropy"]) if post_warmup_ent_rows else None
        any_halt = any(str(r.get("watchdog_action")) == "halt" for r in rows)
        gate3 = (latest_ent is not None) and (0.15 <= latest_ent <= 0.85) and (not any_halt)

        # Gate 4: 按 composite_score（旧日志回退 eval_wr）选取最佳 post-u0 checkpoint 并同点核验
        def _eval_rank_key(rec: dict) -> float:
            comp_v = rec.get("composite_score")
            if comp_v is not None:
                return float(comp_v)
            return float(rec.get("eval_wr") or 0.0)

        best_eval_row = max(post_u0_eval_rows, key=_eval_rank_key) if post_u0_eval_rows else None
        best_comp = (
            float(best_eval_row["composite_score"])
            if (best_eval_row is not None and best_eval_row.get("composite_score") is not None)
            else None
        )
        best_eval_wr = (
            float(best_eval_row["eval_wr"])
            if (best_eval_row is not None and best_eval_row.get("eval_wr") is not None)
            else None
        )
        best_eval_step = int(best_eval_row["update_step"]) if best_eval_row is not None else None
        best_row_wf_wr = (
            float(best_eval_row["wild_fabledan_wr"])
            if (best_eval_row is not None and best_eval_row.get("wild_fabledan_wr") is not None)
            else None
        )
        best_row_base_wr = (
            float(best_eval_row["baseline_wr"])
            if (best_eval_row is not None and best_eval_row.get("baseline_wr") is not None)
            else None
        )
        best_row_fable_wr = (
            float(best_eval_row["fabledan_wr"])
            if (best_eval_row is not None and best_eval_row.get("fabledan_wr") is not None)
            else None
        )
        best_row_canary = (
            float(best_eval_row["canary_pass_rate"])
            if (best_eval_row is not None and best_eval_row.get("canary_pass_rate") is not None)
            else None
        )
        base_vals = [float(r["baseline_wr"]) for r in post_u0_eval_rows if r.get("baseline_wr") is not None]
        peak_base_wr = max(base_vals, default=None)

        eval_wr_thresh = (u0_eval_wr + 0.03) if u0_eval_wr is not None else 0.53
        eval_wr_ok = (best_eval_wr is not None) and (best_eval_wr + 1e-9 >= eval_wr_thresh)
        base_wr_ok = (best_row_base_wr is not None) and (best_row_base_wr + 1e-9 >= 0.53)
        fable_wr_ok = True if best_row_fable_wr is None else (best_row_fable_wr + 1e-9 >= 0.52)
        gate4 = eval_wr_ok and base_wr_ok and fable_wr_ok

        def _tag(ok: bool) -> str:
            return "PASS" if ok else "FAIL"

        gph_disp = "WARMUP/N/A" if mean_gph is None else f"{mean_gph:,.0f}"
        ev_disp = "WARMUP/N/A" if recent_ev is None else f"{recent_ev:.4f}"
        ent_disp = "WARMUP/N/A" if latest_ent is None else f"{latest_ent:.4f}"
        u0_ewr_s = "N/A" if u0_eval_wr is None else f"{u0_eval_wr * 100.0:.2f}%"
        u0_comp_s = "N/A" if u0_comp is None else f"{u0_comp * 100.0:.2f}%"
        best_comp_s = "N/A" if best_comp is None else f"{best_comp * 100.0:.2f}%"
        best_ewr_s = "N/A" if best_eval_wr is None else f"{best_eval_wr * 100.0:.2f}%"
        best_wf_s = "N/A" if best_row_wf_wr is None else f"{best_row_wf_wr * 100.0:.2f}%"
        best_bwr_s = "N/A" if best_row_base_wr is None else f"{best_row_base_wr * 100.0:.2f}%"
        best_fwr_s = "N/A" if best_row_fable_wr is None else f"{best_row_fable_wr * 100.0:.2f}%"
        best_can_s = "N/A" if best_row_canary is None else f"{best_row_canary * 100.0:.1f}%"
        peak_bwr_s = "N/A" if peak_base_wr is None else f"{peak_base_wr * 100.0:.2f}%"
        step_disp = "-" if best_eval_step is None else f"u={best_eval_step:05d}"
        _active_mode = str(globals().get("RUN_MODE", "phase3_l4_v45_league_500k"))
        verdict_s = (
            f"GO -> Ready for full 500k ({_active_mode} / STOP_AT_GAMES = None)"
            if (gate1 and gate2 and gate3 and gate4)
            else "HOLD / INSPECT BEFORE FULL 500K"
        )

        print(
            f"\\n=== DanKS v4.5-League (PSRO Multi-Style League + FCP Partners + EMA Anchor) "
            f"Go/No-Go Gate Analyzer [{_active_mode}] ==="
        )
        print(f"  [1] Throughput (post-warmup mean_gph >= 10,000) : {_tag(gate1)} (mean_gph={gph_disp})")
        print(f"  [2] Critic EV ({ev_label:<26}): {_tag(gate2)} (recent_ev={ev_disp})")
        print(
            f"  [3] Policy Health (ent in [0.15,0.85] & !halt)  : {_tag(gate3)} "
            f"(latest_post_warmup_ent={ent_disp}, any_halt={any_halt})"
        )
        print(
            f"  [4] Strength (best post-u0 ckpt {step_disp})        : {_tag(gate4)} "
            f"(composite_score={best_comp_s} [u0={u0_comp_s}], eval_wr={best_ewr_s} vs thresh={eval_wr_thresh*100:.2f}% [u0={u0_ewr_s}], "
            f"wild_fabledan_wr={best_wf_s}, best_ckpt_base_wr={best_bwr_s} [>=53%], "
            f"best_ckpt_fable_wr={best_fwr_s} [>=52%], canary={best_can_s}, peak_base_wr={peak_bwr_s})"
        )
        print(f"  >>> OVERALL GATE VERDICT: {verdict_s}")

        # Wave 5 Style & Calibration Watch（10k/20k 早期 logit 尖锐化与风格漂移专项监控）
        latest_upd = update_rows[-1] if update_rows else None
        latest_eval = eval_rows[-1] if eval_rows else None
        total_shm_ov = sum(int(r.get("shm_overflow_requests") or 0) for r in rows)
        print("\\n=== Wave 5 Style & Calibration Watch ===")
        if latest_upd is not None:
            lu_ll2 = _fmt_num(_get_logit_l2(latest_upd), 4)
            lu_rkl = _fmt_num(latest_upd.get("ref_kl"), 4)
            lu_rev = _fmt_num(latest_upd.get("ref_kl_rev"), 4)
            lu_fwd = _fmt_num(latest_upd.get("ref_kl_fwd"), 4)
            lu_lr = "-" if latest_upd.get("actor_lr") is None else f"{float(latest_upd['actor_lr']):.2e}"
            print(
                f"  Latest Update (u={int(latest_upd['update_step']):05d}): "
                f"logit_l2={lu_ll2} | ref_kl={lu_rkl} (rev={lu_rev}, fwd={lu_fwd}) | "
                f"actor_lr={lu_lr} | total_shm_overflow={total_shm_ov}"
            )
        else:
            print(f"  Latest Update : N/A (total_shm_overflow={total_shm_ov})")
        if latest_eval is not None:
            print(
                f"  Latest Eval   (u={int(latest_eval['update_step']):05d}): "
                f"blind_ece={_fmt_num(latest_eval.get('blind_ece'), 4)} | "
                f"blind_bomb_rate={_fmt_num(latest_eval.get('blind_bomb_rate'), 4)} | "
                f"blind_pass_rate={_fmt_num(latest_eval.get('blind_pass_rate'), 4)} | "
                f"blind_nll={_fmt_num(latest_eval.get('blind_nll'), 4)} | "
                f"acr_vs_bc={_fmt_num(latest_eval.get('acr_vs_bc'), 4)}"
            )
        else:
            print("  Latest Eval   : N/A")
        if best_eval_row is not None:
            print(
                f"  Best Ckpt     (u={int(best_eval_row['update_step']):05d}): "
                f"logit_l2={_fmt_num(_get_logit_l2(best_eval_row), 4)} | "
                f"blind_ece={_fmt_num(best_eval_row.get('blind_ece'), 4)} | "
                f"blind_bomb_rate={_fmt_num(best_eval_row.get('blind_bomb_rate'), 4)} | "
                f"blind_pass_rate={_fmt_num(best_eval_row.get('blind_pass_rate'), 4)} | "
                f"acr_vs_bc={_fmt_num(best_eval_row.get('acr_vs_bc'), 4)}"
            )
        else:
            print("  Best Ckpt     : N/A")

        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))

            # (1) 4-Arena Win Rates + Single-Queue-Dominant composite_score (+ u=0 star)
            ax = axes[0, 0]
            if eval_rows:
                comp_pts = [
                    (int(r["games_collected"]), float(r["composite_score"]) * 100.0)
                    for r in eval_rows
                    if r.get("composite_score") is not None
                ]
                if comp_pts:
                    ax.plot([p[0] for p in comp_pts], [p[1] for p in comp_pts], marker="D", linewidth=2.2, color="black", label="Composite Score (%)")
                ew_pts = [r for r in eval_rows if r.get("eval_wr") is not None]
                if ew_pts:
                    ex = [int(r["games_collected"]) for r in ew_pts]
                    ey = [float(r["eval_wr"]) * 100.0 for r in ew_pts]
                    elo = [float((r.get("eval_wr_ci95") or [r["eval_wr"], r["eval_wr"]])[0]) * 100.0 for r in ew_pts]
                    ehi = [float((r.get("eval_wr_ci95") or [r["eval_wr"], r["eval_wr"]])[1]) * 100.0 for r in ew_pts]
                    ax.plot(ex, ey, marker="o", label="wild_vs_hco (%)")
                    ax.fill_between(ex, elo, ehi, alpha=0.14)
                wf_pts = [
                    (int(r["games_collected"]), float(r["wild_fabledan_wr"]) * 100.0)
                    for r in eval_rows
                    if r.get("wild_fabledan_wr") is not None
                ]
                if wf_pts:
                    ax.plot([p[0] for p in wf_pts], [p[1] for p in wf_pts], marker="v", linestyle="--", label="wild_vs_fabledan (%)")
                tf_pts = [
                    (int(r["games_collected"]), float(r["fabledan_wr"]) * 100.0)
                    for r in eval_rows
                    if r.get("fabledan_wr") is not None
                ]
                if tf_pts:
                    ax.plot([p[0] for p in tf_pts], [p[1] for p in tf_pts], marker="^", linestyle="-.", label="team_vs_fabledan (%)")
                b_pts = [
                    (int(r["games_collected"]), float(r["baseline_wr"]) * 100.0)
                    for r in eval_rows
                    if r.get("baseline_wr") is not None
                ]
                if b_pts:
                    ax.plot([p[0] for p in b_pts], [p[1] for p in b_pts], marker="s", linestyle=":", label="team_vs_baseline (%)")
                if u0_row is not None:
                    u0_y = u0_comp if u0_comp is not None else u0_eval_wr
                    if u0_y is not None:
                        ax.scatter(
                            [int(u0_row["games_collected"])],
                            [float(u0_y) * 100.0],
                            marker="*",
                            s=170,
                            zorder=6,
                            color="crimson",
                            label=f"u=0 Baseline ({float(u0_y) * 100.0:.1f}%)",
                        )
            ax.axhline(53.0, color="green", linestyle=":", alpha=0.75, label="53% BC Gate")
            ax.axhline(52.0, color="teal", linestyle=":", alpha=0.6, label="52% FableDan Floor")
            ax.set_title("4-Arena Win Rates & Composite Score (incl. u=0)")
            ax.set_xlabel("Games")
            ax.set_ylabel("Win Rate (%)")
            ax.legend(loc="best", fontsize=7)
            ax.grid(True, alpha=0.3)

            # (2) Honest Critic EV: oracle_ev_pre (OOS GAE), oracle_ev_pre_mc (OOS MC), v_pub_ev
            ax = axes[0, 1]
            oos_gae_pts = [(int(r["games_collected"]), float(r["oracle_ev_pre"])) for r in update_rows if r.get("oracle_ev_pre") is not None]
            oos_mc_pts = [(int(r["games_collected"]), float(r["oracle_ev_pre_mc"])) for r in update_rows if r.get("oracle_ev_pre_mc") is not None]
            vev_pts = [(int(r["games_collected"]), float(r["v_pub_ev"])) for r in update_rows if r.get("v_pub_ev") is not None]
            if oos_gae_pts:
                ax.plot([p[0] for p in oos_gae_pts], [p[1] for p in oos_gae_pts], label="Oracle OOS EV (vs GAE)")
            if oos_mc_pts:
                ax.plot([p[0] for p in oos_mc_pts], [p[1] for p in oos_mc_pts], linestyle="--", label="Oracle OOS EV (vs MC)")
            if not oos_gae_pts and not oos_mc_pts:
                legacy_ev_pts = [(int(r["games_collected"]), float(r["oracle_ev"])) for r in update_rows if r.get("oracle_ev") is not None]
                if legacy_ev_pts:
                    ax.plot([p[0] for p in legacy_ev_pts], [p[1] for p in legacy_ev_pts], label="Oracle EV (legacy)")
            if vev_pts:
                ax.plot([p[0] for p in vev_pts], [p[1] for p in vev_pts], linestyle=":", label="V_pub EV")
            ax.axhline(ev_thresh, color="green", linestyle=":", label=f"{ev_thresh:.2f} Gate")
            ax.set_title("Honest Critic EV (OOS GAE / OOS MC / V_pub)")
            ax.set_xlabel("Games")
            ax.set_ylabel("Explained Variance")
            ax.legend(loc="best", fontsize=7.5)
            ax.grid(True, alpha=0.3)

            # (3) Logit & Calibration Watch: logit_l2 (twin axis) + blind_ece, blind_bomb_rate, acr_vs_bc
            ax = axes[0, 2]
            ece_pts = [(int(r["games_collected"]), float(r["blind_ece"])) for r in eval_rows if r.get("blind_ece") is not None]
            bomb_pts = [(int(r["games_collected"]), float(r["blind_bomb_rate"])) for r in eval_rows if r.get("blind_bomb_rate") is not None]
            acr_pts = [(int(r["games_collected"]), float(r["acr_vs_bc"])) for r in eval_rows if r.get("acr_vs_bc") is not None]
            ll2_pts = [(int(r["games_collected"]), _get_logit_l2(r)) for r in update_rows if _get_logit_l2(r) is not None]
            lines_3 = []
            if ece_pts:
                lines_3.extend(ax.plot([p[0] for p in ece_pts], [p[1] for p in ece_pts], marker="o", color="tab:red", label="blind_ece"))
            if bomb_pts:
                lines_3.extend(ax.plot([p[0] for p in bomb_pts], [p[1] for p in bomb_pts], marker="s", color="tab:orange", linestyle="--", label="blind_bomb_rate"))
            if acr_pts:
                lines_3.extend(ax.plot([p[0] for p in acr_pts], [p[1] for p in acr_pts], marker="^", color="tab:blue", linestyle="-.", label="acr_vs_bc"))
            ax.set_title("Logit & Calibration Watch (logit_l2 / ECE / Bomb / ACR)")
            ax.set_xlabel("Games")
            ax.set_ylabel("ECE / Rate / ACR")
            ax.grid(True, alpha=0.3)
            ax_ll2 = ax.twinx()
            if ll2_pts:
                lines_3.extend(ax_ll2.plot([p[0] for p in ll2_pts], [p[1] for p in ll2_pts], color="tab:purple", alpha=0.75, label="logit_l2"))
            ax_ll2.set_ylabel("logit_l2_loss", color="tab:purple")
            if lines_3:
                ax.legend(lines_3, [ln.get_label() for ln in lines_3], loc="best", fontsize=7)

            # (4) Policy Entropy (post-warmup) & ref_kl (rev / fwd / total)
            ax = axes[1, 0]
            ent_pts = [(int(r["games_collected"]), float(r["norm_entropy"])) for r in post_warmup_ent_rows]
            lines_4 = []
            if ent_pts:
                lines_4.extend(ax.plot([p[0] for p in ent_pts], [p[1] for p in ent_pts], color="tab:purple", label="norm_entropy"))
            ax.axhspan(0.15, 0.85, color="green", alpha=0.08)
            ax.set_title("Policy Entropy & Bidirectional Ref-KL (rev / fwd)")
            ax.set_xlabel("Games")
            ax.set_ylabel("Norm Entropy", color="tab:purple")
            ax.grid(True, alpha=0.3)
            ax_kl = ax.twinx()
            rkl_pts = [(int(r["games_collected"]), float(r["ref_kl"])) for r in update_rows if r.get("ref_kl") is not None]
            rev_pts = [(int(r["games_collected"]), float(r["ref_kl_rev"])) for r in update_rows if r.get("ref_kl_rev") is not None]
            fwd_pts = [(int(r["games_collected"]), float(r["ref_kl_fwd"])) for r in update_rows if r.get("ref_kl_fwd") is not None]
            if rkl_pts:
                lines_4.extend(ax_kl.plot([p[0] for p in rkl_pts], [p[1] for p in rkl_pts], color="tab:brown", label="ref_kl"))
            if rev_pts:
                lines_4.extend(ax_kl.plot([p[0] for p in rev_pts], [p[1] for p in rev_pts], color="tab:cyan", linestyle="--", alpha=0.8, label="ref_kl_rev"))
            if fwd_pts:
                lines_4.extend(ax_kl.plot([p[0] for p in fwd_pts], [p[1] for p in fwd_pts], color="tab:olive", linestyle=":", alpha=0.9, label="ref_kl_fwd"))
            ax_kl.set_ylabel("Ref-KL", color="tab:brown")
            if lines_4:
                ax.legend(lines_4, [ln.get_label() for ln in lines_4], loc="best", fontsize=7)

            # (5) Throughput (games_per_hour) + actor_lr schedule
            ax = axes[1, 1]
            gph_pts = [(int(r["games_collected"]), float(r["games_per_hour"])) for r in update_rows if r.get("games_per_hour") is not None]
            lr_pts = [(int(r["games_collected"]), float(r["actor_lr"])) for r in update_rows if r.get("actor_lr") is not None]
            lines_5 = []
            if gph_pts:
                lines_5.extend(ax.plot([p[0] for p in gph_pts], [p[1] for p in gph_pts], color="tab:orange", label="games_per_hour"))
            ax.axhline(10000.0, color="green", linestyle=":", alpha=0.75)
            ax.set_title("Throughput (Games/Hour) & Actor LR Schedule")
            ax.set_xlabel("Games")
            ax.set_ylabel("Games / Hour", color="tab:orange")
            ax.grid(True, alpha=0.3)
            ax_lr = ax.twinx()
            if lr_pts:
                lines_5.extend(ax_lr.plot([p[0] for p in lr_pts], [p[1] for p in lr_pts], color="tab:blue", linestyle="--", label="actor_lr"))
            ax_lr.set_ylabel("actor_lr", color="tab:blue")
            ax_lr.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
            if lines_5:
                ax.legend(lines_5, [ln.get_label() for ln in lines_5], loc="best", fontsize=7.5)

            # (6) Blind-47 Style & NLL Watch (blind_pass_rate, blind_top1_acc, blind_nll)
            ax = axes[1, 2]
            pass_pts = [(int(r["games_collected"]), float(r["blind_pass_rate"])) for r in eval_rows if r.get("blind_pass_rate") is not None]
            top1_pts = [(int(r["games_collected"]), float(r["blind_top1_acc"])) for r in eval_rows if r.get("blind_top1_acc") is not None]
            nll_pts = [(int(r["games_collected"]), float(r["blind_nll"])) for r in eval_rows if r.get("blind_nll") is not None]
            lines_6 = []
            if pass_pts:
                lines_6.extend(ax.plot([p[0] for p in pass_pts], [p[1] for p in pass_pts], marker="o", color="tab:green", label="blind_pass_rate"))
            if top1_pts:
                lines_6.extend(ax.plot([p[0] for p in top1_pts], [p[1] for p in top1_pts], marker="s", color="tab:blue", linestyle="--", label="blind_top1_acc"))
            ax.set_title("Blind-47 Style & NLL Watch (Pass / Top1 / NLL)")
            ax.set_xlabel("Games")
            ax.set_ylabel("Rate / Accuracy")
            ax.grid(True, alpha=0.3)
            ax_nll = ax.twinx()
            if nll_pts:
                lines_6.extend(ax_nll.plot([p[0] for p in nll_pts], [p[1] for p in nll_pts], marker="^", color="tab:red", linestyle=":", label="blind_nll"))
            ax_nll.set_ylabel("blind_nll", color="tab:red")
            if lines_6:
                ax.legend(lines_6, [ln.get_label() for ln in lines_6], loc="best", fontsize=7.5)

            plt.tight_layout()
            plt.show()
            plt.close(fig)
        except ImportError:
            print("matplotlib 未安装，跳过绘图（上方表格已包含完整指标）。")
"""

    cell6_code = """
# Cell 6: Google Drive 里程碑资产盘点 & 本地离线 Tier-2（v4 vs v3 u000050 + NewRet-v3）命令生成器
from datetime import datetime, timezone
from pathlib import Path

print(f"=== Google Drive RL Artifacts Inventory ({DRIVE_RL_DIR}) ===")
key_files = (
    "best_deploy.pt",
    "best_model.pt",
    "final_deploy.pt",
    "best_meta.json",
    "halt_diagnostics.json",
    "rl_metrics.jsonl",
)
for fname in key_files:
    p = DRIVE_RL_DIR / fname
    if p.is_file():
        st = p.stat()
        ts = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"  [FOUND] {fname:<24} | {st.st_size / (1024**2):>7.2f} MB | {ts}")
    else:
        print(f"  [NONE]  {fname:<24}")

if globals().get("IS_V45_LEAGUE_MODE") and "DRIVE_LEAGUE_BOTS_DIR" in globals():
    _league_drive_dir = Path(globals()["DRIVE_LEAGUE_BOTS_DIR"])
    print(f"\\n=== League Style Bots Inventory ({_league_drive_dir}) ===")
    for _style in ("aggro", "control", "exploiter"):
        _bp = _league_drive_dir / _style / "final_deploy.pt"
        if _bp.is_file():
            st = _bp.stat()
            ts = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            print(f"  [FOUND] {_style + '/final_deploy.pt':<24} | {st.st_size / (1024**2):>7.2f} MB | {ts}")
        else:
            print(f"  [NONE]  {_style + '/final_deploy.pt':<24}")

milestones_dir = DRIVE_RL_DIR / "milestones"
if milestones_dir.is_dir():
    ms_files = sorted(milestones_dir.glob("*.pt"))
    print(f"\\nMilestones ({len(ms_files)}):")
    for mf in ms_files:
        st = mf.stat()
        ts = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"  - {mf.name:<32} | {st.st_size / (1024**2):>7.2f} MB | {ts}")
else:
    print("\\nMilestones (0): 目录尚未创建。")

# 严禁在 Colab GPU 上运行 NewRet-v3！仅生成供本地 Windows 多核 CPU 复制粘贴的离线命令。
local_ckpt_placeholder = f"d:\\\\project\\\\DanKS\\\\runs\\\\colab_v4_l4\\\\{RUN_MODE}_best_deploy.pt"
# 只读基准权重: Guance 官方 catalog 中的真实 v3 u000050 + NewRet-v3 权重 (SHA-256: 110a573c...35edf73)
v3_ckpt_default = (
    "D:\\\\project\\\\guance\\\\local_data\\\\models\\\\catalog\\\\"
    "danks-v3-newretv3-hco-u000050\\\\weights\\\\newretv3_hco_u000050.pt"
)
tier2_out_json = f"d:\\\\project\\\\DanKS\\\\runs\\\\colab_v4_l4\\\\tier2_{RUN_MODE}_vs_v3_u000050_2000g.json"

ps_snippet = (
    "# 1) 先将 Google Drive 中的 best_deploy.pt 下载到本地路径:\\n"
    f"#    {local_ckpt_placeholder}\\n"
    "# 2) 在本地 Windows PowerShell 5.1 中执行 2,000 局镜像 Tier-2 晋级赛 (n_pairs=1000, 多核 CPU):\\n"
    "#    默认对手为只读 v3 u000050 (Guance catalog); 可选替代对手:\\n"
    "#      - v3 u000020 (只读): D:\\\\project\\\\guance\\\\local_data\\\\models\\\\catalog\\\\danks-v3-newretv3-hco-u000020\\\\weights\\\\newretv3_hco_u000020.pt\\n"
    "#      - 仓库回退权重:     d:\\\\project\\\\DanKS\\\\checkpoints\\\\top10_selector_v3_online.pt\\n"
    "$env:PYTHONPATH = 'd:\\\\project\\\\DanKS\\\\versions\\\\v4;d:\\\\project\\\\DanKS'\\n"
    "$env:OMP_NUM_THREADS = '1'\\n"
    "$env:MKL_NUM_THREADS = '1'\\n"
    "$code = @'\\n"
    "import json, pathlib\\n"
    "from DanKS_v4.rl.eval_arena import run_tier2_local_v3_duel\\n"
    "if __name__ == '__main__':\\n"
    "    res = run_tier2_local_v3_duel(\\n"
    f"        v4_deploy_ckpt=r'{local_ckpt_placeholder}',\\n"
    f"        v3_ckpt=r'{v3_ckpt_default}',\\n"
    "        n_pairs=1000,\\n"
    "        num_workers=8,\\n"
    "    )\\n"
    f"    out = pathlib.Path(r'{tier2_out_json}')\\n"
    "    out.parent.mkdir(parents=True, exist_ok=True)\\n"
    "    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding='utf-8')\\n"
    "    print(json.dumps(res['duel'], indent=2, ensure_ascii=False))\\n"
    "'@; d:\\\\project\\\\DanKS\\\\.venv_cuda\\\\Scripts\\\\python.exe -c $code"
)

print("\\n" + "=" * 78)
print("LOCAL WINDOWS OFFLINE TIER-2 PROMOTION DUEL (2,000 MIRRORED GAMES vs v3 u000050 + NewRet-v3)")
print("NOTE: DO NOT RUN THIS IN COLAB GPU! Copy & paste into your local Windows PowerShell:")
print("=" * 78)
print(ps_snippet)
"""

    cells = [
        _md_cell("rl-title", title_md),
        _code_cell("rl-cell-1-mount-config", cell1_code),
        _code_cell("rl-cell-2-hardware-stage", cell2_code),
        _code_cell("rl-cell-2b-native-build", cell2b_code),
        _code_cell("rl-cell-2c-optional-sanitizer-preflight", cell2c_code),
        _code_cell("rl-cell-3-optional-smoke", cell3_code),
        _code_cell("rl-cell-4-run-rl", cell4_code),
        _code_cell("rl-cell-5-telemetry-gate", cell5_code),
        _code_cell("rl-cell-6-inventory-tier2-cmd", cell6_code),
    ]
    return _wrap_notebook(RL_NOTEBOOK_NAME, cells)


def build_v46_counterfactual_pi_notebook() -> dict[str, Any]:
    """Build Notebook C: DanKS v4.6 Iterative Unbiased Policy-Baseline Counterfactual PI (T4/L4)."""
    title_md = """# DanKS v4.6 — 迭代式无偏策略基线反事实强化 & 5 维防回归门禁（Colab T4 / L4 一键版）

- **架构铁律**：**100% 纯零搜索端到端神经策略**（`danks_v4_schema_v2` 9.15M 骨架，**零 `NewRet` / 零推理期搜索 / 零手工奖励惩罚**）。
- **核心算法**：在 C++20 引擎里跨**异构对手/队友池**（`u=199` / `HCO-BC 人类克隆` / `control_30k` / `aggro_30k` / `league_100k` / `FableDan`）采样新鲜高杠杆局面，执行严格同牌局 `M=1` CRN 反事实推演，用**无偏策略期望基线 Mirror Descent**（$V_{\\pi_0}(s)=\\sum \\tilde{\\pi}_0(c_j) Q(s,c_j)$，**严格 `epochs=1` 单遍在线 Robbins-Monro 更新**）迭代提升策略。
- **防“治好 A 坏了 B”硬门禁（双通道进步 + 4 项硬防退化）**：每轮结束强制经过 **5 维帕累托防回归门禁**（双通道进度：镜像 H2H 显著胜出 OR 异构 1v3 显著大涨且 H2H 不退化；同时死守强/弱牌 4 档保护、异构队友+FableDan 底线、Blind-47 NLL 与早炸红线、Canary-9 零退化），并自动扫 **Model Soup (`1.0 / 0.50 / 0.75 / 0.25`)**；未晋升也会自动留底 `iter_XX_best_cand.pt`。
- **断线续训**：全部进度、指标与权重每轮原子镜像至 `MyDrive/danks_v4/cf_pi_v46_r2`，断线后直接重跑 Cell 1 -> Cell 4 自动续跑。
"""

    cell1_code = """
# Cell 1: 挂载 Google Drive 与 DanKS v4.6 反事实强化核心参数配置
import os
from pathlib import Path

try:
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError("请在 Google Colab 环境中运行此 Notebook。") from exc

drive.mount("/content/drive", force_remount=False)

# ===== 核心训练规模配置（本地 RTX 3050 Ti 已验证 8,000 状态 1 遍以 p=99.0% 击败 u=199）=====
NUM_ITERS = 4               # 迭代策略提升轮数（每轮过 5 维门禁后自动晋升基座）
STATES_PER_ITER = 25_000    # 每轮全新平衡 6 房间 CRN 状态数（4 轮共 100,000 新鲜状态，L4 约 15-20 分钟/轮）
K_CANDS = 6                 # 每状态零启发式神经候选动作数
ETA = 4.0                   # 无偏 Mirror Descent 步长（本地验证最优值）
MIN_ETA = 1.5               # 门禁未通过时的自适应退避下限
KL_BETA = 0.06              # 相对上一轮冠军的双向 KL 信任域权重
ANCHOR_KL_BETA = 0.02       # 相对原始冻结锚点 u=199 的防漂移 KL 锚定权重
ANC_WEIGHT = 0.40           # 非候选动作 Logit 锚定权重
LR = 3.0e-5                 # AdamW 学习率
EPOCHS = 1                  # 严格单遍 Robbins-Monro 在线更新（防 M=1 噪声过拟合）
BATCH_SIZE = 64
PARALLEL_GAMES = 192        # 并发主机对局数（T4/L4 推荐 192-256）
FLUSH_BRANCHES = 1024       # 批量 CRN 分支推理冲刷大小
CHUNK_SIZE = 256            # 单次 GPU forward batch 大小

# ===== 5 维防回归验收门禁规模（双通道进步 + 4 项硬防退化）=====
EVAL_H2H_PAIRS = 500        # Gate 1: 1,000 局镜像配对 H2H vs 上一轮冠军
EVAL_HET_PER_ARCH = 250     # Gate 2 & 3: 每种异构队友房间 250 局 CRN（共 1,000 局）
EVAL_FABLE_PAIRS = 250      # Gate 3: 500 局镜像 2v2 vs FableDan 底线保护
MIN_H2H_BEAN_EV = 0.03      # 通道 A: 镜像 H2H 胜出下限
MIN_H2H_P = 0.85            # 通道 A: 镜像 H2H 置信度下限
MIN_H2H_NONREG = -0.02      # 通道 B: 异构大涨时镜像 H2H 绝不退化底线
MIN_HET_PROMOTE_EV = 0.05   # 通道 B: 异构实战显著晋升下限
MIN_HET_PROMOTE_P = 0.90    # 通道 B: 异构实战置信度下限
MAX_NLL_DRIFT = 0.08
MAX_CONSECUTIVE_REJECTS = 2
SEED = 20261210

# ===== 路径路由（独立输出目录 cf_pi_v46_r2，保留历史 cf_pi_v46_prod 记录且干净从 Iter 1 起跑）=====
DRIVE_ROOT = Path("/content/drive/MyDrive/danks_v4")
BUNDLE_ZIP = DRIVE_ROOT / "danks_v4_colab_l4_bundle.zip"
LOCAL_BUNDLE = Path("/content/danks_v4_bundle")

DRIVE_BASE_CKPT = DRIVE_ROOT / "rl_phase3_v45_prod" / "best_deploy.pt"
DRIVE_HCO_BC_CKPT = DRIVE_ROOT / "phase2_v45" / "exports" / "v4_hco_winner_deploy.pt"
DRIVE_CTRL_CKPT = DRIVE_ROOT / "league_v45_bots" / "control" / "final_deploy.pt"
DRIVE_AGGRO_CKPT = DRIVE_ROOT / "league_v45_bots" / "aggro" / "final_deploy.pt"
DRIVE_LEAGUE_DIR = DRIVE_ROOT / "rl_phase3_v45_league_prod"
DRIVE_LEAGUE_CKPT = (
    DRIVE_LEAGUE_DIR / "final_deploy.pt"
    if (DRIVE_LEAGUE_DIR / "final_deploy.pt").is_file()
    else DRIVE_LEAGUE_DIR / "best_deploy.pt"
)

DRIVE_OUT_DIR = DRIVE_ROOT / "cf_pi_v46_r2"
WORK_DIR = Path("/content/danks_v4_work/cf_pi_v46_r2")
LOCAL_REFS_DIR = Path("/content/danks_v4_work/v46_refs")

if not BUNDLE_ZIP.is_file():
    raise FileNotFoundError(f"未在 Google Drive 找到数据包: {BUNDLE_ZIP}")
if not DRIVE_BASE_CKPT.is_file():
    raise FileNotFoundError(f"未找到基础冠军权重 u=199: {DRIVE_BASE_CKPT}")

WORK_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_REFS_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_OUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"NUM_ITERS={NUM_ITERS} x STATES_PER_ITER={STATES_PER_ITER:,} (total={NUM_ITERS * STATES_PER_ITER:,}) | EPOCHS={EPOCHS} | ETA={ETA}")
print(f"BASE_CKPT  : {DRIVE_BASE_CKPT}")
print(f"WORK_DIR   : {WORK_DIR}")
print(f"DRIVE_OUT  : {DRIVE_OUT_DIR}")
"""

    cell2_code = f"""
# Cell 2: 核验 GPU、全量 SHA-256 校验 Bundle 并暂存所有异构参考权重到本地 SSD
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

if not torch.cuda.is_available():
    raise RuntimeError("未检测到 CUDA GPU！请点击右上角 更改运行时类型 -> 选择 T4 High-RAM 或 L4 GPU。")

props = torch.cuda.get_device_properties(0)
cap = torch.cuda.get_device_capability(0)
vram_gb = props.total_memory / (1024.0 ** 3)
print(f"Python: {{sys.version.split()[0]}} | PyTorch: {{torch.__version__}}")
print(f"GPU   : {{props.name}} (sm_{{cap[0]}}{{cap[1]}}) | VRAM: {{vram_gb:.2f}} GB")

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# 1. 解压前红线审计 + 全量 SHA-256 校验 Bundle
LOCAL_ZIP = Path("/content/danks_v4_colab_l4_bundle.zip")
t0 = time.perf_counter()
shutil.copy2(BUNDLE_ZIP, LOCAL_ZIP)
verify_zip_before_extract(LOCAL_ZIP)

if LOCAL_BUNDLE.exists():
    shutil.rmtree(LOCAL_BUNDLE)
LOCAL_BUNDLE.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(LOCAL_ZIP, mode="r") as zf:
    zf.extractall(LOCAL_BUNDLE)
verify_report = verify_extracted_bundle(LOCAL_BUNDLE)
print(f"Bundle verified OK in {{time.perf_counter() - t0:.1f}}s | files={{verify_report['file_count']}}")

# 2. 暂存基础冠军 u=199 与所有可用异构陪练权重到本地 SSD（绝不直接从 Drive FUSE 读取）
LOCAL_BASE_CKPT = LOCAL_REFS_DIR / "base_u199_deploy.pt"
shutil.copy2(DRIVE_BASE_CKPT, LOCAL_BASE_CKPT)
print(f"  [REQUIRED] base_u199 -> {{LOCAL_BASE_CKPT}} ({{LOCAL_BASE_CKPT.stat().st_size / (1024**2):.2f}} MB)")

OPTIONAL_REFS = {{
    "hco_bc": DRIVE_HCO_BC_CKPT,
    "control": DRIVE_CTRL_CKPT,
    "aggro": DRIVE_AGGRO_CKPT,
    "league": DRIVE_LEAGUE_CKPT,
}}
STAGED_REFS = {{}}
for ref_name, src_p in OPTIONAL_REFS.items():
    if src_p.is_file() and src_p.stat().st_size > 0:
        dst_p = LOCAL_REFS_DIR / f"{{ref_name}}_deploy.pt"
        shutil.copy2(src_p, dst_p)
        STAGED_REFS[ref_name] = dst_p
        print(f"  [STAGED]   {{ref_name:<8}} -> {{dst_p}} ({{dst_p.stat().st_size / (1024**2):.2f}} MB)")
    else:
        print(f"  [OPTIONAL] {{ref_name:<8}} not found at {{src_p}} (skipped cleanly)")

V4_CODE_ROOT = LOCAL_BUNDLE / "versions" / "v4"
CANARY_PATH = V4_CODE_ROOT / "data_clean" / "canary_9_cases.json"
BLIND_47_PATH = V4_CODE_ROOT / "data_clean" / "room_blind_test_47.jsonl"
DATA_MANIFEST_PATH = V4_CODE_ROOT / "data_clean" / "data_manifest.json"
FABLE_WEIGHTS = LOCAL_BUNDLE / "external" / "fabledan_weights.npz"
CF_PI_SCRIPT = V4_CODE_ROOT / "DanKS_v4" / "rl" / "train_counterfactual_pi.py"

for lbl, p in (
    ("CF_PI_SCRIPT", CF_PI_SCRIPT),
    ("CANARY_PATH", CANARY_PATH),
    ("BLIND_47_PATH", BLIND_47_PATH),
    ("DATA_MANIFEST_PATH", DATA_MANIFEST_PATH),
    ("FABLE_WEIGHTS", FABLE_WEIGHTS),
):
    if not p.is_file() or p.stat().st_size <= 0:
        raise FileNotFoundError(f"缺少必需资产 {{lbl}}: {{p}}")

for p_str in (str(V4_CODE_ROOT), str(LOCAL_BUNDLE)):
    if p_str not in sys.path:
        sys.path.insert(0, p_str)

import guandan
import DanKS_v4
from DanKS_v4.rl.env_v4 import fabledan_assets_available

assert not (LOCAL_BUNDLE / "versions" / "v3").exists(), "FORBIDDEN: versions/v3 detected in bundle!"
assert str(Path(DanKS_v4.__file__).resolve()).startswith(str(LOCAL_BUNDLE.resolve()))
assert str(Path(guandan.__file__).resolve()).startswith(str(LOCAL_BUNDLE.resolve()))
assert fabledan_assets_available(
    weights_path=FABLE_WEIGHTS, source_dir=LOCAL_BUNDLE / "external"
), "FableDan assets unavailable inside extracted bundle!"
bad_mods = [m for m in sys.modules if m == "DanKS" or m.startswith("DanKS.") or "newret" in m.lower()]
assert not bad_mods, f"Forbidden v3/NewRet modules loaded: {{bad_mods}}"
print("All v4.6 assets & heterogeneous reference pool verified OK | ZERO versions/v3")
"""

    cell2b_code = _make_native_build_cell_snippet("Cell 2b")

    cell3_code = f"""
# Cell 3: 启动 DanKS v4.6 迭代式无偏反事实强化 + 5 维防回归门禁（支持 --resume 断线续跑）
import os
import signal
import subprocess
import sys
from pathlib import Path
{_make_stream_subprocess_snippet()}

SUBPROC_ENV = os.environ.copy()
SUBPROC_ENV["OMP_NUM_THREADS"] = "1"
SUBPROC_ENV["MKL_NUM_THREADS"] = "1"
SUBPROC_ENV["OPENBLAS_NUM_THREADS"] = "1"
SUBPROC_ENV["NUMEXPR_NUM_THREADS"] = "1"
SUBPROC_ENV["PYTHONUNBUFFERED"] = "1"
SUBPROC_ENV["PYTHONPATH"] = os.pathsep.join([str(V4_CODE_ROOT), str(LOCAL_BUNDLE)])
SUBPROC_ENV["DANKS_V4_NATIVE_DIR"] = os.environ.get(
    "DANKS_V4_NATIVE_DIR", "/content/danks_v4_work/native_v4"
)

cf_pi_cmd = [
    sys.executable,
    "-u",
    str(CF_PI_SCRIPT),
    "--base-ckpt", str(LOCAL_BASE_CKPT),
    "--work-dir", str(WORK_DIR),
    "--drive-dir", str(DRIVE_OUT_DIR),
    "--fabledan-weights", str(FABLE_WEIGHTS),
    "--canary-path", str(CANARY_PATH),
    "--blind-path", str(BLIND_47_PATH),
    "--manifest-path", str(DATA_MANIFEST_PATH),
    "--num-iters", str(NUM_ITERS),
    "--states-per-iter", str(STATES_PER_ITER),
    "--k-cands", str(K_CANDS),
    "--parallel-games", str(PARALLEL_GAMES),
    "--flush-branches", str(FLUSH_BRANCHES),
    "--chunk-size", str(CHUNK_SIZE),
    "--eta", str(ETA),
    "--min-eta", str(MIN_ETA),
    "--kl-beta", str(KL_BETA),
    "--anchor-kl-beta", str(ANCHOR_KL_BETA),
    "--anc-weight", str(ANC_WEIGHT),
    "--lr", str(LR),
    "--epochs", str(EPOCHS),
    "--batch-size", str(BATCH_SIZE),
    "--eval-h2h-pairs", str(EVAL_H2H_PAIRS),
    "--eval-het-per-arch", str(EVAL_HET_PER_ARCH),
    "--eval-fable-pairs", str(EVAL_FABLE_PAIRS),
    "--min-h2h-bean-ev", str(MIN_H2H_BEAN_EV),
    "--min-h2h-p", str(MIN_H2H_P),
    "--min-h2h-nonreg", str(MIN_H2H_NONREG),
    "--min-het-promote-ev", str(MIN_HET_PROMOTE_EV),
    "--min-het-promote-p", str(MIN_HET_PROMOTE_P),
    "--max-nll-drift", str(MAX_NLL_DRIFT),
    "--max-consecutive-rejects", str(MAX_CONSECUTIVE_REJECTS),
    "--device", "cuda",
    "--amp-dtype", "auto",
    "--seed", str(SEED),
    "--resume",
]

if "control" in STAGED_REFS:
    cf_pi_cmd.extend(["--control-ckpt", str(STAGED_REFS["control"])])
if "aggro" in STAGED_REFS:
    cf_pi_cmd.extend(["--aggro-ckpt", str(STAGED_REFS["aggro"])])
if "league" in STAGED_REFS:
    cf_pi_cmd.extend(["--league-ckpt", str(STAGED_REFS["league"])])
if "hco_bc" in STAGED_REFS:
    cf_pi_cmd.extend(["--hco-bc-ckpt", str(STAGED_REFS["hco_bc"])])

print("=== Launching DanKS v4.6 Iterative Unbiased Counterfactual Policy Improvement ===")
run_streaming_subprocess(cf_pi_cmd, cwd=LOCAL_BUNDLE, env=SUBPROC_ENV)
print("=== DanKS v4.6 Training & 5-Gate Pareto Acceptance Finished ===")
"""

    cell4_code = """
# Cell 4: 逐轮 5 维防回归门禁战报汇总（H2H / 4 档牌力 / 异构队友 / FableDan / 战术体检 / Canary-9）
import json
from pathlib import Path

metrics_file = WORK_DIR / "cf_pi_metrics.jsonl"
if not metrics_file.is_file():
    metrics_file = DRIVE_OUT_DIR / "cf_pi_metrics.jsonl"

if not metrics_file.is_file():
    print("尚未找到 cf_pi_metrics.jsonl，请先运行 Cell 3。")
else:
    rows = [json.loads(ln) for ln in metrics_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    print(f"=== DanKS v4.6 Iteration Summary ({len(rows)} iterations) ===")
    for r in rows:
        ev = r["chosen_eval"]
        h1 = ev["h2h_vs_prev"]
        ha = ev["h2h_vs_anchor"]
        ho = ev["het_overall"]
        fb = ev.get("fable_2v2")
        b47 = ev["blind_47"]
        tm = ev["in_game_telem"]
        cn = ev["canary"]
        status = f"PROMOTED(a={r['chosen_alpha']})" if r["promoted"] else "REJECTED"
        fb_str = f"Fable={fb['wr']:.1f}%({fb['bean_ev']:+.2f})" if fb else "Fable=N/A"
        print(
            f"Iter {r['iter']:02d} [{status:16s}] eta={r['eta_used']:.2f} ({r['iter_elapsed_s']:.0f}s) | "
            f"vsPrev={h1['wr']*100:.2f}%({h1['bean_ev']:+.3f},p={h1['p_gt_zero']*100:.0f}%) | "
            f"vsU199={ha['wr']*100:.2f}%({ha['bean_ev']:+.3f}) | "
            f"Het1v3={ho['wr']:.2f}%({ho['delta_anchor']:+.3f} vs u199, p={ho.get('p_gt_zero_prev', 0):.0f}%) | {fb_str} | "
            f"NLL={b47['mc_nll']} Top1={b47['mc_top1']}% EB={tm['eb_rate']}% FL_Str={tm['fl_straight']}% | "
            f"Canary={cn['passed']}/{cn['total']} | GATES={ev['gates']}"
        )
        bk = ev.get("het_by_bucket") or {}
        if bk:
            bk_s = " | ".join(
                f"{k}:{v['bean_ev']:+.2f}(dPrev={v['delta_prev']:+.2f},dAnc={v['delta_anchor']:+.2f})"
                for k, v in bk.items()
            )
            print(f"    Buckets: {bk_s}")
"""

    cell5_code = """
# Cell 5: Google Drive 产出资产盘点 & 本地 Windows Tier-2（v4.6 vs v3 u000050 + NewRet-v3）命令生成器
from datetime import datetime, timezone
from pathlib import Path

print(f"=== Google Drive v4.6 Artifacts Inventory ({DRIVE_OUT_DIR}) ===")
for p in sorted(DRIVE_OUT_DIR.glob("*")):
    if p.is_file():
        st = p.stat()
        ts = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        print(f"  [FOUND] {p.name:<28} | {st.st_size / (1024**2):>7.2f} MB | {ts}")

local_ckpt = "d:\\\\project\\\\DanKS\\\\runs\\\\v46_cf_pi_eval\\\\v46_best_deploy.pt"
v3_ckpt = (
    "D:\\\\project\\\\guance\\\\local_data\\\\models\\\\catalog\\\\"
    "danks-v3-newretv3-hco-u000050\\\\weights\\\\newretv3_hco_u000050.pt"
)
print("\\n=== LOCAL WINDOWS OFFLINE TIER-2 PROMOTION DUEL (2,000 MIRRORED GAMES vs v3+NewRet-v3) ===")
print(
    f"# 1) 下载 {DRIVE_OUT_DIR / 'best_deploy.pt'} 至 {local_ckpt}\\n"
    "# 2) 本地 PowerShell 运行 2,000 局镜像 Tier-2 晋级赛:\\n"
    "$env:PYTHONPATH = 'd:\\\\project\\\\DanKS\\\\versions\\\\v4;d:\\\\project\\\\DanKS'\\n"
    "$env:OMP_NUM_THREADS = '1'; $env:MKL_NUM_THREADS = '1'\\n"
    "$code = @'\\n"
    "import json, pathlib\\n"
    "from DanKS_v4.rl.eval_arena import run_tier2_local_v3_duel\\n"
    "if __name__ == '__main__':\\n"
    f"    res = run_tier2_local_v3_duel(v4_deploy_ckpt=r'{local_ckpt}', v3_ckpt=r'{v3_ckpt}', n_pairs=1000, num_workers=8)\\n"
    "    print(json.dumps(res['duel'], indent=2, ensure_ascii=False))\\n"
    "'@; d:\\\\project\\\\DanKS\\\\.venv_cuda\\\\Scripts\\\\python.exe -c $code"
)
"""

    cells = [
        _md_cell("cfpi-title", title_md),
        _code_cell("cfpi-cell-1-mount-config", cell1_code),
        _code_cell("cfpi-cell-2-verify-stage", cell2_code),
        _code_cell("cfpi-cell-2b-native-build", cell2b_code),
        _code_cell("cfpi-cell-3-run-cf-pi", cell3_code),
        _code_cell("cfpi-cell-4-summary", cell4_code),
        _code_cell("cfpi-cell-5-inventory", cell5_code),
    ]
    return _wrap_notebook(CF_PI_NOTEBOOK_NAME, cells)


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


def generate_all_notebooks(out_dir: Path | str = COLAB_DIR) -> dict[str, Path]:
    """Generate all Colab L4 notebooks deterministically and return their paths."""
    dst_dir = Path(out_dir).resolve()
    p2_path = dst_dir / PHASE2_NOTEBOOK_NAME
    rl_path = dst_dir / RL_NOTEBOOK_NAME
    cf_path = dst_dir / CF_PI_NOTEBOOK_NAME
    _atomic_write_json(p2_path, build_phase2_notebook())
    _atomic_write_json(rl_path, build_phase25_3_rl_notebook())
    _atomic_write_json(cf_path, build_v46_counterfactual_pi_notebook())
    return {
        "phase2": p2_path,
        "rl": rl_path,
        "cf_pi": cf_path,
    }


def main() -> int:
    paths = generate_all_notebooks(COLAB_DIR)
    for key, p in paths.items():
        print(f"Generated {key}: {p} ({p.stat().st_size:,} bytes)")
    return 0


__all__ = [
    "CF_PI_NOTEBOOK_NAME",
    "COLAB_DIR",
    "PHASE2_NOTEBOOK_NAME",
    "RL_NOTEBOOK_NAME",
    "build_phase25_3_rl_notebook",
    "build_phase2_notebook",
    "build_v46_counterfactual_pi_notebook",
    "generate_all_notebooks",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
