"""Deterministic, self-contained Colab NVIDIA L4 bundle packager & verifier for DanKS v5.0.

Packaged Zip Structure (100% POSIX ``/`` forward-slash paths; ZERO ``versions/v3``,
ZERO ``NewRet``, ZERO ``guance``, ZERO ``__pycache__``/``.pyc``/``.pt``/native binaries):
  1. ``guandan/**.py``
  2. ``versions/v5/DanKS_v5/**.py``
  3. ``versions/v5/native/**.{hpp,h,cpp,txt,py}`` (pure-text C++20 sources & builder only)
  4. ``versions/v4/DanKS_v4/**.py`` (read-only runtime subset excl. ``tests`` for
     ``V46ZeroCopyPolicyAdapter`` & Phase 0 ``data.loader`` / ``canary_9_cases``)
  5. ``versions/v4/data_clean/<file>`` (strictly the 8 frozen Phase 0 data files)
  6. ``external/fabledan/**.py``
  7. ``external/fabledan_weights.npz``
  8. ``bundle_manifest.json`` (zip root with ``schema_version="danks_v5_schema_v3"``,
     ``schema_sha256``, ``blind_47_sha256``, and per-file SHA-256 & byte size)

CLI usage::

    python build_colab_l4_bundle_v50.py [--output PATH] [--verify]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import sys
from typing import Any
import zipfile

_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[1]
DEFAULT_REPO_ROOT: Path = _THIS_FILE.parents[3]
if str(_V5_ROOT) not in sys.path:
    sys.path.insert(0, str(_V5_ROOT))

from DanKS_v5.core.schema import SCHEMA_SHA256, SCHEMA_VERSION  # noqa: E402

BUNDLE_SCHEMA: str = "danks_v50_colab_l4_bundle_v1"
EXPECTED_SCHEMA_VERSION: str = "danks_v5_schema_v3"
if SCHEMA_VERSION != EXPECTED_SCHEMA_VERSION:
    raise RuntimeError(
        f"DanKS v5.0 bundle builder expected SCHEMA_VERSION={EXPECTED_SCHEMA_VERSION!r}, "
        f"got {SCHEMA_VERSION!r}"
    )

LOCKED_BLIND_47_SHA256: str = (
    "368c35f0a9ba128a22176c63ade3b1303b204730fd35ab351685dd199892c116"
)
BLIND_47_REL_PATH: str = "versions/v4/data_clean/room_blind_test_47.jsonl"
MANIFEST_FILENAME: str = "bundle_manifest.json"
DEFAULT_OUTPUT_ZIP: Path = (
    DEFAULT_REPO_ROOT / "runs" / "colab_v50_l4" / "danks_v50_colab_l4_bundle.zip"
)

PHASE0_DATA_FILES: tuple[str, ...] = (
    "kscb_clean.jsonl.gz",
    "kscb_clean_summary.json",
    "tencent_room_train.jsonl",
    "tencent_room_val.jsonl",
    "room_blind_test_47.jsonl",
    "room_blind_test_100.jsonl",
    "canary_9_cases.json",
    "data_manifest.json",
)

FORBIDDEN_ENTRY_PATTERNS: tuple[str, ...] = (
    "versions/v3",
    "newret",
    "guance",
    "__pycache__",
    ".ds_store",
    ".pyc",
    ".pyo",
    ".pt",
    ".pth",
    ".onnx",
    ".sqlite",
    ".db",
    ".so",
    ".pyd",
    ".exe",
    ".obj",
    ".o",
    ".dll",
    ".a",
    ".lib",
    "build/",
    "\\",
)

_NATIVE_ALLOWED_SUFFIXES: frozenset[str] = frozenset({".hpp", ".h", ".cpp", ".txt", ".py"})
_NATIVE_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {".so", ".pyd", ".exe", ".o", ".obj", ".dll", ".a", ".lib"}
)

REQUIRED_CORE_PATHS: tuple[str, ...] = (
    *(f"versions/v4/data_clean/{fname}" for fname in PHASE0_DATA_FILES),
    BLIND_47_REL_PATH,
    "guandan/__init__.py",
    "guandan/engine/moves.py",
    "guandan/engine/python_rules.py",
    "versions/v5/DanKS_v5/__init__.py",
    "versions/v5/DanKS_v5/core/schema.py",
    "versions/v5/DanKS_v5/core/canonical.py",
    "versions/v5/DanKS_v5/core/features.py",
    "versions/v5/DanKS_v5/core/native_bridge.py",
    "versions/v5/DanKS_v5/model/network.py",
    "versions/v5/DanKS_v5/model/v46_adapter.py",
    "versions/v5/DanKS_v5/model/fabledan_gpu.py",
    "versions/v5/DanKS_v5/training/phase2_pipeline.py",
    "versions/v5/DanKS_v5/training/supervised_trainer.py",
    "versions/v5/DanKS_v5/rl/train_ppo_warmstart_v50.py",
    "versions/v5/DanKS_v5/rl/train_counterfactual_pi_m4.py",
    "versions/v5/DanKS_v5/rl/pareto_gate.py",
    "versions/v5/native/build_native.py",
    "versions/v5/native/generate_cpp_schema.py",
    "versions/v5/native/CMakeLists.txt",
    "versions/v5/native/src/env_pool.cpp",
    "versions/v5/native/src/bindings.cpp",
    "versions/v5/native/include/danks_v5/schema_constants.hpp",
    "versions/v4/DanKS_v4/__init__.py",
    "versions/v4/DanKS_v4/core/schema.py",
    "versions/v4/DanKS_v4/core/canonical.py",
    "versions/v4/DanKS_v4/core/features.py",
    "versions/v4/DanKS_v4/data/loader.py",
    "versions/v4/DanKS_v4/data/tencent_exporter.py",
    "versions/v4/DanKS_v4/data/canary_9_cases.py",
    "versions/v4/DanKS_v4/model/network.py",
    "versions/v4/DanKS_v4/rl/csr_ops.py",
    "external/fabledan/model_np.py",
    "external/fabledan_weights.npz",
)

STORED_SUFFIXES: frozenset[str] = frozenset({".gz", ".npz"})
DETERMINISTIC_ZIP_DATE_TIME: tuple[int, int, int, int, int, int] = (2026, 12, 11, 0, 0, 0)

_FABLEDAN_SRC_CANDIDATES: tuple[Path, ...] = (
    Path("runs/local_b_val/kaggle_retv2_smoke_out/work_src/external/fabledan"),
    Path("external/fabledan"),
)
_FABLEDAN_WEIGHTS_CANDIDATES: tuple[Path, ...] = (
    Path("build/kaggle_cpu_eval_phase1/isolated/weights/fabledan_weights.npz"),
    Path("external/fabledan_weights.npz"),
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> tuple[str, int]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest(), total


def assert_entry_allowed(entry_name: str) -> None:
    """Enforce hard red-line path hygiene and forbidden pattern guards on a bundle entry."""
    if not entry_name or entry_name.strip() != entry_name:
        raise ValueError(f"Invalid empty or whitespace-padded zip entry: {entry_name!r}")
    if "\\" in entry_name:
        raise ValueError(f"Forbidden backslash in zip entry: {entry_name!r}")
    if entry_name.startswith("/") or entry_name.endswith("/"):
        raise ValueError(f"Forbidden leading/trailing slash in zip entry: {entry_name!r}")
    if "//" in entry_name:
        raise ValueError(f"Forbidden duplicate slash in zip entry: {entry_name!r}")

    posix_path = PurePosixPath(entry_name)
    parts = posix_path.parts
    if any(p in ("..", ".", "") for p in parts):
        raise ValueError(f"Forbidden path traversal segment in zip entry: {entry_name!r}")

    low = entry_name.lower()
    parts_low = [p.lower() for p in parts]
    dir_parts_low = parts_low[:-1]
    suffixes_low = {s.lower() for s in posix_path.suffixes}
    for pat in FORBIDDEN_ENTRY_PATTERNS:
        if pat == "build/":
            matched = "build" in dir_parts_low
        elif pat.startswith(".") and pat != ".ds_store":
            matched = pat in suffixes_low
        else:
            matched = pat in low
        if matched:
            raise ValueError(
                f"Forbidden pattern {pat!r} detected in bundle entry: {entry_name!r}"
            )


def _collect_py_tree(
    src_root: Path,
    dst_prefix: str,
    *,
    exclude_dirs: frozenset[str] = frozenset(),
) -> list[tuple[str, Path]]:
    if not src_root.is_dir():
        raise FileNotFoundError(f"Required Python source directory not found: {src_root}")
    entries: list[tuple[str, Path]] = []
    for file_path in sorted(src_root.rglob("*.py")):
        if not file_path.is_file():
            continue
        rel_parts = file_path.relative_to(src_root).parts
        if any(p == "__pycache__" or p.startswith(".") or p in exclude_dirs for p in rel_parts):
            continue
        arcname = PurePosixPath(dst_prefix, *rel_parts).as_posix()
        assert_entry_allowed(arcname)
        entries.append((arcname, file_path))
    if not entries:
        raise FileNotFoundError(f"No .py files found under {src_root}")
    return entries


def _collect_native_tree(src_root: Path, dst_prefix: str) -> list[tuple[str, Path]]:
    if not src_root.is_dir():
        raise FileNotFoundError(f"Required native source directory not found: {src_root}")
    entries: list[tuple[str, Path]] = []
    for file_path in sorted(src_root.rglob("*")):
        if not file_path.is_file():
            continue
        rel_parts = file_path.relative_to(src_root).parts
        if any(p in ("__pycache__", "build") or p.startswith(".") for p in rel_parts):
            continue
        suffix = file_path.suffix.lower()
        suffixes_low = {s.lower() for s in file_path.suffixes}
        if suffix in _NATIVE_BINARY_SUFFIXES or (suffixes_low & _NATIVE_BINARY_SUFFIXES):
            raise ValueError(
                f"Forbidden native binary artifact found inside {src_root}: {file_path}"
            )
        if suffix not in _NATIVE_ALLOWED_SUFFIXES:
            continue
        arcname = PurePosixPath(dst_prefix, *rel_parts).as_posix()
        assert_entry_allowed(arcname)
        entries.append((arcname, file_path))
    if not entries:
        raise FileNotFoundError(f"No allowed native source files found under {src_root}")
    return entries


def _resolve_fabledan_src_dir(root: Path) -> Path:
    for rel in _FABLEDAN_SRC_CANDIDATES:
        cand = root / rel
        if cand.is_dir():
            return cand
    searched = ", ".join(str(root / rel) for rel in _FABLEDAN_SRC_CANDIDATES)
    raise FileNotFoundError(f"Required FableDan source directory not found (checked: {searched})")


def _resolve_fabledan_weights(root: Path) -> Path:
    for rel in _FABLEDAN_WEIGHTS_CANDIDATES:
        cand = root / rel
        if cand.is_file():
            return cand
    searched = ", ".join(str(root / rel) for rel in _FABLEDAN_WEIGHTS_CANDIDATES)
    raise FileNotFoundError(f"Required FableDan weights file not found (checked: {searched})")


def collect_bundle_entries(repo_root: Path = DEFAULT_REPO_ROOT) -> list[tuple[str, Path]]:
    """Collect and validate the exact sorted ``(posix_arcname, source_path)`` file list."""
    root = Path(repo_root).resolve()
    entries: list[tuple[str, Path]] = []

    # 1. guandan/**.py
    entries.extend(_collect_py_tree(root / "guandan", "guandan"))

    # 2. versions/v5/DanKS_v5/**.py
    entries.extend(
        _collect_py_tree(root / "versions" / "v5" / "DanKS_v5", "versions/v5/DanKS_v5")
    )

    # 3. versions/v5/native/**.{hpp,h,cpp,txt,py} (pure-text C++20 sources & builder only)
    entries.extend(
        _collect_native_tree(root / "versions" / "v5" / "native", "versions/v5/native")
    )

    # 4. Read-only versions/v4/DanKS_v4/**.py (excl. tests) for V46ZeroCopyPolicyAdapter & Phase 0 data loaders
    entries.extend(
        _collect_py_tree(
            root / "versions" / "v4" / "DanKS_v4",
            "versions/v4/DanKS_v4",
            exclude_dirs=frozenset({"tests"}),
        )
    )

    # 5. versions/v4/data_clean/<8 frozen Phase 0 files>
    data_dir = root / "versions" / "v4" / "data_clean"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Phase 0 data_clean directory not found: {data_dir}")
    for fname in PHASE0_DATA_FILES:
        src = data_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Required Phase 0 data file missing: {src}")
        arcname = PurePosixPath("versions/v4/data_clean", fname).as_posix()
        assert_entry_allowed(arcname)
        entries.append((arcname, src))

    # 6. external/fabledan/**.py
    fable_src_dir = _resolve_fabledan_src_dir(root)
    entries.extend(_collect_py_tree(fable_src_dir, "external/fabledan"))

    # 7. external/fabledan_weights.npz
    fable_weights = _resolve_fabledan_weights(root)
    fable_arcname = "external/fabledan_weights.npz"
    assert_entry_allowed(fable_arcname)
    entries.append((fable_arcname, fable_weights))

    # Deterministic lexicographical POSIX sort + duplicate guard.
    entries.sort(key=lambda item: item[0])
    seen: set[str] = set()
    for arcname, _ in entries:
        if arcname in seen:
            raise ValueError(f"Duplicate bundle arcname detected: {arcname!r}")
        if arcname == MANIFEST_FILENAME:
            raise ValueError(f"Reserved manifest filename collided with source: {arcname!r}")
        seen.add(arcname)

    return entries


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _make_deterministic_zipinfo(arcname: str, compress_type: int) -> zipfile.ZipInfo:
    zi = zipfile.ZipInfo(filename=arcname, date_time=DETERMINISTIC_ZIP_DATE_TIME)
    zi.compress_type = compress_type
    zi.create_system = 3  # Unix POSIX permissions
    zi.external_attr = (0o644 & 0xFFFF) << 16
    return zi


def build_bundle(
    output_zip: Path | str = DEFAULT_OUTPUT_ZIP,
    *,
    repo_root: Path | str = DEFAULT_REPO_ROOT,
    write_sidecar_manifest: bool = True,
) -> dict[str, Any]:
    """Atomically build and self-verify the deterministic DanKS v5.0 Colab L4 zip bundle.

    Returns the exact manifest dictionary written to ``bundle_manifest.json``.
    """
    out_path = Path(output_zip).resolve()
    root = Path(repo_root).resolve()
    entries = collect_bundle_entries(root)

    # Hard build-time source verification of locked blind_47 SHA-256.
    src_blind_47 = root / "versions" / "v4" / "data_clean" / "room_blind_test_47.jsonl"
    src_b47_sha, _ = _sha256_file(src_blind_47)
    if src_b47_sha != LOCKED_BLIND_47_SHA256:
        raise AssertionError(
            f"Source blind_47 SHA-256 mismatch: {src_b47_sha} != {LOCKED_BLIND_47_SHA256}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_path.with_name(out_path.name + ".tmp")

    files_meta: dict[str, dict[str, Any]] = {}
    total_uncompressed_bytes = 0

    try:
        with zipfile.ZipFile(tmp_zip, mode="w", allowZip64=True) as zf:
            for arcname, src_path in entries:
                assert_entry_allowed(arcname)
                raw = src_path.read_bytes()
                digest = _sha256_bytes(raw)
                size = len(raw)

                if arcname == BLIND_47_REL_PATH and digest != LOCKED_BLIND_47_SHA256:
                    raise AssertionError(
                        f"Packaged blind_47 SHA-256 mismatch: {digest} != {LOCKED_BLIND_47_SHA256}"
                    )

                suffix = PurePosixPath(arcname).suffix.lower()
                compress_type = (
                    zipfile.ZIP_STORED if suffix in STORED_SUFFIXES else zipfile.ZIP_DEFLATED
                )
                zi = _make_deterministic_zipinfo(arcname, compress_type)
                if compress_type == zipfile.ZIP_DEFLATED:
                    zf.writestr(zi, raw, compress_type=compress_type, compresslevel=6)
                else:
                    zf.writestr(zi, raw, compress_type=compress_type)

                files_meta[arcname] = {"sha256": digest, "size_bytes": size}
                total_uncompressed_bytes += size

            if BLIND_47_REL_PATH not in files_meta:
                raise AssertionError(f"Missing required {BLIND_47_REL_PATH} in bundle")
            if files_meta[BLIND_47_REL_PATH]["sha256"] != LOCKED_BLIND_47_SHA256:
                raise AssertionError("Manifest blind_47 SHA-256 mismatch")

            manifest: dict[str, Any] = {
                "bundle_schema": BUNDLE_SCHEMA,
                "schema_version": SCHEMA_VERSION,
                "schema_sha256": SCHEMA_SHA256,
                "blind_47_sha256": LOCKED_BLIND_47_SHA256,
                "file_count": len(files_meta),
                "total_uncompressed_bytes": total_uncompressed_bytes,
                "files": dict(sorted(files_meta.items())),
            }
            manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
            manifest_bytes = manifest_text.encode("utf-8")
            zi_m = _make_deterministic_zipinfo(MANIFEST_FILENAME, zipfile.ZIP_DEFLATED)
            zf.writestr(
                zi_m,
                manifest_bytes,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            )

        # Full verify on the .tmp archive BEFORE atomic promotion.
        verify_bundle_zip(tmp_zip)
        os.replace(tmp_zip, out_path)
    except BaseException:
        try:
            tmp_zip.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    if write_sidecar_manifest:
        sidecar_path = out_path.parent / MANIFEST_FILENAME
        _atomic_write_text(sidecar_path, manifest_text)

    return manifest


def _validate_manifest_structure(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if manifest.get("bundle_schema") != BUNDLE_SCHEMA:
        raise ValueError(
            f"Unexpected bundle_schema: {manifest.get('bundle_schema')!r} "
            f"(expected {BUNDLE_SCHEMA!r})"
        )
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unexpected schema_version: {manifest.get('schema_version')!r} "
            f"(expected {SCHEMA_VERSION!r})"
        )
    if manifest.get("schema_sha256") != SCHEMA_SHA256:
        raise ValueError(
            f"Unexpected schema_sha256: {manifest.get('schema_sha256')!r} "
            f"(expected {SCHEMA_SHA256!r})"
        )
    if manifest.get("blind_47_sha256") != LOCKED_BLIND_47_SHA256:
        raise ValueError(
            f"Manifest blind_47_sha256 mismatch: {manifest.get('blind_47_sha256')!r}"
        )
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Manifest 'files' mapping is missing or empty")
    if int(manifest.get("file_count", -1)) != len(files):
        raise ValueError(
            f"Manifest file_count={manifest.get('file_count')!r} != len(files)={len(files)}"
        )

    required_paths = set(REQUIRED_CORE_PATHS)
    missing_req = sorted(required_paths - set(files.keys()))
    if missing_req:
        raise ValueError(f"Bundle missing required files: {missing_req}")
    return files


def verify_bundle_zip(zip_path: Path | str) -> dict[str, Any]:
    """Verify every file SHA-256, byte size, POSIX path, schema hash, red-line guard, and blind_47 hash."""
    zpath = Path(zip_path).resolve()
    if not zpath.is_file():
        raise FileNotFoundError(f"Bundle zip not found: {zpath}")

    with zipfile.ZipFile(zpath, mode="r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt CRC in zip member: {bad_member!r}")

        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate entry names detected inside zip archive")

        for name in names:
            assert_entry_allowed(name)

        if MANIFEST_FILENAME not in names:
            raise ValueError(f"Zip archive missing root {MANIFEST_FILENAME!r}")

        manifest = json.loads(zf.read(MANIFEST_FILENAME).decode("utf-8"))
        files = _validate_manifest_structure(manifest)

        zip_non_manifest = set(names) - {MANIFEST_FILENAME}
        manifest_keys = set(files.keys())
        if zip_non_manifest != manifest_keys:
            extra = sorted(zip_non_manifest - manifest_keys)
            missing = sorted(manifest_keys - zip_non_manifest)
            raise ValueError(
                f"Zip entries vs manifest mismatch: extra={extra[:5]}, missing={missing[:5]}"
            )

        total_bytes = 0
        stored_count = 0
        deflated_count = 0
        for rel_posix, meta in files.items():
            assert_entry_allowed(rel_posix)
            info = zf.getinfo(rel_posix)
            suffix = PurePosixPath(rel_posix).suffix.lower()
            expected_ct = (
                zipfile.ZIP_STORED if suffix in STORED_SUFFIXES else zipfile.ZIP_DEFLATED
            )
            if info.compress_type != expected_ct:
                raise ValueError(
                    f"Unexpected compress_type for {rel_posix!r}: "
                    f"{info.compress_type} != {expected_ct}"
                )
            if info.compress_type == zipfile.ZIP_STORED:
                stored_count += 1
            else:
                deflated_count += 1

            raw = zf.read(rel_posix)
            size = len(raw)
            digest = _sha256_bytes(raw)
            if size != int(meta["size_bytes"]):
                raise ValueError(
                    f"Size mismatch for {rel_posix!r}: actual={size} != expected={meta['size_bytes']}"
                )
            if digest != str(meta["sha256"]):
                raise ValueError(
                    f"SHA-256 mismatch for {rel_posix!r}: actual={digest} != expected={meta['sha256']}"
                )
            if rel_posix == BLIND_47_REL_PATH and digest != LOCKED_BLIND_47_SHA256:
                raise ValueError(
                    f"Zip blind_47 SHA-256 mismatch: {digest} != {LOCKED_BLIND_47_SHA256}"
                )
            total_bytes += size

        if total_bytes != int(manifest["total_uncompressed_bytes"]):
            raise ValueError(
                f"total_uncompressed_bytes mismatch: actual={total_bytes} != "
                f"manifest={manifest['total_uncompressed_bytes']}"
            )

    return {
        "verified": True,
        "zip_path": str(zpath),
        "zip_size_bytes": int(zpath.stat().st_size),
        "bundle_schema": manifest["bundle_schema"],
        "schema_version": manifest["schema_version"],
        "schema_sha256": manifest["schema_sha256"],
        "blind_47_sha256": manifest["blind_47_sha256"],
        "file_count": int(manifest["file_count"]),
        "total_uncompressed_bytes": total_bytes,
        "stored_files": stored_count,
        "deflated_files": deflated_count,
        "manifest": manifest,
    }


def verify_extracted_bundle(bundle_root: Path | str) -> dict[str, Any]:
    """Strictly verify an extracted bundle tree against ``bundle_manifest.json``.

    Rejects missing files, extra unlisted files on disk, forbidden paths/patterns,
    wrong ``schema_version``/``schema_sha256``, omitted ``blind_47``, or any SHA-256 / size mismatch.
    """
    root = Path(bundle_root).resolve()
    manifest_path = root / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Extracted bundle missing {manifest_path}")

    if (root / "versions" / "v3").exists():
        raise ValueError(f"Forbidden versions/v3 directory found inside {root}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = _validate_manifest_structure(manifest)

    for rel_posix in files:
        assert_entry_allowed(rel_posix)

    actual_files: set[str] = set()
    for p in root.rglob("*"):
        if p.is_file():
            rel_posix = p.relative_to(root).as_posix()
            assert_entry_allowed(rel_posix)
            actual_files.add(rel_posix)

    expected_files = set(files.keys()) | {MANIFEST_FILENAME}
    if actual_files != expected_files:
        extra = sorted(actual_files - expected_files)
        missing = sorted(expected_files - actual_files)
        raise ValueError(
            f"Extracted bundle file set mismatch: extra={extra[:5]}, missing={missing[:5]}"
        )

    total_bytes = 0
    for rel_posix, meta in files.items():
        disk_path = (root / PurePosixPath(rel_posix)).resolve()
        try:
            disk_path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Extracted path escaped bundle root: {rel_posix!r}") from exc
        if not disk_path.is_file():
            raise FileNotFoundError(f"Extracted bundle missing file: {rel_posix!r}")

        digest, size = _sha256_file(disk_path)
        if size != int(meta["size_bytes"]):
            raise ValueError(
                f"Extracted size mismatch for {rel_posix!r}: actual={size} != expected={meta['size_bytes']}"
            )
        if digest != str(meta["sha256"]):
            raise ValueError(
                f"Extracted SHA-256 mismatch for {rel_posix!r}: "
                f"actual={digest} != expected={meta['sha256']}"
            )
        if rel_posix == BLIND_47_REL_PATH and digest != LOCKED_BLIND_47_SHA256:
            raise ValueError(
                f"Extracted blind_47 SHA-256 mismatch: {digest} != {LOCKED_BLIND_47_SHA256}"
            )
        total_bytes += size

    if total_bytes != int(manifest["total_uncompressed_bytes"]):
        raise ValueError(
            f"Extracted total_uncompressed_bytes mismatch: actual={total_bytes} != "
            f"manifest={manifest['total_uncompressed_bytes']}"
        )

    return {
        "verified": True,
        "bundle_root": str(root),
        "bundle_schema": manifest["bundle_schema"],
        "schema_version": manifest["schema_version"],
        "schema_sha256": manifest["schema_sha256"],
        "blind_47_sha256": manifest["blind_47_sha256"],
        "file_count": int(manifest["file_count"]),
        "total_uncompressed_bytes": total_bytes,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Build and verify the self-contained DanKS v5.0 Colab NVIDIA L4 zip bundle."
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_ZIP,
        help="Output zip path (default: runs/colab_v50_l4/danks_v50_colab_l4_bundle.zip).",
    )
    ap.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Repository root directory (default: d:/project/DanKS).",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Run explicit post-build zip verification and print full verification report.",
    )
    ap.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify an existing --output zip without rebuilding it.",
    )
    ap.add_argument(
        "--no-sidecar",
        action="store_true",
        help="Do not write sidecar bundle_manifest.json next to output zip.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    if args.verify_only:
        report = verify_bundle_zip(args.output)
        summary = {k: v for k, v in report.items() if k != "manifest"}
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    manifest = build_bundle(
        args.output,
        repo_root=args.repo_root,
        write_sidecar_manifest=not bool(args.no_sidecar),
    )
    report = verify_bundle_zip(args.output) if args.verify else None
    out_summary: dict[str, Any] = {
        "output_zip": str(Path(args.output).resolve()),
        "zip_size_bytes": int(Path(args.output).resolve().stat().st_size),
        "zip_size_mb": round(Path(args.output).resolve().stat().st_size / (1024.0 * 1024.0), 2),
        "bundle_schema": manifest["bundle_schema"],
        "schema_version": manifest["schema_version"],
        "schema_sha256": manifest["schema_sha256"],
        "blind_47_sha256": manifest["blind_47_sha256"],
        "file_count": manifest["file_count"],
        "total_uncompressed_bytes": manifest["total_uncompressed_bytes"],
        "total_uncompressed_mb": round(
            manifest["total_uncompressed_bytes"] / (1024.0 * 1024.0), 2
        ),
        "verified": True if report is None else bool(report["verified"]),
    }
    if report is not None:
        out_summary["stored_files"] = report["stored_files"]
        out_summary["deflated_files"] = report["deflated_files"]
    print(json.dumps(out_summary, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "BLIND_47_REL_PATH",
    "BUNDLE_SCHEMA",
    "DEFAULT_OUTPUT_ZIP",
    "DEFAULT_REPO_ROOT",
    "EXPECTED_SCHEMA_VERSION",
    "FORBIDDEN_ENTRY_PATTERNS",
    "LOCKED_BLIND_47_SHA256",
    "MANIFEST_FILENAME",
    "PHASE0_DATA_FILES",
    "REQUIRED_CORE_PATHS",
    "SCHEMA_SHA256",
    "SCHEMA_VERSION",
    "STORED_SUFFIXES",
    "assert_entry_allowed",
    "build_arg_parser",
    "build_bundle",
    "collect_bundle_entries",
    "main",
    "verify_bundle_zip",
    "verify_extracted_bundle",
]

if __name__ == "__main__":
    raise SystemExit(main())
