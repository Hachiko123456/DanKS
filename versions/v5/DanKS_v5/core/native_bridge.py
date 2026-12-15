"""Safe loader and schema-fingerprint guard for the DanKS v5.0 C++20 native extension.

Search order (never writes or loads binaries from the ``versions/v5/`` source tree):
  1. ``DANKS_V5_NATIVE_DIR`` environment variable (when set).
  2. ``<repo_root>/build/native_v5/``.
  3. Wheel sibling directory ONLY when installed inside ``site-packages`` / ``dist-packages``.

Fallback & safety contract:
  - Setting ``DANKS_V5_DISABLE_CPP=1`` (or ``true``/``yes``/``on``) cleanly disables the C++
    backend and returns ``None`` from ``get_native_module()``.
  - If a native binary IS found and loaded, its embedded ``SCHEMA_SHA256`` and
    ``SCHEMA_VERSION`` MUST match ``DanKS_v5.core.schema`` exactly; any mismatch raises
    ``RuntimeError`` immediately rather than silently serving drifted features.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sysconfig
import threading
from types import ModuleType
from typing import Any

from DanKS_v5.core import schema as _schema

MODULE_NAME: str = "_danks_v5_cpp"
DISABLE_ENV_VAR: str = "DANKS_V5_DISABLE_CPP"
NATIVE_DIR_ENV_VAR: str = "DANKS_V5_NATIVE_DIR"

_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})

_THIS_FILE = Path(__file__).resolve()
_CORE_DIR = _THIS_FILE.parent
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _V5_ROOT.parents[1] if _V5_ROOT.parent.name == "versions" else _V5_ROOT.parent

_LOCK = threading.RLock()
_CACHED_LOADED: bool = False
_CACHED_MODULE: ModuleType | None = None
_CACHED_PATH: Path | None = None
_CACHED_ERROR: str | None = None


def _is_cpp_disabled() -> bool:
    raw = os.environ.get(DISABLE_ENV_VAR, "")
    return raw.strip().lower() in _TRUTHY_VALUES


def _is_installed_site_packages(path: Path) -> bool:
    parts_lower = {p.lower() for p in path.parts}
    return "site-packages" in parts_lower or "dist-packages" in parts_lower


def _candidate_search_dirs() -> list[Path]:
    dirs: list[Path] = []
    env_dir = os.environ.get(NATIVE_DIR_ENV_VAR, "").strip()
    if env_dir:
        dirs.append(Path(env_dir).expanduser())
    dirs.append(_REPO_ROOT / "build" / "native_v5")
    if _is_installed_site_packages(_CORE_DIR):
        dirs.append(_CORE_DIR)
    # Deduplicate preserving priority order.
    unique: list[Path] = []
    seen: set[str] = set()
    for d in dirs:
        try:
            key = str(d.resolve())
        except OSError:
            key = str(d)
        if key not in seen:
            seen.add(key)
            unique.append(d)
    return unique


def _candidate_filenames() -> tuple[str, ...]:
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if os.name == "nt" else ".so")
    generic = ".pyd" if os.name == "nt" else ".so"
    names = [f"{MODULE_NAME}{ext_suffix}"]
    if ext_suffix != generic:
        names.append(f"{MODULE_NAME}{generic}")
    return tuple(names)


def _find_native_binary() -> Path | None:
    filenames = _candidate_filenames()
    for directory in _candidate_search_dirs():
        if not directory.is_dir():
            continue
        for fname in filenames:
            candidate = directory / fname
            if candidate.is_file():
                return candidate.resolve()
    return None


def _verify_schema_match(mod: ModuleType, binary_path: Path) -> None:
    cpp_version = getattr(mod, "SCHEMA_VERSION", None)
    cpp_sha = getattr(mod, "SCHEMA_SHA256", None)
    if cpp_version != _schema.SCHEMA_VERSION or cpp_sha != _schema.SCHEMA_SHA256:
        raise RuntimeError(
            f"DanKS v5 native extension schema mismatch at {binary_path}: "
            f"C++=({cpp_version!r}, {cpp_sha!r}) vs "
            f"Python=({_schema.SCHEMA_VERSION!r}, {_schema.SCHEMA_SHA256!r}). "
            f"Rebuild with `python versions/v5/native/build_native.py`."
        )


def _load_module_from_path(binary_path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(MODULE_NAME, str(binary_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to create import spec for native extension: {binary_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _verify_schema_match(mod, binary_path)
    return mod


def get_native_module(force_reload: bool = False) -> ModuleType | None:
    """Return the verified ``_danks_v5_cpp`` module, or ``None`` if disabled or not built.

    Raises:
        RuntimeError: If a binary is found whose embedded ``SCHEMA_SHA256`` /
            ``SCHEMA_VERSION`` does not match ``DanKS_v5.core.schema``, or if the
            discovered binary fails to load.
    """
    global _CACHED_LOADED, _CACHED_MODULE, _CACHED_PATH, _CACHED_ERROR

    if _is_cpp_disabled():
        return None

    with _LOCK:
        if _CACHED_LOADED and not force_reload:
            return _CACHED_MODULE

        binary_path = _find_native_binary()
        if binary_path is None:
            _CACHED_LOADED = True
            _CACHED_MODULE = None
            _CACHED_PATH = None
            _CACHED_ERROR = None
            return None

        try:
            mod = _load_module_from_path(binary_path)
        except Exception as exc:
            _CACHED_LOADED = False
            _CACHED_MODULE = None
            _CACHED_PATH = binary_path
            _CACHED_ERROR = f"{type(exc).__name__}: {exc}"
            raise

        _CACHED_LOADED = True
        _CACHED_MODULE = mod
        _CACHED_PATH = binary_path
        _CACHED_ERROR = None
        return mod


def is_native_available() -> bool:
    """Return True iff the C++ backend is enabled, present, and verified."""
    if _is_cpp_disabled():
        return False
    return get_native_module() is not None


def require_native_module() -> ModuleType:
    """Return the verified ``_danks_v5_cpp`` module or raise ``RuntimeError``."""
    if _is_cpp_disabled():
        raise RuntimeError(
            f"DanKS v5 C++ native backend is disabled via environment variable {DISABLE_ENV_VAR}."
        )
    mod = get_native_module()
    if mod is None:
        searched = ", ".join(str(d) for d in _candidate_search_dirs())
        raise RuntimeError(
            f"DanKS v5 C++ native extension ({MODULE_NAME}) not found in [{searched}]. "
            f"Build it with `python versions/v5/native/build_native.py`."
        )
    return mod


def native_status() -> dict[str, Any]:
    """Return a structured diagnostic snapshot of native backend availability."""
    disabled = _is_cpp_disabled()
    search_dirs = [str(d) for d in _candidate_search_dirs()]
    if disabled:
        return {
            "available": False,
            "disabled": True,
            "module_path": None,
            "schema_version": None,
            "schema_sha256": None,
            "expected_schema_version": _schema.SCHEMA_VERSION,
            "expected_schema_sha256": _schema.SCHEMA_SHA256,
            "search_dirs": search_dirs,
            "error": None,
        }

    mod: ModuleType | None = None
    err: str | None = None
    try:
        mod = get_native_module()
    except Exception as exc:  # pragma: no cover - surfaced in diagnostic dict
        err = f"{type(exc).__name__}: {exc}"

    return {
        "available": mod is not None,
        "disabled": False,
        "module_path": str(_CACHED_PATH) if _CACHED_PATH is not None else None,
        "schema_version": getattr(mod, "SCHEMA_VERSION", None) if mod is not None else None,
        "schema_sha256": getattr(mod, "SCHEMA_SHA256", None) if mod is not None else None,
        "expected_schema_version": _schema.SCHEMA_VERSION,
        "expected_schema_sha256": _schema.SCHEMA_SHA256,
        "search_dirs": search_dirs,
        "error": err or _CACHED_ERROR,
    }


__all__ = [
    "DISABLE_ENV_VAR",
    "MODULE_NAME",
    "NATIVE_DIR_ENV_VAR",
    "get_native_module",
    "is_native_available",
    "native_status",
    "require_native_module",
]
