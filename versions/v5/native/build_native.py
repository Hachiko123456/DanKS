"""Zero-CMake cross-platform builder, verifier, and cache manager for DanKS v5.0 native C++20.

Design guarantees:
  - HARD OUTPUT GUARD: ALL compiled binaries (.pyd/.so/.exe/.o/.a/.obj) are written strictly
    to ``<repo_root>/build/native_v5/`` (or ``build/native_v5_asan/`` / ``build/native_v5_tsan/``),
    NEVER into ``versions/v5/`` or any sibling version source tree.
  - Pure ``pybind11/numpy.h`` ABI (ZERO ``libtorch`` dependency).
  - Self-contained Windows MinGW-W64 UCRT ``.pyd`` linkage (zero runtime MinGW DLL dependency,
    verified in a child process with all MinGW ``PATH`` entries stripped).
  - Parallel incremental compilation with automatic ``generate_cpp_schema.py --check`` sync guard.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import sysconfig
import time

_THIS_FILE = Path(__file__).resolve()
_NATIVE_DIR = _THIS_FILE.parent
_V5_ROOT = _NATIVE_DIR.parent
_REPO_ROOT = _V5_ROOT.parents[1] if _V5_ROOT.parent.name == "versions" else _V5_ROOT.parent

_DEFAULT_MINGW_CXX = Path(r"C:\mingw11.2.0\bin\g++.exe")
_MODULE_NAME = "_danks_v5_cpp"


@dataclass(frozen=True)
class Toolchain:
    kind: str  # "mingw" | "gnu" | "msvc"
    cxx: Path
    linker: Path | None = None


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _assert_safe_output_dir(out_dir: Path) -> Path:
    resolved = out_dir.resolve()
    versions_dir = _REPO_ROOT / "versions"
    if _is_relative_to(resolved, _V5_ROOT) or (versions_dir.is_dir() and _is_relative_to(resolved, versions_dir)):
        raise ValueError(
            f"HARD OUTPUT GUARD: refusing to place native build artifacts inside "
            f"versions/ source tree: {resolved}"
        )
    return resolved


def _default_output_dir(sanitize: str) -> Path:
    if sanitize == "asan":
        return _REPO_ROOT / "build" / "native_v5_asan"
    if sanitize == "tsan":
        return _REPO_ROOT / "build" / "native_v5_tsan"
    return _REPO_ROOT / "build" / "native_v5"


def _build_pythonpath_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    existing = env.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    for needed in (str(_V5_ROOT), str(_REPO_ROOT)):
        if needed not in parts:
            parts.append(needed)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _strip_mingw_from_path(env: dict[str, str], tc: Toolchain | None) -> dict[str, str]:
    out = dict(env)
    if sys.platform != "win32":
        return out
    tc_dir: Path | None = None
    if tc is not None and tc.kind == "mingw":
        tc_dir = tc.cxx.parent.resolve()
    raw_path = out.get("PATH", "")
    kept: list[str] = []
    for entry in raw_path.split(os.pathsep):
        if not entry:
            continue
        if "mingw" in entry.lower():
            continue
        if tc_dir is not None:
            try:
                if Path(entry).resolve() == tc_dir:
                    continue
            except OSError:
                pass
        kept.append(entry)
    out["PATH"] = os.pathsep.join(kept)
    return out


def _is_windows_mingw_clang(cxx_path: Path) -> bool:
    """Return True iff a Windows clang++ targets a MinGW/GNU ABI (not MSVC ABI)."""
    for flag in ("--version", "-dumpmachine"):
        try:
            proc = subprocess.run(
                [str(cxx_path), flag],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if proc.returncode != 0:
            continue
        out = f"{proc.stdout}\n{proc.stderr}"
        if flag == "--version":
            target_lines = [ln.lower() for ln in out.splitlines() if "target:" in ln.lower()]
            if not target_lines:
                continue
            triple = " ".join(target_lines)
        else:
            triple = out.strip().lower()
        if not triple:
            continue
        return ("mingw" in triple) or ("gnu" in triple)
    return False


def _classify_compiler(cxx_path: Path) -> Toolchain:
    name_l = cxx_path.name.lower()
    if name_l in {"cl", "cl.exe"}:
        sibling_link = cxx_path.parent / "link.exe"
        if sibling_link.is_file():
            linker_path = sibling_link.resolve()
        else:
            link_found = shutil.which("link")
            linker_path = Path(link_found).resolve() if link_found else sibling_link
        return Toolchain(kind="msvc", cxx=cxx_path, linker=linker_path)
    if sys.platform == "win32":
        if "clang" in name_l and not _is_windows_mingw_clang(cxx_path):
            raise RuntimeError(
                f"Windows clang++ at {cxx_path} does not target MinGW/GNU ABI; "
                "use MinGW g++/clang++ or MSVC cl.exe."
            )
        return Toolchain(kind="mingw", cxx=cxx_path)
    return Toolchain(kind="gnu", cxx=cxx_path)


def detect_toolchain(compiler_override: str | None = None) -> Toolchain:
    candidates: list[str] = []
    if compiler_override:
        candidates.append(compiler_override)
    env_cxx = os.environ.get("CXX", "").strip()
    if env_cxx and not compiler_override:
        candidates.append(env_cxx)

    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            return _classify_compiler(p.resolve())
        resolved = shutil.which(cand)
        if resolved:
            return _classify_compiler(Path(resolved).resolve())
        raise RuntimeError(f"Specified C++ compiler not found: {cand!r}")

    if sys.platform == "win32":
        found_gpp = shutil.which("g++")
        if found_gpp:
            return Toolchain(kind="mingw", cxx=Path(found_gpp).resolve())
        if _DEFAULT_MINGW_CXX.is_file():
            return Toolchain(kind="mingw", cxx=_DEFAULT_MINGW_CXX.resolve())
        found_clang = shutil.which("clang++")
        if found_clang:
            clang_path = Path(found_clang).resolve()
            if _is_windows_mingw_clang(clang_path):
                return Toolchain(kind="mingw", cxx=clang_path)
        found_cl = shutil.which("cl")
        if found_cl:
            return _classify_compiler(Path(found_cl).resolve())
        raise RuntimeError(
            "No C++20 compiler found on Windows (checked g++, C:\\mingw11.2.0\\bin\\g++.exe, MinGW clang++, cl)."
        )

    for exe in ("g++", "clang++"):
        found = shutil.which(exe)
        if found:
            return Toolchain(kind="gnu", cxx=Path(found).resolve())
    raise RuntimeError("No C++20 compiler found (checked g++, clang++).")


def _find_python_build_paths() -> tuple[Path, Path | None, Path, Path | None, str, str]:
    py_inc = Path(sysconfig.get_path("include")).resolve()
    raw_plat_inc = sysconfig.get_path("platinclude")
    py_plat_inc: Path | None = None
    if raw_plat_inc:
        cand_plat = Path(raw_plat_inc).resolve()
        if cand_plat != py_inc:
            py_plat_inc = cand_plat

    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if os.name == "nt" else ".so")
    py_ver = f"{sys.version_info.major}{sys.version_info.minor}"

    try:
        import pybind11
    except ImportError as exc:
        raise RuntimeError(
            "pybind11 is required to build _danks_v5_cpp (install via `pip install pybind11`)."
        ) from exc
    pybind11_inc = Path(pybind11.get_include()).resolve()

    py_libs: Path | None = None
    if sys.platform == "win32":
        lib_name = f"python{py_ver}.lib"
        search_dirs = [
            Path(sys.base_prefix) / "libs",
            Path(sys.prefix) / "libs",
            Path(sys.executable).resolve().parent / "libs",
        ]
        for d in search_dirs:
            if (d / lib_name).is_file():
                py_libs = d.resolve()
                break
        if py_libs is None:
            searched = ", ".join(str(d) for d in search_dirs)
            raise RuntimeError(f"Unable to locate {lib_name} in [{searched}]")

    return py_inc, py_plat_inc, pybind11_inc, py_libs, py_ver, ext_suffix


def _run_schema_step(regen: bool, verbose: bool) -> None:
    script = _NATIVE_DIR / "generate_cpp_schema.py"
    cmd = [sys.executable, str(script)]
    if not regen:
        cmd.append("--check")
    if verbose:
        print(f"[schema] {' '.join(cmd)}")
    proc = subprocess.run(
        cmd,
        cwd=str(_REPO_ROOT),
        env=_build_pythonpath_env(),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Schema sync failed (exit={proc.returncode}): {detail}")
    if proc.stdout.strip():
        print(proc.stdout.strip())


def _compiler_version_sig(tc: Toolchain) -> str:
    cmd = [str(tc.cxx)] if tc.kind == "msvc" else [str(tc.cxx), "--version"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        out = f"{proc.stdout or ''}\n{proc.stderr or ''}"
        for line in out.splitlines():
            stripped = line.strip()
            if stripped:
                return stripped
    except (OSError, subprocess.SubprocessError):
        pass
    return f"{tc.kind}:{tc.cxx.name}:unknown"


def _compute_cache_key(
    tc: Toolchain,
    sanitize: str,
    ext_suffix: str,
    base_flags: list[str] | None = None,
) -> str:
    h = hashlib.sha256()
    compiler_sig = _compiler_version_sig(tc)
    try:
        import pybind11

        pybind11_ver = str(getattr(pybind11, "__version__", "unknown"))
    except ImportError:
        pybind11_ver = "none"

    native_inc = (_NATIVE_DIR / "include").resolve()
    eff_flags = (
        list(base_flags)
        if base_flags is not None
        else _base_compile_flags(tc, sanitize, native_inc)
    )
    inc_str = str(native_inc)
    norm_flags: list[str] = []
    for flag in eff_flags:
        if flag == f"-I{inc_str}":
            norm_flags.append("-I<native_include>")
        elif flag == f"/I{inc_str}":
            norm_flags.append("/I<native_include>")
        else:
            norm_flags.append(flag)

    h.update(f"py={sys.version_info.major}.{sys.version_info.minor}|ext={ext_suffix}|".encode("utf-8"))
    h.update(f"sys={platform.system()}|mach={platform.machine()}|tc={tc.kind}|san={sanitize}|".encode("utf-8"))
    h.update(f"cxx_ver={compiler_sig}|pybind11={pybind11_ver}|".encode("utf-8"))
    h.update(f"flags={' '.join(norm_flags)}|".encode("utf-8"))

    tracked: list[Path] = []
    schema_py = _V5_ROOT / "DanKS_v5" / "core" / "schema.py"
    if schema_py.is_file():
        tracked.append(schema_py)
    for sub in ("include", "src"):
        base = _NATIVE_DIR / sub
        if base.is_dir():
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".h", ".hpp", ".cpp"}:
                    tracked.append(p)
    gen_script = _NATIVE_DIR / "generate_cpp_schema.py"
    if gen_script.is_file():
        tracked.append(gen_script)
    if _THIS_FILE.is_file():
        tracked.append(_THIS_FILE)

    for p in tracked:
        rel = p.relative_to(_V5_ROOT).as_posix()
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _base_compile_flags(
    tc: Toolchain,
    sanitize: str,
    include_dir: Path,
    march: str = "portable",
) -> list[str]:
    if tc.kind == "msvc":
        return [
            "/nologo",
            "/c",
            "/O2",
            "/Oi",
            "/Ot",
            "/GL",
            "/arch:AVX2",
            "/std:c++20",
            "/EHsc",
            "/MD",
            "/DNDEBUG",
            f"/I{include_dir}",
        ]
    if tc.kind == "mingw":
        return [
            "-O3",
            "-march=native",
            "-std=c++20",
            "-fno-math-errno",
            "-DNDEBUG",
            "-Wall",
            "-Wextra",
            f"-I{include_dir}",
        ]
    # Linux / POSIX GNU or Clang
    if sanitize == "asan":
        return [
            "-O1",
            "-g",
            "-std=c++20",
            "-fPIC",
            "-fno-omit-frame-pointer",
            "-fsanitize=address,undefined",
            "-Wall",
            "-Wextra",
            "-pthread",
            f"-I{include_dir}",
        ]
    if sanitize == "tsan":
        return [
            "-O1",
            "-g",
            "-std=c++20",
            "-fPIC",
            "-fno-omit-frame-pointer",
            "-fsanitize=thread",
            "-Wall",
            "-Wextra",
            "-pthread",
            f"-I{include_dir}",
        ]
    if march == "native":
        arch_flags = ["-march=native"]
    elif march == "portable":
        arch_flags = (
            ["-march=x86-64-v3"]
            if platform.machine().lower() in ("x86_64", "amd64")
            else []
        )
    else:
        raise ValueError(f"Unsupported march mode: {march!r} (expected 'portable' or 'native')")
    return [
        "-O3",
        *arch_flags,
        "-std=c++20",
        "-fPIC",
        "-flto",
        "-fno-math-errno",
        "-DNDEBUG",
        "-Wall",
        "-Wextra",
        "-pthread",
        f"-I{include_dir}",
    ]


def _compile_unit(
    tc: Toolchain,
    src_path: Path,
    obj_path: Path,
    flags: list[str],
    verbose: bool,
) -> tuple[Path, float]:
    t0 = time.perf_counter()
    if tc.kind == "msvc":
        cmd = [str(tc.cxx), *flags, str(src_path), f"/Fo{obj_path}"]
    else:
        cmd = [str(tc.cxx), *flags, "-c", str(src_path), "-o", str(obj_path)]
    if verbose:
        print(f"[cxx] {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Compilation failed for {src_path.name} (exit={proc.returncode}):\n{msg}")
    if verbose and proc.stderr.strip():
        print(proc.stderr.strip())
    return obj_path, time.perf_counter() - t0


def _compile_sources_parallel(
    tc: Toolchain,
    tasks: list[tuple[Path, Path, list[str]]],
    latest_header_mtime: float,
    force_rebuild: bool,
    verbose: bool,
) -> int:
    stale: list[tuple[Path, Path, list[str]]] = []
    for src_path, obj_path, flags in tasks:
        if force_rebuild or not obj_path.is_file():
            stale.append((src_path, obj_path, flags))
            continue
        obj_mtime = obj_path.stat().st_mtime
        if obj_mtime < max(src_path.stat().st_mtime, latest_header_mtime):
            stale.append((src_path, obj_path, flags))

    if not stale:
        return 0

    max_workers = max(1, min(len(stale), os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [
            pool.submit(_compile_unit, tc, src, obj, flags, verbose)
            for src, obj, flags in stale
        ]
        for fut in as_completed(futs):
            obj_path, dt = fut.result()
            if verbose:
                print(f"[cxx] built {obj_path.name} in {dt:.2f}s")
    return len(stale)


def _needs_relink(target: Path, inputs: list[Path], force: bool) -> bool:
    if force or not target.is_file():
        return True
    t_mtime = target.stat().st_mtime
    return any(inp.stat().st_mtime > t_mtime for inp in inputs)


def _link_extension(
    tc: Toolchain,
    sanitize: str,
    objs: list[Path],
    ext_path: Path,
    py_libs: Path | None,
    py_ver: str,
    verbose: bool,
) -> None:
    if tc.kind == "mingw":
        assert py_libs is not None
        cmd = [
            str(tc.cxx),
            "-shared",
            "-static-libgcc",
            "-static-libstdc++",
            *[str(o) for o in objs],
            "-o",
            str(ext_path),
            f"-L{py_libs}",
            f"-lpython{py_ver}",
            "-Wl,-Bstatic,--whole-archive",
            "-lwinpthread",
            "-Wl,--no-whole-archive,-Bdynamic",
        ]
    elif tc.kind == "msvc":
        assert py_libs is not None and tc.linker is not None
        cmd = [
            str(tc.linker),
            "/nologo",
            "/DLL",
            "/LTCG",
            *[str(o) for o in objs],
            f"/LIBPATH:{py_libs}",
            f"python{py_ver}.lib",
            f"/OUT:{ext_path}",
        ]
    else:
        link_flags = ["-shared", "-pthread"]
        if sanitize == "asan":
            link_flags.append("-fsanitize=address,undefined")
        elif sanitize == "tsan":
            link_flags.append("-fsanitize=thread")
        else:
            link_flags.append("-flto")
        cmd = [str(tc.cxx), *link_flags, *[str(o) for o in objs], "-o", str(ext_path)]

    if verbose:
        print(f"[link] {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Linking {ext_path.name} failed (exit={proc.returncode}):\n{msg}")


def _link_cpp_test(
    tc: Toolchain,
    sanitize: str,
    objs: list[Path],
    exe_path: Path,
    verbose: bool,
) -> None:
    if tc.kind == "mingw":
        cmd = [
            str(tc.cxx),
            "-static",
            *[str(o) for o in objs],
            "-o",
            str(exe_path),
            "-Wl,--whole-archive",
            "-lwinpthread",
            "-Wl,--no-whole-archive",
        ]
    elif tc.kind == "msvc":
        assert tc.linker is not None
        cmd = [
            str(tc.linker),
            "/nologo",
            "/LTCG",
            *[str(o) for o in objs],
            f"/OUT:{exe_path}",
        ]
    else:
        link_flags = ["-pthread"]
        if sanitize == "asan":
            link_flags.append("-fsanitize=address,undefined")
        elif sanitize == "tsan":
            link_flags.append("-fsanitize=thread")
        else:
            link_flags.append("-flto")
        cmd = [str(tc.cxx), *link_flags, *[str(o) for o in objs], "-o", str(exe_path)]

    if verbose:
        print(f"[link-test] {' '.join(cmd)}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Linking test {exe_path.name} failed (exit={proc.returncode}):\n{msg}")


def verify_extension_clean_env(out_dir: Path, tc: Toolchain | None, verbose: bool) -> None:
    env = _strip_mingw_from_path(_build_pythonpath_env(), tc)
    env["DANKS_V5_NATIVE_DIR"] = str(out_dir)
    env.pop("DANKS_V5_DISABLE_CPP", None)

    verify_code = (
        "from DanKS_v5.core import native_bridge, schema; "
        "mod = native_bridge.require_native_module(); "
        "assert mod.SCHEMA_SHA256 == schema.SCHEMA_SHA256, (mod.SCHEMA_SHA256, schema.SCHEMA_SHA256); "
        "assert mod.SCHEMA_VERSION == schema.SCHEMA_VERSION, (mod.SCHEMA_VERSION, schema.SCHEMA_VERSION); "
        "p = native_bridge.native_status()['module_path']; "
        "print('VERIFY OK:', p, 'SHA256=' + mod.SCHEMA_SHA256[:16] + '...')"
    )
    cmd = [sys.executable, "-c", verify_code]
    if verbose:
        print(f"[verify] running clean-PATH verification with DANKS_V5_NATIVE_DIR={out_dir}")
    proc = subprocess.run(cmd, cwd=str(_REPO_ROOT), env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Clean-PATH verification failed (exit={proc.returncode}):\n{detail}")
    print(proc.stdout.strip())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build and verify DanKS v5.0 C++20 native extension and C++ tests."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for build artifacts (must be outside versions/).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional binary cache directory (e.g. Google Drive cache on Colab).",
    )
    parser.add_argument(
        "--sanitize",
        choices=("none", "asan", "tsan"),
        default="none",
        help="Enable Linux GCC/Clang sanitizer build (asan or tsan).",
    )
    parser.add_argument(
        "--march",
        choices=("portable", "native"),
        default="portable",
        help=(
            "Target ISA for Linux/POSIX non-sanitizer builds: 'portable' (-march=x86-64-v3 on "
            "x86_64/amd64, safe for shared Drive caches across Colab hosts) or 'native' (-march=native)."
        ),
    )
    parser.add_argument(
        "--compiler",
        type=str,
        default=None,
        help="Explicit C++20 compiler executable path.",
    )
    parser.add_argument(
        "--regen-schema",
        action="store_true",
        help="Regenerate schema_constants.hpp before building instead of running --check.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing output directory contents before building.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify _danks_v5_cpp imports cleanly in a child process with MinGW stripped from PATH.",
    )
    parser.add_argument(
        "--run-cpp-tests",
        action="store_true",
        help="Compile and execute all C++ unit/stress tests in native/tests_cpp/.",
    )
    parser.add_argument(
        "--skip-ext",
        action="store_true",
        help="Skip building the Python extension (useful with --sanitize tsan --run-cpp-tests).",
    )
    parser.add_argument(
        "--stress-games",
        type=int,
        default=None,
        help="Optional --games argument forwarded to stress C++ tests.",
    )
    parser.add_argument(
        "--stress-threads",
        type=int,
        default=None,
        help="Optional --threads argument forwarded to stress C++ tests.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full compiler and linker commands.",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    out_dir = _assert_safe_output_dir(
        args.out_dir if args.out_dir is not None else _default_output_dir(args.sanitize)
    )

    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Schema sync check (or regen)
    _run_schema_step(regen=args.regen_schema, verbose=args.verbose)

    # Step 2: Toolchain & Python include discovery
    tc = detect_toolchain(args.compiler)
    if args.sanitize != "none" and tc.kind != "gnu":
        raise RuntimeError(
            f"--sanitize {args.sanitize} requires a Linux/POSIX g++/clang++ toolchain (detected {tc.kind}: {tc.cxx})."
        )
    if args.verbose:
        print(f"[toolchain] kind={tc.kind} cxx={tc.cxx}")

    include_dir = _NATIVE_DIR / "include"
    src_dir = _NATIVE_DIR / "src"
    all_src = sorted(src_dir.glob("*.cpp"))
    core_srcs = [p for p in all_src if p.name != "bindings.cpp"]
    bindings_src = src_dir / "bindings.cpp"

    header_files = [
        p for p in include_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".h", ".hpp"}
    ]
    latest_header_mtime = max((p.stat().st_mtime for p in header_files), default=0.0)

    obj_dir = out_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    obj_suffix = ".obj" if tc.kind == "msvc" else ".o"
    exe_suffix = ".exe" if sys.platform == "win32" else ""

    base_flags = _base_compile_flags(tc, args.sanitize, include_dir, march=args.march)
    py_inc: Path | None = None
    py_plat_inc: Path | None = None
    pybind11_inc: Path | None = None
    py_libs: Path | None = None
    py_ver = f"{sys.version_info.major}{sys.version_info.minor}"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or (".pyd" if os.name == "nt" else ".so")

    if not args.skip_ext:
        py_inc, py_plat_inc, pybind11_inc, py_libs, py_ver, ext_suffix = _find_python_build_paths()

    flags_sig = hashlib.sha256(
        f"{tc.kind}|{tc.cxx}|{args.sanitize}|{base_flags}|{py_inc}|{py_plat_inc}|{pybind11_inc}".encode("utf-8")
    ).hexdigest()
    sig_file = obj_dir / ".flags_sha256"
    flags_changed = (not sig_file.is_file()) or (sig_file.read_text(encoding="utf-8").strip() != flags_sig)
    if flags_changed:
        for stale_obj in obj_dir.glob(f"*{obj_suffix}"):
            stale_obj.unlink(missing_ok=True)
        sig_file.write_text(flags_sig, encoding="utf-8")

    # Step 3: Build (or cache-restore) Python extension _danks_v5_cpp
    ext_path = out_dir / f"{_MODULE_NAME}{ext_suffix}"
    core_objs = [obj_dir / f"{p.stem}{obj_suffix}" for p in core_srcs]

    cache_hit = False
    cache_evicted = False
    verified_ext = False
    cache_artifact: Path | None = None
    if not args.skip_ext and args.cache_dir is not None:
        cache_key = _compute_cache_key(tc, args.sanitize, ext_suffix, base_flags=base_flags)
        cache_dir = args.cache_dir.resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_artifact = cache_dir / f"{_MODULE_NAME}_{cache_key[:16]}{ext_suffix}"
        if cache_artifact.is_file() and not args.clean:
            shutil.copy2(cache_artifact, ext_path)
            cache_hit = True
            print(f"[cache] restored {ext_path.name} from {cache_artifact}")
            if args.verify:
                try:
                    verify_extension_clean_env(out_dir, tc, args.verbose)
                    verified_ext = True
                except Exception as exc:
                    print(
                        f"[cache] WARNING: cached artifact {cache_artifact} failed verification ({exc}); "
                        "evicting bad cache entry and falling back to a clean rebuild."
                    )
                    cache_artifact.unlink(missing_ok=True)
                    ext_path.unlink(missing_ok=True)
                    cache_hit = False
                    cache_evicted = True

    compiled_core_already = False
    if not args.skip_ext and not cache_hit:
        if not bindings_src.is_file():
            raise RuntimeError(f"Missing pybind11 bindings source: {bindings_src}")
        assert py_inc is not None and pybind11_inc is not None
        inc_flag = "/I" if tc.kind == "msvc" else "-I"
        bind_flags = [*base_flags, f"{inc_flag}{py_inc}"]
        if py_plat_inc is not None:
            bind_flags.append(f"{inc_flag}{py_plat_inc}")
        bind_flags.append(f"{inc_flag}{pybind11_inc}")
        bind_obj = obj_dir / f"{bindings_src.stem}{obj_suffix}"

        tasks: list[tuple[Path, Path, list[str]]] = [
            (src, obj_dir / f"{src.stem}{obj_suffix}", base_flags) for src in core_srcs
        ]
        tasks.append((bindings_src, bind_obj, bind_flags))

        n_rebuilt = _compile_sources_parallel(
            tc,
            tasks,
            latest_header_mtime=latest_header_mtime,
            force_rebuild=args.clean or flags_changed or cache_evicted,
            verbose=args.verbose,
        )
        compiled_core_already = True

        ext_objs = [*core_objs, bind_obj]
        if _needs_relink(
            ext_path,
            ext_objs,
            force=args.clean or flags_changed or cache_evicted or n_rebuilt > 0,
        ):
            _link_extension(tc, args.sanitize, ext_objs, ext_path, py_libs, py_ver, args.verbose)
            print(f"[build] linked {ext_path} ({ext_path.stat().st_size:,} bytes)")
        else:
            print(f"[build] up-to-date: {ext_path}")

        if args.verify:
            verify_extension_clean_env(out_dir, tc, args.verbose)
            verified_ext = True

        if cache_artifact is not None:
            tmp_cache = cache_artifact.with_suffix(cache_artifact.suffix + f".tmp.{os.getpid()}")
            shutil.copy2(ext_path, tmp_cache)
            os.replace(tmp_cache, cache_artifact)
            print(f"[cache] saved {cache_artifact}")

    # Step 4: Optional C++ native unit / stress tests
    if args.run_cpp_tests:
        tests_dir = _NATIVE_DIR / "tests_cpp"
        test_srcs = sorted(tests_dir.glob("*.cpp")) if tests_dir.is_dir() else []
        if not test_srcs:
            print(f"[cpp-tests] no C++ test sources found in {tests_dir}")
        else:
            test_tasks: list[tuple[Path, Path, list[str]]] = []
            if not compiled_core_already:
                for src in core_srcs:
                    test_tasks.append((src, obj_dir / f"{src.stem}{obj_suffix}", base_flags))
            for tsrc in test_srcs:
                test_tasks.append((tsrc, obj_dir / f"test_{tsrc.stem}{obj_suffix}", base_flags))

            n_test_rebuilt = _compile_sources_parallel(
                tc,
                test_tasks,
                latest_header_mtime=latest_header_mtime,
                force_rebuild=args.clean or flags_changed,
                verbose=args.verbose,
            )

            test_env = _strip_mingw_from_path(dict(os.environ), tc)
            for tsrc in test_srcs:
                tobj = obj_dir / f"test_{tsrc.stem}{obj_suffix}"
                texe = out_dir / f"{tsrc.stem}{exe_suffix}"
                link_inputs = [*core_objs, tobj]
                if _needs_relink(texe, link_inputs, force=args.clean or flags_changed or n_test_rebuilt > 0):
                    _link_cpp_test(tc, args.sanitize, link_inputs, texe, args.verbose)
                run_cmd = [str(texe)]
                if "stress" in tsrc.stem.lower():
                    if args.stress_games is not None:
                        run_cmd.extend(["--games", str(args.stress_games)])
                    if args.stress_threads is not None:
                        run_cmd.extend(["--threads", str(args.stress_threads)])
                print(f"[cpp-test] running {' '.join(run_cmd)}")
                proc = subprocess.run(run_cmd, cwd=str(_REPO_ROOT), env=test_env)
                if proc.returncode != 0:
                    raise RuntimeError(f"C++ test {texe.name} failed with exit code {proc.returncode}")

    # Step 5: Clean-PATH verification
    if args.verify and not args.skip_ext and not verified_ext:
        verify_extension_clean_env(out_dir, tc, args.verbose)

    elapsed = time.perf_counter() - t_start
    print(f"[done] build_native finished in {elapsed:.2f}s (out_dir={out_dir})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
