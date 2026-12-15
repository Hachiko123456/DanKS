"""L0 tests: C++/Python schema synchronization, native bridge safety, and repository hygiene."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from DanKS_v4.core import native_bridge, schema

_THIS_FILE = Path(__file__).resolve()
_V4_ROOT = _THIS_FILE.parents[1]
_REPO_ROOT = _V4_ROOT.parents[1] if _V4_ROOT.parent.name == "versions" else _V4_ROOT.parent
_GEN_SCHEMA_SCRIPT = _V4_ROOT / "native" / "generate_cpp_schema.py"

_FORBIDDEN_BINARY_SUFFIXES: frozenset[str] = frozenset(
    {".pyd", ".so", ".exe", ".o", ".a", ".dll", ".obj", ".lib"}
)


def _subprocess_env(*, strip_mingw: bool = False, disable_cpp: bool = False) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    py_parts = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    for needed in (str(_V4_ROOT), str(_REPO_ROOT)):
        if needed not in py_parts:
            py_parts.append(needed)
    env["PYTHONPATH"] = os.pathsep.join(py_parts)

    if strip_mingw and sys.platform == "win32":
        raw_path = env.get("PATH", "")
        kept = [p for p in raw_path.split(os.pathsep) if p and "mingw" not in p.lower()]
        env["PATH"] = os.pathsep.join(kept)

    if disable_cpp:
        env[native_bridge.DISABLE_ENV_VAR] = "1"
    else:
        env.pop(native_bridge.DISABLE_ENV_VAR, None)

    return env


def test_generate_cpp_schema_check_zero_drift() -> None:
    """schema_constants.hpp must match DanKS_v4/core/schema.py byte-for-byte."""
    assert _GEN_SCHEMA_SCRIPT.is_file(), f"Missing schema generator: {_GEN_SCHEMA_SCRIPT}"
    proc = subprocess.run(
        [sys.executable, str(_GEN_SCHEMA_SCRIPT), "--check"],
        cwd=str(_REPO_ROOT),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"generate_cpp_schema.py --check failed:\n{proc.stderr}\n{proc.stdout}"
    assert "OK:" in proc.stdout


def test_native_bridge_loads_and_matches_schema_sha256(monkeypatch: pytest.MonkeyPatch) -> None:
    """native_bridge must load _danks_v4_cpp from build/native_v4 and match SCHEMA_SHA256."""
    monkeypatch.delenv(native_bridge.DISABLE_ENV_VAR, raising=False)
    mod = native_bridge.get_native_module(force_reload=True)
    assert mod is not None, (
        "Expected compiled _danks_v4_cpp extension; build with "
        "`python versions/v4/native/build_native.py --verify`"
    )
    assert native_bridge.is_native_available() is True
    assert mod.SCHEMA_SHA256 == schema.SCHEMA_SHA256
    assert mod.SCHEMA_VERSION == schema.SCHEMA_VERSION == "danks_v4_schema_v2"
    assert int(mod.STATE_DIM) == schema.STATE_DIM == 582
    assert int(mod.HISTORY_LEN) == schema.HISTORY_LEN == 64
    assert int(mod.HISTORY_DIM) == schema.HISTORY_DIM == 38
    assert int(mod.ACTION_DIM) == schema.ACTION_DIM == 128
    assert int(mod.FULL_STATE_DIM) == schema.FULL_STATE_DIM == 674

    status = native_bridge.native_status()
    assert status["available"] is True
    assert status["disabled"] is False
    assert status["schema_sha256"] == schema.SCHEMA_SHA256
    assert status["schema_version"] == schema.SCHEMA_VERSION
    assert status["module_path"] is not None

    loaded_path = Path(status["module_path"]).resolve()
    assert not loaded_path.is_relative_to(_V4_ROOT.resolve()), (
        f"Native binary must never be loaded from versions/v4 source tree: {loaded_path}"
    )


def test_disable_cpp_env_var_clean_fallback() -> None:
    """DANKS_V4_DISABLE_CPP=1 must force clean fallback to pure Python."""
    code = "\n".join(
        [
            "from DanKS_v4.core import native_bridge",
            "assert native_bridge.get_native_module() is None",
            "assert native_bridge.is_native_available() is False",
            "st = native_bridge.native_status()",
            "assert st['disabled'] is True and st['available'] is False",
            "try:",
            "    native_bridge.require_native_module()",
            "except RuntimeError:",
            "    pass",
            "else:",
            "    raise AssertionError('require_native_module did not raise RuntimeError')",
            "print('FALLBACK OK')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=_subprocess_env(disable_cpp=True),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"DANKS_V4_DISABLE_CPP=1 check failed:\n{proc.stderr}\n{proc.stdout}"
    assert "FALLBACK OK" in proc.stdout


def test_no_native_binaries_in_v4_source_tree() -> None:
    """Zero compiled native binaries (.pyd/.so/.exe/.o/.a/.dll/.obj/.lib) may exist in versions/v4/."""
    offenders: list[str] = []
    for path in _V4_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if "__pycache__" in path.parts:
            continue
        if path.suffix.lower() in _FORBIDDEN_BINARY_SUFFIXES:
            offenders.append(path.relative_to(_REPO_ROOT).as_posix())
    assert offenders == [], f"Found forbidden native binaries under versions/v4/: {offenders}"


def test_pyd_imports_cleanly_without_mingw_on_path() -> None:
    """_danks_v4_cpp must import cleanly with all MinGW directories stripped from PATH."""
    code = "\n".join(
        [
            "import os",
            "from DanKS_v4.core import native_bridge, schema",
            "path_entries = [p for p in os.environ.get('PATH', '').split(os.pathsep) if p]",
            "assert all('mingw' not in p.lower() for p in path_entries), path_entries",
            "mod = native_bridge.require_native_module()",
            "assert mod.SCHEMA_SHA256 == schema.SCHEMA_SHA256",
            "assert mod.SCHEMA_VERSION == schema.SCHEMA_VERSION",
            "required_attrs = (",
            "    'FastTable', 'generate_canonical_actions',",
            "    'encode_public_state_into', 'encode_actions_into',",
            "    'encode_full_state_into', 'encode_belief_into',",
            "    'encode_public_state_raw_into', 'encode_actions_raw_into',",
            "    'encode_full_state_raw_into', 'encode_belief_raw_into',",
            ")",
            "for attr in required_attrs:",
            "    assert hasattr(mod, attr), f'missing attribute: {attr}'",
            "print('CLEAN PATH IMPORT OK')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO_ROOT),
        env=_subprocess_env(strip_mingw=True, disable_cpp=False),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Clean-PATH import failed:\n{proc.stderr}\n{proc.stdout}"
    assert "CLEAN PATH IMPORT OK" in proc.stdout


def _load_build_native_module() -> Any:
    script_path = _V4_ROOT / "native" / "build_native.py"
    spec = importlib.util.spec_from_file_location("_danks_v4_build_native_test", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_native_portable_linux_flags_cache_key_and_toolchains(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Linux non-sanitizer builds default to portable -march=x86-64-v3; cache key tracks compile flags."""
    bn = _load_build_native_module()
    tc_gnu = bn.Toolchain(kind="gnu", cxx=Path("/usr/bin/g++"))

    monkeypatch.setattr(bn.platform, "machine", lambda: "x86_64")
    flags_portable = bn._base_compile_flags(tc_gnu, "none", Path("/tmp/inc"))
    assert "-march=x86-64-v3" in flags_portable
    assert "-march=native" not in flags_portable

    flags_native = bn._base_compile_flags(tc_gnu, "none", Path("/tmp/inc"), march="native")
    assert "-march=native" in flags_native
    assert "-march=x86-64-v3" not in flags_native

    monkeypatch.setattr(bn.platform, "machine", lambda: "aarch64")
    flags_arm = bn._base_compile_flags(tc_gnu, "none", Path("/tmp/inc"))
    assert not any(f.startswith("-march=") for f in flags_arm)

    monkeypatch.setattr(bn.platform, "machine", lambda: "x86_64")
    key_portable = bn._compute_cache_key(tc_gnu, "none", ".so", base_flags=flags_portable)
    key_native = bn._compute_cache_key(tc_gnu, "none", ".so", base_flags=flags_native)
    assert key_portable != key_native

    monkeypatch.setattr(bn, "_compiler_version_sig", lambda _tc: "g++ 11.4.0")
    key_v11 = bn._compute_cache_key(tc_gnu, "none", ".so", base_flags=flags_portable)
    monkeypatch.setattr(bn, "_compiler_version_sig", lambda _tc: "g++ 13.2.0")
    key_v13 = bn._compute_cache_key(tc_gnu, "none", ".so", base_flags=flags_portable)
    assert key_v11 != key_v13

    # MSVC _classify_compiler prefers sibling link.exe over PATH link (e.g. Git coreutils link.exe)
    fake_cl = tmp_path / "cl.exe"
    fake_link = tmp_path / "link.exe"
    fake_cl.write_bytes(b"")
    fake_link.write_bytes(b"")
    monkeypatch.setattr(
        bn.shutil,
        "which",
        lambda name: r"C:\Program Files\Git\usr\bin\link.exe" if name == "link" else None,
    )
    tc_msvc = bn._classify_compiler(fake_cl)
    assert tc_msvc.kind == "msvc"
    assert tc_msvc.linker == fake_link.resolve()

    # Windows clang++ ABI probe rejects MSVC-ABI clang++ and accepts MinGW/GNU clang++
    def _fake_run_msvc(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["clang++", "--version"],
            returncode=0,
            stdout="clang version 18.1.0\nTarget: x86_64-pc-windows-msvc\n",
            stderr="",
        )

    def _fake_run_mingw(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["clang++", "--version"],
            returncode=0,
            stdout="clang version 18.1.0\nTarget: x86_64-w64-windows-gnu\n",
            stderr="",
        )

    monkeypatch.setattr(bn.subprocess, "run", _fake_run_msvc)
    assert bn._is_windows_mingw_clang(Path("clang++.exe")) is False
    monkeypatch.setattr(bn.subprocess, "run", _fake_run_mingw)
    assert bn._is_windows_mingw_clang(Path("clang++.exe")) is True


def test_build_native_safe_cache_verification_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cache hits verify immediately (evicting & rebuilding on failure); fresh builds verify before caching."""
    bn = _load_build_native_module()
    fake_tc = bn.Toolchain(kind="gnu", cxx=Path("/usr/bin/g++"))
    ext_suffix = ".fake_so"

    monkeypatch.setattr(bn, "_run_schema_step", lambda regen, verbose: None)
    monkeypatch.setattr(bn, "detect_toolchain", lambda compiler_override=None: fake_tc)
    monkeypatch.setattr(bn, "_compiler_version_sig", lambda _tc: "g++ 11.4.0")
    monkeypatch.setattr(
        bn,
        "_find_python_build_paths",
        lambda: (tmp_path / "py_inc", tmp_path / "py_plat_inc", tmp_path / "pb11_inc", None, "312", ext_suffix),
    )

    compile_calls = 0
    captured_bind_flags: list[list[str]] = []

    def _fake_compile(_tc: Any, tasks: list[tuple[Path, Path, list[str]]], **_kwargs: Any) -> int:
        nonlocal compile_calls
        compile_calls += 1
        for src, obj, flags in tasks:
            obj.write_bytes(b"obj")
            if src.name == "bindings.cpp":
                captured_bind_flags.append(list(flags))
        return len(tasks)

    def _fake_link(_tc: Any, _san: str, _objs: list[Path], ext_path: Path, *_args: Any) -> None:
        ext_path.write_bytes(b"rebuilt_ok")

    monkeypatch.setattr(bn, "_compile_sources_parallel", _fake_compile)
    monkeypatch.setattr(bn, "_link_extension", _fake_link)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    base_flags = bn._base_compile_flags(fake_tc, "none", bn._NATIVE_DIR / "include", march="portable")
    cache_key = bn._compute_cache_key(fake_tc, "none", ext_suffix, base_flags=base_flags)
    cache_artifact = cache_dir / f"{bn._MODULE_NAME}_{cache_key[:16]}{ext_suffix}"
    cache_artifact.write_bytes(b"corrupted_sigill_binary")

    # Case 1: Corrupted cached binary fails verification -> evicted -> clean rebuild -> verified BEFORE re-caching
    out_dir1 = tmp_path / "out1"
    verify_calls: list[bytes] = []

    def _verify_reject_corrupt(out_dir: Path, _tc: Any, _verbose: bool) -> None:
        data = (out_dir / f"{bn._MODULE_NAME}{ext_suffix}").read_bytes()
        verify_calls.append(data)
        if data == b"corrupted_sigill_binary":
            raise RuntimeError("SIGILL simulated on corrupt cache")

    monkeypatch.setattr(bn, "verify_extension_clean_env", _verify_reject_corrupt)
    rc = bn.main(["--out-dir", str(out_dir1), "--cache-dir", str(cache_dir), "--verify"])
    assert rc == 0
    assert verify_calls == [b"corrupted_sigill_binary", b"rebuilt_ok"]
    assert compile_calls == 1
    assert cache_artifact.read_bytes() == b"rebuilt_ok"
    # Verify platinclude was passed when distinct from py_inc
    assert len(captured_bind_flags) == 1
    assert f"-I{tmp_path / 'py_plat_inc'}" in captured_bind_flags[0]

    # Case 2: Valid cache hit verifies exactly once and skips compilation
    out_dir2 = tmp_path / "out2"
    verify_calls.clear()
    rc2 = bn.main(["--out-dir", str(out_dir2), "--cache-dir", str(cache_dir), "--verify"])
    assert rc2 == 0
    assert verify_calls == [b"rebuilt_ok"]
    assert compile_calls == 1  # no recompile on cache hit

    # Case 3: Broken fresh compile fails verification BEFORE saving to cache (never poisons cache)
    cache_dir3 = tmp_path / "cache3"
    out_dir3 = tmp_path / "out3"
    monkeypatch.setattr(
        bn,
        "verify_extension_clean_env",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("broken fresh build")),
    )
    with pytest.raises(RuntimeError, match="broken fresh build"):
        bn.main(["--out-dir", str(out_dir3), "--cache-dir", str(cache_dir3), "--verify"])
    assert list(cache_dir3.iterdir()) == []


def test_validate_array_native_dtype_equivalence_and_endianness() -> None:
    """validate_array accepts native-equivalent dtypes (np.intc, '=f4') and rejects swapped/wrong dtypes."""
    cpp = native_bridge.require_native_module()
    table = cpp.FastTable()
    table.reset_seeded(20260101, 0, 0, 0)
    seat = int(table.current_seat)

    # Native-endian copy of float32 ('=f4') must be accepted and match standard float32
    state_ref = np.empty((schema.STATE_DIM,), dtype=np.float32)
    hist_ref = np.empty((schema.HISTORY_LEN, schema.HISTORY_DIM), dtype=np.float32)
    table.encode_public_state_into(seat, state_ref, hist_ref)

    f32_native = np.dtype("float32").newbyteorder("=")
    state_eq = np.empty((schema.STATE_DIM,), dtype=f32_native)
    hist_eq = np.empty((schema.HISTORY_LEN, schema.HISTORY_DIM), dtype=f32_native)
    table.encode_public_state_into(seat, state_eq, hist_eq)
    assert np.array_equal(state_eq, state_ref)
    assert np.array_equal(hist_eq, hist_ref)

    # Swapped endianness and wrong float dtype must be strictly rejected
    state_swap = np.empty((schema.STATE_DIM,), dtype=np.dtype("float32").newbyteorder("S"))
    with pytest.raises(ValueError, match="wrong dtype"):
        table.encode_public_state_into(seat, state_swap, hist_eq)

    state_f64 = np.empty((schema.STATE_DIM,), dtype=np.float64)
    with pytest.raises(ValueError, match="wrong dtype"):
        table.encode_public_state_into(seat, state_f64, hist_eq)

    # Platform-equivalent int32 (np.intc on Windows/LP64) and '=i4' must be accepted
    hand_u8 = table.hands_54()[seat]
    played_u8 = np.zeros((4, schema.CARD_DIM), dtype=np.uint8)
    pub_intc = np.array([27, 27, 27, 27], dtype=np.intc)
    assert pub_intc.dtype.itemsize == 4
    cpp.encode_public_state_raw_into(
        seat,
        0,
        hand_u8,
        pub_intc,
        played_u8,
        True,
        schema.KIND_PASS_IDX,
        schema.PASS_RANK_IDX,
        0,
        None,
        -1,
        None,
        state_eq,
        hist_eq,
    )

    pub_eq = np.array([27, 27, 27, 27], dtype=np.dtype("int32").newbyteorder("="))
    cpp.encode_public_state_raw_into(
        seat,
        0,
        hand_u8,
        pub_eq,
        played_u8,
        True,
        schema.KIND_PASS_IDX,
        schema.PASS_RANK_IDX,
        0,
        None,
        -1,
        None,
        state_eq,
        hist_eq,
    )

    pub_swap = np.array([27, 27, 27, 27], dtype=np.dtype("int32").newbyteorder("S"))
    with pytest.raises(ValueError, match="wrong dtype"):
        cpp.encode_public_state_raw_into(
            seat,
            0,
            hand_u8,
            pub_swap,
            played_u8,
            True,
            schema.KIND_PASS_IDX,
            schema.PASS_RANK_IDX,
            0,
            None,
            -1,
            None,
            state_eq,
            hist_eq,
        )

    pub_i64 = np.array([27, 27, 27, 27], dtype=np.int64)
    with pytest.raises(ValueError, match="wrong dtype"):
        cpp.encode_public_state_raw_into(
            seat,
            0,
            hand_u8,
            pub_i64,
            played_u8,
            True,
            schema.KIND_PASS_IDX,
            schema.PASS_RANK_IDX,
            0,
            None,
            -1,
            None,
            state_eq,
            hist_eq,
        )


def test_encode_fabledan_raw_triple_plus_without_cards_falls_back_to_level() -> None:
    """TriplePlus history event without cards must fall back to level rank (NOT dummy card 0 = S2)."""
    cpp = native_bridge.require_native_module()

    # Level '7' (lvl_idx=5 -> fable_lv=6); TriplePlus of rank '5' (rank_idx=3 -> fable_rank=4)
    lvl_idx = 5
    fable_lv = 6
    tp_kind = schema.ACTION_KIND_TO_IDX["TriplePlus"]
    tp_rank = 3  # '5' -> fable rank 4
    fable_trip_r = 4

    hand_u8 = np.zeros((schema.CARD_DIM,), dtype=np.uint8)
    hand_u8[0] = 1
    left_abs = np.array([1, 5, 5, 5], dtype=np.int32)
    hist_meta = np.array([[0, tp_kind, tp_rank, 5, 1]], dtype=np.int32)
    act_meta = np.array([[schema.KIND_PASS_IDX, schema.PASS_RANK_IDX, 0]], dtype=np.uint8)
    act_cards = np.zeros((0,), dtype=np.uint8)
    act_offs = np.array([0, 0], dtype=np.int32)

    tokens, seq_len, feats, _u2c, _c2u, _sem = cpp.encode_fabledan_raw(
        0,
        lvl_idx,
        hand_u8,
        left_abs,
        True,
        schema.KIND_PASS_IDX,
        schema.PASS_RANK_IDX,
        0,
        None,
        hist_meta,
        None,
        None,
        act_meta,
        act_cards,
        act_offs,
        True,
    )

    assert int(seq_len) == 9
    expected_tokens = [
        1,                   # FABLE_BOS_TOK
        2 + fable_lv,        # FABLE_LEVEL_BASE + fable_lv ('7' -> 6)
        15 + 0,              # FABLE_PLAYER_BASE + rel=0
        19 + 4,              # FABLE_TYPE_BASE + FABLE_MTYPE_FULL
        32 + fable_trip_r,   # sorted claims: [4, 4, 4, 6, 6]
        32 + fable_trip_r,
        32 + fable_trip_r,
        32 + fable_lv,       # fallback pair rank == level rank (NOT 32+1 for S2)
        32 + fable_lv,
    ]
    assert tokens[: int(seq_len)].tolist() == expected_tokens
    assert feats.shape == (1, 80)

    # Also verify non-free-lead with lead_cards_u8=None passes nullptr cleanly
    _t2, _l2, feats2, _, _, _ = cpp.encode_fabledan_raw(
        0,
        lvl_idx,
        hand_u8,
        left_abs,
        False,
        schema.ACTION_KIND_TO_IDX["Bomb"],
        tp_rank,
        4,
        None,
        None,
        None,
        None,
        act_meta,
        act_cards,
        act_offs,
        True,
    )
    assert feats2[0, 67 + 8] == 1.0  # FABLE_MTYPE_BOMB
    assert feats2[0, 79] == 0.0      # not free lead


def test_encode_actions_and_fabledan_table_reject_non_current_seat() -> None:
    """encode_actions_into and encode_fabledan_table must reject seat != table.current_seat."""
    cpp = native_bridge.require_native_module()
    table = cpp.FastTable()
    table.reset_seeded(4242, 0, 0, 0)
    cur = int(table.current_seat)
    wrong = (cur + 1) % 4

    act_buf = np.empty((int(table.num_legal_actions), schema.ACTION_DIM), dtype=np.float32)

    # Valid seat succeeds
    table.encode_actions_into(cur, act_buf)
    cpp.encode_actions_into(table, cur, act_buf)
    cpp.encode_fabledan_table(table, cur)

    # Mismatched seat must raise ValueError
    with pytest.raises(ValueError, match="current_seat"):
        table.encode_actions_into(wrong, act_buf)
    with pytest.raises(ValueError, match="current_seat"):
        cpp.encode_actions_into(table, wrong, act_buf)
    with pytest.raises(ValueError, match="current_seat"):
        cpp.encode_fabledan_table(table, wrong)


def test_envpool_submit_actions_rejects_nonfinite_logps_without_mutating_state() -> None:
    """submit_actions must reject NaN/Inf logps in Phase 1 without mutating pool state."""
    cpp = native_bridge.require_native_module()
    n_envs = 2
    specs = [
        {
            "episode_id": i,
            "seed": 710_000 + i,
            "partner_mode": 1,
            "record_seat_mask": 0b1111,
            "seat_slot_id": [0, 0, 0, 0],
            "seat_temp": [1.0, 1.0, 1.0, 1.0],
        }
        for i in range(n_envs)
    ]

    v4_state = np.empty((n_envs, schema.STATE_DIM), dtype=np.float32)
    v4_hist = np.empty((n_envs, schema.HISTORY_LEN, schema.HISTORY_DIM), dtype=np.float32)
    v4_actions = np.empty((8192, schema.ACTION_DIM), dtype=np.float32)
    v4_offsets = np.empty((n_envs + 1,), dtype=np.int64)
    fable_tokens = np.empty((n_envs, 512), dtype=np.int32)
    fable_lens = np.empty((n_envs,), dtype=np.int32)
    fable_feats = np.empty((4096, 80), dtype=np.float32)
    fable_offsets = np.empty((n_envs + 1,), dtype=np.int64)

    with cpp.VectorizedEnvPool(num_envs=n_envs, num_threads=1) as pool:
        pool.start_episodes(specs)
        # Drain until ALL 2 envs are in WAITING_GPU (in_flight_envs == 0), so no worker thread
        # can race asynchronously between stats_before and stats_after.
        collected_eids: list[np.ndarray] = []
        while sum(int(arr.shape[0]) for arr in collected_eids) < n_envs:
            req = pool.poll_next_bucket(
                v4_state,
                v4_hist,
                v4_actions,
                v4_offsets,
                fable_tokens,
                fable_lens,
                fable_feats,
                fable_offsets,
                min_batch=n_envs,
                max_wait_us=2_000_000,
            )
            assert not req.all_done
            assert int(req.batch_size) >= 1
            collected_eids.append(np.asarray(req.env_ids, dtype=np.int32).copy())

        env_ids = np.concatenate(collected_eids)
        bsz = int(env_ids.shape[0])
        assert bsz == n_envs
        stats_before = pool.get_stats()
        assert int(stats_before["waiting_gpu_envs"]) == n_envs
        assert int(stats_before["in_flight_envs"]) == 0

        chosen = np.zeros((bsz,), dtype=np.int32)
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_logps = np.zeros((bsz,), dtype=np.float32)
            bad_logps[-1] = bad_val
            with pytest.raises(ValueError, match="non-finite"):
                pool.submit_actions(env_ids, chosen, bad_logps)
            stats_after = pool.get_stats()
            assert int(stats_after["waiting_gpu_envs"]) == int(stats_before["waiting_gpu_envs"])
            assert int(stats_after["in_flight_envs"]) == int(stats_before["in_flight_envs"])
            assert int(stats_after["total_steps_executed"]) == int(stats_before["total_steps_executed"])

        # Swapped-endian env_ids rejected by extract_i32_1d_input without mutating state
        swapped_eids = env_ids.astype(np.dtype("int32").newbyteorder("S"))
        with pytest.raises(ValueError, match="dtype int32 or int64"):
            pool.submit_actions(swapped_eids, chosen, np.zeros((bsz,), dtype=np.float32))
        assert int(pool.get_stats()["waiting_gpu_envs"]) == n_envs
        assert int(pool.get_stats()["in_flight_envs"]) == 0

        # Platform-equivalent np.intc & np.longlong accepted and pool resumes cleanly
        eids_intc = np.asarray(env_ids, dtype=np.intc)
        chosen_ll = np.zeros((bsz,), dtype=np.longlong)
        valid_logps = np.full((bsz,), -0.5, dtype=np.dtype("float32").newbyteorder("="))
        pool.submit_actions(eids_intc, chosen_ll, valid_logps)


def test_encode_public_state_raw_accepts_hx5_and_hx7_and_validates_first_finisher() -> None:
    """encode_public_state_raw_into accepts (H, 5) and (H, 7) history and validates first_finisher_rel."""
    cpp = native_bridge.require_native_module()
    hand_u8 = np.zeros((schema.CARD_DIM,), dtype=np.uint8)
    hand_u8[0] = 1
    played_u8 = np.zeros((4, schema.CARD_DIM), dtype=np.uint8)
    pub_i32 = np.array([1, 5, 0, 5], dtype=np.int32)
    st_a = np.empty((schema.STATE_DIM,), dtype=np.float32)
    hi_a = np.empty((schema.HISTORY_LEN, schema.HISTORY_DIM), dtype=np.float32)
    st_b = np.empty((schema.STATE_DIM,), dtype=np.float32)
    hi_b = np.empty((schema.HISTORY_LEN, schema.HISTORY_DIM), dtype=np.float32)

    h5 = np.array([[2, schema.KIND_SINGLE_IDX, 0, 1, 1]], dtype=np.int32)
    h7 = np.array([[2, schema.KIND_SINGLE_IDX, 0, 1, 1, 0, -1]], dtype=np.int32)

    cpp.encode_public_state_raw_into(
        0, 0, hand_u8, pub_i32, played_u8, True, schema.KIND_PASS_IDX, schema.PASS_RANK_IDX, 0, None, -1, h5, st_a, hi_a
    )
    cpp.encode_public_state_raw_into(
        0, 0, hand_u8, pub_i32, played_u8, True, schema.KIND_PASS_IDX, schema.PASS_RANK_IDX, 0, None, -1, h7, st_b, hi_b
    )
    assert np.array_equal(st_a, st_b)
    assert np.array_equal(hi_a, hi_b)
    # Auto-inferred first_finisher_rel == 2 (slot 3)
    assert st_a[schema.STATE_OFFSET_FIRST_FINISHER + 3] == 1.0

    # Explicit first_finisher_rel = -1 overrides auto-inference
    cpp.encode_public_state_raw_into(
        0, 0, hand_u8, pub_i32, played_u8, True, schema.KIND_PASS_IDX, schema.PASS_RANK_IDX, 0, None, -1, h5, st_b, hi_b, -1
    )
    assert st_b[schema.STATE_OFFSET_FIRST_FINISHER + 0] == 1.0

    # Invalid history column count (H, 6) and invalid first_finisher_rel must raise ValueError
    h6 = np.zeros((1, 6), dtype=np.int32)
    with pytest.raises(ValueError, match="axis 1 must be 5 or 7"):
        cpp.encode_public_state_raw_into(
            0, 0, hand_u8, pub_i32, played_u8, True, schema.KIND_PASS_IDX, schema.PASS_RANK_IDX, 0, None, -1, h6, st_a, hi_a
        )
    for bad_ff in (True, -2, 4):
        with pytest.raises(ValueError, match="first_finisher_rel"):
            cpp.encode_public_state_raw_into(
                0, 0, hand_u8, pub_i32, played_u8, True, schema.KIND_PASS_IDX, schema.PASS_RANK_IDX, 0, None, -1, h5, st_a, hi_a, bad_ff
            )

