"""Wave 3B verification suite: Colab NVIDIA L4 bundle builder, notebooks & clean-room E2E."""
from __future__ import annotations

import ast
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_V4_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _V4_ROOT.parents[1]
_COLAB_DIR = _V4_ROOT / "colab"

for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colab.build_colab_l4_bundle import (  # type: ignore[import-not-found]  # noqa: E402
    BLIND_47_REL_PATH,
    BUNDLE_SCHEMA,
    DEFAULT_OUTPUT_ZIP,
    FORBIDDEN_ENTRY_PATTERNS,
    LOCKED_BLIND_47_SHA256,
    MANIFEST_FILENAME,
    PHASE0_DATA_FILES,
    REQUIRED_CORE_PATHS,
    _collect_native_tree,
    assert_entry_allowed,
    build_bundle,
    verify_bundle_zip,
    verify_extracted_bundle,
)
from colab.generate_notebooks import (  # type: ignore[import-not-found]  # noqa: E402
    PHASE2_NOTEBOOK_NAME,
    RL_NOTEBOOK_NAME,
    build_phase25_3_rl_notebook,
    build_phase2_notebook,
)
from DanKS_v4.core.schema import SCHEMA_VERSION  # noqa: E402
from DanKS_v4.rl.train_rl_v4 import build_arg_parser as build_rl_arg_parser  # noqa: E402
from DanKS_v4.training.phase2_pipeline import (  # noqa: E402
    build_arg_parser as build_phase2_arg_parser,
)

REAL_BUNDLE_ZIP = _REPO_ROOT / "runs" / "colab_v4_l4" / "danks_v4_colab_l4_bundle.zip"
REAL_SIDECAR_MANIFEST = _REPO_ROOT / "runs" / "colab_v4_l4" / "bundle_manifest.json"
PHASE2_NB_PATH = _COLAB_DIR / PHASE2_NOTEBOOK_NAME
RL_NB_PATH = _COLAB_DIR / RL_NOTEBOOK_NAME
GUIDE_PATH = _COLAB_DIR / "LOCAL_TIER2_PROMOTION_GUIDE.md"

TRUE_V3_U50_PATH = (
    r"D:\project\guance\local_data\models\catalog\danks-v3-newretv3-hco-u000050"
    r"\weights\newretv3_hco_u000050.pt"
)


def _extract_cli_flags_from_commands(
    code_sources: list[str],
    var_names: set[str],
) -> set[str]:
    """Extract all literal ``--flag`` strings assigned to or appended onto ``var_names``."""
    flags: set[str] = set()
    for src in code_sources:
        tree = ast.parse(src, feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if any(t in var_names for t in targets) and isinstance(node.value, ast.List):
                    for elt in node.value.elts:
                        if (
                            isinstance(elt, ast.Constant)
                            and isinstance(elt.value, str)
                            and elt.value.startswith("--")
                        ):
                            flags.add(elt.value)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in var_names
                    and node.func.attr in ("append", "extend")
                ):
                    for arg in node.args:
                        if (
                            isinstance(arg, ast.Constant)
                            and isinstance(arg.value, str)
                            and arg.value.startswith("--")
                        ):
                            flags.add(arg.value)
                        elif isinstance(arg, (ast.List, ast.Tuple)):
                            for elt in arg.elts:
                                if (
                                    isinstance(elt, ast.Constant)
                                    and isinstance(elt.value, str)
                                    and elt.value.startswith("--")
                                ):
                                    flags.add(elt.value)
    return flags


def _load_nb_embedded_verifiers(nb_path: Path, code_cell_idx: int) -> dict[str, object]:
    """Compile and return the embedded zip/extracted verifiers from a notebook code cell."""
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    src = "".join(code_cells[code_cell_idx]["source"])
    tree = ast.parse(src, feature_version=(3, 10))
    wanted_names = {
        "EXPECTED_BUNDLE_SCHEMA",
        "EXPECTED_SCHEMA_VERSION",
        "EXPECTED_BLIND_47_SHA256",
        "BLIND_47_REL",
        "MANIFEST_NAME",
        "REQUIRED_CORE_PATHS",
        "FORBIDDEN_PATTERNS",
        "_assert_rel_posix_allowed",
        "_validate_manifest_dict",
        "verify_zip_before_extract",
        "verify_extracted_bundle",
    }
    helper_nodes = [
        n
        for n in tree.body
        if (isinstance(n, ast.FunctionDef) and n.name in wanted_names)
        or (
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in wanted_names for t in n.targets)
        )
    ]
    helper_mod = ast.Module(body=helper_nodes, type_ignores=[])
    ns: dict[str, object] = {
        "Path": Path,
        "json": json,
        "hashlib": __import__("hashlib"),
        "zipfile": zipfile,
    }
    exec(compile(helper_mod, f"<{nb_path.name}:verifiers>", "exec"), ns)
    assert "verify_zip_before_extract" in ns
    assert "verify_extracted_bundle" in ns
    return ns


def _assert_ast_no_v3_or_tier2_exec(code_sources: list[str], nb_name: str) -> None:
    """Assert notebook code cells never import v3/NewRet or call run_tier2_local_v3_duel."""
    for idx, src in enumerate(code_sources):
        tree = ast.parse(src, filename=f"{nb_name}:code_{idx}", feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    low = alias.name.lower()
                    assert not (
                        alias.name == "DanKS"
                        or alias.name.startswith("DanKS.")
                        or "newret" in low
                        or "versions.v3" in low
                    ), f"{nb_name} cell {idx} imports forbidden module: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                low_mod = mod.lower()
                assert not (
                    mod == "DanKS"
                    or mod.startswith("DanKS.")
                    or "newret" in low_mod
                    or "versions.v3" in low_mod
                ), f"{nb_name} cell {idx} imports from forbidden module: {mod}"
                for alias in node.names:
                    assert alias.name != "run_tier2_local_v3_duel", (
                        f"{nb_name} cell {idx} imports run_tier2_local_v3_duel!"
                    )
                    assert "newret" not in alias.name.lower(), (
                        f"{nb_name} cell {idx} imports forbidden NewRet symbol: {alias.name}"
                    )
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name):
                    assert fn.id != "run_tier2_local_v3_duel", (
                        f"{nb_name} cell {idx} executes run_tier2_local_v3_duel!"
                    )
                    assert "newret" not in fn.id.lower(), (
                        f"{nb_name} cell {idx} calls forbidden NewRet symbol: {fn.id}"
                    )
                elif isinstance(fn, ast.Attribute):
                    assert fn.attr != "run_tier2_local_v3_duel", (
                        f"{nb_name} cell {idx} executes .{fn.attr}()!"
                    )
                    assert "newret" not in fn.attr.lower(), (
                        f"{nb_name} cell {idx} calls forbidden NewRet attribute: .{fn.attr}()"
                    )


def _rewrite_zip_with_override(
    src_zip: Path,
    dst_zip: Path,
    *,
    replace_member: tuple[str, bytes] | None = None,
    add_member: tuple[str, bytes] | None = None,
) -> None:
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(dst_zip, "w") as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if replace_member is not None and info.filename == replace_member[0]:
                data = replace_member[1]
            zout.writestr(info, data)
        if add_member is not None:
            zout.writestr(add_member[0], add_member[1])


# ---------------------------------------------------------------------------
# Test 1: build_bundle into tmp_path + verify_bundle_zip + red-line & tamper guards
# ---------------------------------------------------------------------------


def test_build_bundle_and_verify_redline_guards(tmp_path: Path) -> None:
    zip_a = tmp_path / "run_a" / "bundle.zip"
    zip_b = tmp_path / "run_b" / "bundle.zip"

    manifest_a = build_bundle(zip_a, repo_root=_REPO_ROOT, write_sidecar_manifest=True)
    manifest_b = build_bundle(zip_b, repo_root=_REPO_ROOT, write_sidecar_manifest=False)

    # Byte-for-byte deterministic build & identical manifests.
    assert manifest_a == manifest_b
    assert zip_a.read_bytes() == zip_b.read_bytes()

    sidecar = zip_a.parent / MANIFEST_FILENAME
    assert sidecar.is_file()
    assert json.loads(sidecar.read_text(encoding="utf-8")) == manifest_a

    # Verify zip passes 100% SHA-256, schema, blind_47 lock, and zero forbidden patterns.
    assert SCHEMA_VERSION == "danks_v4_schema_v2"
    report = verify_bundle_zip(zip_a)
    assert report["verified"] is True
    assert report["bundle_schema"] == BUNDLE_SCHEMA
    assert report["schema_version"] == "danks_v4_schema_v2"
    assert report["schema_version"] == SCHEMA_VERSION
    assert report["blind_47_sha256"] == LOCKED_BLIND_47_SHA256
    assert report["file_count"] == len(manifest_a["files"])
    assert report["stored_files"] == 2  # kscb_clean.jsonl.gz + fabledan_weights.npz

    with zipfile.ZipFile(zip_a, "r") as zf:
        names = zf.namelist()
        assert MANIFEST_FILENAME in names
        for name in names:
            assert "\\" not in name
            assert_entry_allowed(name)

    # Verify strictly the 8 Phase 0 files exist under versions/v4/data_clean/.
    data_entries = sorted(
        k.split("versions/v4/data_clean/", 1)[1]
        for k in manifest_a["files"]
        if k.startswith("versions/v4/data_clean/")
    )
    assert data_entries == sorted(PHASE0_DATA_FILES)
    assert manifest_a["files"][BLIND_47_REL_PATH]["sha256"] == LOCKED_BLIND_47_SHA256

    # Verify versions/v4/native/** pure-text C++20 sources are packaged & verified in manifest.
    native_entries = sorted(
        k for k in manifest_a["files"] if k.startswith("versions/v4/native/")
    )
    assert len(native_entries) >= 15, f"Expected native C++20 sources in bundle, got {native_entries}"
    for req_native in (
        "versions/v4/native/build_native.py",
        "versions/v4/native/generate_cpp_schema.py",
        "versions/v4/native/CMakeLists.txt",
        "versions/v4/native/src/env_pool.cpp",
        "versions/v4/native/src/bindings.cpp",
        "versions/v4/native/include/danks_v4/schema_constants.hpp",
    ):
        assert req_native in manifest_a["files"], f"Missing required native file: {req_native}"
        assert int(manifest_a["files"][req_native]["size_bytes"]) > 0
    for n_entry in native_entries:
        assert Path(n_entry).suffix.lower() in {".hpp", ".h", ".cpp", ".txt", ".py"}
        assert "build/" not in n_entry.lower()

    # _collect_native_tree MUST reject any compiled binary dropped inside versions/v4/native/.
    fake_native = tmp_path / "fake_native_src"
    fake_native.mkdir()
    (fake_native / "ok.hpp").write_text("// header\n", encoding="utf-8")
    (fake_native / "_danks_v4_cpp.so").write_bytes(b"\x7fELF")
    with pytest.raises(ValueError, match="Forbidden native binary"):
        _collect_native_tree(fake_native, "versions/v4/native")

    # Negative guard checks: assert_entry_allowed rejects all forbidden patterns incl. native binaries & build/.
    bad_pattern_samples = [
        "versions/v3/DanKS/model.py",
        "DanKS_v4/NewRet_helper.py",
        "data/guance_capture.json",
        "guandan/__pycache__/moves.cpython-312.pyc",
        "versions/v4/DanKS_v4/foo.pyo",
        "exports/best.pt",
        "exports/best.pth",
        "exports/model.onnx",
        "db/records.sqlite",
        "db/guance.db",
        "db/records.db",
        "versions/v4/native/_danks_v4_cpp.so",
        "versions/v4/native/_danks_v4_cpp.cpython-312-x86_64-linux-gnu.so",
        "versions/v4/native/libfoo.so.1",
        "versions/v4/native/_danks_v4_cpp.pyd",
        "versions/v4/native/test_move_gen_edges.exe",
        "versions/v4/native/obj/env_pool.o",
        "versions/v4/native/obj/env_pool.obj",
        "versions/v4/native/libwinpthread-1.dll",
        "versions/v4/native/libdanks.a",
        "versions/v4/native/python312.lib",
        "build/native_v4/_danks_v4_cpp.so",
        "build/native_v4/notes.txt",
        "versions/v4/native/build/notes.txt",
        "versions/v4/.DS_Store",
    ]
    bad_structural_samples = [
        "guandan\\engine\\moves.py",
        "../escape.py",
        "/abs/path.py",
    ]
    bad_samples = [*bad_pattern_samples, *bad_structural_samples]
    for bad in bad_pattern_samples:
        with pytest.raises(ValueError, match="Forbidden pattern"):
            assert_entry_allowed(bad)
    for bad in bad_structural_samples:
        with pytest.raises(ValueError):
            assert_entry_allowed(bad)

    nb_verifiers = _load_nb_embedded_verifiers(PHASE2_NB_PATH, code_cell_idx=2)
    rl_nb_verifiers = _load_nb_embedded_verifiers(RL_NB_PATH, code_cell_idx=1)
    assert nb_verifiers["EXPECTED_SCHEMA_VERSION"] == "danks_v4_schema_v2"
    assert rl_nb_verifiers["EXPECTED_SCHEMA_VERSION"] == "danks_v4_schema_v2"
    nb_verify_zip = nb_verifiers["verify_zip_before_extract"]
    p2_assert_allowed = nb_verifiers["_assert_rel_posix_allowed"]
    rl_assert_allowed = rl_nb_verifiers["_assert_rel_posix_allowed"]

    for bad in bad_pattern_samples:
        with pytest.raises(RuntimeError, match="Forbidden pattern"):
            p2_assert_allowed(bad)  # type: ignore[operator]
        with pytest.raises(RuntimeError, match="Forbidden pattern"):
            rl_assert_allowed(bad)  # type: ignore[operator]
    for bad in bad_structural_samples:
        with pytest.raises(RuntimeError):
            p2_assert_allowed(bad)  # type: ignore[operator]
        with pytest.raises(RuntimeError):
            rl_assert_allowed(bad)  # type: ignore[operator]
    # Directory entry "build/" with allow_trailing_slash=True MUST be rejected.
    for nb_assert_fn in (p2_assert_allowed, rl_assert_allowed):
        with pytest.raises(RuntimeError, match="Forbidden pattern"):
            nb_assert_fn("build/", allow_trailing_slash=True)  # type: ignore[operator]
        with pytest.raises(RuntimeError, match="Forbidden pattern"):
            nb_assert_fn("versions/v4/native/build/", allow_trailing_slash=True)  # type: ignore[operator]

    # Positive hygiene checks: benign multi-dot / "rebuild" names MUST NOT false-positive on .o/.a/.pt/.db/build/.
    benign_samples = [
        "versions/v4/DanKS_v4/model.opt.py",
        "versions/v4/DanKS_v4/data.archive.py",
        "versions/v4/DanKS_v4/rebuild/util.py",
        "versions/v4/DanKS_v4/prebuild/model.py",
        "versions/v4/DanKS_v4/build_helper.py",
        "versions/v4/DanKS_v4/foo.pt_utils.py",
        "versions/v4/DanKS_v4/foo.db_utils.py",
    ]
    for benign in benign_samples:
        assert_entry_allowed(benign)
        p2_assert_allowed(benign)  # type: ignore[operator]
        rl_assert_allowed(benign)  # type: ignore[operator]
    p2_assert_allowed("versions/v4/DanKS_v4/rebuild/", allow_trailing_slash=True)  # type: ignore[operator]
    rl_assert_allowed("versions/v4/DanKS_v4/rebuild/", allow_trailing_slash=True)  # type: ignore[operator]

    # Negative zip test 1: forbidden entry injection (versions/v3 & native binaries / build/).
    for tag, bad_member in (
        ("v3", "versions/v3/leak.py"),
        ("so", "build/native_v4/_danks_v4_cpp.so"),
        ("pyd", "versions/v4/native/_danks_v4_cpp.pyd"),
        ("exe", "versions/v4/native/test_env_pool_stress.exe"),
        ("o", "versions/v4/native/env_pool.o"),
        ("obj", "versions/v4/native/env_pool.obj"),
        ("dll", "versions/v4/native/libwinpthread-1.dll"),
    ):
        z_forb = tmp_path / f"forbidden_{tag}.zip"
        _rewrite_zip_with_override(zip_a, z_forb, add_member=(bad_member, b"x = 1\n"))
        with pytest.raises(ValueError, match="Forbidden pattern"):
            verify_bundle_zip(z_forb)
        with pytest.raises(RuntimeError, match="Forbidden pattern"):
            nb_verify_zip(z_forb)  # type: ignore[operator]

    # Negative zip test 2: zip-slip traversal (../escape.py) and absolute path (/abs/path.py).
    z_slip = tmp_path / "zip_slip.zip"
    _rewrite_zip_with_override(zip_a, z_slip, add_member=("../escape.py", b"x = 1\n"))
    with pytest.raises(ValueError, match="traversal"):
        verify_bundle_zip(z_slip)
    with pytest.raises(RuntimeError, match="traversal"):
        nb_verify_zip(z_slip)  # type: ignore[operator]

    z_abs = tmp_path / "zip_abs.zip"
    _rewrite_zip_with_override(zip_a, z_abs, add_member=("/abs/path.py", b"x = 1\n"))
    with pytest.raises(ValueError, match="slash"):
        verify_bundle_zip(z_abs)
    with pytest.raises(RuntimeError, match="absolute"):
        nb_verify_zip(z_abs)  # type: ignore[operator]

    # Negative zip test 3: 1-byte SHA-256 content corruption preserving exact size.
    with zipfile.ZipFile(zip_a, "r") as zf:
        orig_bytes = zf.read("guandan/__init__.py")
    corrupt_bytes = bytes([orig_bytes[0] ^ 0x01]) + orig_bytes[1:]
    assert len(corrupt_bytes) == len(orig_bytes) and corrupt_bytes != orig_bytes
    z_corrupt = tmp_path / "corrupt_sha.zip"
    _rewrite_zip_with_override(
        zip_a, z_corrupt, replace_member=("guandan/__init__.py", corrupt_bytes)
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundle_zip(z_corrupt)


# ---------------------------------------------------------------------------
# Test 2: Negative guards on verify_extracted_bundle (host AND notebook-embedded)
# ---------------------------------------------------------------------------


def test_verify_extracted_bundle_negative_guards(tmp_path: Path) -> None:
    base_dir = tmp_path / "extracted_ok"
    with zipfile.ZipFile(REAL_BUNDLE_ZIP, "r") as zf:
        zf.extractall(base_dir)

    p2_verifiers = _load_nb_embedded_verifiers(PHASE2_NB_PATH, code_cell_idx=2)
    rl_verifiers = _load_nb_embedded_verifiers(RL_NB_PATH, code_cell_idx=1)
    assert p2_verifiers["FORBIDDEN_PATTERNS"] == FORBIDDEN_ENTRY_PATTERNS
    assert rl_verifiers["FORBIDDEN_PATTERNS"] == FORBIDDEN_ENTRY_PATTERNS
    assert set(p2_verifiers["REQUIRED_CORE_PATHS"]) == set(REQUIRED_CORE_PATHS)  # type: ignore[arg-type]
    assert set(rl_verifiers["REQUIRED_CORE_PATHS"]) == set(REQUIRED_CORE_PATHS)  # type: ignore[arg-type]
    verifiers = (
        ("host", verify_extracted_bundle, ValueError),
        ("nb_phase2", p2_verifiers["verify_extracted_bundle"], RuntimeError),
        ("nb_rl", rl_verifiers["verify_extracted_bundle"], RuntimeError),
    )

    for _, fn, _ in verifiers:
        rep = fn(base_dir)  # type: ignore[operator]
        assert rep["verified"] is True

    # Case A: extra unlisted benign file on disk must be rejected.
    case_extra = tmp_path / "case_extra"
    shutil.copytree(base_dir, case_extra)
    (case_extra / "unlisted_extra.txt").write_text("sneaky", encoding="utf-8")
    for label, fn, exc_t in verifiers:
        with pytest.raises(exc_t, match="mismatch"):
            fn(case_extra)  # type: ignore[operator]

    # Case B: extra forbidden file (.pt or build/native_v4/_danks_v4_cpp.so) on disk must be rejected.
    case_forb = tmp_path / "case_forb"
    shutil.copytree(base_dir, case_forb)
    (case_forb / "sneaky.pt").write_bytes(b"weights")
    for label, fn, exc_t in verifiers:
        with pytest.raises(exc_t, match="Forbidden pattern"):
            fn(case_forb)  # type: ignore[operator]

    case_forb_so = tmp_path / "case_forb_so"
    shutil.copytree(base_dir, case_forb_so)
    (case_forb_so / "build" / "native_v4").mkdir(parents=True)
    (case_forb_so / "build" / "native_v4" / "_danks_v4_cpp.so").write_bytes(b"\x7fELF")
    for label, fn, exc_t in verifiers:
        with pytest.raises(exc_t, match="Forbidden pattern"):
            fn(case_forb_so)  # type: ignore[operator]

    # Case C: omitted BLIND_47_REL_PATH in manifest["files"] must be rejected.
    case_no_b47 = tmp_path / "case_no_b47"
    shutil.copytree(base_dir, case_no_b47)
    m_path = case_no_b47 / MANIFEST_FILENAME
    m = json.loads(m_path.read_text(encoding="utf-8"))
    b47_sz = int(m["files"].pop(BLIND_47_REL_PATH)["size_bytes"])
    m["file_count"] = len(m["files"])
    m["total_uncompressed_bytes"] = int(m["total_uncompressed_bytes"]) - b47_sz
    m_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    (case_no_b47 / BLIND_47_REL_PATH).unlink()
    for label, fn, exc_t in verifiers:
        with pytest.raises(exc_t):
            fn(case_no_b47)  # type: ignore[operator]

    # Case D: wrong schema_version in manifest must be rejected.
    case_schema = tmp_path / "case_schema"
    shutil.copytree(base_dir, case_schema)
    ms_path = case_schema / MANIFEST_FILENAME
    ms = json.loads(ms_path.read_text(encoding="utf-8"))
    ms["schema_version"] = "danks_v4_schema_v999_wrong"
    ms_path.write_text(json.dumps(ms, indent=2), encoding="utf-8")
    for label, fn, exc_t in verifiers:
        with pytest.raises(exc_t, match="schema_version"):
            fn(case_schema)  # type: ignore[operator]

    # Case E: 1-byte tampered on-disk file SHA-256 (same size) must be rejected.
    case_tamper = tmp_path / "case_tamper"
    shutil.copytree(base_dir, case_tamper)
    target = case_tamper / "guandan" / "__init__.py"
    raw = target.read_bytes()
    target.write_bytes(bytes([raw[0] ^ 0xFF]) + raw[1:])
    for label, fn, exc_t in verifiers:
        with pytest.raises(exc_t, match="SHA-256 mismatch"):
            fn(case_tamper)  # type: ignore[operator]


# ---------------------------------------------------------------------------
# Test 3: Real built artifact verification & compactness
# ---------------------------------------------------------------------------


def test_real_built_bundle_artifact_and_sidecar() -> None:
    assert REAL_BUNDLE_ZIP == DEFAULT_OUTPUT_ZIP
    assert REAL_BUNDLE_ZIP.is_file(), f"Missing built bundle zip: {REAL_BUNDLE_ZIP}"
    assert REAL_SIDECAR_MANIFEST.is_file(), f"Missing sidecar manifest: {REAL_SIDECAR_MANIFEST}"

    size_bytes = REAL_BUNDLE_ZIP.stat().st_size
    assert size_bytes < 65 * 1024 * 1024, (
        f"Bundle zip exceeds 65 MB limit: {size_bytes / (1024**2):.2f} MB"
    )

    report = verify_bundle_zip(REAL_BUNDLE_ZIP)
    assert report["verified"] is True
    assert report["schema_version"] == "danks_v4_schema_v2"
    assert report["blind_47_sha256"] == LOCKED_BLIND_47_SHA256

    sidecar = json.loads(REAL_SIDECAR_MANIFEST.read_text(encoding="utf-8"))
    assert sidecar == report["manifest"]

    guide_text = GUIDE_PATH.read_text(encoding="utf-8")
    assert len(guide_text) > 1000
    assert TRUE_V3_U50_PATH in guide_text
    assert "rl_phase25_v4w4_50k" in guide_text
    assert "rl_phase3_v4w4_prod" in guide_text


# ---------------------------------------------------------------------------
# Test 4: Both .ipynb notebooks (nbformat 4.5, Py3.10 AST, CLI flags, edge cases, sync)
# ---------------------------------------------------------------------------


def test_notebooks_structure_ast_cli_flags_and_edge_cases(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    p2_disk = json.loads(PHASE2_NB_PATH.read_text(encoding="utf-8"))
    rl_disk = json.loads(RL_NB_PATH.read_text(encoding="utf-8"))

    # Both saved notebooks stay 100% in sync with generate_notebooks.py.
    assert p2_disk == build_phase2_notebook()
    assert rl_disk == build_phase25_3_rl_notebook()

    for nb_name, nb, expected_code_cells in (
        (PHASE2_NOTEBOOK_NAME, p2_disk, 7),
        (RL_NOTEBOOK_NAME, rl_disk, 8),
    ):
        assert nb["nbformat"] == 4
        assert nb["nbformat_minor"] >= 5
        meta = nb["metadata"]
        assert meta.get("accelerator") == "GPU"
        assert meta.get("colab", {}).get("gpuType") == "L4"

        cells = nb["cells"]
        assert len(cells) >= expected_code_cells + 1
        ids = [c["id"] for c in cells]
        assert len(ids) == len(set(ids)), f"Duplicate cell IDs in {nb_name}"

        md_cells = [c for c in cells if c["cell_type"] == "markdown"]
        code_cells = [c for c in cells if c["cell_type"] == "code"]
        assert len(md_cells) >= 1
        assert len(code_cells) == expected_code_cells

        code_sources: list[str] = []
        for idx, c in enumerate(code_cells):
            src = "".join(c["source"])
            assert src.strip(), f"Empty code cell {idx} in {nb_name}"
            for line in src.splitlines():
                stripped = line.lstrip()
                assert not stripped.startswith("%"), f"IPython magic found in {nb_name}: {line}"
                assert not stripped.startswith("!"), f"Shell bang found in {nb_name}: {line}"
            # Enforce Python 3.10 AST syntax compatibility mechanically.
            ast.parse(src, filename=f"{nb_name}:cell_{idx}", feature_version=(3, 10))
            code_sources.append(src)

        # Neither notebook may import or execute NewRet / v3 / run_tier2_local_v3_duel in Colab.
        _assert_ast_no_v3_or_tier2_exec(code_sources, nb_name)

    # Verify every CLI flag referenced for phase2_pipeline.py exists in its ArgumentParser.
    p2_code_sources = ["".join(c["source"]) for c in p2_disk["cells"] if c["cell_type"] == "code"]
    p2_flags = _extract_cli_flags_from_commands(p2_code_sources, {"smoke_cmd", "phase2_cmd"})
    assert p2_flags, "Failed to extract CLI flags from Phase 2 notebook"
    p2_parser_opts = set(build_phase2_arg_parser()._option_string_actions.keys())
    unknown_p2 = sorted(p2_flags - p2_parser_opts)
    assert not unknown_p2, f"Unknown phase2_pipeline.py flags in Notebook A: {unknown_p2}"

    # Verify every CLI flag referenced for train_rl_v4.py exists in its ArgumentParser.
    rl_code_sources = ["".join(c["source"]) for c in rl_disk["cells"] if c["cell_type"] == "code"]
    rl_flags = _extract_cli_flags_from_commands(rl_code_sources, {"smoke_cmd", "bot_cmd", "rl_cmd"})
    assert "--no-eval-use-shm" in rl_flags
    assert "--eval-blind" in rl_flags
    assert "--blind-path" in rl_flags
    assert "--manifest-path" in rl_flags
    assert "--target-games" in rl_flags
    assert "--ref-anchor" in rl_flags
    assert "--league-opponents" in rl_flags
    assert "--league-partners" in rl_flags
    rl_parser_opts = set(build_rl_arg_parser()._option_string_actions.keys())
    unknown_rl = sorted(rl_flags - rl_parser_opts)
    assert not unknown_rl, f"Unknown train_rl_v4.py flags in Notebook B: {unknown_rl}"

    # Verify BOTH notebooks use hardware-native BF16 capability check (matching amp_utils.py).
    for nb_label, hw_cell_src in (
        ("Phase2", p2_code_sources[1]),
        ("RL", rl_code_sources[1]),
    ):
        assert "torch.cuda.get_device_capability(0)" in hw_cell_src, nb_label
        assert "cap >= (8, 0)" in hw_cell_src, nb_label
        assert "including_emulation=False" in hw_cell_src, nb_label

    # Verify BOTH notebooks build native binaries OUTSIDE LOCAL_BUNDLE (/content/danks_v4_work/native_v4).
    for nb_label, native_cell_src in (
        ("Phase2", p2_code_sources[3]),
        ("RL", rl_code_sources[2]),
    ):
        assert 'importlib.util.find_spec("pybind11") is None' in native_cell_src, nb_label
        assert '"build_native.py"' in native_cell_src, nb_label
        assert '"--out-dir"' in native_cell_src, nb_label
        assert '"/content/danks_v4_work/native_v4"' in native_cell_src, nb_label
        assert '"--cache-dir"' in native_cell_src, nb_label
        assert '"native_cache"' in native_cell_src, nb_label
        assert '"--verify"' in native_cell_src, nb_label
        assert 'os.environ["DANKS_V4_NATIVE_DIR"] = str(NATIVE_OUT_DIR)' in native_cell_src, nb_label
        assert "native_bridge.native_status()" in native_cell_src, nb_label

    # Verify ALL SUBPROC_ENV["DANKS_V4_NATIVE_DIR"] fallbacks point outside LOCAL_BUNDLE.
    for cell_label, src in (
        ("Phase2 Cell 4", p2_code_sources[4]),
        ("Phase2 Cell 5", p2_code_sources[5]),
        ("RL Cell 2c", rl_code_sources[3]),
        ("RL Cell 3", rl_code_sources[4]),
        ("RL Cell 4", rl_code_sources[5]),
    ):
        assert '"/content/danks_v4_work/native_v4"' in src, cell_label
        assert '"DANKS_V4_NATIVE_DIR"' in src, cell_label
    for nb_label, all_srcs in (("Phase2", p2_code_sources), ("RL", rl_code_sources)):
        for src in all_srcs:
            assert 'LOCAL_BUNDLE / "build" / "native_v4"' not in src, nb_label
            assert 'BUNDLE_DIR / "build" / "native_v4"' not in src, nb_label

    # Verify Notebook A (DanKS v4.5-Full Schema v2) Drive isolation, docs, and CSR disk floor.
    p2_md = "".join("".join(c["source"]) for c in p2_disk["cells"] if c["cell_type"] == "markdown")
    assert "DanKS v4.5-Full" in p2_md
    assert "Schema v2" in p2_md
    assert "~9M pure zero-search neural net" in p2_md
    assert "extract_bc_game" in p2_md
    assert "MyDrive/danks_v4/phase2_v45/" in p2_md

    p2_cell1 = p2_code_sources[0]
    assert 'WORK_DIR = Path("/content/danks_v4_work/phase2_v45")' in p2_cell1
    assert 'DRIVE_PHASE2_DIR = DRIVE_ROOT / "phase2_v45"' in p2_cell1
    assert "RUN_ISOLATED_SMOKE = False" in p2_cell1
    assert "MAX_ACTION_TOKENS = 32768" in p2_cell1
    assert "MAX_STEPS_PER_BATCH = 512" in p2_cell1
    assert 'AMP_DTYPE = "bfloat16"' in p2_cell1

    p2_cell2 = p2_code_sources[1]
    assert "if effective_gb < 30.0:" in p2_cell2
    assert "ACTION_DIM=128" in p2_cell2

    # Verify DanKS v4.5-League (PSRO Multi-Style League + FCP + EMA) & all 7 legacy routes.
    rl_md = "".join("".join(c["source"]) for c in rl_disk["cells"] if c["cell_type"] == "markdown")
    assert "DanKS v4.5-League" in rl_md
    assert "PSRO Multi-Style League + FCP Partners + EMA Anchor" in rl_md
    assert "DanKS v4.5-Full" in rl_md
    assert "Schema v2" in rl_md
    assert "~9M Pure Zero-Search Neural Net" in rl_md
    assert "Wave 5 Rev 2" in rl_md
    assert "T4 High-RAM" in rl_md
    assert 'RUN_MODE = "phase3_l4_v45_league_500k"' in rl_md
    assert 'RUN_MODE = "phase3_l4_v45_500k"' in rl_md
    assert "STOP_AT_GAMES = 100_000" in rl_md
    assert "LEAGUE_BOT_GAMES = 30_000" in rl_md
    assert "MyDrive/danks_v4/phase2_v45/exports/" in rl_md
    assert "rl_phase3_v45_league_prod" in rl_md
    assert "league_v45_bots" in rl_md
    assert "phase3_l4_v45_style_aggro" in rl_md
    assert "phase3_l4_v45_style_control" in rl_md
    assert "phase3_l4_v45_style_exploiter" in rl_md
    assert "--league-opponents" in rl_md
    assert "--league-partners" in rl_md
    assert "rl_phase3_v45_prod" in rl_md
    assert "rl_phase3_v4w5_gen2b_prod" in rl_md
    assert "rl_phase3_v4w5_gen2_prod" in rl_md
    assert "rl_phase3_v4w5_v2_prod" in rl_md
    assert "rl_phase25_v4w5_cpp_50k" in rl_md
    assert "rl_phase3_v4w5_prod" in rl_md
    assert "T=0.95, ent=0.0012, ref_kl=0.018->0.008, lr=2.0e-5->5.0e-6" in rl_md
    assert "74% self-play" in rl_md
    assert "seed_pfsp_with_hco_winner=False" in rl_md
    assert "--ref-anchor" in rl_md
    assert "games_per_update=512" in rl_md
    assert "eval_pairs=250" in rl_md
    assert "/content/danks_v4_work/native_v4" in rl_md
    assert "FP32" in rl_md
    assert "cpp_envpool" in rl_md

    rl_cell1 = rl_code_sources[0]
    assert 'RUN_MODE = "phase3_l4_v45_league_500k"' in rl_cell1
    assert '# RUN_MODE = "phase3_l4_v45_500k"' in rl_cell1
    assert '# RUN_MODE = "phase3_l4_gen2b_500k"' in rl_cell1
    assert '# RUN_MODE = "phase3_l4_gen2_500k"' in rl_cell1
    assert '# RUN_MODE = "phase3_l4_v2_500k"' in rl_cell1
    assert '# RUN_MODE = "phase3_l4_500k"' in rl_cell1
    assert '# RUN_MODE = "phase25_l4_50k"' in rl_cell1
    assert '# RUN_MODE = "phase3_l4_1m"' in rl_cell1
    assert 'IS_V45_LEAGUE_MODE = (RUN_MODE == "phase3_l4_v45_league_500k")' in rl_cell1
    assert 'IS_GEN2_MODE = RUN_MODE in ("phase3_l4_gen2_500k", "phase3_l4_gen2b_500k")' in rl_cell1
    assert "STOP_AT_GAMES = 100_000" in rl_cell1
    assert "LEAGUE_BOT_GAMES = 30_000" in rl_cell1
    assert 'BACKEND = "cpp_envpool"' in rl_cell1
    assert "RUN_NATIVE_SANITIZER_CHECK = False" in rl_cell1
    assert 'DRIVE_V45_BASE_DIR = DRIVE_ROOT / "rl_phase3_v45_prod"' in rl_cell1
    assert 'LOCAL_V45_BASE = Path("/content/danks_v4_work/v45_base_anchor")' in rl_cell1
    assert 'DRIVE_LEAGUE_BOTS_DIR = DRIVE_ROOT / "league_v45_bots"' in rl_cell1
    assert 'LOCAL_LEAGUE_BOTS_DIR = Path("/content/danks_v4_work/league_v45_bots")' in rl_cell1
    assert 'GEN1_ANCHOR_DRIVE_DIR = DRIVE_ROOT / "rl_phase3_v4w5_v2_prod"' in rl_cell1
    assert 'LOCAL_GEN1_ANCHOR = Path("/content/danks_v4_work/gen1_anchor")' in rl_cell1
    assert 'DRIVE_PHASE2_EXPORTS = DRIVE_PHASE2_DIR / "exports"' in rl_cell1
    assert '"phase2_v45"' in rl_cell1
    assert '"rl_phase3_v45_league_prod"' in rl_cell1
    assert '"league_v45_bots"' in rl_cell1
    assert '"rl_phase3_v45_prod"' in rl_cell1
    assert '"rl_phase3_v4w5_gen2b_prod"' in rl_cell1
    assert '"rl_phase3_v4w5_gen2_prod"' in rl_cell1
    assert '"rl_phase3_v4w5_v2_prod"' in rl_cell1
    assert '"rl_phase25_v4w5_cpp_50k"' in rl_cell1
    assert '"rl_phase3_v4w5_prod"' in rl_cell1
    assert '"rl_phase25_v4w5_50k"' not in rl_cell1
    assert '"rl_phase25_v4w4_50k"' not in rl_cell1
    assert '"rl_phase3_v4w4_prod"' not in rl_cell1
    assert '"rl_phase3_prod"' not in rl_cell1
    assert '"rl_phase25_50k"' not in rl_cell1
    assert "min(16, max(2, int((os.cpu_count() or 8) * 1.5)))" in rl_cell1

    # Mechanically verify Cell 1 VALID_RUN_MODES, IS_V45_LEAGUE_MODE, IS_GEN2_MODE, and isolated routing for all 8 RUN_MODE values.
    c1_tree = ast.parse(rl_cell1, filename="<rl_cell1>", feature_version=(3, 10))
    valid_modes_nodes = [
        n
        for n in c1_tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "VALID_RUN_MODES" for t in n.targets)
    ]
    assert len(valid_modes_nodes) == 1
    vm_ns: dict[str, object] = {}
    exec(compile(ast.Module(body=valid_modes_nodes, type_ignores=[]), "<rl_c1_vm>", "exec"), vm_ns)
    assert vm_ns["VALID_RUN_MODES"] == (
        "phase3_l4_v45_league_500k",
        "phase3_l4_v45_500k",
        "phase25_l4_50k",
        "phase3_l4_500k",
        "phase3_l4_v2_500k",
        "phase3_l4_gen2_500k",
        "phase3_l4_gen2b_500k",
        "phase3_l4_1m",
    )

    mode_flag_nodes = [
        n
        for n in c1_tree.body
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id in ("IS_V45_LEAGUE_MODE", "IS_GEN2_MODE")
            for t in n.targets
        )
    ]
    assert len(mode_flag_nodes) == 2
    mode_flag_code = compile(ast.Module(body=mode_flag_nodes, type_ignores=[]), "<rl_c1_flags>", "exec")

    routing_nodes = [
        n
        for n in c1_tree.body
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Compare)
        and isinstance(n.test.left, ast.Name)
        and n.test.left.id == "RUN_MODE"
        and len(n.test.comparators) == 1
        and isinstance(n.test.comparators[0], ast.Constant)
        and n.test.comparators[0].value == "phase3_l4_v45_league_500k"
    ]
    assert len(routing_nodes) == 1, "Expected single RUN_MODE directory-routing if-chain in Cell 1"
    exports_assign_nodes = [
        n
        for n in c1_tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "DRIVE_PHASE2_EXPORTS" for t in n.targets)
    ]
    assert len(exports_assign_nodes) == 1
    routing_code = compile(
        ast.Module(body=[*routing_nodes, *exports_assign_nodes], type_ignores=[]),
        "<rl_c1_route>",
        "exec",
    )
    fake_drive_root = Path("/content/drive/MyDrive/danks_v4")
    expected_routes = {
        "phase3_l4_v45_league_500k": ("phase2_v45", "phase2_v45_exports", "rl_phase3_v45_league_prod", True, False),
        "phase3_l4_v45_500k": ("phase2_v45", "phase2_v45_exports", "rl_phase3_v45_prod", False, False),
        "phase3_l4_gen2b_500k": ("phase2", "phase2_exports", "rl_phase3_v4w5_gen2b_prod", False, True),
        "phase3_l4_gen2_500k": ("phase2", "phase2_exports", "rl_phase3_v4w5_gen2_prod", False, True),
        "phase3_l4_v2_500k": ("phase2", "phase2_exports", "rl_phase3_v4w5_v2_prod", False, False),
        "phase3_l4_500k": ("phase2", "phase2_exports", "rl_phase3_v4w5_prod", False, False),
        "phase3_l4_1m": ("phase2", "phase2_exports", "rl_phase3_v4w5_prod", False, False),
        "phase25_l4_50k": ("phase2", "phase2_exports", "rl_phase25_v4w5_cpp_50k", False, False),
    }
    assert set(expected_routes.keys()) == set(vm_ns["VALID_RUN_MODES"])  # type: ignore[arg-type]
    for mode_val, (exp_p2_dir, exp_local_exp, exp_rl_dir, exp_is_league, exp_is_gen2) in expected_routes.items():
        route_ns: dict[str, object] = {
            "Path": Path,
            "DRIVE_ROOT": fake_drive_root,
            "RUN_MODE": mode_val,
            "VALID_RUN_MODES": vm_ns["VALID_RUN_MODES"],
        }
        exec(mode_flag_code, route_ns)
        assert route_ns["IS_V45_LEAGUE_MODE"] is exp_is_league, mode_val
        assert route_ns["IS_GEN2_MODE"] is exp_is_gen2, mode_val
        exec(routing_code, route_ns)
        assert route_ns["DRIVE_PHASE2_DIR"] == fake_drive_root / exp_p2_dir, mode_val
        assert route_ns["DRIVE_PHASE2_EXPORTS"] == fake_drive_root / exp_p2_dir / "exports", mode_val
        assert route_ns["LOCAL_EXPORTS"] == Path("/content/danks_v4_work") / exp_local_exp, mode_val
        assert route_ns["DRIVE_RL_DIR"] == fake_drive_root / exp_rl_dir, mode_val
        assert route_ns["WORK_DIR"] == Path("/content/danks_v4_work") / exp_rl_dir, mode_val
        if exp_is_league:
            assert route_ns["DRIVE_V45_BASE_DIR"] == fake_drive_root / "rl_phase3_v45_prod"
            assert route_ns["LOCAL_V45_BASE"] == Path("/content/danks_v4_work/v45_base_anchor")
            assert route_ns["DRIVE_LEAGUE_BOTS_DIR"] == fake_drive_root / "league_v45_bots"
            assert route_ns["LOCAL_LEAGUE_BOTS_DIR"] == Path("/content/danks_v4_work/league_v45_bots")
    with pytest.raises(ValueError, match="Unsupported RUN_MODE"):
        exec(
            routing_code,
            {
                "Path": Path,
                "DRIVE_ROOT": fake_drive_root,
                "RUN_MODE": "invalid_mode",
                "VALID_RUN_MODES": vm_ns["VALID_RUN_MODES"],
            },
        )

    rl_cell2 = rl_code_sources[1]
    assert "float16 + GradScaler" in rl_cell2
    assert "BLIND_47_PATH" in rl_cell2
    assert "DATA_MANIFEST_PATH" in rl_cell2
    assert "room_blind_test_47.jsonl" in rl_cell2
    assert "data_manifest.json" in rl_cell2
    assert "if IS_GEN2_MODE:" in rl_cell2
    assert "GEN1_ANCHOR_DRIVE_DIR" in rl_cell2
    assert "LOCAL_GEN1_ANCHOR" in rl_cell2
    assert "if IS_V45_LEAGUE_MODE:" in rl_cell2
    assert "DRIVE_V45_BASE_DIR" in rl_cell2
    assert "LOCAL_V45_BASE" in rl_cell2
    assert "DRIVE_LEAGUE_BOTS_DIR" in rl_cell2
    assert "LOCAL_LEAGUE_BOTS_DIR" in rl_cell2
    assert "final_deploy.pt" in rl_cell2
    assert "best_model.pt" in rl_cell2
    assert "best_deploy.pt" in rl_cell2
    assert "best_meta.json" in rl_cell2

    # Mechanically verify Cell 2 Gen 1 anchor staging via IS_GEN2_MODE (missing check + copy + best_meta.json print).
    c2_tree = ast.parse(rl_cell2, filename="<rl_cell2>", feature_version=(3, 10))
    gen1_stage_nodes = [
        n
        for n in c2_tree.body
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Name)
        and n.test.id == "IS_GEN2_MODE"
    ]
    assert len(gen1_stage_nodes) == 1
    gen1_stage_code = compile(ast.Module(body=gen1_stage_nodes, type_ignores=[]), "<rl_c2_gen1>", "exec")
    gen1_drive_missing = tmp_path / "gen1_drive_missing"
    gen1_drive_missing.mkdir()
    gen1_local_dst = tmp_path / "gen1_local_dst"
    with pytest.raises(FileNotFoundError, match="rl_phase3_v4w5_v2_prod"):
        exec(
            gen1_stage_code,
            {
                "IS_GEN2_MODE": True,
                "RUN_MODE": "phase3_l4_gen2b_500k",
                "GEN1_ANCHOR_DRIVE_DIR": gen1_drive_missing,
                "LOCAL_GEN1_ANCHOR": gen1_local_dst,
                "shutil": shutil,
                "json": json,
            },
        )
    gen1_drive_ok = tmp_path / "gen1_drive_ok"
    gen1_drive_ok.mkdir()
    (gen1_drive_ok / "best_model.pt").write_bytes(b"gen1-model")
    (gen1_drive_ok / "best_deploy.pt").write_bytes(b"gen1-deploy")
    (gen1_drive_ok / "best_meta.json").write_text(
        json.dumps({"best_step": 977, "best_score": 0.5605}), encoding="utf-8"
    )
    capsys.readouterr()
    exec(
        gen1_stage_code,
        {
            "IS_GEN2_MODE": True,
            "RUN_MODE": "phase3_l4_gen2b_500k",
            "GEN1_ANCHOR_DRIVE_DIR": gen1_drive_ok,
            "LOCAL_GEN1_ANCHOR": gen1_local_dst,
            "shutil": shutil,
            "json": json,
        },
    )
    stage_out = capsys.readouterr().out
    assert (gen1_local_dst / "best_model.pt").read_bytes() == b"gen1-model"
    assert (gen1_local_dst / "best_deploy.pt").read_bytes() == b"gen1-deploy"
    assert (gen1_local_dst / "best_meta.json").is_file()
    assert "best_step=977" in stage_out
    assert "best_score=0.5605" in stage_out

    # Non-Gen-2 mode (IS_GEN2_MODE=False, incl. v4.5-League & v4.5-Full) must skip Gen 1 staging without error.
    for non_gen2_mode in ("phase3_l4_v45_league_500k", "phase3_l4_v45_500k", "phase3_l4_v2_500k"):
        gen1_local_skipped = tmp_path / f"gen1_local_skipped_{non_gen2_mode}"
        exec(
            gen1_stage_code,
            {
                "IS_GEN2_MODE": False,
                "RUN_MODE": non_gen2_mode,
                "GEN1_ANCHOR_DRIVE_DIR": gen1_drive_missing,
                "LOCAL_GEN1_ANCHOR": gen1_local_skipped,
                "shutil": shutil,
                "json": json,
            },
        )
        assert not gen1_local_skipped.exists()

    # Mechanically verify Cell 2 DanKS v4.5-League staging via IS_V45_LEAGUE_MODE:
    #   (a) missing v4.5 base anchor raises clear FileNotFoundError mentioning rl_phase3_v45_prod;
    #   (b) valid v4.5 base anchor + partial existing Drive style bots stages anchor & existing final_deploy.pt;
    #   (c) IS_V45_LEAGUE_MODE=False skips cleanly.
    league_stage_nodes = [
        n
        for n in c2_tree.body
        if isinstance(n, ast.If)
        and isinstance(n.test, ast.Name)
        and n.test.id == "IS_V45_LEAGUE_MODE"
    ]
    assert len(league_stage_nodes) == 1
    league_stage_code = compile(
        ast.Module(body=league_stage_nodes, type_ignores=[]), "<rl_c2_league>", "exec"
    )
    v45_drive_missing = tmp_path / "v45_drive_missing"
    v45_drive_missing.mkdir()
    v45_local_dst = tmp_path / "v45_local_dst"
    league_drive_dir = tmp_path / "league_bots_drive"
    league_local_dir = tmp_path / "league_bots_local"
    with pytest.raises(FileNotFoundError, match="rl_phase3_v45_prod"):
        exec(
            league_stage_code,
            {
                "IS_V45_LEAGUE_MODE": True,
                "RUN_MODE": "phase3_l4_v45_league_500k",
                "DRIVE_V45_BASE_DIR": v45_drive_missing,
                "LOCAL_V45_BASE": v45_local_dst,
                "DRIVE_LEAGUE_BOTS_DIR": league_drive_dir,
                "LOCAL_LEAGUE_BOTS_DIR": league_local_dir,
                "shutil": shutil,
                "json": json,
            },
        )
    v45_drive_ok = tmp_path / "v45_drive_ok"
    v45_drive_ok.mkdir()
    (v45_drive_ok / "best_model.pt").write_bytes(b"v45-base-model")
    (v45_drive_ok / "best_deploy.pt").write_bytes(b"v45-base-deploy")
    (v45_drive_ok / "best_meta.json").write_text(
        json.dumps({"best_step": 420, "best_score": 0.5812}), encoding="utf-8"
    )
    (league_drive_dir / "aggro").mkdir(parents=True)
    (league_drive_dir / "aggro" / "final_deploy.pt").write_bytes(b"aggro-bot-deploy")
    capsys.readouterr()
    exec(
        league_stage_code,
        {
            "IS_V45_LEAGUE_MODE": True,
            "RUN_MODE": "phase3_l4_v45_league_500k",
            "DRIVE_V45_BASE_DIR": v45_drive_ok,
            "LOCAL_V45_BASE": v45_local_dst,
            "DRIVE_LEAGUE_BOTS_DIR": league_drive_dir,
            "LOCAL_LEAGUE_BOTS_DIR": league_local_dir,
            "shutil": shutil,
            "json": json,
        },
    )
    league_stage_out = capsys.readouterr().out
    assert (v45_local_dst / "best_model.pt").read_bytes() == b"v45-base-model"
    assert (v45_local_dst / "best_deploy.pt").read_bytes() == b"v45-base-deploy"
    assert (v45_local_dst / "best_meta.json").is_file()
    assert "best_step=420" in league_stage_out
    assert "best_score=0.5812" in league_stage_out
    assert (league_local_dir / "aggro" / "final_deploy.pt").read_bytes() == b"aggro-bot-deploy"
    assert not (league_local_dir / "control" / "final_deploy.pt").exists()
    assert not (league_local_dir / "exploiter" / "final_deploy.pt").exists()

    v45_local_skipped = tmp_path / "v45_local_skipped"
    league_local_skipped = tmp_path / "league_local_skipped"
    exec(
        league_stage_code,
        {
            "IS_V45_LEAGUE_MODE": False,
            "RUN_MODE": "phase3_l4_v45_500k",
            "DRIVE_V45_BASE_DIR": v45_drive_missing,
            "LOCAL_V45_BASE": v45_local_skipped,
            "DRIVE_LEAGUE_BOTS_DIR": league_drive_dir,
            "LOCAL_LEAGUE_BOTS_DIR": league_local_skipped,
            "shutil": shutil,
            "json": json,
        },
    )
    assert not v45_local_skipped.exists()
    assert not league_local_skipped.exists()

    rl_sanitizer_cell = rl_code_sources[3]
    assert "if RUN_NATIVE_SANITIZER_CHECK:" in rl_sanitizer_cell
    assert "SANITIZER_THREADS = max(2, min(8, os.cpu_count() or 4))" in rl_sanitizer_cell
    assert '"--sanitize"' in rl_sanitizer_cell
    assert '"asan"' in rl_sanitizer_cell
    assert '"tsan"' in rl_sanitizer_cell
    assert '"--skip-ext"' in rl_sanitizer_cell
    assert '"--out-dir"' in rl_sanitizer_cell
    assert '"/content/danks_v4_work/native_v4_asan"' in rl_sanitizer_cell
    assert '"/content/danks_v4_work/native_v4_tsan"' in rl_sanitizer_cell
    assert '"--run-cpp-tests"' in rl_sanitizer_cell
    assert '"--stress-games"' in rl_sanitizer_cell
    assert '"5000"' in rl_sanitizer_cell
    assert '"--stress-threads"' in rl_sanitizer_cell
    assert "str(SANITIZER_THREADS)" in rl_sanitizer_cell
    assert '"bench_native_v4.py"' in rl_sanitizer_cell
    assert '"--part"' in rl_sanitizer_cell
    assert '"envpool"' in rl_sanitizer_cell
    assert '"--games"' in rl_sanitizer_cell
    assert '"2000"' in rl_sanitizer_cell
    assert '"--threads"' in rl_sanitizer_cell

    rl_smoke_cell = rl_code_sources[4]
    assert '"--backend"' in rl_smoke_cell
    assert '"cpp_envpool"' in rl_smoke_cell

    rl_cell4 = rl_code_sources[5]
    assert '"--backend"' in rl_cell4
    assert "str(BACKEND)" in rl_cell4
    assert '"--eval-blind"' in rl_cell4
    assert '"--blind-path"' in rl_cell4
    assert '"--manifest-path"' in rl_cell4
    assert '"--target-games"' in rl_cell4
    assert '"--ref-anchor"' in rl_cell4
    assert '"--league-opponents"' in rl_cell4
    assert '"--league-partners"' in rl_cell4
    assert '"phase3_l4_v45_style_aggro"' in rl_cell4
    assert '"phase3_l4_v45_style_control"' in rl_cell4
    assert '"phase3_l4_v45_style_exploiter"' in rl_cell4
    assert "if IS_V45_LEAGUE_MODE:" in rl_cell4
    assert "elif IS_GEN2_MODE:" in rl_cell4
    assert "LOCAL_V45_BASE" in rl_cell4
    assert "LOCAL_LEAGUE_BOTS_DIR" in rl_cell4
    assert "DRIVE_LEAGUE_BOTS_DIR" in rl_cell4
    assert "LEAGUE_BOT_GAMES" in rl_cell4
    assert "LOCAL_GEN1_ANCHOR" in rl_cell4
    assert "STOP_AT_GAMES" in rl_cell4
    assert "_danks_v4_cpp*.so" in rl_cell4
    assert "_danks_v4_cpp*.pyd" in rl_cell4
    assert "禁止静默退化回旧版 shm_gpu" in rl_cell4
    assert "BLIND_47_PATH" in rl_cell4
    assert "DATA_MANIFEST_PATH" in rl_cell4

    # Synthetic runtime guard check for Notebook B Cell 4:
    #   (a) missing C++20 binary MUST raise RuntimeError;
    #   (b) all 7 non-League modes keep exact legacy CLI routing (zero --league-opponents / --league-partners);
    #   (c) phase3_l4_v45_league_500k auto-orchestrates missing style bots (reusing Drive/local final_deploy.pt),
    #       verifies final_deploy.pt creation, and launches Step 4B with --league-opponents & --league-partners.
    empty_native_dir = tmp_path / "empty_native_dir"
    empty_native_dir.mkdir()
    ok_native_dir = tmp_path / "ok_native_dir"
    ok_native_dir.mkdir()
    (ok_native_dir / "_danks_v4_cpp.cpython-312-x86_64-linux-gnu.so").write_bytes(b"\x7fELF")
    old_native_env = os.environ.get("DANKS_V4_NATIVE_DIR")
    try:
        os.environ["DANKS_V4_NATIVE_DIR"] = str(empty_native_dir)
        with pytest.raises(RuntimeError, match="禁止静默退化回旧版 shm_gpu"):
            exec(
                rl_cell4,
                {
                    "BACKEND": "cpp_envpool",
                    "SUBPROC_ENV": {},
                },
            )

        os.environ["DANKS_V4_NATIVE_DIR"] = str(ok_native_dir)
        captured_cmds: list[list[str]] = []

        def _fake_run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> int:
            captured_cmds.append(list(cmd))
            return 0

        local_exports_dir = tmp_path / "exports"
        local_gen1_dir = tmp_path / "gen1_anchor"
        for run_mode_val, stop_val, expect_tg, expect_gen2 in (
            ("phase3_l4_v45_500k", 100_000, True, False),
            ("phase3_l4_v45_500k", None, False, False),
            ("phase3_l4_gen2b_500k", 100_000, True, True),
            ("phase3_l4_gen2b_500k", None, False, True),
            ("phase3_l4_gen2_500k", 100_000, True, True),
            ("phase3_l4_gen2_500k", None, False, True),
            ("phase3_l4_v2_500k", 100_000, True, False),
            ("phase3_l4_v2_500k", None, False, False),
            ("phase3_l4_500k", None, False, False),
            ("phase3_l4_1m", None, False, False),
            ("phase25_l4_50k", None, False, False),
        ):
            captured_cmds.clear()
            ns_c4 = {
                "sys": sys,
                "BACKEND": "cpp_envpool",
                "SUBPROC_ENV": {},
                "RL_SCRIPT": tmp_path / "train_rl_v4.py",
                "RUN_MODE": run_mode_val,
                "IS_V45_LEAGUE_MODE": False,
                "IS_GEN2_MODE": expect_gen2,
                "LOCAL_EXPORTS": local_exports_dir,
                "LOCAL_GEN1_ANCHOR": local_gen1_dir,
                "WORK_DIR": tmp_path / "work",
                "DRIVE_RL_DIR": tmp_path / "drive",
                "NUM_WORKERS": 4,
                "EVAL_WORKERS": 2,
                "SAVE_EVERY_MINUTES": 12.0,
                "FABLE_WEIGHTS": tmp_path / "fw.npz",
                "FABLE_SOURCE": tmp_path / "fsrc",
                "CANARY_PATH": tmp_path / "canary.json",
                "BLIND_47_PATH": tmp_path / "b47.jsonl",
                "DATA_MANIFEST_PATH": tmp_path / "manifest.json",
                "SEED": 20261206,
                "STOP_AT_GAMES": stop_val,
                "LOCAL_BUNDLE": tmp_path / "bundle",
                "run_streaming_subprocess": _fake_run,
            }
            exec(rl_cell4, ns_c4)
            assert len(captured_cmds) == 1
            cmd = captured_cmds[-1]
            assert cmd[cmd.index("--preset") + 1] == run_mode_val
            assert cmd[cmd.index("--hco-avg") + 1] == str(local_exports_dir / "v4_hco_room_avg_deploy.pt")
            assert cmd[cmd.index("--hco-winner") + 1] == str(local_exports_dir / "v4_hco_winner_deploy.pt")
            assert "--league-opponents" not in cmd
            assert "--league-partners" not in cmd
            if expect_gen2:
                assert cmd[cmd.index("--bc-init") + 1] == str(local_gen1_dir / "best_model.pt")
                assert cmd[cmd.index("--ref-anchor") + 1] == str(local_gen1_dir / "best_deploy.pt")
                assert cmd[cmd.index("--baseline") + 1] == str(local_gen1_dir / "best_deploy.pt")
            else:
                assert cmd[cmd.index("--bc-init") + 1] == str(local_exports_dir / "v4_bc_init.pt")
                assert cmd[cmd.index("--baseline") + 1] == str(local_exports_dir / "v4_bc_deploy.pt")
                assert "--ref-anchor" not in cmd
            if expect_tg:
                assert cmd[cmd.index("--target-games") + 1] == "100000"
            else:
                assert "--target-games" not in cmd

        # League mode Case 1: partial resume (aggro exists on Drive, control & exploiter trained + verified) + Step 4B.
        local_v45_base = tmp_path / "c4_v45_base"
        local_league_bots = tmp_path / "c4_league_local"
        drive_league_bots = tmp_path / "c4_league_drive"
        (drive_league_bots / "aggro").mkdir(parents=True)
        (drive_league_bots / "aggro" / "final_deploy.pt").write_bytes(b"preexisting-aggro")

        league_cmds: list[list[str]] = []

        def _fake_league_run(cmd: list[str], *, cwd: Path, env: dict[str, str]) -> int:
            league_cmds.append(list(cmd))
            preset = cmd[cmd.index("--preset") + 1]
            if preset.startswith("phase3_l4_v45_style_"):
                wd = Path(cmd[cmd.index("--work-dir") + 1])
                wd.mkdir(parents=True, exist_ok=True)
                (wd / "final_deploy.pt").write_bytes(f"trained-{preset}".encode("utf-8"))
            return 0

        capsys.readouterr()
        exec(
            rl_cell4,
            {
                "sys": sys,
                "BACKEND": "cpp_envpool",
                "SUBPROC_ENV": {},
                "RL_SCRIPT": tmp_path / "train_rl_v4.py",
                "RUN_MODE": "phase3_l4_v45_league_500k",
                "IS_V45_LEAGUE_MODE": True,
                "IS_GEN2_MODE": False,
                "LOCAL_EXPORTS": local_exports_dir,
                "LOCAL_V45_BASE": local_v45_base,
                "LOCAL_LEAGUE_BOTS_DIR": local_league_bots,
                "DRIVE_LEAGUE_BOTS_DIR": drive_league_bots,
                "LEAGUE_BOT_GAMES": 30_000,
                "LOCAL_GEN1_ANCHOR": local_gen1_dir,
                "WORK_DIR": tmp_path / "work_league",
                "DRIVE_RL_DIR": tmp_path / "drive_league",
                "NUM_WORKERS": 4,
                "EVAL_WORKERS": 2,
                "SAVE_EVERY_MINUTES": 12.0,
                "FABLE_WEIGHTS": tmp_path / "fw.npz",
                "FABLE_SOURCE": tmp_path / "fsrc",
                "CANARY_PATH": tmp_path / "canary.json",
                "BLIND_47_PATH": tmp_path / "b47.jsonl",
                "DATA_MANIFEST_PATH": tmp_path / "manifest.json",
                "SEED": 20261206,
                "STOP_AT_GAMES": 100_000,
                "LOCAL_BUNDLE": tmp_path / "bundle",
                "run_streaming_subprocess": _fake_league_run,
            },
        )
        c4_league_out = capsys.readouterr().out
        assert "[League] Reusing existing aggro bot:" in c4_league_out
        assert (local_league_bots / "aggro" / "final_deploy.pt").read_bytes() == b"preexisting-aggro"
        assert len(league_cmds) == 3  # control bot + exploiter bot + main PSRO League agent
        bot_ctrl_cmd, bot_expl_cmd, main_league_cmd = league_cmds
        for bot_cmd, exp_preset, exp_style in (
            (bot_ctrl_cmd, "phase3_l4_v45_style_control", "control"),
            (bot_expl_cmd, "phase3_l4_v45_style_exploiter", "exploiter"),
        ):
            assert bot_cmd[bot_cmd.index("--preset") + 1] == exp_preset
            assert bot_cmd[bot_cmd.index("--bc-init") + 1] == str(local_v45_base / "best_model.pt")
            assert bot_cmd[bot_cmd.index("--ref-anchor") + 1] == str(local_v45_base / "best_deploy.pt")
            assert bot_cmd[bot_cmd.index("--baseline") + 1] == str(local_v45_base / "best_deploy.pt")
            assert bot_cmd[bot_cmd.index("--hco-avg") + 1] == str(local_exports_dir / "v4_hco_room_avg_deploy.pt")
            assert bot_cmd[bot_cmd.index("--hco-winner") + 1] == str(local_exports_dir / "v4_hco_winner_deploy.pt")
            assert bot_cmd[bot_cmd.index("--work-dir") + 1] == str(local_league_bots / exp_style)
            assert bot_cmd[bot_cmd.index("--drive-dir") + 1] == str(drive_league_bots / exp_style)
            assert bot_cmd[bot_cmd.index("--target-games") + 1] == "30000"
            assert "--resume" in bot_cmd
            assert "--no-eval-use-shm" in bot_cmd
            assert int(bot_cmd[bot_cmd.index("--seed") + 1]) > 20261206
        assert bot_ctrl_cmd[bot_ctrl_cmd.index("--seed") + 1] != bot_expl_cmd[bot_expl_cmd.index("--seed") + 1]

        assert main_league_cmd[main_league_cmd.index("--preset") + 1] == "phase3_l4_v45_league_500k"
        assert main_league_cmd[main_league_cmd.index("--bc-init") + 1] == str(local_v45_base / "best_model.pt")
        assert main_league_cmd[main_league_cmd.index("--baseline") + 1] == str(local_v45_base / "best_deploy.pt")
        assert main_league_cmd[main_league_cmd.index("--ref-anchor") + 1] == str(local_v45_base / "best_deploy.pt")
        assert main_league_cmd[main_league_cmd.index("--target-games") + 1] == "100000"
        opp_idx = main_league_cmd.index("--league-opponents")
        assert main_league_cmd[opp_idx + 1 : opp_idx + 4] == [
            str(local_league_bots / "aggro" / "final_deploy.pt"),
            str(local_league_bots / "control" / "final_deploy.pt"),
            str(local_league_bots / "exploiter" / "final_deploy.pt"),
        ]
        part_idx = main_league_cmd.index("--league-partners")
        assert main_league_cmd[part_idx + 1 : part_idx + 3] == [
            str(local_league_bots / "aggro" / "final_deploy.pt"),
            str(local_league_bots / "control" / "final_deploy.pt"),
        ]

        # League mode Case 2: full resume (all 3 bots already exist locally -> skips Step 4A completely, STOP_AT_GAMES=None).
        league_cmds.clear()
        capsys.readouterr()
        exec(
            rl_cell4,
            {
                "sys": sys,
                "BACKEND": "cpp_envpool",
                "SUBPROC_ENV": {},
                "RL_SCRIPT": tmp_path / "train_rl_v4.py",
                "RUN_MODE": "phase3_l4_v45_league_500k",
                "IS_V45_LEAGUE_MODE": True,
                "IS_GEN2_MODE": False,
                "LOCAL_EXPORTS": local_exports_dir,
                "LOCAL_V45_BASE": local_v45_base,
                "LOCAL_LEAGUE_BOTS_DIR": local_league_bots,
                "DRIVE_LEAGUE_BOTS_DIR": drive_league_bots,
                "LEAGUE_BOT_GAMES": 30_000,
                "LOCAL_GEN1_ANCHOR": local_gen1_dir,
                "WORK_DIR": tmp_path / "work_league",
                "DRIVE_RL_DIR": tmp_path / "drive_league",
                "NUM_WORKERS": 4,
                "EVAL_WORKERS": 2,
                "SAVE_EVERY_MINUTES": 12.0,
                "FABLE_WEIGHTS": tmp_path / "fw.npz",
                "FABLE_SOURCE": tmp_path / "fsrc",
                "CANARY_PATH": tmp_path / "canary.json",
                "BLIND_47_PATH": tmp_path / "b47.jsonl",
                "DATA_MANIFEST_PATH": tmp_path / "manifest.json",
                "SEED": 20261206,
                "STOP_AT_GAMES": None,
                "LOCAL_BUNDLE": tmp_path / "bundle",
                "run_streaming_subprocess": _fake_league_run,
            },
        )
        c4_reuse_out = capsys.readouterr().out
        for st_name in ("aggro", "control", "exploiter"):
            assert f"[League] Reusing existing {st_name} bot:" in c4_reuse_out
        assert len(league_cmds) == 1
        assert league_cmds[0][league_cmds[0].index("--preset") + 1] == "phase3_l4_v45_league_500k"
        assert "--target-games" not in league_cmds[0]

        # League mode Case 3: missing final_deploy.pt after bot run MUST raise FileNotFoundError!
        with pytest.raises(FileNotFoundError, match="final_deploy.pt"):
            exec(
                rl_cell4,
                {
                    "sys": sys,
                    "BACKEND": "cpp_envpool",
                    "SUBPROC_ENV": {},
                    "RL_SCRIPT": tmp_path / "train_rl_v4.py",
                    "RUN_MODE": "phase3_l4_v45_league_500k",
                    "IS_V45_LEAGUE_MODE": True,
                    "IS_GEN2_MODE": False,
                    "LOCAL_EXPORTS": local_exports_dir,
                    "LOCAL_V45_BASE": local_v45_base,
                    "LOCAL_LEAGUE_BOTS_DIR": tmp_path / "c4_league_fail_local",
                    "DRIVE_LEAGUE_BOTS_DIR": tmp_path / "c4_league_fail_drive",
                    "LEAGUE_BOT_GAMES": 30_000,
                    "LOCAL_GEN1_ANCHOR": local_gen1_dir,
                    "WORK_DIR": tmp_path / "work_league",
                    "DRIVE_RL_DIR": tmp_path / "drive_league",
                    "NUM_WORKERS": 4,
                    "EVAL_WORKERS": 2,
                    "SAVE_EVERY_MINUTES": 12.0,
                    "FABLE_WEIGHTS": tmp_path / "fw.npz",
                    "FABLE_SOURCE": tmp_path / "fsrc",
                    "CANARY_PATH": tmp_path / "canary.json",
                    "BLIND_47_PATH": tmp_path / "b47.jsonl",
                    "DATA_MANIFEST_PATH": tmp_path / "manifest.json",
                    "SEED": 20261206,
                    "STOP_AT_GAMES": 100_000,
                    "LOCAL_BUNDLE": tmp_path / "bundle",
                    "run_streaming_subprocess": _fake_run,
                },
            )
    finally:
        if old_native_env is None:
            os.environ.pop("DANKS_V4_NATIVE_DIR", None)
        else:
            os.environ["DANKS_V4_NATIVE_DIR"] = old_native_env

    # Notebook A Cell 6 synthetic scorecard execution.
    p2_work = tmp_path / "p2_work"
    p2_drive = tmp_path / "p2_drive"
    (p2_drive / "exports").mkdir(parents=True)
    for fname in (
        "v4_kscb_pretrain.pt",
        "v4_hco_room_avg_deploy.pt",
        "v4_hco_winner_deploy.pt",
        "v4_bc_init.pt",
        "v4_bc_deploy.pt",
    ):
        (p2_drive / "exports" / fname).write_bytes(b"stub")
    stub_split = {
        "all_top1_acc": 0.72,
        "multi_choice_top1_acc": 0.65,
        "multi_choice_non_pass_top1_acc": 0.61,
        "multi_choice_nll": 0.91,
        "pass_play_acc": 0.85,
        "ece_15bin": 0.03,
        "behavioral_alignment": {"l1_distance": 0.07},
    }
    scorecard_stub = {
        "smoke": False,
        "device": "cuda:0",
        "models": {
            "v4_hco_room_avg": {
                "deploy_metadata": {"platt_calibration": {"temperature": 1.12}},
                "blind_47": stub_split,
                "blind_100": stub_split,
                "canary_9": {"passed_count": 8, "total": 9},
            },
            "v4_hco_winner": {
                "deploy_metadata": {"platt_calibration": {"temperature": 1.05}},
                "blind_47": stub_split,
                "blind_100": stub_split,
                "canary_9": {"passed_count": 9, "total": 9},
            },
            "v4_bc_deploy": {
                "deploy_metadata": {},
                "blind_47": stub_split,
                "blind_100": stub_split,
                "canary_9": {"passed_count": 8, "total": 9},
            },
        },
    }
    p2_work.mkdir(parents=True)
    (p2_work / "phase2_scorecard.json").write_text(
        json.dumps(scorecard_stub), encoding="utf-8"
    )
    exec(p2_code_sources[6], {"WORK_DIR": p2_work, "DRIVE_PHASE2_DIR": p2_drive})

    # Notebook B Cell 5 synthetic edge-case tests (Agg backend so no GUI opens).
    rl_telemetry_src = rl_code_sources[6]
    old_mpl = os.environ.get("MPLBACKEND")
    os.environ["MPLBACKEND"] = "Agg"
    try:
        # Edge case 1: missing rl_metrics.jsonl
        w_miss = tmp_path / "rl_miss"
        d_miss = tmp_path / "rl_miss_drive"
        w_miss.mkdir()
        d_miss.mkdir()
        capsys.readouterr()
        exec(rl_telemetry_src, {"WORK_DIR": w_miss, "DRIVE_RL_DIR": d_miss})
        assert "尚未生成 rl_metrics.jsonl" in capsys.readouterr().out

        # Edge case 2: empty rl_metrics.jsonl
        w_empty = tmp_path / "rl_empty"
        w_empty.mkdir()
        (w_empty / "rl_metrics.jsonl").write_text("", encoding="utf-8")
        capsys.readouterr()
        exec(rl_telemetry_src, {"WORK_DIR": w_empty, "DRIVE_RL_DIR": d_miss})
        assert "currently empty" in capsys.readouterr().out

        # Edge case 3: warmup-only rows (eval_wr=None, baseline_wr=None, norm_entropy=0.0)
        w_warm = tmp_path / "rl_warm"
        w_warm.mkdir()
        warm_rows = [
            {
                "update_step": 1,
                "games_collected": 256,
                "games_per_hour": 12000.0,
                "in_critic_warmup": True,
                "oracle_ev": 0.30,
                "v_pub_ev": 0.25,
                "norm_entropy": 0.0,
                "approx_kl": 0.0,
                "watchdog_action": "continue",
                "eval_wr": None,
                "baseline_wr": None,
            }
        ]
        (w_warm / "rl_metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in warm_rows) + "\n", encoding="utf-8"
        )
        capsys.readouterr()
        exec(rl_telemetry_src, {"WORK_DIR": w_warm, "DRIVE_RL_DIR": d_miss})
        out_warm = capsys.readouterr().out
        assert "WARMUP/N/A" in out_warm
        assert "HOLD / INSPECT" in out_warm

        # Edge case 4: halt row with None EVs (oracle_ev=None, v_pub_ev=None)
        w_halt = tmp_path / "rl_halt"
        w_halt.mkdir()
        halt_rows = [
            {
                "update_step": 1,
                "games_collected": 256,
                "games_per_hour": 14000.0,
                "in_critic_warmup": False,
                "oracle_ev": None,
                "v_pub_ev": None,
                "norm_entropy": 0.40,
                "approx_kl": None,
                "watchdog_action": "halt",
                "eval_wr": None,
                "baseline_wr": None,
            }
        ]
        (w_halt / "rl_metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in halt_rows) + "\n", encoding="utf-8"
        )
        capsys.readouterr()
        exec(rl_telemetry_src, {"WORK_DIR": w_halt, "DRIVE_RL_DIR": d_miss})
        out_halt = capsys.readouterr().out
        assert "any_halt=True" in out_halt
        assert "HOLD / INSPECT" in out_halt

        # Edge case 5: Gate 4 MUST check eval_wr & baseline_wr on the SAME best post-u0 checkpoint row!
        w_split = tmp_path / "rl_split_gate4"
        w_split.mkdir()
        split_rows = [
            {
                "update_step": 10,
                "games_collected": 2560,
                "games_per_hour": 15000.0,
                "in_critic_warmup": False,
                "oracle_ev": 0.60,
                "oracle_ev_pre": 0.42,
                "oracle_ev_pre_mc": 0.39,
                "v_pub_ev": 0.45,
                "norm_entropy": 0.45,
                "approx_kl": 0.01,
                "ref_kl": 0.02,
                "ref_kl_coef": 0.03,
                "watchdog_action": "continue",
                "eval_wr": 0.52,
                "eval_bean_ev": 0.12,
                "eval_wr_ci95": [0.47, 0.57],
                "baseline_wr": 0.58,
                "fabledan_wr": 0.60,
                "canary_pass_rate": 0.89,
                "saved_best": True,
            },
            {
                "update_step": 20,
                "games_collected": 5120,
                "games_per_hour": 15500.0,
                "in_critic_warmup": False,
                "oracle_ev": 0.62,
                "oracle_ev_pre": 0.44,
                "oracle_ev_pre_mc": 0.40,
                "v_pub_ev": 0.47,
                "norm_entropy": 0.42,
                "approx_kl": 0.01,
                "ref_kl": 0.025,
                "ref_kl_coef": 0.025,
                "watchdog_action": "continue",
                "eval_wr": 0.58,
                "eval_bean_ev": 0.30,
                "eval_wr_ci95": [0.53, 0.63],
                "baseline_wr": 0.50,
                "fabledan_wr": 0.61,
                "canary_pass_rate": 0.89,
                "saved_best": True,
            },
        ]
        (w_split / "rl_metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in split_rows) + "\n", encoding="utf-8"
        )
        capsys.readouterr()
        exec(rl_telemetry_src, {"WORK_DIR": w_split, "DRIVE_RL_DIR": d_miss})
        out_split = capsys.readouterr().out
        assert "u=00020)        : FAIL" in out_split
        assert "best_ckpt_base_wr=50.00%" in out_split
        assert "peak_base_wr=58.00%" in out_split
        assert "HOLD / INSPECT" in out_split

        # Edge case 6: Wave 4 u=0 baseline + FableDan regression (< 52%) MUST FAIL Gate 4!
        w_fable_reg = tmp_path / "rl_fable_reg"
        w_fable_reg.mkdir()
        u0_row = {
            "update_step": 0,
            "games_collected": 0,
            "games_per_hour": 0.0,
            "in_critic_warmup": True,
            "oracle_ev": None,
            "oracle_ev_pre": None,
            "oracle_ev_pre_mc": None,
            "v_pub_ev": None,
            "norm_entropy": None,
            "approx_kl": 0.0,
            "ref_kl": 0.0,
            "ref_kl_coef": 0.0,
            "watchdog_action": "continue",
            "eval_wr": 0.52,
            "eval_bean_ev": 0.10,
            "eval_wr_ci95": [0.47, 0.57],
            "baseline_wr": 0.50,
            "fabledan_wr": 0.55,
            "canary_pass_rate": 0.6667,
            "saved_best": True,
        }
        fable_reg_rows = [
            u0_row,
            {
                "update_step": 10,
                "games_collected": 10000,
                "games_per_hour": 14500.0,
                "in_critic_warmup": False,
                "oracle_ev": 0.55,
                "oracle_ev_pre": 0.42,
                "oracle_ev_pre_mc": 0.39,
                "v_pub_ev": 0.35,
                "norm_entropy": 0.45,
                "approx_kl": 0.01,
                "ref_kl": 0.018,
                "ref_kl_coef": 0.025,
                "watchdog_action": "continue",
                "eval_wr": 0.57,
                "eval_bean_ev": 0.28,
                "eval_wr_ci95": [0.52, 0.62],
                "baseline_wr": 0.55,
                "fabledan_wr": 0.49,
                "canary_pass_rate": 0.7778,
                "saved_best": True,
            },
        ]
        (w_fable_reg / "rl_metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in fable_reg_rows) + "\n", encoding="utf-8"
        )
        capsys.readouterr()
        exec(rl_telemetry_src, {"WORK_DIR": w_fable_reg, "DRIVE_RL_DIR": d_miss})
        out_freg = capsys.readouterr().out
        assert "[u=0 BASELINE]" in out_freg
        assert "mean_gph=14,500" in out_freg  # u=0 GPH=0.0 strictly excluded!
        assert "best_ckpt_fable_wr=49.00%" in out_freg
        assert "HOLD / INSPECT" in out_freg

        # Edge case 7: Wave 4 u=0 +3% delta gate FAIL (u0=54% -> thresh 57%, best=56% fails!)
        w_u0_delta = tmp_path / "rl_u0_delta"
        w_u0_delta.mkdir()
        u0_high = dict(u0_row, eval_wr=0.54)
        u0_delta_rows = [
            u0_high,
            {
                "update_step": 10,
                "games_collected": 10000,
                "games_per_hour": 14500.0,
                "in_critic_warmup": False,
                "oracle_ev": 0.55,
                "oracle_ev_pre": 0.42,
                "oracle_ev_pre_mc": 0.39,
                "v_pub_ev": 0.35,
                "norm_entropy": 0.45,
                "approx_kl": 0.01,
                "ref_kl": 0.018,
                "ref_kl_coef": 0.025,
                "watchdog_action": "continue",
                "eval_wr": 0.56,
                "eval_bean_ev": 0.24,
                "eval_wr_ci95": [0.51, 0.61],
                "baseline_wr": 0.55,
                "fabledan_wr": 0.58,
                "canary_pass_rate": 0.7778,
                "saved_best": True,
            },
        ]
        (w_u0_delta / "rl_metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in u0_delta_rows) + "\n", encoding="utf-8"
        )
        capsys.readouterr()
        exec(rl_telemetry_src, {"WORK_DIR": w_u0_delta, "DRIVE_RL_DIR": d_miss})
        out_u0d = capsys.readouterr().out
        assert "thresh=57.00% [u0=54.00%]" in out_u0d
        assert "HOLD / INSPECT" in out_u0d

        # Healthy Wave 5 Rev 2 passing case:
        #   - Tests exact IEEE-754 boundary (u0=0.54 + 0.03 == 0.5700000000000001 -> eval_wr=0.57 PASS)
        #   - Tests composite_score ranking (u=20 has higher composite_score than u=10 despite lower raw eval_wr!)
        #   - Verifies all Wave 5 Rev 2 columns & Style/Calibration Watch + 2x3 dashboard
        w_go = tmp_path / "rl_go"
        w_go.mkdir()
        u0_w5 = dict(
            u0_row,
            eval_wr=0.54,
            wild_fabledan_wr=0.51,
            fabledan_wr=0.53,
            baseline_wr=0.50,
            composite_score=0.5225,
            acr_vs_bc=0.0,
            acr_delta=0.0,
            blind_top1_acc=0.6420,
            blind_nll=0.9210,
            blind_ece=0.0310,
            blind_bomb_rate=0.0780,
            blind_pass_rate=0.3150,
            logit_l2_loss=0.0,
            ref_kl_rev=0.0,
            ref_kl_fwd=0.0,
            actor_lr=4.0e-5,
            shm_overflow_requests=0,
        )
        go_rows = [
            u0_w5,
            {
                "update_step": 10,
                "games_collected": 10000,
                "games_per_hour": 26500.0,
                "in_critic_warmup": False,
                "oracle_ev": 0.54,
                "oracle_ev_pre": 0.40,
                "oracle_ev_pre_mc": 0.37,
                "v_pub_ev": 0.32,
                "norm_entropy": 0.43,
                "approx_kl": 0.011,
                "ref_kl": 0.014,
                "ref_kl_rev": 0.012,
                "ref_kl_fwd": 0.022,
                "ref_kl_coef": 0.023,
                "logit_l2_loss": 0.0185,
                "actor_lr": 3.8e-5,
                "shm_overflow_requests": 0,
                "watchdog_action": "continue",
                "composite_score": 0.5510,
                "eval_wr": 0.58,
                "eval_bean_ev": 0.25,
                "eval_wr_ci95": [0.52, 0.64],
                "wild_fabledan_wr": 0.53,
                "fabledan_wr": 0.54,
                "baseline_wr": 0.53,
                "canary_pass_rate": 0.7778,
                "acr_vs_bc": 0.1120,
                "acr_delta": 0.1120,
                "blind_top1_acc": 0.6350,
                "blind_nll": 0.9450,
                "blind_ece": 0.0380,
                "blind_bomb_rate": 0.0810,
                "blind_pass_rate": 0.3190,
                "saved_best": True,
            },
            {
                "update_step": 20,
                "games_collected": 20000,
                "games_per_hour": 27500.0,
                "in_critic_warmup": False,
                "oracle_ev": 0.56,
                "oracle_ev_pre": 0.42,
                "oracle_ev_pre_mc": 0.39,
                "v_pub_ev": 0.34,
                "norm_entropy": 0.41,
                "approx_kl": 0.012,
                "ref_kl": 0.016,
                "ref_kl_rev": 0.014,
                "ref_kl_fwd": 0.024,
                "ref_kl_coef": 0.021,
                "logit_l2_loss": 0.0214,
                "actor_lr": 3.5e-5,
                "shm_overflow_requests": 1,
                "watchdog_action": "continue",
                "composite_score": 0.5780,
                "eval_wr": 0.57,
                "eval_bean_ev": 0.28,
                "eval_wr_ci95": [0.52, 0.62],
                "wild_fabledan_wr": 0.61,
                "fabledan_wr": 0.52,
                "baseline_wr": 0.53,
                "canary_pass_rate": 0.8889,
                "acr_vs_bc": 0.1450,
                "acr_delta": 0.0620,
                "blind_top1_acc": 0.6310,
                "blind_nll": 0.9520,
                "blind_ece": 0.0412,
                "blind_bomb_rate": 0.0845,
                "blind_pass_rate": 0.3210,
                "saved_best": True,
            },
        ]
        (w_go / "rl_metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in go_rows) + "\n", encoding="utf-8"
        )
        capsys.readouterr()
        exec(rl_telemetry_src, {"WORK_DIR": w_go, "DRIVE_RL_DIR": d_miss})
        out_go = capsys.readouterr().out
        assert "OOS oracle_ev_pre >= 0.35" in out_go
        assert "mean_gph=27,000" in out_go
        assert "best post-u0 ckpt u=00020" in out_go  # ranked by composite_score (0.578 > 0.551)
        assert "composite_score=57.80%" in out_go
        assert "wild_fabledan_wr=61.00%" in out_go
        assert "Wave 5 Style & Calibration Watch" in out_go
        assert "logit_l2=0.0214" in out_go
        assert "blind_ece=0.0412" in out_go
        assert "blind_bomb_rate=0.0845" in out_go
        assert "blind_pass_rate=0.3210" in out_go
        assert "blind_nll=0.9520" in out_go
        assert "acr_vs_bc=0.1450" in out_go
        assert "total_shm_overflow=1" in out_go
        assert "DanKS v4.5-League (PSRO Multi-Style League + FCP Partners + EMA Anchor) Go/No-Go Gate Analyzer [phase3_l4_v45_league_500k]" in out_go
        assert "GO -> Ready for full 500k (phase3_l4_v45_league_500k / STOP_AT_GAMES = None)" in out_go

        # Legacy log backward compatibility (no oracle_ev_pre / ref_kl / u=0 row) -> GO via fallback
        w_legacy = tmp_path / "rl_legacy"
        w_legacy.mkdir()
        legacy_rows = [
            {
                "update_step": 1,
                "games_collected": 256,
                "games_per_hour": 14500.0,
                "in_critic_warmup": False,
                "oracle_ev": 0.55,
                "v_pub_ev": 0.41,
                "norm_entropy": 0.42,
                "approx_kl": 0.012,
                "watchdog_action": "continue",
                "eval_wr": 0.56,
                "eval_bean_ev": 0.28,
                "eval_wr_ci95": [0.51, 0.61],
                "baseline_wr": 0.55,
                "fabledan_wr": 0.62,
                "canary_pass_rate": 0.8889,
                "saved_best": True,
            }
        ]
        (w_legacy / "rl_metrics.jsonl").write_text(
            "\n".join(json.dumps(r) for r in legacy_rows) + "\n", encoding="utf-8"
        )
        capsys.readouterr()
        exec(rl_telemetry_src, {"WORK_DIR": w_legacy, "DRIVE_RL_DIR": d_miss})
        out_leg = capsys.readouterr().out
        assert "oracle_ev fallback >= 0.45" in out_leg
        assert "GO -> Ready for full 500k (phase3_l4_v45_league_500k / STOP_AT_GAMES = None)" in out_leg
    finally:
        if old_mpl is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = old_mpl

    # Execute Notebook B Cell 6 and verify true read-only v3 u000050 path & League bots inventory.
    capsys.readouterr()
    exec(rl_code_sources[7], {"DRIVE_RL_DIR": tmp_path / "rl_drive_c6", "RUN_MODE": "phase25_l4_50k"})
    c6_out = capsys.readouterr().out
    assert TRUE_V3_U50_PATH in c6_out

    capsys.readouterr()
    league_c6_bots = tmp_path / "league_c6_bots"
    (league_c6_bots / "aggro").mkdir(parents=True)
    (league_c6_bots / "aggro" / "final_deploy.pt").write_bytes(b"aggro")
    exec(
        rl_code_sources[7],
        {
            "DRIVE_RL_DIR": tmp_path / "rl_drive_c6_league",
            "RUN_MODE": "phase3_l4_v45_league_500k",
            "IS_V45_LEAGUE_MODE": True,
            "DRIVE_LEAGUE_BOTS_DIR": league_c6_bots,
        },
    )
    c6_league_out = capsys.readouterr().out
    assert TRUE_V3_U50_PATH in c6_league_out
    assert "League Style Bots Inventory" in c6_league_out
    assert "[FOUND] aggro/final_deploy.pt" in c6_league_out


# ---------------------------------------------------------------------------
# Test 5: Isolated Clean-Room Subprocess End-to-End Verification (incl. V4FableDanAgent)
# ---------------------------------------------------------------------------


def test_clean_room_extracted_bundle_end_to_end(tmp_path: Path) -> None:
    clean_colab = tmp_path / "clean_colab"
    clean_colab.mkdir(parents=True, exist_ok=True)

    # 1. Pre-extract zip audit via notebook-embedded verifier, then extract.
    nb_verifiers = _load_nb_embedded_verifiers(PHASE2_NB_PATH, code_cell_idx=2)
    nb_verifiers["verify_zip_before_extract"](REAL_BUNDLE_ZIP)  # type: ignore[operator]

    with zipfile.ZipFile(REAL_BUNDLE_ZIP, mode="r") as zf:
        zf.extractall(clean_colab)

    # 2. Both host verify_extracted_bundle and notebook-embedded verifier pass 100%.
    v_rep = verify_extracted_bundle(clean_colab)
    assert v_rep["verified"] is True
    assert v_rep["schema_version"] == "danks_v4_schema_v2"
    assert v_rep["blind_47_sha256"] == LOCKED_BLIND_47_SHA256
    assert not (clean_colab / "versions" / "v3").exists()
    assert (clean_colab / "versions" / "v4" / "native" / "build_native.py").is_file()
    assert (clean_colab / "versions" / "v4" / "native" / "src" / "env_pool.cpp").is_file()

    nb_v_rep = nb_verifiers["verify_extracted_bundle"](clean_colab)  # type: ignore[operator]
    assert nb_v_rep["verified"] is True
    assert nb_v_rep["schema_version"] == "danks_v4_schema_v2"
    assert nb_v_rep["blind_47_sha256"] == LOCKED_BLIND_47_SHA256

    # Clean subprocess environment pointing STRICTLY to clean_colab (never d:\project\DanKS!).
    clean_v4_root = clean_colab / "versions" / "v4"
    clean_env = os.environ.copy()
    clean_env["PYTHONPATH"] = os.pathsep.join([str(clean_v4_root), str(clean_colab)])
    clean_env["OMP_NUM_THREADS"] = "1"
    clean_env["MKL_NUM_THREADS"] = "1"
    clean_env["OPENBLAS_NUM_THREADS"] = "1"
    clean_env["NUMEXPR_NUM_THREADS"] = "1"

    # 3. Clean subprocess: verify strict import paths + play 1 complete legal game with V4FableDanAgent.
    check_imports_and_fabledan_code = (
        "import json, pathlib, sys\n"
        "clean_root = pathlib.Path.cwd().resolve()\n"
        "repo_str = str(pathlib.Path(r'" + str(_REPO_ROOT) + "').resolve()).lower()\n"
        "venv_str = str(pathlib.Path(sys.prefix).resolve()).lower()\n"
        "for p in sys.path:\n"
        "    if p:\n"
        "        rp = str(pathlib.Path(p).resolve()).lower()\n"
        "        if rp.startswith(venv_str):\n"
        "            continue\n"
        "        assert not rp.startswith(repo_str), f'Repo leaked into sys.path: {p}'\n"
        "import guandan\n"
        "import DanKS_v4\n"
        "from DanKS_v4.rl.env_v4 import (\n"
        "    V4FableDanAgent,\n"
        "    V4GuandanEnv,\n"
        "    fabledan_assets_available,\n"
        "    resolve_fabledan_assets,\n"
        ")\n"
        "g_path = pathlib.Path(guandan.__file__).resolve()\n"
        "v4_path = pathlib.Path(DanKS_v4.__file__).resolve()\n"
        "assert str(g_path).startswith(str(clean_root)), f'guandan outside clean_colab: {g_path}'\n"
        "assert str(v4_path).startswith(str(clean_root)), f'DanKS_v4 outside clean_colab: {v4_path}'\n"
        "assert fabledan_assets_available() is True\n"
        "f_src, f_weights = resolve_fabledan_assets()\n"
        "assert str(f_src.resolve()).startswith(str(clean_root)), f'fabledan src outside clean_colab: {f_src}'\n"
        "assert str(f_weights.resolve()).startswith(str(clean_root)), f'fabledan weights outside clean_colab: {f_weights}'\n"
        "# Execute V4FableDanAgent end-to-end on a full legal 4-seat game strictly from extracted assets.\n"
        "agent = V4FableDanAgent(weights_path=f_weights, source_dir=f_src, backend='auto')\n"
        "env = V4GuandanEnv()\n"
        "env.reset(seed=20261206, level='2', first_player=0)\n"
        "done = False\n"
        "outcome = None\n"
        "while not done:\n"
        "    eng_idx = agent.select_action(env, temperature=0.0)\n"
        "    done, outcome = env.step(eng_idx)\n"
        "assert outcome is not None and sorted(outcome.ranks_by_seat) == [1, 2, 3, 4]\n"
        "bad = [m for m in sys.modules if m == 'DanKS' or m.startswith('DanKS.') or 'newret' in m.lower()]\n"
        "assert not bad, f'Forbidden modules imported: {bad}'\n"
        "print(json.dumps({'guandan': str(g_path), 'DanKS_v4': str(v4_path), 'fabledan_weights': str(f_weights), 'fabledan_game_steps': outcome.steps}))\n"
    )
    res_imp = subprocess.run(
        [sys.executable, "-c", check_imports_and_fabledan_code],
        cwd=str(clean_colab),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert res_imp.returncode == 0, f"Clean-room import + FableDan game failed:\nSTDOUT:\n{res_imp.stdout}\nSTDERR:\n{res_imp.stderr}"

    # 4. phase2_pipeline.py --stage extract --smoke strictly from extracted bundle.
    p2_work_dir = tmp_path / "clean_p2_work"
    p2_script = clean_v4_root / "DanKS_v4" / "training" / "phase2_pipeline.py"
    p2_data_dir = clean_v4_root / "data_clean"
    res_p2 = subprocess.run(
        [
            sys.executable,
            str(p2_script),
            "--work-dir",
            str(p2_work_dir),
            "--data-dir",
            str(p2_data_dir),
            "--stage",
            "extract",
            "--smoke",
            "--num-workers",
            "1",
            "--device",
            "cpu",
        ],
        cwd=str(clean_colab),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res_p2.returncode == 0, f"phase2 extract smoke failed:\nSTDOUT:\n{res_p2.stdout}\nSTDERR:\n{res_p2.stderr}"
    assert (p2_work_dir / "shards" / "kscb_train_all" / "shards_manifest.json").is_file()
    assert (p2_work_dir / "shards" / "tencent_train_human" / "shards_manifest.json").is_file()

    # 5. train_rl_v4.py --preset smoke_local (with --eval-fabledan + --eval-blind) strictly from extracted bundle.
    rl_work_dir = tmp_path / "clean_rl_work"
    rl_script = clean_v4_root / "DanKS_v4" / "rl" / "train_rl_v4.py"
    clean_blind_47 = clean_v4_root / "data_clean" / "room_blind_test_47.jsonl"
    clean_manifest = clean_v4_root / "data_clean" / "data_manifest.json"
    assert clean_blind_47.is_file() and clean_manifest.is_file()
    res_rl = subprocess.run(
        [
            sys.executable,
            str(rl_script),
            "--preset",
            "smoke_local",
            "--work-dir",
            str(rl_work_dir),
            "--target-games",
            "2",
            "--games-per-update",
            "2",
            "--eval-every-games",
            "2",
            "--eval-pairs",
            "1",
            "--eval-fabledan",
            "--eval-blind",
            "--blind-path",
            str(clean_blind_47),
            "--manifest-path",
            str(clean_manifest),
        ],
        cwd=str(clean_colab),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res_rl.returncode == 0, f"train_rl_v4 smoke failed:\nSTDOUT:\n{res_rl.stdout}\nSTDERR:\n{res_rl.stderr}"
    assert (rl_work_dir / "rl_metrics.jsonl").is_file()
    assert (rl_work_dir / "best_deploy.pt").is_file()
    assert (rl_work_dir / "latest_trainer_state.pt").is_file()
    rl_rows = [
        json.loads(line)
        for line in (rl_work_dir / "rl_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert any(r.get("fabledan_wr") is not None for r in rl_rows), (
        f"Expected non-null fabledan_wr from clean-room --eval-fabledan smoke: {rl_rows}"
    )
    assert any(r.get("wild_fabledan_wr") is not None for r in rl_rows), (
        f"Expected non-null wild_fabledan_wr from clean-room Wave 5 smoke: {rl_rows}"
    )
    assert any(r.get("composite_score") is not None for r in rl_rows), (
        f"Expected non-null composite_score from clean-room Wave 5 smoke: {rl_rows}"
    )
    assert any(r.get("blind_ece") is not None for r in rl_rows), (
        f"Expected non-null blind_ece from clean-room --eval-blind smoke: {rl_rows}"
    )
    assert any(r.get("blind_bomb_rate") is not None for r in rl_rows), (
        f"Expected non-null blind_bomb_rate from clean-room --eval-blind smoke: {rl_rows}"
    )
    assert any(r.get("acr_vs_bc") is not None for r in rl_rows), (
        f"Expected non-null acr_vs_bc from clean-room Wave 5 smoke: {rl_rows}"
    )
    assert any(r.get("logit_l2_loss") is not None for r in rl_rows), (
        f"Expected non-null logit_l2_loss from clean-room Wave 5 smoke: {rl_rows}"
    )

    # 6. Verify Notebook B Cell 5 renders real Wave 5 Rev 2 clean-room rl_metrics.jsonl cleanly.
    rl_nb = json.loads(RL_NB_PATH.read_text(encoding="utf-8"))
    cell5_src = "".join([c for c in rl_nb["cells"] if c["cell_type"] == "code"][6]["source"])
    old_mpl = os.environ.get("MPLBACKEND")
    os.environ["MPLBACKEND"] = "Agg"
    try:
        exec(cell5_src, {"WORK_DIR": rl_work_dir, "DRIVE_RL_DIR": rl_work_dir})
    finally:
        if old_mpl is None:
            os.environ.pop("MPLBACKEND", None)
        else:
            os.environ["MPLBACKEND"] = old_mpl
