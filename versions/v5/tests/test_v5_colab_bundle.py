"""Comprehensive verification suite for DanKS v5.0 Colab L4 bundle & 3 versioned notebooks."""
from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_V5_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _V5_ROOT.parents[1]
_COLAB_DIR = _V5_ROOT / "colab"
_RUNS_COLAB_DIR = _REPO_ROOT / "runs" / "colab_v50_l4"

for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "versions" / "v4"), str(_V5_ROOT)):
    if _p in sys.path:
        sys.path.remove(_p)
    sys.path.insert(0, _p)

from colab.build_colab_l4_bundle_v50 import (  # type: ignore[import-not-found]  # noqa: E402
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
from colab.generate_notebooks_v50 import (  # type: ignore[import-not-found]  # noqa: E402
    ALL_NOTEBOOK_NAMES,
    PHASE2_NOTEBOOK_NAME,
    STAGE2A_NOTEBOOK_NAME,
    STAGE2B_NOTEBOOK_NAME,
    STAGE2B_R4_NOTEBOOK_NAME,
    build_all_notebooks,
    build_phase2_v50_notebook,
    build_stage2a_ppo_v50_notebook,
    build_stage2b_cfpi_m4_v50_notebook,
    build_stage2b_r4_clean_anchor_v50_notebook,
)
from DanKS_v5.core.schema import SCHEMA_SHA256, SCHEMA_VERSION  # noqa: E402
from DanKS_v5.rl.train_counterfactual_pi_m4 import (  # noqa: E402
    build_arg_parser as build_cfpi_arg_parser,
)
from DanKS_v5.rl.train_ppo_warmstart_v50 import (  # noqa: E402
    build_arg_parser as build_ppo_arg_parser,
)
from DanKS_v5.training.phase2_pipeline import (  # noqa: E402
    build_arg_parser as build_phase2_arg_parser,
)

REAL_BUNDLE_ZIP = _RUNS_COLAB_DIR / "danks_v50_colab_l4_bundle.zip"
REAL_SIDECAR_MANIFEST = _RUNS_COLAB_DIR / "bundle_manifest.json"


def _extract_cli_tokens_from_commands(
    code_sources: list[str],
    var_names: set[str],
) -> tuple[set[str], list[str]]:
    """Extract all ``--flag`` strings and concrete dummy-substituted argv tokens from AST list literals."""
    flags: set[str] = set()
    argv_tokens: list[str] = []

    def _collect_elts(elts: list[ast.expr], *, skip_prefix: int = 0) -> None:
        for elt in elts[skip_prefix:]:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                if elt.value.startswith("--"):
                    flags.add(elt.value)
                argv_tokens.append(elt.value)
            else:
                # Non-literal expression (e.g. str(LOCAL_BC_INIT) or str(EXTRACT_WORKERS))
                prev = argv_tokens[-1] if argv_tokens else ""
                if prev in ("--num-workers", "--grad-accum", "--max-micro-tokens", "--states-per-iter"):
                    argv_tokens.append("4")
                else:
                    argv_tokens.append("/tmp/dummy_arg")

    for src in code_sources:
        tree = ast.parse(src, feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                if any(t in var_names for t in targets) and isinstance(node.value, ast.List):
                    # Skip leading [sys.executable, "-u", str(SCRIPT)] or [sys.executable, str(SCRIPT)]
                    start_idx = 0
                    for i, elt in enumerate(node.value.elts):
                        if (
                            isinstance(elt, ast.Constant)
                            and isinstance(elt.value, str)
                            and elt.value.startswith("--")
                        ):
                            start_idx = i
                            break
                    _collect_elts(node.value.elts, skip_prefix=start_idx)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if (
                    isinstance(node.func.value, ast.Name)
                    and node.func.value.id in var_names
                    and node.func.attr in ("append", "extend")
                ):
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            if arg.value.startswith("--"):
                                flags.add(arg.value)
                            argv_tokens.append(arg.value)
                        elif isinstance(arg, (ast.List, ast.Tuple)):
                            _collect_elts(arg.elts, skip_prefix=0)
    return flags, argv_tokens


def _load_nb_embedded_verifiers(nb_dict: dict, code_cell_idx: int = 0) -> dict[str, object]:
    """Compile and return the embedded zip/extracted verifiers from a notebook code cell."""
    code_cells = [c for c in nb_dict["cells"] if c["cell_type"] == "code"]
    src = "".join(code_cells[code_cell_idx]["source"])
    tree = ast.parse(src, feature_version=(3, 10))
    wanted_names = {
        "EXPECTED_BUNDLE_SCHEMA",
        "EXPECTED_SCHEMA_VERSION",
        "EXPECTED_SCHEMA_SHA256",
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
    exec(compile(helper_mod, "<nb:verifiers>", "exec"), ns)
    assert "verify_zip_before_extract" in ns
    assert "verify_extracted_bundle" in ns
    return ns


def _assert_ast_no_forbidden_imports_or_calls(code_sources: list[str], nb_name: str) -> None:
    """Assert notebook code cells never import or call v3 / NewRet / guance."""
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
                        or "guance" in low
                    ), f"{nb_name} cell {idx} imports forbidden module: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                low_mod = mod.lower()
                assert not (
                    mod == "DanKS"
                    or mod.startswith("DanKS.")
                    or "newret" in low_mod
                    or "versions.v3" in low_mod
                    or "guance" in low_mod
                ), f"{nb_name} cell {idx} imports from forbidden module: {mod}"
                for alias in node.names:
                    assert "newret" not in alias.name.lower(), (
                        f"{nb_name} cell {idx} imports forbidden symbol: {alias.name}"
                    )
            elif isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Name):
                    assert "newret" not in fn.id.lower(), (
                        f"{nb_name} cell {idx} calls forbidden symbol: {fn.id}"
                    )
                elif isinstance(fn, ast.Attribute):
                    assert "newret" not in fn.attr.lower(), (
                        f"{nb_name} cell {idx} calls forbidden attr: .{fn.attr}()"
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
# Test 1: Deterministic build, manifest schema, and red-line / tamper guards
# ---------------------------------------------------------------------------


def test_build_and_verify_bundle_determinism_and_redline_guards(tmp_path: Path) -> None:
    zip_a = tmp_path / "run_a" / "danks_v50_colab_l4_bundle.zip"
    zip_b = tmp_path / "run_b" / "danks_v50_colab_l4_bundle.zip"

    manifest_a = build_bundle(zip_a, repo_root=_REPO_ROOT, write_sidecar_manifest=True)
    manifest_b = build_bundle(zip_b, repo_root=_REPO_ROOT, write_sidecar_manifest=False)

    assert manifest_a == manifest_b
    assert zip_a.read_bytes() == zip_b.read_bytes()

    sidecar = zip_a.parent / MANIFEST_FILENAME
    assert sidecar.is_file()
    assert json.loads(sidecar.read_text(encoding="utf-8")) == manifest_a

    assert SCHEMA_VERSION == "danks_v5_schema_v3"
    report = verify_bundle_zip(zip_a)
    assert report["verified"] is True
    assert report["bundle_schema"] == BUNDLE_SCHEMA == "danks_v50_colab_l4_bundle_v1"
    assert report["schema_version"] == "danks_v5_schema_v3"
    assert report["schema_sha256"] == SCHEMA_SHA256
    assert report["blind_47_sha256"] == LOCKED_BLIND_47_SHA256
    assert report["file_count"] == len(manifest_a["files"])
    assert report["stored_files"] == 2  # kscb_clean.jsonl.gz + fabledan_weights.npz

    with zipfile.ZipFile(zip_a, "r") as zf:
        names = zf.namelist()
        assert MANIFEST_FILENAME in names
        for name in names:
            assert "\\" not in name
            assert_entry_allowed(name)

    # Verify strictly the 8 frozen Phase 0 files under versions/v4/data_clean/.
    data_entries = sorted(
        k.split("versions/v4/data_clean/", 1)[1]
        for k in manifest_a["files"]
        if k.startswith("versions/v4/data_clean/")
    )
    assert data_entries == sorted(PHASE0_DATA_FILES)
    assert manifest_a["files"][BLIND_47_REL_PATH]["sha256"] == LOCKED_BLIND_47_SHA256

    # Verify versions/v5/native/** contains only pure-text C++20 sources & builder (zero binaries / build/).
    native_entries = sorted(
        k for k in manifest_a["files"] if k.startswith("versions/v5/native/")
    )
    assert len(native_entries) >= 15
    for n_entry in native_entries:
        assert Path(n_entry).suffix.lower() in {".hpp", ".h", ".cpp", ".txt", ".py"}
        assert "build/" not in n_entry.lower()

    # Verify versions/v4/DanKS_v4 runtime subset is packaged without tests or forbidden files.
    v4_entries = [k for k in manifest_a["files"] if k.startswith("versions/v4/DanKS_v4/")]
    assert len(v4_entries) >= 10
    assert not any("/tests/" in k for k in v4_entries)
    assert "versions/v4/DanKS_v4/model/network.py" in manifest_a["files"]
    assert "versions/v4/DanKS_v4/data/loader.py" in manifest_a["files"]

    # _collect_native_tree MUST reject compiled binaries dropped inside versions/v5/native/.
    fake_native = tmp_path / "fake_native_v5"
    fake_native.mkdir()
    (fake_native / "ok.hpp").write_text("// ok\n", encoding="utf-8")
    (fake_native / "_danks_v5_cpp.so").write_bytes(b"\x7fELF")
    with pytest.raises(ValueError, match="Forbidden native binary"):
        _collect_native_tree(fake_native, "versions/v5/native")

    # Negative guard checks on assert_entry_allowed.
    bad_patterns = [
        "versions/v3/DanKS/model.py",
        "versions/v5/DanKS_v5/newret_helper.py",
        "data/guance_capture.json",
        "guandan/__pycache__/moves.cpython-312.pyc",
        "exports/best.pt",
        "exports/best.pth",
        "exports/model.onnx",
        "versions/v5/native/_danks_v5_cpp.so",
        "versions/v5/native/_danks_v5_cpp.pyd",
        "versions/v5/native/test.exe",
        "versions/v5/native/env_pool.o",
        "versions/v5/native/env_pool.obj",
        "build/native_v5/notes.txt",
        "versions/v5/native/build/notes.txt",
    ]
    for bad in bad_patterns:
        with pytest.raises(ValueError, match="Forbidden pattern"):
            assert_entry_allowed(bad)
    for bad_struct in ("guandan\\engine\\moves.py", "../escape.py", "/abs/path.py"):
        with pytest.raises(ValueError):
            assert_entry_allowed(bad_struct)

    # Benign names must NOT false-positive.
    for benign in (
        "versions/v5/native/build_native.py",
        "versions/v5/DanKS_v5/rebuild/util.py",
    ):
        assert_entry_allowed(benign)

    # Tamper guards on verify_bundle_zip.
    for tag, bad_member in (
        ("v3", "versions/v3/leak.py"),
        ("so", "build/native_v5/_danks_v5_cpp.so"),
        ("pt", "exports/leak.pt"),
    ):
        z_forb = tmp_path / f"forb_{tag}.zip"
        _rewrite_zip_with_override(zip_a, z_forb, add_member=(bad_member, b"x"))
        with pytest.raises(ValueError, match="Forbidden pattern"):
            verify_bundle_zip(z_forb)

    with zipfile.ZipFile(zip_a, "r") as zf:
        orig_bytes = zf.read("guandan/__init__.py")
    corrupt_bytes = bytes([orig_bytes[0] ^ 0x01]) + orig_bytes[1:]
    z_corrupt = tmp_path / "corrupt.zip"
    _rewrite_zip_with_override(
        zip_a, z_corrupt, replace_member=("guandan/__init__.py", corrupt_bytes)
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_bundle_zip(z_corrupt)


# ---------------------------------------------------------------------------
# Test 2: Extract zip -> SHA-256 verify -> Clean-room import DanKS_v5 & V46ZeroCopyPolicyAdapter
# ---------------------------------------------------------------------------


def test_extracted_bundle_cleanroom_imports_and_tamper_guards(tmp_path: Path) -> None:
    zip_path = tmp_path / "bundle_v50.zip"
    build_bundle(zip_path, repo_root=_REPO_ROOT, write_sidecar_manifest=False)

    extract_dir = tmp_path / "extracted_v50"
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)

    host_rep = verify_extracted_bundle(extract_dir)
    assert host_rep["verified"] is True
    assert host_rep["schema_version"] == "danks_v5_schema_v3"
    assert host_rep["schema_sha256"] == SCHEMA_SHA256

    # Also validate embedded notebook verifiers from all 3 notebooks against the extracted bundle.
    for nb_name, nb_dict in build_all_notebooks().items():
        v_ns = _load_nb_embedded_verifiers(nb_dict, code_cell_idx=0)
        assert v_ns["EXPECTED_BUNDLE_SCHEMA"] == BUNDLE_SCHEMA, nb_name
        assert v_ns["EXPECTED_SCHEMA_VERSION"] == SCHEMA_VERSION, nb_name
        assert v_ns["EXPECTED_SCHEMA_SHA256"] == SCHEMA_SHA256, nb_name
        assert v_ns["FORBIDDEN_PATTERNS"] == FORBIDDEN_ENTRY_PATTERNS, nb_name
        assert set(v_ns["REQUIRED_CORE_PATHS"]) == set(REQUIRED_CORE_PATHS), nb_name  # type: ignore[arg-type]
        v_ns["verify_zip_before_extract"](zip_path)  # type: ignore[operator]
        nb_rep = v_ns["verify_extracted_bundle"](extract_dir)  # type: ignore[operator]
        assert nb_rep["verified"] is True, nb_name

    # Clean-room subprocess import test strictly from the extracted bundle!
    v5_dir = extract_dir / "versions" / "v5"
    v4_dir = extract_dir / "versions" / "v4"
    clean_env = os.environ.copy()
    clean_env["PYTHONPATH"] = os.pathsep.join([str(v5_dir), str(v4_dir), str(extract_dir)])
    clean_env["DANKS_V5_DISABLE_CPP"] = "1"

    probe_code = f"""
import importlib.abc
from pathlib import Path
import sys
import torch

# Simulate Colab Linux where D:/project/guance does NOT exist (proves 100% self-contained bundle).
class _BlockGuanceAndV3(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        low = fullname.lower()
        if fullname == "DanKS" or fullname.startswith("DanKS.") or "newret" in low or fullname == "guance" or fullname.startswith("guance."):
            raise ImportError(f"Simulated Colab Linux clean-room: {{fullname}} not installed")
        return None

sys.meta_path.insert(0, _BlockGuanceAndV3())

bundle_root = Path({str(extract_dir.resolve())!r}).resolve()

import guandan
import DanKS_v5
import DanKS_v4
from DanKS_v5.core.schema import SCHEMA_VERSION, SCHEMA_SHA256, STATE_DIM, HISTORY_LEN, HISTORY_DIM, ACTION_DIM
from DanKS_v5.model.network import DanKSv5Net, ModelConfig
from DanKS_v5.model.v46_adapter import V46ZeroCopyPolicyAdapter
from DanKS_v4.model.network import DanKSv4Net, ModelConfig as V4ModelConfig
from DanKS_v4.data.canary_9_cases import load_canary_9_fixture
from DanKS_v4.data.loader import iter_canonical_games

for mod in (guandan, DanKS_v5, DanKS_v4):
    p = Path(mod.__file__).resolve()
    assert str(p).startswith(str(bundle_root)), f"{{mod.__name__}} leaked outside bundle: {{p}}"

assert SCHEMA_VERSION == "danks_v5_schema_v3"
assert SCHEMA_SHA256 == {SCHEMA_SHA256!r}

# Verify V46ZeroCopyPolicyAdapter runs Schema v3 -> v2 zero-copy forward cleanly from extracted bundle.
v4_net = DanKSv4Net(V4ModelConfig.compact(), deploy_only=True)
adapter = V46ZeroCopyPolicyAdapter(v4_net)
out = adapter.forward_public(
    torch.zeros(1, STATE_DIM),
    torch.zeros(1, HISTORY_LEN, HISTORY_DIM),
    torch.zeros(3, ACTION_DIM),
    torch.tensor([0, 3], dtype=torch.int64),
)
assert tuple(out.flat_logits.shape) == (3,)
assert tuple(out.v_pub.shape) == (1,)

# Verify Phase 0 fixture reads cleanly from extracted bundle without guance.
canary_cases = load_canary_9_fixture(bundle_root / "versions" / "v4" / "data_clean" / "canary_9_cases.json")
assert len(canary_cases) == 9
first_blind = next(
    iter_canonical_games(
        bundle_root / "versions" / "v4" / "data_clean" / "room_blind_test_47.jsonl",
        allow_blind=True,
        manifest_path=bundle_root / "versions" / "v4" / "data_clean" / "data_manifest.json",
    )
)
assert "initial_hands" in first_blind

bad_mods = [m for m in sys.modules if m == "DanKS" or m.startswith("DanKS.") or "newret" in m.lower() or "guance" in m.lower()]
assert not bad_mods, f"Forbidden modules loaded: {{bad_mods}}"
print("CLEANROOM_IMPORT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(extract_dir),
        env=clean_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"Clean-room import failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CLEANROOM_IMPORT_OK" in proc.stdout

    # Negative tamper test on extracted dir: 1-byte file corruption & wrong schema_sha256.
    tamper_dir = tmp_path / "extracted_tamper"
    shutil.copytree(extract_dir, tamper_dir)
    m_path = tamper_dir / MANIFEST_FILENAME
    m = json.loads(m_path.read_text(encoding="utf-8"))
    m["schema_sha256"] = "0" * 64
    m_path.write_text(json.dumps(m, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_sha256"):
        verify_extracted_bundle(tamper_dir)


# ---------------------------------------------------------------------------
# Test 3: Built bundle artifact & both notebook output dirs stay in sync
# ---------------------------------------------------------------------------


def test_real_built_bundle_and_notebook_output_dirs() -> None:
    assert REAL_BUNDLE_ZIP == DEFAULT_OUTPUT_ZIP
    assert REAL_BUNDLE_ZIP.is_file(), f"Missing built zip: {REAL_BUNDLE_ZIP}"
    assert REAL_SIDECAR_MANIFEST.is_file(), f"Missing sidecar manifest: {REAL_SIDECAR_MANIFEST}"

    report = verify_bundle_zip(REAL_BUNDLE_ZIP)
    assert report["verified"] is True
    assert report["bundle_schema"] == BUNDLE_SCHEMA
    assert report["schema_version"] == "danks_v5_schema_v3"
    assert report["schema_sha256"] == SCHEMA_SHA256
    assert report["blind_47_sha256"] == LOCKED_BLIND_47_SHA256

    sidecar = json.loads(REAL_SIDECAR_MANIFEST.read_text(encoding="utf-8"))
    assert sidecar == report["manifest"]

    expected_nbs = build_all_notebooks()
    for nb_name in ALL_NOTEBOOK_NAMES:
        colab_path = _COLAB_DIR / nb_name
        runs_path = _RUNS_COLAB_DIR / nb_name
        assert colab_path.is_file(), f"Missing notebook in versions/v5/colab/: {colab_path}"
        assert runs_path.is_file(), f"Missing notebook in runs/colab_v50_l4/: {runs_path}"
        colab_json = json.loads(colab_path.read_text(encoding="utf-8"))
        runs_json = json.loads(runs_path.read_text(encoding="utf-8"))
        assert colab_json == expected_nbs[nb_name], f"{colab_path} drifted from generator"
        assert runs_json == expected_nbs[nb_name], f"{runs_path} drifted from generator"


# ---------------------------------------------------------------------------
# Test 4: All 3 notebooks — nbformat 4.5, Py3.10 AST, zero magics, banners, REAL argparse!
# ---------------------------------------------------------------------------


def test_all_three_notebooks_structure_ast_banners_and_real_argparse() -> None:
    nb_specs = [
        (
            PHASE2_NOTEBOOK_NAME,
            build_phase2_v50_notebook(),
            "DanKS v5.0 (danks_v5_schema_v3 | 20.55M) — Stage 1: Full Phase 2 HCO-BC + Gate 1",
            "/content/drive/MyDrive/danks_v50/phase2_v50",
            {"phase2_cmd"},
            build_phase2_arg_parser(),
            {
                "--stage",
                "--resume",
                "--work-dir",
                "--drive-dir",
                "--data-dir",
                "--amp-dtype",
                "--seed",
            },
        ),
        (
            STAGE2A_NOTEBOOK_NAME,
            build_stage2a_ppo_v50_notebook(),
            "DanKS v5.0 (danks_v5_schema_v3 | 20.55M) — Stage 2A: Fast PPO Warmstart w/ v4.6-r2 iter03 Sparring",
            "/content/drive/MyDrive/danks_v50/ppo_warmstart_v50",
            {"ppo_cmd"},
            build_ppo_arg_parser(),
            {
                "--work-dir",
                "--drive-dir",
                "--bc-init-ckpt",
                "--hco-winner-ckpt",
                "--v46-champ-ckpt",
                "--total-games",
                "--games-per-update",
                "--eval-every-games",
                "--num-envs",
                "--amp-dtype",
                "--resume",
            },
        ),
        (
            STAGE2B_NOTEBOOK_NAME,
            build_stage2b_cfpi_m4_v50_notebook(),
            "DanKS v5.0 (danks_v5_schema_v3 | 20.55M) — Stage 2B: M=1 True-Posterior Linear MSE CF-PI (7-Gate + Model Soup) [Round 3]",
            "/content/drive/MyDrive/danks_v50/cf_pi_m1_mse_v50_r3",
            {"cfpi_cmd"},
            build_cfpi_arg_parser(),
            {
                "--base-ckpt",
                "--work-dir",
                "--drive-dir",
                "--v46-champ-ckpt",
                "--v5-hco-winner-ckpt",
                "--num-worlds",
                "--states-per-iter",
                "--num-iters",
                "--epochs",
                "--belief-coef",
                "--amp-dtype",
                "--resume",
            },
        ),
        (
            STAGE2B_R4_NOTEBOOK_NAME,
            build_stage2b_r4_clean_anchor_v50_notebook(),
            "DanKS v5.0 (danks_v5_schema_v3 | 20.55M) — Stage 2B Round 4: Clean-Anchor M=1 Linear MSE + Balanced-2v2 CF-PI",
            "/content/drive/MyDrive/danks_v50/cf_pi_m1_mse_v50_r4",
            {"cfpi_cmd"},
            build_cfpi_arg_parser(),
            {
                "--base-ckpt",
                "--anchor-ckpt",
                "--work-dir",
                "--drive-dir",
                "--v46-champ-ckpt",
                "--v5-hco-avg-ckpt",
                "--v5-hco-winner-ckpt",
                "--num-worlds",
                "--loss-mode",
                "--room-profile",
                "--states-per-iter",
                "--num-iters",
                "--tau",
                "--tau-backoff",
                "--anchor-kl-beta",
                "--eval-h2h-pairs",
                "--eval-v46-pairs",
                "--min-dual-h2h-ev",
                "--min-dual-het-ev",
                "--max-abs-early-bomb-pct",
                "--epochs",
                "--belief-coef",
                "--amp-dtype",
                "--resume",
            },
        ),
    ]

    # Also build_native.py --help / option check.
    native_help = subprocess.run(
        [sys.executable, str(_V5_ROOT / "native" / "build_native.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout

    for nb_name, nb, banner, drive_dir_str, cmd_vars, parser, req_flags in nb_specs:
        assert nb["nbformat"] == 4
        assert nb["nbformat_minor"] == 5
        assert nb["metadata"]["accelerator"] == "GPU"
        assert nb["metadata"]["colab"]["gpuType"] == "L4"

        cells = nb["cells"]
        ids = [c["id"] for c in cells]
        assert len(ids) == len(set(ids)), f"Duplicate cell IDs in {nb_name}"

        md_cells = [c for c in cells if c["cell_type"] == "markdown"]
        code_cells = [c for c in cells if c["cell_type"] == "code"]
        assert len(md_cells) >= 1
        assert len(code_cells) == 4, f"Expected 4 code cells in {nb_name}, got {len(code_cells)}"

        md_text = "".join("".join(c["source"]) for c in md_cells)
        assert "DanKS v5.0" in md_text
        assert "danks_v5_schema_v3" in md_text
        assert "20.55M" in md_text
        assert drive_dir_str in md_text

        code_sources: list[str] = []
        for idx, c in enumerate(code_cells):
            src = "".join(c["source"])
            assert src.strip(), f"Empty code cell {idx} in {nb_name}"
            for line in src.splitlines():
                stripped = line.lstrip()
                assert not stripped.startswith("%"), f"IPython magic in {nb_name}: {line}"
                assert not stripped.startswith("!"), f"Shell bang in {nb_name}: {line}"
            ast.parse(src, filename=f"{nb_name}:code_{idx}", feature_version=(3, 10))
            code_sources.append(src)

        _assert_ast_no_forbidden_imports_or_calls(code_sources, nb_name)

        # Cell 1 explicit banner, SCHEMA_VERSION, SCHEMA_SHA256, and Drive Dir.
        cell1 = code_sources[0]
        assert banner in cell1, f"Missing explicit banner in {nb_name} Cell 1"
        assert "SCHEMA_VERSION" in cell1
        assert "SCHEMA_SHA256" in cell1
        assert drive_dir_str in cell1
        assert "danks_v50_colab_l4_bundle.zip" in cell1

        # Cell 2 builds C++20 _danks_v5_cpp into /content/danks_v50_bundle/build/native_v5 & sets DANKS_V5_NATIVE_DIR.
        cell2 = code_sources[1]
        assert "/content/danks_v50_bundle/build/native_v5" in cell2
        assert "DANKS_V5_NATIVE_DIR" in cell2
        native_flags, _ = _extract_cli_tokens_from_commands([cell2], {"build_native_cmd"})
        assert {"--out-dir", "--cache-dir", "--verify"}.issubset(native_flags)
        for nf in native_flags:
            assert nf in native_help, f"build_native.py flag {nf!r} not in --help"

        # Cell 3 REAL argparse validation (option membership AND actual parse_args execution!).
        flags, argv_tokens = _extract_cli_tokens_from_commands([code_sources[2]], cmd_vars)
        assert req_flags.issubset(flags), f"{nb_name} missing required flags: {req_flags - flags}"
        parser_opts = set(parser._option_string_actions.keys())
        unknown = sorted(flags - parser_opts)
        assert not unknown, f"{nb_name} passed unknown CLI flags: {unknown}"

        parsed = parser.parse_args(argv_tokens)
        assert parsed.resume is True
        assert str(parsed.amp_dtype) == "auto"

        if nb_name == PHASE2_NOTEBOOK_NAME:
            assert parsed.stage == "all"
            assert int(parsed.seed) == 20261211
            assert "phase2_scorecard_v50.json" in code_sources[3]
            assert "le64_nll" in code_sources[3] and "gt64_nll" in code_sources[3]
            assert "belief_kl" in code_sources[3] and "belief_auc_15_mean" in code_sources[3]
            assert "belief_16_weight_rms" in code_sources[3]
            assert "canary_9" in code_sources[3]
        elif nb_name == STAGE2A_NOTEBOOK_NAME:
            assert int(parsed.total_games) == 120000
            assert int(parsed.games_per_update) == 512
            assert int(parsed.eval_every_games) == 20000
            assert int(parsed.num_envs) == 128
            assert "/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt" in cell1
            assert "/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt" in cell1
            assert "ppo_metrics.jsonl" in code_sources[3]
            assert "handoff_to_cfpi_deploy.pt" in code_sources[3]
        elif nb_name == STAGE2B_NOTEBOOK_NAME:
            assert int(parsed.num_worlds) == 1
            assert str(parsed.loss_mode) == "mse"
            assert int(parsed.states_per_iter) >= 1
            assert "STATES_PER_ITER = 30000" in cell1
            assert "STATES_PER_ITER = 25000" in cell1
            assert float(parsed.tau) == pytest.approx(0.3333)
            assert float(parsed.lr) == pytest.approx(2.5e-5)
            assert float(parsed.min_fable_wr) == pytest.approx(0.68)
            assert int(parsed.num_iters) == 6
            assert int(parsed.epochs) == 1
            assert float(parsed.belief_coef) == pytest.approx(0.25)
            assert "handoff_to_cfpi_deploy.pt" in cell1
            assert "best_deploy.pt" in cell1
            assert "v5_hco_winner_deploy.pt" in cell1
            assert "v5_bc_deploy.pt" in cell1
            assert "/content/drive/MyDrive/danks_v4/cf_pi_v46_r2/iter_03_best_cand.pt" in cell1
            assert "/content/drive/MyDrive/danks_v50/refs/v46_r2_iter03_best_cand.pt" in cell1
            assert "cf_pi_metrics.jsonl" in code_sources[3]
            assert "final_summary.json" in code_sources[3]
        elif nb_name == STAGE2B_R4_NOTEBOOK_NAME:
            assert int(parsed.num_worlds) == 1
            assert str(parsed.loss_mode) == "mse"
            assert str(parsed.room_profile) == "balanced_2v2"
            assert float(parsed.tau) == pytest.approx(0.50)
            assert float(parsed.tau_backoff) == pytest.approx(0.85)
            assert float(parsed.anchor_kl_beta) == pytest.approx(0.03)
            assert float(parsed.lr) == pytest.approx(2.5e-5)
            assert int(parsed.num_iters) == 5
            assert int(parsed.eval_h2h_pairs) == 1000
            assert int(parsed.eval_v46_pairs) == 500
            assert float(parsed.min_dual_h2h_ev) == pytest.approx(0.015)
            assert float(parsed.min_dual_het_ev) == pytest.approx(0.010)
            assert float(parsed.max_abs_early_bomb_pct) == pytest.approx(7.35)
            assert float(parsed.min_fable_wr) == pytest.approx(0.68)
            assert "v50_r4_clean_base.pt" in cell1
            assert "v5_hco_room_avg_deploy.pt" in cell1
            assert "cf_pi_metrics.jsonl" in code_sources[3]
            assert "final_summary.json" in code_sources[3]
