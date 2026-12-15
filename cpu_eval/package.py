"""Build a private CPU payload locally and verify it before safe extraction.

Only explicitly selected inference/build sources, three pinned checkpoints and
their license notices enter the archive. This module uses only the standard
library; building never imports upstream packages or contacts Kaggle.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import unicodedata
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_SCHEMA = "danks_cpu_payload_manifest_v1"
PHASE1_DANKS_PRO_CONFIG = {
    "retrieval_time_budget_sec": 1.5,
    "break_profile": "default",
    "safe_gate_enabled": True,
    "rules_enabled": True,
    "rules_time_budget_sec": 0.15,
    "pure_exact_enabled": True,
    "pure_exact_max_total_remaining": 10,
    "pure_exact_max_allocations": 128,
    "pure_exact_time_budget_sec": 0.8,
    "pure_exact_risk_mode": "strict",
}
PHASE2_TRIBUTE_EVAL_CONFIG = {
    "num_seeds": 8,
    "rounds_per_segment": 3,
    "max_hours": 2.5,
}
WEIGHT_HASHES = {
    "danks": "91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08",
    "fabledan": "86570527c988026f74e21e84bf2f50876ede1d38c962d196e444115cf3571310",
    "danzero": "a6f132e50e205709c0efdb1b550d935c5bfc313b21726b0e70e300b6cd7ea1a3",
}
KSCB_DATASET_SHA256 = "72377a12553c85c2f3ecdc7fede553ef1382ac5465179606a623bc61f9648cfa"
ARENA_FILES = (
    "src/guandan_arena/__init__.py", "src/guandan_arena/protocol.py",
    "src/guandan_arena/engine.py", "src/guandan_arena/agents/__init__.py",
    "src/guandan_arena/agents/fabledan.py", "evalsuite/__init__.py",
    "evalsuite/danzero_adapter.py",
)
FABLE_FILES = tuple("fabledan/" + name for name in (
    "__init__.py", "cards.py", "combos.py", "encode.py", "model_np.py"))
DANZERO_CHECKPOINT = "guandan_rlcard/baselines/danzero/q_network.ckpt"
_IGNORED = {
    ".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
    ".venv", "venv", "node_modules", "build", "dist", "runs", "eval_runs",
    ".kaggle", ".ssh", ".aws", "credentials", "secrets",
}
_MAX_FILES = 10000
_MAX_BYTES = 512 * 1024 * 1024
_MAX_MANIFEST_BYTES = 4 * 1024 * 1024
_BLOCK = 1024 * 1024


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(_BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                       allow_nan=False) + "\n").encode("utf-8")


def _check_digest(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("Expected a lowercase SHA256 digest")


def _relative_name(value):
    if (not isinstance(value, str) or not value or "\\" in value or ":" in value
            or any(ord(c) < 32 or ord(c) == 127 for c in value)):
        raise ValueError(f"Unsafe payload path: {value!r}")
    parts = value.split("/")
    reserved = {"con", "prn", "aux", "nul"}
    reserved.update(f"{prefix}{i}" for prefix in ("com", "lpt") for i in range(1, 10))
    if (PurePosixPath(value).is_absolute()
            or any(p in ("", ".", "..") or p.endswith((".", " "))
                   or p.split(".")[0].casefold() in reserved for p in parts)):
        raise ValueError(f"Unsafe payload path: {value!r}")
    return PurePosixPath(value)


def _path_key(value):
    return unicodedata.normalize("NFC", value).casefold()


def _private_path(path):
    for part in PurePosixPath(path).parts:
        name = part.casefold()
        if (name in _IGNORED or name.startswith((".env", "credentials.", "secrets."))
                or name in {"kaggle.json", ".netrc", "id_rsa", "id_ed25519"}
                or name.endswith((".pem", ".key"))):
            return True
    return False


def _no_links(path):
    """Reject links and Windows junctions, including in ancestor directories."""
    path = Path(os.path.abspath(path))
    for parent in (path, *path.parents):
        if parent.is_symlink() or (hasattr(parent, "is_junction") and parent.is_junction()):
            raise ValueError(f"Linked payload paths are forbidden: {parent}")
    return path


def _source(root, relative):
    root = _no_links(root).resolve(strict=True)
    path = _no_links(root.joinpath(*_relative_name(relative).parts))
    if not path.resolve(strict=True).is_relative_to(root) or not path.is_file():
        raise ValueError(f"Source must be a regular file under its root: {relative}")
    if not stat.S_ISREG(path.stat().st_mode):
        raise ValueError(f"Source is not a regular file: {relative}")
    return path


def _walk(root):
    """List a source tree without following links, caches or private artifacts."""
    root = _no_links(root).resolve(strict=True)
    for directory, subdirs, files in os.walk(root, followlinks=False):
        base = Path(directory)
        subdirs[:] = sorted(name for name in subdirs if not _private_path(name))
        for name in subdirs:
            _no_links(base / name)
        for name in sorted(files):
            path = base / name
            relative = path.relative_to(root).as_posix()
            if not _private_path(relative):
                yield relative, path


def _rlcard_sources(root):
    """Static DanZero import closure, initializers and the entire rules engine.

    Mirrors evalsuite.danzero_adapter.provenance without importing NumPy,
    PyTorch or any upstream code (and without writing upstream bytecode).
    """
    root = _no_links(root).resolve(strict=True)
    pending = ["guandan_rlcard.baselines.danzero.danzero_agent"]
    for relative, _ in _walk(root / "guandan_rlcard/game"):
        if relative.endswith(".py"):
            module = "guandan_rlcard.game." + relative[:-3].replace("/", ".")
            pending.append(module.removesuffix(".__init__"))
    found = {}

    def locate(module):
        if not all(part.isidentifier() for part in module.split(".")):
            return None
        relative = module.replace(".", "/")
        for name in (relative + ".py", relative + "/__init__.py"):
            if (root / name).is_file():
                return _source(root, name)
        return None

    while pending:
        module = pending.pop()
        if module in found:
            continue
        path = locate(module)
        if path is None:
            raise FileNotFoundError(f"Missing DanZero dependency: {module}")
        found[module] = path
        parts = module.split(".")
        pending.extend(".".join(parts[:i]) for i in range(1, len(parts)))
        package = module if path.name == "__init__.py" else module.rpartition(".")[0]
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=path.name)
        for node in ast.walk(tree):
            imports = []
            if isinstance(node, ast.Import):
                imports = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                imports = [base]
                imports.extend(f"{base}.{alias.name}" for alias in node.names
                               if alias.name != "*" and locate(f"{base}.{alias.name}") is not None)
            pending.extend(name for name in imports
                           if name == "guandan_rlcard" or name.startswith("guandan_rlcard."))
    return tuple(sorted({path.relative_to(root).as_posix() for path in found.values()}))


def _default_checkpoint():
    local_ckpt = PROJECT_ROOT / "checkpoints/top10_selector_v3_online.pt"
    candidates = ([local_ckpt] if local_ckpt.is_file() else []) + sorted(
        Path(tempfile.gettempdir()).glob("danks-weights-review-*/top10_selector_v3_online.pt")
    )
    for path in candidates:
        if _sha256_file(_no_links(path)) == WEIGHT_HASHES["danks"]:
            return path
    raise FileNotFoundError("Supply danks_checkpoint: the audited V3 release checkpoint was not found")


def _weight_license_root(checkpoint):
    for parent in (checkpoint.parent, *tuple(checkpoint.parents)[1:3]):
        for candidate in (parent / "source", parent / "DanKS-Train", parent):
            if (candidate / "LICENSE").is_file() and (candidate / "NOTICE").is_file():
                notice = _source(candidate, "NOTICE").read_text(encoding="utf-8-sig")
                if "DanKS-Train" in notice and "weight" in notice.lower():
                    return _no_links(candidate).resolve(strict=True)
    raise FileNotFoundError("The audited DanKS-Train checkpoint LICENSE and weight NOTICE are required")


def _license_file(name):
    return name.casefold().startswith(("license", "licence", "notice"))


def _render_template(template, payload_sha, manifest_sha):
    source = Path(template).read_text(encoding="utf-8-sig")
    tree = ast.parse(source, filename="cpu_evaluation.py")
    for name, token, digest in (
        ("PAYLOAD_SHA256", "__PAYLOAD_SHA256__", payload_sha),
        ("MANIFEST_SHA256", "__MANIFEST_SHA256__", manifest_sha),
    ):
        definitions = []
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else (
                [node.target] if isinstance(node, ast.AnnAssign) else [])
            if any(isinstance(target, ast.Name) and target.id == name for target in targets):
                definitions.append(node.value)
        if (len(definitions) != 1 or not isinstance(definitions[0], ast.Constant)
                or definitions[0].value != token):
            raise ValueError(f"Template must define exactly one {name} = {token!r}")
        source = source.replace(token, digest)
    if "__PAYLOAD_SHA256__" in source or "__MANIFEST_SHA256__" in source:
        raise ValueError("Unbound template SHA256 token")
    compile(source, "cpu_evaluation.py", "exec")
    return source


def build(output, *, owner="hachiko123", danks_root=None, arena_root=None,
          rlcard_root=None, fabledan_root=None, danks_checkpoint=None, template=None,
          profile="round_robin", danks_pro_config=None, candidate_checkpoint=None,
          candidate_label=None, tribute_eval_config=None, cloud_candidate=False,
          mode="full", extra_dataset_sources=(), extra_kernel_sources=()):
    """Write output/{dataset,kernel}, returning identities and relative config.

    danks_root may be the repository, its versions/v3 directory, or the V3
    DanKS package itself. Checkpoint licensing is read only from the adjacent
    audited DanKS-Train source tree. No external tree is copied wholesale.
    """
    if profile not in ("round_robin", "phase1", "phase2_eval"):
        raise ValueError("profile must be 'round_robin', 'phase1', or 'phase2_eval'")
    if mode not in ("full", "fast"):
        raise ValueError("mode must be 'full' or 'fast'")
    if not isinstance(owner, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,49}", owner) is None:
        raise ValueError("owner must be one Kaggle account name")
    danks_root = _no_links(danks_root or PROJECT_ROOT).resolve(strict=True)
    arena = _no_links(arena_root or PROJECT_ROOT.parent / "guandan-arena").resolve(strict=True)
    rlcard = _no_links(rlcard_root or PROJECT_ROOT.parent / "rlcard-guandan").resolve(strict=True)
    fable = _no_links(fabledan_root or PROJECT_ROOT.parent / "FableDan").resolve(strict=True)
    checkpoint = _no_links(danks_checkpoint or _default_checkpoint()).resolve(strict=True)
    template = _no_links(template or PROJECT_ROOT / "kaggle/cpu_evaluation.py")
    is_pro_profile = profile in ("phase1", "phase2_eval")
    candidate_path = None
    candidate_sha = None
    if profile == "phase2_eval" and not cloud_candidate:
        if not candidate_checkpoint:
            raise ValueError("candidate_checkpoint is required for profile 'phase2_eval'")
        candidate_path = _no_links(candidate_checkpoint).resolve(strict=True)
        if not candidate_path.is_file() or not stat.S_ISREG(candidate_path.stat().st_mode):
            raise FileNotFoundError(f"Missing regular candidate checkpoint: {candidate_path}")
        candidate_sha = _sha256_file(candidate_path)
    package = next((path for path in (
        danks_root / "versions/v3/DanKS", danks_root / "DanKS", danks_root,
    ) if (path / "__init__.py").is_file()), None)
    if package is None:
        raise FileNotFoundError("DanKS V3 source package was not found")
    v3pro_package = None
    guandan_package = None
    if is_pro_profile:
        v3pro_package = danks_root / "versions/v3pro/DanKSPro"
        if not (v3pro_package / "__init__.py").is_file():
            raise FileNotFoundError("DanKSPro V3Pro source package was not found")
        guandan_package = danks_root / "guandan"
        if not (guandan_package / "__init__.py").is_file():
            raise FileNotFoundError("Root guandan engine package was not found")
    files = {}

    def add(name, path):
        _relative_name(name)
        if _private_path(name):
            raise ValueError(f"Private artifact cannot enter payload: {name}")
        if name in files or any(_path_key(name) == _path_key(old) for old in files):
            raise ValueError(f"Duplicate payload source: {name}")
        path = _no_links(path)
        if not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
            raise FileNotFoundError(f"Missing regular payload source: {path}")
        files[name] = path

    # Discover current files on every call, including newly completed workers.
    for relative, path in _walk(PROJECT_ROOT / "cpu_eval"):
        if relative.endswith(".py"):
            add("application/cpu_eval/" + relative, path)
    add("application/examples/danks_arena_adapter.py",
        _source(PROJECT_ROOT, "examples/danks_arena_adapter.py"))
    if is_pro_profile:
        add("application/examples/danks_pro_arena_adapter.py",
            _source(PROJECT_ROOT, "examples/danks_pro_arena_adapter.py"))
    extensions = {".py", ".cpp", ".c", ".cc", ".cxx", ".h", ".hpp"}
    for relative, path in _walk(package):
        if Path(relative).suffix in extensions or Path(relative).name == "CMakeLists.txt":
            add("upstream/danks/DanKS/" + relative, path)
    if (package.parent / "pyproject.toml").is_file():
        add("upstream/danks/pyproject.toml", _source(package.parent, "pyproject.toml"))
    if is_pro_profile:
        for relative, path in _walk(v3pro_package):
            if Path(relative).suffix == ".py":
                add("upstream/v3pro/DanKSPro/" + relative, path)
        if (v3pro_package.parent / "pyproject.toml").is_file():
            add("upstream/v3pro/pyproject.toml", _source(v3pro_package.parent, "pyproject.toml"))
        for relative, path in _walk(guandan_package):
            if Path(relative).suffix == ".py":
                add("upstream/guandan/guandan/" + relative, path)
    for relative in ARENA_FILES:
        add("upstream/arena/" + relative, _source(arena, relative))
    for relative in _rlcard_sources(rlcard):
        add("upstream/rlcard/" + relative, _source(rlcard, relative))
    for relative in FABLE_FILES:
        add("upstream/fabledan/" + relative, _source(fable, relative))

    weights = {
        "danks": ("weights/top10_selector_v3_online.pt", checkpoint),
        "fabledan": ("weights/fabledan_weights.npz", _source(fable, "dist/fabledan_weights.npz")),
        "danzero": ("upstream/rlcard/" + DANZERO_CHECKPOINT, _source(rlcard, DANZERO_CHECKPOINT)),
    }
    expected_weight_hashes = dict(WEIGHT_HASHES)
    for name, (relative, path) in weights.items():
        if _sha256_file(path) != expected_weight_hashes[name]:
            raise ValueError(f"{name} checkpoint SHA256 mismatch")
        add(relative, path)
    if profile == "phase2_eval" and not cloud_candidate:
        assert candidate_path is not None and candidate_sha is not None
        weights["danks_p2"] = ("weights/danks_p2_candidate.pt", candidate_path)
        expected_weight_hashes["danks_p2"] = candidate_sha
        add("weights/danks_p2_candidate.pt", candidate_path)
    licensed_roots = {
        "danks": danks_root, "arena": arena, "rlcard": rlcard,
        "fabledan": fable, "danks-train": _weight_license_root(checkpoint),
    }
    for label, root in licensed_roots.items():
        # Only relevant V3 (and V3Pro for phase1/phase2_eval) licenses from DanKS repositories;
        # external model roots retain all their own license/NOTICE files, excluding artifacts.
        roots = [("", root)]
        if label in {"danks", "danks-train"}:
            v3 = root / "versions/v3"
            if label == "danks" and package.parent != root:
                v3 = package.parent
            roots = [("", root), ("versions/v3/", v3)] if v3.is_dir() and v3 != root else [("", root)]
            if is_pro_profile and label == "danks":
                v3pro_dir = root / "versions/v3pro"
                if v3pro_dir.is_dir():
                    roots.append(("versions/v3pro/", v3pro_dir))
        for prefix, directory in roots:
            entries = ((p.name, p) for p in directory.iterdir()) if (
                label in {"danks", "danks-train"} and not prefix) else _walk(directory)
            for relative, path in entries:
                if path.is_file() and _license_file(path.name):
                    add("licenses/" + label + "/" + prefix + relative, path)

    if profile == "phase2_eval":
        from .common import PHASE2_EVAL_SCHEMA, validate_danks_pro_config
        pro_cfg = dict(PHASE1_DANKS_PRO_CONFIG)
        if danks_pro_config is not None:
            pro_cfg.update(danks_pro_config)
        pro_cfg = validate_danks_pro_config(pro_cfg)
        tribute_cfg = dict(PHASE2_TRIBUTE_EVAL_FAST_CONFIG if mode == "fast" else PHASE2_TRIBUTE_EVAL_CONFIG)
        if tribute_eval_config is not None:
            tribute_cfg.update(tribute_eval_config)
        weight_cfg = {name: {"path": entry[0], "sha256": expected_weight_hashes[name]} for name, entry in weights.items()}
        if cloud_candidate:
            weight_cfg["danks_p2"] = {
                "path": "__CLOUD_DISCOVER__",
                "sha256": "__CLOUD_DISCOVER__",
                "label": str(candidate_label or "cloud_candidate"),
            }
        else:
            assert candidate_path is not None
            weight_cfg["danks_p2"]["label"] = str(candidate_label or f"{candidate_path.parent.name}/{candidate_path.name}")
        eval_seeds = [20261119, 20261120] if mode == "fast" else list(range(20261119, 20261129))
        eval_comparisons = (
            [["danks_p2", "danks_pro"], ["danks_p2", "danzero"]]
            if mode == "fast"
            else [["danks_p2", "danks_pro"], ["danks_p2", "fabledan"], ["danks_p2", "danzero"]]
        )
        config = {
            "schema": PHASE2_EVAL_SCHEMA,
            "sources": {name: "upstream/" + name for name in ("danks", "v3pro", "guandan", "arena", "rlcard", "fabledan")},
            "weights": weight_cfg,
            "seeds": eval_seeds, "levels": list("23456789TJQKA"),
            "first_seats": list(range(4)),
            "comparisons": eval_comparisons,
            "max_steps": 1000, "max_partitions": 8,
            "danks_pro": pro_cfg,
            "tribute_eval": tribute_cfg,
        }
    elif profile == "phase1":
        from .common import validate_danks_pro_config
        pro_cfg = dict(PHASE1_DANKS_PRO_CONFIG)
        if danks_pro_config is not None:
            pro_cfg.update(danks_pro_config)
        pro_cfg = validate_danks_pro_config(pro_cfg)
        config = {
            "schema": "danks_cpu_phase1_v1",
            "sources": {name: "upstream/" + name for name in ("danks", "v3pro", "guandan", "arena", "rlcard", "fabledan")},
            "weights": {name: {"path": entry[0], "sha256": expected_weight_hashes[name]} for name, entry in weights.items()},
            "seeds": list(range(20261119, 20261129)), "levels": list("23456789TJQKA"),
            "first_seats": list(range(4)),
            "comparisons": [["danks_pro", "fabledan"], ["danks_pro", "danzero"]],
            "max_steps": 1000, "max_partitions": 8,
            "danks_pro": pro_cfg,
        }
    else:
        config = {
            "schema": "danks_cpu_round_robin_v1",
            "sources": {name: "upstream/" + name for name in ("danks", "arena", "rlcard", "fabledan")},
            "weights": {name: {"path": entry[0], "sha256": expected_weight_hashes[name]} for name, entry in weights.items()},
            "seeds": list(range(20261119, 20261129)), "levels": list("23456789TJQKA"),
            "first_seats": list(range(4)),
            "comparisons": [["danks", "fabledan"], ["danks", "danzero"], ["fabledan", "danzero"]],
            "max_steps": 1000, "max_partitions": 8,
        }
    # Fail invalid template bindings before creating any package output.
    _render_template(template, "0" * 64, "0" * 64)
    output = _no_links(output)
    dataset, kernel = output / "dataset", output / "kernel"
    if os.path.lexists(dataset) or os.path.lexists(kernel):
        raise FileExistsError("Choose a fresh output: dataset/kernel already exists")
    dataset.mkdir(parents=True)
    kernel.mkdir()
    manifest = {"schema": MANIFEST_SCHEMA, "files": {}}
    archive = dataset / "payload.zip"

    def write_member(zipped, name, source):
        info = zipfile.ZipInfo(name, (2026, 11, 19, 0, 0, 0))
        info.create_system = 3
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        digest = hashlib.sha256()
        with zipped.open(info, "w") as target:
            if isinstance(source, bytes):
                target.write(source)
                digest.update(source)
            else:
                with source.open("rb") as handle:
                    for block in iter(lambda: handle.read(_BLOCK), b""):
                        target.write(block)
                        digest.update(block)
        return digest.hexdigest()

    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as zipped:
        for relative, path in sorted(files.items()):
            manifest["files"][relative] = write_member(zipped, relative, path)
        manifest["files"]["config.json"] = write_member(zipped, "config.json", _json_bytes(config))
        for name, (relative, _) in weights.items():
            if manifest["files"][relative] != expected_weight_hashes[name]:
                raise ValueError(f"{name} checkpoint changed during packaging")
        manifest_sha = write_member(zipped, "payload_manifest.json", _json_bytes(manifest))
    payload_sha = _sha256_file(archive)
    suffix = payload_sha[:16]
    if profile == "phase2_eval":
        dataset_id = f"{owner}/danks-phase2-cpu-eval-payload-{suffix}"
        kernel_id = f"{owner}/danks-phase2-cpu-eval-{suffix}"
        dataset_title = f"DanKS Phase2 CPU Eval Payload {suffix}"
        kernel_title = f"DanKS Phase2 CPU Eval {suffix}"
    elif profile == "phase1":
        dataset_id = f"{owner}/danks-phase1-cpu-payload-{suffix}"
        kernel_id = f"{owner}/danks-phase1-cpu-{suffix}"
        dataset_title = f"DanKS Phase 1 CPU payload {suffix}"
        kernel_title = f"DanKS Phase 1 CPU {suffix}"
    else:
        dataset_id = f"{owner}/danks-three-model-cpu-payload-{suffix}"
        kernel_id = f"{owner}/danks-three-model-cpu-{suffix}"
        dataset_title = f"DanKS three model CPU payload {suffix}"
        kernel_title = f"DanKS three model CPU {suffix}"
    dataset_metadata = {
        "id": dataset_id, "title": dataset_title,
        "isPrivate": True, "licenses": [{"name": "other"}],
        "description": "Private inference sources and pinned checkpoints; individual licenses are in payload licenses/.",
    }
    ds_sources = [dataset_id] + [s for s in extra_dataset_sources if s and s != dataset_id]
    k_sources = [s for s in extra_kernel_sources if s]
    kernel_metadata = {
        "id": kernel_id, "title": kernel_title,
        "code_file": "cpu_evaluation.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": ds_sources, "competition_sources": [], "kernel_sources": k_sources,
    }
    (dataset / "dataset-metadata.json").write_bytes(_json_bytes(dataset_metadata))
    (kernel / "kernel-metadata.json").write_bytes(_json_bytes(kernel_metadata))
    (kernel / "cpu_evaluation.py").write_text(
        _render_template(template, payload_sha, manifest_sha), encoding="utf-8")
    return dict(dataset_id=dataset_id, kernel_id=kernel_id, payload_sha256=payload_sha,
                manifest_sha256=manifest_sha, output=str(output), config=config)


def build_phase1(output, **kwargs):
    """Build the Phase 1 V3Pro (budgeted retrieval + SafeGate + Rules + PureExact<=10) bundle."""
    return build(output, profile="phase1", **kwargs)


PHASE2_TRIBUTE_EVAL_FAST_CONFIG = {
    "num_seeds": 3,
    "rounds_per_segment": 3,
    "max_hours": 0.75,
}


def build_phase2_eval(output, *, candidate_checkpoint=None, cloud_candidate=False, **kwargs):
    """Build the 0-GPU Phase 2 candidate formal CPU evaluation bundle (single-deal + tribute)."""
    return build(
        output,
        profile="phase2_eval",
        candidate_checkpoint=candidate_checkpoint,
        cloud_candidate=cloud_candidate,
        **kwargs,
    )


PHASE2_GPU_PROBE_TRAIN_CONFIG = {
    "num_workers": 4,
    "tables_per_worker": 20,
    "infer_batch": 64,
    "infer_coalesce_ms": 8.0,
    "retrieval_budget_sec": 1.0,
    "rollout_fast_budget": True,
    "max_partitions": 6,
    "tribute_ratio": 0.5,
    "rounds_per_segment": 3,
    "min_update_steps": 4096,
    "batch_size": 512,
    "epochs": 2,
    "train_iters": 2,
    "lr": 2.5e-5,
    "clip_ratio": 0.10,
    "target_kl": 0.025,
    "entropy_coef": 0.025,
    "team_belief_coef": 0.05,
    "ref_kl_coef": 0.003,
    "ref_kl_temperature": 1.5,
    "critic_warmup_updates": 4,
    "critic_replay_capacity": 32768,
    "critic_replay_samples": 8192,
    "critic_replay_epochs": 2,
    "critic_replay_batch_size": 1024,
    "min_best_anchor_games": 80,
    "league_add_every": 6,
    "save_every_updates": 3,
    "keep_snapshots": 3,
    "max_updates": 12,
    "max_hours": 1.25,
    "seed": 2026,
    "use_aligned_init": False,
    "use_kscb_anchor": False,
    "kscb_aux_coef": 0.08,
    "kscb_aux_steps": 4,
    "kscb_aux_batch_size": 512,
    "kscb_label_smoothing": 0.05,
    "auto_resume": False,
}

PHASE2_GPU_FULL_TRAIN_CONFIG = {
    **PHASE2_GPU_PROBE_TRAIN_CONFIG,
    "min_update_steps": 6144,
    "entropy_coef": 0.013,
    "ref_kl_coef": 0.004,
    "ref_kl_temperature": 1.5,
    "ref_kl_use_init": True,
    "ref_kl_anneal_updates": 200,
    "ref_kl_min_coef": 0.0005,
    "logit_l2_coef": 2.0e-4,
    "tactical_bomb_share": 0.05,
    "kscb_aux_coef": 0.03,
    "kscb_aux_steps": 2,
    "kscb_bomb_weight": 1.20,
    "kscb_lead_weight": 1.25,
    "kscb_play_weight": 1.0,
    "kscb_opening_single_weight": 0.40,
    "stochastic_league_opponents": True,
    "self_play_prob": 0.35,
    "anchor_prob": 0.15,
    "aligned_anchor_prob": 0.15,
    "historical_prob": 0.25,
    "retrieval_prob": 0.10,
    "critic_warmup_updates": 4,
    "critic_replay_capacity": 65536,
    "critic_replay_samples": 16384,
    "critic_replay_epochs": 2,
    "critic_replay_batch_size": 1024,
    "league_add_every": 15,
    "save_every_updates": 25,
    "keep_snapshots": 6,
    "max_updates": 350,
    "max_hours": 10.5,
    "use_aligned_init": True,
    "use_kscb_anchor": True,
}

PHASE2_GPU_FAST_TRAIN_CONFIG = {
    **PHASE2_GPU_FULL_TRAIN_CONFIG,
    "min_update_steps": 4096,
    "entropy_coef": 0.020,
    "ref_kl_coef": 0.005,
    "ref_kl_anneal_updates": 60,
    "critic_warmup_updates": 4,
    "critic_replay_capacity": 32768,
    "critic_replay_samples": 8192,
    "min_best_anchor_games": 40,
    "league_add_every": 10,
    "save_every_updates": 10,
    "keep_snapshots": 4,
    "max_updates": 80,
    "max_hours": 3.5,
}

PHASE2_GPU_V4_TRAIN_CONFIG = {
    **PHASE2_GPU_FULL_TRAIN_CONFIG,
    "entropy_coef": 0.012,
    "entropy_min_coef": 0.004,
    "entropy_anneal_updates": 300,
    "rollout_temp": 1.0,
    "rollout_min_temp": 0.85,
    "rollout_temp_anneal_updates": 300,
    "logit_l2_coef": 5.0e-5,
    "kscb_label_smoothing": 0.01,
    "first_place_bonus": 0.25,
    "last_place_penalty": 0.25,
    "double_down_scale": 1.20,
    "double_up_scale": 1.07,
    "tactical_bomb_share": 0.05,
    "tactical_must_block_share": 0.10,
    "self_play_prob": 0.30,
    "anchor_prob": 0.15,
    "aligned_anchor_prob": 0.15,
    "historical_prob": 0.20,
    "retrieval_prob": 0.10,
    "aggressive_retrieval_prob": 0.10,
}

KSCB_EXTRACT_CONFIG = {
    "splits": "train,val",
    "max_train_decisions": 300000,
    "max_val_decisions": 25000,
    "max_test_decisions": 0,
    "shard_size": 10000,
    "num_workers": 4,
    "matches_per_task": 4,
    "retrieval_budget_sec": 1.0,
    "max_partitions": 8,
    "keep_trivial": False,
    "quality_filter": "winner_clean",
    "max_hours": 8.0,
}

KSCB_EXTRACT_FAST_CONFIG = {
    **KSCB_EXTRACT_CONFIG,
    "max_train_decisions": 40000,
    "max_val_decisions": 6000,
    "max_hours": 3.0,
}

PHASE2_GPU_ALIGN_CONFIG = {
    "multi_gpu": "auto",
    "epochs": 6,
    "batch_size": 1024,
    "eval_batch_size": 1024,
    "lr": 6.0e-5,
    "min_lr_ratio": 0.1,
    "weight_decay": 1.0e-4,
    "label_smoothing": 0.05,
    "ref_kl_coef": 0.0,
    "ref_kl_temperature": 1.5,
    "value_coef": 0.20,
    "bomb_weight": 1.35,
    "lead_weight": 1.25,
    "play_weight": 1.0,
    "non_level2_weight": 1.20,
    "tribute_weight": 1.20,
    "opening_single_weight": 0.40,
    "logit_l2_coef": 2.0e-4,
    "policy_head_hidden_max_norm": 25.0,
    "policy_head_output_scale": 0.5,
    "seed": 2026,
}

PHASE2_GPU_ALIGN_FAST_CONFIG = {
    **PHASE2_GPU_ALIGN_CONFIG,
    "batch_size": 512,
}

PHASE2_GPU_V4_ALIGN_CONFIG = {
    **PHASE2_GPU_ALIGN_CONFIG,
    "label_smoothing": 0.01,
    "logit_l2_coef": 5.0e-5,
    "policy_head_hidden_max_norm": 35.0,
    "policy_head_output_scale": 0.65,
}


def _collect_danks_training_sources(danks_root):
    package = next((path for path in (
        danks_root / "versions/v3/DanKS", danks_root / "DanKS", danks_root,
    ) if (path / "__init__.py").is_file()), None)
    if package is None:
        raise FileNotFoundError("DanKS V3 source package was not found")
    guandan_package = danks_root / "guandan"
    if not (guandan_package / "__init__.py").is_file():
        raise FileNotFoundError("Root guandan engine package was not found")
    return package, guandan_package


def _write_bound_bundle(output, *, files, config, template, dataset_id_prefix, dataset_title_prefix,
                        dataset_desc, kernel_id_prefix, kernel_title_prefix, code_file, owner,
                        enable_gpu, extra_dataset_sources=(), extra_kernel_sources=()):
    _render_template(template, "0" * 64, "0" * 64)
    output = _no_links(output)
    dataset, kernel = output / "dataset", output / "kernel"
    if os.path.lexists(dataset) or os.path.lexists(kernel):
        raise FileExistsError("Choose a fresh output: dataset/kernel already exists")
    dataset.mkdir(parents=True)
    kernel.mkdir()
    manifest = {"schema": MANIFEST_SCHEMA, "files": {}}
    archive = dataset / "payload.zip"

    def write_member(zipped, name, source):
        info = zipfile.ZipInfo(name, (2026, 11, 28, 0, 0, 0))
        info.create_system = 3
        info.external_attr = (stat.S_IFREG | 0o644) << 16
        info.compress_type = zipfile.ZIP_DEFLATED
        digest = hashlib.sha256()
        with zipped.open(info, "w") as target:
            if isinstance(source, bytes):
                target.write(source)
                digest.update(source)
            else:
                with source.open("rb") as handle:
                    for block in iter(lambda: handle.read(_BLOCK), b""):
                        target.write(block)
                        digest.update(block)
        return digest.hexdigest()

    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as zipped:
        for relative, path in sorted(files.items()):
            manifest["files"][relative] = write_member(zipped, relative, path)
        manifest["files"]["config.json"] = write_member(zipped, "config.json", _json_bytes(config))
        manifest_sha = write_member(zipped, "payload_manifest.json", _json_bytes(manifest))

    payload_sha = _sha256_file(archive)
    suffix = payload_sha[:16]
    dataset_slug = f"{dataset_id_prefix}-{suffix}"
    kernel_slug = f"{kernel_id_prefix}-{suffix}"
    if not (6 <= len(dataset_slug) <= 50):
        raise ValueError(f"Kaggle dataset slug length must be 6..50, got {len(dataset_slug)}: {dataset_slug}")
    if not (6 <= len(kernel_slug) <= 50):
        raise ValueError(f"Kaggle kernel slug length must be 6..50, got {len(kernel_slug)}: {kernel_slug}")
    dataset_id = f"{owner}/{dataset_slug}"
    kernel_id = f"{owner}/{kernel_slug}"
    dataset_metadata = {
        "id": dataset_id,
        "title": f"{dataset_title_prefix} {suffix}",
        "isPrivate": True,
        "licenses": [{"name": "other"}],
        "description": dataset_desc,
    }
    ds_sources = [dataset_id] + [s for s in extra_dataset_sources if s and s != dataset_id]
    k_sources = [s for s in extra_kernel_sources if s]
    kernel_metadata = {
        "id": kernel_id,
        "title": f"{kernel_title_prefix} {suffix}",
        "code_file": code_file,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": bool(enable_gpu),
        "enable_tpu": False,
        "enable_internet": True,
        "dataset_sources": ds_sources,
        "competition_sources": [],
        "kernel_sources": k_sources,
    }
    (dataset / "dataset-metadata.json").write_bytes(_json_bytes(dataset_metadata))
    (kernel / "kernel-metadata.json").write_bytes(_json_bytes(kernel_metadata))
    (kernel / code_file).write_text(
        _render_template(template, payload_sha, manifest_sha), encoding="utf-8"
    )
    return dict(
        dataset_id=dataset_id,
        kernel_id=kernel_id,
        payload_sha256=payload_sha,
        manifest_sha256=manifest_sha,
        output=str(output),
        config=config,
    )


def build_kscb_extract(
    output,
    *,
    owner="hachiko123",
    danks_root=None,
    kscb_dataset=None,
    template=None,
    extract_config=None,
    mode="full",
):
    """Build a private Kaggle 0-GPU CPU payload & kernel bundle for KSCB shard extraction."""
    if mode not in ("full", "fast"):
        raise ValueError("mode must be 'full' or 'fast'")
    if not isinstance(owner, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,49}", owner) is None:
        raise ValueError("owner must be one Kaggle account name")
    danks_root = _no_links(danks_root or PROJECT_ROOT).resolve(strict=True)
    kscb_path = _no_links(kscb_dataset or danks_root / "datasets/guandan_matches.jsonl.gz").resolve(strict=True)
    template = _no_links(template or PROJECT_ROOT / "kaggle/cpu_kscb_extract.py")
    package, guandan_package = _collect_danks_training_sources(danks_root)
    if _sha256_file(kscb_path) != KSCB_DATASET_SHA256:
        raise ValueError("Pinned KSCB dataset SHA256 mismatch")

    files = {}

    def add(name, path):
        _relative_name(name)
        if _private_path(name):
            raise ValueError(f"Private artifact cannot enter payload: {name}")
        if name in files or any(_path_key(name) == _path_key(old) for old in files):
            raise ValueError(f"Duplicate payload source: {name}")
        path = _no_links(path)
        if not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
            raise FileNotFoundError(f"Missing regular payload source: {path}")
        files[name] = path

    extensions = {".py", ".cpp", ".c", ".cc", ".cxx", ".h", ".hpp"}
    for relative, path in _walk(package):
        if Path(relative).suffix in extensions or Path(relative).name == "CMakeLists.txt":
            add("upstream/danks/DanKS/" + relative, path)
    if (package.parent / "pyproject.toml").is_file():
        add("upstream/danks/pyproject.toml", _source(package.parent, "pyproject.toml"))
    for relative, path in _walk(guandan_package):
        if Path(relative).suffix == ".py":
            add("upstream/guandan/guandan/" + relative, path)
    # Use non-.gz suffix so Kaggle dataset extraction does not auto-gunzip and break SHA-256 verification.
    add("datasets/guandan_matches.kscb_gz", kscb_path)

    ecfg = dict(KSCB_EXTRACT_FAST_CONFIG if mode == "fast" else KSCB_EXTRACT_CONFIG)
    if extract_config:
        ecfg.update(extract_config)
    config = {
        "schema": "danks_cpu_kscb_extract_v1",
        "sources": {"danks": "upstream/danks", "guandan": "upstream/guandan"},
        "kscb": {"path": "datasets/guandan_matches.kscb_gz", "sha256": KSCB_DATASET_SHA256},
        "extract": ecfg,
    }
    return _write_bound_bundle(
        output,
        files=files,
        config=config,
        template=template,
        dataset_id_prefix="danks-p2-kscb-fast-payload" if mode == "fast" else "danks-phase2-kscb-extract-payload",
        dataset_title_prefix="DanKS P2 KSCB Fast Payload" if mode == "fast" else "DanKS Phase2 KSCB Extract Payload",
        dataset_desc="Private 0-GPU KSCB shard extraction sources and pinned human dataset.",
        kernel_id_prefix="danks-p2-kscb-fast" if mode == "fast" else "danks-phase2-kscb-extract",
        kernel_title_prefix="DanKS P2 KSCB Fast" if mode == "fast" else "DanKS Phase2 KSCB Extract",
        code_file="cpu_kscb_extract.py",
        owner=owner,
        enable_gpu=False,
    )


def build_phase2_align(
    output,
    *,
    owner="hachiko123",
    danks_root=None,
    danks_checkpoint=None,
    template=None,
    align_config=None,
    mode="full",
    extra_dataset_sources=(),
    extra_kernel_sources=(),
):
    """Build a private Kaggle T4x2 GPU payload & kernel bundle for Stage 2A KSCB alignment."""
    if mode not in ("full", "fast", "v4"):
        raise ValueError("mode must be 'full', 'fast', or 'v4'")
    if not isinstance(owner, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,49}", owner) is None:
        raise ValueError("owner must be one Kaggle account name")
    danks_root = _no_links(danks_root or PROJECT_ROOT).resolve(strict=True)
    checkpoint = _no_links(danks_checkpoint or _default_checkpoint()).resolve(strict=True)
    template = _no_links(template or PROJECT_ROOT / "kaggle/gpu_phase2_align.py")
    package, guandan_package = _collect_danks_training_sources(danks_root)
    if _sha256_file(checkpoint) != WEIGHT_HASHES["danks"]:
        raise ValueError("danks checkpoint SHA256 mismatch")

    files = {}

    def add(name, path):
        _relative_name(name)
        if _private_path(name):
            raise ValueError(f"Private artifact cannot enter payload: {name}")
        if name in files or any(_path_key(name) == _path_key(old) for old in files):
            raise ValueError(f"Duplicate payload source: {name}")
        path = _no_links(path)
        if not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
            raise FileNotFoundError(f"Missing regular payload source: {path}")
        files[name] = path

    for relative, path in _walk(package):
        if Path(relative).suffix == ".py":
            add("upstream/danks/DanKS/" + relative, path)
    for relative, path in _walk(guandan_package):
        if Path(relative).suffix == ".py":
            add("upstream/guandan/guandan/" + relative, path)
    add("weights/top10_selector_v3_online.pt", checkpoint)

    for label, root in (("danks", danks_root), ("danks-train", _weight_license_root(checkpoint))):
        v3 = root / "versions/v3"
        roots = [("", root), ("versions/v3/", v3)] if v3.is_dir() and v3 != root else [("", root)]
        for prefix, directory in roots:
            entries = ((p.name, p) for p in directory.iterdir()) if not prefix else _walk(directory)
            for relative, path in entries:
                if path.is_file() and _license_file(path.name):
                    add("licenses/" + label + "/" + prefix + relative, path)

    if mode == "v4":
        acfg = dict(PHASE2_GPU_V4_ALIGN_CONFIG)
    elif mode == "fast":
        acfg = dict(PHASE2_GPU_ALIGN_FAST_CONFIG)
    else:
        acfg = dict(PHASE2_GPU_ALIGN_CONFIG)
    if align_config:
        acfg.update(align_config)
    config = {
        "schema": "danks_gpu_phase2_align_v1",
        "sources": {"danks": "upstream/danks", "guandan": "upstream/guandan"},
        "weights": {"danks": {"path": "weights/top10_selector_v3_online.pt", "sha256": WEIGHT_HASHES["danks"]}},
        "align": acfg,
    }
    return _write_bound_bundle(
        output,
        files=files,
        config=config,
        template=template,
        dataset_id_prefix="danks-p2-align-fast-payload" if mode == "fast" else "danks-phase2-gpu-align-payload",
        dataset_title_prefix="DanKS P2 Align Fast Payload" if mode == "fast" else "DanKS Phase2 GPU Align Payload",
        dataset_desc="Private Stage 2A T4x2 KSCB calibration sources and pinned v0.1.1 checkpoint.",
        kernel_id_prefix="danks-p2-align-fast" if mode == "fast" else "danks-phase2-gpu-align",
        kernel_title_prefix="DanKS P2 Align Fast" if mode == "fast" else "DanKS Phase2 GPU Align",
        code_file="gpu_phase2_align.py",
        owner=owner,
        enable_gpu=True,
        extra_dataset_sources=extra_dataset_sources,
        extra_kernel_sources=extra_kernel_sources,
    )


def build_phase2_train(
    output,
    *,
    owner="hachiko123",
    danks_root=None,
    danks_checkpoint=None,
    aligned_init_checkpoint=None,
    template=None,
    train_config=None,
    mode="full",
    extra_dataset_sources=(),
    extra_kernel_sources=(),
):
    """Build a private Kaggle T4x2 GPU training/probe/fast payload & kernel bundle."""
    if mode not in ("probe", "fast", "full", "v4"):
        raise ValueError("mode must be 'probe', 'fast', 'full', or 'v4'")
    if not isinstance(owner, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,49}", owner) is None:
        raise ValueError("owner must be one Kaggle account name")
    danks_root = _no_links(danks_root or PROJECT_ROOT).resolve(strict=True)
    checkpoint = _no_links(danks_checkpoint or _default_checkpoint()).resolve(strict=True)
    template = _no_links(template or PROJECT_ROOT / "kaggle/gpu_phase2_train.py")
    package, guandan_package = _collect_danks_training_sources(danks_root)
    if _sha256_file(checkpoint) != WEIGHT_HASHES["danks"]:
        raise ValueError("danks checkpoint SHA256 mismatch")

    files = {}

    def add(name, path):
        _relative_name(name)
        if _private_path(name):
            raise ValueError(f"Private artifact cannot enter payload: {name}")
        if name in files or any(_path_key(name) == _path_key(old) for old in files):
            raise ValueError(f"Duplicate payload source: {name}")
        path = _no_links(path)
        if not path.is_file() or not stat.S_ISREG(path.stat().st_mode):
            raise FileNotFoundError(f"Missing regular payload source: {path}")
        files[name] = path

    extensions = {".py", ".cpp", ".c", ".cc", ".cxx", ".h", ".hpp"}
    for relative, path in _walk(package):
        if Path(relative).suffix in extensions or Path(relative).name == "CMakeLists.txt":
            add("upstream/danks/DanKS/" + relative, path)
    if (package.parent / "pyproject.toml").is_file():
        add("upstream/danks/pyproject.toml", _source(package.parent, "pyproject.toml"))
    for relative, path in _walk(guandan_package):
        if Path(relative).suffix == ".py":
            add("upstream/guandan/guandan/" + relative, path)
    add("weights/top10_selector_v3_online.pt", checkpoint)
    weights_meta = {"danks": {"path": "weights/top10_selector_v3_online.pt", "sha256": WEIGHT_HASHES["danks"]}}
    if aligned_init_checkpoint:
        aligned_path = _no_links(aligned_init_checkpoint).resolve(strict=True)
        if not aligned_path.is_file() or not stat.S_ISREG(aligned_path.stat().st_mode):
            raise FileNotFoundError(f"Missing regular aligned_init checkpoint: {aligned_path}")
        add("weights/best_aligned.pt", aligned_path)
        weights_meta["aligned_init"] = {"path": "weights/best_aligned.pt", "sha256": _sha256_file(aligned_path)}

    for label, root in (("danks", danks_root), ("danks-train", _weight_license_root(checkpoint))):
        v3 = root / "versions/v3"
        roots = [("", root), ("versions/v3/", v3)] if v3.is_dir() and v3 != root else [("", root)]
        for prefix, directory in roots:
            entries = ((p.name, p) for p in directory.iterdir()) if not prefix else _walk(directory)
            for relative, path in entries:
                if path.is_file() and _license_file(path.name):
                    add("licenses/" + label + "/" + prefix + relative, path)

    if mode == "v4":
        tcfg = dict(PHASE2_GPU_V4_TRAIN_CONFIG)
        k_prefix, k_title = "danks-phase2-v4-train", "DanKS Phase2 V4 Train"
    elif mode == "full":
        tcfg = dict(PHASE2_GPU_FULL_TRAIN_CONFIG)
        k_prefix, k_title = "danks-phase2-gpu-train", "DanKS Phase2 GPU Train"
    elif mode == "fast":
        tcfg = dict(PHASE2_GPU_FAST_TRAIN_CONFIG)
        k_prefix, k_title = "danks-phase2-gpu-fast", "DanKS Phase2 GPU Fast"
    else:
        tcfg = dict(PHASE2_GPU_PROBE_TRAIN_CONFIG)
        k_prefix, k_title = "danks-phase2-gpu-probe", "DanKS Phase2 GPU Probe"
    if train_config:
        tcfg.update(train_config)
    config = {
        "schema": "danks_gpu_phase2_train_v1",
        "sources": {"danks": "upstream/danks", "guandan": "upstream/guandan"},
        "weights": weights_meta,
        "train": tcfg,
    }
    return _write_bound_bundle(
        output,
        files=files,
        config=config,
        template=template,
        dataset_id_prefix="danks-phase2-gpu-train-payload",
        dataset_title_prefix="DanKS Phase2 GPU Train Payload",
        dataset_desc="Private Phase 2 Dual-GPU PPO training sources and pinned v0.1.1 anchor checkpoint.",
        kernel_id_prefix=k_prefix,
        kernel_title_prefix=k_title,
        code_file="gpu_phase2_train.py",
        owner=owner,
        enable_gpu=True,
        extra_dataset_sources=extra_dataset_sources,
        extra_kernel_sources=extra_kernel_sources,
    )


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate manifest key: {key}")
        result[key] = value
    return result


def extract_payload(archive, destination, expected_sha, expected_manifest_sha):
    """Verify a bound archive and extract to a new directory; never delete it.

    All paths, file sets, metadata and hashes are checked before creating the
    destination. Links, special files, path aliases and overwrites are refused.
    The caller must pass both digests from its trusted kernel definition.
    """
    _check_digest(expected_sha)
    _check_digest(expected_manifest_sha)
    destination = _no_links(destination)
    if os.path.lexists(destination):
        raise FileExistsError("Payload destination must be a new directory")
    with Path(archive).open("rb") as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(_BLOCK), b""):
            digest.update(block)
        if digest.hexdigest() != expected_sha:
            raise ValueError("Payload archive SHA256 mismatch")
        handle.seek(0)
        try:
            with zipfile.ZipFile(handle) as zipped:
                members = zipped.infolist()
                if len(members) > _MAX_FILES:
                    raise ValueError("Too many payload members")
                files, directories, names = {}, set(), set()
                total = 0
                for member in members:
                    if member.orig_filename != member.filename:
                        raise ValueError("Unsafe NUL in payload filename")
                    name = member.filename[:-1] if member.is_dir() else member.filename
                    _relative_name(name)
                    if _private_path(name):
                        raise ValueError("Private artifact in payload")
                    key = _path_key(name)
                    if key in names:
                        raise ValueError("Duplicate or aliased payload member")
                    names.add(key)
                    kind = stat.S_IFMT(member.external_attr >> 16)
                    allowed = (0, stat.S_IFDIR) if member.is_dir() else (0, stat.S_IFREG)
                    if kind not in allowed or member.flag_bits & 1:
                        raise ValueError("Payload links, special or encrypted files are forbidden")
                    if member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                        raise ValueError("Unsupported payload compression")
                    if member.is_dir():
                        directories.add(name)
                    else:
                        files[name] = member
                        total += member.file_size
                    if total > _MAX_BYTES:
                        raise ValueError("Payload exceeds extraction size limit")
                file_keys = {_path_key(name) for name in files}
                parent_keys = {_path_key(parent.as_posix()) for name in files
                               for parent in PurePosixPath(name).parents if str(parent) != "."}
                if file_keys & parent_keys or any(_path_key(d) not in parent_keys for d in directories):
                    raise ValueError("Conflicting or unbound payload directory")
                manifest_info = files.get("payload_manifest.json")
                if manifest_info is None or manifest_info.file_size > _MAX_MANIFEST_BYTES:
                    raise ValueError("Missing or oversized payload manifest")
                raw = zipped.read(manifest_info)
                if hashlib.sha256(raw).hexdigest() != expected_manifest_sha:
                    raise ValueError("Payload manifest SHA256 mismatch")
                manifest = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
                if (not isinstance(manifest, dict) or set(manifest) != {"schema", "files"}
                        or manifest["schema"] != MANIFEST_SCHEMA or not isinstance(manifest["files"], dict)):
                    raise ValueError("Invalid payload manifest schema")
                expected_files = manifest["files"]
                for name, expected in expected_files.items():
                    _relative_name(name)
                    _check_digest(expected)
                if "payload_manifest.json" in expected_files or set(files) != set(expected_files) | {"payload_manifest.json"}:
                    raise ValueError("Unknown or missing files in payload manifest")

                def copy_checked(name, target=None):
                    result = hashlib.sha256()
                    with zipped.open(files[name]) as source:
                        for block in iter(lambda: source.read(_BLOCK), b""):
                            result.update(block)
                            if target is not None:
                                target.write(block)
                    expected = expected_manifest_sha if name == "payload_manifest.json" else expected_files[name]
                    if result.hexdigest() != expected:
                        raise ValueError(f"Payload content SHA256 mismatch: {name}")

                for name in files:
                    copy_checked(name)
                destination.mkdir(parents=True, exist_ok=False)
                for name in sorted(files):
                    target = _no_links(destination.joinpath(*PurePosixPath(name).parts))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("xb") as output:
                        copy_checked(name, output)
        except (zipfile.BadZipFile, UnicodeError, RuntimeError) as error:
            raise ValueError(f"Invalid payload archive: {error}") from error
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--owner", default="hachiko123")
    parser.add_argument(
        "--profile",
        choices=("round_robin", "phase1", "phase2_eval", "kscb_extract", "phase2_align", "phase2_train"),
        default="round_robin",
    )
    parser.add_argument("--mode", choices=("probe", "fast", "full"), default="full")
    parser.add_argument("--kscb-dataset", default=None)
    parser.add_argument("--candidate-checkpoint", default=None)
    parser.add_argument("--candidate-label", default=None)
    parser.add_argument("--cloud-candidate", action="store_true", help="Discover candidate .pt from attached Kaggle kernel_sources instead of bundling locally.")
    parser.add_argument("--extra-dataset-source", action="append", default=[])
    parser.add_argument("--extra-kernel-source", action="append", default=[])
    for name in ("danks-root", "arena-root", "rlcard-root", "fabledan-root", "danks-checkpoint", "template"):
        parser.add_argument("--" + name)
    args = vars(parser.parse_args())
    profile = args["profile"]
    if profile == "kscb_extract":
        out = build_kscb_extract(
            args["output"],
            owner=args["owner"],
            danks_root=args["danks_root"],
            kscb_dataset=args["kscb_dataset"],
            template=args["template"],
            mode="fast" if args["mode"] == "fast" else "full",
        )
    elif profile == "phase2_align":
        out = build_phase2_align(
            args["output"],
            owner=args["owner"],
            danks_root=args["danks_root"],
            danks_checkpoint=args["danks_checkpoint"],
            template=args["template"],
            mode="fast" if args["mode"] == "fast" else "full",
            extra_dataset_sources=args["extra_dataset_source"],
            extra_kernel_sources=args["extra_kernel_source"],
        )
    elif profile == "phase2_train":
        out = build_phase2_train(
            args["output"],
            owner=args["owner"],
            danks_root=args["danks_root"],
            danks_checkpoint=args["danks_checkpoint"],
            template=args["template"],
            mode=args["mode"],
            extra_dataset_sources=args["extra_dataset_source"],
            extra_kernel_sources=args["extra_kernel_source"],
        )
    else:
        build_args = {
            k: args[k]
            for k in (
                "output", "owner", "profile", "danks_root", "arena_root",
                "rlcard_root", "fabledan_root", "danks_checkpoint", "template",
                "candidate_checkpoint", "candidate_label", "cloud_candidate",
            )
        }
        build_args["mode"] = "fast" if args["mode"] == "fast" else "full"
        build_args["extra_dataset_sources"] = args["extra_dataset_source"]
        build_args["extra_kernel_sources"] = args["extra_kernel_source"]
        out = build(**build_args)
    print(json.dumps(out, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
