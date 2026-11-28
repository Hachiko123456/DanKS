from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
import warnings
import zipfile

import pytest

from cpu_eval import package


def digest(value):
    return hashlib.sha256(value).hexdigest()


def put(root, name, value=""):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else value.encode("utf-8"))
    return path


@pytest.fixture
def sources(tmp_path, monkeypatch):
    project, arena, rlcard, fable = [tmp_path / name for name in ("project", "arena", "rlcard", "fable")]
    for name in ("__init__.py", "common.py", "package.py"):
        put(project, "cpu_eval/" + name, '"""Application source."""\n')
    put(project, "examples/danks_arena_adapter.py", '"""Frozen V3 adapter."""\n')
    put(project, "examples/danks_fabledan_duel.py", "not_in_this_payload = True\n")
    put(project, "examples/danks_danzero_duel.py", "not_in_this_payload = True\n")
    for name, content in {
        "__init__.py": 'GENERATION = "v3"\n',
        "retrieval/__init__.py": "",
        "retrieval/native_cpp/__init__.py": "",
        "retrieval/native_cpp/setup.py": 'print("native build")\n',
        "retrieval/native_cpp/cover.cpp": "// native cover\n",
        "retrieval/native_cpp/actor_core.cpp": "// native actor\n",
        "training/model.py": "",
    }.items():
        put(project, "versions/v3/DanKS/" + name, content)
    put(project, "versions/v3/pyproject.toml", '[project]\nname="danks-v3"\n')
    for root in (project, project / "versions/v3", rlcard, fable):
        put(root, "LICENSE", "Audited source license\n")
    put(project, "NOTICE", "DanKS notice\n")
    put(project, "versions/v3/NOTICE", "V3 notice\n")
    for relative in package.ARENA_FILES:
        put(arena, relative, '"""Arena source."""\n')
    # Initializers really pull in the environment and baseline registration.
    closure = {
        "__init__.py": "from guandan_rlcard.envs.guandan_env import Environment\n",
        "envs/__init__.py": "",
        "envs/guandan_env.py": "from guandan_rlcard.game.game import Game\nclass Environment: pass\n",
        "game/__init__.py": "",
        "game/game.py": "from guandan_rlcard.constants import RANKS\nclass Game: pass\n",
        "game/unused_rule.py": "RULE = 1\n",
        "constants.py": 'RANKS = "23456789TJQKA"\n',
        "baselines/__init__.py": "from guandan_rlcard.baselines.random_agent import RandomAgent\n",
        "baselines/random_agent.py": "from guandan_rlcard.agents.base_agent import Agent\nclass RandomAgent: pass\n",
        "agents/__init__.py": "",
        "agents/base_agent.py": "class Agent: pass\n",
        "baselines/danzero/__init__.py": "",
        "baselines/danzero/danzero_agent.py": "from .actor import Action\nfrom . import danutil\n",
        "baselines/danzero/actor.py": "from .model import Model\nclass Action: pass\n",
        "baselines/danzero/model.py": "class Model: pass\n",
        "baselines/danzero/danutil.py": "",
    }
    for relative, content in closure.items():
        put(rlcard, "guandan_rlcard/" + relative, content)
    for relative in package.FABLE_FILES:
        put(fable, relative, '"""FableDan source."""\n')
    checkpoint = put(tmp_path, "review/top10_selector_v3_online.pt", b"synthetic danks checkpoint")
    fable_weight = put(fable, "dist/fabledan_weights.npz", b"synthetic fabledan checkpoint")
    danzero_weight = put(rlcard, package.DANZERO_CHECKPOINT, b"synthetic danzero checkpoint")
    weight_license = tmp_path / "review/source"
    put(weight_license, "LICENSE", "Apache License Version 2.0\n")
    put(weight_license, "NOTICE", "DanKS-Train code and associated model weights use Apache-2.0\n")
    put(weight_license, "private_training_code.py", "must_not_be_uploaded = True\n")
    for name, path in (("danks", checkpoint), ("fabledan", fable_weight), ("danzero", danzero_weight)):
        monkeypatch.setitem(package.WEIGHT_HASHES, name, digest(path.read_bytes()))
    template = put(project, "kaggle/cpu_evaluation.py", (
        'PAYLOAD_SHA256 = "__PAYLOAD_SHA256__"\n'
        'MANIFEST_SHA256 = "__MANIFEST_SHA256__"\n'
        'BINDINGS = ("__PAYLOAD_SHA256__", "__MANIFEST_SHA256__")\n'
        'def untouched():\n    return "template content is fixed"\n'
    ))
    monkeypatch.setattr(package, "PROJECT_ROOT", project)
    return dict(danks_root=project, arena_root=arena, rlcard_root=rlcard,
                fabledan_root=fable, danks_checkpoint=checkpoint, template=template)


def test_build_relative_config_whitelist_licenses_and_private_cpu_metadata(tmp_path, sources):
    project = sources["danks_root"]
    for root, names in (
        (project, (".git/config", "runs/previous/result.json", ".env", "kaggle.json")),
        (project / "cpu_eval", (".git/secret.py", "__pycache__/stale.py", ".env", "credentials.py", "kaggle.json")),
        (project / "versions/v3/DanKS", ("build/leak.py", "secret.pem", "native.so", "credentials/private.py")),
        (sources["rlcard_root"], ("unrelated.py", "guandan_rlcard/baselines/perfectdan/ppo_agent.py", "kaggle.json")),
        (sources["fabledan_root"], ("fabledan/train.py", "dist/unrelated.pt", "credentials.json")),
    ):
        for name in names:
            put(root, name, "CREDENTIAL_OR_UNRELATED_ARTIFACT_SENTINEL\n")
    result = package.build(tmp_path / "build", owner="hachiko123", **sources)
    assert set(result) == {"dataset_id", "kernel_id", "payload_sha256", "manifest_sha256", "output", "config"}
    output = Path(result["output"])
    archive = output / "dataset/payload.zip"
    assert result["payload_sha256"] == digest(archive.read_bytes())
    assert result["kernel_id"].startswith("hachiko123/danks-three-model-cpu-")
    assert result["dataset_id"] != result["kernel_id"]
    with zipfile.ZipFile(archive) as zipped:
        names = set(zipped.namelist())
        raw_manifest = zipped.read("payload_manifest.json")
        manifest = json.loads(raw_manifest)
        assert result["manifest_sha256"] == digest(raw_manifest)
        assert manifest["schema"] == package.MANIFEST_SCHEMA
        assert set(manifest["files"]) == names - {"payload_manifest.json"}
        for name, expected in manifest["files"].items():
            assert digest(zipped.read(name)) == expected
            assert not Path(name).is_absolute() and "\\" not in name and ":" not in name
            assert b"CREDENTIAL_OR_UNRELATED_ARTIFACT_SENTINEL" not in zipped.read(name)
        assert "application/examples/danks_arena_adapter.py" in names
        assert not any("duel.py" in name for name in names)
        assert "upstream/danks/DanKS/retrieval/native_cpp/setup.py" in names
        assert "upstream/danks/DanKS/retrieval/native_cpp/cover.cpp" in names
        assert "upstream/rlcard/guandan_rlcard/__init__.py" in names
        assert "upstream/rlcard/guandan_rlcard/envs/guandan_env.py" in names
        assert "upstream/rlcard/guandan_rlcard/game/unused_rule.py" in names
        assert "upstream/rlcard/guandan_rlcard/baselines/random_agent.py" in names
        assert "licenses/danks/LICENSE" in names
        assert "licenses/danks/versions/v3/NOTICE" in names
        assert "licenses/rlcard/LICENSE" in names and "licenses/fabledan/LICENSE" in names
        assert zipped.read("licenses/danks-train/NOTICE") == (sources["danks_checkpoint"].parent / "source/NOTICE").read_bytes()
        assert not any(name.startswith("licenses/arena/") for name in names)
        assert not any("private_training_code" in name for name in names)
        config = json.loads(zipped.read("config.json"))
        assert config == result["config"]
        assert config["schema"] == "danks_cpu_round_robin_v1"
        assert config["sources"] == {name: "upstream/" + name for name in ("danks", "arena", "rlcard", "fabledan")}
        assert config["seeds"] == list(range(20261119, 20261129))
        assert config["levels"] == list("23456789TJQKA")
        assert config["first_seats"] == [0, 1, 2, 3]
        assert config["comparisons"] == [["danks", "fabledan"], ["danks", "danzero"], ["fabledan", "danzero"]]
        assert config["max_steps"] == 1000 and config["max_partitions"] == 8
        for name, entry in config["weights"].items():
            assert set(entry) == {"path", "sha256"}
            assert entry["sha256"] == package.WEIGHT_HASHES[name] == manifest["files"][entry["path"]]
        assert config["weights"]["danzero"]["path"] == "upstream/rlcard/" + package.DANZERO_CHECKPOINT
    metadata = json.loads((output / "dataset/dataset-metadata.json").read_text())
    kernel = json.loads((output / "kernel/kernel-metadata.json").read_text())
    assert metadata["isPrivate"] is True and metadata["id"] == result["dataset_id"]
    assert kernel["is_private"] is True
    assert kernel["enable_gpu"] is False and kernel["enable_tpu"] is False
    assert kernel["enable_internet"] is True and kernel["dataset_sources"] == [result["dataset_id"]]
    assert kernel["id"] == result["kernel_id"] and kernel["code_file"] == "cpu_evaluation.py"
    expected_script = sources["template"].read_text().replace("__PAYLOAD_SHA256__", result["payload_sha256"]).replace("__MANIFEST_SHA256__", result["manifest_sha256"])
    assert (output / "kernel/cpu_evaluation.py").read_text() == expected_script
    root = package.extract_payload(archive, tmp_path / "unpacked", result["payload_sha256"], result["manifest_sha256"])
    assert root == tmp_path / "unpacked"
    assert (root / "upstream/danks/DanKS/__init__.py").is_file()


def test_each_build_discovers_new_application_sources_and_never_overwrites(tmp_path, sources):
    first = package.build(tmp_path / "first", **sources)
    put(sources["danks_root"], "cpu_eval/worker.py", "WORKER_IS_CURRENT = True\n")
    second = package.build(tmp_path / "second", **sources)
    assert first["payload_sha256"] != second["payload_sha256"]
    assert first["dataset_id"] != second["dataset_id"] and first["kernel_id"] != second["kernel_id"]
    with zipfile.ZipFile(tmp_path / "second/dataset/payload.zip") as zipped:
        assert zipped.read("application/cpu_eval/worker.py") == b"WORKER_IS_CURRENT = True\n"
    with pytest.raises(FileExistsError):
        package.build(tmp_path / "first", **sources)


@pytest.mark.parametrize("model", ["danks", "fabledan", "danzero"])
def test_build_rejects_any_unpinned_weight(tmp_path, sources, model):
    path = {"danks": sources["danks_checkpoint"],
            "fabledan": sources["fabledan_root"] / "dist/fabledan_weights.npz",
            "danzero": sources["rlcard_root"] / package.DANZERO_CHECKPOINT}[model]
    path.write_bytes(b"tampered checkpoint")
    with pytest.raises(ValueError, match="checkpoint SHA256 mismatch"):
        package.build(tmp_path / "build", **sources)
    assert not (tmp_path / "build").exists()


def test_missing_import_closure_and_weight_license_fail_closed(tmp_path, sources):
    dependency = sources["rlcard_root"] / "guandan_rlcard/envs/guandan_env.py"
    dependency.unlink()
    with pytest.raises(FileNotFoundError, match="Missing DanZero dependency"):
        package.build(tmp_path / "build", **sources)
    put(sources["rlcard_root"], "guandan_rlcard/envs/guandan_env.py", "class Environment: pass\n")
    (sources["danks_checkpoint"].parent / "source/NOTICE").unlink()
    with pytest.raises(FileNotFoundError, match="LICENSE and weight NOTICE"):
        package.build(tmp_path / "build", **sources)


@pytest.mark.parametrize("template", [
    'PAYLOAD_SHA256="__PAYLOAD_SHA256__"\n',
    'PAYLOAD_SHA256="__PAYLOAD_SHA256__"\nPAYLOAD_SHA256="__PAYLOAD_SHA256__"\nMANIFEST_SHA256="__MANIFEST_SHA256__"\n',
    'PAYLOAD_SHA256="prefix__PAYLOAD_SHA256__"\nMANIFEST_SHA256="__MANIFEST_SHA256__"\n',
])
def test_template_binding_definitions_are_strict(tmp_path, sources, template):
    sources["template"].write_text(template)
    with pytest.raises(ValueError, match="Template must define exactly one"):
        package.build(tmp_path / "build", **sources)
    assert not (tmp_path / "build").exists()


def make_archive(tmp_path, entries=None, *, manifest=None, manifest_raw=None, include_manifest=True):
    entries = entries if entries is not None else [("data/known.txt", b"bound content")]
    if manifest_raw is None:
        if manifest is None:
            manifest = {"schema": package.MANIFEST_SCHEMA,
                        "files": {(name.filename if isinstance(name, zipfile.ZipInfo) else name): digest(value)
                                  for name, value in entries}}
        manifest_raw = json.dumps(manifest).encode()
    path = tmp_path / "test.zip"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, "w") as zipped:
            for name, value in entries:
                zipped.writestr(name, value)
            if include_manifest:
                zipped.writestr("payload_manifest.json", manifest_raw)
    return path, digest(path.read_bytes()), digest(manifest_raw)


def extract(tmp_path, *args):
    archive, archive_sha, manifest_sha = args
    return package.extract_payload(archive, tmp_path / "fresh", archive_sha, manifest_sha)


@pytest.mark.parametrize("name", [
    "../escaped.txt", "inside/../../escaped.txt", "/absolute.txt", "C:/absolute.txt",
    "C:drive-relative.txt", "\\\\server\\share", "a\\..\\escape", "./dot.txt",
    "empty//component", "trailing./file", "trailing /file", "NUL.txt", "dir/COM1",
    "control\nfile", ".git/config", "kaggle.json", ".env", "credentials/secret.py",
])
def test_extract_rejects_unsafe_or_private_paths_before_writing(tmp_path, name):
    args = make_archive(tmp_path, [(name, b"unsafe")])
    with pytest.raises(ValueError):
        extract(tmp_path, *args)
    assert not (tmp_path / "fresh").exists()
    assert not (tmp_path / "escaped.txt").exists()


@pytest.mark.parametrize("mode", [stat.S_IFLNK, stat.S_IFIFO, stat.S_IFBLK, stat.S_IFCHR, stat.S_IFSOCK, stat.S_IFDIR])
def test_extract_refuses_links_and_special_files(tmp_path, mode):
    info = zipfile.ZipInfo("special")
    info.create_system = 3
    info.external_attr = (mode | 0o777) << 16
    with pytest.raises(ValueError, match="links, special"):
        extract(tmp_path, *make_archive(tmp_path, [(info, b"../escape")]))
    assert not (tmp_path / "fresh").exists()


@pytest.mark.parametrize("names", [
    ("same", "same"), ("Name", "name"), ("caf\u00e9", "cafe\u0301"),
    ("file", "file/child"), ("Dir", "dir/child"), ("dir/", "dir/"),
])
def test_extract_refuses_duplicate_names_aliases_and_parent_file_conflicts(tmp_path, names):
    with pytest.raises(ValueError):
        extract(tmp_path, *make_archive(tmp_path, [(name, b"content") for name in names]))
    assert not (tmp_path / "fresh").exists()


def test_extract_checks_archive_and_manifest_hashes(tmp_path):
    archive, archive_sha, manifest_sha = make_archive(tmp_path)
    with pytest.raises(ValueError, match="archive SHA256 mismatch"):
        extract(tmp_path, archive, "0" * 64, manifest_sha)
    with pytest.raises(ValueError, match="manifest SHA256 mismatch"):
        extract(tmp_path, archive, archive_sha, "0" * 64)
    assert not (tmp_path / "fresh").exists()


def test_extract_checks_content_even_when_archive_hash_matches(tmp_path):
    manifest = {"schema": package.MANIFEST_SCHEMA, "files": {"data/known.txt": digest(b"original")}}
    args = make_archive(tmp_path, manifest=manifest)
    with pytest.raises(ValueError, match="content SHA256 mismatch"):
        extract(tmp_path, *args)
    assert not (tmp_path / "fresh").exists()


@pytest.mark.parametrize("manifest", [
    {"schema": package.MANIFEST_SCHEMA, "files": {}},
    {"schema": package.MANIFEST_SCHEMA, "files": {"data/known.txt": "0" * 64, "missing": "0" * 64}},
    {"schema": package.MANIFEST_SCHEMA, "files": {"data/known.txt": "not-a-digest"}},
    {"schema": package.MANIFEST_SCHEMA, "files": {"payload_manifest.json": "0" * 64}},
    {"schema": "unknown", "files": {}},
    {"schema": package.MANIFEST_SCHEMA, "files": []},
    {"schema": package.MANIFEST_SCHEMA, "files": {}, "unbound": True},
    [],
])
def test_extract_rejects_unknown_missing_or_invalid_manifest_entries(tmp_path, manifest):
    with pytest.raises(ValueError):
        extract(tmp_path, *make_archive(tmp_path, manifest=manifest))
    assert not (tmp_path / "fresh").exists()


def test_extract_rejects_duplicate_json_keys_and_missing_manifest(tmp_path):
    raw = ('{"schema":"' + package.MANIFEST_SCHEMA + '","files":{},"files":{}}').encode()
    with pytest.raises(ValueError, match="Duplicate manifest key"):
        extract(tmp_path, *make_archive(tmp_path, manifest_raw=raw))
    with pytest.raises(ValueError, match="Missing or oversized"):
        extract(tmp_path, *make_archive(tmp_path, include_manifest=False))


def test_extract_never_deletes_existing_directory(tmp_path):
    sentinel = put(tmp_path, "existing/sentinel.txt", b"keep this")
    archive, archive_sha, manifest_sha = make_archive(tmp_path)
    with pytest.raises(FileExistsError):
        package.extract_payload(archive, sentinel.parent, archive_sha, manifest_sha)
    assert sentinel.read_bytes() == b"keep this" and list(sentinel.parent.iterdir()) == [sentinel]


def test_extract_accepts_only_bound_directories(tmp_path):
    info = zipfile.ZipInfo("data/")
    info.external_attr = (stat.S_IFDIR | 0o755) << 16
    manifest = {"schema": package.MANIFEST_SCHEMA, "files": {"data/known.txt": digest(b"ok")}}
    args = make_archive(tmp_path, [(info, b""), ("data/known.txt", b"ok")], manifest=manifest)
    assert (extract(tmp_path, *args) / "data/known.txt").read_bytes() == b"ok"


def test_extract_limits_file_count_total_bytes_and_manifest_bytes(tmp_path, monkeypatch):
    args = make_archive(tmp_path)
    for setting, limit in (("_MAX_FILES", 1), ("_MAX_BYTES", 1), ("_MAX_MANIFEST_BYTES", 1)):
        with monkeypatch.context() as context:
            context.setattr(package, setting, limit)
            with pytest.raises(ValueError):
                extract(tmp_path, *args)
        assert not (tmp_path / "fresh").exists()


def test_source_and_destination_symlinks_are_refused(tmp_path, sources):
    original = put(tmp_path, "outside.py", "outside = True\n")
    link = sources["danks_root"] / "cpu_eval/linked.py"
    try:
        link.symlink_to(original)
    except OSError:
        pytest.skip("Creating a filesystem symlink is unavailable on this host")
    with pytest.raises(ValueError, match="Linked payload"):
        package.build(tmp_path / "build", **sources)
    link.unlink()
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    linked_parent = tmp_path / "linked_parent"
    linked_parent.symlink_to(real_parent, target_is_directory=True)
    archive, archive_sha, manifest_sha = make_archive(tmp_path)
    with pytest.raises(ValueError, match="Linked payload"):
        package.extract_payload(archive, linked_parent / "new", archive_sha, manifest_sha)
    assert list(real_parent.iterdir()) == []


def test_local_rlcard_closure_matches_audited_provenance_without_importing_models():
    # Optional local-source check keeps root-only CI independent of the models.
    root = package.PROJECT_ROOT.parent / "rlcard-guandan"
    adapter = package.PROJECT_ROOT.parent / "guandan-arena/evalsuite/danzero_adapter.py"
    if not root.is_dir() or not adapter.is_file():
        pytest.skip("Optional audited external sources are unavailable")
    import ast
    import importlib.util
    tree = ast.parse(adapter.read_text(encoding="utf-8-sig"))
    definition = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_source_files")
    namespace = {"ast": ast, "importlib": importlib, "_ENTRY": "guandan_rlcard.baselines.danzero.danzero_agent"}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "audited-provenance", "exec"), namespace)
    expected = set(namespace["_source_files"](root.resolve()))
    game_files = {p.relative_to(root).as_posix() for p in (root / "guandan_rlcard/game").rglob("*.py")}
    actual = set(package._rlcard_sources(root))
    assert actual == expected | game_files
    # provenance adds the in-place checkpoint to these 22 Python files.
    assert len(actual | {package.DANZERO_CHECKPOINT}) == 23
    assert "guandan_rlcard/__init__.py" in actual and "guandan_rlcard/envs/guandan_env.py" in actual
