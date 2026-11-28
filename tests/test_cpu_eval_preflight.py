"""Preflight gate units plus optional real referee/payload checks.

Unit mocks exercise rejection/reporting, never Linux native acceptance. Set
DANKS_CPU_PREFLIGHT_ROOT to an isolated real payload for the two real checks.
No cloud calls, dependency installation, suite jobs or complete games run here.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
from types import SimpleNamespace

import pytest

from cpu_eval import preflight as p


def snapshot():
    data = dict(seat=0, level="7", hand=[1, 2],
                actions=[dict(action_id=i) for i in (7, 11)], public_state={})
    return dict(name="unit", observation=data, observation_sha256=p.canonical_hash(data),
                ordered_candidate_ids=[7, 11], legal_action_ids=[7, 11], retrieval_scores=[0.0, 0.2],
                state=[0.1, 0.2], candidates=[[0.1], [0.2], [0.0]], history=[[0.0, 1.0]],
                mask=[1.0, 1.0, 0.0], logits=[0.7, 0.2, -1e9], value=0.5, slot=0, selected=7)


@pytest.fixture
def unit_config(tmp_path, monkeypatch):
    config = dict(sources={}, weights={}, max_partitions=8)
    pins = {}
    for name in ("danks", "arena", "rlcard", "fabledan"):
        base = tmp_path/name
        base.mkdir()
        (base/"source.py").write_text("# unchanged\n", encoding="utf-8")
        config["sources"][name] = str(base)
    native = Path(config["sources"]["danks"])/"DanKS/retrieval/native_cpp"
    native.mkdir(parents=True)
    (native/"setup.py").write_text("# unit test only\n", encoding="utf-8")
    for name in ("danks", "fabledan", "danzero"):
        path = tmp_path/f"{name}.weight"
        path.write_bytes(f"unit weight {name}".encode())
        pins[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        config["weights"][name] = dict(path=str(path), sha256=pins[name])
    monkeypatch.setattr(p, "WEIGHT_HASHES", pins)
    monkeypatch.setattr(p, "resolve_config", lambda root: config)
    return config


def probes(monkeypatch, config, mutate=None):
    calls = []

    def fake(root, output, backend, fixtures):
        calls.append(backend)
        rows = [snapshot()]
        if backend == "native" and mutate:
            mutate(rows[0])
        return dict(schema=p.SCHEMA, passed=True, backend=backend, snapshots=rows,
                    pid=101 if backend == "python" else 102, fixtures_sha256="unit-fixtures",
                    coverage=sorted(p.REQUIRED_COVERAGE), weights=p._weights(config))

    monkeypatch.setattr(p, "_probe", fake)
    return calls


def test_compare_identical_and_tolerated_rounding():
    left, right = snapshot(), snapshot()
    right["retrieval_scores"][0] = 0.9e-8
    right["state"][0] += 1e-8
    right["logits"][0] += 1e-7
    result = p.compare_snapshots([left], [right])
    assert result["passed"]
    assert result["metrics"]["unit.retrieval_scores"]["max_abs_difference"] == 0.9e-8
    assert set(result["metrics"]) == {f"unit.{key}" for key in p.TOLERANCES}


@pytest.mark.parametrize("field", list(p.TOLERANCES))
def test_compare_rejects_actual_numeric_differences(field):
    right = snapshot()
    if field == "value":
        right[field] += 0.1
    elif isinstance(right[field][0], list):
        right[field][0][0] += 0.1
    else:
        right[field][0] += 0.1
    result = p.compare_snapshots([snapshot()], [right])
    assert not result["passed"]
    assert result["differences"]


def test_candidate_order_must_match_even_when_selected_action_matches():
    right = snapshot()
    right.update(ordered_candidate_ids=[11, 7], slot=1, selected=7,
                 logits=[0.2, 0.7, -1e9], retrieval_scores=[0.2, 0.0])
    result = p.compare_snapshots([snapshot()], [right])
    assert not result["passed"]
    assert "unit.ordered_candidate_ids: exact mismatch" in result["differences"]


def test_selected_action_must_be_identical():
    right = snapshot()
    right.update(logits=[0.2, 0.7, -1e9], slot=1, selected=11)
    result = p.compare_snapshots([snapshot()], [right])
    assert not result["passed"]
    assert "unit.selected: exact mismatch" in result["differences"]


@pytest.mark.parametrize("mutation", [
    lambda r: r.update(selected=11),
    lambda r: r.update(slot=True),
    lambda r: r.update(ordered_candidate_ids=[7, 7]),
    lambda r: r.update(retrieval_scores=[0.0]),
    lambda r: r.update(observation_sha256="changed"),
    lambda r: r.update(mask=[1.0, 0.0, 0.0]),
    lambda r: r.update(value=float("nan")),
    lambda r: r.update(logits=[float("inf"), 0.2, -1e9]),
    lambda r: r.update(history=[[True]]),
    lambda r: r.pop("state"),
])
def test_invalid_or_nonfinite_evidence_is_not_parity(mutation):
    right = snapshot()
    mutation(right)
    assert not p.compare_snapshots([snapshot()], [right])["passed"]


def test_empty_or_differently_shaped_evidence_fails():
    assert not p.compare_snapshots([], [snapshot()])["passed"]
    assert not p.compare_snapshots([snapshot()], [snapshot(), snapshot()])["passed"]
    right = snapshot()
    right["history"][0].append(0.0)
    assert not p.compare_snapshots([snapshot()], [right])["passed"]


def test_windows_optional_is_explicit_python_not_native(tmp_path, monkeypatch, unit_config):
    monkeypatch.setattr(p.platform, "system", lambda: "Windows")
    calls = probes(monkeypatch, unit_config)
    monkeypatch.setattr(p, "_process", lambda *a, **k: pytest.fail("Windows must not compile"))
    output = tmp_path/"output"
    result = p.run_preflight(tmp_path, output, build_native=True, require_native=False)
    assert result["passed"] and result["backend"] == "python"
    assert result["native_available"] is False and result["native_passed"] is False
    assert result["build"]["status"] == "unavailable"
    assert result["parity"]["status"] == "unavailable"
    assert result["source_files_unchanged"]
    assert p.load_json(output/"preflight.json") == result
    assert calls == ["python"]


def test_windows_required_rejects_without_inference(tmp_path, monkeypatch, unit_config):
    monkeypatch.setattr(p.platform, "system", lambda: "Windows")
    calls = probes(monkeypatch, unit_config)
    result = p.run_preflight(tmp_path, tmp_path/"output")
    assert not result["passed"] and result["backend"] == "unavailable"
    assert "unavailable on Windows" in result["error"] and not calls


def test_linux_build_command_and_gate_are_mocked_units(tmp_path, monkeypatch, unit_config):
    monkeypatch.setattr(p.platform, "system", lambda: "Linux")
    commands = []

    def process(command, cwd, output, timeout):
        commands.append((command, cwd, timeout))
        return dict(command=command, cwd=str(cwd), returncode=0, stdout="unit-build", stderr="")

    monkeypatch.setattr(p, "_process", process)
    calls = probes(monkeypatch, unit_config)
    result = p.run_preflight(tmp_path, tmp_path/"output")
    assert result["passed"] and result["native_passed"]
    assert calls == ["python", "native"]
    command, cwd, timeout = commands[0]
    assert command == [sys.executable, "setup.py", "build_ext", "--inplace"]
    assert cwd == Path(unit_config["sources"]["danks"])/"DanKS/retrieval/native_cpp"
    assert timeout == 600
    assert result["build"]["stdout"] == "unit-build"
    assert p.load_json(tmp_path/"output/parity.json")["passed"]


def test_build_dependency_failure_is_recorded_and_fatal(tmp_path, monkeypatch, unit_config):
    monkeypatch.setattr(p.platform, "system", lambda: "Linux")
    monkeypatch.setattr(p, "_process", lambda *a, **k: dict(returncode=1, stdout="compiler output",
                                                          stderr="ModuleNotFoundError: pybind11"))
    calls = probes(monkeypatch, unit_config)
    result = p.run_preflight(tmp_path, tmp_path/"output")
    assert not result["passed"] and not calls
    assert result["build"]["returncode"] == 1
    assert "pybind11" in result["build"]["stderr"]
    assert result["native_passed"] is False


def test_native_mismatch_is_fatal_even_if_native_optional(tmp_path, monkeypatch, unit_config):
    monkeypatch.setattr(p.platform, "system", lambda: "Linux")
    probes(monkeypatch, unit_config, mutate=lambda row: row.update(value=0.9))
    result = p.run_preflight(tmp_path, tmp_path/"output", build_native=False, require_native=False)
    assert not result["passed"] and result["backend"] == "unavailable"
    assert not result["native_passed"] and result["native_available"]
    assert "unit.value" in result["error"]
    assert not p.load_json(tmp_path/"output/parity.json")["passed"]


def test_changed_sources_are_rejected(tmp_path, monkeypatch, unit_config):
    monkeypatch.setattr(p.platform, "system", lambda: "Windows")
    original = probes(monkeypatch, unit_config)

    def change(root, output, backend, fixtures):
        (Path(unit_config["sources"]["danks"])/"source.py").write_text("changed", encoding="utf-8")
        return dict(snapshots=[snapshot()], coverage=[], fixtures_sha256="unit", weights=p._weights(unit_config))

    monkeypatch.setattr(p, "_probe", change)
    result = p.run_preflight(tmp_path, tmp_path/"output", require_native=False)
    assert not result["passed"] and not result["source_files_unchanged"]
    assert "changed during preflight" in result["error"] and not original


@pytest.mark.parametrize("name", ["danks", "fabledan", "danzero"])
def test_every_checkpoint_hash_is_verified(name, tmp_path, unit_config):
    Path(unit_config["weights"][name]["path"]).write_bytes(b"tampered")
    result = p.run_preflight(tmp_path, tmp_path/"output", require_native=False)
    assert not result["passed"]
    assert "identity mismatch" in result["error"]


def test_subprocess_logs_environment_and_nonzero_code(tmp_path, monkeypatch):
    def run(command, **kwargs):
        assert kwargs["env"]["PYTHONHASHSEED"] == "0"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        assert kwargs["capture_output"] and not kwargs["check"]
        return subprocess.CompletedProcess(command, 7, "out\n", "err\n")

    monkeypatch.setattr(p.subprocess, "run", run)
    result = p._process(["unit"], tmp_path, tmp_path/"process", 5)
    assert result["returncode"] == 7
    assert (tmp_path/"process.stdout.log").read_text() == "out\n"
    assert p.load_json(tmp_path/"process.process.json")["stderr"] == "err\n"


def test_timeout_preserves_partial_build_output(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(["unit"], 5, output=b"partial", stderr=b"timeout")

    monkeypatch.setattr(p.subprocess, "run", timeout)
    result = p._process(["unit"], tmp_path, tmp_path/"process", 5)
    assert result["returncode"] is None and result["stdout"] == "partial"
    assert "Timeout after 5s" == result["error"]


def test_failed_child_cannot_reuse_stale_passed_snapshot(tmp_path, monkeypatch):
    target = tmp_path/"python_backend.json"
    p.save_json(target, dict(passed=True))
    monkeypatch.setattr(p, "_process", lambda *a, **k: dict(returncode=1, stderr="missing torch"))
    with pytest.raises(RuntimeError, match="missing torch"):
        p._probe(tmp_path, tmp_path, "python", tmp_path/"fixtures.json")
    assert not target.exists()


def test_native_audit_keeps_errors_even_when_caller_swallows_them():
    def fail():
        raise ValueError("native failure")

    audit = p._AuditedExtension(SimpleNamespace(success=lambda: 7, fail=fail))
    assert audit.success() == 7
    with pytest.raises(ValueError):
        audit.fail()
    assert audit.calls == {"success": 1, "fail": 1}
    assert audit.errors == ["fail: ValueError: native failure"]


def test_cli_flags_and_failure_exit(monkeypatch, tmp_path, capsys):
    def run(root, output, build, require):
        assert build is True and require is True
        return dict(passed=False, backend="unavailable", native_available=False,
                    native_passed=False, error="unit failure")

    monkeypatch.setattr(p, "run_preflight", run)
    assert p.main(["--root", str(tmp_path), "--output", str(tmp_path/"out"),
                   "--build-native", "--require-native"]) == 1
    assert "unit failure" in capsys.readouterr().err


@pytest.fixture(scope="module")
def real_payload():
    configured = os.environ.get("DANKS_CPU_PREFLIGHT_ROOT")
    if not configured:
        pytest.skip("Set DANKS_CPU_PREFLIGHT_ROOT for real isolated payload/referee checks")
    root = Path(configured).resolve(strict=True)
    config = p.resolve_config(root)
    p.configure_imports(root, config)
    return root, config


def test_real_default_fixtures_replay_and_duplicate_codes(real_payload):
    from guandan_arena.protocol import card_code
    fixtures = p._default_fixtures()
    expected = {
        "following_four_jokers": Counter(["SB", "SB", "HR", "HR"]),
        "wildcard": Counter(["H7", "H7", "S9", "C9", "S3"]),
        "ace_low": Counter(["SA", "S2", "C3", "D4", "S5"]),
        "ace_high_wild": Counter(["ST", "CJ", "DQ", "SK", "SA", "H7"]),
    }
    coverage = set()
    for fixture in fixtures:
        obs = p._observe_fixture(fixture)
        data = p._observation_data(obs)
        fixture["observation"] = copy.deepcopy(data)
        assert p._observation_data(p._observe_fixture(fixture)) == data
        coverage.update(p._coverage(data))
        assert len(set(obs.hand)) == len(obs.hand)
        if fixture["name"] in expected:
            assert Counter(card_code(card) for card in obs.hand) == expected[fixture["name"]]
            assert len(fixture["prefix"]) < 120
        if fixture["name"] == "following_four_jokers":
            assert any(a.combo_type == "PASS" for a in obs.actions)
            assert obs.public_state["greaterPos"] != obs.seat
    assert len(fixtures) == 5 and p.REQUIRED_COVERAGE <= coverage
    # Reject fabricated observation data even when the action prefix is legal.
    fixtures[1]["observation"]["hand"] = []
    with pytest.raises(ValueError, match="no longer replays"):
        p._observe_fixture(fixtures[1])


def test_real_windows_payload_python_probe(real_payload, tmp_path):
    if platform.system() != "Windows":
        pytest.skip("Windows Python fallback check; Linux native acceptance runs in Kaggle")
    root, _ = real_payload
    result = p.run_preflight(root, tmp_path/"real", build_native=False, require_native=False)
    assert result["passed"], result.get("error")
    assert result["backend"] == "python" and result["native_passed"] is False
    assert result["native_available"] is False and result["source_files_unchanged"]
    evidence = p.load_json(tmp_path/"real/python_backend.json")
    assert len(evidence["snapshots"]) == 5
    assert evidence["pid"] != os.getpid()
    assert all(not item["enabled"] for item in evidence["extensions"].values())
    assert set(evidence["coverage"]) >= p.REQUIRED_COVERAGE
    assert evidence["runtime"]["numeric_threads"] == evidence["runtime"]["interop_threads"] == 1
    assert evidence["runtime"]["hash_seed"] == "0"
    assert set(evidence["weights"]) == {"danks", "fabledan", "danzero"}
    for row in evidence["snapshots"]:
        p._validate_snapshot(row)
        assert row["state"] and row["candidates"] and row["history"] and row["logits"]
        assert row["ordered_candidate_ids"][row["slot"]] == row["selected"]
