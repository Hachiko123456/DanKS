"""Phase 1 V3Pro Kaggle CPU evaluation packaging, worker, preflight & report tests."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from cpu_eval import common, package, plan, preflight, report, worker


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _put(root: Path, name: str, value: str | bytes = "") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else value.encode("utf-8"))
    return path


@pytest.fixture
def phase1_sources(tmp_path, monkeypatch):
    project, arena, rlcard, fable = [tmp_path / name for name in ("project", "arena", "rlcard", "fable")]
    for name in ("__init__.py", "common.py", "package.py", "plan.py", "preflight.py", "report.py", "suite.py", "worker.py"):
        _put(project, "cpu_eval/" + name, '"""Application source."""\n')
    _put(project, "examples/danks_arena_adapter.py", '"""Frozen V3 adapter."""\n')
    _put(project, "examples/danks_pro_arena_adapter.py", '"""Phase 1 V3Pro adapter."""\n')
    for name, content in {
        "__init__.py": 'GENERATION = "v3"\n',
        "retrieval/__init__.py": "",
        "retrieval/budget.py": "class RetrievalBudget: pass\n",
        "retrieval/native_cpp/__init__.py": "",
        "retrieval/native_cpp/setup.py": 'print("native build")\n',
        "retrieval/native_cpp/cover.cpp": "// native cover\n",
        "retrieval/native_cpp/actor_core.cpp": "// native actor\n",
        "training/model.py": "",
    }.items():
        _put(project, "versions/v3/DanKS/" + name, content)
    _put(project, "versions/v3/pyproject.toml", '[project]\nname="danks-v3"\n')
    for name, content in {
        "__init__.py": "class ProPolicy: pass\n",
        "policy.py": "",
        "endgame/__init__.py": "",
        "endgame/public_table.py": "",
    }.items():
        _put(project, "versions/v3pro/DanKSPro/" + name, content)
    _put(project, "versions/v3pro/pyproject.toml", '[project]\nname="danks-v3pro"\n')
    for name in ("__init__.py", "engine/__init__.py", "engine/table.py", "engine/moves.py"):
        _put(project, "guandan/" + name, "")
    for root in (project, project / "versions/v3", project / "versions/v3pro", rlcard, fable):
        _put(root, "LICENSE", "Audited source license\n")
    for root in (project, project / "versions/v3", project / "versions/v3pro"):
        _put(root, "NOTICE", "DanKS notice\n")
    for relative in package.ARENA_FILES:
        _put(arena, relative, '"""Arena source."""\n')
    closure = {
        "__init__.py": "from guandan_rlcard.envs.guandan_env import Environment\n",
        "envs/__init__.py": "",
        "envs/guandan_env.py": "from guandan_rlcard.game.game import Game\nclass Environment: pass\n",
        "game/__init__.py": "",
        "game/game.py": "from guandan_rlcard.constants import RANKS\nclass Game: pass\n",
        "constants.py": 'RANKS = "23456789TJQKA"\n',
        "baselines/__init__.py": "from guandan_rlcard.baselines.random_agent import RandomAgent\n",
        "baselines/random_agent.py": "class RandomAgent: pass\n",
        "baselines/danzero/__init__.py": "",
        "baselines/danzero/danzero_agent.py": "from .actor import Action\n",
        "baselines/danzero/actor.py": "class Action: pass\n",
    }
    for relative, content in closure.items():
        _put(rlcard, "guandan_rlcard/" + relative, content)
    for relative in package.FABLE_FILES:
        _put(fable, relative, '"""FableDan source."""\n')

    danks_weight = _put(tmp_path / "weights_drop", "top10_selector_v3_online.pt", b"danks-v011-weight")
    _put(danks_weight.parent / "source", "LICENSE", "Apache-2.0\n")
    _put(danks_weight.parent / "source", "NOTICE", "DanKS-Train weight notice\n")
    fable_weight = _put(fable, "dist/fabledan_weights.npz", b"fabledan-weight")
    danzero_weight = _put(rlcard, package.DANZERO_CHECKPOINT, b"danzero-weight")
    hashes = {
        "danks": _digest(danks_weight.read_bytes()),
        "fabledan": _digest(fable_weight.read_bytes()),
        "danzero": _digest(danzero_weight.read_bytes()),
    }
    monkeypatch.setattr(package, "WEIGHT_HASHES", hashes)
    monkeypatch.setattr(common, "WEIGHT_HASHES", hashes)
    monkeypatch.setattr(package, "PROJECT_ROOT", project)
    template = _put(
        project,
        "kaggle/cpu_evaluation.py",
        'PAYLOAD_SHA256 = "__PAYLOAD_SHA256__"\nMANIFEST_SHA256 = "__MANIFEST_SHA256__"\n',
    )
    return dict(
        danks_root=project,
        arena_root=arena,
        rlcard_root=rlcard,
        fabledan_root=fable,
        danks_checkpoint=danks_weight,
        template=template,
    )


def test_build_phase1_whitelist_manifest_metadata_and_extract(tmp_path, phase1_sources):
    output = tmp_path / "phase1_bundle"
    result = package.build_phase1(output, **phase1_sources)
    assert result["dataset_id"].startswith("hachiko123/danks-phase1-cpu-payload-")
    assert result["kernel_id"].startswith("hachiko123/danks-phase1-cpu-")
    assert result["config"]["schema"] == common.PHASE1_SCHEMA
    assert result["config"]["comparisons"] == [["danks_pro", "fabledan"], ["danks_pro", "danzero"]]
    assert result["config"]["danks_pro"] == package.PHASE1_DANKS_PRO_CONFIG

    archive = output / "dataset/payload.zip"
    with zipfile.ZipFile(archive) as zipped:
        names = set(zipped.namelist())
        assert "application/examples/danks_pro_arena_adapter.py" in names
        assert "upstream/danks/DanKS/retrieval/budget.py" in names
        assert "upstream/v3pro/DanKSPro/endgame/public_table.py" in names
        assert "upstream/guandan/guandan/engine/table.py" in names
        assert "licenses/danks/versions/v3pro/LICENSE" in names
        assert "licenses/danks/versions/v3pro/NOTICE" in names

    metadata = json.loads((output / "dataset/dataset-metadata.json").read_text(encoding="utf-8"))
    kernel = json.loads((output / "kernel/kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata["isPrivate"] is True and metadata["id"] == result["dataset_id"]
    assert kernel["is_private"] is True and kernel["enable_gpu"] is False and kernel["enable_tpu"] is False
    assert kernel["enable_internet"] is True and kernel["dataset_sources"] == [result["dataset_id"]]

    unpacked = package.extract_payload(
        archive, tmp_path / "unpacked", result["payload_sha256"], result["manifest_sha256"]
    )
    resolved = common.resolve_config(unpacked)
    assert resolved["schema"] == common.PHASE1_SCHEMA
    assert set(resolved["sources"]) == {"danks", "v3pro", "guandan", "arena", "rlcard", "fabledan"}
    assert resolved["danks_pro"] == package.PHASE1_DANKS_PRO_CONFIG


def test_build_phase1_rejects_invalid_pro_config_and_missing_packages(tmp_path, phase1_sources):
    with pytest.raises(ValueError, match="retrieval_time_budget_sec"):
        package.build_phase1(tmp_path / "bad_budget", danks_pro_config={"retrieval_time_budget_sec": -1.0}, **phase1_sources)
    assert not (tmp_path / "bad_budget").exists()

    with pytest.raises(ValueError, match="pure_exact_risk_mode"):
        package.build_phase1(tmp_path / "bad_mode", danks_pro_config={"pure_exact_risk_mode": "yolo"}, **phase1_sources)
    assert not (tmp_path / "bad_mode").exists()

    (phase1_sources["danks_root"] / "guandan/__init__.py").unlink()
    with pytest.raises(FileNotFoundError, match="guandan engine"):
        package.build_phase1(tmp_path / "no_guandan", **phase1_sources)


def test_phase1_plan_shares_exact_same_520_deals_as_round_robin():
    base = dict(seeds=list(range(20261119, 20261129)), levels=list("23456789TJQKA"), first_seats=[0, 1, 2, 3])
    rr = plan.build_plan(dict(base, comparisons=[["danks", "fabledan"], ["danks", "danzero"], ["fabledan", "danzero"]]))
    p1 = plan.build_plan(dict(base, comparisons=[["danks_pro", "fabledan"], ["danks_pro", "danzero"]]))
    assert p1["cases"] == rr["cases"]
    assert len(p1["cases"]) == 520 and len(p1["jobs"]) == 1040 and p1["games"] == 2080


def _pro_evidence(seat=0, *, rules_applied=False, endgame_applied=False):
    counts = [4, 11, 19, 7]
    obs = SimpleNamespace(
        seat=seat,
        hand=(1,),
        actions=[SimpleNamespace(action_id=11), SimpleNamespace(action_id=17), SimpleNamespace(action_id=23)],
        public_state={"num_cards_left": counts, "trace": [[0, "event"]]},
    )
    ppo = 11
    rules = 17 if rules_applied else ppo
    final = 23 if endgame_applied else rules
    row = dict(
        model="danks_pro",
        action_id=final,
        diagnostics=dict(
            action_id=final,
            inference_version="danks-v3pro-phase1-v1",
            candidate_action_ids=[11, 17],
            candidate_count=2,
            legal_action_count=3,
            ppo_action=ppo,
            rules_action=rules,
            final_action=final,
            rules_applied=rules_applied,
            rules_kind="equivalent_whole_hand_pair_swap" if rules_applied else None,
            endgame_applied=endgame_applied,
            endgame_reason="pure_exact_verified" if endgame_applied else "above_pure_exact_threshold",
            endgame_status="complete" if endgame_applied else "",
            endgame_worlds=4 if endgame_applied else 0,
            endgame_nodes=25 if endgame_applied else 0,
            degradation_stage=0,
            budget_hit=False,
            safe_gate_status="ok",
            safe_gate_masked_count=0,
            public_counts=counts[seat:] + counts[:seat],
            history_count=1,
            total_sec=0.05,
            act_sec=0.04,
            rank_sec=0.03,
            endgame_sec=0.01,
        ),
    )
    return row, obs


def test_danks_pro_diagnostics_validator_accepts_overrides_and_rejects_faults():
    for rules_applied, endgame_applied in ((False, False), (True, False), (False, True), (True, True)):
        row, obs = _pro_evidence(seat=2, rules_applied=rules_applied, endgame_applied=endgame_applied)
        worker._check_diagnostics(row, obs)

    # rules_applied=False must not allow rules_action != ppo_action
    row, obs = _pro_evidence(seat=1, rules_applied=False, endgame_applied=False)
    row["action_id"] = row["diagnostics"]["action_id"] = row["diagnostics"]["final_action"] = row["diagnostics"]["rules_action"] = 17
    with pytest.raises(ValueError, match="DanKSPro"):
        worker._check_diagnostics(row, obs)

    # endgame_applied=False must not allow final_action != rules_action
    row, obs = _pro_evidence(seat=1, rules_applied=False, endgame_applied=False)
    row["action_id"] = row["diagnostics"]["action_id"] = row["diagnostics"]["final_action"] = 23
    with pytest.raises(ValueError, match="DanKSPro"):
        worker._check_diagnostics(row, obs)

    # ppo_action outside candidate_action_ids must be rejected
    row, obs = _pro_evidence(seat=1)
    row["diagnostics"]["ppo_action"] = 23
    row["diagnostics"]["rules_action"] = 23
    row["diagnostics"]["final_action"] = 23
    row["diagnostics"]["action_id"] = 23
    row["action_id"] = 23
    with pytest.raises(ValueError, match="DanKSPro"):
        worker._check_diagnostics(row, obs)

    # wrong relative public_counts must be rejected
    row, obs = _pro_evidence(seat=2)
    row["diagnostics"]["public_counts"] = list(obs.public_state["num_cards_left"])
    with pytest.raises(ValueError, match="DanKSPro"):
        worker._check_diagnostics(row, obs)

    # invalid degradation stage or negative duration rejected
    row, obs = _pro_evidence(seat=0)
    row["diagnostics"]["degradation_stage"] = 3
    with pytest.raises(ValueError, match="DanKSPro"):
        worker._check_diagnostics(row, obs)

    row, obs = _pro_evidence(seat=0)
    row["diagnostics"]["endgame_sec"] = -0.01
    with pytest.raises(ValueError, match="endgame seconds"):
        worker._check_diagnostics(row, obs)


def test_report_telemetry_summarizes_latency_and_phase1_components(tmp_path):
    cfg = dict(seeds=[20261119], levels=["2"], first_seats=[0], comparisons=[["danks_pro", "fabledan"]])
    p = plan.build_plan(cfg)
    job = p["jobs"][0]
    receipt = {
        **job,
        "verified": True,
        "games": [
            dict(
                leg=0,
                result=dict(winner_team=0, team_scores=[3, -3], steps=4),
                decisions=[
                    dict(model="danks_pro", action_id=1, seconds=0.4, diagnostics=dict(
                        budget_hit=False, degradation_stage=0, safe_gate_masked_count=1, rules_applied=True,
                        endgame_applied=False, endgame_reason="above_pure_exact_threshold", endgame_status="",
                    )),
                    dict(model="danks_pro", action_id=2, seconds=1.2, diagnostics=dict(
                        budget_hit=True, degradation_stage=1, safe_gate_masked_count=0, rules_applied=False,
                        endgame_applied=True, endgame_reason="pure_exact_verified", endgame_status="complete",
                    )),
                    dict(model="fabledan", action_id=3, seconds=0.01, diagnostics={}),
                    dict(model="danks_pro", action_id=None, seconds=0.0),
                ],
            ),
            dict(
                leg=1,
                result=dict(winner_team=1, team_scores=[-2, 2], steps=2),
                decisions=[
                    dict(model="danks_pro", action_id=4, seconds=2.1, diagnostics=dict(
                        budget_hit=True, degradation_stage=2, safe_gate_masked_count=0, rules_applied=False,
                        endgame_applied=False, endgame_reason="time_budget_exceeded", endgame_status="time_budget_exceeded",
                    )),
                    dict(model="fabledan", action_id=5, seconds=0.02, diagnostics={}),
                ],
            ),
        ],
    }
    summary = report.write_reports(tmp_path, [receipt], p)
    row = summary["comparisons"]["danks_pro_vs_fabledan"]
    assert row["wins_a"] == 2 and row["levels_a"] == 5
    t = row["telemetry"]["danks_pro"]
    assert t["decisions"] == 3 and t["gt2_sec"] == 1 and t["max_sec"] == 2.1
    assert t["budget_hits"] == 2 and t["stage1_count"] == 1 and t["stage2_count"] == 1
    assert t["safe_gate_masked_steps"] == 1 and t["rules_overrides"] == 1
    assert t["endgame_attempts"] == 2 and t["endgame_completes"] == 1
    assert t["endgame_overrides"] == 1 and t["endgame_timeouts"] == 1 and t["endgame_errors"] == 0
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "danks_pro_vs_fabledan" in md and "延迟与组件触发统计" in md


def test_preflight_phase1_linux_mock_enforces_pro_native_calls(tmp_path, monkeypatch):
    config = dict(schema=common.PHASE1_SCHEMA, sources={}, weights={}, max_partitions=8,
                  danks_pro=dict(package.PHASE1_DANKS_PRO_CONFIG))
    pins = {}
    for name in ("danks", "v3pro", "guandan", "arena", "rlcard", "fabledan"):
        base = tmp_path / name
        base.mkdir()
        (base / "source.py").write_text("# unchanged\n", encoding="utf-8")
        config["sources"][name] = str(base)
    native = Path(config["sources"]["danks"]) / "DanKS/retrieval/native_cpp"
    native.mkdir(parents=True)
    (native / "setup.py").write_text("# unit\n", encoding="utf-8")
    for name in ("danks", "fabledan", "danzero"):
        path = tmp_path / f"{name}.weight"
        path.write_bytes(f"w-{name}".encode())
        pins[name] = _digest(path.read_bytes())
        config["weights"][name] = dict(path=str(path), sha256=pins[name])

    monkeypatch.setattr(preflight, "WEIGHT_HASHES", pins)
    monkeypatch.setattr(preflight, "resolve_config", lambda root: config)
    monkeypatch.setattr(preflight.platform, "system", lambda: "Linux")
    monkeypatch.setattr(preflight, "_process", lambda cmd, cwd, out, timeout: dict(
        command=cmd, cwd=str(cwd), returncode=0, stdout="ok", stderr=""
    ))

    snap_data = dict(seat=0, level="7", hand=[1, 2], actions=[dict(action_id=7), dict(action_id=11)], public_state={})
    snap = dict(
        name="unit", observation=snap_data, observation_sha256=common.canonical_hash(snap_data),
        ordered_candidate_ids=[7, 11], legal_action_ids=[7, 11], retrieval_scores=[0.0, 0.2],
        state=[0.1, 0.2], candidates=[[0.1], [0.2], [0.0]], history=[[0.0, 1.0]],
        mask=[1.0, 1.0, 0.0], logits=[0.7, 0.2, -1e9], value=0.5, slot=0, selected=7,
    )

    def ok_probe(root, output, backend, fixtures):
        return dict(
            schema=preflight.SCHEMA, passed=True, backend=backend, snapshots=[copy.deepcopy(snap)],
            pid=101 if backend == "python" else 102, fixtures_sha256="f",
            coverage=sorted(preflight.REQUIRED_COVERAGE), weights=preflight._weights(config),
            phase1_passed=True, phase1_pro_snapshots=[dict(name="unit", selected=7)],
            phase1_native_calls={"danks_cover": {"top_covers_beam_batch": 1}, "danks_actor_core": {"remove_cards_sorted_batch": 1}} if backend == "native" else {},
            phase1_native_errors={},
        )

    monkeypatch.setattr(preflight, "_probe", ok_probe)
    result = preflight.run_preflight(tmp_path, tmp_path / "out_ok")
    assert result["passed"] and result["native_passed"] and result["phase1_passed"] and result["phase1_native_passed"]

    def missing_cover_probe(root, output, backend, fixtures):
        row = ok_probe(root, output, backend, fixtures)
        if backend == "native":
            row["phase1_native_calls"]["danks_cover"] = {}
        return row

    monkeypatch.setattr(preflight, "_probe", missing_cover_probe)
    bad = preflight.run_preflight(tmp_path, tmp_path / "out_bad")
    assert not bad["passed"] and "Phase 1 native DanKSPro" in bad["error"]
