"""Phase 2 0-GPU formal CPU evaluation (phase2_eval + tribute_eval) tests."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from cpu_eval import common, package, plan, preflight, report, tribute_eval, worker


ROOT = Path(__file__).resolve().parents[1]
V011_CKPT = ROOT / "checkpoints/top10_selector_v3_online.pt"
U150_CKPT = ROOT / "runs/phase2_session1_u195_meta/danks_phase2_train/training/snapshots/u000150/model.pt"


def _digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _put(root: Path, name: str, value: str | bytes = "") -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value if isinstance(value, bytes) else value.encode("utf-8"))
    return path


@pytest.fixture
def phase2_sources(tmp_path, monkeypatch):
    project, arena, rlcard, fable = [tmp_path / name for name in ("project", "arena", "rlcard", "fable")]
    for name in (
        "__init__.py", "common.py", "package.py", "plan.py",
        "preflight.py", "report.py", "suite.py", "tribute_eval.py", "worker.py",
    ):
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
    candidate_weight = _put(tmp_path / "candidate_drop/u000150", "model.pt", b"danks-phase2-u000150-weight")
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
        candidate_checkpoint=candidate_weight,
        template=template,
    )


def test_build_phase2_eval_bundle_metadata_and_resolve(tmp_path, phase2_sources):
    output = tmp_path / "phase2_eval_bundle"
    result = package.build_phase2_eval(output, candidate_label="u000150", **phase2_sources)
    assert result["dataset_id"].startswith("hachiko123/danks-phase2-cpu-eval-payload-")
    assert result["kernel_id"].startswith("hachiko123/danks-phase2-cpu-eval-")
    cfg = result["config"]
    assert cfg["schema"] == common.PHASE2_EVAL_SCHEMA
    assert cfg["comparisons"] == [
        ["danks_p2", "danks_pro"],
        ["danks_p2", "fabledan"],
        ["danks_p2", "danzero"],
    ]
    assert cfg["danks_pro"] == package.PHASE1_DANKS_PRO_CONFIG
    assert cfg["tribute_eval"] == package.PHASE2_TRIBUTE_EVAL_CONFIG
    assert cfg["weights"]["danks_p2"]["label"] == "u000150"
    assert cfg["weights"]["danks_p2"]["sha256"] == _digest(b"danks-phase2-u000150-weight")

    archive = output / "dataset/payload.zip"
    with zipfile.ZipFile(archive) as zipped:
        names = set(zipped.namelist())
        assert "weights/danks_p2_candidate.pt" in names
        assert "application/cpu_eval/tribute_eval.py" in names
        assert "application/examples/danks_pro_arena_adapter.py" in names

    kernel = json.loads((output / "kernel/kernel-metadata.json").read_text(encoding="utf-8"))
    assert kernel["is_private"] is True and kernel["enable_gpu"] is False and kernel["enable_tpu"] is False
    assert kernel["dataset_sources"] == [result["dataset_id"]]

    unpacked = package.extract_payload(
        archive, tmp_path / "unpacked", result["payload_sha256"], result["manifest_sha256"]
    )
    resolved = common.resolve_config(unpacked)
    assert resolved["schema"] == common.PHASE2_EVAL_SCHEMA
    assert set(resolved["weights"]) == {"danks", "danks_p2", "fabledan", "danzero"}

    # Tampering with candidate checkpoint must fail resolve_config
    (unpacked / "weights/danks_p2_candidate.pt").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="danks_p2"):
        common.resolve_config(unpacked)


def test_build_phase2_eval_requires_candidate_checkpoint(tmp_path, phase2_sources):
    args = {k: v for k, v in phase2_sources.items() if k != "candidate_checkpoint"}
    with pytest.raises(ValueError, match="candidate_checkpoint"):
        package.build(tmp_path / "missing_cand", profile="phase2_eval", **args)


def test_phase2_eval_plan_shares_exact_520_deals_and_3120_games():
    base = dict(seeds=list(range(20261119, 20261129)), levels=list("23456789TJQKA"), first_seats=[0, 1, 2, 3])
    rr = plan.build_plan(dict(base, comparisons=[["danks", "fabledan"], ["danks", "danzero"], ["fabledan", "danzero"]]))
    p2 = plan.build_plan(dict(base, comparisons=[["danks_p2", "danks_pro"], ["danks_p2", "fabledan"], ["danks_p2", "danzero"]]))
    assert p2["cases"] == rr["cases"]
    assert len(p2["cases"]) == 520 and len(p2["jobs"]) == 1560 and p2["games"] == 3120


def test_phase2_report_and_diagnostics_handle_both_danks_p2_and_danks_pro(tmp_path):
    counts = [4, 11, 19, 7]
    obs = SimpleNamespace(
        seat=0,
        hand=(1,),
        actions=[SimpleNamespace(action_id=11), SimpleNamespace(action_id=17)],
        public_state={"num_cards_left": counts, "trace": [[0, "event"]]},
    )
    diag = dict(
        action_id=11,
        inference_version="danks-v3pro-phase1-v1",
        candidate_action_ids=[11, 17],
        candidate_count=2,
        legal_action_count=2,
        ppo_action=11,
        rules_action=11,
        final_action=11,
        rules_applied=False,
        endgame_applied=False,
        endgame_reason="above_pure_exact_threshold",
        endgame_status="",
        endgame_worlds=0,
        endgame_nodes=0,
        degradation_stage=0,
        budget_hit=False,
        safe_gate_status="ok",
        safe_gate_masked_count=0,
        public_counts=counts,
        history_count=1,
        total_sec=0.05,
        act_sec=0.04,
        rank_sec=0.03,
        endgame_sec=0.0,
    )
    worker._check_diagnostics(dict(model="danks_p2", action_id=11, diagnostics=diag), obs)

    cfg = dict(seeds=[20261119], levels=["2"], first_seats=[0], comparisons=[["danks_p2", "danks_pro"]])
    p = plan.build_plan(cfg)
    job = p["jobs"][0]
    receipt = {
        **job,
        "verified": True,
        "games": [
            dict(
                leg=0,
                result=dict(winner_team=0, team_scores=[3, -3], steps=2),
                decisions=[
                    dict(model="danks_p2", action_id=11, seconds=0.1, diagnostics=dict(
                        budget_hit=False, degradation_stage=0, safe_gate_masked_count=1, rules_applied=True,
                        endgame_applied=False, endgame_reason="above_pure_exact_threshold", endgame_status="",
                    )),
                    dict(model="danks_pro", action_id=17, seconds=0.2, diagnostics=dict(
                        budget_hit=True, degradation_stage=1, safe_gate_masked_count=0, rules_applied=False,
                        endgame_applied=False, endgame_reason="above_pure_exact_threshold", endgame_status="",
                    )),
                ],
            ),
            dict(
                leg=1,
                result=dict(winner_team=1, team_scores=[-2, 2], steps=2),
                decisions=[
                    dict(model="danks_p2", action_id=11, seconds=0.15, diagnostics=dict(
                        budget_hit=False, degradation_stage=0, safe_gate_masked_count=0, rules_applied=False,
                        endgame_applied=False, endgame_reason="above_pure_exact_threshold", endgame_status="",
                    )),
                    dict(model="danks_pro", action_id=17, seconds=0.25, diagnostics=dict(
                        budget_hit=False, degradation_stage=0, safe_gate_masked_count=0, rules_applied=False,
                        endgame_applied=False, endgame_reason="above_pure_exact_threshold", endgame_status="",
                    )),
                ],
            ),
        ],
    }
    summary = report.write_reports(tmp_path, [receipt], p)
    row = summary["comparisons"]["danks_p2_vs_danks_pro"]
    assert row["wins_a"] == 2 and row["levels_a"] == 5
    assert row["telemetry"]["danks_p2"]["rules_overrides"] == 1
    assert row["telemetry"]["danks_pro"]["budget_hits"] == 1
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "danks_p2_vs_danks_pro" in md and "danks_p2" in md and "danks_pro" in md


def test_preflight_phase2_linux_mock_verifies_candidate_snapshots(tmp_path, monkeypatch):
    config = dict(schema=common.PHASE2_EVAL_SCHEMA, sources={}, weights={}, max_partitions=8,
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
    for name in ("danks", "fabledan", "danzero", "danks_p2"):
        path = tmp_path / f"{name}.weight"
        path.write_bytes(f"w-{name}".encode())
        digest = _digest(path.read_bytes())
        if name != "danks_p2":
            pins[name] = digest
        config["weights"][name] = dict(path=str(path), sha256=digest)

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
            phase1_passed=True,
            phase1_pro_snapshots=[dict(name="unit", model="danks_pro", selected=7)],
            phase2_candidate_snapshots=[dict(name="unit", model="danks_p2", selected=11)],
            phase1_native_calls={"danks_cover": {"top_covers_beam_batch": 1}, "danks_actor_core": {"remove_cards_sorted_batch": 1}} if backend == "native" else {},
            phase1_native_errors={},
        )

    monkeypatch.setattr(preflight, "_probe", ok_probe)
    result = preflight.run_preflight(tmp_path, tmp_path / "out_ok")
    assert result["passed"] and result["native_passed"] and result["phase2_candidate_count"] == 1


@pytest.mark.skipif(not (V011_CKPT.is_file() and U150_CKPT.is_file()), reason="Local v0.1.1 / u000150 checkpoints not present")
def test_real_u150_vs_v011_tribute_eval_smoke(tmp_path):
    """End-to-end deterministic multi-round tribute smoke test with real u000150 & v0.1.1 weights."""
    # Construct minimal extracted-style payload config pointing at real local trees via build_phase2_eval
    arena = ROOT.parent / "guandan-arena"
    rlcard = ROOT.parent / "rlcard-guandan"
    fable = ROOT.parent / "FableDan"
    if not (arena.is_dir() and rlcard.is_dir() and fable.is_dir()):
        pytest.skip("External benchmark sibling repos not present")

    bundle = package.build_phase2_eval(
        tmp_path / "bundle",
        danks_root=ROOT,
        arena_root=arena,
        rlcard_root=rlcard,
        fabledan_root=fable,
        danks_checkpoint=V011_CKPT,
        candidate_checkpoint=U150_CKPT,
        candidate_label="u000150",
        tribute_eval_config={"num_seeds": 1, "rounds_per_segment": 2, "max_hours": 0.2},
    )
    unpacked = package.extract_payload(
        tmp_path / "bundle/dataset/payload.zip",
        tmp_path / "unpacked",
        bundle["payload_sha256"],
        bundle["manifest_sha256"],
    )
    summary = tribute_eval.run_tribute_eval(
        unpacked,
        tmp_path / "tribute_out",
        backend="python",
        workers=1,
        num_seeds=1,
        rounds_per_segment=2,
        max_hours=0.2,
        levels=("7",),
    )
    assert summary["complete"] is True
    assert summary["completed_segments"] == 1
    assert summary["overall"]["rounds"] == 4
    assert summary["any_tribute"]["rounds"] >= 1
    assert (tmp_path / "tribute_out/tribute_eval.json").is_file()
    assert (tmp_path / "tribute_out/tribute_eval.md").is_file()
