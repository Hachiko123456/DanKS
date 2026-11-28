"""Worker contracts, real-rule replay negatives and optional native-Q parity.

No model-vs-model evaluation is started here. Optional replay uses detached
copies of the previous read-only evidence; Q parity uses a single observation.
"""
from __future__ import annotations

import copy
from dataclasses import replace
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from cpu_eval import common, worker


ROOT = Path(__file__).resolve().parents[1]
IDENTITY = common.canonical_hash({"test": "cpu-worker-independent-replay-v1"})


@pytest.fixture
def state(monkeypatch):
    """Keep unit tests independent of another test's process initialization."""
    for name, value in (("_CONFIG", {"max_steps": 1000}), ("_BACKEND", "python"),
                        ("_RUN_IDENTITY", IDENTITY), ("_AGENTS", {}), ("_DANZERO_NETWORK", None)):
        monkeypatch.setattr(worker, name, value)


@pytest.fixture
def config(tmp_path):
    weights = {}
    for name in ("danks", "fabledan", "danzero"):
        path = tmp_path / f"{name}.weight"
        path.write_bytes(f"configuration validation only: {name}".encode())
        weights[name] = dict(path=str(path), sha256=common.sha256_file(path))
    return dict(sources={}, weights=weights, max_steps=1000, max_partitions=8)


def test_initialize_configures_backend_before_any_agent_and_detaches_config(config, tmp_path, monkeypatch, state):
    events = []
    monkeypatch.setattr(common, "configure_cpu", lambda: events.append("cpu"))
    monkeypatch.setattr(common, "configure_imports", lambda root, cfg: events.append("imports"))
    monkeypatch.setattr(worker, "_configure_backend", lambda backend: events.append(backend))
    monkeypatch.setattr(worker, "_agent", lambda *args: pytest.fail("Initialization must not construct rankers"))
    worker.initialize(tmp_path, config, "python", IDENTITY)
    assert events == ["cpu", "imports", "python"]
    assert worker._AGENTS == {} and worker._RUN_IDENTITY == IDENTITY
    config["max_partitions"] = 999
    assert worker._CONFIG["max_partitions"] == 8


@pytest.mark.parametrize("kind", ["run_identity", "backend", "max_steps", "max_partitions", "weight"])
def test_bad_initialization_is_rejected_before_model_import(kind, config, tmp_path, monkeypatch, state):
    monkeypatch.setattr(common, "configure_cpu", lambda: pytest.fail("Invalid config reached model imports"))
    identity, backend = IDENTITY, "python"
    if kind == "run_identity":
        identity = "not-a-digest"
    elif kind == "backend":
        backend = "auto"
    elif kind == "weight":
        config["weights"]["danzero"]["sha256"] = "0" * 64
    else:
        config[kind] = 0
    with pytest.raises(ValueError):
        worker.initialize(tmp_path, config, backend, identity)
    assert worker._CONFIG is None


def test_python_backend_disables_both_real_field_names(monkeypatch):
    cover = SimpleNamespace(danks_cover=object())
    actor = SimpleNamespace(danks_actor_core=object())
    cover.available = lambda: cover.danks_cover is not None
    actor.available = lambda: actor.danks_actor_core is not None
    modules = {"DanKS.retrieval.native_cover": cover, "DanKS.retrieval.native_actor_core": actor}
    monkeypatch.setattr(worker.importlib, "import_module", lambda name: modules[name])
    worker._configure_backend("python")
    assert cover.danks_cover is None and actor.danks_actor_core is None
    assert not cover.available() and not actor.available()


def test_native_backend_never_silently_falls_back(monkeypatch):
    cover = SimpleNamespace(danks_cover=object(), available=lambda: True)
    actor = SimpleNamespace(danks_actor_core=object(), available=lambda: False)
    modules = {"DanKS.retrieval.native_cover": cover, "DanKS.retrieval.native_actor_core": actor}
    monkeypatch.setattr(worker.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setenv("DANKS_DISABLE_NATIVE_ACTOR_CORE", "1")
    with pytest.raises(RuntimeError, match="both DanKS CPU kernels"):
        worker._configure_backend("native")


def _danks_evidence(seat):
    counts = [4, 11, 19, 7]
    obs = SimpleNamespace(seat=seat, hand=(1,), actions=[SimpleNamespace(action_id=11), SimpleNamespace(action_id=17)],
                          public_state={"num_cards_left": counts, "trace": [[0, "public event"]]})
    row = dict(model="danks", action_id=17, diagnostics=dict(
        action_id=17, candidate_action_ids=[11, 17], candidate_count=2, legal_action_count=2,
        logits=[0.2, 0.8], slot=1, value=0.5, rank_sec=0.01, infer_sec=0.01,
        public_counts=counts[seat:] + counts[:seat], history_count=1,
    ))
    return row, obs


@pytest.mark.parametrize("seat", [0, 1, 2, 3])
def test_danks_counts_are_relative_to_every_observed_seat(seat):
    row, obs = _danks_evidence(seat)
    worker._check_diagnostics(row, obs)
    if seat:
        row["diagnostics"]["public_counts"] = list(obs.public_state["num_cards_left"])
        with pytest.raises(ValueError, match="DanKS candidate/logit evidence"):
            worker._check_diagnostics(row, obs)


@pytest.mark.parametrize("fault", ["nonmaximum", "illegal_candidate", "nonfinite", "negative_time"])
def test_danks_diagnostics_reject_invalid_evidence(fault):
    row, obs = _danks_evidence(2)
    diag = row["diagnostics"]
    if fault == "nonmaximum":
        diag["logits"] = [1.0, 0.1]
    elif fault == "illegal_candidate":
        diag["candidate_action_ids"][0] = 999
    elif fault == "nonfinite":
        diag["value"] = float("nan")
    else:
        diag["infer_sec"] = -0.1
    with pytest.raises(ValueError):
        worker._check_diagnostics(row, obs)


def test_danzero_q_evidence_requires_actual_forward_and_preserves_native_ties():
    obs = SimpleNamespace(hand=(1,), actions=[SimpleNamespace(action_id=11), SimpleNamespace(action_id=17)])
    row = dict(model="danzero", action_id=17, diagnostics=dict(
        action_id=17, legal_count=2, inference_version="native", q_calls=1,
        q_forward_calls=1, q_values=[0.5, 0.5], native_index=1,
    ))
    # The upstream uses NumPy argsort, which need not choose the first tied row.
    worker._check_diagnostics(row, obs)
    for key in ("q_calls", "q_forward_calls"):
        broken = copy.deepcopy(row)
        broken["diagnostics"][key] = 0
        with pytest.raises(ValueError, match="native Q evidence"):
            worker._check_diagnostics(broken, obs)


def test_danzero_single_candidate_and_finished_seat_never_claim_q():
    obs = SimpleNamespace(hand=(1,), actions=[SimpleNamespace(action_id=37)])
    row = dict(model="danzero", action_id=37, diagnostics=dict(
        action_id=37, legal_count=1, inference_version="native", q_calls=0,
        q_forward_calls=0, q_values=[], native_index=None,
    ))
    worker._check_diagnostics(row, obs)
    row["diagnostics"]["q_calls"] = 1
    with pytest.raises(ValueError, match="single-candidate"):
        worker._check_diagnostics(row, obs)
    finished = SimpleNamespace(hand=(), actions=())
    worker._check_diagnostics(dict(action_id=None), finished)
    with pytest.raises(ValueError, match="Finished seat"):
        worker._check_diagnostics(dict(action_id=0), finished)


@pytest.fixture
def sources(monkeypatch):
    """Optional dependencies are explicit skips in repository-only CI."""
    paths = {
        "danks": ROOT / "versions/v3",
        "arena": Path(os.environ.get("DANKS_CPU_ARENA_SOURCE", ROOT.parent / "guandan-arena")),
        "rlcard": Path(os.environ.get("DANKS_CPU_RLCARD_SOURCE", ROOT.parent / "rlcard-guandan")),
        "fabledan": Path(os.environ.get("DANKS_CPU_FABLEDAN_SOURCE", ROOT.parent / "FableDan")),
    }
    for name, relative in (("arena", "src/guandan_arena/engine.py"),
                           ("rlcard", "guandan_rlcard/game/game.py")):
        if not (paths[name] / relative).is_file():
            pytest.skip(f"Optional worker {name} source unavailable: {paths[name]}")
    for dependency in ("numpy", "torch"):
        if importlib.util.find_spec(dependency) is None:
            pytest.skip(f"Optional worker dependency unavailable: {dependency}")
    monkeypatch.setattr(__import__("sys"), "dont_write_bytecode", True)
    for path in (paths["danks"], paths["arena"], paths["arena"] / "src", paths["rlcard"], paths["fabledan"], ROOT / "examples"):
        monkeypatch.syspath_prepend(str(path))
    import DanKS
    if DanKS.GENERATION != "v3":
        pytest.skip("Optional worker model tests need a fresh process with DanKS V3")
    return {name: str(path.resolve()) for name, path in paths.items()}


@pytest.fixture
def prior_pair(sources, state, tmp_path):
    """Upgrade a detached copy of real historical inference, never its files."""
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import Case, stable_seed
    original = ROOT / "runs/danks_v011_vs_fabledan_40_20261119/games"
    inputs = [original / f"{leg:04d}.json" for leg in (0, 1)]
    if not all(path.is_file() for path in inputs):
        pytest.skip("Optional historical two-leg evidence unavailable; no long matches in worker tests")
    original_hashes = [common.sha256_file(path) for path in inputs]
    old = [common.load_json(path) for path in inputs]
    assert old[0]["case"] == old[1]["case"]
    job = dict(job_id="danks_vs_fabledan-s00-c0000", comparison=["danks", "fabledan"],
               case=old[0]["case"], seed=20261119, seed_index=0)
    games, files = [], {}
    for leg, previous in enumerate(old):
        game = dict(previous, **job)
        game.update(game_id=f"{job['job_id']}-leg{leg}", pair_id=job["case"]["pair_id"],
                    leg=leg, teams={"danks": leg, "fabledan": 1 - leg},
                    decision_seed=stable_seed("cpu-pair-decision-v1", job["seed"], game["pair_id"], leg),
                    run_identity=IDENTITY, backend="python", max_steps=1000)
        engine = SingleDealEngine(Case.from_dict(job["case"]), max_steps=1000)
        for row in game["decisions"]:
            obs = engine.observe()
            row["observation_sha256"], row["observation"] = worker.observation_hash(obs), worker._summary(obs)
            if obs.hand and row["model"] == "fabledan":
                # Old Fable records did not persist their inference version.
                row["diagnostics"] = dict(action_id=row["action_id"], legal_count=len(obs.actions),
                                          inference_version="fabledan-native-numpy-v1")
            engine.step(row["action_id"])
        assert engine.is_over() and worker._plain(engine.result()) == game["result"]
        relative = f"games/{game['game_id']}.json"
        common.save_json(tmp_path / relative, game)
        files[relative] = common.sha256_file(tmp_path / relative)
        games.append(game)
    receipt = dict(**job, schema="danks_cpu_pair_receipt_v1", games=games, files=files,
                   run_identity=IDENTITY, backend="python", verified=True, seconds=1.0,
                   receipt_path=f"receipts/{job['job_id']}.json")
    common.save_json(tmp_path / receipt["receipt_path"], receipt)
    assert [common.sha256_file(path) for path in inputs] == original_hashes
    return job, receipt, tmp_path


def _update_games(receipt, output):
    """Rehash tampering so semantic negatives cannot pass on hash checks alone."""
    for game in receipt["games"]:
        relative = f"games/{game['game_id']}.json"
        common.save_json(output / relative, game)
        receipt["files"][relative] = common.sha256_file(output / relative)


def test_real_rule_replay_uses_no_agents_and_survives_moving_results(prior_pair, monkeypatch, tmp_path_factory):
    _, receipt, output = prior_pair
    monkeypatch.setattr(worker, "_agent", lambda *args: pytest.fail("Replay called inference"))
    assert worker.verify_pair(receipt, output, IDENTITY) is True
    relocated = tmp_path_factory.mktemp("moved-worker-results") / "results"
    shutil.copytree(output, relocated)
    assert worker.verify_pair(common.load_json(relocated / receipt["receipt_path"]), relocated, IDENTITY) is True
    assert "output_dir" not in receipt
    assert all(not Path(path).is_absolute() for path in receipt["files"])


def test_execute_pair_reuses_verified_receipt_without_inference_or_writes(prior_pair, monkeypatch):
    job, receipt, output = prior_pair
    before = {path: (path.stat().st_mtime_ns, common.sha256_file(path)) for path in output.rglob("*.json")}
    monkeypatch.setattr(worker, "_run_game", lambda *args: pytest.fail("Existing pair was played again"))
    assert worker.execute_pair(job, output) == receipt
    assert {path: (path.stat().st_mtime_ns, common.sha256_file(path)) for path in before} == before


def test_new_receipt_is_published_only_after_both_legs_are_replayed(prior_pair, monkeypatch, tmp_path_factory):
    job, receipt, _ = prior_pair
    output = tmp_path_factory.mktemp("new-worker-results")
    calls = []

    def recorded_game(actual_job, leg):
        assert actual_job == job and not (output / receipt["receipt_path"]).exists()
        calls.append(leg)
        return copy.deepcopy(receipt["games"][leg])

    monkeypatch.setattr(worker, "_run_game", recorded_game)
    saved = worker.execute_pair(job, output)
    assert calls == [0, 1] and saved["verified"] is True
    assert common.load_json(output / saved["receipt_path"]) == saved
    assert worker.verify_pair(saved, output, IDENTITY) is True


@pytest.mark.parametrize("fault", ["missing_leg", "same_leg", "identity", "backend", "missing_file", "file_hash",
                                    "embedded", "observation", "public_summary", "model", "action", "score", "incomplete", "nan_time"])
def test_real_replay_rejects_damaged_or_rehashed_evidence(prior_pair, fault):
    _, receipt, output = prior_pair
    if fault == "missing_leg":
        receipt["games"].pop()
    elif fault == "same_leg":
        receipt["games"][1]["leg"] = 0
    elif fault == "identity":
        receipt["run_identity"] = "0" * 64
    elif fault == "backend":
        receipt["games"][0]["backend"] = "native"
    elif fault == "missing_file":
        (output / next(iter(receipt["files"]))).unlink()
    elif fault == "file_hash":
        receipt["files"][next(iter(receipt["files"]))] = "0" * 64
    elif fault == "embedded":
        receipt["games"][0]["seconds"] += 1.0
    else:
        game = receipt["games"][0]
        row = next(r for r in game["decisions"] if r["action_id"] is not None)
        if fault == "observation":
            row["observation_sha256"] = "0" * 64
        elif fault == "public_summary":
            row["observation"]["public_counts"][0] -= 1
        elif fault == "model":
            row["model"] = "danzero"
        elif fault == "action":
            row["action_id"] = 999999
        elif fault == "score":
            game["result"]["team_scores"] = [3, 3]
        elif fault == "incomplete":
            game["decisions"].pop()
        else:
            # JSON refuses NaN; keep the file finite and test embedded data.
            receipt["seconds"] = float("nan")
    if fault in {"same_leg", "backend", "observation", "public_summary", "model", "action", "score", "incomplete"}:
        _update_games(receipt, output)
    with pytest.raises((ValueError, FileNotFoundError)):
        worker.verify_pair(receipt, output, IDENTITY)


def test_failed_second_leg_cannot_publish_receipt(prior_pair, monkeypatch, tmp_path_factory):
    job, receipt, _ = prior_pair
    output = tmp_path_factory.mktemp("failed-worker-results")

    def fail_second(actual_job, leg):
        if leg:
            raise RuntimeError("intentional inference failure")
        return copy.deepcopy(receipt["games"][0])

    monkeypatch.setattr(worker, "_run_game", fail_second)
    with pytest.raises(RuntimeError, match="intentional inference failure"):
        worker.execute_pair(job, output)
    assert not (output / receipt["receipt_path"]).exists()
    assert not list((output / "games").glob("*.json"))
    error = common.load_json(output / "errors" / f"{job['job_id']}.json")
    assert error["verified"] is False and "intentional inference failure" in error["error"]


def test_paths_and_foreign_identity_are_rejected(prior_pair):
    _, receipt, output = prior_pair
    with pytest.raises(ValueError, match="run_identity"):
        worker.verify_pair(receipt, output, "0" * 64)
    receipt["job_id"] = "../escape"
    with pytest.raises(ValueError, match="job_id"):
        worker.verify_pair(receipt, output, IDENTITY)


@pytest.fixture
def real_q(sources, state, monkeypatch):
    import torch
    path = Path(sources["rlcard"]) / "guandan_rlcard/baselines/danzero/q_network.ckpt"
    if not path.is_file():
        pytest.skip("Optional released DanZero Q checkpoint unavailable")
    digest = common.sha256_file(path)
    if digest != common.WEIGHT_HASHES["danzero"]:
        pytest.skip("Optional DanZero checkpoint does not match the released audited identity")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    monkeypatch.setattr(worker, "_CONFIG", dict(sources=sources, weights={"danzero": dict(path=str(path), sha256=digest)}, max_steps=1000))
    yield path, digest
    torch.set_num_threads(previous_threads)


def test_shared_q_matches_independent_native_construction_and_resets(real_q, sources, monkeypatch):
    import numpy as np
    import torch
    from evalsuite import danzero_adapter as adapter
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import AgentContext, Case
    checkpoint, digest = real_q
    first, second = worker._agent("danzero", 0), worker._agent("danzero", 2)
    assert isinstance(first, adapter.DanZeroDiagnosticAgent)
    assert first._action.model_q is second._action.model_q
    assert first._native is not second._native
    network = first._action.model_q
    assert not network.training and all(p.device.type == "cpu" and not p.requires_grad for p in network.parameters())
    before = {name: tensor.clone() for name, tensor in network.state_dict().items()}
    # Independently use the released constructor and its original loader,
    # rather than another instance of the diagnostic construction code.
    assert common.sha256_file(checkpoint) == digest == common.WEIGHT_HASHES["danzero"]
    monkeypatch.setenv("GUANDAN_DANZERO_CKPT", str(checkpoint))
    native, _, _ = adapter._source_modules(Path(sources["rlcard"]))
    reference = native.DanzeroAgent(0, np.random.RandomState(42))
    assert reference.action.model_q is not network
    for name, tensor in network.state_dict().items():
        assert torch.equal(tensor, reference.action.model_q.state_dict()[name])
    deck = list(range(108))
    __import__("random").Random(42).shuffle(deck)
    case = Case(0, "7", 0, tuple(tuple(deck[s * 27:(s + 1) * 27]) for s in range(4)), 42)
    obs = SingleDealEngine(case).observe()
    assert len(obs.actions) > 1
    context = AgentContext(0, "danzero", 42, "7", 0, 0)
    first.reset(context)
    reference.reset()
    with torch.inference_mode():
        native_index = reference.received_message(reference.parse(adapter._public_state(obs)))
    expected = obs.actions[native_index].action_id
    selected, seconds, diagnostics = worker._decision(first, "danzero", obs)
    assert selected == expected
    assert diagnostics["q_calls"] == diagnostics["q_forward_calls"] == 1
    assert len(diagnostics["q_values"]) == len(obs.actions)
    assert np.isfinite(diagnostics["q_values"]).all() and seconds >= 0
    for field in ("history_action", "action_seq", "remaining", "other_left_hands", "over"):
        assert getattr(first._native, field) == getattr(reference, field)
    worker._check_diagnostics(dict(model="danzero", action_id=selected, diagnostics=diagnostics), obs)
    first.reset(context)
    assert first._action.calls == 0 and first._action.index is None
    assert first.act(obs) == expected
    assert all(torch.equal(tensor, before[name]) for name, tensor in network.state_dict().items())
    assert all(p.grad is None for p in network.parameters())


def test_real_q_single_candidate_preserves_id_and_cleans_hooks_on_failure(real_q, monkeypatch):
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import AgentContext, Case
    deck = list(range(108))
    __import__("random").Random(17).shuffle(deck)
    case = Case(0, "2", 0, tuple(tuple(deck[s * 27:(s + 1) * 27]) for s in range(4)), 17)
    obs = SingleDealEngine(case).observe()
    agent = worker._agent("danzero", 0)
    context = AgentContext(0, "danzero", 17, "2", 0, 0)
    agent.reset(context)
    candidate = replace(obs.actions[0], action_id=91823)
    selected, _, diag = worker._decision(agent, "danzero", replace(obs, actions=(candidate,)))
    assert selected == 91823 and diag["q_values"] == [] and diag["q_forward_calls"] == diag["q_calls"] == 0
    agent.reset(context)
    hooks_before = len(agent._action.model_q.q._forward_hooks)

    def fail_forward(*args, **kwargs):
        raise RuntimeError("intentional Q failure")

    monkeypatch.setattr(agent._action.model_q.q, "forward", fail_forward)
    with pytest.raises(RuntimeError, match="intentional Q failure"):
        worker._decision(agent, "danzero", obs)
    assert len(agent._action.model_q.q._forward_hooks) == hooks_before
