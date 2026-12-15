"""DanZero identity, public-input and real CPU Q checks; no model matches run."""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle

import pytest

# The root-only distribution intentionally has neither these local sources nor
# PyTorch. Do not import the optional inference stack before checking it exists.
for dependency in ("numpy", "torch", "guandan_arena", "guandan_rlcard", "evalsuite"):
    if importlib.util.find_spec(dependency) is None:
        pytest.skip(
            f"DanZero duel tests require optional {dependency}; configure the arena/rlcard PYTHONPATH",
            allow_module_level=True,
        )

import numpy as np
import torch
from evalsuite import danzero_adapter
from guandan_arena.engine import SingleDealEngine
from guandan_arena.protocol import AgentContext, Case, card_code


ROOT = Path(__file__).resolve().parents[1]
OLD_RESULTS = ROOT / "runs" / "danks_v011_vs_fabledan_40_20261119"
EXPECTED_DANZERO_SHA = "a6f132e50e205709c0efdb1b550d935c5bfc313b21726b0e70e300b6cd7ea1a3"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module", autouse=True)
def preserve_previous_manifest_and_games():
    """Detect any accidental rewrite of the original immutable match evidence."""
    def snapshot():
        paths = [OLD_RESULTS / "manifest.json"] if (OLD_RESULTS / "manifest.json").is_file() else []
        paths += sorted((OLD_RESULTS / "games").glob("*.json"))
        return {str(p.relative_to(OLD_RESULTS)): _sha(p) for p in paths}

    before = snapshot()
    yield
    assert snapshot() == before, "The DanZero test run changed old FableDan cases or game records"


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def duel():
    path = ROOT / "examples" / "danks_danzero_duel.py"
    if not path.is_file():
        pytest.skip("The separately implemented DanZero duel entry point is not available yet")
    spec = importlib.util.spec_from_file_location("_danks_danzero_duel_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def previous_manifest():
    path = OLD_RESULTS / "manifest.json"
    if not path.is_file():
        pytest.skip("The previous local 40-game manifest is required for exact case comparison")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["pairs"] == 20 and manifest["games"] == 40
    assert manifest["seed"] == 20261119 and len(manifest["cases"]) == 20
    return manifest


@pytest.fixture(scope="module")
def source_config():
    root = Path(importlib.util.find_spec("guandan_rlcard").origin).resolve().parents[1]
    checkpoint = root / "guandan_rlcard" / "baselines" / "danzero" / "q_network.ckpt"
    if not checkpoint.is_file():
        pytest.skip("The released local DanZero NumPy-array checkpoint is unavailable")
    return dict(referee_source=str(root), danzero_checkpoint=str(checkpoint))


@pytest.fixture(scope="module")
def checked_config(source_config):
    # This adapter fixture is independent of the runner under implementation.
    return dict(
        sources={"rlcard": {"path": source_config["referee_source"]}},
        diagnostic_danzero={"path": source_config["danzero_checkpoint"], "sha256": EXPECTED_DANZERO_SHA},
        match={"device": "cpu"},
    )


@pytest.fixture(scope="module")
def raw_weights(source_config):
    raw = Path(source_config["danzero_checkpoint"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == EXPECTED_DANZERO_SHA
    return raw


@pytest.fixture(scope="module")
def first_observation(previous_manifest):
    # Build one real initial observation only; never play a model-vs-model game.
    engine = SingleDealEngine(Case.from_dict(previous_manifest["cases"][0]))
    obs = engine.observe()
    assert obs.seat == 0 and obs.level == "2" and len(obs.hand) == 27
    assert len(obs.actions) == 960
    return obs


@pytest.fixture(scope="module")
def subject(checked_config, raw_weights):
    return danzero_adapter.DanZeroDiagnosticAgent(checked_config, 0)


def _reset(subject):
    subject.reset(AgentContext(0, "danzero", 20261119, "2", 0, 0))


def test_cases_exactly_reuse_previous_twenty_physical_deals(duel, previous_manifest):
    expected = copy.deepcopy(previous_manifest["cases"])
    actual = duel.generate_cases(20, 20261119)
    assert actual == expected
    assert duel.generate_cases(20, 20261119) == actual
    assert len({case["level"] for case in actual}) == 13
    assert {case["first"] for case in actual} == {0, 1, 2, 3}
    for case in actual:
        assert sorted(cid for hand in case["hands"] for cid in hand) == list(range(108))
        assert [len(hand) for hand in case["hands"]] == [27] * 4
    assert previous_manifest["cases"] == expected


def test_danzero_config_binds_actual_checkpoint_identity(duel, source_config):
    original = copy.deepcopy(source_config)
    result = duel.danzero_config(source_config)
    assert duel.DANZERO_SHA == EXPECTED_DANZERO_SHA
    assert result["sources"]["rlcard"]["path"] == original["referee_source"]
    assert result["diagnostic_danzero"] == {
        "path": original["danzero_checkpoint"], "sha256": EXPECTED_DANZERO_SHA,
    }
    assert result["match"]["device"] == "cpu"
    assert "fabledan" not in json.dumps(result).lower()
    assert source_config == original


def test_runner_config_instantiates_the_restricted_agent(duel, source_config):
    actual = danzero_adapter.DanZeroDiagnosticAgent(duel.danzero_config(source_config), 0)
    assert actual.inference_version == "danzero_native_diagnostic_cpu_v1"
    assert not actual._action.model_q.training
    assert all(p.device.type == "cpu" and not p.requires_grad for p in actual._action.model_q.parameters())


def test_summary_names_danzero_and_counts_team_scores_once(duel):
    records = []
    # DanKS: +3, +1, -2, -3. Asymmetric scores expose seat/leg or double-counting bugs.
    for pair, leg, winner, grade in ((0, 0, 0, 3), (0, 1, 1, 1), (1, 0, 1, 2), (1, 1, 0, 3)):
        records.append(dict(
            pair_id=pair, leg=leg, danks_team=leg, case={"level": "2" if pair == 0 else "A"},
            result=dict(winner_team=winner, team_scores=[grade if team == winner else -grade for team in range(2)], steps=10),
            decisions=[dict(model="danks", action_id=11, seconds=0.1),
                       dict(model="danzero", action_id=23, seconds=0.2)],
        ))
    before = copy.deepcopy(records)
    result = duel.summarize(records, 4)
    assert result["completed_games"] == 4 and result["complete_pairs"] == 2 and result["complete"]
    assert result["danks_wins"] == result["danzero_wins"] == 2
    assert result["danks_win_rate"] == 0.5
    assert result["danks_total_levels"] == -1 and result["danks_mean_levels"] == -0.25
    assert result["paired_bootstrap_win_rate_ci95"] == [0.0, 1.0]
    assert result["paired_bootstrap_mean_levels_ci95"] == [-2.5, 2.0]
    assert result["replayed_steps"] == 40
    assert result["by_level"]["2"] == dict(games=2, danks_wins=2, danks_score=4)
    assert result["by_level"]["A"] == dict(games=2, danks_wins=0, danks_score=-5)
    assert set(result["inference_timing"]) == {"danks", "danzero"}
    assert result["inference_timing"]["danzero"]["decisions"] == 4
    assert "fabledan" not in json.dumps(result).lower()
    assert records == before


def test_partial_or_empty_summary_never_counts_missing_games_as_losses(duel):
    record = dict(pair_id=0, leg=1, danks_team=1, case={"level": "2"},
                  result=dict(winner_team=1, team_scores=[-2, 2], steps=7), decisions=[])
    partial = duel.summarize([record], 40)
    assert partial["completed_games"] == partial["danks_wins"] == 1
    assert partial["danzero_wins"] == 0 and partial["danks_win_rate"] == 1.0
    assert not partial["complete"] and partial["complete_pairs"] == 0
    assert partial["paired_bootstrap_win_rate_ci95"] is None
    assert partial["danks_total_levels"] == 2
    empty = duel.summarize([], 40)
    assert empty["completed_games"] == empty["danks_wins"] == empty["danzero_wins"] == 0
    assert empty["danks_win_rate"] is None and not empty["complete"]


def test_verify_record_rejects_previous_fabledan_game_identity(duel, previous_manifest):
    path = OLD_RESULTS / "games" / "0000.json"
    if not path.is_file():
        pytest.skip("The old local FableDan game is unavailable")
    old = json.loads(path.read_text(encoding="utf-8"))
    assert any(d["model"] == "fabledan" for d in old["decisions"])
    before = copy.deepcopy(old)
    # Across Python hash seeds, candidate ordering can reject the old log even
    # before its old opponent label is reached. Either must reject the old run.
    with pytest.raises(ValueError):
        duel.verify_record(old, previous_manifest["cases"][0], 1000)
    assert old == before


def test_verify_record_rejects_fabledan_label_with_matching_public_observation(duel, previous_manifest, first_observation):
    # A focused negative record: the case, seat, observation and leg are valid,
    # so only the obsolete opponent identity can cause this early rejection.
    record = dict(
        case=copy.deepcopy(previous_manifest["cases"][0]), pair_id=0, leg=1,
        game_id=1, danks_team=1,
        decisions=[dict(seat=first_observation.seat, model="fabledan",
                        observation_sha256=duel.observation_hash(first_observation),
                        action_id=first_observation.actions[0].action_id, seconds=0.0)],
    )
    before = copy.deepcopy(record)
    with pytest.raises(ValueError, match="model identity"):
        duel.verify_record(record, previous_manifest["cases"][0], 1000)
    assert record == before


def test_previous_forty_game_records_remain_complete(previous_manifest):
    paths = sorted((OLD_RESULTS / "games").glob("*.json"))
    assert len(paths) == 40
    for game_id, path in enumerate(paths):
        record = json.loads(path.read_text(encoding="utf-8"))
        assert record["game_id"] == game_id
        assert record["case"] == previous_manifest["cases"][game_id // 2]
        assert record["leg"] == game_id % 2 and record["danks_team"] == game_id % 2
        assert any(d["model"] == "fabledan" for d in record["decisions"])
        assert not any(d["model"] == "danzero" for d in record["decisions"])


def test_restricted_checkpoint_has_exactly_twelve_valid_numpy_arrays(raw_weights):
    arrays = danzero_adapter._arrays(raw_weights)
    expected = ((567, 512), (512,), (512, 512), (512,), (512, 512), (512,),
                (512, 512), (512,), (512, 512), (512,), (512, 1), (1,))
    assert len(arrays) == 12
    assert tuple(w.shape for w in arrays) == expected
    assert all(type(w) is np.ndarray and w.dtype == np.float32 and np.isfinite(w).all() for w in arrays)


def test_restricted_loader_rejects_non_numpy_globals():
    with pytest.raises(pickle.UnpicklingError, match="Unexpected checkpoint global"):
        danzero_adapter._arrays(pickle.dumps(len, protocol=4))


@pytest.mark.parametrize("failure", ["shape", "dtype", "nan", "count", "trailing"])
def test_restricted_loader_rejects_malformed_arrays(raw_weights, failure):
    arrays = danzero_adapter._arrays(raw_weights)
    if failure == "shape":
        arrays[0] = arrays[0][:-1].copy()
    elif failure == "dtype":
        arrays[1] = arrays[1].astype(np.float64)
    elif failure == "nan":
        arrays[1][0] = np.nan
    elif failure == "count":
        arrays.pop()
    raw = pickle.dumps(arrays, protocol=4)
    if failure == "trailing":
        raw += b"trailing-bytes"
    with pytest.raises(ValueError):
        danzero_adapter._arrays(raw)


def test_wrong_checkpoint_hash_and_non_cpu_config_are_rejected(checked_config):
    bad = copy.deepcopy(checked_config)
    bad["diagnostic_danzero"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        danzero_adapter.DanZeroDiagnosticAgent(bad, 0)
    bad = copy.deepcopy(checked_config)
    bad["match"]["device"] = "cuda:0"
    with pytest.raises(ValueError, match="CPU"):
        danzero_adapter.DanZeroDiagnosticAgent(bad, 0)


def test_actual_960_candidate_decision_executes_finite_cpu_q(subject, first_observation):
    _reset(subject)
    observed = []

    def capture(module, inputs, output):
        observed.append((inputs[0].detach().clone(), output.detach().clone()))

    before = {k: v.clone() for k, v in subject._action.model_q.state_dict().items()}
    hook = subject._action.model_q.q.register_forward_hook(capture)
    try:
        selected = subject.act(first_observation)
    finally:
        hook.remove()
    assert len(observed) == 1 and subject._action.calls == 1
    features, q = observed[0]
    assert features.shape == (960, 567) and q.shape == (960,)
    assert features.device.type == q.device.type == "cpu"
    assert torch.isfinite(features).all() and torch.isfinite(q).all()
    assert selected == first_observation.actions[subject._action.index].action_id
    assert q[subject._action.index] == q.max()
    assert all(not p.requires_grad and p.grad is None for p in subject._action.model_q.parameters())
    assert all(torch.equal(v, before[k]) for k, v in subject._action.model_q.state_dict().items())


def test_single_candidate_keeps_original_id_without_q(subject, first_observation, monkeypatch):
    _reset(subject)
    candidate = replace(first_observation.actions[0], action_id=123456)

    def forbidden(*args, **kwargs):
        raise AssertionError("The native single-candidate path must not invoke Q")

    monkeypatch.setattr(subject._action.model_q.q, "forward", forbidden)
    assert subject.act(replace(first_observation, actions=(candidate,))) == 123456
    assert subject._action.calls == 0


def test_unknown_private_fields_are_not_copied_or_forwarded(subject, first_observation):
    class Secret:
        def __deepcopy__(self, memo):
            raise AssertionError("A hidden/referee field was copied")

    public = dict(first_observation.public_state)
    public.update(environment=Secret(), all_players_hands=Secret(), current_oracle=Secret(), current_hand=Secret())
    dirty = replace(first_observation, public_state=public)
    before = copy.deepcopy(first_observation.public_state)
    state = danzero_adapter._public_state(dirty)
    assert set(state) == set(danzero_adapter._PUBLIC_FIELDS) | {"current_hand", "actions"}
    assert state["current_hand"] == [card_code(cid) for cid in first_observation.hand]
    _reset(subject)
    clean_choice = subject.act(first_observation)
    _reset(subject)
    assert subject.act(dirty) == clean_choice
    assert first_observation.public_state == before


@pytest.mark.parametrize("failure", ["nan", "shape", "exception"])
def test_bad_q_propagates_without_random_or_rule_fallback(subject, first_observation, monkeypatch, failure):
    _reset(subject)
    original = subject._action.model_q.q.forward

    def broken(*args, **kwargs):
        if failure == "exception":
            raise RuntimeError("deliberate Q failure")
        output = original(*args, **kwargs)
        return torch.full_like(output, float("nan")) if failure == "nan" else output[:1]

    monkeypatch.setattr(subject._action.model_q.q, "forward", broken)
    with pytest.raises(RuntimeError, match="Invalid DanZero Q|deliberate Q failure"):
        subject.act(first_observation)


def test_native_random_fallback_is_explicitly_rejected(subject, first_observation, monkeypatch):
    _reset(subject)
    original = subject._module.randint
    hooks = dict(subject._action.model_q.q._forward_hooks)
    monkeypatch.setattr(subject._native, "received_message", lambda msg: subject._module.randint(0, 1))
    with pytest.raises(RuntimeError, match="random/rule"):
        subject.act(first_observation)
    assert subject._module.randint is original
    assert dict(subject._action.model_q.q._forward_hooks) == hooks
