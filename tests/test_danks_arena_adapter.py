"""Arena-to-V3 boundary checks, using public observations and small CPU models."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import tempfile
from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest

for dependency in ("numpy", "torch", "DanKS", "guandan_arena", "danks_arena_adapter"):
    if importlib.util.find_spec(dependency) is None:
        pytest.skip(
            f"DanKS arena adapter tests require optional {dependency}; configure the V3/arena/examples PYTHONPATH",
            allow_module_level=True,
        )

import DanKS

if DanKS.GENERATION != "v3":
    pytest.skip("DanKS arena adapter tests require the V3 package", allow_module_level=True)

import numpy as np
import torch

import danks_arena_adapter as adapter
from DanKS.retrieval.cards import CARD_INDEX
from DanKS.training.model import EfficientTeamBeliefTop10Selector, EFFICIENT_TEAM_BELIEF_SELECTOR_TYPE
from DanKS.training.schema import (
    CANDIDATE_DIM, HISTORY_EVENT_DIM, HISTORY_LENGTH, HISTORY_PROTOCOL, STATE_DIM,
    TEAM_BELIEF_PROTOCOL,
)
from guandan_arena.protocol import Action, AgentContext, CARD_CODES, Observation, RANKS, card_code


def physical(codes):
    counts = Counter()
    result = []
    for code in codes:
        assert counts[code] < 2
        result.append(CARD_CODES.index(code) + 54 * counts[code])
        counts[code] += 1
    return tuple(result)


def action(kind, key, codes=(), index=13, hand=None, **kwargs):
    if kind == "PASS":
        return Action(index, kind, key, native=(kind, key, "PASS"), **kwargs)
    if hand is None:
        ids = physical(codes)
    else:
        pools = defaultdict(deque)
        for cid in hand:
            pools[card_code(cid)].append(cid)
        ids = tuple(pools[code].popleft() for code in codes)
    return Action(index, kind, key, ids, native=(kind, key, tuple(codes)), **kwargs)


def observation(actions, *, hand=None, seat=0, level="7", **public):
    if hand is None:
        hand = tuple(dict.fromkeys(cid for move in actions for cid in move.cards))
    state = dict(trace=[], num_cards_left=[27] * 4, greaterAction=[], greaterPos=-1)
    state["num_cards_left"][seat] = len(hand)
    state.update(public)
    return Observation(seat, level, tuple(hand), tuple(actions), state)


def context(seat=0, level="7"):
    return AgentContext(seat, "danks-v011", 20261119, level, 0, 0)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("danks-adapter") / "small.pt"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261119)
        model = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, 32, 24)
    payload = dict(
        model_type=EFFICIENT_TEAM_BELIEF_SELECTOR_TYPE,
        state_dim=STATE_DIM, candidate_dim=CANDIDATE_DIM,
        model_config=dict(hidden_dim=32, candidate_hidden_dim=24),
        history_protocol=HISTORY_PROTOCOL, history_length=HISTORY_LENGTH,
        history_event_dim=HISTORY_EVENT_DIM, team_belief_protocol=TEAM_BELIEF_PROTOCOL,
        model_state_dict=model.state_dict(),
    )
    torch.save(payload, path)
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("native_kind,key,codes,expected_kind,rank", [
    ("Single", "R", ["HR"], "Single", "RJ"),
    ("Pair", "B", ["SB", "SB"], "Pair", "BJ"),
    ("Trips", "9", ["H9", "S9", "C9"], "Triple", "9"),
    ("ThreeWithTwo", "9", ["H9", "S9", "C9", "H7", "S7"], "TriplePlus", "9"),
    ("Bomb", "R", ["SB", "HR", "SB", "HR"], "FourKings", "RJ"),
])
def test_jokers_trips_full_house_and_four_kings(native_kind, key, codes, expected_kind, rank):
    original = action(native_kind, key, codes, index=97)
    result = adapter._convert_action(original, "5")
    assert (result.index, result.kind, result.rank) == (97, expected_kind, rank)
    assert Counter(result.cards) == Counter({"SB": "BJ", "HR": "RJ"}.get(c, c) for c in codes)
    assert original.cards == physical(codes)


@pytest.mark.parametrize("kind,groups,mult,expected", [
    ("Straight", 5, 1, "Straight"), ("StraightFlush", 5, 1, "StraightFlush"),
    ("ThreePair", 3, 2, "StraightPair"), ("TwoTrips", 2, 3, "StraightTriple"),
])
def test_every_native_sequence_low_key_becomes_high_key(kind, groups, mult, expected):
    ranks = "A23456789TJQKA"
    for low in range(len(ranks) - groups + 1):
        window = ranks[low:low + groups]
        codes = [s + rank for rank in window for s in ("S" if mult == 1 else "HSC"[:mult])]
        converted = adapter._convert_action(action(kind, ranks[low], codes, index=119), "7")
        assert (converted.kind, converted.rank, converted.index) == (expected, window[-1], 119)
        assert converted.cards == tuple(codes)


@pytest.mark.parametrize("kind,key,codes,claims,rank,suit", [
    ("Straight", "A", ["SA", "S2", "S3", "S4", "H7"], ("5",), "5", None),
    ("Straight", "T", ["ST", "SJ", "SQ", "SK", "H7"], ("A",), "A", None),
    ("StraightFlush", "A", ["SA", "S2", "S3", "S4", "H7"], ("S5",), "5", "S"),
    ("ThreePair", "A", ["HA", "SA", "H2", "S2", "H7", "H7"], ("3", "3"), "3", None),
    ("TwoTrips", "K", ["HK", "SK", "CK", "HA", "SA", "H7"], ("A",), "A", None),
    ("ThreeWithTwo", "9", ["H7", "H9", "S9", "H7", "S5"], ("9", "5"), "9", None),
])
def test_wildcards_keep_physical_cards_and_original_declaration(kind, key, codes, claims, rank, suit):
    original = action(kind, key, codes, index=41)
    wild_ids = [cid for cid in original.cards if card_code(cid) == "H7"]
    original = replace(original, wildcards=tuple(zip(wild_ids, claims)), suit=suit)
    before = copy.deepcopy(original)
    converted = adapter._convert_action(original, "7")
    assert converted.rank == rank and converted.index == 41
    assert converted.cards == tuple(codes)
    assert original == before and tuple(declared for _, declared in original.wildcards) == claims


def test_same_physical_sequence_can_keep_two_different_declarations():
    hand = physical(["S3", "S4", "S5", "H7", "H7"])
    low = action("Straight", "A", ["H7", "H7", "S3", "S4", "S5"], index=71, hand=hand)
    high = action("Straight", "3", ["S3", "S4", "S5", "H7", "H7"], index=92, hand=hand)
    assert set(low.cards) == set(high.cards)
    converted = adapter._convert_observation(observation([low, high], hand=hand))
    assert [(a.index, a.rank) for a in converted["actions"]] == [(71, "5"), (92, "7")]


def test_pass_and_stale_target_at_regained_lead():
    passed = adapter._convert_action(action("PASS", "PASS"), "7")
    assert (passed.kind, passed.rank, passed.cards) == ("PASS", "PASS", ())
    single = action("Single", "3", ["S3"])
    converted = adapter._convert_observation(observation(
        [single], greaterAction=["Bomb", "R", ["SB", "SB", "HR", "HR"]], greaterPos=3,
    ))
    assert converted["context"].current_kind == "Lead"
    assert converted["context"].current_rank is None and converted["context"].last_player is None


def test_relative_counts_absolute_history_and_target_comparison():
    move = action("Straight", "T", ["ST", "SJ", "SQ", "SK", "SA"], index=123)
    passed = action("PASS", "PASS", index=901)
    trace = [[1, ["Straight", "A", ["HA", "H2", "H3", "H4", "H5"]]],
             [3, ["PASS", "PASS", "PASS"]]]
    result = adapter._convert_observation(observation(
        [move, passed], seat=2, num_cards_left=[9, 12, 5, 4], trace=trace,
        greaterAction=trace[0][1], greaterPos=1,
    ))
    ctx = result["context"]
    assert ctx.public_counts == (5, 4, 9, 12)
    assert ctx.my_seat == 2 and ctx.last_player == 1
    assert (ctx.current_kind, ctx.current_rank, ctx.current_size) == ("Straight", "5", 5)
    assert [e["pos"] for e in result["events"]] == [1, 3]
    assert result["events"][0]["rank"] == "5"
    assert ctx.played_cards == ("HA", "H2", "H3", "H4", "H5")
    assert not ctx.known_hand_cards
    # The public events stay absolute; the network seat one-hot is relative.
    assert result["history"][-2, 54:58].tolist() == [0., 0., 0., 1.]
    assert result["history"][-1, 54:58].tolist() == [0., 1., 0., 0.]
    assert result["history"][-2, CARD_INDEX["HA"]] == 1
    assert result["history"][-1, 58] == 1  # PASS bit.


class PublicWhitelist(Mapping):
    def __init__(self, values):
        self.values = values
        self.read = []

    def __getitem__(self, key):
        assert key in {"trace", "num_cards_left", "greaterAction", "greaterPos"}
        self.read.append(key)
        return self.values[key]

    def __iter__(self):
        raise AssertionError("Agent must not enumerate or copy arbitrary public-state fields")

    def __len__(self):
        raise AssertionError("Agent must not inspect arbitrary public-state fields")


def test_observation_only_reads_explicit_public_whitelist():
    move = action("Single", "3", ["S3"])
    passed = action("PASS", "PASS", index=99)
    obs = observation([move, passed], greaterAction=["Single", "2", ["S2"]], greaterPos=1)
    public = PublicWhitelist(dict(obs.public_state, hidden_hands=object(), environment=object(), oracle=object()))
    result = adapter._convert_observation(replace(obs, public_state=public))
    assert set(public.read) == {"trace", "num_cards_left", "greaterAction", "greaterPos"}
    assert result["hand"] == ["S3"] and result["context"].known_hand_cards == {}


@pytest.mark.parametrize("mutation,match", [
    ("own_count", "own count"), ("negative_count", "four counts"),
    ("duplicate_id", "distinct"), ("outside_hand", "outside"),
    ("physical_duplicate", "repeats"), ("native_disagreement", "disagrees"),
    ("missing_target", "native"), ("own_target", "lead owner"),
    ("empty_actions", "nonempty legal"), ("bad_trace_seat", "absolute-seat"),
])
def test_invalid_public_observations_fail_explicitly(mutation, match):
    move = action("Single", "3", ["S3"])
    obs = observation([move])
    if mutation == "own_count":
        obs.public_state["num_cards_left"][0] = 2
    elif mutation == "negative_count":
        obs.public_state["num_cards_left"][1] = -1
    elif mutation == "duplicate_id":
        obs = replace(obs, actions=(move, move))
    elif mutation == "outside_hand":
        obs = replace(obs, actions=(action("Single", "4", ["S4"]),))
    elif mutation == "physical_duplicate":
        pair = action("Pair", "3", ["S3", "S3"])
        obs = replace(obs, actions=(replace(pair, cards=(move.cards[0], move.cards[0])),))
    elif mutation == "native_disagreement":
        obs = replace(obs, actions=(replace(move, native=("Single", "3", ("S4",))),))
    elif mutation in {"missing_target", "own_target"}:
        obs = replace(obs, actions=(move, action("PASS", "PASS", index=33)))
        obs.public_state["greaterPos"] = 0 if mutation == "own_target" else 1
    elif mutation == "empty_actions":
        obs = replace(obs, actions=())
    else:
        obs.public_state["trace"] = [[True, ["PASS", "PASS", "PASS"]]]
    with pytest.raises(ValueError, match=match):
        adapter._convert_observation(obs)


def test_model_cache_is_hash_checked_weights_only_strict_and_frozen(checkpoint, monkeypatch):
    path, digest = checkpoint
    adapter._MODEL_CACHE.clear()
    original_load = torch.load
    calls = []

    def checked_load(*args, **kwargs):
        calls.append(kwargs)
        assert kwargs["weights_only"] is True and kwargs["map_location"] == "cpu"
        return original_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", checked_load)
    first = adapter.DanKSArenaAgent(path, 0, digest)
    second = adapter.DanKSArenaAgent(path, 2, digest)
    assert first._shared is second._shared and len(calls) == 1
    assert first.checkpoint_sha256 == digest
    assert not first._shared.model.training
    assert all(not p.requires_grad and p.grad is None for p in first._shared.model.parameters())
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        adapter.DanKSArenaAgent(path, 0, "0" * 64)


@pytest.mark.parametrize("level", ["", "23", "10", None, True, "B"])
def test_reset_and_observation_reject_invalid_levels(checkpoint, level):
    path, digest = checkpoint
    agent = adapter.DanKSArenaAgent(path, 0, digest)
    with pytest.raises(ValueError, match="level"):
        agent.reset(replace(context(), level=level))
    obs = observation([action("Single", "3", ["S3"])])
    with pytest.raises(ValueError, match="level"):
        adapter._convert_observation(replace(obs, level=level))


def test_missing_checkpoint_parameter_is_rejected(checkpoint, tmp_path):
    path, _ = checkpoint
    payload = torch.load(path, weights_only=True)
    del payload["model_state_dict"]["state_encoder.0.bias"]
    broken = tmp_path / "missing.pt"
    torch.save(payload, broken)
    with pytest.raises(RuntimeError, match="missing"):
        adapter.DanKSArenaAgent(broken, 0, hashlib.sha256(broken.read_bytes()).hexdigest())


def test_real_model_selects_original_legal_id_and_does_not_update(checkpoint):
    path, digest = checkpoint
    agent = adapter.DanKSArenaAgent(path, 0, digest)
    hand = physical(["S3", "H3", "C4"])
    moves = [action("Single", "4", ["C4"], index=907, hand=hand),
             action("Pair", "3", ["S3", "H3"], index=211, hand=hand)]
    obs = observation(moves, hand=hand)
    before_obs = copy.deepcopy(obs)
    before = {k: v.clone() for k, v in agent._shared.model.state_dict().items()}
    with pytest.raises(RuntimeError, match="reset"):
        agent.act(obs)
    agent.reset(context())
    selected = agent.act(obs)
    assert selected in {907, 211} and agent.act(obs) == selected
    assert obs == before_obs
    assert set(agent.last_diagnostics["candidate_action_ids"]).issubset({907, 211})
    assert agent.last_diagnostics["candidate_action_ids"][agent.last_diagnostics["slot"]] == selected
    assert np.isfinite(agent.last_diagnostics["logits"]).all()
    json.dumps(agent.last_diagnostics, allow_nan=False)
    assert all(torch.equal(v, before[k]) for k, v in agent._shared.model.state_dict().items())
    assert all(p.grad is None for p in agent._shared.model.parameters())
    public = PublicWhitelist(dict(obs.public_state, hidden_hands=object(), environment=object()))
    assert agent.act(replace(obs, public_state=public)) == selected
    assert set(public.read).issubset({"trace", "num_cards_left", "greaterAction", "greaterPos"})
    agent.reset(context())
    assert agent.last_diagnostics == {}
    with pytest.raises(ValueError, match="reset context"):
        agent.act(replace(obs, seat=1))


@pytest.mark.parametrize("failure", ["nan_logits", "nan_value", "shape", "exception"])
def test_inference_errors_propagate_without_fallback(checkpoint, monkeypatch, failure):
    path, digest = checkpoint
    agent = adapter.DanKSArenaAgent(path, 0, digest)
    agent.reset(context())
    original = agent._shared.model.forward

    def broken(*args, **kwargs):
        if failure == "exception":
            raise RuntimeError("inference failed")
        logits, value = original(*args, **kwargs)
        if failure == "nan_logits":
            logits[0, 0] = float("nan")
        elif failure == "nan_value":
            value[0] = float("nan")
        else:
            logits = logits[:, :1]
        return logits, value

    monkeypatch.setattr(agent._shared.model, "forward", broken)
    obs = observation([action("Single", "3", ["S3"])])
    with pytest.raises((ValueError, RuntimeError), match="non-finite|inference failed"):
        agent.act(obs)
    assert agent.last_diagnostics == {}


def test_downloaded_v011_checkpoint_with_full_adapter():
    path = Path(os.environ.get(
        "DANKS_ARENA_CHECKPOINT",
        str(Path(tempfile.gettempdir()) / "danks-weights-review-b99de6b185404f40b096900a6f3ab801"
            / "top10_selector_v3_online.pt"),
    ))
    if not path.is_file():
        pytest.skip("Downloaded release checkpoint is optional outside this workstation")
    agent = adapter.DanKSArenaAgent(path, 2)
    agent.reset(context(seat=2, level="2"))
    moves = [action("Single", "R", ["HR"], index=45),
             action("Single", "B", ["SB"], index=81)]
    selected = agent.act(observation(moves, seat=2, level="2"))
    assert selected in {45, 81}
    assert agent.checkpoint_sha256 == adapter.DEFAULT_SHA256
    json.dumps(agent.last_diagnostics, allow_nan=False)
