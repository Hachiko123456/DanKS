"""Meaningful plan, score and persistence checks for paired model evaluation."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


@pytest.fixture
def duel(monkeypatch):
    arena = Path(r"D:\project\guandan-arena\src")
    if not arena.is_dir():
        pytest.skip("local arena source is required for optional model duel")
    monkeypatch.syspath_prepend(str(arena))
    path = Path(__file__).parents[1]/"examples/danks_fabledan_duel.py"
    spec = importlib.util.spec_from_file_location("danks_fabledan_duel_tests", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cases_use_all_physical_cards_and_are_reproducible(duel):
    cases = duel.generate_cases(20, 20261119)
    assert cases == duel.generate_cases(20, 20261119)
    assert cases != duel.generate_cases(20, 20261120)
    assert len({c["level"] for c in cases}) == 13
    assert {c["first"] for c in cases} == {0, 1, 2, 3}
    for case in cases:
        assert sorted(card for hand in case["hands"] for card in hand) == list(range(108))
        assert all(len(hand) == 27 for hand in case["hands"])


def test_summary_counts_team_scores_once_and_bootstraps_pairs(duel):
    records = []
    for pair in range(2):
        for leg in (0, 1):
            # DanKS wins both legs of pair 0 and loses both legs of pair 1.
            winner = leg if pair == 0 else 1-leg
            records.append(dict(pair_id=pair, leg=leg, danks_team=leg, case={"level": "2"},
                                result=dict(winner_team=winner, team_scores=[3 if t==winner else -3 for t in range(2)], steps=10),
                                decisions=[dict(model="danks", action_id=0, seconds=0.1)]))
    summary = duel.summarize(records, 4)
    assert summary["danks_wins"] == summary["fabledan_wins"] == 2
    assert summary["danks_win_rate"] == 0.5
    assert summary["danks_total_levels"] == summary["danks_mean_levels"] == 0
    assert summary["complete_pairs"] == 2 and summary["complete"]
    assert summary["paired_bootstrap_win_rate_ci95"] == [0.0, 1.0]
    assert summary["replayed_steps"] == 40


def test_partial_pair_is_not_counted_as_a_complete_pair(duel):
    record = dict(pair_id=0, leg=0, danks_team=0, case={"level":"A"},
                  result=dict(winner_team=0, team_scores=[2,-2], steps=7), decisions=[])
    summary = duel.summarize([record], 40)
    assert not summary["complete"]
    assert summary["complete_pairs"] == 0
    assert summary["paired_bootstrap_win_rate_ci95"] is None
    assert summary["danks_total_levels"] == 2


def test_atomic_json_refuses_nonfinite_evidence(duel, tmp_path):
    path=tmp_path/"evidence.json"
    duel.save_json(path,{"wins":3})
    assert duel.load_json(path)=={"wins":3}
    with pytest.raises(ValueError):
        duel.save_json(path,{"wins":float("nan")})
    assert duel.load_json(path)=={"wins":3}


def test_nonpositive_pairs_rejected(duel):
    for value in (0,-1,True):
        with pytest.raises(ValueError):
            duel.generate_cases(value,20261119)


def test_case_plan_survives_json_roundtrip_for_resume(duel, tmp_path):
    cases = duel.generate_cases(20, 20261119)
    path = tmp_path / "cases.json"
    duel.save_json(path, cases)
    assert duel.load_json(path) == cases
