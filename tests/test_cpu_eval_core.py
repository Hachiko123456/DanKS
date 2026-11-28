from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from cpu_eval.common import canonical_hash, load_json, relative_path, save_json
from cpu_eval.plan import build_plan
from cpu_eval.report import summarize


def config():
    return dict(seeds=list(range(20261119,20261129)),levels=list("23456789TJQKA"),
                first_seats=[0,1,2,3],comparisons=[["danks","fabledan"],["danks","danzero"],["fabledan","danzero"]])


def test_balanced_3120_game_plan_and_shared_deals():
    plan=build_plan(config())
    assert plan["games"]==3120 and len(plan["cases"])==520 and len(plan["jobs"])==1560
    assert len({j["job_id"] for j in plan["jobs"]})==1560
    assert len([j for j in plan["jobs"] if j["seed_index"]==0])==156
    for case in plan["cases"]:
        assert sorted(c for h in case["hands"] for c in h)==list(range(108))
        jobs=[j for j in plan["jobs"] if j["case"]["pair_id"]==case["pair_id"]]
        assert len(jobs)==3 and all(j["case"]==case for j in jobs)
    assert build_plan(config())==plan


def test_seed_and_plan_identity_change():
    a=config();b=config();b["seeds"][0]+=1000
    assert build_plan(a)["plan_hash"]!=build_plan(b)["plan_hash"]
    assert build_plan(a)["cases"][0]["hands"]!=build_plan(b)["cases"][0]["hands"]


@pytest.mark.parametrize("path",["../x","a/../../x","/tmp/x","a\\x","a//x","C:/secret","a/./b"])
def test_unsafe_portable_paths_rejected(path):
    with pytest.raises(ValueError):relative_path(path)


def test_json_duplicate_nonfinite_and_atomic_write(tmp_path):
    p=tmp_path/"a.json";save_json(p,{"ok":1})
    with pytest.raises(ValueError):save_json(p,{"bad":float("nan")})
    assert load_json(p)=={"ok":1}
    p.write_text('{"a":1,"a":2}',encoding="utf-8")
    with pytest.raises(ValueError):load_json(p)


def test_report_only_counts_verified_complete_pairs():
    plan=build_plan(config());job=plan["jobs"][0]
    receipt={**job,"verified":True,"games":[
        dict(leg=0,result=dict(winner_team=0,team_scores=[3,-3],steps=10)),
        dict(leg=1,result=dict(winner_team=0,team_scores=[2,-2],steps=12))]}
    summary=summarize([receipt],plan);row=summary["comparisons"]["danks_vs_fabledan"]
    assert row["wins_a"]==row["wins_b"]==1 and row["levels_a"]==1
    assert summary["verified_games"]==2 and not summary["complete"]
    assert row["win_rate_a_ci95"] is None
    for key in ("verified","games"):
        bad=copy.deepcopy(receipt);bad[key]=False if key=="verified" else bad[key][:1]
        with pytest.raises(ValueError):summarize([bad],plan)
    with pytest.raises(ValueError):summarize([receipt,receipt],plan)
