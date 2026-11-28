"""Finite dispatch and resume contracts without spending model inference time."""
from __future__ import annotations

from pathlib import Path

import pytest

from cpu_eval import suite
from cpu_eval.common import load_json,save_json
from cpu_eval.plan import build_plan


@pytest.fixture
def fake_runtime(monkeypatch,tmp_path):
    from cpu_eval import worker
    cfg=dict(seeds=[20261119],levels=["2"],first_seats=[0,1],comparisons=[["danks","danzero"]])
    monkeypatch.setattr(suite,"configure_cpu",lambda:None)
    monkeypatch.setattr(suite,"resolve_config",lambda root:cfg)
    monkeypatch.setattr(suite,"configure_imports",lambda *a:None)
    monkeypatch.setattr(suite,"verify_payload_files",lambda root:"a"*64)
    monkeypatch.setattr(suite,"runtime_identity",lambda backend:{"backend":backend})
    monkeypatch.setattr(worker,"initialize",lambda *a:None)
    monkeypatch.setattr(worker,"verify_pair",lambda *a:True)
    calls=[]
    def execute(job,output):
        calls.append(job["job_id"])
        receipt=dict(**job,verified=True,games=[
            dict(leg=0,result=dict(winner_team=0,team_scores=[3,-3],steps=1)),
            dict(leg=1,result=dict(winner_team=1,team_scores=[-2,2],steps=1))])
        save_json(Path(output)/"receipts"/f"{job['job_id']}.json",receipt)
        return receipt
    monkeypatch.setattr(worker,"execute_pair",execute)
    return cfg,calls


def test_finite_run_resume_never_repeats_completed_pair(fake_runtime,tmp_path):
    cfg,calls=fake_runtime
    root=tmp_path/"root";root.mkdir();output=tmp_path/"output"
    first=suite.run(root,output,workers=1,max_jobs=1)
    assert first["verified_games"]==2 and not first["complete"]
    evidence=next((output/"receipts").glob("*.json"));before=evidence.read_bytes()
    second=suite.run(root,output,workers=1,resume=True)
    assert second["verified_games"]==4 and second["complete"]
    assert len(calls)==len(set(calls))==2
    assert evidence.read_bytes()==before


def test_existing_stop_file_prevents_new_work(fake_runtime,tmp_path):
    cfg,calls=fake_runtime
    root=tmp_path/"root";root.mkdir();stop=tmp_path/"stop";stop.touch()
    result=suite.run(root,tmp_path/"result",workers=1,stop_file=stop)
    assert calls==[] and result["verified_games"]==0 and not result["complete"]


def test_resume_rejects_changed_backend(fake_runtime,tmp_path):
    root=tmp_path/"root";root.mkdir();output=tmp_path/"out"
    suite.run(root,output,workers=1,max_jobs=1)
    with pytest.raises(ValueError,match="identical"):
        suite.run(root,output,workers=1,backend="native",resume=True)


def test_worker_exception_preserves_failure_and_excludes_loss(fake_runtime,monkeypatch,tmp_path):
    from cpu_eval import worker
    def fail(*a):raise ValueError("Deliberate invalid inference")
    monkeypatch.setattr(worker,"execute_pair",fail)
    root=tmp_path/"root";root.mkdir();output=tmp_path/"out"
    with pytest.raises(ValueError,match="Deliberate"):
        suite.run(root,output,workers=1)
    assert load_json(output/"summary.json")["verified_games"]==0
    assert "Deliberate" in load_json(output/"failure.json")["error"]


def test_verification_rejects_damaged_existing_pair(fake_runtime,monkeypatch,tmp_path):
    from cpu_eval import worker
    root=tmp_path/"root";root.mkdir();output=tmp_path/"out"
    suite.run(root,output,workers=1,max_jobs=1)
    def reject(*args):raise ValueError("Corrupted game evidence")
    monkeypatch.setattr(worker,"verify_pair",reject)
    with pytest.raises(ValueError,match="Corrupted"):
        suite.run(root,output,workers=1,resume=True)
