"""Persistent CPU pair scheduling, bounded dispatch and verified resume."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timezone
import multiprocessing
import os
from pathlib import Path
import signal
import time
import traceback

from .common import (canonical_hash, configure_cpu, configure_imports, load_json,
                     resolve_config, runtime_identity, save_json, verify_payload_files)
from .plan import build_plan
from .report import write_reports


_STOP = False


def note(output,event,**values):
    row=dict(time_utc=datetime.now(timezone.utc).isoformat(),event=event,**values)
    labels={"start":"开始CPU同牌评测", "resumed":"已重放核验续跑结果", "progress":"评测进度",
            "pilot_complete":"首个种子验收完成，继续预定正式计划", "complete":"评测计划全部完成",
            "partial":"软预算结束，完整断点已保存", "error":"评测失败，停止计入新结果"}
    detail=" | ".join(f"{k}={v}" for k,v in values.items())
    print(f"【CPU评测】{labels.get(event,event)} | {detail}",flush=True)
    import json
    with (Path(output)/"events.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n")


def _stop(signum,frame):
    global _STOP
    _STOP=True


def run(root,output,*,backend="python",workers=4,max_hours=10.0,max_jobs=None,resume=False,
        stop_file=None,heartbeat_seconds=30,verify_only=False):
    global _STOP
    _STOP=False
    configure_cpu()
    root=Path(root).resolve(strict=True);output=Path(output).resolve()
    config=resolve_config(root);configure_imports(root,config)
    from . import worker
    payload_sha=verify_payload_files(root)
    plan=build_plan(config)
    if workers not in (1,2,4) or max_hours<=0 or (max_jobs is not None and max_jobs<1):
        raise ValueError("Invalid worker/budget configuration")
    runtime=runtime_identity(backend)
    identity=canonical_hash(dict(payload_manifest_sha256=payload_sha,plan_hash=plan["plan_hash"],runtime=runtime))
    manifest=dict(schema="cpu_suite_run_v1",run_identity=identity,payload_manifest_sha256=payload_sha,
                  plan=plan,runtime=runtime)
    if (output/"manifest.json").exists():
        if not (resume or verify_only) or load_json(output/"manifest.json")!=manifest:
            raise ValueError("Resume requires the identical payload, plan and numerical backend")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output must be empty for a new run")
        save_json(output/"manifest.json",manifest)
    worker.initialize(root,config,backend,identity)
    previous=[];seen=set();expected={j["job_id"]:j for j in plan["jobs"]}
    for file in sorted((output/"receipts").glob("*.json")):
        receipt=load_json(file);job=expected.get(receipt["job_id"])
        if job is None or receipt["job_id"] in seen or receipt["case"]!=job["case"] or receipt["comparison"]!=job["comparison"]:
            raise ValueError("Duplicate/unexpected receipt or wrong case")
        worker.verify_pair(receipt,output,identity)
        previous.append(receipt);seen.add(receipt["job_id"])
    jobs=[j for j in plan["jobs"] if j["job_id"] not in seen]
    note(output,"start",planned_games=plan["games"],workers=workers,backend=backend,max_hours=max_hours,
         gpu=False,tpu=False,run_identity=identity)
    if previous:note(output,"resumed",verified_games=len(previous)*2)
    receipts=previous[:]
    if verify_only:
        result=write_reports(output,receipts,plan)
        save_json(output/"verification.json",dict(passed=True,verified_pairs=len(receipts),
                                                  verified_games=2*len(receipts),complete=result["complete"]))
        return result
    if max_jobs is not None:jobs=jobs[:max_jobs]
    started=time.monotonic();deadline=started+max_hours*3600;next_index=0;last_note=started;last_report=started
    pilot_ids={j["job_id"] for j in plan["jobs"] if j["seed_index"]==0}
    pilot_marked=pilot_ids<=seen
    previous_handlers={}
    for name in ("SIGINT","SIGTERM"):
        if hasattr(signal,name):
            sig=getattr(signal,name);previous_handlers[sig]=signal.signal(sig,_stop)

    def stopping():
        return _STOP or time.monotonic()>=deadline or (stop_file and Path(stop_file).exists())

    def accept(receipt):
        nonlocal last_note,last_report,pilot_marked
        if receipt["job_id"] in seen:raise ValueError("Duplicate completed pair")
        job=expected[receipt["job_id"]]
        if receipt["case"]!=job["case"] or receipt["comparison"]!=job["comparison"]:
            raise ValueError("Worker returned wrong deal or models")
        # Recheck raw game files and replay from a separate referee instance.
        worker.verify_pair(receipt,output,identity)
        receipts.append(receipt);seen.add(receipt["job_id"])
        save_json(output/"state.json",dict(run_identity=identity,verified_jobs=sorted(seen),
                                           verified_games=2*len(receipts),elapsed_sec=time.monotonic()-started))
        now=time.monotonic()
        if not pilot_marked and pilot_ids<=seen:
            pilot_marked=True
            write_reports(output,receipts,plan)
            save_json(output/"cloud_pilot_acceptance.json",dict(passed=True,verified_games=2*len(pilot_ids),
                        run_identity=identity,completed_at=datetime.now(timezone.utc).isoformat()))
            note(output,"pilot_complete",verified_games=2*len(pilot_ids),planned_games=plan["games"])
        if now-last_note>=heartbeat_seconds or len(receipts)%10==0:
            note(output,"progress",verified_games=len(receipts)*2,planned_games=plan["games"],
                 elapsed_sec=round(now-started,1),new_pairs=len(receipts)-len(previous))
            last_note=now
        if now-last_report>=180:
            write_reports(output,receipts,plan);last_report=now

    try:
        if workers==1:
            for job in jobs:
                if stopping():break
                accept(worker.execute_pair(job,output))
        else:
            with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn"),
                                     initializer=worker.initialize,initargs=(root,config,backend,identity)) as pool:
                futures={}
                while futures or next_index<len(jobs):
                    while len(futures)<workers and next_index<len(jobs) and not stopping():
                        job=jobs[next_index];next_index+=1
                        if job["seed_index"]>0 and not pilot_marked:
                            next_index-=1
                            break
                        futures[pool.submit(worker.execute_pair,job,output)]=job
                    if not futures:break
                    done,_=wait(futures,timeout=min(heartbeat_seconds,10),return_when=FIRST_COMPLETED)
                    for future in done:
                        job=futures.pop(future)
                        try:accept(future.result())
                        except Exception:
                            _STOP=True
                            for f in futures:f.cancel()
                            raise
                    if not done and time.monotonic()-last_note>=heartbeat_seconds:
                        note(output,"progress",verified_games=len(receipts)*2,in_flight=len(futures),
                             elapsed_sec=round(time.monotonic()-started,1),stopping=bool(stopping()))
                        last_note=time.monotonic()
        result=write_reports(output,receipts,plan)
        save_json(output/"verification.json",dict(passed=True,complete=result["complete"],
                    verified_games=len(receipts)*2,verified_pairs=len(receipts),run_identity=identity,
                    elapsed_sec=time.monotonic()-started))
        note(output,"complete" if result["complete"] else "partial",verified_games=len(receipts)*2,
             planned_games=plan["games"],elapsed_sec=round(time.monotonic()-started,1))
        return result
    except Exception:
        save_json(output/"failure.json",dict(error=traceback.format_exc(),verified_games=len(receipts)*2))
        write_reports(output,receipts,plan)
        note(output,"error",verified_games=len(receipts)*2)
        raise
    finally:
        for sig,handler in previous_handlers.items():signal.signal(sig,handler)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True);parser.add_argument("--output",required=True)
    parser.add_argument("--backend",choices=("python","native"),default="python")
    parser.add_argument("--workers",type=int,choices=(1,2,4),default=4)
    parser.add_argument("--max-hours",type=float,default=10.0);parser.add_argument("--max-jobs",type=int)
    parser.add_argument("--resume",action="store_true");parser.add_argument("--stop-file")
    parser.add_argument("--verify",action="store_true");parser.add_argument("--heartbeat-seconds",type=float,default=30)
    args=parser.parse_args()
    run(args.root,args.output,backend=args.backend,workers=args.workers,max_hours=args.max_hours,
        max_jobs=args.max_jobs,resume=args.resume,stop_file=args.stop_file,
        verify_only=args.verify,heartbeat_seconds=args.heartbeat_seconds)


if __name__=="__main__":main()
