"""Private CPU-only Kaggle entry; payload identity is bound by the builder."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import time
import traceback
import zipfile


PAYLOAD_SHA256 = "__PAYLOAD_SHA256__"
MANIFEST_SHA256 = "__MANIFEST_SHA256__"


def digest(path):
    result=hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda:handle.read(1024*1024),b""):result.update(block)
    return result.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def note(event,**values):
    row=dict(time_utc=datetime.now(timezone.utc).isoformat(),event=event,**values)
    print("【CPU入口】"+json.dumps(row,ensure_ascii=False,sort_keys=True),flush=True)
    if "WORK" in globals():
        with (WORK/"entry_events.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n")


def safe_name(value):
    if (not value or "\\" in value or ":" in value or any(v in ("",".","..") for v in value.split("/"))
            or PurePosixPath(value).is_absolute()):raise ValueError("Unsafe archive path")
    return PurePosixPath(value)


def extract(archive,destination):
    if digest(archive)!=PAYLOAD_SHA256:raise ValueError("Payload archive SHA256 mismatch")
    if destination.exists():raise ValueError("Payload destination must be fresh")
    destination.mkdir(parents=True)
    with zipfile.ZipFile(archive) as zipped:
        names=set()
        for member in zipped.infolist():
            name=safe_name(member.filename)
            if str(name) in names or member.is_dir() or stat.S_ISLNK(member.external_attr>>16):
                raise ValueError("Duplicate/directory/link in payload")
            names.add(str(name))
            target=destination.joinpath(*name.parts)
            if not target.resolve().is_relative_to(destination.resolve()):raise ValueError("Archive escapes root")
            target.parent.mkdir(parents=True,exist_ok=True)
            with zipped.open(member) as source,target.open("xb") as output:shutil.copyfileobj(source,output)
    manifest=destination/"payload_manifest.json"
    if digest(manifest)!=MANIFEST_SHA256:raise ValueError("Payload manifest SHA256 mismatch")
    files=json.loads(manifest.read_text(encoding="utf-8"))["files"]
    if names!=set(files)|{"payload_manifest.json"}:raise ValueError("Payload members do not match manifest")
    for name,expected in files.items():
        path=destination.joinpath(*safe_name(name).parts)
        if digest(path)!=expected:raise ValueError(f"Payload content mismatch: {name}")
    return destination


def load_payload(input_root,destination):
    """Accept Kaggle's automatic ZIP expansion with the same bound file hashes."""
    archives=[p for p in input_root.rglob("payload.zip") if p.is_file() and digest(p)==PAYLOAD_SHA256]
    if len(archives)==1:
        return extract(archives[0],destination),"archive"
    if len(archives)>1:
        raise ValueError("Multiple bound CPU archives")
    manifests={p.resolve():p for p in input_root.rglob("payload_manifest.json")
               if p.is_file() and digest(p)==MANIFEST_SHA256}
    if not manifests:
        visible=[str(p.relative_to(input_root)) for p in input_root.rglob("*") if p.is_file()][:25]
        raise ValueError(f"Bound CPU archive/expanded manifest missing; visible={visible}")
    # Kaggle may expose an alias to the same read-only Dataset. Every copied
    # member is still independently bound to the trusted manifest.
    manifest=sorted(manifests)[0]
    source=manifest.parent
    files=json.loads(manifest.read_text(encoding="utf-8"))["files"]
    expected=set(files)|{"payload_manifest.json"}
    actual={p.relative_to(source).as_posix() for p in source.rglob("*") if p.is_file()}
    if actual!=expected:raise ValueError("Expanded payload has unknown or missing members")
    total=0
    for name in expected:
        path=source.joinpath(*safe_name(name).parts)
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(source.resolve()):
            raise ValueError("Expanded payload contains a link or invalid file")
        total+=path.stat().st_size
        expected_sha=MANIFEST_SHA256 if name=="payload_manifest.json" else files[name]
        if digest(path)!=expected_sha:raise ValueError(f"Expanded content SHA mismatch: {name}")
    if total>512*1024*1024:raise ValueError("Expanded payload exceeds size budget")
    if destination.exists():raise ValueError("Payload destination must be fresh")
    destination.mkdir(parents=True)
    for name in sorted(expected):
        source_file=source.joinpath(*safe_name(name).parts)
        target=destination.joinpath(*safe_name(name).parts)
        target.parent.mkdir(parents=True,exist_ok=True)
        with source_file.open("rb") as incoming,target.open("xb") as outgoing:shutil.copyfileobj(incoming,outgoing)
        expected_sha=MANIFEST_SHA256 if name=="payload_manifest.json" else files[name]
        if digest(target)!=expected_sha:raise ValueError("Copied expanded payload changed")
    return destination,"expanded"


def command(args,*,env,cwd,log_name):
    started=time.monotonic();note("command_start",command=args,log=log_name)
    log=WORK/log_name
    with log.open("w",encoding="utf-8") as handle:
        process=subprocess.Popen(args,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                                 text=True,encoding="utf-8",errors="replace",bufsize=1)
        for line in process.stdout:
            handle.write(line);handle.flush();print(line,end="",flush=True)
        returncode=process.wait()
    result=dict(command=args,returncode=returncode,seconds=time.monotonic()-started,log=log_name)
    note("command_complete",**result)
    if returncode:raise RuntimeError(f"Command failed: {log_name} (exit {returncode})")
    return result


def _discover_cloud_candidate(input_root):
    """Discover a Stage 2B best/latest snapshot or Stage 2A aligned checkpoint under /kaggle/input."""
    # 1. Prefer best.json / latest.json snapshot pointer from Stage 2B PPO training
    for pointer_name in ("best.json", "latest.json"):
        for ptr in sorted(input_root.rglob(pointer_name)):
            if not ptr.is_file():
                continue
            try:
                data = json.loads(ptr.read_text(encoding="utf-8"))
            except Exception:
                continue
            if data.get("schema") != "danks_phase2_snapshot_pointer_v1":
                continue
            snap_name = data.get("snapshot_dir") or f"u{int(data.get('update', 0)):06d}"
            cand = ptr.parent / "snapshots" / Path(snap_name).name / "model.pt"
            if cand.is_file():
                return cand, f"{pointer_name[:-5]}_{Path(snap_name).name}"
    # 2. Next prefer Stage 2A best_aligned.pt
    aligned = sorted((p for p in input_root.rglob("best_aligned.pt") if p.is_file()), key=lambda p: (len(p.parts), str(p)))
    if aligned:
        return aligned[0], "stage2a_best_aligned"
    # 3. Fallback: latest snapshots/u*/model.pt
    snaps = sorted((p for p in input_root.rglob("model.pt") if p.is_file() and p.parent.parent.name == "snapshots"),
                   key=lambda p: p.parent.name, reverse=True)
    if snaps:
        return snaps[0], f"snapshot_{snaps[0].parent.name}"
    raise FileNotFoundError(f"No cloud candidate checkpoint found under {input_root}")


def _discover_kscb_shards(input_root):
    for mpath in sorted(input_root.rglob("shards_manifest.json")):
        if not mpath.is_file():
            continue
        try:
            if json.loads(mpath.read_text(encoding="utf-8")).get("schema") == "danks_kscb_shards_v1":
                return mpath.parent
        except Exception:
            continue
    return None


def main():
    global WORK, RESULTS_ARCHIVE_NAME
    started=time.monotonic()
    RESULTS_ARCHIVE_NAME="danks-cpu-evaluation-results.zip"
    WORK=Path(os.environ.get("DANKS_CPU_WORK","/kaggle/working/danks_cpu_eval"))
    WORK.mkdir(parents=True,exist_ok=True)
    input_root=Path(os.environ.get("DANKS_CPU_INPUT","/kaggle/input"))
    root,input_mode=load_payload(input_root,WORK/"payload")
    config=json.loads((root/"config.json").read_text(encoding="utf-8"))
    p2_entry=config.get("weights",{}).get("danks_p2")
    if isinstance(p2_entry,dict) and p2_entry.get("path")=="__CLOUD_DISCOVER__":
        cand_src,cand_label=_discover_cloud_candidate(input_root)
        cand_dst=root/"weights/danks_p2_candidate.pt"
        cand_dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(cand_src,cand_dst)
        cand_sha=digest(cand_dst)
        config["weights"]["danks_p2"]=dict(path="weights/danks_p2_candidate.pt",sha256=cand_sha,label=cand_label)
        write(root/"config.json",config)
        note("cloud_candidate_discovered",source=str(cand_src),label=cand_label,sha256=cand_sha)
    if config.get("schema")=="danks_cpu_phase1_v1":
        RESULTS_ARCHIVE_NAME="danks-phase1-cpu-evaluation-results.zip"
    elif config.get("schema")=="danks_cpu_phase2_eval_v1":
        RESULTS_ARCHIVE_NAME="danks-phase2-cpu-evaluation-results.zip"
    env=dict(os.environ,PYTHONHASHSEED="0",PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1",
             CUDA_VISIBLE_DEVICES="",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
             NUMEXPR_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",BLIS_NUM_THREADS="1")
    for key in ("DANKS_BREAK_PROFILE","DANKS_BREAK_GROUP_WEIGHT","DANKS_RETRIEVAL_TIME_BUDGET_SEC"):env.pop(key,None)
    paths=[root/"application",root/"application/examples",root/config["sources"]["danks"],
           root/config["sources"]["arena"],root/config["sources"]["arena"]/"src",
           root/config["sources"]["rlcard"],root/config["sources"]["fabledan"]]
    for extra in ("v3pro","guandan"):
        if extra in config["sources"]:
            paths.append(root/config["sources"][extra])
    env["PYTHONPATH"]=os.pathsep.join(map(str,paths))
    note("payload_verified",payload_sha256=PAYLOAD_SHA256,manifest_sha256=MANIFEST_SHA256,
         input_mode=input_mode,gpu=False,tpu=False)
    # Keep the platform's CPU PyTorch/NumPy; install only missing portable helpers.
    probe="import importlib.util,json; print(json.dumps([m for m in ['numpy','torch','rlcard','pybind11'] if importlib.util.find_spec(m) is None]))"
    missing=json.loads(subprocess.check_output([sys.executable,"-c",probe],env=env,text=True).strip())
    if missing:
        if "torch" in missing or "numpy" in missing:raise RuntimeError("Kaggle scientific image is missing torch/numpy")
        packages=["rlcard==1.2.0" if p=="rlcard" else "pybind11==3.0.4" for p in missing]
        command([sys.executable,"-m","pip","install","--disable-pip-version-check",*packages],env=env,cwd=root,log_name="dependencies.log")
    command([sys.executable,"-m","cpu_eval.preflight","--root",str(root),"--output",str(WORK/"preflight"),
             "--build-native","--require-native"],env=env,cwd=root,log_name="preflight.log")
    # Mandatory retrieval regression checks + optional KSCB val behavior audit
    shard_dir=_discover_kscb_shards(input_root)
    audit_code=f"""
import json, torch
from pathlib import Path
from DanKS.training.behavior_audit import run_retrieval_regression_checks, format_behavior_scorecard
checks = run_retrieval_regression_checks()
out = {{"retrieval_checks": checks}}
shard_dir = {str(shard_dir) if shard_dir else None!r}
cfg = json.loads(Path({str(root / "config.json")!r}).read_text(encoding="utf-8"))
if shard_dir and "danks_p2" in cfg.get("weights", {{}}):
    from DanKS.training.kscb_shards import KSCBShardDataset
    from DanKS.training.kscb_gpu_align import evaluate_shards
    from DanKS.training.model import build_selector_from_checkpoint
    val_ds = KSCBShardDataset.from_dir(shard_dir, split="val")
    dev = torch.device("cpu")
    for tag in ("danks", "danks_p2"):
        p = Path({str(root)!r}) / cfg["weights"][tag]["path"]
        m = build_selector_from_checkpoint(torch.load(p, map_location="cpu", weights_only=True), device=dev).eval()
        rep = evaluate_shards(m, val_ds, device=dev, batch_size=512)
        out[tag] = rep
        print(format_behavior_scorecard(rep["behavior"], label=f"eval_{{tag}}"), flush=True)
print("__AUDIT_JSON__" + json.dumps(out))
"""
    audit_raw=subprocess.check_output([sys.executable,"-c",audit_code],env=env,cwd=root,text=True)
    for line in audit_raw.splitlines():
        if line.startswith("__AUDIT_JSON__"):
            audit_data=json.loads(line[len("__AUDIT_JSON__"):])
            write(WORK/"behavior_audit.json",audit_data)
            note("behavior_audit_passed",retrieval_checks_passed=True,has_kscb_val="danks_p2" in audit_data)
        else:
            print(line,flush=True)
    # Identical first three pairs, including both legs and independent replay.
    measurements=[]
    for workers in (1,2,4):
        output=WORK/f"benchmark_{workers}"
        result=command([sys.executable,"-m","cpu_eval.suite","--root",str(root),"--output",str(output),
                        "--backend","native","--workers",str(workers),"--max-jobs","3","--max-hours","0.5"],
                       env=env,cwd=root,log_name=f"benchmark_{workers}.log")
        verified=json.loads((output/"verification.json").read_text(encoding="utf-8"))
        if not verified["passed"] or verified["verified_games"]!=6:raise ValueError("Benchmark pair replay failed")
        measurements.append(dict(workers=workers,seconds=result["seconds"],verified_games=6))
    best=min(measurements,key=lambda row:row["seconds"])
    write(WORK/"concurrency_benchmark.json",dict(measurements=measurements,selected_workers=best["workers"],
                                              unit="same_3_pairs_including_replay_and_startup"))
    output=WORK/"evaluation"
    resume=os.environ.get("DANKS_CPU_RESUME")
    if resume:
        source=Path(resume).resolve(strict=True)
        if not source.is_relative_to(input_root.resolve()):raise ValueError("Resume must be a bound Kaggle input")
        if source.is_symlink():raise ValueError("Resume symlinks are unsupported")
        shutil.copytree(source,output,symlinks=False)
    remaining=10.25-(time.monotonic()-started)/3600
    if remaining<=0.25:raise RuntimeError("Setup exhausted the session budget")
    args=[sys.executable,"-m","cpu_eval.suite","--root",str(root),"--output",str(output),"--backend","native",
          "--workers",str(best["workers"]),"--max-hours",str(remaining),"--heartbeat-seconds","30"]
    if resume:args.append("--resume")
    command(args,env=env,cwd=root,log_name="evaluation.log")
    result=json.loads((output/"summary.json").read_text(encoding="utf-8"))
    tribute_delivery=None
    tribute_cfg=config.get("tribute_eval")
    if config.get("schema")=="danks_cpu_phase2_eval_v1" and isinstance(tribute_cfg,dict):
        rem_tribute=10.25-(time.monotonic()-started)/3600
        if rem_tribute>0.25:
            t_hours=min(rem_tribute,float(tribute_cfg.get("max_hours",2.5)))
            t_out=WORK/"tribute_eval"
            try:
                command([sys.executable,"-m","cpu_eval.tribute_eval","--root",str(root),
                         "--output",str(t_out),"--backend","native","--workers",str(best["workers"]),
                         "--num-seeds",str(int(tribute_cfg.get("num_seeds",8))),
                         "--rounds-per-segment",str(int(tribute_cfg.get("rounds_per_segment",3))),
                         "--max-hours",str(t_hours)],env=env,cwd=root,log_name="tribute_eval.log")
                if (t_out/"tribute_eval.json").is_file():
                    t_sum=json.loads((t_out/"tribute_eval.json").read_text(encoding="utf-8"))
                    tribute_delivery=dict(
                        status="complete" if t_sum.get("complete") else "partial",
                        completed_segments=t_sum.get("completed_segments"),
                        planned_segments=t_sum.get("planned_segments"),
                        overall_win_rate=t_sum.get("overall",{}).get("p2_win_rate"),
                        overall_mean_grade=t_sum.get("overall",{}).get("p2_mean_grade"),
                        any_tribute_win_rate=t_sum.get("any_tribute",{}).get("p2_win_rate"),
                        any_tribute_mean_grade=t_sum.get("any_tribute",{}).get("p2_mean_grade"),
                    )
            except Exception as exc:
                note("tribute_eval_error",error=str(exc))
                tribute_delivery=dict(status="error",error=str(exc))
    write(WORK/"delivery.json",dict(status="complete" if result["complete"] else "partial",
               gpu=False,tpu=False,verified_games=result["verified_games"],planned_games=result["planned_games"],
               payload_sha256=PAYLOAD_SHA256,selected_workers=best["workers"],seconds=time.monotonic()-started,
               tribute_eval=tribute_delivery))
    note("evaluation_saved",verified_games=result["verified_games"],planned_games=result["planned_games"],complete=result["complete"])


if __name__=="__main__":
    try:main()
    except Exception:
        if "WORK" in globals():write(WORK/"entry_failure.json",dict(error=traceback.format_exc()))
        raise
    finally:
        if "WORK" in globals() and WORK.exists():
            archive=WORK.parent/globals().get("RESULTS_ARCHIVE_NAME","danks-cpu-evaluation-results.zip")
            with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as zipped:
                for folder in ("evaluation","preflight","tribute_eval"):
                    for path in (WORK/folder).rglob("*"):
                        if path.is_file():zipped.write(path,str(path.relative_to(WORK)))
                for path in WORK.iterdir():
                    if path.is_file():zipped.write(path,path.name)
            note("results_archive",path=str(archive),bytes=archive.stat().st_size)
