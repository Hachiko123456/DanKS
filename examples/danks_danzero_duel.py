"""Paired CPU DanKS/DanZero evaluation without changing the FableDan run."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import importlib
import multiprocessing
import os
from pathlib import Path
import platform
import random
import statistics
import time
import traceback
import math

import danks_fabledan_duel as common

sha256_file = common.sha256_file
save_json = common.save_json
load_json = common.load_json
generate_cases = common.generate_cases
observation_hash = common.observation_hash
DANKS_SHA = common.DANKS_SHA
DANZERO_SHA = "a6f132e50e205709c0efdb1b550d935c5bfc313b21726b0e70e300b6cd7ea1a3"
_CONFIG = None
_MANIFEST_SHA = None
_AGENTS = {}


def danzero_config(config):
    root = Path(config["referee_source"]).resolve(strict=True)
    path = Path(config["danzero_checkpoint"])
    path = (path if path.is_absolute() else root / path).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("DanZero checkpoint must stay under the configured referee root")
    if sha256_file(path) != DANZERO_SHA:
        raise ValueError("DanZero checkpoint SHA256 mismatch")
    return {"sources": {"rlcard": {"path": str(root)}},
            "diagnostic_danzero": {"path": str(path), "sha256": DANZERO_SHA},
            "match": {"device": "cpu"}}


def source_identity(config):
    from evalsuite.danzero_adapter import provenance
    root = Path(__file__).resolve().parents[1]
    arena = Path(config["arena_source"]).resolve()
    danks_files = [Path(__file__), Path(common.__file__), root/"examples/danks_arena_adapter.py"]
    danks_files += list((root/"versions/v3/DanKS").rglob("*.py"))
    arena_files = [arena/name for name in (
        "src/guandan_arena/__init__.py", "src/guandan_arena/protocol.py",
        "src/guandan_arena/engine.py", "evalsuite/__init__.py", "evalsuite/danzero_adapter.py")]
    return {"danks": {str(p.relative_to(root)): sha256_file(p) for p in sorted(danks_files)},
            "arena": {str(p.relative_to(arena)): sha256_file(p) for p in sorted(arena_files)},
            "referee": {str(p.relative_to(Path(config["referee_source"]))): sha256_file(p)
                        for p in sorted((Path(config["referee_source"])/"guandan_rlcard/game").rglob("*.py"))},
            "danzero_native": provenance(danzero_config(config))}


def runtime_identity():
    import numpy as np
    import torch
    from DanKS.retrieval import native_actor_core, native_cover
    return dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                hash_seed=os.environ.get("PYTHONHASHSEED"), numeric_threads=torch.get_num_threads(),
                native_cover=native_cover.available(), native_actor_core=native_actor_core.available(),
                retrieval_environment={key: os.environ.get(key) for key in
                                       ("DANKS_BREAK_PROFILE", "DANKS_BREAK_GROUP_WEIGHT")})


def manifest_for(config, cases):
    from guandan_arena.protocol import PROTOCOL
    if sha256_file(config["danks_checkpoint"]) != DANKS_SHA:
        raise ValueError("DanKS checkpoint SHA256 mismatch")
    danzero_config(config)
    return dict(protocol=PROTOCOL, models=["DanKS-Train-v0.1.1", "DanZero-bundled-Q567"],
                cases=cases, pairs=len(cases), games=len(cases)*2,
                danks_sha256=DANKS_SHA, danzero_sha256=DANZERO_SHA,
                source_files=source_identity(config), runtime=runtime_identity(),
                config=config, case_source_sha256=sha256_file(config["case_manifest"]))


def initialize_worker(config, manifest_sha):
    global _CONFIG, _MANIFEST_SHA, _AGENTS
    common._fixed_environment()
    _CONFIG, _MANIFEST_SHA, _AGENTS = config, manifest_sha, {}
    for name, root in (("guandan_arena", config["arena_source"]),
                       ("evalsuite", config["arena_source"]),
                       ("guandan_rlcard", config["referee_source"]),
                       ("DanKS", Path(__file__).resolve().parents[1]/"versions/v3")):
        common._assert_import(importlib.import_module(name), root)


def _agent(name, seat):
    key = name, seat
    if key not in _AGENTS:
        if name == "danks":
            from danks_arena_adapter import DanKSArenaAgent
            result = DanKSArenaAgent(_CONFIG["danks_checkpoint"], seat,
                                     expected_sha256=DANKS_SHA, max_partitions=_CONFIG["max_partitions"])
        elif name == "danzero":
            from evalsuite.danzero_adapter import DanZeroDiagnosticAgent
            result = DanZeroDiagnosticAgent(danzero_config(_CONFIG), seat)
        else:
            raise ValueError("Unknown model")
        _AGENTS[key] = result
    return _AGENTS[key]


def run_game(case_data, leg, output):
    import numpy as np
    import torch
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import AgentContext, Case, stable_seed
    case = Case.from_dict(case_data)
    game_id = case.pair_id*2+leg
    seed = stable_seed(_CONFIG["seed"], "decision", case.pair_id, leg)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    agents = []
    for seat in range(4):
        name = "danks" if seat % 2 == leg else "danzero"
        agent = _agent(name, seat)
        agent.reset(AgentContext(seat, name, seed, case.level, case.pair_id, leg))
        agents.append(agent)
    engine = SingleDealEngine(case, _CONFIG["max_steps"])
    decisions = []
    started = time.perf_counter()
    while not engine.is_over():
        observation = engine.observe()
        name = "danks" if observation.seat % 2 == leg else "danzero"
        agent = agents[observation.seat]
        before = time.perf_counter()
        selected = agent.act(observation) if observation.hand else None
        elapsed = time.perf_counter()-before
        if observation.hand and (type(selected) is not int or selected not in {a.action_id for a in observation.actions}):
            raise ValueError(f"Illegal {name} action {selected!r}")
        row = dict(seat=observation.seat, action_id=selected, model=name,
                   observation_sha256=observation_hash(observation), seconds=elapsed)
        if observation.hand:
            if name == "danks":
                row["diagnostics"] = dict(agent.last_diagnostics)
            else:
                row["diagnostics"] = dict(legal_count=len(observation.actions),
                                           q_calls=agent._action.calls, native_index=agent._action.index,
                                           action_id=selected, inference_version=agent.inference_version)
        decisions.append(row)
        engine.step(selected)
        if len(decisions) % 10 == 0:
            save_json(Path(output)/"progress"/f"{game_id:04d}.json",
                      dict(game_id=game_id, steps=len(decisions), level=case.level,
                           elapsed_sec=time.perf_counter()-started,
                           public_counts=list(observation.public_state["num_cards_left"])))
    record = dict(game_id=game_id, pair_id=case.pair_id, leg=leg, danks_team=leg,
                  manifest_sha256=_MANIFEST_SHA, case=case_data, decisions=decisions,
                  result=engine.result(), seconds=time.perf_counter()-started)
    save_json(Path(output)/"games"/f"{game_id:04d}.json", record)
    return dict(game_id=game_id, level=case.level,
                winner="danks" if record["result"]["winner_team"] == leg else "danzero",
                danks_score=record["result"]["team_scores"][leg],
                steps=record["result"]["steps"], seconds=record["seconds"])


def run_guarded(case, leg, output):
    try:
        return run_game(case, leg, output)
    except Exception:
        save_json(Path(output)/"errors"/f"{case['pair_id']*2+leg:04d}.json",
                  dict(pair_id=case["pair_id"], leg=leg, error=traceback.format_exc()))
        raise


def verify_record(record, case_data, max_steps):
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import Case
    if record["case"] != case_data or record["pair_id"] != case_data["pair_id"]:
        raise ValueError("Game case mismatch")
    leg = record["leg"]
    if type(leg) is not int or leg not in (0,1) or record["game_id"] != case_data["pair_id"]*2+leg or record["danks_team"] != leg:
        raise ValueError("Game identity/team mismatch")
    engine = SingleDealEngine(Case.from_dict(case_data), max_steps)
    for row in record["decisions"]:
        if engine.is_over():
            raise ValueError("Actions after terminal state")
        obs = engine.observe()
        if obs.seat != row["seat"] or observation_hash(obs) != row["observation_sha256"]:
            raise ValueError("Replay observation mismatch")
        expected = "danks" if obs.seat % 2 == leg else "danzero"
        if row["model"] != expected:
            raise ValueError("Wrong model identity")
        selected = row["action_id"]
        if obs.hand and (type(selected) is not int or selected not in {a.action_id for a in obs.actions}):
            raise ValueError("Illegal saved action")
        if not math.isfinite(row["seconds"]) or row["seconds"] < 0:
            raise ValueError("Invalid decision time")
        if obs.hand:
            diag = row["diagnostics"]
            if diag["action_id"] != selected:
                raise ValueError("Diagnostics action mismatch")
            if expected == "danks":
                if diag["candidate_action_ids"][diag["slot"]] != selected or not all(math.isfinite(x) for x in diag["logits"]):
                    raise ValueError("DanKS candidate evidence mismatch")
            elif len(obs.actions) > 1:
                index = diag["native_index"]
                if (diag["legal_count"] != len(obs.actions) or diag["q_calls"] != 1
                        or type(index) is not int or index not in range(len(obs.actions))
                        or obs.actions[index].action_id != selected):
                    raise ValueError("DanZero native Q evidence mismatch")
            elif diag["q_calls"] != 0 or diag["native_index"] is not None:
                raise ValueError("DanZero single-candidate evidence mismatch")
        engine.step(selected)
    if not engine.is_over():
        raise ValueError("Incomplete game")
    result = engine.result()
    if common._plain(result) != record["result"]:
        raise ValueError("Replayed result mismatch")
    order = result["finish_order"]
    if sorted(order) != list(range(4)):
        raise ValueError("Invalid finish order")
    winner = order[0] % 2
    partner_place = next(i for i,p in enumerate(order,1) if i>1 and p%2==winner)
    gain = {2:3,3:2,4:1}[partner_place]
    if result["winner_team"] != winner or result["team_scores"] != [gain if t==winner else -gain for t in (0,1)]:
        raise ValueError("Independent team scoring mismatch")
    return result["steps"]


def summarize(records, planned):
    wins = sum(r["result"]["winner_team"] == r["danks_team"] for r in records)
    scores = [r["result"]["team_scores"][r["danks_team"]] for r in records]
    pairs, by_level = {}, {}
    timing = {"danks": [], "danzero": []}
    q_checked = 0
    for r in records:
        pairs.setdefault(r["pair_id"], []).append(r)
        level = by_level.setdefault(r["case"]["level"], dict(games=0,danks_wins=0,danks_score=0))
        level["games"] += 1
        level["danks_wins"] += int(r["result"]["winner_team"] == r["danks_team"])
        level["danks_score"] += r["result"]["team_scores"][r["danks_team"]]
        for d in r["decisions"]:
            if d["model"] not in timing:
                raise ValueError("Unknown model in decision record")
            if d["action_id"] is not None:
                timing[d["model"]].append(d["seconds"])
                if d["model"] == "danzero" and d.get("diagnostics", {}).get("q_calls") == 1:
                    q_checked += 1
    complete = [rs for rs in pairs.values() if len(rs)==2 and {r["leg"] for r in rs}=={0,1}]
    pair_wins = [sum(r["result"]["winner_team"]==r["danks_team"] for r in rs)/2 for rs in complete]
    pair_scores = [sum(r["result"]["team_scores"][r["danks_team"]] for r in rs)/2 for rs in complete]
    timings = {}
    for name, values in timing.items():
        values.sort()
        timings[name] = dict(decisions=len(values), mean_sec=statistics.mean(values) if values else None,
                             median_sec=statistics.median(values) if values else None,
                             p95_sec=values[min(len(values)-1,int(len(values)*0.95))] if values else None,
                             max_sec=max(values) if values else None)
    return dict(planned_games=planned, completed_games=len(records), complete_pairs=len(complete),
                danks_wins=wins, danzero_wins=len(records)-wins,
                danks_win_rate=wins/len(records) if records else None,
                danks_total_levels=sum(scores), danks_mean_levels=statistics.mean(scores) if scores else None,
                paired_bootstrap_win_rate_ci95=common._bootstrap_ci(pair_wins),
                paired_bootstrap_mean_levels_ci95=common._bootstrap_ci(pair_scores),
                replayed_steps=sum(r["result"]["steps"] for r in records), by_level=by_level,
                inference_timing=timings, danzero_multicandidate_q_checked=q_checked,
                complete=len(records)==planned, limitation="Exploratory paired single-deal CPU results; no tribute or upgrade match.")


def _records(output):
    return [load_json(p) for p in sorted((Path(output)/"games").glob("*.json"))]


def verify_run(output, allow_partial=False):
    from guandan_arena.protocol import canonical_hash
    output = Path(output); manifest = load_json(output/"manifest.json")
    common._fixed_environment()
    initialize_worker(manifest["config"], canonical_hash(manifest))
    if manifest_for(manifest["config"], manifest["cases"]) != manifest:
        raise ValueError("Source/weight/runtime identity differs from manifest")
    records = _records(output); seen = set(); steps = 0
    for r in records:
        if r["game_id"] in seen or r["manifest_sha256"] != canonical_hash(manifest):
            raise ValueError("Duplicate game or wrong manifest binding")
        seen.add(r["game_id"])
        if type(r["pair_id"]) is not int or r["pair_id"] not in range(len(manifest["cases"])):
            raise ValueError("Case outside plan")
        steps += verify_record(r,manifest["cases"][r["pair_id"]],manifest["config"]["max_steps"])
    if not allow_partial and len(records) != manifest["games"]:
        raise ValueError("Not all planned games completed")
    summary = summarize(records,manifest["games"])
    save_json(output/"summary.json",summary)
    save_json(output/"verification.json",dict(passed=True,complete=summary["complete"],verified_games=len(records),
                                              verified_steps=steps,checked_at=datetime.now(timezone.utc).isoformat()))
    print(__import__("json").dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


def run(args):
    from guandan_arena.protocol import PROTOCOL, canonical_hash
    common._fixed_environment()
    source = load_json(args.case_manifest)
    if source["protocol"] != PROTOCOL:
        raise ValueError("Case source uses a different referee protocol")
    if args.pairs<1 or args.pairs>len(source["cases"]) or args.max_games<0:
        raise ValueError("Invalid number of pairs/games")
    cases = source["cases"][:args.pairs]
    checkpoint = args.danks_checkpoint or source["config"]["danks_checkpoint"]
    config = {key:str(Path(value).resolve()) for key,value in dict(
        arena_source=args.arena_source, referee_source=args.referee_source,
        danks_checkpoint=checkpoint,danzero_checkpoint=args.danzero_checkpoint,case_manifest=args.case_manifest).items()}
    config.update(seed=source["seed"],max_steps=1000,max_partitions=8)
    manifest = manifest_for(config,cases); output=Path(args.output).resolve()
    if (output/"manifest.json").exists():
        if not args.resume or load_json(output/"manifest.json") != manifest:
            raise ValueError("Existing output requires --resume and identical identity")
        verify_run(output,allow_partial=True)
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output directory must be empty")
        save_json(output/"manifest.json",manifest)
    done = {r["game_id"] for r in _records(output)}
    jobs = [(c,leg) for c in cases for leg in (0,1) if c["pair_id"]*2+leg not in done]
    if args.max_games: jobs=jobs[:args.max_games]
    digest=canonical_hash(manifest)
    if args.workers==1:
        initialize_worker(config,digest)
        for case,leg in jobs:
            print("GAME_COMPLETE",run_guarded(case,leg,str(output)),flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker,initargs=(config,digest)) as pool:
            pending=[pool.submit(run_guarded,c,leg,str(output)) for c,leg in jobs]
            for future in as_completed(pending):
                try: result=future.result()
                except Exception:
                    for other in pending:other.cancel()
                    raise
                print("GAME_COMPLETE",result,flush=True)
    return verify_run(output,allow_partial=bool(args.max_games))


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest="command",required=True)
    match=sub.add_parser("run")
    match.add_argument("--arena-source",default=r"D:\project\guandan-arena")
    match.add_argument("--referee-source",default=r"D:\project\rlcard-guandan")
    match.add_argument("--danzero-checkpoint",default=r"D:\project\rlcard-guandan\guandan_rlcard\baselines\danzero\q_network.ckpt")
    match.add_argument("--danks-checkpoint")
    match.add_argument("--case-manifest",default="runs/danks_v011_vs_fabledan_40_20261119/manifest.json")
    match.add_argument("--pairs",type=int,default=20);match.add_argument("--workers",type=int,choices=(1,2,3,4),default=2)
    match.add_argument("--output",required=True);match.add_argument("--resume",action="store_true")
    match.add_argument("--max-games",type=int,default=0)
    verify=sub.add_parser("verify");verify.add_argument("--output",required=True);verify.add_argument("--allow-partial",action="store_true")
    args=parser.parse_args()
    if args.command=="run":run(args)
    else:verify_run(args.output,args.allow_partial)


if __name__=="__main__":
    main()
