"""Run and independently replay paired DanKS/FableDan single-deal matches.

Set PYTHONHASHSEED=0 and configure source roots in PYTHONPATH before launch.
External FableDan, arena and referee sources remain read-only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import random
import sys
import time
import traceback


DANKS_SHA = "91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08"
FABLE_SHA = "86570527c988026f74e21e84bf2f50876ede1d38c962d196e444115cf3571310"
_CONFIG = None
_AGENTS = {}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _fixed_environment():
    if os.environ.get("PYTHONHASHSEED") != "0" or sys.flags.hash_randomization:
        raise RuntimeError("Launch Python with PYTHONHASHSEED=0")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    import torch
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def generate_cases(pairs, seed):
    from guandan_arena.protocol import Case, PROTOCOL, RANKS, stable_seed
    if type(pairs) is not int or pairs < 1:
        raise ValueError("pairs must be a positive integer")
    cases = []
    for pair_id in range(pairs):
        case_seed = stable_seed(PROTOCOL, "danks-fabledan", seed, pair_id)
        deck = list(range(108))
        random.Random(case_seed).shuffle(deck)
        cases.append(_plain(Case(pair_id, RANKS[pair_id % len(RANKS)], pair_id % 4,
                                 tuple(tuple(deck[seat * 27:(seat + 1) * 27]) for seat in range(4)),
                                 case_seed).to_dict()))
    return cases


def source_identity(config):
    roots = {
        "danks": Path(__file__).resolve().parents[1],
        "arena": Path(config["arena_source"]).resolve() / "src/guandan_arena",
        "fabledan": Path(config["fable_source"]).resolve() / "fabledan",
        "referee": Path(config["referee_source"]).resolve() / "guandan_rlcard/game",
    }
    result = {}
    for label, root in roots.items():
        if label == "danks":
            files = [Path(__file__), root / "examples/danks_arena_adapter.py"]
            files += list((root / "versions/v3/DanKS").rglob("*.py"))
        elif label == "arena":
            files = [root / name for name in ("__init__.py", "protocol.py", "engine.py",
                                               "agents/__init__.py", "agents/fabledan.py")]
        elif label == "fabledan":
            files = [root / name for name in ("__init__.py", "cards.py", "combos.py", "encode.py", "model_np.py")]
        else:
            files = list(root.rglob("*.py"))
        result[label] = {str(path.relative_to(root)): sha256_file(path) for path in sorted(files)}
    return result


def manifest_for(config, cases):
    from guandan_arena.protocol import PROTOCOL
    assert sha256_file(config["danks_checkpoint"]) == DANKS_SHA, "DanKS checkpoint hash mismatch"
    assert sha256_file(config["fable_weights"]) == FABLE_SHA, "FableDan weight hash mismatch"
    return dict(protocol=PROTOCOL, models=["DanKS-Train-v0.1.1", "FableDan-native-numpy"],
                seed=config["seed"], pairs=len(cases), games=2 * len(cases),
                danks_sha256=DANKS_SHA, fabledan_sha256=FABLE_SHA,
                max_steps=config["max_steps"], max_partitions=config["max_partitions"],
                source_files=source_identity(config), cases=cases,
                python=platform.python_version(), numeric_threads=1,
                hash_seed="0", config=config)


def _assert_import(module, root):
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise RuntimeError(f"Import {module.__name__} came from an unexpected source: {path}")


def initialize_worker(config):
    global _CONFIG, _AGENTS
    _fixed_environment()
    _CONFIG, _AGENTS = config, {}
    for name, root in (("guandan_arena", config["arena_source"]),
                       ("guandan_rlcard", config["referee_source"]),
                       ("fabledan", config["fable_source"]),
                       ("DanKS", Path(__file__).resolve().parents[1] / "versions/v3")):
        _assert_import(importlib.import_module(name), root)


def _agent(model, seat):
    key = model, seat
    if key not in _AGENTS:
        if model == "danks":
            from danks_arena_adapter import DanKSArenaAgent
            instance = DanKSArenaAgent(_CONFIG["danks_checkpoint"], seat,
                                      expected_sha256=DANKS_SHA,
                                      max_partitions=_CONFIG["max_partitions"])
        else:
            from guandan_arena.agents.fabledan import FableDanAgent
            instance = FableDanAgent({"sources": {"fabledan": {"path": _CONFIG["fable_source"]}},
                                     "weights": {"fabledan": {"path": _CONFIG["fable_weights"], "sha256": FABLE_SHA}},
                                     "match": {"device": "cpu"}}, seat)
        _AGENTS[key] = instance
    return _AGENTS[key]


def observation_hash(observation):
    from guandan_arena.protocol import canonical_hash
    return canonical_hash(dict(seat=observation.seat, level=observation.level,
                               hand=observation.hand,
                               actions=[action.to_dict() for action in observation.actions],
                               trace=observation.public_state["trace"],
                               counts=observation.public_state["num_cards_left"],
                               finished=observation.public_state["finished_players"],
                               greater=observation.public_state["greaterAction"],
                               owner=observation.public_state["greaterPos"]))


def run_game(case_data, leg, output):
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import AgentContext, Case, stable_seed
    import numpy as np
    import torch
    case = Case.from_dict(case_data)
    game_id = case.pair_id * 2 + leg
    seed = stable_seed(_CONFIG["seed"], "decision", case.pair_id, leg)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    agents = []
    for seat in range(4):
        model = "danks" if seat % 2 == leg else "fabledan"
        agent = _agent(model, seat)
        agent.reset(AgentContext(seat, model, seed, case.level, case.pair_id, leg))
        agents.append(agent)
    engine = SingleDealEngine(case, max_steps=_CONFIG["max_steps"])
    decisions = []
    started = time.perf_counter()
    while not engine.is_over():
        observation = engine.observe()
        before = time.perf_counter()
        selected = agents[observation.seat].act(observation) if observation.hand else None
        elapsed = time.perf_counter() - before
        if observation.hand and (type(selected) is not int or selected not in {a.action_id for a in observation.actions}):
            raise ValueError(f"Illegal action {selected!r} in game {game_id}")
        decision = dict(seat=observation.seat, action_id=selected,
                        observation_sha256=observation_hash(observation), seconds=elapsed,
                        model="danks" if observation.seat % 2 == leg else "fabledan")
        if observation.hand and decision["model"] == "danks":
            decision["diagnostics"] = dict(agents[observation.seat].last_diagnostics)
        decisions.append(decision)
        engine.step(selected)
        if len(decisions) % 10 == 0:
            save_json(Path(output) / "progress" / f"{game_id:04d}.json",
                      dict(game_id=game_id, steps=len(decisions), elapsed_sec=time.perf_counter() - started,
                           level=case.level, public_counts=list(observation.public_state["num_cards_left"])))
    result = engine.result()
    record = dict(game_id=game_id, pair_id=case.pair_id, leg=leg, danks_team=leg,
                  case=case_data, result=result, decisions=decisions,
                  seconds=time.perf_counter() - started)
    save_json(Path(output) / "games" / f"{game_id:04d}.json", record)
    return dict(game_id=game_id, level=case.level, winner="danks" if result["winner_team"] == leg else "fabledan",
                danks_score=result["team_scores"][leg], steps=result["steps"], seconds=record["seconds"])


def run_guarded(case_data, leg, output):
    try:
        return run_game(case_data, leg, output)
    except Exception:
        save_json(Path(output) / "errors" / f"{case_data['pair_id']*2+leg:04d}.json",
                  dict(pair_id=case_data["pair_id"], leg=leg, error=traceback.format_exc()))
        raise


def _plain(value):
    return json.loads(json.dumps(value, allow_nan=False))


def verify_record(record, case_data, max_steps):
    """Replay every action without calling either model, then recompute scores."""
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import Case
    if record["case"] != case_data or record["pair_id"] != case_data["pair_id"]:
        raise ValueError("Game record case mismatch")
    leg = record["leg"]
    if leg not in (0, 1) or record["game_id"] != case_data["pair_id"] * 2 + leg or record["danks_team"] != leg:
        raise ValueError("Game identity or team assignment mismatch")
    engine = SingleDealEngine(Case.from_dict(case_data), max_steps=max_steps)
    for decision in record["decisions"]:
        if engine.is_over():
            raise ValueError("Saved actions continue beyond terminal state")
        observation = engine.observe()
        if observation.seat != decision["seat"] or observation_hash(observation) != decision["observation_sha256"]:
            raise ValueError("Replay observation mismatch")
        expected_model = "danks" if observation.seat % 2 == leg else "fabledan"
        if decision["model"] != expected_model:
            raise ValueError("Saved decision has the wrong model assignment")
        selected = decision["action_id"]
        if observation.hand and (type(selected) is not int or selected not in {action.action_id for action in observation.actions}):
            raise ValueError("Saved action ID is illegal")
        if not math.isfinite(decision["seconds"]) or decision["seconds"] < 0:
            raise ValueError("Invalid decision duration")
        if observation.hand and expected_model == "danks":
            diagnostics = decision["diagnostics"]
            if (diagnostics["action_id"] != selected
                    or diagnostics["candidate_action_ids"][diagnostics["slot"]] != selected
                    or not all(math.isfinite(x) for x in diagnostics["logits"])):
                raise ValueError("DanKS candidate evidence disagrees with chosen action")
        engine.step(selected)
    if not engine.is_over():
        raise ValueError("Saved game is incomplete")
    result = engine.result()
    if _plain(result) != record["result"]:
        raise ValueError("Replayed terminal result or action log mismatch")
    order = result["finish_order"]
    if sorted(order) != list(range(4)):
        raise ValueError("Finish order is not a permutation of all seats")
    winner = order[0] % 2
    partner_place = next(i for i, seat in enumerate(order, 1) if i > 1 and seat % 2 == winner)
    gain = 5 - partner_place
    scores = [gain if team == winner else -gain for team in range(2)]
    if winner != result["winner_team"] or scores != result["team_scores"]:
        raise ValueError("Independent team scoring disagrees with referee")
    return result["steps"]


def _bootstrap_ci(values, seed=20261119):
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(sum(values[rng.randrange(len(values))] for _ in values) / len(values) for _ in range(10000))
    return [means[250], means[9749]]


def summarize(records, planned):
    wins = sum(r["result"]["winner_team"] == r["danks_team"] for r in records)
    scores = [r["result"]["team_scores"][r["danks_team"]] for r in records]
    pairs = {}
    by_level = {}
    times = {"danks": [], "fabledan": []}
    for record in records:
        pairs.setdefault(record["pair_id"], []).append(record)
        level = by_level.setdefault(record["case"]["level"], dict(games=0, danks_wins=0, danks_score=0))
        level["games"] += 1
        level["danks_wins"] += int(record["result"]["winner_team"] == record["danks_team"])
        level["danks_score"] += record["result"]["team_scores"][record["danks_team"]]
        for decision in record["decisions"]:
            if decision["action_id"] is not None:
                times[decision["model"]].append(decision["seconds"])
    complete_pairs = [p for p in pairs.values() if len(p) == 2 and {r["leg"] for r in p} == {0, 1}]
    pair_win = [sum(r["result"]["winner_team"] == r["danks_team"] for r in p) / 2 for p in complete_pairs]
    pair_score = [sum(r["result"]["team_scores"][r["danks_team"]] for r in p) / 2 for p in complete_pairs]
    timing = {}
    for name, values in times.items():
        values.sort()
        timing[name] = dict(decisions=len(values), mean_sec=sum(values) / len(values) if values else None,
                            p95_sec=values[min(len(values)-1, int(len(values)*0.95))] if values else None,
                            max_sec=max(values) if values else None)
    return dict(planned_games=planned, completed_games=len(records), complete_pairs=len(complete_pairs),
                danks_wins=wins, fabledan_wins=len(records)-wins,
                danks_win_rate=wins/len(records) if records else None,
                danks_total_levels=sum(scores), danks_mean_levels=sum(scores)/len(records) if records else None,
                paired_bootstrap_win_rate_ci95=_bootstrap_ci(pair_win),
                paired_bootstrap_mean_levels_ci95=_bootstrap_ci(pair_score),
                replayed_steps=sum(r["result"]["steps"] for r in records),
                by_level=by_level, inference_timing=timing,
                complete=len(records)==planned,
                limitation="Exploratory paired single-deal results; no tribute or upgrade match.")


def _records(output):
    return [load_json(path) for path in sorted((Path(output)/"games").glob("*.json"))]


def verify_run(output, allow_partial=False):
    output = Path(output)
    manifest = load_json(output/"manifest.json")
    _fixed_environment()
    initialize_worker(manifest["config"])
    if manifest_for(manifest["config"], manifest["cases"]) != manifest:
        raise ValueError("Current source/weight identity differs from manifest")
    records = _records(output)
    seen = set()
    steps = 0
    for record in records:
        if record["game_id"] in seen:
            raise ValueError("Duplicate game ID")
        seen.add(record["game_id"])
        pair = record["pair_id"]
        if pair not in range(len(manifest["cases"])):
            raise ValueError("Game case is outside the plan")
        steps += verify_record(record, manifest["cases"][pair], manifest["max_steps"])
    if not allow_partial and len(records) != manifest["games"]:
        raise ValueError(f"Expected {manifest['games']} games, found {len(records)}")
    summary = summarize(records, manifest["games"])
    save_json(output/"summary.json", summary)
    save_json(output/"verification.json", dict(verified_games=len(records), verified_steps=steps,
                                               passed=True, complete=summary["complete"],
                                               checked_at=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def run(args):
    if args.max_games < 0 or args.max_steps < 1 or args.max_partitions < 1:
        raise ValueError("Invalid game budget, step limit or retrieval configuration")
    _fixed_environment()
    output = Path(args.output).resolve()
    config = {name: str(Path(getattr(args, name)).resolve()) for name in
              ("arena_source", "fable_source", "referee_source", "danks_checkpoint", "fable_weights")}
    config.update(seed=args.seed, max_steps=args.max_steps, max_partitions=args.max_partitions)
    cases = generate_cases(args.pairs, args.seed)
    manifest = manifest_for(config, cases)
    if (output/"manifest.json").exists():
        if not args.resume or load_json(output/"manifest.json") != manifest:
            raise ValueError("Existing output requires --resume and an identical manifest")
        verify_run(output, allow_partial=True)
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Output directory must be empty")
        save_json(output/"manifest.json", manifest)
    completed = {r["game_id"] for r in _records(output)}
    jobs = [(case, leg) for case in cases for leg in (0, 1) if case["pair_id"]*2+leg not in completed]
    if args.max_games:
        jobs = jobs[:args.max_games]
    if args.workers == 1:
        initialize_worker(config)
        for case, leg in jobs:
            print("GAME_COMPLETE", json.dumps(run_guarded(case, leg, str(output))), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize_worker, initargs=(config,)) as pool:
            futures = {pool.submit(run_guarded, case, leg, str(output)): (case["pair_id"], leg) for case, leg in jobs}
            for future in as_completed(futures):
                try:
                    result = future.result()
                except Exception:
                    for pending in futures:
                        pending.cancel()
                    raise
                print("GAME_COMPLETE", json.dumps(result), flush=True)
    return verify_run(output, allow_partial=bool(args.max_games))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    match = sub.add_parser("run")
    match.add_argument("--arena-source", default=r"D:\project\guandan-arena")
    match.add_argument("--referee-source", default=r"D:\project\rlcard-guandan")
    match.add_argument("--fable-source", default=r"D:\project\FableDan")
    match.add_argument("--fable-weights", default=r"D:\project\FableDan\dist\fabledan_weights.npz")
    match.add_argument("--danks-checkpoint", required=True)
    match.add_argument("--output", required=True)
    match.add_argument("--pairs", type=int, default=20)
    match.add_argument("--seed", type=int, default=20261119)
    match.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=2)
    match.add_argument("--max-steps", type=int, default=1000)
    match.add_argument("--max-partitions", type=int, default=8)
    match.add_argument("--max-games", type=int, default=0, help="stop after this many new games for a pilot")
    match.add_argument("--resume", action="store_true")
    verify = sub.add_parser("verify")
    verify.add_argument("--output", required=True)
    verify.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        verify_run(args.output, allow_partial=args.allow_partial)


if __name__ == "__main__":
    main()
