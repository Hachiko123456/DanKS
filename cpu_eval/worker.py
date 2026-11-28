"""Frozen CPU agents, two-leg jobs, and inference-free evidence replay.

``initialize`` accepts a resolved configuration. ``verify_pair`` takes the
*result directory*, never a payload/source root; all receipt paths are relative
to that directory so a completed pair can be moved between Kaggle sessions.
"""
from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
import traceback

from . import common


_CONFIG = None
_BACKEND = None
_RUN_IDENTITY = None
_AGENTS = {}
_DANZERO_NETWORK = None
_WEIGHT_MODELS = frozenset({"danks", "fabledan", "danzero"})
_PRO_MODELS = frozenset({"danks_pro", "danks_p2"})
_MODELS = frozenset({"danks", "danks_pro", "danks_p2", "fabledan", "danzero"})
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}\Z")


def _plain(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _digest(value, label):
    if not isinstance(value, str) or _HASH.fullmatch(value) is None:
        raise ValueError(f"Invalid {label} SHA256")


def _duration(value, label):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid {label} seconds")


def _configure_backend(backend):
    """Select both kernels before any StructuralCandidateRanker is created."""
    if backend not in ("python", "native"):
        raise ValueError("backend must be 'python' or 'native'")
    cover = importlib.import_module("DanKS.retrieval.native_cover")
    actor = importlib.import_module("DanKS.retrieval.native_actor_core")
    if backend == "python":
        cover.danks_cover = None
        actor.danks_actor_core = None
    else:
        # A process may have performed a Python preflight before initialization.
        # Reload only the wrappers, restoring their actual installed extensions.
        os.environ["DANKS_DISABLE_NATIVE_ACTOR_CORE"] = "0"
        importlib.invalidate_caches()
        if cover.danks_cover is None:
            importlib.reload(cover)
        if actor.danks_actor_core is None:
            importlib.reload(actor)
        if not cover.available() or not actor.available():
            raise RuntimeError("Requested native backend requires both DanKS CPU kernels")
    if bool(cover.available()) != (backend == "native") or bool(actor.available()) != (backend == "native"):
        raise RuntimeError("DanKS backend configuration did not take effect")


def initialize(root, config, backend, run_identity):
    """Initialize one process; models are loaded lazily and cached per seat.

    Source roots are absolute strings, and each weight has an absolute ``path``
    and a lowercase ``sha256``. No source files or weights are written.
    """
    global _CONFIG, _BACKEND, _RUN_IDENTITY, _AGENTS, _DANZERO_NETWORK
    _CONFIG, _BACKEND, _RUN_IDENTITY = None, None, None
    _AGENTS, _DANZERO_NETWORK = {}, None
    _digest(run_identity, "run_identity")
    if backend not in ("python", "native"):
        raise ValueError("backend must be 'python' or 'native'")
    config = _plain(config)
    for key in ("max_steps", "max_partitions"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    required_weights = set(_WEIGHT_MODELS)
    if config.get("schema") == common.PHASE2_EVAL_SCHEMA or "danks_p2" in config.get("weights", {}):
        required_weights.add("danks_p2")
    for name in sorted(required_weights):
        entry = config["weights"][name]
        _digest(entry["sha256"], f"{name} weight")
        if common.sha256_file(entry["path"]) != entry["sha256"]:
            raise ValueError(f"{name} checkpoint SHA256 mismatch")
    if config.get("schema") in common.PRO_SCHEMAS or "danks_pro" in config:
        config["danks_pro"] = common.validate_danks_pro_config(config.get("danks_pro"))
    common.configure_cpu()
    common.configure_imports(root, config)
    _configure_backend(backend)
    _CONFIG, _BACKEND, _RUN_IDENTITY = config, backend, run_identity


def _require_initialized(run_identity=None):
    if _CONFIG is None:
        raise RuntimeError("initialize(root, config, backend, run_identity) is required")
    if run_identity is not None and run_identity != _RUN_IDENTITY:
        raise ValueError("run_identity differs from the initialized worker")


def _danzero_agent(seat):
    """Reuse the diagnostic agent's original reset/act and native Q path.

    Use its restricted array loader and checked Action for construction.
    Every seat owns its native history but shares one immutable Q network;
    the source's original inference and reset methods remain authoritative.
    """
    global _DANZERO_NETWORK
    import numpy as np
    import torch
    from evalsuite import danzero_adapter as adapter

    root = Path(_CONFIG["sources"]["rlcard"]).resolve(strict=True)
    entry = _CONFIG["weights"]["danzero"]
    with adapter._LOCK:
        native, actor, models = adapter._source_modules(root)
        if _DANZERO_NETWORK is None:
            raw = Path(entry["path"]).read_bytes()
            import hashlib
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError("DanZero checkpoint SHA256 mismatch")
            arrays = adapter._arrays(raw)
            with torch.random.fork_rng(devices=[]), torch.device("cpu"):
                network = models.MLPQNetwork(567).to("cpu")
            network.load_tf_weights(arrays)
            network.eval().requires_grad_(False)
            if any(not bool(torch.isfinite(t).all()) for t in network.state_dict().values()):
                raise ValueError("DanZero checkpoint contains non-finite tensors")
            _DANZERO_NETWORK = network
        action = actor.Action.__new__(actor.Action)
        action.model_q = _DANZERO_NETWORK
        checked = adapter._CheckedAction(action)
        agent = adapter.DanZeroDiagnosticAgent.__new__(adapter.DanZeroDiagnosticAgent)
        agent.seat, agent.device, agent._context = seat, "cpu", None
        original_factory = native.Action
        try:
            native.Action = lambda: checked
            agent._native = native.DanzeroAgent(seat, np.random.RandomState(0))
        finally:
            native.Action = original_factory
        if agent._native.action is not checked:
            raise RuntimeError("DanZero native constructor did not accept the frozen Q network")
        agent._module, agent._action = native, checked
    return agent


def _agent(name, seat):
    key = name, seat
    if key not in _AGENTS:
        weight_key = "danks" if name == "danks_pro" else name
        if weight_key not in _CONFIG["weights"]:
            raise ValueError(f"Unknown model: {name!r}")
        entry = _CONFIG["weights"][weight_key]
        if name == "danks":
            from danks_arena_adapter import DanKSArenaAgent
            agent = DanKSArenaAgent(entry["path"], seat, expected_sha256=entry["sha256"],
                                    max_partitions=_CONFIG["max_partitions"])
        elif name in _PRO_MODELS:
            pro_cfg = _CONFIG.get("danks_pro")
            if not isinstance(pro_cfg, dict):
                raise ValueError(f"danks_pro configuration is required for model {name!r}")
            from DanKS.retrieval.budget import RetrievalBudget
            from DanKSPro import PureExactConfig
            from danks_pro_arena_adapter import DanKSProArenaAgent
            budget = RetrievalBudget.realtime(time_budget_sec=float(pro_cfg["retrieval_time_budget_sec"]))
            pure_exact = PureExactConfig(
                enabled=bool(pro_cfg["pure_exact_enabled"]),
                max_total_remaining=int(pro_cfg["pure_exact_max_total_remaining"]),
                max_allocations=int(pro_cfg["pure_exact_max_allocations"]),
                time_budget_sec=float(pro_cfg["pure_exact_time_budget_sec"]),
                risk_mode=str(pro_cfg["pure_exact_risk_mode"]),
            )
            agent = DanKSProArenaAgent(
                entry["path"],
                seat,
                expected_sha256=entry["sha256"],
                max_partitions=_CONFIG["max_partitions"],
                budget=budget,
                break_profile=str(pro_cfg["break_profile"]),
                safe_gate_enabled=bool(pro_cfg["safe_gate_enabled"]),
                rules_enabled=bool(pro_cfg["rules_enabled"]),
                rules_time_budget_sec=pro_cfg["rules_time_budget_sec"],
                pure_exact_config=pure_exact,
                pro_enabled=True,
            )
        elif name == "fabledan":
            from guandan_arena.agents.fabledan import FableDanAgent
            agent = FableDanAgent({"sources": {"fabledan": {"path": _CONFIG["sources"]["fabledan"]}},
                                   "weights": {"fabledan": entry}, "match": {"device": "cpu"}}, seat)
        elif name == "danzero":
            agent = _danzero_agent(seat)
        else:
            raise ValueError(f"Unknown model: {name!r}")
        _AGENTS[key] = agent
    return _AGENTS[key]


def _job(job):
    from guandan_arena.protocol import Case
    job = _plain(job)
    if not isinstance(job.get("job_id"), str) or _JOB_ID.fullmatch(job["job_id"]) is None:
        raise ValueError("Invalid job_id")
    comparison = job.get("comparison")
    if (not isinstance(comparison, list) or len(comparison) != 2
            or any(not isinstance(name, str) or name not in _MODELS for name in comparison)
            or comparison[0] == comparison[1]):
        raise ValueError("comparison must contain two distinct supported model names")
    if type(job.get("seed")) is not int or type(job.get("seed_index")) is not int or job["seed_index"] < 0:
        raise ValueError("Invalid job seed or seed_index")
    case = Case.from_dict(job["case"])
    if _plain(case.to_dict()) != job["case"]:
        raise ValueError("Case contains unexpected fields")
    return {key: job[key] for key in ("job_id", "comparison", "case", "seed", "seed_index")}


def observation_hash(observation):
    """Bind the own hand, legal physical actions and every whitelisted public field."""
    from guandan_arena.engine import PUBLIC_STATE_KEYS
    public = {key: observation.public_state[key] for key in sorted(PUBLIC_STATE_KEYS)
              if key in observation.public_state}
    return common.canonical_hash(_plain(dict(seat=observation.seat, level=observation.level,
                                            hand=observation.hand, public_state=public,
                                            actions=[action.to_dict() for action in observation.actions])))


def _summary(observation):
    public = observation.public_state
    return _plain(dict(seat=observation.seat, level=observation.level,
                       hand_size=len(observation.hand), legal_action_count=len(observation.actions),
                       public_counts=public["num_cards_left"], trace_length=len(public["trace"]),
                       finished_players=public["finished_players"],
                       greaterPos=public["greaterPos"], greaterAction=public["greaterAction"]))


def _decision(agent, name, observation):
    """Capture real Q outputs, without replacing the upstream selection path."""
    q_values = []
    hook = None
    if name == "danzero":
        hook = agent._action.model_q.q.register_forward_hook(
            lambda module, inputs, output: q_values.append(output.detach().cpu().tolist()))
    before = time.perf_counter()
    try:
        selected = agent.act(observation)
    finally:
        if hook is not None:
            hook.remove()
    elapsed = time.perf_counter() - before
    if type(selected) is not int or selected not in {action.action_id for action in observation.actions}:
        raise ValueError(f"Illegal {name} action: {selected!r}")
    if name == "danks":
        diagnostics = _plain(agent.last_diagnostics)
    elif name in _PRO_MODELS:
        diagnostics = _plain(dict(
            agent.last_diagnostics,
            action_id=selected,
            inference_version=agent.inference_version,
        ))
    else:
        diagnostics = dict(action_id=selected, legal_count=len(observation.actions),
                           inference_version=agent.inference_version)
        if name == "danzero":
            diagnostics.update(q_calls=agent._action.calls, native_index=agent._action.index,
                               q_forward_calls=len(q_values), q_values=q_values[0] if q_values else [])
    return selected, elapsed, diagnostics


def _run_game(job, leg):
    import numpy as np
    import torch
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import AgentContext, Case, stable_seed

    case = Case.from_dict(job["case"])
    seed = stable_seed("cpu-pair-decision-v1", job["seed"], case.pair_id, leg)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    teams = {job["comparison"][0]: leg, job["comparison"][1]: 1 - leg}
    agents = []
    for seat in range(4):
        name = job["comparison"][0 if seat % 2 == leg else 1]
        agent = _agent(name, seat)
        agent.reset(AgentContext(seat, name, seed, case.level, case.pair_id, leg))
        agents.append(agent)
    engine = SingleDealEngine(case, max_steps=_CONFIG["max_steps"])
    decisions = []
    started = time.perf_counter()
    while not engine.is_over():
        obs = engine.observe()
        name = job["comparison"][0 if obs.seat % 2 == leg else 1]
        # Capture evidence before calling a model; only detached observations
        # cross this boundary, never the case, referee or other players' hands.
        digest, summary = observation_hash(obs), _summary(obs)
        if obs.hand:
            selected, seconds, diagnostics = _decision(agents[obs.seat], name, obs)
        else:
            selected, seconds, diagnostics = None, 0.0, None
        row = dict(seat=obs.seat, model=name, action_id=selected,
                   observation_sha256=digest, observation=summary, seconds=seconds)
        if diagnostics is not None:
            row["diagnostics"] = diagnostics
        decisions.append(row)
        engine.step(selected)
    return _plain(dict(**job, game_id=f"{job['job_id']}-leg{leg}", pair_id=case.pair_id,
                       leg=leg, teams=teams, decision_seed=seed, run_identity=_RUN_IDENTITY,
                       backend=_BACKEND, max_steps=_CONFIG["max_steps"],
                       decisions=decisions, result=engine.result(), seconds=time.perf_counter() - started))


def _check_diagnostics(row, obs):
    if not obs.hand:
        if row["action_id"] is not None or "diagnostics" in row:
            raise ValueError("Finished seat must have a null action and no inference evidence")
        return
    diag, selected = row["diagnostics"], row["action_id"]
    if type(diag.get("action_id")) is not int or diag["action_id"] != selected:
        raise ValueError("Diagnostics action mismatch")
    legal = [action.action_id for action in obs.actions]
    if row["model"] == "danks":
        ids, logits, slot = diag["candidate_action_ids"], diag["logits"], diag["slot"]
        if (not isinstance(ids, list) or not ids or len(ids) != len(set(ids))
                or any(type(i) is not int or i not in legal for i in ids)
                or diag["candidate_count"] != len(ids) or diag["legal_action_count"] != len(legal)
                or len(logits) != len(ids) or any(type(x) not in (int, float) or not math.isfinite(x) for x in logits)
                or type(slot) is not int or slot not in range(len(ids))
                or slot != logits.index(max(logits)) or ids[slot] != selected
                or type(diag["value"]) not in (int, float) or not math.isfinite(diag["value"])
                or diag["public_counts"] != [obs.public_state["num_cards_left"][(obs.seat + offset) % 4]
                                            for offset in range(4)]
                or diag["history_count"] != len(obs.public_state["trace"])):
            raise ValueError("DanKS candidate/logit evidence mismatch")
        _duration(diag["rank_sec"], "DanKS retrieval")
        _duration(diag["infer_sec"], "DanKS inference")
    elif row["model"] in _PRO_MODELS:
        ids = diag.get("candidate_action_ids")
        if (not isinstance(ids, list) or not ids or len(ids) != len(set(ids))
                or any(type(i) is not int or i not in legal for i in ids)
                or diag.get("candidate_count") != len(ids)
                or diag.get("legal_action_count") != len(legal)
                or not isinstance(diag.get("inference_version"), str)
                or type(diag.get("ppo_action")) is not int or diag["ppo_action"] not in ids
                or type(diag.get("rules_action")) is not int or diag["rules_action"] not in legal
                or type(diag.get("final_action")) is not int or diag["final_action"] != selected
                or type(diag.get("rules_applied")) is not bool
                or type(diag.get("endgame_applied")) is not bool
                or (not diag["rules_applied"] and diag["rules_action"] != diag["ppo_action"])
                or (not diag["endgame_applied"] and diag["final_action"] != diag["rules_action"])
                or type(diag.get("degradation_stage")) is not int or diag["degradation_stage"] not in (0, 1, 2)
                or type(diag.get("budget_hit")) is not bool
                or type(diag.get("safe_gate_masked_count")) is not int or diag["safe_gate_masked_count"] < 0
                or type(diag.get("endgame_worlds")) is not int or diag["endgame_worlds"] < 0
                or type(diag.get("endgame_nodes")) is not int or diag["endgame_nodes"] < 0
                or diag.get("public_counts") != [obs.public_state["num_cards_left"][(obs.seat + offset) % 4]
                                                 for offset in range(4)]
                or diag.get("history_count") != len(obs.public_state["trace"])):
            raise ValueError("DanKSPro candidate/trace evidence mismatch")
        for field, label in (("total_sec", "DanKSPro total"), ("act_sec", "DanKSPro act"),
                             ("rank_sec", "DanKSPro retrieval"), ("endgame_sec", "DanKSPro endgame")):
            _duration(diag.get(field), label)
    else:
        if diag.get("legal_count") != len(legal) or not isinstance(diag.get("inference_version"), str):
            raise ValueError("Model inference evidence mismatch")
        if row["model"] == "danzero":
            values, index = diag["q_values"], diag["native_index"]
            if len(legal) > 1:
                if (type(diag["q_calls"]) is not int or diag["q_calls"] != 1
                        or type(diag["q_forward_calls"]) is not int or diag["q_forward_calls"] != 1
                        or type(index) is not int or index not in range(len(legal))
                        or not isinstance(values, list) or len(values) != len(legal)
                        or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                        or values[index] != max(values) or legal[index] != selected):
                    raise ValueError("DanZero native Q evidence mismatch")
            elif (diag["q_calls"] != 0 or diag["q_forward_calls"] != 0
                  or index is not None or values != [] or selected != legal[0]):
                raise ValueError("DanZero single-candidate evidence mismatch")


def _verify_game(record, job, leg, run_identity):
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import Case, stable_seed
    if (any(record.get(key) != value for key, value in job.items())
            or type(record.get("leg")) is not int or record["leg"] != leg
            or record.get("game_id") != f"{job['job_id']}-leg{leg}"
            or record.get("pair_id") != job["case"]["pair_id"]
            or record.get("teams") != {job["comparison"][0]: leg, job["comparison"][1]: 1 - leg}
            or record.get("run_identity") != run_identity or record.get("backend") != _BACKEND
            or record.get("max_steps") != _CONFIG["max_steps"]
            or record.get("decision_seed") != stable_seed("cpu-pair-decision-v1", job["seed"], job["case"]["pair_id"], leg)):
        raise ValueError("Game identity, case, backend or team mismatch")
    _duration(record["seconds"], "game")
    engine = SingleDealEngine(Case.from_dict(job["case"]), max_steps=_CONFIG["max_steps"])
    for row in record["decisions"]:
        if engine.is_over():
            raise ValueError("Actions after terminal state")
        obs = engine.observe()
        if (type(row["seat"]) is not int or row["seat"] != obs.seat
                or row["observation_sha256"] != observation_hash(obs) or row["observation"] != _summary(obs)):
            raise ValueError("Replay observation mismatch")
        if row["model"] != job["comparison"][0 if obs.seat % 2 == leg else 1]:
            raise ValueError("Wrong model identity")
        if obs.hand and (type(row["action_id"]) is not int or row["action_id"] not in {a.action_id for a in obs.actions}):
            raise ValueError("Illegal saved action")
        _duration(row["seconds"], "decision")
        _check_diagnostics(row, obs)
        engine.step(row["action_id"])
    if not engine.is_over():
        raise ValueError("Incomplete game")
    result = _plain(engine.result())
    if result != record["result"]:
        raise ValueError("Replayed result mismatch")
    order = result["finish_order"]
    if any(type(seat) is not int for seat in order) or sorted(order) != list(range(4)):
        raise ValueError("Invalid finish order")
    winner = order[0] % 2
    partner_place = next(place for place, seat in enumerate(order, 1) if place > 1 and seat % 2 == winner)
    gain = {2: 3, 3: 2, 4: 1}[partner_place]
    if (result["winner_team"] != winner
            or result["team_scores"] != [gain if team == winner else -gain for team in (0, 1)]
            or result["steps"] != len(record["decisions"])):
        raise ValueError("Independent team scoring mismatch")


def verify_pair(receipt, output, run_identity):
    """Verify saved hashes, embedded records and every referee step; no inference.

    The caller must have initialized this process's imports/CPU/backend. The
    result is ``True`` on success; missing, damaged or incomplete evidence raises.
    Neither this function nor replay creates or resets an agent.
    """
    _require_initialized(run_identity)
    _digest(run_identity, "run_identity")
    job = _job(receipt)
    if (receipt.get("schema") != "danks_cpu_pair_receipt_v1"
            or receipt.get("run_identity") != run_identity or receipt.get("backend") != _BACKEND
            or receipt.get("verified") is not True):
        raise ValueError("Receipt run identity, backend or verification marker mismatch")
    if "output_dir" in receipt:
        raise ValueError("Receipt must not contain an absolute output_dir")
    if receipt.get("receipt_path") != f"receipts/{job['job_id']}.json":
        raise ValueError("Receipt path mismatch")
    _duration(receipt["seconds"], "pair")
    games = receipt["games"]
    expected = [f"games/{job['job_id']}-leg{leg}.json" for leg in (0, 1)]
    if not isinstance(games, list) or len(games) != 2 or set(receipt["files"]) != set(expected):
        raise ValueError("Receipt must contain exactly two game files and records")
    output = Path(output).resolve(strict=True)
    for leg, relative in enumerate(expected):
        digest = receipt["files"][relative]
        _digest(digest, "game file")
        path = common.within(output, relative)
        if common.sha256_file(path) != digest:
            raise ValueError("Game file SHA256 mismatch")
        record = common.load_json(path)
        if record != games[leg]:
            raise ValueError("Embedded game record differs from its file")
        _verify_game(record, job, leg, run_identity)
    return True


def execute_pair(job, output):
    """Run both sides of one case, replay independently, then publish a receipt.

    A valid existing receipt is reused without inference or overwriting files.
    A failed job raises and writes explicit error evidence; it never becomes a
    normal loss or a verified partial pair.
    """
    _require_initialized()
    job = _job(job)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    output = output.resolve(strict=True)
    receipt_relative = f"receipts/{job['job_id']}.json"
    receipt_path = common.within(output, receipt_relative, must_exist=False)
    if receipt_path.exists():
        receipt = common.load_json(receipt_path)
        if any(receipt.get(key) != value for key, value in job.items()):
            raise ValueError("Existing receipt differs from the requested job")
        verify_pair(receipt, output, _RUN_IDENTITY)
        return receipt
    started = time.perf_counter()
    try:
        paths = [f"games/{job['job_id']}-leg{leg}.json" for leg in (0, 1)]
        if any(common.within(output, path, must_exist=False).exists() for path in paths):
            raise FileExistsError("Uncommitted game evidence exists; refusing to overwrite it")
        games = [_run_game(job, leg) for leg in (0, 1)]
        for leg, record in enumerate(games):
            _verify_game(record, job, leg, _RUN_IDENTITY)
        files = {}
        for relative, record in zip(paths, games):
            path = common.within(output, relative, must_exist=False)
            common.save_json(path, record)
            files[relative] = common.sha256_file(path)
        receipt = dict(**job, schema="danks_cpu_pair_receipt_v1", games=games, files=files,
                       run_identity=_RUN_IDENTITY, backend=_BACKEND, receipt_path=receipt_relative,
                       seconds=time.perf_counter() - started, verified=True)
        verify_pair(receipt, output, _RUN_IDENTITY)
        common.save_json(receipt_path, receipt)
        return receipt
    except Exception:
        error_path = common.within(output, f"errors/{job['job_id']}.json", must_exist=False)
        common.save_json(error_path, dict(**job, run_identity=_RUN_IDENTITY, backend=_BACKEND,
                                          verified=False, error=traceback.format_exc()))
        raise
