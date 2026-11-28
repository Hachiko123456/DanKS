"""Build V3 on Linux and compare actual inference in two fresh processes.

No games or suite jobs are dispatched here. Optional ``preflight.fixtures`` in
config names a relative JSON file with ``fixtures`` entries containing ``name``,
canonical ``case`` and legal ``prefix`` action IDs. Without it, bounded legal
prefixes produce five fixed observations, including a simple 27-card opening.
The generated fixtures and both full tensor snapshots remain in the output.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.machinery
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
import traceback

from .common import (PHASE1_SCHEMA, PHASE2_EVAL_SCHEMA, PRO_SCHEMAS, WEIGHT_HASHES, canonical_hash,
                     configure_cpu, configure_imports, load_json, resolve_config, save_json, sha256_file,
                     within)


SCHEMA = "danks_cpu_preflight_v1"
TOLERANCES = {
    "retrieval_scores": {"atol": 1e-8, "rtol": 1e-7},
    **{key: {"atol": 1e-6, "rtol": 1e-6}
       for key in ("state", "candidates", "history", "mask")},
    **{key: {"atol": 1e-6, "rtol": 1e-5} for key in ("logits", "value")},
}
REQUIRED_COVERAGE = {"full_opening", "small_hand", "following", "jokers",
                     "four_kings", "wildcard", "ace_low", "ace_high"}
RETRIEVAL_ENVIRONMENT = (
    "DANKS_BREAK_PROFILE", "DANKS_BREAK_GROUP_WEIGHT", "DANKS_RETRIEVAL_TIME_BUDGET_SEC",
    "DANKS_DISABLE_NATIVE_ACTOR_CORE",
    "DANKS_PARTITION_HAND_COUNT_WINDOW", "DANKS_PARTITION_HAND_COUNT_WINDOW_MIN_HAND",
    "DANKS_PARTITION_HAND_COUNT_MAX_COVERS", "DANKS_NATIVE_BEAM_BATCH",
    "DANKS_NATIVE_SMALL_HAND_BATCH", "DANKS_NATIVE_SELECT_TOP_COVERS",
    "DANKS_NATIVE_SELECT_SMALL_TOP_COVERS", "DANKS_NATIVE_ID_POSTPROCESS",
    "DANKS_NATIVE_SELECTED_SCORE", "DANKS_NATIVE_BATCH_REUSE_COVER_INPUTS",
    "DANKS_NATIVE_GROUP_SIGNATURE_CACHE_SIZE", "DANKS_NATIVE_GROUP_EXACT_CACHE_SIZE",
    "DANKS_NATIVE_GROUP_SUPERSET_CACHE_SIZE", "DANKS_NATIVE_GROUP_MASK_FILTER",
    "DANKS_NATIVE_TUPLE_SIGNATURE_PAYLOADS", "DANKS_NATIVE_RAW_COVER_INPUTS",
    "DANKS_NATIVE_BUCKET_CAPSULES", "DANKS_COVER_INPUT_CACHE_SIZE",
    "DANKS_NATIVE_COVER_INPUT_ENCODING", "DANKS_SPARSE_COVER_INPUTS",
    "DANKS_USE_NATIVE_RECORD_COVER_INPUTS", "DANKS_DEFER_SELECTED_PARTITIONS",
)


def _environment():
    env = os.environ.copy()
    env.update(PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[name] = "1"
    # This works both from a checkout and application/ inside an isolated payload.
    paths = [str(Path(__file__).resolve().parents[1])]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _text(value):
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")


def _process(command, cwd, output, timeout):
    started = time.perf_counter()
    result = dict(command=list(command), cwd=str(cwd), returncode=None, stdout="", stderr="")
    try:
        completed = subprocess.run(command, cwd=cwd, env=_environment(), capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", timeout=timeout,
                                   check=False)
        result.update(returncode=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)
    except subprocess.TimeoutExpired as exc:
        result.update(stdout=_text(exc.stdout), stderr=_text(exc.stderr), error=f"Timeout after {timeout}s")
    except OSError as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["seconds"] = time.perf_counter() - started
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    for stream in ("stdout", "stderr"):
        output.with_suffix(f".{stream}.log").write_text(result[stream], encoding="utf-8")
    save_json(output.with_suffix(".process.json"), result)
    return result


def _weights(config):
    result = {}
    for name, expected in WEIGHT_HASHES.items():
        entry = config["weights"][name]
        actual = sha256_file(entry["path"])
        result[name] = dict(sha256=actual, expected_sha256=expected,
                            passed=actual == expected == entry["sha256"])
    if "danks_p2" in config["weights"]:
        entry = config["weights"]["danks_p2"]
        expected = entry["sha256"]
        actual = sha256_file(entry["path"])
        result["danks_p2"] = dict(sha256=actual, expected_sha256=expected,
                                  passed=isinstance(expected, str) and len(expected) == 64 and actual == expected)
    if not all(item["passed"] for item in result.values()):
        raise ValueError("Model checkpoint identity mismatch")
    return result


def _sources(root, config):
    roots = {**{name: Path(path) for name, path in config["sources"].items()},
             "adapters": Path(root)/"application/examples"}
    return {f"{name}/{path.relative_to(base).as_posix()}": sha256_file(path)
            for name, base in roots.items() for path in sorted(base.rglob("*"))
            if path.is_file() and path.suffix in {".py", ".cpp", ".h", ".hpp"}
            and not {".git", "__pycache__", "build", ".venv"}.intersection(path.relative_to(base).parts)}


def _observation_data(obs):
    public = {key: obs.public_state[key] for key in
              ("trace", "num_cards_left", "greaterAction", "greaterPos", "finished_players")}
    return json.loads(json.dumps(dict(seat=obs.seat, level=obs.level, hand=obs.hand,
                                     actions=[a.to_dict() for a in obs.actions], public_state=public),
                                allow_nan=False))


def _coverage(data):
    from_codes = tuple(s+r for s in "HSCD" for r in "23456789TJQKA") + ("SB", "HR")
    codes = [from_codes[c % 54] for c in data["hand"]]
    actions = data["actions"]
    flags = set()
    if len(codes) == 27 and not data["public_state"]["trace"]:
        flags.add("full_opening")
    if 1 <= len(codes) <= 9:
        flags.add("small_hand")
    if any(a["combo_type"] == "PASS" for a in actions):
        flags.add("following")
    if {"SB", "HR"} <= set(codes):
        flags.add("jokers")
    if any(a["combo_type"] == "Bomb" and a["key_rank"] == "R" and len(a["cards"]) == 4
           for a in actions):
        flags.add("four_kings")
    if any(declaration[-1] != data["level"] for a in actions for _, declaration in a["wildcards"]):
        flags.add("wildcard")
    for key, flag in (("A", "ace_low"), ("T", "ace_high")):
        if any(a["combo_type"] in {"Straight", "StraightFlush"} and a["key_rank"] == key for a in actions):
            flags.add(flag)
    return flags


def _case(codes, pair_id):
    from guandan_arena.protocol import CARD_CODES, Case
    counts, hand = Counter(), []
    for code in codes:
        if counts[code] >= 2:
            raise ValueError("Fixture exceeds physical double-deck multiplicity")
        hand.append(CARD_CODES.index(code) + 54*counts[code])
        counts[code] += 1
    deck = [c for c in range(108) if c not in hand]
    seed = 20261119 + pair_id
    random.Random(seed).shuffle(deck)
    need = 27-len(hand)
    hand += deck[:need]
    rest = deck[need:]
    return Case(pair_id, "7", 0, (tuple(hand), *(tuple(rest[i*27:(i+1)*27]) for i in range(3))), seed)


def _small_fixture(name, codes, pair_id, following=False):
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import card_code
    case = _case(codes + (["D2"] if following else []), pair_id)
    target = Counter(codes + (["D2"] if following else []))
    engine, prefix = SingleDealEngine(case, max_steps=200), []

    def step(action_id):
        engine.step(action_id)
        prefix.append(action_id)

    for _ in range(120):
        obs = engine.observe()
        if obs.seat == 0:
            current = Counter(card_code(card) for card in obs.hand)
            if current == target:
                break
            # The referee canonicalizes identical codes to the first remaining
            # physical copy. Preserve code multiplicity, never a particular copy.
            move = next(a for a in obs.actions if a.combo_type == "Single"
                        and current[card_code(a.cards[0])] > target[card_code(a.cards[0])])
        else:
            move = next(a for a in obs.actions if a.combo_type == "PASS")
        step(move.action_id)
    else:
        raise RuntimeError("Fixture drain exceeded its fixed prefix bound")
    if following:
        step(next(a.action_id for a in obs.actions if a.combo_type == "Single"
                  and card_code(a.cards[0]) == "D2"))
        obs = engine.observe()
        step(next(a.action_id for a in obs.actions if a.combo_type == "Single"))
        while engine.current_player != 0:
            step(next(a.action_id for a in engine.observe().actions if a.combo_type == "PASS"))
    observed = engine.observe()
    if Counter(card_code(card) for card in observed.hand) != Counter(codes):
        raise RuntimeError(f"Fixture did not reach protected hand: {name}")
    return dict(name=name, case=case.to_dict(), prefix=prefix)


def _default_fixtures():
    opening = ["S"+rank for rank in "23456789TJQKA" for _ in range(2)] + ["HR"]
    return [dict(name="full_opening", case=_case(opening, 0).to_dict(), prefix=[]),
            _small_fixture("following_four_jokers", ["SB", "SB", "HR", "HR"], 1, following=True),
            _small_fixture("wildcard", ["H7", "H7", "S9", "C9", "S3"], 2),
            _small_fixture("ace_low", ["SA", "S2", "C3", "D4", "S5"], 3),
            _small_fixture("ace_high_wild", ["ST", "CJ", "DQ", "SK", "SA", "H7"], 4)]


def _endgame_le10_fixture(max_total_remaining=10):
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import Case
    target = max(4, min(int(max_total_remaining), 8))
    for pair_id in range(5, 65):
        seed = 20261119 + pair_id
        deck = list(range(108))
        random.Random(seed).shuffle(deck)
        case = Case(pair_id, "7", 0, tuple(tuple(deck[i*27:(i+1)*27]) for i in range(4)), seed)
        engine = SingleDealEngine(case, max_steps=600)
        prefix = []
        while not engine.is_over() and len(prefix) < 400:
            obs = engine.observe()
            if not obs.hand:
                prefix.append(None)
                engine.step(None)
                continue
            counts = obs.public_state["num_cards_left"]
            total = sum(counts)
            other_active = sum(1 for seat, c in enumerate(counts) if seat != obs.seat and c > 0)
            if 0 < total <= target and other_active <= 2 and len(obs.hand) >= 2 and len(obs.actions) >= 2:
                return dict(name="phase1_endgame_le10", case=case.to_dict(), prefix=prefix)
            non_pass = [a for a in obs.actions if a.combo_type != "PASS"]
            if non_pass:
                move = max(non_pass, key=lambda a: (len(a.cards), -a.action_id))
            else:
                move = obs.actions[0]
            prefix.append(move.action_id)
            engine.step(move.action_id)
    raise RuntimeError(f"Could not construct a deterministic <= {target} card endgame fixture")


def _phase1_snapshot(fixture, config, *, model_name="danks_pro", weight_key="danks"):
    from DanKS.retrieval.budget import RetrievalBudget
    from DanKSPro import PureExactConfig
    from danks_pro_arena_adapter import DanKSProArenaAgent
    from guandan_arena.protocol import AgentContext
    from . import worker

    obs = _observe_fixture(fixture)
    pro_cfg = config["danks_pro"]
    budget = RetrievalBudget.realtime(time_budget_sec=float(pro_cfg["retrieval_time_budget_sec"]))
    pure_exact = PureExactConfig(
        enabled=bool(pro_cfg["pure_exact_enabled"]),
        max_total_remaining=int(pro_cfg["pure_exact_max_total_remaining"]),
        max_allocations=int(pro_cfg["pure_exact_max_allocations"]),
        time_budget_sec=float(pro_cfg["pure_exact_time_budget_sec"]),
        risk_mode=str(pro_cfg["pure_exact_risk_mode"]),
    )
    weight_entry = config["weights"][weight_key]
    agent = DanKSProArenaAgent(
        weight_entry["path"],
        obs.seat,
        expected_sha256=weight_entry["sha256"],
        max_partitions=config.get("max_partitions", 8),
        budget=budget,
        break_profile=str(pro_cfg["break_profile"]),
        safe_gate_enabled=bool(pro_cfg["safe_gate_enabled"]),
        rules_enabled=bool(pro_cfg["rules_enabled"]),
        rules_time_budget_sec=pro_cfg["rules_time_budget_sec"],
        pure_exact_config=pure_exact,
        pro_enabled=True,
    )
    agent.reset(AgentContext(obs.seat, model_name, fixture["case"]["seed"], obs.level,
                             fixture["case"]["pair_id"], 0))
    started = time.perf_counter()
    selected = agent.act(obs)
    elapsed = time.perf_counter() - started
    diagnostics = json.loads(json.dumps(dict(
        agent.last_diagnostics,
        action_id=selected,
        inference_version=agent.inference_version,
    ), allow_nan=False))
    worker._check_diagnostics(dict(model=model_name, action_id=selected, diagnostics=diagnostics), obs)
    if diagnostics.get("endgame_reason") == "public_table_error" or diagnostics.get("endgame_status") == "verification_error":
        raise RuntimeError(f"Phase 1 endgame verification error ({model_name}) on {fixture['name']}: {diagnostics}")
    if (fixture["name"] == "phase1_endgame_le10" and pure_exact.enabled
            and pure_exact.max_total_remaining > 0
            and (diagnostics.get("endgame_status") != "complete" or diagnostics.get("endgame_nodes", 0) <= 0)):
        raise RuntimeError(f"Phase 1 endgame fixture did not complete exact minimax search ({model_name}): {diagnostics}")
    data = _observation_data(obs)
    return dict(
        name=fixture["name"],
        model=model_name,
        observation_sha256=canonical_hash(data),
        selected=int(selected),
        seconds=float(elapsed),
        total_remaining=int(sum(obs.public_state["num_cards_left"])),
        diagnostics=diagnostics,
    )


def _observe_fixture(fixture):
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import Case
    prefix = fixture["prefix"]
    if not isinstance(prefix, list) or len(prefix) > 1000:
        raise ValueError("Fixture prefix must be a bounded list of legal action IDs")
    engine = SingleDealEngine(Case.from_dict(fixture["case"]), max_steps=max(200, len(prefix)+1))
    for action_id in prefix:
        engine.step(action_id)
    obs = engine.observe()
    if not obs.hand or not obs.actions:
        raise ValueError("Fixture must end at a nonempty legal decision")
    if "observation" in fixture and _observation_data(obs) != fixture["observation"]:
        raise ValueError("Fixture no longer replays to its recorded observation")
    return obs


class _AuditedExtension:
    """Count actual compiled calls and surface even swallowed native errors."""

    def __init__(self, module):
        self.module, self.calls, self.errors = module, Counter(), []

    def __getattr__(self, name):
        value = getattr(self.module, name)
        if not callable(value):
            return value

        def call(*args, **kwargs):
            self.calls[name] += 1
            try:
                return value(*args, **kwargs)
            except Exception as exc:
                self.errors.append(f"{name}: {type(exc).__name__}: {exc}")
                raise
        return call


def _select_backend(backend, config):
    from DanKS.retrieval import native_actor_core, native_cover
    wrappers = ((native_cover, "danks_cover"), (native_actor_core, "danks_actor_core"))
    identities, audits = {}, {}
    for wrapper, attr in wrappers:
        module = getattr(wrapper, attr)
        if backend == "python":
            setattr(wrapper, attr, None)
            identities[attr] = dict(enabled=False)
            continue
        if platform.system() != "Linux" or module is None or not wrapper.available():
            raise RuntimeError(f"Linux native extension unavailable: {attr}")
        path = Path(module.__file__).resolve(strict=True)
        expected = Path(config["sources"]["danks"])/"DanKS/retrieval/native_cpp"
        if (not path.is_relative_to(expected.resolve())
                or not any(str(path).endswith(suffix) for suffix in importlib.machinery.EXTENSION_SUFFIXES)):
            raise RuntimeError(f"Native extension imported from an unexpected path: {path}")
        identities[attr] = dict(enabled=True, path=str(path), sha256=sha256_file(path))
        audits[attr] = _AuditedExtension(module)
        setattr(wrapper, attr, audits[attr])
    return identities, audits


def _snapshot(fixture, config):
    import numpy as np
    import torch
    from danks_arena_adapter import DanKSArenaAgent
    from guandan_arena.protocol import AgentContext
    obs = _observe_fixture(fixture)
    agent = DanKSArenaAgent(config["weights"]["danks"]["path"], obs.seat,
                           expected_sha256=config["weights"]["danks"]["sha256"],
                           max_partitions=config.get("max_partitions", 8))
    agent.reset(AgentContext(obs.seat, "danks", fixture["case"]["seed"], obs.level,
                             fixture["case"]["pair_id"], 0))
    captured, rows = {}, []
    original_rank = agent.ranker.rank

    def rank(*args, **kwargs):
        ranked = original_rank(*args, **kwargs)
        rows.extend(ranked)
        return ranked

    def forward(_module, inputs, outputs):
        for name, tensor in zip(("state", "candidates", "mask", "history"), inputs):
            captured[name] = tensor[0].detach().cpu().tolist()
        captured["logits"] = outputs[0][0].detach().cpu().tolist()
        captured["value"] = float(outputs[1].item())

    agent.ranker.rank = rank
    hook = agent._shared.model.register_forward_hook(forward)
    started = time.perf_counter()
    try:
        selected = agent.act(obs)
    finally:
        hook.remove()
    data = _observation_data(obs)
    result = dict(name=fixture["name"], observation=data, observation_sha256=canonical_hash(data),
                  ordered_candidate_ids=[int(r.action.index) for r in rows],
                  retrieval_scores=[float(r.score) for r in rows], selected=selected,
                  slot=agent.last_diagnostics["slot"], legal_action_ids=[a.action_id for a in obs.actions],
                  seconds=time.perf_counter()-started, **captured)
    diagnostics = agent.last_diagnostics
    if (diagnostics["candidate_action_ids"] != result["ordered_candidate_ids"]
            or not np.array_equal(diagnostics["logits"], captured["logits"][:len(rows)])
            or diagnostics["value"] != captured["value"]):
        raise RuntimeError("Captured tensors disagree with actual adapter diagnostics")
    _validate_snapshot(result)
    return result


def _numeric(value):
    if isinstance(value, list):
        for item in value:
            _numeric(item)
    elif type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Non-finite or nonnumeric inference evidence")


def _validate_snapshot(row):
    ids, legal = row["ordered_candidate_ids"], row["legal_action_ids"]
    if (not ids or len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids)
            or len(ids) != len(row["retrieval_scores"]) or not set(ids) <= set(legal)):
        raise ValueError("Invalid ordered candidates/retrieval scores")
    data = row["observation"]
    if (row["observation_sha256"] != canonical_hash(data)
            or legal != [a["action_id"] for a in data["actions"]]):
        raise ValueError("Observation identity or legal candidate IDs disagree")
    for field in TOLERANCES:
        _numeric(row[field])
    mask, logits, slot = row["mask"], row["logits"], row["slot"]
    if (len(mask) != len(logits) or len(row["candidates"]) != len(mask)
            or len(mask) < len(ids) or any(m != (1 if i < len(ids) else 0) for i, m in enumerate(mask))
            or type(slot) is not int or not 0 <= slot < len(ids)
            or type(row["selected"]) is not int or row["selected"] != ids[slot]
            or slot != max(range(len(ids)), key=lambda i: logits[i])):
        raise ValueError("Selected action does not match the masked model argmax")


def compare_snapshots(python_rows, native_rows):
    """Compare order/actions exactly and all actual numeric arrays with declared tolerances."""
    differences, metrics = [], {}
    if not python_rows or len(python_rows) != len(native_rows):
        return dict(passed=False, differences=["Missing or unequal observation counts"], metrics={})
    for index, (left, right) in enumerate(zip(python_rows, native_rows)):
        try:
            _validate_snapshot(left)
            _validate_snapshot(right)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            differences.append(f"observation {index}: {exc}")
            continue
        name = left["name"]
        for field in ("name", "observation_sha256", "legal_action_ids", "ordered_candidate_ids", "selected", "slot"):
            if left[field] != right[field]:
                differences.append(f"{name}.{field}: exact mismatch")
        for field, tolerance in TOLERANCES.items():
            maximum = 0.0

            def close(a, b):
                nonlocal maximum
                if isinstance(a, list) or isinstance(b, list):
                    if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
                        return False
                    # Evaluate every element, even after an earlier mismatch.
                    return all([close(x, y) for x, y in zip(a, b)])
                maximum = max(maximum, abs(a-b))
                return abs(a-b) <= tolerance["atol"] + tolerance["rtol"]*abs(a)

            if not close(left[field], right[field]):
                differences.append(f"{name}.{field}: shape/value mismatch")
            metrics[f"{name}.{field}"] = dict(max_abs_difference=maximum, **tolerance)
    return dict(passed=not differences, differences=differences, metrics=metrics)


def _run_probe(root, output, backend, fixtures_path):
    configure_cpu()
    config = resolve_config(root)
    configure_imports(root, config)
    identities, audits = _select_backend(backend, config)
    if backend == "python":
        configured = config.get("preflight", {}).get("fixtures")
        fixtures = load_json(within(root, configured))["fixtures"] if configured else _default_fixtures()
        if not fixtures or len({f["name"] for f in fixtures}) != len(fixtures):
            raise ValueError("Fixtures require distinct nonempty names")
        for fixture in fixtures:
            fixture["observation"] = _observation_data(_observe_fixture(fixture))
        payload = dict(schema=SCHEMA, fixtures=fixtures)
        if config.get("schema") in PRO_SCHEMAS:
            pro_cfg = config["danks_pro"]
            phase1_extra = []
            if pro_cfg["pure_exact_enabled"] and pro_cfg["pure_exact_max_total_remaining"] > 0:
                eg = _endgame_le10_fixture(pro_cfg["pure_exact_max_total_remaining"])
                eg["observation"] = _observation_data(_observe_fixture(eg))
                phase1_extra.append(eg)
            payload["phase1_fixtures"] = phase1_extra
        save_json(fixtures_path, payload)
    loaded_fixtures = load_json(fixtures_path)
    fixtures = loaded_fixtures["fixtures"]
    rows = [_snapshot(fixture, config) for fixture in fixtures]
    coverage = set().union(*(_coverage(row["observation"]) for row in rows))
    if not REQUIRED_COVERAGE <= coverage:
        raise ValueError(f"Fixture coverage missing: {sorted(REQUIRED_COVERAGE-coverage)}")
    calls = {name: dict(audit.calls) for name, audit in audits.items()}
    errors = {name: audit.errors for name, audit in audits.items() if audit.errors}
    if backend == "native" and (errors or any(not count for count in calls.values())):
        raise RuntimeError(f"Native kernels were unused or failed: calls={calls}, errors={errors}")
    phase1_report_fields = {}
    if config.get("schema") in PRO_SCHEMAS:
        before_calls = {name: Counter(audit.calls) for name, audit in audits.items()}
        before_errors = {name: len(audit.errors) for name, audit in audits.items()}
        phase1_fixtures = list(fixtures) + list(loaded_fixtures.get("phase1_fixtures", ()))
        phase1_rows = [_phase1_snapshot(fixture, config) for fixture in phase1_fixtures]
        phase2_rows = []
        if config.get("schema") == PHASE2_EVAL_SCHEMA:
            phase2_rows = [
                _phase1_snapshot(fixture, config, model_name="danks_p2", weight_key="danks_p2")
                for fixture in phase1_fixtures
            ]
        phase1_calls = {
            name: {fn: cnt for fn, cnt in (audit.calls - before_calls[name]).items() if cnt > 0}
            for name, audit in audits.items()
        }
        phase1_errors = {
            name: audit.errors[before_errors[name]:]
            for name, audit in audits.items()
            if len(audit.errors) > before_errors[name]
        }
        if backend == "native" and (phase1_errors or set(phase1_calls) != {"danks_cover", "danks_actor_core"}
                                    or any(not cnt for cnt in phase1_calls.values())):
            raise RuntimeError(
                f"Phase 1 DanKSPro native kernels unused or failed: calls={phase1_calls}, errors={phase1_errors}"
            )
        phase1_report_fields = dict(
            phase1_passed=True,
            phase1_pro_snapshots=phase1_rows,
            phase1_native_calls=phase1_calls,
            phase1_native_errors=phase1_errors,
        )
        if phase2_rows:
            phase1_report_fields["phase2_candidate_snapshots"] = phase2_rows
    import numpy as np
    import torch
    report = dict(schema=SCHEMA, passed=True, backend=backend, pid=os.getpid(),
                  fixtures_sha256=sha256_file(fixtures_path), weights=_weights(config),
                  extensions=identities, native_calls=calls, native_errors=errors,
                  coverage=sorted(coverage), snapshots=rows,
                  **phase1_report_fields,
                  runtime=dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                               numeric_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                               hash_seed=os.environ.get("PYTHONHASHSEED"),
                               retrieval_environment={k: os.environ[k] for k in RETRIEVAL_ENVIRONMENT
                                                      if k in os.environ}))
    save_json(output, report)
    return report


def _probe(root, output, backend, fixtures):
    target = output/f"{backend}_backend.json"
    # Never accept a stale success file from a previous failed invocation.
    target.unlink(missing_ok=True)
    command = [sys.executable, "-m", "cpu_eval.preflight", "--root", str(root),
               "--output", str(target), "--_probe", backend, "--_fixtures", str(fixtures)]
    process = _process(command, root, output/f"{backend}_probe", timeout=300)
    if process["returncode"] != 0:
        raise RuntimeError(f"{backend} inference subprocess failed: {process.get('error', process['stderr'][-4000:])}")
    report = load_json(target)
    if (report.get("schema") != SCHEMA or report.get("passed") is not True
            or report.get("backend") != backend or report.get("fixtures_sha256") != sha256_file(fixtures)):
        raise ValueError(f"Invalid {backend} subprocess evidence")
    if not report.get("snapshots"):
        raise ValueError("Subprocess did not perform inference")
    for row in report["snapshots"]:
        _validate_snapshot(row)
    if backend == "native" and (set(report.get("native_calls", {})) != {"danks_cover", "danks_actor_core"}
                                or any(not calls for calls in report["native_calls"].values())
                                or report.get("native_errors")):
        raise ValueError("No successful compiled kernel call evidence")
    return report


def run_preflight(root, output, build_native=True, require_native=True):
    """Persist preflight.json and return a gate result; failures never select native.

    ``passed=True, backend='python'`` is possible only when native is explicitly
    optional and unavailable. A native inference/parity failure is always fatal.
    """
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    report = dict(schema=SCHEMA, passed=False, backend="unavailable", native_available=False,
                  native_passed=False, require_native=bool(require_native), platform=platform.system(),
                  started_at=datetime.now(timezone.utc).isoformat(), tolerances=TOLERANCES,
                  build=dict(requested=bool(build_native), status="not_run"))
    config, before = None, None
    started = time.perf_counter()
    try:
        config = resolve_config(root)
        report["weights"] = _weights(config)
        before = _sources(root, config)
        report["source_files"] = before
        linux = platform.system() == "Linux"
        if linux and build_native:
            native_dir = Path(config["sources"]["danks"])/"DanKS/retrieval/native_cpp"
            if not (native_dir/"setup.py").is_file():
                raise FileNotFoundError(f"V3 native setup.py missing: {native_dir}")
            build = _process([sys.executable, "setup.py", "build_ext", "--inplace"],
                             native_dir, output/"native_build", timeout=600)
            report["build"].update(build, status="succeeded" if build["returncode"] == 0 else "failed")
        else:
            report["build"]["status"] = "not_requested" if linux else "unavailable"
        if not linux:
            report["native_unavailable_reason"] = f"Linux native build is unavailable on {platform.system()}"
        elif report["build"]["status"] == "failed":
            report["native_unavailable_reason"] = "Linux native build failed; see native_build process/log files"
        if require_native and report.get("native_unavailable_reason"):
            raise RuntimeError(report["native_unavailable_reason"])
        fixtures = output/"fixtures.json"
        python_report = _probe(root, output, "python", fixtures)
        report["python_passed"] = True
        report["fixtures_sha256"] = python_report["fixtures_sha256"]
        report["coverage"] = python_report["coverage"]
        is_phase1 = config.get("schema") in PRO_SCHEMAS
        is_phase2 = config.get("schema") == PHASE2_EVAL_SCHEMA
        if is_phase1:
            if python_report.get("phase1_passed") is not True or not python_report.get("phase1_pro_snapshots"):
                raise ValueError("Phase 1 Python DanKSPro preflight evidence missing")
            if is_phase2 and not python_report.get("phase2_candidate_snapshots"):
                raise ValueError("Phase 2 Python candidate preflight evidence missing")
            report["phase1_python_passed"] = True
            report["phase1_pro_count"] = len(python_report["phase1_pro_snapshots"])
            if is_phase2:
                report["phase2_candidate_count"] = len(python_report["phase2_candidate_snapshots"])
        if report.get("native_unavailable_reason"):
            if is_phase1:
                report["phase1_passed"] = True
            report.update(passed=True, backend="python", parity=dict(passed=False, status="unavailable"))
        else:
            native_report = _probe(root, output, "native", fixtures)
            report["native_available"] = True
            if native_report["weights"] != report["weights"] or python_report["weights"] != report["weights"]:
                raise ValueError("Subprocess checkpoint identity changed")
            if native_report["pid"] == python_report["pid"]:
                raise ValueError("Backend probes did not run in distinct processes")
            parity = compare_snapshots(python_report["snapshots"], native_report["snapshots"])
            save_json(output/"parity.json", parity)
            report["parity"] = parity
            if not parity["passed"]:
                raise ValueError("Python/native parity failed: " + "; ".join(parity["differences"][:12]))
            if is_phase1:
                p1_calls = native_report.get("phase1_native_calls", {})
                if (native_report.get("phase1_passed") is not True
                        or not native_report.get("phase1_pro_snapshots")
                        or (is_phase2 and not native_report.get("phase2_candidate_snapshots"))
                        or set(p1_calls) != {"danks_cover", "danks_actor_core"}
                        or any(not calls for calls in p1_calls.values())
                        or native_report.get("phase1_native_errors")):
                    raise ValueError("Phase 1 native DanKSPro preflight evidence missing or failed")
                report["phase1_native_passed"] = True
                report["phase1_native_calls"] = p1_calls
                report["phase1_passed"] = True
            report.update(passed=True, backend="native", native_passed=True)
    except Exception as exc:
        report.update(passed=False, backend="unavailable", native_passed=False,
                      error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        if config is not None and before is not None:
            try:
                after = _sources(root, config)
                report["source_files_unchanged"] = before == after
                report["weights_after"] = _weights(config)
                if before != after or report["weights_after"] != report["weights"]:
                    raise ValueError("Sources or checkpoint identities changed during preflight")
            except Exception as exc:
                report.update(passed=False, backend="unavailable", native_passed=False,
                              error=f"{type(exc).__name__}: {exc}")
        report["seconds"] = time.perf_counter()-started
        save_json(output/"preflight.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--build-native", action="store_true")
    parser.add_argument("--require-native", action="store_true")
    parser.add_argument("--_probe", choices=("python", "native"), help=argparse.SUPPRESS)
    parser.add_argument("--_fixtures", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._probe:
        try:
            _run_probe(args.root, args.output, args._probe, args._fixtures)
            return 0
        except Exception:
            save_json(args.output, dict(schema=SCHEMA, passed=False, backend=args._probe,
                                       error=traceback.format_exc()))
            traceback.print_exc()
            return 1
    report = run_preflight(args.root, args.output, args.build_native, args.require_native)
    print(json.dumps({key: report[key] for key in
                      ("passed", "backend", "native_available", "native_passed")}, ensure_ascii=False))
    if not report["passed"]:
        print(report.get("error", "Preflight failed"), file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
