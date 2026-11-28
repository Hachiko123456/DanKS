"""Phase 1 controlled paired-match ablation harness (0 GPU, guandan-arena)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import random
import statistics
import time

from DanKS.retrieval.budget import RetrievalBudget
from DanKSPro import PureExactConfig
from danks_arena_adapter import DEFAULT_SHA256, DanKSArenaAgent
from danks_pro_arena_adapter import DanKSProArenaAgent


DANZERO_SHA = "a6f132e50e205709c0efdb1b550d935c5bfc313b21726b0e70e300b6cd7ea1a3"
FABLE_SHA = "86570527c988026f74e21e84bf2f50876ede1d38c962d196e444115cf3571310"

_CFG: dict = {}
_AGENTS: dict = {}


def _build_profile_agent(name: str, seat: int, cfg: dict):
    ckpt = cfg["danks_checkpoint"]
    budget_sec = float(cfg.get("retrieval_budget_sec", 1.5))
    if name == "v3_orig":
        return DanKSArenaAgent(ckpt, seat, expected_sha256=DEFAULT_SHA256, max_partitions=8)
    if name == "v3_timed":
        return DanKSProArenaAgent(
            ckpt,
            seat,
            budget=RetrievalBudget.realtime(time_budget_sec=budget_sec),
            break_profile="default",
            pro_enabled=False,
        )
    if name == "v3pro_sg_rules_default":
        return DanKSProArenaAgent(
            ckpt,
            seat,
            budget=RetrievalBudget.realtime(time_budget_sec=budget_sec),
            break_profile="default",
            safe_gate_enabled=True,
            rules_enabled=True,
            rules_time_budget_sec=0.15,
            pure_exact_config=None,
        )
    if name == "v3pro_sg_rules_asset":
        return DanKSProArenaAgent(
            ckpt,
            seat,
            budget=RetrievalBudget.realtime(time_budget_sec=budget_sec),
            break_profile="asset-tier-v2",
            safe_gate_enabled=True,
            rules_enabled=True,
            rules_time_budget_sec=0.15,
            pure_exact_config=None,
        )
    if name == "v3pro_exact8":
        return DanKSProArenaAgent(
            ckpt,
            seat,
            budget=RetrievalBudget.realtime(time_budget_sec=budget_sec),
            break_profile="default",
            safe_gate_enabled=True,
            rules_enabled=True,
            rules_time_budget_sec=0.15,
            pure_exact_config=PureExactConfig(
                enabled=True,
                max_total_remaining=8,
                max_allocations=128,
                max_total_nodes=200_000,
                max_nodes_per_allocation=50_000,
                time_budget_sec=0.6,
                require_blueprint_guard=False,
                risk_mode="strict",
            ),
        )
    if name == "v3pro_exact10":
        return DanKSProArenaAgent(
            ckpt,
            seat,
            budget=RetrievalBudget.realtime(time_budget_sec=budget_sec),
            break_profile="default",
            safe_gate_enabled=True,
            rules_enabled=True,
            rules_time_budget_sec=0.15,
            pure_exact_config=PureExactConfig(
                enabled=True,
                max_total_remaining=10,
                max_allocations=128,
                max_total_nodes=200_000,
                max_nodes_per_allocation=50_000,
                time_budget_sec=0.8,
                require_blueprint_guard=False,
                risk_mode="strict",
            ),
        )
    if name == "danzero":
        from evalsuite.danzero_adapter import DanZeroDiagnosticAgent

        rlcard = Path(cfg["rlcard_root"]).resolve(strict=True)
        dz_ckpt = rlcard / "guandan_rlcard/baselines/danzero/q_network.ckpt"
        return DanZeroDiagnosticAgent(
            {
                "sources": {"rlcard": {"path": str(rlcard)}},
                "diagnostic_danzero": {"path": str(dz_ckpt), "sha256": DANZERO_SHA},
                "match": {"device": "cpu"},
            },
            seat,
        )
    if name == "fabledan":
        from guandan_arena.agents.fabledan import FableDanAgent

        fable = Path(cfg["fabledan_root"]).resolve(strict=True)
        fw = fable / "dist/fabledan_weights.npz"
        return FableDanAgent(
            {
                "sources": {"fabledan": {"path": str(fable)}},
                "weights": {"fabledan": {"path": str(fw), "sha256": FABLE_SHA}},
                "match": {"device": "cpu"},
            },
            seat,
        )
    raise ValueError(f"Unknown agent profile: {name!r}")


def _init_worker(cfg: dict) -> None:
    global _CFG, _AGENTS
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    _CFG = dict(cfg)
    _AGENTS = {}


def _get_agent(name: str, seat: int):
    key = (name, seat)
    if key not in _AGENTS:
        _AGENTS[key] = _build_profile_agent(name, seat, _CFG)
    return _AGENTS[key]


def _run_pair(task: tuple[dict, str, str, int]) -> dict:
    case_dict, model_a, model_b, base_seed = task
    import numpy as np
    import torch
    from guandan_arena.engine import SingleDealEngine
    from guandan_arena.protocol import AgentContext, Case, stable_seed

    case = Case.from_dict(case_dict)
    legs = []
    for leg in (0, 1):
        seed = stable_seed("phase1-ablation-v1", base_seed, case.pair_id, leg)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        agents = []
        for seat in range(4):
            name = model_a if seat % 2 == leg else model_b
            agent = _get_agent(name, seat)
            agent.reset(AgentContext(seat, name, seed, case.level, case.pair_id, leg))
            agents.append(agent)
        engine = SingleDealEngine(case, max_steps=1000)
        timings = {model_a: [], model_b: []}
        stats = {
            model_a: dict(
                decisions=0,
                gt2=0,
                gt5=0,
                gt10=0,
                stage1=0,
                stage2=0,
                sg_applied=0,
                rules_applied=0,
                eg_attempted=0,
                eg_complete=0,
                eg_applied=0,
                eg_timeout=0,
                eg_alloc_exceeded=0,
                eg_error=0,
            ),
            model_b: dict(
                decisions=0,
                gt2=0,
                gt5=0,
                gt10=0,
                stage1=0,
                stage2=0,
                sg_applied=0,
                rules_applied=0,
                eg_attempted=0,
                eg_complete=0,
                eg_applied=0,
                eg_timeout=0,
                eg_alloc_exceeded=0,
                eg_error=0,
            ),
        }
        while not engine.is_over():
            obs = engine.observe()
            if not obs.hand:
                engine.step(None)
                continue
            name = model_a if obs.seat % 2 == leg else model_b
            t0 = time.perf_counter()
            selected = agents[obs.seat].act(obs)
            dt = time.perf_counter() - t0
            timings[name].append(dt)
            s = stats[name]
            s["decisions"] += 1
            if dt > 2.0:
                s["gt2"] += 1
            if dt > 5.0:
                s["gt5"] += 1
            if dt > 10.0:
                s["gt10"] += 1
            diag = getattr(agents[obs.seat], "last_diagnostics", None) or {}
            stage = int(diag.get("degradation_stage", 0) or 0)
            if stage == 1:
                s["stage1"] += 1
            elif stage >= 2:
                s["stage2"] += 1
            if diag.get("safe_gate_status") == "applied":
                s["sg_applied"] += 1
            if diag.get("rules_applied"):
                s["rules_applied"] += 1
            eg_reason = str(diag.get("endgame_reason", ""))
            eg_status = str(diag.get("endgame_status", ""))
            if eg_reason and eg_reason not in ("", "not_requested", "above_pure_exact_threshold", "above_threshold", "expert_unavailable", "disabled"):
                s["eg_attempted"] += 1
            if eg_status == "complete":
                s["eg_complete"] += 1
            if diag.get("endgame_applied"):
                s["eg_applied"] += 1
            if eg_reason == "time_budget_exceeded" or eg_status == "time_budget_exceeded":
                s["eg_timeout"] += 1
            if eg_reason == "allocation_limit_exceeded":
                s["eg_alloc_exceeded"] += 1
            if eg_reason in ("adapter_error", "public_table_error", "verification_error"):
                s["eg_error"] += 1
            engine.step(selected)
        res = engine.result()
        team_a = leg
        a_win = int(res["winner_team"] == team_a)
        a_grade = int(res["team_scores"][team_a])
        legs.append(
            dict(
                leg=leg,
                a_win=a_win,
                a_grade=a_grade,
                steps=int(res["steps"]),
                timings=timings,
                stats=stats,
            )
        )
    return dict(pair_id=case.pair_id, level=case.level, legs=legs)


def _generate_balanced_cases(pairs: int, seed: int) -> list[dict]:
    from guandan_arena.protocol import Case, PROTOCOL, RANKS, stable_seed

    cases = []
    for pair_id in range(pairs):
        level = RANKS[pair_id % len(RANKS)]
        opening = (pair_id // len(RANKS)) % 4
        case_seed = stable_seed(PROTOCOL, "phase1-paired-deal-v1", seed, pair_id, level, opening)
        deck = list(range(108))
        random.Random(case_seed).shuffle(deck)
        hands = tuple(tuple(deck[s * 27 : (s + 1) * 27]) for s in range(4))
        cases.append(Case(pair_id, level, opening, hands, case_seed).to_dict())
    return cases


def _exact_two_sided_sign_test(wins_a: int, wins_b: int) -> float:
    n = wins_a + wins_b
    if n == 0:
        return 1.0
    k = min(wins_a, wins_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _paired_bootstrap(pair_rows: list[tuple[int, int]], *, samples: int = 10000, seed: int = 20261128) -> dict:
    rng = random.Random(seed)
    n = len(pair_rows)
    wr_samples = []
    grade_samples = []
    for _ in range(samples):
        w_sum = 0
        g_sum = 0
        for _ in range(n):
            w, g = pair_rows[rng.randrange(n)]
            w_sum += w
            g_sum += g
        wr_samples.append(w_sum / (2.0 * n))
        grade_samples.append(g_sum / (2.0 * n))
    wr_samples.sort()
    grade_samples.sort()
    lo = int(0.025 * samples)
    hi = min(samples - 1, int(0.975 * samples))
    return dict(
        win_rate_ci95=[round(wr_samples[lo], 4), round(wr_samples[hi], 4)],
        net_grade_ci95=[round(grade_samples[lo], 4), round(grade_samples[hi], 4)],
    )


def _summarize_timings(arr: list[float]) -> dict:
    if not arr:
        return {}
    s = sorted(arr)
    n = len(s)

    def pct(p: float) -> float:
        return s[min(n - 1, int(n * p / 100.0))]

    return dict(
        decisions=n,
        mean=round(statistics.fmean(s), 4),
        p50=round(pct(50), 4),
        p90=round(pct(90), 4),
        p95=round(pct(95), 4),
        p99=round(pct(99), 4),
        max=round(s[-1], 4),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a", required=True)
    parser.add_argument("--model-b", required=True)
    parser.add_argument("--pairs", type=int, default=52)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--retrieval-budget-sec", type=float, default=1.5)
    parser.add_argument("--danks-checkpoint", default=r"E:\Downloads\top10_selector_v3_online.pt")
    parser.add_argument("--rlcard-root", default=r"D:\project\rlcard-guandan")
    parser.add_argument("--fabledan-root", default=r"D:\project\FableDan")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Run with PYTHONHASHSEED=0 for deterministic arena IDs")

    t0 = time.perf_counter()
    cases = _generate_balanced_cases(args.pairs, args.seed)
    cfg = dict(
        danks_checkpoint=args.danks_checkpoint,
        rlcard_root=args.rlcard_root,
        fabledan_root=args.fabledan_root,
        retrieval_budget_sec=args.retrieval_budget_sec,
    )
    tasks = [(case, args.model_a, args.model_b, args.seed) for case in cases]
    pair_results = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(cfg,)
    ) as pool:
        futs = [pool.submit(_run_pair, task) for task in tasks]
        done = 0
        for fut in as_completed(futs):
            pair_results.append(fut.result())
            done += 1
            if done % max(1, args.pairs // 4) == 0 or done == args.pairs:
                print(
                    f"[{args.model_a} vs {args.model_b}] {done}/{args.pairs} pairs "
                    f"({done * 2} games) elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    pair_results.sort(key=lambda r: r["pair_id"])
    a_wins = 0
    a_grade_total = 0
    a_sweep = b_sweep = split = 0
    pair_rows = []
    all_timings = {args.model_a: [], args.model_b: []}
    agg_stats = {args.model_a: {}, args.model_b: {}}
    for pr in pair_results:
        pw = sum(leg["a_win"] for leg in pr["legs"])
        pg = sum(leg["a_grade"] for leg in pr["legs"])
        a_wins += pw
        a_grade_total += pg
        pair_rows.append((pw, pg))
        if pw == 2:
            a_sweep += 1
        elif pw == 0:
            b_sweep += 1
        else:
            split += 1
        for leg in pr["legs"]:
            for m in (args.model_a, args.model_b):
                all_timings[m].extend(leg["timings"][m])
                for k, v in leg["stats"][m].items():
                    agg_stats[m][k] = agg_stats[m].get(k, 0) + v

    games = args.pairs * 2
    boot = _paired_bootstrap(pair_rows)
    summary = dict(
        model_a=args.model_a,
        model_b=args.model_b,
        pairs=args.pairs,
        games=games,
        seed=args.seed,
        retrieval_budget_sec=args.retrieval_budget_sec,
        elapsed_sec=round(time.perf_counter() - t0, 2),
        a_wins=a_wins,
        b_wins=games - a_wins,
        a_win_rate=round(a_wins / games, 4),
        a_net_grade_per_game=round(a_grade_total / games, 4),
        pair_breakdown=dict(a_sweep=a_sweep, b_sweep=b_sweep, split=split),
        sign_test_p=round(_exact_two_sided_sign_test(a_sweep, b_sweep), 6),
        bootstrap=boot,
        timings={m: _summarize_timings(all_timings[m]) for m in (args.model_a, args.model_b)},
        diagnostics=agg_stats,
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
