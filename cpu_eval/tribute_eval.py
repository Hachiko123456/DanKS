"""Deterministic paired multi-round tribute/back evaluation (danks_p2 vs danks_pro)."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import random
import time
import traceback

from . import common, worker


_TRIBUTE_CFG = None
_TRIBUTE_BACKEND = None
_TRIBUTE_POLICIES = None


def _note(output: Path, event: str, **values) -> None:
    row = dict(time_utc=datetime.now(timezone.utc).isoformat(), event=event, **values)
    detail = " | ".join(f"{k}={v}" for k, v in values.items())
    print(f"【进贡评测】{event} | {detail}", flush=True)
    with (output / "tribute_events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def _quantile(sorted_values: list[float], q: float) -> float | None:
    if not sorted_values:
        return None
    idx = min(len(sorted_values) - 1, max(0, int((len(sorted_values) - 1) * q)))
    return float(sorted_values[idx])


def _bootstrap_ci(values: list[float], seed: int = 20261201) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(3000))
    return [float(means[75]), float(means[2924])]


def _init_tribute_worker(root: str, config: dict, backend: str) -> None:
    global _TRIBUTE_CFG, _TRIBUTE_BACKEND, _TRIBUTE_POLICIES
    _TRIBUTE_CFG = config
    _TRIBUTE_BACKEND = backend
    common.configure_cpu()
    common.configure_imports(root, config)
    worker._configure_backend(backend)
    from DanKS.retrieval.budget import RetrievalBudget
    from DanKS.retrieval.ranker import StructuralCandidateRanker
    from DanKS.retrieval.scoring import BREAK_PENALTY_PROFILES, ScoreWeights
    from DanKSPro import ProPolicy
    from danks_arena_adapter import _load_model

    pro_cfg = config["danks_pro"]
    profile_name = str(pro_cfg["break_profile"])
    profile = BREAK_PENALTY_PROFILES[profile_name]
    weights = ScoreWeights()
    if profile_name != "default":
        weights = replace(weights, break_group=profile.recommended_group_weight)
    max_partitions = int(config.get("max_partitions", 8))

    def _build_policy(weight_key: str) -> ProPolicy:
        entry = config["weights"][weight_key]
        shared = _load_model(entry["path"], entry["sha256"])
        budget = RetrievalBudget.realtime(time_budget_sec=float(pro_cfg["retrieval_time_budget_sec"]))
        ranker = StructuralCandidateRanker(
            max_partitions=max_partitions,
            break_profile=profile,
            weights=weights,
            budget=budget,
        )
        return ProPolicy(
            shared.model,
            ranker=ranker,
            device="cpu",
            enabled=True,
            safe_gate_enabled=bool(pro_cfg["safe_gate_enabled"]),
            rules_enabled=bool(pro_cfg["rules_enabled"]),
            rules_time_budget_sec=pro_cfg["rules_time_budget_sec"],
            pure_exact_config=None,
        )

    _TRIBUTE_POLICIES = {
        "danks_p2": _build_policy("danks_p2"),
        "danks_pro": _build_policy("danks"),
    }


def _run_segment_leg(seg_seed: int, start_level: str, first_player: int, rounds_per_segment: int, leg: int) -> dict:
    import numpy as np
    import torch
    from DanKS.training.env_adapter import GuandanTrainingEnv

    assert _TRIBUTE_POLICIES is not None
    random.seed(seg_seed)
    np.random.seed(seg_seed)
    torch.manual_seed(seg_seed)
    env = GuandanTrainingEnv(
        mode="multi_round_tribute",
        rounds_per_segment=int(rounds_per_segment),
        max_steps_per_round=400,
        seed=seg_seed,
    )
    obs = env.reset_segment(level=start_level, first_player=first_player)
    # leg 0: danks_p2 = Team 0 (seats 0,2), danks_pro = Team 1 (seats 1,3)
    # leg 1: danks_pro = Team 0 (seats 0,2), danks_p2 = Team 1 (seats 1,3)
    p2_team = leg
    rounds: list[dict] = []
    latencies: dict[str, list[float]] = {"danks_p2": [], "danks_pro": []}

    while obs is not None:
        model_name = "danks_p2" if (obs.seat % 2 == p2_team) else "danks_pro"
        policy = _TRIBUTE_POLICIES[model_name]
        t0 = time.perf_counter()
        action_id, _record = policy.act(
            obs.hand,
            obs.context,
            obs.legal_actions,
            history=env.history,
        )
        elapsed = time.perf_counter() - t0
        latencies[model_name].append(float(elapsed))
        chosen = next((a for a in obs.legal_actions if a.index == action_id), None)
        if chosen is None:
            raise ValueError(f"ProPolicy returned unknown legal action index {action_id!r}")
        obs, outcome = env.step(chosen)
        if outcome is not None:
            if outcome.winner_team in (0, 1):
                p2_won = int(outcome.winner_team == p2_team)
                p2_grade = float(outcome.rewards[p2_team])
            else:
                p2_won = 0
                p2_grade = 0.0
            rounds.append(
                dict(
                    round_index=int(outcome.round_index),
                    level=str(outcome.level),
                    tribute_kind=str(outcome.tribute_kind),
                    winner_team=int(outcome.winner_team),
                    p2_team=int(p2_team),
                    p2_won=int(p2_won),
                    p2_grade=float(p2_grade),
                    truncated=bool(outcome.winner_team < 0),
                    steps=int(outcome.steps),
                )
            )
    return dict(
        leg=int(leg),
        p2_team=int(p2_team),
        rounds=rounds,
        latencies=latencies,
    )


def _execute_paired_segment(task: dict) -> dict:
    started = time.perf_counter()
    legs = [
        _run_segment_leg(
            int(task["seg_seed"]),
            str(task["start_level"]),
            int(task["first_player"]),
            int(task["rounds_per_segment"]),
            leg,
        )
        for leg in (0, 1)
    ]
    return dict(
        seg_id=int(task["seg_id"]),
        seed=int(task["seed"]),
        seg_seed=int(task["seg_seed"]),
        start_level=str(task["start_level"]),
        first_player=int(task["first_player"]),
        rounds_per_segment=int(task["rounds_per_segment"]),
        legs=legs,
        seconds=float(time.perf_counter() - started),
    )


def _bucket_stats(rows: list[dict]) -> dict:
    valid = [r for r in rows if not r.get("truncated")]
    n = len(valid)
    wins = sum(int(r["p2_won"]) for r in valid)
    grade_sum = sum(float(r["p2_grade"]) for r in valid)
    return dict(
        rounds=n,
        truncated=len(rows) - n,
        p2_wins=wins,
        v011_wins=n - wins,
        p2_win_rate=(wins / n) if n else None,
        p2_grade_sum=grade_sum,
        p2_mean_grade=(grade_sum / n) if n else None,
    )


def summarize_segments(segments: list[dict], *, planned_segments: int, rounds_per_segment: int, config: dict) -> dict:
    all_rounds: list[dict] = []
    seg_win_rates: list[float] = []
    seg_mean_grades: list[float] = []
    tribute_seg_win_rates: list[float] = []
    tribute_seg_grades: list[float] = []
    by_round_idx: dict[str, list[dict]] = {}
    by_tribute_kind: dict[str, list[dict]] = {}
    by_level: dict[str, list[dict]] = {}
    latencies: dict[str, list[float]] = {"danks_p2": [], "danks_pro": []}

    for seg in segments:
        seg_valid: list[dict] = []
        seg_trib: list[dict] = []
        for leg in seg["legs"]:
            for model_name in ("danks_p2", "danks_pro"):
                latencies[model_name].extend(leg["latencies"].get(model_name, ()))
            for r in leg["rounds"]:
                all_rounds.append(r)
                by_round_idx.setdefault(str(r["round_index"]), []).append(r)
                by_tribute_kind.setdefault(str(r["tribute_kind"]), []).append(r)
                by_level.setdefault(str(r["level"]), []).append(r)
                if not r.get("truncated"):
                    seg_valid.append(r)
                    if r["tribute_kind"] != "none":
                        seg_trib.append(r)
        if seg_valid:
            seg_win_rates.append(sum(r["p2_won"] for r in seg_valid) / len(seg_valid))
            seg_mean_grades.append(sum(r["p2_grade"] for r in seg_valid) / len(seg_valid))
        if seg_trib:
            tribute_seg_win_rates.append(sum(r["p2_won"] for r in seg_trib) / len(seg_trib))
            tribute_seg_grades.append(sum(r["p2_grade"] for r in seg_trib) / len(seg_trib))

    overall = _bucket_stats(all_rounds)
    overall["p2_win_rate_ci95"] = _bootstrap_ci(seg_win_rates)
    overall["p2_mean_grade_ci95"] = _bootstrap_ci(seg_mean_grades)

    any_tribute_rows = [r for r in all_rounds if r["tribute_kind"] != "none"]
    any_tribute = _bucket_stats(any_tribute_rows)
    any_tribute["p2_win_rate_ci95"] = _bootstrap_ci(tribute_seg_win_rates)
    any_tribute["p2_mean_grade_ci95"] = _bootstrap_ci(tribute_seg_grades)

    latency_summary = {}
    for model_name, vals in latencies.items():
        s = sorted(vals)
        n = len(s)
        latency_summary[model_name] = dict(
            decisions=n,
            mean_sec=(sum(s) / n) if n else None,
            p50_sec=_quantile(s, 0.50),
            p95_sec=_quantile(s, 0.95),
            p99_sec=_quantile(s, 0.99),
            max_sec=s[-1] if n else None,
            gt2_sec=sum(1 for t in s if t > 2.0),
        )

    return dict(
        schema="danks_cpu_tribute_eval_v1",
        candidate_sha256=config["weights"]["danks_p2"]["sha256"],
        candidate_label=config["weights"]["danks_p2"].get("label", "danks_p2"),
        baseline_sha256=config["weights"]["danks"]["sha256"],
        planned_segments=int(planned_segments),
        completed_segments=len(segments),
        rounds_per_segment=int(rounds_per_segment),
        complete=len(segments) == int(planned_segments),
        overall=overall,
        any_tribute=any_tribute,
        by_round_index={k: _bucket_stats(v) for k, v in sorted(by_round_idx.items())},
        by_tribute_kind={k: _bucket_stats(v) for k, v in sorted(by_tribute_kind.items())},
        by_level={k: _bucket_stats(v) for k, v in sorted(by_level.items())},
        latency=latency_summary,
    )


def _write_markdown(output: Path, summary: dict) -> None:
    ov = summary["overall"]
    tr = summary["any_tribute"]

    def _fmt_row(label: str, row: dict) -> str:
        wr = f"{row['p2_win_rate']:.2%}" if row["p2_win_rate"] is not None else "-"
        mg = f"{row['p2_mean_grade']:+.4f}" if row["p2_mean_grade"] is not None else "-"
        return f"| {label} | {row['rounds']} | {row['p2_wins']}:{row['v011_wins']} | {wr} | {row['p2_grade_sum']:+.1f} | {mg} |"

    lines = [
        "# 多局进贡/还贡确定性同牌评测 (danks_p2 vs danks_pro)",
        "",
        f"已完成 {summary['completed_segments']}/{summary['planned_segments']} 组对称 3 局段（总计 {ov['rounds']} 有效局）。",
        "",
        "| 分组 | 有效局数 | p2胜:v011胜 | p2胜率 | p2净级分 | p2场均净级分 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        _fmt_row("全部局 (Overall)", ov),
        _fmt_row("含进贡局 (single/double/anti)", tr),
    ]
    for kind, row in summary["by_tribute_kind"].items():
        lines.append(_fmt_row(f"tribute={kind}", row))
    for ridx, row in summary["by_round_index"].items():
        lines.append(_fmt_row(f"round_index={ridx}", row))
    lines.extend(["", "## 延迟统计", "", "| 模型 | 决策数 | Mean | P50 | P99 | Max | >2s |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for model_name, t in summary["latency"].items():
        if t["decisions"] > 0:
            lines.append(
                f"| {model_name} | {t['decisions']} | {t['mean_sec']:.4f}s | {t['p50_sec']:.4f}s | "
                f"{t['p99_sec']:.4f}s | {t['max_sec']:.4f}s | {t['gt2_sec']} |"
            )
    (output / "tribute_eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_tribute_eval(
    root: str | Path,
    output: str | Path,
    *,
    backend: str = "python",
    workers: int = 4,
    num_seeds: int = 8,
    rounds_per_segment: int = 3,
    max_hours: float = 2.5,
    base_seed: int = 20261201,
    levels: tuple[str, ...] = tuple("23456789TJQKA"),
) -> dict:
    common.configure_cpu()
    root_path = Path(root).resolve(strict=True)
    out_path = Path(output).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    config = common.resolve_config(root_path)
    if "danks_p2" not in config["weights"]:
        raise ValueError("tribute_eval requires phase2_eval config with danks_p2 weight")
    common.configure_imports(root_path, config)
    worker._configure_backend(backend)

    tasks: list[dict] = []
    seg_id = 0
    for s_idx in range(int(num_seeds)):
        seed = int(base_seed) + s_idx
        for level in levels:
            seg_seed = int(common.canonical_hash(["cpu-tribute-eval-v1", seed, level, seg_id])[:8], 16)
            tasks.append(
                dict(
                    seg_id=seg_id,
                    seed=seed,
                    seg_seed=seg_seed,
                    start_level=level,
                    first_player=seg_id % 4,
                    rounds_per_segment=int(rounds_per_segment),
                )
            )
            seg_id += 1

    started = time.monotonic()
    deadline = started + float(max_hours) * 3600.0
    _note(
        out_path,
        "start",
        planned_segments=len(tasks),
        planned_rounds=len(tasks) * 2 * int(rounds_per_segment),
        workers=workers,
        backend=backend,
        max_hours=round(float(max_hours), 3),
    )

    segments: list[dict] = []
    last_log = started

    def _accept(seg: dict) -> None:
        nonlocal last_log
        segments.append(seg)
        # Save per-segment compact receipt (drop raw per-decision latency arrays from individual file to stay compact)
        compact = {
            **{k: v for k, v in seg.items() if k != "legs"},
            "legs": [
                {
                    "leg": leg["leg"],
                    "p2_team": leg["p2_team"],
                    "rounds": leg["rounds"],
                    "decisions": {m: len(leg["latencies"][m]) for m in ("danks_p2", "danks_pro")},
                }
                for leg in seg["legs"]
            ],
        }
        common.save_json(out_path / f"segments/seg_{seg['seg_id']:04d}.json", compact)
        now = time.monotonic()
        if now - last_log >= 30.0 or len(segments) % 8 == 0 or len(segments) == len(tasks):
            summary = summarize_segments(
                segments,
                planned_segments=len(tasks),
                rounds_per_segment=int(rounds_per_segment),
                config=config,
            )
            common.save_json(out_path / "tribute_eval.json", summary)
            _write_markdown(out_path, summary)
            ov = summary["overall"]
            tr = summary["any_tribute"]
            _note(
                out_path,
                "progress",
                completed_segments=f"{len(segments)}/{len(tasks)}",
                rounds=ov["rounds"],
                p2_wr=f"{ov['p2_win_rate']:.3f}" if ov["p2_win_rate"] is not None else "-",
                p2_grade=f"{ov['p2_mean_grade']:+.3f}" if ov["p2_mean_grade"] is not None else "-",
                tribute_rounds=tr["rounds"],
                tribute_wr=f"{tr['p2_win_rate']:.3f}" if tr["p2_win_rate"] is not None else "-",
                elapsed_sec=round(now - started, 1),
            )
            last_log = now

    if int(workers) == 1:
        _init_tribute_worker(str(root_path), config, backend)
        for task in tasks:
            if time.monotonic() >= deadline:
                break
            _accept(_execute_paired_segment(task))
    else:
        with ProcessPoolExecutor(
            max_workers=int(workers),
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_tribute_worker,
            initargs=(str(root_path), config, backend),
        ) as pool:
            futures = {}
            next_idx = 0
            while futures or (next_idx < len(tasks) and time.monotonic() < deadline):
                while len(futures) < int(workers) and next_idx < len(tasks) and time.monotonic() < deadline:
                    task = tasks[next_idx]
                    next_idx += 1
                    futures[pool.submit(_execute_paired_segment, task)] = task
                if not futures:
                    break
                done, _ = wait(futures, timeout=10.0, return_when=FIRST_COMPLETED)
                for fut in done:
                    futures.pop(fut)
                    _accept(fut.result())

    summary = summarize_segments(
        segments,
        planned_segments=len(tasks),
        rounds_per_segment=int(rounds_per_segment),
        config=config,
    )
    summary["elapsed_sec"] = float(time.monotonic() - started)
    common.save_json(out_path / "tribute_eval.json", summary)
    _write_markdown(out_path, summary)
    _note(
        out_path,
        "complete" if summary["complete"] else "partial",
        completed_segments=f"{len(segments)}/{len(tasks)}",
        rounds=summary["overall"]["rounds"],
        p2_wr=summary["overall"]["p2_win_rate"],
        p2_mean_grade=summary["overall"]["p2_mean_grade"],
        tribute_wr=summary["any_tribute"]["p2_win_rate"],
        elapsed_sec=round(summary["elapsed_sec"], 1),
    )
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=("python", "native"), default="python")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--num-seeds", type=int, default=8)
    parser.add_argument("--rounds-per-segment", type=int, default=3)
    parser.add_argument("--max-hours", type=float, default=2.5)
    args = parser.parse_args(argv)
    try:
        run_tribute_eval(
            args.root,
            args.output,
            backend=args.backend,
            workers=args.workers,
            num_seeds=args.num_seeds,
            rounds_per_segment=args.rounds_per_segment,
            max_hours=args.max_hours,
        )
        return 0
    except Exception:
        common.save_json(Path(args.output) / "tribute_failure.json", dict(error=traceback.format_exc()))
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
