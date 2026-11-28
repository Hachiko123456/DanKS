"""Per-comparison paired statistics; failed/incomplete jobs are never losses."""
from __future__ import annotations

from collections import Counter
import random

from .common import save_json


_PRO_MODELS = frozenset({"danks_pro", "danks_p2"})


def _ci(values, seed=20261119):
    if len(values)<2:
        return None
    rng=random.Random(seed)
    means=sorted(sum(values[rng.randrange(len(values))] for _ in values)/len(values) for _ in range(3000))
    return [means[75],means[2924]]


def _quantile(sorted_values, q):
    if not sorted_values:
        return None
    idx = min(len(sorted_values) - 1, max(0, int((len(sorted_values) - 1) * q)))
    return sorted_values[idx]


def _telemetry(receipts, models):
    by_model = {m: dict(times=[], budget_hits=0, stage1=0, stage2=0,
                        safe_gate_masked=0, rules_overrides=0,
                        endgame_attempts=0, endgame_completes=0,
                        endgame_overrides=0, endgame_timeouts=0, endgame_errors=0)
                for m in models}
    for r in receipts:
        for g in r["games"]:
            for row in g.get("decisions") or ():
                if row.get("action_id") is None:
                    continue
                bucket = by_model.get(row.get("model"))
                if bucket is None:
                    continue
                sec = row.get("seconds")
                if type(sec) in (int, float):
                    bucket["times"].append(float(sec))
                diag = row.get("diagnostics") or {}
                if row.get("model") in _PRO_MODELS:
                    if diag.get("budget_hit"):
                        bucket["budget_hits"] += 1
                    stage = diag.get("degradation_stage", 0)
                    if stage == 1:
                        bucket["stage1"] += 1
                    elif stage >= 2:
                        bucket["stage2"] += 1
                    if diag.get("safe_gate_masked_count", 0) > 0:
                        bucket["safe_gate_masked"] += 1
                    if diag.get("rules_applied"):
                        bucket["rules_overrides"] += 1
                    reason = diag.get("endgame_reason") or ""
                    status = diag.get("endgame_status") or ""
                    if reason and reason != "above_pure_exact_threshold":
                        bucket["endgame_attempts"] += 1
                        if reason == "public_table_error" or status == "verification_error":
                            bucket["endgame_errors"] += 1
                        elif status == "time_budget_exceeded":
                            bucket["endgame_timeouts"] += 1
                        elif status == "complete":
                            bucket["endgame_completes"] += 1
                    if diag.get("endgame_applied"):
                        bucket["endgame_overrides"] += 1
    out = {}
    for m, bucket in by_model.items():
        times = sorted(bucket["times"])
        n = len(times)
        entry = dict(
            decisions=n,
            mean_sec=(sum(times) / n) if n else None,
            p50_sec=_quantile(times, 0.50),
            p95_sec=_quantile(times, 0.95),
            p99_sec=_quantile(times, 0.99),
            max_sec=times[-1] if n else None,
            gt2_sec=sum(1 for t in times if t > 2.0),
            gt5_sec=sum(1 for t in times if t > 5.0),
            gt10_sec=sum(1 for t in times if t > 10.0),
        )
        if m in _PRO_MODELS:
            entry.update(
                budget_hits=bucket["budget_hits"],
                stage1_count=bucket["stage1"],
                stage2_count=bucket["stage2"],
                safe_gate_masked_steps=bucket["safe_gate_masked"],
                rules_overrides=bucket["rules_overrides"],
                endgame_attempts=bucket["endgame_attempts"],
                endgame_completes=bucket["endgame_completes"],
                endgame_overrides=bucket["endgame_overrides"],
                endgame_timeouts=bucket["endgame_timeouts"],
                endgame_errors=bucket["endgame_errors"],
            )
        out[m] = entry
    return out


def summarize(receipts,plan):
    groups={tuple(c):[] for c in plan["comparisons"]}
    expected={j["job_id"]:j for j in plan["jobs"]};seen=set()
    for receipt in receipts:
        key=receipt["job_id"]
        if key in seen or key not in expected or not receipt.get("verified"):
            raise ValueError("Unverified, duplicate or unexpected receipt")
        seen.add(key);job=expected[key]
        if receipt["comparison"]!=job["comparison"] or receipt["case"]!=job["case"]:
            raise ValueError("Receipt differs from its planned model pair or deal")
        games=receipt["games"]
        if len(games)!=2 or {g["leg"] for g in games}!={0,1}:
            raise ValueError("Only complete two-leg pairs may enter statistics")
        groups[tuple(job["comparison"])].append(receipt)
    comparisons={}
    for comp,rs in groups.items():
        wins=scores=steps=0;pairwins=[];pairscore=[];by_level={};by_seed={}
        for r in rs:
            pw=ps=0
            for g in r["games"]:
                result=g["result"];team=g["leg"]
                won=int(result["winner_team"]==team);score=result["team_scores"][team]
                pw+=won;ps+=score;steps+=result["steps"]
            wins+=pw;scores+=ps;pairwins.append(pw/2);pairscore.append(ps/2)
            for key,container in ((r["case"]["level"],by_level),(str(r["seed"]),by_seed)):
                row=container.setdefault(key,dict(games=0,wins_a=0,levels_a=0))
                row["games"]+=2;row["wins_a"]+=pw;row["levels_a"]+=ps
        total=2*len(rs)
        comparisons["_vs_".join(comp)]=dict(model_a=comp[0],model_b=comp[1],pairs=len(rs),games=total,
            wins_a=wins,wins_b=total-wins,win_rate_a=wins/total if total else None,
            levels_a=scores,mean_levels_a=scores/total if total else None,
            win_rate_a_ci95=_ci(pairwins),mean_levels_a_ci95=_ci(pairscore),
            paired_outcomes=dict(Counter(pairwins)),steps=steps,by_level=by_level,by_seed=by_seed,
            telemetry=_telemetry(rs, comp))
    return dict(plan_hash=plan["plan_hash"],planned_games=plan["games"],verified_games=2*len(receipts),
                verified_pairs=len(receipts),complete=len(receipts)==len(plan["jobs"]),comparisons=comparisons,
                bootstrap=dict(unit="paired_deal",samples=3000,seed=20261119),
                caveat="Single deal, no tribute/upgrade match; no wall-clock timeout adjudication.")


def write_reports(output,receipts,plan):
    from pathlib import Path
    result=summarize(receipts,plan)
    save_json(Path(output)/"summary.json",result)
    lines=["# CPU 同牌换边评测", "", f"已完整核验 {result['verified_games']}/{result['planned_games']} 局。", "",
           "| 对阵 | 完整局数 | A胜:B胜 | A胜率 | A团队净级分 | A场均净级分 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,row in result["comparisons"].items():
        wr=f"{row['win_rate_a']:.2%}" if row["games"] else "待运行"
        ml=f"{row['mean_levels_a']:+.4f}" if row["games"] else "-"
        lines.append(f"| {name} | {row['games']} | {row['wins_a']}:{row['wins_b']} | {wr} | {row['levels_a']} | {ml} |")
    telemetry_rows=[]
    for name,row in result["comparisons"].items():
        for model,t in row.get("telemetry",{}).items():
            if t.get("decisions",0)>0:
                extra=""
                if model in _PRO_MODELS:
                    extra=(f"budget={t['budget_hits']}(s1={t['stage1_count']},s2={t['stage2_count']}), "
                           f"sg={t['safe_gate_masked_steps']}, rules={t['rules_overrides']}, "
                           f"eg={t['endgame_completes']}/{t['endgame_attempts']}(ov={t['endgame_overrides']},to={t['endgame_timeouts']},err={t['endgame_errors']})")
                telemetry_rows.append(
                    f"| {name} | {model} | {t['decisions']} | {t['p50_sec']:.3f}s | {t['p99_sec']:.3f}s | {t['max_sec']:.3f}s | {t['gt2_sec']} | {extra} |"
                )
    if telemetry_rows:
        lines.extend(["", "## 延迟与组件触发统计", "",
                      "| 对阵 | 模型 | 决策数 | P50 | P99 | Max | >2s | Phase1 组件明细 |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
                      *telemetry_rows])
    lines.extend(["", "仅纳入完整核验的同牌两腿；区间按整组发牌重采样。详细分级牌、种子和区间见 summary.json。", "",
                  "本轮不进贡、不跨局升级，无墙钟超时判负；运行进度不代表全部计划完成。"])
    (Path(output)/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return result
