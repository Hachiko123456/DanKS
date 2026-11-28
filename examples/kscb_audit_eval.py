"""Stage 2A: KSCB full replay audit + v0.1.1 human-alignment diagnostics (0 GPU)."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.scoring import BREAK_PENALTY_PROFILES, ScoreWeights
from DanKS.training.featurizer import featurize_topk
from DanKS.training.kscb_replay import (
    PINNED_KSCB_COMMIT,
    PINNED_KSCB_SHA256,
    iter_kscb_matches,
    replay_kscb_round,
)
from DanKS.training.model import build_selector_from_checkpoint
from DanKS.training.schema import TOPK


def _bucket_stats() -> dict[str, float]:
    return dict(
        total=0,
        non_trivial=0,
        in_top10=0,
        top1_on_covered=0,
        top3_on_covered=0,
        top1_overall=0,
        nll_sum=0.0,
        nll_count=0,
    )


def _record(bucket: dict[str, float], *, covered: bool, rank_slot: int | None, nll: float | None, trivial: bool) -> None:
    bucket["total"] += 1
    if not trivial:
        bucket["non_trivial"] += 1
    if covered:
        bucket["in_top10"] += 1
        if rank_slot == 0:
            bucket["top1_on_covered"] += 1
            bucket["top1_overall"] += 1
        if rank_slot is not None and rank_slot < 3:
            bucket["top3_on_covered"] += 1
        if nll is not None and math.isfinite(nll):
            bucket["nll_sum"] += nll
            bucket["nll_count"] += 1


def _finalize(bucket: dict[str, float]) -> dict[str, float | int | None]:
    total = int(bucket["total"])
    cov = int(bucket["in_top10"])
    nll_n = int(bucket["nll_count"])
    return dict(
        total=total,
        non_trivial=int(bucket["non_trivial"]),
        top10_coverage=(cov / total) if total else None,
        top1_on_covered=(int(bucket["top1_on_covered"]) / cov) if cov else None,
        top3_on_covered=(int(bucket["top3_on_covered"]) / cov) if cov else None,
        top1_overall=(int(bucket["top1_overall"]) / total) if total else None,
        mean_nll=(bucket["nll_sum"] / nll_n) if nll_n else None,
    )


def run_replay_audit(dataset_path: Path, *, max_matches: int | None = None) -> dict:
    started = time.perf_counter()
    split_matches = Counter()
    split_rounds_ok = Counter()
    split_rounds_total = Counter()
    reasons = Counter()
    levels_ok = Counter()
    tribute_ok = Counter()
    value_valid_ok = 0
    decisions_ok = 0

    for sample_id, split, match in iter_kscb_matches(dataset_path, max_matches=max_matches):
        split_matches[split] += 1
        for ri, round_obj in enumerate(match.get("rounds", ())):
            split_rounds_total[split] += 1
            res = replay_kscb_round(sample_id, ri, round_obj, build_observations=False)
            reasons[res.reason] += 1
            if res.ok:
                split_rounds_ok[split] += 1
                levels_ok[res.level] += 1
                tribute_ok[res.tribute_kind] += 1
                if res.value_valid:
                    value_valid_ok += 1
                # Count play/pass events for verified round
                decisions_ok += sum(1 for e in round_obj.get("events", ()) if e.get("event_id") in (3, 4))

    total_rounds = sum(split_rounds_total.values())
    ok_rounds = sum(split_rounds_ok.values())
    return dict(
        pinned_commit=PINNED_KSCB_COMMIT,
        sha256=PINNED_KSCB_SHA256,
        elapsed_sec=round(time.perf_counter() - started, 2),
        matches_scanned=sum(split_matches.values()),
        rounds_total=total_rounds,
        rounds_ok=ok_rounds,
        round_pass_rate=(ok_rounds / total_rounds) if total_rounds else 0.0,
        decisions_ok=decisions_ok,
        value_valid_rounds=value_valid_ok,
        split_matches=dict(split_matches),
        split_rounds_ok=dict(split_rounds_ok),
        reasons=dict(reasons.most_common()),
        levels_ok=dict(sorted(levels_ok.items())),
        tribute_ok=dict(tribute_ok),
    )


@torch.inference_mode()
def run_policy_diagnostics(
    dataset_path: Path,
    checkpoint_path: Path,
    *,
    split: str = "val",
    max_decisions: int = 3000,
    retrieval_budget_sec: float = 1.5,
) -> dict:
    started = time.perf_counter()
    torch.set_num_threads(1)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_selector_from_checkpoint(payload, device="cpu").eval()
    budget = RetrievalBudget.realtime(time_budget_sec=retrieval_budget_sec)

    overall = _bucket_stats()
    non_trivial_only = _bucket_stats()
    by_phase = defaultdict(_bucket_stats)      # lead vs follow
    by_pass = defaultdict(_bucket_stats)       # PASS vs Play
    by_level_grp = defaultdict(_bucket_stats)  # level_2 vs level_3_to_K vs level_A
    by_tribute = defaultdict(_bucket_stats)    # none vs single vs double vs anti
    by_kind = defaultdict(_bucket_stats)       # human action kind
    by_hand_size = defaultdict(_bucket_stats)  # opening(>18), mid(9..18), endgame(<=8)
    rank_times: list[float] = []
    rounds_evaluated = 0

    for sample_id, _sp, match in iter_kscb_matches(dataset_path, splits={split}):
        for ri, round_obj in enumerate(match.get("rounds", ())):
            if overall["total"] >= max_decisions:
                break
            res = replay_kscb_round(sample_id, ri, round_obj, build_observations=True)
            if not res.ok:
                continue
            rounds_evaluated += 1
            ranker = StructuralCandidateRanker(
                max_partitions=8,
                break_profile=BREAK_PENALTY_PROFILES["default"],
                weights=ScoreWeights(),
                budget=budget,
            )
            for dec in res.decisions:
                if overall["total"] >= max_decisions:
                    break
                trivial = len(dec.legal_actions) <= 1
                t0 = time.perf_counter()
                rows = ranker.rank(list(dec.hand), dec.legal_actions, dec.context, top_k=TOPK)
                rank_times.append(time.perf_counter() - t0)

                ordered_ids = [int(r.action.index) for r in rows]
                human_idx = int(dec.human_action.index)
                covered = human_idx in ordered_ids
                rank_slot = None
                nll = None
                if covered:
                    state, cands, mask = featurize_topk(list(dec.hand), dec.context, rows, top_k=TOPK)
                    logits, _val = model(
                        torch.as_tensor(state, dtype=torch.float32)[None],
                        torch.as_tensor(cands, dtype=torch.float32)[None],
                        torch.as_tensor(mask, dtype=torch.float32)[None],
                        torch.as_tensor(dec.history, dtype=torch.float32)[None],
                    )
                    active_logits = logits[0, : len(rows)]
                    target_slot = ordered_ids.index(human_idx)
                    order = torch.argsort(active_logits, descending=True).tolist()
                    rank_slot = order.index(target_slot)
                    nll = float(F.cross_entropy(active_logits[None], torch.tensor([target_slot])).item())

                kwargs = dict(covered=covered, rank_slot=rank_slot, nll=nll, trivial=trivial)
                _record(overall, **kwargs)
                if not trivial:
                    _record(non_trivial_only, **kwargs)
                phase_key = "lead" if dec.context.current_kind == "Lead" else "follow"
                _record(by_phase[phase_key], **kwargs)
                _record(by_pass["PASS" if dec.human_action.kind == "PASS" else "Play"], **kwargs)
                lvl_key = "level_2" if dec.level == "2" else ("level_A" if dec.level == "A" else "level_3_to_K")
                _record(by_level_grp[lvl_key], **kwargs)
                _record(by_tribute[dec.tribute_kind], **kwargs)
                _record(by_kind[dec.human_action.kind], **kwargs)
                hs = len(dec.hand)
                hs_key = "opening_gt18" if hs > 18 else ("mid_9_18" if hs >= 9 else "endgame_le8")
                _record(by_hand_size[hs_key], **kwargs)
        if overall["total"] >= max_decisions:
            break

    times = sorted(rank_times)
    return dict(
        split=split,
        rounds_evaluated=rounds_evaluated,
        decisions_evaluated=int(overall["total"]),
        retrieval_budget_sec=retrieval_budget_sec,
        elapsed_sec=round(time.perf_counter() - started, 2),
        rank_latency=dict(
            p50=times[int(0.50 * (len(times) - 1))] if times else None,
            p95=times[int(0.95 * (len(times) - 1))] if times else None,
            p99=times[int(0.99 * (len(times) - 1))] if times else None,
            max=times[-1] if times else None,
            gt2=sum(1 for t in times if t > 2.0),
        ),
        overall=_finalize(overall),
        non_trivial=_finalize(non_trivial_only),
        by_phase={k: _finalize(v) for k, v in sorted(by_phase.items())},
        by_pass={k: _finalize(v) for k, v in sorted(by_pass.items())},
        by_level_group={k: _finalize(v) for k, v in sorted(by_level_grp.items())},
        by_tribute={k: _finalize(v) for k, v in sorted(by_tribute.items())},
        by_kind={k: _finalize(v) for k, v in sorted(by_kind.items())},
        by_hand_size={k: _finalize(v) for k, v in sorted(by_hand_size.items())},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/guandan_matches.jsonl.gz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/top10_selector_v3_online.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/phase2_kscb/kscb_audit_report.json"))
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--max-audit-matches", type=int, default=None)
    parser.add_argument("--max-eval-decisions", type=int, default=3000)
    parser.add_argument("--retrieval-budget-sec", type=float, default=1.5)
    parser.add_argument("--skip-policy-eval", action="store_true")
    args = parser.parse_args()

    replay_summary = run_replay_audit(args.dataset, max_matches=args.max_audit_matches)
    report: dict = dict(replay_audit=replay_summary)
    if not args.skip_policy_eval:
        report["policy_diagnostics"] = run_policy_diagnostics(
            args.dataset,
            args.checkpoint,
            split=args.split,
            max_decisions=args.max_eval_decisions,
            retrieval_budget_sec=args.retrieval_budget_sec,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
