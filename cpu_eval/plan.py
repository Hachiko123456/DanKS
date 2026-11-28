"""A fixed, balanced plan independent of model outcomes and worker count."""
from __future__ import annotations

import random

from .common import canonical_hash


MODELS = {"danks", "danks_pro", "danks_p2", "fabledan", "danzero"}


def build_plan(config):
    seeds = list(config["seeds"])
    levels = list(config["levels"])
    first = list(config["first_seats"])
    comparisons = [list(c) for c in config["comparisons"]]
    if (not seeds or len(set(seeds))!=len(seeds) or any(type(s) is not int for s in seeds)
            or not levels or len(set(levels))!=len(levels) or any(v not in "23456789TJQKA" or len(v)!=1 for v in levels)
            or not first or len(set(first))!=len(first) or any(type(v) is not int or v not in range(4) for v in first)):
        raise ValueError("Invalid seeds/levels/opening seats")
    if (len({tuple(c) for c in comparisons})!=len(comparisons)
            or any(len(c)!=2 or c[0]==c[1] or not set(c)<=MODELS for c in comparisons)):
        raise ValueError("Invalid/duplicate model comparisons")
    cases, jobs = [], []
    for seed_index,seed in enumerate(seeds):
        for level in levels:
            for opening in first:
                case_id = len(cases)
                case_seed = int(canonical_hash(["cpu-round-robin-case-v1",seed,level,opening])[:8],16)
                deck = list(range(108));random.Random(case_seed).shuffle(deck)
                case = dict(pair_id=case_id,level=level,first=opening,
                            hands=[deck[p*27:(p+1)*27] for p in range(4)],seed=case_seed)
                cases.append(case)
                for comp in comparisons:
                    job_id=f"{'_vs_'.join(comp)}-s{seed_index:02d}-c{case_id:04d}"
                    jobs.append(dict(job_id=job_id,comparison=comp,case=case,seed=seed,seed_index=seed_index))
    plan=dict(schema="cpu_paired_plan_v1",seeds=seeds,levels=levels,first_seats=first,
              comparisons=comparisons,cases=cases,jobs=jobs,games=len(jobs)*2)
    plan["plan_hash"]=canonical_hash(plan)
    return plan
