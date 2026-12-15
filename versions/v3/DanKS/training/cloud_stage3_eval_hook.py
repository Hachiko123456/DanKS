"""Stage 3 Every-20-Update Mirrored HCO Arena, FableDan Vaccine, & Blind Redline Hook.

Invoked automatically by ``DanKS.training.kaggle_online_ppo`` via ``--eval-hook-cmd``
(or standalone for baseline/final scoring). Returns exit code:
  - ``0``: Normal completion (and updates ``best_stage3_hco.pt`` + ``stage3_report.md``)
  - ``42``: Circuit-breaker early stop (severe regression detected at update >= 40)
"""
from __future__ import annotations

import os

for _thr_var in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(_thr_var, "1")

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch

from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.context import build_context
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.rules import normalize_kind
from DanKS.training.behavior_audit import run_endgame_2to3_audit
from DanKS.training.cloud_stage2_hco import (
    BOMB_KINDS,
    _danks_rank,
    _danks_seat,
    _engine_label,
    _has_any_control,
    _human_action_candidate,
    _infer_target,
    _normalize_moves,
    _select_action,
    compute_opening_strength_v3,
)
from DanKS.training.env_adapter import ALL_LEVELS, GuandanTrainingEnv, engine_hand_v3
from DanKS.training.featurizer import featurize_topk, history_features
from DanKS.training.fabledan_opponent import FableDanEnvRunner
from DanKS.training.kscb_shards import _match_human_slot
from DanKS.training.model import build_selector_from_checkpoint
from DanKS.training.schema import TOPK


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _log(msg: str, **kv: Any) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    extra = (" | " + " ".join(f"{k}={v}" for k, v in kv.items())) if kv else ""
    print(f"[{ts}][Stage3-EvalHook] {msg}{extra}", flush=True)


# ==================== Multi-Worker Eval State ====================
_WORKER: dict[str, Any] = {}


def _init_eval_worker(
    cand_ckpt: str,
    avg_ckpt: str,
    win_ckpt: str,
    fabledan_weights: str,
    fabledan_source: str,
    max_partitions: int,
    budget_sec: float,
) -> None:
    torch.set_num_threads(1)
    _WORKER["cand"] = build_selector_from_checkpoint(
        torch.load(cand_ckpt, map_location="cpu", weights_only=True), device="cpu"
    ).eval()
    _WORKER["avg"] = build_selector_from_checkpoint(
        torch.load(avg_ckpt, map_location="cpu", weights_only=True), device="cpu"
    ).eval()
    _WORKER["win"] = build_selector_from_checkpoint(
        torch.load(win_ckpt, map_location="cpu", weights_only=True), device="cpu"
    ).eval()
    _WORKER["ranker"] = StructuralCandidateRanker(max_partitions=max_partitions)
    _WORKER["budget"] = RetrievalBudget.realtime(budget_sec)
    if fabledan_weights:
        _WORKER["fabledan"] = FableDanEnvRunner(
            weights_path=fabledan_weights, source_dir=fabledan_source
        )
    else:
        _WORKER["fabledan"] = None


def _play_hco_mirror_pair(args: tuple[int, int]) -> dict[str, Any]:
    """Gate 1: Candidate (Seat t, argmax) + HCO-RoomAvg (Seat t+2, Top-p=0.9) vs 2 x HCO-Winner."""
    pair_id, base_seed = args
    level = ALL_LEVELS[pair_id % len(ALL_LEVELS)]
    opener = pair_id % 4
    deal_seed = base_seed * 100003 + pair_id * 173 + 29
    rng = np.random.default_rng(deal_seed + 31)

    ranker = _WORKER["ranker"]
    budget = _WORKER["budget"]
    m_cand = _WORKER["cand"]
    m_avg = _WORKER["avg"]
    m_win = _WORKER["win"]

    legs = []
    for test_seat in (0, 1):
        ranker.partitioner.clear_cache()
        env = GuandanTrainingEnv(mode="single_random_level", levels=(level,), seed=deal_seed)
        obs = env.reset_segment(level=level, first_player=opener)
        assert env.game is not None
        open_str = compute_opening_strength_v3(engine_hand_v3(env.game, test_seat), level)

        partner_seat = (test_seat + 2) % 4
        cand_team = test_seat % 2
        outcome = None
        cand_dw = False
        early_bombs = 0
        deg_turns = 0

        while outcome is None and obs is not None:
            seat = obs.seat
            pub = obs.context.public_counts
            min_opp = min([x for x in (pub[1], pub[3]) if x > 0], default=0)

            if seat == test_seat:
                act, deg = _select_action(
                    m_cand, ranker, budget, obs, legacy_v2=False, top_p=0.0, rng=rng
                )
                if act.kind in BOMB_KINDS and min_opp >= 16:
                    early_bombs += 1
                rem_h = list(obs.hand)
                if act.kind != "PASS":
                    for c in act.cards:
                        if c in rem_h:
                            rem_h.remove(c)
                    if 5 <= len(rem_h) <= 12 and not _has_any_control(rem_h, level):
                        cand_dw = True
            elif seat == partner_seat:
                act, deg = _select_action(
                    m_avg, ranker, budget, obs, legacy_v2=False, top_p=0.90, rng=rng
                )
            else:
                act, deg = _select_action(
                    m_win, ranker, budget, obs, legacy_v2=False, top_p=0.90, rng=rng
                )
            if deg >= 2:
                deg_turns += 1
            obs, outcome = env.step(act)

        assert outcome is not None
        grade = int(outcome.rank_inc) if outcome.winner_team == cand_team else -int(outcome.rank_inc)
        legs.append({
            "win": 1 if grade > 0 else 0,
            "grade": grade,
            "first": 1 if (outcome.first_seat % 2 == cand_team) else 0,
            "opening_strength": open_str,
            "dead_weight": 1 if cand_dw else 0,
            "early_bombs": early_bombs,
            "deg_turns": deg_turns,
        })
    return {"legs": legs}


def _play_fabledan_pair(args: tuple[int, int]) -> dict[str, Any]:
    """Gate 2: 2 x Candidate (argmax, NewRet-v3) vs 2 x FableDan (exact argmax)."""
    pair_id, base_seed = args
    fable = _WORKER["fabledan"]
    if fable is None:
        return {"legs": []}

    level = ALL_LEVELS[pair_id % len(ALL_LEVELS)]
    opener = pair_id % 4
    deal_seed = base_seed * 100003 + pair_id * 97 + 13
    rng = np.random.default_rng(deal_seed + 7)
    ranker = _WORKER["ranker"]
    budget = _WORKER["budget"]
    m_cand = _WORKER["cand"]

    legs = []
    for cand_team in (0, 1):
        ranker.partitioner.clear_cache()
        env = GuandanTrainingEnv(mode="single_random_level", levels=(level,), seed=deal_seed)
        obs = env.reset_segment(level=level, first_player=opener)
        outcome = None
        while outcome is None and obs is not None:
            if (obs.seat % 2) == cand_team:
                act, _ = _select_action(
                    m_cand, ranker, budget, obs, legacy_v2=False, top_p=0.0, rng=rng
                )
            else:
                act = fable.select_action(env, temperature=0.0, rng=None)
            obs, outcome = env.step(act)
        assert outcome is not None
        grade = int(outcome.rank_inc) if outcome.winner_team == cand_team else -int(outcome.rank_inc)
        legs.append({"win": 1 if grade > 0 else 0, "grade": grade})
    return {"legs": legs}


def _eval_blind_game(game: dict[str, Any]) -> dict[str, int]:
    """Gate 3: Evaluate Candidate alignment & redlines on 47 locked blind human games."""
    from guandan.engine.moves import Moves

    ranker = _WORKER["ranker"]
    budget = _WORKER["budget"]
    m_cand = _WORKER["cand"]
    ranker.partitioner.clear_cache()

    ms = int(game["my_seat"])
    lvl = str(game.get("level_label") or "2")
    wild = f"H{lvl}"
    hands = [list(game["all_init_hands"][s]) for s in range(4)]
    actions = game["all_actions"]
    cnt: Counter[str] = Counter()

    cur_lead: dict[str, Any] | None = None
    for ai, act in enumerate(actions):
        s = int(act["player"])
        hand = list(hands[s])
        rem = act["remaining_before"]
        free = bool(act["free_lead_before"])

        if s != ms and len(hand) > 0:
            moves = Moves()
            eh = [_engine_label(c) for c in hand]
            ok_leg = True
            if free or cur_lead is None:
                moves.parse_first_action(eh, hand.count(wild), lvl)
                ck, cr, cs, lp = "Lead", None, 0, None
            else:
                tgt = _infer_target(cur_lead["combo_name"], cur_lead["cards"], lvl)
                if not tgt:
                    ok_leg = False
                    ck, cr, cs, lp = "Lead", None, 0, None
                else:
                    moves.parse_second_action(eh, 0, lvl, tgt, None, None)
                    ck = normalize_kind(tgt[0])
                    cr = _danks_rank(tgt[1])
                    cs = len(tgt[2])
                    lp = _danks_seat(cur_lead["player"])

            if ok_leg:
                leg = _normalize_moves(moves.action_list)
                h_cand = _human_action_candidate(act, lvl)
                if len(leg) > 1 and h_cand is not None:
                    d_my = _danks_seat(s)
                    pc = [rem[(s - o) % 4] for o in range(4)]
                    played = [c for h in actions[:ai] for c in h["cards"]]
                    d_hist = []
                    for h in actions[max(0, ai - 24) : ai]:
                        if h["kind"] == "pass":
                            d_hist.append({"pos": _danks_seat(h["player"]), "kind": "PASS", "rank": None, "cards": []})
                        else:
                            ht = _infer_target(h["combo_name"], h["cards"], lvl)
                            d_hist.append({
                                "pos": _danks_seat(h["player"]),
                                "kind": h["combo_name"],
                                "rank": _danks_rank(ht[1]) if ht else None,
                                "cards": h["cards"],
                            })
                    ctx = build_context({
                        "my_seat": d_my,
                        "history_my_seat": d_my,
                        "curRank": lvl,
                        "public_counts": pc,
                        "current_kind": ck,
                        "current_rank": cr,
                        "current_size": cs,
                        "last_player": lp,
                        "played_cards": played,
                        "history": d_hist,
                    })
                    ranked = ranker.rank(hand, leg, ctx, top_k=TOPK, budget=budget)
                    slot = _match_human_slot(ranked, h_cand, cur_rank=lvl)
                    st_f, ca_f, ma_f = featurize_topk(hand, ctx, ranked, top_k=TOPK)
                    hi_f = history_features(d_hist, my_seat=d_my)
                    valid = (ma_f > 0.5)
                    valid[len(ranked) :] = False

                    with torch.inference_mode():
                        lg = m_cand.policy_forward(
                            torch.from_numpy(st_f).unsqueeze(0),
                            torch.from_numpy(ca_f).unsqueeze(0),
                            torch.from_numpy(ma_f).unsqueeze(0),
                            torch.from_numpy(hi_f).unsqueeze(0),
                        )[0].numpy()
                    pred_slot = int(np.where(valid, lg, -1e9).argmax())
                    pred_act = ranked[pred_slot].action

                    min_opp = min([x for x in (pc[1], pc[3]) if x > 0], default=0)
                    is_lead = ck == "Lead"
                    holder_is_opp = (not is_lead) and (lp is not None) and ((lp % 2) != (d_my % 2))
                    holder_is_pt = (not is_lead) and (lp is not None) and (lp == (d_my + 2) % 4)
                    pass_legal = any(a.kind == "PASS" for a in leg)

                    cnt["n_multi"] += 1
                    if slot is not None and pred_slot == slot:
                        cnt["top1_hit"] += 1
                    if holder_is_opp and pass_legal:
                        cnt["opp_follow_n"] += 1
                        if pred_act.kind == "PASS":
                            cnt["opp_pass"] += 1
                        if min_opp >= 16:
                            cnt["early_opp_follow_n"] += 1
                            if pred_act.kind == "PASS":
                                cnt["early_opp_pass"] += 1
                    if holder_is_pt and pass_legal and len(pred_act.cards) < len(hand):
                        cnt["pt_follow_n"] += 1
                        if pred_act.kind != "PASS":
                            cnt["pt_overcall"] += 1
                    if pred_act.kind in BOMB_KINDS:
                        cnt["bombs_total"] += 1
                        if min_opp >= 16:
                            cnt["bombs_early"] += 1

        if act["kind"] == "play":
            for c_lbl in act["cards"]:
                if c_lbl in hands[s]:
                    hands[s].remove(c_lbl)
            cur_lead = act
        else:
            if ai + 1 < len(actions) and actions[ai + 1]["trick"] != act["trick"]:
                cur_lead = None

    return dict(cnt)


def _format_stage3_markdown(board: dict[str, Any]) -> str:
    rows = board.get("evaluations", [])
    best_u = board.get("best_update")
    lines = [
        "# Stage 3 Cloud Human-Anchored PPO — Progress & Mirror Arena Leaderboard",
        "",
        f"- **Best Verified Checkpoint**: `u{best_u:06d}` (`best_stage3_hco.pt`)" if best_u is not None else "- **Best Verified Checkpoint**: pending gate pass",
        "- **Pre-Stage-3 Baseline (`u40 + NewRet-v3`)**: HCO WR = `54.00%` (`avg_grade = +0.275`), Weak `<4.5` WR = `~41.0%`, FableDan WR = `86.67%`",
        "",
        "| Update | HCO WR (300g) | HCO Grade | Weak `<4.5` WR | Strong `>=6.0` WR | FableDan WR | Blind Top-1 | Opp PASS | Pt Overcall | Endgame 2-3 | Gates |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        g1 = r["gate1_hco_mirror"]
        g2 = r["gate2_fabledan"]
        g3 = r["gate3_blind_redlines"]
        wk = f"{100*g1['weak_hand_lt45_wr']:.1f}%" if g1["weak_hand_lt45_wr"] is not None else "—"
        st = f"{100*g1['strong_hand_ge60_wr']:.1f}%" if g1["strong_hand_ge60_wr"] is not None else "—"
        fb = f"{100*g2['win_rate']:.1f}%" if g2["games"] > 0 else "—"
        tag = "PASS" if r["gates"]["PASS_DEPLOY_GATES"] else ("STOP42" if r["gates"]["CIRCUIT_BREAKER_TRIPPED"] else "HOLD")
        lines.append(
            f"| `u{r['update']:06d}` | **{100*g1['win_rate']:.2f}%** | {g1['avg_grade']:+.3f} | {wk} | {st} | {fb} | "
            f"{100*g3['top1_human_agreement']:.1f}% | {100*g3['opp_pass_rate']:.1f}% | {100*g3['partner_overcall_rate']:.1f}% | "
            f"{100*g3['endgame_2to3_acc']:.0f}% | `{tag}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage 3 every-20-update Mirrored HCO Arena & Redline Gate Evaluator.")
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--update", type=int, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--hco-avg-ckpt", type=Path, required=True)
    ap.add_argument("--hco-win-ckpt", type=Path, required=True)
    ap.add_argument("--blind-test-path", type=Path, required=True)
    ap.add_argument("--fabledan-weights", type=str, default="")
    ap.add_argument("--fabledan-source", type=str, default="")
    ap.add_argument("--hco-pairs", type=int, default=150, help="150 pairs = 300 mirrored HCO games")
    ap.add_argument("--fabledan-pairs", type=int, default=50, help="50 pairs = 100 mirrored FableDan games")
    ap.add_argument("--workers", type=int, default=max(2, min(14, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--max-partitions", type=int, default=6)
    ap.add_argument("--budget-sec", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    hco_p = 1 if args.smoke else args.hco_pairs
    fb_p = (1 if args.fabledan_weights else 0) if args.smoke else (args.fabledan_pairs if args.fabledan_weights else 0)
    blind_games = [json.loads(ln) for ln in args.blind_test_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.smoke:
        blind_games = blind_games[:2]

    _log(
        "Starting Stage 3 Gate Evaluation",
        update=args.update,
        hco_games=hco_p * 2,
        fabledan_games=fb_p * 2,
        blind_games=len(blind_games),
        workers=1 if args.smoke else args.workers,
    )

    if args.smoke or args.workers <= 1:
        _init_eval_worker(
            str(args.ckpt),
            str(args.hco_avg_ckpt),
            str(args.hco_win_ckpt),
            args.fabledan_weights,
            args.fabledan_source,
            args.max_partitions,
            args.budget_sec,
        )
        hco_res = [_play_hco_mirror_pair((i, args.seed + 500)) for i in range(hco_p)]
        fb_res = [_play_fabledan_pair((i, args.seed + 900)) for i in range(fb_p)]
        b_res = [_eval_blind_game(g) for g in blind_games]
    else:
        ctx_mp = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=ctx_mp,
            initializer=_init_eval_worker,
            initargs=(
                str(args.ckpt),
                str(args.hco_avg_ckpt),
                str(args.hco_win_ckpt),
                args.fabledan_weights,
                args.fabledan_source,
                args.max_partitions,
                args.budget_sec,
            ),
        ) as ex:
            hco_res = list(ex.map(_play_hco_mirror_pair, [(i, args.seed + 500) for i in range(hco_p)]))
            fb_res = list(ex.map(_play_fabledan_pair, [(i, args.seed + 900) for i in range(fb_p)])) if fb_p > 0 else []
            b_res = list(ex.map(_eval_blind_game, blind_games))

    # Endgame 2-3 synthetic unit tests
    m_local = build_selector_from_checkpoint(torch.load(args.ckpt, map_location="cpu", weights_only=True), device="cpu").eval()
    eg_audit = run_endgame_2to3_audit(m_local, device="cpu")
    eg_acc = float(eg_audit.get("endgame_2to3_keep_high_acc", 0.0))

    # Aggregate Gate 1 (Mirrored HCO Arena)
    hco_legs = [lg for r in hco_res for lg in r["legs"]]
    weak = [x for x in hco_legs if x["opening_strength"] < 4.5]
    strong = [x for x in hco_legs if x["opening_strength"] >= 6.0]
    g1 = {
        "games": len(hco_legs),
        "win_rate": round(float(np.mean([x["win"] for x in hco_legs])), 4) if hco_legs else 0.0,
        "avg_grade": round(float(np.mean([x["grade"] for x in hco_legs])), 4) if hco_legs else 0.0,
        "first_place_rate": round(float(np.mean([x["first"] for x in hco_legs])), 4) if hco_legs else 0.0,
        "weak_hand_lt45_games": len(weak),
        "weak_hand_lt45_wr": round(float(np.mean([x["win"] for x in weak])), 4) if weak else None,
        "strong_hand_ge60_games": len(strong),
        "strong_hand_ge60_wr": round(float(np.mean([x["win"] for x in strong])), 4) if strong else None,
        "cand_dead_weight_rate": round(float(np.mean([x["dead_weight"] for x in hco_legs])), 4) if hco_legs else 0.0,
        "cand_early_bombs_per_game": round(float(np.mean([x["early_bombs"] for x in hco_legs])), 4) if hco_legs else 0.0,
        "degraded_stage2_turns": sum(int(x["deg_turns"]) for x in hco_legs),
    }

    # Aggregate Gate 2 (FableDan Anti-Fragility Vaccine)
    fb_legs = [lg for r in fb_res for lg in r["legs"]]
    g2 = {
        "games": len(fb_legs),
        "win_rate": round(float(np.mean([x["win"] for x in fb_legs])), 4) if fb_legs else 0.0,
        "avg_grade": round(float(np.mean([x["grade"] for x in fb_legs])), 4) if fb_legs else 0.0,
    }

    # Aggregate Gate 3 (Blind 47-Game Human Alignment & Redlines)
    bc: Counter[str] = Counter()
    for part in b_res:
        bc.update(part)
    g3 = {
        "n_multi_turns": int(bc["n_multi"]),
        "top1_human_agreement": round(bc["top1_hit"] / max(1, bc["n_multi"]), 4),
        "opp_pass_rate": round(bc["opp_pass"] / max(1, bc["opp_follow_n"]), 4),
        "early_opp_pass_rate": round(bc["early_opp_pass"] / max(1, bc["early_opp_follow_n"]), 4),
        "partner_overcall_rate": round(bc["pt_overcall"] / max(1, bc["pt_follow_n"]), 4),
        "early_bomb_share": round(bc["bombs_early"] / max(1, bc["bombs_total"]), 4),
        "endgame_2to3_acc": round(eg_acc, 4),
    }

    fb_ok = (g2["games"] == 0) or (g2["win_rate"] >= 0.78)
    redline_ok = (
        g3["partner_overcall_rate"] <= 0.16
        and 0.30 <= g3["opp_pass_rate"] <= 0.56
        and g3["endgame_2to3_acc"] >= 0.85
    )
    deploy_pass = bool((g1["win_rate"] >= 0.56) and fb_ok and redline_ok and g1["degraded_stage2_turns"] == 0)
    circuit_breaker = bool(
        (not args.smoke)
        and args.update >= 40
        and (
            g1["win_rate"] < 0.48
            or (g2["games"] > 0 and g2["win_rate"] < 0.70)
            or g3["partner_overcall_rate"] > 0.25
        )
    )
    composite = round(g1["win_rate"] + 0.04 * g1["avg_grade"], 5)

    entry = {
        "update": int(args.update),
        "ckpt": str(args.ckpt),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "composite_score": composite,
        "gate1_hco_mirror": g1,
        "gate2_fabledan": g2,
        "gate3_blind_redlines": g3,
        "gates": {
            "fabledan_vaccine_ok": fb_ok,
            "blind_redlines_ok": redline_ok,
            "PASS_DEPLOY_GATES": deploy_pass,
            "CIRCUIT_BREAKER_TRIPPED": circuit_breaker,
        },
    }

    eval_dir = args.output_dir / "stage3_evals"
    eval_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(eval_dir / f"eval_u{args.update:06d}.json", entry)

    lb_path = args.output_dir / "stage3_leaderboard.json"
    if lb_path.is_file():
        board = json.loads(lb_path.read_text(encoding="utf-8"))
    else:
        board = {"best_update": None, "best_composite": -999.0, "evaluations": []}

    board["evaluations"] = [e for e in board.get("evaluations", []) if int(e["update"]) != int(args.update)]
    board["evaluations"].append(entry)
    board["evaluations"].sort(key=lambda e: int(e["update"]))

    # Publish best_stage3_hco.pt atomically whenever composite improves (preferring gate-passing entries)
    if (deploy_pass or board["best_update"] is None) and composite > float(board.get("best_composite", -999.0)):
        board["best_update"] = int(args.update)
        board["best_composite"] = composite
        best_dst = args.output_dir / "best_stage3_hco.pt"
        tmp_pt = best_dst.with_suffix(".pt.tmp")
        shutil.copy2(args.ckpt, tmp_pt)
        tmp_pt.replace(best_dst)
        sha = _sha256_file(best_dst)
        (args.output_dir / "best_stage3_hco.sha256").write_text(f"{sha}  best_stage3_hco.pt\n", encoding="utf-8")
        board["best_sha256"] = sha
        _log("Published new best_stage3_hco.pt", update=args.update, hco_wr=g1["win_rate"], grade=g1["avg_grade"], sha256=sha[:12])

    _atomic_write_json(lb_path, board)
    (args.output_dir / "stage3_report.md").write_text(_format_stage3_markdown(board), encoding="utf-8")

    _log(
        "Completed Stage 3 Gate Eval",
        update=args.update,
        hco_wr=g1["win_rate"],
        hco_grade=g1["avg_grade"],
        weak_wr=g1["weak_hand_lt45_wr"],
        fb_wr=g2["win_rate"],
        opp_pass=g3["opp_pass_rate"],
        pt_oc=g3["partner_overcall_rate"],
        deploy_pass=deploy_pass,
        circuit_breaker=circuit_breaker,
    )
    return 42 if circuit_breaker else 0


if __name__ == "__main__":
    raise SystemExit(main())
