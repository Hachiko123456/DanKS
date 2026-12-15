"""Stage 2 Cloud Pure-Blood Human-Clone Opponent (HCO) Trainer & 5D Turing Scorecard.

Designed strictly for cloud GPU+CPU execution (Colab / remote Linux VM; only a
tiny ``--smoke`` preflight should ever be run locally).

Pipeline stages (resumable in ``--out-dir``):
  1. **Step 2A (NewRet-v3 + 3-Seat TeamBelief Feature Extraction)**:
     - Replays pinned KSCB human matches (``guandan_matches.jsonl.gz``) and
       anonymized Tencent Daguandan live room captures (``room_train.jsonl``,
       ``room_val.jsonl``) through the exact Guandan engine and ``NewRet-v3``
       ``StructuralCandidateRanker``, extracting compact ``fp16`` Top-10 shards
       plus binary ``uint8`` 3-seat ``team_belief`` ground-truth response labels.
  2. **Step 2B (100% Pure-Blood Supervised Training + Convex Platt Calibration)**:
     - Hard cryptographic lock refuses to train or fit temperatures on
       ``room_blind_test_47.jsonl`` (SHA-256 verified).
     - Initializes ``EfficientTeamBeliefTop10Selector`` from **100% fresh random
       weights** (zero RL / FableDan / DanZero heritage).
     - Pretrains ``hco_kscb_pretrain.pt`` on KSCB human turns with joint policy
       CE + pairwise margin + 3-seat TeamBelief BCE + grade value MSE.
     - Fine-tunes two specialized pure-human mirrors with ``room_val`` NLL early
       stopping and exact 1D convex Platt Temperature Scaling ``T*`` baked into
       ``policy_head[-1]``:
         * ``hco_room_avg.pt`` (``HCO-RoomAvg``): mirrors a random live room
           wild partner (trained across all real room human seats).
         * ``hco_winner.pt`` (``HCO-Winner``): mirrors strong winning live room
           human opponents (trained on clean winning human seats + KSCB winners).
  3. **Step 2C (Automated 5-Dimension Quantitative Turing Scorecard)**:
     - Dim 1: Unseen Human Action Agreement on ``room_blind_test_47.jsonl``
       (all ~2,195 multi-choice human turns, counting ``miss_topk`` as 0).
     - Dim 2: Tactical Behavioral Distribution Alignment vs empirical humans.
     - Dim 3: Probability Calibration (15-bin ECE & NLL on unseen blind turns).
     - Dim 4: Closed-Loop Multi-Step Self-Rollout Trajectory Health (``HCO-Winner``
       vs ``HCO-RoomAvg`` with calibrated ``Top-p=0.90`` human sampling).
     - Dim 5: "Old ``u40`` Mirror Validity Test" (``Old u40 + NewRet-v2``
       partnered with ``HCO-RoomAvg`` vs ``2 x HCO-Winner`` on mirrored deals,
       plus ``Upgraded u40 + NewRet-v3`` pre-Stage-3 benchmark).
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
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.cards import action_type_size, card_rank, heart_level_card, normalize_cards
from DanKS.retrieval.context import RetrievalContext, build_context
from DanKS.retrieval.models import ActionCandidate, Partition
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.rules import is_bomb_kind, normalize_kind, normalize_rank
import DanKS.retrieval.ranker as _ranker_mod
import DanKS.retrieval.tempo as _tempo_mod
from DanKS.training.accelerator import initialize_device, seed_accelerator
from DanKS.training.behavior_audit import compute_logit_l2_loss, soften_policy_head
from DanKS.training.checkpoint_manager import build_selector_checkpoint_payload
from DanKS.training.env_adapter import ALL_LEVELS, GuandanTrainingEnv
from DanKS.training.featurizer import featurize_topk, history_features
from DanKS.training.kscb_replay import match_split, replay_kscb_round
from DanKS.training.kscb_shards import _match_human_slot, _open_kscb_text, _safe_fp16, _train_quality_reject_reason
from DanKS.training.model import (
    EfficientTeamBeliefTop10Selector,
    build_selector_from_checkpoint,
    pairwise_margin_loss,
)
from DanKS.training.schema import (
    CANDIDATE_DIM,
    HISTORY_EVENT_DIM,
    HISTORY_LENGTH,
    STATE_DIM,
    TEAM_BELIEF_POS_WEIGHTS,
    TEAM_BELIEF_SEAT_COUNT,
    TEAM_BELIEF_TARGET_DIM,
    TOPK,
)
from DanKS.training.team_belief import build_team_belief_labels


# Cryptographic anti-leakage lock for the 47 unseen games from 2026-12-05
LOCKED_BLIND_TEST_SHA256 = "368c35f0a9ba128a22176c63ade3b1303b204730fd35ab351685dd199892c116"

BOMB_KINDS = frozenset({"Bomb", "StraightFlush", "FourKings"})
COMBO_TO_ENGINE = {
    "Single": "Single",
    "Pair": "Pair",
    "Triple": "Trips",
    "TriplePlus": "ThreeWithTwo",
    "Straight": "Straight",
    "StraightPair": "ThreePair",
    "StraightTriple": "TwoTrips",
    "Bomb": "Bomb",
    "StraightFlush": "StraightFlush",
    "FourKings": "FourKings",
}
DANKS_TO_ENGINE_JOKER = {"BJ": "SB", "RJ": "HR"}
ENGINE_TO_DANKS_JOKER = {"SB": "BJ", "HR": "RJ"}
RANK_ORDER = "A23456789TJQKA"


def _log(stage: str, msg: str, **kv: Any) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    extra = (" | " + " ".join(f"{k}={v}" for k, v in kv.items())) if kv else ""
    print(f"[{ts}][Stage2-HCO][{stage}] {msg}{extra}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_not_blind_test(path: Path, role: str) -> None:
    digest = sha256_file(path)
    if digest == LOCKED_BLIND_TEST_SHA256 or "blind_test" in path.name.lower():
        raise RuntimeError(
            f"SECURITY/LEAKAGE BLOCK: {role} ({path}) matches locked blind test set ({digest[:16]})!"
        )


def _atomic_save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _atomic_save_pt(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ==================== Legacy NewRet-v2 Scoped Context (for Dim 5 Old u40) ====================
def _legacy_v2_must_block(ctx: RetrievalContext) -> float:
    kind = normalize_kind(ctx.current_kind)
    if kind == "Lead":
        return 0.0
    target_size = max(1, ctx.current_size or action_type_size(kind))
    rel_last = ((int(ctx.last_player) - int(ctx.my_seat)) % 4) if ctx.last_player is not None else -1
    best = 0.0
    for rel_seat, pos_factor in ((1, 1.0), (3, 0.7)):
        left = ctx.public_counts[rel_seat]
        if left <= 0:
            continue
        if rel_last == rel_seat and left <= target_size:
            best = max(best, 1.0)
        elif left <= target_size:
            best = max(best, 0.82 * pos_factor)
        elif left <= target_size + 2:
            best = max(best, 0.52 * pos_factor)
    return max(0.0, min(1.0, best))


def _legacy_v2_tempo_features_from_context(
    partition: Partition,
    tempo_ctx: _tempo_mod.TempoContext,
    retake_count: float | None = None,
    ctx: RetrievalContext | None = None,
) -> _tempo_mod.TempoFeatures:
    my_steps = float(partition.hand_count)
    if retake_count is None:
        if ctx is None:
            raise ValueError("ctx is required when retake_count is not provided")
        retake_count = _tempo_mod._retake_count(partition, ctx)
    can_race = (
        1.0
        if (my_steps <= 2 and retake_count >= 0.5)
        or (my_steps <= tempo_ctx.opponent_min_steps_min and retake_count >= 1.25)
        else 0.0
    )
    return _tempo_mod.TempoFeatures(
        my_min_steps=my_steps,
        partner_min_steps=tempo_ctx.partner_min_steps,
        opponent_min_steps_min=tempo_ctx.opponent_min_steps_min,
        opponent_short_pressure=tempo_ctx.opponent_short_pressure,
        my_retake_count=retake_count,
        partner_follow_help=tempo_ctx.partner_follow_help,
        must_block=tempo_ctx.must_block,
        can_race=can_race,
    )


@contextmanager
def use_legacy_retv2():
    """Temporarily switch single-threaded ranker calls to exact pre-Stage-1 NewRet-v2."""
    orig_cd = _ranker_mod.control_deficit_and_role_potential
    orig_pl = _ranker_mod.posterior_lead_potential
    orig_pd = _ranker_mod.prune_dominated_lead_candidates
    orig_t_tf = _tempo_mod.tempo_features_from_context
    orig_r_tf = _ranker_mod.tempo_features_from_context
    orig_mb = _tempo_mod._must_block
    try:
        _ranker_mod.control_deficit_and_role_potential = lambda *a, **kw: 0.0
        _ranker_mod.posterior_lead_potential = lambda *a, **kw: 0.0
        _ranker_mod.prune_dominated_lead_candidates = lambda cands, *a, **kw: cands
        _tempo_mod._must_block = _legacy_v2_must_block
        _tempo_mod.tempo_features_from_context = _legacy_v2_tempo_features_from_context
        _ranker_mod.tempo_features_from_context = _legacy_v2_tempo_features_from_context
        yield
    finally:
        _ranker_mod.control_deficit_and_role_potential = orig_cd
        _ranker_mod.posterior_lead_potential = orig_pl
        _ranker_mod.prune_dominated_lead_candidates = orig_pd
        _tempo_mod._must_block = orig_mb
        _tempo_mod.tempo_features_from_context = orig_t_tf
        _ranker_mod.tempo_features_from_context = orig_r_tf


# ==================== Stage 0 Corrected Opening Hand Strength ====================
def compute_opening_strength_v3(hand: list[str], level: str) -> float:
    """Stage-0 corrected opening strength without level-bomb double counting."""
    wild = heart_level_card(level)
    n_rj = sum(1 for c in hand if c == "RJ")
    n_bj = sum(1 for c in hand if c == "BJ")
    n_wild = sum(1 for c in hand if c == wild)

    non_jw = [c for c in hand if c not in ("RJ", "BJ") and c != wild]
    by_suit: dict[str, Counter[str]] = defaultdict(Counter)
    by_rank: Counter[str] = Counter()
    for c in non_jw:
        by_suit[c[0]][c[1]] += 1
        by_rank[c[1]] += 1

    # Detect natural straight flushes first
    used_in_sf: Counter[str] = Counter()
    n_sf = 0
    for s in ("S", "H", "C", "D"):
        sc = Counter(by_suit[s])
        for st in range(9, -1, -1):
            seq = RANK_ORDER[st : st + 5]
            while all(sc[r] >= 1 for r in seq):
                for r in seq:
                    sc[r] -= 1
                    used_in_sf[f"{s}{r}"] += 1
                n_sf += 1

    rem_rank: Counter[str] = Counter()
    for c in non_jw:
        if used_in_sf[c] > 0:
            used_in_sf[c] -= 1
        else:
            rem_rank[c[1]] += 1

    bomb_score = 2.60 * n_sf
    if n_rj + n_bj == 4:
        bomb_score += 4.20

    non_bomb_rank: Counter[str] = Counter()
    for r, cnt in rem_rank.items():
        if cnt >= 6:
            bomb_score += 3.60
        elif cnt == 5:
            bomb_score += 2.90
        elif cnt == 4:
            bomb_score += 2.10
        else:
            non_bomb_rank[r] = cnt

    plain_lvl = non_bomb_rank.get(level, 0)
    aces = 0 if level == "A" else non_bomb_rank.get("A", 0)
    kings = 0 if level == "K" else non_bomb_rank.get("K", 0)

    high_cards = 1.55 * n_rj + 1.15 * n_bj + 1.60 * n_wild + 0.55 * plain_lvl + 0.35 * aces + 0.20 * kings

    low_ranks = [r for r in "23456789T" if r != level]
    loose_low_1s = sum(1 for r in low_ranks if non_bomb_rank.get(r, 0) == 1)
    penalty = 0.0
    if loose_low_1s > 4:
        penalty += 0.35 * (loose_low_1s - 4)
    if (n_rj + n_bj + n_wild) == 0:
        penalty += 0.50

    return round(max(0.0, high_cards + bomb_score - penalty), 3)


def _has_any_control(hand: list[str], level: str) -> bool:
    wild = heart_level_card(level)
    rc: Counter[str] = Counter()
    for c in hand:
        if c in ("BJ", "RJ") or c == wild:
            return True
        rk = card_rank(c)
        if rk == level:
            return True
        rc[rk] += 1
        if rc[rk] >= 4:
            return True
    return False


# ==================== Room Game Replay & Turn Helpers ====================
def _engine_label(card: str) -> str:
    return DANKS_TO_ENGINE_JOKER.get(card, card)


def _to_danks_label(card: str) -> str:
    return ENGINE_TO_DANKS_JOKER.get(card, card)


def _danks_seat(wire_seat: int) -> int:
    return (-int(wire_seat)) % 4


def _danks_rank(rk: str | None) -> str | None:
    return {"B": "BJ", "R": "RJ"}.get(rk, rk) if rk is not None else None


def _infer_target(combo: str, cards: list[str], lvl: str) -> list[Any] | None:
    from guandan.engine.python_rules import _sequence_value, _triple_plus_value

    ek = COMBO_TO_ENGINE.get(combo)
    if not ek or not cards:
        return None
    ec = [_engine_label(c) for c in cards]
    wild = f"H{lvl}"
    if ek == "FourKings":
        return ["FourKings", "R", ec]
    if ek == "Single":
        c = ec[0]
        return ["Single", "R" if c == "HR" else ("B" if c == "SB" else c[1]), ec]
    if ek in ("Pair", "Trips", "Bomb"):
        nw = [c for c in ec if c != wild]
        rk = lvl if not nw else ("R" if nw[0] == "HR" else ("B" if nw[0] == "SB" else nw[0][1]))
        return [ek, rk, ec]
    if ek == "ThreeWithTwo":
        rk = _triple_plus_value(ec, lvl) or lvl
        return ["ThreeWithTwo", rk, ec]
    if ek in ("Straight", "StraightFlush"):
        rk = _sequence_value(ec, lvl, 1)
        return [ek, rk, ec] if rk else None
    if ek == "ThreePair":
        rk = _sequence_value(ec, lvl, 2)
        return [ek, rk, ec] if rk else None
    if ek == "TwoTrips":
        rk = _sequence_value(ec, lvl, 3)
        return [ek, rk, ec] if rk else None
    return None


def _normalize_moves(raw_rows: list[Any]) -> list[ActionCandidate]:
    out: list[ActionCandidate] = []
    for index, row in enumerate(raw_rows):
        kind_raw, rank_raw, cards_raw = row
        if str(kind_raw) == "PASS":
            out.append(ActionCandidate(index=index, kind="PASS", cards=(), rank="PASS"))
            continue
        kind = normalize_kind(str(kind_raw))
        rank = normalize_rank(rank_raw)
        cards = tuple(normalize_cards(_to_danks_label(str(c)) for c in cards_raw))
        out.append(ActionCandidate(index=index, kind=kind, cards=cards, rank=rank))
    return out


def _human_action_candidate(act_dict: dict[str, Any], lvl: str) -> ActionCandidate | None:
    if act_dict["kind"] == "pass":
        return ActionCandidate(index=-1, kind="PASS", cards=(), rank="PASS")
    tgt = _infer_target(act_dict["combo_name"], act_dict["cards"], lvl)
    if tgt is None:
        return None
    return ActionCandidate(
        index=-1,
        kind=normalize_kind(str(tgt[0])),
        cards=tuple(normalize_cards(act_dict["cards"])),
        rank=normalize_rank(_danks_rank(tgt[1])),
    )


# ==================== Step 2A: Multi-Worker Shard Extraction ====================
_EXTRACT_RANKER: StructuralCandidateRanker | None = None
_EXTRACT_BUDGET: RetrievalBudget | None = None


def _init_extract_worker(max_partitions: int, budget_sec: float) -> None:
    global _EXTRACT_RANKER, _EXTRACT_BUDGET
    torch.set_num_threads(1)
    _EXTRACT_RANKER = StructuralCandidateRanker(max_partitions=max_partitions)
    _EXTRACT_BUDGET = RetrievalBudget.realtime(budget_sec)


def _extract_room_game_worker(game: dict[str, Any]) -> dict[str, Any]:
    from guandan.engine.moves import Moves

    assert _EXTRACT_RANKER is not None and _EXTRACT_BUDGET is not None
    ranker = _EXTRACT_RANKER
    ranker.partitioner.clear_cache()

    ms = int(game["my_seat"])
    lvl = str(game.get("level_label") or "2")
    wild = f"H{lvl}"
    hands = [list(game["all_init_hands"][s]) for s in range(4)]
    seat_grades = [float(x) / 3.0 for x in game["seat_grades"]]
    clean_winners = set(int(x) for x in game.get("clean_winner_human_seats", []))
    winners = set(int(x) for x in game.get("winner_human_seats", []))
    actions = game["all_actions"]

    states, cands, masks, hists = [], [], [], []
    tb_labels_list, tb_masks_list = [], []
    targets, returns, clean_flags, win_flags = [], [], [], []
    n_multi = 0
    n_covered = 0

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
                if len(leg) > 1:
                    h_cand = _human_action_candidate(act, lvl)
                    if h_cand is not None:
                        n_multi += 1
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
                        ranked = ranker.rank(hand, leg, ctx, top_k=TOPK, budget=_EXTRACT_BUDGET)
                        slot = _match_human_slot(ranked, h_cand, cur_rank=lvl)
                        if slot is not None and 0 <= slot < TOPK:
                            n_covered += 1
                            st_f, ca_f, ma_f = featurize_topk(hand, ctx, ranked, top_k=TOPK)
                            hi_f = history_features(d_hist, my_seat=d_my)
                            danks_all_hands = [list(hands[(-ds) % 4]) for ds in range(4)]
                            tb_lbl, tb_msk = build_team_belief_labels(
                                danks_all_hands,
                                actor_seat=d_my,
                                ctx=ctx,
                                candidates=ranked,
                                capacity=TOPK,
                                partitioner=ranker.partitioner,
                            )
                            states.append(_safe_fp16(st_f))
                            cands.append(_safe_fp16(ca_f))
                            masks.append((ma_f > 0.5).astype(np.uint8))
                            hists.append(_safe_fp16(hi_f))
                            tb_labels_list.append((tb_lbl > 0.5).astype(np.uint8))
                            tb_masks_list.append((tb_msk > 0.5).astype(np.uint8))
                            targets.append(int(slot))
                            returns.append(float(seat_grades[s]))
                            clean_flags.append(1 if s in clean_winners else 0)
                            win_flags.append(1 if s in winners else 0)

        if act["kind"] == "play":
            for c in act["cards"]:
                if c in hands[s]:
                    hands[s].remove(c)
            cur_lead = act
        else:
            if ai + 1 < len(actions) and actions[ai + 1]["trick"] != act["trick"]:
                cur_lead = None

    return {
        "n_multi": n_multi,
        "n_covered": n_covered,
        "states": states,
        "cands": cands,
        "masks": masks,
        "hists": hists,
        "tb_labels": tb_labels_list,
        "tb_masks": tb_masks_list,
        "targets": targets,
        "returns": returns,
        "clean_flags": clean_flags,
        "win_flags": win_flags,
    }


def _extract_kscb_match_worker(args: tuple[str, int]) -> dict[str, Any]:
    raw_line, max_rows_per_match = args
    assert _EXTRACT_RANKER is not None and _EXTRACT_BUDGET is not None
    ranker = _EXTRACT_RANKER
    ranker.partitioner.clear_cache()

    match_obj = json.loads(raw_line)
    sample_id = str(match_obj.get("sample_id") or match_obj.get("_id") or match_obj.get("id") or "")
    split = match_split(sample_id)
    if split not in ("train", "val"):
        return {"split": split, "n_multi": 0, "n_covered": 0, "rows": []}

    rows = []
    n_multi = 0
    n_covered = 0
    rounds = match_obj.get("rounds") or match_obj.get("games") or []
    for r_idx, round_obj in enumerate(rounds):
        res = replay_kscb_round(sample_id, r_idx, round_obj)
        if not res.ok:
            continue
        for dec in res.decisions:
            if len(dec.legal_actions) <= 1:
                continue
            n_multi += 1
            ranked = ranker.rank(dec.hand, dec.legal_actions, dec.context, top_k=TOPK, budget=_EXTRACT_BUDGET)
            slot = _match_human_slot(ranked, dec.human_action, cur_rank=dec.level)
            if slot is None or not (0 <= slot < TOPK):
                continue
            n_covered += 1
            st_f, ca_f, ma_f = featurize_topk(dec.hand, dec.context, ranked, top_k=TOPK)
            tb_lbl, tb_msk = build_team_belief_labels(
                dec.all_hands,
                actor_seat=dec.seat,
                ctx=dec.context,
                candidates=ranked,
                capacity=TOPK,
                partitioner=ranker.partitioner,
            )
            is_win = bool(dec.value_valid and dec.value_target is not None and float(dec.value_target) > 0.0)
            is_clean = bool(is_win and (_train_quality_reject_reason(dec) is None))
            val_ret = float(dec.value_target) / 3.0 if (dec.value_valid and dec.value_target is not None) else 0.0
            rows.append((
                _safe_fp16(st_f),
                _safe_fp16(ca_f),
                (ma_f > 0.5).astype(np.uint8),
                _safe_fp16(dec.history),
                (tb_lbl > 0.5).astype(np.uint8),
                (tb_msk > 0.5).astype(np.uint8),
                int(slot),
                float(np.clip(val_ret, -1.0, 1.0)),
                1 if is_clean else 0,
                1 if is_win else 0,
            ))
            if max_rows_per_match > 0 and len(rows) >= max_rows_per_match:
                break
        if max_rows_per_match > 0 and len(rows) >= max_rows_per_match:
            break

    return {"split": split, "n_multi": n_multi, "n_covered": n_covered, "rows": rows}


def _pack_shard_npz(out_path: Path, parts: list[dict[str, Any]], *, from_tuples: bool = False) -> dict[str, Any]:
    if from_tuples:
        all_rows = [r for p in parts for r in p["rows"]]
        if not all_rows:
            raise RuntimeError(f"zero extracted rows for {out_path}")
        state = np.stack([r[0] for r in all_rows], axis=0)
        cands = np.stack([r[1] for r in all_rows], axis=0)
        masks = np.stack([r[2] for r in all_rows], axis=0)
        hists = np.stack([r[3] for r in all_rows], axis=0)
        tb_lbl = np.stack([r[4] for r in all_rows], axis=0)
        tb_msk = np.stack([r[5] for r in all_rows], axis=0)
        targets = np.asarray([r[6] for r in all_rows], dtype=np.int8)
        returns = np.asarray([r[7] for r in all_rows], dtype=np.float32)
        clean_f = np.asarray([r[8] for r in all_rows], dtype=np.uint8)
        win_f = np.asarray([r[9] for r in all_rows], dtype=np.uint8)
    else:
        states_l = [x for p in parts for x in p["states"]]
        if not states_l:
            raise RuntimeError(f"zero extracted rows for {out_path}")
        state = np.stack(states_l, axis=0)
        cands = np.stack([x for p in parts for x in p["cands"]], axis=0)
        masks = np.stack([x for p in parts for x in p["masks"]], axis=0)
        hists = np.stack([x for p in parts for x in p["hists"]], axis=0)
        tb_lbl = np.stack([x for p in parts for x in p["tb_labels"]], axis=0)
        tb_msk = np.stack([x for p in parts for x in p["tb_masks"]], axis=0)
        targets = np.asarray([x for p in parts for x in p["targets"]], dtype=np.int8)
        returns = np.asarray([x for p in parts for x in p["returns"]], dtype=np.float32)
        clean_f = np.asarray([x for p in parts for x in p["clean_flags"]], dtype=np.uint8)
        win_f = np.asarray([x for p in parts for x in p["win_flags"]], dtype=np.uint8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez_compressed(
        tmp,
        state=state,
        candidates=cands,
        mask=masks,
        history=hists,
        tb_labels=tb_lbl,
        tb_mask=tb_msk,
        action=targets,
        returns=returns,
        is_clean_winner=clean_f,
        is_winner=win_f,
    )
    tmp.replace(out_path)
    n_multi = sum(int(p["n_multi"]) for p in parts)
    n_cov = sum(int(p["n_covered"]) for p in parts)
    return {
        "rows": int(len(targets)),
        "clean_winner_rows": int(clean_f.sum()),
        "winner_rows": int(win_f.sum()),
        "n_multi": n_multi,
        "top10_coverage": round(n_cov / max(1, n_multi), 4),
    }


def extract_all_v3_shards(
    *,
    kscb_path: Path,
    room_train_path: Path,
    room_val_path: Path,
    shard_dir: Path,
    workers: int,
    max_kscb_train_rows: int,
    max_kscb_val_rows: int,
    max_partitions: int,
    budget_sec: float,
    smoke: bool,
    force: bool,
) -> dict[str, Any]:
    _assert_not_blind_test(room_train_path, "room_train_path")
    _assert_not_blind_test(room_val_path, "room_val_path")

    kscb_train_npz = shard_dir / "kscb_train_v3.npz"
    kscb_val_npz = shard_dir / "kscb_val_v3.npz"
    room_train_npz = shard_dir / "room_train_v3.npz"
    room_val_npz = shard_dir / "room_val_v3.npz"
    meta_json = shard_dir / "shards_v3_summary.json"

    if not force and all(p.is_file() for p in (kscb_train_npz, kscb_val_npz, room_train_npz, room_val_npz, meta_json)):
        _log("Step2A", "Found cached NewRet-v3 shards; reusing", dir=shard_dir)
        return json.loads(meta_json.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    summary: dict[str, Any] = {}

    # 1) Room train & val
    for split_name, jsonl_path, out_npz in (
        ("room_train", room_train_path, room_train_npz),
        ("room_val", room_val_path, room_val_npz),
    ):
        games = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if smoke:
            games = games[:2]
        _log("Step2A", f"Extracting {split_name} under NewRet-v3", games=len(games), workers=workers)
        ts = time.perf_counter()
        if smoke or workers <= 1:
            _init_extract_worker(max_partitions, budget_sec)
            parts = [_extract_room_game_worker(g) for g in games]
        else:
            parts = []
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=ctx_mp,
                initializer=_init_extract_worker,
                initargs=(max_partitions, budget_sec),
            ) as ex:
                for p in ex.map(_extract_room_game_worker, games, chunksize=2):
                    parts.append(p)
        info = _pack_shard_npz(out_npz, parts, from_tuples=False)
        info["elapsed_sec"] = round(time.perf_counter() - ts, 1)
        summary[split_name] = info
        _log("Step2A", f"Finished {split_name}", **info)

    # 2) KSCB train & val
    ts = time.perf_counter()
    max_matches_scan = 4 if smoke else 260
    max_per_match = 25 if smoke else 650
    raw_lines: list[str] = []
    with _open_kscb_text(kscb_path) as fh:
        for ln in fh:
            if ln.strip():
                raw_lines.append(ln)
                if len(raw_lines) >= max_matches_scan:
                    break

    _log("Step2A", "Extracting KSCB human matches under NewRet-v3", matches=len(raw_lines), workers=workers)
    train_parts: list[dict[str, Any]] = []
    val_parts: list[dict[str, Any]] = []
    train_cnt = 0
    val_cnt = 0
    if smoke or workers <= 1:
        _init_extract_worker(max_partitions, budget_sec)
        for ln in raw_lines:
            p = _extract_kscb_match_worker((ln, max_per_match))
            if p["split"] == "train" and train_cnt < max_kscb_train_rows:
                need = max_kscb_train_rows - train_cnt
                p["rows"] = p["rows"][:need]
                train_parts.append(p)
                train_cnt += len(p["rows"])
            elif p["split"] == "val" and val_cnt < max_kscb_val_rows:
                need = max_kscb_val_rows - val_cnt
                p["rows"] = p["rows"][:need]
                val_parts.append(p)
                val_cnt += len(p["rows"])
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx_mp,
            initializer=_init_extract_worker,
            initargs=(max_partitions, budget_sec),
        ) as ex:
            futs = [ex.submit(_extract_kscb_match_worker, (ln, max_per_match)) for ln in raw_lines]
            for fut in as_completed(futs):
                p = fut.result()
                if p["split"] == "train" and train_cnt < max_kscb_train_rows:
                    need = max_kscb_train_rows - train_cnt
                    p["rows"] = p["rows"][:need]
                    train_parts.append(p)
                    train_cnt += len(p["rows"])
                elif p["split"] == "val" and val_cnt < max_kscb_val_rows:
                    need = max_kscb_val_rows - val_cnt
                    p["rows"] = p["rows"][:need]
                    val_parts.append(p)
                    val_cnt += len(p["rows"])

    # Fallback in tiny --smoke mode if first 4 matches all hashed to 'train'
    if not val_parts and train_parts:
        half = max(1, len(train_parts[0]["rows"]) // 2)
        val_parts = [{"split": "val", "n_multi": half, "n_covered": half, "rows": train_parts[0]["rows"][-half:]}]

    summary["kscb_train"] = _pack_shard_npz(kscb_train_npz, train_parts, from_tuples=True)
    summary["kscb_val"] = _pack_shard_npz(kscb_val_npz, val_parts, from_tuples=True)
    summary["kscb_elapsed_sec"] = round(time.perf_counter() - ts, 1)
    summary["total_elapsed_sec"] = round(time.perf_counter() - t0, 1)
    _atomic_save_json(meta_json, summary)
    _log("Step2A", "All NewRet-v3 shards ready", kscb_train=summary["kscb_train"]["rows"], kscb_val=summary["kscb_val"]["rows"])
    return summary


# ==================== Step 2B: Pure-Blood Supervised Training & Platt Calibration ====================
class ShardMemoryPool:
    def __init__(self, npz_path: Path, *, only_clean_winner: bool = False) -> None:
        with np.load(npz_path, allow_pickle=False) as d:
            sel = np.ones(len(d["action"]), dtype=bool)
            if only_clean_winner:
                sel = d["is_clean_winner"] > 0
                if int(sel.sum()) == 0:
                    sel = np.ones(len(d["action"]), dtype=bool)
            self.state = d["state"][sel]
            self.candidates = d["candidates"][sel]
            self.mask = d["mask"][sel]
            self.history = d["history"][sel]
            self.tb_labels = d["tb_labels"][sel]
            self.tb_mask = d["tb_mask"][sel]
            self.action = d["action"][sel]
            self.returns = d["returns"][sel]

    def __len__(self) -> int:
        return int(len(self.action))

    def slice_batch(self, indices: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "state": torch.as_tensor(self.state[indices], dtype=torch.float32, device=device),
            "candidates": torch.as_tensor(self.candidates[indices], dtype=torch.float32, device=device),
            "mask": torch.as_tensor(self.mask[indices], dtype=torch.float32, device=device),
            "history": torch.as_tensor(self.history[indices], dtype=torch.float32, device=device),
            "tb_labels": torch.as_tensor(self.tb_labels[indices], dtype=torch.float32, device=device),
            "tb_mask": torch.as_tensor(self.tb_mask[indices], dtype=torch.float32, device=device),
            "action": torch.as_tensor(self.action[indices], dtype=torch.long, device=device),
            "returns": torch.as_tensor(self.returns[indices], dtype=torch.float32, device=device),
        }

    @staticmethod
    def concat(pools: list["ShardMemoryPool"]) -> "ShardMemoryPool":
        obj = object.__new__(ShardMemoryPool)
        obj.state = np.concatenate([p.state for p in pools], axis=0)
        obj.candidates = np.concatenate([p.candidates for p in pools], axis=0)
        obj.mask = np.concatenate([p.mask for p in pools], axis=0)
        obj.history = np.concatenate([p.history for p in pools], axis=0)
        obj.tb_labels = np.concatenate([p.tb_labels for p in pools], axis=0)
        obj.tb_mask = np.concatenate([p.tb_mask for p in pools], axis=0)
        obj.action = np.concatenate([p.action for p in pools], axis=0)
        obj.returns = np.concatenate([p.returns for p in pools], axis=0)
        return obj


def compute_ece_15bin(probs: np.ndarray, valid_mask: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Compute Top-1 confidence Expected Calibration Error (ECE) over 15 bins."""
    if len(targets) == 0:
        return 0.0
    masked_p = np.where(valid_mask > 0, probs, -1.0)
    pred = masked_p.argmax(axis=-1)
    conf = masked_p[np.arange(len(targets)), pred]
    acc = (pred == targets).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(targets))
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        sel = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(sel.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[sel].mean()) - float(conf[sel].mean()))
    return round(float(ece), 5)


@torch.no_grad()
def evaluate_pool(
    model: EfficientTeamBeliefTop10Selector,
    pool: ShardMemoryPool,
    device: torch.device,
    *,
    batch_size: int = 512,
) -> dict[str, Any]:
    model.eval()
    logits_all, masks_all, y_all, tb_ok_list = [], [], [], []
    n = len(pool)
    for start in range(0, n, batch_size):
        idx = np.arange(start, min(n, start + batch_size))
        b = pool.slice_batch(idx, device)
        logits, _, belief = model.forward_with_team_belief(b["state"], b["candidates"], b["mask"], b["history"])
        eff = b["tb_mask"].unsqueeze(-1)
        tb_acc = (((belief >= 0) == (b["tb_labels"] >= 0.5)).float() * eff).sum() / (eff.sum() * belief.shape[-1]).clamp_min(1.0)
        tb_ok_list.append(float(tb_acc.item()) * len(idx))
        logits_all.append(logits.cpu().numpy())
        masks_all.append(b["mask"].cpu().numpy())
        y_all.append(b["action"].cpu().numpy())

    lg = np.concatenate(logits_all, axis=0)
    mk = np.concatenate(masks_all, axis=0)
    y = np.concatenate(y_all, axis=0)

    masked_lg = np.where(mk > 0, lg, -1e9)
    mx = masked_lg.max(axis=-1, keepdims=True)
    ex = np.where(mk > 0, np.exp(np.clip(masked_lg - mx, -80.0, 0.0)), 0.0)
    probs = ex / np.clip(ex.sum(axis=-1, keepdims=True), 1e-12, None)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-12, 1.0)
    nll = float(-np.mean(np.log(p_true)))
    pred = masked_lg.argmax(axis=-1)
    top1 = float(np.mean(pred == y))
    top3_idx = np.argsort(-masked_lg, axis=-1)[:, :3]
    top3 = float(np.mean((top3_idx == y[:, None]).any(axis=-1)))
    ece = compute_ece_15bin(probs, mk, y)

    return {
        "n": int(len(y)),
        "nll": round(nll, 4),
        "top1_covered": round(top1, 4),
        "top3_covered": round(top3, 4),
        "ece": round(ece, 4),
        "tb_acc": round(sum(tb_ok_list) / max(1, n), 4),
        "_raw_logits": lg,
        "_raw_mask": mk,
        "_raw_y": y,
    }


def fit_convex_platt_temperature(logits: np.ndarray, mask: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Exact global optimum on strictly convex 1D categorical NLL wrt beta = 1 / T."""
    lg = np.asarray(logits, dtype=np.float64)
    mk = np.asarray(mask, dtype=np.float64) > 0.5
    yt = np.asarray(y, dtype=np.int64)

    def _nll_for_beta(beta: float) -> float:
        scaled = np.where(mk, lg * beta, -1e12)
        mx = scaled.max(axis=-1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.where(mk, np.exp(np.clip(scaled - mx, -80.0, 0.0)), 0.0), axis=-1))
        chosen = scaled[np.arange(len(yt)), yt]
        return float(np.mean(lse - chosen))

    before_nll = _nll_for_beta(1.0)
    grid = np.linspace(0.25, 3.0, 276)
    vals = [_nll_for_beta(float(b)) for b in grid]
    best_i = int(np.argmin(vals))
    lo = float(grid[max(0, best_i - 1)])
    hi = float(grid[min(len(grid) - 1, best_i + 1)])

    # Golden-section refinement to <1e-5 precision
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(28):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if _nll_for_beta(c) < _nll_for_beta(d):
            hi = d
        else:
            lo = c
    beta_star = 0.5 * (lo + hi)
    t_star = 1.0 / beta_star
    after_nll = _nll_for_beta(beta_star)

    scaled = np.where(mk, lg * beta_star, -1e12)
    mx = scaled.max(axis=-1, keepdims=True)
    ex = np.where(mk, np.exp(np.clip(scaled - mx, -80.0, 0.0)), 0.0)
    probs = ex / np.clip(ex.sum(axis=-1, keepdims=True), 1e-12, None)
    after_ece = compute_ece_15bin(probs, mk.astype(np.uint8), yt)

    return {
        "temperature_star": round(float(t_star), 5),
        "output_scale_beta": round(float(beta_star), 5),
        "val_nll_before": round(before_nll, 4),
        "val_nll_after": round(after_nll, 4),
        "val_ece_after": round(after_ece, 4),
    }


def _train_loop(
    model: EfficientTeamBeliefTop10Selector,
    train_pool: ShardMemoryPool,
    val_pool: ShardMemoryPool,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr_max: float,
    lr_min: float,
    weight_decay: float,
    tb_coef: float,
    margin_coef: float,
    val_coef: float,
    logit_l2_coef: float,
    seed: int,
    tag: str,
) -> tuple[EfficientTeamBeliefTop10Selector, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_max, weight_decay=weight_decay)
    pos_weight = torch.tensor(TEAM_BELIEF_POS_WEIGHTS, dtype=torch.float32, device=device)

    total_steps = max(1, epochs * math.ceil(len(train_pool) / batch_size))
    warmup_steps = max(1, int(0.08 * total_steps))
    step_idx = 0

    best_val_nll = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    history_log: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(train_pool))
        ep_loss = 0.0
        ep_ce = 0.0
        ep_tb = 0.0
        n_seen = 0

        for start in range(0, len(perm), batch_size):
            idx = perm[start : start + batch_size]
            b = train_pool.slice_batch(idx, device)

            # Warmup + cosine LR schedule
            step_idx += 1
            if step_idx <= warmup_steps:
                cur_lr = lr_max * (step_idx / warmup_steps)
            else:
                prog = (step_idx - warmup_steps) / max(1, total_steps - warmup_steps)
                cur_lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            logits, values, belief = model.forward_with_team_belief(
                b["state"], b["candidates"], b["mask"], b["history"]
            )
            mask_val = torch.finfo(logits.dtype).min
            masked_logits = logits.masked_fill(b["mask"] <= 0, mask_val)
            ce_loss = F.cross_entropy(masked_logits, b["action"])
            m_loss = pairwise_margin_loss(logits, b["action"], b["mask"], margin=0.6) if margin_coef > 0 else logits.new_zeros(())

            eff = b["tb_mask"].unsqueeze(-1)
            elem_tb = F.binary_cross_entropy_with_logits(
                belief, b["tb_labels"], reduction="none", pos_weight=pos_weight
            )
            denom = (eff.sum() * belief.shape[-1]).clamp_min(1.0)
            tb_loss = (elem_tb * eff).sum() / denom

            v_loss = F.mse_loss(values, b["returns"])
            l2_loss = compute_logit_l2_loss(logits, b["mask"]) if logit_l2_coef > 0 else logits.new_zeros(())

            loss = ce_loss + margin_coef * m_loss + tb_coef * tb_loss + val_coef * v_loss + logit_l2_coef * l2_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            optimizer.step()

            bs = len(idx)
            ep_loss += float(loss.item()) * bs
            ep_ce += float(ce_loss.item()) * bs
            ep_tb += float(tb_loss.item()) * bs
            n_seen += bs

        val_ev = evaluate_pool(model, val_pool, device, batch_size=batch_size)
        improved = val_ev["nll"] < best_val_nll
        if improved:
            best_val_nll = val_ev["nll"]
            best_state = copy.deepcopy(model.state_dict())

        row = {
            "epoch": ep,
            "train_ce": round(ep_ce / max(1, n_seen), 4),
            "train_tb": round(ep_tb / max(1, n_seen), 4),
            "val_nll": val_ev["nll"],
            "val_top1_cov": val_ev["top1_covered"],
            "val_top3_cov": val_ev["top3_covered"],
            "val_ece": val_ev["ece"],
            "val_tb_acc": val_ev["tb_acc"],
            "best": improved,
        }
        history_log.append(row)
        if ep == 1 or ep == epochs or improved or ep % 4 == 0:
            _log(tag, f"Epoch {ep}/{epochs}", **row)

    model.load_state_dict(best_state)
    final_val = evaluate_pool(model, val_pool, device, batch_size=batch_size)
    return model, {"history": history_log, "best_val": {k: v for k, v in final_val.items() if not k.startswith("_")}, "_raw": final_val}


def train_pure_blood_hco_models(
    *,
    shard_dir: Path,
    ckpt_dir: Path,
    device_str: str,
    seed: int,
    smoke: bool,
    force: bool,
) -> dict[str, Any]:
    pre_pt = ckpt_dir / "hco_kscb_pretrain.pt"
    avg_pt = ckpt_dir / "hco_room_avg.pt"
    win_pt = ckpt_dir / "hco_winner.pt"
    train_json = ckpt_dir / "hco_training_summary.json"

    if not force and all(p.is_file() for p in (pre_pt, avg_pt, win_pt, train_json)):
        _log("Step2B", "Found cached pure-blood HCO checkpoints; reusing", dir=ckpt_dir)
        return json.loads(train_json.read_text(encoding="utf-8"))

    device = initialize_device(device_str)
    seed_accelerator(device, seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    kscb_train_all = ShardMemoryPool(shard_dir / "kscb_train_v3.npz", only_clean_winner=False)
    kscb_train_clean = ShardMemoryPool(shard_dir / "kscb_train_v3.npz", only_clean_winner=True)
    kscb_val = ShardMemoryPool(shard_dir / "kscb_val_v3.npz", only_clean_winner=False)
    room_train_all = ShardMemoryPool(shard_dir / "room_train_v3.npz", only_clean_winner=False)
    room_train_clean = ShardMemoryPool(shard_dir / "room_train_v3.npz", only_clean_winner=True)
    room_val_all = ShardMemoryPool(shard_dir / "room_val_v3.npz", only_clean_winner=False)
    room_val_clean = ShardMemoryPool(shard_dir / "room_val_v3.npz", only_clean_winner=True)

    bs = 16 if smoke else 512
    ep_pre = 2 if smoke else 24
    ep_ft = 2 if smoke else 16

    # 1) Pure-Blood Scratch Pretraining on KSCB Humans (ZERO RL / Bot Heritage!)
    _log("Step2B-Pretrain", "Initializing EfficientTeamBeliefTop10Selector from 100% fresh random weights", device=device)
    backbone = EfficientTeamBeliefTop10Selector(
        STATE_DIM, CANDIDATE_DIM, hidden_dim=256, candidate_hidden_dim=192
    ).to(device)

    backbone, pre_info = _train_loop(
        backbone,
        kscb_train_all,
        kscb_val,
        device=device,
        epochs=ep_pre,
        batch_size=bs,
        lr_max=8.5e-4,
        lr_min=5.0e-5,
        weight_decay=1.0e-2,
        tb_coef=0.35,
        margin_coef=0.12,
        val_coef=0.20,
        logit_l2_coef=1.0e-3,
        seed=seed,
        tag="KSCB-Pretrain",
    )
    _atomic_save_pt(
        pre_pt,
        build_selector_checkpoint_payload(
            backbone,
            metadata={"role": "hco_kscb_pure_human_pretrain", "rl_steps": 0, "pure_blood_human": True},
        ),
    )

    # 2) HCO-RoomAvg: All real room human seats (2x oversampled) + 25% KSCB replay
    rng = np.random.default_rng(seed + 101)
    k_replay_n = min(len(kscb_train_all), max(32, len(room_train_all) // 2))
    k_sub_idx = rng.choice(len(kscb_train_all), size=k_replay_n, replace=False)
    k_sub = object.__new__(ShardMemoryPool)
    for attr in ("state", "candidates", "mask", "history", "tb_labels", "tb_mask", "action", "returns"):
        setattr(k_sub, attr, getattr(kscb_train_all, attr)[k_sub_idx])
    avg_pool = ShardMemoryPool.concat([room_train_all, room_train_all, k_sub])

    m_avg = copy.deepcopy(backbone).to(device)
    m_avg, avg_info = _train_loop(
        m_avg,
        avg_pool,
        room_val_all,
        device=device,
        epochs=ep_ft,
        batch_size=bs,
        lr_max=1.8e-4,
        lr_min=1.2e-5,
        weight_decay=1.2e-2,
        tb_coef=0.25,
        margin_coef=0.05,
        val_coef=0.20,
        logit_l2_coef=1.2e-3,
        seed=seed + 11,
        tag="HCO-RoomAvg",
    )
    platt_avg = fit_convex_platt_temperature(
        avg_info["_raw"]["_raw_logits"], avg_info["_raw"]["_raw_mask"], avg_info["_raw"]["_raw_y"]
    )
    soften_policy_head(m_avg, output_scale=platt_avg["output_scale_beta"])
    _log("HCO-RoomAvg", "Baked convex Platt temperature into policy_head[-1]", **platt_avg)
    _atomic_save_pt(
        avg_pt,
        build_selector_checkpoint_payload(
            m_avg,
            metadata={
                "role": "hco_room_avg_wild_partner",
                "rl_steps": 0,
                "pure_blood_human": True,
                "platt_calibration": platt_avg,
            },
        ),
    )

    # 3) HCO-Winner: Clean winning room humans (3x oversampled) + KSCB clean human winners
    k_win_n = min(len(kscb_train_clean), max(32, len(room_train_clean) * 2))
    kw_idx = rng.choice(len(kscb_train_clean), size=k_win_n, replace=False)
    kw_sub = object.__new__(ShardMemoryPool)
    for attr in ("state", "candidates", "mask", "history", "tb_labels", "tb_mask", "action", "returns"):
        setattr(kw_sub, attr, getattr(kscb_train_clean, attr)[kw_idx])
    win_pool = ShardMemoryPool.concat([room_train_clean, room_train_clean, room_train_clean, kw_sub])

    m_win = copy.deepcopy(backbone).to(device)
    m_win, win_info = _train_loop(
        m_win,
        win_pool,
        room_val_clean,
        device=device,
        epochs=ep_ft,
        batch_size=bs,
        lr_max=1.8e-4,
        lr_min=1.2e-5,
        weight_decay=1.2e-2,
        tb_coef=0.25,
        margin_coef=0.08,
        val_coef=0.20,
        logit_l2_coef=1.2e-3,
        seed=seed + 22,
        tag="HCO-Winner",
    )
    platt_win = fit_convex_platt_temperature(
        win_info["_raw"]["_raw_logits"], win_info["_raw"]["_raw_mask"], win_info["_raw"]["_raw_y"]
    )
    soften_policy_head(m_win, output_scale=platt_win["output_scale_beta"])
    _log("HCO-Winner", "Baked convex Platt temperature into policy_head[-1]", **platt_win)
    _atomic_save_pt(
        win_pt,
        build_selector_checkpoint_payload(
            m_win,
            metadata={
                "role": "hco_winner_strong_opponent",
                "rl_steps": 0,
                "pure_blood_human": True,
                "platt_calibration": platt_win,
            },
        ),
    )

    out = {
        "pure_blood_verified": True,
        "zero_rl_contamination": True,
        "kscb_pretrain": pre_info["best_val"],
        "hco_room_avg": {"best_val": avg_info["best_val"], "platt": platt_avg, "checkpoint": str(avg_pt)},
        "hco_winner": {"best_val": win_info["best_val"], "platt": platt_win, "checkpoint": str(win_pt)},
    }
    _atomic_save_json(train_json, out)
    return out


# ==================== Step 2C: 5-Dimension Quantitative Turing Scorecard ====================
_BLIND_MODELS: dict[str, Any] = {}


def _init_blind_eval_worker(avg_ckpt: str, win_ckpt: str, max_partitions: int, budget_sec: float) -> None:
    torch.set_num_threads(1)
    p_avg = torch.load(avg_ckpt, map_location="cpu", weights_only=True)
    p_win = torch.load(win_ckpt, map_location="cpu", weights_only=True)
    _BLIND_MODELS["avg"] = build_selector_from_checkpoint(p_avg, device="cpu").eval()
    _BLIND_MODELS["win"] = build_selector_from_checkpoint(p_win, device="cpu").eval()
    _BLIND_MODELS["ranker"] = StructuralCandidateRanker(max_partitions=max_partitions)
    _BLIND_MODELS["budget"] = RetrievalBudget.realtime(budget_sec)


def _eval_blind_game_worker(game: dict[str, Any]) -> dict[str, Any]:
    from guandan.engine.moves import Moves

    ranker: StructuralCandidateRanker = _BLIND_MODELS["ranker"]
    budget: RetrievalBudget = _BLIND_MODELS["budget"]
    ranker.partitioner.clear_cache()

    ms = int(game["my_seat"])
    lvl = str(game.get("level_label") or "2")
    wild = f"H{lvl}"
    hands = [list(game["all_init_hands"][s]) for s in range(4)]
    winners = set(int(x) for x in game.get("winner_human_seats", []))
    actions = game["all_actions"]

    cnt = defaultdict(Counter)
    ece_rows: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {"avg": [], "win": []}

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
                    valid = (ma_f > 0.5).astype(np.uint8)
                    valid[len(ranked) :] = 0

                    opp_counts = [pc[r] for r in (1, 3) if pc[r] > 0]
                    min_opp = min(opp_counts) if opp_counts else 0
                    is_lead = ck == "Lead"
                    holder_is_opp = (not is_lead) and (lp is not None) and ((lp % 2) != (d_my % 2))
                    holder_is_pt = (not is_lead) and (lp is not None) and (lp == (d_my + 2) % 4)
                    pass_legal = any(a.kind == "PASS" for a in leg)
                    is_win_seat = s in winners

                    # Empirical Human Ground Truth Stats
                    cnt["human"]["n_multi"] += 1
                    if is_win_seat:
                        cnt["human_win"]["n_multi"] += 1
                    if holder_is_opp and pass_legal:
                        cnt["human"]["opp_follow_n"] += 1
                        if h_cand.kind == "PASS":
                            cnt["human"]["opp_pass"] += 1
                        if min_opp >= 16:
                            cnt["human"]["early_opp_follow_n"] += 1
                            if h_cand.kind == "PASS":
                                cnt["human"]["early_opp_pass"] += 1
                    if holder_is_pt and pass_legal and len(h_cand.cards) < len(hand):
                        cnt["human"]["pt_follow_n"] += 1
                        if h_cand.kind != "PASS":
                            cnt["human"]["pt_overcall"] += 1
                        if min_opp >= 16:
                            cnt["human"]["early_pt_follow_n"] += 1
                            if h_cand.kind != "PASS":
                                cnt["human"]["early_pt_overcall"] += 1
                    if h_cand.kind in BOMB_KINDS:
                        cnt["human"]["bombs_total"] += 1
                        if min_opp >= 16:
                            cnt["human"]["bombs_early"] += 1
                    if is_lead and len(hand) >= 20:
                        cnt["human"]["early_lead_n"] += 1
                        cnt["human"][f"early_lead_{h_cand.kind}"] += 1

                    # Evaluate both HCO-RoomAvg and HCO-Winner
                    st_t = torch.from_numpy(st_f).unsqueeze(0)
                    ca_t = torch.from_numpy(ca_f).unsqueeze(0)
                    ma_t = torch.from_numpy(ma_f).unsqueeze(0)
                    hi_t = torch.from_numpy(hi_f).unsqueeze(0)

                    for mkey in ("avg", "win"):
                        with torch.inference_mode():
                            lg = _BLIND_MODELS[mkey].policy_forward(st_t, ca_t, ma_t, hi_t)[0].numpy()
                        masked = np.where(valid > 0, lg, -1e9)
                        mx = float(masked.max())
                        ex = np.where(valid > 0, np.exp(np.clip(masked - mx, -80.0, 0.0)), 0.0)
                        probs = ex / max(float(ex.sum()), 1e-12)
                        pred_slot = int(masked.argmax())
                        pred_act = ranked[pred_slot].action
                        top3_slots = set(int(i) for i in np.argsort(-masked)[: min(3, int(valid.sum()))])

                        c = cnt[mkey]
                        c["n_multi"] += 1
                        if is_win_seat:
                            c["win_n_multi"] += 1
                        if slot is not None and 0 <= slot < len(ranked):
                            c["n_covered"] += 1
                            ece_rows[mkey].append((probs, valid, int(slot)))
                            p_h = max(float(probs[slot]), 1e-12)
                            c["nll_sum_x1e4"] += int(round(-math.log(p_h) * 10000.0))
                            if pred_slot == slot:
                                c["top1_hit"] += 1
                                if is_win_seat:
                                    c["win_top1_hit"] += 1
                            if slot in top3_slots:
                                c["top3_hit"] += 1
                                if is_win_seat:
                                    c["win_top3_hit"] += 1

                        if pass_legal and not is_lead:
                            c["pass_play_n"] += 1
                            if (pred_act.kind == "PASS") == (h_cand.kind == "PASS"):
                                c["pass_play_agree"] += 1

                        # Tactical distribution (both argmax and calibrated probability expectation)
                        p_pass_prob = sum(float(probs[i]) for i in range(len(ranked)) if ranked[i].action.kind == "PASS")
                        p_bomb_prob = sum(float(probs[i]) for i in range(len(ranked)) if ranked[i].action.kind in BOMB_KINDS)

                        if holder_is_opp and pass_legal:
                            c["opp_follow_n"] += 1
                            if pred_act.kind == "PASS":
                                c["opp_pass_argmax"] += 1
                            c["opp_pass_prob_x1e4"] += int(round(p_pass_prob * 10000.0))
                            if min_opp >= 16:
                                c["early_opp_follow_n"] += 1
                                if pred_act.kind == "PASS":
                                    c["early_opp_pass_argmax"] += 1
                                c["early_opp_pass_prob_x1e4"] += int(round(p_pass_prob * 10000.0))

                        if holder_is_pt and pass_legal and len(pred_act.cards) < len(hand):
                            c["pt_follow_n"] += 1
                            if pred_act.kind != "PASS":
                                c["pt_overcall_argmax"] += 1
                            c["pt_overcall_prob_x1e4"] += int(round((1.0 - p_pass_prob) * 10000.0))
                            if min_opp >= 16:
                                c["early_pt_follow_n"] += 1
                                if pred_act.kind != "PASS":
                                    c["early_pt_overcall_argmax"] += 1
                                c["early_pt_overcall_prob_x1e4"] += int(round((1.0 - p_pass_prob) * 10000.0))

                        if pred_act.kind in BOMB_KINDS:
                            c["bombs_total_argmax"] += 1
                            if min_opp >= 16:
                                c["bombs_early_argmax"] += 1
                        c["bombs_total_prob_x1e4"] += int(round(p_bomb_prob * 10000.0))
                        if min_opp >= 16:
                            c["bombs_early_prob_x1e4"] += int(round(p_bomb_prob * 10000.0))

                        if is_lead and len(hand) >= 20:
                            c["early_lead_n"] += 1
                            c[f"early_lead_{pred_act.kind}"] += 1
                            for k_name in ("Single", "Pair", "Straight"):
                                pk = sum(float(probs[i]) for i in range(len(ranked)) if ranked[i].action.kind == k_name)
                                c[f"early_lead_prob_{k_name}_x1e4"] += int(round(pk * 10000.0))

        if act["kind"] == "play":
            for c_lbl in act["cards"]:
                if c_lbl in hands[s]:
                    hands[s].remove(c_lbl)
            cur_lead = act
        else:
            if ai + 1 < len(actions) and actions[ai + 1]["trick"] != act["trick"]:
                cur_lead = None

    return {"cnt": {k: dict(v) for k, v in cnt.items()}, "ece_rows": ece_rows}


# ==================== Dim 4 & Dim 5: Rollout & Mirror Arena Workers ====================
_ROLLOUT_STATE: dict[str, Any] = {}


def _init_rollout_worker(
    avg_ckpt: str,
    win_ckpt: str,
    u40_ckpt: str,
    max_partitions: int,
    budget_sec: float,
) -> None:
    torch.set_num_threads(1)
    _ROLLOUT_STATE["avg"] = build_selector_from_checkpoint(
        torch.load(avg_ckpt, map_location="cpu", weights_only=True), device="cpu"
    ).eval()
    _ROLLOUT_STATE["win"] = build_selector_from_checkpoint(
        torch.load(win_ckpt, map_location="cpu", weights_only=True), device="cpu"
    ).eval()
    _ROLLOUT_STATE["u40"] = build_selector_from_checkpoint(
        torch.load(u40_ckpt, map_location="cpu", weights_only=True), device="cpu"
    ).eval()
    _ROLLOUT_STATE["ranker_v3"] = StructuralCandidateRanker(max_partitions=max_partitions)
    _ROLLOUT_STATE["ranker_v2"] = StructuralCandidateRanker(max_partitions=max_partitions)
    _ROLLOUT_STATE["budget"] = RetrievalBudget.realtime(budget_sec)


def _select_action(
    model: torch.nn.Module,
    ranker: StructuralCandidateRanker,
    budget: RetrievalBudget,
    obs: Any,
    *,
    legacy_v2: bool,
    top_p: float,
    rng: np.random.Generator,
) -> tuple[ActionCandidate, int]:
    if len(obs.legal_actions) == 1:
        return obs.legal_actions[0], 0
    hand = list(obs.hand)
    if legacy_v2:
        with use_legacy_retv2():
            ranked = ranker.rank(hand, obs.legal_actions, obs.context, top_k=TOPK, budget=budget)
    else:
        ranked = ranker.rank(hand, obs.legal_actions, obs.context, top_k=TOPK, budget=budget)

    deg = int(getattr(ranker, "last_degradation_stage", 0) or 0)
    st_f, ca_f, ma_f = featurize_topk(hand, obs.context, ranked, top_k=TOPK)
    valid = (ma_f > 0.5)
    valid[len(ranked) :] = False

    with torch.inference_mode():
        lg = model.policy_forward(
            torch.from_numpy(st_f).unsqueeze(0),
            torch.from_numpy(ca_f).unsqueeze(0),
            torch.from_numpy(ma_f).unsqueeze(0),
            torch.from_numpy(obs.history).unsqueeze(0),
        )[0].numpy()

    masked = np.where(valid, lg, -1e9)
    if top_p <= 0.0:
        slot = int(masked.argmax())
        return ranked[slot].action, deg

    mx = float(masked.max())
    ex = np.where(valid, np.exp(np.clip(masked - mx, -80.0, 0.0)), 0.0)
    probs = ex / max(float(ex.sum()), 1e-12)
    order = np.argsort(-probs)
    cum = 0.0
    keep: list[int] = []
    for idx in order:
        if not valid[idx]:
             continue
        keep.append(int(idx))
        cum += float(probs[idx])
        if cum >= top_p:
            break
    if len(keep) <= 1:
        return ranked[keep[0]].action, deg
    sub_p = np.asarray([probs[i] for i in keep], dtype=np.float64)
    sub_p /= sub_p.sum()
    chosen_slot = int(rng.choice(keep, p=sub_p))
    return ranked[chosen_slot].action, deg


def _play_dim4_self_rollout_pair(args: tuple[int, int]) -> dict[str, Any]:
    """Dim 4: Paired games of 2 x HCO-Winner vs 2 x HCO-RoomAvg (both Top-p=0.90)."""
    pair_id, base_seed = args
    level = ALL_LEVELS[pair_id % len(ALL_LEVELS)]
    opener = pair_id % 4
    deal_seed = base_seed * 100003 + pair_id * 131 + 7
    rng = np.random.default_rng(deal_seed + 999)

    ranker = _ROLLOUT_STATE["ranker_v3"]
    budget = _ROLLOUT_STATE["budget"]
    m_win = _ROLLOUT_STATE["win"]
    m_avg = _ROLLOUT_STATE["avg"]

    res_legs = []
    for win_team in (0, 1):
        ranker.partitioner.clear_cache()
        env = GuandanTrainingEnv(mode="single_random_level", levels=(level,), seed=deal_seed)
        obs = env.reset_segment(level=level, first_player=opener)
        outcome = None
        turns = 0
        win_dw_seats: set[int] = set()
        avg_dw_seats: set[int] = set()
        opp_le5_can_blk = 0
        opp_le5_blocked = 0
        deg_turns = 0

        while outcome is None and obs is not None:
            turns += 1
            if turns > 500:
                return {"aborted": 1, "legs": []}
            seat = obs.seat
            is_win_team = (seat % 2) == win_team
            model = m_win if is_win_team else m_avg

            pub = obs.context.public_counts
            lp = obs.context.last_player
            is_lead = obs.context.current_kind == "Lead"
            opp_short_holds = (
                (not is_lead)
                and (lp is not None)
                and ((lp % 2) != (seat % 2))
                and pub[(lp - seat) % 4] <= 5
                and any(a.kind != "PASS" for a in obs.legal_actions)
                and any(a.kind == "PASS" for a in obs.legal_actions)
            )

            act, deg = _select_action(
                model, ranker, budget, obs, legacy_v2=False, top_p=0.90, rng=rng
            )
            if deg >= 2:
                deg_turns += 1
            if is_win_team and opp_short_holds:
                opp_le5_can_blk += 1
                if act.kind != "PASS":
                    opp_le5_blocked += 1

            rem_hand = list(obs.hand)
            if act.kind != "PASS":
                for c in act.cards:
                    if c in rem_hand:
                        rem_hand.remove(c)
                if 5 <= len(rem_hand) <= 12 and not _has_any_control(rem_hand, level):
                    if is_win_team:
                        win_dw_seats.add(seat)
                    else:
                        avg_dw_seats.add(seat)

            obs, outcome = env.step(act)

        if outcome is None:
            return {"aborted": 1, "legs": []}
        grade_w = int(outcome.rank_inc) if outcome.winner_team == win_team else -int(outcome.rank_inc)
        res_legs.append({
            "turns": turns,
            "win_w": 1 if grade_w > 0 else 0,
            "grade_w": grade_w,
            "win_dw_seats": len(win_dw_seats),
            "avg_dw_seats": len(avg_dw_seats),
            "opp_le5_can_blk": opp_le5_can_blk,
            "opp_le5_blocked": opp_le5_blocked,
            "deg_turns": deg_turns,
        })
    return {"aborted": 0, "legs": res_legs}


def _play_dim5_mirror_pair(args: tuple[int, int, bool]) -> dict[str, Any]:
    """Dim 5: Candidate (Seat t, argmax) + HCO-RoomAvg (Seat t+2, Top-p=0.9) vs 2 x HCO-Winner."""
    pair_id, base_seed, use_old_retv2 = args
    level = ALL_LEVELS[pair_id % len(ALL_LEVELS)]
    opener = pair_id % 4
    deal_seed = base_seed * 100003 + pair_id * 173 + 29
    rng = np.random.default_rng(deal_seed + (17 if use_old_retv2 else 31))

    r_v3 = _ROLLOUT_STATE["ranker_v3"]
    r_v2 = _ROLLOUT_STATE["ranker_v2"]
    budget = _ROLLOUT_STATE["budget"]
    m_u40 = _ROLLOUT_STATE["u40"]
    m_avg = _ROLLOUT_STATE["avg"]
    m_win = _ROLLOUT_STATE["win"]

    legs = []
    for test_seat in (0, 1):
        r_v3.partitioner.clear_cache()
        r_v2.partitioner.clear_cache()
        env = GuandanTrainingEnv(mode="single_random_level", levels=(level,), seed=deal_seed)
        obs = env.reset_segment(level=level, first_player=opener)

        # Record Seat test_seat's opening hand strength before any move
        assert env.game is not None
        from DanKS.training.env_adapter import engine_hand_v3
        cand_init_hand = engine_hand_v3(env.game, test_seat)
        open_str = compute_opening_strength_v3(cand_init_hand, level)

        partner_seat = (test_seat + 2) % 4
        cand_team = test_seat % 2
        outcome = None
        cand_dw = False
        early_bombs_cand = 0
        deg_turns = 0

        while outcome is None and obs is not None:
            seat = obs.seat
            pub = obs.context.public_counts
            opp_c = [pub[1], pub[3]]
            min_opp = min([x for x in opp_c if x > 0], default=0)

            if seat == test_seat:
                act, deg = _select_action(
                    m_u40,
                    r_v2 if use_old_retv2 else r_v3,
                    budget,
                    obs,
                    legacy_v2=use_old_retv2,
                    top_p=0.0,  # Exact deterministic argmax as in Guance live
                    rng=rng,
                )
                if act.kind in BOMB_KINDS and min_opp >= 16:
                    early_bombs_cand += 1
                rem_h = list(obs.hand)
                if act.kind != "PASS":
                    for c in act.cards:
                        if c in rem_h:
                            rem_h.remove(c)
                    if 5 <= len(rem_h) <= 12 and not _has_any_control(rem_h, level):
                        cand_dw = True
            elif seat == partner_seat:
                act, deg = _select_action(
                    m_avg, r_v3, budget, obs, legacy_v2=False, top_p=0.90, rng=rng
                )
            else:
                act, deg = _select_action(
                    m_win, r_v3, budget, obs, legacy_v2=False, top_p=0.90, rng=rng
                )
            if deg >= 2:
                deg_turns += 1
            obs, outcome = env.step(act)

        assert outcome is not None
        grade_c = int(outcome.rank_inc) if outcome.winner_team == cand_team else -int(outcome.rank_inc)
        legs.append({
            "win": 1 if grade_c > 0 else 0,
            "grade": grade_c,
            "opening_strength": open_str,
            "cand_dead_weight": 1 if cand_dw else 0,
            "early_bombs_cand": early_bombs_cand,
            "deg_turns": deg_turns,
        })
    return {"legs": legs}


def run_5d_turing_scorecard(
    *,
    blind_test_path: Path,
    avg_ckpt: Path,
    win_ckpt: Path,
    u40_ckpt: Path,
    out_dir: Path,
    workers: int,
    dim4_pairs: int,
    dim5_old_pairs: int,
    dim5_new_pairs: int,
    max_partitions: int,
    budget_sec: float,
    seed: int,
    smoke: bool,
) -> dict[str, Any]:
    if not smoke:
        actual_sha = sha256_file(blind_test_path)
        if actual_sha != LOCKED_BLIND_TEST_SHA256:
            raise RuntimeError(
                f"Blind test SHA-256 mismatch: expected {LOCKED_BLIND_TEST_SHA256}, got {actual_sha}"
            )

    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")

    # -------- Dim 1, 2, 3: 47 Unseen Blind Games --------
    blind_games = [json.loads(ln) for ln in blind_test_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if smoke:
        blind_games = blind_games[:2]
    _log("Step2C-Dim1to3", "Evaluating unseen blind human games", games=len(blind_games), workers=workers)

    if smoke or workers <= 1:
        _init_blind_eval_worker(str(avg_ckpt), str(win_ckpt), max_partitions, budget_sec)
        b_parts = [_eval_blind_game_worker(g) for g in blind_games]
    else:
        b_parts = []
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx_mp,
            initializer=_init_blind_eval_worker,
            initargs=(str(avg_ckpt), str(win_ckpt), max_partitions, budget_sec),
        ) as ex:
            for p in ex.map(_eval_blind_game_worker, blind_games):
                b_parts.append(p)

    merged_cnt: dict[str, Counter[str]] = defaultdict(Counter)
    ece_all: dict[str, list[tuple[np.ndarray, np.ndarray, int]]] = {"avg": [], "win": []}
    for p in b_parts:
        for k, d in p["cnt"].items():
            merged_cnt[k].update(d)
        for mkey in ("avg", "win"):
            ece_all[mkey].extend(p["ece_rows"][mkey])

    hc = merged_cnt["human"]
    human_dist = {
        "n_multi_turns": hc["n_multi"],
        "opp_pass_rate": round(hc["opp_pass"] / max(1, hc["opp_follow_n"]), 4),
        "early_opp_pass_rate": round(hc["early_opp_pass"] / max(1, hc["early_opp_follow_n"]), 4),
        "partner_overcall_all": round(hc["pt_overcall"] / max(1, hc["pt_follow_n"]), 4),
        "partner_overcall_early": round(hc["early_pt_overcall"] / max(1, hc["early_pt_follow_n"]), 4),
        "early_bomb_share": round(hc["bombs_early"] / max(1, hc["bombs_total"]), 4),
        "early_lead_pair_rate": round(hc["early_lead_Pair"] / max(1, hc["early_lead_n"]), 4),
        "early_lead_straight_rate": round(hc["early_lead_Straight"] / max(1, hc["early_lead_n"]), 4),
    }

    models_blind_summary: dict[str, Any] = {}
    for mkey, label in (("avg", "HCO-RoomAvg"), ("win", "HCO-Winner")):
        c = merged_cnt[mkey]
        er = ece_all[mkey]
        if er:
            pr = np.stack([x[0] for x in er], axis=0)
            mk = np.stack([x[1] for x in er], axis=0)
            yt = np.asarray([x[2] for x in er], dtype=np.int64)
            ece_val = compute_ece_15bin(pr, mk, yt)
        else:
            ece_val = 0.0

        models_blind_summary[label] = {
            "dim1_agreement": {
                "n_multi_turns": c["n_multi"],
                "top10_coverage": round(c["n_covered"] / max(1, c["n_multi"]), 4),
                "top1_all_nontrivial": round(c["top1_hit"] / max(1, c["n_multi"]), 4),
                "top3_all_nontrivial": round(c["top3_hit"] / max(1, c["n_multi"]), 4),
                "top1_on_covered": round(c["top1_hit"] / max(1, c["n_covered"]), 4),
                "top3_on_covered": round(c["top3_hit"] / max(1, c["n_covered"]), 4),
                "winner_seats_top1_all": round(c["win_top1_hit"] / max(1, c["win_n_multi"]), 4),
                "winner_seats_top3_all": round(c["win_top3_hit"] / max(1, c["win_n_multi"]), 4),
                "pass_play_agreement": round(c["pass_play_agree"] / max(1, c["pass_play_n"]), 4),
            },
            "dim2_tactical_distribution": {
                "opp_pass_rate_prob": round((c["opp_pass_prob_x1e4"] / 10000.0) / max(1, c["opp_follow_n"]), 4),
                "opp_pass_rate_argmax": round(c["opp_pass_argmax"] / max(1, c["opp_follow_n"]), 4),
                "early_opp_pass_rate_prob": round((c["early_opp_pass_prob_x1e4"] / 10000.0) / max(1, c["early_opp_follow_n"]), 4),
                "partner_overcall_all_prob": round((c["pt_overcall_prob_x1e4"] / 10000.0) / max(1, c["pt_follow_n"]), 4),
                "partner_overcall_early_prob": round((c["early_pt_overcall_prob_x1e4"] / 10000.0) / max(1, c["early_pt_follow_n"]), 4),
                "early_bomb_share_prob": round(c["bombs_early_prob_x1e4"] / max(1, c["bombs_total_prob_x1e4"]), 4),
                "early_lead_pair_prob": round((c["early_lead_prob_Pair_x1e4"] / 10000.0) / max(1, c["early_lead_n"]), 4),
                "early_lead_straight_prob": round((c["early_lead_prob_Straight_x1e4"] / 10000.0) / max(1, c["early_lead_n"]), 4),
            },
            "dim3_calibration": {
                "ece_15bin": round(ece_val, 4),
                "mean_nll_covered": round((c["nll_sum_x1e4"] / 10000.0) / max(1, c["n_covered"]), 4),
            },
        }

    # -------- Dim 4 & Dim 5: Multi-Worker Self-Rollout + Mirror Validity Arena --------
    d4_p = 1 if smoke else dim4_pairs
    d5_old_p = 1 if smoke else dim5_old_pairs
    d5_new_p = 1 if smoke else dim5_new_pairs

    _log("Step2C-Dim4", "Running HCO-Winner vs HCO-RoomAvg closed-loop self-rollouts", games=d4_p * 2, workers=workers)
    if smoke or workers <= 1:
        _init_rollout_worker(str(avg_ckpt), str(win_ckpt), str(u40_ckpt), max_partitions, budget_sec)
        d4_res = [_play_dim4_self_rollout_pair((i, seed)) for i in range(d4_p)]
        _log("Step2C-Dim5", "Running Old u40 (NewRet-v2) Mirror Validity Test", games=d5_old_p * 2)
        d5_old_res = [_play_dim5_mirror_pair((i, seed + 500, True)) for i in range(d5_old_p)]
        _log("Step2C-Dim5", "Running Upgraded u40 (NewRet-v3) Pre-RL Benchmark", games=d5_new_p * 2)
        d5_new_res = [_play_dim5_mirror_pair((i, seed + 500, False)) for i in range(d5_new_p)]
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx_mp,
            initializer=_init_rollout_worker,
            initargs=(str(avg_ckpt), str(win_ckpt), str(u40_ckpt), max_partitions, budget_sec),
        ) as ex:
            d4_res = list(ex.map(_play_dim4_self_rollout_pair, [(i, seed) for i in range(d4_p)]))
            _log("Step2C-Dim5", "Running Old u40 (NewRet-v2) Mirror Validity + Upgraded u40 (NewRet-v3) Benchmark",
                 old_games=d5_old_p * 2, new_games=d5_new_p * 2)
            d5_old_res = list(ex.map(_play_dim5_mirror_pair, [(i, seed + 500, True) for i in range(d5_old_p)]))
            d5_new_res = list(ex.map(_play_dim5_mirror_pair, [(i, seed + 500, False) for i in range(d5_new_p)]))

    d4_legs = [lg for r in d4_res for lg in r["legs"]]
    d4_aborted = sum(int(r["aborted"]) for r in d4_res)
    dim4_summary = {
        "games": len(d4_legs),
        "aborted_games": d4_aborted,
        "avg_turns_per_game": round(float(np.mean([x["turns"] for x in d4_legs])), 2) if d4_legs else 0.0,
        "hco_winner_wr_vs_room_avg": round(float(np.mean([x["win_w"] for x in d4_legs])), 4) if d4_legs else 0.0,
        "hco_winner_avg_grade": round(float(np.mean([x["grade_w"] for x in d4_legs])), 4) if d4_legs else 0.0,
        "hco_winner_dead_weight_seat_rate": round(
            sum(x["win_dw_seats"] for x in d4_legs) / max(1, 2 * len(d4_legs)), 4
        ),
        "hco_room_avg_dead_weight_seat_rate": round(
            sum(x["avg_dw_seats"] for x in d4_legs) / max(1, 2 * len(d4_legs)), 4
        ),
        "opp_le5_active_block_rate": round(
            sum(x["opp_le5_blocked"] for x in d4_legs) / max(1, sum(x["opp_le5_can_blk"] for x in d4_legs)), 4
        ),
        "degraded_stage2_turns": sum(x["deg_turns"] for x in d4_legs),
    }

    def _summarize_dim5(pair_rows: list[dict[str, Any]]) -> dict[str, Any]:
        legs = [lg for r in pair_rows for lg in r["legs"]]
        weak = [x for x in legs if x["opening_strength"] < 4.5]
        strong = [x for x in legs if x["opening_strength"] >= 6.0]
        return {
            "games": len(legs),
            "win_rate": round(float(np.mean([x["win"] for x in legs])), 4) if legs else 0.0,
            "avg_grade": round(float(np.mean([x["grade"] for x in legs])), 4) if legs else 0.0,
            "weak_hand_lt45_games": len(weak),
            "weak_hand_lt45_wr": round(float(np.mean([x["win"] for x in weak])), 4) if weak else None,
            "strong_hand_ge60_games": len(strong),
            "strong_hand_ge60_wr": round(float(np.mean([x["win"] for x in strong])), 4) if strong else None,
            "candidate_dead_weight_rate": round(float(np.mean([x["cand_dead_weight"] for x in legs])), 4) if legs else 0.0,
            "candidate_early_bombs_per_game": round(float(np.mean([x["early_bombs_cand"] for x in legs])), 4) if legs else 0.0,
            "degraded_stage2_turns": sum(x["deg_turns"] for x in legs),
        }

    dim5_old = _summarize_dim5(d5_old_res)
    dim5_new = _summarize_dim5(d5_new_res)

    # Quantitative 5-Dimension Pass/Fail Gates
    avg_b = models_blind_summary["HCO-RoomAvg"]
    win_b = models_blind_summary["HCO-Winner"]

    gates = {
        "dim1_human_agreement": (
            avg_b["dim1_agreement"]["top1_all_nontrivial"] >= 0.49
            and win_b["dim1_agreement"]["top3_all_nontrivial"] >= 0.74
            and avg_b["dim1_agreement"]["pass_play_agreement"] >= 0.79
        ),
        "dim2_tactical_distribution": (
            0.35 <= win_b["dim2_tactical_distribution"]["opp_pass_rate_prob"] <= 0.54
            and win_b["dim2_tactical_distribution"]["partner_overcall_all_prob"] <= 0.18
            and win_b["dim2_tactical_distribution"]["early_bomb_share_prob"] <= 0.32
        ),
        "dim3_probability_calibration": (
            avg_b["dim3_calibration"]["ece_15bin"] <= 0.06
            and win_b["dim3_calibration"]["ece_15bin"] <= 0.06
        ),
        "dim4_trajectory_health": (
            dim4_summary["aborted_games"] == 0
            and 35.0 <= dim4_summary["avg_turns_per_game"] <= 120.0
            and dim4_summary["hco_winner_dead_weight_seat_rate"] <= 0.30
        ),
        "dim5_mirror_validity_exposes_old_u40": (
            0.36 <= dim5_old["win_rate"] <= 0.57
            and dim5_old["degraded_stage2_turns"] == 0
        ),
    }
    gates["ALL_5_GATES_PASSED_READY_FOR_STAGE3"] = all(gates.values())

    scorecard = {
        "schema": "danks_stage2_hco_5d_turing_scorecard_v1",
        "smoke_mode": smoke,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "reference_bots_on_same_47_blind_games": {
            "FableDan": {"top1_all": 0.413, "pass_play_agree": 0.714, "opp_pass_rate": 0.133, "partner_overcall": 0.368},
            "DanZero": {"top1_all": 0.401, "partner_overcall": 0.563, "opp_le5_block_rate": 0.469},
        },
        "empirical_blind_47_human_ground_truth": human_dist,
        "blind_47_models": models_blind_summary,
        "dim4_self_rollout_health": dim4_summary,
        "dim5_mirror_validity_test": {
            "old_u40_retv2_plus_hco_partner_vs_2x_hco_winner": dim5_old,
            "upgraded_u40_retv3_plus_hco_partner_vs_2x_hco_winner": dim5_new,
            "stage1_newret_v3_wr_lift_vs_hco": round(dim5_new["win_rate"] - dim5_old["win_rate"], 4),
            "stage1_newret_v3_grade_lift_vs_hco": round(dim5_new["avg_grade"] - dim5_old["avg_grade"], 4),
        },
        "gates": gates,
    }

    _atomic_save_json(out_dir / "hco_turing_scorecard.json", scorecard)
    (out_dir / "hco_turing_report.md").write_text(_format_markdown_report(scorecard), encoding="utf-8")
    _log("Step2C", "Completed 5-Dimension Turing Scorecard", **gates)
    return scorecard


def _format_markdown_report(sc: dict[str, Any]) -> str:
    h = sc["empirical_blind_47_human_ground_truth"]
    avg = sc["blind_47_models"]["HCO-RoomAvg"]
    win = sc["blind_47_models"]["HCO-Winner"]
    d4 = sc["dim4_self_rollout_health"]
    d5o = sc["dim5_mirror_validity_test"]["old_u40_retv2_plus_hco_partner_vs_2x_hco_winner"]
    d5n = sc["dim5_mirror_validity_test"]["upgraded_u40_retv3_plus_hco_partner_vs_2x_hco_winner"]
    g = sc["gates"]

    lines = [
        "# Stage 2 Pure-Blood HCO — 5-Dimension Quantitative Turing Scorecard",
        "",
        f"- **Overall Stage 3 Readiness Verdict**: `{'PASS' if g['ALL_5_GATES_PASSED_READY_FOR_STAGE3'] else 'CHECK_GATES'}`",
        f"- **Blind TestTurns Evaluated**: `{h['n_multi_turns']}` unseen real human multi-choice turns (`47` locked games)",
        "",
        "## Dim 1–3: Unseen 47-Game Human Alignment & Calibration",
        "| Metric | Real Human | FableDan | HCO-RoomAvg | HCO-Winner |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Top-1 Agreement (All Multi-Choice) | — | 41.3% | {100*avg['dim1_agreement']['top1_all_nontrivial']:.2f}% | {100*win['dim1_agreement']['top1_all_nontrivial']:.2f}% |",
        f"| Top-3 Coverage Agreement (All) | — | — | {100*avg['dim1_agreement']['top3_all_nontrivial']:.2f}% | {100*win['dim1_agreement']['top3_all_nontrivial']:.2f}% |",
        f"| Pass/Play Agreement | — | 71.4% | {100*avg['dim1_agreement']['pass_play_agreement']:.2f}% | {100*win['dim1_agreement']['pass_play_agreement']:.2f}% |",
        f"| Opp-Holds PASS Rate | {100*h['opp_pass_rate']:.1f}% | 13.3% | {100*avg['dim2_tactical_distribution']['opp_pass_rate_prob']:.1f}% | {100*win['dim2_tactical_distribution']['opp_pass_rate_prob']:.1f}% |",
        f"| Early Opp PASS Rate (`opp>=16`) | {100*h['early_opp_pass_rate']:.1f}% | 12.6% | {100*avg['dim2_tactical_distribution']['early_opp_pass_rate_prob']:.1f}% | {100*win['dim2_tactical_distribution']['early_opp_pass_rate_prob']:.1f}% |",
        f"| Partner Overcall Rate | {100*h['partner_overcall_all']:.1f}% | 36.8% | {100*avg['dim2_tactical_distribution']['partner_overcall_all_prob']:.1f}% | {100*win['dim2_tactical_distribution']['partner_overcall_all_prob']:.1f}% |",
        f"| Early Bomb Share (`opp>=16`) | {100*h['early_bomb_share']:.1f}% | 39.2% | {100*avg['dim2_tactical_distribution']['early_bomb_share_prob']:.1f}% | {100*win['dim2_tactical_distribution']['early_bomb_share_prob']:.1f}% |",
        f"| 15-Bin Calibration ECE | — | — | {avg['dim3_calibration']['ece_15bin']:.4f} | {win['dim3_calibration']['ece_15bin']:.4f} |",
        "",
        "## Dim 4: Closed-Loop Self-Rollout Health (`HCO-Winner` vs `HCO-RoomAvg`)",
        f"- Games: `{d4['games']}` (Aborted: `{d4['aborted_games']}`, Avg Turns: `{d4['avg_turns_per_game']}`)",
        f"- `HCO-Winner` Win Rate vs `HCO-RoomAvg`: `{100*d4['hco_winner_wr_vs_room_avg']:.2f}%` (`avg_grade = {d4['hco_winner_avg_grade']:+.3f}`)",
        f"- `HCO-Winner` Dead-Weight Rate: `{100*d4['hco_winner_dead_weight_seat_rate']:.2f}%` | `opp<=5` Active Block Rate: `{100*d4['opp_le5_active_block_rate']:.2f}%`",
        "",
        "## Dim 5: Mirror Validity Test (`Candidate + HCO-RoomAvg` vs `2 x HCO-Winner`)",
        f"- **Old `u40 + NewRet-v2`**: WR = `{100*d5o['win_rate']:.2f}%` (`avg_grade = {d5o['avg_grade']:+.3f}`, Weak `<4.5` WR = `{d5o['weak_hand_lt45_wr']}`, Strong `>=6.0` WR = `{d5o['strong_hand_ge60_wr']}`)",
        f"- **Upgraded `u40 + NewRet-v3` (Pre-Stage-3 Baseline)**: WR = `{100*d5n['win_rate']:.2f}%` (`avg_grade = {d5n['avg_grade']:+.3f}`)",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Cloud Stage 2 Pure-Blood HCO Training & 5D Turing Scorecard.")
    ap.add_argument("--kscb-path", type=Path, required=True, help="Path to guandan_matches.jsonl.gz")
    ap.add_argument("--room-data-dir", type=Path, required=True, help="Directory containing room_train/val/blind_test_47.jsonl")
    ap.add_argument("--u40-checkpoint", type=Path, required=True, help="Path to retv2_armb_u000040.pt for Dim 5 Mirror Test")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory (Google Drive path on Colab)")
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=max(2, min(14, (os.cpu_count() or 4) - 2)))
    ap.add_argument("--max-kscb-train-rows", type=int, default=48000)
    ap.add_argument("--max-kscb-val-rows", type=int, default=6000)
    ap.add_argument("--dim4-pairs", type=int, default=100, help="100 pairs = 200 self-rollout games")
    ap.add_argument("--dim5-old-pairs", type=int, default=150, help="150 pairs = 300 Old u40 Mirror Validity games")
    ap.add_argument("--dim5-new-pairs", type=int, default=100, help="100 pairs = 200 NewRet-v3 pre-RL benchmark games")
    ap.add_argument("--max-partitions", type=int, default=6)
    ap.add_argument("--budget-sec", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke", action="store_true", help="Fast <10s preflight smoke test (2 games, 2 batches, zero real training)")
    ap.add_argument("--force", action="store_true", help="Recompute even if cached outputs exist")
    args = ap.parse_args()

    out_dir = args.out_dir
    shard_dir = out_dir / "shards_v3"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_summary = extract_all_v3_shards(
        kscb_path=args.kscb_path,
        room_train_path=args.room_data_dir / "room_train.jsonl",
        room_val_path=args.room_data_dir / "room_val.jsonl",
        shard_dir=shard_dir,
        workers=1 if args.smoke else args.workers,
        max_kscb_train_rows=40 if args.smoke else args.max_kscb_train_rows,
        max_kscb_val_rows=20 if args.smoke else args.max_kscb_val_rows,
        max_partitions=args.max_partitions,
        budget_sec=args.budget_sec,
        smoke=args.smoke,
        force=args.force,
    )

    train_summary = train_pure_blood_hco_models(
        shard_dir=shard_dir,
        ckpt_dir=ckpt_dir,
        device_str="cpu" if args.smoke else args.device,
        seed=args.seed,
        smoke=args.smoke,
        force=args.force,
    )

    scorecard = run_5d_turing_scorecard(
        blind_test_path=args.room_data_dir / "room_blind_test_47.jsonl",
        avg_ckpt=ckpt_dir / "hco_room_avg.pt",
        win_ckpt=ckpt_dir / "hco_winner.pt",
        u40_ckpt=args.u40_checkpoint,
        out_dir=out_dir,
        workers=1 if args.smoke else args.workers,
        dim4_pairs=args.dim4_pairs,
        dim5_old_pairs=args.dim5_old_pairs,
        dim5_new_pairs=args.dim5_new_pairs,
        max_partitions=args.max_partitions,
        budget_sec=args.budget_sec,
        seed=args.seed,
        smoke=args.smoke,
    )

    _atomic_save_json(
        out_dir / "stage2_manifest.json",
        {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "shards": shard_summary,
            "training": train_summary,
            "gates": scorecard["gates"],
        },
    )
    _log("DONE", "Stage 2 HCO pipeline finished cleanly", report=out_dir / "hco_turing_report.md")


if __name__ == "__main__":
    main()
