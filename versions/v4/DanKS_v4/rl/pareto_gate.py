"""5-Gate Anti-Regression Pareto Evaluator for DanKS v4.6 (Strictly Pure Zero-Search).

Prevents "fix A, break B" regressions during iterative Counterfactual Policy Improvement
by enforcing 5 simultaneous hard gates against BOTH the previous champion and the frozen
original anchor:
  Gate 1 (G1_H2H)        : Mirrored-pair 2v2 H2H vs previous champion (CRN BeanEV & p>0)
  Gate 2 (G2_Buckets)    : 4-bucket Formula-A opening-hand-strength protection
                           (<3.0, 3.0-5.0, 5.0-7.0, >=7.0) — strong hands cannot regress
  Gate 3 (G3_HetPartner) : Heterogeneous 1v3 paired-CRN rooms (FableDan / HCO-BC / control /
                           league / aggro) + 2v2 vs FableDan floor
  Gate 4 (G4_Tactics)    : Locked Blind-47 NLL / ECE drift cap vs frozen anchor +
                           in-game early-bomb spike guard
  Gate 5 (G5_Canary0Reg) : Monotonic zero-regression on all passing Canary-9 cases

100% pure zero-search neural evaluation: ZERO NewRet, ZERO versions/v3, ZERO guance imports.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from DanKS_v4.core import native_bridge
from DanKS_v4.core.canonical import (
    deduplicate_legal_actions,
    infer_action_rank,
    match_human_action_to_canonical,
)
from DanKS_v4.core.features import encode_actions_vectorized, encode_public_state
from DanKS_v4.core.schema import (
    ACTION_DIM,
    ACTION_OFFSET_KIND_OH,
    BOMB_KINDS,
    CARD_DIM,
    CARD_TO_IDX,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_BOMB_IDX,
    KIND_FOUR_KINGS_IDX,
    KIND_PAIR_IDX,
    KIND_PASS_IDX,
    KIND_SINGLE_IDX,
    KIND_STRAIGHT_FLUSH_IDX,
    KIND_STRAIGHT_IDX,
    KIND_TRIPLE_PLUS_IDX,
    STATE_DIM,
    card_to_engine,
    kind_to_engine,
    normalize_card,
)
from DanKS_v4.data.canary_9_cases import check_canary_action, load_canary_9_fixture
from DanKS_v4.data.loader import iter_canonical_games
from DanKS_v4.model.amp_utils import resolve_amp_config
from DanKS_v4.model.fabledan_gpu import BatchedTorchFableModel
from DanKS_v4.model.network import DanKSv4Net
from DanKS_v4.training.bc_dataset import _rank_to_engine, resolve_kept_seats
from DanKS_v4.training.supervised_trainer import compute_ece_15bin
from guandan.engine.moves import Moves

_STRAIGHT_WINDOWS: tuple[tuple[int, int, int, int, int], ...] = (
    (1, 2, 3, 4, 5),
    (2, 3, 4, 5, 6),
    (3, 4, 5, 6, 7),
    (4, 5, 6, 7, 8),
    (5, 6, 7, 8, 9),
    (6, 7, 8, 9, 10),
    (7, 8, 9, 10, 11),
    (8, 9, 10, 11, 12),
    (9, 10, 11, 12, 13),
    (10, 11, 12, 13, 14),
)
# Schema rank index 0..12 = '2','3','4','5','6','7','8','9','T','J','Q','K','A'
# Standard rank numbers: 2..13 for 2..K, 1 for A
_SCHEMA_R_TO_STD: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 1)
STRENGTH_BUCKETS: tuple[str, ...] = ("<3.0", "3.0-5.0", "5.0-7.0", ">=7.0")


@dataclass(frozen=True)
class ParetoGateThresholds:
    """Hard anti-regression thresholds enforced on every promotion decision.

    Progress requires clearing EITHER Channel A (mirrored H2H win with non-regressing
    heterogeneous play) OR Channel B (statistically significant heterogeneous real-world
    gain with non-regressing mirrored H2H), while ALL 4 anti-regression gates (G2 Buckets,
    G3 HetPartner + FableDan floor, G4 Blind-47 NLL & early-bomb guard, G5 Canary-9 zero
    regression) remain strictly enforced.
    """

    min_h2h_bean_ev: float = 0.03
    min_h2h_p_gt_zero: float = 0.85
    min_h2h_nonreg_bean_ev: float = -0.02
    min_het_promote_delta_ev: float = 0.05
    min_het_promote_p_gt_zero: float = 0.90
    max_strong_bucket_drop: float = 0.10
    max_anchor_strong_drop: float = 0.12
    min_weak_bucket_mean_delta: float = -0.02
    min_het_delta_ev: float = -0.01
    max_single_arch_drop: float = 0.12
    max_fable_2v2_drop_vs_prev: float = 0.10
    max_fable_2v2_drop_vs_anchor: float = 0.12
    max_blind_nll_drift_vs_anchor: float = 0.08
    max_early_bomb_spike_pct: float = 0.80


def compute_dual_channel_gates(
    *,
    h2h_bean_ev: float,
    h2h_p_gt_zero: float,
    het_delta_prev: float,
    het_p_gt_zero: float,
    g2_buckets: bool,
    g3_het_partner: bool,
    g4_tactics: bool,
    g5_canary_zero_reg: bool,
    thresholds: ParetoGateThresholds,
) -> dict[str, bool]:
    """Evaluate dual-channel progress + 4 strict anti-regression gates."""
    g1_h2h = (
        float(h2h_bean_ev) >= float(thresholds.min_h2h_bean_ev)
        and float(h2h_p_gt_zero) >= float(thresholds.min_h2h_p_gt_zero)
    )
    g1_het = (
        float(het_delta_prev) >= float(thresholds.min_het_promote_delta_ev)
        and float(het_p_gt_zero) >= float(thresholds.min_het_promote_p_gt_zero)
        and float(h2h_bean_ev) >= float(thresholds.min_h2h_nonreg_bean_ev)
    )
    g1_dual = bool(g1_h2h or g1_het)
    all_pass = bool(g1_dual and g2_buckets and g3_het_partner and g4_tactics and g5_canary_zero_reg)
    return {
        "G1_H2H": bool(g1_h2h),
        "G1_HetWin": bool(g1_het),
        "G1_DualWin": bool(g1_dual),
        "G2_Buckets": bool(g2_buckets),
        "G3_HetPartner": bool(g3_het_partner),
        "G4_Tactics": bool(g4_tactics),
        "G5_Canary0Reg": bool(g5_canary_zero_reg),
        "ALL_PASS": all_pass,
    }


def opening_strength_from_h54(hand_54: np.ndarray, level_idx: int) -> float:
    """Deterministic Formula-A opening-hand strength on a 54-card count vector.

    Matches the live room opening-strength scorer bit-for-bit with zero external deps.
    """
    lvl_i = int(level_idx)
    level_std = _SCHEMA_R_TO_STD[lvl_i]
    n_wild = int(hand_54[13 + lvl_i])
    n_bj = int(hand_54[52])
    n_rj = int(hand_54[53])

    suit_ranks: dict[int, set[int]] = {1: set(), 2: set(), 3: set(), 4: set()}
    rank_counts: Counter[int] = Counter()
    for cid in range(52):
        cnt = int(hand_54[cid])
        if cnt <= 0:
            continue
        suit_i = cid // 13  # 0=S(1), 1=H(2), 2=C(3), 3=D(4)
        r_i = cid % 13
        if suit_i == 1 and r_i == lvl_i:
            continue
        std_r = _SCHEMA_R_TO_STD[r_i]
        suit_ranks[suit_i + 1].add(std_r)
        rank_counts[std_r] += cnt

    four_kings = 1 if (n_rj == 2 and n_bj == 2) else 0
    eff_rj = 0 if four_kings else n_rj
    eff_bj = 0 if four_kings else n_bj
    no_top_control = 1 if (n_rj + n_bj + n_wild == 0) else 0
    fixed_control = 3.8 * four_kings + 1.6 * n_wild + 0.9 * eff_rj + 0.45 * eff_bj

    def _eval_arsenal(rc: Counter[int], has_sf: int) -> tuple[float, int]:
        n4 = n5 = n6p = eff_plain_level = raw_low_singles = 0
        for rank, count in rc.items():
            if count <= 0:
                continue
            if count == 4:
                n4 += 1
            elif count == 5:
                n5 += 1
            elif count >= 6:
                n6p += 1
            elif rank == level_std:
                eff_plain_level = count
            elif count == 1 and rank not in (1, 2):
                raw_low_singles += 1
        arsenal = (2.5 if has_sf else 0.0) + 1.7 * n4 + 2.8 * n5 + 3.8 * n6p
        loose_low = max(0, raw_low_singles - n_wild)
        excess_singles = max(0, loose_low - 4)
        penalty = round(0.35 * excess_singles + (0.50 if no_top_control else 0.0), 4)
        return arsenal + fixed_control + 0.45 * eff_plain_level - penalty, loose_low

    best = _eval_arsenal(rank_counts, 0)
    for s in (1, 2, 3, 4):
        present = suit_ranks[s]
        if len(present) < 5:
            continue
        for win in _STRAIGHT_WINDOWS:
            rrs = tuple(1 if r == 14 else r for r in win)
            if all(r in present for r in rrs):
                rem = Counter(rank_counts)
                for r in rrs:
                    rem[r] -= 1
                cand = _eval_arsenal(rem, 1)
                if cand[0] > best[0] + 1e-9 or (
                    abs(cand[0] - best[0]) <= 1e-9 and cand[1] < best[1]
                ):
                    best = cand
    return round(max(0.0, best[0]), 4)


def opening_strength_bucket(score: float) -> str:
    if score < 3.0:
        return "<3.0"
    if score < 5.0:
        return "3.0-5.0"
    if score < 7.0:
        return "5.0-7.0"
    return ">=7.0"


def bean_ev_from_finish_order(finish_order: Sequence[int], team: int) -> float:
    """Exact 1:2:4 BeanEV for ``team`` (0 = seats {0,2}, 1 = seats {1,3})."""
    t0 = int(finish_order[0]) % 2
    t1 = int(finish_order[1]) % 2
    t2 = int(finish_order[2]) % 2
    if t0 == team:
        if t1 == team:
            return 4.0
        if t2 == team:
            return 2.0
        return 1.0
    if t1 != team:
        return -4.0
    if t2 != team:
        return -2.0
    return -1.0


def _norm_cdf_p_gt_zero(mean: float, se: float) -> float:
    if se <= 1e-12:
        return 1.0 if mean > 0.0 else (0.0 if mean < 0.0 else 0.5)
    return 0.5 * (1.0 + math.erf((mean / se) / math.sqrt(2.0)))


def make_deals(seed_start: int, n_deals: int) -> list[dict[str, Any]]:
    """Pre-generate deterministic Guandan deals with balanced levels & first players."""
    cpp = native_bridge.get_native_module()
    FastTable = cpp.FastTable
    deals: list[dict[str, Any]] = []
    for g in range(n_deals):
        tmp = FastTable(512)
        tmp.reset_seeded(int(seed_start + g), g % 13, g % 4, 0)
        h54 = tmp.hands_54()
        dealt = np.zeros((4, 27), dtype=np.uint8)
        strengths: list[float] = []
        for s in range(4):
            cs: list[int] = []
            for cid in range(CARD_DIM):
                cs.extend([cid] * int(h54[s, cid]))
            dealt[s, :] = np.asarray(cs, dtype=np.uint8)
            strengths.append(opening_strength_from_h54(h54[s], int(tmp.level_idx)))
        deals.append(
            {
                "lvl_idx": int(tmp.level_idx),
                "fp": int(tmp.first_player),
                "dealt": dealt,
                "strengths": strengths,
            }
        )
    return deals


def run_batched_policy_tables(
    tables: Sequence[Any],
    seat_policies: Sequence[Sequence[str]],
    v4_models: Mapping[str, DanKSv4Net],
    *,
    fable_model: BatchedTorchFableModel | None = None,
    device: torch.device | str = "cuda",
    amp_dtype: str = "auto",
    track_seat_idx: Sequence[int] | None = None,
    telemetry: Counter[str] | None = None,
    chunk_size: int = 256,
) -> None:
    """Run arbitrary FastTable batches to completion with mixed v4.5 + FableDan GPU seats.

    Strictly greedy (deterministic argmax) for zero-variance Common Random Numbers (CRN)
    rollouts and paired evaluation.
    """
    dev = torch.device(device)
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        dev, use_amp=(dev.type == "cuda"), requested_dtype=amp_dtype
    )
    cpp = native_bridge.get_native_module()

    sv_buf = np.empty((chunk_size, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((chunk_size, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    active = [i for i, t in enumerate(tables) if not t.done]

    while active:
        by_model: dict[str, list[int]] = {}
        fable_ids: list[int] = []
        next_active: list[int] = []

        for idx in active:
            t = tables[idx]
            while (not t.done) and t.num_legal_actions == 1:
                t.step(0)
            if not t.done:
                m_key = seat_policies[idx][int(t.current_seat)]
                if m_key == "fabledan":
                    fable_ids.append(idx)
                else:
                    by_model.setdefault(m_key, []).append(idx)
                next_active.append(idx)

        if not next_active:
            break

        # 1. Batched GPU forward for all DanKS v4 slots
        for m_key, idxs in by_model.items():
            net = v4_models[m_key]
            for c0 in range(0, len(idxs), chunk_size):
                chunk_ids = idxs[c0 : c0 + chunk_size]
                bsz = len(chunk_ids)
                total_act = sum(int(tables[i].num_legal_actions) for i in chunk_ids)
                am_buf = np.empty((total_act, ACTION_DIM), dtype=np.float32)
                offs = np.empty(bsz + 1, dtype=np.int64)
                offs[0] = 0
                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    s = int(t.current_seat)
                    na = int(t.num_legal_actions)
                    t.encode_public_state_into(s, sv_buf[bi], hm_buf[bi])
                    a0 = int(offs[bi])
                    a1 = a0 + na
                    t.encode_actions_into(s, am_buf[a0:a1])
                    offs[bi + 1] = a1

                with torch.inference_mode(), torch.amp.autocast(
                    device_type=dev.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    out = net.forward_public(
                        torch.from_numpy(sv_buf[:bsz]).to(dev),
                        torch.from_numpy(hm_buf[:bsz]).to(dev),
                        torch.from_numpy(am_buf).to(dev),
                        torch.from_numpy(offs).to(dev),
                        return_belief=False,
                        detach_v_pub=True,
                    )
                lg_all = out.flat_logits.float().cpu().numpy()

                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    chosen = int(np.argmax(lg_all[a0:a1]))
                    if (
                        telemetry is not None
                        and track_seat_idx is not None
                        and int(t.current_seat) == int(track_seat_idx[tid])
                    ):
                        _record_turn_telemetry(t, am_buf[a0:a1], chosen, telemetry)
                    t.step(chosen)

        # 2. Batched GPU forward for native C++20 FableDan seats
        if fable_ids:
            if fable_model is None:
                raise RuntimeError("Seat policy 'fabledan' requested but fable_model is None")
            fable_chunk = min(chunk_size, 128)
            for c0 in range(0, len(fable_ids), fable_chunk):
                chunk_ids = fable_ids[c0 : c0 + fable_chunk]
                bsz = len(chunk_ids)
                raw_tokens: list[np.ndarray] = []
                seq_lens = np.empty(bsz, dtype=np.int64)
                feats_list: list[np.ndarray] = []
                u2c_list: list[np.ndarray] = []
                offs = np.empty(bsz + 1, dtype=np.int64)
                offs[0] = 0
                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    s = int(t.current_seat)
                    toks, slen, ufeats, u2c, _c2u, _skeys = cpp.encode_fabledan_table(t, s)
                    raw_tokens.append(toks)
                    seq_lens[bi] = int(slen)
                    feats_list.append(ufeats)
                    u2c_list.append(u2c)
                    offs[bi + 1] = offs[bi] + int(ufeats.shape[0])

                t_max = max(1, int(seq_lens.max()))
                tok_mat = np.empty((bsz, t_max), dtype=np.int64)
                for bi, toks in enumerate(raw_tokens):
                    tok_mat[bi, :] = toks[:t_max]
                feats_flat = np.concatenate(feats_list, axis=0)

                with torch.inference_mode():
                    flat_q = fable_model.forward_q_values(
                        torch.from_numpy(tok_mat).to(dev),
                        torch.from_numpy(seq_lens).to(dev),
                        torch.from_numpy(feats_flat).to(dev),
                        torch.from_numpy(offs).to(dev),
                        amp_dtype=compute_dtype,
                    )
                q_np = flat_q.float().cpu().numpy()
                for bi, tid in enumerate(chunk_ids):
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    u_best = int(np.argmax(q_np[a0:a1]))
                    canon_idx = int(u2c_list[bi][u_best])
                    tables[tid].step(canon_idx)

        active = [i for i in next_active if not tables[i].done]


def _record_turn_telemetry(
    table: Any,
    act_mat_turn: np.ndarray,
    chosen_idx: int,
    telemetry: Counter[str],
) -> None:
    all_k = np.argmax(
        act_mat_turn[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11], axis=1
    )
    k_idx = int(all_k[chosen_idx])
    is_fl = bool(table.is_free_lead)
    rem = int(table.public_counts[int(table.current_seat)])

    telemetry["turns"] += 1
    if is_fl:
        telemetry["fl"] += 1
        if k_idx == KIND_STRAIGHT_IDX:
            telemetry["fl_straight"] += 1
        elif k_idx == KIND_SINGLE_IDX:
            telemetry["fl_single"] += 1
        elif k_idx == KIND_PAIR_IDX:
            telemetry["fl_pair"] += 1
        elif k_idx == KIND_TRIPLE_PLUS_IDX:
            telemetry["fl_full"] += 1
    else:
        telemetry["fol"] += 1
        if k_idx == KIND_PASS_IDX:
            telemetry["fol_pass"] += 1

    if k_idx in (KIND_BOMB_IDX, KIND_STRAIGHT_FLUSH_IDX, KIND_FOUR_KINGS_IDX):
        telemetry["bombs"] += 1
        if rem >= 18:
            telemetry["early_bomb"] += 1
        elif rem >= 10:
            telemetry["mid_bomb"] += 1
        else:
            telemetry["late_bomb"] += 1

    has_b = bool(
        np.any(
            (all_k == KIND_BOMB_IDX)
            | (all_k == KIND_STRAIGHT_FLUSH_IDX)
            | (all_k == KIND_FOUR_KINGS_IDX)
        )
    )
    if has_b:
        if rem >= 18:
            telemetry["eb_opp"] += 1
        elif rem >= 10:
            telemetry["mb_opp"] += 1
        else:
            telemetry["lb_opp"] += 1


def _summarize_telemetry(telemetry: Counter[str]) -> dict[str, Any]:
    return {
        "turns": int(telemetry["turns"]),
        "bomb_all": round(telemetry["bombs"] / max(1, telemetry["turns"]) * 100.0, 2),
        "eb_rate": round(telemetry["early_bomb"] / max(1, telemetry["eb_opp"]) * 100.0, 2),
        "mb_rate": round(telemetry["mid_bomb"] / max(1, telemetry["mb_opp"]) * 100.0, 2),
        "lb_rate": round(telemetry["late_bomb"] / max(1, telemetry["lb_opp"]) * 100.0, 2),
        "fl_straight": round(telemetry["fl_straight"] / max(1, telemetry["fl"]) * 100.0, 2),
        "fl_single": round(telemetry["fl_single"] / max(1, telemetry["fl"]) * 100.0, 2),
        "fl_pair": round(telemetry["fl_pair"] / max(1, telemetry["fl"]) * 100.0, 2),
        "fl_full": round(telemetry["fl_full"] / max(1, telemetry["fl"]) * 100.0, 2),
        "fol_pass": round(telemetry["fol_pass"] / max(1, telemetry["fol"]) * 100.0, 2),
    }


def _prepare_static_fixtures(
    canary_path: Path | None,
    blind_path: Path | None,
    manifest_path: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pre-encode Canary-9 and Blind-47 once so every candidate evaluates in <0.3s."""
    c2i = CARD_TO_IDX
    canary_items: list[dict[str, Any]] = []
    if canary_path is not None and canary_path.is_file():
        for case in load_canary_9_fixture(canary_path):
            seat = int(case["danks_seat"])
            lvl = str(case["level_label"])
            hand = [normalize_card(c) for c in case["hand_cards"]]
            pub_counts_rel = [int(x) for x in case["public_counts"]]
            history = list(case["history"])
            played_by_seat = np.zeros((4, CARD_DIM), dtype=np.float32)
            last_cards: list[str] | None = None
            for h in history:
                h_cards = h.get("cards") or ()
                if h_cards:
                    pos = int(h["pos"])
                    norm_hc = [normalize_card(c) for c in h_cards]
                    for c in norm_hc:
                        played_by_seat[pos, c2i[c]] += 1.0
                    last_cards = norm_hc
            played_rel = played_by_seat[[(seat + off) % 4 for off in range(4)]]
            cur_cards = None if bool(case["is_free_lead"]) else last_cards
            sv, hm = encode_public_state(
                seat,
                lvl,
                hand,
                pub_counts_rel,
                played_rel,
                case["current_kind"],
                case["current_rank"],
                int(case["current_size"]),
                cur_cards,
                case["last_player_rel"],
                history,
            )
            canon_actions = deduplicate_legal_actions(hand, lvl, case["legal_actions"])
            am = encode_actions_vectorized(
                hand, lvl, canon_actions, pub_counts_rel, case["current_kind"]
            )
            canary_items.append(
                {"case": case, "sv": sv, "hm": hm, "am": am, "canon": canon_actions}
            )

    blind_turns: list[dict[str, Any]] = []
    if blind_path is not None and blind_path.is_file():
        mpath = manifest_path if (manifest_path is not None and manifest_path.is_file()) else None
        for game in iter_canonical_games(blind_path, allow_blind=True, manifest_path=mpath):
            lvl = str(game["level"])
            wild_lbl = f"H{lvl}"
            kept_seats = resolve_kept_seats(game, "human_seats")
            hands: list[list[str]] = [list(h) for h in game["initial_hands"]]
            played_by_abs = np.zeros((4, CARD_DIM), dtype=np.float32)
            rem_counts = [27, 27, 27, 27]
            history_events: list[dict[str, Any]] = []
            first_finisher_abs: int | None = None
            last_kind_canon: str | None = None
            last_rank_canon: str | None = None
            last_cards_canon: list[str] | None = None
            last_size = 0
            last_player_abs: int | None = None
            last_play_eng: list[Any] | None = None

            for act in game["actions"]:
                p = int(act["player"])
                is_free_lead = bool(act["free_lead_before"])
                if is_free_lead:
                    last_kind_canon = None
                    last_rank_canon = None
                    last_cards_canon = None
                    last_size = 0
                    last_player_abs = None
                    last_play_eng = None

                act_is_pass = str(act["kind"]) == "pass"
                cname = "PASS" if act_is_pass else str(act["combo_name"])
                cards = [] if act_is_pass else list(act["cards"])
                inferred_r = "PASS" if act_is_pass else infer_action_rank(cname, cards, lvl)

                if p in kept_seats:
                    eng_hand = [card_to_engine(c) for c in hands[p]]
                    hearts = eng_hand.count(wild_lbl)
                    mv = Moves()
                    if last_play_eng is None:
                        mv.parse_first_action(eng_hand, hearts, lvl)
                    else:
                        mv.parse_second_action(eng_hand, hearts, lvl, last_play_eng, None, None)
                    canon = deduplicate_legal_actions(hands[p], lvl, mv)
                    if len(canon) >= 2:
                        if act_is_pass:
                            target_idx = match_human_action_to_canonical(
                                "PASS", "PASS", [], lvl, hands[p], canon
                            )
                        else:
                            target_idx = match_human_action_to_canonical(
                                cname, inferred_r, cards, lvl, hands[p], canon
                            )
                        if target_idx >= 0:
                            pub_counts_rel = [rem_counts[(p + off) % 4] for off in range(4)]
                            played_rel = played_by_abs[[(p + off) % 4 for off in range(4)]]
                            lp_rel = None if is_free_lead or last_player_abs is None else (last_player_abs - p) % 4
                            ff_rel = -1 if first_finisher_abs is None else (first_finisher_abs - p) % 4
                            sv, hm = encode_public_state(
                                p,
                                lvl,
                                hands[p],
                                pub_counts_rel,
                                played_rel,
                                None if is_free_lead else last_kind_canon,
                                None if is_free_lead else last_rank_canon,
                                0 if is_free_lead else last_size,
                                None if is_free_lead else last_cards_canon,
                                lp_rel,
                                history_events,
                                first_finisher_rel=ff_rel,
                            )
                            am = encode_actions_vectorized(
                                hands[p],
                                lvl,
                                canon,
                                pub_counts_rel,
                                None if is_free_lead else last_kind_canon,
                            )
                            blind_turns.append(
                                {
                                    "hand_len": len(hands[p]),
                                    "is_free_lead": is_free_lead,
                                    "canon_kinds": [ca.kind for ca in canon],
                                    "human_idx": int(target_idx),
                                    "has_bomb": any(ca.kind in BOMB_KINDS for ca in canon),
                                    "has_sf": any(ca.kind == "StraightFlush" for ca in canon),
                                    "state_vec": sv,
                                    "hist_mat": hm,
                                    "act_mat": am,
                                }
                            )

                if act_is_pass:
                    history_events.append(
                        {
                            "player": p,
                            "kind": "PASS",
                            "rank": "PASS",
                            "cards": [],
                            "size": 0,
                            "is_free_lead": False,
                            "wilds_used": 0,
                            "remaining_after": rem_counts[p],
                        }
                    )
                else:
                    w_used = 0
                    for c in cards:
                        hands[p].remove(c)
                        nc = normalize_card(c)
                        if nc == wild_lbl:
                            w_used += 1
                        played_by_abs[p, c2i[nc]] += 1.0
                    rem_counts[p] -= len(cards)
                    if rem_counts[p] == 0 and first_finisher_abs is None:
                        first_finisher_abs = p
                    last_kind_canon = cname
                    last_rank_canon = inferred_r
                    last_cards_canon = list(cards)
                    last_size = len(cards)
                    last_player_abs = p
                    last_play_eng = [
                        kind_to_engine(cname),
                        _rank_to_engine(inferred_r),
                        [card_to_engine(c) for c in cards],
                    ]
                    history_events.append(
                        {
                            "player": p,
                            "kind": cname,
                            "rank": inferred_r,
                            "cards": list(cards),
                            "size": len(cards),
                            "is_free_lead": is_free_lead,
                            "wilds_used": w_used,
                            "remaining_after": rem_counts[p],
                        }
                    )
    return canary_items, blind_turns


class ParetoGateEvaluator:
    """Reusable 5-gate anti-regression evaluator for iterative Counterfactual PI."""

    def __init__(
        self,
        anchor_model: DanKSv4Net,
        *,
        ref_models: Mapping[str, DanKSv4Net] | None = None,
        fable_model: BatchedTorchFableModel | None = None,
        device: torch.device | str = "cuda",
        amp_dtype: str = "auto",
        canary_path: Path | None = None,
        blind_path: Path | None = None,
        manifest_path: Path | None = None,
        n_h2h_pairs: int = 500,
        n_het_per_arch: int = 250,
        n_fable_pairs: int = 250,
        eval_seed_base: int = 700000,
        thresholds: ParetoGateThresholds | None = None,
        chunk_size: int = 256,
    ) -> None:
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype
        self.chunk_size = int(chunk_size)
        self.thresholds = thresholds or ParetoGateThresholds()

        self.anchor_model = anchor_model
        self.anchor_model.eval()
        self.ref_models: dict[str, DanKSv4Net] = {
            k: m.eval() for k, m in (ref_models or {}).items()
        }
        self.fable_model = fable_model
        if self.fable_model is not None:
            self.fable_model.eval()

        # Build heterogeneous 1v3 room archetypes dynamically from available reference bots
        self.het_archetypes: list[tuple[str, list[str]]] = self._build_het_archetypes()

        self.n_h2h_pairs = int(n_h2h_pairs)
        self.n_het_per_arch = int(n_het_per_arch)
        self.n_fable_pairs = int(n_fable_pairs) if self.fable_model is not None else 0

        # Strictly disjoint evaluation seed slices (training uses >= 900_000)
        self.h2h_deals = make_deals(eval_seed_base, self.n_h2h_pairs)
        self.het_deals = make_deals(
            eval_seed_base + 20000, self.n_het_per_arch * len(self.het_archetypes)
        )
        self.fable_deals = (
            make_deals(eval_seed_base + 50000, self.n_fable_pairs)
            if self.n_fable_pairs > 0
            else []
        )

        self.canary_items, self.blind_turns = _prepare_static_fixtures(
            canary_path, blind_path, manifest_path
        )

        # Evaluate frozen anchor once as immutable floor
        self.anchor_static = self._eval_static(self.anchor_model)
        self.anchor_het = self._run_het_1v3(self.anchor_model)
        self.anchor_fable = (
            self._run_fable_2v2(self.anchor_model) if self.n_fable_pairs > 0 else None
        )
        self.anchor_canary_passing: set[str] = {
            cid
            for cid, info in self.anchor_static["canary"]["details"].items()
            if info["passed"]
        }

        # Previous champion starts as the frozen anchor; advances ONLY on ALL_PASS promotion
        self.prev_champ: DanKSv4Net = self.anchor_model
        self.prev_static = self.anchor_static
        self.prev_het = self.anchor_het
        self.prev_fable = self.anchor_fable
        self.protected_canary_passing: set[str] = set(self.anchor_canary_passing)

    def _build_het_archetypes(self) -> list[tuple[str, list[str]]]:
        """Build 3-4 diverse 1v3 room archetypes from available ref_models + FableDan."""
        avail = set(self.ref_models.keys())
        archetypes: list[tuple[str, list[str]]] = []

        if "control" in avail:
            opp1 = "anchor"
            opp3 = "aggro" if "aggro" in avail else "control"
            archetypes.append(("partner_control", ["seat0", opp1, "control", opp3]))
        if "hco_bc" in avail:
            opp1 = "hco_bc"
            opp3 = "league" if "league" in avail else ("aggro" if "aggro" in avail else "anchor")
            archetypes.append(("partner_hcobc", ["seat0", opp1, "hco_bc", opp3]))
        if self.fable_model is not None:
            archetypes.append(("partner_fabledan", ["seat0", "fabledan", "fabledan", "fabledan"]))
        if "league" in avail:
            opp3 = "aggro" if "aggro" in avail else ("control" if "control" in avail else "anchor")
            archetypes.append(("partner_league", ["seat0", "league", "league", opp3]))
        elif "aggro" in avail:
            opp3 = "control" if "control" in avail else "anchor"
            archetypes.append(("partner_aggro", ["seat0", "aggro", "aggro", opp3]))

        if not archetypes:
            archetypes.append(("partner_anchor", ["seat0", "anchor", "anchor", "anchor"]))
        return archetypes

    def promote_champion(self, new_champ: DanKSv4Net, eval_cache: dict[str, Any] | None = None) -> None:
        """Advance ``prev_champ`` after a verified ALL_PASS promotion (monotonic Canary guard)."""
        self.prev_champ = new_champ
        self.prev_champ.eval()
        if eval_cache is not None and "_raw_het" in eval_cache:
            self.prev_static = eval_cache["_raw_static"]
            self.prev_het = eval_cache["_raw_het"]
            self.prev_fable = eval_cache["_raw_fable"]
        else:
            self.prev_static = self._eval_static(self.prev_champ)
            self.prev_het = self._run_het_1v3(self.prev_champ)
            self.prev_fable = (
                self._run_fable_2v2(self.prev_champ) if self.n_fable_pairs > 0 else None
            )
        new_passing = {
            cid
            for cid, info in self.prev_static["canary"]["details"].items()
            if info["passed"]
        }
        self.protected_canary_passing |= new_passing

    def _eval_static(self, net: DanKSv4Net) -> dict[str, Any]:
        net.eval()
        amp_enabled, compute_dtype, _ = resolve_amp_config(
            self.device, use_amp=(self.device.type == "cuda"), requested_dtype=self.amp_dtype
        )

        # 1. Canary-9
        c_passed = 0
        c_details: dict[str, dict[str, Any]] = {}
        with torch.inference_mode():
            for item in self.canary_items:
                case = item["case"]
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    out = net.forward_public(
                        torch.from_numpy(item["sv"][None]).to(self.device),
                        torch.from_numpy(item["hm"][None]).to(self.device),
                        torch.from_numpy(item["am"]).to(self.device),
                        torch.tensor([0, len(item["canon"])], dtype=torch.int64, device=self.device),
                        return_belief=False,
                        detach_v_pub=True,
                    )
                lg = out.flat_logits.float().cpu().numpy()
                pr = np.exp(lg - lg.max())
                pr /= pr.sum()
                top_i = int(np.argmax(lg))
                chosen = item["canon"][top_i]
                diag = check_canary_action(case, chosen.kind, chosen.cards, chosen.rank)
                if diag["passed"]:
                    c_passed += 1
                c_details[str(case.get("case_id"))] = {
                    "passed": bool(diag["passed"]),
                    "kind": chosen.kind,
                    "prob": round(float(pr[top_i]) * 100.0, 1),
                }

        # 2. Blind-47
        blind_stats: dict[str, float] = {
            "mc_top1": 0.0,
            "mc_nll": 0.0,
            "ece_15bin": 0.0,
            "early_bomb": 0.0,
            "mid_bomb": 0.0,
            "late_bomb": 0.0,
            "sf_when_legal": 0.0,
            "free_straight": 0.0,
            "follow_pass": 0.0,
        }
        if self.blind_turns:
            preds: list[dict[str, Any]] = []
            confs: list[float] = []
            corrs: list[float] = []
            with torch.inference_mode():
                for start in range(0, len(self.blind_turns), 64):
                    chunk = self.blind_turns[start : start + 64]
                    s_b = torch.from_numpy(np.stack([t["state_vec"] for t in chunk])).to(self.device)
                    h_b = torch.from_numpy(np.stack([t["hist_mat"] for t in chunk])).to(self.device)
                    a_b = torch.from_numpy(np.concatenate([t["act_mat"] for t in chunk], axis=0)).to(self.device)
                    offs = [0]
                    for t in chunk:
                        offs.append(offs[-1] + len(t["canon_kinds"]))
                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=compute_dtype, enabled=amp_enabled
                    ):
                        out = net.forward_public(
                            s_b,
                            h_b,
                            a_b,
                            torch.tensor(offs, dtype=torch.int64, device=self.device),
                            return_belief=False,
                            detach_v_pub=True,
                        )
                    lg_all = out.flat_logits.float().cpu().numpy()
                    for bi, t in enumerate(chunk):
                        lg = lg_all[offs[bi] : offs[bi + 1]]
                        lg64 = lg.astype(np.float64)
                        shifted = lg64 - float(lg64.max())
                        log_pr = shifted - math.log(float(np.exp(shifted).sum()))
                        pr = np.exp(log_pr)
                        ci = int(np.argmax(lg64))
                        hi = int(t["human_idx"])
                        hit = ci == hi
                        preds.append(
                            {
                                "kind": t["canon_kinds"][ci],
                                "hit": hit,
                                "nll": float(-log_pr[hi]),
                            }
                        )
                        confs.append(float(pr[ci]))
                        corrs.append(1.0 if hit else 0.0)

            idx_eb = [i for i, t in enumerate(self.blind_turns) if t["has_bomb"] and t["hand_len"] >= 18]
            idx_mb = [i for i, t in enumerate(self.blind_turns) if t["has_bomb"] and 10 <= t["hand_len"] <= 17]
            idx_lb = [i for i, t in enumerate(self.blind_turns) if t["has_bomb"] and t["hand_len"] <= 9]
            idx_hsf = [i for i, t in enumerate(self.blind_turns) if t["has_sf"]]
            idx_fl = [i for i, t in enumerate(self.blind_turns) if t["is_free_lead"]]
            idx_fol = [i for i, t in enumerate(self.blind_turns) if not t["is_free_lead"]]

            blind_stats = {
                "mc_top1": round(sum(p["hit"] for p in preds) / max(1, len(preds)) * 100.0, 2),
                "mc_nll": round(float(np.mean([p["nll"] for p in preds])), 4),
                "ece_15bin": round(
                    float(
                        compute_ece_15bin(
                            np.asarray(confs, dtype=np.float64),
                            np.asarray(corrs, dtype=np.float64),
                        )
                    ),
                    4,
                ),
                "early_bomb": round(
                    sum(preds[i]["kind"] in BOMB_KINDS for i in idx_eb) / max(1, len(idx_eb)) * 100.0,
                    2,
                ),
                "mid_bomb": round(
                    sum(preds[i]["kind"] in BOMB_KINDS for i in idx_mb) / max(1, len(idx_mb)) * 100.0,
                    2,
                ),
                "late_bomb": round(
                    sum(preds[i]["kind"] in BOMB_KINDS for i in idx_lb) / max(1, len(idx_lb)) * 100.0,
                    2,
                ),
                "sf_when_legal": round(
                    sum(preds[i]["kind"] == "StraightFlush" for i in idx_hsf) / max(1, len(idx_hsf)) * 100.0,
                    2,
                ),
                "free_straight": round(
                    sum(preds[i]["kind"] == "Straight" for i in idx_fl) / max(1, len(idx_fl)) * 100.0,
                    2,
                ),
                "follow_pass": round(
                    sum(preds[i]["kind"] == "PASS" for i in idx_fol) / max(1, len(idx_fol)) * 100.0,
                    2,
                ),
            }

        return {
            "canary": {"passed": c_passed, "total": len(self.canary_items), "details": c_details},
            "blind_47": blind_stats,
        }

    def _run_het_1v3(self, seat0_net: DanKSv4Net) -> dict[str, Any]:
        cpp = native_bridge.get_native_module()
        FastTable = cpp.FastTable
        v4_models: dict[str, DanKSv4Net] = {"seat0": seat0_net, "anchor": self.anchor_model}
        v4_models.update(self.ref_models)

        tables: list[Any] = []
        seat_policies: list[list[str]] = []
        track_seat: list[int] = []
        arch_tags: list[str] = []
        seat0_strengths: list[float] = []

        for idx, d in enumerate(self.het_deals):
            ai = idx // self.n_het_per_arch
            aname, pols = self.het_archetypes[ai]
            t = FastTable(512)
            t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], 0)
            tables.append(t)
            seat_policies.append(pols)
            track_seat.append(0)
            arch_tags.append(aname)
            seat0_strengths.append(float(d["strengths"][0]))

        telem: Counter[str] = Counter()
        run_batched_policy_tables(
            tables,
            seat_policies,
            v4_models,
            fable_model=self.fable_model,
            device=self.device,
            amp_dtype=self.amp_dtype,
            track_seat_idx=track_seat,
            telemetry=telem,
            chunk_size=self.chunk_size,
        )

        beans = np.asarray(
            [bean_ev_from_finish_order(list(t.finish_order), 0) for t in tables], dtype=np.float64
        )
        wins = (beans > 0.0).astype(np.float64)

        by_arch: dict[str, dict[str, Any]] = {}
        for aname, _ in self.het_archetypes:
            mask = np.asarray([a == aname for a in arch_tags], dtype=bool)
            by_arch[aname] = {
                "n": int(mask.sum()),
                "wr": float(wins[mask].mean()),
                "bean_ev": float(beans[mask].mean()),
                "beans": beans[mask],
            }

        by_bucket: dict[str, dict[str, Any]] = {}
        b_tags = [opening_strength_bucket(s) for s in seat0_strengths]
        for bn in STRENGTH_BUCKETS:
            mask = np.asarray([b == bn for b in b_tags], dtype=bool)
            if mask.any():
                by_bucket[bn] = {
                    "n": int(mask.sum()),
                    "wr": float(wins[mask].mean()),
                    "bean_ev": float(beans[mask].mean()),
                    "dw": float((beans[mask] == 4.0).mean()),
                    "dl": float((beans[mask] == -4.0).mean()),
                    "beans": beans[mask],
                }

        return {
            "n": len(tables),
            "wr": float(wins.mean()),
            "bean_ev": float(beans.mean()),
            "beans": beans,
            "wins": wins,
            "by_arch": by_arch,
            "by_bucket": by_bucket,
            "telem": _summarize_telemetry(telem),
        }

    def _run_paired_h2h(self, cand_net: DanKSv4Net, opp_net: DanKSv4Net) -> dict[str, Any]:
        cpp = native_bridge.get_native_module()
        FastTable = cpp.FastTable
        v4_models = {"cand": cand_net, "opp": opp_net}

        tables: list[Any] = []
        seat_policies: list[list[str]] = []
        cand_team: list[int] = []
        for d in self.h2h_deals:
            ta = FastTable(512)
            ta.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], 0)
            tables.append(ta)
            seat_policies.append(["cand", "opp", "cand", "opp"])
            cand_team.append(0)

            tb = FastTable(512)
            tb.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], 0)
            tables.append(tb)
            seat_policies.append(["opp", "cand", "opp", "cand"])
            cand_team.append(1)

        run_batched_policy_tables(
            tables,
            seat_policies,
            v4_models,
            device=self.device,
            amp_dtype=self.amp_dtype,
            chunk_size=self.chunk_size,
        )

        beans = np.asarray(
            [bean_ev_from_finish_order(list(t.finish_order), cand_team[i]) for i, t in enumerate(tables)],
            dtype=np.float64,
        )
        wins = (beans > 0.0).astype(np.float64)
        pair_beans = 0.5 * (beans[0::2] + beans[1::2])
        pair_wins = 0.5 * (wins[0::2] + wins[1::2])
        mean_b = float(pair_beans.mean())
        se_b = float(pair_beans.std(ddof=1) / math.sqrt(len(pair_beans))) if len(pair_beans) > 1 else 0.0
        mean_w = float(pair_wins.mean())
        se_w = float(pair_wins.std(ddof=1) / math.sqrt(len(pair_wins))) if len(pair_wins) > 1 else 0.0

        return {
            "n_games": len(tables),
            "n_pairs": len(self.h2h_deals),
            "wr": round(mean_w, 4),
            "wr_se": round(se_w, 4),
            "bean_ev": round(mean_b, 4),
            "bean_se": round(se_b, 4),
            "p_gt_zero": round(_norm_cdf_p_gt_zero(mean_b, se_b), 4),
            "dw": round(float((beans == 4.0).mean()), 4),
            "dl": round(float((beans == -4.0).mean()), 4),
        }

    def _run_fable_2v2(self, cand_net: DanKSv4Net) -> dict[str, Any]:
        cpp = native_bridge.get_native_module()
        FastTable = cpp.FastTable
        v4_models = {"cand": cand_net}

        tables: list[Any] = []
        seat_policies: list[list[str]] = []
        cand_team: list[int] = []
        for d in self.fable_deals:
            ta = FastTable(512)
            ta.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], 0)
            tables.append(ta)
            seat_policies.append(["cand", "fabledan", "cand", "fabledan"])
            cand_team.append(0)

            tb = FastTable(512)
            tb.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], 0)
            tables.append(tb)
            seat_policies.append(["fabledan", "cand", "fabledan", "cand"])
            cand_team.append(1)

        run_batched_policy_tables(
            tables,
            seat_policies,
            v4_models,
            fable_model=self.fable_model,
            device=self.device,
            amp_dtype=self.amp_dtype,
            chunk_size=self.chunk_size,
        )

        beans = np.asarray(
            [bean_ev_from_finish_order(list(t.finish_order), cand_team[i]) for i, t in enumerate(tables)],
            dtype=np.float64,
        )
        wins = (beans > 0.0).astype(np.float64)
        pair_beans = 0.5 * (beans[0::2] + beans[1::2])
        mean_b = float(pair_beans.mean())
        se_b = float(pair_beans.std(ddof=1) / math.sqrt(len(pair_beans))) if len(pair_beans) > 1 else 0.0
        return {
            "n_games": len(tables),
            "wr": round(float(wins.mean()), 4),
            "bean_ev": round(mean_b, 4),
            "bean_se": round(se_b, 4),
            "beans": beans,
        }

    def evaluate_candidate(
        self,
        name: str,
        cand_net: DanKSv4Net,
        *,
        eval_vs_anchor: bool = False,
        keep_raw_cache: bool = False,
    ) -> dict[str, Any]:
        """Evaluate ``cand_net`` across all 5 anti-regression gates vs ``prev_champ`` & ``anchor``."""
        t0 = time.perf_counter()
        cand_net.eval()

        st = self._eval_static(cand_net)
        het = self._run_het_1v3(cand_net)
        h2h_prev = self._run_paired_h2h(cand_net, self.prev_champ)
        h2h_anchor = (
            self._run_paired_h2h(cand_net, self.anchor_model)
            if (eval_vs_anchor and self.prev_champ is not self.anchor_model)
            else h2h_prev
        )
        fable = self._run_fable_2v2(cand_net) if self.n_fable_pairs > 0 else None

        # Paired Het-1v3 deltas vs prev_champ AND vs frozen anchor
        diff_prev = het["beans"] - self.prev_het["beans"]
        het_delta_prev = float(diff_prev.mean())
        het_se_prev = (
            float(diff_prev.std(ddof=1) / math.sqrt(len(diff_prev))) if len(diff_prev) > 1 else 0.0
        )
        diff_anc = het["beans"] - self.anchor_het["beans"]
        het_delta_anc = float(diff_anc.mean())

        arch_deltas: dict[str, dict[str, float]] = {}
        for aname in het["by_arch"]:
            db_p = het["by_arch"][aname]["beans"] - self.prev_het["by_arch"][aname]["beans"]
            db_a = het["by_arch"][aname]["beans"] - self.anchor_het["by_arch"][aname]["beans"]
            arch_deltas[aname] = {
                "wr": round(het["by_arch"][aname]["wr"] * 100.0, 2),
                "bean_ev": round(het["by_arch"][aname]["bean_ev"], 3),
                "delta_prev": round(float(db_p.mean()), 3),
                "delta_anchor": round(float(db_a.mean()), 3),
            }

        bucket_deltas: dict[str, dict[str, Any]] = {}
        for bn in STRENGTH_BUCKETS:
            if bn in het["by_bucket"]:
                db_p = het["by_bucket"][bn]["beans"] - self.prev_het["by_bucket"][bn]["beans"]
                db_a = het["by_bucket"][bn]["beans"] - self.anchor_het["by_bucket"][bn]["beans"]
                bucket_deltas[bn] = {
                    "n": int(het["by_bucket"][bn]["n"]),
                    "wr": round(het["by_bucket"][bn]["wr"] * 100.0, 2),
                    "bean_ev": round(het["by_bucket"][bn]["bean_ev"], 3),
                    "delta_prev": round(float(db_p.mean()), 3),
                    "delta_anchor": round(float(db_a.mean()), 3),
                    "dw": round(het["by_bucket"][bn]["dw"] * 100.0, 1),
                    "dl": round(het["by_bucket"][bn]["dl"] * 100.0, 1),
                }

        # FableDan 2v2 paired deltas
        fable_summary: dict[str, Any] | None = None
        fable_ok = True
        if fable is not None and self.prev_fable is not None and self.anchor_fable is not None:
            fd_prev = float((fable["beans"] - self.prev_fable["beans"]).mean())
            fd_anc = float((fable["beans"] - self.anchor_fable["beans"]).mean())
            fable_summary = {
                "n_games": fable["n_games"],
                "wr": round(fable["wr"] * 100.0, 2),
                "bean_ev": round(fable["bean_ev"], 3),
                "bean_se": round(fable["bean_se"], 3),
                "delta_prev": round(fd_prev, 3),
                "delta_anchor": round(fd_anc, 3),
            }
            fable_ok = (
                fd_prev >= -self.thresholds.max_fable_2v2_drop_vs_prev
                and fd_anc >= -self.thresholds.max_fable_2v2_drop_vs_anchor
            )

        # Gate 1 (Dual-Channel Progress) + Gates 2..5 (Strict Anti-Regression)
        th = self.thresholds
        het_p_gt_zero = _norm_cdf_p_gt_zero(het_delta_prev, het_se_prev)

        # Gate 2: Opening-strength 4-bucket protection (no strong-hand drop, weak non-negative)
        strong_prev_vals = [
            bucket_deltas[b]["delta_prev"] for b in ("5.0-7.0", ">=7.0") if b in bucket_deltas
        ]
        strong_anc_vals = [
            bucket_deltas[b]["delta_anchor"] for b in ("5.0-7.0", ">=7.0") if b in bucket_deltas
        ]
        weak_prev_vals = [
            bucket_deltas[b]["delta_prev"] for b in ("<3.0", "3.0-5.0") if b in bucket_deltas
        ]
        min_strong_prev = min(strong_prev_vals) if strong_prev_vals else 0.0
        min_strong_anc = min(strong_anc_vals) if strong_anc_vals else 0.0
        mean_weak_prev = float(np.mean(weak_prev_vals)) if weak_prev_vals else 0.0
        g2 = (
            min_strong_prev >= -th.max_strong_bucket_drop
            and min_strong_anc >= -th.max_anchor_strong_drop
            and mean_weak_prev >= th.min_weak_bucket_mean_delta
        )

        # Gate 3: Heterogeneous partner 1v3 + FableDan 2v2 floor
        g3 = (
            het_delta_prev >= th.min_het_delta_ev
            and all(v["delta_prev"] >= -th.max_single_arch_drop for v in arch_deltas.values())
            and fable_ok
        )

        # Gate 4: Blind-47 NLL drift vs frozen anchor + in-game early bomb spike vs frozen anchor
        nll_ok = (
            not self.blind_turns
            or st["blind_47"]["mc_nll"]
            <= self.anchor_static["blind_47"]["mc_nll"] + th.max_blind_nll_drift_vs_anchor
        )
        eb_ok = (
            het["telem"]["eb_rate"]
            <= self.anchor_het["telem"]["eb_rate"] + th.max_early_bomb_spike_pct
        )
        g4 = bool(nll_ok and eb_ok)

        # Gate 5: Monotonic Canary-9 zero-regression
        cur_passing = {
            cid for cid, info in st["canary"]["details"].items() if info["passed"]
        }
        regressed = sorted(self.protected_canary_passing - cur_passing)
        gained = sorted(cur_passing - self.protected_canary_passing)
        g5 = len(regressed) == 0

        gates = compute_dual_channel_gates(
            h2h_bean_ev=float(h2h_prev["bean_ev"]),
            h2h_p_gt_zero=float(h2h_prev["p_gt_zero"]),
            het_delta_prev=het_delta_prev,
            het_p_gt_zero=het_p_gt_zero,
            g2_buckets=bool(g2),
            g3_het_partner=bool(g3),
            g4_tactics=bool(g4),
            g5_canary_zero_reg=bool(g5),
            thresholds=th,
        )

        # Composite Pareto ranking score among ALL_PASS candidates
        fable_bonus = 0.25 * (fable_summary["delta_prev"] if fable_summary is not None else 0.0)
        pareto_score = (
            h2h_prev["bean_ev"]
            + het_delta_prev
            + fable_bonus
            + 0.15 * len(gained)
            - 0.50 * len(regressed)
        )

        report: dict[str, Any] = {
            "name": name,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "h2h_vs_prev": h2h_prev,
            "h2h_vs_anchor": h2h_anchor,
            "het_overall": {
                "n": het["n"],
                "wr": round(het["wr"] * 100.0, 2),
                "bean_ev": round(het["bean_ev"], 3),
                "delta_prev": round(het_delta_prev, 3),
                "delta_prev_se": round(het_se_prev, 3),
                "p_gt_zero_prev": round(het_p_gt_zero * 100.0, 1),
                "delta_anchor": round(het_delta_anc, 3),
            },
            "het_by_arch": arch_deltas,
            "het_by_bucket": bucket_deltas,
            "fable_2v2": fable_summary,
            "in_game_telem": het["telem"],
            "blind_47": st["blind_47"],
            "canary": {
                "passed": st["canary"]["passed"],
                "total": st["canary"]["total"],
                "regressed": regressed,
                "gained": gained,
            },
            "gates": gates,
            "pareto_score": round(float(pareto_score), 4),
            "thresholds": asdict(th),
        }
        if keep_raw_cache:
            report["_raw_static"] = st
            report["_raw_het"] = het
            report["_raw_fable"] = fable
        return report

    def baseline_summary(self) -> dict[str, Any]:
        """JSON-serializable summary of the frozen anchor baseline across all 5 gates."""
        return {
            "het_overall": {
                "n": self.anchor_het["n"],
                "wr": round(self.anchor_het["wr"] * 100.0, 2),
                "bean_ev": round(self.anchor_het["bean_ev"], 3),
            },
            "het_by_arch": {
                k: {"wr": round(v["wr"] * 100.0, 2), "bean_ev": round(v["bean_ev"], 3)}
                for k, v in self.anchor_het["by_arch"].items()
            },
            "het_by_bucket": {
                k: {"n": v["n"], "wr": round(v["wr"] * 100.0, 2), "bean_ev": round(v["bean_ev"], 3)}
                for k, v in self.anchor_het["by_bucket"].items()
            },
            "fable_2v2": (
                {
                    "n_games": self.anchor_fable["n_games"],
                    "wr": round(self.anchor_fable["wr"] * 100.0, 2),
                    "bean_ev": round(self.anchor_fable["bean_ev"], 3),
                }
                if self.anchor_fable is not None
                else None
            ),
            "in_game_telem": self.anchor_het["telem"],
            "blind_47": self.anchor_static["blind_47"],
            "canary": {
                "passed": self.anchor_static["canary"]["passed"],
                "total": self.anchor_static["canary"]["total"],
                "passing_ids": sorted(self.anchor_canary_passing),
            },
        }


def strip_raw_caches(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean JSON-serializable copy of an evaluation report without numpy arrays."""
    return {k: v for k, v in report.items() if not k.startswith("_raw_")}


__all__ = [
    "ParetoGateEvaluator",
    "ParetoGateThresholds",
    "STRENGTH_BUCKETS",
    "bean_ev_from_finish_order",
    "compute_dual_channel_gates",
    "make_deals",
    "opening_strength_bucket",
    "opening_strength_from_h54",
    "run_batched_policy_tables",
    "strip_raw_caches",
]
