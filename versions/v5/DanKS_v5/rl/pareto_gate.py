"""Upgraded 7-Gate Anti-Regression Pareto Evaluator for DanKS v5.0 (`danks_v5_schema_v3`).

100% pure zero-search neural evaluation: ZERO NewRet, ZERO inference-time search,
ZERO heuristic action pruning, ZERO modifications to v4/v3/guance.

Enforces ALL 7 simultaneous gates against BOTH the moving R-NaD previous champion
(`prev_champ`) and the frozen original anchor (`anchor_model`):
  - **G1 (Dual-Channel Progress vs `prev_champ`)**: mirrored H2H BeanEV OR significant
    Het 1v3 BeanEV progress (with non-regressing H2H & Het archetypes), identical in
    structure to the proven v4.6-r2 dual-channel progress gate.
  - **G2 (Direct `v4.6-r2 iter03` Benchmark Tracking)**: logs exact zero-copy mirrored
    H2H WR & BeanEV vs `v4.6-r2 iter03` (`V46ZeroCopyPolicyAdapter`) with non-regression
    floor whenever `v46_champ_net` is supplied.
  - **G3 (4-Bucket Opening Strength Anti-Regression Floor)**: `<3.0`, `3.0-5.0`,
    `5.0-7.0`, `>=7.0` — NO bucket allowed to regress below its floor.
  - **G4 (`FableDan` 2v2 Floor)**: `>= 0.72` WR plus paired non-regression when enabled.
  - **G5 (Locked `Blind-47` Style & `>64`-Step Guardrail)**: `mc_nll`, `gt64_nll`, and
    `early_bomb` anti-collapse guardrails.
  - **G6 (`BeliefHead` Calibration Floor)**: conserved `3x16` `belief_kl` & 15-dim
    tactical threat `belief_auc15` must not regress.
  - **G7 (4-Problem Tactical Telemetry Watch)**: tracks & guards free-lead Straight rate
    when legal, urgent `<=5` opp bomb-available PASS rate, partner-low heavy dump rate,
    and early bomb rate on evaluated games & Blind-47 turns.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn

_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guandan.engine.moves import Moves  # noqa: E402

from DanKS_v4.data.canary_9_cases import check_canary_action, load_canary_9_fixture  # noqa: E402
from DanKS_v4.data.loader import iter_canonical_games  # noqa: E402

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.canonical import (  # noqa: E402
    deduplicate_legal_actions,
    infer_action_rank,
    match_human_action_to_canonical,
)
from DanKS_v5.core.features import (  # noqa: E402
    encode_actions_vectorized,
    encode_belief_targets,
    encode_public_state,
)
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_COL_CARD_COUNT,
    ACTION_DIM,
    ACTION_OFFSET_KIND_OH,
    BELIEF_THREAT_NAMES,
    BOMB_KIND_INDICES,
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
from DanKS_v5.model.amp_utils import resolve_amp_config  # noqa: E402
from DanKS_v5.model.fabledan_gpu import BatchedTorchFableModel  # noqa: E402
from DanKS_v5.model.network import compute_belief_loss  # noqa: E402
from DanKS_v5.training.bc_dataset import _rank_to_engine, resolve_kept_seats  # noqa: E402
from DanKS_v5.training.supervised_trainer import (  # noqa: E402
    compute_ece_15bin,
    compute_roc_auc_exact,
)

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
class ParetoGateThresholdsV5:
    """Hard anti-regression thresholds enforced on every Stage 2B promotion decision."""

    # G1: Dual-Channel Progress vs prev_champ (proven v4.6-r2 dual-channel gate)
    min_h2h_bean_ev: float = 0.03
    min_h2h_p_gt_zero: float = 0.85
    min_h2h_nonreg_bean_ev: float = -0.02
    min_het_promote_delta_ev: float = 0.05
    min_het_promote_p_gt_zero: float = 0.90
    min_het_delta_ev: float = -0.01
    max_single_arch_drop: float = 0.12
    # Optional G1 Channel C (Dual-Axis Simultaneous Progress: both H2H & Het positive)
    min_dual_h2h_ev: float | None = None
    min_dual_het_ev: float | None = None
    min_dual_h2h_p: float = 0.70
    min_dual_het_p: float = 0.70

    # G2: Direct v4.6-r2 iter03 Benchmark Tracking (non-regression floor when supplied)
    max_v46_drop_vs_prev: float = 0.10
    max_v46_drop_vs_anchor: float = 0.12
    min_v46_wr: float = 0.0

    # G3: 4-Bucket Opening Strength Anti-Regression Floor (<3.0, 3.0-5.0, 5.0-7.0, >=7.0)
    max_strong_bucket_drop: float = 0.10
    max_anchor_strong_drop: float = 0.12
    max_weak_bucket_drop: float = 0.12
    max_anchor_weak_drop: float = 0.15
    min_weak_bucket_mean_delta: float = -0.02

    # G4: FableDan 2v2 Floor (>= 0.72 WR + paired non-regression when enabled)
    min_fable_2v2_wr: float = 0.72
    max_fable_2v2_drop_vs_prev: float = 0.10
    max_fable_2v2_drop_vs_anchor: float = 0.12

    # G5: Locked Blind-47 Style & >64-Step Guardrail
    max_blind_nll_drift_vs_anchor: float = 0.08
    max_gt64_nll_drift_vs_anchor: float = 0.10
    max_early_bomb_spike_pct: float = 0.80
    enforce_canary_zero_reg: bool = False

    # G6: BeliefHead Calibration Floor (belief_kl & belief_auc15 must not regress)
    max_belief_kl_drift_vs_anchor: float = 0.03
    max_belief_kl_drift_vs_prev: float = 0.02
    max_belief_auc15_drop_vs_anchor: float = 0.015
    max_belief_auc15_drop_vs_prev: float = 0.010

    # G7: 4-Problem Tactical Telemetry Watch (percentage-point anti-collapse caps)
    max_fl_straight_drop_pct: float = 10.0
    max_urgent_opp_le5_pass_spike_pct: float = 10.0
    max_partner_low_heavy_spike_pct: float = 10.0
    max_tactical_early_bomb_spike_pct: float = 0.80
    max_abs_early_bomb_pct: float | None = None
    g7_min_samples: int = 10


def compute_seven_gates(
    *,
    h2h_bean_ev: float,
    h2h_p_gt_zero: float,
    het_delta_prev: float,
    het_p_gt_zero: float,
    g1_het_nonreg: bool,
    g2_v46_bench: bool,
    g3_buckets: bool,
    g4_fable_floor: bool,
    g5_blind_style: bool,
    g6_belief_calib: bool,
    g7_tactical_watch: bool,
    thresholds: ParetoGateThresholdsV5,
) -> dict[str, bool]:
    """Evaluate all 7 DanKS v5.0 Stage 2B gates (G1..G7 + ALL_PASS)."""
    g1_h2h = (
        float(h2h_bean_ev) >= float(thresholds.min_h2h_bean_ev)
        and float(h2h_p_gt_zero) >= float(thresholds.min_h2h_p_gt_zero)
    )
    g1_het = (
        float(het_delta_prev) >= float(thresholds.min_het_promote_delta_ev)
        and float(het_p_gt_zero) >= float(thresholds.min_het_promote_p_gt_zero)
        and float(h2h_bean_ev) >= float(thresholds.min_h2h_nonreg_bean_ev)
    )
    g1_dual_both = (
        thresholds.min_dual_h2h_ev is not None
        and thresholds.min_dual_het_ev is not None
        and float(h2h_bean_ev) >= float(thresholds.min_dual_h2h_ev)
        and float(h2h_p_gt_zero) >= float(thresholds.min_dual_h2h_p)
        and float(het_delta_prev) >= float(thresholds.min_dual_het_ev)
        and float(het_p_gt_zero) >= float(thresholds.min_dual_het_p)
    )
    g1_dual_win = bool(g1_h2h or g1_het or g1_dual_both)
    g1_dual_progress = bool(g1_dual_win and g1_het_nonreg)
    all_pass = bool(
        g1_dual_progress
        and g2_v46_bench
        and g3_buckets
        and g4_fable_floor
        and g5_blind_style
        and g6_belief_calib
        and g7_tactical_watch
    )
    return {
        "G1_H2H": bool(g1_h2h),
        "G1_HetWin": bool(g1_het),
        "G1_DualBoth": bool(g1_dual_both),
        "G1_DualWin": bool(g1_dual_win),
        "G1_HetNonReg": bool(g1_het_nonreg),
        "G1_DualProgress": bool(g1_dual_progress),
        "G2_V46Bench": bool(g2_v46_bench),
        "G3_Buckets": bool(g3_buckets),
        "G4_FableFloor": bool(g4_fable_floor),
        "G5_BlindStyle": bool(g5_blind_style),
        "G6_BeliefCalib": bool(g6_belief_calib),
        "G7_TacticalWatch": bool(g7_tactical_watch),
        "ALL_PASS": all_pass,
    }


def opening_strength_from_h54(hand_54: np.ndarray, level_idx: int) -> float:
    """Deterministic Formula-A opening-hand strength on a 54-card count vector."""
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


def verify_table_108_conservation(table: Any) -> bool:
    """Verify exact 108-card double-deck conservation on a ``FastTable`` instance."""
    h54 = np.asarray(table.hands_54(), dtype=np.int32)
    played = np.asarray(table.played_by_seat(), dtype=np.int32)
    if h54.shape != (4, CARD_DIM) or played.shape != (4, CARD_DIM):
        return False
    if int(h54.min()) < 0 or int(played.min()) < 0:
        return False
    total_per_card = h54.sum(axis=0) + played.sum(axis=0)
    if not bool(np.all(total_per_card == 2)):
        return False
    per_seat_total = h54.sum(axis=1) + played.sum(axis=1)
    if not bool(np.all(per_seat_total == 27)):
        return False
    pub = tuple(int(x) for x in table.public_counts)
    return pub == tuple(int(x) for x in h54.sum(axis=1).tolist())


def make_deals_v5(seed_start: int, n_deals: int) -> list[dict[str, Any]]:
    """Pre-generate deterministic Guandan deals using C++20 ``danks_v5`` ``FastTable``."""
    cpp = native_bridge.require_native_module()
    FastTable = cpp.FastTable
    deals: list[dict[str, Any]] = []
    for g in range(int(n_deals)):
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


make_deals = make_deals_v5


def _iter_token_bounded_chunks(
    tables: Sequence[Any],
    idxs: Sequence[int],
    *,
    chunk_size: int,
    max_action_tokens: int,
) -> list[list[int]]:
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_toks = 0
    max_c = max(1, int(chunk_size))
    max_t = max(1, int(max_action_tokens))
    for tid in idxs:
        na = int(tables[tid].num_legal_actions)
        if cur and (len(cur) >= max_c or cur_toks + na > max_t):
            chunks.append(cur)
            cur = []
            cur_toks = 0
        cur.append(tid)
        cur_toks += na
    if cur:
        chunks.append(cur)
    return chunks


def _record_turn_telemetry_v5(
    table: Any,
    act_mat_turn: np.ndarray,
    chosen_idx: int,
    telemetry: Counter[str],
) -> None:
    """Accumulate standard + G7 4-Problem Tactical Watch telemetry for one decision turn."""
    all_k = np.argmax(
        act_mat_turn[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11], axis=1
    )
    k_idx = int(all_k[chosen_idx])
    is_fl = bool(table.is_free_lead)
    seat = int(table.current_seat)
    pub = table.public_counts
    my_rem = int(pub[seat])
    next_rem = int(pub[(seat + 1) % 4])
    partner_rem = int(pub[(seat + 2) % 4])
    prev_rem = int(pub[(seat + 3) % 4])
    gpos = int(table.trick_greater_pos)
    lp_rel = -1 if (is_fl or gpos < 0) else (gpos - seat) % 4

    has_bomb = bool(
        np.any(
            (all_k == KIND_BOMB_IDX)
            | (all_k == KIND_STRAIGHT_FLUSH_IDX)
            | (all_k == KIND_FOUR_KINGS_IDX)
        )
    )
    has_str = bool(np.any(all_k == KIND_STRAIGHT_IDX))
    chosen_cards = int(round(float(act_mat_turn[chosen_idx, ACTION_COL_CARD_COUNT]) * 8.0))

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

        # G7 Problem 1: Free-lead Straight rate when legal
        if has_str:
            telemetry["fl_has_str_opp"] += 1
            if k_idx == KIND_STRAIGHT_IDX:
                telemetry["fl_str_when_legal"] += 1

        # G7 Problem 3: Partner-low heavy dump rate
        if 1 <= partner_rem <= 3 and my_rem >= 5:
            telemetry["partner_low_fl_opp"] += 1
            if chosen_cards >= 5:
                telemetry["partner_low_heavy_dump"] += 1
    else:
        telemetry["fol"] += 1
        if k_idx == KIND_PASS_IDX:
            telemetry["fol_pass"] += 1

        # G7 Problem 2: Urgent <=5 controlling opponent with bomb available PASS rate
        if lp_rel in (1, 3) and has_bomb:
            ctrl_opp_rem = next_rem if lp_rel == 1 else prev_rem
            if 1 <= ctrl_opp_rem <= 5:
                telemetry["urgent_opp_le5_bomb_opp"] += 1
                if k_idx == KIND_PASS_IDX:
                    telemetry["urgent_opp_le5_bomb_pass"] += 1
                elif k_idx in BOMB_KIND_INDICES:
                    telemetry["urgent_opp_le5_bomb_intercept"] += 1

    if k_idx in BOMB_KIND_INDICES:
        telemetry["bombs"] += 1
        if my_rem >= 18:
            telemetry["early_bomb"] += 1
        elif my_rem >= 10:
            telemetry["mid_bomb"] += 1
        else:
            telemetry["late_bomb"] += 1

    # G7 Problem 4: Early bomb rate when bomb legal with >=18 cards
    if has_bomb:
        if my_rem >= 18:
            telemetry["eb_opp"] += 1
        elif my_rem >= 10:
            telemetry["mb_opp"] += 1
        else:
            telemetry["lb_opp"] += 1


def _summarize_telemetry_v5(telemetry: Counter[str]) -> dict[str, Any]:
    eb_rate = round(telemetry["early_bomb"] / max(1, telemetry["eb_opp"]) * 100.0, 2)
    fl_str_wl = round(
        telemetry["fl_str_when_legal"] / max(1, telemetry["fl_has_str_opp"]) * 100.0, 2
    )
    urg_pass = round(
        telemetry["urgent_opp_le5_bomb_pass"]
        / max(1, telemetry["urgent_opp_le5_bomb_opp"])
        * 100.0,
        2,
    )
    urg_int = round(
        telemetry["urgent_opp_le5_bomb_intercept"]
        / max(1, telemetry["urgent_opp_le5_bomb_opp"])
        * 100.0,
        2,
    )
    part_heavy = round(
        telemetry["partner_low_heavy_dump"]
        / max(1, telemetry["partner_low_fl_opp"])
        * 100.0,
        2,
    )
    return {
        "turns": int(telemetry["turns"]),
        "bomb_all": round(telemetry["bombs"] / max(1, telemetry["turns"]) * 100.0, 2),
        "eb_rate": eb_rate,
        "mb_rate": round(telemetry["mid_bomb"] / max(1, telemetry["mb_opp"]) * 100.0, 2),
        "lb_rate": round(telemetry["late_bomb"] / max(1, telemetry["lb_opp"]) * 100.0, 2),
        "fl_straight": round(telemetry["fl_straight"] / max(1, telemetry["fl"]) * 100.0, 2),
        "fl_single": round(telemetry["fl_single"] / max(1, telemetry["fl"]) * 100.0, 2),
        "fl_pair": round(telemetry["fl_pair"] / max(1, telemetry["fl"]) * 100.0, 2),
        "fl_full": round(telemetry["fl_full"] / max(1, telemetry["fl"]) * 100.0, 2),
        "fol_pass": round(telemetry["fol_pass"] / max(1, telemetry["fol"]) * 100.0, 2),
        # G7 4-Problem Tactical Telemetry Watch
        "fl_straight_when_legal_pct": fl_str_wl,
        "fl_has_str_opp": int(telemetry["fl_has_str_opp"]),
        "urgent_opp_le5_bomb_pass_pct": urg_pass,
        "urgent_opp_le5_bomb_intercept_pct": urg_int,
        "urgent_opp_le5_bomb_opp": int(telemetry["urgent_opp_le5_bomb_opp"]),
        "partner_low_heavy_dump_pct": part_heavy,
        "partner_low_fl_opp": int(telemetry["partner_low_fl_opp"]),
        "early_bomb_rate_pct": eb_rate,
        "eb_opp": int(telemetry["eb_opp"]),
    }


def _extract_tactical_watch(telem: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "fl_straight_when_legal_pct": float(telem.get("fl_straight_when_legal_pct", 0.0)),
        "fl_has_str_opp": int(telem.get("fl_has_str_opp", 0)),
        "urgent_opp_le5_bomb_pass_pct": float(telem.get("urgent_opp_le5_bomb_pass_pct", 0.0)),
        "urgent_opp_le5_bomb_intercept_pct": float(
            telem.get("urgent_opp_le5_bomb_intercept_pct", 0.0)
        ),
        "urgent_opp_le5_bomb_opp": int(telem.get("urgent_opp_le5_bomb_opp", 0)),
        "partner_low_heavy_dump_pct": float(telem.get("partner_low_heavy_dump_pct", 0.0)),
        "partner_low_fl_opp": int(telem.get("partner_low_fl_opp", 0)),
        "early_bomb_rate_pct": float(telem.get("early_bomb_rate_pct", 0.0)),
        "eb_opp": int(telem.get("eb_opp", 0)),
    }


def run_batched_policy_tables_v5(
    tables: Sequence[Any],
    seat_policies: Sequence[Sequence[str]],
    policy_models: Mapping[str, nn.Module],
    *,
    fable_model: BatchedTorchFableModel | None = None,
    device: torch.device | str = "cuda",
    amp_dtype: str = "auto",
    track_seat_idx: Sequence[int] | None = None,
    telemetry: Counter[str] | None = None,
    chunk_size: int = 256,
    max_action_tokens_per_chunk: int = 16384,
) -> None:
    """Execute batches of C++20 ``FastTable`` games to settlement on GPU/CPU.

    Supports ANY mix of:
      - ``DanKSv5Net`` (Schema v3 native 606 / 128x42 / 144)
      - ``V46ZeroCopyPolicyAdapter`` (zero-copy ``v4.6-r2 iter03`` adapter)
      - ``BatchedTorchFableModel`` (via ``fable_model`` for ``"fabledan"`` seats or
        directly inside ``policy_models``)

    Strictly greedy deterministic argmax for zero-variance CRN rollouts and paired evaluation.
    """
    dev = torch.device(device)
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        dev, use_amp=(dev.type == "cuda"), requested_dtype=amp_dtype
    )
    cpp = native_bridge.require_native_module()

    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    active = [i for i, t in enumerate(tables) if not t.done]

    while active:
        by_model: dict[str, list[int]] = {}
        fable_by_key: dict[str, list[int]] = {}
        next_active: list[int] = []

        for idx in active:
            t = tables[idx]
            while (not t.done) and t.num_legal_actions == 1:
                t.step(0)
            if not t.done:
                m_key = seat_policies[idx][int(t.current_seat)]
                net_obj = policy_models.get(m_key)
                if m_key == "fabledan" or isinstance(net_obj, BatchedTorchFableModel):
                    fable_by_key.setdefault(m_key, []).append(idx)
                else:
                    if net_obj is None:
                        raise KeyError(
                            f"Unknown seat policy key {m_key!r}; available={sorted(policy_models.keys())}"
                        )
                    by_model.setdefault(m_key, []).append(idx)
                next_active.append(idx)

        if not next_active:
            break

        # 1. Batched GPU forward for all DanKSv5Net & V46ZeroCopyPolicyAdapter slots
        for m_key, idxs in by_model.items():
            net = policy_models[m_key]
            for chunk_ids in _iter_token_bounded_chunks(
                tables,
                idxs,
                chunk_size=max_c,
                max_action_tokens=max_action_tokens_per_chunk,
            ):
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
                    out = net.forward_public(  # type: ignore[operator]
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
                        _record_turn_telemetry_v5(t, am_buf[a0:a1], chosen, telemetry)
                    t.step(chosen)

        # 2. Batched GPU forward for native C++20 FableDan seats
        for f_key, fable_ids in fable_by_key.items():
            f_net_raw = policy_models.get(f_key)
            f_net = (
                f_net_raw
                if isinstance(f_net_raw, BatchedTorchFableModel)
                else fable_model
            )
            if f_net is None:
                raise RuntimeError(
                    f"Seat policy {f_key!r} requires a BatchedTorchFableModel, but none was provided"
                )
            fable_chunk = max(1, min(max_c, 128))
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
                    flat_q = f_net.forward_q_values(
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


def _prepare_static_fixtures_v5(
    canary_path: Path | None,
    blind_path: Path | None,
    manifest_path: Path | None,
    *,
    max_blind_games: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Pre-encode Canary-9 and Blind-47 once in Schema v3 (with belief & G7 targets)."""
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
            is_fl = bool(case["is_free_lead"])
            cur_cards = None if is_fl else last_cards
            lp_rel = None if is_fl else case.get("last_player_rel")
            sv, hm = encode_public_state(
                seat,
                lvl,
                hand,
                pub_counts_rel,
                played_rel,
                "PASS" if is_fl else case["current_kind"],
                None if is_fl else case["current_rank"],
                0 if is_fl else int(case["current_size"]),
                cur_cards,
                lp_rel,
                history,
            )
            canon_actions = deduplicate_legal_actions(hand, lvl, case["legal_actions"])
            am = encode_actions_vectorized(
                hand,
                lvl,
                canon_actions,
                pub_counts_rel,
                None if is_fl else case["current_kind"],
                last_player_rel=lp_rel,
            )
            canary_items.append(
                {"case": case, "sv": sv, "hm": hm, "am": am, "canon": canon_actions}
            )

    blind_turns: list[dict[str, Any]] = []
    if blind_path is not None and blind_path.is_file():
        mpath = manifest_path if (manifest_path is not None and manifest_path.is_file()) else None
        games_seen = 0
        for game in iter_canonical_games(blind_path, allow_blind=True, manifest_path=mpath):
            if max_blind_games is not None and games_seen >= int(max_blind_games):
                break
            games_seen += 1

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
                            lp_rel = (
                                None
                                if is_free_lead or last_player_abs is None
                                else (last_player_abs - p) % 4
                            )
                            ff_rel = (
                                -1
                                if first_finisher_abs is None
                                else (first_finisher_abs - p) % 4
                            )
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
                                last_player_rel=lp_rel,
                            )
                            b_dist, b_mask, b_bombs = encode_belief_targets(p, lvl, hands)

                            has_bomb = any(ca.kind in BOMB_KINDS for ca in canon)
                            has_sf = any(ca.kind == "StraightFlush" for ca in canon)
                            has_str = any(ca.kind == "Straight" for ca in canon)
                            ctrl_opp_rem = (
                                pub_counts_rel[1]
                                if lp_rel == 1
                                else (pub_counts_rel[3] if lp_rel == 3 else 0)
                            )
                            is_urg_opp_le5_bomb = (
                                (not is_free_lead)
                                and (lp_rel in (1, 3))
                                and (1 <= ctrl_opp_rem <= 5)
                                and has_bomb
                            )
                            is_part_low_fl = (
                                is_free_lead
                                and (1 <= pub_counts_rel[2] <= 3)
                                and (len(hands[p]) >= 5)
                            )
                            blind_turns.append(
                                {
                                    "hist_len": len(history_events),
                                    "hand_len": len(hands[p]),
                                    "is_free_lead": is_free_lead,
                                    "canon_kinds": [ca.kind for ca in canon],
                                    "canon_card_counts": [len(ca.cards) for ca in canon],
                                    "human_idx": int(target_idx),
                                    "has_bomb": has_bomb,
                                    "has_sf": has_sf,
                                    "has_straight": has_str,
                                    "is_urgent_opp_le5_bomb": is_urg_opp_le5_bomb,
                                    "is_partner_low_fl": is_part_low_fl,
                                    "state_vec": sv,
                                    "hist_mat": hm,
                                    "act_mat": am,
                                    "belief_dist": b_dist,
                                    "belief_mask": b_mask,
                                    "belief_bombs": b_bombs,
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


def _has_belief_head(model: nn.Module) -> bool:
    raw = getattr(model, "_orig_mod", model)
    return (
        getattr(raw, "belief_head", None) is not None
        or getattr(getattr(raw, "v4_model", None), "belief_head", None) is not None
    )


class ParetoGateEvaluatorV5:
    """Reusable 7-Gate Anti-Regression Pareto Evaluator for DanKS v5.0 Stage 2B."""

    def __init__(
        self,
        anchor_model: nn.Module,
        *,
        v46_champ_net: nn.Module | None = None,
        ref_models: Mapping[str, nn.Module] | None = None,
        fable_model: BatchedTorchFableModel | None = None,
        device: torch.device | str = "cuda",
        amp_dtype: str = "auto",
        canary_path: Path | None = None,
        blind_path: Path | None = None,
        manifest_path: Path | None = None,
        max_blind_games: int | None = None,
        n_h2h_pairs: int = 500,
        n_v46_pairs: int = 250,
        n_het_per_arch: int = 250,
        n_fable_pairs: int = 250,
        eval_seed_base: int = 700000,
        thresholds: ParetoGateThresholdsV5 | None = None,
        chunk_size: int = 256,
    ) -> None:
        self.device = torch.device(device)
        self.amp_dtype = amp_dtype
        self.chunk_size = int(chunk_size)
        self.thresholds = thresholds or ParetoGateThresholdsV5()

        self.anchor_model = anchor_model
        self.anchor_model.eval()
        self.v46_champ_net = v46_champ_net
        if self.v46_champ_net is not None:
            self.v46_champ_net.eval()

        self.ref_models: dict[str, nn.Module] = {
            k: m.eval() for k, m in (ref_models or {}).items()
        }
        self.fable_model = fable_model
        if self.fable_model is not None:
            self.fable_model.eval()

        self.het_archetypes: list[tuple[str, list[str]]] = self._build_het_archetypes()

        self.n_h2h_pairs = int(n_h2h_pairs)
        self.n_v46_pairs = int(n_v46_pairs) if self.v46_champ_net is not None else 0
        self.n_het_per_arch = int(n_het_per_arch)
        self.n_fable_pairs = int(n_fable_pairs) if self.fable_model is not None else 0

        # Strictly disjoint evaluation seed slices (training uses >= 900_000)
        self.h2h_deals = make_deals_v5(eval_seed_base, self.n_h2h_pairs)
        self.het_deals = make_deals_v5(
            eval_seed_base + 20000, self.n_het_per_arch * len(self.het_archetypes)
        )
        self.v46_deals = (
            make_deals_v5(eval_seed_base + 35000, self.n_v46_pairs)
            if self.n_v46_pairs > 0
            else []
        )
        self.fable_deals = (
            make_deals_v5(eval_seed_base + 50000, self.n_fable_pairs)
            if self.n_fable_pairs > 0
            else []
        )

        self.canary_items, self.blind_turns = _prepare_static_fixtures_v5(
            canary_path,
            blind_path,
            manifest_path,
            max_blind_games=max_blind_games,
        )

        # Evaluate frozen anchor once as immutable baseline floor
        self.anchor_static = self._eval_static(self.anchor_model)
        self.anchor_het = self._run_het_1v3(self.anchor_model)
        self.anchor_v46 = (
            self._run_paired_h2h(
                self.anchor_model, self.v46_champ_net, deals=self.v46_deals
            )
            if self.v46_champ_net is not None and self.n_v46_pairs > 0
            else None
        )
        self.anchor_fable = (
            self._run_fable_2v2(self.anchor_model) if self.n_fable_pairs > 0 else None
        )
        self.anchor_canary_passing: set[str] = {
            cid
            for cid, info in self.anchor_static["canary"]["details"].items()
            if info["passed"]
        }

        # Moving R-NaD previous champion starts at frozen anchor; advances ONLY on ALL_PASS
        self.prev_champ: nn.Module = self.anchor_model
        self.prev_static = self.anchor_static
        self.prev_het = self.anchor_het
        self.prev_v46 = self.anchor_v46
        self.prev_fable = self.anchor_fable
        self.protected_canary_passing: set[str] = set(self.anchor_canary_passing)

    def _build_het_archetypes(self) -> list[tuple[str, list[str]]]:
        """Build diverse 1v3 heterogeneous room archetypes from available models."""
        avail = set(self.ref_models.keys())
        archetypes: list[tuple[str, list[str]]] = []

        if self.v46_champ_net is not None:
            archetypes.append(
                ("partner_v46", ["seat0", "v46_champ", "v46_champ", "v46_champ"])
            )
        if "v5_hco_winner" in avail:
            opp3 = "v46_champ" if self.v46_champ_net is not None else "v5_hco_winner"
            archetypes.append(
                ("partner_v5_hco_winner", ["seat0", "v5_hco_winner", "v5_hco_winner", opp3])
            )
        if "v5_hco_avg" in avail:
            opp3 = "v5_hco_winner" if "v5_hco_winner" in avail else "anchor"
            archetypes.append(
                ("partner_v5_hco_avg", ["seat0", "anchor", "v5_hco_avg", opp3])
            )
        if "control" in avail:
            opp3 = "aggro" if "aggro" in avail else "control"
            archetypes.append(("partner_control", ["seat0", "anchor", "control", opp3]))
        if "hco_bc" in avail:
            opp3 = "league" if "league" in avail else "anchor"
            archetypes.append(("partner_hcobc", ["seat0", "hco_bc", "hco_bc", opp3]))
        if self.fable_model is not None:
            archetypes.append(
                ("partner_fabledan", ["seat0", "fabledan", "fabledan", "fabledan"])
            )

        if not archetypes:
            archetypes.append(("partner_anchor", ["seat0", "anchor", "anchor", "anchor"]))
        return archetypes

    def promote_champion(
        self, new_champ: nn.Module, eval_cache: Mapping[str, Any] | None = None
    ) -> None:
        """Advance moving R-NaD ``prev_champ`` after a verified ALL_PASS promotion."""
        self.prev_champ = new_champ
        self.prev_champ.eval()
        if eval_cache is not None and "_raw_het" in eval_cache:
            self.prev_static = eval_cache["_raw_static"]
            self.prev_het = eval_cache["_raw_het"]
            self.prev_v46 = eval_cache.get("_raw_v46")
            self.prev_fable = eval_cache.get("_raw_fable")
        else:
            self.prev_static = self._eval_static(self.prev_champ)
            self.prev_het = self._run_het_1v3(self.prev_champ)
            self.prev_v46 = (
                self._run_paired_h2h(
                    self.prev_champ, self.v46_champ_net, deals=self.v46_deals
                )
                if self.v46_champ_net is not None and self.n_v46_pairs > 0
                else None
            )
            self.prev_fable = (
                self._run_fable_2v2(self.prev_champ) if self.n_fable_pairs > 0 else None
            )
        new_passing = {
            cid
            for cid, info in self.prev_static["canary"]["details"].items()
            if info["passed"]
        }
        self.protected_canary_passing |= new_passing

    def _eval_static(self, net: nn.Module) -> dict[str, Any]:
        net.eval()
        amp_enabled, compute_dtype, _ = resolve_amp_config(
            self.device, use_amp=(self.device.type == "cuda"), requested_dtype=self.amp_dtype
        )
        has_belief = _has_belief_head(net)

        # 1. Optional Canary-9
        c_passed = 0
        c_details: dict[str, dict[str, Any]] = {}
        with torch.inference_mode():
            for item in self.canary_items:
                case = item["case"]
                with torch.amp.autocast(
                    device_type=self.device.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    out = net.forward_public(  # type: ignore[operator]
                        torch.from_numpy(item["sv"][None]).to(self.device),
                        torch.from_numpy(item["hm"][None]).to(self.device),
                        torch.from_numpy(item["am"]).to(self.device),
                        torch.tensor(
                            [0, len(item["canon"])], dtype=torch.int64, device=self.device
                        ),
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

        # 2. Locked Blind-47 (G5 style + <=64/>64 slices + G6 BeliefHead + G7 tactical watch)
        blind_stats: dict[str, Any] = {
            "mc_turns": 0,
            "mc_top1": 0.0,
            "mc_top3": 0.0,
            "mc_nll": 0.0,
            "ece_15bin": 0.0,
            "le64_turns": 0,
            "le64_nll": None,
            "le64_top1": None,
            "gt64_turns": 0,
            "gt64_nll": None,
            "gt64_top1": None,
            "early_bomb": 0.0,
            "mid_bomb": 0.0,
            "late_bomb": 0.0,
            "sf_when_legal": 0.0,
            "free_straight": 0.0,
            "follow_pass": 0.0,
        }
        belief_stats: dict[str, Any] = {
            "belief_eval_turns": 0,
            "belief_kl": None,
            "belief_bce": None,
            "belief_auc_6_mean": None,
            "belief_auc_15_mean": None,
        }
        blind_tactical: dict[str, Any] = {
            "fl_straight_when_legal_pct": 0.0,
            "fl_has_str_opp": 0,
            "urgent_opp_le5_bomb_pass_pct": 0.0,
            "urgent_opp_le5_bomb_intercept_pct": 0.0,
            "urgent_opp_le5_bomb_opp": 0,
            "partner_low_heavy_dump_pct": 0.0,
            "partner_low_fl_opp": 0,
            "early_bomb_rate_pct": 0.0,
            "eb_opp": 0,
        }

        if self.blind_turns:
            preds: list[dict[str, Any]] = []
            confs: list[float] = []
            corrs: list[float] = []

            belief_eval_turns = 0
            belief_kl_weighted_sum = 0.0
            belief_active_sum = 0.0
            belief_bce_sum = 0.0
            b_pred_list: list[np.ndarray] = []
            b_true_list: list[np.ndarray] = []

            static_batch = 32
            with torch.inference_mode():
                for start in range(0, len(self.blind_turns), static_batch):
                    chunk = self.blind_turns[start : start + static_batch]
                    s_b = torch.from_numpy(
                        np.stack([t["state_vec"] for t in chunk])
                    ).to(self.device)
                    h_b = torch.from_numpy(
                        np.stack([t["hist_mat"] for t in chunk])
                    ).to(self.device)
                    a_b = torch.from_numpy(
                        np.concatenate([t["act_mat"] for t in chunk], axis=0)
                    ).to(self.device)
                    offs = [0]
                    for t in chunk:
                        offs.append(offs[-1] + len(t["canon_kinds"]))
                    with torch.amp.autocast(
                        device_type=self.device.type,
                        dtype=compute_dtype,
                        enabled=amp_enabled,
                    ):
                        out = net.forward_public(  # type: ignore[operator]
                            s_b,
                            h_b,
                            a_b,
                            torch.tensor(offs, dtype=torch.int64, device=self.device),
                            return_belief=has_belief,
                            detach_v_pub=True,
                        )
                    lg_all = out.flat_logits.float().cpu().numpy()

                    if (
                        has_belief
                        and out.belief_dist_logits is not None
                        and out.belief_bomb_logits is not None
                    ):
                        bd_t = torch.from_numpy(
                            np.stack([t["belief_dist"] for t in chunk])
                        ).to(self.device)
                        bm_t = torch.from_numpy(
                            np.stack([t["belief_mask"] for t in chunk])
                        ).to(self.device)
                        bb_full = np.stack([t["belief_bombs"] for t in chunk])
                        k_out = int(out.belief_bomb_logits.shape[1])
                        bb_slice = np.ascontiguousarray(bb_full[:, :k_out], dtype=np.float32)
                        bb_t = torch.from_numpy(bb_slice).to(self.device)
                        _, b_m = compute_belief_loss(
                            out.belief_dist_logits,
                            out.belief_bomb_logits,
                            bd_t,
                            bm_t,
                            bb_t,
                        )
                        active_m = float(bm_t.sum().item())
                        n_c = len(chunk)
                        belief_eval_turns += n_c
                        belief_kl_weighted_sum += float(b_m["kl_loss"].item()) * active_m
                        belief_active_sum += active_m
                        belief_bce_sum += float(b_m["bce_loss"].item()) * n_c
                        b_pred_list.append(
                            torch.sigmoid(out.belief_bomb_logits.float()).cpu().numpy()
                        )
                        b_true_list.append(bb_slice)

                    for bi, t in enumerate(chunk):
                        lg = lg_all[offs[bi] : offs[bi + 1]]
                        lg64 = lg.astype(np.float64)
                        shifted = lg64 - float(lg64.max())
                        log_pr = shifted - math.log(float(np.exp(shifted).sum()))
                        pr = np.exp(log_pr)
                        ci = int(np.argmax(lg64))
                        hi = int(t["human_idx"])
                        hit = ci == hi
                        k_top = min(3, len(lg64))
                        top_k = np.argpartition(lg64, -k_top)[-k_top:]
                        hit_top3 = hi in top_k
                        preds.append(
                            {
                                "kind": t["canon_kinds"][ci],
                                "card_count": int(t["canon_card_counts"][ci]),
                                "hit": hit,
                                "hit_top3": bool(hit_top3),
                                "nll": float(-log_pr[hi]),
                                "hist_len": int(t["hist_len"]),
                            }
                        )
                        confs.append(float(pr[ci]))
                        corrs.append(1.0 if hit else 0.0)

            idx_eb = [i for i, t in enumerate(self.blind_turns) if t["has_bomb"] and t["hand_len"] >= 18]
            idx_mb = [
                i
                for i, t in enumerate(self.blind_turns)
                if t["has_bomb"] and 10 <= t["hand_len"] <= 17
            ]
            idx_lb = [i for i, t in enumerate(self.blind_turns) if t["has_bomb"] and t["hand_len"] <= 9]
            idx_hsf = [i for i, t in enumerate(self.blind_turns) if t["has_sf"]]
            idx_fl = [i for i, t in enumerate(self.blind_turns) if t["is_free_lead"]]
            idx_fol = [i for i, t in enumerate(self.blind_turns) if not t["is_free_lead"]]
            idx_le64 = [i for i, p in enumerate(preds) if p["hist_len"] <= 64]
            idx_gt64 = [i for i, p in enumerate(preds) if p["hist_len"] > 64]

            idx_fl_str = [
                i
                for i, t in enumerate(self.blind_turns)
                if t["is_free_lead"] and t["has_straight"]
            ]
            idx_urg = [
                i for i, t in enumerate(self.blind_turns) if t["is_urgent_opp_le5_bomb"]
            ]
            idx_plow = [
                i for i, t in enumerate(self.blind_turns) if t["is_partner_low_fl"]
            ]

            eb_pct = round(
                sum(preds[i]["kind"] in BOMB_KINDS for i in idx_eb) / max(1, len(idx_eb)) * 100.0,
                2,
            )
            blind_stats = {
                "mc_turns": len(preds),
                "mc_top1": round(sum(p["hit"] for p in preds) / max(1, len(preds)) * 100.0, 2),
                "mc_top3": round(sum(p["hit_top3"] for p in preds) / max(1, len(preds)) * 100.0, 2),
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
                "le64_turns": len(idx_le64),
                "le64_nll": (
                    round(float(np.mean([preds[i]["nll"] for i in idx_le64])), 4)
                    if idx_le64
                    else None
                ),
                "le64_top1": (
                    round(sum(preds[i]["hit"] for i in idx_le64) / len(idx_le64) * 100.0, 2)
                    if idx_le64
                    else None
                ),
                "gt64_turns": len(idx_gt64),
                "gt64_nll": (
                    round(float(np.mean([preds[i]["nll"] for i in idx_gt64])), 4)
                    if idx_gt64
                    else None
                ),
                "gt64_top1": (
                    round(sum(preds[i]["hit"] for i in idx_gt64) / len(idx_gt64) * 100.0, 2)
                    if idx_gt64
                    else None
                ),
                "early_bomb": eb_pct,
                "mid_bomb": round(
                    sum(preds[i]["kind"] in BOMB_KINDS for i in idx_mb) / max(1, len(idx_mb)) * 100.0,
                    2,
                ),
                "late_bomb": round(
                    sum(preds[i]["kind"] in BOMB_KINDS for i in idx_lb) / max(1, len(idx_lb)) * 100.0,
                    2,
                ),
                "sf_when_legal": round(
                    sum(preds[i]["kind"] == "StraightFlush" for i in idx_hsf)
                    / max(1, len(idx_hsf))
                    * 100.0,
                    2,
                ),
                "free_straight": round(
                    sum(preds[i]["kind"] == "Straight" for i in idx_fl)
                    / max(1, len(idx_fl))
                    * 100.0,
                    2,
                ),
                "follow_pass": round(
                    sum(preds[i]["kind"] == "PASS" for i in idx_fol)
                    / max(1, len(idx_fol))
                    * 100.0,
                    2,
                ),
            }

            blind_tactical = {
                "fl_straight_when_legal_pct": round(
                    sum(preds[i]["kind"] == "Straight" for i in idx_fl_str)
                    / max(1, len(idx_fl_str))
                    * 100.0,
                    2,
                ),
                "fl_has_str_opp": len(idx_fl_str),
                "urgent_opp_le5_bomb_pass_pct": round(
                    sum(preds[i]["kind"] == "PASS" for i in idx_urg)
                    / max(1, len(idx_urg))
                    * 100.0,
                    2,
                ),
                "urgent_opp_le5_bomb_intercept_pct": round(
                    sum(preds[i]["kind"] in BOMB_KINDS for i in idx_urg)
                    / max(1, len(idx_urg))
                    * 100.0,
                    2,
                ),
                "urgent_opp_le5_bomb_opp": len(idx_urg),
                "partner_low_heavy_dump_pct": round(
                    sum(preds[i]["card_count"] >= 5 for i in idx_plow)
                    / max(1, len(idx_plow))
                    * 100.0,
                    2,
                ),
                "partner_low_fl_opp": len(idx_plow),
                "early_bomb_rate_pct": eb_pct,
                "eb_opp": len(idx_eb),
            }

            if belief_eval_turns > 0 and b_pred_list:
                bp = np.concatenate(b_pred_list, axis=0)
                bt = np.concatenate(b_true_list, axis=0)
                k_dim = int(bp.shape[1])
                vals_all: list[float] = []
                vals_6: list[float] = []
                for j in range(k_dim):
                    a = compute_roc_auc_exact(bt[:, j], bp[:, j])
                    if a is not None and math.isfinite(a):
                        vals_all.append(a)
                        if j < 6:
                            vals_6.append(a)
                belief_stats = {
                    "belief_eval_turns": int(belief_eval_turns),
                    "belief_kl": round(
                        float(belief_kl_weighted_sum / max(1.0, belief_active_sum)), 5
                    ),
                    "belief_bce": round(
                        float(belief_bce_sum / max(1, belief_eval_turns)), 5
                    ),
                    "belief_auc_6_mean": (
                        round(float(np.mean(vals_6)), 5) if vals_6 else None
                    ),
                    "belief_auc_15_mean": (
                        round(float(np.mean(vals_all)), 5) if vals_all else None
                    ),
                }

        return {
            "canary": {"passed": c_passed, "total": len(self.canary_items), "details": c_details},
            "blind_47": blind_stats,
            "belief_calib": belief_stats,
            "blind_tactical_watch": blind_tactical,
        }

    def _run_het_1v3(self, seat0_net: nn.Module) -> dict[str, Any]:
        cpp = native_bridge.require_native_module()
        FastTable = cpp.FastTable
        policy_models: dict[str, nn.Module] = {"seat0": seat0_net, "anchor": self.anchor_model}
        if self.v46_champ_net is not None:
            policy_models["v46_champ"] = self.v46_champ_net
        policy_models.update(self.ref_models)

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
        run_batched_policy_tables_v5(
            tables,
            seat_policies,
            policy_models,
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
            "telem": _summarize_telemetry_v5(telem),
        }

    def _run_paired_h2h(
        self,
        cand_net: nn.Module,
        opp_net: nn.Module,
        *,
        deals: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        cpp = native_bridge.require_native_module()
        FastTable = cpp.FastTable
        policy_models: dict[str, nn.Module] = {"cand": cand_net, "opp": opp_net}
        use_deals = self.h2h_deals if deals is None else deals

        tables: list[Any] = []
        seat_policies: list[list[str]] = []
        cand_team: list[int] = []
        for d in use_deals:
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

        run_batched_policy_tables_v5(
            tables,
            seat_policies,
            policy_models,
            device=self.device,
            amp_dtype=self.amp_dtype,
            chunk_size=self.chunk_size,
        )

        beans = np.asarray(
            [
                bean_ev_from_finish_order(list(t.finish_order), cand_team[i])
                for i, t in enumerate(tables)
            ],
            dtype=np.float64,
        )
        wins = (beans > 0.0).astype(np.float64)
        pair_beans = 0.5 * (beans[0::2] + beans[1::2])
        pair_wins = 0.5 * (wins[0::2] + wins[1::2])
        mean_b = float(pair_beans.mean())
        se_b = (
            float(pair_beans.std(ddof=1) / math.sqrt(len(pair_beans)))
            if len(pair_beans) > 1
            else 0.0
        )
        mean_w = float(pair_wins.mean())
        se_w = (
            float(pair_wins.std(ddof=1) / math.sqrt(len(pair_wins)))
            if len(pair_wins) > 1
            else 0.0
        )

        return {
            "n_games": len(tables),
            "n_pairs": len(use_deals),
            "wr": round(mean_w, 4),
            "wr_se": round(se_w, 4),
            "bean_ev": round(mean_b, 4),
            "bean_se": round(se_b, 4),
            "p_gt_zero": round(_norm_cdf_p_gt_zero(mean_b, se_b), 4),
            "dw": round(float((beans == 4.0).mean()), 4),
            "dl": round(float((beans == -4.0).mean()), 4),
            "_pair_beans": pair_beans,
        }

    def _run_fable_2v2(self, cand_net: nn.Module) -> dict[str, Any]:
        cpp = native_bridge.require_native_module()
        FastTable = cpp.FastTable
        policy_models: dict[str, nn.Module] = {"cand": cand_net}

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

        run_batched_policy_tables_v5(
            tables,
            seat_policies,
            policy_models,
            fable_model=self.fable_model,
            device=self.device,
            amp_dtype=self.amp_dtype,
            chunk_size=self.chunk_size,
        )

        beans = np.asarray(
            [
                bean_ev_from_finish_order(list(t.finish_order), cand_team[i])
                for i, t in enumerate(tables)
            ],
            dtype=np.float64,
        )
        wins = (beans > 0.0).astype(np.float64)
        pair_beans = 0.5 * (beans[0::2] + beans[1::2])
        mean_b = float(pair_beans.mean())
        se_b = (
            float(pair_beans.std(ddof=1) / math.sqrt(len(pair_beans)))
            if len(pair_beans) > 1
            else 0.0
        )
        return {
            "n_games": len(tables),
            "wr": round(float(wins.mean()), 4),
            "bean_ev": round(mean_b, 4),
            "bean_se": round(se_b, 4),
            "beans": beans,
        }

    @staticmethod
    def _clean_h2h(raw_h2h: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in raw_h2h.items() if not k.startswith("_")}

    def evaluate_candidate(
        self,
        name: str,
        cand_net: nn.Module,
        *,
        eval_vs_anchor: bool = False,
        keep_raw_cache: bool = False,
    ) -> dict[str, Any]:
        """Evaluate ``cand_net`` across all 7 anti-regression gates vs ``prev_champ`` & ``anchor``."""
        t0 = time.perf_counter()
        cand_net.eval()
        th = self.thresholds

        st = self._eval_static(cand_net)
        het = self._run_het_1v3(cand_net)
        raw_h2h_prev = self._run_paired_h2h(cand_net, self.prev_champ, deals=self.h2h_deals)
        raw_h2h_anchor = (
            self._run_paired_h2h(cand_net, self.anchor_model, deals=self.h2h_deals)
            if (eval_vs_anchor and self.prev_champ is not self.anchor_model)
            else raw_h2h_prev
        )
        h2h_prev = self._clean_h2h(raw_h2h_prev)
        h2h_anchor = self._clean_h2h(raw_h2h_anchor)

        raw_v46 = (
            self._run_paired_h2h(cand_net, self.v46_champ_net, deals=self.v46_deals)
            if self.v46_champ_net is not None and self.n_v46_pairs > 0
            else None
        )
        fable = self._run_fable_2v2(cand_net) if self.n_fable_pairs > 0 else None

        # ---- Paired Het-1v3 deltas vs prev_champ AND vs frozen anchor ----
        diff_prev = het["beans"] - self.prev_het["beans"]
        het_delta_prev = float(diff_prev.mean())
        het_se_prev = (
            float(diff_prev.std(ddof=1) / math.sqrt(len(diff_prev)))
            if len(diff_prev) > 1
            else 0.0
        )
        het_p_gt_zero = _norm_cdf_p_gt_zero(het_delta_prev, het_se_prev)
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

        g1_het_nonreg = (
            het_delta_prev >= th.min_het_delta_ev
            and all(v["delta_prev"] >= -th.max_single_arch_drop for v in arch_deltas.values())
        )

        # ---- G2: Direct v4.6-r2 iter03 Benchmark Tracking ----
        v46_summary: dict[str, Any] | None = None
        v46_delta_prev = 0.0
        g2_v46_bench = True
        if raw_v46 is not None and self.prev_v46 is not None and self.anchor_v46 is not None:
            v46_delta_prev = float(
                (raw_v46["_pair_beans"] - self.prev_v46["_pair_beans"]).mean()
            )
            v46_delta_anc = float(
                (raw_v46["_pair_beans"] - self.anchor_v46["_pair_beans"]).mean()
            )
            v46_summary = {
                **self._clean_h2h(raw_v46),
                "delta_prev": round(v46_delta_prev, 4),
                "delta_anchor": round(v46_delta_anc, 4),
            }
            g2_v46_bench = (
                v46_delta_prev >= -th.max_v46_drop_vs_prev
                and v46_delta_anc >= -th.max_v46_drop_vs_anchor
                and float(raw_v46["wr"]) >= th.min_v46_wr
            )

        # ---- G3: 4-Bucket Opening Strength Anti-Regression Floor ----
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

        strong_prev_vals = [
            bucket_deltas[b]["delta_prev"] for b in ("5.0-7.0", ">=7.0") if b in bucket_deltas
        ]
        strong_anc_vals = [
            bucket_deltas[b]["delta_anchor"] for b in ("5.0-7.0", ">=7.0") if b in bucket_deltas
        ]
        weak_prev_vals = [
            bucket_deltas[b]["delta_prev"] for b in ("<3.0", "3.0-5.0") if b in bucket_deltas
        ]
        weak_anc_vals = [
            bucket_deltas[b]["delta_anchor"] for b in ("<3.0", "3.0-5.0") if b in bucket_deltas
        ]
        min_strong_prev = min(strong_prev_vals) if strong_prev_vals else 0.0
        min_strong_anc = min(strong_anc_vals) if strong_anc_vals else 0.0
        min_weak_prev = min(weak_prev_vals) if weak_prev_vals else 0.0
        min_weak_anc = min(weak_anc_vals) if weak_anc_vals else 0.0
        mean_weak_prev = float(np.mean(weak_prev_vals)) if weak_prev_vals else 0.0
        g3_buckets = (
            min_strong_prev >= -th.max_strong_bucket_drop
            and min_strong_anc >= -th.max_anchor_strong_drop
            and min_weak_prev >= -th.max_weak_bucket_drop
            and min_weak_anc >= -th.max_anchor_weak_drop
            and mean_weak_prev >= th.min_weak_bucket_mean_delta
        )

        # ---- G4: FableDan 2v2 Floor (>= 0.72 WR + non-regression when enabled) ----
        fable_summary: dict[str, Any] | None = None
        fable_delta_prev = 0.0
        g4_fable_floor = True
        if fable is not None and self.prev_fable is not None and self.anchor_fable is not None:
            fable_delta_prev = float((fable["beans"] - self.prev_fable["beans"]).mean())
            fd_anc = float((fable["beans"] - self.anchor_fable["beans"]).mean())
            fable_summary = {
                "n_games": fable["n_games"],
                "wr": round(fable["wr"] * 100.0, 2),
                "wr_frac": round(float(fable["wr"]), 4),
                "bean_ev": round(fable["bean_ev"], 3),
                "bean_se": round(fable["bean_se"], 3),
                "delta_prev": round(fable_delta_prev, 3),
                "delta_anchor": round(fd_anc, 3),
            }
            g4_fable_floor = (
                float(fable["wr"]) >= th.min_fable_2v2_wr
                and fable_delta_prev >= -th.max_fable_2v2_drop_vs_prev
                and fd_anc >= -th.max_fable_2v2_drop_vs_anchor
            )

        # ---- G5: Locked Blind-47 Style & >64-Step Guardrail ----
        nll_ok = (
            not self.blind_turns
            or float(st["blind_47"]["mc_nll"])
            <= float(self.anchor_static["blind_47"]["mc_nll"]) + th.max_blind_nll_drift_vs_anchor
        )
        cand_gt64 = st["blind_47"].get("gt64_nll")
        anc_gt64 = self.anchor_static["blind_47"].get("gt64_nll")
        gt64_ok = (
            cand_gt64 is None
            or anc_gt64 is None
            or float(cand_gt64) <= float(anc_gt64) + th.max_gt64_nll_drift_vs_anchor
        )
        abs_eb_ok = (
            th.max_abs_early_bomb_pct is None
            or float(het["telem"]["eb_rate"]) <= float(th.max_abs_early_bomb_pct)
        )
        eb_ok = (
            float(het["telem"]["eb_rate"])
            <= float(self.anchor_het["telem"]["eb_rate"]) + th.max_early_bomb_spike_pct
        ) and abs_eb_ok
        cur_passing = {
            cid for cid, info in st["canary"]["details"].items() if info["passed"]
        }
        regressed = sorted(self.protected_canary_passing - cur_passing)
        gained = sorted(cur_passing - self.protected_canary_passing)
        canary_ok = (not th.enforce_canary_zero_reg) or (len(regressed) == 0)
        g5_blind_style = bool(nll_ok and gt64_ok and eb_ok and canary_ok)

        # ---- G6: BeliefHead Calibration Floor (belief_kl & belief_auc15 must not regress) ----
        cand_b = st["belief_calib"]
        prev_b = self.prev_static["belief_calib"]
        anc_b = self.anchor_static["belief_calib"]

        b_kl_delta_prev: float | None = None
        b_kl_delta_anc: float | None = None
        b_auc15_delta_prev: float | None = None
        b_auc15_delta_anc: float | None = None
        g6_kl_ok = True
        g6_auc_ok = True

        if cand_b["belief_kl"] is not None and anc_b["belief_kl"] is not None:
            b_kl_delta_anc = round(float(cand_b["belief_kl"]) - float(anc_b["belief_kl"]), 5)
            g6_kl_ok = g6_kl_ok and (b_kl_delta_anc <= th.max_belief_kl_drift_vs_anchor)
        if cand_b["belief_kl"] is not None and prev_b["belief_kl"] is not None:
            b_kl_delta_prev = round(float(cand_b["belief_kl"]) - float(prev_b["belief_kl"]), 5)
            g6_kl_ok = g6_kl_ok and (b_kl_delta_prev <= th.max_belief_kl_drift_vs_prev)

        if cand_b["belief_auc_15_mean"] is not None and anc_b["belief_auc_15_mean"] is not None:
            b_auc15_delta_anc = round(
                float(cand_b["belief_auc_15_mean"]) - float(anc_b["belief_auc_15_mean"]), 5
            )
            g6_auc_ok = g6_auc_ok and (b_auc15_delta_anc >= -th.max_belief_auc15_drop_vs_anchor)
        if cand_b["belief_auc_15_mean"] is not None and prev_b["belief_auc_15_mean"] is not None:
            b_auc15_delta_prev = round(
                float(cand_b["belief_auc_15_mean"]) - float(prev_b["belief_auc_15_mean"]), 5
            )
            g6_auc_ok = g6_auc_ok and (b_auc15_delta_prev >= -th.max_belief_auc15_drop_vs_prev)

        g6_belief_calib = bool(g6_kl_ok and g6_auc_ok)
        belief_calib_report = {
            **cand_b,
            "delta_kl_prev": b_kl_delta_prev,
            "delta_kl_anchor": b_kl_delta_anc,
            "delta_auc15_prev": b_auc15_delta_prev,
            "delta_auc15_anchor": b_auc15_delta_anc,
        }

        # ---- G7: 4-Problem Tactical Telemetry Watch ----
        ig_watch = _extract_tactical_watch(het["telem"])
        anc_ig_watch = _extract_tactical_watch(self.anchor_het["telem"])
        bl_watch = dict(st["blind_tactical_watch"])

        min_n = int(th.g7_min_samples)
        g7_fl_str_ok = (
            ig_watch["fl_has_str_opp"] < min_n
            or ig_watch["fl_straight_when_legal_pct"]
            >= anc_ig_watch["fl_straight_when_legal_pct"] - th.max_fl_straight_drop_pct
        )
        g7_urg_pass_ok = (
            ig_watch["urgent_opp_le5_bomb_opp"] < min_n
            or ig_watch["urgent_opp_le5_bomb_pass_pct"]
            <= anc_ig_watch["urgent_opp_le5_bomb_pass_pct"]
            + th.max_urgent_opp_le5_pass_spike_pct
        )
        g7_plow_ok = (
            ig_watch["partner_low_fl_opp"] < min_n
            or ig_watch["partner_low_heavy_dump_pct"]
            <= anc_ig_watch["partner_low_heavy_dump_pct"]
            + th.max_partner_low_heavy_spike_pct
        )
        g7_eb_ok = (
            ig_watch["eb_opp"] < min_n
            or (
                ig_watch["early_bomb_rate_pct"]
                <= anc_ig_watch["early_bomb_rate_pct"] + th.max_tactical_early_bomb_spike_pct
                and abs_eb_ok
            )
        )
        g7_tactical_watch = bool(g7_fl_str_ok and g7_urg_pass_ok and g7_plow_ok and g7_eb_ok)

        gates = compute_seven_gates(
            h2h_bean_ev=float(h2h_prev["bean_ev"]),
            h2h_p_gt_zero=float(h2h_prev["p_gt_zero"]),
            het_delta_prev=het_delta_prev,
            het_p_gt_zero=het_p_gt_zero,
            g1_het_nonreg=bool(g1_het_nonreg),
            g2_v46_bench=bool(g2_v46_bench),
            g3_buckets=bool(g3_buckets),
            g4_fable_floor=bool(g4_fable_floor),
            g5_blind_style=bool(g5_blind_style),
            g6_belief_calib=bool(g6_belief_calib),
            g7_tactical_watch=bool(g7_tactical_watch),
            thresholds=th,
        )

        # Composite Pareto ranking score among ALL_PASS candidates
        pareto_score = (
            float(h2h_prev["bean_ev"])
            + het_delta_prev
            + 0.35 * v46_delta_prev
            + 0.25 * fable_delta_prev
            + 0.15 * len(gained)
            - 0.50 * len(regressed)
        )

        report: dict[str, Any] = {
            "name": name,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "h2h_vs_prev": h2h_prev,
            "h2h_vs_anchor": h2h_anchor,
            "h2h_vs_v46": v46_summary,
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
            "belief_calib": belief_calib_report,
            "tactical_watch": {
                "in_game": ig_watch,
                "blind_47": bl_watch,
                "checks": {
                    "fl_straight_ok": bool(g7_fl_str_ok),
                    "urgent_opp_le5_pass_ok": bool(g7_urg_pass_ok),
                    "partner_low_heavy_ok": bool(g7_plow_ok),
                    "early_bomb_ok": bool(g7_eb_ok),
                },
            },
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
            report["_raw_v46"] = raw_v46
            report["_raw_fable"] = fable
        return report

    def baseline_summary(self) -> dict[str, Any]:
        """JSON-serializable summary of the frozen anchor baseline across all 7 gates."""
        return {
            "h2h_vs_v46": (
                self._clean_h2h(self.anchor_v46) if self.anchor_v46 is not None else None
            ),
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
                k: {
                    "n": v["n"],
                    "wr": round(v["wr"] * 100.0, 2),
                    "bean_ev": round(v["bean_ev"], 3),
                }
                for k, v in self.anchor_het["by_bucket"].items()
            },
            "fable_2v2": (
                {
                    "n_games": self.anchor_fable["n_games"],
                    "wr": round(self.anchor_fable["wr"] * 100.0, 2),
                    "wr_frac": round(float(self.anchor_fable["wr"]), 4),
                    "bean_ev": round(self.anchor_fable["bean_ev"], 3),
                }
                if self.anchor_fable is not None
                else None
            ),
            "in_game_telem": self.anchor_het["telem"],
            "blind_47": self.anchor_static["blind_47"],
            "belief_calib": self.anchor_static["belief_calib"],
            "tactical_watch": {
                "in_game": _extract_tactical_watch(self.anchor_het["telem"]),
                "blind_47": self.anchor_static["blind_tactical_watch"],
            },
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
    "ParetoGateEvaluatorV5",
    "ParetoGateThresholdsV5",
    "STRENGTH_BUCKETS",
    "bean_ev_from_finish_order",
    "compute_seven_gates",
    "make_deals",
    "make_deals_v5",
    "opening_strength_bucket",
    "opening_strength_from_h54",
    "run_batched_policy_tables_v5",
    "strip_raw_caches",
    "verify_table_108_conservation",
]
