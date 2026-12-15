"""Standalone Read-Only 9x2 Weak-Partner & 4-Layer Bidirectional Bomb Diagnostic Suite (610M).

Strict Governance Guarantees:
  - Strictly read-only on project business code, model weights, guance.db, and replays.
  - Hard seed-isolation guard: REFUSES any seed in Train [100M, 500M), old Dev [600M, 601M),
    or Sealed Final [700M, 800M).
  - Memory-safe streaming execution for 2,000+ deals even under < 4 GB free RAM:
      * Processes deals in configurable blocks (--block-deals 250 -> <= 1,000 FastTables in RAM)
      * Streams games.csv and bomb_states.csv directly to disk block-by-block
      * Accumulates Layers 1-3 bomb funnel statistics incrementally in O(1) RAM
      * Uses Algorithm-R stratified reservoir sampling for Layer-4 CF snapshots (only calls
        t.clone() on accepted items -> <= ~150 MB RAM instead of ~19 GB!).
  - Reports 3 economic columns simultaneously on middle_opp_2x4x:
      1) Uncapped linear S*M*G - 0.15 (exact match to eval_acceptance.py)
      2) Capped middle-room clip(S*M*G, -17.5, +17.5) - 0.15 (true 70,000 cap / 4,000 base)
      3) Self-no-double sensitivity M*G - 0.15 (S == 1)
  - 4-Layer Bidirectional Bomb Audit:
      Layer 1: M4 state sampling eligibility (top1_p < 0.97, is_hl, sample_prob)
      Layer 2: M4 select_clean_candidates_v5(k_max=6) coverage for BOTH under-bomb and over-bomb
      Layer 3: Actual-game bomb mechanisms (won_trick, overbombed, override_partner_ctrl, 2-turn shed)
               + Phase 3 feature-encoding consistency verification
      Layer 4: Strict Split-World Bidirectional Counterfactuals (W_sel vs disjoint W_eval, neither
               sharing w=0 true deal; w=0 reported separately as post-hoc reference only; 108-card
               conservation asserted on every single redealt world).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[3]  # D:/project/DanKS
_V5_ROOT = _REPO_ROOT / "versions" / "v5"
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_COL_BOMB_TIER_NORM,
    ACTION_COL_CARD_COUNT,
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_BOMB_INTERCEPT_CTRL_OPP_LE5,
    ACTION_COL_IS_OVERRIDE_PARTNER_CTRL,
    ACTION_COL_IS_PASS,
    ACTION_COL_IS_PASS_CTRL_OPP_LE5_HAVE_BOMB,
    ACTION_DIM,
    ACTION_KINDS,
    ACTION_OFFSET_KIND_OH,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_BOMB_IDX,
    KIND_FOUR_KINGS_IDX,
    KIND_PASS_IDX,
    KIND_STRAIGHT_FLUSH_IDX,
    STATE_COL_CTRL_OPP_LE5,
    STATE_COL_OPP_CONSEC_CONTROLS,
    STATE_COL_PARTNER_IN_CTRL,
    STATE_COL_TEAM_CONSEC_PASSES,
    STATE_DIM,
)
from DanKS_v5.model.amp_utils import resolve_amp_config  # noqa: E402
from DanKS_v5.model.network import load_deploy_checkpoint  # noqa: E402
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402
from DanKS_v5.rl.pareto_gate import (  # noqa: E402
    _iter_token_bounded_chunks,
    make_deals_v5,
    run_batched_policy_tables_v5,
)
from DanKS_v5.rl.train_counterfactual_pi_m4 import (  # noqa: E402
    _score_v5_from_encoded,
    select_clean_candidates_v5,
    verify_table_108_conservation,
)

DEFAULT_V51_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
MIDDLE_FEE = 0.15
MIDDLE_CAP_B = 17.5  # 70,000 / 4,000

CELL_NAMES = [f"S{i+1}" for i in range(9)]

GAME_FIELDS = [
    "deal_idx", "seed", "lvl_idx", "base_fp", "shift", "first_player", "first_team",
    "hero", "partner", "opp", "self_os", "partner_os", "left_os", "right_os",
    "self_tier", "partner_tier", "cell_id", "finish_order", "hero_rank", "partner_rank",
    "g", "won", "dw", "dl", "opp1_grab2", "step_count", "hero_turns",
    "s_mult", "m_mult", "net_uncapped", "net_capped", "net_s1_uncapped", "net_sym2x", "cap_hit",
    "hero_bomb_legal_turns", "hero_bomb_played_turns",
    "hero_early_bomb_opp", "hero_early_bomb_play",
    "hero_mid_bomb_opp", "hero_mid_bomb_play",
    "hero_late_bomb_opp", "hero_late_bomb_play",
    "hero_urg_opp_le5_bomb_opp", "hero_urg_opp_le5_bomb_pass", "hero_urg_opp_le5_bomb_play",
    "hero_bomb_won_trick", "hero_bomb_overbombed", "hero_bomb_override_partner_ctrl",
    "hero_partner_consec_pass_opp", "hero_partner_consec_pass_bomb",
]

BOMB_FIELDS = [
    "deal_idx", "shift", "hero", "partner", "cell_id", "self_tier", "partner_tier",
    "step_count", "phase", "is_free_lead", "my_rem", "partner_rem", "min_opp_rem",
    "ctrl_rel", "ctrl_opp_rem", "partner_in_ctrl", "opp_consec_ctrls",
    "team_consec_passes", "partner_consec_passes_exact",
    "num_legal", "n_bomb4", "n_bomb5p", "n_sflush", "n_fk", "n_nonbomb",
    "top1_kind", "top1_is_bomb", "top1_bomb_tier", "top1_p",
    "top2_kind", "top2_is_bomb", "logit_gap_top1_top2",
    "best_bomb_rank", "best_bomb_logit_gap", "best_nonbomb_rank", "best_nonbomb_logit_gap",
    "pass_rank", "pass_logit_gap",
    "m4_pass_top1_lt_097", "m4_is_hl", "m4_sample_prob",
    "m4_has_any_bomb", "m4_has_best_bomb", "m4_has_sflush", "m4_has_bomb5p",
    "m4_has_pass", "m4_has_best_nonbomb",
    "bomb_won_trick", "bomb_overbombed", "bomb_overbombed_by_partner",
    "bomb_override_partner_ctrl", "bomb_cards_shed_2turns",
    "feat_parity_ok", "feat_parity_err",
]


def _guard_seed_range(seed_base: int, n_deals: int) -> None:
    lo = int(seed_base)
    hi = int(seed_base) + int(n_deals) - 1
    forbidden = (
        ("TRAIN [100M, 500M)", 100_000_000, 499_999_999),
        ("OLD_DEV [600M, 601M)", 600_000_000, 600_999_999),
        ("SEALED_FINAL [700M, 800M)", 700_000_000, 799_999_999),
    )
    for name, f_lo, f_hi in forbidden:
        if not (hi < f_lo or lo > f_hi):
            raise ValueError(
                f"REFUSED: seed range [{lo}, {hi}] overlaps forbidden domain {name} [{f_lo}, {f_hi}]!"
            )


def _tier_of(os_val: float) -> tuple[int, str]:
    if os_val < 3.5:
        return 0, "weak"
    if os_val < 5.5:
        return 1, "mid"
    return 2, "strong"


def _phase_of(my_rem: int) -> str:
    if my_rem >= 18:
        return "early"
    if my_rem >= 10:
        return "mid"
    return "late"


def _bomb_tier_label(kind_idx: int, card_count: int) -> str:
    if kind_idx == KIND_FOUR_KINGS_IDX:
        return "fk"
    if kind_idx == KIND_STRAIGHT_FLUSH_IDX:
        return "sflush"
    if kind_idx == KIND_BOMB_IDX:
        return "4bomb" if card_count <= 4 else "5plus"
    return "none"


def _deal_digest(d: dict[str, Any]) -> bytes:
    return hashlib.sha256(bytes([int(d["lvl_idx"]), int(d["fp"])]) + d["dealt"].tobytes()).digest()


def _clustered_mean_ci(deal_ids: list[int], values: list[float]) -> dict[str, Any]:
    if not deal_ids:
        return {"n_obs": 0, "n_deals": 0, "mean": None, "se": None, "ci95": [None, None]}
    by_deal: dict[int, list[float]] = {}
    for did, v in zip(deal_ids, values):
        by_deal.setdefault(int(did), []).append(float(v))
    c_sums = np.array([sum(vs) for vs in by_deal.values()], dtype=np.float64)
    c_cnts = np.array([len(vs) for vs in by_deal.values()], dtype=np.float64)
    k = int(len(c_sums))
    n_obs = int(c_cnts.sum())
    mu = float(c_sums.sum() / n_obs)
    if k <= 1:
        se = 0.0
    else:
        resid = c_sums - mu * c_cnts
        m_bar = n_obs / float(k)
        var_mu = float(np.sum(resid * resid)) / (k * (k - 1) * (m_bar * m_bar))
        se = math.sqrt(max(0.0, var_mu))
    return {
        "n_obs": n_obs,
        "n_deals": k,
        "mean": round(mu, 5),
        "se": round(se, 5),
        "ci95": [round(mu - 1.96 * se, 5), round(mu + 1.96 * se, 5)],
    }


class StratifiedCFReservoir:
    """Memory-bounded Algorithm-R reservoir sampler per (direction, partner_tier, phase) stratum.

    Only invokes `make_item()` (which calls `t.clone()`) when an item is accepted into the reservoir,
    keeping peak RAM under ~150 MB even across 32,000+ simulated games.
    """

    def __init__(self, max_under: int, max_over: int, rng: np.random.Generator) -> None:
        self.max_by_dir = {"under_bomb": int(max_under), "over_bomb": int(max_over)}
        # 9 strata = 3 partner_tiers x 3 phases; allocate generous per-stratum cap so final round-robin fills max_n
        self.cap_by_dir = {
            "under_bomb": max(8, int(math.ceil(max_under / 9.0)) + 10),
            "over_bomb": max(8, int(math.ceil(max_over / 9.0)) + 10),
        }
        self.rng = rng
        self.seen: dict[tuple[str, str, str], int] = defaultdict(int)
        self.reservoirs: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    def consider(
        self,
        direction: str,
        partner_tier: str,
        phase: str,
        make_item: Any,
    ) -> None:
        key = (direction, partner_tier, phase)
        self.seen[key] += 1
        n = self.seen[key]
        cap = self.cap_by_dir[direction]
        buf = self.reservoirs[key]
        if len(buf) < cap:
            buf.append(make_item())
        else:
            j = int(self.rng.integers(0, n))
            if j < cap:
                buf[j] = make_item()

    def total_seen(self, direction: str) -> int:
        return sum(v for k, v in self.seen.items() if k[0] == direction)

    def finalize(self, direction: str) -> list[dict[str, Any]]:
        max_n = self.max_by_dir[direction]
        strata = {
            (k[1], k[2]): list(v)
            for k, v in self.reservoirs.items()
            if k[0] == direction and v
        }
        keys = sorted(strata.keys())
        for k in keys:
            perm = self.rng.permutation(len(strata[k]))
            strata[k] = [strata[k][i] for i in perm]
        chosen: list[dict[str, Any]] = []
        cursors = {k: 0 for k in keys}
        while len(chosen) < max_n:
            progressed = False
            for k in keys:
                if len(chosen) >= max_n:
                    break
                if cursors[k] < len(strata[k]):
                    chosen.append(strata[k][cursors[k]])
                    cursors[k] += 1
                    progressed = True
            if not progressed:
                break
        return chosen


class BombLayersAccumulator:
    """O(1)-memory streaming accumulator for Bomb Layers 1-3 & Phase-3 feature parity."""

    def __init__(self) -> None:
        self.checked_turns = 0
        self.failed_turns = 0
        self.stats: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))

    def add_row(self, r: dict[str, Any]) -> None:
        self.checked_turns += 1
        if int(r["feat_parity_ok"]) != 1:
            self.failed_turns += 1
        k = f"{r['hero']}_{r['partner']}"
        s = self.stats[k]
        s["n_all"] += 1
        is_b = int(r["top1_is_bomb"])
        filt = int(r["m4_pass_top1_lt_097"]) == 0
        if filt:
            s["filt_all"] += 1
        if int(r["m4_has_sflush"]) >= 0:
            s["sf_opp"] += 1
            s["sf_cov"] += int(r["m4_has_sflush"])
        if int(r["m4_has_bomb5p"]) >= 0:
            s["b5_opp"] += 1
            s["b5_cov"] += int(r["m4_has_bomb5p"])

        if is_b == 0:
            s["n_under"] += 1
            if filt:
                s["filt_under"] += 1
            s["under_best_cov"] += int(r["m4_has_best_bomb"])
            s["under_any_cov"] += int(r["m4_has_any_bomb"])
        else:
            s["n_over"] += 1
            if filt:
                s["filt_over"] += 1
            if int(r["m4_has_pass"]) >= 0:
                s["ov_pass_opp"] += 1
                s["ov_pass_cov"] += int(r["m4_has_pass"])
            if int(r["m4_has_best_nonbomb"]) >= 0:
                s["ov_nb_opp"] += 1
                s["ov_nb_cov"] += int(r["m4_has_best_nonbomb"])
            s["ov_won"] += int(r["bomb_won_trick"])
            s["ov_overbombed"] += int(r["bomb_overbombed"])
            s["ov_override_p"] += int(r["bomb_override_partner_ctrl"])
            s["ov_shed_sum"] += float(r["bomb_cards_shed_2turns"])

    def to_summary(self, partners: list[str]) -> tuple[dict[str, Any], dict[str, Any]]:
        parity = {
            "checked_turns": self.checked_turns,
            "failed_turns": self.failed_turns,
            "status": "PASS" if self.failed_turns == 0 else "FAIL",
        }
        out: dict[str, Any] = {}
        for hero in ("v51", "a100"):
            for partner in partners:
                k = f"{hero}_{partner}"
                s = self.stats[k]
                n_all = int(s["n_all"])
                n_ov = int(s["n_over"])
                n_un = int(s["n_under"])
                out[k] = {
                    "n_bomb_legal_turns": n_all,
                    "n_top1_bomb": n_ov,
                    "n_top1_nonbomb": n_un,
                    "bomb_play_rate_pct": round(n_ov / max(1, n_all) * 100.0, 2),
                    "layer1_filtered_by_top1_ge_097_pct": round(s["filt_all"] / max(1, n_all) * 100.0, 2),
                    "layer1_under_filtered_ge_097_pct": round(s["filt_under"] / max(1, n_un) * 100.0, 2),
                    "layer1_over_filtered_ge_097_pct": round(s["filt_over"] / max(1, n_ov) * 100.0, 2),
                    "layer2_under_best_bomb_in_m4_cands_pct": round(
                        s["under_best_cov"] / max(1, n_un) * 100.0, 2
                    ),
                    "layer2_under_any_bomb_in_m4_cands_pct": round(
                        s["under_any_cov"] / max(1, n_un) * 100.0, 2
                    ),
                    "layer2_sflush_in_m4_cands_pct": (
                        round(s["sf_cov"] / s["sf_opp"] * 100.0, 2) if s["sf_opp"] > 0 else None
                    ),
                    "layer2_bomb5p_in_m4_cands_pct": (
                        round(s["b5_cov"] / s["b5_opp"] * 100.0, 2) if s["b5_opp"] > 0 else None
                    ),
                    "layer2_over_pass_in_m4_cands_pct": (
                        round(s["ov_pass_cov"] / s["ov_pass_opp"] * 100.0, 2)
                        if s["ov_pass_opp"] > 0
                        else None
                    ),
                    "layer2_over_best_nonbomb_in_m4_cands_pct": (
                        round(s["ov_nb_cov"] / s["ov_nb_opp"] * 100.0, 2)
                        if s["ov_nb_opp"] > 0
                        else None
                    ),
                    "layer3_bomb_won_trick_pct": round(s["ov_won"] / max(1, n_ov) * 100.0, 2),
                    "layer3_bomb_overbombed_pct": round(s["ov_overbombed"] / max(1, n_ov) * 100.0, 2),
                    "layer3_bomb_override_partner_ctrl_pct": round(
                        s["ov_override_p"] / max(1, n_ov) * 100.0, 2
                    ),
                    "layer3_bomb_mean_shed_2turns": (
                        round(s["ov_shed_sum"] / n_ov, 3) if n_ov > 0 else None
                    ),
                }
        return parity, out


def _check_feature_parity(
    sv_row: np.ndarray,
    am_turn: np.ndarray,
    kinds: np.ndarray,
    card_counts: np.ndarray,
    is_fl: bool,
    ctrl_rel: int,
    ctrl_opp_rem: int,
    has_bomb: bool,
) -> tuple[bool, str]:
    errs: list[str] = []
    expected_ctrl_opp_le5 = (not is_fl) and (ctrl_rel in (1, 3)) and (1 <= ctrl_opp_rem <= 5)
    if (float(sv_row[STATE_COL_CTRL_OPP_LE5]) > 0.5) != expected_ctrl_opp_le5:
        errs.append("STATE_CTRL_OPP_LE5 mismatch")

    expected_partner_in_ctrl = (not is_fl) and (ctrl_rel == 2)
    if (float(sv_row[STATE_COL_PARTNER_IN_CTRL]) > 0.5) != expected_partner_in_ctrl:
        errs.append("STATE_PARTNER_IN_CTRL mismatch")

    is_bomb_arr = (
        (kinds == KIND_BOMB_IDX)
        | (kinds == KIND_STRAIGHT_FLUSH_IDX)
        | (kinds == KIND_FOUR_KINGS_IDX)
    )
    if not np.array_equal(is_bomb_arr, am_turn[:, ACTION_COL_IS_BOMB_FAMILY] > 0.5):
        errs.append("ACTION_IS_BOMB_FAMILY mismatch")

    is_pass_arr = kinds == KIND_PASS_IDX
    if not np.array_equal(is_pass_arr, am_turn[:, ACTION_COL_IS_PASS] > 0.5):
        errs.append("ACTION_IS_PASS mismatch")

    if not np.array_equal(
        expected_partner_in_ctrl & (~is_pass_arr),
        am_turn[:, ACTION_COL_IS_OVERRIDE_PARTNER_CTRL] > 0.5,
    ):
        errs.append("ACTION_OVERRIDE_PARTNER_CTRL mismatch")

    if not np.array_equal(
        expected_ctrl_opp_le5 & is_pass_arr & has_bomb,
        am_turn[:, ACTION_COL_IS_PASS_CTRL_OPP_LE5_HAVE_BOMB] > 0.5,
    ):
        errs.append("ACTION_PASS_CTRL_OPP_LE5_HAVE_BOMB mismatch")

    if not np.array_equal(
        expected_ctrl_opp_le5 & is_bomb_arr,
        am_turn[:, ACTION_COL_IS_BOMB_INTERCEPT_CTRL_OPP_LE5] > 0.5,
    ):
        errs.append("ACTION_BOMB_INTERCEPT_CTRL_OPP_LE5 mismatch")

    exp_tier = np.zeros(len(kinds), dtype=np.float32)
    exp_tier[(kinds == KIND_BOMB_IDX) & (card_counts <= 4)] = 0.25
    exp_tier[(kinds == KIND_BOMB_IDX) & (card_counts == 5)] = 0.45
    exp_tier[(kinds == KIND_BOMB_IDX) & (card_counts >= 6)] = 0.85
    exp_tier[kinds == KIND_STRAIGHT_FLUSH_IDX] = 0.65
    exp_tier[kinds == KIND_FOUR_KINGS_IDX] = 1.0
    if not np.allclose(am_turn[:, ACTION_COL_BOMB_TIER_NORM], exp_tier, atol=1e-5):
        errs.append("ACTION_BOMB_TIER_NORM mismatch")

    return (len(errs) == 0), "; ".join(errs)


def _advance_bomb_trackers_after_step(
    t: Any,
    acting_seat: int,
    trackers: list[dict[str, Any]],
) -> None:
    if not trackers:
        return
    is_done = bool(t.done)
    is_fl = bool(t.is_free_lead)
    gpos = int(t.trick_greater_pos)
    cur_seat = int(t.current_seat)
    hero_rem = int(t.public_counts[0])

    for tr in trackers:
        if not tr["trick_resolved"]:
            if is_done:
                if gpos == 0 or (is_fl and cur_seat in (0, 2)):
                    tr["won_trick"] = 1
                    tr["overbombed"] = 0
                else:
                    tr["won_trick"] = 0
                    tr["overbombed"] = 1
                    tr["overbombed_by_partner"] = 1 if gpos == 2 else 0
                tr["trick_resolved"] = True
            else:
                if gpos != 0 and gpos >= 0 and not is_fl:
                    tr["won_trick"] = 0
                    tr["overbombed"] = 1
                    tr["overbombed_by_partner"] = 1 if gpos == 2 else 0
                    tr["trick_resolved"] = True
                elif is_fl:
                    if cur_seat in (0, 2):
                        tr["won_trick"] = 1
                        tr["overbombed"] = 0
                    else:
                        tr["won_trick"] = 0
                        tr["overbombed"] = 1
                        tr["overbombed_by_partner"] = 0
                    tr["trick_resolved"] = True

        if not tr["shed_resolved"]:
            if is_done:
                tr["cards_shed_2turns"] = tr["hero_rem_after_bomb"] - hero_rem
                tr["shed_resolved"] = True
            elif acting_seat == 0:
                tr["hero_turns_after"] += 1
                if tr["hero_turns_after"] >= 2:
                    tr["cards_shed_2turns"] = tr["hero_rem_after_bomb"] - hero_rem
                    tr["shed_resolved"] = True


def run_matchup_block(
    cpp: Any,
    hero_key: str,
    partner_key: str,
    opp_key: str,
    deals: list[dict[str, Any]],
    deal_strengths: np.ndarray,
    deal_offset: int,
    seed_base: int,
    models: dict[str, Any],
    *,
    div1_net: Any,
    div2_net: Any,
    cf_reservoir: StratifiedCFReservoir | None,
    device: torch.device,
    amp_dtype: str = "fp16",
    chunk_size: int = 128,
    max_action_tokens: int = 16384,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Run one deal-block (4 rotations per deal) with greedy parity + Layers 1-3 capture."""
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    shifts = (0, 1, 2, 3)
    tables: list[Any] = []
    seat_policies: list[list[str]] = []
    meta_list: list[dict[str, Any]] = []

    for local_i, d in enumerate(deals):
        d_idx = deal_offset + local_i
        base_str = deal_strengths[local_i]
        for shift in shifts:
            t = cpp.FastTable(512)
            t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], shift)
            tables.append(t)
            seat_policies.append([hero_key, opp_key, partner_key, opp_key])
            seat_str = np.array([base_str[(s + 4 - shift) % 4] for s in range(4)], dtype=np.float64)
            s_i, s_t = _tier_of(float(seat_str[0]))
            p_i, p_t = _tier_of(float(seat_str[2]))
            cell_idx = s_i * 3 + p_i
            ms, mo = ev._mult_for_scenario(seat_str, "middle_opp_2x4x", 0)
            ms_sym, mo_sym = ev._mult_for_scenario(seat_str, "sym_sel_2x", 0)
            meta_list.append(
                {
                    "deal_idx": d_idx,
                    "seed": int(seed_base + d_idx),
                    "lvl_idx": int(d["lvl_idx"]),
                    "base_fp": int(d["fp"]),
                    "shift": int(shift),
                    "first_player": int(t.first_player),
                    "first_team": "my_team" if int(t.first_player) in (0, 2) else "opp_team",
                    "hero": hero_key,
                    "partner": partner_key,
                    "opp": opp_key,
                    "self_os": round(float(seat_str[0]), 4),
                    "partner_os": round(float(seat_str[2]), 4),
                    "left_os": round(float(seat_str[1]), 4),
                    "right_os": round(float(seat_str[3]), 4),
                    "self_tier": s_t,
                    "partner_tier": p_t,
                    "cell_id": CELL_NAMES[cell_idx],
                    "s_mult": float(ms),
                    "m_mult": float(mo),
                    "s_sym": float(ms_sym),
                    "m_sym": float(mo_sym),
                    "hero_turns": 0,
                    "hero_bomb_legal_turns": 0,
                    "hero_bomb_played_turns": 0,
                    "hero_early_bomb_opp": 0,
                    "hero_early_bomb_play": 0,
                    "hero_mid_bomb_opp": 0,
                    "hero_mid_bomb_play": 0,
                    "hero_late_bomb_opp": 0,
                    "hero_late_bomb_play": 0,
                    "hero_urg_opp_le5_bomb_opp": 0,
                    "hero_urg_opp_le5_bomb_pass": 0,
                    "hero_urg_opp_le5_bomb_play": 0,
                    "hero_bomb_won_trick": 0,
                    "hero_bomb_overbombed": 0,
                    "hero_bomb_override_partner_ctrl": 0,
                    "hero_partner_consec_pass_opp": 0,
                    "hero_partner_consec_pass_bomb": 0,
                    "partner_consec_passes": 0,
                }
            )

    n_tables = len(tables)
    bomb_trackers_by_table: list[list[dict[str, Any]]] = [[] for _ in range(n_tables)]
    bomb_rows: list[dict[str, Any]] = []

    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    active = [i for i, t in enumerate(tables) if not t.done]

    t0 = time.perf_counter()
    while active:
        by_model: dict[str, list[int]] = {}
        next_active: list[int] = []

        for idx in active:
            t = tables[idx]
            while (not t.done) and t.num_legal_actions == 1:
                act_seat = int(t.current_seat)
                if act_seat == 2 and (not bool(t.is_free_lead)):
                    meta_list[idx]["partner_consec_passes"] += 1
                elif act_seat == 2 and bool(t.is_free_lead):
                    meta_list[idx]["partner_consec_passes"] = 0
                t.step(0)
                _advance_bomb_trackers_after_step(t, act_seat, bomb_trackers_by_table[idx])
            if not t.done:
                m_key = seat_policies[idx][int(t.current_seat)]
                by_model.setdefault(m_key, []).append(idx)
                next_active.append(idx)

        if not next_active:
            break

        for m_key, idxs in by_model.items():
            net = models[m_key]
            for chunk_ids in _iter_token_bounded_chunks(
                tables, idxs, chunk_size=max_c, max_action_tokens=max_action_tokens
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
                    device_type=device.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    out = net.forward_public(
                        torch.from_numpy(sv_buf[:bsz]).to(device),
                        torch.from_numpy(hm_buf[:bsz]).to(device),
                        torch.from_numpy(am_buf).to(device),
                        torch.from_numpy(offs).to(device),
                        return_belief=False,
                        detach_v_pub=True,
                    )
                lg_all = out.flat_logits.float().cpu().numpy()

                hero_bomb_bis: list[int] = []
                hero_kinds_cache: dict[int, np.ndarray] = {}
                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    if int(t.current_seat) == 0:
                        a0, a1 = int(offs[bi]), int(offs[bi + 1])
                        kinds = np.argmax(
                            am_buf[a0:a1, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11],
                            axis=1,
                        )
                        if bool(
                            np.any(
                                (kinds == KIND_BOMB_IDX)
                                | (kinds == KIND_STRAIGHT_FLUSH_IDX)
                                | (kinds == KIND_FOUR_KINGS_IDX)
                            )
                        ):
                            hero_bomb_bis.append(bi)
                            hero_kinds_cache[bi] = kinds

                div1_map: dict[int, np.ndarray] = {}
                div2_map: dict[int, np.ndarray] = {}
                if hero_bomb_bis:
                    nb = len(hero_bomb_bis)
                    sv_sub = np.stack([sv_buf[bi] for bi in hero_bomb_bis], axis=0)
                    hm_sub = np.stack([hm_buf[bi] for bi in hero_bomb_bis], axis=0)
                    am_pieces = []
                    offs_sub = np.empty(nb + 1, dtype=np.int64)
                    offs_sub[0] = 0
                    for k_i, bi in enumerate(hero_bomb_bis):
                        a0, a1 = int(offs[bi]), int(offs[bi + 1])
                        am_pieces.append(am_buf[a0:a1])
                        offs_sub[k_i + 1] = offs_sub[k_i] + (a1 - a0)
                    am_sub = np.concatenate(am_pieces, axis=0)
                    d1_all = _score_v5_from_encoded(
                        sv_sub, hm_sub, am_sub, offs_sub, div1_net, device, amp_enabled, compute_dtype
                    )
                    d2_all = _score_v5_from_encoded(
                        sv_sub, hm_sub, am_sub, offs_sub, div2_net, device, amp_enabled, compute_dtype
                    )
                    for k_i, bi in enumerate(hero_bomb_bis):
                        s0, s1 = int(offs_sub[k_i]), int(offs_sub[k_i + 1])
                        div1_map[bi] = d1_all[s0:s1]
                        div2_map[bi] = d2_all[s0:s1]

                for bi, tid in enumerate(chunk_ids):
                    t = tables[tid]
                    act_seat = int(t.current_seat)
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    lg_m = lg_all[a0:a1]
                    am_i = am_buf[a0:a1]
                    chosen = int(np.argmax(lg_m))
                    meta = meta_list[tid]

                    if act_seat == 2:
                        k_partner = int(
                            np.argmax(am_i[chosen, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11])
                        )
                        if k_partner == KIND_PASS_IDX:
                            meta["partner_consec_passes"] += 1
                        else:
                            meta["partner_consec_passes"] = 0

                    new_tracker: dict[str, Any] | None = None
                    if act_seat == 0:
                        meta["hero_turns"] += 1
                        if bi in hero_kinds_cache:
                            kinds = hero_kinds_cache[bi]
                            card_counts = np.rint(am_i[:, ACTION_COL_CARD_COUNT] * 8.0).astype(np.int32)
                            is_fl = bool(t.is_free_lead)
                            pub = t.public_counts
                            my_rem = int(pub[0])
                            next_rem = int(pub[1])
                            partner_rem = int(pub[2])
                            prev_rem = int(pub[3])
                            min_opp_rem = min(next_rem, prev_rem)
                            gpos = int(t.trick_greater_pos)
                            ctrl_rel = -1 if (is_fl or gpos < 0) else (gpos % 4)
                            ctrl_opp_rem = (
                                next_rem if ctrl_rel == 1 else (prev_rem if ctrl_rel == 3 else -1)
                            )
                            partner_in_ctrl = int((not is_fl) and (ctrl_rel == 2))
                            phase = _phase_of(my_rem)

                            feat_ok, feat_err = _check_feature_parity(
                                sv_buf[bi], am_i, kinds, card_counts, is_fl, ctrl_rel, ctrl_opp_rem, True
                            )

                            is_bomb_mask = (
                                (kinds == KIND_BOMB_IDX)
                                | (kinds == KIND_STRAIGHT_FLUSH_IDX)
                                | (kinds == KIND_FOUR_KINGS_IDX)
                            )
                            is_b4_mask = (kinds == KIND_BOMB_IDX) & (card_counts <= 4)
                            is_b5p_mask = (kinds == KIND_BOMB_IDX) & (card_counts >= 5)
                            is_sf_mask = kinds == KIND_STRAIGHT_FLUSH_IDX
                            is_fk_mask = kinds == KIND_FOUR_KINGS_IDX
                            is_pass_mask = kinds == KIND_PASS_IDX
                            is_nonbomb_play_mask = (~is_bomb_mask) & (~is_pass_mask)

                            order = np.argsort(-lg_m)
                            ranks = np.empty(len(lg_m), dtype=np.int32)
                            ranks[order] = np.arange(1, len(lg_m) + 1)
                            pr = np.exp(lg_m - float(lg_m.max()))
                            pr /= float(pr.sum())
                            top1_idx = int(order[0])
                            top2_idx = int(order[1]) if len(order) >= 2 else top1_idx
                            top1_p = float(pr[top1_idx])
                            top1_k = int(kinds[top1_idx])
                            top2_k = int(kinds[top2_idx])
                            top1_is_bomb = int(bool(is_bomb_mask[top1_idx]))
                            top2_is_bomb = int(bool(is_bomb_mask[top2_idx]))
                            top1_bomb_tier = _bomb_tier_label(top1_k, int(card_counts[top1_idx]))
                            logit_gap_12 = float(lg_m[top1_idx] - lg_m[top2_idx])

                            bomb_idxs = np.flatnonzero(is_bomb_mask)
                            best_bomb_idx = int(bomb_idxs[int(np.argmax(lg_m[bomb_idxs]))])
                            best_bomb_rank = int(ranks[best_bomb_idx])
                            best_bomb_gap = float(lg_m[top1_idx] - lg_m[best_bomb_idx])

                            nonbomb_play_idxs = np.flatnonzero(is_nonbomb_play_mask)
                            if len(nonbomb_play_idxs) > 0:
                                best_nb_idx = int(
                                    nonbomb_play_idxs[int(np.argmax(lg_m[nonbomb_play_idxs]))]
                                )
                                best_nb_rank = int(ranks[best_nb_idx])
                                best_nb_gap = float(lg_m[top1_idx] - lg_m[best_nb_idx])
                            else:
                                best_nb_idx = -1
                                best_nb_rank = -1
                                best_nb_gap = float("nan")

                            pass_idxs = np.flatnonzero(is_pass_mask)
                            if len(pass_idxs) > 0:
                                pass_idx = int(pass_idxs[0])
                                pass_rank = int(ranks[pass_idx])
                                pass_gap = float(lg_m[top1_idx] - lg_m[pass_idx])
                            else:
                                pass_idx = -1
                                pass_rank = -1
                                pass_gap = float("nan")

                            m4_pass_097 = int(top1_p < 0.97)
                            has_long = bool(
                                np.any((kinds == 4) | (kinds == 5) | (kinds == 6) | (kinds == 7))
                            )
                            m4_is_hl = int(
                                (meta["self_os"] < 5.0)
                                or (my_rem >= 10)
                                or (is_fl and has_long)
                                or (partner_rem <= 6)
                                or (min_opp_rem <= 6)
                                or (top1_p < 0.72)
                            )
                            m4_sample_prob = (0.24 if m4_is_hl else 0.10) if m4_pass_097 else 0.0

                            cands_m4 = select_clean_candidates_v5(
                                lg_m,
                                am_i,
                                is_fl,
                                state_vec=sv_buf[bi],
                                lg_div1=div1_map[bi],
                                lg_div2=div2_map[bi],
                                k_max=6,
                            )
                            cands_set = set(cands_m4)
                            m4_has_any_bomb = int(any(bool(is_bomb_mask[c]) for c in cands_m4))
                            m4_has_best_bomb = int(best_bomb_idx in cands_set)
                            sf_idxs = np.flatnonzero(is_sf_mask)
                            m4_has_sflush = (
                                int(any(int(x) in cands_set for x in sf_idxs))
                                if len(sf_idxs) > 0
                                else -1
                            )
                            b5p_idxs = np.flatnonzero(is_b5p_mask)
                            m4_has_b5p = (
                                int(any(int(x) in cands_set for x in b5p_idxs))
                                if len(b5p_idxs) > 0
                                else -1
                            )
                            m4_has_pass = int(pass_idx in cands_set) if pass_idx >= 0 else -1
                            m4_has_best_nb = int(best_nb_idx in cands_set) if best_nb_idx >= 0 else -1

                            meta["hero_bomb_legal_turns"] += 1
                            if top1_is_bomb:
                                meta["hero_bomb_played_turns"] += 1
                            if phase == "early":
                                meta["hero_early_bomb_opp"] += 1
                                meta["hero_early_bomb_play"] += top1_is_bomb
                            elif phase == "mid":
                                meta["hero_mid_bomb_opp"] += 1
                                meta["hero_mid_bomb_play"] += top1_is_bomb
                            else:
                                meta["hero_late_bomb_opp"] += 1
                                meta["hero_late_bomb_play"] += top1_is_bomb

                            if (not is_fl) and (ctrl_rel in (1, 3)) and (1 <= ctrl_opp_rem <= 5):
                                meta["hero_urg_opp_le5_bomb_opp"] += 1
                                if top1_k == KIND_PASS_IDX:
                                    meta["hero_urg_opp_le5_bomb_pass"] += 1
                                elif top1_is_bomb:
                                    meta["hero_urg_opp_le5_bomb_play"] += 1

                            if meta["partner_consec_passes"] >= 2 and (not is_fl) and (ctrl_rel in (1, 3)):
                                meta["hero_partner_consec_pass_opp"] += 1
                                meta["hero_partner_consec_pass_bomb"] += top1_is_bomb

                            override_p_ctrl = int(
                                top1_is_bomb and (float(am_i[top1_idx, ACTION_COL_IS_OVERRIDE_PARTNER_CTRL]) > 0.5)
                            )
                            if override_p_ctrl:
                                meta["hero_bomb_override_partner_ctrl"] += 1

                            row_idx = len(bomb_rows)
                            bomb_rows.append(
                                {
                                    "deal_idx": meta["deal_idx"],
                                    "shift": meta["shift"],
                                    "hero": hero_key,
                                    "partner": partner_key,
                                    "cell_id": meta["cell_id"],
                                    "self_tier": meta["self_tier"],
                                    "partner_tier": meta["partner_tier"],
                                    "step_count": int(t.step_count),
                                    "phase": phase,
                                    "is_free_lead": int(is_fl),
                                    "my_rem": my_rem,
                                    "partner_rem": partner_rem,
                                    "min_opp_rem": min_opp_rem,
                                    "ctrl_rel": ctrl_rel,
                                    "ctrl_opp_rem": ctrl_opp_rem,
                                    "partner_in_ctrl": partner_in_ctrl,
                                    "opp_consec_ctrls": round(float(sv_buf[bi, STATE_COL_OPP_CONSEC_CONTROLS]), 4),
                                    "team_consec_passes": round(float(sv_buf[bi, STATE_COL_TEAM_CONSEC_PASSES]), 4),
                                    "partner_consec_passes_exact": int(meta["partner_consec_passes"]),
                                    "num_legal": int(len(lg_m)),
                                    "n_bomb4": int(is_b4_mask.sum()),
                                    "n_bomb5p": int(is_b5p_mask.sum()),
                                    "n_sflush": int(is_sf_mask.sum()),
                                    "n_fk": int(is_fk_mask.sum()),
                                    "n_nonbomb": int(is_nonbomb_play_mask.sum()),
                                    "top1_kind": ACTION_KINDS[top1_k],
                                    "top1_is_bomb": top1_is_bomb,
                                    "top1_bomb_tier": top1_bomb_tier,
                                    "top1_p": round(top1_p, 6),
                                    "top2_kind": ACTION_KINDS[top2_k],
                                    "top2_is_bomb": top2_is_bomb,
                                    "logit_gap_top1_top2": round(logit_gap_12, 5),
                                    "best_bomb_rank": best_bomb_rank,
                                    "best_bomb_logit_gap": round(best_bomb_gap, 5),
                                    "best_nonbomb_rank": best_nb_rank,
                                    "best_nonbomb_logit_gap": (
                                        "" if math.isnan(best_nb_gap) else round(best_nb_gap, 5)
                                    ),
                                    "pass_rank": pass_rank,
                                    "pass_logit_gap": "" if math.isnan(pass_gap) else round(pass_gap, 5),
                                    "m4_pass_top1_lt_097": m4_pass_097,
                                    "m4_is_hl": m4_is_hl,
                                    "m4_sample_prob": m4_sample_prob,
                                    "m4_has_any_bomb": m4_has_any_bomb,
                                    "m4_has_best_bomb": m4_has_best_bomb,
                                    "m4_has_sflush": m4_has_sflush,
                                    "m4_has_bomb5p": m4_has_b5p,
                                    "m4_has_pass": m4_has_pass,
                                    "m4_has_best_nonbomb": m4_has_best_nb,
                                    "bomb_won_trick": -1,
                                    "bomb_overbombed": -1,
                                    "bomb_overbombed_by_partner": -1,
                                    "bomb_override_partner_ctrl": override_p_ctrl if top1_is_bomb else -1,
                                    "bomb_cards_shed_2turns": -1,
                                    "feat_parity_ok": int(feat_ok),
                                    "feat_parity_err": feat_err,
                                }
                            )

                            if top1_is_bomb:
                                new_tracker = {
                                    "row_idx": row_idx,
                                    "trick_resolved": False,
                                    "shed_resolved": False,
                                    "won_trick": -1,
                                    "overbombed": -1,
                                    "overbombed_by_partner": 0,
                                    "hero_turns_after": 0,
                                    "hero_rem_after_bomb": my_rem - int(card_counts[top1_idx]),
                                    "cards_shed_2turns": -1,
                                }

                            if cf_reservoir is not None:
                                cands_cf: list[int] = [top1_idx]
                                cand_labels: list[str] = [
                                    f"top1:{ACTION_KINDS[top1_k]}"
                                    + (f"({top1_bomb_tier})" if top1_is_bomb else "")
                                ]
                                seen_cf = {top1_idx}

                                def _add_cf(a_idx: int, lbl: str) -> None:
                                    if a_idx >= 0 and a_idx not in seen_cf:
                                        seen_cf.add(a_idx)
                                        cands_cf.append(a_idx)
                                        cand_labels.append(lbl)

                                if top1_is_bomb == 0:
                                    direction = "under_bomb"
                                    for mask_t, lbl_t in (
                                        (is_b4_mask, "alt:4bomb"),
                                        (is_b5p_mask, "alt:5plus"),
                                        (is_sf_mask, "alt:sflush"),
                                        (is_fk_mask, "alt:fk"),
                                    ):
                                        idxs_t = np.flatnonzero(mask_t)
                                        if len(idxs_t) > 0:
                                            best_t = int(idxs_t[int(np.argmax(lg_m[idxs_t]))])
                                            _add_cf(best_t, lbl_t)
                                    m4_has_best_alt = m4_has_best_bomb
                                else:
                                    direction = "over_bomb"
                                    if pass_idx >= 0:
                                        _add_cf(pass_idx, "alt:PASS")
                                    if best_nb_idx >= 0:
                                        _add_cf(
                                            best_nb_idx,
                                            f"alt:nonbomb({ACTION_KINDS[int(kinds[best_nb_idx])]})",
                                        )
                                    m4_has_best_alt = int(
                                        (m4_has_pass == 1) or (m4_has_best_nb == 1)
                                    )

                                if len(cands_cf) >= 2:
                                    # Lazy closure: t.clone() ONLY runs if Algorithm-R accepts!
                                    def _make_cf_item() -> dict[str, Any]:
                                        return {
                                            "state_uid": f"{hero_key}_{partner_key}_d{meta['deal_idx']}_r{meta['shift']}_s{int(t.step_count)}",
                                            "direction": direction,
                                            "deal_idx": meta["deal_idx"],
                                            "shift": meta["shift"],
                                            "hero": hero_key,
                                            "partner": partner_key,
                                            "cell_id": meta["cell_id"],
                                            "self_tier": meta["self_tier"],
                                            "partner_tier": meta["partner_tier"],
                                            "phase": phase,
                                            "is_free_lead": int(is_fl),
                                            "my_rem": my_rem,
                                            "partner_rem": partner_rem,
                                            "min_opp_rem": min_opp_rem,
                                            "ctrl_rel": ctrl_rel,
                                            "partner_in_ctrl": partner_in_ctrl,
                                            "top1_kind": ACTION_KINDS[top1_k],
                                            "top1_bomb_tier": top1_bomb_tier,
                                            "top1_p": round(top1_p, 6),
                                            "m4_pass_top1_lt_097": m4_pass_097,
                                            "m4_has_best_alt": m4_has_best_alt,
                                            "cand_idxs": list(cands_cf),
                                            "cand_labels": list(cand_labels),
                                            "pols": list(seat_policies[tid]),
                                            "snap": t.clone(),
                                        }

                                    cf_reservoir.consider(
                                        direction, meta["partner_tier"], phase, _make_cf_item
                                    )

                    t.step(chosen)
                    _advance_bomb_trackers_after_step(t, act_seat, bomb_trackers_by_table[tid])
                    if new_tracker is not None:
                        if bool(t.done):
                            new_tracker["won_trick"] = 1
                            new_tracker["overbombed"] = 0
                            new_tracker["trick_resolved"] = True
                            new_tracker["cards_shed_2turns"] = 0
                            new_tracker["shed_resolved"] = True
                        bomb_trackers_by_table[tid].append(new_tracker)

        active = next_active

    elapsed_s = time.perf_counter() - t0

    for tid in range(n_tables):
        meta = meta_list[tid]
        for tr in bomb_trackers_by_table[tid]:
            b_row = bomb_rows[tr["row_idx"]]
            b_row["bomb_won_trick"] = int(tr["won_trick"])
            b_row["bomb_overbombed"] = int(tr["overbombed"])
            b_row["bomb_overbombed_by_partner"] = int(tr["overbombed_by_partner"])
            b_row["bomb_cards_shed_2turns"] = int(tr["cards_shed_2turns"])
            if tr["won_trick"] == 1:
                meta["hero_bomb_won_trick"] += 1
            if tr["overbombed"] == 1:
                meta["hero_bomb_overbombed"] += 1

    game_rows: list[dict[str, Any]] = []
    for tid in range(n_tables):
        t = tables[tid]
        if not bool(t.done):
            raise RuntimeError(f"Table {tid} did not terminate within max_steps!")
        meta = meta_list[tid]
        order = tuple(int(x) for x in t.finish_order)
        g = float(t.bean_mult[0])
        hero_rank = order.index(0) + 1
        partner_rank = order.index(2) + 1
        won = int(g > 0)
        dw = int(g == 4.0)
        dl = int(g == -4.0)
        opp_first = int(order[0] in (1, 3))
        opp1_grab2 = int(opp_first and (order[1] in (0, 2))) if opp_first else -1

        raw_smg = meta["s_mult"] * meta["m_mult"] * g
        cap_hit = int(abs(raw_smg) > MIDDLE_CAP_B + 1e-9)
        net_uncapped = raw_smg - MIDDLE_FEE
        net_capped = max(-MIDDLE_CAP_B, min(MIDDLE_CAP_B, raw_smg)) - MIDDLE_FEE
        net_s1_uncapped = meta["m_mult"] * g - MIDDLE_FEE
        net_sym2x = meta["s_sym"] * meta["m_sym"] * g - MIDDLE_FEE

        game_rows.append(
            {
                "deal_idx": meta["deal_idx"],
                "seed": meta["seed"],
                "lvl_idx": meta["lvl_idx"],
                "base_fp": meta["base_fp"],
                "shift": meta["shift"],
                "first_player": meta["first_player"],
                "first_team": meta["first_team"],
                "hero": meta["hero"],
                "partner": meta["partner"],
                "opp": meta["opp"],
                "self_os": meta["self_os"],
                "partner_os": meta["partner_os"],
                "left_os": meta["left_os"],
                "right_os": meta["right_os"],
                "self_tier": meta["self_tier"],
                "partner_tier": meta["partner_tier"],
                "cell_id": meta["cell_id"],
                "finish_order": "-".join(str(x) for x in order),
                "hero_rank": hero_rank,
                "partner_rank": partner_rank,
                "g": int(g),
                "won": won,
                "dw": dw,
                "dl": dl,
                "opp1_grab2": opp1_grab2,
                "step_count": int(t.step_count),
                "hero_turns": int(meta["hero_turns"]),
                "s_mult": meta["s_mult"],
                "m_mult": meta["m_mult"],
                "net_uncapped": round(net_uncapped, 6),
                "net_capped": round(net_capped, 6),
                "net_s1_uncapped": round(net_s1_uncapped, 6),
                "net_sym2x": round(net_sym2x, 6),
                "cap_hit": cap_hit,
                "hero_bomb_legal_turns": meta["hero_bomb_legal_turns"],
                "hero_bomb_played_turns": meta["hero_bomb_played_turns"],
                "hero_early_bomb_opp": meta["hero_early_bomb_opp"],
                "hero_early_bomb_play": meta["hero_early_bomb_play"],
                "hero_mid_bomb_opp": meta["hero_mid_bomb_opp"],
                "hero_mid_bomb_play": meta["hero_mid_bomb_play"],
                "hero_late_bomb_opp": meta["hero_late_bomb_opp"],
                "hero_late_bomb_play": meta["hero_late_bomb_play"],
                "hero_urg_opp_le5_bomb_opp": meta["hero_urg_opp_le5_bomb_opp"],
                "hero_urg_opp_le5_bomb_pass": meta["hero_urg_opp_le5_bomb_pass"],
                "hero_urg_opp_le5_bomb_play": meta["hero_urg_opp_le5_bomb_play"],
                "hero_bomb_won_trick": meta["hero_bomb_won_trick"],
                "hero_bomb_overbombed": meta["hero_bomb_overbombed"],
                "hero_bomb_override_partner_ctrl": meta["hero_bomb_override_partner_ctrl"],
                "hero_partner_consec_pass_opp": meta["hero_partner_consec_pass_opp"],
                "hero_partner_consec_pass_bomb": meta["hero_partner_consec_pass_bomb"],
            }
        )

    return game_rows, bomb_rows, elapsed_s


def run_split_world_cf(
    cf_items: list[dict[str, Any]],
    models: dict[str, Any],
    *,
    m_sel: int,
    m_eval: int,
    rng_seed: int,
    device: torch.device,
    amp_dtype: str = "fp16",
    chunk_size: int = 128,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Layer 4: Strict Split-World Bidirectional Counterfactual Audit (chunked to stay < 300 MB RAM)."""
    if not cf_items:
        return [], {"n_states": 0, "n_rollouts": 0, "elapsed_s": 0.0, "conservation_checks": 0}

    rng_sel = np.random.default_rng(int(rng_seed))
    rng_eval = np.random.default_rng(int(rng_seed) + 1_000_003)

    rows: list[dict[str, Any]] = []
    conservation_checks = 0
    total_rollouts = 0
    total_worlds = int(m_sel) + int(m_eval) + 1
    t0 = time.perf_counter()

    # Process CF items in bounded batches of 64 states (~1,500 branches max in RAM at once -> < 250 MB)
    state_batch_sz = 64
    for s_b0 in range(0, len(cf_items), state_batch_sz):
        sub_items = cf_items[s_b0 : s_b0 + state_batch_sz]
        branches: list[Any] = []
        branch_pols: list[list[str]] = []
        job_meta: list[dict[str, Any]] = []

        for item in sub_items:
            snap = item["snap"]
            orig_hand0 = snap.hands_54()[0].copy()
            orig_pub = tuple(int(x) for x in snap.public_counts)
            cands = item["cand_idxs"]
            pols = item["pols"]

            sel_seeds = [int(rng_sel.integers(1, (1 << 62) - 1)) for _ in range(int(m_sel))]
            eval_seeds = [int(rng_eval.integers(1, (1 << 62) - 1)) for _ in range(int(m_eval))]
            while set(sel_seeds) & set(eval_seeds):
                eval_seeds = [int(rng_eval.integers(1, (1 << 62) - 1)) for _ in range(int(m_eval))]

            all_world_specs: list[tuple[str, int | None]] = (
                [("sel", s) for s in sel_seeds]
                + [("eval", s) for s in eval_seeds]
                + [("true", None)]
            )
            start_idx = len(branches)
            cons_ok = True
            for w_kind, w_seed in all_world_specs:
                wt = snap.clone()
                if w_seed is not None:
                    wt.redeal_hidden_hands(0, w_seed)
                    ok1 = bool(verify_table_108_conservation(wt))
                    ok2 = bool(np.array_equal(wt.hands_54()[0], orig_hand0))
                    ok3 = tuple(int(x) for x in wt.public_counts) == orig_pub
                    if not (ok1 and ok2 and ok3):
                        cons_ok = False
                        raise RuntimeError(
                            f"Redeal conservation failed on {item['state_uid']} ({w_kind}, seed={w_seed})"
                        )
                    conservation_checks += 1
                for ci in cands:
                    bt = wt.clone()
                    bt.step(int(ci))
                    branches.append(bt)
                    branch_pols.append(pols)

            job_meta.append(
                {
                    "item": item,
                    "start_idx": start_idx,
                    "kc": len(cands),
                    "sel_seeds": sel_seeds,
                    "eval_seeds": eval_seeds,
                    "conservation_ok": int(cons_ok),
                }
            )
            # Release snapshot once expanded
            item["snap"] = None

        total_rollouts += len(branches)
        run_batched_policy_tables_v5(
            branches,
            branch_pols,
            models,
            device=device,
            amp_dtype=amp_dtype,
            chunk_size=chunk_size,
        )

        for jm in job_meta:
            item = jm["item"]
            kc = jm["kc"]
            s0 = jm["start_idx"]
            g_mat = np.empty((total_worlds, kc), dtype=np.float64)
            for w in range(total_worlds):
                for c_i in range(kc):
                    bt = branches[s0 + w * kc + c_i]
                    if not bool(bt.done):
                        raise RuntimeError(f"CF rollout did not finish for {item['state_uid']}")
                    g_mat[w, c_i] = float(bt.bean_mult[0])

            g_sel = g_mat[:m_sel, :]
            g_eval = g_mat[m_sel : m_sel + m_eval, :]
            g_true = g_mat[m_sel + m_eval, :]

            sel_means = g_sel.mean(axis=0)
            eval_means = g_eval.mean(axis=0)
            eval_dl = (g_eval == -4.0).mean(axis=0)

            alt_rel_best = int(np.argmax(sel_means[1:])) + 1
            rows.append(
                {
                    "state_uid": item["state_uid"],
                    "direction": item["direction"],
                    "deal_idx": item["deal_idx"],
                    "shift": item["shift"],
                    "hero": item["hero"],
                    "partner": item["partner"],
                    "cell_id": item["cell_id"],
                    "self_tier": item["self_tier"],
                    "partner_tier": item["partner_tier"],
                    "phase": item["phase"],
                    "is_free_lead": item["is_free_lead"],
                    "my_rem": item["my_rem"],
                    "partner_rem": item["partner_rem"],
                    "min_opp_rem": item["min_opp_rem"],
                    "ctrl_rel": item["ctrl_rel"],
                    "partner_in_ctrl": item["partner_in_ctrl"],
                    "top1_kind": item["top1_kind"],
                    "top1_bomb_tier": item["top1_bomb_tier"],
                    "top1_p": item["top1_p"],
                    "m4_pass_top1_lt_097": item["m4_pass_top1_lt_097"],
                    "m4_has_best_alt": item["m4_has_best_alt"],
                    "n_cands": kc,
                    "cand_labels": "|".join(item["cand_labels"]),
                    "sel_best_alt_label": item["cand_labels"][alt_rel_best],
                    "sel_g_top1": round(float(sel_means[0]), 5),
                    "sel_g_best_alt": round(float(sel_means[alt_rel_best]), 5),
                    "sel_delta_g": round(float(sel_means[alt_rel_best] - sel_means[0]), 5),
                    "eval_g_top1": round(float(eval_means[0]), 5),
                    "eval_g_best_alt": round(float(eval_means[alt_rel_best]), 5),
                    "eval_delta_g": round(float(eval_means[alt_rel_best] - eval_means[0]), 5),
                    "eval_dl_top1": round(float(eval_dl[0]), 5),
                    "eval_dl_best_alt": round(float(eval_dl[alt_rel_best]), 5),
                    "eval_delta_dl": round(float(eval_dl[alt_rel_best] - eval_dl[0]), 5),
                    "true_g_top1": round(float(g_true[0]), 5),
                    "true_g_best_alt": round(float(g_true[alt_rel_best]), 5),
                    "true_delta_g": round(float(g_true[alt_rel_best] - g_true[0]), 5),
                    "sel_seeds": ";".join(str(x) for x in jm["sel_seeds"]),
                    "eval_seeds": ";".join(str(x) for x in jm["eval_seeds"]),
                    "conservation_ok": jm["conservation_ok"],
                }
            )
        del branches, branch_pols, job_meta
        gc.collect()

    elapsed_s = time.perf_counter() - t0
    stats = {
        "n_states": len(cf_items),
        "n_rollouts": total_rollouts,
        "elapsed_s": round(elapsed_s, 2),
        "rollouts_per_s": round(total_rollouts / max(1e-6, elapsed_s), 2),
        "conservation_checks": conservation_checks,
        "m_sel": int(m_sel),
        "m_eval": int(m_eval),
    }
    return rows, stats


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def build_summary(
    game_rows: list[dict[str, Any]],
    bomb_acc: BombLayersAccumulator,
    cf_rows: list[dict[str, Any]],
    n_deals: int,
    partners: list[str],
) -> dict[str, Any]:
    by_key: dict[tuple[str, str, int, int], dict[str, Any]] = {}
    for r in game_rows:
        by_key[(r["hero"], r["partner"], int(r["deal_idx"]), int(r["shift"]))] = r

    def _summarize_slice(partner: str, cell_filter: set[str] | None) -> dict[str, Any]:
        d_ids: list[int] = []
        v_g: list[float] = []
        a_g: list[float] = []
        dg_list: list[float] = []
        v_dw: list[float] = []
        a_dw: list[float] = []
        v_dl: list[float] = []
        a_dl: list[float] = []
        d_net_u: list[float] = []
        d_net_c: list[float] = []
        d_net_s1: list[float] = []
        d_net_sym: list[float] = []
        v_net_u: list[float] = []
        a_net_u: list[float] = []
        v_opp1_g2: list[int] = []
        a_opp1_g2: list[int] = []
        cap_hits_v = 0
        cap_hits_a = 0
        for d in range(n_deals):
            for sh in range(4):
                rv = by_key[("v51", partner, d, sh)]
                ra = by_key[("a100", partner, d, sh)]
                if cell_filter is not None and rv["cell_id"] not in cell_filter:
                    continue
                d_ids.append(d)
                v_g.append(float(rv["g"]))
                a_g.append(float(ra["g"]))
                dg_list.append(float(rv["g"]) - float(ra["g"]))
                v_dw.append(float(rv["dw"]))
                a_dw.append(float(ra["dw"]))
                v_dl.append(float(rv["dl"]))
                a_dl.append(float(ra["dl"]))
                v_net_u.append(float(rv["net_uncapped"]))
                a_net_u.append(float(ra["net_uncapped"]))
                d_net_u.append(float(rv["net_uncapped"]) - float(ra["net_uncapped"]))
                d_net_c.append(float(rv["net_capped"]) - float(ra["net_capped"]))
                d_net_s1.append(float(rv["net_s1_uncapped"]) - float(ra["net_s1_uncapped"]))
                d_net_sym.append(float(rv["net_sym2x"]) - float(ra["net_sym2x"]))
                if int(rv["opp1_grab2"]) >= 0:
                    v_opp1_g2.append(int(rv["opp1_grab2"]))
                if int(ra["opp1_grab2"]) >= 0:
                    a_opp1_g2.append(int(ra["opp1_grab2"]))
                cap_hits_v += int(rv["cap_hit"])
                cap_hits_a += int(ra["cap_hit"])
        return {
            "n_rotations": len(d_ids),
            "n_deals": len(set(d_ids)),
            "v51_ev": _clustered_mean_ci(d_ids, v_g),
            "a100_ev": _clustered_mean_ci(d_ids, a_g),
            "delta_ev_v51_minus_a100": _clustered_mean_ci(d_ids, dg_list),
            "v51_dw_pct": round(float(np.mean(v_dw) * 100.0), 2) if v_dw else None,
            "a100_dw_pct": round(float(np.mean(a_dw) * 100.0), 2) if a_dw else None,
            "v51_dl_pct": round(float(np.mean(v_dl) * 100.0), 2) if v_dl else None,
            "a100_dl_pct": round(float(np.mean(a_dl) * 100.0), 2) if a_dl else None,
            "v51_opp1_grab2_pct": round(float(np.mean(v_opp1_g2) * 100.0), 2) if v_opp1_g2 else None,
            "a100_opp1_grab2_pct": round(float(np.mean(a_opp1_g2) * 100.0), 2) if a_opp1_g2 else None,
            "v51_net_uncapped": _clustered_mean_ci(d_ids, v_net_u),
            "a100_net_uncapped": _clustered_mean_ci(d_ids, a_net_u),
            "delta_net_uncapped_SMdG": _clustered_mean_ci(d_ids, d_net_u),
            "delta_net_capped_17_5B": _clustered_mean_ci(d_ids, d_net_c),
            "delta_net_S1_MdG": _clustered_mean_ci(d_ids, d_net_s1),
            "delta_net_sym2x": _clustered_mean_ci(d_ids, d_net_sym),
            "cap_hits": {"v51": cap_hits_v, "a100": cap_hits_a},
        }

    partner_summary: dict[str, Any] = {}
    for partner in partners:
        partner_summary[partner] = {
            "global": _summarize_slice(partner, None),
            "partner_weak_all": _summarize_slice(partner, {"S1", "S4", "S7"}),
            "partner_mid_all": _summarize_slice(partner, {"S2", "S5", "S8"}),
            "partner_strong_all": _summarize_slice(partner, {"S3", "S6", "S9"}),
            "cells": {cid: _summarize_slice(partner, {cid}) for cid in CELL_NAMES},
        }

    did_slices: dict[str, Any] = {}
    if "hco_avg" in partners and "v46" in partners:
        for label, cfilt in (
            ("global", None),
            ("partner_weak_all", {"S1", "S4", "S7"}),
            ("S1_weak_weak", {"S1"}),
            ("S4_mid_weak", {"S4"}),
            ("S7_strong_weak", {"S7"}),
        ):
            d_ids_did: list[int] = []
            vals_did: list[float] = []
            for d in range(n_deals):
                for sh in range(4):
                    rv_avg = by_key[("v51", "hco_avg", d, sh)]
                    ra_avg = by_key[("a100", "hco_avg", d, sh)]
                    rv_v46 = by_key[("v51", "v46", d, sh)]
                    ra_v46 = by_key[("a100", "v46", d, sh)]
                    if cfilt is not None and rv_avg["cell_id"] not in cfilt:
                        continue
                    d_ids_did.append(d)
                    vals_did.append(
                        (float(rv_v46["g"]) - float(ra_v46["g"]))
                        - (float(rv_avg["g"]) - float(ra_avg["g"]))
                    )
            did_slices[label] = _clustered_mean_ci(d_ids_did, vals_did)

    parity_summary, bomb_summary = bomb_acc.to_summary(partners)

    cf_summary: dict[str, Any] = {}
    for direction in ("under_bomb", "over_bomb"):
        for partner in ["all"] + partners:
            sub = [
                r
                for r in cf_rows
                if r["direction"] == direction and (partner == "all" or r["partner"] == partner)
            ]
            if not sub:
                continue
            d_ids_all = [int(r["deal_idx"]) for r in sub]
            by_tau: dict[str, Any] = {}
            for tau in (0.0, 0.15, 0.30, 0.60):
                ov_mask = [float(r["sel_delta_g"]) > tau for r in sub]
                all_eval_dg = [float(r["eval_delta_g"]) if m else 0.0 for r, m in zip(sub, ov_mask)]
                all_eval_ddl = [float(r["eval_delta_dl"]) if m else 0.0 for r, m in zip(sub, ov_mask)]
                all_true_dg = [float(r["true_delta_g"]) if m else 0.0 for r, m in zip(sub, ov_mask)]
                ov_dids = [int(r["deal_idx"]) for r, m in zip(sub, ov_mask) if m]
                ov_eval_dg = [float(r["eval_delta_g"]) for r, m in zip(sub, ov_mask) if m]
                ov_sel_dg = [float(r["sel_delta_g"]) for r, m in zip(sub, ov_mask) if m]
                ov_true_dg = [float(r["true_delta_g"]) for r, m in zip(sub, ov_mask) if m]
                ov_eval_ddl = [float(r["eval_delta_dl"]) for r, m in zip(sub, ov_mask) if m]
                by_tau[f"tau_{tau:.2f}"] = {
                    "n_total": len(sub),
                    "n_override": len(ov_dids),
                    "override_rate_pct": round(len(ov_dids) / max(1, len(sub)) * 100.0, 2),
                    "all_states_eval_delta_g": _clustered_mean_ci(d_ids_all, all_eval_dg),
                    "all_states_eval_delta_dl": _clustered_mean_ci(d_ids_all, all_eval_ddl),
                    "all_states_true_ref_delta_g": _clustered_mean_ci(d_ids_all, all_true_dg),
                    "override_only_sel_delta_g_biased_ref": _clustered_mean_ci(ov_dids, ov_sel_dg),
                    "override_only_eval_delta_g": _clustered_mean_ci(ov_dids, ov_eval_dg),
                    "override_only_eval_delta_dl": _clustered_mean_ci(ov_dids, ov_eval_ddl),
                    "override_only_true_ref_delta_g": _clustered_mean_ci(ov_dids, ov_true_dg),
                }
            cf_summary[f"{direction}_{partner}"] = {
                "n_states": len(sub),
                "n_deals": len(set(d_ids_all)),
                "m4_filtered_ge_097_n": sum(1 for r in sub if int(r["m4_pass_top1_lt_097"]) == 0),
                "m4_missing_best_alt_n": sum(1 for r in sub if int(r["m4_has_best_alt"]) == 0),
                "mean_eval_g0": round(float(np.mean([float(r["eval_g_top1"]) for r in sub])), 4),
                "mean_true_g0": round(float(np.mean([float(r["true_g_top1"]) for r in sub])), 4),
                "redeal_optimism_gap_g0": round(
                    float(np.mean([float(r["eval_g_top1"]) - float(r["true_g_top1"]) for r in sub])), 4
                ),
                "by_threshold": by_tau,
            }

    return {
        "weak_partner_9x2": partner_summary,
        "partner_sensitivity_did_v46_minus_hco_avg": did_slices,
        "phase3_feature_encoding_parity": parity_summary,
        "bomb_layers_1_to_3": bomb_summary,
        "bomb_layer4_split_world_cf": cf_summary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only 9x2 Weak-Partner & 4-Layer Bidirectional Bomb Diagnostic Suite."
    )
    parser.add_argument("--preset", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--seed-base", type=int, default=0)
    parser.add_argument("--n-deals", type=int, default=0)
    parser.add_argument("--block-deals", type=int, default=250, help="Deals per memory-bounded block.")
    parser.add_argument("--partners", type=str, default="hco_avg,v46", help="Comma-separated partner keys.")
    parser.add_argument("--cf-max-under", type=int, default=0)
    parser.add_argument("--cf-max-over", type=int, default=0)
    parser.add_argument("--cf-m-sel", type=int, default=4)
    parser.add_argument("--cf-m-eval", type=int, default=4)
    parser.add_argument("--skip-cf", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--amp-dtype", type=str, default="fp16")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args(argv)

    if args.preset == "smoke":
        seed_base = args.seed_base or 610_010_000
        n_deals = args.n_deals or 50
        cf_max_under = args.cf_max_under or 60
        cf_max_over = args.cf_max_over or 60
    else:
        seed_base = args.seed_base or 610_000_000
        n_deals = args.n_deals or 2000
        cf_max_under = args.cf_max_under or 250
        cf_max_over = args.cf_max_over or 250

    partners = [p.strip() for p in args.partners.split(",") if p.strip()]
    for p in partners:
        if p not in ("hco_avg", "v46"):
            raise ValueError(f"Unsupported partner key {p!r}")

    _guard_seed_range(seed_base, n_deals)

    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else (_THIS_FILE.parent / f"out_{args.preset}_{seed_base}_{n_deals}").resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    ckpts = {
        "v51": DEFAULT_V51_CKPT.resolve(strict=True),
        "a100": ev.DEFAULT_A100_CKPT.resolve(strict=True),
        "v46": ev.DEFAULT_V46_CKPT.resolve(strict=True),
        "hco_avg": ev.DEFAULT_HCO_AVG_CKPT.resolve(strict=True),
        "hco_win": ev.DEFAULT_HCO_WIN_CKPT.resolve(strict=True),
    }
    sha_map = {k: ev._file_sha256(p) for k, p in ckpts.items()}
    sha_map["eval_acceptance_py"] = ev._file_sha256(Path(ev.__file__).resolve())
    sha_map["run_diag_610m_py"] = ev._file_sha256(_THIS_FILE)

    print(
        f"[DIAG-610M] preset={args.preset} seed_base={seed_base} n_deals={n_deals} "
        f"block_deals={args.block_deals} partners={partners} device={device} amp={args.amp_dtype} out={out_dir}",
        flush=True,
    )

    t_start = time.perf_counter()
    v51_net, _ = load_deploy_checkpoint(ckpts["v51"], map_location=device)
    a100_net, _ = load_deploy_checkpoint(ckpts["a100"], map_location=device)
    v46_net, _ = load_v46_adapter(ckpts["v46"], map_location=device)
    avg_net, _ = load_deploy_checkpoint(ckpts["hco_avg"], map_location=device)
    win_net, _ = load_deploy_checkpoint(ckpts["hco_win"], map_location=device)
    for m in (v51_net, a100_net, v46_net, avg_net, win_net):
        m.eval()
    models = {"v51": v51_net, "a100": a100_net, "v46": v46_net, "hco_avg": avg_net, "hco_win": win_net}

    deals = make_deals_v5(seed_base, n_deals)
    for i, d in enumerate(deals):
        if not np.all(np.bincount(d["dealt"].ravel(), minlength=54) == 2):
            raise RuntimeError(f"108-card conservation violated in generated deal {i} (seed={seed_base+i})")
    deal_manifest_sha = hashlib.sha256(b"".join(_deal_digest(d) for d in deals)).hexdigest()
    deal_strengths = np.stack([ev._deal_strengths_4(d) for d in deals], axis=0)

    # Stream games.csv and bomb_states.csv block-by-block to keep RAM < 500 MB
    all_games: list[dict[str, Any]] = []  # <= 32,000 tiny dicts (~25 MB)
    bomb_acc = BombLayersAccumulator()
    matchup_timings: dict[str, Any] = {}
    cf_selected_all: list[dict[str, Any]] = []
    rng_sample = np.random.default_rng(seed_base + 77_777)

    matchups = [(h, p, "v46") for p in partners for h in ("v51", "a100")]
    block_sz = max(1, int(args.block_deals))
    n_blocks = int(math.ceil(n_deals / float(block_sz)))

    with (
        (out_dir / "games.csv").open("w", encoding="utf-8", newline="") as g_fh,
        (out_dir / "bomb_states.csv").open("w", encoding="utf-8", newline="") as b_fh,
    ):
        g_writer = csv.DictWriter(g_fh, fieldnames=GAME_FIELDS)
        b_writer = csv.DictWriter(b_fh, fieldnames=BOMB_FIELDS)
        g_writer.writeheader()
        b_writer.writeheader()

        for hero_k, part_k, opp_k in matchups:
            tag = f"{hero_k}+{part_k}_vs_{opp_k}"
            reservoir = (
                StratifiedCFReservoir(cf_max_under, cf_max_over, rng_sample)
                if (hero_k == "v51" and not args.skip_cf)
                else None
            )
            m_elapsed = 0.0
            m_games = 0
            m_bombs = 0
            for blk in range(n_blocks):
                d0 = blk * block_sz
                d1 = min(n_deals, d0 + block_sz)
                g_rows, b_rows, el_s = run_matchup_block(
                    cpp,
                    hero_k,
                    part_k,
                    opp_k,
                    deals[d0:d1],
                    deal_strengths[d0:d1],
                    d0,
                    seed_base,
                    models,
                    div1_net=v46_net,
                    div2_net=win_net,
                    cf_reservoir=reservoir,
                    device=device,
                    amp_dtype=args.amp_dtype,
                    chunk_size=args.chunk_size,
                )
                g_writer.writerows(g_rows)
                b_writer.writerows(b_rows)
                all_games.extend(g_rows)
                for br in b_rows:
                    bomb_acc.add_row(br)
                m_elapsed += el_s
                m_games += len(g_rows)
                m_bombs += len(b_rows)
                del g_rows, b_rows
                gc.collect()
                if n_blocks > 1:
                    print(
                        f"    [{tag:22s}] block {blk+1}/{n_blocks} ({d1}/{n_deals} deals) "
                        f"cum={m_elapsed:6.1f}s ({m_games/max(1e-6, m_elapsed):5.1f} g/s)",
                        flush=True,
                    )
            g_fh.flush()
            b_fh.flush()

            matchup_timings[tag] = {
                "n_games": m_games,
                "elapsed_s": round(m_elapsed, 2),
                "games_per_s": round(m_games / max(1e-6, m_elapsed), 2),
                "bomb_legal_turns": m_bombs,
            }
            print(
                f"  [MATCHUP {tag:22s}] {m_games:5d} games in {m_elapsed:6.2f}s "
                f"({m_games/max(1e-6, m_elapsed):5.1f} g/s) | bomb_turns={m_bombs}",
                flush=True,
            )
            if reservoir is not None:
                u_sel = reservoir.finalize("under_bomb")
                o_sel = reservoir.finalize("over_bomb")
                cf_selected_all.extend(u_sel)
                cf_selected_all.extend(o_sel)
                print(
                    f"    -> CF reservoir for {tag}: under={len(u_sel)}/{reservoir.total_seen('under_bomb')}, "
                    f"over={len(o_sel)}/{reservoir.total_seen('over_bomb')}",
                    flush=True,
                )
                del reservoir
                gc.collect()

    cf_rows: list[dict[str, Any]] = []
    cf_stats: dict[str, Any] = {"skipped": bool(args.skip_cf)}
    if not args.skip_cf and cf_selected_all:
        print(
            f"[LAYER-4 CF] Running Split-World (m_sel={args.cf_m_sel}, m_eval={args.cf_m_eval}, +1 true ref) "
            f"on {len(cf_selected_all)} bidirectional bomb states...",
            flush=True,
        )
        cf_rows, cf_stats = run_split_world_cf(
            cf_selected_all,
            models,
            m_sel=args.cf_m_sel,
            m_eval=args.cf_m_eval,
            rng_seed=seed_base + 999_999,
            device=device,
            amp_dtype=args.amp_dtype,
            chunk_size=args.chunk_size,
        )
        print(
            f"  [LAYER-4 CF DONE] {cf_stats['n_rollouts']} rollouts in {cf_stats['elapsed_s']}s "
            f"({cf_stats['rollouts_per_s']} r/s) | conservation_checks={cf_stats['conservation_checks']}",
            flush=True,
        )

    _write_csv(out_dir / "cf_bidirectional.csv", cf_rows)

    summary = build_summary(all_games, bomb_acc, cf_rows, n_deals, partners)
    total_elapsed = round(time.perf_counter() - t_start, 2)
    total_games = len(all_games)
    play_elapsed = sum(m["elapsed_s"] for m in matchup_timings.values())
    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "preset": args.preset,
        "seed_base": seed_base,
        "seed_end": seed_base + n_deals - 1,
        "n_deals": n_deals,
        "block_deals": block_sz,
        "partners": partners,
        "n_games": total_games,
        "deal_manifest_sha256": deal_manifest_sha,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "torch_version": torch.__version__,
        "amp_dtype": args.amp_dtype,
        "chunk_size": args.chunk_size,
        "sha256": sha_map,
        "matchup_timings": matchup_timings,
        "play_elapsed_s": round(play_elapsed, 2),
        "play_games_per_s": round(total_games / max(1e-6, play_elapsed), 2),
        "cf_stats": cf_stats,
        "total_elapsed_s": total_elapsed,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[DONE] Saved outputs to {out_dir} (total {total_elapsed}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
