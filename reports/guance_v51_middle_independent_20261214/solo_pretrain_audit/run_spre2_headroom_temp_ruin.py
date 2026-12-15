"""S-Pre2: Solo 4-Hero Headroom Matrix + hco_avg Temperature Calibration + Bankroll Ruin Sim.

Parts:
  2A. 4-Hero Solo Headroom Matrix on 610M deals (a100, v51, v46, hco_win across
      pAvg_oV46 [N=1000], pV46_oV46 [N=500/1000], pAvg_oAvg [N=500], pWin_oWin [N=500]),
      reusing verified 610M/games.csv for a100/v51 on pAvg_oV46 & pV46_oV46 and running
      fresh GPU rollouts for all remaining cells with exact 3-column economic metrics.
  2B. hco_avg Temperature Calibration (T in {0.0, 0.25, 0.45, 0.70}) comparing:
      (i)  hco_avg(T)+hco_avg(T) vs v46+v46 (N=500, 2 rots = 1,000 games/T)
      (ii) a100+hco_avg(T) vs v46+v46 (N=300, 4 rots = 1,200 games/T)
      against 121 real classic_middle human replays from guance.db (strictly read-only).
  2C. Middle-Room Bankroll Ruin / Entry-Floor Breach Monte Carlo (50,000 paths x 50/100 games)
      plus exact required Delta_G for breakeven and <10% 100-game breach risk.

Strictly read-only on business code, model weights, guance.db, and sealed 700M final deals.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[3]
_V5_ROOT = _REPO_ROOT / "versions" / "v5"
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_DIM,
    ACTION_OFFSET_KIND_OH,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_BOMB_IDX,
    KIND_FOUR_KINGS_IDX,
    KIND_PAIR_IDX,
    KIND_PASS_IDX,
    KIND_SINGLE_IDX,
    KIND_STRAIGHT_FLUSH_IDX,
    KIND_STRAIGHT_IDX,
    KIND_STRAIGHT_PAIR_IDX,
    KIND_STRAIGHT_TRIPLE_IDX,
    KIND_TRIPLE_IDX,
    KIND_TRIPLE_PLUS_IDX,
    STATE_DIM,
)
from DanKS_v5.model.amp_utils import resolve_amp_config  # noqa: E402
from DanKS_v5.model.network import load_deploy_checkpoint  # noqa: E402
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402
from DanKS_v5.rl.pareto_gate import (  # noqa: E402
    _iter_token_bounded_chunks,
    make_deals_v5,
)

DEFAULT_V51_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
DIAG_610M_GAMES = _REPO_ROOT / "reports/guance_v51_middle_independent_20261214/diag_610m/out_formal_610000000_2000/games.csv"
EXP_620M_GAMES = _REPO_ROOT / "reports/guance_v51_middle_independent_20261214/exp_bomb_620m/out_formal_620000000_2000/games.csv"
GUANCE_DB_URI = "file:///D:/project/guance/local_data/data/guance.db?mode=ro"
GUANCE_REPLAY_ROOT = Path(r"D:\project\guance\local_data\replays")

BOMB_SET = {KIND_BOMB_IDX, KIND_STRAIGHT_FLUSH_IDX, KIND_FOUR_KINGS_IDX}
MIDDLE_FEE = 0.15
ENTRY_FEE = 0.10
MIDDLE_CAP_B = 17.5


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
            raise ValueError(f"REFUSED: seed range [{lo}, {hi}] overlaps forbidden domain {name}!")


def _ci_deal(vals_by_deal: np.ndarray) -> dict[str, Any]:
    n = int(len(vals_by_deal))
    mu = float(np.mean(vals_by_deal))
    sd = float(np.std(vals_by_deal, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    return {
        "n_deals": n,
        "mean": round(mu, 5),
        "se": round(se, 5),
        "ci95": [round(mu - 1.96 * se, 5), round(mu + 1.96 * se, 5)],
    }


def _compute_econ_summary(
    g_mat: np.ndarray,
    deal_strengths: np.ndarray,
    shifts: tuple[int, ...],
    eval_seats: tuple[int, ...] = (0,),
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute exact 3-column economics + Cov(M,G) decomposition + per-game net arrays."""
    n_deals, n_rot = g_mat.shape
    deal_ev = g_mat.mean(axis=1)
    deal_wr = (g_mat > 0).mean(axis=1) * 100.0
    dw_pct = float((g_mat == 4).mean() * 100.0)
    dl_pct = float((g_mat == -4).mean() * 100.0)

    out_deal = {
        "entry_sym_2x": np.empty(n_deals, dtype=np.float64),
        "middle_sym_2x": np.empty(n_deals, dtype=np.float64),
        "middle_2x4x_uncapped": np.empty(n_deals, dtype=np.float64),
        "middle_2x4x_cap17_5": np.empty(n_deals, dtype=np.float64),
        "middle_2x4x_s1": np.empty(n_deals, dtype=np.float64),
    }
    flat_mid_cap: list[float] = []
    flat_mid_unc: list[float] = []
    flat_mid_sym: list[float] = []
    flat_g: list[float] = []
    flat_m: list[float] = []
    flat_s: list[float] = []

    for i in range(n_deals):
        bstr = deal_strengths[i]
        acc = {k: [] for k in out_deal}
        for r_idx, sh in enumerate(shifts):
            sstr = np.array([bstr[(s + 4 - sh) % 4] for s in range(4)], dtype=np.float64)
            g = float(g_mat[i, r_idx])
            v_es, v_ms, v_mu, v_mc, v_s1 = [], [], [], [], []
            for seat in eval_seats:
                ms_sym, mo_sym = ev._mult_for_scenario(sstr, "sym_sel_2x", seat)
                ms_mid, mo_mid = ev._mult_for_scenario(sstr, "middle_opp_2x4x", seat)
                raw_mid = ms_mid * mo_mid * g
                cap_mid = max(-MIDDLE_CAP_B, min(MIDDLE_CAP_B, raw_mid))
                v_es.append(ms_sym * mo_sym * g - ENTRY_FEE)
                v_ms.append(ms_sym * mo_sym * g - MIDDLE_FEE)
                v_mu.append(raw_mid - MIDDLE_FEE)
                v_mc.append(cap_mid - MIDDLE_FEE)
                v_s1.append(mo_mid * g - MIDDLE_FEE)
                if seat == eval_seats[0]:
                    flat_mid_cap.append(cap_mid - MIDDLE_FEE)
                    flat_mid_unc.append(raw_mid - MIDDLE_FEE)
                    flat_mid_sym.append(ms_sym * mo_sym * g - MIDDLE_FEE)
                    flat_g.append(g)
                    flat_m.append(mo_mid)
                    flat_s.append(ms_mid)
            acc["entry_sym_2x"].append(float(np.mean(v_es)))
            acc["middle_sym_2x"].append(float(np.mean(v_ms)))
            acc["middle_2x4x_uncapped"].append(float(np.mean(v_mu)))
            acc["middle_2x4x_cap17_5"].append(float(np.mean(v_mc)))
            acc["middle_2x4x_s1"].append(float(np.mean(v_s1)))
        for k in out_deal:
            out_deal[k][i] = float(np.mean(acc[k]))

    g_arr = np.array(flat_g, dtype=np.float64)
    m_arr = np.array(flat_m, dtype=np.float64)
    s_arr = np.array(flat_s, dtype=np.float64)
    eg = float(g_arr.mean())
    em = float(m_arr.mean())
    cov_mg = float(np.mean((m_arr - em) * (g_arr - eg)))
    opp_dbl_contrib = float(np.mean((m_arr - 1.0) * g_arr))
    self_dbl_contrib = float(np.mean((s_arr - 1.0) * m_arr * g_arr))

    summary = {
        "n_deals": n_deals,
        "n_games": n_deals * n_rot,
        "ev": _ci_deal(deal_ev),
        "wr_pct": _ci_deal(deal_wr),
        "dw_pct": round(dw_pct, 2),
        "dl_pct": round(dl_pct, 2),
        "econ": {k: _ci_deal(v) for k, v in out_deal.items()},
        "decomp_middle_2x4x": {
            "E_G": round(eg, 5),
            "E_M": round(em, 5),
            "E_SM": round(float(np.mean(s_arr * m_arr)), 5),
            "opp_dbl_E_Mminus1_G": round(opp_dbl_contrib, 5),
            "cov_M_G": round(cov_mg, 5),
            "self_dbl_E_Sminus1_MG": round(self_dbl_contrib, 5),
            "fee": -MIDDLE_FEE,
        },
        "tail_net_le_neg8B_pct": round(100.0 * float(np.mean(np.array(flat_mid_cap) <= -8.0)), 2),
    }
    raw_arrays = {
        "deal_ev": deal_ev,
        "flat_g": g_arr,
        "flat_s": s_arr,
        "flat_m": m_arr,
        "flat_mid_cap": np.array(flat_mid_cap, dtype=np.float64),
        "flat_mid_unc": np.array(flat_mid_unc, dtype=np.float64),
        "flat_mid_sym": np.array(flat_mid_sym, dtype=np.float64),
    }
    return summary, raw_arrays


def _run_batched_matchup(
    cpp: Any,
    pol_seats: list[str],
    seat_temps: list[float],
    deals: list[dict[str, Any]],
    shifts: tuple[int, ...],
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str,
    chunk_size: int = 128,
    block_deals: int = 250,
    max_action_tokens: int = 16384,
    track_seats: tuple[int, ...] = (),
    rng_seed: int = 20261214,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Memory-bounded batched runner supporting per-seat temperature & behavioral telemetry."""
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    n_deals = len(deals)
    n_rot = len(shifts)
    g_mat = np.empty((n_deals, n_rot), dtype=np.float64)
    beh = Counter()
    ent_sum = 0.0
    ent_n = 0
    top1_agree = 0
    top1_n = 0
    rng = np.random.default_rng(rng_seed)

    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    track_set = set(track_seats)

    for b0 in range(0, n_deals, int(block_deals)):
        b1 = min(n_deals, b0 + int(block_deals))
        tables = []
        meta_idx = []
        for di in range(b0, b1):
            d = deals[di]
            for r_idx, sh in enumerate(shifts):
                t = cpp.FastTable(512)
                t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], sh)
                tables.append(t)
                meta_idx.append((di, r_idx))

        active = list(range(len(tables)))
        while active:
            by_key: dict[tuple[str, float], list[int]] = {}
            next_active: list[int] = []
            for idx in active:
                t = tables[idx]
                while (not t.done) and int(t.num_legal_actions) == 1:
                    s = int(t.current_seat)
                    if s in track_set:
                        am1 = np.empty((1, ACTION_DIM), dtype=np.float32)
                        t.encode_actions_into(s, am1)
                        k0 = int(np.argmax(am1[0, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))
                        is_fl = bool(t.is_free_lead)
                        gpos = int(t.trick_greater_pos)
                        ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - s) % 4)
                        beh["turns"] += 1
                        if is_fl:
                            beh["fl"] += 1
                            beh[f"fl_k_{k0}"] += 1
                        else:
                            beh["fol"] += 1
                            if k0 == KIND_PASS_IDX:
                                beh["fol_pass"] += 1
                            elif ctrl_rel == 2:
                                beh["override_partner"] += 1
                        if k0 in BOMB_SET:
                            beh["bombs"] += 1
                    t.step(0)
                if not t.done:
                    s = int(t.current_seat)
                    by_key.setdefault((pol_seats[s], float(seat_temps[s])), []).append(idx)
                    next_active.append(idx)

            if not next_active:
                break

            for (m_key, temp), idxs in by_key.items():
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

                    for bi, tid in enumerate(chunk_ids):
                        t = tables[tid]
                        s = int(t.current_seat)
                        a0, a1 = int(offs[bi]), int(offs[bi + 1])
                        lg_m = lg_all[a0:a1]
                        greedy_idx = int(np.argmax(lg_m))
                        if temp <= 1e-6:
                            chosen = greedy_idx
                            if s in track_set:
                                top1_agree += 1
                                top1_n += 1
                                z = lg_m - float(lg_m.max())
                                p1 = np.exp(z)
                                p1 /= float(p1.sum())
                                ent_sum += float(-np.sum(p1 * np.log(np.clip(p1, 1e-12, 1.0))))
                                ent_n += 1
                        else:
                            z = (lg_m - float(lg_m.max())) / temp
                            probs = np.exp(z)
                            probs /= float(probs.sum())
                            chosen = int(rng.choice(len(probs), p=probs))
                            if s in track_set:
                                top1_agree += int(chosen == greedy_idx)
                                top1_n += 1
                                ent_sum += float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
                                ent_n += 1

                        if s in track_set:
                            am_i = am_buf[a0:a1]
                            k = int(np.argmax(am_i[chosen, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))
                            is_fl = bool(t.is_free_lead)
                            gpos = int(t.trick_greater_pos)
                            ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - s) % 4)
                            beh["turns"] += 1
                            if is_fl:
                                beh["fl"] += 1
                                beh[f"fl_k_{k}"] += 1
                            else:
                                beh["fol"] += 1
                                if k == KIND_PASS_IDX:
                                    beh["fol_pass"] += 1
                                elif ctrl_rel == 2:
                                    beh["override_partner"] += 1
                            if k in BOMB_SET:
                                beh["bombs"] += 1
                        t.step(chosen)

            active = [i for i in next_active if not tables[i].done]

        for idx, (di, r_idx) in enumerate(meta_idx):
            assert bool(tables[idx].done), f"Unsettled game di={di} r={r_idx}"
            g_mat[di, r_idx] = float(tables[idx].bean_mult[0])
        del tables
        gc.collect()

    n_player_games = max(1, n_deals * n_rot * max(1, len(track_set)))
    fl = max(1, beh["fl"])
    fol = max(1, beh["fol"])
    beh_summary = {
        "n_player_games": n_player_games,
        "turns_per_player_game": round(beh["turns"] / n_player_games, 2),
        "fol_pass_pct": round(100.0 * beh["fol_pass"] / fol, 2),
        "override_partner_pct": round(100.0 * beh["override_partner"] / fol, 2),
        "bombs_per_player_game": round(beh["bombs"] / n_player_games, 3),
        "fl_single_pct": round(100.0 * beh[f"fl_k_{KIND_SINGLE_IDX}"] / fl, 2),
        "fl_pair_pct": round(100.0 * beh[f"fl_k_{KIND_PAIR_IDX}"] / fl, 2),
        "fl_straight_pct": round(100.0 * beh[f"fl_k_{KIND_STRAIGHT_IDX}"] / fl, 2),
        "fl_triple_plus_pct": round(100.0 * beh[f"fl_k_{KIND_TRIPLE_PLUS_IDX}"] / fl, 2),
        "fl_tube_plate_pct": round(
            100.0 * (beh[f"fl_k_{KIND_STRAIGHT_PAIR_IDX}"] + beh[f"fl_k_{KIND_STRAIGHT_TRIPLE_IDX}"]) / fl, 2
        ),
        "fl_bomb_pct": round(
            100.0 * (beh[f"fl_k_{KIND_BOMB_IDX}"] + beh[f"fl_k_{KIND_STRAIGHT_FLUSH_IDX}"] + beh[f"fl_k_{KIND_FOUR_KINGS_IDX}"]) / fl, 2
        ),
        "top1_agree_vs_greedy_pct": round(100.0 * top1_agree / max(1, top1_n), 2),
        "mean_sampled_entropy": round(ent_sum / max(1, ent_n), 4),
    }
    return g_mat, beh_summary


def _load_610m_g_mat(hero: str, partner: str, n_deals: int) -> np.ndarray:
    g_mat = np.full((n_deals, 4), np.nan, dtype=np.float64)
    with DIAG_610M_GAMES.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["hero"] == hero and row["partner"] == partner:
                di = int(row["deal_idx"])
                if di < n_deals:
                    g_mat[di, int(row["shift"])] = float(row["g"])
    assert not np.isnan(g_mat).any(), f"Missing entries in 610M games.csv for {hero}/{partner} n={n_deals}"
    return g_mat


def _load_620m_dual_baseline_nets() -> dict[str, np.ndarray]:
    mid_cap, mid_unc, mid_sym, g_list, s_list, m_list = [], [], [], [], [], []
    with EXP_620M_GAMES.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["env"] == "dual_v46" and row["arm"] == "baseline":
                mid_cap.append(float(row["net_capped"]))
                mid_unc.append(float(row["net_uncapped"]))
                mid_sym.append(float(row["net_sym2x"]))
                g_list.append(float(row["g"]))
                s_list.append(float(row["s_mult"]))
                m_list.append(float(row["m_mult"]))
    return {
        "flat_mid_cap": np.array(mid_cap, dtype=np.float64),
        "flat_mid_unc": np.array(mid_unc, dtype=np.float64),
        "flat_mid_sym": np.array(mid_sym, dtype=np.float64),
        "flat_g": np.array(g_list, dtype=np.float64),
        "flat_s": np.array(s_list, dtype=np.float64),
        "flat_m": np.array(m_list, dtype=np.float64),
    }


def _extract_real_middle_human_bench() -> dict[str, Any]:
    """Read-only extraction of real middle-room human gameplay behavior from guance.db."""
    con = sqlite3.connect(GUANCE_DB_URI, uri=True)
    rows = con.execute("""
        SELECT id, session_id, game_id, episode_id, my_seat, replay_rel_path
        FROM matches
        WHERE room_tag = 'classic_middle' AND archived = 0
        ORDER BY id
    """).fetchall()
    con.close()

    seen = set()
    dedup = []
    for r in rows:
        ep = r[3] or f"{r[1]}:{r[2]}"
        if ep not in seen:
            seen.add(ep)
            dedup.append(r)

    stats = {"opp_all": Counter(), "partner_all": Counter(), "human_3seats": Counter()}
    n_parsed = 0
    for mid, sid, gid, ep, my_seat, rel_path in dedup:
        if not rel_path:
            continue
        p = GUANCE_REPLAY_ROOT / rel_path
        if not p.is_file():
            continue
        rep = json.loads(p.read_text(encoding="utf-8"))
        acts = rep.get("actions", [])
        if not acts:
            continue
        n_parsed += 1
        cur_trick = -1
        ctrl_seat = -1
        for a in acts:
            s = int(a.get("player", -1))
            if s < 0:
                continue
            tr = int(a.get("trick", -1))
            if tr != cur_trick:
                cur_trick = tr
                ctrl_seat = -1
            kind = str(a.get("kind", "")).lower()
            ct = int(a.get("combo_type") or 0)
            cards = a.get("cards", [])
            is_pass = (kind == "pass") or (len(cards) == 0)
            is_fl = ctrl_seat < 0
            rel = (s - int(my_seat)) % 4
            targets = []
            if rel in (1, 3):
                targets.extend(["opp_all", "human_3seats"])
            elif rel == 2:
                targets.extend(["partner_all", "human_3seats"])

            for tk in targets:
                c = stats[tk]
                c["turns"] += 1
                if is_fl:
                    c["fl"] += 1
                    c[f"fl_ct_{ct}"] += 1
                else:
                    c["fol"] += 1
                    if is_pass:
                        c["fol_pass"] += 1
                    elif ctrl_seat == ((s + 2) % 4):
                        c["override_partner"] += 1
                if (not is_pass) and ct in (8, 9, 10, 11):
                    c["bombs"] += 1
            if not is_pass:
                ctrl_seat = s

    out: dict[str, Any] = {"n_unique_middle_games": len(dedup), "n_parsed_replays": n_parsed}
    for key, mult_pg in [("opp_all", 2), ("partner_all", 1), ("human_3seats", 3)]:
        c = stats[key]
        n_pg = max(1, n_parsed * mult_pg)
        fl = max(1, c["fl"])
        fol = max(1, c["fol"])
        out[key] = {
            "n_player_games": n_pg,
            "turns_per_player_game": round(c["turns"] / n_pg, 2),
            "fol_pass_pct": round(100.0 * c["fol_pass"] / fol, 2),
            "override_partner_pct": round(100.0 * c["override_partner"] / fol, 2),
            "bombs_per_player_game": round(c["bombs"] / n_pg, 3),
            "fl_single_pct": round(100.0 * c["fl_ct_1"] / fl, 2),
            "fl_pair_pct": round(100.0 * c["fl_ct_2"] / fl, 2),
            "fl_straight_pct": round(100.0 * c["fl_ct_4"] / fl, 2),
            "fl_triple_plus_pct": round(100.0 * c["fl_ct_5"] / fl, 2),
            "fl_tube_plate_pct": round(100.0 * (c["fl_ct_6"] + c["fl_ct_7"]) / fl, 2),
            "fl_bomb_pct": round(100.0 * (c["fl_ct_8"] + c["fl_ct_9"] + c["fl_ct_10"] + c["fl_ct_11"]) / fl, 2),
        }
    return out


def _beh_l1_distance(sim: dict[str, Any], human: dict[str, Any]) -> float:
    """Normalized L1 distance across 6 core behavioral metrics vs real middle-room humans."""
    # Weights scale bombs/g (~1.7) x 10 to be comparable to percentage points (~10-65)
    diffs = [
        abs(sim["fol_pass_pct"] - human["fol_pass_pct"]),
        abs(sim["override_partner_pct"] - human["override_partner_pct"]) * 5.0,
        abs(sim["bombs_per_player_game"] - human["bombs_per_player_game"]) * 10.0,
        abs(sim["fl_single_pct"] - human["fl_single_pct"]),
        abs(sim["fl_straight_pct"] - human["fl_straight_pct"]),
        abs(sim["fl_triple_plus_pct"] - human["fl_triple_plus_pct"]),
    ]
    return round(float(np.mean(diffs)), 3)


def _simulate_bankroll_ruin(
    net_vec: np.ndarray,
    *,
    cushions_B: tuple[float, ...] = (25.0, 50.0, 100.0),
    horizons: tuple[int, ...] = (50, 100),
    n_paths: int = 50_000,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Monte Carlo simulation of breaching room entry floor (running sum <= -cushion)."""
    rng = np.random.default_rng(seed)
    max_h = max(horizons)
    idx = rng.integers(0, len(net_vec), size=(n_paths, max_h))
    draws = net_vec[idx]
    csum = np.cumsum(draws, axis=1)
    # Running peak & max drawdown
    peaks = np.maximum(0.0, np.maximum.accumulate(csum, axis=1))
    dd_100 = np.max(peaks - csum, axis=1)

    res: dict[str, Any] = {
        "mean_net_B": round(float(net_vec.mean()), 5),
        "sd_net_B": round(float(net_vec.std(ddof=1)), 4),
        "median_max_dd_100g_B": round(float(np.median(dd_100)), 2),
        "p95_max_dd_100g_B": round(float(np.percentile(dd_100, 95)), 2),
        "ruin_prob_pct": {},
    }
    for h in horizons:
        min_bal = np.min(csum[:, :h], axis=1)
        res["ruin_prob_pct"][f"H{h}"] = {
            f"C{int(c)}B": round(100.0 * float(np.mean(min_bal <= -float(c))), 2)
            for c in cushions_B
        }
    return res


def _solve_required_delta_g(
    g_arr: np.ndarray,
    s_arr: np.ndarray,
    m_arr: np.ndarray,
    *,
    fee: float = MIDDLE_FEE,
    cap: float = MIDDLE_CAP_B,
    cushion_B: float = 50.0,
    horizon: int = 100,
    target_ruin_pct: float = 10.0,
) -> dict[str, float]:
    """Find additive shift delta_G (shifting mean G linearly on empirical SM distribution)
    needed for (a) E[Net/B] = 0 and (b) P(ruin in 100g at C=50B) <= 10%."""
    sm = s_arr * m_arr
    base_net = np.clip(sm * g_arr, -cap, cap) - fee
    # Analytical breakeven on uncapped / linear sensitivity
    breakeven_dg = max(0.0, float(-base_net.mean() / max(1e-6, float(sm.mean()))))

    # Binary search on additive mean-shift (shift each game by sm_i * dG, clipped at +/-cap)
    # Note: shifting G continuously is a first-order smooth approximation of pure EV improvement
    lo, hi = 0.0, 2.0
    rng = np.random.default_rng(777)
    idx = rng.integers(0, len(g_arr), size=(25_000, horizon))
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        shifted = np.clip(sm * (g_arr + mid), -cap, cap) - fee
        csum = np.cumsum(shifted[idx], axis=1)
        ruin_pct = 100.0 * float(np.mean(np.min(csum, axis=1) <= -cushion_B))
        if ruin_pct > target_ruin_pct:
            lo = mid
        else:
            hi = mid
    return {
        "req_dG_breakeven": round(breakeven_dg, 4),
        "req_dG_ruin100_C50B_le_10pct": round(0.5 * (lo + hi), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S-Pre2: Headroom + hco_avg temp calibration + Bankroll ruin.")
    parser.add_argument("--seed-base", type=int, default=610_000_000)
    parser.add_argument("--n-deals-core", type=int, default=1000)
    parser.add_argument("--n-deals-aux", type=int, default=500)
    parser.add_argument("--n-deals-temp-solo", type=int, default=300)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--amp-dtype", type=str, default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args(argv)

    _guard_seed_range(args.seed_base, max(args.n_deals_core, args.n_deals_aux))
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    v51_net, _ = load_deploy_checkpoint(DEFAULT_V51_CKPT, map_location=device)
    a100_net, _ = load_deploy_checkpoint(ev.DEFAULT_A100_CKPT, map_location=device)
    avg_net, _ = load_deploy_checkpoint(ev.DEFAULT_HCO_AVG_CKPT, map_location=device)
    win_net, _ = load_deploy_checkpoint(ev.DEFAULT_HCO_WIN_CKPT, map_location=device)
    v46_net, _ = load_v46_adapter(ev.DEFAULT_V46_CKPT, map_location=device)
    for m in (v51_net, a100_net, avg_net, win_net, v46_net):
        m.eval()
    models = {"v51": v51_net, "a100": a100_net, "hco_avg": avg_net, "hco_win": win_net, "v46": v46_net}

    deals_1k = make_deals_v5(args.seed_base, args.n_deals_core)
    str_1k = np.stack([ev._deal_strengths_4(d) for d in deals_1k], axis=0)
    deals_aux = deals_1k[: args.n_deals_aux]
    str_aux = str_1k[: args.n_deals_aux]
    deals_ts = deals_1k[: args.n_deals_temp_solo]
    str_ts = str_1k[: args.n_deals_temp_solo]

    # ------------------------------------------------------------------
    # PART 2A: 4-Hero Solo Headroom Matrix
    # ------------------------------------------------------------------
    print("[S-Pre2A] Running 4-Hero Solo Headroom Matrix...", flush=True)
    headroom: dict[str, dict[str, Any]] = {"pAvg_oV46": {}, "pV46_oV46": {}, "pAvg_oAvg": {}, "pWin_oWin": {}}
    raw_store: dict[str, dict[str, np.ndarray]] = {}

    # 1) pAvg_oV46 (N=1000): reuse verified 610M games.csv for a100 & v51, run fresh for v46 & hco_win
    for h_key in ("a100", "v51"):
        gm = _load_610m_g_mat(h_key, "hco_avg", args.n_deals_core)
        sm, ra = _compute_econ_summary(gm, str_1k, (0, 1, 2, 3), (0,))
        sm["source"] = "reused_610m_games_csv"
        headroom["pAvg_oV46"][h_key] = sm
        raw_store[f"pAvg_oV46:{h_key}"] = ra
        print(f"  [pAvg_oV46 N={args.n_deals_core}] {h_key:7s} (reused) EV={sm['ev']['mean']:+.4f} midCap={sm['econ']['middle_2x4x_cap17_5']['mean']:+.4f}", flush=True)

    for h_key in ("v46", "hco_win"):
        t0 = time.perf_counter()
        gm, _ = _run_batched_matchup(
            cpp, [h_key, "v46", "hco_avg", "v46"], [0.0, 0.0, 0.0, 0.0],
            deals_1k, (0, 1, 2, 3), models, device=device, amp_dtype=args.amp_dtype, chunk_size=args.chunk_size,
        )
        sm, ra = _compute_econ_summary(gm, str_1k, (0, 1, 2, 3), (0,))
        sm["elapsed_s"] = round(time.perf_counter() - t0, 2)
        headroom["pAvg_oV46"][h_key] = sm
        raw_store[f"pAvg_oV46:{h_key}"] = ra
        print(f"  [pAvg_oV46 N={args.n_deals_core}] {h_key:7s} EV={sm['ev']['mean']:+.4f} {sm['ev']['ci95']} midCap={sm['econ']['middle_2x4x_cap17_5']['mean']:+.4f} ({sm['elapsed_s']}s)", flush=True)

    # 2) pV46_oV46 (N=500 for fresh v46/hco_win; also reuse 610M N=500 & N=1000 for a100/v51)
    for h_key in ("a100", "v51"):
        gm_full = _load_610m_g_mat(h_key, "v46", args.n_deals_aux)
        sm, ra = _compute_econ_summary(gm_full, str_aux, (0, 1, 2, 3), (0,))
        sm["source"] = "reused_610m_games_csv"
        headroom["pV46_oV46"][h_key] = sm
        raw_store[f"pV46_oV46:{h_key}"] = ra
        print(f"  [pV46_oV46 N={args.n_deals_aux}] {h_key:7s} (reused) EV={sm['ev']['mean']:+.4f} midCap={sm['econ']['middle_2x4x_cap17_5']['mean']:+.4f}", flush=True)

    for h_key in ("v46", "hco_win"):
        t0 = time.perf_counter()
        gm, _ = _run_batched_matchup(
            cpp, [h_key, "v46", "v46", "v46"], [0.0, 0.0, 0.0, 0.0],
            deals_aux, (0, 1, 2, 3), models, device=device, amp_dtype=args.amp_dtype, chunk_size=args.chunk_size,
        )
        sm, ra = _compute_econ_summary(gm, str_aux, (0, 1, 2, 3), (0,))
        sm["elapsed_s"] = round(time.perf_counter() - t0, 2)
        headroom["pV46_oV46"][h_key] = sm
        raw_store[f"pV46_oV46:{h_key}"] = ra
        print(f"  [pV46_oV46 N={args.n_deals_aux}] {h_key:7s} EV={sm['ev']['mean']:+.4f} {sm['ev']['ci95']} midCap={sm['econ']['middle_2x4x_cap17_5']['mean']:+.4f} ({sm['elapsed_s']}s)", flush=True)

    # 3) pAvg_oAvg (N=500): all 4 heroes
    for h_key in ("a100", "v51", "v46", "hco_win"):
        t0 = time.perf_counter()
        gm, _ = _run_batched_matchup(
            cpp, [h_key, "hco_avg", "hco_avg", "hco_avg"], [0.0, 0.0, 0.0, 0.0],
            deals_aux, (0, 1, 2, 3), models, device=device, amp_dtype=args.amp_dtype, chunk_size=args.chunk_size,
        )
        sm, ra = _compute_econ_summary(gm, str_aux, (0, 1, 2, 3), (0,))
        sm["elapsed_s"] = round(time.perf_counter() - t0, 2)
        headroom["pAvg_oAvg"][h_key] = sm
        raw_store[f"pAvg_oAvg:{h_key}"] = ra
        print(f"  [pAvg_oAvg N={args.n_deals_aux}] {h_key:7s} EV={sm['ev']['mean']:+.4f} {sm['ev']['ci95']} midCap={sm['econ']['middle_2x4x_cap17_5']['mean']:+.4f} ({sm['elapsed_s']}s)", flush=True)

    # 4) pWin_oWin (N=500): a100 & v51
    for h_key in ("a100", "v51"):
        t0 = time.perf_counter()
        gm, _ = _run_batched_matchup(
            cpp, [h_key, "hco_win", "hco_win", "hco_win"], [0.0, 0.0, 0.0, 0.0],
            deals_aux, (0, 1, 2, 3), models, device=device, amp_dtype=args.amp_dtype, chunk_size=args.chunk_size,
        )
        sm, ra = _compute_econ_summary(gm, str_aux, (0, 1, 2, 3), (0,))
        sm["elapsed_s"] = round(time.perf_counter() - t0, 2)
        headroom["pWin_oWin"][h_key] = sm
        raw_store[f"pWin_oWin:{h_key}"] = ra
        print(f"  [pWin_oWin N={args.n_deals_aux}] {h_key:7s} EV={sm['ev']['mean']:+.4f} {sm['ev']['ci95']} midCap={sm['econ']['middle_2x4x_cap17_5']['mean']:+.4f} ({sm['elapsed_s']}s)", flush=True)

    # Paired comparisons against A100 on exact same deals
    paired_vs_a100: dict[str, dict[str, Any]] = {}
    for sl_name, heroes_dict in headroom.items():
        paired_vs_a100[sl_name] = {}
        base_ev = raw_store[f"{sl_name}:a100"]["deal_ev"]
        for h_key in heroes_dict:
            if h_key == "a100":
                continue
            cand_ev = raw_store[f"{sl_name}:{h_key}"]["deal_ev"]
            paired_vs_a100[sl_name][f"{h_key}_minus_a100"] = _ci_deal(cand_ev - base_ev)

    # ------------------------------------------------------------------
    # PART 2B: hco_avg Temperature Calibration vs 121 Real Middle-Room Replays
    # ------------------------------------------------------------------
    print("[S-Pre2B] Running hco_avg Temperature Calibration (T=0.0, 0.25, 0.45, 0.70)...", flush=True)
    human_bench = _extract_real_middle_human_bench()
    temp_calib: dict[str, Any] = {
        "real_classic_middle_human_bench": human_bench,
        "by_temperature": {},
    }
    for t_idx, temp in enumerate((0.0, 0.25, 0.45, 0.70)):
        t_key = f"T_{temp:.2f}"
        t0 = time.perf_counter()
        # (i) 2v2 strength & behavior of hco_avg(T) vs v46+v46
        gm_2v2, beh_avg = _run_batched_matchup(
            cpp, ["hco_avg", "v46", "hco_avg", "v46"], [temp, 0.0, temp, 0.0],
            deals_aux, (0, 1), models, device=device, amp_dtype=args.amp_dtype,
            chunk_size=args.chunk_size, track_seats=(0, 2), rng_seed=20261200 + t_idx * 17,
        )
        sm_2v2, _ = _compute_econ_summary(gm_2v2, str_aux, (0, 1), (0, 2))
        # (ii) Solo partner effect: a100 + hco_avg(T) vs v46 + v46 (N=300, 4 rots = 1,200 games)
        gm_solo, beh_p = _run_batched_matchup(
            cpp, ["a100", "v46", "hco_avg", "v46"], [0.0, 0.0, temp, 0.0],
            deals_ts, (0, 1, 2, 3), models, device=device, amp_dtype=args.amp_dtype,
            chunk_size=args.chunk_size, track_seats=(2,), rng_seed=20261300 + t_idx * 17,
        )
        sm_solo, _ = _compute_econ_summary(gm_solo, str_ts, (0, 1, 2, 3), (0,))
        dist_opp = _beh_l1_distance(beh_avg, human_bench["opp_all"])
        dist_3s = _beh_l1_distance(beh_avg, human_bench["human_3seats"])
        temp_calib["by_temperature"][t_key] = {
            "temp": temp,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "hco_avg_2v2_vs_v46": sm_2v2,
            "hco_avg_behavior_2v2": beh_avg,
            "a100_solo_with_hco_avg_T_vs_v46": sm_solo,
            "partner_behavior_solo": beh_p,
            "l1_dist_vs_human_opp": dist_opp,
            "l1_dist_vs_human_3seats": dist_3s,
        }
        print(
            f"  [{t_key}] 2v2_vs_V46 EV={sm_2v2['ev']['mean']:+.4f} (WR={sm_2v2['wr_pct']['mean']:.1f}%) | "
            f"A100_solo EV={sm_solo['ev']['mean']:+.4f} DL={sm_solo['dl_pct']:.1f}% | "
            f"pass={beh_avg['fol_pass_pct']:.1f}% ovp={beh_avg['override_partner_pct']:.2f}% "
            f"bombs={beh_avg['bombs_per_player_game']:.2f} top1_agr={beh_avg['top1_agree_vs_greedy_pct']:.1f}% "
            f"L1_human={dist_3s:.2f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART 2C: Middle-Room Bankroll Ruin & Breakeven Delta_G Simulation
    # ------------------------------------------------------------------
    print("[S-Pre2C] Running Middle-Room Bankroll Ruin Monte Carlo (50,000 paths)...", flush=True)
    dual_620m = _load_620m_dual_baseline_nets()
    raw_store["dual_v46_620m:v51"] = dual_620m

    ruin_targets = [
        ("pAvg_oV46:a100", "Solo A100 + Avg vs V4.6 (610M)"),
        ("pAvg_oV46:v51", "Solo V5.1 + Avg vs V4.6 (610M)"),
        ("pAvg_oV46:v46", "Solo V4.6 + Avg vs V4.6 (610M)"),
        ("pAvg_oV46:hco_win", "Solo HCO-Win + Avg vs V4.6 (610M)"),
        ("pV46_oV46:a100", "Solo A100 + V4.6 vs V4.6 (610M)"),
        ("pV46_oV46:v51", "Solo V5.1 + V4.6 vs V4.6 (610M)"),
        ("pV46_oV46:v46", "Solo V4.6 + V4.6 vs V4.6 (610M Symmetric)"),
        ("pAvg_oAvg:a100", "Solo A100 + Avg vs Avg (610M)"),
        ("pAvg_oAvg:v51", "Solo V5.1 + Avg vs Avg (610M)"),
        ("dual_v46_620m:v51", "Dual V5.1+V5.1 vs V4.6+V4.6 (620M)"),
    ]
    ruin_report: dict[str, Any] = {}
    for key, label in ruin_targets:
        ra = raw_store[key]
        sim_cap = _simulate_bankroll_ruin(ra["flat_mid_cap"], seed=20261214)
        sim_sym = _simulate_bankroll_ruin(ra["flat_mid_sym"], seed=20261215)
        req_dg = _solve_required_delta_g(ra["flat_g"], ra["flat_s"], ra["flat_m"])
        ruin_report[key] = {
            "label": label,
            "n_games_emp": int(len(ra["flat_mid_cap"])),
            "middle_opp_2x4x_cap17_5": sim_cap,
            "middle_sym_2x": sim_sym,
            "required_delta_G_under_middle_2x4x": req_dg,
        }
        print(
            f"  [RUIN] {label:42s} | 2x4x_cap={sim_cap['mean_net_B']:+.3f}B "
            f"Ruin100(C50B)={sim_cap['ruin_prob_pct']['H100']['C50B']:5.1f}% "
            f"MedDD={sim_cap['median_max_dd_100g_B']:5.1f}B | "
            f"req_dG(BE)={req_dg['req_dG_breakeven']:.3f} req_dG(R<=10%)={req_dg['req_dG_ruin100_C50B_le_10pct']:.3f}",
            flush=True,
        )

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed_base": int(args.seed_base),
        "n_deals_core": int(args.n_deals_core),
        "n_deals_aux": int(args.n_deals_aux),
        "n_deals_temp_solo": int(args.n_deals_temp_solo),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "weights_sha256": {
            "v51": ev._file_sha256(DEFAULT_V51_CKPT),
            "a100": ev._file_sha256(ev.DEFAULT_A100_CKPT),
            "hco_avg": ev._file_sha256(ev.DEFAULT_HCO_AVG_CKPT),
            "hco_win": ev._file_sha256(ev.DEFAULT_HCO_WIN_CKPT),
            "v46": ev._file_sha256(ev.DEFAULT_V46_CKPT),
        },
        "part_2a_headroom": headroom,
        "part_2a_paired_vs_a100": paired_vs_a100,
        "part_2b_temp_calibration": temp_calib,
        "part_2c_bankroll_ruin": ruin_report,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[S-Pre2] COMPLETE in {out['elapsed_s']}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
