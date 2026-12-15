"""Stage 1 - Exp 1.2: Exact 2x2 Factorial One-Step Swap Causal Attribution on P_MID (S2/S5/S8).

At the EXACT first divergence turn t* between frozen A100 and frozen V5.1 u0080 on identical
610M P_MID rotations (all 3,201 rots x 2 partners {hco_avg, v46}), runs the exact 2x2 factorial:
  - g_AA : (action_t* = A100, continuation = A100)  [full A100]
  - g_VA : (action_t* = V5.1, continuation = A100)  [1-step V5.1 swap, fixed A100 continuation]
  - g_AV : (action_t* = A100, continuation = V5.1)  [1-step A100 swap, fixed V5.1 continuation]
  - g_VV : (action_t* = V5.1, continuation = V5.1)  [full V5.1]

This gives exact Shapley-symmetric causal decomposition of Delta_G and DiD(V4.6 - Avg) into:
  Delta_G_full = Delta_G_1step(t*) + Delta_G_continuation(> t*)
with 0.00% FP16 drift on non-diverging games.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[3]
_AUDIT_DIR = _REPO_ROOT / "reports/guance_v51_middle_independent_20261214/solo_pretrain_audit"
_V5_ROOT = _REPO_ROOT / "versions/v5"
_V4_ROOT = _REPO_ROOT / "versions/v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT), str(_AUDIT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_DIM,
    ACTION_KINDS,
    ACTION_OFFSET_KIND_OH,
    HISTORY_DIM,
    HISTORY_LEN,
    STATE_DIM,
)
from DanKS_v5.model.amp_utils import resolve_amp_config  # noqa: E402
from DanKS_v5.model.network import load_deploy_checkpoint  # noqa: E402
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402
from DanKS_v5.rl.pareto_gate import _iter_token_bounded_chunks, make_deals_v5  # noqa: E402
import run_spre1_action_anatomy as sp1  # noqa: E402

DEFAULT_V51_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"


def _finish_tables(
    tables: list[Any],
    hero_key: str,
    partner_key: str,
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str,
    chunk_size: int = 128,
    max_action_tokens: int = 16384,
) -> list[int]:
    if not tables:
        return []
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    pol = [hero_key, "v46", partner_key, "v46"]
    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    active = [i for i, t in enumerate(tables) if not t.done]

    while active:
        by_model: dict[str, list[int]] = {}
        next_active: list[int] = []
        for idx in active:
            t = tables[idx]
            while (not t.done) and int(t.num_legal_actions) == 1:
                t.step(0)
            if not t.done:
                by_model.setdefault(pol[int(t.current_seat)], []).append(idx)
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
                for bi, tid in enumerate(chunk_ids):
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    tables[tid].step(int(np.argmax(lg_all[a0:a1])))
        active = [i for i in next_active if not tables[i].done]

    out_g = []
    for t in tables:
        assert bool(t.done), "Branched table did not settle!"
        out_g.append(int(round(float(t.bean_mult[0]))))
    return out_g


def _run_2x2_block(
    cpp: Any,
    block_rots: list[dict[str, Any]],
    partner_key: str,
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str,
    chunk_size: int = 128,
) -> list[dict[str, Any]]:
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    n = len(block_rots)
    tables_aa = []
    for r in block_rots:
        t = cpp.FastTable(512)
        t.reset_from_hands(r["lvl_idx"], r["base_fp"], r["dealt"], r["shift"])
        tables_aa.append(t)

    diverged = [False] * n
    div_meta: list[dict[str, Any]] = [{} for _ in range(n)]
    va_tids: list[int] = []
    va_tables: list[Any] = []
    av_tids: list[int] = []
    av_tables: list[Any] = []
    vv_tids: list[int] = []
    vv_tables: list[Any] = []

    pol = ["a100", "v46", partner_key, "v46"]
    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    active = list(range(n))

    while active:
        by_model: dict[str, list[int]] = {}
        next_active: list[int] = []
        for idx in active:
            t = tables_aa[idx]
            while (not t.done) and int(t.num_legal_actions) == 1:
                t.step(0)
            if not t.done:
                by_model.setdefault(pol[int(t.current_seat)], []).append(idx)
                next_active.append(idx)
        if not next_active:
            break

        for m_key, idxs in by_model.items():
            net = models[m_key]
            is_hero = m_key == "a100"
            for chunk_ids in _iter_token_bounded_chunks(
                tables_aa, idxs, chunk_size=max_c, max_action_tokens=16384
            ):
                bsz = len(chunk_ids)
                total_act = sum(int(tables_aa[i].num_legal_actions) for i in chunk_ids)
                am_buf = np.empty((total_act, ACTION_DIM), dtype=np.float32)
                offs = np.empty(bsz + 1, dtype=np.int64)
                offs[0] = 0
                for bi, tid in enumerate(chunk_ids):
                    t = tables_aa[tid]
                    s = int(t.current_seat)
                    na = int(t.num_legal_actions)
                    t.encode_public_state_into(s, sv_buf[bi], hm_buf[bi])
                    a0 = int(offs[bi])
                    a1 = a0 + na
                    t.encode_actions_into(s, am_buf[a0:a1])
                    offs[bi + 1] = a1

                sv_t = torch.from_numpy(sv_buf[:bsz]).to(device)
                hm_t = torch.from_numpy(hm_buf[:bsz]).to(device)
                am_t = torch.from_numpy(am_buf).to(device)
                of_t = torch.from_numpy(offs).to(device)

                with torch.inference_mode(), torch.amp.autocast(
                    device_type=device.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    out = net.forward_public(sv_t, hm_t, am_t, of_t, return_belief=False, detach_v_pub=True)
                    lg_all = out.flat_logits.float().cpu().numpy()
                    v51_lg = None
                    if is_hero and any(not diverged[tid] for tid in chunk_ids):
                        v51_lg = models["v51"].forward_public(
                            sv_t, hm_t, am_t, of_t, return_belief=False, detach_v_pub=True
                        ).flat_logits.float().cpu().numpy()

                for bi, tid in enumerate(chunk_ids):
                    t = tables_aa[tid]
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    a_idx = int(np.argmax(lg_all[a0:a1]))

                    if is_hero and (not diverged[tid]) and v51_lg is not None:
                        v_idx = int(np.argmax(v51_lg[a0:a1]))
                        if v_idx != a_idx:
                            diverged[tid] = True
                            am_i = am_buf[a0:a1]
                            ka = int(np.argmax(am_i[a_idx, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))
                            kv = int(np.argmax(am_i[v_idx, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))
                            is_fl = bool(t.is_free_lead)
                            gpos = int(t.trick_greater_pos)
                            ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - 0) % 4)
                            my_rem = int(t.public_counts[0])
                            div_meta[tid] = {
                                "div_step": int(t.step_count),
                                "div_my_rem": my_rem,
                                "div_phase": "early_ge18" if my_rem >= 18 else ("mid_10_17" if my_rem >= 10 else "late_le9"),
                                "div_cat": sp1._classify_divergence(is_fl, ctrl_rel, ka, kv),
                                "div_a100_kind": ACTION_KINDS[ka],
                                "div_v51_kind": ACTION_KINDS[kv],
                            }
                            # Spawn exact 3 complementary corners of 2x2 factorial at t*
                            t_va = t.clone()
                            t_va.step(v_idx)
                            va_tids.append(tid)
                            va_tables.append(t_va)

                            t_av = t.clone()
                            t_av.step(a_idx)
                            av_tids.append(tid)
                            av_tables.append(t_av)

                            t_vv = t.clone()
                            t_vv.step(v_idx)
                            vv_tids.append(tid)
                            vv_tables.append(t_vv)

                    t.step(a_idx)
        active = [i for i in next_active if not tables_aa[i].done]

    # Finish 3 branched groups: VA under A100; AV and VV under V5.1
    g_va_list = _finish_tables(va_tables, "a100", partner_key, models, device=device, amp_dtype=amp_dtype, chunk_size=chunk_size)
    g_av_list = _finish_tables(av_tables, "v51", partner_key, models, device=device, amp_dtype=amp_dtype, chunk_size=chunk_size)
    g_vv_list = _finish_tables(vv_tables, "v51", partner_key, models, device=device, amp_dtype=amp_dtype, chunk_size=chunk_size)

    g_va_map = dict(zip(va_tids, g_va_list))
    g_av_map = dict(zip(av_tids, g_av_list))
    g_vv_map = dict(zip(vv_tids, g_vv_list))

    rows: list[dict[str, Any]] = []
    for i, r in enumerate(block_rots):
        assert bool(tables_aa[i].done)
        gaa = int(round(float(tables_aa[i].bean_mult[0])))
        if diverged[i]:
            gva = g_va_map[i]
            gav = g_av_map[i]
            gvv = g_vv_map[i]
            dm = div_meta[i]
        else:
            gva = gav = gvv = gaa
            dm = {
                "div_step": -1,
                "div_my_rem": -1,
                "div_phase": "NO_DIVERGE",
                "div_cat": "NO_DIVERGE",
                "div_a100_kind": "",
                "div_v51_kind": "",
            }
        dg_full = gvv - gaa
        dg_1step_A = gva - gaa
        dg_1step_V = gvv - gav
        dg_1step_shap = 0.5 * (dg_1step_A + dg_1step_V)
        dg_cont_shap = 0.5 * ((gav - gaa) + (gvv - gva))
        dg_interact = (gvv - gva) - (gav - gaa)
        rows.append(
            {
                "deal_idx": r["deal_idx"],
                "shift": r["shift"],
                "cell_id": r["cell_id"],
                "partner": partner_key,
                "diverged": int(diverged[i]),
                **dm,
                "g_AA": gaa,
                "g_VA": gva,
                "g_AV": gav,
                "g_VV": gvv,
                "dg_full": dg_full,
                "dg_1step_AtoV": dg_1step_A,
                "dg_1step_VtoA": dg_1step_V,
                "dg_1step_shap": dg_1step_shap,
                "dg_cont_shap": dg_cont_shap,
                "dg_interact": dg_interact,
            }
        )
    return rows


def _summarize_2x2(rows_avg: list[dict[str, Any]], rows_v46: list[dict[str, Any]]) -> dict[str, Any]:
    by_a = {(int(r["deal_idx"]), int(r["shift"])): r for r in rows_avg}
    by_v = {(int(r["deal_idx"]), int(r["shift"])): r for r in rows_v46}
    keys = sorted(by_a.keys())
    assert keys == sorted(by_v.keys())
    dids = [k[0] for k in keys]
    n_tot = max(1, len(keys))

    metrics = ("dg_full", "dg_1step_AtoV", "dg_1step_VtoA", "dg_1step_shap", "dg_cont_shap", "dg_interact")
    overall: dict[str, Any] = {}
    for m in metrics:
        va = [float(by_a[k][m]) for k in keys]
        vv = [float(by_v[k][m]) for k in keys]
        did = [v - a for v, a in zip(vv, va)]
        overall[m] = {
            "avg_partner": sp1._clustered_ci(dids, va),
            "v46_partner": sp1._clustered_ci(dids, vv),
            "did_v46_minus_avg": sp1._clustered_ci(dids, did),
        }

    # Ratio of 1-step Shapley vs full trajectory DiD
    did_full = overall["dg_full"]["did_v46_minus_avg"]["mean"]
    did_1s = overall["dg_1step_shap"]["did_v46_minus_avg"]["mean"]
    did_cont = overall["dg_cont_shap"]["did_v46_minus_avg"]["mean"]
    overall["share_of_did"] = {
        "1step_shap_pct": round(100.0 * did_1s / did_full, 2) if abs(did_full) > 1e-6 else None,
        "cont_shap_pct": round(100.0 * did_cont / did_full, 2) if abs(did_full) > 1e-6 else None,
    }

    # By first-divergence category & phase (contributions to total mean)
    def _group_breakdown(field: str) -> dict[str, Any]:
        vals = sorted(set(r[field] for r in rows_avg) | set(r[field] for r in rows_v46))
        out = {}
        for fv in vals:
            sa = [r for r in rows_avg if r[field] == fv]
            sv = [r for r in rows_v46 if r[field] == fv]
            rec: dict[str, Any] = {"avg_n": len(sa), "v46_n": len(sv)}
            for m in ("dg_full", "dg_1step_AtoV", "dg_1step_VtoA", "dg_1step_shap", "dg_cont_shap"):
                ca = sum(float(r[m]) for r in sa) / n_tot
                cv = sum(float(r[m]) for r in sv) / n_tot
                rec[m] = {
                    "avg_cond": sp1._clustered_ci([int(r["deal_idx"]) for r in sa], [float(r[m]) for r in sa]),
                    "v46_cond": sp1._clustered_ci([int(r["deal_idx"]) for r in sv], [float(r[m]) for r in sv]),
                    "avg_contrib": round(ca, 5),
                    "v46_contrib": round(cv, 5),
                    "did_contrib": round(cv - ca, 5),
                }
            out[fv] = rec
        return out

    return {
        "n_rotations": len(keys),
        "n_deals": len(set(dids)),
        "overall": overall,
        "by_cat": _group_breakdown("div_cat"),
        "by_phase": _group_breakdown("div_phase"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Exp 1.2: Bidirectional 1-step swap attribution.")
    parser.add_argument("--seed-base", type=int, default=610_000_000)
    parser.add_argument("--n-deals", type=int, default=2000)
    parser.add_argument("--block-rots", type=int, default=512)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--amp-dtype", type=str, default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args(argv)

    sp1._guard_seed_range(args.seed_base, args.n_deals)
    assert args.seed_base == 610_000_000 and args.n_deals <= 2000
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    v51_net, _ = load_deploy_checkpoint(DEFAULT_V51_CKPT, map_location=device)
    a100_net, _ = load_deploy_checkpoint(ev.DEFAULT_A100_CKPT, map_location=device)
    avg_net, _ = load_deploy_checkpoint(ev.DEFAULT_HCO_AVG_CKPT, map_location=device)
    v46_net, _ = load_v46_adapter(ev.DEFAULT_V46_CKPT, map_location=device)
    for m in (v51_net, a100_net, avg_net, v46_net):
        m.eval()
    models = {"v51": v51_net, "a100": a100_net, "hco_avg": avg_net, "v46": v46_net}

    deals = make_deals_v5(args.seed_base, args.n_deals)
    strengths = np.stack([ev._deal_strengths_4(d) for d in deals], axis=0)
    pmid_rots = []
    for di, d in enumerate(deals):
        bstr = strengths[di]
        for sh in range(4):
            sstr = np.array([bstr[(s + 4 - sh) % 4] for s in range(4)], dtype=np.float64)
            st_i, _ = sp1._tier_of(float(sstr[0]))
            pt_i, _ = sp1._tier_of(float(sstr[2]))
            if pt_i != 1:
                continue
            pmid_rots.append(
                {
                    "deal_idx": di,
                    "lvl_idx": int(d["lvl_idx"]),
                    "base_fp": int(d["fp"]),
                    "dealt": d["dealt"],
                    "shift": sh,
                    "cell_id": f"S{st_i * 3 + pt_i + 1}",
                }
            )
    print(f"[Exp1.2] Filtered P_MID rotations: {len(pmid_rots)}", flush=True)

    all_rows: dict[str, list[dict[str, Any]]] = {"hco_avg": [], "v46": []}
    for pk in ("hco_avg", "v46"):
        tp = time.perf_counter()
        for b0 in range(0, len(pmid_rots), int(args.block_rots)):
            blk = pmid_rots[b0 : b0 + int(args.block_rots)]
            all_rows[pk].extend(
                _run_2x2_block(cpp, blk, pk, models, device=device, amp_dtype=args.amp_dtype, chunk_size=args.chunk_size)
            )
            gc.collect()
        print(f"[Exp1.2] partner={pk:7s} done in {time.perf_counter() - tp:.1f}s", flush=True)

    combined = all_rows["hco_avg"] + all_rows["v46"]
    with (out_dir / "rotations_2x2.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(combined[0].keys()))
        w.writeheader()
        w.writerows(combined)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed_base": int(args.seed_base),
        "n_deals": int(args.n_deals),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "weights_sha256": {
            "v51": ev._file_sha256(DEFAULT_V51_CKPT),
            "a100": ev._file_sha256(ev.DEFAULT_A100_CKPT),
            "hco_avg": ev._file_sha256(ev.DEFAULT_HCO_AVG_CKPT),
            "v46": ev._file_sha256(ev.DEFAULT_V46_CKPT),
        },
        "P_MID_all": _summarize_2x2(all_rows["hco_avg"], all_rows["v46"]),
        "S5": _summarize_2x2(
            [r for r in all_rows["hco_avg"] if r["cell_id"] == "S5"],
            [r for r in all_rows["v46"] if r["cell_id"] == "S5"],
        ),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for label in ("P_MID_all", "S5"):
        ov = summary[label]["overall"]
        print(
            f"  [Exp1.2 {label}] DiD_full={ov['dg_full']['did_v46_minus_avg']['mean']:+.4f} "
            f"| 1step_AtoV={ov['dg_1step_AtoV']['did_v46_minus_avg']['mean']:+.4f} "
            f"| 1step_VtoA={ov['dg_1step_VtoA']['did_v46_minus_avg']['mean']:+.4f} "
            f"| 1step_Shap={ov['dg_1step_shap']['did_v46_minus_avg']['mean']:+.4f} ({ov['share_of_did']['1step_shap_pct']}%) "
            f"| Cont_Shap={ov['dg_cont_shap']['did_v46_minus_avg']['mean']:+.4f} ({ov['share_of_did']['cont_shap_pct']}%)",
            flush=True,
        )
    print(f"[Exp1.2] COMPLETE in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
