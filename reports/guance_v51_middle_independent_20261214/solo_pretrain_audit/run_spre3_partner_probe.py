"""S-Pre3: Actor Partner-Style Observability Probe (Zero Network Modification).

Tests whether frozen A100 and frozen V5.1 u0080's public `state_emb` (512-d, produced by
PublicStateEncoderV5 from public state + 128-step history_seq) can already distinguish a
RoomAvg (hco_avg) partner from a V4.6 partner online during gameplay — compared against:
  - Hand-crafted 16-d public partner-behavior summary features
  - Combined [state_emb, public_summary]
  - Turn-0 zero-leakage control (partner_turns_seen == 0 -> AUC MUST be ~0.50)
  - Deal-level permutation null control (shuffled partner labels -> AUC MUST be ~0.50)

Uses strictly deal-grouped 5-fold cross-validation (zero deal leakage between train & val).
Strictly read-only on business code, model weights, and sealed 700M final deals.
"""
from __future__ import annotations

import argparse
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
import torch.nn.functional as F

_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[3]
_V5_ROOT = _REPO_ROOT / "versions" / "v5"
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_COL_CARD_COUNT,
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
BOMB_SET = {KIND_BOMB_IDX, KIND_STRAIGHT_FLUSH_IDX, KIND_FOUR_KINGS_IDX}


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


def _roc_auc_exact(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact tie-aware Mann-Whitney U ROC-AUC in pure NumPy."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Assign average ranks for ties (1-indexed)
    n = len(s_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / float(n_pos * n_neg)
    return float(auc)


def _balanced_acc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    pred = (np.asarray(scores, dtype=np.float64) >= 0.0).astype(np.int64)
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    tpr = float((pred[pos] == 1).mean())
    tnr = float((pred[neg] == 0).mean())
    return 0.5 * (tpr + tnr)


def _fit_logreg_l2_gpu(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    l2: float = 1e-2,
    device: torch.device,
) -> np.ndarray:
    """Standardize using train-only stats, fit convex L2 logistic regression via L-BFGS."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xt = torch.from_numpy(((X_tr - mu) / sd).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.float32)).to(device)
    Xv = torch.from_numpy(((X_va - mu) / sd).astype(np.float32)).to(device)

    d = Xt.shape[1]
    w = torch.zeros(d, dtype=torch.float32, device=device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float32, device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=60, tolerance_grad=1e-6, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        logits = Xt @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, yt) + 0.5 * float(l2) * torch.sum(w * w)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        val_logits = (Xv @ w + b).cpu().numpy()
    return val_logits


def _new_partner_tracker() -> dict[str, float]:
    return {
        "p_turns": 0.0,
        "p_fl": 0.0,
        "p_fol": 0.0,
        "p_pass": 0.0,
        "p_override_hero": 0.0,
        "p_bombs": 0.0,
        "p_cards_played": 0.0,
        "p_plays": 0.0,
        "p_fl_single": 0.0,
        "p_fl_pair": 0.0,
        "p_fl_straight": 0.0,
        "p_fl_triple_plus": 0.0,
        "p_consec_pass": 0.0,
    }


def _update_partner_tracker(tr: dict[str, float], *, is_fl: bool, ctrl_rel: int, kind: int, card_cnt: int) -> None:
    is_pass = kind == KIND_PASS_IDX
    tr["p_turns"] += 1.0
    if is_fl:
        tr["p_fl"] += 1.0
        tr["p_consec_pass"] = 0.0
        if kind == KIND_SINGLE_IDX:
            tr["p_fl_single"] += 1.0
        elif kind == KIND_PAIR_IDX:
            tr["p_fl_pair"] += 1.0
        elif kind == KIND_STRAIGHT_IDX:
            tr["p_fl_straight"] += 1.0
        elif kind == KIND_TRIPLE_PLUS_IDX:
            tr["p_fl_triple_plus"] += 1.0
    else:
        tr["p_fol"] += 1.0
        if is_pass:
            tr["p_pass"] += 1.0
            if ctrl_rel in (1, 3):
                tr["p_consec_pass"] += 1.0
        else:
            tr["p_consec_pass"] = 0.0
            if ctrl_rel == 2:  # hero is seat 0 = partner of seat 2
                tr["p_override_hero"] += 1.0
    if not is_pass:
        tr["p_plays"] += 1.0
        tr["p_cards_played"] += float(card_cnt)
        if kind in BOMB_SET:
            tr["p_bombs"] += 1.0


def _tracker_to_vec16(tr: dict[str, float], pub_counts: Any, step_count: int) -> np.ndarray:
    fol = max(1.0, tr["p_fol"])
    fl = max(1.0, tr["p_fl"])
    pl = max(1.0, tr["p_plays"])
    return np.array(
        [
            tr["p_turns"] / 20.0,
            tr["p_fl"] / 10.0,
            tr["p_fol"] / 20.0,
            tr["p_pass"] / fol if tr["p_fol"] > 0 else 0.0,
            tr["p_override_hero"] / fol if tr["p_fol"] > 0 else 0.0,
            tr["p_bombs"] / 4.0,
            (tr["p_cards_played"] / pl) / 5.0 if tr["p_plays"] > 0 else 0.0,
            tr["p_fl_single"] / fl if tr["p_fl"] > 0 else 0.0,
            tr["p_fl_pair"] / fl if tr["p_fl"] > 0 else 0.0,
            tr["p_fl_straight"] / fl if tr["p_fl"] > 0 else 0.0,
            tr["p_fl_triple_plus"] / fl if tr["p_fl"] > 0 else 0.0,
            tr["p_consec_pass"] / 5.0,
            float(pub_counts[2]) / 27.0,
            float(pub_counts[0]) / 27.0,
            float(min(int(pub_counts[1]), int(pub_counts[3]))) / 27.0,
            float(step_count) / 100.0,
        ],
        dtype=np.float32,
    )


def _collect_hero_embeddings(
    cpp: Any,
    hero_key: str,
    deals: list[dict[str, Any]],
    models: dict[str, Any],
    *,
    device: torch.device,
    amp_dtype: str,
    chunk_size: int = 128,
    block_deals: int = 150,
) -> dict[str, np.ndarray]:
    """Collect frozen hero state_emb (512d) + 16d public partner summary for RoomAvg vs V4.6 partners."""
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    emb_chunks: list[np.ndarray] = []
    pub_chunks: list[np.ndarray] = []
    meta_deal: list[int] = []
    meta_label: list[int] = []
    meta_pturns: list[int] = []
    meta_myrem: list[int] = []
    meta_step: list[int] = []

    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)

    for p_label, partner_key in ((0, "hco_avg"), (1, "v46")):
        pol = [hero_key, "v46", partner_key, "v46"]
        for b0 in range(0, len(deals), int(block_deals)):
            b1 = min(len(deals), b0 + int(block_deals))
            tables = []
            t_deals = []
            trackers = []
            for di in range(b0, b1):
                d = deals[di]
                for sh in range(4):
                    t = cpp.FastTable(512)
                    t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], sh)
                    tables.append(t)
                    t_deals.append(di)
                    trackers.append(_new_partner_tracker())

            active = list(range(len(tables)))
            while active:
                by_model: dict[str, list[int]] = {}
                next_active: list[int] = []
                for idx in active:
                    t = tables[idx]
                    while (not t.done) and int(t.num_legal_actions) == 1:
                        s = int(t.current_seat)
                        if s == 2:
                            am1 = np.empty((1, ACTION_DIM), dtype=np.float32)
                            t.encode_actions_into(s, am1)
                            k0 = int(np.argmax(am1[0, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))
                            cc0 = int(round(float(am1[0, ACTION_COL_CARD_COUNT]) * 8.0))
                            is_fl = bool(t.is_free_lead)
                            gpos = int(t.trick_greater_pos)
                            ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - s) % 4)
                            _update_partner_tracker(trackers[idx], is_fl=is_fl, ctrl_rel=ctrl_rel, kind=k0, card_cnt=cc0)
                        t.step(0)
                    if not t.done:
                        by_model.setdefault(pol[int(t.current_seat)], []).append(idx)
                        next_active.append(idx)
                if not next_active:
                    break

                for m_key, idxs in by_model.items():
                    net = models[m_key]
                    is_hero_call = m_key == hero_key
                    for chunk_ids in _iter_token_bounded_chunks(
                        tables, idxs, chunk_size=max_c, max_action_tokens=16384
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
                        emb_np = out.state_emb.to(torch.float16).cpu().numpy() if is_hero_call else None

                        for bi, tid in enumerate(chunk_ids):
                            t = tables[tid]
                            s = int(t.current_seat)
                            a0, a1 = int(offs[bi]), int(offs[bi + 1])
                            chosen = int(np.argmax(lg_all[a0:a1]))

                            if is_hero_call and s == 0:
                                assert emb_np is not None
                                tr = trackers[tid]
                                pub = t.public_counts
                                emb_chunks.append(emb_np[bi])
                                pub_chunks.append(_tracker_to_vec16(tr, pub, int(t.step_count)))
                                meta_deal.append(t_deals[tid])
                                meta_label.append(p_label)
                                meta_pturns.append(int(tr["p_turns"]))
                                meta_myrem.append(int(pub[0]))
                                meta_step.append(int(t.step_count))
                            elif s == 2:
                                am_i = am_buf[a0:a1]
                                k = int(np.argmax(am_i[chosen, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11]))
                                cc = int(round(float(am_i[chosen, ACTION_COL_CARD_COUNT]) * 8.0))
                                is_fl = bool(t.is_free_lead)
                                gpos = int(t.trick_greater_pos)
                                ctrl_rel = -1 if (is_fl or gpos < 0) else ((gpos - s) % 4)
                                _update_partner_tracker(trackers[tid], is_fl=is_fl, ctrl_rel=ctrl_rel, kind=k, card_cnt=cc)

                            t.step(chosen)

                active = [i for i in next_active if not tables[i].done]
            del tables
            gc.collect()

    return {
        "emb": np.stack(emb_chunks, axis=0),  # [N, 512] fp16
        "pub": np.stack(pub_chunks, axis=0),  # [N, 16] fp32
        "deal": np.array(meta_deal, dtype=np.int32),
        "label": np.array(meta_label, dtype=np.int32),
        "pturns": np.array(meta_pturns, dtype=np.int32),
        "myrem": np.array(meta_myrem, dtype=np.int32),
        "step": np.array(meta_step, dtype=np.int32),
    }


def _evaluate_cv_probes(
    data: dict[str, np.ndarray],
    *,
    n_folds: int = 5,
    l2: float = 1e-2,
    device: torch.device,
) -> dict[str, Any]:
    """Strictly deal-grouped 5-fold CV for state_emb, public_16d, combined, and permutation null."""
    deals = data["deal"]
    y = data["label"]
    pturns = data["pturns"]
    myrem = data["myrem"]
    X_emb = data["emb"].astype(np.float32)
    X_pub = data["pub"].astype(np.float32)
    X_cat = np.concatenate([X_emb, X_pub], axis=1)

    uniq_deals = np.unique(deals)
    fold_of_deal = {int(d): int(i % n_folds) for i, d in enumerate(uniq_deals)}
    fold_ids = np.array([fold_of_deal[int(d)] for d in deals], dtype=np.int32)

    # Verify zero deal overlap across folds
    for f in range(n_folds):
        tr_d = set(deals[fold_ids != f].tolist())
        va_d = set(deals[fold_ids == f].tolist())
        assert tr_d.isdisjoint(va_d), "Deal leakage detected in CV folds!"

    # Deal-level permutation null labels (for each deal, randomly flip 0/1 label!)
    rng = np.random.default_rng(20261214)
    flip_deals = set(int(d) for d in uniq_deals if rng.random() < 0.5)
    y_null = np.array([1 - int(yv) if int(dv) in flip_deals else int(yv) for dv, yv in zip(deals, y)], dtype=np.int32)

    feature_sets = {
        "state_emb_512d": (X_emb, y, l2),
        "public_summary_16d": (X_pub, y, 1e-3),
        "combined_528d": (X_cat, y, l2),
        "perm_null_control": (X_emb, y_null, l2),
    }

    buckets_pturns = [
        ("pturns_0_leak_check", pturns == 0),
        ("pturns_1_2", (pturns >= 1) & (pturns <= 2)),
        ("pturns_3_5", (pturns >= 3) & (pturns <= 5)),
        ("pturns_6_9", (pturns >= 6) & (pturns <= 9)),
        ("pturns_10_plus", pturns >= 10),
        ("all_pturns_ge1", pturns >= 1),
    ]
    buckets_phase = [
        ("phase_early_ge18", (myrem >= 18) & (pturns >= 1)),
        ("phase_mid_10_17", (myrem >= 10) & (myrem <= 17) & (pturns >= 1)),
        ("phase_late_le9", (myrem <= 9) & (pturns >= 1)),
    ]

    results: dict[str, Any] = {
        "n_turns_total": int(len(y)),
        "n_deals": int(len(uniq_deals)),
        "n_folds": n_folds,
        "probes": {},
    }

    for f_name, (X, y_use, reg) in feature_sets.items():
        oof_scores = np.empty(len(y_use), dtype=np.float64)
        for f in range(n_folds):
            va_mask = fold_ids == f
            tr_mask = (~va_mask) & (pturns >= 1)  # Train ONLY on states where partner has acted >=1 time
            oof_scores[va_mask] = _fit_logreg_l2_gpu(X[tr_mask], y_use[tr_mask], X[va_mask], l2=reg, device=device)

        probe_out: dict[str, Any] = {"by_partner_turns": {}, "by_phase": {}}
        for b_name, mask in buckets_pturns:
            idx = np.flatnonzero(mask)
            auc = _roc_auc_exact(y_use[idx], oof_scores[idx])
            bacc = _balanced_acc(y_use[idx], oof_scores[idx])
            # Fold-level SD for SE across 5 deal-grouped folds
            fold_aucs = []
            for f in range(n_folds):
                fm = mask & (fold_ids == f)
                if fm.sum() > 20:
                    fa = _roc_auc_exact(y_use[fm], oof_scores[fm])
                    if math.isfinite(fa):
                        fold_aucs.append(fa)
            se = float(np.std(fold_aucs, ddof=1) / math.sqrt(len(fold_aucs))) if len(fold_aucs) > 1 else 0.0
            probe_out["by_partner_turns"][b_name] = {
                "n_turns": int(len(idx)),
                "auc": round(auc, 4),
                "auc_se_5fold": round(se, 4),
                "balanced_acc": round(bacc, 4),
            }
        for b_name, mask in buckets_phase:
            idx = np.flatnonzero(mask)
            auc = _roc_auc_exact(y_use[idx], oof_scores[idx])
            bacc = _balanced_acc(y_use[idx], oof_scores[idx])
            probe_out["by_phase"][b_name] = {
                "n_turns": int(len(idx)),
                "auc": round(auc, 4),
                "balanced_acc": round(bacc, 4),
            }
        results["probes"][f_name] = probe_out
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="S-Pre3: Partner-style observability probe on state_emb.")
    parser.add_argument("--seed-base", type=int, default=610_000_000)
    parser.add_argument("--n-deals", type=int, default=300)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--amp-dtype", type=str, default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args(argv)

    _guard_seed_range(args.seed_base, args.n_deals)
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
    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed_base": int(args.seed_base),
        "n_deals": int(args.n_deals),
        "weights_sha256": {
            "v51": ev._file_sha256(DEFAULT_V51_CKPT),
            "a100": ev._file_sha256(ev.DEFAULT_A100_CKPT),
            "hco_avg": ev._file_sha256(ev.DEFAULT_HCO_AVG_CKPT),
            "v46": ev._file_sha256(ev.DEFAULT_V46_CKPT),
        },
        "models": {},
    }

    for hero_key in ("a100", "v51"):
        th = time.perf_counter()
        print(f"[S-Pre3] Collecting state_emb for hero={hero_key} (N={args.n_deals} deals x 4 rots x 2 partners)...", flush=True)
        data = _collect_hero_embeddings(
            cpp, hero_key, deals, models, device=device, amp_dtype=args.amp_dtype, chunk_size=args.chunk_size
        )
        print(f"  collected {len(data['label'])} hero turns in {time.perf_counter() - th:.1f}s; running 5-fold deal-grouped CV...", flush=True)
        res = _evaluate_cv_probes(data, n_folds=5, l2=1e-2, device=device)
        res["elapsed_s"] = round(time.perf_counter() - th, 2)
        summary["models"][hero_key] = res
        for pn in ("state_emb_512d", "public_summary_16d", "combined_528d", "perm_null_control"):
            pt = res["probes"][pn]["by_partner_turns"]
            print(
                f"  [{hero_key}/{pn:18s}] pt=0:{pt['pturns_0_leak_check']['auc']:.4f} | "
                f"pt1-2:{pt['pturns_1_2']['auc']:.4f} | pt3-5:{pt['pturns_3_5']['auc']:.4f} | "
                f"pt6-9:{pt['pturns_6_9']['auc']:.4f} | pt10+:{pt['pturns_10_plus']['auc']:.4f} | "
                f"all>=1:{pt['all_pturns_ge1']['auc']:.4f}",
                flush=True,
            )
        del data
        gc.collect()

    summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[S-Pre3] COMPLETE in {summary['elapsed_s']}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
