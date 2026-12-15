"""Stage 1 - Exp 1.3: Zero-Actor-Training Critic Partner-Bucket Residual Audit (T=0.70 vs T=0.30).

Because historical solo_20k_s1 only saved deploy-only checkpoints (~82MB, no oracle_critic weights),
this audit performs two zero-actor-training analyses on exact solo training rollout distributions
(hero = frozen A100@T=0.70, opps = frozen V4.6@T=0.20, 4 partners = {hco_avg, hco_win, v46, a100})
comparing Dataset-Old (hco_avg@T=0.70) vs Dataset-New (hco_avg@T=0.30):
  Layer 3A: Exact cross-partner return means E[G | partner], Bayes-optimal unconditional bias
            gap max(mu_p) - min(mu_p), and deployed v_pub residual E[G/4 - v_pub | partner].
  Layer 3B: Disjoint offline supervised regression of PrivilegedOracleCriticV5 (ZERO PPO / ZERO
            Actor updates!) comparing NoPartnerBucket (current codebase) vs WithPartnerBucket
            (proposed Stage-2 patch) on strictly deal-grouped 80/20 OOS held-out deals.

Strictly read-only on versions/v5/, model weights, 615M, 630M, and sealed 700M.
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
from torch import Tensor, nn
import torch.nn.functional as F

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
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    OPP_BUCKET_V46_CHAMP,
    STATE_DIM,
)
from DanKS_v5.model.amp_utils import resolve_amp_config  # noqa: E402
from DanKS_v5.model.network import (  # noqa: E402
    ModelConfig,
    PrivilegedOracleCriticV5,
    load_deploy_checkpoint,
)
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl import eval_acceptance as ev  # noqa: E402
from DanKS_v5.rl.pareto_gate import _iter_token_bounded_chunks, make_deals_v5  # noqa: E402
import run_spre2_headroom_temp_ruin as sp2  # noqa: E402

PARTNER_BUCKETS = ("hco_avg", "hco_win", "v46", "a100")


class OracleCriticWithPartnerBucket(nn.Module):
    """Read-only local prototype matching PrivilegedOracleCriticV5 + partner_bucket emb & bias."""

    def __init__(self, config: ModelConfig, num_partner_buckets: int = 4) -> None:
        super().__init__()
        self.base = PrivilegedOracleCriticV5(config)
        self.partner_bucket_emb = nn.Embedding(num_partner_buckets, config.oracle_hidden_dim)
        self.partner_bucket_bias = nn.Embedding(num_partner_buckets, 1)
        nn.init.zeros_(self.partner_bucket_emb.weight)
        nn.init.zeros_(self.partner_bucket_bias.weight)

    def forward(
        self,
        full_state: Tensor,
        history_seq: Tensor,
        partner_mode: Tensor,
        opponent_bucket: Tensor,
        partner_bucket: Tensor,
    ) -> Tensor:
        b = self.base
        pm_idx = partner_mode.long()
        opp_idx = opponent_bucket.long()
        pb_idx = partner_bucket.long()
        pm_emb = b.partner_mode_emb(pm_idx)
        _, h_n = b.history_gru(history_seq)
        h_hist = b.history_norm(h_n[-1])
        x = b.in_act(b.in_norm(b.in_proj(torch.cat([full_state, pm_emb, h_hist], dim=-1))))
        x = x + b.opp_bucket_emb(opp_idx) + self.partner_bucket_emb(pb_idx)
        for blk in b.blocks:
            x = blk(x)
        val = b.out(b.head_act(b.head_fc(b.out_norm(x)))).squeeze(-1)
        return val + b.opp_bucket_bias(opp_idx).squeeze(-1) + self.partner_bucket_bias(pb_idx).squeeze(-1)


def _collect_partner_rollouts(
    cpp: Any,
    partner_key: str,
    partner_temp: float,
    deals: list[dict[str, Any]],
    models: dict[str, Any],
    *,
    hero_temp: float = 0.70,
    opp_temp: float = 0.20,
    device: torch.device,
    amp_dtype: str = "fp16",
    chunk_size: int = 128,
    block_deals: int = 150,
    rng_seed: int = 20261700,
) -> dict[str, Any]:
    """Collect hero full_state (698d), history_seq (128x16), v_pub, my_rem, and MC return G/4."""
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=amp_dtype
    )
    rng = np.random.default_rng(rng_seed)
    pol = ["a100", "v46", partner_key, "v46"]
    temps = [float(hero_temp), float(opp_temp), float(partner_temp), float(opp_temp)]

    fs_all: list[np.ndarray] = []
    hm_all: list[np.ndarray] = []
    vpub_all: list[float] = []
    ret_all: list[float] = []
    rem_all: list[int] = []
    deal_all: list[int] = []
    game_g_by_deal = np.empty((len(deals), 4), dtype=np.float64)

    max_c = max(1, int(chunk_size))
    sv_buf = np.empty((max_c, STATE_DIM), dtype=np.float32)
    hm_buf = np.empty((max_c, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    fs_one = np.empty((FULL_STATE_DIM,), dtype=np.float32)

    for b0 in range(0, len(deals), int(block_deals)):
        b1 = min(len(deals), b0 + int(block_deals))
        tables = []
        t_meta = []
        ep_buf: list[list[tuple[np.ndarray, np.ndarray, float, int]]] = []
        for di in range(b0, b1):
            d = deals[di]
            for sh in range(4):
                t = cpp.FastTable(512)
                t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], sh)
                tables.append(t)
                t_meta.append((di, sh))
                ep_buf.append([])

        active = list(range(len(tables)))
        while active:
            by_key: dict[tuple[str, float], list[int]] = {}
            next_active: list[int] = []
            for idx in active:
                t = tables[idx]
                while (not t.done) and int(t.num_legal_actions) == 1:
                    t.step(0)
                if not t.done:
                    s = int(t.current_seat)
                    by_key.setdefault((pol[s], temps[s]), []).append(idx)
                    next_active.append(idx)
            if not next_active:
                break

            for (m_key, temp), idxs in by_key.items():
                net = models[m_key]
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
                    vp_all = out.v_pub.float().cpu().numpy()

                    for bi, tid in enumerate(chunk_ids):
                        t = tables[tid]
                        s = int(t.current_seat)
                        a0, a1 = int(offs[bi]), int(offs[bi + 1])
                        lg_m = lg_all[a0:a1]
                        if temp <= 1e-6:
                            chosen = int(np.argmax(lg_m))
                        else:
                            z = (lg_m - float(lg_m.max())) / temp
                            pr = np.exp(z)
                            pr /= float(pr.sum())
                            chosen = int(rng.choice(len(pr), p=pr))

                        if s == 0:
                            t.encode_full_state_into(0, 0, sv_buf[bi], fs_one)
                            ep_buf[tid].append(
                                (
                                    fs_one.astype(np.float16).copy(),
                                    hm_buf[bi].astype(np.float16).copy(),
                                    float(vp_all[bi]),
                                    int(t.public_counts[0]),
                                )
                            )
                        t.step(chosen)
            active = [i for i in next_active if not tables[i].done]

        for tid, (di, sh) in enumerate(t_meta):
            assert bool(tables[tid].done)
            g = float(tables[tid].bean_mult[0])
            game_g_by_deal[di, sh] = g
            mc_q = g / 4.0
            for fs_i, hm_i, vp_i, rem_i in ep_buf[tid]:
                fs_all.append(fs_i)
                hm_all.append(hm_i)
                vpub_all.append(vp_i)
                ret_all.append(mc_q)
                rem_all.append(rem_i)
                deal_all.append(di)
        del tables, ep_buf
        gc.collect()

    return {
        "partner_key": partner_key,
        "partner_temp": partner_temp,
        "game_g_by_deal": game_g_by_deal,
        "fs": np.stack(fs_all, axis=0),  # [N, 698] fp16
        "hm": np.stack(hm_all, axis=0),  # [N, 128, 16] fp16
        "vpub": np.array(vpub_all, dtype=np.float32),
        "ret": np.array(ret_all, dtype=np.float32),
        "rem": np.array(rem_all, dtype=np.int16),
        "deal": np.array(deal_all, dtype=np.int32),
    }


def _train_and_audit_critic_pair(
    datasets_by_pb: dict[int, dict[str, Any]],
    weights_by_pb: dict[int, float],
    model_cfg: ModelConfig,
    *,
    n_train_deals: int,
    n_epochs: int = 8,
    batch_size: int = 512,
    device: torch.device,
    seed: int = 20261214,
) -> dict[str, Any]:
    """Train NoPartnerBucket vs WithPartnerBucket on identical deal-split mixture & audit OOS residuals."""
    # Subsample deals/steps according to partner mixture weights while keeping 100% of val deals!
    rng = np.random.default_rng(seed)
    tr_fs, tr_hm, tr_ret, tr_pb = [], [], [], []
    va_fs, va_hm, va_ret, va_pb, va_rem, va_deal, va_vpub = [], [], [], [], [], [], []

    max_w = max(weights_by_pb.values())
    for pb_idx, ds in datasets_by_pb.items():
        d_arr = ds["deal"]
        tr_mask = d_arr < n_train_deals
        va_mask = ~tr_mask
        # Keep proportion w / max_w of train deals for exact partner mix
        tr_idx = np.flatnonzero(tr_mask)
        keep_frac = weights_by_pb[pb_idx] / max_w
        if keep_frac < 0.999:
            tr_idx = rng.choice(tr_idx, size=int(round(len(tr_idx) * keep_frac)), replace=False)
        tr_fs.append(ds["fs"][tr_idx])
        tr_hm.append(ds["hm"][tr_idx])
        tr_ret.append(ds["ret"][tr_idx])
        tr_pb.append(np.full(len(tr_idx), pb_idx, dtype=np.int64))

        va_idx = np.flatnonzero(va_mask)
        va_fs.append(ds["fs"][va_idx])
        va_hm.append(ds["hm"][va_idx])
        va_ret.append(ds["ret"][va_idx])
        va_pb.append(np.full(len(va_idx), pb_idx, dtype=np.int64))
        va_rem.append(ds["rem"][va_idx])
        va_deal.append(ds["deal"][va_idx])
        va_vpub.append(ds["vpub"][va_idx])

    X_fs_tr = np.concatenate(tr_fs, axis=0)
    X_hm_tr = np.concatenate(tr_hm, axis=0)
    y_tr = np.concatenate(tr_ret, axis=0)
    pb_tr = np.concatenate(tr_pb, axis=0)

    X_fs_va = np.concatenate(va_fs, axis=0)
    X_hm_va = np.concatenate(va_hm, axis=0)
    y_va = np.concatenate(va_ret, axis=0)
    pb_va = np.concatenate(va_pb, axis=0)
    rem_va = np.concatenate(va_rem, axis=0)
    vpub_va = np.concatenate(va_vpub, axis=0)

    # Layer 3A stats on val set (exact deployed v_pub & theoretical Bayes unconditional gap)
    vpub_by_pb = {}
    for pb_idx, name in enumerate(PARTNER_BUCKETS):
        m = pb_va == pb_idx
        res_q = y_va[m] - vpub_va[m]
        vpub_by_pb[name] = {
            "n_val_steps": int(m.sum()),
            "mean_ret_G": round(float(y_va[m].mean() * 4.0), 4),
            "mean_vpub_G": round(float(vpub_va[m].mean() * 4.0), 4),
            "mean_vpub_resid_G": round(float(res_q.mean() * 4.0), 4),
        }

    # Layer 3B: Train identical seed NoPartnerBucket vs WithPartnerBucket
    critics_out: dict[str, Any] = {}
    for mode_name, use_pb in (("no_partner_bucket", False), ("with_partner_bucket", True)):
        torch.manual_seed(seed)
        np.random.seed(seed)
        if use_pb:
            net: nn.Module = OracleCriticWithPartnerBucket(model_cfg, num_partner_buckets=len(PARTNER_BUCKETS)).to(device)
        else:
            net = PrivilegedOracleCriticV5(model_cfg).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-3)

        n_tr = len(y_tr)
        for ep in range(int(n_epochs)):
            net.train()
            perm = rng.permutation(n_tr)
            for s0 in range(0, n_tr, batch_size):
                bi = perm[s0 : s0 + batch_size]
                fs_t = torch.from_numpy(X_fs_tr[bi].astype(np.float32)).to(device)
                hm_t = torch.from_numpy(X_hm_tr[bi].astype(np.float32)).to(device)
                yt = torch.from_numpy(y_tr[bi]).to(device)
                pm_t = torch.zeros(len(bi), dtype=torch.long, device=device)
                ob_t = torch.full((len(bi),), OPP_BUCKET_V46_CHAMP, dtype=torch.long, device=device)
                pb_t = torch.from_numpy(pb_tr[bi]).to(device)
                opt.zero_grad()
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    pred = net(fs_t, hm_t, pm_t, ob_t, pb_t) if use_pb else net(fs_t, hm_t, pm_t, ob_t)
                    loss = F.mse_loss(pred.float(), yt.float())
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        # OOS Validation evaluation
        net.eval()
        preds = np.empty(len(y_va), dtype=np.float32)
        with torch.inference_mode():
            for s0 in range(0, len(y_va), batch_size):
                s1 = min(len(y_va), s0 + batch_size)
                fs_t = torch.from_numpy(X_fs_va[s0:s1].astype(np.float32)).to(device)
                hm_t = torch.from_numpy(X_hm_va[s0:s1].astype(np.float32)).to(device)
                pm_t = torch.zeros(s1 - s0, dtype=torch.long, device=device)
                ob_t = torch.full((s1 - s0,), OPP_BUCKET_V46_CHAMP, dtype=torch.long, device=device)
                pb_t = torch.from_numpy(pb_va[s0:s1]).to(device)
                with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    pr = net(fs_t, hm_t, pm_t, ob_t, pb_t) if use_pb else net(fs_t, hm_t, pm_t, ob_t)
                preds[s0:s1] = pr.float().cpu().numpy()

        err = y_va - preds
        var_y = float(np.var(y_va))
        oos_mse = float(np.mean(err * err))
        oos_ev = float(1.0 - np.var(err) / max(1e-8, var_y))

        by_pb_res = {}
        by_pb_early = {}
        for pb_idx, name in enumerate(PARTNER_BUCKETS):
            m = pb_va == pb_idx
            me = m & (rem_va >= 18)
            by_pb_res[name] = {
                "mean_resid_Q": round(float(err[m].mean()), 5),
                "mean_resid_G": round(float(err[m].mean() * 4.0), 4),
                "mse_Q": round(float(np.mean(err[m] ** 2)), 5),
                "ev": round(float(1.0 - np.var(err[m]) / max(1e-8, float(np.var(y_va[m])))), 4),
            }
            by_pb_early[name] = {
                "n_early": int(me.sum()),
                "mean_resid_G": round(float(err[me].mean() * 4.0), 4) if me.sum() > 0 else None,
            }

        res_gs = [by_pb_res[nm]["mean_resid_G"] for nm in PARTNER_BUCKETS]
        early_gs = [by_pb_early[nm]["mean_resid_G"] for nm in PARTNER_BUCKETS if by_pb_early[nm]["mean_resid_G"] is not None]
        critics_out[mode_name] = {
            "n_train_steps": int(n_tr),
            "n_val_steps": int(len(y_va)),
            "oos_mse_Q": round(oos_mse, 5),
            "oos_explained_var": round(oos_ev, 4),
            "max_partner_resid_gap_G": round(max(res_gs) - min(res_gs), 4),
            "max_early_partner_resid_gap_G": round(max(early_gs) - min(early_gs), 4),
            "by_partner_all": by_pb_res,
            "by_partner_early_ge18": by_pb_early,
        }
        del net, opt
        torch.cuda.empty_cache()

    return {
        "layer_3a_vpub_val": vpub_by_pb,
        "layer_3b_offline_critic": critics_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Exp 1.3: Critic partner-bucket residual audit.")
    parser.add_argument("--seed-base", type=int, default=610_000_000)
    parser.add_argument("--n-deals", type=int, default=300)
    parser.add_argument("--n-train-deals", type=int, default=220)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--amp-dtype", type=str, default="fp16")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args(argv)

    sp2._guard_seed_range(args.seed_base, args.n_deals)
    assert args.seed_base == 610_000_000 and args.n_deals <= 2000
    assert 0 < args.n_train_deals < args.n_deals
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    a100_net, _ = load_deploy_checkpoint(ev.DEFAULT_A100_CKPT, map_location=device)
    avg_net, _ = load_deploy_checkpoint(ev.DEFAULT_HCO_AVG_CKPT, map_location=device)
    win_net, _ = load_deploy_checkpoint(ev.DEFAULT_HCO_WIN_CKPT, map_location=device)
    v46_net, _ = load_v46_adapter(ev.DEFAULT_V46_CKPT, map_location=device)
    for m in (a100_net, avg_net, win_net, v46_net):
        m.eval()
    models = {"a100": a100_net, "hco_avg": avg_net, "hco_win": win_net, "v46": v46_net}
    model_cfg = a100_net.config

    deals = make_deals_v5(args.seed_base, args.n_deals)

    # Collect exact 5 rollout pools on same 300 deals (1,200 games each -> 6,000 games total)
    pool_specs = [
        ("hco_avg_T070", "hco_avg", 0.70, 20261701),
        ("hco_avg_T030", "hco_avg", 0.30, 20261702),
        ("hco_win_T025", "hco_win", 0.25, 20261703),
        ("v46_T020", "v46", 0.20, 20261704),
        ("a100_T020", "a100", 0.20, 20261705),
    ]
    pools: dict[str, dict[str, Any]] = {}
    return_table: dict[str, Any] = {}
    for pname, pk, ptemp, rseed in pool_specs:
        tp = time.perf_counter()
        ds = _collect_partner_rollouts(
            cpp, pk, ptemp, deals, models, device=device, amp_dtype=args.amp_dtype,
            chunk_size=args.chunk_size, rng_seed=rseed,
        )
        pools[pname] = ds
        deal_ev = ds["game_g_by_deal"].mean(axis=1)
        return_table[pname] = {
            "partner_key": pk,
            "partner_temp": ptemp,
            "n_games": int(ds["game_g_by_deal"].size),
            "n_hero_steps": int(len(ds["ret"])),
            "ev": sp2._ci_deal(deal_ev),
            "dl_pct": round(100.0 * float((ds["game_g_by_deal"] == -4.0).mean()), 2),
            "vpub_mean_G": round(float(ds["vpub"].mean() * 4.0), 4),
            "vpub_resid_mean_G": round(float((ds["ret"] - ds["vpub"]).mean() * 4.0), 4),
            "elapsed_s": round(time.perf_counter() - tp, 2),
        }
        print(
            f"  [Exp1.3 Pool {pname:12s}] EV={return_table[pname]['ev']['mean']:+.4f} {return_table[pname]['ev']['ci95']} "
            f"DL={return_table[pname]['dl_pct']:.1f}% vpub_resid={return_table[pname]['vpub_resid_mean_G']:+.4f}G "
            f"({return_table[pname]['elapsed_s']}s)",
            flush=True,
        )

    # Layer 3B: Compare Old regime (T=0.70, 35/25/20/20) vs New regime (T=0.30, 45/25/15/15)
    print("[Exp1.3] Running Offline Critic A/B (NoPartnerBucket vs WithPartnerBucket) on Old (T=0.70) & New (T=0.30)...", flush=True)
    regimes = {
        "old_T070_mix_35_25_20_20": (
            {0: pools["hco_avg_T070"], 1: pools["hco_win_T025"], 2: pools["v46_T020"], 3: pools["a100_T020"]},
            {0: 0.35, 1: 0.25, 2: 0.20, 3: 0.20},
        ),
        "new_T030_mix_45_25_15_15": (
            {0: pools["hco_avg_T030"], 1: pools["hco_win_T025"], 2: pools["v46_T020"], 3: pools["a100_T020"]},
            {0: 0.45, 1: 0.25, 2: 0.15, 3: 0.15},
        ),
    }
    regime_results = {}
    for rname, (ds_map, w_map) in regimes.items():
        res = _train_and_audit_critic_pair(
            ds_map, w_map, model_cfg, n_train_deals=args.n_train_deals, n_epochs=args.epochs, device=device,
        )
        regime_results[rname] = res
        c0 = res["layer_3b_offline_critic"]["no_partner_bucket"]
        c1 = res["layer_3b_offline_critic"]["with_partner_bucket"]
        print(
            f"  [Exp1.3 {rname}] NoPB: OOS_EV={c0['oos_explained_var']:.4f} MSE={c0['oos_mse_Q']:.5f} "
            f"gap_all={c0['max_partner_resid_gap_G']:.4f}G gap_early={c0['max_early_partner_resid_gap_G']:.4f}G | "
            f"WithPB: OOS_EV={c1['oos_explained_var']:.4f} MSE={c1['oos_mse_Q']:.5f} "
            f"gap_all={c1['max_partner_resid_gap_G']:.4f}G gap_early={c1['max_early_partner_resid_gap_G']:.4f}G",
            flush=True,
        )

    out = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed_base": int(args.seed_base),
        "n_deals": int(args.n_deals),
        "n_train_deals": int(args.n_train_deals),
        "n_val_deals": int(args.n_deals - args.n_train_deals),
        "epochs": int(args.epochs),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "weights_sha256": {
            "a100": ev._file_sha256(ev.DEFAULT_A100_CKPT),
            "hco_avg": ev._file_sha256(ev.DEFAULT_HCO_AVG_CKPT),
            "hco_win": ev._file_sha256(ev.DEFAULT_HCO_WIN_CKPT),
            "v46": ev._file_sha256(ev.DEFAULT_V46_CKPT),
        },
        "layer_3a_partner_return_table": return_table,
        "regimes": regime_results,
    }
    (out_dir / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Exp1.3] COMPLETE in {out['elapsed_s']}s -> {out_dir / 'summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
