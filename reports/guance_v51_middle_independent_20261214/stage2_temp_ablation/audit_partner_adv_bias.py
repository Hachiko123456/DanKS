"""Live-PPO Partner-Bucket Advantage Bias Audit (Zero-Cost Local Verification before Test C).

Runs the EXACT Stage-2 Step 2.1 Solo Critic warmup (4 updates x 1,024 games, seed=20261215,
A100 init, rollout_temp=0.75) for BOTH hco_avg_temp=0.70 and hco_avg_temp=0.30, then collects
the exact held-out u05 batch (1,024 games, Actor Update #1 input) without modifying any model
weights or project source files.

Directly measures on live PPO GAE (gamma=1.0, lam=0.95):
  1. Per-partner_bucket mean(return_G), mean(oracle_v_G), mean(raw_adv), mean(norm_adv_current),
     with episode-clustered SE, 95% CI, t-stat, and P(norm_adv_current > 0).
  2. Game-phase breakdown (early / mid / late steps) of partner_bucket advantage bias.
  3. 20-cell (partner_bucket x opponent_bucket) sample-size distribution vs min_regime_bucket_size.
  4. Exact before-vs-after Test C ((partner_bucket, opponent_bucket) zero-param centering) audit.
"""
from __future__ import annotations

from collections import defaultdict
import gc
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(r"D:\project\DanKS")
for sp in (str(REPO_ROOT / "versions/v5"), str(REPO_ROOT / "versions/v4"), str(REPO_ROOT)):
    if sp not in sys.path:
        sys.path.insert(0, sp)

from DanKS_v5.core import native_bridge
from DanKS_v5.core.schema import (
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_ANCHOR,
    OPP_BUCKET_PFSP_HIST,
    OPP_BUCKET_V46_CHAMP,
)
from DanKS_v5.model.network import DanKSv5Net
from DanKS_v5.rl.csr_buffer import CSRRolloutBuffer, EpisodeModeScheduler
from DanKS_v5.rl.gpu_batch_runner import (
    GPUBatchRunnerV5,
    SLOT_PFSP_0,
    SLOT_V46_CHAMP,
    SLOT_V5_CURRENT,
    SLOT_V5_HCO_AVG,
    SLOT_V5_HCO_WINNER,
)
from DanKS_v5.rl.ppo_trainer import PPOConfigV5, PPOTrainerV5, resolve_ppo_batch_budget
from DanKS_v5.rl.train_ppo_warmstart_v50 import (
    PFSPPoolV5,
    _load_v5_deploy_sd,
    _load_v5_init_model,
    _set_global_seed,
    build_sparring_episode_specs,
)
from DanKS_v5.rl.watchdog import AtomicCheckpointManager, TrainingWatchdog, WatchdogConfig

WEIGHTS = {
    "a100": REPO_ROOT / "runs/v50_final_eval/r4_ckpts/r4_i03_a100_exact.pt",
    "v46": REPO_ROOT / "runs/v46_cf_pi_eval/v46_r2_iter03_best_cand.pt",
    "hco_avg": REPO_ROOT / "runs/v50_final_eval/ckpts/v5_hco_room_avg_deploy.pt",
    "hco_win": REPO_ROOT / "runs/v50_final_eval/ckpts/v5_hco_winner_deploy.pt",
    "fabledan": REPO_ROOT / "build/kaggle_cpu_eval_phase1/isolated/weights/fabledan_weights.npz",
}

PARTNER_SLOT_TO_BUCKET = {
    SLOT_V5_HCO_AVG: (0, "hco_avg"),
    SLOT_V5_HCO_WINNER: (1, "hco_winner"),
    SLOT_V46_CHAMP: (2, "v46_champ"),
    SLOT_PFSP_0: (3, "anchor"),
}

OPP_BUCKET_NAMES = {
    OPP_BUCKET_V46_CHAMP: "v46",
    OPP_BUCKET_PFSP_ANCHOR: "anchor",
    OPP_BUCKET_PFSP_HIST: "pfsp_hist",
    OPP_BUCKET_HCO_WINNER: "hco_win",
    OPP_BUCKET_FABLEDAN: "fabledan",
}


def _clustered_mean_ci(ep_ids: np.ndarray, vals: np.ndarray) -> dict[str, Any]:
    """Episode-clustered mean, SE, 95% CI, and t-stat (ratio estimator across unequal step counts)."""
    if len(vals) == 0:
        return {"n_eps": 0, "n_steps": 0, "mean": None, "se": None, "ci95": [None, None], "t": None}
    by_ep: dict[int, list[float]] = defaultdict(list)
    for e, v in zip(ep_ids.tolist(), vals.tolist()):
        by_ep[int(e)].append(float(v))
    sums = np.array([sum(vs) for vs in by_ep.values()], dtype=np.float64)
    cnts = np.array([len(vs) for vs in by_ep.values()], dtype=np.float64)
    k = len(sums)
    tot_n = float(cnts.sum())
    mu = float(sums.sum() / tot_n)
    if k > 1:
        resid = sums - mu * cnts
        var_mu = float((k / (k - 1)) * np.sum(resid * resid) / (tot_n * tot_n))
        se = math.sqrt(max(0.0, var_mu))
    else:
        se = 0.0
    t_val = (mu / se) if se > 1e-12 else 0.0
    return {
        "n_eps": int(k),
        "n_steps": int(tot_n),
        "mean": round(mu, 5),
        "se": round(se, 5),
        "ci95": [round(mu - 1.96 * se, 5), round(mu + 1.96 * se, 5)],
        "t": round(t_val, 2),
    }


def _compute_test_c_norm_adv(
    raw_adv: np.ndarray,
    decision_mask: np.ndarray,
    partner_bucket: np.ndarray,
    opp_bucket: np.ndarray,
    min_bucket_size: int = 128,
    adv_eps: float = 1e-8,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Zero-parameter Test C normalization: center raw_adv within (partner_bucket, opp_bucket)."""
    dec_idx = np.flatnonzero(decision_mask)
    dec_pb = partner_bucket[dec_idx]
    dec_ob = opp_bucket[dec_idx]
    n_ob = int(dec_ob.max()) + 1 if dec_ob.size > 0 else 1
    dec_cell = dec_pb * n_ob + dec_ob

    global_mean = float(raw_adv[dec_idx].mean())
    pb_means: dict[int, float] = {}
    for pb in np.unique(dec_pb):
        m = dec_pb == pb
        pb_means[int(pb)] = float(raw_adv[dec_idx[m]].mean()) if int(m.sum()) >= 2 else global_mean

    demeaned = np.empty(dec_idx.size, dtype=np.float64)
    cell_sizes: dict[str, int] = {}
    fallbacks = 0
    for cell in np.unique(dec_cell):
        cm = dec_cell == cell
        c_idx = dec_idx[cm]
        pb = int(cell) // n_ob
        ob = int(cell) % n_ob
        p_name = [v[1] for v in PARTNER_SLOT_TO_BUCKET.values() if v[0] == pb][0]
        o_name = OPP_BUCKET_NAMES.get(ob, f"ob{ob}")
        cell_sizes[f"{p_name}__vs__{o_name}"] = int(c_idx.size)
        if int(c_idx.size) >= min_bucket_size:
            mu = float(raw_adv[c_idx].mean())
        else:
            mu = pb_means.get(pb, global_mean)
            fallbacks += 1
        demeaned[cm] = raw_adv[c_idx] - mu

    g_std = float(demeaned.std()) + adv_eps
    out = np.zeros_like(raw_adv, dtype=np.float64)
    out[dec_idx] = demeaned / g_std
    return out, {
        "n_cells": len(cell_sizes),
        "min_cell_steps": min(cell_sizes.values()) if cell_sizes else 0,
        "p10_cell_steps": int(np.percentile(list(cell_sizes.values()), 10)) if cell_sizes else 0,
        "median_cell_steps": int(np.median(list(cell_sizes.values()))) if cell_sizes else 0,
        "max_cell_steps": max(cell_sizes.values()) if cell_sizes else 0,
        "fallbacks_at_min128": fallbacks,
        "cell_sizes": cell_sizes,
    }


def run_arm_audit(
    hco_avg_temp: float,
    seed: int = 20261215,
    warmup_games_per_update: int = 512,
    probe_games: int = 1024,
    warmup_updates: int = 4,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n================ AUDIT hco_avg_temp={hco_avg_temp:.2f} (seed={seed}) ================", flush=True)
    _set_global_seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cpp = native_bridge.require_native_module()

    model, _ = _load_v5_init_model(str(WEIGHTS["a100"]), smoke=False, device=device)
    model_cfg = model.config
    bc_deploy_sd = model.deploy_state_dict()

    ref_model = DanKSv5Net(model_cfg, deploy_only=True).to(device)
    ref_model.load_state_dict(bc_deploy_sd, strict=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    hco_winner_sd = _load_v5_deploy_sd(str(WEIGHTS["hco_win"]), expected_config=model_cfg)
    hco_avg_sd = _load_v5_deploy_sd(str(WEIGHTS["hco_avg"]), expected_config=model_cfg)

    tok_budget, step_budget = resolve_ppo_batch_budget(device)
    ppo_cfg = PPOConfigV5(
        actor_lr=1.5e-5,
        actor_lr_min=5e-6,
        belief_lr=5e-5,
        v_pub_lr=2.0e-4,
        critic_lr=3e-4,
        ppo_epochs=2,
        clip_eps=0.15,
        ent_coef=0.001,
        belief_coef=0.25,
        ref_kl_coef=0.02,
        ref_kl_coef_end=0.02,
        ref_kl_fwd_weight=0.25,
        ref_kl_ema_tau=0.0,
        logit_l2_coef=1e-4,
        rollout_temperature=0.75,
        max_action_tokens=tok_budget,
        max_steps_per_batch=step_budget,
        min_tail_steps=16,
        critic_warmup_updates=warmup_updates,
        critic_warmup_min_updates=warmup_updates,
        critic_warmup_target_ev=0.20,
        critic_warmup_strict=True,
        actor_lr_warmup_updates=3,
        actor_lr_decay_updates=40,
        use_amp=(device.type == "cuda"),
        amp_dtype="auto",
        detach_v_pub=True,
        minibatch_seed=seed,
        normalize_adv_by_regime=True,
        min_regime_bucket_size=128,
    )

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ckpt_mgr = AtomicCheckpointManager(td_p / "ckpts", min_delta=0.0)
        watchdog = TrainingWatchdog(WatchdogConfig(critic_warmup_updates=warmup_updates, min_change_rate=0.0))
        trainer = PPOTrainerV5(model, ppo_cfg, device=device, watchdog=watchdog, checkpoint_manager=ckpt_mgr, ref_model=ref_model)
        pfsp_pool = PFSPPoolV5(model_config=model_cfg, pool_dir=td_p / "pfsp", max_pool_size=12)
        pfsp_pool.add_snapshot(bc_deploy_sd, step=0, entry_id="pfsp_anchor_bc", pinned=True)
        pfsp_pool.add_snapshot(hco_winner_sd, step=0, entry_id="pfsp_anchor_hco_winner", pinned=True)

        mode_scheduler = EpisodeModeScheduler(target_wild_grad_ratio=0.45, seed=seed + 13)
        sched_rng = np.random.default_rng(seed + 37)

        frozen_anchor_slot = SLOT_PFSP_0
        runner = GPUBatchRunnerV5(
            model_config=model_cfg,
            initial_v5_slots={
                SLOT_V5_CURRENT: model,
                SLOT_V5_HCO_AVG: hco_avg_sd,
                SLOT_V5_HCO_WINNER: hco_winner_sd,
                frozen_anchor_slot: bc_deploy_sd,
            },
            device=device,
            max_batch=256,
            max_actions_per_batch=65536,
            enable_fabledan=True,
            fabledan_weights_path=str(WEIGHTS["fabledan"]),
            v46_champ_ckpt=str(WEIGHTS["v46"]),
            amp_dtype="auto",
            seed=seed + 101,
        )

        def refresh_pfsp(upd_idx: int):
            chosen = pfsp_pool.sample_distinct_entries(3, sched_rng, current_update=upd_idx)
            active = []
            for idx, entry in enumerate(chosen):
                slot_id = SLOT_PFSP_0 + 1 + idx
                runner.update_slot_weights(slot_id, pfsp_pool.get_deploy_state_dict(entry.entry_id))
                active.append((slot_id, entry))
            return active

        # Consume the exact same initial startup call RNG? No — startup verify uses its own fresh RNG (seed+999)
        next_ep = 1
        warmup_logs: list[dict[str, Any]] = []
        with cpp.BatchedEnvPool(num_envs=128, num_threads=8, max_actions_per_batch=65536, max_steps_per_game=512) as pool:
            for u in range(1, warmup_updates + 2):
                cur_games = warmup_games_per_update if u <= warmup_updates else probe_games
                runner.update_slot_weights(SLOT_V5_CURRENT, trainer.model)
                active_pfsp = refresh_pfsp(trainer.update_step + 1)
                specs, _ = build_sparring_episode_specs(
                    num_games=cur_games,
                    start_episode_id=next_ep,
                    rng=sched_rng,
                    mode_scheduler=mode_scheduler,
                    active_pfsp=active_pfsp,
                    has_v46=True,
                    has_fabledan=True,
                    v5_current_temp=0.75,
                    hco_avg_temp=hco_avg_temp,
                    training_mode="solo",
                    frozen_anchor_slot=frozen_anchor_slot,
                )
                next_ep += cur_games

                t_c = time.perf_counter()
                col = runner.collect_rollout_batch(
                    pool,
                    specs,
                    oracle_model=trainer.model,
                    oracle_batch_size=512,
                    compute_gae=True,
                    gamma=ppo_cfg.gamma,
                    gae_lambda=ppo_cfg.gae_lambda,
                    normalize_adv=True,
                    normalize_adv_by_regime=True,
                    min_regime_bucket_size=128,
                    min_batch=64,
                    max_wait_us=300,
                )
                buf: CSRRolloutBuffer = col["buffer"]
                if u <= warmup_updates:
                    upd = trainer.update(buf, recompute_gae=False)
                    w_info = {
                        "u": u,
                        "games": cur_games,
                        "in_warmup": bool(upd.in_critic_warmup),
                        "critic_loss": round(float(upd.critic_loss), 5),
                        "oracle_ev_pre_mc": round(float(upd.oracle_ev_pre_mc), 5),
                        "v_pub_ev": round(float(upd.v_pub_ev), 5),
                        "sec": round(time.perf_counter() - t_c, 1),
                    }
                    warmup_logs.append(w_info)
                    print(f"  [WARMUP u={u}] {w_info}", flush=True)
                    buf.clear()
                else:
                    # Held-out u05 batch: EXACT input to Actor Update #1!
                    assert buf.episode_id is not None and buf.decision_mask is not None
                    assert buf.raw_advantages is not None and buf.advantages is not None
                    assert buf.returns is not None and buf.old_value is not None and buf.opponent_bucket is not None

                    ep_to_pb: dict[int, int] = {}
                    for sp in specs:
                        p_slot = int(sp["seat_slot_id"][2])
                        assert p_slot in PARTNER_SLOT_TO_BUCKET, f"Unexpected partner slot {p_slot}"
                        ep_to_pb[int(sp["episode_id"])] = PARTNER_SLOT_TO_BUCKET[p_slot][0]

                    ep_ids = np.asarray(buf.episode_id, dtype=np.int64)
                    dec_mask = np.asarray(buf.decision_mask, dtype=bool)
                    raw_adv = np.asarray(buf.raw_advantages, dtype=np.float64)
                    cur_adv = np.asarray(buf.advantages, dtype=np.float64)
                    rets = np.asarray(buf.returns, dtype=np.float64)
                    vals = np.asarray(buf.old_value, dtype=np.float64)
                    obs = np.asarray(buf.opponent_bucket, dtype=np.int64)
                    pbs = np.array([ep_to_pb[int(e)] for e in ep_ids], dtype=np.int64)

                    # Compute step index within each episode (0, 1, 2, ...)
                    step_in_ep = np.zeros_like(ep_ids)
                    ep_step_counter: dict[int, int] = defaultdict(int)
                    for idx_s, e_id in enumerate(ep_ids.tolist()):
                        step_in_ep[idx_s] = ep_step_counter[e_id]
                        ep_step_counter[e_id] += 1

                    # Oracle MC explained variance on this fresh u05 batch
                    mc_var = float(np.var(rets[dec_mask]))
                    oracle_ev_u05 = float(1.0 - np.var(rets[dec_mask] - vals[dec_mask]) / mc_var) if mc_var > 1e-12 else 0.0

                    # Compute Test C normalized advantages
                    testc_adv, cell_stats = _compute_test_c_norm_adv(
                        raw_adv, dec_mask, pbs, obs, min_bucket_size=128
                    )

                    # Per-partner_bucket stats on decision steps
                    by_partner: dict[str, Any] = {}
                    for pb_id, pb_name in sorted(PARTNER_SLOT_TO_BUCKET.values()):
                        m = dec_mask & (pbs == pb_id)
                        by_partner[pb_name] = {
                            "return_G": _clustered_mean_ci(ep_ids[m], 4.0 * rets[m]),
                            "oracle_v_G": _clustered_mean_ci(ep_ids[m], 4.0 * vals[m]),
                            "residual_G": _clustered_mean_ci(ep_ids[m], 4.0 * (rets[m] - vals[m])),
                            "raw_adv": _clustered_mean_ci(ep_ids[m], raw_adv[m]),
                            "cur_norm_adv": _clustered_mean_ci(ep_ids[m], cur_adv[m]),
                            "testc_norm_adv": _clustered_mean_ci(ep_ids[m], testc_adv[m]),
                            "cur_pos_pct": round(float((cur_adv[m] > 0.0).mean() * 100.0), 2),
                            "testc_pos_pct": round(float((testc_adv[m] > 0.0).mean() * 100.0), 2),
                        }

                    # Phase breakdown (early: step 0..5, mid: 6..15, late: >=16)
                    by_phase: dict[str, Any] = {}
                    for ph_name, lo_s, hi_s in (("early_0_5", 0, 5), ("mid_6_15", 6, 15), ("late_ge16", 16, 999)):
                        ph_d: dict[str, Any] = {}
                        for pb_id, pb_name in sorted(PARTNER_SLOT_TO_BUCKET.values()):
                            m = dec_mask & (pbs == pb_id) & (step_in_ep >= lo_s) & (step_in_ep <= hi_s)
                            ph_d[pb_name] = {
                                "cur_norm_adv": _clustered_mean_ci(ep_ids[m], cur_adv[m]),
                                "testc_norm_adv": _clustered_mean_ci(ep_ids[m], testc_adv[m]),
                            }
                        by_phase[ph_name] = ph_d

                    # Between-partner variance fraction of cur_norm_adv vs testc_norm_adv
                    tot_var_cur = float(np.var(cur_adv[dec_mask]))
                    tot_var_tc = float(np.var(testc_adv[dec_mask]))
                    # Exact ANOVA SS_between / SS_total for partner_bucket
                    def between_r2(arr: np.ndarray) -> float:
                        v = arr[dec_mask]
                        gm = float(v.mean())
                        ss_tot = float(np.sum((v - gm) ** 2))
                        ss_bet = 0.0
                        for pb_id in range(4):
                            pm = pbs[dec_mask] == pb_id
                            if pm.any():
                                ss_bet += float(pm.sum()) * (float(v[pm].mean()) - gm) ** 2
                        return ss_bet / ss_tot if ss_tot > 1e-12 else 0.0

                    # Action-sign flip rate between cur_adv and testc_adv
                    sign_flip_pct = float((np.sign(cur_adv[dec_mask]) != np.sign(testc_adv[dec_mask])).mean() * 100.0)
                    hco_m = dec_mask & (pbs == 0)
                    hco_flip_pct = float((np.sign(cur_adv[hco_m]) != np.sign(testc_adv[hco_m])).mean() * 100.0)
                    anc_m = dec_mask & (pbs == 3)
                    anc_flip_pct = float((np.sign(cur_adv[anc_m]) != np.sign(testc_adv[anc_m])).mean() * 100.0)

                    res = {
                        "hco_avg_temp": hco_avg_temp,
                        "seed": seed,
                        "warmup_games_per_update": warmup_games_per_update,
                        "probe_games": probe_games,
                        "warmup_updates": warmup_updates,
                        "elapsed_s": round(time.perf_counter() - t0, 1),
                        "warmup_logs": warmup_logs,
                        "u05_n_decision_steps": int(dec_mask.sum()),
                        "u05_oracle_ev_pre_mc": round(oracle_ev_u05, 5),
                        "by_partner": by_partner,
                        "by_phase": by_phase,
                        "cell_stats_20": cell_stats,
                        "partner_r2_cur_norm_adv_pct": round(between_r2(cur_adv) * 100.0, 3),
                        "partner_r2_testc_norm_adv_pct": round(between_r2(testc_adv) * 100.0, 5),
                        "sign_flip_all_pct": round(sign_flip_pct, 2),
                        "sign_flip_hco_avg_pct": round(hco_flip_pct, 2),
                        "sign_flip_anchor_pct": round(anc_flip_pct, 2),
                        "cur_std": round(math.sqrt(tot_var_cur), 5),
                        "testc_std": round(math.sqrt(tot_var_tc), 5),
                    }
                    buf.clear()

    del runner, trainer, model, ref_model
    torch.cuda.empty_cache()
    gc.collect()
    return res


def main() -> int:
    out_dir = REPO_ROOT / "reports/guance_v51_middle_independent_20261214/stage2_temp_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for temp in (0.70, 0.30):
        key = f"T{int(round(temp * 100)):03d}"
        results[key] = run_arm_audit(hco_avg_temp=temp)

    out_json = out_dir / "partner_adv_bias_audit.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ SUMMARY TABLE ================")
    for key, r in results.items():
        print(
            f"\n[{key} | hco_avg_temp={r['hco_avg_temp']:.2f} | u05 pre_mc_ev={r['u05_oracle_ev_pre_mc']:.4f} | "
            f"sign_flip all={r['sign_flip_all_pct']:.2f}% hco_avg={r['sign_flip_hco_avg_pct']:.2f}% anchor={r['sign_flip_anchor_pct']:.2f}% | "
            f"partner_R2 cur={r['partner_r2_cur_norm_adv_pct']:.3f}% -> testC={r['partner_r2_testc_norm_adv_pct']:.5f}%]"
        )
        print(f"  {'partner':11s} {'eps':>4s} {'steps':>5s} | {'ret_G':>7s} {'v_G':>7s} {'res_G':>7s} | {'cur_adv [95% CI] (t)':>31s} | {'P(>0)':>6s} | {'testC_adv':>9s} {'P(>0)':>6s}")
        for pn in ("hco_avg", "hco_winner", "v46_champ", "anchor"):
            d = r["by_partner"][pn]
            ca = d["cur_norm_adv"]
            ta = d["testc_norm_adv"]
            print(
                f"  {pn:11s} {ca['n_eps']:4d} {ca['n_steps']:5d} | "
                f"{d['return_G']['mean']:+7.3f} {d['oracle_v_G']['mean']:+7.3f} {d['residual_G']['mean']:+7.3f} | "
                f"{ca['mean']:+7.4f} [{ca['ci95'][0]:+7.4f},{ca['ci95'][1]:+7.4f}] ({ca['t']:+5.2f}) | "
                f"{d['cur_pos_pct']:5.1f}% | {ta['mean']:+9.5f} {d['testc_pos_pct']:5.1f}%"
            )
        cs = r["cell_stats_20"]
        print(
            f"  20 cells (partner x opp): min={cs['min_cell_steps']} p10={cs['p10_cell_steps']} "
            f"med={cs['median_cell_steps']} max={cs['max_cell_steps']} fallbacks(<128)={cs['fallbacks_at_min128']}"
        )
        for ph in ("early_0_5", "mid_6_15", "late_ge16"):
            s = " | ".join(f"{pn}={r['by_phase'][ph][pn]['cur_norm_adv']['mean']:+.4f}({r['by_phase'][ph][pn]['cur_norm_adv']['t']:+.1f})" for pn in ("hco_avg", "hco_winner", "v46_champ", "anchor"))
            print(f"  phase {ph:9s} cur_adv: {s}")
    print(f"\nSaved -> {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
