"""Stage 5 Controlled PPO Trainer for DanKS v5 Dual Shared-Hand (`danks_v5_dual_shared_v1`).

Supports strictly paired multi-arm experiments with split RNG streams:
  - ``--arm shared_full``       : 132d partner state zero-init residual + exact partner belief
                                  override + 16d per-action partner synergy zero-init residual.
  - ``--arm shared_state_only`` : 132d partner state zero-init residual + exact partner belief
                                  override (no per-action synergy residual; clean ablation).
  - ``--arm blind_control``     : identical budget, identical deals, identical opponent pool,
                                  ``shared_partner_hand=False`` (paired ΔG_shared_pkg = Shared - Control).

Key guarantees:
  1. Strict RNG stream isolation: ``deal_rng`` is 100% independent of ``opp_rng`` and model arm,
     guaranteeing identical dealt hands across ``shared_full`` and ``blind_control``.
  2. Strict ``v51-dual-u0080`` SHA-256 verification (no silent fallback to A100) and verified
     Step-0 lossless warmstart at startup.
  3. Training rollout uses hardware AMP; periodic Dev-Select (615_000_000, 300 deals) monitoring
     strictly runs in FP32 with TF32 disabled via ``runner.precision_context`` and restores
     training AMP/TF32 settings immediately on exit.
  4. Mixed blind + optional Shared-Hand PFSP sparring inside one C++20 ``BatchedEnvPool``.
  5. Full reproducibility archive: ``manifest.json``, ``ppo_metrics.jsonl``, periodic Dev-Select
     evaluations (with 4 cooperation defect metrics + per-game digest), resumable trainer state,
     and deployable ``.pt`` checkpoints.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _V5_ROOT.parents[1] if _V5_ROOT.parent.name == "versions" else _V5_ROOT.parent
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge
from DanKS_v5.core.schema import (
    ACTION_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_ANCHOR,
    OPP_BUCKET_PFSP_HIST,
    OPP_BUCKET_V46_CHAMP,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    SHARED_SCHEMA_SHA256,
    SHARED_SCHEMA_VERSION,
    STATE_DIM,
)
from DanKS_v5.model.fabledan_gpu import BatchedTorchFableModel, _resolve_default_fabledan_weights
from DanKS_v5.model.network import (
    DanKSv5Net,
    ModelConfig,
    load_deploy_checkpoint,
    load_v5_deploy_into_shared,
)
from DanKS_v5.model.v46_adapter import load_v46_adapter
from DanKS_v5.rl.csr_buffer import CSRRolloutBuffer, PARTNER_MODE_SELFPLAY
from DanKS_v5.rl.diag_dual_shared_step1_3 import (
    EXPECTED_U0080_SHA256,
    compute_coop_defect_metrics,
    make_deals_v5,
    verify_checkpoint_sha256,
)
from DanKS_v5.rl.gpu_batch_runner import (
    GPUBatchRunnerV5,
    SLOT_FABLEDAN,
    SLOT_PFSP_0,
    SLOT_PFSP_1,
    SLOT_PFSP_2,
    SLOT_PFSP_3,
    SLOT_V5_CURRENT,
    SLOT_V5_HCO_AVG,
    SLOT_V5_HCO_WINNER,
    SLOT_V46_CHAMP,
)
from DanKS_v5.rl.ppo_trainer import PPOConfigV5, PPOTrainerV5, resolve_ppo_batch_budget
from DanKS_v5.rl.watchdog import _atomic_save_json

DEFAULT_U0080_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
DEFAULT_A100_CKPT = _REPO_ROOT / "runs/v50_final_eval/r4_ckpts/r4_i03_a100_exact.pt"
DEFAULT_V46_CKPT = _REPO_ROOT / "runs/v46_cf_pi_eval/v46_r2_iter03_best_cand.pt"
DEFAULT_HCO_AVG_CKPT = _REPO_ROOT / "runs/v50_final_eval/ckpts/v5_hco_room_avg_deploy.pt"
DEFAULT_HCO_WIN_CKPT = _REPO_ROOT / "runs/v50_final_eval/ckpts/v5_hco_winner_deploy.pt"


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_step0_equivalence(init_ckpt: Path, cfg_kwargs: dict[str, Any]) -> float:
    """Assert architecture-only zero-init parity (`use_partner_belief_override=False`) < 1e-5."""
    cpp = native_bridge.require_native_module()
    base_net, _ = load_deploy_checkpoint(init_ckpt, map_location="cpu")
    base_net.eval()
    shared_no_ovr, _ = load_v5_deploy_into_shared(
        init_ckpt,
        use_partner_belief_override=False,
        use_partner_action_synergy=bool(cfg_kwargs["use_partner_action_synergy"]),
        partner_hidden_dim=int(cfg_kwargs["partner_hidden_dim"]),
        partner_synergy_hidden_dim=int(cfg_kwargs["partner_synergy_hidden_dim"]),
        deploy_only=True,
        map_location="cpu",
    )
    shared_no_ovr.eval()
    t = cpp.FastTable()
    t.reset_seeded(800_000_007)
    max_diff = 0.0
    for _ in range(6):
        if t.done:
            break
        seat = int(t.current_seat)
        n_act = int(t.legal_actions_arrays()[0].shape[0])
        s = np.empty((STATE_DIM,), dtype=np.float32)
        h = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
        a = np.empty((n_act, ACTION_DIM), dtype=np.float32)
        ps = np.empty((PARTNER_STATE_DIM,), dtype=np.float32)
        pb = np.empty((PARTNER_BELIEF_GT_DIM,), dtype=np.float32)
        syn = np.empty((n_act, PARTNER_SYNERGY_DIM), dtype=np.float32)
        t.encode_public_state_into(seat, s, h)
        t.encode_actions_into(seat, a)
        t.encode_shared_partner_into(seat, ps, pb, syn)
        off = torch.tensor([0, n_act], dtype=torch.int64)
        with torch.no_grad():
            o0 = base_net.forward_public(
                torch.from_numpy(s[None]), torch.from_numpy(h[None]), torch.from_numpy(a), off, return_belief=False
            )
            o1 = shared_no_ovr.forward_public(
                torch.from_numpy(s[None]),
                torch.from_numpy(h[None]),
                torch.from_numpy(a),
                off,
                return_belief=False,
                partner_state=torch.from_numpy(ps[None]),
                partner_belief_gt=torch.from_numpy(pb[None]),
                action_synergy=torch.from_numpy(syn),
            )
        max_diff = max(max_diff, float((o0.flat_logits - o1.flat_logits).abs().max().item()))
        t.step(0)
    if max_diff >= 1e-5:
        raise RuntimeError(f"Step-0 lossless warmstart check FAILED: max|dlogit|={max_diff:.3e}")
    return max_diff


def _eval_dev_vs_anchor(
    *,
    model: DanKSv5Net,
    deals: list[dict[str, Any]],
    runner: GPUBatchRunnerV5,
    pool: Any,
    anchor_slot: int,
    team_shared_mask: int,
    min_batch: int = 32,
    eval_amp_dtype: str = "float32",
    eval_allow_tf32: bool = False,
) -> dict[str, Any]:
    """Run deterministic FP32 (TF32-off) eval and restore runner's training AMP/TF32 on exit."""
    cpp = native_bridge.require_native_module()
    runner.update_slot_weights(SLOT_V5_CURRENT, model)
    specs = []
    ep_id = 0
    for idx_d, d in enumerate(deals):
        dealt = np.asarray(d["dealt"], dtype=np.uint8)
        lvl = int(d["lvl_idx"])
        fp = int(d["fp"])
        seed = int(d.get("seed", 615_000_000 + idx_d))
        for shift in (0, 1):
            specs.append(
                cpp.EpisodeSpec(
                    episode_id=ep_id,
                    seed=seed,
                    level_opt=lvl,
                    fp_opt=fp,
                    seat_shift=shift,
                    partner_mode=PARTNER_MODE_SELFPLAY,
                    opponent_bucket=OPP_BUCKET_PFSP_ANCHOR,
                    record_seat_mask=0b0101,
                    team_shared_mask=team_shared_mask,
                    seat_slot_id=(SLOT_V5_CURRENT, anchor_slot, SLOT_V5_CURRENT, anchor_slot),
                    seat_temp=(0.0, 0.0, 0.0, 0.0),
                    dealt_hands=dealt,
                )
            )
            ep_id += 1
    with runner.precision_context(amp_dtype=eval_amp_dtype, allow_tf32=eval_allow_tf32):
        pool.start_episodes(specs)
        runner.run_pool(pool, min_batch=min_batch, max_wait_us=250)
        packed, summaries = pool.drain_completed_rollout()
    res = compute_coop_defect_metrics(packed, summaries)
    res["deal_g_means"] = [round(float(x), 4) for x in res["deal_g_means"].tolist()]
    res["eval_amp_dtype"] = str(eval_amp_dtype)
    res["eval_allow_tf32"] = bool(eval_allow_tf32)
    res.pop("per_game_records", None)
    return res


def _build_update_specs(
    *,
    cpp: Any,
    update_idx: int,
    games_per_update: int,
    seed_base: int,
    deal_rng: np.random.Generator,
    opp_rng: np.random.Generator,
    arm: str,
    rollout_temp: float,
    opp_temp: float,
    available_opps: list[tuple[str, int, int, float]],
    shared_pfsp_slots: list[int],
    shared_pfsp_prob: float,
) -> tuple[list[Any], dict[str, int]]:
    """Build strictly balanced EpisodeSpecs with split deal & opponent RNG streams."""
    specs: list[Any] = []
    opp_counts: Counter[str] = Counter()
    names = [x[0] for x in available_opps]
    probs = np.array([x[3] for x in available_opps], dtype=np.float64)
    probs = probs / probs.sum()

    base_ep = (update_idx - 1) * games_per_update
    team0_shared = 0b01 if arm != "blind_control" else 0b00

    for g in range(games_per_update):
        deal_seed = int(seed_base + base_ep + g)
        lvl_opt = int(deal_rng.integers(0, 13))
        fp_opt = int((base_ep + g) % 4)  # exact 25% per seat first-player balance!
        shift = 0

        use_sh_pfsp = (
            arm != "blind_control"
            and len(shared_pfsp_slots) > 0
            and shared_pfsp_prob > 0.0
            and float(opp_rng.random()) < shared_pfsp_prob
        )
        if use_sh_pfsp:
            opp_slot = int(shared_pfsp_slots[int(opp_rng.integers(0, len(shared_pfsp_slots)))])
            opp_bucket = OPP_BUCKET_PFSP_HIST
            opp_name = f"shared_pfsp_slot{opp_slot}"
            is_vac = 0
            ts_mask = 0b11  # both teams see partner hand in Shared-PFSP self-play!
        else:
            pick = int(opp_rng.choice(len(available_opps), p=probs))
            opp_name, opp_slot, opp_bucket, _ = available_opps[pick]
            is_vac = 1 if opp_slot == SLOT_FABLEDAN else 0
            ts_mask = team0_shared

        opp_counts[opp_name] += 1
        specs.append(
            cpp.EpisodeSpec(
                episode_id=base_ep + g,
                seed=deal_seed,
                level_opt=lvl_opt,
                fp_opt=fp_opt,
                seat_shift=shift,
                partner_mode=PARTNER_MODE_SELFPLAY,
                opponent_bucket=opp_bucket,
                is_vaccine=is_vac,
                record_seat_mask=0b0101,
                team_shared_mask=ts_mask,
                seat_slot_id=(SLOT_V5_CURRENT, opp_slot, SLOT_V5_CURRENT, opp_slot),
                seat_temp=(rollout_temp, opp_temp, rollout_temp, opp_temp),
            )
        )
    return specs, dict(opp_counts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DanKS v5 Dual Shared-Hand Controlled PPO Trainer.")
    parser.add_argument(
        "--arm",
        type=str,
        choices=("shared_full", "shared_state_only", "blind_control"),
        default="shared_full",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--init-ckpt", type=Path, default=DEFAULT_U0080_CKPT)
    parser.add_argument(
        "--expected-init-sha256",
        type=str,
        default=EXPECTED_U0080_SHA256,
        help="Required full SHA-256 of --init-ckpt (default: frozen v51-dual-u0080; fail closed on mismatch).",
    )
    parser.add_argument(
        "--allow-non-u0080",
        action="store_true",
        help="Explicitly disable the default u0080 SHA-256 lock (for custom experiments only).",
    )
    parser.add_argument("--anchor-ckpt", type=Path, default=None, help="Blind dual anchor (defaults to --init-ckpt)")
    parser.add_argument("--v46-ckpt", type=Path, default=DEFAULT_V46_CKPT)
    parser.add_argument("--hco-avg-ckpt", type=Path, default=DEFAULT_HCO_AVG_CKPT)
    parser.add_argument("--hco-win-ckpt", type=Path, default=DEFAULT_HCO_WIN_CKPT)
    parser.add_argument("--fabledan-weights", type=str, default="")
    parser.add_argument("--disable-fabledan", action="store_true")

    parser.add_argument("--seed", type=int, default=20261215)
    parser.add_argument("--train-seed-base", type=int, default=200_000_000)
    parser.add_argument("--dev-seed-base", type=int, default=615_000_000)
    parser.add_argument("--games-per-update", type=int, default=512)
    parser.add_argument("--warmup-updates", type=int, default=4)
    parser.add_argument("--actor-updates", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-deals", type=int, default=300)
    parser.add_argument("--milestone-every", type=int, default=10)

    parser.add_argument("--actor-lr", type=float, default=2.0e-5)
    parser.add_argument("--actor-lr-min", type=float, default=6.0e-6)
    parser.add_argument("--partner-lr", type=float, default=None, help="Differential LR for partner residual branches (defaults to --actor-lr)")
    parser.add_argument("--partner-lr-min", type=float, default=None, help="Cosine min LR for partner residual branches")
    parser.add_argument("--freeze-base-backbone", action="store_true", help="Freeze all 20.55M base u0080 backbone params (train ONLY 342k partner residual branches + critic)")
    parser.add_argument("--freeze-belief-head", action="store_true", help="Freeze BeliefHeadV5 weights to prevent belief OOD drift")
    parser.add_argument("--critic-lr", type=float, default=3.0e-4)
    parser.add_argument("--belief-lr", type=float, default=1.0e-4)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--clip-eps", type=float, default=0.15)
    parser.add_argument("--rollout-temp", type=float, default=0.70)
    parser.add_argument("--opp-temp", type=float, default=0.20)
    parser.add_argument("--ref-kl-coef", type=float, default=0.015)
    parser.add_argument("--ref-kl-coef-end", type=float, default=0.002)
    parser.add_argument("--ref-kl-decay-updates", type=int, default=40)
    parser.add_argument("--ref-kl-ema-tau", type=float, default=0.0)
    parser.add_argument("--ent-coef", type=float, default=0.0015)
    parser.add_argument("--belief-coef", type=float, default=0.25)

    parser.add_argument("--shared-pfsp-prob", type=float, default=0.0, help="Stage 2 Shared-PFSP mix (0 in Stage 1)")
    parser.add_argument("--shared-pfsp-every", type=int, default=15)
    parser.add_argument(
        "--use-partner-belief-override",
        action="store_true",
        help="Opt-in hard 0/1 partner belief override (default False: Step 2-3 probe showed -0.092 Step-0 OOD shock on frozen u0080; zero-init 132d+16d residual branches already carry full exact info with zero OOD).",
    )
    parser.add_argument("--partner-hidden-dim", type=int, default=256)
    parser.add_argument("--partner-synergy-hidden-dim", type=int, default=128)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp-dtype", type=str, default="auto")
    parser.add_argument("--save-full-state", action="store_true")
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    milestones_dir = args.out_dir / "milestones"
    milestones_dir.mkdir(parents=True, exist_ok=True)

    cpp = native_bridge.require_native_module()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    init_ckpt = args.init_ckpt
    init_sha = verify_checkpoint_sha256(
        init_ckpt,
        None if args.allow_non_u0080 else args.expected_init_sha256,
        label="init checkpoint (--init-ckpt)",
    )
    if args.anchor_ckpt is not None:
        anchor_ckpt = args.anchor_ckpt
        if not anchor_ckpt.is_file():
            raise FileNotFoundError(f"Explicit --anchor-ckpt not found: {anchor_ckpt}")
    else:
        anchor_ckpt = init_ckpt
    _ = init_sha

    is_shared = args.arm != "blind_control"
    use_syn = args.arm == "shared_full"

    step0_diff: float | None = None
    if is_shared:
        step0_diff = _verify_step0_equivalence(
            init_ckpt,
            {
                "use_partner_action_synergy": use_syn,
                "partner_hidden_dim": args.partner_hidden_dim,
                "partner_synergy_hidden_dim": args.partner_synergy_hidden_dim,
            },
        )
        print(f"[INIT] Step-0 lossless warmstart verified: max|dlogit|={step0_diff:.3e}", flush=True)
        model, init_meta = load_v5_deploy_into_shared(
            init_ckpt,
            use_partner_belief_override=bool(args.use_partner_belief_override),
            use_partner_action_synergy=use_syn,
            partner_hidden_dim=args.partner_hidden_dim,
            partner_synergy_hidden_dim=args.partner_synergy_hidden_dim,
            deploy_only=False,
            map_location=device,
        )
    else:
        base_dep, init_meta = load_deploy_checkpoint(init_ckpt, map_location="cpu")
        model = DanKSv5Net(base_dep.config, deploy_only=False).to(device)
        model.load_state_dict(base_dep.deploy_state_dict(), strict=False)

    # Reference model for Ref-KL
    if args.ref_kl_ema_tau > 0.0:
        ref_model = DanKSv5Net(model.config, deploy_only=True).to(device).eval()
        ref_model.load_state_dict(model.deploy_state_dict(), strict=True)
    else:
        ref_model, _ = load_deploy_checkpoint(init_ckpt, map_location=device)
        ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Load blind sparring opponents
    anchor_model, _ = load_deploy_checkpoint(anchor_ckpt, map_location="cpu")
    init_slots: dict[int, Any] = {
        SLOT_V5_CURRENT: model,
        SLOT_PFSP_0: anchor_model,
    }
    available_opps: list[tuple[str, int, int, float]] = [
        ("anchor_blind", SLOT_PFSP_0, OPP_BUCKET_PFSP_ANCHOR, 0.35),
    ]
    if args.hco_avg_ckpt.is_file():
        hco_avg_m, _ = load_deploy_checkpoint(args.hco_avg_ckpt, map_location="cpu")
        init_slots[SLOT_V5_HCO_AVG] = hco_avg_m
        available_opps.append(("hco_avg", SLOT_V5_HCO_AVG, OPP_BUCKET_HCO_WINNER, 0.15))
    if args.hco_win_ckpt.is_file():
        hco_win_m, _ = load_deploy_checkpoint(args.hco_win_ckpt, map_location="cpu")
        init_slots[SLOT_V5_HCO_WINNER] = hco_win_m
        available_opps.append(("hco_win", SLOT_V5_HCO_WINNER, OPP_BUCKET_HCO_WINNER, 0.15))

    v46_adapter = None
    if args.v46_ckpt.is_file():
        v46_adapter, _ = load_v46_adapter(args.v46_ckpt, map_location=device)
        available_opps.append(("v46_champ", SLOT_V46_CHAMP, OPP_BUCKET_V46_CHAMP, 0.25))

    fable_w = args.fabledan_weights.strip() or _resolve_default_fabledan_weights()
    enable_fable = (not args.disable_fabledan) and bool(fable_w) and Path(fable_w).is_file()
    if enable_fable:
        available_opps.append(("fabledan", SLOT_FABLEDAN, OPP_BUCKET_FABLEDAN, 0.10))

    max_tok, max_steps = resolve_ppo_batch_budget(device)
    ppo_cfg = PPOConfigV5(
        actor_lr=0.0 if args.freeze_base_backbone else args.actor_lr,
        actor_lr_min=0.0 if args.freeze_base_backbone else args.actor_lr_min,
        partner_lr=args.partner_lr,
        partner_lr_min=args.partner_lr_min,
        freeze_base_backbone=bool(args.freeze_base_backbone),
        freeze_belief_head=bool(args.freeze_belief_head),
        actor_lr_decay_updates=max(1, args.actor_updates),
        critic_lr=args.critic_lr,
        belief_lr=0.0 if args.freeze_belief_head else args.belief_lr,
        ppo_epochs=args.ppo_epochs,
        clip_eps=args.clip_eps,
        critic_warmup_updates=args.warmup_updates,
        critic_warmup_min_updates=args.warmup_updates,
        critic_warmup_strict=False,
        ref_kl_coef=args.ref_kl_coef,
        ref_kl_coef_end=args.ref_kl_coef_end,
        ref_kl_decay_updates=args.ref_kl_decay_updates,
        ref_kl_ema_tau=args.ref_kl_ema_tau,
        ent_coef=args.ent_coef,
        belief_coef=0.0 if args.freeze_belief_head else args.belief_coef,
        rollout_temperature=args.rollout_temp,
        max_action_tokens=max_tok,
        max_steps_per_batch=max_steps,
        amp_dtype=args.amp_dtype,
    )
    trainer = PPOTrainerV5(model, config=ppo_cfg, ref_model=ref_model, device=device)

    pool = cpp.VectorizedEnvPool(num_envs=args.num_envs, num_threads=args.num_threads)
    runner = GPUBatchRunnerV5(
        model_config=model.config,
        initial_v5_slots=init_slots,
        v46_adapter=v46_adapter,
        enable_fabledan=enable_fable,
        fabledan_weights_path=fable_w if enable_fable else "",
        device=device,
        max_batch=128,
        max_actions_per_batch=32768,
        enable_shared_hand=is_shared,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
    )

    dev_deals = make_deals_v5(args.dev_seed_base, args.eval_deals) if args.eval_deals > 0 else []
    for idx_d, d in enumerate(dev_deals):
        d["seed"] = int(args.dev_seed_base + idx_d)

    # Strictly isolated RNG streams (identical deals across shared_full & blind_control!)
    deal_rng = np.random.default_rng(args.seed + 101)
    opp_rng = np.random.default_rng(args.seed + 202)
    shared_pfsp_slots: list[int] = []
    pfsp_ring_slots = [SLOT_PFSP_1, SLOT_PFSP_2, SLOT_PFSP_3]
    pfsp_cursor = 0

    total_updates = args.warmup_updates + args.actor_updates
    metrics_path = args.out_dir / "ppo_metrics.jsonl"
    eval_history: list[dict[str, Any]] = []
    cum_opp_counts: Counter[str] = Counter()
    games_completed = 0
    best_dev_ev = -1e9
    best_deploy_path = args.out_dir / "best_deploy.pt"

    p_counts = model.parameter_counts()
    init_base_sd = {
        k: v.detach().cpu().clone()
        for k, v in anchor_model.state_dict().items()
        if not k.startswith("v_pub_head.")
    }

    def _adapter_and_drift_stats() -> tuple[float, float, float]:
        ps_rms = 0.0
        syn_rms = 0.0
        if model.partner_state_encoder is not None:
            w = model.partner_state_encoder.out_proj.weight.detach().float()
            ps_rms = float(w.pow(2).mean().sqrt().item())
        if model.partner_synergy_encoder is not None:
            w = model.partner_synergy_encoder.out_proj.weight.detach().float()
            syn_rms = float(w.pow(2).mean().sqrt().item())
        max_drift = 0.0
        cur_sd = model.state_dict()
        for k, v0 in init_base_sd.items():
            if k in cur_sd:
                d = float((cur_sd[k].detach().cpu() - v0).abs().max().item())
                if d > max_drift:
                    max_drift = d
        return ps_rms, syn_rms, max_drift

    print(
        f"[TRAIN START] arm={args.arm} device={device} deploy_params={p_counts['deploy_total']:,} "
        f"(partner_state={p_counts['partner_state_encoder']:,}, partner_syn={p_counts['partner_synergy_encoder']:,}) "
        f"freeze_bb={bool(args.freeze_base_backbone)} freeze_bel={bool(args.freeze_belief_head)} "
        f"actor_lr={ppo_cfg.actor_lr:.1e} partner_lr={trainer._partner_base_lr:.1e} "
        f"updates={args.warmup_updates}w+{args.actor_updates}a x {args.games_per_update}g",
        flush=True,
    )

    try:
        for upd in range(1, total_updates + 1):
            t_u0 = time.perf_counter()
            runner.update_slot_weights(SLOT_V5_CURRENT, model)
            specs, opp_cnt = _build_update_specs(
                cpp=cpp,
                update_idx=upd,
                games_per_update=args.games_per_update,
                seed_base=args.train_seed_base,
                deal_rng=deal_rng,
                opp_rng=opp_rng,
                arm=args.arm,
                rollout_temp=args.rollout_temp,
                opp_temp=args.opp_temp,
                available_opps=available_opps,
                shared_pfsp_slots=shared_pfsp_slots,
                shared_pfsp_prob=args.shared_pfsp_prob,
            )
            cum_opp_counts.update(opp_cnt)

            t_c0 = time.perf_counter()
            rollout = runner.collect_rollout_batch(
                pool,
                specs,
                oracle_model=model,
                compute_gae=True,
                gamma=ppo_cfg.gamma,
                gae_lambda=ppo_cfg.gae_lambda,
                normalize_adv=True,
                normalize_adv_by_regime=ppo_cfg.normalize_adv_by_regime,
                min_regime_bucket_size=ppo_cfg.min_regime_bucket_size,
            )
            collect_s = time.perf_counter() - t_c0
            buf: CSRRolloutBuffer = rollout["buffer"]
            games_completed += int(rollout["num_episodes"])

            t_t0 = time.perf_counter()
            res = trainer.update(buf)
            update_s = time.perf_counter() - t_t0
            wall_s = time.perf_counter() - t_u0

            au = int(trainer.actor_updates_since_unfreeze)
            ps_rms, syn_rms, bb_drift = _adapter_and_drift_stats()
            row = {
                "update_step": upd,
                "actor_update": au,
                "in_warmup": bool(res.in_critic_warmup),
                "games_completed": games_completed,
                "num_steps": len(buf),
                "num_decision_steps": int(res.num_decision_steps),
                "is_finite": bool(res.is_finite),
                "policy_loss": round(float(res.policy_loss), 5),
                "critic_loss": round(float(res.critic_loss), 5),
                "oracle_ev": round(float(res.oracle_ev), 4),
                "belief_loss": round(float(res.belief_loss), 5),
                "approx_kl": round(float(res.approx_kl), 5),
                "ref_kl": round(float(res.ref_kl), 5),
                "ref_kl_coef": round(float(res.ref_kl_coef_used), 5),
                "norm_entropy": round(float(res.norm_entropy), 4),
                "actor_lr": float(res.actor_lr),
                "partner_lr": float(res.partner_lr),
                "partner_state_rms": round(ps_rms, 6),
                "partner_syn_rms": round(syn_rms, 6),
                "backbone_max_drift": round(bb_drift, 6),
                "collect_s": round(collect_s, 2),
                "update_s": round(update_s, 2),
                "wall_s": round(wall_s, 2),
                "opp_counts": opp_cnt,
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")

            print(
                f"[UPD {upd:04d} au={au:03d} @ {games_completed}g] warm={res.in_critic_warmup} "
                f"pol={res.policy_loss:+.4f} crit={res.critic_loss:.4f}(ev={res.oracle_ev:.3f}) "
                f"bel={res.belief_loss:.4f} akl={res.approx_kl:.4f} rkl={res.ref_kl:.4f} "
                f"ent={res.norm_entropy:.3f} p_rms=({ps_rms:.4f},{syn_rms:.4f}) bb_d={bb_drift:.5f} "
                f"wall={wall_s:.1f}s (c={collect_s:.1f}s u={update_s:.1f}s)",
                flush=True,
            )

            # Update Shared-PFSP ring if Stage 2 enabled
            if (
                is_shared
                and args.shared_pfsp_prob > 0.0
                and not res.in_critic_warmup
                and au > 0
                and (au % max(1, args.shared_pfsp_every) == 0)
            ):
                slot_dst = pfsp_ring_slots[pfsp_cursor % len(pfsp_ring_slots)]
                runner.update_slot_weights(slot_dst, model)
                if slot_dst not in shared_pfsp_slots:
                    shared_pfsp_slots.append(slot_dst)
                pfsp_cursor += 1
                print(f"[PFSP] Registered Shared-Hand snapshot into slot {slot_dst} at au={au}", flush=True)

            # Milestones
            is_last = upd == total_updates
            if not res.in_critic_warmup and au > 0 and (au % max(1, args.milestone_every) == 0 or is_last):
                ms_path = milestones_dir / f"deploy_{args.arm}_u{au:04d}.pt"
                model.export_deploy_checkpoint(
                    ms_path,
                    metadata={
                        "arm": args.arm,
                        "actor_update": au,
                        "games_completed": games_completed,
                        "seed": args.seed,
                        "shared_schema_version": SHARED_SCHEMA_VERSION if is_shared else None,
                        "shared_schema_sha256": SHARED_SCHEMA_SHA256 if is_shared else None,
                        "init_ckpt_sha256": _sha256_file(init_ckpt),
                    },
                )

            # Periodic Dev 615M evaluation (EV + 4 cooperation defect metrics!)
            if (
                dev_deals
                and not res.in_critic_warmup
                and au > 0
                and (au % max(1, args.eval_every) == 0 or is_last)
            ):
                t_e0 = time.perf_counter()
                ev_res = _eval_dev_vs_anchor(
                    model=model,
                    deals=dev_deals,
                    runner=runner,
                    pool=pool,
                    anchor_slot=SLOT_PFSP_0,
                    team_shared_mask=0b01 if is_shared else 0b01,  # passive record in control!
                )
                ev_res["actor_update"] = au
                ev_res["games_completed"] = games_completed
                ev_res["eval_s"] = round(time.perf_counter() - t_e0, 2)
                ev_res["partner_state_rms"] = round(ps_rms, 6)
                ev_res["partner_syn_rms"] = round(syn_rms, 6)
                ev_res["backbone_max_drift"] = round(bb_drift, 6)
                eval_history.append(ev_res)
                ev_mean = float(ev_res["ev"]["mean"])
                ci = ev_res["ev"]["ci95"]
                df = ev_res.get("defects", {})
                print(
                    f"[DEV {args.dev_seed_base // 1_000_000}M au={au:03d}] vs anchor EV={ev_mean:+.4f} CI={ci} "
                    f"WR={ev_res['wr_pct']:.1f}% DW={ev_res['dw_pct']:.1f}% DL={ev_res['dl_pct']:.1f}% "
                    f"| feed1t_hit={df.get('feed_1t_hit_pct', 0):.1f}% red_bomb={df.get('redundant_bomb_pct', 0):.1f}% "
                    f"({ev_res['eval_s']:.1f}s)",
                    flush=True,
                )
                if ev_mean > best_dev_ev:
                    best_dev_ev = ev_mean
                    model.export_deploy_checkpoint(
                        best_deploy_path,
                        metadata={
                            "arm": args.arm,
                            "actor_update": au,
                            "games_completed": games_completed,
                            "dev_ev": ev_mean,
                            "dev_ci95": ci,
                            "seed": args.seed,
                            "shared_schema_version": SHARED_SCHEMA_VERSION if is_shared else None,
                            "shared_schema_sha256": SHARED_SCHEMA_SHA256 if is_shared else None,
                        },
                    )
    finally:
        runner.close()
        pool.close()

    final_deploy_path = args.out_dir / f"final_deploy_{args.arm}.pt"
    model.export_deploy_checkpoint(
        final_deploy_path,
        metadata={
            "arm": args.arm,
            "actor_updates": int(trainer.actor_updates_since_unfreeze),
            "games_completed": games_completed,
            "seed": args.seed,
            "shared_schema_version": SHARED_SCHEMA_VERSION if is_shared else None,
            "shared_schema_sha256": SHARED_SCHEMA_SHA256 if is_shared else None,
        },
    )
    if args.save_full_state:
        torch.save(
            {
                "model": model.state_dict(),
                "config": model.config.to_dict(),
                "actor_opt": trainer.actor_optimizer.state_dict(),
                "critic_opt": trainer.critic_optimizer.state_dict(),
                "belief_opt": trainer.belief_optimizer.state_dict(),
                "v_pub_opt": trainer.v_pub_optimizer.state_dict(),
                "actor_updates": int(trainer.actor_updates_since_unfreeze),
                "games_completed": games_completed,
            },
            args.out_dir / f"full_trainer_state_{args.arm}.pt",
        )

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "arm": args.arm,
        "seed": args.seed,
        "train_seed_base": args.train_seed_base,
        "dev_seed_base": args.dev_seed_base,
        "games_completed": games_completed,
        "warmup_updates": args.warmup_updates,
        "actor_updates": int(trainer.actor_updates_since_unfreeze),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "step0_max_logit_diff": step0_diff,
        "param_counts": p_counts,
        "model_config": model.config.to_dict(),
        "input_weights": {
            "init_ckpt": str(init_ckpt),
            "init_sha256": _sha256_file(init_ckpt),
            "anchor_ckpt": str(anchor_ckpt),
            "anchor_sha256": _sha256_file(anchor_ckpt),
            "v46_sha256": _sha256_file(args.v46_ckpt) if args.v46_ckpt.is_file() else None,
            "hco_avg_sha256": _sha256_file(args.hco_avg_ckpt) if args.hco_avg_ckpt.is_file() else None,
            "hco_win_sha256": _sha256_file(args.hco_win_ckpt) if args.hco_win_ckpt.is_file() else None,
        },
        "output_weights": {
            "final_deploy": str(final_deploy_path),
            "final_deploy_sha256": _sha256_file(final_deploy_path),
            "best_deploy": str(best_deploy_path) if best_deploy_path.is_file() else None,
            "best_deploy_sha256": _sha256_file(best_deploy_path) if best_deploy_path.is_file() else None,
        },
        "cum_opp_counts": dict(cum_opp_counts),
        "eval_history": eval_history,
    }
    _atomic_save_json(args.out_dir / "manifest.json", manifest)
    print(f"[TRAIN DONE] arm={args.arm} elapsed={manifest['elapsed_s']}s final={final_deploy_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
