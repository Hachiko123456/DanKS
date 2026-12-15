"""Compact Native-4P Twin Verification Trainer & Evaluator (`Compact-NativeShared` vs `Compact-Blind`).

Low-cost, strictly matched-capacity (~3.9M deployable params) causal verification of Route 3
(pure single-pass neural network for Dual Shared-Hand Guandan — zero online search at deploy):
  - ``Compact-NativeShared`` (~3.97M): ``ModelConfig.twin_compact(native_shared_4p=True)``
    * Layer-1 36x13 4-partition CardConv (``my / partner / enemy_unseen / played_3``)
    * Clean ``state_in`` replacing blind ``unseen`` with exact ``enemy_unseen`` + 132d ``partner_state``
    * Exact 2-enemy conserved ``BeliefHead`` with hard 0/1 clamping in 3-player endgames
    * ``ActionExpander`` computing enemy threats strictly on ``enemy_unseen`` + native 16d ``action_synergy``
  - ``Compact-Blind`` (~3.92M): ``ModelConfig.twin_compact(native_shared_4p=False)``
    * Identical width, depth, History Transformer, 3-round ActionSetInteraction, and training budget
    * Strictly blind (``shared_partner_hand=False``; bit-exact invariant to partner hand swaps)

Three composable execution modes (compatible with single-L4 24GB parallel, T4x2 parallel, or sequential):
  1. ``--mode distill``:
     Streaming chunk KL distillation cold-start from frozen SHA-256-locked ``v51-dual-u0080``.
     Collects ``N`` chunks of ``u0080 vs u0080`` (``record_seat_mask=0b1111``, ``team_shared_mask=0b11``,
     exact 50/50 first-player balance), computes teacher softened log-probs ``log_softmax(l_T / T_kd)``
     and ``v_pub`` once per chunk, updates BOTH twins on identical shuffled minibatches with
     ``KL(p_T || q_S) + belief_coef * belief_loss + v_pub_coef * v_pub_mse``, frees each chunk
     immediately (< 1.5 GB RAM), exports deploy checkpoints, and runs FP32 ``dev_select`` parity check.
  2. ``--mode rl --arm {native_shared,compact_blind}``:
     Controlled identical-deal, identical-opponent-pool native PPO RL starting from the arm's Phase-1
     distilled checkpoint. Uses sliding EMA Ref-KL (``ref_kl_ema_tau=0.05``, ``ref_kl_coef=0.008``)
     so ``NativeShared`` is free to deviate from blind ``u0080`` while preventing single-step collapse.
     Runs periodic FP32 (TF32-off) ``dev_select`` (``615_000_000``) monitoring & checkpointing.
  3. ``--mode eval_twins``:
     Zero-overlap ``dev_val`` (``615_100_000``, FP32 TF32-off) direct head-to-head
     ``Compact-NativeShared vs Compact-Blind``, paired ``vs u0080``, unseen third-party guardrails
     (``V4.6``, ``HCO-Avg``, ``FableDan``), 200-state counterfactual partner-sensitivity &
     2-enemy invariance audit, optional opset-18 ONNX export & ORT parity, and fail-closed verdict.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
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
from torch import Tensor
import torch.nn.functional as F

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
    OPP_BUCKET_V46_CHAMP,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    SHARED_SCHEMA_SHA256,
    SHARED_SCHEMA_VERSION,
    STATE_DIM,
)
from DanKS_v5.model.amp_utils import resolve_amp_config
from DanKS_v5.model.fabledan_gpu import _resolve_default_fabledan_weights
from DanKS_v5.model.network import (
    DanKSv5Net,
    ModelConfig,
    compute_belief_loss,
    load_deploy_checkpoint,
)
from DanKS_v5.model.v46_adapter import load_v46_adapter
from DanKS_v5.rl.csr_buffer import CSRMinibatch, CSRRolloutBuffer, PARTNER_MODE_SELFPLAY
from DanKS_v5.rl.csr_ops import (
    offsets_to_seg_ids,
    segment_argmax,
    segment_entropy_and_norm_entropy,
    segment_log_softmax,
)
from DanKS_v5.rl.diag_dual_shared_step1_3 import (
    EXPECTED_U0080_SHA256,
    _ci_stats,
    compute_coop_defect_metrics,
    make_deals_v5,
    verify_checkpoint_sha256,
)
from DanKS_v5.rl.eval_dual_shared_acceptance import (
    SPLIT_SEED_BASE,
    _verify_onnx_real_states,
)
from DanKS_v5.rl.gpu_batch_runner import (
    GPUBatchRunnerV5,
    SLOT_FABLEDAN,
    SLOT_PFSP_0,
    SLOT_PFSP_1,
    SLOT_V5_CURRENT,
    SLOT_V5_HCO_AVG,
    SLOT_V5_HCO_WINNER,
    SLOT_V46_CHAMP,
)
from DanKS_v5.rl.ppo_trainer import PPOConfigV5, PPOTrainerV5, resolve_ppo_batch_budget
from DanKS_v5.rl.watchdog import _atomic_save_json

DEFAULT_U0080_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
DEFAULT_V46_CKPT = _REPO_ROOT / "runs/v46_cf_pi_eval/v46_r2_iter03_best_cand.pt"
DEFAULT_HCO_AVG_CKPT = _REPO_ROOT / "runs/v50_final_eval/ckpts/v5_hco_room_avg_deploy.pt"
DEFAULT_HCO_WIN_CKPT = _REPO_ROOT / "runs/v50_final_eval/ckpts/v5_hco_winner_deploy.pt"

# Strictly disjoint seed bases (never overlap 615M, 615.1M, 630M, 640M, 700M, 810M)
DISTILL_SEED_BASE: int = 100_000_000
TWIN_RL_SEED_BASE: int = 200_000_000
DEV_SELECT_SEED_BASE: int = 615_000_000
DEV_VAL_SEED_BASE: int = 615_100_000
COUNTERFACTUAL_AUDIT_SEED_BASE: int = 825_000_000


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_device(dev_arg: str) -> torch.device:
    if dev_arg.strip().lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(dev_arg)


def _cosine_lr(step_idx: int, total_steps: int, lr_start: float, lr_min: float) -> float:
    if total_steps <= 1:
        return float(lr_start)
    frac = min(max(float(step_idx) / float(total_steps - 1), 0.0), 1.0)
    return float(lr_min + 0.5 * (lr_start - lr_min) * (1.0 + math.cos(math.pi * frac)))


def _make_adamw(params: list[torch.nn.Parameter], *, lr: float, weight_decay: float, device: torch.device) -> torch.optim.AdamW:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for p in params:
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "lr": float(lr), "weight_decay": float(weight_decay)},
        {"params": no_decay, "lr": float(lr), "weight_decay": 0.0},
    ]
    groups = [g for g in groups if g["params"]]
    kwargs: dict[str, Any] = {"betas": (0.9, 0.999), "eps": 1e-8}
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, fused=True, **kwargs)
        except Exception:
            pass
    return torch.optim.AdamW(groups, **kwargs)


def _strip_match_arrays(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if k not in ("deal_g_means", "per_game_records")}


# ---------------------------------------------------------------------------
# Spec Builders (Guaranteed 50/50 First-Player & Split RNG Isolation)
# ---------------------------------------------------------------------------


def build_distill_specs(
    *,
    cpp: Any,
    chunk_idx: int,
    chunk_games: int,
    seed_base: int,
    deal_rng: np.random.Generator,
    rollout_temp: float,
    teacher_slot: int = SLOT_V5_CURRENT,
) -> list[Any]:
    """Build 4-seat recorded, 50/50 first-player-balanced specs for streaming KL distillation.

    Records all 4 seats (``record_seat_mask=0b1111``) and encodes shared partner features for
    both teams (``team_shared_mask=0b11``) while blind teacher ``u0080`` plays all 4 seats.
    """
    specs: list[Any] = []
    base_ep = int(chunk_idx) * int(chunk_games)
    t = float(rollout_temp)
    for g in range(int(chunk_games)):
        ep_id = base_ep + g
        lvl_opt = int(deal_rng.integers(0, 13))
        fp_opt = int(ep_id % 4)  # exact 25% per seat => 50/50 Team-0 vs Team-1 balance
        specs.append(
            cpp.EpisodeSpec(
                episode_id=ep_id,
                seed=int(seed_base + ep_id),
                level_opt=lvl_opt,
                fp_opt=fp_opt,
                seat_shift=0,
                partner_mode=PARTNER_MODE_SELFPLAY,
                opponent_bucket=OPP_BUCKET_PFSP_ANCHOR,
                is_vaccine=0,
                record_seat_mask=0b1111,
                team_shared_mask=0b11,
                seat_slot_id=(teacher_slot, teacher_slot, teacher_slot, teacher_slot),
                seat_temp=(t, t, t, t),
            )
        )
    return specs


def build_twin_rl_specs(
    *,
    cpp: Any,
    update_idx: int,
    games_per_update: int,
    seed_base: int,
    deal_rng: np.random.Generator,
    opp_rng: np.random.Generator,
    is_shared: bool,
    rollout_temp: float,
    opp_temp: float,
    available_opps: list[tuple[str, int, int, float]],
) -> tuple[list[Any], dict[str, int]]:
    """Build strictly paired, 50/50 first-player-balanced RL specs identical across both twins."""
    specs: list[Any] = []
    opp_counts: Counter[str] = Counter()
    probs = np.array([x[3] for x in available_opps], dtype=np.float64)
    probs = probs / probs.sum()

    base_ep = (int(update_idx) - 1) * int(games_per_update)
    ts_mask = 0b01 if is_shared else 0b00

    for g in range(int(games_per_update)):
        ep_id = base_ep + g
        deal_seed = int(seed_base + ep_id)
        lvl_opt = int(deal_rng.integers(0, 13))
        fp_opt = int(ep_id % 4)  # exact 25% per seat => 50/50 Team-0 vs Team-1 balance

        pick = int(opp_rng.choice(len(available_opps), p=probs))
        opp_name, opp_slot, opp_bucket, _ = available_opps[pick]
        is_vac = 1 if opp_slot == SLOT_FABLEDAN else 0
        opp_counts[opp_name] += 1

        specs.append(
            cpp.EpisodeSpec(
                episode_id=ep_id,
                seed=deal_seed,
                level_opt=lvl_opt,
                fp_opt=fp_opt,
                seat_shift=0,
                partner_mode=PARTNER_MODE_SELFPLAY,
                opponent_bucket=opp_bucket,
                is_vaccine=is_vac,
                record_seat_mask=0b0101,
                team_shared_mask=ts_mask,
                seat_slot_id=(SLOT_V5_CURRENT, opp_slot, SLOT_V5_CURRENT, opp_slot),
                seat_temp=(float(rollout_temp), float(opp_temp), float(rollout_temp), float(opp_temp)),
            )
        )
    return specs, dict(opp_counts)


# ---------------------------------------------------------------------------
# Deterministic FP32 Match Runner (Restores Training Precision Automatically)
# ---------------------------------------------------------------------------


def run_paired_eval_match(
    *,
    deals: list[dict[str, Any]],
    team0_model: DanKSv5Net,
    team1_slot: int,
    runner: GPUBatchRunnerV5,
    pool: Any,
    team_shared_mask: int,
    record_team0: bool = True,
    min_batch: int = 32,
    eval_amp_dtype: str = "float32",
    eval_allow_tf32: bool = False,
) -> dict[str, Any]:
    """Evaluate ``team0_model`` vs ``team1_slot`` in deterministic FP32 (TF32-off) with seat mirroring."""
    cpp = native_bridge.require_native_module()
    runner.update_slot_weights(SLOT_V5_CURRENT, team0_model)
    specs = []
    ep_id = 0
    for d in deals:
        dealt = np.asarray(d["dealt"], dtype=np.uint8)
        lvl = int(d["lvl_idx"])
        fp = int(d["fp"])
        seed = int(d["seed"])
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
                    record_seat_mask=0b0101 if record_team0 else 0,
                    team_shared_mask=int(team_shared_mask),
                    seat_slot_id=(SLOT_V5_CURRENT, team1_slot, SLOT_V5_CURRENT, team1_slot),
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
    res["eval_amp_dtype"] = str(eval_amp_dtype)
    res["eval_allow_tf32"] = bool(eval_allow_tf32)
    return res


# ---------------------------------------------------------------------------
# Phase 1: Streaming KL Distillation Core Math
# ---------------------------------------------------------------------------


def _precompute_teacher_targets(
    teacher: DanKSv5Net,
    buf: CSRRolloutBuffer,
    *,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    kd_teacher_temp: float,
    max_tokens: int = 32768,
    max_steps: int = 512,
) -> tuple[Tensor, np.ndarray, float]:
    """Compute teacher softened ``log_softmax(l_T / T_kd)`` [total_N] and ``v_pub`` [num_steps]."""
    assert buf.state_feats is not None
    assert buf.history is not None
    assert buf.flat_actions is not None
    assert buf.offsets is not None
    assert buf.lengths is not None

    num_steps = len(buf)
    total_tokens = int(buf.total_action_tokens)
    if num_steps == 0 or total_tokens == 0:
        return (
            torch.empty((0,), dtype=torch.float32, device="cpu"),
            np.empty((0,), dtype=np.float32),
            0.0,
        )

    teacher.eval()
    offsets_np = buf.offsets
    lengths_np = buf.lengths
    out_logp_cpu = torch.empty((total_tokens,), dtype=torch.float32, pin_memory=(device.type == "cuda"))
    out_vpub_np = np.empty((num_steps,), dtype=np.float32)

    chunks: list[tuple[int, int]] = []
    c_start = 0
    c_tok = 0
    for i in range(num_steps):
        n_tok = int(lengths_np[i])
        if i > c_start and (c_tok + n_tok > max_tokens or (i - c_start) >= max_steps):
            chunks.append((c_start, i))
            c_start = i
            c_tok = 0
        c_tok += n_tok
    if c_start < num_steps:
        chunks.append((c_start, num_steps))

    dev_type = "cuda" if device.type == "cuda" else "cpu"
    inv_t = 1.0 / float(kd_teacher_temp)
    ent_sum = 0.0
    dec_cnt = 0

    with torch.no_grad():
        for start, end in chunks:
            tok_s = int(offsets_np[start])
            tok_e = int(offsets_np[end])
            st_t = torch.from_numpy(np.ascontiguousarray(buf.state_feats[start:end])).to(device=device, dtype=torch.float32)
            hist_t = torch.from_numpy(np.ascontiguousarray(buf.history[start:end])).to(device=device, dtype=torch.float32)
            fa_t = torch.from_numpy(np.ascontiguousarray(buf.flat_actions[tok_s:tok_e])).to(device=device, dtype=torch.float32)
            offs_t = torch.from_numpy(np.ascontiguousarray(offsets_np[start : end + 1] - tok_s)).to(device=device, dtype=torch.int64)
            with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled):
                t_out = teacher.forward_public(
                    st_t, hist_t, fa_t, offs_t, return_belief=False, detach_v_pub=True
                )
            scaled_logits = t_out.flat_logits.float() * inv_t
            soft_logp = segment_log_softmax(scaled_logits, offs_t)
            if not bool(torch.isfinite(soft_logp).all().item()):
                raise FloatingPointError("Non-finite teacher soft log-probs during KL distillation")
            out_logp_cpu[tok_s:tok_e].copy_(soft_logp.cpu())
            out_vpub_np[start:end] = t_out.v_pub.float().cpu().numpy()

            lens_t = offs_t[1:] - offs_t[:-1]
            dec_mask = lens_t > 1
            n_dec = int(dec_mask.sum().item())
            if n_dec > 0:
                _, norm_ent, _ = segment_entropy_and_norm_entropy(scaled_logits, offs_t)
                ent_sum += float(norm_ent[dec_mask].sum().item())
                dec_cnt += n_dec

    mean_teacher_ent = ent_sum / max(1, dec_cnt)
    return out_logp_cpu, out_vpub_np, mean_teacher_ent


def compute_distill_kl_step(
    model: DanKSv5Net,
    mb: CSRMinibatch,
    *,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    belief_coef: float = 0.5,
    v_pub_coef: float = 0.1,
) -> tuple[Tensor, dict[str, float]]:
    """Compute one streaming KL distillation minibatch loss + metrics for a twin model.

    Expects:
      - ``mb.ref_log_probs``: teacher softened ``log_softmax(l_T / T_kd)`` of shape ``[total_N]``.
      - ``mb.old_value``: teacher ``v_pub`` targets of shape ``[B]``.
    """
    assert mb.ref_log_probs is not None, "mb.ref_log_probs (teacher soft logp) is required"
    is_native = bool(model.config.native_shared_4p)
    dev_type = "cuda" if mb.state_feats.device.type == "cuda" else "cpu"

    with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=amp_enabled):
        out = model.forward_public(
            mb.state_feats,
            mb.history,
            mb.flat_actions,
            mb.offsets,
            return_belief=True,
            detach_v_pub=False,
            partner_state=(mb.partner_state if is_native else None),
            partner_belief_gt=(mb.partner_belief_gt if is_native else None),
            action_synergy=(mb.action_synergy if is_native else None),
        )

    s_logits_f = out.flat_logits.float()
    t_logp = mb.ref_log_probs.float()
    p_t = torch.exp(t_logp)
    s_logp = segment_log_softmax(s_logits_f, mb.offsets)

    seg_ids, lengths = offsets_to_seg_ids(mb.offsets, total_n=int(s_logits_f.shape[0]))
    dec_mask = lengths > 1
    n_dec = int(dec_mask.sum().item())
    if n_dec > 0:
        dec_tok_mask = dec_mask[seg_ids]
        safe_diff = (t_logp - s_logp).masked_fill(p_t == 0.0, 0.0)
        kl_tok = p_t * safe_diff
        kl_raw = torch.where(dec_tok_mask, kl_tok, torch.zeros_like(kl_tok)).sum() / float(n_dec)
        kl_loss = kl_raw + (kl_raw.clamp(min=0.0) - kl_raw).detach()

        with torch.no_grad():
            t_top1 = segment_argmax(t_logp, mb.offsets)
            s_top1 = segment_argmax(s_logits_f, mb.offsets)
            top1_match = float((t_top1[dec_mask] == s_top1[dec_mask]).float().mean().item())
            _, s_norm_ent, _ = segment_entropy_and_norm_entropy(s_logits_f, mb.offsets)
            mean_ent = float(s_norm_ent[dec_mask].mean().item())
    else:
        kl_loss = s_logits_f.sum() * 0.0
        top1_match = 1.0
        mean_ent = 0.0

    assert out.belief_dist_logits is not None and out.belief_bomb_logits is not None
    bel_loss, bel_m = compute_belief_loss(
        out.belief_dist_logits,
        out.belief_bomb_logits,
        mb.belief_dist,
        mb.belief_mask,
        mb.belief_bombs,
        enemy_only=is_native,
    )

    vpub_loss = F.mse_loss(out.v_pub.float(), mb.old_value.float())
    total_loss = kl_loss + float(belief_coef) * bel_loss + float(v_pub_coef) * vpub_loss

    metrics = {
        "kl_loss": float(kl_loss.detach().item()),
        "belief_loss": float(bel_loss.detach().item()),
        "belief_kl": float(bel_m["kl_loss"].item()),
        "belief_bce": float(bel_m["bce_loss"].item()),
        "vpub_loss": float(vpub_loss.detach().item()),
        "top1_acc": top1_match,
        "norm_entropy": mean_ent,
        "n_dec": float(n_dec),
        "n_steps": float(len(lengths)),
    }
    return total_loss, metrics


def run_distill_phase(args: argparse.Namespace) -> dict[str, Any]:
    """Phase 1: Streaming KL distillation cold-start for BOTH compact twins on identical data."""
    t_start = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cpp = native_bridge.require_native_module()
    device = _resolve_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    teacher_sha = verify_checkpoint_sha256(
        args.u0080_ckpt,
        None if args.allow_non_u0080 else args.expected_u0080_sha256,
        label="teacher checkpoint (--u0080-ckpt)",
    )
    teacher, _ = load_deploy_checkpoint(args.u0080_ckpt, map_location=device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    amp_enabled, amp_dtype, needs_scaler = resolve_amp_config(
        device, use_amp=True, requested_dtype=args.amp_dtype
    )
    max_tok, max_steps = resolve_ppo_batch_budget(device)
    if args.max_action_tokens is not None:
        max_tok = int(args.max_action_tokens)
    if args.max_steps_per_batch is not None:
        max_steps = int(args.max_steps_per_batch)

    # Identical random init RNG stream before constructing twins
    torch.manual_seed(args.seed + 7)
    cfg_shared = ModelConfig.twin_compact(native_shared_4p=True)
    model_shared = DanKSv5Net(cfg_shared, deploy_only=True).to(device)
    torch.manual_seed(args.seed + 7)
    cfg_blind = ModelConfig.twin_compact(native_shared_4p=False)
    model_blind = DanKSv5Net(cfg_blind, deploy_only=True).to(device)

    p_sh = model_shared.parameter_counts()
    p_bl = model_blind.parameter_counts()
    opt_shared = _make_adamw(model_shared.deploy_parameters(), lr=args.kd_lr, weight_decay=1e-4, device=device)
    opt_blind = _make_adamw(model_blind.deploy_parameters(), lr=args.kd_lr, weight_decay=1e-4, device=device)
    scaler_shared = torch.amp.GradScaler("cuda", enabled=needs_scaler) if device.type == "cuda" else None
    scaler_blind = torch.amp.GradScaler("cuda", enabled=needs_scaler) if device.type == "cuda" else None

    num_chunks = max(1, math.ceil(int(args.distill_games) / int(args.distill_chunk_games)))
    chunk_games = int(args.distill_chunk_games)
    total_games_planned = num_chunks * chunk_games

    print(
        f"[DISTILL START] device={device} amp={amp_dtype} (enabled={amp_enabled}, scaler={needs_scaler}) "
        f"chunks={num_chunks}x{chunk_games}g={total_games_planned}g kd_T={args.kd_teacher_temp} "
        f"epochs/chunk={args.kd_epochs_per_chunk} lr={args.kd_lr:.1e}->{args.kd_lr_min:.1e} "
        f"params(shared={p_sh['deploy_total']:,}, blind={p_bl['deploy_total']:,})",
        flush=True,
    )

    pool = cpp.VectorizedEnvPool(num_envs=args.num_envs, num_threads=args.num_threads)
    runner = GPUBatchRunnerV5(
        model_config=teacher.config,
        initial_v5_slots={SLOT_V5_CURRENT: teacher},
        device=device,
        max_batch=128,
        max_actions_per_batch=32768,
        enable_shared_hand=True,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
    )

    deal_rng = np.random.default_rng(args.seed + 11)
    metrics_path = out_dir / "distill_metrics.jsonl"
    history_rows: list[dict[str, Any]] = []
    games_done = 0
    steps_done = 0

    try:
        for ch in range(num_chunks):
            t_c0 = time.perf_counter()
            runner.update_slot_weights(SLOT_V5_CURRENT, teacher)
            specs = build_distill_specs(
                cpp=cpp,
                chunk_idx=ch,
                chunk_games=chunk_games,
                seed_base=args.distill_seed_base,
                deal_rng=deal_rng,
                rollout_temp=args.distill_rollout_temp,
                teacher_slot=SLOT_V5_CURRENT,
            )
            rollout = runner.collect_rollout_batch(
                pool,
                specs,
                oracle_model=None,
                compute_gae=False,
            )
            collect_s = time.perf_counter() - t_c0
            buf: CSRRolloutBuffer = rollout["buffer"]
            games_done += int(rollout["num_episodes"])
            steps_done += len(buf)

            t_t0 = time.perf_counter()
            t_soft_logp_cpu, t_vpub_np, t_ent = _precompute_teacher_targets(
                teacher,
                buf,
                device=device,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                kd_teacher_temp=args.kd_teacher_temp,
                max_tokens=max(max_tok * 2, 16384),
                max_steps=max(max_steps * 2, 512),
            )
            assert buf.old_value is not None
            buf.old_value[:] = t_vpub_np
            teacher_s = time.perf_counter() - t_t0

            cur_lr = _cosine_lr(ch, num_chunks, args.kd_lr, args.kd_lr_min)
            for opt in (opt_shared, opt_blind):
                for g_opt in opt.param_groups:
                    g_opt["lr"] = cur_lr

            t_u0 = time.perf_counter()
            model_shared.train()
            model_blind.train()
            acc = {
                "shared": {"kl": 0.0, "bel": 0.0, "vpub": 0.0, "top1": 0.0, "ent": 0.0, "dec": 0.0, "steps": 0.0},
                "blind": {"kl": 0.0, "bel": 0.0, "vpub": 0.0, "top1": 0.0, "ent": 0.0, "dec": 0.0, "steps": 0.0},
            }

            gpu_res = False
            t_soft_logp_active: Tensor = t_soft_logp_cpu
            if device.type == "cuda":
                gpu_res = buf.to_gpu_resident(device, min_free_gb=1.5, force=False)
                if gpu_res:
                    t_soft_logp_active = t_soft_logp_cpu.to(device=device, dtype=torch.float32)

            try:
                for ep in range(int(args.kd_epochs_per_chunk)):
                    mb_seed = args.seed + ch * 97 + ep * 13
                    for mb in buf.iter_action_budget_minibatches(
                        max_action_tokens=max_tok,
                        max_steps=max_steps,
                        shuffle=True,
                        seed=mb_seed,
                        device=device,
                        gpu_resident=gpu_res,
                        ref_log_probs=t_soft_logp_active,
                    ):
                        for key, mdl, opt, sc in (
                            ("shared", model_shared, opt_shared, scaler_shared),
                            ("blind", model_blind, opt_blind, scaler_blind),
                        ):
                            opt.zero_grad(set_to_none=True)
                            loss, m = compute_distill_kl_step(
                                mdl,
                                mb,
                                amp_enabled=amp_enabled,
                                amp_dtype=amp_dtype,
                                belief_coef=args.kd_belief_coef,
                                v_pub_coef=args.kd_vpub_coef,
                            )
                            if not bool(torch.isfinite(loss).item()):
                                raise FloatingPointError(f"Non-finite distillation loss on {key} at chunk {ch}")
                            if sc is not None and needs_scaler:
                                sc.scale(loss).backward()
                                sc.unscale_(opt)
                                torch.nn.utils.clip_grad_norm_(mdl.deploy_parameters(), 1.0)
                                sc.step(opt)
                                sc.update()
                            else:
                                loss.backward()
                                torch.nn.utils.clip_grad_norm_(mdl.deploy_parameters(), 1.0)
                                opt.step()

                            d_w = m["n_dec"]
                            s_w = m["n_steps"]
                            acc[key]["kl"] += m["kl_loss"] * d_w
                            acc[key]["top1"] += m["top1_acc"] * d_w
                            acc[key]["ent"] += m["norm_entropy"] * d_w
                            acc[key]["dec"] += d_w
                            acc[key]["bel"] += m["belief_loss"] * s_w
                            acc[key]["vpub"] += m["vpub_loss"] * s_w
                            acc[key]["steps"] += s_w
            finally:
                t_soft_logp_active = t_soft_logp_cpu
                if gpu_res:
                    buf.release_gpu_resident()

            update_s = time.perf_counter() - t_u0

            # Explicitly release chunk memory (< 1.5 GB RAM steady state)
            del t_soft_logp_cpu, t_vpub_np, buf, rollout
            if ch % 4 == 3:
                gc.collect()

            def _avg(d: dict[str, float]) -> dict[str, float]:
                dec = max(1.0, d["dec"])
                st = max(1.0, d["steps"])
                return {
                    "kl": round(d["kl"] / dec, 5),
                    "bel": round(d["bel"] / st, 5),
                    "vpub": round(d["vpub"] / st, 5),
                    "top1_pct": round(100.0 * d["top1"] / dec, 2),
                    "ent": round(d["ent"] / dec, 4),
                }

            sh_m = _avg(acc["shared"])
            bl_m = _avg(acc["blind"])
            row = {
                "chunk": ch + 1,
                "games_done": games_done,
                "steps_done": steps_done,
                "lr": cur_lr,
                "teacher_soft_ent": round(t_ent, 4),
                "shared": sh_m,
                "blind": bl_m,
                "collect_s": round(collect_s, 2),
                "teacher_s": round(teacher_s, 2),
                "update_s": round(update_s, 2),
            }
            history_rows.append(row)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"[KD {ch + 1:02d}/{num_chunks:02d} @ {games_done}g] lr={cur_lr:.1e} t_ent={t_ent:.3f} | "
                f"SH: kl={sh_m['kl']:.4f} bel={sh_m['bel']:.4f} top1={sh_m['top1_pct']:.1f}% ent={sh_m['ent']:.3f} | "
                f"BL: kl={bl_m['kl']:.4f} bel={bl_m['bel']:.4f} top1={bl_m['top1_pct']:.1f}% ent={bl_m['ent']:.3f} "
                f"({collect_s:.1f}+{teacher_s:.1f}+{update_s:.1f}s)",
                flush=True,
            )

        # Export Phase-1 deploy checkpoints
        shared_ckpt = out_dir / "distilled_native_shared_deploy.pt"
        blind_ckpt = out_dir / "distilled_compact_blind_deploy.pt"
        model_shared.eval()
        model_blind.eval()
        meta_common = {
            "phase": "distill_coldstart",
            "teacher_ckpt_sha256": teacher_sha,
            "distill_games": games_done,
            "distill_steps": steps_done,
            "kd_teacher_temp": float(args.kd_teacher_temp),
            "seed": int(args.seed),
        }
        model_shared.export_deploy_checkpoint(
            shared_ckpt,
            metadata={
                **meta_common,
                "arm": "native_shared",
                "shared_schema_version": SHARED_SCHEMA_VERSION,
                "shared_schema_sha256": SHARED_SCHEMA_SHA256,
            },
        )
        model_blind.export_deploy_checkpoint(
            blind_ckpt,
            metadata={**meta_common, "arm": "compact_blind"},
        )

        # Post-distillation FP32 dev_select parity check
        distill_eval: dict[str, Any] = {}
        if int(args.distill_eval_deals) > 0:
            deals = make_deals_v5(args.dev_seed_base, int(args.distill_eval_deals))
            for i, d in enumerate(deals):
                d["seed"] = int(args.dev_seed_base + i)
            runner.update_slot_weights(SLOT_PFSP_0, teacher)
            runner.update_slot_weights(SLOT_PFSP_1, model_blind)

            print(
                f"[KD EVAL] Running FP32 (TF32-off) dev_select ({len(deals)} deals): "
                f"Shared vs u0080, Blind vs u0080, Shared vs Blind...",
                flush=True,
            )
            sh_vs_u = run_paired_eval_match(
                deals=deals,
                team0_model=model_shared,
                team1_slot=SLOT_PFSP_0,
                runner=runner,
                pool=pool,
                team_shared_mask=0b01,
            )
            bl_vs_u = run_paired_eval_match(
                deals=deals,
                team0_model=model_blind,
                team1_slot=SLOT_PFSP_0,
                runner=runner,
                pool=pool,
                team_shared_mask=0b01,
            )
            sh_vs_bl = run_paired_eval_match(
                deals=deals,
                team0_model=model_shared,
                team1_slot=SLOT_PFSP_1,
                runner=runner,
                pool=pool,
                team_shared_mask=0b01,
            )
            distill_eval = {
                "seed_base": int(args.dev_seed_base),
                "n_deals": len(deals),
                "shared_vs_u0080": _strip_match_arrays(sh_vs_u),
                "blind_vs_u0080": _strip_match_arrays(bl_vs_u),
                "shared_vs_blind_h2h": _strip_match_arrays(sh_vs_bl),
            }
            print(
                f"[KD EVAL DONE] SH_vs_u0080={sh_vs_u['ev']['mean']:+.4f} {sh_vs_u['ev']['ci95']} | "
                f"BL_vs_u0080={bl_vs_u['ev']['mean']:+.4f} {bl_vs_u['ev']['ci95']} | "
                f"SH_vs_BL={sh_vs_bl['ev']['mean']:+.4f} {sh_vs_bl['ev']['ci95']}",
                flush=True,
            )
    finally:
        runner.close()
        pool.close()

    summary = {
        "mode": "distill",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "teacher_ckpt": str(args.u0080_ckpt),
        "teacher_sha256": teacher_sha,
        "seed": int(args.seed),
        "distill_seed_base": int(args.distill_seed_base),
        "games_done": games_done,
        "steps_done": steps_done,
        "kd_teacher_temp": float(args.kd_teacher_temp),
        "param_counts": {"native_shared": p_sh, "compact_blind": p_bl},
        "outputs": {
            "distilled_native_shared": str(shared_ckpt),
            "distilled_native_shared_sha256": _sha256_file(shared_ckpt),
            "distilled_compact_blind": str(blind_ckpt),
            "distilled_compact_blind_sha256": _sha256_file(blind_ckpt),
        },
        "final_chunk_metrics": history_rows[-1] if history_rows else None,
        "distill_eval": distill_eval,
    }
    _atomic_save_json(out_dir / "distill_summary.json", summary)
    print(f"[DISTILL DONE] elapsed={summary['elapsed_s']}s summary={out_dir / 'distill_summary.json'}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Phase 2: Controlled Identical-Deal Native PPO RL (Single Arm)
# ---------------------------------------------------------------------------


def run_rl_arm(args: argparse.Namespace) -> dict[str, Any]:
    """Phase 2: Controlled PPO RL for one compact twin arm (``native_shared`` or ``compact_blind``)."""
    t_start = time.perf_counter()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    milestones_dir = out_dir / "milestones"
    milestones_dir.mkdir(parents=True, exist_ok=True)

    cpp = native_bridge.require_native_module()
    device = _resolve_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    u0080_sha = verify_checkpoint_sha256(
        args.u0080_ckpt,
        None if args.allow_non_u0080 else args.expected_u0080_sha256,
        label="anchor checkpoint (--u0080-ckpt)",
    )
    if args.distilled_ckpt is None or not args.distilled_ckpt.is_file():
        raise FileNotFoundError(f"Required --distilled-ckpt not found: {args.distilled_ckpt}")
    distilled_sha = verify_checkpoint_sha256(args.distilled_ckpt, None, label="distilled checkpoint")

    is_shared = args.arm == "native_shared"
    dep_model, dep_meta = load_deploy_checkpoint(args.distilled_ckpt, map_location="cpu")
    if bool(dep_model.config.native_shared_4p) != is_shared:
        raise ValueError(
            f"Arm/checkpoint mismatch: --arm={args.arm} expects native_shared_4p={is_shared}, "
            f"but {args.distilled_ckpt} has native_shared_4p={dep_model.config.native_shared_4p}"
        )

    model = DanKSv5Net(dep_model.config, deploy_only=False).to(device)
    incomp = model.load_state_dict(dep_model.deploy_state_dict(), strict=False)
    bad_missing = [k for k in incomp.missing_keys if not k.startswith("oracle_critic.")]
    if incomp.unexpected_keys or bad_missing:
        raise RuntimeError(
            f"Unexpected state_dict mismatch loading {args.distilled_ckpt}: "
            f"missing={bad_missing[:8]} unexpected={incomp.unexpected_keys[:8]}"
        )

    # Sliding EMA Ref-KL anchor initialized from the arm's own distilled checkpoint
    ref_model = DanKSv5Net(model.config, deploy_only=True).to(device).eval()
    ref_model.load_state_dict(model.deploy_state_dict(), strict=True)
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # Identical frozen opponent pool for BOTH twins
    anchor_model, _ = load_deploy_checkpoint(args.u0080_ckpt, map_location="cpu")
    init_slots: dict[int, Any] = {
        SLOT_V5_CURRENT: model,
        SLOT_PFSP_0: anchor_model,
    }
    available_opps: list[tuple[str, int, int, float]] = [
        ("u0080_anchor", SLOT_PFSP_0, OPP_BUCKET_PFSP_ANCHOR, 0.35),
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
    if args.max_action_tokens is not None:
        max_tok = int(args.max_action_tokens)
    if args.max_steps_per_batch is not None:
        max_steps = int(args.max_steps_per_batch)

    ppo_cfg = PPOConfigV5(
        actor_lr=args.actor_lr,
        actor_lr_min=args.actor_lr_min,
        actor_lr_decay_updates=max(1, int(args.actor_updates)),
        critic_lr=args.critic_lr,
        belief_lr=args.belief_lr,
        ppo_epochs=args.ppo_epochs,
        clip_eps=args.clip_eps,
        critic_warmup_updates=args.warmup_updates,
        critic_warmup_min_updates=args.warmup_updates,
        critic_warmup_strict=False,
        ref_kl_coef=args.ref_kl_coef,
        ref_kl_coef_end=args.ref_kl_coef_end,
        ref_kl_decay_updates=max(1, int(args.actor_updates)),
        ref_kl_ema_tau=args.ref_kl_ema_tau,
        ent_coef=args.ent_coef,
        belief_coef=args.belief_coef,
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
        enable_shared_hand=True,
        amp_dtype=args.amp_dtype,
        seed=args.seed,
    )

    dev_deals = make_deals_v5(args.dev_seed_base, int(args.eval_deals)) if int(args.eval_deals) > 0 else []
    for idx_d, d in enumerate(dev_deals):
        d["seed"] = int(args.dev_seed_base + idx_d)

    # Strictly isolated RNG streams (identical dealt hands & opponents across both twin arms)
    deal_rng = np.random.default_rng(args.seed + 101)
    opp_rng = np.random.default_rng(args.seed + 202)

    total_updates = int(args.warmup_updates) + int(args.actor_updates)
    metrics_path = out_dir / "ppo_metrics.jsonl"
    eval_history: list[dict[str, Any]] = []
    cum_opp_counts: Counter[str] = Counter()
    games_completed = 0
    best_dev_ev = -1e9
    best_deploy_path = out_dir / "best_deploy.pt"
    p_counts = model.parameter_counts()

    print(
        f"[TWIN RL START] arm={args.arm} native_4p={is_shared} device={device} "
        f"deploy_params={p_counts['deploy_total']:,} lr={args.actor_lr:.1e}->{args.actor_lr_min:.1e} "
        f"ref_kl={args.ref_kl_coef}->{args.ref_kl_coef_end}(ema={args.ref_kl_ema_tau}) "
        f"updates={args.warmup_updates}w+{args.actor_updates}a x {args.games_per_update}g "
        f"opps={[x[0] for x in available_opps]}",
        flush=True,
    )

    try:
        for upd in range(1, total_updates + 1):
            t_u0 = time.perf_counter()
            runner.update_slot_weights(SLOT_V5_CURRENT, model)
            specs, opp_cnt = build_twin_rl_specs(
                cpp=cpp,
                update_idx=upd,
                games_per_update=args.games_per_update,
                seed_base=args.train_seed_base,
                deal_rng=deal_rng,
                opp_rng=opp_rng,
                is_shared=is_shared,
                rollout_temp=args.rollout_temp,
                opp_temp=args.opp_temp,
                available_opps=available_opps,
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
                "collect_s": round(collect_s, 2),
                "update_s": round(update_s, 2),
                "wall_s": round(wall_s, 2),
                "opp_counts": opp_cnt,
            }
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(row, ensure_ascii=False) + "\n")

            print(
                f"[{args.arm} UPD {upd:03d} au={au:03d} @ {games_completed}g] warm={res.in_critic_warmup} "
                f"pol={res.policy_loss:+.4f} crit={res.critic_loss:.4f}(ev={res.oracle_ev:.3f}) "
                f"bel={res.belief_loss:.4f} akl={res.approx_kl:.4f} rkl={res.ref_kl:.4f} "
                f"ent={res.norm_entropy:.3f} lr={res.actor_lr:.1e} wall={wall_s:.1f}s",
                flush=True,
            )

            is_last = upd == total_updates
            if not res.in_critic_warmup and au > 0 and (au % max(1, int(args.milestone_every)) == 0 or is_last):
                ms_path = milestones_dir / f"deploy_{args.arm}_u{au:04d}.pt"
                model.export_deploy_checkpoint(
                    ms_path,
                    metadata={
                        "arm": args.arm,
                        "native_shared_4p": is_shared,
                        "actor_update": au,
                        "games_completed": games_completed,
                        "seed": int(args.seed),
                        "distilled_ckpt_sha256": distilled_sha,
                        "u0080_sha256": u0080_sha,
                    },
                )

            if (
                dev_deals
                and not res.in_critic_warmup
                and au > 0
                and (au % max(1, int(args.eval_every)) == 0 or is_last)
            ):
                t_e0 = time.perf_counter()
                ev_res = run_paired_eval_match(
                    deals=dev_deals,
                    team0_model=model,
                    team1_slot=SLOT_PFSP_0,
                    runner=runner,
                    pool=pool,
                    team_shared_mask=0b01,  # passive coop recording in blind arm (model ignores shared)
                )
                ev_stripped = _strip_match_arrays(ev_res)
                ev_stripped["actor_update"] = au
                ev_stripped["games_completed"] = games_completed
                ev_stripped["eval_s"] = round(time.perf_counter() - t_e0, 2)
                eval_history.append(ev_stripped)

                ev_mean = float(ev_res["ev"]["mean"])
                ci = ev_res["ev"]["ci95"]
                df = ev_res.get("defects", {})
                print(
                    f"[{args.arm} DEV {args.dev_seed_base // 1_000_000}M au={au:03d}] vs u0080 "
                    f"EV={ev_mean:+.4f} CI={ci} WR={ev_res['wr_pct']:.1f}% "
                    f"DW={ev_res['dw_pct']:.1f}% DL={ev_res['dl_pct']:.1f}% "
                    f"| feed1t={df.get('feed_1t_hit_pct', 0):.1f}% red_b={df.get('redundant_bomb_pct', 0):.1f}% "
                    f"({ev_stripped['eval_s']:.1f}s)",
                    flush=True,
                )
                if ev_mean > best_dev_ev:
                    best_dev_ev = ev_mean
                    model.export_deploy_checkpoint(
                        best_deploy_path,
                        metadata={
                            "arm": args.arm,
                            "native_shared_4p": is_shared,
                            "actor_update": au,
                            "games_completed": games_completed,
                            "dev_ev_vs_u0080": ev_mean,
                            "dev_ci95_vs_u0080": ci,
                            "seed": int(args.seed),
                            "distilled_ckpt_sha256": distilled_sha,
                        },
                    )
    finally:
        runner.close()
        pool.close()

    final_deploy_path = out_dir / f"final_deploy_{args.arm}.pt"
    model.export_deploy_checkpoint(
        final_deploy_path,
        metadata={
            "arm": args.arm,
            "native_shared_4p": is_shared,
            "actor_updates": int(trainer.actor_updates_since_unfreeze),
            "games_completed": games_completed,
            "seed": int(args.seed),
            "distilled_ckpt_sha256": distilled_sha,
            "u0080_sha256": u0080_sha,
        },
    )

    manifest = {
        "mode": "rl",
        "arm": args.arm,
        "native_shared_4p": is_shared,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "seed": int(args.seed),
        "train_seed_base": int(args.train_seed_base),
        "dev_seed_base": int(args.dev_seed_base),
        "games_completed": games_completed,
        "warmup_updates": int(args.warmup_updates),
        "actor_updates": int(trainer.actor_updates_since_unfreeze),
        "param_counts": p_counts,
        "model_config": model.config.to_dict(),
        "input_weights": {
            "distilled_ckpt": str(args.distilled_ckpt),
            "distilled_sha256": distilled_sha,
            "distilled_meta": dep_meta,
            "u0080_ckpt": str(args.u0080_ckpt),
            "u0080_sha256": u0080_sha,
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
    _atomic_save_json(out_dir / "manifest.json", manifest)
    print(f"[TWIN RL DONE] arm={args.arm} elapsed={manifest['elapsed_s']}s final={final_deploy_path}", flush=True)
    return manifest


# ---------------------------------------------------------------------------
# Phase 3: Counterfactual Partner Audit & Zero-Overlap dev_val Twin Verdict
# ---------------------------------------------------------------------------


def run_counterfactual_partner_audit(
    shared_model: DanKSv5Net,
    blind_model: DanKSv5Net,
    *,
    n_states: int = 200,
    seed_base: int = COUNTERFACTUAL_AUDIT_SEED_BASE,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Audit partner-hand causal attribution AND strict zero opponent peeking on real states.

    For each sampled non-trivial state (``N > 1``):
      1. ``world_swap_all = t.sample_consistent_world(seat, ...)`` permutes unseen cards across
         ``(next_opp, partner, prev_opp)`` while keeping ``state_vec`` 100% BIT-IDENTICAL.
         - ``Compact-Blind`` MUST exhibit ``max|Δlogit| == 0.0`` (strict blindness).
         - ``Compact-NativeShared`` top-1 flip rate & mean KL measure real partner conditioning.
      2. ``world_swap_enemies = t.sample_consistent_2enemy_world(seat, ...)`` permutes ONLY
         the two enemies' hidden cards while keeping ``my_hand`` AND ``partner_hand`` identical.
         - BOTH models MUST exhibit ``max|Δlogit| == 0.0`` (strictly zero enemy peeking!).
    """
    cpp = native_bridge.require_native_module()
    dev = torch.device(device)
    sh_m = DanKSv5Net(shared_model.config, deploy_only=True).to(dev).eval()
    sh_m.load_state_dict(shared_model.deploy_state_dict(), strict=True)
    bl_m = DanKSv5Net(blind_model.config, deploy_only=True).to(dev).eval()
    bl_m.load_state_dict(blind_model.deploy_state_dict(), strict=True)

    t = cpp.FastTable()
    checked = 0
    sh_flips = 0
    sh_kl_sum = 0.0
    sh_max_dlogit_partner = 0.0
    bl_max_dlogit_partner = 0.0
    sh_max_dlogit_2enemy = 0.0
    bl_max_dlogit_2enemy = 0.0
    state_vec_max_diff = 0.0
    seed = int(seed_base)

    def _encode_table(tbl: Any, seat: int, n_act: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s = np.empty((STATE_DIM,), dtype=np.float32)
        h = np.empty((HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
        a = np.empty((n_act, ACTION_DIM), dtype=np.float32)
        ps = np.empty((PARTNER_STATE_DIM,), dtype=np.float32)
        pb = np.empty((PARTNER_BELIEF_GT_DIM,), dtype=np.float32)
        syn = np.empty((n_act, PARTNER_SYNERGY_DIM), dtype=np.float32)
        tbl.encode_public_state_into(seat, s, h)
        tbl.encode_actions_into(seat, a)
        tbl.encode_shared_partner_into(seat, ps, pb, syn)
        return s, h, a, ps, pb, syn

    def _forward_logits(mdl: DanKSv5Net, s: np.ndarray, h: np.ndarray, a: np.ndarray, ps: np.ndarray, pb: np.ndarray, syn: np.ndarray) -> Tensor:
        off = torch.tensor([0, a.shape[0]], dtype=torch.int64, device=dev)
        with torch.no_grad():
            out = mdl.forward_public(
                torch.from_numpy(s[None]).to(dev),
                torch.from_numpy(h[None]).to(dev),
                torch.from_numpy(a).to(dev),
                off,
                return_belief=False,
                partner_state=torch.from_numpy(ps[None]).to(dev),
                partner_belief_gt=torch.from_numpy(pb[None]).to(dev),
                action_synergy=torch.from_numpy(syn).to(dev),
            )
        return out.flat_logits.float().cpu()

    prev_tf32_mm = bool(torch.backends.cuda.matmul.allow_tf32) if dev.type == "cuda" else False
    prev_tf32_cudnn = bool(torch.backends.cudnn.allow_tf32) if dev.type == "cuda" else False
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        with torch.no_grad():
            while checked < int(n_states):
                t.reset_seeded(seed)
                seed += 1
                step_i = 0
                while not t.done and checked < int(n_states):
                    seat = int(t.current_seat)
                    n_act = int(t.num_legal_actions)
                    if n_act > 1 and (step_i % 3 == 0):
                        s0, h0, a0, ps0, pb0, syn0 = _encode_table(t, seat, n_act)
                        w_swap = t.sample_consistent_world(seat, seed * 1009 + step_i * 17 + 1)
                        s1, h1, a1, ps1, pb1, syn1 = _encode_table(w_swap, seat, n_act)
                        w_2e = t.sample_consistent_2enemy_world(seat, seed * 1009 + step_i * 17 + 2)
                        s2, h2, a2, ps2, pb2, syn2 = _encode_table(w_2e, seat, n_act)

                        state_vec_max_diff = max(
                            state_vec_max_diff,
                            float(np.max(np.abs(s0 - s1))),
                            float(np.max(np.abs(s0 - s2))),
                        )

                        # Only count states where partner hand actually changed under swap
                        if float(np.max(np.abs(ps0 - ps1))) > 1e-6:
                            l_sh0 = _forward_logits(sh_m, s0, h0, a0, ps0, pb0, syn0)
                            l_sh1 = _forward_logits(sh_m, s1, h1, a1, ps1, pb1, syn1)
                            l_sh2 = _forward_logits(sh_m, s2, h2, a2, ps2, pb2, syn2)

                            l_bl0 = _forward_logits(bl_m, s0, h0, a0, ps0, pb0, syn0)
                            l_bl1 = _forward_logits(bl_m, s1, h1, a1, ps1, pb1, syn1)
                            l_bl2 = _forward_logits(bl_m, s2, h2, a2, ps2, pb2, syn2)

                            sh_max_dlogit_partner = max(sh_max_dlogit_partner, float((l_sh0 - l_sh1).abs().max().item()))
                            bl_max_dlogit_partner = max(bl_max_dlogit_partner, float((l_bl0 - l_bl1).abs().max().item()))
                            sh_max_dlogit_2enemy = max(sh_max_dlogit_2enemy, float((l_sh0 - l_sh2).abs().max().item()))
                            bl_max_dlogit_2enemy = max(bl_max_dlogit_2enemy, float((l_bl0 - l_bl2).abs().max().item()))

                            if int(l_sh0.argmax().item()) != int(l_sh1.argmax().item()):
                                sh_flips += 1
                            p0 = F.softmax(l_sh0, dim=0)
                            kl = float((p0 * (F.log_softmax(l_sh0, dim=0) - F.log_softmax(l_sh1, dim=0))).sum().item())
                            sh_kl_sum += max(0.0, kl)
                            checked += 1

                            t.step(int(l_sh0.argmax().item()))
                        else:
                            t.step(0)
                    else:
                        t.step(0)
                    step_i += 1
    finally:
        if dev.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32_mm
            torch.backends.cudnn.allow_tf32 = prev_tf32_cudnn

    if bl_max_dlogit_partner > 0.0:
        raise AssertionError(
            f"Information leakage detected: Compact-Blind changed by {bl_max_dlogit_partner:.3e} on partner swap!"
        )
    if sh_max_dlogit_2enemy > 0.0 or bl_max_dlogit_2enemy > 0.0:
        raise AssertionError(
            f"Opponent peeking detected: 2-enemy swap max|dlogit| shared={sh_max_dlogit_2enemy:.3e}, "
            f"blind={bl_max_dlogit_2enemy:.3e}!"
        )

    return {
        "states_checked": checked,
        "state_vec_swap_max_diff": state_vec_max_diff,
        "shared_partner_swap_top1_flip_count": sh_flips,
        "shared_partner_swap_top1_flip_pct": round(100.0 * sh_flips / max(1, checked), 2),
        "shared_partner_swap_mean_kl": round(sh_kl_sum / max(1, checked), 5),
        "shared_partner_swap_max_dlogit": round(sh_max_dlogit_partner, 5),
        "blind_partner_swap_max_dlogit": bl_max_dlogit_partner,
        "shared_2enemy_swap_max_dlogit": sh_max_dlogit_2enemy,
        "blind_2enemy_swap_max_dlogit": bl_max_dlogit_2enemy,
        "strict_isolation_passed": True,
    }


def evaluate_twin_verdict(
    *,
    h2h_shared_vs_blind: dict[str, Any],
    paired_vs_u0080: dict[str, Any],
    guardrails: dict[str, dict[str, Any]],
    counterfactual: dict[str, Any],
) -> tuple[str, dict[str, str], list[str]]:
    """Fail-closed decision verdict for the Compact Native Twin experiment."""
    checks: dict[str, str] = {}
    missing: list[str] = []

    h_lo, h_hi = h2h_shared_vs_blind["ev"]["ci95"]
    h_mean = float(h2h_shared_vs_blind["ev"]["mean"])
    checks["direct_h2h_shared_vs_blind"] = (
        "PASS" if h_lo > 0.0 else ("FAIL" if h_hi < 0.0 else ("POSITIVE" if h_mean > 0.0 else "FLAT"))
    )

    u_lo, u_hi = paired_vs_u0080["delta_ev"]["ci95"]
    u_mean = float(paired_vs_u0080["delta_ev"]["mean"])
    checks["paired_delta_vs_u0080"] = (
        "PASS" if u_lo > 0.0 else ("FAIL" if u_hi < 0.0 else ("POSITIVE" if u_mean > 0.0 else "FLAT"))
    )

    for g_name in ("vs_v46", "vs_hco_avg", "vs_fabledan"):
        if g_name not in guardrails or int(guardrails[g_name]["paired_shared_minus_blind"]["delta_ev"].get("n_deals", 0)) <= 0:
            missing.append(g_name)
            checks[f"guardrail_{g_name}"] = "MISSING"
        else:
            lo, hi = guardrails[g_name]["paired_shared_minus_blind"]["delta_ev"]["ci95"]
            mean = float(guardrails[g_name]["paired_shared_minus_blind"]["delta_ev"]["mean"])
            checks[f"guardrail_{g_name}"] = (
                "PASS" if lo > 0.0 else ("FAIL" if hi < -0.05 else ("POSITIVE" if mean > 0.0 else "FLAT"))
            )

    iso_ok = bool(counterfactual.get("strict_isolation_passed", False))
    flip_pct = float(counterfactual.get("shared_partner_swap_top1_flip_pct", 0.0))
    checks["counterfactual_attribution"] = "PASS" if (iso_ok and flip_pct > 0.5) else "FAIL"

    if not iso_ok or checks["direct_h2h_shared_vs_blind"] == "FAIL":
        verdict = "SHARED_REGRESSION"
    elif missing:
        verdict = "INCOMPLETE_GUARDRAILS"
    elif checks["direct_h2h_shared_vs_blind"] == "PASS" and all(
        checks[f"guardrail_{g}"] != "FAIL" for g in ("vs_v46", "vs_hco_avg", "vs_fabledan")
    ):
        verdict = "SHARED_WIN_CONFIRMED"
    elif h_mean > 0.03 and (u_mean > 0.0 or checks.get("guardrail_vs_v46") in ("PASS", "POSITIVE")):
        verdict = "SHARED_POSITIVE_TREND"
    else:
        verdict = "NO_SEPARATION"

    return verdict, checks, missing


def run_eval_twins(args: argparse.Namespace) -> dict[str, Any]:
    """Phase 3: Zero-overlap FP32 evaluation of Compact-NativeShared vs Compact-Blind."""
    t0 = time.perf_counter()
    if args.split not in ("dev_val", "dev_select", "smoke"):
        raise ValueError(f"Unsupported twin eval split {args.split!r}; expected dev_val, dev_select, or smoke")
    seed_base = SPLIT_SEED_BASE[args.split]

    shared_sha = verify_checkpoint_sha256(args.shared_ckpt, None, label="Compact-NativeShared checkpoint")
    blind_sha = verify_checkpoint_sha256(args.blind_ckpt, None, label="Compact-Blind checkpoint")
    u0080_sha = verify_checkpoint_sha256(
        args.u0080_ckpt,
        None if args.allow_non_u0080 else args.expected_u0080_sha256,
        label="u0080 baseline checkpoint",
    )

    cpp = native_bridge.require_native_module()
    device = _resolve_device(args.device)

    sh_m, _ = load_deploy_checkpoint(args.shared_ckpt, map_location="cpu")
    bl_m, _ = load_deploy_checkpoint(args.blind_ckpt, map_location="cpu")
    u_m, _ = load_deploy_checkpoint(args.u0080_ckpt, map_location="cpu")
    if not bool(sh_m.config.native_shared_4p):
        raise ValueError(f"--shared-ckpt must have native_shared_4p=True, got {sh_m.config.native_shared_4p}")
    if bool(bl_m.config.native_shared_4p) or bool(bl_m.config.shared_partner_hand):
        raise ValueError("--blind-ckpt must be strictly blind (native_shared_4p=False, shared_partner_hand=False)")

    has_v46 = bool(args.v46_ckpt.is_file())
    has_hco = bool(args.hco_avg_ckpt.is_file())
    fable_w = args.fabledan_weights.strip() or _resolve_default_fabledan_weights()
    has_fable = (not args.disable_fabledan) and bool(fable_w) and Path(fable_w).is_file()

    init_slots: dict[int, Any] = {
        SLOT_V5_CURRENT: sh_m,
        SLOT_PFSP_0: u_m,
        SLOT_PFSP_1: bl_m,
    }
    if has_hco:
        init_slots[SLOT_V5_HCO_AVG] = load_deploy_checkpoint(args.hco_avg_ckpt, map_location="cpu")[0]
    v46_adapter = load_v46_adapter(args.v46_ckpt, map_location=device)[0] if has_v46 else None

    pool = cpp.VectorizedEnvPool(num_envs=args.num_envs, num_threads=args.num_threads)
    runner = GPUBatchRunnerV5(
        model_config=sh_m.config,
        initial_v5_slots=init_slots,
        v46_adapter=v46_adapter,
        enable_fabledan=has_fable,
        fabledan_weights_path=fable_w if has_fable else "",
        device=device,
        max_batch=128,
        max_actions_per_batch=32768,
        enable_shared_hand=True,
        amp_dtype="float32",
        allow_tf32=False,
    )

    deals_primary = make_deals_v5(seed_base, int(args.n_deals))
    for i, d in enumerate(deals_primary):
        d["seed"] = int(seed_base + i)
    deals_guard = deals_primary[: int(args.guardrail_deals)]

    try:
        print(
            f"[TWIN EVAL 1/4] Direct H2H: Compact-NativeShared vs Compact-Blind "
            f"({len(deals_primary)} deals, split={args.split}, seed={seed_base}, FP32 TF32-off)...",
            flush=True,
        )
        h2h_sh_vs_bl = run_paired_eval_match(
            deals=deals_primary,
            team0_model=sh_m,
            team1_slot=SLOT_PFSP_1,
            runner=runner,
            pool=pool,
            team_shared_mask=0b01,
            min_batch=args.min_batch,
        )
        print(
            f"  -> H2H SH vs BL: EV={h2h_sh_vs_bl['ev']['mean']:+.4f} CI={h2h_sh_vs_bl['ev']['ci95']} "
            f"WR={h2h_sh_vs_bl['wr_pct']:.1f}% DW={h2h_sh_vs_bl['dw_pct']:.1f}% DL={h2h_sh_vs_bl['dl_pct']:.1f}%",
            flush=True,
        )

        print(f"[TWIN EVAL 2/4] Paired vs u0080 ({len(deals_primary)} deals)...", flush=True)
        sh_vs_u = run_paired_eval_match(
            deals=deals_primary,
            team0_model=sh_m,
            team1_slot=SLOT_PFSP_0,
            runner=runner,
            pool=pool,
            team_shared_mask=0b01,
            min_batch=args.min_batch,
        )
        bl_vs_u = run_paired_eval_match(
            deals=deals_primary,
            team0_model=bl_m,
            team1_slot=SLOT_PFSP_0,
            runner=runner,
            pool=pool,
            team_shared_mask=0b01,
            min_batch=args.min_batch,
        )
        diff_u = sh_vs_u["deal_g_means"] - bl_vs_u["deal_g_means"]
        paired_vs_u = {
            "shared_vs_u0080": _strip_match_arrays(sh_vs_u),
            "blind_vs_u0080": _strip_match_arrays(bl_vs_u),
            "delta_ev": _ci_stats(diff_u),
            "deals_improved": int((diff_u > 1e-6).sum()),
            "deals_worsened": int((diff_u < -1e-6).sum()),
        }
        print(
            f"  -> vs u0080: SH={sh_vs_u['ev']['mean']:+.4f}, BL={bl_vs_u['ev']['mean']:+.4f}, "
            f"Paired Δ(SH-BL)={paired_vs_u['delta_ev']['mean']:+.4f} CI={paired_vs_u['delta_ev']['ci95']}",
            flush=True,
        )

        guardrails: dict[str, dict[str, Any]] = {}
        print(f"[TWIN EVAL 3/4] Common-opponent guardrails ({len(deals_guard)} deals)...", flush=True)
        for g_name, g_slot, enabled in (
            ("vs_v46", SLOT_V46_CHAMP, v46_adapter is not None),
            ("vs_hco_avg", SLOT_V5_HCO_AVG, has_hco),
            ("vs_fabledan", SLOT_FABLEDAN, has_fable),
        ):
            if not enabled or not deals_guard:
                continue
            sh_g = run_paired_eval_match(
                deals=deals_guard,
                team0_model=sh_m,
                team1_slot=g_slot,
                runner=runner,
                pool=pool,
                team_shared_mask=0b01,
                min_batch=args.min_batch,
            )
            bl_g = run_paired_eval_match(
                deals=deals_guard,
                team0_model=bl_m,
                team1_slot=g_slot,
                runner=runner,
                pool=pool,
                team_shared_mask=0b01,
                min_batch=args.min_batch,
            )
            d_g = sh_g["deal_g_means"] - bl_g["deal_g_means"]
            guardrails[g_name] = {
                "shared": _strip_match_arrays(sh_g),
                "blind": _strip_match_arrays(bl_g),
                "paired_shared_minus_blind": {
                    "delta_ev": _ci_stats(d_g),
                    "deals_improved": int((d_g > 1e-6).sum()),
                    "deals_worsened": int((d_g < -1e-6).sum()),
                },
            }
            print(
                f"  -> {g_name}: SH={sh_g['ev']['mean']:+.4f} (WR={sh_g['wr_pct']:.1f}%), "
                f"BL={bl_g['ev']['mean']:+.4f} (WR={bl_g['wr_pct']:.1f}%), "
                f"Δ(SH-BL)={guardrails[g_name]['paired_shared_minus_blind']['delta_ev']['mean']:+.4f} "
                f"CI={guardrails[g_name]['paired_shared_minus_blind']['delta_ev']['ci95']}",
                flush=True,
            )
    finally:
        runner.close()
        pool.close()

    print(f"[TWIN EVAL 4/4] Counterfactual partner-hand audit ({args.audit_states} states)...", flush=True)
    cf_audit = run_counterfactual_partner_audit(
        sh_m,
        bl_m,
        n_states=int(args.audit_states),
        device=device,
    )
    print(
        f"  -> Counterfactual: SH_flip={cf_audit['shared_partner_swap_top1_flip_pct']:.1f}% "
        f"SH_KL={cf_audit['shared_partner_swap_mean_kl']:.4f} "
        f"BL_dlogit={cf_audit['blind_partner_swap_max_dlogit']:.1e} "
        f"2enemy_dlogit=(SH={cf_audit['shared_2enemy_swap_max_dlogit']:.1e}, BL={cf_audit['blind_2enemy_swap_max_dlogit']:.1e})",
        flush=True,
    )

    onnx_exports: dict[str, Any] = {}
    if args.export_onnx_dir is not None:
        onnx_dir: Path = args.export_onnx_dir
        onnx_dir.mkdir(parents=True, exist_ok=True)
        for label, mdl, fname in (
            ("native_shared", sh_m, "danks_v5_compact_native_shared.onnx"),
            ("compact_blind", bl_m, "danks_v5_compact_blind.onnx"),
        ):
            onnx_p = onnx_dir / fname
            print(f"[ONNX] Exporting & verifying {label} -> {onnx_p}...", flush=True)
            onnx_exports[label] = _verify_onnx_real_states(mdl, onnx_p, n_states=min(200, int(args.audit_states)))

    verdict, checks, missing = evaluate_twin_verdict(
        h2h_shared_vs_blind=h2h_sh_vs_bl,
        paired_vs_u0080=paired_vs_u,
        guardrails=guardrails,
        counterfactual=cf_audit,
    )

    report = {
        "mode": "eval_twins",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "split": args.split,
        "seed_base": int(seed_base),
        "n_deals": len(deals_primary),
        "guardrail_deals": len(deals_guard),
        "eval_amp_dtype": "float32",
        "eval_allow_tf32": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "weights": {
            "native_shared": str(args.shared_ckpt),
            "native_shared_sha256": shared_sha,
            "compact_blind": str(args.blind_ckpt),
            "compact_blind_sha256": blind_sha,
            "u0080": str(args.u0080_ckpt),
            "u0080_sha256": u0080_sha,
        },
        "param_counts": {
            "native_shared": sh_m.parameter_counts(),
            "compact_blind": bl_m.parameter_counts(),
        },
        "direct_h2h_shared_vs_blind": _strip_match_arrays(h2h_sh_vs_bl),
        "paired_vs_u0080": paired_vs_u,
        "guardrails": guardrails,
        "counterfactual_audit": cf_audit,
        "onnx_exports": onnx_exports,
        "checks": checks,
        "missing_guardrails": missing,
        "verdict": verdict,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    _atomic_save_json(args.out_json, report)
    print(
        f"[TWIN EVAL DONE] verdict={verdict} checks={checks} missing={missing} out={args.out_json}",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compact Native-4P Twin Verification Trainer & Evaluator."
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=("distill", "rl", "eval_twins"),
        required=True,
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (distill / rl modes)")
    parser.add_argument("--out-json", type=Path, default=None, help="Output report JSON (eval_twins mode)")

    # Weights (strict u0080 SHA-256 lock by default)
    parser.add_argument("--u0080-ckpt", type=Path, default=DEFAULT_U0080_CKPT)
    parser.add_argument("--expected-u0080-sha256", type=str, default=EXPECTED_U0080_SHA256)
    parser.add_argument("--allow-non-u0080", action="store_true")
    parser.add_argument("--v46-ckpt", type=Path, default=DEFAULT_V46_CKPT)
    parser.add_argument("--hco-avg-ckpt", type=Path, default=DEFAULT_HCO_AVG_CKPT)
    parser.add_argument("--hco-win-ckpt", type=Path, default=DEFAULT_HCO_WIN_CKPT)
    parser.add_argument("--fabledan-weights", type=str, default="")
    parser.add_argument("--disable-fabledan", action="store_true")

    # Phase 1: Streaming KL Distillation
    parser.add_argument("--distill-seed-base", type=int, default=DISTILL_SEED_BASE)
    parser.add_argument("--distill-games", type=int, default=12288)
    parser.add_argument("--distill-chunk-games", type=int, default=512)
    parser.add_argument("--distill-rollout-temp", type=float, default=0.65)
    parser.add_argument("--kd-teacher-temp", type=float, default=1.35)
    parser.add_argument("--kd-epochs-per-chunk", type=int, default=2)
    parser.add_argument("--kd-lr", type=float, default=6.0e-4)
    parser.add_argument("--kd-lr-min", type=float, default=1.0e-4)
    parser.add_argument("--kd-belief-coef", type=float, default=0.5)
    parser.add_argument("--kd-vpub-coef", type=float, default=0.1)
    parser.add_argument("--distill-eval-deals", type=int, default=300)

    # Phase 2: Controlled Twin PPO RL
    parser.add_argument("--arm", type=str, choices=("native_shared", "compact_blind"), default="native_shared")
    parser.add_argument("--distilled-ckpt", type=Path, default=None)
    parser.add_argument("--train-seed-base", type=int, default=TWIN_RL_SEED_BASE)
    parser.add_argument("--dev-seed-base", type=int, default=DEV_SELECT_SEED_BASE)
    parser.add_argument("--games-per-update", type=int, default=512)
    parser.add_argument("--warmup-updates", type=int, default=6)
    parser.add_argument("--actor-updates", type=int, default=60)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--eval-deals", type=int, default=300)
    parser.add_argument("--milestone-every", type=int, default=10)
    parser.add_argument("--actor-lr", type=float, default=6.0e-5)
    parser.add_argument("--actor-lr-min", type=float, default=1.5e-5)
    parser.add_argument("--critic-lr", type=float, default=3.0e-4)
    parser.add_argument("--belief-lr", type=float, default=1.0e-4)
    parser.add_argument("--ppo-epochs", type=int, default=2)
    parser.add_argument("--clip-eps", type=float, default=0.15)
    parser.add_argument("--rollout-temp", type=float, default=0.70)
    parser.add_argument("--opp-temp", type=float, default=0.20)
    parser.add_argument("--ref-kl-coef", type=float, default=0.008)
    parser.add_argument("--ref-kl-coef-end", type=float, default=0.004)
    parser.add_argument("--ref-kl-ema-tau", type=float, default=0.05)
    parser.add_argument("--ent-coef", type=float, default=0.001)
    parser.add_argument("--belief-coef", type=float, default=0.25)

    # Phase 3: Twin Evaluation
    parser.add_argument("--shared-ckpt", type=Path, default=None)
    parser.add_argument("--blind-ckpt", type=Path, default=None)
    parser.add_argument("--split", choices=("dev_val", "dev_select", "smoke"), default="dev_val")
    parser.add_argument("--n-deals", type=int, default=1000)
    parser.add_argument("--guardrail-deals", type=int, default=1000)
    parser.add_argument("--audit-states", type=int, default=200)
    parser.add_argument("--export-onnx-dir", type=Path, default=None)
    parser.add_argument("--min-batch", type=int, default=32)

    # Common Runtime
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--max-action-tokens", type=int, default=None)
    parser.add_argument("--max-steps-per-batch", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp-dtype", type=str, default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.mode == "distill":
        if args.out_dir is None:
            parser.error("--out-dir is required for --mode distill")
        run_distill_phase(args)
        return 0
    if args.mode == "rl":
        if args.out_dir is None or args.distilled_ckpt is None:
            parser.error("--out-dir and --distilled-ckpt are required for --mode rl")
        run_rl_arm(args)
        return 0
    if args.mode == "eval_twins":
        if args.shared_ckpt is None or args.blind_ckpt is None or args.out_json is None:
            parser.error("--shared-ckpt, --blind-ckpt, and --out-json are required for --mode eval_twins")
        run_eval_twins(args)
        return 0
    raise ValueError(f"Unsupported mode: {args.mode!r}")


if __name__ == "__main__":
    raise SystemExit(main())
