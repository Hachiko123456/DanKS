"""Pure GPU-bound Stage 2A KSCB human calibration & weakness-repair trainer for T4x2.

Replaces fragile ``torch.nn.DataParallel`` (which triggers cuDNN ``nn.GRU``
misaligned-address errors across replicas) with **isolated dual-process T4x2
parallelism**: when 2+ GPUs are visible and ``--multi-gpu auto|on`` is enabled,
two independent single-GPU processes saturate ``cuda:0`` and ``cuda:1``
simultaneously—exploring a conservative calibration arm on GPU0 and a stronger
calibration arm on GPU1 on the identical KSCB shards—then automatically selects
and publishes the better ``best_aligned.pt`` on held-out ``val`` metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from DanKS.training.accelerator import device_name, initialize_device, is_accelerator, seed_accelerator
from DanKS.training.behavior_audit import (
    audit_behavior_from_arrays,
    compute_logit_l2_loss,
    format_behavior_scorecard,
    run_endgame_2to3_audit,
    soften_policy_head,
)
from DanKS.training.checkpoint_manager import build_selector_checkpoint_payload
from DanKS.training.kscb_shards import (
    FLAG_BOMB,
    FLAG_LEAD,
    FLAG_NON_LEVEL2,
    FLAG_PLAY,
    FLAG_TRIBUTE,
    KSCBShardDataset,
)
from DanKS.training.model import build_selector_from_checkpoint


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def evaluate_shards(
    model: torch.nn.Module,
    dataset: KSCBShardDataset,
    *,
    device: torch.device,
    batch_size: int = 1024,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    try:
        all_top1: list[np.ndarray] = []
        all_top3: list[np.ndarray] = []
        all_nll: list[np.ndarray] = []
        all_ent: list[np.ndarray] = []
        all_pred: list[np.ndarray] = []
        all_logits: list[np.ndarray] = []
        all_flags: list[np.ndarray] = []
        all_val_pred: list[np.ndarray] = []
        all_val_true: list[np.ndarray] = []
        all_val_mask: list[np.ndarray] = []

        for batch in dataset.iter_batches(batch_size, shuffle=False):
            s = torch.as_tensor(batch["state"], dtype=torch.float32, device=device)
            c = torch.as_tensor(batch["candidates"], dtype=torch.float32, device=device)
            m = torch.as_tensor(batch["mask"], dtype=torch.float32, device=device)
            h = torch.as_tensor(batch["history"], dtype=torch.float32, device=device)
            y = torch.as_tensor(batch["action"], dtype=torch.long, device=device)

            logits, values = model(s, c, m, h)
            mask_value = torch.finfo(logits.dtype).min
            masked_logits = logits.masked_fill(m <= 0, mask_value)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            probs = log_probs.exp() * (m > 0).to(logits.dtype)

            nll = -log_probs.gather(1, y.unsqueeze(1)).squeeze(1)
            ent = -(torch.where(m > 0, probs * log_probs, logits.new_zeros(()))).sum(dim=-1)

            pred = masked_logits.argmax(dim=-1)
            top1 = (pred == y).float()
            k3 = min(3, masked_logits.shape[-1])
            top3_idx = masked_logits.topk(k3, dim=-1).indices
            top3 = (top3_idx == y.unsqueeze(1)).any(dim=-1).float()

            all_top1.append(top1.cpu().numpy())
            all_top3.append(top3.cpu().numpy())
            all_nll.append(nll.cpu().numpy())
            all_ent.append(ent.cpu().numpy())
            all_pred.append(pred.cpu().numpy())
            all_logits.append(logits.cpu().numpy())
            all_flags.append(batch["flags"])
            all_val_pred.append(values.cpu().numpy())
            all_val_true.append(batch["returns"])
            all_val_mask.append(batch["return_mask"])

        top1_a = np.concatenate(all_top1)
        top3_a = np.concatenate(all_top3)
        nll_a = np.concatenate(all_nll)
        ent_a = np.concatenate(all_ent)
        pred_a = np.concatenate(all_pred)
        logits_a = np.concatenate(all_logits, axis=0)
        flags_a = np.concatenate(all_flags)
        v_pred = np.concatenate(all_val_pred)
        v_true = np.concatenate(all_val_true)
        v_mask = np.concatenate(all_val_mask) > 0.5

        def _slice(sel: np.ndarray) -> dict[str, Any]:
            cnt = int(np.count_nonzero(sel))
            if cnt == 0:
                return {"n": 0}
            return {
                "n": cnt,
                "top1": round(float(top1_a[sel].mean()), 4),
                "top3": round(float(top3_a[sel].mean()), 4),
                "mean_nll": round(float(nll_a[sel].mean()), 4),
                "mean_entropy": round(float(ent_a[sel].mean()), 4),
            }

        val_metrics: dict[str, Any] = {"n": int(np.count_nonzero(v_mask))}
        if val_metrics["n"] >= 2:
            vp = v_pred[v_mask]
            vt = v_true[v_mask]
            mse = float(np.mean((vp - vt) ** 2))
            var_y = float(np.var(vt))
            ev = float(1.0 - np.var(vt - vp) / var_y) if var_y > 1e-12 else 0.0
            val_metrics["mse"] = round(mse, 4)
            val_metrics["ev"] = round(ev, 4)

        behavior = audit_behavior_from_arrays(
            dataset.state,
            dataset.candidates,
            dataset.mask,
            pred_a,
            logits=logits_a,
            model=model,
        )
        endgame_2to3 = run_endgame_2to3_audit(model, device=device)

        all_mask = np.ones(len(top1_a), dtype=bool)
        return {
            "overall": _slice(all_mask),
            "value": val_metrics,
            "behavior": behavior,
            "endgame_2to3": endgame_2to3,
            "slices": {
                "lead": _slice((flags_a & FLAG_LEAD) != 0),
                "bomb": _slice((flags_a & FLAG_BOMB) != 0),
                "play": _slice((flags_a & FLAG_PLAY) != 0),
                "non_level2": _slice((flags_a & FLAG_NON_LEVEL2) != 0),
                "tribute": _slice((flags_a & FLAG_TRIBUTE) != 0),
            },
        }
    finally:
        if was_training:
            model.train()


def _selection_score(val_report: dict[str, Any], baseline_top1: float) -> float:
    val_nll = float(val_report["overall"]["mean_nll"])
    val_top1 = float(val_report["overall"]["top1"])
    # Guard against severe top1 collapse while allowing cleaner calibration to beat an overconfident baseline.
    acc_penalty = max(0.0, (baseline_top1 - 0.02) - val_top1) * 15.0
    beh = val_report.get("behavior") or {}
    beh_penalty = 0.0
    oc_le5 = beh.get("partner_le5_oc_rate")
    if oc_le5 is not None and int(beh.get("partner_le5_n", 0)) >= 5:
        if float(oc_le5) > 0.05:
            beh_penalty += (float(oc_le5) - 0.05) * 3.0
    else:
        oc = beh.get("partner_nonfinish_overcall_rate")
        if oc is not None and float(oc) > 0.08:
            beh_penalty += (float(oc) - 0.08) * 2.0
    open_s = beh.get("opening_single_lead_rate")
    if open_s is not None and float(open_s) > 0.38:
        beh_penalty += (float(open_s) - 0.38) * 1.0
    early_b = beh.get("early_unpressured_bomb_share")
    if early_b is not None and float(early_b) > 0.18:
        beh_penalty += (float(early_b) - 0.18) * 1.0
    fin_acc = beh.get("immediate_finish_acc")
    if fin_acc is not None and float(fin_acc) < 0.98:
        beh_penalty += (0.98 - float(fin_acc)) * 3.0
    vs_rate = beh.get("opp_vote_split_pass_rate")
    if vs_rate is not None and float(vs_rate) > 0.005:
        beh_penalty += (float(vs_rate) - 0.005) * 4.0
    mb_pass = beh.get("must_block_pass_rate")
    if mb_pass is not None and int(beh.get("must_block_n", 0)) >= 10 and float(mb_pass) > 0.15:
        beh_penalty += (float(mb_pass) - 0.15) * 2.0
    eg = val_report.get("endgame_2to3") or {}
    eg_acc = eg.get("endgame_2to3_keep_high_acc")
    if eg_acc is not None and float(eg_acc) < 0.90:
        beh_penalty += (0.90 - float(eg_acc)) * 2.0
    return val_nll + acc_penalty + beh_penalty - 0.5 * (val_top1 - baseline_top1)


def _run_single_device(
    args: argparse.Namespace,
    *,
    device_str: str,
    out_dir: Path,
    arm_name: str = "single",
) -> dict[str, Any]:
    started = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = initialize_device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if is_accelerator(device):
        torch.set_float32_matmul_precision("high")
        seed_accelerator(device, args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_ds = KSCBShardDataset.from_dir(
        args.shard_dir,
        split="train",
        bomb_weight=args.bomb_weight,
        lead_weight=args.lead_weight,
        play_weight=args.play_weight,
        non_level2_weight=args.non_level2_weight,
        tribute_weight=args.tribute_weight,
        opening_single_weight=float(getattr(args, "opening_single_weight", 1.0)),
    )
    val_ds = KSCBShardDataset.from_dir(args.shard_dir, split="val")

    valid_ret_arr = train_ds.returns[train_ds.return_mask > 0.5]
    neg_ret_frac = float((valid_ret_arr < 0.0).mean()) if valid_ret_arr.size > 0 else 0.0
    value_target_mode = (
        "ref_distill"
        if (args.value_coef > 0.0 and valid_ret_arr.size > 0 and neg_ret_frac < 0.05)
        else "returns"
    )
    if value_target_mode == "ref_distill":
        print(
            f"[kscb-align:{arm_name}] one-sided train returns detected (neg_frac={neg_ret_frac:.4f}): "
            "preserving balanced critic via ref_value distillation",
            flush=True,
        )

    payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    model = build_selector_from_checkpoint(payload, device=device)

    baseline_val = evaluate_shards(model, val_ds, device=device, batch_size=args.eval_batch_size)
    print(format_behavior_scorecard(baseline_val["behavior"], label=f"{arm_name}:raw_init"), flush=True)

    soften_info = soften_policy_head(
        model,
        hidden_max_norm=float(getattr(args, "policy_head_hidden_max_norm", 0.0)),
        output_scale=float(getattr(args, "policy_head_output_scale", 1.0)),
    )
    if soften_info["applied_hidden_scale"] != 1.0 or soften_info["applied_output_scale"] != 1.0:
        print(f"[kscb-align:{arm_name}] softened policy_head: {json.dumps(soften_info)}", flush=True)

    # Anchor ref_model to the softened init policy so ref-KL never drags logits back to collapsed magnitudes.
    ref_model = build_selector_from_checkpoint(payload, device=device).eval()
    soften_policy_head(
        ref_model,
        hidden_max_norm=float(getattr(args, "policy_head_hidden_max_norm", 0.0)),
        output_scale=float(getattr(args, "policy_head_output_scale", 1.0)),
    )
    for p in ref_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-5)
    steps_per_epoch = max(1, math.ceil(len(train_ds) / args.batch_size))
    total_steps = steps_per_epoch * max(1, args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=args.lr * args.min_lr_ratio
    )

    print(
        f"[kscb-align:{arm_name}] dev={device} lr={args.lr} ref_kl={args.ref_kl_coef} smooth={args.label_smoothing} "
        f"logit_l2={getattr(args, 'logit_l2_coef', 0.0)} train={len(train_ds)} val={len(val_ds)} "
        f"base_top1={baseline_val['overall']['top1']} base_nll={baseline_val['overall']['mean_nll']} "
        f"base_bomb={baseline_val['slices']['bomb'].get('top1')}",
        flush=True,
    )

    baseline_top1 = float(baseline_val["overall"].get("top1", 0.0))
    best_score = float("inf")
    best_epoch = 0
    best_val = baseline_val
    best_path = out_dir / ("best_aligned.pt" if arm_name == "single" else "arm_best.pt")
    latest_path = out_dir / ("latest_aligned.pt" if arm_name == "single" else "arm_latest.pt")
    metrics_path = out_dir / "align_metrics.jsonl"

    skipped_nonfinite_total = 0

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        ce_sum = kl_sum = val_sum = 0.0
        n_batches = 0
        ep_skipped = 0

        for batch in train_ds.iter_batches(args.batch_size, shuffle=True, seed=args.seed + epoch * 31):
            s = torch.as_tensor(batch["state"], dtype=torch.float32, device=device)
            c = torch.as_tensor(batch["candidates"], dtype=torch.float32, device=device)
            m = torch.as_tensor(batch["mask"], dtype=torch.float32, device=device)
            h = torch.as_tensor(batch["history"], dtype=torch.float32, device=device)
            y = torch.as_tensor(batch["action"], dtype=torch.long, device=device)
            w = torch.as_tensor(batch["sample_weight"], dtype=torch.float32, device=device)
            ret = torch.as_tensor(batch["returns"], dtype=torch.float32, device=device)
            ret_m = torch.as_tensor(batch["return_mask"], dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            logits, values = model(s, c, m, h)
            mask_value = torch.finfo(logits.dtype).min
            masked_logits = logits.masked_fill(m <= 0, mask_value)
            log_probs = F.log_softmax(masked_logits, dim=-1)
            valid = (m > 0).to(logits.dtype)
            valid_cnt = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
            one_hot = F.one_hot(y, num_classes=logits.shape[-1]).to(logits.dtype)
            smooth = float(args.label_smoothing)
            target_dist = (1.0 - smooth) * one_hot + smooth * (valid / valid_cnt) if smooth > 0 else one_hot
            row_nll = -(target_dist * torch.where(m > 0, log_probs, logits.new_zeros(()))).sum(dim=-1)
            ce_loss = (row_nll * w).sum() / w.sum().clamp_min(1e-8)

            kl_loss = logits.new_zeros(())
            ref_logits = None
            ref_values = None
            if args.ref_kl_coef > 0.0 or (args.value_coef > 0.0 and value_target_mode == "ref_distill"):
                with torch.no_grad():
                    ref_logits, ref_values = ref_model(s, c, m, h)
            if args.ref_kl_coef > 0.0 and ref_logits is not None:
                ref_scaled = ref_logits / float(args.ref_kl_temperature)
                ref_lp = F.log_softmax(ref_scaled.masked_fill(m <= 0, mask_value), dim=-1)
                pi_probs = log_probs.exp() * valid
                kl_terms = torch.where(m > 0, pi_probs * (log_probs - ref_lp), logits.new_zeros(()))
                kl_loss = kl_terms.sum(dim=-1).mean()

            val_loss = logits.new_zeros(())
            if args.value_coef > 0.0:
                if value_target_mode == "ref_distill" and ref_values is not None:
                    val_loss = 0.5 * (values - ref_values).square().mean()
                elif float(ret_m.sum().item()) > 0.0:
                    sq = 0.5 * (values - ret).square()
                    val_loss = (sq * ret_m).sum() / ret_m.sum().clamp_min(1.0)

            logit_l2_coef = float(getattr(args, "logit_l2_coef", 0.0))
            logit_l2 = compute_logit_l2_loss(logits, m) if logit_l2_coef > 0.0 else logits.new_zeros(())

            loss = (
                ce_loss
                + float(args.ref_kl_coef) * kl_loss
                + float(args.value_coef) * val_loss
                + logit_l2_coef * logit_l2
            )
            if not bool(torch.isfinite(loss)):
                ep_skipped += 1
                continue
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            if not bool(torch.isfinite(gnorm)):
                optimizer.zero_grad(set_to_none=True)
                ep_skipped += 1
                continue
            optimizer.step()
            scheduler.step()

            ce_sum += float(ce_loss.detach().cpu().item())
            kl_sum += float(kl_loss.detach().cpu().item())
            val_sum += float(val_loss.detach().cpu().item())
            n_batches += 1

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        skipped_nonfinite_total += ep_skipped
        ep_sec = time.perf_counter() - ep_t0
        val_report = evaluate_shards(model, val_ds, device=device, batch_size=args.eval_batch_size)
        sel_score = _selection_score(val_report, baseline_top1)
        is_best = sel_score < best_score
        if is_best:
            best_score = sel_score
            best_epoch = epoch
            best_val = val_report
            torch.save(
                build_selector_checkpoint_payload(
                    model,
                    metadata={
                        "stage": "phase2_stage2a_kscb_align",
                        "arm": arm_name,
                        "epoch": epoch,
                        "lr": args.lr,
                        "ref_kl_coef": args.ref_kl_coef,
                        "label_smoothing": args.label_smoothing,
                        "val_overall": val_report["overall"],
                        "val_slices": val_report["slices"],
                    },
                ),
                best_path,
            )

        peak_vram = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )
        row = {
            "arm": arm_name,
            "epoch": epoch,
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
            "train_ce": round(ce_sum / max(1, n_batches), 5),
            "train_ref_kl": round(kl_sum / max(1, n_batches), 5),
            "train_val_loss": round(val_sum / max(1, n_batches), 5),
            "skipped_nonfinite": ep_skipped,
            "epoch_sec": round(ep_sec, 2),
            "samples_per_sec": round(len(train_ds) / max(1e-6, ep_sec), 1),
            "peak_vram_mb": peak_vram,
            "selection_score": round(sel_score, 5),
            "is_best": is_best,
            "val": val_report,
        }
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        print(
            f"[kscb-align:{arm_name}] ep={epoch}/{args.epochs} sec={ep_sec:.1f}s ({row['samples_per_sec']} samp/s) "
            f"ce={row['train_ce']:.4f} kl={row['train_ref_kl']:.4f} "
            f"val_top1={val_report['overall']['top1']:.4f} val_nll={val_report['overall']['mean_nll']:.4f} "
            f"val_ent={val_report['overall']['mean_entropy']:.3f} "
            f"bomb={val_report['slices']['bomb'].get('top1')} lead={val_report['slices']['lead'].get('top1')} "
            f"val_ev={val_report['value'].get('ev')} vram={peak_vram}MB best={is_best}",
            flush=True,
        )
        print(format_behavior_scorecard(val_report["behavior"], label=f"{arm_name}:ep{epoch}"), flush=True)

    torch.save(
        build_selector_checkpoint_payload(
            model,
            metadata={"stage": "phase2_stage2a_kscb_align_latest", "arm": arm_name, "epoch": args.epochs},
        ),
        latest_path,
    )
    if not best_path.exists():
        torch.save(build_selector_checkpoint_payload(model), best_path)

    report = {
        "schema": "danks_phase2_stage2a_align_v1",
        "arm": arm_name,
        "device": str(device),
        "device_name": device_name(device),
        "hparams": {
            "lr": args.lr,
            "ref_kl_coef": args.ref_kl_coef,
            "ref_kl_temperature": args.ref_kl_temperature,
            "label_smoothing": args.label_smoothing,
            "value_coef": args.value_coef,
            "value_target_mode": value_target_mode,
            "bomb_weight": args.bomb_weight,
            "opening_single_weight": float(getattr(args, "opening_single_weight", 1.0)),
            "logit_l2_coef": float(getattr(args, "logit_l2_coef", 0.0)),
            "policy_head_hidden_max_norm": float(getattr(args, "policy_head_hidden_max_norm", 0.0)),
            "policy_head_output_scale": float(getattr(args, "policy_head_output_scale", 1.0)),
            "batch_size": args.batch_size,
            "epochs": args.epochs,
        },
        "policy_head_soften": soften_info,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "best_epoch": best_epoch,
        "best_selection_score": round(best_score, 5),
        "best_checkpoint": str(best_path),
        "best_checkpoint_sha256": _sha256_file(best_path),
        "skipped_nonfinite_total": skipped_nonfinite_total,
        "elapsed_sec": round(time.monotonic() - started, 2),
        "baseline_val": baseline_val,
        "best_val": best_val,
    }
    (out_dir / "align_report.json").write_text(
        json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _arm_worker_entry(
    arm_name: str,
    device_str: str,
    arm_out: str,
    args_dict: dict[str, Any],
    result_q: Any,
) -> None:
    try:
        ns = argparse.Namespace(**args_dict)
        rep = _run_single_device(ns, device_str=device_str, out_dir=Path(arm_out), arm_name=arm_name)
        result_q.put((arm_name, True, rep))
    except BaseException as exc:
        import traceback
        result_q.put((arm_name, False, traceback.format_exc()))


def run_alignment(args: argparse.Namespace) -> dict[str, Any]:
    started = time.monotonic()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_dual_sweep = (
        args.multi_gpu in ("auto", "on")
        and args.device != "cpu"
        and torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
    )
    if not use_dual_sweep:
        return _run_single_device(args, device_str=args.device, out_dir=out_dir, arm_name="single")

    # True Dual-T4 zero-contention parallelism: two isolated single-GPU processes
    # saturating cuda:0 (conservative calibration) and cuda:1 (stronger calibration) simultaneously!
    arm_configs = [
        (
            "gpu0_conservative",
            "cuda:0",
            {**vars(args)},
        ),
        (
            "gpu1_strong",
            "cuda:1",
            {
                **vars(args),
                "lr": float(args.lr) * 2.0,
                "ref_kl_coef": float(args.ref_kl_coef) * 0.4,
                "label_smoothing": min(0.10, float(args.label_smoothing) + 0.01),
                "seed": int(args.seed) + 17,
            },
        ),
    ]
    ctx = mp.get_context("spawn")
    result_q = ctx.Queue()
    procs: list[mp.Process] = []
    for arm_name, dev_str, cfg_dict in arm_configs:
        arm_out = str(out_dir / f"arm_{arm_name}")
        p = ctx.Process(target=_arm_worker_entry, args=(arm_name, dev_str, arm_out, cfg_dict, result_q))
        p.start()
        procs.append(p)

    arm_reports: dict[str, dict[str, Any]] = {}
    errors: dict[str, str] = {}
    for _ in procs:
        arm_name, ok, payload = result_q.get()
        if ok:
            arm_reports[arm_name] = payload
        else:
            errors[arm_name] = str(payload)
    for p in procs:
        p.join()
    if errors:
        raise RuntimeError(f"Dual-GPU alignment arm(s) failed: {errors}")

    winner_name = min(arm_reports, key=lambda k: float(arm_reports[k]["best_selection_score"]))
    winner = arm_reports[winner_name]
    final_best = out_dir / "best_aligned.pt"
    shutil.copy2(winner["best_checkpoint"], final_best)

    combined = {
        "schema": "danks_phase2_stage2a_align_v1",
        "mode": "dual_gpu_parallel_sweep",
        "gpu_ids": [0, 1],
        "winner_arm": winner_name,
        "best_epoch": winner["best_epoch"],
        "best_checkpoint": str(final_best),
        "best_checkpoint_sha256": _sha256_file(final_best),
        "train_rows": winner["train_rows"],
        "val_rows": winner["val_rows"],
        "skipped_nonfinite_total": sum(int(r["skipped_nonfinite_total"]) for r in arm_reports.values()),
        "elapsed_sec": round(time.monotonic() - started, 2),
        "baseline_val": winner["baseline_val"],
        "best_val": winner["best_val"],
        "arms": arm_reports,
    }
    (out_dir / "align_report.json").write_text(
        json.dumps(combined, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[kscb-align] dual-GPU winner={winner_name} (score={winner['best_selection_score']}) "
        f"val_top1={winner['best_val']['overall']['top1']} val_nll={winner['best_val']['overall']['mean_nll']} "
        f"bomb_top1={winner['best_val']['slices']['bomb'].get('top1')} elapsed={combined['elapsed_sec']}s",
        flush=True,
    )
    print(format_behavior_scorecard(winner["baseline_val"]["behavior"], label="BEFORE_RAW_INIT"), flush=True)
    print(format_behavior_scorecard(winner["best_val"]["behavior"], label="AFTER_BEST_ALIGNED"), flush=True)
    return combined


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard-dir", required=True, help="Directory containing KSCB .npz shards and shards_manifest.json.")
    p.add_argument("--init-checkpoint", required=True, help="Base checkpoint (e.g. v0.1.1).")
    p.add_argument("--output", required=True, help="Output directory for best_aligned.pt and align_report.json.")
    p.add_argument("--device", default="auto")
    p.add_argument("--multi-gpu", choices=("auto", "on", "off"), default="auto")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--eval-batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3.0e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--max-grad-norm", type=float, default=5.0)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--ref-kl-coef", type=float, default=0.02)
    p.add_argument("--ref-kl-temperature", type=float, default=1.5)
    p.add_argument("--value-coef", type=float, default=0.20)
    p.add_argument("--bomb-weight", type=float, default=2.0)
    p.add_argument("--lead-weight", type=float, default=1.5)
    p.add_argument("--play-weight", type=float, default=1.25)
    p.add_argument("--non-level2-weight", type=float, default=1.20)
    p.add_argument("--tribute-weight", type=float, default=1.20)
    p.add_argument(
        "--opening-single-weight",
        type=float,
        default=1.0,
        help="Optional CE downweight (<1.0) on opening-lead Single targets when a non-Single combo exists, mitigating 1-slot vs multi-combo argmax collapse.",
    )
    p.add_argument("--logit-l2-coef", type=float, default=0.0, help="Centered logit L2 z-loss to prevent logit explosion.")
    p.add_argument("--policy-head-hidden-max-norm", type=float, default=0.0, help="If >0, shrink policy_head[0].weight norm down to this cap at init.")
    p.add_argument("--policy-head-output-scale", type=float, default=1.0, help="Multiply policy_head[-1] weight+bias by this factor at init (preserves argmax).")
    p.add_argument("--seed", type=int, default=2026)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_alignment(args)
    print(
        "[kscb-align] complete:",
        json.dumps(
            {
                "winner_arm": report.get("winner_arm", report.get("arm", "single")),
                "best_epoch": report["best_epoch"],
                "elapsed_sec": report["elapsed_sec"],
                "baseline_overall": report["baseline_val"]["overall"],
                "best_overall": report["best_val"]["overall"],
                "best_bomb": report["best_val"]["slices"]["bomb"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
