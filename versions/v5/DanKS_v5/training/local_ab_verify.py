"""Controlled Local Small-Batch A/B Verification Pipeline: DanKS v4.5 (9.15M, Schema v2)
vs DanKS v5.0-M (20.55M, Schema v3 + L=128 + Per-Action Belief + 3-Round Own-Kind RelCmp).

Strictly equal data, equal seed, equal effective batch size (32,768 tokens / 512 steps via
grad_accum=4 fitting safely in 4 GB RTX 3050 Ti bf16 VRAM), and pre-registered 5-gate verdict.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import copy
import json
import math
from pathlib import Path
import random
import sqlite3
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guandan.engine.moves import Moves  # noqa: E402
from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH  # noqa: E402
from DanKS_v4.model.network import (  # noqa: E402
    DanKSv4Net,
    ModelConfig as ModelConfigV4,
    compute_belief_loss as compute_belief_loss_v4,
    load_deploy_checkpoint as load_deploy_v4,
)
from DanKS_v5.core.canonical import (  # noqa: E402
    deduplicate_legal_actions,
    infer_action_rank,
)
from DanKS_v5.core.features import (  # noqa: E402
    encode_actions_vectorized as encode_actions_v5,
    encode_public_state as encode_state_v5,
)
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_KIND_TO_IDX,
    BELIEF_THREAT_NAMES,
    BOMB_KINDS,
    CARD_TO_IDX,
    IDX_TO_CARD,
    KIND_PASS_IDX,
    NATURAL_RANKS,
    V4_ACTION_DIM,
    V4_HISTORY_DIM,
    V4_HISTORY_LEN,
    V4_STATE_DIM,
    card_to_engine,
    kind_to_engine,
)
from DanKS_v5.model.network import (  # noqa: E402
    DanKSv5Net,
    ModelConfig as ModelConfigV5,
    compute_belief_loss as compute_belief_loss_v5,
    load_deploy_checkpoint as load_deploy_v5,
)
from DanKS_v5.rl.csr_ops import (  # noqa: E402
    offsets_to_seg_ids,
    segment_argmax,
    segment_gather_chosen,
    segment_log_softmax,
    segment_mean,
    segment_softmax,
)
from DanKS_v5.training.bc_dataset import (  # noqa: E402
    CSRBatchV5,
    CSRSupervisedDatasetV5,
    SHARDS_MANIFEST_FILENAME,
    extract_csr_shards_v5,
    extract_eval_only_shards_v5,
)

DEFAULT_WORK_DIR = _REPO_ROOT / "runs" / "v50_local_ab_verify"
DATA_DIR = _V4_ROOT / "data_clean"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _compute_roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact Mann-Whitney U ROC-AUC without sklearn dependency."""
    y = y_true.astype(np.int8).reshape(-1)
    s = y_score.astype(np.float64).reshape(-1)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    # Average ranks for ties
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
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _compute_ece_15bin(conf: np.ndarray, corr: np.ndarray) -> float:
    n = int(conf.size)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for b in range(15):
        lo, hi = edges[b], edges[b + 1]
        m = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(corr[m].mean()) - float(conf[m].mean()))
    return float(ece)


def _build_cosine_lr(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float = 0.05,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_steps))
    warmup = max(1, int(round(total * warmup_ratio)))

    def fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        p = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=fn)


def _move_batch(b: CSRBatchV5, device: torch.device) -> CSRBatchV5:
    return CSRBatchV5(
        state_feats=b.state_feats.to(device, non_blocking=True),
        history=b.history.to(device, non_blocking=True),
        flat_actions=b.flat_actions.to(device, non_blocking=True),
        offsets=b.offsets.to(device, non_blocking=True),
        lengths=b.lengths.to(device, non_blocking=True),
        target_local_idx=b.target_local_idx.to(device, non_blocking=True),
        returns=b.returns.to(device, non_blocking=True),
        belief_dist=b.belief_dist.to(device, non_blocking=True),
        belief_mask=b.belief_mask.to(device, non_blocking=True),
        belief_bombs=b.belief_bombs.to(device, non_blocking=True),
        decision_mask=b.decision_mask.to(device, non_blocking=True),
        is_pass_target=b.is_pass_target.to(device, non_blocking=True),
        is_free_lead=b.is_free_lead.to(device, non_blocking=True),
        step_hist_len=b.step_hist_len.to(device, non_blocking=True),
    )


# ---------------------------------------------------------------------------
# Stage 1: Extract Unified Schema v3 Shards (Zero-Copy Shared by v4.5 & v5.0)
# ---------------------------------------------------------------------------


def stage_extract(work_dir: Path, *, kscb_train_games: int, kscb_val_games: int, num_workers: int) -> dict[str, Any]:
    shards_root = work_dir / "shards"
    specs = [
        ("kscb_train", DATA_DIR / "kscb_clean.jsonl.gz", "all_seats", "train", kscb_train_games, False),
        ("kscb_val", DATA_DIR / "kscb_clean.jsonl.gz", "all_seats", "val", kscb_val_games, False),
        ("tencent_train_human", DATA_DIR / "tencent_room_train.jsonl", "human_seats", None, None, False),
        ("tencent_val_human", DATA_DIR / "tencent_room_val.jsonl", "human_seats", None, None, False),
        ("blind_47_eval", DATA_DIR / "room_blind_test_47.jsonl", "human_seats", None, None, True),
        ("blind_100_eval", DATA_DIR / "room_blind_test_100.jsonl", "human_seats", None, None, True),
    ]
    summary: dict[str, Any] = {}
    for name, src, seat_filter, m_split, max_g, is_blind in specs:
        out_dir = shards_root / name
        m_file = out_dir / SHARDS_MANIFEST_FILENAME
        if m_file.is_file():
            m = json.loads(m_file.read_text(encoding="utf-8"))
            if m.get("max_games") == max_g:
                print(
                    f"[EXTRACT] Reusing existing {name}: games={m['num_games']}, "
                    f"steps={m['num_steps']}, mc={m['multi_choice_steps']}, gt64={m['gt64_steps']}",
                    flush=True,
                )
                summary[name] = m
                continue
        t0 = time.perf_counter()
        print(f"[EXTRACT] Extracting {name} (max_games={max_g}, workers={num_workers})...", flush=True)
        if is_blind:
            m = extract_eval_only_shards_v5(
                src, out_dir, seat_filter=seat_filter, manifest_path=DEFAULT_MANIFEST_PATH, num_workers=num_workers
            )
        else:
            m = extract_csr_shards_v5(
                src,
                out_dir,
                seat_filter=seat_filter,
                match_split=m_split,
                manifest_path=DEFAULT_MANIFEST_PATH,
                max_games=max_g,
                num_workers=num_workers,
            )
        dt = time.perf_counter() - t0
        print(
            f"[EXTRACT] Done {name} in {dt:.1f}s: games={m['num_games']}, "
            f"steps={m['num_steps']}, tokens={m['num_action_tokens']}, gt64={m['gt64_steps']}",
            flush=True,
        )
        summary[name] = m
    return summary


# ---------------------------------------------------------------------------
# Stage 2: Unified Equal-Batch-Size Supervised Trainer (supports v4.5 & v5.0)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_dataset_detailed(
    model: nn.Module,
    ds: CSRSupervisedDatasetV5,
    *,
    device: torch.device,
    slice_v4: bool,
    max_action_tokens: int = 8192,
    max_steps: int = 128,
) -> dict[str, Any]:
    model.eval()
    belief_fn = compute_belief_loss_v4 if slice_v4 else compute_belief_loss_v5
    use_amp = device.type == "cuda"

    nll_all: list[np.ndarray] = []
    top1_all: list[np.ndarray] = []
    top3_all: list[np.ndarray] = []
    conf_all: list[np.ndarray] = []
    hlen_all: list[np.ndarray] = []

    b_kl_sum = 0.0
    b_kl_cnt = 0.0
    b_bce_sum = 0.0
    b_batches = 0
    b_pred_list: list[np.ndarray] = []
    b_true_list: list[np.ndarray] = []
    vpub_mse_sum = 0.0
    vpub_cnt = 0

    for raw_b in ds.iter_batches(
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps,
        shuffle=False,
        seed=0,
        slice_v4=slice_v4,
    ):
        b = _move_batch(raw_b, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model.forward_public(
                b.state_feats,
                b.history,
                b.flat_actions,
                b.offsets,
                return_belief=True,
                detach_v_pub=True,
            )
        logits_f = out.flat_logits.float()
        v_pub_f = out.v_pub.float()
        vpub_mse_sum += float(F.mse_loss(v_pub_f, b.returns.float(), reduction="sum").item())
        vpub_cnt += int(b.returns.numel())

        logp = segment_log_softmax(logits_f, b.offsets)
        probs = segment_softmax(logits_f, b.offsets)
        chosen_logp = segment_gather_chosen(logp, b.offsets, b.target_local_idx, check_bounds=False)
        pred_local = segment_argmax(logits_f, b.offsets)
        max_prob = segment_gather_chosen(probs, b.offsets, pred_local, check_bounds=False)

        dm = (b.lengths > 1).cpu().numpy()
        if bool(dm.any()):
            nll_np = (-chosen_logp).cpu().numpy()[dm]
            t1_np = (pred_local == b.target_local_idx).cpu().numpy().astype(np.float32)[dm]
            cf_np = max_prob.cpu().numpy()[dm]
            hl_np = b.step_hist_len.cpu().numpy()[dm]

            # Exact Top-3 accuracy per multi-choice segment
            off_np = b.offsets.cpu().numpy()
            lg_np = logits_f.cpu().numpy()
            tgt_np = b.target_local_idx.cpu().numpy()
            t3_vals = []
            for si in np.flatnonzero(dm):
                s0, s1 = int(off_np[si]), int(off_np[si + 1])
                seg = lg_np[s0:s1]
                k = min(3, len(seg))
                top_k = np.argpartition(seg, -k)[-k:]
                t3_vals.append(1.0 if int(tgt_np[si]) in top_k else 0.0)

            nll_all.append(nll_np)
            top1_all.append(t1_np)
            top3_all.append(np.asarray(t3_vals, dtype=np.float32))
            conf_all.append(cf_np)
            hlen_all.append(hl_np)

        if out.belief_dist_logits is not None and out.belief_bomb_logits is not None:
            _, bm = belief_fn(
                out.belief_dist_logits,
                out.belief_bomb_logits,
                b.belief_dist,
                b.belief_mask,
                b.belief_bombs,
            )
            active = float(b.belief_mask.sum().item())
            b_kl_sum += float(bm["kl_loss"].item()) * active
            b_kl_cnt += active
            b_bce_sum += float(bm["bce_loss"].item())
            b_batches += 1
            b_pred_list.append(torch.sigmoid(out.belief_bomb_logits.float()).cpu().numpy())
            b_true_list.append(b.belief_bombs.cpu().numpy())

    nll_cat = np.concatenate(nll_all) if nll_all else np.zeros((0,), dtype=np.float32)
    t1_cat = np.concatenate(top1_all) if top1_all else np.zeros((0,), dtype=np.float32)
    t3_cat = np.concatenate(top3_all) if top3_all else np.zeros((0,), dtype=np.float32)
    cf_cat = np.concatenate(conf_all) if conf_all else np.zeros((0,), dtype=np.float32)
    hl_cat = np.concatenate(hlen_all) if hlen_all else np.zeros((0,), dtype=np.int64)

    le64 = hl_cat <= 64
    gt64 = hl_cat > 64

    aucs: dict[str, float] = {}
    mean_auc_6 = float("nan")
    mean_auc_all = float("nan")
    if b_pred_list:
        bp = np.concatenate(b_pred_list, axis=0)
        bt = np.concatenate(b_true_list, axis=0)
        k_dim = int(bp.shape[1])
        vals = []
        for j in range(k_dim):
            a = _compute_roc_auc_exact(bt[:, j], bp[:, j])
            cname = BELIEF_THREAT_NAMES[j] if j < len(BELIEF_THREAT_NAMES) else f"t{j}"
            aucs[cname] = round(a, 4) if math.isfinite(a) else float("nan")
            if math.isfinite(a):
                vals.append(a)
        mean_auc_all = float(np.mean(vals)) if vals else float("nan")
        vals6 = [aucs[BELIEF_THREAT_NAMES[j]] for j in range(min(6, k_dim)) if math.isfinite(aucs[BELIEF_THREAT_NAMES[j]])]
        mean_auc_6 = float(np.mean(vals6)) if vals6 else float("nan")

    return {
        "mc_steps": int(nll_cat.size),
        "mc_nll": round(float(nll_cat.mean()), 5) if nll_cat.size else float("nan"),
        "mc_top1": round(float(t1_cat.mean()), 5) if t1_cat.size else float("nan"),
        "mc_top3": round(float(t3_cat.mean()), 5) if t3_cat.size else float("nan"),
        "ece_15bin": round(_compute_ece_15bin(cf_cat, t1_cat), 5) if nll_cat.size else float("nan"),
        "le64_steps": int(le64.sum()),
        "le64_nll": round(float(nll_cat[le64].mean()), 5) if bool(le64.any()) else float("nan"),
        "le64_top1": round(float(t1_cat[le64].mean()), 5) if bool(le64.any()) else float("nan"),
        "gt64_steps": int(gt64.sum()),
        "gt64_nll": round(float(nll_cat[gt64].mean()), 5) if bool(gt64.any()) else float("nan"),
        "gt64_top1": round(float(t1_cat[gt64].mean()), 5) if bool(gt64.any()) else float("nan"),
        "v_pub_mse": round(vpub_mse_sum / max(1, vpub_cnt), 5),
        "belief_kl": round(b_kl_sum / max(1.0, b_kl_cnt), 5),
        "belief_bce": round(b_bce_sum / max(1, b_batches), 5),
        "belief_auc_6_mean": round(mean_auc_6, 4) if math.isfinite(mean_auc_6) else float("nan"),
        "belief_auc_all_mean": round(mean_auc_all, 4) if math.isfinite(mean_auc_all) else float("nan"),
        "belief_aucs": aucs,
    }


@torch.no_grad()
def calibrate_and_bake_platt(
    model: nn.Module,
    val_ds: CSRSupervisedDatasetV5,
    *,
    device: torch.device,
    slice_v4: bool,
) -> dict[str, float]:
    """Exact 1D convex Platt temperature calibration on validation multi-choice NLL + policy-head bake."""
    model.eval()
    use_amp = device.type == "cuda"
    segs: list[tuple[np.ndarray, int]] = []
    for raw_b in val_ds.iter_batches(max_action_tokens=8192, max_steps_per_batch=128, shuffle=False, slice_v4=slice_v4):
        b = _move_batch(raw_b, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = model.forward_public(b.state_feats, b.history, b.flat_actions, b.offsets, return_belief=False)
        lg = out.flat_logits.float().cpu().numpy().astype(np.float64)
        off = b.offsets.cpu().numpy()
        tgt = b.target_local_idx.cpu().numpy()
        for i in range(len(tgt)):
            s0, s1 = int(off[i]), int(off[i + 1])
            if s1 - s0 > 1:
                segs.append((lg[s0:s1], int(tgt[i])))

    def nll_beta(beta: float) -> float:
        tot = 0.0
        for z, t in segs:
            zb = z * beta
            m = zb.max()
            lse = m + math.log(float(np.exp(zb - m).sum()))
            tot += lse - zb[t]
        return tot / max(1, len(segs))

    # Golden-section search on beta in [0.1, 4.0]
    lo, hi = 0.1, 4.0
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = nll_beta(c), nll_beta(d)
    for _ in range(40):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = nll_beta(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = nll_beta(d)
    best_beta = 0.5 * (lo + hi)
    best_temp = 1.0 / best_beta
    nll_before = nll_beta(1.0)
    nll_after = nll_beta(best_beta)

    # Bake 1 / T* into policy_head.out
    model.policy_head.out.weight.data.mul_(best_beta)  # type: ignore[union-attr]
    if model.policy_head.out.bias is not None:  # type: ignore[union-attr]
        model.policy_head.out.bias.data.mul_(best_beta)  # type: ignore[union-attr]

    return {
        "temperature": round(best_temp, 5),
        "nll_before": round(nll_before, 5),
        "nll_after": round(nll_after, 5),
    }


def _fit_supervised(
    model: nn.Module,
    train_ds: CSRSupervisedDatasetV5,
    val_ds: CSRSupervisedDatasetV5,
    *,
    tag: str,
    device: torch.device,
    slice_v4: bool,
    epochs: int,
    lr: float,
    belief_coef: float,
    label_smoothing: float,
    anchor_l2_coef: float,
    anchor_sd: Mapping[str, Tensor] | None,
    early_stop_patience: int,
    seed: int,
    max_action_tokens: int = 8192,
    max_steps: int = 128,
    grad_accum: int = 4,
) -> dict[str, Any]:
    belief_fn = compute_belief_loss_v4 if slice_v4 else compute_belief_loss_v5
    use_amp = device.type == "cuda"

    # Strictly public parameters only (never oracle_critic)
    pub_named: list[tuple[str, nn.Parameter]] = []
    decay_p, no_decay_p = [], []
    for name, p in model.named_parameters():
        if name.startswith("oracle_critic."):
            continue
        pub_named.append((name, p))
        if p.ndim >= 2:
            decay_p.append(p)
        else:
            no_decay_p.append(p)
    pub_params = [p for _, p in pub_named]

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_p, "weight_decay": 1e-2},
            {"params": no_decay_p, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )

    # Count microbatches in epoch 0 for exact cosine schedule
    n_micro = sum(
        1
        for _ in train_ds.iter_batches(
            max_action_tokens=max_action_tokens,
            max_steps_per_batch=max_steps,
            shuffle=False,
            slice_v4=slice_v4,
        )
    )
    opt_steps_per_epoch = max(1, math.ceil(n_micro / grad_accum))
    scheduler = _build_cosine_lr(optimizer, total_steps=opt_steps_per_epoch * epochs)

    anchor_params: list[nn.Parameter] = []
    anchor_tensors: list[Tensor] = []
    if anchor_l2_coef > 0.0 and anchor_sd is not None:
        for name, p in pub_named:
            if name in anchor_sd:
                anchor_params.append(p)
                anchor_tensors.append(anchor_sd[name].detach().to(device=device, dtype=torch.float32).clone())

    best_nll = float("inf")
    best_epoch = 0
    best_sd: dict[str, Tensor] | None = None
    bad_epochs = 0
    history_log: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        accum_cnt = 0
        ep_loss_sum = 0.0
        ep_nll_sum = 0.0
        ep_mc_steps = 0.0
        ep_batches = 0

        for b_idx, raw_b in enumerate(
            train_ds.iter_batches(
                max_action_tokens=max_action_tokens,
                max_steps_per_batch=max_steps,
                shuffle=True,
                seed=seed + ep * 1009,
                slice_v4=slice_v4,
            )
        ):
            b = _move_batch(raw_b, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                out = model.forward_public(
                    b.state_feats,
                    b.history,
                    b.flat_actions,
                    b.offsets,
                    return_belief=True,
                    detach_v_pub=True,
                )
            logits_f = out.flat_logits.float()
            v_pub_f = out.v_pub.float()
            seg_ids, lengths = offsets_to_seg_ids(b.offsets, total_n=int(logits_f.shape[0]))
            dm = lengths > 1
            dm_f = dm.float()
            n_dec = dm_f.sum()
            safe_dec = n_dec.clamp(min=1.0)

            logp = segment_log_softmax(logits_f, b.offsets)
            chosen_logp = segment_gather_chosen(logp, b.offsets, b.target_local_idx, check_bounds=False)
            nll_step = -chosen_logp
            if label_smoothing > 0.0:
                mean_lp = segment_mean(logp, seg_ids, lengths)
                ce_step = (1.0 - label_smoothing) * nll_step - label_smoothing * mean_lp
            else:
                ce_step = nll_step
            policy_loss = (ce_step * dm_f).sum() / safe_dec

            tok_mask = dm[seg_ids].float()
            logit_l2 = 1e-4 * ((logits_f.square() * tok_mask).sum() / tok_mask.sum().clamp(min=1.0))

            b_loss, _ = belief_fn(
                out.belief_dist_logits,  # type: ignore[arg-type]
                out.belief_bomb_logits,  # type: ignore[arg-type]
                b.belief_dist,
                b.belief_mask,
                b.belief_bombs,
            )
            v_loss = F.mse_loss(v_pub_f, b.returns.float(), reduction="mean")

            total = policy_loss + logit_l2 + belief_coef * b_loss + 0.25 * v_loss
            if anchor_params:
                diffs = torch._foreach_sub([p.float() for p in anchor_params], anchor_tensors)
                sq_sum = torch.stack(torch._foreach_norm(diffs, 2.0)).square().sum()
                total = total + (0.5 * anchor_l2_coef) * sq_sum

            if not bool(torch.isfinite(total).item()):
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                continue

            (total / float(grad_accum)).backward()
            accum_cnt += 1

            ep_loss_sum += float(total.detach().item())
            ep_nll_sum += float((nll_step.detach() * dm_f).sum().item())
            ep_mc_steps += float(n_dec.item())
            ep_batches += 1

            if accum_cnt >= grad_accum:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(pub_params, 1.0).item())
                if math.isfinite(grad_norm):
                    optimizer.step()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0

        if accum_cnt > 0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(pub_params, 1.0).item())
            if math.isfinite(grad_norm):
                optimizer.step()
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accum_cnt = 0

        val_m = evaluate_dataset_detailed(
            model, val_ds, device=device, slice_v4=slice_v4, max_action_tokens=max_action_tokens, max_steps=max_steps
        )
        ep_sec = time.perf_counter() - t_ep
        tr_nll = ep_nll_sum / max(1.0, ep_mc_steps)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        rec = {
            "epoch": ep,
            "train_nll": round(tr_nll, 5),
            "val_nll": val_m["mc_nll"],
            "val_top1": val_m["mc_top1"],
            "val_gt64_nll": val_m["gt64_nll"],
            "val_b_kl": val_m["belief_kl"],
            "val_b_auc6": val_m["belief_auc_6_mean"],
            "val_b_auc_all": val_m["belief_auc_all_mean"],
            "lr": round(cur_lr, 7),
            "sec": round(ep_sec, 1),
        }
        history_log.append(rec)
        print(
            f"[{tag}] ep={ep:02d}/{epochs:02d} ({ep_sec:5.1f}s) | tr_nll={tr_nll:.4f} "
            f"val_nll={val_m['mc_nll']:.4f} top1={val_m['mc_top1']*100:.2f}% "
            f"gt64_nll={val_m['gt64_nll']:.4f} b_kl={val_m['belief_kl']:.4f} "
            f"auc6={val_m['belief_auc_6_mean']:.3f} aucAll={val_m['belief_auc_all_mean']:.3f}",
            flush=True,
        )

        if val_m["mc_nll"] < best_nll - 1e-4:
            best_nll = val_m["mc_nll"]
            best_epoch = ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= early_stop_patience:
                print(f"[{tag}] Early stop at ep={ep} (best_ep={best_epoch}, best_val_nll={best_nll:.4f})", flush=True)
                break

    if best_sd is not None:
        model.load_state_dict(best_sd, strict=True)
    return {
        "best_epoch": best_epoch,
        "best_val_nll": best_nll,
        "wall_sec": round(time.perf_counter() - t_start, 1),
        "epochs_log": history_log,
    }


def stage_train_arm(
    arm: str,
    work_dir: Path,
    *,
    device: torch.device,
    pretrain_epochs: int = 5,
    sft_epochs: int = 12,
    seed: int = 20261206,
    resume: bool = True,
) -> dict[str, Any]:
    assert arm in ("v45", "v50")
    slice_v4 = arm == "v45"
    shards_root = work_dir / "shards"
    ckpt_dir = work_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    pre_ckpt = ckpt_dir / f"{arm}_pretrain_deploy.pt"
    sft_ckpt = ckpt_dir / f"{arm}_sft_deploy.pt"
    log_json = ckpt_dir / f"{arm}_train_log.json"

    if resume and pre_ckpt.is_file() and sft_ckpt.is_file() and log_json.is_file():
        print(f"[TRAIN-{arm}] Reusing existing {pre_ckpt.name} & {sft_ckpt.name}", flush=True)
        return json.loads(log_json.read_text(encoding="utf-8"))

    kscb_tr = CSRSupervisedDatasetV5(shards_root / "kscb_train", for_training=True, preload_ram=True)
    kscb_va = CSRSupervisedDatasetV5(shards_root / "kscb_val", for_training=False, preload_ram=True)
    tc_tr = CSRSupervisedDatasetV5(shards_root / "tencent_train_human", for_training=True, preload_ram=True)
    tc_va = CSRSupervisedDatasetV5(shards_root / "tencent_val_human", for_training=False, preload_ram=True)

    _set_seed(seed)
    if slice_v4:
        model: nn.Module = DanKSv4Net(ModelConfigV4(), deploy_only=True).to(device)
        belief_coef = 0.15
    else:
        model = DanKSv5Net(ModelConfigV5(), deploy_only=True).to(device)
        belief_coef = 0.25

    pc = model.parameter_counts()  # type: ignore[operator]
    print(f"\n=== Training Arm {arm.upper()} (deploy={pc['deploy_total']/1e6:.2f}M, belief_coef={belief_coef}) ===", flush=True)

    if resume and pre_ckpt.is_file():
        print(f"[TRAIN-{arm}] Loading existing pretrain ckpt {pre_ckpt.name}", flush=True)
        model, pre_meta = (load_deploy_v4 if slice_v4 else load_deploy_v5)(pre_ckpt, map_location=device)
        pre_info = pre_meta.get("fit", {"reused": True})
    else:
        pre_info = _fit_supervised(
            model,
            kscb_tr,
            kscb_va,
            tag=f"{arm}-KSCB",
            device=device,
            slice_v4=slice_v4,
            epochs=pretrain_epochs,
            lr=2.5e-4,
            belief_coef=belief_coef,
            label_smoothing=0.0,
            anchor_l2_coef=0.0,
            anchor_sd=None,
            early_stop_patience=3,
            seed=seed,
        )
        model.export_deploy_checkpoint(pre_ckpt, metadata={"arm": arm, "stage": "pretrain", "fit": pre_info})  # type: ignore[operator]

    # SFT on Tencent Room Human with L2-SP anchor + Platt calibration
    _set_seed(seed + 101)
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    sft_info = _fit_supervised(
        model,
        tc_tr,
        tc_va,
        tag=f"{arm}-SFT",
        device=device,
        slice_v4=slice_v4,
        epochs=sft_epochs,
        lr=3e-5,
        belief_coef=belief_coef,
        label_smoothing=0.03,
        anchor_l2_coef=1e-3,
        anchor_sd=anchor_sd,
        early_stop_patience=4,
        seed=seed + 101,
    )
    platt = calibrate_and_bake_platt(model, tc_va, device=device, slice_v4=slice_v4)
    print(f"[TRAIN-{arm}] Platt T*={platt['temperature']} (val NLL {platt['nll_before']:.4f} -> {platt['nll_after']:.4f})", flush=True)
    model.export_deploy_checkpoint(
        sft_ckpt,
        metadata={"arm": arm, "stage": "sft_platt", "fit": sft_info, "platt": platt},
    )  # type: ignore[operator]

    out = {
        "arm": arm,
        "deploy_params": int(pc["deploy_total"]),
        "pretrain": pre_info,
        "sft": sft_info,
        "platt": platt,
    }
    _atomic_write_json(log_json, out)
    return out


# ---------------------------------------------------------------------------
# Stage 3: Full Evaluation (Blind Slices + Live 37-Loss Probe + 400g Arena)
# ---------------------------------------------------------------------------


def _run_live_37_loss_probe(
    v45_model: DanKSv4Net,
    v50_model: DanKSv5Net,
    device: torch.device,
) -> dict[str, Any]:
    """Read-only forensic comparison on the exact 37 losing live Guance games of iter03."""
    guance_src = Path(r"D:\project\guance\src")
    db_path = Path(r"D:\project\guance\local_data\data\guance.db")
    cap_root = Path(r"D:\project\guance\local_data\debug\captures")
    rules_dir = Path(r"D:\project\guance\release\Guance\_internal\danks_runtime\rules")
    if not (guance_src.is_dir() and db_path.is_file() and rules_dir.is_dir()):
        return {"skipped": True, "reason": "guance local_data not found"}

    if str(guance_src) not in sys.path:
        sys.path.insert(0, str(guance_src))

    from guance.application.trusted_replay import project_trusted_replay_facts
    from guance.domain.session import SessionEngine
    from guance.infrastructure.capture.live_subset import NormalExchangeLiveSubsetProvider
    from guance.infrastructure.capture.offline_replay import iter_debug_frames
    from guance.infrastructure.model.danks_v4.adapter import (
        WIRE_COMBO_TO_NAME,
        _DECLARATION_FAMILY_LABEL,
        danks_seat,
        declaration_context_rank,
        infer_v4_rank_wire,
        prepare_v4_turn,
        validate_danks_history_provenance,
        wire_cards_to_labels,
        wire_rank_to_engine_label,
    )
    from guance.infrastructure.protocol import live
    from DanKS_v5.core.schema import normalize_card, normalize_kind, normalize_rank

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    loss_rows = conn.execute(
        "SELECT id, capture_rel_path FROM matches "
        "WHERE model_id='danks-v4-v46-r2-iter03-onnx' AND won=0 ORDER BY net_bean_delta ASC"
    ).fetchall()
    conn.close()

    prov = NormalExchangeLiveSubsetProvider(
        rules_dir, allow_danks_opening=True, strongest_wild_declaration=True
    )

    stats: dict[str, Any] = {
        "games": 0,
        "multi_turns": 0,
        "turns_gt64": 0,
        "diffs_v50_vs_v45": 0,
        "max_live_prefix_diff": 0.0,
        "fl_has_str_total": 0,
        "fl_v45_str": 0,
        "fl_v50_str": 0,
        "fl_v45_single": 0,
        "fl_v50_single": 0,
        "opp_urgent_has_bomb_total": 0,
        "opp_urgent_v45_pass": 0,
        "opp_urgent_v50_pass": 0,
        "partner_low_fl_total": 0,
        "partner_low_v45_heavy": 0,
        "partner_low_v50_heavy": 0,
        "early_has_bomb_total": 0,
        "early_v45_bomb": 0,
        "early_v50_bomb": 0,
    }

    @torch.no_grad()
    def _pick_v45(s_vec: np.ndarray, h_mat: np.ndarray, a_mat: np.ndarray) -> int:
        out = v45_model.forward_public(
            torch.from_numpy(s_vec[None, :V4_STATE_DIM]).to(device),
            torch.from_numpy(h_mat[None, -V4_HISTORY_LEN:, :V4_HISTORY_DIM]).to(device),
            torch.from_numpy(a_mat[:, :V4_ACTION_DIM]).to(device),
            torch.tensor([0, len(a_mat)], dtype=torch.int64, device=device),
            return_belief=False,
        )
        return int(out.flat_logits.argmax().item())

    @torch.no_grad()
    def _pick_v50(s_vec: np.ndarray, h_mat: np.ndarray, a_mat: np.ndarray) -> int:
        out = v50_model.forward_public(
            torch.from_numpy(s_vec[None]).to(device),
            torch.from_numpy(h_mat[None]).to(device),
            torch.from_numpy(a_mat).to(device),
            torch.tensor([0, len(a_mat)], dtype=torch.int64, device=device),
            return_belief=False,
        )
        return int(out.flat_logits.argmax().item())

    for mr in loss_rows:
        gpath = cap_root / mr["capture_rel_path"] / "frames.jsonl"
        if not gpath.is_file():
            continue
        stats["games"] += 1
        sid = f"ro-v5-probe-{mr['id']}"
        prov.reset_session()
        prov.bind_runtime_session(sid)
        eng = SessionEngine(
            sid,
            aggregate_parser=live.parse_aggregate,
            accepted_host=live.GAME_HOST,
            event_adapter=prov.adapt_event,
            event_observer=prov.observe_applied,
            reset_observer=prov.reset_session,
        )
        seen: set[tuple[Any, int, int]] = set()
        for fr in iter_debug_frames(gpath):
            for u in eng.feed(fr.frame):
                if u.kind != "observation" or u.observation is None:
                    continue
                obs = u.observation
                if obs.my_seat is None or obs.current_seat != obs.my_seat:
                    continue
                ver = project_trusted_replay_facts(obs, prov)
                if ver is None:
                    continue
                view, facts = ver
                tk = (view.game_id, len(view.public_history), len(view.hand))
                if tk in seen:
                    continue
                seen.add(tk)
                rep = validate_danks_history_provenance(view, facts)
                td = None if view.free_lead else facts.current_winning_declaration.declaration
                prep = prepare_v4_turn(view, td, facts, rep)
                if len(prep.canonical_actions) <= 1:
                    continue

                hand_labels = [normalize_card(c) for c in wire_cards_to_labels(view.hand)]
                lvl = wire_rank_to_engine_label(view.level)
                assert lvl is not None
                my_seat_wire = int(view.my_seat)
                my_seat_cw = danks_seat(my_seat_wire)
                pub_rel = [int(view.remaining[(my_seat_wire - off) % 4]) for off in range(4)]

                played_rel = np.zeros((4, 54), dtype=np.float32)
                decl_by_idx = {
                    int(item.index): item.declaration
                    for item in facts.history_declarations
                    if item.status == "known" and item.declaration is not None
                }
                hist_evs = []
                for h_act in view.public_history:
                    actor_wire = int(h_act.player)
                    actor_cw = danks_seat(actor_wire)
                    rel_off = (my_seat_wire - actor_wire) % 4
                    is_fl_ev = bool(rep.free_lead_by_index.get(h_act.index, False))
                    rem_after = rep.remaining_after_by_index.get(h_act.index)
                    if h_act.kind == "pass":
                        hist_evs.append({
                            "player": actor_cw, "kind": "PASS", "rank": None, "cards": [],
                            "is_free_lead": False, "remaining_after": rem_after,
                        })
                        continue
                    c_lbls = [normalize_card(c) for c in wire_cards_to_labels(h_act.cards)]
                    for c_l in c_lbls:
                        played_rel[rel_off, CARD_TO_IDX[c_l]] += 1.0
                    decl = decl_by_idx.get(int(h_act.index))
                    if decl is not None:
                        k_name = _DECLARATION_FAMILY_LABEL[decl.family]
                        r_name = normalize_rank(declaration_context_rank(decl))
                    else:
                        k_name = WIRE_COMBO_TO_NAME[int(h_act.combo_type)]
                        r_name = normalize_rank(infer_v4_rank_wire(int(h_act.combo_type), h_act.cards, view.level))
                    hist_evs.append({
                        "player": actor_cw, "kind": k_name, "rank": r_name, "cards": c_lbls,
                        "is_free_lead": is_fl_ev, "remaining_after": rem_after,
                    })

                is_fl = bool(view.free_lead or td is None)
                if is_fl:
                    cur_kind = None
                    cur_rank = None
                    cur_size = 0
                    cur_cards = None
                    lp_rel = None
                else:
                    cur_kind = normalize_kind(_DECLARATION_FAMILY_LABEL[td.family])
                    cur_rank = normalize_rank(declaration_context_rank(td))
                    cur_cards = [normalize_card(c) for c in wire_cards_to_labels(view.lead_action.cards)]
                    cur_size = len(cur_cards)
                    lp_rel = (my_seat_wire - int(view.lead_action.player)) % 4

                ff_rel = -1 if rep.first_finisher_wire is None else (my_seat_wire - int(rep.first_finisher_wire)) % 4

                s5, h5 = encode_state_v5(
                    my_seat=my_seat_cw,
                    level=lvl,
                    my_hand=hand_labels,
                    public_counts_rel=pub_rel,
                    played_by_rel_seat=played_rel,
                    current_kind=cur_kind,
                    current_rank=cur_rank,
                    current_size=cur_size,
                    current_cards=cur_cards,
                    last_player_rel=lp_rel,
                    history_events=hist_evs,
                    first_finisher_rel=ff_rel,
                )
                a5 = encode_actions_v5(
                    hand_labels, lvl, prep.canonical_actions, pub_rel, cur_kind, last_player_rel=lp_rel
                )
                # Verify live Guance zero-copy prefix parity!
                p_diff = float(np.max(np.abs(s5[:V4_STATE_DIM] - prep.state_vec)))
                if p_diff > stats["max_live_prefix_diff"]:
                    stats["max_live_prefix_diff"] = p_diff

                i45 = _pick_v45(s5, h5, a5)
                i50 = _pick_v50(s5, h5, a5)
                act45 = prep.canonical_actions[i45]
                act50 = prep.canonical_actions[i50]

                stats["multi_turns"] += 1
                if len(hist_evs) > 64:
                    stats["turns_gt64"] += 1
                if i45 != i50:
                    stats["diffs_v50_vs_v45"] += 1

                has_bomb = any(a.kind in BOMB_KINDS for a in prep.canonical_actions)
                has_str = any(a.kind == "Straight" for a in prep.canonical_actions)
                next_cnt, partner_cnt, prev_cnt = pub_rel[1], pub_rel[2], pub_rel[3]

                if is_fl and has_str:
                    stats["fl_has_str_total"] += 1
                    if act45.kind == "Straight":
                        stats["fl_v45_str"] += 1
                    if act50.kind == "Straight":
                        stats["fl_v50_str"] += 1
                    if act45.kind == "Single":
                        stats["fl_v45_single"] += 1
                    if act50.kind == "Single":
                        stats["fl_v50_single"] += 1

                if (not is_fl) and (lp_rel in (1, 3)):
                    opp_r = next_cnt if lp_rel == 1 else prev_cnt
                    if 1 <= opp_r <= 5 and has_bomb:
                        stats["opp_urgent_has_bomb_total"] += 1
                        if act45.kind == "PASS":
                            stats["opp_urgent_v45_pass"] += 1
                        if act50.kind == "PASS":
                            stats["opp_urgent_v50_pass"] += 1

                if is_fl and (1 <= partner_cnt <= 3) and len(hand_labels) >= 5:
                    stats["partner_low_fl_total"] += 1
                    if len(act45.cards) >= 5:
                        stats["partner_low_v45_heavy"] += 1
                    if len(act50.cards) >= 5:
                        stats["partner_low_v50_heavy"] += 1

                if len(hand_labels) >= 18 and has_bomb:
                    stats["early_has_bomb_total"] += 1
                    if act45.kind in BOMB_KINDS:
                        stats["early_v45_bomb"] += 1
                    if act50.kind in BOMB_KINDS:
                        stats["early_v50_bomb"] += 1

    return stats


def _run_mirrored_arena_python(
    v50_model: DanKSv5Net,
    v45_model: DanKSv4Net,
    device: torch.device,
    *,
    num_pairs: int = 200,
    seed: int = 990000,
) -> dict[str, Any]:
    """Play ``num_pairs`` mirrored 2v2 H2H games (``2 * num_pairs`` total) between v5.0-M and v4.5."""
    rng = np.random.default_rng(seed)
    v50_model.eval()
    v45_model.eval()

    full_deck = [c for c in IDX_TO_CARD for _ in range(2)]  # 108 cards
    team_v50_beans: list[float] = []
    v50_wins = 0
    v50_2w = 0
    v50_2l = 0
    total_steps = 0
    t0 = time.perf_counter()

    def _play_one(init_hands: list[list[str]], lvl: str, first_seat: int, v50_seats: set[int]) -> tuple[float, int]:
        wild_lbl = f"H{lvl}"
        hands = [list(h) for h in init_hands]
        played_abs = np.zeros((4, 54), dtype=np.float32)
        rem = [27, 27, 27, 27]
        finish_order: list[int] = []
        history_events: list[dict[str, Any]] = []

        turn = first_seat
        last_eng: list[Any] | None = None
        last_kind: str | None = None
        last_rank: str | None = None
        last_cards: list[str] | None = None
        last_size = 0
        last_player_abs: int | None = None
        passes_since_play = 0
        steps = 0

        while True:
            # Skip finished players
            while rem[turn] == 0:
                if last_player_abs == turn:
                    # Trick returned to finished winner -> partner inherits free lead (Guandan Jiefeng!)
                    turn = (turn + 2) % 4
                    last_eng = None
                    last_kind = None
                    last_rank = None
                    last_cards = None
                    last_size = 0
                    last_player_abs = None
                    passes_since_play = 0
                    break
                turn = (turn + 1) % 4

            # Check if trick cleared back to last_player_abs
            if last_player_abs is not None and turn == last_player_abs:
                last_eng = None
                last_kind = None
                last_rank = None
                last_cards = None
                last_size = 0
                last_player_abs = None
                passes_since_play = 0

            is_fl = last_eng is None
            eng_hand = [card_to_engine(c) for c in hands[turn]]
            mv = Moves()
            if is_fl:
                mv.parse_first_action(eng_hand, eng_hand.count(wild_lbl), lvl)
            else:
                mv.parse_second_action(eng_hand, eng_hand.count(wild_lbl), lvl, last_eng, None, None)

            canon = deduplicate_legal_actions(hands[turn], lvl, mv)
            if len(canon) == 1:
                chosen = canon[0]
            else:
                pub_rel = [rem[(turn + off) % 4] for off in range(4)]
                played_rel = played_abs[[(turn + off) % 4 for off in range(4)]]
                lp_rel = None if (is_fl or last_player_abs is None) else (last_player_abs - turn) % 4
                ff_rel = -1 if not finish_order else (finish_order[0] - turn) % 4

                s5, h5 = encode_state_v5(
                    turn, lvl, hands[turn], pub_rel, played_rel,
                    None if is_fl else last_kind,
                    None if is_fl else last_rank,
                    0 if is_fl else last_size,
                    None if is_fl else last_cards,
                    lp_rel, history_events, first_finisher_rel=ff_rel,
                )
                a5 = encode_actions_v5(
                    hands[turn], lvl, canon, pub_rel, None if is_fl else last_kind, last_player_rel=lp_rel
                )
                with torch.inference_mode():
                    if turn in v50_seats:
                        out = v50_model.forward_public(
                            torch.from_numpy(s5[None]).to(device),
                            torch.from_numpy(h5[None]).to(device),
                            torch.from_numpy(a5).to(device),
                            torch.tensor([0, len(canon)], dtype=torch.int64, device=device),
                            return_belief=False,
                        )
                    else:
                        out = v45_model.forward_public(
                            torch.from_numpy(s5[None, :V4_STATE_DIM]).to(device),
                            torch.from_numpy(h5[None, -V4_HISTORY_LEN:, :V4_HISTORY_DIM]).to(device),
                            torch.from_numpy(a5[:, :V4_ACTION_DIM]).to(device),
                            torch.tensor([0, len(canon)], dtype=torch.int64, device=device),
                            return_belief=False,
                        )
                    chosen = canon[int(out.flat_logits.argmax().item())]

            steps += 1
            if chosen.kind == "PASS":
                passes_since_play += 1
                history_events.append({
                    "player": turn, "kind": "PASS", "rank": "PASS", "cards": [], "size": 0,
                    "is_free_lead": False, "wilds_used": 0, "remaining_after": rem[turn],
                })
            else:
                cards = list(chosen.cards)
                for c in cards:
                    hands[turn].remove(c)
                    played_abs[turn, CARD_TO_IDX[c]] += 1.0
                rem[turn] = len(hands[turn])
                last_kind = chosen.kind
                last_rank = chosen.rank
                last_cards = cards
                last_size = len(cards)
                last_player_abs = turn
                passes_since_play = 0
                eng_r = "B" if chosen.rank == "BJ" else ("R" if chosen.rank == "RJ" else chosen.rank)
                last_eng = [kind_to_engine(chosen.kind), eng_r, [card_to_engine(c) for c in cards]]
                history_events.append({
                    "player": turn, "kind": chosen.kind, "rank": chosen.rank, "cards": cards,
                    "size": len(cards), "is_free_lead": is_fl,
                    "wilds_used": cards.count(wild_lbl), "remaining_after": rem[turn],
                })
                if rem[turn] == 0:
                    finish_order.append(turn)
                    # Check if one team both finished
                    t0_done = (0 in finish_order) and (2 in finish_order)
                    t1_done = (1 in finish_order) and (3 in finish_order)
                    if t0_done or t1_done:
                        first_s = finish_order[0]
                        win_team = {0, 2} if first_s in (0, 2) else {1, 3}
                        partner_s = (first_s + 2) % 4
                        if len(finish_order) == 2:
                            mult = 4.0  # Double win (1st & 2nd)
                        elif finish_order[2] == partner_s:
                            mult = 2.0  # Single win (1st & 3rd)
                        else:
                            mult = 1.0  # Small win (1st & 4th)
                        v50_won = first_s in v50_seats
                        return (mult if v50_won else -mult), steps

            turn = (turn + 1) % 4
            if steps > 400:
                return 0.0, steps

    pair_diffs: list[float] = []
    for p_i in range(num_pairs):
        deck = list(full_deck)
        rng.shuffle(deck)
        init_h = [deck[s * 27 : (s + 1) * 27] for s in range(4)]
        lvl = NATURAL_RANKS[int(rng.integers(0, 13))]
        fs = int(rng.integers(0, 4))

        b_a, st_a = _play_one(init_h, lvl, fs, {0, 2})
        b_b, st_b = _play_one(init_h, lvl, fs, {1, 3})
        total_steps += st_a + st_b
        for b in (b_a, b_b):
            team_v50_beans.append(b)
            if b > 0:
                v50_wins += 1
            if b == 4.0:
                v50_2w += 1
            elif b == -4.0:
                v50_2l += 1
        pair_diffs.append(0.5 * (b_a + b_b))
        if (p_i + 1) % 50 == 0 or (p_i + 1) == num_pairs:
            elapsed = time.perf_counter() - t0
            cur_ev = float(np.mean(pair_diffs))
            cur_se = float(np.std(pair_diffs, ddof=1) / math.sqrt(len(pair_diffs))) if len(pair_diffs) > 1 else 0.0
            print(
                f"[ARENA] pairs={p_i+1}/{num_pairs} ({elapsed:.1f}s) | "
                f"v5.0-M WR={v50_wins/(2*(p_i+1))*100:.2f}% BeanEV={cur_ev:+.3f} ± {cur_se:.3f} "
                f"(2W={v50_2w}, 2L={v50_2l})",
                flush=True,
            )

    arr = np.asarray(pair_diffs, dtype=np.float64)
    ev = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    z = ev / se if se > 1e-9 else 0.0
    p_gt0 = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    n_games = 2 * num_pairs
    return {
        "n_pairs": num_pairs,
        "n_games": n_games,
        "v50_win_rate": round(v50_wins / n_games, 4),
        "v50_bean_ev": round(ev, 4),
        "v50_bean_se": round(se, 4),
        "p_v50_gt_v45": round(p_gt0, 4),
        "v50_double_win_rate": round(v50_2w / n_games, 4),
        "v50_double_loss_rate": round(v50_2l / n_games, 4),
        "avg_steps": round(total_steps / n_games, 1),
        "wall_sec": round(time.perf_counter() - t0, 1),
    }


def stage_eval(work_dir: Path, *, device: torch.device, arena_pairs: int = 200) -> dict[str, Any]:
    shards_root = work_dir / "shards"
    ckpt_dir = work_dir / "ckpts"

    eval_datasets = {
        "kscb_val": CSRSupervisedDatasetV5(shards_root / "kscb_val", for_training=False, preload_ram=True),
        "tencent_val": CSRSupervisedDatasetV5(shards_root / "tencent_val_human", for_training=False, preload_ram=True),
        "blind_47": CSRSupervisedDatasetV5(shards_root / "blind_47_eval", for_training=False, preload_ram=True),
        "blind_100": CSRSupervisedDatasetV5(shards_root / "blind_100_eval", for_training=False, preload_ram=True),
    }

    v45_pre, _ = load_deploy_v4(ckpt_dir / "v45_pretrain_deploy.pt", map_location=device)
    v45_sft, _ = load_deploy_v4(ckpt_dir / "v45_sft_deploy.pt", map_location=device)
    v50_pre, _ = load_deploy_v5(ckpt_dir / "v50_pretrain_deploy.pt", map_location=device)
    v50_sft, _ = load_deploy_v5(ckpt_dir / "v50_sft_deploy.pt", map_location=device)

    results: dict[str, Any] = {"splits": {}}
    for split_name, ds in eval_datasets.items():
        print(f"[EVAL] Evaluating split={split_name}...", flush=True)
        results["splits"][split_name] = {
            "v45_pre": evaluate_dataset_detailed(v45_pre, ds, device=device, slice_v4=True),
            "v50_pre": evaluate_dataset_detailed(v50_pre, ds, device=device, slice_v4=False),
            "v45_sft": evaluate_dataset_detailed(v45_sft, ds, device=device, slice_v4=True),
            "v50_sft": evaluate_dataset_detailed(v50_sft, ds, device=device, slice_v4=False),
        }

    # Check learned weight norm on the 16 per-action belief channels in ActionEncoderV5.in_proj
    in_w = v50_sft.action_encoder.in_proj.weight.detach().float().cpu()  # [320, 358]
    base_rms = float(in_w[:, :-16].pow(2).mean().sqrt().item())
    belief16_rms = float(in_w[:, -16:].pow(2).mean().sqrt().item())
    belief16_per_ch = [round(float(in_w[:, -16 + i].norm().item()), 4) for i in range(16)]
    results["per_action_belief_channel_diagnostics"] = {
        "base_342_weight_rms": round(base_rms, 5),
        "belief_16_weight_rms": round(belief16_rms, 5),
        "ratio_belief_to_base": round(belief16_rms / max(1e-9, base_rms), 4),
        "per_channel_l2_norms": belief16_per_ch,
    }

    print("[EVAL] Running read-only 37-loss live Guance probe...", flush=True)
    results["live_37_loss_probe"] = _run_live_37_loss_probe(v45_sft, v50_sft, device)

    if arena_pairs > 0:
        print(f"[EVAL] Running {arena_pairs * 2}-game mirrored H2H arena (v5.0-M SFT vs v4.5 SFT)...", flush=True)
        results["mirrored_arena_sft"] = _run_mirrored_arena_python(
            v50_sft, v45_sft, device, num_pairs=arena_pairs, seed=990000
        )

    # Pre-registered 5-gate verdict summary (gates 1..4 here; gate 5 ONNX verified by system python)
    kv45 = results["splits"]["kscb_val"]["v45_pre"]
    kv50 = results["splits"]["kscb_val"]["v50_pre"]
    b100_45 = results["splits"]["blind_100"]["v45_sft"]
    b100_50 = results["splits"]["blind_100"]["v50_sft"]
    tv50_pre = results["splits"]["tencent_val"]["v50_pre"]
    tv50_sft = results["splits"]["tencent_val"]["v50_sft"]

    delta_kscb_nll = round(kv50["mc_nll"] - kv45["mc_nll"], 5)
    delta_b100_nll = round(b100_50["mc_nll"] - b100_45["mc_nll"], 5)
    delta_b100_top1 = round(b100_50["mc_top1"] - b100_45["mc_top1"], 5)

    # Pooled <=64 vs >64 NLL margin across kscb_val (pre) and blind_100 (sft)
    d_le64_kscb = round(kv50["le64_nll"] - kv45["le64_nll"], 5)
    d_gt64_kscb = round(kv50["gt64_nll"] - kv45["gt64_nll"], 5)
    d_le64_b100 = round(b100_50["le64_nll"] - b100_45["le64_nll"], 5)
    d_gt64_b100 = round(b100_50["gt64_nll"] - b100_45["gt64_nll"], 5)

    results["summary_deltas"] = {
        "kscb_val_pre_delta_nll": delta_kscb_nll,
        "kscb_val_pre_delta_top1": round(kv50["mc_top1"] - kv45["mc_top1"], 5),
        "blind100_sft_delta_nll": delta_b100_nll,
        "blind100_sft_delta_top1": delta_b100_top1,
        "tencent_val_v50_sft_gain_nll": round(tv50_sft["mc_nll"] - tv50_pre["mc_nll"], 5),
        "kscb_val_le64_delta_nll": d_le64_kscb,
        "kscb_val_gt64_delta_nll": d_gt64_kscb,
        "blind100_le64_delta_nll": d_le64_b100,
        "blind100_gt64_delta_nll": d_gt64_b100,
        "belief_kl_kscb_delta": round(kv50["belief_kl"] - kv45["belief_kl"], 5),
        "belief_kl_b100_delta": round(b100_50["belief_kl"] - b100_45["belief_kl"], 5),
        "belief_auc15_kscb": kv50["belief_auc_all_mean"],
        "belief_auc15_b100": b100_50["belief_auc_all_mean"],
    }

    _atomic_write_json(work_dir / "ab_scorecard.json", results)
    print(f"\n=== SAVED FULL SCORECARD: {work_dir / 'ab_scorecard.json'} ===", flush=True)
    print(json.dumps(results["summary_deltas"], indent=2, ensure_ascii=False), flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Local small-batch v4.5 vs v5.0-M A/B verification")
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    ap.add_argument("--stage", choices=("extract", "train_v45", "train_v50", "eval", "all"), default="all")
    ap.add_argument("--kscb-train-games", type=int, default=1500)
    ap.add_argument("--kscb-val-games", type=int, default=300)
    ap.add_argument("--pretrain-epochs", type=int, default=5)
    ap.add_argument("--sft-epochs", type=int, default=12)
    ap.add_argument("--arena-pairs", type=int, default=200)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LOCAL-AB] device={device}, work_dir={args.work_dir}, stage={args.stage}", flush=True)
    resume = not args.no_resume

    if args.stage in ("extract", "all"):
        stage_extract(
            args.work_dir,
            kscb_train_games=args.kscb_train_games,
            kscb_val_games=args.kscb_val_games,
            num_workers=args.num_workers,
        )
    if args.stage in ("train_v45", "all"):
        stage_train_arm(
            "v45",
            args.work_dir,
            device=device,
            pretrain_epochs=args.pretrain_epochs,
            sft_epochs=args.sft_epochs,
            seed=args.seed,
            resume=resume,
        )
    if args.stage in ("train_v50", "all"):
        stage_train_arm(
            "v50",
            args.work_dir,
            device=device,
            pretrain_epochs=args.pretrain_epochs,
            sft_epochs=args.sft_epochs,
            seed=args.seed,
            resume=resume,
        )
    if args.stage in ("eval", "all"):
        stage_eval(args.work_dir, device=device, arena_pairs=args.arena_pairs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
