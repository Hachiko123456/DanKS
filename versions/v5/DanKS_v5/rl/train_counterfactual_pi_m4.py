"""DanKS v5.0 Stage 2B Production CLI: M=4 Multi-World Unbiased Counterfactual Policy
Improvement (Locally Proven Arm B Recipe) + Upgraded 7-Gate Anti-Regression Pareto Acceptance
& Automatic Model Soup Sweep.

Key design invariants:
  1. 100% pure zero-search neural network (ZERO NewRet, ZERO inference-time search,
     ZERO heuristic action pruning, ZERO modifications to versions/v4, versions/v3, or guance).
  2. Multi-World Determinized CRN (`num_worlds = 4` default):
       - Balanced 6-room pool (2 mirror `champ` + 2 het vs `v4.6-r2 iter03` +
         1 het vs `v5_hco_winner` + 1 FableDan; gracefully adapts when optional refs absent).
       - At each sampled decision state `s`, records `state_v3`, `hist_v3`, `actions_v3`,
         `cand_idxs`, AND true hidden-hand `belief_dist [3, 16]`, `belief_mask [16]`,
         `belief_bombs [15]` BEFORE any world redeal.
       - Constructs `M` consistent hidden-hand worlds (`w = 0` exact true deal,
         `w = 1..M-1` via `table.clone()` + `redeal_hidden_hands(seat, world_seed)` with
         strict 108-card conservation verification), clones and steps all `K <= 6` clean
         neural candidates in parallel (`M * K` branches sharing exact CRN deals), plays
         to settlement via `run_batched_policy_tables_v5`, and averages
         `q_mean[c] = mean_w(reward_norm[w, c, seat])`.
       - Logs real-time SNR diagnostics (`nonzero_q_pct`, `cross_world_corr`,
         `top1_world_agree`) every iteration.
  3. Unbiased Policy-Weighted Baseline + Closed-Form Mirror Descent + Strict `epochs = 1`
     + Continuous `BeliefHeadV5` Update:
       - `p_old_cand = softmax(z_old[C])`
       - `v_base = sum(p_old_cand * q_mean)`
       - `adv = q_mean - v_base` (strictly linear -> zero Winner's Curse!)
       - `p_target = softmax(z_old[C] + adv / tau)` -> cross-entropy on candidates +
         non-candidate logit MSE + R-NaD moving outer anchor (`prev_champ`) bidirectional KL
         + light frozen original anchor (`orig_anchor`) bidirectional KL.
       - Adds `belief_coef * compute_belief_loss(...)` (`belief_coef = 0.25` default) on the
         recorded true hidden-hand targets; `DanKSv5Net.forward_public` strictly `.detach()`es
         belief before actor so policy loss NEVER corrupts `BeliefHeadV5`.
       - Strict `epochs = 1` default with micro-batching / `grad_accum` fitting safely on
         both Colab L4 22 GB and local RTX 3050 Ti 4 GB.
  4. 7-Gate Anti-Regression Pareto Acceptance + Model Soup Sweep
     (`alpha in (1.0, 0.75, 0.50, 0.25)`), best-rejected archiving (`iter_XX_best_cand.pt`),
     full `--resume` + `--drive-dir` mirroring, and auto-stop after 2 consecutive rejects.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core import native_bridge  # noqa: E402
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_DIM,
    ACTION_OFFSET_KIND_OH,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_BOMB_IDX,
    KIND_FOUR_KINGS_IDX,
    KIND_PASS_IDX,
    KIND_STRAIGHT_FLUSH_IDX,
    KIND_STRAIGHT_IDX,
    KIND_STRAIGHT_PAIR_IDX,
    KIND_STRAIGHT_TRIPLE_IDX,
    KIND_TRIPLE_PLUS_IDX,
    SCHEMA_VERSION,
    STATE_COL_CTRL_OPP_LE5,
    STATE_DIM,
)
from DanKS_v5.model.amp_utils import resolve_amp_config  # noqa: E402
from DanKS_v5.model.fabledan_gpu import BatchedTorchFableModel  # noqa: E402
from DanKS_v5.model.network import (  # noqa: E402
    DEPLOY_CHECKPOINT_FORMAT,
    DanKSv5Net,
    ModelConfig,
    compute_belief_loss,
    load_deploy_checkpoint,
)
from DanKS_v5.model.v46_adapter import load_v46_adapter  # noqa: E402
from DanKS_v5.rl.pareto_gate import (  # noqa: E402
    ParetoGateEvaluatorV5,
    ParetoGateThresholdsV5,
    opening_strength_from_h54,
    run_batched_policy_tables_v5,
    strip_raw_caches,
    verify_table_108_conservation,
)

SOUP_ALPHAS: tuple[float, ...] = (1.0, 0.75, 0.50, 0.25)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(
        path, json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def _append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n"
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def _mirror_file(src: Path, dst_dir: Path | None, rel_name: str | None = None) -> None:
    if dst_dir is None or not src.is_file():
        return
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / (rel_name or src.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _clone_v5_model(net: DanKSv5Net, device: torch.device) -> DanKSv5Net:
    cloned = DanKSv5Net(net.config, deploy_only=bool(net.deploy_only))
    cloned.load_state_dict(
        {k: v.detach().clone() for k, v in net.state_dict().items()}, strict=True
    )
    cloned.to(device)
    cloned.eval()
    return cloned


def interpolate_model_soup_v5(
    base_net: DanKSv5Net,
    new_net: DanKSv5Net,
    alpha: float,
    device: torch.device | str,
) -> DanKSv5Net:
    """Linear weight-space interpolation: ``theta = (1 - alpha) * base + alpha * new``."""
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    if bool(base_net.deploy_only) != bool(new_net.deploy_only):
        raise ValueError(
            f"base_net.deploy_only ({base_net.deploy_only}) != new_net.deploy_only ({new_net.deploy_only})"
        )
    dev = torch.device(device)
    mixed_net = DanKSv5Net(base_net.config, deploy_only=bool(base_net.deploy_only))
    sd_b = base_net.state_dict()
    sd_n = new_net.state_dict()
    mixed_sd: dict[str, torch.Tensor] = {}
    for k, vb in sd_b.items():
        if torch.is_floating_point(vb):
            vn = sd_n[k].detach().to(device=vb.device, dtype=vb.dtype)
            mixed_sd[k] = (1.0 - a) * vb.detach() + a * vn
        else:
            mixed_sd[k] = vb.detach().clone()
    mixed_net.load_state_dict(mixed_sd, strict=True)
    mixed_net.to(dev)
    mixed_net.eval()
    return mixed_net


def select_clean_candidates_v5(
    lg_main: np.ndarray,
    act_mat: np.ndarray,
    is_free_lead: bool,
    *,
    state_vec: np.ndarray | None = None,
    lg_div1: np.ndarray | None = None,
    lg_div2: np.ndarray | None = None,
    k_max: int = 6,
) -> list[int]:
    """Zero-NewRet, zero-pruning candidate selection via neural diversity + kind coverage."""
    n = int(len(lg_main))
    if n <= k_max:
        return list(range(n))

    chosen: list[int] = []
    seen: set[int] = set()

    def add(idx: int) -> None:
        if idx not in seen and len(chosen) < k_max:
            seen.add(idx)
            chosen.append(idx)

    # 1. Champion Top-3
    for i in np.argsort(-lg_main)[:3]:
        add(int(i))

    # 2. Primary diverse reference bot Top-2 (e.g. v46_champ / v5_hco_winner)
    if lg_div1 is not None:
        for i in np.argsort(-lg_div1)[:2]:
            add(int(i))

    # 3. Structural kind coverage using pure neural logits (ZERO rule pruning!)
    kinds = np.argmax(act_mat[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11], axis=1)
    if not is_free_lead:
        pass_idxs = np.flatnonzero(kinds == KIND_PASS_IDX)
        if len(pass_idxs) > 0:
            add(int(pass_idxs[0]))
        if state_vec is not None and float(state_vec[STATE_COL_CTRL_OPP_LE5]) > 0.5:
            bomb_idxs = np.flatnonzero(
                (kinds == KIND_BOMB_IDX)
                | (kinds == KIND_STRAIGHT_FLUSH_IDX)
                | (kinds == KIND_FOUR_KINGS_IDX)
            )
            if len(bomb_idxs) > 0:
                best_bomb = int(bomb_idxs[int(np.argmax(lg_main[bomb_idxs]))])
                add(best_bomb)
    else:
        str_idxs = np.flatnonzero(kinds == KIND_STRAIGHT_IDX)
        if len(str_idxs) > 0:
            best_str = int(str_idxs[int(np.argmax(lg_main[str_idxs]))])
            add(best_str)
        long_idxs = np.flatnonzero(
            (kinds == KIND_STRAIGHT_IDX)
            | (kinds == KIND_TRIPLE_PLUS_IDX)
            | (kinds == KIND_STRAIGHT_PAIR_IDX)
            | (kinds == KIND_STRAIGHT_TRIPLE_IDX)
        )
        if len(long_idxs) > 0:
            best_long = int(long_idxs[int(np.argmax(lg_main[long_idxs]))])
            add(best_long)

    # 4. Secondary diverse ref bot Top-2, then champion Top-K fill
    if lg_div2 is not None:
        for i in np.argsort(-lg_div2)[:2]:
            add(int(i))
    for i in np.argsort(-lg_main):
        if len(chosen) >= k_max:
            break
        add(int(i))
    return chosen


def _encode_and_score_v5(
    tables: Sequence[Any],
    net: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    compute_dtype: torch.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bsz = len(tables)
    sv = np.empty((bsz, STATE_DIM), dtype=np.float32)
    hm = np.empty((bsz, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
    total_act = sum(int(t.num_legal_actions) for t in tables)
    am = np.empty((total_act, ACTION_DIM), dtype=np.float32)
    offs = np.empty(bsz + 1, dtype=np.int64)
    offs[0] = 0
    for bi, t in enumerate(tables):
        s = int(t.current_seat)
        na = int(t.num_legal_actions)
        t.encode_public_state_into(s, sv[bi], hm[bi])
        a0 = int(offs[bi])
        a1 = a0 + na
        t.encode_actions_into(s, am[a0:a1])
        offs[bi + 1] = a1
    with torch.inference_mode(), torch.amp.autocast(
        device_type=device.type, dtype=compute_dtype, enabled=amp_enabled
    ):
        out = net.forward_public(  # type: ignore[operator]
            torch.from_numpy(sv).to(device),
            torch.from_numpy(hm).to(device),
            torch.from_numpy(am).to(device),
            torch.from_numpy(offs).to(device),
            return_belief=False,
            detach_v_pub=True,
        )
    return sv, hm, am, offs, out.flat_logits.float().cpu().numpy()


def _score_v5_from_encoded(
    sv: np.ndarray,
    hm: np.ndarray,
    am: np.ndarray,
    offs: np.ndarray,
    net: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    compute_dtype: torch.dtype,
) -> np.ndarray:
    with torch.inference_mode(), torch.amp.autocast(
        device_type=device.type, dtype=compute_dtype, enabled=amp_enabled
    ):
        out = net.forward_public(  # type: ignore[operator]
            torch.from_numpy(sv).to(device),
            torch.from_numpy(hm).to(device),
            torch.from_numpy(am).to(device),
            torch.from_numpy(offs).to(device),
            return_belief=False,
            detach_v_pub=True,
        )
    return out.flat_logits.float().cpu().numpy()


def _sample_host_action(logits: np.ndarray, temp: float, rng: np.random.Generator) -> int:
    if temp <= 1e-6 or len(logits) <= 1:
        return int(np.argmax(logits))
    scaled = (logits - float(logits.max())) / float(temp)
    scaled = np.clip(scaled, -60.0, 0.0)
    probs = np.exp(scaled)
    probs /= probs.sum()
    return int(rng.choice(len(logits), p=probs))


def build_v5_room_pool(
    ref_keys: Sequence[str],
    has_fabledan: bool,
    *,
    room_profile: str = "het_6",
) -> list[list[str]]:
    """Build balanced Stage 2B 6-room pool with ``champ`` always on seat 0.

    Profiles:
      - ``"het_6"`` (default): 1 mirror + 1 2v2-vs-v46 + 4 1v3 het rooms when all 4 refs present.
      - ``"balanced_2v2"``: 50% strong 2v2 (1 mirror + 2x 2v2-vs-v46) + 50% diverse 1v3
        (1v3 v4.6 + mixed HCO 1v3 + 1v3 FableDan), sharpening 1st-place conversion & 2v2 vs v4.6
        while preserving full heterogeneous partner robustness.
    """
    prof = str(room_profile or "het_6").strip().lower()
    if prof not in ("het_6", "balanced_2v2"):
        raise ValueError(f"Unsupported room_profile: {room_profile!r}")
    avail = set(ref_keys)

    if prof == "balanced_2v2":
        rooms_b: list[list[str]] = [["champ", "champ", "champ", "champ"]]
        if "v46_champ" in avail:
            rooms_b.append(["champ", "v46_champ", "champ", "v46_champ"])
            rooms_b.append(["champ", "v46_champ", "champ", "v46_champ"])
            rooms_b.append(["champ", "v46_champ", "v46_champ", "v46_champ"])
        else:
            rooms_b.append(["champ", "champ", "champ", "champ"])
            rooms_b.append(["champ", "champ", "champ", "champ"])
        if "v5_hco_winner" in avail and "v5_hco_avg" in avail:
            opp3 = "v46_champ" if "v46_champ" in avail else "v5_hco_winner"
            rooms_b.append(["champ", "v5_hco_avg", "v5_hco_winner", opp3])
        elif "v5_hco_winner" in avail:
            opp3 = "v46_champ" if "v46_champ" in avail else "v5_hco_winner"
            rooms_b.append(["champ", "v5_hco_winner", "v5_hco_winner", opp3])
        elif "v5_hco_avg" in avail:
            opp3 = "v46_champ" if "v46_champ" in avail else "v5_hco_avg"
            rooms_b.append(["champ", "v5_hco_avg", "v5_hco_avg", opp3])
        if has_fabledan:
            rooms_b.append(["champ", "fabledan", "fabledan", "fabledan"])
        return rooms_b

    # When all 4 evaluated archetypes are available (v46_champ + v5_hco_winner + v5_hco_avg + fabledan),
    # build a 6-room pool covering mirror, 2v2 vs v46, and all 4 evaluated heterogeneous partner archetypes.
    if (
        "v46_champ" in avail
        and "v5_hco_winner" in avail
        and "v5_hco_avg" in avail
        and has_fabledan
    ):
        return [
            ["champ", "champ", "champ", "champ"],
            ["champ", "v46_champ", "champ", "v46_champ"],
            ["champ", "v46_champ", "v46_champ", "v46_champ"],
            ["champ", "v5_hco_winner", "v5_hco_winner", "v46_champ"],
            ["champ", "v5_hco_avg", "v5_hco_avg", "v46_champ"],
            ["champ", "fabledan", "fabledan", "fabledan"],
        ]

    rooms: list[list[str]] = [
        ["champ", "champ", "champ", "champ"],
        ["champ", "champ", "champ", "champ"],
    ]

    if "v46_champ" in avail:
        rooms.append(["champ", "v46_champ", "champ", "v46_champ"])
        rooms.append(["champ", "v46_champ", "v46_champ", "v46_champ"])

    if "v5_hco_winner" in avail:
        opp3 = "v46_champ" if "v46_champ" in avail else "v5_hco_winner"
        rooms.append(["champ", "v5_hco_winner", "v5_hco_winner", opp3])
    elif "v5_hco_avg" in avail:
        opp3 = "v46_champ" if "v46_champ" in avail else "v5_hco_avg"
        rooms.append(["champ", "v5_hco_avg", "v5_hco_avg", opp3])
    elif "control" in avail:
        opp3 = "aggro" if "aggro" in avail else "control"
        rooms.append(["champ", "champ", "control", opp3])
    elif "hco_bc" in avail:
        opp3 = "league" if "league" in avail else "hco_bc"
        rooms.append(["champ", "hco_bc", "hco_bc", opp3])

    if has_fabledan:
        rooms.append(["champ", "fabledan", "fabledan", "fabledan"])

    return rooms


def compute_snr_diagnostics(dataset: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute real-time M-world CRN signal-to-noise diagnostics."""
    n = len(dataset)
    if n == 0:
        return {
            "nonzero_q_pct": 0.0,
            "mean_bean_spread": 0.0,
            "cross_world_corr": 0.0,
            "top1_world_agree": 0.0,
            "top1_agree_with_mean": 0.0,
            "valid_corr_pairs": 0,
        }

    q_spreads: list[float] = []
    corr_vals: list[float] = []
    pair_agree_vals: list[float] = []
    mean_agree_vals: list[float] = []

    for d in dataset:
        qm = np.asarray(d["q_mean"], dtype=np.float64)
        spread = float(qm.max() - qm.min()) if qm.size > 0 else 0.0
        q_spreads.append(spread)

        qw = np.asarray(d["q_worlds"], dtype=np.float64) if "q_worlds" in d else qm[None, :]
        m_worlds = int(qw.shape[0])
        if m_worlds <= 1:
            if spread > 1e-6:
                pair_agree_vals.append(1.0)
                mean_agree_vals.append(1.0)
            continue

        # Pairwise cross-world Pearson correlation across candidates for this state
        for w1 in range(m_worlds):
            x = qw[w1]
            sx = float(x.std())
            if sx <= 1e-6:
                continue
            xc = x - float(x.mean())
            for w2 in range(w1 + 1, m_worlds):
                y = qw[w2]
                sy = float(y.std())
                if sy <= 1e-6:
                    continue
                yc = y - float(y.mean())
                r = float(np.dot(xc, yc) / (len(x) * sx * sy))
                if math.isfinite(r):
                    corr_vals.append(max(-1.0, min(1.0, r)))

        if spread > 1e-6:
            mean_top = int(np.argmax(qm))
            w_tops = [int(np.argmax(qw[w])) for w in range(m_worlds)]
            mean_agree_vals.append(sum(wt == mean_top for wt in w_tops) / float(m_worlds))
            n_pairs = 0
            n_same = 0
            for w1 in range(m_worlds):
                for w2 in range(w1 + 1, m_worlds):
                    n_pairs += 1
                    if w_tops[w1] == w_tops[w2]:
                        n_same += 1
            if n_pairs > 0:
                pair_agree_vals.append(n_same / float(n_pairs))

    nz_pct = sum(x > 1e-6 for x in q_spreads) / float(n) * 100.0
    m_first = int(np.asarray(dataset[0]["q_worlds"]).shape[0]) if "q_worlds" in dataset[0] else 1
    default_corr = 1.0 if m_first <= 1 else 0.0
    return {
        "nonzero_q_pct": round(nz_pct, 2),
        "mean_bean_spread": round(float(np.mean(q_spreads)) * 4.0, 3),
        "cross_world_corr": round(
            float(np.mean(corr_vals)) if corr_vals else default_corr, 4
        ),
        "top1_world_agree": round(
            float(np.mean(pair_agree_vals)) if pair_agree_vals else 0.0, 4
        ),
        "top1_agree_with_mean": round(
            float(np.mean(mean_agree_vals)) if mean_agree_vals else 0.0, 4
        ),
        "valid_corr_pairs": int(len(corr_vals)),
    }


def collect_multiworld_crn_dataset(
    champ_net: DanKSv5Net,
    ref_models: Mapping[str, nn.Module] | None = None,
    *,
    fable_model: BatchedTorchFableModel | None = None,
    target_states: int = 20000,
    num_worlds: int = 4,
    k_max: int = 6,
    n_parallel_games: int = 128,
    flush_branches: int = 1024,
    chunk_size: int = 256,
    seed: int = 920000,
    host_temp: float = 0.35,
    max_samples_per_game: int = 4,
    room_profile: str = "het_6",
    verify_conservation: bool = True,
    device: torch.device | str = "cuda",
    amp_dtype: str = "auto",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect ``target_states`` multi-world (`M=num_worlds`) CRN counterfactual states.

    For every sampled decision state `s`:
      - Captures Schema v3 `state_vec [606]`, `hist_mat [128, 42]`, `act_mat [N, 144]`,
        `old_logits [N]`, `cand_idxs [K]`, AND exact true hidden-hand belief targets
        `belief_dist [3, 16]`, `belief_mask [16]`, `belief_bombs [15]`.
      - Constructs `M` consistent hidden-hand worlds (`w = 0` exact true deal,
        `w = 1..M-1` via `table.clone()` + `redeal_hidden_hands(seat, world_seed)` with
        108-card conservation verification).
      - Runs all `M * K` branches to settlement via ``run_batched_policy_tables_v5`` and
        computes ``q_mean[c] = mean_w(reward_norm[w, c, seat])``.
    """
    m_worlds = int(num_worlds)
    if m_worlds < 1:
        raise ValueError(f"num_worlds must be >= 1, got {num_worlds}")
    if int(k_max) < 2:
        raise ValueError(f"k_max must be >= 2, got {k_max}")

    dev = torch.device(device)
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        dev, use_amp=(dev.type == "cuda"), requested_dtype=amp_dtype
    )
    cpp = native_bridge.require_native_module()
    FastTable = cpp.FastTable

    ref_dict = dict(ref_models or {})
    policy_models: dict[str, nn.Module] = {"champ": champ_net}
    policy_models.update(ref_dict)
    for m in policy_models.values():
        m.eval()

    div1_net = ref_dict.get("v46_champ") or ref_dict.get("v5_hco_winner") or ref_dict.get("control")
    div2_net: nn.Module | None = None
    for cand_k in ("v5_hco_winner", "v5_hco_avg", "control", "hco_bc", "league", "aggro"):
        cand_m = ref_dict.get(cand_k)
        if cand_m is not None and cand_m is not div1_net:
            div2_net = cand_m
            break

    rooms = build_v5_room_pool(
        list(ref_dict.keys()), fable_model is not None, room_profile=room_profile
    )
    rng = np.random.default_rng(int(seed))

    dataset: list[dict[str, Any]] = []
    pending_branches: list[Any] = []
    pending_branch_pols: list[list[str]] = []
    pending_jobs: list[dict[str, Any]] = []
    game_seed_cursor = int(seed)
    games_spawned = 0
    conservation_checks_passed = 0

    def spawn_game() -> dict[str, Any]:
        nonlocal game_seed_cursor, games_spawned
        gs = game_seed_cursor
        game_seed_cursor += 1
        games_spawned += 1
        t = FastTable(512)
        t.reset_seeded(gs, gs % 13, gs % 4, 0)
        lvl_idx = int(t.level_idx)
        h54 = t.hands_54()
        strengths = [opening_strength_from_h54(h54[s], lvl_idx) for s in range(4)]
        pols = list(rooms[(games_spawned - 1) % len(rooms)])
        return {
            "table": t,
            "strengths": strengths,
            "pols": pols,
            "sampled_count": 0,
            "max_samples": int(max_samples_per_game),
        }

    def flush_pending() -> None:
        if not pending_branches:
            return
        run_batched_policy_tables_v5(
            pending_branches,
            pending_branch_pols,
            policy_models,
            fable_model=fable_model,
            device=dev,
            amp_dtype=amp_dtype,
            chunk_size=chunk_size,
        )
        cursor = 0
        for job in pending_jobs:
            kc = len(job["cand_idxs"])
            mw = int(job["num_worlds"])
            seat = int(job["seat"])
            q_worlds = np.empty((mw, kc), dtype=np.float32)
            for w in range(mw):
                for j in range(kc):
                    q_worlds[w, j] = float(
                        pending_branches[cursor + w * kc + j].reward_norm[seat]
                    )
            cursor += mw * kc
            job["q_worlds"] = q_worlds
            job["q_mean"] = q_worlds.mean(axis=0).astype(np.float32, copy=False)
            dataset.append(job)
        pending_branches.clear()
        pending_branch_pols.clear()
        pending_jobs.clear()

    games = [spawn_game() for _ in range(int(n_parallel_games))]
    t0 = time.perf_counter()
    last_log_n = 0
    log_interval = max(250, int(target_states) // 8)

    while len(dataset) + len(pending_jobs) < int(target_states):
        active: list[dict[str, Any]] = []
        for idx, g in enumerate(games):
            t = g["table"]
            if t.done:
                games[idx] = spawn_game()
                g = games[idx]
                t = g["table"]
            while (not t.done) and t.num_legal_actions == 1:
                t.step(0)
            if t.done:
                games[idx] = spawn_game()
                g = games[idx]
                t = g["table"]
                while (not t.done) and t.num_legal_actions == 1:
                    t.step(0)
            if not t.done:
                active.append(g)

        champ_games: list[dict[str, Any]] = []
        fable_games: list[dict[str, Any]] = []
        other_by_pol: dict[str, list[dict[str, Any]]] = {}

        for g in active:
            pk = g["pols"][int(g["table"].current_seat)]
            if pk == "champ":
                champ_games.append(g)
            elif pk == "fabledan":
                fable_games.append(g)
            else:
                other_by_pol.setdefault(pk, []).append(g)

        host_chunk = max(1, int(chunk_size))

        # 1. Step non-champ policy seats (v4.6-r2 iter03 zero-copy, v5_hco_winner, etc.)
        for pk, glist in other_by_pol.items():
            for c0 in range(0, len(glist), host_chunk):
                sub = glist[c0 : c0 + host_chunk]
                tbls = [g["table"] for g in sub]
                _, _, _, offs, lg_all = _encode_and_score_v5(
                    tbls, policy_models[pk], dev, amp_enabled, compute_dtype
                )
                for bi, g in enumerate(sub):
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    ch = _sample_host_action(lg_all[a0:a1], host_temp, rng)
                    g["table"].step(ch)

        # 2. Step FableDan host seats
        if fable_games:
            if fable_model is None:
                raise RuntimeError("FableDan room scheduled but fable_model is None")
            fable_chunk = max(1, min(host_chunk, 128))
            for c0 in range(0, len(fable_games), fable_chunk):
                sub = fable_games[c0 : c0 + fable_chunk]
                bsz = len(sub)
                raw_toks: list[np.ndarray] = []
                slens = np.empty(bsz, dtype=np.int64)
                feats_l: list[np.ndarray] = []
                u2c_l: list[np.ndarray] = []
                offs = np.empty(bsz + 1, dtype=np.int64)
                offs[0] = 0
                for bi, g in enumerate(sub):
                    t = g["table"]
                    toks, slen, ufeats, u2c, _c2u, _sk = cpp.encode_fabledan_table(
                        t, int(t.current_seat)
                    )
                    raw_toks.append(toks)
                    slens[bi] = int(slen)
                    feats_l.append(ufeats)
                    u2c_l.append(u2c)
                    offs[bi + 1] = offs[bi] + int(ufeats.shape[0])
                t_max = max(1, int(slens.max()))
                tok_mat = np.empty((bsz, t_max), dtype=np.int64)
                for bi, toks in enumerate(raw_toks):
                    tok_mat[bi, :] = toks[:t_max]
                with torch.inference_mode():
                    flat_q = fable_model.forward_q_values(
                        torch.from_numpy(tok_mat).to(dev),
                        torch.from_numpy(slens).to(dev),
                        torch.from_numpy(np.concatenate(feats_l, axis=0)).to(dev),
                        torch.from_numpy(offs).to(dev),
                        amp_dtype=compute_dtype,
                    )
                q_np = flat_q.float().cpu().numpy()
                for bi, g in enumerate(sub):
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    u_idx = int(np.argmax(q_np[a0:a1]))
                    g["table"].step(int(u2c_l[bi][u_idx]))

        # 3. Score champion host seats, sample M-world determinized CRN jobs
        if champ_games:
            for c0 in range(0, len(champ_games), host_chunk):
                sub = champ_games[c0 : c0 + host_chunk]
                tbls = [g["table"] for g in sub]
                sv, hm, am, offs, lg_m_all = _encode_and_score_v5(
                    tbls, champ_net, dev, amp_enabled, compute_dtype
                )
                lg_d1_all = (
                    _score_v5_from_encoded(
                        sv, hm, am, offs, div1_net, dev, amp_enabled, compute_dtype
                    )
                    if div1_net is not None
                    else None
                )
                lg_d2_all = (
                    _score_v5_from_encoded(
                        sv, hm, am, offs, div2_net, dev, amp_enabled, compute_dtype
                    )
                    if div2_net is not None
                    else None
                )

                for bi, g in enumerate(sub):
                    t = g["table"]
                    seat = int(t.current_seat)
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    lg_m = lg_m_all[a0:a1]
                    lg_d1 = lg_d1_all[a0:a1] if lg_d1_all is not None else None
                    lg_d2 = lg_d2_all[a0:a1] if lg_d2_all is not None else None
                    am_i = am[a0:a1]

                    can_sample = (seat == 0) or (seat == 2 and g["pols"][2] == "champ")
                    if (
                        can_sample
                        and len(dataset) + len(pending_jobs) < int(target_states)
                        and g["sampled_count"] < g["max_samples"]
                    ):
                        pr = np.exp(lg_m - lg_m.max())
                        pr /= pr.sum()
                        top1_p = float(pr.max())
                        if top1_p < 0.97:
                            pub = t.public_counts
                            my_rem = int(pub[seat])
                            partner_rem = int(pub[(seat + 2) % 4])
                            min_opp_rem = min(
                                int(pub[(seat + 1) % 4]), int(pub[(seat + 3) % 4])
                            )
                            open_str = float(g["strengths"][seat])
                            is_fl = bool(t.is_free_lead)
                            kinds = np.argmax(
                                am_i[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11],
                                axis=1,
                            )
                            has_bomb = bool(
                                np.any(
                                    (kinds == KIND_BOMB_IDX)
                                    | (kinds == KIND_STRAIGHT_FLUSH_IDX)
                                    | (kinds == KIND_FOUR_KINGS_IDX)
                                )
                            )
                            has_long = bool(
                                np.any(
                                    (kinds == KIND_STRAIGHT_IDX)
                                    | (kinds == KIND_TRIPLE_PLUS_IDX)
                                    | (kinds == KIND_STRAIGHT_PAIR_IDX)
                                    | (kinds == KIND_STRAIGHT_TRIPLE_IDX)
                                )
                            )
                            is_hl = (
                                (open_str < 5.0)
                                or (has_bomb and my_rem >= 10)
                                or (is_fl and has_long)
                                or (partner_rem <= 6)
                                or (min_opp_rem <= 6)
                                or (top1_p < 0.72)
                            )
                            sample_prob = 0.24 if is_hl else 0.10
                            if rng.random() < sample_prob:
                                cands = select_clean_candidates_v5(
                                    lg_m,
                                    am_i,
                                    is_fl,
                                    state_vec=sv[bi],
                                    lg_div1=lg_d1,
                                    lg_div2=lg_d2,
                                    k_max=int(k_max),
                                )
                                if len(cands) >= 2:
                                    g["sampled_count"] += 1

                                    # Record exact TRUE hidden-hand belief targets BEFORE redeal
                                    b_dist = np.empty((BELIEF_SEATS, BELIEF_CATS), dtype=np.float32)
                                    b_mask = np.empty((BELIEF_CATS,), dtype=np.float32)
                                    b_bombs = np.empty((BELIEF_BOMB_DIM,), dtype=np.float32)
                                    t.encode_belief_into(seat, b_dist, b_mask, b_bombs)

                                    orig_my_hand = (
                                        t.hands_54()[seat].copy() if verify_conservation else None
                                    )
                                    orig_pub = tuple(t.public_counts) if verify_conservation else None

                                    # Construct M consistent hidden-hand worlds (w=0 true deal, w=1..M-1 redealt)
                                    for w in range(m_worlds):
                                        world_t = t.clone()
                                        if w > 0:
                                            w_seed = int(rng.integers(1, (1 << 63) - 1))
                                            world_t.redeal_hidden_hands(seat, w_seed)
                                            if verify_conservation:
                                                if not verify_table_108_conservation(world_t):
                                                    raise RuntimeError(
                                                        f"108-card conservation violated after redeal_hidden_hands(seat={seat}, seed={w_seed})"
                                                    )
                                                assert orig_my_hand is not None and orig_pub is not None
                                                if not bool(
                                                    np.array_equal(world_t.hands_54()[seat], orig_my_hand)
                                                ):
                                                    raise RuntimeError(
                                                        "redeal_hidden_hands mutated acting seat's private hand!"
                                                    )
                                                if tuple(world_t.public_counts) != orig_pub:
                                                    raise RuntimeError(
                                                        "redeal_hidden_hands mutated hidden seat card counts!"
                                                    )
                                                conservation_checks_passed += 1

                                        for ci in cands:
                                            bt = world_t.clone()
                                            bt.step(int(ci))
                                            pending_branches.append(bt)
                                            pending_branch_pols.append(g["pols"])

                                    pending_jobs.append(
                                        {
                                            "state_vec": sv[bi].astype(np.float16),
                                            "hist_mat": hm[bi].astype(np.float16),
                                            "act_mat": am_i.astype(np.float16),
                                            "old_logits": lg_m.astype(np.float32),
                                            "cand_idxs": np.asarray(cands, dtype=np.int64),
                                            "belief_dist": b_dist,
                                            "belief_mask": b_mask,
                                            "belief_bombs": b_bombs,
                                            "seat": seat,
                                            "open_str": open_str,
                                            "is_hl": bool(is_hl),
                                            "num_worlds": m_worlds,
                                        }
                                    )

                    ch = _sample_host_action(lg_m, host_temp, rng)
                    t.step(ch)

        if len(pending_branches) >= int(flush_branches):
            flush_pending()
            if len(dataset) - last_log_n >= log_interval:
                last_log_n = len(dataset)
                snr = compute_snr_diagnostics(dataset)
                wk = sum(d["open_str"] < 5.0 for d in dataset) / max(1, len(dataset)) * 100.0
                dt = time.perf_counter() - t0
                print(
                    f"  [Collect M={m_worlds} {len(dataset):6d}/{target_states} | {dt:6.1f}s | "
                    f"{len(dataset)/max(dt,1e-6):5.1f} st/s] games={games_spawned} "
                    f"rooms={len(rooms)} nz_Q={snr['nonzero_q_pct']:.1f}% "
                    f"spread={snr['mean_bean_spread']:.2f}b corr={snr['cross_world_corr']:+.3f} "
                    f"agree={snr['top1_world_agree']*100:.1f}% weak(<5)={wk:.0f}%",
                    flush=True,
                )

    flush_pending()
    dt = time.perf_counter() - t0
    snr_final = compute_snr_diagnostics(dataset)
    summary = {
        "n_states": len(dataset),
        "num_worlds": m_worlds,
        "k_max": int(k_max),
        "games_spawned": games_spawned,
        "num_rooms": len(rooms),
        "rooms": rooms,
        "elapsed_s": round(dt, 1),
        "states_per_sec": round(len(dataset) / max(dt, 1e-6), 2),
        "conservation_checks_passed": int(conservation_checks_passed),
        "weak_hand_pct": round(
            sum(d["open_str"] < 5.0 for d in dataset) / max(1, len(dataset)) * 100.0, 1
        ),
        **snr_final,
    }
    print(f"  >> M={m_worlds} Collection complete: {summary}", flush=True)
    return dataset, summary


def _partition_microbatches(
    macro_chunk: Sequence[Mapping[str, Any]],
    *,
    micro_batch_size: int,
    max_micro_tokens: int,
) -> list[list[Mapping[str, Any]]]:
    micros: list[list[Mapping[str, Any]]] = []
    cur: list[Mapping[str, Any]] = []
    cur_toks = 0
    max_b = max(1, int(micro_batch_size))
    max_t = max(1, int(max_micro_tokens))
    for item in macro_chunk:
        na = int(item["act_mat"].shape[0])
        if cur and (len(cur) >= max_b or cur_toks + na > max_t):
            micros.append(cur)
            cur = []
            cur_toks = 0
        cur.append(item)
        cur_toks += na
    if cur:
        micros.append(cur)
    return micros


def train_unbiased_cf_pi_step(
    prev_champ: DanKSv5Net,
    orig_anchor: DanKSv5Net,
    dataset: Sequence[Mapping[str, Any]],
    *,
    tau: float = 0.25,
    loss_mode: str = "ce",
    kl_beta: float = 0.06,
    anchor_kl_beta: float = 0.02,
    anc_weight: float = 0.40,
    belief_coef: float = 0.25,
    lr: float = 3.0e-5,
    epochs: int = 1,
    batch_size: int = 64,
    grad_accum: int = 4,
    micro_batch_size: int | None = None,
    max_micro_tokens: int = 8192,
    grad_clip: float = 1.0,
    seed: int = 20261211,
    device: torch.device | str = "cuda",
    amp_dtype: str = "auto",
) -> tuple[DanKSv5Net, dict[str, Any]]:
    """Run Arm B Unbiased Policy-Baseline Closed-Form Mirror Descent (`epochs = 1` default)
    with R-NaD moving outer anchor, frozen original anchor, micro-batching / `grad_accum`,
    and continuous `BeliefHeadV5` training.

    Strictly guarantees:
      - `p_old_cand = softmax(z_old[C])`
      - `v_base = sum(p_old_cand * q_mean)`
      - `adv = q_mean - v_base`  (strictly linear -> zero Winner's Curse)
      - `p_target = softmax(z_old[C] + adv / tau)` -> cross-entropy on candidates
      - When `belief_coef == 0.0`, `BeliefHeadV5` receives ZERO gradient (proving `.detach()`
        isolation) and its weights remain bit-identical.
      - Never mutates `prev_champ` or `orig_anchor`.
    """
    tau_f = float(tau)
    if not (math.isfinite(tau_f) and tau_f > 0.0):
        raise ValueError(f"tau must be finite and > 0, got {tau!r}")
    mode_s = str(loss_mode).strip().lower()
    if mode_s not in ("ce", "mse"):
        raise ValueError(f"loss_mode must be 'ce' or 'mse', got {loss_mode!r}")
    eta_f = 1.0 / tau_f
    belief_coef_f = float(belief_coef)
    if not (math.isfinite(belief_coef_f) and belief_coef_f >= 0.0):
        raise ValueError(f"belief_coef must be finite and >= 0, got {belief_coef!r}")
    if int(epochs) < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")
    n = len(dataset)
    if n == 0:
        raise ValueError("Cannot run train_unbiased_cf_pi_step on an empty dataset")

    dev = torch.device(device)
    amp_enabled, compute_dtype, needs_scaler = resolve_amp_config(
        dev, use_amp=(dev.type == "cuda"), requested_dtype=amp_dtype
    )

    net = _clone_v5_model(prev_champ, dev)
    net.train()
    orig_anchor.eval()
    same_as_anchor = prev_champ is orig_anchor

    actor_params = net.actor_backbone_parameters()
    belief_params = net.belief_parameters()
    train_belief = belief_coef_f > 0.0 and len(belief_params) > 0
    optim_params = actor_params + (belief_params if train_belief else [])

    opt = torch.optim.AdamW(optim_params, lr=float(lr), weight_decay=1e-4)
    scaler = torch.amp.GradScaler(device=dev.type, init_scale=1024.0, enabled=needs_scaler)
    rng = np.random.default_rng(int(seed))

    eff_batch = max(1, int(batch_size))
    eff_micro = (
        max(1, int(micro_batch_size))
        if micro_batch_size is not None
        else max(1, math.ceil(eff_batch / max(1, int(grad_accum))))
    )

    t0 = time.perf_counter()
    skipped_nonfinite = 0
    last_stats: dict[str, Any] = {}

    for ep in range(int(epochs)):
        order = rng.permutation(n)
        sum_ce = sum_md_kl = sum_anc = sum_kl_r = sum_kl_f = sum_akl = 0.0
        sum_b_loss = sum_b_kl = sum_b_bce = 0.0
        sum_actor_gn = sum_belief_gn = 0.0
        max_belief_gn = 0.0
        n_opt_steps = 0
        n_micro_steps = 0

        for start in range(0, n, eff_batch):
            macro_chunk = [dataset[int(i)] for i in order[start : start + eff_batch]]
            macro_n = len(macro_chunk)
            micros = _partition_microbatches(
                macro_chunk,
                micro_batch_size=eff_micro,
                max_micro_tokens=int(max_micro_tokens),
            )

            opt.zero_grad(set_to_none=True)
            macro_ok = True
            m_ce = m_md_kl = m_anc = m_kl_r = m_kl_f = m_akl = 0.0
            m_b_loss = m_b_kl = m_b_bce = 0.0

            for chunk in micros:
                bsz = len(chunk)
                w_frac = float(bsz) / float(macro_n)

                s_b = torch.from_numpy(
                    np.stack([c["state_vec"].astype(np.float32) for c in chunk])
                ).to(dev)
                h_b = torch.from_numpy(
                    np.stack([c["hist_mat"].astype(np.float32) for c in chunk])
                ).to(dev)
                a_b = torch.from_numpy(
                    np.concatenate([c["act_mat"].astype(np.float32) for c in chunk], axis=0)
                ).to(dev)
                offs_np = np.zeros(bsz + 1, dtype=np.int64)
                for bi, c in enumerate(chunk):
                    offs_np[bi + 1] = offs_np[bi] + int(c["act_mat"].shape[0])
                offs_t = torch.from_numpy(offs_np).to(dev)

                # Light frozen original anchor forward (when moving outer anchor != orig_anchor)
                anchor_flat_z: torch.Tensor | None = None
                if (not same_as_anchor) and float(anchor_kl_beta) > 0.0:
                    with torch.no_grad(), torch.amp.autocast(
                        device_type=dev.type, dtype=compute_dtype, enabled=amp_enabled
                    ):
                        a_out = orig_anchor.forward_public(
                            s_b, h_b, a_b, offs_t, return_belief=False, detach_v_pub=True
                        )
                    anchor_flat_z = a_out.flat_logits.float().detach()

                with torch.amp.autocast(
                    device_type=dev.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    out = net.forward_public(
                        s_b,
                        h_b,
                        a_b,
                        offs_t,
                        return_belief=train_belief,
                        detach_v_pub=True,
                    )
                flat_z = out.flat_logits.float()

                ce_losses: list[torch.Tensor] = []
                md_kl_vals: list[float] = []
                anc_losses: list[torch.Tensor] = []
                kl_rev_list: list[torch.Tensor] = []
                kl_fwd_list: list[torch.Tensor] = []
                akl_list: list[torch.Tensor] = []

                for bi, c in enumerate(chunk):
                    a0, a1 = int(offs_np[bi]), int(offs_np[bi + 1])
                    z_cur = flat_z[a0:a1]
                    z_old = torch.from_numpy(
                        np.asarray(c["old_logits"], dtype=np.float32)
                    ).to(dev)
                    c_idx = torch.from_numpy(
                        np.asarray(c["cand_idxs"], dtype=np.int64)
                    ).to(dev)
                    q_arr = c["q_mean"] if "q_mean" in c else c["q_vals"]
                    q_t = torch.from_numpy(np.asarray(q_arr, dtype=np.float32)).to(dev)

                    z_cand = z_cur[c_idx]
                    z_old_cand = z_old[c_idx]

                    # STRICTLY UNBIASED POLICY-WEIGHTED BASELINE + MIRROR DESCENT
                    p_old_cand = F.softmax(z_old_cand, dim=0)
                    v_base = torch.sum(p_old_cand * q_t)
                    adv = q_t - v_base  # sum(p_old_cand * adv) == 0 identically
                    target_logits = z_old_cand + eta_f * adv
                    log_p_target = F.log_softmax(target_logits, dim=0)
                    p_target = log_p_target.exp().detach()
                    log_p_cur_cand = F.log_softmax(z_cand, dim=0)
                    if mode_s == "mse":
                        # Exact linear-in-Q Bayesian MSE (v4.6-r2 formula): zero Jensen bias even at M=1
                        ce_i = F.mse_loss(z_cand, target_logits.detach())
                    else:
                        ce_i = -torch.sum(p_target * log_p_cur_cand)
                    ce_losses.append(ce_i)
                    md_kl_vals.append(
                        float(torch.sum(p_target * (log_p_target.detach() - log_p_cur_cand.detach())).item())
                    )

                    # Non-candidate logit MSE anchor
                    if a1 - a0 > len(c_idx):
                        mask = torch.ones(a1 - a0, dtype=torch.bool, device=dev)
                        mask[c_idx] = False
                        anc_losses.append(F.mse_loss(z_cur[mask], z_old[mask]))

                    # R-NaD moving outer anchor (prev_champ) bidirectional KL over all N actions
                    log_p_cur = F.log_softmax(z_cur, dim=0)
                    p_cur = log_p_cur.exp()
                    log_p_old = F.log_softmax(z_old, dim=0)
                    p_old = log_p_old.exp()
                    kl_rev_list.append(torch.sum(p_cur * (log_p_cur - log_p_old)))
                    kl_fwd_list.append(torch.sum(p_old * (log_p_old - log_p_cur)))

                    # Light frozen original anchor bidirectional KL
                    if anchor_flat_z is not None:
                        z_anc = anchor_flat_z[a0:a1]
                        log_p_anc = F.log_softmax(z_anc, dim=0)
                        p_anc = log_p_anc.exp()
                        akl_r = torch.sum(p_cur * (log_p_cur - log_p_anc))
                        akl_f = torch.sum(p_anc * (log_p_anc - log_p_cur))
                        akl_list.append(akl_r + 0.5 * akl_f)

                loss_ce = torch.stack(ce_losses).mean()
                loss_anc = (
                    torch.stack(anc_losses).mean()
                    if anc_losses
                    else torch.tensor(0.0, device=dev)
                )
                loss_kl_r = torch.stack(kl_rev_list).mean()
                loss_kl_f = torch.stack(kl_fwd_list).mean()
                loss_akl = (
                    torch.stack(akl_list).mean()
                    if akl_list
                    else torch.tensor(0.0, device=dev)
                )

                loss = (
                    loss_ce
                    + float(anc_weight) * loss_anc
                    + float(kl_beta) * (loss_kl_r + 0.5 * loss_kl_f)
                    + float(anchor_kl_beta) * loss_akl
                )

                b_loss_val = 0.0
                b_kl_val = 0.0
                b_bce_val = 0.0
                if train_belief:
                    assert out.belief_dist_logits is not None and out.belief_bomb_logits is not None
                    bd_t = torch.from_numpy(
                        np.stack([np.asarray(c["belief_dist"], dtype=np.float32) for c in chunk])
                    ).to(dev)
                    bm_t = torch.from_numpy(
                        np.stack([np.asarray(c["belief_mask"], dtype=np.float32) for c in chunk])
                    ).to(dev)
                    bb_t = torch.from_numpy(
                        np.stack([np.asarray(c["belief_bombs"], dtype=np.float32) for c in chunk])
                    ).to(dev)
                    b_loss, b_metrics = compute_belief_loss(
                        out.belief_dist_logits,
                        out.belief_bomb_logits,
                        bd_t,
                        bm_t,
                        bb_t,
                    )
                    loss = loss + belief_coef_f * b_loss
                    b_loss_val = float(b_loss.detach().item())
                    b_kl_val = float(b_metrics["kl_loss"].item())
                    b_bce_val = float(b_metrics["bce_loss"].item())

                if not bool(torch.isfinite(loss).item()):
                    macro_ok = False
                    skipped_nonfinite += 1
                    opt.zero_grad(set_to_none=True)
                    break

                scaled_loss = loss * w_frac
                if needs_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                m_ce += float(loss_ce.detach().item()) * w_frac
                m_md_kl += float(np.mean(md_kl_vals)) * w_frac
                m_anc += float(loss_anc.detach().item()) * w_frac
                m_kl_r += float(loss_kl_r.detach().item()) * w_frac
                m_kl_f += float(loss_kl_f.detach().item()) * w_frac
                m_akl += float(loss_akl.detach().item()) * w_frac
                m_b_loss += b_loss_val * w_frac
                m_b_kl += b_kl_val * w_frac
                m_b_bce += b_bce_val * w_frac
                n_micro_steps += 1

            if not macro_ok:
                continue

            if needs_scaler:
                scaler.unscale_(opt)

            # Inspect exact BeliefHead gradient norm BEFORE optimizer step (proves .detach() when belief_coef==0)
            b_sq = 0.0
            for p in belief_params:
                if p.grad is not None:
                    b_sq += float(p.grad.detach().float().pow(2).sum().item())
            b_gn = math.sqrt(b_sq)
            if b_gn > max_belief_gn:
                max_belief_gn = b_gn

            a_sq = 0.0
            for p in actor_params:
                if p.grad is not None:
                    a_sq += float(p.grad.detach().float().pow(2).sum().item())
            a_gn = math.sqrt(a_sq)

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(optim_params, float(grad_clip)).item()
            )
            if not math.isfinite(grad_norm):
                skipped_nonfinite += 1
                if needs_scaler:
                    scaler.update()
                opt.zero_grad(set_to_none=True)
                continue

            if needs_scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            opt.zero_grad(set_to_none=True)

            sum_ce += m_ce
            sum_md_kl += m_md_kl
            sum_anc += m_anc
            sum_kl_r += m_kl_r
            sum_kl_f += m_kl_f
            sum_akl += m_akl
            sum_b_loss += m_b_loss
            sum_b_kl += m_b_kl
            sum_b_bce += m_b_bce
            sum_actor_gn += a_gn
            sum_belief_gn += b_gn
            n_opt_steps += 1

        denom = max(1, n_opt_steps)
        last_stats = {
            "epoch": ep + 1,
            "epochs_total": int(epochs),
            "opt_steps": int(n_opt_steps),
            "micro_steps": int(n_micro_steps),
            "tau": round(tau_f, 5),
            "eta": round(eta_f, 4),
            "loss_mode": mode_s,
            "belief_coef": round(belief_coef_f, 4),
            "md_ce": round(sum_ce / denom, 5),
            "md_kl": round(sum_md_kl / denom, 5),
            "anc_mse": round(sum_anc / denom, 5),
            "kl_rev": round(sum_kl_r / denom, 5),
            "kl_fwd": round(sum_kl_f / denom, 5),
            "anchor_kl": round(sum_akl / denom, 5),
            "belief_loss": round(sum_b_loss / denom, 5),
            "belief_kl": round(sum_b_kl / denom, 5),
            "belief_bce": round(sum_b_bce / denom, 5),
            "actor_grad_norm": round(sum_actor_gn / denom, 5),
            "belief_grad_norm": round(sum_belief_gn / denom, 6),
            "max_belief_grad_norm": round(max_belief_gn, 6),
            "skipped_nonfinite": int(skipped_nonfinite),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(f"    [Arm-B MD ep {ep+1}/{epochs}] {last_stats}", flush=True)

    net.eval()
    for pname, param in net.named_parameters():
        if not bool(torch.isfinite(param).all().item()):
            raise RuntimeError(f"Non-finite parameter detected after Arm-B update: {pname}")
    return net, last_stats


def _load_optional_policy(
    path_str: str | None, device: torch.device, label: str
) -> nn.Module | None:
    """Load an optional v5 deploy checkpoint OR v4.6 deploy checkpoint (auto zero-copy adapter)."""
    if not path_str or not str(path_str).strip():
        return None
    p = Path(path_str).expanduser()
    if not p.is_file():
        print(f"  [Optional ref '{label}'] not found at {p} -> skipped.", flush=True)
        return None
    header = torch.load(p, map_location="cpu", weights_only=True)
    fmt = header.get("checkpoint_format")
    del header
    if fmt == DEPLOY_CHECKPOINT_FORMAT:
        net, _ = load_deploy_checkpoint(p, map_location=device)
        net.eval()
        print(f"  [Ref '{label}'] loaded native v5 deploy from {p}", flush=True)
        return net
    adapter, _ = load_v46_adapter(p, map_location=device)
    adapter.eval()
    print(f"  [Ref '{label}'] loaded zero-copy v4.6 adapter from {p}", flush=True)
    return adapter


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "DanKS v5.0 Stage 2B: M=4 Multi-World Unbiased Counterfactual Policy Improvement "
            "+ 7-Gate Anti-Regression Pareto Acceptance & Model Soup"
        )
    )
    p.add_argument(
        "--base-ckpt",
        type=str,
        default="",
        help="Starting v5.0 deploy .pt checkpoint (also evaluator baseline; required unless --smoke auto-init)",
    )
    p.add_argument(
        "--anchor-ckpt",
        type=str,
        default="",
        help="Optional separate frozen KL anchor v5.0 deploy .pt (e.g. clean v5_hco_winner; defaults to --base-ckpt)",
    )
    p.add_argument("--work-dir", type=str, required=True, help="Local SSD working directory")
    p.add_argument("--drive-dir", type=str, default="", help="Optional Google Drive mirror directory")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast end-to-end smoke preset (compact states/eval counts; respects explicit CLI overrides)",
    )

    # Heterogeneous reference pool checkpoints (zero NewRet, zero-copy v4.6 supported)
    p.add_argument(
        "--v46-champ-ckpt",
        type=str,
        default="",
        help="Optional v4.6-r2 iter03 deploy .pt (loaded zero-copy via V46ZeroCopyPolicyAdapter)",
    )
    p.add_argument(
        "--v5-hco-winner-ckpt",
        type=str,
        default="",
        help="Optional v5.0 Phase 2 HCO-winner deploy .pt",
    )
    p.add_argument(
        "--v5-hco-avg-ckpt",
        type=str,
        default="",
        help="Optional v5.0 Phase 2 HCO-avg deploy .pt",
    )
    p.add_argument("--control-ckpt", type=str, default="", help="Optional control style deploy .pt")
    p.add_argument("--aggro-ckpt", type=str, default="", help="Optional aggro style deploy .pt")
    p.add_argument("--league-ckpt", type=str, default="", help="Optional league style deploy .pt")
    p.add_argument("--fabledan-weights", type=str, default="", help="Optional fabledan_weights.npz")
    p.add_argument(
        "--disable-fabledan", action="store_true", help="Disable FableDan even if weights path given"
    )

    # Static evaluation fixtures
    p.add_argument("--canary-path", type=str, default="", help="Optional path to canary_9_cases.json")
    p.add_argument("--blind-path", type=str, default="", help="Path to room_blind_test_47.jsonl")
    p.add_argument("--manifest-path", type=str, default="", help="Path to data_manifest.json")
    p.add_argument(
        "--max-blind-games",
        type=int,
        default=0,
        help="Optional cap on Blind-47 games evaluated (0 = all 47 games)",
    )

    # Multi-World Determinized CRN collection schedule (M=4 default)
    p.add_argument("--num-iters", type=int, default=4, help="Policy improvement iterations (default: 4)")
    p.add_argument(
        "--states-per-iter", type=int, default=20000, help="Fresh M-world CRN states per iter"
    )
    p.add_argument(
        "--num-worlds", type=int, default=4, help="Determinized CRN hidden-hand worlds M (default: 4)"
    )
    p.add_argument("--k-cands", type=int, default=6, help="Clean counterfactual candidates per state (K<=6)")
    p.add_argument("--parallel-games", type=int, default=128, help="Concurrent host games")
    p.add_argument("--flush-branches", type=int, default=1024, help="Branch rollout flush batch size")
    p.add_argument("--chunk-size", type=int, default=256, help="GPU inference chunk size")
    p.add_argument("--host-temp", type=float, default=0.35, help="Host trajectory sampling temperature")
    p.add_argument("--max-samples-per-game", type=int, default=4, help="Max sampled states per deal")
    p.add_argument(
        "--room-profile",
        type=str,
        default="het_6",
        choices=("het_6", "balanced_2v2"),
        help="Collection room mix: 'het_6' (default) or 'balanced_2v2' (50% strong 2v2 incl. 33% 2v2 vs v4.6)",
    )

    # Arm B Unbiased Closed-Form Mirror Descent + Continuous BeliefHead hyperparameters
    p.add_argument(
        "--tau",
        type=float,
        default=0.25,
        help="Mirror Descent temperature tau (eta = 1/tau = 4.0 step size)",
    )
    p.add_argument(
        "--loss-mode",
        type=str,
        default="ce",
        choices=("ce", "mse"),
        help="Candidate policy loss: 'mse' (exact linear-in-Q Bayesian Mirror Descent, zero Jensen bias) or 'ce'",
    )
    p.add_argument("--max-tau", type=float, default=1.0, help="Maximum tau after rejection backoff")
    p.add_argument(
        "--tau-backoff",
        type=float,
        default=0.65,
        help="Multiplicative eta backoff factor on reject (tau /= tau_backoff; e.g. 0.85 for gentle anneal)",
    )
    p.add_argument("--kl-beta", type=float, default=0.06, help="R-NaD moving outer anchor KL beta")
    p.add_argument("--anchor-kl-beta", type=float, default=0.02, help="Frozen orig_anchor KL beta")
    p.add_argument("--anc-weight", type=float, default=0.40, help="Non-candidate logit MSE anchor weight")
    p.add_argument(
        "--belief-coef",
        type=float,
        default=0.25,
        help="Continuous BeliefHeadV5 loss weight (default: 0.25)",
    )
    p.add_argument("--lr", type=float, default=3.0e-5, help="AdamW learning rate")
    p.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Strict online passes per iter (default: 1)",
    )
    p.add_argument("--batch-size", type=int, default=64, help="Effective logical batch size")
    p.add_argument(
        "--grad-accum",
        type=int,
        default=4,
        help="Gradient accumulation micro-batches per step (4 fits 4 GB 3050 Ti; 1 for L4 22 GB)",
    )
    p.add_argument(
        "--max-micro-tokens",
        type=int,
        default=8192,
        help="Max CSR action tokens per micro-batch",
    )
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradient L2 clip norm")

    # Upgraded 7-Gate Anti-Regression Pareto Acceptance settings
    p.add_argument("--eval-h2h-pairs", type=int, default=500, help="G1 mirrored H2H pairs vs prev_champ")
    p.add_argument("--eval-v46-pairs", type=int, default=250, help="G2 mirrored H2H pairs vs v4.6-r2 iter03")
    p.add_argument("--eval-het-per-arch", type=int, default=250, help="G1/G3 CRN deals per het archetype")
    p.add_argument("--eval-fable-pairs", type=int, default=250, help="G4 mirrored 2v2 pairs vs FableDan")
    p.add_argument("--min-h2h-bean-ev", type=float, default=0.03, help="G1 Channel A min H2H BeanEV")
    p.add_argument("--min-h2h-p", type=float, default=0.85, help="G1 Channel A min P(H2H > 0)")
    p.add_argument("--min-h2h-nonreg", type=float, default=-0.02, help="G1 Channel B H2H non-reg floor")
    p.add_argument("--min-het-promote-ev", type=float, default=0.05, help="G1 Channel B min Het delta EV")
    p.add_argument("--min-het-promote-p", type=float, default=0.90, help="G1 Channel B min P(Het > 0)")
    p.add_argument(
        "--min-dual-h2h-ev",
        type=float,
        default=None,
        help="Optional G1 Channel C min H2H BeanEV when BOTH H2H and Het improve simultaneously",
    )
    p.add_argument(
        "--min-dual-het-ev",
        type=float,
        default=None,
        help="Optional G1 Channel C min Het delta EV when BOTH H2H and Het improve simultaneously",
    )
    p.add_argument("--min-dual-h2h-p", type=float, default=0.70, help="G1 Channel C min P(H2H > 0)")
    p.add_argument("--min-dual-het-p", type=float, default=0.70, help="G1 Channel C min P(Het > 0)")
    p.add_argument("--min-fable-wr", type=float, default=0.72, help="G4 min FableDan 2v2 WR floor")
    p.add_argument("--max-nll-drift", type=float, default=0.08, help="G5 max Blind-47 NLL drift vs anchor")
    p.add_argument("--max-gt64-nll-drift", type=float, default=0.10, help="G5 max >64-step NLL drift")
    p.add_argument(
        "--max-abs-early-bomb-pct",
        type=float,
        default=0.0,
        help="Optional absolute ceiling on in-game early-bomb rate pct (0 = disabled)",
    )
    p.add_argument(
        "--max-consecutive-rejects",
        type=int,
        default=2,
        help="Auto-stop cleanly after N consecutive rejected iters (default: 2)",
    )

    # Runtime & reproducibility
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'")
    p.add_argument("--amp-dtype", type=str, default="auto", help="'auto', 'bf16', 'fp16', or 'fp32'")
    p.add_argument("--seed", type=int, default=20261211, help="Base deterministic seed")
    p.add_argument("--resume", action="store_true", help="Resume cleanly from work-dir or drive-dir")
    return p


def _apply_smoke_presets(args: argparse.Namespace, argv: Sequence[str] | None) -> None:
    """When ``--smoke`` is enabled, apply fast compact defaults for flags NOT explicitly passed."""
    if not bool(args.smoke):
        return
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    explicit: set[str] = set()
    for tok in raw_argv:
        if tok.startswith("--"):
            explicit.add(tok.split("=", 1)[0])

    smoke_defaults: dict[str, tuple[str, Any]] = {
        "num_iters": ("--num-iters", 1),
        "states_per_iter": ("--states-per-iter", 12),
        "num_worlds": ("--num-worlds", 4),
        "k_cands": ("--k-cands", 4),
        "parallel_games": ("--parallel-games", 8),
        "flush_branches": ("--flush-branches", 64),
        "chunk_size": ("--chunk-size", 64),
        "batch_size": ("--batch-size", 8),
        "grad_accum": ("--grad-accum", 2),
        "max_micro_tokens": ("--max-micro-tokens", 4096),
        "eval_h2h_pairs": ("--eval-h2h-pairs", 4),
        "eval_v46_pairs": ("--eval-v46-pairs", 4),
        "eval_het_per_arch": ("--eval-het-per-arch", 4),
        "eval_fable_pairs": ("--eval-fable-pairs", 2),
        "max_blind_games": ("--max-blind-games", 2),
    }
    for attr, (flag, val) in smoke_defaults.items():
        if flag not in explicit:
            setattr(args, attr, val)


def _validate_args(args: argparse.Namespace) -> None:
    if (not bool(args.smoke)) and (not str(args.base_ckpt or "").strip()):
        raise ValueError("--base-ckpt is required unless --smoke is specified")
    if int(args.num_iters) < 1:
        raise ValueError(f"--num-iters must be >= 1, got {args.num_iters}")
    if int(args.states_per_iter) < 1:
        raise ValueError(f"--states-per-iter must be >= 1, got {args.states_per_iter}")
    if int(args.num_worlds) < 1:
        raise ValueError(f"--num-worlds must be >= 1, got {args.num_worlds}")
    if int(args.k_cands) < 2:
        raise ValueError(f"--k-cands must be >= 2, got {args.k_cands}")
    if int(args.parallel_games) < 1:
        raise ValueError(f"--parallel-games must be >= 1, got {args.parallel_games}")
    if int(args.flush_branches) < 1:
        raise ValueError(f"--flush-branches must be >= 1, got {args.flush_branches}")
    if int(args.chunk_size) < 1:
        raise ValueError(f"--chunk-size must be >= 1, got {args.chunk_size}")
    if int(args.epochs) < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")
    if int(args.batch_size) < 1:
        raise ValueError(f"--batch-size must be >= 1, got {args.batch_size}")
    if int(args.grad_accum) < 1:
        raise ValueError(f"--grad-accum must be >= 1, got {args.grad_accum}")
    if int(args.eval_h2h_pairs) < 1:
        raise ValueError(f"--eval-h2h-pairs must be >= 1, got {args.eval_h2h_pairs}")
    if int(args.eval_v46_pairs) < 0:
        raise ValueError(f"--eval-v46-pairs must be >= 0, got {args.eval_v46_pairs}")
    if int(args.eval_het_per_arch) < 1:
        raise ValueError(f"--eval-het-per-arch must be >= 1, got {args.eval_het_per_arch}")
    if int(args.eval_fable_pairs) < 0:
        raise ValueError(f"--eval-fable-pairs must be >= 0, got {args.eval_fable_pairs}")
    if float(args.tau) <= 0.0 or float(args.max_tau) <= 0.0:
        raise ValueError(f"--tau and --max-tau must be > 0, got tau={args.tau}, max_tau={args.max_tau}")
    if not (0.0 < float(args.tau_backoff) <= 1.0):
        raise ValueError(f"--tau-backoff must be in (0, 1], got {args.tau_backoff}")
    if float(args.belief_coef) < 0.0:
        raise ValueError(f"--belief-coef must be >= 0, got {args.belief_coef}")
    if float(args.lr) <= 0.0:
        raise ValueError(f"--lr must be > 0, got {args.lr}")
    if int(args.max_consecutive_rejects) < 1:
        raise ValueError(
            f"--max-consecutive-rejects must be >= 1, got {args.max_consecutive_rejects}"
        )


def run_counterfactual_pi_m4(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir).resolve() if str(args.drive_dir or "").strip() else None
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)

    dev_str = str(args.device).strip().lower()
    if dev_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(dev_str)
    amp_enabled, compute_dtype, needs_scaler = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=args.amp_dtype
    )
    print(
        f"=== DanKS v5.0 Stage 2B M={args.num_worlds} Counterfactual PI ({SCHEMA_VERSION}) ===\n"
        f"  device={device} | amp_enabled={amp_enabled} | compute_dtype={compute_dtype} | "
        f"grad_scaler={needs_scaler} | smoke={bool(args.smoke)}\n"
        f"  work_dir={work_dir} | drive_dir={drive_dir}",
        flush=True,
    )

    # 1. Load frozen original anchor model (or auto-init compact smoke anchor if --smoke without --base-ckpt)
    base_ckpt_str = str(args.base_ckpt or "").strip()
    if base_ckpt_str:
        base_ckpt = Path(base_ckpt_str).resolve()
        orig_anchor, _ = load_deploy_checkpoint(base_ckpt, map_location=device)
        orig_anchor.eval()
        source_desc = str(base_ckpt)
    else:
        smoke_anchor_path = work_dir / "smoke_init_anchor.pt"
        if smoke_anchor_path.is_file():
            orig_anchor, _ = load_deploy_checkpoint(smoke_anchor_path, map_location=device)
        else:
            torch.manual_seed(int(args.seed))
            orig_anchor = DanKSv5Net(ModelConfig.compact(), deploy_only=True).to(device)
            orig_anchor.eval()
            orig_anchor.export_deploy_checkpoint(
                smoke_anchor_path, metadata={"smoke_auto_init": True, "seed": int(args.seed)}
            )
        orig_anchor.eval()
        source_desc = str(smoke_anchor_path)

    print(
        f"  Loaded frozen orig_anchor: {source_desc} "
        f"(params={sum(p.numel() for p in orig_anchor.parameters()):,})",
        flush=True,
    )

    anchor_ckpt_str = str(getattr(args, "anchor_ckpt", "") or "").strip()
    if anchor_ckpt_str:
        kl_anchor_path = Path(anchor_ckpt_str).resolve()
        kl_anchor_net, _ = load_deploy_checkpoint(kl_anchor_path, map_location=device)
        kl_anchor_net.eval()
        print(f"  Loaded decoupled clean KL anchor: {kl_anchor_path}", flush=True)
    else:
        kl_anchor_net = orig_anchor

    # 2. Load heterogeneous reference pool (including zero-copy v4.6-r2 iter03) + optional FableDan
    v46_champ_net = _load_optional_policy(args.v46_champ_ckpt, device, "v46_champ")
    ref_models: dict[str, nn.Module] = {}
    if v46_champ_net is not None:
        ref_models["v46_champ"] = v46_champ_net
    for key, pstr in (
        ("v5_hco_winner", args.v5_hco_winner_ckpt),
        ("v5_hco_avg", args.v5_hco_avg_ckpt),
        ("control", args.control_ckpt),
        ("aggro", args.aggro_ckpt),
        ("league", args.league_ckpt),
    ):
        m = _load_optional_policy(pstr, device, key)
        if m is not None:
            ref_models[key] = m

    fable_model: BatchedTorchFableModel | None = None
    if (not args.disable_fabledan) and str(args.fabledan_weights or "").strip():
        fw = Path(args.fabledan_weights)
        if fw.is_file():
            fable_model = BatchedTorchFableModel.from_npz(fw, device=device)
            fable_model.eval()
            print(f"  [Ref 'fabledan'] loaded GPU model from {fw}", flush=True)
        else:
            print(f"  [Optional ref 'fabledan'] not found at {fw} -> skipped.", flush=True)

    # 3. Initialize Upgraded 7-Gate Anti-Regression Pareto Evaluator
    thresholds = ParetoGateThresholdsV5(
        min_h2h_bean_ev=float(args.min_h2h_bean_ev),
        min_h2h_p_gt_zero=float(args.min_h2h_p),
        min_h2h_nonreg_bean_ev=float(args.min_h2h_nonreg),
        min_het_promote_delta_ev=float(args.min_het_promote_ev),
        min_het_promote_p_gt_zero=float(args.min_het_promote_p),
        min_dual_h2h_ev=(
            float(args.min_dual_h2h_ev) if args.min_dual_h2h_ev is not None else None
        ),
        min_dual_het_ev=(
            float(args.min_dual_het_ev) if args.min_dual_het_ev is not None else None
        ),
        min_dual_h2h_p=float(args.min_dual_h2h_p),
        min_dual_het_p=float(args.min_dual_het_p),
        min_fable_2v2_wr=float(args.min_fable_wr),
        max_blind_nll_drift_vs_anchor=float(args.max_nll_drift),
        max_gt64_nll_drift_vs_anchor=float(args.max_gt64_nll_drift),
        max_abs_early_bomb_pct=(
            float(args.max_abs_early_bomb_pct)
            if float(args.max_abs_early_bomb_pct) > 0.0
            else None
        ),
    )
    canary_p = Path(args.canary_path) if str(args.canary_path or "").strip() else None
    blind_p = Path(args.blind_path) if str(args.blind_path or "").strip() else None
    manifest_p = Path(args.manifest_path) if str(args.manifest_path or "").strip() else None
    max_blind = int(args.max_blind_games) if int(args.max_blind_games) > 0 else None

    eval_refs = {k: v for k, v in ref_models.items() if k != "v46_champ"}
    evaluator = ParetoGateEvaluatorV5(
        orig_anchor,
        v46_champ_net=v46_champ_net,
        ref_models=eval_refs,
        fable_model=fable_model,
        device=device,
        amp_dtype=args.amp_dtype,
        canary_path=canary_p,
        blind_path=blind_p,
        manifest_path=manifest_p,
        max_blind_games=max_blind,
        n_h2h_pairs=int(args.eval_h2h_pairs),
        n_v46_pairs=int(args.eval_v46_pairs),
        n_het_per_arch=int(args.eval_het_per_arch),
        n_fable_pairs=int(args.eval_fable_pairs),
        thresholds=thresholds,
        chunk_size=int(args.chunk_size),
    )
    anchor_summary = evaluator.baseline_summary()
    print(f"  [Frozen Anchor Baseline] {json.dumps(anchor_summary, ensure_ascii=False)}", flush=True)

    # 4. Resume support (work_dir first, fallback to drive_dir)
    state_path = work_dir / "run_state.json"
    metrics_path = work_dir / "cf_pi_metrics.jsonl"
    best_deploy_path = work_dir / "best_deploy.pt"
    best_meta_path = work_dir / "best_meta.json"

    start_iter = 1
    current_tau = float(args.tau)
    consecutive_rejects = 0
    promoted_count = 0
    current_champ: DanKSv5Net = orig_anchor

    if args.resume:
        src_state = (
            state_path
            if state_path.is_file()
            else (drive_dir / "run_state.json" if drive_dir else None)
        )
        if src_state is not None and src_state.is_file():
            st_data = json.loads(src_state.read_text(encoding="utf-8"))
            start_iter = int(st_data.get("completed_iters", 0)) + 1
            current_tau = float(st_data.get("current_tau", args.tau))
            consecutive_rejects = int(st_data.get("consecutive_rejects", 0))
            promoted_count = int(st_data.get("promoted_count", 0))

            if (
                (not metrics_path.is_file())
                and drive_dir is not None
                and (drive_dir / "cf_pi_metrics.jsonl").is_file()
            ):
                shutil.copy2(drive_dir / "cf_pi_metrics.jsonl", metrics_path)
            if (
                (not best_meta_path.is_file())
                and drive_dir is not None
                and (drive_dir / "best_meta.json").is_file()
            ):
                shutil.copy2(drive_dir / "best_meta.json", best_meta_path)

            saved_prot = st_data.get("protected_canary_passing") or []
            evaluator.protected_canary_passing |= set(saved_prot)

            src_best = (
                best_deploy_path
                if best_deploy_path.is_file()
                else (drive_dir / "best_deploy.pt" if drive_dir else None)
            )
            if promoted_count > 0:
                if src_best is None or not src_best.is_file():
                    raise FileNotFoundError(
                        f"Resume failed: run_state.json indicates promoted_count={promoted_count}, "
                        f"but best_deploy.pt is missing in both work_dir ({work_dir}) and drive_dir ({drive_dir})!"
                    )
                if src_best != best_deploy_path:
                    shutil.copy2(src_best, best_deploy_path)
                current_champ, _ = load_deploy_checkpoint(best_deploy_path, map_location=device)
                current_champ.eval()
                evaluator.promote_champion(current_champ)
                evaluator.protected_canary_passing |= set(saved_prot)

            print(
                f"  [RESUMED] next_iter={start_iter}/{args.num_iters} | promoted={promoted_count} | "
                f"tau={current_tau:.4f} | consec_rejects={consecutive_rejects}",
                flush=True,
            )

    if not best_deploy_path.is_file():
        orig_anchor.export_deploy_checkpoint(
            best_deploy_path,
            metadata={
                "source": source_desc,
                "iter": 0,
                "promoted": False,
                "schema_version": SCHEMA_VERSION,
                "anchor_baseline": anchor_summary,
            },
        )
        _atomic_write_json(
            best_meta_path,
            {
                "iter": 0,
                "promoted_count": 0,
                "updated_at": _utc_now(),
                "anchor_baseline": anchor_summary,
            },
        )
        _mirror_file(best_deploy_path, drive_dir)
        _mirror_file(best_meta_path, drive_dir)

    history_rows: list[dict[str, Any]] = []
    completed_iters = start_iter - 1

    # 5. Iterative M=4 Multi-World Counterfactual Policy Improvement loop
    for it in range(start_iter, int(args.num_iters) + 1):
        if consecutive_rejects >= int(args.max_consecutive_rejects):
            print(
                f"\n[STOP] Reached max_consecutive_rejects={args.max_consecutive_rejects}. "
                f"Preserving best verified champion ({best_deploy_path}).",
                flush=True,
            )
            break

        iter_t0 = time.perf_counter()
        iter_tau = float(current_tau)
        print(
            f"\n==================== ITERATION {it}/{args.num_iters} "
            f"(M={args.num_worlds}, loss={args.loss_mode}, tau={iter_tau:.4f} [eta={1.0/iter_tau:.2f}], "
            f"states={args.states_per_iter}, epochs={args.epochs}, belief_coef={args.belief_coef}) ====================",
            flush=True,
        )

        # Strictly disjoint training seed namespace per iteration (eval uses 700_000..799_999)
        iter_collect_seed = 900000 + int(args.seed % 100000) + it * 100000
        dataset, collect_stats = collect_multiworld_crn_dataset(
            current_champ,
            ref_models,
            fable_model=fable_model,
            target_states=int(args.states_per_iter),
            num_worlds=int(args.num_worlds),
            k_max=int(args.k_cands),
            n_parallel_games=int(args.parallel_games),
            flush_branches=int(args.flush_branches),
            chunk_size=int(args.chunk_size),
            seed=iter_collect_seed,
            host_temp=float(args.host_temp),
            max_samples_per_game=int(args.max_samples_per_game),
            room_profile=str(args.room_profile),
            verify_conservation=True,
            device=device,
            amp_dtype=args.amp_dtype,
        )

        # Arm B Unbiased Closed-Form Mirror Descent + Continuous BeliefHeadV5 Update (epochs=1)
        cand_full, train_stats = train_unbiased_cf_pi_step(
            current_champ,
            kl_anchor_net,
            dataset,
            tau=iter_tau,
            loss_mode=str(args.loss_mode),
            kl_beta=float(args.kl_beta),
            anchor_kl_beta=float(args.anchor_kl_beta),
            anc_weight=float(args.anc_weight),
            belief_coef=float(args.belief_coef),
            lr=float(args.lr),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            grad_accum=int(args.grad_accum),
            max_micro_tokens=int(args.max_micro_tokens),
            grad_clip=float(args.grad_clip),
            seed=int(args.seed) + it * 17,
            device=device,
            amp_dtype=args.amp_dtype,
        )
        del dataset

        # Model Soup Sweep across alpha in (1.0, 0.75, 0.50, 0.25)
        eval_candidates: list[tuple[float, DanKSv5Net, dict[str, Any]]] = []
        for alpha in SOUP_ALPHAS:
            net_a = (
                cand_full
                if abs(alpha - 1.0) < 1e-9
                else interpolate_model_soup_v5(current_champ, cand_full, alpha, device)
            )
            tag = f"iter{it:02d}_a{int(round(alpha * 100)):03d}"
            rep = evaluator.evaluate_candidate(
                tag,
                net_a,
                eval_vs_anchor=(promoted_count > 0),
                keep_raw_cache=True,
            )
            h1 = rep["h2h_vs_prev"]
            ho = rep["het_overall"]
            v46 = rep["h2h_vs_v46"]
            fb = rep["fable_2v2"]
            bc = rep["belief_calib"]
            v46_s = f" | G2 v4.6={v46['wr']*100:.1f}%({v46['bean_ev']:+.3f})" if v46 else ""
            fb_s = f" | G4 Fable={fb['wr']:.1f}%({fb['delta_prev']:+.2f})" if fb else ""
            b_s = (
                f" | G6 bKL={bc['belief_kl']} auc15={bc['belief_auc_15_mean']}"
                if bc.get("belief_kl") is not None
                else ""
            )
            print(
                f"  [{tag}] G1 H2H={h1['wr']*100:.2f}%({h1['bean_ev']:+.3f}, p={h1['p_gt_zero']*100:.1f}%) "
                f"Het={ho['wr']:.2f}%({ho['delta_prev']:+.3f}){v46_s}{fb_s} | "
                f"G5 NLL={rep['blind_47']['mc_nll']} gt64={rep['blind_47']['gt64_nll']} "
                f"EB={rep['in_game_telem']['eb_rate']}%{b_s} | GATES={rep['gates']}",
                flush=True,
            )
            eval_candidates.append((alpha, net_a, rep))

        passing = [item for item in eval_candidates if item[2]["gates"]["ALL_PASS"]]
        promoted = False
        chosen_alpha: float | None = None
        chosen_report: dict[str, Any]
        archived_cand_name: str | None = None

        if passing:
            passing.sort(key=lambda x: float(x[2]["pareto_score"]), reverse=True)
            chosen_alpha, winner_net, winner_rep = passing[0]
            promoted = True
            promoted_count += 1
            consecutive_rejects = 0
            chosen_report = strip_raw_caches(winner_rep)

            # Promote best ALL_PASS soup to next iteration's champion & R-NaD moving outer anchor
            current_champ = _clone_v5_model(winner_net, device)
            evaluator.promote_champion(current_champ, eval_cache=winner_rep)

            iter_ckpt = work_dir / f"iter_{it:02d}_deploy.pt"
            meta_payload = {
                "iter": it,
                "promoted": True,
                "promoted_count": promoted_count,
                "chosen_alpha": chosen_alpha,
                "tau": iter_tau,
                "num_worlds": int(args.num_worlds),
                "schema_version": SCHEMA_VERSION,
                "updated_at": _utc_now(),
                "collect_stats": collect_stats,
                "train_stats": train_stats,
                "eval_report": chosen_report,
            }
            current_champ.export_deploy_checkpoint(iter_ckpt, metadata=meta_payload)
            current_champ.export_deploy_checkpoint(best_deploy_path, metadata=meta_payload)
            _atomic_write_json(best_meta_path, meta_payload)
            _mirror_file(iter_ckpt, drive_dir)
            _mirror_file(best_deploy_path, drive_dir)
            _mirror_file(best_meta_path, drive_dir)
            print(
                f"  >>> [PROMOTED iter {it}] alpha={chosen_alpha:.2f} | "
                f"pareto_score={chosen_report['pareto_score']:+.4f} | saved {best_deploy_path}",
                flush=True,
            )
        else:
            consecutive_rejects += 1
            eval_candidates.sort(key=lambda x: float(x[2]["pareto_score"]), reverse=True)
            best_rej_alpha, best_rej_net, best_rej_rep = eval_candidates[0]
            chosen_report = strip_raw_caches(best_rej_rep)
            rej_ckpt = work_dir / f"iter_{it:02d}_best_cand.pt"
            rej_meta = {
                "iter": it,
                "promoted": False,
                "best_candidate_alpha": best_rej_alpha,
                "tau": iter_tau,
                "num_worlds": int(args.num_worlds),
                "schema_version": SCHEMA_VERSION,
                "updated_at": _utc_now(),
                "collect_stats": collect_stats,
                "train_stats": train_stats,
                "eval_report": chosen_report,
            }
            best_rej_net.export_deploy_checkpoint(rej_ckpt, metadata=rej_meta)
            _mirror_file(rej_ckpt, drive_dir)
            archived_cand_name = rej_ckpt.name
            old_tau = current_tau
            current_tau = min(float(args.max_tau), round(current_tau / float(args.tau_backoff), 4))
            print(
                f"  >>> [REJECTED iter {it}] No candidate passed all 7 gates "
                f"(best alpha={best_rej_alpha:.2f}, gates={chosen_report['gates']}). "
                f"Preserved prev champion; archived {rej_ckpt.name}; "
                f"backing off tau {old_tau:.4f} -> {current_tau:.4f} "
                f"(consecutive_rejects={consecutive_rejects}/{args.max_consecutive_rejects}).",
                flush=True,
            )

        all_soup_evals_clean = [
            {
                "alpha": a,
                "gates": r["gates"],
                "pareto_score": r["pareto_score"],
                "h2h_vs_prev": r["h2h_vs_prev"],
                "h2h_vs_v46": r["h2h_vs_v46"],
                "het_overall": r["het_overall"],
                "belief_calib": r["belief_calib"],
            }
            for a, _, r in eval_candidates
        ]

        # Release ALL temporary candidate GPU models and raw eval caches promptly
        eval_candidates.clear()
        passing.clear()
        del cand_full
        if device.type == "cuda":
            torch.cuda.empty_cache()

        completed_iters = it
        row = {
            "timestamp": _utc_now(),
            "iter": it,
            "promoted": promoted,
            "promoted_count": promoted_count,
            "chosen_alpha": chosen_alpha,
            "archived_candidate": archived_cand_name,
            "num_worlds": int(args.num_worlds),
            "tau_used": iter_tau,
            "next_tau": current_tau,
            "consecutive_rejects": consecutive_rejects,
            "iter_elapsed_s": round(time.perf_counter() - iter_t0, 1),
            "collect_stats": collect_stats,
            "train_stats": train_stats,
            "chosen_eval": chosen_report,
            "all_soup_evals": all_soup_evals_clean,
        }
        history_rows.append(row)
        _append_jsonl(metrics_path, row)

        run_state = {
            "schema_version": SCHEMA_VERSION,
            "updated_at": _utc_now(),
            "completed_iters": completed_iters,
            "target_iters": int(args.num_iters),
            "promoted_count": promoted_count,
            "current_tau": current_tau,
            "consecutive_rejects": consecutive_rejects,
            "protected_canary_passing": sorted(evaluator.protected_canary_passing),
            "anchor_baseline": anchor_summary,
        }
        _atomic_write_json(state_path, run_state)
        _mirror_file(metrics_path, drive_dir)
        _mirror_file(state_path, drive_dir)

    final_summary = {
        "schema_version": SCHEMA_VERSION,
        "completed_at": _utc_now(),
        "completed_iters": completed_iters,
        "promoted_count": promoted_count,
        "consecutive_rejects": consecutive_rejects,
        "current_tau": current_tau,
        "best_deploy_path": str(best_deploy_path),
        "history_len_this_run": len(history_rows),
        "anchor_baseline": anchor_summary,
    }
    _atomic_write_json(work_dir / "final_summary.json", final_summary)
    _mirror_file(work_dir / "final_summary.json", drive_dir)
    print(
        f"\n=== DanKS v5.0 Stage 2B M={args.num_worlds} Counterfactual PI Finished | "
        f"completed_iters={completed_iters} | promoted={promoted_count} ===",
        flush=True,
    )
    return final_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _apply_smoke_presets(args, argv)
    run_counterfactual_pi_m4(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
