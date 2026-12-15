"""Strict Two-Tier Evaluation Arena & Paired Bootstrap CI for DanKS v4.

Tier 1 — Fast Online Colab Arena (:func:`run_tier1_online_eval`):
  - **HARD GUARD**: ZERO ``NewRet`` / ZERO ``versions/v3`` imports!
  - Runs mirrored deal pairs (exact same 108-card deal & opener, swapped teams ``(0,2)``
    vs ``(1,3)``) on locked deterministic evaluation seeds disjoint from training:
      1. ``wild_vs_hco``: ``v4_current (greedy) + v4_hco_avg (T=hco_avg_temperature, default 0.70)`` vs ``2 x v4_hco_winner``
      2. ``wild_vs_fabledan``: ``v4_current (greedy) + v4_hco_avg (T=hco_avg_temperature, default 0.70)`` vs ``2 x V4FableDanAgent`` (if assets exist and ``hco_avg_model`` is provided)
      3. ``team_vs_fabledan``: ``2 x v4_current`` vs ``2 x V4FableDanAgent`` (if assets exist)
      4. ``team_vs_baseline``: ``2 x v4_current`` vs ``2 x v4_baseline`` (if provided)
  - Optionally evaluates frozen ``canary_9_cases.json`` (via :func:`evaluate_canary_9`) and
    ``blind_47`` / ``blind_100`` via lazy import of ``DanKS_v4.training.supervised_trainer``.

Tier 2 — Milestone Local Offline Promotion Arena (:func:`run_tier2_local_v3_duel`):
  - Strictly offline local multi-core CPU promotion duel pitting ``2 x v4`` vs
    ``2 x (v3 + NewRet-v3)`` on ``N`` mirrored pairs (default 1,000 pairs = 2,000 games).
  - **HARD ANTI-BURN GUARD**: Detects Colab GPU environment (``COLAB_GPU`` env var or
    ``/content`` + CUDA) and REFUSES TO RUN with ``RuntimeError`` unless
    ``allow_colab_override=True`` is explicitly passed.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import gc
import math
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import random
import sys
import time
from typing import Any, Literal
import warnings

import numpy as np
import torch
from torch import Tensor

from DanKS_v4.core import native_bridge
from DanKS_v4.core.canonical import deduplicate_legal_actions
from DanKS_v4.core.features import encode_actions_vectorized, encode_public_state
from DanKS_v4.core.schema import CARD_DIM, CARD_TO_IDX, NATURAL_RANKS, normalize_card
from DanKS_v4.data.canary_9_cases import (
    DEFAULT_OUT_PATH as DEFAULT_CANARY_PATH,
    check_canary_action,
    load_canary_9_fixture,
)
from DanKS_v4.model.network import DanKSv4Net, ModelConfig, load_deploy_checkpoint
from DanKS_v4.rl.csr_buffer import PARTNER_MODE_SELFPLAY, PARTNER_MODE_WILD
from DanKS_v4.rl.env_v4 import (
    V4FableDanAgent,
    V4GuandanEnv,
    fabledan_assets_available,
    generate_deterministic_deal,
)
from DanKS_v4.rl.rollout_collector import (
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_HIST,
    REGIME_SP_FABLEDAN,
    REGIME_SP_PFSP,
    REGIME_WILD_FABLEDAN,
    REGIME_WILD_HCO,
    extract_deploy_state_dict,
)
from DanKS_v4.rl.shm_inference_server import (
    SHMInferenceClient,
    SHMInferenceServer,
    SHMWorkerConfig,
)

# Locked deterministic evaluation seed space (completely disjoint from RL training seeds).
EVAL_BASE_SEED: int = 900_000_000
# Aligned with Wave 5 Rev 2 training partner temperature (train_rl_v4.py / RolloutConfig).
DEFAULT_HCO_AVG_TEMPERATURE: float = 0.70
_MATCHUP_SEED_OFFSETS: dict[str, int] = {
    "wild_vs_hco": 1_000_000,
    "team_vs_fabledan": 2_000_000,
    "team_vs_baseline": 3_000_000,
    "tier2_v4_vs_v3": 4_000_000,
    "wild_vs_fabledan": 5_000_000,
}

_SINGLE_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


# ---------------------------------------------------------------------------
# Exact Paired Bootstrap Confidence Interval
# ---------------------------------------------------------------------------


def paired_bootstrap_ci(
    pair_deltas: Sequence[float] | Sequence[tuple[float, float]] | np.ndarray,
    B: int = 2000,
    seed: int = 20261206,
    *,
    pair_win_rates: Sequence[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact paired mean, 95% bootstrap CI ``[lo, hi]``, and win-rate CI over mirrored pairs.

    Accepts either:
      - 1-D sequence of length ``P`` containing per-pair mean deltas (e.g. ``0.5 * (b_A + b_B)``),
        optionally accompanied by exact ``pair_win_rates`` (values in ``{0.0, 0.5, 1.0}``), OR
      - 2-D array of shape ``(P, 2)`` containing raw per-leg bean/reward outcomes ``(leg_0, leg_1)``,
        from which exact paired means ``0.5 * (leg_0 + leg_1)`` and exact paired win rates
        ``0.5 * (I[leg_0 > 0] + I[leg_1 > 0])`` are derived directly.
    """
    if int(B) < 1:
        raise ValueError(f"Bootstrap resamples B must be >= 1, got {B!r}")

    arr = np.asarray(pair_deltas, dtype=np.float64)
    if arr.size == 0:
        return {
            "n_pairs": 0,
            "B": int(B),
            "mean": 0.0,
            "std": 0.0,
            "se": 0.0,
            "ci95": [0.0, 0.0],
            "ci_low": 0.0,
            "ci_high": 0.0,
            "win_rate": 0.0,
            "win_rate_ci95": [0.0, 0.0],
            "win_rate_ci_low": 0.0,
            "win_rate_ci_high": 0.0,
            "p_gt_zero": 0.0,
        }

    if arr.ndim == 2 and arr.shape[1] == 2:
        pair_means = 0.5 * (arr[:, 0] + arr[:, 1])
        derived_wrs = 0.5 * (
            (arr[:, 0] > 0.0).astype(np.float64) + (arr[:, 1] > 0.0).astype(np.float64)
        )
    elif arr.ndim == 1:
        pair_means = arr
        derived_wrs = np.where(arr > 0.0, 1.0, np.where(arr < 0.0, 0.0, 0.5)).astype(np.float64)
    else:
        raise ValueError(
            f"pair_deltas must be 1-D [P] or 2-D [P, 2], got shape {arr.shape}"
        )

    n_pairs = int(pair_means.shape[0])
    if pair_win_rates is not None:
        pair_wrs = np.asarray(pair_win_rates, dtype=np.float64)
        if pair_wrs.shape != (n_pairs,):
            raise ValueError(
                f"pair_win_rates shape {pair_wrs.shape} != ({n_pairs},)"
            )
    else:
        pair_wrs = derived_wrs

    mean_val = float(pair_means.mean())
    wr_val = float(pair_wrs.mean())
    std_val = float(pair_means.std(ddof=1)) if n_pairs > 1 else 0.0
    se_val = std_val / math.sqrt(float(n_pairs)) if n_pairs > 1 else 0.0

    if n_pairs == 1:
        ci_lo = ci_hi = mean_val
        wr_lo = wr_hi = wr_val
        p_gt_zero = 1.0 if mean_val > 0.0 else 0.0
    else:
        rng = np.random.default_rng(int(seed))
        idx = rng.integers(0, n_pairs, size=(int(B), n_pairs))
        boot_means = pair_means[idx].mean(axis=1)
        boot_wrs = pair_wrs[idx].mean(axis=1)
        ci_lo, ci_hi = (float(x) for x in np.percentile(boot_means, [2.5, 97.5]))
        wr_lo, wr_hi = (float(x) for x in np.percentile(boot_wrs, [2.5, 97.5]))
        p_gt_zero = float((boot_means > 0.0).mean())

    return {
        "n_pairs": n_pairs,
        "B": int(B),
        "mean": mean_val,
        "std": std_val,
        "se": se_val,
        "ci95": [ci_lo, ci_hi],
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "win_rate": wr_val,
        "win_rate_ci95": [wr_lo, wr_hi],
        "win_rate_ci_low": wr_lo,
        "win_rate_ci_high": wr_hi,
        "p_gt_zero": p_gt_zero,
    }


# ---------------------------------------------------------------------------
# Frozen 9-Case Canary Evaluation (Zero NewRet)
# ---------------------------------------------------------------------------


def _resolve_deploy_model(
    model_or_path: DanKSv4Net | Mapping[str, Tensor] | str | Path,
    *,
    model_config: ModelConfig | None = None,
    device: str | torch.device = "cpu",
) -> tuple[DanKSv4Net, ModelConfig]:
    """Load or wrap a deploy-only ``DanKSv4Net`` on ``device`` in eval mode."""
    target_dev = torch.device(device)
    if isinstance(model_or_path, (str, Path)):
        p = Path(model_or_path)
        try:
            net, _ = load_deploy_checkpoint(p, map_location=target_dev)
            return net, net.config
        except (ValueError, pickle.UnpicklingError):
            pass
        try:
            payload = torch.load(p, map_location="cpu", weights_only=True)
        except (ValueError, RuntimeError, pickle.UnpicklingError):
            payload = torch.load(p, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping):
            raise ValueError(f"Unsupported checkpoint payload type: {type(payload).__name__}")
        cfg_d = payload.get("config")
        if not isinstance(cfg_d, Mapping):
            extra = payload.get("extra_state")
            if isinstance(extra, Mapping):
                user_ex = extra.get("user_extra_state")
                if isinstance(user_ex, Mapping) and isinstance(user_ex.get("model_config"), Mapping):
                    cfg_d = user_ex.get("model_config")
                else:
                    tr_sd = extra.get("trainer_state_dict")
                    if isinstance(tr_sd, Mapping) and isinstance(tr_sd.get("model_config"), Mapping):
                        cfg_d = tr_sd.get("model_config")
        cfg = (
            ModelConfig.from_dict(cfg_d)
            if isinstance(cfg_d, Mapping)
            else (model_config if model_config is not None else ModelConfig())
        )
        raw_sd = payload.get("model_state_dict") or payload.get("state_dict") or payload
        sd = extract_deploy_state_dict(raw_sd, model_config=cfg)
        net = DanKSv4Net(cfg, deploy_only=True).to(target_dev).eval()
        net.load_state_dict(sd, strict=True)
        return net, cfg

    if isinstance(model_or_path, DanKSv4Net):
        cfg = model_or_path.config
        if model_or_path.deploy_only and next(model_or_path.parameters()).device == target_dev:
            model_or_path.eval()
            return model_or_path, cfg
        net = DanKSv4Net(cfg, deploy_only=True).to(target_dev).eval()
        net.load_state_dict(model_or_path.deploy_state_dict(), strict=True)
        return net, cfg

    if isinstance(model_or_path, Mapping):
        cfg = model_config if model_config is not None else ModelConfig()
        net = DanKSv4Net(cfg, deploy_only=True).to(target_dev).eval()
        net.load_state_dict(extract_deploy_state_dict(model_or_path, model_config=cfg), strict=True)
        return net, cfg

    raise TypeError(f"Unsupported model source: {type(model_or_path).__name__}")


def evaluate_canary_9(
    model: DanKSv4Net | Mapping[str, Tensor] | str | Path,
    *,
    canary_path: str | Path = DEFAULT_CANARY_PATH,
    model_config: ModelConfig | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Evaluate greedy policy on the frozen 9 flagship real-game canary turns."""
    net, _ = _resolve_deploy_model(model, model_config=model_config, device=device)
    cases = load_canary_9_fixture(canary_path)

    results: list[dict[str, Any]] = []
    passed_cnt = 0
    c2i = CARD_TO_IDX

    with torch.inference_mode():
        for case in cases:
            seat = int(case["danks_seat"])
            lvl = str(case["level_label"])
            hand = [normalize_card(c) for c in case["hand_cards"]]
            pub_counts_rel = [int(x) for x in case["public_counts"]]
            history = list(case["history"])

            played_by_seat = np.zeros((4, CARD_DIM), dtype=np.float32)
            last_cards: list[str] | None = None
            for h in history:
                h_cards = h.get("cards") or ()
                if h_cards:
                    pos = int(h["pos"])
                    norm_hc = [normalize_card(c) for c in h_cards]
                    for c in norm_hc:
                        played_by_seat[pos, c2i[c]] += 1.0
                    last_cards = norm_hc

            played_rel = played_by_seat[[(seat + off) % 4 for off in range(4)]]
            cur_cards = None if bool(case["is_free_lead"]) else last_cards

            state_vec, hist_mat = encode_public_state(
                seat,
                lvl,
                hand,
                pub_counts_rel,
                played_rel,
                case["current_kind"],
                case["current_rank"],
                int(case["current_size"]),
                cur_cards,
                case["last_player_rel"],
                history,
            )
            canon_actions = deduplicate_legal_actions(hand, lvl, case["legal_actions"])
            act_mat = encode_actions_vectorized(
                hand, lvl, canon_actions, pub_counts_rel, case["current_kind"]
            )
            step_res = net.act_single_step(
                state_vec,
                hist_mat,
                act_mat,
                temperature=0.0,
                compute_v_pub_if_singleton=False,
            )
            chosen = canon_actions[step_res.chosen_idx]
            diag = check_canary_action(case, chosen.kind, chosen.cards, chosen.rank)
            if diag["passed"]:
                passed_cnt += 1
            results.append(diag)

    num_cases = len(cases)
    return {
        "num_cases": num_cases,
        "passed_count": passed_cnt,
        "pass_rate": float(passed_cnt) / float(max(1, num_cases)),
        "cases": results,
    }


# ---------------------------------------------------------------------------
# Mirrored Pair Game Execution Helpers (Tier 1 — ZERO NewRet)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _EvalPairSpec:
    matchup: str
    pair_id: int
    deal_seed: int
    level: str
    first_player: int
    hco_avg_temp: float


def _build_eval_pair_specs(
    matchup: str,
    n_pairs: int,
    *,
    base_seed: int = EVAL_BASE_SEED,
    hco_avg_temperature: float = DEFAULT_HCO_AVG_TEMPERATURE,
    hco_avg_temp: float | None = None,
) -> list[_EvalPairSpec]:
    eff_temp = (
        float(hco_avg_temp) if hco_avg_temp is not None else float(hco_avg_temperature)
    )
    offset = _MATCHUP_SEED_OFFSETS.get(matchup, 5_000_000)
    specs: list[_EvalPairSpec] = []
    for pair_id in range(int(n_pairs)):
        deal_seed = int(base_seed) + offset + pair_id * 997 + 17
        lvl = NATURAL_RANKS[pair_id % len(NATURAL_RANKS)]
        fp = pair_id % 4
        specs.append(
            _EvalPairSpec(
                matchup=matchup,
                pair_id=pair_id,
                deal_seed=deal_seed,
                level=lvl,
                first_player=fp,
                hco_avg_temp=eff_temp,
            )
        )
    return specs


def _resolve_tier1_seat_policies(
    matchup: str,
    leg_idx: int,
    hco_avg_temp: float,
) -> list[tuple[str, str, float]]:
    """Return per-seat ``(kind, model_id, temperature)`` tuples for a Tier-1 mirrored leg."""
    cand_team = int(leg_idx)
    partner_temp = float(hco_avg_temp)
    if matchup == "wild_vs_hco":
        cand_seat = 0 if cand_team == 0 else 1
        partner_seat = (cand_seat + 2) % 4
        seat_pols: list[tuple[str, str, float]] = [("", "", 0.0)] * 4
        seat_pols[cand_seat] = ("v4", "v4_current", 0.0)
        seat_pols[partner_seat] = ("v4", "v4_hco_avg", partner_temp)
        for s in ((cand_seat + 1) % 4, (cand_seat + 3) % 4):
            seat_pols[s] = ("v4", "v4_hco_winner", 0.0)
        return seat_pols
    if matchup == "wild_vs_fabledan":
        cand_seat = 0 if cand_team == 0 else 1
        partner_seat = (cand_seat + 2) % 4
        seat_pols = [("", "", 0.0)] * 4
        seat_pols[cand_seat] = ("v4", "v4_current", 0.0)
        seat_pols[partner_seat] = ("v4", "v4_hco_avg", partner_temp)
        for s in ((cand_seat + 1) % 4, (cand_seat + 3) % 4):
            seat_pols[s] = ("fabledan", "fabledan", 0.0)
        return seat_pols
    if matchup == "team_vs_fabledan":
        return [
            ("v4", "v4_current", 0.0) if (s % 2 == cand_team) else ("fabledan", "fabledan", 0.0)
            for s in range(4)
        ]
    if matchup == "team_vs_baseline":
        return [
            ("v4", "v4_current", 0.0) if (s % 2 == cand_team) else ("v4", "v4_baseline", 0.0)
            for s in range(4)
        ]
    raise ValueError(f"Unknown Tier-1 matchup: {matchup!r}")


def _play_tier1_mirrored_pair(
    spec: _EvalPairSpec,
    *,
    infer_v4_fn: Any,
    fabledan_agent: V4FableDanAgent | None = None,
) -> dict[str, Any]:
    """Play 2 mirrored legs of the exact same 108-card deal with swapped team seats ``(0,2)`` vs ``(1,3)``."""
    leg_beans: list[int] = []
    leg_norms: list[float] = []
    leg_wins: list[float] = []
    leg_steps: list[int] = []

    for leg_idx in (0, 1):
        env = V4GuandanEnv()
        env.reset(
            seed=spec.deal_seed,
            level=spec.level,
            first_player=spec.first_player,
            seat_shift=0,
        )

        # Assign exact seats for mirrored leg 0 (candidate on Team 0) vs leg 1 (candidate on Team 1).
        cand_team = leg_idx
        seat_pols = _resolve_tier1_seat_policies(spec.matchup, leg_idx, spec.hco_avg_temp)

        leg_step_counter = 0
        done = False
        outcome = None
        while not done:
            seat = env.current_seat
            pol_kind, pol_model, pol_temp = seat_pols[seat]
            if pol_kind == "fabledan":
                if fabledan_agent is None:
                    raise RuntimeError("FableDan agent requested but not initialized")
                eng_idx = fabledan_agent.select_action(env, temperature=0.0)
                done, outcome = env.step(eng_idx)
            else:
                obs = env.get_observation(recording=False)
                canon = obs.canonical_actions
                if len(canon) == 1:
                    chosen_idx = 0
                else:
                    assert obs.state_vec is not None
                    assert obs.history_mat is not None
                    assert obs.action_mat is not None
                    step_seed = (
                        (spec.deal_seed * 1315423911 + leg_idx * 31337 + leg_step_counter)
                        & 0x7FFFFFFF
                        if pol_temp > 0.0
                        else None
                    )
                    res = infer_v4_fn(
                        pol_model,
                        obs.state_vec,
                        obs.history_mat,
                        obs.action_mat,
                        pol_temp,
                        step_seed,
                    )
                    chosen_idx = int(res.chosen_idx)
                done, outcome = env.step(canon[chosen_idx])
            leg_step_counter += 1

        assert outcome is not None
        cand_ref_seat = 0 if cand_team == 0 else 1
        b = int(outcome.bean_mult_by_seat[cand_ref_seat])
        r = float(outcome.reward_norm_by_seat[cand_ref_seat])
        w = 1.0 if outcome.winner_team == cand_team else 0.0
        leg_beans.append(b)
        leg_norms.append(r)
        leg_wins.append(w)
        leg_steps.append(outcome.steps)

    return {
        "matchup": spec.matchup,
        "pair_id": spec.pair_id,
        "leg_beans": (leg_beans[0], leg_beans[1]),
        "leg_norms": (leg_norms[0], leg_norms[1]),
        "leg_wins": (leg_wins[0], leg_wins[1]),
        "leg_steps": (leg_steps[0], leg_steps[1]),
    }


def _aggregate_matchup_pairs(
    pair_results: list[dict[str, Any]],
    *,
    wall_time_s: float,
    bootstrap_B: int = 2000,
    bootstrap_seed: int = 20261206,
) -> dict[str, Any]:
    if not pair_results:
        return {
            "n_pairs": 0,
            "n_games": 0,
            "win_rate": 0.0,
            "win_rate_ci95": [0.0, 0.0],
            "bean_ev": 0.0,
            "bean_ev_ci95": [0.0, 0.0],
            "bean_se": 0.0,
            "p_bean_gt_zero": 0.0,
            "reward_norm_ev": 0.0,
            "double_win_rate": 0.0,
            "single_win_rate": 0.0,
            "small_win_rate": 0.0,
            "small_loss_rate": 0.0,
            "single_loss_rate": 0.0,
            "double_loss_rate": 0.0,
            "avg_steps": 0.0,
            "wall_time_s": float(wall_time_s),
        }

    pair_results_sorted = sorted(pair_results, key=lambda r: int(r["pair_id"]))
    leg_beans_2d = np.array([r["leg_beans"] for r in pair_results_sorted], dtype=np.float64)
    leg_wins_2d = np.array([r["leg_wins"] for r in pair_results_sorted], dtype=np.float64)
    pair_wrs = 0.5 * (leg_wins_2d[:, 0] + leg_wins_2d[:, 1])

    boot = paired_bootstrap_ci(
        leg_beans_2d,
        B=bootstrap_B,
        seed=bootstrap_seed,
        pair_win_rates=pair_wrs,
    )

    flat_beans = leg_beans_2d.reshape(-1)
    n_games = int(flat_beans.size)
    all_steps = [s for r in pair_results_sorted for s in r["leg_steps"]]

    return {
        "n_pairs": len(pair_results_sorted),
        "n_games": n_games,
        "win_rate": float(boot["win_rate"]),
        "win_rate_ci95": list(boot["win_rate_ci95"]),
        "bean_ev": float(boot["mean"]),
        "bean_ev_ci95": list(boot["ci95"]),
        "bean_se": float(boot["se"]),
        "p_bean_gt_zero": float(boot["p_gt_zero"]),
        "reward_norm_ev": float(boot["mean"]) / 4.0,
        "double_win_rate": float((flat_beans == 4).mean()),
        "single_win_rate": float((flat_beans == 2).mean()),
        "small_win_rate": float((flat_beans == 1).mean()),
        "small_loss_rate": float((flat_beans == -1).mean()),
        "single_loss_rate": float((flat_beans == -2).mean()),
        "double_loss_rate": float((flat_beans == -4).mean()),
        "avg_steps": float(np.mean(all_steps)) if all_steps else 0.0,
        "wall_time_s": float(wall_time_s),
    }


# --- CPU Worker Pool Helpers for Tier-1 Eval (Top-Level Picklable) ---

_T1_CPU_STATE: dict[str, Any] = {}


def _init_tier1_cpu_worker(
    model_cfg_dict: dict[str, Any],
    model_paths: dict[str, str],
    fabledan_weights_path: str,
    fabledan_source_dir: str,
    enable_fabledan: bool,
) -> None:
    for k in _SINGLE_THREAD_ENV_VARS:
        os.environ[k] = "1"
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    _T1_CPU_STATE.clear()
    models: dict[str, DanKSv4Net] = {}
    for name, path in model_paths.items():
        net, _ = load_deploy_checkpoint(path, map_location="cpu")
        models[name] = net
    _T1_CPU_STATE["models"] = models
    _T1_CPU_STATE["fabledan"] = (
        V4FableDanAgent(
            weights_path=fabledan_weights_path,
            source_dir=fabledan_source_dir,
            backend="auto",
        )
        if enable_fabledan
        else None
    )
    gc.collect()
    gc.freeze()


def _run_tier1_cpu_worker_pair(spec: _EvalPairSpec) -> dict[str, Any]:
    models: dict[str, DanKSv4Net] = _T1_CPU_STATE["models"]
    fabledan: V4FableDanAgent | None = _T1_CPU_STATE["fabledan"]

    def _infer(
        model_id: str,
        s: np.ndarray,
        h: np.ndarray,
        a: np.ndarray,
        temp: float,
        seed: int | None,
    ) -> Any:
        gen = None
        if seed is not None and temp > 0.0:
            gen = torch.Generator(device="cpu")
            gen.manual_seed(int(seed))
        with torch.inference_mode():
            return models[model_id].act_single_step(
                s,
                h,
                a,
                temperature=temp,
                compute_v_pub_if_singleton=False,
                generator=gen,
            )

    return _play_tier1_mirrored_pair(spec, infer_v4_fn=_infer, fabledan_agent=fabledan)


def _tier1_shm_worker_main(
    shm_cfg: SHMWorkerConfig,
    specs: list[_EvalPairSpec],
    fabledan_weights_path: str,
    fabledan_source_dir: str,
    result_conn: Any,
) -> None:
    for k in _SINGLE_THREAD_ENV_VARS:
        os.environ[k] = "1"
    torch.set_num_threads(1)

    need_fable = any(s.matchup in ("team_vs_fabledan", "wild_vs_fabledan") for s in specs)
    fabledan = (
        V4FableDanAgent(
            weights_path=fabledan_weights_path,
            source_dir=fabledan_source_dir,
            backend="auto",
        )
        if need_fable
        else None
    )
    try:
        with SHMInferenceClient.from_config(shm_cfg) as client:

            def _infer(
                model_id: str,
                s: np.ndarray,
                h: np.ndarray,
                a: np.ndarray,
                temp: float,
                seed: int | None,
            ) -> Any:
                return client.infer(
                    model_id,
                    s,
                    h,
                    a,
                    temperature=temp,
                    need_v_pub=False,
                    seed=seed,
                )

            out = [
                _play_tier1_mirrored_pair(spec, infer_v4_fn=_infer, fabledan_agent=fabledan)
                for spec in specs
            ]
        result_conn.send(("OK", out))
    except Exception as exc:
        import traceback

        result_conn.send(("ERR", f"{exc}\n{traceback.format_exc()}"))
    finally:
        try:
            result_conn.close()
        except OSError:
            pass


def run_tier1_online_eval(
    *,
    current_model: DanKSv4Net | Mapping[str, Tensor] | str | Path,
    hco_avg_model: DanKSv4Net | Mapping[str, Tensor] | str | Path | None = None,
    hco_winner_model: DanKSv4Net | Mapping[str, Tensor] | str | Path | None = None,
    baseline_model: DanKSv4Net | Mapping[str, Tensor] | str | Path | None = None,
    model_config: ModelConfig | None = None,
    n_pairs: int = 100,
    n_pairs_wild_fabledan: int | None = None,
    n_pairs_fabledan: int | None = None,
    n_pairs_baseline: int | None = None,
    num_workers: int = 4,
    use_shm_server: bool = False,
    max_shm_n: int = 2048,
    server_device: str = "auto",
    base_seed: int = EVAL_BASE_SEED,
    hco_avg_temperature: float = DEFAULT_HCO_AVG_TEMPERATURE,
    hco_avg_temp: float | None = None,
    run_fabledan: bool = True,
    fabledan_weights_path: str = "",
    fabledan_source_dir: str = "",
    run_canary_9: bool = True,
    canary_path: str | Path = DEFAULT_CANARY_PATH,
    run_blind: bool = False,
    blind_jsonl_path: str | Path | None = None,
    blind_manifest_path: str | Path | None = None,
    blind_47_path: str | Path | None = None,
    blind_100_path: str | Path | None = None,
    bootstrap_B: int = 2000,
    backend: Literal["auto", "cpp_envpool", "shm_gpu", "cpu_workers"] = "auto",
    amp_dtype: torch.dtype | str | None = "fp32",
    cpp_num_threads: int | None = None,
    cpp_runner: Any | None = None,
) -> dict[str, Any]:
    """Run Tier-1 Fast Online Colab Arena (ZERO ``NewRet`` / ZERO ``versions/v3`` imports!)."""
    t_total0 = time.perf_counter()
    if backend not in ("auto", "cpp_envpool", "shm_gpu", "cpu_workers"):
        raise ValueError(
            f"backend must be 'auto', 'cpp_envpool', 'shm_gpu', or 'cpu_workers', got {backend!r}"
        )
    if backend == "cpp_envpool":
        if native_bridge.is_native_available():
            eff_backend = "cpp_envpool"
        else:
            warnings.warn(
                "run_tier1_online_eval backend='cpp_envpool' requested, but native C++ "
                "extension is unavailable; falling back to 'cpu_workers'.",
                RuntimeWarning,
                stacklevel=2,
            )
            eff_backend = "cpu_workers"
    elif backend == "shm_gpu":
        eff_backend = "shm_gpu"
    elif backend == "cpu_workers":
        eff_backend = "cpu_workers"
    else:
        if use_shm_server:
            eff_backend = "shm_gpu"
        elif int(num_workers) <= 1:
            eff_backend = "cpu_workers"
        elif native_bridge.is_native_available():
            eff_backend = "cpp_envpool"
        else:
            eff_backend = "cpu_workers"

    eff_hco_avg_temp = (
        float(hco_avg_temp) if hco_avg_temp is not None else float(hco_avg_temperature)
    )

    cur_net, resolved_cfg = _resolve_deploy_model(
        current_model, model_config=model_config, device="cpu"
    )
    avg_net, _ = (
        _resolve_deploy_model(hco_avg_model, model_config=resolved_cfg, device="cpu")
        if hco_avg_model is not None
        else (cur_net, resolved_cfg)
    )
    win_net, _ = (
        _resolve_deploy_model(hco_winner_model, model_config=resolved_cfg, device="cpu")
        if hco_winner_model is not None
        else (cur_net, resolved_cfg)
    )
    base_net: DanKSv4Net | None = None
    if baseline_model is not None:
        base_net, _ = _resolve_deploy_model(
            baseline_model, model_config=resolved_cfg, device="cpu"
        )

    fable_ok = bool(
        run_fabledan
        and fabledan_assets_available(
            weights_path=fabledan_weights_path,
            source_dir=fabledan_source_dir,
        )
    )

    all_specs: list[_EvalPairSpec] = []
    matchup_list: list[str] = ["wild_vs_hco"]
    all_specs.extend(
        _build_eval_pair_specs(
            "wild_vs_hco",
            int(n_pairs),
            base_seed=base_seed,
            hco_avg_temperature=eff_hco_avg_temp,
        )
    )
    if fable_ok and hco_avg_model is not None:
        n_pwf = int(n_pairs if n_pairs_wild_fabledan is None else n_pairs_wild_fabledan)
        if n_pwf > 0:
            matchup_list.append("wild_vs_fabledan")
            all_specs.extend(
                _build_eval_pair_specs(
                    "wild_vs_fabledan",
                    n_pwf,
                    base_seed=base_seed,
                    hco_avg_temperature=eff_hco_avg_temp,
                )
            )
    if fable_ok:
        n_pf = int(n_pairs if n_pairs_fabledan is None else n_pairs_fabledan)
        if n_pf > 0:
            matchup_list.append("team_vs_fabledan")
            all_specs.extend(
                _build_eval_pair_specs(
                    "team_vs_fabledan",
                    n_pf,
                    base_seed=base_seed,
                    hco_avg_temperature=eff_hco_avg_temp,
                )
            )
    if base_net is not None:
        n_pb = int(n_pairs if n_pairs_baseline is None else n_pairs_baseline)
        if n_pb > 0:
            matchup_list.append("team_vs_baseline")
            all_specs.extend(
                _build_eval_pair_specs(
                    "team_vs_baseline",
                    n_pb,
                    base_seed=base_seed,
                    hco_avg_temperature=eff_hco_avg_temp,
                )
            )

    t_arena0 = time.perf_counter()
    raw_results: list[dict[str, Any]] = []
    shm_overflow_requests = 0
    shm_peak_overflow_n = 0
    uses_fabledan = any(m in ("team_vs_fabledan", "wild_vs_fabledan") for m in matchup_list)

    if not all_specs:
        raw_results = []
    elif eff_backend == "cpp_envpool":
        from DanKS_v4.rl.gpu_batch_runner import (
            GPUBatchRunner,
            SLOT_NAME_TO_ID,
            resolve_slot_id,
        )

        if (
            cpp_runner is not None
            and uses_fabledan
            and not bool(getattr(cpp_runner, "enable_fabledan", False))
        ):
            raise ValueError(
                "External cpp_runner has enable_fabledan=False, but Tier-1 eval requires FableDan matchups."
            )

        cpp = native_bridge.require_native_module()
        c2i = CARD_TO_IDX
        matchup_meta: dict[str, tuple[int, int, int, int]] = {
            "wild_vs_hco": (PARTNER_MODE_WILD, REGIME_WILD_HCO, OPP_BUCKET_HCO_WINNER, 0),
            "wild_vs_fabledan": (PARTNER_MODE_WILD, REGIME_WILD_FABLEDAN, OPP_BUCKET_FABLEDAN, 1),
            "team_vs_fabledan": (PARTNER_MODE_SELFPLAY, REGIME_SP_FABLEDAN, OPP_BUCKET_FABLEDAN, 1),
            "team_vs_baseline": (PARTNER_MODE_SELFPLAY, REGIME_SP_PFSP, OPP_BUCKET_PFSP_HIST, 0),
        }

        cpp_specs: list[dict[str, Any]] = []
        for pair_idx, spec in enumerate(all_specs):
            # Exact 108-card deal parity with V4GuandanEnv.reset(seed, level, first_player, seat_shift=0).
            _, eff_fp, seat_hands_eng, _ = generate_deterministic_deal(
                seed=spec.deal_seed,
                level=spec.level,
                first_player=spec.first_player,
                seat_shift=0,
            )
            dealt_u8 = np.empty((4, 27), dtype=np.uint8)
            for s_i in range(4):
                for k_i, card_s in enumerate(seat_hands_eng[s_i]):
                    dealt_u8[s_i, k_i] = c2i[normalize_card(card_s)]
            lvl_idx = NATURAL_RANKS.index(spec.level)
            p_mode, reg_id, opp_b, is_vac = matchup_meta[spec.matchup]

            for leg_idx in (0, 1):
                seat_pols = _resolve_tier1_seat_policies(spec.matchup, leg_idx, spec.hco_avg_temp)
                seat_slot_id = [
                    SLOT_NAME_TO_ID["fabledan" if kind == "fabledan" else mid]
                    for kind, mid, _ in seat_pols
                ]
                seat_temp = [float(temp) for _, _, temp in seat_pols]
                cpp_specs.append(
                    {
                        "episode_id": pair_idx * 2 + leg_idx,
                        "seed": (int(spec.deal_seed) * 2 + leg_idx) & 0xFFFFFFFFFFFFFFFF,
                        "level_opt": lvl_idx,
                        "fp_opt": int(eff_fp),
                        "seat_shift": 0,
                        "partner_mode": p_mode,
                        "regime_id": reg_id,
                        "opponent_bucket": opp_b,
                        "is_vaccine": is_vac,
                        "record_seat_mask": 0,
                        "pfsp_entry_idx": -1,
                        "seat_slot_id": seat_slot_id,
                        "seat_temp": seat_temp,
                        "dealt_hands": dealt_u8,
                    }
                )

        eval_slots: dict[str, dict[str, Tensor]] = {
            "v4_current": cur_net.deploy_state_dict(),
            "v4_hco_avg": avg_net.deploy_state_dict(),
            "v4_hco_winner": win_net.deploy_state_dict(),
        }
        if base_net is not None:
            eval_slots["v4_baseline"] = base_net.deploy_state_dict()

        runner_max_b = int(getattr(cpp_runner, "max_batch", 256)) if cpp_runner is not None else 256
        num_envs = max(1, min(256, runner_max_b, len(cpp_specs)))
        if cpp_num_threads is not None:
            eff_threads = max(1, int(cpp_num_threads))
        else:
            cpu_cnt = os.cpu_count() or 4
            default_t = (
                max(1, min(cpu_cnt - 2, 8))
                if os.name == "nt"
                else max(1, min(cpu_cnt - 1, 10))
            )
            eff_threads = max(1, min(default_t, len(cpp_specs)))

        owns_runner = cpp_runner is None
        saved_slot_weights: dict[int, dict[str, Tensor]] = {}
        mutated_sids: set[int] = set()
        if owns_runner:
            active_runner = GPUBatchRunner(
                model_config=resolved_cfg,
                initial_v4_slots=eval_slots,
                device=server_device,
                max_batch=max(64, num_envs),
                max_actions_per_batch=65536,
                enable_fabledan=uses_fabledan,
                fabledan_weights_path=fabledan_weights_path,
                fabledan_source_dir=fabledan_source_dir,
                amp_dtype=amp_dtype,
                allow_tf32=True,
                use_compile=False,
                seed=int(base_seed),
            )
        else:
            active_runner = cpp_runner
            v4_models = getattr(active_runner, "_v4_models", None)
            if isinstance(v4_models, Mapping):
                for slot_name in eval_slots:
                    sid = resolve_slot_id(slot_name)
                    if sid in v4_models and sid not in saved_slot_weights:
                        saved_slot_weights[sid] = {
                            k: v.detach().clone()
                            for k, v in v4_models[sid].state_dict().items()
                        }

        try:
            if not owns_runner:
                for slot_name, sd in eval_slots.items():
                    sid = resolve_slot_id(slot_name)
                    active_runner.update_slot_weights(slot_name, sd)
                    mutated_sids.add(sid)
            with cpp.VectorizedEnvPool(
                num_envs=num_envs,
                num_threads=eff_threads,
                max_actions_per_batch=65536,
            ) as pool:
                pool.start_episodes(cpp_specs)
                runner_stats = active_runner.run_pool(
                    pool,
                    min_batch=min(64, num_envs),
                    max_wait_us=300,
                )
                _, cpp_summaries = pool.drain_completed_rollout()
        finally:
            if owns_runner:
                active_runner.close()
            else:
                for sid in mutated_sids:
                    orig_sd = saved_slot_weights.get(sid)
                    if orig_sd is not None:
                        active_runner.update_slot_weights(sid, orig_sd)

        shm_overflow_requests = int(runner_stats.get("overflow_retries", 0))
        shm_peak_overflow_n = int(runner_stats.get("peak_overflow_n", 0))

        by_pair: dict[int, dict[int, dict[str, Any]]] = {}
        for cs in cpp_summaries:
            ep_id = int(cs["episode_id"])
            pair_idx = ep_id // 2
            leg_idx = ep_id % 2
            by_pair.setdefault(pair_idx, {})[leg_idx] = cs

        if len(cpp_summaries) != 2 * len(all_specs) or len(by_pair) != len(all_specs):
            raise RuntimeError(
                f"Tier-1 C++ EnvPool completed {len(cpp_summaries)} legs across {len(by_pair)} pairs, "
                f"expected {2 * len(all_specs)} legs across {len(all_specs)} pairs"
            )

        for pair_idx, spec in enumerate(all_specs):
            legs = by_pair.get(pair_idx)
            if legs is None or 0 not in legs or 1 not in legs:
                raise RuntimeError(
                    f"Tier-1 C++ EnvPool missing mirrored leg(s) for pair_idx={pair_idx}, "
                    f"matchup={spec.matchup!r}"
                )
            leg_beans: list[int] = []
            leg_norms: list[float] = []
            leg_wins: list[float] = []
            leg_steps: list[int] = []
            for leg_idx in (0, 1):
                cs = legs[leg_idx]
                cand_team = leg_idx
                cand_ref_seat = 0 if cand_team == 0 else 1
                leg_beans.append(int(cs["bean_mult"][cand_ref_seat]))
                leg_norms.append(float(cs["reward_norm"][cand_ref_seat]))
                leg_wins.append(1.0 if int(cs["winner_team"]) == cand_team else 0.0)
                leg_steps.append(int(cs["steps"]))
            raw_results.append(
                {
                    "matchup": spec.matchup,
                    "pair_id": spec.pair_id,
                    "leg_beans": (leg_beans[0], leg_beans[1]),
                    "leg_norms": (leg_norms[0], leg_norms[1]),
                    "leg_wins": (leg_wins[0], leg_wins[1]),
                    "leg_steps": (leg_steps[0], leg_steps[1]),
                }
            )
    elif eff_backend == "shm_gpu":
        models_srv: dict[str, Any] = {
            "v4_current": cur_net,
            "v4_hco_avg": avg_net,
            "v4_hco_winner": win_net,
        }
        if base_net is not None:
            models_srv["v4_baseline"] = base_net
        n_w = max(1, min(int(num_workers), len(all_specs)))
        ctx = mp.get_context("spawn")
        shards: list[list[_EvalPairSpec]] = [[] for _ in range(n_w)]
        for idx, spec in enumerate(all_specs):
            shards[idx % n_w].append(spec)

        with SHMInferenceServer(
            models_srv,
            num_workers=n_w,
            max_shm_n=int(max_shm_n),
            device=server_device,
            max_batch_wait_ms=1.5,
            seed=base_seed,
        ) as srv:
            procs: list[Any] = []
            conns: list[Any] = []
            failed = False
            try:
                for w in range(n_w):
                    p_conn, c_conn = ctx.Pipe(duplex=False)
                    conns.append(p_conn)
                    try:
                        p = ctx.Process(
                            target=_tier1_shm_worker_main,
                            args=(
                                srv.get_worker_config(w),
                                shards[w],
                                fabledan_weights_path,
                                fabledan_source_dir,
                                c_conn,
                            ),
                        )
                        p.start()
                        procs.append(p)
                    finally:
                        try:
                            c_conn.close()
                        except OSError:
                            pass
                srv.close_local_worker_conns()

                for w, conn in enumerate(conns):
                    tag, payload = conn.recv()
                    if tag != "OK":
                        failed = True
                        raise RuntimeError(f"Tier-1 SHM eval worker {w} failed:\n{payload}")
                    raw_results.extend(payload)
                shm_s = srv.get_stats()
                shm_overflow_requests = int(shm_s.get("overflow_requests", 0))
                shm_peak_overflow_n = int(shm_s.get("peak_overflow_n", 0))
            except BaseException:
                failed = True
                raise
            finally:
                for conn in conns:
                    try:
                        conn.close()
                    except OSError:
                        pass
                srv.close_local_worker_conns()

                if failed:
                    for p in procs:
                        if p.is_alive():
                            try:
                                p.terminate()
                            except OSError:
                                pass
                    term_deadline = time.monotonic() + 5.0
                    for p in procs:
                        rem = max(0.0, term_deadline - time.monotonic())
                        p.join(timeout=rem)
                else:
                    join_deadline = time.monotonic() + 15.0
                    for p in procs:
                        rem = max(0.0, join_deadline - time.monotonic())
                        p.join(timeout=rem)
                    survivors = [p for p in procs if p.is_alive()]
                    for p in survivors:
                        try:
                            p.terminate()
                        except OSError:
                            pass
                    if survivors:
                        term_deadline = time.monotonic() + 5.0
                        for p in survivors:
                            rem = max(0.0, term_deadline - time.monotonic())
                            p.join(timeout=rem)
    elif int(num_workers) <= 1 or len(all_specs) <= 1:
        models_local: dict[str, DanKSv4Net] = {
            "v4_current": cur_net,
            "v4_hco_avg": avg_net,
            "v4_hco_winner": win_net,
        }
        if base_net is not None:
            models_local["v4_baseline"] = base_net
        fable_agent = (
            V4FableDanAgent(
                weights_path=fabledan_weights_path,
                source_dir=fabledan_source_dir,
                backend="auto",
            )
            if uses_fabledan
            else None
        )

        def _infer_local(
            model_id: str,
            s: np.ndarray,
            h: np.ndarray,
            a: np.ndarray,
            temp: float,
            seed: int | None,
        ) -> Any:
            gen = None
            if seed is not None and temp > 0.0:
                gen = torch.Generator(device="cpu")
                gen.manual_seed(int(seed))
            with torch.inference_mode():
                return models_local[model_id].act_single_step(
                    s,
                    h,
                    a,
                    temperature=temp,
                    compute_v_pub_if_singleton=False,
                    generator=gen,
                )

        for spec in all_specs:
            raw_results.append(
                _play_tier1_mirrored_pair(
                    spec, infer_v4_fn=_infer_local, fabledan_agent=fable_agent
                )
            )
    else:
        import tempfile

        n_w = min(int(num_workers), len(all_specs))
        ctx = mp.get_context("spawn")
        with tempfile.TemporaryDirectory(prefix="danks_v4_t1_eval_") as tmpdir:
            td = Path(tmpdir)
            paths: dict[str, str] = {}
            cur_net.export_deploy_checkpoint(td / "v4_current.pt")
            paths["v4_current"] = str(td / "v4_current.pt")
            avg_net.export_deploy_checkpoint(td / "v4_hco_avg.pt")
            paths["v4_hco_avg"] = str(td / "v4_hco_avg.pt")
            win_net.export_deploy_checkpoint(td / "v4_hco_winner.pt")
            paths["v4_hco_winner"] = str(td / "v4_hco_winner.pt")
            if base_net is not None:
                base_net.export_deploy_checkpoint(td / "v4_baseline.pt")
                paths["v4_baseline"] = str(td / "v4_baseline.pt")

            with ProcessPoolExecutor(
                max_workers=n_w,
                mp_context=ctx,
                initializer=_init_tier1_cpu_worker,
                initargs=(
                    resolved_cfg.to_dict(),
                    paths,
                    fabledan_weights_path,
                    fabledan_source_dir,
                    uses_fabledan,
                ),
            ) as pool:
                raw_results = list(pool.map(_run_tier1_cpu_worker_pair, all_specs))

    arena_wall_s = time.perf_counter() - t_arena0

    report: dict[str, Any] = {
        "tier": 1,
        "uses_newret": False,
        "eval_backend": eff_backend,
        "base_seed": int(base_seed),
        "hco_avg_temperature": eff_hco_avg_temp,
        "arena_wall_s": float(arena_wall_s),
        "shm_overflow_requests": int(shm_overflow_requests),
        "shm_peak_overflow_n": int(shm_peak_overflow_n),
    }

    for m_name in ("wild_vs_hco", "wild_vs_fabledan", "team_vs_fabledan", "team_vs_baseline"):
        m_rows = [r for r in raw_results if r["matchup"] == m_name]
        if m_rows:
            report[m_name] = _aggregate_matchup_pairs(
                m_rows,
                wall_time_s=arena_wall_s,
                bootstrap_B=bootstrap_B,
                bootstrap_seed=base_seed + _MATCHUP_SEED_OFFSETS[m_name],
            )
        else:
            report[m_name] = None

    if run_canary_9 and Path(canary_path).is_file():
        report["canary_9"] = evaluate_canary_9(
            cur_net, canary_path=canary_path, device="cpu"
        )
    else:
        report["canary_9"] = None

    if run_blind:
        blind_res: dict[str, Any] = {}
        try:
            from DanKS_v4.training.supervised_trainer import evaluate_blind_dataset

            blind_net = DanKSv4Net(resolved_cfg, deploy_only=True)
            blind_net.load_state_dict(cur_net.deploy_state_dict(), strict=True)
            blind_net.eval()
            srv_dev_s = str(server_device).strip().lower()
            if srv_dev_s.startswith("cuda"):
                blind_dev = srv_dev_s
            elif srv_dev_s == "auto" and torch.cuda.is_available():
                blind_dev = "cuda"
            else:
                blind_dev = "cpu"

            data_dir = Path(__file__).resolve().parents[2] / "data_clean"
            manifest_kw: dict[str, Any] = {}
            if blind_manifest_path and Path(blind_manifest_path).is_file():
                manifest_kw["manifest_path"] = Path(blind_manifest_path)
            else:
                search_dirs: list[Path] = []
                if blind_jsonl_path:
                    search_dirs.append(Path(blind_jsonl_path).parent)
                search_dirs.append(data_dir)
                for sdir in search_dirs:
                    for m_name in ("data_manifest.json", "split_manifest.json"):
                        cand_m = sdir / m_name
                        if cand_m.is_file():
                            manifest_kw["manifest_path"] = cand_m
                            break
                    if "manifest_path" in manifest_kw:
                        break

            primary_res: dict[str, Any] | None = None
            if blind_jsonl_path and Path(blind_jsonl_path).is_file():
                bp = Path(blind_jsonl_path)
                primary_res = evaluate_blind_dataset(
                    blind_net, bp, device=blind_dev, **manifest_kw
                )
                blind_res["primary"] = primary_res
                if "47" in bp.name:
                    blind_res["blind_47"] = primary_res
                elif "100" in bp.name:
                    blind_res["blind_100"] = primary_res
            else:
                b47 = Path(blind_47_path) if blind_47_path else (data_dir / "room_blind_test_47.jsonl")
                b100 = Path(blind_100_path) if blind_100_path else (data_dir / "room_blind_test_100.jsonl")
                if b47.is_file():
                    blind_res["blind_47"] = evaluate_blind_dataset(
                        blind_net, b47, device=blind_dev, **manifest_kw
                    )
                if b100.is_file():
                    blind_res["blind_100"] = evaluate_blind_dataset(
                        blind_net, b100, device=blind_dev, **manifest_kw
                    )
                primary_res = blind_res.get("blind_47") or blind_res.get("blind_100")
                if primary_res is not None:
                    blind_res["primary"] = primary_res

            if primary_res is not None:
                beh_m = (primary_res.get("behavioral_alignment") or {}).get("model") or {}
                blind_res["blind_top1_acc"] = float(primary_res["multi_choice_top1_acc"])
                blind_res["blind_nll"] = float(primary_res["multi_choice_nll"])
                blind_res["blind_ece"] = float(primary_res["ece_15bin"])
                blind_res["blind_bomb_rate"] = float(beh_m.get("bomb_rate", 0.0))
                blind_res["blind_pass_rate"] = float(beh_m.get("pass_rate", 0.0))
                blind_res["blind_sf_rate"] = float(beh_m.get("sf_rate", 0.0))
            blind_res["available"] = primary_res is not None
        except ImportError as exc:
            blind_res = {
                "available": False,
                "reason": f"DanKS_v4.training.supervised_trainer unavailable: {exc}",
            }
        report["blind_eval"] = blind_res

    report["total_wall_s"] = float(time.perf_counter() - t_total0)
    return report


# ---------------------------------------------------------------------------
# Tier 2 — Strictly Offline Local-CPU v4 vs (v3 + NewRet-v3) Promotion Arena
# ---------------------------------------------------------------------------


def is_colab_gpu_environment() -> bool:
    """Detect Google Colab GPU runtime where slow CPU NewRet-v3 duels are forbidden."""
    if os.environ.get("COLAB_GPU") or os.environ.get("COLAB_RELEASE_TAG"):
        return True
    if Path("/content").is_dir() and torch.cuda.is_available():
        return True
    return False


_T2_STATE: dict[str, Any] = {}


def _init_tier2_local_worker(
    v4_ckpt: str,
    v3_ckpt: str,
    v3_root: str,
    max_partitions: int,
    budget_sec: float,
) -> None:
    for k in _SINGLE_THREAD_ENV_VARS:
        os.environ[k] = "1"
    torch.set_num_threads(1)

    if v3_root not in sys.path:
        sys.path.insert(0, v3_root)

    # Strictly lazy v3 import (ONLY reached inside local CPU Tier-2 promotion duel).
    from DanKS.retrieval.budget import RetrievalBudget
    from DanKS.retrieval.ranker import StructuralCandidateRanker
    from DanKS.training.model import build_selector_from_checkpoint

    v4_net, _ = _resolve_deploy_model(v4_ckpt, device="cpu")
    v3_payload = torch.load(v3_ckpt, map_location="cpu", weights_only=True)
    v3_net = build_selector_from_checkpoint(v3_payload, device="cpu").eval()

    _T2_STATE.clear()
    _T2_STATE["v4"] = v4_net
    _T2_STATE["v3"] = v3_net
    _T2_STATE["ranker"] = StructuralCandidateRanker(max_partitions=int(max_partitions))
    _T2_STATE["budget"] = RetrievalBudget.realtime(float(budget_sec))
    gc.collect()
    gc.freeze()


def _run_tier2_v3_pair(args: tuple[int, int]) -> dict[str, Any]:
    pair_id, base_seed = args
    from DanKS.retrieval.context import build_context
    from DanKS.training.cloud_stage2_hco import _select_action
    from DanKS.training.env_adapter import (
        PlayObservation,
        engine_hand_v3,
        engine_legal_actions,
        match_engine_action_index,
    )
    from DanKS.training.featurizer import IncrementalHistoryFeaturizer

    v4_net: DanKSv4Net = _T2_STATE["v4"]
    v3_net = _T2_STATE["v3"]
    ranker = _T2_STATE["ranker"]
    budget = _T2_STATE["budget"]

    deal_seed = int(base_seed) + _MATCHUP_SEED_OFFSETS["tier2_v4_vs_v3"] + pair_id * 997 + 17
    lvl = NATURAL_RANKS[pair_id % len(NATURAL_RANKS)]
    fp = pair_id % 4
    rng = np.random.default_rng(deal_seed + 31)

    leg_beans: list[int] = []
    leg_norms: list[float] = []
    leg_wins: list[float] = []
    leg_steps: list[int] = []

    for leg_idx in (0, 1):
        ranker.partitioner.clear_cache()
        env = V4GuandanEnv()
        env.reset(seed=deal_seed, level=lvl, first_player=fp, seat_shift=0)
        v4_team = leg_idx
        hist_feat = IncrementalHistoryFeaturizer()
        hist_feat.reset()
        played_cards_flat: list[str] = []
        v3_history: list[dict[str, Any]] = []

        done = False
        outcome = None
        while not done:
            assert env.game is not None
            seat = env.current_seat
            if seat % 2 == v4_team:
                obs = env.get_observation(recording=False)
                canon = obs.canonical_actions
                if len(canon) == 1:
                    chosen_c = canon[0]
                else:
                    assert obs.state_vec is not None
                    assert obs.history_mat is not None
                    assert obs.action_mat is not None
                    with torch.inference_mode():
                        res = v4_net.act_single_step(
                            obs.state_vec,
                            obs.history_mat,
                            obs.action_mat,
                            temperature=0.0,
                            compute_v_pub_if_singleton=False,
                        )
                    chosen_c = canon[res.chosen_idx]
                eng_idx = chosen_c.engine_index
                played_kind, played_rank, played_cards = chosen_c.kind, chosen_c.rank, list(chosen_c.cards)
            else:
                legal_v3 = engine_legal_actions(env.game)
                hand_v3 = engine_hand_v3(env.game, seat)
                trick = env.current_trick
                pub_rel = [env.public_counts[(seat + off) % 4] for off in range(4)]
                # Exact parity with GuandanTrainingEnv.observe() (no known_hand_cards; history_my_seat=seat).
                ctx = build_context(
                    {
                        "my_seat": seat,
                        "history_my_seat": seat,
                        "curRank": lvl,
                        "public_counts": pub_rel,
                        "current_kind": "Lead" if trick.is_free_lead else trick.kind,
                        "current_rank": None if trick.is_free_lead else trick.rank,
                        "current_size": 0 if trick.is_free_lead else trick.size,
                        "last_player": None if trick.is_free_lead else trick.last_player,
                        "played_cards": list(played_cards_flat),
                        "history": v3_history,
                    }
                )
                v3_obs = PlayObservation(
                    seat=seat,
                    level=lvl,
                    hand=hand_v3,
                    legal_actions=legal_v3,
                    context=ctx,
                    history=hist_feat.features(v3_history, my_seat=seat),
                    tribute_kind="none",
                    round_index=0,
                    step_index=env.step_count,
                )
                act_v3, _ = _select_action(
                    v3_net, ranker, budget, v3_obs, legacy_v2=False, top_p=0.0, rng=rng
                )
                eng_idx = match_engine_action_index(act_v3, legal_v3)
                played_kind, played_rank, played_cards = act_v3.kind, act_v3.rank, list(act_v3.cards)

            done, outcome = env.step(eng_idx)
            if played_cards:
                played_cards_flat.extend(played_cards)
            v3_history.append(
                {
                    "pos": seat,
                    "kind": played_kind,
                    "rank": played_rank,
                    "cards": played_cards,
                }
            )

        assert outcome is not None
        ref_seat = 0 if v4_team == 0 else 1
        leg_beans.append(int(outcome.bean_mult_by_seat[ref_seat]))
        leg_norms.append(float(outcome.reward_norm_by_seat[ref_seat]))
        leg_wins.append(1.0 if outcome.winner_team == v4_team else 0.0)
        leg_steps.append(outcome.steps)

    return {
        "matchup": "tier2_v4_vs_v3",
        "pair_id": pair_id,
        "leg_beans": (leg_beans[0], leg_beans[1]),
        "leg_norms": (leg_norms[0], leg_norms[1]),
        "leg_wins": (leg_wins[0], leg_wins[1]),
        "leg_steps": (leg_steps[0], leg_steps[1]),
    }


def run_tier2_local_v3_duel(
    *,
    v4_deploy_ckpt: str | Path,
    v3_ckpt: str | Path,
    n_pairs: int = 1000,
    num_workers: int = 8,
    base_seed: int = EVAL_BASE_SEED,
    max_partitions: int = 24,
    budget_sec: float = 0.20,
    bootstrap_B: int = 2000,
    allow_colab_override: bool = False,
) -> dict[str, Any]:
    """Strictly offline local-CPU promotion duel: ``2 x v4`` vs ``2 x (v3 + NewRet-v3)``.

    HARD ANTI-BURN GUARD: refuses to run on Colab GPU unless ``allow_colab_override=True``.
    """
    if is_colab_gpu_environment() and not allow_colab_override:
        raise RuntimeError(
            "REFUSED: Tier-2 NewRet-v3 duel is forbidden on Colab GPU! "
            "Run offline on local multi-core CPU."
        )

    v4_path = Path(v4_deploy_ckpt).resolve()
    v3_path = Path(v3_ckpt).resolve()
    if not v4_path.is_file():
        raise FileNotFoundError(f"v4 deploy checkpoint not found: {v4_path}")
    if not v3_path.is_file():
        raise FileNotFoundError(f"v3 checkpoint not found: {v3_path}")

    repo_root = Path(__file__).resolve().parents[4]
    v3_root = repo_root / "versions" / "v3"
    if not (v3_root / "DanKS").is_dir():
        raise FileNotFoundError(f"versions/v3/DanKS not found under {v3_root}")

    t0 = time.perf_counter()
    jobs = [(pid, int(base_seed)) for pid in range(int(n_pairs))]
    if int(num_workers) <= 0:
        _init_tier2_local_worker(
            str(v4_path), str(v3_path), str(v3_root), int(max_partitions), float(budget_sec)
        )
        raw_results = [_run_tier2_v3_pair(j) for j in jobs]
    else:
        n_w = max(1, min(int(num_workers), len(jobs)))
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=n_w,
            mp_context=ctx,
            initializer=_init_tier2_local_worker,
            initargs=(
                str(v4_path),
                str(v3_path),
                str(v3_root),
                int(max_partitions),
                float(budget_sec),
            ),
        ) as pool:
            raw_results = list(pool.map(_run_tier2_v3_pair, jobs))

    wall_s = time.perf_counter() - t0
    summary = _aggregate_matchup_pairs(
        raw_results,
        wall_time_s=wall_s,
        bootstrap_B=bootstrap_B,
        bootstrap_seed=int(base_seed) + _MATCHUP_SEED_OFFSETS["tier2_v4_vs_v3"],
    )
    return {
        "tier": 2,
        "uses_newret": True,
        "v4_deploy_ckpt": str(v4_path),
        "v3_ckpt": str(v3_path),
        "base_seed": int(base_seed),
        "duel": summary,
    }


__all__ = [
    "DEFAULT_HCO_AVG_TEMPERATURE",
    "EVAL_BASE_SEED",
    "evaluate_canary_9",
    "is_colab_gpu_environment",
    "paired_bootstrap_ci",
    "run_tier1_online_eval",
    "run_tier2_local_v3_duel",
]
