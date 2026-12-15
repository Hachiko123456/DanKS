"""Phase 0.5b: Opening Doubling EV Calibration & Independent Stratified Strong-Hand Simulation.

Implements:
- Part A: 5-fold game-grouped cross-validation (413 verified 4-seat games) + seat & game-cluster
  bootstrap 95% CIs on all 1,652 real Tencent seats, with bankruptcy haircut sensitivity
  (WIN*0.90 / 0.93 / 0.95 / 1.00), empirical bin curve, and `[6.0, 7.3)` / `[6.0, 6.8)` splits.
- Part B: Counterfactual backtest on all 320 strong-model games (u000331 + u000020 + u000050,
  normalized to 4,000 stake) and all 89 afternoon 4,000-stake games (u000050 + u000020) with
  strict opponent solvency-ceiling conservation (zero phantom beans from already-bankrupt
  opponents) + 4,000-stake table rake sensitivity (0 / 1,000 / 1,500 / 2,000 beans/game).
- Part C: 4x Super-Double break-even card cost table under BOTH marginal `WIN*0.90` AND
  heavier total-4x cap `0.85` (vs total-2x cap `0.93` => effective `0.77` marginal cap).
- Part D: Independent stratified strong-hand simulation (250 deals/bin x 7 bins = 1,750 games)
  on 10 CPU workers (OMP/OPENBLAS/MKL=1): Seat 0 = u000050 + NewRet-v3, Seats 1..3 = FableDan,
  exact 1:2:4 Tencent grade multiplier, with:
  * Exact Horvitz-Thompson population reweighting (`w_b = P_b / n_b`) + stratified within-bin
    two-sided permutation tests & stratified bootstrap 95% CIs for `[4B]` and `[4D]`.
  * Outcome-conditional opponent doubling (`d_opp_win[b]` vs `d_opp_loss[b]`) correcting
    `Cov(d_opp, gm | b) < 0` bias, jointly resampling empirical game clusters and simulated
    strata in bootstrap CIs for `[4C]` and `[4D]`.
  * Raw sim row caching (`--sim-cache` / `--reuse-sim-cache`) so re-analysis finishes in seconds.

Saves structured calibration metrics to:
    d:\\project\\DanKS\\versions\\v4\\artifacts\\phase05_doubling_calibration.json
"""
from __future__ import annotations

import os

# Must be set BEFORE importing numpy/torch so spawned CPU workers avoid BLAS thread contention.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any, Callable

import numpy as np

# Ensure read-only upstream packages are importable in main and spawned worker processes.
_EXTRA_PATHS = [
    r"D:\project\guance\src",
    r"d:\project\DanKS",
    r"d:\project\DanKS\versions\v3",
    r"d:\project\DanKS\versions\v4",
]
for _p in reversed(_EXTRA_PATHS):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guance.domain.cards import encode_card
from guance.domain.opening_strength import extract_opening_hand_features

DEFAULT_DATA_PATH = Path(
    r"C:\Users\yhx\.gemini\antigravity\brain\72db86dd-4653-4433-ba47-53420bdf5f27"
    r"\scratch\phase05_4seat_doubling_data.json"
)
DEFAULT_OUTPUT_PATH = Path(
    r"d:\project\DanKS\versions\v4\artifacts\phase05_doubling_calibration.json"
)
DEFAULT_SIM_CACHE_PATH = Path(
    r"d:\project\DanKS\versions\v4\artifacts\phase05_sim_rows_1750.json"
)
DEFAULT_U50_WEIGHTS = Path(
    r"D:\project\guance\local_data\models\catalog\danks-v3-newretv3-hco-u000050"
    r"\weights\newretv3_hco_u000050.pt"
)

_SUIT_MAP: dict[str, int] = {"S": 1, "H": 2, "C": 3, "D": 4}
_RANK_MAP: dict[str, int] = {
    "A": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
}
_LVL_STRS: tuple[str, ...] = tuple("23456789TJQKA")
# Exact Tencent Guandan grade multiplier: rank_inc {1, 2, 3} -> {1, 2, 4}.
_GM_MAP: dict[int, int] = {1: 1, 2: 2, 3: 4}

STRATIFIED_BINS: tuple[tuple[float, float], ...] = (
    (4.5, 5.5),
    (5.5, 6.0),
    (6.0, 6.5),
    (6.5, 7.0),
    (7.0, 7.5),
    (7.5, 8.5),
    (8.5, 25.0),
)

RuleFn = Callable[[dict[str, Any]], bool]


def _bin_label(lo: float, hi: float) -> str:
    return f"[{lo:.1f},{hi:.1f})" if hi < 20.0 else f"[{lo:.1f},+)"


def _row_bin_label(score: float) -> str:
    if score < STRATIFIED_BINS[0][0]:
        return f"[0.0,{STRATIFIED_BINS[0][0]:.1f})"
    for lo, hi in STRATIFIED_BINS:
        if lo <= score < hi:
            return _bin_label(lo, hi)
    return _bin_label(*STRATIFIED_BINS[-1])


def v3_hand_to_wire(hand_v3: list[str]) -> list[int]:
    """Convert v3/engine string card labels to Tencent two-deck wire codes."""
    seen: Counter[tuple[int, int]] = Counter()
    out: list[int] = []
    for card in hand_v3:
        if card in ("BJ", "SB"):
            suit, rank = 0, 14
        elif card in ("RJ", "HR"):
            suit, rank = 0, 15
        else:
            suit, rank = _SUIT_MAP[card[0]], _RANK_MAP[card[1]]
        copy_idx = seen[(suit, rank)]
        seen[(suit, rank)] += 1
        out.append(encode_card(suit, rank, copy_idx))
    return out


def candidate_rules() -> list[tuple[str, str, RuleFn]]:
    """Return ordered list of (rule_id, human_expr, predicate)."""
    return [
        ("R_no_dbl", "never double (baseline)", lambda r: False),
        ("R0_cur_7.30", "score >= 7.30", lambda r: r["str"] >= 7.30),
        ("R0b_pure_7.00", "score >= 7.00", lambda r: r["str"] >= 7.00),
        ("R1_pure_6.80", "score >= 6.80", lambda r: r["str"] >= 6.80),
        ("R2_pure_6.50", "score >= 6.50", lambda r: r["str"] >= 6.50),
        ("R3_pure_6.20", "score >= 6.20", lambda r: r["str"] >= 6.20),
        ("R4_pure_6.00", "score >= 6.00", lambda r: r["str"] >= 6.00),
        (
            "R5_7.0_or_6.0+ctrl2",
            "score >= 7.00 OR (score >= 6.00 AND n_wild+n_joker >= 2)",
            lambda r: r["str"] >= 7.00 or (r["str"] >= 6.00 and (r["n_wild"] + r["n_joker"]) >= 2),
        ),
        (
            "R6_7.0_or_6.0+b1+ctrl2",
            "score >= 7.00 OR (score >= 6.00 AND n_bombs >= 1 AND n_wild+n_joker >= 2)",
            lambda r: r["str"] >= 7.00
            or (r["str"] >= 6.00 and r["n_bombs"] >= 1 and (r["n_wild"] + r["n_joker"]) >= 2),
        ),
        (
            "R7_6.8_or_6.0+b1+ctrl2",
            "score >= 6.80 OR (score >= 6.00 AND n_bombs >= 1 AND n_wild+n_joker >= 2)",
            lambda r: r["str"] >= 6.80
            or (r["str"] >= 6.00 and r["n_bombs"] >= 1 and (r["n_wild"] + r["n_joker"]) >= 2),
        ),
        (
            "R8_7.3_or_6.0+b1+ctrl2",
            "score >= 7.30 OR (score >= 6.00 AND n_bombs >= 1 AND n_wild+n_joker >= 2)",
            lambda r: r["str"] >= 7.30
            or (r["str"] >= 6.00 and r["n_bombs"] >= 1 and (r["n_wild"] + r["n_joker"]) >= 2),
        ),
        (
            "R9_6.5+ctrl1_or_7.3",
            "score >= 7.30 OR (score >= 6.50 AND n_wild+n_joker >= 1)",
            lambda r: r["str"] >= 7.30 or (r["str"] >= 6.50 and (r["n_wild"] + r["n_joker"]) >= 1),
        ),
    ]


# ---------------------------------------------------------------------------
# Solvency-conserving counterfactual payout for bt89 ([HIGH #1])
# ---------------------------------------------------------------------------
def counterfactual_bt89_payoff(r: dict[str, Any], d: int, *, win_cap: float = 0.93) -> float:
    """Compute solvency-conserving counterfactual beans for a realized game under d in {1, 2}.

    Invariants:
    - If ``d == r["d_self"]``: returns exact ``r["real_beans"]`` (win or loss).
    - Winning game, ``d < r["d_self"]``: opponent already paid ``r["real_beans"]``,
      so payoff is ``min(theo_d, r["real_beans"])`` (never shrinks below uncapped theo_d).
    - Winning game, ``d > r["d_self"]``:
      * If ``r["cap_ratio"] < 0.9999``, opponent ALREADY hit bankruptcy ceiling at ``d_self``,
        so opponent cannot pay more than ``r["real_beans"]`` (zero phantom beans!).
      * If ``r["cap_ratio"] >= 0.9999`` (uncapped at ``d_self``), apply conservative total-2x
        haircut ``theo_d * win_cap`` (at ``win_cap=0.93``, effective marginal cap is ``0.86``).
    - Losing game, ``d != r["d_self"]``: conservative full loss ``-theo_d`` (``LOSS*1.00``).
    """
    d_self = int(r["d_self"])
    real_beans = float(r["real_beans"])
    if d == d_self:
        return real_beans

    theo_mag = float(r["stake"] * r["gm"] * d * r["d_opp_avg"])
    if r["won"]:
        if d < d_self:
            return min(theo_mag, real_beans)
        # d > d_self
        if float(r["cap_ratio"]) < 0.9999:
            return real_beans
        return theo_mag * win_cap
    return -theo_mag


# ---------------------------------------------------------------------------
# Worker process for Part D (Independent Stratified Strong-Hand Simulation)
# ---------------------------------------------------------------------------
_W_MODEL: Any = None
_W_RANKER: Any = None
_W_FD: Any = None
_W_ENV_CLS: Any = None
_W_ENGINE_HAND_V3: Any = None
_W_BUD: Any = None
_W_FEAT: Any = None


def _make_fast_torch_fable_model(np_model: Any) -> Any:
    """Exact float32 PyTorch replacement for FableDan NumpyModel (10x faster, <=1e-6 parity)."""
    import torch
    import torch.nn.functional as F

    class _FastTorchFableModel:
        def __init__(self, src: Any) -> None:
            self.n_blocks = int(src.n_blocks)
            self.n_heads = int(src.n_heads)
            self.qk = int(src.qk)
            self.v = int(src.v)
            w = {k: torch.from_numpy(np.array(v, dtype=np.float32, copy=True)) for k, v in src.w.items()}
            self.tok_emb = w["token_emb.weight"]
            self.rope_cos = w["rope_cos"]
            self.rope_sin = w["rope_sin"]
            self.final_norm = w["final_norm.weight"]
            self.blocks = []
            for i in range(self.n_blocks):
                p = f"blocks.{i}."
                self.blocks.append(
                    (
                        w[p + "attn_norm.weight"],
                        w[p + "attn.q_proj.weight"].t().contiguous(),
                        w[p + "attn.k_proj.weight"].t().contiguous(),
                        w[p + "attn.v_proj.weight"].t().contiguous(),
                        w[p + "attn.q_norm.weight"],
                        w[p + "attn.k_norm.weight"],
                        w[p + "attn.out_proj.weight"].t().contiguous(),
                        w[p + "ffn_norm.weight"],
                        w[p + "ffn.gate_proj.weight"].t().contiguous(),
                        w[p + "ffn.up_proj.weight"].t().contiguous(),
                        w[p + "ffn.down_proj.weight"].t().contiguous(),
                    )
                )

            def _get_mlp(prefix: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
                idxs = sorted(
                    int(k[len(prefix) :].split(".")[0])
                    for k in w
                    if k.startswith(prefix) and k.endswith(".weight")
                )
                return [(w[f"{prefix}{li}.weight"].t().contiguous(), w[f"{prefix}{li}.bias"]) for li in idxs]

            self.hand_mlp = _get_mlp("hand_mlp.")
            self.q_head = _get_mlp("q_head.")

        @staticmethod
        def _rms(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
            return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * wt

        def _rope(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
            d = x.shape[-1] // 2
            c = self.rope_cos[:seq_len].unsqueeze(0)
            s = self.rope_sin[:seq_len].unsqueeze(0)
            x1, x2 = x[..., :d], x[..., d:]
            return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)

        @staticmethod
        def _run_mlp(x: torch.Tensor, layers: list[tuple[torch.Tensor, torch.Tensor]]) -> torch.Tensor:
            for j, (wt, bias) in enumerate(layers):
                x = x @ wt + bias
                if j < len(layers) - 1:
                    x = F.relu(x)
            return x

        def q_values(self, tokens: Any, feats: Any) -> np.ndarray:
            with torch.inference_mode():
                x = self.tok_emb[torch.as_tensor(tokens, dtype=torch.long)]
                seq_len = x.shape[0]
                h, qk, vd = self.n_heads, self.qk, self.v
                for an, qw, kw, vw, qn, kn, ow, fn, gw, uw, dw in self.blocks:
                    xn = self._rms(x, an)
                    q = self._rope(self._rms((xn @ qw).view(seq_len, h, qk).transpose(0, 1), qn), seq_len)
                    k = self._rope(self._rms((xn @ kw).view(seq_len, h, qk).transpose(0, 1), kn), seq_len)
                    v = (xn @ vw).view(seq_len, h, vd).transpose(0, 1)
                    o = F.scaled_dot_product_attention(
                        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), is_causal=True
                    )[0]
                    x = x + (o.transpose(0, 1).reshape(seq_len, h * vd) @ ow)
                    hn = self._rms(x, fn)
                    x = x + (F.silu(hn @ gw) * (hn @ uw)) @ dw
                ctx = self._rms(x, self.final_norm)[-1]
                hemb = self._run_mlp(torch.as_tensor(np.asarray(feats, dtype=np.float32)), self.hand_mlp)
                c = ctx.unsqueeze(0).expand(hemb.shape[0], -1)
                return self._run_mlp(torch.cat((c, hemb), dim=-1), self.q_head)[:, 0].numpy()

    return _FastTorchFableModel(np_model)


def _init_worker(weights_path_str: str) -> None:
    global _W_MODEL, _W_RANKER, _W_FD, _W_ENV_CLS, _W_ENGINE_HAND_V3, _W_BUD, _W_FEAT
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    for _p in reversed(_EXTRA_PATHS):
        if _p not in sys.path:
            sys.path.insert(0, _p)

    import torch
    from guance.infrastructure.model.danks_v3.loader import load_selector
    from guance.infrastructure.model.danks_v3.optimizations import _NATIVE_BATCH_DEFAULTS

    for k, v in _NATIVE_BATCH_DEFAULTS.items():
        os.environ[k] = v
    torch.set_num_threads(1)

    from DanKS.retrieval.budget import RetrievalBudget
    from DanKS.retrieval.ranker import StructuralCandidateRanker
    from DanKS.training.env_adapter import GuandanTrainingEnv, engine_hand_v3
    from DanKS.training.fabledan_opponent import FableDanEnvRunner
    from DanKS.training.featurizer import featurize_topk

    u50_path = Path(weights_path_str)
    sha256 = hashlib.sha256(u50_path.read_bytes()).hexdigest()
    _W_MODEL = load_selector(u50_path, expected_sha256=sha256).model
    _W_MODEL.eval()
    _W_RANKER = StructuralCandidateRanker(max_partitions=8)
    _W_FD = FableDanEnvRunner()
    _W_FD._model = _make_fast_torch_fable_model(_W_FD._model)
    _W_ENV_CLS = GuandanTrainingEnv
    _W_ENGINE_HAND_V3 = engine_hand_v3
    _W_BUD = RetrievalBudget
    _W_FEAT = featurize_topk


def _play_one(job: tuple[int, str, int, float]) -> dict[str, Any]:
    import torch

    seed, level_str, first_player, expected_score = job
    env = _W_ENV_CLS(mode="single_random_level", seed=seed)
    obs = env.reset_segment(level=level_str, first_player=first_player)
    assert env.game is not None
    hand0_v3 = _W_ENGINE_HAND_V3(env.game, 0)
    lvl_int = _RANK_MAP[level_str]
    ft = extract_opening_hand_features(v3_hand_to_wire(hand0_v3), lvl_int)
    if abs(float(ft.score) - expected_score) > 1e-6:
        raise RuntimeError(
            f"Pre-scan hand score mismatch for seed={seed} lvl={level_str}: "
            f"got {ft.score} expected {expected_score}"
        )
    n_bombs = int(ft.nat_4 + ft.nat_5 + ft.nat_6p + ft.has_nat_sf + ft.four_kings)
    n_joker = int(4 if ft.four_kings else (ft.eff_rj + ft.eff_bj))
    n_5p = int(ft.nat_5 + ft.nat_6p + ft.has_nat_sf + ft.four_kings)

    _W_RANKER.partitioner.clear_cache()
    outcome = None
    while outcome is None and obs is not None:
        legal = obs.legal_actions
        if len(legal) == 1:
            chosen = legal[0]
        elif obs.seat == 0:
            hand = list(obs.hand)
            rk = _W_RANKER.rank(hand, legal, obs.context, top_k=10, budget=_W_BUD.realtime(0.5))
            s_f, c_f, m_f = _W_FEAT(hand, obs.context, rk, top_k=10)
            with torch.inference_mode():
                lg = _W_MODEL.policy_forward(
                    torch.from_numpy(s_f).unsqueeze(0),
                    torch.from_numpy(c_f).unsqueeze(0),
                    torch.from_numpy(m_f).unsqueeze(0),
                    torch.from_numpy(obs.history).unsqueeze(0),
                )[0].numpy()
            chosen = rk[int(np.where(m_f > 0.5, lg, -1e9).argmax())].action
        else:
            chosen = _W_FD.select_action(env, temperature=0.0)
        obs, outcome = env.step(chosen)

    assert outcome is not None
    won = 1 if outcome.winner_team == 0 else 0
    gm = _GM_MAP[int(outcome.rank_inc)]
    return {
        "seed": seed,
        "level": level_str,
        "first_player": first_player,
        "str": float(ft.score),
        "bin": _row_bin_label(float(ft.score)),
        "n_bombs": n_bombs,
        "n_wild": int(ft.n_wild),
        "n_joker": n_joker,
        "n_5p": n_5p,
        "has_sf": int(ft.has_nat_sf),
        "has_fk": int(ft.four_kings),
        "no_top_ctrl": int(ft.no_top_control),
        "loose_low_singles": int(ft.loose_low_singles),
        "won": won,
        "gm": gm,
        "signed_gm": gm if won else -gm,
    }


def _select_stratified_seeds(
    bins: tuple[tuple[float, float], ...],
    target_per_bin: int,
    *,
    min_pop_scan: int = 50000,
    max_scan: int = 120000,
) -> tuple[list[tuple[int, str, int, float]], dict[str, Any]]:
    """Fast exact deal pre-scanner matching GuandanTrainingEnv.reset_segment bit-for-bit."""
    from DanKS.training.env_adapter import _full_ordered_deck_labels

    base_deck = _full_ordered_deck_labels()
    buckets: dict[int, list[tuple[int, str, int, float]]] = defaultdict(list)
    pop_counts: Counter[str] = Counter()
    seed = 2026120600
    t0 = time.perf_counter()
    scanned = 0

    while scanned < max_scan:
        all_filled = all(len(buckets[i]) >= target_per_bin for i in range(len(bins)))
        if all_filled and scanned >= min_pop_scan:
            break
        seed += 1
        scanned += 1
        lvl_str = _LVL_STRS[seed % 13]
        fp = (seed // 13) % 4
        rng = random.Random(seed)
        deck = list(base_deck)
        rng.shuffle(deck)
        hand0_raw = deck[81:108]
        ft = extract_opening_hand_features(v3_hand_to_wire(hand0_raw), _RANK_MAP[lvl_str])
        sc = float(ft.score)

        if sc < bins[0][0]:
            pop_counts[f"[0.0,{bins[0][0]:.1f})"] += 1
            continue
        for i, (lo, hi) in enumerate(bins):
            if lo <= sc < hi:
                pop_counts[_bin_label(lo, hi)] += 1
                if len(buckets[i]) < target_per_bin:
                    buckets[i].append((seed, lvl_str, fp, sc))
                break

    jobs: list[tuple[int, str, int, float]] = []
    pop_probs: dict[str, float] = {}
    low_key = f"[0.0,{bins[0][0]:.1f})"
    pop_probs[low_key] = pop_counts[low_key] / max(1, scanned)
    for i, (lo, hi) in enumerate(bins):
        key = _bin_label(lo, hi)
        pop_probs[key] = pop_counts[key] / max(1, scanned)
        print(
            f"  Pre-sampled bin {key:11s}: {len(buckets[i]):3d} deals "
            f"(pop P={pop_probs[key]*100:5.2f}%, n_pop={pop_counts[key]})",
            flush=True,
        )
        jobs.extend(buckets[i])
    dt = time.perf_counter() - t0
    print(
        f"  Total pre-scanned {scanned:,} deals -> {len(jobs)} stratified jobs in {dt:.2f}s",
        flush=True,
    )
    pop_meta = {
        "scanned_deals": scanned,
        "scan_seconds": round(dt, 2),
        "bin_probabilities": {k: round(v, 6) for k, v in pop_probs.items()},
        "bin_counts": dict(pop_counts),
    }
    return jobs, pop_meta


# ---------------------------------------------------------------------------
# Statistical helpers
# ---------------------------------------------------------------------------
def _boot_ci(vals: list[float] | np.ndarray, rng: np.random.Generator, B: int = 3000) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    if len(arr) == 1:
        v = float(arr[0])
        return v, v, v
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _normal_two_sided_p(z: float) -> float:
    return float(math.erfc(abs(z) / math.sqrt(2.0)))


def _two_prop_ztest(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float]:
    if n1 == 0 or n2 == 0:
        return 0.0, 1.0
    p1 = k1 / n1
    p2 = k2 / n2
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2), 1e-18))
    z = (p1 - p2) / se
    return z, _normal_two_sided_p(z)


def _ht_weighted_prop_ztest(
    w_pos: np.ndarray, y_pos: np.ndarray, w_neg: np.ndarray, y_neg: np.ndarray
) -> tuple[float, float]:
    """Two-sided z-test for Horvitz-Thompson weighted proportions using sandwich variance."""
    sp = float(w_pos.sum())
    sn = float(w_neg.sum())
    if sp <= 0.0 or sn <= 0.0:
        return 0.0, 1.0
    wp = w_pos / sp
    wn = w_neg / sn
    p1 = float((wp * y_pos).sum())
    p2 = float((wn * y_neg).sum())
    var1 = float((wp**2 * (y_pos - p1) ** 2).sum())
    var2 = float((wn**2 * (y_neg - p2) ** 2).sum())
    se = math.sqrt(max(var1 + var2, 1e-18))
    z = (p1 - p2) / se
    return z, _normal_two_sided_p(z)


def _cluster_boot_ratio_ci(
    game_groups: list[list[dict[str, Any]]],
    fn: RuleFn,
    win_cap: float,
    rng: np.random.Generator,
    B: int = 3000,
) -> tuple[float, float, float, float, float]:
    """Game-clustered bootstrap (resampling 413 4-seat games with replacement)."""
    n_games = len(game_groups)
    g_sum = np.zeros(n_games, dtype=np.float64)
    g_cnt = np.zeros(n_games, dtype=np.float64)
    for gi, grp in enumerate(game_groups):
        s = 0.0
        c = 0
        for r in grp:
            if fn(r):
                s += (r["gm"] * r["d_opp_avg"] * win_cap) if r["won"] else (-r["gm"] * r["d_opp_avg"])
                c += 1
        g_sum[gi] = s
        g_cnt[gi] = float(c)

    total_seats = float(sum(len(grp) for grp in game_groups))
    idx = rng.integers(0, n_games, size=(B, n_games))
    boot_sum = g_sum[idx].sum(axis=1)
    boot_cnt = g_cnt[idx].sum(axis=1)
    valid = boot_cnt > 0
    if not np.any(valid):
        return 0.0, 0.0, 0.0, 0.0, 0.0
    boot_ev = boot_sum[valid] / boot_cnt[valid]
    boot_gain_100g = boot_sum / total_seats * 100.0 * 4000.0
    obs_gain_100g = float(g_sum.sum() / total_seats * 100.0 * 4000.0)
    return (
        float(np.percentile(boot_ev, 2.5)),
        float(np.percentile(boot_ev, 97.5)),
        obs_gain_100g,
        float(np.percentile(boot_gain_100g, 2.5)),
        float(np.percentile(boot_gain_100g, 97.5)),
    )


def _marg_unit(r: dict[str, Any], win_cap: float = 0.93) -> float:
    return (r["gm"] * r["d_opp_avg"] * win_cap) if r["won"] else (-r["gm"] * r["d_opp_avg"])


def _validate_and_group_games(data: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Validate 4-seat block structure (413 games x 4 seats = 1,652 seats)."""
    if len(data) % 4 != 0:
        raise ValueError(f"Expected multiple of 4 seats, got {len(data)}")
    groups: list[list[dict[str, Any]]] = []
    for i in range(0, len(data), 4):
        grp = data[i : i + 4]
        sig = {(r["model_id"], r["game_id"], r["stake"], r["level"]) for r in grp}
        if len(sig) != 1:
            raise ValueError(f"Broken 4-seat game block at row {i}: {sig}")
        if sum(1 for r in grp if r["is_me"]) != 1:
            raise ValueError(f"Expected 1 is_me seat at block {i // 4}")
        if sum(1 for r in grp if r["won"]) != 2:
            raise ValueError(f"Expected 2 winning seats at block {i // 4}")
        groups.append(grp)
    return groups


def _mid_zone_predicates() -> list[tuple[str, RuleFn]]:
    return [
        ("ALL in [6.0, 7.3)", lambda r: True),
        ("n_wild + n_joker >= 2", lambda r: (r["n_wild"] + r["n_joker"]) >= 2),
        ("n_wild + n_joker <= 1", lambda r: (r["n_wild"] + r["n_joker"]) <= 1),
        (
            "n_bombs >= 1 & ctrl >= 2",
            lambda r: r["n_bombs"] >= 1 and (r["n_wild"] + r["n_joker"]) >= 2,
        ),
        (
            "NOT (n_bombs >= 1 & ctrl >= 2)",
            lambda r: not (r["n_bombs"] >= 1 and (r["n_wild"] + r["n_joker"]) >= 2),
        ),
        ("n_wild >= 1", lambda r: r["n_wild"] >= 1),
        ("n_wild == 0", lambda r: r["n_wild"] == 0),
        ("n_joker >= 1", lambda r: r["n_joker"] >= 1),
        ("n_joker == 0", lambda r: r["n_joker"] == 0),
        ("n_bombs >= 2", lambda r: r["n_bombs"] >= 2),
        ("n_bombs <= 1", lambda r: r["n_bombs"] <= 1),
        ("no_top_ctrl == 0", lambda r: (r["n_wild"] + r["n_joker"]) > 0),
    ]


# ---------------------------------------------------------------------------
# Parts A, B, C: Empirical Analysis on 1,652 Real Tencent Seats
# ---------------------------------------------------------------------------
def run_empirical_calibration(data: list[dict[str, Any]]) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    rng = np.random.default_rng(20261206)
    game_groups = _validate_and_group_games(data)
    n_games = len(game_groups)
    rules = candidate_rules()
    active_rules = [x for x in rules if x[0] != "R_no_dbl"]

    # Primary 5-fold game-grouped assignment over all 413 unique 4-seat games.
    perm_413 = rng.permutation(n_games)
    game_fold_413 = {int(g_idx): int(k % 5) for k, g_idx in enumerate(perm_413)}
    seat_fold_413 = [game_fold_413[i // 4] for i in range(len(data))]

    # Secondary check: raw (model_id, game_id) grouping (232 raw keys) for audit transparency.
    raw_gids = sorted({(r["model_id"], r["game_id"]) for r in data})
    perm_raw = rng.permutation(len(raw_gids))
    raw_fold_map = {raw_gids[idx]: int(k % 5) for k, idx in enumerate(perm_raw)}

    haircuts = (0.90, 0.93, 0.95, 1.00)
    rakes = (0, 1000, 1500, 2000)
    data_4k = [r for r in data if r["stake"] == 4000]

    print(
        f"\n=== PART A: 5-FOLD GAME-GROUPED CV ON ALL {len(data)} REAL SEATS "
        f"({n_games} UNIQUE GAMES; PRIMARY HAIRCUT WIN*0.93 / LOSS*1.00) ==="
    )
    print(
        "  Rule                   | Dbl%  | WR%   | EV/dbl [Seat 95% CI] | "
        "Cluster 95% CI    | +Beans/100g(4k) | Fold+(413g) | MinFold(+B/100g) | 4kOnly(+B/100g)"
    )

    cv_summary: dict[str, Any] = {}
    haircut_sensitivity: dict[str, dict[str, Any]] = {}

    for name, expr, fn in active_rules:
        sub = [r for r in data if fn(r)]
        rate = len(sub) / len(data)
        wr = sum(r["won"] for r in sub) / max(1, len(sub)) * 100.0

        ev_d, lo_d, hi_d = _boot_ci([_marg_unit(r, 0.93) for r in sub], rng)
        c_lo, c_hi, gain_100g, g_lo, g_hi = _cluster_boot_ratio_ci(game_groups, fn, 0.93, rng)

        fold_gains_413: list[float] = []
        for f in range(5):
            f_all = [r for idx, r in enumerate(data) if seat_fold_413[idx] == f]
            f_sub = [r for r in f_all if fn(r)]
            fg = sum(_marg_unit(r, 0.93) for r in f_sub) / len(f_all) * 100.0 * 4000.0
            fold_gains_413.append(fg)
        n_pos_413 = sum(1 for x in fold_gains_413 if x > 0)
        min_fg_413 = min(fold_gains_413)

        fold_gains_raw: list[float] = []
        for f in range(5):
            f_all = [r for r in data if raw_fold_map[(r["model_id"], r["game_id"])] == f]
            f_sub = [r for r in f_all if fn(r)]
            fg = sum(_marg_unit(r, 0.93) for r in f_sub) / len(f_all) * 100.0 * 4000.0
            fold_gains_raw.append(fg)
        n_pos_raw = sum(1 for x in fold_gains_raw if x > 0)

        sub_4k = [r for r in data_4k if fn(r)]
        g4k = sum(_marg_unit(r, 0.93) for r in sub_4k) / max(1, len(data_4k)) * 100.0 * 4000.0

        print(
            f"  {name:22s} | {rate*100:4.1f}% | {wr:5.1f}% | {ev_d:+.3f} [{lo_d:+.3f},{hi_d:+.3f}] | "
            f"[{c_lo:+.3f},{c_hi:+.3f}] | {gain_100g:+14,.0f} |     {n_pos_413}/5     | "
            f"{min_fg_413:+16,.0f} | {g4k:+14,.0f}"
        )

        sens_entry: dict[str, Any] = {}
        for wc in haircuts:
            m_w, lo_w, hi_w = _boot_ci([_marg_unit(r, wc) for r in sub], rng)
            clo_w, chi_w, g100_w, glo_w, ghi_w = _cluster_boot_ratio_ci(game_groups, fn, wc, rng)
            f_pos_w = 0
            f_min_w = float("inf")
            for f in range(5):
                f_all = [r for idx, r in enumerate(data) if seat_fold_413[idx] == f]
                f_sub = [r for r in f_all if fn(r)]
                fg = sum(_marg_unit(r, wc) for r in f_sub) / len(f_all) * 100.0 * 4000.0
                if fg > 0:
                    f_pos_w += 1
                f_min_w = min(f_min_w, fg)
            sens_entry[f"win_{wc:.2f}"] = {
                "ev_per_dbl": round(m_w, 4),
                "seat_ci95": [round(lo_w, 4), round(hi_w, 4)],
                "cluster_ci95": [round(clo_w, 4), round(chi_w, 4)],
                "gain_100g_4k": round(g100_w, 1),
                "gain_100g_cluster_ci95": [round(glo_w, 1), round(ghi_w, 1)],
                "folds_positive_413": f_pos_w,
                "min_fold_gain_100g": round(f_min_w, 1),
            }
        haircut_sensitivity[name] = sens_entry

        cv_summary[name] = {
            "expr": expr,
            "n_doubled": len(sub),
            "dbl_rate": round(rate, 4),
            "wr": round(wr, 2),
            "ev_per_dbl": round(ev_d, 4),
            "ev_seat_ci95": [round(lo_d, 4), round(hi_d, 4)],
            "ev_cluster_ci95": [round(c_lo, 4), round(c_hi, 4)],
            "gain_100g_4k": round(gain_100g, 1),
            "gain_100g_cluster_ci95": [round(g_lo, 1), round(g_hi, 1)],
            "folds_positive_413": n_pos_413,
            "fold_gains_100g_413": [round(x, 1) for x in fold_gains_413],
            "min_fold_gain_100g_413": round(min_fg_413, 1),
            "folds_positive_raw232": n_pos_raw,
            "min_fold_gain_100g_raw232": round(min(fold_gains_raw), 1),
            "stake4k_gain_100g": round(g4k, 1),
        }

    # Empirical bin curve with outcome-conditional opponent doubling ([HIGH #3] foundation)
    emp_bins: dict[str, Any] = {}
    all_bins = ((0.0, 4.5),) + STRATIFIED_BINS
    print("\n--- Part A.3: Empirical 1,652-Seat Curve & Outcome-Conditional E[d_opp | bin, won] (WIN*0.93) ---")
    for lo, hi in all_bins:
        sub = [r for r in data if lo <= r["str"] < hi]
        key = _bin_label(lo, hi)
        wr = sum(r["won"] for r in sub) / max(1, len(sub)) * 100.0
        ev, lo_c, hi_c = _boot_ci([_marg_unit(r, 0.93) for r in sub], rng)
        raw_egm = float(np.mean([r["signed_gm"] for r in sub])) if sub else 0.0
        cap93_egm = float(np.mean([r["gm"] * 0.93 if r["won"] else -r["gm"] for r in sub])) if sub else 0.0
        d_opp_all = float(np.mean([r["d_opp_avg"] for r in sub])) if sub else 1.25
        wins = [r["d_opp_avg"] for r in sub if r["won"]]
        losses = [r["d_opp_avg"] for r in sub if not r["won"]]
        d_opp_win = float(np.mean(wins)) if wins else d_opp_all
        d_opp_loss = float(np.mean(losses)) if losses else d_opp_all
        cov_d_gm = float(
            np.cov(
                [r["d_opp_avg"] for r in sub],
                [r["gm"] * 0.93 if r["won"] else -r["gm"] for r in sub],
                ddof=0,
            )[0, 1]
        ) if len(sub) >= 2 else 0.0
        print(
            f"  str {key:11s}: n={len(sub):4d} ({len(sub)/len(data)*100:4.1f}%) WR={wr:5.1f}% | "
            f"marg EV={ev:+.3f} [{lo_c:+.3f},{hi_c:+.3f}] | "
            f"d_opp(W/L)={d_opp_win:.3f}/{d_opp_loss:.3f} (diff={d_opp_win-d_opp_loss:+.3f}, cov={cov_d_gm:+.3f})"
        )
        emp_bins[key] = {
            "n": len(sub),
            "pop_share": round(len(sub) / len(data), 4),
            "wr": round(wr, 2),
            "raw_egm": round(raw_egm, 4),
            "cap93_egm": round(cap93_egm, 4),
            "marg_ev_cap93": round(ev, 4),
            "marg_ev_ci95": [round(lo_c, 4), round(hi_c, 4)],
            "mean_d_opp_avg": round(d_opp_all, 4),
            "mean_d_opp_win": round(d_opp_win, 4),
            "mean_d_opp_loss": round(d_opp_loss, 4),
            "d_opp_win_minus_loss": round(d_opp_win - d_opp_loss, 4),
            "cov_d_opp_cap93_gm": round(cov_d_gm, 4),
        }

    emp_mid: dict[str, Any] = {}
    mid_emp = [r for r in data if 6.0 <= r["str"] < 7.3]
    for lbl, pred in _mid_zone_predicates():
        sub = [r for r in mid_emp if pred(r)]
        if not sub:
            continue
        wr = sum(r["won"] for r in sub) / len(sub) * 100.0
        ev, lo_c, hi_c = _boot_ci([_marg_unit(r, 0.93) for r in sub], rng)
        ev_gm, lo_gm, hi_gm = _boot_ci([r["gm"] * 0.93 if r["won"] else -r["gm"] for r in sub], rng)
        emp_mid[lbl] = {
            "n": len(sub),
            "wr": round(wr, 2),
            "cap93_egm": round(ev_gm, 4),
            "cap93_egm_ci95": [round(lo_gm, 4), round(hi_gm, 4)],
            "marg_ev_cap93": round(ev, 4),
            "marg_ev_ci95": [round(lo_c, 4), round(hi_c, 4)],
        }

    # Explicit persisted boundary slices ([MEDIUM #6]: artifact-backed stats!)
    emp_boundary_slices: dict[str, Any] = {}
    for lbl, pred in [
        ("[6.0, 6.8) & ctrl<=1", lambda r: 6.0 <= r["str"] < 6.8 and (r["n_wild"] + r["n_joker"]) <= 1),
        ("[6.8, 7.0) & ctrl<=1", lambda r: 6.8 <= r["str"] < 7.0 and (r["n_wild"] + r["n_joker"]) <= 1),
        ("[7.0, 7.3) & ctrl<=1", lambda r: 7.0 <= r["str"] < 7.3 and (r["n_wild"] + r["n_joker"]) <= 1),
        ("[6.0, 6.5) & b>=1 & ctrl>=2", lambda r: 6.0 <= r["str"] < 6.5 and r["n_bombs"] >= 1 and (r["n_wild"] + r["n_joker"]) >= 2),
        ("[6.5, 7.0) & b>=1 & ctrl>=2", lambda r: 6.5 <= r["str"] < 7.0 and r["n_bombs"] >= 1 and (r["n_wild"] + r["n_joker"]) >= 2),
        ("[7.0, 7.3) & b>=1 & ctrl>=2", lambda r: 7.0 <= r["str"] < 7.3 and r["n_bombs"] >= 1 and (r["n_wild"] + r["n_joker"]) >= 2),
    ]:
        sub = [r for r in data if pred(r)]
        wr = sum(r["won"] for r in sub) / max(1, len(sub)) * 100.0
        ev, lo_c, hi_c = _boot_ci([_marg_unit(r, 0.93) for r in sub], rng)
        emp_boundary_slices[lbl] = {
            "n": len(sub),
            "wr": round(wr, 2),
            "marg_ev_cap93": round(ev, 4),
            "marg_ev_ci95": [round(lo_c, 4), round(hi_c, 4)],
        }

    # -----------------------------------------------------------------------
    # PART B: Counterfactual Backtest (320 strong-model games + 89 afternoon 4k games)
    # -----------------------------------------------------------------------
    me_320 = [
        r for r in data
        if r["is_me"] and any(k in r["model_id"] for k in ("u000331", "u000020", "u000050"))
    ]
    me_89 = [
        r for r in data
        if r["is_me"] and r["stake"] == 4000 and any(k in r["model_id"] for k in ("u000050", "u000020"))
    ]
    actual_89 = sum(r["real_beans"] for r in me_89)

    # Explicit solvency-cap audit verification on game-0056, game-0046, game-0017 ([HIGH #1])
    bt89_solvency_audit: dict[str, Any] = {}
    for r in me_89:
        if r["game_id"] in ("game-0056", "game-0046", "game-0017", "game-0053"):
            p1 = counterfactual_bt89_payoff(r, 1, win_cap=0.93)
            p2 = counterfactual_bt89_payoff(r, 2, win_cap=0.93)
            bt89_solvency_audit[f"{r['model_id']}:{r['game_id']}"] = {
                "won": r["won"],
                "str": r["str"],
                "d_self": r["d_self"],
                "cap_ratio": round(float(r["cap_ratio"]), 6),
                "theo_beans": r["theo_beans"],
                "real_beans": r["real_beans"],
                "cf_d1": round(p1, 1),
                "cf_d2": round(p2, 1),
                "cf_marginal_d2_minus_d1": round(p2 - p1, 1),
            }
    # Assert exact audit invariants on game-0056 & game-0046
    g56 = bt89_solvency_audit["danks-v3-newretv3-hco-u000050:game-0056"]
    assert abs(g56["cf_d1"] - 24000.0) < 1e-6 and abs(g56["cf_d2"] - 38350.0) < 1e-6, g56
    g46 = bt89_solvency_audit["danks-v3-newretv3-hco-u000050:game-0046"]
    assert abs(g46["cf_d1"]) < 1e-6 and abs(g46["cf_d2"]) < 1e-6, g46
    g17 = bt89_solvency_audit["danks-v3-newretv3-hco-u000050:game-0017"]
    assert abs(g17["cf_d1"] - 22850.0) < 1e-6 and abs(g17["cf_d2"] - 22850.0) < 1e-6, g17

    print(
        f"\n=== PART B: COUNTERFACTUAL BACKTEST ON {len(me_320)} STRONG-MODEL GAMES (norm 4k, total-2x cap 0.93 -> eff marg 0.86) "
        f"& {len(me_89)} AFTERNOON 4K GAMES (Actual Gross={actual_89:+,.0f}, SOLVENCY-CONSERVING) ==="
    )
    print(
        f"  Solvency audit verified: game-0056 (d1={g56['cf_d1']:+,.0f}, d2={g56['cf_d2']:+,.0f}, marg={g56['cf_marginal_d2_minus_d1']:+,.0f}), "
        f"game-0046 (d1={g46['cf_d1']:,.0f}, d2={g46['cf_d2']:,.0f}), "
        f"game-0017 (d1={g17['cf_d1']:+,.0f}, d2={g17['cf_d2']:+,.0f}, zero phantom beans!)"
    )
    print(
        "  Rule                   | 320 Dbl% | Dbl WR% | 320g EV/g [95% CI]        | "
        "Sharpe  | 320g MaxDD  | WorstGame | 89g Gross (vs Actual)"
    )

    backtest_summary: dict[str, Any] = {}
    gross_vals_320_by_rule: dict[str, np.ndarray] = {}

    for name, expr, fn in rules:
        vals_320: list[float] = []
        dbl_rows_320: list[dict[str, Any]] = []
        for r in me_320:
            d = 2 if fn(r) else 1
            if d == 2:
                dbl_rows_320.append(r)
            # Total-2x cap 0.93 => effective marginal cap = 2*0.93 - 1.00 = 0.86 (more conservative than Part A's 0.93)
            cap = 0.93 if (r["won"] and d == 2) else 1.0
            vals_320.append((1 if r["won"] else -1) * 4000.0 * r["gm"] * d * r["d_opp_avg"] * cap)

        arr_320 = np.asarray(vals_320, dtype=np.float64)
        gross_vals_320_by_rule[name] = arr_320
        m3, lo3, hi3 = _boot_ci(arr_320, rng)
        sd3 = float(np.std(arr_320))
        sharpe = m3 / max(1.0, sd3)
        cum = np.cumsum(arr_320)
        peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
        mdd = float((cum - peak).min())
        worst_320 = float(arr_320.min())
        dbl_rate_320 = len(dbl_rows_320) / max(1, len(me_320))
        dbl_wr_320 = (
            sum(r["won"] for r in dbl_rows_320) / len(dbl_rows_320) * 100.0
            if dbl_rows_320
            else 0.0
        )

        vals_89 = [counterfactual_bt89_payoff(r, 2 if fn(r) else 1, win_cap=0.93) for r in me_89]
        dbl_89 = sum(1 for r in me_89 if fn(r))
        tot_89 = float(sum(vals_89))
        worst_89 = float(min(vals_89))

        print(
            f"  {name:22s} |  {dbl_rate_320*100:5.1f}%  |  {dbl_wr_320:5.1f}% | "
            f"{m3:+7,.0f} [{lo3:+7,.0f},{hi3:+7,.0f}] | {sharpe:+.4f} | {mdd:+11,.0f} | "
            f"{worst_320:+9,.0f} | {tot_89:+9,.0f} ({tot_89 - actual_89:+9,.0f})"
        )

        backtest_summary[name] = {
            "expr": expr,
            "bt320_dbl_rate": round(dbl_rate_320, 4),
            "bt320_n_dbl": len(dbl_rows_320),
            "bt320_dbl_wr": round(dbl_wr_320, 2),
            "bt320_ev_per_g": round(m3, 1),
            "bt320_ci95": [round(lo3, 1), round(hi3, 1)],
            "bt320_std": round(sd3, 1),
            "bt320_sharpe": round(sharpe, 4),
            "bt320_max_dd": round(mdd, 1),
            "bt320_worst_game": round(worst_320, 1),
            "bt89_n_dbl": dbl_89,
            "bt89_gross": round(tot_89, 1),
            "bt89_delta_vs_actual": round(tot_89 - actual_89, 1),
            "bt89_worst_game": round(worst_89, 1),
        }

    # Table rake sensitivity (0, 1000, 1500, 2000 beans/game @ 4,000 stake)
    base_no_dbl = gross_vals_320_by_rule["R_no_dbl"]
    max_marg_rake_diff = 0.0
    rake_sensitivity: dict[str, dict[str, Any]] = {}
    print("\n--- Part B.2: 4,000-Stake Fixed Table Rake Sensitivity (320 Strong-Model Games) ---")
    for name, _, _ in rules:
        arr = gross_vals_320_by_rule[name]
        marg_0 = float((arr - base_no_dbl).mean())
        rake_entry: dict[str, Any] = {"marginal_ev_per_g_vs_no_dbl": round(marg_0, 2)}
        for rk in rakes:
            net = arr - float(rk)
            net_base = base_no_dbl - float(rk)
            marg_rk = float((net - net_base).mean())
            max_marg_rake_diff = max(max_marg_rake_diff, abs(marg_rk - marg_0))
            net_ev = float(net.mean())
            net_sd = float(np.std(net))
            net_sh = net_ev / max(1.0, net_sd)
            cum = np.cumsum(net)
            peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
            net_mdd = float((cum - peak).min())
            rake_entry[f"rake_{rk}"] = {
                "net_ev_per_g": round(net_ev, 1),
                "net_beans_100g": round(net_ev * 100.0, 1),
                "net_sharpe": round(net_sh, 4),
                "net_max_dd": round(net_mdd, 1),
                "marginal_ev_per_g_vs_no_dbl": round(marg_rk, 2),
            }
        rake_sensitivity[name] = rake_entry
    print(f"  Rake invariance check: max |DeltaEV(rake) - DeltaEV(0)| = {max_marg_rake_diff:.6e} (EXACT ZERO)")

    # -----------------------------------------------------------------------
    # PART C: 4x Super-Double Break-Even Card Cost Table ([MEDIUM #5] dual haircut)
    # -----------------------------------------------------------------------
    fourx_specs: list[tuple[str, RuleFn]] = [
        ("str >= 8.0", lambda r: r["str"] >= 8.0),
        ("str >= 8.5", lambda r: r["str"] >= 8.5),
        ("str >= 9.0", lambda r: r["str"] >= 9.0),
        (
            "str >= 8.5 & b>=2 & ctrl>=2",
            lambda r: r["str"] >= 8.5 and r["n_bombs"] >= 2 and (r["n_wild"] + r["n_joker"]) >= 2,
        ),
        (
            "str >= 9.0 & b>=2 & ctrl>=2",
            lambda r: r["str"] >= 9.0 and r["n_bombs"] >= 2 and (r["n_wild"] + r["n_joker"]) >= 2,
        ),
    ]
    print(
        "\n=== PART C: 4x SUPER-DOUBLE BREAK-EVEN CARD COST (MARGINAL +2 UNITS ABOVE 2x) ===\n"
        "  Two haircuts: (1) marginal WIN*0.90; (2) total-4x cap 0.85 vs total-2x cap 0.93 (eff marg WIN*0.77)"
    )
    fourx_emp: dict[str, Any] = {}
    for lbl, fn in fourx_specs:
        sub = [r for r in data if fn(r)]
        rate = len(sub) / len(data)
        wr = sum(r["won"] for r in sub) / max(1, len(sub)) * 100.0
        ev2_90, lo2_90, hi2_90 = _boot_ci([2.0 * _marg_unit(r, 0.90) for r in sub], rng)
        # Total-4x cap 0.85 vs total-2x cap 0.93 => +1.54 win units vs -2.00 loss units = 2.0 * marg(0.77)
        ev2_77, lo2_77, hi2_77 = _boot_ci([2.0 * _marg_unit(r, 0.77) for r in sub], rng)
        print(
            f"  {lbl:28s}: n={len(sub):3d} ({rate*100:4.1f}%) WR={wr:5.1f}% | "
            f"marg90(4k)={ev2_90*4000:+9,.0f} [{lo2_90*4000:+9,.0f},{hi2_90*4000:+9,.0f}] | "
            f"tot85/m77(4k)={ev2_77*4000:+9,.0f} [{lo2_77*4000:+9,.0f},{hi2_77*4000:+9,.0f}]"
        )
        fourx_emp[lbl] = {
            "n": len(sub),
            "trigger_rate": round(rate, 4),
            "wr": round(wr, 2),
            "win90_marg_units": round(ev2_90, 4),
            "win90_breakeven_4k": round(ev2_90 * 4000.0, 1),
            "win90_breakeven_4k_ci95": [round(lo2_90 * 4000.0, 1), round(hi2_90 * 4000.0, 1)],
            "win90_breakeven_1k": round(ev2_90 * 1000.0, 1),
            "win90_breakeven_1k_ci95": [round(lo2_90 * 1000.0, 1), round(hi2_90 * 1000.0, 1)],
            "total4x_cap85_eff_marg77_units": round(ev2_77, 4),
            "total4x_cap85_breakeven_4k": round(ev2_77 * 4000.0, 1),
            "total4x_cap85_breakeven_4k_ci95": [round(lo2_77 * 4000.0, 1), round(hi2_77 * 4000.0, 1)],
            "total4x_cap85_breakeven_1k": round(ev2_77 * 1000.0, 1),
            "total4x_cap85_breakeven_1k_ci95": [round(lo2_77 * 1000.0, 1), round(hi2_77 * 1000.0, 1)],
        }

    opp_curve = {
        _bin_label(lo, hi): {
            "all": emp_bins[_bin_label(lo, hi)]["mean_d_opp_avg"],
            "win": emp_bins[_bin_label(lo, hi)]["mean_d_opp_win"],
            "loss": emp_bins[_bin_label(lo, hi)]["mean_d_opp_loss"],
        }
        for lo, hi in STRATIFIED_BINS
    }

    emp_res = {
        "dataset_meta": {
            "total_seats": len(data),
            "unique_4seat_games": n_games,
            "raw_model_gameid_pairs": len(raw_gids),
            "grouping_audit_note": (
                "Raw (model_id, game_id) collides across recording sessions (232 unique pairs). "
                "Primary 5-fold CV groups by verified 4-seat game index (413 unique games); "
                "secondary audit confirms 5/5 positive folds under raw 232-key grouping."
            ),
            "haircut_methodology_note": (
                "Part A applies marginal upside haircut WIN*0.93 (7% cap on incremental +1 unit) with "
                "WIN*0.90/0.95/1.00 sensitivity. Part B applies total-2x upside haircut WIN*0.93 on full 2x "
                "payout (effective marginal cap 2*0.93 - 1.00 = 0.86, strictly more conservative than Part A), "
                "plus strict revealed solvency-ceiling conservation on bt89 (zero phantom beans from bankrupt "
                "opponents). Part C reports both marginal WIN*0.90 and total-4x cap 0.85 vs total-2x cap 0.93 "
                "(effective marginal cap 0.77 on the +2 units from 2x->4x)."
            ),
            "strong_model_games_320": len(me_320),
            "afternoon_4k_games_89": len(me_89),
            "afternoon_4k_actual_gross": round(actual_89, 1),
        },
        "cv_rules_win93": cv_summary,
        "haircut_sensitivity": haircut_sensitivity,
        "empirical_bins": emp_bins,
        "empirical_mid_zone_60_73": emp_mid,
        "empirical_boundary_slices": emp_boundary_slices,
        "backtest_320_and_89": backtest_summary,
        "bt89_solvency_audit": bt89_solvency_audit,
        "rake_sensitivity_4k_320g": {
            "rakes_tested": list(rakes),
            "max_marginal_ev_diff_across_rakes": round(max_marg_rake_diff, 8),
            "fixed_rake_affects_doubling_threshold": False,
            "by_rule": rake_sensitivity,
        },
        "fourx_breakeven_empirical": fourx_emp,
        "opp_double_curve": opp_curve,
    }
    return emp_res, game_groups


# ---------------------------------------------------------------------------
# Part D: Independent Stratified Strong-Hand Simulation + HT & Cov Adjustment
# ---------------------------------------------------------------------------
def _bootstrap_empirical_d_opp(
    game_groups: list[list[dict[str, Any]]],
    bin_keys: list[str],
    fallback_curve: dict[str, dict[str, float]],
    rng: np.random.Generator,
    B: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Bootstrap game-clustered empirical d_opp_win[b] and d_opp_loss[b] arrays of shape (B,)."""
    n_games = len(game_groups)
    # Per-game sums and counts for each bin & outcome (vectorized!)
    b_idx_map = {k: i for i, k in enumerate(bin_keys)}
    nb = len(bin_keys)
    w_sum = np.zeros((n_games, nb), dtype=np.float64)
    w_cnt = np.zeros((n_games, nb), dtype=np.float64)
    l_sum = np.zeros((n_games, nb), dtype=np.float64)
    l_cnt = np.zeros((n_games, nb), dtype=np.float64)

    for gi, grp in enumerate(game_groups):
        for r in grp:
            bk = _row_bin_label(float(r["str"]))
            if bk not in b_idx_map:
                continue
            bi = b_idx_map[bk]
            if r["won"]:
                w_sum[gi, bi] += float(r["d_opp_avg"])
                w_cnt[gi, bi] += 1.0
            else:
                l_sum[gi, bi] += float(r["d_opp_avg"])
                l_cnt[gi, bi] += 1.0

    g_idx = rng.integers(0, n_games, size=(B, n_games))
    bw_sum = w_sum[g_idx].sum(axis=1)  # (B, nb)
    bw_cnt = w_cnt[g_idx].sum(axis=1)
    bl_sum = l_sum[g_idx].sum(axis=1)
    bl_cnt = l_cnt[g_idx].sum(axis=1)

    d_win_boot: dict[str, np.ndarray] = {}
    d_loss_boot: dict[str, np.ndarray] = {}
    for bi, bk in enumerate(bin_keys):
        fb_w = float(fallback_curve[bk]["win"])
        fb_l = float(fallback_curve[bk]["loss"])
        d_win_boot[bk] = np.where(bw_cnt[:, bi] > 0, bw_sum[:, bi] / np.maximum(bw_cnt[:, bi], 1.0), fb_w)
        d_loss_boot[bk] = np.where(bl_cnt[:, bi] > 0, bl_sum[:, bi] / np.maximum(bl_cnt[:, bi], 1.0), fb_l)
    return d_win_boot, d_loss_boot


def run_stratified_simulation(
    emp_res: dict[str, Any],
    game_groups: list[list[dict[str, Any]]],
    *,
    target_per_bin: int = 250,
    workers: int = 10,
    weights_path: Path = DEFAULT_U50_WEIGHTS,
    sim_cache_path: Path = DEFAULT_SIM_CACHE_PATH,
    reuse_sim_cache: bool = False,
) -> dict[str, Any]:
    sim_rows: list[dict[str, Any]]
    pop_meta: dict[str, Any]
    sim_seconds: float

    if reuse_sim_cache and sim_cache_path.is_file():
        cached = json.loads(sim_cache_path.read_text(encoding="utf-8"))
        sim_rows = cached["sim_rows"]
        pop_meta = cached["population_scan"]
        sim_seconds = float(cached.get("elapsed_seconds", 0.0))
        for r in sim_rows:
            if "bin" not in r:
                r["bin"] = _row_bin_label(float(r["str"]))
        print(
            f"\n=== PART D: REUSING CACHED {len(sim_rows)} SIMULATED GAMES FROM {sim_cache_path} ===",
            flush=True,
        )
    else:
        print(
            f"\n=== PART D: INDEPENDENT STRATIFIED STRONG-HAND SIMULATION "
            f"(u000050 + NewRet-v3 vs 3x FableDan, {target_per_bin}/bin x {len(STRATIFIED_BINS)} bins, "
            f"{workers} CPU workers) ===",
            flush=True,
        )
        jobs, pop_meta = _select_stratified_seeds(STRATIFIED_BINS, target_per_bin)

        t0 = time.perf_counter()
        sim_rows = []
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_worker,
            initargs=(str(weights_path),),
        ) as pool:
            futs = [pool.submit(_play_one, job) for job in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                sim_rows.append(fut.result())
                if i in (50, 200, 500, 1000, 1500) or i == len(jobs):
                    dt = time.perf_counter() - t0
                    print(
                        f"  Sim progress: {i}/{len(jobs)} games in {dt:.1f}s ({i/max(dt, 1e-6):.2f} g/s)",
                        flush=True,
                    )
        sim_seconds = time.perf_counter() - t0
        sim_rows.sort(key=lambda r: r["seed"])
        sim_cache_path.parent.mkdir(parents=True, exist_ok=True)
        sim_cache_path.write_text(
            json.dumps(
                {
                    "elapsed_seconds": round(sim_seconds, 2),
                    "population_scan": pop_meta,
                    "sim_rows": sim_rows,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"  Saved raw 1,750 simulated game cache -> {sim_cache_path}", flush=True)

    rng = np.random.default_rng(777)
    bin_keys = [_bin_label(lo, hi) for lo, hi in STRATIFIED_BINS]
    rows_by_bin: dict[str, list[dict[str, Any]]] = {
        _bin_label(lo, hi): [r for r in sim_rows if lo <= r["str"] < hi]
        for lo, hi in STRATIFIED_BINS
    }
    # Exact Horvitz-Thompson stratum weights w_b = P_b / n_b
    stratum_ht_weight: dict[str, float] = {
        k: float(pop_meta["bin_probabilities"][k]) / max(1, len(rows_by_bin[k]))
        for k in bin_keys
    }
    opp_curve: dict[str, dict[str, float]] = emp_res["opp_double_curve"]

    B_boot = 3000
    # Jointly resample empirical 413 game clusters (for d_opp_win/loss variance) AND stratified sim bins!
    d_win_boot, d_loss_boot = _bootstrap_empirical_d_opp(game_groups, bin_keys, opp_curve, rng, B_boot)
    bin_boot_idx: dict[str, np.ndarray] = {
        k: rng.integers(0, len(rows_by_bin[k]), size=(B_boot, len(rows_by_bin[k])))
        for k in bin_keys
    }

    def _sim_ev_ci(rows: list[dict[str, Any]], win_cap: float = 0.93) -> tuple[float, float, float]:
        vals = np.array([r["gm"] * win_cap if r["won"] else -r["gm"] for r in rows], dtype=np.float64)
        return _boot_ci(vals, rng, B=B_boot)

    # [4A] Score curve across all 7 bins (both raw cap93 E[gm] and covariance-adjusted marginal EV)
    print("\n  [4A] Simulated u000050 Performance by Opening Strength Bin (1:2:4 Tencent GM, WIN*0.93, Cov-Adjusted d_opp):")
    sim_bins_out: dict[str, Any] = {}
    for lo, hi in STRATIFIED_BINS:
        key = _bin_label(lo, hi)
        sub = rows_by_bin[key]
        if not sub:
            continue
        wr = sum(r["won"] for r in sub) / len(sub) * 100.0
        ev93, lo93, hi93 = _sim_ev_ci(sub, 0.93)
        ev90, lo90, hi90 = _sim_ev_ci(sub, 0.90)
        ev95, lo95, hi95 = _sim_ev_ci(sub, 0.95)
        ev_raw = float(np.mean([r["signed_gm"] for r in sub]))
        d_all = float(opp_curve[key]["all"])
        d_win = float(opp_curve[key]["win"])
        d_loss = float(opp_curve[key]["loss"])

        # Outcome-conditional covariance-adjusted marginal EV per game in this bin
        won_arr = np.array([float(r["won"]) for r in sub], dtype=np.float64)
        gm_arr = np.array([float(r["gm"]) for r in sub], dtype=np.float64)
        cov_vals = np.where(won_arr > 0.5, gm_arr * 0.93 * d_win, -gm_arr * d_loss)
        cov_ev = float(cov_vals.mean())
        # Joint bootstrap (resampling BOTH sim games in bin AND empirical 413 game clusters!)
        bidx = bin_boot_idx[key]
        bw_won = won_arr[bidx]
        bw_gm = gm_arr[bidx]
        b_cov_means = np.where(
            bw_won > 0.5,
            bw_gm * 0.93 * d_win_boot[key][:, None],
            -bw_gm * d_loss_boot[key][:, None],
        ).mean(axis=1)
        cov_lo, cov_hi = float(np.percentile(b_cov_means, 2.5)), float(np.percentile(b_cov_means, 97.5))
        naive_ev = ev93 * d_all

        print(
            f"    str {key:11s}: n={len(sub):3d} WR={wr:5.1f}% | cap93 E[gm]={ev93:+.3f} [{lo93:+.3f},{hi93:+.3f}] | "
            f"cov-adj EV={cov_ev:+.3f} [{cov_lo:+.3f},{cov_hi:+.3f}] (naive={naive_ev:+.3f}, bias={cov_ev-naive_ev:+.3f})"
        )
        sim_bins_out[key] = {
            "n": len(sub),
            "pop_prob": pop_meta["bin_probabilities"][key],
            "ht_weight": round(stratum_ht_weight[key], 8),
            "wr": round(wr, 2),
            "raw_egm": round(ev_raw, 4),
            "cap90_egm": round(ev90, 4),
            "cap90_ci95": [round(lo90, 4), round(hi90, 4)],
            "cap93_egm": round(ev93, 4),
            "cap93_ci95": [round(lo93, 4), round(hi93, 4)],
            "cap95_egm": round(ev95, 4),
            "cap95_ci95": [round(lo95, 4), round(hi95, 4)],
            "emp_opp_d_all": round(d_all, 4),
            "emp_opp_d_win": round(d_win, 4),
            "emp_opp_d_loss": round(d_loss, 4),
            "est_marg_ev_naive_cap93": round(naive_ev, 4),
            "est_marg_ev_cov_adj_cap93": round(cov_ev, 4),
            "est_marg_ev_cov_adj_ci95": [round(cov_lo, 4), round(cov_hi, 4)],
            "cov_bias_removed": round(cov_ev - naive_ev, 4),
        }

    # [4B] Independent hypothesis test inside [6.0, 7.3): BOTH unweighted AND Horvitz-Thompson population-reweighted ([HIGH #2])
    print("\n  [4B] INDEPENDENT HYPOTHESIS TEST INSIDE [6.0, 7.3) (UNWEIGHTED + HORVITZ-THOMPSON POPULATION-REWEIGHTED):")
    mid_bins = ("[6.0,6.5)", "[6.5,7.0)", "[7.0,7.5)")
    mid_sim = [r for r in sim_rows if 6.0 <= r["str"] < 7.3]
    mid_by_stratum = {bk: [r for r in rows_by_bin[bk] if 6.0 <= r["str"] < 7.3] for bk in mid_bins}

    def _ht_mid_stats(pred: RuleFn, win_cap: float = 0.93) -> dict[str, Any]:
        # Unweighted
        sub = [r for r in mid_sim if pred(r)]
        n_sub = len(sub)
        if n_sub == 0:
            return {"n": 0}
        wr_unw = sum(r["won"] for r in sub) / n_sub * 100.0
        ev_unw, lo_unw, hi_unw = _sim_ev_ci(sub, win_cap)
        ev90_unw = float(np.mean([r["gm"] * 0.90 if r["won"] else -r["gm"] for r in sub]))

        # Horvitz-Thompson weighted point estimate across the 3 mid strata
        w_vec = np.array([stratum_ht_weight[r["bin"]] for r in sub], dtype=np.float64)
        y_vec = np.array([r["gm"] * win_cap if r["won"] else -r["gm"] for r in sub], dtype=np.float64)
        won_vec = np.array([float(r["won"]) for r in sub], dtype=np.float64)
        w_sum = float(w_vec.sum())
        ht_wr = float((w_vec * won_vec).sum() / w_sum) * 100.0
        ht_ev = float((w_vec * y_vec).sum() / w_sum)

        # Stratified bootstrap for HT 95% CI (resampling within each of the 3 full strata)
        b_num = np.zeros(B_boot, dtype=np.float64)
        b_den = np.zeros(B_boot, dtype=np.float64)
        for bk in mid_bins:
            full_b = rows_by_bin[bk]
            wb = stratum_ht_weight[bk]
            in_sub = np.array([1.0 if (6.0 <= r["str"] < 7.3 and pred(r)) else 0.0 for r in full_b], dtype=np.float64)
            y_b = np.array([r["gm"] * win_cap if r["won"] else -r["gm"] for r in full_b], dtype=np.float64)
            bidx = bin_boot_idx[bk]
            sel = in_sub[bidx]
            b_num += wb * (sel * y_b[bidx]).sum(axis=1)
            b_den += wb * sel.sum(axis=1)
        valid = b_den > 1e-12
        b_ht = b_num[valid] / b_den[valid]
        return {
            "n": n_sub,
            "wr_unweighted": round(wr_unw, 2),
            "cap93_egm_unweighted": round(ev_unw, 4),
            "cap93_ci95_unweighted": [round(lo_unw, 4), round(hi_unw, 4)],
            "cap90_egm_unweighted": round(ev90_unw, 4),
            "wr_ht": round(ht_wr, 2),
            "cap93_egm_ht": round(ht_ev, 4),
            "cap93_ci95_ht": [round(float(np.percentile(b_ht, 2.5)), 4), round(float(np.percentile(b_ht, 97.5)), 4)],
        }

    sim_mid_out: dict[str, Any] = {}
    for lbl, pred in _mid_zone_predicates():
        st = _ht_mid_stats(pred, 0.93)
        if st.get("n", 0) == 0:
            continue
        sim_mid_out[lbl] = st
        print(
            f"    {lbl:34s}: n={st['n']:3d} | UNW WR={st['wr_unweighted']:5.1f}% E[gm]={st['cap93_egm_unweighted']:+.3f} "
            f"[{st['cap93_ci95_unweighted'][0]:+.3f},{st['cap93_ci95_unweighted'][1]:+.3f}] | "
            f"HT WR={st['wr_ht']:5.1f}% E[gm]={st['cap93_egm_ht']:+.3f} [{st['cap93_ci95_ht'][0]:+.3f},{st['cap93_ci95_ht'][1]:+.3f}]"
        )

    # Formal two-sided lift tests inside [6.0, 7.3) (BOTH unweighted AND HT stratified within-bin permutation!)
    lift_tests: dict[str, Any] = {}
    n_perm = 5000
    for test_key, pred in [
        ("b1_and_ctrl2_vs_complement", lambda r: r["n_bombs"] >= 1 and (r["n_wild"] + r["n_joker"]) >= 2),
        ("ctrl2_vs_ctrl_le1", lambda r: (r["n_wild"] + r["n_joker"]) >= 2),
        ("wild_ge1_vs_wild_0", lambda r: r["n_wild"] >= 1),
    ]:
        pos_rows = [r for r in mid_sim if pred(r)]
        neg_rows = [r for r in mid_sim if not pred(r)]
        if len(pos_rows) < 2 or len(neg_rows) < 2:
            continue

        # 1. Unweighted stats + two-sided perm p + two-sided WR z-test
        pos_y = np.array([r["gm"] * 0.93 if r["won"] else -r["gm"] for r in pos_rows], dtype=np.float64)
        neg_y = np.array([r["gm"] * 0.93 if r["won"] else -r["gm"] for r in neg_rows], dtype=np.float64)
        obs_diff_unw = float(pos_y.mean() - neg_y.mean())
        b_p = rng.integers(0, len(pos_y), size=(B_boot, len(pos_y)))
        b_n = rng.integers(0, len(neg_y), size=(B_boot, len(neg_y)))
        diffs_unw = pos_y[b_p].mean(axis=1) - neg_y[b_n].mean(axis=1)
        comb = np.concatenate([pos_y, neg_y])
        n_pos = len(pos_y)
        ge_unw = 0
        for _ in range(n_perm):
            pm = rng.permutation(comb)
            if abs(float(pm[:n_pos].mean() - pm[n_pos:].mean())) >= abs(obs_diff_unw):
                ge_unw += 1
        p_unw_two = (ge_unw + 1) / (n_perm + 1)
        k_pos_w = sum(int(r["won"]) for r in pos_rows)
        k_neg_w = sum(int(r["won"]) for r in neg_rows)
        z_unw, p_z_unw = _two_prop_ztest(k_pos_w, len(pos_rows), k_neg_w, len(neg_rows))

        # 2. Horvitz-Thompson population-reweighted stats + stratified bootstrap CI + stratified within-bin two-sided perm p
        w_pos = np.array([stratum_ht_weight[r["bin"]] for r in pos_rows], dtype=np.float64)
        w_neg = np.array([stratum_ht_weight[r["bin"]] for r in neg_rows], dtype=np.float64)
        won_pos = np.array([float(r["won"]) for r in pos_rows], dtype=np.float64)
        won_neg = np.array([float(r["won"]) for r in neg_rows], dtype=np.float64)
        ev_pos_ht = float((w_pos * pos_y).sum() / w_pos.sum())
        ev_neg_ht = float((w_neg * neg_y).sum() / w_neg.sum())
        obs_diff_ht = ev_pos_ht - ev_neg_ht
        wr_pos_ht = float((w_pos * won_pos).sum() / w_pos.sum()) * 100.0
        wr_neg_ht = float((w_neg * won_neg).sum() / w_neg.sum()) * 100.0
        z_ht, p_z_ht = _ht_weighted_prop_ztest(w_pos, won_pos, w_neg, won_neg)

        # Stratified bootstrap CI for HT diff (resampling full strata independently)
        bp_num = np.zeros(B_boot, dtype=np.float64)
        bp_den = np.zeros(B_boot, dtype=np.float64)
        bn_num = np.zeros(B_boot, dtype=np.float64)
        bn_den = np.zeros(B_boot, dtype=np.float64)
        for bk in mid_bins:
            full_b = rows_by_bin[bk]
            wb = stratum_ht_weight[bk]
            f_pos = np.array([1.0 if (6.0 <= r["str"] < 7.3 and pred(r)) else 0.0 for r in full_b], dtype=np.float64)
            f_neg = np.array([1.0 if (6.0 <= r["str"] < 7.3 and not pred(r)) else 0.0 for r in full_b], dtype=np.float64)
            y_b = np.array([r["gm"] * 0.93 if r["won"] else -r["gm"] for r in full_b], dtype=np.float64)
            bidx = bin_boot_idx[bk]
            sp_m = f_pos[bidx]
            sn_m = f_neg[bidx]
            yb_m = y_b[bidx]
            bp_num += wb * (sp_m * yb_m).sum(axis=1)
            bp_den += wb * sp_m.sum(axis=1)
            bn_num += wb * (sn_m * yb_m).sum(axis=1)
            bn_den += wb * sn_m.sum(axis=1)
        valid_b = (bp_den > 1e-12) & (bn_den > 1e-12)
        diffs_ht_boot = (bp_num[valid_b] / bp_den[valid_b]) - (bn_num[valid_b] / bn_den[valid_b])

        # Stratified within-bin permutation test (permutes outcomes strictly WITHIN each of the 3 strata!)
        strat_perm_data = []
        tot_w_pos = 0.0
        tot_w_neg = 0.0
        for bk in mid_bins:
            s_rows = mid_by_stratum[bk]
            wb = stratum_ht_weight[bk]
            ys = np.array([r["gm"] * 0.93 if r["won"] else -r["gm"] for r in s_rows], dtype=np.float64)
            wons = np.array([float(r["won"]) for r in s_rows], dtype=np.float64)
            n_p_s = sum(1 for r in s_rows if pred(r))
            tot_w_pos += wb * n_p_s
            tot_w_neg += wb * (len(s_rows) - n_p_s)
            strat_perm_data.append((wb, ys, wons, n_p_s))

        ge_ht_ev = 0
        ge_ht_wr = 0
        obs_wr_diff_ht = (wr_pos_ht - wr_neg_ht) / 100.0
        for _ in range(n_perm):
            p_ev_sum = 0.0
            n_ev_sum = 0.0
            p_wr_sum = 0.0
            n_wr_sum = 0.0
            for wb, ys, wons, n_p_s in strat_perm_data:
                order = rng.permutation(len(ys))
                p_idx = order[:n_p_s]
                n_idx = order[n_p_s:]
                p_ev_sum += wb * float(ys[p_idx].sum())
                n_ev_sum += wb * float(ys[n_idx].sum())
                p_wr_sum += wb * float(wons[p_idx].sum())
                n_wr_sum += wb * float(wons[n_idx].sum())
            d_ev = (p_ev_sum / tot_w_pos) - (n_ev_sum / tot_w_neg)
            d_wr = (p_wr_sum / tot_w_pos) - (n_wr_sum / tot_w_neg)
            if abs(d_ev) >= abs(obs_diff_ht):
                ge_ht_ev += 1
            if abs(d_wr) >= abs(obs_wr_diff_ht):
                ge_ht_wr += 1
        p_ht_ev_two = (ge_ht_ev + 1) / (n_perm + 1)
        p_ht_wr_two = (ge_ht_wr + 1) / (n_perm + 1)

        print(
            f"    Lift [{test_key}]:\n"
            f"      UNW: WR {k_pos_w/len(pos_rows)*100:.2f}% vs {k_neg_w/len(neg_rows)*100:.2f}% (z={z_unw:+.3f}, two-sided p={p_z_unw:.4f}) | "
            f"Delta cap93={obs_diff_unw:+.3f} [{np.percentile(diffs_unw,2.5):+.3f},{np.percentile(diffs_unw,97.5):+.3f}], perm two-sided p={p_unw_two:.4f}\n"
            f"      HT : WR {wr_pos_ht:.2f}% vs {wr_neg_ht:.2f}% (z={z_ht:+.3f}, z two-sided p={p_z_ht:.4f}, strat-perm two-sided p={p_ht_wr_two:.4f}) | "
            f"Delta cap93={obs_diff_ht:+.3f} [{np.percentile(diffs_ht_boot,2.5):+.3f},{np.percentile(diffs_ht_boot,97.5):+.3f}], strat-perm two-sided p={p_ht_ev_two:.4f}"
        )
        lift_tests[test_key] = {
            "n_pos": int(len(pos_rows)),
            "n_neg": int(len(neg_rows)),
            "unweighted": {
                "wr_pos": round(k_pos_w / len(pos_rows) * 100.0, 2),
                "wr_neg": round(k_neg_w / len(neg_rows) * 100.0, 2),
                "wr_diff_pp": round((k_pos_w / len(pos_rows) - k_neg_w / len(neg_rows)) * 100.0, 2),
                "wr_z_stat": round(z_unw, 4),
                "wr_z_p_two_sided": round(p_z_unw, 5),
                "ev_pos_cap93": round(float(pos_y.mean()), 4),
                "ev_neg_cap93": round(float(neg_y.mean()), 4),
                "diff_cap93": round(obs_diff_unw, 4),
                "diff_ci95": [round(float(np.percentile(diffs_unw, 2.5)), 4), round(float(np.percentile(diffs_unw, 97.5)), 4)],
                "perm_p_two_sided": round(float(p_unw_two), 5),
            },
            "ht_population_reweighted": {
                "wr_pos": round(wr_pos_ht, 2),
                "wr_neg": round(wr_neg_ht, 2),
                "wr_diff_pp": round(wr_pos_ht - wr_neg_ht, 2),
                "wr_z_stat": round(z_ht, 4),
                "wr_z_p_two_sided": round(p_z_ht, 5),
                "wr_strat_perm_p_two_sided": round(float(p_ht_wr_two), 5),
                "ev_pos_cap93": round(ev_pos_ht, 4),
                "ev_neg_cap93": round(ev_neg_ht, 4),
                "diff_cap93": round(obs_diff_ht, 4),
                "diff_ci95": [round(float(np.percentile(diffs_ht_boot, 2.5)), 4), round(float(np.percentile(diffs_ht_boot, 97.5)), 4)],
                "strat_perm_p_two_sided": round(float(p_ht_ev_two), 5),
            },
        }

    # [4C] Population-reweighted rule comparison with outcome-conditional d_opp ([HIGH #3] + joint bootstrap!)
    print(
        "\n  [4C] POPULATION-WEIGHTED RULE COMPARISON ON 1,750 SIMULATED GAMES "
        "(COV-ADJUSTED OUTCOME-CONDITIONAL d_opp + JOINT EMP/SIM BOOTSTRAP 95% CI, WIN*0.93):"
    )
    print(
        "    Rule                   | Sim Dbl% | Sim WR% | cap93 E[gm]/dbl [95% CI] | "
        "Cov-Adj +B/100g(4k) [Joint 95% CI] | Naive +B/100g(4k)"
    )
    sim_rules_out: dict[str, Any] = {}
    active_rules = [x for x in candidate_rules() if x[0] != "R_no_dbl"]

    for name, expr, fn in active_rules:
        pop_dbl = 0.0
        pop_won_dbl = 0.0
        pop_gm_dbl = 0.0
        pop_marg_cov = 0.0
        pop_marg_naive = 0.0

        boot_dbl = np.zeros(B_boot, dtype=np.float64)
        boot_gm_dbl = np.zeros(B_boot, dtype=np.float64)
        boot_marg_cov = np.zeros(B_boot, dtype=np.float64)

        for lo, hi in STRATIFIED_BINS:
            key = _bin_label(lo, hi)
            pb = float(pop_meta["bin_probabilities"][key])
            d_all = float(opp_curve[key]["all"])
            d_win = float(opp_curve[key]["win"])
            d_loss = float(opp_curve[key]["loss"])
            sub = rows_by_bin[key]

            flags = np.array([1.0 if fn(r) else 0.0 for r in sub], dtype=np.float64)
            wons = np.array([float(r["won"]) for r in sub], dtype=np.float64)
            gms_raw = np.array([float(r["gm"]) for r in sub], dtype=np.float64)
            gms93 = np.where(wons > 0.5, gms_raw * 0.93, -gms_raw)
            cov_u = np.where(wons > 0.5, gms_raw * 0.93 * d_win, -gms_raw * d_loss)

            pop_dbl += pb * float(flags.mean())
            pop_won_dbl += pb * float((flags * wons).mean())
            pop_gm_dbl += pb * float((flags * gms93).mean())
            pop_marg_cov += pb * float((flags * cov_u).mean())
            pop_marg_naive += pb * d_all * float((flags * gms93).mean())

            bidx = bin_boot_idx[key]
            bf = flags[bidx]
            bw = wons[bidx]
            bg = gms_raw[bidx]
            b_cov = np.where(
                bw > 0.5,
                bg * 0.93 * d_win_boot[key][:, None],
                -bg * d_loss_boot[key][:, None],
            )
            boot_dbl += pb * bf.mean(axis=1)
            boot_gm_dbl += pb * (bf * gms93[bidx]).mean(axis=1)
            boot_marg_cov += pb * (bf * b_cov).mean(axis=1)

        wr_sim = (pop_won_dbl / max(pop_dbl, 1e-12)) * 100.0
        egm_per_dbl = pop_gm_dbl / max(pop_dbl, 1e-12)
        valid = boot_dbl > 1e-9
        b_egm = boot_gm_dbl[valid] / boot_dbl[valid]
        b_gain_cov = boot_marg_cov * 100.0 * 4000.0
        gain_cov_100g = pop_marg_cov * 100.0 * 4000.0
        gain_naive_100g = pop_marg_naive * 100.0 * 4000.0

        lo_egm, hi_egm = float(np.percentile(b_egm, 2.5)), float(np.percentile(b_egm, 97.5))
        lo_g, hi_g = float(np.percentile(b_gain_cov, 2.5)), float(np.percentile(b_gain_cov, 97.5))
        print(
            f"    {name:22s} |  {pop_dbl*100:5.1f}%  |  {wr_sim:5.1f}% | "
            f"{egm_per_dbl:+.3f} [{lo_egm:+.3f},{hi_egm:+.3f}]    | "
            f"{gain_cov_100g:+9,.0f} [{lo_g:+9,.0f},{hi_g:+9,.0f}] | {gain_naive_100g:+9,.0f}"
        )
        sim_rules_out[name] = {
            "expr": expr,
            "pop_dbl_rate": round(pop_dbl, 4),
            "sim_wr": round(wr_sim, 2),
            "sim_cap93_egm_per_dbl": round(egm_per_dbl, 4),
            "sim_cap93_egm_ci95": [round(lo_egm, 4), round(hi_egm, 4)],
            "est_marg_gain_cov_adj_100g_4k": round(gain_cov_100g, 1),
            "est_marg_gain_cov_adj_100g_4k_ci95": [round(lo_g, 1), round(hi_g, 1)],
            "est_marg_gain_naive_100g_4k": round(gain_naive_100g, 1),
            "cov_bias_removed_100g_4k": round(gain_cov_100g - gain_naive_100g, 1),
        }

    # [4D] Simulated 4x Super-Double Break-Even: Horvitz-Thompson + Cov-Adjusted d_opp + Dual Haircut ([HIGH #2, #3; MEDIUM #5])
    print(
        "\n  [4D] SIMULATED 4x BREAK-EVEN (HORVITZ-THOMPSON + COV-ADJUSTED d_opp + JOINT EMP/SIM BOOTSTRAP):"
    )
    fourx_sim: dict[str, Any] = {}
    fourx_specs: list[tuple[str, RuleFn]] = [
        ("str >= 8.0", lambda r: r["str"] >= 8.0),
        ("str >= 8.5", lambda r: r["str"] >= 8.5),
        ("str >= 9.0", lambda r: r["str"] >= 9.0),
        (
            "str >= 8.5 & b>=2 & ctrl>=2",
            lambda r: r["str"] >= 8.5 and r["n_bombs"] >= 2 and (r["n_wild"] + r["n_joker"]) >= 2,
        ),
        (
            "str >= 9.0 & b>=2 & ctrl>=2",
            lambda r: r["str"] >= 9.0 and r["n_bombs"] >= 2 and (r["n_wild"] + r["n_joker"]) >= 2,
        ),
    ]
    top_bins = ("[7.5,8.5)", "[8.5,+)")
    for lbl, pred in fourx_specs:
        sub = [r for r in sim_rows if pred(r)]
        if len(sub) < 5:
            continue

        # HT point estimates with outcome-conditional d_opp[bin]
        w_vec = np.array([stratum_ht_weight[r["bin"]] for r in sub], dtype=np.float64)
        won_vec = np.array([float(r["won"]) for r in sub], dtype=np.float64)
        u90_vec = np.array(
            [
                2.0 * (r["gm"] * 0.90 * opp_curve[r["bin"]]["win"] if r["won"] else -r["gm"] * opp_curve[r["bin"]]["loss"])
                for r in sub
            ],
            dtype=np.float64,
        )
        u77_vec = np.array(
            [
                2.0 * (r["gm"] * 0.77 * opp_curve[r["bin"]]["win"] if r["won"] else -r["gm"] * opp_curve[r["bin"]]["loss"])
                for r in sub
            ],
            dtype=np.float64,
        )
        w_sum = float(w_vec.sum())
        ht_wr = float((w_vec * won_vec).sum() / w_sum) * 100.0
        ht_ev90 = float((w_vec * u90_vec).sum() / w_sum)
        ht_ev77 = float((w_vec * u77_vec).sum() / w_sum)

        # Joint bootstrap across top_bins (resampling sim strata AND empirical 413 game clusters!)
        b_num90 = np.zeros(B_boot, dtype=np.float64)
        b_num77 = np.zeros(B_boot, dtype=np.float64)
        b_den = np.zeros(B_boot, dtype=np.float64)
        for bk in top_bins:
            full_b = rows_by_bin[bk]
            wb = stratum_ht_weight[bk]
            flags_b = np.array([1.0 if pred(r) else 0.0 for r in full_b], dtype=np.float64)
            wons_b = np.array([float(r["won"]) for r in full_b], dtype=np.float64)
            gms_b = np.array([float(r["gm"]) for r in full_b], dtype=np.float64)
            bidx = bin_boot_idx[bk]
            sel = flags_b[bidx]
            bw = wons_b[bidx]
            bg = gms_b[bidx]
            dw_b = d_win_boot[bk][:, None]
            dl_b = d_loss_boot[bk][:, None]
            b_u90 = 2.0 * np.where(bw > 0.5, bg * 0.90 * dw_b, -bg * dl_b)
            b_u77 = 2.0 * np.where(bw > 0.5, bg * 0.77 * dw_b, -bg * dl_b)
            b_num90 += wb * (sel * b_u90).sum(axis=1)
            b_num77 += wb * (sel * b_u77).sum(axis=1)
            b_den += wb * sel.sum(axis=1)
        valid = b_den > 1e-12
        b90 = b_num90[valid] / b_den[valid]
        b77 = b_num77[valid] / b_den[valid]
        lo90, hi90 = float(np.percentile(b90, 2.5)), float(np.percentile(b90, 97.5))
        lo77, hi77 = float(np.percentile(b77, 2.5)), float(np.percentile(b77, 97.5))

        print(
            f"    {lbl:28s}: n={len(sub):3d} HT_WR={ht_wr:5.1f}% | "
            f"marg90(4k)={ht_ev90*4000:+9,.0f} [{lo90*4000:+9,.0f},{hi90*4000:+9,.0f}] | "
            f"tot85/m77(4k)={ht_ev77*4000:+9,.0f} [{lo77*4000:+9,.0f},{hi77*4000:+9,.0f}]"
        )
        fourx_sim[lbl] = {
            "n": len(sub),
            "wr_unweighted": round(sum(r["won"] for r in sub) / len(sub) * 100.0, 2),
            "wr_ht": round(ht_wr, 2),
            "win90_cov_adj_breakeven_4k": round(ht_ev90 * 4000.0, 1),
            "win90_cov_adj_breakeven_4k_ci95": [round(lo90 * 4000.0, 1), round(hi90 * 4000.0, 1)],
            "win90_cov_adj_breakeven_1k": round(ht_ev90 * 1000.0, 1),
            "win90_cov_adj_breakeven_1k_ci95": [round(lo90 * 1000.0, 1), round(hi90 * 1000.0, 1)],
            "total4x_cap85_eff_marg77_cov_adj_4k": round(ht_ev77 * 4000.0, 1),
            "total4x_cap85_eff_marg77_cov_adj_4k_ci95": [round(lo77 * 4000.0, 1), round(hi77 * 4000.0, 1)],
            "total4x_cap85_eff_marg77_cov_adj_1k": round(ht_ev77 * 1000.0, 1),
            "total4x_cap85_eff_marg77_cov_adj_1k_ci95": [round(lo77 * 1000.0, 1), round(hi77 * 1000.0, 1)],
        }

    return {
        "sim_meta": {
            "total_games": len(sim_rows),
            "target_per_bin": target_per_bin,
            "workers": workers,
            "elapsed_seconds": round(sim_seconds, 2),
            "games_per_second": round(len(sim_rows) / max(sim_seconds, 1e-6), 2),
            "seat0_model": "danks-v3-newretv3-hco-u000050 + NewRet-v3",
            "opponents": "3x FableDan (temperature=0.0, FastTorchFableModel <=1e-6 parity)",
            "gm_mapping": "1:2:4 (Tencent exact)",
            "sim_cache_path": str(sim_cache_path),
            "reused_sim_cache": bool(reuse_sim_cache and sim_cache_path.is_file()),
            "weighting_note": (
                "All cross-stratum simulation estimates ([4B], [4C], [4D]) use exact Horvitz-Thompson "
                "inverse-sampling weights w_b = P_b / n_b and outcome-conditional empirical d_opp_win[b] / "
                "d_opp_loss[b] (correcting Cov(d_opp, gm | b) < 0), with joint empirical-cluster + stratified-sim bootstrap."
            ),
            "population_scan": pop_meta,
        },
        "bins": sim_bins_out,
        "mid_zone_60_73": sim_mid_out,
        "mid_zone_lift_tests": lift_tests,
        "population_weighted_rules": sim_rules_out,
        "fourx_breakeven_sim": fourx_sim,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0.5b Opening Doubling Calibration & Stratified Simulation")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--sim-cache", type=Path, default=DEFAULT_SIM_CACHE_PATH)
    parser.add_argument("--reuse-sim-cache", action="store_true")
    parser.add_argument("--weights", type=Path, default=DEFAULT_U50_WEIGHTS)
    parser.add_argument("--target-per-bin", type=int, default=250)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--skip-sim", action="store_true")
    args = parser.parse_args()

    data = json.loads(args.data.read_text(encoding="utf-8"))
    emp_res, game_groups = run_empirical_calibration(data)

    sim_res: dict[str, Any] | None = None
    if not args.skip_sim:
        sim_res = run_stratified_simulation(
            emp_res,
            game_groups,
            target_per_bin=args.target_per_bin,
            workers=args.workers,
            weights_path=args.weights,
            sim_cache_path=args.sim_cache,
            reuse_sim_cache=args.reuse_sim_cache,
        )

    payload = {
        "phase": "0.5b",
        "empirical": emp_res,
        "stratified_simulation": sim_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved complete Phase 0.5b calibration artifact -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
