"""Steps 1-3 Zero-Training Defect Diagnostic & Full-Game Partner-Belief Probe for Dual Shared-Hand.

Executes on Dev 615M mirrored CRN deals (zero training compute):
  - Step 1 (Defect Localization): Runs blind frozen `v51-dual-u0080` while passively recording
    exact C++20 `action_synergy [N, 16]` on seats 0 & 2 to quantify 4 concrete cooperation
    defects:
      1. Missed 1-turn partner finish feed rate (free lead when a legal non-bomb feed lets
         partner beat & finish immediately).
      2. Redundant bomb rate (bombing when partner had a non-bomb or cheaper-bomb answer).
      3. Pass-forcing-partner-bomb rate (passing with non-bomb options when partner must bomb).
      4. Own-1st -> Double-Up conversion rate & Opp-1st -> Salvage (non-DL) rate.
  - Step 2 & 3 (Zero-Training Full-Game Validation): Runs the EXACT same frozen `u0080`
    weights with `use_partner_belief_override=True` (zero parameter updates, zero OOD on 606d)
    on identical mirrored deals vs `u0080` and vs `V4.6`, reporting deal-clustered 95% CI `ΔG`,
    Saved vs Harmed deals, and movement on the 4 cooperation metrics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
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
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_FREE_LEAD_CTX,
    ACTION_COL_IS_PASS,
    CARD_DIM,
    SYN_COL_BOMB_PARTNER_CHEAPER,
    SYN_COL_EXACT_FEED_WEAK,
    SYN_COL_PARTNER_FINISH_1T_NB,
    SYN_COL_PASS_PARTNER_NEEDS_BOMB,
)
from DanKS_v5.model.network import DanKSv5Net, ModelConfig, load_deploy_checkpoint
from DanKS_v5.model.v46_adapter import load_v46_adapter
from DanKS_v5.rl.gpu_batch_runner import (
    GPUBatchRunnerV5,
    SLOT_PFSP_0,
    SLOT_V5_CURRENT,
    SLOT_V46_CHAMP,
)

DEFAULT_U0080_CKPT = _REPO_ROOT / "runs/v51_step3_kaggle_out/out/dual_50k_s1/deploy_actor_u0080.pt"
DEFAULT_V46_CKPT = _REPO_ROOT / "runs/v46_cf_pi_eval/v46_r2_iter03_best_cand.pt"
EXPECTED_U0080_SHA256 = "c1c0f2fc9d7f8f831dfb69e7f2954b538974fdabfd370cab4166d63b70d5b760"


def make_deals_v5(seed_start: int, n_deals: int) -> list[dict[str, Any]]:
    """Pre-generate deterministic Guandan deals using C++20 ``danks_v5`` ``FastTable`` (zero v4.data deps)."""
    cpp = native_bridge.require_native_module()
    FastTable = cpp.FastTable
    deals: list[dict[str, Any]] = []
    for g in range(int(n_deals)):
        tmp = FastTable(512)
        tmp.reset_seeded(int(seed_start + g), g % 13, g % 4, 0)
        h54 = tmp.hands_54()
        dealt = np.zeros((4, 27), dtype=np.uint8)
        for s in range(4):
            cs: list[int] = []
            for cid in range(CARD_DIM):
                cs.extend([cid] * int(h54[s, cid]))
            dealt[s, :] = np.asarray(cs, dtype=np.uint8)
        deals.append(
            {
                "seed": int(seed_start + g),
                "lvl_idx": int(tmp.level_idx),
                "fp": int(tmp.first_player),
                "dealt": dealt,
            }
        )
    return deals


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_sha256(
    path: Path,
    expected_sha256: str | None,
    *,
    label: str = "checkpoint",
) -> str:
    """Verify file existence and optional full SHA-256 digest; fail closed on mismatch."""
    if not path.is_file():
        raise FileNotFoundError(f"Required {label} not found: {path}")
    actual = sha256_file(path)
    exp = (expected_sha256 or "").strip().lower()
    if exp and actual.lower() != exp:
        raise RuntimeError(
            f"{label} SHA-256 mismatch for {path}: expected {exp}, got {actual}"
        )
    return actual


def _ci_stats(vals: np.ndarray) -> dict[str, Any]:
    n = int(len(vals))
    mean = float(np.mean(vals)) if n > 0 else 0.0
    sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 0 else 0.0
    return {
        "n_deals": n,
        "mean": round(mean, 5),
        "sd_deal": round(sd, 5),
        "se": round(se, 5),
        "ci95": [round(mean - 1.96 * se, 5), round(mean + 1.96 * se, 5)],
    }


def compute_coop_defect_metrics(packed: dict[str, np.ndarray] | None, summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute 4 cooperation defect metrics + full rank distribution + per-game digest."""
    g_hist: Counter[int] = Counter()
    deal_g_map: dict[int, list[float]] = {}
    ordered_summaries = sorted(summaries, key=lambda item: int(item["episode_id"]))
    per_game_records: list[dict[str, Any]] = []
    per_game_g: list[int] = []
    digest_h = hashlib.sha256()
    for s in ordered_summaries:
        ep_id = int(s["episode_id"])
        g0 = int(s["bean_mult"][0])
        seat_shift = int(s["seat_shift"])
        steps = int(s["steps"])
        dec_steps = int(s["decision_steps"])
        finish_order = [int(x) for x in s["finish_order"]]
        seed_val = int(s["seed"])
        g_hist[g0] += 1
        d_idx = ep_id // 2
        deal_g_map.setdefault(d_idx, []).append(float(g0))
        per_game_g.append(g0)
        rec = {
            "episode_id": ep_id,
            "deal_idx": d_idx,
            "seed": seed_val,
            "seat_shift": seat_shift,
            "g0": g0,
            "finish_order": finish_order,
            "steps": steps,
            "decision_steps": dec_steps,
        }
        per_game_records.append(rec)
        digest_h.update(
            f"{ep_id}|{seed_val}|{seat_shift}|{g0}|{finish_order}|{steps}|{dec_steps}\n".encode("ascii")
        )

    n_games = len(ordered_summaries)
    n_deals = len(deal_g_map)
    deal_means = np.array([np.mean(deal_g_map[k]) for k in sorted(deal_g_map.keys())], dtype=np.float64)
    team_first = g_hist[4] + g_hist[2] + g_hist[1]
    opp_first = g_hist[-4] + g_hist[-2] + g_hist[-1]

    out: dict[str, Any] = {
        "n_games": n_games,
        "n_deals": n_deals,
        "ev": _ci_stats(deal_means),
        "wr_pct": round(100.0 * team_first / max(1, n_games), 2),
        "dw_pct": round(100.0 * g_hist[4] / max(1, n_games), 2),
        "dl_pct": round(100.0 * g_hist[-4] / max(1, n_games), 2),
        "own_first_to_dw_pct": round(100.0 * g_hist[4] / max(1, team_first), 2),
        "opp_first_salvage_pct": round(100.0 * (opp_first - g_hist[-4]) / max(1, opp_first), 2),
        "opp_first_dl_pct": round(100.0 * g_hist[-4] / max(1, opp_first), 2),
        "g_hist": {str(k): int(g_hist[k]) for k in (-4, -2, -1, 1, 2, 4)},
        "deal_g_means": deal_means,
        "per_game_g": per_game_g,
        "per_game_digest_sha256": digest_h.hexdigest(),
        "per_game_records": per_game_records,
    }

    if packed is None or "action_synergy" not in packed:
        return out

    lengths = packed["lengths"]
    chosen = packed["chosen_local_idx"]
    flat_a = packed["flat_actions"]
    syn = packed["action_synergy"]
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])

    feed_1t_opps = 0
    feed_1t_hit = 0
    feed_weak_opps = 0
    feed_weak_hit = 0
    follow_bombs = 0
    redundant_bombs = 0
    pass_with_nb_opps = 0
    pass_forces_partner_bomb = 0
    decision_steps = 0

    for t in range(len(lengths)):
        n_act = int(lengths[t])
        if n_act <= 1:
            continue
        decision_steps += 1
        s0 = int(offsets[t])
        s1 = int(offsets[t + 1])
        ch = int(chosen[t])
        ch_abs = s0 + ch

        a_sl = flat_a[s0:s1]
        syn_sl = syn[s0:s1]
        is_free_lead = bool(a_sl[0, ACTION_COL_IS_FREE_LEAD_CTX] > 0.5)
        ch_is_pass = bool(a_sl[ch, ACTION_COL_IS_PASS] > 0.5)
        ch_is_bomb = bool(a_sl[ch, ACTION_COL_IS_BOMB_FAMILY] > 0.5)

        if is_free_lead:
            has_1t = bool((syn_sl[:, SYN_COL_PARTNER_FINISH_1T_NB] > 0.5).any())
            if has_1t:
                feed_1t_opps += 1
                if syn[ch_abs, SYN_COL_PARTNER_FINISH_1T_NB] > 0.5:
                    feed_1t_hit += 1
            has_weak = bool((syn_sl[:, SYN_COL_EXACT_FEED_WEAK] > 0.5).any())
            if has_weak:
                feed_weak_opps += 1
                if syn[ch_abs, SYN_COL_EXACT_FEED_WEAK] > 0.5:
                    feed_weak_hit += 1
        else:
            if ch_is_bomb:
                follow_bombs += 1
                if syn[ch_abs, SYN_COL_BOMB_PARTNER_CHEAPER] > 0.5:
                    redundant_bombs += 1
            # Check passing when we had a non-bomb non-pass alternative
            has_nb_alt = bool(
                ((a_sl[:, ACTION_COL_IS_PASS] < 0.5) & (a_sl[:, ACTION_COL_IS_BOMB_FAMILY] < 0.5)).any()
            )
            if has_nb_alt and ch_is_pass:
                pass_with_nb_opps += 1
                if syn[ch_abs, SYN_COL_PASS_PARTNER_NEEDS_BOMB] > 0.5:
                    pass_forces_partner_bomb += 1

    out["defects"] = {
        "decision_steps": decision_steps,
        "feed_1t_opps": feed_1t_opps,
        "feed_1t_hit_pct": round(100.0 * feed_1t_hit / max(1, feed_1t_opps), 2),
        "feed_1t_miss_pct": round(100.0 * (feed_1t_opps - feed_1t_hit) / max(1, feed_1t_opps), 2),
        "feed_weak_opps": feed_weak_opps,
        "feed_weak_hit_pct": round(100.0 * feed_weak_hit / max(1, feed_weak_opps), 2),
        "follow_bombs": follow_bombs,
        "redundant_bombs": redundant_bombs,
        "redundant_bomb_pct": round(100.0 * redundant_bombs / max(1, follow_bombs), 2),
        "pass_with_nb_opps": pass_with_nb_opps,
        "pass_forces_partner_bomb": pass_forces_partner_bomb,
        "pass_forces_partner_bomb_pct": round(
            100.0 * pass_forces_partner_bomb / max(1, pass_with_nb_opps), 2
        ),
    }
    return out


def _run_dual_matchup(
    *,
    deals: list[dict[str, Any]],
    team0_model: DanKSv5Net,
    team1_slot: int,
    runner: GPUBatchRunnerV5,
    pool: Any,
    record_team0: bool = True,
    team_shared_mask: int = 0b01,
) -> dict[str, Any]:
    cpp = native_bridge.require_native_module()
    runner.update_slot_weights(SLOT_V5_CURRENT, team0_model)

    specs = []
    ep_id = 0
    for d_idx, d in enumerate(deals):
        dealt = np.asarray(d["dealt"], dtype=np.uint8)
        lvl = int(d["lvl_idx"])
        fp = int(d["fp"])
        seed = int(d.get("seed", 615_000_000 + d_idx))
        for shift in (0, 1):
            specs.append(
                cpp.EpisodeSpec(
                    episode_id=ep_id,
                    seed=seed,
                    level_opt=lvl,
                    fp_opt=fp,
                    seat_shift=shift,
                    partner_mode=1,
                    opponent_bucket=0,
                    record_seat_mask=0b0101 if record_team0 else 0,
                    team_shared_mask=team_shared_mask,
                    seat_slot_id=(SLOT_V5_CURRENT, team1_slot, SLOT_V5_CURRENT, team1_slot),
                    seat_temp=(0.0, 0.0, 0.0, 0.0),
                    dealt_hands=dealt,
                )
            )
            ep_id += 1

    pool.start_episodes(specs)
    runner.run_pool(pool, min_batch=32, max_wait_us=250)
    packed, summaries = pool.drain_completed_rollout()
    return compute_coop_defect_metrics(packed, summaries)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Steps 1-3 Zero-Training Defect Diagnostic & Full-Game Partner-Belief Probe (615M Dev)."
    )
    parser.add_argument("--u0080-ckpt", type=Path, default=DEFAULT_U0080_CKPT)
    parser.add_argument("--expected-u0080-sha256", type=str, default=EXPECTED_U0080_SHA256)
    parser.add_argument("--allow-non-u0080", action="store_true")
    parser.add_argument("--v46-ckpt", type=Path, default=DEFAULT_V46_CKPT)
    parser.add_argument("--seed-base", type=int, default=615_000_000)
    parser.add_argument("--n-deals", type=int, default=400)
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp-dtype", type=str, default="float32")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    u0080_sha = verify_checkpoint_sha256(
        args.u0080_ckpt,
        None if args.allow_non_u0080 else args.expected_u0080_sha256,
        label="u0080 checkpoint",
    )
    cpp = native_bridge.require_native_module()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)

    u0080_blind, _ = load_deploy_checkpoint(args.u0080_ckpt, map_location="cpu")
    u0080_blind.eval()

    # Exact same u0080 weights, ONLY toggling use_partner_belief_override=True (zero new params!)
    ovr_cfg_d = u0080_blind.config.to_dict()
    ovr_cfg_d["use_partner_belief_override"] = True
    u0080_ovr = DanKSv5Net(ModelConfig.from_dict(ovr_cfg_d), deploy_only=True).eval()
    u0080_ovr.load_state_dict(u0080_blind.state_dict(), strict=True)

    v46_adapter, _ = load_v46_adapter(args.v46_ckpt, map_location=device)
    deals = make_deals_v5(args.seed_base, args.n_deals)
    for idx_d, d in enumerate(deals):
        d["seed"] = int(args.seed_base + idx_d)

    pool = cpp.VectorizedEnvPool(num_envs=args.num_envs, num_threads=args.num_threads)
    runner = GPUBatchRunnerV5(
        model_config=u0080_ovr.config,
        initial_v5_slots={
            SLOT_V5_CURRENT: u0080_blind,
            SLOT_PFSP_0: u0080_blind,
        },
        v46_adapter=v46_adapter,
        device=device,
        max_batch=128,
        max_actions_per_batch=32768,
        enable_shared_hand=True,
        amp_dtype=args.amp_dtype,
        allow_tf32=False,
    )

    try:
        print(f"[Step 1] Running blind u0080 vs u0080 ({args.n_deals} deals = {2 * args.n_deals} games) on {device}...", flush=True)
        blind_vs_u0080 = _run_dual_matchup(
            deals=deals,
            team0_model=u0080_blind,
            team1_slot=SLOT_PFSP_0,
            runner=runner,
            pool=pool,
            record_team0=True,
            team_shared_mask=0b01,  # passively records exact synergy while u0080_blind ignores it!
        )

        print(f"[Step 2-3a] Running ZERO-TRAIN OracleBelief(u0080) vs blind u0080 ({args.n_deals} deals)...", flush=True)
        ovr_vs_u0080 = _run_dual_matchup(
            deals=deals,
            team0_model=u0080_ovr,
            team1_slot=SLOT_PFSP_0,
            runner=runner,
            pool=pool,
            record_team0=True,
            team_shared_mask=0b01,
        )

        print(f"[Step 1b] Running blind u0080 vs V4.6 ({args.n_deals} deals)...", flush=True)
        blind_vs_v46 = _run_dual_matchup(
            deals=deals,
            team0_model=u0080_blind,
            team1_slot=SLOT_V46_CHAMP,
            runner=runner,
            pool=pool,
            record_team0=True,
            team_shared_mask=0b01,
        )

        print(f"[Step 2-3b] Running ZERO-TRAIN OracleBelief(u0080) vs V4.6 ({args.n_deals} deals)...", flush=True)
        ovr_vs_v46 = _run_dual_matchup(
            deals=deals,
            team0_model=u0080_ovr,
            team1_slot=SLOT_V46_CHAMP,
            runner=runner,
            pool=pool,
            record_team0=True,
            team_shared_mask=0b01,
        )
    finally:
        runner.close()
        pool.close()

    # Paired deal-by-deal deltas (OracleBelief - Blind)
    diff_u0080 = ovr_vs_u0080["deal_g_means"] - blind_vs_u0080["deal_g_means"]
    diff_v46 = ovr_vs_v46["deal_g_means"] - blind_vs_v46["deal_g_means"]

    def _strip(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k not in ("deal_g_means", "per_game_records")}

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed_base": args.seed_base,
        "n_deals": args.n_deals,
        "u0080_ckpt": str(args.u0080_ckpt),
        "u0080_sha256": u0080_sha,
        "eval_amp_dtype": args.amp_dtype,
        "eval_allow_tf32": False,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "blind_vs_u0080": _strip(blind_vs_u0080),
        "oracle_belief_vs_u0080": _strip(ovr_vs_u0080),
        "paired_delta_vs_u0080": {
            "delta_ev": _ci_stats(diff_u0080),
            "deals_improved": int((diff_u0080 > 1e-6).sum()),
            "deals_worsened": int((diff_u0080 < -1e-6).sum()),
            "deals_tied": int((np.abs(diff_u0080) <= 1e-6).sum()),
        },
        "blind_vs_v46": _strip(blind_vs_v46),
        "oracle_belief_vs_v46": _strip(ovr_vs_v46),
        "paired_delta_vs_v46": {
            "delta_ev": _ci_stats(diff_v46),
            "deals_improved": int((diff_v46 > 1e-6).sum()),
            "deals_worsened": int((diff_v46 < -1e-6).sum()),
            "deals_tied": int((np.abs(diff_v46) <= 1e-6).sum()),
        },
    }

    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Saved] {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
