"""DanKS v4.6 Production CLI: Iterative Unbiased Policy-Baseline Counterfactual Policy Improvement
with 5-Gate Anti-Regression Pareto Acceptance & Automatic Model Soup Sweep.

Key design invariants:
  1. 100% pure zero-search neural network (ZERO NewRet, ZERO inference-time search,
     ZERO handcrafted reward shaping, ZERO versions/v3 or guance imports).
  2. Strictly unbiased single-deal CRN (M=1) policy-weighted baseline:
       p_old_cand = softmax(z_old[C])
       v_base     = sum(p_old_cand * q)
       adv        = q - v_base   (strictly linear in q -> exact Bayes-optimal public A*, zero Winner's Curse)
  3. Online 1-pass Robbins-Monro update (epochs=1 default) over fresh heterogeneous CRN states
     to prevent single-deal noise memorization, anchored by non-candidate logit MSE + bidirectional
     KL trust regions vs both previous champion and frozen original anchor.
  4. 5-Gate Anti-Regression Pareto Acceptance + Model Soup (alpha in {1.0, 0.50, 0.75, 0.25}):
     only ALL_PASS candidates promote to become the next iteration's champion & rollout teacher.
  5. Full Colab resumability (--resume) with atomic SSD checkpointing and Drive mirroring.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from DanKS_v4.core import native_bridge
from DanKS_v4.core.schema import (
    ACTION_DIM,
    ACTION_OFFSET_KIND_OH,
    CARD_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_BOMB_IDX,
    KIND_FOUR_KINGS_IDX,
    KIND_PASS_IDX,
    KIND_STRAIGHT_FLUSH_IDX,
    KIND_STRAIGHT_IDX,
    KIND_STRAIGHT_PAIR_IDX,
    KIND_TRIPLE_PLUS_IDX,
    SCHEMA_VERSION,
    STATE_DIM,
)
from DanKS_v4.model.amp_utils import resolve_amp_config
from DanKS_v4.model.fabledan_gpu import BatchedTorchFableModel
from DanKS_v4.model.network import DanKSv4Net, load_deploy_checkpoint
from DanKS_v4.rl.pareto_gate import (
    ParetoGateEvaluator,
    ParetoGateThresholds,
    opening_strength_from_h54,
    run_batched_policy_tables,
    strip_raw_caches,
)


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


def _clone_deploy_model(net: DanKSv4Net, device: torch.device) -> DanKSv4Net:
    cloned = DanKSv4Net(net.config, deploy_only=bool(net.deploy_only))
    cloned.load_state_dict({k: v.detach().clone() for k, v in net.state_dict().items()}, strict=True)
    cloned.to(device)
    cloned.eval()
    return cloned


def interpolate_model_soup(
    base_net: DanKSv4Net,
    new_net: DanKSv4Net,
    alpha: float,
    device: torch.device,
) -> DanKSv4Net:
    """Linear weight-space interpolation: ``theta = (1 - alpha) * base + alpha * new``."""
    a = float(alpha)
    if not (0.0 <= a <= 1.0):
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    if bool(base_net.deploy_only) != bool(new_net.deploy_only):
        raise ValueError(
            f"base_net.deploy_only ({base_net.deploy_only}) != new_net.deploy_only ({new_net.deploy_only})"
        )
    mixed_net = DanKSv4Net(base_net.config, deploy_only=bool(base_net.deploy_only))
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
    mixed_net.to(device)
    mixed_net.eval()
    return mixed_net


def select_clean_candidates(
    lg_main: np.ndarray,
    act_mat: np.ndarray,
    is_free_lead: bool,
    *,
    lg_div1: np.ndarray | None = None,
    lg_div2: np.ndarray | None = None,
    k_max: int = 6,
) -> list[int]:
    """Zero-NewRet, zero-garbage candidate selection via neural diversity + structural kind coverage."""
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

    # 2. Primary diverse style bot Top-2 (e.g. control / hco_bc)
    if lg_div1 is not None:
        for i in np.argsort(-lg_div1)[:2]:
            add(int(i))

    # 3. Structural kind coverage using pure neural logits (ZERO handcrafted card valuation!)
    kinds = np.argmax(act_mat[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11], axis=1)
    if not is_free_lead:
        pass_idxs = np.flatnonzero(kinds == KIND_PASS_IDX)
        if len(pass_idxs) > 0:
            add(int(pass_idxs[0]))
    else:
        long_idxs = np.flatnonzero(
            (kinds == KIND_STRAIGHT_IDX)
            | (kinds == KIND_TRIPLE_PLUS_IDX)
            | (kinds == KIND_STRAIGHT_PAIR_IDX)
        )
        if len(long_idxs) > 0:
            best_long = int(long_idxs[int(np.argmax(lg_main[long_idxs]))])
            add(best_long)

    # 4. Secondary diverse bot Top-2 (e.g. hco_bc / league / aggro), then champion Top-K fill
    if lg_div2 is not None:
        for i in np.argsort(-lg_div2)[:2]:
            add(int(i))
    for i in np.argsort(-lg_main):
        if len(chosen) >= k_max:
            break
        add(int(i))
    return chosen


def _encode_and_score_v4(
    tables: Sequence[Any],
    net: DanKSv4Net,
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
        out = net.forward_public(
            torch.from_numpy(sv).to(device),
            torch.from_numpy(hm).to(device),
            torch.from_numpy(am).to(device),
            torch.from_numpy(offs).to(device),
            return_belief=False,
            detach_v_pub=True,
        )
    return sv, hm, am, offs, out.flat_logits.float().cpu().numpy()


def _score_v4_from_encoded(
    sv: np.ndarray,
    hm: np.ndarray,
    am: np.ndarray,
    offs: np.ndarray,
    net: DanKSv4Net,
    device: torch.device,
    amp_enabled: bool,
    compute_dtype: torch.dtype,
) -> np.ndarray:
    with torch.inference_mode(), torch.amp.autocast(
        device_type=device.type, dtype=compute_dtype, enabled=amp_enabled
    ):
        out = net.forward_public(
            torch.from_numpy(sv).to(device),
            torch.from_numpy(hm).to(device),
            torch.from_numpy(am).to(device),
            torch.from_numpy(offs).to(device),
            return_belief=False,
            detach_v_pub=True,
        )
    return out.flat_logits.float().cpu().numpy()


def build_heterogeneous_room_pool(
    ref_keys: Sequence[str],
    has_fabledan: bool,
) -> list[list[str]]:
    """Build balanced room pool with ``champ`` always on seat 0.

    Full-pool target ratio (6 rooms):
      - 2/6 (33.3%) pure mirror self-play (sharpens G1 H2H + high-level endgames)
      - 3/6 (50.0%) heterogeneous v4 rooms (control / aggro / hco_bc / league)
      - 1/6 (16.7%) FableDan 1v3 wild room (keeps external diversity while halving
        FableDan Transformer collection overhead)
    """
    avail = set(ref_keys)
    rooms: list[list[str]] = [
        # 2x pure strong self-play mirror rooms
        ["champ", "champ", "champ", "champ"],
        ["champ", "champ", "champ", "champ"],
    ]
    if "control" in avail:
        opp3 = "aggro" if "aggro" in avail else "control"
        rooms.append(["champ", "champ", "control", opp3])
    if "hco_bc" in avail:
        opp3 = "league" if "league" in avail else ("aggro" if "aggro" in avail else "champ")
        rooms.append(["champ", "hco_bc", "hco_bc", opp3])
    if "league" in avail:
        opp1 = "control" if "control" in avail else "league"
        opp3 = "aggro" if "aggro" in avail else ("hco_bc" if "hco_bc" in avail else "league")
        rooms.append(["champ", opp1, "league", opp3])
    elif "aggro" in avail:
        opp1 = "control" if "control" in avail else "champ"
        rooms.append(["champ", opp1, "aggro", "aggro"])
    if has_fabledan:
        # 1/6 FableDan wild room (1v3): preserves external partner/opponent robustness at 2x speed
        rooms.append(["champ", "fabledan", "fabledan", "fabledan"])

    return rooms


def collect_heterogeneous_crn_dataset(
    champ_net: DanKSv4Net,
    ref_models: Mapping[str, DanKSv4Net],
    *,
    fable_model: BatchedTorchFableModel | None = None,
    target_states: int = 40000,
    k_max: int = 6,
    n_parallel_games: int = 128,
    flush_branches: int = 768,
    chunk_size: int = 256,
    seed: int = 920000,
    host_temp: float = 0.35,
    max_samples_per_game: int = 4,
    device: torch.device | str = "cuda",
    amp_dtype: str = "auto",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect ``target_states`` diverse CRN states across heterogeneous rooms (M=1 exact true deal)."""
    dev = torch.device(device)
    amp_enabled, compute_dtype, _ = resolve_amp_config(
        dev, use_amp=(dev.type == "cuda"), requested_dtype=amp_dtype
    )
    cpp = native_bridge.get_native_module()
    FastTable = cpp.FastTable

    v4_models: dict[str, DanKSv4Net] = {"champ": champ_net}
    v4_models.update(ref_models)
    for m in v4_models.values():
        m.eval()

    div1_net = ref_models.get("control") or ref_models.get("hco_bc")
    div2_net = (
        ref_models.get("hco_bc")
        if (div1_net is not ref_models.get("hco_bc") and "hco_bc" in ref_models)
        else (ref_models.get("league") or ref_models.get("aggro"))
    )

    rooms = build_heterogeneous_room_pool(list(ref_models.keys()), fable_model is not None)
    rng = np.random.default_rng(int(seed))

    dataset: list[dict[str, Any]] = []
    pending_branches: list[Any] = []
    pending_branch_pols: list[list[str]] = []
    pending_jobs: list[dict[str, Any]] = []
    game_seed_cursor = int(seed)
    games_spawned = 0

    def spawn_game() -> dict[str, Any]:
        nonlocal game_seed_cursor, games_spawned
        gs = game_seed_cursor
        game_seed_cursor += 1
        games_spawned += 1
        tmp = FastTable(512)
        tmp.reset_seeded(gs, gs % 13, gs % 4, 0)
        lvl_idx, fp = int(tmp.level_idx), int(tmp.first_player)
        h54 = tmp.hands_54()
        dealt = np.zeros((4, 27), dtype=np.uint8)
        strengths: list[float] = []
        for s in range(4):
            cs: list[int] = []
            for cid in range(CARD_DIM):
                cs.extend([cid] * int(h54[s, cid]))
            dealt[s, :] = np.asarray(cs, dtype=np.uint8)
            strengths.append(opening_strength_from_h54(h54[s], lvl_idx))
        t = FastTable(512)
        t.reset_from_hands(lvl_idx, fp, dealt, 0)
        pols = list(rooms[(games_spawned - 1) % len(rooms)])
        return {
            "table": t,
            "lvl_idx": lvl_idx,
            "fp": fp,
            "dealt": dealt,
            "strengths": strengths,
            "pols": pols,
            "hist_aidx": [],
            "sampled_count": 0,
            "max_samples": int(max_samples_per_game),
        }

    def flush_pending() -> None:
        if not pending_branches:
            return
        run_batched_policy_tables(
            pending_branches,
            pending_branch_pols,
            v4_models,
            fable_model=fable_model,
            device=dev,
            amp_dtype=amp_dtype,
            chunk_size=chunk_size,
        )
        cursor = 0
        for job in pending_jobs:
            kc = len(job["cand_idxs"])
            seat = int(job["seat"])
            q_vals = np.empty(kc, dtype=np.float32)
            for j in range(kc):
                q_vals[j] = float(pending_branches[cursor + j].reward_norm[seat])
            cursor += kc
            job["q_vals"] = q_vals
            dataset.append(job)
        pending_branches.clear()
        pending_branch_pols.clear()
        pending_jobs.clear()

    games = [spawn_game() for _ in range(int(n_parallel_games))]
    t0 = time.perf_counter()
    last_log_n = 0
    log_interval = max(500, target_states // 8)

    while len(dataset) + len(pending_jobs) < target_states:
        active: list[dict[str, Any]] = []
        for idx, g in enumerate(games):
            t = g["table"]
            if t.done:
                games[idx] = spawn_game()
                g = games[idx]
                t = g["table"]
            while (not t.done) and t.num_legal_actions == 1:
                t.step(0)
                g["hist_aidx"].append(0)
            if t.done:
                games[idx] = spawn_game()
                g = games[idx]
                t = g["table"]
                while (not t.done) and t.num_legal_actions == 1:
                    t.step(0)
                    g["hist_aidx"].append(0)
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

        # 1. Step non-champ v4 host seats (chunked to respect chunk_size VRAM budget)
        host_chunk = max(1, int(chunk_size))
        for pk, glist in other_by_pol.items():
            for c0 in range(0, len(glist), host_chunk):
                sub = glist[c0 : c0 + host_chunk]
                tbls = [g["table"] for g in sub]
                _, _, _, offs, lg_all = _encode_and_score_v4(
                    tbls, v4_models[pk], dev, amp_enabled, compute_dtype
                )
                for bi, g in enumerate(sub):
                    a0, a1 = int(offs[bi]), int(offs[bi + 1])
                    lg = lg_all[a0:a1]
                    ch = _sample_host_action(lg, host_temp, rng)
                    g["table"].step(ch)
                    g["hist_aidx"].append(ch)

        # 2. Step FableDan host seats (capped at min(chunk_size, 128) for RoPE attention VRAM safety)
        if fable_games:
            assert fable_model is not None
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
                    ch = int(u2c_l[bi][u_idx])
                    g["table"].step(ch)
                    g["hist_aidx"].append(ch)

        # 3. Score champion host seats (chunked by chunk_size), sample counterfactual CRN jobs
        if champ_games:
            for c0 in range(0, len(champ_games), host_chunk):
                sub = champ_games[c0 : c0 + host_chunk]
                tbls = [g["table"] for g in sub]
                sv, hm, am, offs, lg_m_all = _encode_and_score_v4(
                    tbls, champ_net, dev, amp_enabled, compute_dtype
                )
                lg_d1_all = (
                    _score_v4_from_encoded(sv, hm, am, offs, div1_net, dev, amp_enabled, compute_dtype)
                    if div1_net is not None
                    else None
                )
                lg_d2_all = (
                    _score_v4_from_encoded(sv, hm, am, offs, div2_net, dev, amp_enabled, compute_dtype)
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
                        and len(dataset) + len(pending_jobs) < target_states
                        and g["sampled_count"] < g["max_samples"]
                    ):
                        pr = np.exp(lg_m - lg_m.max())
                        pr /= pr.sum()
                        top1_p = float(pr.max())
                        if top1_p < 0.97:
                            pub = t.public_counts
                            my_rem = int(pub[seat])
                            partner_rem = int(pub[(seat + 2) % 4])
                            min_opp_rem = min(int(pub[(seat + 1) % 4]), int(pub[(seat + 3) % 4]))
                            open_str = float(g["strengths"][seat])
                            is_fl = bool(t.is_free_lead)
                            kinds = np.argmax(
                                am_i[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + 11], axis=1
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
                                cands = select_clean_candidates(
                                    lg_m,
                                    am_i,
                                    is_fl,
                                    lg_div1=lg_d1,
                                    lg_div2=lg_d2,
                                    k_max=k_max,
                                )
                                if len(cands) >= 2:
                                    g["sampled_count"] += 1
                                    for ci in cands:
                                        bt = FastTable(512)
                                        bt.reset_from_hands(g["lvl_idx"], g["fp"], g["dealt"], 0)
                                        for ai in g["hist_aidx"]:
                                            bt.step(ai)
                                        bt.step(ci)
                                        pending_branches.append(bt)
                                        pending_branch_pols.append(g["pols"])
                                    pending_jobs.append(
                                        {
                                            "state_vec": sv[bi].astype(np.float16),
                                            "hist_mat": hm[bi].astype(np.float16),
                                            "act_mat": am_i.astype(np.float16),
                                            "old_logits": lg_m.astype(np.float32),
                                            "cand_idxs": np.asarray(cands, dtype=np.int64),
                                            "seat": seat,
                                            "open_str": open_str,
                                            "is_hl": bool(is_hl),
                                        }
                                    )

                    ch = _sample_host_action(lg_m, host_temp, rng)
                    t.step(ch)
                    g["hist_aidx"].append(ch)

        if len(pending_branches) >= int(flush_branches):
            flush_pending()
            if len(dataset) - last_log_n >= log_interval:
                last_log_n = len(dataset)
                q_sp = [float(d["q_vals"].max() - d["q_vals"].min()) for d in dataset]
                nz = sum(x > 1e-6 for x in q_sp) / len(q_sp) * 100.0
                wk = sum(d["open_str"] < 5.0 for d in dataset) / len(dataset) * 100.0
                dt = time.perf_counter() - t0
                print(
                    f"  [Collect {len(dataset):6d}/{target_states} | {dt:6.1f}s | "
                    f"{len(dataset)/max(dt,1e-6):5.1f} st/s] games={games_spawned} "
                    f"rooms={len(rooms)} nz_Q={nz:.1f}% spread={np.mean(q_sp)*4:.2f}b weak(<5)={wk:.0f}%",
                    flush=True,
                )

    flush_pending()
    dt = time.perf_counter() - t0
    q_sp = [float(d["q_vals"].max() - d["q_vals"].min()) for d in dataset]
    nz = sum(x > 1e-6 for x in q_sp) / max(1, len(q_sp)) * 100.0
    summary = {
        "n_states": len(dataset),
        "games_spawned": games_spawned,
        "num_rooms": len(rooms),
        "elapsed_s": round(dt, 1),
        "states_per_sec": round(len(dataset) / max(dt, 1e-6), 2),
        "nonzero_q_pct": round(nz, 2),
        "mean_bean_spread": round(float(np.mean(q_sp)) * 4.0, 3) if q_sp else 0.0,
        "weak_hand_pct": round(
            sum(d["open_str"] < 5.0 for d in dataset) / max(1, len(dataset)) * 100.0, 1
        ),
    }
    print(f"  >> Collection complete: {summary}", flush=True)
    return dataset, summary


def _sample_host_action(logits: np.ndarray, temp: float, rng: np.random.Generator) -> int:
    if temp <= 1e-6 or len(logits) <= 1:
        return int(np.argmax(logits))
    scaled = (logits - float(logits.max())) / float(temp)
    scaled = np.clip(scaled, -60.0, 0.0)
    probs = np.exp(scaled)
    probs /= probs.sum()
    return int(rng.choice(len(logits), p=probs))


def distill_unbiased_mirror_descent(
    prev_champ: DanKSv4Net,
    anchor_net: DanKSv4Net,
    dataset: Sequence[Mapping[str, Any]],
    *,
    eta: float = 4.0,
    kl_beta: float = 0.06,
    anchor_kl_beta: float = 0.02,
    anc_weight: float = 0.40,
    lr: float = 3.0e-5,
    epochs: int = 1,
    batch_size: int = 64,
    grad_clip: float = 1.0,
    seed: int = 20261210,
    device: torch.device | str = "cuda",
    amp_dtype: str = "auto",
) -> tuple[DanKSv4Net, dict[str, Any]]:
    """Run strictly unbiased policy-baseline Mirror Descent (``epochs=1`` online default).

    Returns ``(updated_model_eval, train_stats)``. Never mutates ``prev_champ`` or ``anchor_net``.
    """
    dev = torch.device(device)
    amp_enabled, compute_dtype, needs_scaler = resolve_amp_config(
        dev, use_amp=(dev.type == "cuda"), requested_dtype=amp_dtype
    )

    net = _clone_deploy_model(prev_champ, dev)
    net.train()
    anchor_net.eval()
    same_as_anchor = prev_champ is anchor_net

    actor_params = net.actor_backbone_parameters()
    opt = torch.optim.AdamW(actor_params, lr=float(lr), weight_decay=1e-4)
    scaler = torch.amp.GradScaler(device=dev.type, init_scale=1024.0, enabled=needs_scaler)
    rng = np.random.default_rng(int(seed))

    n = len(dataset)
    if n == 0:
        raise ValueError("Cannot distill on an empty dataset")

    t0 = time.perf_counter()
    skipped_nonfinite = 0
    last_stats: dict[str, Any] = {}

    for ep in range(int(epochs)):
        order = rng.permutation(n)
        sum_q = sum_anc = sum_kl_r = sum_kl_f = sum_akl = 0.0
        nb = 0
        for start in range(0, n, int(batch_size)):
            chunk = [dataset[int(i)] for i in order[start : start + int(batch_size)]]
            bsz = len(chunk)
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

            # Optional frozen-anchor forward when iter >= 2 and anchor_kl_beta > 0
            anchor_flat_z: torch.Tensor | None = None
            if (not same_as_anchor) and anchor_kl_beta > 0.0:
                with torch.no_grad(), torch.amp.autocast(
                    device_type=dev.type, dtype=compute_dtype, enabled=amp_enabled
                ):
                    a_out = anchor_net.forward_public(
                        s_b, h_b, a_b, offs_t, return_belief=False, detach_v_pub=True
                    )
                anchor_flat_z = a_out.flat_logits.float().detach()

            with torch.amp.autocast(
                device_type=dev.type, dtype=compute_dtype, enabled=amp_enabled
            ):
                out = net.forward_public(
                    s_b, h_b, a_b, offs_t, return_belief=False, detach_v_pub=True
                )
            flat_z = out.flat_logits.float()

            q_losses: list[torch.Tensor] = []
            anc_losses: list[torch.Tensor] = []
            kl_rev_list: list[torch.Tensor] = []
            kl_fwd_list: list[torch.Tensor] = []
            akl_list: list[torch.Tensor] = []

            for bi, c in enumerate(chunk):
                a0, a1 = int(offs_np[bi]), int(offs_np[bi + 1])
                z_cur = flat_z[a0:a1]
                z_old = torch.from_numpy(np.asarray(c["old_logits"], dtype=np.float32)).to(dev)
                c_idx = torch.from_numpy(np.asarray(c["cand_idxs"], dtype=np.int64)).to(dev)
                q_t = torch.from_numpy(np.asarray(c["q_vals"], dtype=np.float32)).to(dev)

                z_cand = z_cur[c_idx]
                z_old_cand = z_old[c_idx]

                # STRICTLY UNBIASED POLICY-WEIGHTED BASELINE (100% linear in q_t!)
                p_old_cand = F.softmax(z_old_cand, dim=0)
                v_base = torch.sum(p_old_cand * q_t)
                adv_cand = q_t - v_base  # sum(p_old_cand * adv_cand) == 0 identically
                z_tgt = z_old_cand + float(eta) * adv_cand
                q_losses.append(F.mse_loss(z_cand, z_tgt))

                if a1 - a0 > len(c_idx):
                    mask = torch.ones(a1 - a0, dtype=torch.bool, device=dev)
                    mask[c_idx] = False
                    anc_losses.append(F.mse_loss(z_cur[mask], z_old[mask]))

                log_p_cur = F.log_softmax(z_cur, dim=0)
                p_cur = log_p_cur.exp()
                log_p_old = F.log_softmax(z_old, dim=0)
                p_old = log_p_old.exp()
                kl_rev_list.append(torch.sum(p_cur * (log_p_cur - log_p_old)))
                kl_fwd_list.append(torch.sum(p_old * (log_p_old - log_p_cur)))

                if anchor_flat_z is not None:
                    z_anc = anchor_flat_z[a0:a1]
                    log_p_anc = F.log_softmax(z_anc, dim=0)
                    p_anc = log_p_anc.exp()
                    akl_r = torch.sum(p_cur * (log_p_cur - log_p_anc))
                    akl_f = torch.sum(p_anc * (log_p_anc - log_p_cur))
                    akl_list.append(akl_r + 0.5 * akl_f)

            loss_q = torch.stack(q_losses).mean()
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
                loss_q
                + float(anc_weight) * loss_anc
                + float(kl_beta) * (loss_kl_r + 0.5 * loss_kl_f)
                + float(anchor_kl_beta) * loss_akl
            )

            if not torch.isfinite(loss):
                skipped_nonfinite += 1
                opt.zero_grad(set_to_none=True)
                continue

            opt.zero_grad(set_to_none=True)
            if needs_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                grad_norm = torch.nn.utils.clip_grad_norm_(actor_params, float(grad_clip))
                if not torch.isfinite(grad_norm):
                    skipped_nonfinite += 1
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    continue
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(actor_params, float(grad_clip))
                if not torch.isfinite(grad_norm):
                    skipped_nonfinite += 1
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.step()

            sum_q += float(loss_q.item())
            sum_anc += float(loss_anc.item())
            sum_kl_r += float(loss_kl_r.item())
            sum_kl_f += float(loss_kl_f.item())
            sum_akl += float(loss_akl.item())
            nb += 1

        denom = max(1, nb)
        last_stats = {
            "epoch": ep + 1,
            "q_mse": round(sum_q / denom, 5),
            "anc_mse": round(sum_anc / denom, 5),
            "kl_rev": round(sum_kl_r / denom, 5),
            "kl_fwd": round(sum_kl_f / denom, 5),
            "anchor_kl": round(sum_akl / denom, 5),
            "skipped_nonfinite": skipped_nonfinite,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        }
        print(f"    [Distill ep {ep+1}/{epochs}] {last_stats}", flush=True)

    net.eval()
    # Final finite-weight invariant check
    for pname, param in net.named_parameters():
        if not torch.isfinite(param).all():
            raise RuntimeError(f"Non-finite parameter detected after distillation: {pname}")
    return net, last_stats


def _load_optional_deploy(path_str: str | None, device: torch.device, label: str) -> DanKSv4Net | None:
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_file():
        print(f"  [Optional ref '{label}'] not found at {p} -> skipped.", flush=True)
        return None
    net, _ = load_deploy_checkpoint(p, map_location=device)
    net.eval()
    print(f"  [Ref '{label}'] loaded from {p}", flush=True)
    return net


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DanKS v4.6 Iterative Unbiased Policy-Baseline Counterfactual Policy Improvement"
    )
    p.add_argument("--base-ckpt", type=str, required=True, help="Frozen starting champion deploy .pt (e.g. u=199)")
    p.add_argument("--work-dir", type=str, required=True, help="Local SSD working directory")
    p.add_argument("--drive-dir", type=str, default="", help="Optional Google Drive mirror directory")

    # Optional heterogeneous reference pool checkpoints (all deploy .pt; zero NewRet)
    p.add_argument("--control-ckpt", type=str, default="", help="Optional control style deploy .pt")
    p.add_argument("--aggro-ckpt", type=str, default="", help="Optional aggro style deploy .pt")
    p.add_argument("--league-ckpt", type=str, default="", help="Optional league style deploy .pt")
    p.add_argument("--hco-bc-ckpt", type=str, default="", help="Optional Phase 2 HCO-BC deploy .pt")
    p.add_argument("--fabledan-weights", type=str, default="", help="Optional external/fabledan_weights.npz")
    p.add_argument("--disable-fabledan", action="store_true", help="Disable FableDan even if weights path given")

    # Static evaluation fixtures
    p.add_argument("--canary-path", type=str, default="", help="Path to canary_9_cases.json")
    p.add_argument("--blind-path", type=str, default="", help="Path to room_blind_test_47.jsonl")
    p.add_argument("--manifest-path", type=str, default="", help="Path to data_manifest.json")

    # Iterative Counterfactual PI schedule
    p.add_argument("--num-iters", type=int, default=4, help="Number of policy improvement iterations (default: 4)")
    p.add_argument("--states-per-iter", type=int, default=25000, help="Fresh heterogeneous CRN states per iter")
    p.add_argument("--k-cands", type=int, default=6, help="Clean counterfactual candidates per state (K)")
    p.add_argument("--parallel-games", type=int, default=128, help="Concurrent host games during CRN collection")
    p.add_argument("--flush-branches", type=int, default=768, help="Branch rollout flush batch size")
    p.add_argument("--chunk-size", type=int, default=256, help="GPU inference chunk size")
    p.add_argument("--host-temp", type=float, default=0.35, help="Host trajectory sampling temperature")
    p.add_argument("--max-samples-per-game", type=int, default=4, help="Max sampled states per deal")

    # Unbiased Policy-Baseline Mirror Descent hyperparameters
    p.add_argument("--eta", type=float, default=4.0, help="Mirror Descent advantage step size (validated: 4.0)")
    p.add_argument("--min-eta", type=float, default=1.0, help="Minimum eta after adaptive backoff")
    p.add_argument("--kl-beta", type=float, default=0.06, help="Bidirectional KL weight vs prev champion")
    p.add_argument("--anchor-kl-beta", type=float, default=0.02, help="Mild KL anchor vs frozen original u=199")
    p.add_argument("--anc-weight", type=float, default=0.40, help="Non-candidate logit MSE anchor weight")
    p.add_argument("--lr", type=float, default=3.0e-5, help="AdamW learning rate")
    p.add_argument("--epochs", type=int, default=1, help="Passes per iteration (1=online Robbins-Monro recommended)")
    p.add_argument("--batch-size", type=int, default=64, help="Training mini-batch size")
    p.add_argument("--grad-clip", type=float, default=1.0, help="Gradient L2 clip norm")

    # 5-Gate Anti-Regression Pareto Acceptance settings
    p.add_argument("--eval-h2h-pairs", type=int, default=500, help="Mirrored pairs for Gate 1 H2H (500 = 1000g)")
    p.add_argument("--eval-het-per-arch", type=int, default=250, help="CRN deals per heterogeneous archetype")
    p.add_argument("--eval-fable-pairs", type=int, default=250, help="Mirrored pairs for 2v2 vs FableDan")
    p.add_argument("--min-h2h-bean-ev", type=float, default=0.03, help="Gate 1 Channel A min H2H BeanEV vs prev champ")
    p.add_argument("--min-h2h-p", type=float, default=0.85, help="Gate 1 Channel A min P(H2H BeanEV > 0)")
    p.add_argument(
        "--min-h2h-nonreg",
        type=float,
        default=-0.02,
        help="Gate 1 Channel B H2H non-regression floor when Het 1v3 wins significantly",
    )
    p.add_argument(
        "--min-het-promote-ev",
        type=float,
        default=0.05,
        help="Gate 1 Channel B min heterogeneous 1v3 BeanEV delta vs prev champ",
    )
    p.add_argument(
        "--min-het-promote-p",
        type=float,
        default=0.90,
        help="Gate 1 Channel B min P(Het delta > 0) (0..1)",
    )
    p.add_argument("--max-nll-drift", type=float, default=0.08, help="Gate 4 max Blind-47 NLL drift vs anchor")
    p.add_argument("--full-soup-sweep", action="store_true", help="Always evaluate all 4 soup alphas (1.0,0.75,0.5,0.25)")
    p.add_argument("--max-consecutive-rejects", type=int, default=2, help="Stop cleanly after N rejected iters")

    # Runtime & reproducibility
    p.add_argument("--device", type=str, default="auto", help="'auto', 'cuda', or 'cpu'")
    p.add_argument("--amp-dtype", type=str, default="auto", help="'auto', 'bf16', 'fp16', or 'fp32'")
    p.add_argument("--seed", type=int, default=20261210, help="Base deterministic seed")
    p.add_argument("--resume", action="store_true", help="Resume cleanly from work-dir or drive-dir")
    return p


def _validate_args(args: argparse.Namespace) -> None:
    if int(args.num_iters) < 1:
        raise ValueError(f"--num-iters must be >= 1, got {args.num_iters}")
    if int(args.states_per_iter) < 1:
        raise ValueError(f"--states-per-iter must be >= 1, got {args.states_per_iter}")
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
    if int(args.eval_h2h_pairs) < 1:
        raise ValueError(f"--eval-h2h-pairs must be >= 1, got {args.eval_h2h_pairs}")
    if int(args.eval_het_per_arch) < 1:
        raise ValueError(f"--eval-het-per-arch must be >= 1, got {args.eval_het_per_arch}")
    if int(args.eval_fable_pairs) < 0:
        raise ValueError(f"--eval-fable-pairs must be >= 0, got {args.eval_fable_pairs}")
    if float(args.eta) <= 0.0 or float(args.min_eta) <= 0.0:
        raise ValueError(f"--eta and --min-eta must be > 0, got eta={args.eta}, min_eta={args.min_eta}")
    if float(args.lr) <= 0.0:
        raise ValueError(f"--lr must be > 0, got {args.lr}")
    if int(args.max_consecutive_rejects) < 1:
        raise ValueError(f"--max-consecutive-rejects must be >= 1, got {args.max_consecutive_rejects}")
    if not (0.0 <= float(args.min_h2h_p) <= 1.0):
        raise ValueError(f"--min-h2h-p must be in [0, 1], got {args.min_h2h_p}")
    if not (0.0 <= float(args.min_het_promote_p) <= 1.0):
        raise ValueError(f"--min-het-promote-p must be in [0, 1], got {args.min_het_promote_p}")


def run_counterfactual_pi(args: argparse.Namespace) -> dict[str, Any]:
    _validate_args(args)
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(args.drive_dir).resolve() if str(args.drive_dir or "").strip() else None
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)

    dev_str = args.device.strip().lower()
    if dev_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(dev_str)
    amp_enabled, compute_dtype, needs_scaler = resolve_amp_config(
        device, use_amp=(device.type == "cuda"), requested_dtype=args.amp_dtype
    )
    print(
        f"=== DanKS v4.6 Iterative Counterfactual Policy Improvement ({SCHEMA_VERSION}) ===\n"
        f"  device={device} | amp_enabled={amp_enabled} | compute_dtype={compute_dtype} | grad_scaler={needs_scaler}\n"
        f"  work_dir={work_dir} | drive_dir={drive_dir}",
        flush=True,
    )

    # 1. Load frozen original anchor model
    base_ckpt = Path(args.base_ckpt).resolve()
    anchor_net, base_meta = load_deploy_checkpoint(base_ckpt, map_location=device)
    anchor_net.eval()
    print(f"  Loaded frozen anchor: {base_ckpt} (params={sum(p.numel() for p in anchor_net.parameters()):,})", flush=True)

    # 2. Load heterogeneous reference pool + optional FableDan GPU model
    ref_models: dict[str, DanKSv4Net] = {}
    for key, pstr in (
        ("control", args.control_ckpt),
        ("aggro", args.aggro_ckpt),
        ("league", args.league_ckpt),
        ("hco_bc", args.hco_bc_ckpt),
    ):
        m = _load_optional_deploy(pstr, device, key)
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

    # 3. Initialize 5-Gate Anti-Regression Pareto Evaluator
    thresholds = ParetoGateThresholds(
        min_h2h_bean_ev=float(args.min_h2h_bean_ev),
        min_h2h_p_gt_zero=float(args.min_h2h_p),
        min_h2h_nonreg_bean_ev=float(args.min_h2h_nonreg),
        min_het_promote_delta_ev=float(args.min_het_promote_ev),
        min_het_promote_p_gt_zero=float(args.min_het_promote_p),
        max_blind_nll_drift_vs_anchor=float(args.max_nll_drift),
    )
    canary_p = Path(args.canary_path) if str(args.canary_path or "").strip() else None
    blind_p = Path(args.blind_path) if str(args.blind_path or "").strip() else None
    manifest_p = Path(args.manifest_path) if str(args.manifest_path or "").strip() else None

    evaluator = ParetoGateEvaluator(
        anchor_net,
        ref_models=ref_models,
        fable_model=fable_model,
        device=device,
        amp_dtype=args.amp_dtype,
        canary_path=canary_p,
        blind_path=blind_p,
        manifest_path=manifest_p,
        n_h2h_pairs=int(args.eval_h2h_pairs),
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
    current_eta = float(args.eta)
    consecutive_rejects = 0
    promoted_count = 0
    current_champ = anchor_net

    if args.resume:
        src_state = state_path if state_path.is_file() else (drive_dir / "run_state.json" if drive_dir else None)
        if src_state is not None and src_state.is_file():
            st_data = json.loads(src_state.read_text(encoding="utf-8"))
            start_iter = int(st_data.get("completed_iters", 0)) + 1
            current_eta = float(st_data.get("current_eta", args.eta))
            consecutive_rejects = int(st_data.get("consecutive_rejects", 0))
            promoted_count = int(st_data.get("promoted_count", 0))

            # Restore metrics log & best_meta if missing locally
            if (not metrics_path.is_file()) and drive_dir is not None and (drive_dir / "cf_pi_metrics.jsonl").is_file():
                shutil.copy2(drive_dir / "cf_pi_metrics.jsonl", metrics_path)
            if (not best_meta_path.is_file()) and drive_dir is not None and (drive_dir / "best_meta.json").is_file():
                shutil.copy2(drive_dir / "best_meta.json", best_meta_path)

            # Unconditionally restore monotonic protected Canary-9 cases
            saved_prot = st_data.get("protected_canary_passing") or []
            evaluator.protected_canary_passing |= set(saved_prot)

            # Restore best_deploy.pt strictly when promoted previously (fail-closed, never silently rollback!)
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
                f"eta={current_eta:.3f} | consec_rejects={consecutive_rejects}",
                flush=True,
            )

    if not best_deploy_path.is_file():
        anchor_net.export_deploy_checkpoint(
            best_deploy_path,
            metadata={
                "source": str(base_ckpt),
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

    # 5. Iterative Counterfactual Policy Improvement loop
    for it in range(start_iter, int(args.num_iters) + 1):
        if consecutive_rejects >= int(args.max_consecutive_rejects):
            print(
                f"\n[STOP] Reached max_consecutive_rejects={args.max_consecutive_rejects}. "
                f"Preserving best verified champion ({best_deploy_path}).",
                flush=True,
            )
            break

        iter_t0 = time.perf_counter()
        iter_eta = float(current_eta)
        print(
            f"\n==================== ITERATION {it}/{args.num_iters} "
            f"(eta={iter_eta:.3f}, states={args.states_per_iter}, epochs={args.epochs}) ====================",
            flush=True,
        )

        # Strictly disjoint seed namespace per iteration (never touches eval seeds 700_000..799_999)
        iter_collect_seed = 900000 + int(args.seed % 100000) + it * 100000
        dataset, collect_stats = collect_heterogeneous_crn_dataset(
            current_champ,
            ref_models,
            fable_model=fable_model,
            target_states=int(args.states_per_iter),
            k_max=int(args.k_cands),
            n_parallel_games=int(args.parallel_games),
            flush_branches=int(args.flush_branches),
            chunk_size=int(args.chunk_size),
            seed=iter_collect_seed,
            host_temp=float(args.host_temp),
            max_samples_per_game=int(args.max_samples_per_game),
            device=device,
            amp_dtype=args.amp_dtype,
        )

        # Single-pass unbiased Policy-Baseline Mirror Descent
        cand_full, train_stats = distill_unbiased_mirror_descent(
            current_champ,
            anchor_net,
            dataset,
            eta=iter_eta,
            kl_beta=float(args.kl_beta),
            anchor_kl_beta=float(args.anchor_kl_beta),
            anc_weight=float(args.anc_weight),
            lr=float(args.lr),
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            grad_clip=float(args.grad_clip),
            seed=int(args.seed) + it * 17,
            device=device,
            amp_dtype=args.amp_dtype,
        )
        # Release dataset RAM promptly before evaluation
        del dataset

        # Evaluate alpha=1.0 and alpha=0.50 first; sweep 0.75 & 0.25 if needed or requested
        primary_alphas = (1.0, 0.50)
        fallback_alphas = (0.75, 0.25)
        eval_candidates: list[tuple[float, DanKSv4Net, dict[str, Any]]] = []

        def _eval_alpha(alpha: float) -> tuple[float, DanKSv4Net, dict[str, Any]]:
            net_a = (
                cand_full
                if abs(alpha - 1.0) < 1e-9
                else interpolate_model_soup(current_champ, cand_full, alpha, device)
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
            fb = rep["fable_2v2"]
            fb_s = f" | Fable={fb['wr']:.1f}%({fb['delta_prev']:+.2f})" if fb else ""
            print(
                f"  [{tag}] G1 H2H={h1['wr']*100:.2f}% ({h1['bean_ev']:+.3f}, p={h1['p_gt_zero']*100:.1f}%) | "
                f"G3 Het={ho['wr']:.2f}% ({ho['delta_prev']:+.3f}, p={ho['p_gt_zero_prev']:.1f}%){fb_s} | "
                f"NLL={rep['blind_47']['mc_nll']} | EB={rep['in_game_telem']['eb_rate']}% | "
                f"Canary={rep['canary']['passed']}/{rep['canary']['total']}(reg={rep['canary']['regressed']}) | "
                f"GATES={rep['gates']}",
                flush=True,
            )
            return (alpha, net_a, rep)

        for alpha in primary_alphas:
            eval_candidates.append(_eval_alpha(alpha))

        has_pass = any(rep["gates"]["ALL_PASS"] for _, _, rep in eval_candidates)
        if args.full_soup_sweep or not has_pass:
            for alpha in fallback_alphas:
                eval_candidates.append(_eval_alpha(alpha))

        passing = [item for item in eval_candidates if item[2]["gates"]["ALL_PASS"]]
        promoted = False
        chosen_alpha: float | None = None
        chosen_report: dict[str, Any]
        winner_net: DanKSv4Net | None = None
        winner_rep: dict[str, Any] | None = None
        best_rej_net: DanKSv4Net | None = None
        best_rej_rep: dict[str, Any] | None = None
        archived_cand_name: str | None = None

        if passing:
            passing.sort(key=lambda x: float(x[2]["pareto_score"]), reverse=True)
            chosen_alpha, winner_net, winner_rep = passing[0]
            promoted = True
            promoted_count += 1
            consecutive_rejects = 0
            chosen_report = strip_raw_caches(winner_rep)

            # Promote winner cleanly & advance monotonic evaluator baseline
            current_champ = _clone_deploy_model(winner_net, device)
            evaluator.promote_champion(current_champ, eval_cache=winner_rep)

            iter_ckpt = work_dir / f"iter_{it:02d}_deploy.pt"
            meta_payload = {
                "iter": it,
                "promoted_count": promoted_count,
                "chosen_alpha": chosen_alpha,
                "eta": current_eta,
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
                f"  >>> [PROMOTED iter {it}] alpha={chosen_alpha:.2f} | pareto_score={chosen_report['pareto_score']:+.4f} | "
                f"saved {best_deploy_path}",
                flush=True,
            )
        else:
            consecutive_rejects += 1
            # Log & archive best rejected candidate (never overwriting best_deploy.pt!)
            eval_candidates.sort(key=lambda x: float(x[2]["pareto_score"]), reverse=True)
            best_rej_alpha, best_rej_net, best_rej_rep = eval_candidates[0]
            chosen_report = strip_raw_caches(best_rej_rep)
            rej_ckpt = work_dir / f"iter_{it:02d}_best_cand.pt"
            rej_meta = {
                "iter": it,
                "promoted": False,
                "best_candidate_alpha": best_rej_alpha,
                "eta": iter_eta,
                "schema_version": SCHEMA_VERSION,
                "updated_at": _utc_now(),
                "collect_stats": collect_stats,
                "train_stats": train_stats,
                "eval_report": chosen_report,
            }
            best_rej_net.export_deploy_checkpoint(rej_ckpt, metadata=rej_meta)
            _mirror_file(rej_ckpt, drive_dir)
            archived_cand_name = rej_ckpt.name
            old_eta = current_eta
            current_eta = max(float(args.min_eta), round(current_eta * 0.65, 4))
            print(
                f"  >>> [REJECTED iter {it}] No candidate passed all 5 gates "
                f"(best alpha={best_rej_alpha:.2f}, gates={chosen_report['gates']}). "
                f"Preserved prev champion; archived backup {rej_ckpt.name}; "
                f"backing off eta {old_eta:.3f} -> {current_eta:.3f} "
                f"(consecutive_rejects={consecutive_rejects}/{args.max_consecutive_rejects}).",
                flush=True,
            )

        all_soup_evals_clean = [
            {
                "alpha": a,
                "gates": r["gates"],
                "pareto_score": r["pareto_score"],
                "h2h_vs_prev": r["h2h_vs_prev"],
                "het_overall": r["het_overall"],
            }
            for a, _, r in eval_candidates
        ]

        # Release ALL temporary candidate GPU models and raw eval caches BEFORE next iteration
        eval_candidates.clear()
        passing.clear()
        winner_net = None
        winner_rep = None
        best_rej_net = None
        best_rej_rep = None
        del cand_full
        if device.type == "cuda":
            torch.cuda.empty_cache()

        row = {
            "timestamp": _utc_now(),
            "iter": it,
            "promoted": promoted,
            "promoted_count": promoted_count,
            "chosen_alpha": chosen_alpha,
            "archived_candidate": archived_cand_name,
            "eta_used": iter_eta,
            "next_eta": current_eta,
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
            "completed_iters": it,
            "target_iters": int(args.num_iters),
            "promoted_count": promoted_count,
            "current_eta": current_eta,
            "consecutive_rejects": consecutive_rejects,
            "protected_canary_passing": sorted(evaluator.protected_canary_passing),
            "anchor_baseline": anchor_summary,
        }
        _atomic_write_json(state_path, run_state)
        # Mirror metrics BEFORE run_state so Drive metrics never lag behind run_state on disconnect
        _mirror_file(metrics_path, drive_dir)
        _mirror_file(state_path, drive_dir)

    final_summary = {
        "completed_at": _utc_now(),
        "promoted_count": promoted_count,
        "best_deploy_path": str(best_deploy_path),
        "history_len": len(history_rows),
        "anchor_baseline": anchor_summary,
    }
    _atomic_write_json(work_dir / "final_summary.json", final_summary)
    _mirror_file(work_dir / "final_summary.json", drive_dir)
    print(f"\n=== DanKS v4.6 Counterfactual PI Finished | promoted={promoted_count} ===", flush=True)
    return final_summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_counterfactual_pi(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
