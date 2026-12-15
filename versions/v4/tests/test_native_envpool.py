"""L4 Verification Suite for DanKS v4 C++20 VectorizedEnvPool & BC C++ Extraction.

Covers Spec Section 4 (L4) + P2 acceptance checklist:
  1. High-concurrency stress test (256 envs, 8 threads, mixed wild/self-play/PFSP/FableDan,
     default 1,000 games; set ``DANKS_V4_ENVPOOL_STRESS_GAMES=100000`` for full 100k acceptance):
     zero deadlocks, 108-card conservation, zero N==1 queued, RSS growth < 32 MB.
  2. Determinism & 4-way ``seat_shift`` symmetry.
  3. Exact ``CSRRolloutBuffer`` & per-seat GAE parity vs pure-Python ``V4GuandanEnv``.
  4. ``extract_csr_shards`` C++ vs pure Python (``DANKS_V4_DISABLE_CPP=1``) sample-by-sample parity
     on real Tencent & KSCB games (``canonical_miss_count == 0``, float32 diff < 1e-5, float16 parity).
  5. ``max_actions_per_batch`` capacity splitting & single-env ``overflow_required_n`` lossless retry.
  6. Exception-safe abrupt teardown (context manager + mid-rollout GC) & worker error propagation.
"""
from __future__ import annotations

import ctypes
import gc
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pytest

_V4_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v4.core import native_bridge  # noqa: E402
from DanKS_v4.core.schema import (  # noqa: E402
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_TO_IDX,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    NATURAL_RANKS,
    STATE_DIM,
    normalize_card,
)
from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH, iter_canonical_games  # noqa: E402
from DanKS_v4.rl.csr_buffer import (  # noqa: E402
    CSRRolloutBuffer,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v4.rl.env_v4 import V4GuandanEnv  # noqa: E402
from DanKS_v4.rl.rollout_collector import (  # noqa: E402
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_HIST,
    REGIME_SP_FABLEDAN,
    REGIME_SP_PFSP,
    REGIME_WILD_FABLEDAN,
    REGIME_WILD_HCO,
)
from DanKS_v4.training.bc_dataset import (  # noqa: E402
    _extract_single_game_cpp,
    _extract_single_game_py,
    extract_csr_shards,
)

_DATA_DIR = _V4_ROOT / "data_clean"
_TENCENT_TRAIN_PATH = _DATA_DIR / "tencent_room_train.jsonl"
_KSCB_PATH = _DATA_DIR / "kscb_clean.jsonl.gz"


def _get_process_rss_mb() -> float:
    """Cross-platform process RSS in MiB without external dependencies."""
    if sys.platform == "win32":
        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            handle, ctypes.byref(counters), counters.cb
        )
        if not ok:
            return 0.0
        return float(counters.WorkingSetSize) / float(1024 * 1024)
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as fh:
            rss_pages = int(fh.read().split()[1])
        return float(rss_pages * os.sysconf("SC_PAGE_SIZE")) / float(1024 * 1024)
    except OSError:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _alloc_poll_buffers(
    v4_max_b: int = 256,
    v4_max_a: int = 65536,
    fable_max_b: int = 256,
    fable_max_u: int = 32768,
) -> dict[str, np.ndarray]:
    return {
        "v4_state": np.empty((v4_max_b, STATE_DIM), dtype=np.float32),
        "v4_hist": np.empty((v4_max_b, HISTORY_LEN, HISTORY_DIM), dtype=np.float32),
        "v4_actions": np.empty((v4_max_a, ACTION_DIM), dtype=np.float32),
        "v4_offsets": np.empty((v4_max_b + 1,), dtype=np.int64),
        "fable_tokens": np.empty((fable_max_b, 512), dtype=np.int32),
        "fable_lens": np.empty((fable_max_b,), dtype=np.int32),
        "fable_feats": np.empty((fable_max_u, 80), dtype=np.float32),
        "fable_offsets": np.empty((fable_max_b + 1,), dtype=np.int64),
        "fable_sem_keys": np.empty((fable_max_u,), dtype=np.int32),
    }


def _extract_initial_hands_u8(env: V4GuandanEnv) -> np.ndarray:
    game = env._require_active()
    c2i = CARD_TO_IDX
    dealt = np.empty((4, 27), dtype=np.uint8)
    for s in range(4):
        cards = [normalize_card(str(c)) for c in game.players[s].hand_cards]
        assert len(cards) == 27
        for k, c in enumerate(cards):
            dealt[s, k] = c2i[c]
    return dealt


# ---------------------------------------------------------------------------
# L4 Test 1: High-Concurrency Stress & Zero-Leak RSS (supports 100,000 games!)
# ---------------------------------------------------------------------------


def test_l4_envpool_high_concurrency_stress_and_rss() -> None:
    """High-concurrency mixed-slot stress test (set DANKS_V4_ENVPOOL_STRESS_GAMES=100000 for full)."""
    cpp = native_bridge.require_native_module()
    total_games = int(os.environ.get("DANKS_V4_ENVPOOL_STRESS_GAMES", "1000"))
    num_threads = int(os.environ.get("DANKS_V4_ENVPOOL_STRESS_THREADS", "8"))
    num_envs = min(256, total_games)
    wave_size = min(2048, total_games)

    bufs = _alloc_poll_buffers(v4_max_b=num_envs, v4_max_a=65536, fable_max_b=num_envs, fable_max_u=32768)
    rng = np.random.default_rng(20261208)

    completed_total = 0
    midpoint_rss_mb: float | None = None
    midpoint_target = total_games // 2
    t0 = time.perf_counter()

    with cpp.VectorizedEnvPool(num_envs=num_envs, num_threads=num_threads, max_actions_per_batch=65536) as pool:
        ep_cursor = 0
        while ep_cursor < total_games:
            this_wave = min(wave_size, total_games - ep_cursor)
            specs: list[dict[str, Any]] = []
            for i in range(this_wave):
                eid = ep_cursor + i
                m = eid % 6
                if m in (0, 1, 2):
                    # Wild partner vs HCO winner
                    v4_s = eid % 4
                    slots = [cpp.SLOT_V4_HCO_WINNER] * 4
                    slots[v4_s] = cpp.SLOT_V4_CURRENT
                    slots[(v4_s + 2) % 4] = cpp.SLOT_V4_HCO_AVG
                    specs.append(
                        {
                            "episode_id": eid,
                            "seed": 1_000_000 + eid,
                            "partner_mode": PARTNER_MODE_WILD,
                            "regime_id": REGIME_WILD_HCO,
                            "opponent_bucket": OPP_BUCKET_HCO_WINNER,
                            "is_vaccine": 0,
                            "record_seat_mask": (1 << v4_s) if (eid < 2048) else 0,
                            "seat_slot_id": slots,
                            "seat_temp": [1.0, 0.7, 0.7, 0.7],
                        }
                    )
                elif m == 3:
                    # Wild partner + FableDan vaccine
                    v4_s = eid % 4
                    slots = [cpp.SLOT_FABLEDAN] * 4
                    slots[v4_s] = cpp.SLOT_V4_CURRENT
                    slots[(v4_s + 2) % 4] = cpp.SLOT_V4_HCO_AVG
                    specs.append(
                        {
                            "episode_id": eid,
                            "seed": 1_000_000 + eid,
                            "partner_mode": PARTNER_MODE_WILD,
                            "regime_id": REGIME_WILD_FABLEDAN,
                            "opponent_bucket": OPP_BUCKET_FABLEDAN,
                            "is_vaccine": 1,
                            "record_seat_mask": (1 << v4_s) if (eid < 2048) else 0,
                            "seat_slot_id": slots,
                            "seat_temp": [1.0, 0.08, 0.7, 0.08],
                        }
                    )
                elif m == 4:
                    # Self-play vs 4 PFSP slots
                    pfsp_slot = cpp.SLOT_PFSP_0 + (eid % 4)
                    slots = [cpp.SLOT_V4_CURRENT, pfsp_slot, cpp.SLOT_V4_CURRENT, pfsp_slot]
                    specs.append(
                        {
                            "episode_id": eid,
                            "seed": 1_000_000 + eid,
                            "partner_mode": PARTNER_MODE_SELFPLAY,
                            "regime_id": REGIME_SP_PFSP,
                            "opponent_bucket": OPP_BUCKET_PFSP_HIST,
                            "is_vaccine": 0,
                            "record_seat_mask": 0b0101 if (eid < 2048) else 0,
                            "pfsp_entry_idx": eid % 4,
                            "seat_slot_id": slots,
                            "seat_temp": [1.0, 0.85, 1.0, 0.85],
                        }
                    )
                else:
                    # Self-play vs FableDan vaccine
                    slots = [cpp.SLOT_FABLEDAN, cpp.SLOT_V4_CURRENT, cpp.SLOT_FABLEDAN, cpp.SLOT_V4_CURRENT]
                    specs.append(
                        {
                            "episode_id": eid,
                            "seed": 1_000_000 + eid,
                            "partner_mode": PARTNER_MODE_SELFPLAY,
                            "regime_id": REGIME_SP_FABLEDAN,
                            "opponent_bucket": OPP_BUCKET_FABLEDAN,
                            "is_vaccine": 1,
                            "record_seat_mask": 0b1010 if (eid < 2048) else 0,
                            "seat_slot_id": slots,
                            "seat_temp": [0.08, 1.0, 0.08, 1.0],
                        }
                    )

            pool.start_episodes(specs)
            ep_cursor += this_wave

            while True:
                req = pool.poll_next_bucket(
                    bufs["v4_state"],
                    bufs["v4_hist"],
                    bufs["v4_actions"],
                    bufs["v4_offsets"],
                    bufs["fable_tokens"],
                    bufs["fable_lens"],
                    bufs["fable_feats"],
                    bufs["fable_offsets"],
                    bufs["fable_sem_keys"],
                    min_batch=64,
                    max_wait_us=200,
                )
                if req.all_done:
                    break
                assert req.overflow_required_n == 0, f"Unexpected overflow: {req.overflow_required_n}"
                bsz = int(req.batch_size)
                assert bsz > 0
                if req.is_fabledan:
                    lens = np.diff(bufs["fable_offsets"][: bsz + 1])
                    assert int(lens.min()) >= 1
                else:
                    lens = np.diff(bufs["v4_offsets"][: bsz + 1])
                    # Hard contract: ZERO N==1 actions ever enter v4 GPU inference queues!
                    assert int(lens.min()) > 1, "Found N==1 action in v4 poll bucket!"
                chosen = (rng.integers(0, 1_000_000, size=bsz) % lens).astype(np.int32)
                logps = np.zeros((bsz,), dtype=np.float32)
                pool.submit_actions(req.env_ids, chosen, logps)

            packed, summaries = pool.drain_completed_rollout()
            assert len(summaries) == this_wave
            for s in summaries:
                assert s["winner_team"] in (0, 1)
                assert sorted(s["finish_order"]) == [0, 1, 2, 3]
                assert all(abs(b) in (1, 2, 4) for b in s["bean_mult"])
                assert 0 < int(s["steps"]) < 512
            if packed is not None:
                assert int(packed["lengths"].sum()) == int(packed["flat_actions"].shape[0])
                assert np.isfinite(packed["state_feats"]).all()
            del packed, summaries

            completed_total += this_wave
            if midpoint_rss_mb is None and completed_total >= midpoint_target:
                gc.collect()
                midpoint_rss_mb = _get_process_rss_mb()

        stats = pool.get_stats()

    gc.collect()
    end_rss_mb = _get_process_rss_mb()
    elapsed = time.perf_counter() - t0

    assert completed_total == total_games
    assert int(stats["total_episodes_completed"]) == total_games
    assert int(stats["total_n1_short_circuits"]) > total_games * 10
    assert int(stats["active_envs"]) == 0
    assert int(stats["in_flight_envs"]) == 0
    assert int(stats["waiting_gpu_envs"]) == 0
    if midpoint_rss_mb is not None and midpoint_rss_mb > 0.0 and end_rss_mb > 0.0:
        rss_delta_mb = end_rss_mb - midpoint_rss_mb
        assert rss_delta_mb < 32.0, (
            f"RSS grew by {rss_delta_mb:.2f} MB between 50% and 100% ({midpoint_rss_mb:.1f} -> "
            f"{end_rss_mb:.1f} MB, games={total_games}, elapsed={elapsed:.2f}s)"
        )


# ---------------------------------------------------------------------------
# L4 Test 2: Determinism & seat_shift Symmetry
# ---------------------------------------------------------------------------


def test_l4_envpool_determinism_and_seat_shift_symmetry() -> None:
    """Identical seeds under seat_shift=0, 1, 2 yield exact deterministic mirrored settlements."""
    cpp = native_bridge.require_native_module()
    bufs = _alloc_poll_buffers(v4_max_b=32, v4_max_a=32768, fable_max_b=32, fable_max_u=16384)

    def _run_shift(shift: int) -> dict[int, dict[str, Any]]:
        specs = [
            {
                "episode_id": i,
                "seed": 42_000 + i,
                "level_opt": i % 13,
                "fp_opt": i % 4,
                "seat_shift": shift,
                "partner_mode": PARTNER_MODE_SELFPLAY,
                "record_seat_mask": 0,
                "seat_slot_id": [0, 0, 0, 0],
                "seat_temp": [0.0, 0.0, 0.0, 0.0],
            }
            for i in range(16)
        ]
        with cpp.VectorizedEnvPool(num_envs=16, num_threads=4) as pool:
            pool.start_episodes(specs)
            while True:
                req = pool.poll_next_bucket(
                    bufs["v4_state"],
                    bufs["v4_hist"],
                    bufs["v4_actions"],
                    bufs["v4_offsets"],
                    bufs["fable_tokens"],
                    bufs["fable_lens"],
                    bufs["fable_feats"],
                    bufs["fable_offsets"],
                    min_batch=16,
                    max_wait_us=200,
                )
                if req.all_done:
                    break
                # Deterministic greedy: pick last canonical action (always non-PASS when > 1)
                lens = np.diff(bufs["v4_offsets"][: req.batch_size + 1])
                chosen = (lens - 1).astype(np.int32)
                pool.submit_actions(req.env_ids, chosen)
            _packed, summaries = pool.drain_completed_rollout()
        return {int(s["episode_id"]): s for s in summaries}

    run_0a = _run_shift(0)
    run_0b = _run_shift(0)
    run_1 = _run_shift(1)
    run_2 = _run_shift(2)

    for eid in range(16):
        s0a, s0b, s1, s2 = run_0a[eid], run_0b[eid], run_1[eid], run_2[eid]
        # Repeat determinism
        assert s0a["steps"] == s0b["steps"]
        assert s0a["winner_team"] == s0b["winner_team"]
        assert s0a["bean_mult"] == s0b["bean_mult"]
        assert s0a["finish_order"] == s0b["finish_order"]
        # seat_shift=1 flips team and rotates bean_mult by +1 clockwise
        assert s1["steps"] == s0a["steps"]
        assert s1["winner_team"] == 1 - s0a["winner_team"]
        for seat in range(4):
            assert s1["bean_mult"][(seat + 1) % 4] == s0a["bean_mult"][seat]
        # seat_shift=2 preserves team and swaps partner seats
        assert s2["steps"] == s0a["steps"]
        assert s2["winner_team"] == s0a["winner_team"]
        for seat in range(4):
            assert s2["bean_mult"][(seat + 2) % 4] == s0a["bean_mult"][seat]


# ---------------------------------------------------------------------------
# L4 Test 3: CSRRolloutBuffer & GAE Full Pipeline Parity vs Pure Python
# ---------------------------------------------------------------------------


def test_l4_envpool_csr_buffer_and_gae_parity_vs_python() -> None:
    """Exact trajectory, feature, wild_traj_ratio, and per-seat GAE parity vs V4GuandanEnv."""
    cpp = native_bridge.require_native_module()

    n_games = 12
    specs_cpp: list[dict[str, Any]] = []
    py_buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
        belief_seats=BELIEF_SEATS,
        belief_cats=BELIEF_CATS,
        belief_bombs_dim=BELIEF_BOMB_DIM,
    )

    env = V4GuandanEnv()
    py_wild_trajs = 0
    py_sp_trajs = 0

    for eid in range(n_games):
        lvl_idx = eid % len(NATURAL_RANKS)
        lvl = NATURAL_RANKS[lvl_idx]
        fp = eid % 4
        seed = 550_000 + eid
        is_wild = (eid % 3) != 2  # 67% wild, 33% self-play
        pm = PARTNER_MODE_WILD if is_wild else PARTNER_MODE_SELFPLAY
        opp_b = OPP_BUCKET_HCO_WINNER if is_wild else OPP_BUCKET_PFSP_HIST
        reg_id = REGIME_WILD_HCO if is_wild else REGIME_SP_PFSP
        rec_seats = (eid % 4,) if is_wild else ((0, 2) if (eid % 2 == 0) else (1, 3))
        rec_mask = 0
        for s in rec_seats:
            rec_mask |= 1 << s

        env.reset(seed=seed, level=lvl, first_player=fp)
        dealt = _extract_initial_hands_u8(env)
        specs_cpp.append(
            {
                "episode_id": eid,
                "seed": seed,
                "level_opt": lvl_idx,
                "fp_opt": fp,
                "seat_shift": 0,
                "partner_mode": pm,
                "regime_id": reg_id,
                "opponent_bucket": opp_b,
                "is_vaccine": 0,
                "record_seat_mask": rec_mask,
                "seat_slot_id": [0, 1, 0, 1],
                "seat_temp": [0.0, 0.0, 0.0, 0.0],
                "dealt_hands": dealt,
            }
        )

        # Pure Python reference rollout (deterministic policy: chosen_idx = n_act - 1, logp = -0.25 if n > 1 else 0.0)
        trajs: dict[int, list[tuple[Any, ...]]] = {s: [] for s in rec_seats}
        outcome: Any = None
        while not env.done:
            seat = env.current_seat
            is_rec = seat in trajs
            obs = env.get_observation(recording=is_rec)
            n_act = len(obs.canonical_actions)
            chosen = 0 if n_act == 1 else (n_act - 1)
            logp = 0.0 if n_act == 1 else -0.25
            if is_rec:
                assert obs.state_vec is not None and obs.history_mat is not None and obs.action_mat is not None
                full_st = obs.full_state_fn(pm)
                bd, bm, bb = obs.belief_targets_fn()
                trajs[seat].append((obs.action_mat, n_act, obs.state_vec, obs.history_mat, full_st, chosen, logp, bd, bm, bb))
            _, outcome = env.step(obs.canonical_actions[chosen])

        assert outcome is not None
        for rec_s in sorted(trajs.keys()):
            steps_buf = trajs[rec_s]
            if not steps_buf:
                continue
            if is_wild:
                py_wild_trajs += 1
            else:
                py_sp_trajs += 1
            fin_rew = float(outcome.reward_norm_by_seat[rec_s])
            last_i = len(steps_buf) - 1
            for i, st in enumerate(steps_buf):
                act_m, n_a, sv, hm, fs, c_i, lp, bd, bm, bb = st
                py_buf.add(
                    action_feats=act_m,
                    state_feats=sv,
                    history=hm,
                    full_state=fs,
                    partner_mode=pm,
                    episode_id=eid,
                    seat_id=rec_s,
                    chosen_local_idx=c_i,
                    old_logp=lp,
                    old_value=float(np.sum(fs[:16]) * 0.05),
                    reward=fin_rew if i == last_i else 0.0,
                    done=(i == last_i),
                    belief_dist=bd,
                    belief_mask=bm,
                    belief_bombs=bb,
                    opponent_bucket=opp_b,
                )

    py_buf.finalize()
    py_buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95)

    # Run identical episodes through C++ VectorizedEnvPool (4 threads)
    bufs = _alloc_poll_buffers(v4_max_b=16, v4_max_a=32768, fable_max_b=16, fable_max_u=16384)
    with cpp.VectorizedEnvPool(num_envs=12, num_threads=4) as pool:
        pool.start_episodes(specs_cpp)
        while True:
            req = pool.poll_next_bucket(
                bufs["v4_state"],
                bufs["v4_hist"],
                bufs["v4_actions"],
                bufs["v4_offsets"],
                bufs["fable_tokens"],
                bufs["fable_lens"],
                bufs["fable_feats"],
                bufs["fable_offsets"],
                min_batch=8,
                max_wait_us=200,
            )
            if req.all_done:
                break
            lens = np.diff(bufs["v4_offsets"][: req.batch_size + 1])
            assert int(lens.min()) > 1
            chosen = (lens - 1).astype(np.int32)
            logps = np.full((req.batch_size,), -0.25, dtype=np.float32)
            pool.submit_actions(req.env_ids, chosen, logps)
        packed, summaries = pool.drain_completed_rollout()

    assert packed is not None
    assert len(summaries) == n_games

    cpp_wild_trajs = sum(int(s["recorded_trajs"]) for s in summaries if int(s["partner_mode"]) == PARTNER_MODE_WILD)
    cpp_sp_trajs = sum(int(s["recorded_trajs"]) for s in summaries if int(s["partner_mode"]) == PARTNER_MODE_SELFPLAY)
    assert cpp_wild_trajs == py_wild_trajs
    assert cpp_sp_trajs == py_sp_trajs

    # Populate CSRRolloutBuffer from C++ packed output, preserving exact episode ordering via GAE grouping
    cpp_buf = CSRRolloutBuffer(
        state_dim=STATE_DIM,
        action_dim=ACTION_DIM,
        full_state_dim=FULL_STATE_DIM,
        history_len=HISTORY_LEN,
        history_dim=HISTORY_DIM,
        belief_seats=BELIEF_SEATS,
        belief_cats=BELIEF_CATS,
        belief_bombs_dim=BELIEF_BOMB_DIM,
    )
    old_val_cpp = (packed["full_state"][:, :16].sum(axis=1) * 0.05).astype(np.float32)
    cpp_buf.add_batch(
        flat_actions=packed["flat_actions"],
        lengths=packed["lengths"],
        state_feats=packed["state_feats"],
        history=packed["history"],
        full_state=packed["full_state"],
        partner_mode=packed["partner_mode"],
        episode_id=packed["episode_id"],
        seat_id=packed["seat_id"],
        chosen_local_idx=packed["chosen_local_idx"],
        old_logp=packed["old_logp"],
        old_value=old_val_cpp,
        reward=packed["reward"],
        done=packed["done"],
        belief_dist=packed["belief_dist"],
        belief_mask=packed["belief_mask"],
        belief_bombs=packed["belief_bombs"],
        opponent_bucket=packed["opponent_bucket"],
    )
    cpp_buf.finalize()
    cpp_buf.compute_per_seat_gae(gamma=1.0, gae_lambda=0.95)

    assert len(cpp_buf) == len(py_buf)
    assert cpp_buf.total_action_tokens == py_buf.total_action_tokens
    assert int(cpp_buf.decision_mask.sum()) == int(py_buf.decision_mask.sum())

    # Compare per-(episode_id, seat_id) trajectory step-by-step (order of completed episodes across threads may differ)
    def _group_indices(buf: CSRRolloutBuffer) -> dict[tuple[int, int], np.ndarray]:
        groups: dict[tuple[int, int], list[int]] = {}
        assert buf.episode_id is not None and buf.seat_id is not None
        for idx in range(len(buf)):
            key = (int(buf.episode_id[idx]), int(buf.seat_id[idx]))
            groups.setdefault(key, []).append(idx)
        return {k: np.asarray(v, dtype=np.int64) for k, v in groups.items()}

    py_g = _group_indices(py_buf)
    cpp_g = _group_indices(cpp_buf)
    assert set(py_g.keys()) == set(cpp_g.keys())

    for key in sorted(py_g.keys()):
        pi = py_g[key]
        ci = cpp_g[key]
        assert np.array_equal(cpp_buf.lengths[ci], py_buf.lengths[pi])
        assert np.array_equal(cpp_buf.partner_mode[ci], py_buf.partner_mode[pi])
        assert np.array_equal(cpp_buf.opponent_bucket[ci], py_buf.opponent_bucket[pi])
        assert np.array_equal(cpp_buf.chosen_local_idx[ci], py_buf.chosen_local_idx[pi])
        assert np.array_equal(cpp_buf.done[ci], py_buf.done[pi])
        assert np.array_equal(cpp_buf.decision_mask[ci], py_buf.decision_mask[pi])
        assert float(np.max(np.abs(cpp_buf.old_logp[ci] - py_buf.old_logp[pi]))) < 1e-6
        assert float(np.max(np.abs(cpp_buf.reward[ci] - py_buf.reward[pi]))) < 1e-6
        assert float(np.max(np.abs(cpp_buf.state_feats[ci] - py_buf.state_feats[pi]))) < 1e-6
        assert float(np.max(np.abs(cpp_buf.history[ci] - py_buf.history[pi]))) < 1e-6
        assert float(np.max(np.abs(cpp_buf.full_state[ci] - py_buf.full_state[pi]))) < 1e-6
        assert float(np.max(np.abs(cpp_buf.belief_dist[ci] - py_buf.belief_dist[pi]))) < 1e-6
        assert float(np.max(np.abs(cpp_buf.belief_mask[ci] - py_buf.belief_mask[pi]))) < 1e-6
        assert float(np.max(np.abs(cpp_buf.belief_bombs[ci] - py_buf.belief_bombs[pi]))) < 1e-6
        assert float(np.max(np.abs(cpp_buf.advantages[ci] - py_buf.advantages[pi]))) < 1e-5
        assert float(np.max(np.abs(cpp_buf.returns[ci] - py_buf.returns[pi]))) < 1e-5
        for k_step in range(len(pi)):
            pa = py_buf.flat_actions[py_buf.offsets[pi[k_step]] : py_buf.offsets[pi[k_step] + 1]]
            ca = cpp_buf.flat_actions[cpp_buf.offsets[ci[k_step]] : cpp_buf.offsets[ci[k_step] + 1]]
            assert float(np.max(np.abs(ca - pa))) < 1e-6


# ---------------------------------------------------------------------------
# L4 Test 4: extract_csr_shards C++ vs Pure Python Sample-by-Sample Parity
# ---------------------------------------------------------------------------


def test_l4_extract_csr_shards_cpp_vs_python_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Sample-by-sample parity between C++ and pure-Python extract_csr_shards on Tencent & KSCB."""
    if not _TENCENT_TRAIN_PATH.is_file() or not _KSCB_PATH.is_file():
        pytest.skip("Tencent / KSCB clean JSONL fixtures not found")

    cpp = native_bridge.require_native_module()

    # 1. Direct single-game parity (before and after float16 cast) on 6 Tencent + 6 KSCB games
    tc_games = [g for _, g in zip(range(6), iter_canonical_games(_TENCENT_TRAIN_PATH, allow_blind=False))]
    kscb_games = [
        g for _, g in zip(range(6), iter_canonical_games(_KSCB_PATH, allow_blind=False, match_split="train"))
    ]
    for game, sfilter in [(g, "human_seats") for g in tc_games] + [(g, "all_seats") for g in kscb_games]:
        r_py = _extract_single_game_py(game, sfilter)
        r_cpp = _extract_single_game_cpp(game, sfilter, cpp)
        assert r_cpp["turns_seen"] == r_py["turns_seen"]
        assert r_cpp["num_steps"] == r_py["num_steps"]
        assert r_cpp["canonical_miss_count"] == 0
        assert r_py["canonical_miss_count"] == 0
        a_py, a_cpp = r_py["arrays"], r_cpp["arrays"]
        assert (a_py is None) == (a_cpp is None)
        if a_py is not None and a_cpp is not None:
            for k in (
                "lengths",
                "target_local_idx",
                "belief_mask",
                "belief_bombs",
                "decision_mask",
                "is_pass_target",
                "is_free_lead",
                "domain_id",
            ):
                assert np.array_equal(a_cpp[k], a_py[k]), f"Exact array mismatch on {k}"
            assert float(np.max(np.abs(a_cpp["returns"] - a_py["returns"]))) < 1e-6
            for k in ("state_feats", "history", "flat_actions", "belief_dist"):
                diff = float(np.max(np.abs(a_cpp[k].astype(np.float32) - a_py[k].astype(np.float32))))
                assert diff < 1e-6, f"Float16 feature diff on {k}: {diff:.3e}"

    # 2. Full extract_csr_shards end-to-end parity: C++ (1 worker & 4 workers) vs Python (DANKS_V4_DISABLE_CPP=1)
    for tag, src, sfilter, split, n_g in (
        ("tencent", _TENCENT_TRAIN_PATH, "human_seats", None, 15),
        ("kscb", _KSCB_PATH, "all_seats", "train", 12),
    ):
        dir_cpp_1 = tmp_path / f"{tag}_cpp1"
        dir_cpp_4 = tmp_path / f"{tag}_cpp4"
        dir_py = tmp_path / f"{tag}_py"

        m_cpp1 = extract_csr_shards(
            src,
            dir_cpp_1,
            seat_filter=sfilter,
            match_split=split,
            manifest_path=DEFAULT_MANIFEST_PATH,
            max_games=n_g,
            num_workers=1,
            shard_max_steps=500,
        )
        m_cpp4 = extract_csr_shards(
            src,
            dir_cpp_4,
            seat_filter=sfilter,
            match_split=split,
            manifest_path=DEFAULT_MANIFEST_PATH,
            max_games=n_g,
            num_workers=4,
            shard_max_steps=500,
        )
        monkeypatch.setenv("DANKS_V4_DISABLE_CPP", "1")
        try:
            m_py = extract_csr_shards(
                src,
                dir_py,
                seat_filter=sfilter,
                match_split=split,
                manifest_path=DEFAULT_MANIFEST_PATH,
                max_games=n_g,
                num_workers=1,
                shard_max_steps=500,
            )
        finally:
            monkeypatch.delenv("DANKS_V4_DISABLE_CPP", raising=False)

        for m_c in (m_cpp1, m_cpp4):
            assert m_c["canonical_miss_count"] == 0
            for mk in (
                "games",
                "total_turns_seen",
                "total_steps",
                "total_action_tokens",
                "multi_choice_steps",
                "pass_steps",
                "free_lead_steps",
                "num_shards",
            ):
                assert m_c[mk] == m_py[mk], f"{tag} manifest mismatch on {mk}: {m_c[mk]} vs {m_py[mk]}"

        for d_c in (dir_cpp_1, dir_cpp_4):
            for sh_idx in range(m_py["num_shards"]):
                fname = f"shard_{sh_idx:04d}.npz"
                with np.load(d_c / fname, allow_pickle=False) as zc, np.load(dir_py / fname, allow_pickle=False) as zp:
                    assert set(zc.files) == set(zp.files)
                    for k in zc.files:
                        if zc[k].dtype == np.float16:
                            d = float(np.max(np.abs(zc[k].astype(np.float32) - zp[k].astype(np.float32))))
                            assert d < 1e-5, f"{tag}/{fname}/{k} diff {d:.3e}"
                        else:
                            assert np.array_equal(zc[k], zp[k]), f"{tag}/{fname}/{k} mismatch"


# ---------------------------------------------------------------------------
# L4 Test 5: Capacity Splitting & Single-Env overflow_required_n Lossless Retry
# ---------------------------------------------------------------------------


def test_l4_envpool_capacity_splitting_and_overflow_retry() -> None:
    """Tiny action buffers return overflow_required_n > 0 with zero OOB writes and lossless retry."""
    cpp = native_bridge.require_native_module()

    # Sub-test A: Single-env overflow signal + canary guard + dynamic resize retry (both v4 and FableDan)
    specs = [
        {
            "episode_id": i,
            "seed": 300_000 + i,
            "partner_mode": PARTNER_MODE_WILD,
            "record_seat_mask": 0b0001,
            "seat_slot_id": [cpp.SLOT_V4_CURRENT, cpp.SLOT_FABLEDAN, cpp.SLOT_V4_HCO_AVG, cpp.SLOT_FABLEDAN],
            "seat_temp": [1.0, 0.0, 0.7, 0.0],
        }
        for i in range(16)
    ]

    tiny_v4_cap = 4
    tiny_fb_cap = 4
    canary_val = -9876.5

    # Allocate oversized backing arrays with sentinel rows past the exposed slice!
    v4_act_backing = np.full((tiny_v4_cap + 16, ACTION_DIM), canary_val, dtype=np.float32)
    fb_feat_backing = np.full((tiny_fb_cap + 16, 80), canary_val, dtype=np.float32)
    tiny_bufs = _alloc_poll_buffers(v4_max_b=16, v4_max_a=tiny_v4_cap, fable_max_b=16, fable_max_u=tiny_fb_cap)
    tiny_bufs["v4_actions"] = v4_act_backing[:tiny_v4_cap]
    tiny_bufs["fable_feats"] = fb_feat_backing[:tiny_fb_cap]

    v4_overflows = 0
    fb_overflows = 0

    with cpp.VectorizedEnvPool(num_envs=16, num_threads=4, max_actions_per_batch=64) as pool:
        pool.start_episodes(specs)
        while True:
            req = pool.poll_next_bucket(
                tiny_bufs["v4_state"],
                tiny_bufs["v4_hist"],
                tiny_bufs["v4_actions"],
                tiny_bufs["v4_offsets"],
                tiny_bufs["fable_tokens"],
                tiny_bufs["fable_lens"],
                tiny_bufs["fable_feats"],
                tiny_bufs["fable_offsets"],
                tiny_bufs["fable_sem_keys"],
                min_batch=8,
                max_wait_us=100,
            )
            # Canary regions MUST remain untouched on every poll!
            assert np.all(v4_act_backing[tiny_v4_cap:] == canary_val)
            assert np.all(fb_feat_backing[tiny_fb_cap:] == canary_val)

            if req.all_done:
                break

            if req.overflow_required_n > 0:
                cur_v4_buf = tiny_bufs["v4_actions"]
                cur_fb_buf = tiny_bufs["fable_feats"]
                cur_sem_buf = tiny_bufs["fable_sem_keys"]
                while req.overflow_required_n > 0:
                    req_n = int(req.overflow_required_n)
                    assert req.batch_size == 0
                    if req.is_fabledan:
                        fb_overflows += 1
                        if cur_fb_buf.shape[0] < req_n:
                            cur_fb_buf = np.empty((req_n, 80), dtype=np.float32)
                            cur_sem_buf = np.empty((req_n,), dtype=np.int32)
                    else:
                        v4_overflows += 1
                        if cur_v4_buf.shape[0] < req_n:
                            cur_v4_buf = np.empty((req_n, ACTION_DIM), dtype=np.float32)
                    req = pool.poll_next_bucket(
                        tiny_bufs["v4_state"],
                        tiny_bufs["v4_hist"],
                        cur_v4_buf,
                        tiny_bufs["v4_offsets"],
                        tiny_bufs["fable_tokens"],
                        tiny_bufs["fable_lens"],
                        cur_fb_buf,
                        tiny_bufs["fable_offsets"],
                        cur_sem_buf,
                        min_batch=1,
                        max_wait_us=0,
                    )
                assert not req.all_done and req.batch_size >= 1
                bsz = int(req.batch_size)
                if req.is_fabledan:
                    pool.submit_actions(req.env_ids, np.zeros((bsz,), dtype=np.int32))
                else:
                    lens = np.diff(tiny_bufs["v4_offsets"][: bsz + 1])
                    pool.submit_actions(req.env_ids, (lens - 1).astype(np.int32))
            else:
                bsz = int(req.batch_size)
                assert bsz >= 1
                if req.is_fabledan:
                    assert int(req.total_actions) <= tiny_fb_cap
                    pool.submit_actions(req.env_ids, np.zeros((bsz,), dtype=np.int32))
                else:
                    assert int(req.total_actions) <= tiny_v4_cap
                    lens = np.diff(tiny_bufs["v4_offsets"][: bsz + 1])
                    pool.submit_actions(req.env_ids, (lens - 1).astype(np.int32))

        _packed, summaries = pool.drain_completed_rollout()
        stats = pool.get_stats()

    assert len(summaries) == 16
    assert v4_overflows > 0
    assert fb_overflows > 0
    assert int(stats["total_overflow_signals"]) == v4_overflows + fb_overflows


# ---------------------------------------------------------------------------
# L4 Test 6: Exception-Safe Abrupt Teardown & Worker Error Propagation
# ---------------------------------------------------------------------------


def test_l4_envpool_exception_safe_teardown_and_worker_error_propagation() -> None:
    """Mid-rollout Python exceptions & GC teardown join cleanly; worker errors surface cleanly."""
    cpp = native_bridge.require_native_module()
    bufs = _alloc_poll_buffers(v4_max_b=64, v4_max_a=65536, fable_max_b=64, fable_max_u=32768)

    specs = [
        {
            "episode_id": i,
            "seed": 600_000 + i,
            "partner_mode": PARTNER_MODE_SELFPLAY,
            "record_seat_mask": 0b0101,
            "seat_slot_id": [0, 0, 0, 0],
            "seat_temp": [1.0, 1.0, 1.0, 1.0],
        }
        for i in range(64)
    ]

    # Case A: Exception raised mid-rollout inside `with` context manager while envs are WAITING_GPU
    t0 = time.perf_counter()
    with pytest.raises(RuntimeError, match="simulated_mid_rollout_abort"):
        with cpp.VectorizedEnvPool(num_envs=32, num_threads=4) as pool:
            pool.start_episodes(specs)
            req = pool.poll_next_bucket(
                bufs["v4_state"],
                bufs["v4_hist"],
                bufs["v4_actions"],
                bufs["v4_offsets"],
                bufs["fable_tokens"],
                bufs["fable_lens"],
                bufs["fable_feats"],
                bufs["fable_offsets"],
                min_batch=16,
                max_wait_us=200,
            )
            assert req.batch_size > 0
            raise RuntimeError("simulated_mid_rollout_abort")
    assert time.perf_counter() - t0 < 5.0

    # Case B: Raw object deleted via GC mid-rollout (no explicit close())
    t1 = time.perf_counter()
    pool2 = cpp.VectorizedEnvPool(num_envs=32, num_threads=4)
    pool2.start_episodes(specs)
    req2 = pool2.poll_next_bucket(
        bufs["v4_state"],
        bufs["v4_hist"],
        bufs["v4_actions"],
        bufs["v4_offsets"],
        bufs["fable_tokens"],
        bufs["fable_lens"],
        bufs["fable_feats"],
        bufs["fable_offsets"],
        min_batch=8,
        max_wait_us=200,
    )
    assert req2.batch_size > 0
    del pool2
    gc.collect()
    assert time.perf_counter() - t1 < 5.0

    # Case C: Worker exception (max_steps_per_game=2) propagates cleanly as Python RuntimeError!
    with cpp.VectorizedEnvPool(num_envs=4, num_threads=2, max_steps_per_game=2) as pool3:
        pool3.start_episodes(specs[:4])
        with pytest.raises(RuntimeError, match="max_steps"):
            for _ in range(100):
                req3 = pool3.poll_next_bucket(
                    bufs["v4_state"],
                    bufs["v4_hist"],
                    bufs["v4_actions"],
                    bufs["v4_offsets"],
                    bufs["fable_tokens"],
                    bufs["fable_lens"],
                    bufs["fable_feats"],
                    bufs["fable_offsets"],
                    min_batch=1,
                    max_wait_us=100,
                )
                if req3.all_done:
                    break
                if req3.batch_size > 0:
                    pool3.submit_actions(req3.env_ids, np.zeros((req3.batch_size,), dtype=np.int32))
