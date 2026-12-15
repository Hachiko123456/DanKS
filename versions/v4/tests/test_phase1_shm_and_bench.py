"""Windows-spawn-safe pytest suite for Phase 1D-SHM (SHMInferenceServer) & Phase 1 Benchmarks."""
from __future__ import annotations

import json
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pytest
import torch

V4_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(V4_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v4.bench.bench_v4 import CPU_LATENCY_GATES_MS, DEFAULT_BENCHMARK_JSON  # noqa: E402
from DanKS_v4.core.schema import ACTION_DIM, HISTORY_DIM, HISTORY_LEN, STATE_DIM  # noqa: E402
from DanKS_v4.model.network import DanKSv4Net, ModelConfig  # noqa: E402
from DanKS_v4.rl.shm_inference_server import (  # noqa: E402
    SHMInferenceClient,
    SHMInferenceServer,
    _FLAG_OVERFLOW,
    _OP_ERROR,
    _OP_INFER,
    _REQ_HEADER_STRUCT,
    _RESP_ACK_STRUCT,
    _pack_state_dict_to_shm,
    _unpack_state_dict_from_shm,
)


# ---------------------------------------------------------------------------
# Deterministic Synthetic Test Data & Top-Level Spawn Workers
# ---------------------------------------------------------------------------


def _make_sample(seed: int, n_actions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    state = rng.standard_normal((STATE_DIM,), dtype=np.float32) * 0.5
    hist = rng.standard_normal((HISTORY_LEN, HISTORY_DIM), dtype=np.float32) * 0.5
    acts = rng.standard_normal((int(n_actions), ACTION_DIM), dtype=np.float32) * 0.5
    return state, hist, acts


def _test_devices() -> list[str]:
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


def _parity_worker_fn(
    worker_cfg: Any,
    cases: list[tuple[int, int, bool]],
    barrier: Any,
    out_q: Any,
) -> None:
    """Spawned worker for Test 1: runs ragged N cases concurrently with peers."""
    results: list[tuple[int, int, bool, int, float, float | None, bool]] = []
    with SHMInferenceClient.from_config(worker_cfg) as client:
        for seed, n_actions, need_v_pub in cases:
            state, hist, acts = _make_sample(seed, n_actions)
            barrier.wait()
            res = client.infer(
                "v4_current",
                state,
                hist,
                acts,
                temperature=0.0,
                need_v_pub=need_v_pub,
            )
            results.append(
                (seed, n_actions, need_v_pub, res.chosen_idx, res.logp, res.v_pub, res.skipped_nn)
            )
    out_q.put((int(worker_cfg.worker_id), results))


def _multimodel_worker_fn(
    worker_cfg: Any,
    jobs: list[tuple[str, int, int, float]],
    barrier: Any,
    out_q: Any,
) -> None:
    """Spawned worker for Test 3: concurrently queries model_a and model_b in same batches."""
    results: list[tuple[str, int, int, float, int, float, float | None, bool]] = []
    with SHMInferenceClient.from_config(worker_cfg) as client:
        for model_id, seed, n_actions, temp in jobs:
            state, hist, acts = _make_sample(seed, n_actions)
            barrier.wait()
            res = client.infer(
                model_id,
                state,
                hist,
                acts,
                temperature=temp,
                need_v_pub=True,
                seed=(seed + 777) if temp > 0.0 else None,
            )
            results.append(
                (model_id, seed, n_actions, temp, res.chosen_idx, res.logp, res.v_pub, res.skipped_nn)
            )
    out_q.put((int(worker_cfg.worker_id), results))


def _mixed_3way_worker_fn(
    worker_cfg: Any,
    seed: int,
    n_actions: int,
    temperature: float,
    req_seed: int | None,
    barrier: Any,
    out_q: Any,
) -> None:
    """Spawned worker for Test 7: submits greedy / unseeded / seeded in the same micro-batch."""
    with SHMInferenceClient.from_config(worker_cfg) as client:
        state, hist, acts = _make_sample(seed, n_actions)
        barrier.wait(timeout=30.0)
        res = client.infer(
            "v4_current",
            state,
            hist,
            acts,
            temperature=temperature,
            need_v_pub=True,
            seed=req_seed,
        )
    out_q.put((int(worker_cfg.worker_id), res.chosen_idx, res.logp, res.v_pub, res.skipped_nn))


def _bad_overflow_worker_fn(
    worker_cfg: Any,
    barrier: Any,
    out_q: Any,
) -> None:
    """Spawned worker for Test 8a: sends one missing overflow SHM request, then one healthy request."""
    with SHMInferenceClient.from_config(worker_cfg) as client:
        assert client._conn is not None
        bogus_name = b"danks_v4_nonexistent_overflow_shm_999999"
        bad_pkt = (
            _REQ_HEADER_STRUCT.pack(
                _OP_INFER,
                999,
                int(worker_cfg.worker_id),
                0,
                400,
                0.0,
                0,
                _FLAG_OVERFLOW,
                len(bogus_name),
            )
            + bogus_name
        )
        barrier.wait(timeout=30.0)
        client._conn.send_bytes(bad_pkt)
        ack_raw = client._conn.recv_bytes()
        op, ack_req_id, status_code = _RESP_ACK_STRUCT.unpack_from(ack_raw, 0)
        err_msg = ack_raw[_RESP_ACK_STRUCT.size :].decode("utf-8", errors="replace")

        # Follow up immediately with a healthy request on the SAME worker slot to verify recovery
        state, hist, acts = _make_sample(8800, 16)
        ok_res = client.infer("v4_current", state, hist, acts, temperature=0.0)

    out_q.put(
        (
            int(worker_cfg.worker_id),
            "bad_overflow",
            op,
            ack_req_id,
            status_code,
            err_msg,
            ok_res.chosen_idx,
            ok_res.logp,
            ok_res.v_pub,
        )
    )


def _healthy_peer_worker_fn(
    worker_cfg: Any,
    seed: int,
    n_actions: int,
    barrier: Any,
    out_q: Any,
) -> None:
    """Spawned healthy sibling for Test 8a sharing a micro-batch with a bad overflow request."""
    with SHMInferenceClient.from_config(worker_cfg) as client:
        state, hist, acts = _make_sample(seed, n_actions)
        barrier.wait(timeout=30.0)
        res = client.infer("v4_current", state, hist, acts, temperature=0.0)
    out_q.put(
        (int(worker_cfg.worker_id), "healthy", res.chosen_idx, res.logp, res.v_pub, res.skipped_nn)
    )


def _crash_worker_fn(worker_cfg: Any, barrier: Any) -> None:
    """Spawned worker for Test 8b: runs 1 request then terminates abruptly via os._exit(1)."""
    client = SHMInferenceClient.from_config(worker_cfg)
    state, hist, acts = _make_sample(8900, 12)
    client.infer("v4_current", state, hist, acts, temperature=0.0)
    barrier.wait(timeout=30.0)
    os._exit(1)


def _survivor_worker_fn(
    worker_cfg: Any,
    seeds: list[int],
    barrier: Any,
    after_crash_evt: Any,
    out_q: Any,
) -> None:
    """Spawned healthy sibling for Test 8b: keeps querying server after peer abruptly dies."""
    rows: list[tuple[int, int, float, float | None]] = []
    with SHMInferenceClient.from_config(worker_cfg) as client:
        s0, h0, a0 = _make_sample(seeds[0], 20)
        client.infer("v4_current", s0, h0, a0, temperature=0.0)
        barrier.wait(timeout=30.0)
        assert after_crash_evt.wait(timeout=30.0)
        for seed in seeds:
            state, hist, acts = _make_sample(seed, 24)
            res = client.infer("v4_current", state, hist, acts, temperature=0.0)
            rows.append((seed, res.chosen_idx, res.logp, res.v_pub))
    out_q.put((int(worker_cfg.worker_id), rows))


# ---------------------------------------------------------------------------
# Test 1: Multi-Worker Ragged SHM Parity (4 Workers, N in {1, 2, 17, 128, 512})
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _test_devices())
def test_1_multiworker_shm_ragged_parity(device: str) -> None:
    torch.manual_seed(101)
    ref_net = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()

    ragged_ns = [1, 2, 17, 128, 512]
    num_workers = 4
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(num_workers)
    out_q = ctx.Queue()

    per_worker_cases: list[list[tuple[int, int, bool]]] = []
    for w in range(num_workers):
        w_cases: list[tuple[int, int, bool]] = []
        for idx, n_act in enumerate(ragged_ns):
            # Include both need_v_pub=False (triggers N==1 short-circuit) and need_v_pub=True
            seed = 1000 + w * 100 + idx * 7
            w_cases.append((seed, n_act, False))
            if n_act == 1:
                w_cases.append((seed + 1, n_act, True))
        per_worker_cases.append(w_cases)

    with SHMInferenceServer(
        {"v4_current": ref_net},
        num_workers=num_workers,
        max_shm_n=1024,
        device=device,
        max_batch_wait_ms=3.0,
        allow_tf32=False,
    ) as srv:
        procs = []
        for w in range(num_workers):
            p = ctx.Process(
                target=_parity_worker_fn,
                args=(srv.get_worker_config(w), per_worker_cases[w], barrier, out_q),
            )
            p.start()
            procs.append(p)
        srv.close_local_worker_conns()

        collected: dict[int, list[Any]] = {}
        for _ in range(num_workers):
            wid, rows = out_q.get(timeout=60.0)
            collected[wid] = rows

        for p in procs:
            p.join(timeout=30.0)
            assert p.exitcode == 0

        stats = srv.get_stats()
        assert stats["overflow_requests"] == 0
        # 4 workers * (4 multi-action + 1 singleton-with-v_pub) = 20 IPC requests; 4 N==1 skipped!
        assert stats["total_requests"] == num_workers * 5

    for w in range(num_workers):
        for seed, n_act, need_v_pub, chosen_idx, logp, v_pub, skipped_nn in collected[w]:
            state, hist, acts = _make_sample(seed, n_act)
            ref = ref_net.act_single_step(
                state,
                hist,
                acts,
                temperature=0.0,
                compute_v_pub_if_singleton=need_v_pub,
            )
            assert chosen_idx == ref.chosen_idx, f"worker={w} N={n_act} chosen_idx mismatch"
            assert skipped_nn == ref.skipped_nn
            assert abs(logp - ref.logp) < 1e-5, f"worker={w} N={n_act} logp diff={abs(logp - ref.logp)}"
            if ref.v_pub is None:
                assert v_pub is None
            else:
                assert v_pub is not None
                assert abs(v_pub - ref.v_pub) < 1e-5, f"worker={w} N={n_act} v_pub diff={abs(v_pub - ref.v_pub)}"


# ---------------------------------------------------------------------------
# Test 2: Large-N Overflow Fallback (N = 1,400 > max_shm_n = 256) & Zero Leaks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _test_devices())
def test_2_large_n_overflow_fallback_and_clean_unlink(device: str) -> None:
    torch.manual_seed(202)
    ref_net = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()

    max_shm_n = 256
    overflow_n = 1400
    state, hist, acts = _make_sample(2026, overflow_n)

    # Bias action index 1397 (well beyond max_shm_n=256) so we prove ZERO truncation of tail actions!
    ref = ref_net.act_single_step(state, hist, acts, temperature=0.0)
    # Find an action row that scores highest and place it at index 1397
    if ref.chosen_idx != 1397:
        acts = acts.copy()
        acts[[ref.chosen_idx, 1397]] = acts[[1397, ref.chosen_idx]]
        ref = ref_net.act_single_step(state, hist, acts, temperature=0.0)
    assert ref.chosen_idx == 1397, "Test setup guarantees winning action sits strictly beyond max_shm_n"

    with SHMInferenceServer(
        {"v4_current": ref_net},
        num_workers=2,
        max_shm_n=max_shm_n,
        device=device,
        max_batch_wait_ms=1.0,
        allow_tf32=False,
    ) as srv:
        with srv.create_client(0) as client:
            res = client.infer("v4_current", state, hist, acts, temperature=0.0)
            assert not res.skipped_nn
            assert res.chosen_idx == ref.chosen_idx == 1397
            assert abs(res.logp - ref.logp) < 1e-5
            assert res.v_pub is not None and ref.v_pub is not None
            assert abs(res.v_pub - ref.v_pub) < 1e-5
            assert client.overflow_count == 1
            ov_name = client.last_overflow_shm_name
            assert ov_name is not None and len(ov_name) > 0

            # Verify overflow SharedMemory segment is unlinked & closed cleanly (zero leak!)
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=ov_name, create=False)

            # Also test stochastic sampling on overflow N=1400
            res_stoch = client.infer("v4_current", state, hist, acts, temperature=1.0)
            assert 0 <= res_stoch.chosen_idx < overflow_n
            assert np.isfinite(res_stoch.logp) and res_stoch.logp <= 0.0
            ov_name_2 = client.last_overflow_shm_name
            assert ov_name_2 is not None and ov_name_2 != ov_name
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=ov_name_2, create=False)

            # Also verify overflow SHM cleanup even if the server rejects an invalid model_slot_id
            with pytest.raises(RuntimeError, match="Unknown model_slot_id"):
                client.infer(999, state, hist, acts, temperature=0.0)
            ov_name_err = client.last_overflow_shm_name
            assert ov_name_err is not None
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=ov_name_err, create=False)

        stats = srv.get_stats()
        assert stats["overflow_requests"] == 2
        assert stats["peak_overflow_n"] == overflow_n


# ---------------------------------------------------------------------------
# Test 3: model_id-Grouped Multi-Model Concurrency & Mixed Temperatures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _test_devices())
def test_3_model_id_grouped_multimodel_concurrency(device: str) -> None:
    torch.manual_seed(301)
    net_a = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()
    torch.manual_seed(999)
    net_b = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()
    # Shift net_b output layers so net_a and net_b are unmistakably distinct
    with torch.no_grad():
        net_b.v_pub_head.out.bias.fill_(3.5)
        net_b.policy_head.out.weight.mul_(-2.5)

    num_workers = 4
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(num_workers)
    out_q = ctx.Queue()

    # 4 concurrent workers interleaved across model_a & model_b with mixed temperatures
    worker_jobs: list[list[tuple[str, int, int, float]]] = [
        [("model_a", 3000, 32, 0.0), ("model_b", 3010, 64, 0.0), ("model_a", 3020, 48, 0.0)],
        [("model_b", 3100, 19, 0.0), ("model_a", 3110, 95, 0.0), ("model_b", 3120, 27, 0.8)],
        [("model_a", 3200, 81, 0.0), ("model_b", 3210, 11, 0.0), ("model_a", 3220, 63, 1.2)],
        [("model_b", 3300, 45, 0.0), ("model_a", 3310, 128, 0.0), ("model_b", 3320, 77, 0.0)],
    ]

    with SHMInferenceServer(
        {"model_a": net_a, "model_b": net_b},
        num_workers=num_workers,
        max_shm_n=512,
        device=device,
        max_batch_wait_ms=5.0,
        allow_tf32=False,
    ) as srv:
        procs = []
        for w in range(num_workers):
            p = ctx.Process(
                target=_multimodel_worker_fn,
                args=(srv.get_worker_config(w), worker_jobs[w], barrier, out_q),
            )
            p.start()
            procs.append(p)
        srv.close_local_worker_conns()

        collected: dict[int, list[Any]] = {}
        for _ in range(num_workers):
            wid, rows = out_q.get(timeout=60.0)
            collected[wid] = rows

        for p in procs:
            p.join(timeout=30.0)
            assert p.exitcode == 0

        stats = srv.get_stats()
        assert stats["total_requests"] == 12
        assert stats["per_model_requests"][0] == 6
        assert stats["per_model_requests"][1] == 6

    refs = {"model_a": net_a, "model_b": net_b}
    other = {"model_a": net_b, "model_b": net_a}
    for w in range(num_workers):
        for model_id, seed, n_act, temp, chosen_idx, logp, v_pub, skipped_nn in collected[w]:
            state, hist, acts = _make_sample(seed, n_act)
            assert not skipped_nn
            ref_net = refs[model_id]
            wrong_net = other[model_id]

            ref_greedy = ref_net.act_single_step(state, hist, acts, temperature=0.0)
            wrong_greedy = wrong_net.act_single_step(state, hist, acts, temperature=0.0)
            assert v_pub is not None and ref_greedy.v_pub is not None and wrong_greedy.v_pub is not None
            # Exact per-model V_pub parity (and strictly distinct from the other model!)
            assert abs(v_pub - ref_greedy.v_pub) < 1e-5
            assert abs(v_pub - wrong_greedy.v_pub) > 1.0

            if temp <= 0.0:
                assert chosen_idx == ref_greedy.chosen_idx
                assert abs(logp - ref_greedy.logp) < 1e-5
            else:
                assert 0 <= chosen_idx < n_act
                assert np.isfinite(logp) and logp <= 0.0


# ---------------------------------------------------------------------------
# Test 4: Live Hot Weight Reload (update_model_weights)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _test_devices())
def test_4_live_hot_weight_reload(device: str) -> None:
    torch.manual_seed(401)
    net_a_v1 = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()
    torch.manual_seed(402)
    net_b = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()

    # Build a FULL training model (with oracle_critic & belief_head) to verify automatic deploy stripping
    torch.manual_seed(403)
    net_a_v2_full = DanKSv4Net(ModelConfig(), deploy_only=False).to("cpu").eval()
    with torch.no_grad():
        net_a_v2_full.v_pub_head.out.bias.fill_(-4.25)
        net_a_v2_full.policy_head.out.weight.mul_(3.0)

    state, hist, acts = _make_sample(4040, 64)
    ref_a1 = net_a_v1.act_single_step(state, hist, acts, temperature=0.0)
    ref_a2 = net_a_v2_full.act_single_step(state, hist, acts, temperature=0.0)
    ref_b = net_b.act_single_step(state, hist, acts, temperature=0.0)
    assert ref_a1.v_pub is not None and ref_a2.v_pub is not None and ref_b.v_pub is not None
    assert abs(ref_a1.v_pub - ref_a2.v_pub) > 2.0

    with SHMInferenceServer(
        {"model_a": net_a_v1, "model_b": net_b},
        num_workers=2,
        max_shm_n=256,
        device=device,
        max_batch_wait_ms=1.0,
        allow_tf32=False,
    ) as srv:
        with srv.create_client(0) as client:
            # Before reload: matches v1
            r1 = client.infer("model_a", state, hist, acts, temperature=0.0)
            assert r1.chosen_idx == ref_a1.chosen_idx
            assert r1.v_pub is not None and abs(r1.v_pub - ref_a1.v_pub) < 1e-5
            assert abs(r1.logp - ref_a1.logp) < 1e-5

            # Live hot reload using full training state_dict (auto-strips oracle_critic/belief_head!)
            ver = srv.update_model_weights("model_a", net_a_v2_full.state_dict())
            assert ver == 2

            # After reload on SAME running client (zero worker restart): matches v2 100%!
            r2 = client.infer("model_a", state, hist, acts, temperature=0.0)
            assert r2.chosen_idx == ref_a2.chosen_idx
            assert r2.v_pub is not None and abs(r2.v_pub - ref_a2.v_pub) < 1e-5
            assert abs(r2.logp - ref_a2.logp) < 1e-5

            # Unrelated model_b remains completely untouched!
            rb = client.infer("model_b", state, hist, acts, temperature=0.0)
            assert rb.chosen_idx == ref_b.chosen_idx
            assert rb.v_pub is not None and abs(rb.v_pub - ref_b.v_pub) < 1e-5

        stats = srv.get_stats()
        assert stats["weight_updates"] == 1
        assert stats["weight_versions"][0] == 2
        assert stats["weight_versions"][1] == 1


# ---------------------------------------------------------------------------
# Test 5: Worker-Side N == 1 Short-Circuit (Zero IPC Roundtrips)
# ---------------------------------------------------------------------------


def test_5_worker_n1_short_circuit_zero_ipc() -> None:
    torch.manual_seed(505)
    net = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()
    state, hist, acts_1 = _make_sample(5050, 1)

    with SHMInferenceServer(
        {"v4_current": net},
        num_workers=2,
        max_shm_n=128,
        device="cpu",
        max_batch_wait_ms=1.0,
    ) as srv:
        with srv.create_client(0) as client:
            for temp in (0.0, 0.5, 1.0, 1.5):
                for _ in range(5):
                    res = client.infer(
                        "v4_current",
                        state,
                        hist,
                        acts_1,
                        temperature=temp,
                        need_v_pub=False,
                    )
                    assert res.chosen_idx == 0
                    assert res.logp == 0.0
                    assert res.v_pub is None
                    assert res.skipped_nn is True

            assert client.short_circuit_count == 20
            assert client.ipc_request_count == 0
            # Verify server processed literally ZERO inference requests!
            stats_before = srv.get_stats()
            assert stats_before["total_requests"] == 0
            assert stats_before["total_batches"] == 0

            # When need_v_pub=True on N==1, MUST dispatch to server and match forward_v_pub!
            ref = net.act_single_step(
                state, hist, acts_1, temperature=0.0, compute_v_pub_if_singleton=True
            )
            res_v = client.infer(
                "v4_current",
                state,
                hist,
                acts_1,
                temperature=0.0,
                need_v_pub=True,
            )
            assert res_v.skipped_nn is False
            assert res_v.chosen_idx == 0
            assert res_v.logp == 0.0
            assert res_v.v_pub is not None and ref.v_pub is not None
            assert abs(res_v.v_pub - ref.v_pub) < 1e-5
            assert client.ipc_request_count == 1
            assert srv.get_stats()["total_requests"] == 1


# ---------------------------------------------------------------------------
# Test 6: Clean Lifecycle Teardown & Phase 1 CPU Latency Gate Artifact Check
# ---------------------------------------------------------------------------


def test_6a_clean_lifecycle_teardown() -> None:
    torch.manual_seed(606)
    net = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()

    # Normal exit AND exception exit both unlink/close ALL SHM segments & join server process
    for raise_exc in (False, True):
        slot_names: list[str] = []
        weight_shm_name: str | None = None
        proc_ref: Any = None
        try:
            with SHMInferenceServer(
                {"v4_current": net},
                num_workers=3,
                max_shm_n=64,
                device="cpu",
                max_batch_wait_ms=1.0,
            ) as srv:
                slot_names = [s.name for s in srv._slot_shms]
                weight_shm_name = srv._weight_shm.name if srv._weight_shm is not None else None
                proc_ref = srv._proc
                assert proc_ref is not None and proc_ref.is_alive()
                if raise_exc:
                    raise RuntimeError("simulated trainer exception")
        except RuntimeError as exc:
            assert raise_exc and "simulated trainer exception" in str(exc)

        assert proc_ref is not None and not proc_ref.is_alive()
        for name in slot_names:
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name, create=False)
        if weight_shm_name is not None:
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=weight_shm_name, create=False)


def test_6b_benchmark_artifact_and_cpu_latency_gates() -> None:
    # Verify generated phase1_cpu_gpu_benchmark.json structure, Part 2 shootout, and Phase 1 CPU latency gates
    assert DEFAULT_BENCHMARK_JSON.is_file(), (
        f"Benchmark artifact missing: {DEFAULT_BENCHMARK_JSON}; run bench_v4.py first!"
    )
    data = json.loads(DEFAULT_BENCHMARK_JSON.read_text(encoding="utf-8"))

    p1 = data["part1_single_thread_cpu_latency"]
    assert p1["dataset"] == "tencent_room_train.jsonl"
    assert p1["num_games"] == 100
    assert p1["total_turns"] > 7500
    assert p1["thread_config"]["OMP_NUM_THREADS"] == "1"
    assert p1["thread_config"]["torch_num_threads"] == 1

    # Verify Part 2 shootout completed cleanly for W=8 (80 complete 4-seat games per topology)
    p2 = data["part2_topology_shootout"]
    assert "w8" in p2["runs"]
    w8 = p2["runs"]["w8"]
    assert w8["topology_a_gpu_shm"]["games_completed"] == 80
    assert w8["topology_b_cpu_workers"]["games_completed"] == 80
    assert w8["topology_a_gpu_shm"]["games_per_hour"] > 0.0
    assert w8["topology_b_cpu_workers"]["games_per_hour"] > 0.0
    assert isinstance(p2["recommendation"], str) and len(p2["recommendation"]) > 20

    # Enforce v2.1 hard single-thread CPU latency gates
    all_avg = p1["all_turns_ms"]["total"]["avg"]
    all_p95 = p1["all_turns_ms"]["total"]["p95"]
    lead_p99 = p1["lead_turns_ms"]["total"]["p99"]
    extreme_max = p1["all_turns_ms"]["total"]["max"]
    assert all_avg < CPU_LATENCY_GATES_MS["all_avg"], (
        f"all_avg gate failed: {all_avg:.3f} ms >= {CPU_LATENCY_GATES_MS['all_avg']} ms"
    )
    assert all_p95 < CPU_LATENCY_GATES_MS["all_p95"], (
        f"all_p95 gate failed: {all_p95:.3f} ms >= {CPU_LATENCY_GATES_MS['all_p95']} ms"
    )
    assert lead_p99 < CPU_LATENCY_GATES_MS["lead_p99"], (
        f"lead_p99 gate failed: {lead_p99:.3f} ms (no_gc={p1['lead_turns_ms']['total_no_gc']['p99']:.3f} ms) "
        f">= {CPU_LATENCY_GATES_MS['lead_p99']} ms | lead p99 stages: "
        f"moves={p1['lead_turns_ms']['stages']['moves']['p99']:.2f}, "
        f"dedup={p1['lead_turns_ms']['stages']['dedup']['p99']:.2f}, "
        f"encode={p1['lead_turns_ms']['stages']['encode']['p99']:.2f}, "
        f"nn={p1['lead_turns_ms']['stages']['nn']['p99']:.2f}"
    )
    assert extreme_max < CPU_LATENCY_GATES_MS["extreme_max"], (
        f"extreme_max gate failed: {extreme_max:.3f} ms (no_gc={p1['all_turns_ms']['total_no_gc']['max']:.3f} ms) "
        f">= {CPU_LATENCY_GATES_MS['extreme_max']} ms | extreme_turn={p1['extreme_turn']}"
    )
    assert p1["all_gates_passed"] is True


# ---------------------------------------------------------------------------
# Test 7: 3-Way Mixed Batch (Greedy + Unseeded Stochastic + Seeded Exact Parity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _test_devices())
def test_7_mixed_3way_temperature_and_seeded_parity(device: str) -> None:
    torch.manual_seed(707)
    ref_net = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(3)
    out_q = ctx.Queue()

    specs = [
        (7100, 48, 0.0, None),       # Worker 0: greedy
        (7200, 64, 1.0, None),       # Worker 1: unseeded stochastic
        (7300, 52, 0.7, 424242),     # Worker 2: seeded stochastic (must match ref_net + CPU gen!)
    ]

    with SHMInferenceServer(
        {"v4_current": ref_net},
        num_workers=3,
        max_shm_n=256,
        device=device,
        max_batch_wait_ms=8.0,
        allow_tf32=False,
    ) as srv:
        procs = []
        for w, (seed, n_act, temp, req_seed) in enumerate(specs):
            p = ctx.Process(
                target=_mixed_3way_worker_fn,
                args=(srv.get_worker_config(w), seed, n_act, temp, req_seed, barrier, out_q),
            )
            p.start()
            procs.append(p)
        srv.close_local_worker_conns()

        collected: dict[int, tuple[int, float, float | None, bool]] = {}
        for _ in range(3):
            wid, cidx, lp, vp, sk = out_q.get(timeout=60.0)
            collected[wid] = (cidx, lp, vp, sk)

        for p in procs:
            p.join(timeout=30.0)
            assert p.exitcode == 0

    # Worker 0: greedy exact parity
    s0, h0, a0 = _make_sample(7100, 48)
    ref0 = ref_net.act_single_step(s0, h0, a0, temperature=0.0)
    c0, lp0, vp0, sk0 = collected[0]
    assert not sk0 and c0 == ref0.chosen_idx
    assert abs(lp0 - ref0.logp) < 1e-5
    assert vp0 is not None and ref0.v_pub is not None and abs(vp0 - ref0.v_pub) < 1e-5

    # Worker 1: unseeded stochastic valid draw + exact V_pub parity
    s1, h1, a1 = _make_sample(7200, 64)
    ref1 = ref_net.act_single_step(s1, h1, a1, temperature=0.0)
    c1, lp1, vp1, sk1 = collected[1]
    assert not sk1 and 0 <= c1 < 64
    assert np.isfinite(lp1) and lp1 <= 0.0
    assert vp1 is not None and ref1.v_pub is not None and abs(vp1 - ref1.v_pub) < 1e-5

    # Worker 2: seeded stochastic exact parity with ref_net.act_single_step(..., generator=gen)
    s2, h2, a2 = _make_sample(7300, 52)
    gen2 = torch.Generator(device="cpu").manual_seed(424242)
    ref2 = ref_net.act_single_step(s2, h2, a2, temperature=0.7, generator=gen2)
    c2, lp2, vp2, sk2 = collected[2]
    assert not sk2
    assert c2 == ref2.chosen_idx, f"seeded temp=0.7 mismatch: got {c2}, expected {ref2.chosen_idx}"
    assert abs(lp2 - ref2.logp) < 1e-5
    assert vp2 is not None and ref2.v_pub is not None and abs(vp2 - ref2.v_pub) < 1e-5


# ---------------------------------------------------------------------------
# Test 8: Per-Request Bad Overflow Isolation & Abrupt Worker Crash Survival
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _test_devices())
def test_8_isolated_bad_overflow_and_worker_crash_survival(device: str) -> None:
    torch.manual_seed(808)
    ref_net = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()
    ctx = mp.get_context("spawn")

    # 8a. Missing overflow SHM on Worker 0 fails ONLY Worker 0; healthy peers 1 & 2 succeed in same batch!
    barrier_a = ctx.Barrier(3)
    out_qa = ctx.Queue()
    with SHMInferenceServer(
        {"v4_current": ref_net},
        num_workers=3,
        max_shm_n=256,
        device=device,
        max_batch_wait_ms=8.0,
        allow_tf32=False,
    ) as srv:
        p0 = ctx.Process(target=_bad_overflow_worker_fn, args=(srv.get_worker_config(0), barrier_a, out_qa))
        p1 = ctx.Process(target=_healthy_peer_worker_fn, args=(srv.get_worker_config(1), 8811, 32, barrier_a, out_qa))
        p2 = ctx.Process(target=_healthy_peer_worker_fn, args=(srv.get_worker_config(2), 8822, 64, barrier_a, out_qa))
        for p in (p0, p1, p2):
            p.start()
        srv.close_local_worker_conns()

        rows_a = {row[0]: row for row in (out_qa.get(timeout=60.0) for _ in range(3))}
        for p in (p0, p1, p2):
            p.join(timeout=30.0)
            assert p.exitcode == 0

    _, tag0, op0, ack_id0, st0, msg0, ok_c0, ok_lp0, ok_vp0 = rows_a[0]
    assert tag0 == "bad_overflow" and op0 == _OP_ERROR and ack_id0 == 999 and st0 != 0
    assert "SHM read error" in msg0
    ref_rec = ref_net.act_single_step(*_make_sample(8800, 16), temperature=0.0)
    assert ok_c0 == ref_rec.chosen_idx
    assert ok_vp0 is not None and ref_rec.v_pub is not None and abs(ok_vp0 - ref_rec.v_pub) < 1e-5

    for wid, seed, n_act in ((1, 8811, 32), (2, 8822, 64)):
        _, tag, cidx, lp, vp, sk = rows_a[wid]
        ref = ref_net.act_single_step(*_make_sample(seed, n_act), temperature=0.0)
        assert tag == "healthy" and not sk
        assert cidx == ref.chosen_idx
        assert abs(lp - ref.logp) < 1e-5
        assert vp is not None and ref.v_pub is not None and abs(vp - ref.v_pub) < 1e-5

    # 8b. Worker 0 abruptly dies (os._exit(1)) without disconnect; sibling workers 1 & 2 continue cleanly!
    barrier_b = ctx.Barrier(3)
    after_crash_evt = ctx.Event()
    out_qb = ctx.Queue()
    with SHMInferenceServer(
        {"v4_current": ref_net},
        num_workers=3,
        max_shm_n=256,
        device=device,
        max_batch_wait_ms=2.0,
        allow_tf32=False,
    ) as srv:
        pc = ctx.Process(target=_crash_worker_fn, args=(srv.get_worker_config(0), barrier_b))
        ps1 = ctx.Process(
            target=_survivor_worker_fn,
            args=(srv.get_worker_config(1), [8910, 8911, 8912], barrier_b, after_crash_evt, out_qb),
        )
        ps2 = ctx.Process(
            target=_survivor_worker_fn,
            args=(srv.get_worker_config(2), [8920, 8921, 8922], barrier_b, after_crash_evt, out_qb),
        )
        for p in (pc, ps1, ps2):
            p.start()
        srv.close_local_worker_conns()

        pc.join(timeout=30.0)
        assert pc.exitcode == 1
        time.sleep(0.05)  # allow server loop to process EOF on dead pipe
        after_crash_evt.set()

        surv_rows = {wid: rows for wid, rows in (out_qb.get(timeout=60.0) for _ in range(2))}
        for p in (ps1, ps2):
            p.join(timeout=30.0)
            assert p.exitcode == 0

    for wid in (1, 2):
        assert len(surv_rows[wid]) == 3
        for seed, cidx, lp, vp in surv_rows[wid]:
            ref = ref_net.act_single_step(*_make_sample(seed, 24), temperature=0.0)
            assert cidx == ref.chosen_idx
            assert abs(lp - ref.logp) < 1e-5
            assert vp is not None and ref.v_pub is not None and abs(vp - ref.v_pub) < 1e-5


# ---------------------------------------------------------------------------
# Test 9: Atomic update_model_weights Rejection & 0-D Tensor SHM Pack Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", _test_devices())
def test_9_atomic_update_model_weights_rejection_and_0d_pack(device: str) -> None:
    torch.manual_seed(901)
    net_v1 = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()
    torch.manual_seed(902)
    net_v2 = DanKSv4Net(ModelConfig(), deploy_only=True).to("cpu").eval()
    with torch.no_grad():
        net_v2.v_pub_head.out.bias.fill_(5.25)
        net_v2.policy_head.out.weight.mul_(-3.0)

    state, hist, acts = _make_sample(9090, 40)
    v2_sd = net_v2.deploy_state_dict()
    keys = list(v2_sd.keys())
    last_key = keys[-1]

    with SHMInferenceServer(
        {"model_a": net_v1},
        num_workers=1,
        max_shm_n=128,
        device=device,
        max_batch_wait_ms=1.0,
        allow_tf32=False,
    ) as srv:
        with srv.create_client(0) as client:
            base = client.infer("model_a", state, hist, acts, temperature=0.0)

            # 1. Missing key (on v2 weights so partial mutation would visibly alter predictions!)
            bad_missing = {k: v for k, v in v2_sd.items() if k != last_key}
            with pytest.raises(RuntimeError, match="key mismatch"):
                srv.update_model_weights("model_a", bad_missing)
            assert client.infer("model_a", state, hist, acts, temperature=0.0) == base

            # 2. Extra unexpected key
            bad_extra = dict(v2_sd)
            bad_extra["unexpected_extra.weight"] = torch.ones((4,), dtype=torch.float32)
            with pytest.raises(RuntimeError, match="key mismatch"):
                srv.update_model_weights("model_a", bad_extra)
            assert client.infer("model_a", state, hist, acts, temperature=0.0) == base

            # 3. Shape mismatch on final key (after all earlier keys would have been copied if non-atomic!)
            bad_shape = dict(v2_sd)
            bad_shape[last_key] = torch.zeros((999,), dtype=v2_sd[last_key].dtype)
            with pytest.raises(RuntimeError, match="shape mismatch"):
                srv.update_model_weights("model_a", bad_shape)
            assert client.infer("model_a", state, hist, acts, temperature=0.0) == base

            # 4a. Dtype mismatch: float16
            bad_fp16 = dict(v2_sd)
            bad_fp16[last_key] = v2_sd[last_key].to(torch.float16)
            with pytest.raises(RuntimeError, match="dtype mismatch"):
                srv.update_model_weights("model_a", bad_fp16)
            assert client.infer("model_a", state, hist, acts, temperature=0.0) == base

            # 4b. Dtype mismatch: int64
            bad_i64 = dict(v2_sd)
            bad_i64[last_key] = torch.zeros_like(v2_sd[last_key], dtype=torch.int64)
            with pytest.raises(RuntimeError, match="dtype mismatch"):
                srv.update_model_weights("model_a", bad_i64)
            assert client.infer("model_a", state, hist, acts, temperature=0.0) == base

            # Server version & weight_updates remain completely untouched!
            stats_mid = srv.get_stats()
            assert stats_mid["weight_updates"] == 0
            assert stats_mid["weight_versions"][0] == 1

            # 5. Valid v2 reload succeeds cleanly afterward
            ver = srv.update_model_weights("model_a", v2_sd)
            assert ver == 2
            after = client.infer("model_a", state, hist, acts, temperature=0.0)
            ref_v2 = net_v2.act_single_step(state, hist, acts, temperature=0.0)
            assert after.chosen_idx == ref_v2.chosen_idx
            assert after.v_pub is not None and ref_v2.v_pub is not None
            assert abs(after.v_pub - ref_v2.v_pub) < 1e-5
            assert after != base

    # 6. Direct 0-D scalar tensor packing/unpacking & error-preserving existing_shm check
    scalar_sd = {
        "scalar_f32": torch.tensor(3.25, dtype=torch.float32),
        "scalar_i64": torch.tensor(42, dtype=torch.int64),
        "mat": torch.arange(12, dtype=torch.float32).reshape(3, 4),
    }
    shm, specs = _pack_state_dict_to_shm(scalar_sd, None)
    try:
        unpacked = _unpack_state_dict_from_shm(shm.name, specs)
        for k, orig in scalar_sd.items():
            assert unpacked[k].shape == orig.shape
            assert unpacked[k].dtype == orig.dtype
            assert torch.equal(unpacked[k], orig)

        # Unsupported dtype (complex64) during resize MUST NOT corrupt or close existing_shm
        with pytest.raises(TypeError, match="Unsupported tensor dtype"):
            _pack_state_dict_to_shm({"big_c64": torch.zeros((4096,), dtype=torch.complex64)}, shm)
        # existing shm is still intact and readable!
        recheck = _unpack_state_dict_from_shm(shm.name, specs)
        assert torch.equal(recheck["scalar_f32"], scalar_sd["scalar_f32"])
    finally:
        shm.close()
        try:
            shm.unlink()
        except FileNotFoundError:
            pass
