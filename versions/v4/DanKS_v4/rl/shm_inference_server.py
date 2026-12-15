"""Zero-copy SharedMemory ``model_id``-grouped batched GPU/CPU inference server for DanKS v4.

Architecture & Guarantees (Windows ``spawn`` & Linux ``fork``/``spawn`` safe):
  1. **Zero Variable-Length Pickling over Pipes**:
     Each worker ``w in 0 .. num_workers - 1`` owns ONE pre-allocated contiguous
     ``multiprocessing.shared_memory.SharedMemory`` slot laid out with 64-byte alignment:
       - ``state_vec``    : ``float32[STATE_DIM]`` (582)
       - ``history_seq``  : ``float32[HISTORY_LEN, HISTORY_DIM]`` (64 x 38)
       - ``flat_actions`` : ``float32[max_shm_n, ACTION_DIM]`` (``max_shm_n`` x 128)
       - ``resp_int64``   : ``int64[2]`` (``[chosen_idx, status_code]``)
       - ``resp_float32`` : ``float32[2]`` (``[logp, v_pub]``)
     Workers write inputs zero-copy into SHM and transmit ONLY a tiny 36-byte binary
     ``struct`` header via ``Connection.send_bytes`` (bypassing Python ``pickle`` completely).
  2. **Lossless Large-N Overflow Fallback (Zero Truncation, Zero Leaks)**:
     Whenever ``n_actions > max_shm_n``, the worker allocates an exact-size temporary
     ``SharedMemory`` segment (``n_actions * ACTION_DIM * 4`` bytes), copies ``action_mat``
     into it zero-copy, sends its name in the tiny binary header, and cleans up via
     ``close()`` + ``unlink()`` inside ``try/finally`` after the server closes its handle
     and replies.
  3. **Hard Worker-Side ``N == 1`` Short-Circuit**:
     When ``action_mat.shape[0] == 1`` and ``not need_v_pub``, ``SHMInferenceClient.infer``
     immediately returns ``SingleStepAction(chosen_idx=0, logp=0.0, v_pub=None, skipped_nn=True)``
     without touching SHM or Pipe (0 IPC roundtrips).
  4. **Strict ``model_id``-Grouped Micro-Batching**:
     The central server collects ready requests with ``multiprocessing.connection.wait``
     within ``max_batch_wait_ms`` (dispatching immediately once ``batch_trigger`` or all
     connected workers have submitted), groups pending requests strictly by ``model_slot_id``,
     runs ONE ``@torch.inference_mode()`` ragged CSR ``forward_public(..., return_belief=False)``
     + mixed-temperature ``segment_sample`` per active model, writes results directly to each
     worker's SHM response slot, and sends a tiny 13-byte binary ack.
  5. **Live Hot Weight Reload (Zero Pipe Weight Pickling)**:
     ``update_model_weights(model_id, state_dict)`` copies deploy weights into a dedicated
     weight-transfer ``SharedMemory`` buffer and notifies the server over a dedicated control
     pipe so weights update atomically between batches without restarting workers.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import math
import multiprocessing as mp
from multiprocessing.connection import Connection, wait
from multiprocessing.shared_memory import SharedMemory
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

from DanKS_v4.core.schema import (
    ACTION_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    STATE_DIM,
)
from DanKS_v4.model.network import (
    DanKSv4Net,
    ModelConfig,
    SingleStepAction,
    _infer_forbidden_prefixes_from_sd,
    load_deploy_checkpoint,
)
from DanKS_v4.rl.csr_ops import (
    offsets_to_seg_ids,
    segment_argmax,
    segment_gather_chosen,
    segment_log_softmax,
    segment_sample,
)

# ---------------------------------------------------------------------------
# Wire Protocol Constants & Binary Structs (Zero Pickle on Data Path)
# ---------------------------------------------------------------------------

_OP_INFER: int = 1
_OP_HELLO: int = 2
_OP_DISCONNECT: int = 3

_OP_ACK: int = 10
_OP_ERROR: int = 11

_FLAG_NEED_V_PUB: int = 1 << 0
_FLAG_HAS_SEED: int = 1 << 1
_FLAG_OVERFLOW: int = 1 << 2

STATUS_OK: int = 0
STATUS_ERROR: int = 1

# Fixed 36-byte little-endian request header:
#   op(u8), req_id(u64), worker_id(u32), model_slot_id(u32), n_actions(u32),
#   temperature(f32), seed(u64), flags(u8), ov_name_len(u16)
_REQ_HEADER_STRUCT = struct.Struct("<BQIIIfQBH")
# Fixed 13-byte little-endian response ack:
#   op(u8), req_id(u64), status_code(i32)
_RESP_ACK_STRUCT = struct.Struct("<BQi")

_STR_TO_TORCH_DTYPE: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


def _align64(n: int) -> int:
    return (int(n) + 63) & ~63


def _align8(n: int) -> int:
    return (int(n) + 7) & ~7


def _resolve_device_str(device: str | torch.device) -> str:
    if isinstance(device, torch.device):
        return str(device)
    dev = str(device).strip().lower()
    if dev == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(device)


# ---------------------------------------------------------------------------
# Pre-Allocated Worker SHM Slot Layout & Zero-Copy View
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class WorkerSlotLayout:
    """Deterministic 64-byte-aligned byte layout for one worker's fixed SharedMemory slot."""

    max_shm_n: int
    state_offset: int
    history_offset: int
    actions_offset: int
    resp_int64_offset: int
    resp_float32_offset: int
    total_bytes: int

    @classmethod
    def build(cls, max_shm_n: int) -> WorkerSlotLayout:
        cap = int(max_shm_n)
        if cap < 1:
            raise ValueError(f"max_shm_n must be >= 1, got {max_shm_n!r}")
        state_off = 0
        state_bytes = STATE_DIM * 4

        hist_off = _align64(state_off + state_bytes)
        hist_bytes = HISTORY_LEN * HISTORY_DIM * 4

        act_off = _align64(hist_off + hist_bytes)
        act_bytes = cap * ACTION_DIM * 4

        resp_i64_off = _align64(act_off + act_bytes)
        resp_i64_bytes = 2 * 8  # [chosen_idx, status_code]

        resp_f32_off = _align64(resp_i64_off + resp_i64_bytes)
        resp_f32_bytes = 2 * 4  # [logp, v_pub]

        total = _align64(resp_f32_off + resp_f32_bytes)
        return cls(
            max_shm_n=cap,
            state_offset=state_off,
            history_offset=hist_off,
            actions_offset=act_off,
            resp_int64_offset=resp_i64_off,
            resp_float32_offset=resp_f32_off,
            total_bytes=total,
        )


class _WorkerSlotView:
    """Zero-copy NumPy views backed by a single contiguous ``SharedMemory`` segment."""

    def __init__(self, shm: SharedMemory, layout: WorkerSlotLayout) -> None:
        self._shm: SharedMemory | None = shm
        self.layout = layout
        buf = shm.buf
        self.state_vec: np.ndarray | None = np.ndarray(
            (STATE_DIM,),
            dtype=np.float32,
            buffer=buf,
            offset=layout.state_offset,
        )
        self.history_seq: np.ndarray | None = np.ndarray(
            (HISTORY_LEN, HISTORY_DIM),
            dtype=np.float32,
            buffer=buf,
            offset=layout.history_offset,
        )
        self.flat_actions: np.ndarray | None = np.ndarray(
            (layout.max_shm_n, ACTION_DIM),
            dtype=np.float32,
            buffer=buf,
            offset=layout.actions_offset,
        )
        self.resp_int64: np.ndarray | None = np.ndarray(
            (2,),
            dtype=np.int64,
            buffer=buf,
            offset=layout.resp_int64_offset,
        )
        self.resp_float32: np.ndarray | None = np.ndarray(
            (2,),
            dtype=np.float32,
            buffer=buf,
            offset=layout.resp_float32_offset,
        )

    @property
    def name(self) -> str:
        if self._shm is None:
            raise RuntimeError("WorkerSlotView is already closed")
        return self._shm.name

    def close(self, *, unlink: bool = False) -> None:
        # Release all NumPy buffer exports BEFORE closing SharedMemory to prevent BufferError.
        self.state_vec = None
        self.history_seq = None
        self.flat_actions = None
        self.resp_int64 = None
        self.resp_float32 = None
        shm = self._shm
        self._shm = None
        if shm is not None:
            try:
                shm.close()
            finally:
                if unlink:
                    try:
                        shm.unlink()
                    except FileNotFoundError:
                        pass


# ---------------------------------------------------------------------------
# Dedicated SHM Weight-Transfer Serialization (Zero Pipe Weight Pickling)
# ---------------------------------------------------------------------------


def _attach_shm_untracked(name: str) -> SharedMemory:
    """Attach to an existing ``SharedMemory`` segment without POSIX ``resource_tracker`` registration.

    On POSIX Python < 3.13, ``SharedMemory(name=..., create=False)`` registers the attached segment
    with the child's ``resource_tracker``, which otherwise prematurely unlinks ``/dev/shm/<name>``
    when the attaching process exits even while the owner process is still alive.
    """
    if sys.version_info >= (3, 13):
        return SharedMemory(name=name, create=False, track=False)
    shm = SharedMemory(name=name, create=False)
    if os.name != "nt":
        from multiprocessing import resource_tracker

        try:
            resource_tracker.unregister(shm._name, "shared_memory")  # type: ignore[attr-defined]
        except Exception:
            pass
    return shm


def _validate_state_dict_exact(net: DanKSv4Net, sd: Mapping[str, Tensor]) -> None:
    """Atomically pre-validate exact key set, shapes, and dtypes before mutating ``net``."""
    cur_sd = net.state_dict()
    cur_keys = set(cur_sd.keys())
    new_keys = set(sd.keys())
    missing = sorted(cur_keys - new_keys)
    extra = sorted(new_keys - cur_keys)
    if missing or extra:
        raise ValueError(
            f"state_dict key mismatch (missing={missing[:5]}, extra={extra[:5]})"
        )
    for k, cur_t in cur_sd.items():
        new_t = sd[k]
        if new_t.shape != cur_t.shape:
            raise ValueError(
                f"state_dict shape mismatch for {k!r}: "
                f"expected {tuple(cur_t.shape)}, got {tuple(new_t.shape)}"
            )
        if new_t.dtype != cur_t.dtype:
            raise ValueError(
                f"state_dict dtype mismatch for {k!r}: "
                f"expected {cur_t.dtype}, got {new_t.dtype}"
            )


def _extract_deploy_state_dict(
    src: DanKSv4Net | Mapping[str, Tensor],
    *,
    model_config: ModelConfig | None = None,
) -> dict[str, Tensor]:
    if isinstance(src, DanKSv4Net):
        return src.deploy_state_dict()
    forbidden = _infer_forbidden_prefixes_from_sd(src, model_config=model_config)
    deploy_sd: dict[str, Tensor] = {}
    for k, v in src.items():
        ks = str(k)
        if any(ks.startswith(prefix) for prefix in forbidden):
            continue
        if not isinstance(v, Tensor):
            raise TypeError(f"state_dict entry {ks!r} must be a torch.Tensor, got {type(v).__name__}")
        deploy_sd[ks] = v.detach().to(device="cpu").contiguous()
    return deploy_sd


def _pack_state_dict_to_shm(
    state_dict: Mapping[str, Tensor],
    existing_shm: SharedMemory | None,
) -> tuple[SharedMemory, list[tuple[str, tuple[int, ...], str, int, int]]]:
    """Pack a deploy state_dict into a contiguous SharedMemory buffer.

    Returns ``(shm, specs)`` where ``specs`` contains tiny metadata tuples
    ``(key, shape, dtype_name, byte_offset, nbytes)`` — ZERO weight bytes in ``specs``.
    Preserves ``existing_shm`` untouched if allocation or packing of a resized segment fails.
    """
    specs: list[tuple[str, tuple[int, ...], str, int, int]] = []
    cpu_tensors: list[Tensor] = []
    offset = 0
    for key, raw_t in state_dict.items():
        t = raw_t.detach().to(device="cpu").contiguous()
        dtype_name = str(t.dtype).replace("torch.", "")
        if dtype_name not in _STR_TO_TORCH_DTYPE:
            raise TypeError(f"Unsupported tensor dtype {t.dtype} for key {key!r}")
        nbytes = int(t.numel() * t.element_size())
        offset = _align8(offset)
        specs.append((str(key), tuple(int(d) for d in t.shape), dtype_name, offset, nbytes))
        cpu_tensors.append(t)
        offset += nbytes

    total_bytes = max(64, _align64(offset))
    need_new = existing_shm is None or existing_shm.size < total_bytes
    shm = SharedMemory(create=True, size=total_bytes) if need_new else existing_shm
    assert shm is not None

    dst_u8: np.ndarray | None = None
    try:
        dst_u8 = np.ndarray((shm.size,), dtype=np.uint8, buffer=shm.buf)
        for (_, _, _, off, nbytes), t in zip(specs, cpu_tensors):
            if nbytes == 0:
                continue
            # reshape(-1) BEFORE view(torch.uint8) ensures 0-D scalar tensors pack cleanly.
            raw_u8 = t.reshape(-1).view(torch.uint8).numpy()
            np.copyto(dst_u8[off : off + nbytes], raw_u8)
        dst_u8 = None
    except BaseException:
        dst_u8 = None
        if need_new:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        raise

    if need_new and existing_shm is not None:
        try:
            existing_shm.close()
        finally:
            try:
                existing_shm.unlink()
            except FileNotFoundError:
                pass

    return shm, specs


def _unpack_state_dict_from_shm(
    shm_name: str,
    specs: list[tuple[str, tuple[int, ...], str, int, int]],
) -> dict[str, Tensor]:
    """Attach untracked to weight-transfer SHM, copy tensors into owned CPU memory, and close handle."""
    w_shm = _attach_shm_untracked(shm_name)
    try:
        out: dict[str, Tensor] = {}
        for key, shape, dtype_name, off, nbytes in specs:
            torch_dtype = _STR_TO_TORCH_DTYPE[dtype_name]
            if nbytes == 0:
                out[key] = torch.empty(shape, dtype=torch_dtype)
                continue
            raw_copy = np.frombuffer(w_shm.buf, dtype=np.uint8, count=nbytes, offset=off).copy()
            out[key] = torch.from_numpy(raw_copy).view(torch_dtype).reshape(shape)
        return out
    finally:
        w_shm.close()


# ---------------------------------------------------------------------------
# Server-Side Mixed-Temperature Batched Sampling
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PendingInferReq:
    req_id: int
    worker_id: int
    model_slot_id: int
    n_actions: int
    temperature: float
    seed: int
    has_seed: bool
    need_v_pub: bool
    overflow_shm_name: str


def _sample_group_mixed_temperatures(
    flat_logits: Tensor,
    offsets: Tensor,
    reqs: list[_PendingInferReq],
    *,
    server_rng: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """Exact ragged CSR sampling supporting per-request mixed temperatures and optional seeds.

    Matches ``segment_sample`` identically for every segment:
      - ``temperature <= 0.0`` -> argmax on unscaled logits, ``logp`` under unscaled log_softmax.
      - ``temperature > 0.0``  -> Gumbel-Max categorical sample on ``logits / temperature``,
        ``logp`` under scaled log_softmax.
      - Singleton segment (``N == 1``) -> exact ``local_idx == 0``, ``logp == 0.0``.
    """
    b = len(reqs)
    if b == 0:
        return offsets.new_empty((0,), dtype=torch.int64), flat_logits[:0]

    any_seeded = any(r.has_seed for r in reqs)
    first_temp = reqs[0].temperature
    all_same_temp = all(
        (r.temperature <= 0.0 and first_temp <= 0.0) or (r.temperature == first_temp)
        for r in reqs
    )

    if not any_seeded and all_same_temp:
        return segment_sample(
            flat_logits,
            offsets,
            temperature=0.0 if first_temp <= 0.0 else first_temp,
            generator=server_rng,
        )

    device = flat_logits.device
    total_n = int(flat_logits.shape[0])
    work_logits = flat_logits.float()
    seg_ids, lengths = offsets_to_seg_ids(offsets, total_n=total_n)

    temps_cpu = torch.tensor([r.temperature for r in reqs], dtype=torch.float32)
    temps_t = temps_cpu.to(device=device)
    is_greedy = temps_t <= 0.0
    safe_temps = torch.where(is_greedy, torch.ones_like(temps_t), temps_t)
    scaled_logits = work_logits / safe_temps[seg_ids]
    log_probs = segment_log_softmax(scaled_logits, offsets)

    greedy_idx = segment_argmax(work_logits, offsets)
    if bool((~is_greedy).any().item()):
        exp_noise = torch.empty((total_n,), device=device, dtype=torch.float32).exponential_(
            1.0, generator=server_rng
        )
        exp_noise.clamp_(min=torch.finfo(torch.float32).tiny)
        gumbel = -torch.log(exp_noise)
        sample_idx = segment_argmax(log_probs + gumbel, offsets)
        local_idx = torch.where(is_greedy, greedy_idx, sample_idx)
    else:
        local_idx = greedy_idx

    # Exact per-request deterministic sampling when an explicit seed was requested.
    if any_seeded:
        off_list = offsets.tolist()
        for i, req in enumerate(reqs):
            if req.has_seed and req.temperature > 0.0 and req.n_actions > 1:
                s0 = int(off_list[i])
                s1 = int(off_list[i + 1])
                seg_off = torch.tensor([0, s1 - s0], dtype=torch.int64, device=device)
                gen = torch.Generator(device=device)
                gen.manual_seed(int(req.seed))
                seg_idx, _ = segment_sample(
                    work_logits[s0:s1],
                    seg_off,
                    temperature=req.temperature,
                    generator=gen,
                )
                local_idx[i] = seg_idx[0]

    logp = segment_gather_chosen(log_probs, offsets, local_idx, check_bounds=False)
    singleton = lengths == 1
    local_idx = torch.where(singleton, torch.zeros_like(local_idx), local_idx)
    logp = torch.where(singleton & torch.isfinite(logp), torch.zeros_like(logp), logp)
    return local_idx, logp


# ---------------------------------------------------------------------------
# Central Inference Server Worker Process Loop (Top-Level Picklable for spawn)
# ---------------------------------------------------------------------------


def _read_request_bytes(raw: bytes) -> tuple[int, _PendingInferReq | int]:
    """Decode one binary header packet from a worker pipe."""
    if len(raw) < _REQ_HEADER_STRUCT.size:
        raise ValueError(f"Truncated worker request header: {len(raw)} bytes")
    (
        op,
        req_id,
        worker_id,
        model_slot_id,
        n_actions,
        temperature,
        seed,
        flags,
        ov_len,
    ) = _REQ_HEADER_STRUCT.unpack_from(raw, 0)
    if op == _OP_HELLO or op == _OP_DISCONNECT:
        return int(op), int(worker_id)
    if op != _OP_INFER:
        raise ValueError(f"Unknown worker op code: {op}")
    ov_name = ""
    if ov_len > 0:
        end = _REQ_HEADER_STRUCT.size + ov_len
        if len(raw) < end:
            raise ValueError("Truncated overflow SHM name in request header")
        ov_name = raw[_REQ_HEADER_STRUCT.size : end].decode("utf-8")
    req = _PendingInferReq(
        req_id=int(req_id),
        worker_id=int(worker_id),
        model_slot_id=int(model_slot_id),
        n_actions=int(n_actions),
        temperature=float(temperature),
        seed=int(seed),
        has_seed=bool(flags & _FLAG_HAS_SEED),
        need_v_pub=bool(flags & _FLAG_NEED_V_PUB),
        overflow_shm_name=ov_name,
    )
    return _OP_INFER, req


def _send_worker_error(
    conn: Connection,
    slot: _WorkerSlotView | None,
    req_id: int,
    msg: str,
) -> None:
    if slot is not None and slot.resp_int64 is not None and slot.resp_float32 is not None:
        slot.resp_int64[0] = -1
        slot.resp_int64[1] = STATUS_ERROR
        slot.resp_float32[0] = 0.0
        slot.resp_float32[1] = 0.0
    err_bytes = msg.encode("utf-8", errors="replace")[:1024]
    pkt = _RESP_ACK_STRUCT.pack(_OP_ERROR, int(req_id), STATUS_ERROR) + err_bytes
    try:
        conn.send_bytes(pkt)
    except OSError:
        pass


def _server_process_main(
    ctrl_conn: Connection,
    worker_conns: list[Connection],
    slot_shm_names: list[str],
    max_shm_n: int,
    device_str: str,
    max_batch_wait_ms: float,
    batch_trigger: int,
    allow_tf32: bool,
    seed: int,
) -> None:
    """Dedicated server process loop: zero-copy SHM reads + model_id-grouped CSR inference."""
    device = torch.device(device_str)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
        torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    else:
        # Keep CPU server responsive without thrashing worker processes.
        pass

    layout = WorkerSlotLayout.build(max_shm_n)
    num_workers = len(worker_conns)
    slots: list[_WorkerSlotView] = []
    models: dict[int, DanKSv4Net] = {}
    weight_versions: dict[int, int] = {}

    sample_rng = torch.Generator(device="cpu")
    sample_rng.manual_seed(int(seed))

    use_pin = device.type == "cuda"
    # Reusable pinned host staging buffers to avoid per-batch page-locked allocations on CUDA.
    state_stage = torch.empty((max(1, num_workers), STATE_DIM), dtype=torch.float32, pin_memory=use_pin)
    hist_stage = torch.empty(
        (max(1, num_workers), HISTORY_LEN, HISTORY_DIM), dtype=torch.float32, pin_memory=use_pin
    )
    offsets_stage = torch.empty((max(1, num_workers) + 1,), dtype=torch.int64, pin_memory=use_pin)
    action_stage_cap = max(max_shm_n * min(num_workers, 4), 1024)
    action_stage = torch.empty((action_stage_cap, ACTION_DIM), dtype=torch.float32, pin_memory=use_pin)

    # Telemetry counters
    total_requests = 0
    total_batches = 0
    total_model_dispatches = 0
    total_actions_scored = 0
    overflow_requests = 0
    peak_overflow_n = 0
    max_batch_size = 0
    weight_updates = 0
    per_model_requests: dict[int, int] = defaultdict(int)
    server_forward_time_s = 0.0
    server_batch_prep_time_s = 0.0

    # Connection bookkeeping
    conn_to_wid: dict[Connection, int] = {conn: w for w, conn in enumerate(worker_conns)}
    open_worker_conns: dict[int, Connection] = {w: conn for w, conn in enumerate(worker_conns)}
    # Tracks workers that are currently connected/active for micro-batch completion shortcut.
    connected_workers: set[int] = set()

    def _ensure_action_stage(needed_n: int) -> Tensor:
        nonlocal action_stage, action_stage_cap
        if needed_n > action_stage_cap:
            new_cap = max(needed_n, action_stage_cap * 2)
            action_stage = torch.empty((new_cap, ACTION_DIM), dtype=torch.float32, pin_memory=use_pin)
            action_stage_cap = new_cap
        return action_stage

    def _drain_one_worker(
        conn: Connection,
        pending: list[_PendingInferReq],
        pending_wids: set[int],
    ) -> None:
        wid = conn_to_wid[conn]
        try:
            raw = conn.recv_bytes()
        except (EOFError, OSError):
            open_worker_conns.pop(wid, None)
            connected_workers.discard(wid)
            try:
                conn.close()
            except OSError:
                pass
            return

        try:
            op, payload = _read_request_bytes(raw)
        except Exception as exc:
            _send_worker_error(conn, slots[wid] if wid < len(slots) else None, 0, f"Malformed header: {exc}")
            return

        if op == _OP_HELLO:
            connected_workers.add(wid)
            # Drain immediately if an OP_INFER was pipelined right behind OP_HELLO.
            if conn.poll(0.0):
                _drain_one_worker(conn, pending, pending_wids)
            return
        if op == _OP_DISCONNECT:
            connected_workers.discard(wid)
            return

        assert isinstance(payload, _PendingInferReq)
        connected_workers.add(wid)
        pending.append(payload)
        pending_wids.add(wid)

    @torch.inference_mode()
    def _dispatch_pending(pending: list[_PendingInferReq]) -> None:
        nonlocal total_requests, total_batches, total_model_dispatches, total_actions_scored
        nonlocal overflow_requests, peak_overflow_n, max_batch_size
        nonlocal server_forward_time_s, server_batch_prep_time_s

        if not pending:
            return
        total_batches += 1

        # Group strictly by model_slot_id
        groups: dict[int, list[_PendingInferReq]] = defaultdict(list)
        for req in pending:
            groups[req.model_slot_id].append(req)

        for slot_id, reqs in groups.items():
            model = models.get(slot_id)
            if model is None:
                for req in reqs:
                    wconn = open_worker_conns.get(req.worker_id)
                    if wconn is not None:
                        _send_worker_error(
                            wconn,
                            slots[req.worker_id],
                            req.req_id,
                            f"Unknown model_slot_id={slot_id}",
                        )
                continue

            t_prep0 = time.perf_counter()
            b_raw = len(reqs)
            if b_raw > state_stage.shape[0]:
                # Defensive guard (normally b <= num_workers)
                s_buf = torch.empty((b_raw, STATE_DIM), dtype=torch.float32, pin_memory=use_pin)
                h_buf = torch.empty((b_raw, HISTORY_LEN, HISTORY_DIM), dtype=torch.float32, pin_memory=use_pin)
            else:
                s_buf = state_stage[:b_raw]
                h_buf = hist_stage[:b_raw]

            max_total_n = 0
            valid_reqs: list[_PendingInferReq] = []
            for req in reqs:
                if req.n_actions < 1 or (not req.overflow_shm_name and req.n_actions > max_shm_n):
                    wconn = open_worker_conns.get(req.worker_id)
                    if wconn is not None:
                        _send_worker_error(
                            wconn,
                            slots[req.worker_id],
                            req.req_id,
                            f"Invalid n_actions={req.n_actions} (max_shm_n={max_shm_n}, overflow={bool(req.overflow_shm_name)})",
                        )
                    continue
                valid_reqs.append(req)
                max_total_n += req.n_actions

            if not valid_reqs:
                continue

            s_np = s_buf.numpy()
            h_np = h_buf.numpy()
            a_stage = _ensure_action_stage(max_total_n)
            a_buf = a_stage[:max_total_n]
            a_np = a_buf.numpy()

            # Zero-copy read per request with strict isolation: a missing/corrupted overflow SHM
            # on one worker fails ONLY that worker without poisoning healthy sibling peers.
            healthy_reqs: list[_PendingInferReq] = []
            offsets_list = [0]
            write_row = 0
            write_act_off = 0
            for req in valid_reqs:
                slot = slots[req.worker_id]
                assert slot.state_vec is not None
                assert slot.history_seq is not None
                assert slot.flat_actions is not None
                try:
                    if req.overflow_shm_name:
                        ov_shm = _attach_shm_untracked(req.overflow_shm_name)
                        try:
                            ov_bytes = req.n_actions * ACTION_DIM * 4
                            if ov_shm.size < ov_bytes:
                                raise ValueError(
                                    f"Overflow SHM too small: {ov_shm.size} < {ov_bytes} bytes"
                                )
                            ov_view: np.ndarray | None = np.ndarray(
                                (req.n_actions, ACTION_DIM),
                                dtype=np.float32,
                                buffer=ov_shm.buf,
                            )
                            try:
                                np.copyto(a_np[write_act_off : write_act_off + req.n_actions], ov_view)
                            finally:
                                ov_view = None
                        finally:
                            ov_shm.close()
                        overflow_requests += 1
                        if req.n_actions > peak_overflow_n:
                            peak_overflow_n = req.n_actions
                    else:
                        np.copyto(
                            a_np[write_act_off : write_act_off + req.n_actions],
                            slot.flat_actions[: req.n_actions],
                        )
                    np.copyto(s_np[write_row], slot.state_vec)
                    np.copyto(h_np[write_row], slot.history_seq)
                except Exception as exc:
                    wconn = open_worker_conns.get(req.worker_id)
                    if wconn is not None:
                        _send_worker_error(wconn, slot, req.req_id, f"SHM read error: {exc}")
                    continue

                healthy_reqs.append(req)
                write_row += 1
                write_act_off += req.n_actions
                offsets_list.append(write_act_off)

            if not healthy_reqs:
                continue

            valid_reqs = healthy_reqs
            b = len(valid_reqs)
            total_n = write_act_off
            s_buf = s_buf[:b]
            h_buf = h_buf[:b]
            a_buf = a_buf[:total_n]

            if b + 1 <= offsets_stage.shape[0]:
                offsets_cpu = offsets_stage[: b + 1]
                offsets_cpu.copy_(torch.tensor(offsets_list, dtype=torch.int64))
            else:
                offsets_cpu = torch.tensor(offsets_list, dtype=torch.int64)
            if device.type == "cuda":
                offsets_t = offsets_cpu.to(device=device, non_blocking=True)
                s_t = s_buf.to(device=device, non_blocking=True)
                h_t = h_buf.to(device=device, non_blocking=True)
                a_t = a_buf.to(device=device, non_blocking=True)
            else:
                offsets_t = offsets_cpu
                s_t = s_buf
                h_t = h_buf
                a_t = a_buf
            t_prep1 = time.perf_counter()
            server_batch_prep_time_s += t_prep1 - t_prep0

            try:
                t_fwd0 = time.perf_counter()
                all_singletons = all(r.n_actions == 1 for r in valid_reqs)
                if all_singletons:
                    v_pub_t = model.forward_v_pub(s_t, h_t)
                    chosen_np = np.zeros((b,), dtype=np.int64)
                    logp_np = np.zeros((b,), dtype=np.float32)
                    vpub_np = v_pub_t.detach().to(device="cpu", dtype=torch.float32).numpy()
                else:
                    out = model.forward_public(s_t, h_t, a_t, offsets_t, return_belief=False)
                    # Sampling on CPU avoids ~15 tiny CUDA kernel launches per batch (saves ~1.5 ms/batch
                    # on Windows WDDM while guaranteeing device-independent deterministic sampling).
                    flat_logits_cpu = out.flat_logits.detach().to(device="cpu", dtype=torch.float32)
                    vpub_np = out.v_pub.detach().to(device="cpu", dtype=torch.float32).numpy()
                    local_idx_t, logp_t = _sample_group_mixed_temperatures(
                        flat_logits_cpu,
                        offsets_cpu,
                        valid_reqs,
                        server_rng=sample_rng,
                    )
                    chosen_np = local_idx_t.numpy()
                    logp_np = logp_t.numpy()
                t_fwd1 = time.perf_counter()
                server_forward_time_s += t_fwd1 - t_fwd0
            except Exception as exc:
                err_txt = f"Model forward error (slot={slot_id}): {exc}"
                for req in valid_reqs:
                    wconn = open_worker_conns.get(req.worker_id)
                    if wconn is not None:
                        _send_worker_error(wconn, slots[req.worker_id], req.req_id, err_txt)
                continue

            # Write results zero-copy to worker SHM response slots & send tiny 13-byte binary acks
            for i, req in enumerate(valid_reqs):
                slot = slots[req.worker_id]
                assert slot.resp_int64 is not None and slot.resp_float32 is not None
                slot.resp_int64[0] = int(chosen_np[i])
                slot.resp_int64[1] = STATUS_OK
                slot.resp_float32[0] = float(logp_np[i])
                slot.resp_float32[1] = float(vpub_np[i])
                wconn = open_worker_conns.get(req.worker_id)
                if wconn is not None:
                    try:
                        wconn.send_bytes(_RESP_ACK_STRUCT.pack(_OP_ACK, req.req_id, STATUS_OK))
                    except OSError:
                        dead_conn = open_worker_conns.pop(req.worker_id, None)
                        connected_workers.discard(req.worker_id)
                        if dead_conn is not None:
                            try:
                                dead_conn.close()
                            except OSError:
                                pass

            total_requests += b
            total_model_dispatches += 1
            total_actions_scored += total_n
            per_model_requests[slot_id] += b
            if b > max_batch_size:
                max_batch_size = b

    def _handle_control(msg: tuple[Any, ...]) -> bool:
        """Process one control pipe command. Returns False to initiate clean shutdown."""
        nonlocal weight_updates, total_requests, total_batches, total_model_dispatches
        nonlocal total_actions_scored, overflow_requests, peak_overflow_n, max_batch_size
        nonlocal server_forward_time_s, server_batch_prep_time_s
        cmd = msg[0]
        if cmd == "REGISTER_MODEL_SHM":
            _, slot_id, cfg_dict, shm_name, specs = msg
            try:
                cfg = ModelConfig.from_dict(cfg_dict)
                sd = _unpack_state_dict_from_shm(shm_name, specs)
                net = DanKSv4Net(cfg, deploy_only=True).to(device)
                _validate_state_dict_exact(net, sd)
                net.load_state_dict(sd, strict=True)
                net.eval()
                models[int(slot_id)] = net
                weight_versions[int(slot_id)] = 1
                ctrl_conn.send(("OK", {"slot_id": int(slot_id), "version": 1}))
            except Exception as exc:
                ctrl_conn.send(("ERR", f"REGISTER_MODEL_SHM failed: {exc}"))
            return True

        if cmd == "REGISTER_MODEL_CKPT":
            _, slot_id, ckpt_path = msg
            try:
                net, _ = load_deploy_checkpoint(ckpt_path, map_location=device)
                net.eval()
                models[int(slot_id)] = net
                weight_versions[int(slot_id)] = 1
                ctrl_conn.send(("OK", {"slot_id": int(slot_id), "version": 1}))
            except Exception as exc:
                ctrl_conn.send(("ERR", f"REGISTER_MODEL_CKPT failed: {exc}"))
            return True

        if cmd == "UPDATE_WEIGHTS_SHM":
            _, slot_id, shm_name, specs = msg
            try:
                sid = int(slot_id)
                net = models.get(sid)
                if net is None:
                    raise KeyError(f"Unknown model_slot_id={sid}")
                sd = _unpack_state_dict_from_shm(shm_name, specs)
                # Atomic pre-validation: reject missing/extra keys, bad shapes, or bad dtypes
                # BEFORE touching a single live weight tensor in `net`.
                _validate_state_dict_exact(net, sd)
                net.load_state_dict(sd, strict=True)
                net.eval()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                weight_updates += 1
                ver = weight_versions.get(sid, 0) + 1
                weight_versions[sid] = ver
                ctrl_conn.send(("OK", {"slot_id": sid, "version": ver}))
            except Exception as exc:
                ctrl_conn.send(("ERR", f"UPDATE_WEIGHTS_SHM failed: {exc}"))
            return True

        if cmd == "GET_STATS":
            mean_bs = (
                float(total_requests) / float(total_model_dispatches)
                if total_model_dispatches > 0
                else 0.0
            )
            mean_overall_bs = (
                float(total_requests) / float(total_batches)
                if total_batches > 0
                else 0.0
            )
            stats = {
                "device": str(device),
                "total_requests": int(total_requests),
                "total_batches": int(total_batches),
                "total_model_dispatches": int(total_model_dispatches),
                "total_actions_scored": int(total_actions_scored),
                "overflow_requests": int(overflow_requests),
                "peak_overflow_n": int(peak_overflow_n),
                "mean_batch_size": mean_bs,
                "mean_overall_batch_size": mean_overall_bs,
                "max_batch_size": int(max_batch_size),
                "weight_updates": int(weight_updates),
                "weight_versions": dict(weight_versions),
                "per_model_requests": {int(k): int(v) for k, v in per_model_requests.items()},
                "connected_workers": len(connected_workers),
                "server_forward_time_s": float(server_forward_time_s),
                "server_batch_prep_time_s": float(server_batch_prep_time_s),
            }
            ctrl_conn.send(("OK", stats))
            return True

        if cmd == "RESET_STATS":
            total_requests = 0
            total_batches = 0
            total_model_dispatches = 0
            total_actions_scored = 0
            overflow_requests = 0
            peak_overflow_n = 0
            max_batch_size = 0
            per_model_requests.clear()
            server_forward_time_s = 0.0
            server_batch_prep_time_s = 0.0
            ctrl_conn.send(("OK", {}))
            return True

        if cmd == "SHUTDOWN":
            ctrl_conn.send(("OK", {}))
            return False

        ctrl_conn.send(("ERR", f"Unknown control command: {cmd!r}"))
        return True

    try:
        # Attach untracked zero-copy to all pre-allocated worker SHM slots
        for shm_name in slot_shm_names:
            shm = _attach_shm_untracked(shm_name)
            slots.append(_WorkerSlotView(shm, layout))

        ctrl_conn.send(("READY", {"device": str(device)}))

        wait_sec = max(0.0, float(max_batch_wait_ms) / 1000.0)
        running = True
        while running:
            watch_list: list[Connection] = [ctrl_conn, *open_worker_conns.values()]
            ready = wait(watch_list, timeout=0.05)
            if not ready:
                continue

            ctrl_ready = False
            pending: list[_PendingInferReq] = []
            pending_wids: set[int] = set()

            for conn in ready:
                if conn is ctrl_conn:
                    ctrl_ready = True
                else:
                    _drain_one_worker(conn, pending, pending_wids)

            # Micro-batch window: collect additional ready worker requests until either
            # batch_trigger is reached, all currently connected workers have submitted,
            # or max_batch_wait_ms elapses.
            if pending and wait_sec > 0.0 and len(pending) < batch_trigger:
                deadline = time.perf_counter() + wait_sec
                while len(pending) < batch_trigger:
                    # Only wait for connected workers that haven't submitted in this batch yet.
                    waiting_conns = [
                        open_worker_conns[w]
                        for w in connected_workers
                        if w not in pending_wids and w in open_worker_conns
                    ]
                    if not waiting_conns:
                        break
                    rem = deadline - time.perf_counter()
                    if rem <= 0.0:
                        break
                    more = wait(waiting_conns, timeout=rem)
                    if not more:
                        break
                    for conn in more:
                        _drain_one_worker(conn, pending, pending_wids)

            if pending:
                _dispatch_pending(pending)

            if ctrl_ready:
                try:
                    msg = ctrl_conn.recv()
                except (EOFError, OSError):
                    running = False
                else:
                    running = _handle_control(msg)
                    # Drain any back-to-back control commands
                    while running and ctrl_conn.poll(0.0):
                        try:
                            msg = ctrl_conn.recv()
                        except (EOFError, OSError):
                            running = False
                            break
                        running = _handle_control(msg)
    finally:
        for slot in slots:
            slot.close(unlink=False)
        for conn in list(open_worker_conns.values()):
            try:
                conn.close()
            except OSError:
                pass
        try:
            ctrl_conn.close()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Picklable Worker Config & Worker-Side Zero-Copy Client
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SHMWorkerConfig:
    """Picklable worker connection spec safe to pass across Windows ``spawn``."""

    worker_id: int
    shm_name: str
    conn: Connection
    model_name_to_slot: dict[str, int]
    max_shm_n: int


class SHMInferenceClient:
    """Worker-side zero-copy SHM inference client with hard ``N == 1`` short-circuit & overflow fallback."""

    def __init__(
        self,
        worker_id: int,
        shm_name: str,
        conn: Connection,
        model_name_to_slot: Mapping[str, int],
        max_shm_n: int,
        *,
        send_hello: bool = True,
    ) -> None:
        self.worker_id = int(worker_id)
        self.max_shm_n = int(max_shm_n)
        self._conn: Connection | None = conn
        self._model_name_to_slot: dict[str, int] = {str(k): int(v) for k, v in model_name_to_slot.items()}
        self._layout = WorkerSlotLayout.build(self.max_shm_n)
        shm = _attach_shm_untracked(shm_name)
        self._slot: _WorkerSlotView | None = _WorkerSlotView(shm, self._layout)
        self._req_counter: int = 0
        self.short_circuit_count: int = 0
        self.ipc_request_count: int = 0
        self.overflow_count: int = 0
        self.last_overflow_shm_name: str | None = None
        self._closed: bool = False

        if send_hello and self._conn is not None:
            try:
                hello_pkt = _REQ_HEADER_STRUCT.pack(
                    _OP_HELLO, 0, self.worker_id, 0, 0, 0.0, 0, 0, 0
                )
                self._conn.send_bytes(hello_pkt)
            except BaseException:
                if self._slot is not None:
                    self._slot.close(unlink=False)
                    self._slot = None
                self._closed = True
                raise

    @classmethod
    def from_config(cls, config: SHMWorkerConfig, *, send_hello: bool = True) -> SHMInferenceClient:
        return cls(
            worker_id=config.worker_id,
            shm_name=config.shm_name,
            conn=config.conn,
            model_name_to_slot=config.model_name_to_slot,
            max_shm_n=config.max_shm_n,
            send_hello=send_hello,
        )

    def __enter__(self) -> SHMInferenceClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _resolve_model_slot(self, model_id: str | int) -> int:
        if isinstance(model_id, (int, np.integer)) and not isinstance(model_id, bool):
            return int(model_id)
        key = str(model_id)
        if key not in self._model_name_to_slot:
            raise KeyError(
                f"Unknown model_id {model_id!r}; known models: {sorted(self._model_name_to_slot.keys())}"
            )
        return self._model_name_to_slot[key]

    @staticmethod
    def _as_float32_ndarray(arr: np.ndarray | Tensor) -> np.ndarray:
        if isinstance(arr, Tensor):
            arr = arr.detach().to(device="cpu").numpy()
        return np.asarray(arr, dtype=np.float32)

    def infer(
        self,
        model_id: str | int,
        state_vec: np.ndarray | Tensor,
        history_seq: np.ndarray | Tensor,
        action_mat: np.ndarray | Tensor,
        *,
        temperature: float = 0.0,
        need_v_pub: bool = False,
        seed: int | None = None,
    ) -> SingleStepAction:
        """Run one decision step via zero-copy SHM (or local ``N == 1`` short-circuit).

        Returns :class:`SingleStepAction` ``(chosen_idx, logp, v_pub, skipped_nn)``.
        """
        if self._closed or self._slot is None or self._conn is None:
            raise RuntimeError("SHMInferenceClient is closed")

        temp_f = float(temperature)
        if not math.isfinite(temp_f):
            raise ValueError(f"temperature must be finite, got {temperature!r}")

        act_np = self._as_float32_ndarray(action_mat)
        if act_np.ndim != 2 or int(act_np.shape[1]) != ACTION_DIM:
            raise ValueError(f"action_mat must have shape [N, {ACTION_DIM}], got {act_np.shape}")
        n_actions = int(act_np.shape[0])
        if n_actions < 1:
            raise ValueError("action_mat must contain at least 1 legal action")

        # Strict worker-side N == 1 short-circuit: ZERO SHM writes, ZERO Pipe roundtrips!
        if n_actions == 1 and not need_v_pub:
            self.short_circuit_count += 1
            return SingleStepAction(chosen_idx=0, logp=0.0, v_pub=None, skipped_nn=True)

        state_np = self._as_float32_ndarray(state_vec)
        if state_np.ndim == 2 and state_np.shape[0] == 1:
            state_np = state_np[0]
        if state_np.shape != (STATE_DIM,):
            raise ValueError(f"state_vec must have shape ({STATE_DIM},), got {state_np.shape}")

        hist_np = self._as_float32_ndarray(history_seq)
        if hist_np.ndim == 3 and hist_np.shape[0] == 1:
            hist_np = hist_np[0]
        if hist_np.shape != (HISTORY_LEN, HISTORY_DIM):
            raise ValueError(
                f"history_seq must have shape ({HISTORY_LEN}, {HISTORY_DIM}), got {hist_np.shape}"
            )

        model_slot_id = self._resolve_model_slot(model_id)

        self._req_counter += 1
        req_id = self._req_counter
        flags = 0
        if need_v_pub:
            flags |= _FLAG_NEED_V_PUB
        seed_u64 = 0
        if seed is not None:
            flags |= _FLAG_HAS_SEED
            seed_u64 = int(seed) & 0xFFFFFFFFFFFFFFFF

        slot = self._slot
        assert slot.state_vec is not None
        assert slot.history_seq is not None
        assert slot.flat_actions is not None
        assert slot.resp_int64 is not None
        assert slot.resp_float32 is not None

        # Zero-copy writes into worker's fixed SHM slot
        np.copyto(slot.state_vec, state_np)
        np.copyto(slot.history_seq, hist_np)

        ov_shm: SharedMemory | None = None
        ov_view: np.ndarray | None = None
        ov_name_bytes = b""
        try:
            if n_actions > self.max_shm_n:
                # Lossless large-N overflow fallback: exact-size temporary SHM segment
                flags |= _FLAG_OVERFLOW
                ov_bytes = n_actions * ACTION_DIM * 4
                ov_shm = SharedMemory(create=True, size=ov_bytes)
                self.overflow_count += 1
                self.last_overflow_shm_name = ov_shm.name
                ov_name_bytes = ov_shm.name.encode("utf-8")
                ov_view = np.ndarray((n_actions, ACTION_DIM), dtype=np.float32, buffer=ov_shm.buf)
                np.copyto(ov_view, act_np)
                ov_view = None
            else:
                np.copyto(slot.flat_actions[:n_actions], act_np)

            header = _REQ_HEADER_STRUCT.pack(
                _OP_INFER,
                req_id,
                self.worker_id,
                model_slot_id,
                n_actions,
                temp_f,
                seed_u64,
                flags,
                len(ov_name_bytes),
            )
            pkt = header if not ov_name_bytes else (header + ov_name_bytes)
            self._conn.send_bytes(pkt)
            self.ipc_request_count += 1

            try:
                ack_raw = self._conn.recv_bytes()
            except (EOFError, OSError) as exc:
                raise RuntimeError(
                    f"SHMInferenceServer disconnected while awaiting req_id={req_id} "
                    f"(worker_id={self.worker_id})"
                ) from exc

            if len(ack_raw) < _RESP_ACK_STRUCT.size:
                raise RuntimeError(f"Truncated ack from server: {len(ack_raw)} bytes")
            op, ack_req_id, status_code = _RESP_ACK_STRUCT.unpack_from(ack_raw, 0)
            if ack_req_id != req_id:
                raise RuntimeError(f"Protocol desync: expected req_id={req_id}, got {ack_req_id}")
            if op != _OP_ACK or status_code != STATUS_OK:
                err_msg = ack_raw[_RESP_ACK_STRUCT.size :].decode("utf-8", errors="replace")
                raise RuntimeError(f"SHMInferenceServer error (status={status_code}): {err_msg}")

            chosen_idx = int(slot.resp_int64[0])
            resp_status = int(slot.resp_int64[1])
            if resp_status != STATUS_OK:
                raise RuntimeError(f"SHM response block reported error status={resp_status}")
            logp = float(slot.resp_float32[0])
            v_pub = float(slot.resp_float32[1])
            return SingleStepAction(
                chosen_idx=chosen_idx,
                logp=logp,
                v_pub=v_pub,
                skipped_nn=False,
            )
        finally:
            ov_view = None
            if ov_shm is not None:
                try:
                    ov_shm.close()
                finally:
                    try:
                        ov_shm.unlink()
                    except FileNotFoundError:
                        pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        conn = self._conn
        self._conn = None
        if conn is not None:
            try:
                disc_pkt = _REQ_HEADER_STRUCT.pack(
                    _OP_DISCONNECT, 0, self.worker_id, 0, 0, 0.0, 0, 0, 0
                )
                conn.send_bytes(disc_pkt)
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass
        slot = self._slot
        self._slot = None
        if slot is not None:
            slot.close(unlink=False)


# ---------------------------------------------------------------------------
# Parent-Side Server Controller & Context Manager
# ---------------------------------------------------------------------------


class SHMInferenceServer:
    """Lifecycle controller for the zero-copy ``SharedMemory`` batched inference server.

    Usage (multi-process callers MUST call ``srv.close_local_worker_conns()`` right after
    spawning worker processes so the parent does not retain duplicate pipe handles that block
    OS EOF detection if a worker crashes)::

        with SHMInferenceServer({"v4_current": net}, num_workers=8, device="cuda") as srv:
            procs = [ctx.Process(target=worker_fn, args=(srv.get_worker_config(w),)) for w in range(8)]
            for p in procs:
                p.start()
            srv.close_local_worker_conns()  # REQUIRED for multi-process callers
            ...
            srv.update_model_weights("v4_current", updated_net.deploy_state_dict())
    """

    def __init__(
        self,
        models: Mapping[str, DanKSv4Net | tuple[ModelConfig, Mapping[str, Tensor]] | str | Path],
        *,
        num_workers: int = 8,
        max_shm_n: int = 1024,
        device: str | torch.device = "auto",
        max_batch_wait_ms: float = 1.5,
        batch_trigger: int | None = None,
        allow_tf32: bool = False,
        seed: int = 2026,
        mp_start_method: str = "spawn",
    ) -> None:
        if not models:
            raise ValueError("models mapping must contain at least one model")
        if int(num_workers) < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers!r}")
        if int(max_shm_n) < 1:
            raise ValueError(f"max_shm_n must be >= 1, got {max_shm_n!r}")
        if float(max_batch_wait_ms) < 0.0:
            raise ValueError(f"max_batch_wait_ms must be >= 0, got {max_batch_wait_ms!r}")

        self._initial_models: dict[str, DanKSv4Net | tuple[ModelConfig, Mapping[str, Tensor]] | str | Path] = dict(
            models
        )
        self.num_workers = int(num_workers)
        self.max_shm_n = int(max_shm_n)
        self.device_str = _resolve_device_str(device)
        self.max_batch_wait_ms = float(max_batch_wait_ms)
        self.batch_trigger = int(batch_trigger) if batch_trigger is not None else self.num_workers
        if self.batch_trigger < 1:
            raise ValueError(f"batch_trigger must be >= 1, got {self.batch_trigger!r}")
        self.allow_tf32 = bool(allow_tf32)
        self.seed = int(seed)
        self.mp_start_method = str(mp_start_method)

        self.layout = WorkerSlotLayout.build(self.max_shm_n)
        self.model_name_to_slot: dict[str, int] = {
            str(name): idx for idx, name in enumerate(self._initial_models.keys())
        }
        self.slot_to_model_name: dict[int, str] = {
            idx: name for name, idx in self.model_name_to_slot.items()
        }

        self._ctx = mp.get_context(self.mp_start_method)
        self._proc: Any = None
        self._ctrl_conn: Connection | None = None
        self._worker_conns: list[Connection | None] = []
        self._slot_shms: list[SharedMemory] = []
        self._weight_shm: SharedMemory | None = None
        self._started: bool = False
        self._closed: bool = False

    def start(self) -> SHMInferenceServer:
        if self._started:
            return self
        if self._closed:
            raise RuntimeError("Cannot restart a closed SHMInferenceServer")

        ctrl_parent, ctrl_child = self._ctx.Pipe(duplex=True)
        server_conns: list[Connection] = []
        worker_conns: list[Connection | None] = []
        slot_shms: list[SharedMemory] = []

        try:
            for _ in range(self.num_workers):
                shm = SharedMemory(create=True, size=self.layout.total_bytes)
                slot_shms.append(shm)
                s_conn, w_conn = self._ctx.Pipe(duplex=True)
                server_conns.append(s_conn)
                worker_conns.append(w_conn)

            self._ctrl_conn = ctrl_parent
            self._worker_conns = worker_conns
            self._slot_shms = slot_shms

            proc = self._ctx.Process(
                target=_server_process_main,
                args=(
                    ctrl_child,
                    server_conns,
                    [s.name for s in slot_shms],
                    self.max_shm_n,
                    self.device_str,
                    self.max_batch_wait_ms,
                    self.batch_trigger,
                    self.allow_tf32,
                    self.seed,
                ),
                name="DanKSv4-SHMInferenceServer",
                daemon=False,
            )
            proc.start()
            self._proc = proc
            # Parent immediately drops server-side pipe ends so EOF works cleanly on exit.
            ctrl_child.close()
            for sc in server_conns:
                sc.close()

            if not ctrl_parent.poll(60.0):
                raise TimeoutError("Timed out waiting for SHMInferenceServer process startup")
            ready_tag, ready_info = ctrl_parent.recv()
            if ready_tag != "READY":
                raise RuntimeError(f"Unexpected startup reply from SHMInferenceServer: {(ready_tag, ready_info)!r}")
            self.device_str = str(ready_info.get("device", self.device_str))
            self._started = True

            # Push initial models via dedicated SHM weight-transfer buffer or deploy ckpt path
            for name, src in self._initial_models.items():
                slot_id = self.model_name_to_slot[name]
                self._register_slot_initial(slot_id, src)

            return self
        except BaseException:
            try:
                ctrl_child.close()
            except OSError:
                pass
            for sc in server_conns:
                try:
                    sc.close()
                except OSError:
                    pass
            self.close()
            raise

    def _register_slot_initial(
        self,
        slot_id: int,
        src: DanKSv4Net | tuple[ModelConfig, Mapping[str, Tensor]] | str | Path,
    ) -> None:
        assert self._ctrl_conn is not None
        if isinstance(src, (str, Path)):
            self._ctrl_conn.send(("REGISTER_MODEL_CKPT", int(slot_id), str(src)))
        elif isinstance(src, DanKSv4Net):
            sd = src.deploy_state_dict()
            self._weight_shm, specs = _pack_state_dict_to_shm(sd, self._weight_shm)
            self._ctrl_conn.send(
                ("REGISTER_MODEL_SHM", int(slot_id), src.config.to_dict(), self._weight_shm.name, specs)
            )
        elif isinstance(src, tuple) and len(src) == 2:
            cfg, raw_sd = src
            if not isinstance(cfg, ModelConfig):
                raise TypeError(f"Expected ModelConfig in model tuple, got {type(cfg).__name__}")
            sd = _extract_deploy_state_dict(raw_sd, model_config=cfg)
            self._weight_shm, specs = _pack_state_dict_to_shm(sd, self._weight_shm)
            self._ctrl_conn.send(
                ("REGISTER_MODEL_SHM", int(slot_id), cfg.to_dict(), self._weight_shm.name, specs)
            )
        else:
            raise TypeError(f"Unsupported model source type: {type(src).__name__}")

        tag, payload = self._ctrl_conn.recv()
        if tag != "OK":
            raise RuntimeError(f"Failed to register model slot {slot_id}: {payload}")

    def __enter__(self) -> SHMInferenceServer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _resolve_slot(self, model_id: str | int) -> int:
        if isinstance(model_id, (int, np.integer)) and not isinstance(model_id, bool):
            sid = int(model_id)
            if sid not in self.slot_to_model_name:
                raise KeyError(f"Unknown model_slot_id={sid}")
            return sid
        key = str(model_id)
        if key not in self.model_name_to_slot:
            raise KeyError(
                f"Unknown model_id={model_id!r}; known: {sorted(self.model_name_to_slot.keys())}"
            )
        return self.model_name_to_slot[key]

    def get_worker_config(self, worker_id: int) -> SHMWorkerConfig:
        """Return a picklable worker config for spawned child processes."""
        if not self._started or self._closed:
            raise RuntimeError("SHMInferenceServer must be started and open")
        wid = int(worker_id)
        if not (0 <= wid < self.num_workers):
            raise IndexError(f"worker_id {wid} out of range 0..{self.num_workers - 1}")
        conn = self._worker_conns[wid]
        if conn is None:
            raise RuntimeError(f"worker_id {wid} pipe has already been closed in parent")
        return SHMWorkerConfig(
            worker_id=wid,
            shm_name=self._slot_shms[wid].name,
            conn=conn,
            model_name_to_slot=dict(self.model_name_to_slot),
            max_shm_n=self.max_shm_n,
        )

    def create_client(self, worker_id: int, *, send_hello: bool = True) -> SHMInferenceClient:
        """Create a direct in-process :class:`SHMInferenceClient` bound to ``worker_id``."""
        return SHMInferenceClient.from_config(self.get_worker_config(worker_id), send_hello=send_hello)

    def close_local_worker_conns(self) -> None:
        """REQUIRED for multi-process callers: close parent's duplicate worker pipe ends after spawning workers.

        Closing parent-held copies immediately after ``Process.start()`` guarantees the server
        receives immediate OS ``EOFError`` if a child worker crashes abruptly without sending
        ``_OP_DISCONNECT``.
        """
        for w, conn in enumerate(self._worker_conns):
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
                self._worker_conns[w] = None

    def update_model_weights(
        self,
        model_id: str | int,
        state_dict: Mapping[str, Tensor] | DanKSv4Net,
    ) -> int:
        """Atomically hot-reload deploy weights for ``model_id`` via dedicated weight-transfer SHM.

        Never pickles tensor bytes over any pipe and never restarts workers.
        Returns the incremented weight version integer.
        """
        if not self._started or self._closed or self._ctrl_conn is None:
            raise RuntimeError("SHMInferenceServer is not running")
        slot_id = self._resolve_slot(model_id)
        deploy_sd = _extract_deploy_state_dict(state_dict)
        self._weight_shm, specs = _pack_state_dict_to_shm(deploy_sd, self._weight_shm)
        self._ctrl_conn.send(("UPDATE_WEIGHTS_SHM", slot_id, self._weight_shm.name, specs))
        tag, payload = self._ctrl_conn.recv()
        if tag != "OK":
            raise RuntimeError(f"Hot weight reload failed for {model_id!r}: {payload}")
        return int(payload["version"])

    def get_stats(self) -> dict[str, Any]:
        """Return live inference & micro-batching telemetry from the server process."""
        if not self._started or self._closed or self._ctrl_conn is None:
            raise RuntimeError("SHMInferenceServer is not running")
        self._ctrl_conn.send(("GET_STATS",))
        tag, payload = self._ctrl_conn.recv()
        if tag != "OK":
            raise RuntimeError(f"GET_STATS failed: {payload}")
        return dict(payload)

    def reset_stats(self) -> None:
        """Zero live request/batching telemetry counters (e.g., right after warmup)."""
        if not self._started or self._closed or self._ctrl_conn is None:
            raise RuntimeError("SHMInferenceServer is not running")
        self._ctrl_conn.send(("RESET_STATS",))
        tag, payload = self._ctrl_conn.recv()
        if tag != "OK":
            raise RuntimeError(f"RESET_STATS failed: {payload}")

    def close(self) -> None:
        """Gracefully stop server process and close+unlink ALL SharedMemory segments."""
        if self._closed:
            return
        self._closed = True

        ctrl = self._ctrl_conn
        self._ctrl_conn = None
        if ctrl is not None:
            try:
                if self._proc is not None and self._proc.is_alive():
                    ctrl.send(("SHUTDOWN",))
                    if ctrl.poll(5.0):
                        ctrl.recv()
            except (EOFError, OSError):
                pass
            finally:
                try:
                    ctrl.close()
                except OSError:
                    pass

        proc = self._proc
        self._proc = None
        if proc is not None:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5.0)

        for w, conn in enumerate(self._worker_conns):
            if conn is not None:
                try:
                    conn.close()
                except OSError:
                    pass
                self._worker_conns[w] = None
        self._worker_conns.clear()

        for shm in self._slot_shms:
            try:
                shm.close()
            finally:
                try:
                    shm.unlink()
                except FileNotFoundError:
                    pass
        self._slot_shms.clear()

        w_shm = self._weight_shm
        self._weight_shm = None
        if w_shm is not None:
            try:
                w_shm.close()
            finally:
                try:
                    w_shm.unlink()
                except FileNotFoundError:
                    pass


__all__ = [
    "SHMInferenceClient",
    "SHMInferenceServer",
    "SHMWorkerConfig",
    "STATUS_ERROR",
    "STATUS_OK",
    "WorkerSlotLayout",
]
