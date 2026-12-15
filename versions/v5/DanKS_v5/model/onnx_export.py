"""ONNX opset-18 exporter and CPU parity/latency verifier for DanKS v5.0 (`DanKSv5Net`).

Exports a single-step (B=1) pure-FP32 self-contained single-file ONNX graph taking raw Schema v3 tensors:
  - ``state_vec``    : ``[1, 606]`` float32
  - ``history_seq``  : ``[1, 128, 42]`` float32
  - ``flat_actions`` : ``[num_actions, 144]`` float32 (dynamic axis ``num_actions``)
Outputs:
  - ``logits``       : ``[num_actions]`` float32
  - ``v_pub``        : ``[1]`` float32

Includes ``GPUActionFeatureExpanderV5``, ``BeliefHeadV5``, per-action belief coupling,
4-layer 128-step Seat-Attentive History Transformer, and 3-round O(N) Own-Kind RelCmp
entirely inside a single self-contained ONNX file (zero external data files, zero
``scatter_reduce``, zero ``NonZero``) with embedded ``danks_v5_schema_v3`` semantic
contract metadata for fail-closed ``guance`` CPU ONNX Runtime loading.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from DanKS_v5.core.schema import (
    ACTION_DIM,
    ACTION_KIND_DIM,
    BELIEF_BOMB_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    SCHEMA_SHA256,
    SCHEMA_VERSION,
    SHARED_SCHEMA_SHA256,
    SHARED_SCHEMA_VERSION,
    STATE_DIM,
)
from DanKS_v5.model.network import DanKSv5Net


def build_v5_onnx_semantic_metadata(
    model: DanKSv5Net,
    extra_metadata: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build fail-closed semantic contract metadata embedded into the ONNX protobuf."""
    num_params = sum(int(p.numel()) for p in model.parameters())
    is_shared = bool(
        model.config.shared_partner_hand or model.config.use_partner_belief_override
    )
    is_team_v2 = hasattr(model, "side_tower") and hasattr(model, "base_net")
    is_native_4p = bool(getattr(model.config, "native_shared_4p", False))
    arch_ver = (
        "v50_dual_shared_team_v2"
        if is_team_v2
        else ("v50_native_shared_4p" if is_native_4p else ("v50_dual_shared" if is_shared else "v50"))
    )
    meta: dict[str, str] = {
        "model_family": "danks_v5_dual_shared" if is_shared else "danks_v5",
        "schema_version": str(SCHEMA_VERSION),
        "schema_sha256": str(SCHEMA_SHA256),
        "arch_version": arch_ver,
        "state_dim": str(STATE_DIM),
        "action_dim": str(ACTION_DIM),
        "history_len": str(HISTORY_LEN),
        "history_dim": str(HISTORY_DIM),
        "action_kind_dim": str(ACTION_KIND_DIM),
        "belief_bomb_dim": str(BELIEF_BOMB_DIM),
        "use_belief_in_actor": "true" if model.config.use_belief_in_actor else "false",
        "use_card_conv": "true" if model.config.use_card_conv else "false",
        "history_encoder_type": "seat_attentive_transformer",
        "num_params": str(num_params),
    }
    if is_shared:
        meta["shared_schema_version"] = str(SHARED_SCHEMA_VERSION)
        meta["shared_schema_sha256"] = str(SHARED_SCHEMA_SHA256)
        meta["shared_partner_hand"] = "true" if model.config.shared_partner_hand else "false"
        meta["native_shared_4p"] = "true" if is_native_4p else "false"
        meta["use_partner_belief_override"] = (
            "true" if model.config.use_partner_belief_override else "false"
        )
        meta["use_partner_action_synergy"] = (
            "true" if model.config.use_partner_action_synergy else "false"
        )
        meta["partner_state_dim"] = str(PARTNER_STATE_DIM)
        meta["partner_belief_gt_dim"] = str(PARTNER_BELIEF_GT_DIM)
        meta["partner_synergy_dim"] = str(PARTNER_SYNERGY_DIM)
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)
    return meta


class _DanKSv5OnnxWrapper(nn.Module):
    def __init__(self, model: DanKSv5Net) -> None:
        super().__init__()
        self.model = model

    def forward(self, state_vec: Tensor, history_seq: Tensor, flat_actions: Tensor) -> tuple[Tensor, Tensor]:
        dummy_offsets = torch.zeros((2,), dtype=torch.int64, device=flat_actions.device)
        out = self.model.forward_public(
            state_vec,
            history_seq,
            flat_actions,
            dummy_offsets,
            return_belief=False,
        )
        return out.flat_logits, out.v_pub


class _DanKSv5SharedOnnxWrapper(nn.Module):
    def __init__(self, model: DanKSv5Net) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        partner_state: Tensor,
        partner_belief_gt: Tensor,
        action_synergy: Tensor,
    ) -> tuple[Tensor, Tensor]:
        dummy_offsets = torch.zeros((2,), dtype=torch.int64, device=flat_actions.device)
        out = self.model.forward_public(
            state_vec,
            history_seq,
            flat_actions,
            dummy_offsets,
            return_belief=False,
            partner_state=partner_state,
            partner_belief_gt=partner_belief_gt,
            action_synergy=action_synergy,
        )
        # Keep the 6-input ONNX contract invariant across all shared-hand variants
        # (e.g. use_partner_belief_override=False or use_partner_action_synergy=False).
        zero_anchor = (
            partner_state.sum() * 0.0
            + partner_belief_gt.sum() * 0.0
            + action_synergy.sum() * 0.0
        )
        return out.flat_logits + zero_anchor, out.v_pub + zero_anchor


def export_danks_v5_onnx(
    model: DanKSv5Net,
    onnx_path: str | Path,
    *,
    opset_version: int = 18,
    verify_parity: bool = True,
    bench_latency: bool = True,
    extra_metadata: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Export ``DanKSv5Net`` (base or Dual Shared-Hand) to self-contained FP32 ONNX opset-18."""
    dst = Path(onnx_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(model, "clone_cpu_deploy"):
        cpu_model = model.clone_cpu_deploy()
    else:
        cpu_model = DanKSv5Net(model.config, deploy_only=True).to("cpu").eval()
        cpu_model.load_state_dict(model.deploy_state_dict(), strict=True)
    is_shared = bool(
        cpu_model.config.shared_partner_hand or cpu_model.config.use_partner_belief_override
    )
    wrapper: nn.Module = (
        _DanKSv5SharedOnnxWrapper(cpu_model).eval()
        if is_shared
        else _DanKSv5OnnxWrapper(cpu_model).eval()
    )
    semantic_meta = build_v5_onnx_semantic_metadata(cpu_model, extra_metadata=extra_metadata)

    rng = np.random.default_rng(20261211)
    dummy_s = torch.zeros((1, STATE_DIM), dtype=torch.float32)
    dummy_s[0, 490] = 1.0  # level 2 one-hot
    dummy_h = torch.zeros((1, HISTORY_LEN, HISTORY_DIM), dtype=torch.float32)
    dummy_h[0, -10:, 37] = 1.0
    dummy_a = torch.zeros((24, ACTION_DIM), dtype=torch.float32)
    dummy_a[:, 55] = 1.0  # Single kind one-hot
    dummy_a[:, 65] = 1.0  # rank one-hot

    with torch.no_grad():
        if is_shared:
            dummy_ps = torch.zeros((1, PARTNER_STATE_DIM), dtype=torch.float32)
            dummy_ps[0, 131] = 1.0
            dummy_pb = torch.zeros((1, PARTNER_BELIEF_GT_DIM), dtype=torch.float32)
            dummy_syn = torch.zeros((24, PARTNER_SYNERGY_DIM), dtype=torch.float32)
            torch.onnx.export(
                wrapper,
                (dummy_s, dummy_h, dummy_a, dummy_ps, dummy_pb, dummy_syn),
                str(dst),
                opset_version=int(opset_version),
                input_names=[
                    "state_vec",
                    "history_seq",
                    "flat_actions",
                    "partner_state",
                    "partner_belief_gt",
                    "action_synergy",
                ],
                output_names=["logits", "v_pub"],
                dynamic_axes={
                    "flat_actions": {0: "num_actions"},
                    "action_synergy": {0: "num_actions"},
                    "logits": {0: "num_actions"},
                },
                dynamo=False,
            )
        else:
            torch.onnx.export(
                wrapper,
                (dummy_s, dummy_h, dummy_a),
                str(dst),
                opset_version=int(opset_version),
                input_names=["state_vec", "history_seq", "flat_actions"],
                output_names=["logits", "v_pub"],
                dynamic_axes={
                    "flat_actions": {0: "num_actions"},
                    "logits": {0: "num_actions"},
                },
                dynamo=False,
            )

    # Embed semantic metadata and enforce 100% single-file self-contained protobuf (no .data sidecars)
    import onnx

    proto = onnx.load(str(dst), load_external_data=True)
    existing_keys = {p.key: p for p in proto.metadata_props}
    for k, v in semantic_meta.items():
        if k in existing_keys:
            existing_keys[k].value = v
        else:
            entry = proto.metadata_props.add()
            entry.key = k
            entry.value = v
    onnx.save_model(proto, str(dst), save_as_external_data=False)
    for sidecar in (dst.with_suffix(dst.suffix + ".data"), Path(str(dst) + ".data")):
        if sidecar.exists():
            sidecar.unlink()

    raw_bytes = dst.read_bytes()
    onnx_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    info: dict[str, Any] = {
        "onnx_path": str(dst),
        "file_size_bytes": int(len(raw_bytes)),
        "onnx_sha256": onnx_sha256,
        "opset_version": int(opset_version),
        "semantic_metadata": semantic_meta,
    }

    if verify_parity or bench_latency:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.intra_op_num_threads = 4
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        # Load strictly from in-memory bytes (exact fail-closed contract used by guance)
        sess = ort.InferenceSession(raw_bytes, sess_options=so, providers=["CPUExecutionProvider"])

        loaded_meta = dict(sess.get_modelmeta().custom_metadata_map)
        for k, v in semantic_meta.items():
            if loaded_meta.get(k) != v:
                raise RuntimeError(f"ONNX metadata mismatch for {k!r}: got {loaded_meta.get(k)!r} != {v!r}")
        expected_inputs = (
            [
                "state_vec",
                "history_seq",
                "flat_actions",
                "partner_state",
                "partner_belief_gt",
                "action_synergy",
            ]
            if is_shared
            else ["state_vec", "history_seq", "flat_actions"]
        )
        actual_inputs = [inp.name for inp in sess.get_inputs()]
        if actual_inputs != expected_inputs:
            raise RuntimeError(f"ONNX input contract mismatch: got {actual_inputs} != {expected_inputs}")

        if verify_parity:
            max_logit_diff = 0.0
            max_vpub_diff = 0.0
            top1_ok = 0
            n_cases = 0
            for case_idx, (case_n, valid_hist) in enumerate(
                ((1, 0), (2, 0), (8, 0), (30, 12), (120, 64), (256, 128))
            ):
                s_np = np.zeros((1, STATE_DIM), dtype=np.float32)
                s_np[0, :54] = rng.choice([0.0, 0.5, 1.0], size=54, p=[0.7, 0.25, 0.05]).astype(np.float32)
                s_np[0, 108:162] = np.clip(1.0 - s_np[0, :54], 0.0, 1.0)
                s_np[0, 162:216] = s_np[0, 108:162]
                lvl_i = int(rng.integers(0, 13))
                s_np[0, 490 + lvl_i] = 1.0
                s_np[0, 461 + int(rng.integers(0, 5))] = 1.0
                # Exercise both 4-player (both enemies alive) and 3-player endgame (one enemy finished)
                if case_idx % 3 == 1:
                    s_np[0, 466:470] = np.array([0.4, 0.5, 0.4, 0.0], dtype=np.float32)
                elif case_idx % 3 == 2:
                    s_np[0, 466:470] = np.array([0.4, 0.0, 0.4, 0.5], dtype=np.float32)
                else:
                    s_np[0, 466:470] = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)

                h_np = np.zeros((1, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
                if valid_hist > 0:
                    h_np[0, HISTORY_LEN - valid_hist :, :37] = rng.normal(0.0, 0.2, size=(valid_hist, 37)).astype(np.float32)
                    h_np[0, HISTORY_LEN - valid_hist :, 37] = 1.0

                a_np = np.zeros((case_n, ACTION_DIM), dtype=np.float32)
                kinds = rng.integers(0, 11, size=case_n)
                ranks = rng.integers(0, 16, size=case_n)
                a_np[np.arange(case_n), 54 + kinds] = 1.0
                a_np[np.arange(case_n), 65 + ranks] = 1.0
                a_np[:, 85] = (kinds == 0).astype(np.float32)
                a_np[:, 86] = np.isin(kinds, [8, 9, 10]).astype(np.float32)

                if is_shared:
                    ps_np = rng.uniform(0.0, 0.5, size=(1, PARTNER_STATE_DIM)).astype(np.float32)
                    pb_np = rng.uniform(0.0, 0.5, size=(1, PARTNER_BELIEF_GT_DIM)).astype(np.float32)
                    syn_np = rng.uniform(0.0, 1.0, size=(case_n, PARTNER_SYNERGY_DIM)).astype(np.float32)
                    with torch.no_grad():
                        pt_l, pt_v = wrapper(
                            torch.from_numpy(s_np),
                            torch.from_numpy(h_np),
                            torch.from_numpy(a_np),
                            torch.from_numpy(ps_np),
                            torch.from_numpy(pb_np),
                            torch.from_numpy(syn_np),
                        )
                    ort_l, ort_v = sess.run(
                        ["logits", "v_pub"],
                        {
                            "state_vec": s_np,
                            "history_seq": h_np,
                            "flat_actions": a_np,
                            "partner_state": ps_np,
                            "partner_belief_gt": pb_np,
                            "action_synergy": syn_np,
                        },
                    )
                else:
                    with torch.no_grad():
                        pt_l, pt_v = wrapper(
                            torch.from_numpy(s_np),
                            torch.from_numpy(h_np),
                            torch.from_numpy(a_np),
                        )
                    ort_l, ort_v = sess.run(
                        ["logits", "v_pub"],
                        {"state_vec": s_np, "history_seq": h_np, "flat_actions": a_np},
                    )
                l_diff = float(np.max(np.abs(pt_l.numpy() - ort_l)))
                v_diff = float(np.max(np.abs(pt_v.numpy() - ort_v)))
                max_logit_diff = max(max_logit_diff, l_diff)
                max_vpub_diff = max(max_vpub_diff, v_diff)
                if int(np.argmax(pt_l.numpy())) == int(np.argmax(ort_l)):
                    top1_ok += 1
                n_cases += 1

            info["parity"] = {
                "cases_tested": n_cases,
                "top1_match": top1_ok,
                "top1_match_rate": float(top1_ok) / float(max(1, n_cases)),
                "max_logit_diff": max_logit_diff,
                "max_vpub_diff": max_vpub_diff,
            }

        if bench_latency:
            lat: dict[str, dict[str, float]] = {}
            for bench_n in (30, 120, 400):
                s_np = np.zeros((1, STATE_DIM), dtype=np.float32)
                s_np[0, 490] = 1.0
                h_np = np.zeros((1, HISTORY_LEN, HISTORY_DIM), dtype=np.float32)
                h_np[0, -40:, 37] = 1.0
                a_np = np.zeros((bench_n, ACTION_DIM), dtype=np.float32)
                kinds = rng.integers(0, 11, size=bench_n)
                a_np[np.arange(bench_n), 54 + kinds] = 1.0
                a_np[np.arange(bench_n), 65 + rng.integers(0, 15, size=bench_n)] = 1.0
                feed = {"state_vec": s_np, "history_seq": h_np, "flat_actions": a_np}
                if is_shared:
                    feed["partner_state"] = np.zeros((1, PARTNER_STATE_DIM), dtype=np.float32)
                    feed["partner_belief_gt"] = np.zeros((1, PARTNER_BELIEF_GT_DIM), dtype=np.float32)
                    feed["action_synergy"] = np.zeros((bench_n, PARTNER_SYNERGY_DIM), dtype=np.float32)
                for _ in range(5):
                    sess.run(["logits", "v_pub"], feed)
                iters = 25 if bench_n <= 120 else 12
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    sess.run(["logits", "v_pub"], feed)
                    ts.append((time.perf_counter() - t0) * 1000.0)
                lat[f"N={bench_n}"] = {
                    "median_ms": round(float(np.median(ts)), 2),
                    "p95_ms": round(float(np.percentile(ts, 95)), 2),
                }
            info["cpu_latency_ms"] = lat

    return info
