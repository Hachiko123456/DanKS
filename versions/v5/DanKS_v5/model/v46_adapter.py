"""Zero-copy Schema v3 -> Schema v2 adapter wrapping deployed DanKS v4.6 (`DanKSv4Net`) checkpoints.

Because ``danks_v5_schema_v3`` is a strict bit-exact prefix superset of ``danks_v4_schema_v2``:
  - ``state_v3[:, :582]``         == bit-identical ``state_v2``
  - ``history_v3[:, -64:, :38]``  == bit-identical ``history_v2``
  - ``actions_v3[:, :128]``       == bit-identical ``actions_v2``

``V46ZeroCopyPolicyAdapter`` slices incoming Schema v3 tensors zero-copy into views and invokes
the wrapped deployed ``DanKSv4Net`` (e.g. ``v46_r2_iter03_best_cand.pt``), returning standard
``DanKS_v5.model.network.PublicForwardOutput`` / ``SingleStepAction`` objects so ``gpu_batch_runner``
and ``pareto_gate`` treat v4.6-r2 iter03 identically to any native ``DanKSv5Net``.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from DanKS_v5.core.schema import (
    ACTION_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    STATE_DIM,
    V4_ACTION_DIM,
    V4_HISTORY_DIM,
    V4_HISTORY_LEN,
    V4_STATE_DIM,
)
from DanKS_v5.model.network import PublicForwardOutput, SingleStepAction
from DanKS_v5.rl.csr_ops import segment_sample

_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"


def _ensure_v4_on_sys_path() -> Path:
    """Ensure ``versions/v4`` (and repo root) are importable on ``sys.path``."""
    for p in (str(_V4_ROOT), str(_REPO_ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return _V4_ROOT


def _slice_state_zero_copy(state_vec: Tensor) -> Tensor:
    if state_vec.ndim != 2 or int(state_vec.shape[1]) < V4_STATE_DIM:
        raise ValueError(
            f"state_vec must have shape [B, >={V4_STATE_DIM}] (v3={STATE_DIM} or v2={V4_STATE_DIM}), "
            f"got {tuple(state_vec.shape)}"
        )
    if int(state_vec.shape[1]) == V4_STATE_DIM:
        return state_vec
    return state_vec[:, :V4_STATE_DIM]


def _slice_history_zero_copy(history_seq: Tensor) -> Tensor:
    if (
        history_seq.ndim != 3
        or int(history_seq.shape[1]) < V4_HISTORY_LEN
        or int(history_seq.shape[2]) < V4_HISTORY_DIM
    ):
        raise ValueError(
            f"history_seq must have shape [B, >={V4_HISTORY_LEN}, >={V4_HISTORY_DIM}] "
            f"(v3={HISTORY_LEN}x{HISTORY_DIM} or v2={V4_HISTORY_LEN}x{V4_HISTORY_DIM}), "
            f"got {tuple(history_seq.shape)}"
        )
    if (
        int(history_seq.shape[1]) == V4_HISTORY_LEN
        and int(history_seq.shape[2]) == V4_HISTORY_DIM
    ):
        return history_seq
    return history_seq[:, -V4_HISTORY_LEN:, :V4_HISTORY_DIM]


def _slice_actions_zero_copy(flat_actions: Tensor) -> Tensor:
    if flat_actions.ndim != 2 or int(flat_actions.shape[1]) < V4_ACTION_DIM:
        raise ValueError(
            f"flat_actions must have shape [total_N, >={V4_ACTION_DIM}] "
            f"(v3={ACTION_DIM} or v2={V4_ACTION_DIM}), got {tuple(flat_actions.shape)}"
        )
    if int(flat_actions.shape[1]) == V4_ACTION_DIM:
        return flat_actions
    return flat_actions[:, :V4_ACTION_DIM]


class V46ZeroCopyPolicyAdapter(nn.Module):
    """Zero-copy ``DanKSv4Net`` policy wrapper exposing the exact ``DanKSv5Net`` inference API."""

    is_v46_adapter: bool = True

    def __init__(
        self,
        v4_model: nn.Module,
        *,
        checkpoint_path: str | Path | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.v4_model: nn.Module = v4_model
        self.config: Any = getattr(v4_model, "config", None)
        self.deploy_only: bool = True
        self.checkpoint_path: str | None = (
            str(Path(checkpoint_path)) if checkpoint_path is not None else None
        )
        self.metadata: dict[str, Any] = dict(metadata or {})
        self.v4_model.eval()

    @classmethod
    def from_deploy_checkpoint(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> tuple[V46ZeroCopyPolicyAdapter, dict[str, Any]]:
        """Load a deployed ``DanKSv4Net`` checkpoint via ``DanKS_v4.model.network.load_deploy_checkpoint``."""
        _ensure_v4_on_sys_path()
        from DanKS_v4.model.network import load_deploy_checkpoint as load_v4_deploy

        ckpt_path = Path(path).expanduser().resolve(strict=True)
        v4_model, meta = load_v4_deploy(ckpt_path, map_location=map_location)
        adapter = cls(v4_model, checkpoint_path=ckpt_path, metadata=meta)
        adapter.eval()
        return adapter, dict(meta)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> V46ZeroCopyPolicyAdapter:
        """Convenience wrapper returning only the loaded :class:`V46ZeroCopyPolicyAdapter`."""
        adapter, _ = cls.from_deploy_checkpoint(path, map_location=map_location)
        return adapter

    def parameter_counts(self) -> dict[str, int]:
        if hasattr(self.v4_model, "parameter_counts"):
            return dict(self.v4_model.parameter_counts())  # type: ignore[operator]
        total = int(sum(p.numel() for p in self.v4_model.parameters()))
        return {"deploy_total": total, "public_total": total, "total": total}

    def forward_v_pub(self, state_vec: Tensor, history_seq: Tensor) -> Tensor:
        """Compute public value ``V_pub [B]`` via zero-copy Schema v3 -> v2 views."""
        s_v4 = _slice_state_zero_copy(state_vec)
        h_v4 = _slice_history_zero_copy(history_seq)
        return self.v4_model.forward_v_pub(s_v4, h_v4)  # type: ignore[operator]

    def forward_public(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
        *,
        return_belief: bool = False,
        detach_v_pub: bool = True,
    ) -> PublicForwardOutput:
        """Run zero-copy Schema v3 -> v2 public forward pass returning ``PublicForwardOutput``."""
        s_v4 = _slice_state_zero_copy(state_vec)
        h_v4 = _slice_history_zero_copy(history_seq)
        a_v4 = _slice_actions_zero_copy(flat_actions)
        out_v4 = self.v4_model.forward_public(  # type: ignore[operator]
            s_v4,
            h_v4,
            a_v4,
            action_offsets,
            return_belief=bool(return_belief),
            detach_v_pub=bool(detach_v_pub),
        )
        return PublicForwardOutput(
            flat_logits=out_v4.flat_logits,
            v_pub=out_v4.v_pub,
            state_emb=out_v4.state_emb,
            belief_dist_logits=out_v4.belief_dist_logits,
            belief_bomb_logits=out_v4.belief_bomb_logits,
        )

    def forward(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
        *,
        return_belief: bool = False,
        detach_v_pub: bool = True,
    ) -> PublicForwardOutput:
        return self.forward_public(
            state_vec,
            history_seq,
            flat_actions,
            action_offsets,
            return_belief=return_belief,
            detach_v_pub=detach_v_pub,
        )

    @staticmethod
    def _to_device_float_tensor(
        arr: Tensor | np.ndarray,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if isinstance(arr, Tensor):
            return arr.to(device=device, dtype=dtype)
        np_arr = np.asarray(arr)
        if not np_arr.flags.writeable:
            np_arr = np_arr.copy()
        return torch.as_tensor(np_arr, dtype=dtype, device=device)

    @torch.no_grad()
    def act_single_step(
        self,
        state_vec: Tensor | np.ndarray,
        history_seq: Tensor | np.ndarray,
        action_mat: Tensor | np.ndarray,
        *,
        temperature: float = 0.0,
        compute_v_pub_if_singleton: bool = False,
        generator: torch.Generator | None = None,
    ) -> SingleStepAction:
        """Single-step Schema v3 (or v2) inference with hard ``N == 1`` short-circuit."""
        temp_f = float(temperature)
        if not math.isfinite(temp_f):
            raise ValueError(f"temperature must be finite, got {temperature!r}")

        if action_mat.ndim != 2:
            raise ValueError(
                f"action_mat must be 2-D [N, >={V4_ACTION_DIM}], got shape {tuple(action_mat.shape)}"
            )
        num_actions = int(action_mat.shape[0])
        if num_actions < 1:
            raise ValueError("action_mat must contain at least 1 legal action")
        if int(action_mat.shape[1]) < V4_ACTION_DIM:
            raise ValueError(
                f"action_mat feature dim must be >= {V4_ACTION_DIM}, got {int(action_mat.shape[1])}"
            )

        if state_vec.ndim == 2:
            if int(state_vec.shape[0]) != 1:
                raise ValueError(
                    f"act_single_step expects single-step state_vec [D] or [1, D], got {tuple(state_vec.shape)}"
                )
        elif state_vec.ndim != 1:
            raise ValueError(
                f"act_single_step expects 1-D or 2-D state_vec, got shape {tuple(state_vec.shape)}"
            )

        if history_seq.ndim == 3:
            if int(history_seq.shape[0]) != 1:
                raise ValueError(
                    f"act_single_step expects single-step history_seq [L, D] or [1, L, D], "
                    f"got shape {tuple(history_seq.shape)}"
                )
        elif history_seq.ndim != 2:
            raise ValueError(
                f"act_single_step expects 2-D or 3-D history_seq, got shape {tuple(history_seq.shape)}"
            )

        if num_actions == 1 and not compute_v_pub_if_singleton:
            return SingleStepAction(chosen_idx=0, logp=0.0, v_pub=None, skipped_nn=True)

        ref_param = next(self.v4_model.parameters())
        device = ref_param.device
        dtype = ref_param.dtype

        s_t = self._to_device_float_tensor(state_vec, device=device, dtype=dtype)
        if s_t.ndim == 1:
            s_t = s_t.unsqueeze(0)
        h_t = self._to_device_float_tensor(history_seq, device=device, dtype=dtype)
        if h_t.ndim == 2:
            h_t = h_t.unsqueeze(0)

        if num_actions == 1:
            v_pub_t = self.forward_v_pub(s_t, h_t)
            return SingleStepAction(
                chosen_idx=0,
                logp=0.0,
                v_pub=float(v_pub_t[0].item()),
                skipped_nn=False,
            )

        a_t = self._to_device_float_tensor(action_mat, device=device, dtype=dtype)
        offsets = torch.tensor([0, num_actions], dtype=torch.int64, device=device)

        out = self.forward_public(
            s_t,
            h_t,
            a_t,
            offsets,
            return_belief=False,
            detach_v_pub=True,
        )
        local_idx, logp = segment_sample(
            out.flat_logits,
            offsets,
            temperature=temp_f,
            generator=generator,
        )
        return SingleStepAction(
            chosen_idx=int(local_idx[0].item()),
            logp=float(logp[0].item()),
            v_pub=float(out.v_pub[0].item()),
            skipped_nn=False,
        )


def load_v46_adapter(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[V46ZeroCopyPolicyAdapter, dict[str, Any]]:
    """Load a deployed DanKS v4.6 checkpoint as a zero-copy Schema v3 policy adapter."""
    return V46ZeroCopyPolicyAdapter.from_deploy_checkpoint(path, map_location=map_location)


__all__ = [
    "V46ZeroCopyPolicyAdapter",
    "load_v46_adapter",
]
