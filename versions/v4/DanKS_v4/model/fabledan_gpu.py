"""Batched GPU/CPU PyTorch implementation of FableDan 4-block RoPE Transformer.

Upgrades the single-sequence CPU ``_FastTorchFableModel`` from ``DanKS_v4.rl.env_v4``
into a batched ``nn.Module`` supporting arbitrary batch size ``B`` with ragged CSR
action features ``[total_U, 80]``, exact zero-leakage causal + key-padding masks,
hardware-adaptive AMP (BF16 on Ampere+/L4/3050Ti, FP16 on Volta/Turing/T4, FP32 on CPU),
strict FP32 numerical stability for RMSNorm / RoPE / Softmax / Top-3 Boltzmann sampling,
and full compatibility with ``fabledan_weights.npz`` and ``resolve_fabledan_assets()``.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from DanKS_v4.model.amp_utils import resolve_amp_config
from DanKS_v4.rl.csr_ops import offsets_to_seg_ids, segment_argmax, segment_max


_VALID_AMP_DTYPES: tuple[torch.dtype, ...] = (
    torch.float32,
    torch.bfloat16,
    torch.float16,
)


def _to_f32_tensor(arr: np.ndarray) -> Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).clone()


def _make_frozen_linear(weight: np.ndarray, bias: np.ndarray | None = None) -> nn.Linear:
    w_t = _to_f32_tensor(weight)
    out_features, in_features = int(w_t.shape[0]), int(w_t.shape[1])
    layer = nn.Linear(in_features, out_features, bias=(bias is not None))
    layer.weight = nn.Parameter(w_t, requires_grad=False)
    if bias is not None:
        layer.bias = nn.Parameter(_to_f32_tensor(bias), requires_grad=False)
    return layer


def _extract_frozen_mlp(arrays: Mapping[str, np.ndarray], prefix: str) -> nn.Sequential:
    idxs = sorted(
        int(k[len(prefix) :].split(".")[0])
        for k in arrays
        if k.startswith(prefix) and k.endswith(".weight")
    )
    if not idxs:
        raise KeyError(f"Missing MLP weights with prefix {prefix!r} in FableDan archive")
    modules: list[nn.Module] = []
    last = len(idxs) - 1
    for pos, li in enumerate(idxs):
        w = arrays[f"{prefix}{li}.weight"]
        b_key = f"{prefix}{li}.bias"
        b = arrays[b_key] if b_key in arrays else None
        modules.append(_make_frozen_linear(w, b))
        if pos < last:
            modules.append(nn.ReLU())
    return nn.Sequential(*modules)


def _parse_fabledan_config(arrays: Mapping[str, np.ndarray]) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if "__config__" in arrays:
        for item in arrays["__config__"]:
            k, _, v = str(item).partition("=")
            try:
                cfg[k] = int(v)
            except ValueError:
                try:
                    cfg[k] = float(v)
                except ValueError:
                    cfg[k] = v
    return cfg


def _rms_norm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    """RMSNorm strictly in float32 matching ``model_np._rms`` (``eps=1e-6``)."""
    x_f32 = x if x.dtype == torch.float32 else x.float()
    w_f32 = weight if weight.dtype == torch.float32 else weight.float()
    return x_f32 * (x_f32.pow(2).mean(dim=-1, keepdim=True) + eps).rsqrt() * w_f32


def _apply_rope(x: Tensor, rope_cos: Tensor, rope_sin: Tensor, seq_len: int) -> Tensor:
    """Apply rotary position embedding strictly in float32.

    Args:
        x: ``[B, H, T, qk_dim]`` float32 tensor.
        rope_cos: ``[max_seq, qk_dim // 2]`` float32 buffer.
        rope_sin: ``[max_seq, qk_dim // 2]`` float32 buffer.
        seq_len: active sequence length ``T <= max_seq``.
    """
    x_f32 = x if x.dtype == torch.float32 else x.float()
    half = x_f32.shape[-1] // 2
    c = rope_cos[:seq_len].to(torch.float32).view(1, 1, seq_len, half)
    s = rope_sin[:seq_len].to(torch.float32).view(1, 1, seq_len, half)
    x1 = x_f32[..., :half]
    x2 = x_f32[..., half:]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def _build_causal_padding_mask(seq_lens: Tensor, max_len: int) -> Tensor:
    """Build exact zero-leakage ``[B, 1, T_max, T_max]`` boolean SDPA mask.

    - For valid query position ``i < seq_lens[b]``: attends ONLY to ``j <= i``
      (automatically satisfying ``j < seq_lens[b]`` with zero padded-key leakage).
    - For padded query position ``i >= seq_lens[b]``: unmasks ``j == 0`` so softmax
      never sees an all-False / all-``-inf`` row (zero NaNs in padded rows).
    """
    bsz = int(seq_lens.shape[0])
    pos = torch.arange(max_len, device=seq_lens.device, dtype=torch.int64)
    q_idx = pos.view(1, max_len, 1)
    k_idx = pos.view(1, 1, max_len)
    lens = seq_lens.view(bsz, 1, 1)
    q_valid = q_idx < lens
    causal = k_idx <= q_idx
    mask = (q_valid & causal) | ((~q_valid) & (k_idx == 0))
    return mask.unsqueeze(1)


class _FableTransformerBlock(nn.Module):
    """Single FableDan pre-RMSNorm causal RoPE attention + SwiGLU FFN block."""

    def __init__(
        self,
        arrays: Mapping[str, np.ndarray],
        block_idx: int,
        *,
        n_heads: int,
        qk_dim: int,
        v_dim: int,
        attn_scale: float,
    ) -> None:
        super().__init__()
        self.n_heads = int(n_heads)
        self.qk_dim = int(qk_dim)
        self.v_dim = int(v_dim)
        self.attn_scale = float(attn_scale)

        pre = f"blocks.{block_idx}."
        apre = f"{pre}attn."
        self.attn_norm = nn.Parameter(_to_f32_tensor(arrays[f"{pre}attn_norm.weight"]), requires_grad=False)
        self.q_proj = _make_frozen_linear(arrays[f"{apre}q_proj.weight"])
        self.k_proj = _make_frozen_linear(arrays[f"{apre}k_proj.weight"])
        self.v_proj = _make_frozen_linear(arrays[f"{apre}v_proj.weight"])
        self.q_norm = nn.Parameter(_to_f32_tensor(arrays[f"{apre}q_norm.weight"]), requires_grad=False)
        self.k_norm = nn.Parameter(_to_f32_tensor(arrays[f"{apre}k_norm.weight"]), requires_grad=False)
        self.out_proj = _make_frozen_linear(arrays[f"{apre}out_proj.weight"])

        self.ffn_norm = nn.Parameter(_to_f32_tensor(arrays[f"{pre}ffn_norm.weight"]), requires_grad=False)
        self.gate_proj = _make_frozen_linear(arrays[f"{pre}ffn.gate_proj.weight"])
        self.up_proj = _make_frozen_linear(arrays[f"{pre}ffn.up_proj.weight"])
        self.down_proj = _make_frozen_linear(arrays[f"{pre}ffn.down_proj.weight"])

    def forward(
        self,
        x: Tensor,
        attn_mask: Tensor,
        rope_cos: Tensor,
        rope_sin: Tensor,
        *,
        dev_type: str,
        compute_dtype: torch.dtype,
        use_amp: bool,
    ) -> Tensor:
        bsz, t_max, _ = x.shape
        h_cnt, qk_d, v_d = self.n_heads, self.qk_dim, self.v_dim

        # 1. Pre-attention RMSNorm in float32
        xn = _rms_norm(x, self.attn_norm)

        # 2. Q/K/V linear projections: run in float16 on T4 (10-bit mantissa, ~6e-4 Q MAE),
        #    and keep in float32 under BF16 to prevent 7-bit mantissa truncation before
        #    Q/K RMSNorm + RoPE (faster due to zero fp32<->bf16 cast churn and 2x lower Q MAE).
        attn_proj_amp = use_amp and (compute_dtype != torch.bfloat16)
        with torch.amp.autocast(device_type=dev_type, dtype=compute_dtype, enabled=attn_proj_amp):
            q = self.q_proj(xn).view(bsz, t_max, h_cnt, qk_d).transpose(1, 2)
            k = self.k_proj(xn).view(bsz, t_max, h_cnt, qk_d).transpose(1, 2)
            v = self.v_proj(xn).view(bsz, t_max, h_cnt, v_d).transpose(1, 2)

        # 3. Q/K RMSNorm + RoPE strictly in float32
        q = _apply_rope(_rms_norm(q, self.q_norm), rope_cos, rope_sin, t_max)
        k = _apply_rope(_rms_norm(k, self.k_norm), rope_cos, rope_sin, t_max)

        # 4. Masked attention strictly in float32 (preserves fp32 RoPE/Softmax precision
        #    and eliminates BF16 7-bit mantissa / FP16 overflow drift).
        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v if v.dtype == torch.float32 else v.float(),
            attn_mask=attn_mask,
            is_causal=False,
            scale=self.attn_scale,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, t_max, h_cnt * v_d)
        with torch.amp.autocast(device_type=dev_type, dtype=compute_dtype, enabled=attn_proj_amp):
            attn_proj = self.out_proj(attn_out)

        # Residual stream accumulates in float32
        x = x + attn_proj.float()

        # 5. Pre-FFN RMSNorm in float32
        hn = _rms_norm(x, self.ffn_norm)

        # 6. SwiGLU projections in compute_dtype (SiLU * up gate in float32 for FP16 stability)
        with torch.amp.autocast(device_type=dev_type, dtype=compute_dtype, enabled=use_amp):
            g = self.gate_proj(hn)
            u = self.up_proj(hn)

        ffn_act = F.silu(g.float()) * u.float()

        with torch.amp.autocast(device_type=dev_type, dtype=compute_dtype, enabled=use_amp):
            ffn_out = self.down_proj(ffn_act)

        return x + ffn_out.float()


def _semantic_keys_to_group_ids(
    semantic_keys: Sequence[tuple[Any, Any, int]] | Sequence[Sequence[tuple[Any, Any, int]]] | Tensor,
    seg_ids: Tensor,
    offsets: Tensor,
    total_u: int,
    bsz: int,
    device: torch.device,
) -> tuple[Tensor, int]:
    """Map per-action semantic keys to contiguous ``(group_ids [total_U], num_groups)``."""
    if isinstance(semantic_keys, Tensor):
        if semantic_keys.ndim != 1 or int(semantic_keys.shape[0]) != total_u:
            raise ValueError(
                f"semantic_keys tensor must have shape ({total_u},), got {tuple(semantic_keys.shape)}"
            )
        sem_ids = semantic_keys.to(device=device, dtype=torch.int64)
        pairs = torch.stack((seg_ids, sem_ids), dim=1)
        uniq_pairs, group_ids = torch.unique(pairs, dim=0, return_inverse=True)
        return group_ids, int(uniq_pairs.shape[0])

    # Python sequence: either nested [B][N_b] of (kind, rank, size) or flat [total_U] of (kind, rank, size)
    if len(semantic_keys) == 0:
        if total_u != 0:
            raise ValueError(f"Empty semantic_keys provided for total_U={total_u}")
        return torch.empty((0,), device=device, dtype=torch.int64), 0

    first = semantic_keys[0]
    is_nested = (
        isinstance(first, (list, tuple))
        and (
            len(first) == 0
            or isinstance(first[0], (list, tuple))
        )
    )

    if is_nested:
        if len(semantic_keys) != bsz:
            raise ValueError(
                f"Nested semantic_keys length ({len(semantic_keys)}) != batch size ({bsz})"
            )
        offsets_cpu = offsets.detach().cpu().tolist()
        group_map: dict[tuple[int, str, str, int], int] = {}
        gids: list[int] = []
        for b_idx in range(bsz):
            seg_keys = semantic_keys[b_idx]  # type: ignore[index]
            exp_len = int(offsets_cpu[b_idx + 1]) - int(offsets_cpu[b_idx])
            if len(seg_keys) != exp_len:
                raise ValueError(
                    f"semantic_keys[{b_idx}] length ({len(seg_keys)}) != segment length ({exp_len})"
                )
            for raw_k in seg_keys:
                key = (b_idx, str(raw_k[0]), str(raw_k[1]), int(raw_k[2]))
                gid = group_map.get(key)
                if gid is None:
                    gid = len(group_map)
                    group_map[key] = gid
                gids.append(gid)
    else:
        if len(semantic_keys) != total_u:
            raise ValueError(
                f"Flat semantic_keys length ({len(semantic_keys)}) != total_U ({total_u})"
            )
        seg_ids_cpu = seg_ids.detach().cpu().tolist()
        group_map = {}
        gids = []
        for idx in range(total_u):
            raw_k = semantic_keys[idx]
            key = (int(seg_ids_cpu[idx]), str(raw_k[0]), str(raw_k[1]), int(raw_k[2]))
            gid = group_map.get(key)
            if gid is None:
                gid = len(group_map)
                group_map[key] = gid
            gids.append(gid)

    return torch.tensor(gids, device=device, dtype=torch.int64), len(group_map)


def sample_top3_boltzmann_batched(
    flat_q: Tensor,
    offsets: Tensor,
    *,
    temperature: float | Tensor = 0.0,
    semantic_keys: (
        Sequence[tuple[Any, Any, int]]
        | Sequence[Sequence[tuple[Any, Any, int]]]
        | Tensor
        | None
    ) = None,
    top_k: int = 3,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Strictly float32 batched Top-K (default Top-3) Boltzmann sampling over CSR segments.

    Matches ``V4FableDanAgent.select_action`` semantics:
      - When ``temperature <= 1e-6``: exact first-index tie-breaking argmax per segment.
      - When ``temperature > 1e-6``: optional semantic deduplication over ``(kind, rank, size)``
        keeping each semantic group's highest-Q representative (ties broken by earliest index),
        followed by Top-K selection, ``clip((q - q_max) / T, -60, 0)`` softmax in float32,
        and categorical sampling returning local indices ``[B]`` (int64).
    """
    if flat_q.ndim != 1:
        raise ValueError(f"flat_q must be 1-D [total_U], got shape {tuple(flat_q.shape)}")
    if offsets.ndim != 1 or offsets.numel() < 1:
        raise ValueError(f"offsets must be 1-D [B + 1], got shape {tuple(offsets.shape)}")
    k_val = int(top_k)
    if k_val < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k!r}")

    device = flat_q.device
    dev_type = device.type
    bsz = int(offsets.shape[0]) - 1
    total_u = int(flat_q.shape[0])
    if bsz == 0:
        return torch.empty((0,), device=device, dtype=torch.int64)

    offsets_i64 = offsets.to(device=device, dtype=torch.int64)

    with torch.amp.autocast(device_type=dev_type, enabled=False):
        q_f32 = flat_q if flat_q.dtype == torch.float32 else flat_q.float()

        # Fast path for scalar greedy temperature <= 1e-6
        if not isinstance(temperature, Tensor):
            temp_scalar = float(temperature)
            if not math.isfinite(temp_scalar):
                raise ValueError(f"temperature must be finite, got {temperature!r}")
            if temp_scalar <= 1e-6:
                return segment_argmax(q_f32, offsets_i64)
            temp_t = torch.full((bsz, 1), temp_scalar, device=device, dtype=torch.float32)
        else:
            if temperature.ndim != 1 or int(temperature.shape[0]) != bsz:
                raise ValueError(
                    f"temperature tensor must have shape ({bsz},), got {tuple(temperature.shape)}"
                )
            temp_t = temperature.to(device=device, dtype=torch.float32).unsqueeze(1)

        seg_ids, _ = offsets_to_seg_ids(offsets_i64, total_n=total_u)
        global_pos = torch.arange(total_u, device=device, dtype=torch.int64)
        sentinel = torch.full_like(global_pos, total_u)

        # Optional semantic deduplication: keep highest-Q representative per (segment, sem_key),
        # breaking exact Q ties by earliest local index (matching V4FableDanAgent.select_action).
        if semantic_keys is not None:
            group_ids, num_groups = _semantic_keys_to_group_ids(
                semantic_keys, seg_ids, offsets_i64, total_u, bsz, device
            )
            group_max = segment_max(q_f32, group_ids, num_groups)
            is_gmax = q_f32 == group_max[group_ids]
            g_masked_pos = torch.where(is_gmax, global_pos, sentinel)
            winner_pos = torch.full(
                (num_groups,), total_u, device=device, dtype=torch.int64
            ).scatter_reduce(0, group_ids, g_masked_pos, reduce="amin", include_self=False)
            is_rep = global_pos == winner_pos[group_ids]
            neg_inf = torch.full_like(q_f32, float("-inf"))
            work_q = torch.where(is_rep, q_f32, neg_inf)
        else:
            work_q = q_f32

        # Extract exact Top-K distinct representatives per CSR segment in O(K * total_U)
        top_q = torch.full((bsz, k_val), float("-inf"), device=device, dtype=torch.float32)
        top_local_idx = torch.zeros((bsz, k_val), device=device, dtype=torch.int64)
        top_valid = torch.zeros((bsz, k_val), device=device, dtype=torch.bool)

        rem_q = work_q.clone()
        seg_starts = offsets_i64[:-1]
        neg_inf_b = torch.full((bsz,), float("-inf"), device=device, dtype=torch.float32)

        for k_i in range(k_val):
            seg_max = segment_max(rem_q, seg_ids, bsz)
            has_cand = torch.isfinite(seg_max)
            is_max = (rem_q == seg_max[seg_ids]) & has_cand[seg_ids]
            masked_pos = torch.where(is_max, global_pos, sentinel)
            best_global = torch.full(
                (bsz,), total_u, device=device, dtype=torch.int64
            ).scatter_reduce(0, seg_ids, masked_pos, reduce="amin", include_self=False)
            valid_k = has_cand & (best_global < total_u)
            safe_global = torch.where(valid_k, best_global, seg_starts)
            picked_local = safe_global - seg_starts
            picked_q = torch.where(valid_k, seg_max, neg_inf_b)

            top_q[:, k_i] = picked_q
            top_local_idx[:, k_i] = picked_local
            top_valid[:, k_i] = valid_k

            if k_i + 1 < k_val:
                rem_q = rem_q.scatter(
                    0,
                    safe_global,
                    torch.where(valid_k, neg_inf_b, rem_q[safe_global]),
                )

        # Boltzmann probabilities strictly in float32 (matching env_v4.py clip(-60, 0))
        q_max = top_q[:, :1]
        is_greedy = temp_t <= 1e-6
        safe_temp = torch.where(is_greedy, torch.ones_like(temp_t), temp_t)
        scaled = ((top_q - q_max) / safe_temp).clamp(min=-60.0, max=0.0)
        exp_w = torch.where(top_valid, torch.exp(scaled), torch.zeros_like(scaled))
        denom = exp_w.sum(dim=1, keepdim=True).clamp(min=1e-30)
        probs = exp_w / denom

        if generator is not None and generator.device != device:
            u = torch.rand(
                (bsz, 1), dtype=torch.float32, device=generator.device, generator=generator
            ).to(device)
        else:
            u = torch.rand((bsz, 1), dtype=torch.float32, device=device, generator=generator)

        cdf = torch.cumsum(probs, dim=1)
        chosen_slot = (cdf < u).sum(dim=1).clamp(max=k_val - 1)
        num_valid = top_valid.sum(dim=1).clamp(min=1)
        chosen_slot = torch.minimum(chosen_slot, num_valid - 1)
        chosen_slot = torch.where(is_greedy.squeeze(1), torch.zeros_like(chosen_slot), chosen_slot)
        return top_local_idx.gather(1, chosen_slot.unsqueeze(1)).squeeze(1)


class BatchedTorchFableModel(nn.Module):
    """Batched GPU/CPU PyTorch FableDan Q-network with adaptive AMP and CSR action scoring."""

    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        super().__init__()
        self.cfg: dict[str, Any] = _parse_fabledan_config(arrays)
        self.n_blocks = int(self.cfg.get("n_blocks", 4))
        self.n_heads = int(self.cfg.get("n_heads", 4))
        self.qk_dim = int(self.cfg.get("qk_dim", 64))
        self.v_dim = int(self.cfg.get("v_dim", 64))
        self._attn_scale = 1.0 / math.sqrt(float(self.qk_dim))

        tok_w = _to_f32_tensor(arrays["token_emb.weight"])
        rope_cos = _to_f32_tensor(arrays["rope_cos"])
        rope_sin = _to_f32_tensor(arrays["rope_sin"])
        final_norm = _to_f32_tensor(arrays["final_norm.weight"])

        self.vocab_size = int(tok_w.shape[0])
        self.d_model = int(tok_w.shape[1])
        self.max_seq = int(rope_cos.shape[0])

        self.token_emb = nn.Parameter(tok_w, requires_grad=False)
        self.register_buffer("rope_cos", rope_cos, persistent=True)
        self.register_buffer("rope_sin", rope_sin, persistent=True)

        self.blocks = nn.ModuleList(
            [
                _FableTransformerBlock(
                    arrays,
                    i,
                    n_heads=self.n_heads,
                    qk_dim=self.qk_dim,
                    v_dim=self.v_dim,
                    attn_scale=self._attn_scale,
                )
                for i in range(self.n_blocks)
            ]
        )
        self.final_norm = nn.Parameter(final_norm, requires_grad=False)
        self.hand_mlp = _extract_frozen_mlp(arrays, "hand_mlp.")
        self.q_head = _extract_frozen_mlp(arrays, "q_head.")
        self._q_head_last_idx = len(self.q_head) - 1

        first_hand = self.hand_mlp[0]
        assert isinstance(first_hand, nn.Linear)
        self.feat_dim = int(first_hand.in_features)

        self.eval()

    @classmethod
    def from_npz(
        cls,
        weights_path: str | Path = "",
        device: torch.device | str = "cpu",
        *,
        source_dir: str | Path = "",
    ) -> BatchedTorchFableModel:
        """Load ``fabledan_weights.npz`` onto ``device`` in eval mode.

        When ``weights_path`` is empty, resolves the archive via
        ``DanKS_v4.rl.env_v4.resolve_fabledan_assets()``.
        """
        if weights_path is None or str(weights_path) == "":
            from DanKS_v4.rl.env_v4 import resolve_fabledan_assets

            _, resolved_path = resolve_fabledan_assets(weights_path="", source_dir=source_dir)
        else:
            resolved_path = Path(weights_path).expanduser().resolve(strict=True)

        with np.load(resolved_path, allow_pickle=False) as archive:
            arrays = {k: np.array(archive[k], copy=True) for k in archive.files}

        model = cls(arrays)
        model.to(torch.device(device))
        model.eval()
        return model

    def _resolve_amp_dtype(
        self,
        device: torch.device,
        amp_dtype: torch.dtype | str | None,
    ) -> torch.dtype:
        if amp_dtype is None:
            req = "auto"
        elif isinstance(amp_dtype, torch.dtype):
            if amp_dtype == torch.float32:
                req = "float32"
            elif amp_dtype == torch.bfloat16:
                req = "bfloat16"
            elif amp_dtype == torch.float16:
                req = "float16"
            else:
                raise ValueError(
                    f"Unsupported amp_dtype {amp_dtype!r}; expected one of {_VALID_AMP_DTYPES}"
                )
        elif isinstance(amp_dtype, str):
            key = amp_dtype.strip().lower()
            if key == "auto":
                req = "auto"
            elif key in ("fp32", "float32"):
                req = "float32"
            elif key in ("bf16", "bfloat16"):
                req = "bfloat16"
            elif key in ("fp16", "float16"):
                req = "float16"
            else:
                raise ValueError(
                    f"Unsupported amp_dtype string {amp_dtype!r}; expected 'auto', 'fp32', 'bf16', or 'fp16'"
                )
        else:
            raise TypeError(
                f"amp_dtype must be torch.dtype, str, or None, got {type(amp_dtype).__name__}"
            )

        _, resolved_dtype, _ = resolve_amp_config(
            device,
            use_amp=(req != "float32"),
            requested_dtype=req,
        )
        return resolved_dtype

    def forward_context(
        self,
        tokens: Tensor,
        seq_lens: Tensor,
        *,
        amp_dtype: torch.dtype | str | None = None,
    ) -> Tensor:
        """Compute per-sequence context vectors ``[B, D]`` in float32.

        Args:
            tokens: ``[B, T_max]`` integer tensor (right-padded with 0 or any valid token ID).
            seq_lens: ``[B]`` integer tensor with valid sequence lengths in ``1 .. T_max``.
            amp_dtype: optional compute dtype override (``float32``, ``bfloat16``, ``float16``);
                defaults to ``select_amp_dtype(device)``.
        """
        if tokens.ndim != 2:
            raise ValueError(f"tokens must be 2-D [B, T_max], got shape {tuple(tokens.shape)}")
        bsz, t_max = int(tokens.shape[0]), int(tokens.shape[1])
        if seq_lens.ndim != 1 or int(seq_lens.shape[0]) != bsz:
            raise ValueError(
                f"seq_lens must be 1-D [{bsz}], got shape {tuple(seq_lens.shape)}"
            )

        device = self.token_emb.device
        if bsz == 0:
            return torch.empty((0, self.d_model), device=device, dtype=torch.float32)
        if t_max < 1 or t_max > self.max_seq:
            raise ValueError(
                f"tokens sequence width T_max={t_max} out of supported range [1, {self.max_seq}]"
            )

        compute_dtype = self._resolve_amp_dtype(device, amp_dtype)
        use_amp = compute_dtype != torch.float32
        dev_type = device.type

        seq_lens_i64 = (
            seq_lens
            if (seq_lens.dtype == torch.int64 and seq_lens.device == device)
            else seq_lens.to(device=device, dtype=torch.int64)
        )
        tokens_dev = tokens if tokens.device == device else tokens.to(device=device)
        if tokens_dev.dtype not in (torch.int64, torch.int32):
            tokens_dev = tokens_dev.to(torch.int64)

        attn_mask = _build_causal_padding_mask(seq_lens_i64, t_max)

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            x = F.embedding(tokens_dev, self.token_emb).float()  # [B, T_max, D]
            for blk in self.blocks:
                x = blk(
                    x,
                    attn_mask,
                    self.rope_cos,
                    self.rope_sin,
                    dev_type=dev_type,
                    compute_dtype=compute_dtype,
                    use_amp=use_amp,
                )
            x = _rms_norm(x, self.final_norm)
            batch_idx = torch.arange(bsz, device=device, dtype=torch.int64)
            last_pos = (seq_lens_i64 - 1).clamp(min=0, max=t_max - 1)
            return x[batch_idx, last_pos]

    def forward_q_values(
        self,
        tokens: Tensor,
        seq_lens: Tensor,
        flat_feats: Tensor,
        offsets: Tensor,
        *,
        amp_dtype: torch.dtype | str | None = None,
    ) -> Tensor:
        """Compute ragged CSR action Q-values ``[total_U]`` in float32.

        Args:
            tokens: ``[B, T_max]`` integer tensor.
            seq_lens: ``[B]`` integer tensor in ``1 .. T_max``.
            flat_feats: ``[total_U, 80]`` float32 candidate action feature matrix.
            offsets: ``[B + 1]`` int64 CSR offsets with ``offsets[0] == 0`` and ``offsets[-1] == total_U``.
            amp_dtype: optional compute dtype override; defaults to ``select_amp_dtype(device)``.
        """
        if tokens.ndim != 2:
            raise ValueError(f"tokens must be 2-D [B, T_max], got shape {tuple(tokens.shape)}")
        bsz = int(tokens.shape[0])
        if offsets.ndim != 1 or int(offsets.shape[0]) != bsz + 1:
            raise ValueError(
                f"offsets must be 1-D [{bsz + 1}], got shape {tuple(offsets.shape)}"
            )
        if flat_feats.ndim != 2 or int(flat_feats.shape[1]) != self.feat_dim:
            raise ValueError(
                f"flat_feats must be 2-D [total_U, {self.feat_dim}], got shape {tuple(flat_feats.shape)}"
            )

        device = self.token_emb.device
        total_u = int(flat_feats.shape[0])
        if bsz == 0 or total_u == 0:
            return torch.empty((0,), device=device, dtype=torch.float32)

        compute_dtype = self._resolve_amp_dtype(device, amp_dtype)
        use_amp = compute_dtype != torch.float32
        dev_type = device.type

        ctx = self.forward_context(tokens, seq_lens, amp_dtype=compute_dtype)  # [B, D] float32

        offsets_i64 = (
            offsets
            if (offsets.dtype == torch.int64 and offsets.device == device)
            else offsets.to(device=device, dtype=torch.int64)
        )
        seg_ids, _ = offsets_to_seg_ids(offsets_i64, total_n=total_u)
        ctx_exp = ctx.index_select(0, seg_ids)  # [total_U, D] float32

        feats_dev = (
            flat_feats
            if (flat_feats.device == device and flat_feats.dtype == torch.float32)
            else flat_feats.to(device=device, dtype=torch.float32)
        )

        with torch.amp.autocast(device_type=dev_type, enabled=False):
            with torch.amp.autocast(device_type=dev_type, dtype=compute_dtype, enabled=use_amp):
                hemb = self.hand_mlp(feats_dev)
                ctx_in = ctx_exp if ctx_exp.dtype == hemb.dtype else ctx_exp.to(hemb.dtype)
                q_h = torch.cat((ctx_in, hemb), dim=-1)
                for idx in range(self._q_head_last_idx):
                    q_h = self.q_head[idx](q_h)
            # Final scalar projection (1024 -> 1) runs in float32 to prevent 7-bit BF16
            # ULP quantization ties (~2e-3) between closely ranked candidate moves.
            q_out = self.q_head[self._q_head_last_idx](
                q_h if q_h.dtype == torch.float32 else q_h.float()
            )
            return q_out[:, 0].float()

    def forward(
        self,
        tokens: Tensor,
        seq_lens: Tensor,
        flat_feats: Tensor,
        offsets: Tensor,
        *,
        amp_dtype: torch.dtype | str | None = None,
    ) -> Tensor:
        return self.forward_q_values(
            tokens, seq_lens, flat_feats, offsets, amp_dtype=amp_dtype
        )

    @staticmethod
    def sample_top3_boltzmann_batched(
        flat_q: Tensor,
        offsets: Tensor,
        *,
        temperature: float | Tensor = 0.0,
        semantic_keys: (
            Sequence[tuple[Any, Any, int]]
            | Sequence[Sequence[tuple[Any, Any, int]]]
            | Tensor
            | None
        ) = None,
        top_k: int = 3,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        return sample_top3_boltzmann_batched(
            flat_q,
            offsets,
            temperature=temperature,
            semantic_keys=semantic_keys,
            top_k=top_k,
            generator=generator,
        )

    def select_actions(
        self,
        tokens: Tensor,
        seq_lens: Tensor,
        flat_feats: Tensor,
        offsets: Tensor,
        *,
        temperature: float | Tensor = 0.0,
        semantic_keys: (
            Sequence[tuple[Any, Any, int]]
            | Sequence[Sequence[tuple[Any, Any, int]]]
            | Tensor
            | None
        ) = None,
        top_k: int = 3,
        amp_dtype: torch.dtype | str | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Compute batched Q-values and sample local action indices ``(chosen_idx [B], flat_q [total_U])``."""
        flat_q = self.forward_q_values(
            tokens, seq_lens, flat_feats, offsets, amp_dtype=amp_dtype
        )
        chosen = sample_top3_boltzmann_batched(
            flat_q,
            offsets,
            temperature=temperature,
            semantic_keys=semantic_keys,
            top_k=top_k,
            generator=generator,
        )
        return chosen, flat_q


__all__ = [
    "BatchedTorchFableModel",
    "sample_top3_boltzmann_batched",
]
