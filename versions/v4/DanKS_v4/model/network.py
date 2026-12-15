"""DanKS v4.5-Full strictly O(N) pure-neural architecture, disjoint PrivilegedOracleCritic,
isolated PublicValueHead (V_pub), deployable actor-coupled 3x16+6 BeliefHead, GPU action feature
expansion, 64-step History Transformer, 2-round kind-balanced O(N) ActionSetInteraction, and
safe deploy checkpoint export.

Key architectural invariants:
  1. Strictly O(total_N) compute and memory on ragged CSR action tensors (ZERO max_N padding,
     ZERO O(N^2) action-action self-attention, ZERO inference-time search, ZERO NewRet).
  2. Zero-parameter GPUActionFeatureExpander reconstructs played_lvl, after_nat, after_lvl,
     rank/suit summaries, and unseen higher-card dominance directly in GPU SRAM (128 -> 326 dims)
     strictly in O(total_N).
  3. Public backbone (StateEncoder [CardConv + ResMLP + 64-step Transformer] + ActionEncoder +
     2-round O(N) Multi-Query & Kind-Balanced ActionSetInteraction + PolicyHead + linear V_pub +
     actor-coupled BeliefHead) is 100% parameter- and storage-disjoint from the training-only
     PrivilegedOracleCritic.
  4. When ``config.use_belief_in_actor=True`` (default v4.5-Full), calibrated detached belief
     probabilities are projected via a zero-initialized residual MLP into ``h_s_actor``;
     ``BeliefHead`` is retained in deploy checkpoints while ``oracle_critic.*`` is strictly
     stripped & rejected. When ``use_belief_in_actor=False``, both ``oracle_critic.*`` and
     ``belief_head.*`` are stripped & rejected (legacy mode).
  5. Hard ``N == 1`` short-circuit in ``act_single_step`` skips neural evaluation completely
     on forced single-action steps.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import tempfile
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from DanKS_v4.core.schema import (
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_PASS,
    ACTION_DIM,
    ACTION_KIND_DIM,
    ACTION_OFFSET_KIND_OH,
    ACTION_OFFSET_PLAYED_NAT,
    ACTION_OFFSET_RANK_LVL_OH,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_DIM,
    FULL_STATE_DIM,
    HIST_COL_IS_VALID_EVENT,
    HISTORY_DIM,
    HISTORY_LEN,
    LEVEL_PERMS,
    NUM_LEVELS,
    NUM_OPPONENT_BUCKETS,
    OPP_BUCKET_FABLEDAN,
    OPP_BUCKET_HCO_WINNER,
    OPP_BUCKET_PFSP_ANCHOR,
    OPP_BUCKET_PFSP_HIST,
    PARTNER_MODE_DIM,
    SCHEMA_VERSION,
    STATE_DIM,
    STATE_OFFSET_LEVEL_OH,
    STATE_OFFSET_MY_HAND_LVL,
    STATE_OFFSET_MY_HAND_NAT,
    STATE_OFFSET_PLAYED_OTHERS,
    STATE_OFFSET_UNSEEN_LVL,
    STATE_OFFSET_UNSEEN_NAT,
)
from DanKS_v4.rl.csr_ops import (
    offsets_to_seg_ids,
    segment_max,
    segment_mean,
    segment_sample,
    segment_softmax,
    segment_sum,
)

DEPLOY_CHECKPOINT_FORMAT: str = "danks_v4_deploy_v1"
_FORBIDDEN_DEPLOY_PREFIXES_LEGACY: tuple[str, ...] = ("oracle_critic.", "belief_head.")
_FORBIDDEN_DEPLOY_PREFIXES_ACTOR_BELIEF: tuple[str, ...] = ("oracle_critic.",)
_INTEGER_DTYPES: tuple[torch.dtype, ...] = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def forbidden_deploy_prefixes(config: ModelConfig | None = None) -> tuple[str, ...]:
    """Return state_dict key prefixes strictly forbidden in deploy checkpoints.

    - ``use_belief_in_actor=True`` (v4.5-Full default): ONLY ``("oracle_critic.",)`` is stripped.
    - ``use_belief_in_actor=False`` (legacy): BOTH ``("oracle_critic.", "belief_head.")`` are stripped.
    """
    if config is None or bool(config.use_belief_in_actor):
        return _FORBIDDEN_DEPLOY_PREFIXES_ACTOR_BELIEF
    return _FORBIDDEN_DEPLOY_PREFIXES_LEGACY


def _infer_forbidden_prefixes_from_sd(
    raw_sd: Mapping[str, Any],
    model_config: ModelConfig | None = None,
) -> tuple[str, ...]:
    if model_config is not None:
        return forbidden_deploy_prefixes(model_config)
    has_belief_actor = any(str(k).startswith("belief_actor_proj.") for k in raw_sd.keys())
    return (
        _FORBIDDEN_DEPLOY_PREFIXES_ACTOR_BELIEF
        if has_belief_actor
        else _FORBIDDEN_DEPLOY_PREFIXES_LEGACY
    )


# ---------------------------------------------------------------------------
# Configuration & Output Containers
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Serializable architecture configuration for :class:`DanKSv4Net`.

    Default dimensions instantiate **DanKS v4.5-Full** (~9.15M deployable params,
    ~2.09M pure per-action O(N) params, ~2.31M disjoint PrivilegedOracleCritic,
    ~11.46M grand total):
      - PublicStateEncoder (O(B), CardConv + 3xResMLP(512) + 64-step 2L Transformer): ~3.77M
      - ActionEncoder (326->256, 3xResMLP(256, 384), O(N)): ~0.68M
      - 2-Round O(N) ActionSetInteraction (FiLM + M=6 MultiQueryAttn + KindBal + RelCmp): ~3.65M
      - PolicyHead (2xResMLP(256, 384) -> 128 -> 1, O(N)): ~0.43M
      - BeliefHead (3x16+6, deployable) + zero-init belief_actor_proj: ~0.49M
      - PublicValueHead (V_pub, O(B)): ~0.13M
      - Deployable total: ~9.15M params (~34.9 MB fp32)
      - Training-only disjoint PrivilegedOracleCritic: ~2.31M params
      - Grand total: ~11.46M params

    Use :meth:`ModelConfig.compact` for a lightweight ~2.5M configuration in tiny tests.
    """

    schema_version: str = SCHEMA_VERSION
    arch_version: str = "v45"
    state_dim: int = STATE_DIM
    action_dim: int = ACTION_DIM
    full_state_dim: int = FULL_STATE_DIM
    history_len: int = HISTORY_LEN
    history_dim: int = HISTORY_DIM
    belief_seats: int = BELIEF_SEATS
    belief_cats: int = BELIEF_CATS
    belief_bomb_dim: int = BELIEF_BOMB_DIM
    num_partner_modes: int = PARTNER_MODE_DIM
    num_opponent_buckets: int = NUM_OPPONENT_BUCKETS

    # Architectural toggles
    use_belief_in_actor: bool = True
    use_card_conv: bool = True
    history_encoder_type: str = "transformer"  # "transformer" or "gru"

    # Shared public state width O(B) & per-action stream width O(N)
    d_model: int = 384
    d_action: int = 256

    # Public StateEncoder (O(B))
    state_hidden_dim: int = 512
    state_res_hidden_dim: int = 512
    state_num_res_blocks: int = 3
    card_conv_channels: int = 64
    card_out_dim: int = 256
    history_d_model: int = 192
    history_num_layers: int = 2
    history_num_heads: int = 6
    history_ff_dim: int = 384
    history_gru_hidden: int = 192  # used when history_encoder_type == "gru"

    # ActionEncoder + strictly O(N) Interaction + PolicyHead
    action_num_res_blocks: int = 3
    action_res_hidden_dim: int = 384
    film_hidden_dim: int = 384
    attn_num_heads: int = 4  # used in legacy SingleQueryAttnPool (arch_version == "v4")
    num_inducing_queries: int = 6  # M=6 multi-query O(M*N) attention
    interaction_rounds: int = 2
    ctx_hidden_dim: int = 384
    policy_res_blocks: int = 2
    policy_res_hidden_dim: int = 384
    policy_head_hidden: int = 128

    # PublicValueHead V_pub
    v_pub_hidden_1: int = 256
    v_pub_hidden_2: int = 128

    # BeliefHead (deployable when use_belief_in_actor=True, training-only when False)
    belief_hidden_dim: int = 384

    # Training-only completely disjoint PrivilegedOracleCritic
    oracle_partner_emb_dim: int = 32
    oracle_gru_hidden: int = 192
    oracle_hidden_dim: int = 512
    oracle_res_hidden_dim: int = 512
    oracle_num_res_blocks: int = 3
    oracle_head_hidden: int = 256

    def __post_init__(self) -> None:
        self.use_belief_in_actor = bool(self.use_belief_in_actor)
        self.use_card_conv = bool(self.use_card_conv)
        if self.arch_version not in ("v45", "v4"):
            raise ValueError(
                f"ModelConfig.arch_version must be 'v45' or 'v4', got {self.arch_version!r}"
            )
        if self.history_encoder_type not in ("transformer", "gru"):
            raise ValueError(
                "ModelConfig.history_encoder_type must be 'transformer' or 'gru', "
                f"got {self.history_encoder_type!r}"
            )

        positive_fields = (
            "state_dim",
            "action_dim",
            "full_state_dim",
            "history_len",
            "history_dim",
            "belief_seats",
            "belief_cats",
            "belief_bomb_dim",
            "num_partner_modes",
            "num_opponent_buckets",
            "d_model",
            "d_action",
            "state_hidden_dim",
            "state_res_hidden_dim",
            "card_conv_channels",
            "card_out_dim",
            "history_d_model",
            "history_num_layers",
            "history_num_heads",
            "history_ff_dim",
            "history_gru_hidden",
            "action_res_hidden_dim",
            "film_hidden_dim",
            "attn_num_heads",
            "num_inducing_queries",
            "interaction_rounds",
            "ctx_hidden_dim",
            "policy_res_hidden_dim",
            "policy_head_hidden",
            "v_pub_hidden_1",
            "v_pub_hidden_2",
            "belief_hidden_dim",
            "oracle_partner_emb_dim",
            "oracle_gru_hidden",
            "oracle_hidden_dim",
            "oracle_res_hidden_dim",
            "oracle_head_hidden",
        )
        for name in positive_fields:
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"ModelConfig.{name} must be > 0, got {getattr(self, name)!r}")
        for name in (
            "state_num_res_blocks",
            "action_num_res_blocks",
            "policy_res_blocks",
            "oracle_num_res_blocks",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"ModelConfig.{name} must be >= 0, got {getattr(self, name)!r}")
        if self.d_action % self.attn_num_heads != 0:
            raise ValueError(
                f"d_action ({self.d_action}) must be divisible by attn_num_heads ({self.attn_num_heads})"
            )
        if self.history_encoder_type == "transformer" and self.history_d_model % self.history_num_heads != 0:
            raise ValueError(
                f"history_d_model ({self.history_d_model}) must be divisible by "
                f"history_num_heads ({self.history_num_heads})"
            )

    @classmethod
    def compact(cls) -> ModelConfig:
        """Return a lightweight ~2.5M deployable v4.5 configuration for fast tests."""
        return cls(
            arch_version="v45",
            use_belief_in_actor=True,
            use_card_conv=True,
            history_encoder_type="transformer",
            d_model=256,
            d_action=128,
            state_hidden_dim=384,
            state_res_hidden_dim=384,
            state_num_res_blocks=2,
            card_conv_channels=32,
            card_out_dim=128,
            history_d_model=128,
            history_num_layers=1,
            history_num_heads=4,
            history_ff_dim=256,
            history_gru_hidden=128,
            action_num_res_blocks=1,
            action_res_hidden_dim=192,
            film_hidden_dim=256,
            attn_num_heads=4,
            num_inducing_queries=4,
            interaction_rounds=1,
            ctx_hidden_dim=256,
            policy_res_blocks=1,
            policy_res_hidden_dim=192,
            policy_head_hidden=64,
            v_pub_hidden_1=128,
            v_pub_hidden_2=64,
            belief_hidden_dim=256,
            oracle_partner_emb_dim=32,
            oracle_gru_hidden=128,
            oracle_hidden_dim=384,
            oracle_res_hidden_dim=384,
            oracle_num_res_blocks=2,
            oracle_head_hidden=128,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain Python dict (PyTorch ``weights_only=True`` safe)."""
        raw = asdict(self)
        out: dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, bool):
                out[k] = bool(v)
            elif isinstance(v, str):
                out[k] = str(v)
            else:
                out[k] = int(v)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        """Reconstruct a :class:`ModelConfig` from a serialized dictionary."""
        valid_keys = set(cls.__dataclass_fields__.keys())
        unknown = set(data.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown ModelConfig keys: {sorted(unknown)}")
        return cls(**dict(data))


@dataclass
class PublicForwardOutput:
    """Outputs from the public actor / public value / belief forward pass."""

    flat_logits: Tensor                        # [total_N]
    v_pub: Tensor                              # [B]
    state_emb: Tensor                          # [B, d_model]
    belief_dist_logits: Tensor | None = None   # [B, 3, 16]
    belief_bomb_logits: Tensor | None = None   # [B, 6]


@dataclass
class FullForwardOutput(PublicForwardOutput):
    """Combined outputs including optional disjoint ``PrivilegedOracleCritic`` prediction."""

    oracle_value: Tensor | None = None         # [B]


class SingleStepAction(NamedTuple):
    """Result of single-step inference (supports both attribute access and 4-tuple unpacking)."""

    chosen_idx: int
    logp: float
    v_pub: float | None
    skipped_nn: bool


# ---------------------------------------------------------------------------
# Initialization Helpers & Reusable Pre-Norm Residual Block
# ---------------------------------------------------------------------------


def _init_linear(layer: nn.Linear, gain: float) -> None:
    if gain == 0.0:
        nn.init.zeros_(layer.weight)
    else:
        nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def _init_conv1d(layer: nn.Conv1d, gain: float) -> None:
    nn.init.orthogonal_(layer.weight, gain=gain)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


def _init_gru(gru: nn.GRU) -> None:
    for name, param in gru.named_parameters():
        if name.startswith("weight_ih"):
            nn.init.xavier_uniform_(param)
        elif name.startswith("weight_hh"):
            nn.init.orthogonal_(param)
        elif name.startswith("bias"):
            nn.init.zeros_(param)


def _init_layernorm(norm: nn.LayerNorm) -> None:
    if norm.weight is not None:
        nn.init.ones_(norm.weight)
    if norm.bias is not None:
        nn.init.zeros_(norm.bias)


class ResMLPBlock(nn.Module):
    """Pre-LayerNorm SiLU residual MLP block (zero cross-batch dependency)."""

    def __init__(self, dim: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        h = int(hidden_dim) if hidden_dim is not None else int(dim)
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, h)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(h, dim)

        _init_layernorm(self.norm)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        _init_linear(self.fc2, gain=1.0 / math.sqrt(2.0))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.fc2(self.act(self.fc1(self.norm(x))))


# ---------------------------------------------------------------------------
# Zero-Parameter O(total_N) GPU Action Feature Expander (128 -> 326 dims)
# ---------------------------------------------------------------------------


class GPUActionFeatureExpander(nn.Module):
    """Zero-parameter strictly O(total_N) on-device action feature expander (128 -> 326 dims).

    Reconstructs ``played_lvl (54)``, ``after_nat (54)``, ``after_lvl (54)``,
    ``after_rank_lvl (15)``, ``played_rank_lvl (15)``, ``after_suit_cnt (4)``,
    ``higher_unseen_norm (1)``, and ``is_highest_unseen_nonbomb (1)`` directly from
    ``(state_vec, flat_actions, seg_ids)`` with zero CPU-GPU bandwidth cost and
    non-persistent constant buffers (never saved into ``state_dict``).
    """

    EXTRA_DIM: int = CARD_DIM * 3 + 15 + 15 + 4 + 1 + 1  # 198

    level_perms: Tensor
    upper_tri_15: Tensor

    def __init__(self, action_dim: int = ACTION_DIM) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.expanded_dim = self.action_dim + self.EXTRA_DIM
        self.register_buffer(
            "level_perms",
            torch.from_numpy(LEVEL_PERMS.copy()).long(),
            persistent=False,
        )
        self.register_buffer(
            "upper_tri_15",
            torch.triu(torch.ones(15, 15, dtype=torch.float32), diagonal=1),
            persistent=False,
        )

    def forward(
        self,
        state_vec: Tensor,
        flat_actions: Tensor,
        seg_ids: Tensor | None = None,
        action_offsets: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(state_vec.shape[0])
        total_n = int(flat_actions.shape[0])
        if batch_size == 0 or total_n == 0:
            return flat_actions.new_empty((total_n, self.expanded_dim))

        out_dtype = flat_actions.dtype
        state_w = state_vec if state_vec.dtype == out_dtype else state_vec.to(dtype=out_dtype)

        my_hand_nat = state_w[:, STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + CARD_DIM]  # [B, 54]
        unseen_lvl = state_vec[:, STATE_OFFSET_UNSEEN_LVL : STATE_OFFSET_UNSEEN_LVL + CARD_DIM]   # [B, 54]
        lvl_idx = state_vec[:, STATE_OFFSET_LEVEL_OH : STATE_OFFSET_LEVEL_OH + NUM_LEVELS].argmax(dim=-1)  # [B]

        played_nat = flat_actions[:, ACTION_OFFSET_PLAYED_NAT : ACTION_OFFSET_PLAYED_NAT + CARD_DIM]  # [total_N, 54]

        # Exact unseen higher-card counts in float32: higher_unseen[b, r] = sum_{k > r} unseen_rank_raw[b, k].
        unseen_f = unseen_lvl.float()
        unseen_rank_raw = torch.cat(
            [
                unseen_f[:, :52].view(batch_size, 4, 13).sum(dim=1) * 2.0,
                unseen_f[:, 52:54] * 2.0,
            ],
            dim=-1,
        )  # [B, 15]
        higher_unseen_by_state = torch.matmul(unseen_rank_raw, self.upper_tri_15.transpose(0, 1))  # [B, 15]
        rank_oh_15 = flat_actions[:, ACTION_OFFSET_RANK_LVL_OH : ACTION_OFFSET_RANK_LVL_OH + 15].float()

        if batch_size == 1:
            # Zero-copy broadcast fast path (bit-exact with batched gather path).
            after_nat = (my_hand_nat - played_nat).clamp(min=0.0, max=1.0)
            perm_1 = self.level_perms[lvl_idx[0]]  # [54]
            played_lvl = played_nat.index_select(1, perm_1)
            after_lvl = after_nat.index_select(1, perm_1)
            higher_unseen_cnt = (higher_unseen_by_state * rank_oh_15).sum(dim=-1, keepdim=True)
        else:
            if seg_ids is None:
                if action_offsets is None:
                    raise ValueError("Either seg_ids or action_offsets must be provided when batch_size > 1")
                seg_ids, _ = offsets_to_seg_ids(action_offsets, total_n=total_n)
            after_nat = (my_hand_nat[seg_ids] - played_nat).clamp(min=0.0, max=1.0)
            perms_n = self.level_perms[lvl_idx[seg_ids]]  # [total_N, 54]
            played_lvl = torch.gather(played_nat, 1, perms_n)
            after_lvl = torch.gather(after_nat, 1, perms_n)
            higher_unseen_cnt = (higher_unseen_by_state[seg_ids] * rank_oh_15).sum(dim=-1, keepdim=True)

        after_52 = after_lvl[:, :52].view(total_n, 4, 13)
        played_52 = played_lvl[:, :52].view(total_n, 4, 13)

        after_rank_lvl = torch.cat([after_52.sum(dim=1) * 0.25, after_lvl[:, 52:54]], dim=-1)    # [total_N, 15]
        played_rank_lvl = torch.cat([played_52.sum(dim=1) * 0.25, played_lvl[:, 52:54]], dim=-1)  # [total_N, 15]
        after_suit_cnt = after_52.sum(dim=2) * (2.0 / 13.0)                                        # [total_N, 4]

        higher_unseen_norm = (higher_unseen_cnt / 16.0).clamp(min=0.0, max=2.0).to(dtype=out_dtype)
        is_pass = flat_actions[:, ACTION_COL_IS_PASS : ACTION_COL_IS_PASS + 1]
        is_bomb = flat_actions[:, ACTION_COL_IS_BOMB_FAMILY : ACTION_COL_IS_BOMB_FAMILY + 1]
        is_highest_unseen_nonbomb = (
            (1.0 - is_pass) * (1.0 - is_bomb) * (higher_unseen_cnt < 0.5).to(dtype=out_dtype)
        )

        return torch.cat(
            [
                flat_actions,
                played_lvl,
                after_nat,
                after_lvl,
                after_rank_lvl,
                played_rank_lvl,
                after_suit_cnt,
                higher_unseen_norm,
                is_highest_unseen_nonbomb,
            ],
            dim=-1,
        )


# ---------------------------------------------------------------------------
# 64-Step NaN-Proof Pre-LN History Transformer Encoder (O(B))
# ---------------------------------------------------------------------------


class _HistoryTransformerBlock(nn.Module):
    """Pre-LN Transformer Encoder block using explicit SDPA with safe padding masks."""

    def __init__(self, d_model: int, num_heads: int, ff_dim: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads

        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.proj = nn.Linear(self.d_model, self.d_model)

        self.norm2 = nn.LayerNorm(self.d_model)
        self.ff1 = nn.Linear(self.d_model, int(ff_dim))
        self.ff_act = nn.SiLU()
        self.ff2 = nn.Linear(int(ff_dim), self.d_model)

        _init_layernorm(self.norm1)
        _init_linear(self.qkv, gain=1.0)
        _init_linear(self.proj, gain=1.0 / math.sqrt(2.0))
        _init_layernorm(self.norm2)
        _init_linear(self.ff1, gain=math.sqrt(2.0))
        _init_linear(self.ff2, gain=1.0 / math.sqrt(2.0))

    def forward(self, x: Tensor, attn_mask: Tensor) -> Tensor:
        batch_size, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, L, d_h]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)
        x = x + self.proj(attn_out)
        x = x + self.ff2(self.ff_act(self.ff1(self.norm2(x))))
        return x


class HistoryTransformerEncoder(nn.Module):
    """NaN-proof 64-step Pre-LN Transformer history encoder ``[B, 64, 38] -> [B, history_d_model]``.

    Guards turn-0 all-zero padded histories (``is_valid_event == 0`` for all 64 rows) by allowing
    the final slot to attend to itself during self-attention and multiplying the final readout
    by ``has_any`` so turn-0 produces exact ``0.0`` embedding and clean finite gradients.
    """

    _pos_idx: Tensor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.history_len = int(config.history_len)
        self.history_dim = int(config.history_dim)
        self.d_model = int(config.history_d_model)

        self.in_proj = nn.Linear(self.history_dim, self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.pos_emb = nn.Parameter(torch.empty(1, self.history_len, self.d_model))

        self.layers = nn.ModuleList(
            [
                _HistoryTransformerBlock(
                    d_model=self.d_model,
                    num_heads=config.history_num_heads,
                    ff_dim=config.history_ff_dim,
                )
                for _ in range(config.history_num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.readout_proj = nn.Linear(2 * self.d_model, self.d_model)
        self.readout_norm = nn.LayerNorm(self.d_model)

        self.register_buffer(
            "_pos_idx",
            torch.arange(self.history_len, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

        _init_linear(self.in_proj, gain=1.0)
        _init_layernorm(self.in_norm)
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        _init_layernorm(self.final_norm)
        _init_linear(self.readout_proj, gain=1.0)
        _init_layernorm(self.readout_norm)

    def forward(self, history_seq: Tensor) -> Tensor:
        batch_size = int(history_seq.shape[0])
        if batch_size == 0:
            return history_seq.new_empty((0, self.d_model))

        valid = history_seq[:, :, HIST_COL_IS_VALID_EVENT] > 0.5  # [B, L]
        has_any = valid.any(dim=1, keepdim=True)  # [B, 1]

        # HARD NaN-PROOF GUARD: ensure at least 1 attendable key token per row (last slot on turn 0).
        last_fallback = torch.zeros_like(valid)
        last_fallback[:, -1] = ~has_any.squeeze(1)
        safe_valid = valid | last_fallback  # [B, L]

        # Broadcast key mask [B, 1, 1, L] -> safe with F.scaled_dot_product_attention on CPU & CUDA.
        attn_mask = safe_valid.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L] bool

        x = self.in_norm(self.in_proj(history_seq)) + self.pos_emb.to(dtype=history_seq.dtype)
        for layer in self.layers:
            x = layer(x, attn_mask)
        x = self.final_norm(x)

        valid_f = valid.to(dtype=x.dtype).unsqueeze(-1)  # [B, L, 1]
        valid_cnt = valid_f.sum(dim=1).clamp(min=1.0)    # [B, 1]
        mean_pool = (x * valid_f).sum(dim=1) / valid_cnt  # [B, d_model]

        # Right-aligned history puts the latest valid event at L-1; gather handles arbitrary valid layouts too.
        last_idx = torch.where(valid, self._pos_idx, -1).amax(dim=1).clamp(min=0)
        last_tok = torch.gather(
            x,
            1,
            last_idx.view(batch_size, 1, 1).expand(batch_size, 1, self.d_model),
        ).squeeze(1)

        pooled = self.readout_norm(self.readout_proj(torch.cat([mean_pool, last_tok], dim=-1)))
        return pooled * has_any.to(dtype=pooled.dtype)


# ---------------------------------------------------------------------------
# Public Modules (Deployable Actor Backbone + PublicValueHead)
# ---------------------------------------------------------------------------


class PublicStateEncoder(nn.Module):
    """Encodes public state ``[B, 582]`` + 64-step history ``[B, 64, 38]`` -> ``h_s [B, d_model]``.

    Combines three strictly O(B) branches:
      1. Flat state ResMLP trunk (``582 -> 512 -> 3xResMLPBlock``)
      2. Structured 4x13 rank-suit 1D Conv branch (7 card planes x 4 suits = 28 channels across 13 ranks)
      3. 64-step Pre-LN History Transformer (or GRU when ``history_encoder_type == 'gru'``)
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        s_h = config.state_hidden_dim
        d = config.d_model

        # Branch 1: Flat state ResMLP
        self.state_in = nn.Linear(config.state_dim, s_h)
        self.state_in_norm = nn.LayerNorm(s_h)
        self.state_act = nn.SiLU()
        self.state_blocks = nn.ModuleList(
            [ResMLPBlock(s_h, config.state_res_hidden_dim) for _ in range(config.state_num_res_blocks)]
        )
        _init_linear(self.state_in, gain=math.sqrt(2.0))
        _init_layernorm(self.state_in_norm)

        # Branch 2: Structured 4x13 rank-suit 1D convolution over 7 card planes (28 channels x 13 ranks)
        self.use_card_conv = bool(config.use_card_conv)
        if self.use_card_conv:
            c = int(config.card_conv_channels)
            c_out = int(config.card_out_dim)
            self.card_conv1 = nn.Conv1d(28, c, kernel_size=3, padding=1)
            self.card_act1 = nn.SiLU()
            self.card_conv2 = nn.Conv1d(c, c, kernel_size=5, padding=2)
            self.card_act2 = nn.SiLU()
            self.card_proj = nn.Linear(c * NUM_LEVELS, c_out)
            self.card_norm = nn.LayerNorm(c_out)
            self.card_out_act = nn.SiLU()
            _init_conv1d(self.card_conv1, gain=math.sqrt(2.0))
            _init_conv1d(self.card_conv2, gain=math.sqrt(2.0))
            _init_linear(self.card_proj, gain=math.sqrt(2.0))
            _init_layernorm(self.card_norm)
            card_dim = c_out
        else:
            card_dim = 0

        # Branch 3: History encoder (64-step Transformer or legacy GRU)
        self.history_encoder_type = str(config.history_encoder_type)
        if self.history_encoder_type == "transformer":
            self.history_encoder: HistoryTransformerEncoder | None = HistoryTransformerEncoder(config)
            self.history_gru: nn.GRU | None = None
            self.history_norm: nn.LayerNorm | None = None
            hist_out_dim = int(config.history_d_model)
        else:
            g_h = int(config.history_gru_hidden)
            self.history_encoder = None
            self.history_gru = nn.GRU(
                input_size=config.history_dim,
                hidden_size=g_h,
                num_layers=1,
                batch_first=True,
            )
            self.history_norm = nn.LayerNorm(g_h)
            _init_gru(self.history_gru)
            _init_layernorm(self.history_norm)
            hist_out_dim = g_h

        # Fusion trunk
        fuse_in_dim = s_h + card_dim + hist_out_dim
        self.fuse_proj = nn.Linear(fuse_in_dim, d)
        self.fuse_norm = nn.LayerNorm(d)
        self.fuse_act = nn.SiLU()
        num_fuse_blocks = 2 if config.arch_version == "v45" else 1
        self.fuse_blocks = nn.ModuleList([ResMLPBlock(d, d) for _ in range(num_fuse_blocks)])

        _init_linear(self.fuse_proj, gain=math.sqrt(2.0))
        _init_layernorm(self.fuse_norm)

    def _encode_card_grid(self, state_vec: Tensor) -> Tensor:
        b = int(state_vec.shape[0])
        p0 = state_vec[:, STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + 52].view(b, 4, 13)
        p1 = state_vec[:, STATE_OFFSET_MY_HAND_LVL : STATE_OFFSET_MY_HAND_LVL + 52].view(b, 4, 13)
        p2 = state_vec[:, STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + 52].view(b, 4, 13)
        p3 = state_vec[:, STATE_OFFSET_UNSEEN_LVL : STATE_OFFSET_UNSEEN_LVL + 52].view(b, 4, 13)
        po = STATE_OFFSET_PLAYED_OTHERS
        p4 = state_vec[:, po : po + 52].view(b, 4, 13)
        p5 = state_vec[:, po + CARD_DIM : po + CARD_DIM + 52].view(b, 4, 13)
        p6 = state_vec[:, po + 2 * CARD_DIM : po + 2 * CARD_DIM + 52].view(b, 4, 13)

        grid = torch.cat([p0, p1, p2, p3, p4, p5, p6], dim=1)  # [B, 28, 13]
        h = self.card_act1(self.card_conv1(grid))
        h = self.card_act2(self.card_conv2(h))
        return self.card_out_act(self.card_norm(self.card_proj(h.flatten(1))))

    def forward(self, state_vec: Tensor, history_seq: Tensor) -> Tensor:
        batch_size = int(state_vec.shape[0])
        if batch_size == 0:
            return state_vec.new_empty((0, self.config.d_model))

        x = self.state_act(self.state_in_norm(self.state_in(state_vec)))
        for block in self.state_blocks:
            x = block(x)

        if self.history_encoder is not None:
            h_hist = self.history_encoder(history_seq)
        else:
            assert self.history_gru is not None and self.history_norm is not None
            _, h_n = self.history_gru(history_seq)
            h_hist = self.history_norm(h_n[-1])

        if self.use_card_conv:
            h_card = self._encode_card_grid(state_vec)
            cat_feat = torch.cat([x, h_card, h_hist], dim=-1)
        else:
            cat_feat = torch.cat([x, h_hist], dim=-1)

        fused = self.fuse_act(self.fuse_norm(self.fuse_proj(cat_feat)))
        for block in self.fuse_blocks:
            fused = block(fused)
        return fused


class ActionEncoder(nn.Module):
    """Per-action encoder mapping GPU-expanded CSR actions ``[total_N, 326]`` -> ``h_a [total_N, d_action]``."""

    def __init__(self, config: ModelConfig, *, in_dim: int | None = None) -> None:
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim) if in_dim is not None else (config.action_dim + GPUActionFeatureExpander.EXTRA_DIM)
        d_a = config.d_action
        res_h = config.action_res_hidden_dim if config.arch_version == "v45" else d_a

        self.in_proj = nn.Linear(self.in_dim, d_a)
        self.in_norm = nn.LayerNorm(d_a)
        self.in_act = nn.SiLU()
        self.blocks = nn.ModuleList([ResMLPBlock(d_a, res_h) for _ in range(config.action_num_res_blocks)])

        _init_linear(self.in_proj, gain=math.sqrt(2.0))
        _init_layernorm(self.in_norm)

    def forward(self, expanded_actions: Tensor) -> Tensor:
        if expanded_actions.shape[0] == 0:
            return expanded_actions.new_empty((0, self.config.d_action))
        x = self.in_act(self.in_norm(self.in_proj(expanded_actions)))
        for block in self.blocks:
            x = block(x)
        return x


class SingleQueryAttnPool(nn.Module):
    """Legacy strictly O(total_N) multi-head single-query attention pooling over ragged CSR action sets."""

    def __init__(self, d_state: int, d_action: int, num_heads: int) -> None:
        super().__init__()
        if d_action % num_heads != 0:
            raise ValueError(f"d_action ({d_action}) must be divisible by num_heads ({num_heads})")
        self.d_state = int(d_state)
        self.d_action = int(d_action)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_action // self.num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(self.d_state, self.d_action)
        self.kv_proj = nn.Linear(self.d_action, 2 * self.d_action)
        self.out_proj = nn.Linear(self.d_action, self.d_action)

        _init_linear(self.q_proj, gain=1.0)
        _init_linear(self.kv_proj, gain=1.0)
        _init_linear(self.out_proj, gain=1.0)

    def forward(
        self,
        h_s: Tensor,
        u: Tensor,
        action_offsets: Tensor,
        seg_ids: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(h_s.shape[0])
        total_n = int(u.shape[0])
        if batch_size == 0:
            if total_n != 0:
                raise ValueError(
                    f"SingleQueryAttnPool received batch_size=0 with non-empty u (total_N={total_n})"
                )
            return h_s.new_zeros((0, self.d_action))
        if total_n == 0:
            raise ValueError(
                f"SingleQueryAttnPool received batch_size={batch_size} > 0 with empty u (total_N=0)"
            )

        q = self.q_proj(h_s).view(batch_size, self.num_heads, self.head_dim)
        k, v = self.kv_proj(u).chunk(2, dim=-1)
        k = k.view(total_n, self.num_heads, self.head_dim)
        v = v.view(total_n, self.num_heads, self.head_dim)

        proj_dtype = q.dtype
        use_fp32_attn = proj_dtype in (torch.float16, torch.bfloat16)
        q_w = q.float() if use_fp32_attn else q
        k_w = k.float() if use_fp32_attn else k
        v_w = v.float() if use_fp32_attn else v

        if batch_size == 1 and not torch.is_grad_enabled():
            attn_scores = (q_w * k_w).sum(dim=-1) * self.scale
            attn_weights = torch.softmax(attn_scores, dim=0)
            pooled_w = (attn_weights.unsqueeze(-1) * v_w).sum(dim=0, keepdim=True).reshape(1, self.d_action)
            return self.out_proj(pooled_w.to(dtype=proj_dtype))

        if seg_ids is None:
            seg_ids, _ = offsets_to_seg_ids(action_offsets, total_n=total_n)

        attn_scores = (q_w[seg_ids] * k_w).sum(dim=-1) * self.scale
        attn_weights = segment_softmax(attn_scores, action_offsets)
        pooled_w = segment_sum(attn_weights.unsqueeze(-1) * v_w, seg_ids, batch_size).reshape(
            batch_size, self.d_action
        )
        return self.out_proj(pooled_w.to(dtype=proj_dtype))


class MultiQueryAttnPool(nn.Module):
    """Strictly O(M * total_N) state-conditioned multi-query attention pooling (M=6 inducing queries).

    Generates M state-conditioned queries ``Q(h_s) [B, M, d_attn]`` and projects each action once
    into compact shared ``(K, V) [total_N, d_attn]``, computing M independent segment softmax pools
    in linear O(M * total_N) time & memory (ZERO O(N^2) action-action attention!).
    """

    def __init__(
        self,
        d_state: int,
        d_action: int,
        num_queries: int = 6,
        query_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.d_state = int(d_state)
        self.d_action = int(d_action)
        self.num_queries = int(num_queries)
        self.query_dim = int(query_dim) if query_dim is not None else min(64, max(16, self.d_action))
        self.scale = self.query_dim ** -0.5

        q_total = self.num_queries * self.query_dim
        # O(B) state-conditioned multi-query generator
        self.q_proj = nn.Linear(self.d_state, q_total)
        # O(total_N) compact fused KV projection
        self.kv_proj = nn.Linear(self.d_action, 2 * self.query_dim)
        # O(B) pooled output projection
        self.out_proj = nn.Linear(q_total, self.d_action)

        _init_linear(self.q_proj, gain=1.0)
        _init_linear(self.kv_proj, gain=1.0)
        _init_linear(self.out_proj, gain=1.0)

    def forward(
        self,
        h_s: Tensor,
        u: Tensor,
        action_offsets: Tensor,
        seg_ids: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(h_s.shape[0])
        total_n = int(u.shape[0])
        if batch_size == 0:
            if total_n != 0:
                raise ValueError(
                    f"MultiQueryAttnPool received batch_size=0 with non-empty u (total_N={total_n})"
                )
            return h_s.new_zeros((0, self.d_action))
        if total_n == 0:
            raise ValueError(
                f"MultiQueryAttnPool received batch_size={batch_size} > 0 with empty u (total_N=0)"
            )

        q = self.q_proj(h_s).view(batch_size, self.num_queries, self.query_dim)
        k, v = self.kv_proj(u).chunk(2, dim=-1)  # [total_N, query_dim] each

        proj_dtype = q.dtype
        use_fp32_attn = proj_dtype in (torch.float16, torch.bfloat16)
        q_w = q.float() if use_fp32_attn else q
        k_w = k.float() if use_fp32_attn else k
        v_w = v.float() if use_fp32_attn else v

        q_total = self.num_queries * self.query_dim

        # Single-step no-grad fast path: exact zero-copy math matching batched path.
        if batch_size == 1 and not torch.is_grad_enabled():
            attn_scores = (q_w * k_w.unsqueeze(1)).sum(dim=-1) * self.scale  # [N, M]
            attn_weights = torch.softmax(attn_scores, dim=0)                 # [N, M]
            pooled_w = torch.matmul(attn_weights.transpose(0, 1), v_w).reshape(1, q_total)
            return self.out_proj(pooled_w.to(dtype=proj_dtype))

        if seg_ids is None:
            seg_ids, _ = offsets_to_seg_ids(action_offsets, total_n=total_n)

        attn_scores = (q_w[seg_ids] * k_w.unsqueeze(1)).sum(dim=-1) * self.scale  # [total_N, M]
        attn_weights = segment_softmax(attn_scores, action_offsets)               # [total_N, M]
        pooled_w = segment_sum(
            attn_weights.unsqueeze(-1) * v_w.unsqueeze(1), seg_ids, batch_size
        ).reshape(batch_size, q_total)
        return self.out_proj(pooled_w.to(dtype=proj_dtype))


def _kind_balanced_pool(
    u: Tensor,
    seg_ids: Tensor | None,
    batch_size: int,
    kind_idx: Tensor | None,
) -> Tensor:
    """Strictly O(total_N) cardinality-invariant per-kind max-then-mean pooling.

    For each decision step ``b``, computes ``max_{i in (b, k)} u_i`` over every action kind ``k``
    present in step ``b``, then averages strictly across present kinds (zero cardinality bias
    when 1 PASS competes with 80 bomb/straight variants).
    """
    total_n, d_a = int(u.shape[0]), int(u.shape[1])
    if kind_idx is None:
        # Fallback when invoked directly without kind_idx (reduces cleanly to segment max).
        if batch_size == 1:
            return u.amax(dim=0, keepdim=True)
        assert seg_ids is not None
        return segment_max(u, seg_ids, batch_size)

    out_dtype = u.dtype
    u_w = u.float() if out_dtype in (torch.float16, torch.bfloat16) else u
    num_kinds = ACTION_KIND_DIM

    if batch_size == 1:
        combined = kind_idx  # [total_N] in 0..10
        num_slots = num_kinds
    else:
        assert seg_ids is not None
        combined = seg_ids * num_kinds + kind_idx  # [total_N] in 0..B*11-1
        num_slots = batch_size * num_kinds

    counts = torch.zeros((num_slots,), dtype=torch.int32, device=u.device)
    counts.scatter_add_(0, combined, torch.ones((total_n,), dtype=torch.int32, device=u.device))
    present = (counts > 0).view(batch_size, num_kinds)  # [B, 11]

    kind_max = u_w.new_zeros((num_slots, d_a)).scatter_reduce(
        0,
        combined.unsqueeze(-1).expand(-1, d_a),
        u_w,
        reduce="amax",
        include_self=False,
    ).view(batch_size, num_kinds, d_a)

    present_f = present.to(dtype=u_w.dtype)
    num_present = present_f.sum(dim=1, keepdim=True).clamp(min=1.0)  # [B, 1]
    pooled = (kind_max * present_f.unsqueeze(-1)).sum(dim=1) / num_present  # [B, d_a]
    return pooled.to(dtype=out_dtype)


class ActionSetInteractionRound(nn.Module):
    """One strictly O(total_N) interaction round: FiLM + [Mean, Max, KindBal, MultiQueryAttn] + RelCmp."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d_s = config.d_model
        d_a = config.d_action

        # O(B) State FiLM generator
        self.film_fc1 = nn.Linear(d_s, config.film_hidden_dim)
        self.film_act = nn.SiLU()
        self.film_fc2 = nn.Linear(config.film_hidden_dim, 2 * d_a)
        self.film_norm = nn.LayerNorm(d_a)

        # O(M * total_N) multi-query attention pooling
        self.attn_pool = MultiQueryAttnPool(
            d_state=d_s,
            d_action=d_a,
            num_queries=config.num_inducing_queries,
        )

        # O(B) global context fusion: [pool_mean, pool_max, pool_kind_bal, pool_multi_attn, h_s]
        ctx_in_dim = 4 * d_a + d_s
        self.ctx_norm = nn.LayerNorm(ctx_in_dim)
        self.ctx_fc1 = nn.Linear(ctx_in_dim, config.ctx_hidden_dim)
        self.ctx_act = nn.SiLU()
        self.ctx_fc2 = nn.Linear(config.ctx_hidden_dim, 2 * d_a)

        # O(total_N) explicit relative comparison projection + post ResMLPBlock
        self.rel_proj = nn.Linear(4 * d_a, d_a)
        self.rel_norm = nn.LayerNorm(d_a)
        self.post_block = ResMLPBlock(d_a, config.action_res_hidden_dim)

        _init_linear(self.film_fc1, gain=math.sqrt(2.0))
        _init_linear(self.film_fc2, gain=0.05)
        _init_layernorm(self.film_norm)
        _init_layernorm(self.ctx_norm)
        _init_linear(self.ctx_fc1, gain=math.sqrt(2.0))
        _init_linear(self.ctx_fc2, gain=1.0 / math.sqrt(2.0))
        _init_linear(self.rel_proj, gain=1.0 / math.sqrt(2.0))
        _init_layernorm(self.rel_norm)

    def forward(
        self,
        h_s: Tensor,
        u_in: Tensor,
        action_offsets: Tensor,
        *,
        seg_ids: Tensor | None = None,
        lengths: Tensor | None = None,
        kind_idx: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(h_s.shape[0])
        gamma, beta = self.film_fc2(self.film_act(self.film_fc1(h_s))).chunk(2, dim=-1)

        if batch_size == 1 and not torch.is_grad_enabled():
            u = self.film_norm(u_in * (1.0 + gamma) + beta)
            use_fp32_mean = u.dtype in (torch.float16, torch.bfloat16)
            pool_mean = (
                u.float().mean(dim=0, keepdim=True).to(dtype=u.dtype)
                if use_fp32_mean
                else u.mean(dim=0, keepdim=True)
            )
            pool_max = u.amax(dim=0, keepdim=True)
            pool_kind_bal = _kind_balanced_pool(u, None, 1, kind_idx)
            pool_attn = self.attn_pool(h_s, u, action_offsets, seg_ids=None)

            ctx_in = torch.cat([pool_mean, pool_max, pool_kind_bal, pool_attn, h_s], dim=-1)
            ctx_add, ctx_gate = self.ctx_fc2(self.ctx_act(self.ctx_fc1(self.ctx_norm(ctx_in)))).chunk(2, dim=-1)

            rel_feat = torch.cat(
                [
                    u,
                    u - pool_max,
                    u * torch.sigmoid(ctx_gate),
                    ctx_add.expand_as(u),
                ],
                dim=-1,
            )
            u = u + self.rel_norm(self.rel_proj(rel_feat))
            return self.post_block(u)

        assert seg_ids is not None and lengths is not None
        u = self.film_norm(u_in * (1.0 + gamma[seg_ids]) + beta[seg_ids])

        use_fp32_mean = u.dtype in (torch.float16, torch.bfloat16)
        pool_mean = (
            segment_mean(u.float(), seg_ids, lengths).to(dtype=u.dtype)
            if use_fp32_mean
            else segment_mean(u, seg_ids, lengths)
        )
        pool_max = segment_max(u, seg_ids, batch_size)
        pool_kind_bal = _kind_balanced_pool(u, seg_ids, batch_size, kind_idx)
        pool_attn = self.attn_pool(h_s, u, action_offsets, seg_ids=seg_ids)

        ctx_in = torch.cat([pool_mean, pool_max, pool_kind_bal, pool_attn, h_s], dim=-1)
        ctx_add, ctx_gate = self.ctx_fc2(self.ctx_act(self.ctx_fc1(self.ctx_norm(ctx_in)))).chunk(2, dim=-1)

        rel_feat = torch.cat(
            [
                u,
                u - pool_max[seg_ids],
                u * torch.sigmoid(ctx_gate[seg_ids]),
                ctx_add[seg_ids],
            ],
            dim=-1,
        )
        u = u + self.rel_norm(self.rel_proj(rel_feat))
        return self.post_block(u)


class ActionSetInteraction(nn.Module):
    """Multi-round strictly O(total_N) FiLM + Multi-Query + Kind-Balanced + Relative-Comparison interaction."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.rounds = nn.ModuleList(
            [ActionSetInteractionRound(config) for _ in range(int(config.interaction_rounds))]
        )

    @property
    def attn_pool(self) -> MultiQueryAttnPool:
        """Expose first round's O(M*N) attention pool for direct diagnostic / unit testing."""
        return self.rounds[0].attn_pool  # type: ignore[return-value]

    def forward(
        self,
        h_s: Tensor,
        h_a: Tensor,
        action_offsets: Tensor,
        kind_idx: Tensor | None = None,
        *,
        seg_ids: Tensor | None = None,
        lengths: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(h_s.shape[0])
        total_n = int(h_a.shape[0])
        if batch_size == 0:
            if total_n != 0:
                raise ValueError(
                    f"ActionSetInteraction received batch_size=0 with non-empty h_a (total_N={total_n})"
                )
            return h_a.new_empty((0, self.config.d_action))
        if total_n == 0:
            raise ValueError(
                f"ActionSetInteraction received batch_size={batch_size} > 0 with empty h_a (total_N=0)"
            )

        if not (batch_size == 1 and not torch.is_grad_enabled()):
            if seg_ids is None or lengths is None:
                seg_ids, lengths = offsets_to_seg_ids(action_offsets, total_n=total_n)

        u = h_a
        for rnd in self.rounds:
            u = rnd(
                h_s,
                u,
                action_offsets,
                seg_ids=seg_ids,
                lengths=lengths,
                kind_idx=kind_idx,
            )
        return u


class PolicyHead(nn.Module):
    """Per-action policy scoring head mapping interacted action features ``[total_N, d_action]`` -> ``[total_N]``."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        d_a = config.d_action
        res_h = config.policy_res_hidden_dim if config.arch_version == "v45" else d_a
        h = config.policy_head_hidden

        self.blocks = nn.ModuleList([ResMLPBlock(d_a, res_h) for _ in range(config.policy_res_blocks)])
        self.norm = nn.LayerNorm(d_a)
        self.fc1 = nn.Linear(d_a, h)
        self.act = nn.SiLU()
        self.out = nn.Linear(h, 1)

        _init_layernorm(self.norm)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        # Small policy head init -> near-uniform initial distribution across variable N.
        _init_linear(self.out, gain=0.01)

    def forward(self, fused_actions: Tensor) -> Tensor:
        if fused_actions.shape[0] == 0:
            return fused_actions.new_empty((0,))
        x = fused_actions
        for block in self.blocks:
            x = block(x)
        x = self.act(self.fc1(self.norm(x)))
        return self.out(x).squeeze(-1)


class PublicValueHead(nn.Module):
    """Isolated public value head ``V_pub(h_s) -> [B]`` (trained strictly on ``partner_mode == 0``).

    Uses an unclamped linear output layer (no ``tanh``) with smooth small initialization so MSE
    gradients do not saturate near ``+-1.0`` double-win / double-loss normalized targets.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d = config.d_model
        h1 = config.v_pub_hidden_1
        h2 = config.v_pub_hidden_2

        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, h1)
        self.act1 = nn.SiLU()
        self.fc2 = nn.Linear(h1, h2)
        self.act2 = nn.SiLU()
        self.out = nn.Linear(h2, 1)

        _init_layernorm(self.norm)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        _init_linear(self.fc2, gain=math.sqrt(2.0))
        _init_linear(self.out, gain=0.1)

    def forward(self, h_s: Tensor) -> Tensor:
        if h_s.shape[0] == 0:
            return h_s.new_empty((0,))
        x = self.act1(self.fc1(self.norm(h_s)))
        x = self.act2(self.fc2(x))
        return self.out(x).squeeze(-1)


# ---------------------------------------------------------------------------
# Conserved BeliefHead & Training-Only Disjoint PrivilegedOracleCritic
# ---------------------------------------------------------------------------


class BeliefHead(nn.Module):
    """Conserved ``3 x 16 + 6`` belief head attached to public ``h_s``.

    When ``config.use_belief_in_actor=True`` (v4.5-Full), ``BeliefHead`` is retained at deploy time
    and its detached probability predictions are fed back into the actor via ``belief_actor_proj``.

    Outputs:
      - ``belief_dist_logits [B, 3, 16]``: per-category logits across ``[next_opp, partner, prev_opp]``
        for conserved KL divergence over active categories (``unseen[cat] > 0``).
      - ``belief_bomb_logits [B, 6]``: raw logits for 6-dim BCE
        ``[next_bomb, partner_bomb, prev_bomb, next_sf, partner_sf, prev_sf]``.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.belief_seats = config.belief_seats
        self.belief_cats = config.belief_cats
        self.belief_bomb_dim = config.belief_bomb_dim

        d = config.d_model
        h = config.belief_hidden_dim
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, h)
        self.act1 = nn.SiLU()
        self.fc2 = nn.Linear(h, h)
        self.act2 = nn.SiLU()
        self.dist_out = nn.Linear(h, self.belief_seats * self.belief_cats)
        self.bomb_out = nn.Linear(h, self.belief_bomb_dim)

        _init_layernorm(self.norm)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        _init_linear(self.fc2, gain=math.sqrt(2.0))
        _init_linear(self.dist_out, gain=0.01)
        _init_linear(self.bomb_out, gain=0.01)

    def forward(self, h_s: Tensor) -> tuple[Tensor, Tensor]:
        batch_size = int(h_s.shape[0])
        if batch_size == 0:
            return (
                h_s.new_empty((0, self.belief_seats, self.belief_cats)),
                h_s.new_empty((0, self.belief_bomb_dim)),
            )
        x = self.act1(self.fc1(self.norm(h_s)))
        x = self.act2(self.fc2(x))
        dist_logits = self.dist_out(x).view(batch_size, self.belief_seats, self.belief_cats)
        bomb_logits = self.bomb_out(x)
        return dist_logits, bomb_logits


class PrivilegedOracleCritic(nn.Module):
    """Training-only, COMPLETELY DISJOINT privileged critic ``V*(full_state, history, partner_mode, opponent_bucket)``.

    Owns its own independent ``partner_mode`` embedding, zero-initialized ``opponent_bucket``
    residual embedding & baseline bias, independent history GRU, and independent ResMLP trunk.
    Shares ZERO weights, buffers, or hidden activations with the public backbone.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.debug_checks: bool = True
        pm_dim = config.oracle_partner_emb_dim
        g_h = config.oracle_gru_hidden
        h = config.oracle_hidden_dim
        head_h = config.oracle_head_hidden

        self.partner_mode_emb = nn.Embedding(config.num_partner_modes, pm_dim)
        self.opp_bucket_emb = nn.Embedding(self.config.num_opponent_buckets, h)
        self.opp_bucket_bias = nn.Embedding(self.config.num_opponent_buckets, 1)
        self.history_gru = nn.GRU(
            input_size=config.history_dim,
            hidden_size=g_h,
            num_layers=1,
            batch_first=True,
        )
        self.history_norm = nn.LayerNorm(g_h)

        in_dim = config.full_state_dim + pm_dim + g_h
        self.in_proj = nn.Linear(in_dim, h)
        self.in_norm = nn.LayerNorm(h)
        self.in_act = nn.SiLU()
        self.blocks = nn.ModuleList(
            [ResMLPBlock(h, config.oracle_res_hidden_dim) for _ in range(config.oracle_num_res_blocks)]
        )

        self.out_norm = nn.LayerNorm(h)
        self.head_fc = nn.Linear(h, head_h)
        self.head_act = nn.SiLU()
        # Unclamped linear value output for exact 1:2:4 normalized [-1, +1] targets.
        self.out = nn.Linear(head_h, 1)

        nn.init.normal_(self.partner_mode_emb.weight, mean=0.0, std=0.5)
        nn.init.zeros_(self.opp_bucket_emb.weight)
        nn.init.zeros_(self.opp_bucket_bias.weight)
        _init_gru(self.history_gru)
        _init_layernorm(self.history_norm)
        _init_linear(self.in_proj, gain=math.sqrt(2.0))
        _init_layernorm(self.in_norm)
        _init_layernorm(self.out_norm)
        _init_linear(self.head_fc, gain=math.sqrt(2.0))
        _init_linear(self.out, gain=0.1)

    def forward(
        self,
        full_state: Tensor,
        history_seq: Tensor,
        partner_mode: Tensor,
        opponent_bucket: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(full_state.shape[0])
        if full_state.ndim != 2 or int(full_state.shape[1]) != self.config.full_state_dim:
            raise ValueError(
                f"full_state must have shape [B, {self.config.full_state_dim}], "
                f"got {tuple(full_state.shape)}"
            )
        if history_seq.ndim != 3 or int(history_seq.shape[0]) != batch_size:
            raise ValueError(
                f"history_seq must have shape [{batch_size}, {self.config.history_len}, "
                f"{self.config.history_dim}], got {tuple(history_seq.shape)}"
            )
        if int(history_seq.shape[1]) != self.config.history_len or int(history_seq.shape[2]) != self.config.history_dim:
            raise ValueError(
                f"history_seq trailing shape must be ({self.config.history_len}, "
                f"{self.config.history_dim}), got {tuple(history_seq.shape[1:])}"
            )
        if partner_mode.ndim != 1 or int(partner_mode.shape[0]) != batch_size:
            raise ValueError(
                f"partner_mode must have shape [{batch_size}], got {tuple(partner_mode.shape)}"
            )
        if partner_mode.dtype not in _INTEGER_DTYPES:
            raise TypeError(
                f"partner_mode must be an integer tensor in {_INTEGER_DTYPES} "
                f"(0=wild_partner, 1=self_play), got dtype {partner_mode.dtype}"
            )
        if opponent_bucket is not None:
            if opponent_bucket.ndim != 1 or int(opponent_bucket.shape[0]) != batch_size:
                raise ValueError(
                    f"opponent_bucket must have shape [{batch_size}], got {tuple(opponent_bucket.shape)}"
                )
            if opponent_bucket.dtype not in _INTEGER_DTYPES:
                raise TypeError(
                    f"opponent_bucket must be an integer tensor in {_INTEGER_DTYPES} "
                    f"(0..{self.config.num_opponent_buckets - 1}), got dtype {opponent_bucket.dtype}"
                )

        if batch_size == 0:
            return full_state.new_empty((0,))

        pm_idx = partner_mode.to(dtype=torch.long)
        if self.debug_checks and bool(
            ((pm_idx < 0) | (pm_idx >= self.config.num_partner_modes)).any().item()
        ):
            raise ValueError(
                f"partner_mode values must be in [0, {self.config.num_partner_modes - 1}], "
                f"got min={int(pm_idx.min().item())}, max={int(pm_idx.max().item())}"
            )
        if opponent_bucket is None:
            opp_idx = torch.zeros_like(pm_idx)
        else:
            opp_idx = opponent_bucket.to(dtype=torch.long)
            if self.debug_checks and bool(
                ((opp_idx < 0) | (opp_idx >= self.config.num_opponent_buckets)).any().item()
            ):
                raise ValueError(
                    f"opponent_bucket values must be in [0, {self.config.num_opponent_buckets - 1}], "
                    f"got min={int(opp_idx.min().item())}, max={int(opp_idx.max().item())}"
                )

        pm_emb = self.partner_mode_emb(pm_idx)
        _, h_n = self.history_gru(history_seq)
        h_hist = self.history_norm(h_n[-1])

        x = torch.cat([full_state, pm_emb, h_hist], dim=-1)
        x = self.in_act(self.in_norm(self.in_proj(x)))
        x = x + self.opp_bucket_emb(opp_idx)
        for block in self.blocks:
            x = block(x)
        x = self.head_act(self.head_fc(self.out_norm(x)))
        val = self.out(x).squeeze(-1)
        return val + self.opp_bucket_bias(opp_idx).squeeze(-1)


# ---------------------------------------------------------------------------
# Top-Level DanKSv4Net (v4.5-Full Pure-Neural Architecture)
# ---------------------------------------------------------------------------


class DanKSv4Net(nn.Module):
    """DanKS v4.5-Full strictly O(N) pure-neural Actor-Critic network with disjoint OracleCritic."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        deploy_only: bool = False,
    ) -> None:
        super().__init__()
        self.config: ModelConfig = config if config is not None else ModelConfig()
        self.deploy_only: bool = bool(deploy_only)

        # Zero-parameter on-device action expander (128 -> 326 dims; non-persistent buffers)
        self.action_expander = GPUActionFeatureExpander(action_dim=self.config.action_dim)

        # Submodule order matches deploy_parameters() order for zero-dict GPU _foreach_copy_ fast path!
        self.state_encoder = PublicStateEncoder(self.config)
        self.action_encoder = ActionEncoder(
            self.config,
            in_dim=self.action_expander.expanded_dim,
        )
        self.interaction = ActionSetInteraction(self.config)
        self.policy_head = PolicyHead(self.config)

        # Actor-coupled belief residual projection (zero-initialized final linear -> exact identity at step 0)
        self.belief_actor_proj: nn.Sequential | None
        if self.config.use_belief_in_actor:
            belief_prob_dim = (
                self.config.belief_seats * self.config.belief_cats + self.config.belief_bomb_dim
            )
            ln_b = nn.LayerNorm(belief_prob_dim)
            fc_b1 = nn.Linear(belief_prob_dim, self.config.d_model)
            fc_b2 = nn.Linear(self.config.d_model, self.config.d_model)
            _init_layernorm(ln_b)
            _init_linear(fc_b1, gain=math.sqrt(2.0))
            _init_linear(fc_b2, gain=0.0)
            self.belief_actor_proj = nn.Sequential(ln_b, fc_b1, nn.SiLU(), fc_b2)
        else:
            self.belief_actor_proj = None

        self.v_pub_head = PublicValueHead(self.config)

        # BeliefHead: retained at deploy time when use_belief_in_actor=True, else training-only!
        self.belief_head: BeliefHead | None
        if self.deploy_only and not self.config.use_belief_in_actor:
            self.belief_head = None
        else:
            self.belief_head = BeliefHead(self.config)

        # PrivilegedOracleCritic: ALWAYS training-only (strictly absent in deploy_only mode)
        self.oracle_critic: PrivilegedOracleCritic | None
        if self.deploy_only:
            self.oracle_critic = None
        else:
            self.oracle_critic = PrivilegedOracleCritic(self.config)

        self.assert_oracle_disjoint()

    # -- Parameter Group Helpers & Disjointness Audit -----------------------

    def actor_backbone_parameters(self) -> list[nn.Parameter]:
        """Return parameters of actor backbone (State + Action + Interaction + Policy + belief_actor_proj)."""
        mods: list[nn.Module] = [
            self.state_encoder,
            self.action_encoder,
            self.interaction,
            self.policy_head,
        ]
        if self.belief_actor_proj is not None:
            mods.append(self.belief_actor_proj)
        params: list[nn.Parameter] = []
        for mod in mods:
            params.extend(mod.parameters())
        return params

    def actor_parameters(self) -> list[nn.Parameter]:
        """Alias for :meth:`actor_backbone_parameters`."""
        return self.actor_backbone_parameters()

    def v_pub_parameters(self) -> list[nn.Parameter]:
        """Return parameters of the isolated PublicValueHead (``V_pub``)."""
        return list(self.v_pub_head.parameters())

    def belief_parameters(self) -> list[nn.Parameter]:
        """Return parameters of ``BeliefHead`` (empty list when stripped in legacy ``deploy_only`` mode)."""
        if self.belief_head is None:
            return []
        return list(self.belief_head.parameters())

    def deploy_parameters(self) -> list[nn.Parameter]:
        """Return all deployable parameters (matching every tensor in ``deploy_only=True`` state_dict)."""
        params = self.actor_backbone_parameters() + self.v_pub_parameters()
        if self.config.use_belief_in_actor:
            params = params + self.belief_parameters()
        return params

    def public_parameters(self) -> list[nn.Parameter]:
        """Return all public-observation parameters (Actor backbone + ``V_pub`` + ``BeliefHead``)."""
        return self.actor_backbone_parameters() + self.v_pub_parameters() + self.belief_parameters()

    def oracle_critic_parameters(self) -> list[nn.Parameter]:
        """Return parameters of training-only disjoint ``PrivilegedOracleCritic`` (empty in deploy mode)."""
        if self.oracle_critic is None:
            return []
        return list(self.oracle_critic.parameters())

    def parameter_counts(self) -> dict[str, int]:
        """Return exact per-module, O(N)-stream, and aggregate parameter counts."""

        def _cnt(mod: nn.Module | None) -> int:
            return 0 if mod is None else sum(p.numel() for p in mod.parameters())

        state_n = _cnt(self.state_encoder)
        action_n = _cnt(self.action_encoder)
        inter_n = _cnt(self.interaction)
        policy_n = _cnt(self.policy_head)
        belief_actor_n = _cnt(self.belief_actor_proj)
        v_pub_n = _cnt(self.v_pub_head)
        belief_n = _cnt(self.belief_head)
        oracle_n = _cnt(self.oracle_critic)

        # Pure per-action O(total_N) stream weights (ActionEncoder + per-action ops in Interaction + PolicyHead)
        inter_on_n = sum(
            _cnt(rnd.film_norm) + _cnt(rnd.attn_pool.kv_proj) + _cnt(rnd.rel_proj) + _cnt(rnd.rel_norm) + _cnt(rnd.post_block)
            for rnd in self.interaction.rounds
        )
        o_n_stream = action_n + inter_on_n + policy_n

        deploy_n = (
            state_n
            + action_n
            + inter_n
            + policy_n
            + belief_actor_n
            + v_pub_n
            + (belief_n if self.config.use_belief_in_actor else 0)
        )
        public_n = state_n + action_n + inter_n + policy_n + belief_actor_n + v_pub_n + belief_n
        total_n = public_n + oracle_n
        return {
            "state_encoder": state_n,
            "action_encoder": action_n,
            "interaction": inter_n,
            "policy_head": policy_n,
            "action_interaction_policy": action_n + inter_n + policy_n,
            "o_n_stream": o_n_stream,
            "belief_actor_proj": belief_actor_n,
            "v_pub_head": v_pub_n,
            "belief_head": belief_n,
            "oracle_critic": oracle_n,
            "deploy_total": deploy_n,
            "public_total": public_n,
            "total": total_n,
        }

    def assert_oracle_disjoint(self) -> None:
        """Strictly verify zero parameter or storage overlap between public modules and OracleCritic."""
        pub_params = self.public_parameters()
        actor_params = self.actor_parameters()
        deploy_params = self.deploy_parameters()
        v_pub_params = self.v_pub_parameters()
        belief_params = self.belief_parameters()
        oracle_params = self.oracle_critic_parameters()
        all_params = list(self.parameters())

        pub_set = set(pub_params)
        actor_set = set(actor_params)
        deploy_set = set(deploy_params)
        v_pub_set = set(v_pub_params)
        belief_set = set(belief_params)
        oracle_set = set(oracle_params)
        all_set = set(all_params)

        if len(pub_params) != len(pub_set):
            raise AssertionError("Duplicate parameter objects found in public_parameters()!")
        if len(deploy_params) != len(deploy_set):
            raise AssertionError("Duplicate parameter objects found in deploy_parameters()!")
        if len(oracle_params) != len(oracle_set):
            raise AssertionError("Duplicate parameter objects found in oracle_critic_parameters()!")
        if not pub_set.isdisjoint(oracle_set):
            raise AssertionError("Public parameters and PrivilegedOracleCritic parameters overlap!")
        if not actor_set.isdisjoint(oracle_set):
            raise AssertionError("Actor parameters and PrivilegedOracleCritic parameters overlap!")
        if not deploy_set.isdisjoint(oracle_set):
            raise AssertionError("Deploy parameters and PrivilegedOracleCritic parameters overlap!")
        if not v_pub_set.isdisjoint(oracle_set):
            raise AssertionError("V_pub parameters and PrivilegedOracleCritic parameters overlap!")
        if not belief_set.isdisjoint(oracle_set):
            raise AssertionError("BeliefHead parameters and PrivilegedOracleCritic parameters overlap!")
        if not actor_set.isdisjoint(v_pub_set):
            raise AssertionError("Actor backbone parameters and V_pub parameters overlap!")
        if not actor_set.isdisjoint(belief_set):
            raise AssertionError("Actor backbone parameters and BeliefHead parameters overlap!")
        if not v_pub_set.isdisjoint(belief_set):
            raise AssertionError("V_pub parameters and BeliefHead parameters overlap!")
        if (pub_set | oracle_set) != all_set:
            raise AssertionError(
                "Union of public_parameters() and oracle_critic_parameters() does not partition self.parameters()!"
            )

        # Base-storage disjointness check (blocks both identical tensors and offset-sliced views).
        pub_storages = {
            p.untyped_storage().data_ptr() for p in pub_params if p.untyped_storage().nbytes() > 0
        }
        oracle_storages = {
            p.untyped_storage().data_ptr() for p in oracle_params if p.untyped_storage().nbytes() > 0
        }
        if not pub_storages.isdisjoint(oracle_storages):
            raise AssertionError("Public parameters and PrivilegedOracleCritic share underlying tensor storage!")

        if self.deploy_only:
            if self.oracle_critic is not None or len(oracle_set) != 0:
                raise AssertionError("deploy_only model must not instantiate oracle_critic!")
            if self.config.use_belief_in_actor:
                if self.belief_head is None or self.belief_actor_proj is None:
                    raise AssertionError(
                        "deploy_only model with use_belief_in_actor=True must retain belief_head & belief_actor_proj!"
                    )
            else:
                if self.belief_head is not None or len(belief_set) != 0:
                    raise AssertionError(
                        "deploy_only model with use_belief_in_actor=False must not instantiate belief_head!"
                    )
            if deploy_set != all_set:
                raise AssertionError("deploy_only model parameters must exactly equal deploy_parameters()!")

    # -- Forward Methods ----------------------------------------------------

    def _validate_public_inputs(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor | None = None,
        action_offsets: Tensor | None = None,
    ) -> int:
        if state_vec.ndim != 2 or int(state_vec.shape[1]) != self.config.state_dim:
            raise ValueError(
                f"state_vec must have shape [B, {self.config.state_dim}], got {tuple(state_vec.shape)}"
            )
        batch_size = int(state_vec.shape[0])
        if history_seq.ndim != 3 or int(history_seq.shape[0]) != batch_size:
            raise ValueError(
                f"history_seq must have shape [{batch_size}, {self.config.history_len}, "
                f"{self.config.history_dim}], got {tuple(history_seq.shape)}"
            )
        if (
            int(history_seq.shape[1]) != self.config.history_len
            or int(history_seq.shape[2]) != self.config.history_dim
        ):
            raise ValueError(
                f"history_seq trailing shape must be ({self.config.history_len}, "
                f"{self.config.history_dim}), got {tuple(history_seq.shape[1:])}"
            )
        if flat_actions is not None:
            if flat_actions.ndim != 2 or int(flat_actions.shape[1]) != self.config.action_dim:
                raise ValueError(
                    f"flat_actions must have shape [total_N, {self.config.action_dim}], "
                    f"got {tuple(flat_actions.shape)}"
                )
            if batch_size == 0 and int(flat_actions.shape[0]) != 0:
                raise ValueError(
                    f"flat_actions must be empty when batch_size == 0, got total_N={int(flat_actions.shape[0])}"
                )
            if batch_size > 0 and int(flat_actions.shape[0]) == 0:
                raise ValueError(
                    f"flat_actions must be non-empty when batch_size={batch_size} > 0, got total_N=0"
                )
        if action_offsets is not None:
            if action_offsets.ndim != 1 or int(action_offsets.shape[0]) != batch_size + 1:
                raise ValueError(
                    f"action_offsets must have shape [{batch_size + 1}], got {tuple(action_offsets.shape)}"
                )
        return batch_size

    def encode_public_state(self, state_vec: Tensor, history_seq: Tensor) -> Tensor:
        """Compute public state embedding ``h_s [B, d_model]`` once per decision step."""
        self._validate_public_inputs(state_vec, history_seq)
        return self.state_encoder(state_vec, history_seq)

    def forward_v_pub(self, state_vec: Tensor, history_seq: Tensor) -> Tensor:
        """Compute isolated public value ``V_pub [B]`` without running action scoring."""
        h_s = self.encode_public_state(state_vec, history_seq)
        return self.v_pub_head(h_s)

    def forward_oracle_critic(
        self,
        full_state: Tensor,
        history_seq: Tensor,
        partner_mode: Tensor,
        opponent_bucket: Tensor | None = None,
    ) -> Tensor:
        """Evaluate completely disjoint training-only ``PrivilegedOracleCritic`` -> ``V* [B]``."""
        if self.deploy_only or self.oracle_critic is None:
            raise RuntimeError("PrivilegedOracleCritic is stripped in deploy_only mode")
        return self.oracle_critic(
            full_state,
            history_seq,
            partner_mode,
            opponent_bucket=opponent_bucket,
        )

    def forward_public(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
        *,
        return_belief: bool = True,
        detach_v_pub: bool = False,
    ) -> PublicForwardOutput:
        """Run public strictly O(total_N) forward pass (Actor logits + ``V_pub`` + optional ``BeliefHead``).

        When ``config.use_belief_in_actor=True``, ``BeliefHead`` probabilities are computed from ``h_s``,
        detached so RL policy loss cannot corrupt calibrated beliefs, and projected via zero-init
        ``belief_actor_proj`` into ``h_s_actor``.
        When ``detach_v_pub=True``, ``V_pub`` receives ``h_s.detach()`` so wild-only ``V_pub`` MSE
        gradients do not pull the shared ``StateEncoder`` representation.
        """
        batch_size = self._validate_public_inputs(state_vec, history_seq, flat_actions, action_offsets)
        total_n = int(flat_actions.shape[0])

        h_s = self.state_encoder(state_vec, history_seq)

        belief_dist_logits: Tensor | None = None
        belief_bomb_logits: Tensor | None = None
        if self.config.use_belief_in_actor:
            assert self.belief_head is not None and self.belief_actor_proj is not None
            b_dist, b_bomb = self.belief_head(h_s)
            if return_belief:
                belief_dist_logits, belief_bomb_logits = b_dist, b_bomb
            if batch_size > 0:
                b_probs = torch.cat(
                    [
                        F.softmax(b_dist.detach().float(), dim=1).reshape(batch_size, -1),
                        torch.sigmoid(b_bomb.detach().float()),
                    ],
                    dim=-1,
                ).to(dtype=h_s.dtype)
                h_s_actor = h_s + self.belief_actor_proj(b_probs)
            else:
                h_s_actor = h_s
        else:
            h_s_actor = h_s
            if return_belief and self.belief_head is not None:
                belief_dist_logits, belief_bomb_logits = self.belief_head(h_s)

        if batch_size == 0 or total_n == 0:
            seg_ids: Tensor | None = None
            lengths: Tensor | None = None
            kind_idx: Tensor | None = None
            expanded_actions = flat_actions.new_empty((0, self.action_expander.expanded_dim))
        else:
            if batch_size == 1 and not torch.is_grad_enabled():
                seg_ids = None
                lengths = None
            else:
                seg_ids, lengths = offsets_to_seg_ids(action_offsets, total_n=total_n)
            expanded_actions = self.action_expander(
                state_vec,
                flat_actions,
                seg_ids=seg_ids,
                action_offsets=action_offsets,
            )
            kind_idx = flat_actions[
                :, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + ACTION_KIND_DIM
            ].argmax(dim=-1)

        h_a = self.action_encoder(expanded_actions)
        fused = self.interaction(
            h_s_actor,
            h_a,
            action_offsets,
            kind_idx=kind_idx,
            seg_ids=seg_ids,
            lengths=lengths,
        )
        flat_logits = self.policy_head(fused)
        v_pub = self.v_pub_head(h_s.detach() if detach_v_pub else h_s)

        return PublicForwardOutput(
            flat_logits=flat_logits,
            v_pub=v_pub,
            state_emb=h_s,
            belief_dist_logits=belief_dist_logits,
            belief_bomb_logits=belief_bomb_logits,
        )

    def forward(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
        *,
        full_state: Tensor | None = None,
        partner_mode: Tensor | None = None,
        opponent_bucket: Tensor | None = None,
        return_belief: bool = True,
        detach_v_pub: bool = False,
    ) -> FullForwardOutput:
        """Run ragged CSR public forward pass and optionally evaluate disjoint ``PrivilegedOracleCritic``."""
        pub = self.forward_public(
            state_vec,
            history_seq,
            flat_actions,
            action_offsets,
            return_belief=return_belief,
            detach_v_pub=detach_v_pub,
        )

        oracle_value: Tensor | None = None
        if full_state is not None:
            if partner_mode is None:
                raise ValueError("partner_mode must be provided whenever full_state is supplied")
            oracle_value = self.forward_oracle_critic(
                full_state,
                history_seq,
                partner_mode,
                opponent_bucket=opponent_bucket,
            )
        elif partner_mode is not None:
            raise ValueError("full_state must be provided whenever partner_mode is supplied")
        elif opponent_bucket is not None:
            raise ValueError("full_state must be provided whenever opponent_bucket is supplied")

        return FullForwardOutput(
            flat_logits=pub.flat_logits,
            v_pub=pub.v_pub,
            state_emb=pub.state_emb,
            belief_dist_logits=pub.belief_dist_logits,
            belief_bomb_logits=pub.belief_bomb_logits,
            oracle_value=oracle_value,
        )

    # -- Fast Single-Step Inference with Hard N == 1 Short-Circuit ----------

    def _to_device_float_tensor(self, arr: Tensor | np.ndarray, device: torch.device, dtype: torch.dtype) -> Tensor:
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
        """Fast single-step inference with hard ``N == 1`` short-circuit.

        When ``action_mat.shape[0] == 1`` and ``compute_v_pub_if_singleton=False`` (default),
        immediately returns ``SingleStepAction(chosen_idx=0, logp=0.0, v_pub=None, skipped_nn=True)``
        in ~0.00 ms WITHOUT invoking any neural module.
        """
        temp_f = float(temperature)
        if not math.isfinite(temp_f):
            raise ValueError(f"temperature must be finite, got {temperature!r}")

        if action_mat.ndim != 2:
            raise ValueError(f"action_mat must be 2-D [N, {self.config.action_dim}], got shape {tuple(action_mat.shape)}")
        num_actions = int(action_mat.shape[0])
        if num_actions < 1:
            raise ValueError("action_mat must contain at least 1 legal action")
        if int(action_mat.shape[1]) != self.config.action_dim:
            raise ValueError(
                f"action_mat feature dim must be {self.config.action_dim}, got {int(action_mat.shape[1])}"
            )

        if state_vec.ndim == 2:
            if int(state_vec.shape[0]) != 1:
                raise ValueError(
                    f"act_single_step expects single-step state_vec [D] or [1, D], got shape {tuple(state_vec.shape)}"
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

        ref_param = next(self.state_encoder.parameters())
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

        out = self.forward_public(s_t, h_t, a_t, offsets, return_belief=False)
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

    # -- Deploy Checkpoint Export & Safe Loading ----------------------------

    def deploy_state_dict(self) -> dict[str, Tensor]:
        """Return a detached CPU state_dict containing strictly deployable weights only."""
        forbidden = forbidden_deploy_prefixes(self.config)
        deploy_sd: dict[str, Tensor] = {}
        for k, v in self.state_dict().items():
            if any(k.startswith(prefix) for prefix in forbidden):
                continue
            deploy_sd[k] = v.detach().to(device="cpu").contiguous().clone()

        allowed_prefixes: tuple[str, ...] = (
            "state_encoder.",
            "action_encoder.",
            "interaction.",
            "policy_head.",
            "v_pub_head.",
        )
        if self.config.use_belief_in_actor:
            allowed_prefixes = (*allowed_prefixes, "belief_actor_proj.", "belief_head.")
        for k in deploy_sd:
            if not k.startswith(allowed_prefixes):
                raise RuntimeError(f"Unexpected non-deploy key in deploy_state_dict: {k!r}")
        return deploy_sd

    def export_deploy_checkpoint(
        self,
        path: str | Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically export a stripped deployable checkpoint (ZERO ``oracle_critic.*`` keys).

        When ``config.use_belief_in_actor=True``, ``belief_head.*`` and ``belief_actor_proj.*``
        are retained for deploy inference. When ``False``, ``belief_head.*`` is also stripped.
        The exported artifact contains ONLY plain Python primitives and CPU tensors so it loads
        cleanly under PyTorch 2.9 ``torch.load(..., weights_only=True)``.
        """
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        deploy_sd = self.deploy_state_dict()
        clean_meta: dict[str, Any] = (
            _sanitize_weights_only_value(dict(metadata)) if metadata is not None else {}
        )

        payload: dict[str, Any] = {
            "checkpoint_format": DEPLOY_CHECKPOINT_FORMAT,
            "schema_version": self.config.schema_version,
            "deploy_only": True,
            "config": self.config.to_dict(),
            "state_dict": deploy_sd,
            "metadata": clean_meta,
        }

        fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, dst)
        except BaseException:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

        num_params = sum(t.numel() for t in deploy_sd.values())
        return {
            "path": str(dst),
            "num_params": int(num_params),
            "num_tensors": len(deploy_sd),
            "file_size_bytes": int(dst.stat().st_size),
        }

    @classmethod
    def from_deploy_checkpoint(
        cls,
        path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> DanKSv4Net:
        """Load a stripped deployable :class:`DanKSv4Net` with ``weights_only=True`` and ``strict=True``."""
        model, _ = load_deploy_checkpoint(path, map_location=map_location)
        return model


def _sanitize_weights_only_value(val: Any) -> Any:
    """Recursively convert metadata values to PyTorch ``weights_only=True`` safe primitives."""
    if val is None or type(val) in (bool, int, float, str):
        return val
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
    if isinstance(val, str):
        return str(val)
    if isinstance(val, np.ndarray):
        return _sanitize_weights_only_value(val.tolist())
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, Tensor):
        return val.detach().to(device="cpu").contiguous().clone()
    if isinstance(val, Mapping):
        return {str(k): _sanitize_weights_only_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_sanitize_weights_only_value(v) for v in val]
    raise TypeError(
        f"Metadata value of type {type(val).__name__} is not PyTorch weights_only=True safe"
    )


def load_deploy_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[DanKSv4Net, dict[str, Any]]:
    """Safely load a stripped deploy checkpoint via ``torch.load(..., weights_only=True)``.

    Verifies schema version and ZERO forbidden keys exist (``oracle_critic.*``, plus ``belief_head.*``
    when ``config.use_belief_in_actor=False``), reconstructs ``DanKSv4Net(config, deploy_only=True)``
    on ``map_location``, loads weights with ``strict=True``, and sets ``model.eval()``.
    """
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Deploy checkpoint must be a mapping, got {type(payload).__name__}")
    fmt = payload.get("checkpoint_format")
    if fmt != DEPLOY_CHECKPOINT_FORMAT:
        raise ValueError(
            f"Unsupported deploy checkpoint_format: {fmt!r} (expected {DEPLOY_CHECKPOINT_FORMAT!r})"
        )
    if payload.get("deploy_only") is not True:
        raise ValueError("Checkpoint is not marked deploy_only=True")
    payload_schema = payload.get("schema_version")
    if payload_schema != SCHEMA_VERSION:
        raise ValueError(
            f"Deploy checkpoint schema_version mismatch: {payload_schema!r} (expected {SCHEMA_VERSION!r})"
        )

    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping):
        raise ValueError("Deploy checkpoint missing state_dict mapping")

    config = ModelConfig.from_dict(payload["config"])
    if config.schema_version != SCHEMA_VERSION:
        raise ValueError(
            f"Deploy checkpoint config.schema_version mismatch: {config.schema_version!r} "
            f"(expected {SCHEMA_VERSION!r})"
        )

    forbidden_prefixes = forbidden_deploy_prefixes(config)
    forbidden = [
        k for k in state_dict.keys() if any(str(k).startswith(p) for p in forbidden_prefixes)
    ]
    if forbidden:
        raise ValueError(f"Deploy checkpoint contains forbidden training-only keys: {forbidden[:5]}")

    model = DanKSv4Net(config, deploy_only=True).to(map_location)
    model.load_state_dict(dict(state_dict), strict=True)
    model.eval()
    model.assert_oracle_disjoint()

    metadata = payload.get("metadata", {})
    return model, dict(metadata) if isinstance(metadata, Mapping) else {}


# ---------------------------------------------------------------------------
# Conserved 3x16+6 Belief Loss
# ---------------------------------------------------------------------------


def compute_belief_loss(
    belief_dist_logits: Tensor,
    belief_bomb_logits: Tensor,
    target_dist: Tensor,
    target_mask: Tensor,
    target_bombs: Tensor,
    *,
    dist_weight: float = 1.0,
    bomb_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute conserved 3-seat KL divergence + 6-dim bomb/SF BCE belief loss.

    Args:
      belief_dist_logits: ``[B, 3, 16]`` raw logits across ``[next_opp, partner, prev_opp]``.
      belief_bomb_logits: ``[B, 6]`` raw logits for bomb & straight-flush existence.
      target_dist: ``[B, 3, 16]`` conserved seat fractions summing to 1 along ``dim=1`` where active.
      target_mask: ``[B, 16]`` binary mask (``1`` where ``unseen[cat] > 0``, ``0`` otherwise).
      target_bombs: ``[B, 6]`` binary ground-truth indicators in ``{0, 1}``.
      dist_weight: scalar weight for the conserved KL term (default ``1.0``).
      bomb_weight: scalar weight for the 6-dim BCE term (default ``1.0``).

    Returns:
      ``(total_loss, metrics)`` where ``total_loss = dist_weight * kl_loss + bomb_weight * bce_loss``
      and ``metrics`` contains detached scalar tensors ``kl_loss``, ``bce_loss``, ``total_loss``,
      and ``active_entries`` (no forced GPU-CPU sync).
    """
    if belief_dist_logits.ndim != 3:
        raise ValueError(
            f"belief_dist_logits must have shape [B, S, C], got {tuple(belief_dist_logits.shape)}"
        )
    if target_dist.shape != belief_dist_logits.shape:
        raise ValueError(
            f"target_dist shape {tuple(target_dist.shape)} must match "
            f"belief_dist_logits shape {tuple(belief_dist_logits.shape)}"
        )
    batch_size, _, num_cats = belief_dist_logits.shape
    if target_mask.shape != (batch_size, num_cats):
        raise ValueError(
            f"target_mask shape {tuple(target_mask.shape)} must be {(batch_size, num_cats)}"
        )
    if belief_bomb_logits.ndim != 2 or int(belief_bomb_logits.shape[0]) != batch_size:
        raise ValueError(
            f"belief_bomb_logits must have shape [{batch_size}, K], got {tuple(belief_bomb_logits.shape)}"
        )
    if target_bombs.shape != belief_bomb_logits.shape:
        raise ValueError(
            f"target_bombs shape {tuple(target_bombs.shape)} must match "
            f"belief_bomb_logits shape {tuple(belief_bomb_logits.shape)}"
        )

    promoted_dtype = torch.promote_types(belief_dist_logits.dtype, belief_bomb_logits.dtype)
    work_dtype = (
        torch.float32
        if promoted_dtype in (torch.float16, torch.bfloat16)
        else promoted_dtype
    )

    dist_logits_w = belief_dist_logits.to(dtype=work_dtype)
    bomb_logits_w = belief_bomb_logits.to(dtype=work_dtype)
    p = target_dist.to(device=dist_logits_w.device, dtype=work_dtype)
    mask = target_mask.to(device=dist_logits_w.device, dtype=work_dtype)
    bombs_t = target_bombs.to(device=bomb_logits_w.device, dtype=work_dtype)

    if batch_size == 0:
        zero_w = (dist_logits_w.sum() + bomb_logits_w.sum()) * 0.0
        return zero_w, {
            "kl_loss": zero_w.detach(),
            "bce_loss": zero_w.detach(),
            "total_loss": zero_w.detach(),
            "active_entries": zero_w.detach(),
        }

    # Renormalize active target_dist rows in work_dtype to eliminate float32 rounding drift (e.g. 1/6 + 5/6).
    p_sum = p.sum(dim=1, keepdim=True)
    p_norm = torch.where(p_sum > 0.0, p / p_sum.clamp(min=1e-12), torch.zeros_like(p))

    # Conserved KL over the 3 hidden seats (dim=1): sum_s p_s * (log(p_s) - log_q_s) >= 0.
    log_q = F.log_softmax(dist_logits_w, dim=1)
    positive = p_norm > 0.0
    safe_p = torch.where(positive, p_norm, torch.ones_like(p_norm))
    p_log_p = torch.where(positive, p_norm * torch.log(safe_p), torch.zeros_like(p_norm))
    p_log_q = torch.where(positive, p_norm * log_q, torch.zeros_like(log_q))
    kl_raw = (p_log_p - p_log_q).sum(dim=1)  # [B, 16]
    # Straight-through non-negativity: forward value >= 0.0 while backward always uses exact unclamped d(kl_raw)/dz.
    kl_bc = kl_raw + (kl_raw.clamp(min=0.0) - kl_raw).detach()

    active_entries = mask.sum()
    safe_denom = active_entries.clamp(min=1.0)
    kl_loss_w = torch.where(
        active_entries > 0.0,
        (kl_bc * mask).sum() / safe_denom,
        dist_logits_w.sum() * 0.0,
    )

    if bomb_logits_w.numel() == 0:
        bce_loss_w = bomb_logits_w.sum() * 0.0
    else:
        bce_loss_w = F.binary_cross_entropy_with_logits(bomb_logits_w, bombs_t, reduction="mean")

    total_w = float(dist_weight) * kl_loss_w + float(bomb_weight) * bce_loss_w
    # Always keep losses and active_entries in work_dtype (float32 under fp16/bf16 AMP) to prevent fp16 overflow.
    metrics = {
        "kl_loss": kl_loss_w.detach(),
        "bce_loss": bce_loss_w.detach(),
        "total_loss": total_w.detach(),
        "active_entries": active_entries.detach(),
    }
    return total_w, metrics


__all__ = [
    "ActionEncoder",
    "ActionSetInteraction",
    "ActionSetInteractionRound",
    "BeliefHead",
    "DEPLOY_CHECKPOINT_FORMAT",
    "DanKSv4Net",
    "FullForwardOutput",
    "GPUActionFeatureExpander",
    "HistoryTransformerEncoder",
    "ModelConfig",
    "MultiQueryAttnPool",
    "NUM_OPPONENT_BUCKETS",
    "OPP_BUCKET_FABLEDAN",
    "OPP_BUCKET_HCO_WINNER",
    "OPP_BUCKET_PFSP_ANCHOR",
    "OPP_BUCKET_PFSP_HIST",
    "PolicyHead",
    "PrivilegedOracleCritic",
    "PublicForwardOutput",
    "PublicStateEncoder",
    "PublicValueHead",
    "ResMLPBlock",
    "SingleQueryAttnPool",
    "SingleStepAction",
    "compute_belief_loss",
    "forbidden_deploy_prefixes",
    "load_deploy_checkpoint",
]
