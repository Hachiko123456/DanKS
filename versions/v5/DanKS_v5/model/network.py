"""DanKS v5.0 (`danks_v5_schema_v3`) strictly O(N) 20.5M pure-neural Actor-Critic architecture.

Key upgrades over DanKS v4.5-Full:
  1. **128-Step 4-Layer Seat-Attentive History Transformer** (`128 x 42`, `d=256, 8H`):
     eliminates the 17.7% live-loss history truncation and pools 4 learnable seat queries
     (`self, next_opp, partner, prev_opp`) + global mean + latest valid event.
  2. **Per-Action Belief-vs-Action Coupling (Zero-Parameter Analytic O(N))**:
     converts conserved detached `BeliefHead (3x16 + 15)` predictions directly into 16
     per-action risk/cover channels inside `GPUActionFeatureExpanderV5` (`144 -> 342 + 16 = 358d`),
     distinguishing next_opp/partner/prev_opp higher-card dominance, counter-bomb risk, and
     urgent <=5-card opponent finish threat for EVERY legal candidate move.
  3. **3-Round Strictly O(N) ActionSetInteraction with Global + Own-Kind RelCmp**:
     `FiLM + M=8 MultiQueryAttn + KindBal + [u, u - pool_max, u - own_kind_max, gated, ctx]`
     solves both within-kind selection (best Straight among 40 Straights) and cross-kind
     selection (Straight vs Single vs Pair vs Bomb) in one `<15 ms` CPU FP32 pass.
  4. **100% Disjoint Training-Only `PrivilegedOracleCriticV5`** + ONNX opset-18 safe single-step path.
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

from DanKS_v5.core.schema import (
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_PASS,
    ACTION_DIM,
    ACTION_KIND_DIM,
    ACTION_OFFSET_KIND_OH,
    ACTION_OFFSET_PLAYED_NAT,
    ACTION_OFFSET_RANK_LVL_OH,
    BELIEF_BOMB_DIM,
    BELIEF_CAT_MAT_BY_LEVEL,
    BELIEF_CATS,
    BELIEF_SEATS,
    BELIEF_TO_LVL_RANK_MAT,
    CARD_DIM,
    FULL_STATE_DIM,
    HIST_COL_IS_VALID_EVENT,
    HISTORY_DIM,
    HISTORY_LEN,
    LEVEL_PERMS,
    NUM_LEVELS,
    NUM_OPPONENT_BUCKETS,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_MODE_DIM,
    PARTNER_STATE_DIM,
    PARTNER_STATE_OFFSET_HAND_LVL,
    PARTNER_STATE_OFFSET_HAND_NAT,
    PARTNER_SYNERGY_DIM,
    SCHEMA_VERSION,
    SHARED_SCHEMA_VERSION,
    STATE_COL_CTRL_OPP_LE5,
    STATE_DIM,
    STATE_OFFSET_LAST_PLAYER,
    STATE_OFFSET_LEVEL_OH,
    STATE_OFFSET_MY_HAND_LVL,
    STATE_OFFSET_MY_HAND_NAT,
    STATE_OFFSET_PLAYED_OTHERS,
    STATE_OFFSET_PUBLIC_COUNTS,
    STATE_OFFSET_UNSEEN_LVL,
    STATE_OFFSET_UNSEEN_NAT,
)
from DanKS_v5.rl.csr_ops import (
    offsets_to_seg_ids,
    segment_max,
    segment_mean,
    segment_sample,
    segment_softmax,
    segment_sum,
)

DEPLOY_CHECKPOINT_FORMAT: str = "danks_v5_deploy_v1"
_FORBIDDEN_DEPLOY_PREFIXES_ACTOR_BELIEF: tuple[str, ...] = ("oracle_critic.",)
_FORBIDDEN_DEPLOY_PREFIXES_LEGACY: tuple[str, ...] = ("oracle_critic.", "belief_head.")
_INTEGER_DTYPES: tuple[torch.dtype, ...] = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def forbidden_deploy_prefixes(config: ModelConfig | None = None) -> tuple[str, ...]:
    if config is None or bool(config.use_belief_in_actor):
        return _FORBIDDEN_DEPLOY_PREFIXES_ACTOR_BELIEF
    return _FORBIDDEN_DEPLOY_PREFIXES_LEGACY


@dataclass
class ModelConfig:
    """Serializable architecture config for :class:`DanKSv5Net` (default: **v5.0-M ~20.5M deployable**)."""

    schema_version: str = SCHEMA_VERSION
    arch_version: str = "v50_m"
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
    use_per_action_belief: bool = True
    use_own_kind_rel_cmp: bool = True
    use_card_conv: bool = True

    # Dual Shared-Hand extension (`danks_v5_dual_shared_v1`, zero-OOD additive OR native 4-partition)
    shared_partner_hand: bool = False
    native_shared_4p: bool = False
    use_partner_belief_override: bool = False
    use_partner_action_synergy: bool = False
    partner_state_dim: int = PARTNER_STATE_DIM
    partner_belief_gt_dim: int = PARTNER_BELIEF_GT_DIM
    partner_synergy_dim: int = PARTNER_SYNERGY_DIM
    partner_hidden_dim: int = 256
    partner_synergy_hidden_dim: int = 128

    # Shared public state width O(B) & per-action stream width O(N)
    d_model: int = 512
    d_action: int = 320

    # PublicStateEncoderV5 (O(B))
    state_hidden_dim: int = 640
    state_res_hidden_dim: int = 640
    state_num_res_blocks: int = 4
    card_conv_channels: int = 96
    card_out_dim: int = 320
    history_d_model: int = 256
    history_num_layers: int = 4
    history_num_heads: int = 8
    history_ff_dim: int = 512

    # ActionEncoderV5 + 3-Round Strictly O(N) ActionSetInteractionV5 + PolicyHeadV5
    action_num_res_blocks: int = 3
    action_res_hidden_dim: int = 480
    film_hidden_dim: int = 512
    num_inducing_queries: int = 8
    query_dim: int = 64
    interaction_rounds: int = 3
    ctx_hidden_dim: int = 512
    policy_res_blocks: int = 2
    policy_res_hidden_dim: int = 480
    policy_head_hidden: int = 160

    # PublicValueHeadV5
    v_pub_hidden_1: int = 256
    v_pub_hidden_2: int = 128

    # BeliefHeadV5 (3x16 + 15)
    belief_hidden_dim: int = 512

    # Training-only completely disjoint PrivilegedOracleCriticV5
    oracle_partner_emb_dim: int = 32
    oracle_gru_hidden: int = 256
    oracle_hidden_dim: int = 512
    oracle_res_hidden_dim: int = 512
    oracle_num_res_blocks: int = 3
    oracle_head_hidden: int = 256

    def __post_init__(self) -> None:
        self.use_belief_in_actor = bool(self.use_belief_in_actor)
        self.use_per_action_belief = bool(self.use_per_action_belief)
        self.use_own_kind_rel_cmp = bool(self.use_own_kind_rel_cmp)
        self.use_card_conv = bool(self.use_card_conv)
        self.shared_partner_hand = bool(self.shared_partner_hand)
        self.native_shared_4p = bool(self.native_shared_4p)
        self.use_partner_belief_override = bool(self.use_partner_belief_override)
        self.use_partner_action_synergy = bool(self.use_partner_action_synergy)
        if self.use_per_action_belief and not self.use_belief_in_actor:
            raise ValueError("use_per_action_belief=True requires use_belief_in_actor=True")
        if self.native_shared_4p:
            if not self.shared_partner_hand:
                raise ValueError("native_shared_4p=True requires shared_partner_hand=True")
            if not self.use_belief_in_actor:
                raise ValueError("native_shared_4p=True requires use_belief_in_actor=True")
        if self.use_partner_action_synergy and not self.shared_partner_hand:
            raise ValueError("use_partner_action_synergy=True requires shared_partner_hand=True")
        if self.use_partner_belief_override and not self.use_belief_in_actor:
            raise ValueError("use_partner_belief_override=True requires use_belief_in_actor=True")
        if self.history_d_model % self.history_num_heads != 0:
            raise ValueError("history_d_model must be divisible by history_num_heads")

    @classmethod
    def compact(cls) -> ModelConfig:
        """Lightweight ~3M config for instant smoke unit tests."""
        return cls(
            arch_version="v50_compact",
            d_model=256,
            d_action=128,
            state_hidden_dim=320,
            state_res_hidden_dim=320,
            state_num_res_blocks=2,
            card_conv_channels=32,
            card_out_dim=128,
            history_d_model=128,
            history_num_layers=2,
            history_num_heads=4,
            history_ff_dim=256,
            action_num_res_blocks=1,
            action_res_hidden_dim=192,
            film_hidden_dim=256,
            num_inducing_queries=4,
            query_dim=32,
            interaction_rounds=2,
            ctx_hidden_dim=256,
            policy_res_blocks=1,
            policy_res_hidden_dim=192,
            policy_head_hidden=64,
            belief_hidden_dim=256,
            oracle_gru_hidden=128,
            oracle_hidden_dim=320,
            oracle_res_hidden_dim=320,
            oracle_num_res_blocks=2,
            oracle_head_hidden=128,
        )

    @classmethod
    def twin_compact(cls, *, native_shared_4p: bool = False) -> ModelConfig:
        """~3.9M deployable twin config for fast, matched-capacity Blind vs Native-Shared verification.

        Retains full 3-layer Seat-Attentive History Transformer and 3-round O(N) ActionSetInteraction
        while keeping Blind (~3.92M) and Native-Shared-4P (~3.97M) within ~1.2% deployable params.
        """
        is_native = bool(native_shared_4p)
        return cls(
            arch_version="v50_twin_native_shared_4p" if is_native else "v50_twin_blind",
            shared_partner_hand=is_native,
            native_shared_4p=is_native,
            use_partner_belief_override=False,
            use_partner_action_synergy=is_native,
            d_model=256,
            d_action=128,
            state_hidden_dim=320,
            state_res_hidden_dim=320,
            state_num_res_blocks=2,
            card_conv_channels=48,
            card_out_dim=160,
            history_d_model=128,
            history_num_layers=3,
            history_num_heads=4,
            history_ff_dim=256,
            action_num_res_blocks=2,
            action_res_hidden_dim=192,
            film_hidden_dim=256,
            num_inducing_queries=4,
            query_dim=32,
            interaction_rounds=3,
            ctx_hidden_dim=256,
            policy_res_blocks=1,
            policy_res_hidden_dim=192,
            policy_head_hidden=96,
            belief_hidden_dim=256,
            oracle_gru_hidden=128,
            oracle_hidden_dim=384,
            oracle_res_hidden_dim=384,
            oracle_num_res_blocks=2,
            oracle_head_hidden=192,
        )

    def to_dict(self) -> dict[str, Any]:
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
        valid_keys = set(cls.__dataclass_fields__.keys())
        unknown = set(data.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown ModelConfig keys: {sorted(unknown)}")
        return cls(**dict(data))


@dataclass
class PublicForwardOutput:
    flat_logits: Tensor                        # [total_N]
    v_pub: Tensor                              # [B]
    state_emb: Tensor                          # [B, d_model]
    belief_dist_logits: Tensor | None = None   # [B, 3, 16]
    belief_bomb_logits: Tensor | None = None   # [B, 15]


@dataclass
class FullForwardOutput(PublicForwardOutput):
    oracle_value: Tensor | None = None         # [B]


class SingleStepAction(NamedTuple):
    chosen_idx: int
    logp: float
    v_pub: float | None
    skipped_nn: bool


# ---------------------------------------------------------------------------
# Initialization Helpers & Pre-LN Residual Block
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
# Zero-Parameter O(total_N) Action Feature Expander + Per-Action Belief Coupling
# ---------------------------------------------------------------------------


class GPUActionFeatureExpanderV5(nn.Module):
    """Zero-parameter strictly O(total_N) expander (144 -> 342 base + 16 per-action belief = 358d).

    Base 198 extra dims match v4.5 (`played_lvl, after_nat, after_lvl, after_rank_lvl,
    played_rank_lvl, after_suit_cnt, higher_unseen_norm, is_highest_unseen_nonbomb`).

    Per-action belief coupling (+16 dims, computed strictly from DETACHED `b_dist_probs [B, 3, 16]`
    and `b_bomb_probs [B, 15]`):
      - `[0:3]`  expected higher unseen cards by `[next_opp, partner, prev_opp]` / 8.0
      - `[3:6]`  expected exact-rank unseen cards by `[next_opp, partner, prev_opp]` / 4.0
      - `[6]`    `nonbomb_opp_beat_risk`
      - `[7]`    `nonbomb_partner_cover_prob`
      - `[8]`    `action_bomb_counter_risk` (risk of opp having 5+ big bomb/SF/FK when we bomb)
      - `[9]`    `nonbomb_opp_bomb_threat`
      - `[10]`   `pass_opp_5card_finish_threat` (PASS while ctrl_opp <= 5 & opp likely holds 5c/bomb)
      - `[11]`   `partner_high_control_when_pass`
      - `[12:15]` `[p_next_bomb, p_partner_bomb, p_prev_bomb]`
      - `[15]`   `opp_sf_threat` (`max(p_next_sf, p_prev_sf)`)
    """

    BASE_EXTRA_DIM: int = CARD_DIM * 3 + 15 + 15 + 4 + 1 + 1  # 198
    BELIEF_EXTRA_DIM: int = 16

    level_perms: Tensor
    upper_tri_15: Tensor
    belief_cat_mats: Tensor
    belief_to_lvl_rank: Tensor

    def __init__(
        self,
        action_dim: int = ACTION_DIM,
        *,
        use_per_action_belief: bool = True,
        native_shared_4p: bool = False,
        use_native_action_synergy: bool = False,
        partner_synergy_dim: int = PARTNER_SYNERGY_DIM,
    ) -> None:
        super().__init__()
        self.action_dim = int(action_dim)
        self.use_per_action_belief = bool(use_per_action_belief)
        self.native_shared_4p = bool(native_shared_4p)
        self.use_native_action_synergy = bool(use_native_action_synergy)
        self.partner_synergy_dim = int(partner_synergy_dim)
        self.expanded_dim = (
            self.action_dim
            + self.BASE_EXTRA_DIM
            + (self.BELIEF_EXTRA_DIM if self.use_per_action_belief else 0)
            + (self.partner_synergy_dim if self.use_native_action_synergy else 0)
        )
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
        self.register_buffer(
            "belief_cat_mats",
            torch.from_numpy(BELIEF_CAT_MAT_BY_LEVEL.copy()).float(),  # [13, 54, 16]
            persistent=False,
        )
        self.register_buffer(
            "belief_to_lvl_rank",
            torch.from_numpy(BELIEF_TO_LVL_RANK_MAT.copy()).float(),  # [13, 16, 15]
            persistent=False,
        )

    def forward(
        self,
        state_vec: Tensor,
        flat_actions: Tensor,
        *,
        b_dist_probs: Tensor | None = None,
        b_bomb_probs: Tensor | None = None,
        seg_ids: Tensor | None = None,
        action_offsets: Tensor | None = None,
        partner_state: Tensor | None = None,
        action_synergy: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(state_vec.shape[0])
        total_n = int(flat_actions.shape[0])
        if batch_size == 0 or total_n == 0:
            return flat_actions.new_empty((total_n, self.expanded_dim))

        out_dtype = flat_actions.dtype
        state_w = state_vec if state_vec.dtype == out_dtype else state_vec.to(dtype=out_dtype)

        my_hand_nat = state_w[:, STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + CARD_DIM]
        unseen_nat_f = state_vec[:, STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + CARD_DIM].float() * 2.0
        unseen_lvl_f = state_vec[:, STATE_OFFSET_UNSEEN_LVL : STATE_OFFSET_UNSEEN_LVL + CARD_DIM].float()
        lvl_idx = state_vec[:, STATE_OFFSET_LEVEL_OH : STATE_OFFSET_LEVEL_OH + NUM_LEVELS].argmax(dim=-1)

        if self.native_shared_4p:
            if partner_state is None:
                raise ValueError("native_shared_4p=True requires partner_state in GPUActionFeatureExpanderV5")
            partner_nat_norm_f = partner_state[
                :, PARTNER_STATE_OFFSET_HAND_NAT : PARTNER_STATE_OFFSET_HAND_NAT + CARD_DIM
            ].float()
            partner_lvl_norm_f = partner_state[
                :, PARTNER_STATE_OFFSET_HAND_LVL : PARTNER_STATE_OFFSET_HAND_LVL + CARD_DIM
            ].float()
            partner_nat_f = partner_nat_norm_f * 2.0
            enemy_nat_f = (unseen_nat_f - partner_nat_f).clamp(min=0.0, max=2.0)
            enemy_lvl_f = (unseen_lvl_f - partner_lvl_norm_f).clamp(min=0.0, max=1.0)
            threat_lvl_f = enemy_lvl_f
        else:
            partner_nat_f = None
            enemy_nat_f = None
            threat_lvl_f = unseen_lvl_f

        played_nat = flat_actions[:, ACTION_OFFSET_PLAYED_NAT : ACTION_OFFSET_PLAYED_NAT + CARD_DIM]

        unseen_rank_raw = torch.cat(
            [
                threat_lvl_f[:, :52].view(batch_size, 4, 13).sum(dim=1) * 2.0,
                threat_lvl_f[:, 52:54] * 2.0,
            ],
            dim=-1,
        )  # [B, 15]
        higher_unseen_by_state = torch.matmul(unseen_rank_raw, self.upper_tri_15.transpose(0, 1))
        rank_oh_15 = flat_actions[:, ACTION_OFFSET_RANK_LVL_OH : ACTION_OFFSET_RANK_LVL_OH + 15].float()

        is_single = batch_size == 1 and (not torch.is_grad_enabled() or torch.onnx.is_in_onnx_export())
        if is_single:
            after_nat = (my_hand_nat - played_nat).clamp(min=0.0, max=1.0)
            perm_1 = self.level_perms[lvl_idx[0]]
            played_lvl = played_nat.index_select(1, perm_1)
            after_lvl = after_nat.index_select(1, perm_1)
            higher_unseen_cnt = (higher_unseen_by_state * rank_oh_15).sum(dim=-1, keepdim=True)
        else:
            if seg_ids is None:
                if action_offsets is None:
                    raise ValueError("Either seg_ids or action_offsets must be provided when batch_size > 1")
                seg_ids, _ = offsets_to_seg_ids(action_offsets, total_n=total_n)
            after_nat = (my_hand_nat[seg_ids] - played_nat).clamp(min=0.0, max=1.0)
            perms_n = self.level_perms[lvl_idx[seg_ids]]
            played_lvl = torch.gather(played_nat, 1, perms_n)
            after_lvl = torch.gather(after_nat, 1, perms_n)
            higher_unseen_cnt = (higher_unseen_by_state[seg_ids] * rank_oh_15).sum(dim=-1, keepdim=True)

        after_52 = after_lvl[:, :52].view(-1, 4, 13)
        played_52 = played_lvl[:, :52].view(-1, 4, 13)

        after_rank_lvl = torch.cat([after_52.sum(dim=1) * 0.25, after_lvl[:, 52:54]], dim=-1)
        played_rank_lvl = torch.cat([played_52.sum(dim=1) * 0.25, played_lvl[:, 52:54]], dim=-1)
        after_suit_cnt = after_52.sum(dim=2) * (2.0 / 13.0)

        higher_unseen_norm = (higher_unseen_cnt / 16.0).clamp(min=0.0, max=2.0).to(dtype=out_dtype)
        is_pass = flat_actions[:, ACTION_COL_IS_PASS : ACTION_COL_IS_PASS + 1]
        is_bomb = flat_actions[:, ACTION_COL_IS_BOMB_FAMILY : ACTION_COL_IS_BOMB_FAMILY + 1]
        is_highest_unseen_nonbomb = (
            (1.0 - is_pass) * (1.0 - is_bomb) * (higher_unseen_cnt < 0.5).to(dtype=out_dtype)
        )

        parts: list[Tensor] = [
            flat_actions,
            played_lvl,
            after_nat,
            after_lvl,
            after_rank_lvl,
            played_rank_lvl,
            after_suit_cnt,
            higher_unseen_norm,
            is_highest_unseen_nonbomb,
        ]

        if self.use_per_action_belief:
            if b_dist_probs is None or b_bomb_probs is None:
                raise ValueError("b_dist_probs and b_bomb_probs are required when use_per_action_belief=True")
            # Strictly detached float32 belief projections -> zero RL gradient into BeliefHead.
            bd = b_dist_probs.detach().float()  # [B, 3, 16]
            bb = b_bomb_probs.detach().float()  # [B, 15]

            cat_mat = self.belief_cat_mats[lvl_idx]          # [B, 54, 16]
            to_lvl_mat = self.belief_to_lvl_rank[lvl_idx]    # [B, 16, 15]
            if self.native_shared_4p:
                assert enemy_nat_f is not None and partner_nat_f is not None
                enemy_cat = torch.bmm(enemy_nat_f.unsqueeze(1), cat_mat).squeeze(1)      # [B, 16]
                partner_cat = torch.bmm(partner_nat_f.unsqueeze(1), cat_mat).squeeze(1)  # [B, 16]
                exp_seat_cat = torch.stack(
                    [bd[:, 0, :] * enemy_cat, partner_cat, bd[:, 2, :] * enemy_cat],
                    dim=1,
                )  # [B, 3, 16]
            else:
                unseen_cat = torch.bmm(unseen_nat_f.unsqueeze(1), cat_mat).squeeze(1)  # [B, 16]
                exp_seat_cat = bd * unseen_cat.unsqueeze(1)      # [B, 3, 16]
            exp_seat_rank = torch.bmm(exp_seat_cat, to_lvl_mat)  # [B, 3, 15]
            exp_seat_higher = torch.matmul(exp_seat_rank, self.upper_tri_15.transpose(0, 1))  # [B, 3, 15]

            p_next_bomb = bb[:, 0:1]
            p_part_bomb = bb[:, 1:2]
            p_prev_bomb = bb[:, 2:3]
            p_opp_sf = torch.maximum(bb[:, 3:4], bb[:, 5:6])
            p_opp_big_bomb = (bb[:, 6:7] + bb[:, 8:9]) * 0.5
            p_opp_bomb_avg = (p_next_bomb + p_prev_bomb) * 0.5
            p_part_high_ctrl = bb[:, 10:11]

            ctrl_is_next = state_vec[:, STATE_OFFSET_LAST_PLAYER + 2 : STATE_OFFSET_LAST_PLAYER + 3].float()
            ctrl_is_prev = state_vec[:, STATE_OFFSET_LAST_PLAYER + 4 : STATE_OFFSET_LAST_PLAYER + 5].float()
            ctrl_opp_le5 = state_vec[:, STATE_COL_CTRL_OPP_LE5 : STATE_COL_CTRL_OPP_LE5 + 1].float()
            p_ctrl_opp_5c_or_b = ctrl_is_next * (bb[:, 12:13] + p_next_bomb) + ctrl_is_prev * (
                bb[:, 14:15] + p_prev_bomb
            )
            ctrl_finish_risk = (ctrl_opp_le5 * p_ctrl_opp_5c_or_b * 0.5).clamp(min=0.0, max=1.0)  # [B, 1]

            state_b_scalars = torch.cat(
                [
                    p_opp_big_bomb,
                    p_opp_bomb_avg,
                    ctrl_finish_risk,
                    p_part_high_ctrl,
                    p_next_bomb,
                    p_part_bomb,
                    p_prev_bomb,
                    p_opp_sf,
                ],
                dim=-1,
            )  # [B, 8]

            if is_single:
                # [N, 15] @ [15, 3] -> [N, 3]
                per_a_higher = torch.matmul(rank_oh_15, exp_seat_higher.squeeze(0).transpose(0, 1))
                per_a_same = torch.matmul(rank_oh_15, exp_seat_rank.squeeze(0).transpose(0, 1))
                # Pure dynamic-N broadcast (zero baked dummy-N constant during ONNX trace)
                s_exp = state_b_scalars + (flat_actions[:, :1].float() * 0.0)
            else:
                assert seg_ids is not None
                per_a_higher = (exp_seat_higher[seg_ids] * rank_oh_15.unsqueeze(1)).sum(dim=-1)  # [total_N, 3]
                per_a_same = (exp_seat_rank[seg_ids] * rank_oh_15.unsqueeze(1)).sum(dim=-1)      # [total_N, 3]
                s_exp = state_b_scalars[seg_ids]  # [total_N, 8]

            is_pass_f = is_pass.float()
            is_bomb_f = is_bomb.float()
            is_nonbomb_play_f = (1.0 - is_pass_f) * (1.0 - is_bomb_f)

            exp_higher_norm = (per_a_higher / 8.0).clamp(min=0.0, max=2.0)  # [N, 3]
            exp_same_norm = (per_a_same / 4.0).clamp(min=0.0, max=2.0)      # [N, 3]
            opp_beat_risk = (
                is_nonbomb_play_f * (per_a_higher[:, 0:1] + per_a_higher[:, 2:3]) / 12.0
            ).clamp(min=0.0, max=2.0)
            partner_cover = (is_nonbomb_play_f * per_a_higher[:, 1:2] / 6.0).clamp(min=0.0, max=2.0)
            bomb_counter_risk = is_bomb_f * s_exp[:, 0:1]
            nonbomb_bomb_threat = is_nonbomb_play_f * s_exp[:, 1:2]
            pass_5c_threat = is_pass_f * s_exp[:, 2:3]
            pass_partner_ctrl = is_pass_f * s_exp[:, 3:4]
            seat_bombs_3 = s_exp[:, 4:7]
            opp_sf_1 = s_exp[:, 7:8]

            belief_act_feat = torch.cat(
                [
                    exp_higher_norm,
                    exp_same_norm,
                    opp_beat_risk,
                    partner_cover,
                    bomb_counter_risk,
                    nonbomb_bomb_threat,
                    pass_5c_threat,
                    pass_partner_ctrl,
                    seat_bombs_3,
                    opp_sf_1,
                ],
                dim=-1,
            ).to(dtype=out_dtype)  # [total_N, 16]
            parts.append(belief_act_feat)

        if self.use_native_action_synergy:
            if action_synergy is None:
                raise ValueError(
                    "use_native_action_synergy=True requires action_synergy in GPUActionFeatureExpanderV5"
                )
            syn_w = action_synergy if action_synergy.dtype == out_dtype else action_synergy.to(dtype=out_dtype)
            parts.append(syn_w)

        return torch.cat(parts, dim=-1)


# ---------------------------------------------------------------------------
# 128-Step 4-Layer NaN-Proof Seat-Attentive History Transformer (O(B))
# ---------------------------------------------------------------------------


class _HistoryTransformerBlockV5(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ff_dim: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = self.head_dim ** -0.5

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

    def forward(self, x: Tensor, attn_bias: Tensor) -> Tensor:
        batch_size, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, L, d_h]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        if torch.onnx.is_in_onnx_export():
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
            w = torch.softmax(scores, dim=-1)
            attn_out = torch.matmul(w, v)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)

        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)
        x = x + self.proj(attn_out)
        x = x + self.ff2(self.ff_act(self.ff1(self.norm2(x))))
        return x


class HistoryTransformerEncoderV5(nn.Module):
    """NaN-proof 128-step 4-layer Transformer with 4-Seat Attentive Readout (`[B, 128, 42] -> [B, 256]`)."""

    _pos_idx: Tensor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.history_len = int(config.history_len)
        self.history_dim = int(config.history_dim)
        self.d_model = int(config.history_d_model)
        self.seat_scale = self.d_model ** -0.5

        self.in_proj = nn.Linear(self.history_dim, self.d_model)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.pos_emb = nn.Parameter(torch.empty(1, self.history_len, self.d_model))

        self.layers = nn.ModuleList(
            [
                _HistoryTransformerBlockV5(
                    d_model=self.d_model,
                    num_heads=config.history_num_heads,
                    ff_dim=config.history_ff_dim,
                )
                for _ in range(config.history_num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)

        # 4 learnable seat-conditioned readout queries (self, next_opp, partner, prev_opp)
        self.seat_queries = nn.Parameter(torch.empty(4, self.d_model))
        self.seat_k_proj = nn.Linear(self.d_model, self.d_model)
        self.readout_proj = nn.Linear(6 * self.d_model, self.d_model)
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
        nn.init.normal_(self.seat_queries, mean=0.0, std=0.02)
        _init_linear(self.seat_k_proj, gain=1.0)
        _init_linear(self.readout_proj, gain=1.0)
        _init_layernorm(self.readout_norm)

    def forward(self, history_seq: Tensor) -> Tensor:
        batch_size = int(history_seq.shape[0])
        if batch_size == 0:
            return history_seq.new_empty((0, self.d_model))

        valid = history_seq[:, :, HIST_COL_IS_VALID_EVENT] > 0.5  # [B, L]
        has_any = valid.any(dim=1, keepdim=True)  # [B, 1]

        # NaN-proof turn-0 guard: keep slot L-1 attendable when all events are padding, then zero readout.
        last_fallback = torch.zeros_like(valid)
        last_fallback[:, -1] = ~has_any.squeeze(1)
        safe_valid = valid | last_fallback  # [B, L]

        zero_b = torch.zeros((), dtype=history_seq.dtype, device=history_seq.device)
        neg_b = torch.tensor(-1e4, dtype=history_seq.dtype, device=history_seq.device)
        attn_bias = torch.where(safe_valid, zero_b, neg_b).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]

        x = self.in_norm(self.in_proj(history_seq)) + self.pos_emb.to(dtype=history_seq.dtype)
        for layer in self.layers:
            x = layer(x, attn_bias)
        x = self.final_norm(x)  # [B, L, d]

        # 4-seat attentive readout (masked to safe_valid)
        k_seat = self.seat_k_proj(x)  # [B, L, d]
        q_seat = self.seat_queries.to(dtype=x.dtype)  # [4, d]
        # [B, 4, L]
        seat_scores = torch.matmul(q_seat.unsqueeze(0), k_seat.transpose(1, 2)) * self.seat_scale
        seat_bias = torch.where(safe_valid, zero_b, neg_b).unsqueeze(1)  # [B, 1, L]
        seat_w = torch.softmax((seat_scores + seat_bias).float(), dim=-1).to(dtype=x.dtype)
        seat_pooled = torch.matmul(seat_w, x).reshape(batch_size, 4 * self.d_model)  # [B, 4*d]

        valid_f = valid.to(dtype=x.dtype).unsqueeze(-1)  # [B, L, 1]
        valid_cnt = valid_f.sum(dim=1).clamp(min=1.0)
        mean_pool = (x * valid_f).sum(dim=1) / valid_cnt  # [B, d]

        if torch.onnx.is_in_onnx_export():
            # Right-aligned history places the latest valid event at slot L-1.
            last_tok = x[:, -1, :]
        else:
            last_idx = torch.where(valid, self._pos_idx, -1).amax(dim=1).clamp(min=0)
            last_tok = torch.gather(
                x,
                1,
                last_idx.view(batch_size, 1, 1).expand(batch_size, 1, self.d_model),
            ).squeeze(1)

        pooled = self.readout_norm(
            self.readout_proj(torch.cat([seat_pooled, mean_pool, last_tok], dim=-1))
        )
        return pooled * has_any.to(dtype=pooled.dtype)


# ---------------------------------------------------------------------------
# Public Modules (StateEncoder, ActionEncoder, 3-Round Interaction, Heads)
# ---------------------------------------------------------------------------


class PublicStateEncoderV5(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.native_shared_4p = bool(config.native_shared_4p)
        s_h = config.state_hidden_dim
        d = config.d_model

        state_in_dim = (
            int(config.state_dim) + int(config.partner_state_dim)
            if self.native_shared_4p
            else int(config.state_dim)
        )
        self.state_in = nn.Linear(state_in_dim, s_h)
        self.state_in_norm = nn.LayerNorm(s_h)
        self.state_act = nn.SiLU()
        self.state_blocks = nn.ModuleList(
            [ResMLPBlock(s_h, config.state_res_hidden_dim) for _ in range(config.state_num_res_blocks)]
        )
        _init_linear(self.state_in, gain=math.sqrt(2.0))
        _init_layernorm(self.state_in_norm)

        self.use_card_conv = bool(config.use_card_conv)
        if self.use_card_conv:
            c = int(config.card_conv_channels)
            c_out = int(config.card_out_dim)
            card_in_ch = 36 if self.native_shared_4p else 28
            self.card_conv1 = nn.Conv1d(card_in_ch, c, kernel_size=3, padding=1)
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

        self.history_encoder = HistoryTransformerEncoderV5(config)
        hist_out_dim = int(config.history_d_model)

        self.fuse_proj = nn.Linear(s_h + card_dim + hist_out_dim, d)
        self.fuse_norm = nn.LayerNorm(d)
        self.fuse_act = nn.SiLU()
        self.fuse_blocks = nn.ModuleList([ResMLPBlock(d, d) for _ in range(2)])
        _init_linear(self.fuse_proj, gain=math.sqrt(2.0))
        _init_layernorm(self.fuse_norm)

    def _encode_card_grid(
        self,
        state_vec: Tensor,
        *,
        partner_nat: Tensor | None = None,
        partner_lvl: Tensor | None = None,
        enemy_nat: Tensor | None = None,
        enemy_lvl: Tensor | None = None,
    ) -> Tensor:
        b = int(state_vec.shape[0])
        p0 = state_vec[:, STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + 52].view(b, 4, 13)
        p1 = state_vec[:, STATE_OFFSET_MY_HAND_LVL : STATE_OFFSET_MY_HAND_LVL + 52].view(b, 4, 13)
        po = STATE_OFFSET_PLAYED_OTHERS
        p_pl0 = state_vec[:, po : po + 52].view(b, 4, 13)
        p_pl1 = state_vec[:, po + CARD_DIM : po + CARD_DIM + 52].view(b, 4, 13)
        p_pl2 = state_vec[:, po + 2 * CARD_DIM : po + 2 * CARD_DIM + 52].view(b, 4, 13)

        if self.native_shared_4p:
            assert partner_nat is not None and partner_lvl is not None
            assert enemy_nat is not None and enemy_lvl is not None
            pp0 = partner_nat[:, :52].view(b, 4, 13)
            pp1 = partner_lvl[:, :52].view(b, 4, 13)
            pe0 = enemy_nat[:, :52].view(b, 4, 13)
            pe1 = enemy_lvl[:, :52].view(b, 4, 13)
            grid = torch.cat([p0, p1, pp0, pp1, pe0, pe1, p_pl0, p_pl1, p_pl2], dim=1)  # [B, 36, 13]
        else:
            p2 = state_vec[:, STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + 52].view(b, 4, 13)
            p3 = state_vec[:, STATE_OFFSET_UNSEEN_LVL : STATE_OFFSET_UNSEEN_LVL + 52].view(b, 4, 13)
            grid = torch.cat([p0, p1, p2, p3, p_pl0, p_pl1, p_pl2], dim=1)  # [B, 28, 13]
        h = self.card_act1(self.card_conv1(grid))
        h = self.card_act2(self.card_conv2(h))
        return self.card_out_act(self.card_norm(self.card_proj(h.flatten(1))))

    def forward(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        partner_state: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(state_vec.shape[0])
        if batch_size == 0:
            return state_vec.new_empty((0, self.config.d_model))

        partner_nat: Tensor | None = None
        partner_lvl: Tensor | None = None
        enemy_nat: Tensor | None = None
        enemy_lvl: Tensor | None = None

        if self.native_shared_4p:
            if partner_state is None:
                raise ValueError("native_shared_4p=True requires partner_state in PublicStateEncoderV5")
            ps_w = partner_state if partner_state.dtype == state_vec.dtype else partner_state.to(dtype=state_vec.dtype)
            partner_nat = ps_w[:, PARTNER_STATE_OFFSET_HAND_NAT : PARTNER_STATE_OFFSET_HAND_NAT + CARD_DIM]
            partner_lvl = ps_w[:, PARTNER_STATE_OFFSET_HAND_LVL : PARTNER_STATE_OFFSET_HAND_LVL + CARD_DIM]
            unseen_nat = state_vec[:, STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + CARD_DIM]
            unseen_lvl = state_vec[:, STATE_OFFSET_UNSEEN_LVL : STATE_OFFSET_UNSEEN_LVL + CARD_DIM]
            enemy_nat = (unseen_nat - partner_nat).clamp(min=0.0, max=1.0)
            enemy_lvl = (unseen_lvl - partner_lvl).clamp(min=0.0, max=1.0)
            state_input = torch.cat(
                [
                    state_vec[:, :STATE_OFFSET_UNSEEN_NAT],
                    enemy_nat,
                    enemy_lvl,
                    state_vec[:, STATE_OFFSET_PLAYED_OTHERS:],
                    ps_w,
                ],
                dim=-1,
            )  # [B, 738]
        else:
            state_input = state_vec

        x = self.state_act(self.state_in_norm(self.state_in(state_input)))
        for block in self.state_blocks:
            x = block(x)

        h_hist = self.history_encoder(history_seq)
        if self.use_card_conv:
            h_card = self._encode_card_grid(
                state_vec,
                partner_nat=partner_nat,
                partner_lvl=partner_lvl,
                enemy_nat=enemy_nat,
                enemy_lvl=enemy_lvl,
            )
            cat_feat = torch.cat([x, h_card, h_hist], dim=-1)
        else:
            cat_feat = torch.cat([x, h_hist], dim=-1)

        fused = self.fuse_act(self.fuse_norm(self.fuse_proj(cat_feat)))
        for block in self.fuse_blocks:
            fused = block(fused)
        return fused


class ActionEncoderV5(nn.Module):
    def __init__(self, config: ModelConfig, *, in_dim: int) -> None:
        super().__init__()
        self.config = config
        self.in_dim = int(in_dim)
        d_a = config.d_action
        self.in_proj = nn.Linear(self.in_dim, d_a)
        self.in_norm = nn.LayerNorm(d_a)
        self.in_act = nn.SiLU()
        self.blocks = nn.ModuleList(
            [ResMLPBlock(d_a, config.action_res_hidden_dim) for _ in range(config.action_num_res_blocks)]
        )
        _init_linear(self.in_proj, gain=math.sqrt(2.0))
        _init_layernorm(self.in_norm)

    def forward(self, expanded_actions: Tensor) -> Tensor:
        if expanded_actions.shape[0] == 0:
            return expanded_actions.new_empty((0, self.config.d_action))
        x = self.in_act(self.in_norm(self.in_proj(expanded_actions)))
        for block in self.blocks:
            x = block(x)
        return x


class MultiQueryAttnPoolV5(nn.Module):
    """Strictly O(M * total_N) state-conditioned multi-query attention pooling (ISAB / Perceiver)."""

    def __init__(self, d_state: int, d_action: int, num_queries: int = 8, query_dim: int = 64) -> None:
        super().__init__()
        self.d_state = int(d_state)
        self.d_action = int(d_action)
        self.num_queries = int(num_queries)
        self.query_dim = int(query_dim)
        self.scale = self.query_dim ** -0.5

        q_total = self.num_queries * self.query_dim
        self.q_proj = nn.Linear(self.d_state, q_total)
        self.kv_proj = nn.Linear(self.d_action, 2 * self.query_dim)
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
        if batch_size == 0 or total_n == 0:
            return h_s.new_zeros((batch_size, self.d_action))

        q = self.q_proj(h_s).view(batch_size, self.num_queries, self.query_dim)
        k, v = self.kv_proj(u).chunk(2, dim=-1)

        proj_dtype = q.dtype
        use_fp32 = proj_dtype in (torch.float16, torch.bfloat16)
        q_w = q.float() if use_fp32 else q
        k_w = k.float() if use_fp32 else k
        v_w = v.float() if use_fp32 else v
        q_total = self.num_queries * self.query_dim

        if batch_size == 1 and (not torch.is_grad_enabled() or torch.onnx.is_in_onnx_export()):
            attn_scores = torch.matmul(k_w, q_w.squeeze(0).transpose(0, 1)) * self.scale  # [N, M]
            attn_weights = torch.softmax(attn_scores, dim=0)
            pooled_w = torch.matmul(attn_weights.transpose(0, 1), v_w).reshape(1, q_total)
            return self.out_proj(pooled_w.to(dtype=proj_dtype))

        if seg_ids is None:
            seg_ids, _ = offsets_to_seg_ids(action_offsets, total_n=total_n)
        attn_scores = (q_w[seg_ids] * k_w.unsqueeze(1)).sum(dim=-1) * self.scale
        attn_weights = segment_softmax(attn_scores, action_offsets)
        pooled_w = segment_sum(
            attn_weights.unsqueeze(-1) * v_w.unsqueeze(1), seg_ids, batch_size
        ).reshape(batch_size, q_total)
        return self.out_proj(pooled_w.to(dtype=proj_dtype))


def _kind_balanced_pool_with_own_max_batched(
    u: Tensor,
    seg_ids: Tensor,
    batch_size: int,
    kind_idx: Tensor,
) -> tuple[Tensor, Tensor]:
    """Strictly O(total_N) per-kind max-then-mean pool PLUS per-action own-kind maximum."""
    total_n, d_a = int(u.shape[0]), int(u.shape[1])
    out_dtype = u.dtype
    u_w = u.float() if out_dtype in (torch.float16, torch.bfloat16) else u
    num_kinds = ACTION_KIND_DIM

    combined = seg_ids * num_kinds + kind_idx
    num_slots = batch_size * num_kinds

    counts = torch.zeros((num_slots,), dtype=torch.int32, device=u.device)
    counts.scatter_add_(0, combined, torch.ones((total_n,), dtype=torch.int32, device=u.device))
    present = (counts > 0).view(batch_size, num_kinds)

    kind_max_flat = u_w.new_zeros((num_slots, d_a)).scatter_reduce(
        0,
        combined.unsqueeze(-1).expand(-1, d_a),
        u_w,
        reduce="amax",
        include_self=False,
    )
    own_kind_max = kind_max_flat[combined].to(dtype=out_dtype)  # [total_N, d_a]

    kind_max = kind_max_flat.view(batch_size, num_kinds, d_a)
    present_f = present.to(dtype=u_w.dtype)
    num_present = present_f.sum(dim=1, keepdim=True).clamp(min=1.0)
    pooled = (kind_max * present_f.unsqueeze(-1)).sum(dim=1) / num_present  # [B, d_a]
    return pooled.to(dtype=out_dtype), own_kind_max


def _kind_balanced_pool_with_own_max_single(
    u: Tensor,
    kind_oh: Tensor,
) -> tuple[Tensor, Tensor]:
    """ONNX opset-18 safe single-step (B=1) exact equivalent of batched kind-max pool + own-kind max."""
    out_dtype = u.dtype
    u_w = u.float() if out_dtype in (torch.float16, torch.bfloat16) else u
    kh = kind_oh.float() if out_dtype in (torch.float16, torch.bfloat16) else kind_oh  # [N, 11]
    kind_mask = kh.transpose(0, 1)  # [11, N]
    kind_present = (kind_mask.sum(dim=1, keepdim=True) > 0.5).to(dtype=u_w.dtype)  # [11, 1]
    num_present = kind_present.sum().clamp(min=1.0)
    kind_neg = (1.0 - kind_mask).unsqueeze(-1) * (-1e4)  # [11, N, 1]
    kind_max_all = (u_w.unsqueeze(0) + kind_neg).amax(dim=1)  # [11, d_a]
    kind_max_clean = kind_max_all * kind_present  # zero absent kinds cleanly
    pooled = kind_max_clean.sum(dim=0, keepdim=True) / num_present  # [1, d_a]
    own_kind_max = torch.matmul(kh, kind_max_clean)  # [N, d_a]
    return pooled.to(dtype=out_dtype), own_kind_max.to(dtype=out_dtype)


class ActionSetInteractionRoundV5(nn.Module):
    """One strictly O(total_N) round: FiLM + [Mean, Max, KindBal, M=8 Attn] + Global & Own-Kind RelCmp."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.use_own_kind_rel_cmp = bool(config.use_own_kind_rel_cmp)
        d_s = config.d_model
        d_a = config.d_action

        self.film_fc1 = nn.Linear(d_s, config.film_hidden_dim)
        self.film_act = nn.SiLU()
        self.film_fc2 = nn.Linear(config.film_hidden_dim, 2 * d_a)
        self.film_norm = nn.LayerNorm(d_a)

        self.attn_pool = MultiQueryAttnPoolV5(
            d_state=d_s,
            d_action=d_a,
            num_queries=config.num_inducing_queries,
            query_dim=config.query_dim,
        )

        ctx_in_dim = 4 * d_a + d_s
        self.ctx_norm = nn.LayerNorm(ctx_in_dim)
        self.ctx_fc1 = nn.Linear(ctx_in_dim, config.ctx_hidden_dim)
        self.ctx_act = nn.SiLU()
        self.ctx_fc2 = nn.Linear(config.ctx_hidden_dim, 2 * d_a)

        rel_in_dim = (5 * d_a) if self.use_own_kind_rel_cmp else (4 * d_a)
        self.rel_proj = nn.Linear(rel_in_dim, d_a)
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
        kind_oh: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(h_s.shape[0])
        gamma, beta = self.film_fc2(self.film_act(self.film_fc1(h_s))).chunk(2, dim=-1)

        if batch_size == 1 and (not torch.is_grad_enabled() or torch.onnx.is_in_onnx_export()):
            assert kind_oh is not None
            u = self.film_norm(u_in * (1.0 + gamma) + beta)
            use_fp32_mean = u.dtype in (torch.float16, torch.bfloat16)
            pool_mean = (
                u.float().mean(dim=0, keepdim=True).to(dtype=u.dtype)
                if use_fp32_mean
                else u.mean(dim=0, keepdim=True)
            )
            pool_max = u.amax(dim=0, keepdim=True)
            pool_kind_bal, own_kind_max = _kind_balanced_pool_with_own_max_single(u, kind_oh)
            pool_attn = self.attn_pool(h_s, u, action_offsets, seg_ids=None)

            ctx_in = torch.cat([pool_mean, pool_max, pool_kind_bal, pool_attn, h_s], dim=-1)
            ctx_add, ctx_gate = self.ctx_fc2(self.ctx_act(self.ctx_fc1(self.ctx_norm(ctx_in)))).chunk(2, dim=-1)

            if self.use_own_kind_rel_cmp:
                rel_feat = torch.cat(
                    [u, u - pool_max, u - own_kind_max, u * torch.sigmoid(ctx_gate), ctx_add.expand_as(u)],
                    dim=-1,
                )
            else:
                rel_feat = torch.cat(
                    [u, u - pool_max, u * torch.sigmoid(ctx_gate), ctx_add.expand_as(u)],
                    dim=-1,
                )
            return self.post_block(u_in + self.rel_norm(self.rel_proj(rel_feat)))

        assert seg_ids is not None and lengths is not None and kind_idx is not None
        u = self.film_norm(u_in * (1.0 + gamma[seg_ids]) + beta[seg_ids])
        use_fp32_mean = u.dtype in (torch.float16, torch.bfloat16)
        pool_mean = (
            segment_mean(u.float(), seg_ids, lengths).to(dtype=u.dtype)
            if use_fp32_mean
            else segment_mean(u, seg_ids, lengths)
        )
        pool_max = segment_max(u, seg_ids, batch_size)
        pool_kind_bal, own_kind_max = _kind_balanced_pool_with_own_max_batched(u, seg_ids, batch_size, kind_idx)
        pool_attn = self.attn_pool(h_s, u, action_offsets, seg_ids=seg_ids)

        ctx_in = torch.cat([pool_mean, pool_max, pool_kind_bal, pool_attn, h_s], dim=-1)
        ctx_add, ctx_gate = self.ctx_fc2(self.ctx_act(self.ctx_fc1(self.ctx_norm(ctx_in)))).chunk(2, dim=-1)

        if self.use_own_kind_rel_cmp:
            rel_feat = torch.cat(
                [
                    u,
                    u - pool_max[seg_ids],
                    u - own_kind_max,
                    u * torch.sigmoid(ctx_gate[seg_ids]),
                    ctx_add[seg_ids],
                ],
                dim=-1,
            )
        else:
            rel_feat = torch.cat(
                [u, u - pool_max[seg_ids], u * torch.sigmoid(ctx_gate[seg_ids]), ctx_add[seg_ids]],
                dim=-1,
            )
        return self.post_block(u_in + self.rel_norm(self.rel_proj(rel_feat)))


class ActionSetInteractionV5(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.rounds = nn.ModuleList(
            [ActionSetInteractionRoundV5(config) for _ in range(config.interaction_rounds)]
        )

    def forward(
        self,
        h_s: Tensor,
        h_a: Tensor,
        action_offsets: Tensor,
        *,
        kind_idx: Tensor | None = None,
        kind_oh: Tensor | None = None,
        seg_ids: Tensor | None = None,
        lengths: Tensor | None = None,
    ) -> Tensor:
        batch_size = int(h_s.shape[0])
        total_n = int(h_a.shape[0])
        if batch_size == 0 or total_n == 0:
            return h_a.new_empty((0, self.config.d_action))

        if not (batch_size == 1 and (not torch.is_grad_enabled() or torch.onnx.is_in_onnx_export())):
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
                kind_oh=kind_oh,
            )
        return u


class PolicyHeadV5(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        d_a = config.d_action
        self.blocks = nn.ModuleList(
            [ResMLPBlock(d_a, config.policy_res_hidden_dim) for _ in range(config.policy_res_blocks)]
        )
        self.norm = nn.LayerNorm(d_a)
        self.fc1 = nn.Linear(d_a, config.policy_head_hidden)
        self.act = nn.SiLU()
        self.out = nn.Linear(config.policy_head_hidden, 1)
        _init_layernorm(self.norm)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        _init_linear(self.out, gain=0.01)

    def forward(self, fused_actions: Tensor) -> Tensor:
        if fused_actions.shape[0] == 0:
            return fused_actions.new_empty((0,))
        x = fused_actions
        for block in self.blocks:
            x = block(x)
        return self.out(self.act(self.fc1(self.norm(x)))).squeeze(-1)


class PublicValueHeadV5(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(config.d_model)
        self.fc1 = nn.Linear(config.d_model, config.v_pub_hidden_1)
        self.act1 = nn.SiLU()
        self.fc2 = nn.Linear(config.v_pub_hidden_1, config.v_pub_hidden_2)
        self.act2 = nn.SiLU()
        self.out = nn.Linear(config.v_pub_hidden_2, 1)
        _init_layernorm(self.norm)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        _init_linear(self.fc2, gain=math.sqrt(2.0))
        _init_linear(self.out, gain=0.1)

    def forward(self, h_s: Tensor) -> Tensor:
        if h_s.shape[0] == 0:
            return h_s.new_empty((0,))
        return self.out(self.act2(self.fc2(self.act1(self.fc1(self.norm(h_s)))))).squeeze(-1)


class BeliefHeadV5(nn.Module):
    """Conserved `3 x 16 + 15` belief head."""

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
        x = self.act2(self.fc2(self.act1(self.fc1(self.norm(h_s)))))
        dist_logits = self.dist_out(x).view(batch_size, self.belief_seats, self.belief_cats)
        bomb_logits = self.bomb_out(x)
        return dist_logits, bomb_logits


class PrivilegedOracleCriticV5(nn.Module):
    """Training-only, 100% parameter- & storage-disjoint privileged critic `V*(full_state, hist_128)`."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        pm_dim = config.oracle_partner_emb_dim
        g_h = config.oracle_gru_hidden
        h = config.oracle_hidden_dim
        head_h = config.oracle_head_hidden

        self.partner_mode_emb = nn.Embedding(config.num_partner_modes, pm_dim)
        self.opp_bucket_emb = nn.Embedding(config.num_opponent_buckets, h)
        self.opp_bucket_bias = nn.Embedding(config.num_opponent_buckets, 1)
        self.history_gru = nn.GRU(
            input_size=config.history_dim,
            hidden_size=g_h,
            num_layers=1,
            batch_first=True,
        )
        self.history_norm = nn.LayerNorm(g_h)

        self.in_proj = nn.Linear(config.full_state_dim + pm_dim + g_h, h)
        self.in_norm = nn.LayerNorm(h)
        self.in_act = nn.SiLU()
        self.blocks = nn.ModuleList(
            [ResMLPBlock(h, config.oracle_res_hidden_dim) for _ in range(config.oracle_num_res_blocks)]
        )
        self.out_norm = nn.LayerNorm(h)
        self.head_fc = nn.Linear(h, head_h)
        self.head_act = nn.SiLU()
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
        if batch_size == 0:
            return full_state.new_empty((0,))
        pm_idx = partner_mode.to(dtype=torch.long)
        opp_idx = torch.zeros_like(pm_idx) if opponent_bucket is None else opponent_bucket.to(dtype=torch.long)

        pm_emb = self.partner_mode_emb(pm_idx)
        _, h_n = self.history_gru(history_seq)
        h_hist = self.history_norm(h_n[-1])

        x = self.in_act(self.in_norm(self.in_proj(torch.cat([full_state, pm_emb, h_hist], dim=-1))))
        x = x + self.opp_bucket_emb(opp_idx)
        for block in self.blocks:
            x = block(x)
        val = self.out(self.head_act(self.head_fc(self.out_norm(x)))).squeeze(-1)
        return val + self.opp_bucket_bias(opp_idx).squeeze(-1)


# ---------------------------------------------------------------------------
# Top-Level DanKSv5Net (~20.5M Deployable)
# ---------------------------------------------------------------------------


class PartnerStateResidualEncoderV5(nn.Module):
    """Zero-initialized residual branch encoding partner's exact hand + struct + team bounds (`132 -> d_model`)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(int(in_dim))
        self.fc1 = nn.Linear(int(in_dim), int(hidden_dim))
        self.act1 = nn.SiLU()
        self.block = ResMLPBlock(int(hidden_dim), int(hidden_dim))
        self.out_norm = nn.LayerNorm(int(hidden_dim))
        self.out_proj = nn.Linear(int(hidden_dim), int(out_dim))

        _init_layernorm(self.in_norm)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        _init_layernorm(self.out_norm)
        _init_linear(self.out_proj, gain=0.0)

    def forward(self, partner_state: Tensor) -> Tensor:
        if partner_state.shape[0] == 0:
            return partner_state.new_empty((0, self.out_proj.out_features))
        x = self.act1(self.fc1(self.in_norm(partner_state)))
        x = self.block(x)
        return self.out_proj(self.out_norm(x))


class PartnerSynergyResidualEncoderV5(nn.Module):
    """Zero-initialized O(total_N) residual branch encoding exact per-action partner synergy (`16 -> d_action`)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.in_norm = nn.LayerNorm(int(in_dim))
        self.fc1 = nn.Linear(int(in_dim), int(hidden_dim))
        self.act1 = nn.SiLU()
        self.out_proj = nn.Linear(int(hidden_dim), int(out_dim))

        _init_layernorm(self.in_norm)
        _init_linear(self.fc1, gain=math.sqrt(2.0))
        _init_linear(self.out_proj, gain=0.0)

    def forward(self, action_synergy: Tensor) -> Tensor:
        if action_synergy.shape[0] == 0:
            return action_synergy.new_empty((0, self.out_proj.out_features))
        return self.out_proj(self.act1(self.fc1(self.in_norm(action_synergy))))


def apply_partner_belief_override(
    b_dist_logits: Tensor,
    b_bomb_logits: Tensor,
    partner_belief_gt: Tensor,
) -> tuple[Tensor, Tensor]:
    """Overwrite partner belief seat (slot 1) with exact ground-truth and renormalize 2-enemy seats.

    Strictly detached float32 and ONNX opset-18 safe (zero in-place writes, zero div-by-zero).
    """
    batch_size = int(b_dist_logits.shape[0])
    p_part = partner_belief_gt[:, :16].detach().float().clamp(min=0.0, max=1.0)
    opp_logits = torch.stack(
        [b_dist_logits[:, 0, :], b_dist_logits[:, 2, :]], dim=1
    ).detach().float()
    opp_cond = F.softmax(opp_logits, dim=1)
    opp_rem = (1.0 - p_part).clamp(min=0.0, max=1.0)
    b_dist_probs = torch.stack(
        [opp_cond[:, 0, :] * opp_rem, p_part, opp_cond[:, 1, :] * opp_rem],
        dim=1,
    )

    raw_bb = torch.sigmoid(b_bomb_logits.detach().float()).view(batch_size, 5, 3)
    p_threats = partner_belief_gt[:, 16:21].detach().float().clamp(min=0.0, max=1.0)
    b_bomb_probs = torch.stack(
        [raw_bb[:, :, 0], p_threats, raw_bb[:, :, 2]],
        dim=2,
    ).reshape(batch_size, 15)
    return b_dist_probs, b_bomb_probs


def apply_native_2enemy_belief(
    state_vec: Tensor,
    b_dist_logits: Tensor,
    b_bomb_logits: Tensor,
    partner_belief_gt: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Compute exact 2-enemy conserved belief with hard 0/1 3-player endgame clamping.

    Strictly detached float32 and ONNX opset-18 safe (zero in-place writes, zero NonZero).
    """
    batch_size = int(b_dist_logits.shape[0])
    next_alive = (
        state_vec[:, STATE_OFFSET_PUBLIC_COUNTS + 1 : STATE_OFFSET_PUBLIC_COUNTS + 2]
        .detach()
        .float()
        > 1e-4
    ).float()
    prev_alive = (
        state_vec[:, STATE_OFFSET_PUBLIC_COUNTS + 3 : STATE_OFFSET_PUBLIC_COUNTS + 4]
        .detach()
        .float()
        > 1e-4
    ).float()

    both_alive = next_alive * prev_alive
    only_next = next_alive * (1.0 - prev_alive)
    only_prev = prev_alive * (1.0 - next_alive)

    opp_logits = torch.stack(
        [b_dist_logits[:, 0, :], b_dist_logits[:, 2, :]], dim=1
    ).detach().float()
    opp_cond = F.softmax(opp_logits, dim=1)

    e_next = both_alive * opp_cond[:, 0, :] + only_next
    e_prev = both_alive * opp_cond[:, 1, :] + only_prev
    if partner_belief_gt is not None:
        p_part = partner_belief_gt[:, :16].detach().float().clamp(min=0.0, max=1.0)
    else:
        p_part = torch.zeros_like(e_next)
    b_dist_probs = torch.stack([e_next, p_part, e_prev], dim=1)

    raw_bb = torch.sigmoid(b_bomb_logits.detach().float()).view(batch_size, 5, 3)
    next_thr = raw_bb[:, :, 0] * next_alive
    prev_thr = raw_bb[:, :, 2] * prev_alive
    if partner_belief_gt is not None:
        part_thr = partner_belief_gt[:, 16:21].detach().float().clamp(min=0.0, max=1.0)
    else:
        part_thr = raw_bb[:, :, 1]
    b_bomb_probs = torch.stack([next_thr, part_thr, prev_thr], dim=2).reshape(batch_size, 15)
    return b_dist_probs, b_bomb_probs


class DanKSv5Net(nn.Module):
    """DanKS v5.0 strictly O(N) pure-neural Actor-Critic with Per-Action Belief Coupling."""

    def __init__(
        self,
        config: ModelConfig | None = None,
        *,
        deploy_only: bool = False,
    ) -> None:
        super().__init__()
        self.config: ModelConfig = config if config is not None else ModelConfig()
        self.deploy_only: bool = bool(deploy_only)

        self.action_expander = GPUActionFeatureExpanderV5(
            action_dim=self.config.action_dim,
            use_per_action_belief=self.config.use_per_action_belief,
            native_shared_4p=self.config.native_shared_4p,
            use_native_action_synergy=(
                self.config.native_shared_4p and self.config.use_partner_action_synergy
            ),
            partner_synergy_dim=self.config.partner_synergy_dim,
        )
        self.state_encoder = PublicStateEncoderV5(self.config)
        self.action_encoder = ActionEncoderV5(
            self.config,
            in_dim=self.action_expander.expanded_dim,
        )
        self.interaction = ActionSetInteractionV5(self.config)
        self.policy_head = PolicyHeadV5(self.config)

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

        self.partner_state_encoder: PartnerStateResidualEncoderV5 | None = (
            PartnerStateResidualEncoderV5(
                in_dim=self.config.partner_state_dim,
                hidden_dim=self.config.partner_hidden_dim,
                out_dim=self.config.d_model,
            )
            if (self.config.shared_partner_hand and not self.config.native_shared_4p)
            else None
        )
        self.partner_synergy_encoder: PartnerSynergyResidualEncoderV5 | None = (
            PartnerSynergyResidualEncoderV5(
                in_dim=self.config.partner_synergy_dim,
                hidden_dim=self.config.partner_synergy_hidden_dim,
                out_dim=self.config.d_action,
            )
            if (
                self.config.shared_partner_hand
                and self.config.use_partner_action_synergy
                and not self.config.native_shared_4p
            )
            else None
        )

        self.v_pub_head = PublicValueHeadV5(self.config)
        self.belief_head: BeliefHeadV5 | None = (
            None if (self.deploy_only and not self.config.use_belief_in_actor) else BeliefHeadV5(self.config)
        )
        self.oracle_critic: PrivilegedOracleCriticV5 | None = (
            None if self.deploy_only else PrivilegedOracleCriticV5(self.config)
        )
        self.assert_oracle_disjoint()

    def base_actor_backbone_parameters(self) -> list[nn.Parameter]:
        mods: list[nn.Module] = [
            self.state_encoder,
            self.action_encoder,
            self.interaction,
            self.policy_head,
        ]
        if self.belief_actor_proj is not None:
            mods.append(self.belief_actor_proj)
        params: list[nn.Parameter] = []
        for m in mods:
            params.extend(m.parameters())
        return params

    def partner_adapter_parameters(self) -> list[nn.Parameter]:
        mods: list[nn.Module] = []
        if self.partner_state_encoder is not None:
            mods.append(self.partner_state_encoder)
        if self.partner_synergy_encoder is not None:
            mods.append(self.partner_synergy_encoder)
        params: list[nn.Parameter] = []
        for m in mods:
            params.extend(m.parameters())
        return params

    def actor_backbone_parameters(self) -> list[nn.Parameter]:
        return self.base_actor_backbone_parameters() + self.partner_adapter_parameters()

    def actor_parameters(self) -> list[nn.Parameter]:
        return self.actor_backbone_parameters()

    def v_pub_parameters(self) -> list[nn.Parameter]:
        return list(self.v_pub_head.parameters())

    def belief_parameters(self) -> list[nn.Parameter]:
        return [] if self.belief_head is None else list(self.belief_head.parameters())

    def deploy_parameters(self) -> list[nn.Parameter]:
        params = self.actor_backbone_parameters() + self.v_pub_parameters()
        if self.config.use_belief_in_actor:
            params = params + self.belief_parameters()
        return params

    def public_parameters(self) -> list[nn.Parameter]:
        return self.actor_backbone_parameters() + self.v_pub_parameters() + self.belief_parameters()

    def oracle_critic_parameters(self) -> list[nn.Parameter]:
        return [] if self.oracle_critic is None else list(self.oracle_critic.parameters())

    def parameter_counts(self) -> dict[str, int]:
        def _cnt(mod: nn.Module | None) -> int:
            return 0 if mod is None else sum(p.numel() for p in mod.parameters())

        state_n = _cnt(self.state_encoder)
        action_n = _cnt(self.action_encoder)
        inter_n = _cnt(self.interaction)
        policy_n = _cnt(self.policy_head)
        belief_actor_n = _cnt(self.belief_actor_proj)
        partner_state_n = _cnt(self.partner_state_encoder)
        partner_syn_n = _cnt(self.partner_synergy_encoder)
        v_pub_n = _cnt(self.v_pub_head)
        belief_n = _cnt(self.belief_head)
        oracle_n = _cnt(self.oracle_critic)
        deploy_n = (
            state_n + action_n + inter_n + policy_n + belief_actor_n
            + partner_state_n + partner_syn_n + v_pub_n
            + (belief_n if self.config.use_belief_in_actor else 0)
        )
        public_n = (
            state_n + action_n + inter_n + policy_n + belief_actor_n
            + partner_state_n + partner_syn_n + v_pub_n + belief_n
        )
        return {
            "state_encoder": state_n,
            "action_encoder": action_n,
            "interaction": inter_n,
            "policy_head": policy_n,
            "belief_actor_proj": belief_actor_n,
            "partner_state_encoder": partner_state_n,
            "partner_synergy_encoder": partner_syn_n,
            "v_pub_head": v_pub_n,
            "belief_head": belief_n,
            "oracle_critic": oracle_n,
            "deploy_total": deploy_n,
            "public_total": public_n,
            "total": public_n + oracle_n,
        }

    def assert_oracle_disjoint(self) -> None:
        pub_set = set(self.public_parameters())
        oracle_set = set(self.oracle_critic_parameters())
        all_set = set(self.parameters())
        if not pub_set.isdisjoint(oracle_set):
            raise AssertionError("Public and PrivilegedOracleCritic parameters overlap!")
        if (pub_set | oracle_set) != all_set:
            raise AssertionError("Public + OracleCritic does not partition parameters!")
        pub_ptrs = {p.untyped_storage().data_ptr() for p in pub_set if p.untyped_storage().nbytes() > 0}
        orc_ptrs = {p.untyped_storage().data_ptr() for p in oracle_set if p.untyped_storage().nbytes() > 0}
        if not pub_ptrs.isdisjoint(orc_ptrs):
            raise AssertionError("Public and PrivilegedOracleCritic share tensor storage!")

    def forward_public(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
        *,
        return_belief: bool = True,
        detach_v_pub: bool = False,
        partner_state: Tensor | None = None,
        partner_belief_gt: Tensor | None = None,
        action_synergy: Tensor | None = None,
    ) -> PublicForwardOutput:
        batch_size = int(state_vec.shape[0])
        total_n = int(flat_actions.shape[0])

        h_s = self.state_encoder(
            state_vec,
            history_seq,
            partner_state=(partner_state if self.config.native_shared_4p else None),
        )

        belief_dist_logits: Tensor | None = None
        belief_bomb_logits: Tensor | None = None
        b_dist_probs: Tensor | None = None
        b_bomb_probs: Tensor | None = None

        if self.config.use_belief_in_actor:
            assert self.belief_head is not None and self.belief_actor_proj is not None
            b_dist, b_bomb = self.belief_head(h_s)
            if return_belief:
                belief_dist_logits, belief_bomb_logits = b_dist, b_bomb
            if batch_size > 0:
                if self.config.native_shared_4p:
                    b_dist_probs, b_bomb_probs = apply_native_2enemy_belief(
                        state_vec, b_dist, b_bomb, partner_belief_gt
                    )
                elif self.config.use_partner_belief_override and partner_belief_gt is not None:
                    b_dist_probs, b_bomb_probs = apply_partner_belief_override(
                        b_dist, b_bomb, partner_belief_gt
                    )
                else:
                    b_dist_probs = F.softmax(b_dist.detach().float(), dim=1)       # [B, 3, 16]
                    b_bomb_probs = torch.sigmoid(b_bomb.detach().float())          # [B, 15]
                b_probs_flat = torch.cat(
                    [b_dist_probs.reshape(batch_size, -1), b_bomb_probs], dim=-1
                ).to(dtype=h_s.dtype)
                h_s_actor = h_s + self.belief_actor_proj(b_probs_flat)
            else:
                h_s_actor = h_s
        else:
            h_s_actor = h_s
            if return_belief and self.belief_head is not None:
                belief_dist_logits, belief_bomb_logits = self.belief_head(h_s)

        if self.partner_state_encoder is not None and partner_state is not None and batch_size > 0:
            ps_w = partner_state if partner_state.dtype == h_s_actor.dtype else partner_state.to(dtype=h_s_actor.dtype)
            h_s_actor = h_s_actor + self.partner_state_encoder(ps_w)

        if batch_size == 0 or total_n == 0:
            seg_ids: Tensor | None = None
            lengths: Tensor | None = None
            kind_idx: Tensor | None = None
            kind_oh: Tensor | None = None
            expanded_actions = flat_actions.new_empty((0, self.action_expander.expanded_dim))
        else:
            is_single = batch_size == 1 and (not torch.is_grad_enabled() or torch.onnx.is_in_onnx_export())
            if is_single:
                seg_ids = None
                lengths = None
            else:
                seg_ids, lengths = offsets_to_seg_ids(action_offsets, total_n=total_n)
            expanded_actions = self.action_expander(
                state_vec,
                flat_actions,
                b_dist_probs=b_dist_probs,
                b_bomb_probs=b_bomb_probs,
                seg_ids=seg_ids,
                action_offsets=action_offsets,
                partner_state=(partner_state if self.config.native_shared_4p else None),
                action_synergy=(action_synergy if self.config.native_shared_4p else None),
            )
            kind_oh = flat_actions[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + ACTION_KIND_DIM]
            kind_idx = None if is_single else kind_oh.argmax(dim=-1)

        h_a = self.action_encoder(expanded_actions)
        if self.partner_synergy_encoder is not None and action_synergy is not None and total_n > 0:
            syn_w = action_synergy if action_synergy.dtype == h_a.dtype else action_synergy.to(dtype=h_a.dtype)
            h_a = h_a + self.partner_synergy_encoder(syn_w)
        fused = self.interaction(
            h_s_actor,
            h_a,
            action_offsets,
            kind_idx=kind_idx,
            kind_oh=kind_oh,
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

    @torch.no_grad()
    def act_single_step(
        self,
        state_vec: Tensor | np.ndarray,
        history_seq: Tensor | np.ndarray,
        action_mat: Tensor | np.ndarray,
        *,
        temperature: float = 0.0,
        partner_state: Tensor | np.ndarray | None = None,
        partner_belief_gt: Tensor | np.ndarray | None = None,
        action_synergy: Tensor | np.ndarray | None = None,
    ) -> SingleStepAction:
        num_actions = int(action_mat.shape[0])
        if num_actions == 1:
            return SingleStepAction(chosen_idx=0, logp=0.0, v_pub=None, skipped_nn=True)
        ref_param = next(self.state_encoder.parameters())
        device, dtype = ref_param.device, ref_param.dtype
        s_t = torch.as_tensor(np.asarray(state_vec), dtype=dtype, device=device)
        if s_t.ndim == 1:
            s_t = s_t.unsqueeze(0)
        h_t = torch.as_tensor(np.asarray(history_seq), dtype=dtype, device=device)
        if h_t.ndim == 2:
            h_t = h_t.unsqueeze(0)
        a_t = torch.as_tensor(np.asarray(action_mat), dtype=dtype, device=device)
        ps_t: Tensor | None = None
        if partner_state is not None:
            ps_t = torch.as_tensor(np.asarray(partner_state), dtype=dtype, device=device)
            if ps_t.ndim == 1:
                ps_t = ps_t.unsqueeze(0)
        pb_t: Tensor | None = None
        if partner_belief_gt is not None:
            pb_t = torch.as_tensor(np.asarray(partner_belief_gt), dtype=torch.float32, device=device)
            if pb_t.ndim == 1:
                pb_t = pb_t.unsqueeze(0)
        syn_t: Tensor | None = None
        if action_synergy is not None:
            syn_t = torch.as_tensor(np.asarray(action_synergy), dtype=dtype, device=device)
        offsets = torch.tensor([0, num_actions], dtype=torch.int64, device=device)
        out = self.forward_public(
            s_t,
            h_t,
            a_t,
            offsets,
            return_belief=False,
            partner_state=ps_t,
            partner_belief_gt=pb_t,
            action_synergy=syn_t,
        )
        local_idx, logp = segment_sample(out.flat_logits, offsets, temperature=float(temperature))
        return SingleStepAction(
            chosen_idx=int(local_idx[0].item()),
            logp=float(logp[0].item()),
            v_pub=float(out.v_pub[0].item()),
            skipped_nn=False,
        )

    def deploy_state_dict(self) -> dict[str, Tensor]:
        forbidden = forbidden_deploy_prefixes(self.config)
        return {
            k: v.detach().to(device="cpu").contiguous().clone()
            for k, v in self.state_dict().items()
            if not any(k.startswith(p) for p in forbidden)
        }

    def export_deploy_checkpoint(
        self,
        path: str | Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        deploy_sd = self.deploy_state_dict()
        payload = {
            "checkpoint_format": DEPLOY_CHECKPOINT_FORMAT,
            "schema_version": self.config.schema_version,
            "shared_schema_version": (
                SHARED_SCHEMA_VERSION if self.config.shared_partner_hand else None
            ),
            "deploy_only": True,
            "config": self.config.to_dict(),
            "state_dict": deploy_sd,
            "metadata": _sanitize_weights_only_value(dict(metadata or {})),
        }
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            torch.save(payload, tmp_path)
            os.replace(tmp_path, dst)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return {
            "path": str(dst),
            "num_params": int(sum(t.numel() for t in deploy_sd.values())),
            "file_size_bytes": int(dst.stat().st_size),
        }


def _sanitize_weights_only_value(val: Any) -> Any:
    if val is None or type(val) in (bool, int, float, str):
        return val
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (np.integer, int)):
        return int(val)
    if isinstance(val, (np.floating, float)):
        return float(val)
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
    return str(val)


def load_deploy_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[Any, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if payload.get("checkpoint_format") == "danks_v5_team_v2_deploy_v1":
        from DanKS_v5.model.team_v2 import load_team_v2_checkpoint

        return load_team_v2_checkpoint(path, map_location=map_location)
    if payload.get("checkpoint_format") != DEPLOY_CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint_format: {payload.get('checkpoint_format')!r}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Schema mismatch: {payload.get('schema_version')!r}")
    config = ModelConfig.from_dict(payload["config"])
    model = DanKSv5Net(config, deploy_only=True).to(map_location)
    model.load_state_dict(dict(payload["state_dict"]), strict=True)
    model.eval()
    return model, dict(payload.get("metadata") or {})


def load_v5_deploy_into_shared(
    path: str | Path,
    *,
    use_partner_belief_override: bool = True,
    use_partner_action_synergy: bool = True,
    partner_hidden_dim: int = 256,
    partner_synergy_hidden_dim: int = 128,
    deploy_only: bool = False,
    map_location: str | torch.device = "cpu",
) -> tuple[DanKSv5Net, dict[str, Any]]:
    """Losslessly warmstart a ``shared_partner_hand=True`` model from a standard v5 deploy checkpoint.

    Preserves all base backbone weights identically and guarantees strict zero initialization
    on the newly added partner residual output projections (exact Step-0 equivalence when
    ``use_partner_belief_override=False``).
    """
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if payload.get("checkpoint_format") != DEPLOY_CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint_format: {payload.get('checkpoint_format')!r}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Schema mismatch: {payload.get('schema_version')!r}")

    base_cfg_dict = dict(payload["config"])
    base_cfg_dict["shared_partner_hand"] = True
    base_cfg_dict["use_partner_belief_override"] = bool(use_partner_belief_override)
    base_cfg_dict["use_partner_action_synergy"] = bool(use_partner_action_synergy)
    base_cfg_dict["partner_hidden_dim"] = int(partner_hidden_dim)
    base_cfg_dict["partner_synergy_hidden_dim"] = int(partner_synergy_hidden_dim)
    cfg = ModelConfig.from_dict(base_cfg_dict)

    model = DanKSv5Net(cfg, deploy_only=deploy_only).to(map_location)
    src_sd = dict(payload["state_dict"])
    incompatible = model.load_state_dict(src_sd, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"Unexpected keys when warmstarting shared model: {incompatible.unexpected_keys[:10]}")

    allowed_missing_prefixes = ("partner_state_encoder.", "partner_synergy_encoder.")
    if not deploy_only:
        allowed_missing_prefixes = allowed_missing_prefixes + ("oracle_critic.",)
    bad_missing = [k for k in incompatible.missing_keys if not k.startswith(allowed_missing_prefixes)]
    if bad_missing:
        raise ValueError(f"Missing core backbone keys when warmstarting shared model: {bad_missing[:10]}")

    # Enforce strict zero output projections on newly initialized branches
    if not any(k.startswith("partner_state_encoder.") for k in src_sd):
        assert model.partner_state_encoder is not None
        nn.init.zeros_(model.partner_state_encoder.out_proj.weight)
        nn.init.zeros_(model.partner_state_encoder.out_proj.bias)
    if model.partner_synergy_encoder is not None and not any(
        k.startswith("partner_synergy_encoder.") for k in src_sd
    ):
        nn.init.zeros_(model.partner_synergy_encoder.out_proj.weight)
        nn.init.zeros_(model.partner_synergy_encoder.out_proj.bias)

    return model, dict(payload.get("metadata") or {})


def compute_belief_loss(
    belief_dist_logits: Tensor,
    belief_bomb_logits: Tensor,
    target_dist: Tensor,
    target_mask: Tensor,
    target_bombs: Tensor,
    *,
    dist_weight: float = 1.0,
    bomb_weight: float = 1.0,
    enemy_only: bool = False,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Conserved 3-seat (or 2-enemy conditional when ``enemy_only=True``) KL + threat BCE loss."""
    promoted = torch.promote_types(belief_dist_logits.dtype, belief_bomb_logits.dtype)
    work_dtype = torch.float32 if promoted in (torch.float16, torch.bfloat16) else promoted

    dist_w = belief_dist_logits.to(dtype=work_dtype)
    bomb_w = belief_bomb_logits.to(dtype=work_dtype)
    p = target_dist.to(device=dist_w.device, dtype=work_dtype)
    mask = target_mask.to(device=dist_w.device, dtype=work_dtype)
    bombs_t = target_bombs.to(device=bomb_w.device, dtype=work_dtype)

    if int(dist_w.shape[0]) == 0:
        z = (dist_w.sum() + bomb_w.sum()) * 0.0
        return z, {"kl_loss": z.detach(), "bce_loss": z.detach(), "total_loss": z.detach()}

    if enemy_only:
        dist_w = torch.stack([dist_w[:, 0, :], dist_w[:, 2, :]], dim=1)
        p = torch.stack([p[:, 0, :], p[:, 2, :]], dim=1)
        p_sum = p.sum(dim=1, keepdim=True)
        mask = mask * (p_sum.squeeze(1) > 1e-6).to(dtype=work_dtype)
        enemy_cols = [0, 2, 3, 5, 6, 8, 9, 11, 12, 14]
        bomb_w = bomb_w[:, enemy_cols]
        bombs_t = bombs_t[:, enemy_cols]
    else:
        p_sum = p.sum(dim=1, keepdim=True)

    p_norm = torch.where(p_sum > 0.0, p / p_sum.clamp(min=1e-12), torch.zeros_like(p))
    log_q = F.log_softmax(dist_w, dim=1)
    pos = p_norm > 0.0
    safe_p = torch.where(pos, p_norm, torch.ones_like(p_norm))
    p_log_p = torch.where(pos, p_norm * torch.log(safe_p), torch.zeros_like(p_norm))
    p_log_q = torch.where(pos, p_norm * log_q, torch.zeros_like(log_q))
    kl_raw = (p_log_p - p_log_q).sum(dim=1)
    kl_bc = kl_raw + (kl_raw.clamp(min=0.0) - kl_raw).detach()

    active = mask.sum()
    kl_loss = torch.where(active > 0.0, (kl_bc * mask).sum() / active.clamp(min=1.0), dist_w.sum() * 0.0)
    bce_loss = F.binary_cross_entropy_with_logits(bomb_w, bombs_t, reduction="mean")
    total = float(dist_weight) * kl_loss + float(bomb_weight) * bce_loss
    return total, {"kl_loss": kl_loss.detach(), "bce_loss": bce_loss.detach(), "total_loss": total.detach()}


__all__ = [
    "ActionEncoderV5",
    "ActionSetInteractionRoundV5",
    "ActionSetInteractionV5",
    "BeliefHeadV5",
    "DEPLOY_CHECKPOINT_FORMAT",
    "DanKSv5Net",
    "FullForwardOutput",
    "GPUActionFeatureExpanderV5",
    "HistoryTransformerEncoderV5",
    "ModelConfig",
    "MultiQueryAttnPoolV5",
    "PartnerStateResidualEncoderV5",
    "PartnerSynergyResidualEncoderV5",
    "PolicyHeadV5",
    "PrivilegedOracleCriticV5",
    "PublicForwardOutput",
    "PublicStateEncoderV5",
    "PublicValueHeadV5",
    "ResMLPBlock",
    "SingleStepAction",
    "apply_native_2enemy_belief",
    "apply_partner_belief_override",
    "compute_belief_loss",
    "forbidden_deploy_prefixes",
    "load_deploy_checkpoint",
    "load_v5_deploy_into_shared",
]
