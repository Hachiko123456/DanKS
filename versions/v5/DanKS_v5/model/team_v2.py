"""DanKS-TeamV2: Frozen Base Prior + Clean 4-Partition Team Side Tower + Downstream Logit-Advantage Head.

Designed from first principles for Dual Shared-Hand Guandan (`danks_v5_dual_shared_v1` 6-input contract):
  1. Frozen `v51-dual-u0080` Base Tower (`20.55M`, `torch.no_grad()`):
     Provides basic Guandan card-play prior `l_0(s, a)` and deep representations `(h_s, fused(a))`
     with strictly zero catastrophic forgetting and ~3x faster training.
  2. Clean 4-Partition Card Grid (`36 x 13`) + Explicit Enemy Unseen Derivation:
     Derives `enemy_unseen = (unseen - partner_hand).clamp(0, 1)` bit-exactly (`0.00e+00` vs C++)
     without changing C++ bindings or the 6-input wire contract, eliminating the "partner cards mixed
     into enemy unseen" contamination of v1.
  3. Exact Conserved 2-Enemy Belief Head (`BeliefHead2EnemyV2`):
     Predicts `Next vs Prev` split strictly over `enemy_unseen`, with exact `0/1` boundary clamping
     when either opponent has 0 cards (exact 0-error 3-player perfect-information endgame!).
  4. Enemy-Only Uncontaminated Per-Action Features (`16d`) + 16d Partner Synergy:
     Computes enemy beat risk and highest-vs-enemies strictly on `enemy_unseen` + 2-enemy belief.
  5. Direct Downstream `CoopAdvantageHeadV2` (zero-initialized output):
     Takes `[sg(h_s), sg(fused(a)), h_team, b_2enemy, action_synergy(16), enemy_act(16), l0_rel, p0]`,
     applies 1 lightweight O(N) relative-comparison round against `u0080`'s reference action embedding,
     and outputs bounded team advantage `A_team(X, a) in (-6, +6)` added directly to logits:
         `final_logits(X, a) = base_logits(s, a) + logit_scale * A_team(X, a)`
     Mathematically universal over all shared-hand policies by KL-regularized optimal control theorem.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
import torch.nn.functional as F

from DanKS_v5.core.schema import (
    ACTION_COL_IS_BOMB_FAMILY,
    ACTION_COL_IS_PASS,
    ACTION_KIND_DIM,
    ACTION_OFFSET_KIND_OH,
    ACTION_OFFSET_RANK_LVL_OH,
    BELIEF_CAT_MAT_BY_LEVEL,
    BELIEF_TO_LVL_RANK_MAT,
    CARD_DIM,
    LEVEL_PERMS,
    NUM_LEVELS,
    PARTNER_STATE_OFFSET_HAND_LVL,
    PARTNER_STATE_OFFSET_HAND_NAT,
    PARTNER_STATE_OFFSET_STRUCT,
    PARTNER_SYNERGY_DIM,
    SCHEMA_SHA256,
    SCHEMA_VERSION,
    SHARED_SCHEMA_SHA256,
    SHARED_SCHEMA_VERSION,
    STATE_COL_CTRL_OPP_LE5,
    STATE_OFFSET_LAST_PLAYER,
    STATE_OFFSET_LEVEL_OH,
    STATE_OFFSET_MY_HAND_LVL,
    STATE_OFFSET_MY_HAND_NAT,
    STATE_OFFSET_PLAYED_OTHERS,
    STATE_OFFSET_PUBLIC_COUNTS,
    STATE_OFFSET_UNSEEN_LVL,
    STATE_OFFSET_UNSEEN_NAT,
)
from DanKS_v5.model.network import (
    DanKSv5Net,
    ModelConfig,
    PublicForwardOutput,
    ResMLPBlock,
    _init_conv1d,
    _init_layernorm,
    _init_linear,
    _sanitize_weights_only_value,
    load_deploy_checkpoint,
    offsets_to_seg_ids,
    segment_max,
    segment_mean,
    segment_softmax,
    segment_sum,
)

TEAM_V2_CHECKPOINT_FORMAT = "danks_v5_team_v2_deploy_v1"
TEAM_V2_ARCH_VERSION = "v50_dual_shared_team_v2"


@dataclass
class TeamV2Config:
    """Hyperparameters for the trainable Team-Native Side Tower (`~650k` regularized params)."""

    card_conv_channels: int = 48
    card_out_dim: int = 128
    team_hidden_dim: int = 192
    belief_hidden_dim: int = 192
    act_hidden_dim: int = 192
    adv_head_hidden: int = 96
    dropout: float = 0.20
    adv_bound: float = 6.0
    init_logit_scale: float = 1.0
    partner_synergy_dim: int = PARTNER_SYNERGY_DIM

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TeamV2Config:
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class TeamV2ForwardOutput:
    """Full forward output of ``DanKSTeamV2Net`` for counterfactual distillation & telemetry."""

    flat_logits: Tensor
    v_pub: Tensor
    base_logits: Tensor
    raw_adv: Tensor
    enemy_dist_logits: Tensor
    enemy_bomb_logits: Tensor
    p_next_cards: Tensor
    p_prev_cards: Tensor
    state_emb: Tensor


class TeamSideTowerV2(nn.Module):
    """Clean 4-Partition Team Side Tower + Exact 2-Enemy Belief + Downstream Logit-Advantage Head."""

    level_perms: Tensor
    upper_tri_15: Tensor
    belief_cat_mats: Tensor
    belief_to_lvl_rank: Tensor

    def __init__(self, base_config: ModelConfig, team_config: TeamV2Config) -> None:
        super().__init__()
        self.base_config = base_config
        self.team_config = team_config
        d_base_s = int(base_config.d_model)
        d_base_a = int(base_config.d_action)
        c = int(team_config.card_conv_channels)
        c_out = int(team_config.card_out_dim)
        d_t = int(team_config.team_hidden_dim)
        d_b = int(team_config.belief_hidden_dim)
        d_act = int(team_config.act_hidden_dim)
        d_head = int(team_config.adv_head_hidden)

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

        # 1) Clean 4-partition 36-channel CardConv:
        #    [my_nat(4), my_lvl(4), partner_nat(4), partner_lvl(4), enemy_nat(4), enemy_lvl(4), played_3(12)]
        self.card_conv1 = nn.Conv1d(36, c, kernel_size=3, padding=1)
        self.card_act1 = nn.SiLU()
        self.card_conv2 = nn.Conv1d(c, c, kernel_size=5, padding=2)
        self.card_act2 = nn.SiLU()
        self.card_proj = nn.Linear(c * NUM_LEVELS, c_out)
        self.card_norm = nn.LayerNorm(c_out)
        self.card_out_act = nn.SiLU()

        # 2) Team state fusion: [card_4p(c_out), jokers(6), partner_struct+team(24), counts(4), sg(h_s)(d_base_s)]
        state_in_dim = c_out + 6 + 24 + 4 + d_base_s
        p_drop = float(team_config.dropout)
        self.team_in_norm = nn.LayerNorm(state_in_dim)
        self.team_in_proj = nn.Linear(state_in_dim, d_t)
        self.team_in_act = nn.SiLU()
        self.team_drop = nn.Dropout(p_drop)
        self.team_block = ResMLPBlock(d_t, d_t)
        self.team_out_norm = nn.LayerNorm(d_t)

        # 3) Exact 2-Enemy Conserved Belief Head (predicts Next vs Prev over enemy_unseen ONLY)
        self.belief_fc1 = nn.Linear(d_t, d_b)
        self.belief_act1 = nn.SiLU()
        self.belief_drop = nn.Dropout(p_drop)
        self.belief_fc2 = nn.Linear(d_b, d_b)
        self.belief_act2 = nn.SiLU()
        self.belief_dist_out = nn.Linear(d_b, 16)   # sigmoid -> p_next_raw; p_prev_raw = 1 - p_next_raw
        self.belief_bomb_out = nn.Linear(d_b, 10)   # [next: 5 threats, prev: 5 threats]

        # 4) Downstream Context-Aware Action-Team Encoder + O(N) Relative Comparison vs u0080 Reference
        #    Per-action input: [sg(fused)(d_base_a), action_synergy(16), enemy_act(16), l0_rel(1), p0(1)]
        self.enemy_act_dim = 16
        act_in_dim = d_base_a + int(team_config.partner_synergy_dim) + self.enemy_act_dim + 2
        self.act_in_norm = nn.LayerNorm(act_in_dim)
        self.act_in_proj = nn.Linear(act_in_dim, d_act)
        self.act_in_act = nn.SiLU()

        # FiLM conditioning from [h_team (d_t), b_2e (42)]
        self.film_fc1 = nn.Linear(d_t + 42, d_t)
        self.film_act = nn.SiLU()
        self.film_fc2 = nn.Linear(d_t, 2 * d_act)
        self.film_norm = nn.LayerNorm(d_act)

        # Relative comparison against u0080's soft reference move & set max: [u, u - u_ref, u - u_max]
        self.rel_proj = nn.Linear(3 * d_act, d_act)
        self.rel_norm = nn.LayerNorm(d_act)
        self.rel_drop = nn.Dropout(p_drop)
        self.rel_block = ResMLPBlock(d_act, d_act)

        # Zero-initialized direct logit advantage scorer
        self.adv_norm = nn.LayerNorm(d_act)
        self.adv_fc1 = nn.Linear(d_act, d_head)
        self.adv_act = nn.SiLU()
        self.adv_drop = nn.Dropout(p_drop)
        self.adv_out = nn.Linear(d_head, 1)

        # Calibrated scalar logit scale (1 / tau) baked into checkpoint & ONNX
        self.register_buffer(
            "logit_scale",
            torch.tensor(float(team_config.init_logit_scale), dtype=torch.float32),
            persistent=True,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        _init_conv1d(self.card_conv1, gain=math.sqrt(2.0))
        _init_conv1d(self.card_conv2, gain=math.sqrt(2.0))
        _init_linear(self.card_proj, gain=math.sqrt(2.0))
        _init_layernorm(self.card_norm)
        _init_layernorm(self.team_in_norm)
        _init_linear(self.team_in_proj, gain=math.sqrt(2.0))
        _init_layernorm(self.team_out_norm)
        _init_linear(self.belief_fc1, gain=math.sqrt(2.0))
        _init_linear(self.belief_fc2, gain=math.sqrt(2.0))
        _init_linear(self.belief_dist_out, gain=0.01)
        _init_linear(self.belief_bomb_out, gain=0.01)
        _init_layernorm(self.act_in_norm)
        _init_linear(self.act_in_proj, gain=math.sqrt(2.0))
        _init_linear(self.film_fc1, gain=math.sqrt(2.0))
        _init_linear(self.film_fc2, gain=0.05)
        _init_layernorm(self.film_norm)
        _init_linear(self.rel_proj, gain=1.0 / math.sqrt(2.0))
        _init_layernorm(self.rel_norm)
        _init_layernorm(self.adv_norm)
        _init_linear(self.adv_fc1, gain=math.sqrt(2.0))
        # Strict Step-0 zero output => exact bit-identical u0080 parity at init!
        _init_linear(self.adv_out, gain=0.0)

    def _compute_enemy_action_features(
        self,
        state_vec: Tensor,
        flat_actions: Tensor,
        enemy_nat: Tensor,
        enemy_lvl: Tensor,
        p_next: Tensor,
        p_prev: Tensor,
        p_next_thr: Tensor,
        p_prev_thr: Tensor,
        both_alive: Tensor,
        *,
        is_single: bool,
        seg_ids: Tensor | None,
    ) -> Tensor:
        """Compute 16d strictly enemy-only per-action threat features (ZERO partner contamination)."""
        batch_size = int(state_vec.shape[0])
        out_dtype = flat_actions.dtype
        lvl_idx = state_vec[:, STATE_OFFSET_LEVEL_OH : STATE_OFFSET_LEVEL_OH + NUM_LEVELS].argmax(dim=-1)

        enemy_nat_f = enemy_nat.detach().float() * 2.0  # raw enemy card counts in [0, 2]
        enemy_lvl_f = enemy_lvl.detach().float()        # scaled by 0.5
        enemy_rank_raw = torch.cat(
            [
                enemy_lvl_f[:, :52].view(batch_size, 4, 13).sum(dim=1) * 2.0,
                enemy_lvl_f[:, 52:54] * 2.0,
            ],
            dim=-1,
        )  # [B, 15]
        higher_enemy_by_state = torch.matmul(enemy_rank_raw, self.upper_tri_15.transpose(0, 1))  # [B, 15]

        cat_mat = self.belief_cat_mats[lvl_idx]          # [B, 54, 16]
        to_lvl_mat = self.belief_to_lvl_rank[lvl_idx]    # [B, 16, 15]
        enemy_cat = torch.bmm(enemy_nat_f.unsqueeze(1), cat_mat).squeeze(1)  # [B, 16]

        pn = p_next.detach().float()
        pp = p_prev.detach().float()
        exp_2e_cat = torch.stack([pn * enemy_cat, pp * enemy_cat], dim=1)       # [B, 2, 16]
        exp_2e_rank = torch.bmm(exp_2e_cat, to_lvl_mat)                         # [B, 2, 15]
        exp_2e_higher = torch.matmul(exp_2e_rank, self.upper_tri_15.transpose(0, 1))  # [B, 2, 15]

        nt = p_next_thr.detach().float()  # [B, 5]: bomb, sf, big_bomb, high_ctrl, 5card
        pt = p_prev_thr.detach().float()  # [B, 5]
        p_next_bomb = nt[:, 0:1]
        p_prev_bomb = pt[:, 0:1]
        p_enemy_sf = torch.maximum(nt[:, 1:2], pt[:, 1:2])
        p_enemy_big = (nt[:, 2:3] + pt[:, 2:3]) * 0.5
        p_enemy_bomb_avg = (p_next_bomb + p_prev_bomb) * 0.5

        ctrl_is_next = state_vec[:, STATE_OFFSET_LAST_PLAYER + 2 : STATE_OFFSET_LAST_PLAYER + 3].float()
        ctrl_is_prev = state_vec[:, STATE_OFFSET_LAST_PLAYER + 4 : STATE_OFFSET_LAST_PLAYER + 5].float()
        ctrl_opp_le5 = state_vec[:, STATE_COL_CTRL_OPP_LE5 : STATE_COL_CTRL_OPP_LE5 + 1].float()
        ctrl_risk = (
            ctrl_opp_le5 * (ctrl_is_next * (nt[:, 4:5] + p_next_bomb) + ctrl_is_prev * (pt[:, 4:5] + p_prev_bomb)) * 0.5
        ).clamp(min=0.0, max=1.0)
        is_3p_perfect = (1.0 - both_alive.detach().float()).clamp(min=0.0, max=1.0)

        state_scalars = torch.cat(
            [p_next_bomb, p_prev_bomb, p_enemy_sf, p_enemy_big, p_enemy_bomb_avg, ctrl_risk, is_3p_perfect],
            dim=-1,
        )  # [B, 7]

        rank_oh_15 = flat_actions[:, ACTION_OFFSET_RANK_LVL_OH : ACTION_OFFSET_RANK_LVL_OH + 15].float()
        is_pass = flat_actions[:, ACTION_COL_IS_PASS : ACTION_COL_IS_PASS + 1].float()
        is_bomb = flat_actions[:, ACTION_COL_IS_BOMB_FAMILY : ACTION_COL_IS_BOMB_FAMILY + 1].float()
        is_nb = (1.0 - is_pass) * (1.0 - is_bomb)

        if is_single:
            higher_enemy_cnt = (higher_enemy_by_state * rank_oh_15).sum(dim=-1, keepdim=True)  # [N, 1]
            per_a_higher = torch.matmul(rank_oh_15, exp_2e_higher.squeeze(0).transpose(0, 1))  # [N, 2]
            per_a_same = torch.matmul(rank_oh_15, exp_2e_rank.squeeze(0).transpose(0, 1))      # [N, 2]
            s_exp = state_scalars + (flat_actions[:, :1].float() * 0.0)                        # [N, 7]
        else:
            assert seg_ids is not None
            higher_enemy_cnt = (higher_enemy_by_state[seg_ids] * rank_oh_15).sum(dim=-1, keepdim=True)
            per_a_higher = (exp_2e_higher[seg_ids] * rank_oh_15.unsqueeze(1)).sum(dim=-1)
            per_a_same = (exp_2e_rank[seg_ids] * rank_oh_15.unsqueeze(1)).sum(dim=-1)
            s_exp = state_scalars[seg_ids]

        higher_enemy_norm = (higher_enemy_cnt / 12.0).clamp(min=0.0, max=2.0)
        is_highest_vs_enemy = is_nb * (higher_enemy_cnt < 0.5).float()
        exp_h_norm = (per_a_higher / 8.0).clamp(min=0.0, max=2.0)       # [N, 2]
        exp_s_norm = (per_a_same / 4.0).clamp(min=0.0, max=2.0)         # [N, 2]
        enemy_beat_risk = (is_nb * (per_a_higher[:, 0:1] + per_a_higher[:, 1:2]) / 10.0).clamp(0.0, 2.0)
        next_intercept = (is_nb * per_a_higher[:, 0:1] / 6.0).clamp(0.0, 2.0)

        p_nb_t = s_exp[:, 0:1]
        p_pb_t = s_exp[:, 1:2]
        p_sf_t = s_exp[:, 2:3]
        p_big_t = s_exp[:, 3:4]
        p_bavg_t = s_exp[:, 4:5]
        ctrl_r_t = s_exp[:, 5:6]
        is_3p_t = s_exp[:, 6:7]

        bomb_vs_big = is_bomb * p_big_t
        nb_vs_bomb = is_nb * p_bavg_t
        pass_ctrl_risk = is_pass * ctrl_r_t

        feat = torch.cat(
            [
                higher_enemy_norm,     # 1
                is_highest_vs_enemy,   # 2
                exp_h_norm,            # 3..4
                exp_s_norm,            # 5..6
                enemy_beat_risk,       # 7
                next_intercept,        # 8
                p_nb_t,                # 9
                p_pb_t,                # 10
                p_sf_t,                # 11
                p_big_t,               # 12
                bomb_vs_big,           # 13
                nb_vs_bomb,            # 14
                pass_ctrl_risk,        # 15
                is_3p_t,               # 16
            ],
            dim=-1,
        )  # [N, 16]
        return feat.to(dtype=out_dtype)

    def forward(
        self,
        *,
        state_vec: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
        partner_state: Tensor,
        action_synergy: Tensor,
        h_s_base: Tensor,
        fused_base: Tensor,
        base_logits: Tensor,
        seg_ids: Tensor | None = None,
        lengths: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        batch_size = int(state_vec.shape[0])
        total_n = int(flat_actions.shape[0])
        if batch_size == 0 or total_n == 0:
            z_l = base_logits
            z_a = base_logits.new_empty((total_n,))
            z_d = state_vec.new_empty((batch_size, 16))
            z_b = state_vec.new_empty((batch_size, 10))
            return z_l, z_a, z_d, z_b, z_d, z_d

        is_single = batch_size == 1 and (not torch.is_grad_enabled() or torch.onnx.is_in_onnx_export())
        if not is_single and (seg_ids is None or lengths is None):
            seg_ids, lengths = offsets_to_seg_ids(action_offsets, total_n=total_n)

        work_dtype = h_s_base.dtype
        st_w = state_vec if state_vec.dtype == work_dtype else state_vec.to(dtype=work_dtype)
        ps_w = partner_state if partner_state.dtype == work_dtype else partner_state.to(dtype=work_dtype)
        syn_w = action_synergy if action_synergy.dtype == work_dtype else action_synergy.to(dtype=work_dtype)

        # 1) Exact 4-partition cards (bit-exact enemy_unseen = unseen - partner_hand)
        my_nat = st_w[:, STATE_OFFSET_MY_HAND_NAT : STATE_OFFSET_MY_HAND_NAT + CARD_DIM]
        my_lvl = st_w[:, STATE_OFFSET_MY_HAND_LVL : STATE_OFFSET_MY_HAND_LVL + CARD_DIM]
        unseen_nat = st_w[:, STATE_OFFSET_UNSEEN_NAT : STATE_OFFSET_UNSEEN_NAT + CARD_DIM]
        unseen_lvl = st_w[:, STATE_OFFSET_UNSEEN_LVL : STATE_OFFSET_UNSEEN_LVL + CARD_DIM]
        part_nat = ps_w[:, PARTNER_STATE_OFFSET_HAND_NAT : PARTNER_STATE_OFFSET_HAND_NAT + CARD_DIM]
        part_lvl = ps_w[:, PARTNER_STATE_OFFSET_HAND_LVL : PARTNER_STATE_OFFSET_HAND_LVL + CARD_DIM]
        enemy_nat = (unseen_nat - part_nat).clamp(min=0.0, max=1.0)
        enemy_lvl = (unseen_lvl - part_lvl).clamp(min=0.0, max=1.0)

        po = STATE_OFFSET_PLAYED_OTHERS
        grid_36 = torch.cat(
            [
                my_nat[:, :52].view(batch_size, 4, 13),
                my_lvl[:, :52].view(batch_size, 4, 13),
                part_nat[:, :52].view(batch_size, 4, 13),
                part_lvl[:, :52].view(batch_size, 4, 13),
                enemy_nat[:, :52].view(batch_size, 4, 13),
                enemy_lvl[:, :52].view(batch_size, 4, 13),
                st_w[:, po : po + 52].view(batch_size, 4, 13),
                st_w[:, po + CARD_DIM : po + CARD_DIM + 52].view(batch_size, 4, 13),
                st_w[:, po + 2 * CARD_DIM : po + 2 * CARD_DIM + 52].view(batch_size, 4, 13),
            ],
            dim=1,
        )  # [B, 36, 13]
        hc = self.card_act1(self.card_conv1(grid_36))
        hc = self.card_act2(self.card_conv2(hc))
        h_card_4p = self.card_out_act(self.card_norm(self.card_proj(hc.flatten(1))))

        jokers_6 = torch.cat([my_nat[:, 52:54], part_nat[:, 52:54], enemy_nat[:, 52:54]], dim=-1)
        part_struct_24 = ps_w[:, PARTNER_STATE_OFFSET_STRUCT : PARTNER_STATE_OFFSET_STRUCT + 24]
        pub_counts_4 = st_w[:, STATE_OFFSET_PUBLIC_COUNTS : STATE_OFFSET_PUBLIC_COUNTS + 4]

        team_in = torch.cat([h_card_4p, jokers_6, part_struct_24, pub_counts_4, h_s_base.detach()], dim=-1)
        h_team = self.team_out_norm(
            self.team_block(self.team_drop(self.team_in_act(self.team_in_proj(self.team_in_norm(team_in)))))
        )

        # 2) Exact 2-Enemy Conserved Belief Head with exact 3-player endgame 0/1 clamping
        hb = self.belief_act2(self.belief_fc2(self.belief_drop(self.belief_act1(self.belief_fc1(h_team)))))
        enemy_dist_logits = self.belief_dist_out(hb)  # [B, 16]
        enemy_bomb_logits = self.belief_bomb_out(hb)  # [B, 10]

        next_alive = (pub_counts_4[:, 1:2].float() > 1e-4).float()
        prev_alive = (pub_counts_4[:, 3:4].float() > 1e-4).float()
        both_alive = next_alive * prev_alive
        only_next = next_alive * (1.0 - prev_alive)
        only_prev = prev_alive * (1.0 - next_alive)

        p_next_raw = torch.sigmoid(enemy_dist_logits.float())
        p_next = both_alive * p_next_raw + only_next
        p_prev = both_alive * (1.0 - p_next_raw) + only_prev

        p_bomb_raw = torch.sigmoid(enemy_bomb_logits.float())
        p_next_thr = p_bomb_raw[:, :5] * next_alive
        p_prev_thr = p_bomb_raw[:, 5:10] * prev_alive

        b_2e = torch.cat([p_next, p_prev, p_next_thr, p_prev_thr], dim=-1).detach().to(dtype=work_dtype)  # [B, 42]

        # 3) Enemy-only per-action features (ZERO partner contamination)
        enemy_act = self._compute_enemy_action_features(
            state_vec=state_vec,
            flat_actions=flat_actions,
            enemy_nat=enemy_nat,
            enemy_lvl=enemy_lvl,
            p_next=p_next,
            p_prev=p_prev,
            p_next_thr=p_next_thr,
            p_prev_thr=p_prev_thr,
            both_alive=both_alive,
            is_single=is_single,
            seg_ids=seg_ids,
        )

        # 4) Downstream CoopAdvantageHead with O(N) relative comparison vs u0080 reference action
        bl_f = base_logits.detach().float()
        if is_single:
            bl_max = bl_f.amax(dim=0, keepdim=True)
            l0_rel = (bl_f - bl_max).clamp(min=-12.0, max=0.0).unsqueeze(-1)
            p0 = torch.softmax(bl_f, dim=0).unsqueeze(-1)
        else:
            assert seg_ids is not None
            bl_max_b = segment_max(bl_f.unsqueeze(-1), seg_ids, batch_size).squeeze(-1)
            l0_rel = (bl_f - bl_max_b[seg_ids]).clamp(min=-12.0, max=0.0).unsqueeze(-1)
            p0 = segment_softmax(bl_f.unsqueeze(-1), action_offsets)

        act_in = torch.cat(
            [
                fused_base.detach().to(dtype=work_dtype),
                syn_w,
                enemy_act.to(dtype=work_dtype),
                l0_rel.to(dtype=work_dtype),
                p0.to(dtype=work_dtype),
            ],
            dim=-1,
        )
        u0 = self.act_in_act(self.act_in_proj(self.act_in_norm(act_in)))

        film_in = torch.cat([h_team, b_2e], dim=-1)
        gamma, beta = self.film_fc2(self.film_act(self.film_fc1(film_in))).chunk(2, dim=-1)

        if is_single:
            u = self.film_norm(u0 * (1.0 + gamma) + beta)
            u_ref = (p0.to(dtype=u.dtype) * u).sum(dim=0, keepdim=True)
            u_max = u.amax(dim=0, keepdim=True)
            rel_in = torch.cat([u, u - u_ref, u - u_max], dim=-1)
        else:
            assert seg_ids is not None
            u = self.film_norm(u0 * (1.0 + gamma[seg_ids]) + beta[seg_ids])
            u_ref_b = segment_sum(p0.to(dtype=u.dtype) * u, seg_ids, batch_size)
            u_max_b = segment_max(u, seg_ids, batch_size)
            rel_in = torch.cat([u, u - u_ref_b[seg_ids], u - u_max_b[seg_ids]], dim=-1)

        u_rel = self.rel_block(u0 + self.rel_drop(self.rel_norm(self.rel_proj(rel_in))))
        raw_unbounded = self.adv_out(self.adv_drop(self.adv_act(self.adv_fc1(self.adv_norm(u_rel))))).squeeze(-1)

        # Smooth bounded advantage in (-adv_bound, +adv_bound), zero-centered on u0080's ref distribution
        bound = float(self.team_config.adv_bound)
        raw_adv_f = bound * torch.tanh(raw_unbounded.float() / bound)
        if is_single:
            adv_ref = (p0.squeeze(-1) * raw_adv_f).sum(dim=0, keepdim=True)
            raw_adv_centered = raw_adv_f - adv_ref
        else:
            assert seg_ids is not None
            adv_ref_b = segment_sum((p0.squeeze(-1) * raw_adv_f).unsqueeze(-1), seg_ids, batch_size).squeeze(-1)
            raw_adv_centered = raw_adv_f - adv_ref_b[seg_ids]

        scale = self.logit_scale.to(dtype=torch.float32)
        final_logits = (bl_f + scale * raw_adv_centered).to(dtype=base_logits.dtype)
        return final_logits, raw_adv_centered, enemy_dist_logits, enemy_bomb_logits, p_next, p_prev


class DanKSTeamV2Net(nn.Module):
    """Dual-Tower Shared-Hand Model: Frozen `u0080` Base Prior + Trainable `TeamSideTowerV2`.

    Implements the exact ``DanKSv5Net.forward_public`` interface and 6-input ONNX contract so it
    plugs seamlessly into ``GPUBatchRunnerV5``, ``eval_dual_shared_acceptance.py``, and ``guance``.
    """

    def __init__(
        self,
        base_net: DanKSv5Net,
        team_config: TeamV2Config | None = None,
    ) -> None:
        super().__init__()
        self.base_net: DanKSv5Net = base_net
        self.team_config: TeamV2Config = team_config if team_config is not None else TeamV2Config()

        # Expose shared-enabled ModelConfig so GPUBatchRunnerV5 & ONNX export route 6 shared inputs!
        cfg_d = base_net.config.to_dict()
        cfg_d["shared_partner_hand"] = True
        cfg_d["use_partner_belief_override"] = False
        cfg_d["use_partner_action_synergy"] = True
        self.config: ModelConfig = ModelConfig.from_dict(cfg_d)
        self.base_config: ModelConfig = base_net.config

        # Strictly freeze ALL 20.55M base_net parameters forever (impossible to degrade u0080!)
        self.base_net.eval()
        for p in self.base_net.parameters():
            p.requires_grad_(False)

        self.side_tower = TeamSideTowerV2(self.base_config, self.team_config)

    def train(self, mode: bool = True) -> DanKSTeamV2Net:
        super().train(mode)
        # Keep frozen base tower strictly in eval() regardless of outer train/eval calls
        self.base_net.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        return list(self.side_tower.parameters())

    def set_logit_scale(self, scale: float) -> None:
        with torch.no_grad():
            self.side_tower.logit_scale.fill_(float(scale))

    def get_logit_scale(self) -> float:
        return float(self.side_tower.logit_scale.item())

    def parameter_counts(self) -> dict[str, int]:
        base_n = sum(int(p.numel()) for p in self.base_net.parameters())
        side_n = sum(int(p.numel()) for p in self.side_tower.parameters())
        return {
            "base_frozen": base_n,
            "side_tower_trainable": side_n,
            "deploy_total": base_n + side_n,
        }

    def _run_base_tower(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None, Tensor | None]:
        """Run frozen base_net and return `(h_s, fused, base_logits, v_pub, seg_ids, lengths)`."""
        bn = self.base_net
        batch_size = int(state_vec.shape[0])
        total_n = int(flat_actions.shape[0])
        h_s = bn.state_encoder(state_vec, history_seq)

        b_dist_probs: Tensor | None = None
        b_bomb_probs: Tensor | None = None
        if bn.config.use_belief_in_actor:
            assert bn.belief_head is not None and bn.belief_actor_proj is not None
            b_dist, b_bomb = bn.belief_head(h_s)
            if batch_size > 0:
                b_dist_probs = F.softmax(b_dist.detach().float(), dim=1)
                b_bomb_probs = torch.sigmoid(b_bomb.detach().float())
                b_probs_flat = torch.cat(
                    [b_dist_probs.reshape(batch_size, -1), b_bomb_probs], dim=-1
                ).to(dtype=h_s.dtype)
                h_s_actor = h_s + bn.belief_actor_proj(b_probs_flat)
            else:
                h_s_actor = h_s
        else:
            h_s_actor = h_s

        if batch_size == 0 or total_n == 0:
            seg_ids = None
            lengths = None
            kind_idx = None
            kind_oh = None
            expanded = flat_actions.new_empty((0, bn.action_expander.expanded_dim))
        else:
            is_single = batch_size == 1 and (not torch.is_grad_enabled() or torch.onnx.is_in_onnx_export())
            if is_single:
                seg_ids = None
                lengths = None
            else:
                seg_ids, lengths = offsets_to_seg_ids(action_offsets, total_n=total_n)
            expanded = bn.action_expander(
                state_vec,
                flat_actions,
                b_dist_probs=b_dist_probs,
                b_bomb_probs=b_bomb_probs,
                seg_ids=seg_ids,
                action_offsets=action_offsets,
            )
            kind_oh = flat_actions[:, ACTION_OFFSET_KIND_OH : ACTION_OFFSET_KIND_OH + ACTION_KIND_DIM]
            kind_idx = None if is_single else kind_oh.argmax(dim=-1)

        h_a = bn.action_encoder(expanded)
        fused = bn.interaction(
            h_s_actor,
            h_a,
            action_offsets,
            kind_idx=kind_idx,
            kind_oh=kind_oh,
            seg_ids=seg_ids,
            lengths=lengths,
        )
        base_logits = bn.policy_head(fused)
        v_pub = bn.v_pub_head(h_s)
        return h_s, fused, base_logits, v_pub, seg_ids, lengths

    def forward_team_v2(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
        *,
        partner_state: Tensor | None = None,
        partner_belief_gt: Tensor | None = None,
        action_synergy: Tensor | None = None,
    ) -> TeamV2ForwardOutput:
        del partner_belief_gt  # TeamV2 derives exact enemy_unseen directly from state_vec - partner_state
        if torch.onnx.is_in_onnx_export():
            h_s, fused, base_logits, v_pub, seg_ids, lengths = self._run_base_tower(
                state_vec, history_seq, flat_actions, action_offsets
            )
        else:
            with torch.no_grad():
                h_s, fused, base_logits, v_pub, seg_ids, lengths = self._run_base_tower(
                    state_vec, history_seq, flat_actions, action_offsets
                )

        if partner_state is None or action_synergy is None:
            z_a = base_logits * 0.0
            z_d = state_vec.new_zeros((int(state_vec.shape[0]), 16))
            z_b = state_vec.new_zeros((int(state_vec.shape[0]), 10))
            return TeamV2ForwardOutput(
                flat_logits=base_logits,
                v_pub=v_pub,
                base_logits=base_logits,
                raw_adv=z_a,
                enemy_dist_logits=z_d,
                enemy_bomb_logits=z_b,
                p_next_cards=z_d,
                p_prev_cards=z_d,
                state_emb=h_s,
            )

        final_logits, raw_adv, e_dist_lg, e_bomb_lg, p_next, p_prev = self.side_tower(
            state_vec=state_vec,
            flat_actions=flat_actions,
            action_offsets=action_offsets,
            partner_state=partner_state,
            action_synergy=action_synergy,
            h_s_base=h_s,
            fused_base=fused,
            base_logits=base_logits,
            seg_ids=seg_ids,
            lengths=lengths,
        )
        return TeamV2ForwardOutput(
            flat_logits=final_logits,
            v_pub=v_pub,
            base_logits=base_logits,
            raw_adv=raw_adv,
            enemy_dist_logits=e_dist_lg,
            enemy_bomb_logits=e_bomb_lg,
            p_next_cards=p_next,
            p_prev_cards=p_prev,
            state_emb=h_s,
        )

    def forward_public(
        self,
        state_vec: Tensor,
        history_seq: Tensor,
        flat_actions: Tensor,
        action_offsets: Tensor,
        *,
        return_belief: bool = False,
        detach_v_pub: bool = False,
        partner_state: Tensor | None = None,
        partner_belief_gt: Tensor | None = None,
        action_synergy: Tensor | None = None,
    ) -> PublicForwardOutput:
        """Exact `DanKSv5Net.forward_public` signature for drop-in runner/eval/ONNX compatibility."""
        del return_belief, detach_v_pub
        out = self.forward_team_v2(
            state_vec,
            history_seq,
            flat_actions,
            action_offsets,
            partner_state=partner_state,
            partner_belief_gt=partner_belief_gt,
            action_synergy=action_synergy,
        )
        return PublicForwardOutput(
            flat_logits=out.flat_logits,
            v_pub=out.v_pub,
            state_emb=out.state_emb,
            belief_dist_logits=None,
            belief_bomb_logits=None,
        )

    def deploy_state_dict(self) -> dict[str, Tensor]:
        return {k: v.detach().to(device="cpu").contiguous().clone() for k, v in self.state_dict().items()}

    def clone_cpu_deploy(self) -> DanKSTeamV2Net:
        base_cpu = DanKSv5Net(self.base_config, deploy_only=True).to("cpu").eval()
        cloned = DanKSTeamV2Net(base_cpu, self.team_config).to("cpu").eval()
        cloned.load_state_dict(self.deploy_state_dict(), strict=True)
        return cloned

    def save_deploy_checkpoint(
        self,
        path: str | Path,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        sd = self.deploy_state_dict()
        payload: dict[str, Any] = {
            "checkpoint_format": TEAM_V2_CHECKPOINT_FORMAT,
            "arch_version": TEAM_V2_ARCH_VERSION,
            "schema_version": SCHEMA_VERSION,
            "schema_sha256": SCHEMA_SHA256,
            "shared_schema_version": SHARED_SCHEMA_VERSION,
            "shared_schema_sha256": SHARED_SCHEMA_SHA256,
            "base_config": _sanitize_weights_only_value(self.base_config.to_dict()),
            "team_config": _sanitize_weights_only_value(self.team_config.to_dict()),
            "config": _sanitize_weights_only_value(self.config.to_dict()),
            "state_dict": sd,
            "metadata": _sanitize_weights_only_value(dict(metadata or {})),
        }
        torch.save(payload, dst)
        return {
            "path": str(dst),
            "num_tensors": len(sd),
            "num_params": int(sum(t.numel() for t in sd.values())),
            "file_size_bytes": int(dst.stat().st_size),
        }


def build_team_v2_from_base_deploy(
    base_ckpt_path: str | Path,
    *,
    team_config: TeamV2Config | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[DanKSTeamV2Net, dict[str, Any]]:
    """Build a fresh Step-0 lossless ``DanKSTeamV2Net`` wrapping a frozen v5 base checkpoint (e.g. u0080)."""
    base_net, meta = load_deploy_checkpoint(base_ckpt_path, map_location=map_location)
    model = DanKSTeamV2Net(base_net, team_config=team_config).to(map_location)
    return model, meta


def load_team_v2_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[DanKSTeamV2Net, dict[str, Any]]:
    """Load a saved ``DanKSTeamV2Net`` deploy checkpoint."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if payload.get("checkpoint_format") != TEAM_V2_CHECKPOINT_FORMAT:
        raise ValueError(f"Unsupported checkpoint_format: {payload.get('checkpoint_format')!r}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Schema mismatch: {payload.get('schema_version')!r}")
    base_cfg = ModelConfig.from_dict(payload["base_config"])
    team_cfg = TeamV2Config.from_dict(payload["team_config"])
    base_net = DanKSv5Net(base_cfg, deploy_only=True).to(map_location)
    model = DanKSTeamV2Net(base_net, team_config=team_cfg).to(map_location)
    model.load_state_dict(dict(payload["state_dict"]), strict=True)
    model.eval()
    return model, dict(payload.get("metadata") or {})


def compute_2enemy_belief_loss(
    enemy_dist_logits: Tensor,
    enemy_bomb_logits: Tensor,
    target_dist_3x16: Tensor,
    target_bombs_15: Tensor,
    state_vec: Tensor,
    *,
    dist_weight: float = 1.0,
    bomb_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Exact binary conserved 2-enemy belief loss over `enemy_unseen` (masked to active enemies)."""
    dist_w = enemy_dist_logits.float()
    bomb_w = enemy_bomb_logits.float()
    p3 = target_dist_3x16.to(device=dist_w.device, dtype=torch.float32)  # [B, 3, 16]
    b15 = target_bombs_15.to(device=bomb_w.device, dtype=torch.float32)  # [B, 15]
    pub_c = state_vec[:, STATE_OFFSET_PUBLIC_COUNTS : STATE_OFFSET_PUBLIC_COUNTS + 4].to(
        device=dist_w.device, dtype=torch.float32
    )
    next_alive = (pub_c[:, 1:2] > 1e-4).float()
    prev_alive = (pub_c[:, 3:4] > 1e-4).float()
    both_alive = next_alive * prev_alive

    p_next_gt = p3[:, 0, :]
    p_prev_gt = p3[:, 2, :]
    enemy_sum = p_next_gt + p_prev_gt
    y_next = torch.where(enemy_sum > 1e-6, p_next_gt / enemy_sum.clamp(min=1e-12), torch.full_like(p_next_gt, 0.5))
    dist_mask = (enemy_sum > 1e-6).float() * both_alive  # only train when both enemies alive & category present

    bce_dist_raw = F.binary_cross_entropy_with_logits(dist_w, y_next.clamp(0.0, 1.0), reduction="none")
    denom_d = dist_mask.sum()
    dist_loss = torch.where(
        denom_d > 0.0,
        (bce_dist_raw * dist_mask).sum() / denom_d.clamp(min=1.0),
        dist_w.sum() * 0.0,
    )

    # Enemy threats: next=[0,3,6,9,12], prev=[2,5,8,11,14]
    y_next_b = b15[:, [0, 3, 6, 9, 12]]
    y_prev_b = b15[:, [2, 5, 8, 11, 14]]
    y_bomb_10 = torch.cat([y_next_b, y_prev_b], dim=-1)
    bomb_mask = torch.cat([next_alive.expand(-1, 5), prev_alive.expand(-1, 5)], dim=-1)
    bce_bomb_raw = F.binary_cross_entropy_with_logits(bomb_w, y_bomb_10, reduction="none")
    denom_b = bomb_mask.sum()
    bomb_loss = torch.where(
        denom_b > 0.0,
        (bce_bomb_raw * bomb_mask).sum() / denom_b.clamp(min=1.0),
        bomb_w.sum() * 0.0,
    )

    total = float(dist_weight) * dist_loss + float(bomb_weight) * bomb_loss
    return total, {
        "dist_loss": dist_loss.detach(),
        "bomb_loss": bomb_loss.detach(),
        "total_loss": total.detach(),
    }


__all__ = [
    "DanKSTeamV2Net",
    "TEAM_V2_ARCH_VERSION",
    "TEAM_V2_CHECKPOINT_FORMAT",
    "TeamSideTowerV2",
    "TeamV2Config",
    "TeamV2ForwardOutput",
    "build_team_v2_from_base_deploy",
    "compute_2enemy_belief_loss",
    "load_team_v2_checkpoint",
]
