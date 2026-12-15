"""Shared policy behavior audit, policy-head softening, and retrieval regression checks.

Used uniformly across:
- Stage 2A KSCB human calibration (before vs after scorecard on held-out val shards)
- Stage 2B online PPO training (live per-update tactical behavior telemetry)
- Kaggle 0-GPU extraction & CPU evaluation preflight (Bug A/B/C & seat-order gate)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from DanKS.retrieval.action_generator import ActionGenerator
from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.cards import rank_strength
from DanKS.retrieval.context import build_context
from DanKS.retrieval.models import ActionCandidate, CardGroup, Partition
from DanKS.retrieval.pressure import pressure
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.scoring import (
    break_group_penalty,
    short_opponent_pressure,
    teammate_overcall_penalty,
)
from DanKS.retrieval.tempo import build_tempo_context
from DanKS.training.featurizer import featurize_topk, history_features
from DanKS.training.schema import (
    ACTION_KINDS,
    ACTION_KIND_DIM,
    CANDIDATE_BASE_SCALAR_FIELDS,
    CANDIDATE_SCALAR_OFFSET,
    CANDIDATE_TACTICAL_SCALAR_OFFSET,
    CARD_DIM,
    LEVEL_RANKS,
    LEVEL_RANK_DIM,
    RANKS,
    RANK_DIM,
    STATE_LAST_PLAYER_OFFSET,
    STATE_PUBLIC_COUNTS_OFFSET,
    STATE_TRICK_KIND_OFFSET,
    TOPK,
    TRICK_KINDS,
    TRICK_KIND_DIM,
)

_IDX_PASS = ACTION_KINDS.index("PASS")
_IDX_SINGLE = ACTION_KINDS.index("Single")
_IDX_BOMBS = (
    ACTION_KINDS.index("Bomb"),
    ACTION_KINDS.index("StraightFlush"),
    ACTION_KINDS.index("FourKings"),
)
_IDX_TRICK_LEAD = TRICK_KINDS.index("Unknown")
_IDX_TRICK_BOMBS = (
    TRICK_KINDS.index("Bomb"),
    TRICK_KINDS.index("StraightFlush"),
    TRICK_KINDS.index("FourKings"),
)
_IDX_MUST_BLOCK = CANDIDATE_SCALAR_OFFSET + CANDIDATE_BASE_SCALAR_FIELDS.index("must_block")
_IDX_BREAK_GROUP = CANDIDATE_SCALAR_OFFSET + CANDIDATE_BASE_SCALAR_FIELDS.index("break_group")
_STATE_TRICK_RANK_OFFSET = STATE_TRICK_KIND_OFFSET + TRICK_KIND_DIM
_RANK_STRENGTH_TABLE = np.asarray(
    [[rank_strength(r, lvl) for r in RANKS] for lvl in LEVEL_RANKS],
    dtype=np.float32,
)


def policy_head_weight_norms(model: torch.nn.Module) -> dict[str, float]:
    """Return Frobenius norms of policy_head linear layers for collapse monitoring."""
    head = getattr(model, "policy_head", None)
    if head is None:
        return {}
    norms: dict[str, float] = {}
    for idx, mod in enumerate(head):
        if isinstance(mod, torch.nn.Linear):
            norms[f"policy_head_{idx}_w_norm"] = round(float(mod.weight.detach().float().norm().item()), 4)
    return norms


@torch.no_grad()
def soften_policy_head(
    model: torch.nn.Module,
    *,
    hidden_max_norm: float = 0.0,
    output_scale: float = 1.0,
) -> dict[str, Any]:
    """Soften an over-saturated policy head while preserving critic weights untouched.

    - ``hidden_max_norm > 0`` shrinks ``policy_head[0]`` weight+bias proportionally
      whenever its Frobenius norm exceeds ``hidden_max_norm`` (e.g. V1's 85.4 -> 25.0).
    - ``output_scale != 1.0`` multiplies the final linear layer weight+bias by
      ``output_scale``, which divides all raw logits identically (preserving argmax
      ranking while restoring healthy softmax gradients and entropy).
    """
    head = getattr(model, "policy_head", None)
    before = policy_head_weight_norms(model)
    applied_hidden_scale = 1.0
    applied_output_scale = 1.0
    if head is not None:
        linears = [mod for mod in head if isinstance(mod, torch.nn.Linear)]
        if len(linears) >= 2 and hidden_max_norm > 0.0:
            first = linears[0]
            cur_norm = float(first.weight.detach().float().norm().item())
            if cur_norm > float(hidden_max_norm):
                scale = float(hidden_max_norm) / cur_norm
                first.weight.mul_(scale)
                if first.bias is not None:
                    first.bias.mul_(scale)
                applied_hidden_scale = scale
        if linears and output_scale > 0.0 and abs(float(output_scale) - 1.0) > 1e-9:
            last = linears[-1]
            last.weight.mul_(float(output_scale))
            if last.bias is not None:
                last.bias.mul_(float(output_scale))
            applied_output_scale = float(output_scale)
    after = policy_head_weight_norms(model)
    return {
        "before": before,
        "after": after,
        "applied_hidden_scale": round(applied_hidden_scale, 6),
        "applied_output_scale": round(applied_output_scale, 6),
    }


def compute_logit_l2_loss(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared magnitude of valid action logits (z-loss style scale stabilizer)."""
    valid = (mask > 0).to(logits.dtype)
    safe_logits = torch.where(mask > 0, logits, logits.new_zeros(()))
    # Center per-row over valid actions so constant shift does not dominate, plus gentle raw norm.
    valid_cnt = valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean_valid = (safe_logits * valid).sum(dim=-1, keepdim=True) / valid_cnt
    centered = torch.where(mask > 0, safe_logits - mean_valid, logits.new_zeros(()))
    return (centered.square() * valid).sum() / valid.sum().clamp_min(1.0)


def _safe_rate(num: int, den: int) -> float | None:
    return round(float(num) / float(den), 4) if den > 0 else None


def audit_behavior_from_arrays(
    state: np.ndarray,
    candidates: np.ndarray,
    mask: np.ndarray,
    chosen_slot: np.ndarray,
    *,
    logits: np.ndarray | None = None,
    model: torch.nn.Module | None = None,
) -> dict[str, Any]:
    """Compute the 12-item tactical behavior scorecard directly from V3 tensors.

    Works identically on KSCB validation shards and online PPO rollout batches
    with zero extra schema fields.
    """
    n = int(state.shape[0])
    if n == 0:
        return {"n": 0}

    state_f = np.asarray(state, dtype=np.float32)
    cand_f = np.asarray(candidates, dtype=np.float32)
    valid = np.asarray(mask, dtype=np.float32) > 0.5
    chosen = np.asarray(chosen_slot, dtype=np.int64)
    rows_idx = np.arange(n)

    valid_cnt = valid.sum(axis=1)
    nontrivial = valid_cnt >= 2

    # Relative counts: (me, next_opp, partner, prev_opp)
    pub = np.rint(state_f[:, STATE_PUBLIC_COUNTS_OFFSET : STATE_PUBLIC_COUNTS_OFFSET + 4] * 27.0).astype(np.int32)
    my_cards = pub[:, 0]
    opp_next = pub[:, 1]
    opp_prev = pub[:, 3]
    # Min positive opponent count (0 if both finished)
    opp_next_pos = np.where(opp_next > 0, opp_next, 99)
    opp_prev_pos = np.where(opp_prev > 0, opp_prev, 99)
    min_opp = np.minimum(opp_next_pos, opp_prev_pos)
    min_opp = np.where(min_opp == 99, 0, min_opp)

    is_lead = state_f[:, STATE_TRICK_KIND_OFFSET + _IDX_TRICK_LEAD] > 0.5
    holder_partner = state_f[:, STATE_LAST_PLAYER_OFFSET + 2] > 0.5
    holder_opp = (state_f[:, STATE_LAST_PLAYER_OFFSET + 1] + state_f[:, STATE_LAST_PLAYER_OFFSET + 3]) > 0.5

    # Per-candidate decoded attributes
    kind_oh = cand_f[:, :, CARD_DIM : CARD_DIM + ACTION_KIND_DIM]
    cand_kind = np.argmax(kind_oh, axis=-1)
    cand_cards = np.rint(cand_f[:, :, :CARD_DIM].sum(axis=-1) * 2.0).astype(np.int32)
    cand_is_pass = (cand_kind == _IDX_PASS) & valid
    cand_is_single = (cand_kind == _IDX_SINGLE) & valid
    cand_is_bomb = np.isin(cand_kind, _IDX_BOMBS) & valid
    cand_is_nonbomb_play = (~cand_is_pass) & (~cand_is_bomb) & valid
    cand_is_finish = (~cand_is_pass) & valid & (my_cards[:, None] > 0) & (cand_cards >= my_cards[:, None])
    cand_only_bomb = (cand_f[:, :, CANDIDATE_TACTICAL_SCALAR_OFFSET] > 0.5) & valid
    cand_must_block = cand_f[:, :, _IDX_MUST_BLOCK]

    # Chosen action attributes
    chosen_kind = cand_kind[rows_idx, chosen]
    chosen_cards = cand_cards[rows_idx, chosen]
    chosen_is_pass = chosen_kind == _IDX_PASS
    chosen_is_single = chosen_kind == _IDX_SINGLE
    chosen_is_bomb = np.isin(chosen_kind, _IDX_BOMBS)
    chosen_is_combo5p = (~chosen_is_pass) & (chosen_cards >= 5)
    chosen_is_finish = cand_is_finish[rows_idx, chosen]

    # 1. Opening / early free lead (hand >= 18)
    open_lead = is_lead & nontrivial & (my_cards >= 18)
    n_open_lead = int(open_lead.sum())
    open_single_n = int((open_lead & chosen_is_single).sum())
    open_combo5p_n = int((open_lead & chosen_is_combo5p).sum())

    # 2. All free leads cards per lead
    all_lead = is_lead & nontrivial
    n_all_lead = int(all_lead.sum())
    mean_lead_cards = round(float(chosen_cards[all_lead].mean()), 3) if n_all_lead > 0 else None

    # 3. Non-finish teammate overcall (follow partner, PASS legal, chosen does not finish)
    partner_cards = pub[:, 2]
    has_pass = cand_is_pass.any(axis=1)
    partner_follow = (~is_lead) & nontrivial & holder_partner & has_pass & (~cand_is_finish.any(axis=1))
    n_partner_follow = int(partner_follow.sum())
    partner_overcall_n = int((partner_follow & (~chosen_is_pass)).sum())

    # 3b. Stratified partner follow by partner remaining cards, trick strength, and min break_group
    level_oh = state_f[:, CARD_DIM : CARD_DIM + LEVEL_RANK_DIM]
    level_idx = np.argmax(level_oh, axis=1)
    trick_kind_oh = state_f[:, STATE_TRICK_KIND_OFFSET : STATE_TRICK_KIND_OFFSET + TRICK_KIND_DIM]
    trick_kind_idx = np.argmax(trick_kind_oh, axis=1)
    trick_rank_oh = state_f[:, _STATE_TRICK_RANK_OFFSET : _STATE_TRICK_RANK_OFFSET + RANK_DIM]
    has_trick_rank = trick_rank_oh.sum(axis=1) > 0.5
    trick_rank_idx = np.argmax(trick_rank_oh, axis=1)
    trick_strength = np.where(
        np.isin(trick_kind_idx, _IDX_TRICK_BOMBS),
        1.0,
        np.where(has_trick_rank, _RANK_STRENGTH_TABLE[level_idx, trick_rank_idx], 0.5),
    )

    partner_nonbomb = partner_follow & cand_is_nonbomb_play.any(axis=1)
    cand_brk = cand_f[:, :, _IDX_BREAK_GROUP] * 40.0
    min_nonbomb_brk = np.where(cand_is_nonbomb_play, cand_brk, 999.0).min(axis=1)

    partner_le5 = partner_follow & (partner_cards > 0) & (partner_cards <= 5)
    n_partner_le5 = int(partner_le5.sum())
    partner_le5_oc_n = int((partner_le5 & (~chosen_is_pass)).sum())

    partner_ge12_small = partner_nonbomb & (partner_cards >= 12) & (trick_strength <= 0.45)
    n_partner_ge12_small = int(partner_ge12_small.sum())
    partner_ge12_small_follow_n = int((partner_ge12_small & (~chosen_is_pass) & (~chosen_is_bomb)).sum())

    partner_brk0 = partner_nonbomb & (min_nonbomb_brk < 0.5)
    n_partner_brk0 = int(partner_brk0.sum())
    partner_brk0_follow_n = int((partner_brk0 & (~chosen_is_pass) & (~chosen_is_bomb)).sum())

    partner_brk_ge7 = partner_nonbomb & (min_nonbomb_brk >= 7.0)
    n_partner_brk_ge7 = int(partner_brk_ge7.sum())
    partner_brk_ge7_follow_n = int((partner_brk_ge7 & (~chosen_is_pass) & (~chosen_is_bomb)).sum())

    # 4. Opp has 1 card left on free lead (with a non-single option available)
    has_non_single = ((~cand_is_single) & (~cand_is_pass) & valid).any(axis=1)
    opp1_lead = is_lead & nontrivial & (min_opp == 1) & has_non_single
    n_opp1_lead = int(opp1_lead.sum())
    opp1_single_n = int((opp1_lead & chosen_is_single).sum())

    # 5. Follow opponent PASS / non-bomb PASS / only-bomb rate
    follow_opp = (~is_lead) & nontrivial & holder_opp & has_pass
    n_follow_opp = int(follow_opp.sum())
    follow_opp_pass_n = int((follow_opp & chosen_is_pass).sum())

    follow_opp_nonbomb = follow_opp & cand_is_nonbomb_play.any(axis=1)
    n_follow_opp_nonbomb = int(follow_opp_nonbomb.sum())
    follow_opp_nonbomb_pass_n = int((follow_opp_nonbomb & chosen_is_pass).sum())

    only_bomb_sit = follow_opp & (cand_only_bomb.any(axis=1) | (cand_is_bomb.any(axis=1) & (~cand_is_nonbomb_play.any(axis=1))))
    n_only_bomb = int(only_bomb_sit.sum())
    only_bomb_play_n = int((only_bomb_sit & chosen_is_bomb).sum())

    # 6. Early unpressured bomb share (among all played bombs)
    played_bomb = nontrivial & chosen_is_bomb
    n_played_bomb = int(played_bomb.sum())
    early_unpressured_bomb_n = int((played_bomb & (my_cards >= 18) & (min_opp >= 12) & (~chosen_is_finish)).sum())

    # 7. Must-block (>=0.8) escape rate against opponent (overall + bomb-only)
    row_must_block = np.where(valid, cand_must_block, 0.0).max(axis=1)
    must_block_sit = follow_opp & (row_must_block >= 0.8)
    n_must_block = int(must_block_sit.sum())
    must_block_pass_n = int((must_block_sit & chosen_is_pass).sum())
    must_block_bomb_sit = must_block_sit & only_bomb_sit
    n_must_block_bomb = int(must_block_bomb_sit.sum())
    must_block_bomb_pass_n = int((must_block_bomb_sit & chosen_is_pass).sum())

    # 8. Immediate-finish accuracy (when a 1-shot finish exists in Top-10)
    has_finish = nontrivial & cand_is_finish.any(axis=1)
    n_has_finish = int(has_finish.sum())
    finish_hit_n = int((has_finish & chosen_is_finish).sum())

    partner_le5_oc_rate = _safe_rate(partner_le5_oc_n, n_partner_le5)
    partner_ge12_small_follow_rate = _safe_rate(partner_ge12_small_follow_n, n_partner_ge12_small)
    partner_card_sensitivity = (
        round(float(partner_ge12_small_follow_rate) - float(partner_le5_oc_rate), 4)
        if partner_le5_oc_rate is not None and partner_ge12_small_follow_rate is not None
        else None
    )

    result: dict[str, Any] = {
        "n": n,
        "n_nontrivial": int(nontrivial.sum()),
        "opening_single_lead_rate": _safe_rate(open_single_n, n_open_lead),
        "opening_combo5p_lead_rate": _safe_rate(open_combo5p_n, n_open_lead),
        "opening_lead_n": n_open_lead,
        "mean_lead_cards": mean_lead_cards,
        "partner_nonfinish_overcall_rate": _safe_rate(partner_overcall_n, n_partner_follow),
        "partner_follow_n": n_partner_follow,
        "partner_le5_oc_rate": partner_le5_oc_rate,
        "partner_le5_n": n_partner_le5,
        "partner_ge12_small_follow_rate": partner_ge12_small_follow_rate,
        "partner_ge12_small_n": n_partner_ge12_small,
        "partner_card_sensitivity": partner_card_sensitivity,
        "partner_brk0_follow_rate": _safe_rate(partner_brk0_follow_n, n_partner_brk0),
        "partner_brk0_n": n_partner_brk0,
        "partner_brk_ge7_follow_rate": _safe_rate(partner_brk_ge7_follow_n, n_partner_brk_ge7),
        "partner_brk_ge7_n": n_partner_brk_ge7,
        "opp1_single_lead_rate": _safe_rate(opp1_single_n, n_opp1_lead),
        "opp1_lead_n": n_opp1_lead,
        "follow_opp_pass_rate": _safe_rate(follow_opp_pass_n, n_follow_opp),
        "follow_opp_nonbomb_pass_rate": _safe_rate(follow_opp_nonbomb_pass_n, n_follow_opp_nonbomb),
        "only_bomb_rate": _safe_rate(only_bomb_play_n, n_only_bomb),
        "only_bomb_n": n_only_bomb,
        "played_bombs_n": n_played_bomb,
        "early_unpressured_bomb_share": _safe_rate(early_unpressured_bomb_n, n_played_bomb),
        "must_block_pass_rate": _safe_rate(must_block_pass_n, n_must_block),
        "must_block_n": n_must_block,
        "must_block_bomb_pass_rate": _safe_rate(must_block_bomb_pass_n, n_must_block_bomb),
        "must_block_bomb_n": n_must_block_bomb,
        "immediate_finish_acc": _safe_rate(finish_hit_n, n_has_finish),
        "immediate_finish_n": n_has_finish,
    }

    if logits is not None:
        logits_f = np.asarray(logits, dtype=np.float32)
        nt_idx = np.flatnonzero(nontrivial)
        if nt_idx.size > 0:
            sub_l = logits_f[nt_idx]
            sub_v = valid[nt_idx]
            masked_l = np.where(sub_v, sub_l, -1e9)
            row_max = masked_l.max(axis=1, keepdims=True)
            ex = np.where(sub_v, np.exp(np.clip(masked_l - row_max, -80.0, 0.0)), 0.0)
            probs = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
            ent = -(np.where(probs > 1e-12, probs * np.log(np.maximum(probs, 1e-12)), 0.0)).sum(axis=1)
            max_p = probs.max(axis=1)
            sorted_l = np.sort(masked_l, axis=1)
            margins = sorted_l[:, -1] - sorted_l[:, -2]
            result["mean_entropy"] = round(float(ent.mean()), 4)
            result["median_entropy"] = round(float(np.median(ent)), 4)
            result["p_gt99_rate"] = round(float((max_p > 0.99).mean()), 4)
            result["mean_logit_margin"] = round(float(margins.mean()), 4)

            # Vote-split mis-PASS gate: P(PASS) < 0.50 yet greedy argmax picks PASS.
            sub_pass = cand_is_pass[nt_idx]
            sub_has_pass = sub_pass.any(axis=1)
            argmax_slots = masked_l.argmax(axis=1)
            argmax_is_pass = sub_pass[np.arange(nt_idx.size), argmax_slots]
            p_pass = (probs * sub_pass).sum(axis=1)
            vs_pass = sub_has_pass & argmax_is_pass & (p_pass < 0.50)
            sub_follow_opp = follow_opp[nt_idx]
            opp_vs_pass = sub_follow_opp & argmax_is_pass & (p_pass < 0.50)
            result["vote_split_pass_n"] = int(vs_pass.sum())
            result["vote_split_pass_rate"] = _safe_rate(int(vs_pass.sum()), int(sub_has_pass.sum()))
            result["opp_vote_split_pass_n"] = int(opp_vs_pass.sum())
            result["opp_vote_split_pass_rate"] = _safe_rate(int(opp_vs_pass.sum()), int(sub_follow_opp.sum()))

    if model is not None:
        result.update(policy_head_weight_norms(model))
    return result


def format_behavior_scorecard(audit: dict[str, Any], *, label: str = "audit") -> str:
    """Compact one-line human-readable tactical summary for Kaggle logs."""
    def _pct(key: str) -> str:
        v = audit.get(key)
        return "n/a" if v is None else f"{100.0 * float(v):.1f}%"

    def _num(key: str, fmt: str = ".2f") -> str:
        v = audit.get(key)
        return "n/a" if v is None else format(float(v), fmt)

    return (
        f"[behavior:{label}] n={audit.get('n_nontrivial', audit.get('n', 0))} "
        f"open_1={_pct('opening_single_lead_rate')}(n={audit.get('opening_lead_n', 0)}) "
        f"open_5+={_pct('opening_combo5p_lead_rate')} "
        f"lead_cards={_num('mean_lead_cards')} "
        f"partner_oc={_pct('partner_nonfinish_overcall_rate')}(le5={_pct('partner_le5_oc_rate')},ge12s={_pct('partner_ge12_small_follow_rate')}) "
        f"opp1_single={_pct('opp1_single_lead_rate')}(n={audit.get('opp1_lead_n', 0)}) "
        f"only_bomb={_pct('only_bomb_rate')}(n={audit.get('only_bomb_n', 0)}) "
        f"early_bomb={_pct('early_unpressured_bomb_share')}(n={audit.get('played_bombs_n', 0)}) "
        f"mb_pass={_pct('must_block_pass_rate')}(n={audit.get('must_block_n', 0)}) "
        f"vsplit={_pct('opp_vote_split_pass_rate')}(n={audit.get('opp_vote_split_pass_n', 0)}) "
        f"fin_acc={_pct('immediate_finish_acc')}(n={audit.get('immediate_finish_n', 0)}) "
        f"medH={_num('median_entropy', '.3f')} margin={_num('mean_logit_margin', '.2f')} "
        f"headW={_num('policy_head_0_w_norm', '.1f')}"
    )


@torch.inference_mode()
def run_endgame_2to3_audit(
    model: torch.nn.Module,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Audit multi-level 2-to-3 card free-lead endgame keep-high accuracy.

    Verifies the policy leads the weaker card/pair and retains the highest control
    card (including dynamic trump level cards and jokers) across multiple levels.
    """
    dev = torch.device(device)
    was_training = model.training
    model.eval()
    gen = ActionGenerator()
    ranker = StructuralCandidateRanker(max_partitions=8, budget=RetrievalBudget.realtime(1.0))

    # (name, level, hand, expected_lead_kind, expected_lead_rank)
    # Note: By the 2-Step Boss Closure Theorem, when holding 2 hands where one is
    # strictly unbeatable by any non-bomb in the unseen pool (e.g. RJ), leading RJ
    # first guarantees an immediate 2-step finish against all non-bomb hands;
    # when higher unseen cards still exist (e.g. S2/SA/SK with jokers unseen),
    # probing with the weaker card preserves retake control.
    cases = [
        ("L2_S2_C5", "2", ["S2", "C5"], "Single", "5"),
        ("L9_S2_C5", "9", ["S2", "C5"], "Single", "5"),
        ("L9_S9_C5", "9", ["S9", "C5"], "Single", "5"),
        ("L9_SA_C5", "9", ["SA", "C5"], "Single", "5"),
        ("L9_RJ_C5", "9", ["RJ", "C5"], "Single", "RJ"),
        ("L8_SK_D4", "8", ["SK", "D4"], "Single", "4"),
        ("L5_D5_C7", "5", ["D5", "C7"], "Single", "7"),
        ("LA_SA_CK", "A", ["SA", "CK"], "Single", "K"),
        ("L2_33_RJ", "2", ["C3", "D3", "RJ"], "Single", "RJ"),
        ("L7_44_S7", "7", ["S4", "H4", "S7"], "Pair", "4"),
    ]
    rows: list[dict[str, Any]] = []
    hits = 0
    try:
        for name, level, hand, exp_kind, exp_rank in cases:
            ctx = build_context(
                dict(
                    my_seat=0,
                    curRank=level,
                    current_kind="Lead",
                    public_counts=[len(hand), 12, 8, 12],
                    history=[],
                    played_cards=[],
                )
            )
            legal = list(gen.generate(hand, ctx))
            ranked = ranker.rank(hand, legal, ctx, top_k=TOPK)
            state, cands, mask = featurize_topk(hand, ctx, ranked, top_k=TOPK)
            hist = history_features([], my_seat=0)
            logits, _ = model(
                torch.as_tensor(state, dtype=torch.float32, device=dev).unsqueeze(0),
                torch.as_tensor(cands, dtype=torch.float32, device=dev).unsqueeze(0),
                torch.as_tensor(mask, dtype=torch.float32, device=dev).unsqueeze(0),
                torch.as_tensor(hist, dtype=torch.float32, device=dev).unsqueeze(0),
            )
            masked_l = logits[0].masked_fill(
                torch.as_tensor(mask, dtype=torch.float32, device=dev) <= 0, -1e9
            )
            slot = int(torch.argmax(masked_l).item())
            chosen = ranked[slot].action
            ok = chosen.kind == exp_kind and chosen.rank == exp_rank
            if ok:
                hits += 1
            rows.append(
                {
                    "case": name,
                    "level": level,
                    "hand": hand,
                    "expected": f"{exp_kind}({exp_rank})",
                    "chosen": f"{chosen.kind}({chosen.rank})",
                    "passed": ok,
                }
            )
    finally:
        if was_training:
            model.train()

    acc = round(hits / max(1, len(cases)), 4)
    return {
        "passed": acc >= 0.90,
        "endgame_2to3_keep_high_acc": acc,
        "hits": hits,
        "total": len(cases),
        "cases": rows,
    }


def run_retrieval_regression_checks() -> dict[str, Any]:
    """Verify Bug A (lead finish bomb), Bug B (follow finish bomb), Bug C (dedup), and seat parity."""
    gen = ActionGenerator()
    rankers = {
        "unbudgeted": StructuralCandidateRanker(max_partitions=8, budget=None),
        "budgeted": StructuralCandidateRanker(max_partitions=8, budget=RetrievalBudget.realtime(1.0)),
    }
    report: dict[str, Any] = {"passed": True, "checks": {}}

    # Bug A: level 8, free lead, 4x 8s, opponent has 1 card -> Bomb MUST be #1 in Top-10
    hand_a = ["S8", "S8", "C8", "D8"]
    ctx_a = build_context(dict(my_seat=2, curRank="8", current_kind="Lead", public_counts=[4, 1, 10, 10]))
    legal_a = list(gen.generate(hand_a, ctx_a))
    for name, r in rankers.items():
        rows = r.rank(hand_a, legal_a, ctx_a, top_k=10)
        ok = bool(rows) and rows[0].action.kind == "Bomb" and len(rows[0].action.cards) == 4
        report["checks"][f"bug_a_lead_finish_bomb_{name}"] = {
            "passed": ok,
            "top1": f"{rows[0].action.kind}({len(rows[0].action.cards)})" if rows else "empty",
            "top1_score": round(float(rows[0].score), 2) if rows else None,
        }
        if not ok:
            report["passed"] = False

    # Bug B: level 4, follow Single D4, 4x 7s -> Bomb MUST rank #1 above PASS
    hand_b = ["S7", "S7", "C7", "C7"]
    ctx_b = build_context(
        dict(
            my_seat=1,
            curRank="4",
            current_kind="Single",
            current_rank="4",
            current_size=1,
            last_player=0,
            public_counts=[4, 0, 2, 14],
        )
    )
    legal_b = list(gen.generate(hand_b, ctx_b))
    for name, r in rankers.items():
        rows = r.rank(hand_b, legal_b, ctx_b, top_k=10)
        ok = bool(rows) and rows[0].action.kind == "Bomb" and rows[0].score > 1500.0
        report["checks"][f"bug_b_follow_finish_bomb_{name}"] = {
            "passed": ok,
            "top1": f"{rows[0].action.kind}({len(rows[0].action.cards)})" if rows else "empty",
            "top1_score": round(float(rows[0].score), 2) if rows else None,
        }
        if not ok:
            report["passed"] = False

    # Bug C: suit duplicates ['DQ','CQ','HQ','DQ'] deduplicated cleanly to 4 distinct moves
    hand_c = ["DQ", "CQ", "HQ", "DQ"]
    ctx_c = build_context(dict(my_seat=0, curRank="2", current_kind="Lead", public_counts=[4, 10, 10, 10]))
    legal_c = list(gen.generate(hand_c, ctx_c))
    rows_c = rankers["budgeted"].rank(hand_c, legal_c, ctx_c, top_k=10)
    ok_c = len(rows_c) == 4 and rows_c[0].action.kind == "Bomb"
    report["checks"]["bug_c_suit_dedup"] = {
        "passed": ok_c,
        "raw_legal": len(legal_c),
        "deduped_topk": len(rows_c),
    }
    if not ok_c:
        report["passed"] = False

    # Seat perspective invariance across seats 0..3
    seat_sigs = []
    for s in range(4):
        ctx_s = build_context(
            dict(
                my_seat=s,
                curRank="5",
                current_kind="Single",
                current_rank="7",
                current_size=1,
                last_player=(s + 1) % 4,
                public_counts=[10, 1, 8, 15],
            )
        )
        tc = build_tempo_context(ctx_s)
        seat_sigs.append(
            (
                round(pressure(ctx_s, "Single"), 6),
                round(short_opponent_pressure(ctx_s), 6),
                round(tc.must_block, 6),
                round(tc.opponent_short_pressure, 6),
                round(tc.partner_min_steps, 6),
            )
        )
    ok_seat = len(set(seat_sigs)) == 1 and seat_sigs[0][0] == 1.0 and seat_sigs[0][2] == 1.0
    report["checks"]["seat_perspective_invariance"] = {
        "passed": ok_seat,
        "signatures": [list(sig) for sig in seat_sigs],
    }
    if not ok_seat:
        report["passed"] = False

    # V4 dynamic teammate_overcall_penalty & non-phantom break_group_penalty checks
    act_follow = ActionCandidate(0, "Single", ("S9",), "9")
    ctx_p_short = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="3",
        current_size=1, last_player=2, public_counts=[14, 10, 4, 10],
    ))
    ctx_p_long_small = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="3",
        current_size=1, last_player=2, public_counts=[14, 10, 18, 10],
    ))
    ctx_p_long_high = build_context(dict(
        my_seat=0, curRank="2", current_kind="Single", current_rank="A",
        current_size=1, last_player=2, public_counts=[14, 10, 18, 10],
    ))
    oc_short = teammate_overcall_penalty(act_follow, ctx_p_short)
    oc_long_small = teammate_overcall_penalty(act_follow, ctx_p_long_small)
    oc_long_high = teammate_overcall_penalty(act_follow, ctx_p_long_high)
    ok_oc = oc_short >= 1.2 and oc_long_small <= 0.25 and oc_long_high >= 1.0
    report["checks"]["v4_dynamic_teammate_overcall"] = {
        "passed": ok_oc,
        "partner_le5": oc_short,
        "partner_ge10_small": oc_long_small,
        "partner_ge10_high": oc_long_high,
    }
    if not ok_oc:
        report["passed"] = False

    tp_grp = CardGroup("TriplePlus", ("S7", "H7", "C7", "D8", "C8"), "7")
    s3_grp = CardGroup("Single", ("S3",), "3")
    phantom_sp = CardGroup("StraightPair", ("S3", "H3", "S4", "H4", "S5", "H5"), "5")
    bomb_q = CardGroup("Bomb", ("SQ", "HQ", "CQ", "DQ"), "Q")
    p_opt = Partition((tp_grp, s3_grp))
    p_sub = Partition((phantom_sp, bomb_q, s3_grp))
    brk_kicker = break_group_penalty(ActionCandidate(0, "Single", ("D8",), "8"), [p_opt, p_sub])
    brk_core = break_group_penalty(ActionCandidate(1, "Single", ("S7",), "7"), [p_opt, p_sub])
    brk_loose = break_group_penalty(ActionCandidate(2, "Single", ("S3",), "3"), [p_opt, p_sub])
    brk_bomb = break_group_penalty(ActionCandidate(3, "Single", ("SQ",), "Q"), [p_opt, p_sub])
    ok_brk = brk_kicker < 2.0 and brk_core > 7.0 and brk_loose == 0.0 and brk_bomb > 14.0
    report["checks"]["v4_nonphantom_break_penalty"] = {
        "passed": ok_brk,
        "kicker": round(brk_kicker, 3),
        "core": round(brk_core, 3),
        "loose_single": round(brk_loose, 3),
        "bomb": round(brk_bomb, 3),
    }
    if not ok_brk:
        report["passed"] = False

    if not report["passed"]:
        raise RuntimeError(f"Retrieval regression checks failed: {report}")
    return report
