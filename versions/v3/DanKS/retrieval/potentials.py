"""Game-theoretic potentials for NewRet-v3 candidate ranking.

Implements three continuous, state-consistent potentials evaluated after
partition selection (preserving 100% bit-exact parity between C++ ``danks_cover``
/ ``danks_actor_core`` and pure Python):

1. **Entry-Exit Control Conservation (``control_deficit_potential``)**:
   Penalizes transitions into Dead-Weight states (0 entry controls left with
   multiple weak exit groups) and unbacked early/midgame bomb spending when
   opponents hold deep hands, while rewarding zero-deficit closing sprints.
2. **Posterior Beat Probability & 2-Step Boss Closure (``posterior_lead_potential``)**:
   Prices free-lead actions using exact unseen card counts ``C_unseen`` to
   enforce 2-step unbeatable-boss closure (e.g. ``[BJ, D8]`` when 0 ``RJ`` remain),
   opponent 1/2-card alert suppression, partner 1/2-card exact-size feeding,
   and early straight-inflation dampening.
3. **Continuous Carry-Support Role Factor (``carry_role_factor`` & ``role_cooperation_potential``)**:
   Decomposes team utility between Carry (``alpha -> 1``) and Support (``alpha -> 0``)
   roles so weak hands protect partner's initiative and feed playable pairs.
"""
from __future__ import annotations

from collections import Counter
import math

from .cards import card_rank, heart_level_card, rank_strength
from .context import RetrievalContext
from .models import ActionCandidate, CardGroup, Partition
from .rules import POINTS, normalize_kind, plain_points
from .tempo import TempoContext

BOMB_KINDS = frozenset({"Bomb", "StraightFlush", "FourKings"})
SEQUENCE_KINDS = frozenset({"Straight", "StraightPair", "StraightTriple"})


def _min_positive_opp_cards(ctx: RetrievalContext) -> int:
    vals = [int(ctx.public_counts[i]) for i in (1, 3) if len(ctx.public_counts) > i and int(ctx.public_counts[i]) > 0]
    return min(vals) if vals else 0


def _max_opp_cards(ctx: RetrievalContext) -> int:
    vals = [int(ctx.public_counts[i]) for i in (1, 3) if len(ctx.public_counts) > i]
    return max(vals) if vals else 0


def _wild_unseen_count(ctx: RetrievalContext) -> int:
    wild = heart_level_card(ctx.cur_rank)
    if not wild or not ctx.remaining_detail:
        return 0
    return max(0, int(ctx.remaining_detail.get(wild, 0)))


def higher_nonbomb_combo_count(
    kind: str,
    rank: str | None,
    size: int,
    ctx: RetrievalContext,
) -> int:
    """Count distinct unseen non-bomb combos/ranks capable of beating ``(kind, rank, size)``."""
    norm_kind = normalize_kind(kind)
    if norm_kind in BOMB_KINDS or norm_kind == "PASS" or size <= 0:
        return 0
    max_opp = _max_opp_cards(ctx)
    if max_opp < size:
        return 0
    if not rank or not ctx.remaining_by_rank:
        return 6

    cur_rank = ctx.cur_rank
    my_strength = rank_strength(rank, cur_rank, ctx.remaining_detail)
    wild_unseen = _wild_unseen_count(ctx)

    if norm_kind == "Single":
        total = 0
        for other_r, cnt in ctx.remaining_by_rank.items():
            if cnt > 0 and rank_strength(other_r, cur_rank, ctx.remaining_detail) > my_strength:
                total += int(cnt)
        return total

    if norm_kind == "Pair":
        higher_ranks = 0
        for other_r, cnt in ctx.remaining_by_rank.items():
            c = int(cnt)
            if c <= 0 and not (other_r == cur_rank and wild_unseen >= 2):
                continue
            if rank_strength(other_r, cur_rank, ctx.remaining_detail) <= my_strength:
                continue
            if other_r in ("BJ", "RJ"):
                if c >= 2:
                    higher_ranks += 1
            else:
                # Non-joker pair can use unseen natural copies + unseen heart-level wilds.
                nat_nonwild = max(0, c - wild_unseen) if other_r == cur_rank else c
                if nat_nonwild + wild_unseen >= 2:
                    higher_ranks += 1
        return higher_ranks

    if norm_kind in {"Triple", "TriplePlus"}:
        higher_ranks = 0
        for other_r, cnt in ctx.remaining_by_rank.items():
            if other_r in ("BJ", "RJ"):
                continue
            c = int(cnt)
            if rank_strength(other_r, cur_rank, ctx.remaining_detail) <= my_strength:
                continue
            nat_nonwild = max(0, c - wild_unseen) if other_r == cur_rank else c
            if nat_nonwild + wild_unseen >= 3:
                higher_ranks += 1
        return higher_ranks

    if norm_kind in SEQUENCE_KINDS:
        if rank == "A":
            # A-high Straight / StraightPair / StraightTriple cannot be beaten without a bomb.
            return 0
        my_pts = plain_points(rank)
        higher_tops = 0
        for other_r, cnt in ctx.remaining_by_rank.items():
            if other_r in ("BJ", "RJ"):
                continue
            if plain_points(other_r) > my_pts and (int(cnt) + wild_unseen) >= (1 if norm_kind == "Straight" else 2):
                higher_tops += 1
        return higher_tops

    return 4


def nonbomb_unbeatability(
    kind: str,
    rank: str | None,
    size: int,
    ctx: RetrievalContext,
) -> float:
    """Return ``beta in [0, 1]`` where ``1.0`` means zero non-bomb beaters exist in unseen pool."""
    higher = higher_nonbomb_combo_count(kind, rank, size, ctx)
    if higher <= 0:
        return 1.0
    return math.exp(-0.85 * float(higher))


def partition_control_profile(
    partition: Partition,
    ctx: RetrievalContext,
) -> tuple[float, float, int, int]:
    """Return ``(entry_controls, exit_burden, bomb_count, low_single_count)`` for ``partition``."""
    entries = 0.0
    exits = 0.0
    bomb_count = 0
    low_singles = 0

    for group in partition.groups:
        gk = normalize_kind(group.kind)
        if gk == "FourKings":
            entries += 1.65
            bomb_count += 1
            continue
        if gk == "StraightFlush":
            entries += 1.40
            bomb_count += 1
            continue
        if gk == "Bomb":
            entries += 1.15 + 0.15 * max(0, group.size - 4)
            bomb_count += 1
            continue

        gr = group.rank or (card_rank(group.cards[0]) if group.cards else None)
        if gk in {"Single", "Pair", "Triple", "TriplePlus"}:
            st = rank_strength(gr, ctx.cur_rank, ctx.remaining_detail) if gr else 0.0
        elif gk in SEQUENCE_KINDS:
            st = plain_points(gr) / max(1.0, float(POINTS["A"])) if gr else 0.5
        else:
            st = 0.5

        beta = nonbomb_unbeatability(gk, gr, group.size, ctx)
        if beta >= 0.85 or st >= 0.90:
            entries += 0.90
        elif beta >= 0.45 or st >= 0.76:
            entries += 0.42
        elif st < 0.62:
            exits += 1.0
            if gk == "Single":
                low_singles += 1
        else:
            exits += 0.45

    return entries, exits, bomb_count, low_singles


def carry_role_factor(
    before_partition: Partition,
    ctx: RetrievalContext,
) -> float:
    """Compute continuous team role factor ``alpha_carry in [0.05, 0.95]``."""
    entries, exits, bomb_count, _low_s = partition_control_profile(before_partition, ctx)
    my_cards = int(ctx.public_counts[0]) if ctx.public_counts else 27
    pt_cards = int(ctx.public_counts[2]) if len(ctx.public_counts) > 2 else 27
    steps = float(before_partition.hand_count)

    # Strong structural control and fewer steps push toward Carry (1.0);
    # fragmented low-control hands or trailing far behind partner push toward Support (0.0).
    raw = (
        0.52
        + 0.18 * (entries - 1.5)
        + 0.12 * float(bomb_count)
        - 0.07 * max(0.0, steps - 6.0)
        - 0.05 * max(0.0, exits - 3.0)
        + 0.04 * float(pt_cards - my_cards)
    )
    if pt_cards > 0 and pt_cards <= 5 and my_cards >= pt_cards + 3:
        raw -= 0.30
    return max(0.05, min(0.95, raw))


def _demoted_level_cards_in_sequence(action: ActionCandidate, ctx: RetrievalContext) -> int:
    """Count plain level cards demoted to natural rank inside a non-bomb sequence."""
    if not ctx.cur_rank or normalize_kind(action.kind) not in SEQUENCE_KINDS:
        return 0
    wild = heart_level_card(ctx.cur_rank)
    return sum(
        1
        for c in action.cards
        if c != wild and card_rank(c) == ctx.cur_rank
    )


def posterior_lead_potential(
    action: ActionCandidate,
    after_partition: Partition,
    before_partition: Partition,
    ctx: RetrievalContext,
    *,
    alpha_carry: float,
) -> float:
    """Evaluate free-lead survival, 2-step boss closure, opponent-alert, and partner-feed."""
    if normalize_kind(ctx.current_kind) != "Lead" or action.kind == "PASS" or not action.cards:
        return 0.0

    kind = normalize_kind(action.kind)
    my_cards = int(ctx.public_counts[0]) if ctx.public_counts else len(action.cards)
    if action.size >= my_cards:
        return 0.0  # Immediate 1-shot finish already handled upstream.

    next_opp = int(ctx.public_counts[1]) if len(ctx.public_counts) > 1 else 0
    pt_cards = int(ctx.public_counts[2]) if len(ctx.public_counts) > 2 else 0
    prev_opp = int(ctx.public_counts[3]) if len(ctx.public_counts) > 3 else 0
    min_opp = _min_positive_opp_cards(ctx)
    act_strength = rank_strength(action.rank, ctx.cur_rank, ctx.remaining_detail) if action.rank else 0.0

    delta = 0.0

    # 1. Two-Step Unbeatable Boss Closure Theorem (after_partition has exactly 1 group left):
    # If action has zero (or near-zero) non-bomb beaters in unseen cards while the remaining
    # group is weaker, leading the unbeatable boss FIRST guarantees an immediate 2-step close
    # against all non-bomb hands.
    if after_partition.hand_count == 1 and len(after_partition.groups) == 1:
        rem_g: CardGroup = after_partition.groups[0]
        rem_k = normalize_kind(rem_g.kind)
        rem_r = rem_g.rank or (card_rank(rem_g.cards[0]) if rem_g.cards else None)
        beta_act = nonbomb_unbeatability(kind, action.rank, action.size, ctx) if kind not in BOMB_KINDS else 0.92
        beta_rem = nonbomb_unbeatability(rem_k, rem_r, rem_g.size, ctx) if rem_k not in BOMB_KINDS else 0.95
        if beta_act >= 0.45 and beta_act > beta_rem + 0.15:
            delta += 540.0 * (beta_act - beta_rem)
        elif beta_rem >= 0.85 and beta_rem > beta_act + 0.35 and rem_k not in BOMB_KINDS:
            delta -= 260.0 * (beta_rem - beta_act)

    # 2. Opponent 1-Card / 2-Card Alert Posterior (both next_opp and prev_opp!):
    opp1_threat = 1.0 if next_opp == 1 else (0.85 if prev_opp == 1 else 0.0)
    if opp1_threat > 0.0:
        if kind == "Single":
            # Invert small-single preference: must play from highest single down (顶大不顶小)
            # and strongly prefer multi-card leads when available.
            beta_s = nonbomb_unbeatability("Single", action.rank, 1, ctx)
            delta -= 330.0 * opp1_threat * (1.0 - max(act_strength, beta_s))
        elif kind not in BOMB_KINDS:
            # Multi-card non-bomb cannot be followed by a 1-card opponent without bombing.
            delta += 85.0 * opp1_threat

    opp2_threat = 1.0 if next_opp == 2 else (0.75 if prev_opp == 2 else 0.0)
    if opp2_threat > 0.0 and opp1_threat == 0.0 and kind == "Pair":
        beta_p = nonbomb_unbeatability("Pair", action.rank, 2, ctx)
        if act_strength < 0.72 and beta_p < 0.50:
            delta -= 175.0 * opp2_threat * (0.75 - act_strength)

    # 3. Partner Exact-Size Endgame Feed (partner_cards == 2 or partner_cards == 1):
    # When partner is at 2 cards while we are still >=3 steps away, a 5-6 card sequence
    # physically locks our 2-card partner out of finishing, whereas a low/mid Pair unlocks
    # immediate team victory (compensating for the 95*(size-1) self-release & break terms).
    if pt_cards == 2 and after_partition.hand_count >= 2:
        if kind == "Pair" and act_strength <= 0.72 and next_opp != 2:
            delta += 620.0 * (1.10 - 0.45 * act_strength)
        elif action.size > 2 and kind not in BOMB_KINDS:
            delta -= 95.0 * float(action.size - 2) + 120.0
    elif pt_cards == 1 and opp1_threat == 0.0 and after_partition.hand_count >= 2:
        if kind == "Single" and act_strength <= 0.58:
            delta += 260.0 * (1.0 - act_strength)

    # 4. Early Straight Inflation Dampening & Level-Card Demotion Protection:
    if min_opp >= 13 and my_cards >= 15 and after_partition.hand_count >= 4:
        if kind == "Straight":
            beta_st = nonbomb_unbeatability("Straight", action.rank, action.size, ctx)
            if beta_st < 0.60:
                delta -= 105.0
        elif kind == "Pair" and act_strength <= 0.68:
            # Support / balanced hands probe with clean pairs to coordinate with partner.
            delta += 35.0 + 45.0 * (1.0 - alpha_carry)

    demoted_lvl = _demoted_level_cards_in_sequence(action, ctx)
    if demoted_lvl > 0 and my_cards >= 10:
        delta -= 95.0 * float(demoted_lvl)

    return delta


def prune_dominated_lead_candidates(
    scored: list,
    ctx: RetrievalContext,
) -> list:
    """Eliminate strictly dominated free-lead candidates (Game-Theoretic IESDS).

    1. **Exact 2-Step Boss Closure Dominance**: When a non-bomb lead ``a*`` has
       ``higher_nonbomb_combo_count == 0`` (unbeatable by any non-bomb in unseen cards)
       and leaves ``raw_hand_count == 1`` (guaranteed 2-step finish against all non-bomb
       hands), any alternative lead with ``higher_nonbomb_combo_count > 0`` that leaves
       ``raw_hand_count >= 1`` is strictly dominated.
    2. **Opponent 1-Card Alert Safe-Multi Dominance**: When ``next_opp == 1`` (or
       ``prev_opp == 1`` while ``partner == 2``) and ``partner != 1``, if clean
       multi-card non-bomb leads exist (``size >= 2``, ``0%`` non-bomb escape risk),
       beatable non-finishing ``Single`` leads (``higher_nonbomb_combo_count > 0``)
       are dominated.
    """
    if len(scored) <= 1 or normalize_kind(ctx.current_kind) != "Lead":
        return scored

    my_cards = int(ctx.public_counts[0]) if ctx.public_counts else 0
    next_opp = int(ctx.public_counts[1]) if len(ctx.public_counts) > 1 else 0
    pt_cards = int(ctx.public_counts[2]) if len(ctx.public_counts) > 2 else 0
    prev_opp = int(ctx.public_counts[3]) if len(ctx.public_counts) > 3 else 0

    # Rule 1: Exact 2-step unbeatable boss closure
    has_exact_boss_close2 = any(
        normalize_kind(row.action.kind) not in BOMB_KINDS
        and row.action.kind != "PASS"
        and row.action.size < my_cards
        and int(row.details.get("raw_hand_count", row.partition.hand_count)) == 1
        and higher_nonbomb_combo_count(row.action.kind, row.action.rank, row.action.size, ctx) == 0
        for row in scored
    )
    if has_exact_boss_close2:
        kept = [
            row
            for row in scored
            if (
                row.action.size >= my_cards
                or normalize_kind(row.action.kind) in BOMB_KINDS
                or (
                    int(row.details.get("raw_hand_count", row.partition.hand_count)) == 1
                    and higher_nonbomb_combo_count(row.action.kind, row.action.rank, row.action.size, ctx) == 0
                )
            )
        ]
        if kept:
            return kept

    # Rule 2: Opponent 1-card alert when clean multi-card leads exist (and partner != 1)
    if pt_cards != 1 and (next_opp == 1 or (prev_opp == 1 and pt_cards == 2)):
        has_safe_multi = any(
            row.action.kind != "PASS"
            and normalize_kind(row.action.kind) not in BOMB_KINDS
            and row.action.size >= 2
            and float(row.details.get("break_group_penalty", 0.0)) < 14.0
            for row in scored
        )
        if has_safe_multi:
            kept = [
                row
                for row in scored
                if not (
                    normalize_kind(row.action.kind) == "Single"
                    and row.action.size < my_cards
                    and higher_nonbomb_combo_count("Single", row.action.rank, 1, ctx) > 0
                )
            ]
            if kept:
                return kept
        elif next_opp == 1 and all(normalize_kind(row.action.kind) == "Single" for row in scored if row.action.kind != "PASS"):
            # Pure-single hand into next_opp == 1 (报单): lower singles are strictly dominated
            # by the highest-strength single (顶大不顶小).
            max_st = max(
                (rank_strength(row.action.rank, ctx.cur_rank, ctx.remaining_detail) if row.action.rank else 0.0)
                for row in scored
                if row.action.kind != "PASS"
            )
            kept = [
                row
                for row in scored
                if (rank_strength(row.action.rank, ctx.cur_rank, ctx.remaining_detail) if row.action.rank else 0.0) >= max_st - 1e-6
            ]
            if kept:
                return kept

    return scored


def control_deficit_and_role_potential(
    action: ActionCandidate,
    after_partition: Partition,
    before_partition: Partition,
    before_hand_counts: Counter[str],
    ctx: RetrievalContext,
    tempo_ctx: TempoContext,
    *,
    alpha_carry: float,
) -> float:
    """Evaluate control conservation, early-bomb restraint, dead-weight avoidance, and partner protection."""
    if normalize_kind(ctx.current_kind) == "Lead":
        return 0.0

    kind = normalize_kind(action.kind)
    my_cards = int(ctx.public_counts[0]) if ctx.public_counts else 27
    if kind != "PASS" and action.size >= my_cards:
        return 0.0  # Immediate finish.

    min_opp = _min_positive_opp_cards(ctx)
    pt_cards = int(ctx.public_counts[2]) if len(ctx.public_counts) > 2 else 0
    rel_last = ((int(ctx.last_player) - int(ctx.my_seat)) % 4) if ctx.last_player is not None else -1

    # Partner currently holds the trick: protect partner in Support/Balanced roles.
    if tempo_ctx.last_player_is_partner:
        if kind == "PASS":
            return 55.0 * (1.0 - alpha_carry)
        cur_st = rank_strength(ctx.current_rank, ctx.cur_rank, ctx.remaining_detail) if ctx.current_rank else 0.5
        if pt_cards >= 10 and (alpha_carry < 0.55 or cur_st >= 0.48):
            return -135.0 * (1.15 - alpha_carry)
        return 0.0

    if kind == "PASS":
        return 0.0

    before_entries, before_exits, _b_bombs, _b_low = partition_control_profile(before_partition, ctx)
    after_entries, after_exits, _a_bombs, after_low_singles = partition_control_profile(after_partition, ctx)
    after_steps = float(after_partition.hand_count)
    cur_trick_is_bomb = normalize_kind(ctx.current_kind) in BOMB_KINDS

    delta = 0.0

    # 1. Bomb Conservation vs Zero-Deficit Closing Sprint:
    if kind in BOMB_KINDS:
        # Zero-deficit closing sprint: after bombing, remaining hand has <= 3 groups,
        # zero loose low singles, and enough entries to cover remaining exits (#14 step 40).
        zero_deficit_clear = (
            after_steps <= 3.0
            and after_low_singles == 0
            and after_exits <= 1.25 + after_entries
        )
        if zero_deficit_clear and min_opp <= 12:
            delta += 340.0
        elif tempo_ctx.must_block < 0.35 and not (1 <= pt_cards <= 3) and min_opp >= 11:
            # Unbacked early/midgame bomb when opponents still hold >=11 cards and we cannot close out:
            early_scale = min(1.30, max(0.0, (float(min_opp) - 9.5) / 9.5))
            after_deficit = max(0.0, after_exits - 1.0 - after_entries)
            step_excess = max(0.0, after_steps - 2.5)
            penalty = early_scale * (210.0 + 58.0 * step_excess + 52.0 * after_deficit)
            if cur_trick_is_bomb and after_steps >= 5.0 and min_opp >= 14:
                # Avoid early bomb-war escalation when holding a fragmented hand (#23 step 37).
                penalty += 110.0
            delta -= penalty

    # 2. Non-Bomb Control-Deficit Cliff Prevention (#24 step 36: slamming Pair RJ on Pair 55):
    else:
        after_deficit = max(0.0, after_exits - 1.0 - after_entries)
        entry_drop = before_entries - after_entries
        if (
            tempo_ctx.must_block < 0.40
            and min_opp >= 6
            and entry_drop >= 0.70
            and after_entries <= 0.55
            and after_deficit >= 0.80
            and after_steps >= 3.0
        ):
            act_st = rank_strength(action.rank, ctx.cur_rank, ctx.remaining_detail) if action.rank else 0.8
            cur_st = rank_strength(ctx.current_rank, ctx.cur_rank, ctx.remaining_detail) if ctx.current_rank else 0.5
            overkill = max(0.0, act_st - cur_st - 0.35)
            first_resp_mult = 1.30 if (rel_last == 3 and pt_cards >= 4) else 1.0
            delta -= first_resp_mult * (195.0 + 145.0 * after_deficit + 160.0 * overkill)

        # 3. Early Trump-Pair / Trump-Single Preservation (#31 step 05: breaking S4 S4 on Single ST):
        if ctx.cur_rank and my_cards >= 16 and min_opp >= 14 and tempo_ctx.must_block < 0.25:
            demoted = _demoted_level_cards_in_sequence(action, ctx)
            if demoted > 0:
                delta -= 95.0 * float(demoted)
            if kind == "Single" and action.rank == ctx.cur_rank:
                wild = heart_level_card(ctx.cur_rank)
                plain_lvl_cnt = sum(
                    cnt for card, cnt in before_hand_counts.items()
                    if card != wild and card_rank(card) == ctx.cur_rank
                )
                if plain_lvl_cnt >= 2:
                    # Breaking a natural Level Pair/Triple to play an early trump single!
                    delta -= 195.0
                elif rel_last == 3 and pt_cards >= 12:
                    # First-responder burning sole trump single before partner even acts!
                    delta -= 95.0

    return delta
