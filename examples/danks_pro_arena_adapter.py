"""V3 + RetrievalBudget + V3Pro (SafeGate, Rules, PureExact) over guandan-arena."""
from __future__ import annotations

from dataclasses import replace
import time

import DanKS
from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.scoring import BREAK_PENALTY_PROFILES, ScoreWeights
from DanKSPro import ProPolicy, PureExactConfig
from DanKSPro.endgame.public_table import reconstruct_public_table
from danks_arena_adapter import (
    DEFAULT_SHA256,
    _convert_action,
    _convert_native,
    _convert_observation,
    _level,
    _load_model,
    _seat,
)
from guandan_arena.protocol import Action, AgentContext, Observation


INFERENCE_VERSION = "danks-v3pro-phase1-v1"


class DanKSProArenaAgent:
    """Configurable Phase 1 V3Pro arena agent; zero private-hand leakage."""

    inference_version = INFERENCE_VERSION

    def __init__(
        self,
        checkpoint,
        seat: int,
        *,
        expected_sha256: str = DEFAULT_SHA256,
        max_partitions: int = 8,
        budget: RetrievalBudget | None = None,
        break_profile: str = "default",
        break_group_weight: float | None = None,
        safe_gate_enabled: bool = True,
        rules_enabled: bool = True,
        rules_time_budget_sec: float | None = 0.15,
        pure_exact_config: PureExactConfig | None = None,
        pro_enabled: bool = True,
    ) -> None:
        if DanKS.GENERATION != "v3":
            raise RuntimeError("DanKSProArenaAgent requires DanKS V3")
        if not _seat(seat):
            raise ValueError("Invalid agent seat")
        if type(max_partitions) is not int or max_partitions <= 0:
            raise ValueError("max_partitions must be a positive integer")
        if break_profile not in BREAK_PENALTY_PROFILES:
            raise ValueError(f"Unknown break_profile: {break_profile!r}")
        self.seat = seat
        self.max_partitions = max_partitions
        self.budget = budget
        self.break_profile_name = break_profile
        self.break_group_weight = break_group_weight
        self.safe_gate_enabled = bool(safe_gate_enabled)
        self.rules_enabled = bool(rules_enabled)
        self.rules_time_budget_sec = rules_time_budget_sec
        self.pure_exact_config = pure_exact_config
        self.pro_enabled = bool(pro_enabled)
        self._shared = _load_model(checkpoint, expected_sha256)
        self.checkpoint_sha256 = self._shared.sha256
        self._context: AgentContext | None = None
        self.policy: ProPolicy | None = None
        self.last_diagnostics: dict = {}

    def _build_policy(self) -> ProPolicy:
        profile = BREAK_PENALTY_PROFILES[self.break_profile_name]
        weights = ScoreWeights()
        if self.break_group_weight is not None:
            weights = replace(weights, break_group=float(self.break_group_weight))
        elif self.break_profile_name != "default":
            weights = replace(weights, break_group=profile.recommended_group_weight)
        ranker = StructuralCandidateRanker(
            max_partitions=self.max_partitions,
            break_profile=profile,
            weights=weights,
            budget=self.budget,
        )
        return ProPolicy(
            self._shared.model,
            ranker=ranker,
            device="cpu",
            enabled=self.pro_enabled,
            safe_gate_enabled=self.safe_gate_enabled,
            rules_enabled=self.rules_enabled,
            rules_time_budget_sec=self.rules_time_budget_sec,
            pure_exact_config=self.pure_exact_config,
        )

    def reset(self, context: AgentContext) -> None:
        if not _seat(context.seat) or context.seat != self.seat or not _level(context.level):
            raise ValueError("Reset context has the wrong seat or level")
        self._context = context
        self.policy = self._build_policy()
        self.last_diagnostics = {}

    def _refine_with_public_table(
        self,
        observation: Observation,
        inputs: dict,
        record: dict,
        baseline: int,
    ) -> tuple[int, float]:
        cfg = self.pure_exact_config
        if not (self.pro_enabled and cfg is not None and cfg.enabled):
            return baseline, 0.0
        public = observation.public_state
        abs_counts = [int(c) for c in public["num_cards_left"]]
        total_remaining = sum(abs_counts)
        if not 0 < total_remaining <= int(cfg.max_total_remaining):
            record["trace"]["endgame"] = dict(
                reason="above_pure_exact_threshold", applied=False
            )
            return baseline, 0.0
        started = time.perf_counter()
        try:
            following = any(action.kind == "PASS" for action in inputs["actions"])
            greater_pos = None
            greater_action = None
            if following:
                greater_pos = int(public["greaterPos"])
                raw_target = public["greaterAction"]
                target = (
                    _convert_action(raw_target, observation.level)
                    if isinstance(raw_target, Action)
                    else _convert_native(raw_target)
                )
                greater_action = (target.kind, target.rank, target.cards)
            finished = [int(s) for s in public.get("finished_players", ())]
            env = reconstruct_public_table(
                level=observation.level,
                actor_seat=observation.seat,
                actor_hand=inputs["hand"],
                played_cards=inputs["context"].played_cards,
                public_counts=abs_counts,
                finished_players=finished,
                following=following,
                greater_pos=greater_pos,
                greater_action=greater_action,
            )
            selected = self.policy.refine_endgame(
                env,
                actor_seat=observation.seat,
                actor_hand=inputs["hand"],
                played_cards=inputs["context"].played_cards,
                public_counts=abs_counts,
                record=record,
            )
        except Exception as exc:
            record["trace"]["endgame"] = dict(
                reason="public_table_error", applied=False, error=str(exc)
            )
            return baseline, time.perf_counter() - started
        return int(selected), time.perf_counter() - started

    def act(self, observation: Observation) -> int:
        if self._context is None or self.policy is None:
            raise RuntimeError("reset(context) is required before act")
        if observation.seat != self.seat or observation.level != self._context.level:
            raise ValueError("Observation disagrees with reset context")
        self.last_diagnostics = {}
        t_start = time.perf_counter()
        inputs = _convert_observation(observation)
        legal_ids = {action.index for action in inputs["actions"]}

        t_act = time.perf_counter()
        with self._shared.lock:
            action_id, record = self.policy.act(
                inputs["hand"],
                inputs["context"],
                inputs["actions"],
                history=inputs["events"],
            )
        act_sec = time.perf_counter() - t_act

        final_id, endgame_sec = self._refine_with_public_table(
            observation, inputs, record, int(action_id)
        )
        if final_id not in legal_ids:
            raise ValueError(f"DanKSProArenaAgent produced illegal action {final_id!r}")

        total_sec = time.perf_counter() - t_start
        trace = record["trace"]
        rank_stats = dict(getattr(self.policy.ranker, "last_rank_stats", {}) or {})
        endgame_trace = trace.get("endgame", {})
        same_type = trace.get("same_type", {})
        safe_gate = trace.get("safe_gate", {})
        self.last_diagnostics = dict(
            action_id=int(final_id),
            total_sec=float(total_sec),
            act_sec=float(act_sec),
            rank_sec=float(rank_stats.get("elapsed_sec", 0.0)),
            endgame_sec=float(endgame_sec),
            degradation_stage=int(rank_stats.get("degradation_stage", 0)),
            budget_hit=bool(rank_stats.get("budget_hit", False)),
            legal_action_count=len(legal_ids),
            candidate_count=len(record["ordered_candidate_indices"]),
            candidate_action_ids=[int(i) for i in record["ordered_candidate_indices"]],
            public_counts=[int(c) for c in inputs["context"].public_counts],
            history_count=len(inputs["events"]),
            ppo_action=int(trace["ppo_action"]),
            rules_action=int(trace["rules_action"]),
            final_action=int(final_id),
            safe_gate_status=str(safe_gate.get("status", "")),
            safe_gate_masked_count=len(safe_gate.get("masked", ())),
            rules_applied=bool(same_type.get("applied", False)),
            rules_kind=same_type.get("rule"),
            endgame_applied=bool(endgame_trace.get("applied", False)),
            endgame_reason=str(endgame_trace.get("reason", "")),
            endgame_status=str(endgame_trace.get("status", "")),
            endgame_worlds=int(endgame_trace.get("total_allocations", 0) or 0),
            endgame_nodes=int(endgame_trace.get("nodes", 0) or 0),
        )
        return int(final_id)
