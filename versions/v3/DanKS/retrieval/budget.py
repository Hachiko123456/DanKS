from __future__ import annotations

from dataclasses import dataclass
import math
import os


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return default


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return max(minimum, default)
    try:
        return max(minimum, int(raw))
    except ValueError:
        return max(minimum, default)


def _env_float(name: str, default: float | None) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    if not math.isfinite(value) or value <= 0.0:
        return None
    return value


@dataclass(frozen=True)
class RetrievalBudget:
    """Hard wall-clock budget and staged degradation contract for retrieval.

    When ``time_budget_sec`` is set, ``StructuralCandidateRanker.rank`` runs
    three progressively cheaper stages so worst-case double-wildcard hands
    never stall behind multi-minute exact/beam enumeration:

    - Stage 0 (normal): intent-preserving prefilter + super-hand group reuse +
      chunked native/Python partitioning.
    - Stage 1 (soft deadline): narrower beam width, fewer partitions, no
      exhaustive exact cover on remaining sub-hands.
    - Stage 2 (hard deadline): stop generating new after-hand partitions and
      construct fast exact-cover residual partitions from ``before_partition``
      so all features remain finite and legal.
    """

    time_budget_sec: float | None = None
    soft_budget_ratio: float = 0.65
    hard_budget_ratio: float = 0.90
    action_limit: int = 200
    prefilter_beam_width: int = 32
    max_sf_essential: int = 6
    max_bomb_essential: int = 8
    max_control_essential: int = 10
    max_per_structural_bucket: int = 2
    normal_beam_width: int = 64
    normal_beam_width_python: int = 48
    small_batch_beam_width: int = 96
    small_batch_after_hand_limit: int = 32
    large_batch_beam_width_python: int = 32
    large_batch_after_hand_threshold: int = 96
    degraded_beam_width: int = 20
    degraded_max_partitions: int = 4
    exhaustive_threshold_native: int = 16
    exhaustive_threshold_native_double_wild: int = 13
    exhaustive_threshold_python: int = 12
    exhaustive_threshold_python_wild: int = 10
    chunk_size: int = 24
    enable_native_accelerators: bool = True
    intent_preserving_prefilter: bool = True

    def __post_init__(self) -> None:
        if self.time_budget_sec is not None:
            if (
                isinstance(self.time_budget_sec, bool)
                or not isinstance(self.time_budget_sec, (int, float))
                or not math.isfinite(float(self.time_budget_sec))
                or float(self.time_budget_sec) <= 0.0
            ):
                raise ValueError("time_budget_sec must be a positive finite number or None")
        if not (0.0 < float(self.soft_budget_ratio) < float(self.hard_budget_ratio) <= 1.0):
            raise ValueError("must satisfy 0 < soft_budget_ratio < hard_budget_ratio <= 1.0")
        for field_name in (
            "action_limit",
            "max_sf_essential",
            "max_bomb_essential",
            "max_control_essential",
            "exhaustive_threshold_native",
            "exhaustive_threshold_native_double_wild",
            "exhaustive_threshold_python",
            "exhaustive_threshold_python_wild",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")
        for field_name in (
            "prefilter_beam_width",
            "max_per_structural_bucket",
            "normal_beam_width",
            "normal_beam_width_python",
            "small_batch_beam_width",
            "small_batch_after_hand_limit",
            "large_batch_beam_width_python",
            "large_batch_after_hand_threshold",
            "degraded_beam_width",
            "degraded_max_partitions",
            "chunk_size",
        ):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer")

    def effective_beam_width(
        self,
        *,
        native_available: bool,
        total_after_hands: int = 0,
    ) -> int:
        if total_after_hands > 0 and total_after_hands <= self.small_batch_after_hand_limit:
            return self.small_batch_beam_width
        if native_available:
            return self.normal_beam_width
        if total_after_hands >= self.large_batch_after_hand_threshold:
            return self.large_batch_beam_width_python
        return self.normal_beam_width_python

    def effective_exhaustive_threshold(self, *, native_available: bool, wild_count: int) -> int:
        if native_available:
            if wild_count >= 2:
                return self.exhaustive_threshold_native_double_wild
            return self.exhaustive_threshold_native
        if wild_count >= 1:
            return self.exhaustive_threshold_python_wild
        return self.exhaustive_threshold_python

    @classmethod
    def realtime(cls, time_budget_sec: float = 1.5, **overrides) -> "RetrievalBudget":
        return cls(time_budget_sec=float(time_budget_sec), **overrides)

    @classmethod
    def rollout_fast(cls, time_budget_sec: float = 1.0, **overrides) -> "RetrievalBudget":
        """Faster preset for high-throughput RL rollout (>97% Top-10 overlap with realtime)."""
        defaults = dict(
            time_budget_sec=float(time_budget_sec),
            action_limit=120,
            prefilter_beam_width=24,
            normal_beam_width=32,
            normal_beam_width_python=28,
            small_batch_beam_width=48,
            small_batch_after_hand_limit=24,
            degraded_beam_width=16,
            degraded_max_partitions=3,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def from_env(cls) -> "RetrievalBudget | None":
        time_budget = _env_float("DANKS_RETRIEVAL_TIME_BUDGET_SEC", None)
        explicit_intent = _env_bool("DANKS_INTENT_PREFILTER", False)
        if time_budget is None and not explicit_intent:
            return None
        return cls(
            time_budget_sec=time_budget,
            action_limit=_env_int("DANKS_APPROX_ACTION_LIMIT", 160, minimum=0),
            normal_beam_width=_env_int("DANKS_BUDGET_BEAM_WIDTH", 48, minimum=1),
            degraded_beam_width=_env_int("DANKS_BUDGET_DEGRADED_BEAM_WIDTH", 16, minimum=1),
            chunk_size=_env_int("DANKS_BUDGET_CHUNK_SIZE", 24, minimum=1),
            intent_preserving_prefilter=_env_bool("DANKS_INTENT_PREFILTER", True),
        )
