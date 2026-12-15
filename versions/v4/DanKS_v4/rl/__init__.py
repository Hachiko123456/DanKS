"""DanKS v4 variable-length CSR RL infrastructure, GAE buffer, mode scheduler, and watchdog."""
from __future__ import annotations

from DanKS_v4.rl.csr_buffer import (
    CSRMinibatch,
    CSRRolloutBuffer,
    EpisodeModeScheduler,
    PARTNER_MODE_SELFPLAY,
    PARTNER_MODE_WILD,
)
from DanKS_v4.rl.csr_ops import (
    offsets_to_seg_ids,
    segment_argmax,
    segment_entropy_and_norm_entropy,
    segment_gather_chosen,
    segment_log_softmax,
    segment_max,
    segment_mean,
    segment_sample,
    segment_softmax,
    segment_sum,
    validate_offsets,
)
from DanKS_v4.rl.watchdog import (
    AtomicCheckpointManager,
    TrainingWatchdog,
    WatchdogAction,
    WatchdogConfig,
    WatchdogDecision,
    capture_rng_state,
    compute_action_change_rate,
    restore_rng_state,
)

__all__ = [
    "AtomicCheckpointManager",
    "CSRMinibatch",
    "CSRRolloutBuffer",
    "EpisodeModeScheduler",
    "PARTNER_MODE_SELFPLAY",
    "PARTNER_MODE_WILD",
    "TrainingWatchdog",
    "WatchdogAction",
    "WatchdogConfig",
    "WatchdogDecision",
    "capture_rng_state",
    "compute_action_change_rate",
    "offsets_to_seg_ids",
    "restore_rng_state",
    "segment_argmax",
    "segment_entropy_and_norm_entropy",
    "segment_gather_chosen",
    "segment_log_softmax",
    "segment_max",
    "segment_mean",
    "segment_sample",
    "segment_softmax",
    "segment_sum",
    "validate_offsets",
]
