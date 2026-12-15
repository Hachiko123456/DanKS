"""Variable-length CSR rollout buffer, per-seat gamma=1.0 GAE, action-budget minibatch packer,
and 67%/33% wild-partner vs self-play episode mode scheduler for DanKS v5.0 (Schema v3).

Defaults match ``danks_v5_schema_v3``:
  - ``STATE_DIM = 606``
  - ``ACTION_DIM = 144``
  - ``HISTORY_LEN = 128``, ``HISTORY_DIM = 42``
  - ``FULL_STATE_DIM = 698``
  - ``BELIEF_SEATS = 3``, ``BELIEF_CATS = 16``, ``BELIEF_BOMB_DIM = 15``
  - ``NUM_OPPONENT_BUCKETS = 5`` (``0..4`` incl. ``OPP_BUCKET_V46_CHAMP = 4``)

Feature dimensions can still be inferred dynamically when left as ``None``, while belief
shapes and opponent bucket bounds default cleanly to Schema v3.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch
from torch import Tensor

from DanKS_v5.core.schema import (
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    NUM_OPPONENT_BUCKETS,
    PARTNER_BELIEF_GT_DIM,
    PARTNER_STATE_DIM,
    PARTNER_SYNERGY_DIM,
    STATE_DIM,
)

PARTNER_MODE_WILD = 0
PARTNER_MODE_SELFPLAY = 1
DEFAULT_GPU_RESIDENT_MIN_FREE_GB = 10.0


def _resolve_cuda_device(device: torch.device | str) -> torch.device:
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return dev
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return torch.device("cuda", int(idx))


def get_cuda_free_memory_gb(device: torch.device | str) -> float:
    """Return currently free CUDA memory in GiB for ``device``, or ``0.0`` if unavailable.

    Exposed as a top-level hook so unit tests can simulate low-VRAM GPUs cleanly.
    """
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    free_bytes, _total_bytes = torch.cuda.mem_get_info(dev_idx)
    return float(free_bytes) / float(1024**3)


def _copy_c_array(arr: Any, dtype: Any) -> np.ndarray:
    """Return an owned, C-contiguous copy so reused caller/shared-memory buffers cannot alias."""
    return np.array(arr, dtype=dtype, copy=True, order="C")


@dataclass
class CSRMinibatch:
    """Contiguous variable-length CSR minibatch ready for GPU/CPU PPO update."""

    flat_actions: Tensor                  # [sum_N, D_a] float32 (144 in Schema v3)
    offsets: Tensor                       # [B + 1] int64
    lengths: Tensor                       # [B] int64
    state_feats: Tensor                   # [B, D_s] float32 (606 in Schema v3)
    history: Tensor                       # [B, H_len, H_dim] float32 (128x42 in Schema v3)
    full_state: Tensor                    # [B, D_full] float32 (698 in Schema v3)
    partner_mode: Tensor                  # [B] int64
    episode_id: Tensor                    # [B] int64
    seat_id: Tensor                       # [B] int64
    chosen_local_idx: Tensor              # [B] int64
    old_logp: Tensor                      # [B] float32
    old_value: Tensor                     # [B] float32
    reward: Tensor                        # [B] float32
    done: Tensor                          # [B] bool
    belief_dist: Tensor                   # [B, 3, 16] float32
    belief_mask: Tensor                   # [B, 16] float32
    belief_bombs: Tensor                  # [B, 15] float32
    decision_mask: Tensor                 # [B] bool
    step_indices: Tensor                  # [B] int64 (indices into finalized buffer)
    advantages: Tensor | None = None      # [B] float32
    raw_advantages: Tensor | None = None  # [B] float32
    returns: Tensor | None = None         # [B] float32
    opponent_bucket: Tensor | None = None # [B] int64 (0..NUM_OPPONENT_BUCKETS-1, default 0..4)
    ref_log_probs: Tensor | None = None   # [sum_N] float32
    partner_state: Tensor | None = None   # optional [B, 132] float32 (Dual Shared-Hand)
    partner_belief_gt: Tensor | None = None  # optional [B, 21] float32
    action_synergy: Tensor | None = None  # optional [sum_N, 16] float32

    @property
    def num_steps(self) -> int:
        return int(self.lengths.shape[0])

    @property
    def num_action_tokens(self) -> int:
        return int(self.flat_actions.shape[0])

    @property
    def num_decision_steps(self) -> int:
        cached = getattr(self, "_cached_num_decision_steps", None)
        if cached is not None:
            return int(cached)
        return int(self.decision_mask.sum().item())

    @property
    def num_wild_steps(self) -> int:
        cached = getattr(self, "_cached_num_wild_steps", None)
        if cached is not None:
            return int(cached)
        return int((self.partner_mode == PARTNER_MODE_WILD).sum().item())

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def keys(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self))

    def as_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class CSRRolloutBuffer:
    """Zero-padding variable-length CSR rollout buffer with per-seat gamma=1.0 GAE."""

    def __init__(
        self,
        *,
        state_dim: int | None = None,
        action_dim: int | None = None,
        full_state_dim: int | None = None,
        history_len: int | None = None,
        history_dim: int | None = None,
        belief_seats: int = BELIEF_SEATS,
        belief_cats: int = BELIEF_CATS,
        belief_bombs_dim: int = BELIEF_BOMB_DIM,
        num_opponent_buckets: int = NUM_OPPONENT_BUCKETS,
    ) -> None:
        if int(num_opponent_buckets) < 1:
            raise ValueError(
                f"num_opponent_buckets must be >= 1, got {num_opponent_buckets!r}"
            )
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.full_state_dim = full_state_dim
        self.history_len = history_len
        self.history_dim = history_dim
        self.belief_seats = int(belief_seats)
        self.belief_cats = int(belief_cats)
        self.belief_bombs_dim = int(belief_bombs_dim)
        self.num_opponent_buckets = int(num_opponent_buckets)

        self._init_storage()

    @classmethod
    def for_schema_v3(cls) -> CSRRolloutBuffer:
        """Instantiate a buffer explicitly locked to exact DanKS v5 Schema v3 dimensions."""
        return cls(
            state_dim=STATE_DIM,
            action_dim=ACTION_DIM,
            full_state_dim=FULL_STATE_DIM,
            history_len=HISTORY_LEN,
            history_dim=HISTORY_DIM,
            belief_seats=BELIEF_SEATS,
            belief_cats=BELIEF_CATS,
            belief_bombs_dim=BELIEF_BOMB_DIM,
            num_opponent_buckets=NUM_OPPONENT_BUCKETS,
        )

    def _init_storage(self) -> None:
        self._chunk_flat_actions: list[np.ndarray] = []
        self._chunk_lengths: list[np.ndarray] = []
        self._chunk_state_feats: list[np.ndarray] = []
        self._chunk_history: list[np.ndarray] = []
        self._chunk_full_state: list[np.ndarray] = []
        self._chunk_partner_mode: list[np.ndarray] = []
        self._chunk_episode_id: list[np.ndarray] = []
        self._chunk_seat_id: list[np.ndarray] = []
        self._chunk_chosen_local_idx: list[np.ndarray] = []
        self._chunk_old_logp: list[np.ndarray] = []
        self._chunk_old_value: list[np.ndarray] = []
        self._chunk_reward: list[np.ndarray] = []
        self._chunk_done: list[np.ndarray] = []
        self._chunk_belief_dist: list[np.ndarray] = []
        self._chunk_belief_mask: list[np.ndarray] = []
        self._chunk_belief_bombs: list[np.ndarray] = []
        self._chunk_next_value: list[np.ndarray] = []
        self._chunk_opponent_bucket: list[np.ndarray] = []
        self._chunk_partner_state: list[np.ndarray] = []
        self._chunk_partner_belief_gt: list[np.ndarray] = []
        self._chunk_action_synergy: list[np.ndarray] = []

        self._pending_actions: list[np.ndarray] = []
        self._pending_lengths: list[int] = []
        self._pending_state_feats: list[np.ndarray] = []
        self._pending_history: list[np.ndarray] = []
        self._pending_full_state: list[np.ndarray] = []
        self._pending_partner_mode: list[int] = []
        self._pending_episode_id: list[int] = []
        self._pending_seat_id: list[int] = []
        self._pending_chosen_local_idx: list[int] = []
        self._pending_old_logp: list[float] = []
        self._pending_old_value: list[float] = []
        self._pending_reward: list[float] = []
        self._pending_done: list[bool] = []
        self._pending_belief_dist: list[np.ndarray] = []
        self._pending_belief_mask: list[np.ndarray] = []
        self._pending_belief_bombs: list[np.ndarray] = []
        self._pending_next_value: list[float] = []
        self._pending_opponent_bucket: list[int] = []

        self._num_steps: int = 0
        self._num_action_tokens: int = 0
        self._finalized: bool = False
        self._gae_computed: bool = False

        self.flat_actions: np.ndarray | None = None
        self.offsets: np.ndarray | None = None
        self.lengths: np.ndarray | None = None
        self.state_feats: np.ndarray | None = None
        self.history: np.ndarray | None = None
        self.full_state: np.ndarray | None = None
        self.partner_mode: np.ndarray | None = None
        self.opponent_bucket: np.ndarray | None = None
        self.episode_id: np.ndarray | None = None
        self.seat_id: np.ndarray | None = None
        self.chosen_local_idx: np.ndarray | None = None
        self.old_logp: np.ndarray | None = None
        self.old_value: np.ndarray | None = None
        self.reward: np.ndarray | None = None
        self.done: np.ndarray | None = None
        self.belief_dist: np.ndarray | None = None
        self.belief_mask: np.ndarray | None = None
        self.belief_bombs: np.ndarray | None = None
        self.next_value: np.ndarray | None = None
        self.decision_mask: np.ndarray | None = None
        self.advantages: np.ndarray | None = None
        self.raw_advantages: np.ndarray | None = None
        self.returns: np.ndarray | None = None
        self.partner_state: np.ndarray | None = None
        self.partner_belief_gt: np.ndarray | None = None
        self.action_synergy: np.ndarray | None = None

        self._gpu_resident_device: torch.device | None = None
        self._gpu_tensors: dict[str, Tensor | None] | None = None
        self._gpu_has_gae: bool = False

    def clear(self) -> None:
        """Reset all accumulated transitions and finalized arrays."""
        self.release_gpu_resident()
        self._init_storage()

    def __len__(self) -> int:
        return self._num_steps

    @property
    def total_action_tokens(self) -> int:
        return self._num_action_tokens

    @property
    def is_finalized(self) -> bool:
        return self._finalized

    @property
    def is_gpu_resident(self) -> bool:
        return self._gpu_tensors is not None and self._gpu_resident_device is not None

    @property
    def gpu_resident_device(self) -> torch.device | None:
        return self._gpu_resident_device

    def release_gpu_resident(self) -> None:
        """Release any GPU-resident mirror tensors held by this buffer."""
        self._gpu_tensors = None
        self._gpu_resident_device = None
        self._gpu_has_gae = False

    def get_gpu_tensors(self) -> dict[str, Tensor | None] | None:
        """Return the active GPU-resident tensor dictionary, or ``None`` if CPU-backed."""
        return self._gpu_tensors

    def to_gpu_resident(
        self,
        device: str | torch.device,
        *,
        min_free_gb: float = DEFAULT_GPU_RESIDENT_MIN_FREE_GB,
        force: bool = False,
    ) -> bool:
        """Upload finalized buffer arrays ONCE to CUDA VRAM for zero-copy GPU minibatch slicing."""
        if not self._finalized:
            self.finalize()

        target_dev = _resolve_cuda_device(device)
        if target_dev.type != "cuda" or not torch.cuda.is_available() or self._num_steps == 0:
            self.release_gpu_resident()
            return False

        if (
            self._gpu_tensors is not None
            and self._gpu_resident_device == target_dev
            and self._gpu_has_gae == self._gae_computed
        ):
            return True

        if not force:
            free_gb = get_cuda_free_memory_gb(target_dev)
            if free_gb < float(min_free_gb):
                self.release_gpu_resident()
                return False

        assert self.flat_actions is not None
        assert self.offsets is not None
        assert self.lengths is not None
        assert self.state_feats is not None
        assert self.history is not None
        assert self.full_state is not None
        assert self.partner_mode is not None
        assert self.opponent_bucket is not None
        assert self.episode_id is not None
        assert self.seat_id is not None
        assert self.chosen_local_idx is not None
        assert self.old_logp is not None
        assert self.old_value is not None
        assert self.reward is not None
        assert self.done is not None
        assert self.belief_dist is not None
        assert self.belief_mask is not None
        assert self.belief_bombs is not None
        assert self.decision_mask is not None

        def _up(arr: np.ndarray) -> Tensor:
            return torch.from_numpy(np.ascontiguousarray(arr)).to(device=target_dev)

        try:
            gpu_map: dict[str, Tensor | None] = {
                "flat_actions": _up(self.flat_actions),
                "offsets": _up(self.offsets),
                "lengths": _up(self.lengths),
                "state_feats": _up(self.state_feats),
                "history": _up(self.history),
                "full_state": _up(self.full_state),
                "partner_mode": _up(self.partner_mode),
                "opponent_bucket": _up(self.opponent_bucket),
                "episode_id": _up(self.episode_id),
                "seat_id": _up(self.seat_id),
                "chosen_local_idx": _up(self.chosen_local_idx),
                "old_logp": _up(self.old_logp),
                "old_value": _up(self.old_value),
                "reward": _up(self.reward),
                "done": _up(self.done),
                "belief_dist": _up(self.belief_dist),
                "belief_mask": _up(self.belief_mask),
                "belief_bombs": _up(self.belief_bombs),
                "decision_mask": _up(self.decision_mask),
                "advantages": (
                    _up(self.advantages)
                    if self._gae_computed and self.advantages is not None
                    else None
                ),
                "raw_advantages": (
                    _up(self.raw_advantages)
                    if self._gae_computed and self.raw_advantages is not None
                    else None
                ),
                "returns": (
                    _up(self.returns)
                    if self._gae_computed and self.returns is not None
                    else None
                ),
                "partner_state": (
                    _up(self.partner_state) if self.partner_state is not None else None
                ),
                "partner_belief_gt": (
                    _up(self.partner_belief_gt) if self.partner_belief_gt is not None else None
                ),
                "action_synergy": (
                    _up(self.action_synergy) if self.action_synergy is not None else None
                ),
            }
        except torch.cuda.OutOfMemoryError:
            self.release_gpu_resident()
            return False

        self._gpu_tensors = gpu_map
        self._gpu_resident_device = target_dev
        self._gpu_has_gae = bool(self._gae_computed)
        return True

    def _validate_and_bind_dims(
        self,
        *,
        action_dim: int,
        state_dim: int,
        full_state_dim: int,
        history_len: int,
        history_dim: int,
    ) -> None:
        if self.action_dim is None:
            self.action_dim = action_dim
        elif self.action_dim != action_dim:
            raise ValueError(f"Expected action_dim={self.action_dim}, got {action_dim}")

        if self.state_dim is None:
            self.state_dim = state_dim
        elif self.state_dim != state_dim:
            raise ValueError(f"Expected state_dim={self.state_dim}, got {state_dim}")

        if self.full_state_dim is None:
            self.full_state_dim = full_state_dim
        elif self.full_state_dim != full_state_dim:
            raise ValueError(
                f"Expected full_state_dim={self.full_state_dim}, got {full_state_dim}"
            )

        if self.history_len is None:
            self.history_len = history_len
        elif self.history_len != history_len:
            raise ValueError(
                f"Expected history_len={self.history_len}, got {history_len}"
            )

        if self.history_dim is None:
            self.history_dim = history_dim
        elif self.history_dim != history_dim:
            raise ValueError(
                f"Expected history_dim={self.history_dim}, got {history_dim}"
            )

    def _flush_pending(self) -> None:
        if not self._pending_lengths:
            return
        self._chunk_flat_actions.append(np.concatenate(self._pending_actions, axis=0))
        self._chunk_lengths.append(np.asarray(self._pending_lengths, dtype=np.int64))
        self._chunk_state_feats.append(np.stack(self._pending_state_feats, axis=0))
        self._chunk_history.append(np.stack(self._pending_history, axis=0))
        self._chunk_full_state.append(np.stack(self._pending_full_state, axis=0))
        self._chunk_partner_mode.append(
            np.asarray(self._pending_partner_mode, dtype=np.int64)
        )
        self._chunk_episode_id.append(
            np.asarray(self._pending_episode_id, dtype=np.int64)
        )
        self._chunk_seat_id.append(np.asarray(self._pending_seat_id, dtype=np.int64))
        self._chunk_chosen_local_idx.append(
            np.asarray(self._pending_chosen_local_idx, dtype=np.int64)
        )
        self._chunk_old_logp.append(
            np.asarray(self._pending_old_logp, dtype=np.float32)
        )
        self._chunk_old_value.append(
            np.asarray(self._pending_old_value, dtype=np.float32)
        )
        self._chunk_reward.append(np.asarray(self._pending_reward, dtype=np.float32))
        self._chunk_done.append(np.asarray(self._pending_done, dtype=np.bool_))
        self._chunk_belief_dist.append(np.stack(self._pending_belief_dist, axis=0))
        self._chunk_belief_mask.append(np.stack(self._pending_belief_mask, axis=0))
        self._chunk_belief_bombs.append(np.stack(self._pending_belief_bombs, axis=0))
        self._chunk_next_value.append(
            np.asarray(self._pending_next_value, dtype=np.float32)
        )
        self._chunk_opponent_bucket.append(
            np.asarray(self._pending_opponent_bucket, dtype=np.int64)
        )

        self._pending_actions.clear()
        self._pending_lengths.clear()
        self._pending_state_feats.clear()
        self._pending_history.clear()
        self._pending_full_state.clear()
        self._pending_partner_mode.clear()
        self._pending_episode_id.clear()
        self._pending_seat_id.clear()
        self._pending_chosen_local_idx.clear()
        self._pending_old_logp.clear()
        self._pending_old_value.clear()
        self._pending_reward.clear()
        self._pending_done.clear()
        self._pending_belief_dist.clear()
        self._pending_belief_mask.clear()
        self._pending_belief_bombs.clear()
        self._pending_next_value.clear()
        self._pending_opponent_bucket.clear()

    def add(
        self,
        *,
        action_feats: np.ndarray,
        state_feats: np.ndarray,
        history: np.ndarray,
        full_state: np.ndarray,
        partner_mode: int,
        episode_id: int,
        seat_id: int,
        chosen_local_idx: int,
        old_logp: float,
        old_value: float,
        reward: float,
        done: bool,
        belief_dist: np.ndarray | None = None,
        belief_mask: np.ndarray | None = None,
        belief_bombs: np.ndarray | None = None,
        next_value: float = 0.0,
        opponent_bucket: int = 0,
    ) -> None:
        """Append a single variable-length transition without any max_N padding."""
        act = _copy_c_array(action_feats, np.float32)
        st = _copy_c_array(state_feats, np.float32)
        hist = _copy_c_array(history, np.float32)
        fst = _copy_c_array(full_state, np.float32)

        if act.ndim != 2 or act.shape[0] < 1:
            raise ValueError(
                f"action_feats must have shape [N_t >= 1, D_a], got {act.shape}"
            )
        if st.ndim != 1:
            raise ValueError(f"state_feats must be 1-D [D_s], got {st.shape}")
        if hist.ndim != 2:
            raise ValueError(f"history must be 2-D [H_len, H_dim], got {hist.shape}")
        if fst.ndim != 1:
            raise ValueError(f"full_state must be 1-D [D_full], got {fst.shape}")

        n_actions = int(act.shape[0])
        chosen = int(chosen_local_idx)
        if chosen < 0 or chosen >= n_actions:
            raise IndexError(
                f"chosen_local_idx ({chosen}) out of range for N_t={n_actions}"
            )

        self._validate_and_bind_dims(
            action_dim=int(act.shape[1]),
            state_dim=int(st.shape[0]),
            full_state_dim=int(fst.shape[0]),
            history_len=int(hist.shape[0]),
            history_dim=int(hist.shape[1]),
        )

        b_dist = (
            np.zeros((self.belief_seats, self.belief_cats), dtype=np.float32)
            if belief_dist is None
            else _copy_c_array(belief_dist, np.float32)
        )
        b_mask = (
            np.zeros((self.belief_cats,), dtype=np.float32)
            if belief_mask is None
            else _copy_c_array(belief_mask, np.float32)
        )
        b_bombs = (
            np.zeros((self.belief_bombs_dim,), dtype=np.float32)
            if belief_bombs is None
            else _copy_c_array(belief_bombs, np.float32)
        )
        if b_dist.shape != (self.belief_seats, self.belief_cats):
            raise ValueError(
                f"belief_dist must have shape {(self.belief_seats, self.belief_cats)}, got {b_dist.shape}"
            )
        if b_mask.shape != (self.belief_cats,):
            raise ValueError(
                f"belief_mask must have shape {(self.belief_cats,)}, got {b_mask.shape}"
            )
        if b_bombs.shape != (self.belief_bombs_dim,):
            raise ValueError(
                f"belief_bombs must have shape {(self.belief_bombs_dim,)}, got {b_bombs.shape}"
            )

        opp_b = int(opponent_bucket)
        max_b = self.num_opponent_buckets - 1
        if not (0 <= opp_b <= max_b):
            raise ValueError(
                f"opponent_bucket must be in [0, {max_b}], got {opponent_bucket!r}"
            )

        self._pending_actions.append(act)
        self._pending_lengths.append(n_actions)
        self._pending_state_feats.append(st)
        self._pending_history.append(hist)
        self._pending_full_state.append(fst)
        self._pending_partner_mode.append(int(partner_mode))
        self._pending_episode_id.append(int(episode_id))
        self._pending_seat_id.append(int(seat_id))
        self._pending_chosen_local_idx.append(chosen)
        self._pending_old_logp.append(float(old_logp))
        self._pending_old_value.append(float(old_value))
        self._pending_reward.append(float(reward))
        self._pending_done.append(bool(done))
        self._pending_belief_dist.append(b_dist)
        self._pending_belief_mask.append(b_mask)
        self._pending_belief_bombs.append(b_bombs)
        self._pending_next_value.append(float(next_value))
        self._pending_opponent_bucket.append(opp_b)

        self._num_steps += 1
        self._num_action_tokens += n_actions
        self._finalized = False
        self._gae_computed = False
        self.release_gpu_resident()

    def add_batch(
        self,
        *,
        flat_actions: np.ndarray,
        offsets: np.ndarray | None = None,
        lengths: np.ndarray | None = None,
        state_feats: np.ndarray,
        history: np.ndarray,
        full_state: np.ndarray,
        partner_mode: np.ndarray,
        episode_id: np.ndarray,
        seat_id: np.ndarray,
        chosen_local_idx: np.ndarray,
        old_logp: np.ndarray,
        old_value: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        belief_dist: np.ndarray | None = None,
        belief_mask: np.ndarray | None = None,
        belief_bombs: np.ndarray | None = None,
        next_value: np.ndarray | None = None,
        opponent_bucket: np.ndarray | None = None,
        partner_state: np.ndarray | None = None,
        partner_belief_gt: np.ndarray | None = None,
        action_synergy: np.ndarray | None = None,
    ) -> None:
        """Append a pre-packed CSR chunk of B transitions."""
        if (offsets is None) == (lengths is None):
            raise ValueError("Provide exactly one of offsets or lengths")

        act = _copy_c_array(flat_actions, np.float32)
        st = _copy_c_array(state_feats, np.float32)
        hist = _copy_c_array(history, np.float32)
        fst = _copy_c_array(full_state, np.float32)

        if offsets is not None:
            off = np.asarray(offsets, dtype=np.int64)
            if off.ndim != 1 or off.size < 1 or int(off[0]) != 0:
                raise ValueError(f"Invalid CSR offsets: shape={off.shape}")
            lens = _copy_c_array(np.diff(off), np.int64)
        else:
            lens = _copy_c_array(lengths, np.int64)
            if lens.ndim != 1:
                raise ValueError(f"lengths must be 1-D, got {lens.shape}")

        batch_size = int(lens.shape[0])
        if batch_size == 0:
            return
        if bool((lens < 1).any()):
            raise ValueError("All transitions in add_batch must have N_t >= 1")
        total_tok = int(lens.sum())
        if act.ndim != 2 or int(act.shape[0]) != total_tok:
            raise ValueError(
                f"flat_actions shape {act.shape} disagrees with sum(lengths)={total_tok}"
            )
        if st.ndim != 2 or int(st.shape[0]) != batch_size:
            raise ValueError(f"state_feats shape {st.shape} disagrees with B={batch_size}")
        if hist.ndim != 3 or int(hist.shape[0]) != batch_size:
            raise ValueError(f"history shape {hist.shape} disagrees with B={batch_size}")
        if fst.ndim != 2 or int(fst.shape[0]) != batch_size:
            raise ValueError(f"full_state shape {fst.shape} disagrees with B={batch_size}")

        chosen = _copy_c_array(chosen_local_idx, np.int64)
        if chosen.shape != (batch_size,):
            raise ValueError(f"chosen_local_idx shape {chosen.shape} != ({batch_size},)")
        if bool(((chosen < 0) | (chosen >= lens)).any()):
            raise IndexError("chosen_local_idx out of bounds for batch lengths")

        self._validate_and_bind_dims(
            action_dim=int(act.shape[1]),
            state_dim=int(st.shape[1]),
            full_state_dim=int(fst.shape[1]),
            history_len=int(hist.shape[1]),
            history_dim=int(hist.shape[2]),
        )

        def _vec(arr: Any, dtype: Any, name: str) -> np.ndarray:
            out = _copy_c_array(arr, dtype)
            if out.shape != (batch_size,):
                raise ValueError(f"{name} shape {out.shape} != ({batch_size},)")
            return out

        pm = _vec(partner_mode, np.int64, "partner_mode")
        ep = _vec(episode_id, np.int64, "episode_id")
        st_id = _vec(seat_id, np.int64, "seat_id")
        lp = _vec(old_logp, np.float32, "old_logp")
        val = _vec(old_value, np.float32, "old_value")
        rew = _vec(reward, np.float32, "reward")
        dn = _vec(done, np.bool_, "done")
        nv = (
            np.zeros((batch_size,), dtype=np.float32)
            if next_value is None
            else _vec(next_value, np.float32, "next_value")
        )
        opp_b = (
            np.zeros((batch_size,), dtype=np.int64)
            if opponent_bucket is None
            else _vec(opponent_bucket, np.int64, "opponent_bucket")
        )
        max_b = self.num_opponent_buckets - 1
        if bool(((opp_b < 0) | (opp_b > max_b)).any()):
            raise ValueError(
                f"opponent_bucket values must be in [0, {max_b}], got min={int(opp_b.min())}, max={int(opp_b.max())}"
            )

        b_dist = (
            np.zeros((batch_size, self.belief_seats, self.belief_cats), dtype=np.float32)
            if belief_dist is None
            else _copy_c_array(belief_dist, np.float32)
        )
        b_mask = (
            np.zeros((batch_size, self.belief_cats), dtype=np.float32)
            if belief_mask is None
            else _copy_c_array(belief_mask, np.float32)
        )
        b_bombs = (
            np.zeros((batch_size, self.belief_bombs_dim), dtype=np.float32)
            if belief_bombs is None
            else _copy_c_array(belief_bombs, np.float32)
        )
        if b_dist.shape != (batch_size, self.belief_seats, self.belief_cats):
            raise ValueError(
                f"belief_dist shape {b_dist.shape} != {(batch_size, self.belief_seats, self.belief_cats)}"
            )
        if b_mask.shape != (batch_size, self.belief_cats):
            raise ValueError(
                f"belief_mask shape {b_mask.shape} != {(batch_size, self.belief_cats)}"
            )
        if b_bombs.shape != (batch_size, self.belief_bombs_dim):
            raise ValueError(
                f"belief_bombs shape {b_bombs.shape} != {(batch_size, self.belief_bombs_dim)}"
            )

        self._flush_pending()
        self._chunk_flat_actions.append(act)
        self._chunk_lengths.append(lens)
        self._chunk_state_feats.append(st)
        self._chunk_history.append(hist)
        self._chunk_full_state.append(fst)
        self._chunk_partner_mode.append(pm)
        self._chunk_episode_id.append(ep)
        self._chunk_seat_id.append(st_id)
        self._chunk_chosen_local_idx.append(chosen)
        self._chunk_old_logp.append(lp)
        self._chunk_old_value.append(val)
        self._chunk_reward.append(rew)
        self._chunk_done.append(dn)
        self._chunk_belief_dist.append(b_dist)
        self._chunk_belief_mask.append(b_mask)
        self._chunk_belief_bombs.append(b_bombs)
        self._chunk_next_value.append(nv)
        self._chunk_opponent_bucket.append(opp_b)

        if partner_state is not None:
            ps_arr = _copy_c_array(partner_state, np.float32)
            if ps_arr.shape != (batch_size, PARTNER_STATE_DIM):
                raise ValueError(
                    f"partner_state shape {ps_arr.shape} != {(batch_size, PARTNER_STATE_DIM)}"
                )
            pb_arr = (
                np.zeros((batch_size, PARTNER_BELIEF_GT_DIM), dtype=np.float32)
                if partner_belief_gt is None
                else _copy_c_array(partner_belief_gt, np.float32)
            )
            if pb_arr.shape != (batch_size, PARTNER_BELIEF_GT_DIM):
                raise ValueError(
                    f"partner_belief_gt shape {pb_arr.shape} != {(batch_size, PARTNER_BELIEF_GT_DIM)}"
                )
            syn_arr = (
                np.zeros((total_tok, PARTNER_SYNERGY_DIM), dtype=np.float32)
                if action_synergy is None
                else _copy_c_array(action_synergy, np.float32)
            )
            if syn_arr.shape != (total_tok, PARTNER_SYNERGY_DIM):
                raise ValueError(
                    f"action_synergy shape {syn_arr.shape} != {(total_tok, PARTNER_SYNERGY_DIM)}"
                )
            if not self._chunk_partner_state and self._num_steps > 0:
                self._chunk_partner_state.append(
                    np.zeros((self._num_steps, PARTNER_STATE_DIM), dtype=np.float32)
                )
                self._chunk_partner_belief_gt.append(
                    np.zeros((self._num_steps, PARTNER_BELIEF_GT_DIM), dtype=np.float32)
                )
                self._chunk_action_synergy.append(
                    np.zeros((self._num_action_tokens, PARTNER_SYNERGY_DIM), dtype=np.float32)
                )
            self._chunk_partner_state.append(ps_arr)
            self._chunk_partner_belief_gt.append(pb_arr)
            self._chunk_action_synergy.append(syn_arr)
        elif self._chunk_partner_state:
            self._chunk_partner_state.append(
                np.zeros((batch_size, PARTNER_STATE_DIM), dtype=np.float32)
            )
            self._chunk_partner_belief_gt.append(
                np.zeros((batch_size, PARTNER_BELIEF_GT_DIM), dtype=np.float32)
            )
            self._chunk_action_synergy.append(
                np.zeros((total_tok, PARTNER_SYNERGY_DIM), dtype=np.float32)
            )

        self._num_steps += batch_size
        self._num_action_tokens += total_tok
        self._finalized = False
        self._gae_computed = False
        self.release_gpu_resident()

    def finalize(self) -> CSRRolloutBuffer:
        """Concatenate accumulated chunks into contiguous CSR NumPy arrays."""
        self.release_gpu_resident()
        self._flush_pending()
        if self._num_steps == 0:
            a_dim = self.action_dim or 0
            s_dim = self.state_dim or 0
            f_dim = self.full_state_dim or 0
            h_len = self.history_len or 0
            h_dim = self.history_dim or 0
            self.flat_actions = np.empty((0, a_dim), dtype=np.float32)
            self.offsets = np.zeros((1,), dtype=np.int64)
            self.lengths = np.empty((0,), dtype=np.int64)
            self.state_feats = np.empty((0, s_dim), dtype=np.float32)
            self.history = np.empty((0, h_len, h_dim), dtype=np.float32)
            self.full_state = np.empty((0, f_dim), dtype=np.float32)
            self.partner_mode = np.empty((0,), dtype=np.int64)
            self.opponent_bucket = np.empty((0,), dtype=np.int64)
            self.episode_id = np.empty((0,), dtype=np.int64)
            self.seat_id = np.empty((0,), dtype=np.int64)
            self.chosen_local_idx = np.empty((0,), dtype=np.int64)
            self.old_logp = np.empty((0,), dtype=np.float32)
            self.old_value = np.empty((0,), dtype=np.float32)
            self.reward = np.empty((0,), dtype=np.float32)
            self.done = np.empty((0,), dtype=np.bool_)
            self.belief_dist = np.empty(
                (0, self.belief_seats, self.belief_cats), dtype=np.float32
            )
            self.belief_mask = np.empty((0, self.belief_cats), dtype=np.float32)
            self.belief_bombs = np.empty((0, self.belief_bombs_dim), dtype=np.float32)
            self.next_value = np.empty((0,), dtype=np.float32)
            self.decision_mask = np.empty((0,), dtype=np.bool_)
            self.advantages = None
            self.raw_advantages = None
            self.returns = None
            self.partner_state = None
            self.partner_belief_gt = None
            self.action_synergy = None
            self._finalized = True
            return self

        self.flat_actions = np.ascontiguousarray(
            np.concatenate(self._chunk_flat_actions, axis=0), dtype=np.float32
        )
        self.lengths = np.ascontiguousarray(
            np.concatenate(self._chunk_lengths, axis=0), dtype=np.int64
        )
        offsets = np.empty(self._num_steps + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(self.lengths, out=offsets[1:])
        self.offsets = offsets

        self.state_feats = np.ascontiguousarray(
            np.concatenate(self._chunk_state_feats, axis=0), dtype=np.float32
        )
        self.history = np.ascontiguousarray(
            np.concatenate(self._chunk_history, axis=0), dtype=np.float32
        )
        self.full_state = np.ascontiguousarray(
            np.concatenate(self._chunk_full_state, axis=0), dtype=np.float32
        )
        self.partner_mode = np.ascontiguousarray(
            np.concatenate(self._chunk_partner_mode, axis=0), dtype=np.int64
        )
        self.opponent_bucket = np.ascontiguousarray(
            np.concatenate(self._chunk_opponent_bucket, axis=0), dtype=np.int64
        )
        self.episode_id = np.ascontiguousarray(
            np.concatenate(self._chunk_episode_id, axis=0), dtype=np.int64
        )
        self.seat_id = np.ascontiguousarray(
            np.concatenate(self._chunk_seat_id, axis=0), dtype=np.int64
        )
        self.chosen_local_idx = np.ascontiguousarray(
            np.concatenate(self._chunk_chosen_local_idx, axis=0), dtype=np.int64
        )
        self.old_logp = np.ascontiguousarray(
            np.concatenate(self._chunk_old_logp, axis=0), dtype=np.float32
        )
        self.old_value = np.ascontiguousarray(
            np.concatenate(self._chunk_old_value, axis=0), dtype=np.float32
        )
        self.reward = np.ascontiguousarray(
            np.concatenate(self._chunk_reward, axis=0), dtype=np.float32
        )
        self.done = np.ascontiguousarray(
            np.concatenate(self._chunk_done, axis=0), dtype=np.bool_
        )
        self.belief_dist = np.ascontiguousarray(
            np.concatenate(self._chunk_belief_dist, axis=0), dtype=np.float32
        )
        self.belief_mask = np.ascontiguousarray(
            np.concatenate(self._chunk_belief_mask, axis=0), dtype=np.float32
        )
        self.belief_bombs = np.ascontiguousarray(
            np.concatenate(self._chunk_belief_bombs, axis=0), dtype=np.float32
        )
        self.next_value = np.ascontiguousarray(
            np.concatenate(self._chunk_next_value, axis=0), dtype=np.float32
        )
        self.decision_mask = self.lengths > 1

        self._chunk_flat_actions = [self.flat_actions]
        self._chunk_lengths = [self.lengths]
        self._chunk_state_feats = [self.state_feats]
        self._chunk_history = [self.history]
        self._chunk_full_state = [self.full_state]
        self._chunk_partner_mode = [self.partner_mode]
        self._chunk_opponent_bucket = [self.opponent_bucket]
        self._chunk_episode_id = [self.episode_id]
        self._chunk_seat_id = [self.seat_id]
        self._chunk_chosen_local_idx = [self.chosen_local_idx]
        self._chunk_old_logp = [self.old_logp]
        self._chunk_old_value = [self.old_value]
        self._chunk_reward = [self.reward]
        self._chunk_done = [self.done]
        self._chunk_belief_dist = [self.belief_dist]
        self._chunk_belief_mask = [self.belief_mask]
        self._chunk_belief_bombs = [self.belief_bombs]
        self._chunk_next_value = [self.next_value]

        if self._chunk_partner_state:
            self.partner_state = np.ascontiguousarray(
                np.concatenate(self._chunk_partner_state, axis=0), dtype=np.float32
            )
            self.partner_belief_gt = np.ascontiguousarray(
                np.concatenate(self._chunk_partner_belief_gt, axis=0), dtype=np.float32
            )
            self.action_synergy = np.ascontiguousarray(
                np.concatenate(self._chunk_action_synergy, axis=0), dtype=np.float32
            )
            self._chunk_partner_state = [self.partner_state]
            self._chunk_partner_belief_gt = [self.partner_belief_gt]
            self._chunk_action_synergy = [self.action_synergy]
        else:
            self.partner_state = None
            self.partner_belief_gt = None
            self.action_synergy = None

        self._finalized = True
        return self

    def compute_per_seat_gae(
        self,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        normalize_adv: bool = True,
        *,
        bootstrap_values: Mapping[tuple[int, int], float] | None = None,
        adv_eps: float = 1e-8,
        normalize_by_regime: bool = False,
        min_regime_bucket_size: int = 256,
        adv_group_by_episode: Mapping[int, int] | None = None,
        adv_fallback_group_by_episode: Mapping[int, int] | None = None,
    ) -> dict[str, Any]:
        """Compute per-seat, per-episode GAE with zero cross-seat bleeding."""
        if int(min_regime_bucket_size) < 1:
            raise ValueError(
                f"min_regime_bucket_size must be >= 1, got {min_regime_bucket_size!r}"
            )
        if not self._finalized:
            self.finalize()

        assert self.lengths is not None
        assert self.episode_id is not None
        assert self.seat_id is not None
        assert self.reward is not None
        assert self.done is not None
        assert self.old_value is not None
        assert self.next_value is not None
        assert self.partner_mode is not None
        assert self.opponent_bucket is not None

        num_steps = self._num_steps
        if num_steps == 0:
            self.raw_advantages = np.empty((0,), dtype=np.float32)
            self.advantages = np.empty((0,), dtype=np.float32)
            self.returns = np.empty((0,), dtype=np.float32)
            self.decision_mask = np.empty((0,), dtype=np.bool_)
            self._gae_computed = True
            return {
                "advantages": self.advantages,
                "raw_advantages": self.raw_advantages,
                "returns": self.returns,
                "decision_mask": self.decision_mask,
                "adv_mean": 0.0,
                "adv_std": 0.0,
                "num_trajectories": 0,
            }

        gamma_f = float(gamma)
        lam_f = float(gae_lambda)

        trajectories: dict[tuple[int, int], list[int]] = defaultdict(list)
        ep_arr = self.episode_id
        seat_arr = self.seat_id
        for idx in range(num_steps):
            trajectories[(int(ep_arr[idx]), int(seat_arr[idx]))].append(idx)

        raw_adv = np.empty(num_steps, dtype=np.float64)
        returns = np.empty(num_steps, dtype=np.float64)
        rewards = self.reward
        dones = self.done
        values = self.old_value
        next_vals = self.next_value

        for key, idxs in trajectories.items():
            gae = 0.0
            traj_len = len(idxs)
            for pos in range(traj_len - 1, -1, -1):
                i = idxs[pos]
                is_done = bool(dones[i])
                if pos == traj_len - 1:
                    if is_done:
                        v_next = 0.0
                        non_terminal = 0.0
                    else:
                        if bootstrap_values is not None and key in bootstrap_values:
                            v_next = float(bootstrap_values[key])
                        else:
                            v_next = float(next_vals[i])
                        non_terminal = 1.0
                    gae = 0.0
                else:
                    if is_done:
                        v_next = 0.0
                        non_terminal = 0.0
                        gae = 0.0
                    else:
                        v_next = float(values[idxs[pos + 1]])
                        non_terminal = 1.0

                v_curr = float(values[i])
                delta = float(rewards[i]) + gamma_f * v_next * non_terminal - v_curr
                gae = delta + gamma_f * lam_f * non_terminal * gae
                raw_adv[i] = gae
                returns[i] = gae + v_curr

        decision_mask = self.lengths > 1
        valid_adv = raw_adv[decision_mask]
        if valid_adv.size > 0:
            adv_mean = float(valid_adv.mean())
            adv_std = float(valid_adv.std())
        else:
            adv_mean = 0.0
            adv_std = 0.0

        if normalize_adv:
            norm_adv = np.zeros(num_steps, dtype=np.float64)
            if valid_adv.size > 0:
                eps_f = float(adv_eps)
                if normalize_by_regime:
                    dec_indices = np.flatnonzero(decision_mask)
                    if adv_group_by_episode is not None:
                        dec_ep = ep_arr[dec_indices]
                        dec_buckets = np.fromiter(
                            (int(adv_group_by_episode[int(e)]) for e in dec_ep.tolist()),
                            dtype=np.int64,
                            count=dec_ep.size,
                        )
                        if adv_fallback_group_by_episode is not None:
                            dec_fb = np.fromiter(
                                (int(adv_fallback_group_by_episode[int(e)]) for e in dec_ep.tolist()),
                                dtype=np.int64,
                                count=dec_ep.size,
                            )
                        else:
                            dec_fb = self.partner_mode[dec_indices]
                        fb_means: dict[int, float] = {}
                        for fb_val in np.unique(dec_fb):
                            fb_mask = dec_fb == fb_val
                            if int(fb_mask.sum()) >= 2:
                                fb_means[int(fb_val)] = float(raw_adv[dec_indices[fb_mask]].mean())
                            else:
                                fb_means[int(fb_val)] = adv_mean

                        de_meaned_dec = np.empty(dec_indices.size, dtype=np.float64)
                        min_b = int(min_regime_bucket_size)
                        for b_val in np.unique(dec_buckets):
                            local_mask = dec_buckets == b_val
                            b_idx = dec_indices[local_mask]
                            a_b = raw_adv[b_idx]
                            if int(b_idx.size) >= min_b:
                                mu = float(a_b.mean())
                            else:
                                fb_val = int(dec_fb[local_mask][0])
                                mu = fb_means.get(fb_val, adv_mean)
                            de_meaned_dec[local_mask] = a_b - mu
                    else:
                        n_buckets = self.num_opponent_buckets
                        dec_pm = self.partner_mode[dec_indices]
                        dec_ob = self.opponent_bucket[dec_indices]
                        dec_buckets = dec_pm * n_buckets + dec_ob

                        pm_means: dict[int, float] = {}
                        for pm_val in np.unique(dec_pm):
                            pm_mask = dec_pm == pm_val
                            if int(pm_mask.sum()) >= 2:
                                pm_means[int(pm_val)] = float(raw_adv[dec_indices[pm_mask]].mean())
                            else:
                                pm_means[int(pm_val)] = adv_mean

                        de_meaned_dec = np.empty(dec_indices.size, dtype=np.float64)
                        min_b = int(min_regime_bucket_size)
                        for b_val in np.unique(dec_buckets):
                            local_mask = dec_buckets == b_val
                            b_idx = dec_indices[local_mask]
                            a_b = raw_adv[b_idx]
                            if int(b_idx.size) >= min_b:
                                mu = float(a_b.mean())
                            else:
                                pm_val = int(b_val) // n_buckets
                                mu = pm_means.get(pm_val, adv_mean)
                            de_meaned_dec[local_mask] = a_b - mu

                    global_std = float(de_meaned_dec.std()) + eps_f
                    norm_adv[dec_indices] = de_meaned_dec / global_std
                else:
                    norm_adv[decision_mask] = (valid_adv - adv_mean) / (adv_std + eps_f)
            final_adv = norm_adv
        else:
            final_adv = raw_adv.copy()

        self.raw_advantages = raw_adv.astype(np.float32)
        self.advantages = final_adv.astype(np.float32)
        self.returns = returns.astype(np.float32)
        self.decision_mask = decision_mask
        self._gae_computed = True
        self.release_gpu_resident()

        return {
            "advantages": self.advantages,
            "raw_advantages": self.raw_advantages,
            "returns": self.returns,
            "decision_mask": self.decision_mask,
            "adv_mean": adv_mean,
            "adv_std": adv_std,
            "num_trajectories": len(trajectories),
        }

    def _slice_minibatch(
        self,
        indices: list[int],
        *,
        device: torch.device,
        ref_log_probs: Tensor | None = None,
    ) -> CSRMinibatch:
        assert self.flat_actions is not None
        assert self.offsets is not None
        assert self.lengths is not None
        assert self.state_feats is not None
        assert self.history is not None
        assert self.full_state is not None
        assert self.partner_mode is not None
        assert self.opponent_bucket is not None
        assert self.episode_id is not None
        assert self.seat_id is not None
        assert self.chosen_local_idx is not None
        assert self.old_logp is not None
        assert self.old_value is not None
        assert self.reward is not None
        assert self.done is not None
        assert self.belief_dist is not None
        assert self.belief_mask is not None
        assert self.belief_bombs is not None
        assert self.decision_mask is not None

        idx_arr = np.asarray(indices, dtype=np.int64)
        b_lengths = self.lengths[idx_arr]
        b_offsets = np.empty(idx_arr.shape[0] + 1, dtype=np.int64)
        b_offsets[0] = 0
        np.cumsum(b_lengths, out=b_offsets[1:])
        total_tok = int(b_offsets[-1])

        starts = self.offsets[idx_arr]
        step_starts_rep = np.repeat(starts, b_lengths)
        local_pos = np.arange(total_tok, dtype=np.int64) - np.repeat(
            b_offsets[:-1], b_lengths
        )
        gather_idx = step_starts_rep + local_pos
        b_flat_actions = np.ascontiguousarray(self.flat_actions[gather_idx])

        def _to_t(arr: np.ndarray) -> Tensor:
            return torch.from_numpy(np.ascontiguousarray(arr)).to(device=device)

        adv_t = (
            _to_t(self.advantages[idx_arr])
            if self._gae_computed and self.advantages is not None
            else None
        )
        raw_adv_t = (
            _to_t(self.raw_advantages[idx_arr])
            if self._gae_computed and self.raw_advantages is not None
            else None
        )
        ret_t = (
            _to_t(self.returns[idx_arr])
            if self._gae_computed and self.returns is not None
            else None
        )

        ref_lp_t: Tensor | None = None
        if ref_log_probs is not None:
            gather_t = torch.from_numpy(gather_idx)
            if ref_log_probs.device.type == "cuda":
                ref_lp_t = ref_log_probs.index_select(
                    0, gather_t.to(device=ref_log_probs.device)
                ).to(device=device, dtype=torch.float32)
            else:
                ref_lp_t = ref_log_probs.index_select(0, gather_t).to(
                    device=device, dtype=torch.float32
                )

        mb = CSRMinibatch(
            flat_actions=_to_t(b_flat_actions),
            offsets=_to_t(b_offsets),
            lengths=_to_t(b_lengths),
            state_feats=_to_t(self.state_feats[idx_arr]),
            history=_to_t(self.history[idx_arr]),
            full_state=_to_t(self.full_state[idx_arr]),
            partner_mode=_to_t(self.partner_mode[idx_arr]),
            episode_id=_to_t(self.episode_id[idx_arr]),
            seat_id=_to_t(self.seat_id[idx_arr]),
            chosen_local_idx=_to_t(self.chosen_local_idx[idx_arr]),
            old_logp=_to_t(self.old_logp[idx_arr]),
            old_value=_to_t(self.old_value[idx_arr]),
            reward=_to_t(self.reward[idx_arr]),
            done=_to_t(self.done[idx_arr]),
            belief_dist=_to_t(self.belief_dist[idx_arr]),
            belief_mask=_to_t(self.belief_mask[idx_arr]),
            belief_bombs=_to_t(self.belief_bombs[idx_arr]),
            decision_mask=_to_t(self.decision_mask[idx_arr]),
            step_indices=_to_t(idx_arr),
            advantages=adv_t,
            raw_advantages=raw_adv_t,
            returns=ret_t,
            opponent_bucket=_to_t(self.opponent_bucket[idx_arr]),
            ref_log_probs=ref_lp_t,
            partner_state=(
                _to_t(self.partner_state[idx_arr]) if self.partner_state is not None else None
            ),
            partner_belief_gt=(
                _to_t(self.partner_belief_gt[idx_arr])
                if self.partner_belief_gt is not None
                else None
            ),
            action_synergy=(
                _to_t(self.action_synergy[gather_idx])
                if self.action_synergy is not None
                else None
            ),
        )
        mb._cached_num_decision_steps = int(self.decision_mask[idx_arr].sum())  # type: ignore[attr-defined]
        mb._cached_num_wild_steps = int(  # type: ignore[attr-defined]
            (self.partner_mode[idx_arr] == PARTNER_MODE_WILD).sum()
        )
        return mb

    def _slice_minibatch_gpu(
        self,
        indices: list[int],
        total_tok: int,
        *,
        ref_log_probs: Tensor | None = None,
    ) -> CSRMinibatch:
        assert self._gpu_tensors is not None
        assert self._gpu_resident_device is not None
        gpu = self._gpu_tensors
        gpu_dev = self._gpu_resident_device

        idx_t = torch.tensor(indices, dtype=torch.int64, device=gpu_dev)
        lengths_all = gpu["lengths"]
        offsets_all = gpu["offsets"]
        flat_actions_all = gpu["flat_actions"]
        assert lengths_all is not None
        assert offsets_all is not None
        assert flat_actions_all is not None

        b_lengths_t = lengths_all.index_select(0, idx_t)
        b_offsets_t = torch.empty(len(indices) + 1, dtype=torch.int64, device=gpu_dev)
        b_offsets_t[0] = 0
        torch.cumsum(b_lengths_t, dim=0, out=b_offsets_t[1:])

        starts_t = offsets_all.index_select(0, idx_t)
        step_starts_rep = torch.repeat_interleave(
            starts_t, b_lengths_t, output_size=total_tok
        )
        local_pos = torch.arange(
            total_tok, dtype=torch.int64, device=gpu_dev
        ) - torch.repeat_interleave(
            b_offsets_t[:-1], b_lengths_t, output_size=total_tok
        )
        gather_idx_t = step_starts_rep + local_pos

        def _sel(key: str) -> Tensor:
            t = gpu[key]
            assert t is not None
            return t.index_select(0, idx_t)

        def _sel_opt(key: str) -> Tensor | None:
            t = gpu[key]
            return t.index_select(0, idx_t) if t is not None else None

        ref_lp_t: Tensor | None = None
        if ref_log_probs is not None:
            ref_lp_t = ref_log_probs.index_select(0, gather_idx_t)

        mb = CSRMinibatch(
            flat_actions=flat_actions_all.index_select(0, gather_idx_t),
            offsets=b_offsets_t,
            lengths=b_lengths_t,
            state_feats=_sel("state_feats"),
            history=_sel("history"),
            full_state=_sel("full_state"),
            partner_mode=_sel("partner_mode"),
            episode_id=_sel("episode_id"),
            seat_id=_sel("seat_id"),
            chosen_local_idx=_sel("chosen_local_idx"),
            old_logp=_sel("old_logp"),
            old_value=_sel("old_value"),
            reward=_sel("reward"),
            done=_sel("done"),
            belief_dist=_sel("belief_dist"),
            belief_mask=_sel("belief_mask"),
            belief_bombs=_sel("belief_bombs"),
            decision_mask=_sel("decision_mask"),
            step_indices=idx_t,
            advantages=_sel_opt("advantages"),
            raw_advantages=_sel_opt("raw_advantages"),
            returns=_sel_opt("returns"),
            opponent_bucket=_sel("opponent_bucket"),
            ref_log_probs=ref_lp_t,
            partner_state=_sel_opt("partner_state"),
            partner_belief_gt=_sel_opt("partner_belief_gt"),
            action_synergy=(
                gpu["action_synergy"].index_select(0, gather_idx_t)  # type: ignore[union-attr]
                if gpu.get("action_synergy") is not None
                else None
            ),
        )
        assert self.decision_mask is not None
        assert self.partner_mode is not None
        idx_np = np.asarray(indices, dtype=np.int64)
        mb._cached_num_decision_steps = int(self.decision_mask[idx_np].sum())  # type: ignore[attr-defined]
        mb._cached_num_wild_steps = int(  # type: ignore[attr-defined]
            (self.partner_mode[idx_np] == PARTNER_MODE_WILD).sum()
        )
        return mb

    def iter_action_budget_minibatches(
        self,
        max_action_tokens: int = 16384,
        max_steps: int = 512,
        shuffle: bool = True,
        seed: int | None = None,
        device: str | torch.device = "cpu",
        min_tail_steps: int = 16,
        *,
        gpu_resident: bool | None = None,
        gpu_resident_min_free_gb: float = DEFAULT_GPU_RESIDENT_MIN_FREE_GB,
        ref_log_probs: Tensor | None = None,
    ) -> Iterator[CSRMinibatch]:
        """Yield contiguous CSR minibatches bounded by action-token budget and step count."""
        if max_action_tokens < 1:
            raise ValueError(f"max_action_tokens must be >= 1, got {max_action_tokens}")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}")
        if int(min_tail_steps) < 0:
            raise ValueError(f"min_tail_steps must be >= 0, got {min_tail_steps}")

        if not self._finalized:
            self.finalize()
        if self._num_steps == 0:
            return

        if ref_log_probs is not None:
            if (
                ref_log_probs.ndim != 1
                or int(ref_log_probs.shape[0]) != self._num_action_tokens
            ):
                raise ValueError(
                    f"ref_log_probs must have shape ({self._num_action_tokens},), "
                    f"got {tuple(ref_log_probs.shape)}"
                )
            if ref_log_probs.dtype != torch.float32:
                raise ValueError(
                    f"ref_log_probs must be torch.float32, got {ref_log_probs.dtype}"
                )

        assert self.lengths is not None
        target_device = _resolve_cuda_device(device)

        order = np.arange(self._num_steps, dtype=np.int64)
        if shuffle:
            rng = np.random.default_rng(seed)
            rng.shuffle(order)

        batches: list[tuple[list[int], int]] = []
        batch_indices: list[int] = []
        batch_tokens = 0
        lengths = self.lengths

        for raw_idx in order:
            idx = int(raw_idx)
            n_tok = int(lengths[idx])
            if batch_indices and (
                batch_tokens + n_tok > max_action_tokens
                or len(batch_indices) >= max_steps
            ):
                batches.append((batch_indices, batch_tokens))
                batch_indices = []
                batch_tokens = 0
            batch_indices.append(idx)
            batch_tokens += n_tok

        if batch_indices:
            batches.append((batch_indices, batch_tokens))

        min_tail = int(min_tail_steps)
        if min_tail > 0 and max_steps >= min_tail and len(batches) >= 2:
            tail_idx, tail_tok = batches[-1]
            if len(tail_idx) < min_tail:
                prev_idx, prev_tok = batches[-2]
                max_merged_tokens = int(1.25 * max_action_tokens)
                max_merged_steps = int(1.25 * max_steps)
                if (
                    prev_tok + tail_tok <= max_merged_tokens
                    and len(prev_idx) + len(tail_idx) <= max_merged_steps
                ):
                    batches[-2] = (prev_idx + tail_idx, prev_tok + tail_tok)
                    batches.pop()

        was_resident = (
            self._gpu_tensors is not None
            and self._gpu_resident_device == target_device
            and self._gpu_has_gae == self._gae_computed
        )
        use_gpu = False
        uploaded_here = False
        if target_device.type == "cuda" and torch.cuda.is_available():
            if gpu_resident is False:
                use_gpu = False
            elif was_resident:
                use_gpu = True
            elif gpu_resident is True:
                use_gpu = self.to_gpu_resident(
                    target_device,
                    min_free_gb=gpu_resident_min_free_gb,
                    force=True,
                )
                uploaded_here = use_gpu
            else:
                use_gpu = self.to_gpu_resident(
                    target_device,
                    min_free_gb=gpu_resident_min_free_gb,
                    force=False,
                )
                uploaded_here = use_gpu

        ref_lp_gpu: Tensor | None = None
        if use_gpu and ref_log_probs is not None:
            ref_lp_gpu = (
                ref_log_probs
                if _resolve_cuda_device(ref_log_probs.device) == target_device
                else ref_log_probs.to(device=target_device, dtype=torch.float32)
            )

        try:
            if use_gpu:
                for b_idx, b_tok in batches:
                    yield self._slice_minibatch_gpu(
                        b_idx,
                        b_tok,
                        ref_log_probs=ref_lp_gpu,
                    )
            else:
                for b_idx, _ in batches:
                    yield self._slice_minibatch(
                        b_idx,
                        device=target_device,
                        ref_log_probs=ref_log_probs,
                    )
        finally:
            if uploaded_here:
                self.release_gpu_resident()


class EpisodeModeScheduler:
    """Schedules wild-partner (mode 0, 1 agent seat) vs self-play (mode 1, 2 agent seats) games."""

    def __init__(
        self,
        target_wild_grad_ratio: float = 0.50,
        *,
        seed: int | None = None,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self.wild_games: int = 0
        self.self_play_games: int = 0
        self.wild_trajectories: int = 0
        self.self_play_trajectories: int = 0
        self.target_wild_grad_ratio: float = 0.50
        self.wild_game_prob: float = 2.0 / 3.0
        self.set_target_wild_grad_ratio(target_wild_grad_ratio)

    @staticmethod
    def compute_wild_game_prob(target_wild_grad_ratio: float) -> float:
        r = float(target_wild_grad_ratio)
        if not (0.0 <= r <= 1.0):
            raise ValueError(
                f"target_wild_grad_ratio must be in [0.0, 1.0], got {r}"
            )
        return (2.0 * r) / (1.0 + r)

    @staticmethod
    def v5_seats_for_mode(partner_mode: int) -> int:
        if partner_mode == PARTNER_MODE_WILD:
            return 1
        if partner_mode == PARTNER_MODE_SELFPLAY:
            return 2
        raise ValueError(f"Unknown partner_mode={partner_mode}; expected 0 or 1")

    @staticmethod
    def v4_seats_for_mode(partner_mode: int) -> int:
        return EpisodeModeScheduler.v5_seats_for_mode(partner_mode)

    def set_target_wild_grad_ratio(self, target_wild_grad_ratio: float) -> None:
        r = float(target_wild_grad_ratio)
        self.wild_game_prob = self.compute_wild_game_prob(r)
        self.target_wild_grad_ratio = r

    @property
    def self_play_game_prob(self) -> float:
        return 1.0 - self.wild_game_prob

    def sample_mode(self) -> int:
        """Sample next episode partner mode (0=wild partner, 1=self-play) and record stats."""
        if self.wild_game_prob <= 0.0:
            mode = PARTNER_MODE_SELFPLAY
        elif self.wild_game_prob >= 1.0:
            mode = PARTNER_MODE_WILD
        else:
            mode = (
                PARTNER_MODE_WILD
                if float(self._rng.random()) < self.wild_game_prob
                else PARTNER_MODE_SELFPLAY
            )
        if mode == PARTNER_MODE_WILD:
            self.wild_games += 1
            self.wild_trajectories += 1
        else:
            self.self_play_games += 1
            self.self_play_trajectories += 2
        return mode

    def sample_modes(self, num_episodes: int) -> list[int]:
        if num_episodes < 0:
            raise ValueError(f"num_episodes must be >= 0, got {num_episodes}")
        return [self.sample_mode() for _ in range(num_episodes)]

    def reset_stats(self) -> None:
        self.wild_games = 0
        self.self_play_games = 0
        self.wild_trajectories = 0
        self.self_play_trajectories = 0

    def stats(self) -> dict[str, float | int]:
        total_games = self.wild_games + self.self_play_games
        total_trajs = self.wild_trajectories + self.self_play_trajectories
        return {
            "target_wild_grad_ratio": self.target_wild_grad_ratio,
            "wild_game_prob": self.wild_game_prob,
            "self_play_game_prob": self.self_play_game_prob,
            "wild_games": self.wild_games,
            "self_play_games": self.self_play_games,
            "total_games": total_games,
            "observed_wild_game_ratio": (
                self.wild_games / total_games if total_games > 0 else 0.0
            ),
            "wild_trajectories": self.wild_trajectories,
            "self_play_trajectories": self.self_play_trajectories,
            "total_trajectories": total_trajs,
            "observed_wild_trajectory_ratio": (
                self.wild_trajectories / total_trajs if total_trajs > 0 else 0.0
            ),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "target_wild_grad_ratio": self.target_wild_grad_ratio,
            "wild_games": self.wild_games,
            "self_play_games": self.self_play_games,
            "wild_trajectories": self.wild_trajectories,
            "self_play_trajectories": self.self_play_trajectories,
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.set_target_wild_grad_ratio(float(state["target_wild_grad_ratio"]))
        self.wild_games = int(state["wild_games"])
        self.self_play_games = int(state["self_play_games"])
        self.wild_trajectories = int(state["wild_trajectories"])
        self.self_play_trajectories = int(state["self_play_trajectories"])
        if "rng_state" in state:
            self._rng.bit_generator.state = dict(state["rng_state"])


__all__ = [
    "CSRMinibatch",
    "CSRRolloutBuffer",
    "DEFAULT_GPU_RESIDENT_MIN_FREE_GB",
    "EpisodeModeScheduler",
    "PARTNER_MODE_SELFPLAY",
    "PARTNER_MODE_WILD",
    "get_cuda_free_memory_gb",
]
