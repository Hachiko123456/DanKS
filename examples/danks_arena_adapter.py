"""Frozen V3 inference over detached guandan-arena public observations."""
from __future__ import annotations

import hashlib
import io
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import DanKS
from DanKS.retrieval.context import build_context
from DanKS.retrieval.models import ActionCandidate
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.retrieval.rules import normalize_rank
from DanKS.training.featurizer import featurize_topk, history_features
from DanKS.training.model import build_selector_from_checkpoint
from DanKS.training.schema import CANDIDATE_DIM, STATE_DIM, STRUCTURED_TOPK, TOPK
from guandan_arena.protocol import Action, AgentContext, CARD_CODES, Observation, RANKS, card_code


DEFAULT_SHA256 = "91356edfd46ccfd54d03d5ce8bf181d3b31326d5650897a5a3d0c29e1bcedb08"
INFERENCE_VERSION = "danks-v3-arena-v1"
_SEQUENCE_RANKS = "A23456789TJQKA"
_KINDS = {
    "PASS": "PASS", "Single": "Single", "Pair": "Pair", "Trips": "Triple",
    "ThreeWithTwo": "TriplePlus", "ThreePair": "StraightPair",
    "TwoTrips": "StraightTriple", "Straight": "Straight", "Bomb": "Bomb",
    "StraightFlush": "StraightFlush",
}
_SEQUENCES = {"Straight": (5, 1), "StraightFlush": (5, 1),
              "ThreePair": (3, 2), "TwoTrips": (2, 3)}


def _seat(value: object) -> bool:
    return type(value) is int and 0 <= value < 4


def _level(value: object) -> bool:
    return isinstance(value, str) and len(value) == 1 and value in RANKS


def _card(code: str) -> str:
    if code not in CARD_CODES:
        raise ValueError(f"Invalid arena card code: {code!r}")
    return {"SB": "BJ", "HR": "RJ"}.get(code, code)


def _convert_native(native, index: int = -1) -> ActionCandidate:
    """Use the declared comparison key, never infer it from physical wildcards."""
    if not isinstance(native, (tuple, list)) or len(native) != 3:
        raise ValueError("Expected native [type, key, cards]")
    kind, key, raw = native
    if kind not in _KINDS:
        raise ValueError(f"Unsupported arena combo: {kind!r}")
    if kind == "PASS":
        if key != "PASS" or raw not in ("PASS", (), []):
            raise ValueError("Invalid PASS declaration")
        return ActionCandidate(index, "PASS", (), "PASS")
    if not isinstance(raw, (tuple, list)) or not raw:
        raise ValueError("Non-PASS actions require physical card codes")
    cards = tuple(_card(code) for code in raw)
    if any(n > 2 for n in Counter(cards).values()):
        raise ValueError("Native action exceeds double-deck card multiplicity")
    rank = normalize_rank(key)
    converted_kind = _KINDS[kind]
    if kind == "Bomb" and key == "R":
        if Counter(cards) != Counter({"BJ": 2, "RJ": 2}):
            raise ValueError("FourKings requires exactly all four jokers")
        converted_kind, rank = "FourKings", "RJ"
    elif kind in _SEQUENCES:
        groups, mult = _SEQUENCES[kind]
        if not isinstance(key, str) or len(key) != 1 or key not in _SEQUENCE_RANKS[:-1]:
            raise ValueError("Invalid native sequence low key")
        low = _SEQUENCE_RANKS.index(key)
        if low + groups > len(_SEQUENCE_RANKS) or len(cards) != groups * mult:
            raise ValueError("Invalid native sequence range or size")
        rank = _SEQUENCE_RANKS[low + groups - 1]
    else:
        size = {"Single": 1, "Pair": 2, "Trips": 3, "ThreeWithTwo": 5}.get(kind)
        if (size is not None and len(cards) != size) or (kind == "Bomb" and not 4 <= len(cards) <= 10):
            raise ValueError(f"Invalid card count for {kind}")
        if rank is None or (rank in {"BJ", "RJ"} and kind not in {"Single", "Pair"}):
            raise ValueError(f"Invalid comparison rank for {kind}")
    return ActionCandidate(index, converted_kind, cards, rank)


def _convert_action(action: Action, level: str) -> ActionCandidate:
    native = action.to_native()
    if native[:2] != [action.combo_type, action.key_rank]:
        raise ValueError("Action fields disagree with native declaration")
    converted = _convert_native(native, action.action_id)
    physical = tuple(action.cards)
    if len(set(physical)) != len(physical):
        raise ValueError("An action repeats a physical card ID")
    physical_codes = tuple(card_code(cid) for cid in physical)
    if Counter(_card(code) for code in physical_codes) != Counter(converted.cards):
        raise ValueError("Native action disagrees with physical card IDs")
    seen = set()
    for cid, declaration in action.wildcards:
        if cid in seen or cid not in physical or card_code(cid) != "H" + level:
            raise ValueError("Invalid physical wildcard declaration")
        seen.add(cid)
        if not isinstance(declaration, str):
            raise ValueError("Invalid wildcard rank declaration")
        rank = declaration[1:] if len(declaration) == 2 and declaration[0] in "HSCD" else declaration
        if rank not in RANKS or (len(declaration) == 2 and declaration[0] != action.suit):
            raise ValueError("Invalid wildcard rank or suit")
    return converted


def _convert_observation(observation: Observation) -> dict:
    """Read exactly four public fields; never forward arbitrary public-state keys."""
    if not _seat(observation.seat) or not _level(observation.level):
        raise ValueError("Invalid observation seat or level")
    physical_hand = tuple(observation.hand)
    if not physical_hand or len(physical_hand) > 27 or len(set(physical_hand)) != len(physical_hand):
        raise ValueError("Expected a nonempty hand of unique physical cards")
    hand = [_card(card_code(cid)) for cid in physical_hand]
    if not observation.actions:
        raise ValueError("Expected nonempty legal actions")
    actions = []
    ids = set()
    for action in observation.actions:
        if type(action.action_id) is not int or action.action_id < 0 or action.action_id in ids:
            raise ValueError("Action IDs must be distinct nonnegative integers")
        ids.add(action.action_id)
        converted = _convert_action(action, observation.level)
        if not set(action.cards).issubset(physical_hand):
            raise ValueError("Action contains cards outside the observed hand")
        actions.append(converted)

    public = observation.public_state
    counts = list(public["num_cards_left"])
    if len(counts) != 4 or any(type(c) is not int or not 0 <= c <= 27 for c in counts):
        raise ValueError("num_cards_left must contain four counts in 0..27")
    if counts[observation.seat] != len(hand):
        raise ValueError("Public own count disagrees with hand")
    events = []
    for entry in public["trace"]:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2 or not _seat(entry[0]):
            raise ValueError("Invalid absolute-seat public trace entry")
        seat, native = entry
        move = (_convert_action(native, observation.level) if isinstance(native, Action)
                else _convert_native(native))
        events.append(dict(pos=seat, kind=move.kind, rank=move.rank, cards=list(move.cards)))

    following = any(action.kind == "PASS" for action in actions)
    target, owner = None, None
    if following:
        owner = public["greaterPos"]
        if not _seat(owner) or owner == observation.seat:
            raise ValueError("Following requires a valid absolute lead owner")
        native = public["greaterAction"]
        target = (_convert_action(native, observation.level) if isinstance(native, Action)
                  else _convert_native(native))
        if target.kind == "PASS":
            raise ValueError("Following requires a non-PASS target")
    context = build_context(dict(
        my_seat=observation.seat, history_my_seat=observation.seat,
        curRank=observation.level,
        public_counts=[counts[(observation.seat + offset) % 4] for offset in range(4)],
        current_kind=target.kind if target else "Lead",
        current_rank=target.rank if target else None,
        current_size=target.size if target else 0, last_player=owner,
        played_cards=[card for event in events for card in event["cards"]],
        history=events,
    ))
    return dict(hand=hand, actions=actions, context=context, events=events,
                history=history_features(events, my_seat=observation.seat))


@dataclass(frozen=True)
class _SharedModel:
    model: torch.nn.Module
    sha256: str
    lock: threading.Lock


_MODEL_CACHE: dict[tuple[str, str], _SharedModel] = {}
_MODEL_LOCK = threading.Lock()


def _load_model(checkpoint: str | Path, expected_sha256: str) -> _SharedModel:
    if (not isinstance(expected_sha256, str) or len(expected_sha256) != 64
            or any(c not in "0123456789abcdef" for c in expected_sha256)):
        raise ValueError("Expected a lowercase SHA-256 digest")
    path = Path(checkpoint).resolve(strict=True)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"DanKS checkpoint SHA256 mismatch: {path}")
    key = (str(path), digest)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
            if not isinstance(payload, dict):
                raise ValueError("Expected a V3 checkpoint dictionary")
            if (payload.get("state_dim") != STATE_DIM or payload.get("candidate_dim") != CANDIDATE_DIM
                    or payload.get("candidate_capacity", TOPK) != TOPK
                    or payload.get("action_support", STRUCTURED_TOPK) != STRUCTURED_TOPK):
                raise ValueError("Checkpoint does not match the current V3 Top10 contract")
            with torch.random.fork_rng(devices=[]):
                model = build_selector_from_checkpoint(payload, device="cpu")
            model.load_state_dict(payload["model_state_dict"], strict=True)
            model.eval().requires_grad_(False)
            if any(not bool(torch.isfinite(t).all()) for t in model.state_dict().values()):
                raise ValueError("Checkpoint contains non-finite model tensors")
            _MODEL_CACHE[key] = _SharedModel(model, digest, threading.Lock())
        return _MODEL_CACHE[key]


class DanKSArenaAgent:
    """Deterministic original V3 inference; shared frozen CPU weights, no Pro rules."""

    inference_version = INFERENCE_VERSION

    def __init__(self, checkpoint, seat, expected_sha256=DEFAULT_SHA256, max_partitions=8):
        if DanKS.GENERATION != "v3":
            raise RuntimeError("DanKSArenaAgent requires the current DanKS V3 package")
        if not _seat(seat):
            raise ValueError("Invalid agent seat")
        if type(max_partitions) is not int or max_partitions <= 0:
            raise ValueError("max_partitions must be a positive integer")
        self.seat = seat
        self.max_partitions = max_partitions
        self._shared = _load_model(checkpoint, expected_sha256)
        self.checkpoint_sha256 = self._shared.sha256
        self.ranker = StructuralCandidateRanker(max_partitions=max_partitions)
        self._context: AgentContext | None = None
        self.last_diagnostics: dict = {}

    def reset(self, context: AgentContext) -> None:
        if not _seat(context.seat) or context.seat != self.seat or not _level(context.level):
            raise ValueError("Reset context has the wrong seat or level")
        self._context = context
        self.ranker = StructuralCandidateRanker(max_partitions=self.max_partitions)
        self.last_diagnostics = {}

    def act(self, observation: Observation) -> int:
        if self._context is None:
            raise RuntimeError("reset(context) is required before act")
        if observation.seat != self.seat or observation.level != self._context.level:
            raise ValueError("Observation disagrees with reset context")
        self.last_diagnostics = {}
        inputs = _convert_observation(observation)
        started = time.perf_counter()
        rows = self.ranker.rank(inputs["hand"], inputs["actions"], inputs["context"], top_k=TOPK)
        rank_sec = time.perf_counter() - started
        legal = {action.index: action for action in inputs["actions"]}
        if not rows or len(rows) > TOPK or any(legal.get(row.action.index) != row.action for row in rows):
            raise ValueError("Retrieval returned an empty or non-authoritative candidate set")
        state, candidates, mask = featurize_topk(inputs["hand"], inputs["context"], rows)
        arrays = (state, candidates, mask, inputs["history"])
        if not all(np.isfinite(array).all() for array in arrays) or not np.any(mask > 0):
            raise ValueError("Invalid V3 features or empty candidate mask")
        tensors = [torch.as_tensor(array, dtype=torch.float32).unsqueeze(0) for array in arrays]
        started = time.perf_counter()
        with self._shared.lock, torch.inference_mode():
            logits, value = self._shared.model(*tensors)
        infer_sec = time.perf_counter() - started
        if (logits.shape != (1, TOPK) or value.shape != (1,)
                or not bool(torch.isfinite(logits).all() and torch.isfinite(value).all())):
            raise ValueError("V3 produced non-finite or incorrectly shaped outputs")
        scores = logits[0].detach().cpu().numpy()
        slot = int(np.argmax(np.where(mask > 0, scores, -np.inf)))
        if slot >= len(rows) or mask[slot] <= 0 or rows[slot].action.index not in legal:
            raise ValueError("V3 selected an invalid candidate")
        selected = int(rows[slot].action.index)
        self.last_diagnostics = dict(
            rank_sec=float(rank_sec), infer_sec=float(infer_sec),
            candidate_count=len(rows), legal_action_count=len(legal), slot=slot,
            action_id=selected, candidate_action_ids=[int(row.action.index) for row in rows],
            logits=[float(x) for x in scores[:len(rows)]], value=float(value.item()),
            public_counts=list(inputs["context"].public_counts),
            last_player=inputs["context"].last_player, history_count=len(inputs["events"]),
        )
        return selected
