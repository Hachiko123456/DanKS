"""Pure-CPU NumPy FableDan opponent runner directly over GuandanTrainingEnv.

Allows online PPO CPU rollout workers to sample external fast-tempo FableDan
opponents with zero GPU VRAM overhead and exact legal-move fidelity.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import importlib
from pathlib import Path
import sys
import threading
from types import MappingProxyType, ModuleType
from typing import Any, Sequence

import numpy as np

from guandan.engine.types import Move as EngineMove

from DanKS.retrieval.models import ActionCandidate
from DanKS.training.env_adapter import GuandanTrainingEnv, engine_legal_actions

_FABLE_SUITS = "HDSC"
_RANK_INDEX: dict[str, int] = {
    "A": 0,
    "2": 1,
    "3": 2,
    "4": 3,
    "5": 4,
    "6": 5,
    "7": 6,
    "8": 7,
    "9": 8,
    "T": 9,
    "10": 9,
    "J": 10,
    "Q": 11,
    "K": 12,
    "B": 13,
    "BJ": 13,
    "SB": 13,
    "R": 14,
    "RJ": 14,
    "HR": 14,
}
_HIGH_SEQ_VAL: dict[str, int] = {
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "10": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
}
_SEQ_SPECS: dict[str, tuple[int, int, int]] = {
    "Straight": (5, 5, 1),
    "StraightFlush": (9, 5, 1),
    "ThreePair": (6, 3, 2),
    "StraightPair": (6, 3, 2),
    "TwoTrips": (7, 2, 3),
    "StraightTriple": (7, 2, 3),
}


@dataclass(frozen=True)
class _FableBackend:
    cards: ModuleType
    combos: ModuleType
    encode: ModuleType
    model: ModuleType


def resolve_fabledan_assets(
    weights_path: str | Path = "",
    source_dir: str | Path = "",
) -> tuple[Path, Path]:
    """Locate ``(fabledan_parent_source_dir, fabledan_weights_npz_path)``."""
    here = Path(__file__).resolve()
    repo_candidates = [
        here.parents[4],  # repo root or SRC_ROOT/danks_new
        here.parents[5] if len(here.parents) > 5 else here.parents[4],  # SRC_ROOT in Colab bundle
        Path.cwd(),
    ]

    resolved_weights: Path | None = None
    if weights_path:
        p = Path(weights_path).resolve()
        if p.is_file():
            resolved_weights = p
    if resolved_weights is None:
        for base in repo_candidates:
            for rel in (
                "external/fabledan_weights.npz",
                "build/kaggle_cpu_eval_phase1/isolated/weights/fabledan_weights.npz",
                "build/kaggle_cpu_eval_v1/isolated/weights/fabledan_weights.npz",
            ):
                cand = (base / rel).resolve()
                if cand.is_file():
                    resolved_weights = cand
                    break
            if resolved_weights is not None:
                break
    if resolved_weights is None:
        raise FileNotFoundError(
            f"Could not locate fabledan_weights.npz (checked weights_path={weights_path!r} and standard roots)"
        )

    resolved_src: Path | None = None
    if source_dir:
        s = Path(source_dir).resolve()
        if (s / "fabledan" / "model_np.py").is_file():
            resolved_src = s
        elif s.name == "fabledan" and (s / "model_np.py").is_file():
            resolved_src = s.parent
    if resolved_src is None:
        search_dirs = [resolved_weights.parent] + [Path(p) for p in sys.path if p]
        for base in repo_candidates:
            search_dirs.extend(
                [
                    base / "external",
                    base / "build/kaggle_cpu_eval_phase1/isolated/upstream/fabledan",
                    base / "build/kaggle_cpu_eval_v1/isolated/upstream/fabledan",
                ]
            )
        for d in search_dirs:
            try:
                dr = d.resolve()
            except Exception:
                continue
            if (dr / "fabledan" / "model_np.py").is_file():
                resolved_src = dr
                break
    if resolved_src is None:
        raise FileNotFoundError(
            f"Could not locate fabledan source package (fabledan/model_np.py) for weights {resolved_weights}"
        )

    return resolved_src, resolved_weights


@lru_cache(maxsize=4)
def _load_backend(source_parent: str) -> _FableBackend:
    root = Path(source_parent).resolve(strict=True)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    mods = [importlib.import_module(f"fabledan.{name}") for name in ("cards", "combos", "encode", "model_np")]
    return _FableBackend(*mods)


_MODEL_CACHE: dict[tuple[str, int], Any] = {}
_MODEL_LOCK = threading.Lock()


def _load_numpy_model(weights_file: Path, backend: _FableBackend) -> Any:
    resolved = weights_file.resolve(strict=True)
    key = (str(resolved), resolved.stat().st_size)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            with np.load(resolved, allow_pickle=False) as archive:
                arrays = {
                    k: np.frombuffer(archive[k].tobytes(), dtype=archive[k].dtype).reshape(archive[k].shape)
                    for k in archive.files
                }
            model = backend.model.NumpyModel(arrays)
            model.w = MappingProxyType(model.w)
            model.cfg = MappingProxyType(model.cfg)
            _MODEL_CACHE[key] = model
        return _MODEL_CACHE[key]


def _cards_to_fable_ids(cards: Sequence[object]) -> list[int]:
    seen: Counter[str] = Counter()
    out: list[int] = []
    for raw in cards:
        s = str(raw)
        code = "SB" if s in ("SB", "BJ") else ("HR" if s in ("HR", "RJ") else s)
        copy_idx = 0 if seen[code] == 0 else 1
        seen[code] += 1
        if code == "SB":
            base = 52
        elif code == "HR":
            base = 53
        else:
            base = 4 * _RANK_INDEX[code[1]] + _FABLE_SUITS.index(code[0])
        out.append(base + 54 * copy_idx)
    return out


def _to_fable_move(
    kind: str,
    rank: str | None,
    cards: Sequence[object],
    level_str: str,
    backend: _FableBackend,
) -> Any:
    if kind == "PASS" or rank == "PASS":
        return backend.combos.Move(backend.combos.PASS, 0, [], [])

    lv = _RANK_INDEX[level_str]
    card_strs = [str(c) for c in cards]
    f_cards = _cards_to_fable_ids(card_strs)
    n = len(card_strs)

    if kind == "FourKings" or (
        kind == "Bomb"
        and n == 4
        and all(c in ("SB", "BJ", "HR", "RJ") for c in card_strs)
    ):
        claims = [13 if c in ("SB", "BJ") else 14 for c in card_strs]
        return backend.combos.Move(backend.combos.ROCKET, 0, f_cards, claims)

    if kind in ("Single", "Pair", "Trips", "Triple", "Bomb"):
        assert rank is not None
        r_idx = _RANK_INDEX[str(rank)]
        mtype = {"Single": 1, "Pair": 2, "Trips": 3, "Triple": 3, "Bomb": 8}[kind]
        claims = [r_idx] * n
        comp = backend.cards.order_of(r_idx, lv)
        return backend.combos.Move(mtype, comp, f_cards, claims)

    if kind in ("ThreeWithTwo", "TriplePlus"):
        assert rank is not None
        trip_r = _RANK_INDEX[str(rank)]
        wild_code = "H" + level_str
        trip_nat_used = 0
        pair_r: int | None = None
        for cs in card_strs:
            if cs == wild_code:
                continue
            cr = 13 if cs in ("SB", "BJ") else (14 if cs in ("HR", "RJ") else _RANK_INDEX[cs[1]])
            if cr == trip_r and trip_nat_used < 3:
                trip_nat_used += 1
            else:
                pair_r = cr
        if pair_r is None:
            pair_r = lv
        claims = [trip_r] * 3 + [pair_r] * 2
        comp = backend.cards.order_of(trip_r, lv)
        return backend.combos.Move(4, comp, f_cards, claims)

    if kind in _SEQ_SPECS:
        assert rank is not None
        mtype, length, mult = _SEQ_SPECS[kind]
        high_v = _HIGH_SEQ_VAL[str(rank)]
        low = high_v - length + 1
        if not (1 <= low <= 15 - length):
            raise ValueError(f"Invalid sequence high rank {rank!r} for {kind} (cards={card_strs})")
        claims = [backend.cards.SEQV_TO_RANK[v] for v in range(low, low + length) for _ in range(mult)]
        return backend.combos.Move(mtype, low, f_cards, claims)

    raise ValueError(f"Unsupported move kind for FableDan conversion: {kind!r} rank={rank!r}")


class FableDanEnvRunner:
    """Stateless per-worker FableDan policy evaluator over ``GuandanTrainingEnv``."""

    def __init__(self, weights_path: str | Path = "", source_dir: str | Path = "") -> None:
        src_dir, w_path = resolve_fabledan_assets(weights_path=weights_path, source_dir=source_dir)
        self.source_dir = src_dir
        self.weights_path = w_path
        self._backend = _load_backend(str(src_dir))
        self._model = _load_numpy_model(w_path, self._backend)

    def q_values_for_env(self, env: GuandanTrainingEnv) -> tuple[list[ActionCandidate], np.ndarray]:
        if env.game is None:
            raise RuntimeError("GuandanTrainingEnv is not initialized")
        game = env.game
        seat = int(game.state.current_pos)
        level_str = str(game.rank)
        lv = _RANK_INDEX[level_str]
        legal_cands = engine_legal_actions(game)
        raw_actions = game.legal_moves.action_list
        if len(legal_cands) != len(raw_actions):
            raise RuntimeError("legal candidate count mismatch with raw engine action_list")

        hand_strs = [str(c) for c in game.players[seat].hand_cards]
        fable_hand = _cards_to_fable_ids(hand_strs)
        left = [len(game.players[s].hand_cards) for s in range(4)]
        done = [c == 0 for c in left]

        legal_moves = [
            (
                self._backend.combos.Move(self._backend.combos.PASS, 0, [], [])
                if raw[0] == EngineMove.PASS or str(raw[0]) == "PASS"
                else _to_fable_move(str(raw[0]), str(raw[1]), raw[2], level_str, self._backend)
            )
            for raw in raw_actions
        ]

        lead_move = None
        lead_owner = None
        ga = game.state.greater_action
        if not game.action_first and ga.type not in (None, EngineMove.PASS, "PASS"):
            lead_move = _to_fable_move(
                str(ga.type),
                str(ga.rank),
                [str(c) for c in ga.cards],
                level_str,
                self._backend,
            )
            lead_owner = int(game.state.greater_pos)

        events: list[tuple[Any, ...]] = []
        for h in env.history:
            p = int(h["pos"])
            hk = str(h["kind"])
            if hk == "PASS":
                events.append(("pass", p))
            else:
                hmv = _to_fable_move(hk, h.get("rank"), h.get("cards") or (), level_str, self._backend)
                events.append(("play", p, hmv))

        obs_dict = {
            "player": seat,
            "level": lv,
            "hand": fable_hand,
            "legal": legal_moves,
            "lead": lead_move,
            "lead_owner": lead_owner,
            "events": events,
            "done": done,
            "left": left,
        }
        tokens, features = self._backend.encode.encode_decision(obs_dict)
        q_vals = np.asarray(self._model.q_values(tokens, features), dtype=np.float32)
        if q_vals.shape != (len(legal_cands),) or not np.isfinite(q_vals).all():
            raise RuntimeError(f"Invalid FableDan Q values: shape={q_vals.shape}")
        return legal_cands, q_vals

    def select_action(
        self,
        env: GuandanTrainingEnv,
        *,
        temperature: float = 0.0,
        rng: Any = None,
    ) -> ActionCandidate:
        if env.game is None:
            raise RuntimeError("GuandanTrainingEnv is not initialized")
        legal_cands = engine_legal_actions(env.game)
        if len(legal_cands) == 1:
            return legal_cands[0]
        cands, q_vals = self.q_values_for_env(env)
        if temperature <= 1e-6:
            return cands[int(np.argmax(q_vals))]
        # Softened top-3 Boltzmann sampling to prevent deterministic state-trap exploitation in RL training.
        top_k = min(3, len(cands))
        top_idx = np.argpartition(q_vals, -top_k)[-top_k:]
        sub_q = q_vals[top_idx].astype(np.float64)
        scaled = np.clip((sub_q - sub_q.max()) / float(temperature), -60.0, 0.0)
        probs = np.exp(scaled)
        probs /= probs.sum()
        r_val = float(rng.random()) if rng is not None else float(np.random.random())
        acc = 0.0
        chosen_local = int(np.argmax(sub_q))
        for local_i, p in enumerate(probs):
            acc += float(p)
            if r_val <= acc:
                chosen_local = local_i
                break
        return cands[int(top_idx[chosen_local])]
