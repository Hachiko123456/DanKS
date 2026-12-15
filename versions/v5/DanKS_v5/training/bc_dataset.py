"""Zero-leakage Schema v3 CSR supervised shard builder & streaming dataset for DanKS v5.0.

Key properties:
  1. **Zero Blind Leakage**: ``extract_csr_shards_v5(..., allow_blind=False)`` strictly enforces
     ``assert_no_blind_leakage`` via ``iter_canonical_games``. Locked blind sets can ONLY be
     extracted via the explicit ``extract_eval_only_shards_v5`` helper (marked ``eval_only=True``
     in manifest and refused by training loaders!).
  2. **Exact Step History Length Telemetry**: stores ``step_hist_len [T] uint16`` alongside every
     decision turn so evaluators cleanly slice ``<= 64`` vs ``> 64`` step turns!
  3. **Zero-Copy v4.5 Slice Support**: because Schema v3 is a bit-exact prefix superset of
     Schema v2, :class:`CSRSupervisedDatasetV5` supports ``slice_v4=True`` to feed the EXACT
     same games, steps, action orders, and minibatches to ``DanKSv4Net`` for 100% fair A/B tests!
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any
import uuid

import numpy as np
import torch
from torch import Tensor

_THIS_FILE = Path(__file__).resolve()
_V5_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guandan.engine.moves import Moves  # noqa: E402
from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH, iter_canonical_games  # noqa: E402

from DanKS_v5.core.canonical import (  # noqa: E402
    deduplicate_legal_actions,
    infer_action_rank,
    match_human_action_to_canonical,
)
from DanKS_v5.core.features import (  # noqa: E402
    encode_actions_vectorized,
    encode_belief_targets,
    encode_public_state,
)
from DanKS_v5.core.schema import (  # noqa: E402
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    CARD_DIM,
    CARD_TO_IDX,
    HISTORY_DIM,
    HISTORY_LEN,
    SCHEMA_VERSION,
    STATE_DIM,
    V4_ACTION_DIM,
    V4_BELIEF_BOMB_DIM,
    V4_HISTORY_DIM,
    V4_HISTORY_LEN,
    V4_STATE_DIM,
    card_to_engine,
    kind_to_engine,
    normalize_card,
)

SHARDS_MANIFEST_SCHEMA: str = "danks_v5_csr_bc_shards_v1"
SHARDS_MANIFEST_FILENAME: str = "shards_manifest.json"
VALID_SEAT_FILTERS: frozenset[str] = frozenset(
    {"all_seats", "human_seats", "clean_winner_human", "winner_seats"}
)
DOMAIN_KSCB: int = 0
DOMAIN_TENCENT: int = 1


def _rank_to_engine(rank: str) -> str:
    if rank == "BJ":
        return "B"
    if rank == "RJ":
        return "R"
    return rank


def resolve_kept_seats(game: Mapping[str, Any], seat_filter: str) -> set[int]:
    if seat_filter == "all_seats":
        return {0, 1, 2, 3}
    if seat_filter == "human_seats":
        return {int(s) for s in game["human_seats"]}
    if seat_filter == "clean_winner_human":
        return {int(s) for s in game["clean_winner_human_seats"]}
    if seat_filter == "winner_seats":
        bm = game["bean_mult_by_seat"]
        return {s for s in range(4) if int(bm[s]) > 0}
    raise ValueError(f"Invalid seat_filter={seat_filter!r}")


def _worker_init() -> None:
    for env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[env_key] = "1"


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    encoded = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    try:
        with tmp.open("wb") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("wb") as fh:
            np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _extract_single_game_v5(game: dict[str, Any], seat_filter: str) -> dict[str, Any]:
    lvl = str(game["level"])
    wild_lbl = f"H{lvl}"
    kept_seats = resolve_kept_seats(game, seat_filter)
    domain_id = DOMAIN_KSCB if game["source_domain"] == "kscb_match" else DOMAIN_TENCENT
    reward_norm = [float(x) for x in game["reward_norm_by_seat"]]

    hands: list[list[str]] = [list(h) for h in game["initial_hands"]]
    played_by_abs = np.zeros((4, CARD_DIM), dtype=np.float32)
    rem_counts: list[int] = [27, 27, 27, 27]
    first_finisher_abs: int | None = None
    history_events: list[dict[str, Any]] = []

    last_play_eng: list[Any] | None = None
    last_kind_canon: str | None = None
    last_rank_canon: str | None = None
    last_cards_canon: list[str] | None = None
    last_size: int = 0
    last_player_abs: int | None = None

    state_list: list[np.ndarray] = []
    hist_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    lengths_list: list[int] = []
    target_list: list[int] = []
    returns_list: list[float] = []
    b_dist_list: list[np.ndarray] = []
    b_mask_list: list[np.ndarray] = []
    b_bombs_list: list[np.ndarray] = []
    dec_mask_list: list[int] = []
    pass_target_list: list[int] = []
    free_lead_list: list[int] = []
    hist_len_list: list[int] = []

    turns_seen = 0
    canonical_miss_count = 0
    c2i = CARD_TO_IDX

    for act in game["actions"]:
        turns_seen += 1
        p = int(act["player"])
        is_free_lead = bool(act["free_lead_before"])
        if is_free_lead:
            last_play_eng = None
            last_kind_canon = None
            last_rank_canon = None
            last_cards_canon = None
            last_size = 0
            last_player_abs = None

        act_is_pass = str(act["kind"]) == "pass"
        cname = "PASS" if act_is_pass else str(act["combo_name"])
        cards = [] if act_is_pass else list(act["cards"])
        inferred_r = "PASS" if act_is_pass else infer_action_rank(cname, cards, lvl)

        if p in kept_seats:
            eng_hand = [card_to_engine(c) for c in hands[p]]
            hearts = eng_hand.count(wild_lbl)
            mv = Moves()
            if last_play_eng is None:
                mv.parse_first_action(eng_hand, hearts, lvl)
            else:
                mv.parse_second_action(eng_hand, hearts, lvl, last_play_eng, None, None)

            canon_actions = deduplicate_legal_actions(hands[p], lvl, mv)
            n_actions = len(canon_actions)
            if n_actions < 1:
                raise RuntimeError(f"Moves produced 0 legal actions for seat={p}, lvl={lvl}")

            if act_is_pass:
                target_idx = match_human_action_to_canonical("PASS", "PASS", [], lvl, hands[p], canon_actions)
            else:
                target_idx = match_human_action_to_canonical(cname, inferred_r, cards, lvl, hands[p], canon_actions)

            if target_idx < 0:
                canonical_miss_count += 1
            else:
                pub_counts_rel = [rem_counts[(p + off) % 4] for off in range(4)]
                played_rel = played_by_abs[[(p + off) % 4 for off in range(4)]]
                last_player_rel = (
                    None if (is_free_lead or last_player_abs is None) else (last_player_abs - p) % 4
                )
                first_finisher_rel = (
                    -1 if first_finisher_abs is None else (first_finisher_abs - p) % 4
                )

                state_vec, hist_mat = encode_public_state(
                    my_seat=p,
                    level=lvl,
                    my_hand=hands[p],
                    public_counts_rel=pub_counts_rel,
                    played_by_rel_seat=played_rel,
                    current_kind=None if is_free_lead else last_kind_canon,
                    current_rank=None if is_free_lead else last_rank_canon,
                    current_size=0 if is_free_lead else last_size,
                    current_cards=None if is_free_lead else last_cards_canon,
                    last_player_rel=last_player_rel,
                    history_events=history_events,
                    first_finisher_rel=first_finisher_rel,
                )
                act_mat = encode_actions_vectorized(
                    hands[p],
                    lvl,
                    canon_actions,
                    pub_counts_rel,
                    None if is_free_lead else last_kind_canon,
                    last_player_rel=last_player_rel,
                )
                b_dist, b_mask, b_bombs = encode_belief_targets(p, lvl, hands)

                state_list.append(state_vec.astype(np.float16, copy=False))
                hist_list.append(hist_mat.astype(np.float16, copy=False))
                act_list.append(act_mat.astype(np.float16, copy=False))
                lengths_list.append(n_actions)
                target_list.append(int(target_idx))
                returns_list.append(reward_norm[p])
                b_dist_list.append(b_dist.astype(np.float16, copy=False))
                b_mask_list.append(b_mask.astype(np.uint8, copy=False))
                b_bombs_list.append(b_bombs.astype(np.uint8, copy=False))
                dec_mask_list.append(1 if n_actions > 1 else 0)
                pass_target_list.append(1 if act_is_pass else 0)
                free_lead_list.append(1 if is_free_lead else 0)
                hist_len_list.append(min(65535, len(history_events)))

        # Advance game state
        if act_is_pass:
            history_events.append(
                {
                    "player": p,
                    "kind": "PASS",
                    "rank": "PASS",
                    "cards": [],
                    "size": 0,
                    "is_free_lead": False,
                    "wilds_used": 0,
                    "remaining_after": int(rem_counts[p]),
                }
            )
        else:
            wilds_used = 0
            w_idx = c2i[wild_lbl]
            for c in cards:
                hands[p].remove(c)
                c_idx = c2i.get(c)
                if c_idx is None:
                    c_idx = c2i[normalize_card(c)]
                played_by_abs[p, c_idx] += 1.0
                if c_idx == w_idx:
                    wilds_used += 1
            rem_counts[p] -= len(cards)
            if rem_counts[p] == 0 and first_finisher_abs is None:
                first_finisher_abs = p
            last_kind_canon = cname
            last_rank_canon = inferred_r
            last_cards_canon = cards
            last_size = len(cards)
            last_player_abs = p
            last_play_eng = [
                kind_to_engine(cname),
                _rank_to_engine(inferred_r),
                [card_to_engine(c) for c in cards],
            ]
            history_events.append(
                {
                    "player": p,
                    "kind": cname,
                    "rank": inferred_r,
                    "cards": cards,
                    "size": len(cards),
                    "is_free_lead": is_free_lead,
                    "wilds_used": wilds_used,
                    "remaining_after": int(rem_counts[p]),
                }
            )

    num_steps = len(lengths_list)
    if num_steps == 0:
        return {"turns_seen": turns_seen, "num_steps": 0, "canonical_miss_count": canonical_miss_count, "arrays": None}

    arrays = {
        "state_feats": np.stack(state_list, axis=0),
        "history": np.stack(hist_list, axis=0),
        "flat_actions": np.concatenate(act_list, axis=0),
        "lengths": np.asarray(lengths_list, dtype=np.int64),
        "target_local_idx": np.asarray(target_list, dtype=np.int64),
        "returns": np.asarray(returns_list, dtype=np.float32),
        "belief_dist": np.stack(b_dist_list, axis=0),
        "belief_mask": np.stack(b_mask_list, axis=0),
        "belief_bombs": np.stack(b_bombs_list, axis=0),
        "decision_mask": np.asarray(dec_mask_list, dtype=np.uint8),
        "is_pass_target": np.asarray(pass_target_list, dtype=np.uint8),
        "is_free_lead": np.asarray(free_lead_list, dtype=np.uint8),
        "step_hist_len": np.asarray(hist_len_list, dtype=np.uint16),
        "domain_id": np.full(num_steps, domain_id, dtype=np.uint8),
    }
    return {
        "turns_seen": turns_seen,
        "num_steps": num_steps,
        "canonical_miss_count": canonical_miss_count,
        "arrays": arrays,
    }


def _extract_chunk(args: tuple[list[dict[str, Any]], str]) -> list[dict[str, Any]]:
    games, seat_filter = args
    return [_extract_single_game_v5(g, seat_filter) for g in games]


def _flush_shard(out_dir: Path, shard_idx: int, acc: dict[str, list[np.ndarray]]) -> dict[str, Any]:
    lengths = np.ascontiguousarray(np.concatenate(acc["lengths"], axis=0), dtype=np.int64)
    num_steps = int(lengths.shape[0])
    offsets = np.empty(num_steps + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    total_tokens = int(offsets[-1])

    shard_arrays = {
        "state_feats": np.ascontiguousarray(np.concatenate(acc["state_feats"], axis=0), dtype=np.float16),
        "history": np.ascontiguousarray(np.concatenate(acc["history"], axis=0), dtype=np.float16),
        "flat_actions": np.ascontiguousarray(np.concatenate(acc["flat_actions"], axis=0), dtype=np.float16),
        "offsets": offsets,
        "target_local_idx": np.ascontiguousarray(np.concatenate(acc["target_local_idx"], axis=0), dtype=np.int64),
        "returns": np.ascontiguousarray(np.concatenate(acc["returns"], axis=0), dtype=np.float32),
        "belief_dist": np.ascontiguousarray(np.concatenate(acc["belief_dist"], axis=0), dtype=np.float16),
        "belief_mask": np.ascontiguousarray(np.concatenate(acc["belief_mask"], axis=0), dtype=np.uint8),
        "belief_bombs": np.ascontiguousarray(np.concatenate(acc["belief_bombs"], axis=0), dtype=np.uint8),
        "decision_mask": np.ascontiguousarray(np.concatenate(acc["decision_mask"], axis=0), dtype=np.uint8),
        "is_pass_target": np.ascontiguousarray(np.concatenate(acc["is_pass_target"], axis=0), dtype=np.uint8),
        "is_free_lead": np.ascontiguousarray(np.concatenate(acc["is_free_lead"], axis=0), dtype=np.uint8),
        "step_hist_len": np.ascontiguousarray(np.concatenate(acc["step_hist_len"], axis=0), dtype=np.uint16),
        "domain_id": np.ascontiguousarray(np.concatenate(acc["domain_id"], axis=0), dtype=np.uint8),
    }

    filename = f"shard_{shard_idx:04d}.npz"
    dst = out_dir / filename
    _atomic_save_npz(dst, shard_arrays)
    gt64 = int((shard_arrays["step_hist_len"] > 64).sum())
    mc = int(shard_arrays["decision_mask"].sum())
    for lst in acc.values():
        lst.clear()

    return {
        "file": filename,
        "num_steps": num_steps,
        "num_action_tokens": total_tokens,
        "multi_choice_steps": mc,
        "gt64_steps": gt64,
        "file_size_bytes": int(dst.stat().st_size),
    }


def _extract_shards_impl(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    seat_filter: str,
    match_split: str | None,
    allow_blind: bool,
    eval_only: bool,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    max_games: int | None = None,
    num_workers: int = 8,
    shard_max_steps: int = 40000,
) -> dict[str, Any]:
    if seat_filter not in VALID_SEAT_FILTERS:
        raise ValueError(f"Invalid seat_filter={seat_filter!r}")
    dst_dir = Path(out_dir)
    game_iter = iter_canonical_games(
        Path(input_path),
        allow_blind=bool(allow_blind),
        manifest_path=Path(manifest_path),
        match_split=match_split,
    )

    games: list[dict[str, Any]] = []
    for g in game_iter:
        games.append(g)
        if max_games is not None and len(games) >= int(max_games):
            break

    dst_dir.mkdir(parents=True, exist_ok=True)
    acc: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "state_feats",
            "history",
            "flat_actions",
            "lengths",
            "target_local_idx",
            "returns",
            "belief_dist",
            "belief_mask",
            "belief_bombs",
            "decision_mask",
            "is_pass_target",
            "is_free_lead",
            "step_hist_len",
            "domain_id",
        )
    }

    shards_meta: list[dict[str, Any]] = []
    acc_steps = 0
    total_steps = 0
    total_tokens = 0
    total_mc = 0
    total_gt64 = 0
    total_misses = 0

    chunk_size = max(8, min(32, max(1, len(games) // max(1, num_workers * 4))))
    chunks = [(games[i : i + chunk_size], seat_filter) for i in range(0, len(games), chunk_size)]

    if num_workers <= 1 or len(chunks) <= 1:
        chunk_results = [_extract_chunk(ch) for ch in chunks]
    else:
        with ProcessPoolExecutor(max_workers=int(num_workers), initializer=_worker_init) as ex:
            chunk_results = list(ex.map(_extract_chunk, chunks))

    for res_list in chunk_results:
        for r in res_list:
            total_misses += int(r["canonical_miss_count"])
            arrs = r["arrays"]
            if arrs is None:
                continue
            for k in acc:
                acc[k].append(arrs[k])
            acc_steps += int(r["num_steps"])
            if acc_steps >= shard_max_steps:
                sm = _flush_shard(dst_dir, len(shards_meta), acc)
                shards_meta.append(sm)
                total_steps += sm["num_steps"]
                total_tokens += sm["num_action_tokens"]
                total_mc += sm["multi_choice_steps"]
                total_gt64 += sm["gt64_steps"]
                acc_steps = 0

    if acc_steps > 0:
        sm = _flush_shard(dst_dir, len(shards_meta), acc)
        shards_meta.append(sm)
        total_steps += sm["num_steps"]
        total_tokens += sm["num_action_tokens"]
        total_mc += sm["multi_choice_steps"]
        total_gt64 += sm["gt64_steps"]

    if total_misses != 0:
        raise RuntimeError(f"Non-zero canonical_miss_count={total_misses} while extracting {input_path}")

    manifest = {
        "manifest_schema": SHARDS_MANIFEST_SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "eval_only": bool(eval_only),
        "source_file": str(Path(input_path).name),
        "seat_filter": seat_filter,
        "match_split": match_split,
        "max_games": max_games,
        "num_games": len(games),
        "num_steps": total_steps,
        "num_action_tokens": total_tokens,
        "multi_choice_steps": total_mc,
        "gt64_steps": total_gt64,
        "canonical_miss_count": total_misses,
        "dims": {
            "state_dim": STATE_DIM,
            "history_len": HISTORY_LEN,
            "history_dim": HISTORY_DIM,
            "action_dim": ACTION_DIM,
            "belief_seats": BELIEF_SEATS,
            "belief_cats": BELIEF_CATS,
            "belief_bomb_dim": BELIEF_BOMB_DIM,
        },
        "shards": shards_meta,
    }
    _atomic_write_json(dst_dir / SHARDS_MANIFEST_FILENAME, manifest)
    return manifest


def extract_csr_shards_v5(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    seat_filter: str = "all_seats",
    match_split: str | None = None,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    max_games: int | None = None,
    num_workers: int = 8,
    shard_max_steps: int = 40000,
) -> dict[str, Any]:
    """Extract training/val CSR shards strictly forbidding blind leakage."""
    return _extract_shards_impl(
        input_path,
        out_dir,
        seat_filter=seat_filter,
        match_split=match_split,
        allow_blind=False,
        eval_only=False,
        manifest_path=manifest_path,
        max_games=max_games,
        num_workers=num_workers,
        shard_max_steps=shard_max_steps,
    )


def extract_eval_only_shards_v5(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    seat_filter: str = "human_seats",
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    num_workers: int = 8,
) -> dict[str, Any]:
    """Extract locked blind test sets STRICTLY for evaluation (manifest marked eval_only=True)."""
    return _extract_shards_impl(
        input_path,
        out_dir,
        seat_filter=seat_filter,
        match_split=None,
        allow_blind=True,
        eval_only=True,
        manifest_path=manifest_path,
        max_games=None,
        num_workers=num_workers,
        shard_max_steps=50000,
    )


@dataclass
class CSRBatchV5:
    state_feats: Tensor       # [B, 606 or 582]
    history: Tensor           # [B, 128, 42] or [B, 64, 38]
    flat_actions: Tensor      # [total_N, 144 or 128]
    offsets: Tensor           # [B + 1] int64
    lengths: Tensor           # [B] int64
    target_local_idx: Tensor  # [B] int64
    returns: Tensor           # [B] float32
    belief_dist: Tensor       # [B, 3, 16] float32
    belief_mask: Tensor       # [B, 16] float32
    belief_bombs: Tensor      # [B, 15 or 6] float32
    decision_mask: Tensor     # [B] uint8
    is_pass_target: Tensor    # [B] uint8
    is_free_lead: Tensor      # [B] uint8
    step_hist_len: Tensor     # [B] int64

    @property
    def num_steps(self) -> int:
        return int(self.lengths.shape[0])

    @property
    def num_action_tokens(self) -> int:
        return int(self.flat_actions.shape[0])


class CSRSupervisedDatasetV5:
    """Fast in-RAM / SSD shard streamer with optional zero-copy ``slice_v4=True`` for fair A/B."""

    def __init__(
        self,
        shard_dir: str | Path,
        *,
        for_training: bool = False,
        preload_ram: bool = True,
    ) -> None:
        self.shard_dir = Path(shard_dir)
        m_path = self.shard_dir / SHARDS_MANIFEST_FILENAME
        self.manifest: dict[str, Any] = json.loads(m_path.read_text(encoding="utf-8"))
        if for_training and bool(self.manifest.get("eval_only", False)):
            raise RuntimeError(f"Refusing to load eval_only shard dir {self.shard_dir} for training!")
        self.shard_files = [self.shard_dir / s["file"] for s in self.manifest["shards"]]
        self._cache: list[dict[str, np.ndarray]] | None = None
        if preload_ram:
            self._cache = []
            for sf in self.shard_files:
                with np.load(sf) as z:
                    self._cache.append({k: z[k] for k in z.files})

    def _load_shard(self, idx: int) -> dict[str, np.ndarray]:
        if self._cache is not None:
            return self._cache[idx]
        with np.load(self.shard_files[idx]) as z:
            return {k: z[k] for k in z.files}

    def iter_batches(
        self,
        *,
        max_action_tokens: int = 8192,
        max_steps_per_batch: int = 128,
        shuffle: bool = False,
        seed: int = 0,
        slice_v4: bool = False,
    ) -> Iterator[CSRBatchV5]:
        rng = np.random.default_rng(int(seed))
        shard_order = np.arange(len(self.shard_files))
        if shuffle:
            rng.shuffle(shard_order)

        for s_idx in shard_order:
            data = self._load_shard(int(s_idx))
            offsets = data["offsets"]
            num_steps = int(offsets.shape[0]) - 1
            if num_steps == 0:
                continue
            lengths = offsets[1:] - offsets[:-1]
            step_order = np.arange(num_steps, dtype=np.int64)
            if shuffle:
                rng.shuffle(step_order)

            cur_steps: list[int] = []
            cur_toks = 0

            def _emit(idxs: list[int]) -> CSRBatchV5:
                idx_arr = np.asarray(idxs, dtype=np.int64)
                st_np = data["state_feats"][idx_arr].astype(np.float32)
                hi_np = data["history"][idx_arr].astype(np.float32)
                bb_np = data["belief_bombs"][idx_arr].astype(np.float32)
                if slice_v4:
                    st_np = np.ascontiguousarray(st_np[:, :V4_STATE_DIM])
                    hi_np = np.ascontiguousarray(hi_np[:, -V4_HISTORY_LEN:, :V4_HISTORY_DIM])
                    bb_np = np.ascontiguousarray(bb_np[:, :V4_BELIEF_BOMB_DIM])

                act_chunks = []
                batch_lens = np.empty(len(idxs), dtype=np.int64)
                raw_acts = data["flat_actions"]
                for k, si in enumerate(idxs):
                    a0 = int(offsets[si])
                    a1 = int(offsets[si + 1])
                    batch_lens[k] = a1 - a0
                    chunk = raw_acts[a0:a1]
                    if slice_v4:
                        chunk = chunk[:, :V4_ACTION_DIM]
                    act_chunks.append(chunk)
                fa_np = np.ascontiguousarray(np.concatenate(act_chunks, axis=0), dtype=np.float32)

                b_off = np.empty(len(idxs) + 1, dtype=np.int64)
                b_off[0] = 0
                np.cumsum(batch_lens, out=b_off[1:])

                return CSRBatchV5(
                    state_feats=torch.from_numpy(st_np),
                    history=torch.from_numpy(hi_np),
                    flat_actions=torch.from_numpy(fa_np),
                    offsets=torch.from_numpy(b_off),
                    lengths=torch.from_numpy(batch_lens),
                    target_local_idx=torch.from_numpy(data["target_local_idx"][idx_arr].astype(np.int64)),
                    returns=torch.from_numpy(data["returns"][idx_arr].astype(np.float32)),
                    belief_dist=torch.from_numpy(data["belief_dist"][idx_arr].astype(np.float32)),
                    belief_mask=torch.from_numpy(data["belief_mask"][idx_arr].astype(np.float32)),
                    belief_bombs=torch.from_numpy(bb_np),
                    decision_mask=torch.from_numpy(data["decision_mask"][idx_arr].astype(np.uint8)),
                    is_pass_target=torch.from_numpy(data["is_pass_target"][idx_arr].astype(np.uint8)),
                    is_free_lead=torch.from_numpy(data["is_free_lead"][idx_arr].astype(np.uint8)),
                    step_hist_len=torch.from_numpy(data["step_hist_len"][idx_arr].astype(np.int64)),
                )

            for si_raw in step_order:
                si = int(si_raw)
                n_a = int(lengths[si])
                if cur_steps and (
                    cur_toks + n_a > max_action_tokens or len(cur_steps) >= max_steps_per_batch
                ):
                    yield _emit(cur_steps)
                    cur_steps = []
                    cur_toks = 0
                cur_steps.append(si)
                cur_toks += n_a

            if cur_steps:
                yield _emit(cur_steps)
