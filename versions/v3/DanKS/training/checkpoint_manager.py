"""Transactional versioned checkpoint & league-state manager for Kaggle cross-session resume."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import shutil
from typing import Any

import numpy as np
import torch

from DanKS.training.accelerator import cpu_state_dict
from DanKS.training.model import build_selector_from_checkpoint, selector_model_type
from DanKS.training.schema import (
    CANDIDATE_DIM,
    FEATURE_VERSION,
    HISTORY_EVENT_DIM,
    HISTORY_EVENT_SEMANTICS,
    HISTORY_LENGTH,
    HISTORY_PROTOCOL,
    STATE_DIM,
    STRUCTURED_TOPK,
    TEAM_BELIEF_PROTOCOL,
    TOPK,
)
from DanKS.training.training_state import (
    load_optimizer_training_state,
    save_optimizer_training_state,
    training_state_path,
)


SNAPSHOT_MANIFEST_SCHEMA = "danks_phase2_snapshot_manifest_v1"
POINTER_SCHEMA = "danks_phase2_snapshot_pointer_v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _model_config(model: torch.nn.Module) -> dict[str, int]:
    state_linear = model.state_encoder[0]
    candidate_linear = model.candidate_encoder[0]
    return {
        "hidden_dim": int(state_linear.out_features),
        "candidate_hidden_dim": int(candidate_linear.out_features),
    }


def _eager_module(module: torch.nn.Module) -> torch.nn.Module:
    return getattr(module, "_orig_mod", module)


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        saved = state["torch_cuda"]
        if len(saved) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(saved)


def build_selector_checkpoint_payload(
    model: torch.nn.Module,
    *,
    training_state_file: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw = _eager_module(model)
    payload: dict[str, Any] = {
        "model_state_dict": cpu_state_dict(raw),
        "state_dim": STATE_DIM,
        "candidate_dim": CANDIDATE_DIM,
        "feature_version": FEATURE_VERSION,
        "history_protocol": HISTORY_PROTOCOL,
        "history_event_semantics": HISTORY_EVENT_SEMANTICS,
        "history_length": HISTORY_LENGTH,
        "history_event_dim": HISTORY_EVENT_DIM,
        "team_belief_protocol": TEAM_BELIEF_PROTOCOL,
        "candidate_capacity": TOPK,
        "action_support": STRUCTURED_TOPK,
        "model_type": selector_model_type(raw),
        "model_config": _model_config(raw),
        "kind": "top10_ppo_phase2",
        "metadata": dict(metadata or {}),
    }
    if training_state_file is not None:
        payload["training_state_file"] = training_state_file
        payload["optimizer_continuity"] = "adamw_sidecar_v1"
    return payload


def verify_snapshot_dir(snapshot_dir: Path) -> dict[str, Any]:
    """Verify every file inside a versioned snapshot directory against its manifest."""
    snapshot_dir = Path(snapshot_dir).resolve(strict=True)
    manifest_path = snapshot_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"snapshot manifest missing: {manifest_path}")
    manifest = _load_json(manifest_path)
    if manifest.get("schema") != SNAPSHOT_MANIFEST_SCHEMA:
        raise ValueError(f"unsupported snapshot manifest schema: {manifest.get('schema')!r}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("snapshot manifest files map is empty")
    for rel, expected in files.items():
        target = (snapshot_dir / rel).resolve()
        if not target.is_relative_to(snapshot_dir) or not target.is_file():
            raise FileNotFoundError(f"snapshot member missing or escaped: {rel}")
        actual = _sha256_file(target)
        if actual != expected:
            raise ValueError(f"snapshot member SHA-256 mismatch: {rel}")
    return manifest


class SnapshotManager:
    """Publishes immutable versioned training snapshots with atomic latest/best pointers."""

    def __init__(self, root: str | Path, *, keep_last: int = 3) -> None:
        if keep_last < 1:
            raise ValueError("keep_last must be >= 1")
        self.root = Path(root)
        self.snapshots_root = self.root / "snapshots"
        self.keep_last = int(keep_last)
        self.snapshots_root.mkdir(parents=True, exist_ok=True)

    def save_snapshot(
        self,
        *,
        update: int,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        optimizer_config: dict[str, Any],
        session_state: dict[str, Any],
        league_state: dict[str, Any],
        metadata: dict[str, Any] | None = None,
        mark_best: bool = False,
        protected_updates: set[int] | None = None,
    ) -> Path:
        if update < 0:
            raise ValueError(f"update must be >= 0, got {update}")
        name = f"u{update:06d}"
        final_dir = self.snapshots_root / name
        if final_dir.exists():
            raise FileExistsError(f"refusing to overwrite existing snapshot: {final_dir}")

        tmp_dir = self.snapshots_root / f".{name}.{os.getpid()}.tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True)

        raw = _eager_module(model)
        model_type = selector_model_type(raw)
        model_cfg = _model_config(raw)
        model_path = tmp_dir / "model.pt"

        try:
            sidecar_path = save_optimizer_training_state(
                model_path,
                optimizer,
                model_type=model_type,
                model_config=model_cfg,
                optimizer_config=optimizer_config,
            )
            payload = build_selector_checkpoint_payload(
                raw,
                training_state_file=sidecar_path.name,
                metadata=dict(metadata or {}, update=update),
            )
            torch.save(payload, model_path)
            torch.save(capture_rng_state(), tmp_dir / "rng_state.pt")
            _atomic_write_json(tmp_dir / "session_state.json", dict(session_state, global_update=update))
            _atomic_write_json(tmp_dir / "league_state.json", dict(league_state))

            file_hashes = {
                p.name: _sha256_file(p)
                for p in sorted(tmp_dir.iterdir())
                if p.is_file() and p.name != "manifest.json"
            }
            manifest = {
                "schema": SNAPSHOT_MANIFEST_SCHEMA,
                "update": int(update),
                "model_type": model_type,
                "model_config": model_cfg,
                "files": file_hashes,
            }
            _atomic_write_json(tmp_dir / "manifest.json", manifest)
            tmp_dir.replace(final_dir)
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        verify_snapshot_dir(final_dir)
        manifest_sha = _sha256_file(final_dir / "manifest.json")
        pointer = {
            "schema": POINTER_SCHEMA,
            "update": int(update),
            "snapshot_rel": f"snapshots/{name}",
            "manifest_sha256": manifest_sha,
            "model_sha256": _sha256_file(final_dir / "model.pt"),
        }
        _atomic_write_json(self.root / "latest.json", pointer)
        if mark_best:
            _atomic_write_json(self.root / "best.json", pointer)
        self._prune(protected_updates=protected_updates or set())
        return final_dir

    def _prune(self, *, protected_updates: set[int]) -> None:
        keep_names: set[str] = set()
        for ptr_name in ("latest.json", "best.json"):
            ptr_path = self.root / ptr_name
            if ptr_path.is_file():
                rel = _load_json(ptr_path).get("snapshot_rel", "")
                keep_names.add(Path(rel).name)
        for upd in protected_updates:
            keep_names.add(f"u{int(upd):06d}")
        existing = sorted(
            p for p in self.snapshots_root.iterdir()
            if p.is_dir() and p.name.startswith("u") and (p / "manifest.json").is_file()
        )
        for p in existing[-self.keep_last :]:
            keep_names.add(p.name)
        for p in existing:
            if p.name not in keep_names:
                shutil.rmtree(p, ignore_errors=True)

    @staticmethod
    def resolve_snapshot_dir(resume_path: str | Path) -> Path:
        path = Path(resume_path).resolve(strict=True)
        if (path / "manifest.json").is_file():
            return path
        latest = path / "latest.json"
        if latest.is_file():
            ptr = _load_json(latest)
            snap = (path / ptr["snapshot_rel"]).resolve(strict=True)
            if not snap.is_relative_to(path):
                raise ValueError("snapshot pointer escapes root")
            if _sha256_file(snap / "manifest.json") != ptr["manifest_sha256"]:
                raise ValueError("snapshot manifest SHA-256 disagrees with latest.json")
            return snap
        raise FileNotFoundError(f"no manifest.json or latest.json under {path}")

    @classmethod
    def load_snapshot(
        cls,
        resume_path: str | Path,
        *,
        device: torch.device,
        optimizer_factory,
        expected_optimizer_config: dict[str, Any],
        allow_lr_override: bool = False,
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        snap_dir = cls.resolve_snapshot_dir(resume_path)
        manifest = verify_snapshot_dir(snap_dir)
        model_path = snap_dir / "model.pt"
        payload = torch.load(model_path, map_location="cpu", weights_only=True)
        model = build_selector_from_checkpoint(payload, device=device)
        optimizer = optimizer_factory(model)
        load_optimizer_training_state(
            model_path,
            payload,
            optimizer,
            expected_model_type=selector_model_type(model),
            expected_model_config=_model_config(model),
            expected_optimizer_config=expected_optimizer_config,
            allow_lr_override=allow_lr_override,
        )
        if restore_rng and (snap_dir / "rng_state.pt").is_file():
            rng_state = torch.load(snap_dir / "rng_state.pt", map_location="cpu", weights_only=False)
            restore_rng_state(rng_state)
        session_state = _load_json(snap_dir / "session_state.json")
        league_state = _load_json(snap_dir / "league_state.json")
        return {
            "snapshot_dir": snap_dir,
            "manifest": manifest,
            "model": model,
            "optimizer": optimizer,
            "session_state": session_state,
            "league_state": league_state,
            "model_payload": payload,
        }
