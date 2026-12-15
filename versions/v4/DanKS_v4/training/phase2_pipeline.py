"""Resumable Colab NVIDIA L4 end-to-end Phase 2 supervised training & evaluation pipeline.

Stages:
  1. ``extract``: Zero-leakage CSR shard extraction (KSCB train/val/winner + Tencent human/clean-winner).
  2. ``kscb_pretrain``: Fresh random-init ``DanKSv4Net`` pretraining on KSCB (zero RL / v3 heritage).
  3. ``hco_room_avg``: Anti-overfit Tencent ``human_seats`` fine-tune (L2-SP anchor + label smoothing +
     val NLL early stop) -> Platt ``T*`` calibration & policy-head baking -> ``v4_hco_room_avg_deploy.pt``.
  4. ``hco_winner``: Balanced KSCB ``winner_seats`` + Tencent ``clean_winner_human`` fine-tune ->
     Platt ``T*`` calibration & baking -> ``v4_hco_winner_deploy.pt``.
  5. ``bc_init``: Full-legal-action RL warm-start (warm ``BeliefHead`` + fresh disjoint ``OracleCritic``)
     saved as full ``v4_bc_init.pt`` + deploy-stripped ``v4_bc_deploy.pt``.
  6. ``eval``: Dual-metric evaluation on BOTH locked ``room_blind_test_47.jsonl`` and
     ``room_blind_test_100.jsonl`` + 9-case canary suite for all three Phase 2 models ->
     atomic ``phase2_scorecard.json`` + optional Google Drive sync.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

_THIS_FILE = Path(__file__).resolve()
_V4_ROOT = _THIS_FILE.parents[2]
_REPO_ROOT = _THIS_FILE.parents[4]
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v4.core.schema import SCHEMA_VERSION  # noqa: E402
from DanKS_v4.model.network import (  # noqa: E402
    DanKSv4Net,
    ModelConfig,
    load_deploy_checkpoint,
)
from DanKS_v4.rl.watchdog import (  # noqa: E402
    AtomicCheckpointManager,
    _atomic_save_json,
    _atomic_save_torch,
    _atomic_sync_file,
    _sanitize_for_weights_only,
)
from DanKS_v4.training.bc_dataset import (  # noqa: E402
    BalancedCSRDataset,
    CSRSupervisedDataset,
    SHARDS_MANIFEST_FILENAME,
    extract_csr_shards,
    extract_csr_shards_multi_split,
    filter_csr_shards_by_positive_return,
)
from DanKS_v4.training.supervised_trainer import (  # noqa: E402
    SupervisedConfig,
    SupervisedTrainer,
    bake_temperature_into_policy_head,
    calibrate_temperature_platt,
    evaluate_blind_dataset,
    evaluate_canary_9,
)

FULL_TRAIN_CHECKPOINT_FORMAT: str = "danks_v4_full_train_v1"
DEFAULT_DATA_DIR: Path = _V4_ROOT / "data_clean"
VALID_STAGES: tuple[str, ...] = (
    "extract",
    "kscb_pretrain",
    "hco_room_avg",
    "hco_winner",
    "bc_init",
    "eval",
    "all",
)


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def save_full_checkpoint(
    model: DanKSv4Net,
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically save a full training checkpoint (including BeliefHead & OracleCritic)."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    state_dict = {
        k: v.detach().to(device="cpu").contiguous().clone()
        for k, v in raw_model.state_dict().items()
    }
    payload: dict[str, Any] = {
        "checkpoint_format": FULL_TRAIN_CHECKPOINT_FORMAT,
        "schema_version": raw_model.config.schema_version,
        "deploy_only": bool(raw_model.deploy_only),
        "config": raw_model.config.to_dict(),
        "state_dict": state_dict,
        "metadata": _sanitize_for_weights_only(dict(metadata or {})),
    }
    _atomic_save_torch(dst, payload)
    return {
        "path": str(dst),
        "num_params": int(sum(t.numel() for t in state_dict.values())),
        "num_tensors": len(state_dict),
        "file_size_bytes": int(dst.stat().st_size),
    }


def load_full_checkpoint(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[DanKSv4Net, dict[str, Any]]:
    """Load a full training checkpoint safely via ``torch.load(..., weights_only=True)``."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Full checkpoint must be a mapping, got {type(payload).__name__}")
    fmt = payload.get("checkpoint_format")
    if fmt != FULL_TRAIN_CHECKPOINT_FORMAT:
        raise ValueError(
            f"Unsupported full checkpoint format: {fmt!r} (expected {FULL_TRAIN_CHECKPOINT_FORMAT!r})"
        )
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Full checkpoint schema_version mismatch: {payload.get('schema_version')!r}"
        )
    config = ModelConfig.from_dict(payload["config"])
    deploy_only = bool(payload.get("deploy_only", False))
    model = DanKSv4Net(config, deploy_only=deploy_only).to(map_location)
    model.load_state_dict(dict(payload["state_dict"]), strict=True)
    model.assert_oracle_disjoint()
    meta = dict(payload.get("metadata") or {})
    return model, meta


def _sync_if_drive(local_file: Path, drive_dir: Path | None, rel_path: str | Path) -> None:
    if drive_dir is None:
        return
    dst = drive_dir / rel_path
    _atomic_sync_file(local_file, dst)


def _ensure_local_from_drive(
    local_file: Path,
    drive_dir: Path | None,
    rel_path: str | Path,
) -> bool:
    """Ensure ``local_file`` exists on local SSD, pulling atomically from Drive on Colab resume."""
    if local_file.is_file():
        return True
    if drive_dir is not None:
        remote = drive_dir / rel_path
        if remote.is_file():
            _atomic_sync_file(remote, local_file)
            return True
    return False


def _assert_shard_manifest_matches(
    manifest: Mapping[str, Any],
    *,
    expected_max_games: int | None,
    smoke: bool,
    shard_name: str,
) -> None:
    actual = manifest.get("max_games")
    if actual != expected_max_games:
        raise ValueError(
            f"Refusing to resume shard {shard_name!r}: existing shards_manifest.json has "
            f"max_games={actual!r}, but current run (smoke={bool(smoke)}) expects "
            f"max_games={expected_max_games!r}. Do not mix --smoke and full --resume "
            f"in the same --work-dir/--drive-dir."
        )


def _assert_export_smoke_matches(
    meta: Mapping[str, Any],
    *,
    expected_smoke: bool,
    artifact_path: Path,
) -> None:
    actual_smoke = bool(meta.get("smoke", False))
    if actual_smoke != bool(expected_smoke):
        raise ValueError(
            f"Refusing to reuse/resume {artifact_path.name}: checkpoint metadata has "
            f"smoke={actual_smoke!r}, but current run has smoke={bool(expected_smoke)!r}. "
            f"Do not mix --smoke and full --resume in the same --work-dir/--drive-dir."
        )


def _stage_extract(
    *,
    data_dir: Path,
    manifest_path: Path,
    shards_root: Path,
    smoke: bool,
    num_workers: int,
    resume: bool,
) -> dict[str, Any]:
    kscb_path = data_dir / "kscb_clean.jsonl.gz"
    tc_train_path = data_dir / "tencent_room_train.jsonl"
    tc_val_path = data_dir / "tencent_room_val.jsonl"

    workers = 1 if smoke else max(1, int(num_workers))
    max_games = 4 if smoke else None
    shard_max_steps = 4000 if smoke else 40000

    summary: dict[str, Any] = {}

    # 1. KSCB train + val extracted in ONE zero-leakage streaming pass (saves 2x gzip + Moves replay!).
    kscb_train_dir = shards_root / "kscb_train_all"
    kscb_val_dir = shards_root / "kscb_val_all"
    kscb_win_dir = shards_root / "kscb_train_winner"

    pending_kscb_splits: dict[str, Path] = {}
    if not (resume and (kscb_train_dir / SHARDS_MANIFEST_FILENAME).is_file()):
        pending_kscb_splits["train"] = kscb_train_dir
    else:
        m_kt = json.loads(
            (kscb_train_dir / SHARDS_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        _assert_shard_manifest_matches(
            m_kt, expected_max_games=max_games, smoke=smoke, shard_name="kscb_train_all"
        )
        summary["kscb_train_all"] = m_kt
    if not (resume and (kscb_val_dir / SHARDS_MANIFEST_FILENAME).is_file()):
        pending_kscb_splits["val"] = kscb_val_dir
    else:
        m_kv = json.loads(
            (kscb_val_dir / SHARDS_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        _assert_shard_manifest_matches(
            m_kv, expected_max_games=max_games, smoke=smoke, shard_name="kscb_val_all"
        )
        summary["kscb_val_all"] = m_kv

    if pending_kscb_splits:
        t0 = time.perf_counter()
        kscb_manifests = extract_csr_shards_multi_split(
            kscb_path,
            pending_kscb_splits,
            seat_filter="all_seats",
            manifest_path=manifest_path,
            max_games_per_split=max_games,
            num_workers=workers,
            shard_max_steps=shard_max_steps,
        )
        elapsed = round(time.perf_counter() - t0, 3)
        if "train" in kscb_manifests:
            kscb_manifests["train"]["elapsed_sec"] = elapsed
            summary["kscb_train_all"] = kscb_manifests["train"]
        if "val" in kscb_manifests:
            kscb_manifests["val"]["elapsed_sec"] = elapsed
            summary["kscb_val_all"] = kscb_manifests["val"]

    # Derive kscb_train_winner bit-identically from kscb_train_all (returns > 0 <=> bean_mult > 0).
    if resume and (kscb_win_dir / SHARDS_MANIFEST_FILENAME).is_file():
        m_kw = json.loads(
            (kscb_win_dir / SHARDS_MANIFEST_FILENAME).read_text(encoding="utf-8")
        )
        _assert_shard_manifest_matches(
            m_kw, expected_max_games=max_games, smoke=smoke, shard_name="kscb_train_winner"
        )
        summary["kscb_train_winner"] = m_kw
    else:
        t0 = time.perf_counter()
        win_info = filter_csr_shards_by_positive_return(
            kscb_train_dir,
            kscb_win_dir,
            shard_max_steps=shard_max_steps,
        )
        win_info["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        summary["kscb_train_winner"] = win_info

    # 2. Tencent train/val human & clean_winner_human shards.
    tc_specs: list[tuple[str, Path, str]] = [
        ("tencent_train_human", tc_train_path, "human_seats"),
        ("tencent_val_human", tc_val_path, "human_seats"),
        ("tencent_train_clean_winner", tc_train_path, "clean_winner_human"),
        ("tencent_val_clean_winner", tc_val_path, "clean_winner_human"),
    ]
    for name, src_path, seat_filter in tc_specs:
        out_dir = shards_root / name
        m_file = out_dir / SHARDS_MANIFEST_FILENAME
        if resume and m_file.is_file():
            m_tc = json.loads(m_file.read_text(encoding="utf-8"))
            _assert_shard_manifest_matches(
                m_tc, expected_max_games=max_games, smoke=smoke, shard_name=name
            )
            summary[name] = m_tc
            continue
        t0 = time.perf_counter()
        info = extract_csr_shards(
            src_path,
            out_dir,
            seat_filter=seat_filter,
            match_split=None,
            manifest_path=manifest_path,
            max_games=max_games,
            num_workers=workers,
            shard_max_steps=shard_max_steps,
        )
        info["elapsed_sec"] = round(time.perf_counter() - t0, 3)
        summary[name] = info
    return summary


def _stage_kscb_pretrain(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    shards_root: Path,
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
    max_action_tokens: int,
    max_steps_per_batch: int,
    seed: int,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    export_rel = Path("exports") / "v4_kscb_pretrain.pt"
    export_path = work_dir / export_rel
    if resume and _ensure_local_from_drive(export_path, drive_dir, export_rel):
        _, meta = load_full_checkpoint(export_path, map_location="cpu")
        _assert_export_smoke_matches(meta, expected_smoke=smoke, artifact_path=export_path)
        return {"skipped_existing": True, "export_path": str(export_path), "metadata": meta}

    _set_global_seed(seed)
    train_ds = CSRSupervisedDataset(shards_root / "kscb_train_all")
    val_ds = CSRSupervisedDataset(shards_root / "kscb_val_all")

    model = DanKSv4Net(ModelConfig(), deploy_only=False)
    cfg = SupervisedConfig(
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps_per_batch,
        lr=2.5e-4,
        weight_decay=1e-2,
        label_smoothing=0.0,
        logit_l2_coef=1e-4,
        anchor_l2_coef=0.0,
        belief_coef=0.15,
        v_pub_coef=0.25,
        detach_v_pub=True,
        max_grad_norm=1.0,
        epochs=1 if smoke else 12,
        early_stop_patience=3,
        seed=seed,
    )
    ckpt_mgr = AtomicCheckpointManager(
        local_dir=work_dir / "ckpts" / "kscb_pretrain",
        remote_dir=(drive_dir / "ckpts" / "kscb_pretrain") if drive_dir is not None else None,
        min_delta=cfg.min_delta,
    )
    trainer = SupervisedTrainer(model, cfg, device=device)
    fit_info = trainer.fit(
        train_ds,
        val_ds,
        ckpt_manager=ckpt_mgr,
        resume=resume,
        max_batches_per_epoch=2 if smoke else None,
        max_val_batches=2 if smoke else None,
        run_metadata={"smoke": bool(smoke), "stage": "kscb_pretrain"},
    )
    final_val = trainer.evaluate_dataset(val_ds, max_batches=2 if smoke else None)

    meta = {
        "stage": "kscb_pretrain",
        "smoke": bool(smoke),
        "config": cfg.to_dict(),
        "best_val_nll": fit_info["best_val_nll"],
        "best_epoch": fit_info["best_epoch"],
        "global_step": fit_info["global_step"],
        "val_metrics": final_val,
    }
    save_info = save_full_checkpoint(model, export_path, metadata=meta)
    _sync_if_drive(export_path, drive_dir, export_rel)
    return {
        "skipped_existing": False,
        "export_path": str(export_path),
        "save_info": save_info,
        "fit": fit_info,
        "val_metrics": final_val,
    }


def _stage_hco_room_avg(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    shards_root: Path,
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
    max_action_tokens: int,
    max_steps_per_batch: int,
    seed: int,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    export_rel = Path("exports") / "v4_hco_room_avg_deploy.pt"
    export_path = work_dir / export_rel
    if resume and _ensure_local_from_drive(export_path, drive_dir, export_rel):
        _, meta = load_deploy_checkpoint(export_path, map_location="cpu")
        _assert_export_smoke_matches(meta, expected_smoke=smoke, artifact_path=export_path)
        return {"skipped_existing": True, "export_path": str(export_path), "metadata": meta}

    pretrain_rel = Path("exports") / "v4_kscb_pretrain.pt"
    pretrain_path = work_dir / pretrain_rel
    if not _ensure_local_from_drive(pretrain_path, drive_dir, pretrain_rel):
        raise FileNotFoundError(
            f"kscb_pretrain checkpoint missing: {pretrain_path}. Run --stage kscb_pretrain first."
        )

    _set_global_seed(seed + 101)
    model, pretrain_meta = load_full_checkpoint(pretrain_path, map_location=device)
    if "smoke" in pretrain_meta:
        _assert_export_smoke_matches(
            pretrain_meta, expected_smoke=smoke, artifact_path=pretrain_path
        )
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_ds = CSRSupervisedDataset(shards_root / "tencent_train_human")
    val_ds = CSRSupervisedDataset(shards_root / "tencent_val_human")

    cfg = SupervisedConfig(
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps_per_batch,
        lr=3e-5,
        weight_decay=1e-2,
        label_smoothing=0.03,
        logit_l2_coef=1e-4,
        anchor_l2_coef=1e-3,
        belief_coef=0.15,
        v_pub_coef=0.25,
        detach_v_pub=True,
        max_grad_norm=1.0,
        epochs=1 if smoke else 20,
        early_stop_patience=4,
        seed=seed + 101,
    )
    ckpt_mgr = AtomicCheckpointManager(
        local_dir=work_dir / "ckpts" / "hco_room_avg",
        remote_dir=(drive_dir / "ckpts" / "hco_room_avg") if drive_dir is not None else None,
        min_delta=cfg.min_delta,
    )
    trainer = SupervisedTrainer(model, cfg, device=device, anchor_state_dict=anchor_sd)
    fit_info = trainer.fit(
        train_ds,
        val_ds,
        ckpt_manager=ckpt_mgr,
        resume=resume,
        max_batches_per_epoch=2 if smoke else None,
        max_val_batches=2 if smoke else None,
        run_metadata={"smoke": bool(smoke), "stage": "hco_room_avg"},
    )

    platt = calibrate_temperature_platt(
        model,
        val_ds,
        device=device,
        max_action_tokens=max_action_tokens,
        max_steps=max_steps_per_batch,
    )
    bake_temperature_into_policy_head(model, platt["temperature"])
    post_cal_val = trainer.evaluate_dataset(val_ds, max_batches=2 if smoke else None)

    meta = {
        "stage": "hco_room_avg",
        "smoke": bool(smoke),
        "model_role": "v4-HCO-RoomAvg",
        "source_pretrain": str(pretrain_path.name),
        "config": cfg.to_dict(),
        "best_val_nll_pre_platt": fit_info["best_val_nll"],
        "best_epoch": fit_info["best_epoch"],
        "platt_calibration": platt,
        "val_metrics_post_platt": post_cal_val,
    }
    deploy_info = model.export_deploy_checkpoint(export_path, metadata=meta)
    _sync_if_drive(export_path, drive_dir, export_rel)
    return {
        "skipped_existing": False,
        "export_path": str(export_path),
        "deploy_info": deploy_info,
        "fit": fit_info,
        "platt_calibration": platt,
        "val_metrics_post_platt": post_cal_val,
    }


def _stage_hco_winner(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    shards_root: Path,
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
    max_action_tokens: int,
    max_steps_per_batch: int,
    seed: int,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    export_rel = Path("exports") / "v4_hco_winner_deploy.pt"
    export_path = work_dir / export_rel
    if resume and _ensure_local_from_drive(export_path, drive_dir, export_rel):
        _, meta = load_deploy_checkpoint(export_path, map_location="cpu")
        _assert_export_smoke_matches(meta, expected_smoke=smoke, artifact_path=export_path)
        return {"skipped_existing": True, "export_path": str(export_path), "metadata": meta}

    pretrain_rel = Path("exports") / "v4_kscb_pretrain.pt"
    pretrain_path = work_dir / pretrain_rel
    if not _ensure_local_from_drive(pretrain_path, drive_dir, pretrain_rel):
        raise FileNotFoundError(
            f"kscb_pretrain checkpoint missing: {pretrain_path}. Run --stage kscb_pretrain first."
        )

    _set_global_seed(seed + 202)
    model, pretrain_meta = load_full_checkpoint(pretrain_path, map_location=device)
    if "smoke" in pretrain_meta:
        _assert_export_smoke_matches(
            pretrain_meta, expected_smoke=smoke, artifact_path=pretrain_path
        )
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    tc_win_ds = CSRSupervisedDataset(shards_root / "tencent_train_clean_winner")
    kscb_win_ds = CSRSupervisedDataset(shards_root / "kscb_train_winner")
    train_ds = BalancedCSRDataset(
        primary=tc_win_ds,
        secondary=kscb_win_ds,
        secondary_to_primary_ratio=1.0,
    )
    val_ds = CSRSupervisedDataset(shards_root / "tencent_val_clean_winner")

    cfg = SupervisedConfig(
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps_per_batch,
        lr=3e-5,
        weight_decay=1e-2,
        label_smoothing=0.02,
        logit_l2_coef=1e-4,
        anchor_l2_coef=1e-3,
        belief_coef=0.15,
        v_pub_coef=0.25,
        detach_v_pub=True,
        max_grad_norm=1.0,
        epochs=1 if smoke else 16,
        early_stop_patience=4,
        seed=seed + 202,
    )
    ckpt_mgr = AtomicCheckpointManager(
        local_dir=work_dir / "ckpts" / "hco_winner",
        remote_dir=(drive_dir / "ckpts" / "hco_winner") if drive_dir is not None else None,
        min_delta=cfg.min_delta,
    )
    trainer = SupervisedTrainer(model, cfg, device=device, anchor_state_dict=anchor_sd)
    fit_info = trainer.fit(
        train_ds,
        val_ds,
        ckpt_manager=ckpt_mgr,
        resume=resume,
        max_batches_per_epoch=2 if smoke else None,
        max_val_batches=2 if smoke else None,
        run_metadata={"smoke": bool(smoke), "stage": "hco_winner"},
    )

    platt = calibrate_temperature_platt(
        model,
        val_ds,
        device=device,
        max_action_tokens=max_action_tokens,
        max_steps=max_steps_per_batch,
    )
    bake_temperature_into_policy_head(model, platt["temperature"])
    post_cal_val = trainer.evaluate_dataset(val_ds, max_batches=2 if smoke else None)

    meta = {
        "stage": "hco_winner",
        "smoke": bool(smoke),
        "model_role": "v4-HCO-Winner",
        "source_pretrain": str(pretrain_path.name),
        "config": cfg.to_dict(),
        "best_val_nll_pre_platt": fit_info["best_val_nll"],
        "best_epoch": fit_info["best_epoch"],
        "platt_calibration": platt,
        "val_metrics_post_platt": post_cal_val,
    }
    deploy_info = model.export_deploy_checkpoint(export_path, metadata=meta)
    _sync_if_drive(export_path, drive_dir, export_rel)
    return {
        "skipped_existing": False,
        "export_path": str(export_path),
        "deploy_info": deploy_info,
        "fit": fit_info,
        "platt_calibration": platt,
        "val_metrics_post_platt": post_cal_val,
    }


def _stage_bc_init(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    shards_root: Path,
    device: torch.device,
    use_amp: bool,
    amp_dtype: str,
    max_action_tokens: int,
    max_steps_per_batch: int,
    seed: int,
    smoke: bool,
    resume: bool,
) -> dict[str, Any]:
    full_rel = Path("exports") / "v4_bc_init.pt"
    deploy_rel = Path("exports") / "v4_bc_deploy.pt"
    full_path = work_dir / full_rel
    deploy_path = work_dir / deploy_rel

    if (
        resume
        and _ensure_local_from_drive(full_path, drive_dir, full_rel)
        and _ensure_local_from_drive(deploy_path, drive_dir, deploy_rel)
    ):
        _, meta = load_full_checkpoint(full_path, map_location="cpu")
        _assert_export_smoke_matches(meta, expected_smoke=smoke, artifact_path=full_path)
        _, dep_meta = load_deploy_checkpoint(deploy_path, map_location="cpu")
        _assert_export_smoke_matches(dep_meta, expected_smoke=smoke, artifact_path=deploy_path)
        return {
            "skipped_existing": True,
            "full_path": str(full_path),
            "deploy_path": str(deploy_path),
            "metadata": meta,
        }

    pretrain_rel = Path("exports") / "v4_kscb_pretrain.pt"
    pretrain_path = work_dir / pretrain_rel
    if not _ensure_local_from_drive(pretrain_path, drive_dir, pretrain_rel):
        raise FileNotFoundError(
            f"kscb_pretrain checkpoint missing: {pretrain_path}. Run --stage kscb_pretrain first."
        )

    _set_global_seed(seed + 303)
    model, pretrain_meta = load_full_checkpoint(pretrain_path, map_location=device)
    if "smoke" in pretrain_meta:
        _assert_export_smoke_matches(
            pretrain_meta, expected_smoke=smoke, artifact_path=pretrain_path
        )
    anchor_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Snapshot fresh disjoint OracleCritic weights to verify they stay untouched.
    oracle_before = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.startswith("oracle_critic.")
    }

    tc_human_ds = CSRSupervisedDataset(shards_root / "tencent_train_human")
    kscb_all_ds = CSRSupervisedDataset(shards_root / "kscb_train_all")
    train_ds = BalancedCSRDataset(
        primary=tc_human_ds,
        secondary=kscb_all_ds,
        secondary_to_primary_ratio=2.0,
    )
    val_ds = CSRSupervisedDataset(shards_root / "tencent_val_human")

    cfg = SupervisedConfig(
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        max_action_tokens=max_action_tokens,
        max_steps_per_batch=max_steps_per_batch,
        lr=3e-5,
        weight_decay=1e-2,
        label_smoothing=0.0,
        logit_l2_coef=1e-4,
        anchor_l2_coef=2e-3,
        belief_coef=0.20,
        v_pub_coef=0.25,
        detach_v_pub=True,
        max_grad_norm=1.0,
        epochs=1 if smoke else 10,
        early_stop_patience=3,
        seed=seed + 303,
    )
    ckpt_mgr = AtomicCheckpointManager(
        local_dir=work_dir / "ckpts" / "bc_init",
        remote_dir=(drive_dir / "ckpts" / "bc_init") if drive_dir is not None else None,
        min_delta=cfg.min_delta,
    )
    trainer = SupervisedTrainer(model, cfg, device=device, anchor_state_dict=anchor_sd)
    fit_info = trainer.fit(
        train_ds,
        val_ds,
        ckpt_manager=ckpt_mgr,
        resume=resume,
        max_batches_per_epoch=2 if smoke else None,
        max_val_batches=2 if smoke else None,
        run_metadata={"smoke": bool(smoke), "stage": "bc_init"},
    )
    val_metrics = trainer.evaluate_dataset(val_ds, max_batches=2 if smoke else None)

    # Verify OracleCritic remained 100% bit-identical (fresh for Phase 2.5 RL).
    cur_sd = model.state_dict()
    for k, orig_t in oracle_before.items():
        if not torch.equal(cur_sd[k].detach().cpu(), orig_t):
            raise AssertionError(f"OracleCritic weight {k} mutated during supervised BC init!")

    meta = {
        "stage": "bc_init",
        "smoke": bool(smoke),
        "model_role": "v4-BC-Init",
        "source_pretrain": str(pretrain_path.name),
        "config": cfg.to_dict(),
        "best_val_nll": fit_info["best_val_nll"],
        "best_epoch": fit_info["best_epoch"],
        "val_metrics": val_metrics,
        "oracle_critic_fresh_verified": True,
    }
    full_info = save_full_checkpoint(model, full_path, metadata=meta)
    deploy_info = model.export_deploy_checkpoint(deploy_path, metadata=meta)
    _sync_if_drive(full_path, drive_dir, full_rel)
    _sync_if_drive(deploy_path, drive_dir, deploy_rel)
    return {
        "skipped_existing": False,
        "full_path": str(full_path),
        "deploy_path": str(deploy_path),
        "full_info": full_info,
        "deploy_info": deploy_info,
        "fit": fit_info,
        "val_metrics": val_metrics,
    }


def _stage_eval(
    *,
    work_dir: Path,
    drive_dir: Path | None,
    data_dir: Path,
    manifest_path: Path,
    canary_path: Path,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    blind_47_path = data_dir / "room_blind_test_47.jsonl"
    blind_100_path = data_dir / "room_blind_test_100.jsonl"
    eval_max_games = 3 if smoke else None

    model_specs: list[tuple[str, str]] = [
        ("v4_hco_room_avg", "v4_hco_room_avg_deploy.pt"),
        ("v4_hco_winner", "v4_hco_winner_deploy.pt"),
        ("v4_bc_deploy", "v4_bc_deploy.pt"),
    ]

    models_report: dict[str, Any] = {}
    for model_name, fname in model_specs:
        rel = Path("exports") / fname
        local_ckpt = work_dir / rel
        if not _ensure_local_from_drive(local_ckpt, drive_dir, rel):
            raise FileNotFoundError(
                f"Deploy checkpoint missing for eval: {local_ckpt}. Run training stages first."
            )
        model, ckpt_meta = load_deploy_checkpoint(local_ckpt, map_location=device)
        t0 = time.perf_counter()
        res_47 = evaluate_blind_dataset(
            model,
            blind_47_path,
            device=device,
            max_games=eval_max_games,
            seat_filter="human_seats",
            manifest_path=manifest_path,
        )
        res_100 = evaluate_blind_dataset(
            model,
            blind_100_path,
            device=device,
            max_games=eval_max_games,
            seat_filter="human_seats",
            manifest_path=manifest_path,
        )
        res_canary = evaluate_canary_9(
            model,
            canary_path=canary_path,
            device=device,
        )
        models_report[model_name] = {
            "checkpoint": str(local_ckpt),
            "deploy_metadata": ckpt_meta,
            "blind_47": res_47,
            "blind_100": res_100,
            "canary_9": res_canary,
            "eval_elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    scorecard: dict[str, Any] = {
        "schema": "danks_v4_phase2_scorecard_v1",
        "schema_version": SCHEMA_VERSION,
        "smoke": bool(smoke),
        "device": str(device),
        "blind_47_path": str(blind_47_path),
        "blind_100_path": str(blind_100_path),
        "canary_path": str(canary_path),
        "models": models_report,
    }
    scorecard_path = work_dir / "phase2_scorecard.json"
    _atomic_save_json(scorecard_path, scorecard)
    _sync_if_drive(scorecard_path, drive_dir, "phase2_scorecard.json")
    return scorecard


def run_phase2_pipeline(
    *,
    work_dir: str | Path,
    drive_dir: str | Path | None = None,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    manifest_path: str | Path | None = None,
    canary_path: str | Path | None = None,
    stage: str = "all",
    smoke: bool = False,
    amp_dtype: str = "bfloat16",
    use_amp: bool = True,
    device: str = "auto",
    max_action_tokens: int = 32768,
    max_steps_per_batch: int = 512,
    num_workers: int = 4,
    seed: int = 20261206,
    resume: bool = False,
) -> dict[str, Any]:
    """Execute one or all Phase 2 stages with local SSD caching and atomic Drive sync."""
    if stage not in VALID_STAGES:
        raise ValueError(f"Invalid stage={stage!r}; expected one of {VALID_STAGES}")

    w_dir = Path(work_dir)
    w_dir.mkdir(parents=True, exist_ok=True)
    d_dir = Path(drive_dir) if drive_dir is not None else None
    if d_dir is not None:
        d_dir.mkdir(parents=True, exist_ok=True)

    dt_dir = Path(data_dir)
    m_path = Path(manifest_path) if manifest_path is not None else (dt_dir / "data_manifest.json")
    c_path = Path(canary_path) if canary_path is not None else (dt_dir / "canary_9_cases.json")
    shards_root = w_dir / "shards"
    target_device = _resolve_device(device)

    stages_to_run = (
        ("extract", "kscb_pretrain", "hco_room_avg", "hco_winner", "bc_init", "eval")
        if stage == "all"
        else (stage,)
    )

    results: dict[str, Any] = {
        "work_dir": str(w_dir),
        "drive_dir": None if d_dir is None else str(d_dir),
        "device": str(target_device),
        "smoke": bool(smoke),
        "stages": {},
    }

    for st in stages_to_run:
        if st == "extract":
            results["stages"][st] = _stage_extract(
                data_dir=dt_dir,
                manifest_path=m_path,
                shards_root=shards_root,
                smoke=smoke,
                num_workers=num_workers,
                resume=resume,
            )
        elif st == "kscb_pretrain":
            results["stages"][st] = _stage_kscb_pretrain(
                work_dir=w_dir,
                drive_dir=d_dir,
                shards_root=shards_root,
                device=target_device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_action_tokens=max_action_tokens,
                max_steps_per_batch=max_steps_per_batch,
                seed=seed,
                smoke=smoke,
                resume=resume,
            )
        elif st == "hco_room_avg":
            results["stages"][st] = _stage_hco_room_avg(
                work_dir=w_dir,
                drive_dir=d_dir,
                shards_root=shards_root,
                device=target_device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_action_tokens=max_action_tokens,
                max_steps_per_batch=max_steps_per_batch,
                seed=seed,
                smoke=smoke,
                resume=resume,
            )
        elif st == "hco_winner":
            results["stages"][st] = _stage_hco_winner(
                work_dir=w_dir,
                drive_dir=d_dir,
                shards_root=shards_root,
                device=target_device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_action_tokens=max_action_tokens,
                max_steps_per_batch=max_steps_per_batch,
                seed=seed,
                smoke=smoke,
                resume=resume,
            )
        elif st == "bc_init":
            results["stages"][st] = _stage_bc_init(
                work_dir=w_dir,
                drive_dir=d_dir,
                shards_root=shards_root,
                device=target_device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                max_action_tokens=max_action_tokens,
                max_steps_per_batch=max_steps_per_batch,
                seed=seed,
                smoke=smoke,
                resume=resume,
            )
        elif st == "eval":
            results["stages"][st] = _stage_eval(
                work_dir=w_dir,
                drive_dir=d_dir,
                data_dir=dt_dir,
                manifest_path=m_path,
                canary_path=c_path,
                device=target_device,
                smoke=smoke,
            )

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="DanKS v4 Phase 2 Supervised HCO + BC Warm-Start + Blind/Canary Evaluator (Colab L4)."
    )
    ap.add_argument("--work-dir", type=Path, required=True, help="Local SSD working directory.")
    ap.add_argument(
        "--drive-dir",
        type=Path,
        default=None,
        help="Optional persistent Google Drive sync directory.",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Phase 0 data_clean directory (read-only).",
    )
    ap.add_argument("--manifest-path", type=Path, default=None)
    ap.add_argument("--canary-path", type=Path, default=None)
    ap.add_argument(
        "--stage",
        type=str,
        choices=VALID_STAGES,
        default="all",
        help="Pipeline stage to execute.",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast 4-game, 2-step smoke test verifying end-to-end correctness.",
    )
    ap.add_argument(
        "--amp-dtype",
        type=str,
        choices=("bfloat16", "bf16", "float16", "fp16"),
        default="bfloat16",
    )
    ap.add_argument("--no-amp", action="store_true", help="Disable CUDA AMP.")
    ap.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    ap.add_argument("--max-action-tokens", type=int, default=32768)
    ap.add_argument("--max-steps-per-batch", type=int, default=512)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted epochs and reuse already-completed shards/exports.",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    res = run_phase2_pipeline(
        work_dir=args.work_dir,
        drive_dir=args.drive_dir,
        data_dir=args.data_dir,
        manifest_path=args.manifest_path,
        canary_path=args.canary_path,
        stage=args.stage,
        smoke=bool(args.smoke),
        amp_dtype=args.amp_dtype,
        use_amp=not bool(args.no_amp),
        device=args.device,
        max_action_tokens=args.max_action_tokens,
        max_steps_per_batch=args.max_steps_per_batch,
        num_workers=args.num_workers,
        seed=args.seed,
        resume=bool(args.resume),
    )
    # Print compact summary JSON
    summary = {
        "work_dir": res["work_dir"],
        "drive_dir": res["drive_dir"],
        "device": res["device"],
        "smoke": res["smoke"],
        "stages_completed": list(res["stages"].keys()),
    }
    if "eval" in res["stages"]:
        summary["eval_overview"] = {
            m: {
                "blind_47_mc_top1": round(info["blind_47"]["multi_choice_top1_acc"], 4),
                "blind_47_mc_nll": round(info["blind_47"]["multi_choice_nll"], 4),
                "blind_100_mc_top1": round(info["blind_100"]["multi_choice_top1_acc"], 4),
                "blind_100_mc_nll": round(info["blind_100"]["multi_choice_nll"], 4),
                "canary_9_passed": f"{info['canary_9']['passed_count']}/{info['canary_9']['total']}",
            }
            for m, info in res["stages"]["eval"]["models"].items()
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "DEFAULT_DATA_DIR",
    "FULL_TRAIN_CHECKPOINT_FORMAT",
    "VALID_STAGES",
    "build_arg_parser",
    "load_full_checkpoint",
    "main",
    "run_phase2_pipeline",
    "save_full_checkpoint",
]

if __name__ == "__main__":
    raise SystemExit(main())
