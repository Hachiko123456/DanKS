"""M2.2 unit & closed-loop integration tests: SnapshotManager, LeaguePool, and no-Ray PPO + resume."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from DanKS.training.checkpoint_manager import SnapshotManager, verify_snapshot_dir
from DanKS.training.kaggle_online_ppo import LeaguePool, build_arg_parser, run_training
from DanKS.training.model import EfficientTeamBeliefTop10Selector, build_selector_from_checkpoint
from DanKS.training.schema import CANDIDATE_DIM, STATE_DIM


def test_snapshot_manager_atomic_publish_tamper_detection_and_pruning(tmp_path: Path):
    mgr = SnapshotManager(tmp_path / "run", keep_last=2)
    model = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=32, candidate_hidden_dim=24)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5, eps=1e-5)
    opt_cfg = {"lr": 1e-4, "weight_decay": 1e-5, "eps": 1e-5, "fused": False}

    s1 = mgr.save_snapshot(
        update=1, model=model, optimizer=opt, optimizer_config=opt_cfg,
        session_state={"total_steps": 100}, league_state={"entries": {}}, mark_best=True,
    )
    s2 = mgr.save_snapshot(
        update=2, model=model, optimizer=opt, optimizer_config=opt_cfg,
        session_state={"total_steps": 200}, league_state={"entries": {}},
    )
    s3 = mgr.save_snapshot(
        update=3, model=model, optimizer=opt, optimizer_config=opt_cfg,
        session_state={"total_steps": 300}, league_state={"entries": {}},
        protected_updates={2},
    )
    s4 = mgr.save_snapshot(
        update=4, model=model, optimizer=opt, optimizer_config=opt_cfg,
        session_state={"total_steps": 400}, league_state={"entries": {}},
    )
    # s1 protected by best.json, s3 & s4 kept by keep_last=2, s2 pruned once unprotected
    assert s1.exists() and not s2.exists() and s3.exists() and s4.exists()
    assert verify_snapshot_dir(s4)["update"] == 4

    # Tampering a member must fail verification before loading
    (s4 / "session_state.json").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        SnapshotManager.load_snapshot(
            tmp_path / "run",
            device=torch.device("cpu"),
            optimizer_factory=lambda m: torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-5, eps=1e-5),
            expected_optimizer_config=opt_cfg,
        )


def test_league_pool_pfsp_and_serialization(tmp_path: Path):
    ckpt = tmp_path / "h1.pt"
    ckpt.write_bytes(b"stub")
    pool = LeaguePool(anchor_path=str(ckpt), max_historical=2)
    t1 = pool.add_historical(10, ckpt)
    t2 = pool.add_historical(20, ckpt)
    t3 = pool.add_historical(30, ckpt)
    assert t1 not in pool.entries and t2 in pool.entries and t3 in pool.entries
    pool.record_outcome("anchor_v011", learner_won=True, learner_grade=2.0)
    assert pool.entries["anchor_v011"].learner_win_rate == 1.0

    saved = pool.to_dict()
    pool2 = LeaguePool(anchor_path=str(ckpt), max_historical=2)
    pool2.restore_from_dict(saved)
    assert pool2.historical_order == [t2, t3]
    assert pool2.entries["anchor_v011"].games == 1


def test_kaggle_online_ppo_closed_loop_critic_warmup_joint_and_resume(tmp_path: Path):
    # Tiny architecture so full closed-loop CPU smoke + resume finishes in seconds!
    init_path = tmp_path / "init_tiny.pt"
    tiny = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=32, candidate_hidden_dim=24)
    from DanKS.training.checkpoint_manager import build_selector_checkpoint_payload
    torch.save(build_selector_checkpoint_payload(tiny), init_path)

    out_dir = tmp_path / "ppo_out"
    args1 = build_arg_parser().parse_args([
        "--init-checkpoint", str(init_path),
        "--anchor-checkpoint", str(init_path),
        "--output", str(out_dir),
        "--train-device", "cpu",
        "--opponent-device", "cpu",
        "--num-workers", "0",
        "--tables-per-worker", "2",
        "--retrieval-budget-sec", "0.25",
        "--tribute-ratio", "0.5",
        "--rounds-per-segment", "2",
        "--min-update-steps", "40",
        "--batch-size", "32",
        "--epochs", "1",
        "--train-iters", "1",
        "--lr", "1e-4",
        "--critic-warmup-updates", "1",
        "--ref-kl-coef", "0.02",
        "--league-add-every", "2",
        "--save-every-updates", "1",
        "--max-updates", "2",
        "--seed", "123",
    ])
    summary1 = run_training(args1)
    assert summary1["global_update"] == 2 and summary1["updates_this_session"] == 2
    assert (out_dir / "latest.json").is_file()
    metrics = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(metrics) == 2
    assert metrics[0]["phase"] == "critic_warmup"
    assert metrics[1]["phase"] == "joint_ppo"
    assert metrics[1]["train"]["skipped_nonfinite"] == 0.0
    assert metrics[1]["train"]["ref_kl"] >= 0.0

    # Verify saved model.pt strictly loads through build_selector_from_checkpoint
    latest_snap = SnapshotManager.resolve_snapshot_dir(out_dir)
    loaded_payload = torch.load(latest_snap / "model.pt", map_location="cpu", weights_only=True)
    reloaded = build_selector_from_checkpoint(loaded_payload, device="cpu")
    assert isinstance(reloaded, EfficientTeamBeliefTop10Selector)

    # Session 2: resume from out_dir with LR override and verify continuity (update 2 -> 3)
    args2 = build_arg_parser().parse_args([
        "--resume-dir", str(out_dir),
        "--allow-lr-override",
        "--anchor-checkpoint", str(init_path),
        "--output", str(out_dir),
        "--train-device", "cpu",
        "--opponent-device", "cpu",
        "--num-workers", "0",
        "--tables-per-worker", "2",
        "--retrieval-budget-sec", "0.25",
        "--min-update-steps", "40",
        "--batch-size", "32",
        "--epochs", "1",
        "--train-iters", "1",
        "--lr", "5e-5",
        "--critic-warmup-updates", "1",
        "--save-every-updates", "1",
        "--max-updates", "1",
        "--seed", "123",
    ])
    summary2 = run_training(args2)
    assert summary2["global_update"] == 3 and summary2["updates_this_session"] == 1
    assert summary2["total_steps"] > summary1["total_steps"]


def test_kaggle_online_ppo_spawn_multiprocess_smoke(tmp_path: Path):
    """Verify spawned worker processes + IPC queues cleanly complete 1 update and shut down."""
    init_path = tmp_path / "init_mp.pt"
    tiny = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=32, candidate_hidden_dim=24)
    from DanKS.training.checkpoint_manager import build_selector_checkpoint_payload
    torch.save(build_selector_checkpoint_payload(tiny), init_path)

    out_dir = tmp_path / "ppo_mp"
    args = build_arg_parser().parse_args([
        "--init-checkpoint", str(init_path),
        "--anchor-checkpoint", str(init_path),
        "--output", str(out_dir),
        "--train-device", "cpu",
        "--opponent-device", "cpu",
        "--num-workers", "2",
        "--tables-per-worker", "2",
        "--infer-batch", "4",
        "--retrieval-budget-sec", "0.25",
        "--min-update-steps", "32",
        "--batch-size", "32",
        "--epochs", "1",
        "--train-iters", "1",
        "--critic-warmup-updates", "0",
        "--save-every-updates", "1",
        "--max-updates", "1",
        "--seed", "456",
    ])
    summary = run_training(args)
    assert summary["global_update"] == 1 and summary["total_steps"] >= 32
    assert (out_dir / "latest.json").is_file()
