"""Tests for Phase 2 v2 upgrades: CPU speedup, League relative restore, windowed best.json,
PPO ref-KL temperature, Critic Replay, KSCB shards -> Stage 2A align -> Stage 2B PPO."""
from __future__ import annotations

import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch

from DanKS.retrieval.budget import RetrievalBudget
from DanKS.retrieval.partitioner import FullSearchPartitioner
from DanKS.retrieval.ranker import StructuralCandidateRanker
from DanKS.training.checkpoint_manager import build_selector_checkpoint_payload
from DanKS.training.env_adapter import GuandanTrainingEnv
from DanKS.training.kaggle_online_ppo import (
    CriticReplayBuffer,
    LeaguePool,
    build_arg_parser as ppo_arg_parser,
    run_training,
)
from DanKS.training.kscb_gpu_align import build_arg_parser as align_arg_parser, run_alignment
from DanKS.training.kscb_shards import (
    FLAG_BOMB,
    FLAG_LEAD,
    FLAG_NON_LEVEL2,
    FLAG_NON_TRIVIAL,
    FLAG_PLAY,
    FLAG_TRIBUTE,
    KSCBShardDataset,
    SHARD_MANIFEST_SCHEMA,
    extract_kscb_shards,
)
from DanKS.training.model import EfficientTeamBeliefTop10Selector, build_selector_from_checkpoint
from DanKS.training.ppo import PPOConfig, Top10PPOAgent
from DanKS.training.schema import CANDIDATE_DIM, HISTORY_EVENT_DIM, HISTORY_LENGTH, STATE_DIM, TOPK
from DanKS.training.team_belief import build_team_belief_labels


def test_team_belief_lru_cache_matches_uncached_across_interleaved_tables():
    env_a = GuandanTrainingEnv(mode="single_random_level", seed=11)
    env_b = GuandanTrainingEnv(mode="single_random_level", seed=22)
    obs_a = env_a.reset_segment()
    obs_b = env_b.reset_segment()
    assert obs_a is not None and obs_b is not None

    shared_ranker = StructuralCandidateRanker(max_partitions=4, budget=RetrievalBudget.rollout_fast(0.5))
    for _ in range(6):
        for env, obs_ref in ((env_a, obs_a), (env_b, obs_b)):
            if obs_ref is None:
                continue
            ranked = shared_ranker.rank(list(obs_ref.hand), obs_ref.legal_actions, obs_ref.context, top_k=TOPK)
            all_hands = env.privileged_all_hands()
            lbl_cached, mask_cached = build_team_belief_labels(
                all_hands,
                actor_seat=obs_ref.seat,
                ctx=obs_ref.context,
                candidates=ranked,
                capacity=TOPK,
                partitioner=shared_ranker.partitioner,
            )
            fresh_part = FullSearchPartitioner(use_native_all=True)
            lbl_fresh, mask_fresh = build_team_belief_labels(
                all_hands,
                actor_seat=obs_ref.seat,
                ctx=obs_ref.context,
                candidates=ranked,
                capacity=TOPK,
                partitioner=fresh_part,
            )
            assert np.array_equal(lbl_cached, lbl_fresh)
            assert np.array_equal(mask_cached, mask_fresh)
        obs_a, _ = env_a.step(
            shared_ranker.rank(list(obs_a.hand), obs_a.legal_actions, obs_a.context, top_k=TOPK)[0].action
        )
        obs_b, _ = env_b.step(
            shared_ranker.rank(list(obs_b.hand), obs_b.legal_actions, obs_b.context, top_k=TOPK)[0].action
        )
        if obs_a is None or obs_b is None:
            break

    cache = getattr(shared_ranker.partitioner, "_team_belief_hand_lru_cache", {})
    # Both tables' hands must coexist in the bounded LRU (more than 4 slots!)
    assert len(cache) >= 5


def test_league_pool_relative_cross_session_and_legacy_kaggle_fallback(tmp_path: Path):
    run_a = tmp_path / "session_a"
    snap6 = run_a / "snapshots" / "u000006"
    snap6.mkdir(parents=True)
    (snap6 / "model.pt").write_bytes(b"weights-u6")

    pool_a = LeaguePool(anchor_path=str(tmp_path / "v011.pt"), base_dir=run_a)
    tag = pool_a.add_historical(6, snap6 / "model.pt")
    saved = pool_a.to_dict()
    # Serialized path must be portable POSIX relative path!
    assert saved["entries"][tag]["checkpoint_path"] == "snapshots/u000006/model.pt"

    # Move entire run directory to simulate Kaggle Session 2 mounted under /kaggle/input/...
    run_b = tmp_path / "mounted_input_session_b"
    shutil.move(str(run_a), str(run_b))
    pool_b = LeaguePool(anchor_path=str(tmp_path / "v011.pt"), base_dir=tmp_path / "session_b_out")
    pool_b.restore_from_dict(saved, base_dir=run_b)
    assert pool_b.historical_order == [tag]
    assert Path(pool_b.entries[tag].checkpoint_path).resolve() == (run_b / "snapshots/u000006/model.pt").resolve()

    # Legacy absolute Kaggle path fallback (like Probe u000012/league_state.json)
    legacy_saved = json.loads(json.dumps(saved))
    legacy_saved["entries"][tag]["checkpoint_path"] = "/kaggle/working/danks_phase2_train/training/snapshots/u000006/model.pt"
    pool_c = LeaguePool(anchor_path=str(tmp_path / "v011.pt"), base_dir=tmp_path / "session_c_out")
    pool_c.restore_from_dict(legacy_saved, base_dir=run_b)
    assert pool_c.historical_order == [tag]
    assert Path(pool_c.entries[tag].checkpoint_path).is_file()


def test_league_pool_post_warmup_window_excludes_warmup_noise():
    pool = LeaguePool(anchor_path="anchor.pt", anchor_window_size=10)
    for _ in range(30):
        pool.record_outcome("anchor_v011", learner_won=True, learner_grade=3.0, is_post_warmup=False)
    assert pool.recent_anchor_stats() == (0, None)
    assert pool.entries["anchor_v011"].games == 30

    for g in [1.0, -1.0, 2.0, 2.0]:
        pool.record_outcome("anchor_v011", learner_won=(g > 0), learner_grade=g, is_post_warmup=True)
    n, mean_g = pool.recent_anchor_stats()
    assert n == 4
    assert mean_g == pytest.approx(1.0)


def test_ppo_ref_kl_temperature_softens_penalty_and_critic_replay_freezes_actor():
    torch.manual_seed(0)
    model = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=32, candidate_hidden_dim=24)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    B = 16
    state = torch.randn(B, STATE_DIM)
    cand = torch.randn(B, TOPK, CANDIDATE_DIM)
    mask = torch.ones(B, TOPK)
    hist = torch.zeros(B, HISTORY_LENGTH, HISTORY_EVENT_DIM)
    action = torch.zeros(B, dtype=torch.long)
    old_logp = torch.full((B,), -2.0)
    adv = torch.randn(B)
    returns = torch.randn(B)
    # Overconfident anchor logits (+10 on slot 0, 0 elsewhere)
    ref_logits = torch.zeros(B, TOPK)
    ref_logits[:, 0] = 10.0

    agent_t1 = Top10PPOAgent(model, opt, PPOConfig(ref_kl_coef=0.05, ref_kl_temperature=1.0, team_belief_coef=0.0))
    agent_t2 = Top10PPOAgent(model, opt, PPOConfig(ref_kl_coef=0.05, ref_kl_temperature=2.0, team_belief_coef=0.0))
    _, info_t1 = agent_t1.loss(state, cand, mask, action, old_logp, adv, returns, hist, ref_logits=ref_logits)
    _, info_t2 = agent_t2.loss(state, cand, mask, action, old_logp, adv, returns, hist, ref_logits=ref_logits)
    assert float(info_t2["ref_kl"]) < float(info_t1["ref_kl"])

    # Critic replay must update critic parameters ONLY and leave actor bit-identical
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    res = agent_t2.update_critic_replay(
        {"state": state, "candidates": cand, "mask": mask, "history": hist, "returns": returns}
    )
    assert res["skipped_nonfinite"] == 0.0
    after = model.state_dict()
    critic_changed = 0
    for k in before:
        diff = float((after[k].float() - before[k].float()).abs().max().item())
        if k.startswith(("critic_", "value_head")):
            if diff > 0.0:
                critic_changed += 1
        else:
            assert diff == 0.0, f"non-critic param {k} changed by {diff} during critic replay!"
    assert critic_changed > 0


def test_critic_replay_buffer_ring_eviction():
    buf = CriticReplayBuffer(capacity=10)
    for val in (1.0, 2.0, 3.0):
        buf.add(
            {
                "state": np.full((6, STATE_DIM), val, dtype=np.float32),
                "candidates": np.zeros((6, TOPK, CANDIDATE_DIM), dtype=np.float32),
                "mask": np.ones((6, TOPK), dtype=np.float32),
                "history": np.zeros((6, HISTORY_LENGTH, HISTORY_EVENT_DIM), dtype=np.float32),
                "returns": np.full((6,), val, dtype=np.float32),
            }
        )
    assert len(buf) <= 12  # evicts oldest whole chunk while keeping >= 1 chunk
    mbs = buf.sample_minibatches(max_samples=8, batch_size=4, seed=7)
    assert len(mbs) == 2 and mbs[0]["state"].shape == (4, STATE_DIM)


def _write_synthetic_shards(shard_dir: Path, n_train: int = 64, n_val: int = 32) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    files_meta = []
    for split, n in (("train", n_train), ("val", n_val)):
        mask = np.zeros((n, TOPK), dtype=np.uint8)
        mask[:, :4] = 1
        action = rng.integers(0, 4, size=n, dtype=np.int8)
        flags = np.full(n, FLAG_NON_TRIVIAL | FLAG_PLAY, dtype=np.uint8)
        flags[: n // 4] |= FLAG_BOMB | FLAG_NON_LEVEL2
        flags[n // 4 : n // 2] |= FLAG_LEAD | FLAG_TRIBUTE
        fp = shard_dir / f"{split}_0000.npz"
        np.savez_compressed(
            fp,
            state=rng.standard_normal((n, STATE_DIM)).astype(np.float16),
            candidates=rng.standard_normal((n, TOPK, CANDIDATE_DIM)).astype(np.float16),
            mask=mask,
            history=np.zeros((n, HISTORY_LENGTH, HISTORY_EVENT_DIM), dtype=np.float16),
            action=action,
            returns=rng.choice(np.asarray([-2.0, -1.0, 1.0, 2.0], dtype=np.float32), size=n),
            return_mask=np.ones(n, dtype=np.uint8),
            flags=flags,
        )
        from DanKS.training.kscb_replay import sha256_file
        files_meta.append({"file": fp.name, "split": split, "rows": n, "bytes": fp.stat().st_size, "sha256": sha256_file(fp)})
    manifest = {
        "schema": SHARD_MANIFEST_SCHEMA,
        "files": files_meta,
        "splits": {"train": {"rows": n_train, "shards": 1}, "val": {"rows": n_val, "shards": 1}},
    }
    (shard_dir / "shards_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_kscb_stage2a_align_then_stage2b_ppo_with_kscb_anchor_and_critic_replay(tmp_path: Path):
    shard_dir = tmp_path / "shards"
    _write_synthetic_shards(shard_dir, n_train=64, n_val=32)

    # Verify shard loading & slice weighting
    ds = KSCBShardDataset.from_dir(shard_dir, split="train", bomb_weight=2.0, lead_weight=1.5)
    assert len(ds) == 64
    assert float(ds.sample_weight.max()) > 1.5

    # Stage 2A GPU-style alignment on CPU tiny model
    init_path = tmp_path / "init_tiny.pt"
    tiny = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=32, candidate_hidden_dim=24)
    torch.save(build_selector_checkpoint_payload(tiny), init_path)

    align_out = tmp_path / "aligned"
    a_args = align_arg_parser().parse_args([
        "--shard-dir", str(shard_dir),
        "--init-checkpoint", str(init_path),
        "--output", str(align_out),
        "--device", "cpu",
        "--multi-gpu", "off",
        "--epochs", "2",
        "--batch-size", "32",
        "--eval-batch-size", "32",
        "--lr", "5e-4",
    ])
    report = run_alignment(a_args)
    best_aligned = Path(report["best_checkpoint"])
    assert best_aligned.is_file()
    assert report["skipped_nonfinite_total"] == 0
    reloaded = build_selector_from_checkpoint(torch.load(best_aligned, map_location="cpu", weights_only=True), device="cpu")
    assert isinstance(reloaded, EfficientTeamBeliefTop10Selector)

    # Stage 2B Online PPO initialized from Stage 2A aligned checkpoint + KSCB anchor + Critic Replay + rollout_fast
    ppo_out = tmp_path / "ppo_v2"
    p_args = ppo_arg_parser().parse_args([
        "--init-checkpoint", str(best_aligned),
        "--anchor-checkpoint", str(init_path),
        "--output", str(ppo_out),
        "--train-device", "cpu",
        "--opponent-device", "cpu",
        "--num-workers", "0",
        "--tables-per-worker", "2",
        "--rollout-fast-budget",
        "--max-partitions", "4",
        "--retrieval-budget-sec", "0.25",
        "--min-update-steps", "40",
        "--batch-size", "32",
        "--epochs", "1",
        "--train-iters", "1",
        "--lr", "1e-4",
        "--ref-kl-coef", "0.005",
        "--ref-kl-temperature", "1.5",
        "--critic-warmup-updates", "1",
        "--critic-replay-capacity", "256",
        "--critic-replay-samples", "40",
        "--critic-replay-epochs", "1",
        "--critic-replay-batch-size", "16",
        "--kscb-shard-dir", str(shard_dir),
        "--kscb-aux-coef", "0.05",
        "--kscb-aux-steps", "2",
        "--kscb-aux-batch-size", "16",
        "--min-best-anchor-games", "80",
        "--max-updates", "2",
        "--save-every-updates", "1",
        "--seed", "99",
    ])
    summary = run_training(p_args)
    assert summary["global_update"] == 2
    # Warmup update 1 must NOT have falsely marked best.json!
    assert not (ppo_out / "best.json").exists()
    rows = [json.loads(line) for line in (ppo_out / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["phase"] == "critic_warmup"
    assert rows[1]["phase"] == "joint_ppo"
    assert "kscb_ce" in rows[1]["train"] and rows[1]["train"]["kscb_ce"] > 0.0
    assert "critic_replay_loss" in rows[1]["train"]
    assert rows[1]["collect"]["avg_infer_batch"] >= 1.0


def test_dual_process_align_arm_workers_spawn_cleanly(tmp_path: Path):
    import multiprocessing as mp
    from DanKS.training.kscb_gpu_align import _arm_worker_entry

    shards = tmp_path / "shards_mp"
    _write_synthetic_shards(shards, n_train=48, n_val=24)
    init_p = tmp_path / "tiny_mp.pt"
    torch.save(
        build_selector_checkpoint_payload(
            EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=32, candidate_hidden_dim=24)
        ),
        init_p,
    )
    base_args = vars(
        align_arg_parser().parse_args([
            "--shard-dir", str(shards),
            "--init-checkpoint", str(init_p),
            "--output", str(tmp_path / "out"),
            "--device", "cpu",
            "--epochs", "1",
            "--batch-size", "24",
            "--eval-batch-size", "24",
            "--lr", "3e-4",
        ])
    )
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p1 = ctx.Process(target=_arm_worker_entry, args=("gpu0_conservative", "cpu", str(tmp_path / "out" / "arm_a"), base_args, q))
    p2 = ctx.Process(target=_arm_worker_entry, args=("gpu1_strong", "cpu", str(tmp_path / "out" / "arm_b"), {**base_args, "lr": 6e-4, "seed": 2043}, q))
    p1.start()
    p2.start()
    reps = {}
    for _ in range(2):
        name, ok, payload = q.get(timeout=60)
        assert ok, payload
        reps[name] = payload
    p1.join(timeout=15)
    p2.join(timeout=15)
    assert set(reps) == {"gpu0_conservative", "gpu1_strong"}
    assert Path(reps["gpu0_conservative"]["best_checkpoint"]).name == "arm_best.pt"
    assert Path(reps["gpu1_strong"]["best_checkpoint"]).name == "arm_best.pt"


def test_router_historical_eviction_grace_and_fallback(tmp_path: Path):
    from DanKS.training.kaggle_online_ppo import PolicyInferenceRouter

    tiny = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=32, candidate_hidden_dim=24)
    ckpt = tmp_path / "stub.pt"
    torch.save(build_selector_checkpoint_payload(tiny), ckpt)
    router = PolicyInferenceRouter(
        tiny,
        train_device=torch.device("cpu"),
        opponent_device=torch.device("cpu"),
        anchor_path=str(ckpt),
        max_cached_historical=2,
    )
    # Adding 4 snapshots must NOT immediately evict hist_u000001 because grace cap >= max_cached + 8
    for u in (1, 2, 3, 4):
        router.ensure_historical_loaded(f"hist_u{u:06d}", str(ckpt))
    assert "hist_u000001" in router.models

    # Even if an ancient retired tag is requested, infer_batch falls back cleanly instead of KeyError
    payload = {
        "state": np.zeros(STATE_DIM, dtype=np.float32),
        "candidates": np.zeros((TOPK, CANDIDATE_DIM), dtype=np.float32),
        "mask": np.ones(TOPK, dtype=np.float32),
        "history": np.zeros((HISTORY_LENGTH, HISTORY_EVENT_DIM), dtype=np.float32),
    }
    outs = router.infer_batch("hist_u000999_retired", [payload], deterministic=True)
    assert len(outs) == 1 and 0 <= outs[0]["slot"] < TOPK


def test_real_kscb_extract_shards_smoke_if_dataset_present(tmp_path: Path):
    kscb_path = Path(r"d:\project\DanKS\datasets\guandan_matches.jsonl.gz")
    if not kscb_path.is_file():
        pytest.skip("Pinned local KSCB dataset not present")
    out_dir = tmp_path / "kscb_real_smoke"
    manifest = extract_kscb_shards(
        dataset_path=kscb_path,
        output_dir=out_dir,
        splits=("train", "val"),
        max_train_decisions=60,
        max_val_decisions=30,
        shard_size=40,
        num_workers=0,
        matches_per_task=1,
        retrieval_budget_sec=0.5,
        max_partitions=4,
    )
    assert manifest["splits"]["train"]["rows"] == 60
    assert manifest["splits"]["val"]["rows"] == 30
    train_ds = KSCBShardDataset.from_dir(out_dir, split="train", verify_sha256=True)
    val_ds = KSCBShardDataset.from_dir(out_dir, split="val", verify_sha256=True)
    assert len(train_ds) == 60 and len(val_ds) == 30
    assert train_ds.state.shape == (60, STATE_DIM)
    assert train_ds.candidates.shape == (60, TOPK, CANDIDATE_DIM)
    assert np.isfinite(train_ds.state.astype(np.float32)).all()
