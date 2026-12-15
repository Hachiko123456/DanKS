"""Fast local pytest suite for DanKS v4 Phase 2 (zero heavy training, < 25s total).

Covers:
  1. Zero-leakage refusal on ``room_blind_test_47.jsonl``, ``room_blind_test_100.jsonl``, and
     synthetic leaked files (``BlindLeakageError``).
  2. Real CSR shard extraction on 6 Tencent + 4 KSCB games (``canonical_miss_count == 0``,
     exact 1:2:4 returns, 3x16 belief conservation, 100% step coverage & extreme-N safety in
     action-budget minibatching, balanced domain mixing).
  3. ``SupervisedTrainer`` on CPU & CUDA ``bf16`` AMP (loss drop, bit-identical untouched
     ``oracle_critic``, L2-SP anchor penalty exactness, ``N_t == 1`` masking, non-finite step
     skip guard, ``detach_v_pub=True`` isolation, checkpoint resume).
  4. ``calibrate_temperature_platt`` & ``bake_temperature_into_policy_head`` (exact NLL/ECE
     improvement + ``< 1e-5`` parity between ``logits / T*`` and baked model).
  5. Shared public evaluators ``evaluate_blind_dataset`` (3-game cap on ``blind_47`` & ``blind_100``
     verifying all 6 dual metrics + 15-bin ECE + behavioral alignment) and ``evaluate_canary_9``
     (all 9 frozen cases + 108-card conservation).
  6. End-to-end ``phase2_pipeline.py --smoke`` CLI (local SSD + Drive atomic sync, deploy
     stripping verification, full ``v4_bc_init.pt``, valid ``phase2_scorecard.json``, resume).
"""
from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

V4_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (str(V4_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v4.core.schema import ACTION_DIM, HISTORY_DIM, HISTORY_LEN, STATE_DIM  # noqa: E402
from DanKS_v4.model.network import DanKSv4Net, ModelConfig, load_deploy_checkpoint  # noqa: E402
from DanKS_v4.rl.watchdog import AtomicCheckpointManager  # noqa: E402
from DanKS_v4.training.bc_dataset import (  # noqa: E402
    BalancedCSRDataset,
    BlindLeakageError,
    CSRSupervisedBatch,
    CSRSupervisedDataset,
    DOMAIN_KSCB,
    DOMAIN_TENCENT,
    extract_csr_shards,
    filter_csr_shards_by_positive_return,
    iter_action_budget_batches,
)
from DanKS_v4.training.phase2_pipeline import (  # noqa: E402
    load_full_checkpoint,
    main as pipeline_main,
    run_phase2_pipeline,
)
from DanKS_v4.training.supervised_trainer import (  # noqa: E402
    LEAD_KIND_BUCKETS,
    SupervisedConfig,
    SupervisedTrainer,
    bake_temperature_into_policy_head,
    calibrate_temperature_platt,
    evaluate_blind_dataset,
    evaluate_canary_9,
    solve_platt_temperature_from_logits,
)

DATA_DIR = V4_ROOT / "data_clean"
MANIFEST_PATH = DATA_DIR / "data_manifest.json"
CANARY_PATH = DATA_DIR / "canary_9_cases.json"
BLIND_47_JSONL = DATA_DIR / "room_blind_test_47.jsonl"
BLIND_100_JSONL = DATA_DIR / "room_blind_test_100.jsonl"
TENCENT_TRAIN_JSONL = DATA_DIR / "tencent_room_train.jsonl"
TENCENT_VAL_JSONL = DATA_DIR / "tencent_room_val.jsonl"
KSCB_JSONL_GZ = DATA_DIR / "kscb_clean.jsonl.gz"

ALLOWED_NORM_RETURNS = frozenset({-1.0, -0.5, -0.25, 0.25, 0.5, 1.0})


def _tiny_model_config() -> ModelConfig:
    """Compact schema-valid ModelConfig for fast CPU/CUDA trainer unit tests."""
    return ModelConfig(
        d_model=64,
        d_action=32,
        state_hidden_dim=64,
        state_res_hidden_dim=64,
        state_num_res_blocks=1,
        history_gru_hidden=32,
        action_num_res_blocks=1,
        film_hidden_dim=64,
        attn_num_heads=4,
        ctx_hidden_dim=64,
        policy_res_blocks=1,
        policy_head_hidden=32,
        v_pub_hidden_1=64,
        v_pub_hidden_2=32,
        belief_hidden_dim=64,
        oracle_partner_emb_dim=16,
        oracle_gru_hidden=32,
        oracle_hidden_dim=64,
        oracle_res_hidden_dim=64,
        oracle_num_res_blocks=1,
        oracle_head_hidden=32,
    )


# ---------------------------------------------------------------------------
# Test 1: Zero-Leakage Refusal
# ---------------------------------------------------------------------------


def test_1_leakage_refusal_blocks_blind_47_blind_100_and_leaked_file(tmp_path: Path) -> None:
    out_47 = tmp_path / "shards_blind_47"
    with pytest.raises(BlindLeakageError):
        extract_csr_shards(
            BLIND_47_JSONL,
            out_47,
            seat_filter="human_seats",
            manifest_path=MANIFEST_PATH,
            max_games=2,
            num_workers=1,
        )
    assert not out_47.exists()

    out_100 = tmp_path / "shards_blind_100"
    with pytest.raises(BlindLeakageError):
        extract_csr_shards(
            BLIND_100_JSONL,
            out_100,
            seat_filter="human_seats",
            manifest_path=MANIFEST_PATH,
            max_games=2,
            num_workers=1,
        )
    assert not out_100.exists()

    # Copy 1 locked blind deal into a disguised filename -> MUST STILL be refused!
    leaked_file = tmp_path / "disguised_train.jsonl"
    first_blind_line = BLIND_47_JSONL.read_text(encoding="utf-8").splitlines()[0]
    leaked_file.write_text(first_blind_line + "\n", encoding="utf-8")
    out_leaked = tmp_path / "shards_leaked"
    with pytest.raises(BlindLeakageError):
        extract_csr_shards(
            leaked_file,
            out_leaked,
            seat_filter="all_seats",
            manifest_path=MANIFEST_PATH,
            num_workers=1,
        )
    assert not out_leaked.exists()


# ---------------------------------------------------------------------------
# Test 2: Real CSR Shard Extraction & Action-Budget Minibatching
# ---------------------------------------------------------------------------


def test_2_real_csr_shard_extraction_and_action_budget_batching(tmp_path: Path) -> None:
    tc_human_dir = tmp_path / "tc_human"
    tc_win_dir = tmp_path / "tc_clean_win"
    kscb_all_dir = tmp_path / "kscb_all"
    kscb_win_dir = tmp_path / "kscb_win"

    # Extract 6 real Tencent games (force multi-shard via shard_max_steps=150)
    m_tc_h = extract_csr_shards(
        TENCENT_TRAIN_JSONL,
        tc_human_dir,
        seat_filter="human_seats",
        manifest_path=MANIFEST_PATH,
        max_games=6,
        num_workers=1,
        shard_max_steps=150,
    )
    assert m_tc_h["games"] == 6
    assert m_tc_h["canonical_miss_count"] == 0
    assert m_tc_h["total_steps"] > 250
    assert m_tc_h["num_shards"] >= 2

    m_tc_w = extract_csr_shards(
        TENCENT_TRAIN_JSONL,
        tc_win_dir,
        seat_filter="clean_winner_human",
        manifest_path=MANIFEST_PATH,
        max_games=6,
        num_workers=1,
    )
    assert m_tc_w["games"] == 6
    assert m_tc_w["canonical_miss_count"] == 0
    assert 0 < m_tc_w["total_steps"] < m_tc_h["total_steps"]

    # Extract 4 real KSCB train rounds (all_seats), derive winner_seats via positive-return filter,
    # and verify bit-exact parity against direct extract_csr_shards(..., seat_filter="winner_seats")!
    m_kscb_a = extract_csr_shards(
        KSCB_JSONL_GZ,
        kscb_all_dir,
        seat_filter="all_seats",
        match_split="train",
        manifest_path=MANIFEST_PATH,
        max_games=4,
        num_workers=1,
    )
    assert m_kscb_a["games"] == 4
    assert m_kscb_a["canonical_miss_count"] == 0
    assert m_kscb_a["total_steps"] > 200

    m_kscb_w = filter_csr_shards_by_positive_return(kscb_all_dir, kscb_win_dir)
    assert m_kscb_w["games"] == 4
    assert m_kscb_w["canonical_miss_count"] == 0
    assert 0 < m_kscb_w["total_steps"] < m_kscb_a["total_steps"]

    # Direct seat_filter="winner_seats" verification on first 4 train rounds of kscb_clean.jsonl.gz
    import gzip

    kscb_4_file = tmp_path / "kscb_4_train.jsonl"
    kept_lines: list[str] = []
    with gzip.open(KSCB_JSONL_GZ, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            if json.loads(line).get("match_split") == "train":
                kept_lines.append(line)
                if len(kept_lines) == 4:
                    break
    kscb_4_file.write_text("".join(kept_lines), encoding="utf-8")
    kscb_win_direct_dir = tmp_path / "kscb_win_direct"
    m_kscb_w_direct = extract_csr_shards(
        kscb_4_file,
        kscb_win_direct_dir,
        seat_filter="winner_seats",
        match_split="train",
        manifest_path=MANIFEST_PATH,
        num_workers=1,
    )
    assert m_kscb_w_direct["total_steps"] == m_kscb_w["total_steps"]
    with (
        np.load(kscb_win_dir / "shard_0000.npz", allow_pickle=False) as z1,
        np.load(kscb_win_direct_dir / "shard_0000.npz", allow_pickle=False) as z2,
    ):
        for key in z1.files:
            assert np.array_equal(z1[key], z2[key]), f"winner_seats parity mismatch on {key}"

    # Inspect raw shard schema, exact dtypes, 1:2:4 returns, and 3x16 belief conservation.
    for shard_dir, expected_dom, winners_only in (
        (tc_human_dir, DOMAIN_TENCENT, False),
        (tc_win_dir, DOMAIN_TENCENT, True),
        (kscb_all_dir, DOMAIN_KSCB, False),
        (kscb_win_dir, DOMAIN_KSCB, True),
    ):
        for sp in sorted(shard_dir.glob("shard_*.npz")):
            with np.load(sp, allow_pickle=False) as z:
                assert z["state_feats"].dtype == np.float16
                assert z["state_feats"].shape[1] == STATE_DIM
                assert z["history"].dtype == np.float16
                assert z["history"].shape[1:] == (HISTORY_LEN, HISTORY_DIM)
                assert z["flat_actions"].dtype == np.float16
                assert z["flat_actions"].shape[1] == ACTION_DIM
                assert z["offsets"].dtype == np.int64
                assert z["target_local_idx"].dtype == np.int64
                assert z["returns"].dtype == np.float32
                assert z["belief_dist"].dtype == np.float16
                assert z["belief_dist"].shape[1:] == (3, 16)
                assert z["belief_mask"].dtype == np.uint8
                assert z["belief_mask"].shape[1] == 16
                assert z["belief_bombs"].dtype == np.uint8
                assert z["belief_bombs"].shape[1] == 6
                assert z["decision_mask"].dtype == np.uint8
                assert z["is_pass_target"].dtype == np.uint8
                assert z["is_free_lead"].dtype == np.uint8
                assert z["domain_id"].dtype == np.uint8

                lengths = np.diff(z["offsets"])
                assert int(z["offsets"][0]) == 0
                assert int(z["offsets"][-1]) == int(z["flat_actions"].shape[0])
                assert np.all(lengths >= 1)
                assert np.array_equal(z["decision_mask"].astype(bool), lengths > 1)
                assert np.all((z["target_local_idx"] >= 0) & (z["target_local_idx"] < lengths))
                assert np.all(z["domain_id"] == expected_dom)

                # Exact 1:2:4 returns check
                uniq_ret = {round(float(x), 4) for x in z["returns"]}
                assert uniq_ret.issubset(ALLOWED_NORM_RETURNS)
                if winners_only:
                    assert all(r > 0.0 for r in uniq_ret)

                # Exact 3x16 belief conservation (fp16 tolerance)
                b_dist = z["belief_dist"].astype(np.float32)
                b_mask = z["belief_mask"].astype(bool)
                col_sums = b_dist.sum(axis=1)  # [T, 16]
                if np.any(b_mask):
                    assert np.allclose(col_sums[b_mask], 1.0, atol=5e-3)
                if np.any(~b_mask):
                    assert np.all(col_sums[~b_mask] == 0.0)

    # Action-budget minibatching: 100% unique visit + budget enforcement + outlier safety!
    ds = CSRSupervisedDataset(tc_human_dir)
    assert len(ds) == m_tc_h["total_steps"]
    assert ds.num_shards == m_tc_h["num_shards"]

    visited: list[int] = []
    for batch in iter_action_budget_batches(
        ds, max_action_tokens=2048, max_steps=48, shuffle=True, seed=123, device="cpu"
    ):
        assert batch.num_steps >= 1
        assert batch.num_steps <= 48
        if batch.num_steps > 1:
            assert batch.num_action_tokens <= 2048
        assert int(batch.offsets[0].item()) == 0
        assert int(batch.offsets[-1].item()) == batch.num_action_tokens
        assert batch.state_feats.dtype == torch.float32
        assert batch.flat_actions.dtype == torch.float32
        visited.extend(batch.step_indices.tolist())

    assert len(visited) == len(ds)
    assert sorted(visited) == list(range(len(ds)))

    # Extreme outlier test: max_action_tokens=15 (< max(N_t)) MUST NOT drop or crash!
    visited_tiny: list[int] = []
    outlier_batches = 0
    for batch in ds.iter_action_budget_batches(
        max_action_tokens=15, max_steps=32, shuffle=False, device="cpu"
    ):
        if batch.num_action_tokens > 15:
            assert batch.num_steps == 1
            outlier_batches += 1
        visited_tiny.extend(batch.step_indices.tolist())
    assert outlier_batches > 0
    assert sorted(visited_tiny) == list(range(len(ds)))

    # BalancedCSRDataset mixes both domains & covers 100% of primary!
    tc_win_ds = CSRSupervisedDataset(tc_win_dir)
    kscb_win_ds = CSRSupervisedDataset(kscb_win_dir)
    bal_ds = BalancedCSRDataset(
        primary=tc_win_ds,
        secondary=kscb_win_ds,
        secondary_to_primary_ratio=1.0,
    )
    dom_counts = {DOMAIN_KSCB: 0, DOMAIN_TENCENT: 0}
    for batch in bal_ds.iter_action_budget_batches(
        max_action_tokens=4096, max_steps=64, shuffle=True, seed=7, device="cpu"
    ):
        dom_counts[DOMAIN_KSCB] += int((batch.domain_id == DOMAIN_KSCB).sum().item())
        dom_counts[DOMAIN_TENCENT] += int((batch.domain_id == DOMAIN_TENCENT).sum().item())
    assert dom_counts[DOMAIN_TENCENT] == m_tc_w["total_steps"]
    assert dom_counts[DOMAIN_KSCB] > 0

    # Finding 4a: secondary_to_primary_ratio == 0.0 yields ZERO secondary steps!
    bal_zero = BalancedCSRDataset(
        primary=tc_win_ds,
        secondary=kscb_win_ds,
        secondary_to_primary_ratio=0.0,
    )
    assert len(bal_zero) == len(tc_win_ds)
    zero_doms = {DOMAIN_KSCB: 0, DOMAIN_TENCENT: 0}
    for batch in bal_zero.iter_action_budget_batches(
        max_action_tokens=1024, max_steps=16, shuffle=False, device="cpu"
    ):
        zero_doms[DOMAIN_KSCB] += int((batch.domain_id == DOMAIN_KSCB).sum().item())
        zero_doms[DOMAIN_TENCENT] += int((batch.domain_id == DOMAIN_TENCENT).sum().item())
    assert zero_doms[DOMAIN_KSCB] == 0
    assert zero_doms[DOMAIN_TENCENT] == len(tc_win_ds)

    # Finding 4b: ratio-weighted interleaving (ratio=2.0) keeps BOTH domains interleaved through epoch end!
    bal_2x = BalancedCSRDataset(
        primary=tc_win_ds,
        secondary=CSRSupervisedDataset(kscb_all_dir),
        secondary_to_primary_ratio=2.0,
    )
    batch_doms: list[int] = []
    for batch in bal_2x.iter_action_budget_batches(
        max_action_tokens=512, max_steps=12, shuffle=False, device="cpu"
    ):
        uniq = batch.domain_id.unique().tolist()
        assert len(uniq) == 1
        batch_doms.append(int(uniq[0]))
    assert len(batch_doms) >= 9
    tail_third = batch_doms[-(len(batch_doms) // 3) :]
    assert DOMAIN_TENCENT in tail_third and DOMAIN_KSCB in tail_third, (
        f"Expected both domains interleaved through tail third, got {batch_doms}"
    )


# ---------------------------------------------------------------------------
# Test 3: SupervisedTrainer on CPU & CUDA bf16 AMP
# ---------------------------------------------------------------------------


def _run_trainer_checks(device_str: str, use_amp: bool, ds: CSRSupervisedDataset, tmp_path: Path) -> None:
    torch.manual_seed(42)
    cfg_m = _tiny_model_config()
    model = DanKSv4Net(cfg_m, deploy_only=False)
    oracle_before = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.startswith("oracle_critic.")
    }
    assert len(oracle_before) > 0

    sup_cfg = SupervisedConfig(
        use_amp=use_amp,
        amp_dtype="bfloat16",
        max_action_tokens=8192,
        max_steps_per_batch=128,
        lr=3e-3,
        weight_decay=1e-2,
        label_smoothing=0.05,
        logit_l2_coef=1e-4,
        anchor_l2_coef=1e-2,
        belief_coef=0.15,
        v_pub_coef=0.25,
        detach_v_pub=True,
        max_grad_norm=1.0,
        epochs=2,
        early_stop_patience=2,
    )
    trainer = SupervisedTrainer(model, sup_cfg, device=device_str)

    # 3a. L2-SP anchor penalty is exact 0.0 at init and exact > 0 after weight perturbation!
    assert float(trainer.compute_anchor_l2_loss().item()) == pytest.approx(0.0, abs=1e-12)
    with torch.no_grad():
        delta = 0.25
        model.policy_head.out.bias.add_(delta)
    expected_pen = 0.5 * sup_cfg.anchor_l2_coef * (delta ** 2) * model.policy_head.out.bias.numel()
    assert float(trainer.compute_anchor_l2_loss().item()) == pytest.approx(expected_pen, rel=1e-4)
    with torch.no_grad():
        model.policy_head.out.bias.sub_(delta)
    assert float(trainer.compute_anchor_l2_loss().item()) == pytest.approx(0.0, abs=1e-12)

    # 3b. Loss strictly drops over 8 steps on a fixed real minibatch & oracle_critic stays bit-identical!
    fixed_batch = next(ds.iter_action_budget_batches(max_action_tokens=4096, max_steps=64, shuffle=False, device=device_str))
    losses: list[float] = []
    for _ in range(8):
        res = trainer.train_step(fixed_batch)
        assert res["is_finite"] is True
        assert res["skipped"] is False
        losses.append(res["total_loss"])
    assert losses[-1] < losses[0], f"Expected loss drop on {device_str}, got {losses[0]} -> {losses[-1]}"

    for p in model.oracle_critic_parameters():
        assert p.grad is None
    for k, orig_t in oracle_before.items():
        assert torch.equal(model.state_dict()[k].detach().cpu(), orig_t), f"oracle_critic.{k} mutated!"

    # 3c. Singleton-only (N_t == 1) batch: masked cleanly, policy_loss == 0.0, zero NaN/Inf, detach_v_pub check!
    sing_b = 4
    singleton_batch = CSRSupervisedBatch(
        state_feats=fixed_batch.state_feats[:sing_b].clone(),
        history=fixed_batch.history[:sing_b].clone(),
        flat_actions=fixed_batch.flat_actions[:sing_b].clone(),
        offsets=torch.arange(sing_b + 1, dtype=torch.int64, device=fixed_batch.offsets.device),
        lengths=torch.ones(sing_b, dtype=torch.int64, device=fixed_batch.lengths.device),
        target_local_idx=torch.zeros(sing_b, dtype=torch.int64, device=fixed_batch.target_local_idx.device),
        returns=fixed_batch.returns[:sing_b].clone(),
        belief_dist=fixed_batch.belief_dist[:sing_b].clone(),
        belief_mask=fixed_batch.belief_mask[:sing_b].clone(),
        belief_bombs=fixed_batch.belief_bombs[:sing_b].clone(),
        decision_mask=torch.zeros(sing_b, dtype=torch.bool, device=fixed_batch.decision_mask.device),
        is_pass_target=torch.ones(sing_b, dtype=torch.bool, device=fixed_batch.is_pass_target.device),
        is_free_lead=torch.zeros(sing_b, dtype=torch.bool, device=fixed_batch.is_free_lead.device),
        domain_id=fixed_batch.domain_id[:sing_b].clone(),
        step_indices=torch.arange(sing_b, dtype=torch.int64, device=fixed_batch.step_indices.device),
    )
    res_sing = trainer.train_step(singleton_batch)
    assert res_sing["is_finite"] is True
    assert res_sing["skipped"] is False
    assert res_sing["multi_choice_steps"] == 0
    assert res_sing["policy_loss"] == 0.0
    assert math.isfinite(res_sing["grad_norm"])

    # Verify detach_v_pub=True isolates state_encoder from V_pub gradients on all-singleton batch with belief_coef=0.
    iso_cfg = replace(sup_cfg, belief_coef=0.0, anchor_l2_coef=0.0, logit_l2_coef=0.0, detach_v_pub=True)
    iso_trainer = SupervisedTrainer(DanKSv4Net(cfg_m, deploy_only=False), iso_cfg, device=device_str)
    iso_trainer.optimizer.zero_grad(set_to_none=True)
    iso_loss, _, iso_ok = iso_trainer._compute_losses(iso_trainer._move_batch(singleton_batch), include_anchor=False)
    assert iso_ok
    iso_loss.backward()
    v_pub_grad_norm = sum(float(p.grad.abs().sum().item()) for p in iso_trainer.model.v_pub_parameters() if p.grad is not None)
    state_enc_grad_norm = sum(
        float(p.grad.abs().sum().item()) for p in iso_trainer.model.state_encoder.parameters() if p.grad is not None
    )
    assert v_pub_grad_norm > 0.0
    assert state_enc_grad_norm == 0.0

    # 3d. Non-finite guard skips poisoned batch cleanly without modifying ANY parameter!
    before_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    prev_step = trainer.global_step
    prev_skips = trainer.skipped_non_finite_steps

    bad_state = fixed_batch.state_feats.clone()
    bad_state[0, 0] = float("nan")
    poisoned_batch = replace(fixed_batch, state_feats=bad_state)
    res_bad = trainer.train_step(poisoned_batch)
    assert res_bad["is_finite"] is False
    assert res_bad["skipped"] is True
    assert trainer.global_step == prev_step
    assert trainer.skipped_non_finite_steps == prev_skips + 1
    for k, orig_t in before_sd.items():
        assert torch.equal(model.state_dict()[k].detach().cpu(), orig_t), f"Weight {k} corrupted on NaN step!"

    # 3e. fit() + AtomicCheckpointManager + resume (including CUDA AdamW step tensor normalization!)
    ckpt_mgr = AtomicCheckpointManager(local_dir=tmp_path / f"ckpt_{device_str}")
    fit1 = trainer.fit(ds, ds, ckpt_manager=ckpt_mgr, max_batches_per_epoch=1, max_val_batches=1)
    assert fit1["epochs_completed"] >= 1
    assert ckpt_mgr.best_path.is_file()
    assert ckpt_mgr.latest_path.is_file()

    # Resume for 1 additional epoch
    trainer2 = SupervisedTrainer(
        DanKSv4Net(cfg_m, deploy_only=False),
        replace(sup_cfg, epochs=fit1["epochs_completed"] + 1),
        device=device_str,
    )
    fit2 = trainer2.fit(ds, ds, ckpt_manager=ckpt_mgr, resume=True, max_batches_per_epoch=1, max_val_batches=1)
    assert fit2["global_step"] >= fit1["global_step"]


def test_3_supervised_trainer_cpu_and_cuda_bf16_guards(tmp_path: Path) -> None:
    shard_dir = tmp_path / "tc_small"
    extract_csr_shards(
        TENCENT_TRAIN_JSONL,
        shard_dir,
        seat_filter="human_seats",
        manifest_path=MANIFEST_PATH,
        max_games=3,
        num_workers=1,
    )
    ds = CSRSupervisedDataset(shard_dir)

    _run_trainer_checks("cpu", False, ds, tmp_path)

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        _run_trainer_checks("cuda", True, ds, tmp_path)


# ---------------------------------------------------------------------------
# Test 4: Platt Temperature Calibration & Policy-Head Weight Baking
# ---------------------------------------------------------------------------


def test_4_platt_temperature_calibration_and_policy_head_baking(tmp_path: Path) -> None:
    # 4a. Exact synthetic overconfident & underconfident logit tests
    rng = np.random.default_rng(2026)
    true_logits_list: list[np.ndarray] = []
    lengths_list: list[int] = []
    targets_list: list[int] = []
    for _ in range(400):
        n = int(rng.integers(3, 18))
        z_true = rng.normal(0.0, 1.2, size=n)
        p_true = np.exp(z_true - z_true.max())
        p_true /= p_true.sum()
        y = int(rng.choice(n, p=p_true))
        true_logits_list.append(z_true)
        lengths_list.append(n)
        targets_list.append(y)

    z_true_flat = torch.from_numpy(np.concatenate(true_logits_list)).to(torch.float64)
    offsets = torch.zeros(len(lengths_list) + 1, dtype=torch.int64)
    torch.cumsum(torch.tensor(lengths_list, dtype=torch.int64), dim=0, out=offsets[1:])
    targets = torch.tensor(targets_list, dtype=torch.int64)

    # Overconfident logits (2.5x too sharp -> optimal T* ~ 2.5)
    cal_over = solve_platt_temperature_from_logits(z_true_flat * 2.5, offsets, targets, t_min=0.3, t_max=3.0)
    assert 1.8 <= cal_over["temperature"] <= 3.0
    assert cal_over["nll_after"] < cal_over["nll_before"] - 0.1
    assert cal_over["ece_after"] < cal_over["ece_before"]

    # Underconfident logits (0.4x too flat -> optimal T* ~ 0.4)
    cal_under = solve_platt_temperature_from_logits(z_true_flat * 0.4, offsets, targets, t_min=0.3, t_max=3.0)
    assert 0.3 <= cal_under["temperature"] <= 0.65
    assert cal_under["nll_after"] < cal_under["nll_before"] - 0.05

    # 4b. Real DanKSv4Net + real val shards + exact < 1e-5 parity after baking!
    val_dir = tmp_path / "tc_val"
    extract_csr_shards(
        TENCENT_VAL_JSONL,
        val_dir,
        seat_filter="human_seats",
        manifest_path=MANIFEST_PATH,
        max_games=3,
        num_workers=1,
    )
    val_ds = CSRSupervisedDataset(val_dir)

    torch.manual_seed(7)
    model = DanKSv4Net(_tiny_model_config(), deploy_only=True)
    # Amplify policy head weights to create severe miscalibration
    with torch.no_grad():
        model.policy_head.out.weight.mul_(25.0)
        model.policy_head.out.bias.fill_(0.5)

    cal = calibrate_temperature_platt(model, val_ds, device="cpu", t_min=0.3, t_max=3.0)
    t_star = cal["temperature"]
    assert 0.3 <= t_star <= 3.0
    assert cal["nll_after"] <= cal["nll_before"] + 1e-9
    assert cal["num_multi_choice_turns"] > 0

    probe = next(val_ds.iter_action_budget_batches(max_action_tokens=4096, max_steps=64, shuffle=False, device="cpu"))
    model.eval()
    with torch.inference_mode():
        logits_before = model.forward_public(
            probe.state_feats, probe.history, probe.flat_actions, probe.offsets, return_belief=False
        ).flat_logits.clone()

    bake_info = bake_temperature_into_policy_head(model, t_star)
    assert bake_info["temperature_baked"] == pytest.approx(t_star)

    with torch.inference_mode():
        logits_after = model.forward_public(
            probe.state_feats, probe.history, probe.flat_actions, probe.offsets, return_belief=False
        ).flat_logits

    max_diff = float((logits_after - (logits_before / t_star)).abs().max().item())
    assert max_diff < 1e-5, f"Baked policy_head parity drift too large: {max_diff}"


# ---------------------------------------------------------------------------
# Test 5: Shared Blind Dual-Metric Evaluator & 9-Case Canary Evaluator
# ---------------------------------------------------------------------------


def test_5_evaluate_blind_47_blind_100_and_canary_9() -> None:
    torch.manual_seed(11)
    model = DanKSv4Net(_tiny_model_config(), deploy_only=True)

    for label, blind_path in (("blind_47", BLIND_47_JSONL), ("blind_100", BLIND_100_JSONL)):
        res = evaluate_blind_dataset(
            model,
            blind_path,
            device="cpu",
            max_games=3,
            seat_filter="human_seats",
            manifest_path=MANIFEST_PATH,
        )
        # Strictly JSON-serializable without NaN/Inf
        json.dumps(res, allow_nan=False)

        assert res["games"] == 3, f"{label} wrong games"
        assert res["canonical_miss_count"] == 0
        assert res["total_turns"] >= res["multi_choice_turns"] > 0
        assert res["multi_choice_non_pass_turns"] > 0
        assert res["follow_turns"] > 0

        for acc_key in (
            "all_top1_acc",
            "multi_choice_top1_acc",
            "multi_choice_non_pass_top1_acc",
            "pass_play_acc",
            "ece_15bin",
        ):
            val = res[acc_key]
            assert 0.0 <= val <= 1.0, f"{label}.{acc_key}={val}"
        assert math.isfinite(res["multi_choice_nll"]) and res["multi_choice_nll"] > 0.0

        ba = res["behavioral_alignment"]
        for side in ("human", "model"):
            assert 0.0 <= ba[side]["pass_rate"] <= 1.0
            assert 0.0 <= ba[side]["bomb_rate"] <= 1.0
            assert 0.0 <= ba[side]["sf_rate"] <= 1.0
            lkd = ba[side]["lead_kind_dist"]
            assert tuple(lkd.keys()) == LEAD_KIND_BUCKETS
            assert sum(lkd.values()) == pytest.approx(1.0, abs=1e-6)
        assert ba["l1_distance"] >= 0.0

    # All 9 frozen real-game canary cases with explicit 108-card conservation verification!
    canary_res = evaluate_canary_9(model, canary_path=CANARY_PATH, device="cpu")
    json.dumps(canary_res, allow_nan=False)
    assert canary_res["total"] == 9
    assert canary_res["all_conservation_ok"] is True
    assert 0 <= canary_res["passed_count"] <= 9
    assert canary_res["pass_rate"] == pytest.approx(canary_res["passed_count"] / 9.0)
    assert len(canary_res["cases"]) == 9
    for c in canary_res["cases"]:
        assert c["conservation_ok"] is True
        assert c["is_legal"] is True
        assert c["num_canonical_actions"] >= 1


# ---------------------------------------------------------------------------
# Test 6: End-to-End phase2_pipeline.py --smoke + Drive Sync + Resume
# ---------------------------------------------------------------------------


def test_6_phase2_pipeline_end_to_end_smoke_and_resume(tmp_path: Path) -> None:
    work_dir = tmp_path / "local_ssd_work"
    drive_dir = tmp_path / "gdrive_sync"
    dev = "cuda" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "cpu"

    rc = pipeline_main(
        [
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
            "--data-dir",
            str(DATA_DIR),
            "--stage",
            "all",
            "--smoke",
            "--device",
            dev,
            "--amp-dtype",
            "bfloat16",
            "--max-action-tokens",
            "16384",
        ]
    )
    assert rc == 0

    expected_exports = (
        "exports/v4_kscb_pretrain.pt",
        "exports/v4_hco_room_avg_deploy.pt",
        "exports/v4_hco_winner_deploy.pt",
        "exports/v4_bc_init.pt",
        "exports/v4_bc_deploy.pt",
        "phase2_scorecard.json",
    )
    for rel in expected_exports:
        assert (work_dir / rel).is_file(), f"Missing local artifact: {rel}"
        assert (drive_dir / rel).is_file(), f"Missing Drive-synced artifact: {rel}"

    # Verify deploy checkpoints strictly strip oracle_critic.*, retain belief_head when use_belief_in_actor=True,
    # and load strictly under weights_only=True
    for dep_name in (
        "exports/v4_hco_room_avg_deploy.pt",
        "exports/v4_hco_winner_deploy.pt",
        "exports/v4_bc_deploy.pt",
    ):
        dep_model, dep_meta = load_deploy_checkpoint(work_dir / dep_name, map_location="cpu")
        assert dep_model.deploy_only is True
        assert dep_model.oracle_critic is None
        assert not any(k.startswith("oracle_critic.") for k in dep_model.state_dict().keys())
        if dep_model.config.use_belief_in_actor:
            assert dep_model.belief_head is not None
            assert dep_model.belief_actor_proj is not None
        else:
            assert dep_model.belief_head is None
            assert not any(k.startswith("belief_head.") for k in dep_model.state_dict().keys())
        if "hco_" in dep_name:
            assert "platt_calibration" in dep_meta
            assert 0.3 <= dep_meta["platt_calibration"]["temperature"] <= 3.0
        assert dep_meta.get("smoke") is True

    # Verify v4_kscb_pretrain.pt & v4_bc_init.pt record smoke=True and preserve full modules!
    _, pre_meta = load_full_checkpoint(work_dir / "exports/v4_kscb_pretrain.pt", map_location="cpu")
    assert pre_meta.get("smoke") is True
    bc_full, bc_meta = load_full_checkpoint(work_dir / "exports/v4_bc_init.pt", map_location="cpu")
    assert bc_full.deploy_only is False
    assert bc_full.belief_head is not None
    assert bc_full.oracle_critic is not None
    assert bc_meta.get("oracle_critic_fresh_verified") is True
    assert bc_meta.get("smoke") is True

    # Verify phase2_scorecard.json
    scorecard = json.loads((work_dir / "phase2_scorecard.json").read_text(encoding="utf-8"))
    assert scorecard["schema"] == "danks_v4_phase2_scorecard_v1"
    assert scorecard["smoke"] is True
    assert set(scorecard["models"].keys()) == {"v4_hco_room_avg", "v4_hco_winner", "v4_bc_deploy"}
    for m_name, m_rep in scorecard["models"].items():
        assert m_rep["blind_47"]["games"] == 3
        assert m_rep["blind_47"]["canonical_miss_count"] == 0
        assert m_rep["blind_100"]["games"] == 3
        assert m_rep["blind_100"]["canonical_miss_count"] == 0
        assert m_rep["canary_9"]["total"] == 9
        assert m_rep["canary_9"]["all_conservation_ok"] is True

    # Verify --resume skips completed stages cleanly (and can pull from Drive if local exports cleared!)
    res_resume = run_phase2_pipeline(
        work_dir=work_dir,
        drive_dir=drive_dir,
        data_dir=DATA_DIR,
        stage="all",
        smoke=True,
        device=dev,
        resume=True,
    )
    for st in ("kscb_pretrain", "hco_room_avg", "hco_winner", "bc_init"):
        assert res_resume["stages"][st]["skipped_existing"] is True

    # Finding 3: Guard --resume against mixing --smoke artifacts into a full (smoke=False) run!
    with pytest.raises(ValueError, match="max_games"):
        run_phase2_pipeline(
            work_dir=work_dir,
            drive_dir=drive_dir,
            data_dir=DATA_DIR,
            stage="extract",
            smoke=False,
            device=dev,
            resume=True,
        )
    with pytest.raises(ValueError, match="smoke"):
        run_phase2_pipeline(
            work_dir=work_dir,
            drive_dir=drive_dir,
            data_dir=DATA_DIR,
            stage="kscb_pretrain",
            smoke=False,
            device=dev,
            resume=True,
        )
    # Also verify mid-epoch trainer checkpoint (latest_trainer_state.pt) refuses smoke->full resume!
    (work_dir / "exports/v4_kscb_pretrain.pt").unlink()
    (drive_dir / "exports/v4_kscb_pretrain.pt").unlink()
    with pytest.raises(ValueError, match="smoke"):
        run_phase2_pipeline(
            work_dir=work_dir,
            drive_dir=drive_dir,
            data_dir=DATA_DIR,
            stage="kscb_pretrain",
            smoke=False,
            device=dev,
            resume=True,
        )


# ---------------------------------------------------------------------------
# Test 7: Focused Audit-Fix Regression Suite (Findings 1, 2, 5)
# ---------------------------------------------------------------------------


def test_7_audit_fixes_sync_stalls_stale_best_foreach_l2sp_and_resume_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard_dir = tmp_path / "tc_audit"
    extract_csr_shards(
        TENCENT_TRAIN_JSONL,
        shard_dir,
        seat_filter="human_seats",
        manifest_path=MANIFEST_PATH,
        max_games=2,
        num_workers=1,
    )
    ds = CSRSupervisedDataset(shard_dir)
    cfg_m = _tiny_model_config()
    batch = next(ds.iter_action_budget_batches(max_action_tokens=4096, max_steps=32, shuffle=False, device="cpu"))

    # --- Finding 1: Eliminated 90+ .item() stalls + clip_grad_norm_ catches NaN & -Inf grads ---
    import inspect

    sync_dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(101)
    model = DanKSv4Net(cfg_m, deploy_only=False)
    trainer = SupervisedTrainer(
        model,
        SupervisedConfig(
            use_amp=(sync_dev == "cuda"),
            amp_dtype="bfloat16",
            lr=1e-3,
            anchor_l2_coef=1e-2,
            belief_coef=0.15,
            v_pub_coef=0.25,
            logit_l2_coef=1e-4,
        ),
        device=sync_dev,
    )
    assert len(trainer._public_params) >= 50
    sync_batch = next(
        ds.iter_action_budget_batches(max_action_tokens=4096, max_steps=32, shuffle=False, device=sync_dev)
    )

    orig_item = torch.Tensor.item
    trainer_item_calls = 0
    cuda_item_calls = 0

    def _counting_item(self_t: torch.Tensor):
        nonlocal trainer_item_calls, cuda_item_calls
        if self_t.device.type == "cuda":
            cuda_item_calls += 1
        frame = inspect.currentframe()
        caller_file = frame.f_back.f_code.co_filename if (frame and frame.f_back) else ""
        if caller_file.endswith("supervised_trainer.py"):
            trainer_item_calls += 1
        return orig_item(self_t)

    monkeypatch.setattr(torch.Tensor, "item", _counting_item)
    step_res = trainer.train_step(sync_batch)
    monkeypatch.setattr(torch.Tensor, "item", orig_item)
    assert step_res["is_finite"] is True
    assert trainer_item_calls <= 3, (
        f"Too many .item() calls in supervised_trainer.py per train_step: {trainer_item_calls}"
    )
    if sync_dev == "cuda":
        assert cuda_item_calls <= 3, (
            f"Too many CUDA-CPU .item() sync stalls per train_step: {cuda_item_calls}"
        )

    # Verify NaN and -Inf injected directly into a parameter gradient are caught cleanly in 1 sync!
    for bad_val in (float("nan"), float("-inf")):
        before_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        prev_step = trainer.global_step
        prev_skips = trainer.skipped_non_finite_steps
        hook = model.policy_head.out.weight.register_hook(
            lambda g, bv=bad_val: torch.full_like(g, bv)
        )
        try:
            res_g = trainer.train_step(sync_batch)
        finally:
            hook.remove()
        assert res_g["is_finite"] is False
        assert res_g["skipped"] is True
        assert res_g["skip_reason"] == "non_finite_grad"
        assert trainer.global_step == prev_step
        assert trainer.skipped_non_finite_steps == prev_skips + 1
        for k, orig_t in before_sd.items():
            assert torch.equal(model.state_dict()[k].detach().cpu(), orig_t)

    # --- Finding 5c: Fused _foreach L2-SP exactness (zero-diff & perturbed value + gradients) ---
    torch.manual_seed(202)
    m_l2 = DanKSv4Net(cfg_m, deploy_only=False)
    t_l2 = SupervisedTrainer(
        m_l2,
        SupervisedConfig(use_amp=False, anchor_l2_coef=0.05),
        device="cpu",
    )
    # Zero diff: value == 0.0 and backward grads == 0.0 (no 0/0 NaN!)
    loss0 = t_l2.compute_anchor_l2_loss()
    assert float(loss0.item()) == pytest.approx(0.0, abs=1e-12)
    loss0.backward()
    for p in t_l2._anchor_params:
        assert p.grad is not None and bool(torch.isfinite(p.grad).all().item())
        assert float(p.grad.abs().max().item()) == 0.0
    t_l2.optimizer.zero_grad(set_to_none=True)

    # Non-zero perturbation: exact match against scalar reference loop (value & grads)
    with torch.no_grad():
        for idx, p in enumerate(t_l2._anchor_params):
            p.add_(0.01 * ((idx % 5) - 2))
    ref_val = 0.5 * 0.05 * sum(
        float((p.detach().float() - anc).square().sum().item())
        for p, anc in t_l2._anchor_pairs
    )
    loss1 = t_l2.compute_anchor_l2_loss()
    assert float(loss1.item()) == pytest.approx(ref_val, rel=1e-4, abs=1e-6)
    loss1.backward()
    for p, anc in t_l2._anchor_pairs:
        expected_grad = 0.05 * (p.detach().float() - anc)
        assert torch.allclose(p.grad, expected_grad, atol=1e-5, rtol=1e-4)

    # --- Finding 2: resume=False MUST NOT inherit stale best_score / reload stale best_model.pt ---
    stale_dir = tmp_path / "stale_ckpt"
    stale_mgr = AtomicCheckpointManager(local_dir=stale_dir)
    sentinel_model = DanKSv4Net(cfg_m, deploy_only=False)
    with torch.no_grad():
        for p in sentinel_model.public_parameters():
            p.fill_(7.77)
    stale_mgr.maybe_save_best(step=999, eval_score=100.0, model=sentinel_model)
    assert stale_mgr.best_score == pytest.approx(100.0)

    # Case 2a: Normal fresh fit(resume=False) resets best_score and replaces stale best_model.pt!
    fresh_mgr = AtomicCheckpointManager(local_dir=stale_dir)
    assert fresh_mgr.best_score == pytest.approx(100.0)  # pre-loaded stale score
    fresh_model = DanKSv4Net(cfg_m, deploy_only=False)
    fresh_trainer = SupervisedTrainer(
        fresh_model,
        SupervisedConfig(use_amp=False, epochs=1, early_stop_patience=2, lr=1e-3),
        device="cpu",
    )
    fresh_trainer.fit(ds, ds, ckpt_manager=fresh_mgr, resume=False, max_batches_per_epoch=1, max_val_batches=1)
    assert fresh_mgr.best_score is not None and fresh_mgr.best_score < 0.0
    assert not torch.allclose(
        fresh_model.policy_head.out.weight.detach().cpu(),
        torch.full_like(fresh_model.policy_head.out.weight.detach().cpu(), 7.77),
    )

    # Case 2b: Fresh fit(resume=False) where EVERY epoch yields NaN monitor_nll MUST NOT reload stale best_model.pt!
    stale_dir2 = tmp_path / "stale_ckpt_nan"
    stale_mgr2 = AtomicCheckpointManager(local_dir=stale_dir2)
    stale_mgr2.maybe_save_best(step=999, eval_score=100.0, model=sentinel_model)
    nan_model = DanKSv4Net(cfg_m, deploy_only=False)
    nan_trainer = SupervisedTrainer(
        nan_model,
        SupervisedConfig(use_amp=False, epochs=1, early_stop_patience=2, lr=1e-3),
        device="cpu",
    )
    monkeypatch.setattr(
        nan_trainer,
        "evaluate_dataset",
        lambda *_a, **_kw: {"multi_choice_nll": float("nan")},
    )
    nan_trainer.fit(ds, ds, ckpt_manager=stale_mgr2, resume=False, max_batches_per_epoch=1, max_val_batches=1)
    assert not torch.allclose(
        nan_model.policy_head.out.weight.detach().cpu(),
        torch.full_like(nan_model.policy_head.out.weight.detach().cpu(), 7.77),
    )

    # --- Finding 5b: Post-early-stop resume runs ZERO extra wasted epochs ---
    es_dir = tmp_path / "early_stop_ckpt"
    es_mgr = AtomicCheckpointManager(local_dir=es_dir)
    es_cfg = SupervisedConfig(use_amp=False, epochs=5, early_stop_patience=1, lr=1e-3)
    es_trainer = SupervisedTrainer(DanKSv4Net(cfg_m, deploy_only=False), es_cfg, device="cpu")
    eval_nlls = iter([1.0, 1.5, 2.0])  # epoch 0 improves (1.0), epoch 1 degrades (1.5) -> early stop!
    monkeypatch.setattr(
        es_trainer,
        "evaluate_dataset",
        lambda *_a, **_kw: {"multi_choice_nll": next(eval_nlls)},
    )
    es_fit1 = es_trainer.fit(ds, ds, ckpt_manager=es_mgr, resume=False, max_batches_per_epoch=1, max_val_batches=1)
    assert es_fit1["stopped_early"] is True
    assert es_fit1["epochs_completed"] == 2

    es_trainer2 = SupervisedTrainer(DanKSv4Net(cfg_m, deploy_only=False), es_cfg, device="cpu")
    es_fit2 = es_trainer2.fit(ds, ds, ckpt_manager=es_mgr, resume=True, max_batches_per_epoch=1, max_val_batches=1)
    assert es_fit2["stopped_early"] is True
    assert es_fit2["epochs_completed"] == es_fit1["epochs_completed"]
    assert es_fit2["global_step"] == es_fit1["global_step"]

    # --- Finding 5a: fp16 GradScaler state_dict save & restore on CUDA ---
    if torch.cuda.is_available():
        fp16_dir = tmp_path / "fp16_scaler_ckpt"
        fp16_mgr = AtomicCheckpointManager(local_dir=fp16_dir)
        fp16_cfg = SupervisedConfig(
            use_amp=True, amp_dtype="float16", epochs=1, early_stop_patience=2, lr=1e-3
        )
        t_fp16_1 = SupervisedTrainer(DanKSv4Net(cfg_m, deploy_only=False), fp16_cfg, device="cuda")
        assert t_fp16_1._use_grad_scaler is True
        t_fp16_1.scaler.load_state_dict(
            {
                "scale": 2048.0,
                "growth_factor": 2.0,
                "backoff_factor": 0.5,
                "growth_interval": 2000,
                "_growth_tracker": 7,
            }
        )
        t_fp16_1.fit(ds, ds, ckpt_manager=fp16_mgr, resume=False, max_batches_per_epoch=1, max_val_batches=1)
        saved_scale = float(t_fp16_1.scaler.get_scale())
        saved_tracker = int(t_fp16_1.scaler.state_dict()["_growth_tracker"])
        assert saved_scale == pytest.approx(2048.0)
        assert saved_tracker >= 8

        t_fp16_2 = SupervisedTrainer(
            DanKSv4Net(cfg_m, deploy_only=False),
            replace(fp16_cfg, epochs=2),
            device="cuda",
        )
        assert float(t_fp16_2.scaler.get_scale()) != saved_scale
        t_fp16_2.fit(ds, ds, ckpt_manager=fp16_mgr, resume=True, max_batches_per_epoch=1, max_val_batches=1)
        # Resumed scaler must reflect restored scale & growth_tracker (not reset to 65536.0 / 0!).
        assert float(t_fp16_2.scaler.get_scale()) == pytest.approx(saved_scale, rel=1e-5)
        assert int(t_fp16_2.scaler.state_dict()["_growth_tracker"]) > saved_tracker

