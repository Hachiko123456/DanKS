"""End-to-end verification tests for DanKS v5.0 Phase 2 pipeline, V46 zero-copy adapter,
Schema v3 CSRRolloutBuffer, AMP/FableDan utilities, and Watchdog/AtomicCheckpointManager.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest
import torch

_THIS = Path(__file__).resolve()
_V5_ROOT = _THIS.parents[1]
_REPO_ROOT = _THIS.parents[3]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v5.core.schema import (
    ACTION_DIM,
    BELIEF_BOMB_DIM,
    BELIEF_CATS,
    BELIEF_SEATS,
    BELIEF_THREAT_NAMES,
    FULL_STATE_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    NUM_OPPONENT_BUCKETS,
    OPP_BUCKET_V46_CHAMP,
    STATE_DIM,
    V4_ACTION_DIM,
    V4_HISTORY_DIM,
    V4_HISTORY_LEN,
    V4_STATE_DIM,
)
from DanKS_v5.model import amp_utils
from DanKS_v5.model.fabledan_gpu import BatchedTorchFableModel
from DanKS_v5.model.network import DanKSv5Net, ModelConfig, load_deploy_checkpoint
from DanKS_v5.model.v46_adapter import V46ZeroCopyPolicyAdapter, load_v46_adapter
from DanKS_v5.rl.csr_buffer import CSRRolloutBuffer, EpisodeModeScheduler
from DanKS_v5.rl.watchdog import AtomicCheckpointManager, TrainingWatchdog
from DanKS_v5.training.phase2_pipeline import (
    SCORECARD_FILENAME,
    load_full_checkpoint,
)
from DanKS_v5.training.supervised_trainer import (
    CSRSupervisedBatch,
    SupervisedConfig,
    SupervisedTrainer,
    compute_per_action_belief_weight_diagnostics,
)

V46_ITER03_CKPT = _REPO_ROOT / "runs" / "v46_cf_pi_eval" / "v46_r2_iter03_best_cand.pt"


def _make_random_v3_batch(
    batch_size: int,
    lengths: list[int],
    *,
    device: torch.device | str = "cpu",
    seed: int = 1234,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    total_n = sum(lengths)
    state_v3 = torch.rand((batch_size, STATE_DIM), generator=g, dtype=torch.float32)
    # Valid one-hot level in [490:503]
    state_v3[:, 490:503] = 0.0
    state_v3[:, 490] = 1.0
    hist_v3 = torch.rand((batch_size, HISTORY_LEN, HISTORY_DIM), generator=g, dtype=torch.float32)
    hist_v3[:, :, 37] = 1.0  # valid event mask
    act_v3 = torch.rand((total_n, ACTION_DIM), generator=g, dtype=torch.float32)
    # Valid one-hot kind in [54:65] and rank in [65:81]
    act_v3[:, 54:65] = 0.0
    act_v3[:, 55] = 1.0
    act_v3[:, 65:81] = 0.0
    act_v3[:, 66] = 1.0
    offsets = torch.tensor(
        [0] + list(np.cumsum(lengths).tolist()), dtype=torch.int64
    )
    dev = torch.device(device)
    return (
        state_v3.to(dev),
        hist_v3.to(dev),
        act_v3.to(dev),
        offsets.to(dev),
    )


def test_v46_zero_copy_adapter_exact_parity() -> None:
    """Verify V46ZeroCopyPolicyAdapter produces max_abs_diff == 0.0 vs direct DanKSv4Net
    on both B=1 and B=4 batched Schema v3 inputs using v46_r2_iter03_best_cand.pt."""
    assert V46_ITER03_CKPT.is_file(), f"Missing v4.6 checkpoint: {V46_ITER03_CKPT}"

    from DanKS_v4.model.network import load_deploy_checkpoint as load_v4_deploy

    direct_v4, meta_v4 = load_v4_deploy(V46_ITER03_CKPT, map_location="cpu")
    adapter, meta_ad = load_v46_adapter(V46_ITER03_CKPT, map_location="cpu")
    assert isinstance(adapter, V46ZeroCopyPolicyAdapter)
    assert meta_ad == meta_v4
    adapter.eval()
    direct_v4.eval()

    for bsz, lens in ((1, [17]), (4, [9, 14, 1, 22])):
        s3, h3, a3, off = _make_random_v3_batch(bsz, lens, device="cpu", seed=100 + bsz)
        # Confirm true zero-copy slicing views share memory pointer
        assert s3[:, :V4_STATE_DIM].data_ptr() == s3.data_ptr()
        assert a3[:, :V4_ACTION_DIM].data_ptr() == a3.data_ptr()

        with torch.no_grad():
            out_ad = adapter.forward_public(s3, h3, a3, off, return_belief=True, detach_v_pub=True)
            out_v4 = direct_v4.forward_public(
                s3[:, :V4_STATE_DIM],
                h3[:, -V4_HISTORY_LEN:, :V4_HISTORY_DIM],
                a3[:, :V4_ACTION_DIM],
                off,
                return_belief=True,
                detach_v_pub=True,
            )

        diff_logits = float((out_ad.flat_logits - out_v4.flat_logits).abs().max().item())
        diff_vpub = float((out_ad.v_pub - out_v4.v_pub).abs().max().item())
        assert diff_logits == 0.0, f"CPU B={bsz} logits max_abs_diff={diff_logits}"
        assert diff_vpub == 0.0, f"CPU B={bsz} v_pub max_abs_diff={diff_vpub}"
        assert out_ad.flat_logits.shape == (sum(lens),)
        assert out_ad.v_pub.shape == (bsz,)
        assert out_ad.belief_dist_logits is not None and out_ad.belief_dist_logits.shape == (bsz, 3, 16)
        assert out_ad.belief_bomb_logits is not None and out_ad.belief_bomb_logits.shape == (bsz, 6)

    # Verify act_single_step (both N=1 short-circuit and N>1 greedy match)
    s1, h1, a1, _ = _make_random_v3_batch(1, [1], device="cpu", seed=77)
    step_sing = adapter.act_single_step(s1[0].numpy(), h1[0].numpy(), a1.numpy(), temperature=0.0)
    assert step_sing.skipped_nn is True and step_sing.chosen_idx == 0 and step_sing.logp == 0.0

    s_m, h_m, a_m, _ = _make_random_v3_batch(1, [12], device="cpu", seed=88)
    step_ad = adapter.act_single_step(s_m[0].numpy(), h_m[0].numpy(), a_m.numpy(), temperature=0.0)
    step_v4 = direct_v4.act_single_step(
        s_m[0, :V4_STATE_DIM].numpy(),
        h_m[0, -V4_HISTORY_LEN:, :V4_HISTORY_DIM].numpy(),
        a_m[:, :V4_ACTION_DIM].numpy(),
        temperature=0.0,
    )
    assert step_ad.skipped_nn is False
    assert step_ad.chosen_idx == step_v4.chosen_idx
    assert abs(step_ad.logp - step_v4.logp) == 0.0
    assert step_ad.v_pub is not None and step_v4.v_pub is not None
    assert abs(step_ad.v_pub - step_v4.v_pub) == 0.0

    # Verify CUDA .to("cuda") + exact B=1 parity & B=4 numerical parity
    if torch.cuda.is_available():
        adapter.to("cuda").eval()
        direct_v4.to("cuda").eval()
        for bsz, lens in ((1, [19]), (4, [7, 13, 2, 16])):
            s3, h3, a3, off = _make_random_v3_batch(bsz, lens, device="cuda", seed=200 + bsz)
            with torch.no_grad():
                out_ad = adapter.forward_public(s3, h3, a3, off, return_belief=False)
                out_v4 = direct_v4.forward_public(
                    s3[:, :V4_STATE_DIM],
                    h3[:, -V4_HISTORY_LEN:, :V4_HISTORY_DIM],
                    a3[:, :V4_ACTION_DIM],
                    off,
                    return_belief=False,
                )
            diff_logits = float((out_ad.flat_logits - out_v4.flat_logits).abs().max().item())
            diff_vpub = float((out_ad.v_pub - out_v4.v_pub).abs().max().item())
            if bsz == 1:
                assert diff_logits == 0.0, f"CUDA B=1 logits diff={diff_logits}"
                assert diff_vpub == 0.0, f"CUDA B=1 v_pub diff={diff_vpub}"
            else:
                assert diff_logits <= 1e-5, f"CUDA B=4 logits diff={diff_logits}"
                assert diff_vpub <= 1e-5, f"CUDA B=4 v_pub diff={diff_vpub}"


def test_amp_utils_and_fabledan_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AMP hardware selection (CPU, Ampere BF16, T4 FP16) & BatchedTorchFableModel."""
    en_cpu, dt_cpu, sc_cpu = amp_utils.resolve_amp_config("cpu")
    assert (en_cpu, dt_cpu, sc_cpu) == (False, torch.float32, False)

    if torch.cuda.is_available():
        en_gpu, dt_gpu, sc_gpu = amp_utils.resolve_amp_config("cuda", requested_dtype="auto")
        assert en_gpu is True
        assert dt_gpu in (torch.bfloat16, torch.float16)
        assert sc_gpu == (dt_gpu == torch.float16)

    # Simulate T4 (sm_75) -> FP16 + GradScaler
    monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev: (7, 5))
    en_t4, dt_t4, sc_t4 = amp_utils.resolve_amp_config("cuda", requested_dtype="auto")
    assert (en_t4, dt_t4, sc_t4) == (True, torch.float16, True)

    # Synthetic minimal FableDan archive forward check
    d_m, n_heads, qk_d, v_d, feat_d, vocab, max_seq = 32, 2, 16, 16, 80, 64, 32
    rng = np.random.default_rng(7)
    arrays: dict[str, np.ndarray] = {
        "__config__": np.array(
            [f"n_blocks=1", f"n_heads={n_heads}", f"qk_dim={qk_d}", f"v_dim={v_d}"]
        ),
        "token_emb.weight": rng.normal(0, 0.1, (vocab, d_m)).astype(np.float32),
        "rope_cos": np.ones((max_seq, qk_d // 2), dtype=np.float32),
        "rope_sin": np.zeros((max_seq, qk_d // 2), dtype=np.float32),
        "final_norm.weight": np.ones((d_m,), dtype=np.float32),
        "blocks.0.attn_norm.weight": np.ones((d_m,), dtype=np.float32),
        "blocks.0.attn.q_proj.weight": rng.normal(0, 0.1, (n_heads * qk_d, d_m)).astype(np.float32),
        "blocks.0.attn.k_proj.weight": rng.normal(0, 0.1, (n_heads * qk_d, d_m)).astype(np.float32),
        "blocks.0.attn.v_proj.weight": rng.normal(0, 0.1, (n_heads * v_d, d_m)).astype(np.float32),
        "blocks.0.attn.q_norm.weight": np.ones((qk_d,), dtype=np.float32),
        "blocks.0.attn.k_norm.weight": np.ones((qk_d,), dtype=np.float32),
        "blocks.0.attn.out_proj.weight": rng.normal(0, 0.1, (d_m, n_heads * v_d)).astype(np.float32),
        "blocks.0.ffn_norm.weight": np.ones((d_m,), dtype=np.float32),
        "blocks.0.ffn.gate_proj.weight": rng.normal(0, 0.1, (d_m * 2, d_m)).astype(np.float32),
        "blocks.0.ffn.up_proj.weight": rng.normal(0, 0.1, (d_m * 2, d_m)).astype(np.float32),
        "blocks.0.ffn.down_proj.weight": rng.normal(0, 0.1, (d_m, d_m * 2)).astype(np.float32),
        "hand_mlp.0.weight": rng.normal(0, 0.1, (32, feat_d)).astype(np.float32),
        "hand_mlp.0.bias": np.zeros((32,), dtype=np.float32),
        "q_head.0.weight": rng.normal(0, 0.1, (16, d_m + 32)).astype(np.float32),
        "q_head.0.bias": np.zeros((16,), dtype=np.float32),
        "q_head.2.weight": rng.normal(0, 0.1, (1, 16)).astype(np.float32),
        "q_head.2.bias": np.zeros((1,), dtype=np.float32),
    }
    fable = BatchedTorchFableModel(arrays)
    tokens = torch.randint(0, vocab, (3, 10), dtype=torch.int64)
    seq_lens = torch.tensor([4, 7, 10], dtype=torch.int64)
    flat_feats = torch.randn((12, feat_d), dtype=torch.float32)
    offsets = torch.tensor([0, 3, 8, 12], dtype=torch.int64)
    chosen, q_vals = fable.select_actions(tokens, seq_lens, flat_feats, offsets, temperature=0.0)
    assert chosen.shape == (3,)
    assert q_vals.shape == (12,)
    assert bool(torch.isfinite(q_vals).all().item())


def test_csr_rollout_buffer_v3_shapes_and_gae() -> None:
    """Verify CSRRolloutBuffer Schema v3 shapes (606/144/128x42/698/15/5 buckets) and per-seat GAE."""
    buf = CSRRolloutBuffer.for_schema_v3()
    assert buf.state_dim == STATE_DIM == 606
    assert buf.action_dim == ACTION_DIM == 144
    assert buf.history_len == HISTORY_LEN == 128
    assert buf.history_dim == HISTORY_DIM == 42
    assert buf.full_state_dim == FULL_STATE_DIM == 698
    assert buf.belief_bombs_dim == BELIEF_BOMB_DIM == 15
    assert buf.num_opponent_buckets == NUM_OPPONENT_BUCKETS == 5

    rng = np.random.default_rng(42)
    # Episode 0, seat 0: 3 steps (middle step forced singleton N=1), terminal reward +1.0, bucket 4 (v46_champ)
    specs = [
        (0, 0, 5, 0.2, 0.0, False, 0, OPP_BUCKET_V46_CHAMP),
        (0, 0, 1, 0.5, 0.0, False, 0, OPP_BUCKET_V46_CHAMP),
        (0, 0, 4, 0.7, 1.0, True, 0, OPP_BUCKET_V46_CHAMP),
        # Episode 0, seat 2: 2 steps, terminal reward -0.5, bucket 1
        (0, 2, 6, -0.1, 0.0, False, 1, 1),
        (0, 2, 3, -0.4, -0.5, True, 1, 1),
    ]
    for ep, seat, n_act, old_v, rew, done, pm, opp_b in specs:
        buf.add(
            action_feats=rng.standard_normal((n_act, ACTION_DIM)).astype(np.float32),
            state_feats=rng.standard_normal((STATE_DIM,)).astype(np.float32),
            history=rng.standard_normal((HISTORY_LEN, HISTORY_DIM)).astype(np.float32),
            full_state=rng.standard_normal((FULL_STATE_DIM,)).astype(np.float32),
            partner_mode=pm,
            episode_id=ep,
            seat_id=seat,
            chosen_local_idx=0,
            old_logp=-0.5 if n_act > 1 else 0.0,
            old_value=old_v,
            reward=rew,
            done=done,
            belief_dist=np.full((BELIEF_SEATS, BELIEF_CATS), 1.0 / 3.0, dtype=np.float32),
            belief_mask=np.ones((BELIEF_CATS,), dtype=np.float32),
            belief_bombs=rng.integers(0, 2, size=(BELIEF_BOMB_DIM,)).astype(np.float32),
            opponent_bucket=opp_b,
        )

    # Reject out-of-range opponent_bucket == 5
    with pytest.raises(ValueError, match="opponent_bucket"):
        buf.add(
            action_feats=np.zeros((2, ACTION_DIM), dtype=np.float32),
            state_feats=np.zeros((STATE_DIM,), dtype=np.float32),
            history=np.zeros((HISTORY_LEN, HISTORY_DIM), dtype=np.float32),
            full_state=np.zeros((FULL_STATE_DIM,), dtype=np.float32),
            partner_mode=0,
            episode_id=9,
            seat_id=0,
            chosen_local_idx=0,
            old_logp=-0.69,
            old_value=0.0,
            reward=0.0,
            done=True,
            opponent_bucket=5,
        )

    gae_out = buf.compute_per_seat_gae(
        gamma=1.0,
        gae_lambda=0.95,
        normalize_adv=True,
        normalize_by_regime=True,
        min_regime_bucket_size=2,
    )
    assert gae_out["num_trajectories"] == 2
    assert buf.decision_mask is not None
    # Step index 1 is a forced singleton (N=1) -> normalized advantage MUST be exactly 0.0
    assert buf.decision_mask[1] == False  # noqa: E712
    assert float(buf.advantages[1]) == 0.0  # type: ignore[index]
    # Exact manual GAE check on terminal step of seat 0 (index 2): delta = 1.0 - 0.7 = 0.3, return = 1.0
    assert abs(float(buf.raw_advantages[2]) - 0.3) < 1e-6  # type: ignore[index]
    assert abs(float(buf.returns[2]) - 1.0) < 1e-6  # type: ignore[index]
    # Exact manual GAE check on terminal step of seat 2 (index 4): delta = -0.5 - (-0.4) = -0.1, return = -0.5
    assert abs(float(buf.raw_advantages[4]) - (-0.1)) < 1e-6  # type: ignore[index]
    assert abs(float(buf.returns[4]) - (-0.5)) < 1e-6  # type: ignore[index]

    mbs = list(buf.iter_action_budget_minibatches(max_action_tokens=1024, max_steps=16, shuffle=False))
    assert len(mbs) == 1
    mb = mbs[0]
    assert mb.state_feats.shape == (5, STATE_DIM)
    assert mb.history.shape == (5, HISTORY_LEN, HISTORY_DIM)
    assert mb.flat_actions.shape == (5 + 1 + 4 + 6 + 3, ACTION_DIM)
    assert mb.full_state.shape == (5, FULL_STATE_DIM)
    assert mb.belief_bombs.shape == (5, BELIEF_BOMB_DIM)
    assert mb.opponent_bucket is not None and int(mb.opponent_bucket[0].item()) == OPP_BUCKET_V46_CHAMP

    sched = EpisodeModeScheduler(target_wild_grad_ratio=0.50, seed=0)
    assert abs(sched.wild_game_prob - (2.0 / 3.0)) < 1e-9
    assert sched.v5_seats_for_mode(0) == 1 and sched.v5_seats_for_mode(1) == 2


def test_watchdog_and_atomic_checkpoint_manager() -> None:
    """Verify TrainingWatchdog breakers & protected best_model.pt + remote Drive mirroring."""
    wd = TrainingWatchdog()
    d_nan = wd.check_update(step=1, loss=float("nan"))
    assert d_nan.action == "halt" and "non_finite_loss" in d_nan.triggers
    state = wd.state_dict()
    wd2 = TrainingWatchdog()
    wd2.load_state_dict(state)
    assert wd2.last_step == 1

    model = DanKSv5Net(ModelConfig.compact(), deploy_only=True)
    with tempfile.TemporaryDirectory() as td:
        local_dir = Path(td) / "local"
        remote_dir = Path(td) / "drive"
        mgr = AtomicCheckpointManager(local_dir, remote_dir=remote_dir, min_delta=1e-4)
        assert mgr.maybe_save_best(step=1, eval_score=-1.5, model=model) is True
        # Degraded score MUST NOT overwrite best_model.pt
        assert mgr.maybe_save_best(step=2, eval_score=-1.8, model=model) is False
        assert mgr.best_step == 1
        assert (remote_dir / mgr.BEST_FILENAME).is_file()
        assert (remote_dir / mgr.BEST_META_FILENAME).is_file()


def test_supervised_trainer_grad_accum_and_oracle_isolation() -> None:
    """Verify grad_accum_steps + belief_coef=0.25 updates public params while oracle_critic is untouched."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DanKSv5Net(ModelConfig.compact(), deploy_only=False)
    oracle_before = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if k.startswith("oracle_critic.")
    }
    assert len(oracle_before) > 0

    cfg = SupervisedConfig(
        use_amp=(device.type == "cuda"),
        amp_dtype="auto",
        max_action_tokens=2048,
        max_steps_per_batch=16,
        grad_accum_steps=2,
        belief_coef=0.25,
        epochs=1,
    )
    trainer = SupervisedTrainer(model, cfg, device=device)

    class _DummyDS:
        def iter_action_budget_batches(self, **kwargs):
            for i in range(3):
                s, h, a, off = _make_random_v3_batch(2, [4, 5], device="cpu", seed=500 + i)
                yield CSRSupervisedBatch(
                    state_feats=s,
                    history=h,
                    flat_actions=a,
                    offsets=off,
                    lengths=torch.tensor([4, 5], dtype=torch.int64),
                    target_local_idx=torch.tensor([1, 2], dtype=torch.int64),
                    returns=torch.tensor([0.5, -0.5], dtype=torch.float32),
                    belief_dist=torch.full((2, BELIEF_SEATS, BELIEF_CATS), 1.0 / 3.0),
                    belief_mask=torch.ones((2, BELIEF_CATS)),
                    belief_bombs=torch.randint(0, 2, (2, BELIEF_BOMB_DIM)).float(),
                    decision_mask=torch.tensor([True, True]),
                    is_pass_target=torch.tensor([False, False]),
                    is_free_lead=torch.tensor([True, False]),
                    step_hist_len=torch.tensor([12, 75], dtype=torch.int64),
                    domain_id=torch.tensor([0, 1], dtype=torch.int64),
                    step_indices=torch.tensor([2 * i, 2 * i + 1], dtype=torch.int64),
                )

    ep_res = trainer.train_epoch(_DummyDS(), epoch_seed=0)
    # 3 microbatches with grad_accum_steps=2 -> 2 optimizer steps (window of 2 + tail flush of 1)
    assert ep_res["num_batches"] == 3
    assert ep_res["optimizer_steps"] == 2
    assert ep_res["skipped_batches"] == 0
    assert math.isfinite(ep_res["total_loss"]) and math.isfinite(ep_res["belief_kl"])

    # Verify OracleCriticV5 remained 100% bit-identical with zero gradients
    for p in model.oracle_critic_parameters():
        assert p.grad is None
    cur_sd = model.state_dict()
    for k, orig in oracle_before.items():
        assert torch.equal(cur_sd[k].detach().cpu(), orig), f"oracle_critic mutated: {k}"

    diag = compute_per_action_belief_weight_diagnostics(model)
    assert diag["enabled"] is True and diag["belief_dim"] == 16 and len(diag["per_channel_l2_norms"]) == 16


def test_phase2_pipeline_smoke_cuda_e2e() -> None:
    """Run phase2_pipeline.py --stage all --smoke --device cuda end-to-end on RTX 3050 Ti
    and verify all exports, untouched OracleCriticV5, Drive sync, and phase2_scorecard_v50.json."""
    dev_arg = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline_script = _V5_ROOT / "DanKS_v5" / "training" / "phase2_pipeline.py"
    assert pipeline_script.is_file()

    with tempfile.TemporaryDirectory() as td:
        work_dir = Path(td) / "work"
        drive_dir = Path(td) / "drive"

        cmd = [
            sys.executable,
            str(pipeline_script),
            "--stage",
            "all",
            "--smoke",
            "--device",
            dev_arg,
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"phase2_pipeline.py failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

        # Verify all exports exist on both local work_dir and mirrored drive_dir
        expected_exports = (
            "v5_kscb_pretrain.pt",
            "v5_hco_room_avg_deploy.pt",
            "v5_hco_winner_deploy.pt",
            "v5_bc_init.pt",
            "v5_bc_deploy.pt",
        )
        for fname in expected_exports:
            assert (work_dir / "exports" / fname).is_file(), f"Missing work export {fname}"
            assert (drive_dir / "exports" / fname).is_file(), f"Missing drive export {fname}"

        # Verify v5_bc_init.pt has untouched OracleCriticV5 matching v5_kscb_pretrain.pt bit-for-bit
        pre_model, pre_meta = load_full_checkpoint(work_dir / "exports" / "v5_kscb_pretrain.pt")
        bc_full, bc_meta = load_full_checkpoint(work_dir / "exports" / "v5_bc_init.pt")
        assert pre_meta.get("oracle_critic_fresh_verified") is True
        assert bc_meta.get("oracle_critic_fresh_verified") is True
        pre_sd = pre_model.state_dict()
        bc_sd = bc_full.state_dict()
        oracle_keys = [k for k in pre_sd if k.startswith("oracle_critic.")]
        assert len(oracle_keys) > 0
        for k in oracle_keys:
            assert torch.equal(pre_sd[k], bc_sd[k]), f"OracleCritic weight drifted: {k}"

        # Verify deploy checkpoints load cleanly and contain ZERO oracle_critic keys
        for dep_name in (
            "v5_hco_room_avg_deploy.pt",
            "v5_hco_winner_deploy.pt",
            "v5_bc_deploy.pt",
        ):
            dep_m, _ = load_deploy_checkpoint(work_dir / "exports" / dep_name, map_location="cpu")
            assert dep_m.deploy_only is True
            assert dep_m.oracle_critic is None
            assert not any(k.startswith("oracle_critic.") for k in dep_m.state_dict())
            assert dep_m.parameter_counts()["deploy_total"] > 20_000_000

        # Verify atomic phase2_scorecard_v50.json (strictly valid JSON, zero NaN/Inf)
        sc_local = work_dir / SCORECARD_FILENAME
        sc_drive = drive_dir / SCORECARD_FILENAME
        assert sc_local.is_file() and sc_drive.is_file()
        raw_txt = sc_local.read_text(encoding="utf-8")
        assert "NaN" not in raw_txt and "Infinity" not in raw_txt
        sc = json.loads(raw_txt)
        assert sc["schema"] == "danks_v5_phase2_scorecard_v1"
        assert sc["schema_version"] == "danks_v5_schema_v3"
        assert set(sc["models"].keys()) == {"v5_hco_room_avg", "v5_hco_winner", "v5_bc_deploy"}

        for m_name, rep in sc["models"].items():
            for split_key in ("blind_47", "blind_100"):
                sp = rep[split_key]
                assert sp["canonical_miss_count"] == 0
                assert sp["multi_choice_turns"] > 0
                assert math.isfinite(sp["multi_choice_nll"])
                assert 0.0 <= sp["multi_choice_top1_acc"] <= 1.0
                assert 0.0 <= sp["multi_choice_top3_acc"] <= 1.0
                assert 0.0 <= sp["ece_15bin"] <= 1.0
                hs = sp["history_slices"]
                assert hs["le64_turns"] > 0 and hs["le64_nll"] is not None
                assert hs["gt64_turns"] > 0 and hs["gt64_nll"] is not None
                bm = sp["belief_metrics"]
                assert bm["belief_eval_turns"] > 0
                assert bm["belief_kl"] is not None and math.isfinite(bm["belief_kl"])
                assert set(bm["belief_aucs"].keys()) == set(BELIEF_THREAT_NAMES)
            pab = rep["per_action_belief_diagnostics"]
            assert pab["enabled"] is True and pab["belief_dim"] == 16
            assert math.isfinite(pab["belief_16_weight_rms"])
            c9 = rep["canary_9"]
            assert c9["total"] == 9 and c9["all_conservation_ok"] is True

        # Verify --resume reuses completed artifacts cleanly with zero errors
        cmd_resume = [
            sys.executable,
            str(pipeline_script),
            "--stage",
            "all",
            "--smoke",
            "--resume",
            "--device",
            dev_arg,
            "--work-dir",
            str(work_dir),
            "--drive-dir",
            str(drive_dir),
        ]
        proc_r = subprocess.run(cmd_resume, capture_output=True, text=True, check=False)
        assert proc_r.returncode == 0, (
            f"phase2_pipeline.py --resume failed (rc={proc_r.returncode}):\n"
            f"STDOUT:\n{proc_r.stdout}\nSTDERR:\n{proc_r.stderr}"
        )
