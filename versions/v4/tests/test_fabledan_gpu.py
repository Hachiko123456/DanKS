"""Phase P0 unit tests for BatchedTorchFableModel (GPU/CPU) and eval_arena temperature guard.

Covers:
  1. Numerical parity vs ``_FastTorchFableModel`` on real ``fabledan_weights.npz`` and
     real Guandan decision turns across CPU FP32, CUDA FP32, CUDA BF16, and CUDA FP16
     (simulating T4 sm_75).
  2. Adversarial padding-mask zero-leakage verification (short ``seq_len=8``, medium
     ``seq_len=37``, and full ``seq_len=512`` packed into one batch with non-zero
     adversarial padded token IDs).
  3. ``eval_arena.py`` ``hco_avg_temperature=0.70`` default and propagation guard across
     ``_build_eval_pair_specs``, ``_resolve_tier1_seat_policies``, and
     ``run_tier1_online_eval`` (``wild_vs_hco`` and ``wild_vs_fabledan``).
  4. Batched strictly-float32 Top-3 Boltzmann sampling with semantic deduplication
     matching ``V4FableDanAgent.select_action`` on CPU and CUDA.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
import sys
from typing import Any
import warnings

import numpy as np
import pytest
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_V4_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _V4_ROOT.parents[1]
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from DanKS_v4.model import amp_utils  # noqa: E402
from DanKS_v4.model.amp_utils import select_amp_dtype  # noqa: E402
from DanKS_v4.model.fabledan_gpu import (  # noqa: E402
    BatchedTorchFableModel,
    sample_top3_boltzmann_batched,
)
from DanKS_v4.model.network import DanKSv4Net, ModelConfig  # noqa: E402
from DanKS_v4.rl.env_v4 import (  # noqa: E402
    V4FableDanAgent,
    V4GuandanEnv,
    fabledan_assets_available,
    resolve_fabledan_assets,
)
from DanKS_v4.rl.eval_arena import (  # noqa: E402
    DEFAULT_HCO_AVG_TEMPERATURE,
    _build_eval_pair_specs,
    _resolve_tier1_seat_policies,
    run_tier1_online_eval,
)


def _assert_no_v3_or_newret_loaded() -> None:
    bad = [
        name
        for name in sys.modules
        if name == "DanKS" or name.startswith("DanKS.") or "NewRet" in name
    ]
    assert bad == [], f"Forbidden v3/NewRet modules imported into v4 runtime: {bad}"


def _tiny_model_config() -> ModelConfig:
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


@pytest.fixture(scope="module")
def real_fabledan_samples() -> dict[str, Any]:
    """Collect 200 real multi-choice Guandan decision turns with reference _FastTorchFableModel outputs."""
    if not fabledan_assets_available():
        pytest.skip("FableDan external assets not found on this machine")

    agent = V4FableDanAgent(backend="torch")
    assert agent.engine_name == "torch"

    levels = ("2", "8", "T", "A")
    samples: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray, list[Any]]] = []
    game_idx = 0
    while len(samples) < 200 and game_idx < 20:
        env = V4GuandanEnv().reset(
            seed=20261207 + game_idx * 97,
            level=levels[game_idx % len(levels)],
            first_player=game_idx % 4,
        )
        done = False
        while not done and len(samples) < 200:
            raw_actions = list(env.raw_legal_actions)
            if len(raw_actions) > 1:
                toks, feats = agent.encode_env_decision(env)
                ctx_ref = agent._model.context(toks).detach().cpu().numpy().astype(np.float32)
                q_ref = agent.q_values_from_encoded(toks, feats)
                samples.append((list(toks), feats, ctx_ref, q_ref, raw_actions))
            eng_idx = agent.select_action(env, temperature=0.0)
            done, _ = env.step(eng_idx)
        game_idx += 1

    assert len(samples) == 200
    bsz = len(samples)
    t_max = max(len(t) for t, _, _, _, _ in samples)
    tok_mat = np.zeros((bsz, t_max), dtype=np.int64)
    seq_lens = np.zeros((bsz,), dtype=np.int64)
    offsets = [0]
    feat_list: list[np.ndarray] = []
    ctx_refs = np.stack([c for _, _, c, _, _ in samples], axis=0)
    q_refs_list: list[np.ndarray] = []
    for i, (toks, feats, _, q_ref, _) in enumerate(samples):
        tok_mat[i, : len(toks)] = toks
        seq_lens[i] = len(toks)
        feat_list.append(feats)
        q_refs_list.append(q_ref)
        offsets.append(offsets[-1] + int(feats.shape[0]))

    return {
        "samples": samples,
        "tokens": tok_mat,
        "seq_lens": seq_lens,
        "flat_feats": np.concatenate(feat_list, axis=0),
        "offsets": np.asarray(offsets, dtype=np.int64),
        "ctx_refs": ctx_refs,
        "q_refs_flat": np.concatenate(q_refs_list, axis=0),
    }


def _evaluate_batch_parity(
    q_bat: np.ndarray,
    samples: list[tuple[list[int], np.ndarray, np.ndarray, np.ndarray, list[Any]]],
    offsets: np.ndarray,
) -> tuple[float, float, float]:
    """Return ``(max_abs_diff, mean_abs_diff, top1_agreement_rate)`` allowing exact feature ties."""
    assert np.isfinite(q_bat).all(), "Non-finite Q-values produced by BatchedTorchFableModel"
    max_abs = 0.0
    abs_diffs: list[np.ndarray] = []
    agree = 0
    bsz = len(samples)
    for i, (_, feats, _, q_ref, _) in enumerate(samples):
        lo, hi = int(offsets[i]), int(offsets[i + 1])
        qi = q_bat[lo:hi]
        diff = np.abs(qi - q_ref)
        max_abs = max(max_abs, float(diff.max()))
        abs_diffs.append(diff)
        idx_bat = int(np.argmax(qi))
        idx_ref = int(np.argmax(q_ref))
        if idx_bat == idx_ref or np.array_equal(feats[idx_bat], feats[idx_ref]):
            agree += 1
    mean_abs = float(np.concatenate(abs_diffs).mean())
    return max_abs, mean_abs, float(agree) / float(bsz)


# ---------------------------------------------------------------------------
# Test 1: Parity vs _FastTorchFableModel (CPU FP32 + CUDA FP32 / BF16 / FP16)
# ---------------------------------------------------------------------------


def test_fabledan_gpu_parity_against_fast_torch_model(
    real_fabledan_samples: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_no_v3_or_newret_loaded()

    _, weights_path = resolve_fabledan_assets()
    samples = real_fabledan_samples["samples"]
    tok_np = real_fabledan_samples["tokens"]
    lens_np = real_fabledan_samples["seq_lens"]
    feats_np = real_fabledan_samples["flat_feats"]
    offs_np = real_fabledan_samples["offsets"]
    ctx_refs = real_fabledan_samples["ctx_refs"]

    # 1A. Load via default resolve_fabledan_assets() AND explicit weights_path; verify nn.Module contract
    model_auto = BatchedTorchFableModel.from_npz(device="cpu")
    model_cpu = BatchedTorchFableModel.from_npz(weights_path, device="cpu")
    assert not model_cpu.training
    assert all(not p.requires_grad for p in model_cpu.parameters())
    assert set(model_auto.state_dict().keys()) == set(model_cpu.state_dict().keys())
    assert not any("_q_head" in k for k in model_cpu.state_dict().keys())

    # Empty batch & int32 tokens sanity
    with torch.inference_mode():
        empty_ctx = model_cpu.forward_context(
            torch.empty((0, 8), dtype=torch.int64),
            torch.empty((0,), dtype=torch.int64),
        )
        assert empty_ctx.shape == (0, model_cpu.d_model) and empty_ctx.dtype == torch.float32
        empty_q = model_cpu.forward_q_values(
            torch.empty((0, 8), dtype=torch.int64),
            torch.empty((0,), dtype=torch.int64),
            torch.empty((0, model_cpu.feat_dim), dtype=torch.float32),
            torch.zeros((1,), dtype=torch.int64),
        )
        assert empty_q.shape == (0,) and empty_q.dtype == torch.float32

    # 1B. CPU FP32 parity (explicit float32 & auto select_amp_dtype("cpu") == float32)
    assert select_amp_dtype("cpu") == torch.float32
    tok_cpu = torch.from_numpy(tok_np)
    lens_cpu = torch.from_numpy(lens_np)
    feats_cpu = torch.from_numpy(feats_np)
    offs_cpu = torch.from_numpy(offs_np)

    with torch.inference_mode():
        ctx_cpu = model_cpu.forward_context(tok_cpu, lens_cpu, amp_dtype=torch.float32)
        q_cpu = model_cpu.forward_q_values(tok_cpu, lens_cpu, feats_cpu, offs_cpu, amp_dtype=torch.float32)
        # Also verify int32 token input (C++ EnvPool format) matches int64 identically
        q_cpu_i32 = model_cpu.forward_q_values(
            tok_cpu.to(torch.int32), lens_cpu.to(torch.int32), feats_cpu, offs_cpu, amp_dtype=None
        )

    assert ctx_cpu.dtype == torch.float32 and q_cpu.dtype == torch.float32
    assert float(np.max(np.abs(ctx_cpu.numpy() - ctx_refs))) < 1e-4
    max_abs_cpu, mean_abs_cpu, agree_cpu = _evaluate_batch_parity(q_cpu.numpy(), samples, offs_np)
    assert max_abs_cpu < 1e-4, f"CPU FP32 max_abs_diff={max_abs_cpu:.6e} >= 1e-4"
    assert mean_abs_cpu < 1e-5
    assert agree_cpu == 1.0
    assert torch.allclose(q_cpu, q_cpu_i32, atol=1e-6, rtol=0.0)

    # 1C. CUDA parity across FP32, BF16 (Ampere+/L4/3050Ti), and FP16 (T4 sm_75 simulation)
    if torch.cuda.is_available():
        model_cuda = model_cpu.to("cuda").eval()
        assert all(p.device.type == "cuda" for p in model_cuda.parameters())
        assert all(b.device.type == "cuda" for b in model_cuda.buffers())

        tok_cu = tok_cpu.to("cuda")
        lens_cu = lens_cpu.to("cuda")
        feats_cu = feats_cpu.to("cuda")
        offs_cu = offs_cpu.to("cuda")

        # CUDA FP32
        with torch.inference_mode():
            ctx_cu32 = model_cuda.forward_context(tok_cu, lens_cu, amp_dtype=torch.float32)
            q_cu32 = model_cuda.forward_q_values(
                tok_cu, lens_cu, feats_cu, offs_cu, amp_dtype=torch.float32
            )
        assert ctx_cu32.dtype == torch.float32 and q_cu32.dtype == torch.float32
        assert float(np.max(np.abs(ctx_cu32.cpu().numpy() - ctx_refs))) < 1e-4
        max_abs_32, _, agree_32 = _evaluate_batch_parity(q_cu32.cpu().numpy(), samples, offs_np)
        assert max_abs_32 < 1e-4, f"CUDA FP32 max_abs_diff={max_abs_32:.6e} >= 1e-4"
        assert agree_32 == 1.0

        # CUDA BF16 (native on L4 / A100 / RTX 3050 Ti)
        with torch.inference_mode():
            q_bf16 = model_cuda.forward_q_values(
                tok_cu, lens_cu, feats_cu, offs_cu, amp_dtype=torch.bfloat16
            )
        assert q_bf16.dtype == torch.float32
        assert bool(torch.isfinite(q_bf16).all())
        _, mean_bf16, agree_bf16 = _evaluate_batch_parity(q_bf16.cpu().numpy(), samples, offs_np)
        assert agree_bf16 >= 0.995, f"CUDA BF16 Top-1 agreement {agree_bf16:.4f} < 0.995"
        assert mean_bf16 < 5e-3, f"CUDA BF16 mean_abs_diff {mean_bf16:.6e} >= 5e-3"

        # CUDA FP16 (simulating Colab T4 sm_75)
        with torch.inference_mode():
            q_fp16 = model_cuda.forward_q_values(
                tok_cu, lens_cu, feats_cu, offs_cu, amp_dtype=torch.float16
            )
        assert q_fp16.dtype == torch.float32
        assert bool(torch.isfinite(q_fp16).all())
        _, mean_fp16, agree_fp16 = _evaluate_batch_parity(q_fp16.cpu().numpy(), samples, offs_np)
        assert agree_fp16 >= 0.995, f"CUDA FP16 Top-1 agreement {agree_fp16:.4f} < 0.995"
        assert mean_fp16 < 5e-3, f"CUDA FP16 mean_abs_diff {mean_fp16:.6e} >= 5e-3"

        # Verify select_amp_dtype auto-dispatch for T4 (7, 5) picks FP16 seamlessly
        monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev: (7, 5))
        assert select_amp_dtype("cuda") == torch.float16
        with torch.inference_mode():
            q_auto_t4 = model_cuda.forward_q_values(
                tok_cu, lens_cu, feats_cu, offs_cu, amp_dtype=None
            )
        assert torch.equal(q_auto_t4, q_fp16)

        # Round-trip .to("cpu") moves parameters & buffers back cleanly
        model_cuda.to("cpu")
        assert all(p.device.type == "cpu" for p in model_cuda.parameters())
        assert all(b.device.type == "cpu" for b in model_cuda.buffers())

    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# Test 2: Adversarial Padding-Mask Zero-Leakage Test (CPU & CUDA, FP32/BF16/FP16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_fabledan_gpu_padding_mask_zero_leakage(device_str: str) -> None:
    if not fabledan_assets_available():
        pytest.skip("FableDan external assets not found on this machine")
    _assert_no_v3_or_newret_loaded()

    model = BatchedTorchFableModel.from_npz(device=device_str)
    rng = np.random.default_rng(20261207)

    seq_lengths = [8, 37, 512]
    t_max = 512
    n_actions_list = [5, 19, 43]

    # Build valid realistic token sequences ([BOS=1, LEVEL=2..14, ...]) and 80-dim features
    raw_seqs: list[np.ndarray] = []
    raw_feats: list[np.ndarray] = []
    for idx, sl in enumerate(seq_lengths):
        seq = rng.integers(15, 47, size=(sl,), dtype=np.int64)
        seq[0] = 1  # BOS
        seq[1] = 2 + (idx * 3) % 13  # LEVEL
        raw_seqs.append(seq)
        raw_feats.append(rng.uniform(0.0, 1.0, size=(n_actions_list[idx], model.feat_dim)).astype(np.float32))

    # Pack into [3, 512] with TWO distinct adversarial non-zero padded token patterns
    adv_pattern_a = np.array([17, 33, 45, 29, 41], dtype=np.int64)
    adv_pattern_b = np.array([46, 22, 15, 38, 19], dtype=np.int64)

    def _pack(fill_pattern: np.ndarray) -> torch.Tensor:
        mat = np.zeros((len(seq_lengths), t_max), dtype=np.int64)
        for b, seq in enumerate(raw_seqs):
            sl = len(seq)
            mat[b, :sl] = seq
            if sl < t_max:
                pad_n = t_max - sl
                mat[b, sl:] = np.resize(fill_pattern, pad_n)
        return torch.from_numpy(mat).to(device_str)

    tok_a = _pack(adv_pattern_a)
    tok_b = _pack(adv_pattern_b)
    lens_t = torch.tensor(seq_lengths, dtype=torch.int64, device=device_str)
    flat_feats_t = torch.from_numpy(np.concatenate(raw_feats, axis=0)).to(device_str)
    offsets_np = np.array([0, 5, 24, 67], dtype=np.int64)
    offsets_t = torch.from_numpy(offsets_np).to(device_str)

    # 2A. FP32 exact zero-leakage vs standalone unpadded single-item inference (< 1e-5)
    with torch.inference_mode():
        ctx_bat_a = model.forward_context(tok_a, lens_t, amp_dtype=torch.float32)
        ctx_bat_b = model.forward_context(tok_b, lens_t, amp_dtype=torch.float32)
        q_bat_a = model.forward_q_values(tok_a, lens_t, flat_feats_t, offsets_t, amp_dtype=torch.float32)
        q_bat_b = model.forward_q_values(tok_b, lens_t, flat_feats_t, offsets_t, amp_dtype=torch.float32)

        assert bool(torch.isfinite(ctx_bat_a).all())
        assert bool(torch.isfinite(q_bat_a).all())
        # Changing adversarial padded tokens at identical batch shape must produce exact 0 leakage!
        assert float((ctx_bat_a - ctx_bat_b).abs().max().item()) < 1e-6
        assert float((q_bat_a - q_bat_b).abs().max().item()) < 1e-6

        for b, (seq, feats) in enumerate(zip(raw_seqs, raw_feats)):
            sl = len(seq)
            single_tok = torch.from_numpy(seq).unsqueeze(0).to(device_str)
            single_len = torch.tensor([sl], dtype=torch.int64, device=device_str)
            single_feats = torch.from_numpy(feats).to(device_str)
            single_off = torch.tensor([0, len(feats)], dtype=torch.int64, device=device_str)

            ctx_ref = model.forward_context(single_tok, single_len, amp_dtype=torch.float32).squeeze(0)
            q_ref = model.forward_q_values(
                single_tok, single_len, single_feats, single_off, amp_dtype=torch.float32
            )
            lo, hi = int(offsets_np[b]), int(offsets_np[b + 1])

            ctx_diff = float((ctx_bat_a[b] - ctx_ref).abs().max().item())
            q_diff = float((q_bat_a[lo:hi] - q_ref).abs().max().item())
            assert ctx_diff < 1e-5, f"[{device_str} FP32] item b={b} (len={sl}) ctx_diff={ctx_diff:.6e}"
            assert q_diff < 1e-5, f"[{device_str} FP32] item b={b} (len={sl}) q_diff={q_diff:.6e}"

    # 2B. CUDA BF16 & FP16 zero-leakage and zero-NaN verification
    if device_str == "cuda":
        for amp_dt in (torch.bfloat16, torch.float16):
            with torch.inference_mode():
                ctx_a = model.forward_context(tok_a, lens_t, amp_dtype=amp_dt)
                ctx_b = model.forward_context(tok_b, lens_t, amp_dtype=amp_dt)
                q_a = model.forward_q_values(tok_a, lens_t, flat_feats_t, offsets_t, amp_dtype=amp_dt)
                q_b = model.forward_q_values(tok_b, lens_t, flat_feats_t, offsets_t, amp_dtype=amp_dt)

            assert ctx_a.dtype == torch.float32 and q_a.dtype == torch.float32
            assert bool(torch.isfinite(ctx_a).all()), f"Non-finite ctx under {amp_dt}"
            assert bool(torch.isfinite(q_a).all()), f"Non-finite q_values under {amp_dt}"
            # Exact invariance to adversarial non-zero padded token IDs (zero cross-token leakage!)
            assert float((ctx_a - ctx_b).abs().max().item()) == 0.0, (
                f"Padded token leakage detected in ctx under {amp_dt}"
            )
            assert float((q_a - q_b).abs().max().item()) == 0.0, (
                f"Padded token leakage detected in q_values under {amp_dt}"
            )

            # Also compare each item against its standalone unpadded inference under the same amp_dt
            # (allows tiny cuBLAS Tensor Core tile-blocking rounding between B=1 and B=3 batches).
            for b, (seq, feats) in enumerate(zip(raw_seqs, raw_feats)):
                sl = len(seq)
                single_tok = torch.from_numpy(seq).unsqueeze(0).to(device_str)
                single_len = torch.tensor([sl], dtype=torch.int64, device=device_str)
                single_feats = torch.from_numpy(feats).to(device_str)
                single_off = torch.tensor([0, len(feats)], dtype=torch.int64, device=device_str)
                with torch.inference_mode():
                    q_single = model.forward_q_values(
                        single_tok, single_len, single_feats, single_off, amp_dtype=amp_dt
                    )
                lo, hi = int(offsets_np[b]), int(offsets_np[b + 1])
                tol = 1.5e-2 if amp_dt == torch.bfloat16 else 2e-3
                assert float((q_a[lo:hi] - q_single).abs().max().item()) < tol


# ---------------------------------------------------------------------------
# Test 3: eval_arena.py hco_avg_temperature=0.70 Default & Propagation Guard
# ---------------------------------------------------------------------------


def test_eval_arena_hco_avg_temperature_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_no_v3_or_newret_loaded()

    # 3A. Default constant & _build_eval_pair_specs alignment (never hardcoded 1.0)
    assert DEFAULT_HCO_AVG_TEMPERATURE == pytest.approx(0.70)

    for matchup in ("wild_vs_hco", "wild_vs_fabledan"):
        default_specs = _build_eval_pair_specs(matchup, 3)
        assert len(default_specs) == 3
        assert all(s.hco_avg_temp == pytest.approx(0.70) for s in default_specs)

        explicit_specs = _build_eval_pair_specs(matchup, 2, hco_avg_temperature=0.70)
        assert all(s.hco_avg_temp == pytest.approx(0.70) for s in explicit_specs)

        alias_specs = _build_eval_pair_specs(matchup, 2, hco_avg_temp=0.55)
        assert all(s.hco_avg_temp == pytest.approx(0.55) for s in alias_specs)

        # Verify every leg assigns exact partner temperature to v4_hco_avg and 0.0 to all other seats
        for leg_idx in (0, 1):
            pols = _resolve_tier1_seat_policies(matchup, leg_idx, 0.70)
            hco_avg_seats = [p for p in pols if p[1] == "v4_hco_avg"]
            other_seats = [p for p in pols if p[1] != "v4_hco_avg"]
            assert len(hco_avg_seats) == 1
            assert hco_avg_seats[0] == ("v4", "v4_hco_avg", 0.70)
            assert all(p[2] == 0.0 for p in other_seats)

    # 3B. End-to-end spy on run_tier1_online_eval: verify EVERY v4_hco_avg act_single_step call
    #     receives exact hco_avg_temperature (0.70 by default and custom 0.55), NEVER 1.0!
    cfg_m = _tiny_model_config()
    cur_net = DanKSv4Net(cfg_m, deploy_only=True).eval()
    avg_net = DanKSv4Net(cfg_m, deploy_only=True).eval()
    win_net = DanKSv4Net(cfg_m, deploy_only=True).eval()

    role_by_net_id = {
        id(cur_net): "v4_current",
        id(avg_net): "v4_hco_avg",
        id(win_net): "v4_hco_winner",
    }
    observed_temps: dict[str, list[float]] = {
        "v4_current": [],
        "v4_hco_avg": [],
        "v4_hco_winner": [],
    }
    orig_act = DanKSv4Net.act_single_step

    def _spy_act(self: DanKSv4Net, *args: Any, **kwargs: Any) -> Any:
        role = role_by_net_id.get(id(self))
        if role is not None:
            observed_temps[role].append(float(kwargs.get("temperature", -999.0)))
        return orig_act(self, *args, **kwargs)

    monkeypatch.setattr(DanKSv4Net, "act_single_step", _spy_act)

    has_fable = fabledan_assets_available()

    # Case 1: Omitted hco_avg_temperature -> MUST default to 0.70 (never 1.0!)
    res_default = run_tier1_online_eval(
        current_model=cur_net,
        hco_avg_model=avg_net,
        hco_winner_model=win_net,
        model_config=cfg_m,
        n_pairs=1,
        n_pairs_wild_fabledan=1 if has_fable else 0,
        n_pairs_fabledan=0,
        num_workers=1,
        run_fabledan=has_fable,
        run_canary_9=False,
        run_blind=False,
        bootstrap_B=200,
    )
    assert res_default["hco_avg_temperature"] == pytest.approx(0.70)
    assert len(observed_temps["v4_hco_avg"]) > 0
    assert all(t == pytest.approx(0.70) for t in observed_temps["v4_hco_avg"]), (
        f"Expected all v4_hco_avg calls at T=0.70, saw {set(observed_temps['v4_hco_avg'])}"
    )
    assert all(t == 0.0 for t in observed_temps["v4_current"])
    assert all(t == 0.0 for t in observed_temps["v4_hco_winner"])
    if has_fable:
        assert res_default["wild_vs_fabledan"] is not None
        assert res_default["wild_vs_fabledan"]["n_pairs"] == 1

    # Case 2: Explicit non-default hco_avg_temperature=0.55 -> propagates everywhere without reverting
    for v in observed_temps.values():
        v.clear()
    res_custom = run_tier1_online_eval(
        current_model=cur_net,
        hco_avg_model=avg_net,
        hco_winner_model=win_net,
        model_config=cfg_m,
        n_pairs=1,
        num_workers=1,
        hco_avg_temperature=0.55,
        run_fabledan=False,
        run_canary_9=False,
        run_blind=False,
        bootstrap_B=200,
    )
    assert res_custom["hco_avg_temperature"] == pytest.approx(0.55)
    assert len(observed_temps["v4_hco_avg"]) > 0
    assert all(t == pytest.approx(0.55) for t in observed_temps["v4_hco_avg"])
    assert all(t == 0.0 for t in observed_temps["v4_current"])
    assert all(t == 0.0 for t in observed_temps["v4_hco_winner"])
    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# Test 4: Batched Top-3 Boltzmann Sampling & Semantic Deduplication
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "device_str",
    ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
)
def test_fabledan_gpu_batched_top3_boltzmann_sampling(device_str: str) -> None:
    _assert_no_v3_or_newret_loaded()

    # Segment 0 (7 actions): Wave 5 M4 suit-isomorphic duplicates scenario
    #   idx 0..3: ("Single", "A", 1) -> rep must be idx 0 (q=10.0)
    #   idx 4:    ("Pair", "K", 2)   -> #2 distinct rep (q=9.95)
    #   idx 5:    ("Bomb", "5", 4)   -> #3 distinct rep (q=9.90)
    #   idx 6:    ("PASS", "PASS", 0)-> #4 distinct rep (q=1.0, outside top-3!)
    # Segment 1 (3 actions): tied max at local idx 0 and 2 -> greedy must break tie to idx 0
    # Segment 2 (1 action):  singleton forced move -> always local idx 0
    q_seg0 = [10.0, 9.99, 9.98, 9.97, 9.95, 9.90, 1.0]
    q_seg1 = [0.42, -0.10, 0.42]
    q_seg2 = [-0.75]

    flat_q = torch.tensor(q_seg0 + q_seg1 + q_seg2, dtype=torch.float32, device=device_str)
    offsets = torch.tensor([0, 7, 10, 11], dtype=torch.int64, device=device_str)

    sem_nested = [
        [
            ("Single", "A", 1),
            ("Single", "A", 1),
            ("Single", "A", 1),
            ("Single", "A", 1),
            ("Pair", "K", 2),
            ("Bomb", "5", 4),
            ("PASS", "PASS", 0),
        ],
        [
            ("Pair", "9", 2),
            ("PASS", "PASS", 0),
            ("Triple", "3", 3),
        ],
        [
            ("PASS", "PASS", 0),
        ],
    ]
    sem_flat = [k for seg in sem_nested for k in seg]
    sem_tensor = torch.tensor([101, 101, 101, 101, 202, 303, 404, 10, 20, 30, 99], dtype=torch.int64, device=device_str)

    # 4A. Greedy temperature=0.0 (and <= 1e-6) returns exact first-index argmax
    for t_greedy in (0.0, 1e-7):
        greedy = sample_top3_boltzmann_batched(flat_q, offsets, temperature=t_greedy)
        assert greedy.device.type == device_str and greedy.dtype == torch.int64
        assert greedy.tolist() == [0, 0, 0]

    # 4B. Stochastic T=0.08: valid range & deterministic with fixed seed (even with CPU Generator on CUDA!)
    gen1 = torch.Generator(device="cpu").manual_seed(20261207)
    gen2 = torch.Generator(device="cpu").manual_seed(20261207)
    s1 = sample_top3_boltzmann_batched(
        flat_q, offsets, temperature=0.08, semantic_keys=sem_tensor, generator=gen1
    )
    s2 = sample_top3_boltzmann_batched(
        flat_q, offsets, temperature=0.08, semantic_keys=sem_tensor, generator=gen2
    )
    assert torch.equal(s1, s2)
    lengths = [7, 3, 1]
    for b, chosen in enumerate(s1.tolist()):
        assert 0 <= chosen < lengths[b]
    assert int(s1[2].item()) == 0

    # 4C. Semantic dedup matches V4FableDanAgent.select_action across nested, flat, and tensor keys
    class _DummyEnv:
        raw_legal_actions = [
            ("Single", "A", ["SA"]),
            ("Single", "A", ["HA"]),
            ("Single", "A", ["CA"]),
            ("Single", "A", ["DA"]),
            ("Pair", "K", ["SK", "HK"]),
            ("Bomb", "5", ["S5", "H5", "C5", "D5"]),
            ("PASS", "PASS", []),
        ]

    ref_agent = V4FableDanAgent.__new__(V4FableDanAgent)
    ref_agent.q_values = lambda _env: np.asarray(q_seg0, dtype=np.float32)  # type: ignore[method-assign]
    ref_rng = random.Random(20261207)
    ref_draws = {
        ref_agent.select_action(_DummyEnv(), temperature=0.25, rng=ref_rng)  # type: ignore[arg-type]
        for _ in range(250)
    }
    assert ref_draws == {0, 4, 5}

    # Exact analytical top-3 Boltzmann distribution for seg 0 at T=0.25
    sub_q = np.array([10.0, 9.95, 9.90], dtype=np.float64)
    exp_p = np.exp((sub_q - sub_q.max()) / 0.25)
    exp_p /= exp_p.sum()

    for key_variant in (sem_nested, sem_flat, sem_tensor):
        gen = torch.Generator(device="cpu").manual_seed(98765)
        counts = {0: 0, 4: 0, 5: 0}
        n_trials = 600
        for _ in range(n_trials):
            picks = BatchedTorchFableModel.sample_top3_boltzmann_batched(
                flat_q, offsets, temperature=0.25, semantic_keys=key_variant, generator=gen
            )
            p0 = int(picks[0].item())
            assert p0 in {0, 4, 5}, f"Unexpected duplicate/rank-4 pick {p0}"
            counts[p0] += 1
            assert int(picks[1].item()) in {0, 1, 2}
            assert int(picks[2].item()) == 0
        # Empirical frequencies match analytical probabilities within 5-sigma tolerance
        for idx_k, target_p in zip((0, 4, 5), exp_p):
            emp_p = counts[idx_k] / float(n_trials)
            assert abs(emp_p - float(target_p)) < 0.08, (
                f"Empirical p({idx_k})={emp_p:.3f} drifted from analytical {target_p:.3f}"
            )

    # 4D. Mixed per-item temperature tensor [0.0, 0.25, 0.08]: item 0 strictly greedy!
    mixed_t = torch.tensor([0.0, 0.25, 0.08], dtype=torch.float32, device=device_str)
    gen_m = torch.Generator(device="cpu").manual_seed(111)
    for _ in range(25):
        picks_m = sample_top3_boltzmann_batched(
            flat_q, offsets, temperature=mixed_t, semantic_keys=sem_tensor, generator=gen_m
        )
        assert int(picks_m[0].item()) == 0
        assert int(picks_m[1].item()) in {0, 1, 2}
        assert int(picks_m[2].item()) == 0

    # 4E. Verify end-to-end BatchedTorchFableModel.select_actions if weights exist
    if fabledan_assets_available():
        model = BatchedTorchFableModel.from_npz(device=device_str)
        toks_e2e = torch.tensor(
            [[1, 5, 15, 19, 0, 0], [1, 7, 16, 20, 35, 36]], dtype=torch.int64, device=device_str
        )
        lens_e2e = torch.tensor([4, 6], dtype=torch.int64, device=device_str)
        feats_e2e = torch.zeros((5, model.feat_dim), dtype=torch.float32, device=device_str)
        feats_e2e[1, 0] = 0.25
        feats_e2e[3, 1] = 0.5
        feats_e2e[4, 2] = 0.75
        offs_e2e = torch.tensor([0, 2, 5], dtype=torch.int64, device=device_str)
        with torch.inference_mode():
            chosen_g, q_e2e = model.select_actions(
                toks_e2e, lens_e2e, feats_e2e, offs_e2e, temperature=0.0
            )
            chosen_s, _ = model.select_actions(
                toks_e2e,
                lens_e2e,
                feats_e2e,
                offs_e2e,
                temperature=0.08,
                generator=torch.Generator(device="cpu").manual_seed(42),
            )
        assert bool(torch.isfinite(q_e2e).all()) and q_e2e.dtype == torch.float32
        assert chosen_g.shape == (2,) and chosen_s.shape == (2,)
        assert 0 <= int(chosen_g[0].item()) < 2 and 0 <= int(chosen_g[1].item()) < 3
        assert 0 <= int(chosen_s[0].item()) < 2 and 0 <= int(chosen_s[1].item()) < 3
        assert int(chosen_g[0].item()) == int(torch.argmax(q_e2e[0:2]).item())
        assert int(chosen_g[1].item()) == int(torch.argmax(q_e2e[2:5]).item())

    _assert_no_v3_or_newret_loaded()


# ---------------------------------------------------------------------------
# Test 5: Unified AMP Resolution via amp_utils (CPU FP32 Guard & T4 BF16 Fallback)
# ---------------------------------------------------------------------------


def test_fabledan_gpu_amp_resolution_via_amp_utils(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """BatchedTorchFableModel._resolve_amp_dtype delegates to amp_utils.resolve_amp_config."""
    _assert_no_v3_or_newret_loaded()

    dummy = BatchedTorchFableModel.__new__(BatchedTorchFableModel)
    cpu_dev = torch.device("cpu")
    cuda_dev = torch.device("cuda")

    # CPU ALWAYS resolves to float32 regardless of requested fp16/bf16/auto
    for req in (
        None,
        "auto",
        "fp32",
        "float32",
        "bf16",
        "bfloat16",
        "fp16",
        "float16",
        torch.float32,
        torch.bfloat16,
        torch.float16,
    ):
        assert dummy._resolve_amp_dtype(cpu_dev, req) == torch.float32, f"CPU failed for {req!r}"

    # Mocked T4 sm_75: auto & explicit bf16 both resolve cleanly to float16 (with RuntimeWarning on bf16)
    monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev: (7, 5))
    assert dummy._resolve_amp_dtype(cuda_dev, None) == torch.float16
    assert dummy._resolve_amp_dtype(cuda_dev, "auto") == torch.float16
    assert dummy._resolve_amp_dtype(cuda_dev, torch.float16) == torch.float16
    assert dummy._resolve_amp_dtype(cuda_dev, "fp16") == torch.float16
    assert dummy._resolve_amp_dtype(cuda_dev, torch.float32) == torch.float32
    assert dummy._resolve_amp_dtype(cuda_dev, "fp32") == torch.float32

    for bf16_req in (torch.bfloat16, "bf16", "bfloat16"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            resolved = dummy._resolve_amp_dtype(cuda_dev, bf16_req)
        assert resolved == torch.float16, f"T4 sm_75 {bf16_req!r} resolved to {resolved!r}"
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)

    # Mocked L4 sm_89: native hardware BF16
    monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev: (8, 9))
    assert dummy._resolve_amp_dtype(cuda_dev, None) == torch.bfloat16
    assert dummy._resolve_amp_dtype(cuda_dev, "auto") == torch.bfloat16
    assert dummy._resolve_amp_dtype(cuda_dev, torch.bfloat16) == torch.bfloat16
    assert dummy._resolve_amp_dtype(cuda_dev, "bf16") == torch.bfloat16
    assert dummy._resolve_amp_dtype(cuda_dev, torch.float16) == torch.float16
    assert dummy._resolve_amp_dtype(cuda_dev, "fp32") == torch.float32

    # Invalid inputs raise ValueError / TypeError
    with pytest.raises(ValueError):
        dummy._resolve_amp_dtype(cpu_dev, torch.int32)
    with pytest.raises(ValueError):
        dummy._resolve_amp_dtype(cpu_dev, "fp8")
    with pytest.raises(TypeError):
        dummy._resolve_amp_dtype(cpu_dev, 123)  # type: ignore[arg-type]

    # End-to-end forward check when real weights exist: CPU fp16 runs safely in FP32,
    # and mocked T4 CUDA bf16 falls back to FP16 matching explicit float16 bit-identically.
    if fabledan_assets_available():
        model_cpu = BatchedTorchFableModel.from_npz(device="cpu")
        toks = torch.tensor([[1, 5, 15, 19], [1, 7, 16, 20]], dtype=torch.int64)
        lens = torch.tensor([4, 4], dtype=torch.int64)
        feats = torch.zeros((4, model_cpu.feat_dim), dtype=torch.float32)
        feats[1, 0] = 0.5
        feats[3, 1] = 0.75
        offs = torch.tensor([0, 2, 4], dtype=torch.int64)
        with torch.inference_mode():
            q32 = model_cpu.forward_q_values(toks, lens, feats, offs, amp_dtype=torch.float32)
            q16_cpu = model_cpu.forward_q_values(toks, lens, feats, offs, amp_dtype=torch.float16)
        assert torch.equal(q32, q16_cpu)

        if torch.cuda.is_available():
            monkeypatch.setattr(amp_utils, "get_cuda_capability", lambda _dev: (7, 5))
            model_cu = model_cpu.to("cuda").eval()
            toks_cu, lens_cu, feats_cu, offs_cu = (
                toks.to("cuda"),
                lens.to("cuda"),
                feats.to("cuda"),
                offs.to("cuda"),
            )
            with torch.inference_mode():
                q_fp16 = model_cu.forward_q_values(
                    toks_cu, lens_cu, feats_cu, offs_cu, amp_dtype=torch.float16
                )
                with warnings.catch_warnings(record=True) as caught_cu:
                    warnings.simplefilter("always")
                    q_bf16_t4 = model_cu.forward_q_values(
                        toks_cu, lens_cu, feats_cu, offs_cu, amp_dtype=torch.bfloat16
                    )
            assert any(issubclass(w.category, RuntimeWarning) for w in caught_cu)
            assert torch.equal(q_bf16_t4, q_fp16)

    _assert_no_v3_or_newret_loaded()
