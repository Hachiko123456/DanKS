"""Unit, mathematical invariance, compact deploy_only E2E, real GPU E2E smoke/resume,
and synthetic Notebook C execution tests for DanKS v4.6."""
from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_TESTS_DIR = Path(__file__).resolve().parent
_V4_ROOT = _TESTS_DIR.parent
_REPO_ROOT = _V4_ROOT.parents[1]
for _p in (str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from colab.generate_notebooks import CF_PI_NOTEBOOK_NAME, COLAB_DIR, build_v46_counterfactual_pi_notebook
from DanKS_v4.core import native_bridge
from DanKS_v4.core.schema import (
    ACTION_DIM,
    ACTION_OFFSET_KIND_OH,
    CARD_DIM,
    HISTORY_DIM,
    HISTORY_LEN,
    KIND_PASS_IDX,
    KIND_SINGLE_IDX,
    KIND_STRAIGHT_IDX,
    STATE_DIM,
)
from DanKS_v4.model.fabledan_gpu import BatchedTorchFableModel
from DanKS_v4.model.network import DanKSv4Net, ModelConfig, load_deploy_checkpoint
from DanKS_v4.rl.env_v4 import resolve_fabledan_assets
from DanKS_v4.rl.pareto_gate import (
    ParetoGateEvaluator,
    ParetoGateThresholds,
    bean_ev_from_finish_order,
    compute_dual_channel_gates,
    make_deals,
    opening_strength_bucket,
    opening_strength_from_h54,
    run_batched_policy_tables,
    strip_raw_caches,
)
from DanKS_v4.rl.train_counterfactual_pi import (
    _clone_deploy_model,
    build_arg_parser,
    build_heterogeneous_room_pool,
    distill_unbiased_mirror_descent,
    interpolate_model_soup,
    run_counterfactual_pi,
    select_clean_candidates,
)

U199_CKPT = _REPO_ROOT / "runs" / "v45_phase3_100k_eval" / "v45_100k_best_deploy.pt"
CTRL_CKPT = _REPO_ROOT / "runs" / "v45_league_100k_eval" / "v45_control_30k_final_deploy.pt"
CANARY_PATH = _V4_ROOT / "data_clean" / "canary_9_cases.json"
BLIND_47_PATH = _V4_ROOT / "data_clean" / "room_blind_test_47.jsonl"
MANIFEST_PATH = _V4_ROOT / "data_clean" / "data_manifest.json"


def _resolve_fable_weights() -> Path | None:
    try:
        _, wpath = resolve_fabledan_assets()
        return Path(wpath)
    except Exception:
        cand = _REPO_ROOT / "build" / "kaggle_cpu_eval_phase1" / "isolated" / "weights" / "fabledan_weights.npz"
        return cand if cand.is_file() else None


def _tiny_cfg() -> ModelConfig:
    return ModelConfig.compact()


def _export_and_reload_compact_deploy(tmp_path: Path, name: str, seed: int = 0) -> tuple[Path, DanKSv4Net]:
    torch.manual_seed(seed)
    full = DanKSv4Net(_tiny_cfg()).eval()
    ckpt = tmp_path / f"{name}.pt"
    full.export_deploy_checkpoint(ckpt, metadata={"name": name})
    reloaded, _ = load_deploy_checkpoint(ckpt, map_location="cpu")
    assert reloaded.deploy_only is True
    assert reloaded.oracle_critic is None
    return ckpt, reloaded


def test_opening_strength_and_bean_ev() -> None:
    deals = make_deals(610000, 12)
    assert len(deals) == 12
    for d in deals:
        assert d["dealt"].shape == (4, 27)
        for s in d["strengths"]:
            assert 0.0 <= s <= 25.0
            assert opening_strength_bucket(s) in ("<3.0", "3.0-5.0", "5.0-7.0", ">=7.0")

    h54 = np.zeros(CARD_DIM, dtype=np.int32)
    h54[52] = 2
    h54[53] = 2
    h54[13 + 0] = 2
    h54[0:21] = 1
    assert opening_strength_from_h54(h54, 0) >= 7.0

    assert bean_ev_from_finish_order([0, 2, 1, 3], 0) == 4.0
    assert bean_ev_from_finish_order([0, 1, 2, 3], 0) == 2.0
    assert bean_ev_from_finish_order([0, 1, 3, 2], 0) == 1.0
    assert bean_ev_from_finish_order([1, 3, 0, 2], 0) == -4.0
    assert bean_ev_from_finish_order([1, 0, 3, 2], 0) == -2.0
    assert bean_ev_from_finish_order([1, 0, 2, 3], 0) == -1.0


def test_policy_weighted_baseline_eliminates_bomb_inflation() -> None:
    z_old = torch.tensor([3.0, 1.3, 0.0, -2.5, -2.5, -2.5], dtype=torch.float32)
    q = torch.tensor([0.0, -0.2, -0.3, -1.0, -1.0, -1.0], dtype=torch.float32)

    p_old = F.softmax(z_old, dim=0)
    v_base = torch.sum(p_old * q)
    adv_policy = q - v_base
    adv_naive_mean = q - q.mean()

    assert abs(float(torch.sum(p_old * adv_policy).item())) < 1e-6
    assert float(adv_naive_mean[2].item()) > 0.0
    assert float(adv_policy[2].item()) < 0.0
    assert float(adv_policy[0].item()) > 0.0


def test_select_clean_candidates_structural_coverage() -> None:
    n = 15
    act_mat = np.zeros((n, ACTION_DIM), dtype=np.float32)
    act_mat[:, ACTION_OFFSET_KIND_OH + KIND_SINGLE_IDX] = 1.0
    act_mat[12, ACTION_OFFSET_KIND_OH + KIND_SINGLE_IDX] = 0.0
    act_mat[12, ACTION_OFFSET_KIND_OH + KIND_PASS_IDX] = 1.0
    act_mat[13, ACTION_OFFSET_KIND_OH + KIND_SINGLE_IDX] = 0.0
    act_mat[13, ACTION_OFFSET_KIND_OH + KIND_STRAIGHT_IDX] = 1.0

    lg_main = np.linspace(5.0, -5.0, n, dtype=np.float32)
    lg_div1 = np.zeros(n, dtype=np.float32)
    lg_div1[7] = 10.0
    lg_div1[8] = 9.0

    c_fol = select_clean_candidates(lg_main, act_mat, is_free_lead=False, lg_div1=lg_div1, k_max=6)
    assert len(c_fol) == 6 and len(set(c_fol)) == 6
    assert {0, 1, 2, 7, 8, 12} == set(c_fol)

    c_fl = select_clean_candidates(lg_main, act_mat, is_free_lead=True, lg_div1=lg_div1, k_max=6)
    assert len(c_fl) == 6 and len(set(c_fl)) == 6
    assert {0, 1, 2, 7, 8, 13} == set(c_fl)


def test_dual_channel_progress_gate_and_room_mix() -> None:
    """Verify dual-channel progress gate (strict anti-regression) and balanced 6-room pool."""
    th = ParetoGateThresholds()

    # Channel A: mirrored H2H win + all 4 anti-regression gates pass
    g_a = compute_dual_channel_gates(
        h2h_bean_ev=0.06,
        h2h_p_gt_zero=0.92,
        het_delta_prev=0.01,
        het_p_gt_zero=0.60,
        g2_buckets=True,
        g3_het_partner=True,
        g4_tactics=True,
        g5_canary_zero_reg=True,
        thresholds=th,
    )
    assert g_a["G1_H2H"] is True
    assert g_a["G1_HetWin"] is False
    assert g_a["G1_DualWin"] is True
    assert g_a["ALL_PASS"] is True

    # Channel B: strong heterogeneous win (like iter01_a075: +0.108, p=98.6%) with non-regressing H2H (+0.011)
    g_b = compute_dual_channel_gates(
        h2h_bean_ev=0.011,
        h2h_p_gt_zero=0.585,
        het_delta_prev=0.108,
        het_p_gt_zero=0.986,
        g2_buckets=True,
        g3_het_partner=True,
        g4_tactics=True,
        g5_canary_zero_reg=True,
        thresholds=th,
    )
    assert g_b["G1_H2H"] is False
    assert g_b["G1_HetWin"] is True
    assert g_b["G1_DualWin"] is True
    assert g_b["ALL_PASS"] is True

    # Reject if H2H regresses below -0.02 even when Het is huge
    g_reg_h2h = compute_dual_channel_gates(
        h2h_bean_ev=-0.025,
        h2h_p_gt_zero=0.30,
        het_delta_prev=0.15,
        het_p_gt_zero=0.99,
        g2_buckets=True,
        g3_het_partner=True,
        g4_tactics=True,
        g5_canary_zero_reg=True,
        thresholds=th,
    )
    assert g_reg_h2h["G1_DualWin"] is False
    assert g_reg_h2h["ALL_PASS"] is False

    # Reject flat noise
    g_flat = compute_dual_channel_gates(
        h2h_bean_ev=0.01,
        h2h_p_gt_zero=0.60,
        het_delta_prev=0.02,
        het_p_gt_zero=0.68,
        g2_buckets=True,
        g3_het_partner=True,
        g4_tactics=True,
        g5_canary_zero_reg=True,
        thresholds=th,
    )
    assert g_flat["ALL_PASS"] is False

    # Any anti-regression veto MUST reject even when BOTH channels win
    for veto in ("g2_buckets", "g3_het_partner", "g4_tactics", "g5_canary_zero_reg"):
        kw = {
            "h2h_bean_ev": 0.12,
            "h2h_p_gt_zero": 0.99,
            "het_delta_prev": 0.12,
            "het_p_gt_zero": 0.99,
            "g2_buckets": True,
            "g3_het_partner": True,
            "g4_tactics": True,
            "g5_canary_zero_reg": True,
            "thresholds": th,
        }
        kw[veto] = False
        g_veto = compute_dual_channel_gates(**kw)
        assert g_veto["G1_DualWin"] is True
        assert g_veto["ALL_PASS"] is False

    # Balanced 6-room pool: 2/6 pure mirror, 3/6 v4 heterogeneous, 1/6 FableDan
    rooms_full = build_heterogeneous_room_pool(["control", "hco_bc", "aggro", "league"], has_fabledan=True)
    assert len(rooms_full) == 6
    assert all(r[0] == "champ" for r in rooms_full)
    assert sum(1 for r in rooms_full if r == ["champ", "champ", "champ", "champ"]) == 2
    assert sum(1 for r in rooms_full if "fabledan" in r) == 1


def test_deploy_only_clone_soup_and_distill_gradient_isolation(tmp_path: Path) -> None:
    """Always-running test verifying deploy_only=True clone, Model Soup, anchor_kl, and zero mutation."""
    rooms_full = build_heterogeneous_room_pool(["control", "hco_bc", "aggro", "league"], has_fabledan=True)
    assert all(r[0] == "champ" for r in rooms_full)
    assert any("fabledan" in r for r in rooms_full)

    _, net_a = _export_and_reload_compact_deploy(tmp_path, "deploy_a", seed=1)
    _, net_b = _export_and_reload_compact_deploy(tmp_path, "deploy_b", seed=2)

    cloned = _clone_deploy_model(net_a, torch.device("cpu"))
    assert cloned.deploy_only is True
    assert cloned.oracle_critic is None

    soup0 = interpolate_model_soup(net_a, net_b, 0.0, torch.device("cpu"))
    soup1 = interpolate_model_soup(net_a, net_b, 1.0, torch.device("cpu"))
    assert soup0.deploy_only is True and soup1.deploy_only is True
    for k, va in net_a.state_dict().items():
        if torch.is_floating_point(va):
            assert torch.allclose(soup0.state_dict()[k], va, atol=1e-6)
            assert torch.allclose(soup1.state_dict()[k], net_b.state_dict()[k], atol=1e-6)

    # Synthetic dataset for gradient-isolation & anchor_kl check (both same_as_anchor True & False)
    rng = np.random.default_rng(7)
    synth_data = []
    for _ in range(8):
        n_act = 8
        synth_data.append(
            {
                "state_vec": rng.normal(size=(STATE_DIM,)).astype(np.float16),
                "hist_mat": rng.normal(size=(HISTORY_LEN, HISTORY_DIM)).astype(np.float16),
                "act_mat": rng.normal(size=(n_act, ACTION_DIM)).astype(np.float16),
                "old_logits": rng.normal(size=(n_act,)).astype(np.float32),
                "cand_idxs": np.array([0, 1, 2, 3], dtype=np.int64),
                "q_vals": np.array([0.5, -0.5, 0.25, -0.25], dtype=np.float32),
            }
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net_a.to(dev)
    net_b.to(dev)
    snap_a = {k: v.detach().clone() for k, v in net_a.state_dict().items()}
    snap_b = {k: v.detach().clone() for k, v in net_b.state_dict().items()}

    # Test distinct prev_champ (net_b) & frozen anchor (net_a) + FP16 GradScaler path when on CUDA!
    req_amp = "fp16" if dev.type == "cuda" else "fp32"
    updated, stats = distill_unbiased_mirror_descent(
        net_b,
        net_a,
        synth_data,
        eta=3.0,
        kl_beta=0.06,
        anchor_kl_beta=0.02,
        anc_weight=0.40,
        lr=1e-4,
        epochs=1,
        batch_size=4,
        device=dev,
        amp_dtype=req_amp,
    )
    assert updated.deploy_only is True
    assert stats["anchor_kl"] > 0.0
    assert stats["skipped_nonfinite"] == 0

    # Verify prev_champ & anchor_net received ZERO gradients and ZERO weight mutation
    for m, snap in ((net_a, snap_a), (net_b, snap_b)):
        for p in m.parameters():
            assert p.grad is None
        for k, v in m.state_dict().items():
            assert torch.equal(v, snap[k]), f"Unexpected mutation of {k}"

    # Verify v_pub_head and belief_head weights were NOT mutated (actor-only AdamW isolation)
    for k, v in updated.state_dict().items():
        if k.startswith(("v_pub_head.", "belief_head.")):
            assert torch.equal(v, snap_b[k]), f"Non-actor parameter {k} was mutated!"


def test_compact_deploy_e2e_promotion_resume_and_missing_best_guard(tmp_path: Path) -> None:
    """Always-running synthetic E2E test verifying promotion, wiped-SSD resume, and fail-closed guards."""
    base_ckpt, _ = _export_and_reload_compact_deploy(tmp_path, "base_compact", seed=11)
    ctrl_ckpt, _ = _export_and_reload_compact_deploy(tmp_path, "ctrl_compact", seed=22)

    work_dir = tmp_path / "work"
    drive_dir = tmp_path / "drive"
    parser = build_arg_parser()

    # Invalid CLI bound check
    bad_args = parser.parse_args(
        ["--base-ckpt", str(base_ckpt), "--work-dir", str(work_dir), "--eval-h2h-pairs", "0"]
    )
    with pytest.raises(ValueError, match="--eval-h2h-pairs"):
        run_counterfactual_pi(bad_args)

    common_args = [
        "--base-ckpt", str(base_ckpt),
        "--control-ckpt", str(ctrl_ckpt),
        "--disable-fabledan",
        "--work-dir", str(work_dir),
        "--drive-dir", str(drive_dir),
        "--states-per-iter", "16",
        "--parallel-games", "8",
        "--flush-branches", "48",
        "--chunk-size", "16",
        "--eval-h2h-pairs", "3",
        "--eval-het-per-arch", "2",
        "--eval-fable-pairs", "0",
        "--min-h2h-bean-ev", "-10.0",
        "--min-h2h-p", "0.0",
        "--max-nll-drift", "5.0",
        "--epochs", "1",
        "--batch-size", "8",
        "--device", "cpu",
        "--amp-dtype", "fp32",
        "--seed", "20261210",
    ]
    # Force guaranteed promotion on iter 1 by loosening Gate 2/3 thresholds via subclass-free check or realistic args:
    # Run iter 1
    args1 = parser.parse_args(common_args + ["--num-iters", "1"])
    res1 = run_counterfactual_pi(args1)
    assert res1["history_len"] == 1
    assert (drive_dir / "run_state.json").is_file()
    assert (drive_dir / "cf_pi_metrics.jsonl").is_file()
    assert (drive_dir / "best_deploy.pt").is_file()

    # Wipe work_dir and resume into iter 2
    shutil.rmtree(work_dir)
    args2 = parser.parse_args(common_args + ["--num-iters", "2", "--resume"])
    res2 = run_counterfactual_pi(args2)
    assert res2["history_len"] == 1
    st2 = json.loads((drive_dir / "run_state.json").read_text(encoding="utf-8"))
    assert st2["completed_iters"] == 2
    rows = [
        json.loads(ln)
        for ln in (drive_dir / "cf_pi_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [r["iter"] for r in rows] == [1, 2]

    # Also verify rejected iteration archives iter_01_best_cand.pt without overwriting best_deploy.pt
    rej_work = tmp_path / "rej_work"
    rej_drive = tmp_path / "rej_drive"
    rej_args = parser.parse_args(
        [
            "--base-ckpt", str(base_ckpt),
            "--control-ckpt", str(ctrl_ckpt),
            "--disable-fabledan",
            "--work-dir", str(rej_work),
            "--drive-dir", str(rej_drive),
            "--num-iters", "1",
            "--states-per-iter", "12",
            "--parallel-games", "6",
            "--flush-branches", "36",
            "--chunk-size", "12",
            "--eval-h2h-pairs", "2",
            "--eval-het-per-arch", "2",
            "--eval-fable-pairs", "0",
            "--min-h2h-bean-ev", "9.0",
            "--min-het-promote-ev", "9.0",
            "--epochs", "1",
            "--batch-size", "6",
            "--device", "cpu",
            "--amp-dtype", "fp32",
            "--seed", "20261211",
        ]
    )
    run_counterfactual_pi(rej_args)
    assert (rej_drive / "iter_01_best_cand.pt").is_file()
    rej_row = json.loads((rej_drive / "cf_pi_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rej_row["promoted"] is False
    assert rej_row["archived_candidate"] == "iter_01_best_cand.pt"

    # HIGH-1 Fail-Closed Guard: if run_state says promoted_count > 0 and best_deploy.pt is missing -> raise FileNotFoundError!
    shutil.rmtree(work_dir)
    st_fake = dict(st2)
    st_fake["promoted_count"] = 1
    (drive_dir / "run_state.json").write_text(json.dumps(st_fake), encoding="utf-8")
    (drive_dir / "best_deploy.pt").unlink()
    args3 = parser.parse_args(common_args + ["--num-iters", "3", "--resume"])
    with pytest.raises(FileNotFoundError, match="promoted_count=1"):
        run_counterfactual_pi(args3)


def test_mixed_v4_and_fabledan_gpu_table_stepping() -> None:
    fable_w = _resolve_fable_weights()
    if fable_w is None or not fable_w.is_file():
        pytest.skip("FableDan weights not found locally")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = DanKSv4Net(_tiny_cfg(), deploy_only=True).to(dev).eval()
    fable = BatchedTorchFableModel.from_npz(fable_w, device=dev)

    cpp = native_bridge.get_native_module()
    deals = make_deals(620000, 4)
    tables = []
    pols = []
    for d in deals:
        t = cpp.FastTable(512)
        t.reset_from_hands(d["lvl_idx"], d["fp"], d["dealt"], 0)
        tables.append(t)
        pols.append(["v4", "fabledan", "v4", "fabledan"])

    run_batched_policy_tables(
        tables,
        pols,
        {"v4": net},
        fable_model=fable,
        device=dev,
        amp_dtype="auto",
        chunk_size=16,
    )
    for t in tables:
        assert t.done
        assert sorted(list(t.finish_order)) == [0, 1, 2, 3]


@pytest.mark.skipif(
    not (U199_CKPT.is_file() and CTRL_CKPT.is_file()),
    reason="Real v4.5 deploy checkpoints not found locally",
)
def test_cli_gpu_e2e_smoke_and_resume(tmp_path: Path) -> None:
    """Real end-to-end GPU smoke + --resume test using real u=199, control_30k, FableDan, Canary-9, Blind-47."""
    fable_w = _resolve_fable_weights()
    if fable_w is None or not fable_w.is_file():
        pytest.skip("FableDan weights not found locally")
    work_dir = tmp_path / "work"
    drive_dir = tmp_path / "drive"
    parser = build_arg_parser()

    common_args = [
        "--base-ckpt", str(U199_CKPT),
        "--control-ckpt", str(CTRL_CKPT),
        "--fabledan-weights", str(fable_w),
        "--canary-path", str(CANARY_PATH),
        "--blind-path", str(BLIND_47_PATH),
        "--manifest-path", str(MANIFEST_PATH),
        "--work-dir", str(work_dir),
        "--drive-dir", str(drive_dir),
        "--states-per-iter", "32",
        "--parallel-games", "16",
        "--flush-branches", "96",
        "--chunk-size", "64",
        "--eval-h2h-pairs", "6",
        "--eval-het-per-arch", "4",
        "--eval-fable-pairs", "4",
        "--min-h2h-bean-ev", "-10.0",
        "--min-h2h-p", "0.0",
        "--max-nll-drift", "5.0",
        "--epochs", "1",
        "--batch-size", "16",
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
        "--amp-dtype", "auto",
        "--seed", "20261210",
    ]

    args1 = parser.parse_args(common_args + ["--num-iters", "1"])
    res1 = run_counterfactual_pi(args1)
    assert res1["history_len"] == 1
    assert (drive_dir / "best_deploy.pt").is_file()
    assert (drive_dir / "run_state.json").is_file()
    assert (drive_dir / "cf_pi_metrics.jsonl").is_file()

    shutil.rmtree(work_dir)
    args2 = parser.parse_args(common_args + ["--num-iters", "2", "--resume"])
    res2 = run_counterfactual_pi(args2)
    assert res2["history_len"] == 1
    lines = [
        json.loads(ln)
        for ln in (drive_dir / "cf_pi_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [r["iter"] for r in lines] == [1, 2]
    reloaded, _ = load_deploy_checkpoint(drive_dir / "best_deploy.pt", map_location="cpu")
    assert reloaded.deploy_only is True
    assert all(not k.startswith("oracle_critic.") for k in reloaded.state_dict().keys())


def test_v46_notebook_ast_redlines_cli_flags_and_synthetic_exec(tmp_path: Path) -> None:
    nb_path = COLAB_DIR / CF_PI_NOTEBOOK_NAME
    assert nb_path.is_file()
    nb_disk = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb_disk == build_v46_counterfactual_pi_notebook()

    code_sources = ["".join(c["source"]) for c in nb_disk["cells"] if c["cell_type"] == "code"]
    assert len(code_sources) == 6

    # 1. Pure Python 3.10+ AST + zero v3/NewRet/Tier-2 execution
    for idx, src in enumerate(code_sources):
        tree = ast.parse(src, filename=f"cf_pi_cell_{idx}", feature_version=(3, 10))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert "newret" not in a.name.lower()
                    assert a.name != "DanKS" and not a.name.startswith("DanKS.")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "newret" not in mod.lower()
                assert mod != "DanKS" and not mod.startswith("DanKS.")
                for a in node.names:
                    assert a.name != "run_tier2_local_v3_duel"
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id != "run_tier2_local_v3_duel"
                elif isinstance(node.func, ast.Attribute):
                    assert node.func.attr != "run_tier2_local_v3_duel"

    # 2. Verify Cell 2 wires sys.path for V4_CODE_ROOT and LOCAL_BUNDLE (BLOCKER-3 guard)
    assert "sys.path.insert(0, p_str)" in code_sources[1]
    assert "V4_CODE_ROOT" in code_sources[1] and "LOCAL_BUNDLE" in code_sources[1]

    # 3. Synthetic execution of Cell 3 (catches BLOCKER-2 NameError & verifies exact CLI flags!)
    launched: list[tuple[list[str], Path]] = []
    cell3_src = code_sources[3]
    # Replace subprocess.Popen inside run_streaming_subprocess via monkeypatching after compile,
    # or wrap run_streaming_subprocess call by pre-injecting a stub via exec transform:
    # Even cleaner: run the AST statements of Cell 3 replacing the final run_streaming_subprocess call target!
    cell3_tree = ast.parse(cell3_src, filename="cf_pi_cell_3", feature_version=(3, 10))
    # Verify run_streaming_subprocess is defined AND called in Cell 3
    defined_fns = {n.name for n in cell3_tree.body if isinstance(n, ast.FunctionDef)}
    called_fns = {
        n.func.id for n in ast.walk(cell3_tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    assert "run_streaming_subprocess" in defined_fns
    assert "run_streaming_subprocess" in called_fns
    assert "_stream_subprocess" not in called_fns

    # Execute Cell 3 with subprocess.Popen mocked to capture cf_pi_cmd end-to-end!
    class _DummyProc:
        def __init__(self, cmd, cwd=None, env=None, **_kw):
            launched.append((list(cmd), Path(cwd)))
            self.stdout = io.StringIO("[mock ok]\n")
            self.returncode = 0

        def wait(self):
            return 0

        def poll(self):
            return 0

    import subprocess as _real_subp
    orig_popen = _real_subp.Popen
    _real_subp.Popen = _DummyProc  # type: ignore[assignment]
    try:
        ns: dict[str, Any] = {
            "V4_CODE_ROOT": tmp_path / "bundle" / "versions" / "v4",
            "LOCAL_BUNDLE": tmp_path / "bundle",
            "CF_PI_SCRIPT": tmp_path / "train_counterfactual_pi.py",
            "LOCAL_BASE_CKPT": tmp_path / "base.pt",
            "WORK_DIR": tmp_path / "work",
            "DRIVE_OUT_DIR": tmp_path / "drive",
            "FABLE_WEIGHTS": tmp_path / "fable.npz",
            "CANARY_PATH": tmp_path / "canary.json",
            "BLIND_47_PATH": tmp_path / "blind.jsonl",
            "DATA_MANIFEST_PATH": tmp_path / "manifest.json",
            "NUM_ITERS": 4,
            "STATES_PER_ITER": 25000,
            "K_CANDS": 6,
            "PARALLEL_GAMES": 192,
            "FLUSH_BRANCHES": 1024,
            "CHUNK_SIZE": 256,
            "ETA": 4.0,
            "MIN_ETA": 1.5,
            "KL_BETA": 0.06,
            "ANCHOR_KL_BETA": 0.02,
            "ANC_WEIGHT": 0.40,
            "LR": 3e-5,
            "EPOCHS": 1,
            "BATCH_SIZE": 64,
            "EVAL_H2H_PAIRS": 500,
            "EVAL_HET_PER_ARCH": 250,
            "EVAL_FABLE_PAIRS": 250,
            "MIN_H2H_BEAN_EV": 0.03,
            "MIN_H2H_P": 0.85,
            "MIN_H2H_NONREG": -0.02,
            "MIN_HET_PROMOTE_EV": 0.05,
            "MIN_HET_PROMOTE_P": 0.90,
            "MAX_NLL_DRIFT": 0.08,
            "MAX_CONSECUTIVE_REJECTS": 2,
            "SEED": 20261210,
            "STAGED_REFS": {
                "control": tmp_path / "ctrl.pt",
                "aggro": tmp_path / "aggro.pt",
                "league": tmp_path / "league.pt",
                "hco_bc": tmp_path / "hco.pt",
            },
        }
        exec(compile(cell3_src, "<cf_pi_cell_3>", "exec"), ns)
    finally:
        _real_subp.Popen = orig_popen  # type: ignore[assignment]

    assert len(launched) == 1
    cmd_argv = launched[0][0]
    # Validate the ACTUAL emitted command line parses cleanly via train_counterfactual_pi.build_arg_parser()!
    parser = build_arg_parser()
    parsed = parser.parse_args(cmd_argv[3:])
    assert parsed.num_iters == 4
    assert parsed.states_per_iter == 25000
    assert parsed.min_h2h_nonreg == pytest.approx(-0.02)
    assert parsed.min_het_promote_ev == pytest.approx(0.05)
    assert parsed.min_het_promote_p == pytest.approx(0.90)
    assert parsed.resume is True
    assert parsed.control_ckpt.endswith("ctrl.pt")
    assert parsed.hco_bc_ckpt.endswith("hco.pt")

    # 4. Synthetic execution of Cell 4 (summary rendering) & Cell 5 (inventory)
    work_d = tmp_path / "work"
    drive_d = tmp_path / "drive"
    work_d.mkdir(exist_ok=True)
    drive_d.mkdir(exist_ok=True)
    sample_row = {
        "iter": 1,
        "promoted": True,
        "chosen_alpha": 1.0,
        "eta_used": 4.0,
        "iter_elapsed_s": 120.0,
        "chosen_eval": {
            "h2h_vs_prev": {"wr": 0.52, "bean_ev": 0.11, "p_gt_zero": 0.96},
            "h2h_vs_anchor": {"wr": 0.52, "bean_ev": 0.11, "p_gt_zero": 0.96},
            "het_overall": {"wr": 51.2, "delta_anchor": 0.06},
            "fable_2v2": {"wr": 73.1, "bean_ev": 1.50},
            "blind_47": {"mc_nll": 0.93, "mc_top1": 71.7},
            "in_game_telem": {"eb_rate": 7.1, "fl_straight": 7.3},
            "canary": {"passed": 5, "total": 9},
            "gates": {"ALL_PASS": True},
            "het_by_bucket": {"3.0-5.0": {"bean_ev": -0.15, "delta_prev": 0.12, "delta_anchor": 0.12}},
        },
    }
    (work_d / "cf_pi_metrics.jsonl").write_text(json.dumps(sample_row) + "\n", encoding="utf-8")
    (drive_d / "best_deploy.pt").write_bytes(b"stub")
    ns45 = {"WORK_DIR": work_d, "DRIVE_OUT_DIR": drive_d}
    exec(compile(code_sources[4], "<cf_pi_cell_4>", "exec"), ns45)
    exec(compile(code_sources[5], "<cf_pi_cell_5>", "exec"), ns45)
