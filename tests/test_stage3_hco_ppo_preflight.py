"""Preflight unit + tiny end-to-end smoke locks for Stage 3 Cloud Human-Anchored PPO."""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys

import numpy as np
import pytest
import torch

from DanKS.training.kaggle_online_ppo import (
    LeaguePool,
    _HcoAuxNpzDataset,
    _sample_masked_top_p,
    main as ppo_main,
)


def test_sample_masked_top_p_never_picks_masked_or_tail() -> None:
    torch.manual_seed(20261205)
    # Slot 0 has ~82% mass, slot 1 has ~17%, slot 2 has ~1%, slots 3..9 masked out
    logits = torch.tensor([[3.0, 1.4, -1.5, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0]], dtype=torch.float32)
    mask = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    lg_rep = logits.repeat(500, 1)
    mk_rep = mask.repeat(500, 1)

    picked = _sample_masked_top_p(lg_rep, mk_rep, top_p=0.90)
    assert int((picked >= 3).sum().item()) == 0
    # Slot 2 (~0.9% tail after slot 0+1 = 99% >= 0.90) must be strictly truncated
    assert int((picked == 2).sum().item()) == 0
    assert int((picked == 0).sum().item()) > 300
    assert int((picked == 1).sum().item()) > 20

    # Single valid slot edge case
    mk_one = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    p1 = _sample_masked_top_p(logits, mk_one, top_p=0.90)
    assert int(p1.item()) == 2


def test_hco_aux_npz_dataset_blocks_blind_test_and_oversamples_room(tmp_path: Path) -> None:
    blind_fake = tmp_path / "room_blind_test_47.npz"
    blind_fake.write_bytes(b"dummy")
    with pytest.raises(RuntimeError, match="SECURITY/LEAKAGE BLOCK"):
        _HcoAuxNpzDataset([blind_fake])

    room_npz = tmp_path / "room_train_v3.npz"
    kscb_npz = tmp_path / "kscb_train_v3.npz"
    for p, n in ((room_npz, 4), (kscb_npz, 6)):
        np.savez_compressed(
            p,
            state=np.zeros((n, 444), dtype=np.float16),
            candidates=np.zeros((n, 10, 121), dtype=np.float16),
            mask=np.ones((n, 10), dtype=np.uint8),
            history=np.zeros((n, 15, 61), dtype=np.float16),
            action=np.zeros((n,), dtype=np.int8),
            returns=np.ones((n,), dtype=np.float32),
            is_clean_winner=np.ones((n,), dtype=np.uint8),
        )
    ds = _HcoAuxNpzDataset([room_npz, kscb_npz], clean_only=True, room_oversample=3)
    # 4 * 3 + 6 = 18 rows
    assert len(ds) == 18
    batch = ds.sample_batch(8, seed=7)
    assert batch["state"].shape == (8, 444)
    assert batch["action"].dtype == np.int64


def test_league_pool_hco_winner_sampling_and_resume_roundtrip() -> None:
    lp = LeaguePool(
        anchor_path="u40.pt",
        hco_winner_path="hco_winner.pt",
        self_play_prob=0.0,
        hco_winner_prob=0.65,
        anchor_prob=0.25,
        historical_prob=0.0,
        retrieval_prob=0.0,
        fabledan_prob=0.10,
        group_dro_eta=0.5,
    )
    rng = random.Random(42)
    picks = [lp.sample_opponent(rng) for _ in range(400)]
    assert picks.count("hco_winner") > 200
    assert picks.count("anchor_v011") > 50
    assert picks.count("fabledan") > 15

    lp.record_outcome("hco_winner", learner_won=True, learner_grade=2.0, is_post_warmup=True)
    snap = lp.to_dict()
    lp2 = LeaguePool(
        anchor_path="u40.pt",
        hco_winner_path="hco_winner.pt",
        self_play_prob=0.0,
        hco_winner_prob=0.65,
        anchor_prob=0.25,
        historical_prob=0.0,
        retrieval_prob=0.0,
        fabledan_prob=0.10,
    )
    lp2.restore_from_dict(snap)
    assert lp2.entries["hco_winner"].games == 1
    assert list(lp2.recent_hco_grades) == [2.0]


def test_stage3_end_to_end_tiny_smoke_with_spaces_in_path(tmp_path: Path) -> None:
    u40_pt = Path("D:/project/guance/local_data/models/catalog/danks-v3-retv2-armb-u000040/weights/retv2_armb_u000040.pt")
    blind_jsonl = Path("d:/project/DanKS/runs/colab_stage2_hco/data/room_blind_test_47.jsonl")
    fb_weights = Path("d:/project/DanKS/build/kaggle_cpu_eval_phase1/isolated/weights/fabledan_weights.npz")
    fb_src = Path("d:/project/DanKS/runs/local_b_val/kaggle_retv2_smoke_out/work_src/external")
    if not (u40_pt.is_file() and blind_jsonl.is_file() and fb_weights.is_file() and (fb_src / "fabledan").is_dir()):
        pytest.skip("Optional local smoke assets absent")

    # Explicitly include a SPACE in output directory (mimicking Google Drive 'Colab Notebooks/DanKs')
    out_dir = tmp_path / "Colab Notebooks" / "stage3_smoke_run"
    aux_npz = tmp_path / "room_train_v3.npz"
    np.savez_compressed(
        aux_npz,
        state=np.zeros((16, 444), dtype=np.float16),
        candidates=np.zeros((16, 10, 121), dtype=np.float16),
        mask=np.ones((16, 10), dtype=np.uint8),
        history=np.zeros((16, 15, 61), dtype=np.float16),
        action=np.zeros((16,), dtype=np.int8),
        returns=np.ones((16,), dtype=np.float32),
        is_clean_winner=np.ones((16,), dtype=np.uint8),
    )

    py_exe = Path(sys.executable).as_posix()
    hook_cmd = (
        f"'{py_exe}' -m DanKS.training.cloud_stage3_eval_hook "
        f"--ckpt '{{ckpt}}' --update {{update}} --output-dir '{{output_dir}}' "
        f"--hco-avg-ckpt '{u40_pt.as_posix()}' --hco-win-ckpt '{u40_pt.as_posix()}' "
        f"--blind-test-path '{blind_jsonl.as_posix()}' "
        f"--fabledan-weights '{fb_weights.as_posix()}' --fabledan-source '{fb_src.as_posix()}' "
        f"--workers 1 --smoke"
    )

    rc = ppo_main([
        "--init-checkpoint", u40_pt.as_posix(),
        "--anchor-checkpoint", u40_pt.as_posix(),
        "--ref-kl-checkpoint", u40_pt.as_posix(),
        "--hco-winner-checkpoint", u40_pt.as_posix(),
        "--hco-partner-checkpoint", u40_pt.as_posix(),
        "--hco-winner-prob", "0.60",
        "--hco-partner-prob", "0.80",
        "--hco-top-p", "0.90",
        "--self-play-prob", "0.0",
        "--anchor-prob", "0.20",
        "--historical-prob", "0.05",
        "--retrieval-prob", "0.0",
        "--fabledan-prob", "0.15",
        "--fabledan-weights", fb_weights.as_posix(),
        "--fabledan-source", fb_src.as_posix(),
        "--hco-aux-npz", aux_npz.as_posix(),
        "--hco-aux-clean-only",
        "--kscb-aux-coef", "0.03",
        "--kscb-aux-steps", "1",
        "--kscb-aux-batch-size", "8",
        "--output", out_dir.as_posix(),
        "--train-device", "cpu",
        "--opponent-device", "cpu",
        "--num-workers", "0",
        "--tables-per-worker", "2",
        "--min-update-steps", "12",
        "--batch-size", "8",
        "--epochs", "1",
        "--critic-warmup-updates", "1",
        "--critic-replay-epochs", "0",
        "--max-updates", "2",
        "--save-every-updates", "2",
        "--eval-every-updates", "2",
        "--eval-hook-cmd", hook_cmd,
        "--seed", "20261205",
    ])
    assert rc == 0
    assert (out_dir / "best_stage3_hco.pt").is_file()
    assert (out_dir / "best_stage3_hco.sha256").is_file()
    assert (out_dir / "stage3_report.md").is_file()
    lb = json.loads((out_dir / "stage3_leaderboard.json").read_text(encoding="utf-8"))
    assert lb["best_update"] == 2
    assert len(lb["evaluations"]) == 1
    assert lb["evaluations"][0]["gate1_hco_mirror"]["games"] == 2
    assert lb["evaluations"][0]["gate2_fabledan"]["games"] == 2
