from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

import DanKS.retrieval.ranker as ranker_mod
import DanKS.retrieval.tempo as tempo_mod
from DanKS.training.cloud_stage2_hco import (
    LOCKED_BLIND_TEST_SHA256,
    _assert_not_blind_test,
    compute_opening_strength_v3,
    fit_convex_platt_temperature,
    sha256_file,
    use_legacy_retv2,
)


def test_blind_test_anti_leakage_lock() -> None:
    blind = Path("d:/project/DanKS/runs/colab_stage2_hco/data/room_blind_test_47.jsonl")
    if blind.is_file():
        assert sha256_file(blind) == LOCKED_BLIND_TEST_SHA256
        with pytest.raises(RuntimeError, match="SECURITY/LEAKAGE BLOCK"):
            _assert_not_blind_test(blind, "room_train_path")


def test_convex_platt_temperature_recovers_true_scale() -> None:
    rng = np.random.default_rng(20261205)
    n = 600
    true_logits = rng.normal(0.0, 1.1, size=(n, 10)).astype(np.float32)
    mask = np.ones((n, 10), dtype=np.uint8)
    mask[:, 8:] = 0
    masked_true = np.where(mask > 0, true_logits, -1e9)
    probs = np.where(mask > 0, np.exp(masked_true - masked_true.max(axis=-1, keepdims=True)), 0.0)
    probs /= probs.sum(axis=-1, keepdims=True)
    y = np.asarray([rng.choice(10, p=probs[i]) for i in range(n)], dtype=np.int64)

    # Artificially over-sharpen logits by 2.5x; T* should recover ~2.5 and lower NLL
    overconfident = true_logits * 2.5
    cal = fit_convex_platt_temperature(overconfident, mask, y)
    assert 2.0 <= cal["temperature_star"] <= 3.1
    assert cal["val_nll_after"] < cal["val_nll_before"] - 0.15
    assert cal["val_ece_after"] <= 0.06


def test_use_legacy_retv2_restores_v3_hooks_cleanly() -> None:
    orig_cd = ranker_mod.control_deficit_and_role_potential
    orig_pl = ranker_mod.posterior_lead_potential
    orig_pd = ranker_mod.prune_dominated_lead_candidates
    orig_mb = tempo_mod._must_block

    with use_legacy_retv2():
        assert ranker_mod.control_deficit_and_role_potential() == 0.0
        assert ranker_mod.posterior_lead_potential() == 0.0
        assert ranker_mod.prune_dominated_lead_candidates([1, 2, 3]) == [1, 2, 3]

    assert ranker_mod.control_deficit_and_role_potential is orig_cd
    assert ranker_mod.posterior_lead_potential is orig_pl
    assert ranker_mod.prune_dominated_lead_candidates is orig_pd
    assert tempo_mod._must_block is orig_mb


def test_stage0_opening_strength_no_level_bomb_double_count() -> None:
    # 4 plain level cards ('6') forming a 4-bomb + scattered cards should NOT double-count +2.20
    hand = [
        "S6", "C6", "D6", "S6",
        "S2", "C3", "D4", "H5", "S7", "C8", "D9", "HT",
        "SJ", "SJ", "CQ", "CQ", "DK", "DK", "SA",
        "C2", "C2", "D3", "D3", "H7", "H7", "S8", "S8",
    ]
    score = compute_opening_strength_v3(hand, "6")
    # 4-bomb (2.10) + A (0.35) + 2*K (0.40) - penalties -> strictly below 6.20 double threshold
    assert score < 5.5
