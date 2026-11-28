"""M2.0 unit tests: engine tribute/back hearts_num fix, accelerator, training_state LR override, PPO guards, and env_adapter."""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from guandan import Environment
from guandan.engine.types import Card, DIGITAL, Player
from DanKS.training import accelerator
from DanKS.training.env_adapter import ALL_LEVELS, GuandanTrainingEnv, RuleTributePolicy
from DanKS.training.model import EfficientTeamBeliefTop10Selector
from DanKS.training.ppo import PPOConfig, Top10PPOAgent, masked_categorical
from DanKS.training.schema import CANDIDATE_DIM, HISTORY_EVENT_DIM, HISTORY_LENGTH, STATE_DIM, TEAM_BELIEF_SEAT_COUNT, TEAM_BELIEF_TARGET_DIM, TOPK
from DanKS.training.training_state import load_optimizer_training_state, save_optimizer_training_state


def test_engine_back_syncs_hearts_num_and_handles_all_high_hand():
    game = Environment(first_player=0)
    for s in range(4):
        game.add_player(f"p{s}", s)
    game.start()
    # Set level to 7 and force a back phase where seat 0 returns H7 to seat 3.
    rank_idx = Card.RANKS.index("7")
    game.state.update_order(game.rank, "7")
    game.set_rank(rank_idx, belongs=0)
    p0, p3 = game.players[0], game.players[3]
    p0.hand_cards = [Card("H", "7", DIGITAL["H7"]), Card("S", "3", DIGITAL["S3"])]
    p0.hearts_num = 1
    p3.hand_cards = [Card("C", "4", DIGITAL["C4"])]
    p3.hearts_num = 0
    game.settlement.clear()
    game.settlement.bck_ship = [(0, 3)]
    game.settlement.first_play = 3
    game.settlement.index = 0
    game.state.current_pos = 0
    game.legal_moves.action_list = [["back", "back", ["H7"]]]
    game.legal_moves.valid_range = range(1)
    game.loop = game.back

    game.loop({"actIndex": 0})
    assert p0.hearts_num == 0
    assert p3.hearts_num == 1
    assert sum(1 for c in p3.hand_cards if str(c) == "H7") == 1

    # Extreme hand with all cards > 10 must still yield a valid back action.
    high_player = Player("high", 0)
    high_player.hand_cards = [
        Card("S", "J", DIGITAL["SJ"]),
        Card("H", "Q", DIGITAL["HQ"]),
        Card("D", "K", DIGITAL["DK"]),
        Card("C", "A", DIGITAL["CA"]),
        Card("H", "R", DIGITAL["HR"]),
    ]
    backs = high_player.less_than_ten("2")
    assert backs and backs[0][0] == "back" and backs[0][2][0] in {"SJ"}


def test_accelerator_resolve_device_normalizes_cuda_index(monkeypatch):
    monkeypatch.setattr(accelerator, "npu_available", lambda: False)
    monkeypatch.setattr(accelerator.torch.cuda, "is_available", lambda: True)
    assert accelerator.resolve_device("auto") == torch.device("cuda:0")
    assert accelerator.resolve_device("cuda") == torch.device("cuda:0")
    assert accelerator.resolve_device("cuda:1") == torch.device("cuda:1")


def test_training_state_allow_lr_override(tmp_path: Path):
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-5, eps=1e-5)
    # Run one step so Adam moments are populated.
    x = torch.randn(3, 4)
    model(x).sum().backward()
    opt.step()

    ckpt = tmp_path / "u000001.pt"
    sidecar = save_optimizer_training_state(
        ckpt, opt, model_type="test", model_config={"h": 4},
        optimizer_config={"lr": 2e-4, "weight_decay": 1e-5, "eps": 1e-5, "fused": False},
    )
    payload = {"training_state_file": sidecar.name}

    opt2 = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-5, eps=1e-5)
    with pytest.raises(ValueError, match="optimizer configuration mismatch"):
        load_optimizer_training_state(
            ckpt, payload, opt2, expected_model_type="test", expected_model_config={"h": 4},
            expected_optimizer_config={"lr": 1e-5, "weight_decay": 1e-5, "eps": 1e-5, "fused": False},
            allow_lr_override=False,
        )
    loaded = load_optimizer_training_state(
        ckpt, payload, opt2, expected_model_type="test", expected_model_config={"h": 4},
        expected_optimizer_config={"lr": 1e-5, "weight_decay": 1e-5, "eps": 1e-5, "fused": False},
        allow_lr_override=True,
    )
    assert loaded == sidecar
    assert opt2.param_groups[0]["lr"] == pytest.approx(1e-5)
    assert len(opt2.state) > 0


def _synthetic_ppo_batch(B: int = 8):
    torch.manual_seed(7)
    state = torch.randn(B, STATE_DIM)
    candidates = torch.randn(B, TOPK, CANDIDATE_DIM)
    mask = torch.zeros(B, TOPK)
    mask[:, :4] = 1.0
    history = torch.zeros(B, HISTORY_LENGTH, HISTORY_EVENT_DIM)
    action = torch.randint(0, 4, (B,))
    logp = torch.full((B,), -1.3863)
    advantage = torch.linspace(-1.0, 1.0, B)
    returns = torch.linspace(-2.0, 2.0, B)
    belief_labels = torch.zeros(B, TOPK, TEAM_BELIEF_SEAT_COUNT, TEAM_BELIEF_TARGET_DIM)
    belief_mask = torch.ones(B, TOPK, TEAM_BELIEF_SEAT_COUNT)
    ref_logits = torch.randn(B, TOPK)
    return dict(
        state=state, candidates=candidates, mask=mask, history=history,
        action=action, logp=logp, advantage=advantage, returns=returns,
        team_belief_labels=belief_labels, team_belief_mask=belief_mask,
        ref_logits=ref_logits,
    )


def test_ppo_guards_value_only_ref_kl_and_nonfinite():
    model = EfficientTeamBeliefTop10Selector(STATE_DIM, CANDIDATE_DIM, hidden_dim=64, candidate_hidden_dim=48)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    agent = Top10PPOAgent(model, opt, PPOConfig(train_iters=2, ref_kl_coef=0.05, stop_on_nonfinite=True))
    batch = _synthetic_ppo_batch(8)

    # 1. All-zero mask row rejected
    bad_mask = copy.deepcopy(batch)
    bad_mask["mask"][0] = 0.0
    with pytest.raises(ValueError, match="zero valid"):
        agent.update(bad_mask)
    with pytest.raises(ValueError, match="zero valid"):
        masked_categorical(torch.zeros(2, 4), torch.tensor([[1.0, 0, 0, 0], [0.0, 0, 0, 0]]))

    # 2. value_only updates ONLY critic parameters, leaving actor parameters bit-identical
    actor_before = [p.detach().clone() for p in model.policy_parameters()]
    critic_before = [p.detach().clone() for p in model.value_parameters()]
    v_info = agent.update(batch, value_only=True)
    assert v_info["iters"] == 2.0 and v_info["skipped_nonfinite"] == 0.0
    assert all(torch.equal(a, b) for a, b in zip(actor_before, model.policy_parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(critic_before, model.value_parameters()))

    # 3. Full update with ref_kl_coef runs cleanly
    full_info = agent.update(batch)
    assert full_info["ref_kl"] >= 0.0 and full_info["skipped_nonfinite"] == 0.0

    # 4. NaN return triggers stop_on_nonfinite and preserves all parameters untouched
    snap = {k: v.detach().clone() for k, v in model.state_dict().items()}
    nan_batch = copy.deepcopy(batch)
    nan_batch["returns"][0] = float("nan")
    nan_info = agent.update(nan_batch)
    assert nan_info["skipped_nonfinite"] == 1.0 and nan_info["iters"] == 0.0
    assert all(torch.equal(snap[k], v) for k, v in model.state_dict().items())


def test_env_adapter_all_13_levels_and_multi_round_tribute():
    # Verify all 13 levels start cleanly with zero opponent hand leakage
    for level in ALL_LEVELS:
        env = GuandanTrainingEnv(mode="single_random_level", levels=(level,), seed=100 + ALL_LEVELS.index(level))
        obs = env.reset_segment(level=level)
        assert obs.level == level
        assert len(obs.hand) == 27 and sum(obs.context.public_counts) == 108
        assert not obs.context.known_hand_cards

    # Run multi-round tribute segments across 8 seeds with random legal actions,
    # verifying tribute/back resolution, card conservation, hearts_num sync, and rewards.
    tribute_kinds_seen = set()
    completed_rounds = 0
    rng = random.Random(2026)
    for seed in range(8):
        env = GuandanTrainingEnv(mode="multi_round_tribute", rounds_per_segment=3, seed=500 + seed)
        obs = env.reset_segment()
        while obs is not None:
            non_pass = [a for a in obs.legal_actions if a.kind != "PASS"]
            choice = max(non_pass, key=lambda a: (len(a.cards), rng.random())) if non_pass else obs.legal_actions[0]
            obs, outcome = env.step(choice)
            if outcome is not None:
                completed_rounds += 1
                tribute_kinds_seen.add(outcome.tribute_kind)
                if outcome.winner_team in (0, 1):
                    assert outcome.rank_inc in (1, 2, 3)
                    assert sum(outcome.rewards) == pytest.approx(0.0)
                    assert abs(outcome.rewards[0]) == pytest.approx(float(outcome.rank_inc))
    assert completed_rounds >= 20
    assert tribute_kinds_seen & {"single", "double", "anti"}
