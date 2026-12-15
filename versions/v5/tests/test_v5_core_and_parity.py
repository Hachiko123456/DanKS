"""Gate-0 verification tests for DanKS v5.0 (`danks_v5_schema_v3`) core, parity, and ONNX export."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

_THIS = Path(__file__).resolve()
_V5_ROOT = _THIS.parents[1]
_REPO_ROOT = _THIS.parents[3]
_V4_ROOT = _REPO_ROOT / "versions" / "v4"
for _p in (str(_V5_ROOT), str(_V4_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from guandan.engine.moves import Moves

import DanKS_v4.core.canonical as C4
import DanKS_v4.core.features as F4
import DanKS_v4.core.schema as S4
from DanKS_v4.data.loader import DEFAULT_MANIFEST_PATH, iter_canonical_games

import DanKS_v5.core.canonical as C5
import DanKS_v5.core.features as F5
import DanKS_v5.core.schema as S5
from DanKS_v5.model.network import DanKSv5Net, ModelConfig, compute_belief_loss
from DanKS_v5.model.onnx_export import export_danks_v5_onnx


def test_zero_copy_prefix_parity_on_real_games() -> None:
    """Assert bit-exact (max_abs_diff == 0.0) Schema v2 prefix parity across real games incl. >64 steps."""
    tc_val = _V4_ROOT / "data_clean" / "tencent_room_val.jsonl"
    assert tc_val.is_file(), f"Missing {tc_val}"

    turns_checked = 0
    turns_gt64 = 0
    max_state_diff = 0.0
    max_hist_diff = 0.0
    max_act_diff = 0.0
    max_bdist_diff = 0.0
    max_bbomb_diff = 0.0

    for g_idx, game in enumerate(iter_canonical_games(tc_val, manifest_path=DEFAULT_MANIFEST_PATH, allow_blind=False)):
        if g_idx >= 12:
            break
        lvl = str(game["level"])
        wild_lbl = f"H{lvl}"
        hands = [list(h) for h in game["initial_hands"]]
        played_abs = np.zeros((4, 54), dtype=np.float32)
        rem = [27, 27, 27, 27]
        first_finisher = None
        history_events = []

        last_eng = None
        last_kind = None
        last_rank = None
        last_cards = None
        last_size = 0
        last_player_abs = None

        for step_i, act in enumerate(game["actions"]):
            p = int(act["player"])
            is_fl = bool(act["free_lead_before"])
            if is_fl:
                last_eng = None
                last_kind = None
                last_rank = None
                last_cards = None
                last_size = 0
                last_player_abs = None

            is_pass = str(act["kind"]) == "pass"
            cname = "PASS" if is_pass else str(act["combo_name"])
            cards = [] if is_pass else list(act["cards"])
            rank = "PASS" if is_pass else C5.infer_action_rank(cname, cards, lvl)

            # Check every 4th step + all steps > 64 to keep test fast while verifying long histories
            if (step_i % 4 == 0) or (len(history_events) > 64):
                eng_hand = [S5.card_to_engine(c) for c in hands[p]]
                mv = Moves()
                if last_eng is None:
                    mv.parse_first_action(eng_hand, eng_hand.count(wild_lbl), lvl)
                else:
                    mv.parse_second_action(eng_hand, eng_hand.count(wild_lbl), lvl, last_eng, None, None)

                ca4 = C4.deduplicate_legal_actions(hands[p], lvl, mv)
                ca5 = C5.deduplicate_legal_actions(hands[p], lvl, mv)
                assert len(ca4) == len(ca5)
                assert [a.key for a in ca4] == [a.key for a in ca5], "Canonical action order drifted!"

                pub_rel = [rem[(p + off) % 4] for off in range(4)]
                played_rel = played_abs[[(p + off) % 4 for off in range(4)]]
                lp_rel = None if (is_fl or last_player_abs is None) else (last_player_abs - p) % 4
                ff_rel = -1 if first_finisher is None else (first_finisher - p) % 4

                s4, h4 = F4.encode_public_state(
                    p, lvl, hands[p], pub_rel, played_rel,
                    None if is_fl else last_kind,
                    None if is_fl else last_rank,
                    0 if is_fl else last_size,
                    None if is_fl else last_cards,
                    lp_rel, history_events, first_finisher_rel=ff_rel,
                )
                s5, h5 = F5.encode_public_state(
                    p, lvl, hands[p], pub_rel, played_rel,
                    None if is_fl else last_kind,
                    None if is_fl else last_rank,
                    0 if is_fl else last_size,
                    None if is_fl else last_cards,
                    lp_rel, history_events, first_finisher_rel=ff_rel,
                )
                a4 = F4.encode_actions_vectorized(hands[p], lvl, ca4, pub_rel, None if is_fl else last_kind)
                a5 = F5.encode_actions_vectorized(
                    hands[p], lvl, ca5, pub_rel, None if is_fl else last_kind, last_player_rel=lp_rel
                )
                bd4, bm4, bb4 = F4.encode_belief_targets(p, lvl, hands)
                bd5, bm5, bb5 = F5.encode_belief_targets(p, lvl, hands)

                assert s5.shape == (S5.STATE_DIM,)
                assert h5.shape == (S5.HISTORY_LEN, S5.HISTORY_DIM)
                assert a5.shape == (len(ca5), S5.ACTION_DIM)
                assert bb5.shape == (S5.BELIEF_BOMB_DIM,)

                max_state_diff = max(max_state_diff, float(np.max(np.abs(s5[: S4.STATE_DIM] - s4))))
                max_hist_diff = max(max_hist_diff, float(np.max(np.abs(h5[-S4.HISTORY_LEN :, : S4.HISTORY_DIM] - h4))))
                max_act_diff = max(max_act_diff, float(np.max(np.abs(a5[:, : S4.ACTION_DIM] - a4))))
                max_bdist_diff = max(max_bdist_diff, float(np.max(np.abs(bd5 - bd4))))
                max_bbomb_diff = max(max_bbomb_diff, float(np.max(np.abs(bb5[:6] - bb4))))
                assert np.array_equal(bm4, bm5)
                assert np.isfinite(s5).all() and np.isfinite(h5).all() and np.isfinite(a5).all()

                turns_checked += 1
                if len(history_events) > 64:
                    turns_gt64 += 1
                    assert s5[S5.STATE_COL_EVENTS_GT64] == 1.0
                    # Earlier events before the 64-step cutoff must be populated in v5!
                    assert h5[S5.HISTORY_LEN - min(len(history_events), S5.HISTORY_LEN), S5.HIST_COL_IS_VALID_EVENT] == 1.0

            # Advance game state
            if is_pass:
                history_events.append({
                    "player": p, "kind": "PASS", "rank": "PASS", "cards": [], "size": 0,
                    "is_free_lead": False, "wilds_used": 0, "remaining_after": rem[p],
                })
            else:
                for c in cards:
                    hands[p].remove(c)
                    played_abs[p, S5.CARD_TO_IDX[c]] += 1.0
                rem[p] = len(hands[p])
                if rem[p] == 0 and first_finisher is None:
                    first_finisher = p
                last_kind = cname
                last_rank = rank
                last_cards = cards
                last_size = len(cards)
                last_player_abs = p
                eng_r = "B" if rank == "BJ" else ("R" if rank == "RJ" else rank)
                last_eng = [S5.kind_to_engine(cname), eng_r, [S5.card_to_engine(c) for c in cards]]
                history_events.append({
                    "player": p, "kind": cname, "rank": rank, "cards": cards, "size": len(cards),
                    "is_free_lead": is_fl, "wilds_used": cards.count(wild_lbl), "remaining_after": rem[p],
                })

    assert turns_checked >= 200 and turns_gt64 >= 50, f"Too few checked turns: {turns_checked}, gt64={turns_gt64}"
    assert max_state_diff == 0.0, f"state prefix drift: {max_state_diff}"
    assert max_hist_diff == 0.0, f"hist prefix drift: {max_hist_diff}"
    assert max_act_diff == 0.0, f"action prefix drift: {max_act_diff}"
    assert max_bdist_diff == 0.0, f"belief dist drift: {max_bdist_diff}"
    assert max_bbomb_diff == 0.0, f"belief bomb prefix drift: {max_bbomb_diff}"
    print(f"[PASS] Zero-copy prefix parity: {turns_checked} turns ({turns_gt64} >64-step), max_diff = 0.0 across all 5 tensors!")


def test_network_invariants_and_gradient_isolation() -> None:
    """Verify 20.5M param count, B=1 vs B>1 parity, turn-0 NaN-proof, and detached belief grad isolation."""
    torch.manual_seed(42)
    full_net = DanKSv5Net(ModelConfig(), deploy_only=False)
    pc = full_net.parameter_counts()
    deploy_m = pc["deploy_total"] / 1e6
    print(f"[INFO] DanKS v5.0-M param breakdown: deploy={deploy_m:.2f}M, oracle={pc['oracle_critic']/1e6:.2f}M, total={pc['total']/1e6:.2f}M")
    assert 19.5 <= deploy_m <= 22.0, f"Unexpected v5.0-M deploy params: {deploy_m:.2f}M"

    # Use compact model for fast CPU forward/backward tests
    net = DanKSv5Net(ModelConfig.compact(), deploy_only=False).eval()
    rng = np.random.default_rng(7)

    # 1. Turn-0 all-zero history NaN-proof test + B=1 vs B=2 exact parity
    s_np = np.zeros((2, S5.STATE_DIM), dtype=np.float32)
    s_np[0, 490 + 3] = 1.0
    s_np[1, 490 + 9] = 1.0
    s_np[:, :54] = rng.choice([0.0, 0.5], size=(2, 54), p=[0.75, 0.25]).astype(np.float32)
    s_np[:, 108:162] = np.clip(1.0 - s_np[:, :54], 0.0, 1.0)
    s_np[:, 162:216] = s_np[:, 108:162]
    s_np[0, 461 + 2] = 1.0
    s_np[1, 461 + 0] = 1.0

    h_np = np.zeros((2, S5.HISTORY_LEN, S5.HISTORY_DIM), dtype=np.float32)
    # Row 0: turn-0 all zeros! Row 1: 80 valid events (>64)!
    h_np[1, S5.HISTORY_LEN - 80 :, :37] = rng.normal(0, 0.2, size=(80, 37)).astype(np.float32)
    h_np[1, S5.HISTORY_LEN - 80 :, S5.HIST_COL_IS_VALID_EVENT] = 1.0

    n0, n1 = 15, 25
    a_np = np.zeros((n0 + n1, S5.ACTION_DIM), dtype=np.float32)
    ks = rng.integers(0, 11, size=n0 + n1)
    rs = rng.integers(0, 15, size=n0 + n1)
    a_np[np.arange(n0 + n1), 54 + ks] = 1.0
    a_np[np.arange(n0 + n1), 65 + rs] = 1.0
    a_np[:, 85] = (ks == 0).astype(np.float32)
    a_np[:, 86] = np.isin(ks, [8, 9, 10]).astype(np.float32)

    s_t = torch.from_numpy(s_np)
    h_t = torch.from_numpy(h_np)
    a_t = torch.from_numpy(a_np)
    off_b = torch.tensor([0, n0, n0 + n1], dtype=torch.int64)

    with torch.no_grad():
        out_b = net.forward_public(s_t, h_t, a_t, off_b)
        out_0 = net.forward_public(s_t[0:1], h_t[0:1], a_t[:n0], torch.tensor([0, n0], dtype=torch.int64))
        out_1 = net.forward_public(s_t[1:2], h_t[1:2], a_t[n0:], torch.tensor([0, n1], dtype=torch.int64))

    assert torch.isfinite(out_b.flat_logits).all() and torch.isfinite(out_b.v_pub).all()
    d0 = float((out_b.flat_logits[:n0] - out_0.flat_logits).abs().max().item())
    d1 = float((out_b.flat_logits[n0:] - out_1.flat_logits).abs().max().item())
    assert d0 < 1e-5 and d1 < 1e-5, f"B=1 vs B=2 mismatch: d0={d0}, d1={d1}"

    # 2. Detached belief gradient isolation & active per-action belief channel gradient check
    net.train()
    net.zero_grad(set_to_none=True)
    out_tr = net.forward_public(s_t, h_t, a_t, off_b, return_belief=True)
    policy_loss = out_tr.flat_logits.square().mean()
    policy_loss.backward()

    for pname, p in net.belief_head.named_parameters():  # type: ignore[union-attr]
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, (
            f"Policy loss leaked gradient into belief_head.{pname}!"
        )
    # Per-action belief 16 channels (last 16 cols of ActionEncoder.in_proj.weight) MUST get non-zero grad!
    in_w_grad = net.action_encoder.in_proj.weight.grad
    assert in_w_grad is not None
    belief_ch_grad_norm = float(in_w_grad[:, -16:].norm().item())
    assert belief_ch_grad_norm > 0.0, "Per-action belief channels received ZERO gradient!"

    # Now verify belief loss updates belief_head cleanly
    net.zero_grad(set_to_none=True)
    out_tr2 = net.forward_public(s_t, h_t, a_t, off_b, return_belief=True)
    b_loss, _ = compute_belief_loss(
        out_tr2.belief_dist_logits,  # type: ignore[arg-type]
        out_tr2.belief_bomb_logits,  # type: ignore[arg-type]
        torch.full((2, 3, 16), 1.0 / 3.0),
        torch.ones((2, 16)),
        torch.zeros((2, 15)),
    )
    b_loss.backward()
    bh_grad = sum(float(p.grad.norm().item()) for p in net.belief_parameters() if p.grad is not None)
    assert bh_grad > 0.0 and torch.isfinite(torch.tensor(bh_grad))
    print(f"[PASS] Network invariants: B=1/B>1 diff={max(d0,d1):.2e}, belief_head grad isolated, per_action_belief grad_norm={belief_ch_grad_norm:.4f}!")


def test_full_v50_m_onnx_export_and_latency() -> None:
    """Export the FULL 20.5M DanKSv5Net to opset-18 ONNX and verify 100% parity & <20ms CPU latency."""
    torch.manual_seed(123)
    model = DanKSv5Net(ModelConfig(), deploy_only=True).eval()
    with tempfile.TemporaryDirectory() as td:
        info = export_danks_v5_onnx(
            model,
            Path(td) / "danks_v50_m_test.onnx",
            opset_version=18,
            verify_parity=True,
            bench_latency=True,
        )
    p = info["parity"]
    lat = info["cpu_latency_ms"]
    print(
        f"[PASS] Full 20.5M ONNX opset-18 ({info['file_size_bytes']/1e6:.1f}MB): "
        f"Top1={p['top1_match']}/{p['cases_tested']}, max_logit_diff={p['max_logit_diff']:.2e}, "
        f"max_vpub_diff={p['max_vpub_diff']:.2e} | CPU latency: {lat}"
    )
    assert p["top1_match"] == p["cases_tested"]
    assert p["max_logit_diff"] < 1e-4
    assert p["max_vpub_diff"] < 1e-4
    assert lat["N=120"]["median_ms"] < 20.0, f"N=120 CPU latency too slow: {lat}"


if __name__ == "__main__":
    test_zero_copy_prefix_parity_on_real_games()
    test_network_invariants_and_gradient_isolation()
    test_full_v50_m_onnx_export_and_latency()
    print("=== ALL GATE-0 DANKS V5.0 TESTS PASSED ===")
