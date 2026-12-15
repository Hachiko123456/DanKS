"""Export strictly anonymized, deck-verified Guance live room datasets for Stage 2 HCO.

Reads local Guance protocol captures strictly in read-only mode, verifies complete
4-seat 108-card double-deck integrity, strips all network/session identifiers, and
writes three disjoint splits:
  - ``room_train.jsonl``: chronological historical games for HCO training (human seats only)
  - ``room_val.jsonl``: chronological historical holdout for early stopping & Platt T* calibration
  - ``room_blind_test_47.jsonl``: locked unseen blind test set (cryptographically hashed;
    training scripts must refuse to read any file matching ``blind_test_sha256``).
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
from typing import Any


COMBO_TO_NAME = {
    1: "Single",
    2: "Pair",
    3: "Triple",
    4: "Straight",
    5: "TriplePlus",
    6: "StraightPair",
    7: "StraightTriple",
    8: "Bomb",
    9: "StraightFlush",
    10: "FourKings",
}

BLIND_CAPTURE_DIRS = frozenset({
    "20261205-094041",
    "20261205-104254",
    "20261205-120838",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _team_grade_from_ranks(ranks_by_seat: list[int] | tuple[int, ...], seat: int) -> int:
    partner = (int(seat) + 2) % 4
    r_me = int(ranks_by_seat[seat])
    r_pt = int(ranks_by_seat[partner])
    team_best, team_second = (r_me, r_pt) if r_me < r_pt else (r_pt, r_me)
    if team_best == 1:
        return {2: 3, 3: 2, 4: 1}.get(team_second, 1)
    opp1 = (int(seat) + 1) % 4
    opp2 = (int(seat) + 3) % 4
    opp_second = max(int(ranks_by_seat[opp1]), int(ranks_by_seat[opp2]))
    return {2: -3, 3: -2, 4: -1}.get(opp_second, -1)


def _wire_to_danks_card(wire_card: int, wire_cards_to_labels) -> str:
    lbl = wire_cards_to_labels([int(wire_card)])[0]
    return {"SB": "BJ", "HR": "RJ"}.get(lbl, lbl)


def _has_control_card(cards: list[str], level_label: str) -> bool:
    rc: Counter[str] = Counter()
    for c in cards:
        if c in ("BJ", "RJ"):
            return True
        rk = c[1] if len(c) == 2 else c
        if rk == level_label:
            return True
        rc[rk] += 1
        if rc[rk] >= 4:
            return True
    return False


def parse_settled_game(
    frames_path: Path,
    *,
    parse_aggregate,
    DealEvent,
    StartEvent,
    ActionEvent,
    SettlementEvent,
    OwnSeatCandidateEvent,
    wire_cards_to_labels,
    wire_rank_to_engine_label,
) -> dict[str, Any] | None:
    evs = []
    for line in frames_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if obj.get("direction") != "server":
            continue
        b64 = obj.get("payload_b64")
        if not b64:
            continue
        try:
            evs.extend(parse_aggregate(base64.b64decode(b64)))
        except Exception:
            continue

    deals = [e for e in evs if isinstance(e, DealEvent)]
    settles = [e for e in evs if isinstance(e, SettlementEvent)]
    if not deals or not settles:
        return None
    deal = deals[-1]
    settle = settles[-1]
    ranks = [int(x) for x in settle.ranks_by_seat]
    if sorted(ranks) != [1, 2, 3, 4] or len(settle.remaining_hands) != 4:
        return None

    dedup_actions = []
    for a in evs:
        if not isinstance(a, ActionEvent):
            continue
        key = (int(a.player), str(a.kind), tuple(int(c) for c in a.cards), a.remaining_after, a.next_player)
        if not dedup_actions or dedup_actions[-1][0] != key:
            dedup_actions.append((key, a))
    raw_actions = [a for _, a in dedup_actions]
    if len(raw_actions) < 8:
        return None

    played_by_seat: dict[int, list[int]] = defaultdict(list)
    for a in raw_actions:
        if a.kind == "play":
            played_by_seat[int(a.player)].extend(int(c) for c in a.cards)

    init_wire_by_seat: list[list[int]] = []
    all_108_wire: list[int] = []
    for s in range(4):
        combined = list(dict.fromkeys(played_by_seat[s] + [int(c) for c in settle.remaining_hands[s]]))
        if len(combined) != 27:
            return None
        init_wire_by_seat.append(combined)
        all_108_wire.extend(combined)

    if len(set(all_108_wire)) != 108:
        return None

    # Identify observer seat (my_seat) by exact unique wire-card overlap with DealEvent.hand
    deal_set = set(int(c) for c in deal.hand)
    overlaps = [len(deal_set.intersection(init_wire_by_seat[s])) for s in range(4)]
    best_seat = int(max(range(4), key=lambda s: overlaps[s]))
    if overlaps[best_seat] < 24:
        # Fallback to OwnSeatCandidateEvent if deal hand was absent
        cands = [int(e.candidate_seat) for e in evs if isinstance(e, OwnSeatCandidateEvent) and e.candidate_seat_present]
        if cands and 0 <= cands[0] < 4:
            best_seat = cands[0]
        else:
            return None
    my_seat = best_seat

    level_int = int(deal.level)
    level_label = str(wire_rank_to_engine_label(level_int))
    starts = [e for e in evs if isinstance(e, StartEvent) and e.first_seat_present]
    first_seat = int(raw_actions[0].player) if raw_actions else (int(starts[-1].first_seat) if starts else 0)

    all_init_hands = [
        [_wire_to_danks_card(c, wire_cards_to_labels) for c in init_wire_by_seat[s]]
        for s in range(4)
    ]
    # Verify 108-card standard double-deck multiset
    card_counts = Counter(c for h in all_init_hands for c in h)
    if sum(card_counts.values()) != 108 or any(v != 2 for v in card_counts.values()):
        return None

    # Replay action stream to populate clean trick/remaining/lead metadata & detect dead-weight
    rem_hands = [list(h) for h in all_init_hands]
    rem_counts = [27, 27, 27, 27]
    trick_idx = 0
    lead_seat: int | None = None
    lead_combo: str | None = None
    passes_since_play = 0
    active_players = 4
    dead_weight_seats: set[int] = set()
    serialized_actions: list[dict[str, Any]] = []

    for idx, a in enumerate(raw_actions, 1):
        p = int(a.player)
        is_free_lead = lead_seat is None
        rem_before = list(rem_counts)
        lead_seat_before = lead_seat
        lead_combo_before = lead_combo

        if a.kind == "pass":
            serialized_actions.append({
                "index": idx,
                "trick": trick_idx,
                "player": p,
                "kind": "pass",
                "combo_type": None,
                "combo_name": "PASS",
                "cards": [],
                "free_lead_before": is_free_lead,
                "remaining_before": rem_before,
                "lead_seat_before": lead_seat_before,
                "lead_combo_before": lead_combo_before,
            })
            passes_since_play += 1
            if lead_seat is not None:
                needed_passes = max(1, active_players - (1 if rem_counts[lead_seat] > 0 else 0))
                if rem_counts[lead_seat] == 0:
                    needed_passes = active_players
                if passes_since_play >= needed_passes:
                    trick_idx += 1
                    lead_seat = None
                    lead_combo = None
                    passes_since_play = 0
        else:
            c_Labels = [_wire_to_danks_card(c, wire_cards_to_labels) for c in a.cards]
            ctype = int(a.combo_type) if a.combo_type is not None else 1
            cname = COMBO_TO_NAME.get(ctype, "Single")
            # Remove played cards from seat hand
            hc = Counter(rem_hands[p])
            for c in c_Labels:
                if hc[c] <= 0:
                    return None
                hc[c] -= 1
            rem_hands[p] = [c for c, cnt in hc.items() for _ in range(cnt)]
            was_alive = rem_counts[p] > 0
            rem_counts[p] = len(rem_hands[p])
            if was_alive and rem_counts[p] == 0:
                active_players -= 1
            if 5 <= rem_counts[p] <= 12 and not _has_control_card(rem_hands[p], level_label):
                dead_weight_seats.add(p)

            serialized_actions.append({
                "index": idx,
                "trick": trick_idx,
                "player": p,
                "kind": "play",
                "combo_type": ctype,
                "combo_name": cname,
                "cards": c_Labels,
                "free_lead_before": is_free_lead,
                "remaining_before": rem_before,
                "lead_seat_before": lead_seat_before,
                "lead_combo_before": lead_combo_before,
            })
            lead_seat = p
            lead_combo = cname
            passes_since_play = 0

        # Also trust protocol reset_flag if trick closed via Jiefeng
        if a.reset_flag:
            trick_idx += 1
            lead_seat = None
            lead_combo = None
            passes_since_play = 0

    human_seats = [s for s in range(4) if s != my_seat]
    seat_grades = [_team_grade_from_ranks(ranks, s) for s in range(4)]
    winner_human_seats = [s for s in human_seats if seat_grades[s] > 0]
    clean_winner_human_seats = [
        s for s in winner_human_seats
        if (ranks[s] in (1, 2) or seat_grades[s] >= 2) and (s not in dead_weight_seats)
    ]
    if not clean_winner_human_seats:
        clean_winner_human_seats = list(winner_human_seats)

    return {
        "my_seat": my_seat,
        "first_seat": first_seat,
        "level": level_int,
        "level_label": level_label,
        "settlement_ranks": ranks,
        "seat_grades": seat_grades,
        "human_seats": human_seats,
        "winner_human_seats": winner_human_seats,
        "clean_winner_human_seats": clean_winner_human_seats,
        "all_init_hands": all_init_hands,
        "all_actions": serialized_actions,
    }


def export_guance_room_datasets(
    *,
    guance_root: Path,
    out_dir: Path,
    val_games: int = 44,
) -> dict[str, Any]:
    guance_src = guance_root / "src"
    if str(guance_src) not in sys.path:
        sys.path.insert(0, str(guance_src))

    from guance.domain.events import (
        ActionEvent,
        DealEvent,
        OwnSeatCandidateEvent,
        SettlementEvent,
        StartEvent,
    )
    from guance.infrastructure.model.danks_v3.adapter import (
        wire_cards_to_labels,
        wire_rank_to_engine_label,
    )
    from guance.infrastructure.protocol.live import parse_aggregate

    captures_dir = guance_root / "local_data" / "debug" / "captures"
    historical_records: list[dict[str, Any]] = []
    blind_records: list[dict[str, Any]] = []

    for cap_dir in sorted(captures_dir.iterdir()):
        if not cap_dir.is_dir():
            continue
        games_dir = cap_dir / "games"
        if not games_dir.is_dir():
            continue
        is_blind = cap_dir.name in BLIND_CAPTURE_DIRS or cap_dir.name >= "20261205-094041"
        for gdir in sorted(games_dir.iterdir()):
            frames_path = gdir / "frames.jsonl"
            if not frames_path.is_file():
                continue
            rec = parse_settled_game(
                frames_path,
                parse_aggregate=parse_aggregate,
                DealEvent=DealEvent,
                StartEvent=StartEvent,
                ActionEvent=ActionEvent,
                SettlementEvent=SettlementEvent,
                OwnSeatCandidateEvent=OwnSeatCandidateEvent,
                wire_cards_to_labels=wire_cards_to_labels,
                wire_rank_to_engine_label=wire_rank_to_engine_label,
            )
            if rec is None:
                continue
            if is_blind:
                blind_records.append(rec)
            else:
                historical_records.append(rec)

    if len(historical_records) <= val_games:
        raise RuntimeError(f"insufficient historical games ({len(historical_records)}) for val_games={val_games}")

    train_records = historical_records[:-val_games] if val_games > 0 else historical_records
    val_records = historical_records[-val_games:] if val_games > 0 else []

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "room_train.jsonl"
    val_path = out_dir / "room_val.jsonl"
    blind_path = out_dir / "room_blind_test_47.jsonl"

    def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")

    _write_jsonl(train_path, train_records)
    _write_jsonl(val_path, val_records)
    _write_jsonl(blind_path, blind_records)

    def _stats(rows: list[dict[str, Any]]) -> dict[str, int]:
        human_turns = sum(
            1 for r in rows for a in r["all_actions"] if int(a["player"]) != int(r["my_seat"])
        )
        clean_win_seats = sum(len(r["clean_winner_human_seats"]) for r in rows)
        return {
            "games": len(rows),
            "human_seat_games": len(rows) * 3,
            "clean_winner_seat_games": clean_win_seats,
            "total_human_actions": human_turns,
        }

    manifest = {
        "schema": "danks_stage2_hco_room_datasets_v1",
        "strict_anonymized": True,
        "bot_seat_excluded_from_human_seats": True,
        "splits": {
            "train": {
                "file": train_path.name,
                "sha256": sha256_file(train_path),
                **_stats(train_records),
            },
            "val": {
                "file": val_path.name,
                "sha256": sha256_file(val_path),
                **_stats(val_records),
            },
            "blind_test_locked": {
                "file": blind_path.name,
                "sha256": sha256_file(blind_path),
                "locked_for_evaluation_only": True,
                **_stats(blind_records),
            },
        },
    }
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Export anonymized Guance room datasets for Stage 2 HCO.")
    ap.add_argument("--guance-root", type=Path, default=Path("D:/project/guance"))
    ap.add_argument("--out-dir", type=Path, default=Path("d:/project/DanKS/runs/colab_stage2_hco/data"))
    ap.add_argument("--val-games", type=int, default=44)
    args = ap.parse_args()
    manifest = export_guance_room_datasets(
        guance_root=args.guance_root,
        out_dir=args.out_dir,
        val_games=args.val_games,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
