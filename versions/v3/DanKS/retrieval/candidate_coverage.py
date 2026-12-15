from __future__ import annotations

from collections.abc import Sequence

from .models import ActionCandidate, ScoredAction
from .rules import is_bomb_kind, normalize_kind


def tactical_coverage_indices(
    actions: Sequence[ActionCandidate],
    preference_order: Sequence[int],
    *,
    top_k: int,
) -> list[int]:
    """Reserve response categories without changing any candidate score.

    Coverage is active only when PASS is legal, which identifies a response
    decision.  The best PASS, normal response, and bomb response in the supplied
    preference order are retained when capacity permits.  Lead decisions keep
    their preference prefix unchanged.
    """

    preference = [int(index) for index in preference_order]
    if len(set(preference)) != len(preference):
        raise ValueError("preference_order must not contain duplicates")
    if any(index < 0 or index >= len(actions) for index in preference):
        raise IndexError("preference_order index outside actions")
    target = min(max(0, int(top_k)), len(preference))
    if target <= 0:
        return []

    def kind(index: int) -> str:
        return normalize_kind(actions[index].kind)

    if not any(kind(index) == "PASS" for index in preference):
        return preference[:target]

    categories = (
        lambda value: value == "PASS",
        lambda value: value != "PASS" and not is_bomb_kind(value),
        is_bomb_kind,
    )
    required: list[int] = []
    for matches in categories:
        anchor = next(
            (index for index in preference if matches(kind(index))),
            None,
        )
        if anchor is not None and len(required) < target:
            required.append(anchor)

    selected = set(required)
    for index in preference:
        if len(selected) >= target:
            break
        selected.add(index)
    return [index for index in preference if index in selected]


def tactical_topk(rows: Sequence[ScoredAction], top_k: int) -> list[ScoredAction]:
    """Return the score-ordered TopK with response-category and clean-play coverage."""

    preference = sorted(
        range(len(rows)),
        key=lambda index: rows[index].score,
        reverse=True,
    )
    selected = tactical_coverage_indices(
        [row.action for row in rows], preference, top_k=top_k,
    )
    if len(rows) > top_k >= 4 and selected:
        selected_set = set(selected)
        clean_nonbomb = next(
            (
                index
                for index in preference
                if normalize_kind(rows[index].action.kind) != "PASS"
                and not is_bomb_kind(rows[index].action.kind)
                and float(rows[index].details.get("break_group_penalty", 0.0)) < 16.0
            ),
            None,
        )
        if clean_nonbomb is not None and clean_nonbomb not in selected_set:
            # Protect the first anchor of PASS, non-bomb, and bomb, then replace the
            # lowest-scoring non-anchor slot with the best non-bomb-breaking play.
            anchors: set[int] = set()
            for pred in (
                lambda k: k == "PASS",
                lambda k: k != "PASS" and not is_bomb_kind(k),
                is_bomb_kind,
            ):
                anchor = next(
                    (idx for idx in selected if pred(normalize_kind(rows[idx].action.kind))),
                    None,
                )
                if anchor is not None:
                    anchors.add(anchor)
            for pos in range(len(selected) - 1, -1, -1):
                if selected[pos] not in anchors:
                    selected[pos] = clean_nonbomb
                    selected.sort(key=lambda idx: rows[idx].score, reverse=True)
                    break
    return [rows[index] for index in selected]
