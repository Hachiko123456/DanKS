"""Guance 公开回放的自由领出最少手数。仅考虑本人余牌，每手均无人反压。"""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations


_RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
_SMALL, _BIG, _WILD = 14, 15, 16
_CARDS = {suit + rank: i for i, rank in enumerate(_RANKS, 1) for suit in "SHCD"}
_CARDS.update(JOKER_SMALL=_SMALL, JOKER_BIG=_BIG)

# A 可在首尾，不能跨 K-A-2。顺子与同花顺在本目标下均为一手。
_ORDER = (*range(1, 14), 1)
_WINDOWS = {
    width: tuple(frozenset(_ORDER[i:i + width]) for i in range(len(_ORDER) - width + 1))
    for width in (2, 3, 5)
}


@lru_cache(maxsize=65536)
def _one_play(cards: tuple[int, ...]) -> bool:
    """判断非空点数多重集能否一次领出，配牌只能代普通牌。"""
    n = len(cards)
    counts = Counter(cards)
    counts.pop(_WILD, None)
    small = counts.pop(_SMALL, 0)
    big = counts.pop(_BIG, 0)
    if small or big:
        if small == big == 2:
            return n == 4
        if small and big:
            return False
        # 单王、同色王对，或三张带一个天然王对。
        return n == small + big or (n == 5 and small + big == 2 and len(counts) == 1)

    if len(counts) <= 1:
        return True  # 单、对、三、四至十张炸弹，含纯配牌对子
    peak = max(counts.values())
    if n == 5:
        if len(counts) == 2 and peak <= 3:
            return True  # 三带二，配牌补齐较大组至三张、另一组至两张
        return peak == 1 and any(counts.keys() <= seq for seq in _WINDOWS[5])
    if n == 6:
        # 总张数固定，各点数未超额时，所有缺口恰好由配牌补齐。
        return any(
            peak <= copies and any(counts.keys() <= seq for seq in _WINDOWS[width])
            for width, copies in ((2, 3), (3, 2))
        )
    return False


@lru_cache(maxsize=32768)
def _best(hand: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    if not hand:
        return ()
    if _one_play(hand):
        return (hand,)

    # 每个拆分恰有一手包含首张，领出顺序无约束，故固定首张不会漏解。
    # 同点数可互换。七张以上只能是同点炸弹。
    best = tuple((rank,) for rank in hand)
    largest = max(6, hand.count(hand[0]) + hand.count(_WILD))
    seen = set()
    for size in range(min(len(hand) - 1, largest), 0, -1):
        for tail in combinations(hand[1:], size - 1):
            play = (hand[0],) + tail
            if play in seen:
                continue
            seen.add(play)
            if not _one_play(play):
                continue
            rest = list(hand)
            for rank in play:
                rest.remove(rank)
            candidate = (play,) + _best(tuple(rest))
            if len(candidate) < len(best):
                best = candidate
                if len(best) == 2:  # 已排除一手出完
                    return best
    return best


def solve(labels: list[str], level: int) -> list[list[str]]:
    """拆分 0 至 10 张 Guance 原标签，level 为 1(A) 至 13(K)。非法输入抛 ValueError。"""
    if type(level) is not int or not 1 <= level <= 13:
        raise ValueError("level must be an integer in 1..13")
    if not isinstance(labels, (list, tuple)) or len(labels) > 10:
        raise ValueError("expected a sequence of at most 10 Guance labels")
    wild = "H" + _RANKS[level - 1]
    by_rank = defaultdict(list)
    ranks = []
    for label in labels:
        if not isinstance(label, str) or label not in _CARDS:
            raise ValueError(f"invalid Guance label {label!r}")
        rank = _WILD if label == wild else _CARDS[label]
        if by_rank[rank].count(label) >= 2:
            raise ValueError(f"more than two copies of {label}")
        by_rank[rank].append(label)
        ranks.append(rank)
    for bucket in by_rank.values():
        bucket.sort(reverse=True)
    return [[by_rank[r].pop() for r in play] for play in _best(tuple(sorted(ranks)))]


if __name__ == "__main__":
    cases = [
        ("", 2, 0),
        ("H2", 2, 1),
        ("HA HA", 1, 1),
        ("H10 D3", 10, 1),
        ("H10 D3", 3, 2),
        ("S3 D3 H2", 2, 1),
        ("SA D2 C3 S4 H5", 9, 1),
        ("S10 SJ SQ SK SA", 7, 1),
        ("S10 SJ H2 H2 SA", 2, 1),
        ("DQ SK CA D2 C3", 8, 5),
        ("SK DK HK SA DA HA", 7, 1),
        ("SA DA CA S2 H9 H9", 9, 1),
        ("S3 D3 S5 D5 HA HA", 1, 1),
        ("S3 D3 S5 D5 H7 C7", 2, 3),
        ("S3 D3 C3 S5 D5", 2, 1),
        ("S3 D3 H2 S5 H2", 2, 1),
        ("S3 D3 C3 H3 S5", 2, 2),
        ("S3 D3 C3 H2", 2, 1),
        ("S3 S3 D3 D3 C3 C3 H3 H3 H2 H2", 2, 1),
        ("JOKER_SMALL JOKER_BIG", 2, 2),
        ("JOKER_SMALL H2", 2, 2),
        ("JOKER_BIG JOKER_BIG", 2, 1),
        ("S3 H2 H2 JOKER_SMALL JOKER_SMALL", 2, 1),
        ("S3 D3 C3 JOKER_SMALL JOKER_BIG", 2, 3),
        ("JOKER_SMALL JOKER_SMALL JOKER_BIG JOKER_BIG", 2, 1),
        # 留下两组顺子，避免贪心先出三连对。
        ("S3 D3 S4 D4 S5 D5 S6 D6 S7 D7", 2, 2),
    ]
    for raw, level, expected in cases:
        hand = raw.split()
        result = solve(hand, level)
        assert len(result) == expected, (raw, result)
        assert Counter(c for play in result for c in play) == Counter(hand)
        assert all(play and len(solve(play, level)) == 1 for play in result)
        assert solve(hand[::-1], level) == result
    invalid = [
        (["SB"], 2), (["HT"], 10), (["SA"] * 3, 1), (["JOKER_BIG"] * 3, 1),
        (["S" + r for r in _RANKS[:11]], 2), ([], 0), ([], 14), ([], True),
    ]
    for hand, level in invalid:
        try:
            solve(hand, level)
        except ValueError:
            continue
        raise AssertionError((hand, level))
    print(f"OK: {len(cases)} splits, {len(invalid)} invalid inputs")
