"""Fast pure-Python Texas Hold'em hand evaluator (5..7 cards).

Hand value is an ``int``: ``category << 20 | kicker nibbles`` - a larger value
is a stronger hand, equal values are a tie.
"""
from __future__ import annotations

from enum import IntEnum
from itertools import combinations
from typing import Iterable, Sequence

from ..core.cards import RANKS, card_str


class HandCategory(IntEnum):
    HIGH_CARD = 0
    ONE_PAIR = 1
    TWO_PAIR = 2
    THREE_OF_A_KIND = 3
    STRAIGHT = 4
    FLUSH = 5
    FULL_HOUSE = 6
    FOUR_OF_A_KIND = 7
    STRAIGHT_FLUSH = 8
    ROYAL_FLUSH = 9


CATEGORY_NAMES_EN = {
    HandCategory.HIGH_CARD: "High Card",
    HandCategory.ONE_PAIR: "One Pair",
    HandCategory.TWO_PAIR: "Two Pair",
    HandCategory.THREE_OF_A_KIND: "Three of a Kind",
    HandCategory.STRAIGHT: "Straight",
    HandCategory.FLUSH: "Flush",
    HandCategory.FULL_HOUSE: "Full House",
    HandCategory.FOUR_OF_A_KIND: "Four of a Kind",
    HandCategory.STRAIGHT_FLUSH: "Straight Flush",
    HandCategory.ROYAL_FLUSH: "Royal Flush",
}
CATEGORY_NAMES_RU = {
    HandCategory.HIGH_CARD: "Старшая карта",
    HandCategory.ONE_PAIR: "Пара",
    HandCategory.TWO_PAIR: "Две пары",
    HandCategory.THREE_OF_A_KIND: "Сет/трипс",
    HandCategory.STRAIGHT: "Стрит",
    HandCategory.FLUSH: "Флеш",
    HandCategory.FULL_HOUSE: "Фулл-хаус",
    HandCategory.FOUR_OF_A_KIND: "Каре",
    HandCategory.STRAIGHT_FLUSH: "Стрит-флеш",
    HandCategory.ROYAL_FLUSH: "Роял-флеш",
}

# --- precomputed tables --------------------------------------------------------
_STRAIGHT_HIGH = [-1] * 8192  # rank bitmask -> high rank of best straight
for _m in range(8192):
    for _hi in range(12, 3, -1):
        _need = 0b11111 << (_hi - 4)
        if _m & _need == _need:
            _STRAIGHT_HIGH[_m] = _hi
            break
    else:
        if _m & 0b1000000001111 == 0b1000000001111:  # A-2-3-4-5
            _STRAIGHT_HIGH[_m] = 3

_POPCOUNT = [bin(i).count("1") for i in range(8192)]


def _top_bits(mask: int, n: int) -> list[int]:
    out = []
    r = 12
    while r >= 0 and len(out) < n:
        if mask >> r & 1:
            out.append(r)
        r -= 1
    return out


def _pack(cat: int, ranks: Sequence[int]) -> int:
    v = cat
    for i in range(5):
        v = (v << 4) | (ranks[i] if i < len(ranks) else 0)
    return v


def evaluate(cards: Sequence[int]) -> int:
    """Evaluate the best 5-card hand out of 5..7 cards."""
    suit_masks = [0, 0, 0, 0]
    counts = [0] * 13
    for c in cards:
        r = c >> 2
        counts[r] += 1
        suit_masks[c & 3] |= 1 << r

    for sm in suit_masks:
        if _POPCOUNT[sm] >= 5:
            sh = _STRAIGHT_HIGH[sm]
            if sh >= 0:
                cat = HandCategory.ROYAL_FLUSH if sh == 12 else HandCategory.STRAIGHT_FLUSH
                return _pack(cat, (sh,))
            flush = _pack(HandCategory.FLUSH, _top_bits(sm, 5))
            break
    else:
        flush = None

    quads = trips = -1
    pairs: list[int] = []
    rank_mask = 0
    trips2 = -1
    for r in range(12, -1, -1):
        n = counts[r]
        if n:
            rank_mask |= 1 << r
            if n == 4:
                quads = r
            elif n == 3:
                if trips < 0:
                    trips = r
                elif trips2 < 0:
                    trips2 = r
            elif n == 2:
                pairs.append(r)

    if quads >= 0:
        kick = _top_bits(rank_mask & ~(1 << quads), 1)
        return _pack(HandCategory.FOUR_OF_A_KIND, [quads] + kick)
    if trips >= 0:
        pair_for_fh = max(trips2, pairs[0] if pairs else -1)
        if pair_for_fh >= 0:
            return _pack(HandCategory.FULL_HOUSE, (trips, pair_for_fh))
    if flush is not None:
        return flush
    sh = _STRAIGHT_HIGH[rank_mask]
    if sh >= 0:
        return _pack(HandCategory.STRAIGHT, (sh,))
    if trips >= 0:
        return _pack(HandCategory.THREE_OF_A_KIND, [trips] + _top_bits(rank_mask & ~(1 << trips), 2))
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        return _pack(HandCategory.TWO_PAIR, [p1, p2] + _top_bits(rank_mask & ~(1 << p1) & ~(1 << p2), 1))
    if pairs:
        p = pairs[0]
        return _pack(HandCategory.ONE_PAIR, [p] + _top_bits(rank_mask & ~(1 << p), 3))
    return _pack(HandCategory.HIGH_CARD, _top_bits(rank_mask, 5))


def category_of(value: int) -> HandCategory:
    return HandCategory(value >> 20)


def describe(value: int, lang: str = "ru") -> str:
    cat = category_of(value)
    names = CATEGORY_NAMES_RU if lang == "ru" else CATEGORY_NAMES_EN
    r = [(value >> s) & 0xF for s in (16, 12, 8, 4, 0)]
    R = RANKS
    if cat in (HandCategory.STRAIGHT, HandCategory.STRAIGHT_FLUSH):
        return f"{names[cat]} до {R[r[0]]}" if lang == "ru" else f"{names[cat]}, {R[r[0]]} high"
    if cat == HandCategory.ROYAL_FLUSH:
        return names[cat]
    if cat == HandCategory.FULL_HOUSE:
        return f"{names[cat]} {R[r[0]]}{R[r[0]]}{R[r[0]]}+{R[r[1]]}{R[r[1]]}"
    if cat in (HandCategory.ONE_PAIR, HandCategory.THREE_OF_A_KIND, HandCategory.FOUR_OF_A_KIND):
        return f"{names[cat]}: {R[r[0]]}"
    if cat == HandCategory.TWO_PAIR:
        return f"{names[cat]}: {R[r[0]]} и {R[r[1]]}" if lang == "ru" else f"{names[cat]}: {R[r[0]]}s and {R[r[1]]}s"
    return f"{names[cat]}: {R[r[0]]}"


def best_five(cards: Sequence[int]) -> tuple[int, tuple[int, ...]]:
    """Return (value, best 5 cards) - slower, used for explanations only."""
    best = (-1, ())
    for combo in combinations(cards, 5):
        v = evaluate(combo)
        if v > best[0]:
            best = (v, combo)
    return best


def compare(a: Iterable[int], b: Iterable[int]) -> int:
    va, vb = evaluate(list(a)), evaluate(list(b))
    return (va > vb) - (va < vb)


def best_five_str(cards: Sequence[int]) -> str:
    return " ".join(card_str(c) for c in best_five(cards)[1])
