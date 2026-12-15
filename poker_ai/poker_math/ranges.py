"""Hand ranges: parsing standard notation, weighting, percentiles, blockers."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import combinations
from typing import Iterable

from ..core.cards import RANKS, card_str, make_card, parse_cards, rank_of, suit_of

Combo = tuple[int, int]  # (high card, low card) with high > low as ints


def norm_combo(a: int, b: int) -> Combo:
    return (a, b) if a > b else (b, a)


ALL_COMBOS: tuple[Combo, ...] = tuple(norm_combo(a, b) for a, b in combinations(range(52), 2))


def hand_class(combo: Combo) -> str:
    """``(Ah, Kh) -> 'AKs'``, ``(Ah, Ad) -> 'AA'``."""
    a, b = combo
    ra, rb = rank_of(a), rank_of(b)
    if ra < rb:
        ra, rb = rb, ra
    if ra == rb:
        return RANKS[ra] * 2
    return RANKS[ra] + RANKS[rb] + ("s" if suit_of(a) == suit_of(b) else "o")


def class_combos(cls: str) -> list[Combo]:
    r1, r2 = RANKS.index(cls[0]), RANKS.index(cls[1])
    out: list[Combo] = []
    if r1 == r2:
        for s1, s2 in combinations(range(4), 2):
            out.append(norm_combo(make_card(r1, s1), make_card(r2, s2)))
    elif cls.endswith("s"):
        for s in range(4):
            out.append(norm_combo(make_card(r1, s), make_card(r2, s)))
    elif cls.endswith("o"):
        for s1 in range(4):
            for s2 in range(4):
                if s1 != s2:
                    out.append(norm_combo(make_card(r1, s1), make_card(r2, s2)))
    else:  # "AK" = suited + offsuit
        return class_combos(cls + "s") + class_combos(cls + "o")
    return out


def chen_score(cls: str) -> float:
    """Bill Chen's preflop formula - used to order the 169 hand classes."""
    vals = {"A": 10, "K": 8, "Q": 7, "J": 6, "T": 5}
    r1, r2 = cls[0], cls[1]
    hi = vals.get(r1, int(r1) / 2 if r1.isdigit() else 0)
    if r1 == r2:
        return max(5.0, hi * 2) + (0.5 if r1 == "5" else 0)
    score = float(hi)
    if cls.endswith("s"):
        score += 2
    gap = RANKS.index(r1) - RANKS.index(r2) - 1
    score -= {0: 0, 1: 1, 2: 2, 3: 4}.get(gap, 5)
    if gap <= 1 and RANKS.index(r1) < RANKS.index("Q"):
        score += 1
    return score


@lru_cache(maxsize=1)
def ordered_classes() -> tuple[str, ...]:
    """169 hand classes ordered from strongest to weakest (Chen + tie-breaks)."""
    classes = []
    for i in range(12, -1, -1):
        for j in range(i, -1, -1):
            if i == j:
                classes.append(RANKS[i] * 2)
            else:
                classes.append(RANKS[i] + RANKS[j] + "s")
                classes.append(RANKS[i] + RANKS[j] + "o")
    return tuple(sorted(classes, key=lambda c: (-chen_score(c), -RANKS.index(c[0]), -RANKS.index(c[1]))))


def top_percent_classes(pct: float) -> list[str]:
    """Classes making up the strongest ``pct`` percent of the 1326 combos."""
    target = 1326 * pct / 100.0
    out, total = [], 0
    for c in ordered_classes():
        if total >= target - 1e-9:
            break
        out.append(c)
        total += 6 if len(c) == 2 else (4 if c.endswith("s") else 12)
    return out


class RangeParseError(ValueError):
    pass


_TOKEN_PCT = re.compile(r"^(?:top\s*)?(\d+(?:\.\d+)?)\s*%$", re.I)


def _expand_token(tok: str) -> list[str] | list[Combo]:
    tok = tok.strip()
    if not tok:
        return []
    low = tok.lower()
    if low in ("any", "random", "100%", "все", "любая"):
        return list(ALL_COMBOS)
    m = _TOKEN_PCT.match(tok)
    if m:
        return top_percent_classes(float(m.group(1)))
    # explicit combo: AhKd
    if re.fullmatch(r"[2-9TJQKA][cdhs][2-9TJQKA][cdhs]", tok, re.I):
        a, b = parse_cards(tok)
        return [norm_combo(a, b)]
    t = tok.upper().replace("S", "s").replace("O", "o")
    # dash range: KTs-K7s, 99-55
    if "-" in t:
        a, b = t.split("-", 1)
        if len(a) != len(b) or a[0] != b[0] and len(a) == 3:
            raise RangeParseError(f"Bad range token: {tok}")
        if len(a) == 2 and a[0] == a[1]:  # pairs 99-55
            hi, lo = sorted((RANKS.index(a[0]), RANKS.index(b[0])), reverse=True)
            return [RANKS[r] * 2 for r in range(lo, hi + 1)]
        suf = a[2:] if len(a) == 3 else ""
        hi, lo = sorted((RANKS.index(a[1]), RANKS.index(b[1])), reverse=True)
        return [a[0] + RANKS[r] + suf for r in range(lo, hi + 1)]
    plus = t.endswith("+")
    t = t.rstrip("+")
    if not re.fullmatch(r"[2-9TJQKA]{2}[so]?", t):
        raise RangeParseError(f"Bad range token: {tok}")
    r1, r2 = RANKS.index(t[0]), RANKS.index(t[1])
    suf = t[2:]
    if r1 == r2:
        if suf:
            raise RangeParseError(f"Pairs cannot be suited/offsuit: {tok}")
        return [RANKS[r] * 2 for r in range(r1, 13)] if plus else [t]
    if r1 < r2:
        r1, r2 = r2, r1
    if plus:
        return [RANKS[r1] + RANKS[r] + suf for r in range(r2, r1)]
    return [RANKS[r1] + RANKS[r2] + suf]


@dataclass
class Range:
    """Weighted set of hole-card combos. Weight in ``[0, 1]``."""

    weights: dict[Combo, float] = field(default_factory=dict)
    label: str = ""

    # ---- construction ----
    @classmethod
    def parse(cls, text: str, label: str | None = None) -> "Range":
        weights: dict[Combo, float] = {}
        for raw in re.split(r"[,\s]+(?![^()]*\))", text.strip()):
            if not raw:
                continue
            w = 1.0
            if ":" in raw:
                raw, ws = raw.split(":", 1)
                w = float(ws)
            for item in _expand_token(raw):
                combos = [item] if isinstance(item, tuple) else class_combos(item)
                for c in combos:
                    weights[c] = max(weights.get(c, 0.0), w)
        return cls(weights, label or text)

    @classmethod
    def from_hand(cls, cards: Iterable[int]) -> "Range":
        a, b = list(cards)
        return cls({norm_combo(a, b): 1.0}, card_str(a) + card_str(b))

    @classmethod
    def random(cls) -> "Range":
        return cls({c: 1.0 for c in ALL_COMBOS}, "random")

    @classmethod
    def top(cls, pct: float) -> "Range":
        return cls.parse(",".join(top_percent_classes(pct)), f"top {pct:g}%")

    # ---- queries ----
    def __len__(self) -> int:
        return sum(1 for w in self.weights.values() if w > 0)

    def total_weight(self) -> float:
        return sum(self.weights.values())

    def without(self, dead: Iterable[int]) -> "Range":
        d = set(dead)
        return Range({c: w for c, w in self.weights.items() if w > 0 and c[0] not in d and c[1] not in d}, self.label)

    def items(self) -> list[tuple[Combo, float]]:
        return [(c, w) for c, w in self.weights.items() if w > 0]

    def percent_of_hands(self) -> float:
        return 100.0 * self.total_weight() / 1326.0

    def classes(self) -> dict[str, float]:
        """Hand class -> share of its combos present (weighted)."""
        agg: dict[str, float] = {}
        for c, w in self.items():
            agg[hand_class(c)] = agg.get(hand_class(c), 0.0) + w
        return {k: v / len(class_combos(k)) for k, v in agg.items()}

    def to_notation(self) -> str:
        cls = self.classes()
        order = ordered_classes()
        return ", ".join(k if v > 0.999 else f"{k}:{v:.2f}" for k, v in sorted(cls.items(), key=lambda kv: order.index(kv[0])))

    def scaled(self, factor: dict[Combo, float]) -> "Range":
        return Range({c: w * factor.get(c, 1.0) for c, w in self.items()}, self.label)

    def entropy_bits(self) -> float:
        tw = self.total_weight()
        if tw <= 0:
            return 0.0
        return -sum((w / tw) * math.log2(w / tw) for _, w in self.items())


# Rough 6-max opening ranges (percent of hands). Assumption, not GTO output.
POSITION_OPEN_PCT = {
    "UTG": 15, "UTG+1": 16, "MP": 19, "LJ": 19, "HJ": 23, "CO": 28, "BTN": 45, "SB": 40, "BB": 100,
}
# Ranges used when a player calls or 3-bets (percent of hands).
CALL_PCT = 22
THREE_BET_PCT = 6
FOUR_BET_PCT = 2.5
