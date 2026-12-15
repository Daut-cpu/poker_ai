"""Card primitives.

A card is encoded as an ``int`` in ``0..51``: ``rank * 4 + suit`` where
``rank`` is ``0..12`` (2..A) and ``suit`` is ``0..3`` (c, d, h, s).
Integers keep the evaluator and the equity calculator fast.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

RANKS = "23456789TJQKA"
SUITS = "cdhs"
SUIT_SYMBOLS = {"c": "♣", "d": "♦", "h": "♥", "s": "♠"}
_SYMBOL_TO_SUIT = {v: k for k, v in SUIT_SYMBOLS.items()}

FULL_DECK: tuple[int, ...] = tuple(range(52))


class CardParseError(ValueError):
    pass


def make_card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def rank_of(card: int) -> int:
    return card >> 2


def suit_of(card: int) -> int:
    return card & 3


def parse_card(text: str) -> int:
    t = text.strip()
    if t[:2] == "10":
        t = "T" + t[2:]
    if len(t) != 2:
        raise CardParseError(f"Bad card: {text!r}")
    r, s = t[0].upper(), t[1]
    s = _SYMBOL_TO_SUIT.get(s, s.lower())
    if r not in RANKS or s not in SUITS:
        raise CardParseError(f"Bad card: {text!r}")
    return make_card(RANKS.index(r), SUITS.index(s))


_CARD_RE = re.compile(r"(10|[2-9TJQKAtjqka])([cdhsCDHS♣♦♥♠])")


def parse_cards(text: str | Sequence[str] | Sequence[int] | None) -> list[int]:
    """Parse ``"AhKd"``, ``"Ah Kd"``, ``"A♥ K♦"`` or a list of strings/ints."""
    if text is None:
        return []
    if isinstance(text, str):
        cleaned = text.replace(",", " ").strip()
        if not cleaned:
            return []
        found = _CARD_RE.findall(cleaned)
        if "".join(a + b for a, b in found) != re.sub(r"\s+", "", cleaned):
            raise CardParseError(f"Cannot parse cards: {text!r}")
        cards = [parse_card(a + b) for a, b in found]
    else:
        cards = [c if isinstance(c, int) else parse_card(c) for c in text]
    if len(set(cards)) != len(cards):
        raise CardParseError(f"Duplicate cards: {text!r}")
    return cards


def card_str(card: int) -> str:
    return RANKS[rank_of(card)] + SUITS[suit_of(card)]


def cards_str(cards: Iterable[int], sep: str = "") -> str:
    return sep.join(card_str(c) for c in cards)


def pretty(cards: Iterable[int]) -> str:
    return " ".join(RANKS[rank_of(c)] + SUIT_SYMBOLS[SUITS[suit_of(c)]] for c in cards)


def remaining_deck(dead: Iterable[int]) -> list[int]:
    d = set(dead)
    return [c for c in FULL_DECK if c not in d]
