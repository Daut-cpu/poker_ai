"""Outs, draws and improvement probabilities."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Iterable, Sequence

from ..core.cards import card_str, rank_of, suit_of
from .evaluator import HandCategory, category_of, evaluate, CATEGORY_NAMES_RU


@dataclass
class OutsResult:
    outs: list[int]
    by_category: dict[str, list[str]]
    unseen: int
    cards_to_come: int
    prob_next_card: float
    prob_by_river: float
    draws: list[str] = field(default_factory=list)
    rule_of_2_4: float = 0.0

    def as_dict(self) -> dict:
        return {
            "count": len(self.outs),
            "outs": [card_str(c) for c in self.outs],
            "by_category": self.by_category,
            "unseen": self.unseen,
            "cards_to_come": self.cards_to_come,
            "prob_next_card": self.prob_next_card,
            "prob_by_river": self.prob_by_river,
            "draws": self.draws,
            "rule_of_2_4": self.rule_of_2_4,
        }


def improvement_probability(outs: int, unseen: int, cards_to_come: int) -> float:
    """P(at least one out among the next ``cards_to_come`` cards)."""
    if outs <= 0 or cards_to_come <= 0:
        return 0.0
    if cards_to_come >= unseen:
        return 1.0
    return 1 - comb(unseen - outs, cards_to_come) / comb(unseen, cards_to_come)


def detect_draws(hero: Sequence[int], board: Sequence[int]) -> list[str]:
    if len(board) >= 5 or len(board) < 3:
        return []
    cards = list(hero) + list(board)
    draws: list[str] = []
    made_cat = category_of(evaluate(cards))
    # flush draws
    for s in range(4):
        n = sum(1 for c in cards if suit_of(c) == s)
        hole = sum(1 for c in hero if suit_of(c) == s)
        if made_cat < HandCategory.FLUSH and hole:
            if n == 4:
                hi = max(rank_of(c) for c in hero if suit_of(c) == s)
                draws.append("Nut flush draw" if hi == 12 else "Flush draw")
            elif n == 3 and len(board) == 3 and hole == 2:
                draws.append("Backdoor flush draw")
    # straight draws: count ranks that complete a straight using a hole card
    if made_cat < HandCategory.STRAIGHT:
        ranks = {rank_of(c) for c in cards}
        board_ranks = {rank_of(c) for c in board}
        completing = []
        for r in range(13):
            if r in ranks:
                continue
            for hi in range(12, 2, -1):
                window = set(range(hi - 4, hi + 1)) if hi >= 4 else None
                if hi == 3:
                    window = {12, 0, 1, 2, 3}
                if window is None:
                    continue
                if r in window and window <= ranks | {r} and not window <= board_ranks | {r}:
                    completing.append(r)
                    break
        if len(completing) >= 2:
            draws.append("Open-ended straight draw" if len(completing) == 2 else "Double straight draw")
        elif len(completing) == 1:
            draws.append("Gutshot")
    return draws


def calculate_outs(hero: Sequence[int], board: Sequence[int], dead: Iterable[int] = ()) -> OutsResult:
    """Outs = next cards that raise hero's hand category *using hole cards*.

    A card that improves the board as much as hero (e.g. pairs the board) is not
    counted. These are "raw" outs: some may still lose to a stronger hand.
    """
    if len(board) not in (3, 4):
        raise ValueError("Outs are defined on the flop or the turn")
    known = set(hero) | set(board) | set(dead)
    deck = [c for c in range(52) if c not in known]
    cur = evaluate(list(hero) + list(board))
    cur_cat = category_of(cur)
    outs: list[int] = []
    by_cat: dict[str, list[str]] = {}
    for c in deck:
        new_b = list(board) + [c]
        nv = evaluate(list(hero) + new_b)
        ncat = category_of(nv)
        board_cat = category_of(evaluate(new_b)) if len(new_b) >= 5 else _board_cat(new_b)
        if ncat > cur_cat and ncat > board_cat:
            outs.append(c)
            by_cat.setdefault(CATEGORY_NAMES_RU[ncat], []).append(card_str(c))
    to_come = 5 - len(board)
    unseen = len(deck)
    return OutsResult(
        outs=outs,
        by_category=by_cat,
        unseen=unseen,
        cards_to_come=to_come,
        prob_next_card=improvement_probability(len(outs), unseen, 1),
        prob_by_river=improvement_probability(len(outs), unseen, to_come),
        draws=detect_draws(hero, board),
        rule_of_2_4=min(1.0, len(outs) * (4 if to_come == 2 else 2) / 100.0),
    )


def _board_cat(cards: Sequence[int]) -> HandCategory:
    counts: dict[int, int] = {}
    for c in cards:
        counts[rank_of(c)] = counts.get(rank_of(c), 0) + 1
    m = sorted(counts.values(), reverse=True)
    if m[0] == 4:
        return HandCategory.FOUR_OF_A_KIND
    if m[0] == 3:
        return HandCategory.THREE_OF_A_KIND
    if m[0] == 2 and len(m) > 1 and m[1] == 2:
        return HandCategory.TWO_PAIR
    if m[0] == 2:
        return HandCategory.ONE_PAIR
    return HandCategory.HIGH_CARD
