"""Range construction: estimate opponent ranges from position, actions and profile.

Everything here is a *model*: the output is a weighted range, never a claim
about the opponent's actual cards.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from ..core.cards import RANKS
from ..poker_math.evaluator import CATEGORY_NAMES_RU, HandCategory, category_of, evaluate
from ..poker_math.outs import detect_draws
from ..poker_math.ranges import (CALL_PCT, FOUR_BET_PCT, POSITION_OPEN_PCT, THREE_BET_PCT, Combo, Range,
                                 hand_class, ordered_classes, top_percent_classes)
from ..core.cards import rank_of
from .opponents import Profile

BLUFF_KEEP = 0.15   # share of weak combos kept in a betting range (bluffs)

_PAIR_EQUIV = (HandCategory.ONE_PAIR << 20) | (6 << 16)   # strong draw ~ pair of eights
_ACE_HIGH_EQUIV = (HandCategory.HIGH_CARD << 20) | (12 << 16)


def strength_key(combo: Combo, board: Sequence[int]) -> int:
    """Sort key for 'how strong is this combo on this board' (bigger = stronger)."""
    if not board:
        return 1000 - ordered_classes().index(hand_class(combo))
    v = evaluate(list(combo) + list(board))
    if len(board) < 5 and category_of(v) < HandCategory.TWO_PAIR:
        d = detect_draws(combo, board)
        if any("flush draw" in x.lower() and "backdoor" not in x.lower() for x in d) or any("straight draw" in x.lower() for x in d):
            v = max(v, _PAIR_EQUIV)
        elif "Gutshot" in d:
            v = max(v, _ACE_HIGH_EQUIV)
    return v


def keep_top(rng: Range, board: Sequence[int], fraction: float, bluff_keep: float = 0.0, label: str = "") -> Range:
    """Keep the strongest ``fraction`` of the range (by weight), plus a share of bluffs."""
    fraction = max(0.0, min(1.0, fraction))
    items = sorted(rng.items(), key=lambda cw: strength_key(cw[0], board), reverse=True)
    total = sum(w for _, w in items)
    out, acc = {}, 0.0
    for c, w in items:
        if acc < fraction * total - 1e-9:
            out[c] = w
            acc += w
        elif bluff_keep > 0:
            out[c] = w * bluff_keep
    return Range(out, label or rng.label)


def preflop_range(pct: float, profile: Profile | None = None, exclude_top_pct: float = 0.0, exclude_weight: float = 1.0) -> Range:
    if profile:
        pct = pct * profile.range_factor
    pct = max(1.0, min(100.0, pct))
    r = Range.top(pct)
    if exclude_top_pct > 0:
        top = set(top_percent_classes(exclude_top_pct))
        r = Range({c: (w * exclude_weight if hand_class(c) in top else w) for c, w in r.items()}, r.label)
    return r


@dataclass
class RangeEstimate:
    seat: int
    range: Range
    steps: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"seat": self.seat, "notation": self.range.to_notation()[:600], "combos": len(self.range),
                "percent": round(self.range.percent_of_hands(), 1), "steps": self.steps}


def estimate_range(seat: int, position: str, actions: list[dict], boards_by_street: dict[str, list[int]],
                   profile: Profile | None = None) -> RangeEstimate:
    """Build a villain range from preflop action + postflop narrowing.

    ``actions`` are dicts as produced by ``Action.as_dict`` for the whole hand.
    """
    steps: list[str] = []
    pos = (position or "").upper()
    pre = [a for a in actions if a["street"] == "preflop"]
    raises = 0
    rng: Range | None = None
    for a in pre:
        if a["seat"] == seat:
            t = a["type"]
            if t in ("raise", "all_in", "bet"):
                if raises == 0:
                    pct = POSITION_OPEN_PCT.get(pos, 20)
                    steps.append(f"Префлоп опен-рейз с {pos or '?'}: ~топ {pct}% рук")
                elif raises == 1:
                    pct = THREE_BET_PCT
                    steps.append(f"Префлоп 3-бет: ~топ {pct}%")
                else:
                    pct = FOUR_BET_PCT
                    steps.append(f"Префлоп 4-бет+: ~топ {pct}%")
                rng = preflop_range(pct, profile)
            elif t == "call":
                if raises == 0:
                    steps.append("Префлоп лимп: широкий спекулятивный диапазон ~35%, без премиума")
                    rng = preflop_range(35, profile, exclude_top_pct=5, exclude_weight=0.3)
                else:
                    pct = CALL_PCT if raises == 1 else 8
                    steps.append(f"Префлоп колл рейза: ~{pct}% рук, сильнейшие частично 3-бетятся")
                    rng = preflop_range(pct, profile, exclude_top_pct=3, exclude_weight=0.35)
            elif t == "check" and pos == "BB":
                steps.append("BB чек префлоп: любые две карты, кроме части рейзов")
                rng = preflop_range(100, None, exclude_top_pct=10, exclude_weight=0.4)
        if a["type"] in ("raise", "bet", "all_in"):
            raises += 1
    if rng is None:
        if pos == "BB":
            rng = preflop_range(60, profile, exclude_top_pct=8, exclude_weight=0.4)
            steps.append("Нет данных о префлоп-действии: BB защищает ~60% рук")
        else:
            pct = POSITION_OPEN_PCT.get(pos, 25)
            rng = preflop_range(pct, profile)
            steps.append(f"Нет данных о префлоп-действии: стандартный диапазон позиции {pos or '?'} (~{pct}%)")
    if profile and profile.key != "unknown":
        steps.append(f"Профиль соперника: {profile.text} (ширина диапазона x{profile.range_factor})")

    for street in ("flop", "turn", "river"):
        board = boards_by_street.get(street)
        if not board:
            break
        acts = [a for a in actions if a["street"] == street and a["seat"] == seat]
        if not acts:
            continue
        last = acts[-1]["type"]
        before = rng.percent_of_hands()
        if last in ("raise", "all_in"):
            rng = keep_top(rng, board, 0.30, BLUFF_KEEP)
            steps.append(f"{street}: рейз - оставлены сильнейшие ~30% + доля блефов")
        elif last == "bet":
            rng = keep_top(rng, board, 0.55, BLUFF_KEEP)
            steps.append(f"{street}: ставка - оставлены сильнейшие ~55% + доля блефов")
        elif last == "call":
            rng = keep_top(rng, board, 0.70, 0.05)
            steps.append(f"{street}: колл - отброшены ~30% слабейших рук")
        elif last == "check":
            # checking range caps: strongest hands partially removed
            items = sorted(rng.items(), key=lambda cw: strength_key(cw[0], board), reverse=True)
            n_top = max(1, int(len(items) * 0.10))
            rng = Range({c: (w * 0.5 if i < n_top else w) for i, (c, w) in enumerate(items)}, rng.label)
            steps.append(f"{street}: чек - сильнейшие ~10% рук с пониженным весом (слоуплей возможен)")
        steps[-1] += f" (вес диапазона {before:.1f}% -> {rng.percent_of_hands():.1f}% всех рук)"
    return RangeEstimate(seat, rng, steps)


def range_composition(rng: Range, board: Sequence[int], dead: Sequence[int] = ()) -> dict:
    """Weighted share of each made-hand category (and sets vs trips, draws) in a range."""
    r = rng.without(list(board) + list(dead))
    tw = r.total_weight()
    if tw <= 0 or not board:
        return {}
    cats: dict[str, float] = {}
    sets = trips = draws = 0.0
    board_ranks = [rank_of(c) for c in board]
    for c, w in r.items():
        v = evaluate(list(c) + list(board))
        cat = category_of(v)
        cats[CATEGORY_NAMES_RU[cat]] = cats.get(CATEGORY_NAMES_RU[cat], 0.0) + w
        if cat == HandCategory.THREE_OF_A_KIND:
            if rank_of(c[0]) == rank_of(c[1]) and rank_of(c[0]) in board_ranks:
                sets += w
            else:
                trips += w
        if len(board) < 5 and cat < HandCategory.STRAIGHT and detect_draws(c, board):
            draws += w
    out = {k: v / tw for k, v in sorted(cats.items(), key=lambda kv: -kv[1])}
    return {"categories": out, "set": sets / tw, "trips": trips / tw, "with_draw": draws / tw,
            "combos": len(r)}


def nut_share(rng: Range, board: Sequence[int], dead: Sequence[int] = ()) -> float:
    """Share of the range holding two pair or better (strong/nutted hands)."""
    r = rng.without(list(board) + list(dead))
    tw = r.total_weight()
    if tw <= 0 or len(board) < 3:
        return 0.0
    s = sum(w for c, w in r.items() if category_of(evaluate(list(c) + list(board))) >= HandCategory.TWO_PAIR)
    return s / tw


def continue_floor_share(rng: Range, board: Sequence[int], ratio: float, dead: Sequence[int] = ()) -> float:
    """Share of the range strong enough to never fold to a bet of ``ratio`` x pot.

    Floors (assumption): bets under 0.75 pot - any pair or strong draw; up to
    1.5 pot - second pair or better (pair at least as high as the 2nd board
    rank, overpairs included); bigger bets - top pair / overpair or better.
    On the river a "hand" must beat the board itself. Preflop: top 3% never fold.
    """
    r = rng.without(list(board) + list(dead))
    tw = r.total_weight()
    if tw <= 0:
        return 0.0
    if not board:
        top = set(top_percent_classes(3))
        return sum(w for c, w in r.items() if hand_class(c) in top) / tw
    ranks = sorted({rank_of(c) for c in board}, reverse=True)
    top_rank = ranks[0]
    second = ranks[1] if len(ranks) > 1 else ranks[0]
    board_v = evaluate(list(board)) if len(board) >= 5 else -1
    s = 0.0
    for c, w in r.items():
        v = evaluate(list(c) + list(board))
        if v <= board_v:
            continue
        cat = category_of(v)
        pair_rank = (v >> 16) & 0xF
        if ratio >= 1.5:
            ok = cat >= HandCategory.TWO_PAIR or (cat == HandCategory.ONE_PAIR and pair_rank >= top_rank)
        elif ratio >= 0.75:
            ok = cat >= HandCategory.TWO_PAIR or (cat == HandCategory.ONE_PAIR and pair_rank >= second) \
                or strength_key(c, board) >= _PAIR_EQUIV and cat < HandCategory.ONE_PAIR
        else:
            ok = cat >= HandCategory.ONE_PAIR or strength_key(c, board) >= _PAIR_EQUIV
        if ok:
            s += w
    return s / tw
