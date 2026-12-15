"""Equity calculator: exact enumeration and Monte Carlo simulation.

Supports hero vs one hand, vs a range, and vs several opponents (each given
as a :class:`Range`, a known hand is a one-combo range).
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass, asdict
from itertools import combinations
from typing import Iterable, Sequence

from .evaluator import evaluate
from .ranges import Combo, Range

DEFAULT_ITERATIONS = 40_000
DEFAULT_TIME_LIMIT = 0.8  # seconds - NFR: standard equity under 1 s
EXACT_LIMIT = 120_000  # max showdowns for exact enumeration


@dataclass
class EquityResult:
    win: float
    tie: float
    lose: float
    equity: float
    method: str  # "exact" | "monte_carlo"
    samples: int
    std_error: float
    elapsed: float
    opponents: int

    def as_dict(self) -> dict:
        return asdict(self)


class EquityError(ValueError):
    pass


def _validate(hero: Sequence[int], board: Sequence[int], dead: Iterable[int]) -> set[int]:
    if len(hero) != 2:
        raise EquityError("Hero must hold exactly 2 cards")
    if len(board) > 5 or len(board) in (1, 2):
        raise EquityError("Board must have 0, 3, 4 or 5 cards")
    known = list(hero) + list(board) + list(dead)
    if len(set(known)) != len(known):
        raise EquityError("Duplicate cards among hero/board/dead")
    return set(known)


def calculate_equity(
    hero: Sequence[int],
    villains: Sequence[Range],
    board: Sequence[int] = (),
    dead: Iterable[int] = (),
    iterations: int = DEFAULT_ITERATIONS,
    time_limit: float = DEFAULT_TIME_LIMIT,
    exact_limit: int = EXACT_LIMIT,
    seed: int | None = None,
) -> EquityResult:
    if not villains:
        raise EquityError("At least one opponent is required")
    known = _validate(hero, board, dead)
    ranges = [v.without(known) for v in villains]
    for i, r in enumerate(ranges):
        if r.total_weight() <= 0:
            raise EquityError(f"Opponent {i + 1} range is empty after removing known cards")
    t0 = time.perf_counter()
    missing = 5 - len(board)
    deck_size = 52 - len(known)
    if len(ranges) == 1:
        n_combos = len(ranges[0])
        cost = n_combos * math.comb(deck_size - 2, missing)
        if cost <= exact_limit:
            return _exact_single(hero, ranges[0], board, known, t0)
    elif all(len(r) == 1 for r in ranges):
        cost = math.comb(deck_size - 2 * len(ranges), missing)
        if cost <= exact_limit:
            return _exact_known(hero, [r.items()[0][0] for r in ranges], board, known, t0)
    return _monte_carlo(hero, ranges, board, known, iterations, time_limit, seed, t0)


def _finish(win: float, tie: float, share: float, total: float, method: str, samples: int, t0: float, n_opp: int) -> EquityResult:
    if total <= 0:
        raise EquityError("No valid deals (ranges conflict with known cards)")
    w, t = win / total, tie / total
    eq = (win + share) / total
    se = 0.0 if method == "exact" else math.sqrt(max(eq * (1 - eq), 1e-12) / max(samples, 1))
    return EquityResult(w, t, max(0.0, 1 - w - t), eq, method, samples, se, time.perf_counter() - t0, n_opp)


def _exact_single(hero, rng: Range, board, known, t0) -> EquityResult:
    win = tie = share = total = 0.0
    hero_l = list(hero)
    board_l = list(board)
    n = 0
    for (a, b), w in rng.items():
        deck = [c for c in range(52) if c not in known and c != a and c != b]
        for run in combinations(deck, 5 - len(board_l)):
            full = board_l + list(run)
            hv = evaluate(hero_l + full)
            vv = evaluate([a, b] + full)
            n += 1
            total += w
            if hv > vv:
                win += w
            elif hv == vv:
                tie += w
                share += w * 0.5
    return _finish(win, tie, share, total, "exact", n, t0, 1)


def _exact_known(hero, hands: list[Combo], board, known, t0) -> EquityResult:
    used = set(known)
    for a, b in hands:
        if a in used or b in used:
            raise EquityError("Opponent hands overlap")
        used.update((a, b))
    deck = [c for c in range(52) if c not in used]
    win = tie = share = 0.0
    n = 0
    board_l = list(board)
    for run in combinations(deck, 5 - len(board_l)):
        full = board_l + list(run)
        hv = evaluate(list(hero) + full)
        best_v = max(evaluate([a, b] + full) for a, b in hands)
        n += 1
        if hv > best_v:
            win += 1
        elif hv == best_v:
            k = 1 + sum(1 for a, b in hands if evaluate([a, b] + full) == hv)
            tie += 1
            share += 1 / k
    return _finish(win, tie, share, n, "exact", n, t0, len(hands))


def _monte_carlo(hero, ranges: list[Range], board, known, iterations, time_limit, seed, t0) -> EquityResult:
    rnd = random.Random(seed)
    tables = []
    for r in ranges:
        items = r.items()
        combos = [c for c, _ in items]
        cum = []
        acc = 0.0
        for _, w in items:
            acc += w
            cum.append(acc)
        tables.append((combos, cum))
    base_deck = [c for c in range(52) if c not in known]
    hero_l = list(hero)
    board_l = list(board)
    missing = 5 - len(board_l)
    win = tie = share = 0.0
    n = 0
    rejected = 0
    choices = rnd.choices
    sample = rnd.sample
    check_every = 500
    while n < iterations:
        used: set[int] = set()
        hands = []
        ok = True
        for combos, cum in tables:
            for _ in range(50):
                a, b = choices(combos, cum_weights=cum)[0]
                if a not in used and b not in used:
                    break
            else:
                ok = False
                break
            used.add(a)
            used.add(b)
            hands.append((a, b))
        if not ok:
            rejected += 1
            if rejected > 10_000 and n == 0:
                raise EquityError("Opponent ranges are mutually incompatible")
            continue
        if missing:
            deck = [c for c in base_deck if c not in used]
            full = board_l + sample(deck, missing)
        else:
            full = board_l
        hv = evaluate(hero_l + full)
        vals = [evaluate([a, b] + full) for a, b in hands]
        best_v = max(vals)
        n += 1
        if hv > best_v:
            win += 1
        elif hv == best_v:
            tie += 1
            share += 1 / (1 + vals.count(hv))
        if n % check_every == 0 and time.perf_counter() - t0 > time_limit:
            break
    return _finish(win, tie, share, n, "monte_carlo", n, t0, len(ranges))


def equity_by_combo(
    hero: Sequence[int],
    villain: Range,
    board: Sequence[int],
    dead: Iterable[int] = (),
    runouts_per_combo: int = 40,
    seed: int | None = 1,
) -> dict[Combo, float]:
    """Hero equity against each villain combo (exact on turn/river, sampled on flop/preflop)."""
    known = _validate(hero, board, dead)
    rnd = random.Random(seed)
    rng = villain.without(known)
    missing = 5 - len(board)
    out: dict[Combo, float] = {}
    hero_l, board_l = list(hero), list(board)
    for (a, b), _ in rng.items():
        deck = [c for c in range(52) if c not in known and c != a and c != b]
        if missing == 0:
            runs = [()]
        elif missing == 1:
            runs = [(c,) for c in deck]
        else:
            runs = [tuple(rnd.sample(deck, missing)) for _ in range(runouts_per_combo)]
        s = 0.0
        for run in runs:
            full = board_l + list(run)
            hv, vv = evaluate(hero_l + full), evaluate([a, b] + full)
            s += 1.0 if hv > vv else 0.5 if hv == vv else 0.0
        out[(a, b)] = s / len(runs)
    return out


def equity_by_next_card(hero: Sequence[int], villains: Sequence[Range], board: Sequence[int], dead: Iterable[int] = (),
                        time_limit: float = 1.5) -> dict[int, float]:
    """Hero equity after each possible next board card (flop->turn or turn->river)."""
    if len(board) not in (3, 4):
        raise EquityError("Next-card breakdown needs a flop or turn board")
    known = _validate(hero, board, dead)
    deck = [c for c in range(52) if c not in known]
    per = max(0.02, time_limit / len(deck))
    out = {}
    for c in deck:
        try:
            r = calculate_equity(hero, villains, list(board) + [c], dead, iterations=3000, time_limit=per, seed=c)
            out[c] = r.equity
        except EquityError:
            continue
    return out


def range_vs_range_equity(r1: Range, r2: Range, board: Sequence[int] = (), dead: Iterable[int] = (),
                          iterations: int = 6000, time_limit: float = 0.35, seed: int | None = 7) -> float:
    """Equity of range ``r1`` against range ``r2`` (Monte Carlo)."""
    known = set(board) | set(dead)
    a, b = r1.without(known), r2.without(known)
    if a.total_weight() <= 0 or b.total_weight() <= 0:
        raise EquityError("Empty range")
    rnd = random.Random(seed)
    ia, ib = a.items(), b.items()
    ca, wa = [c for c, _ in ia], [w for _, w in ia]
    cb, wb = [c for c, _ in ib], [w for _, w in ib]
    t0 = time.perf_counter()
    board_l = list(board)
    base = [c for c in range(52) if c not in known]
    s = n = 0.0
    while n < iterations:
        h1 = rnd.choices(ca, wa)[0]
        h2 = rnd.choices(cb, wb)[0]
        if len({*h1, *h2}) < 4:
            continue
        deck = [c for c in base if c not in h1 and c not in h2]
        full = board_l + rnd.sample(deck, 5 - len(board_l))
        v1, v2 = evaluate(list(h1) + full), evaluate(list(h2) + full)
        s += 1.0 if v1 > v2 else 0.5 if v1 == v2 else 0.0
        n += 1
        if n % 500 == 0 and time.perf_counter() - t0 > time_limit:
            break
    return s / n if n else 0.5
