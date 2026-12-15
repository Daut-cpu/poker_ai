"""Scripted hands for the simulator: a sequence of table snapshots that look like
a real hand being played (blinds, raise, folds, flop/turn/river bets)."""
from __future__ import annotations

import random
from dataclasses import replace
from typing import Iterator

from .renderer import NAMES, SimSeat, SimTable


class HandScript:
    def __init__(self, seed: int = 0, seats: int = 6, bb: float = 1.0, start_stack: float = 100.0):
        self.rnd = random.Random(seed)
        self.n = seats
        self.bb = bb
        self.stacks = {i: start_stack for i in range(seats)}
        self.dealer = self.rnd.randrange(seats)

    def _snap(self, t: SimTable, seats: dict[int, SimSeat]) -> SimTable:
        return SimTable(list(t.hero_cards), list(t.board), t.pot, [replace(s) for s in seats.values()], t.dealer_seat)

    def hand(self) -> Iterator[SimTable]:
        r = self.rnd
        self.dealer = (self.dealer + 1) % self.n
        deck = list(range(52))
        r.shuffle(deck)
        seats = {i: SimSeat(i, NAMES[i], self.stacks[i]) for i in range(self.n)}
        t = SimTable(hero_cards=[deck.pop(), deck.pop()], dealer_seat=self.dealer)
        order = [(self.dealer + k) % self.n for k in range(1, self.n + 1)]  # SB, BB, ..., BTN
        sb, bbs = order[0], order[1]

        def put(seat: int, to: float) -> None:
            s = seats[seat]
            add = min(s.stack, to - s.bet)
            s.stack -= add
            s.bet += add

        put(sb, self.bb / 2)
        put(bbs, self.bb)
        yield self._snap(t, seats)
        # preflop: first non-hero player after BB raises, others fold, hero calls if not folding
        acting = order[2:] + order[:2]
        raiser = next((s for s in acting if s != 0), acting[0])
        for s in acting:
            if s == raiser:
                put(s, 2.5 * self.bb)
            elif s == 0:
                put(0, seats[raiser].bet)
            else:
                seats[s].has_cards = False
                t.pot += seats[s].bet
                seats[s].bet = 0.0
            yield self._snap(t, seats)
        live = [s for s in seats if seats[s].has_cards]
        for s in live:
            put(s, max(x.bet for x in seats.values()))
        yield self._snap(t, seats)
        for street_cards in (3, 1, 1):
            t.pot += sum(s.bet for s in seats.values())
            for s in seats.values():
                s.bet = 0.0
            t.board += [deck.pop() for _ in range(street_cards)]
            yield self._snap(t, seats)
            bet = round(t.pot * r.choice([0.33, 0.5, 0.75]), 1)
            put(raiser, bet)
            yield self._snap(t, seats)
            put(0, bet)
            yield self._snap(t, seats)
        t.pot += sum(s.bet for s in seats.values())
        for s in seats.values():
            s.bet = 0.0
        yield self._snap(t, seats)
        winner = r.choice(live)
        seats[winner].stack += t.pot
        for i in seats:
            self.stacks[i] = seats[i].stack if seats[i].stack > 0 else 100.0
