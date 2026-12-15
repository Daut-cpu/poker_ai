"""Pot odds and expected value formulas.

All amounts are in chips (or big blinds) as displayed on the table.
EV is measured relative to folding now (EV(fold) = 0): chips already put
into the pot are sunk.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def pot_odds(to_call: float, pot: float) -> float:
    """Share of the final pot hero must invest: call / (pot + call).

    ``pot`` includes all bets already made on this street (including the bet
    hero faces). Equals the break-even equity for a call with no future action.
    """
    if to_call <= 0:
        return 0.0
    return to_call / (pot + to_call)


def pot_odds_ratio(to_call: float, pot: float) -> str:
    if to_call <= 0:
        return "-"
    return f"{pot / to_call:.1f} : 1"


def ev_call(equity: float, pot: float, to_call: float, realization: float = 1.0) -> float:
    """EV of calling (no future betting): eq * (pot + call) - call."""
    return equity * realization * (pot + to_call) - to_call


def ev_check(equity: float, pot: float, realization: float = 1.0) -> float:
    """EV of checking relative to folding: share of the current pot hero realizes."""
    return equity * realization * pot


def ev_bet(
    equity_when_called: float,
    pot: float,
    bet: float,
    fold_prob: float,
    to_call: float = 0.0,
    villain_call_cost: float | None = None,
) -> float:
    """EV of betting/raising to put ``bet`` additional chips in.

    * villain folds with ``fold_prob`` -> hero wins ``pot``;
    * villain calls -> showdown with ``equity_when_called`` on a pot of
      ``pot + bet + villain_call_cost``; hero invested ``bet``.

    ``villain_call_cost`` is what villain must add to call (defaults to
    ``bet - to_call``: a raise over villain's bet).
    """
    if villain_call_cost is None:
        villain_call_cost = max(0.0, bet - to_call)
    final_pot = pot + bet + villain_call_cost
    ev_called = equity_when_called * final_pot - bet
    return fold_prob * pot + (1 - fold_prob) * ev_called


def break_even_fold_frequency(bet: float, pot: float) -> float:
    """How often a pure bluff of size ``bet`` into ``pot`` must work: bet/(pot+bet)."""
    return bet / (pot + bet) if bet > 0 else 0.0


def minimum_defense_frequency(bet: float, pot: float) -> float:
    """MDF = pot / (pot + bet): share of range defending to deny any-two-card bluffs."""
    return pot / (pot + bet) if bet > 0 else 1.0


def implied_odds_needed(to_call: float, pot: float, equity: float) -> float:
    """Extra chips hero must win later to make a call break-even."""
    if equity <= 0:
        return float("inf")
    return max(0.0, to_call / equity - (pot + to_call))


@dataclass
class ActionEV:
    action: str
    amount: float
    ev: float
    required_equity: float | None = None
    fold_equity: float | None = None
    equity_when_called: float | None = None
    win_amount: float | None = None
    risk_amount: float | None = None
    notes: list[str] = field(default_factory=list)
    continuations: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)
