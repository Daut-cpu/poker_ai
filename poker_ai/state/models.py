"""Game state data model (section 5 of the spec)."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Generic, Optional, TypeVar

from ..core.cards import card_str, cards_str

T = TypeVar("T")


class Street(str, Enum):
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"
    SHOWDOWN = "showdown"

    @staticmethod
    def from_board_len(n: int) -> "Street":
        return {0: Street.PREFLOP, 3: Street.FLOP, 4: Street.TURN, 5: Street.RIVER}[n]


STREET_ORDER = [Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER, Street.SHOWDOWN]


class ActionType(str, Enum):
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"
    ALL_IN = "all_in"
    POST_SB = "post_sb"
    POST_BB = "post_bb"


class Status(str, Enum):
    CONFIRMED = "confirmed"      # recognised with confidence >= threshold
    UNCERTAIN = "uncertain"      # recognised, but below threshold - not used in math
    UNKNOWN = "unknown"          # not visible / not recognised
    USER = "user"                # entered or corrected by the user


@dataclass
class Observed(Generic[T]):
    """A recognised value with its confidence and freshness (spec 4.4)."""

    value: Optional[T] = None
    confidence: float = 0.0
    status: Status = Status.UNKNOWN
    updated_at: float = field(default_factory=time.time)
    last_reliable: Optional[T] = None
    last_reliable_at: Optional[float] = None

    @property
    def usable(self) -> bool:
        return self.status in (Status.CONFIRMED, Status.USER) and self.value is not None

    def get(self) -> Optional[T]:
        return self.value if self.usable else None

    def set(self, value: Optional[T], confidence: float, threshold: float, now: float | None = None) -> None:
        now = now or time.time()
        self.updated_at = now
        if value is None:
            self.value, self.confidence, self.status = None, confidence, Status.UNKNOWN
            return
        self.value, self.confidence = value, confidence
        self.status = Status.CONFIRMED if confidence >= threshold else Status.UNCERTAIN
        if self.status == Status.CONFIRMED:
            self.last_reliable, self.last_reliable_at = value, now

    def set_user(self, value: T) -> None:
        now = time.time()
        self.value, self.confidence, self.status, self.updated_at = value, 1.0, Status.USER, now
        self.last_reliable, self.last_reliable_at = value, now

    def as_dict(self, fmt=lambda v: v) -> dict:
        return {
            "value": fmt(self.value) if self.value is not None else None,
            "confidence": round(self.confidence, 4),
            "status": self.status.value,
            "age_s": round(time.time() - self.updated_at, 2),
            "last_reliable": fmt(self.last_reliable) if self.last_reliable is not None else None,
            "last_reliable_age_s": round(time.time() - self.last_reliable_at, 2) if self.last_reliable_at else None,
        }


@dataclass
class Action:
    street: Street
    seat: int
    type: ActionType
    amount: float = 0.0          # chips added by this action
    total_bet: float = 0.0       # player's total bet on this street after the action
    seq: int = 0
    ts: float = field(default_factory=time.time)
    inferred: bool = True        # derived from frame differences, not read from text

    def as_dict(self) -> dict:
        return {"street": self.street.value, "seat": self.seat, "type": self.type.value, "amount": self.amount,
                "total_bet": self.total_bet, "seq": self.seq, "inferred": self.inferred}


@dataclass
class Player:
    seat: int
    name: str = ""
    stack: Observed[float] = field(default_factory=Observed)
    bet: Observed[float] = field(default_factory=Observed)
    is_hero: bool = False
    in_hand: bool = True          # has cards / not folded
    sitting_out: bool = False
    position: str = ""
    committed: float = 0.0        # total chips put in this hand (tracked)

    def as_dict(self) -> dict:
        return {"seat": self.seat, "name": self.name, "stack": self.stack.as_dict(), "bet": self.bet.as_dict(),
                "is_hero": self.is_hero, "in_hand": self.in_hand, "sitting_out": self.sitting_out,
                "position": self.position, "committed": self.committed}


@dataclass
class GameState:
    game_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    hand_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    hand_number: int = 0
    game_type: str = "NLHE"
    table_size: int = 6
    small_blind: float = 0.5
    big_blind: float = 1.0
    ante: float = 0.0
    hero_seat: int = 0
    hero_cards: Observed[list[int]] = field(default_factory=Observed)
    board: Observed[list[int]] = field(default_factory=Observed)
    pot: Observed[float] = field(default_factory=Observed)
    dealer_seat: Observed[int] = field(default_factory=Observed)
    street: Street = Street.PREFLOP
    players: dict[int, Player] = field(default_factory=dict)
    actions: list[Action] = field(default_factory=list)
    available_actions: list[str] = field(default_factory=list)
    to_act_seat: Optional[int] = None
    started_at: float = field(default_factory=time.time)
    warnings: list[str] = field(default_factory=list)
    frame_index: int = 0

    # ---- derived ----
    @property
    def hero(self) -> Optional[Player]:
        return self.players.get(self.hero_seat)

    def active_players(self) -> list[Player]:
        return [p for p in self.players.values() if p.in_hand and not p.sitting_out]

    def opponents(self) -> list[Player]:
        return [p for p in self.active_players() if not p.is_hero]

    def current_bet(self) -> float:
        return max((p.bet.get() or 0.0) for p in self.active_players()) if self.players else 0.0

    def to_call(self) -> Optional[float]:
        h = self.hero
        if h is None:
            return None
        hb = h.bet.get() or 0.0
        return max(0.0, self.current_bet() - hb)

    def pot_including_bets(self) -> Optional[float]:
        """Pot as hero sees it when deciding: middle pot + all bets in front of players."""
        p = self.pot.get()
        if p is None:
            return None
        return p + sum((pl.bet.get() or 0.0) for pl in self.players.values())

    def effective_stack(self) -> Optional[float]:
        h = self.hero
        if not h or h.stack.get() is None:
            return None
        opp = [(p.stack.get() or 0.0) + (p.bet.get() or 0.0) for p in self.opponents() if p.stack.get() is not None]
        if not opp:
            return None
        return min((h.stack.get() or 0.0) + (h.bet.get() or 0.0), max(opp))

    def as_dict(self) -> dict[str, Any]:
        return {
            "game_id": self.game_id,
            "hand_id": self.hand_id,
            "hand_number": self.hand_number,
            "game_type": self.game_type,
            "table_size": self.table_size,
            "blinds": {"sb": self.small_blind, "bb": self.big_blind, "ante": self.ante},
            "hero_seat": self.hero_seat,
            "hero_cards": self.hero_cards.as_dict(lambda v: cards_str(v, " ")),
            "board": self.board.as_dict(lambda v: cards_str(v, " ")),
            "pot": self.pot.as_dict(),
            "pot_including_bets": self.pot_including_bets(),
            "dealer_seat": self.dealer_seat.as_dict(),
            "street": self.street.value,
            "players": [p.as_dict() for p in sorted(self.players.values(), key=lambda p: p.seat)],
            "actions": [a.as_dict() for a in self.actions],
            "available_actions": self.available_actions,
            "to_call": self.to_call(),
            "effective_stack": self.effective_stack(),
            "warnings": list(self.warnings),
            "frame_index": self.frame_index,
        }


POSITIONS_BY_COUNT = {
    2: ["BTN", "BB"],
    3: ["BTN", "SB", "BB"],
    4: ["BTN", "SB", "BB", "CO"],
    5: ["BTN", "SB", "BB", "UTG", "CO"],
    6: ["BTN", "SB", "BB", "UTG", "HJ", "CO"],
    7: ["BTN", "SB", "BB", "UTG", "MP", "HJ", "CO"],
    8: ["BTN", "SB", "BB", "UTG", "UTG+1", "MP", "HJ", "CO"],
    9: ["BTN", "SB", "BB", "UTG", "UTG+1", "MP", "LJ", "HJ", "CO"],
    10: ["BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "MP", "LJ", "HJ", "CO"],
}


def assign_positions(seats: list[int], dealer_seat: int, table_size: int) -> dict[int, str]:
    """Positions clockwise from the button for the seats dealt into the hand."""
    seats = sorted(seats)
    if len(seats) < 2 or dealer_seat is None:
        return {}
    # first seat at or after the dealer seat (clockwise) is the button
    order = [s for s in seats if s >= dealer_seat] + [s for s in seats if s < dealer_seat]
    names = POSITIONS_BY_COUNT.get(len(order), POSITIONS_BY_COUNT[10])
    return {s: names[i] if i < len(names) else f"P{i}" for i, s in enumerate(order)}
