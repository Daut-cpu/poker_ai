"""Structured output of the computer-vision layer for one frame."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class CardReading:
    present: bool                 # a card (face up) is in the slot
    card: Optional[int] = None    # recognised card, None if unreadable
    confidence: float = 0.0
    rank_conf: float = 0.0
    suit_conf: float = 0.0
    face_down: bool = False

    def as_dict(self) -> dict:
        from ..core.cards import card_str
        return {"present": self.present, "card": card_str(self.card) if self.card is not None else None,
                "confidence": round(self.confidence, 4), "face_down": self.face_down}


@dataclass
class NumberReading:
    value: Optional[float]
    confidence: float
    text: str = ""

    def as_dict(self) -> dict:
        return {"value": self.value, "confidence": round(self.confidence, 4), "text": self.text}


@dataclass
class SeatReading:
    seat: int
    occupied: bool = False
    has_cards: bool = False
    name: str = ""
    stack: Optional[NumberReading] = None
    bet: Optional[NumberReading] = None
    dealer_conf: float = 0.0
    action_text: str = ""
    all_in: bool = False

    def as_dict(self) -> dict:
        return {"seat": self.seat, "occupied": self.occupied, "has_cards": self.has_cards, "name": self.name,
                "stack": self.stack.as_dict() if self.stack else None, "bet": self.bet.as_dict() if self.bet else None,
                "dealer_conf": round(self.dealer_conf, 3), "action_text": self.action_text}


@dataclass
class TableObservation:
    hero_cards: list[CardReading] = field(default_factory=list)
    board: list[CardReading] = field(default_factory=list)
    pot: Optional[NumberReading] = None
    seats: dict[int, SeatReading] = field(default_factory=dict)
    frame_ok: bool = True
    quality: float = 1.0
    issues: list[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)
    hero_to_act: Optional[bool] = None

    def as_dict(self) -> dict:
        return {"hero_cards": [c.as_dict() for c in self.hero_cards], "board": [c.as_dict() for c in self.board],
                "pot": self.pot.as_dict() if self.pot else None,
                "seats": {k: v.as_dict() for k, v in self.seats.items()},
                "frame_ok": self.frame_ok, "quality": round(self.quality, 3), "issues": self.issues}
