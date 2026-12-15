"""Default 6-max layout used by the built-in table simulator (and as a starting
point for profiles of real poker clients)."""
from __future__ import annotations

from ..vision.profile import SeatLayout, TableProfile

SEAT_CENTERS = {0: (0.5, 0.82), 1: (0.15, 0.68), 2: (0.15, 0.25), 3: (0.5, 0.10), 4: (0.85, 0.25), 5: (0.85, 0.68)}
CARD_W, CARD_H = 0.055, 0.13


def _seat(seat: int) -> SeatLayout:
    cx, cy = SEAT_CENTERS[seat]
    name = (cx - 0.07, cy - 0.02, 0.14, 0.04)
    stack = (cx - 0.07, cy + 0.025, 0.14, 0.045)
    if seat == 0:
        bet = (0.455, 0.555, 0.09, 0.04)
        cards = (0.44, 0.62, 0.12, CARD_H)
    else:
        bx, by = cx + (0.5 - cx) * 0.38, cy + (0.45 - cy) * 0.42
        bet = (bx - 0.045, by - 0.02, 0.09, 0.04)
        cards = (cx + 0.075, cy - 0.02, 0.05, 0.09)
    dealer = (cx - 0.115, cy, 0.035, 0.06)
    return SeatLayout(seat, name, stack, bet, cards, dealer)


def default_profile() -> TableProfile:
    hero_cards = [(0.44, 0.62, CARD_W, CARD_H), (0.505, 0.62, CARD_W, CARD_H)]
    board = [(0.335 + i * 0.068, 0.36, 0.06, CARD_H + 0.01) for i in range(5)]
    return TableProfile(
        name="simulator_6max",
        hero_seat=0,
        hero_cards=hero_cards,
        board=board,
        pot=(0.45, 0.285, 0.10, 0.045),
        seats=[_seat(i) for i in range(6)],
        card_back_bgr=(160, 60, 30),
        dealer_bgr=(240, 240, 240),
        text_light_on_dark=True,
    )
