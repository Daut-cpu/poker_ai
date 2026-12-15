"""Board texture analysis."""
from __future__ import annotations

from typing import Sequence

from ..core.cards import RANKS, rank_of, suit_of


def board_texture(board: Sequence[int]) -> dict:
    if not board:
        return {"description": "Префлоп: борда нет"}
    ranks = sorted((rank_of(c) for c in board), reverse=True)
    suits = [suit_of(c) for c in board]
    max_suit = max(suits.count(s) for s in set(suits))
    paired = len(set(ranks)) < len(ranks)
    trips = any(ranks.count(r) >= 3 for r in ranks)
    uniq = sorted(set(ranks))
    if 12 in uniq:
        uniq = [-1] + uniq
    # connectedness: max number of distinct ranks within any 5-rank window
    conn = max(sum(1 for r in uniq if lo <= r <= lo + 4) for lo in range(-1, 9))
    if len(board) >= 3:
        suit_txt = {1: "радуга", 2: "две масти", 3: "монотонный"}.get(max_suit, "4+ одной масти") if len(board) == 3 else (
            "возможен флеш" if max_suit >= 3 else ("флеш-дро" if max_suit == 2 else "радуга"))
    else:
        suit_txt = ""
    straight_possible = conn >= 3
    wetness = 0
    wetness += {1: 0, 2: 1, 3: 3}.get(min(max_suit, 3), 3)
    wetness += {1: 0, 2: 1, 3: 3}.get(min(conn, 3), 3) + (1 if conn >= 4 else 0)
    wetness -= 1 if paired else 0
    label = "сухая" if wetness <= 1 else ("средняя" if wetness <= 3 else "мокрая (много дро)")
    high = RANKS[ranks[0]]
    desc = f"{label}; старшая {high}; {suit_txt}" + ("; спаренная" if paired else "") + ("; возможен стрит" if straight_possible else "")
    return {
        "high_card": high,
        "paired": paired,
        "trips_on_board": trips,
        "max_same_suit": max_suit,
        "flush_possible": max_suit >= 3,
        "straight_possible": straight_possible,
        "connectedness": conn,
        "wetness": wetness,
        "label": label,
        "description": desc,
    }
