"""Table profile: where things are on the table, in coordinates relative to the
captured region (0..1), so that any resolution of the same layout works.

A profile is a JSON file plus a ``templates/`` folder with rank/suit/digit
glyphs (created with ``poker-ai calibrate`` or ``poker-ai sim-profile``).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

Rect = tuple[float, float, float, float]  # x, y, w, h  (relative)


@dataclass
class SeatLayout:
    seat: int
    name: Rect
    stack: Rect
    bet: Rect
    cards: Rect          # where the opponent's face-down cards (or hero's cards) are shown
    dealer: Rect         # where the dealer button appears for this seat


@dataclass
class TableProfile:
    name: str
    hero_seat: int
    hero_cards: list[Rect]
    board: list[Rect]
    pot: Rect
    seats: list[SeatLayout]
    rank_box: Rect = (0.04, 0.03, 0.42, 0.30)     # inside a card image
    suit_box: Rect = (0.04, 0.33, 0.42, 0.28)
    red_suits: tuple[str, ...] = ("h", "d")        # four-colour decks: override
    card_white_min: float = 0.45                   # share of bright pixels -> face-up card
    card_back_bgr: Optional[tuple[int, int, int]] = None
    dealer_bgr: Optional[tuple[int, int, int]] = None
    text_light_on_dark: Optional[bool] = None      # None = auto
    big_blind: float = 1.0
    small_blind: float = 0.5
    table_size: int = 6
    base_dir: str = ""

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> "TableProfile":
        path = Path(path)
        if path.is_dir():
            path = path / "profile.json"
        data = json.loads(path.read_text())
        data["seats"] = [SeatLayout(**{k: tuple(v) if isinstance(v, list) else v for k, v in s.items()}) for s in data["seats"]]
        for k in ("hero_cards", "board"):
            data[k] = [tuple(r) for r in data[k]]
        for k in ("pot", "rank_box", "suit_box"):
            if k in data:
                data[k] = tuple(data[k])
        for k in ("card_back_bgr", "dealer_bgr", "red_suits"):
            if data.get(k) is not None:
                data[k] = tuple(data[k])
        data["base_dir"] = str(path.parent)
        return cls(**data)

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data.pop("base_dir", None)
        (d / "profile.json").write_text(json.dumps(data, indent=2))
        self.base_dir = str(d)
        return d / "profile.json"

    @property
    def templates_dir(self) -> Path:
        return Path(self.base_dir) / "templates"

    def seat(self, n: int) -> Optional[SeatLayout]:
        return next((s for s in self.seats if s.seat == n), None)


def crop(img, rect: Rect, pad: float = 0.0):
    h, w = img.shape[:2]
    x, y, rw, rh = rect
    x0 = int(round((x - pad * rw) * w))
    y0 = int(round((y - pad * rh) * h))
    x1 = int(round((x + rw * (1 + pad)) * w))
    y1 = int(round((y + rh * (1 + pad)) * h))
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    return img[y0:y1, x0:x1]
