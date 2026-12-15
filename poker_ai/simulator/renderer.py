"""Synthetic poker-table renderer.

Produces realistic-looking table screenshots for a known game state - used to
test the whole Computer Vision -> Game State -> Math chain (spec stage 7:
"testing on a simulator") and for the offline demo.
"""
from __future__ import annotations

import io
import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from ..core.cards import RANKS, SUITS, rank_of, suit_of
from ..vision.profile import Rect, TableProfile
from .layout import default_profile

# The bundled font comes first: the simulator profile's glyph templates were
# built with it, so the simulator renders identically on Linux, macOS and Windows.
FONT_CANDIDATES = [
    str(Path(__file__).parent / "fonts" / "DejaVuSans-Bold.ttf"),
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "DejaVuSans-Bold.ttf",
]


@lru_cache(maxsize=64)
def font(size: int) -> ImageFont.ImageFont:
    for p in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


@dataclass
class SimSeat:
    seat: int
    name: str
    stack: float
    bet: float = 0.0
    has_cards: bool = True
    occupied: bool = True


@dataclass
class SimTable:
    hero_cards: list[int] = field(default_factory=list)
    board: list[int] = field(default_factory=list)
    pot: float = 0.0
    seats: list[SimSeat] = field(default_factory=list)
    dealer_seat: int = 0


def _fmt(v: float) -> str:
    return f"{v:g}" if v != int(v) else str(int(v))


def _box(rect: Rect, W: int, H: int) -> tuple[int, int, int, int]:
    x, y, w, h = rect
    return int(x * W), int(y * H), int((x + w) * W), int((y + h) * H)


def draw_suit(d: ImageDraw.ImageDraw, suit: str, cx: float, cy: float, size: float, color) -> None:
    s = size / 2
    if suit == "d":
        d.polygon([(cx, cy - s), (cx + s * 0.75, cy), (cx, cy + s), (cx - s * 0.75, cy)], fill=color)
    elif suit == "h":
        r = s * 0.52
        d.ellipse([cx - 2 * r + r * 0.05, cy - s * 0.75, cx + r * 0.05, cy - s * 0.75 + 2 * r], fill=color)
        d.ellipse([cx - r * 0.05, cy - s * 0.75, cx + 2 * r - r * 0.05, cy - s * 0.75 + 2 * r], fill=color)
        d.polygon([(cx - 2 * r + r * 0.12, cy - s * 0.75 + r * 1.25), (cx + 2 * r - r * 0.12, cy - s * 0.75 + r * 1.25), (cx, cy + s)], fill=color)
    elif suit == "s":
        r = s * 0.5
        d.polygon([(cx, cy - s), (cx + 2 * r - r * 0.1, cy + r * 0.15), (cx - 2 * r + r * 0.1, cy + r * 0.15)], fill=color)
        d.ellipse([cx - 2 * r + r * 0.05, cy - r * 0.6, cx + r * 0.05, cy - r * 0.6 + 2 * r], fill=color)
        d.ellipse([cx - r * 0.05, cy - r * 0.6, cx + 2 * r - r * 0.05, cy - r * 0.6 + 2 * r], fill=color)
        d.polygon([(cx, cy + r * 0.3), (cx + r * 0.55, cy + s), (cx - r * 0.55, cy + s)], fill=color)
    elif suit == "c":
        r = s * 0.42
        d.ellipse([cx - r, cy - s, cx + r, cy - s + 2 * r], fill=color)
        d.ellipse([cx - 2.1 * r, cy - s + 1.5 * r, cx - 0.1 * r, cy - s + 3.5 * r], fill=color)
        d.ellipse([cx + 0.1 * r, cy - s + 1.5 * r, cx + 2.1 * r, cy - s + 3.5 * r], fill=color)
        d.polygon([(cx, cy - s * 0.2), (cx + r * 0.7, cy + s), (cx - r * 0.7, cy + s)], fill=color)


SUIT_COLORS = {"h": (200, 20, 30), "d": (200, 20, 30), "s": (15, 15, 15), "c": (15, 15, 15)}


def draw_card(img: Image.Image, box: tuple[int, int, int, int], card: int, profile: TableProfile) -> None:
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    d.rounded_rectangle(box, radius=max(2, w // 10), fill=(250, 250, 250), outline=(120, 120, 120), width=1)
    r, s = RANKS[rank_of(card)], SUITS[suit_of(card)]
    color = SUIT_COLORS[s]
    rx, ry, rw, rh = profile.rank_box
    txt = "10" if r == "T" else r
    f = font(max(8, int(rh * h * 0.95)))
    bbox = d.textbbox((0, 0), txt, font=f)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    if tw > rw * w * 0.98:
        f = font(max(8, int(rh * h * 0.95 * rw * w * 0.98 / tw)))
        bbox = d.textbbox((0, 0), txt, font=f)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = x0 + rx * w + (rw * w - tw) / 2 - bbox[0]
    ty = y0 + ry * h + (rh * h - th) / 2 - bbox[1]
    d.text((tx, ty), txt, font=f, fill=color)
    sx, sy, sw, sh = profile.suit_box
    draw_suit(d, s, x0 + (sx + sw / 2) * w, y0 + (sy + sh / 2) * h, min(sw * w, sh * h) * 0.8, color)
    draw_suit(d, s, x0 + 0.72 * w, y0 + 0.75 * h, min(w, h) * 0.38, color)


def draw_back(img: Image.Image, box, color_bgr) -> None:
    d = ImageDraw.Draw(img)
    rgb = tuple(reversed(color_bgr))
    d.rounded_rectangle(box, radius=3, fill=rgb, outline=(230, 230, 230), width=1)


def draw_text_box(img: Image.Image, rect: Rect, text: str, W: int, H: int, bg=(35, 35, 40), fg=(245, 245, 245)) -> None:
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = _box(rect, W, H)
    d.rounded_rectangle((x0, y0, x1, y1), radius=4, fill=bg)
    if not text:
        return
    f = font(max(8, int((y1 - y0) * 0.68)))
    bb = d.textbbox((0, 0), text, font=f)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text((x0 + (x1 - x0 - tw) / 2 - bb[0], y0 + (y1 - y0 - th) / 2 - bb[1]), text, font=f, fill=fg)


def render_table(table: SimTable, size: tuple[int, int] = (1280, 720), profile: TableProfile | None = None,
                 noise: float = 0.0, jpeg_quality: Optional[int] = None, blur: float = 0.0, seed: int = 0) -> np.ndarray:
    """Render a table and return a BGR ``numpy`` image."""
    p = profile or default_profile()
    W, H = size
    img = Image.new("RGB", size, (24, 28, 34))
    d = ImageDraw.Draw(img)
    d.ellipse((int(0.08 * W), int(0.14 * H), int(0.92 * W), int(0.80 * H)), fill=(30, 105, 60), outline=(90, 60, 30), width=max(3, W // 120))
    # pot
    if table.pot > 0:
        draw_text_box(img, p.pot, _fmt(table.pot), W, H, bg=(20, 70, 40))
    # board
    for i, c in enumerate(table.board):
        draw_card(img, _box(p.board[i], W, H), c, p)
    for st in table.seats:
        lay = p.seat(st.seat)
        if lay is None or not st.occupied:
            continue
        draw_text_box(img, lay.name, st.name, W, H, bg=(55, 55, 65))
        draw_text_box(img, lay.stack, _fmt(st.stack) if st.stack > 0 else "", W, H)
        if st.bet > 0:
            draw_text_box(img, lay.bet, _fmt(st.bet), W, H, bg=(15, 15, 15), fg=(255, 230, 120))
        if st.seat == table.dealer_seat:
            x0, y0, x1, y1 = _box(lay.dealer, W, H)
            r = min(x1 - x0, y1 - y0) // 2
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(240, 240, 240), outline=(60, 60, 60))
            f = font(max(6, int(r * 1.2)))
            bb = d.textbbox((0, 0), "D", font=f)
            d.text((cx - (bb[2] - bb[0]) / 2 - bb[0], cy - (bb[3] - bb[1]) / 2 - bb[1]), "D", font=f, fill=(20, 20, 20))
        if st.seat == p.hero_seat:
            for i, c in enumerate(table.hero_cards):
                draw_card(img, _box(p.hero_cards[i], W, H), c, p)
        elif st.has_cards:
            x0, y0, x1, y1 = _box(lay.cards, W, H)
            mid = (x0 + x1) // 2
            draw_back(img, (x0, y0, mid + 2, y1), p.card_back_bgr or (160, 60, 30))
            draw_back(img, (mid - 2 + (x1 - x0) // 6, y0, x1, y1), p.card_back_bgr or (160, 60, 30))
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img)[:, :, ::-1].copy()
    if noise > 0:
        rng = np.random.default_rng(seed)
        arr = np.clip(arr.astype(np.int16) + rng.normal(0, noise, arr.shape).astype(np.int16), 0, 255).astype(np.uint8)
    if jpeg_quality:
        buf = io.BytesIO()
        Image.fromarray(arr[:, :, ::-1]).save(buf, format="JPEG", quality=jpeg_quality)
        arr = np.asarray(Image.open(io.BytesIO(buf.getvalue())))[:, :, ::-1].copy()
    return arr


NAMES = ["Hero", "Alice", "Bob", "Carol", "Dave", "Eve"]


def random_table(rnd: random.Random, street_cards: int | None = None) -> SimTable:
    deck = list(range(52))
    rnd.shuffle(deck)
    n_board = street_cards if street_cards is not None else rnd.choice([0, 3, 4, 5])
    hero = [deck.pop(), deck.pop()]
    board = [deck.pop() for _ in range(n_board)]
    seats = []
    for i in range(6):
        occ = i == 0 or rnd.random() > 0.15
        seats.append(SimSeat(i, NAMES[i], float(rnd.choice([rnd.randint(5, 300), round(rnd.uniform(1, 99), 1)])),
                             bet=float(rnd.choice([0, 0, 1, 2.5, rnd.randint(1, 60)])), has_cards=rnd.random() > 0.3,
                             occupied=occ))
    dealer = rnd.choice([s.seat for s in seats if s.occupied])
    return SimTable(hero, board, float(rnd.randint(0, 400)), seats, dealer_seat=dealer)
