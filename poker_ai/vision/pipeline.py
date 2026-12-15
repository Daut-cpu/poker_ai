"""Computer Vision pipeline: frame -> :class:`TableObservation`."""
from __future__ import annotations

import time
from typing import Optional, Protocol

import numpy as np

from .cards import CardRecognizer, color_fraction, white_fraction
from .glyphs import ink_mask
from .ocr import NumberReader, TemplateNumberReader
from .profile import TableProfile, crop
from .types import CardReading, NumberReading, SeatReading, TableObservation


class CardDetector(Protocol):
    """Optional detector (e.g. YOLO) returning (card, confidence, (x, y, w, h) relative box)."""

    def detect(self, img: np.ndarray) -> list[tuple[int, float, tuple[float, float, float, float]]]: ...


def has_text(img: np.ndarray, min_ink: float = 0.004, light_on_dark: Optional[bool] = None) -> bool:
    """True if the ROI contains glyph-like components (not touching the ROI border)."""
    import cv2
    if img.size == 0:
        return False
    g = img.mean(axis=2) if img.ndim == 3 else img
    if g.std() < 8:
        return False
    m = ink_mask(img, light_on_dark)
    if not min_ink < (m > 0).mean() < 0.6:
        return False
    H, W = m.shape
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if x == 0 or y == 0 or x + w >= W or y + h >= H:
            continue
        if 0.3 * H <= h <= 0.95 * H and w <= 1.5 * h and a >= 6:
            return True
    return False


class VisionPipeline:
    def __init__(self, profile: TableProfile, numbers: NumberReader | None = None,
                 cards: CardRecognizer | None = None, detector: CardDetector | None = None):
        self.profile = profile
        self.cards = cards or CardRecognizer(profile)
        self.numbers = numbers or TemplateNumberReader.from_dir(profile.templates_dir / "digits", profile.text_light_on_dark)
        self.detector = detector

    @property
    def ready(self) -> bool:
        return self.cards.ready

    def _number(self, img: np.ndarray, rect) -> Optional[NumberReading]:
        roi = crop(img, rect)
        if not has_text(roi, light_on_dark=self.profile.text_light_on_dark):
            return None
        return self.numbers.read(roi)

    def process(self, img: np.ndarray) -> TableObservation:
        t0 = time.time()
        p = self.profile
        obs = TableObservation(timestamp=t0)
        if self.detector is not None:
            obs.hero_cards, obs.board = self._from_detector(img)
        else:
            obs.hero_cards = [self.cards.read(img, r) for r in p.hero_cards]
            obs.board = [self.cards.read(img, r) for r in p.board]
        obs.pot = self._number(img, p.pot)
        for lay in p.seats:
            name_roi = crop(img, lay.name)
            occupied = has_text(name_roi, light_on_dark=p.text_light_on_dark)
            stack = self._number(img, lay.stack)
            bet_rd = self._number(img, lay.bet)
            if bet_rd is None:
                bet_rd = NumberReading(0.0, 1.0, "")
            if lay.seat == p.hero_seat:
                has_cards = any(c.present for c in obs.hero_cards)
            else:
                croi = crop(img, lay.cards)
                back = p.card_back_bgr
                has_cards = (color_fraction(croi, back) > 0.2) if back is not None else white_fraction(croi) > 0.3
            droi = crop(img, lay.dealer)
            dealer_conf = min(1.0, color_fraction(droi, p.dealer_bgr) / 0.35) if p.dealer_bgr else 0.0
            obs.seats[lay.seat] = SeatReading(lay.seat, occupied=occupied or stack is not None, has_cards=has_cards,
                                              name=self._name(name_roi) if occupied else "", stack=stack, bet=bet_rd,
                                              dealer_conf=dealer_conf, all_in=bool(stack and stack.value == 0))
        if not obs.board and not obs.hero_cards:
            obs.issues.append("Стол не найден в выбранной области")
        return obs

    def _name(self, roi: np.ndarray) -> str:
        # Player names are only used as keys for opponent statistics; a stable
        # hash of the name image is enough when no text OCR is configured.
        m = ink_mask(roi, self.profile.text_light_on_dark)
        small = (m[:: max(1, m.shape[0] // 6), :: max(1, m.shape[1] // 24)] > 0).astype(np.uint8)
        import hashlib
        return "player_" + hashlib.md5(small.tobytes()).hexdigest()[:6]

    def _from_detector(self, img: np.ndarray) -> tuple[list[CardReading], list[CardReading]]:
        dets = self.detector.detect(img) if self.detector else []

        def inside(box, rect):
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
            return rect[0] <= cx <= rect[0] + rect[2] and rect[1] <= cy <= rect[1] + rect[3]

        hero = [CardReading(False) for _ in self.profile.hero_cards]
        board = [CardReading(False) for _ in self.profile.board]
        for card, conf, box in dets:
            for i, r in enumerate(self.profile.hero_cards):
                if inside(box, r):
                    hero[i] = CardReading(True, card, conf)
            for i, r in enumerate(self.profile.board):
                if inside(box, r):
                    board[i] = CardReading(True, card, conf)
        return hero, board


class YoloCardDetector:
    """Adapter for an Ultralytics YOLO model trained on card corners.

    Class names must be card codes (``"Ah"``, ``"Td"`` ...). Not bundled:
    train it on your own labelled screenshots (``pip install ultralytics``).
    """

    def __init__(self, weights: str, min_conf: float = 0.25):
        from ultralytics import YOLO  # type: ignore
        from ..core.cards import parse_card
        self.model = YOLO(weights)
        self.min_conf = min_conf
        self._parse = parse_card

    def detect(self, img: np.ndarray):
        h, w = img.shape[:2]
        out = []
        for r in self.model(img, verbose=False):
            for b in r.boxes:
                conf = float(b.conf)
                if conf < self.min_conf:
                    continue
                name = r.names[int(b.cls)]
                x0, y0, x1, y1 = (float(v) for v in b.xyxy[0])
                out.append((self._parse(name), conf, (x0 / w, y0 / h, (x1 - x0) / w, (y1 - y0) / h)))
        return out
