"""Card recognition: presence, rank (template matching) and suit (colour + shape)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..core.cards import RANKS, SUITS, make_card
from .glyphs import TemplateSet, confidence_from, ink_mask, main_glyph, largest_component, normalize_glyph
from .profile import Rect, TableProfile, crop
from .types import CardReading


def white_fraction(img: np.ndarray) -> float:
    if img.size == 0:
        return 0.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return float(((hsv[:, :, 2] > 190) & (hsv[:, :, 1] < 60)).mean())


def color_fraction(img: np.ndarray, bgr: tuple[int, int, int], tol: int = 40) -> float:
    if img.size == 0:
        return 0.0
    d = np.abs(img.astype(np.int16) - np.array(bgr, np.int16)).max(axis=2)
    return float((d < tol).mean())


def is_red(img: np.ndarray, mask: np.ndarray) -> float:
    """Share of ink pixels that are red-ish (hue near 0/180, saturated)."""
    if mask.sum() == 0:
        return 0.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sel = mask > 0
    h, s = hsv[:, :, 0][sel], hsv[:, :, 1][sel]
    red = ((h < 12) | (h > 165)) & (s > 80)
    return float(red.mean())


class CardRecognizer:
    def __init__(self, profile: TableProfile, ranks: TemplateSet | None = None, suits: TemplateSet | None = None):
        self.profile = profile
        tdir = profile.templates_dir
        self.ranks = ranks if ranks is not None else TemplateSet.load(tdir / "ranks")
        self.suits = suits if suits is not None else TemplateSet.load(tdir / "suits")

    @property
    def ready(self) -> bool:
        return bool(self.ranks) and bool(self.suits)

    # -------------------------------------------------------------- glyphs
    def card_glyphs(self, card_img: np.ndarray) -> tuple[Optional[np.ndarray], Optional[np.ndarray], np.ndarray, np.ndarray]:
        rimg = crop(card_img, self.profile.rank_box)
        simg = crop(card_img, self.profile.suit_box)
        rmask = main_glyph(ink_mask(rimg, light_on_dark=False))
        smask = largest_component(ink_mask(simg, light_on_dark=False))
        return normalize_glyph(rmask), normalize_glyph(smask), simg, smask

    def read(self, img: np.ndarray, rect: Rect) -> CardReading:
        card_img = crop(img, rect)
        if card_img.size == 0:
            return CardReading(present=False)
        wf = white_fraction(card_img)
        if wf < self.profile.card_white_min:
            back = self.profile.card_back_bgr
            if back is not None and color_fraction(card_img, back) > 0.3:
                return CardReading(present=True, face_down=True, confidence=1.0)
            return CardReading(present=False, confidence=1.0 - wf)
        rg, sg, simg, smask = self.card_glyphs(card_img)
        r_lbl, r_score, r_margin = self.ranks.match(rg)
        s_lbl, s_score, s_margin = self.suits.match(sg)
        r_conf = confidence_from(r_score, r_margin)
        s_conf = confidence_from(s_score, s_margin)
        # colour cross-check of the suit
        red_share = is_red(simg, smask)
        if s_lbl is not None:
            expect_red = s_lbl in self.profile.red_suits
            if (red_share > 0.5) != expect_red:
                s_conf *= 0.5
            else:
                s_conf = min(1.0, s_conf + 0.05)
        conf = min(r_conf, s_conf)
        if r_lbl is None or s_lbl is None:
            return CardReading(present=True, card=None, confidence=0.0)
        card = make_card(RANKS.index(r_lbl), SUITS.index(s_lbl))
        return CardReading(present=True, card=card if conf > 0.3 else None, confidence=conf, rank_conf=r_conf,
                           suit_conf=s_conf)

    # -------------------------------------------------------------- calibration
    def learn(self, img: np.ndarray, rect: Rect, card: int) -> bool:
        """Add the glyphs of a known card (from a labelled screenshot) to the templates."""
        card_img = crop(img, rect)
        rg, sg, _, _ = self.card_glyphs(card_img)
        if rg is None or sg is None:
            return False
        self.ranks.add(RANKS[card >> 2], rg)
        self.suits.add(SUITS[card & 3], sg)
        return True

    def save(self, directory: Path | None = None) -> None:
        d = directory or self.profile.templates_dir
        self.ranks.save(d / "ranks")
        self.suits.save(d / "suits")
