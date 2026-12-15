"""Number recognition (stacks, bets, pot).

Default backend: digit templates learned for the table skin (fast, offline).
Optional backend: PaddleOCR, used if installed and enabled.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, Protocol

import cv2
import numpy as np

from .glyphs import TemplateSet, confidence_from, ink_mask, normalize_glyph
from .types import NumberReading

NUMBER_CHARS = "0123456789.,"


class NumberReader(Protocol):
    def read(self, img: np.ndarray) -> Optional[NumberReading]: ...


def parse_amount(text: str) -> Optional[float]:
    t = text.strip().replace(" ", "").replace(" ", "")
    t = re.sub(r"^[^\d]+", "", t)
    if not t:
        return None
    mult = 1.0
    if t[-1:].lower() == "k":
        mult, t = 1000.0, t[:-1]
    elif t[-1:].upper() == "M":
        mult, t = 1e6, t[:-1]
    if t.count(",") and t.count("."):
        t = t.replace(",", "")
    elif t.count(",") == 1 and len(t.split(",")[1]) <= 2:
        t = t.replace(",", ".")
    else:
        t = t.replace(",", "")
    try:
        return float(t) * mult
    except ValueError:
        return None


def segment(mask: np.ndarray, min_h_frac: float = 0.25) -> list[tuple[int, int, int, int]]:
    """Connected components of a text line, left to right (x, y, w, h)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = [tuple(int(v) for v in stats[i, :4]) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 2]
    if not boxes:
        return []
    hmax = max(b[3] for b in boxes)
    # keep digit-height glyphs plus small marks on the baseline (decimal point/comma)
    base = max(b[1] + b[3] for b in boxes)
    out = [b for b in boxes if b[3] >= min_h_frac * hmax or (b[1] + b[3] >= base - 0.25 * hmax and b[3] < 0.4 * hmax)]
    return sorted(out, key=lambda b: b[0])


class TemplateNumberReader:
    def __init__(self, templates: TemplateSet, light_on_dark: Optional[bool] = None):
        self.t = templates
        self.light_on_dark = light_on_dark

    @classmethod
    def from_dir(cls, directory: Path, light_on_dark: Optional[bool] = None) -> "TemplateNumberReader":
        return cls(TemplateSet.load(directory), light_on_dark)

    def glyphs(self, img: np.ndarray) -> tuple[list[tuple[str, np.ndarray, tuple]], np.ndarray]:
        mask = ink_mask(img, self.light_on_dark)
        boxes = segment(mask)
        out = []
        hmax = max((b[3] for b in boxes), default=0)
        for b in boxes:
            x, y, w, h = b
            g = mask[y:y + h, x:x + w]
            kind = "dot" if h < 0.4 * hmax else "glyph"
            out.append((kind, normalize_glyph(g), b))
        return out, mask

    def read(self, img: np.ndarray) -> Optional[NumberReading]:
        if img is None or img.size == 0 or not self.t:
            return None
        glyphs, _ = self.glyphs(img)
        if not glyphs:
            return None
        text, confs = "", []
        for kind, g, _ in glyphs:
            if kind == "dot":
                text += "."
                continue
            lbl, score, margin = self.t.match(g)
            if lbl is None:
                return NumberReading(None, 0.0, text)
            text += lbl
            confs.append(confidence_from(score, margin))
        text = text.strip(".")
        value = parse_amount(text)
        conf = min(confs) if confs else 0.0
        if value is None:
            conf = 0.0
        return NumberReading(value, conf, text)

    def learn(self, img: np.ndarray, text: str) -> bool:
        glyphs, _ = self.glyphs(img)
        chars = [c for c in text if c.isdigit()]
        big = [(g) for kind, g, _ in glyphs if kind == "glyph"]
        if len(big) != len(chars):
            return False
        for ch, g in zip(chars, big):
            if g is not None:
                self.t.add(ch, g)
        return True


class PaddleNumberReader:
    """Optional PaddleOCR backend (``pip install paddleocr``)."""

    def __init__(self):
        from paddleocr import PaddleOCR  # type: ignore
        self.ocr = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)

    def read(self, img: np.ndarray) -> Optional[NumberReading]:
        res = self.ocr.ocr(img, cls=False)
        if not res or not res[0]:
            return None
        text, conf = res[0][0][1]
        return NumberReading(parse_amount(text), float(conf), text)
