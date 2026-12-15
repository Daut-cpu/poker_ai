"""Glyph extraction and template matching shared by card and number recognition."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np

GLYPH_SIZE = (32, 40)  # w, h


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def ink_mask(img: np.ndarray, light_on_dark: Optional[bool] = None) -> np.ndarray:
    """Binary mask (uint8 0/255) of 'ink' pixels, using Otsu thresholding.

    Polarity: ink is the minority class unless ``light_on_dark`` is given.
    """
    g = to_gray(img)
    if g.size == 0:
        return g
    if int(g.max()) - int(g.min()) < 25:
        return np.zeros_like(g)
    _, th = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if light_on_dark is None:
        light_on_dark = (th > 0).mean() < 0.5
    return th if light_on_dark else cv2.bitwise_not(th)


def normalize_glyph(mask: np.ndarray, size: tuple[int, int] = GLYPH_SIZE) -> Optional[np.ndarray]:
    """Crop to the ink bounding box and scale to ``size`` keeping aspect ratio."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 4:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    tw, th = size
    s = min(tw / w, th / h)
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    r = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.zeros((th, tw), np.float32)
    ox, oy = (tw - nw) // 2, (th - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = r.astype(np.float32) / 255.0
    return out


def largest_component(mask: np.ndarray, min_area: int = 4) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    out[labels == idx] = 255
    return out


def main_glyph(mask: np.ndarray) -> np.ndarray:
    """Keep components that overlap the main component's row band (e.g. the '10' glyph pair)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = 1 + int(np.argmax(areas))
    y0, h0 = stats[big, cv2.CC_STAT_TOP], stats[big, cv2.CC_STAT_HEIGHT]
    out = np.zeros_like(mask)
    for i in range(1, n):
        y, h, a = stats[i, cv2.CC_STAT_TOP], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        overlap = min(y + h, y0 + h0) - max(y, y0)
        if a >= max(4, 0.15 * areas.max()) and overlap > 0.5 * min(h, h0):
            out[labels == i] = 255
    return out


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation in [-1, 1]."""
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


class TemplateSet:
    """label -> list of normalised glyph templates."""

    def __init__(self):
        self.templates: dict[str, list[np.ndarray]] = {}

    def add(self, label: str, glyph: np.ndarray) -> None:
        self.templates.setdefault(label, []).append(glyph.astype(np.float32))

    def __bool__(self) -> bool:
        return bool(self.templates)

    def match(self, glyph: Optional[np.ndarray]) -> tuple[Optional[str], float, float]:
        """Return (label, best score, margin to the best *other* label)."""
        if glyph is None or not self.templates:
            return None, 0.0, 0.0
        scores = {lbl: max(similarity(glyph, t) for t in ts) for lbl, ts in self.templates.items()}
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        best_lbl, best = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        return best_lbl, best, best - second

    # persistence: <dir>/<label>__<n>.png
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for lbl, ts in self.templates.items():
            safe = {"." : "dot", ",": "comma", "/": "slash"}.get(lbl, lbl)
            for i, t in enumerate(ts):
                cv2.imwrite(str(directory / f"{safe}__{i}.png"), (t * 255).astype(np.uint8))

    @classmethod
    def load(cls, directory: Path) -> "TemplateSet":
        ts = cls()
        if not directory.exists():
            return ts
        for p in sorted(directory.glob("*.png")):
            lbl = p.stem.split("__")[0]
            lbl = {"dot": ".", "comma": ",", "slash": "/"}.get(lbl, lbl)
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                if img.shape[::-1] != GLYPH_SIZE:
                    img = cv2.resize(img, GLYPH_SIZE)
                ts.add(lbl, img.astype(np.float32) / 255.0)
        return ts


def confidence_from(score: float, margin: float) -> float:
    """Map (similarity, margin) to a [0, 1] confidence used by the state engine."""
    if score <= 0:
        return 0.0
    s = max(0.0, min(1.0, (score - 0.45) / 0.45))     # 0.45 -> 0, 0.9 -> 1
    m = max(0.0, min(1.0, margin / 0.15))             # margin 0.15 -> 1
    return float(round(0.6 * s + 0.4 * m, 4)) if s > 0 else 0.0
