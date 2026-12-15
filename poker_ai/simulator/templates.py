"""Build glyph templates for the simulator profile by rendering every card and digit."""
from __future__ import annotations

from pathlib import Path

from ..core.cards import make_card
from ..vision.cards import CardRecognizer
from ..vision.glyphs import TemplateSet
from ..vision.ocr import TemplateNumberReader
from ..vision.profile import TableProfile, crop
from .layout import default_profile
from .renderer import SimSeat, SimTable, render_table


def build_simulator_profile(directory: str | Path, sizes=((1280, 720), (1920, 1080), (1366, 768), (1600, 900), (2560, 1440))) -> TableProfile:
    prof = default_profile()
    prof.save(directory)
    rec = CardRecognizer(prof, TemplateSet(), TemplateSet())
    digits = TemplateNumberReader(TemplateSet(), prof.text_light_on_dark)
    for size in sizes:
        for r in range(13):
            for s in range(4):
                c1 = make_card(r, s)
                c2 = make_card((r + 1) % 13, (s + 1) % 4)
                t = SimTable(hero_cards=[c1, c2], seats=[SimSeat(0, "Hero", 1234567890.0)], dealer_seat=3)
                if s == 0 or r == 0 or size == sizes[0]:
                    for q in (None, 75):
                        img = render_table(t, size, prof, jpeg_quality=q)
                        rec.learn(img, prof.hero_cards[0], c1)
        img = render_table(SimTable(seats=[SimSeat(0, "Hero", 1234567890.0), SimSeat(1, "X", 9876543210.0)], pot=0),
                           size, prof)
        digits.learn(crop(img, prof.seat(0).stack), "1234567890")
        digits.learn(crop(img, prof.seat(1).stack), "9876543210")
    rec.save()
    digits.t.save(prof.templates_dir / "digits")
    return prof
