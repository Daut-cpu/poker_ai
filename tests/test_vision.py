import random
from pathlib import Path

import numpy as np
import pytest

from poker_ai.capture.screen import ArraySource, ChangeDetector, Region, assess_quality
from poker_ai.simulator.renderer import random_table, render_table
from poker_ai.simulator.script import HandScript
from poker_ai.app.session import AssistantSession, DEFAULT_PROFILE
from poker_ai.vision.ocr import parse_amount
from poker_ai.vision.pipeline import VisionPipeline
from poker_ai.vision.profile import TableProfile

PROFILE = TableProfile.load(DEFAULT_PROFILE)


@pytest.fixture(scope="module")
def pipe():
    return VisionPipeline(PROFILE)


def test_card_recognition_accuracy(pipe):
    """Spec: >= 99.5% card accuracy on the agreed test set (simulator, several resolutions, noise, JPEG)."""
    rnd = random.Random(123)
    ok = total = 0
    for i in range(40):
        t = random_table(rnd)
        size = rnd.choice([(1280, 720), (1366, 768), (1600, 900), (1920, 1080)])
        img = render_table(t, size, PROFILE, noise=rnd.choice([0, 5]), jpeg_quality=rnd.choice([None, 80]), seed=i)
        o = pipe.process(img)
        for want, rd in list(zip(t.hero_cards, o.hero_cards)) + list(zip(t.board, o.board)):
            total += 1
            ok += rd.card == want and rd.confidence >= 0.9
        assert sum(c.present for c in o.board) == len(t.board)
    assert ok / total >= 0.995


def test_numbers_dealer_and_seats(pipe):
    rnd = random.Random(5)
    for i in range(10):
        t = random_table(rnd)
        o = pipe.process(render_table(t, (1280, 720), PROFILE))
        if t.pot:
            assert o.pot.value == t.pot
        for st in t.seats:
            r = o.seats[st.seat]
            assert r.occupied == st.occupied
            if st.occupied:
                assert r.stack.value == st.stack and r.bet.value == st.bet
                assert (r.dealer_conf > 0.6) == (st.seat == t.dealer_seat)


def test_quality_and_change_detection():
    black = np.zeros((720, 1280, 3), np.uint8)
    q = assess_quality(black)
    assert not q.ok and q.issues
    assert not assess_quality(None).ok
    img = render_table(random_table(random.Random(1)), (1280, 720), PROFILE)
    assert assess_quality(img).ok
    d = ChangeDetector()
    assert d.changed(img) and not d.changed(img.copy())


def test_region_persistence(tmp_path: Path):
    r = Region(2, 10, 20, 800, 600)
    r.save(tmp_path / "r.json")
    assert Region.load(tmp_path / "r.json") == r


def test_parse_amount():
    assert parse_amount("1,234.5") == 1234.5
    assert parse_amount("12,5") == 12.5
    assert parse_amount("$3.2k") == 3200
    assert parse_amount("") is None


def test_end_to_end_simulated_hand():
    sess = AssistantSession()
    script = HandScript(seed=11)
    for snap in script.hand():
        img = render_table(snap, (1600, 900), sess.profile)
        sess.process_frame(img)
        sess.process_frame(img)
    st = sess.tracker.state
    assert st.street.value == "river"
    assert [a.type.value for a in st.actions[:2]] == ["post_sb", "post_bb"]
    assert st.hero_cards.get() == snap.hero_cards and st.board.get() == snap.board
    assert st.pot.get() == snap.pot
    a = sess.analyze_now()
    assert a["status"] == "ok" and a["actions"]
