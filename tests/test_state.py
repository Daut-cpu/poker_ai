from poker_ai.core.cards import parse_cards as p
from poker_ai.state.models import Status, Street, assign_positions
from poker_ai.state.tracker import StateTracker
from poker_ai.vision.types import CardReading, NumberReading, SeatReading, TableObservation


def obs(hero="", board="", pot=None, bets=None, cards=None, conf=0.99, dealer=0, stacks=None):
    hc = [CardReading(True, c, conf) for c in p(hero)] or [CardReading(False), CardReading(False)]
    bc = [CardReading(True, c, conf) for c in p(board)] + [CardReading(False)] * (5 - len(p(board)))
    seats = {}
    for s in range(3):
        b = (bets or {}).get(s, 0.0)
        seats[s] = SeatReading(s, occupied=True, has_cards=(cards or {}).get(s, True),
                               stack=NumberReading((stacks or {}).get(s, 100.0), 0.99),
                               bet=NumberReading(b, 0.99), dealer_conf=1.0 if s == dealer else 0.0)
    return TableObservation(hero_cards=hc, board=bc, pot=NumberReading(pot, 0.99) if pot is not None else None, seats=seats)


def feed(t, o, n=2):
    for _ in range(n):
        t.update(o)
    return t.state


def test_positions():
    assert assign_positions([0, 1, 2, 3, 4, 5], 2, 6) == {2: "BTN", 3: "SB", 4: "BB", 5: "UTG", 0: "HJ", 1: "CO"}
    assert assign_positions([0, 3], 3, 6) == {3: "BTN", 0: "BB"}


def test_requires_stable_frames_and_confidence():
    t = StateTracker()
    t.update(obs("AhKd"))
    assert t.state.hero_cards.get() is None  # one frame is not enough
    t.update(obs("AhKd"))
    assert t.state.hero_cards.get() == p("AhKd")
    t2 = StateTracker()
    feed(t2, obs("AhKd", conf=0.6))
    assert t2.state.hero_cards.status == Status.UNCERTAIN
    assert t2.state.hero_cards.get() is None  # not usable in math
    assert any("уверенност" in w for w in t2.state.warnings)


def test_streets_actions_and_new_hand():
    t = StateTracker(hero_seat=0)
    events = []
    t.on(lambda k, d: events.append(k))
    feed(t, obs("AhKd", pot=0, bets={1: 0.5, 2: 1.0}))
    feed(t, obs("AhKd", pot=0, bets={0: 3.0, 1: 0.5, 2: 1.0}))
    feed(t, obs("AhKd", pot=0, bets={0: 3.0, 1: 0.5, 2: 3.0}, cards={1: False}))
    s = feed(t, obs("AhKd", "2c7d9h", pot=6.5))
    assert s.street == Street.FLOP
    types = [(a.seat, a.type.value) for a in s.actions]
    assert (1, "post_sb") in types and (2, "post_bb") in types and (0, "raise") in types
    assert (2, "call") in types and (1, "fold") in types
    # no double counting when the same frame repeats
    n = len(s.actions)
    feed(t, obs("AhKd", "2c7d9h", pot=6.5), n=5)
    assert len(t.state.actions) == n
    feed(t, obs("AhKd", "2c7d9h", pot=6.5, bets={2: 4.0}))
    assert t.state.actions[-1].type.value == "bet"
    # turn with no further bets: checks recorded on the street that closed without a bet
    feed(t, obs("AhKd", "2c7d9hJs", pot=14.5))
    feed(t, obs("AhKd", "2c7d9hJsQs", pot=14.5))
    assert any(a.street == Street.TURN and a.type.value == "check" for a in t.state.actions)
    # new hand
    feed(t, obs("5c5d", pot=0, dealer=1))
    assert t.state.hand_number == 1 and t.state.street == Street.PREFLOP
    assert len(t.history) == 1 and "new_hand" in events and "street" in events


def test_contradiction_detected():
    t = StateTracker()
    feed(t, obs("AhKd", "2c7d9h"))
    feed(t, obs("AhKd", "2c7d8h"))
    assert any("Противоречие" in w for w in t.state.warnings)
    assert t.state.board.get() == p("2c7d9h")


def test_lost_frame_keeps_state():
    t = StateTracker()
    feed(t, obs("AhKd", "2c7d9h"))
    t.update(TableObservation(frame_ok=False))
    assert t.state.board.get() == p("2c7d9h")
    assert any("Потеря изображения" in w for w in t.state.warnings)


def test_manual_input_priority():
    t = StateTracker()
    feed(t, obs("AhKd", conf=0.5))
    t.set_manual(hero_cards=p("QsQd"), board=p("2c7d9h"), pot=10, to_call=5, opponents=1)
    s = t.state
    assert s.hero_cards.status == Status.USER and s.hero_cards.get() == p("QsQd")
    assert s.to_call() == 5 and s.pot_including_bets() == 15
