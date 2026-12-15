from poker_ai.core.cards import parse_cards as p
from poker_ai.poker_math.ranges import Range
from poker_ai.state.tracker import StateTracker
from poker_ai.strategy.engine import EngineOptions, StrategyEngine, fold_frequency
from poker_ai.strategy.opponents import OpponentModel
from poker_ai.strategy.range_model import estimate_range, keep_top, range_composition

FAST = EngineOptions(iterations=8000, time_limit=0.3, include_range_analysis=False)


def state(hero, board, pot, to_call, stack=100.0):
    t = StateTracker()
    return t.set_manual(hero_cards=p(hero), board=p(board), pot=pot, to_call=to_call, hero_stack=stack,
                        villain_stack=stack, opponents=1, position="BTN", villain_position="BB")


def test_need_input_when_cards_missing():
    t = StateTracker()
    a = StrategyEngine().analyze(t.state)
    assert a.status == "need_input" and "hero_cards" in a.missing
    assert not a.actions  # no math on unconfirmed data


def test_nuts_on_river_bets_and_trash_folds():
    a = StrategyEngine(options=FAST).analyze(state("AhKh", "Qh Jh Th 2c 3d", 20, 0))
    assert a.probabilities["equity"] == 1.0
    assert a.recommendation["action"] in ("bet", "all_in")
    a = StrategyEngine(options=FAST).analyze(state("7c2d", "As Kd 9h", 10, 8))
    assert a.recommendation["action"] == "fold"
    call = next(x for x in a.actions if x["action"] == "call")
    assert call["ev"] < 0


def test_call_ev_matches_formula_and_assumptions_listed():
    a = StrategyEngine(options=FAST).analyze(state("AhKh", "2h7hQd", 10, 5))
    eq = a.probabilities["equity"]
    call = next(x for x in a.actions if x["action"] == "call")
    assert call["required_equity"] == 0.25
    assert abs(call["ev"] - (eq * 1.0 * 20 - 5)) < 1e-6  # hero on BTN is in position: realization 1.0
    assert any("модель" in x for x in a.assumptions)
    assert a.confidence["data_level"] == "высокая"
    for x in a.actions:
        assert "ev" in x and x["notes"]


def test_range_override_and_range_tools():
    eng = StrategyEngine(options=FAST)
    s = state("AsAd", "2c7d9h", 10, 5)
    a = eng.analyze(s, {p_.seat: Range.parse("KK") for p_ in s.opponents()})
    assert a.probabilities["equity"] > 0.9
    r = keep_top(Range.random(), p("AsKd2c"), 0.1)
    assert 0.08 < r.total_weight() / 1326 < 0.13
    comp = range_composition(Range.parse("22+"), p("2c7d9h"))
    assert comp["set"] > 0.1


def test_estimate_range_from_actions():
    acts = [{"street": "preflop", "seat": 3, "type": "raise", "amount": 2.5, "total_bet": 2.5, "seq": 1, "inferred": True}]
    e = estimate_range(3, "CO", acts, {})
    assert 20 < e.range.percent_of_hands() < 36
    acts.append({"street": "preflop", "seat": 3, "type": "raise", "amount": 9, "total_bet": 11, "seq": 3, "inferred": True})
    acts.insert(1, {"street": "preflop", "seat": 0, "type": "raise", "amount": 8, "total_bet": 8, "seq": 2, "inferred": True})
    e = estimate_range(3, "CO", acts, {})
    assert e.range.percent_of_hands() < 4


def test_fold_model():
    assert abs(fold_frequency(1.0) - 0.5) < 1e-9
    assert fold_frequency(0.33) < fold_frequency(1.0) < fold_frequency(3.0)


def test_opponent_model_profile():
    m = OpponentModel()
    for i in range(20):
        acts = [{"street": "preflop", "seat": 1, "type": "call"}, {"street": "flop", "seat": 1, "type": "call"}]
        m.ingest_hand(acts, [{"seat": 1, "name": "fish"}, {"seat": 0, "name": "me", "is_hero": True}])
    st = m.get("fish")
    assert st.vpip == 1.0 and st.profile().key == "calling_station"
