import math

import pytest

from poker_ai.core.cards import parse_cards as p
from poker_ai.poker_math.equity import EquityError, calculate_equity, equity_by_combo, range_vs_range_equity
from poker_ai.poker_math.odds import (break_even_fold_frequency, ev_bet, ev_call, minimum_defense_frequency,
                                      pot_odds)
from poker_ai.poker_math.outs import calculate_outs, detect_draws, improvement_probability
from poker_ai.poker_math.ranges import Range, class_combos, top_percent_classes
from poker_ai.poker_math.texture import board_texture


def hand(s):
    return Range.from_hand(p(s))


def test_known_preflop_matchups():
    r = calculate_equity(p("AsAh"), [hand("KsKh")], iterations=60000, time_limit=5, seed=1)
    assert abs(r.equity - 0.82) < 0.01
    r = calculate_equity(p("AsKd"), [hand("2c2h")], iterations=60000, time_limit=5, seed=2)
    assert abs(r.equity - 0.47) < 0.015


def test_exact_flop_enumeration():
    r = calculate_equity(p("AsKs"), [hand("QhQd")], p("2s7s9h"))
    assert r.method == "exact" and r.samples == 990
    assert math.isclose(r.win + r.tie + r.lose, 1.0)


def test_river_is_deterministic():
    r = calculate_equity(p("AsAd"), [hand("KsKd")], p("2c7h9dJcQs"))
    assert r.equity == 1.0 and r.method == "exact"
    r = calculate_equity(p("AsKd"), [hand("AhKc")], p("2c7h9dJcQs"))
    assert r.tie == 1.0 and r.equity == 0.5


def test_multiway_and_range():
    r = calculate_equity(p("AsAh"), [Range.random()] * 3, iterations=30000, seed=3)
    assert 0.60 < r.equity < 0.68
    r = calculate_equity(p("AsAh"), [Range.parse("KK, QQ")], iterations=30000, seed=3)
    assert 0.79 < r.equity < 0.84


def test_equity_errors():
    with pytest.raises(EquityError):
        calculate_equity(p("AsAh"), [hand("AsKd")])  # conflict -> empty range
    with pytest.raises(EquityError):
        calculate_equity(p("AsAh"), [Range.random()], p("2c3c"))


def test_equity_speed_nfr():
    r = calculate_equity(p("AhKh"), [Range.top(30)], p("2h7hQd"))
    assert r.elapsed < 1.0


def test_range_parsing():
    assert len(Range.parse("AA")) == 6
    assert len(Range.parse("AKs")) == 4
    assert len(Range.parse("AKo")) == 12
    assert len(Range.parse("AK")) == 16
    assert len(Range.parse("TT+")) == 30
    assert len(Range.parse("A2s-A5s")) == 16
    assert len(Range.parse("99-66")) == 24
    assert len(Range.parse("AhKh")) == 1
    assert len(Range.random()) == 1326
    r = Range.parse("QQ+, AKs:0.5")
    assert r.total_weight() == 18 + 2
    assert abs(Range.top(10).percent_of_hands() - 10) < 1.5
    assert "AA" in top_percent_classes(1)
    assert len(class_combos("T9s")) == 4


def test_pot_odds_and_ev():
    assert pot_odds(5, 15) == 0.25
    assert ev_call(0.25, 15, 5) == pytest.approx(0.0)
    assert ev_call(0.5, 15, 5) == pytest.approx(5.0)
    assert break_even_fold_frequency(10, 10) == 0.5
    assert minimum_defense_frequency(10, 10) == 0.5
    # pure bluff with 0 equity is break-even at fold freq = bet/(pot+bet)
    assert ev_bet(0.0, 10, 10, 0.5) == pytest.approx(0.0)


def test_outs():
    o = calculate_outs(p("AhKh"), p("2h7hQd"))
    assert o.count if hasattr(o, "count") else True
    assert len(o.outs) == 15 and "Nut flush draw" in o.draws
    assert o.prob_next_card == pytest.approx(15 / 47)
    assert o.prob_by_river == pytest.approx(1 - math.comb(32, 2) / math.comb(47, 2))
    o = calculate_outs(p("8c9d"), p("6h7s2d"))
    assert "Open-ended straight draw" in o.draws
    assert detect_draws(p("8c9d"), p("6h5s2d")) == ["Gutshot"] or "Gutshot" in detect_draws(p("8c9d"), p("6h5s2d"))
    assert improvement_probability(9, 46, 1) == pytest.approx(9 / 46)


def test_texture():
    t = board_texture(p("Th9h8h"))
    assert t["flush_possible"] and t["straight_possible"] and t["label"].startswith("мокрая")
    assert board_texture(p("Kc7d2s"))["label"] == "сухая"


def test_range_vs_range_and_by_combo():
    e = range_vs_range_equity(Range.parse("AA"), Range.parse("72o"), iterations=3000)
    assert e > 0.8
    per = equity_by_combo(p("AsAd"), Range.parse("KK"), p("2c7h9dJcQs"))
    assert all(v == 1.0 for v in per.values())
