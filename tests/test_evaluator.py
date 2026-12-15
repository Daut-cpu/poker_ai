import random
from itertools import combinations

from poker_ai.core.cards import parse_cards as p, cards_str, parse_card, card_str
from poker_ai.poker_math.evaluator import HandCategory, category_of, evaluate, describe


def cat(s):
    return category_of(evaluate(p(s)))


def test_parse_roundtrip():
    for c in range(52):
        assert parse_card(card_str(c)) == c
    assert p("A♥ K♦") == p("AhKd") == p("ah, kd")
    assert p("10h") == p("Th")


def test_categories():
    assert cat("AhKhQhJhTh") == HandCategory.ROYAL_FLUSH
    assert cat("9h8h7h6h5h2c3d") == HandCategory.STRAIGHT_FLUSH
    assert cat("Ah2h3h4h5h") == HandCategory.STRAIGHT_FLUSH  # steel wheel
    assert cat("7s7d7c7h2d") == HandCategory.FOUR_OF_A_KIND
    assert cat("KsKdKc2h2d") == HandCategory.FULL_HOUSE
    assert cat("KsKdKc2h2d2c9s") == HandCategory.FULL_HOUSE
    assert cat("Ah9h7h4h2h") == HandCategory.FLUSH
    assert cat("As2d3c4h5s") == HandCategory.STRAIGHT
    assert cat("9s9d9c4h2d") == HandCategory.THREE_OF_A_KIND
    assert cat("9s9d4c4h2d") == HandCategory.TWO_PAIR
    assert cat("9s9d4c3h2d") == HandCategory.ONE_PAIR
    assert cat("As9d4c3h2d") == HandCategory.HIGH_CARD


def test_ordering_and_kickers():
    assert evaluate(p("AsAd KcQh2d")) > evaluate(p("AhAc KdJh2s"))
    assert evaluate(p("2s3d4c5h6d")) > evaluate(p("As2d3c4h5s"))  # 6-high beats wheel
    assert evaluate(p("KsKd 2c2h 3d")) > evaluate(p("QsQd JcJh Ad"))
    # three pairs: best two + best kicker
    assert evaluate(p("AsAd KcKh 2d2c Qh")) == evaluate(p("AsAd KcKh Qh"))
    assert evaluate(p("AhKhQhJh9h 8h 7h")) == evaluate(p("AhKhQhJh9h"))


def _brute(cards):
    return max(evaluate(list(c)) for c in combinations(cards, 5))


def test_seven_card_equals_best_of_five():
    rnd = random.Random(1)
    for _ in range(1500):
        cards = rnd.sample(range(52), 7)
        assert evaluate(cards) == _brute(cards)


def test_category_frequencies_5card():
    # exact 5-card frequencies over a random sample are close to theory
    rnd = random.Random(2)
    n = 60000
    flush = sum(category_of(evaluate(rnd.sample(range(52), 5))) == HandCategory.FLUSH for _ in range(n))
    assert abs(flush / n - 0.001965) < 0.0012


def test_describe():
    assert "Флеш" in describe(evaluate(p("Ah9h7h4h2h")))
