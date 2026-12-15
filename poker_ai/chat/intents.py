"""Rule-based natural-language understanding (Russian + English) for the chat.

It covers the spec's example questions without any external service; the
optional LLM layer (``llm.py``) handles free-form wording on top of it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

from ..core.cards import CardParseError, parse_cards

ACTION_WORDS = {
    "fold": ["fold", "фолд", "сброс", "сбросить", "пас", "выкин"],
    "check": ["check", "чек"],
    "call": ["call", "колл", "кол ", "уравня", "заколл"],
    "bet": ["bet", "бет", "став", "поставить"],
    "raise": ["raise", "рейз", "повыс", "повыш"],
    "all_in": ["all-in", "all in", "allin", "олл-ин", "олл ин", "оллин", "ва-банк", "пуш", "шов", "push", "shove"],
}

CATEGORY_WORDS = {
    "set": ["сет", "set"],
    "trips": ["трипс", "trips"],
    "two_pair": ["две пары", "двух пар", "two pair"],
    "straight": ["стрит", "straight"],
    "flush": ["флеш", "флэш", "flush"],
    "full_house": ["фулл", "фул-хаус", "фулхаус", "full house", "boat"],
    "quads": ["каре", "quads", "four of a kind"],
    "overpair": ["оверпар", "overpair"],
    "pair": ["пара", "пару", "pair"],
}


@dataclass
class Intent:
    name: str
    actions: list[str] = field(default_factory=list)
    amount: Optional[float] = None
    category: Optional[str] = None
    cards: Optional[list[int]] = None
    board: Optional[list[int]] = None
    number: Optional[float] = None
    street: Optional[str] = None
    raw: str = ""
    extra: dict = field(default_factory=dict)


def _has(t: str, words: list[str]) -> bool:
    return any(w in t for w in words)


def find_actions(t: str) -> list[str]:
    found = []
    for act, words in ACTION_WORDS.items():
        pos = [t.find(w) for w in words if w in t]
        if pos:
            found.append((min(pos), act))
    found.sort()
    out = [a for _, a in found]
    if "all_in" in out and "call" in out and t.find("колл") < 0 and "call" not in t:
        out.remove("call")
    return out


def _number(t: str) -> Optional[float]:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(bb|бб|%|x|х)?", t)
    if not m:
        return None
    return float(m.group(1).replace(",", "."))


def _cards_after(t: str, keywords: list[str]) -> Optional[list[int]]:
    for k in keywords:
        i = t.find(k)
        if i >= 0:
            tail = t[i + len(k):]
            m = re.search(r"((?:(?:10|[2-9tjqka])[cdhs♣♦♥♠]\s*,?\s*){2,5})", tail, re.I)
            if m:
                try:
                    return parse_cards(m.group(1))
                except CardParseError:
                    return None
    return None


def parse_intent(text: str) -> Intent:
    raw = text.strip()
    t = " " + raw.lower().replace("ё", "е") + " "
    # ---- corrections / manual input
    hero = _cards_after(t, ["мои карты", "у меня", "my cards", "hero", "карты hero", "рука"])
    board = _cards_after(t, ["борд", "board", "флоп", "flop", "на столе"])
    if hero or board:
        if _has(t, ["мои карты", "my cards", "у меня", "борд", "board", "на столе", "hero", "рука", "флоп", "flop"]) and \
                not _has(t, ["?", "вероятн", "шанс", "equity", "эквити"]):
            return Intent("set_cards", cards=hero, board=board, raw=raw)
    m = re.search(r"(?:банк|pot)\s*[:=]?\s*(\d+(?:[.,]\d+)?)", t)
    m2 = re.search(r"(?:колл|call|to call|ставка соперника|соперник поставил|bet)\s*[:=]?\s*(\d+(?:[.,]\d+)?)", t)
    if m and _has(t, ["банк", "pot"]) and not _has(t, ["?", "шанс", "сравни"]):
        return Intent("set_numbers", number=float(m.group(1).replace(",", ".")),
                      amount=float(m2.group(1).replace(",", ".")) if m2 else None, raw=raw)

    acts = find_actions(t)
    # ---- fold-frequency what-if
    mf = re.search(r"(?:фолд\w*|сбрасыва\w*|folds?)\D{0,20}(\d+(?:[.,]\d+)?)\s*%", t)
    if mf:
        return Intent("what_if_fold", number=float(mf.group(1).replace(",", ".")) / 100, raw=raw)

    if _has(t, ["сравни", "compare", " vs ", "или "]) and len(acts) >= 2:
        return Intent("compare", actions=acts, raw=raw)
    if _has(t, ["сравни", "compare"]):
        return Intent("compare", actions=acts, raw=raw)

    # ---- opponent holding probability
    if _has(t, ["у соперника", "у оппонента", "opponent", "villain", "у него", "у врага"]) or (
            _has(t, ["вероятн", "шанс", "probab", "chance"]) and _has(t, sum(CATEGORY_WORDS.values(), [])) and not _has(t, ["мне", "моя", "i ", "my "])):
        for cat, words in CATEGORY_WORDS.items():
            if _has(t, words):
                return Intent("villain_holding", category=cat, raw=raw)
        if _has(t, ["диапазон", "range", "что у"]):
            return Intent("ranges", raw=raw)

    if _has(t, ["что будет", "если я", "what if", "what happens", "после", "как изменится ситуация"]) and acts:
        return Intent("what_if", actions=acts[:1], amount=_number(t), raw=raw)

    if _has(t, ["ривер", "river", "терн", "turn", "следующ", "next card", "как изменится equity", "как изменится эквити"]):
        st = "river" if _has(t, ["ривер", "river"]) else "turn" if _has(t, ["терн", "turn"]) else None
        return Intent("next_card", street=st, raw=raw)

    if _has(t, ["аут", "outs", "улучш", "improve", "какие карты", "дро", "draw"]):
        return Intent("outs", raw=raw)
    if _has(t, ["почему", "why", "обоснуй", "объясни", "explain"]):
        return Intent("why", raw=raw)
    if _has(t, ["пот-оддс", "пот оддс", "pot odds", "шансы банка"]):
        return Intent("pot_odds", raw=raw)
    if _has(t, ["ev", "ожидаем", "матожидан"]) and not acts:
        return Intent("compare", raw=raw)
    if _has(t, ["вероятн", "шанс", "equity", "эквити", "выигр", "win", "probab", "chance", "проигр"]):
        return Intent("equity", raw=raw)
    if _has(t, ["что делать", "что мне делать", "рекоменд", "совет", "what should", "recommend", "how to play", "как сыграть"]):
        return Intent("recommend", raw=raw)
    if _has(t, ["диапазон", "range", "ренж"]):
        return Intent("ranges", raw=raw)
    if _has(t, ["что происходит", "ситуац", "situation", "what's going", "what is going", "статус", "state", "где мы"]):
        return Intent("situation", raw=raw)
    if _has(t, ["оппонент", "соперник", "профиль", "статист", "stats", "opponent"]):
        return Intent("opponents", raw=raw)
    if _has(t, ["помощь", "help", "что ты умеешь", "команды"]):
        return Intent("help", raw=raw)
    if acts:
        return Intent("what_if", actions=acts[:1], amount=_number(t), raw=raw)
    return Intent("unknown", raw=raw)
