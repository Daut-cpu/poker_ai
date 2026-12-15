from fastapi.testclient import TestClient

from poker_ai.app.session import AssistantSession
from poker_ai.chat.intents import parse_intent
from poker_ai.server.app import create_app

SPEC_QUESTIONS = {
    "Что происходит сейчас?": "situation",
    "Какая вероятность победы?": "equity",
    "Почему ты рекомендуешь это решение?": "why",
    "Что будет, если я сделаю Call?": "what_if",
    "Как изменится ситуация после Raise?": "what_if",
    "Какая вероятность, что у соперника сет?": "villain_holding",
    "Сравни Fold, Call и Raise.": "compare",
    "Какие карты могут улучшить мою руку?": "outs",
    "Как изменится Equity на River?": "next_card",
}


def test_spec_questions_intents():
    for q, want in SPEC_QUESTIONS.items():
        assert parse_intent(q).name == want, q


def test_chat_flow():
    s = AssistantSession()
    r = s.chat.ask("Какая вероятность победы?")
    assert "Недостаточно" in r["text"]  # never guesses missing cards
    s.chat.ask("мои карты Ah Kh")
    s.chat.ask("борд 2h 7h Qd")
    r = s.chat.ask("банк 10 колл 5")
    assert "Сравнение действий" in r["text"]
    for q in SPEC_QUESTIONS:
        r = s.chat.ask(q)
        assert r["text"] and "Не понял" not in r["text"], q
    r = s.chat.ask("Какая вероятность, что у соперника сет?")
    assert "модели" in r["text"] and "не факт" in r["text"]
    assert len(s.chat.hand_messages()) >= 20


def test_api():
    c = TestClient(create_app(AssistantSession()))
    assert c.get("/").status_code == 200
    r = c.post("/api/manual", json={"hero_cards": "Ah Kh", "board": "2h 7h Qd", "pot": 10, "to_call": 5, "opponents": 1})
    assert r.status_code == 200 and r.json()["analysis"]["status"] == "ok"
    assert c.post("/api/manual", json={"hero_cards": "Ah"}).status_code == 400
    r = c.post("/api/chat", json={"text": "Сравни Fold, Call и Raise"})
    assert "Fold" in r.json()["text"]
    r = c.post("/api/equity", json={"hero": "AsAh", "villains": ["KsKh"]})
    assert 0.79 < r.json()["equity"] < 0.85
    r = c.post("/api/demo/step")
    assert r.status_code == 200
    assert c.get("/api/frame.jpg").status_code == 200
    assert c.get("/api/state").status_code == 200
