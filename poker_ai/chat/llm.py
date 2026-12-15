"""Optional LLM layer for the contextual chat, built on the Claude API.

Claude gets the current analysis as JSON and tools that call the local math
engine; it explains and compares, but every number must come from a tool.
Enable with ``ANTHROPIC_API_KEY`` (or ``ant auth login``) and ``--llm``.
"""
from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

from .intents import Intent

if TYPE_CHECKING:
    from .assistant import ChatAssistant

MODEL = os.environ.get("POKER_AI_MODEL", "claude-opus-5-5")

SYSTEM_PROMPT = """Ты — аналитический ассистент по Texas Hold'em No-Limit. Пользователь задаёт вопросы о текущей раздаче.

Правила:
- Все числа (Equity, вероятности, EV, ауты, pot odds) бери только из инструментов или из переданного JSON анализа. Не вычисляй и не придумывай числа сам.
- Карты соперников неизвестны. Диапазоны соперников — модель; никогда не выдавай предположение о картах соперника за факт.
- Если данные помечены как неопределённые (status=need_input, missing) — скажи, чего не хватает, и попроси уточнить (например «мои карты Ah Kd», «борд 2c 7d 9h», «банк 20 колл 5»).
- Ты не управляешь игровым клиентом и не предлагаешь автоматизировать действия.
- Отвечай на языке пользователя, кратко и структурно. Когда уместно, используй разделы: 1) ситуация, 2) математика, 3) сравнение вариантов, 4) объяснение расчёта, 5) риски и допущения, 6) достоверность.
- Учитывай ранее обсуждённое в этой раздаче."""

TOOLS = [
    {
        "name": "get_analysis",
        "description": "Полный анализ текущей раздачи: ситуация, вероятности, EV всех действий, рекомендация, диапазоны, допущения, достоверность.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "what_if",
        "description": "Оценить конкретное действие Hero (fold/check/call/bet/raise/all_in), опционально с размером (raise/bet to). Возвращает EV, фолд-эквити, Equity при колле, продолжения.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["fold", "check", "call", "bet", "raise", "all_in"]},
                "amount": {"type": "number", "description": "Размер ставки/рейза (до какой суммы), если есть"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
    {
        "name": "villain_holding",
        "description": "Вероятность (в модели диапазона), что у соперника определённая категория руки.",
        "input_schema": {
            "type": "object",
            "properties": {"category": {"type": "string", "enum": ["set", "trips", "two_pair", "straight", "flush",
                                                                    "full_house", "quads", "overpair", "pair"]}},
            "required": ["category"],
            "additionalProperties": False,
        },
    },
    {
        "name": "next_card",
        "description": "Как меняется Equity Hero в зависимости от следующей карты борда; ауты.",
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "fold_frequency_what_if",
        "description": "Пересчитать EV агрессивных действий при заданной пользователем вероятности фолда соперника (0..1).",
        "input_schema": {"type": "object", "properties": {"fold_probability": {"type": "number"}},
                         "required": ["fold_probability"], "additionalProperties": False},
    },
]


def _compact(a: dict) -> dict:
    """Drop bulky fields before sending analysis to the model."""
    a = json.loads(json.dumps(a, default=str))
    for v in a.get("ranges", {}).get("villains", []):
        v["notation"] = v["notation"][:200]
    a.get("next_card", {}).pop("by_card", None)
    return a


class ClaudeChat:
    def __init__(self, model: str = MODEL, effort: str = "medium", max_turns: int = 6):
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic()
        self.model = model
        self.effort = effort
        self.max_turns = max_turns
        self.conversations: dict[str, list[dict]] = {}  # hand_id -> messages

    def _run_tool(self, name: str, args: dict, chat: "ChatAssistant") -> str:
        if name == "get_analysis":
            return json.dumps(_compact(chat.analysis()), ensure_ascii=False)
        if name == "what_if":
            return chat.answer_rules(Intent("what_if", actions=[args["action"]], amount=args.get("amount")))
        if name == "villain_holding":
            return chat.answer_rules(Intent("villain_holding", category=args["category"]))
        if name == "next_card":
            return chat.answer_rules(Intent("outs"))
        if name == "fold_frequency_what_if":
            return chat.answer_rules(Intent("what_if_fold", number=float(args["fold_probability"])))
        raise ValueError(f"unknown tool {name}")

    def answer(self, question: str, chat: "ChatAssistant") -> str:
        hand = chat.state.hand_id
        msgs = self.conversations.setdefault(hand, [])
        snapshot = json.dumps(_compact(chat.analysis()), ensure_ascii=False)
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": f"<analysis>\n{snapshot}\n</analysis>"},
            {"type": "text", "text": question},
        ]})
        for _ in range(self.max_turns):
            resp = self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=msgs,
                thinking={"type": "adaptive"},
                output_config={"effort": self.effort},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            if resp.stop_reason == "refusal":
                msgs.pop()
                raise RuntimeError("refusal")
            msgs.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text").strip()
            results = []
            for b in resp.content:
                if b.type != "tool_use":
                    continue
                try:
                    out = self._run_tool(b.name, dict(b.input or {}), chat)
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
                except Exception as e:
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": str(e), "is_error": True})
            msgs.append({"role": "user", "content": results})
        return "Не удалось завершить ответ за отведённое число шагов."


def make_llm(enabled: bool) -> Any:
    if not enabled:
        return None
    try:
        return ClaudeChat()
    except Exception:
        return None
