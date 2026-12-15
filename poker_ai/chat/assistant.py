"""Contextual AI chat (spec section 8).

The assistant keeps the context of the current hand, answers with numbers
produced by the math/strategy engines, and refreshes automatically when the
game state changes. An LLM (Claude) can be enabled for free-form questions; it
only explains numbers obtained through tools - it never invents them.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from ..core.cards import RANKS, card_str, cards_str, pretty, rank_of
from ..poker_math.equity import EquityError, equity_by_next_card
from ..poker_math.evaluator import HandCategory, category_of, evaluate
from ..state.models import GameState
from ..state.tracker import StateTracker
from ..strategy.engine import EngineOptions, StrategyEngine
from ..strategy.range_model import range_composition
from . import formatting as F
from .intents import Intent, parse_intent

HELP = """Я анализирую текущую раздачу и отвечаю цифрами из математического ядра. Примеры:
- «Что происходит сейчас?», «Какая вероятность победы?», «Что делать?»
- «Почему ты рекомендуешь это решение?», «Сравни Fold, Call и Raise»
- «Что будет, если я сделаю Call?», «Как изменится ситуация после Raise 30?»
- «Какая вероятность, что у соперника сет?», «Какие карты могут улучшить мою руку?»
- «Как изменится Equity на River?», «А если соперник фолдит 40%?»
- Уточнение данных: «мои карты Ah Kd», «борд 2c 7d 9h», «банк 20 колл 5»"""


@dataclass
class ChatMessage:
    role: str
    text: str
    hand_id: str
    ts: float = field(default_factory=time.time)
    intent: str = ""

    def as_dict(self) -> dict:
        return {"role": self.role, "text": self.text, "hand_id": self.hand_id, "ts": self.ts, "intent": self.intent}


class ChatAssistant:
    def __init__(self, tracker: StateTracker, engine: StrategyEngine, llm: Any = None):
        self.tracker = tracker
        self.engine = engine
        self.llm = llm
        self.history: list[ChatMessage] = []
        self._cache: dict[tuple, dict] = {}
        self._lock = threading.RLock()
        self.discussed: list[str] = []  # actions discussed in this hand (context)
        self._hand_id = tracker.state.hand_id
        tracker.on(self._on_event)

    # ------------------------------------------------------------------ context
    @property
    def state(self) -> GameState:
        return self.tracker.state

    def _on_event(self, kind: str, data: dict) -> None:
        if kind == "new_hand":
            with self._lock:
                self._cache.clear()
                self.discussed.clear()
                self._hand_id = data.get("hand_id", self.state.hand_id)
                self.history.append(ChatMessage("system", f"Новая раздача #{data.get('hand_number')}: контекст обновлён.", self._hand_id))
        elif kind in ("street", "pot", "action", "hero_cards", "manual"):
            self._cache.clear()
            if kind == "street":
                self.history.append(ChatMessage("system", f"Улица: {F.STREET_RU.get(data['new'], data['new'])}, борд {data.get('board')}", self.state.hand_id))

    def _signature(self) -> tuple:
        s = self.state
        return (s.hand_id, tuple(s.hero_cards.get() or ()), tuple(s.board.get() or ()), s.pot.get(), s.to_call(),
                len(s.actions), s.hero_cards.status, s.board.status)

    def analysis(self, **opts) -> dict:
        key = self._signature() + tuple(sorted((k, str(v)) for k, v in opts.items()))
        with self._lock:
            if key not in self._cache:
                eo = EngineOptions(**{**self.engine.opt.__dict__, **opts})
                self._cache[key] = self.engine.analyze(self.state, options=eo).as_dict()
            return self._cache[key]

    def hand_messages(self) -> list[ChatMessage]:
        return [m for m in self.history if m.hand_id == self.state.hand_id]

    # ------------------------------------------------------------------ entry point
    def ask(self, text: str) -> dict:
        with self._lock:
            self.history.append(ChatMessage("user", text, self.state.hand_id))
            intent = parse_intent(text)
            used_llm = False
            if self.llm is not None and intent.name in ("unknown", "why", "situation", "recommend", "compare"):
                try:
                    answer = self.llm.answer(text, self)
                    used_llm = True
                except Exception as e:  # LLM is optional: fall back to rules
                    answer = self.answer_rules(intent) + f"\n\n_(LLM недоступна: {type(e).__name__})_"
            else:
                answer = self.answer_rules(intent)
            self.history.append(ChatMessage("assistant", answer, self.state.hand_id, intent=intent.name))
            return {"text": answer, "intent": intent.name, "llm": used_llm, "state": self.state.as_dict()}

    # ------------------------------------------------------------------ rule-based answers
    def answer_rules(self, it: Intent) -> str:
        h = getattr(self, f"_a_{it.name}", None)
        if h is None:
            return "Не понял вопрос. " + HELP
        try:
            return h(it)
        except EquityError as e:
            return f"Не удалось выполнить расчёт: {e}"

    def _need(self, a: dict) -> Optional[str]:
        return F.need_input(a) if a.get("status") == "need_input" else None

    def _a_help(self, it: Intent) -> str:
        return HELP

    def _a_unknown(self, it: Intent) -> str:
        return "Не уверен, что понял вопрос. Вот текущий анализ:\n\n" + F.full_report(self.analysis())

    def _a_situation(self, it: Intent) -> str:
        a = self.analysis()
        if (n := self._need(a)):
            return n
        s = a["situation"]
        acts = self.state.actions
        hist = ", ".join(f"место {x.seat}: {x.type.value}{' ' + F.num(x.total_bet) if x.total_bet else ''}" for x in acts[-6:]) or "действий не зафиксировано"
        return "\n\n".join([F.situation_block(a), f"История действий: {hist}", F.math_block(a),
                            f"Рекомендация по EV: **{a['recommendation'].get('text', '—')}**" if a.get("recommendation") else "",
                            F.confidence_block(a)])

    def _a_equity(self, it: Intent) -> str:
        a = self.analysis()
        if (n := self._need(a)):
            return n
        p = a["probabilities"]
        txt = [F.math_block(a)]
        txt.append(f"Расчёт против {p['opponents']} соперник(ов) с оценочными диапазонами: "
                   + "; ".join(f"место {v['seat']}: ~{v['percent']}% рук" for v in a["ranges"]["villains"]))
        txt.append(F.confidence_block(a))
        return "\n\n".join(txt)

    def _a_recommend(self, it: Intent) -> str:
        a = self.analysis()
        if (n := self._need(a)):
            return n
        return F.full_report(a)

    def _a_why(self, it: Intent) -> str:
        a = self.analysis()
        if (n := self._need(a)):
            return n
        if not a.get("recommendation"):
            return F.math_block(a) + "\n\nБез размера банка EV не рассчитывается — уточните банк."
        steps = []
        for v in a["ranges"]["villains"]:
            steps.extend(f"место {v['seat']}: {s}" for s in v["steps"])
        return "\n\n".join([
            F.explanation_block(a),
            "**Как получен диапазон соперника** (модель, не факт):\n" + "\n".join(f"- {s}" for s in steps),
            F.actions_table(a), F.risks_block(a), F.confidence_block(a)])

    def _a_compare(self, it: Intent) -> str:
        a = self.analysis()
        if (n := self._need(a)):
            return n
        wanted = it.actions or None
        self.discussed.extend(it.actions)
        return "\n\n".join(p for p in [F.situation_block(a), F.math_block(a), F.actions_table(a, wanted),
                                       F.explanation_block(a), F.risks_block(a), F.confidence_block(a)] if p)

    def _a_pot_odds(self, it: Intent) -> str:
        a = self.analysis()
        if (n := self._need(a)):
            return n
        p, s = a["probabilities"], a["situation"]
        if not s.get("to_call"):
            return "Сейчас ставки нет (к коллу 0) — pot odds не применимы. Можно чекнуть бесплатно."
        return (f"К коллу {F.num(s['to_call'])} в банк {F.num(s['pot_including_bets'])}: pot odds {p['pot_odds_ratio']}, "
                f"нужна Equity ≥ {F.pct(p['pot_odds'])}. Расчётная Equity {F.pct(p['equity'])} → колл "
                f"{'прибыльный' if p['equity'] > p['pot_odds'] else 'без учёта будущих ставок убыточный'}.\n\n"
                + F.risks_block(a))

    def _a_what_if(self, it: Intent) -> str:
        act = (it.actions or ["call"])[0]
        self.discussed.append(act)
        opts = {}
        if it.amount and act in ("bet", "raise"):
            opts["extra_sizes"] = [it.amount]
        a = self.analysis(**opts)
        if (n := self._need(a)):
            return n
        acts = [x for x in a["actions"] if x["action"] == act]
        if act in ("bet", "raise") and not acts:
            acts = [x for x in a["actions"] if x["action"] in ("bet", "raise")]
        if not acts:
            avail = ", ".join(F.ACTION_RU[x["action"]] for x in a["actions"])
            return f"Действие {F.ACTION_RU.get(act, act)} сейчас недоступно. Доступно: {avail}."
        if it.amount:
            acts = sorted(acts, key=lambda x: abs(x["amount"] - it.amount))[:1]
        x = acts[0]
        bb = a["situation"]["big_blind"] or 1
        lines = [f"**Если сделать {F.ACTION_RU[act]}{' ' + F.num(x['amount']) if act not in ('fold', 'check') else ''}:**",
                 f"- EV: **{x['ev']:+.2f}** ({x['ev'] / bb:+.2f} BB); рекомендация по EV: {a['recommendation'].get('text')}"]
        for n_ in x.get("notes", [])[:-1]:
            lines.append(f"- {n_}")
        if x.get("continuations"):
            lines.append("- Возможные продолжения: " + "; ".join(x["continuations"]))
        if act == "call" and len(self.state.board.get() or []) in (3, 4):
            nc = self._next_card_summary()
            if nc:
                lines.append(nc)
        if act == "fold":
            lines.append("- Банк уходит сопернику; потери ограничены уже вложенными фишками.")
        return "\n".join(lines) + "\n\n" + F.risks_block(a)

    def _a_what_if_fold(self, it: Intent) -> str:
        f = max(0.0, min(1.0, it.number or 0.0))
        a = self.analysis(fold_override=f)
        if (n := self._need(a)):
            return n
        return (f"Пересчёт при допущении, что соперник фолдит **{f:.0%}** на агрессию:\n\n" + F.actions_table(a)
                + "\n\n" + F.explanation_block(a))

    def _a_villain_holding(self, it: Intent) -> str:
        a = self.analysis()
        if (n := self._need(a)):
            return n
        board = self.state.board.get() or []
        hero = self.state.hero_cards.get() or []
        if len(board) < 3:
            return "До флопа соперник не может иметь сет/стрит/флеш — нужна хотя бы флоп-карта. Префлоп-диапазон: " + \
                   "; ".join(f"место {v['seat']}: ~{v['percent']}%" for v in a["ranges"]["villains"])
        est = self.engine.villain_ranges(self.state)
        cat_map = {"set": "set", "trips": "trips", "two_pair": "Две пары", "straight": "Стрит", "flush": "Флеш",
                   "full_house": "Фулл-хаус", "quads": "Каре", "pair": "Пара"}
        lines = []
        for e in est:
            comp = range_composition(e.range, board, hero)
            if it.category in ("set", "trips"):
                v = comp.get(it.category, 0.0)
            elif it.category == "overpair":
                top = max(rank_of(c) for c in board)
                r = e.range.without(board + hero)
                tw = r.total_weight() or 1
                v = sum(w for c, w in r.items() if rank_of(c[0]) == rank_of(c[1]) and rank_of(c[0]) > top) / tw
            else:
                v = comp.get("categories", {}).get(cat_map.get(it.category, ""), 0.0)
            lines.append(f"- Место {e.seat}: **{F.pct(v)}** (диапазон ~{e.range.percent_of_hands():.1f}% рук, {comp.get('combos')} комбинаций)")
            cats = comp.get("categories", {})
            if cats:
                lines.append("  Состав диапазона: " + ", ".join(f"{k} {F.pct(x)}" for k, x in list(cats.items())[:6]))
        name = {"set": "сет", "trips": "трипс", "two_pair": "две пары", "straight": "стрит", "flush": "флеш",
                "full_house": "фулл-хаус", "quads": "каре", "pair": "ровно пару", "overpair": "оверпару"}.get(it.category, it.category)
        return (f"Вероятность, что у соперника {name} — **в рамках модели его диапазона** (карты соперника неизвестны, это не факт):\n"
                + "\n".join(lines) + "\n\nМодель учитывает блокеры (ваши карты и борд) и действия соперника. "
                "Если вы считаете диапазон другим — уточните профиль соперника, и я пересчитаю.")

    def _a_outs(self, it: Intent) -> str:
        a = self.analysis()
        if (n := self._need(a)):
            return n
        o = a["probabilities"].get("outs")
        if not o:
            st = a["situation"]["street"]
            return "На префлопе ауты не считаются — смотрите Equity." if st == "preflop" else "На ривере больше карт не будет — аутов нет."
        lines = [f"**Ауты: {o['count']}** из {o['unseen']} невидимых карт" + (f" ({', '.join(o['draws'])})" if o["draws"] else "")]
        for k, v in o["by_category"].items():
            lines.append(f"- {k}: {' '.join(v)}")
        lines.append(f"- Вероятность улучшения на следующей карте: {F.pct(o['prob_next_card'])}")
        if o["cards_to_come"] == 2:
            lines.append(f"- До ривера (две карты): {F.pct(o['prob_by_river'])}; правило 4: ≈{F.pct(o['rule_of_2_4'])}")
        lines.append("_Ауты «сырые»: улучшение категории руки за счёт ваших карт; часть из них может не дать победу, если у соперника рука сильнее._")
        nc = self._next_card_summary()
        if nc:
            lines.append(nc)
        return "\n".join(lines)

    def _next_card_summary(self) -> str:
        s = self.state
        board = s.board.get() or []
        hero = s.hero_cards.get()
        if not hero or len(board) not in (3, 4):
            return ""
        a = self.analysis(include_next_card=True)
        nc = a.get("next_card") or {}
        if not nc:
            return ""
        base = a["probabilities"]["equity"]
        nxt = "терне" if len(board) == 3 else "ривере"
        return (f"**Equity на {nxt}** (сейчас {F.pct(base)}, в среднем {F.pct(nc['avg'])}):\n"
                f"- Лучшие карты: {', '.join(f'{c} → {F.pct(e)}' for c, e in nc['best_cards'])}\n"
                f"- Худшие карты: {', '.join(f'{c} → {F.pct(e)}' for c, e in nc['worst_cards'])}\n"
                f"- Карт, повышающих Equity более чем на 10 п.п.: {len(nc['improve_cards'])}; опасных (−10 п.п.): {len(nc['danger_cards'])}")

    def _a_next_card(self, it: Intent) -> str:
        s = self.state
        board = s.board.get() or []
        if len(board) == 5:
            return "Ривер уже открыт — Equity окончательная: " + F.pct(self.analysis()["probabilities"].get("equity"))
        if len(board) < 3:
            a = self.analysis()
            if (n := self._need(a)):
                return n
            return "На префлопе разбивка по следующей карте не строится (3 карты флопа). Текущая Equity: " + F.pct(a["probabilities"]["equity"])
        if it.street == "river" and len(board) == 3:
            note = "\n\n_Разбивка показана для терна; распределение на ривере аналогично зависит от двух карт._"
        else:
            note = ""
        return (self._next_card_summary() or "Недостаточно данных.") + note

    def _a_ranges(self, it: Intent) -> str:
        a = self.analysis()
        if (n := self._need(a)):
            return n
        lines = ["**Оценочные диапазоны соперников** (модель):"]
        for v in a["ranges"]["villains"]:
            lines.append(f"- Место {v['seat']}: ~{v['percent']}% рук ({v['combos']} комбо)")
            lines.extend(f"  · {s}" for s in v["steps"])
            lines.append(f"  · {v['notation'][:300]}")
        r = a["ranges"]
        if r.get("range_advantage"):
            ra, na = r["range_advantage"], r["nut_advantage"]
            lines.append(f"- Range advantage: Equity диапазона Hero ({ra['hero_range']}) против диапазона соперника "
                         f"{F.pct(ra['hero_range_equity'])} → преимущество: {ra['leader']}")
            lines.append(f"- Nut advantage (две пары+): Hero {F.pct(na['hero_two_pair_plus'])} vs соперник "
                         f"{F.pct(na['villain_two_pair_plus'])} → {na['leader']}")
        if r.get("equity_distribution"):
            b = r["equity_distribution"]["buckets"]
            lines.append("- Распределение Equity Hero против комбинаций соперника: " + ", ".join(f"{k}: {F.pct(v)}" for k, v in b.items()))
        return "\n".join(lines)

    def _a_opponents(self, it: Intent) -> str:
        stats = self.engine.opponents.as_dict()
        if not stats:
            return "Статистики по соперникам пока нет — она накапливается по мере сыгранных раздач (нужно ≥15 рук на игрока)."
        lines = ["| Игрок | Рук | VPIP | PFR | AF | Профиль |", "|---|---:|---:|---:|---:|---|"]
        for s in stats:
            lines.append(f"| {s['name']} | {s['hands']} | {F.pct(s['vpip'])} | {F.pct(s['pfr'])} | "
                         f"{'—' if s['af'] is None else f'{s[chr(97)+chr(102)]:.1f}'} | {s['profile_text']} |")
        return "\n".join(lines)

    def _a_set_cards(self, it: Intent) -> str:
        kw = {}
        if it.cards:
            if len(it.cards) != 2:
                return "Укажите ровно две карты Hero, например: `мои карты Ah Kd`."
            kw["hero_cards"] = it.cards
        if it.board is not None:
            if len(it.board) not in (0, 3, 4, 5):
                return "Борд должен состоять из 3, 4 или 5 карт."
            kw["board"] = it.board
        if not self.state.opponents():
            kw["opponents"] = 1
        self.tracker.set_manual(**kw)
        self._cache.clear()
        s = self.state
        return (f"Принято: карты Hero {pretty(s.hero_cards.get() or []) or '—'}, борд {pretty(s.board.get() or []) or '—'}. "
                "Значения отмечены как введённые пользователем и имеют приоритет над распознаванием.\n\n"
                + F.full_report(self.analysis()))

    def _a_set_numbers(self, it: Intent) -> str:
        self.tracker.set_manual(pot=it.number, to_call=it.amount if it.amount is not None else None,
                                opponents=None if self.state.opponents() else 1)
        self._cache.clear()
        return f"Принято: банк {F.num(it.number)}" + (f", к коллу {F.num(it.amount)}" if it.amount is not None else "") + \
               ".\n\n" + F.full_report(self.analysis())
