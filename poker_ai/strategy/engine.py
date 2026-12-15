"""AI Strategy Engine: compares available actions by EV with explicit assumptions."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from ..core.cards import card_str, cards_str, pretty
from ..poker_math.equity import (EquityError, calculate_equity, equity_by_combo, equity_by_next_card,
                                 range_vs_range_equity)
from ..poker_math.evaluator import describe, evaluate
from ..poker_math.odds import (ActionEV, break_even_fold_frequency, ev_bet, ev_call, ev_check,
                               implied_odds_needed, minimum_defense_frequency, pot_odds, pot_odds_ratio)
from ..poker_math.outs import calculate_outs
from ..poker_math.ranges import POSITION_OPEN_PCT, Combo, Range
from ..poker_math.texture import board_texture
from ..state.models import GameState, Status, Street
from .opponents import OpponentModel, Profile
from .range_model import RangeEstimate, continue_floor_share, estimate_range, keep_top, nut_share, preflop_range, range_composition

IP_POSITIONS_ORDER = ["SB", "BB", "UTG", "UTG+1", "UTG+2", "MP", "LJ", "HJ", "CO", "BTN"]
MAX_FOLD = 0.95


def fold_frequency(ratio: float) -> float:
    """Modeled fold frequency vs a bet of ``ratio`` x pot: 1 - MDF = r / (1 + r).

    A game-theoretic defender continues with exactly the minimum defense
    frequency and folds the weakest part of the range; the opponent profile
    then scales it (calling stations fold less, nits fold more).
    r=0.33 -> 25%, r=0.66 -> 40%, r=1 -> 50%, r=2 -> 67%, r=5 -> 83%.
    """
    r = max(0.0, ratio)
    return r / (1 + r)


@dataclass
class EngineOptions:
    iterations: int = 40_000
    time_limit: float = 0.7
    include_range_analysis: bool = True
    include_next_card: bool = False
    realization_ip: float = 1.0
    realization_oop: float = 0.88
    preflop_realization_oop: float = 0.82
    fold_override: Optional[float] = None   # user-specified fold probability (what-if)
    extra_sizes: list = field(default_factory=list)  # extra bet/raise-to amounts to evaluate


@dataclass
class Analysis:
    status: str                         # "ok" | "need_input"
    situation: dict = field(default_factory=dict)
    probabilities: dict = field(default_factory=dict)
    actions: list[dict] = field(default_factory=list)
    recommendation: dict = field(default_factory=dict)
    ranges: dict = field(default_factory=dict)
    gto: dict = field(default_factory=dict)
    assumptions: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)
    confidence: dict = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    elapsed: float = 0.0
    next_card: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _position_is_ip(hero_pos: str, villain_positions: Sequence[str], street: Street) -> Optional[bool]:
    if not hero_pos or not villain_positions or any(not v for v in villain_positions):
        return None
    order = IP_POSITIONS_ORDER
    if hero_pos not in order or any(v not in order for v in villain_positions):
        return None
    return all(order.index(hero_pos) > order.index(v) for v in villain_positions)


class StrategyEngine:
    def __init__(self, opponents: OpponentModel | None = None, options: EngineOptions | None = None):
        self.opponents = opponents or OpponentModel()
        self.opt = options or EngineOptions()

    # ------------------------------------------------------------------ helpers
    def _boards_by_street(self, board: list[int]) -> dict[str, list[int]]:
        out = {}
        if len(board) >= 3:
            out["flop"] = board[:3]
        if len(board) >= 4:
            out["turn"] = board[:4]
        if len(board) >= 5:
            out["river"] = board[:5]
        return out

    def villain_ranges(self, state: GameState, overrides: dict[int, Range] | None = None) -> list[RangeEstimate]:
        board = state.board.get() or []
        acts = [a.as_dict() for a in state.actions]
        out = []
        for p in state.opponents():
            if overrides and p.seat in overrides:
                out.append(RangeEstimate(p.seat, overrides[p.seat], ["Диапазон задан пользователем"]))
                continue
            prof = self.opponents.get(p.name or f"seat{p.seat}").profile() if p.name else None
            out.append(estimate_range(p.seat, p.position, acts, self._boards_by_street(board), prof))
        return out

    # ------------------------------------------------------------------ main
    def analyze(self, state: GameState, range_overrides: dict[int, Range] | None = None,
                options: EngineOptions | None = None) -> Analysis:
        opt = options or self.opt
        self._fold_override = opt.fold_override
        self._extra_sizes = list(opt.extra_sizes)
        t0 = time.perf_counter()
        a = Analysis(status="ok")
        hero_cards = state.hero_cards.get()
        board = state.board.get()
        bb = state.big_blind or 1.0

        # ---------- uncertainty handling (spec 4.4): never compute with unconfirmed data
        if not hero_cards or len(hero_cards) != 2:
            a.missing.append("hero_cards")
        if board is None:
            if state.board.status == Status.UNCERTAIN:
                a.missing.append("board")
            board = [] if state.board.status != Status.UNCERTAIN else None
        opponents = state.opponents()
        if not opponents:
            a.missing.append("opponents")
        if a.missing:
            a.status = "need_input"
            a.situation = self._situation(state, hero_cards, board or [], opponents)
            a.risks.append("Недостаточно подтверждённых данных для расчёта: " + ", ".join(a.missing))
            a.elapsed = time.perf_counter() - t0
            return a

        pot = state.pot_including_bets()
        to_call = state.to_call() or 0.0
        if pot is None:
            a.missing.append("pot")
            a.assumptions.append("Размер банка неизвестен: EV не рассчитывается, только Equity")
        hero = state.hero
        hero_bet = (hero.bet.get() or 0.0) if hero else 0.0
        hero_stack = hero.stack.get() if hero else None
        eff = state.effective_stack()

        a.situation = self._situation(state, hero_cards, board, opponents)

        # ---------- ranges
        estimates = self.villain_ranges(state, range_overrides)
        ranges = [e.range for e in estimates]
        a.ranges["villains"] = [e.as_dict() for e in estimates]
        a.assumptions.append("Карты соперников неизвестны: используются оценочные диапазоны (модель), а не факты")

        # ---------- equity
        try:
            eq = calculate_equity(hero_cards, ranges, board, iterations=opt.iterations, time_limit=opt.time_limit, seed=42)
        except EquityError as e:
            a.status = "need_input"
            a.risks.append(f"Ошибка расчёта Equity: {e}")
            a.elapsed = time.perf_counter() - t0
            return a
        a.probabilities = {
            "win": eq.win, "tie": eq.tie, "lose": eq.lose, "equity": eq.equity, "method": eq.method,
            "samples": eq.samples, "std_error": eq.std_error, "equity_ms": round(eq.elapsed * 1000, 1),
            "opponents": len(ranges),
        }
        if pot is not None:
            po = pot_odds(to_call, pot)
            a.probabilities.update({"pot_odds": po, "pot_odds_ratio": pot_odds_ratio(to_call, pot), "required_equity": po})
        if board and len(board) in (3, 4):
            outs = calculate_outs(hero_cards, board)
            a.probabilities["outs"] = outs.as_dict()

        # ---------- action comparison
        villain_stacks = [((p.stack.get() or 0.0) + (p.bet.get() or 0.0)) if p.stack.get() is not None else None for p in opponents]
        villain_bets = [p.bet.get() or 0.0 for p in opponents]
        hero_pos = hero.position if hero else ""
        ip = _position_is_ip(hero_pos, [p.position for p in opponents], state.street)
        if state.street == Street.RIVER:
            realization = 1.0
        elif ip is True:
            realization = opt.realization_ip
        elif ip is False:
            realization = opt.preflop_realization_oop if state.street == Street.PREFLOP else opt.realization_oop
        else:
            realization = 0.94
        a.assumptions.append(
            f"Реализация Equity при check/call: {realization:.2f} ({'в позиции' if ip else 'без позиции' if ip is False else 'позиция не определена'}; на ривере 1.0)")
        profiles = [self.opponents.get(p.name).profile() if p.name else Profile("unknown", "нет данных", 1, 1) for p in opponents]

        if pot is not None:
            per_combo = None
            if len(ranges) == 1:
                per_combo = equity_by_combo(hero_cards, ranges[0], board, runouts_per_combo=30 if len(board) < 3 else 40)
            a.actions = self._compare_actions(
                state, hero_cards, board, ranges, per_combo, eq.equity, pot, to_call, hero_bet, hero_stack,
                villain_bets, villain_stacks, profiles, realization, bb, a)
            self._recommend(a, bb)
            a.gto = self._gto_refs(pot, to_call, board)

        # ---------- range analysis (P2)
        if opt.include_range_analysis and board and len(ranges) == 1:
            try:
                self._range_analysis(a, state, hero_cards, board, ranges[0], hero_pos)
            except EquityError:
                pass
        if opt.include_next_card and board and len(board) in (3, 4):
            nc = equity_by_next_card(hero_cards, ranges, board, time_limit=1.2)
            a.next_card = self._summarize_next_card(nc, eq.equity)

        # ---------- confidence
        a.confidence = self._confidence(state, eq, estimates, profiles)
        a.risks.extend(self._risks(a, state, hero_cards, board))
        a.elapsed = time.perf_counter() - t0
        return a

    # ------------------------------------------------------------------ sections
    def _situation(self, state: GameState, hero_cards, board, opponents) -> dict:
        hero = state.hero
        d = {
            "hero_cards": cards_str(hero_cards, " ") if hero_cards else None,
            "hero_cards_pretty": pretty(hero_cards) if hero_cards else None,
            "board": cards_str(board, " ") if board else "",
            "board_pretty": pretty(board) if board else "",
            "street": state.street.value,
            "position": hero.position if hero else "",
            "pot": state.pot.get(),
            "pot_including_bets": state.pot_including_bets(),
            "to_call": state.to_call(),
            "effective_stack": state.effective_stack(),
            "effective_stack_bb": (state.effective_stack() / state.big_blind) if state.effective_stack() and state.big_blind else None,
            "opponents": len(opponents),
            "opponent_positions": [p.position for p in opponents],
            "big_blind": state.big_blind,
            "hand_number": state.hand_number,
            "available_actions": state.available_actions,
            "data_status": {
                "hero_cards": state.hero_cards.status.value, "board": state.board.status.value, "pot": state.pot.status.value,
            },
        }
        if hero_cards and board is not None and len(board) >= 3:
            v = evaluate(list(hero_cards) + list(board))
            d["made_hand"] = describe(v)
            d["texture"] = board_texture(board)
        elif hero_cards:
            from ..poker_math.ranges import hand_class, ordered_classes
            cls = hand_class(tuple(sorted(hero_cards, reverse=True)))
            idx = ordered_classes().index(cls)
            d["made_hand"] = f"{cls} (префлоп-ранг {idx + 1} из 169)"
        return d

    def _compare_actions(self, state, hero_cards, board, ranges, per_combo, equity, pot, to_call, hero_bet, hero_stack,
                         villain_bets, villain_stacks, profiles, realization, bb, a: Analysis) -> list[dict]:
        out: list[ActionEV] = []
        cur_bet = max(villain_bets + [hero_bet])
        river = state.street == Street.RIVER
        # Fold
        if to_call > 0:
            out.append(ActionEV("fold", 0.0, 0.0, notes=["Отказ от борьбы за банк: EV = 0 (вложенные ранее фишки - уже не наши)"],
                                risk_amount=0.0, win_amount=0.0,
                                continuations=["Раздача для Hero заканчивается"]))
            ec = ev_call(equity, pot, to_call, realization)
            call_amt = min(to_call, hero_stack) if hero_stack is not None else to_call
            notes = [f"Нужна Equity ≥ {pot_odds(to_call, pot):.1%}, расчётная {equity:.1%}"]
            if equity < pot_odds(to_call, pot) and not river:
                need = implied_odds_needed(to_call, pot, equity)
                notes.append(f"Для безубыточного колла нужно в будущем выиграть ещё ≈{need:.1f} (implied odds)")
            out.append(ActionEV("call", call_amt, ec, required_equity=pot_odds(to_call, pot), win_amount=pot,
                                risk_amount=call_amt, equity_when_called=equity, notes=notes,
                                continuations=["Переход на следующую улицу" if not river else "Вскрытие (showdown)"]))
        else:
            out.append(ActionEV("check", 0.0, ev_check(equity, pot, realization), win_amount=pot, risk_amount=0.0,
                                notes=["Бесплатно увидеть следующую карту / вскрытие" if not river else "Сразу вскрытие, если соперник тоже чекнет"],
                                continuations=["Соперник может поставить - тогда новое решение"]))
        # Aggressive sizes
        sizes = self._sizes(state, pot, to_call, cur_bet, hero_bet, bb)
        for x in getattr(self, "_extra_sizes", []):
            if x > cur_bet and all(abs(x - y) > 1e-6 for _, y in sizes):
                sizes.append(("bet" if to_call <= 0 and state.street != Street.PREFLOP else "raise", float(x)))
        sizes.sort(key=lambda t: t[1])
        stack_total = (hero_stack + hero_bet) if hero_stack is not None else None
        for label, raise_to in sizes:
            if stack_total is not None and raise_to >= stack_total * 0.97:
                continue
            ev = self._aggressive_ev(label, raise_to, hero_cards, board, ranges, per_combo, pot, hero_bet, villain_bets,
                                     villain_stacks, profiles, len(out), a)
            out.append(ev)
        if stack_total is not None and stack_total > cur_bet:
            out.append(self._aggressive_ev("all_in", stack_total, hero_cards, board, ranges, per_combo, pot, hero_bet,
                                           villain_bets, villain_stacks, profiles, len(out), a))
        for e in out:
            e.notes.append(f"EV = {e.ev:+.2f} ({e.ev / bb:+.2f} BB)")
        return [e.as_dict() for e in out]

    def _sizes(self, state: GameState, pot: float, to_call: float, cur_bet: float, hero_bet: float, bb: float) -> list[tuple[str, float]]:
        if state.street == Street.PREFLOP:
            if cur_bet <= bb + 1e-9:
                return [("raise", round(2.5 * bb, 2)), ("raise", round(3.5 * bb, 2))]
            return [("raise", round(cur_bet * 3, 2)), ("raise", round(cur_bet * 4, 2))]
        if to_call <= 0:
            return [("bet", round(pot * f, 2)) for f in (0.33, 0.66, 1.0)]
        # raise: to = call + fraction of the pot after calling
        return [("raise", round(cur_bet + (pot + to_call) * f, 2)) for f in (0.75, 1.0)]

    def _aggressive_ev(self, label: str, raise_to: float, hero_cards, board, ranges: list[Range], per_combo, pot: float,
                       hero_bet: float, villain_bets: list[float], villain_stacks: list, profiles: list[Profile], idx: int,
                       a: Analysis) -> ActionEV:
        hero_add = raise_to - hero_bet
        fold_probs, call_costs, called_ranges = [], [], []
        for rng, vb, vs, prof in zip(ranges, villain_bets, villain_stacks, profiles):
            cap = vs if vs is not None else float("inf")
            villain_to = min(raise_to, cap)
            call_cost = max(0.0, villain_to - vb)
            # bet-to-pot ratio from villain's point of view
            prior = pot + hero_add - call_cost
            ratio = call_cost / prior if prior > 0 else 0.0
            f = max(0.0, min(MAX_FOLD, fold_frequency(ratio) * prof.fold_factor))
            f = min(f, 1.0 - continue_floor_share(rng, board, ratio, hero_cards))
            if getattr(self, '_fold_override', None) is not None:
                f = max(0.0, min(1.0, self._fold_override))
            fold_probs.append(f)
            call_costs.append(call_cost)
            called_ranges.append(keep_top(rng.without(list(hero_cards) + list(board)), board, 1 - f, 0.0))
        all_fold = 1.0
        for f in fold_probs:
            all_fold *= f
        # matched amount: hero's excess over the largest callable stack is returned
        max_call_to = max(vb + cc for vb, cc in zip(villain_bets, call_costs))
        hero_add_eff = max(0.0, min(raise_to, max_call_to) - hero_bet)
        if len(ranges) == 1 and per_combo is not None:
            cr = called_ranges[0]
            tw = cr.total_weight()
            eq_called = sum(per_combo[c] * w for c, w in cr.items() if c in per_combo) / tw if tw else 0.0
        else:
            try:
                eq_called = calculate_equity(hero_cards, called_ranges, board, iterations=6000, time_limit=0.15, seed=idx).equity
            except EquityError:
                eq_called = 0.0
        # EV: everyone folds -> win pot; else (approximation) all callers stay in
        final_pot = pot + hero_add_eff + sum(call_costs)
        ev_called = eq_called * final_pot - hero_add_eff
        ev = all_fold * pot + (1 - all_fold) * ev_called
        notes = [
            (f"Вероятность фолда задана пользователем: {all_fold:.0%}" if getattr(self, '_fold_override', None) is not None else
             f"Модель фолда: соперник сбрасывает слабейшие {all_fold:.0%} диапазона (модель 1−MDF с поправкой на профиль; сильные руки соперника (по порогу силы для этого сайзинга) не фолдят никогда)"),
            f"Equity против продолжающего диапазона: {eq_called:.1%}",
        ]
        if len(ranges) > 1:
            notes.append("Мультипот: при колле учитываются все соперники (консервативное допущение)")
        bet_ratio = hero_add / pot if pot > 0 else 0
        if bet_ratio > 2.5:
            notes.append(f"Овербет ×{bet_ratio:.1f} банка: точность модели фолда/колла здесь ниже - реальные соперники могут коллировать иначе")
        cont = ["Соперник фолдит - банк забран сразу", "Соперник коллирует - следующая улица / вскрытие",
                "Соперник делает ре-рейз - новое решение (не моделируется в EV)"]
        return ActionEV(label, round(raise_to, 2), ev, fold_equity=all_fold, equity_when_called=eq_called,
                        win_amount=pot, risk_amount=hero_add_eff,
                        required_equity=None, notes=notes, continuations=cont)

    def _recommend(self, a: Analysis, bb: float) -> None:
        if not a.actions:
            return
        best = max(a.actions, key=lambda x: x["ev"])
        others = sorted((x for x in a.actions if x is not best), key=lambda x: -x["ev"])
        margin = best["ev"] - others[0]["ev"] if others else 0.0
        close = margin < max(0.15 * bb, 0.02 * (a.situation.get("pot_including_bets") or 0))
        a.recommendation = {
            "action": best["action"],
            "amount": best["amount"],
            "ev": best["ev"],
            "margin_vs_next": margin,
            "next_best": others[0]["action"] if others else None,
            "close_decision": close,
            "text": self._rec_text(best, others[0] if others else None, close),
        }

    def _rec_text(self, best: dict, second: dict | None, close: bool) -> str:
        names = {"fold": "Fold", "check": "Check", "call": "Call", "bet": "Bet", "raise": "Raise", "all_in": "All-in"}
        s = names[best["action"]] + (f" {best['amount']:g}" if best["action"] in ("bet", "raise", "all_in", "call") else "")
        if close and second:
            s += f" (близко к {names[second['action']]} - разница в EV мала, допустима смешанная стратегия)"
        return s

    def _gto_refs(self, pot: float, to_call: float, board) -> dict:
        refs = {"note": "Ориентиры теории игр (не результат солвера)"}
        if to_call > 0:
            bet = to_call
            prev_pot = pot - to_call
            refs["mdf"] = minimum_defense_frequency(bet, prev_pot) if prev_pot > 0 else None
            refs["villain_bluff_share_if_balanced"] = bet / (prev_pot + 2 * bet) if prev_pot > 0 else None
        else:
            for f in (0.33, 0.66, 1.0):
                b = pot * f
                refs[f"bet_{int(f * 100)}pct"] = {
                    "bluff_success_needed": break_even_fold_frequency(b, pot),
                    "balanced_bluff_share": b / (pot + 2 * b),
                    "villain_mdf": minimum_defense_frequency(b, pot),
                }
        return refs

    def _range_analysis(self, a: Analysis, state, hero_cards, board, vr: Range, hero_pos: str) -> None:
        comp = range_composition(vr, board, hero_cards)
        a.ranges["villain_composition"] = comp
        hero_range = preflop_range(POSITION_OPEN_PCT.get((hero_pos or "").upper(), 25))
        rv = range_vs_range_equity(hero_range, vr, board, time_limit=0.25)
        a.ranges["range_advantage"] = {
            "hero_range": hero_range.label,
            "hero_range_equity": rv,
            "leader": "Hero" if rv > 0.52 else "Соперник" if rv < 0.48 else "примерно равны",
        }
        hn, vn = nut_share(hero_range, board), nut_share(vr, board, hero_cards)
        a.ranges["nut_advantage"] = {"hero_two_pair_plus": hn, "villain_two_pair_plus": vn,
                                     "leader": "Hero" if hn > vn * 1.15 else "Соперник" if vn > hn * 1.15 else "примерно равны"}
        per = equity_by_combo(hero_cards, vr, board, runouts_per_combo=20)
        rr = vr.without(list(hero_cards) + list(board))
        tw = rr.total_weight() or 1.0
        buckets = {"<25%": 0.0, "25-50%": 0.0, "50-75%": 0.0, ">75%": 0.0}
        for c, w in rr.items():
            e = per.get(c, 0.5)
            k = "<25%" if e < 0.25 else "25-50%" if e < 0.5 else "50-75%" if e < 0.75 else ">75%"
            buckets[k] += w / tw
        a.ranges["equity_distribution"] = {"description": "Доля диапазона соперника, против которой у Hero такая Equity",
                                           "buckets": buckets}

    def _summarize_next_card(self, nc: dict[int, float], base: float) -> dict:
        if not nc:
            return {}
        vals = sorted(nc.items(), key=lambda kv: kv[1])
        better = [card_str(c) for c, e in vals if e > base + 0.1]
        worse = [card_str(c) for c, e in vals if e < base - 0.1]
        return {
            "avg": sum(nc.values()) / len(nc),
            "best_cards": [(card_str(c), e) for c, e in vals[-5:][::-1]],
            "worst_cards": [(card_str(c), e) for c, e in vals[:5]],
            "improve_cards": better, "danger_cards": worse,
            "by_card": {card_str(c): e for c, e in nc.items()},
        }

    def _confidence(self, state: GameState, eq, estimates, profiles) -> dict:
        data_conf = min(state.hero_cards.confidence or 1.0,
                        state.board.confidence if state.board.value else 1.0,
                        state.pot.confidence if state.pot.value is not None else 1.0)
        model = "низкая"
        if all(p.key != "unknown" for p in profiles):
            model = "средняя"
        if any("пользователем" in " ".join(e.steps) for e in estimates):
            model = "средняя"
        level = "высокая" if data_conf >= 0.97 else "средняя" if data_conf >= 0.9 else "низкая"
        return {
            "data_confidence": data_conf,
            "data_level": level,
            "math_precision": "точный перебор" if eq.method == "exact" else f"Monte Carlo ±{1.96 * eq.std_error:.1%} (95%)",
            "model_confidence": model,
            "summary": f"Данные: {level}; математика: {'точно' if eq.method == 'exact' else 'Monte Carlo'}; "
                       f"модель соперника: {model} (диапазоны оценочные)",
        }

    def _risks(self, a: Analysis, state, hero_cards, board) -> list[str]:
        r = []
        if state.warnings:
            r.extend(state.warnings[-3:])
        tex = a.situation.get("texture") or {}
        if tex.get("flush_possible"):
            r.append("На борде возможен флеш")
        if tex.get("paired"):
            r.append("Спаренный борд: возможны фулл-хаусы/каре у соперника")
        comp = a.ranges.get("villain_composition") or {}
        if comp.get("set", 0) > 0.05:
            r.append(f"Вероятность сета у соперника в модели диапазона: {comp['set']:.1%}")
        if a.probabilities.get("opponents", 1) > 1:
            r.append("Мультипот: Equity падает с каждым соперником, блефы работают хуже")
        r.append("Ре-рейзы соперника и будущие ставки учитываются только приблизительно")
        return r
