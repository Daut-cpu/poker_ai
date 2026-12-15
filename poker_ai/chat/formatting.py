"""Human-readable (Russian) rendering of analysis results - spec 8.4 / 9."""
from __future__ import annotations

ACTION_RU = {"fold": "Fold", "check": "Check", "call": "Call", "bet": "Bet", "raise": "Raise", "all_in": "All-in"}
STREET_RU = {"preflop": "префлоп", "flop": "флоп", "turn": "терн", "river": "ривер", "showdown": "вскрытие"}


def pct(x) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def num(x, bb: float | None = None) -> str:
    if x is None:
        return "—"
    s = f"{x:g}" if abs(x - round(x, 2)) < 1e-9 else f"{x:.2f}"
    if bb:
        s += f" ({x / bb:.1f} BB)"
    return s


def situation_block(a: dict) -> str:
    s = a.get("situation", {})
    bb = s.get("big_blind")
    lines = [
        "**1. Ситуация**",
        f"- Карты Hero: {s.get('hero_cards_pretty') or 'не распознаны'}" + (f" — {s['made_hand']}" if s.get("made_hand") else ""),
        f"- Борд: {s.get('board_pretty') or '—'} ({STREET_RU.get(s.get('street'), s.get('street'))})",
        f"- Позиция: {s.get('position') or 'не определена'}; соперников: {s.get('opponents')}"
        + (f" ({', '.join(p for p in s.get('opponent_positions', []) if p)})" if any(s.get('opponent_positions') or []) else ""),
        f"- Банк с текущими ставками: {num(s.get('pot_including_bets'), bb)}; к коллу: {num(s.get('to_call'), bb)}; эффективный стек: {num(s.get('effective_stack'), bb)}",
    ]
    if s.get("texture"):
        lines.append(f"- Текстура борда: {s['texture']['description']}")
    return "\n".join(lines)


def math_block(a: dict) -> str:
    p = a.get("probabilities", {})
    if not p:
        return ""
    lines = ["**2. Математика**",
             f"- Win {pct(p.get('win'))} · Tie {pct(p.get('tie'))} · Lose {pct(p.get('lose'))} → Equity **{pct(p.get('equity'))}**"
             f" ({'точный перебор' if p.get('method') == 'exact' else 'Monte Carlo, ' + str(p.get('samples')) + ' симуляций'}, {p.get('equity_ms')} мс)"]
    if p.get("pot_odds") is not None and (a.get("situation", {}).get("to_call") or 0) > 0:
        lines.append(f"- Pot odds: {p.get('pot_odds_ratio')} → требуемая Equity для колла {pct(p.get('required_equity'))}")
    o = p.get("outs")
    if o:
        draws = ", ".join(o.get("draws") or []) or "нет явных дро"
        lines.append(f"- Ауты: {o['count']} ({draws}); улучшение на следующей карте {pct(o['prob_next_card'])}"
                     + (f", до ривера {pct(o['prob_by_river'])}" if o["cards_to_come"] == 2 else ""))
    return "\n".join(lines)


def actions_table(a: dict, only: list[str] | None = None) -> str:
    acts = a.get("actions") or []
    if only:
        acts = [x for x in acts if x["action"] in only] or acts
    if not acts:
        return ""
    bb = a.get("situation", {}).get("big_blind") or 1
    rec = a.get("recommendation", {})
    rows = ["**3. Сравнение действий**", "", "| Действие | Размер | EV | Детали |", "|---|---:|---:|---|"]
    for x in acts:
        det = []
        if x.get("required_equity") is not None:
            det.append(f"нужна Equity {pct(x['required_equity'])}")
        if x.get("fold_equity") is not None:
            det.append(f"фолд соперника {pct(x['fold_equity'])}")
        if x.get("equity_when_called") is not None and x["action"] != "call":
            det.append(f"Equity при колле {pct(x['equity_when_called'])}")
        if x.get("risk_amount"):
            det.append(f"риск {num(x['risk_amount'])}")
        mark = " ✅" if rec and x["action"] == rec.get("action") and abs(x["amount"] - rec.get("amount", 0)) < 1e-9 else ""
        amt = num(x["amount"]) if x["action"] not in ("fold", "check") else "—"
        rows.append(f"| {ACTION_RU[x['action']]}{mark} | {amt} | {x['ev']:+.2f} ({x['ev'] / bb:+.2f} BB) | {'; '.join(det) or '—'} |")
    return "\n".join(rows)


def explanation_block(a: dict) -> str:
    rec = a.get("recommendation") or {}
    if not rec:
        return ""
    best = next((x for x in a["actions"] if x["action"] == rec["action"] and abs(x["amount"] - rec["amount"]) < 1e-9), None)
    lines = ["**4. Объяснение**", f"- Максимальный EV: **{rec['text']}** ({rec['ev']:+.2f}); отрыв от следующего варианта "
             f"({ACTION_RU.get(rec.get('next_best'), '—')}) {rec['margin_vs_next']:+.2f}."]
    if best:
        for n in best.get("notes", [])[:3]:
            lines.append(f"- {n}")
    lines.append("- EV считается относительно Fold (= 0): уже вложенные фишки не учитываются.")
    return "\n".join(lines)


def risks_block(a: dict) -> str:
    items = list(dict.fromkeys((a.get("risks") or []) + (a.get("assumptions") or [])))
    if not items:
        return ""
    return "**5. Риски и допущения**\n" + "\n".join(f"- {r}" for r in items[:8])


def confidence_block(a: dict) -> str:
    c = a.get("confidence") or {}
    if not c:
        return ""
    return f"**6. Достоверность**\n- {c.get('summary')}\n- Точность расчёта Equity: {c.get('math_precision')}"


def full_report(a: dict) -> str:
    if a.get("status") == "need_input":
        return need_input(a)
    parts = [situation_block(a), math_block(a), actions_table(a), explanation_block(a), risks_block(a), confidence_block(a)]
    return "\n\n".join(p for p in parts if p)


MISSING_RU = {"hero_cards": "карты Hero", "board": "карты борда", "opponents": "соперники в раздаче", "pot": "размер банка"}


def need_input(a: dict) -> str:
    miss = ", ".join(MISSING_RU.get(m, m) for m in a.get("missing", []))
    return (f"⚠️ Недостаточно достоверных данных: **{miss}**. Я не использую неподтверждённые значения в расчётах.\n\n"
            "Уточните, например: `мои карты Ah Kd`, `борд 2c 7d 9h`, `банк 20 колл 5`.\n\n" + situation_block(a))
