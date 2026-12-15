"""Game-state validation (NFR: mandatory)."""
from __future__ import annotations

from .models import GameState, Street


def validate_state(state: GameState) -> list[str]:
    problems: list[str] = []
    hero = state.hero_cards.get() or []
    board = state.board.get() or []
    if state.hero_cards.value is not None and len(state.hero_cards.value) not in (0, 2):
        problems.append("У Hero должно быть 2 карты")
    if len(board) not in (0, 3, 4, 5):
        problems.append(f"Некорректное число карт борда: {len(board)}")
    all_cards = list(hero) + list(board)
    if len(set(all_cards)) != len(all_cards):
        problems.append("Одна и та же карта распознана дважды (карты Hero/борд)")
    if state.board.usable and state.street != Street.SHOWDOWN:
        expected = Street.from_board_len(len(board)) if len(board) in (0, 3, 4, 5) else None
        if expected and expected != state.street:
            problems.append(f"Улица {state.street.value} не соответствует борду из {len(board)} карт")
    pot = state.pot.get()
    if pot is not None and pot < 0:
        problems.append("Отрицательный банк")
    for p in state.players.values():
        st = p.stack.get()
        if st is not None and st < 0:
            problems.append(f"Отрицательный стек у места {p.seat}")
        b = p.bet.get()
        if b is not None and b < 0:
            problems.append(f"Отрицательная ставка у места {p.seat}")
    if state.players and state.hero_seat not in state.players:
        problems.append("Место Hero не найдено среди игроков")
    return problems
