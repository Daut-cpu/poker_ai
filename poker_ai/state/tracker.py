"""Game State Engine: builds a consistent hand state from per-frame observations.

Responsibilities (spec 5.3): detect new cards, pot changes, bets, street
transitions, new hands, contradictions between frames; keep action history
without double counting.
"""
from __future__ import annotations

import copy
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Optional

from ..core.cards import cards_str
from ..vision.types import CardReading, NumberReading, TableObservation
from .models import (STREET_ORDER, Action, ActionType, GameState, Observed, Player, Status, Street,
                     assign_positions)
from .validation import validate_state


@dataclass
class TrackerConfig:
    card_threshold: float = 0.90      # min confidence to use a card in math
    number_threshold: float = 0.80
    stable_frames: int = 2            # a change must be seen this many frames in a row
    dealer_threshold: float = 0.6
    max_history: int = 200


class _Stabilizer:
    """Confirms a value after it is observed ``n`` consecutive frames."""

    def __init__(self, n: int):
        self.n = n
        self.candidate = None
        self.count = 0
        self.min_conf = 1.0

    def push(self, value, conf: float) -> tuple[bool, object, float]:
        if value == self.candidate:
            self.count += 1
            self.min_conf = min(self.min_conf, conf)
        else:
            self.candidate, self.count, self.min_conf = value, 1, conf
        return self.count >= self.n, self.candidate, self.min_conf


@dataclass
class HandRecord:
    hand_id: str
    hand_number: int
    hero_cards: str
    board: str
    actions: list[dict]
    players: list[dict]
    final_pot: Optional[float]
    ended_at: float = field(default_factory=time.time)


class StateTracker:
    def __init__(self, config: TrackerConfig | None = None, table_size: int = 6, hero_seat: int = 0,
                 big_blind: float = 1.0, small_blind: float = 0.5):
        self.cfg = config or TrackerConfig()
        self.state = GameState(table_size=table_size, hero_seat=hero_seat, big_blind=big_blind, small_blind=small_blind)
        self.history: list[HandRecord] = []
        self.listeners: list[Callable[[str, dict], None]] = []
        self._stab: dict[str, _Stabilizer] = {}
        self._seq = 0
        self._last_bets: dict[int, float] = {}
        self._street_had_bet = False
        self._lost_frames = 0

    # ------------------------------------------------------------------ events
    def on(self, cb: Callable[[str, dict], None]) -> None:
        self.listeners.append(cb)

    def _emit(self, kind: str, **data) -> None:
        for cb in self.listeners:
            try:
                cb(kind, data)
            except Exception:  # listeners must not break tracking
                pass

    def _stable(self, key: str, value, conf: float):
        st = self._stab.setdefault(key, _Stabilizer(self.cfg.stable_frames))
        return st.push(value, conf)

    def _warn(self, msg: str) -> None:
        if msg not in self.state.warnings:
            self.state.warnings.append(msg)
            self.state.warnings[:] = self.state.warnings[-20:]
            self._emit("warning", message=msg)

    # ------------------------------------------------------------------ main
    def update(self, obs: TableObservation) -> GameState:
        s = self.state
        s.frame_index += 1
        now = obs.timestamp
        if not obs.frame_ok:
            self._lost_frames += 1
            self._warn("Потеря изображения: кадр не получен или некачественный - используется последнее достоверное состояние")
            return s
        if self._lost_frames:
            self._lost_frames = 0
            s.warnings[:] = [w for w in s.warnings if not w.startswith("Потеря изображения")]

        hero_cards, hero_conf = self._read_cards(obs.hero_cards)
        board_cards, board_conf, board_unreadable = self._read_board(obs.board)

        # --- new hand detection (before touching the state) ---
        ok_h, cand_h, conf_h = self._stable("hero", tuple(hero_cards) if hero_cards else None, hero_conf)
        prev_hero = s.hero_cards.last_reliable
        dealer = self._read_dealer(obs)
        ok_d, cand_d, _ = self._stable("dealer", dealer, 1.0)
        new_hand = False
        if ok_h and cand_h and prev_hero and set(cand_h) != set(prev_hero):
            new_hand = True
        elif ok_d and cand_d is not None and s.dealer_seat.last_reliable is not None and cand_d != s.dealer_seat.last_reliable \
                and (not board_cards):
            new_hand = True
        if new_hand:
            self._start_new_hand()
            s = self.state

        # --- hero cards ---
        if ok_h:
            if cand_h is None:
                if any(c.present for c in obs.hero_cards):
                    s.hero_cards.set(None, conf_h, self.cfg.card_threshold, now)
                    s.hero_cards.status = Status.UNCERTAIN
            elif s.hero_cards.status != Status.USER:
                s.hero_cards.set(list(cand_h), conf_h, self.cfg.card_threshold, now)
                if s.hero_cards.status == Status.CONFIRMED and prev_hero != cand_h:
                    self._emit("hero_cards", cards=cards_str(cand_h, " "))
            if s.hero_cards.status == Status.UNCERTAIN:
                self._warn("Карты Hero распознаны с низкой уверенностью - требуется уточнение")

        # --- board ---
        self._update_board(board_cards, board_conf, board_unreadable, now)

        # --- players / bets / pot ---
        self._update_players(obs, now)
        if ok_d and cand_d is not None:
            s.dealer_seat.set(cand_d, 1.0, 0.5, now)
        self._update_positions()
        if obs.pot is not None:
            ok_p, cand_p, conf_p = self._stable("pot", obs.pot.value, obs.pot.confidence)
            if ok_p:
                old = s.pot.get()
                s.pot.set(cand_p, conf_p, self.cfg.number_threshold, now)
                if s.pot.usable and old != cand_p:
                    self._emit("pot", pot=cand_p)
        self._infer_actions(obs)
        self._check_pot_consistency()
        s.available_actions = self._available_actions()
        for p in validate_state(s):
            self._warn(p)
        return s

    # ------------------------------------------------------------------ readers
    def _read_cards(self, slots: list[CardReading]) -> tuple[list[int], float]:
        cards = [c for c in slots if c.present and not c.face_down]
        if len(cards) != 2:
            return [], 0.0
        if any(c.card is None for c in cards):
            return [], min(c.confidence for c in cards)
        return [c.card for c in cards], min(c.confidence for c in cards)

    def _read_board(self, slots: list[CardReading]):
        present = [c for c in slots if c.present]
        unreadable = [i for i, c in enumerate(slots) if c.present and c.card is None]
        cards = [c.card for c in present if c.card is not None]
        conf = min((c.confidence for c in present), default=1.0)
        return cards, conf, unreadable

    def _read_dealer(self, obs: TableObservation) -> Optional[int]:
        best = max(obs.seats.values(), key=lambda r: r.dealer_conf, default=None)
        if best and best.dealer_conf >= self.cfg.dealer_threshold:
            return best.seat
        return None

    # ------------------------------------------------------------------ board/street
    def _update_board(self, cards: list[int], conf: float, unreadable: list[int], now: float) -> None:
        s = self.state
        if unreadable:
            s.board.status = Status.UNCERTAIN
            self._warn(f"Не удалось распознать карты борда в слотах {[i + 1 for i in unreadable]} - значение помечено как неопределённое")
            return
        if len(cards) not in (0, 3, 4, 5):
            return  # dealing animation - wait
        ok, cand, c = self._stable("board", tuple(cards), conf)
        if not ok or s.board.status == Status.USER:
            return
        prev = s.board.last_reliable or []
        cand = list(cand)
        if prev and len(cand) >= len(prev) and cand[:len(prev)] != prev:
            self._warn(f"Противоречие между кадрами: борд изменился с {cards_str(prev, ' ')} на {cards_str(cand, ' ')}")
            # a confirmed card must not silently change: accept only if the new
            # reading persists much longer than a normal confirmation
            st = self._stab["board"]
            if st.count < self.cfg.stable_frames * 3:
                return
        if prev and len(cand) < len(prev):
            # board shrank without a new hero hand: either a new hand with the same
            # look, or a misread. Treat empty board as a new hand only once hero cards change.
            if len(cand) == 0:
                return
            self._warn("Противоречие: число карт на борде уменьшилось - кадр проигнорирован")
            return
        s.board.set(cand, c, self.cfg.card_threshold, now)
        if s.board.status != Status.CONFIRMED:
            self._warn("Карты борда распознаны с низкой уверенностью")
            return
        new_street = Street.from_board_len(len(cand))
        if STREET_ORDER.index(new_street) > STREET_ORDER.index(s.street):
            self._close_street()
            old = s.street
            s.street = new_street
            self._emit("street", old=old.value, new=new_street.value, board=cards_str(cand, " "))

    def _close_street(self) -> None:
        """When the street ends with no bet, active players who did not act checked."""
        s = self.state
        if s.street != Street.PREFLOP and not self._street_had_bet:
            acted = {a.seat for a in s.actions if a.street == s.street}
            for p in s.active_players():
                if p.seat not in acted:
                    self._add_action(p.seat, ActionType.CHECK, 0.0, 0.0)
        for p in s.players.values():
            p.bet.set(0.0, 1.0, 0.0)
        self._last_bets = {}
        self._street_had_bet = False

    # ------------------------------------------------------------------ players
    def _update_players(self, obs: TableObservation, now: float) -> None:
        s = self.state
        for seat, r in obs.seats.items():
            if not r.occupied:
                if seat in s.players:
                    s.players[seat].sitting_out = True
                continue
            p = s.players.get(seat)
            if p is None:
                p = s.players[seat] = Player(seat=seat, is_hero=(seat == s.hero_seat))
            p.sitting_out = False
            if r.name:
                p.name = r.name
            if r.stack is not None:
                ok, v, c = self._stable(f"stack{seat}", r.stack.value, r.stack.confidence)
                if ok:
                    p.stack.set(v, c, self.cfg.number_threshold, now)
            ok_b, vb, cb = self._stable(f"bet{seat}", r.bet.value if r.bet else 0.0, r.bet.confidence if r.bet else 1.0)
            if ok_b:
                p.bet.set(vb if vb is not None else None, cb, self.cfg.number_threshold, now)
            has = r.has_cards or p.is_hero and bool(s.hero_cards.value)
            ok_c, vc, _ = self._stable(f"cards{seat}", has, 1.0)
            if ok_c and p.in_hand and not vc and not p.is_hero:
                p.in_hand = False
                self._add_action(seat, ActionType.FOLD, 0.0, p.bet.get() or 0.0)
            elif ok_c and vc and not p.in_hand and not any(a.seat == seat and a.type == ActionType.FOLD for a in s.actions):
                p.in_hand = True

    def _update_positions(self) -> None:
        s = self.state
        d = s.dealer_seat.get()
        if d is None:
            return
        seats = [p.seat for p in s.players.values() if not p.sitting_out]
        for seat, pos in assign_positions(seats, d, s.table_size).items():
            s.players[seat].position = pos

    # ------------------------------------------------------------------ actions
    def _add_action(self, seat: int, typ: ActionType, amount: float, total: float, inferred: bool = True) -> None:
        s = self.state
        # dedupe: same seat/street/type/total already recorded
        for a in reversed(s.actions):
            if a.street == s.street and a.seat == seat and a.type == typ and abs(a.total_bet - total) < 1e-9:
                return
        self._seq += 1
        act = Action(s.street, seat, typ, amount, total, self._seq, inferred=inferred)
        s.actions.append(act)
        if seat in s.players:
            s.players[seat].committed += amount
        self._emit("action", **act.as_dict())

    def _infer_actions(self, obs: TableObservation) -> None:
        s = self.state
        bets = {seat: (p.bet.get() or 0.0) for seat, p in s.players.items() if p.bet.usable}
        cur_max = max(self._last_bets.values(), default=0.0)
        # process in seat order starting after the last actor - approximate
        for seat in sorted(bets, key=lambda x: bets[x]):
            new = bets[seat]
            old = self._last_bets.get(seat, 0.0)
            if new <= old + 1e-9:
                continue
            p = s.players[seat]
            stack = p.stack.get()
            if s.street == Street.PREFLOP and not s.actions and abs(new - s.small_blind) < 1e-9 and cur_max == 0:
                typ = ActionType.POST_SB
            elif s.street == Street.PREFLOP and abs(new - s.big_blind) < 1e-9 and cur_max <= s.small_blind + 1e-9:
                typ = ActionType.POST_BB
            elif stack is not None and stack <= 1e-9:
                typ = ActionType.ALL_IN
            elif new <= cur_max + 1e-9:
                typ = ActionType.CALL
            elif cur_max <= 1e-9 or (s.street == Street.PREFLOP and cur_max <= s.big_blind + 1e-9 and new > s.big_blind and
                                      not any(a.type in (ActionType.RAISE, ActionType.BET) for a in s.actions if a.street == s.street)):
                typ = ActionType.BET if s.street != Street.PREFLOP else ActionType.RAISE
            else:
                typ = ActionType.RAISE
            if typ not in (ActionType.POST_SB, ActionType.POST_BB):
                self._street_had_bet = True
            self._add_action(seat, typ, new - old, new)
            self._last_bets[seat] = new
            cur_max = max(cur_max, new)

    def _available_actions(self) -> list[str]:
        s = self.state
        tc = s.to_call()
        if tc is None:
            return []
        if tc > 0:
            return ["fold", "call", "raise", "all_in"]
        return ["check", "bet", "all_in"] if s.street != Street.PREFLOP else ["check", "raise", "all_in"]

    def _check_pot_consistency(self) -> None:
        s = self.state
        pot = s.pot.get()
        if pot is None:
            return
        committed_prev = sum(p.committed for p in s.players.values()) - sum((p.bet.get() or 0.0) for p in s.players.values())
        if committed_prev > 0 and pot + 1e-6 < committed_prev * 0.5:
            self._warn("Размер банка меньше суммы зафиксированных ставок - возможна ошибка распознавания")

    # ------------------------------------------------------------------ hands
    def _start_new_hand(self) -> None:
        s = self.state
        if s.hero_cards.last_reliable:
            self.history.append(HandRecord(
                s.hand_id, s.hand_number, cards_str(s.hero_cards.last_reliable, " "),
                cards_str(s.board.last_reliable or [], " "), [a.as_dict() for a in s.actions],
                [p.as_dict() for p in s.players.values()], s.pot.last_reliable))
            self.history[:] = self.history[-self.cfg.max_history:]
            self._emit("hand_end", hand_id=s.hand_id, record=self.history[-1].__dict__)
        new = GameState(game_id=s.game_id, hand_number=s.hand_number + 1, game_type=s.game_type,
                        table_size=s.table_size, small_blind=s.small_blind, big_blind=s.big_blind, ante=s.ante,
                        hero_seat=s.hero_seat)
        for seat, p in s.players.items():
            np_ = Player(seat=seat, name=p.name, is_hero=p.is_hero)
            np_.stack = copy.deepcopy(p.stack)
            new.players[seat] = np_
        new.dealer_seat = copy.deepcopy(s.dealer_seat)
        self.state = new
        self._last_bets = {}
        self._street_had_bet = False
        # keep the stabilisers for hero/dealer (they triggered the new hand), reset the rest
        self._stab = {k: v for k, v in self._stab.items() if k in ("hero", "dealer") or k.startswith("stack")}
        self._emit("new_hand", hand_id=new.hand_id, hand_number=new.hand_number)

    # ------------------------------------------------------------------ manual input
    def set_manual(self, *, hero_cards: list[int] | None = None, board: list[int] | None = None,
                   pot: float | None = None, to_call: float | None = None, hero_stack: float | None = None,
                   villain_stack: float | None = None, opponents: int | None = None, position: str | None = None,
                   villain_position: str | None = None, big_blind: float | None = None) -> GameState:
        """User-entered or corrected values - always take priority over vision."""
        s = self.state
        if hero_cards is not None:
            if s.hero_cards.last_reliable and set(hero_cards) != set(s.hero_cards.last_reliable):
                self._start_new_hand()
                s = self.state
            s.hero_cards.set_user(list(hero_cards))
        if big_blind is not None:
            s.big_blind, s.small_blind = big_blind, big_blind / 2
        if board is not None:
            s.board.set_user(list(board))
            s.street = Street.from_board_len(len(board))
        if pot is not None:
            s.pot.set_user(pot)
        hero = s.players.get(s.hero_seat)
        if hero is None:
            hero = s.players[s.hero_seat] = Player(seat=s.hero_seat, is_hero=True)
        if hero_stack is not None:
            hero.stack.set_user(hero_stack)
        if position:
            hero.position = position.upper()
        if opponents is not None or villain_stack is not None or to_call is not None or villain_position:
            n = opponents if opponents is not None else max(1, len(s.opponents()))
            opp = sorted([p for p in s.players.values() if not p.is_hero], key=lambda p: p.seat)
            while len(opp) < n:
                seat = max(s.players) + 1
                s.players[seat] = Player(seat=seat)
                opp.append(s.players[seat])
            for i, p in enumerate(opp):
                p.in_hand = i < n
                p.sitting_out = i >= n
                if villain_stack is not None:
                    p.stack.set_user(villain_stack)
                if villain_position and i == 0:
                    p.position = villain_position.upper()
            if to_call is not None:
                hero.bet.set_user(0.0)
                for i, p in enumerate(opp[:n]):
                    p.bet.set_user(to_call if i == 0 else 0.0)
                    if i == 0 and to_call > 0 and not any(a.seat == p.seat and a.street == s.street for a in s.actions):
                        self._add_action(p.seat, ActionType.BET if s.street != Street.PREFLOP else ActionType.RAISE,
                                         to_call, to_call, inferred=False)
        s.available_actions = self._available_actions()
        s.warnings[:] = [w for w in s.warnings if "уверенност" not in w]
        self._emit("manual", state=s.as_dict())
        return s

    def reset(self) -> None:
        self._start_new_hand()
