"""Opponent modeling: session statistics (VPIP / PFR / AF) and a profile."""
from __future__ import annotations

from dataclasses import dataclass, field

MIN_HANDS = 15


@dataclass
class OpponentStats:
    name: str
    hands: int = 0
    vpip_hands: int = 0
    pfr_hands: int = 0
    bets_raises: int = 0
    calls: int = 0
    folds_to_bet: int = 0
    faced_bets: int = 0

    @property
    def vpip(self) -> float | None:
        return self.vpip_hands / self.hands if self.hands else None

    @property
    def pfr(self) -> float | None:
        return self.pfr_hands / self.hands if self.hands else None

    @property
    def af(self) -> float | None:
        return self.bets_raises / self.calls if self.calls else (float(self.bets_raises) if self.bets_raises else None)

    @property
    def fold_to_bet(self) -> float | None:
        return self.folds_to_bet / self.faced_bets if self.faced_bets >= 5 else None

    def profile(self) -> "Profile":
        if self.hands < MIN_HANDS or self.vpip is None:
            return Profile("unknown", "нет данных (мало раздач) - используется стандартная модель", 1.0, 1.0)
        v, af = self.vpip, self.af or 1.0
        loose = v > 0.32
        tight = v < 0.18
        aggressive = af >= 2.0
        if loose and not aggressive:
            return Profile("calling_station", "лузово-пассивный (колл-станция)", range_factor=1.5, fold_factor=0.6)
        if loose and aggressive:
            return Profile("lag", "лузово-агрессивный (LAG)", range_factor=1.4, fold_factor=0.9)
        if tight and not aggressive:
            return Profile("nit", "тайтово-пассивный (нит)", range_factor=0.7, fold_factor=1.25)
        if tight and aggressive:
            return Profile("tag", "тайтово-агрессивный (TAG)", range_factor=0.85, fold_factor=1.05)
        return Profile("regular", "сбалансированный регуляр", 1.0, 1.0)

    def as_dict(self) -> dict:
        p = self.profile()
        return {"name": self.name, "hands": self.hands, "vpip": self.vpip, "pfr": self.pfr, "af": self.af,
                "fold_to_bet": self.fold_to_bet, "profile": p.key, "profile_text": p.text}


@dataclass
class Profile:
    key: str
    text: str
    range_factor: float = 1.0   # multiplies preflop range width
    fold_factor: float = 1.0    # multiplies modeled fold frequency


class OpponentModel:
    def __init__(self):
        self.stats: dict[str, OpponentStats] = {}

    def get(self, name: str) -> OpponentStats:
        key = name or "?"
        if key not in self.stats:
            self.stats[key] = OpponentStats(key)
        return self.stats[key]

    def ingest_hand(self, actions: list[dict], players: list[dict]) -> None:
        names = {p["seat"]: p.get("name") or f"seat{p['seat']}" for p in players if not p.get("is_hero")}
        for seat, name in names.items():
            st = self.get(name)
            st.hands += 1
            mine = [a for a in actions if a["seat"] == seat]
            pre = [a for a in mine if a["street"] == "preflop"]
            if any(a["type"] in ("call", "raise", "bet", "all_in") for a in pre):
                st.vpip_hands += 1
            if any(a["type"] in ("raise", "all_in") for a in pre):
                st.pfr_hands += 1
            for i, a in enumerate(actions):
                if a["seat"] != seat:
                    continue
                if a["type"] in ("bet", "raise", "all_in"):
                    st.bets_raises += 1
                elif a["type"] == "call":
                    st.calls += 1
                prev = [b for b in actions[:i] if b["street"] == a["street"] and b["seat"] != seat]
                if a["street"] != "preflop" and prev and prev[-1]["type"] in ("bet", "raise"):
                    st.faced_bets += 1
                    if a["type"] == "fold":
                        st.folds_to_bet += 1

    def as_dict(self) -> list[dict]:
        return [s.as_dict() for s in self.stats.values()]
