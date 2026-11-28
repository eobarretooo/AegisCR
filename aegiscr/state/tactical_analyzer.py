"""TacticalAnalyzer: per-lane threat, time-to-tower, elixir balance, win conditions, king and counter windows.

Threat follows the "cost of ignoring" idea (concept after ClashAI ``threat_value``; clean-room): a unit's threat is
its elixir value weighted by how far into our half it already is and by how soon it reaches a tower.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.primitives import CanonicalCardID as C, EntityKind, Team, TowerSlot
from aegiscr.contracts.schemas import MatchState
from aegiscr.state.kinematic_predictor import ALLY_TOWERS, DEFAULT_SPEED_TILES_S, ENEMY_TOWERS

# Cards whose job is to reach and damage towers (gameplay convention, used for "win condition present").
WIN_CONDITIONS = frozenset({
    C.HOG_RIDER, C.GOLEM, C.GIANT, C.ROYAL_GIANT, C.BALLOON, C.LAVA_HOUND, C.X_BOW, C.MORTAR, C.GRAVEYARD,
    C.GOBLIN_BARREL, C.MINER, C.RAM_RIDER, C.BATTLE_RAM, C.WALL_BREAKERS, C.ROYAL_HOGS, C.ELIXIR_GOLEM,
    C.GOBLIN_GIANT, C.ELECTRO_GIANT, C.GOBLIN_DRILL, C.SKELETON_BARREL, C.THREE_MUSKETEERS, C.SPARKY,
})
LANES = ("left", "right")


@dataclass(slots=True, frozen=True)
class LaneReport:
    lane: str
    enemy_threat: float  # elixir-weighted threat of enemy units in this lane
    ally_presence: float  # elixir value of our units in this lane
    enemy_eta_s: Optional[float]  # seconds until the first enemy unit reaches our tower in this lane
    ally_eta_s: Optional[float]  # same for our units towards their tower
    enemy_win_condition: bool
    ally_win_condition: bool


@dataclass(slots=True, frozen=True)
class TacticalReport:
    lanes: Tuple[LaneReport, LaneReport]
    elixir_balance: float  # our elixir minus the opponent's estimate (mode)
    elixir_balance_worst: float  # against the opponent's upper bound
    ally_king_active: bool
    enemy_king_active: bool
    counter_attack_lane: Optional[str]  # a lane where our surviving units can push while the opponent is low


def _lane(x: float) -> str:
    return "left" if x < 9.0 else "right"


def _value(card: C) -> float:
    info = CARD_CATALOG.get(card)
    return float(info.elixir) / max(info.count, 1) if info is not None and info.elixir else 1.0


def _eta(x: float, y: float, speed: float, towers: Sequence[Tuple[float, float]]) -> float:
    return min(math.hypot(tx - x, ty - y) for tx, ty in towers) / max(speed, 0.1)


def analyze(state: MatchState) -> TacticalReport:
    """Tactical summary of a MatchState; uncertain entities count at half weight."""
    lane_data: Dict[str, Dict[str, object]] = {
        l: {"threat": 0.0, "presence": 0.0, "eeta": None, "aeta": None, "ewc": False, "awc": False} for l in LANES
    }
    for e in state.entities:
        if e.kind in (EntityKind.TOWER,):
            continue
        d = lane_data[_lane(e.position.x)]
        weight = 0.5 if e.is_uncertain else 1.0
        info = CARD_CATALOG.get(e.card_id)
        speed = info.speed_tiles_s if info is not None and info.speed_tiles_s else DEFAULT_SPEED_TILES_S
        if e.team == Team.ENEMY:
            depth = min(1.0, max(0.0, (32.0 - e.position.y) / 32.0))  # deeper into our half -> closer to 1
            d["threat"] = float(d["threat"]) + weight * _value(e.card_id) * (0.5 + depth)
            if e.kind == EntityKind.TROOP:
                eta = _eta(e.position.x, e.position.y, speed, ALLY_TOWERS)
                d["eeta"] = eta if d["eeta"] is None else min(float(d["eeta"]), eta)
            d["ewc"] = bool(d["ewc"]) or e.card_id in WIN_CONDITIONS
        elif e.team == Team.ALLY:
            d["presence"] = float(d["presence"]) + weight * _value(e.card_id)
            if e.kind == EntityKind.TROOP:
                eta = _eta(e.position.x, e.position.y, speed, ENEMY_TOWERS)
                d["aeta"] = eta if d["aeta"] is None else min(float(d["aeta"]), eta)
            d["awc"] = bool(d["awc"]) or e.card_id in WIN_CONDITIONS
    lanes = tuple(
        LaneReport(l, round(float(d["threat"]), 3), round(float(d["presence"]), 3),
                   None if d["eeta"] is None else round(float(d["eeta"]), 2),
                   None if d["aeta"] is None else round(float(d["aeta"]), 2), bool(d["ewc"]), bool(d["awc"]))
        for l, d in lane_data.items()
    )
    kings = {(t.team, t.slot): t for t in state.towers}
    ally_king = kings.get((Team.ALLY, TowerSlot.KING))
    enemy_king = kings.get((Team.ENEMY, TowerSlot.KING))
    belief = state.belief
    available = state.ally_elixir - state.reserved_elixir
    counter = None
    if belief.opponent_elixir_max < 4.0:
        candidates = [r for r in lanes if r.ally_presence >= 2.0 and r.enemy_threat < 1.0]
        if candidates:
            counter = max(candidates, key=lambda r: r.ally_presence).lane
    return TacticalReport(
        lanes=lanes,  # type: ignore[arg-type]
        elixir_balance=round(available - belief.opponent_elixir_mode, 2),
        elixir_balance_worst=round(available - belief.opponent_elixir_max, 2),
        ally_king_active=bool(ally_king and (ally_king.is_active or ally_king.hp < ally_king.max_hp)),
        enemy_king_active=bool(enemy_king and (enemy_king.is_active or enemy_king.hp < enemy_king.max_hp)),
        counter_attack_lane=counter,
    )


class TacticalAnalyzer:
    def analyze(self, state: MatchState) -> TacticalReport:
        return analyze(state)
