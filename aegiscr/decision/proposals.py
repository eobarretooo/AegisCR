"""Shared vocabulary of the tactical layer (layer 3): proposals, board helpers and legal-tile search.

A module never acts. It proposes a bonus for one play (slot + tile) or for waiting, with a reason, and the
TacticalComposer adds the bonuses to the policy's scores. Every number a module adds is therefore auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from aegiscr.contracts.card_roles import PRINCESS_RANGE_TILES, cost, info
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, Team, TowerSlot
from aegiscr.contracts.schemas import EntityState, MatchState
from aegiscr.decision.legal_mask import TILES_X, TILES_Y
from aegiscr.state.kinematic_predictor import ALLY_TOWERS, ENEMY_TOWERS

LANE_X = {"left": 3.5, "right": 14.5}
OWN_FRONT_ROW = 14  # last own-half tile row a troop may use (measured on the engine mask: rows 0..14)
_CELL_X = np.tile(np.arange(TILES_X) + 0.5, TILES_Y)
_CELL_Y = np.repeat(np.arange(TILES_Y) + 0.5, TILES_X)


@dataclass(slots=True, frozen=True)
class Proposal:
    slot: Optional[int]  # None = wait
    tx: Optional[int]
    ty: Optional[int]
    bonus: float
    module: str
    reason: str
    trigger_ids: Tuple[int, ...] = field(default=())  # entities that motivated it (the shield checks them)


def lane_of(x: float) -> str:
    return "left" if x < 9.0 else "right"


def hand(state: MatchState) -> List[Tuple[int, CanonicalCardID, float]]:
    """(slot, card, cost) of every playable card in hand."""
    return [(i, h.card_id, float(h.elixir_cost)) for i, h in enumerate(state.hand[:4])
            if h.is_available and h.card_id not in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY)]


def units(state: MatchState, team: Team) -> List[EntityState]:
    return [e for e in state.entities if e.team == team and e.kind in (EntityKind.TROOP, EntityKind.BUILDING)]


def body_value(e: EntityState) -> float:
    """Elixir the body is worth now: its card's cost shared by its bodies, scaled by remaining HP."""
    i = info(e.card_id)
    per = cost(e.card_id) / max(i.count if i is not None else 1, 1)
    return per * (e.hp_ratio if e.max_hp > 0 else 1.0)


def alive_towers(state: MatchState, team: Team) -> dict:
    out = {}
    for t in state.towers:
        if t.team == team and not t.is_destroyed and t.hp > 0:
            out[t.slot] = t
    return out


def tower_xy(team: Team, slot: TowerSlot) -> Tuple[float, float]:
    towers = ALLY_TOWERS if team == Team.ALLY else ENEMY_TOWERS
    return towers[{TowerSlot.LEFT_PRINCESS: 0, TowerSlot.RIGHT_PRINCESS: 1, TowerSlot.KING: 2}[slot]]


def double_cover_tile(state: MatchState, toward: str) -> Optional[Tuple[int, int]]:
    """Centre tile closest to the river that BOTH alive ally princess towers reach (the pull zone), measured from
    the tower positions and range, not a fixed tile; toward picks the centre column on the threatened side."""
    alive = alive_towers(state, Team.ALLY)
    if TowerSlot.LEFT_PRINCESS not in alive or TowerSlot.RIGHT_PRINCESS not in alive:
        return None
    tx = 8 if toward == "left" else 9
    towers = [tower_xy(Team.ALLY, s) for s in (TowerSlot.LEFT_PRINCESS, TowerSlot.RIGHT_PRINCESS)]
    for ty in range(OWN_FRONT_ROW, -1, -1):
        if all(np.hypot(tx + 0.5 - x, ty + 0.5 - y) <= PRINCESS_RANGE_TILES for x, y in towers):
            return tx, ty
    return None


def nearest_legal(row: np.ndarray, x: float, y: float, max_dist: float = 3.0) -> Optional[Tuple[int, int]]:
    """Legal tile (of one slot's 576-cell row) nearest to (x, y), within max_dist tiles."""
    legal = np.flatnonzero(row)
    if len(legal) == 0:
        return None
    d = np.hypot(_CELL_X[legal] - x, _CELL_Y[legal] - y)
    k = int(np.argmin(d))
    if d[k] > max_dist:
        return None
    ty, tx = divmod(int(legal[k]), TILES_X)
    return tx, ty


def clusters(bodies: Sequence[EntityState], radius: float = 2.5) -> List[List[EntityState]]:
    """Greedy grouping of bodies within radius of a seed, largest first."""
    left, out = list(bodies), []
    while left:
        seed = left.pop(0)
        group = [seed] + [b for b in left if np.hypot(b.position.x - seed.position.x, b.position.y - seed.position.y) <= radius]
        left = [b for b in left if b not in group]
        out.append(group)
    return sorted(out, key=len, reverse=True)
