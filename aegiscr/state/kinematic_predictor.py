"""KinematicPredictor: where entities will be after a deploy horizon (concept after ClashAI ``extrapolate``).

Measured velocity (from the tracker) is extrapolated linearly; a troop whose velocity is not known yet walks its
lane at the catalog speed: ground troops head for their side's bridge before crossing the river, flyers go
straight towards the nearest enemy crown tower. Buildings and spells do not move. Knockback / pull effects are not
modelled (no measured values yet).
"""

from __future__ import annotations

import math
from typing import Dict, Sequence, Tuple

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.geometry import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, LEFT_BRIDGE_X, RIGHT_BRIDGE_X, RIVER_Y, TilePoint
from aegiscr.contracts.primitives import EntityKind, Team
from aegiscr.contracts.schemas import EntityState

# Crown tower centres in tiles (ally at the bottom), used as walking targets.
ALLY_TOWERS = ((3.5, 6.5), (14.5, 6.5), (9.0, 3.0))
ENEMY_TOWERS = ((3.5, 25.5), (14.5, 25.5), (9.0, 29.0))
DEFAULT_SPEED_TILES_S = 1.0
MIN_MEASURED_SPEED = 0.2  # below this the tracker velocity is treated as "not moving yet"


def _clamp(x: float, y: float) -> TilePoint:
    return TilePoint(min(max(x, 0.0), float(ARENA_WIDTH_TILES)), min(max(y, 0.0), float(ARENA_HEIGHT_TILES)))


def _lane_waypoint(ent: EntityState) -> Tuple[float, float]:
    """Next point a ground troop walks to: its bridge until it has crossed, then the nearest enemy tower."""
    x, y = ent.position.x, ent.position.y
    attacking_down = ent.team == Team.ENEMY
    crossed = y < RIVER_Y - 1.0 if attacking_down else y > RIVER_Y + 1.0
    if not crossed:
        bridge_x = LEFT_BRIDGE_X if x < ARENA_WIDTH_TILES / 2 else RIGHT_BRIDGE_X
        return bridge_x, (RIVER_Y - 1.5 if attacking_down else RIVER_Y + 1.5)
    targets = ALLY_TOWERS if attacking_down else ENEMY_TOWERS
    return min(targets, key=lambda t: math.hypot(t[0] - x, t[1] - y))


def predict_position(ent: EntityState, horizon_s: float) -> TilePoint:
    """Position of one entity horizon_s seconds ahead."""
    if ent.kind in (EntityKind.BUILDING, EntityKind.SPELL, EntityKind.TOWER) or horizon_s <= 0:
        return ent.position
    vx, vy = ent.velocity
    if math.hypot(vx, vy) >= MIN_MEASURED_SPEED:
        return _clamp(ent.position.x + vx * horizon_s, ent.position.y + vy * horizon_s)
    info = CARD_CATALOG.get(ent.card_id)
    speed = info.speed_tiles_s if info is not None and info.speed_tiles_s else DEFAULT_SPEED_TILES_S
    x, y, left = ent.position.x, ent.position.y, speed * horizon_s
    for _ in range(3):  # bridge, then tower
        if left <= 0:
            break
        if info is not None and info.flying:
            targets = ALLY_TOWERS if ent.team == Team.ENEMY else ENEMY_TOWERS
            tx, ty = min(targets, key=lambda t: math.hypot(t[0] - x, t[1] - y))
        else:
            tx, ty = _lane_waypoint(EntityState(ent.entity_id, ent.card_id, ent.team, ent.kind, TilePoint(x, y), 0, 0))
        d = math.hypot(tx - x, ty - y)
        if d < 1e-6:
            break
        step = min(left, d)
        x, y = x + (tx - x) * step / d, y + (ty - y) * step / d
        left -= step
    return _clamp(x, y)


class KinematicPredictor:
    """Predicts every entity's position at a fixed horizon (default 1.1 s ~ 22 ticks, the deploy delay)."""

    def __init__(self, horizon_s: float = 1.1) -> None:
        self.horizon_s = horizon_s

    def predict(self, entities: Sequence[EntityState], horizon_s: float | None = None) -> Dict[int, TilePoint]:
        h = self.horizon_s if horizon_s is None else horizon_s
        return {e.entity_id: predict_position(e, h) for e in entities}
