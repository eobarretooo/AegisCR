"""StateAssembler: one fixed-shape observation for decision models, identical for vision and simulator input.

Both sources first become a canonical ``MatchState``; the assembler then builds:
- ``entities``: up to N=64 rows sorted by distance to the river (the contested area first), zero-padded;
- ``global_vector``: clock, phase, elixir (ours, reserved, opponent interval), the six tower HP ratios, hand costs
  and availability, HUD validity;
- ``temporal``: time since the opponent's last play, opponent plays seen, entity count.
Field order and dtypes are fixed by the constants below, so a simulator observation and a vision observation have
exactly the same schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.geometry import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, RIVER_Y
from aegiscr.contracts.primitives import CanonicalCardID, MatchPhase, ScreenState, Team, TowerSlot
from aegiscr.contracts.schemas import EntityState, MatchState

MAX_ENTITIES = 64
ENTITY_FEATURES = ("x", "y", "is_ally", "kind", "card_index", "hp_ratio", "hp_measured", "vx", "vy", "uncertain", "missed_frames", "elixir_value")
GLOBAL_FEATURES = (
    "time_remaining_s", "phase", "in_match", "hud_valid", "ally_elixir", "reserved_elixir",
    "opp_elixir_min", "opp_elixir_mode", "opp_elixir_max",
    "ally_king_hp", "ally_left_hp", "ally_right_hp", "enemy_king_hp", "enemy_left_hp", "enemy_right_hp",
    "hand0_cost", "hand1_cost", "hand2_cost", "hand3_cost", "hand0_ok", "hand1_ok", "hand2_ok", "hand3_ok",
)
TEMPORAL_FEATURES = ("time_since_opp_play_s", "opp_plays_seen", "entity_count")
CARD_INDEX = {c: i + 1 for i, c in enumerate(CanonicalCardID)}  # 0 = padding
_PHASE = {MatchPhase.SINGLE_ELIXIR: 1.0, MatchPhase.DOUBLE_ELIXIR: 2.0, MatchPhase.TRIPLE_ELIXIR: 3.0, MatchPhase.TIEBREAKER: 4.0}


@dataclass(slots=True, frozen=True)
class AssembledObservation:
    entities: np.ndarray  # (MAX_ENTITIES, len(ENTITY_FEATURES)) float32
    entity_mask: np.ndarray  # (MAX_ENTITIES,) bool, True for real rows
    global_vector: np.ndarray  # (len(GLOBAL_FEATURES),) float32
    temporal: np.ndarray  # (len(TEMPORAL_FEATURES),) float32
    entity_ids: np.ndarray  # (MAX_ENTITIES,) int64, -1 for padding


def _entity_row(e: EntityState) -> list:
    info = CARD_CATALOG.get(e.card_id)
    return [
        e.position.x / ARENA_WIDTH_TILES, e.position.y / ARENA_HEIGHT_TILES, 1.0 if e.team == Team.ALLY else 0.0,
        float(int(e.kind)), float(CARD_INDEX.get(e.card_id, 0)), e.hp_ratio, float(e.hp_measured),
        e.velocity[0], e.velocity[1], float(e.is_uncertain), float(e.missed_frames),
        float(info.elixir) / max(info.count, 1) if info is not None and info.elixir else 0.0,
    ]


class StateAssembler:
    def __init__(self) -> None:
        self._opp_plays = 0

    def assemble(self, state: MatchState, opp_plays_seen: Optional[int] = None) -> AssembledObservation:
        ents: Sequence[EntityState] = sorted(state.entities, key=lambda e: (abs(e.position.y - RIVER_Y), e.entity_id))[:MAX_ENTITIES]
        table = np.zeros((MAX_ENTITIES, len(ENTITY_FEATURES)), np.float32)
        ids = np.full(MAX_ENTITIES, -1, np.int64)
        for i, e in enumerate(ents):
            table[i] = _entity_row(e)
            ids[i] = e.entity_id
        mask = ids >= 0

        towers = {(t.team, t.slot): t.hp_ratio for t in state.towers}
        tower_order = [(Team.ALLY, TowerSlot.KING), (Team.ALLY, TowerSlot.LEFT_PRINCESS), (Team.ALLY, TowerSlot.RIGHT_PRINCESS),
                       (Team.ENEMY, TowerSlot.KING), (Team.ENEMY, TowerSlot.LEFT_PRINCESS), (Team.ENEMY, TowerSlot.RIGHT_PRINCESS)]
        hand = list(state.hand)[:4] + [None] * (4 - len(state.hand[:4]))
        b = state.belief
        g = [
            state.time_remaining_s, _PHASE.get(state.phase, 0.0), float(state.screen_state == ScreenState.IN_MATCH), float(state.hud_valid),
            state.ally_elixir, state.reserved_elixir, b.opponent_elixir_min, b.opponent_elixir_mode, b.opponent_elixir_max,
            *[towers.get(k, 1.0) for k in tower_order],
            *[float(h.elixir_cost) if h is not None else 0.0 for h in hand],
            *[float(h.is_available) if h is not None else 0.0 for h in hand],
        ]
        temporal = [
            max(0.0, state.match_time_s - b.last_opponent_play_time_s) if b.last_opponent_play_time_s > 0 else -1.0,
            float(opp_plays_seen if opp_plays_seen is not None else self._opp_plays),
            float(len(state.entities)),
        ]
        return AssembledObservation(table, mask, np.asarray(g, np.float32), np.asarray(temporal, np.float32), ids)
