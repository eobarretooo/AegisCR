"""SimObserver: one seat's canonical MatchState from a RoyaleGym env, as the vision layer would deliver it.

The seat's own frame (own king at the bottom, y = 0 its backline; Red is rotated 180 degrees), crown towers as
TowerState (left / right as the seat sees them), troops / buildings / spells as entities (hidden enemy bodies
dropped), the seat's hand and elixir, and the opponent belief from the Phase 4 BeliefTracker fed only with what
the seat can see. Velocities come from consecutive observations of the same engine uid.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.geometry import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, SUBTILES_PER_TILE, TilePoint
from aegiscr.contracts.primitives import CardSlot, CanonicalCardID, EntityKind, MatchPhase, ScreenState, Team, TowerSlot
from aegiscr.contracts.schemas import EntityState, HandCard, MatchState, TowerState
from aegiscr.sim.recorder import _HIDDEN_BITS, _PHASE, SpellIds, _engine_kind, canonical_from_engine_name
from aegiscr.state.belief_tracker import BeliefTracker

_ENGINE_TROOP, _ENGINE_BUILDING = 0, 1  # royalegym EntityKind; 2 / 3 are king / princess towers (read as TowerState)
_SLOTS = (CardSlot.SLOT_0, CardSlot.SLOT_1, CardSlot.SLOT_2, CardSlot.SLOT_3)


class SimObserver:
    def __init__(self, env, team: int) -> None:
        if team not in (0, 1):
            raise ValueError(f"team must be 0 (blue) or 1 (red), got {team}")
        self.env, self.team = env, team
        self.names = {c.card_id: c.name for c in env.engine.cards()}
        self.reset()

    def reset(self) -> None:
        self.belief = BeliefTracker(start_elixir=6.0)
        self._last: Dict[int, Tuple[float, float, float]] = {}  # uid -> (t, x, y) in own-frame tiles
        self._spell_ids = SpellIds()

    def _own(self, x: float, y: float) -> Tuple[float, float]:
        tx, ty = x / SUBTILES_PER_TILE, y / SUBTILES_PER_TILE
        return (tx, ty) if self.team == 0 else (ARENA_WIDTH_TILES - tx, ARENA_HEIGHT_TILES - ty)

    def _card(self, engine_card_id: int) -> CanonicalCardID:
        return canonical_from_engine_name(self.names.get(engine_card_id, ""))

    def observe(self) -> MatchState:
        st = self.env.engine.state()
        t = st.tick * st.tick_ms / 1000.0
        phase = _PHASE.get(int(st.elixir_rate), MatchPhase.TRIPLE_ELIXIR)
        me, opp = st.players[self.team], st.players[1 - self.team]

        towers: List[TowerState] = []
        for owner, p in ((self.team, me), (1 - self.team, opp)):
            team = Team.ALLY if owner == self.team else Team.ENEMY
            # tower_hp is [king, left, right] in the OWNER's frame; the opponent's left is our right
            left, right = (1, 2) if owner == self.team else (2, 1)
            for slot, k in ((TowerSlot.KING, 0), (TowerSlot.LEFT_PRINCESS, left), (TowerSlot.RIGHT_PRINCESS, right)):
                hp, max_hp = int(p.tower_hp[k]), int(p.tower_max_hp[k])
                towers.append(TowerState(slot, team, max(hp, 0), max_hp, is_active=bool(p.king_active) if k == 0 else hp > 0, is_destroyed=hp <= 0))

        entities: List[EntityState] = []
        seen: Dict[int, Tuple[float, float, float]] = {}
        enemies: List[EntityState] = []
        for e in st.entities:
            if e.kind not in (_ENGINE_TROOP, _ENGINE_BUILDING) or e.card_id < 0:
                continue
            enemy = e.team != self.team
            if enemy and (e.status_flags & _HIDDEN_BITS):
                continue
            card = self._card(e.card_id)
            x, y = self._own(e.x, e.y)
            prev = self._last.get(int(e.uid))
            vel = (0.0, 0.0)
            if prev is not None and t > prev[0]:
                vel = ((x - prev[1]) / (t - prev[0]), (y - prev[2]) / (t - prev[0]))
            seen[int(e.uid)] = (t, x, y)
            # the engine's kind, not the catalog's: a Tombstone's skeletons carry the Tombstone's card id
            kind = EntityKind.BUILDING if e.kind == _ENGINE_BUILDING else EntityKind.TROOP
            ent = EntityState(int(e.uid), card, Team.ENEMY if enemy else Team.ALLY, kind, TilePoint(x, y), int(e.hp), int(e.max_hp), velocity=vel)
            entities.append(ent)
            if enemy:
                enemies.append(ent)
        spell_ids = self._spell_ids.step([(sp.team, sp.card_id, sp.aim_x, sp.aim_y) for sp in st.spells])
        for sp in st.spells:
            card = self._card(sp.card_id)
            x, y = self._own(sp.x, sp.y)
            ent = EntityState(spell_ids[(sp.team, sp.card_id, sp.aim_x, sp.aim_y)], card, Team.ENEMY if sp.team != self.team else Team.ALLY, EntityKind.SPELL, TilePoint(x, y), 0, 0)
            entities.append(ent)
            if sp.team != self.team:
                enemies.append(ent)
        # Zap / Freeze / Clone resolve inside the deploy tick and never reach st.spells; the camera still sees their
        # effect, so they are observed once at the deploy point (as in the recorder).
        live = {(sp.team, sp.card_id) for sp in st.spells}
        for r in self.env.last_results or ():
            card = self._card(r.card_id)
            if r.status != 0 or _engine_kind(card) != EntityKind.SPELL or (r.team, r.card_id) in live:
                continue
            x, y = self._own(r.x, r.y)
            ent = EntityState(3_000_000 + (r.tick * 16 + r.team * 8 + r.hand_slot) % 1_000_000, card,
                              Team.ENEMY if r.team != self.team else Team.ALLY, EntityKind.SPELL, TilePoint(x, y), 0, 0)
            entities.append(ent)
            if r.team != self.team:
                enemies.append(ent)
        self._last = seen

        self.belief.update_time(t, phase)
        self.belief.register_opponent_entities(enemies, t)

        bar = me.elixir_milli / 1000.0 - me.pending_cost
        hand = []
        for slot, (cid, cost) in enumerate(zip(me.hand, me.hand_costs)):
            if slot >= len(_SLOTS):
                break
            card = self._card(cid) if cid >= 0 else CanonicalCardID.EMPTY
            hand.append(HandCard(_SLOTS[slot], card, int(cost), is_available=cid >= 0 and 0 <= cost <= bar))
        upcoming = HandCard(CardSlot.NEXT_SLOT, self._card(me.next_card), int(CARD_CATALOG[self._card(me.next_card)].elixir or 0)) \
            if me.next_card >= 0 and self._card(me.next_card) in CARD_CATALOG else None

        regular_s = st.regular_ticks * st.tick_ms / 1000.0
        total_s = (st.regular_ticks + st.overtime_ticks) * st.tick_ms / 1000.0
        remaining = (regular_s - t) if t < regular_s else (total_s - t)
        return MatchState(
            match_time_s=t, time_remaining_s=max(0.0, remaining), phase=phase, screen_state=ScreenState.IN_MATCH,
            ally_elixir=me.elixir_milli / 1000.0, hud_valid=True, reserved_elixir=float(me.pending_cost),
            hand=tuple(hand), upcoming_card=upcoming, towers=tuple(towers), entities=tuple(entities),
            belief=self.belief.belief_state, tick=int(st.tick),
        )


def observers(env) -> Tuple[SimObserver, SimObserver]:
    return SimObserver(env, 0), SimObserver(env, 1)
