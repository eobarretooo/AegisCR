"""Records RoyaleSim matches as ground truth for the state layer (opponent elixir, plays, visible entities).

Both sides play random legal actions (a reproducible stand-in for opponents, not a strength model). Each decision
step stores the TRUE red elixir and red plays, and the red entities a camera could see (underground / invisible /
hidden bodies are dropped), already in AegisCR conventions: tiles, our side at the bottom, red = Team.ENEMY.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.geometry import SUBTILES_PER_TILE, TilePoint
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, MatchPhase, Team
from aegiscr.contracts.schemas import EntityState

HOG_26 = ("HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log")
_HIDDEN_BITS = 0b111  # underground | invisible | hidden (royalesim.STATUS_BITS order)
_PHASE = {1: MatchPhase.SINGLE_ELIXIR, 2: MatchPhase.DOUBLE_ELIXIR, 3: MatchPhase.TRIPLE_ELIXIR}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


_CANON_BY_NORM = {_norm(c.value): c for c in CanonicalCardID} | {_norm(c.name): c for c in CanonicalCardID}


def canonical_from_engine_name(name: str) -> CanonicalCardID:
    return _CANON_BY_NORM.get(_norm(name), CanonicalCardID.UNKNOWN)


class SpellIds:
    """Per-cast ids for spells, which have no engine uid: a (card, aim point) keeps its id while the spell stays on
    the board, and a new cast at the same aim point after the previous one ended gets a new id."""

    def __init__(self, base: int = 2_000_000) -> None:
        self._live: Dict[tuple, int] = {}
        self._next = base

    def step(self, keys: Sequence[tuple]) -> Dict[tuple, int]:
        live: Dict[tuple, int] = {}
        for k in keys:
            if k not in live:
                if k in self._live:
                    live[k] = self._live[k]
                else:
                    live[k] = self._next
                    self._next += 1
        self._live = live
        return live


@dataclass(slots=True)
class SimStep:
    time_s: float
    phase: MatchPhase
    true_enemy_elixir: float
    enemy_plays: List[CanonicalCardID]
    visible_enemies: List[EntityState]
    true_enemy_hand: List[CanonicalCardID] = field(default_factory=list)


@dataclass(slots=True)
class SimMatch:
    seed: int
    enemy_deck: List[CanonicalCardID]
    steps: List[SimStep] = field(default_factory=list)


def _engine_kind(card: CanonicalCardID) -> EntityKind:
    info = CARD_CATALOG.get(card)
    return info.kind if info is not None else EntityKind.TROOP


def record_match(
    seed: int, enemy_deck: Optional[Sequence[str]] = None, plays_per_s: float = 0.3, sample_ms: int = 100, max_seconds: float = 400.0
) -> SimMatch:
    """Plays one match (random legal actions on both sides, ~plays_per_s attempts per second each) and returns ground
    truth sampled every sample_ms (100 ms ~ the vision rate; brief spells like Zap vanish between 500 ms samples)."""
    from royalegym import make_env
    from royalegym.env import NOOP

    rng = np.random.default_rng(seed)
    probe = make_env(deck=list(HOG_26))
    names = {c.card_id: c.name for c in probe.engine.cards()}
    if enemy_deck is None:
        playable = [c.name for c in probe.engine.cards() if c.elixir and canonical_from_engine_name(c.name) != CanonicalCardID.UNKNOWN]
        enemy_deck = list(rng.choice(playable, size=8, replace=False))
    env = make_env(deck=[list(HOG_26), list(enemy_deck)], decision_ms=sample_ms)
    play_prob = plays_per_s * sample_ms / 1000.0
    max_steps = int(max_seconds * 1000 / sample_ms)
    env.reset(seed=seed)
    match = SimMatch(seed=seed, enemy_deck=[canonical_from_engine_name(n) for n in enemy_deck])
    spell_ids = SpellIds()
    for _ in range(max_steps):
        actions = {}
        for agent in env.agents:
            legal = np.flatnonzero(env.action_masks(agent))
            legal = legal[legal != NOOP]
            actions[agent] = int(rng.choice(legal)) if len(legal) and rng.random() < play_prob else NOOP
        env.step(actions)
        st = env.engine.state()
        plays = [
            canonical_from_engine_name(names.get(r.card_id, ""))
            for r in env.last_results
            if r.team == 1 and r.status == 0
        ]
        visible = []
        for e in st.entities:
            if e.team != 1 or e.card_id < 0 or (e.status_flags & _HIDDEN_BITS):
                continue
            card = canonical_from_engine_name(names.get(e.card_id, ""))
            visible.append(EntityState(
                entity_id=int(e.uid), card_id=card, team=Team.ENEMY, kind=_engine_kind(card),
                position=TilePoint(e.x / SUBTILES_PER_TILE, e.y / SUBTILES_PER_TILE),
                hp=int(e.hp), max_hp=int(e.max_hp),
            ))
        red_spells = [sp for sp in st.spells if sp.team == 1]
        ids = spell_ids.step([(sp.card_id, sp.aim_x, sp.aim_y) for sp in red_spells])
        for sp in red_spells:
            card = canonical_from_engine_name(names.get(sp.card_id, ""))
            visible.append(EntityState(
                entity_id=ids[(sp.card_id, sp.aim_x, sp.aim_y)], card_id=card, team=Team.ENEMY, kind=EntityKind.SPELL,
                position=TilePoint(sp.x / SUBTILES_PER_TILE, sp.y / SUBTILES_PER_TILE), hp=0, max_hp=0,
            ))
        # Zap / Freeze / Clone resolve inside the deploy tick and never reach st.spells; the camera still sees their
        # effect, so they are observed once at the deploy point.
        live_spells = {sp.card_id for sp in st.spells if sp.team == 1}
        for r in env.last_results:
            card = canonical_from_engine_name(names.get(r.card_id, ""))
            if r.team == 1 and r.status == 0 and _engine_kind(card) == EntityKind.SPELL and r.card_id not in live_spells:
                visible.append(EntityState(
                    entity_id=3_000_000 + (r.tick * 8 + r.hand_slot) % 1_000_000, card_id=card, team=Team.ENEMY,
                    kind=EntityKind.SPELL, position=TilePoint(r.x / SUBTILES_PER_TILE, r.y / SUBTILES_PER_TILE), hp=0, max_hp=0,
                ))
        match.steps.append(SimStep(
            time_s=st.tick * st.tick_ms / 1000.0,
            phase=_PHASE.get(int(st.elixir_rate), MatchPhase.TRIPLE_ELIXIR),
            true_enemy_elixir=st.players[1].elixir_milli / 1000.0,
            enemy_plays=plays,
            visible_enemies=visible,
            true_enemy_hand=[canonical_from_engine_name(names.get(c, "")) for c in st.players[1].hand],
        ))
        if not env.agents:
            break
    return match


@dataclass(slots=True)
class VisionNoise:
    """Vision-like degradation of the observed entity stream (VisionDegradationSim)."""
    miss_prob: float = 0.10  # a visible body is not reported this step
    unknown_prob: float = 0.05  # a body's card is unreadable for its whole life
    wrong_card_prob: float = 0.03  # a body is read as another card for its whole life
    id_switch_prob: float = 0.02  # per step, a track gets a fresh id (tracker identity switch)
    first_seen_delay_steps: int = 2  # new bodies appear up to this many steps late


def degrade(match: SimMatch, noise: VisionNoise, seed: int) -> List[List[EntityState]]:
    """Per-step observed entities after applying the noise model; truth in match is left untouched."""
    rng = np.random.default_rng(seed + 10_000)
    cards = [c for c in CARD_CATALOG if c not in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY)]
    fate: Dict[int, Tuple[CanonicalCardID, int, int]] = {}  # uid -> (observed card, delay, id offset)
    next_alias = 10**7
    out = []
    for step in match.steps:
        seen = []
        for e in step.visible_enemies:
            if e.entity_id not in fate:
                r = rng.random()
                card = CanonicalCardID.UNKNOWN if r < noise.unknown_prob else (
                    cards[int(rng.integers(len(cards)))] if r < noise.unknown_prob + noise.wrong_card_prob else e.card_id)
                fate[e.entity_id] = (card, int(rng.integers(noise.first_seen_delay_steps + 1)), e.entity_id)
            card, delay, alias = fate[e.entity_id]
            if delay > 0:
                fate[e.entity_id] = (card, delay - 1, alias)
                continue
            if rng.random() < noise.id_switch_prob:
                alias = next_alias
                next_alias += 1
                fate[e.entity_id] = (card, 0, alias)
            if rng.random() < noise.miss_prob:
                continue
            seen.append(EntityState(entity_id=alias, card_id=card, team=e.team, kind=e.kind, position=e.position,
                                    hp=e.hp, max_hp=e.max_hp))
        out.append(seen)
    return out
