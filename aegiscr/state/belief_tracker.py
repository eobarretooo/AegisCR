"""BeliefTracker: causal model of the opponent's hidden elixir and card cycle, from what is visible only.

Elixir accounting (concept after ClashAI ``opp_elixir_count``; clean-room): elixir starts at a known value,
regenerates at a fixed rate per phase (1x / 2x / 3x), is capped at 10 (regeneration while capped is lost) and
drops by each play's cost. A play the estimate cannot afford proves the estimate was low, so it is re-based up
to that cost. A play we never saw leaves the estimate high; nothing truth-blind can correct that, which is why
the interval keeps a lower bound for plays whose cost we could not price.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import CanonicalCardID, MatchPhase
from aegiscr.contracts.schemas import BeliefState, EntityState

# Units that spawner cards keep producing when vision labels them as their own card: a new body of these near a
# live spawner is not a new play. Source: docs/architecture/VISION_SYSTEM_DESIGN.md / ClashAI card mechanics.
SPAWNER_CHILDREN = {
    CanonicalCardID.TOMBSTONE: CanonicalCardID.SKELETONS,
    CanonicalCardID.GRAVEYARD: CanonicalCardID.SKELETONS,
    CanonicalCardID.WITCH: CanonicalCardID.SKELETONS,
    CanonicalCardID.NIGHT_WITCH: CanonicalCardID.BATS,
    CanonicalCardID.GOBLIN_HUT: CanonicalCardID.SPEAR_GOBLINS,
    CanonicalCardID.BARBARIAN_HUT: CanonicalCardID.BARBARIANS,
    CanonicalCardID.FURNACE: CanonicalCardID.FIRE_SPIRIT,
}
# Cards whose spawned or split bodies the engine labels with the card itself: their extra bodies are not new plays,
# however many, while the rolling window lasts (Graveyard skeletons, a Golem's golemites, a hut's goblins).
BODY_SPAWNERS = frozenset(SPAWNER_CHILDREN) | {
    CanonicalCardID.GOLEM, CanonicalCardID.LAVA_HOUND, CanonicalCardID.ELIXIR_GOLEM, CanonicalCardID.SKELETON_BARREL,
    CanonicalCardID.GOBLIN_DRILL,
}
SPAWN_RADIUS_TILES = 3.5
# Rolling window joining bodies of one play: 5 s (ClashAI corpus: no same-card replay within 5.5 s; Graveyard
# keeps dropping skeletons every 0.5 s for 10 s, so the window restarts at each body).
SWARM_WINDOW_S = 5.0
SPAWN_MEMORY_S = 3.0  # a parent body counts for its children up to this long after it was last seen
REID_MEMORY_S = 3.0  # a body that vanished this recently can reappear under a new track id
REID_RADIUS_TILES = 2.5

# Fixed elixir cost per card from the generated catalog; variable-cost cards (Mirror) are absent.
CARD_ELIXIR_COSTS: Dict[CanonicalCardID, int] = {
    card: info.elixir for card, info in CARD_CATALOG.items() if info.elixir is not None
}
_UNKNOWN_COST_MEAN = sum(CARD_ELIXIR_COSTS.values()) / len(CARD_ELIXIR_COSTS)
_UNKNOWN_COST_MAX = float(max(CARD_ELIXIR_COSTS.values()))

MAX_ELIXIR = 10.0
# Regeneration: 1 elixir per 2.8 s at 1x (measured in the RoyaleSim engine: 17.856 milli-elixir per 50 ms tick),
# twice / three times as fast at 2x / 3x.
REGEN_PER_S = {MatchPhase.SINGLE_ELIXIR: 1.0 / 2.8, MatchPhase.DOUBLE_ELIXIR: 2.0 / 2.8, MatchPhase.TRIPLE_ELIXIR: 3.0 / 2.8}
# Starting elixir: 6.0 measured in the RoyaleSim engine at tick 0; not yet measured on the live game.
DEFAULT_START_ELIXIR = 6.0


class BeliefTracker:
    """Strict fog-of-war belief about the opponent.

    - Only confirmed enemy tracks are used; each entity_id is charged at most once.
    - Elixir interval: ``mode`` is the accounting estimate, ``max`` assumes no play was missed or under-priced,
      ``min`` also charges every unidentified play at the most expensive card.
    - Bodies of one play (swarms within ``spawn_dedup_window_s``) and bodies produced by a spawner are one play;
      spawned bodies are recognised either by a live spawner nearby (vision labels) or by a higher-max-HP body of
      the same card on the board (engine labels the children with the parent's card).
    - Cycle: the last 4 plays are not in hand; with the whole deck known the hand is the other 4 cards.
    """

    def __init__(self, start_elixir: float = DEFAULT_START_ELIXIR) -> None:
        self.start_elixir = start_elixir
        self.reset()

    def reset(self) -> None:
        """Clean state for a new match."""
        self._known_deck: List[CanonicalCardID] = [CanonicalCardID.UNKNOWN] * 8
        self._cycle_queue: List[CanonicalCardID] = []  # last plays, oldest first, at most 4
        self._elixir_min = self._elixir_mode = self._elixir_max = self.start_elixir
        self._last_update_time_s: Optional[float] = None
        self._last_play_time_s = 0.0
        self._registered_entity_ids: Set[int] = set()
        self._recent_enemy_spawns: Dict[CanonicalCardID, Tuple[float, int]] = {}  # card -> (last body seen, bodies)
        self._max_hp_seen: Dict[CanonicalCardID, Tuple[int, float]] = {}  # card -> (max_hp, last seen time)
        self._last_seen: Dict[int, Tuple[CanonicalCardID, TilePoint, float]] = {}  # entity id -> card, position, time
        self.rebases = 0
        self.plays: List[Tuple[float, CanonicalCardID]] = []

    @property
    def belief_state(self) -> BeliefState:
        return BeliefState(
            known_opponent_deck=tuple(self._known_deck),
            opponent_elixir_min=round(self._elixir_min, 2),
            opponent_elixir_mode=round(self._elixir_mode, 2),
            opponent_elixir_max=round(self._elixir_max, 2),
            opponent_cycle_queue=tuple(self._cycle_queue),
            last_opponent_play_time_s=self._last_play_time_s,
            predicted_hand=self.predicted_hand(),
            opponent_plays_seen=len(self.plays),
        )

    def predicted_hand(self) -> Tuple[CanonicalCardID, ...]:
        """Known deck cards not among the last 4 plays (the opponent's hand once the deck is fully known)."""
        return tuple(c for c in self._known_deck if c != CanonicalCardID.UNKNOWN and c not in self._cycle_queue[-4:])

    def update_time(self, current_time_s: float, phase: MatchPhase = MatchPhase.SINGLE_ELIXIR) -> None:
        """Passive regeneration from the last update to current_time_s at the phase's rate (capped at 10)."""
        if self._last_update_time_s is None:
            self._last_update_time_s = current_time_s
            return
        dt = current_time_s - self._last_update_time_s
        self._last_update_time_s = current_time_s
        if dt <= 0:
            return
        gain = dt * REGEN_PER_S.get(phase, REGEN_PER_S[MatchPhase.TRIPLE_ELIXIR])
        self._elixir_min = min(MAX_ELIXIR, self._elixir_min + gain)
        self._elixir_mode = min(MAX_ELIXIR, self._elixir_mode + gain)
        self._elixir_max = min(MAX_ELIXIR, self._elixir_max + gain)

    def register_opponent_entities(
        self,
        entities: Sequence[EntityState],
        current_time_s: float,
        spawn_dedup_window_s: float = SWARM_WINDOW_S,
    ) -> List[CanonicalCardID]:
        """Charges new opponent plays seen among confirmed enemy entities; returns the cards charged.

        A new entity id is NOT a new play when it is: the same body under a new track id (same card, close to a body
        seen moments ago); a body spawned by another (lower max HP than a body of the same card on the board, or the
        spawn of a live spawner); or another body of the same play (same card within a rolling swarm window).
        """
        detected: List[CanonicalCardID] = []
        enemies = [e for e in entities if e.team == 1]
        spawners = [e for e in enemies if e.card_id in SPAWNER_CHILDREN]
        # Record every body's max HP first, so a parent seen in this frame protects its children in this frame.
        for ent in enemies:
            if ent.max_hp > 0:
                prev = self._max_hp_seen.get(ent.card_id)
                if prev is None or ent.max_hp >= prev[0] or current_time_s - prev[1] > SPAWN_MEMORY_S:
                    self._max_hp_seen[ent.card_id] = (ent.max_hp, current_time_s)
        recent = {eid: v for eid, v in self._last_seen.items() if current_time_s - v[2] <= REID_MEMORY_S}
        for ent in enemies:
            card, pos = ent.card_id, ent.position
            known = ent.entity_id in self._registered_entity_ids
            self._last_seen[ent.entity_id] = (card, pos, current_time_s)
            if known:
                continue
            self._registered_entity_ids.add(ent.entity_id)
            if card == CanonicalCardID.EMPTY:
                continue
            near = [
                c for eid, (c, p, _t) in recent.items()
                if eid != ent.entity_id and ((p.x - pos.x) ** 2 + (p.y - pos.y) ** 2) ** 0.5 <= REID_RADIUS_TILES
            ]
            if card == CanonicalCardID.UNKNOWN:
                if near:
                    continue  # most likely a known body read as unknown
            else:
                if card in near:
                    continue  # same body, new track id
                if any(
                    SPAWNER_CHILDREN[s.card_id] == card
                    and ((s.position.x - pos.x) ** 2 + (s.position.y - pos.y) ** 2) ** 0.5 <= SPAWN_RADIUS_TILES
                    for s in spawners
                ):
                    continue
                parent = self._max_hp_seen.get(card)
                if parent is not None and 0 < ent.max_hp < parent[0] and current_time_s - parent[1] <= SPAWN_MEMORY_S:
                    continue  # spawned by a bigger body of the same card
                last, bodies = self._recent_enemy_spawns.get(card, (float("-inf"), 0))
                info = CARD_CATALOG.get(card)
                cap = float("inf") if card in BODY_SPAWNERS else max(1, info.count if info else 1)
                if current_time_s - last < spawn_dedup_window_s and bodies < cap:
                    self._recent_enemy_spawns[card] = (current_time_s, bodies + 1)  # rolling: every body extends it
                    continue  # another body of the same play
                # past the card's body count (a second Knight, a Mirror copy) it is a new play
                self._recent_enemy_spawns[card] = (current_time_s, 1)
            detected.append(card)
            self._register_card_played(card, current_time_s)
        return detected

    def _register_card_played(self, card: CanonicalCardID, current_time_s: float) -> None:
        self._last_play_time_s = current_time_s
        self.plays.append((current_time_s, card))
        if card == CanonicalCardID.UNKNOWN:
            # Unidentified play: mode pays the average card, min the most expensive one, max nothing.
            self._elixir_mode = max(0.0, self._elixir_mode - _UNKNOWN_COST_MEAN)
            self._elixir_min = max(0.0, self._elixir_min - _UNKNOWN_COST_MAX)
            return

        mirrored = bool(self._cycle_queue) and self._cycle_queue[-1] == card
        if mirrored and CanonicalCardID.MIRROR not in self._known_deck:
            # The same card twice in a row is impossible in an 8-card cycle without Mirror.
            self._add_to_deck(CanonicalCardID.MIRROR)
        self._add_to_deck(card)
        self._cycle_queue.append(CanonicalCardID.MIRROR if mirrored else card)
        del self._cycle_queue[:-4]

        cost = CARD_ELIXIR_COSTS.get(card)
        if cost is None:
            return
        if mirrored:
            cost += 1  # Mirror costs one more than the mirrored card
        if cost > self._elixir_mode:
            self.rebases += 1  # the opponent could pay it, so the estimate was low
            self._elixir_mode = float(cost)
        self._elixir_max = max(self._elixir_max, float(cost))
        self._elixir_min = min(self._elixir_min, self._elixir_mode)
        self._elixir_min = max(0.0, self._elixir_min - cost)
        self._elixir_mode = max(0.0, self._elixir_mode - cost)
        self._elixir_max = max(0.0, self._elixir_max - cost)

    def _add_to_deck(self, card: CanonicalCardID) -> None:
        if card in self._known_deck:
            return
        for i, c in enumerate(self._known_deck):
            if c == CanonicalCardID.UNKNOWN:
                self._known_deck[i] = card
                return
