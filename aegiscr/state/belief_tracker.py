"""BeliefTracker: Models hidden opponent resources, cycle, and fog-of-war without cheating."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.primitives import CanonicalCardID, MatchPhase
from aegiscr.contracts.schemas import BeliefState, EntityState


# Units that spawner cards keep producing: a new body of these near a live spawner is not a new play.
# Source: docs/architecture/VISION_SYSTEM_DESIGN.md OpponentPlayDetector rules / ClashAI card mechanics.
SPAWNER_CHILDREN = {
    CanonicalCardID.TOMBSTONE: CanonicalCardID.SKELETONS,
    CanonicalCardID.GRAVEYARD: CanonicalCardID.SKELETONS,
    CanonicalCardID.WITCH: CanonicalCardID.SKELETONS,
    CanonicalCardID.NIGHT_WITCH: CanonicalCardID.BATS,
    CanonicalCardID.GOBLIN_HUT: CanonicalCardID.SPEAR_GOBLINS,
    CanonicalCardID.BARBARIAN_HUT: CanonicalCardID.BARBARIANS,
    CanonicalCardID.FURNACE: CanonicalCardID.FIRE_SPIRIT,
}
SPAWN_RADIUS_TILES = 3.5

# Fixed elixir cost per card from the generated catalog; variable-cost cards (Mirror) are absent.
CARD_ELIXIR_COSTS: Dict[CanonicalCardID, int] = {
    card: info.elixir for card, info in CARD_CATALOG.items() if info.elixir is not None
}


class BeliefTracker:
    """Maintains strict fog-of-war belief state regarding the opponent.

    Guarantees:
    1. Zero leakage of invisible or unrevealed entities.
    2. Conservative probabilistic elixir bounds [min, mode, max].
    3. Multi-unit spawn deduplication (e.g. Skeletons or Goblin Gang registered as 1 play).
    4. 8-card deck cycle reconstruction with unrevealed slots marked UNKNOWN.
    """

    def __init__(self) -> None:
        self._known_deck: List[CanonicalCardID] = [CanonicalCardID.UNKNOWN] * 8
        self._cycle_queue: List[CanonicalCardID] = []  # FIFO of up to 4 cards
        self._elixir_min: float = 5.0
        self._elixir_mode: float = 5.0
        self._elixir_max: float = 5.0
        self._last_update_time_s: float = 0.0
        self._last_play_time_s: float = 0.0

        # Spawn deduplication tracking: (card_id, timestamp_s)
        self._registered_entity_ids: Set[int] = set()
        self._recent_enemy_spawns: Dict[CanonicalCardID, float] = {}

    @property
    def belief_state(self) -> BeliefState:
        return BeliefState(
            known_opponent_deck=tuple(self._known_deck),
            opponent_elixir_min=round(self._elixir_min, 2),
            opponent_elixir_mode=round(self._elixir_mode, 2),
            opponent_elixir_max=round(self._elixir_max, 2),
            opponent_cycle_queue=tuple(self._cycle_queue),
            last_opponent_play_time_s=self._last_play_time_s,
        )

    def update_time(self, current_time_s: float, phase: MatchPhase = MatchPhase.SINGLE_ELIXIR) -> None:
        """Advances passive elixir generation according to match multiplier."""
        if self._last_update_time_s <= 0.0:
            self._last_update_time_s = current_time_s
            return

        dt = current_time_s - self._last_update_time_s
        self._last_update_time_s = current_time_s

        if dt <= 0:
            return

        # Elixir rates: 1x = 1/2.8 s, 2x = 1/1.4 s, 3x = 1/0.93 s
        if phase == MatchPhase.SINGLE_ELIXIR:
            rate = 1.0 / 2.8
        elif phase == MatchPhase.DOUBLE_ELIXIR:
            rate = 1.0 / 1.4
        else:
            rate = 1.0 / 0.93

        elixir_generated = dt * rate
        self._elixir_min = min(10.0, self._elixir_min + elixir_generated)
        self._elixir_mode = min(10.0, self._elixir_mode + elixir_generated)
        self._elixir_max = min(10.0, self._elixir_max + elixir_generated)

    def register_opponent_entities(
        self,
        entities: Sequence[EntityState],
        current_time_s: float,
        spawn_dedup_window_s: float = 1.2,
    ) -> List[CanonicalCardID]:
        """Detects newly deployed opponent cards from confirmed enemy tracks, updating deck and elixir.

        Each track (entity_id) is charged at most once in its lifetime; extra bodies of a swarm within
        spawn_dedup_window_s and units produced by a live spawner are not new plays.
        """
        detected_new_cards: List[CanonicalCardID] = []
        enemies = [e for e in entities if e.team == 1]
        spawners = [e for e in enemies if e.card_id in SPAWNER_CHILDREN]

        for ent in enemies:
            if ent.card_id == CanonicalCardID.UNKNOWN or ent.entity_id in self._registered_entity_ids:
                continue
            self._registered_entity_ids.add(ent.entity_id)

            if any(
                SPAWNER_CHILDREN[s.card_id] == ent.card_id
                and ((s.position.x - ent.position.x) ** 2 + (s.position.y - ent.position.y) ** 2) ** 0.5 <= SPAWN_RADIUS_TILES
                for s in spawners
            ):
                continue

            # Check spawn deduplication
            last_spawn_t = self._recent_enemy_spawns.get(ent.card_id, float("-inf"))
            if (current_time_s - last_spawn_t) < spawn_dedup_window_s:
                continue  # Part of same swarm/multi-unit deploy

            self._recent_enemy_spawns[ent.card_id] = current_time_s
            detected_new_cards.append(ent.card_id)
            self._register_card_played(ent.card_id, current_time_s)

        return detected_new_cards

    def _register_card_played(self, card_id: CanonicalCardID, current_time_s: float) -> None:
        """Updates deck slots, cycle queue, and decrements estimated elixir."""
        # Update known deck slots
        if card_id not in self._known_deck:
            for idx in range(8):
                if self._known_deck[idx] == CanonicalCardID.UNKNOWN:
                    self._known_deck[idx] = card_id
                    break

        # Update 4-card cycle FIFO
        self._cycle_queue.append(card_id)
        if len(self._cycle_queue) > 4:
            self._cycle_queue.pop(0)

        # Deduct elixir; a card without a fixed cost (Mirror) is not guessed.
        cost = CARD_ELIXIR_COSTS.get(card_id)
        if cost is None:
            self._last_play_time_s = current_time_s
            return
        self._elixir_min = max(0.0, self._elixir_min - cost)
        self._elixir_mode = max(0.0, self._elixir_mode - cost)
        self._elixir_max = max(0.0, self._elixir_max - cost)
        self._last_play_time_s = current_time_s

    def reset(self) -> None:
        """Resets tracker to clean state for a new match."""
        self._registered_entity_ids = set()
        self._known_deck = [CanonicalCardID.UNKNOWN] * 8
        self._cycle_queue.clear()
        self._elixir_min = 5.0
        self._elixir_mode = 5.0
        self._elixir_max = 5.0
        self._last_update_time_s = 0.0
        self._last_play_time_s = 0.0
        self._recent_enemy_spawns.clear()
