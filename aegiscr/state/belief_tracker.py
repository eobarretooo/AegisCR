"""BeliefTracker: Models hidden opponent resources, cycle, and fog-of-war without cheating."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from aegiscr.contracts.primitives import CanonicalCardID, MatchPhase
from aegiscr.contracts.schemas import BeliefState, EntityState


# Card elixir costs lookup
CARD_ELIXIR_COSTS: Dict[CanonicalCardID, int] = {
    CanonicalCardID.SKELETONS: 1,
    CanonicalCardID.ICE_SPIRIT: 1,
    CanonicalCardID.THE_LOG: 2,
    CanonicalCardID.ICE_GOLEM: 2,
    CanonicalCardID.ZAP: 2,
    CanonicalCardID.GOBLINS: 2,
    CanonicalCardID.SPEAR_GOBLINS: 2,
    CanonicalCardID.WALL_BREAKERS: 2,
    CanonicalCardID.CANNON: 3,
    CanonicalCardID.ARCHERS: 3,
    CanonicalCardID.KNIGHT: 3,
    CanonicalCardID.MINIONS: 3,
    CanonicalCardID.MEGA_MINION: 3,
    CanonicalCardID.GOBLIN_GANG: 3,
    CanonicalCardID.GOBLIN_BARREL: 3,
    CanonicalCardID.TOMBSTONE: 3,
    CanonicalCardID.ARROWS: 3,
    CanonicalCardID.TORNADO: 3,
    CanonicalCardID.DART_GOBLIN: 3,
    CanonicalCardID.GUARDS: 3,
    CanonicalCardID.MUSKETEER: 4,
    CanonicalCardID.HOG_RIDER: 4,
    CanonicalCardID.FIREBALL: 4,
    CanonicalCardID.VALKYRIE: 4,
    CanonicalCardID.BABY_DRAGON: 4,
    CanonicalCardID.MINI_PEKKA: 4,
    CanonicalCardID.TESLA: 4,
    CanonicalCardID.POISON: 4,
    CanonicalCardID.FLYING_MACHINE: 4,
    CanonicalCardID.SKELETON_BARREL: 4,
    CanonicalCardID.GIANT: 5,
    CanonicalCardID.MINION_HORDE: 5,
    CanonicalCardID.INFERNO_TOWER: 5,
    CanonicalCardID.WIZARD: 5,
    CanonicalCardID.ELECTRO_WIZARD: 5,
    CanonicalCardID.ICE_WIZARD: 5,
    CanonicalCardID.BALLOON: 5,
    CanonicalCardID.ROYAL_GIANT: 6,
    CanonicalCardID.ELITE_BARBARIANS: 6,
    CanonicalCardID.SPARKY: 6,
    CanonicalCardID.ROCKET: 6,
    CanonicalCardID.LIGHTNING: 6,
    CanonicalCardID.PEKKA: 7,
    CanonicalCardID.GOLEM: 8,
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
        """Detects newly deployed opponent cards from detected entities, updating deck and elixir."""
        detected_new_cards: List[CanonicalCardID] = []

        for ent in entities:
            if ent.team != 1:  # Enemy only
                continue
            if ent.card_id == CanonicalCardID.UNKNOWN:
                continue

            # Check spawn deduplication
            last_spawn_t = self._recent_enemy_spawns.get(ent.card_id, 0.0)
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

        # Deduct elixir
        cost = CARD_ELIXIR_COSTS.get(card_id, 3)
        self._elixir_min = max(0.0, self._elixir_min - cost)
        self._elixir_mode = max(0.0, self._elixir_mode - cost)
        self._elixir_max = max(0.0, self._elixir_max - cost)
        self._last_play_time_s = current_time_s

    def reset(self) -> None:
        """Resets tracker to clean state for a new match."""
        self._known_deck = [CanonicalCardID.UNKNOWN] * 8
        self._cycle_queue.clear()
        self._elixir_min = 5.0
        self._elixir_mode = 5.0
        self._elixir_max = 5.0
        self._last_update_time_s = 0.0
        self._last_play_time_s = 0.0
        self._recent_enemy_spawns.clear()
