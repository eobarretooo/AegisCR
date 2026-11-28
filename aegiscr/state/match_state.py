"""State aggregator and builder for canonical MatchState v1."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import (
    CanonicalCardID,
    CardSlot,
    EntityKind,
    MatchPhase,
    ScreenState,
    Team,
    TowerSlot,
)
from aegiscr.contracts.schemas import (
    ActionCommand,
    BeliefState,
    EntityState,
    HandCard,
    MatchState,
    PendingAction,
    TowerState,
)
from aegiscr.exceptions import StateError
from aegiscr.state.belief_tracker import CARD_ELIXIR_COSTS, BeliefTracker
from aegiscr.state.pending_ledger import PendingActionLedger


class MatchStateManager:
    """Coordinates MatchState lifecycle, binding PendingActionLedger and BeliefTracker."""

    def __init__(
        self,
        deploy_latency_window_ms: float = 1200.0,
        action_timeout_ms: float = 2500.0,
    ) -> None:
        self.ledger = PendingActionLedger(
            deploy_latency_window_ms=deploy_latency_window_ms,
            action_timeout_ms=action_timeout_ms,
        )
        self.belief_tracker = BeliefTracker()

        self._match_time_s: float = 0.0
        self.ledger.clock = lambda: self._match_time_s  # same clock as step() and BeliefTracker
        self._time_remaining_s: float = 180.0
        self._phase: MatchPhase = MatchPhase.SINGLE_ELIXIR
        self._screen_state: ScreenState = ScreenState.IN_MATCH
        self._ally_elixir: float = 5.0
        self._hand: List[HandCard] = []
        self._upcoming_card: Optional[HandCard] = None
        self._towers: List[TowerState] = self._init_default_towers()
        self._entities: List[EntityState] = []
        self._tick: int = 0

    def _init_default_towers(self) -> List[TowerState]:
        return [
            # Ally towers
            TowerState(slot=TowerSlot.KING, team=Team.ALLY, hp=4008, max_hp=4008),
            TowerState(slot=TowerSlot.LEFT_PRINCESS, team=Team.ALLY, hp=2534, max_hp=2534),
            TowerState(slot=TowerSlot.RIGHT_PRINCESS, team=Team.ALLY, hp=2534, max_hp=2534),
            # Enemy towers
            TowerState(slot=TowerSlot.KING, team=Team.ENEMY, hp=4008, max_hp=4008),
            TowerState(slot=TowerSlot.LEFT_PRINCESS, team=Team.ENEMY, hp=2534, max_hp=2534),
            TowerState(slot=TowerSlot.RIGHT_PRINCESS, team=Team.ENEMY, hp=2534, max_hp=2534),
        ]

    @property
    def effective_ally_elixir(self) -> float:
        """Returns ally elixir minus currently locked/reserved in-flight elixir."""
        return max(0.0, self._ally_elixir - self.ledger.reserved_elixir)

    def update_towers(self, towers: Sequence[TowerState]) -> None:
        self._towers = list(towers)

    def update_hand(self, cards: Sequence[Tuple[CardSlot, CanonicalCardID, bool]], upcoming: Optional[CanonicalCardID] = None) -> None:
        """Updates current hand cards and computes elixir availability against effective elixir."""
        hand_cards = []
        eff_elixir = self.effective_ally_elixir

        for slot, card_id, detected_avail in cards:
            cost = CARD_ELIXIR_COSTS.get(card_id, 3)
            # Available only if detected as available AND effective elixir >= cost
            avail = detected_avail and (eff_elixir >= cost)
            hand_cards.append(HandCard(slot=slot, card_id=card_id, elixir_cost=cost, is_available=avail))

        self._hand = hand_cards
        if upcoming is not None:
            cost = CARD_ELIXIR_COSTS.get(upcoming, 3)
            self._upcoming_card = HandCard(slot=CardSlot.NEXT_SLOT, card_id=upcoming, elixir_cost=cost, is_available=False)

    def update_elixir(self, ally_elixir: float) -> None:
        if not (0.0 <= ally_elixir <= 10.5):
            raise StateError(f"Ally elixir out of valid range: {ally_elixir}")
        self._ally_elixir = min(10.0, max(0.0, ally_elixir))

    def update_time_and_phase(self, match_time_s: float, time_remaining_s: float) -> None:
        self._match_time_s = match_time_s
        self._time_remaining_s = time_remaining_s

        if time_remaining_s <= 0:
            self._phase = MatchPhase.TIEBREAKER
        elif match_time_s >= 240:
            self._phase = MatchPhase.TRIPLE_ELIXIR
        elif match_time_s >= 120:
            self._phase = MatchPhase.DOUBLE_ELIXIR
        else:
            self._phase = MatchPhase.SINGLE_ELIXIR

        self.belief_tracker.update_time(match_time_s, self._phase)

    def step(self, entities: Sequence[EntityState], current_time_s: Optional[float] = None) -> MatchState:
        """Processes one temporal step: confirms pending actions, tracks opponent spawns, builds snapshot."""
        # One clock domain: the match time also fed to BeliefTracker.update_time (CRIT-11), never wall-clock epoch.
        now = current_time_s if current_time_s is not None else self._match_time_s
        self._tick += 1
        self._entities = list(entities)

        # 1. Check confirmations and timeouts in action ledger
        self.ledger.check_confirmations(entities, now)
        self.ledger.expire_stale_actions(now)

        # 2. Register enemy entities in belief tracker
        self.belief_tracker.register_opponent_entities(entities, now)

        # 3. Construct and return immutable MatchState snapshot
        return MatchState(
            schema_version="1.0.0",
            match_time_s=self._match_time_s,
            time_remaining_s=self._time_remaining_s,
            phase=self._phase,
            screen_state=self._screen_state,
            ally_elixir=self.effective_ally_elixir,
            hand=tuple(self._hand),
            upcoming_card=self._upcoming_card,
            towers=tuple(self._towers),
            entities=tuple(self._entities),
            belief=self.belief_tracker.belief_state,
            pending_actions=self.ledger.all_actions,
            tick=self._tick,
        )

    def reset(self) -> None:
        """Resets all manager components for a new match."""
        self.ledger.clear()
        self.belief_tracker.reset()
        self._match_time_s = 0.0
        self._time_remaining_s = 180.0
        self._phase = MatchPhase.SINGLE_ELIXIR
        self._screen_state = ScreenState.IN_MATCH
        self._ally_elixir = 5.0
        self._hand.clear()
        self._upcoming_card = None
        self._towers = self._init_default_towers()
        self._entities.clear()
        self._tick = 0
