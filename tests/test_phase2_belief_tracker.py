"""Unit tests for BeliefTracker and MatchStateManager."""

import pytest

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import CanonicalCardID, CardSlot, EntityKind, MatchPhase, Team
from aegiscr.contracts.schemas import ActionCommand, EntityState
from aegiscr.state.belief_tracker import BeliefTracker
from aegiscr.state.match_state import MatchStateManager


class TestBeliefTracker:
    """Verifies fog-of-war opponent deck discovery, cycle queue, and elixir intervals."""

    def test_initial_state(self):
        tracker = BeliefTracker(start_elixir=5.0)
        b = tracker.belief_state
        assert len(b.known_opponent_deck) == 8
        assert all(c == CanonicalCardID.UNKNOWN for c in b.known_opponent_deck)
        assert b.opponent_elixir_mode == 5.0
        assert len(b.opponent_cycle_queue) == 0

    def test_deck_discovery_and_deduplication(self):
        tracker = BeliefTracker(start_elixir=5.0)

        # Enemy plays Hog Rider at t=5.0s
        entities_t5 = [
            EntityState(
                entity_id=1,
                card_id=CanonicalCardID.HOG_RIDER,
                team=Team.ENEMY,
                kind=EntityKind.TROOP,
                position=TilePoint(x=3.5, y=18.5),
                hp=1400,
                max_hp=1400,
            )
        ]

        new_cards = tracker.register_opponent_entities(entities_t5, current_time_s=5.0)
        assert new_cards == [CanonicalCardID.HOG_RIDER]

        b = tracker.belief_state
        assert b.known_opponent_deck[0] == CanonicalCardID.HOG_RIDER
        assert b.opponent_cycle_queue == (CanonicalCardID.HOG_RIDER,)
        # Initial 5 - 4 (Hog) = 1 elixir
        assert b.opponent_elixir_mode == 1.0

    def test_multi_unit_spawn_deduplication(self):
        tracker = BeliefTracker(start_elixir=5.0)

        # Opponent plays Skeleton army/Skeletons: 3 entities appear simultaneously at t=10.0s
        entities_swarm = [
            EntityState(entity_id=10, card_id=CanonicalCardID.SKELETONS, team=Team.ENEMY, kind=EntityKind.TROOP, position=TilePoint(3.0, 15.0), hp=67, max_hp=67),
            EntityState(entity_id=11, card_id=CanonicalCardID.SKELETONS, team=Team.ENEMY, kind=EntityKind.TROOP, position=TilePoint(3.2, 15.1), hp=67, max_hp=67),
            EntityState(entity_id=12, card_id=CanonicalCardID.SKELETONS, team=Team.ENEMY, kind=EntityKind.TROOP, position=TilePoint(3.4, 15.2), hp=67, max_hp=67),
        ]

        new_cards = tracker.register_opponent_entities(entities_swarm, current_time_s=10.0)
        # MUST only register Skeletons once, not three times!
        assert new_cards == [CanonicalCardID.SKELETONS]

        b = tracker.belief_state
        assert b.opponent_cycle_queue == (CanonicalCardID.SKELETONS,)
        # 5.0 - 1 (Skeletons once) = 4.0
        assert b.opponent_elixir_mode == 4.0

    def test_passive_elixir_generation(self):
        tracker = BeliefTracker(start_elixir=5.0)
        tracker.update_time(current_time_s=1.0, phase=MatchPhase.SINGLE_ELIXIR)

        # 2.8 seconds later in 1x phase should generate exactly 1.0 elixir
        tracker.update_time(current_time_s=3.8, phase=MatchPhase.SINGLE_ELIXIR)
        assert abs(tracker.belief_state.opponent_elixir_mode - 6.0) < 0.05


class TestMatchStateManager:
    """Verifies end-to-end integration of State, Ledger, and Belief."""

    def test_effective_elixir_deducts_reserved(self):
        manager = MatchStateManager()
        manager.update_elixir(7.0)
        assert manager.effective_ally_elixir == 7.0

        # Plan and send 4-elixir card
        cmd = ActionCommand(
            command_id="act_1",
            slot=CardSlot.SLOT_0,
            card_id=CanonicalCardID.HOG_RIDER,
            target=TilePoint(3.5, 14.0),
            expected_elixir_cost=4,
            created_at_s=1.0,
        )
        manager.ledger.plan_action(cmd)
        manager.ledger.mark_sent("act_1", sent_time_s=1.1)

        # Effective elixir should now be 7 - 4 = 3!
        assert manager.effective_ally_elixir == 3.0

        # Hand update should mark 4-cost cards as unavailable even if raw elixir is 7
        manager.update_hand([
            (CardSlot.SLOT_0, CanonicalCardID.HOG_RIDER, True),
            (CardSlot.SLOT_1, CanonicalCardID.ICE_GOLEM, True),
        ])

        # Hog costs 4 (> 3 effective) -> False! Ice Golem costs 2 (<= 3 effective) -> True!
        state = manager.step([], current_time_s=1.2)
        assert not state.hand[0].is_available
        assert state.hand[1].is_available
