"""Edge case and stress tests for Phase 1 & 2 subsystems."""

import threading
import time
import pytest

from aegiscr.capture.triple_buffer import AtomicTripleBuffer
from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import ActionStatus, CanonicalCardID, CardSlot, EntityKind, Team
from aegiscr.contracts.schemas import ActionCommand, EntityState
from aegiscr.state.belief_tracker import BeliefTracker
from aegiscr.state.pending_ledger import PendingActionLedger


class TestPendingLedgerEdgeCases:
    """Tests complex multi-action interactions and edge cases."""

    def test_multiple_in_flight_actions_with_mixed_outcomes(self):
        ledger = PendingActionLedger(deploy_latency_window_ms=100.0, action_timeout_ms=500.0)

        # Plan 3 actions: Hog (4), Skeletons (1), Musketeer (4) -> total 9 elixir
        cmd1 = ActionCommand("act_1", CardSlot.SLOT_0, CanonicalCardID.HOG_RIDER, TilePoint(3.5, 14.0), 4, 1.0)
        cmd2 = ActionCommand("act_2", CardSlot.SLOT_1, CanonicalCardID.SKELETONS, TilePoint(9.0, 8.0), 1, 1.1)
        cmd3 = ActionCommand("act_3", CardSlot.SLOT_2, CanonicalCardID.MUSKETEER, TilePoint(14.5, 5.0), 4, 1.2)

        ledger.plan_action(cmd1)
        ledger.plan_action(cmd2)
        ledger.plan_action(cmd3)
        assert ledger.reserved_elixir == 0

        # Mark all sent
        ledger.mark_sent("act_1", sent_time_s=1.3)
        ledger.mark_sent("act_2", sent_time_s=1.3)
        ledger.mark_sent("act_3", sent_time_s=1.3)
        assert ledger.reserved_elixir == 9

        # Confirm Skeletons at t=1.5s
        detected_skeletons = [
            EntityState(1, CanonicalCardID.SKELETONS, Team.ALLY, EntityKind.TROOP, TilePoint(9.1, 8.0), 67, 67)
        ]
        confirmed = ledger.check_confirmations(detected_skeletons, current_time_s=1.5)
        assert len(confirmed) == 1
        assert confirmed[0].command.command_id == "act_2"
        assert ledger.reserved_elixir == 8  # 9 - 1 = 8

        # Explicitly reject Musketeer (act_3)
        ledger.reject_action("act_3", reason="Invalid placement tile")
        assert ledger.reserved_elixir == 4  # 8 - 4 = 4

        # Let Hog (act_1) timeout at t=2.0s
        expired = ledger.expire_stale_actions(current_time_s=2.0)
        assert len(expired) == 1
        assert expired[0].command.command_id == "act_1"
        assert ledger.reserved_elixir == 0  # 4 - 4 = 0


class TestBeliefTrackerCycleOverflow:
    """Tests 8-card deck discovery and cycle overflow behavior."""

    def test_opponent_deck_overflow_capped_at_8(self):
        tracker = BeliefTracker()
        cards_played = [
            CanonicalCardID.HOG_RIDER,
            CanonicalCardID.MUSKETEER,
            CanonicalCardID.CANNON,
            CanonicalCardID.ICE_GOLEM,
            CanonicalCardID.ICE_SPIRIT,
            CanonicalCardID.SKELETONS,
            CanonicalCardID.FIREBALL,
            CanonicalCardID.THE_LOG,
            CanonicalCardID.KNIGHT,  # 9th card (impossible in standard CR deck, but must not crash)
        ]

        t = 1.0
        for i, card in enumerate(cards_played):
            ent = [EntityState(i + 1, card, Team.ENEMY, EntityKind.TROOP, TilePoint(9.0, 20.0), 100, 100)]
            tracker.register_opponent_entities(ent, current_time_s=t)
            t += 2.0

        b = tracker.belief_state
        assert len(b.known_opponent_deck) == 8
        assert CanonicalCardID.UNKNOWN not in b.known_opponent_deck
        # Cycle queue holds last 4
        assert len(b.opponent_cycle_queue) == 4
        assert b.opponent_cycle_queue == (
            CanonicalCardID.SKELETONS,
            CanonicalCardID.FIREBALL,
            CanonicalCardID.THE_LOG,
            CanonicalCardID.KNIGHT,
        )


class TestBufferMultiConsumerConcurrency:
    """Tests multiple concurrent consumers reading from one triple buffer."""

    @pytest.mark.concurrency
    def test_multi_consumer_consistency(self):
        import numpy as np

        buf = AtomicTripleBuffer(max_age_ms=100.0)
        stop_event = threading.Event()
        read_counts = [0, 0, 0]

        def consumer(idx: int):
            while not stop_event.is_set():
                f = buf.get_latest_frame(timeout_s=0.01)
                if f is not None:
                    read_counts[idx] += 1
                time.sleep(0.002)

        threads = [threading.Thread(target=consumer, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()

        # Producer publishes 50 frames
        for i in range(50):
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            buf.publish_frame(img)
            time.sleep(0.005)

        stop_event.set()
        for t in threads:
            t.join(timeout=1.0)

        total_reads = sum(read_counts)
        assert total_reads > 0, "At least one consumer should have read frames"
