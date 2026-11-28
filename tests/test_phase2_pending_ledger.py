"""Unit tests for PendingActionLedger: action lifecycle, deploy delay, and elixir locking."""

import time
import pytest

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import ActionStatus, CanonicalCardID, CardSlot, EntityKind, Team
from aegiscr.contracts.schemas import ActionCommand, EntityState
from aegiscr.exceptions import ActionLedgerError
from aegiscr.state.pending_ledger import PendingActionLedger


class TestPendingActionLedger:
    """Verifies complete state machine and elixir reservation in PendingActionLedger."""

    def test_planned_to_sent_to_confirmed_lifecycle(self):
        ledger = PendingActionLedger(deploy_latency_window_ms=200.0, action_timeout_ms=1000.0)

        cmd = ActionCommand(
            command_id="cmd_001",
            slot=CardSlot.SLOT_0,
            card_id=CanonicalCardID.HOG_RIDER,
            target=TilePoint(x=3.5, y=14.0),
            expected_elixir_cost=4,
            created_at_s=10.0,
        )

        # 1. Plan Action
        pending = ledger.plan_action(cmd)
        assert pending.status == ActionStatus.PLANNED
        assert ledger.reserved_elixir == 0

        # 2. Mark Sent (locks elixir)
        ledger.mark_sent("cmd_001", tap_x=200, tap_y=600, sent_time_s=10.1)
        assert pending.status == ActionStatus.SENT
        assert pending.screen_pixel_x == 200
        assert ledger.reserved_elixir == 4

        # 3. Simulate visual confirmation near target at t=10.4s
        detected = [
            EntityState(
                entity_id=101,
                card_id=CanonicalCardID.HOG_RIDER,
                team=Team.ALLY,
                kind=EntityKind.TROOP,
                position=TilePoint(x=3.6, y=14.2),  # within radius
                hp=1400,
                max_hp=1400,
            )
        ]

        confirmed = ledger.check_confirmations(detected, current_time_s=10.4)
        assert len(confirmed) == 1
        assert confirmed[0].command.command_id == "cmd_001"
        assert confirmed[0].status == ActionStatus.CONFIRMED
        assert confirmed[0].confirmed_at_s == 10.4
        assert ledger.reserved_elixir == 0  # Elixir finalized

    def test_action_timeout_expiration_and_refund(self):
        ledger = PendingActionLedger(deploy_latency_window_ms=200.0, action_timeout_ms=1000.0)

        cmd = ActionCommand(
            command_id="cmd_002",
            slot=CardSlot.SLOT_1,
            card_id=CanonicalCardID.MUSKETEER,
            target=TilePoint(x=9.0, y=5.0),
            expected_elixir_cost=4,
            created_at_s=20.0,
        )

        ledger.plan_action(cmd)
        ledger.mark_sent("cmd_002", sent_time_s=20.0)
        assert ledger.reserved_elixir == 4

        # Check at 20.5s: within timeout window, still pending
        expired = ledger.expire_stale_actions(current_time_s=20.5)
        assert len(expired) == 0
        assert ledger.reserved_elixir == 4

        # Check at 21.2s: exceeds 1.0s timeout window!
        expired = ledger.expire_stale_actions(current_time_s=21.2)
        assert len(expired) == 1
        assert expired[0].status == ActionStatus.EXPIRED
        assert "timeout exceeded" in expired[0].rejection_reason
        assert ledger.reserved_elixir == 0  # Reserved elixir refunded!

    def test_explicit_action_rejection(self):
        ledger = PendingActionLedger()
        cmd = ActionCommand(
            command_id="cmd_003",
            slot=CardSlot.SLOT_2,
            card_id=CanonicalCardID.CANNON,
            target=TilePoint(x=9.0, y=8.0),
            expected_elixir_cost=3,
            created_at_s=30.0,
        )

        ledger.plan_action(cmd)
        ledger.mark_sent("cmd_003", sent_time_s=30.0)
        assert ledger.reserved_elixir == 3

        rejected = ledger.reject_action("cmd_003", reason="Tap gesture rejected by OS")
        assert rejected.status == ActionStatus.REJECTED
        assert ledger.reserved_elixir == 0

    def test_invalid_transitions_fail_closed(self):
        ledger = PendingActionLedger()
        cmd = ActionCommand(
            command_id="cmd_004",
            slot=CardSlot.SLOT_3,
            card_id=CanonicalCardID.FIREBALL,
            target=TilePoint(x=14.5, y=22.0),
            expected_elixir_cost=4,
            created_at_s=40.0,
        )

        ledger.plan_action(cmd)
        with pytest.raises(ActionLedgerError):
            ledger.plan_action(cmd)  # Duplicate ID

        ledger.mark_sent("cmd_004")
        with pytest.raises(ActionLedgerError):
            ledger.mark_sent("cmd_004")  # Already sent


def test_cancel_all_pending_keeps_history_and_releases_elixir() -> None:
    """DEF-P3-LOW-03: cancel_all_pending rejects active actions without erasing them."""
    from aegiscr.contracts.geometry import TilePoint
    from aegiscr.contracts.primitives import ActionStatus, CanonicalCardID, CardSlot
    from aegiscr.contracts.schemas import ActionCommand
    from aegiscr.state.pending_ledger import PendingActionLedger

    ledger = PendingActionLedger()
    ledger.plan_action(ActionCommand("a", CardSlot.SLOT_0, CanonicalCardID.HOG_RIDER, TilePoint(3.5, 17.0), 4, created_at_s=1.0))
    ledger.mark_sent("a", sent_time_s=1.0)
    ledger.plan_action(ActionCommand("b", CardSlot.SLOT_1, CanonicalCardID.CANNON, TilePoint(9.0, 10.0), 3, created_at_s=1.1))
    cancelled = ledger.cancel_all_pending("match over")
    assert {a.command.command_id for a in cancelled} == {"a", "b"}
    assert ledger.reserved_elixir == 0 and ledger.active_actions == []
    assert all(a.status == ActionStatus.REJECTED and a.rejection_reason == "match over" for a in ledger.all_actions)


def test_match_state_manager_uses_one_clock_for_actions() -> None:
    """PR #1 review: mark_sent without a timestamp must use the manager's match clock, so the action expires."""
    from aegiscr.contracts.geometry import TilePoint
    from aegiscr.contracts.primitives import CanonicalCardID, CardSlot
    from aegiscr.contracts.schemas import ActionCommand
    from aegiscr.state.match_state import MatchStateManager

    mgr = MatchStateManager(action_timeout_ms=2500.0)
    mgr.update_time_and_phase(match_time_s=10.0, time_remaining_s=170.0)
    mgr.ledger.plan_action(ActionCommand("a", CardSlot.SLOT_0, CanonicalCardID.HOG_RIDER, TilePoint(3.5, 17.0), 4, created_at_s=10.0))
    mgr.ledger.mark_sent("a")
    assert mgr.ledger.reserved_elixir == 4
    mgr.update_time_and_phase(match_time_s=14.0, time_remaining_s=166.0)
    mgr.step([])
    assert mgr.ledger.reserved_elixir == 0 and mgr.ledger.active_actions == []
