"""PendingActionLedger: Tracks action lifecycle, locks elixir, and enforces physical deploy confirmation."""

from __future__ import annotations

import functools
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import ActionStatus, CanonicalCardID, EntityKind
from aegiscr.contracts.schemas import ActionCommand, EntityState, PendingAction
from aegiscr.exceptions import ActionLedgerError, ActionTimeoutError, ContractViolationError


def _locked(method):
    """Serialises a ledger method: the dispatcher and the vision loop call the ledger from different threads."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class PendingActionLedger:
    """Manages dispatched actions through physical deploy lag (~1.0s to 2.5s).

    Responsibilities:
    1. Distinguishes PLANNED -> SENT -> CONFIRMED / REJECTED / EXPIRED.
    2. Enforces elixir reservation to prevent double-spending while an action is in-flight.
    3. Matches newly detected entities on arena against pending action coordinates.
    4. Automatically expires stale actions that failed to deploy, releasing reserved elixir.
    """

    def __init__(
        self,
        deploy_latency_window_ms: float = 1200.0,
        action_timeout_ms: float = 2500.0,
        confirmation_radius_tiles: float = 3.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        # Default time source when a call omits its timestamp; owners set it to their own clock domain.
        self.clock = clock
        self._lock = threading.RLock()
        self.deploy_latency_window_s = deploy_latency_window_ms / 1000.0
        self.action_timeout_s = action_timeout_ms / 1000.0
        self.confirmation_radius_tiles = confirmation_radius_tiles

        self._actions: Dict[str, PendingAction] = {}
        self._reserved_elixir: int = 0
        self._first_seen_s: Dict[int, float] = {}

    @property
    def reserved_elixir(self) -> int:
        """Total elixir currently locked by in-flight actions."""
        return self._reserved_elixir

    @property
    def active_actions(self) -> List[PendingAction]:
        """Returns all currently in-flight (unconfirmed and unexpired) actions."""
        return [act for act in self._actions.values() if act.is_pending]

    @property
    def all_actions(self) -> Tuple[PendingAction, ...]:
        return tuple(self._actions.values())

    @_locked
    def plan_action(self, command: ActionCommand) -> PendingAction:
        """Registers a newly planned action before dispatch."""
        if command.card_id in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY):
            raise ContractViolationError(f"Refusing to plan {command.command_id}: card is {command.card_id.value}")
        if command.command_id in self._actions:
            raise ActionLedgerError(f"Action ID already registered: {command.command_id}")

        pending = PendingAction(command=command, status=ActionStatus.PLANNED)
        self._actions[command.command_id] = pending
        return pending

    @_locked
    def mark_sent(
        self,
        command_id: str,
        tap_x: int = 0,
        tap_y: int = 0,
        sent_time_s: Optional[float] = None,
    ) -> PendingAction:
        """Marks an action as physically sent via ADB, immediately locking its elixir cost."""
        if command_id not in self._actions:
            raise ActionLedgerError(f"Cannot mark unknown action as sent: {command_id}")

        action = self._actions[command_id]
        if action.status != ActionStatus.PLANNED:
            raise ActionLedgerError(f"Action {command_id} must be in PLANNED state, got {action.status.name}")

        action.status = ActionStatus.SENT
        action.sent_at_s = sent_time_s if sent_time_s is not None else self.clock()
        action.screen_pixel_x = tap_x
        action.screen_pixel_y = tap_y

        self._reserved_elixir += action.command.expected_elixir_cost
        return action

    @_locked
    def reserve_and_send(
        self,
        command: ActionCommand,
        available_elixir: float,
        sent_time_s: Optional[float] = None,
        tap_x: int = 0,
        tap_y: int = 0,
    ) -> Optional[PendingAction]:
        """Atomically plans and sends a command only if available_elixir minus what is already reserved covers its
        cost; returns None otherwise. Concurrent callers can never spend the same elixir twice."""
        if available_elixir - self._reserved_elixir < command.expected_elixir_cost:
            return None
        self.plan_action(command)
        return self.mark_sent(command.command_id, tap_x=tap_x, tap_y=tap_y, sent_time_s=sent_time_s)

    @_locked
    def check_confirmations(
        self,
        detected_entities: Sequence[EntityState],
        current_time_s: Optional[float] = None,
    ) -> List[PendingAction]:
        """Scans detected entities on field to confirm pending actions matching card and position."""
        now = current_time_s if current_time_s is not None else self.clock()
        confirmed_list: List[PendingAction] = []
        for ent in detected_entities:
            self._first_seen_s.setdefault(ent.entity_id, now)

        for action in list(self._actions.values()):
            if action.status != ActionStatus.SENT:
                continue

            # Check if enough time has passed for deploy animation to physically appear
            elapsed = now - (action.sent_at_s or now)
            if elapsed < 0.15:  # Minimum physical packet + deploy delay tolerance
                continue

            # Only an allied, non-tower entity of the same card that first appeared after the send can confirm it.
            matched = False
            for ent in detected_entities:
                if ent.team != 0 or ent.kind == EntityKind.TOWER:
                    continue
                if ent.card_id != action.command.card_id:
                    continue
                if self._first_seen_s.get(ent.entity_id, now) < (action.sent_at_s or now):
                    continue

                dx = ent.position.x - action.command.target.x
                dy = ent.position.y - action.command.target.y
                dist = (dx * dx + dy * dy) ** 0.5

                if dist <= self.confirmation_radius_tiles:
                    matched = True
                    break

            if matched:
                action.status = ActionStatus.CONFIRMED
                action.confirmed_at_s = now
                self._reserved_elixir = max(0, self._reserved_elixir - action.command.expected_elixir_cost)
                confirmed_list.append(action)

        return confirmed_list

    @_locked
    def check_hand(self, hand_cards: Sequence[CanonicalCardID], hand_valid: bool, current_time_s: Optional[float] = None
                   ) -> List[PendingAction]:
        """Confirms sent plays whose card has left the hand: the game took the card, the direct evidence for a spell
        (which puts no unit on the board) and a second witness for a unit hidden among others. A card comes back
        only after the three others are played, so its absence right after a send is unambiguous; an unreadable
        hand confirms nothing."""
        now = current_time_s if current_time_s is not None else self.clock()
        if not hand_valid or any(c == CanonicalCardID.UNKNOWN for c in hand_cards):
            return []
        held = set(hand_cards)
        out: List[PendingAction] = []
        for action in list(self._actions.values()):
            if action.status != ActionStatus.SENT or now - (action.sent_at_s or now) < 0.15:
                continue
            if action.command.card_id not in held:
                action.status = ActionStatus.CONFIRMED
                action.confirmed_at_s = now
                self._reserved_elixir = max(0, self._reserved_elixir - action.command.expected_elixir_cost)
                out.append(action)
        return out

    @_locked
    def expire_stale_actions(self, current_time_s: Optional[float] = None) -> List[PendingAction]:
        """Detects in-flight actions that timed out without confirmation and refunds elixir."""
        now = current_time_s if current_time_s is not None else self.clock()
        expired_list: List[PendingAction] = []

        for action in list(self._actions.values()):
            if action.status != ActionStatus.SENT:
                continue

            elapsed = now - (action.sent_at_s or now)
            if elapsed >= self.action_timeout_s:
                action.status = ActionStatus.EXPIRED
                action.rejection_reason = f"Confirmation timeout exceeded ({elapsed:.2f}s > {self.action_timeout_s:.2f}s)"
                self._reserved_elixir = max(0, self._reserved_elixir - action.command.expected_elixir_cost)
                expired_list.append(action)

        return expired_list

    @_locked
    def reject_action(self, command_id: str, reason: str) -> PendingAction:
        """Explicitly marks an action as rejected (e.g. tap failed or game client desync)."""
        if command_id not in self._actions:
            raise ActionLedgerError(f"Unknown action to reject: {command_id}")

        action = self._actions[command_id]
        if action.status == ActionStatus.SENT:
            self._reserved_elixir = max(0, self._reserved_elixir - action.command.expected_elixir_cost)

        action.status = ActionStatus.REJECTED
        action.rejection_reason = reason
        return action

    @_locked
    def cancel_all_pending(self, reason: str = "cancelled") -> List[PendingAction]:
        """Rejects every PLANNED / SENT action and releases its elixir, keeping the actions for audit."""
        cancelled = []
        for action in self._actions.values():
            if action.status in (ActionStatus.PLANNED, ActionStatus.SENT):
                if action.status == ActionStatus.SENT:
                    self._reserved_elixir = max(0, self._reserved_elixir - action.command.expected_elixir_cost)
                action.status = ActionStatus.REJECTED
                action.rejection_reason = reason
                cancelled.append(action)
        return cancelled

    @_locked
    def clear(self) -> None:
        """Clears all records and resets reserved elixir."""
        self._actions.clear()
        self._reserved_elixir = 0
        self._first_seen_s.clear()
