"""Abstract protocol interfaces defining boundaries between AegisCR subsystems."""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, Sequence, Tuple

from aegiscr.contracts.schemas import ActionCommand, MatchState, PendingAction, RawFrame


class FrameSource(Protocol):
    """Producer interface for ingesting raw visual frames from an emulator or stream."""

    def start(self) -> None:
        """Starts the capture worker thread or subprocess."""
        ...

    def stop(self) -> None:
        """Stops the capture worker cleanly and frees underlying resources."""
        ...

    def get_latest_frame(self, max_age_ms: Optional[float] = None, timeout_s: float = 0.1) -> Optional[RawFrame]:
        """Returns the most recent atomic frame if fresher than max_age_ms, else None."""
        ...

    def is_running(self) -> bool:
        """Indicates whether the frame producer is active and publishing."""
        ...


class StateObserver(Protocol):
    """Consumer interface that transforms sensory data into a canonical MatchState."""

    def update(self, frame: RawFrame) -> MatchState:
        """Updates internal trackers from a raw frame and outputs canonical MatchState."""
        ...

    def reset(self) -> None:
        """Resets belief state, history, and trackers for a new match."""
        ...


class ActionDispatcher(Protocol):
    """Interface for executing verified actions on the target environment."""

    def dispatch(self, action: ActionCommand) -> PendingAction:
        """Sends tap coordinates to ADB / emulator and records in ledger."""
        ...

    def cancel_all_pending(self) -> None:
        """Clears or expires all currently unconfirmed actions."""
        ...


class SimEnvironment(Protocol):
    """Interface for deterministic simulation and training environments."""

    def reset(self, seed: Optional[int] = None) -> MatchState:
        """Resets the battle environment to an initial state."""
        ...

    def step(self, actions: Sequence[ActionCommand], tick_count: int = 1) -> Tuple[MatchState, float, bool, Dict[str, Any]]:
        """Advances the simulation by tick_count ticks with optional player actions."""
        ...
