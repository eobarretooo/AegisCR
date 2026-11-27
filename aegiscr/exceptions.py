"""Standardized exception hierarchy for AegisCR."""

from __future__ import annotations


class AegisError(Exception):
    """Base exception for all AegisCR errors."""


class ConfigurationError(AegisError):
    """Raised when configuration parameters are invalid, contradictory, or missing."""


class ContractViolationError(AegisError):
    """Raised when data violates a typed schema, invariant, or boundary contract."""


class ComplianceViolationError(AegisError):
    """Raised when an operation attempts unauthorized actions (e.g. memory reading, process injection)."""


class CaptureError(AegisError):
    """Base exception for video capture and frame ingestion failures."""


class FrameTimeoutError(CaptureError):
    """Raised when requested frame is obsolete, stale, or buffer is drained."""


class FrameDroppedError(CaptureError):
    """Raised or logged when buffer drops a frame due to consumer latency."""


class StateError(AegisError):
    """Base exception for match state tracking and belief modeling failures."""


class ActionLedgerError(StateError):
    """Raised on invalid pending action transitions or double-spend attempts."""


class ActionTimeoutError(ActionLedgerError):
    """Raised when an action in SENT state exceeds physical confirmation threshold."""


class SimError(AegisError):
    """Base exception for simulation adapter and environment failures."""


class SimFidelityError(SimError):
    """Raised when simulation state diverges beyond acceptable tolerances."""
