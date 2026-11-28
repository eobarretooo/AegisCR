"""Canonical typed schemas and data models for AegisCR (Schema v1.0.0)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import (
    ActionStatus,
    CanonicalCardID,
    CardSlot,
    EntityKind,
    MatchPhase,
    ScreenState,
    Team,
    TowerSlot,
)


@dataclass(slots=True, frozen=True)
class FrameMetadata:
    """Metadata accompanying every captured frame."""
    frame_id: int
    capture_timestamp_s: float
    monotonic_ns: int
    width: int
    height: int
    fps_estimate: float = 0.0
    source_name: str = "capture"
    is_duplicate: bool = False
    is_delayed: bool = False

    @property
    def age_ms(self) -> float:
        """Calculates frame age in milliseconds relative to current monotonic time."""
        return (time.monotonic_ns() - self.monotonic_ns) / 1_000_000.0


@dataclass(slots=True)
class RawFrame:
    """A single captured visual frame paired with high-precision metadata."""
    data: np.ndarray
    metadata: FrameMetadata

    @property
    def age_ms(self) -> float:
        return self.metadata.age_ms

    def is_stale(self, max_age_ms: float = 100.0) -> bool:
        return self.age_ms > max_age_ms


@dataclass(slots=True, frozen=True)
class EntityState:
    """Discrete state of a single detected or simulated entity on the arena."""
    entity_id: int
    card_id: CanonicalCardID
    team: Team
    kind: EntityKind
    position: TilePoint
    hp: int
    max_hp: int
    confidence: float = 1.0
    is_uncertain: bool = False
    is_stealthed: bool = False
    level: int = 0  # 0 = not read; hp / max_hp then use the level-11 catalog scale
    velocity: Tuple[float, float] = (0.0, 0.0)  # tiles per second
    hp_measured: bool = False  # True only when an HP bar was read for this entity
    missed_frames: int = 0  # > 0: not detected this frame, position predicted (occlusion coasting)

    @property
    def hp_ratio(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0


@dataclass(slots=True, frozen=True)
class TowerState:
    """State of a player or opponent princess/king tower."""
    slot: TowerSlot
    team: Team
    hp: int
    max_hp: int
    is_active: bool = True
    is_destroyed: bool = False

    @property
    def hp_ratio(self) -> float:
        return self.hp / self.max_hp if self.max_hp > 0 else 0.0


@dataclass(slots=True, frozen=True)
class HandCard:
    """A card in the player's 4-card hand or upcoming slot."""
    slot: CardSlot
    card_id: CanonicalCardID
    elixir_cost: int
    is_available: bool = False


@dataclass(slots=True, frozen=True)
class ActionCommand:
    """An intent to play a card at specific coordinates."""
    command_id: str
    slot: CardSlot
    card_id: CanonicalCardID
    target: TilePoint
    expected_elixir_cost: int
    created_at_s: float


@dataclass(slots=True)
class PendingAction:
    """Tracks the end-to-end lifecycle of an action sent to the game."""
    command: ActionCommand
    status: ActionStatus = ActionStatus.PLANNED
    sent_at_s: Optional[float] = None
    confirmed_at_s: Optional[float] = None
    rejection_reason: Optional[str] = None
    screen_pixel_x: int = 0
    screen_pixel_y: int = 0

    @property
    def is_pending(self) -> bool:
        return self.status in (ActionStatus.PLANNED, ActionStatus.SENT)

    @property
    def is_terminal(self) -> bool:
        return self.status in (ActionStatus.CONFIRMED, ActionStatus.REJECTED, ActionStatus.EXPIRED)


@dataclass(slots=True, frozen=True)
class BeliefState:
    """Fog-of-war belief state modeling hidden opponent resources and card cycle."""
    known_opponent_deck: Tuple[CanonicalCardID, ...]  # 8 slots, UNKNOWN for unrevealed
    opponent_elixir_min: float = 0.0
    opponent_elixir_mode: float = 5.0
    opponent_elixir_max: float = 10.0
    opponent_cycle_queue: Tuple[CanonicalCardID, ...] = ()  # 4 recently played cards
    last_opponent_play_time_s: float = 0.0
    predicted_hand: Tuple[CanonicalCardID, ...] = ()  # known deck cards not among the last 4 plays
    opponent_plays_seen: int = 0  # plays charged so far this match


@dataclass(slots=True, frozen=True)
class MatchState:
    """Canonical match state snapshot (v1.0.0), unified across Sim and Live."""
    schema_version: str = "1.0.0"
    match_time_s: float = 0.0
    time_remaining_s: float = 180.0
    phase: MatchPhase = MatchPhase.SINGLE_ELIXIR
    screen_state: ScreenState = ScreenState.IN_MATCH
    ally_elixir: float = 5.0
    hud_valid: bool = False  # False: HUD not readable this frame; ally_elixir is the last valid reading
    reserved_elixir: float = 0.0  # elixir committed to sent, unconfirmed actions (subtract before planning)
    hand: Tuple[HandCard, ...] = field(default_factory=tuple)
    upcoming_card: Optional[HandCard] = None
    towers: Tuple[TowerState, ...] = field(default_factory=tuple)
    entities: Tuple[EntityState, ...] = field(default_factory=tuple)
    belief: BeliefState = field(default_factory=lambda: BeliefState(known_opponent_deck=(CanonicalCardID.UNKNOWN,) * 8))
    pending_actions: Tuple[PendingAction, ...] = field(default_factory=tuple)
    tick: int = 0

    @property
    def is_overtime(self) -> bool:
        return self.phase in (MatchPhase.DOUBLE_ELIXIR, MatchPhase.TRIPLE_ELIXIR, MatchPhase.TIEBREAKER)
