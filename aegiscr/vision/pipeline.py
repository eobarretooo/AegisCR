"""Unified VisionPipeline: integrates YOLO11s, Fast HUD, and ArenaByteTracker into MatchState."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import time
from typing import Optional, Sequence


from aegiscr.contracts.interfaces import StateObserver
from aegiscr.contracts.primitives import CanonicalCardID, ScreenState, Team
from aegiscr.contracts.schemas import MatchState, RawFrame
from aegiscr.state.belief_tracker import BeliefTracker
from aegiscr.state.pending_ledger import PendingActionLedger
from aegiscr.vision.detector import YOLO11sDetector
from aegiscr.vision.hud import FastHUD, warp_to_canonical_arena
from aegiscr.vision.tracker import ArenaByteTracker

logger = logging.getLogger("aegiscr.vision.pipeline")


OWN_PLAY_WINDOW_S = 4.0  # a unit of the card we sent shows up within ~1 s; troops walk off the spot after that
OWN_PLAY_RADIUS = 3.0  # tiles: the deploy point plus spread (Skeletons, Ice Spirit) and a few steps of walking


def own_plays_are_ours(detections, actions, now_s: float):
    """A unit of a card we sent in the last OWN_PLAY_WINDOW_S, near where we sent it and on our half, is ours.
    The side classifier only sees a crop and, live, called our own Ice Golem, Hog and Cannon at the bridge enemy
    units (2026-11-29 match log); what we just played is known exactly, so it overrides the crop."""
    recent = [a for a in actions if a.sent_at_s is not None and 0.0 <= now_s - a.sent_at_s <= OWN_PLAY_WINDOW_S]
    if not recent:
        return detections
    out = []
    for d in detections:
        if d.team == Team.ENEMY and d.arena_position.y < 17.0 and any(
                a.command.card_id == d.card_id and abs(a.command.target.x - d.arena_position.x) <= OWN_PLAY_RADIUS
                and abs(a.command.target.y - d.arena_position.y) <= OWN_PLAY_RADIUS for a in recent):
            d = replace(d, team=Team.ALLY)
        out.append(d)
    return out


class VisionPipeline(StateObserver):
    """End-to-end vision pipeline transforming RawFrames into canonical MatchState."""

    def __init__(
        self,
        detector: Optional[YOLO11sDetector] = None,
        hud: Optional[FastHUD] = None,
        tracker: Optional[ArenaByteTracker] = None,
        belief_tracker: Optional[BeliefTracker] = None,
        pending_ledger: Optional[PendingActionLedger] = None,
        prefer_directml: bool = True,
        own_deck: Optional[Sequence[CanonicalCardID]] = None,
        max_frame_age_ms: Optional[float] = None,
    ) -> None:
        # Live use: frames older than this (transport clock) are rejected fail-closed; None disables the check.
        self.max_frame_age_ms = max_frame_age_ms
        self.detector = detector or YOLO11sDetector(prefer_directml=prefer_directml, own_deck=own_deck)
        self.hud = hud or FastHUD(deck=own_deck)
        self.tracker = tracker or ArenaByteTracker()
        self.belief_tracker = belief_tracker or BeliefTracker()
        self.pending_ledger = pending_ledger or PendingActionLedger()

        self._tick: int = 0
        self._start_time_s: float = 0.0
        self._last_valid_elixir: float = 0.0
        self._hud_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="aegiscr-hud")
        self._last_frame_time_s: float = 0.0
        self.pending_ledger.clock = lambda: self._last_frame_time_s  # actions share the frame clock

    def close(self) -> None:
        """Stops the HUD worker thread."""
        self._hud_worker.shutdown(wait=True)

    def reset(self) -> None:
        """Resets all trackers and state estimators for a new match."""
        self.tracker.reset()
        self.hud.reset()
        self.belief_tracker.reset()
        self.pending_ledger.clear()
        self._tick = 0
        self._start_time_s = 0.0
        self._last_valid_elixir = 0.0

    def update(self, frame: Optional[RawFrame]) -> MatchState:
        """Processes a single raw frame and produces a verified MatchState.

        A missing or stale frame yields a fail-closed UNKNOWN state without touching tracker, belief or ledger.
        """
        if frame is None or (self.max_frame_age_ms is not None and frame.is_stale(self.max_frame_age_ms)):
            return MatchState(
                screen_state=ScreenState.UNKNOWN,
                hud_valid=False,
                ally_elixir=self._last_valid_elixir,
                belief=self.belief_tracker.belief_state,
                pending_actions=tuple(self.pending_ledger.active_actions),
                reserved_elixir=float(self.pending_ledger.reserved_elixir),
                tick=self._tick,
            )
        self._tick += 1
        now_s = frame.metadata.capture_timestamp_s
        self._last_frame_time_s = now_s
        if self._start_time_s == 0.0:
            self._start_time_s = now_s
        elapsed_s = max(0.0, now_s - self._start_time_s)

        img_bgr = frame.data
        arena_crop = warp_to_canonical_arena(img_bgr)

        # 1+2. CPU HUD readers run on a worker thread while YOLO runs on the GPU (both release the GIL);
        # results are identical to running them one after the other (DEF-P3-MED-03).
        hud_future = self._hud_worker.submit(self.hud.process, img_bgr, elapsed_s, arena_crop)
        detections = own_plays_are_ours(self.detector.detect(arena_crop), self.pending_ledger.all_actions, now_s)
        self.last_detections = detections  # for live viewers (the web panel draws them)
        elixir, towers, hand, screen_state, timer = hud_future.result()
        tracked_units = self.tracker.update(detections, timestamp_s=now_s)
        self.last_tracks = tuple(tracked_units)

        # Convert tracked units to EntityState schemas; briefly occluded tracks are kept, predicted and uncertain
        entity_states = tuple(t.to_entity_state() for t in tracked_units) + tuple(
            t.to_entity_state(position=t.coast_position(now_s)) for t in self.tracker.coasting(now_s)
        )

        # 3. Synchronize BeliefTracker with observed opponent units
        self.belief_tracker.register_opponent_entities(entity_states, current_time_s=now_s)

        # Update opponent passive elixir belief
        self.belief_tracker.update_time(now_s, phase=timer.phase)
        current_belief = self.belief_tracker.belief_state

        # 4. Confirm (and every tick record first sightings for) pending actions, then expire timed-out ones
        self.pending_ledger.check_confirmations(detected_entities=entity_states, current_time_s=now_s)
        self.pending_ledger.check_hand([c.card_id for c in hand.hand], hand.is_valid and screen_state == ScreenState.IN_MATCH,
                                       current_time_s=now_s)
        self.pending_ledger.expire_stale_actions(current_time_s=now_s)

        hud_valid = screen_state == ScreenState.IN_MATCH and elixir.is_valid
        if elixir.is_valid:
            self._last_valid_elixir = elixir.value

        # 5. Assemble unified MatchState
        return MatchState(
            schema_version="1.0.0",
            match_time_s=round(elapsed_s, 2),
            time_remaining_s=round(timer.time_remaining_s, 2),
            phase=timer.phase,
            screen_state=screen_state,
            ally_elixir=self._last_valid_elixir,
            hud_valid=hud_valid,
            reserved_elixir=float(self.pending_ledger.reserved_elixir),
            hand=hand.hand,
            upcoming_card=hand.upcoming,
            towers=towers.towers,
            entities=entity_states,
            belief=current_belief,
            pending_actions=tuple(self.pending_ledger.active_actions),
            tick=self._tick,
        )
