"""Unified VisionPipeline: integrates YOLO11s, Fast HUD, and ArenaByteTracker into MatchState."""

from __future__ import annotations

import logging
import time
from typing import Optional, Sequence

import cv2
import numpy as np

from aegiscr.contracts.interfaces import StateObserver
from aegiscr.contracts.primitives import CanonicalCardID, ScreenState, Team
from aegiscr.contracts.schemas import MatchState, RawFrame
from aegiscr.state.belief_tracker import BeliefTracker
from aegiscr.state.pending_ledger import PendingActionLedger
from aegiscr.vision.detector import YOLO11sDetector
from aegiscr.vision.hud import SPLIT_BBOX_178, SPLIT_BBOX_222, FastHUD
from aegiscr.vision.tracker import ArenaByteTracker

logger = logging.getLogger("aegiscr.vision.pipeline")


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
    ) -> None:
        self.detector = detector or YOLO11sDetector(prefer_directml=prefer_directml)
        self.hud = hud or FastHUD()
        self.tracker = tracker or ArenaByteTracker()
        self.belief_tracker = belief_tracker or BeliefTracker()
        self.pending_ledger = pending_ledger or PendingActionLedger()

        self._tick: int = 0
        self._start_time_s: float = 0.0

    def reset(self) -> None:
        """Resets all trackers and state estimators for a new match."""
        self.tracker.reset()
        self.belief_tracker.reset()
        self.pending_ledger.clear()
        self._tick = 0
        self._start_time_s = 0.0

    def update(self, frame: RawFrame) -> MatchState:
        """Processes a single raw frame and produces a verified MatchState."""
        self._tick += 1
        now_s = frame.metadata.capture_timestamp_s
        if self._start_time_s == 0.0:
            self._start_time_s = now_s
        elapsed_s = max(0.0, now_s - self._start_time_s)

        img_bgr = frame.data
        h, w = img_bgr.shape[:2]
        r = h / max(w, 1)
        boxes = SPLIT_BBOX_222 if r >= 2.0 else SPLIT_BBOX_178

        # Arena crop for YOLO detection
        ax, ay, aw, ah = boxes["arena"]
        arena_crop = img_bgr[int(h * ay) : int(h * (ay + ah)), int(w * ax) : int(w * (ax + aw))]

        # 1. Fast HUD extraction (elixir, towers, hand, state, timer)
        elixir, towers, hand, screen_state, timer = self.hud.process(img_bgr, elapsed_s=elapsed_s)

        # 2. YOLO11s detection & ArenaByteTracking
        detections = self.detector.detect(arena_crop)
        tracked_units = self.tracker.update(detections, timestamp_s=now_s)

        # Convert tracked units to EntityState schemas
        entity_states = tuple(t.to_entity_state() for t in tracked_units)

        # 3. Synchronize BeliefTracker with observed opponent units
        self.belief_tracker.register_opponent_entities(entity_states, current_time_s=now_s)

        # Update opponent passive elixir belief
        self.belief_tracker.update_time(now_s, phase=timer.phase)
        current_belief = self.belief_tracker.belief_state

        # 4. Check action confirmations in PendingActionLedger
        active_pending = self.pending_ledger.active_actions
        if active_pending:
            self.pending_ledger.check_confirmations(
                detected_entities=entity_states,
                current_time_s=now_s,
            )

        # 5. Assemble unified MatchState
        return MatchState(
            schema_version="1.0.0",
            match_time_s=round(elapsed_s, 2),
            time_remaining_s=round(timer.time_remaining_s, 2),
            phase=timer.phase,
            screen_state=screen_state,
            ally_elixir=elixir.value,
            hand=hand.hand,
            upcoming_card=hand.upcoming,
            towers=towers.towers,
            entities=entity_states,
            belief=current_belief,
            pending_actions=tuple(self.pending_ledger.active_actions),
            tick=self._tick,
        )
