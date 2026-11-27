"""ArenaByteTracker: Temporal multi-object tracker for Clash Royale entities in 18x32 tile coordinates."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, Team
from aegiscr.contracts.schemas import EntityState
from aegiscr.vision.detector import DetectedEntity

logger = logging.getLogger("aegiscr.vision.tracker")


class TrackState(IntEnum):
    """Lifecycle states of an entity track."""
    TENTATIVE = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


@dataclass(slots=True)
class TrackedEntity:
    """A tracked continuous entity on the 18x32 arena grid with velocity and trajectory history."""
    track_id: int
    card_id: CanonicalCardID
    team: Team
    kind: EntityKind
    position: TilePoint
    velocity: Tuple[float, float]  # (vx, vy) in tiles per second
    confidence: float
    state: TrackState = TrackState.TENTATIVE
    is_uncertain: bool = False
    hp_fraction: float = 1.0
    age_frames: int = 1
    time_since_update: int = 0
    trajectory: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, timestamp_s)

    def predict(self, dt_s: float) -> TilePoint:
        """Projects next position based on estimated velocity."""
        new_x = float(np.clip(self.position.x + self.velocity[0] * dt_s, 0.0, 18.0))
        new_y = float(np.clip(self.position.y + self.velocity[1] * dt_s, 0.0, 32.0))
        return TilePoint(x=new_x, y=new_y)

    def update(self, det: DetectedEntity, timestamp_s: float, dt_s: float) -> None:
        """Updates track with a new matched detection."""
        if dt_s > 0.001:
            vx = (det.arena_position.x - self.position.x) / dt_s
            vy = (det.arena_position.y - self.position.y) / dt_s
            # Smooth velocity with exponential moving average
            alpha = 0.6
            self.velocity = (
                alpha * vx + (1.0 - alpha) * self.velocity[0],
                alpha * vy + (1.0 - alpha) * self.velocity[1],
            )

        self.position = det.arena_position
        if det.card_id != CanonicalCardID.UNKNOWN:
            self.card_id = det.card_id
        self.confidence = 0.7 * self.confidence + 0.3 * det.confidence
        self.hp_fraction = det.hp_fraction
        self.time_since_update = 0
        self.age_frames += 1

        if self.state == TrackState.TENTATIVE and self.age_frames >= 2:
            self.state = TrackState.TRACKED
        elif self.state == TrackState.LOST:
            self.state = TrackState.TRACKED

        self.is_uncertain = (self.confidence < 0.40) or (self.card_id == CanonicalCardID.UNKNOWN)
        self.trajectory.append((self.position.x, self.position.y, timestamp_s))
        if len(self.trajectory) > 60:
            self.trajectory.pop(0)

    def mark_missed(self) -> None:
        """Increments missed frame counter when detection is occluded or not detected."""
        self.time_since_update += 1
        self.age_frames += 1
        if self.state == TrackState.TRACKED and self.time_since_update >= 2:
            self.state = TrackState.LOST
        self.is_uncertain = True

    def to_entity_state(self) -> EntityState:
        """Converts tracked entity to canonical EntityState schema."""
        # Estimate coarse discrete HP based on standard troop health ~800
        base_max_hp = 800
        curr_hp = max(1, int(round(self.hp_fraction * base_max_hp)))
        return EntityState(
            entity_id=self.track_id,
            card_id=self.card_id,
            team=self.team,
            kind=self.kind,
            position=self.position,
            hp=curr_hp,
            max_hp=base_max_hp,
            confidence=round(self.confidence, 3),
            is_uncertain=self.is_uncertain,
            is_stealthed=False,
            level=11,
        )


def _compute_cost_matrix(tracks: Sequence[TrackedEntity], detections: Sequence[DetectedEntity], dt_s: float) -> np.ndarray:
    """Computes Euclidean distance matrix between predicted track positions and detections."""
    if not tracks or not detections:
        return np.empty((len(tracks), len(detections)), dtype=np.float32)

    cost = np.zeros((len(tracks), len(detections)), dtype=np.float32)
    for i, trk in enumerate(tracks):
        pred_pos = trk.predict(dt_s)
        for j, det in enumerate(detections):
            # Penalty for mismatched team
            if trk.team != det.team:
                cost[i, j] = 999.0
                continue
            dx = pred_pos.x - det.arena_position.x
            dy = pred_pos.y - det.arena_position.y
            dist = float(np.hypot(dx, dy))

            # Bonus for matching card label
            if trk.card_id == det.card_id and trk.card_id != CanonicalCardID.UNKNOWN:
                dist *= 0.8
            cost[i, j] = dist
    return cost


def _linear_assignment(cost_matrix: np.ndarray, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Greedy bipartite matching under distance threshold."""
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    matches = []
    unmatched_tracks = set(range(cost_matrix.shape[0]))
    unmatched_dets = set(range(cost_matrix.shape[1]))

    # Flatten and sort by lowest distance
    flat_indices = np.argsort(cost_matrix, axis=None)
    for idx in flat_indices:
        r, c = divmod(int(idx), cost_matrix.shape[1])
        if r in unmatched_tracks and c in unmatched_dets:
            if cost_matrix[r, c] <= thresh:
                matches.append((r, c))
                unmatched_tracks.remove(r)
                unmatched_dets.remove(c)

    return matches, sorted(list(unmatched_tracks)), sorted(list(unmatched_dets))


class ArenaByteTracker:
    """Two-stage ByteTrack multi-object tracker operating in continuous 18x32 tile coordinates."""

    def __init__(
        self,
        max_lost_frames: int = 10,
        dist_threshold: float = 3.5,  # Max distance in tiles for association
        high_conf_thresh: float = 0.40,
    ) -> None:
        self.max_lost_frames = max_lost_frames
        self.dist_threshold = dist_threshold
        self.high_conf_thresh = high_conf_thresh
        self._next_id: int = 1
        self.tracks: List[TrackedEntity] = []
        self._last_timestamp_s: float = 0.0

    def reset(self) -> None:
        """Resets all tracks for a fresh match."""
        self.tracks.clear()
        self._next_id = 1
        self._last_timestamp_s = 0.0

    def update(self, detections: Sequence[DetectedEntity], timestamp_s: float) -> List[TrackedEntity]:
        """Updates tracker state with new visual detections."""
        dt_s = (timestamp_s - self._last_timestamp_s) if self._last_timestamp_s > 0.0 else 0.033
        dt_s = max(0.005, min(0.5, dt_s))
        self._last_timestamp_s = timestamp_s

        # Separate detections into high-confidence and low-confidence
        dets_high: List[DetectedEntity] = []
        dets_low: List[DetectedEntity] = []
        for det in detections:
            if det.confidence >= self.high_conf_thresh:
                dets_high.append(det)
            else:
                dets_low.append(det)

        active_tracks = [t for t in self.tracks if t.state in (TrackState.TRACKED, TrackState.TENTATIVE)]
        lost_tracks = [t for t in self.tracks if t.state == TrackState.LOST]

        # Stage 1: Match active tracks with high-confidence detections
        cost_stage1 = _compute_cost_matrix(active_tracks, dets_high, dt_s)
        matches1, u_tracks1_idx, u_dets_high_idx = _linear_assignment(cost_stage1, thresh=self.dist_threshold)

        for trk_idx, det_idx in matches1:
            active_tracks[trk_idx].update(dets_high[det_idx], timestamp_s, dt_s)

        # Stage 2: Match remaining active tracks with low-confidence detections
        rem_active = [active_tracks[i] for i in u_tracks1_idx]
        cost_stage2 = _compute_cost_matrix(rem_active, dets_low, dt_s)
        matches2, u_tracks2_idx, _ = _linear_assignment(cost_stage2, thresh=self.dist_threshold * 0.9)

        for trk_idx, det_idx in matches2:
            rem_active[trk_idx].update(dets_low[det_idx], timestamp_s, dt_s)

        # Remaining active tracks become missed
        for trk_idx in u_tracks2_idx:
            rem_active[trk_idx].mark_missed()

        # Stage 3: Match unmatched high-confidence detections with lost tracks
        unmatched_dets_high = [dets_high[i] for i in u_dets_high_idx]
        cost_stage3 = _compute_cost_matrix(lost_tracks, unmatched_dets_high, dt_s)
        matches3, u_lost_idx, u_new_dets_idx = _linear_assignment(cost_stage3, thresh=self.dist_threshold * 1.2)

        for trk_idx, det_idx in matches3:
            lost_tracks[trk_idx].update(unmatched_dets_high[det_idx], timestamp_s, dt_s)

        # Unmatched lost tracks also age
        for trk_idx in u_lost_idx:
            lost_tracks[trk_idx].mark_missed()

        # Create new tracks for completely unmatched high-confidence detections
        for det_idx in u_new_dets_idx:
            det = unmatched_dets_high[det_idx]
            new_trk = TrackedEntity(
                track_id=self._next_id,
                card_id=det.card_id,
                team=det.team,
                kind=det.kind,
                position=det.arena_position,
                velocity=(0.0, 0.0),
                confidence=det.confidence,
                state=TrackState.TRACKED if det.confidence > 0.50 else TrackState.TENTATIVE,
                is_uncertain=det.is_uncertain,
                hp_fraction=det.hp_fraction,
                age_frames=1,
                time_since_update=0,
                trajectory=[(det.arena_position.x, det.arena_position.y, timestamp_s)],
            )
            self._next_id += 1
            self.tracks.append(new_trk)

        # Remove dead tracks
        surviving_tracks = []
        for t in self.tracks:
            if t.time_since_update >= self.max_lost_frames:
                t.state = TrackState.REMOVED
            else:
                surviving_tracks.append(t)
        self.tracks = surviving_tracks

        # Return active tracks
        return [t for t in self.tracks if t.state in (TrackState.TRACKED, TrackState.TENTATIVE)]
