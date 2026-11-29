"""ArenaByteTracker: Temporal multi-object tracker for Clash Royale entities in 18x32 tile coordinates."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, Team
from aegiscr.contracts.schemas import EntityState
from aegiscr.vision.detector import DetectedEntity

logger = logging.getLogger("aegiscr.vision.tracker")

# Physical speed ceilings in tiles/s; buildings do not move.
MAX_SPEED_TILES_S: Dict[EntityKind, float] = {
    EntityKind.TROOP: 6.0,
    EntityKind.SPELL: 6.0,
    EntityKind.PROJECTILE: 12.0,
    EntityKind.BUILDING: 0.0,
    EntityKind.TOWER: 0.0,
}
MIN_VELOCITY_DT_S = 0.015  # duplicate / burst frames carry no velocity information
LABEL_SWITCH_VOTES = 3  # consecutive contrary detections before a confirmed track changes card or team
TEAM_MISMATCH_PENALTY_TILES = 1.5
CARD_MISMATCH_PENALTY_TILES = 1.0  # two different known cards side by side must not trade identities
DUPLICATE_RADIUS_TILES = 0.75
INF_COST = 999.0
COAST_TIME_S = 0.8  # an unseen confirmed track is still emitted (predicted, uncertain) for this long; measured on a
# 25 s live recording (2026-11-29): at 0.35 s, 22 gaps > 0.1 s and a 0.77 s max; at 0.8 s, 2 gaps and a 0.30 s max
COAST_VELOCITY_DAMPING = 0.8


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
    hp_fraction: Optional[float] = None  # last HP-bar reading; None = never measured
    age_frames: int = 1
    time_since_update: int = 0
    trajectory: List[Tuple[float, float, float]] = field(default_factory=list)  # (x, y, timestamp_s)
    last_seen_s: float = 0.0
    hits: int = 1
    pending_card: Optional[CanonicalCardID] = None
    pending_card_votes: int = 0
    pending_team_votes: int = 0

    def predict(self, dt_s: float) -> TilePoint:
        """Projects the position dt_s ahead with the estimated velocity (no clamping: off-grid stays off-grid)."""
        return TilePoint(x=self.position.x + self.velocity[0] * dt_s, y=self.position.y + self.velocity[1] * dt_s)

    def update(self, det: DetectedEntity, timestamp_s: float, dt_s: Optional[float] = None) -> None:
        """Updates the track with a matched detection; dt is the time since this track was last seen."""
        dt = timestamp_s - self.last_seen_s if dt_s is None else dt_s
        if dt >= MIN_VELOCITY_DT_S:
            vx = (det.arena_position.x - self.position.x) / dt
            vy = (det.arena_position.y - self.position.y) / dt
            limit = MAX_SPEED_TILES_S.get(self.kind, 6.0)
            speed = math.hypot(vx, vy)
            if speed > limit:
                scale = limit / speed if speed > 0 else 0.0
                vx, vy = vx * scale, vy * scale
            alpha = 0.6
            self.velocity = (alpha * vx + (1.0 - alpha) * self.velocity[0], alpha * vy + (1.0 - alpha) * self.velocity[1])

        self.position = det.arena_position
        self._vote_card(det.card_id)
        self._vote_team(det.team)
        self.confidence = 0.7 * self.confidence + 0.3 * det.confidence
        if det.hp_fraction is not None:
            self.hp_fraction = det.hp_fraction
        self.time_since_update = 0
        self.age_frames += 1
        self.hits += 1
        self.last_seen_s = timestamp_s

        if self.state == TrackState.TENTATIVE and self.hits >= 2:
            self.state = TrackState.TRACKED
        elif self.state == TrackState.LOST:
            self.state = TrackState.TRACKED

        self.is_uncertain = det.is_uncertain or self.confidence < 0.45 or self.card_id == CanonicalCardID.UNKNOWN
        self.trajectory.append((self.position.x, self.position.y, timestamp_s))
        if len(self.trajectory) > 60:
            self.trajectory.pop(0)

    def _vote_card(self, card: CanonicalCardID) -> None:
        if card == CanonicalCardID.UNKNOWN or card == self.card_id:
            self.pending_card, self.pending_card_votes = None, 0
            return
        if self.card_id == CanonicalCardID.UNKNOWN:
            self.card_id = card
            return
        self.pending_card_votes = self.pending_card_votes + 1 if card == self.pending_card else 1
        self.pending_card = card
        if self.pending_card_votes >= LABEL_SWITCH_VOTES:
            self.card_id, self.pending_card, self.pending_card_votes = card, None, 0

    def _vote_team(self, team: Team) -> None:
        if team == self.team:
            self.pending_team_votes = 0
            return
        self.pending_team_votes += 1
        if self.pending_team_votes >= LABEL_SWITCH_VOTES:
            self.team, self.pending_team_votes = team, 0

    def mark_missed(self) -> None:
        """No detection this frame: an unconfirmed track dies, a confirmed one is LOST (not emitted)."""
        self.time_since_update += 1
        self.age_frames += 1
        self.hits = 0
        self.state = TrackState.REMOVED if self.state == TrackState.TENTATIVE else TrackState.LOST
        self.is_uncertain = True

    def to_entity_state(self, position: Optional[TilePoint] = None) -> EntityState:
        """Canonical EntityState. Max HP is the card's level-11 catalog HP (level not read); hp comes from the HP bar
        when one was read, otherwise it is reported as full with hp_measured=False. Spells have no HP (0 / 0)."""
        info = CARD_CATALOG.get(self.card_id)
        max_hp = info.hitpoints_lvl11 if info is not None and info.hitpoints_lvl11 else 0
        if self.kind in (EntityKind.SPELL, EntityKind.PROJECTILE):
            max_hp = 0
        measured = self.hp_fraction is not None and max_hp > 0
        hp = int(round(self.hp_fraction * max_hp)) if measured else max_hp
        return EntityState(
            entity_id=self.track_id,
            card_id=self.card_id,
            team=self.team,
            kind=self.kind,
            position=position or self.position,
            hp=hp,
            max_hp=max_hp,
            confidence=round(self.confidence, 3),
            is_uncertain=self.is_uncertain,
            is_stealthed=False,
            level=0,
            velocity=(round(self.velocity[0], 3), round(self.velocity[1], 3)),
            hp_measured=measured,
            missed_frames=self.time_since_update,
        )

    def coast_position(self, timestamp_s: float) -> TilePoint:
        """Position predicted while briefly unseen, with damped velocity (DEF-P3-MED-05)."""
        return self.predict(COAST_VELOCITY_DAMPING * max(0.0, timestamp_s - self.last_seen_s))


def _compute_cost_matrix(
    tracks: Sequence[TrackedEntity], detections: Sequence[DetectedEntity], dt_s: Optional[float] = None, timestamp_s: Optional[float] = None
) -> np.ndarray:
    """Distance between predicted track positions and detections; different kinds never match (INF_COST)."""
    cost = np.full((len(tracks), len(detections)), INF_COST, dtype=np.float32)
    for i, trk in enumerate(tracks):
        dt = dt_s if dt_s is not None else max(0.0, (timestamp_s or trk.last_seen_s) - trk.last_seen_s)
        pred = trk.predict(dt)
        for j, det in enumerate(detections):
            if trk.kind != det.kind:
                continue
            dist = float(np.hypot(pred.x - det.arena_position.x, pred.y - det.arena_position.y))
            if trk.card_id == det.card_id and trk.card_id != CanonicalCardID.UNKNOWN:
                dist *= 0.8
            elif CanonicalCardID.UNKNOWN not in (trk.card_id, det.card_id):
                dist += CARD_MISMATCH_PENALTY_TILES
            if trk.team != det.team:
                dist += TEAM_MISMATCH_PENALTY_TILES
            cost[i, j] = dist
    return cost


def _hungarian(cost: np.ndarray) -> List[Tuple[int, int]]:
    """Exact minimum-cost assignment (Kuhn-Munkres, O(n^3)) for a rectangular matrix."""
    n_rows, n_cols = cost.shape
    n = max(n_rows, n_cols)
    a = np.full((n + 1, n + 1), INF_COST * 10, dtype=np.float64)
    a[1 : n_rows + 1, 1 : n_cols + 1] = cost
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    p = np.zeros(n + 1, dtype=np.int64)  # p[col] = row assigned to col
    way = np.zeros(n + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n + 1, np.inf)
        used = np.zeros(n + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            free = ~used[1:]
            cur = a[i0, 1:] - u[i0] - v[1:]
            better = free & (cur < minv[1:])
            minv[1:][better] = cur[better]
            way[1:][better] = j0
            cand = np.where(free, minv[1:], np.inf)
            j1 = int(np.argmin(cand)) + 1
            delta = cand[j1 - 1]
            u[p[used]] += delta
            v[used] -= delta
            minv[1:][~used[1:]] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    return [(int(p[j]) - 1, j - 1) for j in range(1, n + 1) if 0 < p[j] <= n_rows and j <= n_cols]


def _linear_assignment(cost_matrix: np.ndarray, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Optimal bipartite matching; pairs above the distance threshold stay unmatched."""
    rows, cols = cost_matrix.shape
    if cost_matrix.size == 0:
        return [], list(range(rows)), list(range(cols))
    # Gate first: a pair above thresh must never be preferred over leaving it unmatched, otherwise the optimum can
    # trade a valid cheap pair for two invalid ones that are then discarded (PR #1 review).
    gated = np.where(cost_matrix <= thresh, cost_matrix, INF_COST * 10).astype(np.float64)
    matches = sorted((r, c) for r, c in _hungarian(gated) if cost_matrix[r, c] <= thresh)
    matched_r = {r for r, _ in matches}
    matched_c = {c for _, c in matches}
    return matches, [r for r in range(rows) if r not in matched_r], [c for c in range(cols) if c not in matched_c]


class ArenaByteTracker:
    """Three-stage ByteTrack-style tracker in continuous 18x32 tile coordinates with time-based lifecycle."""

    def __init__(
        self,
        max_lost_time_s: float = 1.2,
        dist_threshold: float = 3.5,  # Max distance in tiles for association
        high_conf_thresh: float = 0.40,
    ) -> None:
        self.max_lost_time_s = max_lost_time_s
        self.dist_threshold = dist_threshold
        self.high_conf_thresh = high_conf_thresh
        self._next_id: int = 1
        self.tracks: List[TrackedEntity] = []

    def reset(self) -> None:
        """Resets all tracks for a fresh match."""
        self.tracks.clear()
        self._next_id = 1

    def update(self, detections: Sequence[DetectedEntity], timestamp_s: float) -> List[TrackedEntity]:
        """Updates tracker state with new visual detections; returns confirmed tracks seen this frame."""
        dets_high = [d for d in detections if d.confidence >= self.high_conf_thresh]
        dets_low = [d for d in detections if d.confidence < self.high_conf_thresh]

        active = [t for t in self.tracks if t.state in (TrackState.TRACKED, TrackState.TENTATIVE)]
        lost = [t for t in self.tracks if t.state == TrackState.LOST]

        # Stage 1: active tracks vs high-confidence detections
        m1, u_trk1, u_high = _linear_assignment(_compute_cost_matrix(active, dets_high, timestamp_s=timestamp_s), self.dist_threshold)
        for ti, di in m1:
            active[ti].update(dets_high[di], timestamp_s)

        # Stage 2: remaining active tracks vs low-confidence detections
        rem = [active[i] for i in u_trk1]
        m2, u_trk2, _ = _linear_assignment(_compute_cost_matrix(rem, dets_low, timestamp_s=timestamp_s), self.dist_threshold * 0.9)
        for ti, di in m2:
            rem[ti].update(dets_low[di], timestamp_s)
        for ti in u_trk2:
            rem[ti].mark_missed()

        # Stage 3: lost tracks vs leftover high-confidence detections (prediction over the time they were unseen)
        left = [dets_high[i] for i in u_high]
        m3, u_lost, u_new = _linear_assignment(_compute_cost_matrix(lost, left, timestamp_s=timestamp_s), self.dist_threshold * 1.2)
        for ti, di in m3:
            lost[ti].update(left[di], timestamp_s)
        for ti in u_lost:
            lost[ti].mark_missed()

        # New tentative tracks, except a single-unit card re-detected on top of its own confirmed track.
        seen = [t for t in self.tracks if t.state == TrackState.TRACKED and t.time_since_update == 0]
        for di in u_new:
            det = left[di]
            info = CARD_CATALOG.get(det.card_id)
            single_unit = info is not None and info.count == 1
            if single_unit and any(
                t.card_id == det.card_id and t.team == det.team
                and math.hypot(t.position.x - det.arena_position.x, t.position.y - det.arena_position.y) <= DUPLICATE_RADIUS_TILES
                for t in seen
            ):
                continue
            self.tracks.append(
                TrackedEntity(
                    track_id=self._next_id,
                    card_id=det.card_id,
                    team=det.team,
                    kind=det.kind,
                    position=det.arena_position,
                    velocity=(0.0, 0.0),
                    confidence=det.confidence,
                    state=TrackState.TENTATIVE,
                    is_uncertain=det.is_uncertain,
                    hp_fraction=det.hp_fraction,
                    trajectory=[(det.arena_position.x, det.arena_position.y, timestamp_s)],
                    last_seen_s=timestamp_s,
                )
            )
            self._next_id += 1

        for t in self.tracks:
            if t.state == TrackState.LOST and timestamp_s - t.last_seen_s > self.max_lost_time_s:
                t.state = TrackState.REMOVED
        self.tracks = [t for t in self.tracks if t.state != TrackState.REMOVED]
        return [t for t in self.tracks if t.state == TrackState.TRACKED and t.time_since_update == 0]

    def coasting(self, timestamp_s: float) -> List[TrackedEntity]:
        """Confirmed tracks lost for at most COAST_TIME_S: briefly occluded, not dead (emit as uncertain)."""
        return [t for t in self.tracks if t.state == TrackState.LOST and timestamp_s - t.last_seen_s <= COAST_TIME_S]
