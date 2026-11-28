"""Unit and integration tests for ArenaByteTracker (Phase 3)."""

import pytest

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, Team
from aegiscr.vision.detector import DetectedEntity
from aegiscr.vision.tracker import ArenaByteTracker, TrackState, TrackedEntity


def make_dummy_det(
    x: float,
    y: float,
    card_id: CanonicalCardID = CanonicalCardID.HOG_RIDER,
    team: Team = Team.ALLY,
    conf: float = 0.85,
) -> DetectedEntity:
    return DetectedEntity(
        bbox_pixel=(x * 20.0, y * 20.0, x * 20.0 + 30.0, y * 20.0 + 30.0),
        arena_position=TilePoint(x=x, y=y),
        card_id=card_id,
        raw_label="hog-rider",
        team=team,
        kind=EntityKind.TROOP,
        confidence=conf,
        is_uncertain=False,
        hp_fraction=1.0,
    )


class TestArenaByteTracker:
    def test_single_track_creation_and_lifecycle(self):
        tracker = ArenaByteTracker(dist_threshold=3.0)

        # Frame 1: Detection initiates tentative track
        det1 = make_dummy_det(x=5.0, y=10.0, conf=0.80)
        active1 = tracker.update([det1], timestamp_s=1.0)
        assert active1 == []  # tentative tracks are not emitted
        assert tracker.tracks[0].track_id == 1 and tracker.tracks[0].state == TrackState.TENTATIVE

        # Frame 2: Same entity moved slightly -> confirmed TRACKED
        det2 = make_dummy_det(x=5.2, y=10.5, conf=0.85)
        active2 = tracker.update([det2], timestamp_s=1.1)
        assert len(active2) == 1
        assert active2[0].track_id == 1
        assert active2[0].state == TrackState.TRACKED
        assert active2[0].position == TilePoint(x=5.2, y=10.5)

    def test_velocity_estimation(self):
        tracker = ArenaByteTracker(dist_threshold=3.0)

        det1 = make_dummy_det(x=4.0, y=10.0)
        tracker.update([det1], timestamp_s=1.0)

        # Move 1.0 tile in y in 0.1s => vy ~ 10 tiles/sec
        det2 = make_dummy_det(x=4.0, y=11.0)
        active = tracker.update([det2], timestamp_s=1.1)
        assert len(active) == 1
        trk = active[0]
        assert trk.velocity[1] > 3.0  # Positive forward velocity

    def test_trajectory_history(self):
        tracker = ArenaByteTracker()
        for i in range(5):
            det = make_dummy_det(x=5.0, y=10.0 + i * 0.5)
            active = tracker.update([det], timestamp_s=1.0 + i * 0.1)

        trk = active[0]
        assert len(trk.trajectory) == 5
        assert trk.trajectory[-1] == (5.0, 12.0, 1.4)

    def test_occlusion_and_missed_frames_recovery(self):
        tracker = ArenaByteTracker(max_lost_time_s=0.5)

        det1 = make_dummy_det(x=5.0, y=10.0)
        tracker.update([det1], timestamp_s=1.0)
        det2 = make_dummy_det(x=5.1, y=10.2)
        tracker.update([det2], timestamp_s=1.1)

        # 2 frames with no detection (occluded behind bridge / smoke)
        tracker.update([], timestamp_s=1.2)
        tracker.update([], timestamp_s=1.3)
        assert len(tracker.tracks) == 1
        assert tracker.tracks[0].state == TrackState.LOST

        # Reappears nearby -> matched to same track_id
        det_reappear = make_dummy_det(x=5.3, y=10.6)
        active = tracker.update([det_reappear], timestamp_s=1.4)
        assert len(active) == 1
        assert active[0].track_id == 1
        assert active[0].state == TrackState.TRACKED

    def test_dead_track_removal(self):
        tracker = ArenaByteTracker(max_lost_time_s=0.3)

        tracker.update([make_dummy_det(x=5.0, y=10.0)], timestamp_s=0.9)
        tracker.update([make_dummy_det(x=5.0, y=10.0)], timestamp_s=1.0)

        # Unseen for more than max_lost_time_s
        for i in range(4):
            tracker.update([], timestamp_s=1.1 + i * 0.1)

        assert len(tracker.tracks) == 0

    def test_two_stage_low_confidence_recovery(self):
        tracker = ArenaByteTracker(high_conf_thresh=0.50)

        # High confidence initial detection
        tracker.update([make_dummy_det(x=5.0, y=10.0, conf=0.85)], timestamp_s=0.9)
        tracker.update([make_dummy_det(x=5.0, y=10.0, conf=0.85)], timestamp_s=1.0)

        # Next frame: detection drops confidence to 0.35 (e.g. motion blur)
        det_low = make_dummy_det(x=5.1, y=10.2, conf=0.35)
        active = tracker.update([det_low], timestamp_s=1.1)

        # Should still recover and maintain track_id
        assert len(active) == 1
        assert active[0].track_id == 1

    def test_tracker_reset(self):
        tracker = ArenaByteTracker()
        det = make_dummy_det(x=5.0, y=10.0)
        tracker.update([det], timestamp_s=1.0)
        assert len(tracker.tracks) == 1

        tracker.reset()
        assert len(tracker.tracks) == 0
        assert tracker._next_id == 1


def test_gated_assignment_keeps_the_valid_pair() -> None:
    """PR #1 review: with costs [[1, 4], [4, 100]] and threshold 3.5 the valid (0, 0) pair must be matched."""
    import numpy as np

    from aegiscr.vision.tracker import _linear_assignment

    matches, u_tracks, u_dets = _linear_assignment(np.array([[1.0, 4.0], [4.0, 100.0]], dtype=np.float32), thresh=3.5)
    assert matches == [(0, 0)] and u_tracks == [1] and u_dets == [1]
