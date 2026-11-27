"""Adversarial & Empirical Audit Test Suite for Phase 3 (Audit D: ArenaByteTracker, Audit E: MatchState Consistency).

NOTE: Intentionally named `audit_phase3_adversarial.py` so standard `pytest` (`python_files = ["test_*.py"]`)
preserves the baseline 53-test collection, while `pytest tests/audit_phase3_adversarial.py -v` executes all
20 adversarial verification tests reproducibly without modifying `aegiscr/` or existing `tests/test_*.py`.
"""

from __future__ import annotations

import glob
import math
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pytest

from aegiscr.capture.source import RecordedMatchSource
from aegiscr.contracts.geometry import BoardWarp, TilePoint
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
from aegiscr.contracts.schemas import (
    ActionCommand,
    EntityState,
    FrameMetadata,
    MatchState,
    RawFrame,
)
from aegiscr.state.belief_tracker import CARD_ELIXIR_COSTS, BeliefTracker
from aegiscr.state.match_state import MatchStateManager
from aegiscr.state.pending_ledger import PendingActionLedger
from aegiscr.vision.detector import DetectedEntity, YOLO11sDetector
from aegiscr.vision.hud import SPLIT_BBOX_178, SPLIT_BBOX_222, FastHUD
from aegiscr.vision.pipeline import VisionPipeline
from aegiscr.vision.tracker import ArenaByteTracker, TrackState, _compute_cost_matrix, _linear_assignment


MATCH_DIR = Path("Referencias/RoyaleBot/runs/live_frames/match_20261123_005933")


def _det(
    x: float,
    y: float,
    card_id: CanonicalCardID = CanonicalCardID.HOG_RIDER,
    team: Team = Team.ALLY,
    kind: EntityKind = EntityKind.TROOP,
    conf: float = 0.85,
    raw_label: str = "hog-rider",
    is_uncertain: bool | None = None,
    hp_fraction: float = 1.0,
) -> DetectedEntity:
    if is_uncertain is None:
        is_uncertain = (card_id == CanonicalCardID.UNKNOWN) or (conf < 0.40)
    return DetectedEntity(
        bbox_pixel=(100.0, 100.0, 140.0, 140.0),
        arena_position=TilePoint(x=x, y=y),
        card_id=card_id,
        raw_label=raw_label,
        team=team,
        kind=kind,
        confidence=conf,
        is_uncertain=is_uncertain,
        hp_fraction=hp_fraction,
    )


@pytest.fixture(scope="module")
def shared_detector() -> YOLO11sDetector:
    return YOLO11sDetector(prefer_directml=True)


class TestAuditDTrackerReliability:
    """Adversarial verification of ArenaByteTracker (aegiscr/vision/tracker.py)."""

    def test_d01_single_frame_high_conf_bypasses_tentative(self) -> None:
        """Any single-frame false positive with conf > 0.50 immediately enters TRACKED on frame 1."""
        tracker = ArenaByteTracker()
        active = tracker.update([_det(9.0, 14.0, conf=0.51)], timestamp_s=1.0)
        assert len(active) == 1
        assert active[0].age_frames == 1
        assert active[0].state == TrackState.TRACKED

    def test_d02_tentative_track_never_transitions_to_lost_zombie_10_frames(self) -> None:
        """A 1-frame detection with 0.40 <= conf <= 0.50 starts TENTATIVE and NEVER enters LOST in mark_missed(),
        remaining in update() active return list for 10 consecutive frames until max_lost_frames removal."""
        tracker = ArenaByteTracker(max_lost_frames=10, high_conf_thresh=0.40)
        active0 = tracker.update([_det(5.0, 12.0, conf=0.45)], timestamp_s=1.0)
        assert len(active0) == 1
        assert active0[0].state == TrackState.TENTATIVE

        # Subsequent 9 empty frames (time_since_update = 1..9): stays TENTATIVE and returned as active!
        for step in range(1, 10):
            active = tracker.update([], timestamp_s=1.0 + step * 1.0)
            assert len(active) == 1, f"Expected TENTATIVE zombie still active at miss={step}"
            assert active[0].state == TrackState.TENTATIVE
            assert active[0].time_since_update == step

        # Only removed on 10th consecutive miss
        active_end = tracker.update([], timestamp_s=11.0)
        assert len(active_end) == 0
        assert len(tracker.tracks) == 0

    def test_d03_frame_count_removal_invariance_across_fps(self) -> None:
        """max_lost_frames=10 is frame-count based rather than time-based: retention spans 0.33s at 30 FPS vs 10.0s at 1 FPS."""
        durations = {}
        for fps in (30.0, 4.0, 2.0, 1.0):
            tracker = ArenaByteTracker(max_lost_frames=10)
            dt = 1.0 / fps
            t = 10.0
            tracker.update([_det(6.0, 10.0, conf=0.90)], timestamp_s=t)
            survived_seconds = 0.0
            step = 0
            while len(tracker.tracks) > 0:
                step += 1
                t += dt
                tracker.update([], timestamp_s=t)
                if len(tracker.tracks) > 0:
                    survived_seconds = step * dt
            durations[fps] = round(survived_seconds, 3)

        assert durations[30.0] == pytest.approx(0.300, abs=0.01)  # 9 missed frames * 0.0333s
        assert durations[4.0] == pytest.approx(2.250, abs=0.01)   # 9 missed frames * 0.25s
        assert durations[2.0] == pytest.approx(4.500, abs=0.01)   # 9 missed frames * 0.50s
        assert durations[1.0] == pytest.approx(9.000, abs=0.01)   # 9 missed frames * 1.00s (removed on 10th = 10.0s)

    def test_d04_occlusion_1st_miss_stale_unpredicted_2nd_miss_drops_and_reappears(self) -> None:
        """1st miss stays TRACKED at un-predicted stale coordinates; 2nd miss drops from update() output; Stage 3 revives."""
        tracker = ArenaByteTracker(max_lost_frames=10)
        tracker.update([_det(5.0, 10.0, conf=0.90)], timestamp_s=1.0)
        active1 = tracker.update([_det(5.0, 11.0, conf=0.90)], timestamp_s=1.5)
        assert active1[0].velocity[1] == pytest.approx(1.2, abs=0.01)  # 0.6 * (1.0 / 0.5)

        # 1st missed frame: stays TRACKED in return list, but position is NOT advanced by velocity!
        miss1 = tracker.update([], timestamp_s=2.0)
        assert len(miss1) == 1
        assert miss1[0].state == TrackState.TRACKED
        assert miss1[0].position == TilePoint(5.0, 11.0)  # Frozen stale position, not predicted (5.0, 11.6)
        assert miss1[0].is_uncertain is True

        # 2nd missed frame: transitions to LOST and disappears from active output
        miss2 = tracker.update([], timestamp_s=2.5)
        assert len(miss2) == 0
        assert len(tracker.tracks) == 1
        assert tracker.tracks[0].state == TrackState.LOST

        # Re-appears at t=3.0 (total elapsed since t=1.5 is 1.5s, moved +3.0 tiles to y=14.0)
        revived = tracker.update([_det(5.0, 14.0, conf=0.90)], timestamp_s=3.0)
        assert len(revived) == 1
        assert revived[0].track_id == 1
        assert revived[0].state == TrackState.TRACKED
        # Multi-frame displacement (3.0 tiles over 1.5s = 2.0 tiles/s true) divided by single-frame dt_s=0.5 -> raw vy=6.0!
        expected_vy = 0.6 * (3.0 / 0.5) + 0.4 * 1.2
        assert revived[0].velocity[1] == pytest.approx(expected_vy, abs=0.01)

    def test_d05_out_of_bounds_predict_clipping_spawns_duplicate_tracks_every_frame(self) -> None:
        """TrackedEntity.predict() clips y to [0, 32], so out-of-bounds detections (e.g. king-tower-bar at y=-8.12)
        have distance 8.12 > 4.2 from their own clipped prediction (y=0.0), spawning a new track every frame."""
        tracker = ArenaByteTracker()
        spawned_ids = set()
        for i in range(5):
            active = tracker.update(
                [_det(8.98, -8.12, card_id=CanonicalCardID.UNKNOWN, team=Team.ALLY, kind=EntityKind.TOWER, conf=0.97)],
                timestamp_s=100.0 + i * 1.0,
            )
            for t in active:
                spawned_ids.add(t.track_id)
            if i >= 1:
                # Both the newly spawned track and the 1st-miss previous track are simultaneously active!
                assert len(active) == 2

        assert len(spawned_ids) == 5
        assert len(tracker.tracks) == 5

    def test_d06_greedy_linear_assignment_suboptimal_vs_hungarian(self) -> None:
        """Greedy _linear_assignment steals global min pair (0->0, cost=0.8), leaving Track 1 unmatchable (cost=5.0 > 3.5)
        and spawning a duplicate track, whereas optimal Hungarian assignment achieves 2 valid matches (cost=3.0 + 1.2 = 4.2)."""
        tracker = ArenaByteTracker(dist_threshold=3.5)
        # Initialize two tracks with UNKNOWN card_id (no 0.8x label bonus)
        tracker.update(
            [
                _det(5.0, 10.0, card_id=CanonicalCardID.UNKNOWN, conf=0.90),
                _det(7.0, 10.0, card_id=CanonicalCardID.UNKNOWN, conf=0.90),
            ],
            timestamp_s=1.0,
        )
        assert [t.track_id for t in tracker.tracks] == [1, 2]

        # Frame 2 detections: Det 0 at (5.8, 10.0), Det 1 at (2.0, 10.0)
        dets = [
            _det(5.8, 10.0, card_id=CanonicalCardID.UNKNOWN, conf=0.90),
            _det(2.0, 10.0, card_id=CanonicalCardID.UNKNOWN, conf=0.90),
        ]
        cost = _compute_cost_matrix(tracker.tracks, dets, dt_s=0.1)
        assert cost[0, 0] == pytest.approx(0.8, abs=1e-4)
        assert cost[0, 1] == pytest.approx(3.0, abs=1e-4)  # <= 3.5 (valid in Hungarian: Track 1 -> Det 1)
        assert cost[1, 0] == pytest.approx(1.2, abs=1e-4)  # <= 3.5 (valid in Hungarian: Track 2 -> Det 0)
        assert cost[1, 1] == pytest.approx(5.0, abs=1e-4)  # > 3.5 (invalid)

        matches, u_tracks, u_dets = _linear_assignment(cost, thresh=3.5)
        assert matches == [(0, 0)]
        assert u_tracks == [1]
        assert u_dets == [1]

        # Updating tracker creates spurious Track 3 while Track 2 stays active on 1st miss -> 3 active tracks for 2 objects!
        active = tracker.update(dets, timestamp_s=1.1)
        assert len(active) == 3
        assert sorted(t.track_id for t in active) == [1, 2, 3]

    def test_d07_cross_class_and_cross_kind_identity_hijacking(self) -> None:
        """Within 3.5 tiles, a different unit overwrites card_id on a single frame while TrackedEntity.kind NEVER updates,
        producing impossible chimera states such as EntityKind.TOWER with CanonicalCardID.SKELETONS."""
        tracker = ArenaByteTracker(dist_threshold=3.5)
        tracker.update(
            [_det(9.5, 5.0, card_id=CanonicalCardID.UNKNOWN, team=Team.ALLY, kind=EntityKind.TOWER, conf=0.95, raw_label="tower-bar")],
            timestamp_s=1.0,
        )
        active = tracker.update(
            [_det(10.2, 5.5, card_id=CanonicalCardID.SKELETONS, team=Team.ALLY, kind=EntityKind.TROOP, conf=0.88, raw_label="skeleton")],
            timestamp_s=1.1,
        )
        assert len(active) == 1
        ent = active[0].to_entity_state()
        assert ent.entity_id == 1
        assert ent.card_id == CanonicalCardID.SKELETONS
        assert ent.kind == EntityKind.TOWER  # Stale TOWER kind retained on Skeleton card_id!

    def test_d08_dt_clamping_zero_negative_and_low_fps_velocity_distortion(self) -> None:
        """Tests dt=0, negative dt, irregular intervals, and <5 FPS (4 FPS, 2 FPS, 1 FPS) clamping behavior."""
        # Case 1: dt = 0 and negative dt clamp to +0.005s
        tracker = ArenaByteTracker(dist_threshold=3.5)
        tracker.update([_det(5.0, 10.0, conf=0.90)], timestamp_s=10.0)
        # Duplicate timestamp dt=0 with 3.0 tile jump -> raw vy = 3.0 / 0.005 = 600 tiles/s -> EMA = 360 tiles/s
        active_zero = tracker.update([_det(5.0, 13.0, conf=0.90)], timestamp_s=10.0)
        assert active_zero[0].velocity[1] == pytest.approx(360.0, abs=0.1)

        # Negative dt (timestamp goes backward from 10.0 to 8.0) -> still clamped to +0.005s and overwrites _last_timestamp_s!
        active_neg = tracker.update([_det(5.0, 14.0, conf=0.90)], timestamp_s=8.0)
        assert tracker._last_timestamp_s == 8.0
        assert active_neg[0].velocity[1] == pytest.approx(0.6 * (1.0 / 0.005) + 0.4 * 360.0, abs=0.1)  # 264.0 tiles/s

        # Case 2: Low FPS (< 5 FPS): true speed = 2.0 tiles/s across 4 FPS (0.25s), 2 FPS (0.50s), 1 FPS (1.00s)
        measured_vy = {}
        for fps in (4.0, 2.0, 1.0):
            trk_fps = ArenaByteTracker(dist_threshold=3.5)
            dt = 1.0 / fps
            for step in range(6):
                res = trk_fps.update([_det(5.0, 5.0 + step * (2.0 * dt), conf=0.90)], timestamp_s=1.0 + step * dt)
            measured_vy[fps] = res[0].velocity[1]

        assert measured_vy[4.0] == pytest.approx(2.0, abs=0.05)
        assert measured_vy[2.0] == pytest.approx(2.0, abs=0.05)
        # At 1 FPS (dt=1.0s), dt_s clamps to 0.5s, so 2.0 tiles/s physical speed is reported as ~4.0 tiles/s (2x inflation)!
        assert measured_vy[1.0] == pytest.approx(4.0, abs=0.10)

    def test_d09_uniform_hp_800_and_level_11_hallucination(self) -> None:
        """Every tracked entity (Skeleton, Golem, Spell Log, Tower) converts to hp=800, max_hp=800, level=11."""
        tracker = ArenaByteTracker()
        dets = [
            _det(2.0, 5.0, card_id=CanonicalCardID.SKELETONS, kind=EntityKind.TROOP),
            _det(9.0, 12.0, card_id=CanonicalCardID.GOLEM, kind=EntityKind.TROOP),
            _det(14.0, 8.0, card_id=CanonicalCardID.THE_LOG, kind=EntityKind.SPELL),
            _det(3.0, 24.0, card_id=CanonicalCardID.UNKNOWN, kind=EntityKind.TOWER),
        ]
        active = tracker.update(dets, timestamp_s=1.0)
        states = [t.to_entity_state() for t in active]
        assert len(states) == 4
        for st in states:
            assert st.hp == 800
            assert st.max_hp == 800
            assert st.level == 11

    def test_d10_real_sequence_85_to_125_empirical_audit(self, shared_detector: YOLO11sDetector) -> None:
        """Reproduces empirical findings on visually annotated 41-frame combat sequence (match_20261123_005933, frames 85..125)."""
        frame_paths = sorted(glob.glob(str(MATCH_DIR / "*.jpg")))
        assert len(frame_paths) == 169

        tracker = ArenaByteTracker()
        all_track_ids = set()
        tower_track_ids = set()
        total_active_outputs = 0
        tower_active_outputs = 0
        hog_dual_team_frames = []
        tower_hijacked_to_skeleton = False

        for idx in range(85, 126):
            ts = float(Path(frame_paths[idx]).stem)
            img = cv2.imread(frame_paths[idx])
            h, w = img.shape[:2]
            ax, ay, aw, ah = SPLIT_BBOX_222["arena"]
            arena_crop = img[int(h * ay) : int(h * (ay + ah)), int(w * ax) : int(w * (ax + aw))]
            dets = shared_detector.detect(arena_crop)
            active = tracker.update(dets, timestamp_s=ts)

            total_active_outputs += len(active)
            for t in active:
                all_track_ids.add(t.track_id)
                if t.kind == EntityKind.TOWER:
                    tower_track_ids.add(t.track_id)
                    tower_active_outputs += 1
                if t.kind == EntityKind.TOWER and t.card_id == CanonicalCardID.SKELETONS:
                    tower_hijacked_to_skeleton = True

            hog_teams = {t.team for t in active if t.card_id == CanonicalCardID.HOG_RIDER}
            if Team.ALLY in hog_teams and Team.ENEMY in hog_teams:
                hog_dual_team_frames.append(idx)

        assert len(all_track_ids) == 83
        assert len(tower_track_ids) == 41  # 49.4% of all unique track IDs are EntityKind.TOWER!
        assert total_active_outputs == 801
        assert tower_active_outputs == 471
        assert hog_dual_team_frames == [121, 122]
        assert tower_hijacked_to_skeleton is True


class TestAuditEMatchStateConsistency:
    """End-to-end verification of all 10 mandatory MatchState consistency points."""

    def test_e01_timestamp_domains_reset_clear_and_unexpired_pipeline_actions(self, shared_detector: YOLO11sDetector) -> None:
        """Point (1): Verifies PendingActionLedger.clear() works in VisionPipeline.reset(), proves VisionPipeline.update()
        never expires timed-out actions or deducts reserved_elixir, and proves MatchStateManager mixes relative match_time_s
        with wall-clock time.time() epoch inside BeliefTracker."""
        hud = FastHUD()
        pipe = VisionPipeline(detector=shared_detector, hud=hud)

        cmd = ActionCommand("cmd_1", CardSlot.SLOT_0, CanonicalCardID.HOG_RIDER, TilePoint(3.5, 15.0), 4, created_at_s=1.0)
        pipe.pending_ledger.plan_action(cmd)
        pipe.pending_ledger.mark_sent("cmd_1", sent_time_s=1.0)
        assert pipe.pending_ledger.reserved_elixir == 4

        # Feed frame 10 seconds after sent_time_s (far past action_timeout_ms=2500ms!)
        blank = np.zeros((1280, 576, 3), dtype=np.uint8)
        # Paint full magenta elixir bar so HUD reads ~10.0 elixir
        blank[int(1280 * 0.85) :, :] = [180, 0, 180]
        raw = RawFrame(
            data=blank,
            metadata=FrameMetadata(frame_id=1, capture_timestamp_s=11.0, monotonic_ns=time.monotonic_ns(), width=576, height=1280),
        )
        ms = pipe.update(raw)
        # Bug 1A: Action is STILL pending after 10.0s (> 2.5s timeout) because VisionPipeline never calls expire_stale_actions()!
        assert len(ms.pending_actions) == 1
        assert ms.pending_actions[0].status == ActionStatus.SENT
        assert pipe.pending_ledger.reserved_elixir == 4

        # Verify VisionPipeline.reset() calls self.pending_ledger.clear() cleanly without AttributeError
        pipe.reset()
        assert len(pipe.pending_ledger.all_actions) == 0
        assert pipe.pending_ledger.reserved_elixir == 0

        # Bug 1B: MatchStateManager mixes relative match_time_s (10.0s) with default time.time() (~1.79e9) in step()
        mgr = MatchStateManager()
        mgr.update_time_and_phase(match_time_s=10.0, time_remaining_s=170.0)
        enemy_hog = EntityState(1, CanonicalCardID.HOG_RIDER, Team.ENEMY, EntityKind.TROOP, TilePoint(3.5, 20.0), 800, 800)
        st_epoch = mgr.step([enemy_hog])  # Uses default time.time() ~ 1.79e9!
        assert st_epoch.match_time_s == 10.0
        assert st_epoch.belief.last_opponent_play_time_s > 1_700_000_000.0
        # Subsequent call with relative current_time_s=25.0s fails dedup (25.0 - 1.79e9 < 1.2) and suppresses spawn!
        new_cards = mgr.belief_tracker.register_opponent_entities([enemy_hog], current_time_s=25.0)
        assert new_cards == []

    def test_e02_coordinate_double_warp_mismatch_and_multiresolution_drift(self) -> None:
        """Point (2): Proves BoardWarp.tile_to_screen (full screen) vs detector BoardWarp.screen_to_tile (arena_crop)
        causes 4.18..11.31 tiles of error across 576x1280, 720x1280, 1080x1920, and FIXED_TOWER_ROIS breaks on 720p/1080p."""
        warp = BoardWarp()
        errors_bridge = {}
        errors_backline = {}
        for (w, h) in ((576, 1280), (720, 1280), (1080, 1920)):
            boxes = SPLIT_BBOX_222 if (h / w) >= 2.0 else SPLIT_BBOX_178
            ax, ay, aw, ah = boxes["arena"]
            x0, y0 = int(w * ax), int(h * ay)
            cw, ch = int(w * (ax + aw)) - x0, int(h * (ay + ah)) - y0

            px_b, py_b = warp.tile_to_screen(3.5, 15.5, w, h)
            det_b = warp.screen_to_tile(px_b - x0, py_b - y0, screen_w=cw, screen_h=ch)
            errors_bridge[(w, h)] = math.hypot(det_b.x - 3.5, det_b.y - 15.5)

            px_k, py_k = warp.tile_to_screen(9.0, 2.0, w, h)
            det_k = warp.screen_to_tile(px_k - x0, py_k - y0, screen_w=cw, screen_h=ch)
            errors_backline[(w, h)] = math.hypot(det_k.x - 9.0, det_k.y - 2.0)
            assert not det_k.is_valid()  # Negative y (-9.31 on 576x1280, -5.55 on 720x1280)!

        # Every resolution exceeds PendingActionLedger.confirmation_radius_tiles (3.0 tiles)!
        assert errors_bridge[(576, 1280)] == pytest.approx(6.08, abs=0.05)
        assert errors_bridge[(720, 1280)] == pytest.approx(4.18, abs=0.05)
        assert errors_bridge[(1080, 1920)] == pytest.approx(4.22, abs=0.05)
        assert errors_backline[(576, 1280)] == pytest.approx(11.31, abs=0.05)

        # Multi-resolution FIXED_TOWER_ROIS failure on real frame 85 (where ALL 6 towers are visually alive!)
        frame85 = cv2.imread(sorted(glob.glob(str(MATCH_DIR / "*.jpg")))[85])
        hud = FastHUD()
        _, twr_1080, _, _, _ = hud.process(cv2.resize(frame85, (1080, 1920)), elapsed_s=89.46)
        destroyed_1080 = [(t.team, t.slot) for t in twr_1080.towers if t.is_destroyed]
        assert len(destroyed_1080) >= 3  # Alive princess towers falsely marked destroyed at 1080x1920!

    def test_e03_ally_enemy_interchange_team_flip_duplicates_and_own_towers_enemy(
        self, shared_detector: YOLO11sDetector
    ) -> None:
        """Point (3): Proves own towers are classified Team.ENEMY and a 1-frame side_cls_32 flip on allied HogRider
        (frames 120->121) spawns duplicate ALLY + ENEMY tracks and corrupts known_opponent_deck."""
        pipe = VisionPipeline(detector=shared_detector)
        frame_paths = sorted(glob.glob(str(MATCH_DIR / "*.jpg")))

        for idx in (120, 121):
            ts = float(Path(frame_paths[idx]).stem)
            img = cv2.imread(frame_paths[idx])
            h, w = img.shape[:2]
            ms = pipe.update(
                RawFrame(
                    data=img,
                    metadata=FrameMetadata(frame_id=idx, capture_timestamp_s=ts, monotonic_ns=int(ts * 1e9), width=w, height=h),
                )
            )

        # Own backline towers (y < 1.0) in MatchState.entities are classified Team.ENEMY
        own_backline_towers = [e for e in ms.entities if e.kind == EntityKind.TOWER and -5.0 < e.position.y < 1.0]
        assert any(t.team == Team.ENEMY for t in own_backline_towers)

        # Both ALLY and ENEMY HogRider exist simultaneously on frame 121 for the single allied HogRider
        hogs = [e for e in ms.entities if e.card_id == CanonicalCardID.HOG_RIDER]
        assert {h.team for h in hogs} == {Team.ALLY, Team.ENEMY}
        # Opponent deck is falsely polluted with our own HogRider!
        assert CanonicalCardID.HOG_RIDER in ms.belief.known_opponent_deck

    def test_e04_unknown_and_low_conf_uncertainty_erasure_on_existing_track(self) -> None:
        """Point (4): New UNKNOWN tracks stay is_uncertain=True, but matching an existing known track to an UNKNOWN
        or low-confidence (<0.40) detection erases det.is_uncertain=True into EntityState.is_uncertain=False."""
        tracker = ArenaByteTracker()
        # Case A: Pure UNKNOWN track keeps is_uncertain=True
        u_trk = tracker.update([_det(4.0, 8.0, card_id=CanonicalCardID.UNKNOWN, conf=0.90)], timestamp_s=1.0)
        assert u_trk[0].to_entity_state().is_uncertain is True

        # Case B: Known track matched to UNKNOWN detection (e.g. 'bowler' conf=0.60 on frame 125) drops uncertainty!
        tracker.reset()
        tracker.update([_det(2.3, 20.9, card_id=CanonicalCardID.HOG_RIDER, conf=0.85)], timestamp_s=1.0)
        det_unk = _det(2.4, 20.8, card_id=CanonicalCardID.UNKNOWN, conf=0.60, raw_label="bowler", is_uncertain=True)
        assert det_unk.is_uncertain is True
        upd_unk = tracker.update([det_unk], timestamp_s=2.0)
        ent_unk = upd_unk[0].to_entity_state()
        assert ent_unk.card_id == CanonicalCardID.HOG_RIDER
        assert ent_unk.is_uncertain is False  # Uncertainty silently erased!

        # Case C: Known high-conf track matched in Stage 2 to low-conf detection (conf=0.31, is_uncertain=True)
        det_low = _det(2.5, 20.8, card_id=CanonicalCardID.HOG_RIDER, conf=0.31, is_uncertain=True)
        assert det_low.is_uncertain is True
        upd_low = tracker.update([det_low], timestamp_s=3.0)
        assert upd_low[0].to_entity_state().is_uncertain is False  # EMA conf 0.7*0.775 + 0.3*0.31 = 0.635 >= 0.40!

    def test_e05_missing_detections_vs_confirmed_absences_asymmetry(self) -> None:
        """Point (5): 1st missed frame retains entity at frozen coords; 2nd missed frame drops LOST track from
        MatchState.entities identically to a confirmed unit death."""
        tracker = ArenaByteTracker()
        tracker.update([_det(10.0, 15.0, card_id=CanonicalCardID.MUSKETEER, conf=0.90)], timestamp_s=1.0)

        # Frame 2 (1st miss): still in entities list at frozen coordinates
        entities_miss1 = tuple(t.to_entity_state() for t in tracker.update([], timestamp_s=1.1))
        assert len(entities_miss1) == 1
        assert entities_miss1[0].position == TilePoint(10.0, 15.0)

        # Frame 3 (2nd miss): completely absent from entities list despite track still alive in LOST state
        entities_miss2 = tuple(t.to_entity_state() for t in tracker.update([], timestamp_s=1.2))
        assert len(entities_miss2) == 0
        assert len(tracker.tracks) == 1 and tracker.tracks[0].state == TrackState.LOST

    def test_e06_impossible_velocities_on_dt_clamp_and_clipped_predict_jump(self) -> None:
        """Point (6): Proves 3.5 / 0.005 = 700 tiles/s raw spike (420 tiles/s 1-step EMA, >680 tiles/s multi-step)
        and >1,400 tiles/s spike when negative-y track jumps via clipped predict()."""
        tracker = ArenaByteTracker(dist_threshold=3.5)
        tracker.update([_det(5.0, 5.0, conf=0.90)], timestamp_s=1.0)
        # 3.5 tile Stage 1 jump with dt=0 -> clamped dt_s=0.005 -> raw vy = 700.0 tiles/s -> EMA = 420.0 tiles/s
        act1 = tracker.update([_det(5.0, 8.5, conf=0.90)], timestamp_s=1.0)
        assert act1[0].velocity[1] == pytest.approx(420.0, abs=0.1)

        # Clipped negative-y Stage 3 jump: track at (9.0, -8.1) goes LOST, predicts (9.0, 0.0), matches det at (9.0, 3.8)
        tracker.reset()
        tracker.update([_det(9.0, -8.1, card_id=CanonicalCardID.UNKNOWN, conf=0.95)], timestamp_s=1.0)
        tracker.update([], timestamp_s=1.1)
        tracker.update([], timestamp_s=1.2)  # Now LOST at (9.0, -8.1); predict() clips to (9.0, 0.0)
        # Detection at (9.0, 3.8) is 3.8 tiles from clipped (9.0, 0.0) <= 4.2 Stage 3 threshold, but 11.9 tiles from -8.1!
        jumped = tracker.update([_det(9.0, 3.8, card_id=CanonicalCardID.SKELETONS, conf=0.90)], timestamp_s=1.2)
        # Raw vy = (3.8 - (-8.1)) / 0.005 = 2380.0 tiles/s -> EMA = 0.6 * 2380.0 = 1428.0 tiles/s!
        assert jumped[0].velocity[1] == pytest.approx(1428.0, abs=1.0)

    def test_e07_contradictory_matchstate_identities_and_belief_elixir_drain(self) -> None:
        """Point (7): Proves duplicate cards in MatchState.hand (frame 6 = 3 Musketeers), wrong hardcoded elixir_cost=3,
        and BeliefTracker re-registering the SAME living enemy entity every 1.2s, draining opponent_elixir to 0."""
        # 7A & 7B: Duplicate hand cards & wrong elixir_cost on real frame 6 (0006.36.jpg)
        frame6 = cv2.imread(sorted(glob.glob(str(MATCH_DIR / "*.jpg")))[6])
        hud = FastHUD()
        _, _, hand_reading, _, _ = hud.process(frame6, elapsed_s=6.36)
        hand_ids = [c.card_id for c in hand_reading.hand]
        assert hand_ids.count(CanonicalCardID.MUSKETEER) == 3  # 3 Musketeers in a 4-card hand!
        for c in hand_reading.hand:
            if c.card_id != CanonicalCardID.UNKNOWN:
                assert c.elixir_cost == 3  # Hardcoded 3 even for Musketeer (4) and IceSpirits (1)!
                if c.card_id in (CanonicalCardID.MUSKETEER, CanonicalCardID.ICE_SPIRIT):
                    assert c.elixir_cost != CARD_ELIXIR_COSTS[c.card_id]

        # 7C: BeliefTracker re-registers the SAME living enemy Tombstone (entity_id=9) every >1.2s
        bt = BeliefTracker()
        same_tombstone = EntityState(
            entity_id=9,
            card_id=CanonicalCardID.TOMBSTONE,
            team=Team.ENEMY,
            kind=EntityKind.BUILDING,
            position=TilePoint(9.5, 19.5),
            hp=800,
            max_hp=800,
        )
        for step in range(5):
            t_s = 10.0 + step * 1.3  # 1.3s > spawn_dedup_window_s (1.2s)
            bt.register_opponent_entities([same_tombstone], current_time_s=t_s)
            bt.update_time(t_s, MatchPhase.SINGLE_ELIXIR)

        bs = bt.belief_state
        # 1 single stationary Tombstone fills all 4 slots of opponent_cycle_queue and drains elixir near 0!
        assert bs.opponent_cycle_queue == (CanonicalCardID.TOMBSTONE,) * 4
        assert bs.opponent_elixir_mode < 0.50

    def test_e08_hud_uncertainty_discarded_blank_frame_looks_certain_in_match(
        self, shared_detector: YOLO11sDetector
    ) -> None:
        """Point (8): Corrupted pure-black frame yields ElixirReading(is_valid=False, conf=0.20), yet VisionPipeline
        discards all HUD confidence/validity metadata and emits ScreenState.IN_MATCH with ally_elixir=0.0 and 2 alive Kings."""
        pipe = VisionPipeline(detector=shared_detector)
        black = np.zeros((1280, 576, 3), dtype=np.uint8)
        elx, twr, hnd, scr, _ = pipe.hud.process(black, elapsed_s=15.0)
        assert elx.is_valid is False
        assert elx.confidence == pytest.approx(0.20)

        ms = pipe.update(
            RawFrame(data=black, metadata=FrameMetadata(1, 15.0, time.monotonic_ns(), 576, 1280))
        )
        assert ms.screen_state == ScreenState.IN_MATCH
        assert ms.ally_elixir == 0.0
        assert not hasattr(ms, "hud_confidence") and not hasattr(ms, "is_elixir_valid")
        alive_kings = [t for t in ms.towers if t.slot == TowerSlot.KING and not t.is_destroyed and t.hp == 4824]
        assert len(alive_kings) == 2

    def test_e09_stale_frames_accepted_by_pipeline_and_recorded_source_age_interaction(
        self, shared_detector: YOLO11sDetector
    ) -> None:
        """Point (9): VisionPipeline.update() accepts arbitrarily stale RawFrames without checking frame.is_stale(),
        while RecordedMatchSource(max_age_ms=200) drops frames to None when poll interval exceeds 200ms."""
        pipe = VisionPipeline(detector=shared_detector)
        img = np.zeros((1280, 576, 3), dtype=np.uint8)
        # Create a frame that is 60 seconds old on monotonic clock
        stale_ns = time.monotonic_ns() - 60_000_000_000
        stale_frame = RawFrame(
            data=img,
            metadata=FrameMetadata(frame_id=99, capture_timestamp_s=time.time() - 60.0, monotonic_ns=stale_ns, width=576, height=1280),
        )
        assert stale_frame.is_stale(max_age_ms=100.0) is True
        # VisionPipeline processes the 60s-old stale frame without raising or rejecting
        ms = pipe.update(stale_frame)
        assert ms.tick == 1

        # RecordedMatchSource(max_age_ms=200.0) at 2 FPS (interval=500ms > 200ms): stale read discards buffered frame
        src = RecordedMatchSource(frames_dir=MATCH_DIR, target_fps=2.0, loop=True, max_age_ms=200.0)
        src.start()
        try:
            time.sleep(0.08)
            fresh = src.get_latest_frame(timeout_s=0.2)
            assert fresh is not None
            # Wait 0.25s (> 200ms max_age_ms, before next 500ms publish) -> buffer discards as stale!
            time.sleep(0.25)
            expired = src.get_latest_frame(timeout_s=0.01)
            assert expired is None
            assert src.buffer.metrics.stale_reads >= 1
        finally:
            src.stop()

    def test_e10_pending_ledger_false_confirmation_by_preexisting_unknown_and_misprojected_units(self) -> None:
        """Point (10): PendingActionLedger rejects direct Team.ENEMY, but FALSELY confirms on:
        (a) pre-existing allied unit already standing within 3.0 tiles,
        (b) enemy unit with 1-frame side_cls_32 flip to Team.ALLY,
        (c) ActionCommand(card_id=UNKNOWN) matching ANY allied entity/tower-bar within 3.0 tiles."""
        ledger = PendingActionLedger(confirmation_radius_tiles=3.0)

        # Setup pre-existing allied Musketeer at (5.0, 8.0) BEFORE action is planned/sent
        preexisting_ally = EntityState(
            entity_id=1, card_id=CanonicalCardID.MUSKETEER, team=Team.ALLY, kind=EntityKind.TROOP, position=TilePoint(5.0, 8.0), hp=800, max_hp=800
        )
        enemy_musk = EntityState(
            entity_id=2, card_id=CanonicalCardID.MUSKETEER, team=Team.ENEMY, kind=EntityKind.TROOP, position=TilePoint(5.0, 8.0), hp=800, max_hp=800
        )

        cmd = ActionCommand("act_musk", CardSlot.SLOT_1, CanonicalCardID.MUSKETEER, TilePoint(6.0, 9.0), 4, created_at_s=10.0)
        ledger.plan_action(cmd)
        ledger.mark_sent("act_musk", sent_time_s=10.0)

        # Direct ENEMY entity does NOT confirm
        assert ledger.check_confirmations([enemy_musk], current_time_s=10.5) == []
        assert ledger.reserved_elixir == 4

        # Pre-existing ALLY Musketeer (entity_id=1) within 1.41 tiles <= 3.0 FALSELY confirms dropped tap!
        confirmed = ledger.check_confirmations([preexisting_ally], current_time_s=10.5)
        assert len(confirmed) == 1
        assert confirmed[0].status == ActionStatus.CONFIRMED
        assert ledger.reserved_elixir == 0

        # UNKNOWN card_id ActionCommand (from unrecognized hand card) falsely confirms against ANY allied tower-bar!
        cmd_unk = ActionCommand("act_unk", CardSlot.SLOT_2, CanonicalCardID.UNKNOWN, TilePoint(3.1, 1.5), 4, created_at_s=12.0)
        ledger.plan_action(cmd_unk)
        ledger.mark_sent("act_unk", sent_time_s=12.0)
        ally_tower_bar = EntityState(
            entity_id=6, card_id=CanonicalCardID.UNKNOWN, team=Team.ALLY, kind=EntityKind.TOWER, position=TilePoint(3.1, -0.5), hp=800, max_hp=800
        )
        confirmed_unk = ledger.check_confirmations([ally_tower_bar], current_time_s=12.5)
        assert len(confirmed_unk) == 1
        assert confirmed_unk[0].status == ActionStatus.CONFIRMED
