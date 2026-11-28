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
from aegiscr.contracts.geometry import BoardWarp, TilePoint, canonical_to_tile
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
from aegiscr.vision.hud import SPLIT_BBOX_178, SPLIT_BBOX_222, FastHUD, warp_to_canonical_arena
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

    # Regression suite after the P1 tracker rewrite (DEF-P3-CRIT-06, HIGH-03/04/05): each test keeps its audit name
    # and now asserts the fixed behaviour.
    def test_d01_single_frame_high_conf_bypasses_tentative(self) -> None:
        tracker = ArenaByteTracker()
        assert tracker.update([_det(9.0, 14.0, conf=0.95)], timestamp_s=1.0) == []  # tentative, not emitted
        active = tracker.update([_det(9.1, 14.1, conf=0.95)], timestamp_s=1.1)
        assert len(active) == 1 and active[0].state == TrackState.TRACKED and active[0].track_id == 1

    def test_d02_tentative_track_never_transitions_to_lost_zombie_10_frames(self) -> None:
        tracker = ArenaByteTracker()
        tracker.update([_det(5.0, 12.0, conf=0.45)], timestamp_s=1.0)
        assert tracker.update([], timestamp_s=2.0) == []
        assert tracker.tracks == []  # a missed tentative track is removed at once

    def test_d03_frame_count_removal_invariance_across_fps(self) -> None:
        durations = {}
        for fps in (30.0, 4.0, 2.0, 1.0):
            tracker = ArenaByteTracker(max_lost_time_s=1.2)
            dt = 1.0 / fps
            tracker.update([_det(6.0, 10.0, conf=0.90)], timestamp_s=0.0)
            tracker.update([_det(6.0, 10.0, conf=0.90)], timestamp_s=dt)
            t = dt
            while tracker.tracks:
                t += dt
                tracker.update([], timestamp_s=t)
            durations[fps] = t - dt
        # Removal happens on the first frame more than 1.2 s after the last sighting, whatever the frame rate.
        for fps, d in durations.items():
            assert 1.2 < d <= 1.2 + 1.0 / fps + 1e-9, (fps, d)

    def test_d04_occlusion_1st_miss_stale_unpredicted_2nd_miss_drops_and_reappears(self) -> None:
        tracker = ArenaByteTracker()
        tracker.update([_det(5.0, 10.0, conf=0.90)], timestamp_s=1.0)
        tracker.update([_det(5.0, 11.0, conf=0.90)], timestamp_s=1.5)
        assert tracker.update([], timestamp_s=2.0) == []  # occluded: LOST, not emitted as a frozen ghost
        assert tracker.tracks[0].state == TrackState.LOST
        # Re-acquired 1.0 s after last sighting: prediction uses the elapsed time, same ID, velocity stays physical.
        revived = tracker.update([_det(5.0, 12.2, conf=0.90)], timestamp_s=2.5)
        assert [t.track_id for t in revived] == [1]
        assert abs(revived[0].velocity[1]) <= 6.0

    def test_d05_out_of_bounds_predict_clipping_spawns_duplicate_tracks_every_frame(self) -> None:
        tracker = ArenaByteTracker()
        for k in range(5):
            tracker.update([_det(8.98, -8.12, card_id=CanonicalCardID.UNKNOWN, conf=0.97)], timestamp_s=1.0 + 0.1 * k)
        assert len(tracker.tracks) == 1  # predict() no longer clips, so the off-grid box keeps one identity

    def test_d06_greedy_linear_assignment_suboptimal_vs_hungarian(self) -> None:
        cost = np.array([[0.8, 3.0], [1.2, 5.0]], dtype=np.float32)
        matches, u_tracks, u_dets = _linear_assignment(cost, thresh=3.5)
        assert matches == [(0, 1), (1, 0)] and u_tracks == [] and u_dets == []  # optimal total 4.2

    def test_d07_cross_class_and_cross_kind_identity_hijacking(self) -> None:
        tracker = ArenaByteTracker()
        for t in (1.0, 1.1):
            tracker.update([_det(9.5, 5.0, card_id=CanonicalCardID.TOMBSTONE, kind=EntityKind.BUILDING, conf=0.95)], timestamp_s=t)
        active = tracker.update([_det(9.6, 5.1, card_id=CanonicalCardID.SKELETONS, kind=EntityKind.TROOP, conf=0.95)], timestamp_s=1.2)
        assert all(t.kind == EntityKind.BUILDING or t.card_id != CanonicalCardID.TOMBSTONE for t in tracker.tracks)
        assert active == []  # building track missed, skeleton is a new tentative track; no chimera
        # A confirmed track needs 3 consecutive contrary labels before changing card.
        tracker.reset()
        for t in (1.0, 1.1):
            tracker.update([_det(4.0, 10.0, card_id=CanonicalCardID.MUSKETEER)], timestamp_s=t)
        ids = [tracker.update([_det(4.0, 10.0, card_id=CanonicalCardID.THE_LOG)], timestamp_s=1.2 + 0.1 * k)[0].card_id for k in range(3)]
        assert ids == [CanonicalCardID.MUSKETEER, CanonicalCardID.MUSKETEER, CanonicalCardID.THE_LOG]

    def test_d08_dt_clamping_zero_negative_and_low_fps_velocity_distortion(self) -> None:
        tracker = ArenaByteTracker(dist_threshold=3.5)
        tracker.update([_det(5.0, 10.0, conf=0.90)], timestamp_s=10.0)
        tracker.update([_det(5.0, 10.5, conf=0.90)], timestamp_s=10.5)
        same_ts = tracker.update([_det(5.0, 12.0, conf=0.90)], timestamp_s=10.5)  # dt = 0: no velocity update
        assert abs(same_ts[0].velocity[1]) <= 6.0
        low_fps = tracker.update([_det(5.0, 15.0, conf=0.90)], timestamp_s=11.5)
        assert abs(low_fps[0].velocity[1]) <= 6.0

    def test_d09_uniform_hp_800_and_level_11_hallucination(self) -> None:
        """Still open (DEF-P3-HIGH-02, outside this P1 set): every entity converts to hp=800, max_hp=800, level=11."""
        tracker = ArenaByteTracker()
        dets = [
            _det(2.0, 5.0, card_id=CanonicalCardID.SKELETONS, kind=EntityKind.TROOP),
            _det(9.0, 12.0, card_id=CanonicalCardID.GOLEM, kind=EntityKind.TROOP),
            _det(14.0, 8.0, card_id=CanonicalCardID.THE_LOG, kind=EntityKind.SPELL),
        ]
        tracker.update(dets, timestamp_s=1.0)
        states = [t.to_entity_state() for t in tracker.update(dets, timestamp_s=1.1)]
        assert len(states) == 3
        assert all(st.hp == 800 and st.max_hp == 800 and st.level == 11 for st in states)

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
            dets = shared_detector.detect(warp_to_canonical_arena(img))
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

        # P0 regression (DEF-P3-CRIT-02): towers/bars never reach the tracker (was 41 tower tracks, 471 outputs).
        assert tower_track_ids == set()
        assert tower_active_outputs == 0
        assert tower_hijacked_to_skeleton is False
        # Measured after P0 (2026-11-28): 36 track IDs over 41 frames (was 83); tracker lifecycle is P1 (CRIT-06).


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

        # CRIT-11 regression: MatchStateManager.step() defaults to the match clock, not time.time().
        mgr = MatchStateManager()
        mgr.update_time_and_phase(match_time_s=10.0, time_remaining_s=170.0)
        enemy_hog = EntityState(1, CanonicalCardID.HOG_RIDER, Team.ENEMY, EntityKind.TROOP, TilePoint(3.5, 20.0), 800, 800)
        st = mgr.step([enemy_hog])
        assert st.match_time_s == 10.0
        assert st.belief.last_opponent_play_time_s == 10.0
        # Same clock domain now, so the same living entity 15 s later is charged again: that is CRIT-07 (still open).
        new_cards = mgr.belief_tracker.register_opponent_entities([enemy_hog], current_time_s=25.0)
        assert new_cards == [CanonicalCardID.HOG_RIDER]

    def test_e02_coordinate_double_warp_mismatch_and_multiresolution_drift(self) -> None:
        """Regression (DEF-P3-CRIT-01 fixed): detector and screen mapping share one canonical warp, so a tile
        projected to screen and read back through the canonical arena is exact on 576x1280, 720x1280, 1080x1920."""
        for (w, h) in ((576, 1280), (720, 1280), (1080, 1920)):
            warp = BoardWarp(frame_w=w, frame_h=h)
            for tx, ty in ((3.5, 15.5), (9.0, 2.0)):
                px, py = warp.tile_to_screen(tx, ty)
                cx, cy = warp.screen_to_canonical(px, py)
                det = canonical_to_tile(cx, cy)
                assert det.is_valid()
                assert math.hypot(det.x - tx, det.y - ty) < 1e-6
        # The former 1080x1920 FIXED_TOWER_ROIS check stretched a 576x1280 frame to 9:16, which no real game
        # render produces; per-resolution tower HP moves to the DEF-P3-CRIT-03 suite on real frames.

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

        # P0 regression (DEF-P3-CRIT-02): no tower entities; crown towers keep their ROI-fixed team.
        assert not any(e.kind == EntityKind.TOWER for e in ms.entities)
        assert sorted(t.team for t in ms.towers) == [Team.ALLY] * 3 + [Team.ENEMY] * 3

        # Regression (CRIT-06 team hysteresis): the 1-frame side_cls_32 flip on frame 121 no longer flips the
        # confirmed allied HogRider track, so it does not leak into the opponent deck.
        hogs = [e for e in ms.entities if e.card_id == CanonicalCardID.HOG_RIDER]
        assert {h.team for h in hogs} == {Team.ALLY}
        assert CanonicalCardID.HOG_RIDER not in ms.belief.known_opponent_deck

    def test_e04_unknown_and_low_conf_uncertainty_erasure_on_existing_track(self) -> None:
        """Regression (HIGH-05): detection uncertainty propagates into EntityState on existing tracks."""
        tracker = ArenaByteTracker()
        for t in (1.0, 1.1):
            tracker.update([_det(2.3, 20.9, card_id=CanonicalCardID.HOG_RIDER, conf=0.85)], timestamp_s=t)
        det_unk = _det(2.4, 20.8, card_id=CanonicalCardID.UNKNOWN, conf=0.60, raw_label="bowler", is_uncertain=True)
        ent = tracker.update([det_unk], timestamp_s=2.0)[0].to_entity_state()
        assert ent.card_id == CanonicalCardID.HOG_RIDER and ent.is_uncertain is True
        det_low = _det(2.5, 20.8, card_id=CanonicalCardID.HOG_RIDER, conf=0.31, is_uncertain=True)
        assert tracker.update([det_low], timestamp_s=3.0)[0].to_entity_state().is_uncertain is True

    def test_e05_missing_detections_vs_confirmed_absences_asymmetry(self) -> None:
        """Regression: a missed track is never emitted with frozen coordinates; it stays LOST internally for
        re-identification. Coasting with explicit occlusion metadata is DEF-P3-MED-05 (P2)."""
        tracker = ArenaByteTracker()
        for t in (1.0, 1.05):
            tracker.update([_det(10.0, 15.0, card_id=CanonicalCardID.MUSKETEER, conf=0.90)], timestamp_s=t)
        assert tracker.update([], timestamp_s=1.1) == []
        assert len(tracker.tracks) == 1 and tracker.tracks[0].state == TrackState.LOST

    def test_e06_impossible_velocities_on_dt_clamp_and_clipped_predict_jump(self) -> None:
        """Regression (HIGH-04): zero-dt jumps and off-grid re-acquisition never produce > 6 tiles/s."""
        tracker = ArenaByteTracker(dist_threshold=3.5)
        tracker.update([_det(5.0, 5.0, conf=0.90)], timestamp_s=1.0)
        act = tracker.update([_det(5.0, 8.5, conf=0.90)], timestamp_s=1.0)
        assert all(abs(t.velocity[1]) <= 6.0 for t in act)
        tracker.reset()
        for t in (1.0, 1.05):
            tracker.update([_det(9.0, -8.1, card_id=CanonicalCardID.UNKNOWN, conf=0.95)], timestamp_s=t)
        tracker.update([], timestamp_s=1.1)
        jumped = tracker.update([_det(9.0, 3.8, card_id=CanonicalCardID.SKELETONS, conf=0.90)], timestamp_s=1.2)
        assert all(math.hypot(*t.velocity) <= 6.0 for t in tracker.tracks)
        assert jumped == []  # 11.9 tiles from the unclipped prediction: a new tentative track, not a jump

    def test_e07_contradictory_matchstate_identities_and_belief_elixir_drain(self) -> None:
        """Point (7): Proves duplicate cards in MatchState.hand (frame 6 = 3 Musketeers), wrong hardcoded elixir_cost=3,
        and BeliefTracker re-registering the SAME living enemy entity every 1.2s, draining opponent_elixir to 0."""
        # 7A & 7B: Duplicate hand cards & wrong elixir_cost on real frame 6 (0006.36.jpg)
        frame6 = cv2.imread(sorted(glob.glob(str(MATCH_DIR / "*.jpg")))[6])
        hud = FastHUD()
        _, _, hand_reading, _, _ = hud.process(frame6, elapsed_s=6.36)
        # CRIT-04 regression: frame 6 shows Musketeer, Ice Golem (a Fireball is being dragged over it), Ice Spirit, empty.
        hand_ids = [c.card_id for c in hand_reading.hand]
        assert hand_ids == [CanonicalCardID.MUSKETEER, CanonicalCardID.ICE_GOLEM, CanonicalCardID.ICE_SPIRIT, CanonicalCardID.EMPTY]
        for c in hand_reading.hand:
            if c.card_id != CanonicalCardID.EMPTY:
                assert c.elixir_cost == CARD_ELIXIR_COSTS[c.card_id]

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
        # CRIT-03 regression: a black frame no longer shows two "alive" kings (no bar, no crown) nor IN_MATCH.
        assert ms.screen_state != ScreenState.IN_MATCH
        alive_kings = [t for t in ms.towers if t.slot == TowerSlot.KING and not t.is_destroyed]
        assert alive_kings == []
        # CRIT-05 regression: the black frame is UNKNOWN with hud_valid=False (no prior valid elixir -> 0.0 held).
        assert ms.screen_state == ScreenState.UNKNOWN
        assert ms.hud_valid is False and ms.ally_elixir == 0.0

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
