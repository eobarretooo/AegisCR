"""Unit and integration tests for end-to-end VisionPipeline and capture bridge (Phase 3)."""

import glob
import time
from pathlib import Path
import cv2
import numpy as np
import pytest

from aegiscr.capture.source import RecordedMatchSource, SyntheticFrameSource
from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import ActionStatus, CanonicalCardID, CardSlot, ScreenState, Team
from aegiscr.contracts.schemas import ActionCommand, FrameMetadata, MatchState, RawFrame
from aegiscr.state.belief_tracker import BeliefTracker
from aegiscr.state.pending_ledger import PendingActionLedger
from aegiscr.vision.detector import YOLO11sDetector
from aegiscr.vision.hud import FastHUD
from aegiscr.vision.pipeline import VisionPipeline
from aegiscr.vision.tracker import ArenaByteTracker


class TestVisionPipeline:
    @pytest.fixture(scope="class")
    @classmethod
    def match_frames_dir(cls) -> Path:
        p = Path("Referencias/RoyaleBot/runs/live_frames/match_20261123_005933")
        assert p.exists()
        return p

    def test_pipeline_on_real_frame_sequence(self, match_frames_dir: Path):
        frames = sorted(glob.glob(str(match_frames_dir / "*.jpg")))
        assert len(frames) >= 10

        pipeline = VisionPipeline(prefer_directml=True)
        assert pipeline.detector.active_provider in ("DmlExecutionProvider", "CPUExecutionProvider")

        states = []
        for i in range(5):
            img = cv2.imread(frames[i])
            h, w = img.shape[:2]
            raw = RawFrame(
                data=img,
                metadata=FrameMetadata(
                    frame_id=i,
                    capture_timestamp_s=time.time(),
                    monotonic_ns=time.monotonic_ns(),
                    width=w,
                    height=h,
                    fps_estimate=30.0,
                    source_name="test_sequence",
                ),
            )
            state = pipeline.update(raw)
            states.append(state)

            assert isinstance(state, MatchState)
            assert state.schema_version == "1.0.0"
            assert state.screen_state == ScreenState.IN_MATCH
            assert 0.0 <= state.ally_elixir <= 10.0
            assert len(state.hand) == 4
            assert len(state.towers) == 6
            assert state.tick == i + 1

    def test_pipeline_opponent_belief_synchronization(self):
        pipeline = VisionPipeline(prefer_directml=True)

        # Frames 89-90 contain an enemy BabyDragon; a track is confirmed on its 2nd consecutive sighting.
        frames = sorted(glob.glob("Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/*.jpg"))
        for idx in (89, 90):
            img = cv2.imread(frames[idx])
            h, w = img.shape[:2]
            ts = float(Path(frames[idx]).stem)
            raw = RawFrame(
                data=img,
                metadata=FrameMetadata(frame_id=idx, capture_timestamp_s=ts, monotonic_ns=time.monotonic_ns(), width=w, height=h),
            )
            state = pipeline.update(raw)

        # BeliefTracker should now have discovered observed enemy card
        assert CanonicalCardID.BABY_DRAGON in state.belief.known_opponent_deck

    def test_pipeline_pending_action_confirmation(self):
        pipeline = VisionPipeline(prefer_directml=True)

        # Dispatch an action to play HogRider near bridge
        cmd = ActionCommand(
            command_id="cmd_hog_01",
            slot=CardSlot.SLOT_0,
            card_id=CanonicalCardID.HOG_RIDER,
            target=TilePoint(x=2.5, y=17.6),
            expected_elixir_cost=4,
            created_at_s=1.0,
        )
        pipeline.pending_ledger.plan_action(cmd)
        pipeline.pending_ledger.mark_sent("cmd_hog_01", sent_time_s=1.1)

        # In frame 120 the allied HogRider has crossed the river: measured tile (2.53, 17.61), audit visual y ~17.8
        # (frames 120-121: the track is confirmed on its 2nd sighting, both inside the deploy latency window).
        frames = sorted(glob.glob("Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/*.jpg"))
        for idx, ts in ((120, 2.4), (121, 2.5)):
            img = cv2.imread(frames[idx])
            h, w = img.shape[:2]
            raw = RawFrame(
                data=img,
                metadata=FrameMetadata(frame_id=idx, capture_timestamp_s=ts, monotonic_ns=time.monotonic_ns(), width=w, height=h),
            )
            state = pipeline.update(raw)

        # Action should be confirmed and removed from pending
        assert len(state.pending_actions) == 0

    def test_recorded_match_source_with_triple_buffer(self, match_frames_dir: Path):
        source = RecordedMatchSource(frames_dir=match_frames_dir, target_fps=60.0, loop=False)
        assert source.is_running() is False

        source.start()
        assert source.is_running() is True

        # Wait briefly for worker thread to publish frame
        time.sleep(0.08)
        frame = source.get_latest_frame(timeout_s=0.2)
        assert frame is not None
        assert frame.metadata.source_name == "recorded_match"
        assert frame.data.shape[0] > 0

        source.stop()
        assert source.is_running() is False

    def test_pipeline_reset(self):
        pipeline = VisionPipeline(prefer_directml=True)
        img = np.zeros((1280, 576, 3), dtype=np.uint8)
        raw = RawFrame(
            data=img,
            metadata=FrameMetadata(frame_id=1, capture_timestamp_s=1.0, monotonic_ns=1000, width=576, height=1280),
        )
        pipeline.update(raw)
        assert pipeline._tick == 1

        pipeline.reset()
        assert pipeline._tick == 0
        assert pipeline._start_time_s == 0.0
