# tests/test_vision_inspector.py
"""Unit and integration tests for VisionDiagnosticInspector (aegiscr.vision.inspector)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pytest

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import (
    CanonicalCardID,
    CardSlot,
    EntityKind,
    MatchPhase,
    ScreenState,
    Team,
    TowerSlot,
)
from aegiscr.contracts.schemas import (
    BeliefState,
    EntityState,
    FrameMetadata,
    HandCard,
    MatchState,
    RawFrame,
    TowerState,
)
from aegiscr.vision.detector import DetectedEntity
from aegiscr.vision.inspector import (
    DiagnosticTelemetry,
    VisionDiagnosticInspector,
    count_duplicate_hand_cards,
    main as inspector_cli_main,
)
from aegiscr.vision.pipeline import VisionPipeline
from aegiscr.vision.tracker import TrackedEntity, TrackState

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_MATCH_DIR = REPO_ROOT / "Referencias" / "RoyaleBot" / "runs" / "live_frames" / "match_20261123_005933"


@dataclass
class _MockMetadataWithFlags:
    """Simulates FrameMetadata with optional is_duplicate and is_delayed flags."""

    frame_id: int
    capture_timestamp_s: float
    monotonic_ns: int
    width: int
    height: int
    fps_estimate: float = 29.5
    source_name: str = "mock_live"
    is_duplicate: bool = False
    is_delayed: bool = False

    @property
    def age_ms(self) -> float:
        return (time.monotonic_ns() - self.monotonic_ns) / 1_000_000.0


class _StubBufferMetrics:
    def __init__(self, dropped_frames: int = 3, current_fps: float = 28.0) -> None:
        self.dropped_frames = dropped_frames
        self.current_fps = current_fps


class _StubBuffer:
    def __init__(self, dropped_frames: int = 3) -> None:
        self.metrics = _StubBufferMetrics(dropped_frames=dropped_frames)


class _StubEmptyLiveSource:
    """Simulates an offline emulator stream returning None without blocking forever."""

    def __init__(self) -> None:
        self.buffer = _StubBuffer(dropped_frames=0)
        self.connection_state = "DISCONNECTED_TEST"
        self.started = False
        self.stopped = False

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def is_running(self) -> bool:
        return self.started and not self.stopped

    def get_latest_frame(self, max_age_ms: Optional[float] = None, timeout_s: float = 0.1) -> Optional[RawFrame]:
        return None


@pytest.fixture(scope="module")
def shared_pipeline() -> VisionPipeline:
    return VisionPipeline(prefer_directml=True)


def test_render_comparison_frame_preserves_raw_pixels_and_immutability(shared_pipeline: VisionPipeline) -> None:
    """Verifies 3-pane rendering preserves raw pixels verbatim and mutates zero inputs."""
    inspector = VisionDiagnosticInspector(pipeline=shared_pipeline, target_display_height=1280)

    rng = np.random.default_rng(42)
    raw_img = rng.integers(20, 220, size=(1280, 576, 3), dtype=np.uint8)
    raw_backup = raw_img.copy()

    frame = RawFrame(
        data=raw_img,
        metadata=FrameMetadata(
            frame_id=7,
            capture_timestamp_s=12.5,
            monotonic_ns=time.monotonic_ns(),
            width=576,
            height=1280,
            fps_estimate=30.0,
            source_name="unit_test",
        ),
    )

    dets = [
        DetectedEntity(
            bbox_pixel=(210.0, 780.0, 340.0, 890.0),
            arena_position=TilePoint(x=8.98, y=-4.06),  # Intentional off-board negative y
            card_id=CanonicalCardID.UNKNOWN,
            raw_label="king-tower",
            team=Team.ENEMY,
            kind=EntityKind.TOWER,
            confidence=0.97,
            is_uncertain=True,
        ),
        DetectedEntity(
            bbox_pixel=(95.0, 410.0, 155.0, 470.0),
            arena_position=TilePoint(x=3.50, y=14.04),
            card_id=CanonicalCardID.HOG_RIDER,
            raw_label="hog-rider",
            team=Team.ALLY,
            kind=EntityKind.TROOP,
            confidence=0.84,
            is_uncertain=False,
        ),
    ]

    tracks = [
        TrackedEntity(
            track_id=1,
            card_id=CanonicalCardID.UNKNOWN,
            team=Team.ENEMY,
            kind=EntityKind.TOWER,
            position=TilePoint(x=8.98, y=-4.06),
            velocity=(0.0, 0.0),
            confidence=0.97,
            state=TrackState.TRACKED,
            is_uncertain=True,
            trajectory=[(8.98, -4.06, 11.5), (8.98, -4.06, 12.5)],
        ),
        TrackedEntity(
            track_id=12,
            card_id=CanonicalCardID.HOG_RIDER,
            team=Team.ALLY,
            kind=EntityKind.TROOP,
            position=TilePoint(x=3.50, y=14.04),
            velocity=(0.0, 2.5),
            confidence=0.84,
            state=TrackState.TRACKED,
            is_uncertain=False,
            trajectory=[(3.50, 11.5, 11.5), (3.50, 14.04, 12.5)],
        ),
        TrackedEntity(
            track_id=25,
            card_id=CanonicalCardID.SKELETONS,
            team=Team.ALLY,
            kind=EntityKind.TROOP,
            position=TilePoint(x=5.0, y=10.0),
            velocity=(0.0, 0.0),
            confidence=0.44,
            state=TrackState.TENTATIVE,
            is_uncertain=True,
            time_since_update=3,  # Zombie ghost track
            trajectory=[(5.0, 10.0, 9.5)],
        ),
    ]

    state = MatchState(
        match_time_s=12.5,
        time_remaining_s=167.5,
        phase=MatchPhase.SINGLE_ELIXIR,
        screen_state=ScreenState.IN_MATCH,
        ally_elixir=6.02,
        hand=(
            HandCard(slot=CardSlot.SLOT_0, card_id=CanonicalCardID.MUSKETEER, elixir_cost=3, is_available=True),
            HandCard(slot=CardSlot.SLOT_1, card_id=CanonicalCardID.MUSKETEER, elixir_cost=3, is_available=True),
            HandCard(slot=CardSlot.SLOT_2, card_id=CanonicalCardID.ICE_SPIRIT, elixir_cost=3, is_available=False),
            HandCard(slot=CardSlot.SLOT_3, card_id=CanonicalCardID.UNKNOWN, elixir_cost=4, is_available=False),
        ),
        upcoming_card=HandCard(slot=CardSlot.NEXT_SLOT, card_id=CanonicalCardID.CANNON, elixir_cost=3, is_available=False),
        towers=(
            TowerState(slot=TowerSlot.KING, team=Team.ALLY, hp=4824, max_hp=4824),
            TowerState(slot=TowerSlot.LEFT_PRINCESS, team=Team.ALLY, hp=305, max_hp=3052),
            TowerState(slot=TowerSlot.RIGHT_PRINCESS, team=Team.ALLY, hp=0, max_hp=3052, is_active=False, is_destroyed=True),
            TowerState(slot=TowerSlot.KING, team=Team.ENEMY, hp=4824, max_hp=4824),
            TowerState(slot=TowerSlot.LEFT_PRINCESS, team=Team.ENEMY, hp=3052, max_hp=3052),
            TowerState(slot=TowerSlot.RIGHT_PRINCESS, team=Team.ENEMY, hp=2256, max_hp=3052),
        ),
        entities=tuple(t.to_entity_state() for t in tracks),
        belief=BeliefState(
            known_opponent_deck=(CanonicalCardID.TOMBSTONE,) + (CanonicalCardID.UNKNOWN,) * 7,
            opponent_elixir_min=0.0,
            opponent_elixir_mode=0.35,
            opponent_elixir_max=2.0,
        ),
        tick=7,
    )

    rendered = inspector.render_comparison_frame(frame, dets, tracks, state)

    # Input RawFrame buffer and trajectory lists must remain completely untouched
    assert np.array_equal(frame.data, raw_backup)
    assert len(tracks[0].trajectory) == 2
    assert state.ally_elixir == 6.02
    assert count_duplicate_hand_cards(state) == 1

    # Canvas dimensions: header_h=46, gap=10, disp_h=1280 -> height = 1346; width = 4*10 + 2*576 + 640 = 1832
    assert rendered.dtype == np.uint8
    assert rendered.shape == (1346, 1832, 3)

    # Interior of Left Pane (excluding 1px border) must equal the exact unedited raw frame
    left_interior = rendered[57 : 56 + 1279, 11 : 10 + 575]
    assert np.array_equal(left_interior, raw_backup[1:-1, 1:-1])

    # Center Pane must differ from raw frame because bounding boxes and HUD annotations were drawn
    center_interior = rendered[57 : 56 + 1279, 597 : 596 + 575]
    assert not np.array_equal(center_interior, raw_backup[1:-1, 1:-1])


def test_telemetry_mean_p95_duplicate_delayed_and_drop_counters(shared_pipeline: VisionPipeline) -> None:
    """Verifies mean/P95 latency math, duplicate/delayed metadata detection, and dropped frame telemetry."""
    inspector = VisionDiagnosticInspector(pipeline=shared_pipeline)
    inspector.reset_telemetry()

    samples = [10.0, 20.0, 30.0, 40.0, 100.0]
    mean_ms, p95_ms = inspector.compute_latency_stats(samples)
    assert mean_ms == pytest.approx(40.0)
    assert p95_ms == pytest.approx(float(np.percentile(samples, 95)))

    dummy_img = np.zeros((1280, 576, 3), dtype=np.uint8)
    stub_src = type("StubSrc", (), {"buffer": _StubBuffer(dropped_frames=5), "connection_state": "CONNECTED_TEST"})()

    state = MatchState(
        entities=(
            EntityState(
                entity_id=1,
                card_id=CanonicalCardID.UNKNOWN,
                team=Team.ENEMY,
                kind=EntityKind.TOWER,
                position=TilePoint(x=9.0, y=-4.1),
                hp=800,
                max_hp=800,
                is_uncertain=True,
            ),
            EntityState(
                entity_id=2,
                card_id=CanonicalCardID.HOG_RIDER,
                team=Team.ALLY,
                kind=EntityKind.TROOP,
                position=TilePoint(x=3.5, y=14.0),
                hp=800,
                max_hp=800,
                is_uncertain=False,
            ),
        )
    )

    f1 = RawFrame(
        data=dummy_img,
        metadata=_MockMetadataWithFlags(  # type: ignore[arg-type]
            frame_id=1,
            capture_timestamp_s=1.0,
            monotonic_ns=time.monotonic_ns(),
            width=576,
            height=1280,
            is_duplicate=False,
            is_delayed=False,
        ),
    )
    f2 = RawFrame(
        data=dummy_img,
        metadata=_MockMetadataWithFlags(  # type: ignore[arg-type]
            frame_id=2,
            capture_timestamp_s=1.033,
            monotonic_ns=time.monotonic_ns() - 250_000_000,
            width=576,
            height=1280,
            is_duplicate=True,
            is_delayed=True,
        ),
    )

    t1 = inspector.build_telemetry(f1, state, latency_ms=42.0, source=stub_src)  # type: ignore[arg-type]
    assert isinstance(t1, DiagnosticTelemetry)
    assert t1.duplicate_frames == 0
    assert t1.delayed_frames == 0
    assert t1.dropped_frames == 5
    assert t1.total_entities == 2
    assert t1.troop_entities == 1
    assert t1.leaked_tower_entities == 1
    assert t1.oob_entities == 1

    t2 = inspector.build_telemetry(f2, state, latency_ms=58.0, source=stub_src)  # type: ignore[arg-type]
    assert t2.duplicate_frames == 1
    assert t2.delayed_frames == 1
    assert t2.is_duplicate_frame is True
    assert t2.is_delayed_frame is True
    assert t2.mean_latency_ms == pytest.approx(50.0)
    assert t2.connection_state == "CONNECTED_TEST"


def test_real_recorded_frame_inspection_parity_and_cli_output(tmp_path: Path) -> None:
    """Verifies real-frame inspection matches VisionPipeline.update() 1:1 and exposes audited anomalies."""
    assert SAMPLE_MATCH_DIR.exists(), f"Expected recorded match frames at {SAMPLE_MATCH_DIR}"
    frame_file = SAMPLE_MATCH_DIR / "0126.74.jpg"
    assert frame_file.exists()

    img = cv2.imread(str(frame_file), cv2.IMREAD_COLOR)
    assert img is not None

    meta = FrameMetadata(
        frame_id=121,
        capture_timestamp_s=126.74,
        monotonic_ns=time.monotonic_ns(),
        width=img.shape[1],
        height=img.shape[0],
        fps_estimate=0.94,
        source_name="test_real_frame",
    )

    pipe_ref = VisionPipeline(prefer_directml=True)
    pipe_ins = VisionPipeline(prefer_directml=True)
    inspector = VisionDiagnosticInspector(pipeline=pipe_ins)

    ref_state = pipe_ref.update(RawFrame(data=img.copy(), metadata=meta))
    rec = inspector.inspect_frame(RawFrame(data=img.copy(), metadata=meta), frame_name=frame_file.name, render=True)

    # Exact parity with standalone VisionPipeline.update() (zero state mutation or distortion)
    assert rec.ally_elixir == ref_state.ally_elixir
    assert rec.screen_state == ref_state.screen_state.name
    assert rec.entities_count == len(ref_state.entities)
    assert [e["card_id"] for e in rec.entities] == [e.card_id.value for e in ref_state.entities]
    assert rec.rendered_bgr is not None and rec.rendered_bgr.shape[2] == 3

    # P0 regression (DEF-P3-CRIT-01/02): no tower leaks, no off-grid entities, no ally-tower inversions
    assert rec.leaked_towers_count == 0
    assert rec.oob_entities_count == 0
    assert rec.ally_towers_inverted_to_enemy == 0

    # Running without --out-dir writes nothing; running with --out-dir saves PNG + JSON summary
    out_dir = tmp_path / "diag_out"
    rc = inspector_cli_main(["--recorded-dir", str(frame_file), "--max-frames", "1", "--out-dir", str(out_dir)])
    assert rc == 0
    summary_path = out_dir / "diagnostic_summary.json"
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["frames_inspected"] == 1
    assert len(summary["saved_renders"]) == 1
    assert Path(summary["saved_renders"][0]).exists()


def test_live_source_runner_handles_offline_stream_cleanly(shared_pipeline: VisionPipeline) -> None:
    """Verifies run_live_source never calls pipeline.update(None) and stops cleanly on empty stream."""
    inspector = VisionDiagnosticInspector(pipeline=shared_pipeline)
    stub_source = _StubEmptyLiveSource()

    summary = inspector.run_live_source(
        source=stub_source,  # type: ignore[arg-type]
        max_frames=3,
        poll_timeout_s=0.01,
        max_empty_polls=3,
    )
    assert summary["frames_inspected"] == 0
    assert summary["empty_polls"] == 3
    assert "NO_FRAMES_RECEIVED" in summary["connection_state"]
