"""Unit tests for AegisCR Phase 1: Foundation, Config, Logging, Exceptions, and Contracts."""

import json
import logging
import time
import pytest

from aegiscr.config import AegisConfig, CaptureConfig, SimConfig, StateConfig, TargetGuard, load_config
from aegiscr.contracts.geometry import (
    ARENA_HEIGHT_TILES,
    ARENA_WIDTH_TILES,
    BoardWarp,
    TilePoint,
)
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
    BeliefState,
    EntityState,
    FrameMetadata,
    HandCard,
    MatchState,
    PendingAction,
    TowerState,
)
from aegiscr.exceptions import (
    AegisError,
    ComplianceViolationError,
    ConfigurationError,
    ContractViolationError,
)
from aegiscr.logging import JsonFormatter, setup_logger


class TestConfigAndSecurity:
    """Validates configuration validation, defaults, and TargetGuard enforcement."""

    def test_default_config_valid(self):
        cfg = load_config("local_rx580")
        assert cfg.profile == "local_rx580"
        assert cfg.capture.target_width == 720
        assert cfg.capture.target_height == 1280
        assert cfg.capture.target_fps == 30.0
        assert cfg.state.history_window_ticks == 20
        assert cfg.sim.engine == "royalesim"

    def test_target_guard_blocks_unauthorized_features(self):
        with pytest.raises(ComplianceViolationError):
            AegisConfig(guard=TargetGuard(allow_memory_reading=True))

        with pytest.raises(ComplianceViolationError):
            AegisConfig(guard=TargetGuard(allow_process_injection=True))

        with pytest.raises(ComplianceViolationError):
            AegisConfig(guard=TargetGuard(allow_frida_hooking=True))

    def test_invalid_capture_config(self):
        with pytest.raises(ConfigurationError):
            CaptureConfig(target_width=-1).validate()

        with pytest.raises(ConfigurationError):
            CaptureConfig(target_fps=0).validate()

        with pytest.raises(ConfigurationError):
            CaptureConfig(max_frame_age_ms=-5.0).validate()

    def test_invalid_state_config(self):
        with pytest.raises(ConfigurationError):
            StateConfig(action_timeout_ms=100.0, deploy_latency_window_ms=500.0).validate()


class TestStructuredLogging:
    """Validates JsonFormatter and structured logging behavior."""

    def test_json_formatter_output(self):
        formatter = JsonFormatter()
        record = logging.LogRecord(
            name="test_logger",
            level=logging.INFO,
            pathname="test.py",
            lineno=10,
            msg="Frame published successfully",
            args=(),
            exc_info=None,
        )
        record.component = "capture"
        record.frame_id = 42

        formatted = formatter.format(record)
        data = json.loads(formatted)

        assert data["level"] == "INFO"
        assert data["message"] == "Frame published successfully"
        assert data["component"] == "capture"
        assert data["frame_id"] == 42
        assert "monotonic_ns" in data
        assert "timestamp" in data


class TestContractsAndGeometry:
    """Validates geometric calculations, transforms, and schemas."""

    def test_canonical_card_id_parsing(self):
        assert CanonicalCardID.from_str("HogRider") == CanonicalCardID.HOG_RIDER
        assert CanonicalCardID.from_str("hog_rider") == CanonicalCardID.HOG_RIDER
        assert CanonicalCardID.from_str("Cannon") == CanonicalCardID.CANNON
        assert CanonicalCardID.from_str("nonexistent_fake_card") == CanonicalCardID.UNKNOWN

    def test_tile_point_geometry(self):
        pt = TilePoint(x=3.5, y=10.0)
        assert pt.is_valid()
        assert pt.is_ally_side()
        assert pt.to_half_tile() == (7, 20)
        assert pt.to_subtile() == (63000, 180000)

        invalid_pt = TilePoint(x=-1.0, y=35.0)
        assert not invalid_pt.is_valid()

    def test_board_warp_bijections(self):
        warp = BoardWarp()
        w, h = 720, 1280

        # Test corners and center
        test_points = [
            (0.0, 0.0),
            (18.0, 0.0),
            (0.0, 32.0),
            (18.0, 32.0),
            (9.0, 16.0),
            (3.5, 18.5),
        ]

        for tx, ty in test_points:
            px, py = warp.tile_to_screen(tx, ty, w, h)
            recovered = warp.screen_to_tile(px, py, w, h)
            assert abs(recovered.x - tx) < 0.05, f"Warp x error: {recovered.x} vs {tx}"
            assert abs(recovered.y - ty) < 0.05, f"Warp y error: {recovered.y} vs {ty}"

    def test_match_state_schema_defaults(self):
        state = MatchState()
        assert state.schema_version == "1.0.0"
        assert state.screen_state == ScreenState.IN_MATCH
        assert state.phase == MatchPhase.SINGLE_ELIXIR
        assert len(state.towers) == 0
        assert len(state.entities) == 0
        assert len(state.belief.known_opponent_deck) == 8
        assert all(c == CanonicalCardID.UNKNOWN for c in state.belief.known_opponent_deck)
