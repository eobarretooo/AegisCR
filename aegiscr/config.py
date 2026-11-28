"""Centralized, typed configuration system for AegisCR."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from aegiscr.exceptions import ComplianceViolationError, ConfigurationError


EnvironmentProfile = Literal["local_rx580", "cloud_cuda", "sim_only"]


@dataclass(slots=True, frozen=True)
class CaptureConfig:
    """Configuration for screen capture and frame ingestion."""
    device_id: str = "127.0.0.1:16384"  # MuMu Player 12 VM 0
    target_width: int = 720
    target_height: int = 1280
    target_fps: float = 30.0
    max_frame_age_ms: float = 100.0
    buffer_capacity: int = 3
    drop_stale_frames: bool = True
    scrcpy_path: str = "scrcpy"

    def validate(self) -> None:
        if self.target_width <= 0 or self.target_height <= 0:
            raise ConfigurationError(f"Invalid capture dimensions: {self.target_width}x{self.target_height}")
        if self.target_fps <= 0 or self.target_fps > 120:
            raise ConfigurationError(f"Invalid target FPS: {self.target_fps}")
        if self.max_frame_age_ms <= 0:
            raise ConfigurationError(f"max_frame_age_ms must be positive: {self.max_frame_age_ms}")


@dataclass(slots=True, frozen=True)
class StateConfig:
    """Configuration for state tracking and belief modeling."""
    history_window_ticks: int = 20
    deploy_latency_window_ms: float = 1200.0  # physical deploy queue delay
    action_timeout_ms: float = 2500.0
    elixir_generation_rate_1x: float = 1.0 / 2.8  # elixir per second in 1x
    elixir_leak_safety_margin: float = 0.5
    deck_card_count: int = 8
    hand_size: int = 4

    def validate(self) -> None:
        if self.deploy_latency_window_ms <= 0:
            raise ConfigurationError("deploy_latency_window_ms must be positive")
        if self.action_timeout_ms <= self.deploy_latency_window_ms:
            raise ConfigurationError("action_timeout_ms must exceed deploy_latency_window_ms")


@dataclass(slots=True, frozen=True)
class SimConfig:
    """Configuration for local simulation and bootstrap environment."""
    engine: Literal["royalesim", "mock"] = "royalesim"
    tick_rate_hz: int = 20
    patch_invisibility_leak: bool = True
    max_match_seconds: int = 300

    def validate(self) -> None:
        if self.tick_rate_hz != 20:
            raise ConfigurationError(f"Clash Royale tick rate must be 20 Hz, got {self.tick_rate_hz}")


@dataclass(slots=True, frozen=True)
class TargetGuard:
    """Enforces compliance rules: forbids memory reading, process hooking, and unauthorized inspection."""
    allow_memory_reading: bool = False
    allow_process_injection: bool = False
    allow_frida_hooking: bool = False

    def enforce(self) -> None:
        if self.allow_memory_reading:
            raise ComplianceViolationError("Memory reading is strictly prohibited by AegisCR compliance rules.")
        if self.allow_process_injection:
            raise ComplianceViolationError("Process injection is strictly prohibited by AegisCR compliance rules.")
        if self.allow_frida_hooking:
            raise ComplianceViolationError("Frida hooking is strictly prohibited by AegisCR compliance rules.")


@dataclass(slots=True, frozen=True)
class AegisConfig:
    """Root configuration object for AegisCR."""
    profile: EnvironmentProfile = "local_rx580"
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    state: StateConfig = field(default_factory=StateConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    guard: TargetGuard = field(default_factory=TargetGuard)
    log_level: str = "INFO"
    json_logs: bool = True

    def __post_init__(self) -> None:
        self.guard.enforce()
        self.capture.validate()
        self.state.validate()
        self.sim.validate()


def load_config(profile: EnvironmentProfile | None = None) -> AegisConfig:
    """Loads configuration with optional profile and environment variable overrides."""
    env_profile = os.getenv("AEGIS_PROFILE", "local_rx580")
    selected_profile = profile or env_profile

    if selected_profile not in ("local_rx580", "cloud_cuda", "sim_only"):
        raise ConfigurationError(f"Unknown profile: {selected_profile}")

    if selected_profile == "local_rx580":
        return AegisConfig(profile="local_rx580")
    elif selected_profile == "cloud_cuda":
        return AegisConfig(profile="cloud_cuda")
    else:
        return AegisConfig(profile="sim_only")
