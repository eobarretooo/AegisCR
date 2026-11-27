"""Vision subsystem for AegisCR: detection, tracking, HUD extraction, and pipeline orchestration."""

from aegiscr.vision.detector import YOLO11sDetector, DetectedEntity
from aegiscr.vision.hud import FastHUD, ElixirReading, TowerReading, HandReading, TimerReading
from aegiscr.vision.tracker import ArenaByteTracker, TrackedEntity
from aegiscr.vision.pipeline import VisionPipeline

__all__ = [
    "YOLO11sDetector",
    "DetectedEntity",
    "FastHUD",
    "ElixirReading",
    "TowerReading",
    "HandReading",
    "TimerReading",
    "ArenaByteTracker",
    "TrackedEntity",
    "VisionPipeline",
]
