"""Unit and integration tests for YOLO11s-CR arena detection (Phase 3)."""

import glob
from pathlib import Path
import cv2
import numpy as np
import pytest

from aegiscr.contracts.geometry import BoardWarp, TilePoint
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, Team
from aegiscr.vision.detector import DetectedEntity, YOLO11sDetector, _nms_numpy, _xywh_to_xyxy


class TestYOLO11sDetector:
    @pytest.fixture(scope="class")
    @classmethod
    def detector(cls) -> YOLO11sDetector:
        return YOLO11sDetector(prefer_directml=True)

    @pytest.fixture(scope="class")
    @classmethod
    def sample_frame(cls) -> np.ndarray:
        frames = sorted(glob.glob("Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/*.jpg"))
        assert len(frames) > 0, "No recorded match frames found"
        img = cv2.imread(frames[90])
        assert img is not None
        h, w = img.shape[:2]
        return img[int(h * 0.028) : int(h * (0.028 + 0.720)), int(w * 0.020) : int(w * (0.020 + 0.960))]

    def test_detector_initialization_and_provider(self, detector: YOLO11sDetector):
        assert detector.sess is not None
        assert detector.active_provider in ("DmlExecutionProvider", "CPUExecutionProvider")
        assert len(detector.names) > 200

    def test_letterbox_preprocessing(self, sample_frame: np.ndarray):
        blob, scale, px, py = YOLO11sDetector._letterbox(sample_frame, imgsz=640)
        assert blob.shape == (1, 3, 640, 640)
        assert blob.dtype == np.float32
        assert 0.0 <= blob.min() <= blob.max() <= 1.0
        assert scale > 0.0
        assert px >= 0 and py >= 0

    def test_xywh_to_xyxy_conversion(self):
        xywh = np.array([[100.0, 100.0, 40.0, 60.0]], dtype=np.float32)
        xyxy = _xywh_to_xyxy(xywh)
        assert np.allclose(xyxy[0], [80.0, 70.0, 120.0, 130.0])

    def test_nms_suppression(self):
        # Two highly overlapping boxes
        boxes = np.array([
            [10.0, 10.0, 50.0, 50.0],
            [12.0, 11.0, 51.0, 52.0],
            [100.0, 100.0, 150.0, 150.0],
        ], dtype=np.float32)
        scores = np.array([0.90, 0.85, 0.80], dtype=np.float32)
        keep = _nms_numpy(boxes, scores, iou_thres=0.5)
        # Should keep box 0 and box 2, suppress box 1
        assert list(keep) == [0, 2]

    def test_detection_on_real_match_frame(self, detector: YOLO11sDetector, sample_frame: np.ndarray):
        detections = detector.detect(sample_frame)
        assert len(detections) > 0

        # Check detected troops and towers
        kinds = {d.kind for d in detections}
        assert EntityKind.TOWER in kinds or EntityKind.TROOP in kinds

        # Verify all coordinates map to valid arena tiles (or close boundary)
        for d in detections:
            assert isinstance(d.arena_position, TilePoint)
            assert -2.0 <= d.arena_position.x <= 20.0
            assert -5.0 <= d.arena_position.y <= 35.0
            assert d.confidence >= detector.conf
            assert d.team in (Team.ALLY, Team.ENEMY)

    def test_unknown_class_and_uncertainty_handling(self, detector: YOLO11sDetector):
        # Synthetic blank frame
        blank = np.zeros((896, 576, 3), dtype=np.uint8)
        dets = detector.detect(blank)
        assert len(dets) == 0  # Blank arena should have zero detections

    def test_cpu_fallback_mode(self):
        cpu_detector = YOLO11sDetector(prefer_directml=False)
        assert cpu_detector.active_provider == "CPUExecutionProvider"
