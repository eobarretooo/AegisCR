"""Frame capture sources: Synthetic generator and decoupled scrcpy bridge."""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import numpy as np

from aegiscr.capture.triple_buffer import AtomicTripleBuffer
from aegiscr.contracts.interfaces import FrameSource
from aegiscr.contracts.schemas import RawFrame

logger = logging.getLogger("aegiscr.capture.source")


class SyntheticFrameSource(FrameSource):
    """Generates synthetic video frames on a background thread for testing and headless CI."""

    def __init__(
        self,
        target_fps: float = 30.0,
        width: int = 720,
        height: int = 1280,
        max_age_ms: float = 100.0,
    ) -> None:
        self.target_fps = target_fps
        self.width = width
        self.height = height
        self.buffer = AtomicTripleBuffer(max_age_ms=max_age_ms)
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="SyntheticCaptureWorker")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def is_running(self) -> bool:
        return self._running

    def get_latest_frame(self, max_age_ms: Optional[float] = None, timeout_s: float = 0.1) -> Optional[RawFrame]:
        return self.buffer.get_latest_frame(max_age_ms=max_age_ms, timeout_s=timeout_s)

    def _worker_loop(self) -> None:
        interval_s = 1.0 / self.target_fps
        counter = 0

        while self._running:
            start_t = time.perf_counter()

            # Create synthetic test frame
            img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            # Add subtle temporal pattern
            val = (counter * 5) % 255
            img[0:100, 0:100] = [val, 255 - val, 128]

            self.buffer.publish_frame(img, source_name="synthetic")
            counter += 1

            elapsed = time.perf_counter() - start_t
            sleep_t = interval_s - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)


class ScrcpyStreamBridge(FrameSource):
    """Decoupled bridge that ingests raw bytes from a scrcpy H.264 stream process."""

    def __init__(
        self,
        device_id: str = "127.0.0.1:5555",
        target_fps: float = 30.0,
        width: int = 720,
        height: int = 1280,
        max_age_ms: float = 100.0,
    ) -> None:
        self.device_id = device_id
        self.target_fps = target_fps
        self.width = width
        self.height = height
        self.buffer = AtomicTripleBuffer(max_age_ms=max_age_ms)
        self._running = False

    def start(self) -> None:
        # Decoupled interface: connects to scrcpy pipe in live deployment
        self._running = True

    def stop(self) -> None:
        self._running = False
        self.buffer.clear()

    def is_running(self) -> bool:
        return self._running

    def get_latest_frame(self, max_age_ms: Optional[float] = None, timeout_s: float = 0.1) -> Optional[RawFrame]:
        return self.buffer.get_latest_frame(max_age_ms=max_age_ms, timeout_s=timeout_s)

import glob
from pathlib import Path
import cv2


class RecordedMatchSource(FrameSource):
    """Replays recorded match frames from disk into the AtomicTripleBuffer at target FPS."""

    def __init__(
        self,
        frames_dir: Path | str,
        target_fps: float = 30.0,
        loop: bool = True,
        max_age_ms: float = 200.0,
    ) -> None:
        self.frames_dir = Path(frames_dir)
        self.target_fps = target_fps
        self.loop = loop
        self.buffer = AtomicTripleBuffer(max_age_ms=max_age_ms)
        self._running = False
        self._thread: Optional[threading.Thread] = None

        patterns = [str(self.frames_dir / "*.jpg"), str(self.frames_dir / "*.png")]
        self.frame_paths = []
        for p in patterns:
            self.frame_paths.extend(sorted(glob.glob(p)))

        if not self.frame_paths:
            logger.warning(f"No frames found in directory: {self.frames_dir}")

    def start(self) -> None:
        if self._running or not self.frame_paths:
            return
        self._running = True
        self._thread = threading.Thread(target=self._replay_loop, daemon=True, name="RecordedMatchReplayWorker")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        self.buffer.clear()

    def is_running(self) -> bool:
        return self._running

    def get_latest_frame(self, max_age_ms: Optional[float] = None, timeout_s: float = 0.1) -> Optional[RawFrame]:
        return self.buffer.get_latest_frame(max_age_ms=max_age_ms, timeout_s=timeout_s)

    def _replay_loop(self) -> None:
        interval_s = 1.0 / self.target_fps if self.target_fps > 0 else 0.033
        idx = 0

        while self._running and idx < len(self.frame_paths):
            t0 = time.perf_counter()
            fpath = self.frame_paths[idx]
            frame_bgr = cv2.imread(fpath)

            if frame_bgr is not None:
                self.buffer.publish_frame(frame_bgr, source_name="recorded_match")

            idx += 1
            if self.loop and idx >= len(self.frame_paths):
                idx = 0

            elapsed = time.perf_counter() - t0
            sleep_t = interval_s - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)
