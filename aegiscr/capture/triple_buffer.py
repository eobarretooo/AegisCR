"""Thread-safe, zero-race AtomicTripleBuffer for high-FPS frame ingestion."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from aegiscr.contracts.schemas import FrameMetadata, RawFrame


@dataclass(slots=True)
class BufferMetrics:
    """Live performance metrics for AtomicTripleBuffer."""
    published_frames: int = 0
    consumed_frames: int = 0
    dropped_frames: int = 0
    stale_reads: int = 0
    current_fps: float = 0.0
    average_latency_ms: float = 0.0


class AtomicTripleBuffer:
    """Thread-safe triple-buffering mechanism ensuring clean producer/consumer decoupling.

    Guarantees:
    1. Producer (capture thread) never blocks on Consumer (vision inference).
    2. Consumer always receives the freshest available frame without tear or race.
    3. Frames older than max_age_ms are detected and discarded.
    4. Concurrency is strictly protected via mutex locks and condition signaling.
    """

    def __init__(self, max_age_ms: float = 100.0) -> None:
        self._max_age_ms = max_age_ms
        self._lock = threading.Lock()
        self._frame_available = threading.Condition(self._lock)

        # 3 internal slots
        # 0: Producer write slot
        # 1: Most recently completed ready slot
        # 2: Consumer read slot
        self._slots: list[Optional[RawFrame]] = [None, None, None]
        self._ready_slot_idx: int = 1
        self._write_slot_idx: int = 0
        self._read_slot_idx: int = 2

        self._has_new_ready: bool = False
        self._frame_counter: int = 0
        self._metrics = BufferMetrics()

        # Rolling window for FPS estimation (last 30 timestamps)
        self._fps_window: list[float] = []
        self._latency_sum_ms: float = 0.0

    @property
    def metrics(self) -> BufferMetrics:
        """Returns snapshot of current buffer throughput and drop metrics."""
        with self._lock:
            return BufferMetrics(
                published_frames=self._metrics.published_frames,
                consumed_frames=self._metrics.consumed_frames,
                dropped_frames=self._metrics.dropped_frames,
                stale_reads=self._metrics.stale_reads,
                current_fps=self._metrics.current_fps,
                average_latency_ms=self._metrics.average_latency_ms,
            )

    def publish_frame(self, image: np.ndarray, source_name: str = "capture", capture_timestamp_s: Optional[float] = None) -> int:
        """Atomically publishes a newly captured frame from the producer thread.

        capture_timestamp_s is the source clock (e.g. a recorded match timestamp); monotonic_ns always stays the
        transport clock used for freshness.
        """
        now_s = time.time()
        now_ns = time.monotonic_ns()

        with self._lock:
            self._frame_counter += 1
            frame_id = self._frame_counter

            # Update rolling FPS
            self._fps_window.append(now_s)
            if len(self._fps_window) > 30:
                self._fps_window.pop(0)

            fps = 0.0
            if len(self._fps_window) > 1:
                dt = self._fps_window[-1] - self._fps_window[0]
                if dt > 0:
                    fps = (len(self._fps_window) - 1) / dt

            h, w = image.shape[:2]
            metadata = FrameMetadata(
                frame_id=frame_id,
                capture_timestamp_s=capture_timestamp_s if capture_timestamp_s is not None else now_s,
                monotonic_ns=now_ns,
                width=w,
                height=h,
                fps_estimate=fps,
                source_name=source_name,
            )

            # Check if previous ready frame was unconsumed
            if self._has_new_ready:
                self._metrics.dropped_frames += 1

            # Write to current write slot and swap with ready slot
            self._slots[self._write_slot_idx] = RawFrame(data=image, metadata=metadata)
            self._write_slot_idx, self._ready_slot_idx = self._ready_slot_idx, self._write_slot_idx

            self._has_new_ready = True
            self._metrics.published_frames += 1
            self._metrics.current_fps = fps

            self._frame_available.notify_all()
            return frame_id

    def get_latest_frame(self, max_age_ms: Optional[float] = None, timeout_s: float = 0.1) -> Optional[RawFrame]:
        """Atomically retrieves the freshest frame for consumer inference.

        Each published frame is returned at most once: with no new frame the call blocks up to timeout_s and then
        returns None (no re-read of the previous frame, no busy spin). Frames older than max_age_ms return None.
        """
        allowed_age = max_age_ms if max_age_ms is not None else self._max_age_ms

        with self._lock:
            if not self._has_new_ready:
                self._frame_available.wait(timeout=timeout_s)
            if not self._has_new_ready:
                return None
            self._ready_slot_idx, self._read_slot_idx = self._read_slot_idx, self._ready_slot_idx
            self._has_new_ready = False

            frame = self._slots[self._read_slot_idx]
            if frame is None:
                return None

            age_ms = frame.age_ms
            if age_ms > allowed_age:
                self._metrics.stale_reads += 1
                return None  # Discard obsolete frame

            self._metrics.consumed_frames += 1
            self._latency_sum_ms += age_ms
            self._metrics.average_latency_ms = self._latency_sum_ms / self._metrics.consumed_frames
            return frame

    def clear(self) -> None:
        """Resets all buffer slots and metrics."""
        with self._lock:
            self._slots = [None, None, None]
            self._has_new_ready = False
            self._frame_counter = 0
            self._metrics = BufferMetrics()
            self._fps_window.clear()
            self._latency_sum_ms = 0.0
