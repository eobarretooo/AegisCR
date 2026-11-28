"""Unit and concurrency stress tests for AtomicTripleBuffer and frame capture sources."""

import threading
import time
import numpy as np
import pytest

from aegiscr.capture.source import SyntheticFrameSource
from aegiscr.capture.triple_buffer import AtomicTripleBuffer


class TestAtomicTripleBuffer:
    """Verifies thread-safety, race prevention, frame discarding, and metrics tracking."""

    def test_single_thread_publish_and_consume(self):
        buf = AtomicTripleBuffer(max_age_ms=100.0)
        img = np.zeros((100, 100, 3), dtype=np.uint8)
        img[0, 0] = [10, 20, 30]

        frame_id = buf.publish_frame(img, source_name="test")
        assert frame_id == 1

        frame = buf.get_latest_frame(timeout_s=0.1)
        assert frame is not None
        assert frame.metadata.frame_id == 1
        assert frame.data[0, 0].tolist() == [10, 20, 30]
        assert frame.age_ms < 100.0

        metrics = buf.metrics
        assert metrics.published_frames == 1
        assert metrics.consumed_frames == 1
        assert metrics.dropped_frames == 0

    def test_stale_frame_discard(self):
        # Buffer with tight 20ms age threshold
        buf = AtomicTripleBuffer(max_age_ms=20.0)
        img = np.ones((50, 50, 3), dtype=np.uint8)

        buf.publish_frame(img)
        # Sleep to exceed allowed age
        time.sleep(0.040)

        # Consumer should discard stale frame
        frame = buf.get_latest_frame(timeout_s=0.01)
        assert frame is None
        assert buf.metrics.stale_reads == 1

    @pytest.mark.concurrency
    def test_multithreaded_producer_consumer_stress(self):
        """Stress test with high-frequency producer and consumer to prove zero race condition."""
        buf = AtomicTripleBuffer(max_age_ms=150.0)
        duration_s = 0.5
        stop_event = threading.Event()

        produced_hashes = []
        consumed_hashes = []
        errors = []

        def producer():
            counter = 0
            while not stop_event.is_set():
                # Write unique pattern to detect tearing
                img = np.full((128, 128, 3), counter % 255, dtype=np.uint8)
                buf.publish_frame(img)
                counter += 1
                time.sleep(0.002)  # ~500 FPS attempt

        def consumer():
            while not stop_event.is_set():
                frame = buf.get_latest_frame(timeout_s=0.01)
                if frame is not None:
                    # Check for data tearing: every pixel must match its first pixel
                    val = frame.data[0, 0, 0]
                    if not np.all(frame.data == val):
                        errors.append("Frame data was torn or partially overwritten!")
                time.sleep(0.005)

        t_prod = threading.Thread(target=producer, name="StressProducer")
        t_cons = threading.Thread(target=consumer, name="StressConsumer")

        t_prod.start()
        t_cons.start()

        time.sleep(duration_s)
        stop_event.set()

        t_prod.join(timeout=1.0)
        t_cons.join(timeout=1.0)

        assert len(errors) == 0, f"Concurrency race errors detected: {errors}"
        metrics = buf.metrics
        assert metrics.published_frames > 20, f"Expected >20 published frames, got {metrics.published_frames}"
        assert metrics.consumed_frames > 10, f"Expected >10 consumed frames, got {metrics.consumed_frames}"
        assert metrics.current_fps > 0.0


class TestSyntheticFrameSource:
    """Validates the synthetic frame generator source."""

    def test_synthetic_source_lifecycle(self):
        source = SyntheticFrameSource(target_fps=60.0, width=320, height=480, max_age_ms=100.0)
        assert not source.is_running()

        source.start()
        assert source.is_running()

        time.sleep(0.05)  # Wait for a couple frames to generate
        frame = source.get_latest_frame(timeout_s=0.1)
        assert frame is not None
        assert frame.data.shape == (480, 320, 3)
        assert frame.metadata.source_name == "synthetic"

        source.stop()
        assert not source.is_running()


def test_fast_consumer_never_rereads_a_frame() -> None:
    """DEF-P3-CRIT-10: a 100 Hz consumer against a 30 Hz producer with a 350 ms stall sees strictly new frame ids."""
    import threading
    import time

    import numpy as np

    from aegiscr.capture.triple_buffer import AtomicTripleBuffer

    buf = AtomicTripleBuffer(max_age_ms=1000.0)
    stop = threading.Event()

    def producer() -> None:
        for k in range(30):
            buf.publish_frame(np.zeros((8, 8, 3), np.uint8))
            time.sleep(0.35 if k == 10 else 0.033)
        stop.set()

    t = threading.Thread(target=producer)
    t.start()
    ids = []
    while not stop.is_set():
        fr = buf.get_latest_frame(timeout_s=0.01)
        if fr is not None:
            ids.append(fr.metadata.frame_id)
    t.join()
    assert ids and all(b > a for a, b in zip(ids, ids[1:]))
