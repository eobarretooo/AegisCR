"""Capture subsystem: thread-safe triple buffer and frame sources."""

from aegiscr.capture.source import ScrcpyStreamBridge, SyntheticFrameSource
from aegiscr.capture.triple_buffer import AtomicTripleBuffer, BufferMetrics

__all__ = [
    "AtomicTripleBuffer",
    "BufferMetrics",
    "ScrcpyStreamBridge",
    "SyntheticFrameSource",
]
