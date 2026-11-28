"""DEF-P3-CRIT-11: match clock digits and x2 phase vs the clock read by eye (tests/clock_gt.py)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from aegiscr.contracts.primitives import MatchPhase
from aegiscr.vision.hud import CLOCK_TEMPLATES_PATH, TimerPhaseReader

from clock_gt import CLOCK_GT

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def frames():
    found = {p: s for p, s in CLOCK_GT.items() if (REPO / p).exists()}
    if not found:
        pytest.skip("no local GT frames")
    return found


def test_clock_reads_exact_seconds(frames) -> None:
    if not CLOCK_TEMPLATES_PATH.exists():
        pytest.skip("clock templates not built (scripts/build_clock_digit_templates.py)")
    reader = TimerPhaseReader()
    reads = {p: reader.read_clock(cv2.imread(str(REPO / p))) for p in frames}
    read = {p: r[0] for p, r in reads.items() if r is not None}
    errors = [abs(read[p] - frames[p]) for p in read]
    print(f"clock read {len(read)}/{len(frames)}, MAE {np.mean(errors):.2f}s")
    assert len(read) >= 0.95 * len(frames)
    assert max(errors) == 0  # an illegible clock must read None, never a wrong time


def test_x2_badge_matches_last_minute(frames) -> None:
    for p, seconds in frames.items():
        phase = TimerPhaseReader().read(cv2.imread(str(REPO / p)), elapsed_s=0.0).phase
        assert (phase == MatchPhase.DOUBLE_ELIXIR) == (seconds <= 60), (p, seconds, phase)


def test_unreadable_clock_falls_back_with_low_confidence() -> None:
    timer = TimerPhaseReader().read(np.zeros((1280, 576, 3), np.uint8), elapsed_s=30.0)
    assert timer.confidence <= 0.3 and timer.time_remaining_s == 150.0 and timer.phase == MatchPhase.SINGLE_ELIXIR
