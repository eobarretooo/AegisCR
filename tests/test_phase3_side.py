"""DEF-P3-MED-02 tier 1: with our deck known, a card outside it is always the opponent's."""

from __future__ import annotations

import glob
from pathlib import Path

import cv2
import pytest

from aegiscr.contracts.primitives import CanonicalCardID, Team
from aegiscr.vision.hud import warp_to_canonical_arena

REPO = Path(__file__).resolve().parents[1]
HOG_26 = tuple(CanonicalCardID[c] for c in ("THE_LOG", "HOG_RIDER", "FIREBALL", "ICE_SPIRIT", "CANNON", "SKELETONS", "MUSKETEER", "ICE_GOLEM"))


def test_non_deck_cards_are_never_ally() -> None:
    from aegiscr.vision.detector import YOLO11sDetector

    frames = sorted(glob.glob(str(REPO / "Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/*.jpg")))[80:126]
    if not frames:
        pytest.skip("no local recorded frames")
    try:
        detector = YOLO11sDetector(prefer_directml=False, own_deck=HOG_26)
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    seen_non_deck = 0
    for f in frames:
        for det in detector.detect(warp_to_canonical_arena(cv2.imread(f))):
            if det.card_id not in HOG_26 and det.card_id != CanonicalCardID.UNKNOWN:
                seen_non_deck += 1
                assert det.team == Team.ENEMY, (f, det.raw_label)
    assert seen_non_deck > 0


def test_unit_hp_bar_is_read() -> None:
    """DEF-P3-HIGH-02: frame 85 of match 005933 shows the enemy Tombstone bar ~30 % full (read by eye at 8x zoom)."""
    from aegiscr.vision.detector import YOLO11sDetector

    frames = sorted(glob.glob(str(REPO / "Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/*.jpg")))
    if not frames:
        pytest.skip("no local recorded frames")
    detector = YOLO11sDetector(prefer_directml=False, own_deck=HOG_26)
    tomb = [d for d in detector.detect(warp_to_canonical_arena(cv2.imread(frames[85]))) if d.card_id == CanonicalCardID.TOMBSTONE]
    assert len(tomb) == 1 and tomb[0].hp_fraction is not None
    assert 0.22 <= tomb[0].hp_fraction <= 0.40
