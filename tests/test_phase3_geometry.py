"""P0 geometry regression: canonical arena warp and tile projection across real resolutions (DEF-P3-CRIT-01)."""

from __future__ import annotations

import glob
import math
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pytest

from aegiscr.contracts.geometry import (
    ARENA_CANONICAL_WH,
    BoardWarp,
    TilePoint,
    canonical_to_tile,
    tile_to_canonical,
)
from aegiscr.contracts.primitives import EntityKind
from aegiscr.exceptions import ContractViolationError

REPO = Path(__file__).resolve().parents[1]
FRAMES_576 = sorted(glob.glob(str(REPO / "Referencias/RoyaleBot/runs/live_frames/*/0000.00.jpg")))
FRAMES_720 = sorted(glob.glob(str(REPO / "Referencias/aegiscr_eval/live_720x1280/*.png")))
RESOLUTIONS = ((576, 1280), (720, 1280), (1080, 1920))

# Crown tower bbox-centre landmarks in tiles; y is biased ~+0.15 by the sprite centre (no foot-point yet, DEF-P3-MED-01).
PRINCESS_LANDMARKS: Dict[Tuple[bool, bool], TilePoint] = {
    (False, False): TilePoint(3.5, 25.5),
    (True, False): TilePoint(14.5, 25.5),
    (False, True): TilePoint(3.5, 6.5),
    (True, True): TilePoint(14.5, 6.5),
}


@pytest.mark.parametrize("w,h", RESOLUTIONS)
def test_screen_tile_round_trip_is_exact(w: int, h: int) -> None:
    warp = BoardWarp(frame_w=w, frame_h=h)
    for tx, ty in ((0.0, 0.0), (18.0, 32.0), (9.0, 16.0), (3.5, 15.5), (14.5, 6.5), (9.0, 2.0)):
        px, py = warp.tile_to_screen(tx, ty)
        back = warp.screen_to_tile(px, py)
        assert back.x == pytest.approx(tx, abs=1e-9) and back.y == pytest.approx(ty, abs=1e-9)


def test_canonical_tile_inverse_and_orientation() -> None:
    assert canonical_to_tile(*tile_to_canonical(3.5, 15.5)) == pytest.approx(TilePoint(3.5, 15.5))
    # Ally backline is at the bottom of the image, enemy backline at the top.
    assert canonical_to_tile(288.0, ARENA_CANONICAL_WH[1] - 60).y < 2.0
    assert canonical_to_tile(288.0, 90.0).y > 31.0


def test_same_aspect_resolutions_share_one_mapping() -> None:
    a, b = BoardWarp(720, 1280), BoardWarp(1080, 1920)
    for tx, ty in ((3.5, 6.5), (9.0, 29.0)):
        (ax, ay), (bx, by) = a.tile_to_screen(tx, ty), b.tile_to_screen(tx, ty)
        assert bx == pytest.approx(ax * 1.5) and by == pytest.approx(ay * 1.5)


def test_uncalibrated_aspect_fails_loudly() -> None:
    with pytest.raises(ContractViolationError):
        BoardWarp(frame_w=576, frame_h=896)


def _princess_errors(detector, frames: List[np.ndarray]) -> List[float]:
    from aegiscr.vision.hud import warp_to_canonical_arena

    errs: List[float] = []
    for img in frames:
        arena = warp_to_canonical_arena(img)
        for d in detector.detect(arena):
            assert d.kind != EntityKind.TOWER
            assert d.arena_position.is_valid() or d.is_uncertain, (d.raw_label, d.arena_position)
        for x1, y1, x2, y2, conf, label, _ in detector.detect_boxes(arena):
            if label != "queen-tower" or conf < 0.8:
                continue
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            ref = PRINCESS_LANDMARKS[(cx > ARENA_CANONICAL_WH[0] / 2, cy > ARENA_CANONICAL_WH[1] / 2)]
            tile = canonical_to_tile(cx, cy)
            errs.append(math.hypot(tile.x - ref.x, tile.y - ref.y))
    return errs


@pytest.fixture(scope="module")
def detector():
    from aegiscr.vision.detector import YOLO11sDetector

    try:
        return YOLO11sDetector(prefer_directml=False)
    except FileNotFoundError as exc:
        pytest.skip(f"YOLO weights not available: {exc}")


@pytest.mark.parametrize(
    "label,frames",
    [
        ("576x1280_recorded", lambda: [cv2.imread(f) for f in FRAMES_576]),
        ("720x1280_live", lambda: [cv2.imread(f) for f in FRAMES_720]),
        ("1080x1920_upscaled_live", lambda: [cv2.resize(cv2.imread(f), (1080, 1920)) for f in FRAMES_720]),
    ],
)
def test_princess_tower_landmarks_project_within_gate(detector, label: str, frames) -> None:
    imgs = frames()
    if not imgs:
        pytest.skip(f"no local frames for {label}")
    errs = _princess_errors(detector, imgs)
    assert len(errs) >= 2 * len(imgs)
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs))
    print(f"{label}: n={len(errs)} rmse={rmse:.3f} max={max(errs):.3f}")
    assert rmse <= 0.35, (label, rmse)
    assert max(errs) <= 0.60, (label, max(errs))


# Visible tower HP numbers read by eye from the frames (2026-11-28); Lv13 max HP: princess 3668, king 5832.
# Kings with no bar shown are undamaged (ratio 1.0); None = destroyed.
TOWER_HP_GT = {
    "Referencias/aegiscr_eval/live_720x1280/live_3.png": {
        "enemy_left": 3348 / 3668, "enemy_right": 2804 / 3668, "own_king": 3379 / 5832,
        "own_left": 1976 / 3668, "own_right": None, "enemy_king": 1.0,
    },
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/0089.46.jpg": {
        "enemy_left": 2516 / 3668, "enemy_right": 3509 / 3668, "own_left": 2874 / 3668,
        "own_right": 1537 / 3668, "own_king": 1.0, "enemy_king": 1.0,
    },
}


def _gt_frames():
    frames = [(p, gt) for p, gt in TOWER_HP_GT.items() if (REPO / p).exists()]
    if not frames:
        pytest.skip("no local GT frames")
    return frames


def test_tower_rois_land_on_detected_hp_bars_at_every_resolution(detector) -> None:
    """DEF-P3-CRIT-03a: the canonical warp puts FIXED_TOWER_ROIS on the real bars on 576x1280 and 720x1280."""
    from aegiscr.vision.hud import FIXED_TOWER_ROIS, warp_to_canonical_arena

    for path, gt in _gt_frames():
        arena = warp_to_canonical_arena(cv2.imread(str(REPO / path)))
        bars = [b for b in detector.detect_boxes(arena) if b[5] in ("tower-bar", "king-tower-bar")]
        for name, (x1, y1, x2, y2, _, _) in FIXED_TOWER_ROIS.items():
            if gt[name] is None or gt[name] == 1.0:
                continue  # destroyed, or undamaged king without a bar
            best = 0.0
            for bx1, by1, bx2, by2, *_ in bars:
                ix = max(0.0, min(x2, bx2) - max(x1, bx1))
                iy = max(0.0, min(y2, by2) - max(y1, by1))
                inter = ix * iy
                best = max(best, inter / ((x2 - x1) * (y2 - y1) + (bx2 - bx1) * (by2 - by1) - inter))
            assert best >= 0.45, (path, name, best)


@pytest.mark.xfail(strict=True, reason="DEF-P3-CRIT-03 fill/level reading is P1: blue tower body leaks into the ally mask, max HP fixed at Lv11")
def test_tower_hp_ratio_matches_visible_numbers() -> None:
    from aegiscr.vision.hud import FIXED_TOWER_ROIS, TowerHPReader, warp_to_canonical_arena

    for path, gt in _gt_frames():
        towers = TowerHPReader.read(warp_to_canonical_arena(cv2.imread(str(REPO / path)))).towers
        by_key = {(t.team, t.slot): t for t in towers}
        for name, (_, _, _, _, team, slot) in FIXED_TOWER_ROIS.items():
            t = by_key[(team, slot)]
            if gt[name] is None:
                assert t.is_destroyed, (path, name)
            else:
                assert not t.is_destroyed and abs(t.hp / t.max_hp - gt[name]) <= 0.03, (path, name, t.hp, t.max_hp, gt[name])
