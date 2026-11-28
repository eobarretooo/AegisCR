"""Arena geometry, coordinate spaces, and tile transformations for AegisCR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from aegiscr.exceptions import ContractViolationError


ARENA_WIDTH_TILES: int = 18
ARENA_HEIGHT_TILES: int = 32
ARENA_WIDTH_HALF_TILES: int = 36
ARENA_HEIGHT_HALF_TILES: int = 64
SUBTILES_PER_TILE: int = 18_000

RIVER_Y: float = 16.0
LEFT_BRIDGE_X: float = 3.5
RIGHT_BRIDGE_X: float = 14.5


@dataclass(slots=True, frozen=True)
class TilePoint:
    """Continuous coordinate on the 18x32 Clash Royale tile grid."""
    x: float
    y: float

    def to_half_tile(self) -> Tuple[int, int]:
        return int(self.x * 2), int(self.y * 2)

    def to_subtile(self) -> Tuple[int, int]:
        return int(self.x * SUBTILES_PER_TILE), int(self.y * SUBTILES_PER_TILE)

    def is_valid(self) -> bool:
        return 0.0 <= self.x <= ARENA_WIDTH_TILES and 0.0 <= self.y <= ARENA_HEIGHT_TILES

    def is_ally_side(self) -> bool:
        return self.y < RIVER_Y


# Canonical arena image every frame is warped into before detection and tower reading.
ARENA_CANONICAL_WH: Tuple[int, int] = (576, 896)
# Tile grid (x0, y0, x1, y1) inside the canonical arena, canonical px. From RoyaleBot vision.py:43; re-measured
# 2026-11-28 on YOLO crown-tower centres of 13 MuMu 576x1280 frames (princess x 3.49/14.45, y 25.7/6.6 tiles).
ARENA_GRID_XYXY: Tuple[float, float, float, float] = (0.0, 77.5, 576.0, 848.0)
# Frame rectangle (x, y, w, h as fractions of the frame) that maps onto the canonical arena, keyed by frame h/w.
# 2.222: KataCR/RoyaleBot crop for MuMu 576x1280. 1.778: least-squares fit 2026-11-28 of crown towers on 3 live
# MuMu 720x1280 frames onto the 576x1280 canonical positions (2 held-out frames: max error 0.07 tile).
ARENA_RECT_BY_ASPECT: Dict[float, Tuple[float, float, float, float]] = {
    1280 / 576: (0.020, 0.028, 0.960, 0.720),
    16 / 9: (0.07190, -0.00389, 0.85725, 0.80046),
}
ASPECT_TOLERANCE: float = 0.03


def canonical_to_tile(px: float, py: float) -> TilePoint:
    """Canonical arena pixel -> tile. y=0 is the ally backline (bottom of the image)."""
    gx0, gy0, gx1, gy1 = ARENA_GRID_XYXY
    return TilePoint(
        x=(px - gx0) / (gx1 - gx0) * ARENA_WIDTH_TILES,
        y=(gy1 - py) / (gy1 - gy0) * ARENA_HEIGHT_TILES,
    )


def tile_to_canonical(tile_x: float, tile_y: float) -> Tuple[float, float]:
    """Exact inverse of canonical_to_tile."""
    gx0, gy0, gx1, gy1 = ARENA_GRID_XYXY
    return (
        gx0 + tile_x / ARENA_WIDTH_TILES * (gx1 - gx0),
        gy1 - tile_y / ARENA_HEIGHT_TILES * (gy1 - gy0),
    )


@dataclass(slots=True, frozen=True)
class BoardWarp:
    """Maps a full frame of a calibrated aspect profile onto the canonical arena and the 18x32 tile grid."""
    frame_w: int
    frame_h: int

    def __post_init__(self) -> None:
        self.arena_rect_fractions()  # fail fast on uncalibrated aspect ratios

    def arena_rect_fractions(self) -> Tuple[float, float, float, float]:
        aspect = self.frame_h / max(self.frame_w, 1)
        for key, rect in ARENA_RECT_BY_ASPECT.items():
            if abs(aspect - key) <= ASPECT_TOLERANCE:
                return rect
        raise ContractViolationError(
            f"No arena calibration for {self.frame_w}x{self.frame_h} (h/w={aspect:.3f}); "
            f"calibrated h/w: {sorted(round(k, 3) for k in ARENA_RECT_BY_ASPECT)}"
        )

    def _rect_px(self) -> Tuple[float, float, float, float]:
        fx, fy, fw, fh = self.arena_rect_fractions()
        return fx * self.frame_w, fy * self.frame_h, fw * self.frame_w, fh * self.frame_h

    def canonical_matrix(self) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """2x3 affine for cv2.warpAffine(frame, M, ARENA_CANONICAL_WH)."""
        x0, y0, rw, rh = self._rect_px()
        sx, sy = ARENA_CANONICAL_WH[0] / rw, ARENA_CANONICAL_WH[1] / rh
        return (sx, 0.0, -x0 * sx), (0.0, sy, -y0 * sy)

    def screen_to_canonical(self, px: float, py: float) -> Tuple[float, float]:
        x0, y0, rw, rh = self._rect_px()
        return (px - x0) * ARENA_CANONICAL_WH[0] / rw, (py - y0) * ARENA_CANONICAL_WH[1] / rh

    def canonical_to_screen(self, cx: float, cy: float) -> Tuple[float, float]:
        x0, y0, rw, rh = self._rect_px()
        return x0 + cx * rw / ARENA_CANONICAL_WH[0], y0 + cy * rh / ARENA_CANONICAL_WH[1]

    def screen_to_tile(self, px: float, py: float) -> TilePoint:
        return canonical_to_tile(*self.screen_to_canonical(px, py))

    def tile_to_screen(self, tile_x: float, tile_y: float) -> Tuple[float, float]:
        return self.canonical_to_screen(*tile_to_canonical(tile_x, tile_y))
