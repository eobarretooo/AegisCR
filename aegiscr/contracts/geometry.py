"""Arena geometry, coordinate spaces, and tile transformations for AegisCR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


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


@dataclass(slots=True, frozen=True)
class BoardWarp:
    """Bilinear perspective warp mapping arena (0..18, 0..32) to screen coordinates (w, h)."""
    # Calibration bounding box for arena view inside screen (e.g. 720x1280)
    top_y_ratio: float = 0.080   # Arena top edge relative to screen height
    bottom_y_ratio: float = 0.780  # Arena bottom edge relative to screen height
    left_x_ratio: float = 0.035  # Arena left edge relative to screen width
    right_x_ratio: float = 0.965  # Arena right edge relative to screen width

    def tile_to_screen(self, tile_x: float, tile_y: float, screen_w: int, screen_h: int) -> Tuple[int, int]:
        """Maps arena tile coordinate to screen pixel coordinate."""
        norm_x = tile_x / ARENA_WIDTH_TILES
        norm_y = 1.0 - (tile_y / ARENA_HEIGHT_TILES)  # In CR, y=0 is ally backline (bottom of screen)

        arena_left = self.left_x_ratio * screen_w
        arena_right = self.right_x_ratio * screen_w
        arena_top = self.top_y_ratio * screen_h
        arena_bottom = self.bottom_y_ratio * screen_h

        pixel_x = arena_left + norm_x * (arena_right - arena_left)
        pixel_y = arena_top + norm_y * (arena_bottom - arena_top)
        return int(round(pixel_x)), int(round(pixel_y))

    def screen_to_tile(self, px: int, py: int, screen_w: int, screen_h: int) -> TilePoint:
        """Inverts screen pixel coordinate back to continuous arena tile coordinate."""
        arena_left = self.left_x_ratio * screen_w
        arena_right = self.right_x_ratio * screen_w
        arena_top = self.top_y_ratio * screen_h
        arena_bottom = self.bottom_y_ratio * screen_h

        norm_x = (px - arena_left) / (arena_right - arena_left)
        norm_y = (py - arena_top) / (arena_bottom - arena_top)

        tile_x = norm_x * ARENA_WIDTH_TILES
        tile_y = (1.0 - norm_y) * ARENA_HEIGHT_TILES
        return TilePoint(x=tile_x, y=tile_y)
