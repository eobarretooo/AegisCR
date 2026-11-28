"""LegalPlacementMask: which (hand slot, tile) plays are legal, in the acting player's own frame.

Action layout (shared with RoyaleGym's tile parser, measured on its engine): index 0 = wait, index
``1 + slot * 576 + ty * 18 + tx`` = play hand slot ``slot`` at the centre of tile (tx, ty). ``ty = 0`` is the acting
player's own backline, which is AegisCR's frame (ally at the bottom), so a tile maps to ``TilePoint(tx + .5, ty + .5)``.

Territory legality comes from RoyaleGym's ``PlacementOracle`` (the engine's own rules: water, river band, pockets,
tower rects, relocation), which ``scripts/phase5_mask_eval.py`` grades against ``engine.check_deploy``. This module
adds what the engine cannot know: elixir already committed to sent, unconfirmed commands (``PendingActionLedger``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from aegiscr.contracts.geometry import ARENA_HEIGHT_TILES, ARENA_WIDTH_TILES, TilePoint

N_SLOTS = 4
TILES_X, TILES_Y = ARENA_WIDTH_TILES, ARENA_HEIGHT_TILES
TILES_PER_SLOT = TILES_X * TILES_Y  # 576
N_ACTIONS = 1 + N_SLOTS * TILES_PER_SLOT  # 2305
WAIT = 0


def encode(slot: int, tx: int, ty: int) -> int:
    if not (0 <= slot < N_SLOTS and 0 <= tx < TILES_X and 0 <= ty < TILES_Y):
        raise ValueError(f"play out of range: slot={slot} tile=({tx}, {ty})")
    return 1 + slot * TILES_PER_SLOT + ty * TILES_X + tx


def decode(action: int) -> tuple[int, int, int]:
    """(slot, tx, ty) of a play action; raises for the wait action."""
    if not 1 <= action < N_ACTIONS:
        raise ValueError(f"not a play action: {action}")
    slot, rest = divmod(action - 1, TILES_PER_SLOT)
    ty, tx = divmod(rest, TILES_X)
    return slot, tx, ty


def tile_centre(tx: int, ty: int) -> TilePoint:
    return TilePoint(tx + 0.5, ty + 0.5)


@dataclass(slots=True, frozen=True)
class FactoredMask:
    """The flat mask viewed the way the policy's factored head consumes it."""
    act: bool  # at least one play is legal
    slot: np.ndarray  # (4,) bool: the slot has at least one legal tile
    tile: np.ndarray  # (4, 576) bool, row = ty * 18 + tx


class LegalPlacementMask:
    @staticmethod
    def apply_ledger(flat: np.ndarray, hand_costs: Sequence[float], available_elixir: float, reserved_elixir: float) -> np.ndarray:
        """Removes every play of a slot whose cost exceeds the elixir left after reserved (sent, unconfirmed) plays."""
        if len(hand_costs) != N_SLOTS:
            raise ValueError(f"expected {N_SLOTS} hand costs, got {len(hand_costs)}")
        out = np.asarray(flat, dtype=bool).copy()
        left = available_elixir - reserved_elixir
        for slot, cost in enumerate(hand_costs):
            if cost > left:
                out[1 + slot * TILES_PER_SLOT: 1 + (slot + 1) * TILES_PER_SLOT] = False
        out[WAIT] = True
        return out

    @staticmethod
    def factor(flat: np.ndarray) -> FactoredMask:
        flat = np.asarray(flat, dtype=bool)
        if flat.shape != (N_ACTIONS,):
            raise ValueError(f"mask shape {flat.shape}, expected ({N_ACTIONS},)")
        tile = flat[1:].reshape(N_SLOTS, TILES_PER_SLOT)
        slot = tile.any(axis=1)
        return FactoredMask(act=bool(slot.any()), slot=slot, tile=tile)

    @staticmethod
    def from_env(env, agent: str, reserved_elixir: float = 0.0) -> np.ndarray:
        """Flat mask for a RoyaleGym agent; the engine already subtracts its own pending commands' cost."""
        flat = np.asarray(env.action_masks(agent), dtype=bool)
        if reserved_elixir <= 0.0:
            return flat
        team = env.agents.index(agent) if agent in env.agents else ("blue", "red").index(agent)
        player = env.engine.state().players[team]
        bar = player.elixir_milli / 1000.0 - player.pending_cost
        costs = [float(c) for c in player.hand_costs][:N_SLOTS]
        return LegalPlacementMask.apply_ledger(flat, costs, bar, reserved_elixir)
