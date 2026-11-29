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


# --- live: the mask from a MatchState (no engine to ask) -------------------------------------------------------------
_TERRITORY: dict = {}
_ENGINE_NAME: dict = {}


def _pocket(left: bool) -> np.ndarray:
    """Tiles opened on the enemy side once that lane's enemy princess falls, as RoyaleGym's engine reports them
    (measured: rows 17-20 of the lane, minus the outer corner of row 17, plus the bridge tile on row 16)."""
    m = np.zeros((TILES_Y, TILES_X), bool)
    m[17:21, 0:9] = True
    m[17, 0] = False
    m[16, 3] = True
    return m if left else m[:, ::-1]


def territory(card) -> np.ndarray:
    """(32, 18) tiles where this card may go on an intact board, read once per card from the engine itself (RoyaleGym's
    action mask after the deploy lockout): rolling spells, tunnels, barrels and buildings each keep their own rule, and
    live and simulation share one rule set."""
    if card not in _TERRITORY:
        from royalegym import make_env

        from aegiscr.sim.recorder import canonical_from_engine_name

        if not _ENGINE_NAME:
            probe = make_env(deck=[["Knight"] * 8, ["Knight"] * 8])
            _ENGINE_NAME.update({canonical_from_engine_name(c.name): c.name for c in probe.engine.cards()})
        name = _ENGINE_NAME.get(card)
        if name is None:
            _TERRITORY[card] = np.zeros((TILES_Y, TILES_X), bool)  # not in the engine: never played (fail-closed)
        else:
            env = make_env(deck=[[name] * 8, ["Knight"] * 8], decision_ms=250)
            env.reset(seed=0)
            for _ in range(40):  # past the 90-tick lockout, with elixir for any card
                env.step({"blue": 0, "red": 0})
            _TERRITORY[card] = np.asarray(env.action_masks("blue"), bool)[1:1 + TILES_PER_SLOT].reshape(TILES_Y, TILES_X).copy()
    return _TERRITORY[card]


def from_state(state) -> np.ndarray:
    """Flat mask for the live game: per-card territory, pockets behind fallen enemy princess towers for cards held to our
    half, elixir after reserved (sent, unconfirmed) plays. Fail-closed: an unreadable HUD, an empty slot or an unknown
    card is never played."""
    from aegiscr.contracts.primitives import CanonicalCardID, ScreenState, Team, TowerSlot

    flat = np.zeros(N_ACTIONS, bool)
    flat[WAIT] = True
    if state.screen_state != ScreenState.IN_MATCH or not state.hud_valid:
        return flat
    fallen = {t.slot for t in state.towers if t.team == Team.ENEMY and (t.is_destroyed or t.hp <= 0)}
    left = state.ally_elixir - state.reserved_elixir
    for slot, hc in enumerate(state.hand[:N_SLOTS]):
        if hc.card_id in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY) or not 0 <= hc.elixir_cost <= left:
            continue
        tiles = territory(hc.card_id).copy()
        if not tiles[17:].any():  # held to our half: troops, buildings, rolling spells
            for tower, is_left in ((TowerSlot.LEFT_PRINCESS, True), (TowerSlot.RIGHT_PRINCESS, False)):
                if tower in fallen:
                    tiles |= _pocket(is_left)
        flat[1 + slot * TILES_PER_SLOT: 1 + (slot + 1) * TILES_PER_SLOT] = tiles.reshape(-1)
    return flat
