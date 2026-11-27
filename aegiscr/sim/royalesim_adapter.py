"""RoyaleSim bootstrap adapter with isolated stealth/invisibility leak patch."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence, Tuple

from aegiscr.contracts.geometry import SUBTILES_PER_TILE, TilePoint
from aegiscr.contracts.interfaces import SimEnvironment
from aegiscr.contracts.primitives import (
    CanonicalCardID,
    CardSlot,
    EntityKind,
    MatchPhase,
    ScreenState,
    Team,
    TowerSlot,
)
from aegiscr.contracts.schemas import (
    ActionCommand,
    BeliefState,
    EntityState,
    HandCard,
    MatchState,
    PendingAction,
    TowerState,
)
from aegiscr.exceptions import SimError


logger = logging.getLogger("aegiscr.sim.royalesim")


# Bitmask definitions from royalesim.STATUS_BITS
# ['underground', 'invisible', 'hidden', 'evolved', 'hero', 'clone', 'ability_windup', 'ability_active', 'charged', 'grounded']
STATUS_BIT_INVISIBLE = 1 << 1
STATUS_BIT_HIDDEN = 1 << 2


DEFAULT_HOG_DECK = [
    "HogRider",
    "Musketeer",
    "Cannon",
    "IceGolemite",
    "IceSpirits",
    "Skeletons",
    "Fireball",
    "Log",
]


class RoyaleSimBootstrapAdapter(SimEnvironment):
    """Adapter wrapping native RoyaleSim/RoyaleGym engine into AegisCR contracts.

    Includes an explicit, documented, and tested patch for the RoyaleGym stealth leak:
    RoyaleGym's obs.py:2836-2850 exposes enemy coordinates even when STATUS_INVISIBLE
    or STATUS_HIDDEN is active (e.g. Royal Ghost). This adapter filters them out
    when patch_invisibility_leak=True, ensuring strict fog-of-war compliance.
    """

    def __init__(
        self,
        deck: Optional[Sequence[str]] = None,
        patch_invisibility_leak: bool = True,
        use_mock: bool = False,
    ) -> None:
        self.deck_names = list(deck or DEFAULT_HOG_DECK)
        self.patch_invisibility_leak = patch_invisibility_leak
        self.use_mock = use_mock

        self._env: Any = None
        self._engine: Any = None
        self._card_id_map: Dict[str, int] = {}
        self._id_to_card_name: Dict[int, str] = {}
        self._tick: int = 0
        self._match_time_s: float = 0.0

        if not self.use_mock:
            self._init_native_engine()

    def _init_native_engine(self) -> None:
        try:
            from royalegym import make_env
            self._env = make_env(deck=self.deck_names)
            self._env.reset()
            self._engine = self._env.engine

            for card in self._env.action_parser.cards:
                self._card_id_map[card.name] = card.card_id
                self._id_to_card_name[card.card_id] = card.name
            logger.info("RoyaleSim native engine initialized successfully with %d cards", len(self._card_id_map))
        except Exception as exc:
            logger.warning("Failed to initialize native royalesim: %s. Falling back to mock.", exc)
            self.use_mock = True

    def reset(self, seed: Optional[int] = None) -> MatchState:
        """Resets the simulation to the initial tick."""
        self._tick = 0
        self._match_time_s = 0.0

        if not self.use_mock and self._env is not None:
            self._env.reset(seed=seed)
            self._engine = self._env.engine
            return self._build_state_from_engine()

        # Mock initial state
        return self._build_mock_state()

    def step(
        self,
        actions: Sequence[ActionCommand],
        tick_count: int = 1,
    ) -> Tuple[MatchState, float, bool, Dict[str, Any]]:
        """Advances the simulation by tick_count ticks with optional commands."""
        self._tick += tick_count
        self._match_time_s = self._tick / 20.0

        if not self.use_mock and self._engine is not None:
            from royalegym.protocol import DeployCommand

            deploy_cmds = []
            for act in actions:
                sub_x = int(act.target.x * SUBTILES_PER_TILE)
                sub_y = int(act.target.y * SUBTILES_PER_TILE)
                deploy_cmds.append(DeployCommand(team=0, hand_slot=int(act.slot), x=sub_x, y=sub_y))

            res = self._engine.step(deploy_cmds, tick_count)
            match_state = self._build_state_from_engine()
            reward = 0.0
            done = self._match_time_s >= 300.0
            info = {"engine_responses": res, "sim_type": "royalesim"}
            return match_state, reward, done, info

        # Mock step
        match_state = self._build_mock_state()
        return match_state, 0.0, False, {"sim_type": "mock"}

    def _build_state_from_engine(self) -> MatchState:
        """Transforms native RoyaleSim engine state into AegisCR MatchState, applying patches."""
        st = self._engine.state()
        entities: List[EntityState] = []
        masked_stealth_count = 0

        for idx, e in enumerate(st.entities):
            is_enemy = (e.team == 1)
            status_flags = getattr(e, "status", 0)
            is_stealthed = bool(status_flags & (STATUS_BIT_INVISIBLE | STATUS_BIT_HIDDEN))

            # Apply Invisibility Leak Patch
            if is_enemy and is_stealthed and self.patch_invisibility_leak:
                masked_stealth_count += 1
                continue  # Filter out stealth enemy coordinates from observation!

            card_name = self._id_to_card_name.get(e.card_id, "unknown")
            card_id = CanonicalCardID.from_str(card_name)

            tile_x = e.x / SUBTILES_PER_TILE
            tile_y = e.y / SUBTILES_PER_TILE
            kind = EntityKind.BUILDING if getattr(e, "is_building", False) else EntityKind.TROOP

            entities.append(
                EntityState(
                    entity_id=idx + 1,
                    card_id=card_id,
                    team=Team(e.team),
                    kind=kind,
                    position=TilePoint(x=tile_x, y=tile_y),
                    hp=e.hp,
                    max_hp=getattr(e, "max_hp", e.hp),
                    is_stealthed=is_stealthed,
                )
            )

        # Build towers
        towers = []
        for team_idx in (0, 1):
            team_enum = Team.ALLY if team_idx == 0 else Team.ENEMY
            player_st = st.players[team_idx]

            towers.append(
                TowerState(
                    slot=TowerSlot.KING,
                    team=team_enum,
                    hp=player_st.tower_hp[0],
                    max_hp=4008,
                    is_destroyed=(player_st.tower_hp[0] <= 0),
                )
            )
            towers.append(
                TowerState(
                    slot=TowerSlot.LEFT_PRINCESS,
                    team=team_enum,
                    hp=player_st.tower_hp[1],
                    max_hp=2534,
                    is_destroyed=(player_st.tower_hp[1] <= 0),
                )
            )
            towers.append(
                TowerState(
                    slot=TowerSlot.RIGHT_PRINCESS,
                    team=team_enum,
                    hp=player_st.tower_hp[2],
                    max_hp=2534,
                    is_destroyed=(player_st.tower_hp[2] <= 0),
                )
            )

        ally_elixir = st.players[0].elixir_milli / 1000.0

        return MatchState(
            schema_version="1.0.0",
            match_time_s=self._match_time_s,
            time_remaining_s=max(0.0, 180.0 - self._match_time_s),
            phase=MatchPhase.SINGLE_ELIXIR if self._match_time_s < 120 else MatchPhase.DOUBLE_ELIXIR,
            screen_state=ScreenState.IN_MATCH,
            ally_elixir=ally_elixir,
            towers=tuple(towers),
            entities=tuple(entities),
            tick=self._tick,
        )

    def _build_mock_state(self) -> MatchState:
        """Generates valid dummy state when running headless/mock."""
        return MatchState(
            schema_version="1.0.0",
            match_time_s=self._match_time_s,
            time_remaining_s=max(0.0, 180.0 - self._match_time_s),
            phase=MatchPhase.SINGLE_ELIXIR,
            screen_state=ScreenState.IN_MATCH,
            ally_elixir=min(10.0, 5.0 + (self._match_time_s / 2.8)),
            towers=(
                TowerState(slot=TowerSlot.KING, team=Team.ALLY, hp=4008, max_hp=4008),
                TowerState(slot=TowerSlot.LEFT_PRINCESS, team=Team.ALLY, hp=2534, max_hp=2534),
                TowerState(slot=TowerSlot.RIGHT_PRINCESS, team=Team.ALLY, hp=2534, max_hp=2534),
                TowerState(slot=TowerSlot.KING, team=Team.ENEMY, hp=4008, max_hp=4008),
                TowerState(slot=TowerSlot.LEFT_PRINCESS, team=Team.ENEMY, hp=2534, max_hp=2534),
                TowerState(slot=TowerSlot.RIGHT_PRINCESS, team=Team.ENEMY, hp=2534, max_hp=2534),
            ),
            entities=(),
            tick=self._tick,
        )
