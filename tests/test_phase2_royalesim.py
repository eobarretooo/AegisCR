"""Integration and unit tests for RoyaleSimBootstrapAdapter and Invisibility Patch."""

from types import SimpleNamespace
import pytest

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import CanonicalCardID, CardSlot, EntityKind, Team, TowerSlot
from aegiscr.contracts.schemas import ActionCommand
from aegiscr.sim.royalesim_adapter import (
    STATUS_BIT_HIDDEN,
    STATUS_BIT_INVISIBLE,
    RoyaleSimBootstrapAdapter,
)


class TestRoyaleSimAdapter:
    """Verifies RoyaleSim integration, micro-interaction execution, and stealth patch."""

    def test_mock_adapter_fallback(self):
        adapter = RoyaleSimBootstrapAdapter(use_mock=True)
        state = adapter.reset(seed=123)
        assert state.schema_version == "1.0.0"
        assert len(state.towers) == 6
        assert state.towers[0].hp == 4008

        cmd = ActionCommand(
            command_id="cmd_mock",
            slot=CardSlot.SLOT_0,
            card_id=CanonicalCardID.HOG_RIDER,
            target=TilePoint(3.5, 14.0),
            expected_elixir_cost=4,
            created_at_s=0.0,
        )

        next_state, reward, done, info = adapter.step([cmd], tick_count=20)
        assert next_state.tick == 20
        assert next_state.match_time_s == 1.0
        assert info["sim_type"] == "mock"

    def test_invisibility_leak_patch_isolation(self):
        """Verifies that the stealth patch strictly filters out invisible/hidden enemy units."""
        adapter = RoyaleSimBootstrapAdapter(use_mock=True, patch_invisibility_leak=True)

        # Mock engine state with 1 visible enemy, 1 invisible enemy, and 1 visible ally
        fake_entities = [
            SimpleNamespace(team=0, card_id=1, x=36000, y=180000, hp=1000, max_hp=1000, status=0, is_building=False),
            SimpleNamespace(team=1, card_id=2, x=72000, y=360000, hp=800, max_hp=800, status=0, is_building=False),
            SimpleNamespace(team=1, card_id=3, x=90000, y=400000, hp=500, max_hp=500, status=STATUS_BIT_INVISIBLE, is_building=False),
            SimpleNamespace(team=1, card_id=4, x=100000, y=420000, hp=600, max_hp=600, status=STATUS_BIT_HIDDEN, is_building=False),
        ]
        fake_players = [
            SimpleNamespace(tower_hp=[4008, 2534, 2534], elixir_milli=5000),
            SimpleNamespace(tower_hp=[4008, 2534, 2534], elixir_milli=5000),
        ]

        class FakeEngine:
            def state(self):
                return SimpleNamespace(entities=fake_entities, players=fake_players)

        adapter._engine = FakeEngine()
        adapter._id_to_card_name = {1: "Knight", 2: "Musketeer", 3: "RoyalGhost", 4: "Tesla"}
        adapter.use_mock = False

        # 1. With patch ENABLED (default): invisible and hidden enemy units MUST be masked!
        adapter.patch_invisibility_leak = True
        state_patched = adapter._build_state_from_engine()

        # Should only have ally Knight and enemy Musketeer (2 entities total)
        assert len(state_patched.entities) == 2
        card_ids = [e.card_id for e in state_patched.entities]
        assert CanonicalCardID.KNIGHT in card_ids
        assert CanonicalCardID.MUSKETEER in card_ids
        # Royal Ghost and Tesla are masked out!
        assert CanonicalCardID.from_str("RoyalGhost") not in card_ids

        # 2. With patch DISABLED (reproducing RoyaleGym bug): stealth units ARE exposed!
        adapter.patch_invisibility_leak = False
        state_unpatched = adapter._build_state_from_engine()
        assert len(state_unpatched.entities) == 4

    @pytest.mark.sim
    def test_native_royalesim_execution_if_installed(self):
        """Runs live micro-interaction on native royalesim if installed in environment."""
        try:
            import royalesim
            import royalegym
        except ImportError:
            pytest.skip("royalesim/royalegym not installed in current environment")

        adapter = RoyaleSimBootstrapAdapter(use_mock=False, patch_invisibility_leak=True)
        if adapter.use_mock:
            pytest.skip("Native engine failed to initialize")

        initial_state = adapter.reset(seed=42)
        assert initial_state.tick == 0
        assert len(initial_state.towers) == 6

        # Step 20 ticks (1 second)
        next_state, reward, done, info = adapter.step([], tick_count=20)
        assert next_state.tick == 20
        assert next_state.match_time_s == 1.0
        assert info["sim_type"] == "royalesim"
