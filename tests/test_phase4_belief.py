"""Phase 4: BeliefTracker accounting, deduplication and cycle (synthetic)."""

from __future__ import annotations

from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import CanonicalCardID as C, EntityKind, MatchPhase, Team
from aegiscr.contracts.schemas import EntityState
from aegiscr.state.belief_tracker import BeliefTracker


def enemy(eid: int, card: C, x: float = 9.0, y: float = 20.0, max_hp: int = 500) -> EntityState:
    return EntityState(eid, card, Team.ENEMY, EntityKind.TROOP, TilePoint(x, y), max_hp, max_hp)


def test_regen_cap_and_rebase() -> None:
    bt = BeliefTracker(start_elixir=6.0)
    bt.update_time(0.0)
    bt.update_time(28.0)  # 10 elixir of regen, capped at 10
    assert bt.belief_state.opponent_elixir_mode == 10.0
    bt.register_opponent_entities([enemy(1, C.GOLEM)], 28.0)  # 8 elixir
    assert bt.belief_state.opponent_elixir_mode == 2.0
    bt.register_opponent_entities([enemy(2, C.PEKKA, x=3.0)], 28.5)  # 7 elixir with ~2 left: estimate was low
    s = bt.belief_state
    assert bt.rebases == 1 and s.opponent_elixir_mode == 0.0 and s.opponent_elixir_max >= 0.0


def test_double_elixir_rate() -> None:
    bt = BeliefTracker(start_elixir=0.0)
    bt.update_time(0.0, MatchPhase.DOUBLE_ELIXIR)
    bt.update_time(2.8, MatchPhase.DOUBLE_ELIXIR)
    assert abs(bt.belief_state.opponent_elixir_mode - 2.0) < 1e-6


def test_swarm_spawn_and_reidentification_are_one_play() -> None:
    bt = BeliefTracker(start_elixir=10.0)
    # three skeleton bodies of one play, then the same play's bodies under new track ids nearby
    assert bt.register_opponent_entities([enemy(i, C.SKELETONS, x=9 + 0.2 * i, max_hp=81) for i in range(3)], 1.0) == [C.SKELETONS]
    assert bt.register_opponent_entities([enemy(10, C.SKELETONS, x=9.3, max_hp=81)], 1.5) == []
    # engine-style spawn: the Witch's skeletons carry the Witch card with a lower max HP, even in the same frame
    assert bt.register_opponent_entities([enemy(21, C.WITCH, x=3.0, max_hp=81), enemy(20, C.WITCH, x=3.5, max_hp=839)], 8.0) == [C.WITCH]
    # vision-style spawn: Tombstone skeletons labelled Skeletons next to a live Tombstone
    bt.register_opponent_entities([enemy(30, C.TOMBSTONE, x=14.0, y=22.0, max_hp=529)], 9.0)
    assert bt.register_opponent_entities([enemy(30, C.TOMBSTONE, x=14.0, y=22.0, max_hp=529), enemy(31, C.SKELETONS, x=14.5, y=21.0, max_hp=81)], 20.0) == []


def test_cycle_hand_and_mirror() -> None:
    bt = BeliefTracker(start_elixir=10.0)
    deck = [C.HOG_RIDER, C.MUSKETEER, C.CANNON, C.ICE_GOLEM, C.ICE_SPIRIT, C.SKELETONS, C.FIREBALL]
    for k, card in enumerate(deck):
        bt.update_time(10.0 * k)
        bt.register_opponent_entities([enemy(100 + k, card, x=1 + 2 * k)], 10.0 * k)
    s = bt.belief_state
    assert s.opponent_cycle_queue == (C.ICE_GOLEM, C.ICE_SPIRIT, C.SKELETONS, C.FIREBALL)
    assert set(s.predicted_hand) == {C.HOG_RIDER, C.MUSKETEER, C.CANNON}
    # the same card twice in a row is only possible with Mirror
    bt.update_time(80.0)
    bt.register_opponent_entities([enemy(200, C.FIREBALL, x=15.0, y=10.0)], 80.0)
    assert C.MIRROR in bt.belief_state.known_opponent_deck


def test_quick_repeat_beyond_the_body_count_is_a_new_play() -> None:
    """A Knight has one body: a second Knight 1.5 s later (a Mirror copy) is a play, not another swarm body."""
    bt = BeliefTracker(start_elixir=10.0)
    assert bt.register_opponent_entities([enemy(1, C.KNIGHT, x=3.0)], 1.0) == [C.KNIGHT]
    assert bt.register_opponent_entities([enemy(1, C.KNIGHT, x=3.0), enemy(2, C.KNIGHT, x=14.0)], 2.5) == [C.KNIGHT]
    assert C.MIRROR in bt.belief_state.known_opponent_deck and bt.belief_state.opponent_plays_seen == 2


def test_repeated_spell_casts_get_distinct_ids() -> None:
    from aegiscr.sim.recorder import SpellIds

    ids = SpellIds()
    first = ids.step([("Zap", 1, 2)])[("Zap", 1, 2)]
    assert ids.step([("Zap", 1, 2)])[("Zap", 1, 2)] == first  # same cast while on the board
    ids.step([])  # the effect ended
    assert ids.step([("Zap", 1, 2)])[("Zap", 1, 2)] != first  # a new cast at the same aim point


def test_spawner_bodies_labelled_with_the_parent_stay_one_play() -> None:
    """Engine labels Graveyard skeletons GRAVEYARD; a body cap must not turn each one into a play."""
    bt = BeliefTracker(start_elixir=10.0)
    charged = []
    for k in range(12):  # a skeleton every 0.5 s for 6 s, each under a fresh id, scattered over the drop zone
        charged += bt.register_opponent_entities([enemy(100 + k, C.GRAVEYARD, x=3.0 + (k % 4), y=26.0 + (k % 3), max_hp=81)], 1.0 + 0.5 * k)
    assert charged == [C.GRAVEYARD]
