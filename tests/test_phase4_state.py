"""Phase 4: ledger double-spend, kinematics, tactical analysis, opponent profiling and assembler parity."""

from __future__ import annotations

import random
import threading

import numpy as np
import pytest

from aegiscr.adaptation import OpponentProfiler
from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import ActionStatus, CanonicalCardID as C, CardSlot, EntityKind, Team, TowerSlot
from aegiscr.contracts.schemas import ActionCommand, BeliefState, EntityState, MatchState, TowerState
from aegiscr.state.assembler import ENTITY_FEATURES, GLOBAL_FEATURES, MAX_ENTITIES, TEMPORAL_FEATURES, StateAssembler
from aegiscr.state.kinematic_predictor import predict_position
from aegiscr.state.pending_ledger import PendingActionLedger
from aegiscr.state.tactical_analyzer import analyze


def unit(eid, card, team, x, y, kind=EntityKind.TROOP, vel=(0.0, 0.0)):
    return EntityState(eid, card, team, kind, TilePoint(x, y), 100, 100, velocity=vel)


def test_no_double_spend_under_concurrent_commands_and_delays() -> None:
    """16 threads race to send 4-elixir commands against 10 elixir, confirmations arrive up to 1.5 s late."""
    ledger = PendingActionLedger(action_timeout_ms=1500.0)
    accepted = []
    lock = threading.Lock()

    def worker(k: int) -> None:
        for j in range(20):
            cmd = ActionCommand(f"c{k}-{j}", CardSlot.SLOT_0, C.HOG_RIDER, TilePoint(3.5, 17.0), 4, created_at_s=0.0)
            got = ledger.reserve_and_send(cmd, available_elixir=10.0, sent_time_s=random.uniform(0.0, 1.5))
            if got is not None:
                with lock:
                    accepted.append(got)

    threads = [threading.Thread(target=worker, args=(k,)) for k in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(accepted) == 2 and ledger.reserved_elixir == 8  # 10 elixir covers exactly two 4-elixir commands
    ledger.expire_stale_actions(current_time_s=5.0)  # nothing confirmed within 1.5 s
    assert ledger.reserved_elixir == 0 and all(a.status == ActionStatus.EXPIRED for a in accepted)


def test_kinematics_lane_walk_and_measured_velocity() -> None:
    hog = unit(1, C.HOG_RIDER, Team.ENEMY, 3.0, 24.0)
    p = predict_position(hog, 1.0)  # 2.0 tiles/s toward the left bridge
    assert 21.5 < p.y < 23.0 and abs(p.x - 3.0) < 1.0
    moving = unit(2, C.KNIGHT, Team.ALLY, 9.0, 10.0, vel=(0.0, 1.0))
    assert predict_position(moving, 2.0) == TilePoint(9.0, 12.0)
    cannon = unit(3, C.CANNON, Team.ALLY, 9.0, 10.0, kind=EntityKind.BUILDING)
    assert predict_position(cannon, 3.0) == cannon.position


def test_tactical_threat_eta_balance_and_counter() -> None:
    state = MatchState(
        ally_elixir=7.0, reserved_elixir=0.0,
        entities=(unit(1, C.HOG_RIDER, Team.ENEMY, 14.0, 12.0), unit(2, C.MUSKETEER, Team.ALLY, 3.0, 20.0), unit(3, C.ICE_GOLEM, Team.ALLY, 3.5, 21.0)),
        towers=(TowerState(TowerSlot.KING, Team.ALLY, 5832, 5832, is_active=False), TowerState(TowerSlot.KING, Team.ENEMY, 5000, 5832, is_active=True)),
        belief=BeliefState(known_opponent_deck=(C.UNKNOWN,) * 8, opponent_elixir_min=1.0, opponent_elixir_mode=2.0, opponent_elixir_max=3.0),
    )
    rep = analyze(state)
    left, right = rep.lanes
    assert right.enemy_threat > 0 and right.enemy_win_condition and right.enemy_eta_s is not None and right.enemy_eta_s < 5
    assert left.ally_presence > 0 and rep.elixir_balance == 5.0 and rep.elixir_balance_worst == 4.0
    assert rep.enemy_king_active and not rep.ally_king_active
    assert rep.counter_attack_lane == "left"


def test_profiler_tracks_a_route_switch_and_archetype() -> None:
    prof = OpponentProfiler(half_life_s=10.0)
    for k in range(6):
        prof.observe_enemy_play(C.GOLEM if k == 0 else C.BABY_DRAGON, 3.0, 5.0 * k)
    assert prof.profile(25.0).lane_preference["left"] == 1.0
    for k in range(3):
        prof.observe_enemy_play(C.LIGHTNING, 15.0, 30.0 + 2.0 * k)
    pref = prof.profile(35.0).lane_preference
    assert pref["right"] > 0.5  # an abrupt switch dominates within seconds thanks to the decay
    assert prof.profile().archetype == "beatdown"
    prof.observe_ally_play(C.HOG_RIDER, 40.0)
    prof.observe_enemy_play(C.CANNON, 9.0, 41.5)
    assert prof.profile().responses[C.HOG_RIDER] == C.CANNON


def test_assembler_schema_is_fixed_and_sorted_by_river_distance() -> None:
    asm = StateAssembler()
    many = tuple(unit(i, C.SKELETONS, Team.ENEMY, 9.0, float(i % 32)) for i in range(100))
    obs = asm.assemble(MatchState(entities=many))
    assert obs.entities.shape == (MAX_ENTITIES, len(ENTITY_FEATURES)) and obs.entities.dtype == np.float32
    assert obs.global_vector.shape == (len(GLOBAL_FEATURES),) and obs.temporal.shape == (len(TEMPORAL_FEATURES),)
    ys = obs.entities[obs.entity_mask, 1] * 32
    assert abs(ys[0] - 16.0) <= abs(ys[-1] - 16.0)
    empty = asm.assemble(MatchState())
    assert empty.entities.shape == obs.entities.shape and not empty.entity_mask.any()
    seen = asm.assemble(MatchState(belief=BeliefState(known_opponent_deck=(C.UNKNOWN,) * 8, opponent_plays_seen=7)))
    assert seen.temporal[TEMPORAL_FEATURES.index("opp_plays_seen")] == 7.0


def test_assembler_parity_between_simulator_and_vision_states() -> None:
    """Same schema (shapes, dtypes, feature order) whether the MatchState comes from RoyaleSim or from vision."""
    pytest.importorskip("royalegym")
    from aegiscr.sim.royalesim_adapter import RoyaleSimBootstrapAdapter

    sim_state = RoyaleSimBootstrapAdapter().reset(seed=1)
    vision_state = MatchState(entities=(unit(1, C.HOG_RIDER, Team.ENEMY, 3.0, 20.0),))
    a, b = StateAssembler().assemble(sim_state), StateAssembler().assemble(vision_state)
    for field in ("entities", "entity_mask", "global_vector", "temporal", "entity_ids"):
        assert getattr(a, field).shape == getattr(b, field).shape and getattr(a, field).dtype == getattr(b, field).dtype
