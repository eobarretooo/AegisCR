"""Phase 6: tactical layer — role-driven modules, safety shield, composer audit, no card names in tactical code."""

from __future__ import annotations

import re
import time
from pathlib import Path

import numpy as np
import pytest

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.card_roles import can_hit, hits_air, is_spell, is_win_condition, spell_tower_damage
from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import CanonicalCardID as C, CardSlot, EntityKind, MatchPhase, Team, TowerSlot
from aegiscr.contracts.schemas import BeliefState, EntityState, HandCard, MatchState, TowerState
from aegiscr.decision.counter_attack import CounterAttackModule
from aegiscr.decision.defense import DefenseModule
from aegiscr.decision.legal_mask import N_ACTIONS, WAIT, LegalPlacementMask, decode
from aegiscr.decision.offense import OffenseModule
from aegiscr.decision.safety_shield import SafetyShield
from aegiscr.decision.tactical_composer import TacticalComposer

ROOT = Path(__file__).resolve().parents[1]
TACTICAL = ["aegiscr/decision/" + f for f in ("defense.py", "offense.py", "counter_attack.py", "safety_shield.py",
                                              "tactical_composer.py", "proposals.py")] + ["aegiscr/contracts/card_roles.py", "aegiscr/state/tactical_analyzer.py"]
SLOTS = (CardSlot.SLOT_0, CardSlot.SLOT_1, CardSlot.SLOT_2, CardSlot.SLOT_3)
FULL = LegalPlacementMask.factor(np.ones(N_ACTIONS, bool))


def own_half_mask() -> object:
    flat = np.zeros(N_ACTIONS, bool)
    flat[0] = True
    for s in range(4):
        flat[1 + s * 576: 1 + s * 576 + 15 * 18] = True  # rows 0..14
    return LegalPlacementMask.factor(flat)


def towers(hp: int = 3000, enemy_right: int = 3000) -> tuple:
    out = [TowerState(s, Team.ALLY, hp, 3052) for s in TowerSlot]
    out += [TowerState(TowerSlot.KING, Team.ENEMY, 4824, 4824), TowerState(TowerSlot.LEFT_PRINCESS, Team.ENEMY, 3052, 3052),
            TowerState(TowerSlot.RIGHT_PRINCESS, Team.ENEMY, enemy_right, 3052)]
    return tuple(out)


def state(cards, entities=(), elixir=8.0, **kw) -> MatchState:
    hand = tuple(HandCard(SLOTS[i], c, int(CARD_CATALOG[c].elixir or 0), True) for i, c in enumerate(cards))
    belief = kw.pop("belief", BeliefState(known_opponent_deck=(C.UNKNOWN,) * 8, opponent_elixir_min=5, opponent_elixir_mode=6, opponent_elixir_max=7))
    return MatchState(ally_elixir=elixir, hand=hand, towers=kw.pop("towers", towers()), entities=tuple(entities), belief=belief, **kw)


def unit(eid, card, team, x, y, hp_ratio=1.0, **kw) -> EntityState:
    hp = int(CARD_CATALOG[card].hitpoints_lvl11 or 100)
    return EntityState(eid, card, team, kw.pop("kind", EntityKind.TROOP), TilePoint(x, y), int(hp * hp_ratio), hp, **kw)


def test_tactical_code_names_no_card() -> None:
    """Zero card names outside the catalog: no CanonicalCardID member but UNKNOWN / EMPTY, no card value strings."""
    values = {c.value for c in C} - {C.UNKNOWN.value, C.EMPTY.value}
    for path in TACTICAL:
        text = (ROOT / path).read_text(encoding="utf-8")
        members = set(re.findall(r"\bC(?:anonicalCardID)?\.([A-Z][A-Z0-9_]+)\b", text)) - {"UNKNOWN", "EMPTY"}
        quoted = {v for v in re.findall(r"[\"']([A-Za-z][A-Za-z0-9_.]+)[\"']", text) if v in values}
        assert not members and not quoted, (path, members, quoted)


def test_roles_come_from_attributes() -> None:
    assert is_win_condition(C.HOG_RIDER) and is_win_condition(C.X_BOW) and not is_win_condition(C.INFERNO_TOWER) and not is_win_condition(C.ICE_GOLEM)
    assert all(is_win_condition(c) for c in (C.GRAVEYARD, C.GOBLIN_BARREL, C.MINER, C.GOBLIN_DRILL, C.MORTAR))
    assert not any(is_win_condition(c) for c in (C.CLONE, C.VINES, C.GOBLIN_CURSE, C.FIREBALL))
    assert not can_hit(C.THE_LOG, C.MINIONS) and can_hit(C.ZAP, C.MINIONS) and not hits_air(C.KNIGHT)
    assert is_spell(C.FIREBALL) and 0 < spell_tower_damage(C.ZAP) < spell_tower_damage(C.FIREBALL)


def test_defence_answers_with_a_card_that_can_hit_and_lets_the_tower_take_cheap_pushes() -> None:
    minions = [unit(i, C.MINIONS, Team.ENEMY, 3.5 + 0.3 * i, 12.0) for i in range(3)]
    props = DefenseModule().propose(state([C.KNIGHT, C.THE_LOG, C.MUSKETEER, C.ICE_SPIRIT], minions), own_half_mask())
    used = {state([C.KNIGHT, C.THE_LOG, C.MUSKETEER, C.ICE_SPIRIT]).hand[p.slot].card_id for p in props if p.slot is not None}
    assert C.MUSKETEER in used and C.KNIGHT not in used and C.THE_LOG not in used
    skel = [unit(i, C.SKELETONS, Team.ENEMY, 3.5, 12.0 + 0.2 * i) for i in range(3)]
    tower_job = DefenseModule().propose(state([C.KNIGHT, C.MUSKETEER], skel), own_half_mask())
    assert len(tower_job) == 1 and tower_job[0].slot is None and "tower handles" in tower_job[0].reason


def test_building_pull_lands_in_the_measured_double_cover_zone() -> None:
    giant = [unit(1, C.GIANT, Team.ENEMY, 3.5, 17.0)]
    props = DefenseModule().propose(state([C.CANNON, C.KNIGHT], giant), own_half_mask())
    pull = [p for p in props if p.slot == 0]
    assert pull and pull[0].tx in (8, 9)
    x, y = pull[0].tx + 0.5, pull[0].ty + 0.5
    assert all(np.hypot(x - tx, y - 6.5) <= 7.5 for tx in (3.5, 14.5))  # both princess towers reach it


def test_offence_plays_siege_and_delivery_win_conditions() -> None:
    siege = [p for p in OffenseModule().propose(state([C.X_BOW], elixir=9.0), FULL) if p.slot == 0]
    assert siege and siege[0].ty == 14  # the front row of our half, where it outranges the tower
    miner = [p for p in OffenseModule().propose(state([C.MINER], elixir=9.0), FULL) if p.slot == 0]
    assert miner and miner[0].ty >= 24  # straight onto their princess tower


def test_finisher_and_anti_overkill() -> None:
    low = towers(enemy_right=100)
    late = state([C.FIREBALL, C.KNIGHT], towers=low, phase=MatchPhase.DOUBLE_ELIXIR)
    fin = [p for p in OffenseModule().propose(late, FULL) if "finishes" in p.reason]
    assert fin and abs(fin[0].tx + 0.5 - 14.5) <= 1.5 and fin[0].bonus >= 6.0
    on_tower = [unit(9, C.PEKKA, Team.ALLY, 14.5, 24.0)]
    assert not [p for p in OffenseModule().propose(state([C.FIREBALL], on_tower, towers=low), FULL) if "finishes" in p.reason]


def test_counter_attack_converts_or_holds() -> None:
    module = CounterAttackModule()
    attack = state([C.HOG_RIDER], [unit(1, C.KNIGHT, Team.ENEMY, 3.5, 12.0)], match_time_s=10.0)
    module.propose(attack, own_half_mask())  # the lane is attacked at t = 10
    survivors = [unit(2, C.VALKYRIE, Team.ALLY, 3.5, 10.0, 0.8)]
    convert = module.propose(state([C.HOG_RIDER], survivors, elixir=7.0, match_time_s=13.0), own_half_mask())
    assert convert and convert[0].slot == 0 and convert[0].reason.startswith("convert")
    rich = BeliefState(known_opponent_deck=(C.UNKNOWN,) * 8, opponent_elixir_min=9, opponent_elixir_mode=10, opponent_elixir_max=10)
    hold = module.propose(state([C.HOG_RIDER], [unit(3, C.KNIGHT, Team.ALLY, 3.5, 10.0)],
                                elixir=2.0, belief=rich, match_time_s=14.0), own_half_mask())
    assert hold and hold[0].slot is None and hold[0].reason.startswith("hold")
    assert CounterAttackModule().propose(state([C.HOG_RIDER], survivors, match_time_s=13.0), own_half_mask()) == []  # no defence seen


def test_shield_vetoes_and_ablation() -> None:
    shield = SafetyShield()
    s = state([C.FIREBALL, C.KNIGHT])
    assert shield.veto(s, FULL, 0, 9, 10, ()).startswith("spell_hits_nothing")
    ghost = EntityState(77, C.UNKNOWN, Team.ENEMY, EntityKind.TROOP, TilePoint(4.5, 9.5), 1, 1, is_uncertain=True)
    assert shield.veto(state([C.KNIGHT], [ghost]), FULL, 0, 4, 8, (77,)).startswith("unknown_low_confidence")
    assert shield.leak_play(state([C.FIREBALL, C.KNIGHT], elixir=10.0), own_half_mask())[0] == 1
    # modules off isolate the shield: only the leak guard can turn this wait into a play
    off = TacticalComposer(shield=False, use_modules=False).decide(state([C.FIREBALL, C.KNIGHT], elixir=10.0), own_half_mask())
    on = TacticalComposer(shield=True, use_modules=False).decide(state([C.FIREBALL, C.KNIGHT], elixir=10.0), own_half_mask())
    assert off.action == WAIT and any(e.kind == "elixir_leak" and not e.applied for e in off.shield_events)
    assert on.action != WAIT and decode(on.action)[0] == 1 and on.contributions[-1][0] == "shield"


def test_composer_latency_under_two_ms() -> None:
    crowd = [unit(i, C.SKELETONS if i % 2 else C.KNIGHT, Team.ENEMY if i % 3 else Team.ALLY, (i * 1.7) % 18, (i * 2.3) % 32) for i in range(64)]
    s = state([C.HOG_RIDER, C.MUSKETEER, C.FIREBALL, C.CANNON], crowd)
    comp, mask = TacticalComposer(), own_half_mask()
    for _ in range(20):
        comp.decide(s, mask)
    lat = []
    for _ in range(300):
        t0 = time.perf_counter()
        comp.decide(s, mask)
        lat.append((time.perf_counter() - t0) * 1000.0)
    assert np.percentile(lat, 95) <= 2.0


def test_drill_subset_runs_on_the_simulator() -> None:
    pytest.importorskip("royalegym")
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from phase6_drills import SCENARIOS

    from aegiscr.sim.drills import run_scenario

    picked = [s for s in SCENARIOS if s.name in ("hog_defence", "minions_need_anti_air@right", "unknown_ghost_ignored")]
    assert len(picked) == 3 and all(run_scenario(s)[0] for s in picked)
