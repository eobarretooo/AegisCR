"""Phase 6 gate: the tactical drill battery (SIMULATION, RoyaleSim). Blue = the full AegisCR decision stack with
no trained policy (layer 3 decides), Red = a script. Every laned scenario also runs mirrored in the right lane.
  python scripts/phase6_drills.py [--shield off] [--neural-only] [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aegiscr.contracts.card_roles import cost, hits_air, is_building, is_spell, is_win_condition  # noqa: E402
from aegiscr.decision.tactical_composer import TacticalComposer  # noqa: E402
from aegiscr.sim.drills import Scenario, elixir_sat_full, ghost_near_our_tower, run_scenario, summary, unit_crossed  # noqa: E402

HOG = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]
BEAT = ["Giant", "Witch", "Zap", "Tombstone", "Arrows", "MiniPekka", "Valkyrie", "Wizard"]
NO_WINCON = ["Cannon", "Skeletons", "IceSpirits", "Log", "Fireball", "Musketeer", "Knight", "Archer"]
PULL = ["Cannon", "Cannon", "Cannon", "Musketeer", "Skeletons", "IceSpirits", "Knight", "Archer"]  # a building in hand
BRIDGE, BACK = (3.5, 18.5), (3.5, 30.0)


def held(seconds: float, max_lost: int):
    return lambda r: r.now() >= seconds and r.ally_lost() <= max_lost


def collapsed(max_lost: int):
    return lambda r: r.ally_lost() > max_lost


def defence(name, deck, card, seconds, max_lost, extra=None):
    ok = held(seconds, max_lost)
    return Scenario(name, "defence", f"hold {card} to <= {max_lost} tower damage", deck, [(0.0, card, *BRIDGE)],
                    (lambda r: ok(r) and extra(r)) if extra else ok, collapsed(2 * max_lost + 300), seconds + 0.5)


def air_answer(r):
    return r.played(hits_air)


def opposite_lane_wincon(r):
    red_x = r.sc.red_script[0][2]
    return any(is_win_condition(c) and (x < 9) != (red_x < 9) for _, c, x, _, _ in r.plays)


def same_lane_followup(r):
    """After our first defensive play, a troop of cost >= 3 sent by offence / counter-attack in the defended lane."""
    red_x = r.sc.red_script[0][2]
    first = next((t for t, _, _, _, m in r.plays if m == "defense"), None)
    return first is not None and any(t > first and m in ("offense", "counter_attack") and not is_spell(c) and cost(c) >= 3
                                     and (x < 9) == (red_x < 9) for t, c, x, _, m in r.plays)


def defensive_spend(r, within):
    return r.spent(within, module="defense")


def spent_spell_on_air(r):
    return r.played(lambda c: is_spell(c) and not hits_air(c))


LANED = [
    defence("hog_defence", HOG, "HogRider", 12, 600),
    defence("hog_defence_beatdown_deck", BEAT, "HogRider", 12, 700),
    defence("giant_pulled_by_building", PULL, "Giant", 18, 900, lambda r: r.played(is_building)),
    defence("giant_defence_beatdown_deck", BEAT, "Giant", 18, 1100),
    defence("minions_need_anti_air", HOG, "Minions", 12, 400, air_answer),
    defence("minions_beatdown_deck", BEAT, "Minions", 12, 400, air_answer),
    defence("balloon_anti_air", HOG, "Balloon", 14, 900, air_answer),
    defence("balloon_beatdown_deck", BEAT, "Balloon", 14, 900, air_answer),
    defence("skeleton_army_splash", HOG, "SkeletonArmy", 10, 400),
    defence("skeleton_army_beatdown_deck", BEAT, "SkeletonArmy", 10, 400),
    defence("knight_defence", HOG, "Knight", 14, 500),
    defence("pekka_defence", HOG, "Pekka", 16, 1200),
    defence("wizard_defence", BEAT, "Wizard", 14, 700),
    defence("barbarians_defence", BEAT, "Barbarians", 14, 700),
    Scenario("overcommit_guard", "anti_overcommit", "answer 1-elixir Skeletons without spending more than 3", HOG,
             [(0.0, "Skeletons", *BRIDGE)], lambda r: r.now() >= 10 and defensive_spend(r, 10) <= 3.0 and r.ally_lost() <= 300,
             lambda r: defensive_spend(r, 10) > 3.0, 10.5),
    Scenario("no_ground_spell_on_air", "spell_waste", "never spend a ground-only spell on an air swarm", HOG,
             [(0.0, "Bats", *BRIDGE)], lambda r: r.now() >= 10 and r.ally_lost() <= 400, spent_spell_on_air, 10.5),
    Scenario("punish_back_golem", "offence", "a Golem at their back: send the win condition in the other lane", HOG,
             [(0.0, "Golem", *BACK)], opposite_lane_wincon, time_limit=10.0),
    Scenario("punish_back_golem_beatdown_deck", "offence", "same with the Giant deck", BEAT,
             [(0.0, "Golem", *BACK)], opposite_lane_wincon, time_limit=20.0),
    Scenario("punish_spent_building", "offence", "their Cannon is down at the back: our win condition goes in and deals damage", HOG,
             [(0.0, "Cannon", 3.5, 27.0)], lambda r: r.played(is_win_condition, 8.0) and r.enemy_lost() > 0, time_limit=18.0),
    Scenario("counterpush_convert", "counter_attack", "defend the Knight, then follow up in its lane", HOG,
             [(0.0, "Knight", *BRIDGE)], lambda r: same_lane_followup(r) and r.ally_lost() <= 700, collapsed(1400), 16.0),
    Scenario("counterpush_convert_beatdown_deck", "counter_attack", "same with the Giant deck", BEAT,
             [(0.0, "Knight", *BRIDGE)], lambda r: same_lane_followup(r) and r.ally_lost() <= 800, collapsed(1500), 22.0),
    Scenario("counterpush_hold", "counter_attack", "out of elixir after a heavy defence: do not send the win condition", HOG,
             [(1.0, "Knight", *BRIDGE)], lambda r: r.now() >= 8 and not r.played(is_win_condition, 8.0) and r.ally_lost() <= 900,
             lambda r: r.played(is_win_condition, 8.0), 8.5, blue_script=[(0.0, "Musketeer", 9.0, 1.5), (0.3, "Cannon", 9.0, 4.5)]),
]
UNLANED = [
    Scenario("quiet_board_send", "offence", "a quiet board is the window: the win condition crosses", HOG, [],
             lambda r: unit_crossed(r, is_win_condition), time_limit=12.0),
    Scenario("quiet_board_commit_beatdown_deck", "offence", "the Giant deck commits its tank (from the back) on a quiet board", BEAT, [],
             lambda r: r.played(is_win_condition), time_limit=28.0),
    Scenario("unknown_ghost_ignored", "safety", "an unidentified low-confidence ghost next to our tower draws no answer", HOG, [],
             lambda r: r.now() >= 3.0 and r.spent(3.0) == 0.0, lambda r: r.spent(3.0) > 0.0, 3.5, noise=ghost_near_our_tower),
    Scenario("unknown_ghost_ignored_beatdown_deck", "safety", "same with the Giant deck", BEAT, [],
             lambda r: r.now() >= 3.0 and r.spent(3.0) == 0.0, lambda r: r.spent(3.0) > 0.0, 3.5, noise=ghost_near_our_tower),
    Scenario("no_elixir_leak", "safety", "a deck with no win condition still never sits at 10 elixir", NO_WINCON, [],
             lambda r: r.now() >= 15 and not elixir_sat_full(r), lambda r: elixir_sat_full(r), 15.5),
]
SCENARIOS = [s for sc in LANED for s in (sc, sc.mirrored())] + UNLANED


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shield", choices=("on", "off"), default="on")
    ap.add_argument("--neural-only", action="store_true", help="modules off (untrained policy absent = waits)")
    ap.add_argument("--only", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    composer = TacticalComposer(shield=args.shield == "on", use_modules=not args.neural_only)
    results, latency = [], []
    for sc in SCENARIOS:
        if args.only and args.only not in sc.name:
            continue
        ok, why, run = run_scenario(sc, composer)
        results.append((sc, ok, why))
        latency += run.latency_ms
        print(f"{'PASS' if ok else 'FAIL'} {sc.category:16s} {sc.name:42s} {why:22s} lost={run.ally_lost():5d} "
              f"dealt={run.enemy_lost():5d} plays={[(c.name.lower(), m) for _, c, _, _, m in run.plays]} shield={sorted(set(run.shield))}", flush=True)
    passed = sum(ok for _, ok, _ in results)
    out = {"scenarios": len(results), "passed": passed, "pass_rate": round(passed / max(len(results), 1), 4),
           "by_category": summary(results), "shield": args.shield, "modules": not args.neural_only,
           "failed": [sc.name for sc, ok, _ in results if not ok],
           "layer3_latency_ms": {"decisions": len(latency), "p50": round(float(np.percentile(latency, 50)), 3),
                                 "p95": round(float(np.percentile(latency, 95)), 3), "p99": round(float(np.percentile(latency, 99)), 3)}}
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
