"""Phase 4 gate: kinematic prediction error and per-step latency of the state + adaptation layer on RoyaleSim matches.

Kinematics: for every visible enemy troop, predict its position 1.1 s ahead (catalog lane walk, and measured
velocity from the last 0.3 s) and compare with where the engine really put it; baseline = "stays where it is".
Latency: one full step (belief, ledger, kinematics, tactical analysis, opponent profile, assembler) per sample,
measured with perf_counter, on the real recorded entity stream and on a 64-entity stress board (SIMULATION).
  python scripts/phase4_state_eval.py --matches 20
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aegiscr.adaptation import OpponentProfiler  # noqa: E402
from aegiscr.contracts.geometry import TilePoint  # noqa: E402
from aegiscr.contracts.primitives import EntityKind, Team  # noqa: E402
from aegiscr.contracts.schemas import EntityState  # noqa: E402
from aegiscr.sim.recorder import record_match  # noqa: E402
from aegiscr.state.assembler import StateAssembler  # noqa: E402
from aegiscr.state.kinematic_predictor import KinematicPredictor, predict_position  # noqa: E402
from aegiscr.state.match_state import MatchStateManager  # noqa: E402
from aegiscr.state.tactical_analyzer import analyze  # noqa: E402

HORIZON_S = 1.1
VEL_WINDOW_S = 0.3


def kinematics(match, dt: float) -> dict:
    ahead, back = round(HORIZON_S / dt), round(VEL_WINDOW_S / dt)
    pos = [{e.entity_id: e for e in s.visible_enemies if e.kind == EntityKind.TROOP} for s in match.steps]
    err = {"static": [], "lane_walk": [], "measured_velocity": []}
    for i in range(back, len(pos) - ahead):
        for uid, e in pos[i].items():
            fut, past = pos[i + ahead].get(uid), pos[i - back].get(uid)
            if fut is None or past is None:
                continue
            truth = np.array([fut.position.x, fut.position.y])
            vel = ((e.position.x - past.position.x) / VEL_WINDOW_S, (e.position.y - past.position.y) / VEL_WINDOW_S)
            for name, p in (
                ("static", e.position),
                ("lane_walk", predict_position(e, HORIZON_S)),
                ("measured_velocity", predict_position(dataclasses.replace(e, velocity=vel), HORIZON_S)),
            ):
                err[name].append(float(np.hypot(*(np.array([p.x, p.y]) - truth))))
    return err


def stress_board(step_entities):
    extra = [EntityState(9_000_000 + k, e.card_id, Team.ALLY if k % 2 else Team.ENEMY, e.kind,
                         TilePoint((e.position.x + k) % 18, (e.position.y + 3 * k) % 32), e.hp, e.max_hp)
             for k, e in enumerate((step_entities * 64)[:64])] if step_entities else []
    return extra[:64]


def latency(match, stress: bool) -> list:
    msm, prof, asm, kin = MatchStateManager(), OpponentProfiler(), StateAssembler(), KinematicPredictor()
    out = []
    for step in match.steps:
        ents = stress_board(step.visible_enemies) if stress else step.visible_enemies
        t0 = time.perf_counter()
        msm.update_time_and_phase(step.time_s, max(0.0, 180.0 - step.time_s))
        before = len(msm.belief_tracker.plays)
        state = msm.step(ents, step.time_s)
        kin.predict(state.entities)
        analyze(state)
        for _, card in msm.belief_tracker.plays[before:]:
            prof.observe_enemy_play(card, 9.0, step.time_s)  # shortcut: lane x not tracked per play here, latency only
        prof.profile(step.time_s)
        asm.assemble(state)
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=20)
    ap.add_argument("--seed-offset", type=int, default=5000)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    err = {"static": [], "lane_walk": [], "measured_velocity": []}
    lat, lat_stress = [], []
    for k in range(args.matches):
        m = record_match(args.seed_offset + k)
        dt = m.steps[1].time_s - m.steps[0].time_s
        for name, v in kinematics(m, dt).items():
            err[name] += v
        lat += latency(m, stress=False)
        lat_stress += latency(m, stress=True)
    pct = lambda v, q: round(float(np.percentile(v, q)), 3)  # noqa: E731
    out = {
        "matches": args.matches,
        "kinematics_samples": len(err["static"]),
        "kinematics_1p1s": {n: {"mean_tiles": round(float(np.mean(v)), 3), "p90_tiles": pct(v, 90)} for n, v in err.items()},
        "latency_ms": {"steps": len(lat), "p50": pct(lat, 50), "p95": pct(lat, 95), "p99": pct(lat, 99)},
        "latency_ms_64_entities": {"steps": len(lat_stress), "p50": pct(lat_stress, 50), "p95": pct(lat_stress, 95), "p99": pct(lat_stress, 99)},
    }
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
