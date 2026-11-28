"""Phase 4 gate: opponent-elixir MAE and spawner double counting of BeliefTracker on recorded RoyaleSim matches.

Ground truth = the engine's real red elixir and accepted red plays (SIMULATION). Clean = exactly the visible red
bodies; noisy = the VisionNoise model (misses, unknown / wrong labels, id switches, late first sightings).
  python scripts/phase4_belief_eval.py --matches 200
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aegiscr.contracts.primitives import CanonicalCardID  # noqa: E402
from aegiscr.sim.recorder import VisionNoise, degrade, record_match  # noqa: E402
from aegiscr.state.belief_tracker import BeliefTracker  # noqa: E402

SPAWNERS = {
    CanonicalCardID.WITCH, CanonicalCardID.GOLEM, CanonicalCardID.GOBLIN_HUT, CanonicalCardID.GRAVEYARD,
    CanonicalCardID.SKELETON_BARREL, CanonicalCardID.TOMBSTONE, CanonicalCardID.NIGHT_WITCH,
    CanonicalCardID.BARBARIAN_HUT, CanonicalCardID.FURNACE, CanonicalCardID.LAVA_HOUND, CanonicalCardID.ELIXIR_GOLEM,
}


def run(match, observed=None):
    bt = BeliefTracker(start_elixir=6.0)
    errs, charged = [], Counter()
    for i, step in enumerate(match.steps):
        bt.update_time(step.time_s, step.phase)
        for c in bt.register_opponent_entities(observed[i] if observed is not None else step.visible_enemies, step.time_s):
            charged[c] += 1
        errs.append(abs(bt.belief_state.opponent_elixir_mode - step.true_enemy_elixir))
    true = Counter(c for s in match.steps for c in s.enemy_plays)
    return errs, charged, true, bt.rebases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", type=int, default=200)
    ap.add_argument("--seed-offset", type=int, default=1000)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = {}
    for mode in ("clean", "noisy"):
        all_err, sp_true, sp_over, plays_true, plays_charged, rebases = [], 0, 0, 0, 0, 0
        for k in range(args.matches):
            seed = args.seed_offset + k
            m = record_match(seed)
            obs = degrade(m, VisionNoise(), seed) if mode == "noisy" else None
            errs, charged, true, rb = run(m, obs)
            all_err += errs
            rebases += rb
            plays_true += sum(true.values())
            plays_charged += sum(charged.values())
            for card in SPAWNERS:
                if true[card]:
                    sp_true += true[card]
                    sp_over += max(0, charged[card] - true[card])
        out[mode] = {
            "matches": args.matches, "steps": len(all_err),
            "elixir_mae": round(float(np.mean(all_err)), 3), "elixir_p90_abs_err": round(float(np.percentile(all_err, 90)), 3),
            "plays_true": plays_true, "plays_charged": plays_charged, "rebases": rebases,
            "spawner_plays": sp_true, "spawner_double_count_rate": round(sp_over / sp_true, 4) if sp_true else None,
        }
        print(mode, json.dumps(out[mode]), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
