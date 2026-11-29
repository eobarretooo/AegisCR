"""Phase 5 gate: LegalPlacementMask against engine.check_deploy, exhaustive over all 2304 plays per state.

Random decks (8 random playable cards each, a new deck every match) and random legal play on both sides; every
``--every`` decision steps both seats are graded until ``--states`` (state, seat) samples are done (SIMULATION).
  python scripts/phase5_mask_eval.py --states 10000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aegiscr.decision.legal_mask import LegalPlacementMask, decode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=10000)
    ap.add_argument("--every", type=int, default=7)
    ap.add_argument("--seed", type=int, default=7000)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    from royalegym import make_env
    from royalegym.action import mask_disagreements

    rng = np.random.default_rng(args.seed)
    probe = make_env(deck=["Knight"] * 8)
    playable = [c.name for c in probe.engine.cards() if c.elixir]
    graded, legal_total, decks, bad = 0, 0, set(), []
    by_status = Counter()
    match = 0
    while graded < args.states:
        deck_b, deck_r = (list(rng.choice(playable, size=8, replace=False)) for _ in range(2))
        decks.update((tuple(sorted(deck_b)), tuple(sorted(deck_r))))
        env = make_env(deck=[deck_b, deck_r], decision_ms=100)
        env.reset(seed=args.seed + match)
        match += 1
        step = 0
        while env.agents and graded < args.states:
            if step % args.every == 0:
                st = env.engine.state()
                for team, agent in enumerate(("blue", "red")):
                    flat = LegalPlacementMask.from_env(env, agent)
                    legal_total += int(flat[1:].sum())
                    for action, mask_v, status in mask_disagreements(env.engine, env.action_parser, st, team):
                        by_status[status] += 1
                        if len(bad) < 20:
                            bad.append({"match": match, "tick": int(st.tick), "team": team, "play": decode(action), "mask": mask_v, "engine_status": status})
                    graded += 1
            actions = {}
            for agent in env.agents:
                legal = np.flatnonzero(env.action_masks(agent))
                legal = legal[legal != 0]
                actions[agent] = int(rng.choice(legal)) if len(legal) and rng.random() < 0.03 else 0
            env.step(actions)
            step += 1
    total = sum(by_status.values())
    out = {
        "graded_states": graded, "matches": match, "distinct_decks": len(decks), "plays_checked": graded * 2304,
        "legal_plays_offered": legal_total, "disagreements": total,
        "divergence_rate": total / (graded * 2304), "by_engine_status": dict(by_status), "examples": bad,
    }
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
