"""Which brain plays best? Paired simulator matches of each candidate against BC alone (SIMULATION).
  python scripts/brain_ablation.py --model runs/bc_policy.onnx --candidate hybrid --pairs 16
Candidates (all through the same live decision path, LiveAgent / TacticalComposer on the MatchState):
  bc         the BC policy sampled as in training (the Phase 9 live agent)
  composer   the Phase 6 tactical layer alone
  hybrid     the Phase 6 composer scoring the BC policy's top plays plus its modules' bonuses (argmax)
  defense    BC, except that a defence proposal for a real threat (bonus >= --defense-bonus) is taken at once
Deck pairs are drawn from the human census of the IL dataset with the PPO screen's held-out seed, each pair played
from both sides, Wilson 95 %.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_agent(name: str, runner, defense_bonus: float, seed: int):
    from aegiscr.decision.decoder import WAIT  # noqa: F401
    from aegiscr.decision.features import build_policy_input
    from aegiscr.decision.legal_mask import LegalPlacementMask
    from aegiscr.decision.strategic_context import StrategicModeContext
    from aegiscr.decision.tactical_composer import TacticalComposer
    from aegiscr.live.agent import LiveAgent

    live = LiveAgent(runner, seed=seed)
    comp = TacticalComposer(use_modules=name != "bc")
    ctx = StrategicModeContext()

    def policy_out(state, fm):
        x = build_policy_input(state, ctx.evaluate(state)).batched()
        x["slot_mask"], x["tile_mask"] = fm.slot[None], fm.tile[None]
        return runner.run(x)

    def act(env, state, flat):
        fm = LegalPlacementMask.factor(flat)
        if name == "bc":
            a = live.decide(state, 0.0).action
        elif name == "composer":
            a = comp.decide(state, fm).action
        elif name == "hybrid":
            a = comp.decide(state, fm, policy_outputs=policy_out(state, fm)).action
        else:  # defense-first
            d = comp.decide(state, fm)
            top = max(d.contributions, key=lambda c: c[1]) if d.contributions else None
            a = d.action if (d.slot is not None and top and top[0] == "defense" and top[1] >= defense_bonus) \
                else live.decide(state, 0.0).action
        return a if flat[a] else 0
    return act


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="runs/bc_policy.onnx")
    ap.add_argument("--data", default="runs/il_aegis_v1")
    ap.add_argument("--candidate", required=True, choices=["bc", "composer", "hybrid", "defense"])
    ap.add_argument("--opponent", default="bc")
    ap.add_argument("--opponent-model", default=None, help="the opponent's .onnx (default: --model), e.g. PPO vs BC")
    ap.add_argument("--pairs", type=int, default=16)
    ap.add_argument("--defense-bonus", type=float, default=2.5)
    ap.add_argument("--out", default="runs/brain_ablation.jsonl")
    args = ap.parse_args()

    from royalegym import make_env

    from aegiscr.decision.onnx_policy import OnnxPolicyRunner
    from aegiscr.training.evaluation import play_match, wilson
    from aegiscr.training.il_dataset import load

    data = load(args.data)
    codes, counts = np.unique(data["deck"], return_counts=True)
    names = data["deck_names"][codes]
    del data
    w = np.maximum(counts ** 0.5, 0.5 * (counts ** 0.5).mean())
    p = w / w.sum()
    rng = np.random.default_rng(1_000_000)  # the PPO screen's held-out deck pairs
    pairs = [(str(names[rng.choice(len(names), p=p)]).split(","), str(names[rng.choice(len(names), p=p)]).split(","))
             for _ in range(args.pairs)]
    runner = OnnxPolicyRunner(args.model, threads=2)
    opp_runner = OnnxPolicyRunner(args.opponent_model, threads=2) if args.opponent_model else runner
    score, n, plays, low, minutes = 0.0, 0, 0, 0, 0.0
    for k, (da, db) in enumerate(pairs):
        for side in (0, 1):
            a = make_agent(args.candidate, runner, args.defense_bonus, k)
            b = make_agent(args.opponent, opp_runner, args.defense_bonus, k + 7)
            decks = [da, db] if side == 0 else [db, da]
            r = play_match(lambda: make_env(deck=decks, decision_ms=250), (a, b) if side == 0 else (b, a), 1_000_000 + k)
            s = r["score"] if side == 0 else 1.0 - r["score"]
            score, n = score + s, n + 1
            plays, low, minutes = plays + r["plays"][side], low + r["low"][side], minutes + r["seconds"] / 60
            print(f"pair {k} side {side}: {s}", flush=True)
    res = {"candidate": args.candidate, "opponent": args.opponent, "games": n, "score": score / n,
           "ci95": list(wilson(score, n)), "plays_per_min": plays / max(minutes, 1e-9), "low_elixir_share": low / max(plays, 1)}
    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    main()
