"""Stage 2: PPO from the BC checkpoint, PFSP league + drill curriculum, TrainingGuard with rollback, paired evaluation.
  python scripts/train_ppo.py --bc runs/bc_v1/bc_policy.pt --out runs/ppo_v1 --updates 200 --device cuda
Every update: collect -> update -> guard (stop + restore the last good weights if a collapse persists).
Every --eval-every updates: paired held-out evaluation (seeds >= 1_000_000, never used in training) vs the BC anchor
and the TacticalComposer, appended to eval.jsonl. Writes ppo_policy.pt (last good) and history.jsonl.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DECK = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]
EVAL_SEED0 = 1_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=200)
    ap.add_argument("--rollout-steps", type=int, default=2048)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--p-drill", type=float, default=0.3)
    ap.add_argument("--demos", default=None, help="IL dataset dir for the demo-BC loss (recommended)")
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-seeds", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="start the actor from OUT/ppo_policy.pt if it exists")
    args = ap.parse_args()

    import numpy as np
    import torch

    from aegiscr.decision.policy_net import EntityAttentionPolicy
    from aegiscr.training.curriculum import Curriculum
    from aegiscr.training.evaluation import paired, random_agent
    from aegiscr.training.league_manager import League
    from aegiscr.training.ppo_trainer import PPOConfig, collect, composer_opponent, policy_opponent, update
    from aegiscr.training.training_guard import TrainingGuard
    from phase6_drills import SCENARIOS
    from royalegym import make_env

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cfg = PPOConfig(rollout_steps=args.rollout_steps, device=args.device)

    def load_policy(sd):
        m = EntityAttentionPolicy()
        m.load_state_dict(sd)
        return m.to(args.device)

    bc_sd = torch.load(args.bc, map_location="cpu")
    model, anchor = load_policy(bc_sd), load_policy(bc_sd).eval()
    if args.resume and (out / "ppo_policy.pt").exists():
        # shortcut: optimizer state, league snapshots and guard history restart; persist them if runs get long
        model.load_state_dict(torch.load(out / "ppo_policy.pt", map_location="cpu"))
        print("resumed from", out / "ppo_policy.pt", flush=True)
    for p in anchor.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    demos = None
    if args.demos:
        from aegiscr.training.il_dataset import load

        demos = load(args.demos)

    league = League()
    league.set_anchor("bc", bc_sd)
    league.add("composer", composer_opponent(), kind="scripted")
    league.add("random6", random_agent(np.random.default_rng(args.seed + 1), min_elixir=6.0), kind="scripted")
    cur = Curriculum(SCENARIOS, lambda: [DECK, DECK], p_drill=args.p_drill, decision_ms=cfg.decision_ms, seed=args.seed)

    def as_agent(entry):
        if entry.kind == "scripted":
            return entry.policy
        return policy_opponent(load_policy(entry.policy).eval(), np.random.default_rng(int(rng.integers(1 << 30))), args.device)

    def evaluate(u):
        me = policy_opponent(model.eval(), np.random.default_rng(u), args.device)
        seeds = range(EVAL_SEED0, EVAL_SEED0 + args.eval_seeds)
        env = lambda seat: make_env(deck=[DECK, DECK], decision_ms=cfg.decision_ms)  # noqa: E731
        res = {"update": u}
        for name, opp in (("bc", policy_opponent(anchor, np.random.default_rng(u + 1), args.device)), ("composer", composer_opponent())):
            res[name] = paired(env, me, opp, seeds, cfg.max_match_s)
        with open(out / "eval.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        print("eval", json.dumps(res), flush=True)

    guard, good_sd = None, copy.deepcopy(model.state_dict())
    for u in range(args.updates):
        entry = league.sample(rng)
        ro = collect(cur.make_env, model, cur.opponent(as_agent(entry)), cfg, rng, on_end=cur.record)
        for r in ro.results:
            league.record(entry.name, r)
        stats = update(model, anchor, opt, ro, cfg, u, demos=demos, rng=rng)
        if guard is None:  # update 0 is critic burn-in: the actor is still exactly BC, so this is the anchor's rate
            guard = TrainingGuard(stats["plays_per_min"])
        counts = Counter(ro.cards)
        tiles = np.bincount([(a - 1) % 576 for a in ro.actions if a > 0], minlength=576)
        v = guard.check(u, stats["plays_per_min"], {h: stats["ent_" + h] for h in ("act", "slot", "tile")}, tiles,
                        np.array([counts.get(c, 0) for c in dict.fromkeys(DECK)]) if counts else np.zeros(0), stats["kl"])
        if not v.reasons:
            good_sd = copy.deepcopy(model.state_dict())
            torch.save(good_sd, out / "ppo_policy.pt")
        row = {"update": u, "opponent": entry.name, **stats, "guard": v.reasons}
        with open(out / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if v.stop:
            model.load_state_dict(good_sd)
            print(f"guard stop at update {u}, restored update {v.rollback_to}: {v.reasons}", flush=True)
            break
        if (u + 1) % args.snapshot_every == 0:
            league.add(f"self{u + 1}", copy.deepcopy({k: t.cpu() for k, t in model.state_dict().items()}))
        if (u + 1) % args.eval_every == 0:
            evaluate(u + 1)
    torch.save(good_sd, out / "ppo_policy.pt")
    evaluate(u + 1)  # final, on the restored last-good weights


if __name__ == "__main__":
    main()
