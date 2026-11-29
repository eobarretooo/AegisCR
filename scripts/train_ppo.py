"""Stage 2: PPO from the BC checkpoint, ClashAI's recipe (pipeline/rl_royale.yaml) on AegisCR's stack.
  python scripts/train_ppo.py --bc runs/bc_v1/bc_policy.pt --demos runs/il_aegis_v1 --out runs/ppo_v1 --device cuda

Per update (ClashAI values in brackets):
- E entries [16] x G matches [4], all in flight with one batched forward; an entry is a league opponent (PFSP over the
  BC anchor, learner snapshots every 10 updates [keep 8], the TacticalComposer, a random bot) on a deck pair drawn
  from the human deck census (P ~ count^0.5, floor 0.5 x mean [league_deck_alpha / floor]) or, with p_drill, one
  Phase 6 drill;
- match leave-one-out advantage, |A| <= 2, terminal outcome only [advantage: match_loo];
- PPO clip 0.2, 2 epochs, minibatch 256, Adam lr 1e-5, grad clip 0.5, slot / tile temperature 0.5, adaptive KL leash
  to BC (beta 0.3 in [0.03, 3], target 0.1), no entropy bonus;
- added from RoyaleBot: a demo-BC loss on human rows (--demo-bc 0 turns it off);
- stops (2 consecutive updates): plays/min outside [0.6, 1.6] x update 0, a head's entropy < 0.5 x update 0, KL > 0.5,
  tile / card collapse; hard stop the same update: pro agreement on held-out human rows (every 5 updates) falls
  3 pp below BC in card or tile, or the gate AUC by 0.05 [hard_card_pp / hard_cell_pp / hard_gate_bal];
- held-out screen every 10 updates: deck pairs and seeds never trained on, the learner on both decks of each pair,
  vs BC and vs the composer, Wilson 95 % -> eval.jsonl.
Outputs: ppo_policy.pt (last weights that passed every check), history.jsonl, eval.jsonl. --resume restarts from it.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

EVAL_SEED0 = 1_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc", required=True)
    ap.add_argument("--demos", required=True, help="IL dataset dir: deck census, pro agreement and demo-BC rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--updates", type=int, default=1000)
    ap.add_argument("--entries", type=int, default=16)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--in-flight", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--p-drill", type=float, default=0.25)
    ap.add_argument("--demo-bc", type=float, default=0.1)
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--proagree-every", type=int, default=5)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-pairs", type=int, default=24)
    ap.add_argument("--proagree-rows", type=int, default=6000)
    ap.add_argument("--max-match-s", type=float, default=300.0)
    ap.add_argument("--lr", type=float, default=1e-5, help="Adam lr (ClashAI 1e-5); raise when KL stays far below kl_target")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="start the actor from OUT/ppo_policy.pt if it exists")
    args = ap.parse_args()

    import numpy as np
    import torch

    from aegiscr.decision.policy_net import EntityAttentionPolicy
    from aegiscr.training.batched_rollout import BatchedPolicy, MatchSpec, loo_rollout, run_matches
    from aegiscr.training.bc_trainer import evaluate as pro_agreement, split
    from aegiscr.training.curriculum import Curriculum
    from aegiscr.training.evaluation import random_agent, wilson
    from aegiscr.training.il_dataset import load
    from aegiscr.training.league_manager import League
    from aegiscr.training.ppo_trainer import PPOConfig, composer_opponent, update
    from aegiscr.training.training_guard import GuardConfig, TrainingGuard
    from phase6_drills import SCENARIOS
    from royalegym import make_env

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    cfg = PPOConfig(lr=args.lr, epochs=2, minibatch=256, clip=0.2, entropy_coef=0.0, kl_target=0.1, beta=0.3,
                    beta_min=0.03, beta_max=3.0, demo_bc_coef=args.demo_bc, critic_burn_in=0, temperature=0.5,
                    max_match_s=args.max_match_s, device=args.device)

    def load_policy(sd):
        m = EntityAttentionPolicy()
        m.load_state_dict(sd)
        return m.to(args.device)

    bc_sd = torch.load(args.bc, map_location="cpu")
    model, anchor = load_policy(bc_sd), load_policy(bc_sd).eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    if args.resume and (out / "ppo_policy.pt").exists():
        # shortcut: optimizer state, league snapshots and guard history restart; persist them if runs get long
        model.load_state_dict(torch.load(out / "ppo_policy.pt", map_location="cpu"))
        print("resumed from", out / "ppo_policy.pt", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    demos = load(args.demos)
    _, val_idx = split(demos["group"], 0.1, 0)  # the BC run's own validation matches
    pa_idx = np.sort(np.random.default_rng(1).choice(val_idx, min(args.proagree_rows, len(val_idx)), replace=False))
    pa0 = pro_agreement(anchor, demos, pa_idx, device=args.device)
    print("pro agreement of BC", json.dumps(pa0), flush=True)

    # deck census: human decks the simulator can load, P ~ count^0.5 with a floor (ClashAI league_deck_alpha / floor)
    codes, counts = np.unique(demos["deck"], return_counts=True)
    names = demos["deck_names"][codes]
    w = counts.astype(float) ** 0.5
    w = np.maximum(w, 0.5 * w.mean())
    deck_p = w / w.sum()
    decks = [str(n).split(",") for n in names]
    eval_rng = np.random.default_rng(EVAL_SEED0)
    eval_pairs = [(decks[eval_rng.choice(len(decks), p=deck_p)], decks[eval_rng.choice(len(decks), p=deck_p)])
                  for _ in range(args.eval_pairs)]

    def env_of(pair):
        return lambda: make_env(deck=[list(pair[0]), list(pair[1])], decision_ms=cfg.decision_ms)

    league = League(max_snapshots=8)
    league.set_anchor("bc", bc_sd)
    league.add("composer", "composer", kind="scripted")
    league.add("random6", "random6", kind="scripted")
    cur = Curriculum(SCENARIOS, lambda: None, decision_ms=cfg.decision_ms, seed=args.seed)
    frozen = {}

    def opponent_factory(entry):
        """() -> a fresh opponent per match (the composer keeps per-match memory); policies are shared + batched."""
        if entry.policy == "composer":
            return composer_opponent
        if entry.policy == "random6":
            return lambda: random_agent(np.random.default_rng(int(rng.integers(1 << 30))), min_elixir=6.0)
        if entry.name not in frozen:
            frozen[entry.name] = BatchedPolicy(load_policy(entry.policy).eval(), cfg.temperature, args.device)
        return lambda: frozen[entry.name]

    def screen(u):
        anchor_opp = BatchedPolicy(anchor, cfg.temperature, args.device)
        res = {"update": u}
        for name, opp in (("bc", lambda: anchor_opp), ("composer", composer_opponent)):
            specs = [MatchSpec(env_of(pair if side == 0 else pair[::-1]), EVAL_SEED0 + k, opp(), name, k)
                     for k, pair in enumerate(eval_pairs) for side in (0, 1)]
            recs = run_matches(specs, model, np.random.default_rng(EVAL_SEED0 + u), cfg.temperature, cfg.max_match_s,
                               args.device, args.in_flight)
            score, plays = sum(r["score"] for r in recs), sum(r["plays"] for r in recs)
            res[name] = {"games": len(recs), "score": score / len(recs), "ci95": list(wilson(score, len(recs))),
                         "plays_per_min": plays / max(sum(r["seconds"] for r in recs) / 60.0, 1e-9),
                         "low_elixir_share": sum(r["low"] for r in recs) / max(plays, 1)}
        with open(out / "eval.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(res) + "\n")
        print("eval", json.dumps(res), flush=True)

    guard, good_sd, ent0, stopped = None, copy.deepcopy(model.state_dict()), None, False
    for u in range(args.updates):
        specs, entry_of = [], {}
        for e in range(args.entries):
            if rng.random() < args.p_drill:
                i = cur.pick()
                mk, opp, name = (lambda i=i: cur.env_for(i)), (lambda: cur.opponent(lambda *a: 0)), f"drill:{SCENARIOS[i].name}"
            else:
                entry = league.sample(rng)
                pair = (decks[rng.choice(len(decks), p=deck_p)], decks[rng.choice(len(decks), p=deck_p)])
                mk, opp, name = env_of(pair), opponent_factory(entry), entry.name
            entry_of[e] = name
            specs += [MatchSpec(mk, int(rng.integers(EVAL_SEED0)), opp(), name, e) for _ in range(args.group)]
        recs = run_matches(specs, model, rng, cfg.temperature, cfg.max_match_s, args.device, args.in_flight)
        for r in recs:
            if r["entry"].startswith("drill:"):
                cur.record(r["env"])
            else:
                league.record(r["entry"], r["score"])
        ro = loo_rollout(recs, adv_clip=2.0, decision_ms=cfg.decision_ms)
        for r in recs:
            r.pop("env")
        stats = update(model, anchor, opt, ro, cfg, u, demos=demos if args.demo_bc > 0 else None, rng=rng)
        ent = {h: stats["ent_" + h] for h in ("act", "slot", "tile")}
        if guard is None:  # update 0's rollout was played by the untouched BC actor: the reference rates
            ent0 = ent
            guard = TrainingGuard(stats["plays_per_min"], GuardConfig(
                plays_per_min_band=(0.6, 1.6), min_entropy={h: 0.5 * v for h, v in ent0.items()}, max_kl=0.5, patience=2))
        tiles = np.bincount([(a - 1) % 576 for a in ro.actions if a > 0], minlength=576)
        # no card-coverage check: decks change per entry, so a card in one entry's deck is ~0.2 % of all plays by
        # construction; forgetting a card shows up in the pro-agreement card stop instead (as in ClashAI)
        v = guard.check(u, stats["plays_per_min"], ent, tiles, np.zeros(0), stats["kl"])
        hard = []
        if (u + 1) % args.proagree_every == 0:
            pa = pro_agreement(model, demos, pa_idx, device=args.device)
            stats["proagree"] = {k: pa[k] for k in ("card_top1", "tile_1t", "act_auc")}
            if pa["card_top1"] < pa0["card_top1"] - 0.03:
                hard.append(f"card agreement {pa['card_top1']:.3f} < BC {pa0['card_top1']:.3f} - 3 pp")
            if pa["tile_1t"] < pa0["tile_1t"] - 0.03:
                hard.append(f"tile agreement {pa['tile_1t']:.3f} < BC {pa0['tile_1t']:.3f} - 3 pp")
            if pa["act_auc"] < pa0["act_auc"] - 0.05:
                hard.append(f"gate AUC {pa['act_auc']:.3f} < BC {pa0['act_auc']:.3f} - 0.05")
        if not v.reasons and not hard:
            good_sd = copy.deepcopy(model.state_dict())
            torch.save(good_sd, out / "ppo_policy.pt")
        row = {"update": u, "entries": entry_of, **stats, "guard": v.reasons + hard,
               "drill_solved": float(np.mean(cur.wins / cur.games))}
        with open(out / "history.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in row if k != "entries"}), flush=True)
        if v.stop or hard:
            stopped = True
            print(f"stop at update {u} ({'hard' if hard else 'guard'}), restored the last good weights: {v.reasons + hard}", flush=True)
            break
        if (u + 1) % args.snapshot_every == 0:
            league.add(f"self{u + 1}", {k: t.detach().cpu().clone() for k, t in model.state_dict().items()})
        if (u + 1) % args.eval_every == 0:
            screen(u + 1)
    torch.save(good_sd, out / "ppo_policy.pt")
    if stopped or (u + 1) % args.eval_every:  # final screen on the last good weights, unless it just ran on them
        model.load_state_dict(good_sd)
        screen(u + 1)


if __name__ == "__main__":
    main()
