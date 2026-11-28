"""Phase 5 gates for EntityAttentionPolicy on real simulator states (both seats, random decks, random play):
hand-permutation equivariance, PyTorch <-> ONNX parity, vocabulary growth, parameter count and ONNX CPU latency
(batch 1, 64 entities, CPUExecutionProvider). The policy is untrained: these gates are about the architecture.
  python scripts/phase5_policy_eval.py --states 300
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from aegiscr.contracts.schemas import MatchState  # noqa: E402
from aegiscr.decision.features import build_policy_input  # noqa: E402
from aegiscr.decision.legal_mask import LegalPlacementMask  # noqa: E402
from aegiscr.decision.onnx_policy import OnnxPolicyRunner, export_onnx  # noqa: E402
from aegiscr.decision.policy_net import EntityAttentionPolicy, parameter_count, to_tensors  # noqa: E402
from aegiscr.decision.strategic_context import StrategicModeContext  # noqa: E402
from aegiscr.state.assembler import MAX_ENTITIES  # noqa: E402

HAND = ("hand_cards", "hand_forms", "hand_feats", "slot_mask", "tile_mask")
PERMS = [list(p) for p in itertools.permutations(range(4)) if list(p) != [0, 1, 2, 3]]


def sim_batches(n: int, seed: int):
    from royalegym import make_env

    from aegiscr.sim.observation import observers

    rng = np.random.default_rng(seed)
    playable = [c.name for c in make_env(deck=["Knight"] * 8).engine.cards() if c.elixir]
    ctx, out, match = StrategicModeContext(), [], 0
    while len(out) < n:
        env = make_env(deck=[list(rng.choice(playable, 8, replace=False)) for _ in range(2)], decision_ms=100)
        env.reset(seed=seed + match)
        match += 1
        obs, step = observers(env), 0
        while env.agents and len(out) < n:
            states = [o.observe() for o in obs]
            if step % 25 == 0 and step > 0:
                for team, agent in enumerate(("blue", "red")):
                    fm = LegalPlacementMask.factor(LegalPlacementMask.from_env(env, agent))
                    x = build_policy_input(states[team], ctx.evaluate(states[team])).batched()
                    x["slot_mask"], x["tile_mask"] = fm.slot[None], fm.tile[None]
                    out.append((states[team], x))
            acts = {}
            for agent in env.agents:
                legal = np.flatnonzero(env.action_masks(agent))
                legal = legal[legal != 0]
                acts[agent] = int(rng.choice(legal)) if len(legal) and rng.random() < 0.04 else 0
            env.step(acts)
            step += 1
    return out[:n]


def stress_64(state: MatchState, x: dict) -> dict:
    """The same state with its entity list repeated up to 64 rows: the worst-case token count."""
    ents = (list(state.entities) * MAX_ENTITIES)[:MAX_ENTITIES] if state.entities else []
    from dataclasses import replace
    big = replace(state, entities=tuple(replace(e, entity_id=i + 1) for i, e in enumerate(ents)))
    y = build_policy_input(big, StrategicModeContext().evaluate(big)).batched()
    y["slot_mask"], y["tile_mask"] = x["slot_mask"], x["tile_mask"]
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=int, default=300)
    ap.add_argument("--seed", type=int, default=9000)
    ap.add_argument("--latency-runs", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    model = EntityAttentionPolicy().eval()
    batches = sim_batches(args.states, args.seed)
    rng = np.random.default_rng(args.seed)
    eq_slot = eq_tile = eq_inv = parity = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        path = export_onnx(model, Path(tmp) / "policy.onnx", to_tensors(batches[0][1]))
        runner = OnnxPolicyRunner(path, threads=args.threads)
        for _, x in batches:
            with torch.no_grad():
                ref = model(**to_tensors(x))
                for perm in (PERMS[i] for i in rng.choice(len(PERMS), 3, replace=False)):
                    px = dict(x)
                    for k in HAND:
                        px[k] = x[k][:, perm]
                    got = model(**to_tensors(px))
                    eq_slot = max(eq_slot, float((got["slot_logits"] - ref["slot_logits"][:, perm]).abs().max()))
                    eq_tile = max(eq_tile, float((got["tile_logits"] - ref["tile_logits"][:, perm]).abs().max()))
                    eq_inv = max(eq_inv, max(float((got[k] - ref[k]).abs().max()) for k in ("act_logits", "value", "value_logits", "aux")))
            onnx_out = runner.run(x)
            parity = max(parity, max(float(np.abs(onnx_out[k] - ref[k].numpy()).max()) for k in onnx_out))

        worst = stress_64(*batches[len(batches) // 2])
        assert int(worst["entity_mask"].sum()) == MAX_ENTITIES
        for _ in range(50):
            runner.run(worst)
        lat = []
        for _ in range(args.latency_runs):
            t0 = time.perf_counter()
            runner.run(worst)
            lat.append((time.perf_counter() - t0) * 1000.0)

    with torch.no_grad():
        before = [model(**to_tensors(x)) for _, x in batches[:50]]
        model.grow_vocab(8)
        after = [model(**to_tensors(x)) for _, x in batches[:50]]
    grown = max(float((a[k] - b[k]).abs().max()) for a, b in zip(after, before) for k in b)
    pct = lambda q: round(float(np.percentile(lat, q)), 3)  # noqa: E731
    out = {
        "states": len(batches), "parameters": parameter_count(model) - 8 * model.d,
        "equivariance_max_diff": {"slot": eq_slot, "tile": eq_tile, "act_value_aux": eq_inv},
        "onnx_parity_max_abs_diff": parity, "grown_rows_max_diff": grown,
        "onnx_latency_ms_64_entities": {"threads": args.threads, "runs": len(lat), "p50": pct(50), "p95": pct(95), "p99": pct(99)},
    }
    print(json.dumps(out, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
