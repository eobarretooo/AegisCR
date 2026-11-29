"""ClashAI-style rollouts: E league entries x G matches each, all in flight at once, one batched forward per round.

As in ClashAI's rl_royale (E entries, G rollouts per entry, `in_flight` matches sharing a forward): the simulator
steps at ~1,400 decisions/s on one core, so a batch-of-1 forward per decision was the bottleneck, not the engine.
Every match is played to its end (or the drill's time limit) and scored 1 / 0.5 / 0 for the learner (Blue); the
advantage is ClashAI's match leave-one-out: A = r - mean(r of the other G-1 matches of the same entry), r = 2 score - 1,
clipped to |A| <= adv_clip, shared by every decision of the match (no critic, no shaping).
A drill episode scores 1 when Blue lost no more tower HP than Red over the drill.
Slot and tile heads sample at temperature T (ClashAI's T = 0.5); the play / wait gate keeps T = 1 so the BC
anchor's calibrated play rate (~4 % of 250 ms decisions, like the humans) is not squashed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from aegiscr.decision.features import build_policy_input
from aegiscr.decision.legal_mask import TILES_PER_SLOT, LegalPlacementMask
from aegiscr.decision.strategic_context import StrategicModeContext
from aegiscr.training.ppo_trainer import Rollout, sample_action


def temper(out: dict, t: float) -> dict:
    """Slot and tile logits at temperature t (masked entries stay masked); the gate is untouched."""
    if t == 1.0:
        return out
    return {**out, "slot_logits": out["slot_logits"] / t, "tile_logits": out["tile_logits"] / t}


@dataclass
class MatchSpec:
    make_env: Callable  # () -> env (decks set)
    seed: int
    opponent: object  # callable(env, state, flat) -> action, or a BatchedPolicy (batched with others sharing it)
    entry: str  # league entry name
    group: int  # LOO group: the G matches of one entry


@dataclass
class BatchedPolicy:
    """A frozen policy opponent; every match playing against the same instance shares one forward."""
    model: object
    temperature: float = 0.5
    device: str = "cpu"


@dataclass
class _Live:
    spec: MatchSpec
    env: object
    seats: list
    rec: dict = field(default_factory=lambda: {"inputs": [], "actions": [], "logp": [], "cards": [], "low": 0})
    plays: int = 0
    hp0: Optional[list] = None


def _inputs(state, ctx, flat):
    fm = LegalPlacementMask.factor(flat)
    x = build_policy_input(state, ctx.evaluate(state)).batched()
    x["slot_mask"], x["tile_mask"] = fm.slot[None], fm.tile[None]
    return x


def _forward(model, xs: List[dict], device: str, t: float):
    import torch

    from aegiscr.decision.policy_net import to_tensors

    batch = {k: np.concatenate([x[k] for x in xs]) for k in xs[0]}
    with torch.no_grad():
        out = model(**{k: v.to(device) for k, v in to_tensors(batch).items()})
    return temper({k: v.float().cpu() for k, v in out.items()}, t)


def _row(out, i):
    return {k: v[i:i + 1] for k, v in out.items()}


def _now(env) -> float:
    st = env.engine.state()
    return st.tick * st.tick_ms / 1000.0


def _score(lv: _Live) -> float:
    st = lv.env.engine.state()
    if getattr(lv.env, "_aegis_drill", None) is not None:
        hp0 = lv.hp0 or [list(p.tower_hp) for p in st.players]
        lost = [sum(hp0[t]) - sum(st.players[t].tower_hp) for t in (0, 1)]
        return float(lost[0] <= lost[1])
    w = getattr(st, "winner", None)
    return 0.5 if w is None or w < 0 else float(w == 0)


def run_matches(specs: List[MatchSpec], model, rng: np.random.Generator, temperature: float = 0.5,
                max_match_s: float = 300.0, device: str = "cpu", in_flight: int = 32) -> List[dict]:
    """Play every spec to its end with the learner as Blue; returns one record per match."""
    from aegiscr.decision.decoder import torch_log_prob
    from aegiscr.sim.observation import observers

    import torch

    model.eval()
    queue, live, done = list(specs), [], []
    ctx = StrategicModeContext()
    while queue or live:
        while queue and len(live) < in_flight:
            sp = queue.pop(0)
            env = sp.make_env()
            env.reset(seed=sp.seed)
            live.append(_Live(sp, env, observers(env)))
        states = [lv.seats[0].observe() for lv in live]
        flats = [LegalPlacementMask.from_env(lv.env, "blue") for lv in live]
        xs = [_inputs(s, ctx, f) for s, f in zip(states, flats)]
        out = _forward(model, xs, device, temperature)
        acts = [sample_action(_row(out, i), rng) for i in range(len(live))]
        lps = torch_log_prob(out, torch.tensor(acts)).numpy()
        # opponents: batched per shared BatchedPolicy, else called one by one
        red = [0] * len(live)
        red_states = [lv.seats[1].observe() for lv in live]
        red_flats = [LegalPlacementMask.from_env(lv.env, "red") for lv in live]
        groups = {}
        for i, lv in enumerate(live):
            opp = lv.spec.opponent
            if isinstance(opp, BatchedPolicy):
                groups.setdefault(id(opp), (opp, []))[1].append(i)
            else:
                red[i] = int(opp(lv.env, red_states[i], red_flats[i]))
        for opp, idx in groups.values():
            o = _forward(opp.model, [_inputs(red_states[i], ctx, red_flats[i]) for i in idx], opp.device, opp.temperature)
            for j, i in enumerate(idx):
                red[i] = sample_action(_row(o, j), rng)
        still = []
        for i, lv in enumerate(live):
            a = acts[i]
            st = lv.env.engine.state()
            if a > 0 and getattr(lv.env, "_aegis_drill", None) is None:
                names = {c.card_id: c.name for c in lv.env.engine.cards()}
                lv.rec["cards"].append(names.get(st.players[0].hand[(a - 1) // TILES_PER_SLOT], "?"))
            lv.rec["inputs"].append(xs[i])
            lv.rec["actions"].append(a)
            lv.rec["logp"].append(float(lps[i]))
            lv.plays += int(a > 0)
            lv.rec["low"] += int(a > 0 and st.players[0].elixir_milli <= 3000)
            lv.env.step({"blue": a, "red": red[i]})
            if lv.hp0 is None and hasattr(lv.env, "_aegis_hp0"):
                lv.hp0 = lv.env._aegis_hp0
            st2 = lv.env.engine.state()
            limit = getattr(lv.env, "_aegis_limit_s", max_match_s)
            if not lv.env.agents or st2.game_over or _now(lv.env) >= limit:
                done.append({**lv.rec, "score": _score(lv), "entry": lv.spec.entry, "group": lv.spec.group,
                             "plays": lv.plays, "seconds": _now(lv.env), "env": lv.env})
            else:
                still.append(lv)
        live = still
    return done


def loo_rollout(records: List[dict], adv_clip: float = 2.0, decision_ms: int = 250) -> Rollout:
    """Flatten match records into a Rollout whose per-decision advantage is the match leave-one-out one."""
    r = np.array([2.0 * m["score"] - 1.0 for m in records])
    groups = np.array([m["group"] for m in records])
    ro = Rollout()
    adv = []
    for k, m in enumerate(records):
        same = (groups == m["group"]) & (np.arange(len(records)) != k)
        a = float(np.clip(r[k] - (r[same].mean() if same.any() else 0.0), -adv_clip, adv_clip))
        n = len(m["actions"])
        ro.inputs += m["inputs"]
        ro.actions += m["actions"]
        ro.logp += m["logp"]
        adv += [a] * n
        ro.cards += m["cards"]
        ro.plays += m["plays"]
        ro.seconds += n * decision_ms / 1000.0
        if getattr(m["env"], "_aegis_drill", None) is None:
            ro.results.append(m["score"])
    ro.adv = np.array(adv)
    return ro
