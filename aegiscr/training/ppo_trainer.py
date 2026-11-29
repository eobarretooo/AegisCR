"""Stage 2: PPO on RoyaleSim with a league opponent, the BC anchor as a KL leash and demo-BC regularisation.

The recipe the references converged on (ClashAI, Hasty-CR; RoyaleBot's demo-BC flag) with their failure points made
structural instead of tuned:
- critic burn-in: the first updates train ONLY the value heads, so an uncalibrated critic cannot wreck the BC actor;
- adaptive KL anchor: beta doubles / halves to keep KL(policy || BC) near kl_target;
- demo-BC: a mini-batch of human rows with the factored BC loss in every update (RoyaleBot's Fireball fell to 0.4 %
  without it);
- shaping and GAE share one gamma (reward_shaping);
- entropy and KL are the factored ones (act, slot, tile), the same factorisation the decoder samples from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from aegiscr.decision.features import build_policy_input
from aegiscr.decision.legal_mask import TILES_PER_SLOT, LegalPlacementMask
from aegiscr.decision.strategic_context import StrategicModeContext
from aegiscr.training.reward_shaping import ShapingConfig, gae, potential, shaped

NEG = -1e8


@dataclass
class PPOConfig:
    gamma: float = 0.995
    lam: float = 0.95
    clip: float = 0.2
    lr: float = 1e-4
    epochs: int = 3
    minibatch: int = 256
    rollout_steps: int = 2048
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    kl_target: float = 0.02
    beta: float = 0.1
    demo_bc_coef: float = 0.1
    critic_burn_in: int = 2
    decision_ms: int = 250
    temperature: float = 1.0  # slot / tile heads only (batched_rollout.temper); 0.5 in the ClashAI recipe
    beta_min: float = 1e-3
    beta_max: float = 10.0
    max_match_s: float = 300.0
    device: str = "cpu"
    shaping: ShapingConfig = field(default_factory=ShapingConfig)


def _dist(out):
    """Factored log-probabilities from masked logits."""
    import torch

    return (torch.log_softmax(out["act_logits"], -1), torch.log_softmax(out["slot_logits"], -1),
            torch.log_softmax(out["tile_logits"], -1))


def factored_entropy(out) -> Dict[str, "object"]:
    import torch

    la, ls, lt = _dist(out)
    pa, ps, pt = la.exp(), ls.exp(), lt.exp()
    h_act = -(pa * la).sum(-1)
    h_slot = -(ps * torch.where(ps > 0, ls, torch.zeros_like(ls))).sum(-1)
    h_tile = (ps * -(pt * torch.where(pt > 0, lt, torch.zeros_like(lt))).sum(-1)).sum(-1)
    return {"act": h_act, "slot": h_slot, "tile": h_tile, "total": h_act + pa[:, 1] * (h_slot + h_tile)}


def factored_kl(p_out, q_out):
    """KL(p || q) of the factored action distributions (both on the same legal mask)."""
    import torch

    pa, ps, pt = _dist(p_out)
    qa, qs, qt = _dist(q_out)
    safe = lambda lp, lq, p: torch.where(p > 0, lp - lq, torch.zeros_like(lp))  # noqa: E731
    kl_act = (pa.exp() * (pa - qa)).sum(-1)
    kl_slot = (ps.exp() * safe(ps, qs, ps.exp())).sum(-1)
    kl_tile = (ps.exp() * (pt.exp() * safe(pt, qt, pt.exp())).sum(-1)).sum(-1)
    return kl_act + pa.exp()[:, 1] * (kl_slot + kl_tile)


def sample_action(out, rng: np.random.Generator) -> int:
    """Draw from the factored distribution of one sample (batch of 1)."""
    p_act = float(np.exp(out["act_logits"][0].log_softmax(-1)[1].item()))
    slot_logits = out["slot_logits"][0]
    if rng.random() >= p_act or float(slot_logits.max()) <= NEG:
        return 0
    ps = slot_logits.softmax(-1).numpy().astype(np.float64)
    slot = int(rng.choice(4, p=ps / ps.sum()))
    pt = out["tile_logits"][0, slot].softmax(-1).numpy().astype(np.float64)
    return 1 + slot * TILES_PER_SLOT + int(rng.choice(TILES_PER_SLOT, p=pt / pt.sum()))


@dataclass
class Rollout:
    inputs: List[dict] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    logp: List[float] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    terminal: List[bool] = field(default_factory=list)
    truncated: List[bool] = field(default_factory=list)
    last_value: float = 0.0
    results: List[float] = field(default_factory=list)  # per finished match: 1 win / 0.5 draw / 0 loss
    plays: int = 0
    seconds: float = 0.0
    cards: List[str] = field(default_factory=list)  # engine names of Blue's plays in full matches (guard coverage)
    adv: Optional[np.ndarray] = None  # precomputed per-decision advantage (match LOO): no GAE, no value loss
    boot: Dict[int, float] = field(default_factory=dict)  # step -> V(next state) where the match was truncated


def _winner(st) -> Optional[int]:
    w = getattr(st, "winner", None)
    return None if w is None or w < 0 else int(w)


def collect(make_env: Callable, model, opponent: Callable, cfg: PPOConfig, rng: np.random.Generator,
            on_end: Optional[Callable] = None) -> Rollout:
    """cfg.rollout_steps learner decisions as Blue; opponent(env, state, flat_mask) -> action plays Red.
    An env may carry `_aegis_limit_s` (a curriculum drill) to truncate sooner; on_end(env) runs when an episode ends."""
    import torch

    from aegiscr.decision.decoder import torch_log_prob
    from aegiscr.decision.policy_net import to_tensors
    from aegiscr.sim.observation import observers
    from aegiscr.training.batched_rollout import temper

    ctx, ro = StrategicModeContext(), Rollout()

    def value_of(env, state) -> float:
        x = build_policy_input(state, ctx.evaluate(state)).batched()
        fm = LegalPlacementMask.factor(LegalPlacementMask.from_env(env, "blue"))
        x["slot_mask"], x["tile_mask"] = fm.slot[None], fm.tile[None]
        with torch.no_grad():
            return float(model(**{k: v.to(cfg.device) for k, v in to_tensors(x).items()})["value"][0])

    model.eval()
    env = None
    while len(ro.actions) < cfg.rollout_steps:
        if env is None or not env.agents:
            env = make_env()
            env.reset(seed=int(rng.integers(1 << 30)))
            seats = observers(env)
            state = seats[0].observe()
            phi = potential(state, cfg.shaping)
        st = env.engine.state()
        flat = LegalPlacementMask.from_env(env, "blue")
        fm = LegalPlacementMask.factor(flat)
        x = build_policy_input(state, ctx.evaluate(state)).batched()
        x["slot_mask"], x["tile_mask"] = fm.slot[None], fm.tile[None]
        with torch.no_grad():
            out = model(**{k: v.to(cfg.device) for k, v in to_tensors(x).items()})
            out = temper({k: v.float().cpu() for k, v in out.items()}, cfg.temperature)  # the policy update() scores
            a = sample_action(out, rng)
            lp = float(torch_log_prob(out, torch.tensor([a]))[0])
        red_state = seats[1].observe()
        b = opponent(env, red_state, LegalPlacementMask.from_env(env, "red"))
        env.step({"blue": a, "red": b})
        nxt = seats[0].observe()
        st2 = env.engine.state()
        done = not env.agents or st2.game_over
        truncated = (not done) and st2.tick * st2.tick_ms / 1000.0 >= getattr(env, "_aegis_limit_s", cfg.max_match_s)
        r = 0.0
        if done:
            w = _winner(st2)
            r = 0.0 if w is None else (1.0 if w == 0 else -1.0)
            ro.results.append(0.5 if w is None else float(w == 0))
        phi2 = potential(nxt, cfg.shaping)
        r = float(shaped(np.array([r]), np.array([phi, phi2]), np.array([done]), cfg.gamma)[0])
        ro.inputs.append(x)
        ro.actions.append(a)
        ro.logp.append(lp)
        ro.values.append(float(out["value"][0]))
        ro.rewards.append(r)
        ro.terminal.append(done)
        ro.truncated.append(truncated)
        ro.plays += int(a > 0)
        if a > 0 and not hasattr(env, "_aegis_drill"):
            names = {c.card_id: c.name for c in env.engine.cards()}
            ro.cards.append(names.get(st.players[0].hand[(a - 1) // TILES_PER_SLOT], "?"))
        ro.seconds += cfg.decision_ms / 1000.0
        state, phi = nxt, phi2
        if truncated:
            ro.boot[len(ro.actions) - 1] = value_of(env, nxt)
        if done or truncated:
            if on_end is not None:
                on_end(env)
            env = None
    if env is not None:
        ro.last_value = value_of(env, state)
    return ro


def _stack(inputs: List[dict], idx) -> dict:
    return {k: np.concatenate([inputs[i][k] for i in idx]) for k in inputs[0]}


def update(model, anchor, opt, ro: Rollout, cfg: PPOConfig, update_index: int, demos=None, rng=None) -> Dict[str, float]:
    import torch

    from aegiscr.decision.decoder import torch_log_prob
    from aegiscr.decision.policy_net import to_tensors
    from aegiscr.training.bc_trainer import losses as bc_losses, make_batch

    from aegiscr.training.batched_rollout import temper

    if ro.adv is not None:  # match leave-one-out (ClashAI): already centred and clipped, no std normalisation
        adv_n, ret, burn_in = ro.adv, None, False
    else:
        values = np.array(ro.values + [ro.last_value])
        adv, ret = gae(np.array(ro.rewards), values, np.array(ro.terminal), np.array(ro.truncated), cfg.gamma, cfg.lam, ro.boot)
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-8)
        burn_in = update_index < cfg.critic_burn_in
    value_params = {id(p) for m in (model.value_head, model.value_logits_head) for p in m.parameters()}
    for p in model.parameters():
        p.requires_grad_(not burn_in or id(p) in value_params)
    model.train()
    n, stats = len(ro.actions), {"policy": 0.0, "value": 0.0, "entropy": 0.0, "ent_act": 0.0, "ent_slot": 0.0, "ent_tile": 0.0, "kl": 0.0, "demo": 0.0, "batches": 0}
    rng = rng or np.random.default_rng(0)
    dev = cfg.device
    for _ in range(cfg.epochs):
        perm = rng.permutation(n)
        for s in range(0, n, cfg.minibatch):
            idx = perm[s:s + cfg.minibatch]
            batch = {k: v.to(dev) for k, v in to_tensors(_stack(ro.inputs, idx)).items()}
            out = temper(model(**batch), cfg.temperature)
            acts = torch.as_tensor(np.array(ro.actions)[idx], device=dev)
            ratio = (torch_log_prob(out, acts) - torch.as_tensor(np.array(ro.logp)[idx], device=dev, dtype=torch.float32)).exp()
            a_t = torch.as_tensor(adv_n[idx], device=dev, dtype=torch.float32)
            pol = -torch.min(ratio * a_t, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a_t).mean()
            vloss = torch.zeros((), device=dev) if ret is None else                 ((out["value"] - torch.as_tensor(ret[idx], device=dev, dtype=torch.float32)) ** 2).mean()
            ents = factored_entropy(out)
            ent = ents["total"].mean()
            for h in ("act", "slot", "tile"):
                stats["ent_" + h] += ents[h].mean().item()
            kl = torch.zeros((), device=dev)
            if anchor is not None:
                with torch.no_grad():
                    a_out = temper(anchor(**batch), cfg.temperature)
                kl = factored_kl(out, a_out).mean()
            loss = cfg.value_coef * vloss
            if not burn_in:
                loss = loss + pol - cfg.entropy_coef * ent + cfg.beta * kl
                if demos is not None and cfg.demo_bc_coef > 0:
                    d_idx = rng.choice(len(demos["action"]), size=min(cfg.minibatch, len(demos["action"])), replace=False)
                    d_batch, d_act = make_batch(demos, d_idx)
                    d_out = model(**{k: v.to(dev) for k, v in to_tensors(d_batch).items()})
                    d_loss, _ = bc_losses(d_out, torch.as_tensor(d_act, device=dev), torch.as_tensor(demos["weight"][d_idx].astype(np.float32), device=dev))
                    loss = loss + cfg.demo_bc_coef * d_loss
                    stats["demo"] += d_loss.item()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            stats["policy"] += pol.item()
            stats["value"] += vloss.item()
            stats["entropy"] += ent.item()
            stats["kl"] += kl.item()
            stats["batches"] += 1
    for p in model.parameters():
        p.requires_grad_(True)
    b = max(stats.pop("batches"), 1)
    stats = {k: v / b for k, v in stats.items()}
    if anchor is not None and not burn_in:  # adaptive KL leash
        if stats["kl"] > 1.5 * cfg.kl_target:
            cfg.beta = min(cfg.beta * 2.0, cfg.beta_max)
        elif stats["kl"] < cfg.kl_target / 1.5:
            cfg.beta = max(cfg.beta / 2.0, cfg.beta_min)
    stats.update(beta=cfg.beta, burn_in=float(burn_in), plays_per_min=ro.plays / max(ro.seconds / 60.0, 1e-9),
                 win_rate=float(np.mean(ro.results)) if ro.results else float("nan"), matches=len(ro.results))
    return stats


def composer_opponent():
    """The Phase 6 tactical layer as a scripted opponent (the strongest scripted rung)."""
    from aegiscr.decision.tactical_composer import TacticalComposer

    comp = TacticalComposer()

    def act(env, state, flat):
        return comp.decide(state, LegalPlacementMask.factor(flat)).action
    return act


def policy_opponent(model, rng: np.random.Generator, device: str = "cpu"):
    """A frozen policy snapshot playing Red."""
    import torch

    from aegiscr.decision.policy_net import to_tensors

    ctx = StrategicModeContext()

    def act(env, state, flat):
        fm = LegalPlacementMask.factor(flat)
        x = build_policy_input(state, ctx.evaluate(state)).batched()
        x["slot_mask"], x["tile_mask"] = fm.slot[None], fm.tile[None]
        with torch.no_grad():
            out = {k: v.float().cpu() for k, v in model(**{k: v.to(device) for k, v in to_tensors(x).items()}).items()}
        return sample_action(out, rng)
    return act

