"""Paired held-out evaluation: A vs B on the same seeds from BOTH seats, with a Wilson interval and elixir discipline.

RoyaleBot judged a generation by its win rate against a pool, one seat, no interval; a 55 % on 40 games is noise and
a seat or deck bias reads as skill. Here every seed is played twice with the seats swapped (the deck pair swaps with
the seats), so seat and matchup luck cancel; the score is wins + draws / 2 with a 95 % Wilson interval, and the
behaviour behind it is reported too: plays per minute and the share of plays made with <= 3 elixir in the bar
(RoyaleBot's league drifted to an average of 3.7 elixir per play against the pros' 7.0).
An agent is any callable(env, state, flat_mask) -> action, the same signature as the PPO opponents.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Sequence

import numpy as np

from aegiscr.decision.legal_mask import LegalPlacementMask

Agent = Callable  # (env, MatchState from that seat, flat legal mask) -> action


def wilson(score: float, n: int, z: float = 1.96) -> tuple:
    """95 % Wilson score interval for a rate of `score` successes out of `n` (draws count as half)."""
    if n == 0:
        return (0.0, 1.0)
    p = score / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


def play_match(make_env: Callable, agents: Sequence[Agent], seed: int, max_match_s: float = 300.0) -> Dict:
    """One match, agents[0] Blue and agents[1] Red. Returns Blue's score (1 / 0.5 / 0) and per-seat play stats."""
    from aegiscr.sim.observation import observers

    env = make_env()
    env.reset(seed=seed)
    seats = observers(env)
    plays, low, seconds = [0, 0], [0, 0], 0.0
    while env.agents:
        st = env.engine.state()
        seconds = st.tick * st.tick_ms / 1000.0
        if st.game_over or seconds >= max_match_s:
            break
        acts = {}
        for i, name in enumerate(("blue", "red")):
            a = int(agents[i](env, seats[i].observe(), LegalPlacementMask.from_env(env, name)))
            acts[name] = a
            if a > 0:
                plays[i] += 1
                low[i] += int(st.players[i].elixir_milli <= 3000)
        env.step(acts)
    w = getattr(env.engine.state(), "winner", None)
    score = 0.5 if w is None or w < 0 else float(w == 0)
    return {"score": score, "plays": plays, "low": low, "seconds": seconds}


def paired(make_env: Callable[[int], object], a: Agent, b: Agent, seeds: Sequence[int], max_match_s: float = 300.0) -> Dict:
    """A vs B; make_env(seat_of_a) builds the env with A's deck on that seat. Every seed is played from both seats."""
    score, n, plays, low, minutes = 0.0, 0, 0, 0, 0.0
    for seed in seeds:
        for seat in (0, 1):
            r = play_match(lambda: make_env(seat), (a, b) if seat == 0 else (b, a), seed, max_match_s)
            score += r["score"] if seat == 0 else 1.0 - r["score"]
            n += 1
            plays += r["plays"][seat]
            low += r["low"][seat]
            minutes += r["seconds"] / 60.0
    lo, hi = wilson(score, n)
    return {"games": n, "score": score / max(n, 1), "ci95": [lo, hi], "plays_per_min": plays / max(minutes, 1e-9),
            "low_elixir_share": low / max(plays, 1)}


def random_agent(rng: np.random.Generator, min_elixir: float = 0.0) -> Agent:
    """Scripted ladder rung: a uniformly random legal play once the bar holds `min_elixir`, else wait."""
    def act(env, state, flat):
        legal = np.flatnonzero(np.asarray(flat)[1:]) + 1
        if len(legal) == 0 or state.ally_elixir < min_elixir:
            return 0
        return int(rng.choice(legal))
    return act
