"""Potential-based reward shaping (Ng, Harada & Russell 1999) and GAE, written so they cannot disagree.

RoyaleBot shaped with gamma 0.997 while its GAE discounted at 0.995 (RoyaleBot/train.py:59): the shaping term then no
longer telescopes and changes which policy is optimal. Here one ``gamma`` feeds both, Phi is zero at a terminal state
(the episodic condition for invariance), and Phi is zero-sum between the seats (computed from each seat's view).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aegiscr.contracts.primitives import Team, TowerSlot
from aegiscr.contracts.schemas import MatchState


@dataclass(frozen=True)
class ShapingConfig:
    gamma: float = 0.995
    tower_weight: float = 0.5  # Phi from the tower-HP margin
    crown_weight: float = 0.3  # Phi from the crown margin


def crowns(state: MatchState, team: Team) -> int:
    """Crowns `team` has TAKEN: 1 per destroyed enemy princess tower, 3 for the enemy king; capped at 3."""
    other = Team.ENEMY if team == Team.ALLY else Team.ALLY
    n = 0
    for t in state.towers:
        if t.team == other and (t.is_destroyed or t.hp <= 0):
            n += 3 if t.slot == TowerSlot.KING else 1
    if not 0 <= n <= 5:
        raise ValueError(f"impossible crown count {n}")
    return min(n, 3)


def potential(state: MatchState, cfg: ShapingConfig = ShapingConfig()) -> float:
    """Phi(s) from the observing seat's view: positive when it is ahead. Swapping the seats negates it."""
    dmg = {Team.ALLY: 0.0, Team.ENEMY: 0.0}
    for t in state.towers:
        frac = 1.0 if t.is_destroyed or t.hp <= 0 else 1.0 - t.hp_ratio
        dmg[t.team] += frac / 3.0
    margin = dmg[Team.ENEMY] - dmg[Team.ALLY]  # in [-1, 1]
    crown_margin = (crowns(state, Team.ALLY) - crowns(state, Team.ENEMY)) / 3.0
    return cfg.tower_weight * margin + cfg.crown_weight * crown_margin


def shaped(rewards: np.ndarray, phi: np.ndarray, terminal: np.ndarray, gamma: float) -> np.ndarray:
    """r_t + gamma * Phi(s_{t+1}) - Phi(s_t) for one seat's trajectory; phi has len(rewards) + 1 entries and the
    potential after a terminal transition counts as 0."""
    nxt = np.where(terminal, 0.0, phi[1:])
    return rewards + gamma * nxt - phi[:-1]


def gae(rewards: np.ndarray, values: np.ndarray, terminal: np.ndarray, truncated: np.ndarray, gamma: float, lam: float,
        next_values: dict | None = None) -> tuple:
    """Advantages and returns. values has len(rewards) + 1 entries (the last is V(s_T)).
    terminal: the episode ended (no bootstrap); truncated: it was cut (bootstrap from the next value), and the next
    step starts a new episode either way, so advantages never leak across an auto-reset.
    next_values {t: V(s_{t+1})} overrides values[t + 1] at a truncated step, whose values[t + 1] is the NEXT episode's
    first state (or the rollout's end)."""
    n = len(rewards)
    adv = np.zeros(n, np.float64)
    last = 0.0
    for t in range(n - 1, -1, -1):
        boot = 0.0 if terminal[t] else (next_values or {}).get(t, values[t + 1])
        delta = rewards[t] + gamma * boot - values[t]
        cont = 0.0 if (terminal[t] or truncated[t]) else 1.0
        last = delta + gamma * lam * cont * last
        adv[t] = last
    return adv, adv + values[:-1]
