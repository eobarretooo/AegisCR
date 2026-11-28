"""StrategicModeContext (layer 1): a distribution over macro modes from the match's macro state.

Inputs: phase, crowns, tower HP margin, our elixir, the opponent's estimate, per-lane threat (TacticalAnalyzer) and
the opponent profile. The scores are a hand-written prior (no match data trains them yet); the policy receives the
distribution as one token and is free to learn how much to trust it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from aegiscr.adaptation.opponent_profiler import OpponentProfile
from aegiscr.contracts.primitives import MatchPhase, Team, TowerSlot
from aegiscr.contracts.schemas import MatchState
from aegiscr.state.tactical_analyzer import TacticalReport, analyze

MODES = ("attack", "defend", "counter_attack", "elixir_bank", "dual_lane_pressure", "spell_cycle", "tower_trade")


@dataclass(slots=True, frozen=True)
class ModeContext:
    probs: np.ndarray  # (len(MODES),) float32, sums to 1
    crowns_diff: int  # our crowns minus theirs
    hp_margin: float  # mean enemy-tower damage share minus ours, in [-1, 1]

    @property
    def mode(self) -> str:
        return MODES[int(np.argmax(self.probs))]


def _crowns_and_margin(state: MatchState) -> tuple[int, float, float]:
    """(crowns diff, HP margin, lowest ally princess HP ratio)."""
    taken = {Team.ALLY: 0, Team.ENEMY: 0}
    damage = {Team.ALLY: [], Team.ENEMY: []}
    ally_princess = [1.0]
    for t in state.towers:
        destroyed = t.is_destroyed or t.hp <= 0
        if destroyed:
            taken[t.team] += 3 if t.slot == TowerSlot.KING else 1
        damage[t.team].append(1.0 - (0.0 if destroyed else t.hp_ratio))
        if t.team == Team.ALLY and t.slot != TowerSlot.KING and not destroyed:
            ally_princess.append(t.hp_ratio)
    crowns = min(taken[Team.ENEMY], 3) - min(taken[Team.ALLY], 3)
    margin = (np.mean(damage[Team.ENEMY]) if damage[Team.ENEMY] else 0.0) - (np.mean(damage[Team.ALLY]) if damage[Team.ALLY] else 0.0)
    return crowns, float(margin), min(ally_princess)


class StrategicModeContext:
    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = temperature

    def evaluate(self, state: MatchState, tactical: Optional[TacticalReport] = None, profile: Optional[OpponentProfile] = None) -> ModeContext:
        rep = tactical if tactical is not None else analyze(state)
        crowns, margin, weakest_ally = _crowns_and_margin(state)
        threat = max(lane.enemy_threat for lane in rep.lanes)
        etas = [lane.enemy_eta_s for lane in rep.lanes if lane.enemy_eta_s is not None]
        eta = min(etas) if etas else None
        balance = rep.elixir_balance
        overtime = state.phase in (MatchPhase.DOUBLE_ELIXIR, MatchPhase.TRIPLE_ELIXIR)
        late = state.phase == MatchPhase.TIEBREAKER or (state.time_remaining_s < 30.0 and crowns <= 0)
        ally_wc = any(lane.ally_win_condition for lane in rep.lanes)
        pressure = threat / (threat + 3.0)  # 0 with no threat, 0.5 at a 3-elixir push

        scores = {
            "defend": 3.0 * pressure + (1.0 if eta is not None and eta < 6.0 else 0.0),
            "attack": 0.4 * max(balance, 0.0) + (0.8 if ally_wc else 0.0) - 2.0 * pressure,
            "counter_attack": 1.5 if rep.counter_attack_lane is not None else 0.0,
            "elixir_bank": (1.0 if state.ally_elixir < 4.0 else 0.0) + (0.5 if threat == 0.0 else -1.0),
            "dual_lane_pressure": (0.8 + 0.2 * max(balance, 0.0)) if overtime and balance > 0 else 0.0,
            "spell_cycle": 2.0 if late and margin <= 0.0 else 0.0,
            "tower_trade": 1.0 if weakest_ally < 0.25 and threat >= 5.0 else 0.0,
        }
        if profile is not None and profile.archetype == "beatdown" and threat == 0.0:
            scores["attack"] += 0.3  # punish the opposite lane while a beatdown player builds up
        z = np.array([scores[m] for m in MODES], np.float64) / max(self.temperature, 1e-3)
        p = np.exp(z - z.max())
        return ModeContext((p / p.sum()).astype(np.float32), crowns, margin)
