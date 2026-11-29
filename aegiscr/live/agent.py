"""LiveAgent: the trained policy deciding on the live MatchState, with the Phase 6 safety shield as a net.

What the references taught, and what is done here:
- Hasty-CR measured that a live tap lands ~1.1-1.3 s after the decision and that deciding on the board run that far
  ahead raised its win rate from 32 % to 47 %. The simulator the policy learnt in already has the deploy delay, so only
  the EXTRA live delay is compensated: frame age (capture + vision) plus the tap itself, and each moving unit is
  rolled forward by that much with the Phase 4 kinematic predictor before deciding.
- The policy samples, as in training (slot / tile at T = 0.5, gate at T = 1): its gate is calibrated to the human play
  rate, so an argmax with a 0.5 threshold would almost never play (Phase 7 finding).
- Hasty-CR checks legality before tapping; here the shield vetoes illegal plays, spells that hit nothing and plays
  aimed at low-confidence detections, the agent resamples, and a full bar never sits idle (Hasty-CR's 9.5 cap rule).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional

import numpy as np

from aegiscr.contracts.schemas import MatchState
from aegiscr.decision.features import build_policy_input
from aegiscr.decision.legal_mask import TILES_PER_SLOT, TILES_X, WAIT, LegalPlacementMask, encode, from_state
from aegiscr.decision.safety_shield import SafetyShield
from aegiscr.decision.strategic_context import StrategicModeContext
from aegiscr.state.kinematic_predictor import predict_position

TAP_S = 0.10  # measured by the references: ~50 ms per `input tap` through a kept-open shell, two taps per play
RESAMPLES = 3


@dataclass
class LiveDecision:
    action: int
    slot: Optional[int]
    tx: Optional[int]
    ty: Optional[int]
    p_play: float
    reason: str
    vetoes: List[str]
    horizon_s: float


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def ahead(state: MatchState, horizon_s: float) -> MatchState:
    """The board `horizon_s` seconds later: moving units advanced by the kinematic predictor."""
    if horizon_s <= 0:
        return state
    return replace(state, entities=tuple(replace(e, position=predict_position(e, horizon_s)) for e in state.entities))


class LiveAgent:
    def __init__(self, runner, temperature: float = 0.5, seed: Optional[int] = None, shield: bool = True) -> None:
        self.runner = runner  # OnnxPolicyRunner (or anything with .run(inputs) -> outputs)
        self.t = temperature
        self.rng = np.random.default_rng(seed)
        self.shield = SafetyShield(enabled=shield)
        self.ctx = StrategicModeContext()

    def decide(self, state: MatchState, frame_age_s: float = 0.0) -> LiveDecision:
        horizon = max(0.0, frame_age_s) + TAP_S
        state = ahead(state, horizon)
        fm = LegalPlacementMask.factor(from_state(state))
        if not fm.act:
            return LiveDecision(WAIT, None, None, None, 0.0, "nothing playable", [], horizon)
        x = build_policy_input(state, self.ctx.evaluate(state)).batched()
        x["slot_mask"], x["tile_mask"] = fm.slot[None], fm.tile[None]
        out = self.runner.run(x)
        p_play = float(_softmax(out["act_logits"][0])[1])
        vetoes: List[str] = []
        if self.rng.random() < p_play:
            ps = _softmax(np.where(fm.slot, out["slot_logits"][0] / self.t, -np.inf))
            for _ in range(RESAMPLES):
                slot = int(self.rng.choice(len(ps), p=ps))
                pt = _softmax(np.where(fm.tile[slot], out["tile_logits"][0, slot] / self.t, -np.inf))
                cell = int(self.rng.choice(TILES_PER_SLOT, p=pt))
                tx, ty = cell % TILES_X, cell // TILES_X
                why = self.shield.veto(state, fm, slot, tx, ty, ())
                if why is None:
                    return LiveDecision(encode(slot, tx, ty), slot, tx, ty, p_play, "policy", vetoes, horizon)
                vetoes.append(why)
        leak = self.shield.leak_play(state, fm)
        if leak is not None:
            slot, tx, ty, why = leak
            return LiveDecision(encode(slot, tx, ty), slot, tx, ty, p_play, why, vetoes, horizon)
        return LiveDecision(WAIT, None, None, None, p_play, "policy waits" if not vetoes else "every sample vetoed", vetoes, horizon)
