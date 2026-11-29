"""TacticalComposer: auditable fusion of layer 1 (StrategicModeContext), layer 2 (policy) and layer 3 (modules).

score(action) = policy log-probability (0 for every candidate without a policy) + sum of module bonuses, each module
weighted by its mode's probability; the SafetyShield then vetoes or replaces the best candidate. The decision
carries every contribution and every shield event, so neural-only vs hybrid and shield on / off can be measured.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from aegiscr.contracts.schemas import MatchState
from aegiscr.decision.counter_attack import CounterAttackModule
from aegiscr.decision.defense import DefenseModule
from aegiscr.decision.legal_mask import WAIT, FactoredMask, decode, encode
from aegiscr.decision.offense import OffenseModule
from aegiscr.decision.reranker import top_k
from aegiscr.decision.safety_shield import SafetyShield, ShieldEvent
from aegiscr.decision.strategic_context import MODES, ModeContext, StrategicModeContext

# which strategic modes amplify which module
_MODE_OF = {"defense": ("defend", "tower_trade"), "offense": ("attack", "dual_lane_pressure", "spell_cycle"), "counter_attack": ("counter_attack",)}


@dataclass(slots=True)
class ComposedDecision:
    action: int
    slot: Optional[int]
    tx: Optional[int]
    ty: Optional[int]
    score: float
    contributions: List[Tuple[str, float, str]]  # (module, weighted bonus, reason) for the chosen action
    shield_events: List[ShieldEvent] = field(default_factory=list)
    mode: str = ""
    latency_ms: float = 0.0


class TacticalComposer:
    def __init__(self, shield: bool = True, modules: Optional[list] = None, use_modules: bool = True) -> None:
        self.modules = modules if modules is not None else [DefenseModule(), OffenseModule(), CounterAttackModule()]
        self.use_modules = use_modules  # False = neural-only baseline
        self.shield = SafetyShield(enabled=shield)
        self.context = StrategicModeContext()

    def decide(self, state: MatchState, mask: FactoredMask, policy_outputs: Optional[Mapping[str, np.ndarray]] = None,
               mode: Optional[ModeContext] = None) -> ComposedDecision:
        t0 = time.perf_counter()
        mode = mode or self.context.evaluate(state)
        p = dict(zip(MODES, mode.probs.tolist()))
        score: Dict[int, float] = defaultdict(float)
        why: Dict[int, List[Tuple[str, float, str]]] = defaultdict(list)
        triggers: Dict[int, Tuple[int, ...]] = {}
        score[WAIT] = 0.0
        if policy_outputs is not None:
            for c in top_k(policy_outputs, k=8):
                score[c.action] = c.log_prob
                why[c.action].append(("policy", c.log_prob, "policy log-probability"))
        if self.use_modules:
            for m in self.modules:
                weight = 1.0 + 2.0 * sum(p[k] for k in _MODE_OF.get(m.name, ()))
                for prop in m.propose(state, mask):
                    a = WAIT if prop.slot is None else encode(prop.slot, prop.tx, prop.ty)
                    score[a] += weight * prop.bonus
                    why[a].append((prop.module, weight * prop.bonus, prop.reason))
                    if prop.trigger_ids:
                        triggers[a] = triggers.get(a, ()) + prop.trigger_ids
        events: List[ShieldEvent] = []
        ranked = sorted(score, key=lambda a: -score[a])
        chosen = WAIT
        for a in ranked:
            if a == WAIT:
                chosen = WAIT
                break
            slot, tx, ty = decode(a)
            reason = self.shield.veto(state, mask, slot, tx, ty, triggers.get(a, ()))
            if reason is None:
                chosen = a
                break
            hard = reason.startswith("illegal")
            events.append(ShieldEvent(reason.split(":")[0], a, reason, self.shield.enabled or hard))
            if not (self.shield.enabled or hard):
                chosen = a
                break
        if chosen == WAIT:
            leak = self.shield.leak_play(state, mask)
            if leak is not None:
                slot, tx, ty, reason = leak
                events.append(ShieldEvent("elixir_leak", encode(slot, tx, ty), reason, self.shield.enabled))
                if self.shield.enabled:
                    chosen = encode(slot, tx, ty)
                    why[chosen].append(("shield", 0.0, reason))
        slot, tx, ty = decode(chosen) if chosen != WAIT else (None, None, None)
        return ComposedDecision(chosen, slot, tx, ty, float(score.get(chosen, 0.0)), why.get(chosen, []), events,
                                mode.mode, (time.perf_counter() - t0) * 1000.0)
