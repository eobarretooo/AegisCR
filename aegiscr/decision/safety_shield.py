"""SafetyShield: light, audited guardrails over the composed choice; every intervention carries an override_reason.

- illegal: a play the LegalPlacementMask refuses never leaves the composer;
- spell_hits_nothing: a damaging spell whose radius holds no enemy body it can hit and no enemy tower;
- unknown_low_confidence: a play whose only triggers are unidentified, low-confidence detections (vision ghosts);
- elixir_leak: waiting at a full bar turns into the cheapest legal play at the back of the safer lane.
``enabled=False`` keeps the audit but applies nothing (shield on / off ablation); illegal plays are refused either way.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from aegiscr.contracts.card_roles import can_hit, is_building, is_spell, spell_radius, spell_tower_damage
from aegiscr.contracts.primitives import CanonicalCardID, Team
from aegiscr.contracts.schemas import MatchState
from aegiscr.decision.legal_mask import FactoredMask, TILES_X
from aegiscr.decision.proposals import alive_towers, hand, nearest_legal, tower_xy, units

LEAK_ELIXIR = 9.5


@dataclass(slots=True, frozen=True)
class ShieldEvent:
    kind: str
    action: int
    override_reason: str
    applied: bool


class SafetyShield:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def veto(self, state: MatchState, mask: FactoredMask, slot: int, tx: int, ty: int, trigger_ids: Sequence[int]) -> Optional[str]:
        """The reason this play must not be made, or None."""
        if not mask.tile[slot, ty * TILES_X + tx]:
            return "illegal: refused by the legal mask"
        card = state.hand[slot].card_id
        if is_spell(card) and (spell_tower_damage(card) or spell_radius(card) >= 1.0) and not self._spell_hits(state, card, tx + 0.5, ty + 0.5):
            return f"spell_hits_nothing: no enemy body {card.name.lower()} can hit within {spell_radius(card):.1f} tiles"
        if trigger_ids:
            by_id = {e.entity_id: e for e in state.entities}
            trig = [by_id[i] for i in trigger_ids if i in by_id]
            if trig and all(e.card_id == CanonicalCardID.UNKNOWN and e.is_uncertain for e in trig):
                return "unknown_low_confidence: every trigger is an unidentified low-confidence detection"
        return None

    def leak_play(self, state: MatchState, mask: FactoredMask) -> Optional[tuple]:
        """(slot, tx, ty, reason) when waiting would leak elixir at a full bar."""
        if state.ally_elixir - state.reserved_elixir < LEAK_ELIXIR:
            return None
        options = sorted((c, s, card) for s, card, c in hand(state) if mask.tile[s].any() and not is_spell(card) and not is_building(card))
        if not options:
            return None
        c, slot, card = options[0]
        enemy_left = sum(1 for e in units(state, Team.ENEMY) if e.position.x < 9.0)
        x = 14.5 if enemy_left > len(units(state, Team.ENEMY)) - enemy_left else 3.5  # back of the quieter lane
        tile = nearest_legal(mask.tile[slot], x, 1.5, max_dist=4.0)
        if tile is None:
            return None
        return slot, tile[0], tile[1], f"elixir_leak: {state.ally_elixir:.1f} elixir, cheapest card {card.name.lower()} ({c:.0f}) at the back"

    @staticmethod
    def _spell_hits(state: MatchState, card: CanonicalCardID, x: float, y: float) -> bool:
        r = spell_radius(card) + 0.5
        if any(can_hit(card, e.card_id) and np.hypot(e.position.x - x, e.position.y - y) <= r for e in state.entities if e.team == Team.ENEMY):
            return True
        return any(np.hypot(tx - x, ty - y) <= r + 1.0 for tx, ty in (tower_xy(Team.ENEMY, s) for s in alive_towers(state, Team.ENEMY)))
