"""DefenseModule: answer the most valuable push on our half with a card that can actually hit it.

Better than the references on the points that broke them:
- Build-a-Bot defends on two fixed tiles (8, 9)/(9, 9) for every card and threat; here the answer and its tile come
  from the threat (layer, swarm, building-targeting) and the card's attributes;
- Hasty-CR's rules exist for one deck (Hog 2.6, card names and costs in code); roles here come from the catalog;
- ClashAI computes the centre pull from tower geometry but only for its two decks; the same geometry here serves
  any building against any building-targeting push.
Anti-overcommit: no new defender while ours in that lane already outvalue the push.
"""

from __future__ import annotations

from typing import List

import numpy as np

from aegiscr.contracts.card_roles import (
    can_hit, is_air, is_building, is_ranged, is_spell, is_splash, is_swarm, is_win_condition, info, spell_radius,
)
from aegiscr.contracts.primitives import Team
from aegiscr.contracts.schemas import MatchState
from aegiscr.decision.legal_mask import FactoredMask
from aegiscr.decision.proposals import LANE_X, OWN_FRONT_ROW, Proposal, body_value, clusters, double_cover_tile, hand, lane_of, nearest_legal, units

ENGAGE_Y = 19.0  # an enemy this far (3 tiles past the river) is coming in; answer now
COVERED_RATIO = 1.3  # our defenders worth this much more than the push: do not add more
TOWER_HANDLES = 2.0  # a push worth less than this, with no win condition, is the princess tower's job


class DefenseModule:
    name = "defense"

    def propose(self, state: MatchState, mask: FactoredMask) -> List[Proposal]:
        enemies = [e for e in units(state, Team.ENEMY) if e.position.y <= ENGAGE_Y]
        if not enemies:
            return []
        by_lane = {lane: [e for e in enemies if lane_of(e.position.x) == lane] for lane in LANE_X}
        lane = max(by_lane, key=lambda l: sum(body_value(e) for e in by_lane[l]))
        push = by_lane[lane]
        threat = sum(body_value(e) for e in push)
        ids = tuple(e.entity_id for e in push)
        ours = sum(body_value(a) for a in units(state, Team.ALLY) if lane_of(a.position.x) == lane and a.position.y < 18.0)
        if threat < TOWER_HANDLES and not any(is_win_condition(e.card_id) for e in push):
            return [Proposal(None, None, None, 1.0, self.name, f"the tower handles a {threat:.1f}-elixir {lane} push", ids)]
        if ours >= COVERED_RATIO * threat:
            return [Proposal(None, None, None, 1.0, self.name, f"{lane} push ({threat:.1f}) already covered by {ours:.1f}", ids)]

        lead = min(push, key=lambda e: e.position.y)  # deepest body
        group = clusters(push)[0]
        swarm = len(group) >= 3 or is_swarm(lead.card_id)
        building_target = any(is_win_condition(e.card_id) and not is_air(e.card_id) for e in push)
        out: List[Proposal] = []
        for slot, card, c in hand(state):
            row = mask.tile[slot]
            if not row.any():
                continue
            hits = [e for e in push if can_hit(card, e.card_id)]
            if not hits:
                continue  # e.g. a ground-only card against an all-air push
            fit = len(hits) / len(push)
            if is_spell(card):
                if spell_radius(card) < 1.0 or not swarm:
                    continue  # spells only for groups in defence; single bodies get troops
                cx = float(np.mean([e.position.x for e in group]))
                cy = float(np.mean([e.position.y for e in group]))
                covered = [e for e in group if can_hit(card, e.card_id)
                           and np.hypot(e.position.x - cx, e.position.y - cy) <= spell_radius(card)]
                value = sum(body_value(e) for e in covered)
                if value < c:
                    continue  # the spell would cost more than it kills
                tile = nearest_legal(row, cx, cy, max_dist=1.5)
                if tile:
                    out.append(Proposal(slot, *tile, 2.0 + value - c, self.name, f"spell the {len(covered)}-body group ({value:.1f} elixir)", ids))
                continue
            if is_building(card):
                if not building_target:
                    continue
                spot = double_cover_tile(state, lane) or (9 if lane == "right" else 8, 6)
                tile = nearest_legal(row, spot[0] + 0.5, spot[1] + 0.5, max_dist=2.0)
                if tile:
                    out.append(Proposal(slot, *tile, 3.0 + 0.4 * min(threat, 8.0), self.name, f"pull the building-targeter to the double-cover tile {tile}", ids))
                continue
            # troop: ranged answers stand behind, melee answers stand in the path
            x = lead.position.x + (1.5 if lane == "left" else -1.5) if is_ranged(card) else lead.position.x
            y = min(lead.position.y - (4.0 if is_ranged(card) else 1.5), OWN_FRONT_ROW + 0.5)
            tile = nearest_legal(row, x, max(y, 1.5), max_dist=3.0)
            if not tile:
                continue
            bonus = 1.5 + fit + 0.3 * min(threat, 8.0) - 0.2 * max(0.0, c - threat)
            if swarm and is_splash(card):
                bonus += 1.0
            i = info(card)
            if i is not None and (i.dps_lvl11 or 0) >= 200 and any((info(e.card_id).hitpoints_lvl11 or 0) >= 2000 for e in push if info(e.card_id)):
                bonus += 0.8  # high damage into a tank
            out.append(Proposal(slot, *tile, bonus, self.name, f"answer the {lane} push ({threat:.1f}) with {card.name.lower()} fit {fit:.2f}", ids))
        return out
