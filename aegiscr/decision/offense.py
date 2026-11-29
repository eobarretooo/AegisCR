"""OffenseModule: when and where to commit the win condition, how to support a push, and spell finishes.

Hasty-CR plans pushes for one deck from a fixed table of card names; here every rule is a role:
- send the win condition when the board is quiet, harder when a window is open (the opponent cannot pay for an
  answer, or the buildings we know they hold are out of their predicted hand);
- punish a heavy enemy investment at their back in the OPPOSITE lane;
- support our own tank already walking a lane (ranged / splash behind it, win condition behind it);
- finish a tower with a spell when its crown-tower damage is enough, unless our units already standing on that
  tower will kill it anyway (anti-overkill).
"""

from __future__ import annotations

from typing import List

from aegiscr.contracts.card_roles import (
    deploys_anywhere, is_building, is_ranged, is_spell, is_splash, is_tank, is_win_condition, info, spell_tower_damage,
)
from aegiscr.contracts.primitives import MatchPhase, Team, TowerSlot
from aegiscr.contracts.schemas import MatchState
from aegiscr.decision.defense import ENGAGE_Y
from aegiscr.decision.legal_mask import FactoredMask
from aegiscr.decision.proposals import LANE_X, OWN_FRONT_ROW, Proposal, alive_towers, body_value, hand, lane_of, nearest_legal, tower_xy, units

QUIET_THREAT = 1.5  # elixir of enemy units on our half below which we may attack
CYCLE_ELIXIR = 6.0  # with this much and no win condition in hand, cycle a cheap card toward it
CYCLE_MAX_COST = 3  # a dearer card is a commitment, not a cycle
RESERVE = 3.0  # elixir a heavy push start must leave for the defence
BACK_INVESTMENT = 4.0  # elixir the opponent left behind their towers that we punish in the other lane
OVERKILL_WINDOW_S = 3.0


class OffenseModule:
    name = "offense"

    def propose(self, state: MatchState, mask: FactoredMask) -> List[Proposal]:
        out = self._finish(state, mask)
        on_our_half = sum(body_value(e) for e in units(state, Team.ENEMY) if e.position.y <= ENGAGE_Y)  # the defence's line
        if on_our_half > QUIET_THREAT:
            return out  # defence first
        enemy_towers = alive_towers(state, Team.ENEMY)
        weakest = min(("left", "right"), key=lambda l: next((t.hp_ratio for s, t in enemy_towers.items()
                                                             if s.name.startswith(l.upper())), 0.0))
        back = {l: sum(body_value(e) for e in units(state, Team.ENEMY) if lane_of(e.position.x) == l and e.position.y > 22.0) for l in LANE_X}
        punish = max(back, key=back.get) if max(back.values()) >= BACK_INVESTMENT else None
        lane = ("right" if punish == "left" else "left") if punish else weakest
        b = state.belief
        known_buildings = {c for c in b.known_opponent_deck if is_building(c)}
        out_of_cycle = bool(known_buildings) and len(b.predicted_hand) == 4 and not (known_buildings & set(b.predicted_hand))
        can_answer = b.opponent_elixir_max >= 3.0
        tank = next((a for a in units(state, Team.ALLY) if is_tank(a.card_id) and lane_of(a.position.x) == lane and 8.0 < a.position.y < 24.0), None)
        out += self._cycle(state, mask, lane)

        for slot, card, c in hand(state):
            row = mask.tile[slot]
            if not row.any() or ((is_spell(card) or is_building(card)) and not is_win_condition(card)):
                continue  # siege buildings and troop-delivery spells are win conditions, other spells / buildings are not
            if is_win_condition(card):
                heavy = is_tank(card) and c >= 5 and not punish and can_answer
                if heavy and not tank and state.ally_elixir - state.reserved_elixir < min(10.0, c + RESERVE):
                    continue  # starting a beatdown push now would leave nothing to defend with
                # a heavy tank starts a beatdown push from the back; a fast win condition goes to the bridge
                x, y = (tank.position.x, tank.position.y - 1.0) if tank else (LANE_X[lane], 1.5 if heavy else OWN_FRONT_ROW + 0.5)
                if deploys_anywhere(card):  # tunnel / barrel / graveyard: straight onto their tower in that lane
                    slot_t = TowerSlot.LEFT_PRINCESS if lane == "left" else TowerSlot.RIGHT_PRINCESS
                    x, y = tower_xy(Team.ENEMY, slot_t if slot_t in enemy_towers else TowerSlot.KING)
                tile = nearest_legal(row, x, y if deploys_anywhere(card) else min(y, OWN_FRONT_ROW + 0.5), max_dist=3.0)
                if not tile:
                    continue
                bonus, why = 1.2, [f"{'start a push from the back' if heavy and not tank else 'send the win condition'} {lane}"]
                if punish:
                    bonus += 1.0
                    why.append(f"punish {back[punish]:.1f} elixir behind their {punish} tower")
                if not can_answer:
                    bonus += 1.0
                    why.append(f"opponent at most {b.opponent_elixir_max:.1f} elixir")
                if out_of_cycle:
                    bonus += 0.8
                    why.append("their buildings are out of cycle")
                if tank:
                    bonus += 0.6
                    why.append("behind our tank")
                out.append(Proposal(slot, *tile, bonus, self.name, "; ".join(why)))
            elif tank is not None and (is_ranged(card) or is_splash(card)):
                tile = nearest_legal(row, tank.position.x, min(tank.position.y - 2.5, OWN_FRONT_ROW + 0.5), max_dist=3.0)
                if tile:
                    out.append(Proposal(slot, *tile, 1.4, self.name, f"support our tank in the {lane} lane"))
        return out

    def _cycle(self, state: MatchState, mask: FactoredMask, lane: str) -> List[Proposal]:
        """No win condition in hand on a quiet board: play the cheapest troop at the back to bring it closer."""
        cards = hand(state)
        if any(is_win_condition(c) for _, c, _ in cards) or state.ally_elixir - state.reserved_elixir < CYCLE_ELIXIR:
            return []
        options = sorted((k, s, c) for s, c, k in cards if mask.tile[s].any() and not is_spell(c) and not is_win_condition(c))
        if not options:
            return []
        k, slot, card = options[0]
        if k > CYCLE_MAX_COST:
            return []
        tile = nearest_legal(mask.tile[slot], LANE_X[lane], 1.5, max_dist=4.0)
        if tile is None:
            return []
        nxt = state.upcoming_card is not None and is_win_condition(state.upcoming_card.card_id)
        return [Proposal(slot, *tile, 1.3 if nxt else 0.8, self.name,
                         f"cycle {card.name.lower()} ({k:.0f}) at the back: the win condition is {'next' if nxt else 'not in hand'}")]

    def _finish(self, state: MatchState, mask: FactoredMask) -> List[Proposal]:
        out: List[Proposal] = []
        late = state.phase in (MatchPhase.DOUBLE_ELIXIR, MatchPhase.TRIPLE_ELIXIR, MatchPhase.TIEBREAKER) or state.time_remaining_s < 30.0
        for slot, card, _ in hand(state):
            dmg = spell_tower_damage(card)
            if not dmg or not mask.tile[slot].any():
                continue
            for tslot, tower in alive_towers(state, Team.ENEMY).items():
                if tower.hp > dmg:
                    continue
                x, y = tower_xy(Team.ENEMY, tslot)
                pressure = sum((info(a.card_id).dps_lvl11 or 0.0) * OVERKILL_WINDOW_S for a in units(state, Team.ALLY)
                               if info(a.card_id) and abs(a.position.x - x) < 3.0 and abs(a.position.y - y) < 3.5)
                if pressure >= tower.hp:
                    continue  # our units on that tower kill it within the window: the spell would be overkill
                tile = nearest_legal(mask.tile[slot], x, y, max_dist=1.5)
                if tile:
                    out.append(Proposal(slot, *tile, 6.0 if late else 4.0, self.name, f"spell finishes the {tslot.name.lower()} ({tower.hp} hp <= {dmg})"))
        return out
