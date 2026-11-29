"""CounterAttackModule: after a defence, convert the survivors into a push or deliberately hold the elixir.

Hasty-CR's counterpush is one fixed plan (Hog behind whatever holds). Here the decision is explicit and has two
outcomes, each with its reason: CONVERT when our survivors are worth something, their lane is clear and we can pay
for the follow-up while the opponent is short; HOLD (a wait bonus) when we would be pushing into a full elixir bar
with nothing to back it.
"""

from __future__ import annotations

from typing import List

from aegiscr.contracts.card_roles import is_building, is_spell, is_tank, is_win_condition
from aegiscr.contracts.primitives import Team
from aegiscr.contracts.schemas import MatchState
from aegiscr.decision.legal_mask import FactoredMask
from aegiscr.decision.proposals import OWN_FRONT_ROW, Proposal, body_value, hand, lane_of, nearest_legal, units

MIN_SURVIVOR_VALUE = 2.0
CLEAR_LANE = 0.5  # enemy elixir left on our half of that lane for the defence to count as finished
SUPPORT_MIN_COST = 3
AFTER_DEFENCE_S = 8.0  # a counter-push is only a counter-push this soon after that lane was attacked


class CounterAttackModule:
    name = "counter_attack"

    def __init__(self) -> None:
        self._last_threat = {"left": float("-inf"), "right": float("-inf")}  # last time each lane was under attack

    def propose(self, state: MatchState, mask: FactoredMask) -> List[Proposal]:
        enemies = units(state, Team.ENEMY)
        if state.match_time_s < max(self._last_threat.values()):
            self.__init__()  # the clock went back: a new match
        for l in self._last_threat:
            if sum(body_value(e) for e in enemies if lane_of(e.position.x) == l and e.position.y < 16.0) > CLEAR_LANE:
                self._last_threat[l] = state.match_time_s
        survivors = [a for a in units(state, Team.ALLY) if not is_building(a.card_id) and 4.0 < a.position.y < 17.0 and a.hp_ratio >= 0.4]
        if not survivors:
            return []
        lane = max(("left", "right"), key=lambda l: sum(body_value(a) for a in survivors if lane_of(a.position.x) == l))
        group = [a for a in survivors if lane_of(a.position.x) == lane]
        value = sum(body_value(a) for a in group)
        left_on_lane = sum(body_value(e) for e in enemies if lane_of(e.position.x) == lane and e.position.y < 16.0)
        if value < MIN_SURVIVOR_VALUE or left_on_lane > CLEAR_LANE or state.match_time_s - self._last_threat[lane] > AFTER_DEFENCE_S:
            return []  # no defence just finished there: our units walking up are a push, not a counter-push
        ids = tuple(a.entity_id for a in group)
        # any real troop backs a counter-push; 1-2 elixir cycle cards do not
        followups = [(s, c, k) for s, c, k in hand(state) if not is_spell(c) and not is_building(c) and mask.tile[s].any()
                     and (is_win_condition(c) or k >= SUPPORT_MIN_COST)]
        available = state.ally_elixir - state.reserved_elixir
        opp = state.belief.opponent_elixir_mode
        if not followups or (opp - available >= 3.0 and value < 4.0):
            return [Proposal(None, None, None, 1.5, self.name,
                             f"hold: {value:.1f} elixir of survivors, ours {available:.1f} vs theirs ~{opp:.1f}", ids)]
        front = max(group, key=lambda a: a.position.y)
        out = []
        for slot, card, c in followups:
            # a win condition walks behind a tanky survivor, in front of a fragile one; support always behind
            behind = is_tank(front.card_id) or not is_win_condition(card)
            y = front.position.y - 1.5 if behind else front.position.y + 1.0
            tile = nearest_legal(mask.tile[slot], front.position.x, min(y, OWN_FRONT_ROW + 0.5), max_dist=3.0)
            if tile:
                out.append(Proposal(slot, *tile, 2.0 + (0.8 if is_win_condition(card) else 0.0), self.name,
                                    f"convert: {value:.1f} elixir of survivors in the {lane} lane, ours {available:.1f} vs ~{opp:.1f}", ids))
        return out
