"""OpponentProfiler: online, decaying picture of how the current opponent plays.

Keeps the revealed cards, an archetype guess, the lane the opponent prefers to attack (exponentially decayed so a
switch of lane shows up within seconds) and which card the opponent answers each of our cards with.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.primitives import CanonicalCardID as C, Team
from aegiscr.contracts.schemas import EntityState

BEATDOWN = frozenset({C.GOLEM, C.GIANT, C.LAVA_HOUND, C.ELIXIR_GOLEM, C.ELECTRO_GIANT, C.GOBLIN_GIANT, C.ROYAL_GIANT})
SIEGE = frozenset({C.X_BOW, C.MORTAR})
BAIT = frozenset({C.GOBLIN_BARREL, C.GOBLIN_GANG, C.PRINCESS, C.DART_GOBLIN, C.SKELETON_BARREL, C.RASCALS})
BRIDGE_SPAM = frozenset({C.BATTLE_RAM, C.BANDIT, C.RAM_RIDER, C.ROYAL_GHOST, C.ELITE_BARBARIANS, C.PRINCE, C.DARK_PRINCE})
RESPONSE_WINDOW_S = 4.0


@dataclass(slots=True, frozen=True)
class OpponentProfile:
    revealed: Tuple[C, ...]
    average_cost: Optional[float]
    archetype: str  # beatdown / siege / bait / bridge_spam / cycle / control / unknown
    lane_preference: Dict[str, float]  # decayed share of plays per lane, sums to 1 when known
    responses: Dict[C, C]  # our card -> the opponent card most often played right after it


class OpponentProfiler:
    def __init__(self, half_life_s: float = 30.0) -> None:
        self.half_life_s = half_life_s
        self.reset()

    def reset(self) -> None:
        self._revealed: List[C] = []
        self._lane_weight = {"left": 0.0, "right": 0.0}
        self._last_time: Optional[float] = None
        self._last_ally_play: Optional[Tuple[C, float]] = None
        self._responses: Dict[C, Counter] = defaultdict(Counter)

    def _decay_to(self, t: float) -> None:
        if self._last_time is not None and t > self._last_time:
            k = math.pow(0.5, (t - self._last_time) / self.half_life_s)
            for lane in self._lane_weight:
                self._lane_weight[lane] *= k
        self._last_time = t if self._last_time is None else max(self._last_time, t)

    def observe_ally_play(self, card: C, t: float) -> None:
        self._last_ally_play = (card, t)

    def observe_enemy_play(self, card: C, position_x: float, t: float) -> None:
        """One opponent play (from BeliefTracker's charged plays) at a board x position."""
        self._decay_to(t)
        if card not in (C.UNKNOWN, C.EMPTY) and card not in self._revealed:
            self._revealed.append(card)
        self._lane_weight["left" if position_x < 9.0 else "right"] += 1.0
        if self._last_ally_play is not None and 0.0 <= t - self._last_ally_play[1] <= RESPONSE_WINDOW_S:
            self._responses[self._last_ally_play[0]][card] += 1

    def observe(self, new_plays: Sequence[Tuple[C, EntityState]], t: float) -> None:
        for card, ent in new_plays:
            if ent.team == Team.ENEMY:
                self.observe_enemy_play(card, ent.position.x, t)

    def profile(self, t: Optional[float] = None) -> OpponentProfile:
        if t is not None:
            self._decay_to(t)
        costs = [CARD_CATALOG[c].elixir for c in self._revealed if c in CARD_CATALOG and CARD_CATALOG[c].elixir]
        avg = round(sum(costs) / len(costs), 2) if costs else None
        rev = set(self._revealed)
        if not rev:
            archetype = "unknown"
        elif rev & SIEGE:
            archetype = "siege"
        elif rev & BEATDOWN:
            archetype = "beatdown"
        elif len(rev & BAIT) >= 2:
            archetype = "bait"
        elif len(rev & BRIDGE_SPAM) >= 2:
            archetype = "bridge_spam"
        elif avg is not None and avg <= 3.0 and len(rev) >= 4:
            archetype = "cycle"
        else:
            archetype = "control"
        total = sum(self._lane_weight.values())
        pref = {k: round(v / total, 3) for k, v in self._lane_weight.items()} if total > 1e-9 else {}
        responses = {ours: cnt.most_common(1)[0][0] for ours, cnt in self._responses.items() if cnt}
        return OpponentProfile(tuple(self._revealed), avg, archetype, pref, responses)
