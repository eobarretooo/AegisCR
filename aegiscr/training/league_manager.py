"""PFSP league: an immutable anchor, historical snapshots and scripted rungs, sampled by how hard they are for us.

As in ClashAI's and RoyaleBot's leagues the opponent pool mixes frozen past selves and forward-playing scripted bots;
here entry 0 (the behavioural-cloning anchor) can never be replaced or removed, and prioritised fictitious self-play
picks an opponent with weight f(p) = (1 - p)^power, p our smoothed win rate against it, plus a floor so an opponent
we already beat is still revisited (forgetting is what a league exists to catch).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional

import numpy as np


@dataclass
class Entry:
    name: str
    policy: Any  # a frozen state_dict, a scripted opponent, or anything the rollout knows how to play
    wins: float = 1.0  # Beta(1, 1) prior: 50 % before any game
    games: float = 2.0
    kind: str = "snapshot"  # anchor / snapshot / scripted

    @property
    def win_rate(self) -> float:
        return self.wins / self.games


@dataclass
class League:
    power: float = 2.0
    floor: float = 0.05
    max_snapshots: int = 20
    entries: List[Entry] = field(default_factory=list)

    def set_anchor(self, name: str, policy: Any) -> None:
        if self.entries and self.entries[0].kind == "anchor":
            raise ValueError("the anchor is immutable once set")
        self.entries.insert(0, Entry(name, policy, kind="anchor"))

    def add(self, name: str, policy: Any, kind: str = "snapshot") -> None:
        self.entries.append(Entry(name, policy, kind=kind))
        snaps = [i for i, e in enumerate(self.entries) if e.kind == "snapshot"]
        if len(snaps) > self.max_snapshots:
            del self.entries[snaps[0]]  # oldest snapshot; the anchor and scripted rungs stay

    def weights(self) -> np.ndarray:
        p = np.array([e.win_rate for e in self.entries])
        w = (1.0 - p) ** self.power + self.floor
        return w / w.sum()

    def sample(self, rng: np.random.Generator) -> Entry:
        if not self.entries:
            raise ValueError("empty league")
        return self.entries[int(rng.choice(len(self.entries), p=self.weights()))]

    def record(self, name: str, score: float) -> None:
        """score: 1 win, 0.5 draw, 0 loss, for us against `name`."""
        e = next((x for x in self.entries if x.name == name), None)
        if e is None:
            raise KeyError(name)
        e.wins += score
        e.games += 1.0

    def get(self, name: str) -> Optional[Entry]:
        return next((x for x in self.entries if x.name == name), None)
