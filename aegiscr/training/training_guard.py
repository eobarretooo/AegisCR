"""TrainingGuard: watch an RL run for the collapses the references hit and stop / roll back automatically.

RoyaleBot's league g2 regressed into spam and dropped Fireball to 0.4 % of plays while its loss looked healthy; the
signals that would have caught it are behavioural. Per update the guard checks plays per minute against the
behavioural-cloning anchor's (within [0.8x, 1.2x] by default, the roadmap's anti-exploit band), per-head entropy,
tile concentration (share of plays on the single most used tile), card coverage (a card in the deck never played)
and KL drift from the anchor. A violation has to persist `patience` updates before it stops the run, and the verdict
names the update to roll back to (the last one with no violation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class GuardConfig:
    plays_per_min_band: tuple = (0.8, 1.2)
    min_entropy: Dict[str, float] = field(default_factory=lambda: {"act": 0.05, "slot": 0.10, "tile": 0.50})
    max_tile_share: float = 0.25
    max_kl: float = 0.5
    min_card_share: float = 0.01  # every deck card should be played at least this often
    patience: int = 3


@dataclass
class Verdict:
    stop: bool
    reasons: List[str]
    rollback_to: Optional[int]


class TrainingGuard:
    def __init__(self, anchor_plays_per_min: float, cfg: GuardConfig = GuardConfig()) -> None:
        self.anchor = anchor_plays_per_min
        self.cfg = cfg
        self.bad_streak = 0
        self.last_good: Optional[int] = None
        self.history: List[dict] = []

    def check(self, update: int, plays_per_min: float, entropy: Dict[str, float], tile_counts: np.ndarray,
              card_counts: np.ndarray, kl: float) -> Verdict:
        c, reasons = self.cfg, []
        lo, hi = c.plays_per_min_band
        if not lo * self.anchor <= plays_per_min <= hi * self.anchor:
            reasons.append(f"plays/min {plays_per_min:.1f} outside [{lo * self.anchor:.1f}, {hi * self.anchor:.1f}]")
        for head, floor in c.min_entropy.items():
            if entropy.get(head, floor) < floor:
                reasons.append(f"{head} entropy {entropy[head]:.3f} < {floor}")
        total = float(np.sum(tile_counts))
        if total >= 20 and np.max(tile_counts) / total > c.max_tile_share:
            reasons.append(f"tile concentration {np.max(tile_counts) / total:.2f} > {c.max_tile_share}")
        played = float(np.sum(card_counts))
        if played >= 1.0 / c.min_card_share and np.min(card_counts) / played < c.min_card_share:
            reasons.append(f"a deck card at {np.min(card_counts) / played:.3f} of plays (< {c.min_card_share})")
        if kl > c.max_kl:
            reasons.append(f"KL to the anchor {kl:.3f} > {c.max_kl}")
        self.bad_streak = self.bad_streak + 1 if reasons else 0
        if not reasons:
            self.last_good = update
        self.history.append({"update": update, "reasons": reasons})
        return Verdict(self.bad_streak >= c.patience, reasons, self.last_good)
