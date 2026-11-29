"""Top-K reranking interface: the policy proposes, a slower judge (simulation look-ahead, offline evaluator) reorders.

``top_k`` lists the K most probable legal plays (plus wait) under the decoder's factorisation; a ``Reranker`` returns
them in its preferred order. Look-ahead rerankers that roll the simulator forward belong to the training phases;
``IdentityReranker`` keeps the policy's order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence

import numpy as np

from aegiscr.contracts.schemas import MatchState
from aegiscr.decision.decoder import _ILLEGAL, _log_softmax
from aegiscr.decision.legal_mask import TILES_PER_SLOT, TILES_X, WAIT, encode


@dataclass(slots=True, frozen=True)
class Candidate:
    action: int
    slot: int | None
    tx: int | None
    ty: int | None
    log_prob: float


def top_k(outputs: Mapping[str, np.ndarray], k: int = 8) -> list[Candidate]:
    act = np.asarray(outputs["act_logits"], np.float64).reshape(-1)
    slot_l = np.asarray(outputs["slot_logits"], np.float64).reshape(-1)
    tile_l = np.asarray(outputs["tile_logits"], np.float64).reshape(len(slot_l), TILES_PER_SLOT)
    lp_act = _log_softmax(act)
    cands = [Candidate(WAIT, None, None, None, float(lp_act[0]))]
    legal_slots = slot_l > _ILLEGAL
    if legal_slots.any():
        lp_slot = _log_softmax(np.where(legal_slots, slot_l, -np.inf))
        tiles = np.where(tile_l > _ILLEGAL, tile_l, -np.inf)
        lp_tile = np.stack([_log_softmax(r) if np.isfinite(r).any() else np.full_like(r, -np.inf) for r in tiles])
        joint = lp_act[1] + lp_slot[:, None] + lp_tile
        flat = joint.reshape(-1)
        for i in np.argsort(-flat)[:k]:
            if not np.isfinite(flat[i]):
                break
            slot, cell = divmod(int(i), TILES_PER_SLOT)
            ty, tx = divmod(cell, TILES_X)
            cands.append(Candidate(encode(slot, tx, ty), slot, tx, ty, float(flat[i])))
    return sorted(cands, key=lambda c: -c.log_prob)  # wait always stays a candidate


class Reranker(Protocol):
    def rerank(self, candidates: Sequence[Candidate], state: MatchState) -> list[Candidate]: ...


class IdentityReranker:
    def rerank(self, candidates: Sequence[Candidate], state: MatchState) -> list[Candidate]:
        return list(candidates)
