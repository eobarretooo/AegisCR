"""ActionDecoder: the ONE place that turns policy outputs into an action, for training and for live play.

Factorisation: p(action) = p(act | s) * p(slot | s) * p(tile | s, slot), wait = p(wait | s). The policy has already
masked its logits (illegal entries are NEG), so decoding here never picks an illegal play. ``torch_log_prob`` is the
training-side twin of ``decode``'s log-probability and uses the same factorisation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

import numpy as np

from aegiscr.contracts.primitives import CardSlot
from aegiscr.contracts.schemas import ActionCommand, MatchState
from aegiscr.decision.legal_mask import TILES_PER_SLOT, TILES_X, WAIT, encode, tile_centre

_ILLEGAL = -1e8  # anything at or below this is a masked logit (the policy writes -1e9)
_SLOTS = (CardSlot.SLOT_0, CardSlot.SLOT_1, CardSlot.SLOT_2, CardSlot.SLOT_3)


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


@dataclass(slots=True, frozen=True)
class Decision:
    action: int  # flat index in the shared layout, WAIT = 0
    slot: Optional[int]
    tx: Optional[int]
    ty: Optional[int]
    p_play: float
    log_prob: float


class ActionDecoder:
    def __init__(self, temperature: float = 1.0, greedy: bool = True, play_threshold: float = 0.5) -> None:
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.temperature, self.greedy, self.play_threshold = temperature, greedy, play_threshold

    def decode(self, outputs: Mapping[str, np.ndarray], rng: Optional[np.random.Generator] = None) -> Decision:
        """outputs: one sample's policy outputs (leading batch dim of 1 allowed)."""
        squeeze = lambda k: np.asarray(outputs[k], np.float64).reshape(np.asarray(outputs[k]).shape[-2:] if k == "tile_logits" else (-1,))  # noqa: E731
        act, slot_l, tile_l = squeeze("act_logits"), squeeze("slot_logits"), squeeze("tile_logits")
        if not self.greedy and rng is None:
            raise ValueError("sampling needs an rng")
        lp_act = _log_softmax(act / self.temperature)
        p_play = float(np.exp(lp_act[1]))
        legal_slots = slot_l > _ILLEGAL
        if self.greedy:
            play = p_play >= self.play_threshold
        else:
            play = bool(rng.random() < p_play)
        if not play or not legal_slots.any():
            return Decision(WAIT, None, None, None, p_play, float(lp_act[0]))
        lp_slot = _log_softmax(np.where(legal_slots, slot_l, -np.inf) / self.temperature)
        slot = int(np.argmax(lp_slot)) if self.greedy else int(rng.choice(len(lp_slot), p=np.exp(lp_slot)))
        row = tile_l[slot]
        legal_tiles = row > _ILLEGAL
        lp_tile = _log_softmax(np.where(legal_tiles, row, -np.inf) / self.temperature)
        cell = int(np.argmax(lp_tile)) if self.greedy else int(rng.choice(TILES_PER_SLOT, p=np.exp(lp_tile)))
        ty, tx = divmod(cell, TILES_X)
        return Decision(encode(slot, tx, ty), slot, tx, ty, p_play, float(lp_act[1] + lp_slot[slot] + lp_tile[cell]))

    @staticmethod
    def to_command(decision: Decision, state: MatchState, command_id: str) -> Optional[ActionCommand]:
        if decision.action == WAIT:
            return None
        card = state.hand[decision.slot]
        return ActionCommand(command_id, _SLOTS[decision.slot], card.card_id, tile_centre(decision.tx, decision.ty),
                             card.elixir_cost, created_at_s=state.match_time_s)


def torch_log_prob(outputs, actions, temperature: float = 1.0):
    """log p(action) for a batch of flat actions under the same factorisation as ``ActionDecoder.decode``."""
    import torch

    lp_act = torch.log_softmax(outputs["act_logits"] / temperature, dim=-1)
    play = actions > WAIT
    idx = (actions - 1).clamp(min=0)
    slot, cell = idx // TILES_PER_SLOT, idx % TILES_PER_SLOT
    lp_slot = torch.log_softmax(outputs["slot_logits"] / temperature, dim=-1).gather(1, slot[:, None]).squeeze(1)
    tile = outputs["tile_logits"].gather(1, slot[:, None, None].expand(-1, 1, TILES_PER_SLOT)).squeeze(1)
    lp_tile = torch.log_softmax(tile / temperature, dim=-1).gather(1, cell[:, None]).squeeze(1)
    return torch.where(play, lp_act[:, 1] + lp_slot + lp_tile, lp_act[:, 0])
