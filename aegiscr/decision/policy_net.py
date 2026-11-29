"""EntityAttentionPolicy (layer 2): pre-norm Transformer over entity, spatial, global, profile, hand and memory tokens.

Heads (all masked in the logits, before any softmax):
- act_vs_wait (2): index 0 wait, 1 play;
- slot (4): a pointer over the hand tokens, so permuting the hand permutes these logits and nothing else;
- tile (4, 576): per hand token, row = ty * 18 + tx, conditioned on the card it belongs to;
- value: categorical crown balance -3..+3 (7) and a scalar V; auxiliaries: opponent elixir, 5 s damage delta,
  counter-attack value.
Hand tokens carry no slot position. Plain matmul attention keeps the graph exportable to ONNX.
"""

from __future__ import annotations

import math
from typing import Dict

import torch
from torch import nn

from aegiscr.decision.features import GLOBAL_DIM, HAND_FEATURES, MEMORY, N_FORMS, N_PATCHES, PATCH_FEATURES, VOCAB_SIZE
from aegiscr.decision.legal_mask import N_SLOTS, TILES_PER_SLOT
from aegiscr.state.assembler import ENTITY_FEATURES, MAX_ENTITIES

NEG = -1e9  # finite "minus infinity": softmax gives exactly 0 and ONNX stays free of inf
OUTPUT_NAMES = ("act_logits", "slot_logits", "tile_logits", "value_logits", "value", "aux")
MASK_NAMES = ("slot_mask", "tile_mask")
# token layout: [cls, global, profile-free entities..., patches..., hand..., memory...]
N_TOKENS = 2 + MAX_ENTITIES + N_PATCHES + N_SLOTS + MEMORY
HAND_START = 2 + MAX_ENTITIES + N_PATCHES


class Block(nn.Module):
    def __init__(self, d: int, heads: int, ff: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.dk = heads, d // heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4).unbind(0)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.dk) + bias, dim=-1)
        x = x + self.drop(self.proj((att @ v).transpose(1, 2).reshape(b, t, d)))
        return x + self.drop(self.ff(self.ln2(x)))


class EntityAttentionPolicy(nn.Module):
    # d=192 x 4 layers: 2.1M parameters, ONNX CPU P95 6.0 ms at 4 threads on the Ryzen 5 5500X3D (d=256: 9.5 ms)
    def __init__(self, d: int = 192, heads: int = 6, layers: int = 4, ff_mult: int = 4, dropout: float = 0.0,
                 vocab_size: int = VOCAB_SIZE) -> None:
        super().__init__()
        self.d = d
        self.card_embed = nn.Embedding(vocab_size, d)  # CardEmbed, shared by entities, hand and memory
        self.form_embed = nn.Embedding(N_FORMS, d)  # FormEmbed
        self.type_embed = nn.Embedding(6, d)  # cls, global, entity, patch, hand, memory
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.entity_in = nn.Linear(len(ENTITY_FEATURES), d)
        self.patch_in = nn.Linear(len(PATCH_FEATURES), d)
        self.patch_pos = nn.Parameter(torch.zeros(1, N_PATCHES, d))
        self.global_in = nn.Linear(GLOBAL_DIM, d)
        self.hand_in = nn.Linear(len(HAND_FEATURES), d)
        self.memory_pos = nn.Parameter(torch.zeros(1, MEMORY, d))
        self.blocks = nn.ModuleList(Block(d, heads, ff_mult * d, dropout) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.act_head = nn.Linear(d, 2)
        self.slot_q, self.slot_k = nn.Linear(d, d), nn.Linear(d, d)
        self.tile_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, TILES_PER_SLOT))
        self.value_logits_head, self.value_head, self.aux_head = nn.Linear(d, 7), nn.Linear(d, 1), nn.Linear(d, 3)
        nn.init.normal_(self.patch_pos, std=0.02)
        nn.init.normal_(self.memory_pos, std=0.02)
        nn.init.normal_(self.cls, std=0.02)

    def grow_vocab(self, new_rows: int) -> None:
        """Appends card rows for new cards; existing rows (and so every output on known cards) are unchanged."""
        old = self.card_embed
        grown = nn.Embedding(old.num_embeddings + new_rows, self.d).to(old.weight.device)
        with torch.no_grad():
            grown.weight[: old.num_embeddings] = old.weight
        self.card_embed = grown

    def forward(self, entities, entity_cards, entity_mask, patches, global_vec, hand_cards, hand_forms, hand_feats,
                memory_cards, slot_mask=None, tile_mask=None) -> Dict[str, torch.Tensor]:
        b = entities.shape[0]
        te = self.type_embed.weight
        tokens = torch.cat([
            self.cls.expand(b, 1, self.d) + te[0],
            self.global_in(global_vec).unsqueeze(1) + te[1],
            self.entity_in(entities) + self.card_embed(entity_cards) + te[2],
            self.patch_in(patches) + self.patch_pos + te[3],
            self.card_embed(hand_cards) + self.form_embed(hand_forms) + self.hand_in(hand_feats) + te[4],
            self.card_embed(memory_cards) + self.memory_pos + te[5],
        ], dim=1)
        ones = torch.ones(b, 2 + N_PATCHES, dtype=torch.bool, device=entities.device)
        keep = torch.cat([ones[:, :2], entity_mask, ones[:, 2:], torch.ones_like(hand_cards, dtype=torch.bool), memory_cards > 0], dim=1)
        bias = torch.where(keep, 0.0, NEG).to(tokens.dtype)[:, None, None, :]
        h = tokens
        for blk in self.blocks:
            h = blk(h, bias)
        h = self.ln(h)
        cls, hand = h[:, 0], h[:, HAND_START:HAND_START + N_SLOTS]
        act = self.act_head(cls)
        slot = (self.slot_k(hand) @ self.slot_q(cls).unsqueeze(-1)).squeeze(-1) / math.sqrt(self.d)
        tile = self.tile_head(torch.cat([cls.unsqueeze(1).expand(-1, N_SLOTS, -1), hand], dim=-1))
        if tile_mask is not None:
            tile = torch.where(tile_mask, tile, torch.full_like(tile, NEG))
            if slot_mask is None:
                slot_mask = tile_mask.any(dim=-1)
        if slot_mask is not None:
            slot = torch.where(slot_mask, slot, torch.full_like(slot, NEG))
            can_play = slot_mask.any(dim=-1, keepdim=True)
            act = torch.cat([act[:, :1], torch.where(can_play, act[:, 1:], torch.full_like(act[:, 1:], NEG))], dim=-1)
        return {"act_logits": act, "slot_logits": slot, "tile_logits": tile, "value_logits": self.value_logits_head(cls),
                "value": self.value_head(cls).squeeze(-1), "aux": self.aux_head(cls)}


def to_tensors(batch: dict) -> dict:
    """numpy batch (PolicyInput.batched or stacked) -> torch tensors with the dtypes the policy expects."""
    out = {}
    for k, v in batch.items():
        t = torch.as_tensor(v)
        out[k] = t.bool() if k in ("entity_mask", "slot_mask", "tile_mask") else (t.long() if t.dtype in (torch.int16, torch.int32, torch.int64) else t.float())
    return out


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
