"""PolicyInput: the tensors EntityAttentionPolicy reads, built from one canonical MatchState.

Token groups (fixed shapes, so simulator and vision produce the same input):
- 64 entity rows (StateAssembler features) + their card index;
- 9 x 16 spatial patches of 2 x 2 tiles: per-side troop / building / spell presence and HP mass;
- a global vector (StateAssembler global + temporal + strategic mode probabilities + opponent profile);
- the 4 hand cards (card index, form, cost, availability), with NO slot position: the policy is order-equivariant;
- short-term memory: the opponent's last 4 plays (card index).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from aegiscr.adaptation.opponent_profiler import OpponentProfile
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, Team
from aegiscr.contracts.schemas import MatchState
from aegiscr.decision.legal_mask import N_SLOTS
from aegiscr.decision.strategic_context import MODES, ModeContext
from aegiscr.state.assembler import CARD_INDEX, ENTITY_FEATURES, GLOBAL_FEATURES, MAX_ENTITIES, TEMPORAL_FEATURES, StateAssembler

VOCAB_SIZE = len(CARD_INDEX) + 1  # 0 = padding / none
PATCH_X, PATCH_Y = 9, 16  # 2 x 2 tiles each
N_PATCHES = PATCH_X * PATCH_Y
PATCH_FEATURES = ("ally_troop", "enemy_troop", "ally_building", "enemy_building", "ally_spell", "enemy_spell", "ally_hp", "enemy_hp")
ARCHETYPES = ("unknown", "beatdown", "siege", "bait", "bridge_spam", "cycle", "control")
PROFILE_FEATURES = len(ARCHETYPES) + 3  # archetype one-hot, average cost, lane preference left / right
GLOBAL_DIM = len(GLOBAL_FEATURES) + len(TEMPORAL_FEATURES) + len(MODES) + PROFILE_FEATURES
HAND_FEATURES = ("cost", "available")
MEMORY = 4
N_FORMS = 4  # 0 unknown, 1 base, 2 evolved, 3 hero; vision reads no form yet, so live input is 0


@dataclass(slots=True)
class PolicyInput:
    entities: np.ndarray  # (64, len(ENTITY_FEATURES)) float32
    entity_cards: np.ndarray  # (64,) int64
    entity_mask: np.ndarray  # (64,) bool
    patches: np.ndarray  # (144, len(PATCH_FEATURES)) float32
    global_vec: np.ndarray  # (GLOBAL_DIM,) float32
    hand_cards: np.ndarray  # (4,) int64
    hand_forms: np.ndarray  # (4,) int64
    hand_feats: np.ndarray  # (4, len(HAND_FEATURES)) float32
    memory_cards: np.ndarray  # (4,) int64

    def batched(self) -> dict:
        return {k: getattr(self, k)[None] for k in INPUT_NAMES}


INPUT_NAMES = ("entities", "entity_cards", "entity_mask", "patches", "global_vec", "hand_cards", "hand_forms", "hand_feats", "memory_cards")
_KIND_GROUP = {EntityKind.TROOP: 0, EntityKind.BUILDING: 2, EntityKind.TOWER: 2, EntityKind.SPELL: 4, EntityKind.PROJECTILE: 4}


def _patches(state: MatchState) -> np.ndarray:
    grid = np.zeros((N_PATCHES, len(PATCH_FEATURES)), np.float32)
    for e in state.entities:
        px = min(max(int(e.position.x // 2), 0), PATCH_X - 1)
        py = min(max(int(e.position.y // 2), 0), PATCH_Y - 1)
        k = py * PATCH_X + px
        side = 0 if e.team == Team.ALLY else 1
        grid[k, _KIND_GROUP.get(e.kind, 0) + side] += 1.0
        grid[k, 6 + side] += float(e.hp_ratio)
    return grid


def _profile_vec(profile: Optional[OpponentProfile]) -> list:
    if profile is None:
        return [1.0] + [0.0] * (len(ARCHETYPES) - 1) + [0.0, 0.5, 0.5]
    one_hot = [1.0 if a == profile.archetype else 0.0 for a in ARCHETYPES]
    if not any(one_hot):
        one_hot[0] = 1.0
    pref = profile.lane_preference
    return one_hot + [(profile.average_cost or 0.0) / 10.0, pref.get("left", 0.5), pref.get("right", 0.5)]


def build_policy_input(state: MatchState, mode: ModeContext, profile: Optional[OpponentProfile] = None,
                       assembler: Optional[StateAssembler] = None, hand_forms: Optional[tuple] = None) -> PolicyInput:
    obs = (assembler or StateAssembler()).assemble(state)
    col = ENTITY_FEATURES.index("card_index")
    ent_cards = obs.entities[:, col].astype(np.int64)
    entities = obs.entities.copy()
    entities[:, col] = 0.0  # the card enters through its embedding, not as a raw index
    hand = list(state.hand)[:N_SLOTS]
    hand_cards = np.array([CARD_INDEX.get(h.card_id, 0) for h in hand] + [0] * (N_SLOTS - len(hand)), np.int64)
    hand_feats = np.array([[h.elixir_cost / 10.0, float(h.is_available)] for h in hand] + [[0.0, 0.0]] * (N_SLOTS - len(hand)), np.float32)
    forms = np.array(hand_forms if hand_forms is not None else (0,) * N_SLOTS, np.int64)
    queue = [c for c in state.belief.opponent_cycle_queue if c != CanonicalCardID.UNKNOWN][-MEMORY:]
    memory = np.array([CARD_INDEX.get(c, 0) for c in queue] + [0] * (MEMORY - len(queue)), np.int64)
    global_vec = np.concatenate([obs.global_vector, obs.temporal, mode.probs, np.asarray(_profile_vec(profile), np.float32)]).astype(np.float32)
    return PolicyInput(entities, ent_cards, obs.entity_mask, _patches(state), global_vec, hand_cards, forms, hand_feats, memory)
