"""Card roles derived from catalog attributes: no card names anywhere in the tactical code.

A role is a predicate over CardInfo, so a card added to the catalog gets its roles for free and a misspelt name can
never silently drop a card from a group (RoyaleBot/play_via_crbab.py had five broken names in such lists).
Win conditions: building-only targeters, siege buildings that outrange the towers, and cards that put troops down on
the enemy side (tunnel, barrel, graveyard). Known limit: Sparky and the Three Musketeers are none of these.
"""

from __future__ import annotations

from typing import Optional

from aegiscr.contracts.card_catalog import CARD_CATALOG, CardInfo
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind

PRINCESS_RANGE_TILES = 7.5  # RoyaleSim tower data (range_milli 7500), the live game's value
SIEGE_RANGE_TILES = 7.0  # a building outranging the princess towers (X-Bow, Mortar 11.5; Inferno 6 is defence)
TANK_HP_LVL11 = 2500
SWARM_COUNT = 3
SPLASH_RADIUS_TILES = 1.0


def info(card: CanonicalCardID) -> Optional[CardInfo]:
    return CARD_CATALOG.get(card)


def cost(card: CanonicalCardID) -> float:
    i = info(card)
    return float(i.elixir) if i is not None and i.elixir is not None else 3.0


def is_spell(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and i.kind == EntityKind.SPELL


def is_building(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and i.kind == EntityKind.BUILDING


def is_win_condition(card: CanonicalCardID) -> bool:
    i = info(card)
    if i is None:
        return False
    # a single-body 2-elixir building-targeter (Ice Golem, Suspicious Bush) is a mini-tank or bait, not the plan
    return ((i.targets_buildings and ((i.elixir or 0) >= 3 or i.count >= 2))
            or (i.kind == EntityKind.BUILDING and (i.range_tiles or 0.0) >= SIEGE_RANGE_TILES)
            or i.deploys_anywhere)


def deploys_anywhere(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and i.deploys_anywhere


def is_air(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and i.flying


def hits_air(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and i.hits_air


def hits_ground(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and i.hits_ground


def can_hit(answer: CanonicalCardID, target: CanonicalCardID) -> bool:
    """Whether `answer` can damage a body of `target` (air bodies need hits_air, ground bodies hits_ground)."""
    return hits_air(answer) if is_air(target) else hits_ground(answer)


def is_swarm(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and i.count >= SWARM_COUNT


def is_splash(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and i.area_radius_tiles >= SPLASH_RADIUS_TILES


def is_tank(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and i.kind == EntityKind.TROOP and (i.hitpoints_lvl11 or 0) * max(i.count, 1) >= TANK_HP_LVL11


def is_ranged(card: CanonicalCardID) -> bool:
    i = info(card)
    return i is not None and (i.range_tiles or 0.0) >= 4.0


def spell_tower_damage(card: CanonicalCardID) -> int:
    i = info(card)
    return int(i.spell_tower_damage_lvl11 or 0) if i is not None else 0


def spell_radius(card: CanonicalCardID) -> float:
    i = info(card)
    return float(i.area_radius_tiles) if i is not None else 0.0
