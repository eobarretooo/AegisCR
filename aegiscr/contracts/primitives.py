"""Primitive types, enums, and identifier tokens for AegisCR."""

from __future__ import annotations

from enum import Enum, IntEnum


class Team(IntEnum):
    """Team association for units, towers, and spells."""
    ALLY = 0
    ENEMY = 1
    NEUTRAL = 2


class CardSlot(IntEnum):
    """Index of the playable cards in hand (0-3) and next queue (4)."""
    SLOT_0 = 0
    SLOT_1 = 1
    SLOT_2 = 2
    SLOT_3 = 3
    NEXT_SLOT = 4
    NONE = -1


class ActionStatus(IntEnum):
    """Lifecycle states of an agent action in the PendingActionLedger."""
    PLANNED = 0    # Action chosen by policy, validated against legal mask
    SENT = 1       # Action dispatched to ADB/hardware tap mechanism
    CONFIRMED = 2  # Physical confirmation via vision detection on arena
    REJECTED = 3   # Input refused, tap invalid or impossible
    EXPIRED = 4    # Physical deploy window elapsed without visual confirmation


class ScreenState(IntEnum):
    """Coarse visual state classification of the game client."""
    UNKNOWN = 0
    IN_MATCH = 1
    MAIN_MENU = 2
    MATCH_OVER = 3
    LOADING = 4


class TowerSlot(IntEnum):
    """Standard slots for player princess and king towers."""
    KING = 0
    LEFT_PRINCESS = 1
    RIGHT_PRINCESS = 2


class EntityKind(IntEnum):
    """Classification kind of an arena entity."""
    TROOP = 0
    BUILDING = 1
    SPELL = 2
    PROJECTILE = 3
    TOWER = 4


class MatchPhase(IntEnum):
    """Match elixir multiplier and timing phase."""
    SINGLE_ELIXIR = 0  # 1x elixir (first 2 minutes)
    DOUBLE_ELIXIR = 1  # 2x elixir (minute 2 to 3)
    TRIPLE_ELIXIR = 2  # 3x elixir (overtime final minute)
    TIEBREAKER = 3     # Sudden death tower drain


class CanonicalCardID(str, Enum):
    """Canonical registry of active Clash Royale cards and sentinel tokens."""
    # Sentinels
    UNKNOWN = "unknown"
    EMPTY = "empty"

    # Core Deck: Hog 2.6 Cycle
    HOG_RIDER = "HogRider"
    MUSKETEER = "Musketeer"
    CANNON = "Cannon"
    ICE_GOLEM = "IceGolemite"
    ICE_SPIRIT = "IceSpirits"
    SKELETONS = "Skeletons"
    FIREBALL = "Fireball"
    THE_LOG = "Log"

    # Common Meta Cards & Counter Units
    ARCHERS = "Archers"
    KNIGHT = "Knight"
    VALKYRIE = "Valkyrie"
    BABY_DRAGON = "BabyDragon"
    MINIONS = "Minions"
    MINION_HORDE = "MinionHorde"
    PEKKA = "Pekka"
    MINI_PEKKA = "MiniPekka"
    GIANT = "Giant"
    GOLEM = "Golem"
    SPARKY = "Sparky"
    GOBLINS = "Goblins"
    SPEAR_GOBLINS = "SpearGoblins"
    GOBLIN_GANG = "GoblinGang"
    GOBLIN_BARREL = "GoblinBarrel"
    INFERNO_TOWER = "InfernoTower"
    TESLA = "Tesla"
    TOMBSTONE = "Tombstone"
    ZAP = "Zap"
    ARROWS = "Arrows"
    LIGHTNING = "Lightning"
    POISON = "Poison"
    ROCKET = "Rocket"
    TORNADO = "Tornado"
    MEGA_MINION = "MegaMinion"
    BALLOON = "Balloon"
    WIZARD = "Wizard"
    ELECTRO_WIZARD = "ElectroWizard"
    ICE_WIZARD = "IceWizard"
    PRINCESS = "Princess"
    ROYAL_GIANT = "RoyalGiant"
    ELITE_BARBARIANS = "EliteBarbarians"
    BARBARIANS = "Barbarians"
    WALL_BREAKERS = "WallBreakers"
    SKELETON_BARREL = "SkeletonBarrel"
    FLYING_MACHINE = "FlyingMachine"
    DART_GOBLIN = "DartGoblin"
    GUARDS = "Guards"

    @classmethod
    def from_str(cls, name: str) -> CanonicalCardID:
        """Safe parsing with fallback to UNKNOWN rather than crashing."""
        for card in cls:
            if card.value.lower() == name.lower() or card.name.lower() == name.lower():
                return card
        return cls.UNKNOWN
