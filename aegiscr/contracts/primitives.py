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

    # --- generated cards begin ---
    ARCHER_QUEEN = "ArcherQueen"
    ARCHERS = "Archers"
    ARROWS = "Arrows"
    BABY_DRAGON = "BabyDragon"
    BALLOON = "Balloon"
    BANDIT = "Bandit"
    BARBARIAN_BARREL = "BarbarianBarrel"
    BARBARIAN_HUT = "BarbarianHut"
    BARBARIANS = "Barbarians"
    BATS = "Bats"
    BATTLE_HEALER = "BattleHealer"
    BATTLE_RAM = "BattleRam"
    BERSERKER = "Berserker"
    BOMB_TOWER = "BombTower"
    BOMBER = "Bomber"
    BOSS_BANDIT = "BossBandit"
    BOWLER = "Bowler"
    CANNON = "Cannon"
    CANNON_CART = "CannonCart"
    CLONE = "Clone"
    DARK_PRINCE = "DarkPrince"
    DART_GOBLIN = "DartGoblin"
    EARTHQUAKE = "Earthquake"
    ELECTRO_DRAGON = "ElectroDragon"
    ELECTRO_GIANT = "ElectroGiant"
    ELECTRO_SPIRIT = "ElectroSpirit"
    ELECTRO_WIZARD = "ElectroWizard"
    ELITE_BARBARIANS = "EliteBarbarians"
    ELIXIR_COLLECTOR = "ElixirCollector"
    ELIXIR_GOLEM = "ElixirGolem"
    EXECUTIONER = "Executioner"
    FIRE_SPIRIT = "FireSpirit"
    FIREBALL = "Fireball"
    FIRECRACKER = "Firecracker"
    FISHERMAN = "Fisherman"
    FLYING_MACHINE = "FlyingMachine"
    FREEZE = "Freeze"
    FURNACE = "Furnace"
    GIANT = "Giant"
    GIANT_SKELETON = "GiantSkeleton"
    GIANT_SNOWBALL = "GiantSnowball"
    GOBLIN_BARREL = "GoblinBarrel"
    GOBLIN_CAGE = "GoblinCage"
    GOBLIN_CURSE = "GoblinCurse"
    GOBLIN_DEMOLISHER = "GoblinDemolisher"
    GOBLIN_DRILL = "GoblinDrill"
    GOBLIN_GANG = "GoblinGang"
    GOBLIN_GIANT = "GoblinGiant"
    GOBLIN_HUT = "GoblinHut"
    GOBLIN_MACHINE = "GoblinMachine"
    GOBLINS = "Goblins"
    GOBLINSTEIN = "Goblinstein"
    GOLDEN_KNIGHT = "GoldenKnight"
    GOLEM = "Golem"
    GRAVEYARD = "Graveyard"
    GUARDS = "Guards"
    HEAL_SPIRIT = "HealSpirit"
    HOG_RIDER = "HogRider"
    HUNTER = "Hunter"
    ICE_GOLEM = "IceGolemite"
    ICE_SPIRIT = "IceSpirits"
    ICE_WIZARD = "IceWizard"
    INFERNO_DRAGON = "InfernoDragon"
    INFERNO_TOWER = "InfernoTower"
    KNIGHT = "Knight"
    LAVA_HOUND = "LavaHound"
    LIGHTNING = "Lightning"
    LITTLE_PRINCE = "LittlePrince"
    LUMBERJACK = "Lumberjack"
    MAGIC_ARCHER = "MagicArcher"
    MEGA_KNIGHT = "MegaKnight"
    MEGA_MINION = "MegaMinion"
    MIGHTY_MINER = "MightyMiner"
    MINER = "Miner"
    MINI_PEKKA = "MiniPekka"
    MINION_HORDE = "MinionHorde"
    MINIONS = "Minions"
    MIRROR = "Mirror"
    MONK = "Monk"
    MORTAR = "Mortar"
    MOTHER_WITCH = "MotherWitch"
    MUSKETEER = "Musketeer"
    NIGHT_WITCH = "NightWitch"
    PEKKA = "Pekka"
    PHOENIX = "Phoenix"
    POISON = "Poison"
    PRINCE = "Prince"
    PRINCESS = "Princess"
    RAGE = "Rage"
    RAM_RIDER = "RamRider"
    RASCALS = "Rascals"
    ROCKET = "Rocket"
    RONIN = "Ronin"
    ROYAL_DELIVERY = "RoyalDelivery"
    ROYAL_GHOST = "RoyalGhost"
    ROYAL_GIANT = "RoyalGiant"
    ROYAL_HOGS = "RoyalHogs"
    ROYAL_RECRUITS = "RoyalRecruits"
    RUNE_GIANT = "RuneGiant"
    SKELETON_ARMY = "SkeletonArmy"
    SKELETON_BARREL = "SkeletonBarrel"
    SKELETON_DRAGONS = "SkeletonDragons"
    SKELETON_KING = "SkeletonKing"
    SKELETONS = "Skeletons"
    SPARKY = "Sparky"
    SPEAR_GOBLINS = "SpearGoblins"
    SPIRIT_EMPRESS = "SpiritEmpress"
    SUSPICIOUS_BUSH = "SuspiciousBush"
    TESLA = "Tesla"
    THE_LOG = "Log"
    THREE_MUSKETEERS = "ThreeMusketeers"
    TOMBSTONE = "Tombstone"
    TORNADO = "Tornado"
    VALKYRIE = "Valkyrie"
    VINES = "Vines"
    VOID = "Void"
    WALL_BREAKERS = "WallBreakers"
    WITCH = "Witch"
    WIZARD = "Wizard"
    X_BOW = "XBow"
    ZAP = "Zap"
    ZAPPIES = "Zappies"
    # --- generated cards end ---

    @classmethod
    def from_str(cls, name: str) -> CanonicalCardID:
        """Safe parsing with fallback to UNKNOWN rather than crashing."""
        for card in cls:
            if card.value.lower() == name.lower() or card.name.lower() == name.lower():
                return card
        return cls.UNKNOWN
