"""Fast HUD extraction: Elixir reading, Tower HP bars, Hand card recognition, and Screen state classification."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

from aegiscr.contracts.geometry import ARENA_CANONICAL_WH, BoardWarp
from aegiscr.contracts.primitives import (
    CanonicalCardID,
    CardSlot,
    MatchPhase,
    ScreenState,
    Team,
    TowerSlot,
)
from aegiscr.contracts.schemas import HandCard, TowerState

logger = logging.getLogger("aegiscr.vision.hud")


def warp_to_canonical_arena(frame_bgr: np.ndarray) -> np.ndarray:
    """Full frame -> canonical ARENA_CANONICAL_WH arena shared by the detector and TowerHPReader."""
    h, w = frame_bgr.shape[:2]
    m = np.float32(BoardWarp(frame_w=w, frame_h=h).canonical_matrix())
    return cv2.warpAffine(frame_bgr, m, ARENA_CANONICAL_WH, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

# Standard crop boxes inside full screen frame (MuMu 2.22 aspect ratio)
SPLIT_BBOX_222 = {
    "hand": (0.000, 0.850, 1.000, 0.150),
}
# Fallback crop boxes for 1.78 aspect ratio (1080x1920)
SPLIT_BBOX_178 = {
    "hand": (0.000, 0.825, 1.000, 0.175),
}

HAND_CANONICAL_WH = (600, 200)

# Card slot relative boxes inside HAND_CANONICAL_WH: [next, slot 0, slot 1, slot 2, slot 3]
HAND_SLOT_BOXES = (
    (0.047, 0.590, 0.100, 0.365),  # Next card slot
    (0.222, 0.020, 0.185, 0.725),  # Slot 0
    (0.410, 0.020, 0.185, 0.725),  # Slot 1
    (0.600, 0.020, 0.185, 0.725),  # Slot 2
    (0.785, 0.020, 0.185, 0.725),  # Slot 3
)

# Calibrated tower bar bounding boxes inside 576x896 arena view
# (x1, y1, x2, y2, team: 0=ally, 1=enemy, slot: TowerSlot)
FIXED_TOWER_ROIS = {
    "enemy_king": (218, 16, 355, 38, Team.ENEMY, TowerSlot.KING),
    "enemy_left": (61, 168, 163, 185, Team.ENEMY, TowerSlot.LEFT_PRINCESS),
    "enemy_right": (416, 168, 517, 185, Team.ENEMY, TowerSlot.RIGHT_PRINCESS),
    "own_king": (218, 848, 355, 868, Team.ALLY, TowerSlot.KING),
    "own_left": (63, 698, 164, 724, Team.ALLY, TowerSlot.LEFT_PRINCESS),
    "own_right": (417, 698, 517, 724, Team.ALLY, TowerSlot.RIGHT_PRINCESS),
}

# (princess, king) max HP by tower level, read from full bars on screen on 2026-11-28:
# 11 -> 3052 / 4824 (recorded matches 230243, 005514, 065614, 102038), 13 -> 3668 / 5832 (005933, live MuMu).
# Tower-troop skins (e.g. Royal Chef, 2703) change princess max HP and are not covered.
TOWER_MAX_HP_BY_LEVEL: Dict[int, Tuple[int, int]] = {11: (3052, 4824), 13: (3668, 5832)}
# shortcut: tower level is configured, not read from the badge; add badge recognition before mixed-level play.
DEFAULT_TOWER_LEVEL = 11
# Bar track span (fraction of ROI width) after the level badge, measured on canonical 576x896 crops.
BAR_SPAN_PRINCESS = (0.225, 0.965)
BAR_SPAN_KING = (0.25, 0.98)
# Gold level-crown probe for kings without a bar; gold fraction 0.046-0.775 alive vs 0.000-0.014 rubble (2026-11-28).
KING_CROWN_X = (200, 376)
KING_CROWN_Y_ENEMY = (16, 95)
KING_CROWN_Y_ALLY = (820, 890)
KING_CROWN_MIN_GOLD = 0.03


@dataclass(slots=True, frozen=True)
class ElixirReading:
    """Discrete elixir measurement with confidence and validity metadata."""
    value: float
    confidence: float
    is_valid: bool


@dataclass(slots=True, frozen=True)
class TowerReading:
    """Tower states with individual confidence estimates."""
    towers: Tuple[TowerState, ...]
    confidence: float
    is_valid: bool


@dataclass(slots=True, frozen=True)
class HandReading:
    """Readings for the 4 player hand slots and upcoming card."""
    hand: Tuple[HandCard, ...]
    upcoming: Optional[HandCard]
    confidence: float
    is_valid: bool


@dataclass(slots=True, frozen=True)
class TimerReading:
    """Elapsed time, remaining time, and match phase."""
    match_time_s: float
    time_remaining_s: float
    phase: MatchPhase
    confidence: float


class ElixirReader:
    """Continuous 0.0..10.0 elixir reader directly from magenta fill bar in hand image."""

    @staticmethod
    def read(hand_bgr: np.ndarray) -> ElixirReading:
        h, w = hand_bgr.shape[:2]
        # Elixir bar region inside hand crop: x=27.5%..96.5%, y=81%..93%
        strip = hand_bgr[int(h * 0.81) : int(h * 0.93), int(w * 0.275) : int(w * 0.965)]
        if strip.size == 0 or strip.shape[1] < 20:
            return ElixirReading(value=0.0, confidence=0.0, is_valid=False)

        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        # Magenta fill: Hue in [132, 174], Sat >= 90, Val >= 110
        magenta = (
            (hsv[:, :, 0] >= 132)
            & (hsv[:, :, 0] <= 174)
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 110)
        )
        col_fill = magenta.mean(axis=0) > 0.35
        if not np.any(col_fill):
            # Check if bar background is present (dark purple/gray track)
            track_mask = (hsv[:, :, 2] >= 20) & (hsv[:, :, 2] <= 100)
            is_valid = float(track_mask.mean()) > 0.40
            return ElixirReading(value=0.0, confidence=0.85 if is_valid else 0.20, is_valid=is_valid)

        filled_cols = np.where(col_fill)[0]
        frac = float(filled_cols[-1] + 1) / float(len(col_fill))
        elixir_val = float(np.clip(frac * 10.0, 0.0, 10.0))
        fill_density = float(magenta.mean())
        confidence = float(np.clip(0.70 + (fill_density * 0.5), 0.50, 0.98))
        return ElixirReading(value=round(elixir_val, 2), confidence=confidence, is_valid=True)


class TowerHPReader:
    """Fast HSV color bar reader for ally and enemy princess and king towers."""

    @staticmethod
    def _bar_hsv_mask(hsv: np.ndarray, team: Team) -> np.ndarray:
        if team == Team.ALLY:
            # Filled ally cyan-blue HP bar
            return (
                (hsv[:, :, 0] >= 88)
                & (hsv[:, :, 0] <= 128)
                & (hsv[:, :, 1] >= 75)
                & (hsv[:, :, 2] >= 150)
            )
        # Filled enemy crimson-red HP bar
        return (
            ((hsv[:, :, 0] <= 6) | (hsv[:, :, 0] >= 162))
            & (hsv[:, :, 1] >= 90)
            & (hsv[:, :, 2] >= 150)
        )

    @classmethod
    def _calculate_fill_fraction(cls, arena_bgr: np.ndarray, roi: Tuple[int, int, int, int], team: Team, slot: TowerSlot) -> float:
        """Fill/empty boundary of the bar: rows whose left part is team-coloured fill and right part the dark track.

        Tower body below the bar, HP digits and grass never form that step, so they are ignored instead of read as fill.
        """
        x1, y1, x2, y2 = roi
        w = x2 - x1
        lo, hi = BAR_SPAN_KING if slot == TowerSlot.KING else BAR_SPAN_PRINCESS
        win = arena_bgr[max(0, y1 - 8) : y2 + 2, x1 + int(w * lo) : x1 + int(round(w * hi))]
        if win.size == 0:
            return 1.0
        hsv = cv2.cvtColor(win, cv2.COLOR_BGR2HSV)
        fill = cls._bar_hsv_mask(hsv, team)
        track = (hsv[:, :, 2] >= 50) & (hsv[:, :, 2] < 140) & ~fill
        n = fill.shape[1]
        cf = np.concatenate([np.zeros((fill.shape[0], 1)), np.cumsum(fill, axis=1)], axis=1)
        ct = np.concatenate([np.zeros((fill.shape[0], 1)), np.cumsum(track, axis=1)], axis=1)
        score = cf + (ct[:, -1:] - ct)  # agreement with "fill on [0, b), track on [b, n)" for every b
        b = score.argmax(axis=1)
        rows = np.arange(len(b))
        prefix_fill = cf[rows, b] / np.maximum(b, 1)
        suffix_track = (ct[rows, -1] - ct[rows, b]) / np.maximum(n - b, 1)
        # Prefix tolerance covers the bar's rounded left cap; suffix tolerance the 1-2 px gap before the track.
        is_step = (score.max(axis=1) >= 0.8 * n) & (prefix_fill >= 0.5) & (suffix_track >= 0.7) & (b >= 2) & (b <= n - 2)
        steps = b[is_step]
        if len(steps) < 3:
            return 1.0  # no fill/track step anywhere: the visible bar is full
        return float(np.median(steps)) / n

    @staticmethod
    def _king_crown_visible(arena_bgr: np.ndarray, team: Team) -> bool:
        """An undamaged king shows its gold level crown; a destroyed king is rubble (end-of-match screens)."""
        y1, y2 = KING_CROWN_Y_ENEMY if team == Team.ENEMY else KING_CROWN_Y_ALLY
        hsv = cv2.cvtColor(arena_bgr[y1:y2, KING_CROWN_X[0] : KING_CROWN_X[1]], cv2.COLOR_BGR2HSV)
        gold = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 35) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 150)
        return float(gold.mean()) >= KING_CROWN_MIN_GOLD

    @classmethod
    def read(cls, arena_bgr: np.ndarray, tower_level: int = DEFAULT_TOWER_LEVEL) -> TowerReading:
        if tower_level not in TOWER_MAX_HP_BY_LEVEL:
            raise ValueError(f"No verified tower max HP for level {tower_level}; known: {sorted(TOWER_MAX_HP_BY_LEVEL)}")
        princess_max_hp, king_max_hp = TOWER_MAX_HP_BY_LEVEL[tower_level]
        towers: List[TowerState] = []
        valid_count = 0

        for key, (x1, y1, x2, y2, team, slot) in FIXED_TOWER_ROIS.items():
            crop = arena_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            color_mask = cls._bar_hsv_mask(hsv, team)
            color_frac = float(color_mask.mean())

            is_king = (slot == TowerSlot.KING)
            max_hp = king_max_hp if is_king else princess_max_hp

            # Princess towers show HP bar as long as standing; absent color => destroyed
            # King towers only show HP bar after taking damage; undamaged king sits at 100%
            if is_king:
                if color_frac < 0.04:
                    # No bar: undamaged if its crown is visible, otherwise rubble
                    is_destroyed = not cls._king_crown_visible(arena_bgr, team)
                    hp_ratio = 0.0 if is_destroyed else 1.0
                    is_active = False
                else:
                    hp_ratio = cls._calculate_fill_fraction(arena_bgr, (x1, y1, x2, y2), team, slot)
                    is_active = True
                    is_destroyed = (hp_ratio <= 0.05)
                valid_count += 1
            else:
                if color_frac >= 0.02:
                    hp_ratio = cls._calculate_fill_fraction(arena_bgr, (x1, y1, x2, y2), team, slot)
                    is_active = True
                    is_destroyed = False
                    valid_count += 1
                else:
                    hp_ratio = 0.0
                    is_active = False
                    is_destroyed = True
                    valid_count += 1

            hp = int(round(hp_ratio * max_hp))
            towers.append(
                TowerState(
                    slot=slot,
                    team=team,
                    hp=hp,
                    max_hp=max_hp,
                    is_active=is_active,
                    is_destroyed=is_destroyed,
                )
            )

        confidence = 0.90 if valid_count >= 4 else 0.50
        return TowerReading(towers=tuple(towers), confidence=confidence, is_valid=(valid_count >= 4))


class CardReader:
    """Hand card reader recognizing cards in 4 slots and next queue via templates & saturation."""

    def __init__(self, known_deck: Optional[Sequence[CanonicalCardID]] = None) -> None:
        self.known_deck = tuple(known_deck) if known_deck else ()
        self.templates: Dict[CanonicalCardID, np.ndarray] = {}
        self._load_reference_icons()

    def _load_reference_icons(self) -> None:
        """Loads available card template images from Referencias."""
        ref_dirs = [
            Path(r"c:\Users\Renan\IA-Clash\Referencias\ClashRoyaleBuildABot\tests\data\cards"),
            Path(r"c:\Users\Renan\IA-Clash\Referencias\Hasty-CR\vendor\ClashRoyaleBuildABot\clashroyalebuildabot\images\cards"),
        ]

        file_to_card: Dict[str, CanonicalCardID] = {
            "hog_rider.jpg": CanonicalCardID.HOG_RIDER,
            "musketeer.jpg": CanonicalCardID.MUSKETEER,
            "cannon.jpg": CanonicalCardID.CANNON,
            "ice_golem.jpg": CanonicalCardID.ICE_GOLEM,
            "ice_spirit.jpg": CanonicalCardID.ICE_SPIRIT,
            "skeletons.jpg": CanonicalCardID.SKELETONS,
            "fireball.jpg": CanonicalCardID.FIREBALL,
            "the_log.jpg": CanonicalCardID.THE_LOG,
            "archers.jpg": CanonicalCardID.ARCHERS,
            "knight.jpg": CanonicalCardID.KNIGHT,
            "giant.jpg": CanonicalCardID.GIANT,
            "minipekka.jpg": CanonicalCardID.MINI_PEKKA,
        }

        for ref_dir in ref_dirs:
            if not ref_dir.exists():
                continue
            for filename, card_id in file_to_card.items():
                if card_id in self.templates:
                    continue
                icon_path = ref_dir / filename
                if icon_path.exists():
                    img = cv2.imread(str(icon_path), cv2.IMREAD_COLOR)
                    if img is not None:
                        h, w = img.shape[:2]
                        inner = img[int(h * 0.18) : int(h * 0.74), int(w * 0.16) : int(w * 0.84)]
                        tpl = cv2.resize(inner, (48, 56), interpolation=cv2.INTER_AREA)
                        self.templates[card_id] = tpl

    def read(self, hand_bgr: np.ndarray, current_elixir: float = 5.0) -> HandReading:
        h, w = hand_bgr.shape[:2]
        hand_cards: List[HandCard] = []
        upcoming_card: Optional[HandCard] = None

        slots = [CardSlot.NEXT_SLOT, CardSlot.SLOT_0, CardSlot.SLOT_1, CardSlot.SLOT_2, CardSlot.SLOT_3]

        for i, box in enumerate(HAND_SLOT_BOXES):
            slot = slots[i]
            x0 = int(w * box[0])
            y0 = int(h * box[1])
            bw = int(w * box[2])
            bh = int(h * box[3])
            crop = hand_bgr[y0 : y0 + bh, x0 : x0 + bw]

            if crop.size == 0 or crop.shape[0] < 10 or crop.shape[1] < 10:
                card = HandCard(
                    slot=slot,
                    card_id=CanonicalCardID.UNKNOWN,
                    elixir_cost=3,
                    is_available=False,
                )
                if slot == CardSlot.NEXT_SLOT:
                    upcoming_card = card
                else:
                    hand_cards.append(card)
                continue

            # Check if card is loaded / charged (saturated color vs grayscale uncharged)
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            sat_mean = float(hsv[:, :, 1].mean())
            is_ready = sat_mean >= 42.0

            # Template matching against loaded templates
            best_card = CanonicalCardID.UNKNOWN
            best_score = -1.0
            srch_bgr = cv2.resize(crop, (56, 72), interpolation=cv2.INTER_AREA)

            for card_id, tpl_bgr in self.templates.items():
                res = cv2.matchTemplate(srch_bgr, tpl_bgr, cv2.TM_CCOEFF_NORMED)
                score = float(res.max())
                if score > best_score:
                    best_score = score
                    best_card = card_id

            if best_score < 0.28:
                best_card = CanonicalCardID.UNKNOWN

            card = HandCard(
                slot=slot,
                card_id=best_card,
                elixir_cost=4 if best_card == CanonicalCardID.UNKNOWN else 3,
                is_available=is_ready,
            )

            if slot == CardSlot.NEXT_SLOT:
                upcoming_card = card
            else:
                hand_cards.append(card)

        confidence = 0.85 if any(c.card_id != CanonicalCardID.UNKNOWN for c in hand_cards) else 0.50
        return HandReading(
            hand=tuple(hand_cards),
            upcoming=upcoming_card,
            confidence=confidence,
            is_valid=True,
        )


class FastHUD:
    """Unified Fast HUD orchestrator: Elixir, Towers, Hand, Screen State, and Timer."""

    def __init__(self, deck: Optional[Sequence[CanonicalCardID]] = None, tower_level: int = DEFAULT_TOWER_LEVEL) -> None:
        if tower_level not in TOWER_MAX_HP_BY_LEVEL:
            raise ValueError(f"No verified tower max HP for level {tower_level}; known: {sorted(TOWER_MAX_HP_BY_LEVEL)}")
        self.tower_level = tower_level
        self.elixir_reader = ElixirReader()
        self.tower_reader = TowerHPReader()
        self.card_reader = CardReader(known_deck=deck)

    def process(
        self,
        frame_bgr: np.ndarray,
        elapsed_s: float = 0.0,
    ) -> Tuple[ElixirReading, TowerReading, HandReading, ScreenState, TimerReading]:
        h, w = frame_bgr.shape[:2]
        r = h / max(w, 1)
        boxes = SPLIT_BBOX_222 if r >= 2.0 else SPLIT_BBOX_178

        arena_crop = warp_to_canonical_arena(frame_bgr)

        # Hand crop
        hx, hy, hw, hh = boxes["hand"]
        hand_crop = frame_bgr[int(h * hy) : int(h * (hy + hh)), int(w * hx) : int(w * (hx + hw))]

        elixir = self.elixir_reader.read(hand_crop)
        towers = self.tower_reader.read(arena_crop, tower_level=self.tower_level)
        hand = self.card_reader.read(hand_crop, current_elixir=elixir.value)

        # Screen state classification
        # In match: at least 1 alive king tower AND (elixir valid or hand visible)
        standing_kings = sum(
            1 for t in towers.towers if t.slot == TowerSlot.KING and not t.is_destroyed
        )
        if standing_kings >= 2 and (elixir.is_valid or elixir.value > 0.0):
            screen_state = ScreenState.IN_MATCH
        elif standing_kings == 0 and not elixir.is_valid:
            screen_state = ScreenState.MATCH_OVER
        else:
            screen_state = ScreenState.IN_MATCH

        # Timer & phase calculation
        time_rem = max(0.0, 180.0 - elapsed_s)
        if elapsed_s < 120.0:
            phase = MatchPhase.SINGLE_ELIXIR
        elif elapsed_s < 180.0:
            phase = MatchPhase.DOUBLE_ELIXIR
        elif elapsed_s < 240.0:
            phase = MatchPhase.TRIPLE_ELIXIR
        else:
            phase = MatchPhase.TIEBREAKER

        timer = TimerReading(
            match_time_s=elapsed_s,
            time_remaining_s=time_rem,
            phase=phase,
            confidence=0.95,
        )

        return elixir, towers, hand, screen_state, timer
