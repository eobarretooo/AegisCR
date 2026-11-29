"""Fast HUD extraction: Elixir reading, Tower HP bars, Hand card recognition, and Screen state classification."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import time

import numpy as np

from aegiscr.contracts.card_catalog import CARD_CATALOG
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
IN_MATCH_GRACE_S = 1.5  # Build-a-Bot BATTLE_EXIT_GRACE_SECONDS
NEW_MATCH_FRAMES = 5  # in-match frames with both kings standing before last match's tower memory is dropped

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
    # y measured 2026-11-28 on a damaged live enemy king (bar rows 40-51); the inherited (16, 38) missed the bar.
    "enemy_king": (218, 39, 355, 59, Team.ENEMY, TowerSlot.KING),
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
    clock_read: bool = False  # the M:SS clock was read on this frame (menus and the lobby have none)


# Elixir drop icon and bar inside the canonical 600x200 hand crop; validity thresholds measured on 27 battle frames
# (drop magenta 0.34-0.37, bar coverage 0.90-0.99) vs loading screens (0.00, 0.78) on 2026-11-28.
ELIXIR_DROP_BOX = (0.78, 0.99, 0.15, 0.27)
ELIXIR_BAR_BOX = (0.81, 0.93, 0.275, 0.965)
ELIXIR_DROP_MIN_MAGENTA = 0.15
ELIXIR_BAR_MIN_COVERAGE = 0.85


def _magenta_mask(hsv: np.ndarray) -> np.ndarray:
    return (hsv[:, :, 0] >= 132) & (hsv[:, :, 0] <= 174) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 110)


class ElixirReader:
    """Continuous 0.0..10.0 elixir reader from the magenta fill bar; valid only when the elixir HUD is on screen."""

    @staticmethod
    def read(hand_bgr: np.ndarray) -> ElixirReading:
        h, w = hand_bgr.shape[:2]
        y0, y1, x0, x1 = ELIXIR_BAR_BOX
        strip = hand_bgr[int(h * y0) : int(h * y1), int(w * x0) : int(w * x1)]
        dy0, dy1, dx0, dx1 = ELIXIR_DROP_BOX
        drop = hand_bgr[int(h * dy0) : int(h * dy1), int(w * dx0) : int(w * dx1)]
        if strip.size == 0 or strip.shape[1] < 20 or drop.size == 0:
            return ElixirReading(value=0.0, confidence=0.0, is_valid=False)

        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        # Pale pink = fill right after a card is played (spend animation); it is still current elixir.
        pale = (hsv[:, :, 0] >= 132) & (hsv[:, :, 0] <= 174) & (hsv[:, :, 1] >= 30) & (hsv[:, :, 2] >= 180)
        magenta = _magenta_mask(hsv) | pale
        navy_track = (hsv[:, :, 0] >= 100) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 50)
        # The bar region past the drop icon must be all fill or track (popups, menus and arena crops are not).
        bar_from = int(strip.shape[1] * 0.04)
        coverage = float(((magenta | navy_track)[:, bar_from:].mean(axis=0) > 0.6).mean())
        drop_magenta = float(_magenta_mask(cv2.cvtColor(drop, cv2.COLOR_BGR2HSV)).mean())
        if drop_magenta < ELIXIR_DROP_MIN_MAGENTA or coverage < ELIXIR_BAR_MIN_COVERAGE:
            return ElixirReading(value=0.0, confidence=0.20, is_valid=False)

        col_fill = magenta.mean(axis=0) > 0.35
        if not np.any(col_fill):
            return ElixirReading(value=0.0, confidence=0.85, is_valid=True)
        # Fill end = end of the last magenta run at least 8 px long (the elixir digit splits the first run; isolated
        # magenta columns are not elixir).
        run, start = 0, None
        for c, filled in enumerate(list(col_fill) + [False]):
            if filled and start is None:
                start = c
            elif not filled and start is not None:
                if c - start >= 8:
                    run = c
                start = None
        if run >= len(col_fill) - 2:
            run = len(col_fill)  # a full bar ends 1-2 px short of the strip edge
        elixir_val = float(np.clip(run / float(len(col_fill)) * 10.0, 0.0, 10.0))
        confidence = float(np.clip(0.70 + (float(magenta.mean()) * 0.5), 0.50, 0.98))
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
    def _calculate_fill_fraction(
        cls, arena_bgr: np.ndarray, roi: Tuple[int, int, int, int], team: Team, slot: TowerSlot = TowerSlot.LEFT_PRINCESS
    ) -> float:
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


# Local card art (not in Git): AEGISCR_CARD_TEMPLATES, else the ClashRoyaleBuildABot images under Referencias/.
CARD_TEMPLATE_DIRS = (
    Path(__file__).resolve().parents[2] / "Referencias/Hasty-CR/vendor/ClashRoyaleBuildABot/clashroyalebuildabot/images/cards",
    Path(__file__).resolve().parents[2] / "Referencias/ClashRoyaleBuildABot/tests/data/cards",
)
CARD_TEMPLATE_FILE_ALIASES = {"minipekka": "MINI_PEKKA"}
# Card frame interior inside a hand-slot crop / a template image (y0, y1, x0, x1), and the art window inside the
# frame that excludes the cost drop and level band. Measured on canonical 600x200 hand crops and CRBAB card images.
CARD_FRAME_SLOT = (0.07, 0.95, 0.06, 0.92)
CARD_FRAME_TEMPLATE = (0.03, 0.97, 0.03, 0.97)
CARD_ART_IN_FRAME = (0.10, 0.70, 0.12, 0.88)
CARD_ART_WH = (40, 48)
# Search slack around the slot art window (top, bottom, sides): a selected card is lifted ~10 % of its height.
# Top 0.10 chosen 2026-11-28 over 0.08-0.18: hand GT 107/108 and 5/5 lifted live cards (in-sample).
CARD_SEARCH_MARGIN = (0.10, 0.08, 0.08)
# Minimum match score: full catalog vs a locked 8-card deck (fewer rivals, so greyed/wiped cards still resolve).
CARD_MIN_SCORE = 0.45
CARD_MIN_SCORE_KNOWN_DECK = 0.25
# Empty slot (blue placeholder with a crown outline): low grey-level spread inside the art window.
CARD_EMPTY_MAX_STD = 16.0
CARD_COLORED_MIN_SAT = 60.0


def _card_art(
    img_bgr: np.ndarray, frame: Tuple[float, float, float, float], margin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
) -> np.ndarray:
    """Greyscale art window of a card image, resized so the art itself is CARD_ART_WH (plus `margin` on each side)."""
    h, w = img_bgr.shape[:2]
    fy0, fy1, fx0, fx1 = frame
    ay0, ay1, ax0, ax1 = CARD_ART_IN_FRAME
    top, bottom, side = margin
    ay0, ay1, ax0, ax1 = ay0 - top, ay1 + bottom, ax0 - side, ax1 + side
    y0, y1 = fy0 + (fy1 - fy0) * ay0, fy0 + (fy1 - fy0) * ay1
    x0, x1 = fx0 + (fx1 - fx0) * ax0, fx0 + (fx1 - fx0) * ax1
    crop = img_bgr[max(0, int(h * y0)) : int(h * y1), max(0, int(w * x0)) : int(w * x1)]
    span_y, span_x = CARD_ART_IN_FRAME[1] - CARD_ART_IN_FRAME[0], CARD_ART_IN_FRAME[3] - CARD_ART_IN_FRAME[2]
    size = (round(CARD_ART_WH[0] * (ax1 - ax0) / span_x), round(CARD_ART_WH[1] * (ay1 - ay0) / span_y))
    return cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)


class CardReader:
    """Hand reader: grayscale art matching (works on uncharged cards), empty-slot detection, unique assignment."""

    def __init__(self, known_deck: Optional[Sequence[CanonicalCardID]] = None, template_dir: Optional[Path] = None) -> None:
        self.known_deck = tuple(known_deck) if known_deck else ()
        self.templates: Dict[CanonicalCardID, np.ndarray] = {}
        self._load_reference_icons(template_dir)

    def _load_reference_icons(self, template_dir: Optional[Path]) -> None:
        env = os.environ.get("AEGISCR_CARD_TEMPLATES")
        dirs = [Path(template_dir)] if template_dir else ([Path(env)] if env else list(CARD_TEMPLATE_DIRS))
        for ref_dir in dirs:
            if not ref_dir.is_dir():
                continue
            for path in sorted(ref_dir.glob("*.jpg")):
                name = CARD_TEMPLATE_FILE_ALIASES.get(path.stem, path.stem.upper())
                card = CanonicalCardID.__members__.get(name)
                if card is None or card in self.templates or (self.known_deck and card not in self.known_deck):
                    continue
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is not None:
                    self.templates[card] = _card_art(img, CARD_FRAME_TEMPLATE)
        if not self.templates:
            logger.warning("CardReader: no card templates in %s; every slot reads UNKNOWN", [str(d) for d in dirs])

    def _slot_scores(self, crop: np.ndarray) -> Tuple[bool, bool, Dict[CanonicalCardID, float]]:
        ch, cw = crop.shape[:2]
        y0, y1, x0, x1 = CARD_FRAME_SLOT
        frame_bgr = crop[int(ch * y0) : int(ch * y1), int(cw * x0) : int(cw * x1)]
        art = _card_art(crop, CARD_FRAME_SLOT)
        if float(art.std()) < CARD_EMPTY_MAX_STD:
            return True, False, {}
        colored = float(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[:, :, 1].mean()) >= CARD_COLORED_MIN_SAT
        search = _card_art(crop, CARD_FRAME_SLOT, margin=CARD_SEARCH_MARGIN)
        return False, colored, {
            card: float(cv2.matchTemplate(search, tpl, cv2.TM_CCOEFF_NORMED).max()) for card, tpl in self.templates.items()
        }

    @staticmethod
    def _assign(scores: List[Dict[CanonicalCardID, float]]) -> List[Tuple[CanonicalCardID, float]]:
        """Best joint assignment with no card used twice (a deck holds each card once); top-6 per slot."""
        tops = [sorted(sc.items(), key=lambda kv: -kv[1])[:6] for sc in scores]
        best_total = -1e9
        best: List[Tuple[CanonicalCardID, float]] = []

        def walk(i: int, used: Set[CanonicalCardID], acc: List[Tuple[CanonicalCardID, float]], total: float) -> None:
            nonlocal best_total, best
            if i == len(tops):
                if total > best_total:
                    best_total, best = total, list(acc)
                return
            for card, sc in tops[i] + [(CanonicalCardID.UNKNOWN, 0.0)]:
                if card != CanonicalCardID.UNKNOWN and card in used:
                    continue
                acc.append((card, sc))
                walk(i + 1, used | {card}, acc, total + sc)
                acc.pop()

        walk(0, set(), [], 0.0)
        return best

    def read(self, hand_bgr: np.ndarray, current_elixir: float = 5.0) -> HandReading:
        h, w = hand_bgr.shape[:2]
        slots = [CardSlot.NEXT_SLOT, CardSlot.SLOT_0, CardSlot.SLOT_1, CardSlot.SLOT_2, CardSlot.SLOT_3]
        empty: List[bool] = []
        colored: List[bool] = []
        scores: List[Dict[CanonicalCardID, float]] = []
        for box in HAND_SLOT_BOXES:
            crop = hand_bgr[int(h * box[1]) : int(h * (box[1] + box[3])), int(w * box[0]) : int(w * (box[0] + box[2]))]
            if crop.shape[0] < 10 or crop.shape[1] < 10:
                empty.append(False)
                colored.append(False)
                scores.append({})
                continue
            e, c, sc = self._slot_scores(crop)
            empty.append(e)
            colored.append(c)
            scores.append(sc)

        filled = [i for i in range(len(slots)) if not empty[i]]
        assigned = dict(zip(filled, self._assign([scores[i] for i in filled])))

        cards: List[HandCard] = []
        for i, slot in enumerate(slots):
            if empty[i]:
                cards.append(HandCard(slot=slot, card_id=CanonicalCardID.EMPTY, elixir_cost=0, is_available=False))
                continue
            card, sc = assigned.get(i, (CanonicalCardID.UNKNOWN, 0.0))
            if sc < (CARD_MIN_SCORE_KNOWN_DECK if self.known_deck else CARD_MIN_SCORE):
                card = CanonicalCardID.UNKNOWN
            info = CARD_CATALOG.get(card)
            cost = info.elixir if info is not None and info.elixir is not None else 0
            # The game greys out cards it cannot play, so colour is the availability signal; unknown is never playable.
            available = colored[i] and card != CanonicalCardID.UNKNOWN and slot != CardSlot.NEXT_SLOT
            cards.append(HandCard(slot=slot, card_id=card, elixir_cost=cost, is_available=available))

        hand = tuple(cards[1:])
        known = sum(c.card_id not in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY) for c in hand)
        return HandReading(hand=hand, upcoming=cards[0], confidence=known / 4.0, is_valid=known >= 2)


# Match clock and elixir-multiplier badge, as fractions of the frame WIDTH (the top HUD scales with width):
# (y0, y1, x0, x1). Measured on MuMu 576x1280 and 720x1280 frames on 2026-11-28.
CLOCK_BOX_W = (0.045, 0.115, 0.80, 0.985)
X2_BADGE_BOX_W = (0.125, 0.20, 0.86, 1.0)
# Magenta x2 badge fraction: 0.12 when shown (live) vs <= 0.003 on the pink arena floor; first shown ~114 s into
# every recorded match.
X2_BADGE_MIN_FRACTION = 0.04
CLOCK_GLYPH_WH = (12, 18)
CLOCK_MIN_DIGIT_SCORE = 0.60
# Local digit templates (built from labelled frames by scripts/build_clock_digit_templates.py, not in Git).
CLOCK_TEMPLATES_PATH = Path(__file__).resolve().parents[2] / "Referencias/aegiscr_eval/clock_digits.npz"
REGULATION_S = 180.0


def _width_box(frame_bgr: np.ndarray, box: Tuple[float, float, float, float]) -> np.ndarray:
    w = frame_bgr.shape[1]
    y0, y1, x0, x1 = box
    return frame_bgr[int(w * y0) : int(w * y1), int(w * x0) : int(w * x1)]


def clock_glyphs(frame_bgr: np.ndarray) -> List[np.ndarray]:
    """Digit bitmaps of the M:SS clock, left to right (white or red text; the colon is dropped by size)."""
    crop = _width_box(frame_bgr, CLOCK_BOX_W)
    if crop.size == 0:
        return []
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = (hsv[:, :, 1] <= 70) & (hsv[:, :, 2] >= 200)
    red = ((hsv[:, :, 0] <= 8) | (hsv[:, :, 0] >= 170)) & (hsv[:, :, 1] >= 150) & (hsv[:, :, 2] >= 150)
    mask = (white | red).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    tall = [stats[i] for i in range(1, n) if stats[i, cv2.CC_STAT_HEIGHT] >= 0.35 * crop.shape[0]]
    if not tall:
        return []
    # Digits share one height and are at most ~square ("0"); the panel icon is left of them. Keep the rightmost 3.
    top_h = max(st[cv2.CC_STAT_HEIGHT] for st in tall)
    comps = sorted(
        (st for st in tall if st[cv2.CC_STAT_HEIGHT] >= 0.8 * top_h and st[cv2.CC_STAT_WIDTH] <= 1.15 * st[cv2.CC_STAT_HEIGHT]),
        key=lambda st: st[0],
    )[-3:]
    glyphs = []
    for x, y, w, h, _ in comps:
        glyphs.append(cv2.resize(mask[y : y + h, x : x + w].astype(np.float32), CLOCK_GLYPH_WH, interpolation=cv2.INTER_AREA))
    return glyphs


class TimerPhaseReader:
    """Reads the match clock digits and the x2 badge; never invents a phase it cannot see."""

    def __init__(self, templates_path: Optional[Path] = None) -> None:
        env = os.environ.get("AEGISCR_CLOCK_TEMPLATES")
        path = Path(templates_path or env or CLOCK_TEMPLATES_PATH)
        self.templates: Dict[int, np.ndarray] = {}
        if path.exists():
            data = np.load(path)
            self.templates = {int(k): data[k].astype(np.float32) for k in data.files}
        else:
            logger.warning("TimerPhaseReader: no clock digit templates at %s; clock falls back to elapsed time", path)

    def read_clock(self, frame_bgr: np.ndarray) -> Optional[Tuple[float, float]]:
        """(seconds remaining, min digit score) or None when the clock is not legible as M:SS."""
        glyphs = clock_glyphs(frame_bgr)
        if len(glyphs) != 3 or not self.templates:
            return None
        digits, scores = [], []
        for g in glyphs:
            best = max(self.templates, key=lambda d: _clock_ncc(g, self.templates[d]))
            digits.append(best)
            scores.append(_clock_ncc(g, self.templates[best]))
        if min(scores) < CLOCK_MIN_DIGIT_SCORE or digits[1] > 5:
            return None
        return float(digits[0] * 60 + digits[1] * 10 + digits[2]), min(scores)

    @staticmethod
    def x2_badge_visible(frame_bgr: np.ndarray) -> bool:
        hsv = cv2.cvtColor(_width_box(frame_bgr, X2_BADGE_BOX_W), cv2.COLOR_BGR2HSV)
        badge = (hsv[:, :, 0] >= 135) & (hsv[:, :, 0] <= 170) & (hsv[:, :, 1] >= 180) & (hsv[:, :, 2] >= 200)
        return float(badge.mean()) >= X2_BADGE_MIN_FRACTION

    def read(self, frame_bgr: np.ndarray, elapsed_s: float) -> TimerReading:
        # shortcut: x3 / overtime / tiebreaker badges were never observed; only single vs double is read.
        phase = MatchPhase.DOUBLE_ELIXIR if self.x2_badge_visible(frame_bgr) else MatchPhase.SINGLE_ELIXIR
        clock = self.read_clock(frame_bgr)
        if clock is None:
            remaining = max(0.0, REGULATION_S - elapsed_s)
            return TimerReading(match_time_s=elapsed_s, time_remaining_s=remaining, phase=phase, confidence=0.30)
        remaining, score = clock
        return TimerReading(match_time_s=REGULATION_S - remaining, time_remaining_s=remaining, phase=phase, confidence=score,
                            clock_read=True)


def _clock_ncc(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6))


class HandStabilizer:
    """A slot only takes a new card after reading it on 2 consecutive frames (cards sliding in are misread for
    one frame). Meanwhile the previous card is kept but marked unavailable; emptying a slot is accepted at once."""

    def __init__(self) -> None:
        self._shown: Dict[CardSlot, HandCard] = {}
        self._pending: Dict[CardSlot, CanonicalCardID] = {}

    def reset(self) -> None:
        self._shown.clear()
        self._pending.clear()

    def update(self, card: HandCard) -> HandCard:
        prev = self._shown.get(card.slot)
        if prev is None or card.card_id == prev.card_id or card.card_id == CanonicalCardID.EMPTY or self._pending.get(card.slot) == card.card_id:
            self._shown[card.slot] = card
            self._pending.pop(card.slot, None)
            return card
        self._pending[card.slot] = card.card_id
        return HandCard(slot=prev.slot, card_id=prev.card_id, elixir_cost=prev.elixir_cost, is_available=False)


class TowerHPStabilizer:
    """Crown-tower HP never rises within a match. A troop or effect covering a bar makes it read full, so the
    shown HP is the minimum confirmed reading; a lower reading is confirmed when two consecutive frames agree
    (the higher of the two is taken), which rejects one-frame dips."""

    def __init__(self) -> None:
        self._shown: Dict[Tuple[Team, TowerSlot], TowerState] = {}
        self._last_raw: Dict[Tuple[Team, TowerSlot], TowerState] = {}

    def reset(self) -> None:
        self._shown.clear()
        self._last_raw.clear()

    def update(self, reading: TowerReading) -> TowerReading:
        out = []
        for t in reading.towers:
            key = (t.team, t.slot)
            prev_raw = self._last_raw.get(key, t)
            self._last_raw[key] = t
            candidate = t if t.hp >= prev_raw.hp else prev_raw  # the higher of the last two raw readings
            shown = self._shown.get(key)
            if shown is None or candidate.hp < shown.hp or candidate.max_hp != shown.max_hp:
                shown = candidate
            self._shown[key] = shown
            out.append(shown)
        return TowerReading(towers=tuple(out), confidence=reading.confidence, is_valid=reading.is_valid)


class FastHUD:
    """Unified Fast HUD orchestrator: Elixir, Towers, Hand, Screen State, and Timer."""

    def __init__(self, deck: Optional[Sequence[CanonicalCardID]] = None, tower_level: int = DEFAULT_TOWER_LEVEL) -> None:
        if tower_level not in TOWER_MAX_HP_BY_LEVEL:
            raise ValueError(f"No verified tower max HP for level {tower_level}; known: {sorted(TOWER_MAX_HP_BY_LEVEL)}")
        self.tower_level = tower_level
        self.elixir_reader = ElixirReader()
        self.tower_reader = TowerHPReader()
        self.card_reader = CardReader(known_deck=deck)
        self.timer_reader = TimerPhaseReader()
        self.hand_stabilizer = HandStabilizer()
        self.tower_stabilizer = TowerHPStabilizer()
        self._new_match_frames = 0
        self._in_match, self._lost_since = False, None

    def reset(self) -> None:
        """Forget per-match temporal state."""
        self.hand_stabilizer.reset()
        self.tower_stabilizer.reset()
        self._new_match_frames = 0

    def process(
        self,
        frame_bgr: np.ndarray,
        elapsed_s: float = 0.0,
        arena_canonical: Optional[np.ndarray] = None,
    ) -> Tuple[ElixirReading, TowerReading, HandReading, ScreenState, TimerReading]:
        h, w = frame_bgr.shape[:2]
        r = h / max(w, 1)
        boxes = SPLIT_BBOX_222 if r >= 2.0 else SPLIT_BBOX_178

        arena_crop = arena_canonical if arena_canonical is not None else warp_to_canonical_arena(frame_bgr)

        # Hand crop
        hx, hy, hw, hh = boxes["hand"]
        hand_crop = frame_bgr[int(h * hy) : int(h * (hy + hh)), int(w * hx) : int(w * (hx + hw))]

        elixir = self.elixir_reader.read(hand_crop)
        towers = self.tower_reader.read(arena_crop, tower_level=self.tower_level)
        raw_kings_down = sum(1 for t in towers.towers if t.slot == TowerSlot.KING and t.is_destroyed)
        if elixir.is_valid:  # only in-match frames feed the monotonic tower memory
            stabilized = self.tower_stabilizer.update(towers)
            # A new match: both kings stand again on screen while the memory still holds last match's fallen king.
            # The memory is monotonic, so without this it would report MATCH_OVER for the whole next match.
            held_down = sum(1 for t in stabilized.towers if t.slot == TowerSlot.KING and t.is_destroyed)
            self._new_match_frames = self._new_match_frames + 1 if raw_kings_down == 0 and held_down else 0
            if self._new_match_frames >= NEW_MATCH_FRAMES:
                self.reset()
                stabilized = self.tower_stabilizer.update(towers)
            towers = stabilized
        raw_hand = self.card_reader.read(hand_crop, current_elixir=elixir.value)
        stable = [self.hand_stabilizer.update(c) for c in raw_hand.hand]
        # A slot held on its previous card can collide with a card another slot already shows: never report a
        # duplicate, the held copy becomes UNKNOWN (the raw reading of that slot disagreed with it anyway).
        for i, c in enumerate(stable):
            if c.card_id not in (CanonicalCardID.EMPTY, CanonicalCardID.UNKNOWN) and c.card_id != raw_hand.hand[i].card_id:
                if any(o.card_id == c.card_id for j, o in enumerate(stable) if j != i):
                    stable[i] = HandCard(slot=c.slot, card_id=CanonicalCardID.UNKNOWN, elixir_cost=0, is_available=False)
        hand = HandReading(
            hand=tuple(stable),
            upcoming=self.hand_stabilizer.update(raw_hand.upcoming) if raw_hand.upcoming else None,
            confidence=raw_hand.confidence,
            is_valid=raw_hand.is_valid,
        )

        # Screen state, fail-closed (Build-a-Bot's screen_detector rule): ENTERING a match needs the match clock read
        # AND the elixir HUD, plus a legible hand and both kings standing; the lobby shows cards and pink but no clock.
        # Once in, the state is latched while the clock or the elixir bar is still on screen, with a short grace, so
        # a hidden clock (overtime banner, crown animation) does not flicker it. One king in rubble = match over.
        timer = self.timer_reader.read(frame_bgr, elapsed_s)
        kings_down = sum(1 for t in towers.towers if t.slot == TowerSlot.KING and t.is_destroyed)
        now = time.monotonic()
        if kings_down == 1:
            self._in_match, screen_state = False, ScreenState.MATCH_OVER
        elif not self._in_match:
            self._in_match = timer.clock_read and elixir.is_valid and hand.is_valid and kings_down == 0
            screen_state = ScreenState.IN_MATCH if self._in_match else ScreenState.UNKNOWN
        elif timer.clock_read or elixir.is_valid:
            self._lost_since, screen_state = None, ScreenState.IN_MATCH
        else:
            self._lost_since = self._lost_since or now
            self._in_match = now - self._lost_since < IN_MATCH_GRACE_S
            screen_state = ScreenState.IN_MATCH if self._in_match else ScreenState.UNKNOWN

        return elixir, towers, hand, screen_state, timer
