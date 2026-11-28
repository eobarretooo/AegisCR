"""DEF-P3-CRIT-04: hand cards vs ground truth read by eye (2026-11-28), 27 frames from 6 matches incl. live 720x1280.

Every frame uses the same Hog 2.6 deck. Slots: (card, coloured=playable). None = next card not legible.
Thresholds were tuned on these frames (in-sample); a held-out multi-deck set is still missing.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from aegiscr.contracts.primitives import CanonicalCardID
from aegiscr.evaluation import load_split
from aegiscr.state.belief_tracker import CARD_ELIXIR_COSTS
import numpy as np

from aegiscr.contracts.primitives import ScreenState
from aegiscr.vision.hud import HAND_CANONICAL_WH, SPLIT_BBOX_178, SPLIT_BBOX_222, CardReader, ElixirReader, FastHUD

REPO = Path(__file__).resolve().parents[1]
HOG_26 = tuple(CanonicalCardID[c] for c in ("THE_LOG", "HOG_RIDER", "FIREBALL", "ICE_SPIRIT", "CANNON", "SKELETONS", "MUSKETEER", "ICE_GOLEM"))
_HAND_ROWS = load_split("hand", only_available=False)
HAND_GT = {r["frame"]: ([(sl["card"], sl["playable"]) for sl in r["slots"]], r["next"]) for r in _HAND_ROWS}
# Loading screens from the same corpus (used by the screen-state tests).
NON_BATTLE_FRAMES = [r["frame"] for r in load_split("non_battle", only_available=False)]


def _hand_crop(path: str):
    img = cv2.imread(str(REPO / path))
    h, w = img.shape[:2]
    x, y, bw, bh = (SPLIT_BBOX_222 if h / w >= 2.0 else SPLIT_BBOX_178)["hand"]
    return cv2.resize(img[int(h * y) : int(h * (y + bh)), int(w * x) : int(w * (x + bw))], HAND_CANONICAL_WH)


@pytest.fixture(scope="module")
def frames():
    found = {p: gt for p, gt in HAND_GT.items() if (REPO / p).exists()}
    if not found:
        pytest.skip("no local GT frames")
    return found


def test_hand_cards_match_ground_truth_with_known_deck(frames) -> None:
    reader = CardReader(known_deck=HOG_26)
    if not reader.templates:
        pytest.skip("no local card templates")
    ok = total = avail_ok = next_ok = next_total = 0
    for path, (slots, upcoming) in frames.items():
        reading = reader.read(_hand_crop(path))
        ids = [c.card_id for c in reading.hand if c.card_id not in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY)]
        assert len(ids) == len(set(ids)), path
        for (card, coloured), got in zip(slots, reading.hand):
            total += 1
            ok += got.card_id == CanonicalCardID[card]
            avail_ok += got.is_available == coloured
            if got.card_id in CARD_ELIXIR_COSTS:
                assert got.elixir_cost == CARD_ELIXIR_COSTS[got.card_id]
        if upcoming:
            next_total += 1
            next_ok += reading.upcoming.card_id == CanonicalCardID[upcoming]
    print(f"hand id {ok}/{total}, availability {avail_ok}/{total}, next {next_ok}/{next_total}")
    assert ok / total >= 0.98
    assert avail_ok == total
    assert next_ok / next_total >= 0.95


# Integer elixir shown on the drop for each GT frame (read by eye).
ELIXIR_DIGIT = {r["frame"]: r["elixir_digit"] for r in _HAND_ROWS}


def test_elixir_integer_matches_drop_digit(frames) -> None:
    """HIGH-06: floor(reading) == digit; one known miss is a white pip-completion flash (005933/0151.23 read 3.67 vs 4)."""
    hits = sum(
        int(ElixirReader.read(_hand_crop(p)).value + 1e-6) == ELIXIR_DIGIT[p] and ElixirReader.read(_hand_crop(p)).is_valid
        for p in frames
    )
    assert hits >= len(frames) - 1


def test_elixir_invalid_off_hud() -> None:
    for img in (np.zeros((200, 600, 3), np.uint8), np.random.default_rng(0).integers(0, 255, (200, 600, 3), dtype=np.uint8)):
        assert ElixirReader.read(img).is_valid is False
    for path in NON_BATTLE_FRAMES:
        if (REPO / path).exists():
            assert ElixirReader.read(_hand_crop(path)).is_valid is False


def test_non_battle_screens_never_in_match() -> None:
    """CRIT-05 / G-07: end screens, loading screens and black frames are never IN_MATCH."""
    hud = FastHUD()
    shots = sorted((REPO / "Referencias/RoyaleBot/runs/live_logs").glob("*.end.png"))
    shots += [REPO / p for p in NON_BATTLE_FRAMES if (REPO / p).exists()]
    states = [hud.process(cv2.imread(str(f)))[3] for f in shots]
    states.append(hud.process(np.zeros((1280, 576, 3), np.uint8))[3])
    assert ScreenState.IN_MATCH not in states


def test_battle_frames_are_in_match(frames) -> None:
    hud = FastHUD(deck=HOG_26)
    states = [hud.process(cv2.imread(str(REPO / p)))[3] for p in frames]
    assert states.count(ScreenState.IN_MATCH) == len(states)


def test_hand_stabilizer_holds_one_frame_readings() -> None:
    from aegiscr.contracts.primitives import CardSlot
    from aegiscr.contracts.schemas import HandCard
    from aegiscr.vision.hud import HandStabilizer

    stab = HandStabilizer()
    card = lambda c, ok=True: HandCard(slot=CardSlot.SLOT_0, card_id=CanonicalCardID[c], elixir_cost=1, is_available=ok)
    assert stab.update(card("EMPTY", False)).card_id == CanonicalCardID.EMPTY
    blip = stab.update(card("MUSKETEER"))  # one frame of a card sliding in
    assert blip.card_id == CanonicalCardID.EMPTY and blip.is_available is False
    assert stab.update(card("THE_LOG")).card_id == CanonicalCardID.EMPTY  # different reading, still unconfirmed
    assert stab.update(card("THE_LOG")).card_id == CanonicalCardID.THE_LOG  # 2nd consecutive reading
    assert stab.update(card("EMPTY", False)).card_id == CanonicalCardID.EMPTY  # emptying is immediate


# Live Gate 3 sequence (2026-11-28, run 1 frames 18-45): Ice Spirit stays selected (lifted) in slot 1 throughout;
# a Cannon slides into slot 0 around frame 23 and a Log around frame 42 (read by eye from the renders).
def test_live_selected_and_sliding_cards() -> None:
    frames = sorted((REPO / "Referencias/aegiscr_eval/live_720x1280").glob("anim_*.png"))
    if not frames:
        pytest.skip("no local live animation frames")
    hud = FastHUD(deck=HOG_26, tower_level=13)
    readings = [hud.process(cv2.imread(str(f)))[2].hand for f in frames]
    assert all(h[1].card_id == CanonicalCardID.ICE_SPIRIT for h in readings)
    slot0 = [h[0].card_id for h in readings]
    allowed = {CanonicalCardID.EMPTY, CanonicalCardID.CANNON, CanonicalCardID.THE_LOG, CanonicalCardID.UNKNOWN}
    assert set(slot0) <= allowed, set(slot0)


def test_tower_hp_stabilizer_ignores_covered_bars() -> None:
    """A tower bar hidden by a troop reads full for a frame; the shown HP must stay at the confirmed lower value."""
    from aegiscr.contracts.primitives import Team, TowerSlot
    from aegiscr.contracts.schemas import TowerState
    from aegiscr.vision.hud import TowerHPStabilizer, TowerReading

    stab = TowerHPStabilizer()
    read = lambda hp: TowerReading(towers=(TowerState(TowerSlot.LEFT_PRINCESS, Team.ALLY, hp, 3668),), confidence=1.0, is_valid=True)
    shown = [stab.update(read(hp)).towers[0].hp for hp in (3668, 3128, 3128, 3668, 3128, 2797, 3128, 2797, 2797)]
    # a one-frame dip is ignored, a covered bar (3668) never raises it, two agreeing frames lower it
    assert shown == [3668, 3668, 3128, 3128, 3128, 3128, 3128, 3128, 2797]


def test_stabilized_hand_never_duplicates() -> None:
    """Live soak found 1/3000 frames with a duplicate: a held slot must not repeat a card another slot shows."""
    from aegiscr.contracts.primitives import CardSlot
    from aegiscr.contracts.schemas import HandCard
    from aegiscr.vision.hud import HandReading

    hud = FastHUD(deck=HOG_26)
    raw = lambda a, b: HandReading(
        hand=(HandCard(CardSlot.SLOT_0, CanonicalCardID[a], 1, True), HandCard(CardSlot.SLOT_1, CanonicalCardID[b], 1, True)),
        upcoming=None, confidence=1.0, is_valid=True,
    )
    for a, b in (("HOG_RIDER", "ICE_SPIRIT"), ("CANNON", "HOG_RIDER")):
        hud.card_reader.read = lambda *_a, _x=a, _y=b, **_k: raw(_x, _y)
        hud.process(np.zeros((1280, 576, 3), np.uint8))
    # slot 0 is still held on HOG_RIDER (new readings disagree) while slot 1 confirms HOG_RIDER
    hud.card_reader.read = lambda *_a, **_k: raw("THE_LOG", "HOG_RIDER")
    hand = hud.process(np.zeros((1280, 576, 3), np.uint8))[2].hand
    ids = [c.card_id for c in hand if c.card_id not in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY)]
    assert len(ids) == len(set(ids))
