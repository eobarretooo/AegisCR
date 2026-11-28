"""DEF-P3-CRIT-04: hand cards vs ground truth read by eye (2026-11-28), 27 frames from 6 matches incl. live 720x1280.

Every frame uses the same Hog 2.6 deck. Slots: (card, coloured=playable). None = next card not legible.
Thresholds were tuned on these frames (in-sample); a held-out multi-deck set is still missing.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pytest

from aegiscr.contracts.primitives import CanonicalCardID
from aegiscr.state.belief_tracker import CARD_ELIXIR_COSTS
import numpy as np

from aegiscr.contracts.primitives import ScreenState
from aegiscr.vision.hud import HAND_CANONICAL_WH, SPLIT_BBOX_178, SPLIT_BBOX_222, CardReader, ElixirReader, FastHUD

REPO = Path(__file__).resolve().parents[1]
HOG_26 = tuple(CanonicalCardID[c] for c in ("THE_LOG", "HOG_RIDER", "FIREBALL", "ICE_SPIRIT", "CANNON", "SKELETONS", "MUSKETEER", "ICE_GOLEM"))
HAND_GT = {
    "Referencias/RoyaleBot/runs/live_frames/match_20261122_230243/0012.72.jpg": ([("THE_LOG", True), ("HOG_RIDER", True), ("EMPTY", False), ("FIREBALL", True)], 'ICE_SPIRIT'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261122_230243/0042.74.jpg": ([("FIREBALL", False), ("HOG_RIDER", False), ("ICE_SPIRIT", True), ("MUSKETEER", False)], None),
    "Referencias/RoyaleBot/runs/live_frames/match_20261122_230243/0072.89.jpg": ([("FIREBALL", False), ("HOG_RIDER", False), ("CANNON", True), ("EMPTY", False)], 'ICE_SPIRIT'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261122_230243/0102.33.jpg": ([("FIREBALL", False), ("HOG_RIDER", False), ("MUSKETEER", False), ("CANNON", True)], None),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005514/0017.07.jpg": ([("HOG_RIDER", True), ("THE_LOG", True), ("FIREBALL", True), ("ICE_GOLEM", True)], 'SKELETONS'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005514/0061.38.jpg": ([("MUSKETEER", False), ("THE_LOG", True), ("FIREBALL", False), ("HOG_RIDER", False)], None),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005514/0105.66.jpg": ([("MUSKETEER", False), ("EMPTY", False), ("FIREBALL", False), ("HOG_RIDER", False)], 'CANNON'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005514/0149.11.jpg": ([("HOG_RIDER", False), ("ICE_SPIRIT", True), ("FIREBALL", False), ("ICE_GOLEM", True)], 'SKELETONS'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/0016.93.jpg": ([("MUSKETEER", True), ("ICE_GOLEM", True), ("ICE_SPIRIT", True), ("SKELETONS", True)], 'THE_LOG'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/0062.14.jpg": ([("HOG_RIDER", True), ("FIREBALL", True), ("CANNON", True), ("ICE_GOLEM", True)], 'SKELETONS'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/0106.30.jpg": ([("THE_LOG", True), ("FIREBALL", False), ("MUSKETEER", False), ("HOG_RIDER", False)], None),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/0151.23.jpg": ([("THE_LOG", True), ("FIREBALL", True), ("SKELETONS", True), ("CANNON", True)], 'ICE_GOLEM'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_065614/0016.40.jpg": ([("CANNON", True), ("HOG_RIDER", True), ("FIREBALL", True), ("ICE_GOLEM", True)], 'THE_LOG'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_065614/0057.55.jpg": ([("CANNON", True), ("THE_LOG", True), ("FIREBALL", True), ("HOG_RIDER", True)], 'ICE_GOLEM'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_065614/0099.93.jpg": ([("MUSKETEER", False), ("THE_LOG", True), ("FIREBALL", False), ("HOG_RIDER", False)], 'ICE_SPIRIT'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_065614/0141.22.jpg": ([("EMPTY", False), ("ICE_SPIRIT", True), ("FIREBALL", True), ("THE_LOG", True)], 'MUSKETEER'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_102022/0000.00.jpg": ([("SKELETONS", True), ("HOG_RIDER", True), ("MUSKETEER", True), ("ICE_GOLEM", True)], 'FIREBALL'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_102022/0001.03.jpg": ([("SKELETONS", True), ("HOG_RIDER", True), ("MUSKETEER", True), ("ICE_GOLEM", True)], 'FIREBALL'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_102022/0002.06.jpg": ([("SKELETONS", True), ("HOG_RIDER", True), ("MUSKETEER", True), ("ICE_GOLEM", True)], 'FIREBALL'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_102022/0003.12.jpg": ([("SKELETONS", True), ("HOG_RIDER", True), ("MUSKETEER", True), ("ICE_GOLEM", True)], 'FIREBALL'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_102038/0010.41.jpg": ([("CANNON", False), ("FIREBALL", False), ("THE_LOG", True), ("EMPTY", False)], 'HOG_RIDER'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_102038/0038.22.jpg": ([("ICE_SPIRIT", True), ("FIREBALL", False), ("MUSKETEER", False), ("HOG_RIDER", False)], 'THE_LOG'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_102038/0064.86.jpg": ([("ICE_GOLEM", True), ("FIREBALL", False), ("MUSKETEER", False), ("HOG_RIDER", False)], 'ICE_SPIRIT'),
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_102038/0092.66.jpg": ([("ICE_GOLEM", True), ("FIREBALL", False), ("MUSKETEER", False), ("HOG_RIDER", False)], 'ICE_SPIRIT'),
    "Referencias/aegiscr_eval/live_720x1280/live_0.png": ([("HOG_RIDER", False), ("CANNON", True), ("ICE_GOLEM", True), ("ICE_SPIRIT", True)], 'THE_LOG'),
    "Referencias/aegiscr_eval/live_720x1280/live_2.png": ([("EMPTY", False), ("EMPTY", False), ("FIREBALL", False), ("MUSKETEER", False)], 'CANNON'),
    "Referencias/aegiscr_eval/live_720x1280/live_4.png": ([("HOG_RIDER", True), ("ICE_SPIRIT", True), ("SKELETONS", True), ("MUSKETEER", True)], 'THE_LOG'),
}
# Loading screens from the same corpus (used by the screen-state tests).
NON_BATTLE_FRAMES = [
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005509/0000.00.jpg",
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005509/0000.00.jpg",
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005509/0000.00.jpg",
    "Referencias/RoyaleBot/runs/live_frames/match_20261123_005509/0000.00.jpg",
]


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
ELIXIR_DIGIT = dict(zip(HAND_GT, [4, 2, 3, 3, 6, 2, 3, 3, 6, 5, 2, 4, 5, 4, 3, 5, 8, 8, 9, 9, 2, 3, 2, 3, 3, 1, 7]))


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
