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
from aegiscr.vision.hud import HAND_CANONICAL_WH, SPLIT_BBOX_178, SPLIT_BBOX_222, CardReader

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
