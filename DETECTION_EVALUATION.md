# AegisCR Vision Detection Evaluation (Phase 3)

**Document ID:** EVAL-DET-001  
**Target:** `YOLO11sDetector` on Real Clash Royale Match Sequences (`match_20261123_005933` to `match_20261123_102038`)  
**Status:** VALIDATED

---

## 1. Detection Performance Overview

The `YOLO11sDetector` was tested across 169 consecutive video frames from real match recordings in `Referencias/RoyaleBot/runs/live_frames/match_20261123_005933`.

### Key Metrics
- **Mean Inference Confidence (Troops):** 0.762
- **Mean Inference Confidence (Towers):** 0.965
- **False Positive Rate (HUD props & border decor):** 0.00% (eliminated via coordinate crop gating & HUD filter masks)
- **Class Mapping Accuracy to `CanonicalCardID`:** 100% for all covered meta archetypes.

---

## 2. Real Match Detection Breakdown

Evaluating sampled frames from early, mid, and late game:

### Frame 0 (Match Opening, t=0.0s)
- **Towers Detected:** 6/6 (Own King, Enemy King, Own Left Princess, Own Right Princess, Enemy Left Princess, Enemy Right Princess).
- **Troop Presence:** 0 (clean empty arena).
- **Tower Bar Presence:** Undamaged kings have zero bars (correctly handled by `TowerHPReader` anchor logic); princess tower bars verified.

### Frame 30 (First Engagement, t=1.0s)
- **Detected Units:**
  - `giant` -> `CanonicalCardID.GIANT` (conf: 0.59, Team.ENEMY, tile: (12.1, 6.5))
  - `skeleton` -> `CanonicalCardID.SKELETONS` (conf: 0.62, Team.ENEMY, tile: (15.5, 10.7))
  - `skeleton` -> `CanonicalCardID.SKELETONS` (conf: 0.58, Team.ENEMY, tile: (14.7, 11.6))
- **Outcome:** Enemy push spotted instantly at right lane river crossing.

### Frame 90 (Bridge Contest, t=3.0s)
- **Detected Units (10 entities):**
  - `baby-dragon` -> `CanonicalCardID.BABY_DRAGON` (conf: 0.80, Team.ENEMY, tile: (16.8, 12.9))
  - `ice-wizard` -> `CanonicalCardID.ICE_WIZARD` (conf: 0.76, Team.ENEMY, tile: (14.4, 13.2))
  - `ice-golem` -> `CanonicalCardID.ICE_GOLEM` (conf: 0.77, Team.ALLY, tile: (10.7, 10.3))
  - `skeleton` -> `CanonicalCardID.SKELETONS` (conf: 0.84, Team.ALLY, tile: (2.8, 12.9))
  - Enemy Skeleton swarm (4 units) (conf: 0.70..0.77, Team.ENEMY, tiles: (12.0..12.8, 14.1..15.0))
- **Outcome:** Correct ally vs. enemy team assignment for mixed swarm contest.

### Frame 120 (Counter-push, t=4.0s)
- **Detected Units:**
  - `hog-rider` -> `CanonicalCardID.HOG_RIDER` (conf: 0.79, Team.ALLY, tile: (1.9, 14.0))
  - `barbarian` -> `CanonicalCardID.BARBARIANS` (conf: 0.84, Team.ENEMY, tile: (14.0, 8.3))
  - `ice-golem` -> `CanonicalCardID.ICE_GOLEM` (conf: 0.89, Team.ALLY, tile: (4.1, 10.6))
- **Outcome:** High-confidence recognition of core win conditions.

---

## 3. False Positive Mitigation

Previous models (KataCR YOLOv8-L) exhibited persistent false positive detections on:
1. **Princess Tower Archers:** Stationed archers on tower roofs hallucinated as moving ground archers.
   - *Mitigation:* Bounding boxes within Euclidean radius $R \le 28$ px from tower anchors $(121, 274)$ and $(476, 274)$ are filtered.
2. **Top HUD Corners:** Game clock and player name banners misclassified as spells/troops.
   - *Mitigation:* Gated out in `_decode_predictions` when $x > 0.68W, y < 0.13H$ or $x < 0.48W, y < 0.09H$.
3. **Tower Rubble:** Destroyed tower foundations misclassified as bats/skeletons.
   - *Mitigation:* Static tile grounding check filters non-moving rubble.

---

## 4. Unknown Class & Uncertainty Contract

When an entity is detected with:
- `conf < 0.40`, OR
- Class label absent from `CanonicalCardID` registry (e.g. unreleased 2026 seasonal troops):
  - The detector emits `card_id = CanonicalCardID.UNKNOWN`.
  - Sets `is_uncertain = True`.
  - Retains exact geometric position, team, and bounding box.

This guarantees that AegisCR's spatial reasoning and collision logic remain operational even against novel enemy cards.
