# AegisCR Phase 3 — Empirical Vision Failure Analysis (`VISION_FAILURE_ANALYSIS.md`)

**Document ID:** `DIAG-P3-FAILURE-ANALYSIS-001`  
**Branch:** `prep/phase3-live-vision-validation`  
**Date:** November 27, 2026  
**Scope:** End-to-end root-cause analysis across `aegiscr/capture/`, `aegiscr/contracts/`, `aegiscr/vision/`, and `aegiscr/state/`, backed by `VisionDiagnosticInspector` side-by-side visual diagnostics over `716` real recorded MuMu Clash Royale battle frames (`7` match directories) and `18` non-battle screens (`live_logs/*.end.png`), cross-referenced against all `28` audited defects in [PHASE_3_INDEPENDENT_AUDIT.md](PHASE_3_INDEPENDENT_AUDIT.md).

---

## 1. Evidentiary Classification & Methodology

Every technical statement in this analysis is classified under five strict evidentiary regimes:
- **`VERIFIED`**: Proven directly by source-code inspection (`file:line`), deterministic pytest execution (`tests/audit_phase3_adversarial.py`, `tests/test_vision_inspector.py`), and side-by-side visual inspection of real recorded Clash Royale frames.
- **`PARTIALLY VERIFIED`**: Behavior holds on a narrow subset of inputs (e.g., integer elixir pips on unoccluded frames) while failing its general contract.
- **`FAILED`**: Prior Phase 3 documentation claim or runtime invariant contradicted by source code and empirical output.
- **`HYPOTHESIS`**: Plausible secondary mechanism consistent with observed artifacts, pending controlled ablation during remediation.
- **`NOT YET EXECUTED` / `UNKNOWN`**: Requires an interactive live MuMu Android VM session (`is_android_started: false` at time of inspection) or an external training artifact not stored locally.

### 1.1 Data Regime Separation (Anti-Circularity Guard)

| Data Source | Frame Count | Provenance | Valid Use in This Analysis |
|---|---:|---|---|
| **Real Recorded MuMu Battle Frames** | `716` `.jpg` (`7` matches, `576x1280`) | Real MuMu Player 12 Clash Royale matches recorded on host | Empirical failure quantification & side-by-side `VisionDiagnosticInspector` visual proof (`VERIFIED`). |
| **Real Recorded Non-Battle Screens** | `18` `.png` (`live_logs/*.end.png`) + `Hasty-CR` `1080p` | Real MuMu pre-match `VS` / post-match crown screens & 16:9 captures | Non-battle `ScreenState` false-positive & multi-resolution failure proof (`VERIFIED`). |
| **Manual Human Visual Ground Truth** | `N=25` Det GT, `N=42` HUD GT, `41`-frame MOT GT | Frame-by-frame human pixel inspection | Non-circular precision/recall, HP MAE, Card Top-1, and `IDF1`/`MOTA` scoring (`VERIFIED`). |
| **Model Pseudo-Labels (`mumu_dataset/`)** | `2,000` `.jpg` + `.txt` | Auto-dumped directly from `yolo11s_cr.onnx` predictions | **Strictly excluded as ground truth** (circular model self-predictions; `DEF-P3-HIGH-08`). |
| **Live Interactive MuMu Clash Royale Session** | `0` (`VM stopped`) | `MuMuManager.exe info -v all` -> `is_android_started: false` | **`NOT YET EXECUTED — PENDING USER OPENING MUMU PLAYER & CLASH ROYALE`**. |

---

## 2. Corpus-Wide Quantitative Failure Summary (`716` Battle Frames + `18` Non-Battle Screens)

Running [inspector.py](../../aegiscr/vision/inspector.py) (`VisionDiagnosticInspector`) non-invasively across the full `716`-frame recorded MuMu battle corpus and `18` non-battle screens produced the following exact anomaly totals (`VERIFIED`):

| Measured Pipeline Metric | Corpus Total (`716` Battle Frames) | Rate / Per-Frame Mean | Expected Healthy Invariant | Linked Defects |
|---|---:|---:|---|---|
| **End-to-End Inspector + Pipeline Latency (DirectML)** | `49.18 ms` mean / `56.38 ms` P95 | `~20.3 FPS` (`48.23 ms` bare pipeline) | `<= 55 ms` P95 (`PASSED` speed, `FAILED` state quality) | `DEF-P3-MED-03` |
| **Total Raw `DetectedEntity` Boxes Emitted** | `9,618` | `13.43` dets/frame | Dynamic units/buildings/spells only | `DEF-P3-CRIT-02` |
| **Non-Tower Detections Emitted** | `3,157` | `4.41` dets/frame | Mapped to valid `CanonicalCardID` | `DEF-P3-HIGH-01` |
| **Unmapped (`CanonicalCardID.UNKNOWN`) Non-Tower Detections** | `839` (`1,106` incl. unfiltered effects) | `26.58%` (`35.07%` pre-filter) | `<= 2.0%` (`G-03`) | `DEF-P3-HIGH-01` |
| **Total `MatchState.entities` Emitted** | `11,667` | `16.29` entities/frame | Active dynamic combat entities only | `DEF-P3-CRIT-02, 06` |
| **Bogus `EntityKind.TOWER` / `*-bar` Entities in `MatchState.entities`** | **`8,207`** (`715/716` frames) | **`70.34%` of all `MatchState.entities` (`11.46`/frame)** | **`0` (`0.0%`)** (`G-02`) | `DEF-P3-CRIT-02` |
| **Ally Tower / Tower-Bar Detections Inverted to `Team.ENEMY`** | **`2,064`** (`98.7%` Ally Kings, `93.5%` Ally Princesses) | `2.88` false enemy backline threats/frame | **`0` (`0.0%`)** (`G-02`) | `DEF-P3-CRIT-02` |
| **Out-of-Bounds Entities (`not TilePoint.is_valid()`)** | **`3,499`** (`715/716` frames = `99.86%`) | **`29.99%` of all `MatchState.entities` (`4.89`/frame)** | **`0` (`0.0%`)** (`G-01`) | `DEF-P3-CRIT-01, 06` |
| **Battle Frames with Duplicate Non-`UNKNOWN` Cards in 4-Card Hand** | **`288 / 716`** (`71/169` in `match_005933`) | **`40.22%` of all battle frames** | **`0.0%`** (`G-06`) | `DEF-P3-CRIT-04` |
| **Non-Battle Screens (`live_logs/*.end.png`) Falsely Marked `IN_MATCH`** | **`18 / 18`** (`+ 103/104` extended non-battle set) | **`100.0%` false `IN_MATCH` rate** | **`0.0%` false `IN_MATCH`** (`G-07`) | `DEF-P3-CRIT-05` |

---

## 3. Subsystem-by-Subsystem Root-Cause Analysis

### 3.1 Subsystem 1 — Coordinate Geometry & Multi-Resolution Cropping (`DEF-P3-CRIT-01`, `DEF-P3-MED-01`, `DEF-P3-LOW-02`)

#### Exact Code Mechanism (`VERIFIED`)
1. In [pipeline.py](../../aegiscr/vision/pipeline.py#L64-L68), `VisionPipeline.update()` slices `arena_crop` from the full `576x1280` frame using `SPLIT_BBOX_222["arena"] = (0.020, 0.028, 0.960, 0.720)`, producing a `553x922` sub-image, **without resizing it to `ARENA_CANONICAL_WH = (576, 896)`** (which sits unused at [detector.py](../../aegiscr/vision/detector.py#L22)).
2. In [detector.py](../../aegiscr/vision/detector.py#L366-L370), `YOLO11sDetector.detect(arena_crop)` computes bounding-box torso center `(cx, cy)` inside `(w=553, h=922)` and calls:
   ```python
   tile_point = self.warp.screen_to_tile(int(cx), int(cy), screen_w=w, screen_h=h)
   ```
3. However, [BoardWarp.screen_to_tile()](../../aegiscr/contracts/geometry.py#L40-L74) is parameterized with **full-screen margins** (`left_x_ratio=0.035, right_x_ratio=0.965, top_y_ratio=0.080, bottom_y_ratio=0.780`). Passing `arena_crop` dimensions `(553, 922)` applies those full-screen margins **a second time** inside an already-cropped image:
   $$\hat{y}_{\text{tile}} = 32 \cdot \left(1 - \frac{y_{\text{crop}} - 0.080 h_{\text{crop}}}{0.700 h_{\text{crop}}}\right)$$
   Because `0.780 * 922 = 719.2 px` corresponds to `y_screen = 35 + 719.2 = 754.2 px` (`58.9%` of screen height), the entire bottom `22%` of the playable arena (`y_crop in [719, 890]`, covering Ally Princess Towers at `y_crop ≈ 747` and Ally King at `y_crop ≈ 837`) is compressed below `y_tile = 0.0` into negative out-of-bounds space (`y = -0.5` down to `-8.17`).
4. Furthermore, using torso center `cy = 0.5 * (y1 + y2)` instead of ground-contact foot `cy + 0.25 * (y2 - y1)` (`DEF-P3-MED-01`) shifts tall ground units (`Giant`, `Pekka`, `MegaKnight`) upward by `+0.8..1.2` tiles.

#### Side-by-Side Visual Diagnostic Evidence (`VERIFIED`)
- **River Crossing Offset (`match_20261123_005933/0126.74.jpg` — Render `05_hogrider_river_crossing_double_crop.diag.png`):**
  - **Raw Left Pane:** Allied Hog Rider (`px=(85, 472)`) has visually crossed the left bridge onto the **enemy grass north of the river (`y_true ≈ 17.8`)**.
  - **Annotated Center & `18x32` Tactical Map:** `#13 hog-rider->HogRider (0.79)` is projected to `tile:(1.9, 14.0)` and plotted **south of the river (`y < 16.0`) on the ally side** (`-3.8` tile downward shift).
- **Off-Board Backline Collapse (`match_20261123_005933/0006.36.jpg` — Render `01_opening_6towers_ally305hp_dup_hand.diag.png`):**
  - Allied Cannon planted in front of the King (`y_true ≈ 11.0`) plots at `tile:(9.5, 5.0)` behind the Princess line; Ally King (`px=(287, 836)`) projects off-board to `tile:(8.9, -4.1) [OOB!]`; and damaged Ally King HP bar (`0126.74.jpg`, `px=(288, 918)`) projects to `tile:(9.0, -8.1) [OOB!]`.
- **Round-Trip Self-Contradiction (`BoardWarp.tile_to_screen` -> Crop -> `detector.screen_to_tile`):**
  - Across `576x1280`, `720x1280`, and `1080x1920`, round-trip error ranges from **`4.18` to `11.31` tiles** on the ally half (`test_e02`), exceeding `PendingActionLedger.confirmation_radius_tiles = 3.0` on 100% of legal allied deployments.

---

### 3.2 Subsystem 2 — Arena Detector, Class Mapping & Side Classification (`DEF-P3-CRIT-02`, `DEF-P3-HIGH-01`, `DEF-P3-HIGH-02`, `DEF-P3-MED-01`, `DEF-P3-MED-02`)

#### Root Cause A: Tower & HUD-Bar Pollution + `side_cls_32.onnx` Out-of-Distribution Team Inversion (`DEF-P3-CRIT-02`)
- [detector.py](../../aegiscr/vision/detector.py#L130-L138) defines `TOWER_LABELS` including both structure boxes (`king-tower`, `queen-tower`, `cannoneer-tower`, `dagger-duchess-tower`) and **HUD HP-bar rectangles** (`tower-bar`, `king-tower-bar`, `dagger-duchess-tower-bar`), retains all 7 in `candidates` ([detector.py](../../aegiscr/vision/detector.py#L350-L363)), and passes their `32x32` crops into `side_cls_32.onnx`.
- In `Referencias/RoyaleBot/train_yolo11_colab.ipynb` (Cell 4, lines `243-248`), `side_cls_32.onnx` was trained with `EXCLUDE` removing all tower and bar classes. When fed blue Ally tower roofs and dark stone walls, `side_cls_32.onnx` predicts `Team.ENEMY` on **`98.73%` (`698/707`) of Ally `king-tower`**, **`93.53%` (`839/897`) of Ally `queen-tower`**, and **`58.71%` (`519/884`) of Ally `tower-bar`** detections across all `716` recorded frames.
- Every frame injects **8–12 fake `800 HP` `EntityKind.TOWER` objects** (`70.34%` of all `MatchState.entities` across the corpus!), placing 3–5 permanent `Team.ENEMY` entities on the player's own backline.

#### Root Cause B: Truncated 267-Class Vocabulary, Suffix Leaks & Wrong `EntityKind` (`DEF-P3-HIGH-01`)
- `yolo11s_cr.names.json` defines `267` classes, but [YOLO_LABEL_TO_CANONICAL](../../aegiscr/vision/detector.py#L84-L124) maps only `39` keys (`31` active + `8` dead plural aliases absent from v3).
- **14 of 46 existing `CanonicalCardID` enums (`30.4%`)** (`GOLEM`, `MEGA_MINION`, `GOBLIN_BARREL`, `DART_GOBLIN`, `GUARDS`, `POISON`, `LIGHTNING`, `ROCKET`, `TORNADO`, `FLYING_MACHINE`, `ELITE_BARBARIANS`, `WALL_BREAKERS`, `SKELETON_BARREL`, `GOBLIN_GANG`) have **zero mapping** in `detector.py`.
- `clean_label = label.split("-evolution")[0].lower()` ([detector.py](../../aegiscr/vision/detector.py#L373)) fails in two ways:
  1. Never strips `-hero` (`18` classes: `ice-wizard-hero` [`61x` in corpus], `knight-hero`, `giant-hero`, `musketeer-hero`), collapsing 100% of Hero troops to `UNKNOWN`.
  2. Falsely strips UI/effect suffixes `ice-spirit-evolution-symbol -> ICE_SPIRIT` (`TROOP`) and `tesla-evolution-shock -> TESLA` (`BUILDING`).
- `117` real Clash Royale cards (`witch`, `firecracker` [`95x` base+evo], `executioner` [`56x`], `mega-knight` [`35x`], `elixir-golem-*` [`90x`], `ram-rider` [`32x`], `bomb-tower` [`30x`], `graveyard` [`17x`], `rage` [`18x`]) are absent from both `CanonicalCardID` and `YOLO_LABEL_TO_CANONICAL`.
- `graveyard` and `rage` are omitted from `SPELL_LABELS` -> emitted as `800 HP` `EntityKind.TROOP` bodies; `axe`/`bomb`/`goblin-ball` projectiles and `46` `pad_*` classes are unfiltered (`EntityKind.PROJECTILE` is never returned anywhere).

#### Root Cause C: Missing Unit HP Bars (`hp=800/800`), Team Flips, Stacked-Unit NMS Drops & Skin/Banner FPs (`DEF-P3-HIGH-02`, `DEF-P3-MED-01`, `DEF-P3-MED-02`)
- **Uniform `800 HP` (`DEF-P3-HIGH-02`):** `"bar"` is discarded in `NON_UNIT_LABELS` ([detector.py](../../aegiscr/vision/detector.py#L170)), `hp_fraction=1.0` is hardcoded ([detector.py](../../aegiscr/vision/detector.py#L388)), and [TrackedEntity.to_entity_state()](../../aegiscr/vision/tracker.py#L92-L105) stamps `hp=800, max_hp=800, level=11` onto every Skeleton, Golem, and Spell.
- **Unfiltered `side_cls_32` Team Flips (`DEF-P3-MED-02`):** Without `own_deck` locking (any card not in player's 8-card deck must be `ENEMY`), HSV badge checks, or temporal voting (`RoyaleBot/bridge.py:48-100`), raw `side_cls_32` flips `8.18%` (`9/110`) of localized troops (e.g., Allied `HogRider` flipped to `Team.ENEMY` on `005933/0127.78.jpg`, Render `traj_85_125/..._0127.78.diag.png`) while burning `6.61 ms` CPU/frame classifying `15.4` boxes/frame (mostly towers/bars).
- **Visual Misclassifications, Occlusions & Skin FPs (`DEF-P3-MED-01`):**
  - `005933/0031.51.jpg` (Render `02_babydragon_misclassified_as_giant.diag.png`): Enemy **Baby Dragon** breathing fire misclassified as `giant -> Giant (0.59)`, while right-bridge Ally `IceGolem` is missed (`FN`).
  - `005933/0130.99.jpg` (Render `07_missed_lv15_minipekka_and_musketeer.diag.png`): Enemy Level 15 **Mini P.E.K.K.A** missed across `4/4` consecutive frames (`122..125`).
  - `102038/0000.00.jpg` (Render `08_royal_chef_turret_flying_machine_fp.diag.png`): Royal Chef Left Princess Tower turret triggers stationary `flying-machine` FP across **`38/106` (`35.8%`)** frames.
  - `065614/0056.50.jpg` (`"INIMIGO"` crown banner -> `tesla-evolution` `0.48` FP) and `005933/0094.90.jpg` (decorative grass sword -> `skeleton` `0.32` FP).
  - Pass-2 class-agnostic NMS (`iou_thres=0.55`, [detector.py](../../aegiscr/vision/detector.py#L284)) suppresses `26` stacked kiting/pig-push detections across `169` frames (`ice-spirit` + `ice-golem`), while top-HUD corner gating (`y2 < 0.13*H`, line `293`) blinds the top-right pocket (`y >= 29.5`).

---

### 3.3 Subsystem 3 — Fast HUD Suite (`DEF-P3-CRIT-03`, `DEF-P3-CRIT-04`, `DEF-P3-CRIT-05`, `DEF-P3-CRIT-11`, `DEF-P3-HIGH-06`)

```mermaid
flowchart TD
    F["RawFrame (576x1280 or 1080x1920)"] --> AC["Unresized arena_crop (553x922 or 1037x1536)"]
    AC --> TR["FIXED_TOWER_ROIS (hardcoded 576x896 ints)"]
    TR --> E1["Ally Princess ROIs shifted -20px/-498px -> 305 HP or DESTROYED (MAE 30.6%..61.0%)"]
    TR --> E2["Destroyed King rubble has color_frac < 0.04 -> 4824/4824 HP (0% recall)"]
    F --> HC["hand_crop -> CardReader & ElixirReader"]
    HC --> E3["12 hardcoded local JPGs, BGR-only argmax, cost=3 -> 40.2% dup hands, 53% Hog ID"]
    HC --> E4["Dark popup / stadium seats -> Elixir=0.0 (is_valid=True), ScreenState=IN_MATCH (100% end-screen FP)"]
```

1. **`TowerHPReader` (`DEF-P3-CRIT-03`, [hud.py](../../aegiscr/vision/hud.py#L49-L60), `#L183-L238`):**
   - **Unresized `arena_crop`:** Slices `FIXED_TOWER_ROIS` (`576x896` pixel coordinates) directly from unresized `553x922` (`576x1280`) or `1037x1536` (`1080x1920`). As visually confirmed in Render `01_opening_6towers_ally305hp_dup_hand.diag.png`, `ROI:own_left` and `ROI:own_right` land `20 px` above the HP bars on the blue crossbow roofs, reporting **full-health `3,668 HP` Ally Princess Towers as `305/3052 HP`** on frame 0 (`1,071.88 HP` / `30.62%` native MAE; `2,205.47 HP` / `61.01%` at `1080p` where `75%` of standing Princesses read `DESTROYED`).
   - **`0%` Destroyed-King Recall:** When a King Tower explodes into rubble (`065614/0161.81.jpg`, Render `11_3crown_destroyed_king_reported_4824hp.diag.png`), no HP bar exists (`color_frac < 0.04`), hitting `hud.py:202-206` (`hp_ratio = 1.0, is_destroyed = False`) -> **`0/4` (`0.0%`) recall** (`4,824/4,824 HP` reported on 3-crown defeat!). Furthermore, `color_frac >= 0.04` requires `>= 11` filled columns (`run/95 >= 0.116 > 0.05`), making `is_destroyed = (hp_ratio <= 0.05)` algebraically unreachable for any genuine left-anchored King HP bar.
   - **Hardcoded Level 11 Constants:** Ignores Level 13 (`3668`/`5832`), Royal Chef (`2703`, Render `08`), and Dagger Duchess (`3327`).
2. **`CardReader` (`DEF-P3-CRIT-04`, [hud.py](../../aegiscr/vision/hud.py#L248-L352)):**
   - Hardcodes workstation paths under `Referencias/`, loads only `12` templates, ignores `known_deck` and `current_elixir`, runs single-scale 3-channel BGR `matchTemplate` over uncropped card frames (including blue HUD borders and pink elixir drops), picks independent per-slot `argmax`, and hardcodes `elixir_cost = 3` (`4` if `UNKNOWN`).
   - **Empirical Result:** Hog 2.6 hand accuracy is **`53.0%`** (`HogRider 0/17`, `IceGolemite 0/7 -> Knight`, `Skeletons 0/6`, `EMPTY 0/9 -> Musketeer READY`); Sparky Bait accuracy is **`12.5%`**; `elixir_cost` accuracy is **`12.1%`**; grayscale uncharged `is_available` false-positive rate is **`63.6%`** (`100%` on empty blue slots); and **`288/716` (`40.22%`)** of corpus frames emit duplicate cards in hand (e.g., `3x Musketeer` in Render `01`).
3. **`ScreenState` & Dropped HUD Validity (`DEF-P3-CRIT-05`, [hud.py](../../aegiscr/vision/hud.py#L385-L394), [pipeline.py](../../aegiscr/vision/pipeline.py#L96-L110)):**
   - `ScreenState.UNKNOWN`, `MAIN_MENU`, and `LOADING` are unreachable dead code; `hud.py:393` defaults `else:` to `ScreenState.IN_MATCH`. All **`18/18` (`100.0%`)** `live_logs/*.end.png` screens (Render `cat_endscreen_...diag.png`), **`13/13`** GT non-battle screens, and pitch-black `np.zeros` frames output `ScreenState.IN_MATCH`. `VisionPipeline` discards `elixir.is_valid`, turning taskbar occlusion (`065614/0123.65.jpg`, Render `10`, true `~6.5` elixir) into certain `ally_elixir = 0.0`.
4. **`ElixirReader` (`DEF-P3-HIGH-06`, [hud.py](../../aegiscr/vision/hud.py#L108-L128)):**
   - Translucent charging pips (`H ≈ 110.7`) fail `H >= 132`, quantizing continuous elixir to integer boundaries (`0.276` continuous MAE, up to `0.98` pre-pip error); `filled_cols[-1]` hallucinates `9.45–10.0` on right-edge magenta noise/torches; and `(V >= 20) & (V <= 100)` marks real navy-blue `0`-elixir tracks (`V ≈ 113.9`) `is_valid=False` while marking dark popups `is_valid=True`.
5. **Pixel-Blind Timer (`DEF-P3-CRIT-11`, [hud.py](../../aegiscr/vision/hud.py#L395-L411)):**
   - Reads **zero pixels** from the top-right clock (`Restante: 0:47`), computing `180.0 - elapsed_s` (`7.25 s` MAE, `23.12 s` MaxErr) and entering `TRIPLE_ELIXIR` (`180s`) / `TIEBREAKER` (`240s`) **60 seconds early** vs Clash Royale's 2-minute Overtime rules (`120s..240s` `2x`, `240s..300s` `3x`).

---

### 3.4 Subsystem 4 — `ArenaByteTracker` (`DEF-P3-CRIT-06`, `DEF-P3-HIGH-03`, `DEF-P3-HIGH-04`, `DEF-P3-HIGH-05`, `DEF-P3-MED-05`)

Evaluated over the visually ground-truthed 41-frame sequence `match_20261123_005933` `frames[85..125]` (`89.46s..132.04s`, Render folder `traj_85_125/`), `ArenaByteTracker` achieved **Raw `IDF1 = 0.285`, `MOTA = -3.062`** (`83` unique track IDs, `471/801` leaked tower outputs, `6–20` ID switches):
1. **1-Frame `TRACKED` Promotion & 10-Frame `TENTATIVE` Zombies (`DEF-P3-CRIT-06`, [tracker.py](../../aegiscr/vision/tracker.py#L85), `#L237`, `#L257`):** `conf > 0.50` skips `TENTATIVE` on frame 1; tracks initialized in `TENTATIVE` (`0.40..0.50`) are emitted immediately in `update()` and **never enter `LOST`** in `mark_missed()`, persisting as frozen active ghosts for **10 consecutive missed frames** (`test_d02`).
2. **Clipped-`predict()` Self-Association Explosion (`DEF-P3-CRIT-06`, [tracker.py](../../aegiscr/vision/tracker.py#L47-L48)):** Clipping `new_y` to `[0.0, 32.0]` causes off-board detections (`king-tower-bar` at `y = -8.12`) to predict `y = 0.0` (`dist = 8.12 > 4.2`), spawning **26 duplicate track IDs in 26 frames** (`test_d05`).
3. **Cross-Kind Identity Hijacking (`DEF-P3-CRIT-06`, [tracker.py](../../aegiscr/vision/tracker.py#L64-L65), `#L118-L130`):** Zero cost penalty for mismatched `kind`/`card_id` combined with 1-frame `self.card_id = det.card_id` mutation and immutable `self.kind` produces `EntityState(kind=TOWER, card_id=Skeletons)` (`Track 39`) and `EntityState(kind=BUILDING, card_id=Skeletons)` (`Track 30`) chimeras (`test_d07`).
4. **Greedy Assignment (`DEF-P3-HIGH-03`), FPS-Dependent Pruning & `2,380 tiles/s` Velocity Spikes (`DEF-P3-HIGH-04`), Uncertainty Erasure (`DEF-P3-HIGH-05`), and Occlusion Asymmetry (`DEF-P3-MED-05`):** `_linear_assignment` uses greedy `np.argsort` instead of Kuhn-Munkres (`test_d06`); `max_lost_frames=10` spans `0.30s` at 30 FPS vs `9.6s` at `0.94 FPS` (`test_d03`); `dt_s=0.005` clamp produces `420–1,428 tiles/s` EMA spikes (`200.71 tiles/s` on real `Track 39` at 30 FPS) while `to_entity_state()` drops `velocity` completely; matching an `UNKNOWN`/low-conf box to an existing track overwrites `is_uncertain=True` to `False` (`test_e04`); and 1st-miss units freeze in place (`22.0%` of outputs) before vanishing on the 2nd miss (`test_e05`).

---

### 3.5 Subsystem 5 — `MatchState`, `BeliefTracker` & `PendingActionLedger` (`DEF-P3-CRIT-07`, `DEF-P3-CRIT-08`, `DEF-P3-CRIT-11`, `DEF-P3-LOW-03`)

1. **`BeliefTracker` Living-Unit Elixir Drain (`DEF-P3-CRIT-07`, [belief_tracker.py](../../aegiscr/state/belief_tracker.py#L118-L142)):** Deduplicates solely by `(card_id, current_time_s)` within `1.2 s` without tracking `entity_id`. Every surviving enemy troop or building (`Tombstone`, `IceWizard`, `Barbarians`) re-deducts full card cost every `1.2 s` (`36` deductions in `41` frames, pinning `opponent_elixir_mode` at `0.00–0.42` in Render `traj_85_125/..._0127.78.diag.png`), while 1-frame `side_cls_32` flips (`HogRider` frame `121`) pollute `known_opponent_deck` with the player's own cards.
2. **`PendingActionLedger` Deadlocks & Wildcard False Confirmations (`DEF-P3-CRIT-08`, [pipeline.py](../../aegiscr/vision/pipeline.py#L88-L108), [pending_ledger.py](../../aegiscr/state/pending_ledger.py#L103-L116)):** `VisionPipeline.update()` never calls `expire_stale_actions()` (leaving unconfirmed actions `SENT` forever) and never subtracts `reserved_elixir` from `ally_elixir`. Meanwhile, `check_confirmations()` confirms dropped taps against pre-existing allied units and treats `ActionCommand(card_id=UNKNOWN)` as a wildcard matching any allied entity/tower-bar within `3.0` tiles (`test_e10`).
3. **Mixed Clock Domains (`DEF-P3-CRIT-11`, [match_state.py](../../aegiscr/state/match_state.py#L111-L125)):** `MatchStateManager` feeds relative `match_time_s` (`10.0s`) to `update_time()` and wall-clock `time.time()` (`~1.795e9s`) to `register_opponent_entities()`, permanently silencing subsequent relative-time enemy spawn tracking (`test_e01`).

---

### 3.6 Subsystem 6 — Capture Bridge, `AtomicTripleBuffer` & Packaging (`DEF-P3-CRIT-09`, `DEF-P3-CRIT-10`, `DEF-P3-HIGH-07`, `DEF-P3-HIGH-08`, `DEF-P3-HIGH-09`, `DEF-P3-MED-03`, `DEF-P3-MED-04`, `DEF-P3-LOW-01`)

1. **Baseline Capture Stub & Unchecked Stale/`None` Inputs (`DEF-P3-CRIT-09`, `DEF-P3-MED-04`):** In the audited Phase 3 baseline, `ScrcpyStreamBridge` (`source.py:77-107`) was a 31-line stub (`published_frames=0`), `VisionPipeline.update(None)` crashed with `AttributeError`, `VisionPipeline.update(frame)` ignored `frame.is_stale()` (`60,000 ms` stale frames accepted), and `RecordedMatchSource` stamped `time.time()` compressing `177.65 s` matches by `31.8x` at 30 FPS.
2. **`AtomicTripleBuffer` Duplicate Re-Consumption & Stall Spin-Lock (`DEF-P3-CRIT-10`, [triple_buffer.py](../../aegiscr/capture/triple_buffer.py#L126-L146)):** Once 3 frames populate `_slots`, `_slots[_ready_slot_idx] is None` stays `False`, skipping `_frame_available.wait(timeout_s)` when `_has_new_ready` is `False` — re-consuming `68.5%` duplicate frames at 100 Hz polling (`dt=0` velocity spikes) and spin-locking CPU once `age_ms > max_age_ms`.
3. **Standalone Portability, Test Permissiveness & Prior Doc Drift (`DEF-P3-HIGH-07, 08, 09`, `LOW-01`):** `opencv-python` and `onnxruntime` were omitted from core `[project].dependencies` in [pyproject.toml](../../pyproject.toml#L14-L30); missing `Referencias/` broke `15/25` Phase 3 tests; permissive bounds (`-5.0 <= y <= 35.0`) masked broken projections; and prior Phase 3 docs claimed unimplemented mitigations (`VIS-001..006`) and unmeasured numbers (`842 MB` VRAM vs `197.00 MiB` actual).

---

## 4. Failure Propagation Cascade Into Blocked Phase 4 Modules

| Root Defect Cluster | Corrupted `MatchState` Field | Downstream Phase 4 Failure Mode (Why Phase 4 Remains Blocked) |
|---|---|---|
| `CRIT-01` + `CRIT-02` | `entities` (`y = -8.1..14.0`, `70.3%` `TOWER`, `98.7%` Ally King `ENEMY`) | `TacticalAnalyzer` triggers perpetual false emergency defense on own towers while misplacing river-crossing pushes onto the wrong board half. |
| `CRIT-03` + `CRIT-04` + `CRIT-05` | `towers`, `hand`, `ally_elixir`, `screen_state` | `StateAssembler` & `LegalPlacementMask` act on non-battle menus/end-screens, misread playable cards/costs on `87.9%` of slots, and miscompute lethal spell/crown state. |
| `CRIT-06` + `HIGH-03..05` | `entities` (`IDF1=0.285`, chimeras, `0` velocity, erased uncertainty) | `KinematicPredictor` lacks valid velocity vectors, suffers `200..2,380 tiles/s` spikes, and treats `TENTATIVE` zombies as real blockers. |
| `CRIT-07` + `CRIT-08` + `CRIT-11` | `belief`, `pending_actions`, `phase` | `OpponentProfiler` drains opponent elixir to `0.00` on surviving buildings, injects allied cards into opponent deck, and deadlocks `reserved_elixir`. |
