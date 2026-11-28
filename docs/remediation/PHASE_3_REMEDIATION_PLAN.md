# AegisCR Phase 3 — Prioritized Remediation Specification (`PHASE_3_REMEDIATION_PLAN.md`)

**Document ID:** `PLAN-P3-REMEDIATION-001`  
**Branch:** `prep/phase3-live-vision-validation`  
**Date:** November 27, 2026  
**Scope:** Complete dependency-ordered remediation engineering plan (`P0 -> P1 -> P2 -> P3`) covering **all 28 audited defects** (`11 Critical`, `9 High`, `5 Medium`, `3 Low`) identified in [PHASE_3_INDEPENDENT_AUDIT.md](../audits/PHASE_3_INDEPENDENT_AUDIT.md) and [VISION_FAILURE_ANALYSIS.md](../audits/VISION_FAILURE_ANALYSIS.md), preserving all `10` mandatory quantitative Go/No-Go gates (`G-01..G-10`) from [PHASE_4_READINESS_DECISION.md](../audits/PHASE_4_READINESS_DECISION.md) unaltered.

> [!IMPORTANT]
> **Compliance & License Boundary (`VERIFIED`):** All recommended solutions operate strictly via external pixel capture, pure `onnxruntime` (MIT) + OpenCV (Apache-2.0) inference (avoiding runtime `ultralytics` AGPL-3.0 copyleft linkage), and clean-room Ponytail re-implementations of verified patterns (`KataCR` [MIT], `ClashRoyaleBuildABot` [MIT], `Hasty-CR` [MIT], `RoyaleGym` [MIT], 1st-party `RoyaleBot`, and clean-room mathematical concepts from unlicensed `ClashAI` — zero verbatim unlicensed code copy). `cr-memory-reader` and `Hasty-CR/scripts/gamestate/memread.py` are strictly excluded from implementation: **zero memory reading, process injection, Frida scripts, or internal game hooks are permitted.**

---

## 1. Execution Dependency DAG (`P0 -> P1 -> P2 -> P3`)

Remediation waves are strictly acyclic so lower-level timing, buffer, and coordinate invariants stabilize before higher-level HUD, tracker, belief, and dataset calibrations are tuned:

```mermaid
flowchart LR
    P0A["P0 Wave A: Clocks, Buffer & Live Capture\n(CRIT-09, CRIT-10, CRIT-11a)"] --> P0B["P0 Wave B: 576x896 Arena Norm & BoardWarp\n(CRIT-01)"]
    P0B --> P0C["P0 Wave C: Tower Filter, TowerHP, Hand & ScreenState\n(CRIT-02, CRIT-03, CRIT-04, CRIT-05, CRIT-11b)"]
    P0C --> P0D["P0 Wave D: Tracker Lifecycle, Belief IDs & Ledger\n(CRIT-06, CRIT-07, CRIT-08)"]
    P0D --> P1["P1: Full 267 Catalog, Hybrid Side/HP, Elixir, Packaging & GT Dataset\n(HIGH-01..09)"]
    P1 --> P2["P2: Stacked NMS, Async CPU||GPU, Replay Clock & Occlusion State\n(MED-01..05)"]
    P2 --> P3["P3: Pytest 10 Fixtures, Dead-Code Cleanup & Config Wiring\n(LOW-01..03)"]
```

| Priority Tier | Defect Count | Covered Audit IDs | Gate Purpose |
|---|---:|---|---|
| **`P0` — Critical Blockers** | `11` | `DEF-P3-CRIT-01` .. `DEF-P3-CRIT-11` | Eliminates spatial OOB collapse, tower entity leaks, HUD hallucinations, tracker zombies, belief elixir drain, ledger deadlocks, buffer re-reads, and stub capture. |
| **`P1` — High Accuracy & Reproducibility** | `9` | `DEF-P3-HIGH-01` .. `DEF-P3-HIGH-09` | Restores 267-class catalog, unit HP/velocity, Kuhn-Munkres assignment, time-based pruning, uncertainty propagation, continuous elixir, standalone packaging, `N>=300` human GT dataset, and doc truth. |
| **`P2` — Medium Robustness & Latency** | `5` | `DEF-P3-MED-01` .. `DEF-P3-MED-05` | Resolves stacked-unit NMS drops, hybrid `own_deck`+HSV side voting, parallel CPU\|\|DirectML execution (`~35 ms`), offline timestamp replay, and explicit occlusion telemetry. |
| **`P3` — Low Hygiene & Alignment** | `3` | `DEF-P3-LOW-01` .. `DEF-P3-LOW-03` | Eliminates `PytestRemovedIn10Warning`s, dead constants/branches, and protocol/config naming drift. |

---

## 2. Priority `P0` — Critical Phase-4 Blockers (`11` Defects)

### `DEF-P3-CRIT-01` — Double-Cropped `BoardWarp` Coordinate Projection
1. **(1) Original Audit ID:** `DEF-P3-CRIT-01`
2. **(2) Affected File & Function:** `aegiscr/vision/pipeline.py` (`VisionPipeline.update`), `aegiscr/vision/detector.py` (`YOLO11sDetector.detect`), `aegiscr/contracts/geometry.py` (`BoardWarp.screen_to_tile`, `BoardWarp.tile_to_screen`)
3. **(3) Root Cause:** `VisionPipeline.update()` crops the full screen via `SPLIT_BBOX_222["arena"]` (`553x922`) without resizing to `(576, 896)`, and `YOLO11sDetector.detect()` passes cropped `(w, h)` into full-screen `BoardWarp.screen_to_tile()`, applying full-screen margin ratios `(0.035..0.965, 0.080..0.780)` a second time.
4. **(4) Evidence Found:** Shifts river `-3.94` tiles (`y=16.0 -> 12.06`), Hog Rider across river (`0126.74.jpg`, `y_true ≈ 17.8`) to `y=14.04`, Ally King (`0006.36.jpg`) off-board to `y=-4.50` (`3,499` OOB entities across `715/716` corpus frames), and creates `4.18–11.31` tile round-trip mismatch (`test_e02`).
5. **(5) Recommended Solution:** Adopt the verified `KataCR` (`katacr/build_dataset/constant.py:50,85`) and `RoyaleBot` (`vision.py:43,87-96`) canonical pipeline: crop `arena_crop` once per aspect profile (`2.22` vs `1.78`), resize once to `ARENA_CANONICAL_WH = (576, 896)`, map `(cx, foot_y)` via `BoardWarp.arena_crop_to_tile()` using calibrated `ARENA_GRID_XYXY = (0.0, 77.5, 576.0, 848.0)` (`foot_y = cy + 0.25 * (y2 - y1)` for ground units per `RoyaleBot/bridge.py:45`), and make full-screen `tile_to_screen` / `screen_to_tile` exact mathematical inverses parameterized by `(SPLIT_BBOX, ARENA_GRID_XYXY)`.
6. **(6) Dependencies:** None (foundational spatial fix).
7. **(7) Required Tests:** `tests/audit_phase3_adversarial.py::test_e02` (updated to assert `<= 0.35` RMSE), multi-resolution (`576x1280`, `720x1280`, `1080x1920`) round-trip bijection tests, and landmark projection tests on crown tower centers + bridge centers.
8. **(8) Objective Pass Criterion:** **`G-01`** — Landmark tile projection RMSE `<= 0.35` tiles, MaxErr `<= 0.60` tiles, and `100%` `TilePoint.is_valid()` across `576x1280`, `720x1280`, and `1080x1920`.
9. **(9) Regression Risk:** Existing hardcoded test `test_phase3_pipeline.py:94` (`TilePoint(1.9, 14.0)` asserting the buggy double-cropped Hog Rider coordinate) will intentionally fail and must be updated to true river-crossed tile coordinates (`~17.8`).

---

### `DEF-P3-CRIT-02` — Tower & HUD-Bar Entity Pollution + 96% Ally Tower Team Inversion
1. **(1) Original Audit ID:** `DEF-P3-CRIT-02`
2. **(2) Affected File & Function:** `aegiscr/vision/detector.py` (`YOLO11sDetector.TOWER_LABELS`, `YOLO11sDetector.detect`, `YOLO11sDetector._classify_sides_batch`)
3. **(3) Root Cause:** All 7 `TOWER_LABELS` (including HUD HP-bar classes `tower-bar`, `king-tower-bar`, `dagger-duchess-tower-bar`) are emitted into `DetectedEntity` (`hp=800/800, card_id=UNKNOWN`) and passed to `side_cls_32.onnx`, which excluded all tower/bar classes during training (`train_yolo11_colab.ipynb:243-248`).
4. **(4) Evidence Found:** Across `716` recorded frames, `8,207 / 11,667` (`70.34%`) of all `MatchState.entities` are bogus `EntityKind.TOWER` objects, with `98.73%` (`698/707`) of Ally `king-tower` and `93.53%` (`839/897`) of Ally `queen-tower` boxes inverted to `Team.ENEMY` (`test_d10`, `test_e03`).
5. **(5) Recommended Solution:** Follow `CRBAB` (`yolo11_unit_detector.py:56-66`) and `RoyaleBot` (`vision.py:852-853`, `bridge.py:510`): exclude all `TOWER_LABELS` and `*-bar` HUD boxes from dynamic `MatchState.entities` (passing optional tower/bar detections exclusively to `TowerHPReader` as auxiliary destroyed-rubble/HP cross-checks with deterministic board-half side `cy >= 448.0 => Team.ALLY`).
6. **(6) Dependencies:** `DEF-P3-CRIT-01` (canonical `576x896` coordinate frame).
7. **(7) Required Tests:** Assert `all(e.kind != EntityKind.TOWER for e in state.entities)` across all `716` recorded frames and verify `100.0%` tower side assignment on auxiliary tower queries.
8. **(8) Objective Pass Criterion:** **`G-02`** — **`0` tower/bar entities in `MatchState.entities`** (`100.0%` tower side accuracy if queried).
9. **(9) Regression Risk:** Any test checking `len(dets)` expecting tower boxes inside dynamic unit outputs must distinguish `MatchState.towers` (`6` crown towers) from `MatchState.entities` (dynamic troops/buildings/spells).

---

### `DEF-P3-CRIT-03` — Unresized `FIXED_TOWER_ROIS`, `0%` Destroyed-King Recall & Hardcoded Level 11 HP
1. **(1) Original Audit ID:** `DEF-P3-CRIT-03`
2. **(2) Affected File & Function:** `aegiscr/vision/hud.py` (`FIXED_TOWER_ROIS`, `TowerHPReader.read`, `TowerHPReader._calculate_fill_fraction`, `FastHUD.process`)
3. **(3) Root Cause:** `FastHUD.process()` passes unresized `arena_crop` (`553x922` at `576x1280`, `1037x1536` at `1080p`, `519x768` OOB at `540p`) into `576x896` integer `FIXED_TOWER_ROIS`; `color_frac < 0.04` treats exploded King rubble identically to undamaged Kings (`hp_ratio=1.0`); and `max_hp` hardcodes Level 11 (`3052`/`4824`).
4. **(4) Evidence Found:** Tower HP MAE is `1,071.88 HP` (`30.62%`) on native `576x1280` (full Ally Princesses read `305 HP` in Render `01`), `2,205.47 HP` (`61.01%`) on `1080p` (`75%` false `DESTROYED`), and `0/4` (`0.0%`) recall on 3-crown destroyed Kings (`4824/4824 HP` in Render `11`).
5. **(5) Recommended Solution:** (a) Resize `arena_crop` to canonical `(576, 896)` before `TowerHPReader.read()`; (b) port `RoyaleBot/vision.py:421-433` left-anchored badge verification (`_king_bar_visible_fill`) so troop walkovers (`0030.64.jpg`) do not trigger false King bars; (c) fuse YOLO `king-tower` / rubble HSV check (`RoyaleBot/vision.py:354-361`) so absent `king-tower` structure sets `hp=0, is_destroyed=True`; and (d) add lightweight digit template/CRNN reading on the tower level badge + initial `t=0..3s` full-HP bar text (`KataCR/katacr/ocr_text/` / level lookup table L1–L16 + Royal Chef / Dagger Duchess / Cannoneer).
6. **(6) Dependencies:** `DEF-P3-CRIT-01` (`576x896` canonical arena resize).
7. **(7) Required Tests:** Multi-resolution tower HP evaluation across `576x1280`, `720x1280`, `1080x1920`, 3-crown destroyed King frames (`0119.47.jpg`, `0161.81.jpg`, `0174.84.jpg`), troop-behind-King occlusion (`0030.64.jpg`), and Level 13 / Royal Chef / Dagger Duchess frames.
8. **(8) Objective Pass Criterion:** **`G-05`** — **Mean HP Error `<= 3.0%`** across `576x1280`, `720x1280`, and `1080x1920`; **Destroyed Recall `= 100.0%`**.
9. **(9) Regression Risk:** Adding digit/level lookup must stay `< 2.0 ms` CPU so `FastHUD` remains within its `<= 10 ms` budget.

---

### `DEF-P3-CRIT-04` — `CardReader` Hardcoded Paths, 12-Card Limit, Duplicate Hands (`40.2%`) & Broken Cost/Availability
1. **(1) Original Audit ID:** `DEF-P3-CRIT-04`
2. **(2) Affected File & Function:** `aegiscr/vision/hud.py` (`CardReader._load_reference_icons`, `CardReader.read`)
3. **(3) Root Cause:** Hardcodes workstation paths, loads only `12` `.jpg` templates, matches raw BGR over uncropped slot borders without grayscale branch, selects independent per-slot `argmax` (allowing duplicates), hardcodes `elixir_cost=3`, and computes `sat_mean >= 42` over bright blue borders/empty slots.
4. **(4) Evidence Found:** `53.0%` Hog 2.6 accuracy (`HogRider 0/17`, `EMPTY 0/9 -> Musketeer`), `12.5%` Sparky accuracy, `12.1%` cost accuracy, `63.6%` grayscale availability FP, and duplicate hand cards on `288/716` (`40.22%`) corpus frames (`71/169 = 42.0%` in `match_005933`; `test_e07`).
5. **(5) Recommended Solution:** Port and generalize `RoyaleBot/vision.py:213-290` (`DeckCardMatcher`) + lightweight `128-D` ONNX/cosine card embedder (`KataCR/katacr/classification/`): bundle clean card templates/embeddings via `AEGISCR_ASSETS_DIR`, crop inner card artwork (`[4%..82% H, 8%..92% W]`) excluding blue borders and pink cost drops, reject empty slots via `gray.std() < 16.0` (`CanonicalCardID.EMPTY`, `is_available=False`), branch BGR vs grayscale NCC (`sat_mean >= 42` on inner art only), solve 5-slot assignment via global 1-to-1 Kuhn-Munkres (zero duplicates unless `Mirror`), populate true `CARD_ELIXIR_COSTS`, and gate `is_available = slot_colored and (ally_elixir >= cost)`.
6. **(6) Dependencies:** `DEF-P3-HIGH-01` (complete `CanonicalCardID` & `CARD_ELIXIR_COSTS`), `DEF-P3-HIGH-07` (portable asset resolution).
7. **(7) Required Tests:** `test_e07` inverted to assert `0` duplicate hand cards across `716` frames, Hog 2.6 + non-Hog multi-deck accuracy suite, grayscale uncharged & empty-slot availability tests.
8. **(8) Objective Pass Criterion:** **`G-06`** — **Card ID `>= 98.0%`**, **Cost `= 100.0%`**, **Unplayable/Empty FP `= 0.0%`**, **Duplicate Hand `= 0.0%`**.
9. **(9) Regression Risk:** Full-catalog (~115 cards) template matching in pure OpenCV would exceed `10 ms` if run naively; restrict per-frame template search to `known_deck` when locked (8 cards, `< 2 ms`) or use vectorized matrix cosine product (`128-D` embedding batch `< 1.5 ms` CPU).

---

### `DEF-P3-CRIT-05` — Non-Functional `ScreenState` Gate (`0%` Non-Battle Recall) & Discarded HUD Uncertainty
1. **(1) Original Audit ID:** `DEF-P3-CRIT-05`
2. **(2) Affected File & Function:** `aegiscr/vision/hud.py` (`FastHUD.process`), `aegiscr/vision/pipeline.py` (`VisionPipeline.update`), `aegiscr/contracts/schemas.py` (`MatchState`)
3. **(3) Root Cause:** `FastHUD.process()` never checks `hand`, treats `0`-color King ROIs on black/menu screens as `2` alive Kings, defaults `else:` to `ScreenState.IN_MATCH` (leaving `UNKNOWN`, `MAIN_MENU`, `LOADING` dead), and `VisionPipeline` discards all `is_valid`/`confidence` flags.
4. **(4) Evidence Found:** `18/18` (`100.0%`) `live_logs/*.end.png` screens (Render `cat_endscreen_...`), `13/13` GT non-battle frames, `np.zeros` black frames, and popup-occluded `0123.65.jpg` (`elixir=0.0` vs true `~6.5`) emit certain `ScreenState.IN_MATCH` (`test_e08`).
5. **(5) Recommended Solution:** Implement positive multi-anchor `ScreenState` classification (`RoyaleBot/vision.py:468-472` + `CRBAB` screen anchors): require `elixir.is_valid` **AND** `>= 2` high-confidence non-`EMPTY`/`UNKNOWN` hand slots **AND** structural arena/tower anchors for `IN_MATCH`; classify post-match `"OK"` / crown summary banners as `MATCH_OVER`, loading progress bar (`y ≈ 0.80..0.92`) as `LOADING`, lobby tabs as `MAIN_MENU`, and default all ambiguous/black/occluded frames fail-closed to `ScreenState.UNKNOWN` with `hud_valid: bool = False, hud_confidence: float` added to `MatchState` (holding last valid elixir with `hud_valid=False` on transient popup occlusion).
6. **(6) Dependencies:** `DEF-P3-CRIT-03`, `DEF-P3-CRIT-04`, `DEF-P3-HIGH-06`.
7. **(7) Required Tests:** `test_e08` updated to assert `ScreenState.UNKNOWN` on black/white/noise/occluded frames and `100%` non-`IN_MATCH` classification across all `18` `live_logs/*.end.png`, `58` `Hasty-CR` post-match screens, menus, and `VS` intro screens.
8. **(8) Objective Pass Criterion:** **`G-07`** — **Non-Battle Screen Accuracy `= 100.0%`** (`0%` false `IN_MATCH`) and `is_valid=False` / `hud_valid=False` preserved on occluded HUDs.
9. **(9) Regression Risk:** During the first `0..1.5 s` match fly-in before the card tray slides up, `ScreenState` will properly report `LOADING`/`UNKNOWN` rather than premature `IN_MATCH`; action dispatchers must gate strictly on `screen_state == ScreenState.IN_MATCH and hud_valid`.

---

### `DEF-P3-CRIT-06` — `ArenaByteTracker` Lifecycle Zombies, Clipped-`predict()` Explosion & Cross-Kind Hijacking
1. **(1) Original Audit ID:** `DEF-P3-CRIT-06`
2. **(2) Affected File & Function:** `aegiscr/vision/tracker.py` (`TrackedEntity.predict`, `TrackedEntity.update`, `TrackedEntity.mark_missed`, `_compute_cost_matrix`, `ArenaByteTracker.update`)
3. **(3) Root Cause:** `conf > 0.50` promotes to `TRACKED` on 1 frame; `TENTATIVE` (`0.40..0.50`) is returned immediately in `update()` and never transitions to `LOST` in `mark_missed()` (`10`-frame zombie); `predict()` clips `y` to `[0, 32]` causing off-board boxes to fail self-association; and `card_id` overwrites on 1 frame while `kind` stays immutable (`kind=TOWER, card_id=Skeletons`).
4. **(4) Evidence Found:** `26` tracks spawned in `26` frames on `y=-8.12` (`test_d05`), `10`-frame `TENTATIVE` zombies (`test_d02`), `TOWER/BUILDING -> Skeletons` chimeras (`test_d07`), and `IDF1 = 0.285`, `MOTA = -3.062` across `frames[85..125]` (`test_d10`).
5. **(5) Recommended Solution:** Align with `KataCR` (`katacr/yolov8/custom_trackers.py:90-145` unconfirmed vs activated pool): (a) initialize all new tracks as `TENTATIVE` (except match frame 1) and return **only** `TrackState.TRACKED` (`age_frames >= 2` consecutive hits) from `update()`; (b) immediately mark missed `TENTATIVE` tracks `TrackState.REMOVED` in `mark_missed()`; (c) enforce strict `trk.kind == det.kind` (`cost = 999.0` otherwise) and require `3`-frame majority vote hysteresis before changing a confirmed track's `card_id` or `team`; and (d) remove premature `[0, 32]` clipping inside `predict()` (already bounded once `CRIT-01` & `CRIT-02` land).
6. **(6) Dependencies:** `DEF-P3-CRIT-01`, `DEF-P3-CRIT-02`.
7. **(7) Required Tests:** `test_d01`, `test_d02`, `test_d05`, `test_d07`, `test_d10` converted into strict invariant checks + 41-frame MOT benchmark evaluation.
8. **(8) Objective Pass Criterion:** **`G-08`** — **`IDF1 >= 0.85`**, **`MOTA >= 0.75`**, **`0` `TENTATIVE` leaks**, **`0` cross-kind chimeras**.
9. **(9) Regression Risk:** Requiring `2` consecutive hits adds `1` frame (`~33–50 ms` at 20–30 FPS) of confirmation latency on brand-new spawns, well inside the `1,000 ms` Clash Royale deploy clock.

---

### `DEF-P3-CRIT-07` — `BeliefTracker` Living-Unit Elixir Drain & Team-Flip Deck Pollution
1. **(1) Original Audit ID:** `DEF-P3-CRIT-07`
2. **(2) Affected File & Function:** `aegiscr/state/belief_tracker.py` (`BeliefTracker.register_opponent_entities`), `aegiscr/vision/pipeline.py` (`VisionPipeline.update`)
3. **(3) Root Cause:** `BeliefTracker` deduplicates spawns solely by `(ent.card_id, current_time_s)` within `1.2 s` without tracking `ent.entity_id`, charging surviving enemy units/buildings every `1.2 s` and accepting 1-frame `side_cls_32` team flips into `known_opponent_deck`.
4. **(4) Evidence Found:** `36` elixir deductions across `41` frames (`frames[85..125]`), pinning `opponent_elixir_mode` at `0.00–0.42`, filling `opponent_cycle_queue` with `('Tombstone',)*4`, and injecting allied `HogRider` (`frame 121`) into `known_opponent_deck` (`test_e03`, `test_e07`).
5. **(5) Recommended Solution:** Maintain `_registered_entity_ids: Set[int]` in `BeliefTracker` (cleared on `reset()`), deducting elixir at most once per confirmed `TrackState.TRACKED` `entity_id` while retaining the `1.2 s` multi-body swarm window (`Skeletons`, `Minions`, `Barbarians`, `GoblinGang`) AND suppressing spawned sub-units (`Skeletons` emerging within `3.5` tiles of an active enemy `Tombstone`/`Witch`/`Graveyard`, `Golemites` from `Golem`, `LavaPups` from `LavaHound`, per `ClashAI` / `VISION_SYSTEM_DESIGN.md` `OpponentPlayDetector` rules).
6. **(6) Dependencies:** `DEF-P3-CRIT-06` (stable track IDs & team hysteresis), `DEF-P3-MED-02` (`own_deck` side lock).
7. **(7) Required Tests:** Replay `frames[85..125]` asserting `Tombstone #52` deducts `3` elixir exactly once over `19` frames, spawner skeletons deduct `0` elixir, and `known_opponent_deck` contains `0` allied cards.
8. **(8) Objective Pass Criterion:** **`G-09`** — **`<= 1` deduction per `entity_id` lifetime** (`< 3%` spawner double-count rate).
9. **(9) Regression Risk:** If tracker ID switches (`IDSW`) occur mid-lane, a new `entity_id` could double-charge unless `OpponentPlayDetector` also gates new plays by deploy-zone / `is_deploying` / kinematic continuity (`dist > 3.0` tiles from recently lost same-card track).

---

### `DEF-P3-CRIT-08` — `PendingActionLedger` Unexpired Pipeline Lock, Ignored `reserved_elixir` & Wildcard False Confirmations
1. **(1) Original Audit ID:** `DEF-P3-CRIT-08`
2. **(2) Affected File & Function:** `aegiscr/vision/pipeline.py` (`VisionPipeline.update`), `aegiscr/state/pending_ledger.py` (`PendingActionLedger.mark_sent`, `PendingActionLedger.check_confirmations`)
3. **(3) Root Cause:** `VisionPipeline.update()` never calls `expire_stale_actions(now_s)` and never deducts `pending_ledger.reserved_elixir` from `ally_elixir`; `check_confirmations()` ignores pre-existing `entity_id`s and matches `ActionCommand(card_id=UNKNOWN)` against any allied entity/tower-bar.
4. **(4) Evidence Found:** Unconfirmed `SENT` actions stay pending forever past `2.5 s` (`test_e01`), and dropped taps falsely confirm on pre-existing units or stationary `tower-bar`s via the `UNKNOWN` wildcard (`test_e10`).
5. **(5) Recommended Solution:** (a) Call `self.pending_ledger.expire_stale_actions(current_time_s=now_s)` on every tick in `VisionPipeline.update()` and compute effective `ally_elixir = max(0.0, round(elixir.value - self.pending_ledger.reserved_elixir, 2))` (or expose `reserved_elixir` explicitly on `MatchState`); (b) snapshot `pre_existing_entity_ids: FrozenSet[int]` in `mark_sent()` so `check_confirmations()` only matches newly created allied non-`TOWER` tracks (`ent.entity_id not in action.pre_existing_ids`); and (c) forbid dispatching or wildcard-matching `CanonicalCardID.UNKNOWN` / `EMPTY`.
6. **(6) Dependencies:** `DEF-P3-CRIT-01` (`< 0.6` tile projection accuracy inside `3.0`-tile confirmation radius), `DEF-P3-CRIT-02`.
7. **(7) Required Tests:** `test_e01` and `test_e10` updated to verify `2.5 s` timeout expiry, `reserved_elixir` deduction/release, rejection of pre-existing units, and rejection of `UNKNOWN` wildcards.
8. **(8) Objective Pass Criterion:** **`G-09`** — **`0%` false confirmations** on pre-existing/unknown/tower entities; expired `SENT` actions pruned deterministically at timeout.
9. **(9) Regression Risk:** When two identical cards are played via `Mirror` within `1.5 s`, `pre_existing_ids` cleanly separates the 1st body from the 2nd body as long as each `mark_sent` snapshots active IDs at dispatch time.

---

### `DEF-P3-CRIT-09` — `ScrcpyStreamBridge` 31-Line Stub, `update(None)` Crash & Unchecked Stale Frames
1. **(1) Original Audit ID:** `DEF-P3-CRIT-09`
2. **(2) Affected File & Function:** `aegiscr/capture/source.py` (`ScrcpyStreamBridge`), `aegiscr/vision/pipeline.py` (`VisionPipeline.update`)
3. **(3) Root Cause:** Baseline `ScrcpyStreamBridge` spawned no capture worker (`published_frames == 0`); `VisionPipeline.update(None)` raised `AttributeError`; and `VisionPipeline.update(frame)` never checked `frame.is_stale()`.
4. **(4) Evidence Found:** `0` frames published in Audit G, `AttributeError` on `None`, and `60,000 ms`-old frames accepted silently (`test_e09`).
5. **(5) Recommended Solution:** (a) Complete real live MuMu/ADB frame streaming in `ScrcpyStreamBridge` (implemented on `prep/phase3-live-vision-validation` by `mumu-capture-builder` using real ADB/scrcpy/ffmpeg BGR24 pipe + auto-discovery of MuMu `127.0.0.1:16384` / `7555` + bounded reconnect + `is_duplicate`/`is_delayed` telemetry); and (b) harden `VisionPipeline.update(frame: Optional[RawFrame])` to return a fail-closed `MatchState(screen_state=ScreenState.UNKNOWN, hud_valid=False)` without mutating tracker/belief state whenever `frame is None` or `frame.is_stale(self.max_frame_age_ms)` (when `enforce_freshness=True`).
6. **(6) Dependencies:** `DEF-P3-CRIT-10` (`AtomicTripleBuffer` freshness fix).
7. **(7) Required Tests:** `tests/test_live_capture_bridge.py` + `VisionPipeline.update(None)` and `VisionPipeline.update(stale_frame)` unit tests + live MuMu session validation once MuMu VM is opened by user.
8. **(8) Objective Pass Criterion:** **`G-10`** — **Live capture `>= 20 FPS` (`age_ms <= 80 ms`)**, zero crashes on `None`/disconnect, and stale frames rejected fail-closed.
9. **(9) Regression Risk:** Offline replay tests creating synthetic `FrameMetadata` with historical `monotonic_ns` must either pass `enforce_freshness=False` in offline replay mode or stamp fresh `monotonic_ns` at read time.

---

### `DEF-P3-CRIT-10` — `AtomicTripleBuffer.get_latest_frame()` Duplicate Re-Consumption & Stall Spin-Lock
1. **(1) Original Audit ID:** `DEF-P3-CRIT-10`
2. **(2) Affected File & Function:** `aegiscr/capture/triple_buffer.py` (`AtomicTripleBuffer.get_latest_frame`)
3. **(3) Root Cause:** Line `126` checks `if not self._has_new_ready and self._slots[self._ready_slot_idx] is None:` before `_frame_available.wait(timeout_s)`. Once 3 frames populate `_slots`, `_slots[_ready_slot_idx]` is never `None`, so consumer polls skip waiting, re-read the old `_read_slot_idx` (`68.5%` duplicates), and spin-lock CPU at `~100k iter/s` once `age_ms > max_age_ms`.
4. **(4) Evidence Found:** Reproduced deterministically in `audit_f_g_capture_pacing.py` (`[3, 3, 3, 3]` duplicate `frame_id`s on a `350 ms` producer stall followed by `0.01 ms` busy-spin).
5. **(5) Recommended Solution:** Replace lines `126-135` in `AtomicTripleBuffer.get_latest_frame()` with strict new-frame gating:
   ```python
   if not self._has_new_ready:
       self._frame_available.wait(timeout=timeout_s)
   if not self._has_new_ready:
       return None
   self._ready_slot_idx, self._read_slot_idx = self._read_slot_idx, self._ready_slot_idx
   self._has_new_ready = False
   ```
6. **(6) Dependencies:** None.
7. **(7) Required Tests:** Producer-stall (`350 ms`) and fast-consumer (`100 Hz` vs `30 Hz` producer) concurrency tests asserting strictly increasing `frame.metadata.frame_id` (`0.0%` duplicate re-reads) and proper `timeout_s` blocking on stalls.
8. **(8) Objective Pass Criterion:** **`G-10`** — **`0.0%` duplicate `frame_id` re-reads** from `AtomicTripleBuffer` and zero busy-spin CPU saturation on stream stalls.
9. **(9) Regression Risk:** Existing Phase 1/2 triple-buffer tests that call `get_latest_frame()` twice after a single `publish_frame()` expecting the same frame twice (if any) must be checked; `FrameSource` consumers expecting non-blocking peek can use an explicit `peek_last_frame()` helper if needed, keeping `get_latest_frame()` strictly once-per-published-frame.

---

### `DEF-P3-CRIT-11` — Mixed Epoch/Relative Clocks in `MatchStateManager` & Pixel-Blind Wrong-Rule Timer
1. **(1) Original Audit ID:** `DEF-P3-CRIT-11`
2. **(2) Affected File & Function:** `aegiscr/state/match_state.py` (`MatchStateManager.update_time_and_phase`, `MatchStateManager.step`), `aegiscr/capture/triple_buffer.py` (`AtomicTripleBuffer.publish_frame`), `aegiscr/vision/hud.py` (`FastHUD.process`, new `TimerPhaseReader`)
3. **(3) Root Cause:** `MatchStateManager` passes relative `match_time_s` (`10.0s`) to `update_time()` and wall-clock `time.time()` (`~1.795e9s`) to `register_opponent_entities()`; meanwhile `FastHUD` reads `0` timer pixels (`180.0 - elapsed_s`) and applies `180s..240s` `TRIPLE_ELIXIR` instead of Clash Royale's `120s..240s` `DOUBLE_ELIXIR` + `240s..300s` `TRIPLE_ELIXIR`.
4. **(4) Evidence Found:** `BeliefTracker` permanently silences enemy spawns after one `MatchStateManager.step()` call (`test_e01`), and `FastHUD` suffers `7.25 s` clock MAE (`23.12 s` MaxErr), missing `100%` of `DOUBLE_ELIXIR` in `match_102038`.
5. **(5) Recommended Solution:** (a) Unify all pipeline/manager state timestamps onto monotonic stream seconds (`monotonic_ns * 1e-9` or replay timestamp), defaulting `MatchStateManager.step()` to `self._match_time_s` when `current_time_s is None`; and (b) implement visual `TimerPhaseReader` cropping `part1` (`KataCR/katacr/build_dataset/constant.py:48,61`) to read `M:SS` clock digits via fast fixed-glyph template/CRNN matching + HSV purple `x2` / `x3` badge & Overtime red-header detection, enforcing exact Clash Royale phase transitions (`0..120s` `1x`, `120..240s` `2x`, `240..300s` `3x`, `300s+` `TIEBREAKER`).
6. **(6) Dependencies:** `DEF-P3-CRIT-05` (`ScreenState` gating).
7. **(7) Required Tests:** `test_e01` clock-domain unity test + visual clock/phase accuracy test across `N=42` HUD GT frames (`1x`, `2x`, Overtime, Tiebreaker).
8. **(8) Objective Pass Criterion:** **`G-07`** — **Clock MAE `<= 1.0 s`** and **`100.0%` regulation/overtime `MatchPhase` accuracy**.
9. **(9) Regression Risk:** Center-top banner animations briefly dim or overlap clock digits for `~0.5 s`; `TimerPhaseReader` should smooth with a monotonic countdown filter (`dt`-extrapolated when digit confidence `< 0.70`).

---

## 3. Priority `P1` — High-Severity Accuracy, Packaging & Ground-Truth Gates (`9` Defects)

### `DEF-P3-HIGH-01` — 267-Class Mapping Truncation (`49/267`), `-hero`/`-evolution` Bugs & Wrong `EntityKind`
1. **(1) Original Audit ID:** `DEF-P3-HIGH-01`
2. **(2) Affected File & Function:** `aegiscr/contracts/primitives.py` (`CanonicalCardID`), `aegiscr/vision/detector.py` (`YOLO_LABEL_TO_CANONICAL`, `BUILDING_LABELS`, `SPELL_LABELS`, `NON_UNIT_LABELS`, `YOLO11sDetector.detect`), `aegiscr/state/belief_tracker.py` (`CARD_ELIXIR_COSTS`)
3. **(3) Root Cause:** Only `49/267` YOLO classes map to `CanonicalCardID`; `14/46` existing enum members are omitted; `-hero` (`18` classes) is never stripped; `.split("-evolution")[0]` leaks `-evolution-symbol`/`-evolution-shock` as units; `graveyard`/`rage` omit `SPELL_LABELS`; and `axe`/`bomb`/`pad_*` are unfiltered.
4. **(4) Evidence Found:** `26.58%–35.07%` of non-tower detections in `716` live frames collapse to `UNKNOWN`, and Effective `CanonicalCardID` F1 on `N=25` GT is `52.04%`.
5. **(5) Recommended Solution:** Expand `CanonicalCardID` and `CARD_ELIXIR_COSTS` to cover all `~120` active 2026 Clash Royale cards (`Witch`, `Firecracker`, `Executioner`, `MegaKnight`, `ElixirGolem`, `RamRider`, `BombTower`, `Graveyard`, `Rage`, `RoyalRecruits`, `RoyalGhost`, `Bandit`, `Miner`, `Lumberjack`, `Bowler`, `XBow`, `Mortar`, `ElectroGiant`, `Prince`, `DarkPrince`, `GoldenKnight`, `Void`, `GoblinCage`, `GoblinDrill`, etc.); filter `pad_*`, `*-symbol`, `*-shock`, `bar-level`, `selected`, `mirror` in `NON_UNIT_LABELS` (`CRBAB/yolo11_unit_detector.py:56-106`); map `axe`/`bomb`/`goblin-ball` to `EntityKind.PROJECTILE`; complete `SPELL_LABELS` and `BUILDING_LABELS`; and strip exact suffixes via `removesuffix("-evolution")` / `removesuffix("-hero")`.
6. **(6) Dependencies:** `DEF-P3-CRIT-02`.
7. **(7) Required Tests:** Exhaustive 267-class coverage unit test asserting every entry in `yolo11s_cr.names.json` deterministically resolves to an explicit `NON_UNIT_LABELS`, `TOWER_LABELS`, `PROJECTILE`, or non-`UNKNOWN` `CanonicalCardID`.
8. **(8) Objective Pass Criterion:** **`G-03`** — **Unmapped-class rate `<= 2.0%`** on `716` recorded frames; **Effective `CanonicalCardID` F1 `>= 0.88`** (`mAP50 >= 0.85` on `aegiscr_val_v1`).
9. **(9) Regression Risk:** Expanding `CanonicalCardID` requires updating `CARD_ELIXIR_COSTS` and unit base-HP tables simultaneously so no newly added enum falls back to default cost `3` or `800 HP`.

---

### `DEF-P3-HIGH-02` — Uniform `hp=800/800`, `level=11` Hallucination & Dropped Velocity
1. **(1) Original Audit ID:** `DEF-P3-HIGH-02`
2. **(2) Affected File & Function:** `aegiscr/vision/detector.py` (`YOLO11sDetector.detect`), `aegiscr/vision/tracker.py` (`TrackedEntity.to_entity_state`), `aegiscr/contracts/schemas.py` (`EntityState`)
3. **(3) Root Cause:** `"bar"` boxes are discarded before unit association (`hp_fraction=1.0` hardcoded), `to_entity_state()` hardcodes `base_max_hp=800, level=11`, and `EntityState` lacks a `velocity` field.
4. **(4) Evidence Found:** Every `1 HP` Skeleton, `5,000 HP` Golem, and `The Log` spell in `MatchState.entities` carries `hp=800, max_hp=800, level=11` with zero velocity (`test_d09`).
5. **(5) Recommended Solution:** Separate `"bar"` detections prior to unit filtering and associate each `"bar"` box to the nearest troop/building directly below it (`KataCR/katacr/yolov8/` & `RoyaleBot/vision.py:312-345` `_bar_fill_fraction`, `RoyaleBot/bridge.py:566-576`), look up per-card tournament-standard `BASE_MAX_HP_LVL11` (scaled by `1.1^(level-11)` when level is known; `0` HP for `SPELL`/`PROJECTILE`), and add `velocity: Tuple[float, float] = (0.0, 0.0)` to `EntityState`.
6. **(6) Dependencies:** `DEF-P3-HIGH-01` (card catalog), `DEF-P3-HIGH-04` (bounded velocity).
7. **(7) Required Tests:** Unit HP bar association accuracy test + `EntityState.velocity` schema propagation test (`test_d09` updated).
8. **(8) Objective Pass Criterion:** **`G-08` & `G-03`** — Card-accurate `max_hp`, measured bar `hp_fraction` on damaged units, and bounded `velocity` (`<= 6.0 tiles/s`) populated on `EntityState`.
9. **(9) Regression Risk:** Overlapping swarm HP bars can cross-match to adjacent skeletons; cap bar-to-unit horizontal offset `|bar_cx - unit_cx| <= 0.6 * unit_w` and vertical offset above unit top edge.

---

### `DEF-P3-HIGH-03` — Suboptimal Greedy `_linear_assignment` & Missing Spatial Track Deduplication
1. **(1) Original Audit ID:** `DEF-P3-HIGH-03`
2. **(2) Affected File & Function:** `aegiscr/vision/tracker.py` (`_linear_assignment`, `ArenaByteTracker.update`)
3. **(3) Root Cause:** `_linear_assignment` uses greedy `np.argsort` without backtracking and applies zero post-update duplicate-track suppression.
4. **(4) Evidence Found:** Greedy matching strands valid tracks and spawns `3` active tracks for `2` physical units (`test_d06`), plus coexisting duplicate tracks (`Track 68 + 69`, `Track 69 + 76`) in `frames[85..125]`.
5. **(5) Recommended Solution:** Replace greedy `np.argsort` with exact Kuhn-Munkres (`scipy.optimize.linear_sum_assignment` if installed or a 35-line pure-NumPy Jonker-Volgenant / Hungarian solver — zero heavy dependency needed per Ponytail!) gated by `thresh`, and add post-association spatial duplicate suppression merging `TENTATIVE` tracks within `0.75` tiles of an older `TRACKED` same-card, same-team entity.
6. **(6) Dependencies:** `DEF-P3-CRIT-06`.
7. **(7) Required Tests:** `test_d06` asserting exact `2/2` optimal assignment (`total_cost = 4.2`, `0` extra tracks) + dense swarm crossing tests.
8. **(8) Objective Pass Criterion:** **`G-08`** — **`IDF1 >= 0.85`**, **`MOTA >= 0.75`** on real combat trajectories.
9. **(9) Regression Risk:** Pure-NumPy Hungarian over `N <= 40` active tracks executes in `< 0.15 ms` CPU; guard `N == 0` empty matrices cleanly.

---

### `DEF-P3-HIGH-04` — FPS-Dependent Track Pruning (`0.30s` vs `9.6s`), 1-Step Occlusion Prediction & `2,380 tiles/s` Velocity Spikes
1. **(1) Original Audit ID:** `DEF-P3-HIGH-04`
2. **(2) Affected File & Function:** `aegiscr/vision/tracker.py` (`TrackedEntity.update`, `_compute_cost_matrix`, `ArenaByteTracker.__init__`, `ArenaByteTracker.update`)
3. **(3) Root Cause:** `max_lost_frames=10` depends on frame rate; Stage 3 predicts `LOST` tracks by `1 * dt_s` instead of elapsed lost time `(timestamp_s - last_seen_timestamp_s)` and divides `(k+1)`-frame displacement by `1 * dt_s`; and `dt_s = max(0.005, min(0.5, dt_s))` lacks zero/negative `dt` rejection or physical speed clamping.
4. **(4) Evidence Found:** Dead tracks linger `9.6 s` at `0.94 FPS` hijacking new deploys (`Track 30`, `test_d03`), Stage 3 misprojects occluded units (`test_d04`), and `dt <= 0.005` spikes velocity to `420–1,428 tiles/s` EMA (`200.71 tiles/s` on real `Track 39` at 30 FPS; `test_d08`, `test_e06`).
5. **(5) Recommended Solution:** Store `last_seen_timestamp_s: float` on `TrackedEntity`; replace `max_lost_frames` with wall-time `max_lost_time_s: float = 1.2` (`test_d03` FPS invariance); compute per-track `trk_dt = timestamp_s - trk.last_seen_timestamp_s` for both `predict(trk_dt)` and `vx, vy` updates; skip velocity updates whenever `trk_dt < 0.015` (duplicate/burst frames); initialize `_last_timestamp_s: Optional[float] = None` (fixing `t=0.0` frame-0 bug); and clamp `(vx, vy)` magnitude to physical Clash Royale ceiling `MAX_ENTITY_SPEED_TILES_S = 6.0` (`0.0` for `BUILDING`).
6. **(6) Dependencies:** `DEF-P3-CRIT-06`, `DEF-P3-CRIT-10`.
7. **(7) Required Tests:** `test_d03`, `test_d04`, `test_d08`, `test_e06` asserting identical `1.2 s` track expiry across `1..60 FPS`, accurate multi-frame occlusion projection, and `hypot(vx, vy) <= 6.0` under all `dt` inputs.
8. **(8) Objective Pass Criterion:** **`G-08`** — **Max tracked speed `<= 6.0` tiles/s** and FPS-invariant track retention (`IDF1 >= 0.85`).
9. **(9) Regression Risk:** Rolling projectiles/spells (`The Log` `~4.4 tiles/s`, `GoblinBarrel` air flight) move faster than walking troops (`<= 2.67 tiles/s`); setting `MAX_ENTITY_SPEED_TILES_S = 6.0` for `TROOP`/`SPELL` (and `12.0` for `PROJECTILE`) preserves fast spells while blocking `200+ tiles/s` spikes.

---

### `DEF-P3-HIGH-05` — Silent Uncertainty Erasure on Updated Tracks
1. **(1) Original Audit ID:** `DEF-P3-HIGH-05`
2. **(2) Affected File & Function:** `aegiscr/vision/tracker.py` (`TrackedEntity.update`)
3. **(3) Root Cause:** Line `76` computes `self.is_uncertain = (self.confidence < 0.40) or (self.card_id == CanonicalCardID.UNKNOWN)` using smoothed `self.confidence` and retained `self.card_id`, ignoring `det.is_uncertain`.
4. **(4) Evidence Found:** Matching a known `HogRider` track (`0.85`) to an `UNKNOWN` detection (`'bowler'`, `0.60`, `det.is_uncertain=True`) or Stage 2 low-conf detection (`0.31`) outputs `EntityState.is_uncertain = False` (`test_e04`).
5. **(5) Recommended Solution:** Propagate detection-level uncertainty explicitly:
   ```python
   self.is_uncertain = (
       det.is_uncertain
       or (self.confidence < 0.45)
       or (self.card_id == CanonicalCardID.UNKNOWN)
   )
   ```
6. **(6) Dependencies:** `DEF-P3-CRIT-06`.
7. **(7) Required Tests:** `test_e04` asserting `EntityState.is_uncertain is True` whenever matched `det.is_uncertain is True`, `det.card_id == UNKNOWN`, `det.confidence < 0.40`, or `time_since_update > 0`.
8. **(8) Objective Pass Criterion:** **`G-08` & `G-03`** — `100%` uncertainty flag preservation from `DetectedEntity` into `MatchState.entities`.
9. **(9) Regression Risk:** Minimal; downstream Phase 4/6 `ConfidenceGate` is explicitly designed to consume `is_uncertain=True` safely.

---

### `DEF-P3-HIGH-06` — `ElixirReader` Partial-Pip Quantization (`0.276` MAE), Torch Discontinuity (`10.0`) & Inverted `0`-Elixir Gate
1. **(1) Original Audit ID:** `DEF-P3-HIGH-06`
2. **(2) Affected File & Function:** `aegiscr/vision/hud.py` (`ElixirReader.read`)
3. **(3) Root Cause:** Charging partial pips (`H ≈ 110.7`) fail `H >= 132`; `filled_cols[-1]` takes rightmost noise column without contiguity; and `(V >= 20) & (V <= 100)` rejects real navy-blue empty tracks (`V ≈ 113.9`) while accepting dark taskbar popups (`0.0, is_valid=True`).
4. **(4) Evidence Found:** Continuous elixir MAE `0.276` (`0.500` at `1080p`, up to `0.98` pre-pip), `10.0` hallucinated on arena-only torch crops (`mumu_0000.jpg`), `is_valid=False` on real `0`-elixir HUD, and `0.0, is_valid=True` on occluded `0123.65.jpg` (Render `10`).
5. **(5) Recommended Solution:** Measure **left-anchored contiguous pip runs** across 10 calibrated pip sub-boxes inside canonical `HAND_CANONICAL_WH = (600, 200)`: classify completed magenta pips (`H in [132, 176], S >= 85, V >= 110`), translucent charging pip immediately following the last completed pip (`H in [108, 132), S in [145, 238], V >= 118` distinguished from empty navy track `H in [103, 108], S >= 240`), and validate the bar via positive navy/magenta track HSV signature + left purple elixir drop icon (`x = 0.21..0.27`), rejecting dark popups (`S < 80, V < 95` -> `is_valid=False`). Cross-check integer value against lightweight digit template match on the elixir number (`KataCR` `part3_elixir_params`).
6. **(6) Dependencies:** `DEF-P3-CRIT-05`.
7. **(7) Required Tests:** Evaluate `ElixirReader` across all `28` clean GT frames, real `0`-elixir bar, taskbar-occluded `0123.65.jpg`, `mumu_0000.jpg` arena crops, and random noise frames.
8. **(8) Objective Pass Criterion:** **`G-07`** — **Continuous Elixir MAE `<= 0.15`**, `is_valid=False` on occluded/non-HUD frames, and `0.0` valid on genuine empty HUD bar.
9. **(9) Regression Risk:** White pip-completion flash (`0046.51.jpg`) lowers saturation on a single pip for 1–2 frames; bridging `<= 1` flashed pip when flanked by filled columns or confirmed by the numeric elixir digit prevents `-1.0` transient dips.

---

### `DEF-P3-HIGH-07` — Broken Standalone Packaging, Unbundled `Referencias/` Assets & Silent Missing `side_cls_32` Fallback
1. **(1) Original Audit ID:** `DEF-P3-HIGH-07`
2. **(2) Affected File & Function:** `pyproject.toml`, `aegiscr/vision/detector.py` (`YOLO11sDetector.__init__`), `aegiscr/vision/hud.py` (`CardReader._load_reference_icons`), `tests/conftest.py`, `tests/test_phase3_*.py`
3. **(3) Root Cause:** `opencv-python` and `onnxruntime` omitted from core `[project].dependencies`; detector/HUD asset paths hardcode `Referencias/` (`CardReader` uses hardcoded workstation-specific local paths and fails silently if missing; missing `side_cls_32.onnx` silently falls back to `y >= 0.5*h`); and tests use CWD-relative `"Referencias/..."` paths.
4. **(4) Evidence Found:** Running `pytest` from `%TEMP%` breaks `11/25` Phase 3 tests; absent `Referencias/` breaks `15/25` Phase 3 tests (`audit_a_repro_check.py`).
5. **(5) Recommended Solution:** Declare `opencv-python>=4.9.0` and `onnxruntime>=1.19.0` (with `[dml]` extra for `onnxruntime-directml`) in core `pyproject.toml`; introduce `aegiscr/assets.py` resolving `AEGISCR_ASSETS_DIR` -> repo `assets/vision/` -> fallback local cache with SHA-256 verification, raising explicit `FileNotFoundError` (never silent empty templates or silent `y >= 0.5*h` side fallback unless `allow_geometric_side_fallback=True` is explicitly passed); and anchor all test paths via `Path(__file__).resolve().parents[1]` + committed lightweight test fixtures so `pytest` passes 100% from any CWD without `Referencias/`.
6. **(6) Dependencies:** None.
7. **(7) Required Tests:** Isolation CI test running `pytest` from an external working directory (`%TEMP%`) with `Referencias/` masked out (`audit_a_repro_check.py` Test 3A & 3B).
8. **(8) Objective Pass Criterion:** **`G-10`** — **`100%` `pytest` pass from any CWD without external `Referencias/`** (while keeping `.onnx` weights untracked in Git via `.gitignore` + local `assets/` / artifact bootstrap or small mocked ONNX test graph for unit CI).
9. **(9) Regression Risk:** Remember `.gitignore` strictly forbids committing binary `.onnx` / proprietary game PNGs to GitHub; unit tests that must run on clean clones without external weights should include tiny synthetic ONNX fixture graphs (`< 10 KB` generated on-the-fly in `tmp_path` or deterministic mock sessions) alongside full-model integration tests gated on local `assets/vision/`.

---

### `DEF-P3-HIGH-08` — Permissive Test Assertions & Zero Human-Annotated Validation Ground Truth
1. **(1) Original Audit ID:** `DEF-P3-HIGH-08`
2. **(2) Affected File & Function:** `tests/test_phase3_detector.py`, `tests/test_phase3_hud.py`, `tests/test_phase3_pipeline.py`, `tests/test_phase3_tracker.py`, `scripts/verify_phase3_gates.py`, `datasets/aegiscr_val_v1/`
3. **(3) Root Cause:** Permissive assertions (`-5.0 <= y <= 35.0`, King-only HP check, `len(recognized) >= 2`, blank-frame uncertainty test, synthetic-only tracker tests) masked 28 real bugs, and `mumu_dataset/` (`2,000` files) was circular YOLO pseudo-labels (`0` human GT datasets existed).
4. **(4) Evidence Found:** `53/53` green tests passed while `99.86%` of real frames had OOB coordinates, `70.34%` leaked towers, and `30.6%` tower HP MAE (`VISION_PERFORMANCE_REVALIDATION.md` §2.4).
5. **(5) Recommended Solution:** Replace loose bounds in `tests/test_phase3_*.py` with strict `TilePoint.is_valid()`, all-6-tower HP error `<= 3%`, exact 4-slot unique hand ID + cost checks, real-sequence tracker invariants, invert `tests/audit_phase3_adversarial.py` from bug-proofs into permanent regression assertions, curate the human-annotated `datasets/aegiscr_val_v1` benchmark (`N >= 300` match-disjoint frames per §6 below), and add `scripts/verify_phase3_gates.py` enforcing `G-01..G-10`.
6. **(6) Dependencies:** `P0` (`CRIT-01..11`) and `P1` (`HIGH-01..07`) implementations + human annotation pass (§6).
7. **(7) Required Tests:** `scripts/verify_phase3_gates.py` + full `pytest` suite (`>= 95` tests).
8. **(8) Objective Pass Criterion:** **`G-01` through `G-10`** verified end-to-end on human-annotated `datasets/aegiscr_val_v1`.
9. **(9) Regression Risk:** Zero runtime risk; strictly strengthens CI falsifiability.

---

### `DEF-P3-HIGH-09` — Phantom Mitigations & Unmeasured Claims Across Prior Phase 3 Documents
1. **(1) Original Audit ID:** `DEF-P3-HIGH-09`
2. **(2) Affected File & Function:** `PHASE_3_REPORT.md`, `VISION_BENCHMARKS.md`, `DETECTION_EVALUATION.md`, `TRACKING_EVALUATION.md`, `DATASET_STATUS.md`, `VISION_KNOWN_ISSUES.md`, `IMPLEMENTATION_ROADMAP.md`
3. **(3) Root Cause:** Prior Phase 3 documentation asserted unimplemented mitigations (`VIS-001..006`, Kalman/Hungarian tracker, `TimerPhaseReader` class, graceful `None` recovery) and unmeasured metrics (`842 MB` VRAM vs `197.00 MiB`, `24.8 MB` buffer vs `6.64 MB`, `Windows 11` vs `Windows 10 Pro 19045`, Frame 30 `Baby Dragon` misreported as `Giant`).
4. **(4) Evidence Found:** Documented exhaustively in [PHASE_3_INDEPENDENT_AUDIT.md](../audits/PHASE_3_INDEPENDENT_AUDIT.md) §2 (`34` `FAILED` / `PARTIALLY VERIFIED` claims).
5. **(5) Recommended Solution:** After `P0..P2` code fixes pass `scripts/verify_phase3_gates.py`, regenerate every quantitative table in those 7 documents strictly from deterministic benchmark scripts emitting SHA-256-stamped JSON artifacts (measuring real Win32 RSS, `\GPU Process Memory(pid_*)\Dedicated Usage`, `aegiscr_val_v1` confusion matrices, and `vision_calibration.json`), while preserving the historical audit trail intact on Git history.
6. **(6) Dependencies:** Completion of `P0`, `P1`, and `P2` code & dataset gates.
7. **(7) Required Tests:** Automated doc-metric consistency check comparing JSON output of `scripts/verify_phase3_gates.py` against reported SLA numbers.
8. **(8) Objective Pass Criterion:** **`G-01..G-10`** — `100%` of documented claims backed by reproducible script output (`0` phantom mitigations).
9. **(9) Regression Risk:** None if executed last after all code stabilizes.

---

## 4. Priority `P2` — Medium-Severity Algorithmic & Throughput Refinements (`5` Defects)

### `DEF-P3-MED-01` — Cross-Class NMS Stacking Drops, Top-HUD Blind Spot, Skin/Banner FPs & Center-vs-Foot Bias
1. **(1) Original Audit ID:** `DEF-P3-MED-01`
2. **(2) Affected File & Function:** `aegiscr/vision/detector.py` (`YOLO11sDetector._decode_predictions`, `YOLO11sDetector.detect`)
3. **(3) Root Cause:** Pass-2 class-agnostic NMS (`iou_thres=0.55`) suppresses overlapping distinct troops (`ice-spirit` + `ice-golem`); top-HUD corner filter (`x1 > 0.68W, y2 < 0.13H`) blinds `y >= 29.5` pocket while missing mid-screen banners/Royal Chef turrets (`38/106` frames); and `(cx, cy)` torso center shifts tall troops `+0.8..1.2` tiles upward.
4. **(4) Evidence Found:** `26` stacked detections dropped in `169` frames; `38/106` Royal Chef `flying-machine` FPs (Render `08`); `0056.50.jpg` `"INIMIGO"` `tesla-evolution` FP; `0094.90.jpg` grass sword `skeleton` FP.
5. **(5) Recommended Solution:** Restrict high-overlap cross-class NMS (`IoU > 0.75`) strictly to mutually-exclusive variant pairs (`base` vs `-evolution` vs `-hero` of the same unit, e.g., `ice-wizard` vs `ice-wizard-hero` at `IoU=0.981`) while raising unrelated cross-class NMS to `0.85` so pig-push/kite stacks survive; tighten top-HUD filter to exact clock/badge pixels (`y2 < 0.065 * 896`); add static turret/prop suppression around crown tower roofs (`RoyaleBot/vision.py:553`) + fine-tune `yolo11s_cr` v4 on hard negatives (Royal Chef, banners, rubble, sword prop); and project ground `TROOP` coordinates using `foot_y = cy + 0.25 * (y2 - y1)` (`RoyaleBot/bridge.py:45`).
6. **(6) Dependencies:** `DEF-P3-CRIT-01`, `DEF-P3-HIGH-01`, `DEF-P3-HIGH-08` (match-disjoint v4 fine-tuning split).
7. **(7) Required Tests:** Pig-push stacked-unit recall test (`Frame 130`), top-right pocket `GoblinBarrel`/`Miner` detection test, and Royal Chef `match_102038` stationary FP test (`<= 0.02` FP/frame).
8. **(8) Objective Pass Criterion:** **`G-01` & `G-04`** — **Tile RMSE `<= 0.35`**, **Stationary FP `<= 0.02` / frame**.
9. **(9) Regression Risk:** Raising cross-class NMS from `0.55` to `0.85` can emit dual labels (`mega-knight` + `pekka`) on ambiguous sprites if confidences are low; pair with same-archetype box deduplication when `IoU > 0.75` and `conf_low < 0.45`.

---

### `DEF-P3-MED-02` — Missing `own_deck` Lock, HSV Badge Override & Temporal Side Voting (`8.18%` Unit Flip Rate; `6.61 ms` CPU)
1. **(1) Original Audit ID:** `DEF-P3-MED-02`
2. **(2) Affected File & Function:** `aegiscr/vision/detector.py` (`YOLO11sDetector.__init__`, `YOLO11sDetector.detect`, `YOLO11sDetector._classify_sides_batch`), `aegiscr/vision/tracker.py` (`TrackedEntity.update`)
3. **(3) Root Cause:** Runs raw `side_cls_32.onnx` on all `10..25` boxes/frame without locking non-`own_deck` cards to `Team.ENEMY`, checking HSV blue/red level badges, or smoothing votes across frames.
4. **(4) Evidence Found:** `9/110` (`8.18%`) unit team flips on `N=25` GT, Allied `HogRider` flipped to `Team.ENEMY` on `0127.78.jpg` (Render `traj_85_125/..._0127.78.diag.png`), and `6.61 ms` mean (`12.71 ms` max) `Side32` CPU time (`VISION_PERFORMANCE_REVALIDATION.md`).
5. **(5) Recommended Solution:** Implement the 3-tier hybrid side pipeline verified in `RoyaleBot/vision.py:864-882`, `CRBAB/yolo11_unit_detector.py:525-538`, and `RoyaleBot/bridge.py:48-100` (`SideTracker`): (1) if `own_deck` is known and `card_id not in own_deck` (and `Mirror` not in `own_deck`), deterministically assign `Team.ENEMY` (`0 ms` CNN cost, `100%` accuracy); (2) for mirror-eligible `own_deck` cards, fuse `side_cls_32.onnx` logits with HSV cyan-vs-crimson level badge check above bbox (`y1 - 14..y1 + 6`); and (3) maintain a `±4` capped temporal team-vote margin on `TrackedEntity` seeded with `-4` (`ALLY`) when spawned within `2.5` tiles of a recent `PendingActionLedger` allied play.
6. **(6) Dependencies:** `DEF-P3-CRIT-02` (towers/bars already removed from `Side32`), `DEF-P3-HIGH-01`.
7. **(7) Required Tests:** `test_e03` updated on `match_20261123_005933` (`frames 80..125`) asserting `0` team flips on `HogRider` and `The Log`, `100%` `ENEMY` assignment on non-Hog-2.6 opponent cards, and `Side32` mean latency `< 1.5 ms`.
8. **(8) Objective Pass Criterion:** **`G-04` & `G-10`** — **Post-tracker Unit Side Accuracy `>= 97.0%`** (`100%` on non-deck cards) and E2E P95 latency `<= 55 ms`.
9. **(9) Regression Risk:** If `own_deck` is left unset (`None`) during deck-agnostic spectator analysis, Tier 1 automatically skips to Tier 2 (`side_cls_32` + HSV badge + Tier 3 temporal vote), preserving full generality.

---

### `DEF-P3-MED-03` — Sequential Main-Thread HUD (`10.02 ms`), Duplicate `arena_crop` & Double `4.9 MB` Letterbox Allocation
1. **(1) Original Audit ID:** `DEF-P3-MED-03`
2. **(2) Affected File & Function:** `aegiscr/vision/pipeline.py` (`VisionPipeline.__init__`, `VisionPipeline.update`), `aegiscr/vision/detector.py` (`YOLO11sDetector._letterbox`), `aegiscr/vision/hud.py` (`FastHUD.process`)
3. **(3) Root Cause:** `FastHUD.process()` (`~10.7 ms` CPU) runs sequentially before `YOLO11sDetector.detect()` (`~34.5 ms` DirectML GPU), `arena_crop` is sliced twice (`pipeline.py:68` and `hud.py:373`), and `_letterbox` allocates two fresh `640x640x3` float32 buffers (`4.9 MB` each, `2.68 ms`) on every tick.
4. **(4) Evidence Found:** E2E pipeline mean is `48.23 ms` (`P95 = 55.76 ms` on 169 frames, slightly exceeding the `55 ms` `G-10` target on worst-case frames).
5. **(5) Recommended Solution:** Slice and resize `arena_crop_576x896` once in `VisionPipeline.update()`, pre-allocate reusable `_letterbox_canvas_u8` (`640, 640, 3`) and `_letterbox_blob_f32` (`1, 3, 640, 640`) buffers inside `YOLO11sDetector`, and dispatch CPU `FastHUD.process_crops(arena_576x896, hand_crop, timer_crop)` on a persistent 1-worker `ThreadPoolExecutor` concurrently while `ort.InferenceSession.run()` executes on DirectML GPU (`~48.2 ms -> ~35–38 ms` E2E).
6. **(6) Dependencies:** `DEF-P3-CRIT-01`, `DEF-P3-CRIT-03`.
7. **(7) Required Tests:** 716-frame latency & thread-safety soak benchmark verifying bit-identical outputs vs sequential execution, `0` memory growth, and P95 latency `<= 55 ms`.
8. **(8) Objective Pass Criterion:** **`G-10`** — **E2E P95 latency `<= 55 ms`** (`VRAM <= 500 MiB`).
9. **(9) Regression Risk:** Pre-allocated `_letterbox_blob_f32` makes `YOLO11sDetector.detect()` single-caller per instance (safe for `VisionPipeline`'s single consumer loop; protect with a lightweight `_infer_lock` if shared).

---

### `DEF-P3-MED-04` — `RecordedMatchSource` Overwrites Match Timestamps with `time.time()` (`31.8x` Compression)
1. **(1) Original Audit ID:** `DEF-P3-MED-04`
2. **(2) Affected File & Function:** `aegiscr/capture/source.py` (`RecordedMatchSource._replay_loop`), `aegiscr/capture/triple_buffer.py` (`AtomicTripleBuffer.publish_frame`)
3. **(3) Root Cause:** `RecordedMatchSource` calls `publish_frame(frame_bgr)`, which stamps wall-clock `time.time()` instead of parsing recorded match timestamps (`0089.46.jpg`), compressing a `177.65 s` match (`0.94 FPS`) into `5.6 s` at `target_fps=30.0`.
4. **(4) Evidence Found:** Distorts `MatchPhase`, passive `BeliefTracker` elixir generation, and unit speeds by `31.8x` (`test_e09`).
5. **(5) Recommended Solution:** Allow `AtomicTripleBuffer.publish_frame(..., capture_timestamp_s: Optional[float] = None)` to accept explicit source timestamps, and in `RecordedMatchSource` parse numeric `float(Path(fpath).stem)` timestamps when `preserve_recorded_timestamps: bool = True` (default), keeping `monotonic_ns = time.monotonic_ns()` fresh for buffer transport health.
6. **(6) Dependencies:** `DEF-P3-CRIT-11`.
7. **(7) Required Tests:** Replay `match_20261123_005933` at `target_fps=60.0` via `RecordedMatchSource` asserting final `state.match_time_s == pytest.approx(177.65, abs=0.1)`.
8. **(8) Objective Pass Criterion:** **`G-07` & `G-09`** — Exact replay timeline fidelity independent of wall-clock replay speed.
9. **(9) Regression Risk:** Non-numeric filenames (e.g., `battle_576x1280.png`) must fall back cleanly to synthetic `idx / target_fps` increments via `try/except ValueError`.

---

### `DEF-P3-MED-05` — Asymmetric Occlusion vs Death Representation (`22.0%` Frozen 1st-Miss Ghosts, 2nd-Miss Vanish)
1. **(1) Original Audit ID:** `DEF-P3-MED-05`
2. **(2) Affected File & Function:** `aegiscr/vision/tracker.py` (`TrackedEntity.mark_missed`, `TrackedEntity.to_entity_state`, `ArenaByteTracker.update`), `aegiscr/contracts/schemas.py` (`EntityState`)
3. **(3) Root Cause:** On `time_since_update == 1`, `mark_missed()` leaves coordinates frozen (`176/801 = 22.0%` of outputs in `frames[85..125]`), and on `time_since_update == 2` drops `LOST` tracks completely with no `missed_frames` / `occluded` metadata in `EntityState`.
4. **(4) Evidence Found:** Downstream consumers cannot distinguish a unit briefly occluded behind `"60 Segundos Restantes"` banner (`frames 111..114`) from a dead unit (`test_e05`).
5. **(5) Recommended Solution:** Add `missed_frames: int = 0` (or `time_since_seen_s: float = 0.0`) to `EntityState`; advance `self.position = self.predict(dt_s)` (with damped velocity `0.8 * v`) during brief coasting (`time_since_seen_s <= 0.35 s`) while setting `is_uncertain = True`, and transition beyond `0.35 s` to `LOST` (held internally up to `max_lost_time_s = 1.2 s` for Stage 3 re-ID without emitting stale ghosts).
6. **(6) Dependencies:** `DEF-P3-CRIT-06`, `DEF-P3-HIGH-04`.
7. **(7) Required Tests:** `test_e05` verifying coasted position advancement during `< 0.35 s` banner occlusion, `missed_frames > 0` + `is_uncertain=True` exposure, and clean removal after `0.35 s`.
8. **(8) Objective Pass Criterion:** **`G-08`** — **`IDF1 >= 0.85`, `MOTA >= 0.75`** with explicit coasting metadata on `EntityState`.
9. **(9) Regression Risk:** Coasting dead troops for `> 0.4 s` lowers `MOTA` via post-death FPs; keeping coast emission `<= 0.35 s` (`1` tick at low FPS, `~7` frames at 20 FPS) balances banner occlusion continuity against crisp death pruning.

---

## 5. Priority `P3` — Low-Severity Hygiene & Configuration Alignment (`3` Defects)

### `DEF-P3-LOW-01` — 4 `PytestRemovedIn10Warning` Class-Scoped Instance-Method Fixtures
1. **(1) Original Audit ID:** `DEF-P3-LOW-01`
2. **(2) Affected File & Function:** `tests/test_phase3_detector.py` (`detector`, `sample_frame`), `tests/test_phase3_hud.py` (`sample_full_frame`), `tests/test_phase3_pipeline.py` (`match_frames_dir`)
3. **(3) Root Cause:** `@pytest.fixture(scope="class")` applied to methods taking `self` without `@staticmethod` or module-level placement.
4. **(4) Evidence Found:** `4` deprecation warnings emitted on every `pytest` run (`VISION_PERFORMANCE_REVALIDATION.md` §2.1).
5. **(5) Recommended Solution:** Add `@staticmethod` (removing `self`) or hoist the 4 fixtures to module scope, and enable `filterwarnings = ["error::pytest.PytestRemovedIn10Warning"]` in `pyproject.toml`.
6. **(6) Dependencies:** None.
7. **(7) Required Tests:** `pytest -W error` passing with `0` warnings.
8. **(8) Objective Pass Criterion:** **`G-10`** — Clean `pytest` execution with `0` warnings.
9. **(9) Regression Risk:** Zero.

---

### `DEF-P3-LOW-02` — Dead Constants, Dead Label Keys & Unreachable Branch
1. **(1) Original Audit ID:** `DEF-P3-LOW-02`
2. **(2) Affected File & Function:** `aegiscr/vision/detector.py` (`DEFAULT_ARENA_CROP_REL`, `ARENA_CANONICAL_WH`, `YOLO_LABEL_TO_CANONICAL`, `SPELL_LABELS`, `NON_UNIT_LABELS`), `aegiscr/vision/tracker.py` (`TrackedEntity.update:53`)
3. **(3) Root Cause:** Copy-paste remnants left `ARENA_CANONICAL_WH` unused, 13 dead strings (`"snowball"` instead of `"giant-snowball"`, `"blood"`, `"ruins"`, plural aliases) in `detector.py`, and `if dt_s > 0.001:` unreachable behind `max(0.005, ...)`.
4. **(4) Evidence Found:** Masked both the unresized `arena_crop` bug and unmapped `"giant-snowball"` spell (`VISION_ACCURACY_AUDIT.md` §2.2).
5. **(5) Recommended Solution:** Wire `ARENA_CANONICAL_WH = (576, 896)` into active canonical resizing (`CRIT-01`), prune all dead label keys not in `yolo11s_cr.names.json` (enforced by a bidirectional dictionary test), and replace `if dt_s > 0.001:` with the meaningful `if dt_s >= 0.015:` duplicate-timestamp guard (`HIGH-04`).
6. **(6) Dependencies:** `DEF-P3-CRIT-01`, `DEF-P3-HIGH-01`, `DEF-P3-HIGH-04`.
7. **(7) Required Tests:** Schema bijection test asserting `set(mapped_keys).issubset(set(names_json.values()))`.
8. **(8) Objective Pass Criterion:** **`G-03` & `G-10`** — Zero dead label keys and zero unreachable branches.
9. **(9) Regression Risk:** Keep `CanonicalCardID.from_str()` case-insensitive aliases separate from `YOLO_LABEL_TO_CANONICAL` so external string parsing remains flexible.

---

### `DEF-P3-LOW-03` — Protocol Naming Drift & Disconnected `CaptureConfig`
1. **(1) Original Audit ID:** `DEF-P3-LOW-03`
2. **(2) Affected File & Function:** `aegiscr/contracts/interfaces.py` (`ActionDispatcher.cancel_all_pending`), `aegiscr/state/pending_ledger.py` (`PendingActionLedger`), `aegiscr/config.py` (`CaptureConfig`), `aegiscr/capture/source.py`, `aegiscr/vision/pipeline.py`
3. **(3) Root Cause:** `ActionDispatcher` specifies `cancel_all_pending()` while `PendingActionLedger` only defines `clear()` (deleting `SENT` actions without audit history), and `CaptureConfig` (`device_id`, `max_frame_age_ms`, `scrcpy_path`, `576x1280` MuMu defaults) is never passed into `ScrcpyStreamBridge` or `VisionPipeline`.
4. **(4) Evidence Found:** Configuration drift (`720x1280` `127.0.0.1:5555` in `CaptureConfig` vs MuMu `576x1280` `127.0.0.1:16384`) and silent ledger erasure (`MATCHSTATE_CONSISTENCY_AUDIT.md` §2.1).
5. **(5) Recommended Solution:** Add `cancel_all_pending(reason: str = "cancelled")` on `PendingActionLedger` (transitioning active `PLANNED`/`SENT` actions to `ActionStatus.REJECTED` and releasing `_reserved_elixir` while preserving audit history, keeping `clear()` strictly for match `reset()`), update `CaptureConfig` defaults to MuMu native `576x1280` / `127.0.0.1:16384`, and accept `CaptureConfig` / `StateConfig` directly in `ScrcpyStreamBridge.from_config()` and `VisionPipeline.from_config()`.
6. **(6) Dependencies:** `DEF-P3-CRIT-08`, `DEF-P3-CRIT-09`.
7. **(7) Required Tests:** Unit tests verifying `cancel_all_pending()` transitions `SENT -> REJECTED` with `reserved_elixir == 0` and `VisionPipeline.from_config(load_config())` end-to-end wiring.
8. **(8) Objective Pass Criterion:** **`G-09` & `G-10`** — Full protocol conformance and single-source-of-truth configuration.
9. **(9) Regression Risk:** Check existing Phase 1/2 config tests (`tests/test_phase1_*.py`) before changing `CaptureConfig.target_width` default `720 -> 576`; if Phase 1 tests assert `target_width == 720`, keep default `720` on bare `CaptureConfig()` and set `576x1280` on the `"local_rx580"` profile in `load_config()`.

---

## 6. Unaltered Quantitative Go/No-Go Release Gates (`G-01` .. `G-10`)

Preserved verbatim from [PHASE_4_READINESS_DECISION.md](../audits/PHASE_4_READINESS_DECISION.md) §4.1. **Phase 4 shall not begin until an independent re-audit verifies 100% PASS on all 10 gates:**

| Gate ID | Subsystem | Metric / Invariant | Phase 3 Measured Baseline | Mandatory Gate to Enter Phase 4 |
|---|---|---|---:|---:|
| **`G-01`** | Geometry (`BoardWarp`) | Landmark tile projection RMSE & round-trip `tile_to_screen <-> screen_to_tile` error across `576x1280`, `720x1280`, `1080x1920` | `3.94–12.09` tiles (`y = -9.31`) | **RMSE `<= 0.35` tiles**, MaxErr `<= 0.60` tiles, `100%` `TilePoint.is_valid()` |
| **`G-02`** | Detector (`TOWER_LABELS`) | False `EntityKind.TOWER` / `*-bar` entities in `MatchState.entities` & Ally Tower team inversions | `8–12`/frame (`98.7%` Ally King `ENEMY`) | **`0` tower/bar entities in `MatchState.entities`** (`100.0%` tower side accuracy if queried) |
| **`G-03`** | Detector (`CanonicalCardID`) | Unmapped-class rate on real recorded matches (`716` frames) & Effective `CanonicalCardID` F1 on `aegiscr_val_v1` | `35.07%` `UNKNOWN`; Canonical F1 `52.04%` | **Unmapped rate `<= 2.0%`**; **Canonical F1 `>= 0.88`** (`mAP50 >= 0.85`) |
| **`G-04`** | Detector (`Side` & FPs) | Post-tracker unit team accuracy & stationary skin/prop/banner FP rate | `91.82%` unit side; `38/106` Royal Chef FPs | **Unit Side Accuracy `>= 97.0%`** (`100%` non-deck); **Stationary FP `<= 0.02` / frame** |
| **`G-05`** | HUD (`TowerHPReader`) | Tower HP Mean % Error across `576x1280`, `720x1280`, `1080x1920` & Destroyed King/Princess Recall | `30.6%–61.0%` err; `0/4` (`0%`) King recall | **Mean HP Error `<= 3.0%`** across all 3 resolutions; **Destroyed Recall `= 100.0%`** |
| **`G-06`** | HUD (`CardReader`) | Hand + Next Card Top-1 Accuracy, `elixir_cost` Accuracy, Uncharged/Empty `is_available` False-Positive Rate, Duplicate-Hand Rate | `53.0%` ID, `12.1%` cost, `63.6%` gray FP, `42.0%` dupes | **Card ID `>= 98.0%`**, **Cost `= 100.0%`**, **Unplayable/Empty FP `= 0.0%`**, **Duplicate Hand `= 0.0%`** |
| **`G-07`** | HUD (`Elixir` & `ScreenState` & `Timer`) | Continuous Elixir MAE, Non-Battle `ScreenState` Accuracy (`MENU`/`LOADING`/`MATCH_OVER`/black), Clock MAE | `0.276` (`6.5` occl); `0.0%` non-battle; `7.25 s` clock | **Elixir MAE `<= 0.15`** (`is_valid=False` on occl); **Non-Battle Screen Acc `= 100.0%`**; **Clock MAE `<= 1.0 s`** (`100%` OT phase accuracy) |
| **`G-08`** | Tracker (`ArenaByteTracker`) | Non-swarm `IDF1` / `MOTA`, `TENTATIVE` ghost frames, cross-kind chimeras, max tracked speed | `IDF1 = 0.285`, `MOTA = -3.062`, `10`f zombie, `1,428` tiles/s | **`IDF1 >= 0.85`**, **`MOTA >= 0.75`**, **`0` `TENTATIVE` leaks**, **`0` chimeras**, **speed `<= 6.0` tiles/s** |
| **`G-09`** | State (`Belief` & `Ledger`) | Repeat elixir deductions per living enemy unit & false `PendingActionLedger` confirmations on pre-existing/unknown/tower entities | `36` deductions / `41`f (`elx=0.0`); false confirms pass | **`<= 1` deduction per `entity_id` lifetime** (`< 3%` spawner double-count); **`0%` false confirmations**; expired `SENT` actions pruned at timeout |
| **`G-10`** | Capture, Perf & Portability | `AtomicTripleBuffer` duplicate `frame_id` re-reads, live `ScrcpyStreamBridge` throughput, E2E P95 latency, clean-machine `pytest` | `68.5%` dupes; `0` live frames; `15/25` fail w/o `Referencias/` | **`0.0%` duplicate re-reads**; **Live capture `>= 20 FPS` (`age_ms <= 80 ms`)**; **E2E P95 `<= 55 ms`** (`VRAM <= 500 MiB`); **`100%` pytest pass from any CWD without external `Referencias/`** |

---

## 7. Human Ground-Truth Annotation & Anti-Leakage Split Protocol (`datasets/aegiscr_val_v1`)

To eliminate circular pseudo-label evaluation (`DEF-P3-HIGH-08`) and prevent adjacent-frame temporal leakage (which inflated `yolo11_v3` Colab validation when `val` was copied into `test`), curation of `datasets/aegiscr_val_v1` must obey five strict rules:

1. **Strict Match-Level (Episode) Partitioning — Zero Temporal Leakage:**
   - Every captured frame carries an immutable `match_session_id` (e.g., `match_20261123_005933`).
   - Splits (`train`, `val`, `test` / `aegiscr_val_v1`) are partitioned **exclusively at the `match_session_id` level**: `set(train_matches) & set(val_matches) == set()`. Two frames from the same battle—even `120 seconds` apart—share identical tower skins, arena themes, player names, and 16-card deck pools, and **must never cross split boundaries**.
   - Minimum `>= 15` completely held-out match recordings + non-battle sessions reserved exclusively for `aegiscr_val_v1` (never touched by `yolo11s_cr` v4 fine-tuning or template extraction).
2. **Cryptographic & Perceptual Deduplication:**
   - Compute SHA-256 byte digests and `64-bit` difference hashes (`dHash` on arena + HUD) across all candidate train and validation images. Reject any validation candidate within Hamming distance `<= 4` of any training frame or within `< 1.5 s` of another sampled static validation frame (except dedicated contiguous MOT tracking sequences, which are isolated inside held-out validation matches).
3. **Zero Unverified Pseudo-Label Contamination:**
   - Auto-generated YOLO predictions (such as `mumu_dataset/`) may be used *only* as initial UI bounding-box proposals inside an annotation tool (CVAT / Label Studio) and **must undergo 100% manual human box, foot-keypoint, class, team, and HUD verification** with dual-pass review (`inter-annotator IoU >= 0.85`).
4. **Stratified Multi-Task Corpus Quotas (`N >= 300` Frames):**
   - `>= 150` frames at native MuMu `576x1280` (`2.22` aspect), `>= 100` frames at `720x1280` / `1080x1920` (`1.78` aspect), and `>= 50` non-battle screens (`MAIN_MENU`, `LOADING`, `VS` intro, `"Fim da partida!"`, crown summary, occluded/black/corrupted frames).
   - Mandatory combat strata: tanks (`Giant`/`Golem`/`MegaKnight`), cycle units (`Knight`/`Musketeer`/`HogRider`), flying (`BabyDragon`/`Balloon`/`Minions`/`MegaMinion`), dense swarms (`Skeletons`/`Graveyard`/`GoblinGang`), stacked kiting/river crossings, Evolutions + Heroes, Royal Chef / Dagger Duchess / Cannoneer skins, and 3-crown destroyed King rubble.
5. **Immutable Manifest & Automated Gate Script (`scripts/verify_phase3_gates.py`):**
   - Commit `datasets/aegiscr_val_v1/manifest_sha256.json` (annotations + hashes; raw proprietary screenshots stored locally under gitignored `datasets/` per repository hygiene) and enforce non-zero CI exit whenever any gate `G-01..G-10` regresses.
