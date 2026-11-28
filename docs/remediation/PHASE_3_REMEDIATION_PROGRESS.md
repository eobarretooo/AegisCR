# AegisCR Phase 3 — Remediation Progress (`PHASE_3_REMEDIATION_PROGRESS.md`)

**Branch:** `remediation/phase3-p0-p1` (from `prep/phase3-live-vision-validation` @ `fe36745`)
**Scope authorized:** P0 (geometry, towers, teams, entities) and P1 (HUD, cards, tracking, MatchState). Phase 4 blocked.

Evidence regimes are kept separate: **synthetic** (pure math), **recorded** (716 MuMu 576x1280 frames in `Referencias/RoyaleBot/runs/live_frames/`), **live** (MuMu 720x1280 frames captured passively on 2026-11-28). No mAP / precision / recall is claimed without annotated ground truth.

## Baseline (before any fix, 2026-11-28)
- `pytest tests` → 70 passed; `pytest tests/audit_phase3_adversarial.py` → 20 passed (the adversarial file is not collected by default: `python_files = test_*.py`).
- `test_live_capture_bridge.py::...::test_bounded_reconnect_stops_cleanly_when_port_offline` fails/hangs on this host **with and without** remediation changes (environment-dependent: needs the MuMu ADB port offline). Deselected in remediation runs; not caused by this work.

## P0-1 — `DEF-P3-CRIT-01` BoardWarp double crop — **FIXED**
| Field | Value |
|---|---|
| Severity | Critical |
| Root cause | (1) Geometry: `VisionPipeline` cropped the arena with `SPLIT_BBOX`, then `YOLO11sDetector.detect` applied the full-screen `BoardWarp` margins again to the crop. (2) Preprocessing: the 9:16 crop (`SPLIT_BBOX_178`) produced a canonical layout different from 576x1280 (princess towers at x≈131/444 instead of 111/464, river ~24 px higher), so no single grid could be right on 720x1280. |
| Fix | One per-aspect affine (`ARENA_RECT_BY_ASPECT` in `aegiscr/contracts/geometry.py`) warps every frame into the same canonical 576x896 arena (`warp_to_canonical_arena` in `hud.py`), shared by detector and `TowerHPReader`. Canonical px ↔ tile via `ARENA_GRID_XYXY` (`canonical_to_tile` / `tile_to_canonical`, exact inverses). `BoardWarp(frame_w, frame_h)` composes screen ↔ canonical ↔ tile and raises `ContractViolationError` for uncalibrated aspect ratios instead of guessing. Off-grid detections are kept as measured (no clamping) and flagged `is_uncertain`. |
| Calibration provenance | 2.222 (576x1280): KataCR/RoyaleBot crop, grid re-measured on 13 recorded frames. 1.778 (720x1280, 1080x1920): least-squares fit of crown-tower centres on 3 live frames onto the 576x1280 canonical positions; 2 held-out live frames: max error 0.03 tile (x), 0.07 tile (y). Fit and hold-out frames come from the same match (static towers). |
| Files | `aegiscr/contracts/geometry.py`, `aegiscr/vision/{detector,hud,pipeline,inspector}.py`, `tests/test_phase3_geometry.py` (new), `tests/test_phase1_foundation.py`, `tests/test_phase3_pipeline.py`, `tests/audit_phase3_adversarial.py` (`test_e02` inverted to a regression assertion) |
| Before | Landmark/round-trip error 3.9–12.1 tiles; 3,499 OOB entities (30%) in 715/716 recorded frames; live Ally King at y=-2.8, bars at y=-6.9; HogRider frame 120 at (1.9, 14.0). |
| After | Round trip exact (≤1e-9) on 576x1280 / 720x1280 / 1080x1920 (synthetic). Princess-tower landmark error: recorded 576x1280 RMSE 0.186 / max 0.316 tile (n=24); live 720x1280 RMSE 0.187 / max 0.217 (n=15); live frames upscaled to 1080x1920 RMSE 0.177 / max 0.204 (n=15). Recorded corpus: 2 / 3,076 non-tower detections OOB (0.07%, 2 frames; flying sprites at the edge, flagged uncertain). HogRider frame 120 now (2.53, 17.61) vs audit visual y≈17.8. |
| Tests | `pytest tests --deselect <reconnect test>` → 78 passed, exit 0. **Correction:** passing `tests` and `tests/audit_phase3_adversarial.py` in one command silently skips the adversarial file, so `test_e02` was not run at the P0-1 commit; it is run on its own from P0-2 on (20/20). |
| Remaining risks | Landmark y bias ~+0.15 tile from sprite centre (foot point is `DEF-P3-MED-01`). Tower HP bars below the grid (ally king bar y≈-0.29) are still emitted as entities until CRIT-02. Only two aspect profiles are calibrated; others fail loudly. Live calibration rests on 5 frames of one match; re-check at Gate 3. |

## P0-2 — `DEF-P3-CRIT-02` Tower / HP-bar entity pollution and ally-tower inversion — **FIXED**
| Field | Value |
|---|---|
| Severity | Critical |
| Root cause | Integration: `YOLO11sDetector.detect` emitted all `TOWER_LABELS` (incl. `tower-bar`, `king-tower-bar`) as `DetectedEntity`, sent them through `side_cls_32` (trained without tower classes) and into the tracker, `BeliefTracker` and `MatchState.entities`. |
| Fix | Tower and bar labels are filtered with the non-unit labels in `detect`; crown towers exist only in `MatchState.towers`, whose team is fixed by ROI. Raw boxes remain available through `detect_boxes()` (used by the landmark test, available to a later destroyed-tower cross-check). |
| Files | `aegiscr/vision/detector.py`, `tests/test_phase3_geometry.py`, `tests/test_vision_inspector.py`, `tests/audit_phase3_adversarial.py` (`d10`, `e03` inverted; `e02` stretched-frame check removed) |
| Before | 8,207 / 11,667 entities (70.34%) were towers/bars; 93.5–98.7% of ally towers labelled ENEMY; live: 100% ally towers ENEMY; 41 tower tracks in frames 85..125. |
| After | 0 tower entities on 716 recorded + 5 live frames (3,112 entities, 2 off-grid). `MatchState.towers` teams: 3 ALLY + 3 ENEMY by construction. Frames 85..125: 0 tower tracks, 36 track IDs (was 83). |
| Tests | `pytest tests --deselect <reconnect test>` → 78 passed; `pytest tests/audit_phase3_adversarial.py` → 20 passed. |
| Remaining risks | Unit team errors persist: on frame 121 the single allied HogRider is labelled ENEMY (side_cls_32, `DEF-P3-MED-02`); the adversarial `e03` pins this until P1. Destroyed-tower detection no longer gets any help from YOLO tower boxes (it never did; `CRIT-03`). The `e02` 1080x1920 check stretched a 576x1280 frame to 9:16, which is not a real render; tower HP per resolution is re-tested in CRIT-03 on real frames. |

## P0-3 — `DEF-P3-CRIT-03a` Tower ROIs on unresized / resolution-dependent arena — **FIXED (ROI placement); HP value still wrong → P1**
| Field | Value |
|---|---|
| Severity | Critical (part a of CRIT-03) |
| Root cause | Preprocessing: `FastHUD.process` passed the unresized, aspect-dependent arena crop to `TowerHPReader`, whose `FIXED_TOWER_ROIS` are 576x896 integer boxes. |
| Fix | Already removed by P0-1: `FastHUD` reads towers from the shared canonical warp. This step adds evidence and a regression test. |
| Files | `tests/test_phase3_geometry.py` (`test_tower_rois_land_on_detected_hp_bars_at_every_resolution`, strict-xfail `test_tower_hp_ratio_matches_visible_numbers`) |
| Evidence | Each standing-tower ROI overlaps the YOLO-detected HP bar with IoU 0.49–0.80 on live 720x1280 (5 frames) and recorded 576x1280 (3 frames); labelled ROI crops inspected visually. Before: live 720x1280 read the living ally princess as `0/3052 DEST`. |
| HP ground truth (visual, 2 frames, 11 towers) | Bars on screen show the numbers. live_3 (720x1280): E-L 3348, E-R 2804, A-King 3379/5832, A-L 1976, A-R destroyed. Recorded 005933/0089.46 (576x1280): E-L 2516, E-R 3509, A-L 2874, A-R 1537, kings undamaged. All Lv13 (princess 3668, king 5832). |
| Measured after P0 | Destroyed / undamaged-king states: 4/4 correct. Fill ratio on the 8 damaged bars: mean abs error 7.1 points, max 34.5 (A-L live_3 1976/3668 read as 0.88: the blue tower roof behind the bar passes the ally HSV mask); 6/8 within 4.3 points. Absolute HP additionally biased −17% because `max_hp` is fixed at Lv11 (3052 / 4824). |
| Remaining (P1, CRIT-03 b–d) | Fill measurement robust to the tower body behind the bar, level/max-HP reading, destroyed-king recall, troop walk-over. Pinned by the strict xfail test. |

## Gate 1 (P0) status
- Geometry (G-01 landmark part): pass on 576x1280 recorded, 720x1280 live, 1080x1920 upscaled-live.
- Tower/bar entities (G-02): 0 on 721 frames; tower team 100% by construction.
- Unit team classification: **not fixed** (side_cls_32 flips, e.g. allied HogRider frame 121 → ENEMY); planned with P1 (`DEF-P3-MED-02`).
- Live re-validation (Gate 3) not run; MuMu capture needs the user.

## P1-1 — `DEF-P3-CRIT-03` (b–d) Tower HP value, destroyed king, max HP — **PARTIALLY FIXED**
| Field | Value |
|---|---|
| Severity | Critical |
| Root cause | Post-processing: the fill reader counted every team-coloured column in rows 20–85 % of the ROI, which for ally princesses is mostly the blue tower body under the bar (and digits); an empty-looking king ROI was always "undamaged"; `max_hp` was hard-coded to level 11. |
| Fix | `TowerHPReader._calculate_fill_fraction` finds rows with a fill-left / dark-track-right step and takes the median boundary (no step → full bar). Kings without a bar are undamaged only if their gold level crown is visible (`_king_crown_visible`), otherwise destroyed. `TOWER_MAX_HP_BY_LEVEL = {11: (3052, 4824), 13: (3668, 5832)}`, both read from full bars on screen; level passed via `FastHUD(tower_level=...)` / `TowerHPReader.read(..., tower_level=...)`, default 11. |
| Files | `aegiscr/vision/hud.py`, `tests/test_phase3_geometry.py` (GT expanded to 11 frames / 51 towers; strict-xfail replaced by a passing gate test), `tests/audit_phase3_adversarial.py` (`e08`: black frame no longer has two alive kings) |
| Ground truth | HP numbers read by eye on 11 frames from 6 matches (5 recorded at 576x1280 incl. the pink Lv11 arena, 1 live at 720x1280), levels 11 and 13; Royal Chef / unknown tower-troop skins excluded. |
| Before | 8 damaged bars: mean error 7.1 points, max 34.5; destroyed kings 0/4 recall; absolute HP −17 % on Lv13. |
| After | 51 towers: HP-ratio mean error 0.92 points; all but one ≤ 4.3 points; the outlier (18.7 points) is `005933/0088.45` ally-left bar partly covered by a troop. Destroyed princesses 100 % on GT. Destroyed kings flagged on the 4 lost-match endings only (18 trailing frames; checked visually on one frame per match), 0 elsewhere in 716 recorded + 5 live frames (2 false positives removed by widening the crown probe). Max HP exact when the configured level matches. |
| Remaining risks | Tower level is configured, not read: live MuMu is Lv13 while the default is 11 → wrong absolute HP (ratio still right) unless `tower_level=13` is passed. Badge-level recognition attempted with white-digit width and rejected (digits are dark on gold); needs glyph templates (asset decision). Tower-troop skins (Royal Chef 2703 etc.) not handled. Troop occlusion over a bar can read full. Crown/rubble thresholds rest on 4 matches. |

## P1-2 — `DEF-P3-HIGH-01` 267-class mapping truncation and wrong kinds — **FIXED (mapping); F1 not measured**
| Field | Value |
|---|---|
| Severity | High |
| Root cause | Integration: a hand-written 41-entry label map covered 49/267 classes, `-hero` was never stripped, `.split("-evolution")` leaked `-evolution-symbol` / `-shock` as units, kinds came from incomplete sets (graveyard/rage as troops). |
| Fix | `scripts/gen_card_catalog.py` generates `CanonicalCardID` (124 cards; legacy string values preserved), `aegiscr/contracts/card_catalog.py` (elixir, kind, level-11 HP, fandom revid per card) and `aegiscr/vision/yolo_labels.py` (unit / spawned / tower / projectile / non-unit / unmapped routing for all 267 classes). Source: ClashAI `cards_stats.json` = clashroyale.fandom.com level-11 data (CC BY-SA), generated 2026-08-26. `CARD_ELIXIR_COSTS` is derived from the catalog. |
| Files | `scripts/gen_card_catalog.py`, `aegiscr/contracts/{primitives,card_catalog}.py`, `aegiscr/vision/{detector,yolo_labels}.py`, `aegiscr/state/belief_tracker.py`, `tests/test_card_catalog.py` |
| Before | 49/267 classes mapped; UNKNOWN 26.58 % of emitted non-tower detections (716 recorded frames); 3 stale elixir costs. |
| After | 267/267 classes routed (180 unit, 6 spawned, 8 tower, 3 projectile, 59 non-unit, 11 unmapped with no source card: baby-goblin, barbarian-launcher, goblin-brawler, hog, minion-giant, party-hut, party-rocket, raging-prince, rocket-silo, royal-guardian, terry). UNKNOWN on 716 frames: 20/3,076 = 0.65 % (16 Executioner axes = projectiles by design, 4 goblin-brawler = 0.13 % unmapped). Corrected costs: Skeleton Barrel 3, Electro Wizard 4, Ice Wizard 3. |
| Not measured | Canonical F1 / mAP (G-03 second half) needs annotated ground truth (`datasets/aegiscr_val_v1`); YOLO misclassifications (e.g. BabyDragon→Giant) are untouched. |
| Remaining risks | Catalog is level-11 HP and 2026-08-26 balance; re-run the generator after balance changes. Unknown-cost fallback `CARD_ELIXIR_COSTS.get(card, 3)` in BeliefTracker / MatchStateManager remains until CRIT-07. |

## P1-3 — `DEF-P3-CRIT-04` Hand cards: workstation paths, 12 templates, duplicates, fixed cost — **FIXED (single deck); multi-deck not validated**
| Field | Value |
|---|---|
| Severity | Critical |
| Root cause | Pre-processing + post-processing: hard-coded `c:\Users\Renan\...` template paths with 12 cards; colour matching of the whole slot against differently framed card art; per-slot argmax (duplicates); `elixir_cost=3`; saturation of the whole slot (blue border) as availability. |
| Fix | Templates from `AEGISCR_CARD_TEMPLATES` or `Referencias/` relative to the package (110 cards load); slot and template art windows aligned on the card-frame interior; greyscale `matchTemplate` with 8 % slack; empty slot = low grey spread; joint assignment of next + 4 slots without repeats; cost from the card catalog; available = shown in colour (the game greys unplayable cards); `CARD_MIN_SCORE` 0.45 full catalog / 0.25 with a known deck. |
| Files | `aegiscr/vision/hud.py`, `tests/test_phase3_hand_gt.py` (new), `tests/audit_phase3_adversarial.py` (`e07` 7A/7B inverted) |
| Ground truth | 27 frames by eye (5 recorded matches + 3 live 720x1280 frames), 108 hand slots incl. 9 empty and 41 greyed cards, 23 legible next cards; one deck (Hog 2.6). |
| Before | Hog 2.6 card id 53.0 %, cost 12.1 %, grey-card availability FP 63.6 %, duplicate hands 40.2 % of frames. |
| After | Known deck: card id 106/108 (98.1 %), availability 108/108, next 23/23, 0 duplicate hands, cost = catalog for every recognised card. Full 110-card catalog (no deck): card id 95/108 (88.0 %) — misses are greyed / recharge-wiped Hog and Musketeer read as Ice Wizard, Heal Spirit, Lumberjack. |
| Remaining risks | In-sample: thresholds tuned on the same 27 frames; only one deck seen. Without a known deck the 98 % gate (G-06) is not met. Templates are local game art (not in Git); missing templates → all UNKNOWN with a warning. `VisionPipeline` must be given `FastHUD(deck=...)` to use the deck lock. |

## P1-4 — `DEF-P3-HIGH-06` Elixir validity and `DEF-P3-CRIT-05` ScreenState gate — **FIXED (validity); continuous MAE not measured**
| Field | Value |
|---|---|
| Severity | High / Critical |
| Root cause | Post-processing: elixir validity was a dark-track heuristic (popups read as valid 0.0); `FastHUD` defaulted every frame to `IN_MATCH`; `VisionPipeline` dropped all validity flags. |
| Fix | `ElixirReader` valid only with the drop icon (magenta 0.34–0.37 in battle vs 0.00 elsewhere) and ≥ 85 % of the bar covered by fill or navy track; fill end = last magenta run ≥ 8 px; pale-pink spend animation counts as fill. `ScreenState`: `IN_MATCH` = valid elixir + legible hand (≥ 2 known cards) + both kings standing; one king in rubble = `MATCH_OVER`; else `UNKNOWN`. `MatchState.hud_valid` added; `VisionPipeline` holds the last valid elixir when the HUD is unreadable. |
| Files | `aegiscr/vision/{hud,pipeline}.py`, `aegiscr/contracts/schemas.py`, `tests/test_phase3_hand_gt.py`, `tests/audit_phase3_adversarial.py` (`e08`) |
| Before | Popup over HUD → `elixir=0.0, valid`; `ScreenState.IN_MATCH` on 18/18 end screens, black frames and loading screens. |
| After | Integer elixir (floor vs drop digit) 26/27 GT frames — the miss is a white pip-completion flash (3.67 vs 4). Black / noise / loading screens: elixir invalid. End screens: 0/18 `IN_MATCH` (12 `UNKNOWN`, 6 `MATCH_OVER`). 721 recorded + live frames: 692 `IN_MATCH`, 18 `MATCH_OVER` (lost-match endings), 11 `UNKNOWN` (1 loading, 1 taskbar popup, 4 end-of-match hand reveal, 5 battle frames with a banner over the elixir bar — fail-closed). All 27 GT battle frames `IN_MATCH`. |
| Not measured | Continuous elixir MAE ≤ 0.15 (G-07) needs fractional ground truth; only the integer digit is observable by eye. `LOADING` / `MAIN_MENU` are not detected positively (they read `UNKNOWN`). |

## P1-5 — `DEF-P3-CRIT-11` Clock domains, pixel-blind timer, wrong phase rules — **FIXED (regulation single/double); x3 / overtime not observed**
| Field | Value |
|---|---|
| Severity | Critical |
| Root cause | Integration + missing perception: `MatchStateManager.step()` defaulted to `time.time()` while `update_time()` used match time; `FastHUD` computed `180 - elapsed_s` and phases from elapsed time with wrong rules (0 pixels read). |
| Fix | `TimerPhaseReader`: clock box and x2 badge located by frame width; digit blobs (white or red) segmented, the rightmost 3 kept, matched by NCC against local digit templates; any digit below 0.60 → `None` → elapsed-time fallback at confidence 0.3. Phase = `DOUBLE_ELIXIR` iff the magenta x2 badge is visible. `MatchStateManager.step()` defaults to the match clock. Templates: `scripts/build_clock_digit_templates.py` → `Referencias/aegiscr_eval/clock_digits.npz` (local). |
| Files | `aegiscr/vision/hud.py`, `aegiscr/state/match_state.py`, `scripts/build_clock_digit_templates.py`, `tests/clock_gt.py`, `tests/test_phase3_clock_gt.py`, `tests/test_phase3_hud.py`, `tests/audit_phase3_adversarial.py` (`e01` 1B inverted) |
| Ground truth | 56 clocks read by eye (5 recorded matches every ~13 frames + 5 live 720x1280 frames), incl. 5 red-digit clocks. |
| Before | Clock MAE 7.25 s (max 23.1 s); x2 missed on 100 % of double-elixir frames; live `SINGLE_ELIXIR` lock during x2; epoch/relative clock mix in `MatchStateManager`. |
| After | Leave-one-match-out: 55/56 clocks read, all 55 exact (MAE 0.00 s on read frames), 1 unread → fallback. Templates from all 56: 56/56 exact (in-sample). x2 badge present iff clock ≤ 1:00 on 56/56 frames; x2 first appears 113–114 s into each recorded match and on live frames at 0:34 but not at 1:23. |
| Not covered | x3 elixir, overtime and tiebreaker HUD were never observed → never reported (`shortcut` comment in code). Clock MAE includes no overtime frames. |

## P1-6 — `DEF-P3-CRIT-06`, `HIGH-03`, `HIGH-04`, `HIGH-05` Tracker lifecycle, assignment, timing, uncertainty — **FIXED (invariants); IDF1/MOTA not measured**
| Field | Value |
|---|---|
| Severity | Critical / High |
| Root cause | Temporal association: 1-frame confirmation, tentative tracks never removed, `predict()` clamped to the grid, card overwritten on 1 frame and no kind gate (chimeras), greedy assignment, frame-count expiry, global dt with a 5 ms floor, uncertainty recomputed from smoothed values only. |
| Fix | See commit `2253efe`: exact Kuhn-Munkres (`_hungarian`), kind gate, team penalty + 3-vote card/team hysteresis, tentative→confirmed on the 2nd hit, missed tentative removed, missed confirmed → LOST (not emitted), time-based expiry (`max_lost_time_s=1.2`), per-track dt, unclamped prediction, velocity skipped below 15 ms and capped (6 / 12 / 0 tiles/s), uncertainty from the detection, duplicate suppression for single-unit cards within 0.75 tiles. |
| Files | `aegiscr/vision/tracker.py`, `tests/test_phase3_tracker.py`, `tests/test_phase3_pipeline.py`, `tests/audit_phase3_adversarial.py` (`d01`–`d08`, `e03`–`e06` inverted; `d09` kept as an open HIGH-02 marker) |
| Checks | Hungarian vs brute force: 0 mismatches on 400 random matrices (synthetic). FPS invariance: removal between 1.2 s and 1.2 s + one frame at 30 / 4 / 2 / 1 FPS (synthetic). |
| Recorded corpus (716 frames, ~1 FPS, same detections) | Old vs new: tracks that changed card 202 → 42; max speed 25.6 → 3.8 tiles/s; emitted entities 3,776 → 2,339 (only confirmed tracks seen this frame); cross-kind tracks 0 → 0 (towers were already removed in P0); track IDs 350 → 378 (at ~1 FPS a flickering detection kills its tentative track). Frame 121: allied HogRider stays ALLY through the 1-frame side flip (adversarial `e03`). |
| Not measured | IDF1 / MOTA / HOTA (G-08) need annotated trajectories; the audit's 41-frame MOT annotation is not in the repository. The recorded corpus is ~1 FPS; live inference is ~12 FPS and was not re-run. |
| Remaining risks | Occluded units vanish from `MatchState.entities` until re-acquired (coasting with occlusion metadata is `DEF-P3-MED-05`, P2). `to_entity_state()` still reports hp 800 / level 11 (`DEF-P3-HIGH-02`). |

## P1-7 — `DEF-P3-CRIT-07` Belief elixir drain and `DEF-P3-CRIT-08` ledger lock / false confirmations — **FIXED (invariants)**
| Field | Value |
|---|---|
| Severity | Critical |
| Root cause | Integration: `BeliefTracker` deduplicated by `(card, time)` and re-charged surviving units every 1.2 s; `VisionPipeline` never expired actions nor exposed reserved elixir; `check_confirmations` accepted pre-existing units, towers and an `UNKNOWN` wildcard. |
| Fix | Belief: once per `entity_id`, swarm window only for new IDs, spawner-children suppression (`SPAWNER_CHILDREN`, from `VISION_SYSTEM_DESIGN.md` / ClashAI mechanics), no guessed cost. Ledger: first-sighting time per `entity_id`, confirmation only by allied non-tower same-card entities first seen after the send, `UNKNOWN`/`EMPTY` refused at `plan_action`. Pipeline: observe + expire every tick, `MatchState.reserved_elixir`. |
| Files | `aegiscr/state/{belief_tracker,pending_ledger}.py`, `aegiscr/vision/pipeline.py`, `aegiscr/contracts/schemas.py`, `tests/test_phase2_edge_cases.py` (distinct entity IDs), `tests/audit_phase3_adversarial.py` (`e01`, `e07` 7C, `e10` inverted) |
| Before | 36 deductions over 41 frames, opponent elixir 0.00–0.42, allied HogRider in the opponent deck; SENT actions never expired; false confirmations by pre-existing units and `UNKNOWN`. |
| After | Same Tombstone over 5 × 1.3 s → charged once (synthetic). Frames 85..125 (recorded): opponent elixir 4.79 at the end, cycle `Skeletons, Barbarians, Skeletons, Skeletons`, inferred deck `Tombstone, IceWizard, Skeletons, BabyDragon, Graveyard, IceSpirit, Bats, Barbarians`, allied HogRider absent. 10 s-old SENT action expires on the next tick. |
| Remaining risks | The inferred opponent deck still contains likely detector/side errors (Ice Spirit, Bats) and repeated Skeletons (Graveyard bodies when the Graveyard itself is not tracked); no ground truth for the opponent's deck in this match. An ID switch mid-lane can still double-charge (tracker-dependent). |

## P1-8 (requested after P1) — `DEF-P3-MED-02` Troop side — **PARTIALLY FIXED (tiers 1 and 3)**
| Field | Value |
|---|---|
| Root cause | `side_cls_32` ran on every box with no deck knowledge and no temporal smoothing. |
| Fix | Tier 1: `YOLO11sDetector(own_deck=...)` / `VisionPipeline(own_deck=...)` force `ENEMY` on recognised cards outside our deck (unless we carry Mirror); only own-deck cards go to `side_cls_32`. Tier 3: tracker team hysteresis (3 consecutive votes, P1-6). Tier 2 (HSV level-badge check) not done. |
| Files | `aegiscr/vision/{detector,pipeline}.py`, `tests/test_phase3_side.py` |
| Before / after | 716 recorded frames, Hog 2.6 deck: non-deck detections labelled `ALLY` 76 → 0. Frame 121 allied HogRider flip absorbed by hysteresis (P1-6). Tracks that changed team over the corpus: 10 → 10 (unchanged). |
| Not measured | Unit side accuracy ≥ 97 % (G-04) needs team ground truth; side errors on our own cards (mirror cards) are unmeasured. Without `own_deck` nothing changes. |

## Post-Gate-3 — Hand misreads on selected / sliding cards — **FIXED on the live sequences**
| Field | Value |
|---|---|
| Root cause | Found live: a selected card is lifted ~10 % (art outside the search window) and a card sliding into a slot is misread for one frame. |
| Fix | Template search slack (top 0.10, bottom/sides 0.08); `HandStabilizer` in `FastHUD` (new card after 2 identical consecutive readings, previous card shown unavailable meanwhile, emptying immediate; reset with the pipeline). |
| Before / after | Gate 3 run 1 frames 20–24: lifted Ice Spirit read as Log/Musketeer 5/5 → correct 5/5. One-frame misreads over 260 live frames: 4 → 0. Hand GT 106 → 107/108. Cost: a new card appears 1–2 frames late (≈ 0.2–0.4 s at the live inference rate), unavailable meanwhile. |
| Files | `aegiscr/vision/{hud,pipeline}.py`, `tests/test_phase3_hand_gt.py` (stabilizer unit test + 28 live animation frames in `Referencias/aegiscr_eval/live_720x1280/anim_*.png`) |
| Risks | Slack value chosen in-sample on the same GT; one deck, one live match. |

## Full-remediation wave (P2 / P3 and the remaining P1 items) — 2026-11-28
| Defect | Status | Commit | Evidence (source) |
|---|---|---|---|
| CRIT-10 buffer re-reads / spin | Fixed | `50bcaec` | strictly increasing frame ids under a 350 ms stall with a 100 Hz consumer (SYN) |
| CRIT-09 None / stale frames | Fixed | `50bcaec` | `update(None)` / 60 s-old frame → UNKNOWN, state untouched (adversarial e09) |
| MED-04 replay clock | Fixed | `50bcaec` | replayed timestamps equal the recorded file times (e09) |
| Reconnect robustness | Fixed | `90eff57` | explicit device id no longer falls back to MuMu; bounded-reconnect test passes (13/13 bridge tests) |
| LOW-01/02/03, HIGH-07 | Fixed | `b5ccb42` | 0 pytest warnings; clean clone from another CWD: 38 passed / 59 skipped / 0 failed; `cancel_all_pending` |
| HIGH-02 unit HP / velocity / level | Fixed | `3d991d6` | Tombstone bar 0.32 vs ~0.30 by eye at 8x (REC); level reported unknown |
| MED-05 occlusion coasting | Fixed | `3d991d6` | 0.35 s predicted, uncertain, `missed_frames` (d09) |
| MED-01 NMS | Partially fixed | `8131565` | 2 extra stacked pairs kept on 169 frames; foot point and turret FP open |
| MED-03 async HUD | Fixed | `7b07060` | 169/169 identical states; 66.3 → 39.4 ms mean (REC) |
| PR #1 review | 3 fixed, 2 rejected | `e443805` | gated Hungarian, one ledger clock, producer cleanup (test fails without fix); Furnace kept as troop per sourced data |
| Evaluation | Added | `6b759fc`, `4d994b2` | metrics module, `datasets/aegiscr_val_v1`, `evaluate_gt.py`, synthetic MOT (held-out seeds: IDF1 0.94 / MOTA 0.97 @12 FPS) |
| Long session | Measured | — | 3 380-frame soak: 38.6 ms mean / 46.6 ms P95, RAM +1.9 MiB (plateau), VRAM 197 MiB (REC) |
| Docs | Updated | `38c9089`, `ca235aa` | docs/ reorganised, English README, CONTRIBUTING, MIT license |

Final status of all 28 defects: [PHASE_3_FINAL_TECHNICAL_AUDIT.md](PHASE_3_FINAL_TECHNICAL_AUDIT.md).

## Live re-validation and independent test — 2026-11-28 (second MuMu session)
- Independent test split (new match, never used for tuning): hand 48/48, next 10/10, clock 12/12, phase 12/12, elixir 11/12, tower HP MAE 1.73 pt with two covered-bar misses.
- Follow-up fixes found by the live data: monotonic tower HP + full-bar elixir (`cd2c899`), no duplicate card from a held slot (`77958bf`).
- 3 000-frame live soak: 29 FPS, 37.1 ms mean / 47.1 ms P95, no tower leaks or off-grid entities.
- Gates: P0 APPROVED · P1 APPROVED · P2 CONDITIONALLY APPROVED · P3 APPROVED · LIVE APPROVED · FINAL CONDITIONALLY APPROVED (see [PHASE_3_READINESS_DECISION.md](PHASE_3_READINESS_DECISION.md)).
