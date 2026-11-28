# AegisCR Phase 3 — Live & Recorded Vision Validation Report (`LIVE_VISION_VALIDATION_REPORT.md`)

**Document ID:** `VAL-P3-VISION-INSPECTOR-001`  
**Branch:** `prep/phase3-live-vision-validation`  
**Date:** November 27, 2026  
**Scope:** Documentation of the passive `VisionDiagnosticInspector` tool ([aegiscr/vision/inspector.py](../../aegiscr/vision/inspector.py), [tests/test_vision_inspector.py](../../tests/test_vision_inspector.py)), quantitative and side-by-side visual validation across `716` real recorded MuMu Clash Royale battle frames and `18` non-battle screens, and transparent operational status of interactive live MuMu Clash Royale session testing (§6 Etapa D).

---

## 1. Executive Validation Summary & Honest Regime Separation

> [!CAUTION]
> **LIVE INTERACTIVE MUMU CLASH ROYALE VALIDATION (§6 ETAPA D — EXECUTED ON `2026-11-28`):**
> - **Live Passive Video Capture (`ScrcpyStreamBridge` on `127.0.0.1:16384` via MuMu exclusive `adb.exe`):** **`VERIFIED & PROVEN`** — Delivered **`30.28 – 42.99 FPS`** live `720×1280` H.264 frames (`129` stream frames in CLI `--live` probe + `1,732` stream frames across `48.6 s` continuous streaming before an external platform server restart terminated the background process at `~50 s`; `0` touch/game commands issued).
> - **Live Visual Comprehension (`VisionPipeline` Phase 3 Baseline):** **`FAILED IN LIVE GAMEPLAY`** — While DirectML inference ran stably at **`12.17 – 12.57 FPS`** (`79.64 ms` mean / `92.58 ms` P95 at `720×1280`), live 3-pane inspection against real gameplay (`36ono scope` vs `Trainer Cheddar II`) proved that `MatchState` suffers severe coordinate distortion (`y = -2.8` / `-6.9` OOB), `100%` Ally-tower-to-Enemy team inversion, massive `720×1280` Tower HP corruption (`0/3052 DEST` on living `3445 HP` Ally Left Princess; `153/3052` on `3348 HP` Enemy Princesses), `HogRider -> Cannon` hand misreads, `SINGLE_ELIXIR` phase lock during `x2` Elixir, and **`733` tracker IDs spawned in `48.6 s`** with cross-kind chimeras (`king-tower -> IceWizard`, `Poison -> Musketeer`, `Musketeer -> Log`).

| Validation Regime | Execution Status | Sample Size | Key Outcome |
|---|---|---:|---|
| **1. `VisionDiagnosticInspector` Tool & Unit/Integration Tests** (`Etapa E`) | **`EXECUTED & VERIFIED`** | `4/4` tests (`1.87 s`) | Side-by-side 3-pane diagnostic renderer, telemetry engine, and passive CLI verified with `100%` raw-pixel preservation and `1:1` `VisionPipeline.update()` parity. |
| **2. Real Recorded MuMu Clash Royale Captures** (`Referencias/RoyaleBot/runs/live_frames/match_*` + `live_logs/*.end.png`) | **`EXECUTED & VERIFIED`** | `716` battle frames (`7` matches) + `18` non-battle PNGs | `49.18 ms` mean / `56.38 ms` P95 DirectML latency; surfaced `8,207` leaked tower entities (`70.34%`), `3,499` OOB entities (`99.86%` of frames), `288/716` (`40.22%`) duplicate hands, and `18/18` (`100%`) non-battle `IN_MATCH` FPs. |
| **3. Manual Human Ground-Truth Subsets** | **`EXECUTED & VERIFIED`** | `N=25` Det, `N=42` HUD, `41`-frame MOT (`85..125`) | Canonical Card F1 `52.04%`, Native Tower HP MAE `1,071.88 HP` (`30.62%`), Hog 2.6 Hand ID `53.0%` (`12.1%` cost), Raw `IDF1 = 0.285`, `MOTA = -3.062`. |
| **4. Model Pseudo-Labels** (`runs/mumu_dataset/`) | **`EXCLUDED (CIRCULAR)`** | `2,000` `.jpg` + `.txt` | Proven to be unverified `yolo11s_cr.onnx` self-dumps; barred from ground-truth scoring (`DEF-P3-HIGH-08`). |
| **5. Live Interactive MuMu Clash Royale Session** (`§6 Etapa D`, `720×1280` @ `127.0.0.1:16384`) | **`EXECUTED & VERIFIED`** (`Capture PROVEN` / `Vision FAILED`) | `1,861+` live H.264 stream frames (`28` saved 3-pane `.diag.png` renders across CLI probe + `48.6 s` continuous run) | `30.28–42.99 FPS` live capture (`79.64 ms` mean / `92.58 ms` P95 DirectML); confirmed live `720×1280` `BoardWarp` OOB, `TowerHP` `0/3052` & `153/3052` corruption, `733` tracker IDs in `48.6 s`, VFX FPs (`monk`, `elixir-golem-mid`), and `x2` phase blindness. |

---

## 2. `VisionDiagnosticInspector` Architecture & Verification (`Etapa E`)

Implemented in [aegiscr/vision/inspector.py](../../aegiscr/vision/inspector.py) with automated verification in [tests/test_vision_inspector.py](../../tests/test_vision_inspector.py):

### 2.1 Non-Invasive Side-by-Side Composite Canvas (`1832 x 1346` BGR at `1280p` height)
`VisionDiagnosticInspector.render_comparison_frame(...)` constructs a deterministic three-pane diagnostic view **without mutating `RawFrame.data`, `DetectedEntity`, `TrackedEntity`, or `MatchState`** and **without hiding or filtering any pipeline error**:
1. **Left Pane (`Raw Frame`):** Unedited BGR pixels (`np.array_equal` verified in `test_render_comparison_frame_preserves_raw_pixels_and_immutability`) with a separated top metadata header (`frame_id`, resolution, source, `match_time_s`).
2. **Center Pane (`Annotated Vision + HUD Overlay`):**
   - Draws every `DetectedEntity` and `TrackedEntity` bounding box color-coded by `Team` (`ALLY` cyan-blue, `ENEMY` crimson-red), dashed yellow border + `[UNCERTAIN]` badge when `is_uncertain=True`, and bright warning magenta border + `[OOB!]` tag whenever `not TilePoint.is_valid()` (`x < 0`, `x > 18`, `y < 0`, or `y > 32`).
   - Annotates `#track_id` (or `#raw` / `GHOST(miss=k)` for unassociated or missed/zombie tracks), `raw_label -> card_id`, confidence `0.xx`, `Team`, `EntityKind`, full-screen pixel center `px:(px, py)`, and projected tile coordinate `tile:(tx, ty)` with collision-staggered dark pills.
   - Overlays exact `SPLIT_BBOX` arena crop bounds, `FIXED_TOWER_ROIS` boxes with read `hp/max_hp`, `HAND_SLOT_BOXES` (`S0..S3` + `NEXT`, `READY`/`WAIT`, `cost`, and magenta `DUP!` warning), and `ElixirReader` strip ROI.
3. **Right Pane (`18x32 Canonical Tactical Mini-Map + HUD State + Telemetry Dashboard`):**
   - **`18x32` Canonical Arena Grid with Explicit Out-of-Bounds Gutters (`y in [-10, 35]`):** Plots river (`y=16.0`), left/right bridges (`x=3.5, 14.5`), reference crown tower footprints, multi-frame track trajectories, dynamic unit circles, and leaked `EntityKind.TOWER` diamonds—making negative-`y` double-crop shifts (`y = -4.1`, `y = -8.1`) and river-side inversions (`HogRider` at `y = 14.0` vs true `17.8`) immediately visible.
   - **HUD & MatchState Readout:** `ScreenState`, `MatchPhase`, clock (`rem` / `elap`), `Ally Elixir`, `Opponent Elixir Belief [min..max]`, all 6 Tower HPs (`ACTV`/`IDLE`/`DEST`), and 4 Hand Slots + `NEXT`.
   - **Live Telemetry & Anomaly Dashboard:** `Capture FPS`, `Inference FPS`, `Mean Latency (ms)`, `P95 Latency (ms)`, `Dropped Frames`, `Duplicate Frames` (`getattr(frame.metadata, 'is_duplicate', False)`), `Delayed/Stale Frames` (`getattr(frame.metadata, 'is_delayed', frame.is_stale())`), `Entity Count` (`total / troop / bldg / spell`), `Entity Anomalies` (`leaked_towers / OOB / uncertain`), `Emulator State`, `Connection State`, and `ONNX Provider`.

### 2.2 Passive Inspection Guarantee
- `VisionDiagnosticInspector` imports zero input-dispatch modules and contains **zero** `adb shell input`, `tap`, `swipe`, `keyevent`, memory-reading, or Frida hooks (`VERIFIED`).
- Writes diagnostic `.diag.png` renders and `diagnostic_summary.json` **only** when `--out-dir` is explicitly passed; during this preparation task, all diagnostic renders were written exclusively to the untracked scratch workspace (`0` binary images added to Git).

---

## 3. Scenario-by-Scenario Validation on Real Recorded MuMu Captures (`§6.1–6.4`)

Evaluated across all `7` recorded MuMu Clash Royale match folders (`576x1280`, `716` frames total) and `18` `live_logs/*.end.png` screens, accompanied by direct visual inspection of rendered side-by-side `.diag.png` outputs:

### 3.1 Combat Unit & Archetype Coverage (`§6.1`)

| Scenario Category | Real MuMu Corpus Presence & Sample Frame | Observed Detector / Pipeline Behavior (`VERIFIED`) | Failure Mode Exposed by Inspector |
|---|---|---|---|
| **Giant / Heavy Tanks** (`Giant`, `MegaKnight`, `ElixirGolem`, `Pekka`, `RoyalGiant`) | `mega-knight` (`35x`), `elixir-golem-{big,mid,small}` (`90x`), `giant-hero`, `royal-giant` (`4x`), `pekka` (`2x`) — e.g. `match_065614/0161.81.jpg` | Localized reliably by `yolo11s_cr.onnx` (`conf=0.75..0.93`), **but** `mega-knight`, `elixir-golem-*`, and `giant-hero` all collapse to `CanonicalCardID.UNKNOWN`! | Truncated `YOLO_LABEL_TO_CANONICAL` + missing `-hero` stripping (`DEF-P3-HIGH-01`); uniform `hp=800/800` (`DEF-P3-HIGH-02`); torso center shifts tall tanks `+0.8..1.2` tiles (`DEF-P3-MED-01`). |
| **Knight** (`knight`, `knight-evolution`, `knight-hero`) | `knight` (`66x`), `knight-evolution` (`5x`), `knight-hero` — e.g. `match_065614/0161.81.jpg` | `knight` and `knight-evolution` map to `CanonicalCardID.KNIGHT`; `knight-hero` collapses to `UNKNOWN`. | Near-backline combat (`0161.81.jpg`) projects `knight-evolution` out-of-bounds to `tile:(10.5, -0.3) [OOB!]` (`DEF-P3-CRIT-01`). |
| **Musketeer** (`musketeer`) | `188` detections across `7` matches — e.g. `match_102038/0024.64.jpg`, `match_005933/0130.99.jpg` | Strong arena localization (`conf=0.82..0.92`) and `Musketeer` mapping when unobstructed. | Projected `-5.2` tiles too low on ally defense (`tile:(4.1, 4.8)` when standing near Princess line); in HUD, grayscale uncharged `Musketeer` misreads `6/6` times as `Giant` (`DEF-P3-CRIT-04`). |
| **Baby Dragon** (`baby-dragon`) | `64` true detections (`match_005933` `frames 88..98`) + misclassified frame `0031.51.jpg` | Detected cleanly during glide, **but** in `005933/0031.51.jpg` (`px=(377,623)`), fire-breath VFX causes YOLO to misclassify Enemy `BabyDragon` as `giant -> Giant (0.59)`! | VFX class confusion (`BabyDragon -> Giant` falsified prior `DETECTION_EVALUATION.md` claim; `DEF-P3-HIGH-09`) + `4` ID switches with `IceWizard`/`Skeletons` (`DEF-P3-CRIT-06`). |
| **Skeletons & Swarms** (`skeleton`, `skeleton-evolution`, `goblin`, `barbarian`) | `skeleton` (`585x`), `skeleton-evolution` (`69x`), `goblin` (`58x`), `barbarian` (`36x`) — e.g. `005933/0094.90.jpg` | Individual bodies detected (`conf=0.35..0.85`), mapping to `Skeletons`/`Goblins`/`Barbarians`. | Decorative arena grass sword triggers `skeleton (0.32)` FP (`0094.90.jpg`); greedy `_linear_assignment` + `TENTATIVE` zombies (`Track 25`, `Track 74`) inflate swarm tracks and hijack `TOWER`/`BUILDING` tracks into `Skeletons` chimeras (`DEF-P3-CRIT-06, HIGH-03`). |
| **Flying Units** (`Balloon`, `Minions`, `FlyingMachine`, `BabyDragon`) | `minion` (`79x`), `flying-machine` (`42x`), `balloon` (`40x`) — e.g. `match_102038` (`Balloon 0.95`) | `balloon` -> `Balloon` and `minion` -> `Minions` work; **`flying-machine` collapses `100%` to `UNKNOWN`** despite `CanonicalCardID.FLYING_MACHINE` existing in `primitives.py`! | Air sprite center `(cx, cy)` has vertical parallax offset relative to shadow/ground tile, and Royal Chef turret hallucinates `flying-machine` in `38/106` frames (`DEF-P3-HIGH-01, MED-01`). |
| **Ground Units & Missed High-Threat Troops** (`HogRider`, `IceWizard`, `Executioner`, `MiniPekka`) | `ice-golem` (`270x`), `hog-rider` (`81x`), `valkyrie` (`71x`), `firecracker` (`95x`), `executioner` (`56x`), `mini-pekka` (`7x`) | `firecracker` (`95x`), `executioner` (`56x`), `ice-wizard-hero` (`61x`), `ram-rider` (`32x`), `witch-evolution` (`20x`) all collapse to `UNKNOWN`. In `005933/0130.99.jpg`, Enemy Lv15 `MiniPekka` has **`0/4` (`0%`) recall** across frames `122..125`! | `26.58%` (`839/3,157`) of emitted non-tower detections collapse to `UNKNOWN`; active `graveyard` (`17x`) and `rage` (`18x`) spells emit as `800 HP` `EntityKind.TROOP` (`DEF-P3-HIGH-01`). |

---

### 3.2 Spatial Geometry, River Crossings, Occlusions & Towers (`§6.2–6.3`)

| Scenario Category | Inspected Real Frame(s) | Side-by-Side Inspector Finding (`VERIFIED`) |
|---|---|---|
| **River & Bridge Crossings** | `match_005933/0126.74.jpg` (Render `05`) | Raw left pane shows Allied `HogRider` (`px=(85,472)`) north of the river on enemy turf (`y_true ≈ 17.8`); `18x32` tactical map plots `#13:HogRid(14.0)` **south of the river on the ally side** (`-3.8` tiles double-crop error, `DEF-P3-CRIT-01`). |
| **Partially Occluded Units & Banners** | `match_065614/0056.50.jpg`, `0123.65.jpg`; `match_005933` `frames 100..114` | `"INIMIGO"` crown banner triggers `tesla-evolution` (`0.48`) FP (`0056.50.jpg`); `"60 Segundos Restantes"` banner causes 2-frame track vanish (`LOST` dropped from `MatchState.entities`, `DEF-P3-MED-05`); Windows taskbar thumbnail over HUD (`0123.65.jpg`, Render `10`) turns `~6.5` true elixir into certain `ally_elixir=0.0, ScreenState=IN_MATCH` (`DEF-P3-CRIT-05, HIGH-06`). |
| **Units Near Towers** | `match_230243/0030.64.jpg`, `match_005933/0105.26.jpg` | In `0030.64.jpg` (Render `12`), an Allied `IceGolem` walking behind the undamaged Ally King enters the shifted `ROI:own_king` box, dropping `ALLY KING` HP from `4824` to **`482/4824 HP`** (`4,342 HP` error)! Near destroyed Ally Right Princess (`0105.26.jpg`), Graveyard skeletons hijack `LOST` tower/building tracks (`Track 03, 10, 30`). |
| **All 6 Standing Towers, Destroyed Towers & Royal Chef Skin** | `005933/0006.36.jpg` (Render `01`), `065614/0161.81.jpg` (Render `11`), `102038/0000.00.jpg` (Render `08`) | 1. **Standing Frame 0 (`0006.36.jpg`):** `ALLY L_PR` and `ALLY R_PR` read `305/3052 HP` (true `3668/3668` Lv13); `10` `EntityKind.TOWER` boxes leak into `entities` (`3` OOB down to `y=-4.1`), with all Ally towers inverted to `Team.ENEMY`.<br>2. **3-Crown Destroyed King (`0161.81.jpg`):** Exploded Ally King rubble reported at **`4824/4824 HP [IDLE]`** (`0%` destroyed-King recall, `DEF-P3-CRIT-03`).<br>3. **Royal Chef (`102038/0000.00.jpg`):** True `2703` max HP misread as `3052`/`2344`, plus `38/106` frames emit stationary `flying-machine` turret FP (`DEF-P3-CRIT-03, MED-01`). |

---

### 3.3 HUD Elements, End-Screens & Multi-Frame Tracking (`§6.4`)

1. **4 Hand Cards + Next + Charged vs Uncharged (`716` Frames):**
   - Duplicate non-`UNKNOWN` cards appear simultaneously in `MatchState.hand` on **`288 / 716` (`40.22%`)** of all recorded battle frames (e.g., `3x Musketeer` on `0006.36.jpg`, Render `01`; `2x Cannon` when `HogRider` is grayscale on `0031.51.jpg`, Render `02`).
   - Every recognized card is stamped `cost=3` (`12.1%` cost accuracy), `63.6%` of grayscale uncharged cards are marked `READY` (`is_available=True`), and `100%` (`9/9`) of empty blue slots are marked `Musketeer READY`.
2. **Elixir, Timer & Non-Battle Screens (`18` `live_logs/*.end.png`):**
   - Clean integer elixir pips match closely (`0.026` integer MAE), while partial charging pips quantize (`0.276` continuous MAE).
   - Timer reads `0` pixels (`rem=180.0s` on single frames; `7.25 s` MAE in match sequences, missing `x2` in `match_102038`).
   - Across all **`18 / 18` (`100.0%`)** `live_logs/*.end.png` captures (e.g., `KVAS_MONSTER VS RENAN <3` banner in Render `cat_endscreen_...`), `ScreenState` outputs `IN_MATCH` with hallucinated tower HPs (`ENEMY KING: 4164/4824`) and `3x Fireball DUP!` hand cards.
3. **Multi-Frame Tracking Trajectories (`match_20261123_005933` `frames[85..125]`, `41` Frames):**
   - Inspector summary (`traj_85_125/diagnostic_summary.json`): `49.76 ms` mean / `59.92 ms` P95 latency; **`41/41` frames** with leaked towers (`471` total leaked tower entities, `146` Ally->Enemy tower inversions), **`41/41` frames** with OOB entities (`263` total), and **`19/41` frames** with duplicate hand cards.
   - Render `traj_85_125/match_20261123_005933_0036_0127.78.diag.png` visually captures simultaneous `ALLY` (`#69 GHOST`) and `ENEMY` (`#76`) `HogRider` tracks on frame `121`, clipped `king-tower-bar` duplicate tracks (`#75` + `#71 GHOST` at `y=-8.1`), `TENTATIVE` skeleton zombie `#74`, and `Opp Belief` drained to `0.37` by repeat `Tombstone` deductions.

---

## 4. Runbook for Pending Interactive Live MuMu Clash Royale Validation (`§6 Etapa D`)

Once the user opens **MuMu Player 12** and launches **Clash Royale** (training camp or friendly/1v1 match, **passive observation only — zero automated taps**), execute:

```powershell
# 1. Confirm Android VM is running (is_android_started == true)
& "D:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe" info -v all

# 2. Run passive live VisionDiagnosticInspector (zero touch/input commands)
& ".\Referencias\RoyaleBot\.venv\Scripts\python.exe" -m aegiscr.vision.inspector `
  --live --device-id 127.0.0.1:16384 --max-frames 60 `
  --out-dir "$env:TEMP\aegiscr_live_diag"
```

Verify in `diagnostic_summary.json` that `frames_inspected == 60`, `capture_fps >= 20.0`, `latency_p95_ms <= 55.0`, `duplicate_frames_flagged == 0`, and inspect rendered `.diag.png` frames across lobby, match loading, live battle, and post-match screens.


---

## 5. Executed Live Interactive MuMu Clash Royale Validation (`2026-11-28`, `720×1280` @ `127.0.0.1:16384`)

### 5.1 Connection, ADB Isolation & Stream Telemetry (`VERIFIED` & `MEASURED`)
- **MuMu Instance (`MuMuManager.exe info -v all`):** Index `0` (`Android Device`, Android `12.0`, PID `22800`, `player_state="start_finished"`, `adb_host_ip="127.0.0.1"`, `adb_port=16384`).
- **Exclusive ADB Binary:** `D:\Program Files\Netease\MuMuPlayer\nx_device\12.0\shell\adb.exe` (`AEGIS_ADB_PATH`), avoiding BlueStacks `HD-Adb.exe` (`1.0.36`) and ignoring physical USB devices.
- **Foreground Surface:** `com.supercell.clashroyale/com.supercell.titan.GameApp`, `Physical size: 1080x1920`, **`Override size: 720x1280` @ `240 DPI`**, live Training Camp match (`36ono scope` playing Hog 2.6 Cycle vs `Trainer Cheddar II` playing Splashyard).
- **Zero Code/Weight Mutation & Zero Input Dispatch:** `0` source/weight files edited during `Etapa D`; `0` touch/tap/keyevent commands sent.
- **Two Back-to-Back Passive Live Runs (`1,861+` Live H.264 Stream Frames):**
  1. **CLI Probe (`python -m aegiscr.vision.inspector --live --device-id 127.0.0.1:16384 --max-frames 15`):** Inspected `15` frames across `129` live H.264 frames (`Time left: 1:23`, `empty_polls: 0`, `capture_fps: 42.99 FPS`, `latency_mean_ms: 75.61 ms`, `latency_p95_ms: 94.71 ms`).
  2. **Continuous Unthrottled Session (`ScrcpyStreamBridge` + `VisionDiagnosticInspector`):** Streamed continuously through **`t = 48.6 s` (`fid = 1732`, `30.28–39.81 FPS` capture, `12.17–12.57 FPS` DirectML inference, `79.64 ms` mean / `92.58 ms` P95 latency, `13` 3-pane `.diag.png` keyframes saved every `4.0 s`)** from `Time left: 0:34` (`x2` Elixir) down to `Time left: 0:03`, at which point an external Antigravity platform server restart terminated background tasks at `~50 s` (total live streaming across both runs: `~55 s` / `1,861+` frames, `0` ADB/FFmpeg stream errors).

### 5.2 Empirical Live Diagnosis by Subsystem (`720×1280` Live Frames)
1. **Troops & Side Classification:** Correctly localized and mapped `Musketeer (0.83–0.88, ALLY)`, `Cannon (0.84–0.92, ALLY | BUILDING)`, `IceGolemite (0.83–0.93, ALLY)`, `BabyDragon (0.66–0.92, ENEMY)`, `IceWizard (0.75–0.88, ENEMY)`, `Tombstone (0.88–0.92, ENEMY)`, `MiniPekka (0.63, ENEMY)`, and `Skeletons (0.37–0.74, ENEMY)`. **Failed on:** Allied `HogRider` at `(14.2, 21.5)` inverted to `ENEMY` (`fid=473`, `#185`), unmapped `barbarian-barrel` (`0.86 -> unknown`) and `poison` (`0.82 -> unknown`), explosion VFX hallucinated as `monk (0.59)` and `elixir-golem-mid (0.52)` (`fid=756`), Enemy Skeletons misclassified as `goblin` (`fid=1602`) and `rascal-girl` (`fid=1732`), and occluded Lv15 `MiniPekka` missed (`fid=1732`).
2. **`18×32` Arena Coordinates (`DEF-P3-CRIT-01`):** Double-cropped `BoardWarp` shifted every live entity downward by `-3.8` to `-5.5` tiles: Allied King at **`(9.0, -2.8) [OOB]`**, Allied `king-tower-bar` at **`(8.9, -6.9) [OOB]`**, Allied Left Princess at `y = 1.6` (true `~6.5`), and river-crossing units (`y_true = 16.0`) plotted inside ally territory at `y = 12.2 – 14.6`.
3. **Towers & Teams (`DEF-P3-CRIT-02`, `CRIT-03`):** `9–10` tower/bar boxes leaked into `MatchState.entities` per frame with **`100%` of Allied towers inverted to `Team.ENEMY`**. On `720×1280`, `FIXED_TOWER_ROIS` reported the living Allied Left Princess (`3668 -> 1172 HP`, Lv13) as **`0/3052 [DEST]`**, Enemy Princesses (`3348` / `2804 HP`) as **`153/3052`**, and the active damaged Allied King (`3379/5832 HP`) as **`4824/4824 [IDLE]`**.
4. **Hand Cards, Elixir & Timer (`DEF-P3-CRIT-04`, `CRIT-07`, `CRIT-11`):** Integer `ElixirReader` tracked live bars accurately (`1 -> 1.01`, `2 -> 2.02`, `3 -> 3.02`, `5 -> 5.00`, `7 -> 6.98/7.02`), while `Opp Belief` stayed pinned at `0.00–0.09`. `CardReader` misread Slot-0 `HogRider` (both grayscale and charged!) as `Cannon` (`2x Cannon DUP!`), `Skeletons` as `unknown`, grayscale `Musketeer` as `Giant`, grayscale `Fireball` as `Musketeer` (`2x Musketeer DUP!`), and stamped `cost=3` on all known cards. During live `x2` Elixir (`0:34 -> 0:03`), `FastHUD` stayed locked in `SINGLE_ELIXIR` (`rem=180.0s -> 131.7s`).
5. **Temporal Tracking (`DEF-P3-CRIT-06`):** Spawned **`733` track IDs in `48.6 s`** due to `y = -6.9` `predict()` clipping (`y >= 0`) self-rejection and cross-kind hijacking (`#13 Musketeer -> Log [TROOP]`, `#395 king-tower -> IceWizard [TROOP]`, `#178 Tombstone [BUILDING -> TROOP]`, `#574 Poison -> Musketeer`).

---

## 6. Gate 3 — Live re-validation after P0/P1 remediation (2026-11-28, branch `remediation/phase3-p0-p1`)

**Setup (measured):** MuMu VM 0 (`player_state=start_finished`, Android 12, `127.0.0.1:16384`, MuMu `adb.exe` only — the physical phone is not on that ADB), foreground `com.supercell.clashroyale/.../GameApp`, override `720x1280`. Passive capture only: `python -m aegiscr.vision.inspector --live --device-id 127.0.0.1:16384 --own-deck THE_LOG,HOG_RIDER,FIREBALL,ICE_SPIRIT,CANNON,SKELETONS,MUSKETEER,ICE_GOLEM --tower-level 13 --max-frames N --out-dir <scratch>`. No taps, swipes or key events were sent. Renders stayed in the scratch folder (not in Git).

| Run | Frames | Clock on screen | Capture FPS | Pipeline latency (DirectML) |
|---|---:|---|---:|---|
| 1 | 60 | 2:30 → 2:25 | 33.7 | 57.5 ms mean / 63.3 ms P95 |
| 2 | 200 | 1:14 → 0:54 (x2 from 1:00) | 33.8 | 55.3 ms mean / 62.3 ms P95 |

Inference loop rate was 5.4 FPS because the inspector renders and saves a PNG per frame; the pipeline latency above excludes rendering.

**Automatic invariants over 260 live frames:** 0 leaked tower entities, 0 ally towers as enemy, 0 off-grid entities, 0 duplicate hands, 260/260 `IN_MATCH`, clock never stepped backwards, phase vs clock 0 disagreements (first `DOUBLE_ELIXIR` exactly at 1:00).

**Checked by eye against the raw pane (11 frames):** clock 11/11 exact; integer elixir 11/11; tower HP — run 1 all 6 full (Lv13 3668/5832) correct, run 2 last frame 5/6 correct and the damaged **enemy king (5256/5832) read as full** → root cause: inherited enemy-king ROI above the bar → fixed in `be13e90` (now 5249); hand 38/40 slots in run 1 — both misses are cards sliding into a slot (Ice Spirit half-covered by the incoming Cannon, the incoming Log) read as Musketeer; availability (greyed Hog) correct; arena entities in run 1 frame 54: enemy Tombstone (9.5, 22.3), ally Cannon (9.5, 10.3), enemy Graveyard over the ally right princess, enemy Skeletons — positions and teams consistent with the screen.

**Verdict:** live capture + P0/P1 perception work on this live match within the limits above. Open live issues: card misreads during the slot slide-in animation (~2 frames per play), occluded units vanish until re-acquired (MED-05), entity HP still 800 (HIGH-02). No annotated live ground truth for boxes/teams/trajectories, so no live F1/IDF1.

---

## 7. Gate LIVE — re-validation after the full P0–P3 remediation (2026-11-28, second session)

Passive only (no input sent), MuMu VM 0 `127.0.0.1:16384`, 720x1280, Hog 2.6 deck, towers level 13, a new Training Camp match never used for tuning.

| Run | Frames | Result |
|---|---:|---|
| Menu probe | 5 | Main menu read `UNKNOWN` on every frame (no false `IN_MATCH`). |
| Match capture (renders saved) | 300 | Clock 2:30 → 2:00 with 0 backward steps; 299 `IN_MATCH` + 1 `UNKNOWN`; 0 tower leaks; 0 duplicate hands; 16 off-grid entities = one enemy Baby Dragon deployed behind its king (flying sprite above the board edge), all flagged `is_uncertain`. Capture 32.2 FPS; pipeline 46.0 ms mean / 54.3 ms P95 while saving a PNG per frame. |
| Long soak (no renders) | 3 000 | Inference 29.2 FPS; 37.1 ms mean / 47.1 ms P95; 0 tower leaks; 0 off-grid; 1 frame with a duplicate hand card → root-caused (held slot colliding with a confirmed slot) and fixed in `77958bf`; stream ran through the end of the match and the result screens without errors (2 delayed frames flagged). |

**Independent test split** (`datasets/aegiscr_val_v1`, role = test, match `live_20261128_gate3b`, 12 frames read by eye; numbers before any change made after seeing them):
hand 48/48 cards, availability 48/48, next card 10/10, 0 duplicates; clock 12/12 exact; phase 12/12; integer elixir 11/12 (a full bar read 9.98); tower HP MAE 1.73 pts with two misses (24 / 15 pts) where troops covered the ally right princess bar.
After the follow-up fixes (`cd2c899`: monotonic tower HP + full-bar elixir; no longer an independent number): those towers within 2.5 pts on the 300-frame sequence; 0 one-frame hand misreads over 300 frames (HandStabilizer and the 0.10 lift margin hold on the new match).

**Not covered live:** box-level unit detection / team accuracy and trajectory IDF1 (no box or track annotations), x3 / overtime, destroyed towers in this match.
