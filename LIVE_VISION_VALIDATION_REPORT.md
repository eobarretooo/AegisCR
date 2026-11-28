# AegisCR Phase 3 — Live & Recorded Vision Validation Report (`LIVE_VISION_VALIDATION_REPORT.md`)

**Document ID:** `VAL-P3-VISION-INSPECTOR-001`  
**Branch:** `prep/phase3-live-vision-validation`  
**Date:** November 27, 2026  
**Scope:** Documentation of the passive `VisionDiagnosticInspector` tool ([aegiscr/vision/inspector.py](aegiscr/vision/inspector.py), [tests/test_vision_inspector.py](tests/test_vision_inspector.py)), quantitative and side-by-side visual validation across `716` real recorded MuMu Clash Royale battle frames and `18` non-battle screens, and transparent operational status of interactive live MuMu Clash Royale session testing (§6 Etapa D).

---

## 1. Executive Validation Summary & Honest Regime Separation

> [!WARNING]
> **LIVE INTERACTIVE MUMU CLASH ROYALE CAPTURE (§6 ETAPA D): `NOT YET EXECUTED — PENDING USER OPENING MUMU PLAYER & CLASH ROYALE`**  
> Read-only host inspection via `MuMuManager.exe info -v all` verified that while the MuMu Player 12 launcher (`MuMuNxMain.exe`) is resident on the host, **Android VM instance `0` (`Android Device`, Android 12.0) is currently stopped (`"is_android_started": false, "is_process_started": false`)**. Per strict scientific and mission integrity rules, **zero synthetic images or recorded disk frames are substituted for live emulator validation**. All empirical findings below are explicitly partitioned by data regime.

| Validation Regime | Execution Status | Sample Size | Key Outcome |
|---|---|---:|---|
| **1. `VisionDiagnosticInspector` Tool & Unit/Integration Tests** (`Etapa E`) | **`EXECUTED & VERIFIED`** | `4/4` tests (`1.87 s`) | Side-by-side 3-pane diagnostic renderer, telemetry engine, and passive CLI verified with `100%` raw-pixel preservation and `1:1` `VisionPipeline.update()` parity. |
| **2. Real Recorded MuMu Clash Royale Captures** (`Referencias/RoyaleBot/runs/live_frames/match_*` + `live_logs/*.end.png`) | **`EXECUTED & VERIFIED`** | `716` battle frames (`7` matches) + `18` non-battle PNGs | `49.18 ms` mean / `56.38 ms` P95 DirectML latency; surfaced `8,207` leaked tower entities (`70.34%`), `3,499` OOB entities (`99.86%` of frames), `288/716` (`40.22%`) duplicate hands, and `18/18` (`100%`) non-battle `IN_MATCH` FPs. |
| **3. Manual Human Ground-Truth Subsets** | **`EXECUTED & VERIFIED`** | `N=25` Det, `N=42` HUD, `41`-frame MOT (`85..125`) | Canonical Card F1 `52.04%`, Native Tower HP MAE `1,071.88 HP` (`30.62%`), Hog 2.6 Hand ID `53.0%` (`12.1%` cost), Raw `IDF1 = 0.285`, `MOTA = -3.062`. |
| **4. Model Pseudo-Labels** (`runs/mumu_dataset/`) | **`EXCLUDED (CIRCULAR)`** | `2,000` `.jpg` + `.txt` | Proven to be unverified `yolo11s_cr.onnx` self-dumps; barred from ground-truth scoring (`DEF-P3-HIGH-08`). |
| **5. Live Interactive MuMu Clash Royale Session** (`§6 Etapa D`) | **`NOT YET EXECUTED`** | `0` live VM frames (`VM stopped`) | **`PENDING USER OPENING MUMU PLAYER & CLASH ROYALE`** — passive `--live` runner ready and verified against offline stream guard. |

---

## 2. `VisionDiagnosticInspector` Architecture & Verification (`Etapa E`)

Implemented in [aegiscr/vision/inspector.py](aegiscr/vision/inspector.py) with automated verification in [tests/test_vision_inspector.py](tests/test_vision_inspector.py):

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
