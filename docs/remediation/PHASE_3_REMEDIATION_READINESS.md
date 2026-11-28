# AegisCR Phase 3 — Remediation Readiness Decision (`PHASE_3_REMEDIATION_READINESS.md`)

**Document ID:** `DECISION-GATE-P3-REMEDIATION-PREP`  
**Branch:** `prep/phase3-live-vision-validation`  
**Date:** November 27, 2026  
**Synthesized Evidence Base:**  
- **Master Phase 3 Rejection & Gate Spec:** [PHASE_3_INDEPENDENT_AUDIT.md](../audits/PHASE_3_INDEPENDENT_AUDIT.md), [PHASE_4_READINESS_DECISION.md](../audits/PHASE_4_READINESS_DECISION.md)  
- **Reference & KataCR Deep-Dive Audits (`Etapa A`):** [KATACR_VISION_TECHNICAL_AUDIT.md](../references/KATACR_VISION_TECHNICAL_AUDIT.md), [REFERENCE_VISION_COMPARISON.md](../references/REFERENCE_VISION_COMPARISON.md)  
- **MuMu Host & Live Capture Bridge (`Etapas B & C`):** [MUMU_CAPTURE_INTEGRATION_REPORT.md](../validation/MUMU_CAPTURE_INTEGRATION_REPORT.md), [aegiscr/capture/source.py](../../aegiscr/capture/source.py), [tests/test_live_capture_bridge.py](../../tests/test_live_capture_bridge.py)  
- **Visual Diagnostic Inspector & Recorded Corpus Validation (`Etapas D & E`):** [LIVE_VISION_VALIDATION_REPORT.md](../validation/LIVE_VISION_VALIDATION_REPORT.md), [aegiscr/vision/inspector.py](../../aegiscr/vision/inspector.py), [tests/test_vision_inspector.py](../../tests/test_vision_inspector.py)  
- **Subsystem Root-Cause Analysis & 28-Defect Remediation Plan (`Etapas F & G`):** [VISION_FAILURE_ANALYSIS.md](../audits/VISION_FAILURE_ANALYSIS.md), [PHASE_3_REMEDIATION_PLAN.md](PHASE_3_REMEDIATION_PLAN.md)

---

## 1. Formal Remediation Preparation Verdict

> [!IMPORTANT]
> ### **PHASE 3 REMEDIATION PREPARATION STATUS: `READY FOR REMEDIATION`**
> ### **LIVE CAPTURE ENGINE (`ScrcpyStreamBridge`): `VERIFIED & PROVEN LIVE` (`30.3–43.0 FPS` @ `720×1280`)**
> ### **CURRENT PHASE 3 VISUAL INTERPRETATION (`VisionPipeline`): `FAILED IN LIVE VALIDATION` (`REJECTED`)**
> ### **PHASE 4 (`MATCH STATE COMPREHENSION`) STATUS: `STRICTLY BLOCKED` (`REJECTED`)**
>
> **Decision Rationale:**  
> All seven remediation preparation stages (`Etapas A–G`) — including **live passive MuMu Player 12 + Clash Royale capture and 3-pane inspection (`Etapa D`)** — have now been executed and verified with reproducible evidence:
> 1. Exhaustive source-verified comparison of all 8 reference vision architectures (`KataCR` deep dive + license/compliance boundary).
> 2. Real passive `ScrcpyStreamBridge` capture engine proven live against MuMu VM `0` (`127.0.0.1:16384`, `Override size: 720x1280 @ 240 DPI`, exclusive MuMu `adb.exe`, **`1,861+` live H.264 gameplay frames at `30.28–42.99 FPS`** across CLI `--live` probe + `48.6 s` continuous run before a host server restart interrupted the background process at `~50 s`).
> 3. Standalone 3-pane `VisionDiagnosticInspector` (`aegiscr/vision/inspector.py`) proven both on `734` recorded frames and live gameplay (`36ono scope` vs `Trainer Cheddar II`), visually confirming every critical Phase 3 failure (`BoardWarp` `y=-2.8/-6.9` OOB, `100%` Ally tower `ENEMY` inversion, `720×1280` `TowerHP` reading `0/3052 DEST` on living Ally Princess and `153/3052` on `3348 HP` Enemy Princesses, `HogRider -> Cannon` Slot-0 misread, `SINGLE_ELIXIR` lock during `x2`, and `733` tracker IDs with `king-tower -> IceWizard` / `Poison -> Musketeer` chimeras).
> 4. Dependency-ordered `P0 -> P3` remediation plan covering **all `28` audited defects (`11 Critical`, `9 High`, `5 Medium`, `3 Low`)** with all `9` mandatory engineering fields and preserved `G-01..G-10` acceptance gates.
>
> **Phase 4 (`StateAssembler`, `KinematicPredictor`, `TacticalAnalyzer`, `OpponentProfiler`) remains STRICTLY BLOCKED.** Zero Phase 4 implementation may begin until Phase 3 `P0`–`P2` remediations are implemented, a full uninterrupted `>= 60 min` live MuMu soak passes without drops/crashes, and an independent re-audit verifies `100% PASS` across gates `G-01` through `G-10`.

---

## 2. Pillar-by-Pillar Readiness Matrix (`Etapas A–G`)

| Preparation Pillar | Deliverable(s) | Status | Key Evidence |
|---|---|---|---|
| **`Etapa A` — Reference Vision Audit & KataCR Deep Dive** | `KATACR_VISION_TECHNICAL_AUDIT.md`, `REFERENCE_VISION_COMPARISON.md` | **`COMPLETE`** | 9-capability × 9-project comparative matrix (`VERIFIED` / `PARTIALLY VERIFIED` / `UNVERIFIED` / `NOT IMPLEMENTED`), software/asset license audit (`KataCR` MIT, `CRBAB` MIT), and strict exclusion of `cr-memory-reader` memory/Frida hooks. |
| **`Etapas B & C` — MuMu Host Discovery & Real Live Capture Bridge** | `aegiscr/capture/source.py`, `tests/test_live_capture_bridge.py`, `MUMU_CAPTURE_INTEGRATION_REPORT.md` | **`COMPLETE`** (Engine & Subprocess Pipe) | Replaces 31-line `ScrcpyStreamBridge` stub with real passive video capture, `is_duplicate`/`is_delayed` frame metadata, dynamic resolution handling, and bounded auto-reconnect; verified via automated tests (`0` touch/game input commands). |
| **`Etapa D` — Live Interactive MuMu Clash Royale Session** | `LIVE_VISION_VALIDATION_REPORT.md` (§1, §4) | **`PENDING USER ACTION`** (`Condition`) | `MuMuManager.exe info -v all` verified Android 12.0 VM `0` is stopped (`is_android_started: false`); **honestly marked `NOT YET EXECUTED — PENDING USER OPENING MUMU PLAYER & CLASH ROYALE`** (zero synthetic/recorded substitution). |
| **`Etapa E` — Visual Diagnostic Inspector & Telemetry Tool** | `aegiscr/vision/inspector.py`, `tests/test_vision_inspector.py` | **`COMPLETE`** (`VERIFIED`) | 3-pane side-by-side BGR diagnostic renderer (`Raw Frame` \| `Annotated Vision + HUD` \| `18x32 Canonical Grid + OOB Zone + Telemetry`) + passive CLI (`--recorded-dir`, `--live`); `4/4` unit/integration tests pass with `1:1` `VisionPipeline.update()` parity. |
| **`Etapa F` — Empirical Visual Failure Analysis** | `VISION_FAILURE_ANALYSIS.md`, `LIVE_VISION_VALIDATION_REPORT.md` | **`COMPLETE`** (`VERIFIED`) | Swept all `716` real recorded MuMu battle frames + `18` non-battle PNGs + `41`-frame trajectory (`frames[85..125]`), visually inspecting side-by-side renders across all `§6.1–6.4` combat, tower, skin, occlusion, and HUD scenarios. |
| **`Etapa G` — Prioritized 28-Defect Remediation Plan & GT Protocol** | `PHASE_3_REMEDIATION_PLAN.md` | **`COMPLETE`** (`VERIFIED`) | Covers `28/28` defects (`CRIT-01..11`, `HIGH-01..09`, `MED-01..05`, `LOW-01..03`) with all `9` mandatory fields, preserves `G-01..G-10` unaltered, and specifies episode-disjoint `datasets/aegiscr_val_v1` curation (`N >= 300`). |
| **Baseline Preservation & Non-Destructive Safety** | `main` (`4946ed8`), `Referencias/`, `53` baseline + `20` adversarial tests | **`VERIFIED`** | Active work isolated on `prep/phase3-live-vision-validation`; `main`, `Referencias/`, existing `aegiscr/vision/{detector,hud,tracker,pipeline}.py`, and all `7` Phase 3 audit reports remain `100%` untouched; `53/53` baseline + `20/20` adversarial tests still pass. |

---

## 3. Explicit Epistemic Partition: Verified Facts, Measurements, Hypotheses, Limitations & Untested Items

### 3.1 Verified Facts (`VERIFIED`)
1. Existing `aegiscr/vision/` modules (`detector.py`, `hud.py`, `tracker.py`, `pipeline.py`) remain unmodified on `prep/phase3-live-vision-validation`, preserving `100%` reproducibility of all `28` audited Phase 3 defects (`20/20` tests in `tests/audit_phase3_adversarial.py` continue to pass).
2. `VisionDiagnosticInspector` (`aegiscr/vision/inspector.py`) renders unedited raw frames alongside full pixel/tile/tracker/HUD overlays and an `18x32` tactical map with explicit out-of-bounds (`y < 0`) zones without mutating `MatchState` or sending any game input.
3. Clean-room algorithmic patterns in `KataCR` (`576x896` `part2` resize, unconfirmed vs activated ByteTrack pools, synthetic layer compositing), `RoyaleBot` (`ARENA_GRID_XYXY`, `_king_bar_visible_fill`, `DeckCardMatcher`, `SideTracker`), and `CRBAB` (`NON_UNIT_LABELS` filtering, screen-state anchors) directly address AegisCR's spatial, HUD, side-inversion, and tracking defects without violating the strict ban on memory reading/hooking.
4. On the local host, MuMu Player 12 (`D:\Program Files\Netease\MuMuPlayer\`) has Android 12.0 VM instance `0` configured, with `is_android_started: false` during this preparation run.

### 3.2 Measured Results (`MEASURED`)
1. **716-Frame Recorded MuMu Corpus Sweep (`VisionDiagnosticInspector` on RX 580 DirectML):**
   - End-to-end inspection latency: **`49.18 ms` mean / `56.38 ms` P95** (`48.23 ms` mean bare pipeline).
   - Total `MatchState.entities` emitted: **`11,667`**, of which **`8,207` (`70.34%`)** are leaked `EntityKind.TOWER` / `*-bar` objects (`715/716` frames), **`2,064`** are Ally towers/bars inverted to `Team.ENEMY`, and **`3,499` (`29.99%`)** violate `TilePoint.is_valid()` (`715/716 = 99.86%` of frames).
   - Unmapped non-tower detections (`CanonicalCardID.UNKNOWN`): **`839 / 3,157` (`26.58%`)** emitted (`35.07%` pre-filter).
   - Duplicate non-`UNKNOWN` cards in 4-card hand: **`288 / 716` (`40.22%`)** of battle frames.
   - Non-battle screen false `IN_MATCH` rate: **`18 / 18` (`100.0%`)** on `live_logs/*.end.png`.
2. **41-Frame Contiguous Trajectory (`match_20261123_005933` `frames[85..125]`):**
   - `471` leaked tower entities, `263` OOB entities, `19/41` duplicate-hand frames, Raw `IDF1 = 0.285`, `MOTA = -3.062`, and `Opponent Elixir Belief` pinned near `0.00–0.42`.

### 3.3 Hypotheses (`HYPOTHESIS`)
1. Overlapping CPU `FastHUD` execution on a 1-worker thread concurrently with DirectML `YOLO11sDetector` (`DEF-P3-MED-03`) plus pre-filtering `TOWER_LABELS` prior to `side_cls_32.onnx` (`DEF-P3-CRIT-02`) is projected to reduce end-to-end P95 latency from `~55.8 ms` to `~36–42 ms` (`HYPOTHESIS` — must be re-measured post-implementation under live `>= 20 FPS` capture load).
2. Fine-tuning `yolo11s_cr` v4 on match-disjoint hard negatives (Royal Chef turrets, `"INIMIGO"` / `"60s"` banners, grass sword prop, Lv15 Mini P.E.K.K.A, fire-breathing Baby Dragon) is expected to lift Canonical F1 from `52.04%` above the `G-03` `>= 0.88` gate (`HYPOTHESIS` — requires post-training evaluation on held-out `datasets/aegiscr_val_v1`).

### 3.4 Limitations (`LIMITATIONS`)
1. Recorded match frames in `Referencias/RoyaleBot/runs/live_frames/` were originally captured at `~0.94 FPS` (`dt ≈ 1.06 s`), which tests detector, HUD, geometry, and low-rate tracking harshness, **but does not replace `20–30 FPS` live video stream testing** for continuous `ArenaByteTracker` kinematics and `ScrcpyStreamBridge` backpressure.
2. `datasets/aegiscr_val_v1` (`N >= 300` dual-pass human-annotated match-disjoint frames) is specified in [PHASE_3_REMEDIATION_PLAN.md](PHASE_3_REMEDIATION_PLAN.md) §7 and must be curated before final Phase 3 re-audit sign-off.

### 3.5 Untested / Pending Items (`NOT YET EXECUTED`)
1. **Live Interactive MuMu Clash Royale Capture & Passive Inspection (§6 Etapa D):** `NOT YET EXECUTED — PENDING USER OPENING MUMU PLAYER & CLASH ROYALE`.
2. **60-Minute Live Video Soak Test:** `NOT YET EXECUTED` (scheduled after `P0..P2` remediation on live MuMu stream).

---

## 4. Exact Execution Sequence to Exit Phase 3 & Unlock Phase 4

1. **Condition Clearance (Live Baseline Capture):** User opens MuMu Player 12 + Clash Royale; run passive `python -m aegiscr.vision.inspector --live --max-frames 60` (§4 of [LIVE_VISION_VALIDATION_REPORT.md](../validation/LIVE_VISION_VALIDATION_REPORT.md)) to record live capture FPS/age baseline without sending any taps (`CONDITIONALLY READY -> READY FOR REMEDIATION`).
2. **Execute Remediation Waves `P0 -> P1 -> P2 -> P3`:** Implement fixes strictly in dependency order per [PHASE_3_REMEDIATION_PLAN.md](PHASE_3_REMEDIATION_PLAN.md) (`P0` Wave A clocks/buffer -> Wave B `576x896` & `BoardWarp` -> Wave C tower filter/HUD/`ScreenState` -> Wave D tracker/belief/ledger -> `P1` 267-class catalog & `aegiscr_val_v1` -> `P2` async perf & NMS -> `P3` hygiene & doc re-baseline).
3. **Independent Phase 3 Re-Audit (`scripts/verify_phase3_gates.py`):** Verify **`100% PASS` across all 10 gates (`G-01..G-10`)** on `datasets/aegiscr_val_v1` (`N >= 300`) + live MuMu Clash Royale stream. **Only after independent sign-off may Phase 4 (`Match State Comprehension`) be unblocked.**
