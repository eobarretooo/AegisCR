# AegisCR Phase 4 Readiness Engineering Decision (`PHASE_4_READINESS_DECISION.md`)

**Document ID:** `DECISION-GATE-P3-TO-P4`  
**Author:** `detector-auditor` (Independent Phase 3 Audit Synthesis)  
**Date:** 2026-11-27  
**Synthesized Evidence Base:**  
- **Audit A, F, G (Reproducibility, Performance, Live Capture):** [VISION_PERFORMANCE_REVALIDATION.md](VISION_PERFORMANCE_REVALIDATION.md)  
- **Audit B (Detector Reliability & Coordinate Geometry):** [VISION_ACCURACY_AUDIT.md](VISION_ACCURACY_AUDIT.md)  
- **Audit C (Fast HUD Reliability & Multi-Resolution Accuracy):** [HUD_ACCURACY_AUDIT.md](HUD_ACCURACY_AUDIT.md)  
- **Audit D (Multi-Object Tracking Reliability):** [TRACKING_RELIABILITY_AUDIT.md](TRACKING_RELIABILITY_AUDIT.md)  
- **Audit E (`MatchState` End-to-End Consistency):** [MATCHSTATE_CONSISTENCY_AUDIT.md](MATCHSTATE_CONSISTENCY_AUDIT.md)  
- **Adversarial Automated Proof Suite:** [audit_phase3_adversarial.py](../../tests/audit_phase3_adversarial.py) (`20/20` reproducible proofs passing)

---

## 1. Formal Gate Decision

> [!CAUTION]
> ### **FORMAL READINESS STATUS: `REJECTED`**
> **Critical defects prevent Phase 4 (*Match State Comprehension*) from beginning.**  
> Phase 3 ([PHASE_3_REPORT.md](../phases/PHASE_3_REPORT.md) and [IMPLEMENTATION_ROADMAP.md](../architecture/IMPLEMENTATION_ROADMAP.md#L129-L139)) must be **rolled back from `COMPLETED & APPROVED` to `REMEDIATION REQUIRED`**. No Phase 4 implementation (`StateAssembler`, `TacticalAnalyzer`, `KinematicPredictor`, `OpponentProfiler`) may proceed until all **P0 (Blocker)** and **P1 (High)** remediations in §3 are implemented and independently re-verified against the quantitative Go/No-Go gates in §4.

### 1.1 Why `APPROVED` and `CONDITIONALLY APPROVED` Are Scientifically Untenable

While raw ONNX Runtime execution on the host RX 580 DirectML + Ryzen 5 5500X3D meets latency and VRAM envelopes (**`48.23 ms` mean / `55.76 ms` P95** across 169 frames, **`46.04 ms` mean** across 716 frames, **`197.00 MiB` (`206.57 MB`)** Dedicated VRAM with `0` bytes leaked, `VERIFIED`), **runtime speed on corrupted state is not readiness**. Across Audits A–G, independent verification cataloged **28 consolidated master defects (`11 Critical`, `9 High`, `5 Medium`, `3 Low`**, encompassing 39 atomic sub-findings; cross-referenced 1-to-1 with [PHASE_3_INDEPENDENT_AUDIT.md](PHASE_3_INDEPENDENT_AUDIT.md)) proving that the `MatchState` snapshots emitted by [VisionPipeline.update()](../../aegiscr/vision/pipeline.py#L53-L110) violate spatial, temporal, resource, and identity invariants on **100% of real recorded match frames**.

Building Phase 4 modules atop current Phase 3 outputs would either force Phase 4 engineers to write compensatory hacks around broken perception coordinates/identities or silently poison every downstream RL/tactical computation:

| Planned Phase 4 Component ([IMPLEMENTATION_ROADMAP.md](../architecture/IMPLEMENTATION_ROADMAP.md#L180-L198)) | Required Input Invariant from Phase 3 `MatchState` | Measured Phase 3 Reality (`VERIFIED` / `FAILED`) | Resulting Failure Mode in Phase 4 |
|---|---|---|---|
| **`StateAssembler`** (`aegiscr/state/assembler.py`) | Bijective, valid `[0..18]×[0..32]` entity & HUD parity between live vision and `RoyaleSim`/`crforge`; valid `ScreenState` gating. | `MatchState.entities` contains **`58.8%` (`471/801`)** bogus `EntityKind.TOWER` / `tower-bar` objects (`hp=800/800`), negative `y` down to **`-8.27`** (`-9.31` at `(9.0, 2.0)`), `(kind=TOWER, card_id=Skeletons)` chimeras, duplicate hand cards on **`42.0%` (`71/169`)** of frames, hardcoded `elixir_cost=3` (**`12.1%` cost accuracy**), and `ScreenState.IN_MATCH` on **`100%` (`0/13` GT, `0/18` `live_logs`, `0/6` synth)** of non-battle/black screens. | Sim-to-live `MatchState` parity (`Go/No-Go` criterion in Roadmap §3.4) is **impossible**; menu, loading, and post-match screens continuously trigger live battle assembly. |
| **`TacticalAnalyzer`** (`aegiscr/state/tactical_analyzer.py`) | Accurate lane positions (`y < 16` vs `y >= 16`), true unit team/card/HP, accurate tower HP/destruction, and valid elixir balance. | 1. **Double-cropped `BoardWarp`** ([pipeline.py](../../aegiscr/vision/pipeline.py#L68) + [detector.py](../../aegiscr/vision/detector.py#L370)) shifts units downward by **`-3.94` tiles at the river (`y=16.0 -> 12.06`)** and **`-6.10` to `-7.00` tiles** at Ally towers (`-4.18` to `-11.31` tiles vs `tile_to_screen`).<br>2. **`98.7%` (`698/707`)** of Ally `king-tower` and **`93.5%` (`839/897`)** of Ally `queen-tower` boxes are emitted as **`Team.ENEMY`** at `y = -4.06` / `+0.36`.<br>3. Effective `CanonicalCardID` F1 is **`52.04%`** (`Recall = 47.30%`), and every entity is hardcoded to **`hp=800/800, level=11`**.<br>4. `TowerHPReader` has **`1,071.88 HP` MAE (`30.62%`)** on native `576×1280` (reporting full `3,052 HP` Ally Princess towers at `305 HP` on frame 0!), **`2,205.47 HP` MAE (`75%` false `DESTROYED`)** on `1080×1920`, and **`0/4` (`0.0%`)** destroyed-King recall. | 1. Enemies standing peacefully at `y_true = 16..19.9` appear on the ally half (`y < 16`), triggering false emergency defenses.<br>2. Own Crown Towers register as permanent `800 HP` `ENEMY` threats on the ally backline.<br>3. Tower-trade, spell-finish, and threat-value calculations operate on `30%–61%` corrupted tower HP and uniform `800 HP` Skeletons/Golems. |
| **`KinematicPredictor`** (`aegiscr/state/kinematic_predictor.py`) | Physically bounded, FPS-invariant velocity vectors `(vx, vy)` and persistent track IDs over `1.0–1.3 s` (`20–26` ticks). | 1. `TrackedEntity.to_entity_state()` ([tracker.py](../../aegiscr/vision/tracker.py#L89-L106)) **drops `velocity` completely** (`EntityState` has no velocity attribute).<br>2. `AtomicTripleBuffer.get_latest_frame()` re-reads duplicate frames (`up to 68.5%` duplicates, `dt = 0 -> dt_s = 0.005 s` clamp), spiking tracker velocity to **`420–1,428 tiles/s` EMA (`700–2,380` raw; `200.71 tiles/s` on real `Track 39` at 30 FPS)** vs Clash Royale's `~2.67 tiles/s` max troop speed.<br>3. Raw tracking `IDF1 = 0.285`, `MOTA = -3.062`, with `TENTATIVE` misses lingering active for **10 consecutive frames**. | Forward extrapolation (`x + vx * 1.1s`) teleports predicted units straight to arena walls `[0, 18]×[0, 32]`, and frozen 1st-miss / 10-frame `TENTATIVE` zombies create phantom stationary blockers. |
| **`OpponentProfiler` & `BeliefTracker`** (`aegiscr/adaptation/`, `aegiscr/state/belief_tracker.py`) | One-time enemy spawn registration, clean `ALLY`/`ENEMY` separation, accurate `MatchPhase` (`1x/2x/3x`), and broad meta card ID coverage. | 1. `BeliefTracker.register_opponent_entities` ([belief_tracker.py](../../aegiscr/state/belief_tracker.py#L118-L142)) ignores `entity_id`, **re-charging living enemy troops/buildings every `1.2 s`** (`36` deductions across `41` frames, pinning `opponent_elixir_mode` at **`0.00–0.42`** and filling `opponent_cycle_queue` with `('Tombstone',) * 3`).<br>2. 1-frame `side_cls_32` flips (`8.18%` unit flip rate; e.g., Allied `HogRider` at frame `121`) inject **allied cards into `known_opponent_deck`**.<br>3. **`35.07%` (`1,106/3,154`)** of non-tower detections (`GOLEM`, `WITCH`, `GRAVEYARD`, `MEGA_KNIGHT`, `FIRECRACKER`, `EXECUTIONER`, `GOBLIN_BARREL`, `-hero` cards) emit `UNKNOWN`.<br>4. Non-visual timer (`7.25 s` MAE, `23.12 s` MaxErr) missed **`100%` of `DOUBLE_ELIXIR`** in `match_102038` and enters `TRIPLE_ELIXIR` 60s early in Overtime. | Roadmap §3.4's exit gate (`Opponent Elixir MAE <= 0.8` clean / `<= 1.3` degraded; `< 3%` double-count rate) fails catastrophically (`MAE > 4–6` elixir; `> 300%` repeat-count rate on buildings/tanks). |
| **`PendingActionLedger` & Live Execution Loop** (`aegiscr/state/pending_ledger.py`, `aegiscr/capture/source.py`) | Live emulator frame capture, accurate hand availability/cost, `< 3.0`-tile target-to-detection alignment, and timeout expiry. | 1. `ScrcpyStreamBridge` ([source.py](../../aegiscr/capture/source.py#L77-L107)) is a **31-line no-op stub** (`published_frames = 0`).<br>2. `CardReader` recognizes **`0/17` `HogRider`**, **`0/7` `IceGolemite`**, **`0/6` `Skeletons`**, marks **`63.6%` (`28/44`)** of unplayable grayscale cards and **`100%` (`9/9`)** of empty slots `is_available=True`.<br>3. `VisionPipeline.update()` **never calls `expire_stale_actions()`** or subtracts `reserved_elixir`.<br>4. Allied plays have **`4.18–11.31` tiles** `BoardWarp` mismatch (`> 3.0` radius) while `ActionCommand(card_id=UNKNOWN)` wildcards confirm on stationary tower bars! | Zero live frames can be captured via `ScrcpyStreamBridge`; in replay/live tests, unconfirmed actions leak `SENT` status forever while failed taps falsely confirm on pre-existing units/tower bars. |

---

## 2. Consolidated Severity Summary Across All Audited Subsystems

Synchronized 1-to-1 with the Unified Master Defect Ledger in [PHASE_3_INDEPENDENT_AUDIT.md](PHASE_3_INDEPENDENT_AUDIT.md#L152-L207), Phase 3 exhibits **28 consolidated master defects (`11 Critical`, `9 High`, `5 Medium`, `3 Low`; encompassing 39 atomic sub-findings across the 5 domain audits)**:

### 2.1 Master Severity Tally by Primary Subsystem

| Primary Subsystem / Audit Domain | Critical (`DEF-P3-CRIT`) | High (`DEF-P3-HIGH`) | Medium (`DEF-P3-MED`) | Low (`DEF-P3-LOW`) | Total Master Defects | Domain Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Detector & Geometry** (`detector.py`, `geometry.py`, `primitives.py` — Audit B) | `2` (`CRIT-01, 02`) | `2` (`HIGH-01, 02`) | `2` (`MED-01, 02`) | `1` (`LOW-02`) | **`7`** | **`FAILED`** |
| **Fast HUD** (`hud.py` — Audit C) | `3` (`CRIT-03, 04, 05`) | `1` (`HIGH-06`) | `0` | `0` | **`4`** | **`FAILED`** |
| **Multi-Object Tracker** (`tracker.py` — Audit D) | `1` (`CRIT-06`) | `3` (`HIGH-03, 04, 05`) | `1` (`MED-05`) | `0` | **`5`** | **`FAILED`** |
| **State & Pipeline Consistency** (`pipeline.py`, `belief_tracker.py`, `pending_ledger.py`, `match_state.py` — Audit E) | `3` (`CRIT-07, 08, 11`) | `0` | `0` | `1` (`LOW-03`) | **`4`** | **`FAILED`** |
| **Capture, Buffer & Performance** (`source.py`, `triple_buffer.py` — Audits F & G) | `2` (`CRIT-09, 10`) | `0` | `2` (`MED-03, 04`) | `0` | **`4`** | **`FAILED`** |
| **Packaging, Reproducibility, Tests & Docs** (`pyproject.toml`, `tests/`, `*.md` — Audit A & Cross-Domain) | `0` | `3` (`HIGH-07, 08, 09`) | `0` | `1` (`LOW-01`) | **`4`** | **`PARTIALLY VERIFIED` / `FAILED`** |
| **TOTAL MASTER DEFECT LEDGER** | **`11`** | **`9`** | **`5`** | **`3`** | **`28`** | **`REJECTED`** |

### 2.2 Complete Cross-Referenced Defect Summary (`DEF-P3-*`)

#### Critical Defects (`11` — Immediate Phase 4 Gate Blockers)
1. **`DEF-P3-CRIT-01` (`pipeline.py:67-68`, `detector.py:370`, `geometry.py:40-74`):** Double-cropped `BoardWarp.screen_to_tile` shifts detected coordinates by `-3.94` to `-7.58` tiles vs calibrated MuMu grid (`-4.18` to `-12.09` tiles vs `tile_to_screen`) across `576×1280`, `720×1280`, and `1080×1920` (`test_e02`).
2. **`DEF-P3-CRIT-02` (`detector.py:130-138, 300-329, 360-390`):** All 7 `TOWER_LABELS` (including HUD `tower-bar` / `king-tower-bar`) are emitted into `MatchState.entities` (`hp=800/800, card_id=UNKNOWN`) and fed to `side_cls_32.onnx` (trained excluding towers/bars), inverting **`98.7%` (`698/707`)** of Ally `king-tower`, **`93.5%` (`839/897`)** of Ally `queen-tower`, and **`58.7%` (`519/884`)** of Ally `tower-bar` detections to `Team.ENEMY` (`58.8%` of all active entity outputs; `test_d10`, `test_e03`).
3. **`DEF-P3-CRIT-03` (`hud.py:49-60, 183-238, 373-380`):** Unresized `arena_crop` (`553×922` on `576×1280`, `691×1024` on `720×1280`, `1037×1536` on `1080×1920`, `519×768` OOB on `540×960`) passed into hardcoded `576×896` pixel `FIXED_TOWER_ROIS` (`1,071.88 HP / 30.62%` MAE native; `1,411.43 HP` at `720p`; `2,205.47 HP / 61.01%` MAE with `75%` standing Princesses marked `DESTROYED` at `1080p`), **`0/4` (`0.0%`)** recall on destroyed King Towers (`color_frac < 0.04 -> 4824/4824 HP`), and hardcoded Level 11 max HP (`3052`/`4824`) failing on Level 13 / Royal Chef / Dagger Duchess (`test_e02`).
4. **`DEF-P3-CRIT-04` (`hud.py:248-352`):** `CardReader` hardcodes `c:\Users\Renan\IA-Clash\Referencias\...` (`0` templates + `is_valid=True` if absent), maps only `12` cards (`53.0%` Hog 2.6 accuracy with `HogRider=0/17`, `IceGolemite=0/7`, `Skeletons=0/6`, `EMPTY=0/9` all `Musketeer`; `12.5%` on Sparky Bait), emits duplicate cards in `hand` on **`71/169` (`42.0%`)** of frames (`41.4%` on GT sample), hardcodes `elixir_cost=3` (**`12.1%` cost accuracy**), and marks `63.6%` grayscale & `100%` empty slots `is_available=True` (`test_e07`).
5. **`DEF-P3-CRIT-05` (`hud.py:385-393`, `pipeline.py:96-110`, `schemas.py:142-156`):** Non-functional `ScreenState` gate (`UNKNOWN`, `MAIN_MENU`, `LOADING` are dead enums; **`0.0%` [`0/13` GT, `0/18` `live_logs`, `0/6` synth]** accuracy on non-battle/black screens, `99.1%` [`103/104`] overall false `IN_MATCH`) and complete discard of HUD `is_valid`/`confidence` flags (`0.0` elixir on dark popup occlusion `0123.65.jpg` when true is `~6.5`; `test_e08`).
6. **`DEF-P3-CRIT-06` (`tracker.py:45-87, 109-130, 237, 257`):** `ArenaByteTracker` promotes `conf > 0.50` in 1 frame, emits `TENTATIVE` (`0.40..0.50`) immediately while **never transitioning missed `TENTATIVE` tracks to `LOST`** (`10`-frame zombie ghosts; `test_d01`, `test_d02`), clips `predict()` `y` to `[0, 32]` spawning **26 duplicate tracks in 26 frames** on `y=-8.12` (`test_d05`), and overwrites `card_id` on 1 frame with immutable `kind` creating `EntityState(kind=TOWER, card_id=Skeletons)` chimeras (`IDF1 = 0.285`, `MOTA = -3.062`; `test_d07`, `test_d10`).
7. **`DEF-P3-CRIT-07` (`belief_tracker.py:118-142`, `detector.py:300-329`):** `BeliefTracker` ignores `entity_id`, re-charging living enemy units/buildings every `1.2 s` (`36` deductions in `41` frames, pinning `opponent_elixir_mode` at `0.00–0.42` and filling `opponent_cycle_queue` with `('Tombstone',)*3`), while 1-frame `side_cls_32` flips (`HogRider` frame `121`) inject allied cards into `known_opponent_deck` (`test_e03`, `test_e07`).
8. **`DEF-P3-CRIT-08` (`pending_ledger.py:83-141`, `pipeline.py:88-108`):** `VisionPipeline.update()` never calls `expire_stale_actions()` (actions stay `SENT` forever) and never subtracts `reserved_elixir` from `ally_elixir`; `check_confirmations()` falsely confirms on pre-existing allied units and matches wildcard `ActionCommand(card_id=UNKNOWN)` against any allied entity/tower-bar within `3.0` tiles (`test_e01`, `test_e10`).
9. **`DEF-P3-CRIT-09` (`source.py:77-107`, `pipeline.py:53-60`):** `ScrcpyStreamBridge` is a 31-line no-op stub (`published_frames = 0`, `av` not installed); `VisionPipeline.update(None)` crashes with `AttributeError`; `VisionPipeline.update(frame)` ignores `frame.is_stale()`, accepting `60,000 ms`-old frames (`test_e09`).
10. **`DEF-P3-CRIT-10` (`triple_buffer.py:126-146`):** `AtomicTripleBuffer.get_latest_frame()` skips `_frame_available.wait()` once 3 slots are non-`None`, re-consuming duplicate `frame_id`s (`68.5%` at 100 Hz; `4x` on `350 ms` stall) and busy-spinning at ~100k iter/s (`0.01 ms`) once stale.
11. **`DEF-P3-CRIT-11` (`match_state.py:111-125`, `triple_buffer.py:73-74`, `hud.py:395-411`):** `MatchStateManager` mixes relative `match_time_s` (`10.0 s`) with `time.time()` (`~1.795e9 s`) in `BeliefTracker` (`test_e01`), and `FastHUD` reads **zero timer pixels** (`7.25 s` MAE / `23.12 s` MaxErr, missing `100%` of `2x` in `match_102038` and shifting Overtime `TRIPLE_ELIXIR`/`TIEBREAKER` 60 s early).

#### High Defects (`9` — Must Fix Before Phase 4 Sign-Off)
1. **`DEF-P3-HIGH-01` (`detector.py:84-180, 373-376`, `primitives.py:67-122`):** Class-mapping truncation (`49/267` [`18.35%`] mapped; `14/46` [`30.4%`] `CanonicalCardID` enums unreachable incl. `GOLEM`, `MEGA_MINION`, `GOBLIN_BARREL`, `DART_GOBLIN`, `GUARDS`, `POISON`; `-hero` [18 classes] not stripped; `.split("-evolution")[0]` leaks `tesla-evolution-shock -> TESLA` and `ice-spirit-evolution-symbol -> ICE_SPIRIT`; `graveyard`/`rage` emit `TROOP`; `axe`/`bomb` projectiles and `46` `pad_*` classes unfiltered; `35.07%` `UNKNOWN` across 716 frames; Canonical F1 `52.04%`).
2. **`DEF-P3-HIGH-02` (`detector.py:170, 388`, `tracker.py:89-106`):** `"bar"` dropped in `NON_UNIT_LABELS` (`hp_fraction=1.0` hardcoded -> uniform `hp=800/800, level=11` on all Skeletons, Golems, and Spells) and `TrackedEntity.velocity` dropped by `to_entity_state()` (`test_d09`).
3. **`DEF-P3-HIGH-03` (`tracker.py:133-152`):** Suboptimal greedy `np.argsort` `_linear_assignment` instead of Kuhn-Munkres (`test_d06`) and missing spatial track deduplication.
4. **`DEF-P3-HIGH-04` (`tracker.py:53-61, 116, 179-181, 250`):** FPS-dependent `max_lost_frames=10` (`0.30 s` at 30 FPS vs `9.6 s` at `0.94 FPS`; `test_d03`), 1-step `dt_s` Stage 3 occlusion lookahead (`test_d04`), and uncapped `dt_s = 0.005` velocity spikes (`420–1,428 tiles/s` EMA, `700–2,380` raw, `200.71 tiles/s` real `Track 39` at 30 FPS; `2x` inflation at `1 FPS`; `test_d08`, `test_e06`).
5. **`DEF-P3-HIGH-05` (`tracker.py:64-80`):** Silent uncertainty erasure when an existing known track matches an `UNKNOWN` (`'bowler'`, `0.60`) or Stage 2 low-conf (`0.31`) detection (`EntityState.is_uncertain=False`; `test_e04`).
6. **`DEF-P3-HIGH-06` (`hud.py:108-128`):** `ElixirReader` partial-pip quantization (`H ≈ 110.7 < 132`, `0.276` continuous MAE / up to `0.98` pre-pip), unanchored `filled_cols[-1]` torch/noise hallucination (`9.45–10.0`), and inverted `0`-elixir gate (`is_valid=False` on real empty bar vs `0.0, is_valid=True` on dark popup occlusion).
7. **`DEF-P3-HIGH-07` (`pyproject.toml:14-30`, `detector.py:196-239`, `tests/test_phase3_*.py`):** Broken standalone packaging (`opencv-python` and `onnxruntime` omitted from core dependencies; no `.git` or project `.venv`; absent `Referencias/` breaks `15/25` Phase 3 tests; wrong CWD breaks `11/25`; missing `side_cls_32.onnx` silently falls back to `y >= 0.5*h`).
8. **`DEF-P3-HIGH-08` (`tests/test_phase3_*.py`, `Referencias/RoyaleBot/runs/mumu_dataset/`):** Permissive test assertions (`-5.0 <= y <= 35.0`, King-only HP check, `len(recognized) >= 2`, 100% synthetic tracker tests) masked broken code, and **zero human-annotated GT validation datasets exist locally** (`mumu_dataset` `2,000` files are unverified circular model pseudo-labels).
9. **`DEF-P3-HIGH-09` (`PHASE_3_REPORT.md`, `VISION_BENCHMARKS.md`, `DETECTION_EVALUATION.md`, `TRACKING_EVALUATION.md`, `VISION_KNOWN_ISSUES.md`):** Phantom mitigations (`VIS-001..004`, `VIS-006`, static rubble filter, graceful `None` recovery, Kalman + Hungarian tracker, `TimerPhaseReader` class) and unmeasured/falsified claims (`842 MB` VRAM vs `197.00 MiB`, `24.8 MB` buffer vs `6.64 MB`, `0.000000` bit-exactness, `Windows 11` vs `Windows 10 Pro 19045`, `0.762` troop conf vs `0.6619`, Frame 30 `Baby Dragon` misreported as `Giant`, `0.02` IDSW vs `0.43`).

#### Medium (`5`) & Low (`3`) Defects
- **Medium (`DEF-P3-MED-01..05`):** `MED-01` (Pass-2 cross-class NMS `IoU=0.55` drops stacked kiting units [26 in 169f] + top-HUD `y2 < 0.13H` blind spot + Royal Chef turret `flying-machine` [`38/106`f] / banner / sword FPs + torso `(cx,cy)` vs foot `+0.8..1.2` tile bias); `MED-02` (missing `own_deck` enemy lock, HSV badge override & temporal side vote -> `8.18%` [`9/110`] unit flip rate + `6.61 ms` CPU `Side32` bloat); `MED-03` (sequential main-thread `FastHUD` `10.02 ms` + duplicate `arena_crop` slice + two `4.9 MB` `_letterbox` float32 allocations); `MED-04` (`RecordedMatchSource` stamps `time.time()` compressing `177.65 s` match into `5.6 s` [`31.8x`] at 30 FPS); `MED-05` (`22.0%` [`176/801`] frozen 1st-miss ghosts vs 2nd-miss vanish with no `time_since_update` in `EntityState`).
- **Low (`DEF-P3-LOW-01..03`):** `LOW-01` (4 `PytestRemovedIn10Warning` class-scoped instance-method fixtures); `LOW-02` (unused `DEFAULT_ARENA_CROP_REL` / `ARENA_CANONICAL_WH`, 13 dead label strings in `detector.py`, unreachable `if dt_s > 0.001:` in `tracker.py:53`); `LOW-03` (`ActionDispatcher.cancel_all_pending()` vs `PendingActionLedger.clear()` protocol drift & disconnected `CaptureConfig` `720×1280` defaults).

---

## 3. Prioritized, Dependency-Ordered Remediation Plan (Ponytail Minimal-Diff Engineering)

All fixes are ordered strictly acyclically so each layer stabilizes the contract consumed by the layer above it, applying the **Ponytail** principle (smallest complete change reusing existing validated logic in `aegiscr/` and `Referencias/RoyaleBot/`):

```mermaid
flowchart LR
    P0_1["P0-1: Clock, Buffer & Stale Guards"] --> P0_2["P0-2: 576x896 Arena Norm & BoardWarp Fix"]
    P0_2 --> P0_3["P0-3: Tower/HUD Separation, TowerHP & ScreenState"]
    P0_3 --> P0_4["P0-4: Tracker Lifecycle, Velocity & Ledger/Belief IDs"]
    P0_1 --> P0_5["P0-5: Live Capture Worker & Portable Assets"]
    P0_4 --> P1["P1: Full 267 Catalog, Deck/HSV Side, CardReader & Val Dataset"]
    P0_5 --> P1
    P1 --> P2["P2: Kuhn-Munkres, Continuous Elixir & Async CPU||GPU"]
    P2 --> P3["P3: Git/Pyproject Hygiene, Adversarial CI & Doc Re-baseline"]
```

### Stage P0 — Critical Release Blockers (Mandatory Before Any Phase 4 Work)

1. **`P0-1` — Unify Monotonic Clock, Fix `AtomicTripleBuffer` Re-Reads, & Guard `VisionPipeline` (`triple_buffer.py`, `source.py`, `pipeline.py`, `match_state.py`, `schemas.py`):**
   - *Minimal Fix:*
     - In `AtomicTripleBuffer.get_latest_frame()`, wait whenever `not self._has_new_ready` (`self._frame_available.wait(timeout=timeout_s)`), and if `not self._has_new_ready` after wait, return `None` immediately (zero duplicate `frame_id` re-consumption, zero `0.01 ms` busy-spin!).
     - Standardize all vision/state timing onto monotonic seconds (`frame.metadata.monotonic_ns * 1e-9`, with optional replay timestamp override parsed from `RecordedMatchSource` filenames like `0089.46.jpg`!). Fix `MatchStateManager.step()` to use the same monotonic time source for both `update_time` and `register_opponent_entities`.
     - At `VisionPipeline.update(frame)` entry: if `frame is None` or `frame.is_stale(self.max_age_ms)`, return a fail-closed `MatchState(screen_state=ScreenState.UNKNOWN, hud_valid=False)` without mutating tracker or belief state. Add `hud_valid: bool` and `hud_confidence: float` fields to `MatchState`.
2. **`P0-2` — Normalize `arena_crop` to `ARENA_CANONICAL_WH = (576, 896)` & Eliminate Double-Cropped `BoardWarp` (`pipeline.py`, `detector.py`, `geometry.py`, `hud.py`):**
   - *Minimal Fix:*
     - Slice `arena_crop` once in `VisionPipeline.update()` using `SPLIT_BBOX_222` (`r >= 2.0`) or `SPLIT_BBOX_178` (`r < 2.0`), resize once to `ARENA_CANONICAL_WH = (576, 896)` (`cv2.INTER_LINEAR`), and pass the canonical `(576, 896)` image to both `TowerHPReader.read()` and `YOLO11sDetector.detect()`.
     - Replace the double-cropped `screen_to_tile` call in `detector.py:370` with `BoardWarp.arena_crop_to_tile(cx, foot_y, crop_w=576, crop_h=896)` calibrated to RoyaleBot's verified `ARENA_GRID_XYXY = (0.0, 77.5, 576.0, 848.0)` (`1.78` calibrated grid for `SPLIT_BBOX_178`), applying ground-contact foot offset `foot_y = cy + 0.25 * (y2 - y1)` for ground `TROOP`s, and align full-screen `BoardWarp.tile_to_screen` to the exact inverse of `(SPLIT_BBOX + ARENA_GRID_XYXY)`.
3. **`P0-3` — Remove `TOWER_LABELS` from `MatchState.entities`, Fix `TowerHPReader`, & Implement Real `ScreenState` Gate (`detector.py`, `hud.py`):**
   - *Minimal Fix:*
     - Filter `TOWER_LABELS`, `*-bar`, `*-symbol`, `*-shock`, `pad_*`, `bar-level`, `selected`, `mirror` out of dynamic `DetectedEntity` outputs before `_classify_sides_batch` (cutting `Side32` latency from `6.61 ms` back to `< 2 ms` and eliminating 100% of `EntityKind.TOWER` entity pollution and `98.7%` Ally King team inversions!).
     - In `TowerHPReader` (operating on canonical `576×896`), port RoyaleBot's left-anchored dark level-badge check (`_king_bar_visible_fill`) and distinguish undamaged King (`crown/roof intact, 0 crowns lost`) from destroyed King (`rubble HSV / post-crown state`).
     - In `FastHUD.process()`, classify `ScreenState` using positive visual anchors: require valid elixir track (`H ≈ 107, S >= 140, V >= 95` or magenta fill) **AND** `>= 2` valid card frames in hand for `IN_MATCH`; detect end-of-match crown/banner layouts as `MATCH_OVER`, loading bar as `LOADING`, and fallback to `ScreenState.UNKNOWN` (never `IN_MATCH`!).
4. **`P0-4` — Fix `ArenaByteTracker` Lifecycle/Kinematics & `BeliefTracker` / `PendingActionLedger` IDs (`tracker.py`, `belief_tracker.py`, `pending_ledger.py`, `pipeline.py`, `schemas.py`):**
   - *Minimal Fix:*
     - `ArenaByteTracker`: require `age_frames >= 2` before emitting `TENTATIVE` tracks; in `mark_missed()`, drop `TENTATIVE` tracks on 2nd miss (`state = TrackState.REMOVED`); replace `max_lost_frames` with `max_lost_time_s = 1.0`; enforce `trk.kind == det.kind` (`cost = 999.0` otherwise) + 3-frame vote hysteresis before mutating `card_id` or `team`; cap speed at physical ceiling (`<= 6.0 tiles/s`, ignoring `dt <= 1e-3 s`); and add `velocity: Tuple[float, float] = (0.0, 0.0)` to `EntityState`.
     - `BeliefTracker`: add `_registered_entity_ids: Set[int]` so each tracked enemy `entity_id` deducts elixir and advances `opponent_cycle_queue` **at most once** upon reaching `age_frames >= 2`.
     - `PendingActionLedger` & `VisionPipeline`: call `pending_ledger.expire_stale_actions(now_s)` every tick; expose `ally_elixir = max(0.0, elixir.value - pending_ledger.reserved_elixir)` (or separate `reserved_elixir` field); snapshot existing `entity_id`s at `mark_sent()` so only **newly spawned** non-`TOWER` allied entities confirm an action; and remove the `ActionCommand(card_id=UNKNOWN)` wildcard!
5. **`P0-5` — Implement Working Live Capture & Self-Contained Asset Paths (`source.py`, `hud.py`, `detector.py`, `pyproject.toml`):**
   - *Minimal Fix:*
     - Implement real frame ingestion in `ScrcpyStreamBridge` (spawning `scrcpy` + `ffmpeg` raw BGR24 pipe or `Win32PrintWindow`/`mss` capture worker thread publishing into `AtomicTripleBuffer` with reconnect backoff, reusing proven `Referencias/RoyaleBot/adb_io.py` patterns).
     - Move/copy required ONNX weights and card templates into configurable `assets/` under `aegiscr` (with `AEGISCR_ASSETS_DIR` env override), fail loudly (`FileNotFoundError`) if templates/models are missing, and move `opencv-python` and `onnxruntime-directml` (or `onnxruntime`) into core `pyproject.toml` dependencies.

### Stage P1 — High-Severity Accuracy & Dataset Gates

1. **`P1-1` — Complete 267-Class & `CanonicalCardID` Mapping (`primitives.py`, `detector.py`, `belief_tracker.py`):**
   - Expand `CanonicalCardID` and `CARD_ELIXIR_COSTS` to cover all active 2026 Clash Royale cards (`Witch`, `Graveyard`, `Firecracker`, `Executioner`, `MegaKnight`, `ElixirGolem`, `ElectroGiant`, `RamRider`, `BombTower`, `RoyalGhost`, `RoyalRecruits`, `GoldenKnight`, `Prince`, `DarkPrince`, `Bandit`, `Miner`, `Rage`, `Void`, etc.), map all 14 currently unreachable `CanonicalCardID` enums (`golem`, `mega-minion`, `goblin-barrel`, `dart-goblin`, `guard`, etc.), strip both `-evolution` and `-hero` via `removesuffix`, populate complete `SPELL_LABELS` and `BUILDING_LABELS`, and map `axe`/`bomb`/`goblin-ball` to `EntityKind.PROJECTILE`.
2. **`P1-2` — Hybrid Team Classification & Real Unit HP Bars (`detector.py`):**
   - Apply `own_deck` lock (`card_id not in own_deck => Team.ENEMY`), HSV blue-vs-red badge override above bbox for own-deck mirror units, and match detected `"bar"` boxes above units to compute real `hp_fraction` (with catalog `max_hp` lookup in `tracker.py`).
3. **`P1-3` — Overhaul `CardReader` & Visual `TimerPhaseReader` (`hud.py`):**
   - Crop inner card artwork (excluding blue slot frame and pink cost drop) for both templates and hand slots across all catalog cards (RGB + grayscale), assign the 4 hand slots via 1-to-1 Kuhn-Munkres matching (zero duplicate non-Mirror cards), look up true `CARD_ELIXIR_COSTS`, gate `is_available` on inner-art saturation **and** `ally_elixir >= elixir_cost` (rejecting empty blue slots), and add lightweight visual digit/phase recognition (`x2` / `x3` badge + clock digits + true 5-minute Overtime FSM).
4. **`P1-4` — Curate `datasets/aegiscr_val_v1` & Fine-Tune `yolo11s_cr` v4:**
   - Execute the human-annotated validation dataset protocol (§4.2) and fine-tune `yolo11s_cr` v4 with negative/combat anchors for Royal Chef, Goblinstein/Monster tower skins, destroyed tower rubble, `"INIMIGO"` / `"30s"` banners, and arena sword props.

### Stage P2 — Medium-Severity Algorithmic & Throughput Refinements

1. **`P2-1` (`tracker.py`):** Replace greedy `np.argsort` in `_linear_assignment` with exact Kuhn-Munkres, project `LOST` tracks by `(timestamp_s - last_seen_timestamp_s)` during Stage 3 recovery, and preserve `det.is_uncertain` onto matched `EntityState`s.
2. **`P2-2` (`hud.py`):** Extend `ElixirReader` to capture translucent charging pips (`H in [105, 174]` separated from `H ≈ 107.4, S > 240` empty navy track) via left-anchored contiguous column runs, and calibrate initial tower `max_hp` dynamically during `t = 0..3 s` (handling Level 1–15 + Royal Chef / Dagger Duchess / Cannoneer).
3. **`P2-3` (`pipeline.py`, `detector.py`):** Run CPU `FastHUD.process()` concurrently with DirectML `YOLO11sDetector.detect()` on a persistent 1-worker thread and pre-allocate the `(1, 3, 640, 640)` float32 letterbox buffer (`~48 ms -> ~35 ms` E2E).

### Stage P3 — Hygiene, Regression CI & Documentation Re-Baseline

1. **`P3-1` (`pyproject.toml`, `tests/`, `*.md`):** Initialize `.git`, create standalone `.venv` lockfile, fix the 4 `PytestRemovedIn10Warning` class-scoped fixtures, resolve test fixture paths via `Path(__file__).resolve().parents[1]`, promote `tests/audit_phase3_adversarial.py` + strict `TilePoint.is_valid()` assertions into permanent CI, and rewrite `PHASE_3_REPORT.md`, `VISION_BENCHMARKS.md`, `DETECTION_EVALUATION.md`, `TRACKING_EVALUATION.md`, and `VISION_KNOWN_ISSUES.md` from verified scripts only.

---

## 4. Mandatory Re-Audit Acceptance Gates Before Authorizing Phase 4

Phase 4 (`aegiscr.state` / `aegiscr.adaptation`) **shall remain blocked** until an independent re-audit verifies **100% PASS** across every gate below:

### 4.1 Quantitative Go/No-Go Release Gates

| Gate ID | Subsystem | Metric / Invariant | Phase 3 Measured Baseline | Mandatory Gate to Enter Phase 4 |
|---|---|---|---:|---:|
| **`G-01`** | Geometry (`BoardWarp`) | Landmark tile projection RMSE & round-trip `tile_to_screen <-> screen_to_tile` error across `576×1280`, `720×1280`, `1080×1920` | `3.94–12.09` tiles (`y = -9.31`) | **RMSE `<= 0.35` tiles**, MaxErr `<= 0.60` tiles, `100%` `TilePoint.is_valid()` |
| **`G-02`** | Detector (`TOWER_LABELS`) | False `EntityKind.TOWER` / `*-bar` entities in `MatchState.entities` & Ally Tower team inversions | `8–12`/frame (`98.7%` Ally King `ENEMY`) | **`0` tower/bar entities in `MatchState.entities`** (`100.0%` tower side accuracy if queried) |
| **`G-03`** | Detector (`CanonicalCardID`) | Unmapped-class rate on real recorded matches (`716` frames) & Effective `CanonicalCardID` F1 on `aegiscr_val_v1` | `35.07%` `UNKNOWN`; Canonical F1 `52.04%` | **Unmapped rate `<= 2.0%`**; **Canonical F1 `>= 0.88`** (`mAP50 >= 0.85`) |
| **`G-04`** | Detector (`Side` & FPs) | Post-tracker unit team accuracy & stationary skin/prop/banner FP rate | `91.82%` unit side; `38/106` Royal Chef FPs | **Unit Side Accuracy `>= 97.0%`** (`100%` non-deck); **Stationary FP `<= 0.02` / frame** |
| **`G-05`** | HUD (`TowerHPReader`) | Tower HP Mean % Error across `576×1280`, `720×1280`, `1080×1920` & Destroyed King/Princess Recall | `30.6%–61.0%` err; `0/4` (`0%`) King recall | **Mean HP Error `<= 3.0%`** across all 3 resolutions; **Destroyed Recall `= 100.0%`** |
| **`G-06`** | HUD (`CardReader`) | Hand + Next Card Top-1 Accuracy, `elixir_cost` Accuracy, Uncharged/Empty `is_available` False-Positive Rate, Duplicate-Hand Rate | `53.0%` ID, `12.1%` cost, `63.6%` gray FP, `42.0%` dupes | **Card ID `>= 98.0%`**, **Cost `= 100.0%`**, **Unplayable/Empty FP `= 0.0%`**, **Duplicate Hand `= 0.0%`** |
| **`G-07`** | HUD (`Elixir` & `ScreenState` & `Timer`) | Continuous Elixir MAE, Non-Battle `ScreenState` Accuracy (`MENU`/`LOADING`/`MATCH_OVER`/black), Clock MAE | `0.276` (`6.5` occl); `0.0%` non-battle; `7.25 s` clock | **Elixir MAE `<= 0.15`** (`is_valid=False` on occl); **Non-Battle Screen Acc `= 100.0%`**; **Clock MAE `<= 1.0 s`** (`100%` OT phase accuracy) |
| **`G-08`** | Tracker (`ArenaByteTracker`) | Non-swarm `IDF1` / `MOTA`, `TENTATIVE` ghost frames, cross-kind chimeras, max tracked speed | `IDF1 = 0.285`, `MOTA = -3.062`, `10`f zombie, `1,428` tiles/s | **`IDF1 >= 0.85`**, **`MOTA >= 0.75`**, **`0` `TENTATIVE` leaks**, **`0` chimeras**, **speed `<= 6.0` tiles/s** |
| **`G-09`** | State (`Belief` & `Ledger`) | Repeat elixir deductions per living enemy unit & false `PendingActionLedger` confirmations on pre-existing/unknown/tower entities | `36` deductions / `41`f (`elx=0.0`); false confirms pass | **`<= 1` deduction per `entity_id` lifetime** (`< 3%` spawner double-count); **`0%` false confirmations**; expired `SENT` actions pruned at timeout |
| **`G-10`** | Capture, Perf & Portability | `AtomicTripleBuffer` duplicate `frame_id` re-reads, live `ScrcpyStreamBridge` throughput, E2E P95 latency, clean-machine `pytest` | `68.5%` dupes; `0` live frames; `15/25` fail w/o `Referencias/` | **`0.0%` duplicate re-reads**; **Live capture `>= 20 FPS` (`age_ms <= 80 ms`)**; **E2E P95 `<= 55 ms`** (`VRAM <= 500 MiB`); **`100%` pytest pass from any CWD without external `Referencias/`** |

### 4.2 Minimum Human-Annotated Validation Dataset Gate (`datasets/aegiscr_val_v1`)

Because **zero human-annotated ground-truth datasets currently exist locally** (`Referencias/RoyaleBot/runs/mumu_dataset/` was proven to be unverified self-generated pseudo-labels), re-audit sign-off strictly requires committing `datasets/aegiscr_val_v1/` with SHA-256 manifest verification:
1. **`N >= 300` human-verified full-screen frames** across `>= 15` match-disjoint recordings (`>= 150` at `576×1280` `2.22` aspect, `>= 100` at `720×1280` / `1080×1920` `1.78` aspect, and `>= 50` non-battle `MAIN_MENU`, `LOADING`, `VS` intro, `"Fim da partida!"`, post-match crown summary, and occluded/corrupted frames).
2. **Full multi-task ground-truth labels per frame:** native-screen unit/building/spell bounding boxes + ground-contact foot keypoints + calibrated `(tile_x, tile_y)`, true `CanonicalCardID` + `Team`, all 6 tower exact HP integers + `max_hp` + `is_destroyed`, exact integer + fractional elixir, all 4 hand slots + `upcoming` card + `is_available`, visible clock `time_remaining_s` + `MatchPhase`, and true `ScreenState`.
3. **Automated CI Gate Script (`scripts/verify_phase3_gates.py`):** deterministic single-command script that evaluates `VisionPipeline` over `datasets/aegiscr_val_v1/` plus `tests/audit_phase3_adversarial.py` (inverted from failure-proofs into strict regression assertions) and exits non-zero if any gate `G-01` through `G-10` fails.
