# AegisCR Phase 3 — Vision Reproducibility, Performance & Live Capture Revalidation (`VISION_PERFORMANCE_REVALIDATION.md`)

**Document ID:** AUDIT-REPRO-PERF-LIVE-001  
**Auditor:** `repro-perf-auditor`  
**Audit Scope:** Audit A (Reproducibility & Test Suite Integrity), Audit F (Performance, Profiling & Memory/VRAM), Audit G (Live Capture Readiness)  
**Date:** November 27, 2026  
**Workspace:** `C:\Users\Renan\IA-Clash`  
**Python Runtime:** `c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe` (`Python 3.12.0`, `pytest 9.2.0`, `onnxruntime-directml 1.24.4`, `opencv-python 4.x`)  
**Scratch Verification Suite:** `C:\Users\Renan\.gemini\antigravity\brain\6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8\scratch\repro_perf\`

---

## Status Classification Taxonomy

Every technical claim evaluated in this report carries one of five strict evidentiary labels:
- **`VERIFIED`**: Confirmed directly via deterministic code inspection and reproducible live execution on the target host.
- **`PARTIALLY VERIFIED`**: Core behavior or order-of-magnitude holds under specific local conditions, but significant caveats, scope limitations, or methodology discrepancies exist.
- **`FAILED`**: Contradicted by empirical measurement, mathematical proof, or source-code inspection (e.g., stubbed code, fabricated/unmeasured metric, or silent failure).
- **`HYPOTHESIS`**: Plausible causal mechanism consistent with observations but not isolated via controlled ablation.
- **`UNKNOWN`**: Cannot be determined from current repository artifacts or read-only host state (e.g., live emulator latency with zero ADB devices attached).

---

## 1. Executive Summary & Claim Revalidation Matrix

### Overall Domain Verdicts
1. **Audit A (Reproducibility & Test Suite Integrity):** **`PARTIALLY VERIFIED` (Local Host) / `FAILED` (Standalone Portability & Assertion Rigor)**
   - Running `pytest -v --tb=short` from `C:\Users\Renan\IA-Clash` using `Referencias\RoyaleBot\.venv\Scripts\python.exe` deterministically passes **53/53 tests (0 failed, 0 skipped, 4 deprecation warnings)** across **4 consecutive runs** in **4.05–4.21 s** internal (**4.63–4.64 s** wall-clock).
   - However, standalone reproducibility **fails completely** if `Referencias/` is absent (**15 of 25 Phase 3 tests fail/error**, `CardReader` silently loads `0/12` templates via hardcoded `c:\Users\Renan\...` paths and emits all-`UNKNOWN` hands with `is_valid=True`, and `YOLO11sDetector` raises `FileNotFoundError`) or if `pytest` is invoked outside the repository root (**11 of 25 Phase 3 tests fail/error**). Furthermore, loose assertions in `tests/test_phase3_*.py` (such as `-5.0 <= y <= 35.0` in `test_phase3_detector.py:70`) actively conceal real coordinate-projection, tower-HP, and card-recognition bugs.
2. **Audit F (Performance, Latency Breakdown & Memory/VRAM):** **`PARTIALLY VERIFIED` (End-to-End Latency Confirmed; VRAM, TripleBuffer RAM & Bit-Exact Parity Claims `FAILED`)**
   - End-to-end `VisionPipeline.update()` latency on AMD Radeon RX 580 DirectML is **`VERIFIED`** at **48.23 ms mean / 47.77 ms P50 / 55.76 ms P95 / 59.32 ms P99 / 60.51 ms Max (20.73 FPS)** across all 169 frames of `match_20261123_005933` (vs reported `48.62 ms`), and **46.04 ms mean / 51.23 ms P95 / 55.95 ms P99 (21.72 FPS)** across a **716-frame multi-match sustained soak** with zero WHEA-18 crashes and zero VRAM growth.
   - However, several specific claims in `VISION_BENCHMARKS.md` are **`FAILED`**:
     - **GPU Dedicated VRAM (`842 MB` claimed):** Actual per-process DirectML Dedicated VRAM measured via Windows `\GPU Process Memory(pid_*)\Dedicated Usage` is **`197.00 MiB` (`206.57 MB`)** (+ `62.69 MiB` Shared GPU memory), steady across 716 frames. The `842 MB` figure was unmeasured (~4.1x higher than reality, derived from earlier ~800–900 MB architectural estimates).
     - **AtomicTripleBuffer Footprint (`24.8 MB` for `576x1280x3` claimed):** Mathematically impossible; 3 populated `576x1280x3` `uint8` frames occupy exactly **`6,635,520` bytes (`6.33 MiB` / `6.64 MB`)** (`4.22 MiB` / `4.42 MB` prior to first consumer swap).
     - **DirectML vs CPU Bit-Exact `0.000000` Deviation (`VISION_BENCHMARKS.md:54`):** Actual max deviation across 169 frames is **`0.000183 px`** on decoded bounding boxes and **`0.006042`** on raw `[1, 271, 8400]` FP32 tensors (`0` count mismatches — functionally equivalent, not bit-exact).
     - **Host OS (`Windows 11 x64` claimed in `VISION_BENCHMARKS.md:5`):** Actual host OS is **Microsoft Windows 10 Pro (10.0.19045 Build 19045)**.
   - Irregular capture pacing stress testing uncovered a **high-severity concurrency/freshness defect** in `AtomicTripleBuffer.get_latest_frame()` (`aegiscr/capture/triple_buffer.py:126-146`): once all 3 buffer slots are non-`None`, `get_latest_frame()` bypasses `_frame_available.wait(timeout_s)` (`0.01 ms` wait) and **repeatedly re-consumes already-processed frames** (up to **68.5% duplicate reads** when consumer polls faster than producer, or **4x duplicate reads** during a 350 ms capture stall) before busy-spinning on `None` once `age_ms > max_age_ms`.
3. **Audit G (Live Capture Readiness):** **`FAILED` (Non-Functional Stub)**
   - `ScrcpyStreamBridge` (`aegiscr/capture/source.py:77-107`) is a **31-line no-op stub**. It spawns no `scrcpy` process, opens no socket/pipe, decodes no H.264 stream (`PyAV` / `av` is not even installed in `.venv`), starts no worker thread, and `get_latest_frame()` always times out returning `None`. Passing `None` into `VisionPipeline.update()` raises an unhandled `AttributeError` (refuting `VISION_KNOWN_ISSUES.md:26`), `VisionPipeline.update()` never checks `frame.is_stale()`, and resizing input frames to `720x1280`, `1080x1920`, or `1280x720` corrupts `TowerHPReader` (`FIXED_TOWER_ROIS` hardcoded to `576x896` pixels).

### Consolidated Claim Revalidation Table (`VISION_BENCHMARKS.md` & `PHASE_3_REPORT.md`)

| Claimed Metric / Property | Source Location | Reported Value | Revalidated Measurement | Status |
|---|---|---|---|---|
| Automated Pytest Suite Pass Rate | `PHASE_3_REPORT.md:54` | `53/53 PASSED (3.92s)` | `53/53 PASSED` across 4 runs (`4.05–4.21s` internal, `4.63–4.64s` wall, 4 warnings) | **`VERIFIED`** |
| Standalone Reproducibility without `Referencias/` | Implicit package contract | Self-contained `aegiscr` | `15/25` Phase 3 tests fail/error; `CardReader` loads `0` templates via `c:\Users\Renan\...` | **`FAILED`** |
| Host Operating System | `VISION_BENCHMARKS.md:5` | `Windows 11 x64` | `Microsoft Windows 10 Pro 10.0.19045 (Build 19045)` | **`FAILED`** |
| End-to-End Pipeline Latency (DirectML + CPU) | `VISION_BENCHMARKS.md:36` | `48.62 ms` mean / `54.20 ms` p95 (`20.6 FPS`) | 169-frame match: `48.23 ms` mean / `55.76 ms` P95 (`20.73 FPS`); 716-frame soak: `46.04 ms` mean (`21.72 FPS`) | **`VERIFIED`** |
| `YOLO11sDetector` DirectML Latency | `VISION_BENCHMARKS.md:28` | `32.07 ms` mean / `35.80 ms` p95 | ORT `sess.run` only: `20.87 ms`; YOLO w/o Side32: `27.81 ms`; full `detect()` w/ Side32: `35.09 ms` isolated (`34.50 ms` in-pipeline) | **`PARTIALLY VERIFIED`** |
| `YOLO11sDetector` CPU Fallback (4 threads) | `VISION_BENCHMARKS.md:29` | `103.32 ms` mean / `118.40 ms` p95 | ORT `sess.run` only: `98.05 ms` (P95 `106.27 ms`); full `detect()`: `113.49 ms` (P95 `127.83 ms`, `3.23x` speedup) | **`PARTIALLY VERIFIED`** |
| DirectML vs CPU Numerical Deviation | `VISION_BENCHMARKS.md:54` | `0.000000` (bit-level equivalence) | `0` count mismatches; max bbox diff `0.000183 px`; max raw tensor diff `0.006042` | **`FAILED`** |
| `Side32 Classifier` (`side_cls_32.onnx`) Latency | `VISION_BENCHMARKS.md:30` | `2.10 ms` mean / `2.80 ms` p95 | `6.610 ms` mean / `8.886 ms` P95 / `12.708 ms` Max across 169 frames (`N=10..25` crops, mean `15.37`) | **`FAILED`** |
| `ElixirReader` Latency | `VISION_BENCHMARKS.md:31` | `0.145 ms` mean / `0.210 ms` p95 | `0.160 ms` isolated (`0.145 ms` P50, `0.228 ms` P95); `0.168 ms` in-pipeline | **`VERIFIED`** |
| `TowerHPReader` Latency | `VISION_BENCHMARKS.md:32` | `0.426 ms` mean / `0.580 ms` p95 | `0.472 ms` isolated (`0.430 ms` P50, `0.738 ms` P95); `0.475 ms` in-pipeline | **`VERIFIED`** |
| `CardReader` (5-Slot NCC) Latency | `VISION_BENCHMARKS.md:33` | `9.375 ms` mean / `11.20 ms` p95 | `10.007 ms` isolated (`9.727 ms` P50, `12.083 ms` P95); `10.017 ms` in-pipeline | **`VERIFIED`** |
| `ArenaByteTracker` Latency | `VISION_BENCHMARKS.md:34` | `0.434 ms` mean / `0.620 ms` p95 | `0.742 ms` isolated (`1.203 ms` P95); `0.866 ms` + `0.061 ms` (`to_entity_state`) = `0.927 ms` in-pipeline | **`PARTIALLY VERIFIED`** |
| `Coordinate Warp` Latency | `VISION_BENCHMARKS.md:35` | `0.080 ms` mean / `0.110 ms` p95 | `0.025 ms` pure warp batch; `0.079 ms` warp + `DetectedEntity` construction (`0.123 ms` P95) | **`VERIFIED`** |
| State Sync (`BeliefTracker` + `PendingLedger`) | `VISION_BENCHMARKS.md:76` | `0.85 ms` | `0.018 ms` (`0.0158 ms` `BeliefTracker` + `0.0019 ms` `PendingLedger`) | **`PARTIALLY VERIFIED`** |
| GPU Dedicated VRAM Footprint | `VISION_BENCHMARKS.md:63` | `842 MB` | **`197.00 MiB` (`206.57 MB`)** Dedicated VRAM + `62.69 MiB` Shared GPU (`0` leak over 716 frames) | **`FAILED`** |
| Host System RAM (RSS) | `VISION_BENCHMARKS.md:64` | `218 MB` | **`212.16 MiB` (`222.46 MB`)** Working Set RSS after 169 frames (`203.86 MiB` after warmup; Peak `234.10 MiB`) | **`VERIFIED`** |
| `AtomicTripleBuffer` (3 frames `576x1280x3`) | `VISION_BENCHMARKS.md:66` | `24.8 MB` | **`6.328 MiB` (`6.636 MB` / `6,635,520 B`)** for 3 slots (`4.219 MiB` / `4.424 MB` before first read) | **`FAILED`** |
| `ScrcpyStreamBridge` Live Capture & Recovery | `PHASE_3_REPORT.md:21`, `VISION_KNOWN_ISSUES.md:26` | Decoupled H.264 stream + `None` state retention | 31-line stub (`published_frames=0`); `VisionPipeline.update(None)` crashes with `AttributeError` | **`FAILED`** |
| `1080x1920` Resolution Compatibility | `VISION_BENCHMARKS.md:6`, `VISION_KNOWN_ISSUES.md:24` | Native `576x1280` and `1080x1920` supported | On `1080x1920`, `FIXED_TOWER_ROIS` (`576x896` pixels) falsely marks 3/4 standing Princess Towers `hp=0, destroyed=True` | **`FAILED`** |

---

## 2. AUDIT A — Reproducibility, External Dependencies & Test Suite Integrity

### 2.1 Multi-Run Pytest Reproducibility Verification (`VERIFIED` Locally)

Four independent, sequential executions of the full test suite were run from `C:\Users\Renan\IA-Clash`:

**Exact Command (Runs 1–3 with Stopwatch wall-clock wrapper; Run 4 bare invocation):**
```powershell
c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe -m pytest -v --tb=short
```

| Run # | Collected | Passed | Failed | Skipped | Deselected | Warnings | Pytest Duration (s) | Wall-Clock Duration (s) | Exit Code |
|---|---|---|---|---|---|---|---|---|---|
| **Run 1** | 53 | 53 | 0 | 0 | 0 | 4 | `4.21 s` | `4.627 s` | `0` |
| **Run 2** | 53 | 53 | 0 | 0 | 0 | 4 | `4.19 s` | `4.637 s` | `0` |
| **Run 3** | 53 | 53 | 0 | 0 | 0 | 4 | `4.17 s` | `4.628 s` | `0` |
| **Run 4 (bare)** | 53 | 53 | 0 | 0 | 0 | 4 | `4.05 s` | `~4.50 s` | `0` |

**Recorded Warnings (Identical across all 4 runs):**
All 4 warnings are `PytestRemovedIn10Warning: Class-scoped fixtures defined as instance methods are deprecated` raised by `pytest 9.2.0` (`_pytest/fixtures.py:1392`) on:
1. `tests/test_phase3_detector.py:15` (`TestYOLO11sDetector.detector`)
2. `tests/test_phase3_detector.py:19` (`TestYOLO11sDetector.sample_frame`)
3. `tests/test_phase3_hud.py:18` (`TestFastHUD.sample_full_frame`)
4. `tests/test_phase3_pipeline.py:23` (`TestVisionPipeline.match_frames_dir`)

---

### 2.2 External File Dependencies, Packaging Gaps & Hardcoded Machine Paths (`FAILED`)

Inspection of `pyproject.toml`, `aegiscr/`, and `tests/` identified five structural reproducibility failures:

1. **No Version-Control Root or Standalone Virtualenv:**
   - Running `git status --short` in `C:\Users\Renan\IA-Clash` returns `fatal: not a git repository (or any of the parent directories): .git`.
   - No `.venv` exists under `C:\Users\Renan\IA-Clash`; execution depends entirely on `c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe`.
2. **Undeclared Core Runtime Dependencies in `pyproject.toml`:**
   - `pyproject.toml:14-16` lists only `numpy>=1.24.0` under `[project].dependencies`, placing `onnxruntime-directml>=1.19.0` and `opencv-python>=4.9.0` inside optional `[project.optional-dependencies].dml` (`pyproject.toml:27-30`).
   - However, `aegiscr/capture/source.py:111` (`import cv2`), `aegiscr/vision/detector.py:11-13` (`import cv2`, `import onnxruntime as ort`), `aegiscr/vision/hud.py:10` (`import cv2`), and `aegiscr/vision/pipeline.py:9` (`import cv2`) perform **unconditional top-level imports**, causing `pip install .` without `[dml]` to crash with `ModuleNotFoundError` on package import.
3. **Hardcoded User-Specific Windows Paths in `CardReader` (`aegiscr/vision/hud.py:250-253`):**
   ```python
   ref_dirs = [
       Path(r"c:\Users\Renan\IA-Clash\Referencias\ClashRoyaleBuildABot\tests\data\cards"),
       Path(r"c:\Users\Renan\IA-Clash\Referencias\Hasty-CR\vendor\ClashRoyaleBuildABot\clashroyalebuildabot\images\cards"),
   ]
   ```
   - **Impact:** On Linux/macOS, CI runners, or any Windows machine where the username is not `Renan` or checkout path is not `c:\Users\Renan\IA-Clash`, both `ref_dir.exists()` checks return `False`. `CardReader._load_reference_icons()` logs **no warning**, raises **no error**, leaves `self.templates = {}`, and `CardReader.read()` silently returns `HandReading(is_valid=True, confidence=0.50)` with all 4 hand slots and `upcoming` permanently stuck at `CanonicalCardID.UNKNOWN`!
4. **Unbundled External ONNX Weights (`aegiscr/vision/detector.py:196-205`):**
   - `YOLO11sDetector.__init__()` defaults `base_dir` to `Path(__file__).resolve().parents[2] / "Referencias" / "RoyaleBot" / "runs" / "yolo11_v3"`, requiring:
     - `yolo11s_cr.onnx`: `38,345,349` bytes (`SHA256[:16] = f7e174eefb434840`)
     - `yolo11s_cr.names.json`: `5,800` bytes (`SHA256[:16] = 7e5f2bbaf6133fe5`)
     - `side_cls_32.onnx`: `1,151,901` bytes (`SHA256[:16] = 32cd06d03c1d0603`)
   - Note: While missing `yolo11s_cr.onnx` or `yolo11s_cr.names.json` raises `FileNotFoundError` (`detector.py:201-204`), missing `side_cls_32.onnx` (`detector.py:237-239`) **silently disables neural team classification without logging**, falling back to `y >= 0.5 * h` screen-half guessing (`detector.py:306-309`), which misclassifies every allied troop that crosses the river into enemy territory as `Team.ENEMY`!
5. **CWD-Relative Test Fixture Paths (`tests/test_phase3_*.py`):**
   - Five locations hardcode relative `"Referencias/RoyaleBot/runs/live_frames/match_20261123_005933"`:
     - `tests/test_phase3_detector.py:21`
     - `tests/test_phase3_hud.py:20`
     - `tests/test_phase3_pipeline.py:25, 67, 102` (lines `68` and `103` index `frames[90]` and `frames[120]` without asserting `frames` is non-empty, raising `IndexError` instead of a fixture skip/error).

### 2.3 Empirical Non-Destructive Isolation Experiments (`VERIFIED`)

Executed via `scratch/repro_perf/audit_a_repro_check.py`:

| Isolation Scenario | Method | Result Summary | Failure Modes |
|---|---|---|---|
| **Test 3A: Non-Root Working Directory** | Invoked `pytest C:\Users\Renan\IA-Clash\tests` with `cwd=%TEMP%\tmpkvnsf7y6` | `Exit Code 1`: **42 passed, 2 failed, 9 errors** (`3.45 s`) | 9 fixture `AssertionError`s (`No recorded match frames found`, `assert False`) + 2 `IndexError: list index out of range` (`test_phase3_pipeline.py:68,103`). |
| **Test 3B: `Referencias/` Absent** | Simulated absent `Referencias/` data/models via `sitecustomize.py` path-existence/glob interceptor (preserving `.venv` Python binary only) | `Exit Code 1`: **38 passed, 4 failed, 11 errors** (`2.10 s`) | **15 of 25 Phase 3 tests break** (`FileNotFoundError` on `yolo11s_cr.onnx` in 7 tests/setups; missing frame `AssertionError` in 8 tests). `CardReader()` silently returns `0` templates, `is_valid=True, conf=0.5, cards=['UNKNOWN']*4`. (If `.venv` inside `Referencias/` is also absent, Python itself cannot start.) |

---

### 2.4 Phase 3 Test Quality & Loose Assertion Audit (`PARTIALLY VERIFIED` / Masking Bugs)

All 25 tests across `tests/test_phase3_*.py` were audited against actual runtime outputs (`audit_a_repro_check.py`):

| Test File | Tests | Real Assets Exercised? | Audit Findings & Masked Production Defects |
|---|---|---|---|
| `test_phase3_detector.py` | 7 | Yes (`frames[90]` on 2 tests + ONNX DirectML/CPU) | **1. Double-Crop Coordinate Bug Masked (`lines 69-70`):** Asserts `-2.0 <= x <= 20.0` and `-5.0 <= y <= 35.0` instead of `TilePoint.is_valid()` (`[0..18] x [0..32]`). `sample_frame` crops `576x1280` to `553x922` (`arena_crop`), then `detector.detect()` applies `BoardWarp` (`top_y_ratio=0.080, bottom_y_ratio=0.780`, calibrated for full-screen height) a **second time**. On `frames[90]`, **3/21 detections violate `[0..18]x[0..32]`**, including the ally King tower at `tile=(8.98, -4.06)` (also misclassified as `Team.ENEMY`!). On `frames[120]`, `king-tower-bar` projects to `tile=(8.98, -8.12)` — violating even `-5.0 <= y <= 35.0`!<br>**2. Provider Check Permissiveness (`line 30`):** Allows `"CPUExecutionProvider"` even when `prefer_directml=True`.<br>**3. Misnamed Test (`lines 74-78`):** `test_unknown_class_and_uncertainty_handling` passes a black image (`len(dets) == 0`) and never tests `CanonicalCardID.UNKNOWN` or `is_uncertain=True`. |
| `test_phase3_hud.py` | 6 | Yes (`frames[10]` on 5 tests) | **1. Broken Ally Princess Tower HP Masked (`lines 43-64`):** Only asserts `hp == max_hp` on `TowerSlot.KING`. On `frames[10]` (`t=10.5s`), `TowerHPReader` (`FIXED_TOWER_ROIS` hardcoded for `576x896` vs actual `553x922` crop) misses both ally Princess HP bars and hits the `0.10` fallback (`hud.py:167`), reporting **`ALLY LEFT_PRINCESS = 305/3052 HP`** and **`ALLY RIGHT_PRINCESS = 305/3052 HP`** while the test passes!<br>**2. Pitch-Black Frame False Positive:** Feeding `np.zeros((1280, 576, 3))` into `FastHUD.process()` returns `ScreenState.IN_MATCH`, `towers.is_valid=True (conf=0.90)` (2 "undamaged" King towers + 4 "destroyed" Princess towers), and `hand.is_valid=True`.<br>**3. Card Misidentification & Wrong Elixir Cost Masked (`lines 65-79`):** Comment claims hand is `Musketeer, Knight, IceSpirits, Cannon`, but `CardReader` outputs `[MUSKETEER, KNIGHT, ICE_SPIRIT, FIREBALL]`, `upcoming=KNIGHT` (duplicate of `SLOT_1`), and `elixir_cost=3` for every recognized card (`hud.py:336` hardcodes `3` for all known cards and `4` for `UNKNOWN`!). Assertion `len(recognized) >= 2` lets all of these pass. |
| `test_phase3_pipeline.py` | 5 | Yes (`frames[0..4]`, `[90]`, `[120]` + `RecordedMatchSource`) | **1.** `test_pipeline_on_real_frame_sequence` tests only 5 frames (`frames[0..4]`) with wall-clock `time.time()` (~48 ms apart) instead of match timestamps, checking only structural bounds.<br>**2.** `test_recorded_match_source_with_triple_buffer` reads 1 frame and stops without passing frames into `VisionPipeline`.<br>**3.** `test_pipeline_pending_action_confirmation` hardcodes `target=TilePoint(1.9, 14.0)` to match the warped coordinate `(1.88, 14.04)` of `hog-rider` on `frames[120]`, without testing full-screen `tile_to_screen` -> `arena_crop` `screen_to_tile` round-trip alignment. |
| `test_phase3_tracker.py` | 7 | **No** (100% synthetic `make_dummy_det`) | Pure unit tests on synthetic `DetectedEntity` inputs. Does not test real `YOLO11sDetector` jitter, `side_cls_32` team flips across consecutive frames, tower-box pollution (`queen-tower`/`tower-bar` tracked as entities), or the fact that `tracker.update()` drops `TrackState.LOST` entities from its return list after just 2 missed frames (`tracker.py:85, 257`) despite `max_lost_frames=10`. |

> [!WARNING]
> **Unimplemented Mitigations Claimed in Phase 3 Documentation (`FAILED`):**  
> Cross-auditing `VISION_KNOWN_ISSUES.md` and `DETECTION_EVALUATION.md` against `aegiscr/vision/*.py` proved that **four documented mitigations do not exist in code**:
> 1. `DETECTION_EVALUATION.md:59` & `VISION_KNOWN_ISSUES.md:16`: Claimed Euclidean suppression ($R \le 28\text{ px}$) around tower anchors $(121, 274)$ and $(476, 274)$ — **absent from `detector.py`**.
> 2. `VISION_KNOWN_ISSUES.md:14`: Claimed multi-scale RGB + grayscale template matching in `CardReader` — **absent from `hud.py:319-331`** (single-scale BGR `48x56` template inside `56x72` crop only).
> 3. `VISION_KNOWN_ISSUES.md:18`: Claimed non-linear vertical perspective calibration in `BoardWarp` — **absent from `geometry.py:48-74`** (purely linear affine scaling).
> 4. `VISION_KNOWN_ISSUES.md:26`: Claimed `VisionPipeline` returns previous valid state with `UNKNOWN` screen state when capture source returns `None` — **absent from `pipeline.py:53-110`** (`pipeline.update(None)` crashes with `AttributeError`).

---

## 3. AUDIT F — Empirical Performance, Sub-Step Profiling & Memory/VRAM Revalidation

### 3.1 Verified Host Hardware & Software Baseline (`VERIFIED`)

Measured via `Get-CimInstance` (`Win32_OperatingSystem`, `Win32_Processor`, `Win32_VideoController`) and Python runtime introspection:
- **OS:** Microsoft Windows 10 Pro, Version `10.0.19045`, Build `19045` (**refutes `Windows 11 x64` in `VISION_BENCHMARKS.md:5`**)
- **CPU:** AMD Ryzen 5 5500X3D (6 physical cores / 12 logical threads, 96 MB L3 3D V-Cache)
- **GPU:** AMD Radeon RX 580 2048SP (8,192 MB GDDR5 Dedicated VRAM, Polaris 20, WDDM 2.7, Direct3D 12)
- **System RAM:** `16,662,152 KB` (`15.89 GiB` usable)
- **Software Stack:** Python `3.12.0`, `onnxruntime-directml 1.24.4` (`DmlExecutionProvider` active), `numpy`, `opencv-python`
- **Dataset:** 7 real match capture directories under `Referencias/RoyaleBot/runs/live_frames/` totaling **716 JPEG frames** at native `576x1280` (`(1280, 576, 3)`, `uint8`), including `match_20261123_005933` (**169 frames**).

---

### 3.2 End-to-End & Subsystem Latency Benchmarks (`match_20261123_005933` & 716-Frame Soak)

Executed via `scratch/repro_perf/audit_f_latency_vram_bench.py` after 5 warm-up passes (`time.perf_counter_ns()`, disk `cv2.imread` timed separately so vision timings reflect pure in-memory `RawFrame -> MatchState` processing):

| Benchmark Workload | Frames ($N$) | Mean (ms) | Median / P50 (ms) | P95 (ms) | P99 (ms) | Min (ms) | Max (ms) | StdDev (ms) | Throughput (FPS) |
|---|---|---|---|---|---|---|---|---|---|
| **`VisionPipeline.update()` (Early 30f `[0..29]`, DirectML)** | 30 | **48.220** | 47.088 | 54.759 | 55.357 | 42.644 | 55.515 | 3.516 | **20.74** |
| **`VisionPipeline.update()` (Mid-Match 30f `[80..109]`, DirectML)** | 30 | **51.447** | 49.185 | 58.609 | 71.871 | 45.486 | 77.099 | 6.221 | **19.44** |
| **`VisionPipeline.update()` (Full Match, DirectML)** | **169** | **48.231** | **47.775** | **55.757** | **59.322** | 41.336 | **60.505** | 3.947 | **20.73** |
| **`VisionPipeline.update()` (7-Match Sustained Soak, DirectML)** | **716** | **46.039** | **45.695** | **51.226** | **55.949** | 39.304 | **65.643** | 3.129 | **21.72** |
| — Soak First 100 Frames (Cold-to-Steady Check) | 100 | 45.062 | 44.691 | 49.580 | 51.908 | 39.466 | 53.222 | 2.676 | 22.19 |
| — Soak Last 100 Frames (Thermal / Drift Check) | 100 | 48.066 | 47.956 | 52.364 | 56.148 | 42.047 | 62.389 | 2.882 | 20.80 |
| **Isolated `YOLO11sDetector.detect()` (Full w/ Side32, DirectML)** | 169 | **35.088** | 34.721 | 39.189 | 41.417 | 30.385 | 45.693 | 2.351 | **28.50** |
| **Isolated `YOLO11sDetector.detect()` (Full w/ Side32, CPU 4T)** | 169 | **113.491** | 113.033 | 127.831 | 137.115 | 96.669 | 145.439 | 7.900 | **8.81** |
| **Isolated `yolo11s_cr.onnx` `sess.run()` Only (CPU 4T)** | 169 | **98.049** | 98.224 | 106.269 | 108.094 | 85.976 | 118.995 | 5.423 | **10.20** |
| **Isolated `FastHUD.process()` Total (CPU)** | 169 | **10.664** | 10.323 | 13.216 | 14.919 | 9.207 | 15.465 | 1.185 | **93.78** |
| **Isolated `ElixirReader.read()` (CPU)** | 169 | **0.160** | 0.145 | 0.228 | 0.255 | 0.135 | 0.320 | 0.029 | **6,260.12** |
| **Isolated `TowerHPReader.read()` (CPU)** | 169 | **0.472** | 0.430 | 0.738 | 0.841 | 0.257 | 0.957 | 0.117 | **2,116.86** |
| **Isolated `CardReader.read()` (CPU 60x NCC)** | 169 | **10.007** | 9.728 | 12.083 | 14.220 | 8.618 | 15.412 | 1.082 | **99.93** |
| **Isolated `ArenaByteTracker.update()` (CPU)** | 169 | **0.742** | 0.699 | 1.203 | 1.454 | 0.033 | 1.605 | 0.260 | **1,347.64** |
| **Isolated `BoardWarp.screen_to_tile()` (Batch of $N$ boxes)** | 169 | **0.025** | 0.022 | 0.041 | 0.047 | 0.015 | 0.102 | 0.010 | **39,859.43** |
| *Reference: Disk JPEG Decode (`cv2.imread`, excluded above)* | 169 | *3.872* | *3.718* | *4.616* | *6.842* | *3.244* | *11.028* | *0.771* | *258.27* |

#### Per-Match Breakdown of the 716-Frame Sustained Soak (`VERIFIED`)

| Match Folder | Frame Count | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) | FPS |
|---|---|---|---|---|---|---|---|
| `match_20261122_230243` | 110 | 44.734 | 44.506 | 49.417 | 51.804 | 53.222 | 22.35 |
| `match_20261123_005509` | 1 | 39.653 | 39.653 | 39.653 | 39.653 | 39.653 | 25.22 |
| `match_20261123_005514` | 164 | 45.111 | 44.849 | 49.432 | 53.889 | 56.331 | 22.17 |
| `match_20261123_005933` | 169 | 46.264 | 46.016 | 50.826 | 54.030 | 61.189 | 21.61 |
| `match_20261123_065614` | 162 | 46.441 | 46.168 | 52.826 | 58.000 | 65.643 | 21.53 |
| `match_20261123_102022` | 4 | 44.176 | 43.066 | 48.628 | 49.386 | 49.575 | 22.64 |
| `match_20261123_102038` | 106 | 47.986 | 47.617 | 52.302 | 55.974 | 62.389 | 20.84 |
| **All 7 Matches Combined** | **716** | **46.039** | **45.695** | **51.226** | **55.949** | **65.643** | **21.72** |

#### DirectML vs. CPU Parity Scrutinized (`VISION_BENCHMARKS.md:54` -> `FAILED` on Bit-Exactness, `VERIFIED` on Functional Equivalence)
- **Speedup:** End-to-end `YOLO11sDetector.detect()` achieves **`3.23x` speedup** (`113.49 ms` CPU -> `35.09 ms` DirectML), matching the reported `3.22x` ratio; pure ONNX graph inference (`sess.run`) achieves **`4.70x` speedup** (`98.05 ms` CPU -> `20.87 ms` DirectML).
- **Numerical Parity (169 frames decoded; 17 sampled raw `[1, 271, 8400]` tensors):**
  - Detection count mismatches across 169 frames: **`0 / 169` (`0.00%`)**
  - Maximum raw FP32 output tensor absolute difference: **`0.006042`** (coordinate channels `0..3`), **`1.2755e-5`** (class score channels `4..270`)
  - Maximum post-NMS bounding box pixel coordinate difference: **`0.000183 px`**
  - Maximum post-NMS confidence difference: **`4.053e-6`**
  - **Conclusion:** `VISION_BENCHMARKS.md:54` falsely reported `0.000000` ("bit-level numerical equivalence"). RX 580 GCN 4.0 DirectML shaders and Ryzen AVX2 FP32 FMA instructions exhibit normal IEEE-754 non-associative rounding (`~1.8e-4 px`), which has zero practical impact on tile mapping (`< 0.00001` tiles) but refutes the literal bit-exact claim.

---

### 3.3 Sub-Step `perf_counter_ns` Profiling: Resolving the `42.45 ms` vs. `48.62 ms` Gap (`VERIFIED`)

In `VISION_BENCHMARKS.md` Section 2, summing the five bolded primary subsystem means (`32.07 + 0.145 + 0.426 + 9.375 + 0.434`) yields **`42.450 ms`**, leaving **`6.17 ms` (`12.7%` of `48.62 ms`)** unexplained (or **`3.99 ms`** unexplained even after adding `Side32` `2.10 ms` + `Coordinate Warp` `0.080 ms` = `44.630 ms`, despite `Side32` and `Warp` already running *inside* `YOLO11sDetector.detect()`!).

Instrumenting all **17 internal sub-steps** of `VisionPipeline.update()` with `time.perf_counter_ns()` across all 169 frames of `match_20261123_005933` accounts for 100% of pipeline time:

| Stage ID | Sub-Step inside `VisionPipeline.update()` | Code Location | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) | % of Pipeline |
|---|---|---|---|---|---|---|---|---|
| `0` | Frame metadata math + initial `arena_crop` view | `pipeline.py:55-68` | `0.006` | `0.006` | `0.008` | `0.010` | `0.011` | `0.01%` |
| `1a` | Duplicate `arena_crop` + `hand_crop` slicing in `FastHUD` | `hud.py:367-377` | `0.135` | `0.130` | `0.182` | `0.200` | `0.288` | `0.29%` |
| `1b` | `ElixirReader.read(hand_crop)` (HSV + mask) | `hud.py:101-128` | `0.168` | `0.154` | `0.233` | `0.264` | `0.288` | `0.36%` |
| `1c` | `TowerHPReader.read(arena_crop)` (6x HSV ROIs) | `hud.py:183-237` | `0.475` | `0.441` | `0.682` | `0.821` | `0.891` | `1.03%` |
| `1d` | `CardReader.read(hand_crop)` (5 slots × 12 NCC templates) | `hud.py:285-351` | **`10.017`** | `9.745` | `11.951` | `12.965` | `14.614` | **`21.64%`** |
| `1e` | `ScreenState` heuristic + `TimerReading` math | `hud.py:385-413` | `0.010` | `0.009` | `0.013` | `0.017` | `0.021` | `0.02%` |
| `2a` | `YOLO11sDetector._letterbox` (`553x922 -> 1x3x640x640` FP32) | `detector.py:246-255` | **`2.675`** | `2.638` | `3.064` | `3.528` | `4.502` | **`5.78%`** |
| `2b` | `yolo11s_cr.onnx` `sess.run` (`DmlExecutionProvider` + 9.1 MB D2H copy) | `detector.py:344` | **`20.874`** | `20.645` | `22.809` | `28.722` | `29.399` | **`45.10%`** |
| `2c` | `_decode_predictions` (`8400x267` argmax + 2-pass NMS) | `detector.py:257-298` | **`4.257`** | `4.214` | `4.891` | `5.140` | `5.396` | **`9.20%`** |
| `2d` | `NON_UNIT_LABELS` filtering | `detector.py:351-358` | `0.007` | `0.007` | `0.010` | `0.012` | `0.015` | `0.02%` |
| `2e` | `_classify_sides_batch` (`side_cls_32.onnx` CPU, `N=10..25`, mean `15.37`) | `detector.py:300-329` | **`6.610`** | `6.452` | **`8.886`** | **`10.970`** | **`12.708`** | **`14.28%`** |
| `2f` | `BoardWarp.screen_to_tile` + `DetectedEntity` instantiation | `detector.py:364-390` | `0.079` | `0.074` | `0.123` | `0.139` | `0.180` | `0.17%` |
| `3a` | `ArenaByteTracker.update` (3-stage cost matrix + greedy match) | `tracker.py:177-257` | **`0.866`** | `0.838` | `1.522` | `1.767` | `1.853` | **`1.87%`** |
| `3b` | `TrackedEntity.to_entity_state()` tuple conversion | `pipeline.py:78` | `0.061` | `0.057` | `0.103` | `0.125` | `0.136` | `0.13%` |
| `4a` | `BeliefTracker.register_opponent_entities` + `update_time` | `pipeline.py:81-85` | `0.016` | `0.015` | `0.024` | `0.031` | `0.033` | `0.03%` |
| `4b` | `PendingActionLedger.active_actions` check | `pipeline.py:88-93,108` | `0.002` | `0.002` | `0.003` | `0.003` | `0.018` | `<0.01%` |
| `4c` | `MatchState` frozen dataclass assembly | `pipeline.py:96-109` | `0.012` | `0.012` | `0.017` | `0.019` | `0.024` | `0.03%` |
| **Total** | **End-to-End Instrumented `VisionPipeline.update()`** | `pipeline.py:53-110` | **`46.287`** | **`46.169`** | **`51.405`** | **`52.768`** | **`58.354`** | **`100.0%`** |

#### Exact Root Causes of the `6.17 ms` Discrepancy
1. **Variable `side_cls_32.onnx` Batch Size & Tower Box Bloat (`+4.51 ms` over reported `2.10 ms`; `+6.61 ms` over `42.45 ms` sum):**
   - `VISION_BENCHMARKS.md` quoted `2.10 ms` for `Side32 Classifier`, which corresponds to ~4–5 unit crops. Across all 169 frames of `match_20261123_005933`, candidate count $N$ fed to `_classify_sides_batch` ranges from **`10` to `25` (`mean = 15.37`, `median = 15.0`, `P95 = 20.0`)** because **6 to 10 static towers and `tower-bar` detections (`king-tower`, `queen-tower`, `tower-bar`) are never filtered out before `side_cls_32.onnx`**! Cropping, resizing, transposing, and running ONNX CPU inference on 15.4 crops/frame consumes **`6.610 ms` mean** and spikes to **`12.708 ms`** during mid-game pushes (`frames[80..109]`, explaining the `51.45 ms` mean / `77.10 ms` max in crowded combat).
2. **CPU Tensor Allocation & Decode Overhead around DirectML (`6.93 ms` inside `detector.detect`):**
   - Pure DirectML GPU execution (`2b_det_yolo_ort_run_dml`) takes only **`20.874 ms`**, but CPU-side `_letterbox` (`2.675 ms`, which allocates two temporary `4.9 MB` float32 arrays in `detector.py:254`) and CPU-side `_decode_predictions` (`4.257 ms`, running `np.argmax` across `8400 × 267 = 2,242,800` floats) add **`6.932 ms`** of purely sequential single-threaded Python/NumPy work.
3. **`CardReader` Sequential CPU Bottleneck (`10.017 ms` vs `9.375 ms`, `+0.64 ms`):**
   - `FastHUD` runs **sequentially on the main thread** before `detector.detect()` (`pipeline.py:71-74` — contrary to the parallel CPU||GPU diagram in `PERFORMANCE_FEASIBILITY.md:106-114`!). Executing 60 `cv2.matchTemplate` calls per frame adds `10.02 ms` directly onto the critical path.
4. **`ArenaByteTracker` + `EntityState` Overhead (`0.927 ms` vs `0.434 ms`, `+0.49 ms`):**
   - Because static towers and `tower-bar` detections are passed into `ArenaByteTracker`, the Python nested loop in `_compute_cost_matrix` (`tracker.py:115-130`) evaluates $15 \times 15 = 225$ pairs per frame (`0.866 ms` + `0.061 ms` `to_entity_state()`).
5. **Redundant `arena_crop` Slicing (`0.135 ms`):**
   - `VisionPipeline.update()` (`pipeline.py:68`) computes `arena_crop`, and `FastHUD.process()` (`hud.py:373`) recomputes the identical `arena_crop` view instead of sharing it.

---

### 3.4 Host RSS & GPU VRAM / DirectML Footprint Audit (`842 MB` & `24.8 MB` Claims `FAILED`)

Memory was sampled via 64-bit Win32 `GetProcessMemoryInfo` (`WorkingSetSize`, `PeakWorkingSetSize`, `PrivateUsage`) and Windows GPU Performance Counters (`\GPU Process Memory(pid_<PID>*)\Dedicated Usage`, `\GPU Process Memory(pid_<PID>*)\Shared Usage`, `\GPU Adapter Memory(*)\Dedicated Usage`):

| Lifecycle Checkpoint | Host RSS (MiB / MB) | Host Private Commit (MiB) | Process Dedicated VRAM (MiB / MB) | Process Shared GPU (MiB) | RX 580 Adapter Total Dedicated VRAM (MiB) |
|---|---|---|---|---|---|
| `0_empty_python_interpreter` | `30.04 MiB` (`31.50 MB`) | `373.84 MiB` | `0.00 MiB` (`0.00 MB`) | `0.00 MiB` | `1,639.54 MiB` |
| `1_post_imports_cv2_ort_numpy` | `48.03 MiB` (`50.36 MB`) | `385.31 MiB` | `0.00 MiB` (`0.00 MB`) | `0.00 MiB` | `1,639.54 MiB` |
| `2_post_pipeline_dml_init` | `172.79 MiB` (`181.18 MB`) | `542.84 MiB` | **`44.59 MiB` (`46.76 MB`)** | `40.88 MiB` | `1,684.08 MiB` (`+44.54 MiB`) |
| `3_post_5frame_dml_warmup` | `203.86 MiB` (`213.77 MB`) | `726.41 MiB` | **`197.00 MiB` (`206.57 MB`)** | `62.69 MiB` | `1,837.48 MiB` (`+197.94 MiB`) |
| `4_post_169frame_full_match` | **`212.16 MiB` (`222.46 MB`)** | `734.71 MiB` | **`197.00 MiB` (`206.57 MB`)** | `62.69 MiB` | `1,837.57 MiB` |
| `5_post_716frame_sustained_soak` | *Peak `234.10 MiB`* | *`~735 MiB`* | **`197.00 MiB` (`206.57 MB`)** | `62.69 MiB` | `1,849.46 MiB` |

#### Key Memory Audit Conclusions
1. **GPU Dedicated VRAM (`842 MB` in `VISION_BENCHMARKS.md:63` -> `FAILED` as Measured Claim):**
   - Exact process Dedicated VRAM is **`206,565,376` bytes (`197.00 MiB` / `206.57 MB`)**, plus **`62.69 MiB`** Shared GPU memory (**`259.69 MiB`** total GPU footprint), corroborated independently by the RX 580 adapter-wide delta (`+197.94 MiB`).
   - Across 716 consecutive real frames, Dedicated VRAM remained bit-for-bit constant at **`206,565,376` bytes (`0` bytes leaked)** thanks to `dso.enable_mem_pattern = False` and `ORT_SEQUENTIAL` (`detector.py:213-214`).
   - The `842 MB` figure in `VISION_BENCHMARKS.md` was **not empirically measured** from `VisionPipeline`; it mirrors pre-implementation architectural estimates (`800–900 MB` / `858 MB` in `PERFORMANCE_FEASIBILITY.md:22,170-171`). Operationally, true VRAM usage (`197 MiB`) leaves **`97.6%` headroom** on the 8 GB RX 580.
2. **Host RSS (`218 MB` in `VISION_BENCHMARKS.md:64` -> `VERIFIED`):**
   - Measured Working Set RSS after 169 frames is **`212.16 MiB` (`222.46 MB` decimal)** (Peak `234.10 MiB`), matching the reported `218 MB` within 2%. Note, however, that Windows Private Commit (`PagefileUsage`) reaches **`734.71 MiB`** due to ONNX Runtime + DirectML CPU staging heaps.
3. **`AtomicTripleBuffer` Footprint (`24.8 MB` in `VISION_BENCHMARKS.md:66` -> `FAILED`):**
   - One `576 × 1280 × 3` `uint8` BGR frame = `2,211,840` bytes (`2.109 MiB` / `2.212 MB`).
   - Before the first consumer `get_latest_frame()`, only 2 slots (`write` and `ready`) are populated = **`4,423,680` bytes (`4.219 MiB` / `4.424 MB`)**.
   - Once all 3 slots are populated = **`6,635,520` bytes (`6.328 MiB` / `6.636 MB`)** — **3.74x smaller** than the claimed `24.8 MB` (even at `1080×1920×3`, 3 slots equal `18.662 MB`, whereas `24.88 MB` equals *four* `1080×1920×3` frames).

---

### 3.5 Irregular Capture Pacing, Jitter & Stall Stress Tests (`PARTIALLY VERIFIED` / Critical Bug Found)

Executed via `scratch/repro_perf/audit_f_g_capture_pacing.py` (`audit_fg_capture_results.json`):

| Pacing Regime | Producer Rate | Consumer Period | `max_age` (ms) | Polls | Published | `consumed` Metric | **Unique Consumed** | **Duplicate Re-Reads** | Dropped | Stale / `None` | `age_ms` Mean / P95 / Max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **R1: Nominal Live Match** | 30 FPS (`RecordedMatchSource`) | `50.0 ms` (20 Hz) | `200` | 60 | 92 | 60 | **60** | **0 (`0.0%`)** | 31 | 0 / 0 | `16.7 / 32.0 / 32.0 ms` |
| **R2: Fast Consumer** | 30 FPS (`RecordedMatchSource`) | `10.0 ms` (100 Hz) | `200` | 143 | 47 | 143 | **45** | **98 (`68.5%`)** | 1 | 0 / 0 | `17.5 / 32.0 / 47.0 ms` |
| **R3: 120 FPS Burst** | 120 FPS (`RecordedMatchSource`) | `50.0 ms` (20 Hz) | `100` | 40 | 236 | 40 | **40** | **0 (`0.0%`)** | 195 | 0 / 0 | `4.7 / 16.0 / 16.0 ms` |
| **R4a: Jitter `[2..175ms]`** | Random `[2,8,20,35,75,125,175]ms` | `48.6 ms` (~20.6 Hz) | `100` | 51 | 42 | 39 | **25** | **14 (`35.9%`)** | 17 | 12 / 12 | `40.2 / 93.0 / 94.0 ms` |
| **R4b: Jitter `[2..175ms]`** | Random `[2,8,20,35,75,125,175]ms` | `48.6 ms` (~20.6 Hz) | `200` | 51 | 42 | 51 | **26** | **25 (`49.0%`)** | 16 | 0 / 0 | `63.0 / 140.5 / 172.0 ms` |
| **R5: 350ms Stall + 6f Burst** | 5f@20ms -> **350ms stall** -> 6f@2ms | `30.0 ms` | `100` | 18 | 16 | 9 | **6** | **3 (`33.3%`)** | 9 | 9 / 9 | Stall: `frame_5` read 4x (`16..94ms`), then 9x `None` (`0.01ms` wait!), then recovers at `frame_12` (`16ms`) |

> [!CAUTION]
> **Critical Defect Proven in `AtomicTripleBuffer.get_latest_frame()` (`aegiscr/capture/triple_buffer.py:126-146`):**
> ```python
> if not self._has_new_ready and self._slots[self._ready_slot_idx] is None:
>     self._frame_available.wait(timeout=timeout_s)
> if self._has_new_ready:
>     self._ready_slot_idx, self._read_slot_idx = self._read_slot_idx, self._ready_slot_idx
>     self._has_new_ready = False
> frame = self._slots[self._read_slot_idx]
> ```
> Once 3 frames have been published, **every slot in `self._slots` holds an old `RawFrame` reference (none is `None`)**. Whenever the producer is momentarily slower than the consumer (jitter > 48 ms, emulator hitch, or `ScrcpyStreamBridge` stall):
> 1. `self._slots[self._ready_slot_idx] is None` evaluates to **`False`**, so **`_frame_available.wait(timeout=timeout_s)` is completely skipped (`wait_ms = 0.01 ms`)**!
> 2. `_has_new_ready` is `False`, so `self._slots[self._read_slot_idx]` **returns the exact same already-consumed `RawFrame` (`frame_id`) again and again** until `frame.age_ms > allowed_age` (`100 ms` or `200 ms`), inflating `metrics.consumed_frames`, wasting full 48 ms GPU DirectML passes on identical pixels, and feeding duplicate `capture_timestamp_s` (`dt = 0 -> dt_s = 0.005 s` minimum clamp in `ArenaByteTracker`, amplifying any 1-pixel jitter by `200x` in velocity!).
> 3. Once `frame.age_ms > allowed_age`, `get_latest_frame(timeout_s=0.1)` still skips `wait()` and **returns `None` in `0.01 ms`**, turning any standard `while running: frame = src.get_latest_frame(timeout_s=0.1); if frame is None: continue` loop into a **100% single-core CPU spin-lock (~100,000 iterations/s)** for the entire duration of a stream stall!

---

## 4. AUDIT G — Live Capture Readiness (`ScrcpyStreamBridge` & Host Environment)

### 4.1 Code-Level Proof: `ScrcpyStreamBridge` Is an Unimplemented Stub (`FAILED`)

Complete source of `ScrcpyStreamBridge` (`aegiscr/capture/source.py:77-107`, 31 lines total):
```python
class ScrcpyStreamBridge(FrameSource):
    """Decoupled bridge that ingests raw bytes from a scrcpy H.264 stream process."""
    ...
    def start(self) -> None:
        # Decoupled interface: connects to scrcpy pipe in live deployment
        self._running = True

    def stop(self) -> None:
        self._running = False
        self.buffer.clear()
```

| Live Capture Capability | Required for Production | Implemented in `ScrcpyStreamBridge`? | Evidence | Status |
|---|---|---|---|---|
| `scrcpy` / `adb` subprocess management | Yes | **No** (`0` references to `subprocess`, `Popen`, `socket`, `adb`, or `CaptureConfig.scrcpy_path`) | `source.py:77-107` | **`FAILED`** |
| H.264 stream demuxing & frame decoding | Yes | **No** (`PyAV` / `av` is `NOT_INSTALLED` in `.venv`; no `ffmpeg` pipe or `mss`/`win32gui` fallback wired) | `source.py:77-107`, `.venv` check | **`FAILED`** |
| Frame publishing into `AtomicTripleBuffer` | Yes | **No** (`self.buffer.publish_frame` is never called anywhere in `ScrcpyStreamBridge`) | `published_frames == 0`, `get_latest_frame()` returns `None` after `50.34 ms` | **`FAILED`** |
| Stream interruption / reconnect recovery | Yes | **No** (`VisionPipeline.update(None)` raises `AttributeError: 'NoneType' object has no attribute 'metadata'`) | Refutes `VISION_KNOWN_ISSUES.md:26` | **`FAILED`** |
| Pipeline-level stale frame rejection | Yes | **No** (`VisionPipeline.update()` ignores `frame.is_stale()`; `5,000.0 ms`-old frame accepted as `IN_MATCH`) | `pipeline.py:53-110`, `audit_fg_capture_results.json` | **`FAILED`** |
| Dynamic resolution / aspect / rotation safety | Yes | **No** (see Section 4.3 empirical resolution matrix below) | `hud.py:49-56`, `detector.py:370` | **`FAILED`** |

---

### 4.2 Read-Only Host Capture Environment State (`PARTIALLY VERIFIED`)

Probed strictly via read-only CLI checks (`scrcpy --version`, `adb devices -l`, `Where.exe ffmpeg`, Python module imports — zero ADB input/tap commands issued):
- **`scrcpy` CLI:** **`VERIFIED` Installed** — `scrcpy 4.1` (`C:\Users\Renan\AppData\Local\Microsoft\WinGet\Packages\Genymobile.scrcpy_Microsoft.Winget.Source_8wekyb3d8bbwe\scrcpy-win64-v4.1\scrcpy.exe`, compiled with `SDL 3.4.12`, `libavcodec 62.28.102`).
- **`adb` CLI:** **`VERIFIED` Installed** — Google Platform-Tools `adb.exe` + bundled `scrcpy` `adb.exe`.
- **Connected Android / Emulator Devices (`adb devices -l`):** **`UNKNOWN` / Offline** — `List of devices attached` is currently **empty (`0` devices attached)**. Live emulator capture latency (`15–20 ms` budget in `PERFORMANCE_FEASIBILITY.md:138`) is therefore **`UNKNOWN` (Unverified on AegisCR)**.
- **Host Decoding / Capture Libraries:**
  - `ffmpeg.exe` (`ffmpeg-9.0.2-full_build` and `C:\Users\Renan\.raea\bin\ffmpeg.exe`): **Installed on PATH**.
  - `av` (`PyAV`, cited in `PERFORMANCE_FEASIBILITY.md:138`): **`NOT_INSTALLED`** in `Referencias\RoyaleBot\.venv`.
  - `mss 10.2.0` and `win32gui`: **Installed** in `Referencias\RoyaleBot\.venv`, `dxcam`: **`NOT_INSTALLED`**.

---

### 4.3 Empirical Resolution & Orientation Sensitivity Audit (`FAILED`)

Note a critical configuration mismatch: `CaptureConfig` (`aegiscr/config.py:19-20`) and `ScrcpyStreamBridge` (`source.py:84-85`) both default to **`720x1280` (1.78 aspect)**, and `VISION_BENCHMARKS.md:6` explicitly claims support for **`576x1280` and `1080x1920`**. Feeding the exact same real match frame (`frames[90]`, where all 6 towers are standing!) at four resolutions into `VisionPipeline.update()` proved catastrophic resolution fragility:

| Input Resolution (W×H) | Aspect ($H/W$) | `towers` Count | Princess Towers Falsely Marked `DESTROYED` (`hp=0`) | Recognized Hand (`SLOT_0..3`) | Entities Detected | Root Cause |
|---|---|---|---|---|---|---|
| **`576×1280`** (MuMu Native) | `2.22` | `6` | `0/4` destroyed (but Ally L/R misread at `305` & `153 HP`!) | `['MUSKETEER', 'FIREBALL', 'GIANT', 'CANNON']` | `20` | `FIXED_TOWER_ROIS` (`hud.py:49-56`) calibrated for `576×896`, crop is `553×922`. |
| **`720×1280`** (`CaptureConfig` Default!) | `1.78` | `6` | **`3/4` falsely `DESTROYED`** (Enemy L, Enemy R, Ally R = `0 HP`) | `['MUSKETEER', 'FIREBALL', 'GIANT', 'GIANT']` | `19` | `SPLIT_BBOX_178` yields `691×1024` crop; absolute pixel ROIs sample empty grass! |
| **`1080×1920`** (Claimed Supported!) | `1.78` | `6` | **`3/4` falsely `DESTROYED`** (Enemy L, Ally L, Ally R = `0 HP`) | `['MUSKETEER', 'FIREBALL', 'GIANT', 'GIANT']` | `19` | `1036×1536` crop; `own_king` ROI `(218, 848, 355, 868)` samples the river! |
| **`1280×720`** (Landscape Flip) | `0.56` | **`3` (Broken!)** | Enemy L/R `0 HP`; **all 3 Ally towers omitted from tuple!** | `['MUSKETEER', 'FIREBALL', 'GIANT', 'GIANT']` | **`0`** | Crop height `576 < y1=698, 848` -> `crop.size == 0` -> `continue` (`hud.py:189-190`), while `screen_state` still reports `IN_MATCH`! |

---

## 5. Prioritized Remediation Requirements Before Phase 4 Sign-Off

| Priority | ID | Component | Defect Summary | Required Fix |
|---|---|---|---|---|
| **P0 (Blocker)** | `CAP-01` | `aegiscr/capture/source.py:77-107` | `ScrcpyStreamBridge` is a 31-line no-op stub (`published_frames == 0`). | Implement real `scrcpy` raw H.264 / `ffmpeg` pipe or `Win32PrintWindow`/`mss` capture worker thread with automatic reconnect backoff and clean process teardown. |
| **P0 (Blocker)** | `CAP-02` | `aegiscr/capture/triple_buffer.py:126-146` | `get_latest_frame()` skips `wait()` once 3 slots are non-`None`, returning duplicate `frame_id`s and busy-spinning on stale frames. | Gate wait on `if not self._has_new_ready: self._frame_available.wait(timeout=timeout_s)` and track `_last_consumed_frame_id` (or require `_has_new_ready` / explicit `allow_reuse=False`) so duplicate frames are never re-processed as new ticks. |
| **P0 (Blocker)** | `VIS-PIPE-01` | `aegiscr/vision/pipeline.py:53-110` | `VisionPipeline.update()` crashes on `None` and accepts arbitrarily stale (`5,000 ms`) frames. | Guard `frame is None` and `frame.is_stale(max_age_ms)` at `VisionPipeline.update()` entry, returning a fail-closed `ScreenState.UNKNOWN` state without advancing tracker velocities or corrupting belief elixir. |
| **P0 (Blocker)** | `VIS-HUD-01` | `aegiscr/vision/hud.py:49-56, 250-253` | Hardcoded `c:\Users\Renan\...` template paths + hardcoded `576×896` pixel `FIXED_TOWER_ROIS` break portability and corrupt `720×1280` / `1080×1920` towers. | Vendor/configure relative asset paths with fail-loud startup validation, and convert `FIXED_TOWER_ROIS` to normalized `[0.0..1.0]` ratios (or resize `arena_crop` to canonical `576×896` before ROI slicing). |
| **P1 (High)** | `VIS-DET-01` | `aegiscr/vision/detector.py:350-371` | `BoardWarp` double-crop projects towers to negative tiles (`y = -8.12`), and passing `TOWER_LABELS` into `side_cls_32.onnx` adds `+3–4 ms/frame` while misclassifying ally towers as `ENEMY`. | Calibrate `BoardWarp` directly for `arena_crop` coordinates (`0..1`) and exclude `TOWER_LABELS` / `*-bar` labels from `_classify_sides_batch` and `ArenaByteTracker`. |
| **P1 (High)** | `PKG-01` | `pyproject.toml`, `tests/test_phase3_*.py` | `opencv-python` & `onnxruntime` missing from core dependencies; test paths depend on CWD; class-scoped fixtures emit 4 Pytest 10 deprecation warnings; loose test bounds hide bugs. | Declare `opencv-python` and `onnxruntime` in core dependencies, resolve test fixtures via `Path(__file__).resolve().parents[1]`, fix `@classmethod` / module-scoped fixtures, and tighten test assertions to `TilePoint.is_valid()` and exact ground-truth labels/HP. |

---

## 6. Reproducible Verification Commands

All measurements in this report can be reproduced non-destructively from `C:\Users\Renan\IA-Clash`:

```powershell
# 1. Baseline 53-test suite verification
& "c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe" -m pytest -v --tb=short

# 2. Audit A: External asset SHA256s, Phase 3 assertion scrutiny, wrong-CWD & absent-Referencias isolation
& "c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe" "C:\Users\Renan\.gemini\antigravity\brain\6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8\scratch\repro_perf\audit_a_repro_check.py"

# 3. Audit F: 169-frame & 716-frame sustained DirectML/CPU benchmarks, 17-stage perf_counter_ns profiler & GPU VRAM counters
& "c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe" "C:\Users\Renan\.gemini\antigravity\brain\6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8\scratch\repro_perf\audit_f_latency_vram_bench.py"

# 4. Audit F & G: Capture jitter/stall/burst stress, duplicate-read proof, ScrcpyStreamBridge stub & resolution tests
& "c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe" "C:\Users\Renan\.gemini\antigravity\brain\6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8\scratch\repro_perf\audit_f_g_capture_pacing.py"
```
