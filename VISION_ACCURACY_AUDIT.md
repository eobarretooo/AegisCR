# AegisCR Phase 3 — Independent Detector Reliability & Vision Accuracy Audit

**Document ID:** `AUDIT-VISION-DET-001`  
**Author:** `detector-auditor` (Audit Domain B — Detector Reliability)  
**Date:** 2026-11-27  
**Audited Codebase Targets:**  
- [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py) (`YOLO11sDetector`, `DetectedEntity`, `YOLO_LABEL_TO_CANONICAL`)  
- [geometry.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/geometry.py) (`BoardWarp`, `TilePoint`)  
- [primitives.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/primitives.py) (`CanonicalCardID`, `EntityKind`, `Team`)  
- [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py) (`VisionPipeline.update`)  
- [hud.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py) (`SPLIT_BBOX_222`, `SPLIT_BBOX_178`)  
**Audited Prior Documentation:** [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md), [DATASET_STATUS.md](file:///C:/Users/Renan/IA-Clash/DATASET_STATUS.md), [VISION_KNOWN_ISSUES.md](file:///C:/Users/Renan/IA-Clash/VISION_KNOWN_ISSUES.md)  
**Reproducibility Scripts:**  
- [audit_models_and_warp.py](file:///C:/Users/Renan/.gemini/antigravity/brain/6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8/scratch/detector/audit_models_and_warp.py)  
- [audit_live_matches.py](file:///C:/Users/Renan/.gemini/antigravity/brain/6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8/scratch/detector/audit_live_matches.py)  
- [dump_25_frames_preds.py](file:///C:/Users/Renan/.gemini/antigravity/brain/6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8/scratch/detector/dump_25_frames_preds.py)  
- [score_manual_gt_25frames.py](file:///C:/Users/Renan/.gemini/antigravity/brain/6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8/scratch/detector/score_manual_gt_25frames.py)

---

## Executive Verdict: **REPROVADO / NOT PRODUCTION-READY (CRITICAL DEFECTS VERIFIED)**

While the underlying ONNX neural weights (`yolo11s_cr.onnx` + `side_cls_32.onnx`) execute deterministically with tight DirectML-vs-CPU numerical parity (`max |Δscore| = 0.000035`, `0` label/entity mismatches across 145 multi-match frames), the **AegisCR Phase 3 integration wrapper ([detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py) + [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py) + [geometry.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/geometry.py)) contains four release-blocking architectural defects**, and **prior Phase 3 evaluation documents contain multiple falsified or unimplemented claims**:

1. **[CRITICAL — VERIFIED] Double-Cropped `BoardWarp` Coordinate Projection (`-3.9` to `-11.1` Tiles Error):** [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L67-L68) crops the full screen by `SPLIT_BBOX_222["arena"] = (0.020, 0.028, 0.960, 0.720)`, and [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L370) passes the already-cropped dimensions `(w, h)` into [BoardWarp.screen_to_tile()](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/geometry.py#L62-L74), which **applies full-screen margin ratios `(0.035..0.965, 0.080..0.780)` a second time**. On `576×1280`, the river (`y = 16.0`) projects to `y = 12.06` (`-3.94` tiles against calibrated arena grid; `-5.88` tiles against `BoardWarp.tile_to_screen`), Ally Princess Towers (`y = 6.5`) project to `y = +0.40` (`-6.10` tiles), and the Ally King Tower (`y = 2.5`) projects **off-board to `y = -4.50` (`-7.00` tiles; `-11.12` tiles self-contradiction)**. Existing tests ([test_phase3_detector.py](file:///C:/Users/Renan/IA-Clash/tests/test_phase3_detector.py#L69-L70)) masked this bug by relaxing bounds to `-5.0 <= y <= 35.0`.
2. **[CRITICAL — VERIFIED] Tower & Tower-Bar Entity Pollution + 96% Ally Tower Team Inversion:** Unlike [RoyaleBot/vision.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/vision.py#L852-L853) (which assigns tower side geometrically via `cy >= 448.0` and excludes towers/bars from dynamic troop lists), [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L361-L389) emits all 7 `TOWER_LABELS` (including HUD rectangles `tower-bar` and `king-tower-bar`) as `DetectedEntity(kind=TOWER, card_id=UNKNOWN, hp_fraction=1.0)` and feeds them into `side_cls_32.onnx` — a CNN that **explicitly excluded all tower and bar classes during training** ([train_yolo11_colab.ipynb](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/train_yolo11_colab.ipynb#L243-L248)). Across all 716 recorded frames, **98.7% (`698/707`) of Ally `king-tower`**, **93.5% (`839/897`) of Ally `queen-tower`**, and **58.7% (`519/884`) of Ally `tower-bar`** detections are misclassified as **`Team.ENEMY`**.
3. **[HIGH — VERIFIED] Severe Class-Mapping Truncation (`49 / 267` Mapped; `14 / 46` `CanonicalCardID` Unreachable):** Only **49 of 267** YOLO classes (`18.35%`) resolve to a non-`UNKNOWN` `CanonicalCardID` (and 2 of those 49 are UI/particle leaks: `ice-spirit-evolution-symbol -> ICE_SPIRIT` and `tesla-evolution-shock -> TESLA` via `.split("-evolution")[0]`). **14 of the 46 cards defined in `CanonicalCardID` (`30.4%`)** — including `GOLEM`, `MEGA_MINION`, `GOBLIN_BARREL`, `DART_GOBLIN`, `GUARDS`, `POISON`, `LIGHTNING`, `ROCKET`, `TORNADO`, `FLYING_MACHINE`, `ELITE_BARBARIANS`, `WALL_BREAKERS`, and `SKELETON_BARREL` — are **completely missing from `YOLO_LABEL_TO_CANONICAL`** despite existing in `yolo11s_cr.names.json`. Furthermore, `-hero` suffixes (18 classes) are not stripped, 46 dummy `pad_0..pad_belong` classes and projectiles (`axe`, `bomb`, `goblin-ball`) are not in `NON_UNIT_LABELS`, and spells like `graveyard` and `rage` are missing from `SPELL_LABELS` (emitted as `EntityKind.TROOP`). Across 716 live frames, **35.07% (`1,106 / 3,154`)** of non-tower detections collapse to `CanonicalCardID.UNKNOWN`.
4. **[HIGH — VERIFIED] Falsified / Phantom Mitigations & Inaccurate Metrics in Prior Docs:** Both the `R <= 28 px` Princess Tower archer filter around `(121, 274)` / `(476, 274)` ([DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L58-L59), [VISION_KNOWN_ISSUES.md](file:///C:/Users/Renan/IA-Clash/VISION_KNOWN_ISSUES.md#L16) `VIS-004`) and the static rubble grounding check ([DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L62-L63)) **do not exist anywhere in `aegiscr/`**. Moreover, visual inspection of Frame 30 (`0031.51.jpg`) in `match_20261123_005933` proves that the unit cited in `DETECTION_EVALUATION.md` as a validated `giant -> CanonicalCardID.GIANT` detection is actually an **Enemy Baby Dragon breathing fire** misclassified by YOLO as `giant`.

---

## Evidence Classification Legend

- **VERIFIED:** Directly proven via source code inspection, deterministic script execution, SHA-256 verification, or manual pixel-level visual inspection of recorded frames.
- **FAILED:** Claim in documentation or contract is contradicted by actual source code or empirical measurement.
- **PARTIALLY VERIFIED:** Mechanism partially exists or metric holds only for a restricted subset while failing stated generality.
- **HYPOTHESIS:** Technically grounded inference consistent with observed evidence, pending controlled ablation.
- **UNKNOWN:** Ground-truth data or external training artifacts do not exist in the local workspace and cannot be verified locally.

---

## 1. Claim-by-Claim Audit of Prior Vision Documentation vs. Actual Code

| Source Document | Claimed Behavior / Metric | Audit Status | Empirical & Code Evidence |
|---|---|---|---|
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L14) | Mean Inference Confidence (Troops) = `0.762` across 169 frames of `match_20261123_005933` | **FAILED** | Actual measured mean confidence across all 169 frames of `match_20261123_005933` is **`0.6619`** (`n = 799` `EntityKind.TROOP` detections) and **`0.7101`** across all non-tower detections (`n = 1,006`: `799` troops, `167` buildings at `0.9156`, `40` spells at `0.8157`). |
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L15) | Mean Inference Confidence (Towers) = `0.965` | **PARTIALLY VERIFIED** | Actual mean across all `n = 1,591` `EntityKind.TOWER` detections in `match_20261123_005933` is **`0.9525`** (dragged down by `tower-bar` HUD boxes at `0.92–0.95`, which `detector.py` lumps into `EntityKind.TOWER`; tower structures alone average `~0.965`, but `98%` of Ally towers have wrong team `ENEMY`). |
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L16) | False Positive Rate (HUD props & border decor) = `0.00%` | **FAILED** | Decorative sword-in-ground prop hallucinated as `skeleton` (`0094.90.jpg`, `conf=0.317`); `"INIMIGO"` crown banner hallucinated as `tesla-evolution` (`match_20261123_065614/0056.50.jpg`, `conf=0.479`); Royal Chef Left Princess Tower turret hallucinated as `flying-machine` in **38 / 106 frames** (`35.8%`) of `match_20261123_102038` (`conf=0.301..0.703`). |
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L17) | Class Mapping Accuracy to `CanonicalCardID` = `100%` for all covered meta archetypes | **FAILED** | `14 / 46` `CanonicalCardID` enums (`GOLEM`, `MEGA_MINION`, `GOBLIN_BARREL`, `DART_GOBLIN`, `GUARDS`, `POISON`, `LIGHTNING`, `ROCKET`, `TORNADO`, `FLYING_MACHINE`, `ELITE_BARBARIANS`, `WALL_BREAKERS`, `SKELETON_BARREL`, `GOBLIN_GANG`) have **zero mapping** in `YOLO_LABEL_TO_CANONICAL` ([detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L84-L124)). Across 716 recorded frames, `35.07%` of non-tower detections emit `CanonicalCardID.UNKNOWN`. |
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L30-L35) | Frame 30 (`0031.51.jpg`): `giant -> GIANT (0.59, ENEMY)` + 2 `skeleton` = `"Enemy push spotted instantly"` | **FAILED** | Direct visual inspection of [0031.51.jpg](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/0031.51.jpg) proves **no Giant exists in this Splashyard match**: the detection at `(314.7, 536.9, 416.5, 639.5)` is an **Enemy Baby Dragon breathing fire** misclassified as `giant` (`0.587`). The doc also omits `tombstone` (`0.936`), a 3rd `skeleton` (`0.361`), and a missed Ally Ice Golem on the right edge. |
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L37-L44) | Frame 90 (`0094.90.jpg`): `"Enemy Skeleton swarm (4 units) (conf: 0.70..0.77, Team.ENEMY)"` | **FAILED** | Only **2** skeletons in Frame 90 are `Team.ENEMY` (`0.770`, `0.735`). On the left bridge, 3 Ally Skeletons produce **4** `Team.ALLY` boxes (`0.843, 0.740, 0.695` + duplicate FP `0.452`), plus a **5th `Team.ALLY` skeleton FP (`0.317`) on the decorative arena sword** at `(389.0, 627.0)`. |
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L47-L51) | Frame 120 (`0126.74.jpg`): `hog-rider` at `tile: (1.9, 14.0)` (`Team.ALLY`) | **PARTIALLY VERIFIED / FAILED** | `hog-rider` (`0.786`, `ALLY`) is detected, but in [0126.74.jpg](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/0126.74.jpg) the Hog Rider has **already crossed the river onto the enemy half (`y_true ≈ 17.8`)**. Reporting `tile=(1.88, 14.04)` (`y < 16.0`, ally half) is a **`-3.8` tile projection error** from the double-crop bug, which was then hardcoded into [test_phase3_pipeline.py](file:///C:/Users/Renan/IA-Clash/tests/test_phase3_pipeline.py#L94-L101). |
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L58-L59) & [VISION_KNOWN_ISSUES.md](file:///C:/Users/Renan/IA-Clash/VISION_KNOWN_ISSUES.md#L16) (`VIS-004`) | Princess Tower roof archers suppressed within Euclidean radius `R <= 28 px` around `(121, 274)` and `(476, 274)` | **FAILED (PHANTOM MITIGATION)** | **Zero such code exists in [aegiscr/vision/detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py).** That heuristic existed only in legacy `CpuLightYOLO._is_static_fp` ([Referencias/RoyaleBot/vision.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/vision.py#L553-L557)) for Hasty-CR's YOLOv8 model and was never ported to `Yolo11CpuDetector` or `aegiscr`. |
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L60-L61) | Top HUD corners gated out when `x1 > 0.68W, y2 < 0.13H` or `x2 < 0.48W, y2 < 0.09H` | **VERIFIED** | Present verbatim in [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L293) (ported from `390/576, 120/896` and `280/576, 80/896` in [RoyaleBot/vision.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/vision.py#L813)). However, see §3.1 for top-corner blind-spot side effects. |
| [DETECTION_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/DETECTION_EVALUATION.md#L62-L63) | Destroyed tower rubble filtered via `"static tile grounding check"` | **FAILED (PHANTOM MITIGATION)** | **Zero rubble grounding check exists anywhere in `aegiscr/`.** Destroyed Ally Left Princess Tower rubble is falsely detected as a standing `queen-tower` (`EntityKind.TOWER`, `Team.ENEMY`) in 7 frames of `match_20261123_102038` (`conf=0.309..0.688`) and in `match_20261123_005514/0166.16.jpg` (`conf=0.406`). |
| [VISION_KNOWN_ISSUES.md](file:///C:/Users/Renan/IA-Clash/VISION_KNOWN_ISSUES.md#L18) (`VIS-006`) | `BoardWarp` perspective calibration accounts for non-linear vertical screen-to-tile compression at `y >= 30` | **FAILED** | [BoardWarp](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/geometry.py#L40-L74) is a **purely linear affine scaling** (`tile_x = norm_x * 18`, `tile_y = (1 - norm_y) * 32`) with zero perspective homography or non-linear vertical calibration, compounded by double-cropping. |
| [DATASET_STATUS.md](file:///C:/Users/Renan/IA-Clash/DATASET_STATUS.md#L13-L15) | File sizes, tensor shapes, and class counts of `yolo11s_cr.onnx`, `side_cls_32.onnx`, `yolo11s_cr.names.json` | **VERIFIED** | Exact byte counts (`38,345,349 B`, `1,151,901 B`, `5,800 B`), tensor shapes (`(1,3,640,640) -> (1,271,8400)` and `(batch,3,32,32) -> (batch,2)`), and `267` classes verified on disk. |
| [DATASET_STATUS.md](file:///C:/Users/Renan/IA-Clash/DATASET_STATUS.md#L21-L25) | Dataset provenance (`SudhishNeel/clash-royale-detection`, synthetic, KataCR) & training recipe (`100 epochs, SGD`) | **PARTIALLY VERIFIED** | Actual `yolo11_v3` recipe in [tools_make_yolo_v3_nb.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/tools_make_yolo_v3_nb.py) + [colab_fix_v3_kata_base.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/colab_fix_v3_kata_base.py) fine-tuned **30 epochs** (`patience=10`, `fliplr=0.5`, `mosaic=1.0`, `close_mosaic=5`) from v1 (`wty-yy/Clash-Royale-Detection-Dataset` KataCR 5,551 train / 1,388 val real frames ×2 weight) + `SudhishNeel/clash-royale-detection` & `ReyRiordan` synthetic frames filtered to **new non-KataCR classes only**, with v1 pseudo-labeling UI/tower boxes (`conf=0.5`). |

---

## 2. Model Provenance, Tensor Specifications & Class-Mapping Audit

### 2.1 Cryptographic & ONNX Graph Provenance (`VERIFIED`)

Inspected via [audit_models_and_warp.py](file:///C:/Users/Renan/.gemini/antigravity/brain/6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8/scratch/detector/audit_models_and_warp.py) on `Referencias/RoyaleBot/runs/yolo11_v3/` and cross-checked against `yolo11_vision/` (v1) and `yolo11_v2/`:

| Asset | Exact Bytes | SHA-256 Digest | ONNX IR / Opset | Producer / Export Metadata | Input Tensor | Output Tensor |
|---|---:|---|---|---|---|---|
| `yolo11_v3/yolo11s_cr.onnx` | `38,345,349` | `f7e174eefb434840d45f49e0d87bccfc32fd2eac352f56ae2b4213e463fe5d71` | IR v8 / `ai.onnx` opset `17` | `pytorch 2.14.1` · `Ultralytics 8.4.216` · `2026-11-23T12:53:30Z` · `nms=False, dynamic=False, simplify=True` | `images`: `[1, 3, 640, 640]` (`float32`) | `output0`: `[1, 271, 8400]` (`float32`) |
| `yolo11_v3/side_cls_32.onnx` | `1,151,901` | `32cd06d03c1d060325b06cde8ffe06889dd92460c623f9eaf8f61edb00eff73c` | IR v8 / `ai.onnx` opset `17` | `pytorch 2.14.1` (`train_yolo11_colab.ipynb` Cell 4, 3-block Conv-BN-ReLU CNN) | `crops`: `["batch", 3, 32, 32]` (`float32`) | `logits`: `["batch", 2]` (`float32`) |
| `yolo11_v3/yolo11s_cr.names.json` | `5,800` | `7e5f2bbaf6133fe50ea4b2a0f5edf2850af8efcef9034df68e9aabbb47c7fd0c` | JSON (`UTF-8`) | 267 keys (`"0"`..`"266"`) | N/A | N/A |
| `yolo11_v3/side_cls_32.meta.json` | `58` | `ec12b89bed89ec68bb48671b62b37a71f164c0ad2527a1a6f20a84b8b4d2d32c` | JSON (`UTF-8`) | `{"crop": 32, "pad_scale": 1.25, "val_acc": 0.9765}` | N/A | N/A |

**Lineage Cross-Check (`VERIFIED` & `UNKNOWN`):**
- `side_cls_32.onnx` in `yolo11_v3` has the **exact same SHA-256 (`32cd06d0...`)** as `yolo11_vision/side_cls_32.onnx` (v1) and `yolo11_v2/side_cls_32.onnx`. It was trained once on KataCR (`wty-yy/Clash-Royale-Detection-Dataset`, `25,324` train / `6,245` val unit crops, achieving `97.65%` KataCR val accuracy per [ENGINEERING_LOG.md](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/docs/ENGINEERING_LOG.md#L124-L125)) and never fine-tuned on 2025/2026 Evolutions, Heroes, or MuMu 2026 skins.
- While v1 (`yolo11_vision/yolo11s_cr.onnx`, `38,241,557 B`, SHA-256 `e09603d5...`, 201 classes) recorded KataCR validation metrics (`P=0.941, R=0.889, mAP50=0.940, mAP50-95=0.728`) in `ENGINEERING_LOG.md`, **the validation/test mAP of `yolo11_v3/yolo11s_cr.onnx` from Colab Cell 9 was never logged locally** (explicitly noted in [ROYALEBOT_ARCHITECTURE_AND_PERFORMANCE_AUDIT.md](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/ROYALEBOT_ARCHITECTURE_AND_PERFORMANCE_AUDIT.md#L188)) and is therefore **`UNKNOWN`** (additionally, `colab_fix_v3_kata_base.py:37-41` copied KataCR `val` into `test`, making Colab Cell 9's test split identical to the model-selection validation split).

### 2.2 Complete 267-Class Accounting vs. `YOLO_LABEL_TO_CANONICAL` & `CanonicalCardID` (`VERIFIED`)

Exhaustive programmatic audit of all 267 entries in `yolo11s_cr.names.json` against [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L84-L180) and [primitives.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/primitives.py#L67-L122):

| Category in `yolo11s_cr.names.json` (267 Total) | Class Count | `%` of 267 | Runtime Behavior in `YOLO11sDetector.detect()` | Defect / Audit Status |
|---|---:|---:|---|---|
| Filtered `NON_UNIT_LABELS` (`clock`, `dirt`, `elixir`, `bar`, `emote`, `text`, `skeleton-king-bar`) | **7** | `2.62%` | Dropped before side classification ([detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L353-L354)) | Dropping `bar` prevents reading unit HP (`hp_fraction=1.0` hardcoded); 3 keys in `NON_UNIT_LABELS` (`blood`, `ruins`, `background`) do not exist in v3. |
| Direct base card match in `YOLO_LABEL_TO_CANONICAL` | **31** | `11.61%` | Mapped to valid `CanonicalCardID` | 8 plural/alias keys in `YOLO_LABEL_TO_CANONICAL` (`skeletons`, `log`, `archers`, `goblins`, `spear-goblins`, `barbarians`, `minions`, `minion-horde`) are **dead keys** absent from v3's 267 classes. |
| Valid `-evolution` suffix match via `label.split("-evolution")[0]` | **16** | `5.99%` | Mapped to base `CanonicalCardID` | Works for 16 evolutions whose base card is in `YOLO_LABEL_TO_CANONICAL`, but fails for 23 other evolutions (e.g. `witch-evolution`, `firecracker-evolution`, `goblin-barrel-evolution`, `wall-breaker-evolution`). |
| **Buggy UI/Effect leak via `.split("-evolution")[0]`** (`tesla-evolution-shock`, `ice-spirit-evolution-symbol`) | **2** | `0.75%` | **Falsely mapped to `TESLA` (`BUILDING`) and `ICE_SPIRIT` (`TROOP`)!** | **DEFECT (`detector.py:373`):** `.split("-evolution")[0]` strips `-evolution-shock` and `-evolution-symbol` into real unit labels instead of filtering UI symbols/shockwaves! |
| `TOWER_LABELS` (`king-tower`, `queen-tower`, `cannoneer-tower`, `dagger-duchess-tower`, `tower-bar`, `king-tower-bar`, `dagger-duchess-tower-bar`) | **7** | `2.62%` | Emitted as `EntityKind.TOWER`, `card_id=UNKNOWN`, `is_uncertain=True` | **CRITICAL DEFECT:** Includes 3 HUD bar classes (`*-bar`) as `TOWER` entities and feeds all 7 into `side_cls_32.onnx` (~96% Ally tower inversion to `ENEMY`). |
| **Cards PRESENT in `CanonicalCardID` enum but MISSING from `YOLO_LABEL_TO_CANONICAL`** (13 base + 5 evo + 13 `-hero` variants) | **31** | `11.61%` | Silently degraded to `CanonicalCardID.UNKNOWN` (`is_uncertain=True`) | **HIGH DEFECT:** `CanonicalCardID` already defines `DART_GOBLIN`, `ELITE_BARBARIANS`, `FLYING_MACHINE`, `GOBLIN_BARREL`, `GOLEM`, `GUARDS`, `LIGHTNING`, `MEGA_MINION`, `POISON`, `ROCKET`, `SKELETON_BARREL`, `TORNADO`, `WALL_BREAKERS` (plus `GOBLIN_GANG` which has no distinct YOLO sprite), yet `detector.py` omits all 14 (`30.4%` of the enum) and never strips `-hero` (`knight-hero`, `musketeer-hero`, `ice-golem-hero`, `ice-wizard-hero`, etc.)! |
| Other real Clash Royale troops, buildings & spells absent from both `CanonicalCardID` and `YOLO_LABEL_TO_CANONICAL` | **117** | `43.82%` | Emitted as `CanonicalCardID.UNKNOWN` (`is_uncertain=True`) | Covers staple meta cards observed constantly in recorded matches: `witch`, `graveyard`, `firecracker`, `executioner`, `mega-knight`, `ram-rider`, `bomb-tower`, `elixir-golem-{big,mid,small}`, `electro-giant`, `royal-ghost`, `royal-recruit`, `golden-knight`, `prince`, `dark-prince`, `bandit`, `miner`, `lumberjack`, `bowler`, `x-bow`, `mortar`, `rage`, `void`, etc. |
| Unfiltered projectiles, UI badges & skill icons (`axe`, `bomb`, `goblin-ball`, `bar-level`, `selected`, `evolution-symbol`, `mirror`, `skeleton-king-skill`) | **10** | `3.75%` | **Emitted as `EntityKind.TROOP` (`card_id=UNKNOWN`)!** | **DEFECT:** `EntityKind.PROJECTILE` ([primitives.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/primitives.py#L55)) is **never returned anywhere in `detector.py`**. Executioner's flying `axe` was observed in `match_20261123_005514` (`5×`, `conf=0.832`) becoming an `800 HP` tracked `TROOP`. |
| Dummy KataCR padding classes (`pad_0` .. `pad_44`, `pad_belong`) | **46** | `17.23%` | Not in `NON_UNIT_LABELS`; would emit `TROOP`/`UNKNOWN` if ever >= `conf` | Inherited from KataCR class-index padding (`221..266`); [yolo11_unit_detector.py](file:///C:/Users/Renan/IA-Clash/Referencias/ClashRoyaleBuildABot/clashroyalebuildabot/detectors/yolo11_unit_detector.py#L136) explicitly rejects `label.startswith("pad_")`, whereas `aegiscr/vision/detector.py` does not. |

**Additional `EntityKind` Misclassification (`VERIFIED`):**
[detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L154-L167) defines `SPELL_LABELS` with only 12 strings (including dead keys `"log"` and `"snowball"`, whereas v3's class is `"giant-snowball"`), omitting `graveyard`, `rage`, `goblin-barrel`, `barbarian-barrel`, `royal-delivery`, `clone`, `void`, `vines`, and `goblin-curse`. Consequently, in `match_20261123_005933` and `match_20261123_065614`, every detected **`graveyard` (`17×`) and `rage` (`18×`) spell vortex is emitted as `EntityKind.TROOP`**, which `ArenaByteTracker` converts into an `800 HP` ground troop and `BeliefTracker` registers as a troop body! Similarly, `BUILDING_LABELS` ([detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L140-L152)) omits `goblin-cage`, `goblin-drill`, `party-hut`, `rocket-silo`, and `barbarian-launcher`.

### 2.3 Local Ground-Truth Dataset Search & Minimum Annotation Protocol

**Workspace Search Result (`VERIFIED`):**
A full recursive scan of `C:\Users\Renan\IA-Clash` for YOLO `.txt` label directories, COCO `.json` annotations, and `data.yaml` manifests found only two `labels/` directories:
1. `Referencias/ClashRoyaleBuildABot/debug/labels/` — **0 files** (empty).
2. `Referencias/RoyaleBot/runs/mumu_dataset/` — **2,000 `.jpg` images + 2,000 `.txt` label files** (`mumu_1795743535840_0000` .. `mumu_..._1999`). Code inspection of [yolo11_unit_detector.py](file:///C:/Users/Renan/IA-Clash/Referencias/ClashRoyaleBuildABot/clashroyalebuildabot/detectors/yolo11_unit_detector.py#L459-L478) proves these 2,000 `.txt` files are **unverified self-generated pseudo-labels** dumped directly from `yolo11s_cr.onnx` predictions whenever `len(parsed) >= 3` or `0.35 <= conf <= 0.55` (intended for `train_yolo11_v4_mumu_colab.ipynb` domain adaptation). They cannot be used as ground truth without circularity.

> **Conclusion:** **ZERO human-annotated ground-truth validation datasets exist locally in the workspace.**

#### Concrete Minimum Ground-Truth Annotation Protocol (Phase Gate Requirement)
Before claiming any production `mAP50`, `Recall`, or `Side-Accuracy` SLA for AegisCR, the project must curate a versioned, human-verified benchmark at `datasets/aegiscr_val_v1/`:
1. **Stratified Frame Corpus (`N >= 300` frames across `>= 15` distinct matches, strictly match-disjoint from any v4 fine-tuning set):**
   - `>= 150` frames at `576×1280` (`2.22` MuMu native) and `>= 150` frames at `1080×1920` / `720×1280` (`1.78` aspect ratio).
   - Minimum stratum quotas: `>= 40` empty/opening/tower-skin frames (including Royal Chef, Cannoneer, Dagger Duchess, and 2026 seasonal skins), `>= 80` dense swarm/bridge-clutter frames (`>= 6` overlapping units), `>= 60` Evolution + Hero frames (`*-evolution`, `*-hero`), `>= 60` active spell/particle occlusion frames (`Graveyard`, `Poison`, `Fireball`, `Rage`, `"x2"` / `"30s"` / `"INIMIGO"` banners), and `>= 60` destroyed-tower rubble + damaged King-bar frames.
2. **Annotation Schema (COCO JSON + Auxiliary CR Attributes):**
   - Tight pixel bounding box `[x1, y1, x2, y2]` on the **full native screenshot** (so crop & warp calibration are tested end-to-end, not bypassed).
   - Ground-contact foot keypoint `(foot_x_px, foot_y_px)` and manually verified tile coordinate `(tile_x, tile_y)` via arena grid intersections (`0..18 × 0..32`).
   - Exact `yolo267_class_id`, `canonical_card_id` (after expanding `CanonicalCardID` to full 2026 catalog), `entity_kind` (`TROOP`, `BUILDING`, `SPELL`, `PROJECTILE`, `TOWER`, `HUD_BAR`), `team` (`ALLY=0`, `ENEMY=1`), `is_deploying` (clock visible), and `hp_bar_visible` (`bool`).
3. **Quality Control & Acceptance Gates:**
   - Dual-pass human verification on 100% of frames (zero unreviewed model pre-labels accepted without box/class/side check); inter-annotator IoU agreement `>= 0.85` on non-swarm troops.
   - Mandatory automated CI release gates on `aegiscr_val_v1`: Troop/Building `mAP50 >= 0.90`, Swarm Recall `>= 0.80`, Non-Deck + Own-Deck Side Accuracy `>= 0.97`, Crown Tower Side Accuracy `= 1.000`, Stationary Skin/Prop False Positive Rate `<= 0.01` FP/frame, and Tile Projection RMSE `<= 0.35` tiles across both `2.22` and `1.78` aspect ratios.

---

## 3. Deep Algorithmic Audit of `YOLO11sDetector`

### 3.1 `_letterbox`, Aspect Distortion, `_decode_predictions` & Two-Pass NMS (`VERIFIED`)

1. **Unused `ARENA_CANONICAL_WH` & `-6.6%` Aspect Squeeze:**
   - [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L21-L22) defines `DEFAULT_ARENA_CROP_REL = (0.020, 0.028, 0.960, 0.720)` and `ARENA_CANONICAL_WH = (576, 896)`, **neither of which is referenced anywhere in the codebase**.
   - In [RoyaleBot/vision.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/vision.py#L87-L96), `_crop_rel` resized the cropped arena to `(576, 896)` (`w/h = 0.6429`) before `_letterbox(640)` (`scale = 640/896 = 0.7143`, `nw = 411, nh = 640, px = 114, py = 0`).
   - In [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L68), a `576×1280` frame is sliced to raw `(553, 922)` (`w/h = 0.5998`), giving `_letterbox(640)` `scale = 640/922 = 0.6941`, `nw = 384, nh = 640, px = 128, py = 0` — horizontally compressing all sprites by `384 / 411 = 0.934` (`-6.6%`) relative to the KataCR `(576, 896)` training geometry (across 60 frames of `match_20261123_005933`, raw `553×922` yielded `225` non-tower detections vs `224` on `576×896`, minor for detection count, **catastrophic for `hud.py`'s hardcoded `576×896` `FIXED_TOWER_ROIS`**, which `hud-auditor` covers).
2. **Coordinate Un-Letterboxing & Top-HUD Corner Filter ([detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L275-L294)):**
   - Box un-letterboxing `(xyxy - (px, py)) / scale` clipped to `[0, target_w - 1] × [0, target_h - 1]` is algebraically exact for recovering pixel coordinates in `arena_crop`.
   - Line 293 drops any box where `(x1 > 0.68 * target_w and y2 < 0.13 * target_h)` or `(x2 < 0.48 * target_w and y2 < 0.09 * target_h)`. On `553×922`, `0.13 * 922 = 119.9 px` (`y_tile >= 29.5` for `x_tile >= 12.2`). Any small troop/spell (`Goblin Barrel`, `Princess`, `Skeletons`, `Miner`) deployed in the top-right pocket behind the Enemy Right Princess / right of Enemy King whose bottom edge `y2 < 120 px` is **unconditionally discarded**, while mid-screen banners (`"INIMIGO"` crown banner at `y = 365`, `"30 Segundos Restantes"`, `"Fim da partida!"`) are completely untouched (`tesla-evolution` FP at `conf=0.479` in `0056.50.jpg`).
3. **Two-Pass NMS Suppression of Densely Stacked Troops ([detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L282-L284)):**
   - Pass 1 runs class-aware NMS at `iou_thres = 0.60` (`xyxy + clss[:, None] * 4096.0`, safe since `max(xyxy) < 4096` up to 4K resolution).
   - Pass 2 runs **class-agnostic cross-class NMS at `iou_thres = 0.55`** (`self.iou`). While intended to prevent a single sprite from emitting both `ice-wizard` (`0.670`) and `ice-wizard-hero` (`0.483`, `IoU = 0.981` in Frame 134), **it also suppresses genuine stacked troops of different classes when one walks over/behind another**:
     - Across the 169 frames of `match_20261123_005933`, Pass 2 suppressed **26 detections** that survived Pass 1, including `ice-spirit` (`0.310`) overlapping `ice-golem` (`0.312`, `IoU = 0.643` in Frame 130 — a classic Hog 2.6 pig-push/kite stack!), `ice-wizard` (`0.309`) overlapping `ice-spirit` (`0.405`, `IoU = 0.778` in Frame 50), and `skeleton` (`0.510`) overlapping `skeleton` (`0.574`, `IoU = 0.565` in Frame 37, because Pass 2 tightens same-class IoU from `0.60` down to `0.55`, making Pass 1's `0.60` threshold redundant for `IoU in (0.55, 0.60]`).
     - Conversely, when one large troop emits two shifted boxes with `IoU < 0.55` (e.g., `mega-knight` `0.807` + `0.392` in `0054.06.jpg`, or `witch-evolution` `0.341` + `cannon-evolution` `0.425` in `0102.99.jpg`), both boxes survive and create duplicate ghost tracks.

### 3.2 `TOWER_LABELS` Handling vs. `RoyaleBot/vision.py:852` (`FAILED — CRITICAL`)

Comparing [aegiscr/vision/detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L350-L390) against [Referencias/RoyaleBot/vision.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/vision.py#L850-L876) and [Referencias/RoyaleBot/bridge.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/bridge.py#L510-L530):
- **In RoyaleBot:**
  1. `Yolo11CpuDetector.detect` (`vision.py:852-853`) **never sends `TOWER_LABELS` to `side_cls_32.onnx`**; it assigns `bel = 0 if cy >= 448.0 else 1` deterministically by board half.
  2. `RoyaleGymBridge.build_obs` (`bridge.py:510, 517-530`) **skips all `"tower"` and `"bar"` YOLO detections** when building dynamic arena entities, populating the 6 crown towers exclusively from deterministic engine templates + `FIXED_TOWER_BARS` HP readings.
- **In AegisCR (`detector.py` + `pipeline.py`):**
  1. Neither `king-tower`, `queen-tower`, `cannoneer-tower`, `dagger-duchess-tower` **nor the HUD HP-bar boxes `tower-bar`, `king-tower-bar`, `dagger-duchess-tower-bar`** are in `NON_UNIT_LABELS`. All 7 are kept in `candidates`, assigned `kind = EntityKind.TOWER` and `card_id = CanonicalCardID.UNKNOWN` (`is_uncertain = True`), and **passed into `_classify_sides_batch` (`side_cls_32.onnx`)**.
  2. In [train_yolo11_colab.ipynb](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/train_yolo11_colab.ipynb#L243-L248), `side_cls_32.onnx` was trained with `EXCLUDE = {'king-tower', 'queen-tower', 'tower-bar', 'king-tower-bar', 'cannoneer-tower', 'dagger-duchess-tower', 'dagger-duchess-tower-bar', ...}`. The CNN has **zero training exposure to towers or tower bars**.
  3. Measured across **all 716 recorded frames** (`7` match directories):

| `raw_label` (`EntityKind.TOWER`) | True Board Half | Predicted `Team.ALLY` | Predicted `Team.ENEMY` | Error Rate |
|---|---|---:|---:|---:|
| `king-tower` | **ALLY Half** (`cy >= H/2`) | `9` | **`698`** | **`98.73%` inverted to ENEMY** |
| `queen-tower` | **ALLY Half** (`cy >= H/2`) | `58` | **`839`** | **`93.53%` inverted to ENEMY** |
| `tower-bar` (HUD rectangle!) | **ALLY Half** (`cy >= H/2`) | `365` | **`519`** | **`58.71%` inverted to ENEMY** (+100% HUD bar leak) |
| `king-tower-bar` (HUD rectangle!) | **ALLY Half** (`cy >= H/2`) | `388` | `8` | `2.02%` inverted (+100% HUD bar leak at `y = -8.12`) |
| `king-tower` | **ENEMY Half** (`cy < H/2`) | `4` | `714` | `0.56%` inverted |
| `queen-tower` | **ENEMY Half** (`cy < H/2`) | `0` | `1,425` | `0.00%` inverted |
| `cannoneer-tower` | **ENEMY Half** (`cy < H/2`) | `0` | `4` | `0.00%` inverted |
| `tower-bar` (HUD rectangle!) | **ENEMY Half** (`cy < H/2`) | `32` | `1,398` | `2.24%` inverted (+100% HUD bar leak) |

  4. Downstream consequence: Every single tick, `MatchState.entities` is polluted with **8 to 12 bogus `EntityKind.TOWER` entities** (`hp=800, max_hp=800, card_id=UNKNOWN`), contradicting `MatchState.towers` (`hp=3052/4824`) and placing permanent fake `Team.ENEMY` entities at `y = -4.06` and `y = +0.36` on the player's own side!

### 3.3 `_classify_sides_batch`, Missing `own_deck` / HSV Safeguards, `hp_fraction=1.0`, and DirectML Parity (`VERIFIED`)

1. **Omission of `own_deck` Prior & HSV Blue-Badge Override:**
   - In [RoyaleBot/vision.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/vision.py#L864-L875), `side_cls_32.onnx` is **only queried for mirror-possible cards present in `own_deck_cards`**; any card absent from the player's 8-card deck is deterministically `Team.ENEMY` (`100%` accuracy on non-mirror opponent units!). Additionally, [yolo11_unit_detector.py](file:///C:/Users/Renan/IA-Clash/Referencias/ClashRoyaleBuildABot/clashroyalebuildabot/detectors/yolo11_unit_detector.py#L525-L538) overrides `side_cls_32` false-enemy flips when a blue HP/level badge sits above an own-deck unit, and [RoyaleBot/bridge.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/bridge.py#L48-L100) smooths per-frame blinks via `SideTracker` (`±4` vote cap).
   - `aegiscr/vision/detector.py` omits **all three safeguards**, running raw frame-by-frame `side_cls_32.onnx` on every detection. In our `N=25` verified sample, raw `side_cls_32` suffered **9 team flips across 110 localized units (`8.18%` error rate; `91.82%` accuracy)** — e.g., flipping our own Ally `ice-golem` (`conf=0.601`) to `Team.ENEMY` in `0046.51.jpg`, our own Ally `the-log` (`conf=0.686`) to `Team.ENEMY` in `0162.88.jpg`, and Enemy `skeleton` (`conf=0.813`) and `royal-ghost` (`conf=0.540`) to `Team.ALLY`. Because `ArenaByteTracker` ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L119-L120)) sets `cost = 999.0` on mismatched teams, a single-frame `side_cls_32` blink spawns a **duplicate track on the opposite team**!
2. **`hp_fraction = 1.0` Hardcoded & Missing Ground-Foot Offset:**
   - [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L388) hardcodes `hp_fraction=1.0` on **every `DetectedEntity`** (and drops `"bar"` via `NON_UNIT_LABELS` at line 170, never reading troop/building HP bars, unlike `RoyaleBot/bridge.py:566-576`). `ArenaByteTracker.to_entity_state()` ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L92-L101)) then assigns **every entity `hp=800, max_hp=800`** regardless of whether it is a `1 HP` Skeleton or a `5,000 HP` Golem at `5%` health!
   - [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L366-L370) projects bbox center `(int(cx), int(cy))` instead of ground contact feet `cy + 0.25 * (y2 - y1)` ([RoyaleBot/bridge.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/bridge.py#L45,L537)). For tall ground units (`Giant`, `Pekka`, `Mega Knight`, `Golem` with `bh ≈ 80–110 px`), projecting torso center instead of feet shifts `y` upward by `+20..28 px` (`+0.8..1.2` tiles toward the enemy backline).
3. **DirectML vs. CPU Numerical Parity on Real Frames (`VERIFIED`):**
   - `YOLO11sDetector` (`yolo11s_cr.onnx`) tested on **145 real match frames** (every 5th frame across all 716 frames in `live_frames/`):
     - Active GPU provider: `DmlExecutionProvider` (with `enable_mem_pattern=False` and `ORT_SEQUENTIAL` properly set at [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L213-L214)).
     - Max raw output tensor difference (`[1, 271, 8400]`): **`0.008484` px** (on box center/size channels `0..3` in `[0..640]` pixel scale, i.e. `< 0.0014%` relative error).
     - Max class confidence score difference (`channels 4..270` in `[0..1]`): **`0.000035`**.
     - End-to-end `DetectedEntity` list mismatches (`raw_label`, `team`, `round(conf, 3)`, `round(cx, 1)`, `round(cy, 1)`): **`0 / 145` frames (`100.0%` parity)**.
   - `side_cls_32.onnx` (hardcoded to `CPUExecutionProvider` in [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L234); explicitly tested `DmlExecutionProvider` vs `CPUExecutionProvider` across **827 real unit/tower crops** from 60 frames of `match_20261123_005933`):
     - Max logit difference: **`0.000006`**, label flips: **`0 / 827` (`100.0%` parity)**. Keeping `side_cls_32.onnx` on CPU (`< 0.5 ms` batch inference) is sound engineering on RX 580 Polaris.

### 3.4 CRITICAL `BoardWarp` Double-Crop Coordinate Projection Audit (`FAILED — CRITICAL`)

#### Mathematical Root Cause
1. In [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L64-L68), the full frame `(W, H)` is cropped to `arena_crop` using `(ax, ay, aw, ah)` from [hud.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L26-L34):
   - For `r = H / W >= 2.0` (`576×1280`): `SPLIT_BBOX_222["arena"] = (0.020, 0.028, 0.960, 0.720)` $\implies x_0 = 11,\; y_0 = 35,\; w_c = 553,\; h_c = 922$.
   - For `r = H / W < 2.0` (`1080×1920`): `SPLIT_BBOX_178["arena"] = (0.020, 0.015, 0.960, 0.800)` $\implies x_0 = 21,\; y_0 = 28,\; w_c = 1037,\; h_c = 1536$.
2. In [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L342,L370), `detect(arena_bgr)` reads `h, w = arena_bgr.shape[:2]` (`w = w_c, h = h_c`) and calls:
   ```python
   tile_point = self.warp.screen_to_tile(int(cx), int(cy), screen_w=w, screen_h=h)
   ```
3. However, [BoardWarp](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/geometry.py#L40-L74) is parameterized for **full-screen coordinates** (`left_x_ratio = 0.035, right_x_ratio = 0.965, top_y_ratio = 0.080, bottom_y_ratio = 0.780`). Passing already-cropped `(cx, cy)` and `(w_c, h_c)` applies the full-screen crop offsets and `0.70` height shrink **a second time**:
   $$\hat{y}_{\text{tile}} = 32 \cdot \left(1 - \frac{\lfloor cy_{\text{crop}} \rfloor - 0.080\,h_c}{0.700\,h_c}\right)$$
   Because `SPLIT_BBOX` already removed the bottom `25.2%` (`2.22`) or `18.5%` (`1.78`) hand HUD, `BoardWarp` treats the bottom `22%` of `arena_crop` (`y_crop > 0.78 * h_c`, where the Ally Princess Towers and Ally King Tower actually sit!) as **below `y = 0`**, compressing `0.70 * h_c = 645.4 px` instead of the true `792.2 px` playable grid height (`576×1280`)!

#### Quantified Landmark Projection Errors (`VERIFIED` via [audit_models_and_warp.py](file:///C:/Users/Renan/.gemini/antigravity/brain/6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8/scratch/detector/audit_models_and_warp.py))

We quantify two distinct error regimes:
- **Regime A (Internal Round-Trip Contradiction — Action Dispatch vs. Detection):** An agent dispatches `ActionCommand` at `(tx, ty)` mapped to full-screen tap via `BoardWarp.tile_to_screen(tx, ty, W, H)`; the spawned troop appears at that exact pixel `(fs_px - x0, fs_py - y0)` inside `arena_crop`, and `detector.py` projects it back via `BoardWarp.screen_to_tile(..., cw, ch)`. (Note: `PendingActionLedger` uses `confirmation_radius_tiles = 3.0`, so **every allied play at `y <= 21` on `576×1280` or `y <= 19` on `1080×1920` fails visual confirmation unless matched by a wrong entity!**)
- **Regime B (True Visual Ground-Truth Error vs. Calibrated MuMu Grid):** True landmark pixel positions from RoyaleBot's empirically calibrated `ARENA_GRID_XYXY = (0.0, 77.5, 576.0, 848.0)` inside `576×896` ([RoyaleBot/vision.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/vision.py#L43), verified `< 2 px` against real tower centers in `match_20261123_005933`!).

##### Table 3.4A — `576×1280` (MuMu 2.22 Native, `arena_crop = 553×922`, `offset = (11, 35)`)

| Arena Landmark | True Tile `(x, y)` | Regime B True Crop `(cx, cy)` | Detector Output `TilePoint` (Regime B) | Regime B Error `(Δx, Δy)` & `‖e‖` | Regime A Round-Trip `TilePoint` | Regime A Round-Trip Error `(Δx, Δy)` & `‖e‖` |
|---|---|---|---|---|---|---|
| **Ally Backline** | `(9.0, 0.0)` | `(276.5, 872.6)` | `(8.98, -7.58)` | `(-0.02, -7.58)` · **`7.58` tiles** | `(9.02, -12.09)` | `(+0.02, -12.09)` · **`12.09` tiles** |
| **Ally King Tower** | `(9.0, 2.5)` | `(276.5, 810.7)` | `(8.98, -4.50)` | `(-0.02, -7.00)` · **`7.00` tiles** | `(9.02, -8.62)` | `(+0.02, -11.12)` · **`11.12` tiles** |
| **Ally Left Princess** | `(3.5, 6.5)` | `(107.5, 711.6)` | `(3.07, 0.40)` | `(-0.43, -6.10)` · **`6.11` tiles** | `(3.28, -3.07)` | `(-0.22, -9.57)` · **`9.57` tiles** |
| **Ally Right Princess** | `(14.5, 6.5)` | `(445.5, 711.6)` | `(14.90, 0.40)` | `(+0.40, -6.10)` · **`6.11` tiles** | `(14.76, -3.07)` | `(+0.26, -9.57)` · **`9.57` tiles** |
| **Left Bridge (River)** | `(3.5, 16.0)` | `(107.5, 476.2)` | `(3.07, 12.06)` | `(-0.43, -3.94)` · **`3.97` tiles** | `(3.28, 10.12)` | `(-0.22, -5.88)` · **`5.88` tiles** |
| **Center River** | `(9.0, 16.0)` | `(276.5, 476.2)` | `(8.98, 12.06)` | `(-0.02, -3.94)` · **`3.94` tiles** | `(9.02, 10.12)` | `(+0.02, -5.88)` · **`5.88` tiles** |
| **Right Bridge (River)** | `(14.5, 16.0)` | `(445.5, 476.2)` | `(14.90, 12.06)` | `(+0.40, -3.94)` · **`3.96` tiles** | `(14.76, 10.12)` | `(+0.26, -5.88)` · **`5.88` tiles** |
| **Enemy Left Princess** | `(3.5, 25.5)` | `(107.5, 240.8)` | `(3.07, 23.76)` | `(-0.43, -1.74)` · **`1.80` tiles** | `(3.28, 23.31)` | `(-0.22, -2.19)` · **`2.20` tiles** |
| **Enemy Right Princess** | `(14.5, 25.5)` | `(445.5, 240.8)` | `(14.90, 23.76)` | `(+0.40, -1.74)` · **`1.79` tiles** | `(14.76, 23.31)` | `(+0.26, -2.19)` · **`2.20` tiles** |
| **Enemy King Tower** | `(9.0, 29.5)` | `(276.5, 141.7)` | `(8.98, 28.67)` | `(-0.02, -0.83)` · **`0.83` tiles** | `(9.02, 28.86)` | `(+0.02, -0.64)` · **`0.64` tiles** |
| **Enemy Backline** | `(9.0, 32.0)` | `(276.5, 79.7)` | `(8.98, 31.74)` | `(-0.02, -0.26)` · **`0.26` tiles** | `(9.02, 32.34)` | `(+0.02, +0.34)` · **`0.34` tiles** |

*(Note: Even full-screen `BoardWarp.tile_to_screen` on `576×1280` is miscalibrated at the ally bottom edge: `bottom_y_ratio = 0.780` maps `y = 0` to `py = 998 px` — inside the blue card/emote border, **90 px below** the true grass backline at `py = 907.6 px`!)*

##### Table 3.4B — `1080×1920` (16:9 `1.78` Fallback, `arena_crop = 1037×1536`, `offset = (21, 28)`)

| Arena Landmark | True Tile `(x, y)` | Regime B Scaled Crop `(cx, cy)` | Detector Output `TilePoint` (Regime B) | Regime B Error `(Δx, Δy)` & `‖e‖` | Regime A Round-Trip `TilePoint` | Regime A Round-Trip Error `(Δx, Δy)` & `‖e‖` |
|---|---|---|---|---|---|---|
| **Ally Backline** | `(9.0, 0.0)` | `(518.5, 1453.7)` | `(8.99, -7.59)` | `(-0.01, -7.59)` · **`7.59` tiles** | `(9.01, -8.09)` | `(+0.01, -8.09)` · **`8.09` tiles** |
| **Ally King Tower** | `(9.0, 2.5)` | `(518.5, 1350.5)` | `(8.99, -4.52)` | `(-0.01, -7.02)` · **`7.02` tiles** | `(9.01, -4.97)` | `(+0.01, -7.47)` · **`7.47` tiles** |
| **Ally Left Princess** | `(3.5, 6.5)` | `(201.6, 1185.4)` | `(3.07, 0.39)` | `(-0.43, -6.11)` · **`6.13` tiles** | `(3.28, 0.03)` | `(-0.22, -6.47)` · **`6.47` tiles** |
| **Ally Right Princess** | `(14.5, 6.5)` | `(835.4, 1185.4)` | `(14.91, 0.39)` | `(+0.41, -6.11)` · **`6.12` tiles** | `(14.74, 0.03)` | `(+0.24, -6.47)` · **`6.47` tiles** |
| **Left Bridge (River)** | `(3.5, 16.0)` | `(201.6, 793.3)` | `(3.07, 12.06)` | `(-0.43, -3.94)` · **`3.97` tiles** | `(3.28, 11.91)` | `(-0.22, -4.09)` · **`4.10` tiles** |
| **Center River** | `(9.0, 16.0)` | `(518.5, 793.3)` | `(8.99, 12.06)` | `(-0.01, -3.94)` · **`3.94` tiles** | `(9.01, 11.91)` | `(+0.01, -4.09)` · **`4.09` tiles** |
| **Right Bridge (River)** | `(14.5, 16.0)` | `(835.4, 793.3)` | `(14.91, 12.06)` | `(+0.41, -3.94)` · **`3.97` tiles** | `(14.74, 11.91)` | `(+0.24, -4.09)` · **`4.10` tiles** |
| **Enemy Left Princess** | `(3.5, 25.5)` | `(201.6, 401.2)` | `(3.07, 23.72)` | `(-0.43, -1.78)` · **`1.83` tiles** | `(3.28, 23.78)` | `(-0.22, -1.72)` · **`1.73` tiles** |
| **Enemy Right Princess** | `(14.5, 25.5)` | `(835.4, 401.2)` | `(14.91, 23.72)` | `(+0.41, -1.78)` · **`1.82` tiles** | `(14.74, 23.78)` | `(+0.24, -1.72)` · **`1.73` tiles** |
| **Enemy King Tower** | `(9.0, 29.5)` | `(518.5, 236.0)` | `(8.99, 28.63)` | `(-0.01, -0.87)` · **`0.87` tiles** | `(9.01, 28.78)` | `(+0.01, -0.72)` · **`0.72` tiles** |

*(Strategic impact: Because `TilePoint.is_ally_side()` checks `y < 16.0`, every enemy troop standing up to `~3.9` tiles past the river on the **enemy's own half** (`y_true in [16.0, 19.9]`) is projected to `y_det in [12.1, 16.0)` — tricking the agent into believing the enemy has already crossed the bridge onto the ally half!)*

---

## 4. Manual Visual Ground-Truth Evaluation on Recorded Live Frames (`N = 25` Frames, `5` Matches)

### 4.1 Evaluation Protocol (`VERIFIED`)

To establish honest, non-circular ground truth, **25 real recorded frames** (`576×1280`) stratified across early, mid, double-elixir, and end-game phases of **5 distinct matches** in `Referencias/RoyaleBot/runs/live_frames/` were visually inspected pixel-by-pixel (full frame) and scored deterministically via [score_manual_gt_25frames.py](file:///C:/Users/Renan/.gemini/antigravity/brain/6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8/scratch/detector/score_manual_gt_25frames.py) against `YOLO11sDetector(prefer_directml=True).detect(arena_crop)`:
- **1-to-1 Spatial Matching:** Greedy bipartite assignment between ground-truth unit centers `(gx, gy)` and predicted non-tower centers `(cx_pixel, cy_pixel)` within Euclidean threshold `<= 65 px` in `553×922` crop coordinates.
- **Three Precision/Recall Tiers Reported:**
  1. **Localization Tier (`TP_loc`):** Visible troop/building/active-spell localized within `<= 65 px` (measures spatial presence detection).
  2. **Raw-Class Tier (`TP_raw`):** Localized AND `raw_label` matches true Clash Royale unit family (accepting base/evo/hero variants of the same card).
  3. **Canonical-Contract Tier (`TP_can`):** Localized AND `DetectedEntity.card_id` (`CanonicalCardID`) is non-`UNKNOWN` and matches the true card (measures usable card-typed output delivered to `MatchState` / `BeliefTracker` / `PendingActionLedger`).

### 4.2 Per-Frame Measured Ground-Truth Table (`N = 25`)

| # | Match Directory | Idx | Frame File | GT Units | Pred Units | `TP_loc` | `TP_raw` | `TP_can` | Unmapped `TP` | Side OK | `FP` | `FN` | Pred Twr Struct / GT | Pred Twr Bars |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `match_20261123_005933` | `0` | `0000.00.jpg` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `6 / 6` | `4` |
| 2 | `match_20261123_005933` | `30` | `0031.51.jpg` | `6` | `5` | `5` | `4` | `4` | `0` | `5` | `0` | `1` | `6 / 6` | `4` |
| 3 | `match_20261123_005933` | `60` | `0063.17.jpg` | `1` | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `1` | `6 / 6` | `4` |
| 4 | `match_20261123_005933` | `90` | `0094.90.jpg` | `9` | `11` | `9` | `9` | `9` | `0` | `9` | `2` | `0` | `6 / 6` | `4` |
| 5 | `match_20261123_005933` | `120` | `0126.74.jpg` | `7` | `8` | `7` | `7` | `7` | `0` | `7` | `1` | `0` | `5 / 5` | `4` |
| 6 | `match_20261123_005933` | `150` | `0158.61.jpg` | `12` | `10` | `9` | `8` | `7` | `1` | `7` | `1` | `3` | `5 / 5` | `4` |
| 7 | `match_20261123_005933` | `165` | `0174.46.jpg` | `14` | `7` | `7` | `6` | `6` | `0` | `6` | `0` | `7` | `4 / 4` | `3` |
| 8 | `match_20261122_230243` | `10` | `0011.48.jpg` | `1` | `1` | `1` | `0` | `0` | `0` | `0` | `0` | `0` | `6 / 6` | `4` |
| 9 | `match_20261122_230243` | `35` | `0039.23.jpg` | `4` | `2` | `2` | `1` | `1` | `1` | `2` | `0` | `2` | `6 / 6` | `4` |
| 10 | `match_20261122_230243` | `65` | `0071.76.jpg` | `3` | `2` | `2` | `0` | `0` | `1` | `2` | `0` | `1` | `5 / 5` | `4` |
| 11 | `match_20261122_230243` | `95` | `0104.47.jpg` | `3` | `2` | `2` | `0` | `0` | `2` | `1` | `0` | `1` | `4 / 4` | `3` |
| 12 | `match_20261123_005514` | `15` | `0016.02.jpg` | `3` | `2` | `2` | `2` | `2` | `0` | `2` | `0` | `1` | `6 / 6` | `4` |
| 13 | `match_20261123_005514` | `50` | `0054.06.jpg` | `5` | `6` | `5` | `3` | `2` | `3` | `4` | `1` | `0` | `6 / 6` | `4` |
| 14 | `match_20261123_005514` | `85` | `0091.65.jpg` | `4` | `4` | `4` | `4` | `4` | `0` | `4` | `0` | `0` | `5 / 5` | `4` |
| 15 | `match_20261123_005514` | `120` | `0129.12.jpg` | `7` | `6` | `6` | `4` | `3` | `2` | `5` | `0` | `1` | `5 / 5` | `4` |
| 16 | `match_20261123_005514` | `155` | `0166.16.jpg` | `6` | `5` | `5` | `4` | `2` | `2` | `5` | `0` | `1` | **`5 / 4`** (FP) | `3` |
| 17 | `match_20261123_065614` | `20` | `0020.52.jpg` | `3` | `3` | `3` | `3` | `3` | `0` | `3` | `0` | `0` | `6 / 6` | `4` |
| 18 | `match_20261123_065614` | `55` | `0056.50.jpg` | `6` | `6` | `4` | `4` | `2` | `2` | `4` | `2` | `2` | `5 / 5` | `4` |
| 19 | `match_20261123_065614` | `95` | `0097.88.jpg` | `5` | `6` | `5` | `5` | `2` | `3` | `5` | `1` | `0` | `5 / 5` | `4` |
| 20 | `match_20261123_065614` | `135` | `0139.16.jpg` | `10` | `5` | `5` | `4` | `2` | `3` | `5` | `0` | `5` | `4 / 4` | `3` |
| 21 | `match_20261123_065614` | `158` | `0162.88.jpg` | `9` | `6` | `5` | `4` | `1` | `4` | `4` | `1` | `4` | `3 / 3` | `2` |
| 22 | `match_20261123_102038` | `15` | `0015.52.jpg` | `6` | `5` | `5` | `4` | `3` | `1` | `5` | `0` | `1` | `6 / 6` | `4` |
| 23 | `match_20261123_102038` | `45` | `0046.51.jpg` | `3` | `3` | `3` | `3` | `3` | `0` | `2` | `0` | `0` | `5 / 5` | `4` |
| 24 | `match_20261123_102038` | `75` | `0077.17.jpg` | `8` | `5` | `5` | `3` | `1` | `2` | `5` | `0` | `3` | `5 / 5` | `4` |
| 25 | `match_20261123_102038` | `100` | `0102.99.jpg` | `13` | `11` | `9` | `8` | `6` | `2` | `9` | `2` | `4` | **`5 / 4`** (FP) | `3` |
| **Σ** | **5 Matches** | **`N=25`** | **Totals** | **`148`** | **`121`** | **`110`** | **`90`** | **`70`** | **`29`** | **`101`** | **`11`** | **`38`** | **`130 / 128`** | **`93`** |

### 4.3 Summary of Measured Metrics on Verified Sample (`N = 25` Frames, `148` GT Units, `128` GT Towers)

| Metric | Measured Value | Exact Fraction | Diagnostic Interpretation |
|---|---:|---:|---|
| **Localization Precision** (Non-Tower) | **`90.91%`** | `110 / 121` | `11` FPs (`0.44` FP/frame): props, banners, Royal Chef turret, projectiles, duplicate swarm boxes. |
| **Localization Recall** (Non-Tower) | **`74.32%`** | `110 / 148` | `38` missed visible units (`25.68%` miss rate), concentrated in swarms, behind-King spawns, and text/banner occlusions. |
| **Localization F1** (Non-Tower) | **`81.78%`** | — | Pure spatial presence detection before class/mapping losses. |
| **Raw-Class Precision** (`yolo11s_cr` label) | **`74.38%`** | `90 / 121` | `20` localized units misclassified by YOLO (`Baby Dragon -> giant`, `Prince -> wizard-evolution`, `Royal Ghost -> skeleton`, etc.). |
| **Raw-Class Recall** (`yolo11s_cr` label) | **`60.81%`** | `90 / 148` | Reflects domain gap on 2026 skins, Champions (`Golden Knight`, `Royal Ghost`), and stacked units. |
| **Raw-Class F1** (`yolo11s_cr` label) | **`66.91%`** | — | Neural classifier ceiling prior to `YOLO_LABEL_TO_CANONICAL`. |
| **Effective `CanonicalCardID` Precision** | **`57.85%`** | `70 / 121` | Drops `-16.53 pp` below raw YOLO precision solely due to `YOLO_LABEL_TO_CANONICAL` & `-hero` truncation! |
| **Effective `CanonicalCardID` Recall** | **`47.30%`** | `70 / 148` | **Fewer than half (`70 / 148`) of true visible arena units reach `MatchState` with their true `CanonicalCardID`!** |
| **Effective `CanonicalCardID` F1** | **`52.04%`** | — | End-to-end typed perception F1 delivered to downstream AegisCR state & policy. |
| **Unmapped-Class Rate** (on Localized TPs) | **`26.36%`** | `29 / 110` | Across all 716 recorded frames: **`35.07%` (`1,106 / 3,154`)** of non-tower detections are `CanonicalCardID.UNKNOWN`. |
| **Unit Side-Classifier Accuracy** (on TPs) | **`91.82%`** | `101 / 110` | `9` ally/enemy flips (`8.18%` flip rate) due to missing `own_deck` lock, HSV badge override, and temporal vote smoothing. |
| **Crown Tower Side-Classifier Accuracy** | **`59.23%`** | `77 / 130` | **Ally Towers: `3.64%` (`2 / 55` correct; `96.36%` inverted to `Team.ENEMY`)**; Enemy Towers: `100.0%` (`75 / 75`). |

### 4.4 Failure-Mode Taxonomy Observed on Real Frames (`VERIFIED`)

1. **False Positives (`11` Non-Tower + `2` Rubble Towers + `93` HUD Tower-Bars in `N = 25`):**
   - *Arena Props & Banners:* Decorative grass sword at `(389.0, 627.0)` detected as Ally `skeleton` (`0094.90.jpg`, `conf=0.317`); `"INIMIGO"` 1-crown HUD banner detected as Enemy `tesla-evolution` (`0056.50.jpg`, `conf=0.479`); Electro Giant's zap-pack radius ring detected as `rage` (`0162.88.jpg`, `conf=0.882`).
   - *2026 Tower-Skin Hallucinations:* Royal Chef Left Princess Tower's pot/turret at `(73.5, 262.5)` detected as Enemy `flying-machine` (`0102.99.jpg`, `conf=0.308`, occurring in **`38 / 106` frames** of `match_20261123_102038` up to `conf=0.703`).
   - *Destroyed Tower Rubble:* Destroyed Ally Left Princess Tower foundation detected as standing `queen-tower` (`0166.16.jpg` `conf=0.406`; `0102.99.jpg` `conf=0.335`).
   - *Projectiles as Troops:* Executioner's boomerang `axe` at `(265.1, 538.3)` emitted as Ally `EntityKind.TROOP` (`0054.06.jpg`, `conf=0.832`).
   - *Duplicate / Ghost Boxes:* Extra `skeleton` / `goblin` / `skeleton-evolution` boxes on bridges/rubble (`0094.90.jpg`, `0126.74.jpg`, `0158.61.jpg`, `0056.50.jpg`, `0097.88.jpg`, `0102.99.jpg`).
2. **Missed Visible Units (`38 / 148 = 25.68%` FN Rate):**
   - *Swarm & Clutter Occlusion (`24` FNs):* Skeletons spawned by Evo Witch (`0077.17.jpg`, `0102.99.jpg`), Graveyard skeletons + Knight on Ally Left Princess (`0158.61.jpg`), Evo Skeletons under purple glow on right bridge (`0056.50.jpg`), and 5-unit pileup in front of Enemy Left Princess (`0139.16.jpg`, missing Ally Hog Rider + Hero Ice Wizard + Valkyrie + 2 Skeletons).
   - *Deploy Text & Mid-Screen Banner Occlusion (`8` FNs):* `"Fim da partida!"` banner (`0174.46.jpg`), `"Espírito de Gelo Nvl. 11"` floating text (`0166.16.jpg`), and Balloon obscuring Witch directly beneath it (`0015.52.jpg`).
   - *Behind-King-Tower & Champions (`6` FNs):* Enemy Knight (`0063.17.jpg`), Royal Recruit (`0071.76.jpg`), and deploying troop (`0016.02.jpg`) partially behind Enemy King Tower; Golden Knight (`0104.47.jpg`) and Royal Recruit + Musketeer (`0039.23.jpg`).

---

## 5. Prioritized Remediation Requirements (Phase 3 Exit Blockers)

1. **[P0 — Blocker] Fix `BoardWarp` Double-Crop & Perspective/Foot Calibration:**
   - Either pass **full-screen coordinates** `(x0 + cx, y0 + cy)` with full `(frame_w, frame_h)` into a MuMu-calibrated `BoardWarp`, OR replace `BoardWarp` inside `detector.py` with an arena-crop-relative transform calibrated to `ARENA_GRID_XYXY = (0.0, 77.5, 576.0, 848.0)` (scaled proportionally to `(w_c, h_c)` or after resizing `arena_crop` to `ARENA_CANONICAL_WH = (576, 896)`).
   - Apply ground-contact foot offset `foot_y = cy + 0.25 * (y2 - y1)` for non-flying ground `TROOP` entities before tile projection.
   - Restore strict `assert 0.0 <= tile.x <= 18.0 and 0.0 <= tile.y <= 32.0` tests across `576×1280`, `720×1280`, and `1080×1920`.
2. **[P0 — Blocker] Remove `TOWER_LABELS` from Dynamic `MatchState.entities` & Fix Side Logic:**
   - Filter `TOWER_LABELS` (and all `*-bar` classes) out of dynamic troop/building `DetectedEntity` outputs (since `MatchState.towers` is already populated by `TowerHPReader`), OR if kept for auxiliary validation, assign tower team deterministically via `cy >= 0.5 * h` — **never via `side_cls_32.onnx`**.
   - Restore `own_deck` non-mirror enemy lock (`card_id not in own_deck => Team.ENEMY`) + HSV blue-vs-red HP-bar check above bounding boxes, and match detected `"bar"` boxes to units to populate real `hp_fraction` instead of hardcoding `1.0`.
3. **[P1 — High] Expand `CanonicalCardID`, `YOLO_LABEL_TO_CANONICAL`, `SPELL_LABELS`, `BUILDING_LABELS`, and `NON_UNIT_LABELS`:**
   - Map all 13 reachable missing `CanonicalCardID` enums immediately (`golem`, `mega-minion`, `goblin-barrel`, `dart-goblin`, `guard`, `lightning`, `poison`, `rocket`, `tornado`, `flying-machine`, `elite-barbarian`, `wall-breaker`, `skeleton-barrel`), expand `CanonicalCardID` to cover the full 2026 card catalog (`witch`, `graveyard`, `firecracker`, `executioner`, `mega-knight`, `elixir-golem`, `electro-giant`, `ram-rider`, `bomb-tower`, `royal-ghost`, `royal-recruit`, `prince`, etc.), and use `removesuffix("-evolution").removesuffix("-hero")` **after** filtering UI/effect labels (`*-symbol`, `*-shock`, `*-bar`, `pad_*`, `bar-level`, `selected`, `mirror`).
   - Add `axe`, `bomb`, `goblin-ball`, `skeleton-king-skill` to `PROJECTILE_LABELS -> EntityKind.PROJECTILE` (or `NON_UNIT_LABELS`), and add `graveyard`, `rage`, `goblin-barrel`, `barbarian-barrel`, `royal-delivery`, `clone`, `giant-snowball`, `void`, `vines`, `goblin-curse` to `SPELL_LABELS`.
4. **[P1 — High] Curate `datasets/aegiscr_val_v1` & Fine-Tune YOLO11s v4 with Negative Skin/Banner Anchors:**
   - Execute the Minimum Annotation Protocol (§2.3), including empty/combat frames of Royal Chef, Monster/Goblinstein tower skins, destroyed tower rubble, `"INIMIGO"` / `"30s"` banners, and arena sword props to eliminate stationary false positives without blind `R <= 28 px` coordinate hacks that suppress real troops attacking towers.


---

## Remediation update — 2026-11-28 (`remediation/phase3-p0-p1`)

The audit above is kept as the historical baseline. Addressed since: CRIT-01 BoardWarp (landmark RMSE 0.19 tiles on 576x1280 / 720x1280 / 1080x1920; OOB 30 % → 0.07 %), CRIT-02 tower entities (70 % → 0), HIGH-01 class routing (UNKNOWN 26.6 % → 0.65 %), MED-02 tier 1 (non-deck ALLY 76 → 0). Canonical F1 / mAP still unmeasured (no annotated boxes).
Details, before/after numbers and remaining risks: [PHASE_3_REMEDIATION_PROGRESS.md](PHASE_3_REMEDIATION_PROGRESS.md), [PHASE_3_REMEDIATION_REPORT.md](PHASE_3_REMEDIATION_REPORT.md).
