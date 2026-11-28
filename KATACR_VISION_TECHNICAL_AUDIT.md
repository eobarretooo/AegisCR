# KataCR Vision System — Independent Deep-Dive Technical Audit (`KATACR_VISION_TECHNICAL_AUDIT.md`)

**Document ID:** `AUDIT-REF-KATACR-001`  
**Author:** `ref-vision-investigator` (Phase 3 Live Vision Validation & Remediation Prep — ETAPA A)  
**Date:** November 27, 2026  
**Audited Repository:** [Referencias/KataCR](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR) (`https://github.com/wty-yy/KataCR`, `HEAD = 36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8`, commit date `2024-06-06`)  
**Related Local Downstream Exports Audited:** [Referencias/RoyaleBot](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot) ([vision.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/vision.py), [colab_fix_v3_kata_base.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/colab_fix_v3_kata_base.py), [ENGINEERING_LOG.md](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/docs/ENGINEERING_LOG.md))  
**Target System Cross-Reference:** [PHASE_3_INDEPENDENT_AUDIT.md](file:///C:/Users/Renan/IA-Clash/PHASE_3_INDEPENDENT_AUDIT.md) (`28` defects: `DEF-P3-CRIT-01..11`, `HIGH-01..09`, `MED-01..05`, `LOW-01..03`) & [PHASE_4_READINESS_DECISION.md](file:///C:/Users/Renan/IA-Clash/PHASE_4_READINESS_DECISION.md) (`G-01..G-10`)

---

## 1. Executive Summary, Provenance & Epistemic Taxonomy

### 1.1 Epistemic Classification Taxonomy
Every architectural, algorithmic, and empirical statement in this audit is strictly tagged with one of six epistemic statuses:
- **`VERIFIED`**: Directly confirmed by inspecting source code, configuration YAML/JSON, git commits, or model tensors on disk.
- **`MEASURED`**: Quantitatively measured on the local host (`AMD Ryzen 5 5500X3D`, `AMD Radeon RX 580 2048SP 8 GB`, `Windows 10 Pro 10.0.19045`, `onnxruntime-directml 1.24.4`) or extracted verbatim from reproducible benchmark logs on disk.
- **`PARTIALLY VERIFIED`**: Core mechanism exists and works within narrow constraints, while failing or degrading outside those assumptions (e.g., fixed deck, notched-only calibration, or Linux-only upstream dependencies).
- **`HYPOTHESIS`**: Mechanistically grounded engineering inference not yet isolated by a standalone controlled ablation on this host.
- **`UNVERIFIED`**: Claimed in upstream documentation (`README_en.md`, `UPDATE_LOGS.md`) without the underlying raw dataset or hardware (`RTX 4060 Laptop` / `Clash-Royale-Detection-Dataset`) present on local disk to re-run independently.
- **`NOT IMPLEMENTED`**: Capability is absent from `KataCR`.

### 1.2 Upstream `HEAD` vs. Local Working-Tree Modifications (`CRITICAL` Provenance Split)

> [!IMPORTANT]
> **Local Working Tree Contains Uncommitted Windows / MuMu / DirectML Porting Patches (`VERIFIED`)**  
> Inspecting `git -C Referencias/KataCR status` and `git diff` proves that `Referencias/KataCR` is pinned at upstream commit `36ceb9fcfbd117c2ce3d97eacee435c1898eb7b8` (`2024-06-06`), **plus 14 locally modified tracked files (`+649 / -107` lines) and 1 untracked launcher ([run_katacr.bat](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/run_katacr.bat))**. Any accurate audit must separate what upstream `wty-yy/KataCR` shipped from what was patched locally to make it run on Windows + MuMu Player 12 + RX 580 DirectML:

| Dimension | Upstream `wty-yy/KataCR` (`36ceb9fc`, `VERIFIED`) | Local Working-Tree Patch (`+649/-107` across 14 files, `VERIFIED`) |
|---|---|---|
| **Target OS & Process Model** | Linux-only (`Ubuntu 24.04`); `multiprocessing.Process` (`fork` semantics) in `InteractEnv` and `SARDaemon`. | Adds Windows `IS_WINDOWS` `threading.Thread` fallback in [interact_env.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/policy/env/interact_env.py#L22-L120) and [sar_daemon.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/policy/env/sar_daemon.py#L14-L55). |
| **Screen Capture (`env/utils.py`)** | Only 10 lines in `HEAD` (`adb shell input tap` via `subprocess.run`); video read via Linux `v4l2loopback` (`scrcpy --v4l2-sink=/dev/video2` -> `cv2.VideoCapture(2)`). | Expands [env/utils.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/policy/env/utils.py#L1-L245) to 245 lines: `ScreenCapture` (`adb exec-out screencap` raw RGBA 12/16-byte header parser + `mss`/`win32gui` MuMu child window grabber) and `_PersistentAdbShell`. |
| **YOLO Inference Backend** | PyTorch CUDA (`ultralytics` `ComboDetector` on RTX 4060 Laptop GPU). | Adds `_DirectMLDetector` (`onnxruntime-directml`, `DmlExecutionProvider`) in [combo_detect.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/combo_detect.py#L23-L108), auto-exporting `detector1_v0.7.13.onnx` and `detector2_v0.7.13.onnx`. |
| **Aspect Ratio & MuMu Crops** | `2.16`, `2.22` (`part1=(0.76,0.03,0.23,0.055)`, `part2=(0.02,0.07,0.96,0.69)` for notched `1080×2400` phone), `2.13`. | Modifies `2.22` in [constant.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/build_dataset/constant.py#L24-L48) for notchless MuMu `576×1280` (`part1=(0.820,0.002,0.180,0.052)`, `part2=(0.020,0.028,0.960,0.720)`) and adds `1.78` (`16:9`) fallback entries. |
| **Language & CPU OCR Throttling** | English-only OCR keywords (`left`, `over`, `fight`, `match`, `break`); runs center-text & tower-HP OCR every step on CUDA. | Adds Portuguese (`PT-BR`) keywords (`tempo`, `morte`, `prorrog`, `lute`, `fim`, `vencedor`) in [paddle_ocr.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/ocr_text/paddle_ocr.py#L101-L185), throttles center OCR to every `6` frames (`interact_env.py`), and sets `hp_ocr_interval=8` in [reward_builder.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/policy/perceptron/reward_builder.py#L25-L65). |

### 1.3 Software, Model & Dataset Licensing (`VERIFIED`)
- **Source Code License (`MIT` with `AGPL-3.0` Dependency Contamination Risk — `VERIFIED`):**
  - [Referencias/KataCR/LICENSE](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/LICENSE) (`1,081` bytes) is the permissive **MIT License** (`Copyright (c) 2024 wty`).
  - **Critical Copyleft Caveat:** Everything inside `katacr/yolov8/` directly imports, subclasses, and vendors configuration from **`ultralytics==8.1.24`**, which is licensed under **GNU AGPL-3.0** (explicitly stamped on line 1 of [ClashRoyale.yaml](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/ClashRoyale.yaml#L1) and [bytetrack.yaml](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/bytetrack.yaml#L1): `# Ultralytics YOLO 🚀, AGPL-3.0 license`). Copying `katacr/yolov8/*` classes or shipping `ultralytics` at runtime subjects distributed derivatives to AGPL-3.0 copyleft obligations. Conversely, KataCR's standalone non-Ultralytics modules (`split_part.py`, `generator.py`, `state_builder.py`, `reward_builder.py`) are pure MIT.
- **Weights & Dataset Provenance (`PARTIALLY VERIFIED`):**
  - Pretrained weights on disk (`detector1_v0.7.13.{pt,onnx}`, `detector2_v0.7.13.{pt,onnx}`, `CardClassification`, `ElixirClassification`, `StARformer`) carry no standalone model license file; `detector1/2` were trained with Ultralytics YOLOv8 on `wty-yy/Clash-Royale-Detection-Dataset` (`601 MB`, not stored in `Referencias/KataCR/dataset/`, though downloaded in Colab by [colab_fix_v3_kata_base.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/colab_fix_v3_kata_base.py) to train `yolo11s_cr.onnx`).
  - All extracted Clash Royale unit sprites, backgrounds, and UI crops fall under the **Supercell Fan Content Policy** (non-commercial fan/research use permitted; Supercell retains underlying IP in game art).

---

## 2. Screen Capture, Arena Cropping & Coordinate Calculation

### 2.1 Video / Screen Ingestion Architecture
1. **Upstream Linux Capture (`PARTIALLY VERIFIED`):**
   - Upstream [video_stream.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/policy/env/video_stream.py) and [interact_env.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/policy/env/interact_env.py) assume Linux `v4l2loopback` (`/dev/video2`) fed by `scrcpy --v4l2-sink=/dev/video2 --no-window`, opened via OpenCV `cv2.VideoCapture(video_idx)`. A background consumer loop drains frames continuously so `get_img()` retrieves the latest frame without V4L2 ring-buffer lag.
   - **Limitation:** `v4l2loopback` does not exist on Windows.
2. **Local Windows / MuMu Patch (`VERIFIED`):**
   - [katacr/policy/env/utils.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/policy/env/utils.py#L40-L235) implements `ScreenCapture`:
     - **Path A (Win32 + `mss`):** Enumerates top-level windows matching `"MuMu"` / `" scrcpy"` via `win32gui.EnumWindows`, locates the largest child render canvas (`EnumChildWindows`), and grabs BGRA desktop pixels via `mss.mss().grab(monitor)` (`< 5 ms` when unobscured, **but** captures overlapping desktop windows if MuMu is covered and fails if minimized).
     - **Path B (`adb exec-out screencap` Raw Pipe):** Spawns `adb -s <serial> exec-out screencap` (raw uncompressed framebuffer, **not** PNG `-p`), parses the 12-byte (`w, h, fmt`) or 16-byte (`w, h, fmt, colorspace`) Android `screencap` header, reshapes `w * h * 4` RGBA bytes directly into `BGR` via NumPy, and runs an asynchronous background grabber thread storing only the latest frame (`~65–100 ms` per frame / `~10–15 FPS` over local MuMu TCP ADB).
     - **Action Dispatch:** `_PersistentAdbShell` keeps a single `adb -s <serial> shell` stdin pipe open (`input tap x y\n`) to eliminate `60–120 ms` per-tap `adb.exe` process-spawn overhead on Windows.

### 2.2 Aspect-Ratio Normalization & Canonical Sub-Region Cropping (`split_part.py` & `constant.py`)
KataCR decomposes every full-screen mobile frame into three canonical sub-regions in [split_part.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/build_dataset/utils/split_part.py#L10-L43) using normalized `[x, y, w, h]` bounding boxes from [constant.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/build_dataset/constant.py#L8-L55):

| Region Name | Semantic Content | Upstream `2.22` (`1080×2400` Notched Phone) | Local Patch `2.22` (`576×1280` Notchless MuMu) | Local Patch `1.78` (`720×1280` / `1080×1920`) | Mandatory Canonical Resize `part_sizes` (`W × H`) |
|---|---|---|---|---|---|
| **`part1`** | Top-right Battle Timer & Phase Text | `(0.760, 0.030, 0.230, 0.055)` | `(0.820, 0.002, 0.180, 0.052)` | `(0.800, 0.002, 0.200, 0.058)` | **`(97, 48)`** (`cv2.INTER_CUBIC`) |
| **`part2`** | Full Playable Arena + Crown Towers | `(0.020, 0.070, 0.960, 0.690)` | `(0.020, 0.028, 0.960, 0.720)` | `(0.020, 0.020, 0.960, 0.780)` | **`(576, 896)`** (`cv2.INTER_CUBIC`) |
| **`part3`** | Next Card + 4 Hand Slots + Elixir Bar | `(0.030, 0.785, 0.945, 0.210)` | `(0.030, 0.785, 0.945, 0.210)` | `(0.030, 0.800, 0.945, 0.195)` | **`(600, 200)`** (`cv2.INTER_CUBIC`) |

**Key Architectural Insight vs. AegisCR (`DEF-P3-CRIT-01` & `DEF-P3-CRIT-03`):**
- In `KataCR`, `process_part(img, 2, resize=True)` ([split_part.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/build_dataset/utils/split_part.py#L29-L36)) **immediately resizes** the cropped arena to `(576, 896)` before **every** downstream consumer (YOLO detection, ByteTrack, `pixel2cell`, `StateBuilder`, `RewardBuilder`).
- By contrast, AegisCR's [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L67-L74) copied `SPLIT_BBOX_222["arena"] = (0.020, 0.028, 0.960, 0.720)` (`553×922` pixels on `576×1280`, `1037×1536` on `1080×1920`), **forgot to resize `arena_crop` to `(576, 896)`** (`DEF-P3-CRIT-03`, corrupting `FIXED_TOWER_ROIS` by `30.6%–61.0%` MAE), **and** passed `arena_crop` dimensions `(553, 922)` into full-screen `BoardWarp.screen_to_tile()` (`DEF-P3-CRIT-01`, applying top/bottom margins twice and shifting coordinates `-3.94` to `-12.09` tiles!).
- **KataCR Variable-Resolution Caveat (`PARTIALLY VERIFIED`):** `ratio2name(img)` in [split_part.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/build_dataset/utils/split_part.py#L10-L22) checks discrete intervals (`2.16`: `[2.15, 2.17]`, `2.22`: `[2.21, 2.23]`, `2.13`: `[2.12, 2.14]`, `1.78`: `[1.76, 1.80]`). Any non-cataloged aspect ratio (e.g., `16:10` `1.60`, `2:1` `2.00`, or landscape `0.56`) returns `None` and raises `KeyError: 'part2_None'` unless guarded by a continuous fallback or aspect-ratio letterboxing.

### 2.3 Pixel-to-Tile Coordinate Math (`pixel2cell` / `cell2pixel`) & Notch Calibration Error
Inside canonical `part2` (`576 × 896`), [katacr/policy/perceptron/utils.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/policy/perceptron/utils.py#L6-L24) defines the `18 × 32` arena tile grid:
- `background_size = (576, 896)`
- `xyxy_grids = (4, 82, 574, 884)` -> grid pixel span `W_grid = 570 px`, `H_grid = 802 px`
- `grid_size = (18, 32)` -> `cell_size = (570 / 18, 802 / 32) = (31.6667, 25.0625) px/tile`
- Forward transform: `pixel2cell(xy) = (xy - [4, 82]) / [31.6667, 25.0625]`
- Inverse transform: `cell2pixel(ij) = ij * [31.6667, 25.0625] + [4, 82]`

**Three Critical Technical Subtlety Checks (`VERIFIED`):**
1. **Inverted Vertical Axis Convention:** KataCR uses **image top-down `y`** (`y = 0` is the Enemy back wall; `y = 32` is the Ally back wall). AegisCR, `RoyaleSim`, `RoyaleGym`, and `ClashAI` use **bottom-up `y`** (`y = 0` is the Ally back wall; `y = 32` is the Enemy back wall). Porting KataCR math into AegisCR requires flipping `tile_y = 32.0 - katacr_y`.
2. **Notch vs. Notchless MuMu Vertical Drift (`~36 px` / `1.45 tiles` — `MEASURED` in [RoyaleBot/docs/ENGINEERING_LOG.md](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/docs/ENGINEERING_LOG.md)):** KataCR's `xyxy_grids = (4, 82, 574, 884)` was calibrated on a Huawei HarmonyOS phone with a camera notch (`part2_2.22 = (0.02, 0.07, 0.96, 0.69)`). When `part2_2.22` was shifted to `(0.020, 0.028, 0.960, 0.720)` for notchless MuMu `576×1280`, leaving `xyxy_grids = (4, 82, 574, 884)` untouched placed the bottom arena border `36 px` too low (`y = 932 px` full-screen instead of `896 px`). `RoyaleBot` solved this cleanly on canonical `576×896` with **`ARENA_GRID_XYXY = (0.0, 77.5, 576.0, 848.0)`** (`< 2 px` / `< 0.08 tile` error across all 6 Crown Towers).
3. **Body-Center vs. Ground-Contact Foot Bias (`PARTIALLY VERIFIED`):** KataCR's `StateBuilder` projects bounding-box center `(cx, cy)` via `pixel2cell`, which shifts tall/flying sprites upward by `0.5–1.2` tiles relative to Clash Royale's internal ground-foot hitbox (`TROOP_FOOT_K = 0.25` in `ClashAI`/`RoyaleBot`). Note also that Clash Royale's 3D camera has mild perspective foreshortening (`~30.5 px/tile` at top vs `~33.5 px/tile` at bottom), meaning affine `pixel2cell` has `~0.2–0.35 tile` edge residual compared to `ClashAI`'s tower-anchored piecewise-linear `BoardWarp`.

---

## 3. Troop & Tower Detection, Native `bel` Side Head & Synthetic Dataset Generator

### 3.1 Class Taxonomy & Dual-Detector Area Split (`155` Total / `150` Active Classes)
- [katacr/constants/label_list.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/constants/label_list.py#L1-L175) defines **155 labels** (`idx 0..154`), covering Clash Royale releases through **March/April 2024** (including `dagger-duchess-tower`, `cannoneer-tower`, `little-prince`, `monk`, `phoenix`, `battle-ram-evolution`, `zap-evolution`, plus UI/bar classes `bar`, `bar-level`, `tower-bar`, `king-tower-bar`, `dagger-duchess-tower-bar`, `skeleton-king-bar`, `clock`, `emote`, `elixir`, `selected`, `text`).
- [generation_config.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/build_dataset/generation_config.py#L1-L25) excludes 5 `invalid_units` (`selected`, `text`, `mirror`, `tesla-evolution-shock`, `zap-evolution`), leaving **150 active detection classes**.
- **Why Two YOLOv8-L Models (`ComboDetector` — `VERIFIED`):** As documented in [UPDATE_LOGS.md](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/UPDATE_LOGS.md) (`2024.04.26–2024.05.05`), training a single YOLOv8 on all 150 classes caused severe mAP collapse on tiny swarm units (`bat`, `skeleton`, `spirits`) versus massive tanks/spells (`golem`, `lightning`, `graveyard`, `tornado`). [model_setup.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/model_setup.py#L15-L78) (`MultiModelSetup`) sorts non-base units by **mean sprite pixel area (`W * H`)** and splits them across two **YOLOv8-Large (`yolov8l`)** models at `[1, 3, 896, 576]` resolution:
  - **Shared Base Classes (`13` active classes in both detectors):** `king-tower`, `queen-tower`, `cannoneer-tower`, `dagger-duchess-tower`, `dagger-duchess-tower-bar`, `tower-bar`, `king-tower-bar`, `bar`, `bar-level`, `clock`, `emote`, `elixir`, `skeleton-king-bar`.
  - **`detector1_v0.7.13`** ([detector1/data.yaml](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/detector1/data.yaml)): `81` active classes (`13` shared base + `68` smallest-area units from `skeleton`/`bat`/`ice-spirit` up to `witch`/`barbarian-barrel`) + `3` unused `padding_0..2` slots + `1` `padding_belong` slot = **`85` output class channels** (`89` total channels incl. `4` bbox coords).
  - **`detector2_v0.7.13`** ([detector2/data.yaml](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/detector2/data.yaml)): `81` active classes (`13` shared base + `68` largest-area units/buildings/spells from `cannon-cart`/`hog-rider` up to `golem`/`graveyard`/`poison`/`tornado`) + `3` `padding_0..2` + `1` `padding_belong` = **`85` output class channels**.

### 3.2 Native `padding_belong` (`bel`) Auxiliary Side Channel vs. AegisCR's External `side_cls_32.onnx` (`VERIFIED`)
KataCR's single best architectural innovation in `katacr/yolov8/` (documented in [asserts/yolov8_modify.md](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/asserts/yolov8_modify.md)) is embedding team allegiance (`bel`: `0 = ALLY`, `1 = ENEMY`) **directly inside the YOLO detection head** at zero extra inference cost:
1. **Training Assignment ([custom_model.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/custom_model.py#L126-L138)):**
   - `CRDetectionLoss` uses `CRTaskAlignedAssigner`. During label assignment, each ground-truth box carries `(x, y, w, h, cls, bel)`.
   - `get_targets()` one-hot scatters the unit identity `cls` across channels `0 .. nc-2` **and simultaneously writes `bel` (`0.0` or `1.0` weighted by IoU alignment norm)** into the final class channel `target_scores[..., -1]` (`padding_belong`).
   - Standard BCE classification loss trains both unit class and faction allegiance jointly using the **full `896×576` spatial context** (including tower orientation, unit facing direction, tunic tint, and overhead HP bar color!).
2. **Single-Pass Decode ([custom_utils.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/custom_utils.py#L186-L197)):**
   - `non_max_suppression` splits each anchor prediction `x` (`4 + nc`) into `(box [4], cls [nc-1], bel [1])`.
   - Unit class confidence is `conf, j = cls.max(1, keepdim=True)`, while side is decoded inline via `bel = (bel > 0.5).float()`, returning **7-column detections `[x1, y1, x2, y2, conf, cls, bel]`**.
3. **Why This Crushes AegisCR's External `side_cls_32.onnx` (`DEF-P3-CRIT-02` & `DEF-P3-MED-02`):**
   - AegisCR crops `32×32` patches around YOLO boxes on CPU (`6.61 ms` mean / `12.71 ms` max across `10..25` boxes) and feeds them to `side_cls_32.onnx`, which was trained **excluding towers and bars** and destroys surrounding context, causing **`98.7%` Ally King inversion**, **`93.5%` Ally Princess inversion**, and **`8.18%` troop team flips**.
   - **Clean-Room Takeaway:** Adding a 1-logit `bel` head to **single-model `yolo11s_cr` (v4)** during training eliminates `side_cls_32.onnx` completely (`-6.61 ms` CPU, `-1` ONNX session, contextual tower+troop side awareness) without copying Ultralytics copyleft runtime code into `aegiscr/` (standard ONNX decode simply reads the extra channel!).

### 3.3 Overlapping Units, Two-Stage NMS & HUD Corner Suppression (`combo_detect.py`)
In [combo_detect.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/combo_detect.py#L50-L135):
1. Each detector runs per-model class-aware NMS (`iou=0.7` in `_DirectMLDetector`, `conf_thres = 0.1` when `tracker='bytetrack'` so low-confidence occluded boxes reach ByteTrack Stage 2 — unlike AegisCR `VIS-005` where `detector.py` choked Stage 2 at `0.30`!).
2. Local class indices (`0..80`) are remapped to global `idx2unit` (`0..154`), concatenated across `detector1` + `detector2`, and filtered by **second-stage class-agnostic NMS (`iou_threshold = 0.6`)** (`combo_detect.py:119`).
   - *Nuance (`PARTIALLY VERIFIED`):* Class-agnostic NMS at `0.60` resolves duplicate predictions on the 13 shared base classes (`towers`/`bars`) and cross-detector confusion on medium units, **but** just like AegisCR's `DEF-P3-MED-01` (`IoU=0.55`), class-agnostic NMS suppresses tightly stacked air-over-ground or pig-push units (`Minions` directly over `Giant`, `Ice Spirit` behind `Hog Rider`). Single-detector architectures (`yolo11s_cr`) should use **class-aware NMS** (or class-group NMS separating `AIR`, `GROUND`, `TOWER`, and `BAR` layers) rather than global class-agnostic NMS!
3. **Top-Corner HUD Suppression (`combo_detect.py:127-128`):** Drops boxes inside `(x1 > 390 & y2 < 120) | (x2 < 280 & y2 < 80)` on `576×896` (suppressing top-right timer and top-left opponent name/badge FPs). Note that AegisCR copied this blindly as normalized `x1 > 0.68W, y2 < 0.13H` (`DEF-P3-MED-01`), creating a blind spot in the top-right arena pocket (`y >= 29.5`).

### 3.4 Synthetic Generative Dataset Builder (`katacr/build_dataset/generator.py` — `VERIFIED`)
KataCR solves Clash Royale's hardest annotation problem—overlapping swarms, spell VFX, status tints, and occluded HP bars—via an on-the-fly **procedural RGBA compositor** in [generator.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/build_dataset/generator.py#L1-L825) (`825` lines) paired with [generation_config.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/build_dataset/generation_config.py) and [custom_dataset.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/custom_dataset.py):
- **Scale (`UNVERIFIED` raw sprites locally, `VERIFIED` code & `UPDATE_LOGS.md`):** Composites `4,431` segmented unit/spell/UI RGBA cutouts across `150` classes onto `26` empty arena backgrounds (`20,000` synthetic training frames generated dynamically per epoch × `80` epochs in [ClashRoyale.yaml](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/ClashRoyale.yaml), evaluated on `6,842` real annotated battle frames in `wty-yy/Clash-Royale-Detection-Dataset`, achieving **`P = 0.890`, `R = 0.797`, `mAP@50 = 0.843`, `mAP@50:95 = 0.676`** in `UPDATE_LOGS.md` v0.7.12).
- **7 Key Engineering Mechanisms in `Generator` (`VERIFIED`):**
  1. **4-Layer Painter's Z-Ordering (`generator.py:30-55, 670-715`):** Renders `level 0` (ground spells: `graveyard`, `poison`, `rage`, `earthquake`, `log`, plus unlabelled ground clutter `blood`, `grave`, `ruin`, `circle`, `flower`, `skull`) -> `level 1` (standing towers + ground troops sorted top-to-bottom by `y` so foreground units naturally occlude background units!) -> `level 2` (flying units/projectiles: `bats`, `minions`, `baby-dragon`, `balloon`, `lava-hound`, `rocket`, `fireball`, `arrows`) -> `level 3` (HUD & floating bars: `bar`, `bar-level`, `tower-bar`, `king-tower-bar`, `clock`, `emote`, `text`, `ribbon`, `scoreboard`, `crown-icon`).
  2. **Coupled Sub-Component Attachment (`_add_component`, `generator.py:350-455`):** Spawning a unit automatically attaches properly anchored `(bar, bar-level)` sprites (`prob=1.0` for enemy `bel=1`, `prob=0.25` for ally `bel=0`) with randomized HP fill width and team-colored level digits, plus `clock` spawn timers and `skeleton-king-bar`.
  3. **Status Tint & Stealth Alpha Simulation (`generator.py:210-265`):** Simulates Rage/Clone/Freeze/Heal/Slow/Evolution visual states via color-channel tint overlays (`violet`, `blue`, `red`, `golden`, `white`) and partial alpha transparency (`royal-ghost` `alpha=0.5`, `archer-queen` `alpha=0.3`).
  4. **Destroyed Tower Ruins & Red Placement Grid (`generator.py:460-530`):** Randomly replaces Crown Towers with `ruin` / `king-tower-ruin` sprites (teaching the detector **not** to fire `queen-tower` on rubble — directly solving AegisCR's rubble FP in `DETECTION_EVALUATION.md`!) and overlays the translucent red illegal-placement mask (`prob=0.5`).
  5. **Hard-Negative Distractor Injection (`noise_unit_ratio = 0.25`):** When training `detector1`, pastes `25%` units from `detector2` with `drop=True` (no bounding-box target) so each detector learns not to hallucinate out-of-vocabulary sprites, alongside unlabeled HUD banners (`text`, `ribbon`, `scoreboard`, `emote`).
  6. **Occlusion Visibility Pruning (`intersect_ratio_thre`):** Tracks per-instance visible alpha mask after all Z-layers composite; drops labels whose visible pixel ratio falls below `0.5` (`0.8` for towers), preventing the model from hallucinating completely buried sprites.
  7. **Inverse-Frequency Class Balancing:** Samples rare classes with probability proportional to `1 / (freq - freq.min() + 1)` and updates a 2D spatial occupancy heatmap (`_update_map`) to create realistic bridge/lane clumping without impossible overlaps.

---

## 4. Card Classification & OCR Subsystem (`classification/` & `ocr_text/`)

### 4.1 Hand & Next-Card Classification (`katacr/classification/` — `PARTIALLY VERIFIED`)
- **Architecture ([train.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/classification/train.py), [predict.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/classification/predict.py)):**
  - `split_part.extract_FromPart3` slices `part3` (`600×200`) into 5 fixed card boxes (`next` + 4 `hand` slots).
  - Each card crop is resized to **`64 × 80`** and converted to **1-channel grayscale (`cv2.COLOR_RGB2GRAY`)** (`predict.py:29-36`), then passed into a tiny **JAX / Flax Mini-ResNet** (`stage_sizes=[1, 1, 2, 1]`, `filters=4`, **`24,820` parameters**, `186,837 B` Orbax checkpoint on disk at `logs/CardClassification-checkpoints/010`).
- **Strength:** Converting slots to 1-channel grayscale makes the classifier inherently invariant to **uncharged (insufficient-elixir grayscale) vs. charged (full-color)** card states — directly avoiding AegisCR's `DEF-P3-CRIT-04` (`VIS-002`) bug where BGR-only `matchTemplate` missed `6/6` grayscale Musketeers!
- **Severe Limitations (Why AegisCR Must NOT Reuse `CardClassifier` Directly):**
  1. **Hardcoded 11-Class Vocabulary (`Hog 2.6` Only!):** Inspecting `logs/CardClassification-checkpoints/010/config/metadata` proves the model was trained **only on 11 classes**: `empty`, `cannon`, `fireball`, `hog-rider`, `ice-golem`, `ice-spirit`, `ice-spirit-evolution`, `musketeer`, `skeletons`, `skeletons-evolution`, `the-log`. Any other deck fails 100%.
  2. **Heavy JAX/Flax/Orbax Runtime Dependency:** Pulling in `jax` + `flax` + `orbax-checkpoint` for a 24K-parameter CNN violates Ponytail minimalism when `ClashRoyaleBuildABot`'s `card_embedder.onnx` (`1.18 MiB` pure ONNX + `183`-card `card_embeddings.npz` + Hungarian assignment) handles **any** deck in `< 3 ms` CPU.
  3. **No Card Availability (`is_available`) Output:** Discarding chroma prevents `CardClassifier` from reporting whether a slot is currently affordable/charged (`RoyaleBot`'s inner-art `HSV` saturation `S >= 42` + elixir check is needed alongside grayscale/embedding ID).

### 4.2 Floating Elixir Classification (`katacr/classification/elixir/predict.py` — `VERIFIED`)
- A second 6-class `32×32` grayscale Flax Mini-ResNet (`155,239 B` checkpoint at `logs/ElixirClassification-checkpoints/010`) classifies YOLO-detected `elixir` drop icons (`-1, -2, -3, -4, 0, 1`) on replay videos for `ActionBuilder` (offline imitation learning label extraction). Not needed for live play.

### 4.3 PaddleOCR Subsystem: Timer, Elixir, Episode Banners & Dynamic Tower HP (`ocr_text/paddle_ocr.py` & `reward_builder.py`)
KataCR contains two OCR implementations in `katacr/ocr_text/`:
- [crnn_model.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/ocr_text/crnn_model.py): An experimental custom JAX/Flax `OCR_CRNN_LSTM` / `BiLSTM` + CTC loss implementation — **abandoned with zero saved checkpoints on disk (`NOT IMPLEMENTED` in production)**.
- [paddle_ocr.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/ocr_text/paddle_ocr.py): Active `OCR` wrapper around **Baidu `PaddleOCR` (`PP-OCRv4`)**. Note: `onnx=True` expects `runs/ocr/{det,rec,cls}_model.onnx`, which **do not exist on local disk (`VERIFIED`)**, so local execution falls back to Python `PaddleOCR(use_angle_cls=True, lang='en', use_gpu=...)` on CPU.

| OCR Consumer in KataCR | Exact Mechanism (`VERIFIED`) | Reproducible Strength | Concrete Failure Mode / Bottleneck |
|---|---|---|---|
| **1. Battle Timer (`process_part1`)** | Runs full text detection + recognition on `part1` (`97×48`), parses `m:ss` + stage keyword (`left` / `over` + local PT-BR `tempo` / `morte` / `prorrog`) into elapsed seconds `0..300`. | Reads true visual match clock & Overtime state (`DEF-P3-CRIT-11` contrast). | Full PaddleOCR on CPU costs `~40–70 ms`; fails if non-English/non-PT locale text appears. |
| **2. Elixir Digit (`process_part3_elixir`)** | Crops bottom-left digit ROI of `part3`, runs `ocr(..., det=False)`, casts integer `m`, and applies `if m > 10: m = m % 10` (`paddle_ocr.py:139`). | Simple integer fallback. | **Integer-only** (zero sub-pip fractional elixir for timing predictions), and `% 10` misreads `"10"` as **`0` elixir** if `m > 10` triggers on noise (`11 -> 1`) while `"10"` edge-clips! |
| **3. Episode Flags (`process_center_texts`)** | Crops middle `23%` vertical band of full screen (rescaled to `H=300`), runs full `det+rec` PaddleOCR looking for `fight`/`lute` (`START`) and `match`/`over`/`break`/`fim`/`vencedor` (`END`). | Detects match start/end transitions (`DEF-P3-CRIT-05` contrast). | **Severe CPU spike: `~166–180 ms` per call** on Ryzen 5 CPU (forced local patch to throttle every `6` frames); still returns `False` on main menu / lobby screens without center text! |
| **4. Dynamic Tower HP (`RewardBuilder._ocr_hp`)** | Crops digit sub-region inside YOLO-detected `tower-bar` (`[0.24W:, 0.10H:0.85H]`) and `king-tower-bar` (`[0.23W:, 0.25H:0.88H]`); checks `_has_other_item_cover` (`emote`/`clock`/`elixir` IoU > 0); runs `ocr([rgb, bgr], det=False)` requiring **both RGB and BGR reads to match with `conf >= 0.90`**! | **Level-independent dynamic `max_hp` calibration (`VERIFIED`):** `self.full_hp[bel][idx] = max(now_hp, full_hp)` (`reward_builder.py:173`), plus `MAX_DELTA_HP = 1600` sanity gate and `DESTROY_FRAME_DELTA_THRE = 10` frames missing -> `hp = 0`! | Undamaged King Tower has **no visible HP bar** until activated (`hp = -1` until hit, handled cleanly via normalized fraction `1.0` if intact), **but** running PaddleOCR across up to 6 bars × 2 color orders costs **`~150–200 ms` on CPU** (forced `hp_ocr_interval = 8` locally). |
| **5. Pre-Deploy Preview Filter (`StateBuilder._find_text_info`)** | Runs full-scene PaddleOCR on `part2` (`576×896`) to locate floating white card-name text above translucent hover previews (`edit_distance <= 2`, `REMOVE_DEPLOY_DIS_THRE = 50 px`). | Prevents translucent hover-drag previews from registering as deployed troops in replay datasets. | Catastrophic **`200–350 ms` CPU latency** on `576×896`; completely unnecessary for an automated bot that knows when it taps! |

---

## 5. Temporal Multi-Object Tracking & Bar-to-Body State Fusion

### 5.1 `CRBYTETracker` (`katacr/yolov8/custom_trackers.py` — `VERIFIED`)
KataCR subclasses Ultralytics `BYTETracker` and `STrack` in [custom_trackers.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/custom_trackers.py#L1-L215) with [bytetrack.yaml](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/yolov8/bytetrack.yaml) (`track_high_thresh: 0.5`, `track_low_thresh: 0.1`, `new_track_thresh: 0.6`, `track_buffer: 5`, `match_thresh: 0.8`, `frame_rate: 30`):
1. **True 8-State Kalman Filter + Exact Linear Assignment (`VERIFIED`):**
   - Each `CRSTrack` maintains a full Kalman state `(x, y, a, h, vx, vy, va, vh)` + `8×8` covariance matrix (`shared_kalman.multi_predict`), paired with **exact minimum-cost bipartite matching (`matching.linear_assignment`, Jonker-Volgenant / Kuhn-Munkres)** over IoU distance — directly contrasting with AegisCR's broken `0.6/0.4` EMA + greedy `np.argsort` (`DEF-P3-CRIT-06`, `DEF-P3-HIGH-03`, `DEF-P3-HIGH-04`).
2. **Two-Stage High/Low ByteTrack Cascade + Zero Zombie Leaks (`VERIFIED`):**
   - Stage 1 matches `dets >= 0.5` against tracked/lost pool (`match_thresh = 0.8`).
   - Stage 2 matches `0.1 <= dets < 0.5` against remaining active tracks (`match_thresh = 0.5`), recovering units partially hidden under Fireball smoke or bridge clutter because `ComboDetector` passes `conf >= 0.1` through to the tracker.
   - Unmatched **unconfirmed** tracks (`u_unconfirmed`) are **immediately marked `Removed`** (`custom_trackers.py:127-128`), and `remove_duplicate_stracks` prunes overlapping duplicate tracks (`IoU > 0.85` / `pdist < 0.15`), completely preventing AegisCR's 10-frame `TENTATIVE` zombies and 26-track duplicate explosions!
3. **Limitation in `CRSTrack` Alone (`PARTIALLY VERIFIED`):**
   - Inside `CRSTrack.update(new_track, frame_id)` (`custom_trackers.py:42-46`), `self.cls = new_track.cls` and `self.bel = new_track.bel` overwrite on a single frame, and matching uses pure 2D pixel IoU without class/kind gating. KataCR compensates for this downstream in `StateBuilder`.

### 5.2 `StateBuilder`: Temporal Majority Voting & Occluded-Body HP-Bar Association (`state_builder.py` — `VERIFIED`)
[katacr/policy/perceptron/state_builder.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/policy/perceptron/state_builder.py#L1-L265) (`StateBuilder`) sits on top of `CRBYTETracker` and implements three high-value state-reconstruction algorithms:
1. **Cumulative `Counter` Majority Voting for `bel` and `cls` (`state_builder.py:92-125`):**
   - Maintains `self.bel_memory: Dict[track_id, Counter]` and `self.cls_memory: Dict[bar_track_id, Counter]`.
   - Every frame increments `bel_memory[tid][bel] += 1` and queries `most_common(1)[0][0]`. Once an entity accumulates 3+ frames as `ALLY`, a 1-frame detector glitch to `ENEMY` **cannot flip its team** (directly solving AegisCR's `DEF-P3-CRIT-07` / `DEF-P3-MED-02` 1-frame `HogRider` flip that polluted `known_opponent_deck`!).
2. **3-Part `(bar-level, bar, unit-body)` Spatial Association (`state_builder.py:135-198`):**
   - Matches `bar-level` left-badge boxes to `bar` HP strips (`L2 distance < 15 px`), then matches each `bar` bottom-center to the nearest unit's top-center (`distance < 35 px`, `dy` sign constrained so bar sits above body).
   - Separates `TOWER_UNIT_SET` and `BAR_SET` cleanly from mobile troop segments so HUD bars **never** enter the arena unit list as standalone `800 HP` entities (directly contrasting with AegisCR's `DEF-P3-CRIT-02`!).
3. **Occluded-Unit Localization via `bar2xywht` Offset Memory (`state_builder.py:180-220`):**
   - Whenever both a unit body and its HP `bar` are simultaneously visible, `StateBuilder` caches `self.bar2xywht[bar_track_id] = (xy_body - xy_bar, wh_body, timestamp)` (`PERSIST_TIME = 3.0 s`).
   - During heavy dogpiles or spell explosions, Clash Royale renders `level 3` HP bars **on top of** smoke and foreground sprites even when the `level 1` troop body is 100% occluded. When only `bar_track_id` is detected, `StateBuilder` reconstructs the hidden troop's exact `(x, y)` tile coordinate via `xy_bar + cached_offset`!

---

## 6. Disk Inventory of Weights, Checkpoints & Benchmarks + Concrete Limitations

### 6.1 Exact Inventory of Pretrained Artifacts on Disk (`MEASURED`)
All model weights and checkpoints physically present under `C:\Users\Renan\IA-Clash\Referencias\KataCR\` were verified by byte count, SHA-256 hash, and ONNX tensor inspection:

| Artifact Path on Disk | Format & Framework | Exact Size (`Bytes` / `MiB`) | SHA-256 Digest (or File Count) | Verified Tensor Shapes / Notes (`VERIFIED`) |
|---|---|---:|---|---|
| [detector1_v0.7.13.pt](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/runs/detector1_v0.7.13.pt) | PyTorch (`ultralytics` YOLOv8-L FP16 ckpt) | `87,793,385 B` (`83.73 MiB`) | `72707f7af25a6b95e9dc8c3dbbf317cc727dbc5d7b457dae64b5c32e9a7024f2` | `85` slots (`81` small/med classes + `3` pad + `1` `bel`). |
| [detector2_v0.7.13.pt](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/runs/detector2_v0.7.13.pt) | PyTorch (`ultralytics` YOLOv8-L FP16 ckpt) | `87,788,969 B` (`83.72 MiB`) | `613062634618679418ef238acb6077c7357dfafde32b4f6078dde346f73d865a` | `85` slots (`81` med/large/spell classes + `3` pad + `1` `bel`). |
| [detector1_v0.7.13.onnx](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/runs/detector1_v0.7.13.onnx) | ONNX (FP32 local export for DirectML) | `174,980,060 B` (`166.87 MiB`) | `c9d6ab92d8e386defae19d64faa3d6c718f27fccc1cfcd0861ea6647f363d4f5` | Input `images: [1, 3, 896, 576]` FP32; `output0: [1, 89, 10584]` + 3 unpruned head tensors (`[1,149,112,72]`, `[1,149,56,36]`, `[1,149,28,18]`). |
| [detector2_v0.7.13.onnx](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/runs/detector2_v0.7.13.onnx) | ONNX (FP32 local export for DirectML) | `174,980,060 B` (`166.87 MiB`) | `fe640fd6e9976c3317af4696d885cee0eccfa347be6c8ce1eaf7783e72f12a50` | Same `[1, 3, 896, 576] -> [1, 89, 10584]` + 3 unpruned feature maps. |
| `runs/detector{1,2}_v0.7.13.names.json` | JSON class maps | `1,751 B` / `1,763 B` | `4c60ae1c...` / `df5f0b83...` | Local JSON exports of 85-slot index maps for `_DirectMLDetector`. |
| `logs/CardClassification-checkpoints/010/` | JAX / Flax Orbax ckpt | `186,837 B` (`0.18 MiB`) | `9` files | `64×80×1` grayscale Mini-ResNet (`24,820` params), **11 Hog-2.6 classes only**. |
| `logs/ElixirClassification-checkpoints/010/` | JAX / Flax Orbax ckpt | `155,239 B` (`0.15 MiB`) | `9` files | `32×32×1` grayscale Mini-ResNet, 6 floating elixir classes. |
| `logs/Policy/StARformer_3L_v0.8_golem_ai.../` | JAX / Flax Orbax ckpt | `57,690,856 B` (`55.02 MiB`) | `29` files | Offline RL `StARformer` policy checkpoint (`3L`, `step 50`). |
| `dataset/` (Detection sprites & real val set) | Absent locally | `0 B` locally | External HuggingFace/GD (`601 MB`) | Not stored in `Referencias/KataCR/`; downloaded in Colab for `yolo11_v3` training. |
| `runs/ocr/*.onnx` | Absent locally | `0 B` locally | N/A | Missing ONNX OCR exports; forces Python `PaddleOCR` fallback. |

### 6.2 Concrete Hardware, Latency & Game-Era Limitations (`MEASURED` & `VERIFIED`)

> [!WARNING]
> **Why KataCR's Runtime Pipeline Cannot Be Deployed Directly on the Target Host (`RX 580 8 GB` + `MuMu Player 12`)**

1. **Catastrophic RX 580 DirectML Hardware Instability (`WHEA-Logger Event ID 18` — `MEASURED`):**
   - Dual YOLOv8-L (`detector1` + `detector2`) totals **`333.75 MiB` of FP32 ONNX weights** (`9.1×` heavier than single `yolo11s_cr.onnx` at `36.57 MiB`) and executes **two `896×576` high-FLOP backbones (`10,584` anchors each) per frame** while exporting 3 unpruned raw feature maps per model.
   - As documented in [RoyaleBot/docs/ENGINEERING_LOG.md](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/docs/ENGINEERING_LOG.md#L130-L152), running KataCR's dual YOLOv8-L ONNX sessions on `DmlExecutionProvider` concurrently with MuMu Player's OpenGL/DirectX renderer on this exact **AMD Radeon RX 580 (Polaris 20) 8 GB** host triggered **4 consecutive `WHEA-Logger Event ID 18` fatal PCIe/GPU bus hardware reboots**! By contrast, single `yolo11s_cr.onnx` (`640×640`) ran `716` frames at `20.87 ms` ORT (`197.00 MiB` Dedicated VRAM) with **`0` crashes** (`PHASE_3_INDEPENDENT_AUDIT.md`).
2. **Severe CPU Latency Spikes on Non-CUDA Hosts (`166–350+ ms` — `MEASURED`):**
   - Upstream KataCR's `120 ms` step time ([README_en.md](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/README_en.md)) required an **NVIDIA RTX 4060 Laptop GPU running CUDA PyTorch + CUDA PaddleOCR + CUDA JAX simultaneously**. On an AMD GPU Windows host, PaddleOCR runs on CPU (`~166–180 ms` for `process_center_texts`, `~150–200 ms` for `RewardBuilder._ocr_hp`, `~200+ ms` for `StateBuilder._find_text_info`), blowing past AegisCR's `55 ms` E2E P95 budget (`G-10`).
3. **Frozen April 2024 Vocabulary (`117+` Modern Classes / Evolutions / Heroes Missing — `VERIFIED`):**
   - KataCR `v0.7.13` predates **2.5 years of Clash Royale updates** (`May 2024 – Nov 2026`): zero knowledge of `Royal Chef` tower troop, `Goblin Machine`, `Goblin Demolisher`, `Goblin Curse`, `Suspicious Bush`, `Goblinstein`, `Boss Bandit`, `Berserker`, `Rune Giant`, `Spirit Empress`, `Vines`, `Void`, all **18 `-hero` cards**, and ~20 post-April-2024 `-evolution` forms.
4. **Triple-Framework Bloat & Hog-2.6 Lock-In (`VERIFIED`):**
   - Requires `torch` + `ultralytics` (AGPL-3.0) + `jax`/`flax`/`orbax` + `paddlepaddle`/`paddleocr` simultaneously (~6+ GB of conflicting Python wheels), while `CardClassifier` only knows **11 cards**.

---

## 7. Clean-Room Engineering Decision Matrix for AegisCR (`ADOPT` vs. `ADAPT` vs. `AVOID`)

Following the **Ponytail** principle (smallest clean-room implementation in `aegiscr/` with zero AGPL-3.0 runtime dependencies and zero RX 580 `WHEA-18` risk), each KataCR subsystem is mapped below to its exact disposition for AegisCR Phase 3 Remediation:

| KataCR Mechanism & Source File | Disposition | Clean-Room Design for `aegiscr/` (MIT-Compatible, Pure NumPy/OpenCV/ONNX) | Resolves AegisCR Defects & Gates |
|---|---|---|---|
| **Canonical `(576, 896)` Arena Resize Before All Vision Consumers** (`split_part.py`) | **`ADOPT (Clean-Room)`** | Slice `arena_crop` once in `VisionPipeline.update()` (`SPLIT_BBOX_222` or `SPLIT_BBOX_178`), resize **immediately** to `ARENA_CANONICAL_WH = (576, 896)` (`cv2.INTER_LINEAR`), and feed that single `(576, 896)` image to both `YOLO11sDetector` and `TowerHPReader`. | **`DEF-P3-CRIT-01`**, **`DEF-P3-CRIT-03`**, **`DEF-P3-MED-03`** -> **`G-01`**, **`G-05`** |
| **Native `padding_belong` (`bel`) Auxiliary Logit in YOLO Head** (`custom_model.py`, `custom_utils.py`) | **`ADAPT (Clean-Room v4 Training)`** | In Phase P1-4 (`yolo11s_cr` v4 training script offline), append 1 binary `bel` channel trained jointly on full-arena context; in `aegiscr/vision/detector.py` (pure ONNX Runtime, zero `ultralytics` import!), decode `bel = (pred[-1] > 0.5)` directly and retire `side_cls_32.onnx` (`-6.61 ms` CPU). Pair immediately in P0/P1 with `RoyaleBot` `own_deck` lock + HSV badge check. | **`DEF-P3-CRIT-02`**, **`DEF-P3-MED-02`** -> **`G-02`**, **`G-04`**, **`G-10`** |
| **4-Layer Z-Ordered Synthetic Compositor + Ruin/Banner/Bar Hard Negatives** (`build_dataset/generator.py`) | **`ADOPT (Offline Training Only)`** | Use clean-room RGBA compositing (adding Royal Chef turret, `"INIMIGO"`/`"30s"` banners, destroyed tower `ruin` sprites, and `level 3` HP bars) when fine-tuning `yolo11s_cr` v4; **never** substitute synthetic frames for human-annotated `datasets/aegiscr_val_v1` evaluation! | **`DEF-P3-HIGH-08`**, **`DEF-P3-MED-01`** -> **`G-03`**, **`G-04`** |
| **Strict Separation of `TOWER` / `BAR` Detections from Mobile `entities` + Bar-to-Unit Association** (`state_builder.py`) | **`ADOPT (Clean-Room)`** | Strip `TOWER_LABELS` and `*-bar` before emitting `MatchState.entities`; associate `"bar"` boxes (`dx, dy` above unit top-center) to populate real `hp_fraction` on `DetectedEntity`, and optionally hold occluded units via visible HP bar offsets (`<= 1.5 s`). | **`DEF-P3-CRIT-02`**, **`DEF-P3-HIGH-02`**, **`DEF-P3-MED-05`** -> **`G-02`**, **`G-08`** |
| **Kalman + Kuhn-Munkres ByteTrack Lifecycle & Per-Track `bel_memory` / `cls_memory` Majority Vote** (`custom_trackers.py`, `state_builder.py`) | **`ADOPT (Clean-Room)`** | Implement lightweight NumPy Kalman/velocity-clamped state + `scipy.optimize.linear_sum_assignment` (or compact Kuhn-Munkres) in `ArenaByteTracker`, pass low-conf `[0.15, 0.40)` boxes to Stage 2, prune missed `TENTATIVE` tracks immediately, and lock `team`/`card_id` via per-track vote `Counter`. | **`DEF-P3-CRIT-06`**, **`DEF-P3-CRIT-07`**, **`DEF-P3-HIGH-03`**, **`DEF-P3-HIGH-04`** -> **`G-08`**, **`G-09`** |
| **Dynamic First-Sight Tower `max_hp` Calibration & Occlusion Guard** (`reward_builder.py`) | **`ADAPT (Without PaddleOCR)`** | Adopt the `full_hp = max(observed_hp, full_hp)` calibration concept (`t = 0..5 s`) + HUD-overlap invalidation (`emote`/`clock` covering bar), **replacing** slow `PaddleOCR` with `ClashRoyaleBuildABot`'s `< 2 ms` CTC `tower_hp_digits.onnx` + `RoyaleBot`'s `< 0.5 ms` HSV bar fill & King left-badge check. | **`DEF-P3-CRIT-03`** -> **`G-05`** |
| **1-Channel Grayscale Invariance for Uncharged Hand Cards** (`classification/predict.py`) | **`ADAPT (Concept Only)`** | **Avoid** JAX/Flax 11-card `CardClassifier`; adopt grayscale/chroma-invariant matching (`CRBAB` `card_embedder.onnx` + Hungarian 1-to-1 assignment, or `RoyaleBot` dual color+grayscale inner-crop NCC) paired with separate HSV saturation `is_available` gating. | **`DEF-P3-CRIT-04`** -> **`G-06`** |
| **Dual YOLOv8-L (`detector1` + `detector2`, `333.75 MiB` ONNX) Runtime** (`combo_detect.py`) | **`AVOID (Strictly Rejected)`** | **Never deploy dual YOLOv8-L on RX 580 DirectML** — proven trigger of `WHEA-18` PCIe hardware crashes and `3.5×` latency/VRAM bloat. Retain single `yolo11s_cr.onnx` (`36.57 MiB`, `20.87 ms` DML, `197 MiB` VRAM). | Preserves **`G-10`** (`P95 <= 55 ms`, `0` crashes) |
| **Global Class-Agnostic Second-Stage NMS (`IoU = 0.60`)** (`combo_detect.py:119`) | **`AVOID`** | Only needed in KataCR to merge two overlapping detectors; in single-model `yolo11s_cr`, replace global class-agnostic Pass-2 NMS with **layer-aware NMS** (`GROUND` vs `AIR` vs `SPELL` kept separate) so stacked pushes are preserved. | **`DEF-P3-MED-01`** -> **`G-03`** |
| **Runtime `PaddleOCR`, `JAX/Flax/Orbax`, `ultralytics` Import & Linux `v4l2loopback`** | **`AVOID (Strictly Rejected)`** | Zero `ultralytics` runtime imports (avoids AGPL-3.0 contamination), zero `PaddleOCR` (`150–350 ms` CPU spikes), zero `JAX/Flax` wheel bloat, and zero Linux-only `v4l2loopback` assumptions. | **`DEF-P3-HIGH-07`** -> **`G-10`** |
