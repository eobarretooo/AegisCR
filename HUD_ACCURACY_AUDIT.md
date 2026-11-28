# AegisCR Phase 3 Audit C: Fast HUD Reliability & Ground-Truth Accuracy Report

**Document ID:** `AUDIT-P3-HUD-001`  
**Audit Scope:** Audit C — Fast HUD Subsystem (`aegiscr/vision/hud.py`, `aegiscr/vision/pipeline.py`, `tests/test_phase3_hud.py`)  
**Auditor:** `hud-auditor`  
**Date:** November 27, 2026  
**Overall Subsystem Verdict:** **`FAILED`** (1 of 5 HUD sub-components partially viable for integer-only elixir in clean matches; 4 of 5 sub-components fail core functional, multi-resolution, and safety contracts)

---

## 1. Executive Summary

Line-by-line code inspection of [`aegiscr/vision/hud.py`](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py) paired with manual visual ground-truth annotation across **42 real screenshots** (spanning **all 7 recorded match directories** in `Referencias/RoyaleBot/runs/live_frames/`, `KataCR` battle/menu captures, `RoyaleBot` post-match/loading logs, and `Hasty-CR` native `1080x1920` and `540x960` captures) plus full-corpus sweeps (`716` `live_frames`, `18` `live_logs/*.end.png`, `58` `Hasty-CR` post-match screens, `2,000` `mumu_dataset` crops, and `6` synthetic adversarial frames) demonstrates that **`FastHUD` is not production-reliable** and that multiple mitigations claimed in [`PHASE_3_REPORT.md`](file:///C:/Users/Renan/IA-Clash/PHASE_3_REPORT.md), [`VISION_KNOWN_ISSUES.md`](file:///C:/Users/Renan/IA-Clash/VISION_KNOWN_ISSUES.md), and [`VISION_SYSTEM_DESIGN.md`](file:///C:/Users/Renan/IA-Clash/VISION_SYSTEM_DESIGN.md) **do not exist in code**.

### 1.1 Headline Measured Metrics (42 Visually Ground-Truthed Real Frames + Full-Corpus Sweeps)

| HUD Subsystem | Metric | Measured Result | Verdict |
|---|---|---|---|
| **`ElixirReader`** | Clean in-match **Integer** Elixir MAE / MaxErr (`N=28` frames) | **`0.026` MAE** / **`0.17` MaxErr** (`576x1280`: `0.029`; `1080x1920`: `0.010`) | `PARTIALLY VERIFIED` |
| **`ElixirReader`** | Clean in-match **Continuous** Elixir MAE / MaxErr (`N=28` frames) | **`0.276` MAE** / **`0.66` MaxErr** (`1080x1920`: `0.500` MAE; theoretical worst-case `0.98`) | `FAILED` (quantizes to integer pips) |
| **`ElixirReader`** | Occluded / Non-HUD / 0-Elixir behavior | Desktop popup (`0123.65.jpg`, true `~6.5`): **`0.0` (`is_valid=True, conf=0.85`)**; Real-UI `0`-elixir track: **`is_valid=False` (`track_mask=0.092`)**; Arena-only torch (`mumu_0000.jpg`): **`10.0` (`is_valid=True`)** | `FAILED` |
| **`TowerHPReader`** | **Native `576x1280`** MAE / MaxErr / Mean % Error (`30` frames, `180` towers) | **`1,071.88 HP` MAE** / **`4,824 HP` MaxErr** / **`30.62%`** of true `max_hp` (`28.63%` ratio err) | `FAILED` (unresized `553x922` crop!) |
| **`TowerHPReader`** | **Resized `720x1280`** MAE / Mean % Error (`30` frames, `180` towers) | **`1,411.43 HP` MAE** / **`41.12%`** (`38/96` standing Princess towers falsely `DESTROYED`) | `FAILED` |
| **`TowerHPReader`** | **Resized `1080x1920`** MAE / Mean % Error (`30` frames, `180` towers) | **`2,205.47 HP` MAE** / **`61.01%`** (`72/96 = 75.0%` standing Princess towers falsely `DESTROYED`) | `FAILED` |
| **`TowerHPReader`** | **Native `1080x1920`** (`Hasty-CR`, `4` frames, `24` towers) | **`1,587.67 HP` MAE** / **`5,138 HP` MaxErr** / **`35.88%`** | `FAILED` |
| **`TowerHPReader`** | **King Tower `is_destroyed` Recall** (`4` real 3-crown destroyed Kings) | **`0 / 4` (`0.0%`)** — all 4 destroyed Kings reported at **`4,824 / 4,824 HP` (`is_destroyed=False`)** | `FAILED` |
| **`CardReader`** | **Hog 2.6** 4-Card Hand ID Accuracy (`25` frames = `100` slots; `91` non-empty) | **`53 / 100` (`53.0%`)** overall; **`53 / 91` (`58.2%`)** non-empty (`HogRider`: **`0/17`**, `IceGolemite`: **`0/7`**, `Skeletons`: **`0/6`**, `EMPTY`: **`0/9`**) | `FAILED` |
| **`CardReader`** | **Hog 2.6** `NEXT_SLOT` Accuracy (`25` frames) | **`6 / 25` (`24.0%`)** | `FAILED` |
| **`CardReader`** | **Non-Hog-2.6 Deck** (`Sparky Giant Bait`, `1080x1920`, `16` hand + `4` next) | **`2 / 16` (`12.5%`)** hand (only `UNKNOWN` matches on Bandit; `0%` on known cards); **`0 / 4` (`0.0%`)** next | `FAILED` |
| **`CardReader`** | **Charged vs Uncharged (`is_available`)** Accuracy (`116` hand slots) | **`79 / 116` (`68.1%`)** overall — Charged: `58/58` (`100%`), **Uncharged grayscale: `16/44` (`36.4%`)**, **Empty slots: `0/9` (`0.0%`, all `True`!)** | `FAILED` |
| **`CardReader`** | **Card `elixir_cost` Accuracy** / **Duplicate-in-Hand Rate** | **`13 / 107` (`12.1%`)** cost accuracy; **`12 / 29` (`41.4%`)** frames have duplicate cards in 4-card hand | `FAILED` |
| **`ScreenState`** | Classification Accuracy (`42` GT + `18` `live_logs` + `58` `Hasty-CR` + `6` synth) | `29/29` (`100%`) `IN_MATCH`, **`0 / 13` (`0.0%`) non-match GT**, **`0 / 18` `live_logs`**, **`1 / 58` `Hasty-CR` (accidental bug)**, **`0 / 6` synthetic** | `FAILED` |
| **`TimerPhaseReader`** | Visual Clock MAE / MaxErr (`N=29` frames using file `elapsed_s`) | **`7.25 s` MAE** / **`23.12 s` MaxErr**; **`0` pixels read from image**; Overtime rules wrong by `60 s` | `FAILED` |

---

## 2. Verification Matrix Against Phase 3 Documentation Claims

| Source Document | Claimed Feature / Mitigation | Actual Implementation in `aegiscr/vision/hud.py` | Status |
|---|---|---|---|
| `PHASE_3_REPORT.md:18,50` | CPU `FastHUD` executes in `< 15 ms` without OCR (`ElixirReader`, `TowerHPReader`, `CardReader`, `FastHUD`) | Pure OpenCV/NumPy routines execute in ~`10.5 ms` CPU (see `VISION_PERFORMANCE_REVALIDATION.md`), zero OCR | **`VERIFIED`** (latency only) |
| `PHASE_3_REPORT.md:33` | `hud.py` exports/implements `TimerPhaseReader` | **No `TimerPhaseReader` class exists** in `hud.py` or `aegiscr/vision/__init__.py`; lines `395-411` subtract `elapsed_s` from `180.0` | **`FAILED`** |
| `hud.py:98` | `ElixirReader`: *"Continuous 0.0..10.0 elixir reader directly from magenta fill bar"* | Charging partial pips have `H ≈ 110.7` (blue-violet blend over `H ≈ 107.4` track), failing `H >= 132`; outputs quantize to integer pip edges (`1.01, 2.02, 3.02, ...`) | **`FAILED`** |
| `VISION_KNOWN_ISSUES.md:13` (**VIS-001**) | `TowerHPReader`: *"Left-anchor check verifies dark level badge box on left edge before reading fill fraction; falls back to 100% when undamaged."* | **Zero badge check exists.** `hud.py:156-160` blindly slices `bw * 0.26 : bw * 0.95`; `hud.py:202` checks `color_frac < 0.04` over the whole crop | **`FAILED`** |
| `VISION_KNOWN_ISSUES.md:14` (**VIS-002**) | `CardReader`: *"Multi-scale template matching runs both RGB and grayscale templates; saturation threshold ($S \ge 42$) marks `is_available=False`."* | **Zero multi-scale and zero grayscale matching exist.** `hud.py:321-325` runs single-scale (`56x72` vs `48x56`) 3-channel BGR `cv2.matchTemplate` only; `S >= 42` fails on `63.6%` of grayscale cards | **`FAILED`** |
| `VISION_KNOWN_ISSUES.md:15` (**VIS-003**) | `ElixirReader` / `ScreenState`: *"ScreenState classifier checks that at least 2 king towers are present and hand has valid cards before accepting elixir value."* | `hud.py:388-393` **never inspects `hand`** at all, falls back to `ScreenState.IN_MATCH` in `else:`, and `pipeline.py:102` copies `elixir.value` into `MatchState` unconditionally | **`FAILED`** |
| `VISION_KNOWN_ISSUES.md:24` & `VISION_BENCHMARKS.md:6` | *"Optimized for `576x1280` (native MuMu 2.22) and `1080x1920` (1.78 aspect ratio)."* | `FIXED_TOWER_ROIS` (`hud.py:49-56`) uses hardcoded `576x896` pixel ints on unresized `arena_crop` (`553x922` on `576x1280`; `1037x1536` on `1080x1920`), breaking both resolutions | **`FAILED`** |
| `VISION_SYSTEM_DESIGN.md:189-193, 205-274` | `card_embedder.onnx` (110+ cards), `elixir_digits.onnx`, `timer_digits.onnx`, `tower_hp_digits.onnx` dynamic Level 1–15 calibration | None of these 4 ONNX models exist or are called; `CardReader` loads 12 `.jpg` files from `Referencias/`, and `TowerHPReader` hardcodes Level 11 (`3052` / `4824`) | **`FAILED`** |

---

## 3. Subsystem-by-Subsystem Code & Empirical Audit

### 3.1 `ElixirReader` ([`aegiscr/vision/hud.py:97-129`](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L97-L129))

#### Code Mechanics
1. Slices `strip = hand_bgr[int(h * 0.81) : int(h * 0.93), int(w * 0.275) : int(w * 0.965)]` (`397 x 23 px` on `576x1280`; `745 x 40 px` on `1080x1920`).
2. Thresholds HSV magenta: `132 <= H <= 174`, `S >= 90`, `V >= 110`, requiring column density `col_fill = magenta.mean(axis=0) > 0.35` (`hud.py:110-116`).
3. If `np.any(col_fill)`, computes `frac = float(filled_cols[-1] + 1) / float(len(col_fill))` (`hud.py:123-124`) — taking the **rightmost** column index anywhere in the strip without checking left-to-right contiguity.
4. If `not np.any(col_fill)`, computes `track_mask = (hsv[:, :, 2] >= 20) & (hsv[:, :, 2] <= 100)` and sets `is_valid = float(track_mask.mean()) > 0.40`, `confidence = 0.85 if is_valid else 0.20` (`hud.py:119-121`).

#### Defect Analysis & Empirical Proofs

1. **Failure of Continuous Fractional Elixir Reading (`FAILED` on continuous claim; `VERIFIED` on discrete integer pips `1..10`)**:
   - Across all **`716` real frames** in `Referencias/RoyaleBot/runs/live_frames/`, `ElixirReader` outputs only discrete pip-boundary values on >91% of frames: `3.02` (`163` frames), `2.02` (`162` frames), `4.03` (`79` frames), `1.01` (`49` frames), `5.04` (`44` frames), `6.05` (`35` frames), `0.0` (`29` frames), `8.04` (`24` frames), `7.0` (`18` frames), `4.01` (`17` frames), `9.02` (`10` frames).
   - **Pixel-level HSV proof** on `match_20261122_230243/0030.64.jpg` (true visual elixir = `3.55`, reported = `3.02`):
     - Completed pips 1–3 (`x = 15%..29.5%` of strip): `H = 148.8–149.2`, `S = 140.2–159.9`, `V = 204.9–249.0` -> **passes** `H in [132, 174]`.
     - Charging partial pip 4 (`x = 30.5%..33%` of strip): Clash Royale renders charging progress as translucent pink blended over the navy-blue bar background (`H = 107.3, S = 244.1, V = 122.1`), shifting the charging region to **`H = 107.9–110.7, S = 170.1–239.2, V = 121.9–160.6`** -> **100% rejected by `H >= 132`**.
   - **Ground-Truth Error (`N=28` clean in-match frames)**:
     - **Vs. True Integer Elixir**: MAE = **`0.026`**, Max Absolute Error = **`0.17`** (`576x1280` `N=24`: `0.029` MAE; `1080x1920` `N=4`: `0.010` MAE). Pip divider gaps (~2 px dark vertical lines) explain the tiny `+0.01..+0.05` systematic offset at integer boundaries (`1.01, 2.02, 3.02, 4.03, 5.04, 6.05`).
     - **Vs. True Continuous Elixir**: MAE = **`0.276`**, Max Absolute Error = **`0.66`** on sampled GT frames (`1080x1920`: `0.500` MAE), and up to **`0.98` elixir underestimation** immediately prior to each pip completion.

2. **Rightmost-Column (`filled_cols[-1]`) Discontinuity Vulnerability (`FAILED`)**:
   - Because `hud.py:124` uses `filled_cols[-1]` instead of measuring a contiguous left-anchored run or mean column fill, **any isolated magenta object near the right side of the strip hallucinates `9.x–10.0` elixir**:
     - On `Referencias/RoyaleBot/runs/mumu_dataset/images/mumu_1795743535840_0000.jpg` through `0009.jpg` (`576x896` arena-only crops), pip 1 has `0.0%` magenta, yet the pink arena torch glow at the bottom-right corner (`x ≈ 95%`) satisfies `col_fill > 0.35`, causing `ElixirReader` to output **`value=10.0, is_valid=True`**.
     - On `random_noise_576x1280`, random magenta pixels at `x = 94.5%` output **`value=9.45, confidence=0.80, is_valid=True`**.

3. **Inverted `0`-Elixir Track Gate & Desktop Occlusion Hallucination (`FAILED`)**:
   - At `0` elixir (`not np.any(col_fill)`), `hud.py:119` checks `(V >= 20) & (V <= 100)` ("dark purple/gray track"). In reality, Clash Royale's empty elixir bar is **bright navy-blue (`H = 107.4, S = 244.1, V = 113.9–123.0`)**! Constructing an exact `0`-elixir Clash Royale HUD bar from real empty pips (`0030.64.jpg` pips 6–9) yields `track_mask.mean() = 0.0924 < 0.40`, returning **`ElixirReading(value=0.0, confidence=0.20, is_valid=False)`** (falsely marking genuine `0` elixir invalid!).
   - Conversely, on `match_20261123_065614/0123.65.jpg`, a dark Windows taskbar thumbnail (`train_yolo11_v3_colab.ipynb`) occluded the elixir bar while the player actually had **`~6.5` elixir** (all 4 cards charged; next frame `0124.71.jpg` = `7.30`). Because the dark popup had `V in [20, 100]`, `ElixirReader` returned **`value=0.0, confidence=0.85, is_valid=True`** (`6.50` elixir error with high confidence!).
   - Similarly, on `match_20261123_065614/0161.81.jpg` (3-crown defeat, HUD retracted into dark stadium seats) and `mid_gray_576x1280` (`BGR = 60`), `ElixirReader` returned **`value=0.0, confidence=0.85, is_valid=True`**.

4. **Animations, Flashes, `10` Elixir Text, & Card-Selection Preview Brackets (`PARTIALLY VERIFIED`)**:
   - **`10` Elixir (`match_20261123_065614/0004.15.jpg`)**: White `"A barra de elixir está cheia!"` text covers the middle rows of the strip, but top/bottom magenta borders stay above `35%` column height -> reads `10.0` (`conf=0.969`).
   - **Card-Selection Cost Bracket (`0132.33.jpg`, `battle_576x1280.png`)**: White cost-preview outline on pips 2–5 / 3–6 leaves interior magenta intact -> reads `5.04` (true `5.50`) and `6.02` (true `6.20`).
   - **White Pip-Completion Flash (`match_20261123_102038/0046.51.jpg`)**: When pip 1 flashes white upon reaching `1`, upper-half magenta density drops to **`0.007`** (`S < 90`), barely surviving via bottom pink glow (`conf=0.724`). A full-height white flash on pip `k` drops `S < 90` across all rows of pip `k`, causing `filled_cols[-1]` to step backward by `1.0` elixir.

5. **Silent Discard of `is_valid` and `confidence` in `VisionPipeline` (`FAILED`)**:
   - [`aegiscr/vision/pipeline.py:102`](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L102) writes `ally_elixir=elixir.value` directly into `MatchState`, discarding `elixir.is_valid` and `elixir.confidence`. Blank, occluded, or post-match frames inject `ally_elixir=0.0` as certain ground truth into downstream policy/state consumers.

---

### 3.2 `TowerHPReader` ([`aegiscr/vision/hud.py:47-60, 131-238`](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L47-L238))

#### Finding C-TOWER-1: Unresized `arena_crop` Passed to Fixed `576x896` Pixel Boxes (`CRITICAL` — `FAILED`)

`hud.py:47-56` defines `FIXED_TOWER_ROIS` in absolute integer pixels with the comment `# Calibrated tower bar bounding boxes inside 576x896 arena view`. However, `FastHUD.process` (`hud.py:372-373, 380`) slices `arena_crop` directly from `frame_bgr` using fractional `SPLIT_BBOX_222` or `SPLIT_BBOX_178` **and never resizes `arena_crop` to `(576, 896)`**:

| Input Frame (`WxH`) | Aspect `r` | Split Table | Actual `arena_crop` (`WxH`) | `own_left` Actual Crop vs Expected Bar | `own_right` Actual Crop vs Expected Bar | `own_king` Actual Crop vs Expected Bar |
|---|---|---|---|---|---|---|
| **`576x1280`** (Native MuMu) | `2.222` | `SPLIT_BBOX_222` | **`553 x 922`** | `(63,698,164,724)` vs `(60,718,157,745)` (**`-20 px` high!**) | `(417,698,517,724)` vs `(400,718,496,745)` (**`+17 px` right, `-20 px` high!**) | `(218,848,355,868)` vs `(209,872,340,893)` (**`-24 px` high — misses bar completely!**) |
| **`720x1280`** (HD 16:9) | `1.778` | `SPLIT_BBOX_178` | **`691 x 1024`** | Shifted `-12 px` X, **`-99 px` Y** | Shifted **`-83 px` X, `-99 px` Y** | Shifted `-43 px` X, **`-121 px` Y** |
| **`1080x1920`** (FHD 16:9) | `1.778` | `SPLIT_BBOX_178` | **`1037 x 1536`** | Shifted `-50 px` X, **`-498 px` Y** | Shifted **`-333 px` X, `-498 px` Y** | Shifted `-174 px` X, **`-605 px` Y (above river!)** |
| **`540x960`** (qHD 16:9) | `1.778` | `SPLIT_BBOX_178` | **`519 x 768`** | Shifted `+7 px` X, `+100 px` Y | Shifted `+42 px` X, `+100 px` Y | `y=848:868 > 768` -> **`crop.size == 0` -> OMITTED (`len(towers)==5`)!** |

**Concrete Impact Even on Native `576x1280` (`match_20261122_230243/0000.00.jpg`, t=0s, all 6 towers undamaged):**
- Because `arena_crop` is `553x922` instead of `576x896`, `own_left` (`y=698..724`) and `own_right` (`y=698..724`) land **20 pixels above** the ally Princess HP bars—clipping the small blue crossbow/shirt pixels on the tower roof! `color_frac >= 0.02` triggers, `col_ok` fails inside `bar`, and `_calculate_fill_fraction` returns its fallback `0.10`, reporting **both full-health `3,052 HP` ally Princess towers at `305 HP` (`2,747 HP` error on frame 0!)**—including on `frames[10]` of `tests/test_phase3_hud.py`, which passed only because `test_phase3_hud.py:60-63` checked `t.hp == t.max_hp` **exclusively for `TowerSlot.KING`**!
- Similarly, `own_king` (`y=848..868`) sits **24 pixels above** the ally King HP bar (`y=872..893`). Whenever Own King takes damage (`4011/4824` in `005514/0088.43.jpg`, `4830/5832` in `005933/0133.08.jpg`, `4504/4824` in `065614/0083.48.jpg`, `2284/5832` in `005933/0177.65.jpg`), `TowerHPReader` misses the bar (`color_frac < 0.04`) and reports **`4824/4824` (`is_active=False`)**—unless a blue troop walks over `(218,848,355,868)` (`0030.64.jpg`, Ice Golem behind King), which makes an undamaged `4824` King drop to **`482 HP`** (`4,342 HP` error)!
- For `enemy_right`, the `+17 px` rightward shift clips `26%` off the left and runs past the right end of the HP bar into pink arena floor, turning a full `3052 HP` tower into **`2256 HP`** (`796 HP` error on frame 0!).

**Concrete Impact on Native `1080x1920` (`guard_blocked_083825.png`, t=10s, all 6 towers at 100% HP):**
- `ENEMY LEFT_PRINCESS`: `0 / 3052` (`is_destroyed=True` — **false crown!**)
- `ALLY LEFT_PRINCESS`: `0 / 3052` (`is_destroyed=True` — **false crown!**)
- `ALLY RIGHT_PRINCESS`: `0 / 3052` (`is_destroyed=True` — **false crown!**)
- `ENEMY KING`: `914 / 4824` (`is_active=True` — **4,918 HP error!**)
- `ENEMY RIGHT_PRINCESS`: `1415 / 3052` (**1,912 HP error!**)

#### Finding C-TOWER-2: Mathematical Impossibility of Detecting Destroyed King Towers (`CRITICAL` — `FAILED`)

1. **When a King tower is genuinely destroyed** (rubble, no HP bar rendered—observed in `0119.47.jpg`, `0174.84.jpg`, `0161.81.jpg`, `0108.13.jpg`), `color_frac < 0.04` enters `hud.py:202-206`:
   ```python
   if color_frac < 0.04:
       hp_ratio = 1.0
       is_active = False
       is_destroyed = False
   ```
   Every destroyed King tower is unconditionally reported at **`100%` HP (`4,824 / 4,824`, `is_destroyed=False`)** -> **`0 / 4` (`0.0%`) recall** and **`4,824 HP` error**.
2. **Even when a King tower is actively dying (`1%..5%` HP)**, `hud.py:208-210` sets `is_destroyed = (hp_ratio <= 0.05)` where `hp_ratio = _calculate_fill_fraction(crop, team)`:
   - If `not np.any(col_ok)` (`hud.py:166-167`), `_calculate_fill_fraction` returns **`0.10` (`> 0.05`)** -> `is_destroyed = False`.
   - For `own_king`, `crop` has `137 x 20 = 2,740` pixels; reaching `color_frac >= 0.04` (`hud.py:202`) requires **`>= 110` colored pixels**. Because the fill strip inside the `20 px` crop is ~`10 px` tall, `110` pixels requires **`>= 11` filled columns** out of `n_cols = 95`, giving `run / 95 >= 11 / 95 = 0.1158 > 0.05`!
   - Therefore, **no genuine left-anchored King HP bar can ever satisfy both `color_frac >= 0.04` and `hp_ratio <= 0.05`**. The *only* input that triggers `is_destroyed = True` on a King tower is **off-bar right-side color noise** where the first `max(3, int(95 * 0.08)) = 7` columns of `bar` are empty (`misses == 7 -> break -> run == 0 -> np.clip(0.0, 0.05, 1.0) == 0.05`) while right-side/border color exceeds `4%` of `crop` (observed as false positives on `1080x1920` and `20261120_104230_m001.png`).

#### Finding C-TOWER-3: Hardcoded Level 11 Max HP (`3052` / `4824`) & Non-Standard Tower Troops (`HIGH` — `FAILED`)

`hud.py:59-60` hardcodes `PRINCESS_MAX_HP_LVL11 = 3052` and `KING_MAX_HP_LVL11 = 4824`. Even within the workspace's own recorded datasets:
- **`match_20261123_005933`** (the primary Phase 3 benchmark match!) has **Level 13 towers** (`3,668` Princess / `5,832` King) -> immediate **`616 HP` (`16.8%`)** Princess error and **`1,008 HP` (`17.3%`)** King error at 100% health.
- **`match_20261123_102022` & `match_20261123_102038`** feature **Level 11 Royal Chef** (`2,703` max HP on enemy Princess towers, plus a yellow/blue pancake meter directly above Enemy King!).
- **`Hasty-CR` (`guard_blocked_083825.png`, `bars_degraded_084016.png`)** features **Level 13 Dagger Duchess** (`3,327` max HP) and Level 13 King (`5,832` max HP).

#### Complete Multi-Resolution Tower HP Evaluation Summary

| Evaluation Condition | Towers Evaluated | Missing Towers | HP MAE | Max Abs Error | Mean % Error (of True `max_hp`) | Level-11 MAE | Non-Level-11 MAE | Princess Destroyed `(TP/FP/FN/TN)` | King Destroyed `(TP/FP/FN/TN)` |
|---|---|---|---|---|---|---|---|---|---|
| **Native `576x1280` (All 30 tower frames)** | `180` | `0` | **`1,071.88`** | `4,824` | **`30.62%`** | `1,009.41` | `1,196.82` | `24 / 4 / 0 / 92` | **`0 / 0 / 4 / 56`** |
| **Native `576x1280` (25 in-match frames)** | `150` | `0` | **`1,026.88`** | `4,342` | **`30.11%`** | `950.58` | `1,170.67` | `14 / 2 / 0 / 84` | `0 / 0 / 0 / 50` |
| *Ablation: `576x1280` + `resize(576,896)`* | `180` | `0` | `506.26` | `4,824` | `13.33%` | `371.99` | `774.78` | `24 / 2 / 0 / 94` | `0 / 0 / 4 / 56` |
| **Resized `720x1280` (30 frames)** | `180` | `0` | **`1,411.43`** | `4,824` | **`41.12%`** | `1,117.96` | `1,998.37` | `23 / 38 / 1 / 58` | `0 / 0 / 4 / 56` |
| **Resized `1080x1920` (30 frames)** | `180` | `0` | **`2,205.47`** | `4,342` | **`61.01%`** | `2,229.61` | `2,157.20` | **`24 / 72 / 0 / 24`** | `2 / 1 / 2 / 55` |
| **Native `1080x1920` (`Hasty-CR`, 4 frames)** | `24` | `0` | **`1,587.67`** | `5,138` | **`35.88%`** | N/A | `1,587.67` | `9 / 3 / 0 / 4` | `0 / 1 / 0 / 7` |
| **Resized `540x960` (30 frames)** | `150` | **`30` (`own_king`)** | **`1,734.35`** | `3,668` | **`53.62%`** | `1,460.23` | `2,250.94` | `11 / 24 / 13 / 72` | `0 / 0 / 0 / 30` |

**Per-Slot MAE on Native `576x1280`:** `own_left = 1,781.8 HP` (median `2,747.0 HP`), `own_right = 1,395.2 HP` (median `1,409.0 HP`), `enemy_right = 1,206.9 HP` (median `997.5 HP`), `own_king = 1,153.0 HP`, `enemy_left = 842.6 HP`, `enemy_king = 252.0 HP`.

---

### 3.3 `CardReader` ([`aegiscr/vision/hud.py:240-352`](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L240-L352))

#### Structural & Algorithmic Defects (`FAILED`)

1. **Hardcoded Absolute Local Paths (`hud.py:250-253`)**: Hardcodes `c:\Users\Renan\IA-Clash\Referencias\ClashRoyaleBuildABot\tests\data\cards` and `c:\Users\Renan\IA-Clash\Referencias\Hasty-CR\vendor\ClashRoyaleBuildABot\clashroyalebuildabot\images\cards`. If `Referencias/` is absent, `self.templates` is silently `{}` (`0` templates), returning `CanonicalCardID.UNKNOWN` for every slot while still setting `is_valid=True` (`hud.py:350`).
2. **12-Card Template Ceiling (`hud.py:255-268`)**: Only **12 filenames** are mapped in `file_to_card`, ignoring the remaining **127 card icons** already sitting in `Referencias/Hasty-CR/.../images/cards` (139 files) and leaving 36 of the 48 playable `CanonicalCardID` enum members permanently unmatchable (`0%` recall on `Sparky`, `MinionHorde`, `Arrows`, `Zap`, `MegaMinion`, etc.).
3. **Dead Parameters (`known_deck`, `current_elixir`)**: `self.known_deck` (`hud.py:244`) and `current_elixir` (`hud.py:285`) are never referenced anywhere in `CardReader`. Neither constrains template matching to the 8-card deck nor gates `is_available` against card elixir cost!
4. **Hardcoded Dummy Elixir Cost (`hud.py:336`)**: Sets `elixir_cost=4 if best_card == CanonicalCardID.UNKNOWN else 3`. Across our `107` non-empty ground-truth hand cards, **elixir cost accuracy is `13 / 107` (`12.1%`)**—every 1-elixir (`Skeletons`, `IceSpirits`), 2-elixir (`IceGolemite`, `Log`, `Zap`), 4-elixir (`HogRider`, `Musketeer`, `Fireball`), 5-elixir (`Giant`, `MinionHorde`), and 6-elixir (`Sparky`) recognized card is assigned cost `3`!
5. **No Bijective / Unique Slot Assignment (`hud.py:323-329`)**: Each slot independently picks `argmax` over the 12 templates. Consequently, **`12 / 29` (`41.4%`) of evaluated in-match frames contain duplicate non-`UNKNOWN` cards simultaneously in the 4-card hand** (e.g., two `Cannon`s when `Cannon` and `HogRider` are both in hand!).
6. **Mismatched Template Crop vs Search Aspect & Zero Grayscale Handling (`hud.py:281-282, 321-325`)**:
   - Reference icons are cropped to `[18%..74% H, 16%..84% W]` and resized to `(48, 56)`, while full hand slot boxes (including card border, top evolution diamond tab, and bottom pink elixir teardrop!) are resized to `(56, 72)` and matched in **raw 3-channel BGR** (contrary to VIS-002's false claim of multi-scale RGB + grayscale matching).
   - **Catastrophic Per-Card Confusion on Hog 2.6 (`25` frames = `100` hand slots + `25` next slots)**:
     - `HAND:HogRider`: **`0 / 17` (`0.0%`)** -> misclassified `12x` as `Cannon`, `2x` `unknown`, `1x` `Giant`, `1x` `Fireball`, `1x` `Log`!
     - `HAND:IceGolemite`: **`0 / 7` (`0.0%`)** -> misclassified **`7 / 7` times as `Knight`**! *(Note: this exact bug tricked the Phase 3 author into writing `# In match_20261123_005933 hand has Musketeer, Knight, IceSpirits, Cannon` in `tests/test_phase3_hud.py:76`, when `0010.58.jpg` visually holds `Musketeer, IceGolemite, IceSpirits, Fireball`!)*
     - `HAND:Skeletons` (normal + Evolution): **`0 / 6` (`0.0%`)** -> misclassified as `IceGolemite` (`3x`), `Knight` (`1x`), `IceSpirits` (`1x`), `unknown` (`1x`).
     - `HAND:EMPTY` (recently played empty blue slot): **`0 / 9` (`0.0%`)** -> misclassified **`9 / 9` times as `Musketeer` with `is_available=True`**!
     - `HAND:Musketeer`: **`8 / 14` (`57.1%`)** -> `8/8` (`100%`) when charged in color, **`0 / 6` (`0.0%`) when grayscale uncharged** (all `6` grayscale Musketeers misclassified as `Giant`!).
     - Only `Fireball` (`18/18`), `Log` (`9/9`), `Cannon` (`8/8`), and `IceSpirits` (`5/5`) matched reliably in hand; `NEXT_SLOT` achieved only **`6 / 25` (`24.0%`)** because `HAND_SLOT_BOXES[0]` (`0.047, 0.590, 0.100, 0.365`) has a completely different framing scale than slots 0–3.
7. **Broken `sat_mean >= 42.0` Availability Flag (`hud.py:315-316`)**:
   - Because `HAND_SLOT_BOXES` (`hud.py:41-44`) includes the **bright blue HUD background border** and **magenta elixir cost drop** at the bottom of each card, grayscale uncharged cards have `sat_mean` ranging from **`20.9` to `60.7` (median `44.8`)**!
   - **Measured `is_available` Accuracy (`116` hand slots)**:
     - Charged cards: **`58 / 58` (`100.0%`)** (`sat_mean = 98.8..178.9`), Raised: `4/4`, Evo Charged: `1/1`.
     - **Uncharged Grayscale cards**: **`16 / 44` (`36.4%`)** -> **`28 / 44` (`63.6%`) of unplayable grayscale cards are falsely marked `is_available=True`**!
     - **Empty Blue Card Slots**: **`0 / 9` (`0.0%`)** -> empty blue slots have `sat_mean = 242.3..252.8` (`>> 42.0`), so **`100%` of empty slots are marked `is_available=True` (`Musketeer`)**!
     - `NEXT_SLOT`: also marked `is_available=True` even though upcoming cards cannot be played.
8. **Hardcoded `is_valid=True` (`hud.py:350`)**: Returns `is_valid=True` unconditionally on pure black frames, loading screens, menus, and end-of-match banners.

---

### 3.4 `ScreenState` Classifier ([`aegiscr/vision/hud.py:384-393`](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L384-L393))

#### Exhaustive Branch Trace (`FAILED`)

Lines `385-393` of `hud.py` constitute the entire screen-state classifier:
```python
standing_kings = sum(
    1 for t in towers.towers if t.slot == TowerSlot.KING and not t.is_destroyed
)
if standing_kings >= 2 and (elixir.is_valid or elixir.value > 0.0):
    screen_state = ScreenState.IN_MATCH
elif standing_kings == 0 and not elixir.is_valid:
    screen_state = ScreenState.MATCH_OVER
else:
    screen_state = ScreenState.IN_MATCH
```

1. **Three `ScreenState` Enum Values Are Permanently Unreachable Dead Code**:
   - `ScreenState` (`primitives.py:34-40`) defines `UNKNOWN (0)`, `IN_MATCH (1)`, `MAIN_MENU (2)`, `MATCH_OVER (3)`, and `LOADING (4)`.
   - **`UNKNOWN`, `MAIN_MENU`, and `LOADING` never appear anywhere in `hud.py` or `pipeline.py`** (including falsifying `VISION_KNOWN_ISSUES.md:26`'s claim that `VisionPipeline` emits `ScreenState.UNKNOWN` on stream disconnect).
2. **`ScreenState.MATCH_OVER` Is Practically Unreachable on Real Screens**:
   - Reaching line `391` (`ScreenState.MATCH_OVER`) requires **`standing_kings == 0` AND `not elixir.is_valid`**.
   - As proven in §3.2 (Finding C-TOWER-2), any screen without King HP bars (blank black, pure white, loading splash `94%`, `VS` intro banner, Deck Collection menu, `"Fim da partida!"` banner, or post-match Crown Summary) yields `color_frac < 0.04` on both King ROIs -> `is_destroyed = False` -> **`standing_kings == 2`** -> falls into line `389` or line `393` (`else:`) -> **`ScreenState.IN_MATCH`**!
   - Even if one King somehow hit the right-side noise bug (`standing_kings == 1`), line `392` (`else:`) **still returns `ScreenState.IN_MATCH`**!

#### Empirical Confusion Matrix Across 124 Real & Synthetic Non-Battle / Battle Frames

| Test Set | True State | Frame Count | Predicted `IN_MATCH` | Predicted `MATCH_OVER` | Predicted `LOADING` / `MAIN_MENU` / `UNKNOWN` | Accuracy |
|---|---|---|---|---|---|---|
| Ground-Truth In-Match (`576x1280` & `1080x1920`) | `IN_MATCH` | `29` | `29` | `0` | `0` | `100.0%` |
| Ground-Truth Match-Over (`Fim da partida!` + Crowns) | `MATCH_OVER` | `8` | **`8`** | **`0`** | `0` | **`0.0%`** |
| Ground-Truth Loading (`94%` Splash + `VS` Shields) | `LOADING` | `4` | **`4`** | `0` | **`0`** | **`0.0%`** |
| Ground-Truth Main Menu (`check_576x1280.png` Decks) | `MAIN_MENU` | `1` | **`1`** | `0` | **`0`** | **`0.0%`** |
| All `Referencias/RoyaleBot/runs/live_logs/*.end.png` | `LOADING` / `MATCH_OVER` | `18` | **`18`** | **`0`** | `0` | **`0.0%`** |
| All `Hasty-CR/tmp/live/matches/20261120_*.png` (`540x960`) | `MATCH_OVER` | `58` | **`57`** | `1`* | `0` | **`1.7%`** |
| Synthetic Adversarial (`black`, `white`, `gray`, `noise`, `red`, `cyan`) | `UNKNOWN` | `6` | **`6`** | `0` | **`0`** | **`0.0%`** |

*\*Note on the lone `1/58` `MATCH_OVER` output (`20261120_104230_m001.png`, `540x960`): caused purely by two compounding bugs—at `540x960`, `own_king` is out-of-bounds (`crop.size == 0`) and omitted from `towers.towers`, while falling red confetti hit the right edge of `enemy_king` with its left 7 columns empty (`run=0 -> hp_ratio=0.05 -> is_destroyed=True`), accidentally yielding `standing_kings == 0`.*

---

### 3.5 `TimerPhaseReader` ([`aegiscr/vision/hud.py:395-411`](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L395-L411))

#### Code Audit (`FAILED`)
1. **Zero Visual Pixels Read**: Despite `PHASE_3_REPORT.md:33` listing `TimerPhaseReader` in `hud.py` and `VISION_SYSTEM_DESIGN.md:236-245` specifying `timer_digits.onnx` over a `40x64` top-right crop, `FastHUD.process` (`hud.py:396-411`) **never touches `frame_bgr`**. It computes `time_rem = max(0.0, 180.0 - elapsed_s)` from the caller's float `elapsed_s` (`now_s - self._start_time_s` in `VisionPipeline.update`, `pipeline.py:56-59`) and stamps a **hardcoded `confidence=0.95`**.
2. **Systematic Clock Drift & Delayed Phase Transitions on Real Matches (`N=29` frames)**:
   - Even when attaching at frame 0 (`0000.00.jpg`) of a newly started match (`match_20261122_230243`, `005514`, `005933`, `102022`), the pre-control intro animation consumes **`~6.0 seconds`**, so the visible clock at `elapsed_s = 0.0` is already **`2:54` (`174.0 s`)**, not `3:00` (`180.0 s`).
   - On `match_20261123_102038/0000.00.jpg`, capture attached **`23.0 seconds`** into the match (`Restante: 2:37` = `157.0 s`).
   - Across all `29` ground-truth in-match frames, `TimerReading.time_remaining_s` exhibits **`7.25 s` MAE** and **`23.12 s` Max Error** against the visible top-right clock.
   - **Real Phase-Classification Failures**:
     - `match_20261123_005933/0118.37.jpg` (`Restante: 0:56`, giant `"Elixir x2"` banner across river): `elapsed_s = 118.37 s < 120.0` -> predicts **`SINGLE_ELIXIR`** (`rem = 61.63 s`, `conf = 0.95`) instead of **`DOUBLE_ELIXIR`**!
     - `match_20261123_102038/0099.88.jpg` (`Restante: 0:57`, giant `"Elixir x2"` banner): `elapsed_s = 99.88 s < 120.0` -> predicts **`SINGLE_ELIXIR`** (`rem = 80.12 s`, `conf = 0.95`). Because `match_102038` ended at `0108.13.jpg`, **`FastHUD` missed `100%` of the Double Elixir phase in that match**, starving `BeliefTracker` (`pipeline.py:84`) by `2x` on opponent elixir regeneration!
3. **Wrong Clash Royale Overtime Rules (`hud.py:396-405`)**:
   - Standard 1v1 Clash Royale has `0..120 s` = `1x` (`SINGLE_ELIXIR`), `120..180 s` (final regular minute) = `2x` (`DOUBLE_ELIXIR`), **`180..240 s` (Overtime minute 1, clock reset to `2:00 -> 1:00`) = `2x` (`DOUBLE_ELIXIR`)**, **`240..300 s` (Overtime minute 2, `1:00 -> 0:00`) = `3x` (`TRIPLE_ELIXIR`)**, and **`>= 300 s` = `TIEBREAKER`**.
   - `hud.py:396-405` clamps `time_remaining_s = 0.0` for all `elapsed_s >= 180.0` (losing the 120-second Overtime countdown completely), prematurely enters `TRIPLE_ELIXIR` at `180.0 s` (**60 seconds early**), and prematurely enters `TIEBREAKER` at `240.0 s` (**60 seconds early**).
4. **Zero Replay-Speed / Pause / Stale-Frame Invariance**: Passing an identical static image with `elapsed_s = 10` vs `elapsed_s = 250` changes `phase` from `SINGLE_ELIXIR` to `TIEBREAKER` at `confidence = 0.95`.

---

## 4. Complete 42-Frame Visual Ground-Truth Evaluation Log

All 42 frames below were directly inspected visually (`read_file` on raw `.jpg`/`.png` assets) and evaluated deterministically via `scratch/hud/evaluate_hud.py`:

| # | Image Path (`Referencias/...`) | Res | True Screen | Pred Screen | True Clock / Phase | Pred Rem / Phase | True Elixir (Int / Cont) | Pred Elixir (`valid`) | True Towers `(EK, EL, ER / OK, OL, OR)` | Pred Towers `(EK, EL, ER / OK, OL, OR)` | Hand ID Correct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `.../match_20261122_230243/0000.00.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `174s` `1x` | `180.0s` `1x` | `8` / `8.35` | `8.04` (`T`) | `4824,3052,3052 / 4824,3052,3052` | `4824,3052,2256 / 4824,305,305` | `2/4` |
| 2 | `.../match_20261122_230243/0015.19.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `159s` `1x` | `164.8s` `1x` | `1` / `1.20` | `1.01` (`T`) | `4824,3052,3052 / 4824,3052,3052` | `4824,3052,2256 / 4824,305,305` | `2/4` |
| 3 | `.../match_20261122_230243/0030.64.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `143s` `1x` | `149.4s` `1x` | `3` / `3.55` | `3.02` (`T`) | `4824,3052,2893 / 4824,3052,3052` | `4824,3052,2079 / 482,153,221` | `2/4` |
| 4 | `.../match_20261122_230243/0041.49.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `132s` `1x` | `138.5s` `1x` | `1` / `1.40` | `1.01` (`T`) | `4824,3052,2893 / 4824,473,2236` | `4824,3052,2079 / 4824,0,305` | `1/4` |
| 5 | `.../match_20261122_230243/0060.98.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `113s` `1x` | `119.0s` `1x` | `2` / `2.35` | `2.02` (`T`) | `4824,3052,2893 / 4824,0,2236` | `4824,3052,2079 / 4824,0,305` | `2/4` |
| 6 | `.../match_20261122_230243/0119.47.jpg` | `576x1280` | `MATCH_OVER` | **`IN_MATCH`** | End | `60.5s` `1x` | N/A | `0.0` (`F`) | `4824,3052,2893 / 0,0,0` | `4824,3052,2079 / 4824,0,0` | N/A |
| 7 | `.../match_20261123_005509/0000.00.jpg` | `576x1280` | `LOADING` | **`IN_MATCH`** | 94% Load | `180.0s` `1x` | N/A | `0.0` (`F`) | N/A | `4824,0,0 / 4824,305,0` | N/A |
| 8 | `.../match_20261123_005514/0000.00.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `174s` `1x` | `180.0s` `1x` | `8` / `8.30` | `8.04` (`T`) | `4824,3052,3052 / 4824,3052,3052` | `4824,3052,2256 / 4824,305,305` | `3/4` |
| 9 | `.../match_20261123_005514/0044.17.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `132s` `1x` | `135.8s` `1x` | `2` / `2.15` | `2.02` (`T`) | `4824,1150,3052 / 4824,3052,3052` | `4824,1513,2256 / 4824,305,305` | `1/4` |
| 10 | `.../match_20261123_005514/0088.43.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `86s` `1x` | `91.6s` `1x` | `3` / `3.45` | `3.02` (`T`) | `4824,1150,3052 / 4011,0,3052` | `4824,1513,2256 / 4824,0,305` | `2/4` |
| 11 | `.../match_20261123_005514/0132.33.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `42s` `2x` | `47.7s` `2x` | `5` / `5.50` | `5.04` (`T`) | `4824,516,3017 / 4011,0,1096` | `4824,619,2212 / 4824,0,305` | `3/4` |
| 12 | `.../match_20261123_005514/0174.84.jpg` | `576x1280` | `MATCH_OVER` | **`IN_MATCH`** | End | `5.2s` `2x` | N/A | `0.0` (`F`) | `4824,199,3017 / 0,0,0` | `4824,153,2212 / 4824,0,0` | N/A |
| 13 | `.../match_20261123_005933/0000.00.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `174s` `1x` | `180.0s` `1x` | `8` / `8.30` | `8.04` (`T`) | `5832,3668,3668 / 5832,3668,3668` | `4824,3052,2256 / 4824,305,305` | `3/4` |
| 14 | `.../match_20261123_005933/0010.58.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `163s` `1x` | `169.4s` `1x` | `8` / `8.30` | `8.04` (`T`) | `5832,3668,3668 / 5832,3668,3668` | `4824,3052,2256 / 4824,305,305` | `3/4` |
| 15 | `.../match_20261123_005933/0043.98.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `130s` `1x` | `136.0s` `1x` | `1` / `1.05` | `1.01` (`T`) | `5832,3668,3509 / 5832,3668,1891` | `4824,3052,2123 / 4824,305,305` | `2/4` |
| 16 | `.../match_20261123_005933/0088.45.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `86s` `1x` | `91.6s` `1x` | `2` / `2.15` | `2.02` (`T`) | `5832,2516,3509 / 5832,2982,1537` | `4824,2508,2123 / 4824,305,305` | `1/4` |
| 17 | `.../match_20261123_005933/0118.37.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `56s` **`2x`** | `61.6s` **`1x`** | `3` / `3.45` | `3.02` (`T`) | `5832,2516,3509 / 4830,2766,0` | `4824,2508,2123 / 4824,305,0` | `1/4` |
| 18 | `.../match_20261123_005933/0133.08.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `41s` `2x` | `46.9s` `2x` | `3` / `3.30` | `3.02` (`T`) | `5832,1940,3509 / 4830,2766,0` | `4824,1858,2123 / 4824,305,0` | `3/4` |
| 19 | `.../match_20261123_005933/0177.65.jpg` | `576x1280` | `MATCH_OVER` | **`IN_MATCH`** | End | `2.4s` `2x` | N/A | `0.0` (`F`) | `5832,1940,3509 / 2284,0,0` | `4824,769,2123 / 4824,0,0` | N/A |
| 20 | `.../match_20261123_065614/0004.15.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `169s` `1x` | `175.9s` `1x` | `10` / `10.00` | `10.0` (`T`) | `4824,3052,3052 / 4824,3052,3052` | `4824,3052,2256 / 4824,305,305` | `3/4` |
| 21 | `.../match_20261123_065614/0083.48.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `90s` `1x` | `96.5s` `1x` | `2` / `2.15` | `2.02` (`T`) | `4824,3052,2700 / 4504,3052,0` | `4824,3052,1902 / 4824,305,0` | `2/4` |
| 22 | `.../match_20261123_065614/0123.65.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `50s` `2x` | `56.4s` `2x` | Occl (`~6.5`) | **`0.0` (`T`)** | `4824,3052,2066 / 4504,0,0` | `4824,3052,1371 / 4824,0,0` | `2/4` |
| 23 | `.../match_20261123_065614/0124.71.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `49s` `2x` | `55.3s` `2x` | `7` / `7.30` | `7.03` (`T`) | `4824,3052,2066 / 4504,0,0` | `4824,3052,1371 / 4824,0,0` | `2/4` |
| 24 | `.../match_20261123_065614/0161.81.jpg` | `576x1280` | `MATCH_OVER` | **`IN_MATCH`** | End | `18.2s` `2x` | N/A | **`0.0` (`T`)** | `4824,3017,2066 / 0,0,0` | `4824,3052,1371 / 4824,0,0` | N/A |
| 25 | `.../match_20261123_102022/0000.00.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `174s` `1x` | `180.0s` `1x` | `8` / `8.30` | `8.04` (`T`) | `4824,2703,2703 / 4824,3052,3052` | `4824,3052,2256 / 4824,305,305` | `1/4` |
| 26 | `.../match_20261123_102038/0000.00.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `157s` `1x` | **`180.0s`** `1x` | `6` / `6.25` | `6.05` (`T`) | `4824,2703,2703 / 4824,3052,2177` | `4824,3052,2256 / 4824,305,305` | `2/4` |
| 27 | `.../match_20261123_102038/0046.51.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `111s` `1x` | **`133.5s`** `1x` | `1` / `1.00` | `1.01` (`T`) | `4824,1752,2703 / 4824,3052,0` | `4824,2331,2256 / 4824,305,0` | `2/4` |
| 28 | `.../match_20261123_102038/0054.71.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `103s` `1x` | **`125.3s`** `1x` | `1` / `1.35` | `1.01` (`T`) | `4824,1752,2703 / 4824,3052,0` | `4824,2331,2256 / 4824,305,0` | `2/4` |
| 29 | `.../match_20261123_102038/0099.88.jpg` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `57s` **`2x`** | **`80.1s` `1x`** | `3` / `3.05` | `3.02` (`T`) | `4824,1752,2703 / 3420,0,0` | `4824,2331,2256 / 4824,0,0` | `2/4` |
| 30 | `.../match_20261123_102038/0108.13.jpg` | `576x1280` | `MATCH_OVER` | **`IN_MATCH`** | End | `71.9s` `1x` | N/A | `0.0` (`F`) | `4824,1752,2703 / 0,0,0` | `4824,2331,2256 / 4824,0,0` | N/A |
| 31 | `KataCR/logs/battle_576x1280.png` | `576x1280` | `IN_MATCH` | `IN_MATCH` | `122s` `1x` | `122.0s` `1x` | `6` / `6.20` | `6.02` (`T`) | `5832,3668,3668 / 5832,3668,1241` | `4824,3052,2256 / 4824,305,305` | `2/4` |
| 32 | `.../guard_blocked_083825.png` | `1080x1920` | `IN_MATCH` | `IN_MATCH` | `170s` `1x` | `170.0s` `1x` | `9` / `9.45` | `9.01` (`T`) | `5832,3327,3327 / 5832,3668,3668` | **`914,0,1415 / 4824,0,0`** | `1/4`* |
| 33 | `.../bars_degraded_084016.png` | `1080x1920` | `IN_MATCH` | `IN_MATCH` | `59s` `2x` | `59.0s` `2x` | `1` / `1.35` | `1.01` (`T`) | `5645,0,3327 / 3105,0,0` | **`241,0,0 / 4824,0,0`** | `0/4` |
| 34 | `.../bars_degraded_101354.png` | `1080x1920` | `IN_MATCH` | `IN_MATCH` | `46s` `2x` | `46.0s` `2x` | `5` / `5.55` | `5.04` (`T`) | `5379,0,3241 / 4445,0,0` | **`482,0,0 / 4824,0,0`** | `1/4`* |
| 35 | `.../bars_degraded_154733.png` | `1080x1920` | `IN_MATCH` | `IN_MATCH` | `35s` `2x` | `35.0s` `2x` | `4` / `4.65` | `3.99` (`T`) | `5832,0,3668 / 5462,0,0` | **`694,0,0 / 4824,0,0`** | `0/4` |
| 36 | `KataCR/logs/check_576x1280.png` | `576x1280` | `MAIN_MENU` | **`IN_MATCH`** | Menu | `180.0s` `1x` | N/A | `0.0` (`F`) | N/A | `4824,305,0 / 4824,305,305` | N/A |
| 37 | `KataCR/logs/live_check.png` | `540x960` | `LOADING` | **`IN_MATCH`** | VS Intro | `180.0s` `1x` | N/A | `0.0` (`F`) | N/A | `4824,0,0 / [5 towers]` | N/A |
| 38 | `.../match_hog_2_6_20261122_092255.end.png` | `576x1280` | `LOADING` | **`IN_MATCH`** | VS Intro | `180.0s` `1x` | N/A | `0.0` (`F`) | N/A | `4824,0,305 / 4824,0,0` | N/A |
| 39 | `.../match_hog_2_6_20261123_005509.end.png` | `576x1280` | `LOADING` | **`IN_MATCH`** | VS Intro | `180.0s` `1x` | N/A | `0.0` (`F`) | N/A | `4824,0,0 / 4824,0,0` | N/A |
| 40 | `.../match_hog_2_6_20261123_005933.end.png` | `576x1280` | `MATCH_OVER` | **`IN_MATCH`** | Crowns | `0.0s` `3x` | N/A | `0.0` (`F`) | N/A | `4824,153,0 / 4824,0,0` | N/A |
| 41 | `.../20261120_084103_m001.png` | `540x960` | `MATCH_OVER` | **`IN_MATCH`** | Crowns | `0.0s` `3x` | N/A | `0.0` (`F`) | N/A | `4824,153,1637 / [5 towers]` | N/A |
| 42 | `.../20261120_161335_m002.png` | `540x960` | `MATCH_OVER` | **`IN_MATCH`** | Crowns | `0.0s` `3x` | N/A | `0.0` (`F`) | N/A | `4824,0,0 / [5 towers]` | N/A |

*\*On #32 and #34 (`Sparky Giant Bait`), the single "correct" slot was `Bandit` (absent from `CanonicalCardID`) falling below `0.28` into `UNKNOWN`; `0 / 13` slots holding valid `CanonicalCardID` cards (`Sparky`, `MinionHorde`, `Arrows`, `Zap`, `MegaMinion`, `Giant`) were recognized.*

---

## 5. Prioritized Engineering Remediation Plan (Phase 3 Fix Gate)

1. **`P0` — Normalize `arena_crop` & Replace Hardcoded Tower Logic (`TowerHPReader`)**:
   - Resize `arena_crop` to `(576, 896)` (or convert `FIXED_TOWER_ROIS` to normalized `[0, 1]` coordinates separately calibrated for `SPLIT_BBOX_222` and `SPLIT_BBOX_178`) before slicing tower ROIs.
   - Implement genuine left-anchor gold crown-badge presence verification (`H in [18, 32], S >= 110, V >= 140` on the left `26%` of each tower ROI): when the crown level badge is absent on a King tower (`0119.47.jpg`, `0174.84.jpg`, `0161.81.jpg`, `0108.13.jpg`), mark `is_destroyed=True, hp=0`; when present with no HP bar, mark `hp=max_hp, is_active=False`.
   - Implement dynamic initial tower HP / level calibration (`t=0..3 s` digit reader or crown-level digit classifier + Tower Troop lookup for Princess / Royal Chef / Dagger Duchess / Cannoneer across Levels 1–15) as specified in `VISION_SYSTEM_DESIGN.md` §3.2.5.
2. **`P0` — Build Real Visual `ScreenState` Gate Before Arena/HUD Downstream Consumption**:
   - Classify `IN_MATCH`, `MATCH_OVER` (`Fim da partida!`, `"Vencedor!"`, `"OK"`/`"Jogar de novo"` buttons), `LOADING` (`VS` shield, bottom loading progress bar), `MAIN_MENU` (bottom 5-tab navigation bar), and `UNKNOWN` (blank/corrupted frames) from dedicated HUD anchor features with 3-frame temporal hysteresis before trusting `ElixirReader`, `TowerHPReader`, or `CardReader`.
   - Propagate `is_valid` / `confidence` flags (or hold last valid HUD reading with decayed confidence) in `VisionPipeline` instead of overwriting `MatchState.ally_elixir = 0.0` on occluded/invalid frames.
3. **`P0` — Rebuild `CardReader` Without `Referencias/` Dependency**:
   - Vendor canonical self-contained card templates/embeddings inside `aegiscr/assets/` covering all active cards + Evolutions + an explicit `CanonicalCardID.EMPTY` detector (blue crown-slot hue/template check).
   - Crop strictly the inner portrait region (excluding the blue slot border and bottom magenta elixir teardrop) so grayscale uncharged cards have `sat_mean < 25` (`100%` separation from charged cards), match in grayscale/edge-normalized space (or metric CNN embedding) so grayscale uncharged cards retain identity, map true canonical elixir costs per `CanonicalCardID`, enforce `current_elixir >= card.elixir_cost` on `is_available`, and use Hungarian assignment to prevent duplicate cards in hand.
4. **`P1` — Fix `ElixirReader` Continuity, Fractional Pip Hue, & `0`-Elixir Track Check**:
   - Measure **left-anchored contiguous run** across the 10 pips (bridging 2–3 px pip dividers only) to eliminate the `filled_cols[-1]` right-edge hallucination (`mumu_0000.jpg` -> `10.0`).
   - Add secondary detection for the charging partial pip (`H in [108, 132], V >= 145` relative to the `H ≈ 107, V ≈ 122` empty navy track) and test navy-blue empty track (`H in [100, 116], S >= 180, V in [95, 140]`) for valid `0`-elixir detection.
5. **`P1` — Implement Visual `TimerPhaseReader`**:
   - Read the top-right `Restante: M:SS` clock digits and `x2`/`x3` elixir badge directly from `frame_bgr` with monotonic FSM filtering, and fix Overtime phase boundaries (`180..240 s` = `DOUBLE_ELIXIR`, `240..300 s` = `TRIPLE_ELIXIR`, `>= 300 s` = `TIEBREAKER`).

---

## 6. Reproducibility Artifacts

- **Evaluation & Ground-Truth Script (42 visually annotated real frames + full-corpus + multi-resolution sweeps):** `C:\Users\Renan\.gemini\antigravity\brain\6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8\scratch\hud\evaluate_hud.py`
- **Deep Pixel / HSV / Confusion-Matrix Diagnostics Script:** `C:\Users\Renan\.gemini\antigravity\brain\6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8\scratch\hud\deep_diagnostics.py`
- **Dataset Census Script:** `C:\Users\Renan\.gemini\antigravity\brain\6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8\scratch\hud\survey_datasets.py`
- **Execution Command:**
  ```powershell
  c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe C:\Users\Renan\.gemini\antigravity\brain\6bdd67b1-9a15-41af-955c-3a5a8f7e1ec8\scratch\hud\evaluate_hud.py
  ```
- **Workspace Integrity:** Zero edits made to `aegiscr/`, `Referencias/`, or `tests/`.


---

## Remediation update — 2026-11-28 (`remediation/phase3-p0-p1`)

The audit above is kept as the historical baseline. Addressed since: CRIT-03 tower HP (ratio error 7.1 → 0.9 points on 51 hand-read towers; level configured), CRIT-04 hand (98.1 % id with known deck, 0 duplicates, cost from catalog), HIGH-06 / CRIT-05 elixir validity and fail-closed ScreenState (end screens IN_MATCH 18/18 → 0/18), CRIT-11 clock (exact on 55/56, leave-one-match-out) and x2 phase (56/56).
Details, before/after numbers and remaining risks: [PHASE_3_REMEDIATION_PROGRESS.md](PHASE_3_REMEDIATION_PROGRESS.md), [PHASE_3_REMEDIATION_REPORT.md](PHASE_3_REMEDIATION_REPORT.md).
