# AegisCR Phase 3 Independent Audit E: `MatchState` End-to-End Consistency

**Document ID:** `AUDIT-P3-E-MATCHSTATE`  
**Audited Pipeline Chain:** [source.py](file:///C:/Users/Renan/IA-Clash/aegiscr/capture/source.py) $\rightarrow$ [triple_buffer.py](file:///C:/Users/Renan/IA-Clash/aegiscr/capture/triple_buffer.py) $\rightarrow$ [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py) $\rightarrow$ [hud.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py) $\rightarrow$ [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py) $\rightarrow$ [belief_tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/state/belief_tracker.py) $\rightarrow$ [pending_ledger.py](file:///C:/Users/Renan/IA-Clash/aegiscr/state/pending_ledger.py) $\rightarrow$ [match_state.py](file:///C:/Users/Renan/IA-Clash/aegiscr/state/match_state.py) $\rightarrow$ [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py) $\rightarrow$ [schemas.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/schemas.py) (`MatchState`)  
**Adversarial Verification Suite:** [audit_phase3_adversarial.py](file:///C:/Users/Renan/IA-Clash/tests/audit_phase3_adversarial.py) (`TestAuditEMatchStateConsistency`, 10/10 reproducible tests passing)  
**Overall Audit Verdict:** **`FAILED`** (9 of 10 mandatory consistency invariants fail or partially fail end-to-end; produced `MatchState` snapshots exhibit severe spatial, temporal, resource, and identity contradictions unsafe for downstream RL policy or action dispatch)

---

## 1. Executive Summary Matrix — All 10 Mandatory Consistency Points

| # | Mandatory Consistency Check | Verdict | Severity | Summary of Measured Behavior |
|---:|---|---|---|---|
| **1** | **Timestamp Compatibility & `VisionPipeline.reset()`** | **`PARTIALLY VERIFIED`** (`reset()` **`VERIFIED`**, clocks/expiry **`FAILED`**) | Critical | `PendingActionLedger.clear()` **exists** ([pending_ledger.py](file:///C:/Users/Renan/IA-Clash/aegiscr/state/pending_ledger.py#L156-L159)) so `VisionPipeline.reset()` succeeds (`VERIFIED`). However, `VisionPipeline.update()` **never calls `expire_stale_actions()`** and ignores `reserved_elixir`; `FrameMetadata` mixes `time.time()` epoch with `monotonic_ns`; `MatchStateManager` mixes relative `match_time_s` (`10.0s`) with `time.time()` (`~1.79e9s`) inside `BeliefTracker`, breaking spawn deduplication (`test_e01`). |
| **2** | **Coordinate Consistency Across Resolutions & `PendingActionLedger`** | **`FAILED`** | Critical | `detector.py` applies full-screen `BoardWarp` inside an already-cropped `arena_crop`, creating a **`4.18` to `11.31` tile** mismatch vs `BoardWarp.tile_to_screen` (`576x1280`, `720x1280`, `1080x1920`), negative `y` down to `-9.31` (`is_valid()==False`), `2.66`-tile aspect-ratio drift, and broken `FIXED_TOWER_ROIS` on `720p`/`1080p` (`test_e02`). |
| **3** | **Ally vs Enemy Silent Interchange** | **`FAILED`** | Critical | Own King & Princess towers are classified `Team.ENEMY` across `41/41` frames; 1-frame `side_cls_32` flips (`HogRider` on frame `121`, `Log` on frame `81`, `tower-bar` repeatedly) create simultaneous `ALLY` + `ENEMY` duplicate tracks and inject allied cards into `known_opponent_deck` (`test_e03`). |
| **4** | **`UNKNOWN` & Low-Confidence Uncertainty Preservation** | **`PARTIALLY VERIFIED`** (new track **`VERIFIED`**, updated track **`FAILED`**) | High | Newly created `UNKNOWN` tracks keep `is_uncertain=True` (`VERIFIED`). However, matching an existing known track (`HogRider`, `conf=0.85`) to an `UNKNOWN` detection (`'bowler'`, `conf=0.60`, `det.is_uncertain=True`) or Stage 2 low-conf detection (`conf=0.31`) outputs `EntityState.is_uncertain=False` (`test_e04`). |
| **5** | **Missing Detections vs Confirmed Absences** | **`FAILED`** | High | 1st missed frame keeps dead/occluded units in `MatchState.entities` at frozen coordinates; 2nd missed frame drops `LOST` tracks completely from `MatchState.entities` (indistinguishable from death), while `TENTATIVE` misses stay active for **10 frames** (`test_e05`, `test_d02`). |
| **6** | **Impossible Velocities (`dx/dt` Spikes)** | **`FAILED`** | High | `dt_s=0.005` clamp yields `3.5 / 0.005 = 700 tiles/s` raw (`420 tiles/s` 1-step EMA), and clipped negative-`y` Stage 3 jumps (`11.9` tiles) reach **`2,380 tiles/s` raw / `1,428 tiles/s` EMA** (`200.71 tiles/s` measured on real sequence at 30 FPS) vs Clash Royale max troop speed `~2.67 tiles/s` (`test_e06`). |
| **7** | **Contradictory Identities in `MatchState`** | **`FAILED`** | Critical | (a) `EntityKind.TOWER` (`hp=800, team=ENEMY`) in `entities` contradicts `towers`; (b) duplicate cards in `hand` on **`71/169` (`42.0%`)** of frames (`3` `Musketeer`s on frame `6`); (c) hardcoded `elixir_cost=3` for all recognized cards ([hud.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L336)); (d) `BeliefTracker` re-registers the **same living enemy unit** every `1.2s`, draining `opponent_elixir_mode` to `0.00–0.42` for `42.58s` and filling `opponent_cycle_queue` with `('Tombstone',) * 4`; (e) `kind=TOWER/BUILDING` + `card_id=Skeletons` chimeras (`test_e07`). |
| **8** | **HUD Uncertainty Preservation** | **`FAILED`** | Critical | `ElixirReading.is_valid/confidence`, `TowerReading.is_valid/confidence`, and `HandReading.confidence` are **completely discarded** in `VisionPipeline.update()`. A pitch-black corrupted frame (`np.zeros`) emits `MatchState(screen_state=IN_MATCH, ally_elixir=0.0)` with 2 full-HP King Towers (`test_e08`). |
| **9** | **Stale Frame Handling (`VisionPipeline` & `RecordedMatchSource`)** | **`FAILED`** | High | `VisionPipeline.update(frame)` **never calls `frame.is_stale()`**, accepting `60,000 ms`-old frames silently. `RecordedMatchSource(max_age_ms=200)` stamps fresh `time.time()` wall-clock times (erasing true match intervals) and drops buffered frames to `None` (`stale_reads >= 1`) whenever poll intervals exceed `200 ms` (`test_e09`). |
| **10** | **`PendingActionLedger.check_confirmations` False Confirmations** | **`FAILED`** | Critical | Rejects direct `Team.ENEMY` (`VERIFIED`), **but falsely confirms** on: (a) pre-existing allied units within `3.0` tiles, (b) enemy units with a 1-frame `side_cls_32` flip to `ALLY`, (c) **any** `ActionCommand(card_id=UNKNOWN)` against any allied entity/tower-bar within `3.0` tiles, and (d) misprojected distant units while failing on true allied deployments (`err >= 4.18 > 3.0` tiles) (`test_e10`). |

---

## 2. Detailed Consistency Analysis (Points 1 to 10)

### Point (1): Timestamp Compatibility & `VisionPipeline.reset()` (`PARTIALLY VERIFIED` / `FAILED`)
- **`VisionPipeline.reset()` -> `self.pending_ledger.clear()` (`VERIFIED`):**
  - Inspected [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L45-L51) and [pending_ledger.py](file:///C:/Users/Renan/IA-Clash/aegiscr/state/pending_ledger.py#L156-L159): `PendingActionLedger.clear()` **is implemented** (`self._actions.clear(); self._reserved_elixir = 0`) and executes cleanly without `AttributeError` (`test_e01`). (Minor contract drift: `ActionDispatcher` in [interfaces.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/interfaces.py#L49) names the equivalent operation `cancel_all_pending()`, and `clear()` silently deletes in-flight `SENT` actions without logging `EXPIRED`/`REJECTED` transitions.)
- **Dual Clock Domains in `FrameMetadata` (`FAILED`):**
  - [triple_buffer.py](file:///C:/Users/Renan/IA-Clash/aegiscr/capture/triple_buffer.py#L73-L74) populates `capture_timestamp_s = time.time()` (wall-clock epoch, sensitive to NTP/OS clock steps) alongside `monotonic_ns = time.monotonic_ns()`.
  - Staleness (`FrameMetadata.age_ms`, [schemas.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/schemas.py#L36-L38)) uses `monotonic_ns`, whereas `VisionPipeline.update()` ([pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L56-L93)) drives `elapsed_s`, `ArenaByteTracker`, `BeliefTracker`, and `PendingActionLedger` from `capture_timestamp_s`.
  - If `capture_timestamp_s == 0.0` on frame 0 (e.g., `0000.00.jpg`), `if self._start_time_s == 0.0:` ([pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L57-L58)) re-triggers on frame 1, shifting `match_time_s`! Furthermore, `elapsed_s = now_s - self._start_time_s` assumes observation always begins at `0:00` of regulation (`hud.py:396` computes `time_rem = max(0.0, 180.0 - elapsed_s)`, ignoring the actual in-game clock `"Restante: 1:25"`).
- **Split-Brain Builders (`VisionPipeline` vs `MatchStateManager`) (`FAILED`):**
  1. `VisionPipeline.update()` ([pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L88-L108)) calls `check_confirmations()` **but never calls `expire_stale_actions()`** and sets `ally_elixir=elixir.value` without subtracting `pending_ledger.reserved_elixir`! Unconfirmed actions remain `ActionStatus.SENT` (`is_pending=True`) forever past the `2.5 s` timeout (`test_e01`).
  2. `MatchStateManager` ([match_state.py](file:///C:/Users/Renan/IA-Clash/aegiscr/state/match_state.py#L111-L125)) passes relative `match_time_s` (`0..300 s`) to `belief_tracker.update_time(match_time_s)`, then defaults `now = time.time()` (`~1.795e9 s`) in `step()`, passing epoch seconds to `belief_tracker.register_opponent_entities(entities, now)`. Mixing epoch and relative timestamps sets `_recent_enemy_spawns[card] = 1.795e9`, causing any subsequent relative-time call (`current_time_s - 1.795e9 < 1.2`) to suppress opponent card detection permanently (`test_e01`).

---

### Point (2): Coordinate Consistency Across Resolutions & `PendingActionLedger` (`FAILED`)
- **Root Cause — Double-Cropped `BoardWarp`:**
  - [geometry.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/geometry.py#L40-L74) defines `BoardWarp` with full-screen ratios (`top_y_ratio=0.080, bottom_y_ratio=0.780, left_x_ratio=0.035, right_x_ratio=0.965`).
  - [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L67-L68) crops the image first (`SPLIT_BBOX_222["arena"] = (0.020, 0.028, 0.960, 0.720)` or `SPLIT_BBOX_178["arena"] = (0.020, 0.015, 0.960, 0.800)`), and passes `arena_crop` (`w=553, h=922` on `576x1280`) to `detector.detect(arena_crop)`.
  - [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L370) then calls `self.warp.screen_to_tile(int(cx), int(cy), screen_w=w, screen_h=h)` using **`arena_crop` dimensions instead of full-screen dimensions**, applying the `0.080..0.780` margin a second time!
- **Measured Round-Trip Coordinate Errors (`BoardWarp.tile_to_screen` -> Crop -> `detector.screen_to_tile`, verified in `test_e02`):**

| Arena Landmark | True Target `(x, y)` | `576x1280` (`r=2.22`) Detected Tile | Error (`576x1280`) | `720x1280` (`r=1.78`) Detected Tile | `1080x1920` (`r=1.78`) Detected Tile | Error (`720p / 1080p`) |
|---|---|---|---|---|---|---|
| Ally Backline (`King`) | `(9.0, 2.0)` | `(9.02, -9.31)` (`is_valid=False`) | **`11.31 tiles`** | `(9.01, -5.55)` (`is_valid=False`) | `(9.01, -5.59)` (`is_valid=False`) | **`7.55 / 7.59 tiles`** |
| Ally Left Princess | `(3.5, 6.5)` | `(3.28, -3.07)` (`is_valid=False`) | **`9.57 tiles`** | `(3.27, 0.08)` | `(3.28, 0.03)` | **`6.43 / 6.47 tiles`** |
| Center Defense (`Cannon`) | `(9.0, 10.0)` | `(9.02, 1.79)` | **`8.21 tiles`** | `(9.01, 4.45)` | `(9.01, 4.41)` | **`5.55 / 5.59 tiles`** |
| Left Bridge Deploy | `(3.5, 15.5)` | `(3.28, 9.43)` | **`6.08 tiles`** | `(3.27, 11.33)` | `(3.28, 11.28)` | **`4.18 / 4.22 tiles`** |
| Enemy Right Princess | `(14.5, 25.5)` | `(14.76, 23.31)` | **`2.20 tiles`** | `(14.76, 23.83)` | `(14.74, 23.78)` | **`1.69 / 1.73 tiles`** |

- **Impact on `PendingActionLedger`:** Every legal allied deploy coordinate (`y <= 15.5`) suffers a **`4.18` to `11.31` tile offset**, exceeding `confirmation_radius_tiles = 3.0` across all three standard resolutions! (`test_phase3_pipeline.py:94` only passed because the test hardcoded the pre-warped output `(1.9, 14.0)` of a Hog Rider already across the river at `y_true ≈ 18.5`.)
- **Multi-Resolution HUD Failure (`FIXED_TOWER_ROIS`, `hud.py:49-56`):** `TowerHPReader` slices raw unscaled pixels `(61, 168, 163, 185)` assuming `576x896` without resizing `arena_bgr`. On real frame `85` (`0089.46.jpg`, all 6 towers alive) or frame `100` (`0105.26.jpg`, 5 towers alive), resizing to `720x1280` or `1080x1920` causes `TowerHPReader` to sample empty grass and falsely report **3 alive Princess Towers as `hp=0, is_destroyed=True`** (`test_e02`).

---

### Point (3): Ally vs Enemy Silent Interchange (`FAILED`)
- **Own Towers Classified `Team.ENEMY`:** Across all `41` audited frames (`85..125`) of `match_20261123_005933`, `side_cls_32.onnx` ([detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L300-L329)) classifies Ally `king-tower` (`(9.0, -4.1)`), Ally Left `queen-tower` (`(3.1, 0.4)`), and Ally Right `queen-tower` (`(14.9, 0.4)`) as **`Team.ENEMY` 100% of the time**.
- **Consecutive-Frame Team Flips & Duplicate Opposite-Team Tracks (`test_e03`):**
  - Because [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L119-L120) sets `cost[i, j] = 999.0` when `trk.team != det.team` and applies zero temporal voting on `team`, a 1-frame `side_cls_32` flip immediately spawns a duplicate opposite-team track while the original track stays active on its 1st missed frame!
  - **Measured on real battle (`frames 120 -> 121`):** Allied `HogRider` (`Track 69`, `Team.ALLY`) flips to `Team.ENEMY` on frame `121` (`0127.78.jpg`, `conf=0.87`), creating `Track 76` (`Team.ENEMY`). On frames `121` and `122`, `MatchState.entities` simultaneously contains **both an `ALLY` HogRider and an `ENEMY` HogRider**, and `VisionPipeline` feeds `Track 76` into `BeliefTracker`, permanently adding our own `HogRider` into `MatchState.belief.known_opponent_deck` and deducting `4` opponent elixir!
  - Identical flips occur on Allied `The Log` (`frame 80 ALLY -> frame 81 ENEMY -> frame 82 ALLY`) and Allied `tower-bar` (`Track 06` `ALLY` + `Track 15` `ENEMY` coexisting at `(3.07, -0.49)`).

---

### Point (4): `UNKNOWN` Detections & `is_uncertain` Propagation (`PARTIALLY VERIFIED` / `FAILED`)
- **Verified Path:** When a new track is initialized with `CanonicalCardID.UNKNOWN` ([detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L375) -> [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L238) -> [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L103)), `is_uncertain=True` is preserved into `EntityState` (`VERIFIED`).
- **Failed Path (`test_e04`):** In [TrackedEntity.update](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L64-L76):
  ```python
  if det.card_id != CanonicalCardID.UNKNOWN:
      self.card_id = det.card_id
  self.confidence = 0.7 * self.confidence + 0.3 * det.confidence
  ...
  self.is_uncertain = (self.confidence < 0.40) or (self.card_id == CanonicalCardID.UNKNOWN)
  ```
  When an existing track (`HogRider`, `conf=0.85`) matches an `UNKNOWN` detection (`det.card_id=UNKNOWN, conf=0.60, det.is_uncertain=True`, observed on frame `125` `'bowler'`) or a Stage 2 low-confidence detection (`det.confidence=0.31, det.is_uncertain=True`), `self.card_id` stays `HogRider` and `0.7*0.85 + 0.3*0.31 = 0.688 >= 0.40`, silently overwriting `det.is_uncertain=True` into **`EntityState.is_uncertain=False`**.

---

### Point (5): Missing Detections vs Confirmed Absences (`FAILED`)
- `MatchState.entities` provides no distinction between an active visual observation, a 1-frame occlusion/post-death ghost, a multi-frame occlusion, and a confirmed death (`test_e05`):
  - **1st miss (`time_since_update == 1`):** Unit stays in `MatchState.entities` at frozen pre-miss coordinates with `hp=800/800` (even when visibly dead in a frost nova on frame `95`).
  - **2nd miss (`time_since_update == 2`):** `TRACKED` unit transitions to `TrackState.LOST` ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L85-L86)) and **completely disappears** from `MatchState.entities` — identical to unit death — even when occluded behind `"60 Segundos Restantes"` / `"Elixir x2"` banners (`frames 111..114`), before popping back at `hp=800/800`.
  - **`TENTATIVE` miss (`0.40 <= init_conf <= 0.50`):** Never enters `LOST`, remaining in `MatchState.entities` for **9 consecutive missed frames** (`test_d02`).

---

### Point (6): Impossible Velocities (`FAILED`)
- Clash Royale troops move at `0.89` (`Slow`) to `2.67 tiles/s` (`Very Fast`).
- [ArenaByteTracker.update](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L180) clamps `dt_s = max(0.005, min(0.5, dt_s))` with zero physical speed cap:
  1. **Duplicate/burst timestamp (`dt <= 0.005 s`) + `3.5`-tile Stage 1 match:** raw `dx / dt_s = 3.5 / 0.005 = 700.0 tiles/s` (`EMA = 420.0 tiles/s` in 1 update; converges toward `700.0 tiles/s` on repeated clamps) (`test_e06`).
  2. **Clipped negative-`y` Stage 3 match:** A `LOST` track at `(9.0, -8.1)` predicts `(9.0, 0.0)` and matches a unit at `(9.0, 3.8)` (`dist = 3.8 <= 4.2` Stage 3 gate, actual jump = `11.9 tiles`), computing raw `vy = 11.9 / 0.005 = 2,380.0 tiles/s` (`EMA = 1,428.0 tiles/s` at `dt=0`, and **`200.71 tiles/s` measured on real `match_20261123_005933` `Track 39` at 30 FPS**).

---

### Point (7): Contradictory Identities & Resource Corruption in `MatchState` (`FAILED`)
Five distinct structural contradictions occur simultaneously inside `MatchState` (`test_e07`):
1. **Towers in `MatchState.entities` vs `MatchState.towers`:** Every frame emits `9–12` `EntityKind.TOWER` objects in `MatchState.entities` with `hp=800, max_hp=800, card_id=UNKNOWN`, classifying Ally towers as `Team.ENEMY` at `y = -4.1` / `-8.1`, contradicting `MatchState.towers` (`Team.ALLY`, `max_hp=4824/3052`, or `is_destroyed=True` for Ally Right Princess Tower on frames `100..125`).
2. **Duplicate Cards in `MatchState.hand`:** [CardReader.read](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L292-L344) matches each of the 4 hand slots independently with no cross-slot deduplication. Across all `169` frames of `match_20261123_005933`, **`71 / 169` frames (`42.0%`)** contain duplicate non-`UNKNOWN` cards in hand (e.g., frame `6` `0006.36.jpg` outputs `['Musketeer', 'Musketeer', 'IceSpirits', 'Musketeer']`).
3. **Hardcoded Wrong `elixir_cost` & Unchecked Elixir Availability in `MatchState.hand`:** [hud.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L333-L338) hardcodes `elixir_cost = 4 if best_card == CanonicalCardID.UNKNOWN else 3` for **every recognized card** (`HogRider=3`, `Fireball=3`, `Musketeer=3`, `Log=3`, `IceSpirits=3`, `Skeletons=3`), ignoring `CARD_ELIXIR_COSTS` ([belief_tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/state/belief_tracker.py#L12-L57)), while ignoring the `current_elixir` argument passed on line `285`!
4. **`BeliefTracker` Re-Registering Living Enemy Units Every `1.2 s`:** [BeliefTracker.register_opponent_entities](file:///C:/Users/Renan/IA-Clash/aegiscr/state/belief_tracker.py#L118-L142) deduplicates solely by `(ent.card_id, current_time_s)` within `spawn_dedup_window_s = 1.2`, **never tracking `ent.entity_id`**. Any enemy unit or building surviving `> 1.2 s` (`Tombstone`, `IceWizard`, `BabyDragon`, `Barbarians`) is repeatedly charged as a brand-new card deployment every `1.2 s`! Across frames `85..125` (`42.58 s`), `BeliefTracker` fires **36 play deductions across 41 frames**, pinning `opponent_elixir_mode` at **`0.00–0.42`** and polluting `opponent_cycle_queue` with `('Tombstone', 'Tombstone', 'Tombstone', 'Barbarians')`.
5. **Incompatible `(EntityKind, CanonicalCardID)` Chimeras:** Because `TrackedEntity.update()` mutates `card_id` without updating `kind`, real frames produce `EntityState(kind=TOWER, card_id=Skeletons)` (`Track 03, 10, 39`), `EntityState(kind=BUILDING, card_id=Skeletons)` (`Track 30`), and `EntityState(kind=TROOP, card_id=Log)` (`Track 33`).

---

### Point (8): HUD Uncertainty Preservation (`FAILED`)
- `ElixirReading`, `TowerReading`, `HandReading`, and `TimerReading` in [hud.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L64-L95) compute `confidence` and `is_valid`, **but `MatchState` ([schemas.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/schemas.py#L142-L156)) has zero fields to store them**, and [VisionPipeline.update](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L96-L110) drops them unconditionally.
- **Corrupted / Blank Frame Failure (`test_e08`):** On a pure-black frame (`np.zeros((1280, 576, 3))`) or pure-white frame (`255`):
  1. `ElixirReader` returns `ElixirReading(value=0.0, confidence=0.20, is_valid=False)`.
  2. `TowerHPReader` sees `color_frac = 0.0 < 0.04` on both King ROIs, treats both King Towers as **undamaged at `4824/4824` HP (`is_destroyed=False`)**, increments `valid_count = 6 >= 4`, and returns `is_valid=True, confidence=0.90` with `standing_kings = 2`.
  3. `FastHUD.process()` ([hud.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/hud.py#L388-L393)) hits `else: screen_state = ScreenState.IN_MATCH` (in fact, `MAIN_MENU`, `LOADING`, and `UNKNOWN` are unreachable dead enums never emitted anywhere in `hud.py`!).
  4. `VisionPipeline.update()` outputs `MatchState(screen_state=ScreenState.IN_MATCH, ally_elixir=0.0)` with 2 full-HP King Towers and 4 destroyed Princess Towers as completely certain state!

---

### Point (9): Stale Frames (`VisionPipeline.update` & `RecordedMatchSource` + `AtomicTripleBuffer`) (`FAILED`)
- **Direct `VisionPipeline.update(frame)` Boundary (`FAILED`, `test_e09`):** [pipeline.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/pipeline.py#L53-L110) never calls `frame.is_stale()` or inspects `frame.age_ms`. Passing a `60,000 ms`-stale `RawFrame` directly to `VisionPipeline.update()` increments `tick` and updates `BeliefTracker`, `ArenaByteTracker`, and `PendingActionLedger` without warning or error.
- **`RecordedMatchSource(max_age_ms=200.0)` + `AtomicTripleBuffer` Interaction (`PARTIALLY VERIFIED` / `FAILED`, `test_e09`):**
  1. `AtomicTripleBuffer.get_latest_frame()` enforces `age_ms > allowed_age -> return None` and increments `stale_reads` (`VERIFIED` on age rejection; note separately that when fresh `< max_age_ms`, `triple_buffer.py:126` re-reads the same `_read_slot_idx` without waiting if `_ready_slot_idx` was populated earlier).
  2. `RecordedMatchSource._replay_loop()` ([source.py](file:///C:/Users/Renan/IA-Clash/aegiscr/capture/source.py#L168-L169)) calls `publish_frame()`, stamping **current `time.time()`** instead of parsing the recorded frame's match timestamp (`0089.46.jpg` = `89.46 s`). Replaying `0.94 FPS` frames at default `target_fps=30.0` compresses `177.65 s` of match play into `5.6 s`, distorting `elapsed_s`, `MatchPhase`, and unit velocities by **`31.8x`**.
  3. Conversely, if `RecordedMatchSource` is run at native capture rate (`target_fps <= 2.0`, `interval >= 500 ms > max_age_ms=200 ms`) or if CPU inference (`~115 ms`) + scheduling stalls exceed `200 ms`, `get_latest_frame()` discards the frame and returns `None` (`stale_reads >= 1`).

---

### Point (10): `PendingActionLedger.check_confirmations` False Confirmations (`FAILED`)
Inspected [pending_ledger.py](file:///C:/Users/Renan/IA-Clash/aegiscr/state/pending_ledger.py#L83-L123) (`confirmation_radius_tiles = 3.0`, minimum elapsed `0.15 s`) and verified all 4 sub-cases in `test_e10` and `test_e02`:
1. **Correctly labeled `Team.ENEMY` entity (`VERIFIED`):** Rejected at line `104` (`if ent.team != 0: continue`).
2. **Enemy unit misclassified as `Team.ALLY` by `side_cls_32` (`FAILED`):** Confirmed immediately if within `3.0` tiles (Enemy Graveyard Skeletons on frames `97..103` repeatedly flip to `Team.ALLY` in real data).
3. **Pre-existing allied unit within `3.0` tiles (`FAILED`):** `check_confirmations` **never records pre-existing `entity_id`s or checks track `age_frames` / creation time**. If an allied troop or building of the same `card_id` is already within `3.0` tiles of `target`, a dropped/failed ADB tap is **falsely marked `CONFIRMED`** after `0.15 s`, unlocking `reserved_elixir` prematurely (`test_e10`).
4. **`ActionCommand(card_id=CanonicalCardID.UNKNOWN)` Wildcard Bug (`FAILED`):** Line `106`:
   ```python
   if ent.card_id != action.command.card_id and action.command.card_id != CanonicalCardID.UNKNOWN:
       continue
   ```
   Whenever `CardReader` fails to recognize a hand slot (`card_id=UNKNOWN`), dispatching that slot creates an `ActionCommand` with `card_id=UNKNOWN`, which **matches ANY `Team.ALLY` entity of ANY `card_id` — including stationary `EntityKind.TOWER` HP bars (`Track 06/36/82` at `(3.1, -0.5)`) — within `3.0` tiles** (`test_e10`)!
5. **Misprojected Units (`BoardWarp` `4.18–11.31` tile offset) (`FAILED`):** True allied deployments fail to confirm because their detected tile coordinates shift downward by `4.18–11.31` tiles (`> 3.0`), whereas unrelated allied units `6–9` tiles further up-field are misprojected downward into the `3.0`-tile confirmation circle!

---

## 3. Reproducible Adversarial Pytest Output (All 20 Tests)

Command:
```powershell
c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe -m pytest tests/audit_phase3_adversarial.py -v --tb=short
```

Verbatim Output:
```text
============================= test session starts =============================
platform win32 -- Python 3.12.0, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe
rootdir: C:\Users\Renan\IA-Clash
configfile: pyproject.toml
collecting ... collected 20 items

tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d01_single_frame_high_conf_bypasses_tentative PASSED [  5%]
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d02_tentative_track_never_transitions_to_lost_zombie_10_frames PASSED [ 10%]
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d03_frame_count_removal_invariance_across_fps PASSED [ 15%]
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d04_occlusion_1st_miss_stale_unpredicted_2nd_miss_drops_and_reappears PASSED [ 20%]
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d05_out_of_bounds_predict_clipping_spawns_duplicate_tracks_every_frame PASSED [ 25%]
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d06_greedy_linear_assignment_suboptimal_vs_hungarian PASSED [ 30%]
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d07_cross_class_and_cross_kind_identity_hijacking PASSED [ 35%]
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d08_dt_clamping_zero_negative_and_low_fps_velocity_distortion PASSED [ 40%]
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d09_uniform_hp_800_and_level_11_hallucination PASSED [ 45%]
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d10_real_sequence_85_to_125_empirical_audit PASSED [ 50%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e01_timestamp_domains_reset_clear_and_unexpired_pipeline_actions PASSED [ 55%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e02_coordinate_double_warp_mismatch_and_multiresolution_drift PASSED [ 60%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e03_ally_enemy_interchange_team_flip_duplicates_and_own_towers_enemy PASSED [ 65%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e04_unknown_and_low_conf_uncertainty_erasure_on_existing_track PASSED [ 70%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e05_missing_detections_vs_confirmed_absences_asymmetry PASSED [ 75%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e06_impossible_velocities_on_dt_clamp_and_clipped_predict_jump PASSED [ 80%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e07_contradictory_matchstate_identities_and_belief_elixir_drain PASSED [ 85%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e08_hud_uncertainty_discarded_blank_frame_looks_certain_in_match PASSED [ 90%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e09_stale_frames_accepted_by_pipeline_and_recorded_source_age_interaction PASSED [ 95%]
tests/audit_phase3_adversarial.py::TestAuditEMatchStateConsistency::test_e10_pending_ledger_false_confirmation_by_preexisting_unknown_and_misprojected_units PASSED [100%]

============================= 20 passed in 3.25s ==============================
```

---

## 4. Mandatory Architectural Remediations Before Phase 4 (Policy / Action Dispatch)

1. **Unify Monotonic Clock & Consolidate `MatchState` Assembly:** Standardize all temporal state (`FrameMetadata`, `VisionPipeline`, `ArenaByteTracker`, `BeliefTracker`, `PendingActionLedger`, `MatchStateManager`) onto `monotonic_ns / 1e9` (or explicit replay timestamp injected into `FrameMetadata`); call `pending_ledger.expire_stale_actions(now_s)` and expose `effective_ally_elixir` inside `VisionPipeline.update()`; reject stale frames (`if frame.is_stale(self.max_age_ms): raise FrameTimeoutError`).
2. **Eliminate Double-Cropped `BoardWarp` & Scale `FIXED_TOWER_ROIS`:** Convert `arena_crop`-local bbox ground-contact coordinates `(cx, y2)` back to full-screen coordinates `(crop_x0 + cx, crop_y0 + y2)` before calling `BoardWarp.screen_to_tile(..., screen_w=full_w, screen_h=full_h)`, and resize `arena_crop` to canonical `576x896` before `TowerHPReader.read()`.
3. **Track Seen `entity_id`s in `BeliefTracker` & Pre-Existing `entity_id`s in `PendingActionLedger`:**
   - `BeliefTracker` must maintain `_registered_entity_ids: Set[int]` so living enemy units/buildings are charged **at most once** over their lifetime, with spatial validation (`y >= 16.0` or global-deploy spell/miner/barrel) and multi-frame confirmation (`age_frames >= 3`) to block 1-frame `side_cls_32` flips from corrupting `known_opponent_deck`.
   - `PendingActionLedger.mark_sent()` must snapshot existing `entity_id`s and require a **newly spawned** `EntityKind.TROOP / BUILDING / SPELL` (`entity_id not in snapshot_ids`), never confirming on `EntityKind.TOWER` or pre-existing units.
4. **Fix `CardReader` Costs, Availability, & Deduplication, and Surface HUD Validity in `MatchState`:** Look up `CARD_ELIXIR_COSTS[best_card]`, enforce `is_available = is_ready and (effective_elixir >= cost)`, enforce Hungarian 1-to-1 card-to-slot assignment across the 4 hand slots (no duplicate non-Mirror cards), and add `hud_valid: bool` / `hud_confidence: float` + genuine `ScreenStateGate` (`UNKNOWN / MENU / LOADING / IN_MATCH / MATCH_OVER`) to `MatchState`.


---

## Remediation update — 2026-11-28 (`remediation/phase3-p0-p1`)

The audit above is kept as the historical baseline. Addressed since: CRIT-07 belief charged once per entity (frames 85–125 opponent elixir 0.0–0.4 → 4.8), CRIT-08 ledger expiry every tick + new-entity-only confirmation + UNKNOWN refused, CRIT-05 hud_valid, CRIT-11 single clock domain, reserved_elixir exposed.
Details, before/after numbers and remaining risks: [PHASE_3_REMEDIATION_PROGRESS.md](PHASE_3_REMEDIATION_PROGRESS.md), [PHASE_3_REMEDIATION_REPORT.md](PHASE_3_REMEDIATION_REPORT.md).
