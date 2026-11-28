# AegisCR Phase 3 Independent Audit D: Tracking Reliability (`ArenaByteTracker`)

**Document ID:** `AUDIT-P3-D-TRACKING`  
**Target Module:** [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py) (`ArenaByteTracker`, `TrackedEntity`, `_compute_cost_matrix`, `_linear_assignment`)  
**Cross-Audited Reports:** [TRACKING_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/TRACKING_EVALUATION.md), [PHASE_3_REPORT.md](file:///C:/Users/Renan/IA-Clash/PHASE_3_REPORT.md), [VISION_KNOWN_ISSUES.md](file:///C:/Users/Renan/IA-Clash/VISION_KNOWN_ISSUES.md), [VISION_SYSTEM_DESIGN.md](file:///C:/Users/Renan/IA-Clash/VISION_SYSTEM_DESIGN.md)  
**Adversarial Verification Suite:** [audit_phase3_adversarial.py](file:///C:/Users/Renan/IA-Clash/tests/audit_phase3_adversarial.py) (`TestAuditDTrackerReliability`, 10/10 reproducible tests passing)  
**Overall Audit Verdict:** **`FAILED`** (Production-blocking defects in track lifecycle, association optimality, identity preservation, coordinate boundary clipping, velocity estimation, and false tower/bar track proliferation)

---

## 1. Executive Verdict & Claims Revalidation Matrix

All claims in [TRACKING_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/TRACKING_EVALUATION.md) and [PHASE_3_REPORT.md](file:///C:/Users/Renan/IA-Clash/PHASE_3_REPORT.md) were audited against source code in [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py) and empirically evaluated on a **manually visually annotated 41-frame contiguous combat sequence** from `match_20261123_005933` (`frames[85..125]`, filenames `0089.46.jpg` through `0132.04.jpg`, spanning `42.58 s` of live battle from match clock `1:25` to `0:42`).

| Claim / Subsystem Aspect | Source Claim | Empirical Finding | Status | Severity |
|---|---|---|---|---|
| **Kalman Filter Motion Model** | *"Kalman multi-object tracker"* ([PHASE_3_REPORT.md](file:///C:/Users/Renan/IA-Clash/PHASE_3_REPORT.md#L19)) | No Kalman filter, state covariance, or innovation gating exists. Uses fixed `0.6 / 0.4` EMA velocity smoothing ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L57-L61)). | **`FAILED`** | Medium |
| **Hungarian Optimal Assignment** | *"Hungarian bipartite matching correctly disambiguated each entity"* ([TRACKING_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/TRACKING_EVALUATION.md#L60)) | `_linear_assignment` ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L133-L152)) is greedy `np.argsort`, not Kuhn-Munkres. Proven suboptimal on 2-track crossing (`test_d06`), causing missed tracks and false duplicate track creation. | **`FAILED`** | High |
| **Candidate Track Debouncing (`TENTATIVE`)** | *"$N=3$ of $M=5$ frames before entering MatchState"* ([VISION_SYSTEM_DESIGN.md](file:///C:/Users/Renan/IA-Clash/VISION_SYSTEM_DESIGN.md#L354)) | `conf > 0.50` immediately enters `TRACKED` on 1 single frame ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L237)); `0.40 <= conf <= 0.50` enters `TENTATIVE`, which is **also** returned by `update()` ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L257)) and **never transitions to `LOST`** on miss ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L85)), lingering as an active ghost for **10 consecutive frames** (`test_d01`, `test_d02`). | **`FAILED`** | Critical |
| **Time-Consistent Track Removal** | *"Exactly $N=10$ missed frames"* ([TRACKING_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/TRACKING_EVALUATION.md#L39)) | Frame-count pruning (`max_lost_frames=10`, [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L250)) is verified in code, **failing** time invariance: retains dead tracks `0.30 s` at 30 FPS vs **`9.00–10.65 s`** at `~1 FPS` (`test_d03`). | **`FAILED`** | High |
| **Occlusion Recovery & Position Continuity** | *"100% recovery after 2-frame occlusion"* ([TRACKING_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/TRACKING_EVALUATION.md#L37)) | 1st miss stays `TRACKED` at **frozen un-predicted coordinates**; 2nd miss transitions to `LOST` and **vanishes** from `update()` output; Stage 3 revives if within `4.2` tiles of `1*dt_s` projection (`test_d04`). | **`PARTIALLY VERIFIED`** | High |
| **Out-of-Bounds `predict()` Clipping** | *"$\hat{y} = \text{clip}(y + v_y\Delta t, 0, 32)$"* ([TRACKING_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/TRACKING_EVALUATION.md#L16)) | Because [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L370) emits negative `y` (`-4.06` to `-8.17`), `predict()` clips `y` to `0.0` (`dist = 8.12 > 4.2`), spawning **26 duplicate tracks in 26 frames** for `king-tower-bar` (`test_d05`, `test_d10`). | **`FAILED`** | Critical |
| **Identity Persistence & Class Locking** | *"ID Switch Rate: 0.02 switches/unit/match; HogRider Track #12 persisted 35 frames"* ([TRACKING_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/TRACKING_EVALUATION.md#L36-L50)) | Unconditional `card_id` overwrite ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L64-L65)) and immutable `kind` cause cross-class/cross-kind hijacking (`TOWER -> Skeletons`, `Cannon -> Skeletons`). Measured **6 IDSW** on 14 non-swarm objects (`0.43/unit`, **21.4x** worse than claimed) and **83 track IDs** across 41 frames (`test_d07`, `test_d10`). | **`FAILED`** | Critical |
| **Velocity EMA & `dt_s` Clamping** | *"EMA $\alpha=0.6$, jitter $< 0.4$ tiles/s"* ([TRACKING_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/TRACKING_EVALUATION.md#L38)) | `dt_s = max(0.005, min(0.5, dt_s))` ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L180)) spikes velocity to **`360–1,428 tiles/s`** on `dt <= 0` or clipped Stage 3 jumps, and inflates velocity **`2.0x`** at `1 FPS` (`test_d08`, `test_e06`). | **`FAILED`** | High |
| **Entity Health & Level Estimation** | Coarse discrete HP conversion ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L89-L106)) | Hardcodes `hp=800, max_hp=800, level=11` for **all** entities (Skeletons, Golems, Spells like `The Log`, and Towers) because `hp_fraction=1.0` everywhere (`test_d09`). | **`FAILED`** | High |
| **CPU Execution Speed** | `< 2.0 ms / frame` ([TRACKING_EVALUATION.md](file:///C:/Users/Renan/IA-Clash/TRACKING_EVALUATION.md#L40)) | Pure NumPy/Python tracker executes in `< 1.0 ms` per frame on Ryzen 5 5500X3D. | **`VERIFIED`** | Low |

---

## 2. Deep-Dive Code Audit (`aegiscr/vision/tracker.py`)

### 2.1 Track Creation & The `TENTATIVE` Zombie Bug (`FAILED` — Critical)
- **Immediate `TRACKED` promotion (`tracker.py:237`):**
  ```python
  state=TrackState.TRACKED if det.confidence > 0.50 else TrackState.TENTATIVE,
  ```
  Any 1-frame false positive above `0.50` confidence (e.g., death smoke, crown banner, or spell flash) immediately enters `TrackState.TRACKED` on frame 1 (`age_frames=1`), bypassing multi-frame confirmation.
- **Unfiltered `TENTATIVE` return (`tracker.py:257`):**
  ```python
  return [t for t in self.tracks if t.state in (TrackState.TRACKED, TrackState.TENTATIVE)]
  ```
  `update()` returns `TENTATIVE` tracks identically to `TRACKED` tracks, exposing unconfirmed 1-frame detections (`0.40 <= conf <= 0.50`) directly to `MatchState.entities`, `BeliefTracker`, and `PendingActionLedger`.
- **The `TENTATIVE` 10-Frame Zombie Defect (`tracker.py:81-87`):**
  ```python
  def mark_missed(self) -> None:
      self.time_since_update += 1
      self.age_frames += 1
      if self.state == TrackState.TRACKED and self.time_since_update >= 2:
          self.state = TrackState.LOST
      self.is_uncertain = True
  ```
  Because `mark_missed()` checks `if self.state == TrackState.TRACKED`, a track initialized in `TrackState.TENTATIVE` (`0.40 <= conf <= 0.50`) that is **never detected again** **never transitions to `TrackState.LOST`**. It remains `TrackState.TENTATIVE` across `time_since_update = 1, 2, ..., 9` and is emitted as an active entity in `MatchState.entities` for **10 consecutive frames** (verified by `test_d02` and observed in real battle on `Track 25`, `Track 43` `Goblins` at `conf=0.42`, and `Track 49` `Skeletons` at `conf=0.47`). Ironically, a `0.45`-confidence false positive pollutes `MatchState.entities` **5x longer** (10 frames) than a `0.95`-confidence false positive (2 frames).

### 2.2 Frame-Count Track Removal vs Wall-Clock Time (`FAILED` — High)
- In [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L250-L254), dead tracks are removed strictly when `t.time_since_update >= self.max_lost_frames` (`10` frames), ignoring `timestamp_s`.
- Verified across frame rates (`test_d03`):
  - **30 FPS (`dt = 0.033s`):** survives 9 missed frames = **`0.300 s`** (removed at `0.333 s`) — too short to survive a `0.5 s` Fireball/deploy smoke occlusion.
  - **4 FPS (`dt = 0.25s`):** survives **`2.250 s`** (removed at `2.50 s`).
  - **2 FPS (`dt = 0.50s`):** survives **`4.500 s`** (removed at `5.00 s`).
  - **1 FPS (`dt = 1.00s`):** survives **`9.000 s`** (removed at `10.00 s`).
  - **0.94 FPS (`match_20261123_005933` native capture rate, `dt ≈ 1.065s`):** survives **`~9.6 s`** (removed at `~10.65 s`), allowing dead units (`Cannon` `Track 30`, `IceSpirit` `Track 35`, `Skeletons` `Track 38`) to sit dormant in `LOST` state for 7–9 seconds and hijack newly deployed units in Stage 3.

### 2.3 Occlusion Recovery & Frozen-Position Kinematics (`PARTIALLY VERIFIED` — High)
- **1st Missed Frame (`time_since_update == 1`):** `TRACKED` track remains `TrackState.TRACKED` in `update()` output, with `is_uncertain = True`, **but `mark_missed()` does not advance `self.position` by `self.velocity * dt_s`**. The entity freezes in place for 1 frame.
- **2nd Missed Frame (`time_since_update == 2`):** Transitions to `TrackState.LOST` and **disappears completely** from `update()` return list (and `MatchState.entities`).
- **Stage 3 Re-identification (`tracker.py:214-220`):**
  1. Matches `lost_tracks` only against `unmatched_dets_high` (`conf >= 0.40`), ignoring `dets_low`.
  2. `_compute_cost_matrix` calls `trk.predict(dt_s)` using **a single frame's `dt_s`** rather than `(trk.time_since_update + 1) * dt_s` ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L116)). A troop occluded for `k` frames is predicted only `1` frame ahead of its pre-occlusion freeze point.
  3. Upon revival (`tracker.py:54-55`), `vx = (det.x - self.position.x) / dt_s` divides the **total `(k+1)`-frame displacement** by **1-frame `dt_s`**, inflating velocity by `(k+1)x` (`test_d04`).

### 2.4 Out-of-Bounds `predict()` Clipping Self-Mismatch (`FAILED` — Critical)
- [TrackedEntity.predict](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L45-L49) clips predicted coordinates to `[0.0, 18.0] x [0.0, 32.0]`:
  ```python
  new_x = float(np.clip(self.position.x + self.velocity[0] * dt_s, 0.0, 18.0))
  new_y = float(np.clip(self.position.y + self.velocity[1] * dt_s, 0.0, 32.0))
  ```
- However, [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L370) applies full-screen `BoardWarp` inside an already-cropped `arena_crop`, producing unclipped coordinates down to `y = -8.17` (`king-tower-bar` at `(8.98, -8.12)`, `king-tower` at `(8.98, -4.06)`, `skeleton` in Graveyard down to `(11.61, -5.45)`).
- On the very next frame, `predict()` clips `(8.98, -8.12)` to `(8.98, 0.0)`. Distance to the stationary detection `(8.98, -8.12)` becomes **`8.12 tiles > 3.5` (Stage 1) and `> 4.2` (Stage 3)**.
- **Result (`test_d05`, `test_d10`):** Stationary `king-tower-bar` (`frames 100..125`) fails to match itself on every frame, spawning **26 distinct track IDs in 26 frames**, emitting **2 simultaneous active `TOWER` tracks** per frame and accumulating **8 `LOST` tracks** continuously. Similarly, Ally `king-tower` (`y = -4.06`) fails Stage 1 (`4.06 > 3.5`) and only matches Stage 3 (`4.06 <= 4.2`) after turning `LOST`, cycling **3 parallel tracks (`Track 01`, `Track 14`, `Track 20`)** for a single stationary King Tower!

### 2.5 Greedy `_linear_assignment` vs True Hungarian Assignment (`FAILED` — High)
- [_linear_assignment](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L133-L152) flattens `cost_matrix` with `np.argsort(cost_matrix, axis=None)` and greedily assigns lowest-distance pairs without backtracking.
- **Adversarial Proof (`test_d06`):**
  - `Track 1` at `(5.0, 10.0)`, `Track 2` at `(7.0, 10.0)`; `Det 0` at `(5.8, 10.0)`, `Det 1` at `(2.0, 10.0)` (`thresh = 3.5`).
  - Cost matrix:
    $$\mathbf{C} = \begin{bmatrix} 0.8 & 3.0 \\ 1.2 & 5.0 \end{bmatrix}$$
  - **Optimal Kuhn-Munkres (Hungarian):** assigns `(Track 1 -> Det 1, cost=3.0)` and `(Track 2 -> Det 0, cost=1.2)`, total cost `4.2`, **2/2 tracks matched, 0 false tracks**.
  - **Greedy `_linear_assignment`:** grabs `(Track 1 -> Det 0, cost=0.8)` first, stranding `Track 2` with `Det 1` (`cost = 5.0 > 3.5`). `Track 2` is marked missed (remaining active via 1st-miss retention) while `Det 1` spawns duplicate `Track 3` — yielding **3 active tracks for 2 physical units**.
- No spatial NMS or duplicate-track deduplication exists across `self.tracks`. When `side_cls_32` flips a unit's team for 1 frame (`cost = 999.0` at [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L119-L121)), both an `ALLY` track and an `ENEMY` track coexist at the same tile (`Track 69` + `Track 76` on frames `121..122`).

### 2.6 Cross-Class & Cross-Kind Identity Hijacking (`FAILED` — Critical)
- [_compute_cost_matrix](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L126-L129) applies a `0.8x` multiplier for matching `card_id`, with **zero penalty** for incompatible `card_id` or incompatible `EntityKind` (`TOWER` vs `BUILDING` vs `TROOP` vs `SPELL`).
- [TrackedEntity.update](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L64-L65) overwrites `self.card_id = det.card_id` on a single frame whenever `det.card_id != CanonicalCardID.UNKNOWN`, **and never updates `self.kind`**.
- **Consequences observed in real match sequence (`85..125`) and `test_d07`:**
  - `Track 39` (`king-tower-bar`, `EntityKind.TOWER`) goes `LOST`, clips prediction to `(8.95, 0.0)`, and hijacks an allied Evolved Skeleton at `(9.7, 3.8)` — marching across the field as **`EntityState(kind=EntityKind.TOWER, card_id=CanonicalCardID.SKELETONS)`**.
  - `Track 03` & `Track 10` (destroyed Ally Right Princess Tower & HP bar, `EntityKind.TOWER`) hijack Enemy Graveyard Skeletons (`kind=TOWER, card_id=Skeletons`).
  - `Track 30` (destroyed Ally `Cannon`, `EntityKind.BUILDING`) hijacks an allied Skeleton 7 frames later (`kind=BUILDING, card_id=Skeletons`).
  - `Track 33` (Ally `Skeleton`, `EntityKind.TROOP`) hijacks `The Log` (`kind=TROOP, card_id=Log`) and then reverts to `Skeletons`.

### 2.7 Velocity EMA & `dt_s` Clamping Across Irregular / Zero / Negative / Low-FPS Regimes (`FAILED` — High)
- [ArenaByteTracker.update](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L179-L181):
  ```python
  dt_s = (timestamp_s - self._last_timestamp_s) if self._last_timestamp_s > 0.0 else 0.033
  dt_s = max(0.005, min(0.5, dt_s))
  self._last_timestamp_s = timestamp_s
  ```
- **Dead guard in `TrackedEntity.update`:** Line `53` (`if dt_s > 0.001:`) is unreachable dead code via `ArenaByteTracker.update` because `dt_s >= 0.005` always.
- **Zero & Negative `dt` (`test_d08`, `test_e06`):**
  - Duplicate timestamps (`dt = 0.0`, e.g., duplicate `AtomicTripleBuffer` reads!) or out-of-order timestamps (`dt < 0.0`) are clamped to `dt_s = +0.005 s`.
  - A `3.5`-tile Stage 1 match at `dt <= 0` yields raw `700.0 tiles/s` (`420.0 tiles/s` after 1 EMA step with `alpha=0.6`). A clipped negative-`y` Stage 3 match (`11.9` tiles actual jump) yields **`2,380 tiles/s` raw / `1,428 tiles/s` EMA** (`test_e06`).
  - Negative `timestamp_s` overwrites `self._last_timestamp_s` unconditionally, corrupting `dt_s` on the following valid frame as well.
- **Initial `timestamp_s == 0.0` bug:** Frame 0 of `match_20261123_005933` is `0000.00.jpg` (`timestamp_s = 0.0`). Because `self._last_timestamp_s > 0.0` remains `False`, frame 1 (`0001.11.jpg`) also uses `dt_s = 0.033` instead of `min(0.5, 1.11) = 0.5`, inflating initial velocity by **`33.6x`**.
- **Low-FPS Regimes (`< 5 FPS`, tested in `test_d08` for unit moving `2.0 tiles/s`):**
  - **4 FPS (`dt = 0.25 s`):** `dt_s = 0.25 s` (unclamped) -> steady-state EMA velocity = **`2.00 tiles/s`** (`VERIFIED` accurate for slow/medium units).
  - **2 FPS (`dt = 0.50 s`):** `dt_s = 0.50 s` (at upper clamp boundary) -> steady-state EMA velocity = **`2.00 tiles/s`** (`PARTIALLY VERIFIED`; fast spells like `The Log` moving `~4.4 tiles/s` travel `2.2 tiles/frame`, close to gating limit).
  - **1 FPS (`dt = 1.00 s`) & `match_20261123_005933` (`~0.94 FPS`, `dt = 1.065 s`):** `dt_s` clamps to **`0.50 s`**, inflating steady-state velocity by **`2.0x–2.13x`** (`4.00 tiles/s` for a `2.0 tiles/s` unit) and halving `predict(dt_s)` lookahead, causing fast units (`The Log` moving `4.4 tiles/s`) to exceed `3.5` tiles (`4.4 * 0.8 = 3.52 > 3.5`).
- **Dropped Velocity in Output:** `TrackedEntity.to_entity_state()` ([tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L89-L106)) discards `self.velocity` completely (`EntityState` has no velocity field).

### 2.8 Uniform `hp=800/800` & `level=11` Hallucination (`FAILED` — High)
- [detector.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/detector.py#L388) hardcodes `hp_fraction=1.0`, and [tracker.py](file:///C:/Users/Renan/IA-Clash/aegiscr/vision/tracker.py#L92-L105) hardcodes `base_max_hp = 800`, `curr_hp = 800`, `level = 11` for every entity (`test_d09`). In `match_20261123_005933` (where actual troop levels are 10–15, Skeletons have ~81–119 HP, Ice Golem ~1100 HP, and `The Log` / `Fireball` have no HP), every entity in `MatchState.entities` carries `hp=800, max_hp=800, level=11`.

---

## 3. Empirical Ground-Truth Evaluation on `match_20261123_005933` (`frames[85..125]`)

### 3.1 Sequence Specification & Limitations
- **Dataset Slice:** `Referencias/RoyaleBot/runs/live_frames/match_20261123_005933`, contiguous indices **`85..125` (`41 frames` total)**, files `0089.46.jpg` to `0132.04.jpg`.
- **Temporal Span & Native Frame Rate:** `89.46 s` to `132.04 s` (`42.58 s` real battle time, match clock `1:25` down to `0:42`, crossing the `1:00` `SINGLE_ELIXIR -> DOUBLE_ELIXIR` transition with `"INIMIGO"` crown banner at frames `100..102` and `"60 Segundos Restantes"` / `"Elixir x2"` banners at frames `110..114`). Mean inter-frame interval is **`1.0645 s` (`0.939 FPS`)**.
- **Ground-Truth Methodology:** Every single `.jpg` image in `frames[85..125]` was visually inspected frame-by-frame to annotate all dynamic combat objects (troops, buildings, active spells) and tower destruction events (`Ally Right Princess Tower` destroyed at frame `100` / `0105.26.jpg`).
- **Explicit Limitations:**
  1. Because the recorded capture on disk was sampled at `~0.94 FPS` (`dt ≈ 1.06 s`), this empirical benchmark measures real-world low-rate replay performance on disk frames rather than live 30 FPS video (which does not exist in `live_frames/`). Both **Real-Timestamp Mode (`~0.94 FPS`)** and **Synthetic 30 FPS Replay Mode (`dt = 0.0333 s`, as fed by `RecordedMatchSource(target_fps=30.0)`)** were executed; association/track IDs (`83` total) are identical in both modes, while velocity magnitudes scale by `15x` (`0.5 s` clamp vs `0.0333 s`).
  2. Dense overlapping Graveyard/Evolved Skeleton piles (`6–9` skeletons within `2` tiles during frames `96..115`) cannot be uniquely human-ID-linked across `1.06 s` jumps when skeletons die and respawn between frames; therefore, exact CLEAR MOTA and Ristani IDF1 are reported rigorously on the **14 visually unambiguous non-swarm trajectories** (`128` object-frame instances), supplemented by full 17-trajectory tracking counts (including the 3 distinct left-lane Skeletons in frames `85..91`) and unfiltered arena-wide false-track counts (`801` active track outputs across `83` unique track IDs).

### 3.2 Visually Annotated Ground-Truth Trajectories (`frames[85..125]`)

| GT ID | True Entity (Visual Inspection) | Team | Kind | True Lifespan (Idx) | Frames | Tracker IDs Assigned (`req_team=True`) | Observed `card_id`s on Matched Track(s) | Observed `kind` | Notes / Failure Mode |
|---|---|---|---|---|---:|---|---|---|---|
| `GT01` | Enemy Tombstone #1 (Lv14, top-center) | `ENEMY` | `BUILDING` | `85..93` | 9 | `{9: 9}` | `['Tombstone']` | `BUILDING` | Clean while alive; **1-frame dead ghost** at idx `94` after breaking. |
| `GT02` | Enemy Ice Wizard (Lv14, right lane) | `ENEMY` | `TROOP` | `85..109` | 25 | `{12:16, 23:2, 26:2, 18:1, 29:1}` | `['IceWizard', 'BabyDragon', 'Skeletons']` | `TROOP` | **4 ID switches** + hijacked to `BabyDragon`; **1-frame dead ghost** at idx `110`. |
| `GT03` | Enemy Baby Dragon (Lv14, right bridge) | `ENEMY` | `TROOP` | `88..98` | 11 | `{21:4, 12:4, 23:1, 26:1, 29:1}` | `['BabyDragon', 'IceWizard', 'Skeletons']` | `TROOP` | Kept `Track 21` only `4/11` frames (`36.4%`); swapped IDs with Ice Wizard & Skeletons. |
| `GT04` | Ally Ice Golem #1 (Lv10, river) | `ALLY` | `TROOP` | `90..94` | 5 | `{24: 5}` | `['IceGolemite']` | `TROOP` | **1-frame dead ghost** at idx `95` (frost nova). |
| `GT05` | Enemy Graveyard (Ally right tower) | `ENEMY` | `SPELL` | `94..102` | 9 | `{27: 6, 34: 2}` | `['unknown', 'Skeletons']` | **`TROOP`** | Missing from `SPELL_LABELS` & canonical map -> `TROOP`/`unknown`, then hijacked by `Skeletons`. |
| `GT06` | Ally Cannon #1 (Lv12, center) | `ALLY` | `BUILDING` | `96..101` | 6 | `{30: 6}` | `['Cannon']` | `BUILDING` | Dies after `101`; **`Track 30` (`BUILDING`) revives at idx `108` hijacking `Skeletons`!** |
| `GT07` | Ally Ice Spirit (Lv12, center-right) | `ALLY` | `TROOP` | `99..100` | 2 | `{35: 2}` | `['IceSpirits']` | `TROOP` | Dies at `100`; **`Track 35` revives at idx `108` hijacking `Skeletons` -> `Musketeer`!** |
| `GT08` | Ally The Log (Lv10, right lane) | `ALLY` | `SPELL` | `103..106` | 4 | `{33: 4}` | `['Log']` | **`TROOP`** | Inherited `Track 33` from dead `Skeletons` (`idx 98`), retaining wrong `kind=TROOP`! |
| `GT09` | Enemy Tombstone #2 (Lv14, top-center) | `ENEMY` | `BUILDING` | `107..125` | 19 | `{52: 19}` | `['Tombstone']` | `BUILDING` | Clean spatial track; triggers 15 false `BeliefTracker` card plays. |
| `GT10` | Ally Ice Golem #2 (Lv10, kite left) | `ALLY` | `TROOP` | `112..125` | 14 | `{38: 14}` | `['IceGolemite']` | `TROOP` | Inherited `Track 38` from dead `Skeleton` (`idx 100` -> `12s` zombie reuse!). |
| `GT11` | Enemy Barbarian (Lv14, right lane) | `ENEMY` | `TROOP` | `117..125` | 9 | `{54: 9}` | `['Barbarians', 'Goblins']` | `TROOP` | Inherited `Track 54` from `Skeletons`; overwritten to `Goblins` on idx `125`. |
| `GT12` | Ally Hog Rider (Lv10, left bridge) | `ALLY` | `TROOP` | `118..125` | 8 | `{69: 7}` (+ `68` dup, `76` `ENEMY`!) | `['IceGolemite', 'HogRider']` | `TROOP` | Spawned 2 `IceGolemite` tracks (`68, 69`) at `118`; **flipped to `ENEMY` (`Track 76`) at `121`**; `'bowler'` at `125`. |
| `GT13` | Enemy Mini P.E.K.K.A (Lv15, top-left) | `ENEMY` | `TROOP` | `122..125` | 4 | `{}` (`0/4` unit tracks!) | None (`0%` detector recall) | Missed | Completely missed by `YOLO11sDetector` across all 4 frames (`122..125`). |
| `GT14` | Ally Cannon #2 (Lv12, center) | `ALLY` | `BUILDING` | `123..125` | 3 | `{80: 3}` | `['Cannon']` | `BUILDING` | Clean across 3 frames (`123..125`). |
| `GT15–17`| Ally Skeletons Wave 1 (3 units, left) | `ALLY` | `TROOP` | `85..91` | 19 inst | `{16, 17, 19, 25}` | `['Skeletons']` | `TROOP` | Multiple ID swaps + `Track 25` (`TENTATIVE`) stuck as frozen 10-frame zombie (`90..99`). |

### 3.3 Quantitative MOT Metrics Summary (`frames[85..125]`, 41 Frames)

| Evaluation Regime | GT Instances | Predicted Active Outputs | Unique Track IDs | TP | FP | FN | ID Switches (IDSW) | Fragmentations (Frag) | IDF1 | IDP | IDR | MOTA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Raw Pipeline Output** (14 Non-Swarm GTs, incl. `EntityKind.TOWER` false tracks, excl. `Skeletons` preds) | 128 | 615 | 64 | 115 | 500 | 13 | **7** | **4** | **0.285** | 0.172 | 0.828 | **-3.062** |
| **Oracle Tower-Filtered** (14 Non-Swarm GTs, excl. `EntityKind.TOWER` & `Skeletons` preds, team-strict) | 128 | 155 | 23 | 112 | 43 | 16 | **6** | **4** | **0.735** | 0.671 | 0.812 | **0.492** |
| **17-Trajectory Set** (14 Non-Swarm + 3 Left-Lane Skeletons, greedy spatial `<= 2.5` tiles, raw active) | 147 | 801 | 83 | 138 | 663 | 9 | **20** | **3** | — | — | — | — |

**Additional Empirical Breakdown Across All 41 Frames (`test_d10`):**
- **Total Unique Track IDs Spawned:** **`83`** across `41` frames (`2.02` new tracks/frame).
- **False Tower & HP-Bar Tracks (`EntityKind.TOWER`):** **`41 / 83` (`49.4%`)** of all unique track IDs and **`471 / 801` (`58.8%`)** of all active entity states emitted into `MatchState.entities`.
- **Un-predicted 1st-Miss Ghost Outputs (`time_since_update >= 1` in active output):** **`176 / 801` (`22.0%`)** of all active outputs, including **9 confirmed post-death ghost frames** on primary GTs (`GT01`, `GT02`, `GT03`, `GT04`, `GT06`, `GT07`, `GT08`, plus destroyed Ally Right Princess Tower lingering active at idx `100` and in `LOST` state until idx `108` after hijacking Skeletons).
- **Peak Tracked Speed:** **`13.38 tiles/s`** under real timestamps (`~0.94 FPS`) and **`200.71 tiles/s`** under `RecordedMatchSource(target_fps=30.0)` (`Track 39` `king-tower-bar -> Skeletons` jump).

---

## 4. Reproducible Adversarial Pytest Verification

Executed with `c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe -m pytest tests/audit_phase3_adversarial.py -k TestAuditDTrackerReliability -v`:

```text
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d01_single_frame_high_conf_bypasses_tentative PASSED
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d02_tentative_track_never_transitions_to_lost_zombie_10_frames PASSED
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d03_frame_count_removal_invariance_across_fps PASSED
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d04_occlusion_1st_miss_stale_unpredicted_2nd_miss_drops_and_reappears PASSED
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d05_out_of_bounds_predict_clipping_spawns_duplicate_tracks_every_frame PASSED
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d06_greedy_linear_assignment_suboptimal_vs_hungarian PASSED
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d07_cross_class_and_cross_kind_identity_hijacking PASSED
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d08_dt_clamping_zero_negative_and_low_fps_velocity_distortion PASSED
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d09_uniform_hp_800_and_level_11_hallucination PASSED
tests/audit_phase3_adversarial.py::TestAuditDTrackerReliability::test_d10_real_sequence_85_to_125_empirical_audit PASSED
```

---

## 5. Required Engineering Remediations (Phase Gate Blockers)

1. **Filter `TOWER_LABELS` prior to `ArenaByteTracker`:** Princess/King towers and `tower-bar` / `king-tower-bar` belong exclusively to `TowerHPReader` (`MatchState.towers`), never as movable `hp=800` tracks in `ArenaByteTracker`.
2. **Fix `TENTATIVE` lifecycle & confirmation gating:** Require `age_frames >= 2` (or `N=2..3` hits) before returning `TENTATIVE` tracks in `MatchState.entities`, and remove unused `TENTATIVE` tracks immediately (`time_since_update >= 2 -> REMOVED`) in `mark_missed()`.
3. **Replace frame-count `max_lost_frames` with monotonic `max_lost_time_s` (e.g., `1.0 s`)** and track `last_seen_timestamp_s` per `TrackedEntity` so occlusion lookahead `predict(timestamp_s - trk.last_seen_timestamp_s)` and revival velocity `(dx / actual_elapsed_s)` are exact across all FPS regimes.
4. **Fix `BoardWarp` double-crop in `detector.py` and unify coordinate bounds** so legitimate arena units lie in `[0, 18] x [0, 32]` and `predict()` never clips valid tracks away from their own detections.
5. **Enforce `EntityKind` compatibility (`cost = 999.0` if `trk.kind != det.kind`), add class-vote hysteresis (3-frame majority vote before changing `card_id` or `team`), and replace greedy `_linear_assignment` with exact Kuhn-Munkres bipartite matching.**


---

## Remediation update — 2026-11-28 (`remediation/phase3-p0-p1`)

The audit above is kept as the historical baseline. Addressed since: CRIT-06 / HIGH-03 / HIGH-04 / HIGH-05: exact Kuhn-Munkres, kind gate, 3-vote card/team hysteresis, 2-hit confirmation, time-based expiry, per-track dt, speed cap. Recorded corpus: card-changing tracks 202 → 42, max speed 25.6 → 3.8 tiles/s. IDF1 / MOTA still unmeasured (no annotated trajectories).
Details, before/after numbers and remaining risks: [PHASE_3_REMEDIATION_PROGRESS.md](PHASE_3_REMEDIATION_PROGRESS.md), [PHASE_3_REMEDIATION_REPORT.md](PHASE_3_REMEDIATION_REPORT.md).
