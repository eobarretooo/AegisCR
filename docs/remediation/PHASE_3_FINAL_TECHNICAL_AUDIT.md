# AegisCR Phase 3 — Final Technical Audit (`PHASE_3_FINAL_TECHNICAL_AUDIT.md`)

**Date:** 2026-11-28 · **Branch:** `remediation/phase3-p0-p1` (PR #1) · **Inventory:** the 28 defects of [PHASE_3_REMEDIATION_PLAN.md](PHASE_3_REMEDIATION_PLAN.md). Per-defect root cause, files and evidence: [PHASE_3_REMEDIATION_PROGRESS.md](PHASE_3_REMEDIATION_PROGRESS.md).

Evidence sources: **SYN** synthetic · **REC** recorded MuMu frames (716, ~1 FPS, 576x1280) · **LIVE** passive MuMu captures (720x1280) · **GT** hand-read ground truth (`datasets/aegiscr_val_v1`, role = calibration unless stated).

## 1. Defect status (28/28 accounted for)

| ID | Sev | Status | Fix (commit) | Key evidence (source) |
|---|---|---|---|---|
| CRIT-01 BoardWarp double crop | C | **Fixed** | canonical per-aspect warp (`4f189fb`) | landmark RMSE 0.19 tile at 3 resolutions (REC, LIVE) |
| CRIT-02 tower/bar entities, ally towers ENEMY | C | **Fixed** | towers only in `MatchState.towers` (`93d27e1`) | 0 tower entities on 721 frames (REC, LIVE) |
| CRIT-03 tower ROIs / HP / destroyed king / level | C | **Partially fixed** | canonical ROIs, fill/track reader, crown check, enemy-king ROI (`76ada4d`, `be13e90`) | 0.9 pt mean over 56 towers, destroyed 12/12 (GT); level must be configured |
| CRIT-04 hand cards | C | **Fixed (known deck)** | aligned art matching, unique assignment, catalog cost, stabiliser (`7eca666`, `c2f46e7`) | 107/108, 0 duplicate hands (GT, calibration); 88 % without deck |
| CRIT-05 ScreenState / HUD validity | C | **Fixed** | fail-closed ScreenState, `hud_valid` (`07e5611`) | end screens IN_MATCH 18/18 → 0/18 (REC) |
| CRIT-06 tracker lifecycle / chimeras | C | **Fixed** | tentative→confirmed, kind gate, hysteresis (`2253efe`) | 0 chimeras; card-changing tracks 202 → 27 (REC) |
| CRIT-07 belief elixir drain | C | **Fixed** | once per entity, spawner children (`248f704`) | opponent elixir 0.0–0.4 → 4.8 (REC) |
| CRIT-08 ledger lock / false confirmations | C | **Fixed** | expiry every tick, new-entity-only confirmation, one clock (`248f704`, `e443805`) | tests incl. PR review case |
| CRIT-09 stub capture / None / stale frames | C | **Fixed** | live bridge (prep), fail-closed `update(None/stale)` (`50bcaec`), strict device id (`90eff57`) | 13/13 bridge tests; 260 live frames |
| CRIT-10 triple-buffer re-reads / spin | C | **Fixed** | once-per-frame delivery (`50bcaec`) | producer-stall test: strictly increasing ids (SYN) |
| CRIT-11 clock domains / timer / phase | C | **Fixed (regulation)** | digit OCR, x2 badge, single clock (`218f045`) | clock 58/58 exact, 55/56 LOMO; x2 58/58 (GT); x3/OT never observed |
| HIGH-01 class mapping | H | **Fixed (mapping)** | generated catalog + routing (`2df1b76`) | UNKNOWN 26.6 % → 0.65 % (REC) |
| HIGH-02 uniform HP 800 / level 11 / no velocity | H | **Fixed** | HP bars, catalog HP, velocity, level unknown (`3d991d6`) | Tombstone 0.32 vs 0.30 by eye (REC) |
| HIGH-03 greedy assignment | H | **Fixed** | Kuhn-Munkres + gating (`2253efe`, `e443805`) | 0 mismatches vs brute force on 400 matrices (SYN) |
| HIGH-04 FPS-dependent pruning, speed spikes | H | **Fixed** | time-based expiry, per-track dt, speed caps (`2253efe`) | max 3.8 tiles/s (REC); FPS-invariant expiry (SYN) |
| HIGH-05 uncertainty erasure | H | **Fixed** | detection uncertainty propagated (`2253efe`) | adversarial e04 |
| HIGH-06 elixir quantisation / validity | H | **Fixed (validity)** | drop + track signature, run-based fill (`07e5611`) | integer 26/27 (GT); popups / loading invalid |
| HIGH-07 packaging / CWD / silent side fallback | H | **Fixed** | deps, portable tests, explicit fallback (`b5ccb42`) | clean clone: 38 passed, 59 skipped, 0 failed |
| HIGH-08 permissive tests, no GT | H | **Partially fixed** | adversarial suite inverted, `datasets/aegiscr_val_v1`, `evaluate_gt.py` (`6b759fc`, `4d994b2`) | 141 GT frames (calibration); ≥ 300 match-disjoint target and box annotations not reached |
| HIGH-09 phantom claims in docs | H | **Partially fixed** | audits/reports updated with measured numbers; historical docs kept with remediation notes | every number in `docs/remediation` cites its source |
| MED-01 NMS / foot point / skin FPs | M | **Partially fixed** | variant-aware NMS (`8131565`) | foot point not applied (no positional GT); Royal Chef turret FP needs fine-tune (proposal) |
| MED-02 side voting / deck lock | M | **Partially fixed** | deck lock + tracker team hysteresis (`1a98602`) | non-deck ALLY 76 → 0 (REC); HSV badge tier not done |
| MED-03 sequential HUD / double crop | M | **Fixed** | HUD on worker thread, single warp (`7b07060`) | 66.3 → 38.6 ms mean, P95 77.1 → 46.6 (REC soak) |
| MED-04 replay timestamps | M | **Fixed** | recorded clock preserved (`50bcaec`) | adversarial e09 |
| MED-05 occlusion vs death | M | **Fixed** | 0.35 s coasting with `missed_frames` (`3d991d6`) | adversarial d09 |
| LOW-01 pytest warnings | L | **Fixed** | classmethod fixtures | 0 warnings |
| LOW-02 dead code | L | **Fixed** | removed with the canonical-arena / catalog changes | — |
| LOW-03 protocol / config drift | L | **Fixed** | `cancel_all_pending`, MuMu default endpoint | unit test |

**Totals:** 21 fixed · 7 partially fixed (CRIT-03, HIGH-08, HIGH-09, MED-01, MED-02, and the scope limits of CRIT-04 / CRIT-11 noted above) · 0 untouched.

## 2. Metrics (by source)

| Area | Metric | Value | Source |
|---|---|---|---|
| Geometry | landmark RMSE / max | 0.186 / 0.316 (576), 0.187 / 0.217 (720), 0.177 / 0.204 (1080 upscaled) tiles | REC, LIVE |
| Geometry | off-grid entities | 2 / 3 076 (0.07 %) | REC |
| Towers | HP ratio MAE / within 3 pts / destroyed recall | 0.84 pt / 98 % / 12 of 12 | GT |
| Hand | accuracy · per-class precision/recall | 107/108 · all classes ≥ 0.90 precision, Musketeer recall 0.93 | GT |
| Hand | duplicates · availability · next | 0 · 108/108 · 23/23 | GT |
| Elixir | integer accuracy | 26/27 | GT |
| Clock | exact · MAE · x2 phase | 58/58 · 0.00 s · 58/58 (LOMO 55/56) | GT |
| Screen | false IN_MATCH on non-battle | 0 / 22 | REC |
| Tracking | IDF1 / MOTA / IDSW per seq (12 FPS) | 0.94 / 0.97 / 8.4 (old 0.79 / 0.74 / 45.1) | SYN held-out seeds |
| Tracking | IDF1 / MOTA (5 FPS, 1 FPS) | 0.95 / 0.95 · 0.89 / 0.81 | SYN |
| Performance | latency mean / P95 / FPS | 38.6 ms / 46.6 ms / 25.9 | REC soak (3 380 frames, RX 580 DirectML) |
| Performance | RAM drift · VRAM | +1.9 MiB over 20 loops (plateau) · 197 MiB | REC soak |
| Live | invariants over 260 frames | 0 tower leaks / off-grid / duplicate hands; clock, elixir, phase correct on 11 checked frames | LIVE (before P2/P3 fixes) |
| Live (independent test split) | hand · next · clock · phase · elixir · tower HP | 48/48 · 10/10 · 12/12 · 12/12 · 11/12 · MAE 1.73 pt (2 covered-bar misses, fixed afterwards) | LIVE, role = test |
| Live soak | 3 000 frames | 29 FPS, 37.1 / 47.1 ms, 0 leaks / off-grid, 1 duplicate-hand frame (fixed `77958bf`) | LIVE |

## 3. Criteria not met

- Detection precision / recall / F1 / mAP and confusion at **box level**, live team accuracy, IDF1 on **real video**: need box and trajectory annotations (not in `aegiscr_val_v1` yet).
- ≥ 300 match-disjoint GT samples: 141 calibration + 12 independent test frames today.
- Tower level recognition, foot-point projection, skin/turret false positives (model fine-tune), x3 / overtime phases (never observed).

## 4. Residual risks

1. HUD thresholds were tuned on the frames they are scored on (except the clock, LOMO); one deck, one live match.
2. `own_deck` and `tower_level` must be configured correctly.
3. Recorded corpus is ~1 FPS; live inference rate with the inspector rendering was ~5 FPS (pipeline alone ~26 FPS).
4. Opponent deck belief still inherits detector class errors.
