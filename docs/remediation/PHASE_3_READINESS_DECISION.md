# AegisCR Phase 3 — Readiness Decision after P0/P1 (`PHASE_3_READINESS_DECISION.md`)

**Date:** 2026-11-28 · **Branch:** `remediation/phase3-p0-p1` · Evidence: [PHASE_3_REMEDIATION_REPORT.md](PHASE_3_REMEDIATION_REPORT.md), [PHASE_3_REMEDIATION_PROGRESS.md](PHASE_3_REMEDIATION_PROGRESS.md)

## Decision
- **Gate 1 (P0 — geometry, towers, teams, entities): PASSED on recorded and extracted live frames**, with one caveat: unit team classification on our own cards is not measured (tower team is correct by construction; non-deck cards are locked to the enemy when `own_deck` is given).
- **Gate 2 (P1 — HUD, cards, tracking, MatchState): CONDITIONALLY PASSED.** Every P1 invariant has a regression test and measured improvement, but G-03 F1, G-04 side accuracy, G-07 continuous elixir MAE and G-08 IDF1/MOTA cannot be claimed without annotated ground truth (`datasets/aegiscr_val_v1`). Card and clock results rest on one deck and mostly in-sample tuning.
- **Gate 3 (live re-validation): PASSED WITH ONE FIX** — 260 passive live frames on MuMu 720x1280 (2026-11-28): all automatic invariants held, clock / elixir / phase exact on every frame checked by eye; the live run exposed a wrong enemy-king ROI, fixed in `be13e90` and re-checked on that frame. Hand misreads remain on slot slide-in animation frames. Details: [LIVE_VISION_VALIDATION_REPORT.md](../validation/LIVE_VISION_VALIDATION_REPORT.md) §6.
- **Phase 4: BLOCKED** until Gate 3 passes and the user authorizes it.

## Gate table (G-01..G-10, this remediation's scope)
| Gate | Status | Measured |
|---|---|---|
| G-01 geometry | Pass (landmarks) | RMSE 0.18–0.19, max ≤ 0.32 tiles at 576x1280 / 720x1280 / 1080x1920 (upscaled live) |
| G-02 tower entities | Pass | 0 on 721 frames |
| G-03 class mapping / F1 | Partial | UNKNOWN 0.65 %; F1 not measured |
| G-04 side / stationary FP | Not measured | non-deck ALLY 0 with `own_deck` |
| G-05 tower HP | Pass on GT (ratio) | mean 0.9 points over 51 towers; destroyed princesses 100 %; absolute HP needs the right `tower_level` |
| G-06 hand | Pass with known deck | 98.1 % id, 100 % availability, 0 dupes (in-sample, one deck) |
| G-07 HUD | Partial | non-battle IN_MATCH 0 %; clock exact 55/56 (LOMO); x2 56/56; continuous elixir MAE not measurable |
| G-08 tracking | Partial | invariants pass (no tentative leak, no chimera, speed ≤ 6 tiles/s); IDF1/MOTA not measured |
| G-09 belief / ledger | Pass (invariants) | ≤ 1 charge per entity; 0 false confirmations in tests |
| G-10 capture / perf / portability | Not in scope | unchanged |

## Next verifiable steps
1. Gate 3 live session (user opens MuMu) — passive capture only.
2. Annotate `datasets/aegiscr_val_v1` (≥ 300 match-disjoint frames) to measure F1, side accuracy and IDF1/MOTA.
3. Tower level recognition from the badge, so `tower_level` need not be configured.
