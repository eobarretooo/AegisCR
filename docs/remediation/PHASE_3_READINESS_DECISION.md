# AegisCR Phase 3 — Readiness Decision (`PHASE_3_READINESS_DECISION.md`)

**Date:** 2026-11-28 · **Branch:** `remediation/phase3-p0-p1` (PR #1) · Evidence: [PHASE_3_FINAL_TECHNICAL_AUDIT.md](PHASE_3_FINAL_TECHNICAL_AUDIT.md), [PHASE_3_REMEDIATION_PROGRESS.md](PHASE_3_REMEDIATION_PROGRESS.md), [LIVE_VISION_VALIDATION_REPORT.md](../validation/LIVE_VISION_VALIDATION_REPORT.md).

Phase 4 is **not authorised** regardless of the outcome below; it starts only on an explicit go-ahead.

| Gate | Result | Basis |
|---|---|---|
| **P0 — Geometry & integrity** | **APPROVED** | Landmark RMSE 0.18–0.19 tile (max ≤ 0.32) at 576x1280 / 720x1280 / 1080x1920; 0 tower entities and 0.07 % off-grid entities on 721 frames; tower team by construction; fail-closed `ScreenState`. Unit team accuracy is not measured at box level. |
| **P1 — Recognition** | **APPROVED** | Independent live test (new match, role = test): hand 48/48, availability 48/48, next 10/10, clock 12/12, phase 12/12, elixir 11/12; calibration: hand 107/108, tower HP 0.84 pt, clock 58/58. Limits: tower level configured (not read), x3 / overtime unobserved, own deck must be given for ≥ 98 % hand accuracy. |
| **P2 — Temporal consistency** | **CONDITIONALLY APPROVED** | Synthetic held-out IDF1 0.94 / MOTA 0.97 at 12 FPS; 0 chimeras and speed ≤ 3.8 tiles/s on recorded video; hand stabiliser 0 one-frame misreads over 300 live frames; tower HP monotonic; belief once per entity; ledger confirmations only by new units. Condition: IDF1 / MOTA on annotated real trajectories (not available). |
| **P3 — Robustness** | **APPROVED** | 3 380-frame offline soak (38.6 ms / 46.6 ms P95, RAM plateau, VRAM 197 MiB) and 3 000-frame live soak (37.1 ms / 47.1 ms P95, 29 FPS, 0 errors); reconnect, producer cleanup and stale-frame handling tested; clean clone passes. |
| **LIVE — Real validation** | **APPROVED** | Second passive session after all fixes: capture, towers, HP, hand, elixir, clock / phase, tracking invariants and `MatchState` consistency verified on 3 300+ live frames and an independent hand-read test split ([report §7](../validation/LIVE_VISION_VALIDATION_REPORT.md)). Box-level detection / team accuracy not measured. |
| **FINAL — Phase 4 readiness** | **CONDITIONALLY APPROVED** | Perception is ready to feed Phase 4 under the documented limits: own deck and tower level configured; no box-level detection metrics or real-video IDF1 yet; Royal Chef-type skin false positives need a model fine-tune; 7 of 28 defects only partially fixed (see the final audit). **Phase 4 still requires your explicit authorisation.** |

## Conditions carried into Phase 4
1. Box- and trajectory-level annotations for `datasets/aegiscr_val_v1` (detection P/R/F1, team accuracy, real IDF1).
2. Tower level recognition and a hard-negative fine-tune proposal for skin / prop false positives (needs approval: model change).
3. Keep the independent test split untouched by tuning.
