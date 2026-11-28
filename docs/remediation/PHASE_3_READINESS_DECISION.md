# AegisCR Phase 3 — Readiness Decision (`PHASE_3_READINESS_DECISION.md`)

**Date:** 2026-11-28 · **Branch:** `remediation/phase3-p0-p1` (PR #1) · Evidence: [PHASE_3_FINAL_TECHNICAL_AUDIT.md](PHASE_3_FINAL_TECHNICAL_AUDIT.md), [PHASE_3_REMEDIATION_PROGRESS.md](PHASE_3_REMEDIATION_PROGRESS.md), [LIVE_VISION_VALIDATION_REPORT.md](../validation/LIVE_VISION_VALIDATION_REPORT.md).

Phase 4 is **not authorised** regardless of the outcome below; it starts only on an explicit go-ahead.

| Gate | Result | Basis |
|---|---|---|
| **P0 — Geometry & integrity** | **APPROVED** | Landmark RMSE 0.18–0.19 tile (max ≤ 0.32) at 576x1280 / 720x1280 / 1080x1920; 0 tower entities and 0.07 % off-grid entities on 721 frames; tower team by construction; fail-closed `ScreenState`. Unit team accuracy is not measured at box level. |
| **P1 — Recognition** | **CONDITIONALLY APPROVED** | Hand 107/108 with a known deck, 0 duplicates, cost from catalog; tower HP 0.84 pt; clock exact 58/58 (55/56 LOMO); x2 58/58; elixir validity. Conditions: independent test split (live session) for the hand stabiliser and lift margin; tower level configured, not read; x3 / overtime unobserved. |
| **P2 — Temporal consistency** | **CONDITIONALLY APPROVED** | Synthetic held-out IDF1 0.94 / MOTA 0.97 at 12 FPS; 0 chimeras, speed ≤ 3.8 tiles/s, card-changing tracks 202 → 27 on recorded video; belief charged once per entity; ledger confirmations only by new units; occlusion coasting. Condition: IDF1 / MOTA on annotated real trajectories. |
| **P3 — Robustness** | **APPROVED (offline)** | 3 380-frame soak: 38.6 ms mean / 46.6 ms P95, RAM plateau (+1.9 MiB), VRAM 197 MiB; reconnect and producer cleanup fixed and tested; stale/None frames fail closed; clean-clone test run passes. A long live soak is part of Gate LIVE. |
| **LIVE — Real validation** | **BLOCKED** | MuMu is closed. The previous live session (260 frames) predates the P2/P3 changes; a new passive session on a new match is required, and it also provides the independent test split. |
| **FINAL — Phase 4 readiness** | **BLOCKED (pending LIVE)** | All other gates are approved or conditionally approved; the decision is taken after the live session. |

## To unblock LIVE
1. Open MuMu Player 12 and start a Clash Royale match (Training Camp is fine); no input will be sent.
2. Run `python -m aegiscr.vision.inspector --live --device-id 127.0.0.1:16384 --own-deck <your 8 cards> --tower-level <level> --max-frames 300 --out-dir <dir>`.
3. Annotate the new match by eye into `datasets/aegiscr_val_v1` with `role: test` and run `python scripts/evaluate_gt.py --role test`.
