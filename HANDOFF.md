# HANDOFF — Phase 3 full remediation (in progress)

**Request (user, pt-BR):** finish all 28 Phase 3 defects (P0–P3), independent evaluation, live MuMu validation, final reports and gates; PR #1 may be updated; at the end everything must be in `main`. Phase 4 is NOT authorized. Also requested: README in English for contributors, `CONTRIBUTING.md`, `LICENSE` (chosen: MIT unless the user says otherwise). Long-term project goal (10 items: see/understand/plan/learn/self-play/play autonomously) must be written into README/docs, mapped to phases and references.

**Branch:** `remediation/phase3-p0-p1` (pushed; PR https://github.com/eobarretooo/AegisCR/pull/1). `main` = `4946ed8`, untouched.

## Done this session (commits after `38c9089`)
- `50bcaec` CRIT-09/10, MED-04 · `90eff57` strict explicit device id (reconnect test fixed) · hygiene LOW-01/02/03 + HIGH-07 (clean clone: 38 passed, 59 skipped, 0 failed) · `3d991d6` HIGH-02 unit HP + MED-05 coasting · `8131565` MED-01 NMS · `7b07060` MED-03 async HUD (66.3→39.4 ms mean, P95 77.1→47.7, RAM flat 565 MiB, VRAM 197 MiB; states identical 169/169) · `e443805` PR review fixes (3 fixed, Furnace rejected with evidence; replies posted) · `6b759fc` evaluation metrics, `datasets/aegiscr_val_v1/*.json`, synthetic MOT benchmark + card-mismatch cost (held-out seeds 100–119: IDF1 0.94 / MOTA 0.97 @12 FPS).
- Tests: `python -m pytest tests` → 104 passed; `python -m pytest tests/audit_phase3_adversarial.py` → 20 passed (run separately).

## Remaining (next verifiable steps)
1. Make tests load GT from `datasets/aegiscr_val_v1` via `aegiscr.evaluation.load_split` (currently duplicated in test modules) and add `scripts/evaluate_gt.py` (per-class card P/R/F1, tower/clock/elixir errors, labelled by source).
2. Long offline soak: `python scripts/benchmark_pipeline.py --frames-dir <match> --loops 20` (RAM/latency drift).
3. MED-01 leftovers: foot-point projection not applied (no positional GT); Royal Chef turret FP needs a model fine-tune proposal (approval required). Tower level badge recognition not done.
4. **Live validation (needs user to open MuMu):** new match = independent TEST set (role=test); capture passively with `python -m aegiscr.vision.inspector --live --device-id 127.0.0.1:16384 --own-deck ... --tower-level 13 --max-frames 300 --out-dir <dir>`; annotate hand/clock/elixir/towers/units by eye; evaluate HandStabilizer and the 0.10 margin there.
5. Reports in `docs/`: update PROGRESS/REPORT/4 audits, create `PHASE_3_FINAL_TECHNICAL_AUDIT.md`, update READINESS_DECISION with gates P0/P1/P2/P3/LIVE/FINAL.
6. README → English + contributor focus, `CONTRIBUTING.md`, `LICENSE` (MIT), project goal section.
7. Merge PR #1 into `main` once gates are evaluated (user asked for everything in main).
