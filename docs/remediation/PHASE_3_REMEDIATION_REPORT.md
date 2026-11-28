# AegisCR Phase 3 — Remediation Report P0/P1 (`PHASE_3_REMEDIATION_REPORT.md`)

**Branch:** `remediation/phase3-p0-p1` (from `prep/phase3-live-vision-validation` @ `fe36745`) · **Date:** 2026-11-28 · **Not pushed, not merged.**
Per-defect detail (root cause, files, before/after, evidence, risks): [PHASE_3_REMEDIATION_PROGRESS.md](PHASE_3_REMEDIATION_PROGRESS.md).

## Evidence regimes
- **Synthetic:** pure math and unit cases (round trips, Hungarian vs brute force, FPS invariance).
- **Recorded:** 716 MuMu 576x1280 frames in 7 matches (`Referencias/RoyaleBot/runs/live_frames/`, ~1 FPS) + 18 end screens.
- **Live frames:** 5 MuMu 720x1280 frames captured passively on 2026-11-28, extracted unscaled from the inspector panels (`Referencias/aegiscr_eval/live_720x1280/`). **No new live session was run in this remediation.**
- **Ground truth (read by eye, 2026-11-28):** 51 tower HPs (11 frames), 108 hand slots + 23 next cards + 27 elixir digits (27 frames), 56 match clocks. No annotated boxes, teams or trajectories exist, so **no mAP, precision/recall, IDF1, MOTA or HOTA is claimed**.

## Defect status
| Defect | Sev. | Status | Key result (before → after) |
|---|---|---|---|
| CRIT-01 BoardWarp double crop / 9:16 layout | C | Fixed | landmark error 3.9–12 tiles → RMSE 0.19 (576 rec., 720 live, 1080 upscaled); OOB 30 % → 0.07 % |
| CRIT-02 tower/bar entities, ally tower team | C | Fixed | tower entities 70 % → 0; tower team by construction |
| CRIT-03 tower ROIs, HP value, destroyed king, level | C | Partially fixed | ratio error 7.1 → 0.9 points (51 towers); destroyed kings only on lost-match endings; **level is configured, not read** |
| CRIT-04 hand cards | C | Fixed for a known deck | id 53 % → 98.1 % (deck) / 88 % (catalog); dupes 40 % → 0; cost from catalog; availability 108/108 |
| CRIT-05 ScreenState gate, HUD validity | C | Fixed | end screens IN_MATCH 18/18 → 0/18; `hud_valid` exposed |
| CRIT-06 tracker lifecycle / chimeras | C | Fixed (invariants) | card-changing tracks 202 → 42; no tentative/ghost output |
| CRIT-07 belief elixir drain | C | Fixed | opponent elixir pinned 0.0–0.4 → 4.8 on frames 85–125 |
| CRIT-08 ledger lock / false confirmations | C | Fixed | expiry every tick, pre-existing/tower/UNKNOWN never confirm |
| CRIT-11 clock domains, timer, phase | C | Fixed (single/double) | clock MAE 7.25 s → 0.00 s on 55/56 (LOMO); x2 56/56; x3/OT not observed |
| HIGH-01 class mapping / kinds | H | Fixed (mapping) | UNKNOWN 26.6 % → 0.65 %; 267/267 classes routed |
| HIGH-03 greedy assignment | H | Fixed | exact Kuhn-Munkres |
| HIGH-04 FPS-dependent pruning, speed spikes | H | Fixed | max speed 25.6 → 3.8 tiles/s; time-based expiry |
| HIGH-05 uncertainty erasure | H | Fixed | detection uncertainty propagates |
| HIGH-06 elixir validity | H | Fixed (validity) | integer 26/27; popups/loading invalid; continuous MAE not measurable |
| MED-02 troop side | M | Partially fixed | non-deck ALLY 76 → 0 (needs `own_deck`) |
| CRIT-09, CRIT-10, HIGH-02, HIGH-07–09, MED-01/03/04/05, LOW-01–03 | — | Not in scope | untouched; see plan |

## Tests (this machine, `Referencias/RoyaleBot/.venv` Python 3.12)
- `pytest tests --deselect tests/test_live_capture_bridge.py::TestScreencapAndReconnectionLifecycle::test_bounded_reconnect_stops_cleanly_when_port_offline` → **92 passed**, exit 0.
- `pytest tests/audit_phase3_adversarial.py` → **20 passed** (must be run on its own: passing it together with `tests` silently skips it). The adversarial tests were converted one by one from bug proofs into regression assertions in the commit of each fix; `d09` (HIGH-02) is kept as an open-defect marker.
- The deselected reconnect test hangs on this host with and without these changes (needs the MuMu ADB port offline).

## Local assets the code now expects (not in Git)
- `Referencias/RoyaleBot/runs/yolo11_v3/*.onnx` (as before), card templates under `Referencias/Hasty-CR/vendor/.../images/cards` (or `AEGISCR_CARD_TEMPLATES`), clock digit templates `Referencias/aegiscr_eval/clock_digits.npz` (build with `scripts/build_clock_digit_templates.py`), live GT frames `Referencias/aegiscr_eval/live_720x1280/`. Card catalog source: `Referencias/ClashAI/.../cards_stats.json` (regenerate with `scripts/gen_card_catalog.py`).

## Remaining risks
1. Most thresholds were tuned on the same frames they are evaluated on (only the clock used leave-one-match-out). One deck, one live match.
2. Tower level and our deck must be configured (`FastHUD(tower_level=...)`, `VisionPipeline(own_deck=...)`); the live account is level 13 while the default level is 11.
3. Occluded units vanish until re-acquired (MED-05); entity HP is still 800 / level 11 (HIGH-02).
4. No live re-validation yet (Gate 3).
