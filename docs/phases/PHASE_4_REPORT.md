# AegisCR Phase 4 Report: Match-State Comprehension

**Milestone:** Phase 4 — `aegiscr.state` + `aegiscr.adaptation`
**Date:** 2026-11-28
**Evidence class:** every number below is **SIMULATION** (recorded RoyaleSim matches, engine ground truth). Nothing here was measured on live Clash Royale matches.

## 1. What was built

| Module | Role |
|---|---|
| `aegiscr/state/belief_tracker.py` | Causal opponent elixir `[min, mode, max]`: 6.0 start, 1×/2×/3× regeneration at the engine-measured rate (1 elixir / 2.8 s at 1×), cap 10, catalog costs, upward re-base when a play is unaffordable. Play deduplication: one charge per track id, re-identification of a body under a new id (same card, ≤ 2.5 tiles, ≤ 3 s), spawned bodies (live spawner nearby, or a lower-max-HP body of a card whose bigger body is on the board), rolling 5 s swarm window. Cycle: last 4 plays, `predicted_hand`, conservative Mirror. |
| `aegiscr/state/pending_ledger.py` | All mutations under an `RLock`; `reserve_and_send` checks affordability and reserves atomically. |
| `aegiscr/state/kinematic_predictor.py` | Measured velocity extrapolation; otherwise lane walk at catalog speed (bridge, then nearest tower; flyers straight to the tower). Knockback / pull are **not** modelled (no measured values). |
| `aegiscr/state/tactical_analyzer.py` | Per-lane threat (elixir value × depth), ETA to tower, win conditions, elixir balance (mode and worst case), king activation, counter-attack lane when the opponent is low. |
| `aegiscr/adaptation/opponent_profiler.py` | Revealed cards, average cost, archetype, lane preference with exponential decay (30 s half-life), card-response map. |
| `aegiscr/state/assembler.py` | Fixed-shape observation: 64 entity rows sorted by river distance, global vector, temporal vector; identical schema for simulator and vision `MatchState`. |
| `aegiscr/sim/recorder.py` | Records RoyaleSim matches (random legal play, random enemy decks) with true enemy elixir, plays and hand, the visible enemy bodies and spells, and a `VisionNoise` degradation model (10 % misses, 5 % unknown, 3 % wrong card, 2 % id switch, up to 2 steps late). |
| `aegiscr/contracts/card_catalog.py` | Regenerated with speed, range, DPS, flying and hits-air. |

Concepts were taken from the audited references (ClashAI elixir accounting, threat value, extrapolation and hand tracking; RoyaleGym as the ground-truth engine) and re-implemented; no code was copied.

## 2. Go / No-Go gates

| Gate (roadmap) | Target | Measured | Result |
|---|---|---|---|
| Opponent elixir MAE, clean, 200 matches | ≤ 0.8 | **0.221** (P90 abs error 0.21) | PASS |
| Opponent elixir MAE, vision noise, 200 matches | ≤ 1.3 | **0.934** (P90 abs error 3.08) | PASS |
| Spawner double counting | < 3 % | **0 %** clean · **4.63 %** noisy | PASS clean · **NOT MET** under noise |
| Double spend, concurrent commands, confirmations up to 1.5 s late | 0 % | **0 %** (16 threads × 20 commands, exactly 2 accepted against 10 elixir) | PASS |
| State + adaptation update latency, P95 | ≤ 3 ms | **0.186 ms** (P99 0.261); 64-entity board **1.044 ms** (P99 1.279) | PASS |
| Schema parity simulator ↔ vision | identical | shapes, dtypes and feature order equal (`test_assembler_parity_between_simulator_and_vision_states`) | PASS |

Additional evidence the roadmap asks for:

| Measure | Clean | Noisy |
|---|---|---|
| Plays true / charged | 4201 / 4223 | 4201 / 4386 |
| Re-bases | 104 | 727 |
| Predicted-hand overlap with the real hand after 8 plays | **95.5 %** | 72.0 % |
| Share of those steps with a full 4-card prediction | 22.7 % | 27.9 % |

A random guess of 4 cards out of a known 8-card deck overlaps 50 % on average. Coverage is low because a full prediction needs all 8 deck cards revealed, and random-policy opponents often do not cycle their whole deck.

Kinematics (20 matches, 73 615 enemy-troop samples, horizon 1.1 s):

| Predictor | Mean error | P90 |
|---|---|---|
| Static baseline (stays put) | 1.234 tiles | 2.587 |
| Lane walk at catalog speed | 0.885 | 1.810 |
| Measured velocity (last 0.3 s) | **0.733** | 1.650 |

## 3. Findings during evaluation

- **Sampling:** at 500 ms sampling, short spells vanished between samples (MAE 1.04 clean). The recorder now samples every 100 ms, close to the vision rate.
- **Same-tick spells:** Zap, Freeze and Clone resolve inside the deploy tick and never reach the engine's spell list, so every such play was a guaranteed miss in the recording although a camera sees the effect. They are now recorded as one sighting at the deploy point; clean MAE went 0.873 → 0.240 on the same 200 matches.
- **Review fixes (PR #2):** a same-card body inside the swarm window was always dropped, so a quick Mirror copy never reached the accounting; a body now joins the play only below the card's catalog body count, except for cards whose extra bodies the engine labels with the card itself (Graveyard, huts, Golem, Lava Hound…), which keep the uncapped window (a first version of the cap counted every Graveyard skeleton: 93 % double counting, caught by this evaluation). Repeated casts of a spell at one aim point now get their own id, and the assembler's opponent-play count reads `BeliefState.opponent_plays_seen`. The numbers above are after these fixes.
- **Residual noisy double counting (4.6 %)** comes from spawner parents (Tombstone and similar) read as `UNKNOWN` or as the wrong card, so their children can no longer be attributed to a live spawner. It is a known limit of label-level noise, not of the dedup rules on correct labels.

## 4. Limits

- Opponents are random legal players: they are not strategic and do not stress the tracker the way real decks do.
- `VisionNoise` is a model, not measured vision error; live-match evaluation needs a ground-truth source for real games.
- Knockback, pull and retargeting are not modelled in the kinematic predictor.
- The tactical analyzer and profiler are covered by unit tests only; their usefulness is judged in Phase 5 by the decision layer.

## 5. How to reproduce

```powershell
python scripts/phase4_belief_eval.py --matches 200 --json belief200.json   # elixir MAE, dedup, hand
python scripts/phase4_state_eval.py --matches 20 --json state20.json       # kinematics and latency
python -m pytest tests                                                      # 117 passed
```

Both scripts need `royalegym` installed. Latency was measured on the development PC (CPU only).
