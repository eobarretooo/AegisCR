# AegisCR Phase 5 Report: Strategic Decision Layer (architecture)

**Milestone:** Phase 5 — `aegiscr.decision`
**Date:** 2026-11-28
**Evidence class:** SIMULATION (RoyaleGym / RoyaleSim states). The policy is **untrained**: this phase validates the architecture (legality, equivariance, export, latency), not playing strength.

## 1. What was built

| Module | Role |
|---|---|
| `aegiscr/decision/legal_mask.py` | `LegalPlacementMask` on the shared 2305-action layout: 0 = wait, `1 + slot*576 + ty*18 + tx` = play a hand slot at a tile centre in the acting player's own frame (`ty = 0` own backline, measured on the engine; identical to AegisCR's frame). Territory from RoyaleGym's `PlacementOracle` (engine rules), plus the `PendingActionLedger` reservation and the factored act / slot / tile view. |
| `aegiscr/sim/observation.py` | `SimObserver`: each seat's canonical `MatchState` (own frame, crown towers as `TowerState`, hand, next card, pending cost, hidden enemies dropped, velocities, Phase 4 belief fed only with what the seat sees). |
| `aegiscr/decision/strategic_context.py` | `StrategicModeContext`: distribution over attack, defend, counter-attack, elixir bank, dual-lane pressure, spell cycle and tower trade from phase, crowns, HP margin, elixir balance, lane threat and opponent profile. A hand-written prior until match data trains it. |
| `aegiscr/decision/features.py` | `PolicyInput`: 64 entity rows + card ids, 9×16 spatial patches, global vector (state, modes, profile), 4 hand tokens without slot position, last 4 opponent plays. |
| `aegiscr/decision/policy_net.py` | `EntityAttentionPolicy`: pre-norm Transformer, d = 192, 4 layers, 6 heads, **2 109 325 parameters**. Slot pointer over the hand tokens, tile head conditioned on each hand card, categorical crown value (−3..+3) + scalar V, auxiliaries (opponent elixir, 5 s damage delta, counter value). Masks are applied to the logits inside the graph. `grow_vocab` appends card rows. |
| `aegiscr/decision/decoder.py` | `ActionDecoder`, the single decode path for training and live play; `torch_log_prob` is its training-side twin (same factorisation, checked equal). |
| `aegiscr/decision/onnx_policy.py` | Deterministic ONNX export (opset 17) with a sidecar of schema version and card vocabulary; `OnnxPolicyRunner` refuses mismatched models. |
| `aegiscr/decision/reranker.py` | Top-K candidates under the decoder's factorisation and the `Reranker` interface (`IdentityReranker`; look-ahead rerankers belong to the training phases). |

## 2. Go / No-Go gates

| Gate (roadmap) | Target | Measured | Result |
|---|---|---|---|
| `LegalPlacementMask` vs `engine.check_deploy` | 0 % divergence, 10 000 random states, 20+ decks | **0 disagreements** in 10 000 states (24 matches, **48** distinct random decks, 23 040 000 plays checked exhaustively, 3 671 052 offered as legal) | PASS |
| Hand-permutation equivariance | slot / tile logits permute, act / value / tile invariant, max diff < 1e-5 | slot **6.0e-7**, tile **4.8e-7**, act / value / aux **6.0e-7** (300 states × 3 random permutations) | PASS |
| ONNX parity | max abs diff < 1e-4 | **1.0e-6** over 300 states | PASS |
| ONNX CPU latency, batch 1, 64 entities | ≤ 10 ms P95 | **P50 4.69 / P95 6.04 / P99 6.25 ms** (2000 runs, 4 threads, Ryzen 5 5500X3D) | PASS |
| Vocabulary growth (`grown_rows`) | outputs on known cards unchanged, max diff = 0 | **0.0** (8 rows added, 50 states) | PASS |
| Parameter budget | ~2–5 M | 2.11 M | PASS |

Latency depends on threads and width (synthetic 64-entity input, same CPU, P95): d = 192 × 4 layers 13.6 ms at 1 thread, 6.0 ms at 4, 4.8 ms at 6; d = 256 × 4 layers 20.9 / 9.5 / 7.5 ms. d = 192 at 4 threads was chosen for its margin, because the rest of the pipeline shares the CPU. **With a single thread the budget is not met.**

## 3. Findings during the phase

- The Phase 2 `RoyaleSimBootstrapAdapter` reads crown towers as troops, has no hand or belief and hard-codes tower max HP; it was not usable as policy input, hence `SimObserver`.
- The engine labels a Tombstone's skeletons with the Tombstone card; `SimObserver` keeps the engine's troop / building kind instead of the catalog's.
- The engine refuses every deploy for the first 90 ticks (4.5 s); the mask reflects it.
- The first ONNX export needed the `onnx` package; it is now in the `decision` optional dependency group with `torch` and `onnxruntime`.

## 4. Limits

- The policy is untrained; mode priors are hand-written.
- Legality without the engine (live play from vision only) is not implemented: the live path needs its own territory model, graded against `check_deploy`, in the autonomous-play phase.
- No left-right mirror test of the policy (the roadmap lists it under tests); mirroring is a training-time augmentation question.
- `IdentityReranker` only; a simulation look-ahead reranker needs the training loop.

## 5. How to reproduce

```powershell
python scripts/phase5_mask_eval.py --states 10000 --json mask10k.json
python scripts/phase5_policy_eval.py --states 300 --json policy300.json
python -m pytest tests/test_phase5_decision.py
```

Needs `pip install -e ".[sim,decision]"`.
