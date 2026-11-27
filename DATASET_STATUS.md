# AegisCR Dataset & Model Asset Status (Phase 3)

**Document ID:** DATASET-STATUS-001  
**Scope:** Computer Vision Models, Pretrained Weights, Label Registries, and Image Corpora  
**Status:** CANONICAL AUDIT

---

## 1. Active Production Models (Phase 3)

| Model Asset | File Size | Architecture / Format | Input Tensor | Output Tensor | Classes | Location |
|---|---|---|---|---|---|---|
| `yolo11s_cr.onnx` | 38,345,349 B (38.3 MB) | Ultralytics YOLO11s (Float32) | `(1, 3, 640, 640)` | `(1, 271, 8400)` | 267 | `Referencias/RoyaleBot/runs/yolo11_v3/` |
| `side_cls_32.onnx` | 1,151,901 B (1.15 MB) | Custom CNN Classifier | `(N, 3, 32, 32)` | `(N, 2)` (Ally/Enemy) | 2 | `Referencias/RoyaleBot/runs/yolo11_v3/` |
| `yolo11s_cr.names.json`| 5,800 B | JSON Label Map | N/A | N/A | 267 | `Referencias/RoyaleBot/runs/yolo11_v3/` |

---

## 2. Dataset Provenance & Coverage

The `yolo11s_cr.onnx` detector was trained on a composite dataset originating from:
1. **SudhishNeel / Clash-Royale-Detection (Hugging Face):** Ground-truth annotations across 201 base Clash Royale card entities, tower bars, and buildings.
2. **RoyaleBot Synthetic Augmentations:** Multi-card compositions, arena lighting variants, and resolution scalings.
3. **KataCR Video Slices:** Level badge bounding boxes and crown tower states.

### Class Distribution Summary
- **Total Registered Classes:** 267 classes (including troops, buildings, spells, towers, evolution variants, and UI badges).
- **Meta Troop Coverage (2025/2026):**
  - High Coverage: Hog Rider, Musketeer, Ice Golem, Ice Spirit, Skeletons, Cannon, Fireball, Log, Knight, Archers, Giant, Pekka, Mini Pekka, Balloon, Valkyrie, Goblins, Wizard, Baby Dragon.
  - Evolution Variants Covered: `archer-evolution`, `barbarian-evolution`, `firecracker-evolution`, `knight-evolution`, `royal-giant-evolution`, `skeletons-evolution`, `valkyrie-evolution`, `wall-breakers-evolution`.
  - Novel 2026 Additions: `berserker`, `boss-bandit`, `goblin-demolisher`, `goblin-machine`, `goblinstein`, `suspicious-bush`, `vines`.

---

## 3. Uncovered / Partially Covered Classes (Pending Annotation)

The following units have lower sample counts in the current training corpus and rely on `CanonicalCardID.UNKNOWN` fallback with `is_uncertain=True`:
1. **Tower Troops:** `cannoneer-tower`, `dagger-duchess-tower` (detected via base tower geometry, but specific firing animations need ~200 more annotated frames).
2. **Hero Abilities:** Active ability glow sprites (e.g. Archer Queen stealth cloak, Golden Knight dash glow) are filtered as standard troops.
3. **Complex Particle Spells:** Graveyard spawn vortex and Void beam (spatial radius is detected, but individual spawned units take 1-2 frames to classify).

---

## 4. Retraining Infrastructure & Next Steps

When new card balances or tower troops are introduced:
- Dataset pipeline: Use `RecordedMatchSource` with auto-labeling via `VisionPipeline` + human verification.
- Training recipe: `yolo11s` with image size 640, batch 32, SGD optimizer, 100 epochs with mosaic augmentation disabled in final 10 epochs.
- Export pipeline: ONNX export with dynamic batching disabled (fixed batch 1 for DirectML sequential execution efficiency).
