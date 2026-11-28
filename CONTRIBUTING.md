# Contributing to AegisCR

Thanks for helping. AegisCR is a perception-first project: a change is accepted when it is **measured**, not when it looks right. This guide covers setup, the rules every change follows, and how to prove a perception change.

## Setup

```powershell
git clone https://github.com/eobarretooo/AegisCR.git
cd AegisCR
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,dml]"     # ".[dev,cpu]" without a DirectML GPU
python -m pytest tests
```

On a clean clone, tests that need local assets (model weights, recordings, card art) are **skipped** with the reason printed; everything else must pass. The asset locations are listed in the [README](README.md#-installation).

## Ground rules

- **External perception only.** No memory reading, process injection, hooks, Frida or any internal game access — pull requests that add them are closed.
- **Passive testing.** Perception tests never send taps, swipes or key events to the game.
- **No invented game data.** Card costs, HP, levels and screen coordinates are either read from a cited source / measured on screen, or marked unknown. Put the provenance next to the constant.
- **Uncertain stays uncertain.** Low-confidence readings report `UNKNOWN` / `is_uncertain` / `hud_valid=False`; never turn a guess into a fact.
- **No proprietary media or weights in Git.** Ground truth goes in `datasets/aegiscr_val_v1/*.json` as annotations only; frames stay local.
- **Architecture layers stay separate:** capture · vision · state · evaluation (and later decision, simulation, training). Do not reach across them.

## Proving a perception change

1. Reproduce the problem on a frame or sequence and note the root cause (model, preprocessing, geometry, temporal association or integration).
2. Make the smallest fix at that root cause.
3. Add a regression test — synthetic when possible, otherwise against hand-read GT in `datasets/aegiscr_val_v1`.
4. Run the evaluations and report numbers **per source** (synthetic / recorded / live):

```powershell
python -m pytest tests
python -m pytest tests/audit_phase3_adversarial.py      # run on its own
python scripts/evaluate_gt.py --role calibration
python scripts/evaluate_gt.py --role test                # independent set, never used for tuning
python scripts/synthetic_mot_benchmark.py --fps 12
python scripts/benchmark_pipeline.py --frames-dir <frames> --loops 3
```

5. Keep calibration and test data apart: tune only on `role: calibration` rows and report the final number on `role: test` rows from matches you did not look at while tuning.

## Adding ground truth

Each row in `datasets/aegiscr_val_v1/<split>.json` names the local frame path, `match_id`, `source` (`recorded` / `live`), `resolution` and `role`. Read values from the screen (HP numbers, clock digits, card art); never copy them from the pipeline's own output.

## Commits and pull requests

- Conventional commits, one logical change each: `fix(vision): …`, `fix(hud): …`, `fix(tracking): …`, `test(…): …`, `docs: …`, `perf(…): …`.
- The PR description states what changed, why, the before/after numbers with their source, and the commands you ran.
- Do not force-push shared branches or rewrite history.

## Questions

Open an issue with the frame (or a description of it), what you expected and what the pipeline reported.
