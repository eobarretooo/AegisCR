"""Builds the clock digit templates used by TimerPhaseReader from frames with a hand-read clock (tests/clock_gt.py).

Output (local, not in Git): Referencias/aegiscr_eval/clock_digits.npz. `--exclude` leaves frames out by path
substring, for leave-one-match-out evaluation.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from aegiscr.vision.hud import CLOCK_TEMPLATES_PATH, clock_glyphs  # noqa: E402
from clock_gt import CLOCK_GT  # noqa: E402


def build(exclude: List[str]) -> Dict[str, np.ndarray]:
    samples: Dict[int, List[np.ndarray]] = {d: [] for d in range(10)}
    for rel, seconds in CLOCK_GT.items():
        if any(x in rel for x in exclude) or not (REPO / rel).exists():
            continue
        glyphs = clock_glyphs(cv2.imread(str(REPO / rel)))
        digits = [seconds // 60, (seconds % 60) // 10, seconds % 10]
        if len(glyphs) != 3:
            print(f"skip {rel}: {len(glyphs)} glyphs")
            continue
        for d, g in zip(digits, glyphs):
            samples[d].append(g)
    return {str(d): np.mean(v, axis=0) for d, v in samples.items() if v}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CLOCK_TEMPLATES_PATH))
    ap.add_argument("--exclude", nargs="*", default=[])
    args = ap.parse_args()
    templates = build(args.exclude)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **templates)
    print(f"wrote {sorted(templates)} to {args.out}")


if __name__ == "__main__":
    main()
