"""Synthetic multi-object tracking benchmark with known ground truth (SYNTHETIC — not a measurement on game video).

Scenario per seed: 6-10 units walking lanes at 0.7-1.8 tiles/s (two pairs crossing), detection noise sigma
0.15 tile, 8 % missed detections, a 0.3 s banner occlusion hiding everyone, 3 % one-frame team flips, 3 % one-frame
wrong labels, 0.3 false positives per frame. Reports IDF1 / MOTA / ID switches / fragmentations at a given FPS.

  python scripts/synthetic_mot_benchmark.py --fps 12 --seeds 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from aegiscr.contracts.geometry import TilePoint  # noqa: E402
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, Team  # noqa: E402
from aegiscr.evaluation.metrics import mot_metrics  # noqa: E402
from aegiscr.vision.detector import DetectedEntity  # noqa: E402
from aegiscr.vision.tracker import ArenaByteTracker  # noqa: E402

CARDS = [CanonicalCardID.HOG_RIDER, CanonicalCardID.MUSKETEER, CanonicalCardID.KNIGHT, CanonicalCardID.VALKYRIE,
         CanonicalCardID.MINI_PEKKA, CanonicalCardID.GIANT, CanonicalCardID.ICE_GOLEM, CanonicalCardID.BABY_DRAGON]


def scenario(seed: int, fps: float, seconds: float = 12.0):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(6, 11))
    units = []
    for i in range(n):
        team = Team.ALLY if i % 2 == 0 else Team.ENEMY
        start = np.array([rng.uniform(2, 16), rng.uniform(4, 12) if team == Team.ALLY else rng.uniform(20, 28)])
        speed = rng.uniform(0.7, 1.8)
        heading = np.array([rng.uniform(-0.3, 0.3), 1.0 if team == Team.ALLY else -1.0])
        units.append((i + 1, CARDS[i % len(CARDS)], team, start, speed * heading / np.linalg.norm(heading), rng.uniform(0, 3)))
    frames = int(seconds * fps)
    occl = (int(5.0 * fps), int(5.3 * fps))
    gt_frames, det_frames, times = [], [], []
    for k in range(frames):
        t = k / fps
        gt, dets = {}, []
        for uid, card, team, start, vel, t0 in units:
            if t < t0:
                continue
            pos = start + vel * (t - t0)
            if not (0 <= pos[0] <= 18 and 0 <= pos[1] <= 32):
                continue
            gt[uid] = (float(pos[0]), float(pos[1]))
            if occl[0] <= k < occl[1] or rng.random() < 0.08:
                continue
            p = pos + rng.normal(0, 0.15, 2)
            flip_team = rng.random() < 0.03
            wrong_card = rng.random() < 0.03
            dets.append(DetectedEntity(
                bbox_pixel=(0, 0, 10, 10), arena_position=TilePoint(float(p[0]), float(p[1])),
                card_id=CARDS[int(rng.integers(len(CARDS)))] if wrong_card else card, raw_label="synthetic",
                team=(Team.ENEMY if team == Team.ALLY else Team.ALLY) if flip_team else team,
                kind=EntityKind.TROOP, confidence=float(rng.uniform(0.5, 0.95)), is_uncertain=False,
            ))
        for _ in range(int(rng.poisson(0.3))):
            dets.append(DetectedEntity(
                bbox_pixel=(0, 0, 10, 10), arena_position=TilePoint(float(rng.uniform(0, 18)), float(rng.uniform(0, 32))),
                card_id=CARDS[0], raw_label="synthetic", team=Team.ENEMY, kind=EntityKind.TROOP,
                confidence=float(rng.uniform(0.3, 0.6)), is_uncertain=True,
            ))
        gt_frames.append(gt)
        det_frames.append(dets)
        times.append(t)
    return gt_frames, det_frames, times


def run(tracker_factory, gt_frames, det_frames, times, coast: bool) -> Dict[str, float]:
    tr = tracker_factory()
    hyp = []
    for dets, t in zip(det_frames, times):
        out = {trk.track_id: (trk.position.x, trk.position.y) for trk in tr.update(dets, timestamp_s=t)}
        if coast and hasattr(tr, "coasting"):
            for trk in tr.coasting(t):
                p = trk.coast_position(t)
                out[trk.track_id] = (p.x, p.y)
        hyp.append(out)
    return mot_metrics(gt_frames, hyp, radius=1.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=float, default=12.0)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--seed-offset", type=int, default=100, help="Seeds below 100 were used while developing.")
    ap.add_argument("--old-tracker", default=None, help="Optional path to a previous tracker.py for comparison.")
    args = ap.parse_args()
    trackers: List[Tuple[str, object, bool]] = [("current", ArenaByteTracker, True)]
    if args.old_tracker:
        import importlib.util

        spec = importlib.util.spec_from_file_location("old_tracker", args.old_tracker)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["old_tracker"] = mod
        spec.loader.exec_module(mod)
        trackers.append(("old", mod.ArenaByteTracker, False))
    results = {}
    for name, factory, coast in trackers:
        rows = [run(factory, *scenario(s, args.fps), coast=coast) for s in range(args.seed_offset, args.seed_offset + args.seeds)]
        results[name] = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("IDF1", "MOTA", "IDSW", "FRAG")}
    print(json.dumps({"fps": args.fps, "seeds": [args.seed_offset, args.seed_offset + args.seeds - 1], "synthetic": True, **results}, indent=2))


if __name__ == "__main__":
    main()
