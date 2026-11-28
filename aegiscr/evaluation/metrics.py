"""Classification and multi-object-tracking metrics used by scripts/evaluate_gt.py and the tests."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Hashable, List, Mapping, Sequence, Tuple

import numpy as np


def classification_report(pairs: Sequence[Tuple[Hashable, Hashable]]) -> Dict[str, object]:
    """Per-class precision / recall / F1, accuracy and confusion counts from (truth, prediction) pairs."""
    confusion: Counter = Counter(pairs)
    labels = sorted({t for t, _ in pairs} | {p for _, p in pairs}, key=str)
    per_class = {}
    for c in labels:
        tp = confusion[(c, c)]
        fp = sum(n for (t, p), n in confusion.items() if p == c and t != c)
        fn = sum(n for (t, p), n in confusion.items() if t == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per_class[str(c)] = {
            "support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
        }
    total = len(pairs)
    return {
        "n": total,
        "accuracy": round(sum(1 for t, p in pairs if t == p) / total, 4) if total else 0.0,
        "per_class": per_class,
        "confusion": {f"{t}->{p}": n for (t, p), n in sorted(confusion.items(), key=lambda kv: -kv[1]) if t != p},
    }


def _match_frame(gt: Mapping[int, Tuple[float, float]], hyp: Mapping[int, Tuple[float, float]], radius: float) -> List[Tuple[int, int]]:
    """Optimal one-to-one matching of GT and hypothesis positions within radius (tiles), as in CLEAR-MOT."""
    from aegiscr.vision.tracker import _linear_assignment

    g_ids, h_ids = list(gt), list(hyp)
    if not g_ids or not h_ids:
        return []
    cost = np.array([[np.hypot(gt[g][0] - hyp[h][0], gt[g][1] - hyp[h][1]) for h in h_ids] for g in g_ids], dtype=np.float32)
    matches, _, _ = _linear_assignment(cost, thresh=radius)
    return [(g_ids[r], h_ids[c]) for r, c in matches]


def mot_metrics(
    gt_frames: Sequence[Mapping[int, Tuple[float, float]]],
    hyp_frames: Sequence[Mapping[int, Tuple[float, float]]],
    radius: float = 1.0,
) -> Dict[str, float]:
    """CLEAR-MOT (MOTA, ID switches, fragmentations) and IDF1 for per-frame {id: (x, y)} dicts in tiles."""
    if len(gt_frames) != len(hyp_frames):
        raise ValueError(f"gt_frames ({len(gt_frames)}) and hyp_frames ({len(hyp_frames)}) must cover the same frames")
    tp = fp = fn = idsw = frag = 0
    last_match: Dict[int, int] = {}
    tracked_prev: Dict[int, bool] = {}
    pair_counts: Counter = Counter()
    n_gt = n_hyp = 0
    for gt, hyp in zip(gt_frames, hyp_frames):
        n_gt += len(gt)
        n_hyp += len(hyp)
        matches = _match_frame(gt, hyp, radius)
        matched_g = {g for g, _ in matches}
        tp += len(matches)
        fp += len(hyp) - len(matches)
        fn += len(gt) - len(matches)
        for g, h in matches:
            pair_counts[(g, h)] += 1
            if g in last_match and last_match[g] != h:
                idsw += 1
            if g in tracked_prev and not tracked_prev[g]:
                frag += 1
            last_match[g] = h
        for g in gt:
            tracked_prev[g] = g in matched_g
    # IDF1: optimal one-to-one GT-id <-> hypothesis-id mapping maximising co-occurring matches (Kuhn-Munkres)
    from aegiscr.vision.tracker import _hungarian

    g_ids = sorted({g for g, _ in pair_counts})
    h_ids = sorted({h for _, h in pair_counts})
    idtp = 0
    if g_ids and h_ids:
        counts = np.array([[pair_counts[(g, h)] for h in h_ids] for g in g_ids], dtype=np.float64)
        idtp = int(sum(counts[r, c] for r, c in _hungarian(counts.max() - counts)))
    idf1 = 2 * idtp / (n_gt + n_hyp) if n_gt + n_hyp else 0.0
    mota = 1.0 - (fn + fp + idsw) / n_gt if n_gt else 0.0
    return {"IDF1": round(idf1, 4), "MOTA": round(mota, 4), "IDSW": idsw, "FRAG": frag, "TP": tp, "FP": fp, "FN": fn, "GT": n_gt}
