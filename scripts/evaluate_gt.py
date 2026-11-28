"""Evaluates the perception stack against the hand-read ground truth in datasets/aegiscr_val_v1.

Every number is reported per source (recorded / live) and the role filter keeps calibration and test apart:
  python scripts/evaluate_gt.py --role test --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aegiscr.contracts.primitives import CanonicalCardID, MatchPhase, ScreenState, Team, TowerSlot  # noqa: E402
from aegiscr.evaluation import classification_report, load_split  # noqa: E402
from aegiscr.vision.hud import (  # noqa: E402
    FIXED_TOWER_ROIS,
    HAND_CANONICAL_WH,
    SPLIT_BBOX_178,
    SPLIT_BBOX_222,
    CardReader,
    ElixirReader,
    FastHUD,
    TimerPhaseReader,
    TowerHPReader,
    warp_to_canonical_arena,
)


def _img(row: Dict[str, Any]) -> np.ndarray:
    return cv2.imread(str(REPO / row["frame"]))


def _hand_crop(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x, y, bw, bh = (SPLIT_BBOX_222 if h / w >= 2.0 else SPLIT_BBOX_178)["hand"]
    return cv2.resize(img[int(h * y) : int(h * (y + bh)), int(w * x) : int(w * (x + bw))], HAND_CANONICAL_WH)


def eval_towers(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    errs, destroyed_ok, destroyed_n = [], 0, 0
    for r in rows:
        towers = {(t.team, t.slot): t for t in TowerHPReader.read(warp_to_canonical_arena(_img(r)), tower_level=r["tower_level"]).towers}
        for name, truth in r["hp_ratio"].items():
            _, _, _, _, team, slot = FIXED_TOWER_ROIS[name]
            t = towers[(team, slot)]
            if truth is None:
                destroyed_n += 1
                destroyed_ok += t.is_destroyed
            else:
                errs.append(1.0 if t.is_destroyed else abs(t.hp / t.max_hp - truth))
    return {
        "frames": len(rows), "towers": len(errs),
        "hp_ratio_mae_points": round(100 * float(np.mean(errs)), 2) if errs else None,
        "hp_ratio_max_points": round(100 * float(np.max(errs)), 2) if errs else None,
        "within_3_points": round(float(np.mean(np.array(errs) <= 0.03)), 4) if errs else None,
        "destroyed_recall": f"{destroyed_ok}/{destroyed_n}",
    }


def eval_hand(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_deck: Dict[tuple, CardReader] = {}
    pairs, avail, nxt, dup, elixir_ok = [], [0, 0], [0, 0], 0, 0
    for r in rows:
        deck = tuple(CanonicalCardID[c] for c in r["deck"])
        reader = by_deck.setdefault(deck, CardReader(known_deck=deck))
        crop = _hand_crop(_img(r))
        reading = reader.read(crop)
        ids = [c.card_id for c in reading.hand if c.card_id not in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY)]
        dup += len(ids) != len(set(ids))
        for sl, got in zip(r["slots"], reading.hand):
            pairs.append((sl["card"], got.card_id.name))
            avail[0] += got.is_available == sl["playable"]
            avail[1] += 1
        if r["next"]:
            nxt[0] += reading.upcoming.card_id.name == r["next"]
            nxt[1] += 1
        e = ElixirReader.read(crop)
        elixir_ok += e.is_valid and int(e.value + 1e-6) == r["elixir_digit"]
    rep = classification_report(pairs)
    return {
        "frames": len(rows), "slots": rep["n"], "card_accuracy": rep["accuracy"], "per_class": rep["per_class"],
        "confusion": rep["confusion"], "availability_accuracy": round(avail[0] / max(avail[1], 1), 4),
        "next_accuracy": f"{nxt[0]}/{nxt[1]}", "duplicate_hands": dup, "elixir_integer_accuracy": f"{elixir_ok}/{len(rows)}",
    }


def eval_clock(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    reader = TimerPhaseReader()
    errs, unread, phase_ok = [], 0, 0
    for r in rows:
        img = _img(r)
        c = reader.read_clock(img)
        if c is None:
            unread += 1
        else:
            errs.append(abs(c[0] - r["seconds_remaining"]))
        phase_ok += (reader.read(img, 0.0).phase == MatchPhase.DOUBLE_ELIXIR) == r["x2_visible"]
    return {
        "frames": len(rows), "read": len(errs), "unread": unread,
        "exact": int(sum(e == 0 for e in errs)), "mae_s": round(float(np.mean(errs)), 3) if errs else None,
        "phase_accuracy": round(phase_ok / max(len(rows), 1), 4),
    }


def eval_non_battle(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    hud = FastHUD()
    states = [hud.process(_img(r))[3] for r in rows]
    return {"frames": len(rows), "false_in_match": sum(s == ScreenState.IN_MATCH for s in states)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--role", choices=["calibration", "test"], default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    report: Dict[str, Any] = {"role": args.role or "all"}
    for name, fn in (("towers", eval_towers), ("hand", eval_hand), ("clock", eval_clock), ("non_battle", eval_non_battle)):
        rows = load_split(name, role=args.role)
        by_source = defaultdict(list)
        for r in rows:
            by_source[r["source"]].append(r)
        report[name] = {src: fn(rs) for src, rs in sorted(by_source.items())}
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
