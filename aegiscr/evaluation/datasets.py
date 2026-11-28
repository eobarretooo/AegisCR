"""Loader for the hand-read ground truth in datasets/aegiscr_val_v1 (annotations only; frames stay local)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DATASET_DIR = Path(__file__).resolve().parents[2] / "datasets" / "aegiscr_val_v1"


def load_split(name: str, role: Optional[str] = None, only_available: bool = True) -> List[Dict[str, Any]]:
    """Rows of datasets/aegiscr_val_v1/<name>.json, optionally filtered by role ("calibration" / "test").

    only_available drops rows whose frame is not on this machine (frames are local, not in Git).
    """
    rows = json.loads((DATASET_DIR / f"{name}.json").read_text(encoding="utf-8"))
    root = DATASET_DIR.parents[1]
    return [
        r for r in rows
        if (role is None or r["role"] == role) and (not only_available or (root / r["frame"]).exists())
    ]
