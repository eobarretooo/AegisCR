"""Passive recording of a live match for offline analysis (no input is ever sent).
  python scripts/record_live.py --seconds 20
Frames go to runs/rec/<time>/<seconds since start>.jpg, the name RecordedMatchSource replays with its timestamps.
Recordings hold game art and stay local (runs/ is git-ignored).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=20.0)
    args = ap.parse_args()
    from aegiscr.capture.source import ScrcpyStreamBridge
    from aegiscr.live.adb_input import MUMU_SERIAL

    out = ROOT / "runs" / "rec" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    src = ScrcpyStreamBridge(device_id=MUMU_SERIAL, transport="pyav")
    src.start()
    t0, last, n = time.monotonic(), -1, 0
    try:
        while time.monotonic() - t0 < args.seconds:
            f = src.get_latest_frame(timeout_s=0.1)
            if f is None or f.metadata.frame_id == last:
                continue
            last = f.metadata.frame_id
            cv2.imwrite(str(out / f"{(f.metadata.monotonic_ns / 1e9 - t0):09.3f}.jpg"), f.data, [cv2.IMWRITE_JPEG_QUALITY, 95])
            n += 1
    finally:
        src.stop()
    print(f"{n} frames in {out}")


if __name__ == "__main__":
    main()
