"""Benchmarks VisionPipeline on recorded frames: latency (mean / P95), FPS, process RAM and dedicated VRAM.

Windows only (RAM via GetProcessMemoryInfo, VRAM via the "GPU Process Memory" performance counter).
Usage:
  python scripts/benchmark_pipeline.py --frames-dir Referencias/RoyaleBot/runs/live_frames/match_20261123_005933 --loops 3
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from aegiscr.contracts.schemas import FrameMetadata, RawFrame  # noqa: E402
from aegiscr.vision.pipeline import VisionPipeline  # noqa: E402


class _PMC(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def rss_mib() -> float:
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        raise OSError(ctypes.get_last_error(), "K32GetProcessMemoryInfo failed")
    return pmc.WorkingSetSize / 2**20


def vram_mib() -> float | None:
    """Dedicated GPU memory of this process (sum over adapters), or None if the counter is unavailable."""
    cmd = (
        f"(Get-Counter '\\GPU Process Memory(pid_{os.getpid()}*)\\Dedicated Usage' -ErrorAction SilentlyContinue)"
        ".CounterSamples | Measure-Object -Property CookedValue -Sum | Select-Object -ExpandProperty Sum"
    )
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=30).stdout.strip()
        return float(out) / 2**20 if out else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--loops", type=int, default=1, help="Replay the folder this many times (long-session stability).")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--json", default=None, help="Optional path for the JSON result.")
    args = ap.parse_args()

    paths = sorted(glob.glob(str(Path(args.frames_dir) / "*.jpg"))) + sorted(glob.glob(str(Path(args.frames_dir) / "*.png")))
    frames = [cv2.imread(p) for p in paths]
    if not frames:
        raise SystemExit(f"no frames in {args.frames_dir}")

    pipe = VisionPipeline(prefer_directml=not args.cpu_only)
    rss_start = rss_mib()
    lat, rss_trace = [], []
    t_all = time.perf_counter()
    k = 0
    for loop in range(args.loops):
        pipe.reset()
        for img in frames:
            meta = FrameMetadata(frame_id=k, capture_timestamp_s=k * 0.05, monotonic_ns=time.monotonic_ns(), width=img.shape[1], height=img.shape[0])
            t0 = time.perf_counter()
            pipe.update(RawFrame(data=img, metadata=meta))
            lat.append((time.perf_counter() - t0) * 1000.0)
            k += 1
        rss_trace.append(rss_mib())
    wall = time.perf_counter() - t_all
    warm = np.array(lat[5:] if len(lat) > 10 else lat)
    result = {
        "frames_dir": args.frames_dir,
        "frames": k,
        "provider": pipe.detector.active_provider,
        "latency_mean_ms": round(float(warm.mean()), 2),
        "latency_p95_ms": round(float(np.percentile(warm, 95)), 2),
        "latency_max_ms": round(float(warm.max()), 2),
        "throughput_fps": round(k / wall, 2),
        "rss_start_mib": round(rss_start, 1),
        "rss_end_mib": round(rss_trace[-1], 1),
        "rss_per_loop_mib": [round(r, 1) for r in rss_trace],
        "vram_dedicated_mib": None if (v := vram_mib()) is None else round(v, 1),
    }
    print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
