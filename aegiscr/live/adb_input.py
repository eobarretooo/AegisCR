"""Taps on MuMu through one long-lived `adb shell` (the references' measured fix: a fresh `adb shell` per play costs
~40 ms, Hasty-CR live_play.py). Only the MuMu endpoint is accepted, never another device (the physical phone)."""

from __future__ import annotations

import subprocess
import threading
from typing import Tuple

from aegiscr.contracts.geometry import BoardWarp

MUMU_ADB = r"D:\Program Files\Netease\MuMuPlayer\nx_device\12.0\shell\adb.exe"
MUMU_SERIAL = "127.0.0.1:16384"
HAND_BOX_178 = (0.000, 0.825, 1.000, 0.175)  # vision.hud SPLIT_BBOX_178["hand"]
HAND_BOX_222 = (0.000, 0.850, 1.000, 0.150)
SLOT_BOXES = ((0.222, 0.020, 0.185, 0.725), (0.410, 0.020, 0.185, 0.725),  # vision.hud HAND_SLOT_BOXES[1:]
              (0.600, 0.020, 0.185, 0.725), (0.785, 0.020, 0.185, 0.725))


def card_centre(slot: int, w: int, h: int) -> Tuple[int, int]:
    hx, hy, hw, hh = HAND_BOX_222 if h / w >= 2.0 else HAND_BOX_178
    bx, by, bw, bh = SLOT_BOXES[slot]
    return round((hx + (bx + bw / 2) * hw) * w), round((hy + (by + bh / 2) * hh) * h)


def tile_pixel(tx: int, ty: int, w: int, h: int) -> Tuple[int, int]:
    x, y = BoardWarp(w, h).tile_to_screen(tx + 0.5, ty + 0.5)
    return round(x), round(y)


class Tapper:
    def __init__(self, serial: str = MUMU_SERIAL, adb: str = MUMU_ADB) -> None:
        if serial != MUMU_SERIAL:
            raise ValueError(f"refusing to tap on {serial}: only the MuMu endpoint {MUMU_SERIAL} is allowed")
        self.cmd = [adb, "-s", serial, "shell"]
        self._lock = threading.Lock()
        self._proc = None

    def _open(self) -> None:
        self._proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL, text=True)

    def play(self, card_xy: Tuple[int, int], tile_xy: Tuple[int, int]) -> bool:
        """Card then tile, two plain taps (a swipe can be read as an aborted drag, RoyaleBot adb_io.py)."""
        return self._send(f"input tap {card_xy[0]} {card_xy[1]}; input tap {tile_xy[0]} {tile_xy[1]}\n")

    def tap(self, xy: Tuple[int, int]) -> bool:
        """One tap (menus: Battle, OK)."""
        return self._send(f"input tap {xy[0]} {xy[1]}\n")

    def _send(self, line: str) -> bool:
        """True once the line is written to the shell; False if the shell could not be (re)opened or written twice."""
        with self._lock:
            for _ in range(2):
                try:
                    if self._proc is None or self._proc.poll() is not None:
                        self._open()
                    self._proc.stdin.write(line)
                    self._proc.stdin.flush()
                    return True
                except (OSError, ValueError):
                    self._proc = None
            return False

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.terminate()
            except OSError:
                pass
            self._proc = None
