"""Between matches: tap Battle in the lobby and OK on the results screen, as ClashRoyaleBuildABot's bot and Hasty-CR's
nav.py do, so the agent plays match after match on its own.

The lobby is recognised the way Build-a-Bot's ScreenDetector recognises screens: a 16x6 thumbnail of where the Battle
button sits, compared with a reference thumbnail (mean colour difference < LOBBY_MAX_DIFF). Build-a-Bot's own
references did not match this account's lobby (event Battle button with a crown counter: difference 29.8 against its
limit of 20), so the reference here was made the same way from this MuMu's 720x1280 lobby; on live match frames the
same box differs by 58-62. The results screen is not template-matched: after a match ends (MATCH_OVER, or the match
HUD gone for END_SILENCE_S, which covers a match decided on time with both kings standing) OK is tapped where
Build-a-Bot taps it, a few times at most, until the lobby shows again.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

LOBBY_BOX = (285, 945, 445, 1000)  # the word "Battle" on the lobby's Battle button, 720x1280 device pixels
LOBBY_REF = bytes.fromhex(
    "00bbff00bafe00bbfe00bbff00bbff00bbff00bbff00bbff00bbff00bbff00bbff00bbff00bbff00bbff00bbff00bbff9fc2d4bed6e2a5c6"
    "d603a5e407a5e203abeb15a9e291bfd501b1f353b0d654b0d750b0d856b1d705a6e317a6de05afefaec9d8b0c2cfd4dfe63d87acc0d2dcaa"
    "c8d89ebecff5f9fa87a6b9dfe9efd4e0e79ab2c379adc7e1eaefd0dce355b8dfaad2e4a0b6c6f5f9fba5bbc9bdced8d2dce33186afdce6eb"
    "0681b692bbd07ab3cd78b6d18eb6caf3f7f9aabdca48a1c893c0d5c5d5dfbfcdd6738ea3b0c1cda3b6c41ea0d4a3b8c601b6f86badcb57aa"
    "ce54aacf5e8ba6a3b5c2b5c6d2159dd40395d0048dc50395cf02a7e6039ad50398d401aff0039ad600bafe02a1df02a7e702a8e702a8e802"
    "a5e30395d001b1f2")
LOBBY_MAX_DIFF = 20.0
BATTLE_XY = (360, 975)  # Build-a-Bot Screens.LOBBY click (360, 1000), centred on this lobby's button
OK_XY = (360, 1161)  # Build-a-Bot Screens.BYPASS_END_OF_GAME click: the results screen's centred OK
END_SILENCE_S = 2.0  # after the caller settled the end (play_live waits 6 s without the match HUD)
OK_EVERY_S, OK_MAX = 3.0, 6
BATTLE_COOLDOWN_S = 10.0


def lobby_diff(frame_bgr: np.ndarray) -> float:
    h, w = frame_bgr.shape[:2]
    img = frame_bgr if (w, h) == (720, 1280) else cv2.resize(frame_bgr, (720, 1280), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = LOBBY_BOX
    th = cv2.resize(img[y1:y2, x1:x2], (16, 6), interpolation=cv2.INTER_AREA).astype(np.float32)
    ref = np.frombuffer(LOBBY_REF, np.uint8).reshape(6, 16, 3).astype(np.float32)
    return float(np.abs(th - ref).mean())


@dataclass
class Navigator:
    """step() -> the (x, y) to tap now, or None. Call it on every frame outside a match."""
    last_battle: float = -1e9
    match_ended_at: Optional[float] = None
    oks: int = 0
    last_ok: float = -1e9
    log: list = field(default_factory=list)

    def match_over(self, now: Optional[float] = None) -> None:
        self.match_ended_at, self.oks = (time.monotonic() if now is None else now), 0

    def step(self, frame_bgr: np.ndarray, in_match: bool, now: Optional[float] = None) -> Optional[Tuple[int, int]]:
        now = time.monotonic() if now is None else now
        if in_match:
            self.match_ended_at = None
            return None
        if lobby_diff(frame_bgr) < LOBBY_MAX_DIFF:
            self.match_ended_at = None
            if now - self.last_battle >= BATTLE_COOLDOWN_S:
                self.last_battle = now
                self.log.append((now, "battle"))
                return BATTLE_XY
            return None
        if self.match_ended_at is not None and now - self.match_ended_at >= END_SILENCE_S and self.oks < OK_MAX \
                and now - self.last_ok >= OK_EVERY_S:
            self.oks, self.last_ok = self.oks + 1, now
            self.log.append((now, "ok"))
            return OK_XY
        return None
