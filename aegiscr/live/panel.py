"""Live web panel: what the agent sees and decides, served on http://127.0.0.1:<port> (local only).

GET /        the page (panel.html)
GET /state   JSON snapshot: arena (towers, units with predicted positions), HUD, hand, opponent belief, pending taps,
             the last decisions with their reasons, telemetry
GET /frame   the latest analysed frame as JPEG, rendered by the Phase 3 diagnostic inspector (raw frame, annotated
             YOLO vision, 18x32 tactical map + HUD + telemetry), the same three panes as the README GIF
The capture / decision loop hands Panel.update() references only; drawing and JPEG encoding happen when the page
asks, and the page asks for the next frame only after showing the previous one, so no backlog can build up (an
MJPEG push stream queued frames faster than the viewer drew them and fell seconds behind).
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import cv2

from aegiscr.state.kinematic_predictor import predict_position

PAGE = (Path(__file__).with_name("panel.html")).read_bytes
PANEL_MIN_S = 0.2


def _name(x) -> str:
    return getattr(x, "value", None) if isinstance(getattr(x, "value", None), str) else getattr(x, "name", str(x))


def snapshot(state, horizon_s: float = 0.0) -> dict:
    b = state.belief
    ents = []
    for e in state.entities:
        p = predict_position(e, horizon_s) if horizon_s > 0 else e.position
        ents.append({"id": e.entity_id, "card": _name(e.card_id), "team": e.team.name, "kind": e.kind.name,
                     "x": round(e.position.x, 2), "y": round(e.position.y, 2), "px": round(p.x, 2), "py": round(p.y, 2),
                     "hp": round(e.hp / e.max_hp, 3) if e.max_hp else None, "conf": round(e.confidence, 2),
                     "uncertain": e.is_uncertain})
    return {
        "screen": state.screen_state.name, "hud_valid": state.hud_valid, "t": state.match_time_s,
        "clock": state.time_remaining_s, "phase": state.phase.name, "elixir": round(state.ally_elixir, 2),
        "reserved": round(state.reserved_elixir, 2),
        "hand": [{"slot": i, "card": _name(h.card_id), "cost": h.elixir_cost, "ready": h.is_available}
                 for i, h in enumerate(state.hand)],
        "next": _name(state.upcoming_card.card_id) if state.upcoming_card else None,
        "towers": [{"slot": t.slot.name, "team": t.team.name, "hp": t.hp, "max": t.max_hp,
                    "down": bool(t.is_destroyed or t.hp <= 0)} for t in state.towers],
        "units": ents,
        "opponent": {"elixir": [round(b.opponent_elixir_min, 1), round(b.opponent_elixir_mode, 1), round(b.opponent_elixir_max, 1)],
                     "deck": [_name(c) for c in b.known_opponent_deck], "cycle": [_name(c) for c in b.opponent_cycle_queue],
                     "hand_guess": [_name(c) for c in b.predicted_hand], "plays": b.opponent_plays_seen},
        "pending": [{"card": _name(a.command.card_id), "x": a.command.target.x, "y": a.command.target.y,
                     "status": a.status.name} for a in state.pending_actions],
        "horizon_s": round(horizon_s, 3),
    }


class Panel:
    def __init__(self, port: int = 8765, renderer=None) -> None:
        self.port = port
        self.renderer = renderer  # (frame, detections, tracks, state) -> BGR image; None = the frame with YOLO boxes
        self._lock = threading.Lock()
        self._new_frame = threading.Condition(self._lock)
        self._fid = 0
        self._jpeg_cache = (-1, b"")
        self._last_render = 0.0
        self._state: dict = {"screen": "WAITING"}
        self._frame = None
        self._dets = ()
        self.decisions: deque = deque(maxlen=14)
        self.telemetry: dict = {}

    def update(self, state=None, frame_bgr=None, decision: Optional[dict] = None, horizon_s: float = 0.0,
               detections=None, tracks=None, raw_frame=None, **telemetry) -> None:
        snap = snapshot(state, horizon_s) if state is not None else None
        with self._lock:
            if snap is not None:
                self._state = snap
            if frame_bgr is not None:
                self._frame, self._dets = frame_bgr, tuple(detections or ())
                self._render_args = (raw_frame, tuple(detections or ()), tuple(tracks or ()), state)
                self._fid += 1
                self._new_frame.notify_all()
            if decision is not None:
                self.decisions.appendleft(decision)
            self.telemetry.update(telemetry)

    def next_frame(self, after: int, timeout_s: float = 1.0) -> tuple:
        """(frame id, JPEG) of the first frame newer than `after`, waiting for it; each frame is encoded once."""
        time.sleep(max(0.0, self._last_render + PANEL_MIN_S - time.monotonic()))  # the panel never costs more than 5 fps
        self._last_render = time.monotonic()
        with self._new_frame:
            self._new_frame.wait_for(lambda: self._fid > after and self._frame is not None, timeout=timeout_s)
            fid, frame, dets = self._fid, self._frame, self._dets
            args = getattr(self, "_render_args", None)
            cached = self._jpeg_cache
        if cached[0] != fid:
            if self.renderer is not None and args is not None and args[0] is not None and args[3] is not None:
                img = self.renderer(*args)
                cached = (fid, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes())
            else:
                cached = (fid, self._annotated(frame, dets))
            with self._lock:
                self._jpeg_cache = cached
        return cached

    @staticmethod
    def _annotated(frame, dets) -> bytes:
        """The frame at half size with every YOLO box: team colour, card, confidence; thin when uncertain."""
        from aegiscr.contracts.geometry import BoardWarp
        from aegiscr.contracts.primitives import Team

        img = cv2.resize(frame, (frame.shape[1] // 2, frame.shape[0] // 2), interpolation=cv2.INTER_AREA)
        warp = BoardWarp(frame.shape[1], frame.shape[0])
        for d in dets:
            x1, y1 = warp.canonical_to_screen(d.bbox_pixel[0], d.bbox_pixel[1])
            x2, y2 = warp.canonical_to_screen(d.bbox_pixel[2], d.bbox_pixel[3])
            p1, p2 = (int(x1 / 2), int(y1 / 2)), (int(x2 / 2), int(y2 / 2))
            c = (235, 140, 40) if d.team == Team.ALLY else (60, 60, 230)
            cv2.rectangle(img, p1, p2, c, 1 if d.is_uncertain else 2)
            label = f"{_name(d.card_id)} {d.confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.rectangle(img, (p1[0], p1[1] - th - 4), (p1[0] + tw + 4, p1[1]), c, -1)
            cv2.putText(img, label, (p1[0] + 2, p1[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def _payload(self) -> bytes:
        with self._lock:
            return json.dumps({**self._state, "decisions": list(self.decisions), "telemetry": self.telemetry}).encode()

    def serve(self) -> str:
        panel = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                path = self.path.split("?")[0]
                if path == "/":
                    body, ctype = PAGE(), "text/html; charset=utf-8"
                elif path == "/state":
                    body, ctype = panel._payload(), "application/json"
                elif path == "/frame":
                    q = self.path.partition("?")[2]
                    after = int(q.partition("after=")[2].split("&")[0] or -1) if "after=" in q else -1
                    fid, body = panel.next_frame(after)
                    if not body:
                        self.send_error(503)
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("X-Frame-Id", str(fid))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True, name="aegiscr-panel").start()
        return f"http://127.0.0.1:{self.port}"
