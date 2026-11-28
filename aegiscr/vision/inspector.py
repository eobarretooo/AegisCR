# aegiscr/vision/inspector.py
"""Standalone passive visual diagnostic inspector and telemetry runner for AegisCR Phase 3."""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from aegiscr.capture.source import RecordedMatchSource, ScrcpyStreamBridge
from aegiscr.contracts.geometry import (
    ARENA_CANONICAL_WH,
    ARENA_HEIGHT_TILES,
    ARENA_WIDTH_TILES,
    BoardWarp,
    LEFT_BRIDGE_X,
    RIGHT_BRIDGE_X,
    RIVER_Y,
    TilePoint,
)
from aegiscr.contracts.interfaces import FrameSource
from aegiscr.contracts.primitives import (
    CanonicalCardID,
    EntityKind,
    ScreenState,
    Team,
    TowerSlot,
)
from aegiscr.contracts.schemas import EntityState, FrameMetadata, MatchState, RawFrame
from aegiscr.vision.detector import DetectedEntity
from aegiscr.vision.hud import (
    FIXED_TOWER_ROIS,
    FastHUD,
    HAND_SLOT_BOXES,
    SPLIT_BBOX_178,
    SPLIT_BBOX_222,
)
from aegiscr.vision.pipeline import VisionPipeline
from aegiscr.vision.tracker import TrackedEntity, TrackState

logger = logging.getLogger("aegiscr.vision.inspector")

# BGR Color Palette (high-contrast diagnostic theme)
COLOR_BG_DARK = (18, 20, 24)
COLOR_PANEL_BG = (26, 29, 36)
COLOR_HEADER_BG = (34, 39, 48)
COLOR_BORDER = (72, 78, 92)
COLOR_TEXT_MAIN = (238, 242, 248)
COLOR_TEXT_DIM = (165, 174, 190)
COLOR_ALLY = (255, 205, 35)      # Bright Cyan-Blue (BGR)
COLOR_ENEMY = (60, 65, 255)      # Vivid Crimson-Red (BGR)
COLOR_UNCERTAIN = (0, 225, 255)  # Warning Yellow (BGR)
COLOR_OOB = (255, 40, 255)       # Bright Warning Magenta (BGR)
COLOR_OK = (95, 225, 110)        # Emerald Green (BGR)
COLOR_WARN = (40, 165, 255)      # Orange Warning (BGR)
COLOR_RIVER = (210, 135, 45)     # River Blue (BGR)
COLOR_BRIDGE = (95, 150, 195)    # Bridge Wood Tan (BGR)
COLOR_ARENA_ALLY = (42, 68, 46)
COLOR_ARENA_ENEMY = (42, 54, 68)
COLOR_OOB_ZONE = (36, 20, 42)

# Canonical 18x32 Crown Tower center reference tiles for tactical grid comparison
CANONICAL_TOWER_CENTERS: Tuple[Tuple[str, float, float, Team], ...] = (
    ("E_KING", 9.0, 29.0, Team.ENEMY),
    ("E_LEFT", 3.5, 25.5, Team.ENEMY),
    ("E_RIGHT", 14.5, 25.5, Team.ENEMY),
    ("A_LEFT", 3.5, 6.5, Team.ALLY),
    ("A_RIGHT", 14.5, 6.5, Team.ALLY),
    ("A_KING", 9.0, 3.0, Team.ALLY),
)


@dataclass(slots=True, frozen=True)
class DiagnosticTelemetry:
    """Point-in-time capture, inference, and anomaly telemetry snapshot."""

    frame_index: int = 0
    frame_id: int = 0
    capture_fps: float = 0.0
    inference_fps: float = 0.0
    last_latency_ms: float = 0.0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    dropped_frames: int = 0
    duplicate_frames: int = 0
    delayed_frames: int = 0
    is_duplicate_frame: bool = False
    is_delayed_frame: bool = False
    total_entities: int = 0
    troop_entities: int = 0
    building_entities: int = 0
    spell_entities: int = 0
    leaked_tower_entities: int = 0
    oob_entities: int = 0
    uncertain_entities: int = 0
    duplicate_hand_cards: int = 0
    emulator_state: str = "OFFLINE_RECORDED"
    connection_state: str = "RECORDED_DISK"
    source_name: str = "recorded"


@dataclass(slots=True, frozen=True)
class FrameInspectionRecord:
    """Structured per-frame inspection result combining raw detections, tracks, state, and image."""

    frame_name: str
    frame_id: int
    width: int
    height: int
    match_time_s: float
    time_remaining_s: float
    phase: str
    screen_state: str
    ally_elixir: float
    opponent_elixir_mode: float
    detections_count: int
    tracks_count: int
    entities_count: int
    leaked_towers_count: int
    ally_towers_inverted_to_enemy: int
    oob_detections_count: int
    oob_entities_count: int
    uncertain_entities_count: int
    duplicate_hand_cards_count: int
    hand_cards: Tuple[Dict[str, Any], ...]
    upcoming_card: Optional[Dict[str, Any]]
    towers: Tuple[Dict[str, Any], ...]
    detections: Tuple[Dict[str, Any], ...]
    entities: Tuple[Dict[str, Any], ...]
    telemetry: DiagnosticTelemetry
    rendered_bgr: Optional[np.ndarray] = field(default=None, repr=False)


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 8,
) -> None:
    """Draws an axis-aligned dashed rectangle in-place on img."""
    x1, y1 = pt1
    x2, y2 = pt2
    if x2 <= x1 or y2 <= y1:
        return

    for x in range(x1, x2, dash_len * 2):
        cv2.line(img, (x, y1), (min(x + dash_len, x2), y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x, y2), (min(x + dash_len, x2), y2), color, thickness, cv2.LINE_AA)
    for y in range(y1, y2, dash_len * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash_len, y2)), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2, min(y + dash_len, y2)), color, thickness, cv2.LINE_AA)


def _draw_label_pill(
    img: np.ndarray,
    lines: Sequence[str],
    anchor_xy: Tuple[int, int],
    border_color: Tuple[int, int, int],
    text_colors: Optional[Sequence[Tuple[int, int, int]]] = None,
    font_scale: float = 0.38,
    thickness: int = 1,
) -> Tuple[int, int, int, int]:
    """Draws a multi-line semi-transparent dark text pill clamped inside img bounds."""
    h, w = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad_x, pad_y, line_gap = 5, 4, 4

    sizes = [cv2.getTextSize(line, font, font_scale, thickness)[0] for line in lines]
    box_w = max((s[0] for s in sizes), default=10) + pad_x * 2
    line_h = max((s[1] for s in sizes), default=10)
    box_h = len(lines) * line_h + max(0, len(lines) - 1) * line_gap + pad_y * 2

    x0 = max(2, min(w - box_w - 2, anchor_xy[0]))
    y0 = max(2, min(h - box_h - 2, anchor_xy[1]))
    x1, y1 = x0 + box_w, y0 + box_h

    roi = img[y0:y1, x0:x1]
    if roi.size > 0:
        dark = np.full_like(roi, 14)
        cv2.addWeighted(dark, 0.78, roi, 0.22, 0.0, dst=roi)
    cv2.rectangle(img, (x0, y0), (x1, y1), border_color, 1, cv2.LINE_AA)

    for idx, line in enumerate(lines):
        ty = y0 + pad_y + (idx + 1) * line_h + idx * line_gap - 1
        t_col = text_colors[idx] if (text_colors and idx < len(text_colors)) else COLOR_TEXT_MAIN
        cv2.putText(img, line, (x0 + pad_x, ty), font, font_scale, t_col, thickness, cv2.LINE_AA)

    return x0, y0, x1, y1


def _clone_tracked_entity(trk: TrackedEntity) -> TrackedEntity:
    """Creates a detached snapshot of TrackedEntity so inspection never mutates tracker state."""
    return TrackedEntity(
        track_id=trk.track_id,
        card_id=trk.card_id,
        team=trk.team,
        kind=trk.kind,
        position=TilePoint(x=trk.position.x, y=trk.position.y),
        velocity=(float(trk.velocity[0]), float(trk.velocity[1])),
        confidence=float(trk.confidence),
        state=trk.state,
        is_uncertain=bool(trk.is_uncertain),
        hp_fraction=float(trk.hp_fraction),
        age_frames=int(trk.age_frames),
        time_since_update=int(trk.time_since_update),
        trajectory=list(trk.trajectory),
    )


def probe_mumu_emulator_state(mumu_manager_path: Optional[Path | str] = None) -> Tuple[str, str]:
    """Read-only probe of local MuMu Player 12 VM status without launching processes or sending input."""
    candidates: List[Path] = []
    if mumu_manager_path:
        candidates.append(Path(mumu_manager_path))
    candidates.extend(
        [
            Path(r"D:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe"),
            Path(r"C:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe"),
        ]
    )
    mgr = next((p for p in candidates if p.exists()), None)
    if mgr is None:
        return "MUMU_MANAGER_NOT_FOUND", "DISCONNECTED"

    try:
        proc = subprocess.run(
            [str(mgr), "info", "-v", "all"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return "MUMU_RPC_UNAVAILABLE", "DISCONNECTED"
        payload = json.loads(proc.stdout)
        vms = payload.values() if isinstance(payload, dict) and "is_android_started" not in payload else [payload]
        for vm in vms:
            if isinstance(vm, dict) and vm.get("is_android_started"):
                adb_port = vm.get("adb_port")
                port_str = f":{adb_port}" if adb_port else ""
                return f"ANDROID_RUNNING{port_str}", "VM_ACTIVE"
        return "VM_STOPPED_LAUNCHER_IDLE", "PENDING_USER_OPEN_MUMU"
    except Exception:
        return "MUMU_PROBE_ERROR", "DISCONNECTED"


def count_duplicate_hand_cards(match_state: MatchState) -> int:
    """Counts extra duplicate non-UNKNOWN, non-EMPTY cards present simultaneously in 4-card hand."""
    seen: set[CanonicalCardID] = set()
    dups = 0
    for c in match_state.hand:
        if c.card_id in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY):
            continue
        if c.card_id in seen:
            dups += 1
        else:
            seen.add(c.card_id)
    return dups


class VisionDiagnosticInspector:
    """Side-by-side visual diagnostic renderer and passive telemetry collector for VisionPipeline."""

    def __init__(
        self,
        pipeline: Optional[VisionPipeline] = None,
        prefer_directml: bool = True,
        target_display_height: int = 1280,
    ) -> None:
        self.pipeline = pipeline or VisionPipeline(prefer_directml=prefer_directml)
        self.target_display_height = max(720, int(target_display_height))

        self._latencies_ms: List[float] = []
        self._inference_timestamps_s: List[float] = []
        self._frame_count: int = 0
        self._duplicate_frames: int = 0
        self._delayed_frames: int = 0
        self._dropped_frames_base: int = 0

    def reset_telemetry(self) -> None:
        """Clears accumulated latency, FPS, and frame anomaly counters."""
        self._latencies_ms.clear()
        self._inference_timestamps_s.clear()
        self._frame_count = 0
        self._duplicate_frames = 0
        self._delayed_frames = 0
        self._dropped_frames_base = 0

    @staticmethod
    def compute_latency_stats(latencies_ms: Sequence[float]) -> Tuple[float, float]:
        """Returns (mean_ms, p95_ms) across recorded frame latencies."""
        if not latencies_ms:
            return 0.0, 0.0
        arr = np.asarray(latencies_ms, dtype=np.float64)
        return float(np.mean(arr)), float(np.percentile(arr, 95))

    def build_telemetry(
        self,
        frame: RawFrame,
        match_state: MatchState,
        latency_ms: float,
        *,
        source: Optional[FrameSource] = None,
        emulator_state: str = "OFFLINE_RECORDED",
        connection_state: str = "RECORDED_DISK",
    ) -> DiagnosticTelemetry:
        """Updates rolling telemetry counters and produces an immutable DiagnosticTelemetry snapshot."""
        now_perf = time.perf_counter()
        self._frame_count += 1
        self._latencies_ms.append(float(latency_ms))
        self._inference_timestamps_s.append(now_perf)
        if len(self._inference_timestamps_s) > 60:
            self._inference_timestamps_s.pop(0)

        inf_fps = 0.0
        if len(self._inference_timestamps_s) >= 2:
            dt = self._inference_timestamps_s[-1] - self._inference_timestamps_s[0]
            if dt > 1e-6:
                inf_fps = (len(self._inference_timestamps_s) - 1) / dt
        elif latency_ms > 1e-3:
            inf_fps = 1000.0 / latency_ms

        is_dup = bool(getattr(frame.metadata, "is_duplicate", False))
        is_delayed = bool(getattr(frame.metadata, "is_delayed", frame.is_stale()))
        if is_dup:
            self._duplicate_frames += 1
        if is_delayed:
            self._delayed_frames += 1

        # Query optional source/buffer counters without coupling to unmerged capture internals
        buf = getattr(source, "buffer", None) if source is not None else None
        buf_metrics = getattr(buf, "metrics", None) if buf is not None else None

        src_dropped = getattr(source, "dropped_frames", None) if source is not None else None
        if src_dropped is None and buf_metrics is not None:
            src_dropped = getattr(buf_metrics, "dropped_frames", 0)
        dropped_total = int(src_dropped) if src_dropped is not None else self._dropped_frames_base

        src_dups = getattr(source, "duplicate_frames", None) if source is not None else None
        dup_total = max(self._duplicate_frames, int(src_dups)) if src_dups is not None else self._duplicate_frames

        cap_fps = float(frame.metadata.fps_estimate)
        if cap_fps <= 0.0 and buf_metrics is not None:
            cap_fps = float(getattr(buf_metrics, "current_fps", 0.0))

        src_conn = getattr(source, "connection_state", None) if source is not None else None
        if src_conn:
            connection_state = str(src_conn)
        src_emu = getattr(source, "emulator_state", None) if source is not None else None
        if src_emu:
            emulator_state = str(src_emu)

        mean_ms, p95_ms = self.compute_latency_stats(self._latencies_ms)

        ents = match_state.entities
        troops = sum(1 for e in ents if e.kind == EntityKind.TROOP)
        buildings = sum(1 for e in ents if e.kind == EntityKind.BUILDING)
        spells = sum(1 for e in ents if e.kind == EntityKind.SPELL)
        leaked_towers = sum(1 for e in ents if e.kind == EntityKind.TOWER)
        oob_ents = sum(1 for e in ents if not e.position.is_valid())
        uncertain_ents = sum(1 for e in ents if e.is_uncertain)
        dup_hand = count_duplicate_hand_cards(match_state)

        return DiagnosticTelemetry(
            frame_index=self._frame_count,
            frame_id=int(frame.metadata.frame_id),
            capture_fps=round(cap_fps, 2),
            inference_fps=round(inf_fps, 2),
            last_latency_ms=round(latency_ms, 2),
            mean_latency_ms=round(mean_ms, 2),
            p95_latency_ms=round(p95_ms, 2),
            dropped_frames=dropped_total,
            duplicate_frames=dup_total,
            delayed_frames=self._delayed_frames,
            is_duplicate_frame=is_dup,
            is_delayed_frame=is_delayed,
            total_entities=len(ents),
            troop_entities=troops,
            building_entities=buildings,
            spell_entities=spells,
            leaked_tower_entities=leaked_towers,
            oob_entities=oob_ents,
            uncertain_entities=uncertain_ents,
            duplicate_hand_cards=dup_hand,
            emulator_state=emulator_state,
            connection_state=connection_state,
            source_name=str(frame.metadata.source_name),
        )

    def inspect_frame(
        self,
        frame: RawFrame,
        *,
        frame_name: str = "",
        render: bool = True,
        source: Optional[FrameSource] = None,
        emulator_state: str = "OFFLINE_RECORDED",
        connection_state: str = "RECORDED_DISK",
    ) -> FrameInspectionRecord:
        """Runs VisionPipeline.update(frame) once while non-invasively capturing intermediate detections & tracks."""
        captured_dets: List[DetectedEntity] = []
        captured_tracks: List[TrackedEntity] = []

        orig_detect = self.pipeline.detector.detect
        orig_track_update = self.pipeline.tracker.update

        def _spy_detect(arena_bgr: np.ndarray) -> List[DetectedEntity]:
            dets = orig_detect(arena_bgr)
            captured_dets.extend(dets)
            return dets

        def _spy_track_update(detections: Sequence[DetectedEntity], timestamp_s: float) -> List[TrackedEntity]:
            trks = orig_track_update(detections, timestamp_s=timestamp_s)
            captured_tracks.extend(_clone_tracked_entity(t) for t in trks)
            return trks

        self.pipeline.detector.detect = _spy_detect  # type: ignore[method-assign]
        self.pipeline.tracker.update = _spy_track_update  # type: ignore[method-assign]
        try:
            t0 = time.perf_counter()
            match_state = self.pipeline.update(frame)
            latency_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            self.pipeline.detector.detect = orig_detect  # type: ignore[method-assign]
            self.pipeline.tracker.update = orig_track_update  # type: ignore[method-assign]

        telemetry = self.build_telemetry(
            frame=frame,
            match_state=match_state,
            latency_ms=latency_ms,
            source=source,
            emulator_state=emulator_state,
            connection_state=connection_state,
        )

        rendered = (
            self.render_comparison_frame(
                frame=frame,
                detections=captured_dets,
                tracked_entities=captured_tracks,
                match_state=match_state,
                telemetry=telemetry,
            )
            if render
            else None
        )

        h, w = frame.data.shape[:2]
        crop_h = ARENA_CANONICAL_WH[1]
        warp = BoardWarp(frame_w=w, frame_h=h)

        def scr(cx: float, cy: float) -> Tuple[float, float]:
            return warp.canonical_to_screen(cx, cy)

        ally_tower_inversions = sum(
            1
            for d in captured_dets
            if d.kind == EntityKind.TOWER and d.cy_pixel >= 0.5 * crop_h and d.team == Team.ENEMY
        )
        oob_dets = sum(1 for d in captured_dets if not d.arena_position.is_valid())

        det_dicts = tuple(
            {
                "raw_label": d.raw_label,
                "card_id": d.card_id.value,
                "team": d.team.name,
                "kind": d.kind.name,
                "confidence": round(d.confidence, 4),
                "is_uncertain": d.is_uncertain,
                "screen_px": [int(round(v)) for v in scr(d.cx_pixel, d.cy_pixel)],
                "bbox_screen_px": [round(v, 1) for v in (*scr(*d.bbox_pixel[:2]), *scr(*d.bbox_pixel[2:]))],
                "tile_xy": [round(d.arena_position.x, 3), round(d.arena_position.y, 3)],
                "tile_valid": d.arena_position.is_valid(),
            }
            for d in captured_dets
        )

        ent_dicts = tuple(
            {
                "entity_id": e.entity_id,
                "card_id": e.card_id.value,
                "team": e.team.name,
                "kind": e.kind.name,
                "tile_xy": [round(e.position.x, 3), round(e.position.y, 3)],
                "tile_valid": e.position.is_valid(),
                "hp": e.hp,
                "max_hp": e.max_hp,
                "confidence": e.confidence,
                "is_uncertain": e.is_uncertain,
            }
            for e in match_state.entities
        )

        hand_dicts = tuple(
            {
                "slot": c.slot.name,
                "card_id": c.card_id.value,
                "elixir_cost": c.elixir_cost,
                "is_available": c.is_available,
            }
            for c in match_state.hand
        )
        up_dict = (
            {
                "slot": match_state.upcoming_card.slot.name,
                "card_id": match_state.upcoming_card.card_id.value,
                "elixir_cost": match_state.upcoming_card.elixir_cost,
                "is_available": match_state.upcoming_card.is_available,
            }
            if match_state.upcoming_card is not None
            else None
        )
        tower_dicts = tuple(
            {
                "slot": t.slot.name,
                "team": t.team.name,
                "hp": t.hp,
                "max_hp": t.max_hp,
                "is_active": t.is_active,
                "is_destroyed": t.is_destroyed,
            }
            for t in match_state.towers
        )

        return FrameInspectionRecord(
            frame_name=frame_name or f"frame_{frame.metadata.frame_id:05d}",
            frame_id=int(frame.metadata.frame_id),
            width=w,
            height=h,
            match_time_s=match_state.match_time_s,
            time_remaining_s=match_state.time_remaining_s,
            phase=match_state.phase.name,
            screen_state=match_state.screen_state.name,
            ally_elixir=match_state.ally_elixir,
            opponent_elixir_mode=match_state.belief.opponent_elixir_mode,
            detections_count=len(captured_dets),
            tracks_count=len(captured_tracks),
            entities_count=len(match_state.entities),
            leaked_towers_count=telemetry.leaked_tower_entities,
            ally_towers_inverted_to_enemy=ally_tower_inversions,
            oob_detections_count=oob_dets,
            oob_entities_count=telemetry.oob_entities,
            uncertain_entities_count=telemetry.uncertain_entities,
            duplicate_hand_cards_count=telemetry.duplicate_hand_cards,
            hand_cards=hand_dicts,
            upcoming_card=up_dict,
            towers=tower_dicts,
            detections=det_dicts,
            entities=ent_dicts,
            telemetry=telemetry,
            rendered_bgr=rendered,
        )

    def render_comparison_frame(
        self,
        frame: RawFrame,
        detections: Sequence[DetectedEntity],
        tracked_entities: Sequence[TrackedEntity],
        match_state: MatchState,
        telemetry: Optional[DiagnosticTelemetry] = None,
    ) -> np.ndarray:
        """Renders a 3-pane diagnostic comparison image without mutating any input object.

        Layout:
          - Left Pane: Untouched Raw BGR Frame + metadata header strip
          - Center Pane: Annotated Vision Frame (BBoxes, IDs, px/tile coords, OOB/UNCERTAIN, HUD ROIs)
          - Right Pane: 18x32 Canonical Arena Mini-Map (with OOB zones) + HUD Readout + Telemetry Dashboard
        """
        telem = telemetry or DiagnosticTelemetry(
            frame_id=frame.metadata.frame_id,
            capture_fps=frame.metadata.fps_estimate,
            total_entities=len(match_state.entities),
            troop_entities=sum(1 for e in match_state.entities if e.kind == EntityKind.TROOP),
            leaked_tower_entities=sum(1 for e in match_state.entities if e.kind == EntityKind.TOWER),
            oob_entities=sum(1 for e in match_state.entities if not e.position.is_valid()),
            uncertain_entities=sum(1 for e in match_state.entities if e.is_uncertain),
            duplicate_hand_cards=count_duplicate_hand_cards(match_state),
            source_name=frame.metadata.source_name,
        )

        orig_bgr = frame.data
        src_h, src_w = orig_bgr.shape[:2]
        disp_h = self.target_display_height
        scale = disp_h / max(src_h, 1)
        disp_w = max(360, int(round(src_w * scale)))

        if (disp_w, disp_h) != (src_w, src_h):
            raw_pane_img = cv2.resize(orig_bgr, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
            ann_pane_img = raw_pane_img.copy()
        else:
            raw_pane_img = orig_bgr.copy()
            ann_pane_img = orig_bgr.copy()

        self._draw_annotated_frame_overlay(
            ann_bgr=ann_pane_img,
            src_w=src_w,
            src_h=src_h,
            scale=scale,
            detections=detections,
            tracked_entities=tracked_entities,
            match_state=match_state,
        )

        header_h = 46
        gap = 10
        right_w = 640
        total_h = header_h + disp_h + gap * 2
        total_w = gap * 4 + disp_w * 2 + right_w

        canvas = np.full((total_h, total_w, 3), COLOR_BG_DARK, dtype=np.uint8)

        # Left Pane: Original Raw Frame (pixels inside raw_pane_img are 100% unedited)
        x_left = gap
        self._draw_pane_header(
            canvas,
            x=x_left,
            y=gap,
            w=disp_w,
            h=header_h,
            title=f"RAW FRAME #{frame.metadata.frame_id} ({src_w}x{src_h})",
            subtitle=f"src={frame.metadata.source_name} | t={match_state.match_time_s:.2f}s",
            accent=COLOR_TEXT_DIM,
        )
        canvas[gap + header_h : gap + header_h + disp_h, x_left : x_left + disp_w] = raw_pane_img
        cv2.rectangle(
            canvas,
            (x_left, gap + header_h),
            (x_left + disp_w - 1, gap + header_h + disp_h - 1),
            COLOR_BORDER,
            1,
        )

        # Center Pane: Annotated Vision + HUD ROIs
        x_center = x_left + disp_w + gap
        anom_flags = []
        if telem.oob_entities > 0:
            anom_flags.append(f"OOB:{telem.oob_entities}")
        if telem.leaked_tower_entities > 0:
            anom_flags.append(f"TW_LEAK:{telem.leaked_tower_entities}")
        if telem.duplicate_hand_cards > 0:
            anom_flags.append(f"DUP_HAND:{telem.duplicate_hand_cards}")
        sub_ann = " | ".join(anom_flags) if anom_flags else "ALL INVARIANTS NOMINAL"
        self._draw_pane_header(
            canvas,
            x=x_center,
            y=gap,
            w=disp_w,
            h=header_h,
            title=f"ANNOTATED VISION (dets={len(detections)}, tracks={len(tracked_entities)})",
            subtitle=sub_ann,
            accent=COLOR_OOB if anom_flags else COLOR_OK,
        )
        canvas[gap + header_h : gap + header_h + disp_h, x_center : x_center + disp_w] = ann_pane_img
        cv2.rectangle(
            canvas,
            (x_center, gap + header_h),
            (x_center + disp_w - 1, gap + header_h + disp_h - 1),
            COLOR_BORDER,
            1,
        )

        # Right Pane: 18x32 Canonical Grid + HUD State + Telemetry Dashboard
        x_right = x_center + disp_w + gap
        self._draw_pane_header(
            canvas,
            x=x_right,
            y=gap,
            w=right_w,
            h=header_h,
            title="18x32 CANONICAL TACTICAL MAP & TELEMETRY",
            subtitle=f"state={match_state.screen_state.name} | phase={match_state.phase.name}",
            accent=COLOR_ALLY,
        )
        right_panel = canvas[gap + header_h : gap + header_h + disp_h, x_right : x_right + right_w]
        right_panel[:] = COLOR_PANEL_BG
        self._draw_right_dashboard(
            panel=right_panel,
            detections=detections,
            tracked_entities=tracked_entities,
            match_state=match_state,
            telemetry=telem,
        )
        cv2.rectangle(
            canvas,
            (x_right, gap + header_h),
            (x_right + right_w - 1, gap + header_h + disp_h - 1),
            COLOR_BORDER,
            1,
        )

        return canvas

    def _draw_pane_header(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        title: str,
        subtitle: str,
        accent: Tuple[int, int, int],
    ) -> None:
        cv2.rectangle(canvas, (x, y), (x + w - 1, y + h - 1), COLOR_HEADER_BG, -1)
        cv2.rectangle(canvas, (x, y), (x + 5, y + h - 1), accent, -1)
        cv2.putText(
            canvas,
            title,
            (x + 14, y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            COLOR_TEXT_MAIN,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            subtitle,
            (x + 14, y + 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            accent if accent != COLOR_TEXT_DIM else COLOR_TEXT_DIM,
            1,
            cv2.LINE_AA,
        )

    def _draw_annotated_frame_overlay(
        self,
        ann_bgr: np.ndarray,
        src_w: int,
        src_h: int,
        scale: float,
        detections: Sequence[DetectedEntity],
        tracked_entities: Sequence[TrackedEntity],
        match_state: MatchState,
    ) -> None:
        r = src_h / max(src_w, 1)
        boxes = SPLIT_BBOX_222 if r >= 2.0 else SPLIT_BBOX_178
        hx, hy, hw, hh = boxes["hand"]
        warp = BoardWarp(frame_w=src_w, frame_h=src_h)

        def to_disp(cx: float, cy: float) -> Tuple[int, int]:
            sx, sy = warp.canonical_to_screen(cx, cy)
            return int(round(sx * scale)), int(round(sy * scale))

        ax0_src, ay0_src = warp.canonical_to_screen(0.0, 0.0)
        ax1_src, ay1_src = warp.canonical_to_screen(*ARENA_CANONICAL_WH)
        hx0_src, hy0_src = int(src_w * hx), int(src_h * hy)
        hx1_src, hy1_src = int(src_w * (hx + hw)), int(src_h * (hy + hh))

        # 1. Draw Arena Crop boundary & FIXED_TOWER_ROIS (showing exact ROI sampling positions)
        _draw_dashed_rect(
            ann_bgr,
            (int(round(ax0_src * scale)), int(round(ay0_src * scale))),
            (int(round(ax1_src * scale)), int(round(ay1_src * scale))),
            (130, 140, 155),
            thickness=1,
            dash_len=10,
        )

        for roi_name, (rx1, ry1, rx2, ry2, r_team, r_slot) in FIXED_TOWER_ROIS.items():
            sx1, sy1 = to_disp(rx1, ry1)
            sx2, sy2 = to_disp(rx2, ry2)
            roi_col = COLOR_ALLY if r_team == Team.ALLY else COLOR_ENEMY
            _draw_dashed_rect(ann_bgr, (sx1, sy1), (sx2, sy2), roi_col, thickness=1, dash_len=4)
            t_match = next((t for t in match_state.towers if t.team == r_team and t.slot == r_slot), None)
            hp_txt = f"ROI:{roi_name} {t_match.hp}/{t_match.max_hp}" if t_match else f"ROI:{roi_name}"
            if t_match and t_match.is_destroyed:
                hp_txt += " [DEST]"
            cv2.putText(
                ann_bgr,
                hp_txt,
                (max(2, sx1), max(12, sy1 - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                roi_col,
                1,
                cv2.LINE_AA,
            )

        # 2. Match TrackedEntity IDs to current-frame DetectedEntity instances
        det_to_track: Dict[int, TrackedEntity] = {}
        used_tracks: set[int] = set()
        fresh_tracks = [t for t in tracked_entities if t.time_since_update == 0]
        for d_idx, det in enumerate(detections):
            best_t: Optional[TrackedEntity] = None
            best_dist = 0.05
            for trk in fresh_tracks:
                if trk.track_id in used_tracks:
                    continue
                dist = float(
                    np.hypot(
                        trk.position.x - det.arena_position.x,
                        trk.position.y - det.arena_position.y,
                    )
                )
                if dist <= best_dist:
                    best_dist = dist
                    best_t = trk
            if best_t is not None:
                det_to_track[d_idx] = best_t
                used_tracks.add(best_t.track_id)

        # Draw multi-frame trajectories in screen space via arena crop linear inverse
        for trk in tracked_entities:
            if len(trk.trajectory) >= 2:
                pts = []
                for tx, ty, _ts in trk.trajectory[-20:]:
                    px_full, py_full = warp.tile_to_screen(tx, ty)
                    pts.append([int(round(px_full * scale)), int(round(py_full * scale))])
                pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                t_col = COLOR_ALLY if trk.team == Team.ALLY else COLOR_ENEMY
                cv2.polylines(ann_bgr, [pts_arr], isClosed=False, color=t_col, thickness=1, lineType=cv2.LINE_AA)

        # 3. Draw every raw detection + matched tracker metadata (staggering overlapping labels)
        occupied_pills: List[Tuple[int, int, int, int]] = []
        sorted_indices = sorted(range(len(detections)), key=lambda idx: detections[idx].cy_pixel)

        for d_idx in sorted_indices:
            det = detections[d_idx]
            trk = det_to_track.get(d_idx)

            bx1, by1, bx2, by2 = det.bbox_pixel
            full_cx, full_cy = (int(round(v)) for v in warp.canonical_to_screen(det.cx_pixel, det.cy_pixel))
            dx1, dy1 = to_disp(bx1, by1)
            dx2, dy2 = to_disp(bx2, by2)

            team = trk.team if trk is not None else det.team
            card_id = trk.card_id if trk is not None else det.card_id
            kind = trk.kind if trk is not None else det.kind
            is_unc = bool(trk.is_uncertain) if trk is not None else bool(det.is_uncertain)
            tile_pt = trk.position if trk is not None else det.arena_position
            is_oob = not tile_pt.is_valid()

            team_color = COLOR_ALLY if team == Team.ALLY else COLOR_ENEMY
            box_color = COLOR_OOB if is_oob else team_color

            if is_unc:
                _draw_dashed_rect(ann_bgr, (dx1, dy1), (dx2, dy2), COLOR_UNCERTAIN, thickness=2, dash_len=6)
                cv2.rectangle(ann_bgr, (dx1 - 1, dy1 - 1), (dx2 + 1, dy2 + 1), box_color, 1, cv2.LINE_AA)
            else:
                cv2.rectangle(ann_bgr, (dx1, dy1), (dx2, dy2), box_color, 2, cv2.LINE_AA)

            # Center crosshair at exact screen pixel center
            dcx, dcy = int(round(full_cx * scale)), int(round(full_cy * scale))
            cv2.circle(ann_bgr, (dcx, dcy), 3, COLOR_OOB if is_oob else COLOR_TEXT_MAIN, -1, cv2.LINE_AA)

            trk_tag = f"#{trk.track_id}" if trk is not None else "#raw"
            unc_tag = " [UNCERTAIN]" if is_unc else ""
            line1 = f"{trk_tag} {det.raw_label}->{card_id.value} ({det.confidence:.2f})"
            line2 = f"{team.name} | {kind.name}{unc_tag}"
            oob_tag = " [OOB!]" if is_oob else ""
            line3 = f"px:({full_cx},{full_cy}) tile:({tile_pt.x:.1f},{tile_pt.y:.1f}){oob_tag}"

            # Avoid vertical pill collision
            pill_y = max(4, dy1 - 44)
            for ox0, oy0, ox1, oy1 in occupied_pills:
                if not (dx1 + 170 < ox0 or dx1 > ox1) and not (pill_y + 42 < oy0 or pill_y > oy1):
                    pill_y = oy1 + 2

            rect = _draw_label_pill(
                ann_bgr,
                lines=(line1, line2, line3),
                anchor_xy=(dx1, pill_y),
                border_color=box_color,
                text_colors=(
                    COLOR_TEXT_MAIN,
                    COLOR_UNCERTAIN if is_unc else team_color,
                    COLOR_OOB if is_oob else COLOR_TEXT_DIM,
                ),
                font_scale=0.34,
            )
            occupied_pills.append(rect)

        # 4. Highlight missed / zombie ghost tracks still emitted as active without a current-frame detection
        for trk in tracked_entities:
            if trk.time_since_update >= 1:
                px_c, py_c = warp.tile_to_screen(trk.position.x, trk.position.y)
                gx = int(round(px_c * scale))
                gy = int(round(py_c * scale))
                _draw_dashed_rect(ann_bgr, (gx - 18, gy - 18), (gx + 18, gy + 18), COLOR_UNCERTAIN, thickness=2, dash_len=4)
                _draw_label_pill(
                    ann_bgr,
                    lines=(
                        f"#{trk.track_id} GHOST(miss={trk.time_since_update}) {trk.card_id.value}",
                        f"{trk.state.name} {trk.team.name} tile:({trk.position.x:.1f},{trk.position.y:.1f})",
                    ),
                    anchor_xy=(gx - 20, gy + 20),
                    border_color=COLOR_UNCERTAIN,
                    text_colors=(COLOR_UNCERTAIN, COLOR_OOB if not trk.position.is_valid() else COLOR_TEXT_DIM),
                    font_scale=0.33,
                )

        # 5. Overlay Hand Card Slots + Elixir Strip on bottom HUD
        hand_w_src = hx1_src - hx0_src
        hand_h_src = hy1_src - hy0_src
        card_counts: Dict[CanonicalCardID, int] = {}
        for c in match_state.hand:
            if c.card_id not in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY):
                card_counts[c.card_id] = card_counts.get(c.card_id, 0) + 1

        all_slots = [match_state.upcoming_card] + list(match_state.hand)
        for idx, box in enumerate(HAND_SLOT_BOXES):
            sx0 = int(round((hx0_src + hand_w_src * box[0]) * scale))
            sy0 = int(round((hy0_src + hand_h_src * box[1]) * scale))
            sx1 = int(round((hx0_src + hand_w_src * (box[0] + box[2])) * scale))
            sy1 = int(round((hy0_src + hand_h_src * (box[1] + box[3])) * scale))
            hc = all_slots[idx] if idx < len(all_slots) else None
            if hc is None:
                continue
            is_dup_card = idx >= 1 and card_counts.get(hc.card_id, 0) > 1
            c_col = COLOR_OOB if is_dup_card else (COLOR_OK if hc.is_available else COLOR_UNCERTAIN)
            cv2.rectangle(ann_bgr, (sx0, sy0), (sx1, sy1), c_col, 2 if idx >= 1 else 1, cv2.LINE_AA)
            rdy = "READY" if hc.is_available else "WAIT"
            dup_str = " DUP!" if is_dup_card else ""
            tag = f"NEXT:{hc.card_id.value}" if idx == 0 else f"S{idx - 1}:{hc.card_id.value}"
            _draw_label_pill(
                ann_bgr,
                lines=(tag, f"{rdy} cost={hc.elixir_cost}{dup_str}"),
                anchor_xy=(sx0, max(4, sy0 - 30)),
                border_color=c_col,
                text_colors=(COLOR_TEXT_MAIN, c_col),
                font_scale=0.33,
            )

        # Elixir bar ROI box
        ex0 = int(round((hx0_src + hand_w_src * 0.275) * scale))
        ey0 = int(round((hy0_src + hand_h_src * 0.810) * scale))
        ex1 = int(round((hx0_src + hand_w_src * 0.965) * scale))
        ey1 = int(round((hy0_src + hand_h_src * 0.930) * scale))
        cv2.rectangle(ann_bgr, (ex0, ey0), (ex1, ey1), (235, 80, 235), 1, cv2.LINE_AA)
        cv2.putText(
            ann_bgr,
            f"ELIXIR={match_state.ally_elixir:.2f}",
            (ex0 + 4, max(14, ey0 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (245, 130, 255),
            1,
            cv2.LINE_AA,
        )

    def _draw_right_dashboard(
        self,
        panel: np.ndarray,
        detections: Sequence[DetectedEntity],
        tracked_entities: Sequence[TrackedEntity],
        match_state: MatchState,
        telemetry: DiagnosticTelemetry,
    ) -> None:
        ph, pw = panel.shape[:2]

        # Section A: 18x32 Canonical Tactical Mini-Map with explicit Out-Of-Bounds gutters (x in [-2, 20], y in [-10, 35])
        map_x0, map_y0 = 18, 14
        map_w, map_h = 330, 620
        cv2.rectangle(panel, (map_x0, map_y0), (map_x0 + map_w, map_y0 + map_h), COLOR_OOB_ZONE, -1)

        min_tx, max_tx = -2.0, 20.0
        min_ty, max_ty = -10.0, 35.0

        def tile_to_minimap(tx: float, ty: float) -> Tuple[int, int]:
            nx = (tx - min_tx) / (max_tx - min_tx)
            ny = 1.0 - ((ty - min_ty) / (max_ty - min_ty))
            px = int(round(map_x0 + np.clip(nx, 0.0, 1.0) * map_w))
            py = int(round(map_y0 + np.clip(ny, 0.0, 1.0) * map_h))
            return px, py

        # Legal [0..18] x [0..32] arena background split by River y=16.0
        ax0, ay_top = tile_to_minimap(0.0, float(ARENA_HEIGHT_TILES))
        ax1, ay_bot = tile_to_minimap(float(ARENA_WIDTH_TILES), 0.0)
        _, ay_riv = tile_to_minimap(0.0, RIVER_Y)

        cv2.rectangle(panel, (ax0, ay_top), (ax1, ay_riv), COLOR_ARENA_ENEMY, -1)
        cv2.rectangle(panel, (ax0, ay_riv), (ax1, ay_bot), COLOR_ARENA_ALLY, -1)

        # 1-tile gridlines inside [0..18]x[0..32]
        for gx in range(0, ARENA_WIDTH_TILES + 1, 2):
            px, _ = tile_to_minimap(float(gx), 0.0)
            cv2.line(panel, (px, ay_top), (px, ay_bot), (55, 76, 62), 1)
        for gy in range(0, ARENA_HEIGHT_TILES + 1, 4):
            _, py = tile_to_minimap(0.0, float(gy))
            cv2.line(panel, (ax0, py), (ax1, py), (55, 76, 62), 1)
            cv2.putText(
                panel,
                f"y={gy}",
                (ax1 + 4, py + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.31,
                COLOR_TEXT_DIM,
                1,
                cv2.LINE_AA,
            )

        # OOB reference lines (y=-4, y=-8)
        for oob_y in (-4, -8):
            _, py_oob = tile_to_minimap(0.0, float(oob_y))
            cv2.line(panel, (ax0, py_oob), (ax1, py_oob), (95, 45, 95), 1)
            cv2.putText(
                panel,
                f"y={oob_y} OOB",
                (ax1 + 4, py_oob + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.30,
                COLOR_OOB,
                1,
                cv2.LINE_AA,
            )

        # River & Left/Right Bridges
        cv2.rectangle(panel, (ax0, ay_riv - 4), (ax1, ay_riv + 4), COLOR_RIVER, -1)
        for bx in (LEFT_BRIDGE_X, RIGHT_BRIDGE_X):
            bx0, _ = tile_to_minimap(bx - 1.0, RIVER_Y)
            bx1, _ = tile_to_minimap(bx + 1.0, RIVER_Y)
            cv2.rectangle(panel, (bx0, ay_riv - 7), (bx1, ay_riv + 7), COLOR_BRIDGE, -1)

        cv2.rectangle(panel, (ax0, ay_top), (ax1, ay_bot), COLOR_TEXT_DIM, 1)
        cv2.putText(
            panel,
            "OUT-OF-BOUNDS ZONE (y < 0)",
            (ax0 + 12, ay_bot + 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            COLOR_OOB,
            1,
            cv2.LINE_AA,
        )

        # Canonical reference tower outlines (true positions)
        for t_lbl, tx, ty, t_team in CANONICAL_TOWER_CENTERS:
            tcx, tcy = tile_to_minimap(tx, ty)
            t_col = (130, 115, 55) if t_team == Team.ALLY else (65, 65, 135)
            _draw_dashed_rect(panel, (tcx - 12, tcy - 12), (tcx + 12, tcy + 12), t_col, thickness=1, dash_len=3)
            cv2.putText(panel, t_lbl, (tcx - 16, tcy - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.28, t_col, 1, cv2.LINE_AA)

        # Plot tracked trajectories on tactical grid
        for trk in tracked_entities:
            if len(trk.trajectory) >= 2:
                pts = [list(tile_to_minimap(tx, ty)) for tx, ty, _ in trk.trajectory[-25:]]
                pts_arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
                col = COLOR_ALLY if trk.team == Team.ALLY else COLOR_ENEMY
                cv2.polylines(panel, [pts_arr], False, col, 1, cv2.LINE_AA)

        # Plot every MatchState.entities entry on the tactical grid
        for ent in match_state.entities:
            mx, my = tile_to_minimap(ent.position.x, ent.position.y)
            is_oob = not ent.position.is_valid()
            e_col = COLOR_ALLY if ent.team == Team.ALLY else COLOR_ENEMY
            ring_col = COLOR_OOB if is_oob else (COLOR_UNCERTAIN if ent.is_uncertain else COLOR_TEXT_MAIN)

            if ent.kind == EntityKind.TOWER:
                # Diamond marker for leaked tower/bar entities
                pts = np.array([[mx, my - 7], [mx + 7, my], [mx, my + 7], [mx - 7, my]], dtype=np.int32)
                cv2.fillPoly(panel, [pts], e_col)
                cv2.polylines(panel, [pts], True, ring_col, 1, cv2.LINE_AA)
            else:
                cv2.circle(panel, (mx, my), 6, e_col, -1, cv2.LINE_AA)
                cv2.circle(panel, (mx, my), 7, ring_col, 1, cv2.LINE_AA)

            short_lbl = f"#{ent.entity_id}:{ent.card_id.value[:6]}({ent.position.y:.1f})"
            cv2.putText(
                panel,
                short_lbl,
                (min(map_x0 + map_w - 75, mx + 8), max(map_y0 + 12, my + 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.30,
                COLOR_OOB if is_oob else e_col,
                1,
                cv2.LINE_AA,
            )

        cv2.rectangle(panel, (map_x0, map_y0), (map_x0 + map_w, map_y0 + map_h), COLOR_BORDER, 1)

        # Legend & Tower HP Table next to Mini-Map (top-right column inside right panel)
        col2_x = map_x0 + map_w + 48
        cy = map_y0 + 16
        cv2.putText(panel, "MAP LEGEND", (col2_x, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_TEXT_MAIN, 1, cv2.LINE_AA)
        legend_items = (
            ("ALLY Unit (Circle)", COLOR_ALLY),
            ("ENEMY Unit (Circle)", COLOR_ENEMY),
            ("Leaked TOWER (Diamond)", COLOR_WARN),
            ("UNCERTAIN Flag", COLOR_UNCERTAIN),
            ("OOB Tile (<0 or >32)", COLOR_OOB),
        )
        for text, lcol in legend_items:
            cy += 20
            cv2.circle(panel, (col2_x + 6, cy - 4), 4, lcol, -1, cv2.LINE_AA)
            cv2.putText(panel, text, (col2_x + 16, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.34, lcol, 1, cv2.LINE_AA)

        # HUD State & Match Clock
        cy += 30
        cv2.putText(panel, "HUD & MATCH STATE", (col2_x, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.44, COLOR_TEXT_MAIN, 1, cv2.LINE_AA)
        hud_rows = (
            (f"Screen: {match_state.screen_state.name}", COLOR_OK if match_state.screen_state == ScreenState.IN_MATCH else COLOR_WARN),
            (f"Phase : {match_state.phase.name}", COLOR_TEXT_MAIN),
            (f"Clock : rem={match_state.time_remaining_s:.1f}s | elap={match_state.match_time_s:.1f}s", COLOR_TEXT_DIM),
            (f"Ally Elixir : {match_state.ally_elixir:.2f} / 10.0", (245, 130, 255)),
            (
                f"Opp Belief  : {match_state.belief.opponent_elixir_mode:.2f} "
                f"[{match_state.belief.opponent_elixir_min:.1f}..{match_state.belief.opponent_elixir_max:.1f}]",
                COLOR_WARN if match_state.belief.opponent_elixir_mode < 0.5 else COLOR_TEXT_DIM,
            ),
        )
        for text, rcol in hud_rows:
            cy += 21
            cv2.putText(panel, text, (col2_x, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.34, rcol, 1, cv2.LINE_AA)

        # 6 Tower HPs
        cy += 28
        cv2.putText(panel, "6 CROWN TOWERS (HUD)", (col2_x, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, COLOR_TEXT_MAIN, 1, cv2.LINE_AA)
        for t in match_state.towers:
            cy += 19
            prefix = "ALLY " if t.team == Team.ALLY else "ENEMY"
            slot_short = {
                TowerSlot.KING: "KING",
                TowerSlot.LEFT_PRINCESS: "L_PR",
                TowerSlot.RIGHT_PRINCESS: "R_PR",
            }.get(t.slot, t.slot.name)
            st = "DEST" if t.is_destroyed else ("ACTV" if t.is_active else "IDLE")
            t_col = COLOR_OOB if t.is_destroyed else (COLOR_ALLY if t.team == Team.ALLY else COLOR_ENEMY)
            cv2.putText(
                panel,
                f"{prefix} {slot_short}: {t.hp:4d}/{t.max_hp:4d} [{st}]",
                (col2_x, cy),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                t_col,
                1,
                cv2.LINE_AA,
            )

        # Hand Cards + Next Queue Table (spanning full width below Mini-Map)
        sec_y = map_y0 + map_h + 24
        cv2.line(panel, (16, sec_y - 12), (pw - 16, sec_y - 12), COLOR_BORDER, 1)
        dup_txt = f"  [WARNING: {telemetry.duplicate_hand_cards} DUPLICATE(S) IN HAND!]" if telemetry.duplicate_hand_cards > 0 else ""
        cv2.putText(
            panel,
            f"PLAYER HAND (4 SLOTS) & NEXT QUEUE{dup_txt}",
            (18, sec_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            COLOR_OOB if telemetry.duplicate_hand_cards > 0 else COLOR_TEXT_MAIN,
            1,
            cv2.LINE_AA,
        )

        seen_cards: Dict[CanonicalCardID, int] = {}
        for hc in match_state.hand:
            if hc.card_id not in (CanonicalCardID.UNKNOWN, CanonicalCardID.EMPTY):
                seen_cards[hc.card_id] = seen_cards.get(hc.card_id, 0) + 1

        slot_w = (pw - 36) // 5
        cards_row = list(match_state.hand) + ([match_state.upcoming_card] if match_state.upcoming_card else [])
        for idx, hc in enumerate(cards_row[:5]):
            if hc is None:
                continue
            bx = 18 + idx * slot_w
            by = sec_y + 14
            is_next = idx == 4
            is_dup = (not is_next) and seen_cards.get(hc.card_id, 0) > 1
            b_col = COLOR_OOB if is_dup else (COLOR_TEXT_DIM if is_next else (COLOR_OK if hc.is_available else COLOR_UNCERTAIN))
            cv2.rectangle(panel, (bx, by), (bx + slot_w - 6, by + 64), (34, 38, 46), -1)
            cv2.rectangle(panel, (bx, by), (bx + slot_w - 6, by + 64), b_col, 1)
            hdr = "NEXT" if is_next else f"SLOT {idx}"
            st = "QUEUE" if is_next else ("READY" if hc.is_available else "WAIT")
            cv2.putText(panel, f"{hdr} [{st}]", (bx + 6, by + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.34, b_col, 1, cv2.LINE_AA)
            cv2.putText(panel, hc.card_id.value[:13], (bx + 6, by + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.37, COLOR_TEXT_MAIN, 1, cv2.LINE_AA)
            cv2.putText(panel, f"cost={hc.elixir_cost}", (bx + 6, by + 57), cv2.FONT_HERSHEY_SIMPLEX, 0.33, COLOR_TEXT_DIM, 1, cv2.LINE_AA)

        # Telemetry Dashboard Panel (bottom section)
        tel_y = sec_y + 104
        cv2.line(panel, (16, tel_y - 14), (pw - 16, tel_y - 14), COLOR_BORDER, 1)
        cv2.putText(
            panel,
            "LIVE TELEMETRY & ANOMALY DASHBOARD",
            (18, tel_y + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            COLOR_ALLY,
            1,
            cv2.LINE_AA,
        )

        metrics_grid = (
            ("Capture FPS", f"{telemetry.capture_fps:.2f} fps", COLOR_TEXT_MAIN),
            ("Inference FPS", f"{telemetry.inference_fps:.2f} fps", COLOR_OK if telemetry.inference_fps >= 15.0 else COLOR_WARN),
            ("Mean Latency", f"{telemetry.mean_latency_ms:.2f} ms (last {telemetry.last_latency_ms:.1f} ms)", COLOR_TEXT_MAIN),
            ("P95 Latency", f"{telemetry.p95_latency_ms:.2f} ms", COLOR_OK if telemetry.p95_latency_ms <= 60.0 else COLOR_WARN),
            ("Dropped Frames", f"{telemetry.dropped_frames}", COLOR_WARN if telemetry.dropped_frames > 0 else COLOR_TEXT_MAIN),
            (
                "Duplicate Frames",
                f"{telemetry.duplicate_frames} (curr={'YES' if telemetry.is_duplicate_frame else 'NO'})",
                COLOR_WARN if telemetry.duplicate_frames > 0 else COLOR_TEXT_MAIN,
            ),
            (
                "Delayed/Stale",
                f"{telemetry.delayed_frames} (curr={'YES' if telemetry.is_delayed_frame else 'NO'})",
                COLOR_WARN if telemetry.delayed_frames > 0 else COLOR_TEXT_MAIN,
            ),
            (
                "Entity Count",
                f"total={telemetry.total_entities} | troop={telemetry.troop_entities} | bldg={telemetry.building_entities} | spell={telemetry.spell_entities}",
                COLOR_TEXT_MAIN,
            ),
            (
                "Entity Anomalies",
                f"leaked_towers={telemetry.leaked_tower_entities} | OOB={telemetry.oob_entities} | uncertain={telemetry.uncertain_entities}",
                COLOR_OOB if (telemetry.leaked_tower_entities > 0 or telemetry.oob_entities > 0) else COLOR_OK,
            ),
            ("Emulator State", telemetry.emulator_state, COLOR_OK if "RUNNING" in telemetry.emulator_state else COLOR_WARN),
            ("Connection State", f"{telemetry.connection_state} ({telemetry.source_name})", COLOR_TEXT_DIM),
            ("ONNX Provider", self.pipeline.detector.active_provider, COLOR_ALLY),
        )

        col_w = (pw - 36) // 2
        for m_idx, (k_label, v_str, v_col) in enumerate(metrics_grid):
            row = m_idx // 2
            col = m_idx % 2
            mx = 18 + col * col_w
            my = tel_y + 22 + row * 48
            if my + 40 > ph - 6:
                break
            cv2.rectangle(panel, (mx, my), (mx + col_w - 8, my + 42), (32, 36, 44), -1)
            cv2.rectangle(panel, (mx, my), (mx + col_w - 8, my + 42), (54, 60, 74), 1)
            cv2.putText(panel, k_label, (mx + 8, my + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.33, COLOR_TEXT_DIM, 1, cv2.LINE_AA)
            cv2.putText(panel, v_str, (mx + 8, my + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.36, v_col, 1, cv2.LINE_AA)

    def run_recorded_directory(
        self,
        recorded_dir: Path | str,
        *,
        max_frames: Optional[int] = None,
        frame_indices: Optional[Sequence[int]] = None,
        out_dir: Optional[Path | str] = None,
        use_filename_timestamps: bool = True,
    ) -> Dict[str, Any]:
        """Runs passive diagnostic inspection across recorded frames on disk.

        Writes side-by-side PNGs and diagnostic_summary.json ONLY when out_dir is explicitly provided.
        """
        rec_path = Path(recorded_dir)
        if rec_path.is_file():
            files = [rec_path]
        else:
            files = sorted(list(rec_path.glob("*.jpg")) + list(rec_path.glob("*.png")))

        if frame_indices is not None:
            files = [files[i] for i in frame_indices if 0 <= i < len(files)]
        if max_frames is not None and max_frames > 0:
            files = files[:max_frames]

        self.pipeline.reset()
        self.reset_telemetry()

        out_path = Path(out_dir) if out_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        records: List[FrameInspectionRecord] = []
        saved_pngs: List[str] = []

        for idx, fpath in enumerate(files):
            img = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
            if img is None:
                continue
            h, w = img.shape[:2]

            ts_s = float(idx) * (1.0 / 30.0)
            if use_filename_timestamps:
                try:
                    ts_s = float(fpath.stem)
                except ValueError:
                    ts_s = time.time()

            raw_frame = RawFrame(
                data=img,
                metadata=FrameMetadata(
                    frame_id=idx + 1,
                    capture_timestamp_s=ts_s,
                    monotonic_ns=time.monotonic_ns(),
                    width=w,
                    height=h,
                    fps_estimate=0.94 if use_filename_timestamps else 30.0,
                    source_name=f"recorded:{rec_path.name}",
                ),
            )

            rec = self.inspect_frame(
                raw_frame,
                frame_name=fpath.name,
                render=(out_path is not None),
                emulator_state="OFFLINE_RECORDED_CORPUS",
                connection_state="DISK_READ_ONLY",
            )
            records.append(rec)

            if out_path is not None and rec.rendered_bgr is not None:
                png_name = f"{rec_path.stem}_{idx:04d}_{fpath.stem}.diag.png"
                png_file = out_path / png_name
                cv2.imwrite(str(png_file), rec.rendered_bgr)
                saved_pngs.append(str(png_file))

        summary = self._compile_summary(
            mode="recorded_directory",
            target=str(rec_path),
            records=records,
            saved_pngs=saved_pngs,
            emulator_state="OFFLINE_RECORDED_CORPUS",
            connection_state="DISK_READ_ONLY",
        )

        if out_path is not None:
            with open(out_path / "diagnostic_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

        return summary

    def run_live_source(
        self,
        source: Optional[FrameSource] = None,
        *,
        device_id: str = "127.0.0.1:16384",
        max_frames: int = 30,
        out_dir: Optional[Path | str] = None,
        poll_timeout_s: float = 0.25,
        max_empty_polls: int = 12,
    ) -> Dict[str, Any]:
        """Passively inspects frames from a live FrameSource without sending any touch/input commands."""
        emu_state, conn_state = probe_mumu_emulator_state()
        owns_source = source is None
        active_source: FrameSource = source or ScrcpyStreamBridge(device_id=device_id)

        self.pipeline.reset()
        self.reset_telemetry()

        out_path = Path(out_dir) if out_dir is not None else None
        if out_path is not None:
            out_path.mkdir(parents=True, exist_ok=True)

        records: List[FrameInspectionRecord] = []
        saved_pngs: List[str] = []
        empty_polls = 0

        active_source.start()
        try:
            while len(records) < max_frames and empty_polls < max_empty_polls:
                frame = active_source.get_latest_frame(timeout_s=poll_timeout_s)
                if frame is None:
                    empty_polls += 1
                    continue
                empty_polls = 0
                rec = self.inspect_frame(
                    frame,
                    frame_name=f"live_{frame.metadata.frame_id:05d}",
                    render=(out_path is not None),
                    source=active_source,
                    emulator_state=emu_state,
                    connection_state=conn_state if conn_state != "DISCONNECTED" else "STREAMING",
                )
                records.append(rec)
                if out_path is not None and rec.rendered_bgr is not None:
                    png_file = out_path / f"live_{len(records):04d}_fid{frame.metadata.frame_id}.diag.png"
                    cv2.imwrite(str(png_file), rec.rendered_bgr)
                    saved_pngs.append(str(png_file))
        finally:
            if owns_source:
                active_source.stop()

        final_conn = (
            str(getattr(active_source, "connection_state", conn_state))
            if records
            else f"NO_FRAMES_RECEIVED ({conn_state})"
        )
        summary = self._compile_summary(
            mode="live_source",
            target=device_id,
            records=records,
            saved_pngs=saved_pngs,
            emulator_state=emu_state,
            connection_state=final_conn,
            empty_polls=empty_polls,
        )

        if out_path is not None:
            with open(out_path / "diagnostic_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

        return summary

    def _compile_summary(
        self,
        *,
        mode: str,
        target: str,
        records: Sequence[FrameInspectionRecord],
        saved_pngs: Sequence[str],
        emulator_state: str,
        connection_state: str,
        empty_polls: int = 0,
    ) -> Dict[str, Any]:
        mean_ms, p95_ms = self.compute_latency_stats(self._latencies_ms)
        last_telem = asdict(records[-1].telemetry) if records else None

        return {
            "mode": mode,
            "target": target,
            "frames_inspected": len(records),
            "empty_polls": empty_polls,
            "emulator_state": emulator_state,
            "connection_state": connection_state,
            "onnx_provider": self.pipeline.detector.active_provider,
            "latency_mean_ms": round(mean_ms, 3),
            "latency_p95_ms": round(p95_ms, 3),
            "anomaly_totals": {
                "frames_with_leaked_towers": sum(1 for r in records if r.leaked_towers_count > 0),
                "total_leaked_tower_entities": sum(r.leaked_towers_count for r in records),
                "total_ally_towers_inverted_to_enemy": sum(r.ally_towers_inverted_to_enemy for r in records),
                "frames_with_oob_entities": sum(1 for r in records if r.oob_entities_count > 0),
                "total_oob_entities": sum(r.oob_entities_count for r in records),
                "frames_with_duplicate_hand_cards": sum(1 for r in records if r.duplicate_hand_cards_count > 0),
                "duplicate_frames_flagged": self._duplicate_frames,
                "delayed_frames_flagged": self._delayed_frames,
            },
            "last_telemetry": last_telem,
            "saved_renders": list(saved_pngs),
            "frames": [
                {
                    "frame_name": r.frame_name,
                    "frame_id": r.frame_id,
                    "resolution": [r.width, r.height],
                    "match_time_s": r.match_time_s,
                    "time_remaining_s": r.time_remaining_s,
                    "phase": r.phase,
                    "screen_state": r.screen_state,
                    "ally_elixir": r.ally_elixir,
                    "opponent_elixir_mode": r.opponent_elixir_mode,
                    "detections_count": r.detections_count,
                    "entities_count": r.entities_count,
                    "leaked_towers_count": r.leaked_towers_count,
                    "ally_towers_inverted_to_enemy": r.ally_towers_inverted_to_enemy,
                    "oob_entities_count": r.oob_entities_count,
                    "uncertain_entities_count": r.uncertain_entities_count,
                    "duplicate_hand_cards_count": r.duplicate_hand_cards_count,
                    "hand_cards": list(r.hand_cards),
                    "upcoming_card": r.upcoming_card,
                    "towers": list(r.towers),
                    "detections": list(r.detections),
                    "entities": list(r.entities),
                }
                for r in records
            ],
        }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m aegiscr.vision.inspector",
        description="Passive side-by-side visual diagnostic inspector for AegisCR Phase 3.",
    )
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument(
        "--recorded-dir",
        type=str,
        help="Path to a recorded match frame directory or single image file.",
    )
    src_group.add_argument(
        "--live",
        action="store_true",
        help="Passively inspect frames from ScrcpyStreamBridge (zero touch/game commands).",
    )
    parser.add_argument(
        "--device-id",
        type=str,
        default="127.0.0.1:16384",
        help="ADB serial for --live passive capture (default: 127.0.0.1:16384).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=20,
        help="Maximum number of frames to inspect (default: 20).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional directory to save side-by-side PNG renders and diagnostic_summary.json.",
    )
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Force CPUExecutionProvider instead of DirectML.",
    )
    parser.add_argument(
        "--own-deck",
        type=str,
        default="",
        help="Comma-separated CanonicalCardID names of our 8 cards (locks the hand reader and non-deck sides).",
    )
    parser.add_argument("--tower-level", type=int, default=11, help="Tower level for max HP (11 or 13).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    deck = [CanonicalCardID[n.strip().upper()] for n in args.own_deck.split(",") if n.strip()] or None
    pipeline = VisionPipeline(
        prefer_directml=not args.cpu_only, own_deck=deck, hud=FastHUD(deck=deck, tower_level=args.tower_level)
    )
    inspector = VisionDiagnosticInspector(pipeline=pipeline)
    if args.recorded_dir:
        summary = inspector.run_recorded_directory(
            args.recorded_dir,
            max_frames=args.max_frames,
            out_dir=args.out_dir,
        )
    else:
        summary = inspector.run_live_source(
            device_id=args.device_id,
            max_frames=args.max_frames,
            out_dir=args.out_dir,
        )

    compact = {
        k: v
        for k, v in summary.items()
        if k not in ("frames", "saved_renders")
    }
    compact["saved_renders_count"] = len(summary.get("saved_renders", []))
    print(json.dumps(compact, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
