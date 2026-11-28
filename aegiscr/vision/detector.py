"""YOLO11s-CR arena unit and structure detector using ONNX Runtime with DirectML acceleration."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.geometry import TilePoint, canonical_to_tile
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, Team
from aegiscr.vision.yolo_labels import (
    NON_UNIT_LABELS,
    PROJECTILE_LABELS,
    SPAWNED_LABEL_TO_PARENT,
    TOWER_LABELS,
    YOLO_LABEL_TO_CANONICAL,
)

logger = logging.getLogger("aegiscr.vision.detector")

UNIT_HP_BAR_LABEL = "bar"
UNRELATED_CLASS_NMS_IOU = 0.75


@dataclass(slots=True, frozen=True)
class DetectedEntity:
    """Discrete entity bounding box and classification extracted from a visual frame."""
    bbox_pixel: Tuple[float, float, float, float]  # x1, y1, x2, y2 in arena crop pixels
    arena_position: TilePoint                     # Continuous 18x32 arena coordinates
    card_id: CanonicalCardID                      # Canonical card identifier
    raw_label: str                                # Raw YOLO class name
    team: Team                                    # Team.ALLY or Team.ENEMY
    kind: EntityKind                              # TROOP, BUILDING, TOWER, etc.
    confidence: float                             # Detector confidence [0.0 .. 1.0]
    is_uncertain: bool = False                    # True if low confidence or unknown card
    hp_fraction: Optional[float] = None  # None = no HP bar associated (not measured)                      # Estimated HP fraction [0.0 .. 1.0]

    @property
    def cx_pixel(self) -> float:
        return 0.5 * (self.bbox_pixel[0] + self.bbox_pixel[2])

    @property
    def cy_pixel(self) -> float:
        return 0.5 * (self.bbox_pixel[1] + self.bbox_pixel[3])


def _xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    """Convert (cx, cy, w, h) boxes to (x1, y1, x2, y2)."""
    out = np.empty_like(xywh)
    half_w = xywh[:, 2] * 0.5
    half_h = xywh[:, 3] * 0.5
    out[:, 0] = xywh[:, 0] - half_w
    out[:, 1] = xywh[:, 1] - half_h
    out[:, 2] = xywh[:, 0] + half_w
    out[:, 3] = xywh[:, 1] + half_h
    return out


def _nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> np.ndarray:
    """Fast vectorized non-maximum suppression."""
    if len(boxes) == 0:
        return np.empty(0, dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        order = rest[iou <= iou_thres]
    return np.array(keep, dtype=np.int64)


class YOLO11sDetector:
    """YOLO11s-CR arena entity detector with DirectML acceleration and CPU fallback."""

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        names_path: Optional[Path | str] = None,
        side_model_path: Optional[Path | str] = None,
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.55,
        prefer_directml: bool = True,
        own_deck: Optional[Sequence[CanonicalCardID]] = None,
        allow_geometric_side_fallback: bool = False,
    ) -> None:
        # With our 8 cards known, any other card on the board can only be the opponent's (DEF-P3-MED-02 tier 1),
        # unless we carry Mirror. Cards we also hold still go through side_cls_32 (mirror matches).
        self.own_deck = frozenset(own_deck or ())
        self.conf = conf_threshold
        self.iou = iou_threshold

        base_dir = Path(__file__).resolve().parents[2] / "Referencias" / "RoyaleBot" / "runs" / "yolo11_v3"
        self.model_path = Path(model_path) if model_path else (base_dir / "yolo11s_cr.onnx")
        self.names_path = Path(names_path) if names_path else (base_dir / "yolo11s_cr.names.json")
        self.side_model_path = Path(side_model_path) if side_model_path else (base_dir / "side_cls_32.onnx")

        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO11s ONNX model not found at {self.model_path}")
        if not self.names_path.exists():
            raise FileNotFoundError(f"Class names file not found at {self.names_path}")

        with open(self.names_path, "r", encoding="utf-8") as f:
            self.names: Dict[int, str] = {int(k): str(v) for k, v in json.load(f).items()}
        bases: Dict[str, int] = {}
        self._variant_group = np.zeros(max(self.names) + 1, dtype=np.int64)
        for cid, name in self.names.items():
            base = name.removesuffix("-evolution").removesuffix("-hero")
            self._variant_group[cid] = bases.setdefault(base, len(bases))

        # Initialize ONNX session with DirectML if requested and available
        available_providers = ort.get_available_providers()
        if prefer_directml and "DmlExecutionProvider" in available_providers:
            dso = ort.SessionOptions()
            dso.enable_mem_pattern = False
            dso.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
            self.sess = ort.InferenceSession(str(self.model_path), sess_options=dso, providers=providers)
            logger.info("YOLO11sDetector loaded with DirectML provider on GPU")
        else:
            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            self.sess = ort.InferenceSession(str(self.model_path), sess_options=so, providers=["CPUExecutionProvider"])
            logger.info("YOLO11sDetector loaded with CPUExecutionProvider")

        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name
        in_shape = self.sess.get_inputs()[0].shape
        self.imgsz = int(in_shape[2]) if len(in_shape) >= 4 and isinstance(in_shape[2], int) else 640

        # Load side classifier (ally vs enemy)
        if self.side_model_path.exists():
            so_side = ort.SessionOptions()
            so_side.intra_op_num_threads = 2
            self.side_sess: Optional[ort.InferenceSession] = ort.InferenceSession(
                str(self.side_model_path), sess_options=so_side, providers=["CPUExecutionProvider"]
            )
            self.side_in = self.side_sess.get_inputs()[0].name
        elif allow_geometric_side_fallback:
            logger.warning("side_cls_32.onnx missing at %s: teams fall back to board half", self.side_model_path)
            self.side_sess = None
            self.side_in = ""
        else:
            raise FileNotFoundError(f"Side classifier not found at {self.side_model_path} (pass allow_geometric_side_fallback=True to accept board-half teams)")

    @property
    def active_provider(self) -> str:
        return self.sess.get_providers()[0]

    @staticmethod
    def _letterbox(img: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, int, int]:
        h, w = img.shape[:2]
        scale = min(float(imgsz) / max(w, 1), float(imgsz) / max(h, 1))
        nw, nh = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
        px, py = (imgsz - nw) // 2, (imgsz - nh) // 2
        canvas[py : py + nh, px : px + nw] = resized
        blob = np.ascontiguousarray(canvas[..., ::-1].transpose(2, 0, 1), dtype=np.float32) * (1.0 / 255.0)
        return blob[None], scale, px, py

    def _decode_predictions(
        self,
        raw_output: np.ndarray,
        scale: float,
        px: int,
        py: int,
        target_w: int,
        target_h: int,
    ) -> List[Tuple[float, float, float, float, float, str, int]]:
        """Decodes raw YOLO11 tensor into bounding boxes in arena image coordinates."""
        pred = raw_output[0].T  # (8400, 4 + 267)
        cls_scores = pred[:, 4:]
        best_cls = np.argmax(cls_scores, axis=1)
        best_conf = cls_scores[np.arange(len(pred)), best_cls]
        mask = best_conf >= self.conf
        if not np.any(mask):
            return []

        xyxy = _xywh_to_xyxy(pred[mask, :4])
        xyxy[:, [0, 2]] = np.clip((xyxy[:, [0, 2]] - px) / scale, 0.0, target_w - 1.0)
        xyxy[:, [1, 3]] = np.clip((xyxy[:, [1, 3]] - py) / scale, 0.0, target_h - 1.0)
        confs = best_conf[mask]
        clss = best_cls[mask]

        # 1) per class; 2) between variants of one card (base / -evolution / -hero) at self.iou; 3) between
        # unrelated classes only on near-total overlap, so stacked distinct units (DEF-P3-MED-01) survive.
        keep = _nms_numpy(xyxy + clss.astype(np.float32)[:, None] * 4096.0, confs, iou_thres=0.60)
        xyxy, confs, clss = xyxy[keep], confs[keep], clss[keep]
        groups = self._variant_group[clss].astype(np.float32)
        keep = _nms_numpy(xyxy + groups[:, None] * 4096.0, confs, iou_thres=self.iou)
        xyxy, confs, clss = xyxy[keep], confs[keep], clss[keep]
        keep2 = _nms_numpy(xyxy, confs, iou_thres=UNRELATED_CLASS_NMS_IOU)

        results = []
        for k in keep2:
            x1, y1, x2, y2 = float(xyxy[k, 0]), float(xyxy[k, 1]), float(xyxy[k, 2]), float(xyxy[k, 3])
            # Drop tiny degenerates
            if x2 <= x1 + 3.0 or y2 <= y1 + 3.0:
                continue
            # Filter top HUD corners (timer / badges)
            if (x1 > 0.68 * target_w and y2 < 0.13 * target_h) or (x2 < 0.48 * target_w and y2 < 0.09 * target_h):
                continue
            cid = int(clss[k])
            label = self.names.get(cid, "unknown")
            results.append((x1, y1, x2, y2, float(confs[k]), label, cid))
        return results

    def _classify_sides_batch(
        self, arena_bgr: np.ndarray, boxes: List[Tuple[float, float, float, float]]
    ) -> List[Team]:
        """Classifies unit crops into Team.ALLY (0) or Team.ENEMY (1) via side_cls_32.onnx."""
        if not boxes:
            return []
        if self.side_sess is None:
            # Fallback to field position: lower half is ally side
            h = arena_bgr.shape[0]
            return [Team.ALLY if (0.5 * (y1 + y2) >= 0.5 * h) else Team.ENEMY for _, y1, _, y2 in boxes]

        h, w = arena_bgr.shape[:2]
        arena_rgb = arena_bgr[..., ::-1]
        batch = np.empty((len(boxes), 3, 32, 32), dtype=np.float32)

        for i, (x1, y1, x2, y2) in enumerate(boxes):
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            bw, bh = (x2 - x1) * 1.25, (y2 - y1) * 1.25
            cx1, cy1 = max(0, int(cx - bw * 0.5)), max(0, int(cy - bh * 0.5))
            cx2, cy2 = min(w, int(cx + bw * 0.5)), min(h, int(cy + bh * 0.5))
            crop = arena_rgb[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                batch[i] = 0.0
                continue
            resized = cv2.resize(crop, (32, 32), interpolation=cv2.INTER_LINEAR)
            batch[i] = resized.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)

        logits = self.side_sess.run(None, {self.side_in: batch})[0]
        preds = np.argmax(logits, axis=1)
        return [Team.ALLY if v == 0 else Team.ENEMY for v in preds]

    @staticmethod
    def _resolve_label(label: str) -> Tuple[CanonicalCardID, EntityKind]:
        """Card and kind for a unit/projectile label (towers and non-unit labels are filtered before this)."""
        if label in PROJECTILE_LABELS:
            return CanonicalCardID.UNKNOWN, EntityKind.PROJECTILE
        card = YOLO_LABEL_TO_CANONICAL.get(label) or SPAWNED_LABEL_TO_PARENT.get(label, CanonicalCardID.UNKNOWN)
        info = CARD_CATALOG.get(card)
        return card, (info.kind if info else EntityKind.TROOP)

    def detect_boxes(self, arena_bgr: np.ndarray) -> List[Tuple[float, float, float, float, float, str, int]]:
        """Raw post-NMS boxes (x1, y1, x2, y2, conf, label, class_id) on the canonical arena, towers included."""
        h, w = arena_bgr.shape[:2]
        blob, scale, px, py = self._letterbox(arena_bgr, self.imgsz)
        raw_output = self.sess.run([self.out_name], {self.in_name: blob})[0]
        return self._decode_predictions(raw_output, scale, px, py, target_w=w, target_h=h)

    def detect(self, arena_bgr: np.ndarray) -> List[DetectedEntity]:
        """Runs detection on the canonical ARENA_CANONICAL_WH arena image (see BoardWarp.canonical_matrix)."""
        parsed = self.detect_boxes(arena_bgr)

        if not parsed:
            return []

        # Filter non-unit HUD elements (e.g. HP bar rectangles without troop)
        candidates = []
        for x1, y1, x2, y2, conf, label, cid in parsed:
            # Crown towers and their HP bars are HUD state (TowerHPReader -> MatchState.towers), never entities.
            if label in NON_UNIT_LABELS or label in TOWER_LABELS:
                continue
            candidates.append((x1, y1, x2, y2, conf, label, cid))

        if not candidates:
            return []

        # Side classification
        bars = [b for b in parsed if b[5] == UNIT_HP_BAR_LABEL]
        resolved = [self._resolve_label(label) for _, _, _, _, _, label, _ in candidates]
        deck_locked = bool(self.own_deck) and CanonicalCardID.MIRROR not in self.own_deck
        forced_enemy = [
            deck_locked and card != CanonicalCardID.UNKNOWN and card not in self.own_deck for card, _ in resolved
        ]
        to_classify = [i for i, forced in enumerate(forced_enemy) if not forced]
        classified = self._classify_sides_batch(arena_bgr, [candidates[i][:4] for i in to_classify])
        sides: List[Team] = [Team.ENEMY] * len(candidates)
        for i, side in zip(to_classify, classified):
            sides[i] = side

        detected_entities: List[DetectedEntity] = []
        for (x1, y1, x2, y2, conf, label, _), side, (canonical_id, kind) in zip(candidates, sides, resolved):
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)

            # Map pixel coordinates to arena tile coordinates
            tile_point = canonical_to_tile(cx, cy)

            is_uncertain = (canonical_id == CanonicalCardID.UNKNOWN) or (conf < 0.40) or not tile_point.is_valid()

            detected_entities.append(
                DetectedEntity(
                    bbox_pixel=(x1, y1, x2, y2),
                    arena_position=tile_point,
                    card_id=canonical_id,
                    raw_label=label,
                    team=side,
                    kind=kind,
                    confidence=conf,
                    is_uncertain=is_uncertain,
                    hp_fraction=1.0,
                )
            )

        self._attach_hp_bars(arena_bgr, detected_entities, bars)
        return detected_entities

    @staticmethod
    def _attach_hp_bars(
        arena_bgr: np.ndarray, entities: List[DetectedEntity], bars: Sequence[Tuple[float, float, float, float, float, str, int]]
    ) -> None:
        """Gives each unit the fill of the HP bar drawn just above it (closest first, one bar per unit)."""
        from aegiscr.vision.hud import TowerHPReader

        pairs = []
        for bi, (bx1, by1, bx2, by2, *_rest) in enumerate(bars):
            bcx = 0.5 * (bx1 + bx2)
            for ei, ent in enumerate(entities):
                if ent.kind not in (EntityKind.TROOP, EntityKind.BUILDING):
                    continue
                x1, y1, x2, y2 = ent.bbox_pixel
                w, h = x2 - x1, y2 - y1
                if abs(bcx - 0.5 * (x1 + x2)) <= 0.6 * w and y1 - 0.6 * h <= by2 <= y1 + 0.4 * h:
                    pairs.append((abs(bcx - 0.5 * (x1 + x2)) + abs(by2 - y1), bi, ei))
        used_b, used_e = set(), set()
        for _, bi, ei in sorted(pairs):
            if bi in used_b or ei in used_e:
                continue
            used_b.add(bi)
            used_e.add(ei)
            bx1, by1, bx2, by2 = (int(round(v)) for v in bars[bi][:4])
            frac = TowerHPReader._calculate_fill_fraction(arena_bgr, (bx1, by1 + 8, bx2, by2), entities[ei].team)
            entities[ei] = replace(entities[ei], hp_fraction=frac)
