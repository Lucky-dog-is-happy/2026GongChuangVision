"""YOLO ONNX block detector using OpenCV DNN (requires OpenCV >= 5.0)."""

import os
from typing import Iterable

import cv2
import numpy as np

from .config import (
    COLOR_MAP,
    YOLO_CONF_THRESH,
    YOLO_INPUT_SIZE,
    YOLO_IOU_THRESH,
    YOLO_MODEL_PATH,
    BlockInfo,
)


def _nms_single_class(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float) -> np.ndarray:
    """Run greedy IoU NMS for a single class and return kept indices sorted by score."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: list[int] = []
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
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thresh]
    return np.asarray(keep, dtype=int)


def _dedup_across_classes(blocks: list[BlockInfo], center_tol: int = 20, iou_thresh: float = 0.50) -> list[BlockInfo]:
    """Suppress duplicate multi-class detections on the same physical block, keeping highest conf."""
    ordered = sorted(blocks, key=lambda b: b.conf, reverse=True)
    kept: list[BlockInfo] = []
    tol_sq = center_tol * center_tol

    for cand in ordered:
        duplicate = False
        for prev in kept:
            if (cand.cx - prev.cx) ** 2 + (cand.cy - prev.cy) ** 2 <= tol_sq:
                duplicate = True
                break
            if cand.box is not None and prev.box is not None:
                ax1, ay1, ax2, ay2 = cand.box
                bx1, by1, bx2, by2 = prev.box
                inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
                inter_h = max(0, min(ay2, by2) - max(ay1, by1))
                inter = inter_w * inter_h
                if inter > 0:
                    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
                    area_b = max(1, (bx2 - bx1) * (by2 - by1))
                    if inter / (area_a + area_b - inter) >= iou_thresh:
                        duplicate = True
                        break
        if not duplicate:
            kept.append(cand)
    return kept


class YoloBlockDetector:
    """Detect colored blocks via Ultralytics YOLO ONNX + OpenCV DNN."""

    def __init__(
        self,
        model_path: str | os.PathLike = YOLO_MODEL_PATH,
        conf: float = YOLO_CONF_THRESH,
        iou: float = YOLO_IOU_THRESH,
        input_size: int = YOLO_INPUT_SIZE,
        min_radius: int = 20,
        max_radius: int = 150,
        max_cy: int = 350,
    ):
        model_path = os.fspath(model_path)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO model not found: {model_path}")

        cv_major = int(cv2.__version__.split(".")[0])
        if cv_major < 5:
            raise RuntimeError(
                f"OpenCV >= 5.0 is required for YOLO26 ONNX inference, got {cv2.__version__}."
            )

        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.model_path = model_path
        self.conf = float(conf)
        self.iou = float(iou)
        self.input_size = int(input_size)
        self.min_radius = int(min_radius)
        self.max_radius = int(max_radius)
        self.max_cy = int(max_cy)
        self._canvas: np.ndarray | None = None
        self._canvas_shape: tuple[int, int, int] | None = None

    def detect(
        self,
        frame: np.ndarray,
        target_colors: Iterable[int] | None = None,
    ) -> list[BlockInfo]:
        """Run YOLO inference on a BGR frame and return filtered BlockInfo detections.

        Parameters
        ----------
        frame : np.ndarray
            Input BGR image.
        target_colors : Iterable[int] | None
            Optional task-code expected color IDs (1..6). When only one of
            blue (3) or sky-blue (6) is present, blue-family predictions are
            locked to that expected color ID to prevent lighting flip-flops.
        """
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        size = self.input_size

        # Letterbox resize to square input_size with 114 gray padding
        scale = size / max(h, w)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
        if self._canvas is None or self._canvas_shape != (h, w, size):
            self._canvas = np.full((size, size, 3), 114, dtype=np.uint8)
            self._canvas_shape = (h, w, size)
        canvas = self._canvas
        canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(
            frame, (nw, nh), interpolation=cv2.INTER_LINEAR
        )

        blob = cv2.dnn.blobFromImage(
            canvas, 1.0 / 255.0, (size, size), swapRB=True, crop=False
        )
        self.net.setInput(blob)
        out = self.net.forward()[0]  # (4 + nc, N)
        pred = out.T                 # (N, 4 + nc)

        if pred.shape[1] < 10:
            raise RuntimeError(f"Unexpected YOLO output shape: {out.shape}")

        scores = pred[:, 4:10].copy()  # 6 color classes: idx 0..5 -> color_id 1..6

        # Task-code blue-family prior locking (idx 2 -> id 3 blue, idx 5 -> id 6 sky-blue)
        if target_colors is not None:
            expected = set(target_colors)
            has_blue = 3 in expected
            has_skyblue = 6 in expected
            if has_blue and not has_skyblue:
                scores[:, 2] = np.maximum(scores[:, 2], scores[:, 5])
                scores[:, 5] = 0.0
            elif has_skyblue and not has_blue:
                scores[:, 5] = np.maximum(scores[:, 2], scores[:, 5])
                scores[:, 2] = 0.0

        cls_ids = scores.argmax(axis=1)
        confs = scores.max(axis=1)
        mask = confs >= self.conf
        if not mask.any():
            return []

        kept = pred[mask, :4]
        kept_cls = cls_ids[mask]
        kept_conf = confs[mask]

        xyxy = np.stack([
            kept[:, 0] - kept[:, 2] / 2.0,
            kept[:, 1] - kept[:, 3] / 2.0,
            kept[:, 0] + kept[:, 2] / 2.0,
            kept[:, 1] + kept[:, 3] / 2.0,
        ], axis=1)

        keep_idx: list[int] = []
        for c in np.unique(kept_cls):
            idx = np.where(kept_cls == c)[0]
            sub = _nms_single_class(xyxy[idx], kept_conf[idx], self.iou)
            keep_idx.extend(idx[sub].tolist())
        if not keep_idx:
            return []

        sel = np.asarray(keep_idx, dtype=int)
        boxes = xyxy[sel]
        final_cls = kept_cls[sel]
        final_conf = kept_conf[sel]

        # Map letterbox coords back to original frame coordinates
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / scale, 0, w - 1)
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / scale, 0, h - 1)

        cutoff_y = int(round(self.max_cy * h / 480.0)) if self.max_cy > 0 else 0
        blocks: list[BlockInfo] = []

        for box, cls_idx, cf in zip(boxes, final_cls, final_conf):
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            bw = max(0, x2 - x1)
            bh = max(0, y2 - y1)
            if bw < 2 or bh < 2:
                continue

            radius = int(round((bw + bh) / 4.0))
            if radius < self.min_radius or radius > self.max_radius:
                continue

            cx = int(round((x1 + x2) / 2.0))
            cy = int(round((y1 + y2) / 2.0))
            if cutoff_y > 0 and cy > cutoff_y:
                continue

            color_id = int(cls_idx) + 1
            color_name = COLOR_MAP.get(color_id)
            if color_name is None:
                continue

            blocks.append(
                BlockInfo(
                    color=color_name,
                    color_id=color_id,
                    cx=cx,
                    cy=cy,
                    radius=radius,
                    conf=float(cf),
                    box=(x1, y1, x2, y2),
                )
            )

        if len(blocks) > 1:
            blocks = _dedup_across_classes(blocks, center_tol=20, iou_thresh=0.50)

        return blocks
