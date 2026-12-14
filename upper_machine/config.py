"""Color configuration, YOLO settings, ring HSV thresholds, and data structures."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ── Color ID mapping ──────────────────────────────────────────────────────────

COLOR_MAP = {
    1: "red",
    2: "yellow",
    3: "blue",
    4: "green",
    5: "black",
    6: "sky-blue",
}

COLOR_NAME_TO_ID = {
    "red": 1, "yellow": 2, "blue": 3, "green": 4, "black": 5, "sky-blue": 6,
}

COLOR_BGR = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "black": (50, 50, 50),
    "sky-blue": (255, 255, 0),
}


# ── YOLO block detector defaults ──────────────────────────────────────────────

YOLO_MODEL_PATH = Path(__file__).resolve().parent / "models" / "best.onnx"
YOLO_INPUT_SIZE = 320
YOLO_CONF_THRESH = 0.35
YOLO_IOU_THRESH = 0.45
MIN_BLOCK_RADIUS = 20
MAX_BLOCK_RADIUS = 150
BLOCK_MAX_CY = 350


# ── Ring HSV thresholds — black ring only ────────────────────────────────────

RING_BAND_INNER = 0.7  # annulus inner fraction

RING_HSV = {
    "black": {
        "lower": np.array([0, 0, 0]),
        "upper": np.array([179, 255, 96]),
        "bgr": (50, 50, 50),
    },
}


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class BlockInfo:
    color: str
    color_id: int
    cx: int
    cy: int
    radius: int
    conf: float = 1.0
    box: tuple[int, int, int, int] | None = None


@dataclass
class RingInfo:
    color: str
    color_id: int          # target_id: 1, 2, 3 (digit) or 5 (black ring unknown)
    cx: int
    cy: int
    radius: int
    digit_id: int = 5      # 1, 2, 3 (digit) or 5 (black ring without digit)
    confidence: float = 1.0


@dataclass
class TaskCode:
    raw: str = ""
    batch1_colors: list[int] = field(default_factory=list)
    batch1_positions: list[int] = field(default_factory=list)
    batch2_colors: list[int] = field(default_factory=list)
    batch2_positions: list[int] = field(default_factory=list)
    valid: bool = False
