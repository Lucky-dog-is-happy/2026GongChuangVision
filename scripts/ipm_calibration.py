#!/usr/bin/env python3
"""Interactive IPM (Inverse Perspective Mapping) calibration and batch BEV tool.

Implements the side-by-side ``IPM Calibration`` workflow:
  - Left panel: interactive 4-point selection & dragging (P1..P4), undo, reset,
    and optional automatic detection of the competition mat calibration square.
  - Right panel: live ``俯视图 BEV`` (Bird's-Eye View) with parallel-line check
    grid/crosshair.
  - Batch/headless CLI mode to warp folders or lists of real-world test photos
    into a target output directory.

Usage examples:
  # Interactive calibration on an image (click/drag 4 points, press s to save):
  uv run python ipm_calibration.py --image raw_images/digits_10.jpeg

  # Interactive calibration on live camera:
  uv run python ipm_calibration.py --camera 4

  # Batch auto-BEV perspective transform on test images:
  uv run python ipm_calibration.py --batch test_imgs/*.jpg --output-dir ipm_bev_output --auto-bev --save-compare

  # Batch transform using a saved calibration JSON:
  uv run python ipm_calibration.py --batch test_imgs/*.jpg --output-dir ipm_bev_output --calib ipm_calibration.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts.warning=false")

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


WINDOW_TITLE = "IPM Calibration"
POINT_NAMES = ("P1", "P2", "P3", "P4")
# Default calibration parameters calibrated from test.mp4 (1280x720 -> 1200x1000 diamond BEV)
DEFAULT_CALIB_REF_SIZE = (1280, 720)
DEFAULT_CALIB_OUT_SIZE = (1200, 1000)
DEFAULT_CALIB_DST_MODE = "diamond"
DEFAULT_AVG_SRC_PTS = np.array(
    [
        [660.37, 205.85],
        [961.64, 318.67],
        [722.06, 535.87],
        [389.31, 314.92],
    ],
    dtype=np.float32,
)
CJK_FONT_CANDIDATES = (
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/TTF/LXGWWenKai-Regular.ttf",
    "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
)
_FONT_CACHE: dict[int, ImageFont.FreeTypeFont | None] = {}


def _configure_qt_fontdir() -> None:
    """Point Qt5 OpenCV backend to an existing system font dir."""
    current = os.environ.get("QT_QPA_FONTDIR", "")
    if current and os.path.isdir(current):
        return
    for path in (
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/dejavu",
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/liberation",
        "/usr/share/fonts/TTF",
        "/usr/share/fonts/truetype/noto",
        "/usr/share/fonts/truetype",
    ):
        if os.path.isdir(path):
            os.environ["QT_QPA_FONTDIR"] = path
            return


_configure_qt_fontdir()


def _get_cjk_font(size: int) -> ImageFont.FreeTypeFont | None:
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for path in CJK_FONT_CANDIDATES:
        if os.path.isfile(path):
            try:
                font = ImageFont.truetype(path, size=size)
                _FONT_CACHE[size] = font
                return font
            except OSError:
                continue
    _FONT_CACHE[size] = None
    return None


def draw_text_overlays(
    bgr: np.ndarray,
    items: list[tuple[str, tuple[int, int], tuple[int, int, int], int]],
    bg_color: tuple[int, int, int] = (12, 12, 12),
    bg_alpha: float = 0.72,
    padding: int = 5,
) -> np.ndarray:
    """Draw crisp CJK/ASCII text banners with dark background boxes onto a BGR image."""
    if not items:
        return bgr
    font_default = _get_cjk_font(18)
    if font_default is None:
        out = bgr.copy()
        for text, (x, y), color_bgr, size in items:
            scale = max(0.45, size / 34.0)
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            cv2.rectangle(out, (x - padding, y - padding), (x + tw + padding, y + th + base + padding), bg_color, -1)
            cv2.putText(out, text, (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, scale, color_bgr, 1, cv2.LINE_AA)
        return out

    base_img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", base_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    alpha_byte = int(round(np.clip(bg_alpha, 0.0, 1.0) * 255))
    bg_rgba = (bg_color[2], bg_color[1], bg_color[0], alpha_byte)

    for text, (x, y), color_bgr, size in items:
        font = _get_cjk_font(size) or font_default
        bbox = draw.textbbox((x, y), text, font=font)
        draw.rectangle(
            [bbox[0] - padding, bbox[1] - padding, bbox[2] + padding, bbox[3] + padding],
            fill=bg_rgba,
        )
        color_rgba = (color_bgr[2], color_bgr[1], color_bgr[0], 255)
        draw.text((x, y), text, font=font, fill=color_rgba)

    composed = Image.alpha_composite(base_img, overlay).convert("RGB")
    return cv2.cvtColor(np.asarray(composed), cv2.COLOR_RGB2BGR)


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points clockwise starting from top-most (or top-left for axis-aligned)."""
    arr = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    cx, cy = arr.mean(axis=0)
    angles = np.arctan2(arr[:, 1] - cy, arr[:, 0] - cx)
    # Offset by +pi/2 + 0.4 so top-most (~ -pi/2) or top-left (~ -3pi/4) comes first
    order = np.argsort((angles + np.pi / 2 + 0.45) % (2.0 * np.pi))
    return arr[order]


def build_dst_quad(
    out_width: int,
    out_height: int,
    dst_mode: str = "rect",
    margin_x: float = 0.0,
    margin_y: float = 0.0,
    diamond_cx_ratio: float = 0.50,
    diamond_cy_ratio: float = 0.695,
    diamond_r_ratio: float = 0.102,
) -> np.ndarray:
    """Build destination quadrilateral for 'rect', 'field-diamond', or 'diamond' BEV."""
    if dst_mode == "field-diamond":
        px = float(margin_x)
        py = float(margin_y)
        cx = (out_width - 1) * 0.5
        cy = (out_height - 1) * 0.5
        return np.array(
            [
                [cx, py],
                [out_width - 1 - px, cy],
                [cx, out_height - 1 - py],
                [px, cy],
            ],
            dtype=np.float32,
        )

    if dst_mode == "diamond":
        cx = out_width * diamond_cx_ratio
        cy = out_height * diamond_cy_ratio
        r = out_height * diamond_r_ratio
        return np.array(
            [
                [cx, cy - r],
                [cx + r, cy],
                [cx, cy + r],
                [cx - r, cy],
            ],
            dtype=np.float32,
        )

    x1 = float(margin_x)
    y1 = float(margin_y)
    x2 = float(max(x1 + 10.0, out_width - 1 - margin_x))
    y2 = float(max(y1 + 10.0, out_height - 1 - margin_y))
    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )


def compute_bev_homography(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> np.ndarray:
    """Compute 3x3 perspective homography from 4 source points to 4 BEV points."""
    src = np.asarray(src_pts, dtype=np.float32).reshape(4, 2)
    dst = np.asarray(dst_pts, dtype=np.float32).reshape(4, 2)
    return cv2.getPerspectiveTransform(src, dst)


def warp_to_bev(
    frame: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_size: tuple[int, int],
    interpolation: int = cv2.INTER_LINEAR,
    mask_outside: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp input BGR frame into Bird's-Eye View using 4-point homography."""
    matrix = compute_bev_homography(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        frame,
        matrix,
        out_size,
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    if mask_outside:
        mask = np.zeros((out_size[1], out_size[0]), dtype=np.uint8)
        poly = np.round(np.asarray(dst_pts, dtype=np.float32).reshape(4, 2)).astype(np.int32)
        cv2.fillConvexPoly(mask, poly, 255)
        warped = cv2.bitwise_and(warped, warped, mask=mask)
    return warped, matrix


def _fit_quad_from_contour(cnt: np.ndarray) -> np.ndarray | None:
    """Fit 4 Huber lines to the straight edges of a quadrilateral contour and intersect them."""
    pts = cnt.reshape(-1, 2).astype(np.float64)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    peri = cv2.arcLength(hull.astype(np.float32), True)
    rough = None
    for eps in np.linspace(0.01, 0.12, 50):
        approx = cv2.approxPolyDP(hull.astype(np.float32), eps * peri, True)
        if len(approx) == 4:
            rough = approx.reshape(4, 2).astype(np.float64)
            break
    if rough is None:
        return None

    # Order rough corners clockwise starting from Top: [T, R, B, L]
    cx, cy = rough.mean(axis=0)
    angles = np.arctan2(rough[:, 1] - cy, rough[:, 0] - cx)
    order = np.argsort((angles + np.pi / 2 + 0.4) % (2.0 * np.pi))
    rough = rough[order]

    lines: list[tuple[float, float, float, float]] = []
    for k in range(4):
        p1, p2 = rough[k], rough[(k + 1) % 4]
        vec = p2 - p1
        length = float(np.linalg.norm(vec))
        if length < 20.0:
            return None
        u = vec / length
        n = np.array([-u[1], u[0]])
        rel = pts - p1
        t = rel @ u
        d = np.abs(rel @ n)
        sel = (t > 0.15 * length) & (t < 0.85 * length) & (d < 40.0)
        edge_pts = pts[sel]
        if len(edge_pts) < 10:
            edge_pts = np.array([p1, p2])
        vx, vy, x0, y0 = cv2.fitLine(
            edge_pts.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01
        ).flatten()
        lines.append((float(vx), float(vy), float(x0), float(y0)))

    def intersect(
        l1: tuple[float, float, float, float],
        l2: tuple[float, float, float, float],
    ) -> np.ndarray | None:
        vx1, vy1, x1, y1 = l1
        vx2, vy2, x2, y2 = l2
        mat = np.array([[vx1, -vx2], [vy1, -vy2]], dtype=np.float64)
        if abs(np.linalg.det(mat)) < 1e-6:
            return None
        rhs = np.array([x2 - x1, y2 - y1], dtype=np.float64)
        t1, _ = np.linalg.solve(mat, rhs)
        return np.array([x1 + t1 * vx1, y1 + t1 * vy1], dtype=np.float32)

    t_pt = intersect(lines[3], lines[0])
    r_pt = intersect(lines[0], lines[1])
    b_pt = intersect(lines[1], lines[2])
    l_pt = intersect(lines[2], lines[3])
    if any(p is None for p in (t_pt, r_pt, b_pt, l_pt)):
        return None
    quad = np.array([t_pt, r_pt, b_pt, l_pt], dtype=np.float32)
    if not cv2.isContourConvex(np.round(quad).astype(np.int32)):
        return None
    return quad


def detect_calibration_square_quad(frame: np.ndarray) -> np.ndarray | None:
    """Automatically detect the foreground cream square [T, R, B, L] on the competition mat.

    Uses an IRLS 2D quadratic illumination fit on ``0.5 * (R + G) - B`` inside the
    central mat ROI so smooth lighting gradients do not distort edges, then selects
    the highest-solidity foreground quadrilateral and refines its 4 vertices via
    Huber line fitting.
    """
    h, w = frame.shape[:2]
    y0, y1 = int(round(h * 0.14)), int(round(h * 0.86))
    x0, x1 = int(round(w * 0.08)), int(round(w * 0.92))
    if y1 - y0 < 60 or x1 - x0 < 60:
        return None

    b_ch, g_ch, r_ch = cv2.split(frame.astype(np.float32))
    cream_sig = 0.5 * (r_ch + g_ch) - b_ch

    step = max(2, min(4, (y1 - y0) // 100))
    sub = cream_sig[y0:y1:step, x0:x1:step]
    sh, sw = sub.shape
    yy, xx = np.mgrid[0:sh, 0:sw]
    xn = (xx / max(1, sw) - 0.5).ravel()
    yn = (yy / max(1, sh) - 0.5).ravel()
    z = sub.ravel()
    design = np.column_stack([np.ones_like(xn), xn, yn, xn**2, xn * yn, yn**2])

    valid = z < np.percentile(z, 60)
    coef = np.zeros(6, dtype=np.float64)
    for _ in range(3):
        if np.sum(valid) < 20:
            break
        coef, *_ = np.linalg.lstsq(design[valid], z[valid], rcond=None)
        valid = (z - design @ coef) < 2.0

    yyf, xxf = np.mgrid[y0:y1, x0:x1]
    xnf = (xxf - x0) / max(1, x1 - x0) - 0.5
    ynf = (yyf - y0) / max(1, y1 - y0) - 0.5
    bg_roi = (
        coef[0]
        + coef[1] * xnf
        + coef[2] * ynf
        + coef[3] * (xnf**2)
        + coef[4] * xnf * ynf
        + coef[5] * (ynf**2)
    )
    diff_roi = cream_sig[y0:y1, x0:x1] - bg_roi
    gray_roi = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)

    roi_area = float((y1 - y0) * (x1 - x0))
    min_area = max(1200.0, roi_area * 0.045)
    max_area = roi_area * 0.28
    target_area = roi_area * 0.14
    k_open = max(5, int(round(min(w, h) * 0.008)) | 1)
    k_close = max(7, int(round(min(w, h) * 0.012)) | 1)
    ker_open = np.ones((k_open, k_open), np.uint8)
    ker_close = np.ones((k_close, k_close), np.uint8)

    candidates: list[tuple[float, np.ndarray]] = []
    for thr in (5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5, 10.0, 10.5, 4.5, 4.0, 3.5, 3.0):
        mask = ((diff_roi > thr) & (gray_roi > 80)).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, ker_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, ker_close)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in cnts:
            area = float(cv2.contourArea(cnt))
            if not (min_area <= area <= max_area):
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if by <= 4 or (by + bh) >= (y1 - y0 - 4) or bx <= 4 or (bx + bw) >= (x1 - x0 - 4):
                continue
            hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
            solidity = area / max(hull_area, 1.0)
            cy_full = by + bh * 0.5 + y0
            if solidity > 0.90 and cy_full > h * 0.27:
                score = solidity * min(area, target_area)
                candidates.append((score, cnt))

    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, best_cnt in candidates:
        quad = _fit_quad_from_contour(best_cnt + np.array([[[x0, y0]]], dtype=np.int32))
        if quad is not None:
            return quad
    return None


def default_calib_src_quad(width: int, height: int) -> np.ndarray:
    """Return averaged (4,5,6,10,11) calibration quad scaled to the given frame size."""
    ref_w, ref_h = DEFAULT_CALIB_REF_SIZE
    sx = width / float(ref_w)
    sy = height / float(ref_h)
    pts = DEFAULT_AVG_SRC_PTS.copy()
    pts[:, 0] *= sx
    pts[:, 1] *= sy
    return pts


def default_trapezoid_src_quad(width: int, height: int) -> np.ndarray:
    """Fallback source trapezoid [TL, TR, BR, BL] when auto-detect is unavailable."""
    return default_calib_src_quad(width, height)


def draw_bev_guides(bev: np.ndarray, show_grid: bool = True, grid_step: int = 80) -> np.ndarray:
    """Draw subtle parallel alignment grid and center crosshair onto BEV image."""
    vis = bev.copy()
    h, w = vis.shape[:2]
    if show_grid and grid_step >= 20:
        for gx in range(grid_step, w, grid_step):
            cv2.line(vis, (gx, 0), (gx, h), (65, 100, 65), 1)
        for gy in range(grid_step, h, grid_step):
            cv2.line(vis, (0, gy), (w, gy), (65, 100, 65), 1)

    cx, cy = w // 2, h // 2
    cv2.line(vis, (cx - 10, cy), (cx + 10, cy), (30, 60, 30), 1)
    cv2.line(vis, (cx, cy - 10), (cx, cy + 10), (30, 60, 30), 1)
    return vis


def _fit_bev_into_panel(bev: np.ndarray, panel_size: tuple[int, int]) -> np.ndarray:
    """Resize BEV preserving its true aspect ratio and center inside (pw, ph)."""
    pw, ph = panel_size
    bh, bw = bev.shape[:2]
    if bw == pw and bh == ph:
        return bev.copy()
    scale = min(pw / max(1, bw), ph / max(1, bh))
    nw = max(1, int(round(bw * scale)))
    nh = max(1, int(round(bh * scale)))
    resized = cv2.resize(bev, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    if nw == pw and nh == ph:
        return resized
    canvas = np.zeros((ph, pw, 3), dtype=np.uint8)
    ox = (pw - nw) // 2
    oy = (ph - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized
    return canvas


def render_calibration_view(
    frame: np.ndarray,
    points: list[tuple[float, float]] | np.ndarray,
    active_idx: int | None,
    dst_pts: np.ndarray,
    out_size: tuple[int, int],
    panel_size: tuple[int, int] = (640, 480),
    show_grid: bool = True,
    toast: str = "",
    dst_mode: str = "rect",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Render side-by-side ``IPM Calibration`` canvas matching Image 1 layout."""
    pw, ph = panel_size
    in_h, in_w = frame.shape[:2]
    sx = pw / max(1, in_w)
    sy = ph / max(1, in_h)

    left_disp = cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA if in_w > pw else cv2.INTER_LINEAR)
    pts_arr = np.asarray(points, dtype=np.float32).reshape(-1, 2) if len(points) else np.empty((0, 2), dtype=np.float32)

    if len(pts_arr) >= 2:
        disp_pts = np.column_stack([pts_arr[:, 0] * sx, pts_arr[:, 1] * sy])
        poly = np.round(disp_pts).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(left_disp, [poly], isClosed=(len(pts_arr) == 4), color=(240, 240, 240), thickness=2, lineType=cv2.LINE_AA)

    for i, (px, py) in enumerate(pts_arr):
        dx = int(round(px * sx))
        dy = int(round(py * sy))
        is_sel = i == active_idx
        color = (0, 235, 255) if (i == 0 or is_sel) else (0, 230, 60)
        cv2.circle(left_disp, (dx, dy), 7 if is_sel else 5, color, -1, cv2.LINE_AA)
        cv2.circle(left_disp, (dx, dy), 8 if is_sel else 6, (255, 255, 255), 1, cv2.LINE_AA)
        tx = min(pw - 34, max(4, dx + 8))
        ty = max(28, min(ph - 24, dy - 16))
        left_disp = draw_text_overlays(left_disp, [(POINT_NAMES[i], (tx, ty), color, 16)], padding=2)

    if len(pts_arr) == 4:
        top_msg = "4 个点已选。拖拽可微调。满意后按 s 保存，r 重来"
        top_col = (0, 245, 255)
    else:
        top_msg = f"顺时针点选赛场 4 角点 ({len(pts_arr)}/4): 上/左上->右/右上->下/右下->左/左下"
        top_col = (0, 230, 255)

    left_overlays = [
        (top_msg, (8, 8), top_col, 16),
        ("左键=加点/拖点 右键=撤销 m=切换模式 s=保存 r=重来 q=退出", (8, ph - 28), (255, 255, 255), 14),
    ]
    if toast:
        left_overlays.append((toast, (8, 42), (100, 255, 130), 16))
    left_disp = draw_text_overlays(left_disp, left_overlays)

    mode_titles = {
        "rect": ("俯视图 BEV [铺满赛场]", "只保留四点内赛场 (按 m 切模式)"),
        "field-diamond": ("俯视图 BEV [菱形裁边]", "仅显示赛场菱形 (按 m 切模式)"),
        "diamond": ("俯视图 BEV [内框标定]", "兼容 track_zones.yaml (按 m 切模式)"),
    }
    bev_title, bev_sub = mode_titles.get(dst_mode, ("俯视图 BEV", "看车道线是否平行"))

    warped_full: np.ndarray | None = None
    homography: np.ndarray | None = None
    if len(pts_arr) == 4:
        mask_out = dst_mode == "field-diamond"
        warped_full, homography = warp_to_bev(frame, pts_arr, dst_pts, out_size, mask_outside=mask_out)
        right_disp = _fit_bev_into_panel(warped_full, (pw, ph))
        right_disp = draw_bev_guides(right_disp, show_grid=show_grid, grid_step=80)
        right_disp = draw_text_overlays(
            right_disp,
            [
                (bev_title, (10, 8), (0, 240, 255), 18),
                (bev_sub, (10, 40), (245, 245, 245), 14),
            ],
        )
    else:
        right_disp = np.full((ph, pw, 3), (24, 26, 30), dtype=np.uint8)
        right_disp = draw_text_overlays(
            right_disp,
            [
                ("俯视图 BEV", (10, 8), (0, 240, 255), 20),
                ("请在左侧依次点击 4 个标定点", (10, 46), (220, 220, 220), 16),
            ],
        )

    sep = np.full((ph, 2, 3), (90, 95, 105), dtype=np.uint8)
    canvas = np.hstack([left_disp, sep, right_disp])
    return canvas, warped_full, homography


def save_calibration_json(
    path: Path,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    homography: np.ndarray,
    out_size: tuple[int, int],
    dst_mode: str,
    ref_size: tuple[int, int] | None = None,
) -> Path:
    """Persist IPM calibration parameters and 3x3 homography to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "dst_mode": dst_mode,
        "out_width": int(out_size[0]),
        "out_height": int(out_size[1]),
    }
    if ref_size is not None:
        payload["ref_width"] = int(ref_size[0])
        payload["ref_height"] = int(ref_size[1])
    payload.update({
        "src_pts": [[round(float(x), 3), round(float(y), 3)] for x, y in np.asarray(src_pts).reshape(4, 2)],
        "dst_pts": [[round(float(x), 3), round(float(y), 3)] for x, y in np.asarray(dst_pts).reshape(4, 2)],
        "homography": [[float(v) for v in row] for row in homography],
    })
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def load_calibration_json(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int], str]:
    """Load IPM calibration parameters from JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    src_pts = np.asarray(data["src_pts"], dtype=np.float32).reshape(4, 2)
    dst_pts = np.asarray(data["dst_pts"], dtype=np.float32).reshape(4, 2)
    out_size = (int(data["out_width"]), int(data["out_height"]))
    dst_mode = str(data.get("dst_mode", "rect"))
    return src_pts, dst_pts, out_size, dst_mode


def parse_size_arg(val: str) -> tuple[int, int]:
    """Parse 'WxH' string into (width, height)."""
    cleaned = val.lower().replace("*", "x").strip()
    parts = cleaned.split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Invalid size '{val}', expected WxH e.g. 1200x960")
    w, h = int(parts[0]), int(parts[1])
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError(f"Size must be positive: '{val}'")
    return w, h


def parse_camera_src(val: str) -> int | str:
    val = str(val).strip()
    return int(val) if val.isdigit() else val


def collect_input_paths(batch_patterns: list[str] | None, input_dir: str | None) -> list[Path]:
    """Resolve sorted unique image file paths from glob patterns and/or a directory."""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths: list[Path] = []
    if input_dir:
        d = Path(input_dir)
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    paths.append(p)
    for pat in batch_patterns or []:
        matched = sorted(glob.glob(pat))
        if matched:
            paths.extend(Path(m) for m in matched if Path(m).is_file())
        else:
            p = Path(pat)
            if p.is_file():
                paths.append(p)
    unique: list[Path] = []
    seen: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def run_batch_bev(
    paths: list[Path],
    output_dir: Path,
    out_size: tuple[int, int],
    dst_mode: str = "diamond",
    auto_bev: bool = True,
    calib_path: Path | None = None,
    save_compare: bool = False,
) -> int:
    """Run batch BEV perspective warping over input images and write outputs."""
    if not paths:
        print("[ERROR] No input images found for batch processing.", file=sys.stderr)
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    compare_dir = output_dir / "compare"
    if save_compare:
        compare_dir.mkdir(parents=True, exist_ok=True)

    fixed_src: np.ndarray | None = None
    fixed_dst: np.ndarray | None = None
    if calib_path is not None:
        fixed_src, fixed_dst, loaded_size, loaded_mode = load_calibration_json(calib_path)
        out_size = loaded_size
        dst_mode = loaded_mode

    last_good_src: np.ndarray | None = fixed_src
    dst_pts = fixed_dst if fixed_dst is not None else build_dst_quad(out_size[0], out_size[1], dst_mode=dst_mode)

    ok_count = 0
    for idx, img_path in enumerate(paths, 1):
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[WARN] Skip unreadable image: {img_path}", file=sys.stderr)
            continue

        h, w = frame.shape[:2]
        src_pts: np.ndarray | None = fixed_src
        source_tag = "calib"

        if auto_bev:
            detected = detect_calibration_square_quad(frame)
            if detected is not None:
                src_pts = detected
                last_good_src = detected
                source_tag = "auto-square"
            elif last_good_src is not None:
                src_pts = last_good_src
                source_tag = "fallback-prev"
            else:
                src_pts = default_calib_src_quad(w, h)
                source_tag = "fallback-default-avg"
        elif src_pts is None:
            src_pts = default_calib_src_quad(w, h)
            source_tag = "default-avg"

        mask_out = dst_mode == "field-diamond"
        bev, _ = warp_to_bev(
            frame, src_pts, dst_pts, out_size,
            interpolation=cv2.INTER_LANCZOS4,
            mask_outside=mask_out,
        )
        out_name = f"{idx:02d}_{img_path.stem}_bev.jpg"
        out_file = output_dir / out_name
        cv2.imwrite(str(out_file), bev, [cv2.IMWRITE_JPEG_QUALITY, 95])

        if save_compare:
            cmp_canvas, _, _ = render_calibration_view(
                frame,
                src_pts,
                active_idx=None,
                dst_pts=dst_pts,
                out_size=out_size,
                panel_size=(720, 540),
                show_grid=False,
                dst_mode=dst_mode,
            )
            cmp_file = compare_dir / f"{idx:02d}_{img_path.stem}_compare.jpg"
            cv2.imwrite(str(cmp_file), cmp_canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])

        ok_count += 1
        pts_rounded = [[round(float(x), 1), round(float(y), 1)] for x, y in src_pts]
        print(f"[{idx:02d}/{len(paths):02d}] {img_path.name} -> {out_file} ({source_tag}, src={pts_rounded})")

    print(f"Done: generated {ok_count}/{len(paths)} BEV images in {output_dir}")
    return 0 if ok_count > 0 else 1


def run_interactive(args: argparse.Namespace) -> int:
    """Run the interactive ``IPM Calibration`` GUI matching Image 1."""
    cap = None
    static_frame = None
    default_bev_path = Path("ipm_bev.png")

    if args.image:
        static_frame = cv2.imread(args.image)
        if static_frame is None:
            print(f"[ERROR] Cannot read image: {args.image}", file=sys.stderr)
            return 1
        p = Path(args.image)
        default_bev_path = p.with_name(f"{p.stem}_bev.png")
    elif args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {args.video}", file=sys.stderr)
            return 1
        ret, probe = cap.read()
        if not ret or probe is None:
            print(f"[ERROR] Failed to read initial frame from video: {args.video}", file=sys.stderr)
            cap.release()
            return 1
        p = Path(args.video)
        default_bev_path = p.with_name(f"{p.stem}_bev.png")
    else:
        cam_src = parse_camera_src(args.camera)
        cap = cv2.VideoCapture(cam_src)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open camera: {cam_src}", file=sys.stderr)
            return 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)
        ret, probe = cap.read()
        if not ret or probe is None:
            print("[ERROR] Failed to grab initial frame from camera.", file=sys.stderr)
            cap.release()
            return 1

    init_frame = static_frame if static_frame is not None else probe
    in_h, in_w = init_frame.shape[:2]
    if args.out_size is not None:
        out_size = args.out_size
    elif args.dst_mode == "diamond":
        out_size = (1200, 1000)
    else:
        out_size = (1000, 1000)
    panel_w = args.panel_width
    panel_h = max(320, int(round(panel_w * (in_h / max(1, in_w)))))
    panel_size = (panel_w, panel_h)

    state: dict[str, object] = {
        "points": [],
        "dragging": None,
        "show_grid": not args.no_grid,
        "dst_mode": args.dst_mode,
        "toast": "",
        "toast_until": 0.0,
    }

    if args.calib and Path(args.calib).exists():
        loaded_src, _, loaded_size, loaded_mode = load_calibration_json(Path(args.calib))
        state["points"] = [(float(x), float(y)) for x, y in loaded_src]
        state["dst_mode"] = loaded_mode
        out_size = loaded_size
    elif args.auto_init:
        detected = detect_calibration_square_quad(init_frame)
        if detected is not None:
            state["points"] = [(float(x), float(y)) for x, y in detected]
            state["dst_mode"] = "diamond"
    elif args.use_default_calib:
        def_pts = default_calib_src_quad(in_w, in_h)
        state["points"] = [(float(x), float(y)) for x, y in def_pts]
        state["dst_mode"] = DEFAULT_CALIB_DST_MODE
        if args.out_size is None:
            out_size = DEFAULT_CALIB_OUT_SIZE

    def to_image_coords(dx: int, dy: int) -> tuple[float, float]:
        ix = float(np.clip(dx * (in_w / panel_w), 0, in_w - 1))
        iy = float(np.clip(dy * (in_h / panel_h), 0, in_h - 1))
        return ix, iy

    def on_mouse(event: int, x: int, y: int, _flags: int, _userdata) -> None:
        pts: list[tuple[float, float]] = state["points"]  # type: ignore[assignment]
        if x >= panel_w:
            if event == cv2.EVENT_LBUTTONUP:
                state["dragging"] = None
            return

        if event == cv2.EVENT_LBUTTONDOWN:
            if pts:
                disp_pts = np.array([[px * (panel_w / in_w), py * (panel_h / in_h)] for px, py in pts])
                dists = np.linalg.norm(disp_pts - np.array([x, y]), axis=1)
                nearest = int(np.argmin(dists))
                if dists[nearest] <= 20.0:
                    state["dragging"] = nearest
                    return
            if len(pts) < 4:
                pts.append(to_image_coords(x, y))
                state["dragging"] = len(pts) - 1
        elif event == cv2.EVENT_MOUSEMOVE and state["dragging"] is not None:
            idx = int(state["dragging"])  # type: ignore[arg-type]
            if 0 <= idx < len(pts):
                pts[idx] = to_image_coords(x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state["dragging"] = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            if pts:
                pts.pop()
                state["dragging"] = None

    cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_TITLE, on_mouse)

    save_calib_path = Path(args._resolved_save_calib)
    if args.save_image:
        save_img_path = Path(args.save_image)
    elif args._resolved_save_image is not None:
        save_img_path = Path(args._resolved_save_image)
    else:
        save_img_path = default_bev_path

    if args._resolved_zone_slot in (1, 2):
        print(
            f"[StartZone {args._resolved_zone_slot}] 保存目标: "
            f"标定={save_calib_path} | 俯视图={save_img_path}"
        )
        state["toast"] = f"启动区 {args._resolved_zone_slot} -> {save_calib_path.name}"
        state["toast_until"] = time.time() + 2.5

    try:
        while True:
            if static_frame is not None:
                frame = static_frame
            else:
                ret, frame = cap.read()
                if not ret or frame is None:
                    if args.video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    time.sleep(0.01)
                    continue

            dst_mode = str(state["dst_mode"])
            if args.out_size is None:
                cur_out_size = (1200, 1000) if dst_mode == "diamond" else (1000, 1000)
            else:
                cur_out_size = out_size
            dst_pts = build_dst_quad(cur_out_size[0], cur_out_size[1], dst_mode=dst_mode)
            toast = str(state["toast"]) if time.time() < float(state["toast_until"]) else ""
            canvas, warped_full, homography = render_calibration_view(
                frame=frame,
                points=state["points"],  # type: ignore[arg-type]
                active_idx=state["dragging"],  # type: ignore[arg-type]
                dst_pts=dst_pts,
                out_size=cur_out_size,
                panel_size=panel_size,
                show_grid=bool(state["show_grid"]),
                toast=toast,
                dst_mode=dst_mode,
            )
            cv2.imshow(WINDOW_TITLE, canvas)
            key = cv2.waitKey(25 if args.video else 15) & 0xFF

            if key in (27, ord("q")):
                break
            elif key == ord("r"):
                state["points"] = []
                state["dragging"] = None
                state["toast"] = "已清空标定点"
                state["toast_until"] = time.time() + 1.5
            elif key == ord("g"):
                state["show_grid"] = not bool(state["show_grid"])
            elif key == ord("m"):
                modes = ("rect", "field-diamond", "diamond")
                nxt = modes[(modes.index(dst_mode) + 1) % len(modes)] if dst_mode in modes else "rect"
                state["dst_mode"] = nxt
                state["toast"] = f"BEV模式: {nxt}"
                state["toast_until"] = time.time() + 1.5
            elif key == ord("a"):
                detected = detect_calibration_square_quad(frame)
                if detected is not None:
                    state["points"] = [(float(px), float(py)) for px, py in detected]
                    state["dst_mode"] = "diamond"
                    state["toast"] = "已自动识别标定正方形"
                else:
                    state["toast"] = "未检测到标定正方形"
                state["toast_until"] = time.time() + 2.0
            elif key == ord("s"):
                if len(state["points"]) == 4 and warped_full is not None and homography is not None:  # type: ignore[arg-type]
                    src_arr = np.asarray(state["points"], dtype=np.float32)
                    saved_json = save_calibration_json(
                        save_calib_path, src_arr, dst_pts, homography, cur_out_size, dst_mode,
                        ref_size=(in_w, in_h),
                    )
                    save_img_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(save_img_path), warped_full)
                    state["toast"] = f"已保存: {saved_json.name} & {save_img_path.name}"
                    state["toast_until"] = time.time() + 2.5
                    print(f"[Saved] Calibration -> {saved_json}, BEV -> {save_img_path}")
                else:
                    state["toast"] = "请先选满 4 个点再保存"
                    state["toast_until"] = time.time() + 1.5
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive IPM Calibration & Bird's-Eye View (BEV) perspective tool."
    )
    parser.add_argument("image_pos", nargs="?", default=None, help="Optional single image path")
    parser.add_argument("--image", type=str, default=None, help="Single image path for interactive IPM")
    parser.add_argument("--video", type=str, default=None, help="Video file path for interactive IPM")
    parser.add_argument("--camera", type=str, default="0", help="Camera index or device path (default 0)")
    parser.add_argument("--cam-width", type=int, default=640, help="Camera capture width")
    parser.add_argument("--cam-height", type=int, default=480, help="Camera capture height")
    parser.add_argument("--panel-width", type=int, default=640, help="Display width of each side panel")
    parser.add_argument("--out-size", type=parse_size_arg, default=None, help="Output BEV size WxH (e.g. 1000x1000)")
    parser.add_argument("--dst-mode", choices=("rect", "field-diamond", "diamond"), default="rect",
                        help="BEV mode: 'rect' (full-field zoom, default), 'field-diamond' (masked diamond), or 'diamond' (inner square)")
    parser.add_argument("--auto-init", action="store_true", help="Auto-detect calibration square on startup")
    parser.add_argument("--use-default-calib", action="store_true",
                        help="Initialize interactive points with averaged (4,5,6,10,11) default calibration")
    parser.add_argument("--no-grid", action="store_true", help="Disable BEV grid overlay")
    parser.add_argument("--calib", type=str, default=None, help="Load existing calibration JSON")
    parser.add_argument("--start-zone", "--zone-slot", dest="start_zone", type=int, choices=(1, 2), default=None,
                        help="Start zone slot (1 or 2); maps default output to ipm_calibration1.json / ipm_calibration2.json")
    parser.add_argument("--save-calib", type=str, default=None,
                        help="Save calibration JSON path (default prompts for start zone 1/2 -> ipm_calibration1/2.json)")
    parser.add_argument("--save-image", type=str, default=None, help="Save BEV image path on 's'")

    parser.add_argument("--batch", nargs="+", default=None, help="Batch input image paths or globs")
    parser.add_argument("--input-dir", type=str, default=None, help="Batch input directory of images")
    parser.add_argument("--output-dir", type=str, default="ipm_bev_output", help="Batch output directory")
    parser.add_argument("--auto-bev", action="store_true",
                        help="Batch mode: auto-detect competition calibration square per image")
    parser.add_argument("--save-compare", action="store_true",
                        help="Batch mode: also save side-by-side comparison images into <output-dir>/compare")
    return parser


def prompt_start_zone(default_zone: int = 1) -> int:
    """启动时在终端询问当前标定所属的启动区（1 或 2）。"""
    while True:
        try:
            raw = input(
                f"请选择要标定的启动区 [1=启动区1 (ipm_calibration1.json), "
                f"2=启动区2 (ipm_calibration2.json)] (默认 {default_zone}): "
            ).strip()
        except (EOFError, KeyboardInterrupt):
            return default_zone
        if not raw:
            return default_zone
        if raw in ("1", "2"):
            return int(raw)
        print("输入无效，请输入 1 或 2。")


def resolve_start_zone_outputs(
    args: argparse.Namespace,
    *,
    interactive: bool | None = None,
) -> tuple[int | None, Path, Path | None]:
    """根据 CLI 参数或交互式询问解析启动区编号及对应的默认标定/BEV 保存路径。"""
    if interactive is None:
        interactive = bool(sys.stdin is not None and sys.stdin.isatty())

    zone_slot: int | None = getattr(args, "start_zone", None)
    if zone_slot is None and args.save_calib is None and interactive:
        zone_slot = prompt_start_zone(default_zone=1)

    if args.save_calib is not None:
        save_calib = Path(args.save_calib)
    elif zone_slot in (1, 2):
        save_calib = Path(f"ipm_calibration{zone_slot}.json")
    else:
        save_calib = Path("ipm_calibration.json")

    if args.save_image is not None:
        save_image: Path | None = Path(args.save_image)
    elif zone_slot in (1, 2):
        src_hint = args.image or args.video
        if src_hint:
            p = Path(src_hint)
            save_image = p.with_name(f"{p.stem}_zone{zone_slot}_bev.png")
        else:
            save_image = Path(f"ipm_bev_zone{zone_slot}.png")
    else:
        save_image = None

    return zone_slot, save_calib, save_image


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.image_pos and not args.image:
        args.image = args.image_pos

    if args.batch or args.input_dir:
        paths = collect_input_paths(args.batch, args.input_dir)
        out_size = args.out_size if args.out_size is not None else DEFAULT_CALIB_OUT_SIZE
        if args.auto_bev:
            dst_mode = "diamond"
        elif args.calib is None and args.dst_mode == "rect":
            dst_mode = "diamond"
        else:
            dst_mode = args.dst_mode
        calib_path = Path(args.calib) if args.calib else None
        return run_batch_bev(
            paths=paths,
            output_dir=Path(args.output_dir),
            out_size=out_size,
            dst_mode=dst_mode,
            auto_bev=args.auto_bev,
            calib_path=calib_path,
            save_compare=args.save_compare,
        )

    zone_slot, save_calib_path, save_image_path = resolve_start_zone_outputs(args)
    args._resolved_zone_slot = zone_slot
    args._resolved_save_calib = str(save_calib_path)
    args._resolved_save_image = str(save_image_path) if save_image_path is not None else None
    return run_interactive(args)


if __name__ == "__main__":
    raise SystemExit(main())
