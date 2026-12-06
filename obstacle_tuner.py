#!/usr/bin/env python3
"""Binarize QR camera frames to isolate SOLID black cylindrical/rectangular blocks
and measure their width, height/length, area, and solidity metrics in real time.

Solid-block filtering rejects hollow black rings, thin lines, and irregular shadows
using three geometric/pixel checks:
  1. Core fill ratio : foreground ratio inside the inner 50% core box
  2. Rect fill ratio : contour_area / (width * height)
  3. Solidity        : contour_area / convex_hull_area

Usage examples:
  uv run python obstacle_tuner.py --camera 4
  uv run python obstacle_tuner.py --image raw_images/digits_10.jpeg
"""

import argparse
from dataclasses import dataclass
import os
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.fonts.warning=false"

import cv2
import numpy as np


def _configure_qt_fontdir() -> None:
    """Point Qt5 OpenCV backend to an existing system font dir after `import cv2`.

    Prebuilt `opencv-contrib-python` wheels overwrite `QT_QPA_FONTDIR` inside
    `cv2/config.py` to a non-existent `cv2/qt/fonts` directory on Linux.
    """
    current = os.environ.get("QT_QPA_FONTDIR", "")
    if current and os.path.isdir(current):
        return
    candidates = [
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/dejavu",
        "/usr/share/fonts/truetype/liberation",
        "/usr/share/fonts/liberation",
        "/usr/share/fonts/TTF",
        "/usr/share/fonts/truetype/freefont",
        "/usr/share/fonts/truetype/noto",
        "/usr/share/fonts/truetype",
    ]
    for path in candidates:
        if os.path.isdir(path):
            os.environ["QT_QPA_FONTDIR"] = path
            return


_configure_qt_fontdir()

WIN_VIEW = "QR Solid Black Block View (ESC/q=quit, p=print, r=reset)"
WIN_MASK = "Solid Black Block Binary Mask"
WIN_RESULT = "Masked Solid Black Block"


@dataclass
class ObstacleCandidate:
    idx: int
    x: int
    y: int
    width: int         # 水平投影宽度 w (px)
    height: int        # 竖直投影高度/长度 h (px)
    area: float        # 轮廓真实像素面积 (px^2)
    rect_area: int     # 外接正矩形面积 w * h (px^2)
    fill_ratio: float  # 矩形填充度 area / (w * h)
    core_fill: float   # 中心 50% 核心区域黑色实心占比 (0~1)
    solidity: float    # 凸包实心度 area / hull_area (0~1)
    cx: int
    cy: int
    rot_w: float       # 最小外接旋转矩形边长 1
    rot_h: float       # 最小外接旋转矩形边长 2


def parse_camera_src(val: str) -> int | str:
    val = str(val).strip()
    return int(val) if val.isdigit() else val


def binarize_black_obstacle(
    frame: np.ndarray,
    h_min: int = 0,
    h_max: int = 180,
    s_max: int = 120,
    v_max: int = 65,
    kernel_size: int = 5,
    open_ite: int = 2,
    close_ite: int = 1,
    roi_y_min_pct: int = 15,
    roi_y_max_pct: int = 92,
) -> np.ndarray:
    """Binarize BGR frame to retain dark/low-saturation black regions inside vertical ROI."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h_low = min(h_min, h_max)
    h_high = max(h_min, h_max)
    lower = np.array([h_low, 0, 0], dtype=np.uint8)
    upper = np.array([h_high, int(s_max), int(v_max)], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    h_img = frame.shape[0]
    y_top = int(round(h_img * max(0, min(100, roi_y_min_pct)) / 100.0))
    y_bot = int(round(h_img * max(0, min(100, roi_y_max_pct)) / 100.0))
    if y_top > 0:
        mask[:y_top, :] = 0
    if y_bot < h_img:
        mask[y_bot:, :] = 0

    k = max(1, int(kernel_size))
    if k % 2 == 0:
        k += 1
    if k > 1 and (open_ite > 0 or close_ite > 0):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        if open_ite > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=int(open_ite))
        if close_ite > 0:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=int(close_ite))

    return mask


def _compute_core_fill(mask: np.ndarray, x: int, y: int, w: int, h: int) -> float:
    """Compute foreground ratio inside the central 50% sub-box (rejects hollow rings/frames)."""
    cw = max(2, int(round(w * 0.50)))
    ch = max(2, int(round(h * 0.50)))
    cx1 = x + max(0, (w - cw) // 2)
    cy1 = y + max(0, (h - ch) // 2)
    cx2 = min(mask.shape[1], cx1 + cw)
    cy2 = min(mask.shape[0], cy1 + ch)
    if cx2 <= cx1 or cy2 <= cy1:
        return 0.0
    roi = mask[cy1:cy2, cx1:cx2]
    return float(np.count_nonzero(roi)) / float(roi.size)


def detect_solid_black_blocks(
    raw_mask: np.ndarray,
    min_area: float = 500.0,
    min_core_fill: float = 0.70,
    min_fill_ratio: float = 0.65,
    min_solidity: float = 0.80,
) -> tuple[list[ObstacleCandidate], np.ndarray]:
    """Filter raw binary mask for solid black blocks and return (candidates, solid_only_mask)."""
    contours, _ = cv2.findContours(raw_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    accepted: list[tuple[float, np.ndarray, ObstacleCandidate]] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w <= 1 or h <= 1:
            continue

        rect_area = int(w * h)
        fill_ratio = area / rect_area if rect_area > 0 else 0.0
        if fill_ratio < min_fill_ratio:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / hull_area if hull_area > 0 else 0.0
        if solidity < min_solidity:
            continue

        core_fill = _compute_core_fill(raw_mask, x, y, w, h)
        if core_fill < min_core_fill:
            continue

        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        cand = ObstacleCandidate(
            idx=0,
            x=int(x),
            y=int(y),
            width=int(w),
            height=int(h),
            area=area,
            rect_area=rect_area,
            fill_ratio=fill_ratio,
            core_fill=core_fill,
            solidity=solidity,
            cx=int(x + w // 2),
            cy=int(y + h // 2),
            rot_w=float(rw),
            rot_h=float(rh),
        )
        accepted.append((area, cnt, cand))

    accepted.sort(key=lambda it: it[0], reverse=True)
    solid_mask = np.zeros_like(raw_mask)
    candidates: list[ObstacleCandidate] = []
    for idx, (_, cnt, cand) in enumerate(accepted, start=1):
        cand.idx = idx
        candidates.append(cand)
        cv2.drawContours(solid_mask, [cnt], -1, 255, thickness=cv2.FILLED)

    return candidates, solid_mask


def measure_black_obstacles(
    mask: np.ndarray,
    min_area: float = 500.0,
    min_core_fill: float = 0.70,
    min_fill_ratio: float = 0.65,
    min_solidity: float = 0.80,
) -> list[ObstacleCandidate]:
    """Convenience wrapper returning solid black block candidates sorted by area descending."""
    candidates, _ = detect_solid_black_blocks(
        mask,
        min_area=min_area,
        min_core_fill=min_core_fill,
        min_fill_ratio=min_fill_ratio,
        min_solidity=min_solidity,
    )
    return candidates


def draw_obstacle_measurements(
    frame: np.ndarray,
    obstacles: list[ObstacleCandidate],
    roi_y_min_pct: int,
    roi_y_max_pct: int,
    header_text: str,
) -> np.ndarray:
    """Draw ROI lines, solid-block bounding boxes, core boxes, and measurements onto a copy of frame."""
    vis = frame.copy()
    h_img, w_img = vis.shape[:2]
    y_top = int(round(h_img * max(0, min(100, roi_y_min_pct)) / 100.0))
    y_bot = int(round(h_img * max(0, min(100, roi_y_max_pct)) / 100.0))

    cv2.line(vis, (0, y_top), (w_img, y_top), (255, 200, 0), 1)
    cv2.line(vis, (0, y_bot), (w_img, y_bot), (255, 200, 0), 1)
    cv2.putText(vis, header_text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)

    for ob in obstacles:
        color = (0, 255, 0) if ob.idx == 1 else (0, 180, 255)
        cv2.rectangle(vis, (ob.x, ob.y), (ob.x + ob.width, ob.y + ob.height), color, 2)
        # Inner 50% core sample box
        cw = max(2, int(round(ob.width * 0.50)))
        ch = max(2, int(round(ob.height * 0.50)))
        cx1 = ob.x + max(0, (ob.width - cw) // 2)
        cy1 = ob.y + max(0, (ob.height - ch) // 2)
        cv2.rectangle(vis, (cx1, cy1), (cx1 + cw, cy1 + ch), (255, 120, 0), 1)
        cv2.circle(vis, (ob.cx, ob.cy), 4, (0, 0, 255), -1)

        label1 = f"#{ob.idx} W={ob.width} H={ob.height} Area={ob.area:.0f}"
        label2 = f"Core={ob.core_fill:.2f} Fill={ob.fill_ratio:.2f} Solid={ob.solidity:.2f}"
        y_lbl = max(42, ob.y - 8)
        cv2.putText(vis, label1, (ob.x, y_lbl), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 2)
        cv2.putText(vis, label2, (ob.x, min(h_img - 8, ob.y + ob.height + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    return vis


def _nothing(_x: int) -> None:
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Binarize QR camera frames to isolate solid black blocks and measure W, H, and Area."
    )
    parser.add_argument("--camera", type=str, default="4",
                        help="QR camera index or device path (default '4', matching --qr-camera)")
    parser.add_argument("--image", type=str, default=None,
                        help="Test on a static image file instead of live camera")
    parser.add_argument("--width", type=int, default=640, help="Frame width (default 640)")
    parser.add_argument("--height", type=int, default=480, help="Frame height (default 480)")
    parser.add_argument("--flip-h", action="store_true", help="Flip frame horizontally")
    parser.add_argument("--flip-v", action="store_true", help="Flip frame vertically")
    parser.add_argument("--v-max", type=int, default=65, help="Initial HSV V max threshold (default 65)")
    parser.add_argument("--s-max", type=int, default=120, help="Initial HSV S max threshold (default 120)")
    parser.add_argument("--min-area", type=int, default=500, help="Initial min contour area in px^2 (default 500)")
    parser.add_argument("--min-core-fill", type=float, default=0.70,
                        help="Min core black ratio 0..1 to reject hollow rings (default 0.70)")
    parser.add_argument("--min-fill", type=float, default=0.65,
                        help="Min rect fill ratio 0..1 (default 0.65)")
    parser.add_argument("--min-solidity", type=float, default=0.80,
                        help="Min convex hull solidity 0..1 (default 0.80)")
    parser.add_argument("--print-interval", type=float, default=0.5,
                        help="Seconds between terminal measurement logs (default 0.5)")
    parser.add_argument("--no-gui", action="store_true",
                        help="Run headless on --image or camera and print measurements only")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    cap = None
    static_frame = None
    if args.image:
        static_frame = cv2.imread(args.image)
        if static_frame is None:
            print(f"[ERROR] Cannot read image: {args.image}", file=sys.stderr)
            return 1
    else:
        cam_src = parse_camera_src(args.camera)
        cap = cv2.VideoCapture(cam_src)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open QR camera: {cam_src}", file=sys.stderr)
            return 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    if args.no_gui:
        if static_frame is not None:
            frame = static_frame
        else:
            ret, frame = cap.read()
            cap.release()
            if not ret or frame is None:
                print("[ERROR] Failed to read frame from camera.", file=sys.stderr)
                return 1
        raw_mask = binarize_black_obstacle(frame, s_max=args.s_max, v_max=args.v_max)
        obstacles = measure_black_obstacles(
            raw_mask,
            min_area=args.min_area,
            min_core_fill=args.min_core_fill,
            min_fill_ratio=args.min_fill,
            min_solidity=args.min_solidity,
        )
        print(f"Detected {len(obstacles)} solid black block(s):")
        for ob in obstacles:
            print(
                f"  #{ob.idx}: width={ob.width}px height={ob.height}px area={ob.area:.1f}px^2 "
                f"core={ob.core_fill:.2f} fill={ob.fill_ratio:.2f} solid={ob.solidity:.2f} "
                f"center=({ob.cx},{ob.cy})"
            )
        return 0

    cv2.namedWindow(WIN_VIEW)
    cv2.namedWindow(WIN_MASK)
    cv2.namedWindow(WIN_RESULT)

    cv2.createTrackbar("V max", WIN_VIEW, int(args.v_max), 255, _nothing)
    cv2.createTrackbar("S max", WIN_VIEW, int(args.s_max), 255, _nothing)
    cv2.createTrackbar("H min", WIN_VIEW, 0, 179, _nothing)
    cv2.createTrackbar("H max", WIN_VIEW, 179, 179, _nothing)
    cv2.createTrackbar("Kernel", WIN_VIEW, 5, 21, _nothing)
    cv2.createTrackbar("Open ite", WIN_VIEW, 2, 8, _nothing)
    cv2.createTrackbar("Close ite", WIN_VIEW, 1, 8, _nothing)
    cv2.createTrackbar("Min Area", WIN_VIEW, int(args.min_area), 30000, _nothing)
    cv2.createTrackbar("Min Core%", WIN_VIEW, int(round(args.min_core_fill * 100)), 100, _nothing)
    cv2.createTrackbar("Min Fill%", WIN_VIEW, int(round(args.min_fill * 100)), 100, _nothing)
    cv2.createTrackbar("Min Solid%", WIN_VIEW, int(round(args.min_solidity * 100)), 100, _nothing)
    cv2.createTrackbar("ROI Y min%", WIN_VIEW, 15, 95, _nothing)
    cv2.createTrackbar("ROI Y max%", WIN_VIEW, 92, 100, _nothing)

    stats = {"w": [], "h": [], "area": [], "fill": [], "core": [], "solid": [], "ratio": []}
    last_print = 0.0

    print("Running SOLID black block binarization & measurement tool.")
    print("Keys: ESC/q=quit | p=print threshold & min/max range summary | r=reset min/max stats")

    try:
        while True:
            if static_frame is not None:
                frame = static_frame.copy()
            else:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

            if args.flip_h and args.flip_v:
                frame = cv2.flip(frame, -1)
            elif args.flip_h:
                frame = cv2.flip(frame, 1)
            elif args.flip_v:
                frame = cv2.flip(frame, 0)

            v_max = cv2.getTrackbarPos("V max", WIN_VIEW)
            s_max = cv2.getTrackbarPos("S max", WIN_VIEW)
            h_min = cv2.getTrackbarPos("H min", WIN_VIEW)
            h_max = cv2.getTrackbarPos("H max", WIN_VIEW)
            kernel_sz = cv2.getTrackbarPos("Kernel", WIN_VIEW)
            open_ite = cv2.getTrackbarPos("Open ite", WIN_VIEW)
            close_ite = cv2.getTrackbarPos("Close ite", WIN_VIEW)
            min_area = max(10, cv2.getTrackbarPos("Min Area", WIN_VIEW))
            min_core = cv2.getTrackbarPos("Min Core%", WIN_VIEW) / 100.0
            min_fill = cv2.getTrackbarPos("Min Fill%", WIN_VIEW) / 100.0
            min_solid = cv2.getTrackbarPos("Min Solid%", WIN_VIEW) / 100.0
            roi_y_min = cv2.getTrackbarPos("ROI Y min%", WIN_VIEW)
            roi_y_max = max(roi_y_min + 1, cv2.getTrackbarPos("ROI Y max%", WIN_VIEW))

            raw_mask = binarize_black_obstacle(
                frame,
                h_min=h_min,
                h_max=h_max,
                s_max=s_max,
                v_max=v_max,
                kernel_size=kernel_sz,
                open_ite=open_ite,
                close_ite=close_ite,
                roi_y_min_pct=roi_y_min,
                roi_y_max_pct=roi_y_max,
            )
            obstacles, solid_mask = detect_solid_black_blocks(
                raw_mask,
                min_area=min_area,
                min_core_fill=min_core,
                min_fill_ratio=min_fill,
                min_solidity=min_solid,
            )

            if obstacles:
                primary = obstacles[0]
                stats["w"].append(primary.width)
                stats["h"].append(primary.height)
                stats["area"].append(primary.area)
                stats["fill"].append(primary.fill_ratio)
                stats["core"].append(primary.core_fill)
                stats["solid"].append(primary.solidity)
                stats["ratio"].append(primary.height / max(1, primary.width))

            header = (
                f"V<={v_max} S<={s_max} Core>={min_core:.2f} Fill>={min_fill:.2f} "
                f"Solid>={min_solid:.2f} | Found:{len(obstacles)}"
            )
            vis = draw_obstacle_measurements(frame, obstacles, roi_y_min, roi_y_max, header)
            result = cv2.bitwise_and(frame, frame, mask=solid_mask)

            cv2.imshow(WIN_VIEW, vis)
            cv2.imshow(WIN_MASK, solid_mask)
            cv2.imshow(WIN_RESULT, result)

            now = time.time()
            if now - last_print >= args.print_interval:
                if obstacles:
                    desc = " | ".join(
                        f"#{o.idx}: W={o.width}px, H={o.height}px, Area={o.area:.0f}, "
                        f"Core={o.core_fill:.2f}, Fill={o.fill_ratio:.2f}, Solid={o.solidity:.2f}, "
                        f"Center=({o.cx},{o.cy})"
                        for o in obstacles[:3]
                    )
                    print(f"[SolidBlock] {desc}")
                else:
                    print("[SolidBlock] none")
                last_print = now

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("r"):
                for k in stats:
                    stats[k].clear()
                print("[Stats] Min/max measurement stats cleared.")
            elif key == ord("p"):
                print("\n=== Measured Solid Black Block Parameters ===")
                print(f"HSV range : lower=({min(h_min, h_max)}, 0, 0), upper=({max(h_min, h_max)}, {s_max}, {v_max})")
                print(f"Morphology: kernel={kernel_sz | 1}, open={open_ite}, close={close_ite}")
                print(
                    f"Solid rule: ROI_Y=[{roi_y_min}%, {roi_y_max}%], min_area={min_area}, "
                    f"min_core={min_core:.2f}, min_fill={min_fill:.2f}, min_solid={min_solid:.2f}"
                )
                if stats["w"]:
                    print(
                        f"Recorded ({len(stats['w'])} samples): "
                        f"W=[{min(stats['w'])}..{max(stats['w'])}] px, "
                        f"H=[{min(stats['h'])}..{max(stats['h'])}] px, "
                        f"Area=[{min(stats['area']):.0f}..{max(stats['area']):.0f}] px^2, "
                        f"Core=[{min(stats['core']):.2f}..{max(stats['core']):.2f}], "
                        f"Fill=[{min(stats['fill']):.2f}..{max(stats['fill']):.2f}], "
                        f"Solid=[{min(stats['solid']):.2f}..{max(stats['solid']):.2f}], "
                        f"H/W=[{min(stats['ratio']):.2f}..{max(stats['ratio']):.2f}]"
                    )
                else:
                    print("Recorded  : (no solid block samples captured yet)")
                print("=============================================\n")
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
