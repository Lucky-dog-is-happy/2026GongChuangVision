#!/usr/bin/env python3
"""Interactive pixel coordinate and HSV inspector for a single image.

Move the mouse over the image to display the current pixel position (x, y),
HSV value (OpenCV scale: H in 0..179, S/V in 0..255), BGR value, and a color
swatch in the top-left corner of the image.

Usage:
  uv run python hsv_picker.py raw_images/digits_10.jpeg
  uv run python hsv_picker.py --image raw_images/digits_10.jpeg

Controls:
  Mouse move : Inspect pixel coordinates and HSV in real time
  Left click : Pin & print pixel HSV and suggested range to terminal
  r          : Enter rectangular ROI mode (drag to select, prints HSV min/max/mean)
  Space      : Freeze / unfreeze current cursor coordinates
  c          : Clear pinned pixel and ROI selection
  q / ESC    : Quit
"""

import argparse
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts.warning=false")

import cv2
import numpy as np


def _configure_qt_fontdir() -> None:
    """Point Qt5 OpenCV backend to an existing system font dir after `import cv2`."""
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

WIN_NAME = "Pixel & HSV Inspector (r=ROI, Space=freeze, Click=print, ESC/q=quit)"


def sample_pixel_info(frame: np.ndarray, hsv: np.ndarray, x: int, y: int) -> dict | None:
    """Sample BGR and HSV values at `(x, y)` if inside image bounds."""
    h_img, w_img = frame.shape[:2]
    if x < 0 or y < 0 or x >= w_img or y >= h_img:
        return None
    b, g, r = (int(v) for v in frame[y, x])
    h_val, s_val, v_val = (int(v) for v in hsv[y, x])
    return {
        "x": int(x),
        "y": int(y),
        "bgr": (b, g, r),
        "hsv": (h_val, s_val, v_val),
    }


def compute_roi_hsv_stats(hsv: np.ndarray, rect: tuple[int, int, int, int]) -> dict | None:
    """Compute min, max, and mean HSV values inside rectangular ROI `(x, y, w, h)`."""
    h_img, w_img = hsv.shape[:2]
    x, y, w, h = rect
    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(w_img, int(x + w))
    y2 = min(h_img, int(y + h))
    if x2 <= x1 or y2 <= y1:
        return None
    roi = hsv[y1:y2, x1:x2]
    hsv_min = tuple(int(v) for v in roi.min(axis=(0, 1)))
    hsv_max = tuple(int(v) for v in roi.max(axis=(0, 1)))
    hsv_mean = tuple(round(float(v), 2) for v in roi.mean(axis=(0, 1)))
    return {
        "rect": (x1, y1, x2 - x1, y2 - y1),
        "pixels": int((x2 - x1) * (y2 - y1)),
        "min": hsv_min,
        "max": hsv_max,
        "mean": hsv_mean,
    }


def _draw_crosshair(canvas: np.ndarray, x: int, y: int, size: int = 10, gap: int = 3) -> None:
    """Draw a thin non-occluding crosshair around `(x, y)`."""
    h_img, w_img = canvas.shape[:2]
    color = (0, 255, 255)
    if x - gap >= 0:
        cv2.line(canvas, (max(0, x - size), y), (x - gap, y), color, 1, cv2.LINE_AA)
    if x + gap < w_img:
        cv2.line(canvas, (x + gap, y), (min(w_img - 1, x + size), y), color, 1, cv2.LINE_AA)
    if y - gap >= 0:
        cv2.line(canvas, (x, max(0, y - size)), (x, y - gap), color, 1, cv2.LINE_AA)
    if y + gap < h_img:
        cv2.line(canvas, (x, y + gap), (x, min(h_img - 1, y + size)), color, 1, cv2.LINE_AA)


def render_pixel_overlay(
    frame: np.ndarray,
    info: dict | None,
    clicked_info: dict | None = None,
    frozen: bool = False,
    roi_selecting: bool = False,
    roi_rect: tuple[int, int, int, int] | None = None,
    roi_stats: dict | None = None,
) -> np.ndarray:
    """Render pixel coordinates, HSV info, and optional ROI overlay in the top-left corner of `frame`."""
    canvas = frame.copy()
    h_img, w_img = canvas.shape[:2]

    lines: list[tuple[str, tuple[int, int, int]]] = []
    if info is not None:
        tag = " [FROZEN]" if frozen else (" [ROI DRAG]" if roi_selecting else "")
        lines.append((f"Pos: ({info['x']}, {info['y']}){tag}", (255, 255, 255)))
        h_val, s_val, v_val = info["hsv"]
        lines.append((f"HSV: ({h_val}, {s_val}, {v_val})", (0, 255, 255)))
        b, g, r = info["bgr"]
        lines.append((f"BGR: ({b}, {g}, {r})", (200, 220, 255)))
    else:
        prompt = "ROI MODE: Drag rectangle" if roi_selecting else "Move mouse over image"
        lines.append((prompt, (0, 220, 255) if roi_selecting else (220, 220, 220)))
        lines.append(("HSV: (-, -, -)", (0, 255, 255)))

    if clicked_info is not None:
        ch, cs, cv_val = clicked_info["hsv"]
        lines.append(
            (f"Pin: ({clicked_info['x']},{clicked_info['y']}) HSV({ch},{cs},{cv_val})", (120, 255, 160))
        )

    if roi_stats is not None:
        rx, ry, rw, rh = roi_stats["rect"]
        rmin = roi_stats["min"]
        rmax = roi_stats["max"]
        lines.append(
            (f"ROI({rx},{ry},{rw}x{rh}) min{rmin} max{rmax}", (255, 200, 100))
        )

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    pad_x = 10
    pad_y = 8
    line_gap = 22

    max_text_w = 0
    for text, _color in lines:
        (tw, _th), _ = cv2.getTextSize(text, font, font_scale, thickness)
        max_text_w = max(max_text_w, tw)

    swatch_size = 34 if info is not None else 0
    swatch_pad = 12 if info is not None else 0
    box_w = min(w_img, pad_x * 2 + max_text_w + swatch_pad + swatch_size)
    box_h = min(h_img, pad_y * 2 + line_gap * len(lines) - 4)

    # Semi-transparent dark HUD panel at top-left corner (0, 0)
    if box_w > 0 and box_h > 0:
        roi = canvas[0:box_h, 0:box_w]
        overlay = np.full_like(roi, (20, 20, 20))
        cv2.addWeighted(overlay, 0.72, roi, 0.28, 0.0, dst=roi)
        cv2.rectangle(canvas, (0, 0), (box_w - 1, box_h - 1), (90, 90, 90), 1)

    for idx, (text, color) in enumerate(lines):
        y_text = pad_y + 15 + idx * line_gap
        if y_text < h_img:
            cv2.putText(canvas, text, (pad_x, y_text), font, font_scale, color, thickness, cv2.LINE_AA)

    if info is not None and box_w >= pad_x + swatch_size + 4 and box_h >= pad_y + swatch_size:
        sx2 = box_w - pad_x
        sx1 = sx2 - swatch_size
        sy1 = pad_y
        sy2 = sy1 + swatch_size
        cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), info["bgr"], -1)
        cv2.rectangle(canvas, (sx1, sy1), (sx2, sy2), (255, 255, 255), 1)

    if roi_rect is not None:
        rx, ry, rw, rh = roi_rect
        if rw > 0 and rh > 0:
            box_color = (0, 200, 255) if roi_selecting else (0, 255, 128)
            cv2.rectangle(canvas, (rx, ry), (rx + rw - 1, ry + rh - 1), box_color, 2)

    if info is not None:
        _draw_crosshair(canvas, info["x"], info["y"])

    return canvas


def _suggest_hsv_range(hsv_tuple: tuple[int, int, int]) -> tuple[list[int], list[int]]:
    """Suggest a loose +/- margin HSV range centered on a clicked pixel."""
    h_val, s_val, v_val = hsv_tuple
    lower = [max(0, h_val - 10), max(0, s_val - 40), max(0, v_val - 40)]
    upper = [min(179, h_val + 10), min(255, s_val + 40), min(255, v_val + 40)]
    return lower, upper


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display pixel coordinates and HSV values in the top-left corner based on mouse position."
    )
    parser.add_argument("image_pos", nargs="?", help="Path to input image")
    parser.add_argument("-i", "--image", dest="image_opt", type=str, help="Path to input image")
    parser.add_argument("--max-width", type=int, default=1280, help="Initial max window width")
    parser.add_argument("--max-height", type=int, default=800, help="Initial max window height")
    args = parser.parse_args(argv)
    args.image = args.image_opt or args.image_pos
    if not args.image:
        parser.error("Please provide an image path (e.g. --image raw_images/digits_10.jpeg).")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    frame = cv2.imread(args.image)
    if frame is None:
        print(f"Cannot read image: {args.image}", file=sys.stderr)
        sys.exit(1)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h_img, w_img = frame.shape[:2]

    state: dict = {
        "info": None,
        "clicked": None,
        "frozen": False,
        "roi_selecting": False,
        "roi_dragging": False,
        "roi_start": None,
        "roi_rect": None,
        "roi_stats": None,
        "dirty": True,
    }

    def _clamp_pt(px: int, py: int) -> tuple[int, int]:
        return max(0, min(w_img - 1, int(px))), max(0, min(h_img - 1, int(py)))

    def _make_rect(p1: tuple[int, int], p2: tuple[int, int]) -> tuple[int, int, int, int]:
        x1, x2 = sorted((p1[0], p2[0]))
        y1, y2 = sorted((p1[1], p2[1]))
        return (x1, y1, x2 - x1 + 1, y2 - y1 + 1)

    def on_mouse(event: int, x: int, y: int, _flags: int, _param) -> None:
        if state["roi_selecting"]:
            cx, cy = _clamp_pt(x, y)
            sampled = sample_pixel_info(frame, hsv, cx, cy)
            if sampled is not None:
                state["info"] = sampled
                state["dirty"] = True

            if event == cv2.EVENT_LBUTTONDOWN:
                state["roi_dragging"] = True
                state["roi_start"] = (cx, cy)
                state["roi_rect"] = (cx, cy, 1, 1)
                state["dirty"] = True
            elif event == cv2.EVENT_MOUSEMOVE and state["roi_dragging"]:
                state["roi_rect"] = _make_rect(state["roi_start"], (cx, cy))
                state["dirty"] = True
            elif event == cv2.EVENT_LBUTTONUP and state["roi_dragging"]:
                state["roi_dragging"] = False
                rect = _make_rect(state["roi_start"], (cx, cy))
                state["roi_rect"] = rect
                stats = compute_roi_hsv_stats(hsv, rect)
                state["roi_stats"] = stats
                state["roi_selecting"] = False
                state["dirty"] = True
                if stats is not None:
                    rx, ry, rw, rh = stats["rect"]
                    h_min, s_min, v_min = stats["min"]
                    h_max, s_max, v_max = stats["max"]
                    h_mean, s_mean, v_mean = stats["mean"]
                    print(
                        f"[ROI] rect=(x={rx}, y={ry}, w={rw}, h={rh}) pixels={stats['pixels']}\n"
                        f"  HSV Min : ({h_min}, {s_min}, {v_min})\n"
                        f"  HSV Max : ({h_max}, {s_max}, {v_max})\n"
                        f"  HSV Mean: ({h_mean:.2f}, {s_mean:.2f}, {v_mean:.2f})\n"
                        f"  Range   : --lower {h_min},{s_min},{v_min} --upper {h_max},{s_max},{v_max}"
                    )
            return

        if event == cv2.EVENT_MOUSEMOVE:
            if not state["frozen"]:
                sampled = sample_pixel_info(frame, hsv, x, y)
                if sampled is not None:
                    state["info"] = sampled
                    state["dirty"] = True
        elif event == cv2.EVENT_LBUTTONDOWN:
            sampled = sample_pixel_info(frame, hsv, x, y)
            if sampled is not None:
                state["info"] = sampled
                state["clicked"] = sampled
                state["dirty"] = True
                lower, upper = _suggest_hsv_range(sampled["hsv"])
                print(
                    f"[Click] pos=({sampled['x']}, {sampled['y']}) "
                    f"HSV={sampled['hsv']} BGR={sampled['bgr']} "
                    f"| suggest: --lower {lower[0]},{lower[1]},{lower[2]} "
                    f"--upper {upper[0]},{upper[1]},{upper[2]}"
                )

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    scale = min(1.0, args.max_width / max(1, w_img), args.max_height / max(1, h_img))
    cv2.resizeWindow(WIN_NAME, max(1, int(w_img * scale)), max(1, int(h_img * scale)))
    cv2.setMouseCallback(WIN_NAME, on_mouse)

    print(
        f"Inspecting {args.image} ({w_img}x{h_img}). "
        "Move mouse to inspect, click to print, press 'r' to drag ROI, ESC/q to quit."
    )

    while True:
        if state["dirty"]:
            display = render_pixel_overlay(
                frame,
                state["info"],
                clicked_info=state["clicked"],
                frozen=state["frozen"],
                roi_selecting=state["roi_selecting"],
                roi_rect=state["roi_rect"],
                roi_stats=state["roi_stats"],
            )
            cv2.imshow(WIN_NAME, display)
            state["dirty"] = False

        key = cv2.waitKey(20) & 0xFF
        if key in (27, ord("q")):
            break
        elif key == ord("r"):
            state["roi_selecting"] = not state["roi_selecting"]
            state["roi_dragging"] = False
            if state["roi_selecting"]:
                print("[ROI] Drag a rectangle on the image with the left mouse button...")
            else:
                print("[ROI] Cancelled ROI selection.")
            state["dirty"] = True
        elif key == ord(" "):
            state["frozen"] = not state["frozen"]
            state["dirty"] = True
        elif key == ord("c"):
            state["clicked"] = None
            state["roi_rect"] = None
            state["roi_stats"] = None
            state["dirty"] = True

        if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
