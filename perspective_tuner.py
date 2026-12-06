#!/usr/bin/env python3
"""Interactive perspective rectification tool to turn foreshortened (近大远小) images
into uniform bird's-eye / orthographic-like views.

Features:
  1. UI Trackbars to tune trapezoid source region (Top Width, Bot Width, Top Y, Bot Y,
     H Shift, Skew) and output geometry (Out Scale, Aspect Ratio, Grid overlay).
  2. Direct mouse dragging of the 4 corner handles (TL/TR/BR/BL) on the source window.
  3. Uniform square grid overlay on the warped output to judge scale uniformity visually.
  4. On-screen clickable UI buttons + hotkeys:
       - Save (s)        : Save warped image to current target path
       - Save As... (a)  : Open file dialog to choose custom save path/filename
       - Print (p)       : Print SRC_PTS / DST_PTS / HOMOGRAPHY_MATRIX
       - Reset (r)       : Reset corners to slider geometry
       - Quit (ESC / q)  : Exit

Usage examples:
  uv run python perspective_tuner.py raw_images/digits_10.jpeg
  uv run python perspective_tuner.py --image raw_images/digits_10.jpeg
  uv run python perspective_tuner.py --camera 4
"""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.fonts.warning=false"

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

WIN_SRC = "Source & Controls (Drag corners | ESC/q=quit)"
WIN_DST = "Uniform Perspective Output (Click buttons or press s/a/p/r)"
CORNER_NAMES = ("TL", "TR", "BR", "BL")
TOOLBAR_HEIGHT = 42


def parse_camera_src(val: str) -> int | str:
    val = str(val).strip()
    return int(val) if val.isdigit() else val


def ensure_image_extension(path: Path, default_ext: str = ".png") -> Path:
    """Append default_ext if the user omitted a file extension."""
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
        return path
    return path.with_suffix(default_ext)


def choose_save_path_dialog(default_path: Path, title: str = "Save Perspective Image As") -> Path | None:
    """Open a native Save-As file dialog without blocking or clashing with OpenCV Qt loop."""
    initial = str(default_path.resolve())
    if shutil.which("zenity"):
        cmd = [
            "zenity",
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            f"--title={title}",
            f"--filename={initial}",
            "--file-filter=Image files (*.png *.jpg *.jpeg *.bmp) | *.png *.jpg *.jpeg *.bmp",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return ensure_image_extension(Path(res.stdout.strip()))
        return None

    # Fallback: run tkinter filedialog in an isolated subprocess so it cannot conflict with Qt5
    tk_script = (
        "import sys, tkinter as tk; from tkinter import filedialog; "
        "r=tk.Tk(); r.withdraw(); "
        "p=filedialog.asksaveasfilename(title=sys.argv[1], initialdir=sys.argv[2], "
        "initialfile=sys.argv[3], defaultextension='.png', "
        "filetypes=[('PNG', '*.png'), ('JPEG', '*.jpg *.jpeg'), ('All', '*.*')]); "
        "print(p or '')"
    )
    res = subprocess.run(
        [sys.executable, "-c", tk_script, title, str(default_path.resolve().parent), default_path.name],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode == 0 and res.stdout.strip():
        return ensure_image_extension(Path(res.stdout.strip()))
    return None


def compute_src_quad(
    width: int,
    height: int,
    top_w_pct: float = 48.0,
    bot_w_pct: float = 96.0,
    top_y_pct: float = 20.0,
    bot_y_pct: float = 95.0,
    h_shift_pct: float = 50.0,
    skew_pct: float = 50.0,
) -> np.ndarray:
    """Compute 4 source trapezoid points [TL, TR, BR, BL] from intuitive percentage params."""
    y_top = height * (top_y_pct / 100.0)
    y_bot = max(y_top + 10.0, height * (bot_y_pct / 100.0))

    cx_top = width * (h_shift_pct / 100.0)
    cx_bot = width * 0.5

    half_top = max(5.0, 0.5 * width * (top_w_pct / 100.0))
    half_bot = max(5.0, 0.5 * width * (bot_w_pct / 100.0))

    tilt = height * ((skew_pct - 50.0) / 100.0) * 0.30

    return np.array(
        [
            [cx_top - half_top, y_top + tilt],
            [cx_top + half_top, y_top - tilt],
            [cx_bot + half_bot, y_bot],
            [cx_bot - half_bot, y_bot],
        ],
        dtype=np.float32,
    )


def compute_dst_quad(
    out_width: int,
    out_height: int,
    out_scale_pct: float = 85.0,
    aspect_pct: float = 100.0,
) -> np.ndarray:
    """Compute centered uniform destination rectangle [TL, TR, BR, BL]."""
    scale = max(0.10, out_scale_pct / 100.0)
    aspect = max(0.20, aspect_pct / 100.0)

    rect_w = out_width * scale
    rect_h = out_height * scale * aspect

    cx = out_width * 0.5
    cy = out_height * 0.5
    x1, x2 = cx - rect_w * 0.5, cx + rect_w * 0.5
    y1, y2 = cy - rect_h * 0.5, cy + rect_h * 0.5

    return np.array(
        [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
        dtype=np.float32,
    )


def warp_perspective_image(
    frame: np.ndarray,
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    out_size: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute homography and warp frame into a uniform perspective view."""
    h, w = frame.shape[:2]
    target_size = out_size if out_size is not None else (w, h)
    matrix = cv2.getPerspectiveTransform(
        np.asarray(src_pts, dtype=np.float32),
        np.asarray(dst_pts, dtype=np.float32),
    )
    warped = cv2.warpPerspective(
        frame,
        matrix,
        target_size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(24, 24, 24),
    )
    return warped, matrix


def save_warped_image(path: Path, warped: np.ndarray) -> Path:
    """Save clean warped image to disk (creating parent directories if needed)."""
    target = ensure_image_extension(Path(path))
    target.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(target), warped):
        raise IOError(f"Failed to write image: {target}")
    return target


def draw_source_overlay(
    frame: np.ndarray,
    src_pts: np.ndarray,
    active_idx: int | None,
    mode_label: str,
) -> np.ndarray:
    """Draw source trapezoid and corner handles onto a copy of frame."""
    vis = frame.copy()
    poly = np.round(src_pts).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis, [poly], isClosed=True, color=(0, 255, 255), thickness=2)

    top_mid = ((src_pts[0] + src_pts[1]) * 0.5).astype(int)
    bot_mid = ((src_pts[2] + src_pts[3]) * 0.5).astype(int)
    cv2.line(vis, tuple(top_mid), tuple(bot_mid), (255, 180, 0), 1)

    for i, (pt, name) in enumerate(zip(src_pts, CORNER_NAMES)):
        px, py = int(round(pt[0])), int(round(pt[1]))
        is_sel = i == active_idx
        color = (0, 0, 255) if is_sel else (0, 255, 0)
        cv2.circle(vis, (px, py), 8 if is_sel else 6, color, -1)
        cv2.circle(vis, (px, py), 9 if is_sel else 7, (255, 255, 255), 1)
        cv2.putText(vis, name, (px + 10, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    cv2.putText(vis, f"Mode: {mode_label} | Drag corners or adjust sliders",
                (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return vis


def draw_uniform_grid(image: np.ndarray, dst_pts: np.ndarray, grid_step: int) -> np.ndarray:
    """Draw reference square grid and target rectangle onto warped output."""
    vis = image.copy()
    h, w = vis.shape[:2]
    if grid_step >= 10:
        for gx in range(grid_step, w, grid_step):
            cv2.line(vis, (gx, 0), (gx, h), (70, 110, 70), 1)
        for gy in range(grid_step, h, grid_step):
            cv2.line(vis, (0, gy), (w, gy), (70, 110, 70), 1)

    rect = np.round(dst_pts).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(vis, [rect], isClosed=True, color=(0, 220, 255), thickness=1)
    return vis


def render_dst_with_toolbar(
    dst_vis: np.ndarray,
    toast_text: str = "",
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Append a clickable UI button bar below dst_vis and return (canvas, hitboxes)."""
    h, w = dst_vis.shape[:2]
    bar = np.full((TOOLBAR_HEIGHT, w, 3), (36, 41, 49), dtype=np.uint8)
    cv2.line(bar, (0, 0), (w, 0), (80, 90, 105), 1)

    buttons = [
        ("save", "Save (s)", (52, 120, 62)),
        ("save_as", "Save As... (a)", (175, 110, 35)),
        ("print", "Matrix (p)", (90, 90, 95)),
        ("reset", "Reset (r)", (70, 70, 145)),
    ]
    hitboxes: dict[str, tuple[int, int, int, int]] = {}

    pad_x = 8
    gap = 8
    y1, y2 = 6, TOOLBAR_HEIGHT - 6
    btn_w = max(80, min(145, (w - pad_x * 2 - gap * (len(buttons) - 1)) // len(buttons)))
    x = pad_x
    for action, label, bg in buttons:
        x2 = min(w - 4, x + btn_w)
        cv2.rectangle(bar, (x, y1), (x2, y2), bg, -1)
        cv2.rectangle(bar, (x, y1), (x2, y2), (190, 200, 210), 1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        tx = x + max(4, (x2 - x - tw) // 2)
        ty = y1 + (y2 - y1 + th) // 2
        cv2.putText(bar, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        hitboxes[action] = (x, h + y1, x2, h + y2)
        x = x2 + gap

    canvas = np.vstack([dst_vis, bar])
    if toast_text:
        cv2.rectangle(canvas, (8, 8), (min(w - 8, 16 + len(toast_text) * 9), 34), (20, 90, 40), -1)
        cv2.putText(canvas, toast_text, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
    return canvas, hitboxes


def format_transform_summary(src_pts: np.ndarray, dst_pts: np.ndarray, matrix: np.ndarray) -> str:
    """Format reproducible NumPy points and homography matrix for terminal output."""
    src_list = [[round(float(x), 2), round(float(y), 2)] for x, y in src_pts]
    dst_list = [[round(float(x), 2), round(float(y), 2)] for x, y in dst_pts]
    mat_rows = [[round(float(v), 6) for v in row] for row in matrix]
    lines = [
        "",
        "=== Perspective Transform Parameters ===",
        f"SRC_PTS = np.float32({src_list})",
        f"DST_PTS = np.float32({dst_list})",
        "H = cv2.getPerspectiveTransform(SRC_PTS, DST_PTS)",
        f"HOMOGRAPHY_MATRIX = np.float64({mat_rows})",
        "========================================",
        "",
    ]
    return "\n".join(lines)


def _nothing(_x: int) -> None:
    pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive UI to rectify foreshortened (近大远小) images into uniform views."
    )
    parser.add_argument("positional_image", nargs="?", default=None,
                        help="Optional path to an image file")
    parser.add_argument("--image", type=str, default=None,
                        help="Path to input image file")
    parser.add_argument("--camera", type=str, default=None,
                        help="Live camera index or device path (used when no image is given)")
    parser.add_argument("--width", type=int, default=640, help="Camera width (default 640)")
    parser.add_argument("--height", type=int, default=480, help="Camera height (default 480)")
    parser.add_argument("--out-width", type=int, default=0,
                        help="Output warped width (0=same as input)")
    parser.add_argument("--out-height", type=int, default=0,
                        help="Output warped height (0=same as input)")
    parser.add_argument("--save", type=str, default=None,
                        help="Output image path for 's' key or --no-gui mode")
    parser.add_argument("--no-gui", action="store_true",
                        help="Run headlessly, save warped image (if --save set), and print matrix")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    image_path = args.image or args.positional_image

    cap = None
    static_frame = None
    default_save_path = Path("perspective_warped.png")

    if image_path:
        static_frame = cv2.imread(image_path)
        if static_frame is None:
            print(f"[ERROR] Cannot read image: {image_path}", file=sys.stderr)
            return 1
        p = Path(image_path)
        default_save_path = p.with_name(f"{p.stem}_warped.png")
    elif args.camera is not None:
        cam_src = parse_camera_src(args.camera)
        cap = cv2.VideoCapture(cam_src)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open camera: {cam_src}", file=sys.stderr)
            return 1
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    else:
        print("[ERROR] Please specify an image (--image <path>) or camera (--camera <idx/dev>).",
              file=sys.stderr)
        return 1

    save_path = Path(args.save) if args.save else default_save_path

    if static_frame is not None:
        in_h, in_w = static_frame.shape[:2]
    else:
        ret, probe = cap.read()
        if not ret or probe is None:
            print("[ERROR] Failed to read initial frame from camera.", file=sys.stderr)
            cap.release()
            return 1
        in_h, in_w = probe.shape[:2]

    out_w = args.out_width if args.out_width > 0 else in_w
    out_h = args.out_height if args.out_height > 0 else in_h

    if args.no_gui:
        frame = static_frame if static_frame is not None else probe
        if cap is not None:
            cap.release()
        src_pts = compute_src_quad(in_w, in_h)
        dst_pts = compute_dst_quad(out_w, out_h)
        warped, matrix = warp_perspective_image(frame, src_pts, dst_pts, (out_w, out_h))
        if args.save:
            saved = save_warped_image(save_path, warped)
            print(f"Saved warped image -> {saved}")
        print(format_transform_summary(src_pts, dst_pts, matrix))
        return 0

    cv2.namedWindow(WIN_SRC, cv2.WINDOW_NORMAL)
    cv2.namedWindow(WIN_DST, cv2.WINDOW_NORMAL)

    cv2.createTrackbar("Top Width %", WIN_SRC, 48, 100, _nothing)
    cv2.createTrackbar("Bot Width %", WIN_SRC, 96, 100, _nothing)
    cv2.createTrackbar("Top Y %", WIN_SRC, 20, 90, _nothing)
    cv2.createTrackbar("Bot Y %", WIN_SRC, 95, 100, _nothing)
    cv2.createTrackbar("H Shift %", WIN_SRC, 50, 100, _nothing)
    cv2.createTrackbar("Skew %", WIN_SRC, 50, 100, _nothing)
    cv2.createTrackbar("Out Scale %", WIN_SRC, 85, 150, _nothing)
    cv2.createTrackbar("Dst Aspect %", WIN_SRC, 100, 250, _nothing)
    cv2.createTrackbar("Grid px", WIN_SRC, 60, 200, _nothing)

    mouse_state = {
        "manual": False,
        "dragging": None,
        "pts": compute_src_quad(in_w, in_h),
    }
    ui_state: dict[str, object] = {
        "hitboxes": {},
        "pending_action": None,
        "toast": "",
        "toast_until": 0.0,
    }

    def on_src_mouse(event: int, x: int, y: int, _flags: int, _userdata) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            dists = np.linalg.norm(mouse_state["pts"] - np.array([x, y], dtype=np.float32), axis=1)
            nearest = int(np.argmin(dists))
            if dists[nearest] <= 24.0:
                mouse_state["dragging"] = nearest
                mouse_state["manual"] = True
        elif event == cv2.EVENT_MOUSEMOVE and mouse_state["dragging"] is not None:
            idx = mouse_state["dragging"]
            mouse_state["pts"][idx] = [float(np.clip(x, 0, in_w - 1)), float(np.clip(y, 0, in_h - 1))]
        elif event == cv2.EVENT_LBUTTONUP:
            mouse_state["dragging"] = None

    def on_dst_mouse(event: int, x: int, y: int, _flags: int, _userdata) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for action, (x1, y1, x2, y2) in ui_state["hitboxes"].items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                ui_state["pending_action"] = action
                break

    cv2.setMouseCallback(WIN_SRC, on_src_mouse)
    cv2.setMouseCallback(WIN_DST, on_dst_mouse)

    last_slider_vals = None
    print("Perspective Uniformity Tuner started.")
    print("  Drag TL/TR/BR/BL handles OR adjust sliders.")
    print("  Buttons / Keys: s=Save | a=Save As... | p=Print matrix | r=Reset | ESC/q=Quit")

    try:
        while True:
            if static_frame is not None:
                frame = static_frame
            else:
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.01)
                    continue

            top_w = max(5, cv2.getTrackbarPos("Top Width %", WIN_SRC))
            bot_w = max(5, cv2.getTrackbarPos("Bot Width %", WIN_SRC))
            top_y = cv2.getTrackbarPos("Top Y %", WIN_SRC)
            bot_y = max(top_y + 5, cv2.getTrackbarPos("Bot Y %", WIN_SRC))
            h_shift = cv2.getTrackbarPos("H Shift %", WIN_SRC)
            skew = cv2.getTrackbarPos("Skew %", WIN_SRC)
            out_scale = max(10, cv2.getTrackbarPos("Out Scale %", WIN_SRC))
            dst_aspect = max(20, cv2.getTrackbarPos("Dst Aspect %", WIN_SRC))
            grid_px = cv2.getTrackbarPos("Grid px", WIN_SRC)

            slider_vals = (top_w, bot_w, top_y, bot_y, h_shift, skew)
            if last_slider_vals is not None and slider_vals != last_slider_vals:
                mouse_state["manual"] = False
            last_slider_vals = slider_vals

            if not mouse_state["manual"]:
                mouse_state["pts"] = compute_src_quad(
                    in_w, in_h,
                    top_w_pct=top_w,
                    bot_w_pct=bot_w,
                    top_y_pct=top_y,
                    bot_y_pct=bot_y,
                    h_shift_pct=h_shift,
                    skew_pct=skew,
                )

            src_pts = mouse_state["pts"]
            dst_pts = compute_dst_quad(out_w, out_h, out_scale_pct=out_scale, aspect_pct=dst_aspect)
            warped, matrix = warp_perspective_image(frame, src_pts, dst_pts, (out_w, out_h))

            mode_label = "Mouse 4-Pt" if mouse_state["manual"] else "Sliders"
            src_vis = draw_source_overlay(frame, src_pts, mouse_state["dragging"], mode_label)
            dst_vis = draw_uniform_grid(warped, dst_pts, grid_px)
            toast = ui_state["toast"] if time.time() < ui_state["toast_until"] else ""
            dst_canvas, hitboxes = render_dst_with_toolbar(dst_vis, toast_text=toast)
            ui_state["hitboxes"] = hitboxes

            cv2.imshow(WIN_SRC, src_vis)
            cv2.imshow(WIN_DST, dst_canvas)

            key = cv2.waitKey(15) & 0xFF
            action = ui_state["pending_action"]
            ui_state["pending_action"] = None

            if key in (27, ord("q")):
                break
            elif key == ord("r") or action == "reset":
                mouse_state["manual"] = False
                ui_state["toast"] = "Reset to slider trapezoid"
                ui_state["toast_until"] = time.time() + 1.5
                print("[Reset] Returned to slider-controlled symmetric trapezoid.")
            elif key == ord("p") or action == "print":
                print(format_transform_summary(src_pts, dst_pts, matrix))
            elif key == ord("s") or action == "save":
                saved = save_warped_image(save_path, warped)
                ui_state["toast"] = f"Saved: {saved.name}"
                ui_state["toast_until"] = time.time() + 2.5
                print(f"[Saved] Warped image -> {saved}")
                print(format_transform_summary(src_pts, dst_pts, matrix))
            elif key == ord("a") or action == "save_as":
                chosen = choose_save_path_dialog(save_path, title="另存为透视校正图片")
                if chosen is not None:
                    save_path = chosen
                    saved = save_warped_image(save_path, warped)
                    ui_state["toast"] = f"Saved As: {saved.name}"
                    ui_state["toast_until"] = time.time() + 2.5
                    print(f"[Saved As] Warped image -> {saved}")
                    print(format_transform_summary(src_pts, dst_pts, matrix))
    finally:
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
