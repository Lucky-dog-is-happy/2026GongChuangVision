#!/usr/bin/env python3
"""Generate and compare two binary masks from custom HSV parameters:
1. Pure HSV threshold binary mask (`cv2.inRange`)
2. HSV + existing `upper_machine` block recognition logic binary mask

Usage examples:
  # Static image: pass explicit HSV lower/upper bounds
  uv run python block_mask_viewer.py --image raw_images/digits_10.jpeg --lower 17,75,70 --upper 38,255,255

  # Static image: save both masks headlessly
  uv run python block_mask_viewer.py -i raw_images/digits_10.jpeg \\
      --h-min 46 --h-max 78 --s-min 55 --s-max 255 --v-min 35 --v-max 255 \\
      --save-dir mask_output --no-gui

  # Live camera: use --camera (index or /dev/video*) or omit --image to use config.yaml block_camera
  uv run python block_mask_viewer.py --camera 0 --lower 17,75,70 --upper 38,255,255
  uv run python block_mask_viewer.py --camera /dev/video0 --preset blue --logic blue
"""

import argparse
import os
from pathlib import Path
import re
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.fonts.warning=false")

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from upper_machine.config import COLOR_HSV, BlockInfo
from upper_machine.detection import extract_block_masks_with_hsv
from upper_machine.display import draw_blocks
from upper_machine.yaml_config import load_yaml_file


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

WIN_COMPARE = "HSV vs Upper Machine Block Logic Masks (Space=pause, s=save, p=print, ESC/q=quit)"
WIN_HSV_MASK = "1. Pure HSV Mask"
WIN_LOGIC_MASK = "2. HSV + Upper Machine Logic Mask"
WIN_DETECT = "3. Original + Detected Blocks"


def parse_camera_src(val: str | int) -> int | str:
    """Convert numeric camera string (e.g. '0') to int, keeping '/dev/video*' as str."""
    if isinstance(val, int):
        return val
    text = str(val).strip()
    return int(text) if text.isdigit() else text


def parse_hsv_triplet(text: str) -> np.ndarray:
    """Parse an HSV triplet string like `'17,75,70'`, `'17 75 70'`, or `'[17, 75, 70]'`."""
    cleaned = text.strip().strip("[]()")
    parts = [p for p in re.split(r"[\s,]+", cleaned) if p]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 integers for HSV triplet, got: {text!r}")
    vals = [int(p) for p in parts]
    h_val, s_val, v_val = vals
    if not (0 <= h_val <= 180 and 0 <= s_val <= 255 and 0 <= v_val <= 255):
        raise ValueError(f"HSV values out of range (H:0..180, S/V:0..255): {vals}")
    return np.array(vals, dtype=np.uint8)


def parse_target_colors(text: str | None) -> set[int] | None:
    """Parse comma-separated target color IDs (e.g. `'1,3,5'`)."""
    if not text:
        return None
    parts = [p for p in re.split(r"[\s,]+", text.strip()) if p]
    return {int(p) for p in parts}


def load_block_defaults(config_path: str | None) -> dict:
    """Load `block` and `camera` section defaults from `config.yaml` if present."""
    defaults = {
        "min_radius": 20,
        "max_radius": 150,
        "min_fill_ratio": 0.54,
        "min_circularity": 0.55,
        "min_aspect_ratio": 0.60,
        "camera": "0",
        "width": 640,
        "height": 480,
        "flip_h": False,
        "flip_v": False,
    }
    path = Path(config_path) if config_path else (Path("config.yaml") if Path("config.yaml").is_file() else ROOT_DIR / "config.yaml")
    if not path.is_file():
        return defaults
    cfg = load_yaml_file(path)
    if not isinstance(cfg, dict):
        return defaults
    block_cfg = cfg.get("block", {})
    if isinstance(block_cfg, dict):
        defaults["min_radius"] = int(block_cfg.get("min_radius", defaults["min_radius"]))
        defaults["max_radius"] = int(block_cfg.get("max_radius", defaults["max_radius"]))
        defaults["min_fill_ratio"] = float(block_cfg.get("min_fill", defaults["min_fill_ratio"]))
        defaults["min_circularity"] = float(block_cfg.get("min_circularity", defaults["min_circularity"]))
        defaults["min_aspect_ratio"] = float(block_cfg.get("min_aspect", defaults["min_aspect_ratio"]))
    cam_cfg = cfg.get("camera", {})
    if isinstance(cam_cfg, dict):
        defaults["camera"] = str(cam_cfg.get("block_camera", defaults["camera"]))
        defaults["width"] = int(cam_cfg.get("width", defaults["width"]))
        defaults["height"] = int(cam_cfg.get("height", defaults["height"]))
        defaults["flip_h"] = bool(cam_cfg.get("flip_h", defaults["flip_h"]))
        defaults["flip_v"] = bool(cam_cfg.get("flip_v", defaults["flip_v"]))
    return defaults


def apply_frame_flips(frame: np.ndarray, flip_h: bool = False, flip_v: bool = False) -> np.ndarray:
    """Apply optional horizontal/vertical flip matching upper_machine camera options."""
    if flip_h and flip_v:
        return cv2.flip(frame, -1)
    if flip_h:
        return cv2.flip(frame, 1)
    if flip_v:
        return cv2.flip(frame, 0)
    return frame


def resolve_hsv_and_logic(args: argparse.Namespace) -> dict:
    """Resolve primary/secondary HSV bounds, color name, and logic mode from CLI args."""
    has_triplet = args.lower is not None or args.upper is not None
    has_component = any(
        getattr(args, attr) is not None
        for attr in ("h_min", "h_max", "s_min", "s_max", "v_min", "v_max")
    )

    if args.preset is None and not has_triplet and not has_component:
        raise ValueError(
            "Please pass HSV bounds via --lower/--upper, --h-min/--h-max/--s-min/--s-max/--v-min/--v-max, or --preset."
        )
    if (args.lower is None) != (args.upper is None):
        raise ValueError("--lower and --upper must be provided together.")
    if (args.lower2 is None) != (args.upper2 is None):
        raise ValueError("--lower2 and --upper2 must be provided together.")

    lower2 = None
    upper2 = None
    if args.preset is not None:
        preset_cfg = COLOR_HSV[args.preset]
        lower = preset_cfg["lower"].astype(np.uint8).copy()
        upper = preset_cfg["upper"].astype(np.uint8).copy()
        color_name = args.preset
        if args.preset == "red":
            lower2 = COLOR_HSV["red2"]["lower"].astype(np.uint8).copy()
            upper2 = COLOR_HSV["red2"]["upper"].astype(np.uint8).copy()
    else:
        lower = np.array([0, 0, 0], dtype=np.uint8)
        upper = np.array([179, 255, 255], dtype=np.uint8)
        color_name = "custom"

    if args.lower is not None and args.upper is not None:
        lower = parse_hsv_triplet(args.lower)
        upper = parse_hsv_triplet(args.upper)
    if args.lower2 is not None and args.upper2 is not None:
        lower2 = parse_hsv_triplet(args.lower2)
        upper2 = parse_hsv_triplet(args.upper2)

    overrides = [
        ("h_min", lower, 0, 180),
        ("s_min", lower, 1, 255),
        ("v_min", lower, 2, 255),
        ("h_max", upper, 0, 180),
        ("s_max", upper, 1, 255),
        ("v_max", upper, 2, 255),
    ]
    for attr, arr, idx, max_val in overrides:
        val = getattr(args, attr)
        if val is not None:
            if not (0 <= val <= max_val):
                raise ValueError(f"--{attr.replace('_', '-')} must be within 0..{max_val}, got {val}")
            arr[idx] = val

    if np.any(lower > upper):
        raise ValueError(f"HSV lower bound {lower.tolist()} exceeds upper bound {upper.tolist()}")
    if lower2 is not None and upper2 is not None and np.any(lower2 > upper2):
        raise ValueError(f"HSV lower2 bound {lower2.tolist()} exceeds upper2 bound {upper2.tolist()}")

    if args.logic == "auto":
        if args.preset == "black":
            logic_mode = "black"
        elif args.preset in ("blue", "sky-blue"):
            logic_mode = "blue"
        else:
            logic_mode = "standard"
    else:
        logic_mode = args.logic

    return {
        "lower": lower,
        "upper": upper,
        "lower2": lower2,
        "upper2": upper2,
        "color_name": color_name,
        "logic_mode": logic_mode,
    }


def _annotate_panel(panel: np.ndarray, title: str, subtitle: str = "") -> np.ndarray:
    """Draw a dark header banner on a panel image."""
    out = panel.copy()
    w_img = out.shape[1]
    banner_h = 46 if subtitle else 28
    overlay = np.full((banner_h, w_img, 3), (24, 24, 24), dtype=np.uint8)
    roi = out[0:banner_h, 0:w_img]
    cv2.addWeighted(overlay, 0.75, roi, 0.25, 0.0, dst=roi)
    cv2.putText(out, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(out, subtitle, (8, 39), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    return out


def build_comparison_grid(
    frame: np.ndarray,
    hsv_mask: np.ndarray,
    logic_mask: np.ndarray,
    blocks: list[BlockInfo],
    lower: np.ndarray,
    upper: np.ndarray,
    logic_mode: str,
) -> np.ndarray:
    """Build a 2x2 visual comparison image: Detection | Pure HSV | Logic Mask | Logic Applied."""
    total_px = max(1, hsv_mask.size)
    hsv_px = int(np.count_nonzero(hsv_mask))
    logic_px = int(np.count_nonzero(logic_mask))

    detect_vis = frame.copy()
    draw_blocks(detect_vis, blocks)
    p_tl = _annotate_panel(
        detect_vis,
        f"Original + Blocks ({len(blocks)})",
        f"logic={logic_mode} | HSV={lower.tolist()}..{upper.tolist()}",
    )

    hsv_bgr = cv2.cvtColor(hsv_mask, cv2.COLOR_GRAY2BGR)
    p_tr = _annotate_panel(
        hsv_bgr,
        "1. Pure HSV Mask",
        f"white={hsv_px} px ({hsv_px * 100.0 / total_px:.2f}%)",
    )

    logic_bgr = cv2.cvtColor(logic_mask, cv2.COLOR_GRAY2BGR)
    p_bl = _annotate_panel(
        logic_bgr,
        "2. HSV + Upper Machine Logic Mask",
        f"white={logic_px} px ({logic_px * 100.0 / total_px:.2f}%)",
    )

    applied = cv2.bitwise_and(frame, frame, mask=logic_mask)
    p_br = _annotate_panel(
        applied,
        "Logic Mask Applied (BGR)",
        f"kept blocks={len(blocks)}",
    )

    top = np.hstack([p_tl, p_tr])
    bot = np.hstack([p_bl, p_br])
    return np.vstack([top, bot])


def save_outputs(
    image_path: str,
    hsv_mask: np.ndarray,
    logic_mask: np.ndarray,
    compare_img: np.ndarray,
    save_dir: str | None = None,
    save_hsv: str | None = None,
    save_logic: str | None = None,
    save_compare: str | None = None,
) -> list[Path]:
    """Write requested mask/comparison outputs to disk and return saved paths."""
    stem = Path(image_path).stem
    saved: list[Path] = []

    if save_dir:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        save_hsv = save_hsv or str(out_dir / f"{stem}_hsv_mask.png")
        save_logic = save_logic or str(out_dir / f"{stem}_logic_mask.png")
        save_compare = save_compare or str(out_dir / f"{stem}_compare.png")

    for target_path, img in (
        (save_hsv, hsv_mask),
        (save_logic, logic_mask),
        (save_compare, compare_img),
    ):
        if target_path:
            p = Path(target_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(p), img):
                raise OSError(f"Failed to write image: {p}")
            saved.append(p)

    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate pure HSV binary mask and HSV + upper_machine block-logic binary mask."
    )
    parser.add_argument("image_pos", nargs="?", help="Path to input image")
    parser.add_argument("-i", "--image", dest="image_opt", type=str, help="Path to input image")
    parser.add_argument(
        "-c", "--camera",
        type=str,
        default=None,
        help="Camera index (e.g. 0) or device path (e.g. /dev/video0). Defaults to config.yaml block_camera if --image is omitted.",
    )
    parser.add_argument("--width", type=int, default=None, help="Camera capture width (default from config.yaml or 640)")
    parser.add_argument("--height", type=int, default=None, help="Camera capture height (default from config.yaml or 480)")
    parser.add_argument("--flip-h", action="store_true", default=None, help="Flip camera frame horizontally")
    parser.add_argument("--flip-v", action="store_true", default=None, help="Flip camera frame vertically")
    parser.add_argument("--print-interval", type=float, default=1.0, help="Seconds between periodic stats logs in camera mode (0=off)")

    parser.add_argument(
        "--preset",
        choices=["red", "yellow", "green", "blue", "sky-blue", "black"],
        default=None,
        help="Optional color preset from upper_machine.config.COLOR_HSV",
    )
    parser.add_argument("--lower", type=str, default=None, help="Primary HSV lower bound, e.g. '17,75,70'")
    parser.add_argument("--upper", type=str, default=None, help="Primary HSV upper bound, e.g. '38,255,255'")
    parser.add_argument("--lower2", type=str, default=None, help="Optional secondary HSV lower bound")
    parser.add_argument("--upper2", type=str, default=None, help="Optional secondary HSV upper bound")
    parser.add_argument("--h-min", type=int, default=None, help="Override H min (0..180)")
    parser.add_argument("--h-max", type=int, default=None, help="Override H max (0..180)")
    parser.add_argument("--s-min", type=int, default=None, help="Override S min (0..255)")
    parser.add_argument("--s-max", type=int, default=None, help="Override S max (0..255)")
    parser.add_argument("--v-min", type=int, default=None, help="Override V min (0..255)")
    parser.add_argument("--v-max", type=int, default=None, help="Override V max (0..255)")

    parser.add_argument(
        "--logic",
        choices=["auto", "standard", "blue", "black"],
        default="auto",
        help="upper_machine block filtering branch (default: auto)",
    )
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config path (default: config.yaml)")
    parser.add_argument("--min-radius", type=int, default=None, help="Minimum enclosing circle radius (px)")
    parser.add_argument("--max-radius", type=int, default=None, help="Maximum enclosing circle radius (px)")
    parser.add_argument("--min-fill", type=float, default=None, help="Minimum circle fill ratio (0..1)")
    parser.add_argument("--min-circularity", type=float, default=None, help="Minimum contour circularity (0..1)")
    parser.add_argument("--min-aspect", type=float, default=None, help="Minimum bounding-box aspect ratio (0..1)")
    parser.add_argument("--kernel", type=int, default=5, help="Morphology ellipse kernel size (default: 5)")
    parser.add_argument("--no-cutoff", action="store_true", help="Disable BLACK_VEHICLE_CUTOFF_Y in black logic")
    parser.add_argument("--max-cy", type=float, default=None, help="Optional max center Y filter override")
    parser.add_argument("--target-colors", type=str, default=None, help="Optional task-code color IDs, e.g. '1,3,5'")

    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save both masks and comparison PNG")
    parser.add_argument("--save-hsv", type=str, default=None, help="Path to save pure HSV binary mask PNG")
    parser.add_argument("--save-logic", type=str, default=None, help="Path to save HSV + logic binary mask PNG")
    parser.add_argument("--save-compare", type=str, default=None, help="Path to save 2x2 comparison PNG")
    parser.add_argument("--no-gui", action="store_true", help="Run headlessly without opening OpenCV windows")
    parser.add_argument("--separate-windows", action="store_true", help="Also open separate mask/detection windows")
    parser.add_argument("--max-width", type=int, default=1440, help="Initial max comparison window width")
    parser.add_argument("--max-height", type=int, default=900, help="Initial max comparison window height")

    args = parser.parse_args(argv)
    args.image = args.image_opt or args.image_pos
    if args.image and args.camera is not None:
        parser.error("Use either --image or --camera, not both.")
    return args


def _evaluate_frame(
    frame: np.ndarray,
    resolved: dict,
    *,
    target_colors: set[int] | None,
    min_radius: int,
    max_radius: int,
    min_fill: float,
    min_circ: float,
    min_aspect: float,
    kernel_size: int,
    use_black_cutoff: bool,
    max_cy: float | None,
) -> tuple[np.ndarray, np.ndarray, list[BlockInfo], np.ndarray]:
    """Compute pure HSV mask, logic mask, detected blocks, and 2x2 comparison grid for a BGR frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hsv_mask, logic_mask, blocks = extract_block_masks_with_hsv(
        hsv,
        resolved["lower"],
        resolved["upper"],
        lower2=resolved["lower2"],
        upper2=resolved["upper2"],
        frame=frame,
        logic_mode=resolved["logic_mode"],
        color_name=resolved["color_name"],
        target_colors=target_colors,
        min_radius=min_radius,
        max_radius=max_radius,
        min_fill_ratio=min_fill,
        min_circularity=min_circ,
        min_aspect_ratio=min_aspect,
        kernel_size=(kernel_size, kernel_size),
        use_black_cutoff=use_black_cutoff,
        max_cy=max_cy,
    )
    compare_img = build_comparison_grid(
        frame,
        hsv_mask,
        logic_mask,
        blocks,
        resolved["lower"],
        resolved["upper"],
        resolved["logic_mode"],
    )
    return hsv_mask, logic_mask, blocks, compare_img


def _print_frame_stats(
    hsv_mask: np.ndarray,
    logic_mask: np.ndarray,
    blocks: list[BlockInfo],
    *,
    prefix: str = "",
) -> None:
    """Print mask pixel statistics and detected block details."""
    total_px = max(1, hsv_mask.size)
    hsv_px = int(np.count_nonzero(hsv_mask))
    logic_px = int(np.count_nonzero(logic_mask))
    head = f"{prefix} " if prefix else ""
    print(f"{head}1. Pure HSV Mask       : {hsv_px} px ({hsv_px * 100.0 / total_px:.2f}%)")
    print(f"{head}2. HSV + Block Logic   : {logic_px} px ({logic_px * 100.0 / total_px:.2f}%), blocks={len(blocks)}")
    for idx, b in enumerate(blocks, start=1):
        print(f"   Block #{idx}: color={b.color} (id={b.color_id}), center=({b.cx}, {b.cy}), radius={b.radius}")


def _show_windows(
    frame: np.ndarray,
    hsv_mask: np.ndarray,
    logic_mask: np.ndarray,
    blocks: list[BlockInfo],
    compare_img: np.ndarray,
    *,
    max_width: int,
    max_height: int,
    separate_windows: bool,
    window_initialized: bool,
) -> bool:
    """Display 2x2 comparison window (and optional separate windows). Returns updated initialized flag."""
    if not window_initialized:
        cv2.namedWindow(WIN_COMPARE, cv2.WINDOW_NORMAL)
        ch, cw = compare_img.shape[:2]
        scale = min(1.0, max_width / max(1, cw), max_height / max(1, ch))
        cv2.resizeWindow(WIN_COMPARE, max(1, int(cw * scale)), max(1, int(ch * scale)))
    cv2.imshow(WIN_COMPARE, compare_img)

    if separate_windows:
        detect_vis = frame.copy()
        draw_blocks(detect_vis, blocks)
        cv2.imshow(WIN_HSV_MASK, hsv_mask)
        cv2.imshow(WIN_LOGIC_MASK, logic_mask)
        cv2.imshow(WIN_DETECT, detect_vis)
    return True


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    try:
        resolved = resolve_hsv_and_logic(args)
    except ValueError as exc:
        print(f"Invalid HSV/logic parameters: {exc}", file=sys.stderr)
        sys.exit(2)

    defaults = load_block_defaults(args.config)
    min_radius = args.min_radius if args.min_radius is not None else defaults["min_radius"]
    max_radius = args.max_radius if args.max_radius is not None else defaults["max_radius"]
    min_fill = args.min_fill if args.min_fill is not None else defaults["min_fill_ratio"]
    min_circ = args.min_circularity if args.min_circularity is not None else defaults["min_circularity"]
    min_aspect = args.min_aspect if args.min_aspect is not None else defaults["min_aspect_ratio"]
    k_size = max(1, int(args.kernel))
    target_colors = parse_target_colors(args.target_colors)

    print(
        f"HSV lower={resolved['lower'].tolist()}, upper={resolved['upper'].tolist()}"
        + (f", lower2={resolved['lower2'].tolist()}, upper2={resolved['upper2'].tolist()}"
           if resolved["lower2"] is not None else "")
    )
    print(
        f"Logic={resolved['logic_mode']} | min_r={min_radius}, max_r={max_radius}, "
        f"min_fill={min_fill}, min_circ={min_circ}, min_aspect={min_aspect}"
    )

    eval_kwargs = {
        "target_colors": target_colors,
        "min_radius": min_radius,
        "max_radius": max_radius,
        "min_fill": min_fill,
        "min_circ": min_circ,
        "min_aspect": min_aspect,
        "kernel_size": k_size,
        "use_black_cutoff": not args.no_cutoff,
        "max_cy": args.max_cy,
    }

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"Cannot read image: {args.image}", file=sys.stderr)
            sys.exit(1)

        hsv_mask, logic_mask, blocks, compare_img = _evaluate_frame(frame, resolved, **eval_kwargs)
        print(f"Image: {args.image} ({frame.shape[1]}x{frame.shape[0]})")
        _print_frame_stats(hsv_mask, logic_mask, blocks)

        saved = save_outputs(
            args.image,
            hsv_mask,
            logic_mask,
            compare_img,
            save_dir=args.save_dir,
            save_hsv=args.save_hsv,
            save_logic=args.save_logic,
            save_compare=args.save_compare,
        )
        for path in saved:
            print(f"Saved: {path}")

        if args.no_gui:
            return

        _show_windows(
            frame,
            hsv_mask,
            logic_mask,
            blocks,
            compare_img,
            max_width=args.max_width,
            max_height=args.max_height,
            separate_windows=args.separate_windows,
            window_initialized=False,
        )

        print("Press 's' to save masks to ./mask_output, 'p' to print stats, or ESC/'q' to quit.")
        while True:
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("p"):
                _print_frame_stats(hsv_mask, logic_mask, blocks)
            elif key == ord("s"):
                out_dir = args.save_dir or "mask_output"
                new_saved = save_outputs(
                    args.image, hsv_mask, logic_mask, compare_img, save_dir=out_dir,
                )
                for path in new_saved:
                    print(f"Saved: {path}")

            if cv2.getWindowProperty(WIN_COMPARE, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyAllWindows()
        return

    # ── Live camera mode ──
    cam_src = parse_camera_src(args.camera if args.camera is not None else defaults["camera"])
    cap_w = args.width if args.width is not None else defaults["width"]
    cap_h = args.height if args.height is not None else defaults["height"]
    flip_h = defaults["flip_h"] if args.flip_h is None else args.flip_h
    flip_v = defaults["flip_v"] if args.flip_v is None else args.flip_v

    cap = cv2.VideoCapture(cam_src)
    if not cap.isOpened():
        print(f"Cannot open camera: {cam_src}", file=sys.stderr)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cap_w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cap_h)
    print(f"Camera: {cam_src} (requested {cap_w}x{cap_h}, flip_h={flip_h}, flip_v={flip_v})")

    window_initialized = False
    paused = False
    last_print = 0.0
    snap_idx = 0
    latest_data: tuple[np.ndarray, np.ndarray, np.ndarray, list[BlockInfo], np.ndarray] | None = None

    try:
        if args.no_gui:
            frame = None
            for _ in range(10):
                ret, raw = cap.read()
                if ret and raw is not None:
                    frame = apply_frame_flips(raw, flip_h=flip_h, flip_v=flip_v)
                    break
                time.sleep(0.02)
            if frame is None:
                print(f"Failed to grab frame from camera: {cam_src}", file=sys.stderr)
                sys.exit(1)

            hsv_mask, logic_mask, blocks, compare_img = _evaluate_frame(frame, resolved, **eval_kwargs)
            _print_frame_stats(hsv_mask, logic_mask, blocks)
            saved = save_outputs(
                "camera_frame.png",
                hsv_mask,
                logic_mask,
                compare_img,
                save_dir=args.save_dir,
                save_hsv=args.save_hsv,
                save_logic=args.save_logic,
                save_compare=args.save_compare,
            )
            for path in saved:
                print(f"Saved: {path}")
            return

        print("Live mode keys: Space=pause/resume | s=save snapshot | p=print stats | ESC/q=quit")
        while True:
            if not paused or latest_data is None:
                ret, raw = cap.read()
                if not ret or raw is None:
                    time.sleep(0.01)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
                    continue
                frame = apply_frame_flips(raw, flip_h=flip_h, flip_v=flip_v)
                hsv_mask, logic_mask, blocks, compare_img = _evaluate_frame(frame, resolved, **eval_kwargs)
                latest_data = (frame, hsv_mask, logic_mask, blocks, compare_img)

                now = time.time()
                if args.print_interval > 0 and now - last_print >= args.print_interval:
                    _print_frame_stats(hsv_mask, logic_mask, blocks, prefix="[Live]")
                    last_print = now

            frame, hsv_mask, logic_mask, blocks, compare_img = latest_data
            window_initialized = _show_windows(
                frame,
                hsv_mask,
                logic_mask,
                blocks,
                compare_img,
                max_width=args.max_width,
                max_height=args.max_height,
                separate_windows=args.separate_windows,
                window_initialized=window_initialized,
            )

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord(" "):
                paused = not paused
                print(f"[Live] {'Paused' if paused else 'Resumed'}")
            elif key == ord("p"):
                _print_frame_stats(hsv_mask, logic_mask, blocks, prefix="[Live]")
            elif key == ord("s"):
                snap_idx += 1
                out_dir = args.save_dir or "mask_output"
                new_saved = save_outputs(
                    f"cam_{snap_idx:04d}.png",
                    hsv_mask,
                    logic_mask,
                    compare_img,
                    save_dir=out_dir,
                    save_hsv=args.save_hsv,
                    save_logic=args.save_logic,
                    save_compare=args.save_compare,
                )
                for path in new_saved:
                    print(f"Saved: {path}")

            if window_initialized and cv2.getWindowProperty(WIN_COMPARE, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
