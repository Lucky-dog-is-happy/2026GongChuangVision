#!/usr/bin/env python3
"""Standalone solid black cylindrical obstacle detector driven by config.yaml.

Usage examples:
  # Live QR camera (reads camera & calibrated obstacle params from config.yaml):
  uv run python detect_obstacle.py

  # Batch test on real track photos (headless summary):
  uv run python detect_obstacle.py --glob "raw_images/digits_*.jpeg" --no-gui

  # Single image with bird's-eye top-down projection & polygon zone filter:
  uv run python detect_obstacle.py --image raw_images/digits_74.jpeg --topdown --zones track_zones.yaml
"""

import argparse
import glob
import os
from pathlib import Path
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.fonts.warning=false"

import cv2

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from upper_machine.obstacle import (
    ObstacleDetectorConfig,
    build_perspective_homography,
    detect_black_obstacles,
    draw_obstacles,
    load_zone_mask_from_yaml,
)
from upper_machine.yaml_config import load_yaml_file


def _configure_qt_fontdir() -> None:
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


def parse_camera_src(val: str) -> int | str:
    val = str(val).strip()
    return int(val) if val.isdigit() else val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect solid black obstacles using config.yaml parameters.")
    parser.add_argument("--config", type=str, default=str(ROOT_DIR / "config.yaml"),
                        help="Path to YAML config file (default: config.yaml)")
    parser.add_argument("--camera", type=str, default=None,
                        help="Camera index or path (defaults to camera.qr_camera in config.yaml)")
    parser.add_argument("--image", type=str, default=None, help="Run on a single image file")
    parser.add_argument("--glob", nargs="+", default=None,
                        help="Batch run on image glob pattern(s) or file list")
    parser.add_argument("--zones", type=str, default=None,
                        help="Optional polygon_zones.py YAML file to filter obstacles inside top-down zones")
    parser.add_argument("--topdown", action="store_true",
                        help="Show/compute bird's-eye top-down projection window")
    parser.add_argument("--save-topdown-dir", type=str, default=None,
                        help="Directory to save warped bird's-eye top-down images in batch/single mode")
    parser.add_argument("--save-review-dir", type=str, default=None,
                        help="Directory to save annotated obstacle detection review images")
    parser.add_argument("--no-gui", action="store_true", help="Headless terminal output mode")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = Path(args.config)
    yaml_data = load_yaml_file(cfg_path) if cfg_path.exists() else {}
    obs_cfg = ObstacleDetectorConfig.from_dict(yaml_data)
    homography, (td_w, td_h) = build_perspective_homography(yaml_data)
    zone_mask = load_zone_mask_from_yaml(args.zones, td_w, td_h) if args.zones else None

    use_homography = homography if (args.topdown or zone_mask is not None) else homography

    if args.glob:
        paths = []
        for pattern in args.glob:
            matched = sorted(glob.glob(pattern))
            paths.extend(matched if matched else ([pattern] if Path(pattern).is_file() else []))
        paths = sorted(dict.fromkeys(paths))
        if not paths:
            print(f"[ERROR] No files matched glob: {args.glob}", file=sys.stderr)
            return 1
        topdown_dir = Path(args.save_topdown_dir) if args.save_topdown_dir else None
        review_dir = Path(args.save_review_dir) if args.save_review_dir else None
        if topdown_dir:
            topdown_dir.mkdir(parents=True, exist_ok=True)
        if review_dir:
            review_dir.mkdir(parents=True, exist_ok=True)

        for p in paths:
            frame = cv2.imread(p)
            if frame is None:
                continue
            obs, upright, _ = detect_black_obstacles(frame, obs_cfg, use_homography, zone_mask)
            stem = Path(p).stem
            if topdown_dir:
                td_img = cv2.warpPerspective(upright, homography, (td_w, td_h))
                cv2.imwrite(str(topdown_dir / f"{stem}_topdown.png"), td_img)
            if review_dir:
                vis = upright.copy()
                draw_obstacles(vis, obs)
                cv2.putText(
                    vis,
                    f"{Path(p).name} | Found: {len(obs)}",
                    (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2,
                )
                cv2.imwrite(str(review_dir / f"{stem}_obstacle.png"), vis)

            if obs:
                desc = " | ".join(
                    f"W={o.width} H={o.height} A={o.area:.0f} base=({o.base_x},{o.base_y})"
                    + (f" td=({o.topdown_xy[0]:.0f},{o.topdown_xy[1]:.0f})" if o.topdown_xy else "")
                    for o in obs
                )
                print(f"{p}: {len(obs)} obstacle(s) -> {desc}")
            else:
                print(f"{p}: 0 obstacle(s)")
        return 0

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"[ERROR] Cannot read image: {args.image}", file=sys.stderr)
            return 1
        obs, upright, mask = detect_black_obstacles(frame, obs_cfg, use_homography, zone_mask)
        print(f"{args.image}: {len(obs)} obstacle(s)")
        for idx, o in enumerate(obs, start=1):
            print(
                f"  #{idx}: W={o.width}px H={o.height}px Area={o.area:.1f} "
                f"CoreV={o.core_v:.1f} Fill={o.rot_fill:.2f} Solid={o.solidity:.2f} "
                f"Base=({o.base_x},{o.base_y}) TopDown=({o.topdown_xy[0]:.1f},{o.topdown_xy[1]:.1f})"
            )
        if args.no_gui:
            return 0
        draw_obstacles(upright, obs)
        cv2.imshow("Black Obstacle Detection (ESC/q=quit)", upright)
        cv2.imshow("Black Obstacle Mask", mask)
        if args.topdown:
            td_vis = cv2.warpPerspective(upright, homography, (td_w, td_h))
            for o in obs:
                if o.topdown_xy:
                    cv2.circle(td_vis, (int(round(o.topdown_xy[0])), int(round(o.topdown_xy[1]))), 6, (0, 255, 0), -1)
            cv2.imshow("Top-Down Track View", td_vis)
        while True:
            if (cv2.waitKey(30) & 0xFF) in (27, ord("q")):
                break
        cv2.destroyAllWindows()
        return 0

    cam_str = args.camera or str((yaml_data.get("camera", {}) or {}).get("qr_camera", "4"))
    cap = cv2.VideoCapture(parse_camera_src(cam_str))
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera: {cam_str}", file=sys.stderr)
        return 1

    cam_cfg = yaml_data.get("camera", {}) or {}
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("width", 640)))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("height", 480)))

    if args.no_gui:
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            print("[ERROR] Failed to read frame.", file=sys.stderr)
            return 1
        obs, _, _ = detect_black_obstacles(frame, obs_cfg, use_homography, zone_mask)
        print(f"Detected {len(obs)} obstacle(s): {obs}")
        return 0

    last_log = 0.0
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                time.sleep(0.01)
                continue
            obs, upright, mask = detect_black_obstacles(frame, obs_cfg, use_homography, zone_mask)
            draw_obstacles(upright, obs)
            cv2.imshow("Black Obstacle Detection (ESC/q=quit)", upright)
            cv2.imshow("Black Obstacle Mask", mask)
            if args.topdown:
                td_vis = cv2.warpPerspective(upright, homography, (td_w, td_h))
                for o in obs:
                    if o.topdown_xy:
                        cv2.circle(td_vis, (int(round(o.topdown_xy[0])), int(round(o.topdown_xy[1]))), 6, (0, 255, 0), -1)
                cv2.imshow("Top-Down Track View", td_vis)

            now = time.time()
            if now - last_log >= 0.5:
                if obs:
                    print(f"[Obstacle] {len(obs)}: " + ", ".join(
                        f"W={o.width} H={o.height} A={o.area:.0f} Base=({o.base_x},{o.base_y})"
                        for o in obs
                    ))
                else:
                    print("[Obstacle] none")
                last_log = now

            if (cv2.waitKey(1) & 0xFF) in (27, ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
