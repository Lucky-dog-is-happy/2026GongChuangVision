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
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from upper_machine.obstacle import (
    ObstacleDetectorConfig,
    ZonePolygon,
    apply_ipm_obstacle_overrides,
    build_homography_from_ipm_json,
    build_perspective_homography,
    detect_black_obstacles,
    draw_obstacles,
    draw_topdown_zones,
    load_zone_mask_from_yaml,
    load_zones_from_yaml,
)
from upper_machine.serial_comm import (
    SerialSender,
    zone_id_to_grid,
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
    parser.add_argument("--calib", type=str, default=None,
                        help="Path to ipm_calibration.json (overrides config.yaml perspective)")
    parser.add_argument("--start-zone", "--zone-slot", dest="start_zone", type=int, choices=(1, 2), default=None,
                        help="Optional start zone slot (1 or 2) to auto-select ipm_calibration1/2.json and track_zones1/2.yaml")
    parser.add_argument("--camera", type=str, default=None,
                        help="Camera index or path (defaults to camera.qr_camera in config.yaml)")
    parser.add_argument("--video", type=str, default=None,
                        help="Path to a video file for real-time playback testing")
    parser.add_argument("--image", type=str, default=None, help="Run on a single image file")
    parser.add_argument("--glob", nargs="+", default=None,
                        help="Batch run on image glob pattern(s) or file list")
    parser.add_argument("--zones", type=str, default=None,
                        help="polygon_zones.py YAML file (e.g. track_zones.yaml) to identify obstacle zones")
    parser.add_argument("--filter-zones", action="store_true",
                        help="Discard obstacles located outside all annotated polygon zones")
    parser.add_argument("--max-obstacles", type=int, default=2,
                        help="Max obstacles to keep sorted by area (default 2; 0=unlimited)")
    parser.add_argument("--flip-180", dest="flip_180", action="store_true", default=None,
                        help="Force 180-degree frame flip before obstacle detection")
    parser.add_argument("--no-flip", dest="flip_180", action="store_false",
                        help="Disable 180-degree frame flip (for upright cameras/photos)")
    parser.add_argument("--topdown", action="store_true",
                        help="Show/compute bird's-eye top-down projection window")
    parser.add_argument("--save-topdown-dir", type=str, default=None,
                        help="Directory to save warped bird's-eye top-down images in batch/single mode")
    parser.add_argument("--save-review-dir", type=str, default=None,
                        help="Directory to save annotated obstacle detection review images")
    parser.add_argument("--save-video", type=str, default=None,
                        help="Output video path for side-by-side camera + BEV zone preview")
    parser.add_argument("--serial-port", type=str, default=None,
                        help="Serial port (e.g. /dev/ttyS1) to send MSG_OBSTACLE_ZONE (0x09)")
    parser.add_argument("--baudrate", type=int, default=115200,
                        help="Serial baudrate (default 115200)")
    parser.add_argument("--send-interval", type=float, default=0.5,
                        help="Seconds between serial zone sends (default 0.5)")
    parser.add_argument("--no-serial", action="store_true",
                        help="Disable serial sending even if --serial-port is set")
    parser.add_argument("--no-gui", action="store_true", help="Headless terminal output mode")
    return parser


def _resolve_calib_path(args: argparse.Namespace, yaml_data: dict) -> Path | None:
    if args.calib:
        return Path(args.calib)
    if getattr(args, "start_zone", None) in (1, 2):
        for name in (f"ipm_calibration{args.start_zone}.json", f"ipm_calibration_{args.start_zone}.json"):
            slot_ipm = ROOT_DIR / name
            if slot_ipm.exists():
                return slot_ipm
    default_ipm = ROOT_DIR / "ipm_calibration.json"
    if args.video and default_ipm.exists():
        return default_ipm
    if args.zones:
        z_data = load_yaml_file(args.zones)
        zw = int(z_data.get("image_width", 0))
        zh = int(z_data.get("image_height", 0))
        persp = (yaml_data or {}).get("perspective", {}) or {}
        pw = int(persp.get("out_width", 0))
        ph = int(persp.get("out_height", 0))
        if (zw, zh) != (pw, ph) and default_ipm.exists():
            return default_ipm
    return None


def _resolve_zones_path(args: argparse.Namespace) -> Path | None:
    if args.zones:
        return Path(args.zones)
    if getattr(args, "start_zone", None) in (1, 2):
        for name in (f"track_zones{args.start_zone}.yaml", f"track_zones_{args.start_zone}.yaml"):
            slot_zones = ROOT_DIR / name
            if slot_zones.exists():
                return slot_zones
    if args.video:
        default_zones = ROOT_DIR / "track_zones.yaml"
        if default_zones.exists():
            return default_zones
    return None


def _render_topdown_preview(
    upright: np.ndarray,
    homography,
    td_size: tuple[int, int],
    zones: list[ZonePolygon],
    obs: list,
) -> np.ndarray:
    td_vis = cv2.warpPerspective(upright, homography, td_size)
    if zones:
        td_vis = draw_topdown_zones(td_vis, zones, obs)
    else:
        for o in obs:
            if o.topdown_xy:
                cv2.circle(td_vis, (int(round(o.topdown_xy[0])), int(round(o.topdown_xy[1]))), 6, (0, 255, 0), -1)
    if td_size[0] > 960:
        scale = 960.0 / td_size[0]
        td_vis = cv2.resize(td_vis, (960, max(1, int(round(td_size[1] * scale)))), interpolation=cv2.INTER_AREA)
    return td_vis


def _format_obstacle_summary(obs: list) -> str:
    if not obs:
        return "none"
    parts = []
    for idx, o in enumerate(obs, start=1):
        zone_str = o.zone_name if o.zone_name else "outside"
        td_str = f" td=({o.topdown_xy[0]:.0f},{o.topdown_xy[1]:.0f})" if o.topdown_xy else ""
        parts.append(f"#{idx}[{zone_str}] W={o.width} H={o.height} A={o.area:.0f}{td_str}")
    return " | ".join(parts)


def _emit_obstacle_zones(obs: list, sender: SerialSender | None) -> None:
    """Send up to 2 detected obstacle (row, col) grid coords via 0x09 serial or print preview."""
    valid_zones = [
        (o.zone_id, zone_id_to_grid(o.zone_id))
        for o in obs[:2]
        if o.zone_id is not None and zone_id_to_grid(o.zone_id) is not None
    ]
    if sender is not None:
        for zid, _rc in valid_zones:
            sender.send_obstacle_zone(zid)
    elif valid_zones:
        preview = [f"R{zid}->({rc[0]},{rc[1]})" for zid, rc in valid_zones if rc is not None]
        print(f"[TX-Preview] ObstacleZones (0x09): {preview}")


def _build_side_by_side(upright: np.ndarray, td_vis: np.ndarray) -> np.ndarray:
    """Stack camera detection frame and top-down BEV preview horizontally at matching height."""
    th = td_vis.shape[0]
    uh, uw = upright.shape[:2]
    if uh != th:
        new_w = max(1, int(round(uw * (th / float(uh)))))
        left = cv2.resize(upright, (new_w, th), interpolation=cv2.INTER_AREA if uh > th else cv2.INTER_LINEAR)
    else:
        left = upright
    sep = np.full((th, 3, 3), (90, 95, 105), dtype=np.uint8)
    return np.hstack([left, sep, td_vis])


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = Path(args.config)
    yaml_data = load_yaml_file(cfg_path) if cfg_path.exists() else {}
    obs_cfg = ObstacleDetectorConfig.from_dict(yaml_data)

    calib_path = _resolve_calib_path(args, yaml_data)
    if calib_path is not None and not calib_path.exists():
        print(f"[ERROR] Calibration file not found: {calib_path}", file=sys.stderr)
        return 1

    if calib_path is not None:
        apply_ipm_obstacle_overrides(obs_cfg, calib_path)
        homography, (td_w, td_h) = build_homography_from_ipm_json(calib_path)
    else:
        homography, (td_w, td_h) = build_perspective_homography(yaml_data)

    if args.flip_180 is not None:
        obs_cfg.flip_180 = args.flip_180

    zones_path = _resolve_zones_path(args)
    zones: list[ZonePolygon] = load_zones_from_yaml(zones_path, (td_w, td_h)) if zones_path else []
    zone_mask = load_zone_mask_from_yaml(zones_path, td_w, td_h) if (zones_path and args.filter_zones and not zones) else None
    max_obs = args.max_obstacles if args.max_obstacles > 0 else None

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
            fh, fw = frame.shape[:2]
            frame_h = (
                build_homography_from_ipm_json(calib_path, (fw, fh))[0]
                if calib_path is not None else homography
            )
            obs, upright, _ = detect_black_obstacles(
                frame, obs_cfg, frame_h, zone_mask,
                zones=zones, filter_by_zones=args.filter_zones, max_obstacles=max_obs,
            )
            stem = Path(p).stem
            if topdown_dir:
                td_img = _render_topdown_preview(upright, frame_h, (td_w, td_h), zones, obs)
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

            print(f"{p}: {len(obs)} obstacle(s) -> {_format_obstacle_summary(obs)}")
        return 0

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            print(f"[ERROR] Cannot read image: {args.image}", file=sys.stderr)
            return 1
        fh, fw = frame.shape[:2]
        if calib_path is not None:
            homography, (td_w, td_h) = build_homography_from_ipm_json(calib_path, (fw, fh))
        obs, upright, mask = detect_black_obstacles(
            frame, obs_cfg, homography, zone_mask,
            zones=zones, filter_by_zones=args.filter_zones, max_obstacles=max_obs,
        )
        print(f"{args.image}: {len(obs)} obstacle(s) -> {_format_obstacle_summary(obs)}")
        for idx, o in enumerate(obs, start=1):
            print(
                f"  #{idx}: Zone={o.zone_name or 'outside'} (id={o.zone_id}) "
                f"W={o.width}px H={o.height}px Area={o.area:.1f} "
                f"CoreV={o.core_v:.1f} Fill={o.rot_fill:.2f} Solid={o.solidity:.2f} "
                f"Base=({o.base_x},{o.base_y}) TopDown=({o.topdown_xy[0]:.1f},{o.topdown_xy[1]:.1f})"
            )
        if args.no_gui:
            return 0
        if args.topdown:
            td_vis = _render_topdown_preview(upright, homography, (td_w, td_h), zones, obs)
            cv2.imshow("Top-Down Track View", td_vis)
        draw_obstacles(upright, obs)
        cv2.imshow("Black Obstacle Detection (ESC/q=quit)", upright)
        cv2.imshow("Black Obstacle Mask", mask)
        while True:
            if (cv2.waitKey(30) & 0xFF) in (27, ord("q")):
                break
        cv2.destroyAllWindows()
        return 0

    if args.video:
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open video: {args.video}", file=sys.stderr)
            return 1
    else:
        cam_str = args.camera or str((yaml_data.get("camera", {}) or {}).get("qr_camera", "4"))
        cap = cv2.VideoCapture(parse_camera_src(cam_str))
        if not cap.isOpened():
            print(f"[ERROR] Cannot open camera: {cam_str}", file=sys.stderr)
            return 1
        cam_cfg = yaml_data.get("camera", {}) or {}
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(cam_cfg.get("width", 640)))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(cam_cfg.get("height", 480)))

    sender: SerialSender | None = None
    if args.serial_port and not args.no_serial:
        sender = SerialSender(args.serial_port, args.baudrate)
        if not sender.open():
            print(f"[WARN] Serial port {args.serial_port} unavailable; falling back to preview mode.", file=sys.stderr)
            sender = None

    if args.no_gui and not args.video and not args.save_video:
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            print("[ERROR] Failed to read frame.", file=sys.stderr)
            if sender:
                sender.close()
            return 1
        fh, fw = frame.shape[:2]
        if calib_path is not None:
            homography, (td_w, td_h) = build_homography_from_ipm_json(calib_path, (fw, fh))
        obs, _, _ = detect_black_obstacles(
            frame, obs_cfg, homography, zone_mask,
            zones=zones, filter_by_zones=args.filter_zones, max_obstacles=max_obs,
        )
        print(f"Detected {len(obs)} obstacle(s): {_format_obstacle_summary(obs)}")
        _emit_obstacle_zones(obs, sender)
        if sender:
            sender.close()
        return 0

    writer: cv2.VideoWriter | None = None
    last_log = 0.0
    last_send = 0.0
    calibrated_size: tuple[int, int] | None = None
    frame_count = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1.0 or fps > 120.0:
        fps = 30.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                if args.video:
                    if args.no_gui or args.save_video:
                        break
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.01)
                continue

            frame_count += 1
            fh, fw = frame.shape[:2]
            if calib_path is not None and calibrated_size != (fw, fh):
                homography, (td_w, td_h) = build_homography_from_ipm_json(calib_path, (fw, fh))
                calibrated_size = (fw, fh)

            obs, upright, mask = detect_black_obstacles(
                frame, obs_cfg, homography, zone_mask,
                zones=zones, filter_by_zones=args.filter_zones, max_obstacles=max_obs,
            )
            td_vis = _render_topdown_preview(upright, homography, (td_w, td_h), zones, obs) if (args.topdown or args.save_video) else None
            draw_obstacles(upright, obs)
            if zones:
                zone_banner = " | ".join(f"#{i}:{o.zone_name or 'outside'}" for i, o in enumerate(obs, 1)) or "none"
                cv2.putText(upright, f"Zones: {zone_banner}", (10, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 255), 2)
            if args.save_video and td_vis is not None:
                combined = _build_side_by_side(upright, td_vis)
                if writer is None:
                    out_p = Path(args.save_video)
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_p), fourcc, fps, (combined.shape[1], combined.shape[0]))
                writer.write(combined)

            if not args.no_gui:
                cv2.imshow("Black Obstacle Detection (ESC/q=quit)", upright)
                cv2.imshow("Black Obstacle Mask", mask)
                if args.topdown and td_vis is not None:
                    cv2.imshow("Top-Down Track View", td_vis)

            now = time.time()
            if now - last_send >= args.send_interval or (args.no_gui and args.video and frame_count == 1):
                _emit_obstacle_zones(obs, sender)
                last_send = now

            if now - last_log >= 0.5 or (args.no_gui and args.video and frame_count % 30 == 1):
                print(f"[Frame {frame_count}] {len(obs)} obstacle(s): {_format_obstacle_summary(obs)}")
                last_log = now

            if not args.no_gui:
                if (cv2.waitKey(15 if args.video else 1) & 0xFF) in (27, ord("q")):
                    break
    finally:
        if writer is not None:
            writer.release()
            print(f"[Saved Video] {args.save_video} ({frame_count} frames)")
        if sender is not None:
            sender.close()
        cap.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
