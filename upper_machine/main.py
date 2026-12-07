"""Main loop: argument parsing + state machine.

State machine flow
──────────────────
PHASE 1  QR scanning (qr_active=True, when not --no-qr)
  - cam_qr (default: 0) scans for task code (3 consecutive matches to confirm)
  - cam_block (default: /dev/video20) detects blocks simultaneously in MODE_BLOCK
  - On QR confirmed:
      • send_task_code() immediately
      • record qr_send_until = now + qr_send_duration
      • close QR camera → PHASE 2

PHASE 2  Task-code timed broadcast + block detection
  - Every qr_send_interval (default: 0.1s): send_task_code() while now < qr_send_until (default: 5.0s)
  - After qr_send_until passes: task-code serial sending stops permanently → PHASE 3

PHASE 3  Block detection (MODE_BLOCK)
  - Continuously send_blocks()
  - Lower board sends MSG_MODE_CMD(MODE_RING=1) → PHASE 4

PHASE 4  Black Ring detection (MODE_RING)
  - Continuously detect & send black rings
  - Lower board sends MSG_MODE_CMD(MODE_BLOCK=0) → back to PHASE 3
"""

import argparse
import os
from pathlib import Path
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.fonts.warning=false"

import cv2

from .camera import ThreadedCamera
from .config import TaskCode
from .detection import detect_blocks, detect_rings
from .digit import DigitClassifier
from .display import draw_blocks, draw_rings, draw_status, draw_task_code
from .obstacle import (
    ObstacleDetectorConfig,
    ObstacleInfo,
    ZonePolygon,
    apply_ipm_obstacle_overrides,
    build_homography_from_ipm_json,
    build_perspective_homography,
    detect_black_obstacles,
    draw_obstacles,
    load_zones_from_yaml,
)
from .qr_code import init_qr_detector, parse_task_code
from .serial_comm import (
    MAX_TASK_RX_PER_BOOT,
    MODE_BLOCK,
    MODE_RING,
    OBSTACLE_ZONE_MAX,
    OBSTACLE_ZONE_MIN,
    QR_CAM_MODE_OBSTACLE,
    QR_CAM_MODE_QR,
    SerialSender,
    TaskRxLimiter,
)
from .status_display import TaskDisplay
from .yaml_config import load_yaml_file

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


def parse_camera_src(val: str) -> int | str:
    """Parse camera argument: return integer if purely digits, else device path string."""
    val = str(val).strip()
    if val.isdigit():
        return int(val)
    return val


def _yaml_defaults(cfg: dict) -> dict:
    """Map config.yaml sections onto argparse destination names."""
    if not cfg:
        return {}
    cam = cfg.get("camera", {}) or {}
    ser = cfg.get("serial", {}) or {}
    mode_sec = cfg.get("mode", {}) or {}
    disp = cfg.get("display", {}) or {}
    blk = cfg.get("block", {}) or {}
    ring = cfg.get("ring", {}) or {}

    mapping = {
        "qr_camera": cam.get("qr_camera"),
        "block_camera": cam.get("block_camera"),
        "no_qr": cam.get("no_qr"),
        "width": cam.get("width"),
        "height": cam.get("height"),
        "flip_h": cam.get("flip_h"),
        "flip_v": cam.get("flip_v"),
        "serial_port": ser.get("port"),
        "baudrate": ser.get("baudrate"),
        "no_serial": ser.get("no_serial"),
        "send_interval": ser.get("send_interval"),
        "qr_send_interval": ser.get("qr_send_interval"),
        "qr_send_duration": ser.get("qr_send_duration"),
        "mode": mode_sec.get("initial_mode"),
        "qr_cam_mode": mode_sec.get("initial_qr_cam_mode"),
        "no_display": disp.get("no_display"),
        "no_fullscreen": disp.get("no_fullscreen"),
        "block_min_radius": blk.get("min_radius"),
        "block_max_radius": blk.get("max_radius"),
        "block_min_circularity": blk.get("min_circularity"),
        "block_min_fill": blk.get("min_fill"),
        "block_min_aspect": blk.get("min_aspect"),
        "ring_min_radius": ring.get("min_radius"),
        "ring_max_radius": ring.get("max_radius"),
        "ring_min_area": ring.get("min_area"),
        "ring_param2": ring.get("param2"),
        "digit_min_conf": ring.get("digit_min_conf"),
    }
    return {k: v for k, v in mapping.items() if v is not None}


def build_parser(yaml_cfg: dict | None = None, config_path: Path | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Upper machine: QR + color block/black-ring detector")

    parser.add_argument("--config", type=str,
                        default=str(config_path or DEFAULT_CONFIG_PATH),
                        help="Path to YAML config file (default: config.yaml)")

    # Camera defaults: QR=0, Block=/dev/video0
    parser.add_argument("--qr-camera", type=str, default="4",
                        help="Camera index or path for QR scanning (default '0')")
    parser.add_argument("--block-camera", type=str, default="/dev/video0",
                        help="Camera index or path for block/ring detection (default '/dev/video0')")
    parser.add_argument("--no-qr", action="store_true",
                        help="Disable QR camera (single-camera mode: only serial + block camera)")
    parser.add_argument("--width", type=int, default=640, help="Frame width")
    parser.add_argument("--height", type=int, default=480, help="Frame height")

    # Serial defaults: /dev/ttyS1, enabled by default
    parser.add_argument("--serial-port", type=str, default="/dev/ttyS1",
                        help="Serial port (default '/dev/ttyS1')")
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--no-serial", action="store_true", help="Disable serial output")
    parser.add_argument("--list-ports", action="store_true",
                        help="List available serial ports and exit")
    parser.add_argument("--send-interval", type=float, default=0.5,
                        help="Seconds between serial sends (default 0.5)")

    # QR send duration and interval
    parser.add_argument("--qr-send-interval", type=float, default=0.1,
                        help="Seconds between task-code serial sends during broadcast (default 0.1)")
    parser.add_argument("--qr-send-duration", type=float, default=5.0,
                        help="Seconds to keep sending task-code after QR confirmed (default 5.0). "
                             "Set 0 to send only once immediately.")

    # Initial mode
    parser.add_argument("--mode", choices=["block", "ring"], default="block",
                        help="Initial detection mode (lower board overrides via serial)")
    parser.add_argument("--qr-cam-mode", choices=["qr", "obstacle"], default="qr",
                        help="Initial qr-camera mode: qr (0) or obstacle (1) (lower board overrides via 0x08)")
    parser.add_argument("--calib", type=str, default=None,
                        help="Optional ipm_calibration.json path for obstacle top-down projection")
    parser.add_argument("--zones", type=str, default=None,
                        help="Optional polygon_zones.py YAML (e.g. track_zones.yaml) for obstacle zone lookup")

    # Block detection params
    parser.add_argument("--block-min-radius", type=int, default=20)
    parser.add_argument("--block-max-radius", type=int, default=150)
    parser.add_argument("--block-min-circularity", type=float, default=0.55)
    parser.add_argument("--block-min-fill", type=float, default=0.54)
    parser.add_argument("--block-min-aspect", type=float, default=0.60)

    # Black Ring detection params
    parser.add_argument("--ring-min-radius", type=int, default=25,
                        help="Min ring radius (px, default 25, supports elevated distant camera)")
    parser.add_argument("--ring-max-radius", type=int, default=220)
    parser.add_argument("--ring-min-area", type=int, default=40,
                        help="Min black pixel count inside ring annulus (default 40, adaptive for small/elevated rings)")
    parser.add_argument("--ring-param2", type=float, default=0.62,
                        help="HoughCircles param2 (circle perfectness, 0~1, default 0.62, tolerant to perspective ellipse)")
    parser.add_argument("--digit-min-conf", type=float, default=0.55,
                        help="Min confidence threshold for digit recognition (default: 0.55)")

    parser.add_argument("--flip-h", action="store_true",
                        help="Horizontally flip camera frame (for mirrored cameras)")
    parser.add_argument("--flip-v", action="store_true",
                        help="Vertically flip camera frame (for inverted mounting)")

    # Full-screen Status Display (Enabled by default)
    parser.add_argument("--no-display", action="store_true",
                        help="Disable full-screen task code & gripper status display (enabled by default)")
    parser.add_argument("--no-fullscreen", action="store_true",
                        help="Run display in windowed mode instead of fullscreen")
    if yaml_cfg:
        defaults = _yaml_defaults(yaml_cfg)
        if "qr_camera" in defaults:
            defaults["qr_camera"] = str(defaults["qr_camera"])
        if "block_camera" in defaults:
            defaults["block_camera"] = str(defaults["block_camera"])
        parser.set_defaults(**defaults)
    return parser


def main(argv: list[str] | None = None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    pre_args, _ = pre.parse_known_args(argv)

    if pre_args.config is not None:
        cfg_path = Path(pre_args.config)
        if not cfg_path.exists():
            print(f"[ERROR] Config file not found: {cfg_path}", file=sys.stderr)
            sys.exit(1)
        yaml_cfg = load_yaml_file(cfg_path)
    elif DEFAULT_CONFIG_PATH.exists():
        cfg_path = DEFAULT_CONFIG_PATH
        yaml_cfg = load_yaml_file(cfg_path)
    else:
        cfg_path = DEFAULT_CONFIG_PATH
        yaml_cfg = {}

    parser = build_parser(yaml_cfg=yaml_cfg, config_path=cfg_path)
    args = parser.parse_args(argv)
    if yaml_cfg:
        print(f"Loaded config: {cfg_path}")

    # ── List ports and exit ──────────────────────────────────────────────────
    if args.list_ports:
        try:
            import serial.tools.list_ports
            ports = [p.device for p in serial.tools.list_ports.comports()]
        except ImportError:
            ports = []
        print("Available serial ports:")
        for p in ports:
            print(f"  {p}")
        if not ports:
            print("  (none found)")
        return

    # Parse camera device specifiers (int or path string)
    qr_cam_src = parse_camera_src(args.qr_camera)
    block_cam_src = parse_camera_src(args.block_camera)

    # ── QR camera setup ──────────────────────────────────────────────────────
    qr_detector = None
    cam_qr: ThreadedCamera | None = None
    qr_active = False

    if not args.no_qr:
        if qr_cam_src == block_cam_src:
            print(f"[WARN] --qr-camera and --block-camera are both {qr_cam_src}. "
                  "OpenCV cannot open the same camera twice. Auto-disabling QR.",
                  file=sys.stderr)
            args.no_qr = True
        else:
            qr_detector = init_qr_detector()
            cam_qr = ThreadedCamera(qr_cam_src, args.width, args.height)
            qr_active = cam_qr.start()
            if not qr_active:
                print(f"[ERROR] Cannot open QR camera {qr_cam_src}. Exiting.", file=sys.stderr)
                sys.exit(1)
    else:
        print("QR scan disabled (single-camera mode: serial + block camera only).")

    # ── Block camera setup ───────────────────────────────────────────────────
    cam_block = ThreadedCamera(block_cam_src, args.width, args.height)
    if not cam_block.start():
        print(f"[ERROR] Cannot open block camera {block_cam_src}", file=sys.stderr)
        if cam_qr and qr_active:
            cam_qr.stop()
        sys.exit(1)

    qr_info_str = f"{qr_cam_src} (active)" if qr_active else "disabled"
    print(f"Cameras: QR={qr_info_str} | Block={block_cam_src}")

    # ── Serial setup (default: /dev/ttyUSB0) ──────────────────────────────────
    sender: SerialSender | None = None
    if not args.no_serial and args.serial_port:
        sender = SerialSender(args.serial_port, args.baudrate)
        sender.open()
    else:
        print("Serial disabled.")

    # ── Digit classifier & Obstacle detector config ──────────────────────────
    digit_classifier = DigitClassifier()
    obs_cfg = ObstacleDetectorConfig.from_dict(yaml_cfg)
    root_dir = Path(__file__).resolve().parent.parent
    calib_file = Path(args.calib) if args.calib else None
    zones_file = Path(args.zones) if args.zones else None
    if calib_file is None and zones_file is not None and zones_file.exists():
        z_data = load_yaml_file(zones_file)
        zw, zh = int(z_data.get("image_width", 0)), int(z_data.get("image_height", 0))
        persp_cfg = (yaml_cfg or {}).get("perspective", {}) or {}
        pw, ph = int(persp_cfg.get("out_width", 0)), int(persp_cfg.get("out_height", 0))
        default_ipm = root_dir / "ipm_calibration.json"
        if (zw, zh) != (pw, ph) and default_ipm.exists():
            calib_file = default_ipm

    if calib_file is not None and calib_file.exists():
        apply_ipm_obstacle_overrides(obs_cfg, calib_file)
        obs_homography, (td_w, td_h) = build_homography_from_ipm_json(calib_file, (args.width, args.height))
    else:
        obs_homography, (td_w, td_h) = build_perspective_homography(yaml_cfg)
    obs_zones: list[ZonePolygon] = (
        load_zones_from_yaml(zones_file, (td_w, td_h)) if (zones_file is not None and zones_file.exists()) else []
    )

    # ── Windows & Display Setup ───────────────────────────────────────────────
    WIN_QR = "QR / Obstacle Camera (ESC=quit, o=qr/obs, m=block/ring)"
    WIN_BLOCK = "Block/Ring Camera (ESC=quit, m=toggle mode, p=print)"
    WIN_DISPLAY = "Task & Gripper Status Monitor"

    if qr_active:
        cv2.namedWindow(WIN_QR)
    cv2.namedWindow(WIN_BLOCK)

    task_display: TaskDisplay | None = None
    if not args.no_display:
        task_display = TaskDisplay(fullscreen=not args.no_fullscreen, window_name=WIN_DISPLAY)
        # Requirement: Before QR is detected, do not display numbers
        task_display.set_task_code(None)
        cv2.namedWindow(WIN_DISPLAY, cv2.WINDOW_NORMAL)
        if not args.no_fullscreen:
            cv2.setWindowProperty(WIN_DISPLAY, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(WIN_DISPLAY, 1280, 720)
        print(f"Status Display: ENABLED ({'FULLSCREEN' if not args.no_fullscreen else 'WINDOWED'})")
    else:
        print("Status Display: DISABLED (--no-display)")

    # ── State ────────────────────────────────────────────────────────────────
    last_task_code = TaskCode()
    qr_candidate = ""
    qr_match_count = 0
    qr_send_until = 0.0          # timestamp after which task-code sending stops
    last_qr_send_time = 0.0      # timestamp of last task-code broadcast
    task_code_sent = False

    last_send_time = 0.0
    consecutive_block_fails = 0
    consecutive_qr_fails = 0
    qr_confirmed = False   # keep QR camera running & visible after confirmation
    rx_task_limiter = TaskRxLimiter(MAX_TASK_RX_PER_BOOT)
    rx_limit_warned = False
    mode = MODE_RING if args.mode == "ring" else MODE_BLOCK
    qr_cam_mode = QR_CAM_MODE_OBSTACLE if args.qr_cam_mode == "obstacle" else QR_CAM_MODE_QR
    obstacles: list[ObstacleInfo] = []

    def trigger_qr_reset():
        nonlocal qr_active, last_task_code, qr_candidate, qr_match_count
        nonlocal qr_send_until, last_qr_send_time, task_code_sent, qr_confirmed
        nonlocal qr_cam_mode
        # Reset both local QR state and lower-board (0x07) QR data/priority lock
        last_task_code = TaskCode()
        qr_candidate = ""
        qr_match_count = 0
        qr_send_until = 0.0
        last_qr_send_time = 0.0
        task_code_sent = False
        qr_confirmed = False
        qr_cam_mode = QR_CAM_MODE_QR
        rx_task_limiter.reset_active()
        if task_display:
            task_display.set_task_code(None)
        if args.no_qr or cam_qr is None:
            print("[QR Reset] Cleared task code state (QR camera is disabled via --no-qr).")
            return
        if not qr_active:
            cv2.namedWindow(WIN_QR)
            qr_active = cam_qr.start()
            if qr_active:
                print(f"[QR Reset] QR camera re-activated and state cleared.")
            else:
                print(f"[QR Reset ERROR] Failed to re-open QR camera {qr_cam_src}.", file=sys.stderr)
        else:
            print("[QR Reset] State cleared (QR camera was already scanning).")

    print(f"Running. Initial mode={'RING' if mode == MODE_RING else 'BLOCK'}, "
          f"qr-cam={'OBSTACLE' if qr_cam_mode == QR_CAM_MODE_OBSTACLE else 'QR'}. "
          f"QR broadcast={args.qr_send_duration}s @ every {args.qr_send_interval}s.\n"
          "ESC=quit  m=toggle mode  o=toggle qr/obstacle  p=print detections  r=reset QR")

    # ════════════════════════════════════════════════════════════════════════
    #  MAIN LOOP
    # ════════════════════════════════════════════════════════════════════════
    while True:
        now = time.time()

        # ── Poll lower-board commands (mode switch and gripper stats) ───────
        if sender:
            events = sender.poll_events()
            if events.new_mode is not None and events.new_mode != mode:
                mode = events.new_mode
                print(f"[RX] Mode -> {'RING' if mode == MODE_RING else 'BLOCK'}")

            if events.new_qr_cam_mode is not None and events.new_qr_cam_mode != qr_cam_mode:
                qr_cam_mode = events.new_qr_cam_mode
                obstacles = []
                print(
                    f"[RX] QR Cam Mode -> "
                    f"{'OBSTACLE' if qr_cam_mode == QR_CAM_MODE_OBSTACLE else 'QR'}"
                )

            if events.qr_reset:
                print("[RX] Received MSG_QR_RESET (0x06) from lower board. Resetting QR scanner.")
                trigger_qr_reset()

            for raw_tc in events.task_codes:
                accepted, tc, reason = rx_task_limiter.try_accept(raw_tc)
                if accepted and tc is not None:
                    last_task_code = tc
                    qr_confirmed = True
                    qr_send_until = 0.0
                    if task_display:
                        task_display.set_task_code(tc.raw)
                        cv2.imshow(WIN_DISPLAY, task_display.render_frame())
                    print(
                        f"[RX TaskCode] Accepted ({rx_task_limiter.accepted_count}/"
                        f"{rx_task_limiter.max_accepts}): {tc.raw}"
                    )
                elif reason == "invalid":
                    print(f"[RX TaskCode] Invalid task code ignored: {raw_tc!r}")
                elif reason == "limit_reached" and not rx_limit_warned:
                    print(
                        f"[RX TaskCode] Reached max accepts ({rx_task_limiter.max_accepts}) "
                        "for this boot; ignoring further 0x07 frames."
                    )
                    rx_limit_warned = True

            if task_display:
                if events.set_pick is not None:
                    task_display.set_counts(pick=events.set_pick)
                    print(f"[RX Gripper] Set Pick: {events.set_pick}")
                elif events.pick_delta != 0:
                    task_display.increment_pick(events.pick_delta)
                    print(f"[RX Gripper] Pick {events.pick_delta:+d} -> Total: {task_display.pick_count}")

                if events.set_place is not None:
                    task_display.set_counts(place=events.set_place)
                    print(f"[RX Gripper] Set Place: {events.set_place}")
                elif events.place_delta != 0:
                    task_display.increment_place(events.place_delta)
                    print(f"[RX Gripper] Place {events.place_delta:+d} -> Total: {task_display.place_count}")

        # ── PHASE 1 / 2: QR camera (QR scanning or black obstacle detection) ──
        if qr_active and cam_qr:
            ret_qr, frame_qr = cam_qr.read()
            if not ret_qr or frame_qr is None:
                consecutive_qr_fails += 1
                if consecutive_qr_fails > 100:
                    print("[ERROR] QR camera failed continuously. Exiting.", file=sys.stderr)
                    break
                time.sleep(0.005)
            else:
                consecutive_qr_fails = 0
                if qr_cam_mode == QR_CAM_MODE_OBSTACLE:
                    obstacles, display_qr, _ = detect_black_obstacles(
                        frame_qr, obs_cfg, obs_homography,
                        zones=obs_zones, max_obstacles=2 if obs_zones else None,
                    )
                    draw_obstacles(display_qr, obstacles)
                    zone_summary = (
                        " | ".join(f"#{i}:{o.zone_name or 'outside'}" for i, o in enumerate(obstacles, 1))
                        if obs_zones and obstacles else f"Found: {len(obstacles)}"
                    )
                    draw_status(display_qr, f"QR-Cam: OBSTACLE | {zone_summary}")
                else:
                    obstacles = []
                    display_qr = frame_qr.copy()
                    if not qr_confirmed and not rx_task_limiter.active:
                        results, points = qr_detector.detectAndDecode(frame_qr)
                        if results:
                            for text, pt in zip(results, points):
                                tc = parse_task_code(text)
                                if tc.valid:
                                    if tc.raw == qr_candidate:
                                        qr_match_count += 1
                                    else:
                                        qr_candidate = tc.raw
                                        qr_match_count = 1
                                    print(f"[QR] Candidate: {tc.raw} ({qr_match_count}/3)")
                                    if qr_match_count >= 3:
                                        last_task_code = tc
                                        print(f"[QR] Confirmed: {tc.raw}. "
                                              f"Will broadcast for {args.qr_send_duration}s (every {args.qr_send_interval}s).")
                                        if task_display:
                                            task_display.set_task_code(tc.raw)
                                        if sender:
                                            sender.send_task_code(tc)  # immediate send
                                        last_qr_send_time = now
                                        qr_send_until = now + args.qr_send_duration
                                        task_code_sent = True
                                        qr_confirmed = True
                                        # Keep QR camera running so its window/stream stays live
                                        break

                                pts = pt.astype(int).reshape((-1, 1, 2))
                                cv2.polylines(display_qr, [pts], True, (0, 255, 0), 2)
                                cx, cy = pts[:, 0, :].mean(axis=0).astype(int)
                                cv2.putText(display_qr, f"QR: {text}", (cx, cy - 10),
                                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    draw_task_code(display_qr, last_task_code)
                cv2.imshow(WIN_QR, display_qr)

        # ── Block / Ring camera ────────────────────────────────────────────
        ret_block, frame_block = cam_block.read()
        if not ret_block or frame_block is None:
            consecutive_block_fails += 1
            if consecutive_block_fails > 100:
                print("[ERROR] Block camera failed continuously. Exiting.", file=sys.stderr)
                break
            time.sleep(0.005)
            continue
        consecutive_block_fails = 0

        # Optional hardware frame flips
        if args.flip_h and args.flip_v:
            frame_block = cv2.flip(frame_block, -1)
        elif args.flip_h:
            frame_block = cv2.flip(frame_block, 1)
        elif args.flip_v:
            frame_block = cv2.flip(frame_block, 0)

        hsv = cv2.cvtColor(frame_block, cv2.COLOR_BGR2HSV)
        display_block = frame_block.copy()
        blocks = []
        rings = []

        if mode == MODE_RING:
            rings = detect_rings(
                frame_block, hsv,
                min_radius=args.ring_min_radius,
                max_radius=args.ring_max_radius,
                min_color_area=args.ring_min_area,
                param2=args.ring_param2,
                digit_classifier=digit_classifier,
                max_rings=3,
                digit_min_conf=args.digit_min_conf,
            )
            draw_rings(display_block, rings)
            target_ids = [str(r.digit_id) if r.digit_id in (1, 2, 3) else "?" for r in rings]
            ring_desc = f" [{', '.join(target_ids)}]" if target_ids else ""
            status = f"Mode: RING (black){ring_desc} | Rings: {len(rings)}"
        else:
            active_target_colors = (
                set(last_task_code.batch1_colors + last_task_code.batch2_colors)
                if last_task_code.valid else None
            )
            blocks = detect_blocks(
                hsv,
                frame=frame_block,
                target_colors=active_target_colors,
                min_radius=args.block_min_radius,
                max_radius=args.block_max_radius,
                min_fill_ratio=args.block_min_fill,
                min_circularity=args.block_min_circularity,
                min_aspect_ratio=args.block_min_aspect,
            )
            draw_blocks(display_block, blocks)
            status = f"Mode: BLOCK | Blocks: {len(blocks)}"

        # Serial status indicator
        if sender and sender.link:
            status += f" | Serial: {args.serial_port}"
        elif not args.no_serial:
            status += " | Serial: disconnected"
        else:
            status += " | Serial: off"

        # QR / task-code / obstacle status indicator
        if qr_active and qr_cam_mode == QR_CAM_MODE_OBSTACLE:
            status += f" | QR-Cam: OBSTACLE ({len(obstacles)})"
        elif qr_active and not qr_confirmed:
            status += f" | QR: scanning ({qr_match_count}/3)"
        elif last_task_code.valid and now < qr_send_until:
            remaining = qr_send_until - now
            status += f" | TaskCode: broadcasting ({remaining:.1f}s left)"
        elif last_task_code.valid:
            status += f" | TaskCode: done ({last_task_code.raw})"
        else:
            status += " | QR: off"

        draw_status(display_block, status)
        cv2.imshow(WIN_BLOCK, display_block)

        if task_display:
            disp_frame = task_display.render_frame()
            cv2.imshow(WIN_DISPLAY, disp_frame)

        # ── Periodic task-code broadcast (e.g. 0.1s interval while within 5.0s window) ──
        if sender and last_task_code.valid and now < qr_send_until:
            if now - last_qr_send_time >= args.qr_send_interval:
                sender.send_task_code(last_task_code)
                last_qr_send_time = now

        # ── Periodic send or console log (rate-limited by send_interval) ────
        if now - last_send_time >= args.send_interval:
            if sender:
                # Always send periodic detection status (count=0 acts as heartbeat/clear frame)
                if mode == MODE_RING:
                    sender.send_rings(rings)
                else:
                    sender.send_blocks(blocks)
            else:
                # No-serial mode: print live detections to terminal
                if mode == MODE_RING:
                    if rings:
                        desc_list = [
                            f"Target #{r.digit_id}(conf={r.confidence:.2f})@({r.cx},{r.cy},r={r.radius})"
                            if r.digit_id in (1, 2, 3) else f"Ring unknown@({r.cx},{r.cy},r={r.radius})"
                            for r in rings
                        ]
                        print(f"[Vision RING] {len(rings)} ring(s): {', '.join(desc_list)}")
                    else:
                        print("[Vision RING] 0 ring(s): none")
                else:
                    if blocks:
                        desc_list = [f"{b.color}@({b.cx},{b.cy},r={b.radius})" for b in blocks]
                        print(f"[Vision BLOCK] {len(blocks)} block(s): {', '.join(desc_list)}")
                    else:
                        print("[Vision BLOCK] 0 block(s): none")
            if qr_active and qr_cam_mode == QR_CAM_MODE_OBSTACLE:
                if sender and obs_zones:
                    for o in obstacles:
                        if o.zone_id is not None and OBSTACLE_ZONE_MIN <= o.zone_id <= OBSTACLE_ZONE_MAX:
                            sender.send_obstacle_zone(o.zone_id)
                if obstacles:
                    obs_desc = ", ".join(
                        (f"[{o.zone_name or 'outside'}] " if obs_zones else "")
                        + f"W={o.width} H={o.height} A={o.area:.0f} Base=({o.base_x},{o.base_y})"
                        + (f" TD=({o.topdown_xy[0]:.0f},{o.topdown_xy[1]:.0f})" if o.topdown_xy else "")
                        for o in obstacles
                    )
                    print(f"[Vision OBSTACLE] {len(obstacles)} obstacle(s): {obs_desc}")
                else:
                    print("[Vision OBSTACLE] 0 obstacle(s): none")
            last_send_time = now

        # ── Keyboard ─────────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == 27:          # ESC
            break
        elif key == ord("m"):  # toggle mode manually
            mode = MODE_BLOCK if mode == MODE_RING else MODE_RING
            print(f"[key] Mode -> {'RING' if mode == MODE_RING else 'BLOCK'}")
        elif key == ord("o"):  # toggle qr-camera mode manually (QR / OBSTACLE)
            qr_cam_mode = (
                QR_CAM_MODE_QR if qr_cam_mode == QR_CAM_MODE_OBSTACLE else QR_CAM_MODE_OBSTACLE
            )
            obstacles = []
            print(
                f"[key] QR Cam Mode -> "
                f"{'OBSTACLE' if qr_cam_mode == QR_CAM_MODE_OBSTACLE else 'QR'}"
            )
        elif key == ord("r"):  # manual reset QR code scanning
            print("[key] Manual QR reset triggered.")
            trigger_qr_reset()
        elif key == ord("p"):  # print current detections
            if mode == MODE_RING:
                if rings:
                    print(f"[Current Detections: {len(rings)} Ring(s)]")
                    for r in rings:
                        target_str = f"Target #{r.digit_id} (conf={r.confidence:.2f})" if r.digit_id in (1, 2, 3) else "unknown digit"
                        print(f"  ring [{r.color:5s}] {target_str:25s} center=({r.cx:4d},{r.cy:4d}) r={r.radius:3d}")
                else:
                    print("  [Vision RING] No rings detected in current frame.")
            else:
                if blocks:
                    print(f"[Current Detections: {len(blocks)} Block(s)]")
                    for b in blocks:
                        print(f"  block [{b.color:9s}] center=({b.cx:4d},{b.cy:4d}) r={b.radius:3d}")
                else:
                    print("  [Vision BLOCK] No blocks detected in current frame.")
            if qr_active and qr_cam_mode == QR_CAM_MODE_OBSTACLE:
                if sender and obs_zones:
                    for o in obstacles:
                        if o.zone_id is not None and OBSTACLE_ZONE_MIN <= o.zone_id <= OBSTACLE_ZONE_MAX:
                            sender.send_obstacle_zone(o.zone_id)
                if obstacles:
                    print(f"[Current Detections: {len(obstacles)} Obstacle(s)]")
                    for idx, o in enumerate(obstacles, start=1):
                        td_str = (
                            f" td=({o.topdown_xy[0]:.1f},{o.topdown_xy[1]:.1f})"
                            if o.topdown_xy else ""
                        )
                        print(f"  obstacle #{idx} {o.width}x{o.height} area={o.area:.0f} "
                              f"base=({o.base_x},{o.base_y}){td_str}")
                else:
                    print("  [Vision OBSTACLE] No obstacles detected in current frame.")
        elif key in (ord("1"), ord("+"), ord("=")):
            if task_display:
                task_display.increment_pick(1)
                print(f"[Key] Pick +1 -> Total: {task_display.pick_count}")
        elif key in (ord("2"), ord("]")):
            if task_display:
                task_display.increment_place(1)
                print(f"[Key] Place +1 -> Total: {task_display.place_count}")
        elif key in (ord("3"), ord("-"), ord("_")):
            if task_display:
                task_display.increment_pick(-1)
                print(f"[Key] Pick -1 -> Total: {task_display.pick_count}")
        elif key in (ord("4"), ord("[")):
            if task_display:
                task_display.increment_place(-1)
                print(f"[Key] Place -1 -> Total: {task_display.place_count}")
        elif key == ord("f"):
            if task_display:
                task_display.fullscreen = not task_display.fullscreen
                prop = cv2.WINDOW_FULLSCREEN if task_display.fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(WIN_DISPLAY, cv2.WND_PROP_FULLSCREEN, prop)
                if not task_display.fullscreen:
                    cv2.resizeWindow(WIN_DISPLAY, 1280, 720)
                print(f"[Key] Display Fullscreen -> {task_display.fullscreen}")

    # ── Cleanup ──────────────────────────────────────────────────────────────
    if sender:
        sender.close()
    if cam_qr and qr_active:
        cam_qr.stop()
    cam_block.stop()
    cv2.destroyAllWindows()
    print("Exited.")
