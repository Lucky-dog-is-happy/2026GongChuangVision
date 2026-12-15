"""上位机主程序：命令行与 YAML 配置解析 + 双目多模式状态机主循环。

状态机流转说明
──────────────
PHASE 1  二维码扫描阶段（qr_active=True 且 qr_cam_mode==QR_CAM_MODE_QR）
  - QR 摄像头（默认由 config.yaml 指定）扫描任务码，连续 3 帧一致才确认；
  - 块摄像头（默认 /dev/video0 或 config.yaml 指定）同步在 MODE_BLOCK 下检测物块；
  - 一旦 QR 确认（或收到下位机 0x07 任务码）：
      • 立即调用 `send_task_code()` 上报一次；
      • 设定广播截止时间戳 `qr_send_until = now + qr_send_duration`；
      • 置 `qr_confirmed = True` 停止识别（摄像头画面常显不关闭）。

PHASE 2  任务码定时广播 + 物块/障碍物持续检测
  - 在 `now < qr_send_until` 期间每隔 `qr_send_interval`（默认 0.1s）重发一次任务码；
  - 超时后停止任务码发送，维持常态化目标检测与串口心跳上报。

PHASE 3  物块检测模式（MODE_BLOCK = 0）
  - 定期通过 `send_blocks()` 上报最多 3 个物块（无物块时发 count=0 保心跳）；
  - 收到下位机 `MSG_MODE_CMD(MODE_RING=1)` 或按键 `m` 时切换至圆环模式。

PHASE 4  黑色圆环与数字检测模式（MODE_RING = 1）
  - 定期识别环内数字 1/2/3 并通过 `send_rings()` 上报；
  - 收到下位机 `MSG_MODE_CMD(MODE_BLOCK=0)` 或按键 `m` 时切回物块模式。

QR 摄像头扩展模式（MSG_QR_CAM_MODE_CMD = 0x08）
  - 收到 0x08(1) 或按 `o` 键时，QR 摄像头切换为黑色圆柱障碍物检测模式，
    结合 `ipm_calibration.json` 与 `track_zones.yaml` 计算俯视分区并上报 0x09。

使用示例:
    >>> from upper_machine.main import build_parser, parse_camera_src
    >>> parse_camera_src("0"), parse_camera_src("/dev/video20")
    (0, '/dev/video20')
    >>> parser = build_parser()
    >>> args = parser.parse_args(["--no-serial", "--no-qr", "--no-display"])
    >>> # 在终端运行完整系统：
    >>> # uv run python run_upper.py --calib ipm_calibration.json --zones track_zones.yaml
"""

# ── 标准库与环境变量初始化（关闭多余 Qt/OpenCV 日志，强制 X11 后端） ──────────
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import sys
import threading
import time

os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["QT_LOGGING_RULES"] = "qt.qpa.fonts.warning=false"

import cv2
import numpy as np

# ── 包内功能模块导入 ──────────────────────────────────────────────────────────
from .block_tracker import BlockMotionTracker
from .camera import ThreadedCamera
from .config import (
    BLOCK_MAX_CY,
    MAX_BLOCK_RADIUS,
    MIN_BLOCK_RADIUS,
    TaskCode,
    YOLO_CONF_THRESH,
    YOLO_INPUT_SIZE,
    YOLO_IOU_THRESH,
    YOLO_MODEL_PATH,
)
from .detection import detect_rings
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
    QR_CAM_MODE_OBSTACLE_1,
    QR_CAM_MODE_OBSTACLE_2,
    QR_CAM_MODE_QR,
    SerialSender,
    TaskRxLimiter,
    zone_id_to_grid,
)
from .status_display import TaskDisplay
from .screen_serial import ScreenSerialConfig, ScreenSerialDisplay
from .yaml_config import load_yaml_file
from .yolo_block import YoloBlockDetector

# DEFAULT_CONFIG_PATH: 仓库根目录默认 config.yaml 路径
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@dataclass
class ObstacleProfile:
    """单个启动区对应的障碍物检测、IPM 俯视矩阵与赛道多边形分区配置集合。"""
    slot: int
    cfg: ObstacleDetectorConfig
    homography: np.ndarray
    td_size: tuple[int, int]
    zones: list[ZonePolygon]
    calib_path: Path | None = None
    zones_path: Path | None = None


def _is_obstacle_mode(qr_cam_mode: int) -> bool:
    """判断 QR 摄像头当前是否处于任意启动区的黑色障碍物检测模式（1 或 2）。"""
    return qr_cam_mode in (QR_CAM_MODE_OBSTACLE_1, QR_CAM_MODE_OBSTACLE_2)


def _qr_cam_mode_label(qr_cam_mode: int) -> str:
    """返回 QR 摄像头工作模式的可读标签。"""
    if qr_cam_mode == QR_CAM_MODE_OBSTACLE_1:
        return "OBSTACLE-Z1"
    if qr_cam_mode == QR_CAM_MODE_OBSTACLE_2:
        return "OBSTACLE-Z2"
    return "QR"


def _parse_initial_qr_cam_mode(val: str) -> int:
    """将命令行/YAML 字符串模式映射为 QR 摄像头整数模式常量（0/1/2）。"""
    norm = str(val).strip().lower()
    if norm in ("obstacle", "obstacle1", "1"):
        return QR_CAM_MODE_OBSTACLE_1
    if norm in ("obstacle2", "2"):
        return QR_CAM_MODE_OBSTACLE_2
    return QR_CAM_MODE_QR


def _resolve_existing_file(raw_path: str | None, root_dir: Path) -> Path | None:
    """解析路径（优先当前工作目录，其次仓库根目录），仅当文件实际存在时返回 Path。"""
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.exists():
        return p
    if not p.is_absolute():
        candidate = root_dir / p
        if candidate.exists():
            return candidate
    return None


def _build_obstacle_profile(
    slot: int,
    yaml_cfg: dict,
    root_dir: Path,
    calib_arg: str | None,
    zones_arg: str | None,
    frame_size: tuple[int, int],
    *,
    explicit_calib: bool = False,
    explicit_zones: bool = False,
) -> ObstacleProfile:
    """加载指定启动区（1 或 2）的标定 JSON 与分区 YAML，构建障碍物检测上下文。"""
    cfg = ObstacleDetectorConfig.from_dict(yaml_cfg)
    calib_file = _resolve_existing_file(calib_arg, root_dir)
    zones_file = _resolve_existing_file(zones_arg, root_dir)

    if explicit_calib and calib_arg and calib_file is None:
        print(f"[WARN] Start zone {slot} calib file not found: {calib_arg}", file=sys.stderr)
    if explicit_zones and zones_arg and zones_file is None:
        print(f"[WARN] Start zone {slot} zones file not found: {zones_arg}", file=sys.stderr)

    # 若未找到指定标定文件但存在对应分区文件且尺寸与 config.yaml 不匹配，尝试自动匹配根目录下默认标定
    if calib_file is None and zones_file is not None:
        z_data = load_yaml_file(zones_file)
        zw, zh = int(z_data.get("image_width", 0)), int(z_data.get("image_height", 0))
        persp_cfg = (yaml_cfg or {}).get("perspective", {}) or {}
        pw, ph = int(persp_cfg.get("out_width", 0)), int(persp_cfg.get("out_height", 0))
        for fallback_name in (f"ipm_calibration{slot}.json", f"ipm_calibration_{slot}.json", "ipm_calibration.json"):
            candidate = root_dir / fallback_name
            if (zw, zh) != (pw, ph) and candidate.exists():
                calib_file = candidate
                break

    if calib_file is not None:
        apply_ipm_obstacle_overrides(cfg, calib_file)
        homography, (td_w, td_h) = build_homography_from_ipm_json(calib_file, frame_size)
    else:
        homography, (td_w, td_h) = build_perspective_homography(yaml_cfg)

    zones: list[ZonePolygon] = (
        load_zones_from_yaml(zones_file, (td_w, td_h)) if zones_file is not None else []
    )
    return ObstacleProfile(
        slot=slot,
        cfg=cfg,
        homography=homography,
        td_size=(td_w, td_h),
        zones=zones,
        calib_path=calib_file,
        zones_path=zones_file,
    )


def parse_camera_src(val: str) -> int | str:
    """解析摄像头参数：纯数字字符串转为整数索引（如 '0' -> 0），否则保留设备路径字符串。

    参数:
        val (str): 摄像头标识字符串（如 '0' 或 '/dev/video20'）。

    返回值:
        int | str: 适用于 `cv2.VideoCapture()` 的设备索引或设备路径。
    """
    val = str(val).strip()
    if val.isdigit():
        return int(val)
    return val


def _yaml_defaults(cfg: dict) -> dict:
    """将 `config.yaml` 各分节字段扁平映射为 `argparse` 参数目标名（dest）的默认值字典。

    参数:
        cfg (dict): 从 YAML 文件加载的配置字典。

    返回值:
        dict: 过滤掉 None 值后的 `{arg_dest: value}` 默认值映射表。
    """
    if not cfg:
        return {}
    cam = cfg.get("camera", {}) or {}
    ser = cfg.get("serial", {}) or {}
    mode_sec = cfg.get("mode", {}) or {}
    disp = cfg.get("display", {}) or {}
    screen_sec = cfg.get("screen_serial", {}) or {}
    blk = cfg.get("block", {}) or {}
    yolo_sec = cfg.get("yolo", {}) or {}
    ring = cfg.get("ring", {}) or {}
    sz = cfg.get("start_zones", {}) or {}
    sz1 = sz.get("zone1", {}) or {}
    sz2 = sz.get("zone2", {}) or {}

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
        "calib": sz1.get("calib"),
        "zones": sz1.get("zones"),
        "calib_2": sz2.get("calib"),
        "zones_2": sz2.get("zones"),
        "show_cameras": disp.get("show_cameras"),
        "no_display": disp.get("no_display"),
        "no_fullscreen": disp.get("no_fullscreen"),
        "screen_port": screen_sec.get("port"),
        "screen_baudrate": screen_sec.get("baudrate"),
        "no_screen": (
            (not bool(screen_sec.get("enabled")))
            if "enabled" in screen_sec and screen_sec.get("enabled") is not None
            else None
        ),
        "yolo_model": yolo_sec.get("model"),
        "yolo_conf": yolo_sec.get("conf"),
        "yolo_iou": yolo_sec.get("iou"),
        "yolo_imgsz": yolo_sec.get("imgsz"),
        "block_min_radius": blk.get("min_radius"),
        "block_max_radius": blk.get("max_radius"),
        "block_max_cy": blk.get("max_cy"),
        "block_move_threshold": blk.get("move_threshold_px"),
        "block_move_window": blk.get("move_window_sec"),
        "ring_min_radius": ring.get("min_radius"),
        "ring_max_radius": ring.get("max_radius"),
        "ring_min_area": ring.get("min_area"),
        "ring_param2": ring.get("param2"),
        "digit_min_conf": ring.get("digit_min_conf"),
    }
    return {k: v for k, v in mapping.items() if v is not None}


def build_parser(yaml_cfg: dict | None = None, config_path: Path | None = None) -> argparse.ArgumentParser:
    """构建上位机 CLI 参数解析器，并用 `yaml_cfg` 覆盖硬编码默认参数（命令行参数优先级最高）。

    参数:
        yaml_cfg (dict | None): 预先加载的 YAML 配置字典。
        config_path (Path | None): 配置文件路径，用于显示在 `--config` 默认值中。

    返回值:
        argparse.ArgumentParser: 配置完成的命令行参数解析器。
    """
    parser = argparse.ArgumentParser(description="Upper machine: QR + color block/black-ring detector")

    parser.add_argument("--config", type=str,
                        default=str(config_path or DEFAULT_CONFIG_PATH),
                        help="Path to YAML config file (default: config.yaml)")

    # ── 摄像头设备与分辨率参数 ──
    parser.add_argument("--qr-camera", type=str, default="4",
                        help="Camera index or path for QR scanning (default '0')")
    parser.add_argument("--block-camera", type=str, default="/dev/video0",
                        help="Camera index or path for block/ring detection (default '/dev/video0')")
    parser.add_argument("--no-qr", action="store_true",
                        help="Disable QR camera (single-camera mode: only serial + block camera)")
    parser.add_argument("--width", type=int, default=640, help="Frame width")
    parser.add_argument("--height", type=int, default=480, help="Frame height")

    # ── 串口通信参数 ──
    parser.add_argument("--serial-port", type=str, default="/dev/ttyS1",
                        help="Serial port (default '/dev/ttyS1')")
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--no-serial", action="store_true", help="Disable serial output")
    parser.add_argument("--list-ports", action="store_true",
                        help="List available serial ports and exit")
    parser.add_argument("--send-interval", type=float, default=0.5,
                        help="Seconds between serial sends (default 0.5)")

    # ── 任务码广播节奏参数 ──
    parser.add_argument("--qr-send-interval", type=float, default=0.1,
                        help="Seconds between task-code serial sends during broadcast (default 0.1)")
    parser.add_argument("--qr-send-duration", type=float, default=5.0,
                        help="Seconds to keep sending task-code after QR confirmed (default 5.0). "
                             "Set 0 to send only once immediately.")

    # ── 初始工作模式与障碍物标定/分区文件 ──
    parser.add_argument("--mode", choices=["block", "ring"], default="block",
                        help="Initial detection mode (lower board overrides via serial)")
    parser.add_argument("--qr-cam-mode", choices=["qr", "obstacle", "obstacle1", "obstacle2"], default="qr",
                        help="Initial qr-camera mode: qr (0), obstacle/obstacle1 (1), or obstacle2 (2) (lower board overrides via 0x08)")
    parser.add_argument("--calib", "--calib-1", dest="calib", type=str, default=None,
                        help="Start zone 1 ipm_calibration JSON path (for 0x08=1)")
    parser.add_argument("--zones", "--zones-1", dest="zones", type=str, default=None,
                        help="Start zone 1 polygon_zones YAML path (for 0x08=1)")
    parser.add_argument("--calib-2", dest="calib_2", type=str, default=None,
                        help="Start zone 2 ipm_calibration JSON path (for 0x08=2)")
    parser.add_argument("--zones-2", dest="zones_2", type=str, default=None,
                        help="Start zone 2 polygon_zones YAML path (for 0x08=2)")

    # ── 物块检测参数（YOLO ONNX + 固定时间窗位移追踪） ──
    parser.add_argument("--yolo-model", type=str, default=str(YOLO_MODEL_PATH),
                        help="Path to YOLO ONNX model for block detection")
    parser.add_argument("--yolo-conf", type=float, default=YOLO_CONF_THRESH,
                        help="YOLO confidence threshold (default 0.35)")
    parser.add_argument("--yolo-iou", type=float, default=YOLO_IOU_THRESH,
                        help="YOLO NMS IoU threshold (default 0.45)")
    parser.add_argument("--yolo-imgsz", type=int, default=YOLO_INPUT_SIZE,
                        help="YOLO square input size (default 320)")
    parser.add_argument("--block-min-radius", type=int, default=MIN_BLOCK_RADIUS)
    parser.add_argument("--block-max-radius", type=int, default=MAX_BLOCK_RADIUS)
    parser.add_argument("--block-max-cy", type=int, default=BLOCK_MAX_CY,
                        help="Bottom y-cutoff at 480p to ignore chassis shadow (0=disabled)")
    parser.add_argument("--block-move-threshold", type=float, default=6.0,
                        help="Displacement threshold (px) within time window to flag block as moved (default 6.0)")
    parser.add_argument("--block-move-window", type=float, default=0.5,
                        help="Fixed time window (seconds) for block motion detection (default 0.5)")

    # ── 黑色圆环与数字检测参数 ──
    parser.add_argument("--ring-min-radius", type=int, default=25,
                        help="Min ring radius (px, default 25, supports elevated distant camera)")
    parser.add_argument("--ring-max-radius", type=int, default=220)
    parser.add_argument("--ring-min-area", type=int, default=40,
                        help="Min black pixel count inside ring annulus (default 40, adaptive for small/elevated rings)")
    parser.add_argument("--ring-param2", type=float, default=0.62,
                        help="HoughCircles param2 (circle perfectness, 0~1, default 0.62, tolerant to perspective ellipse)")
    parser.add_argument("--digit-min-conf", type=float, default=0.55,
                        help="Min confidence threshold for digit recognition (default: 0.55)")

    # ── 图像翻转参数 ──
    parser.add_argument("--flip-h", action="store_true",
                        help="Horizontally flip camera frame (for mirrored cameras)")
    parser.add_argument("--flip-v", action="store_true",
                        help="Vertically flip camera frame (for inverted mounting)")

    # ── 摄像头预览窗与 HDMI 大屏状态面板开关（默认开启双摄预览、关闭 HDMI 看板；无屏可传 --no-show-cameras） ──
    parser.add_argument("--show-cameras", "--preview", dest="show_cameras", action="store_true",
                        help="Show OpenCV preview windows for QR/obstacle and block/ring cameras (enabled by default)")
    parser.add_argument("--no-show-cameras", "--no-preview", dest="show_cameras", action="store_false",
                        help="Disable OpenCV camera preview windows (for headless deployment)")
    parser.add_argument("--hdmi", "--display", dest="no_display", action="store_false",
                        help="Enable HDMI full-screen Task & Gripper Status Monitor (disabled by default)")
    parser.add_argument("--no-display", "--no-hdmi", dest="no_display", action="store_true",
                        help="Disable HDMI Task & Gripper Status Monitor (default)")
    parser.add_argument("--no-fullscreen", action="store_true",
                        help="Run status display in windowed mode instead of fullscreen")

    # ── 淘晶驰串口屏直连参数（默认开启，独立串口） ──
    parser.add_argument("--screen-port", type=str, default="/dev/ttyS3",
                        help="Dedicated serial port for TJC HMI screen (default '/dev/ttyS3')")
    parser.add_argument("--screen-baudrate", type=int, default=115200,
                        help="Serial screen baudrate (default 115200)")
    parser.add_argument("--no-screen", action="store_true",
                        help="Disable direct serial screen output")
    parser.set_defaults(no_display=True, show_cameras=True)
    if yaml_cfg:
        defaults = _yaml_defaults(yaml_cfg)
        if "qr_camera" in defaults:
            defaults["qr_camera"] = str(defaults["qr_camera"])
        if "block_camera" in defaults:
            defaults["block_camera"] = str(defaults["block_camera"])
        parser.set_defaults(**defaults)
    return parser


def main(argv: list[str] | None = None):
    """上位机程序主入口：解析配置、初始化硬件、执行视觉检测与串口交互主循环。

    参数:
        argv (list[str] | None): 可选命令行参数列表（用于单测注入）；None 时读取 `sys.argv`。
    """
    # ── 1. 预解析 `--config` 路径并加载 YAML 默认配置 ─────────────────────────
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

    # ── 2. 若指定 `--list-ports` 则打印系统串口列表并退出 ──────────────────────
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

    # 解析摄像头设备标识（整数索引或 /dev/video* 路径）
    qr_cam_src = parse_camera_src(args.qr_camera)
    block_cam_src = parse_camera_src(args.block_camera)

    # ── 3. 初始化 QR / 障碍物摄像头（避免与块摄像头设备号冲突） ────────────────
    qr_detector = None              # WeChat 二维码检测器实例
    cam_qr: ThreadedCamera | None = None  # QR 摄像头线程读取器
    qr_active = False               # QR 摄像头是否成功打开并处于工作态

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

    # ── 4. 初始化物料/圆环主摄像头 ─────────────────────────────────────────────
    cam_block = ThreadedCamera(block_cam_src, args.width, args.height)
    if not cam_block.start():
        print(f"[ERROR] Cannot open block camera {block_cam_src}", file=sys.stderr)
        if cam_qr and qr_active:
            cam_qr.stop()
        sys.exit(1)

    qr_info_str = f"{qr_cam_src} (active)" if qr_active else "disabled"
    print(f"Cameras: QR={qr_info_str} | Block={block_cam_src}")

    # ── 5. 初始化 RDLC 串口通信 ────────────────────────────────────────────────
    sender: SerialSender | None = None
    if not args.no_serial and args.serial_port:
        sender = SerialSender(args.serial_port, args.baudrate)
        sender.open()
    else:
        print("Serial disabled.")

    # ── 6. 初始化 YOLO 物块检测器、数字分类器、物块运动跟踪器、双启动区障碍物标定与多边形分区 ──
    block_detector = YoloBlockDetector(
        model_path=args.yolo_model,
        conf=args.yolo_conf,
        iou=args.yolo_iou,
        input_size=args.yolo_imgsz,
        min_radius=args.block_min_radius,
        max_radius=args.block_max_radius,
        max_cy=args.block_max_cy,
    )
    digit_classifier = DigitClassifier()
    block_tracker = BlockMotionTracker(
        move_threshold_px=args.block_move_threshold,
        window_sec=args.block_move_window,
    )
    root_dir = Path(__file__).resolve().parent.parent
    raw_argv = argv if argv is not None else sys.argv[1:]
    explicit_calib1 = any(a == "--calib" or a == "--calib-1" or a.startswith("--calib=") or a.startswith("--calib-1=") for a in raw_argv)
    explicit_zones1 = any(a == "--zones" or a == "--zones-1" or a.startswith("--zones=") or a.startswith("--zones-1=") for a in raw_argv)
    explicit_calib2 = any(a == "--calib-2" or a.startswith("--calib-2=") for a in raw_argv)
    explicit_zones2 = any(a == "--zones-2" or a.startswith("--zones-2=") for a in raw_argv)

    profile_1 = _build_obstacle_profile(
        1,
        yaml_cfg,
        root_dir,
        args.calib,
        args.zones,
        (args.width, args.height),
        explicit_calib=explicit_calib1,
        explicit_zones=explicit_zones1,
    )
    profile_2 = _build_obstacle_profile(
        2,
        yaml_cfg,
        root_dir,
        args.calib_2,
        args.zones_2,
        (args.width, args.height),
        explicit_calib=explicit_calib2,
        explicit_zones=explicit_zones2,
    )
    if profile_2.calib_path is None and profile_2.zones_path is None:
        # 若尚未配置启动区 2 专属标定或分区文件，安全回退到启动区 1 的上下文
        profile_2 = ObstacleProfile(
            slot=2,
            cfg=profile_1.cfg,
            homography=profile_1.homography,
            td_size=profile_1.td_size,
            zones=profile_1.zones,
            calib_path=profile_1.calib_path,
            zones_path=profile_1.zones_path,
        )
    obs_profiles: dict[int, ObstacleProfile] = {
        QR_CAM_MODE_OBSTACLE_1: profile_1,
        QR_CAM_MODE_OBSTACLE_2: profile_2,
    }
    for slot_id, prof in obs_profiles.items():
        c_desc = prof.calib_path.name if prof.calib_path else "config.yaml:perspective"
        z_desc = f"{prof.zones_path.name} ({len(prof.zones)} zone(s))" if prof.zones_path else "none"
        print(f"Obstacle Profile {slot_id} (0x08={slot_id}): calib={c_desc} | zones={z_desc}")

    # ── 7. 创建可选摄像头预览窗口、可选 HDMI 状态看板及淘晶驰串口屏 ─────────
    WIN_QR = "QR / Obstacle Camera (ESC=quit, o=qr/obs, m=block/ring)"
    WIN_BLOCK = "Block/Ring Camera (ESC=quit, m=toggle mode, p=print)"
    WIN_DISPLAY = "Task & Gripper Status Monitor"

    show_cameras = bool(args.show_cameras)
    if show_cameras:
        if qr_active:
            cv2.namedWindow(WIN_QR)
        cv2.namedWindow(WIN_BLOCK)
        print("Camera Preview Windows: ENABLED (default; pass --no-show-cameras or --no-preview to disable)")
    else:
        print("Camera Preview Windows: DISABLED (--no-show-cameras)")

    task_display: TaskDisplay | None = None
    if not args.no_display:
        task_display = TaskDisplay(fullscreen=not args.no_fullscreen, window_name=WIN_DISPLAY)
        # 约定：未识别到任务码前显示占位符 "---"
        task_display.set_task_code(None)
        cv2.namedWindow(WIN_DISPLAY, cv2.WINDOW_NORMAL)
        if not args.no_fullscreen:
            cv2.setWindowProperty(WIN_DISPLAY, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(WIN_DISPLAY, 1280, 720)
        print(f"Status Display (HDMI UI): ENABLED ({'FULLSCREEN' if not args.no_fullscreen else 'WINDOWED'})")
    else:
        print("Status Display (HDMI UI): DISABLED (default; pass --hdmi or --display to enable)")

    has_gui = show_cameras or (task_display is not None)

    screen_display: ScreenSerialDisplay | None = None
    if not args.no_screen and args.screen_port:
        screen_cfg = ScreenSerialConfig.from_yaml_dict(yaml_cfg.get("screen_serial"))
        screen_cfg.port = args.screen_port
        screen_cfg.baudrate = args.screen_baudrate
        candidate_screen = ScreenSerialDisplay(screen_cfg)
        if candidate_screen.open():
            screen_display = candidate_screen
            screen_display.update(None, 0, 0, force=True)
    else:
        print("Serial Screen: DISABLED (--no-screen)")

    # ── 8. 初始化状态机运行时变量 ─────────────────────────────────────────────
    last_task_code = TaskCode()   # 当前生效的任务码对象
    pick_count = 0                # 当前抓取次数统计（独立于 HDMI 看板，供串口屏同步）
    place_count = 0               # 当前放置次数统计（独立于 HDMI 看板，供串口屏同步）
    qr_candidate = ""             # 连续帧防抖候选任务码文本
    qr_match_count = 0            # 同一候选文本连续命中帧数（满 3 帧确认）
    qr_send_until = 0.0           # 任务码串口广播截止时间戳（秒）
    last_qr_send_time = 0.0       # 上次广播任务码的时间戳（秒）
    task_code_sent = False        # 是否已至少发送过一次任务码

    last_send_time = 0.0          # 上次发送物块/圆环/障碍物结果的时间戳
    consecutive_block_fails = 0   # 块摄像头连续读帧失败计数器
    consecutive_qr_fails = 0      # QR 摄像头连续读帧失败计数器
    qr_confirmed = False          # 二维码是否已确认（确认后停止识别但保持画面常显）
    rx_task_limiter = TaskRxLimiter(MAX_TASK_RX_PER_BOOT)  # 下位机 0x07 任务码限流锁
    rx_limit_warned = False       # 是否已打印过 0x07 配额耗尽警告
    mode = MODE_RING if args.mode == "ring" else MODE_BLOCK
    qr_cam_mode = _parse_initial_qr_cam_mode(args.qr_cam_mode)
    obstacles: list[ObstacleInfo] = []  # 当前帧检测到的黑色障碍物列表

    def sync_ui_displays():
        """同步任务码与抓取/放置计数到已启用的 HDMI 看板和串口屏。"""
        code_text = last_task_code.raw if last_task_code.valid else None
        if task_display:
            task_display.set_task_code(code_text)
            task_display.set_counts(pick=pick_count, place=place_count)
        if screen_display:
            screen_display.update(code_text, pick_count, place_count)

    def trigger_qr_reset():
        """复位二维码识别状态与下位机任务码锁定标志，恢复 QR 扫描（保持 0x07 总配额不重置）。"""
        nonlocal qr_active, last_task_code, qr_candidate, qr_match_count
        nonlocal qr_send_until, last_qr_send_time, task_code_sent, qr_confirmed
        nonlocal qr_cam_mode
        # 同时清空本地任务码状态、切回 QR 识别模式并解除 0x07 活跃优先锁
        last_task_code = TaskCode()
        qr_candidate = ""
        qr_match_count = 0
        qr_send_until = 0.0
        last_qr_send_time = 0.0
        task_code_sent = False
        qr_confirmed = False
        qr_cam_mode = QR_CAM_MODE_QR
        rx_task_limiter.reset_active()
        sync_ui_displays()
        if args.no_qr or cam_qr is None:
            print("[QR Reset] Cleared task code state (QR camera is disabled via --no-qr).")
            return
        if not qr_active:
            if show_cameras:
                cv2.namedWindow(WIN_QR)
            qr_active = cam_qr.start()
            if qr_active:
                print(f"[QR Reset] QR camera re-activated and state cleared.")
            else:
                print(f"[QR Reset ERROR] Failed to re-open QR camera {qr_cam_src}.", file=sys.stderr)
        else:
            print("[QR Reset] State cleared (QR camera was already scanning).")

    stop_requested = False
    prev_sigterm_handler = None
    if threading.current_thread() is threading.main_thread():
        def _handle_sigterm(_signum, _frame):
            nonlocal stop_requested
            stop_requested = True

        prev_sigterm_handler = signal.signal(signal.SIGTERM, _handle_sigterm)

    hints = (
        "ESC=quit  m=toggle mode  o=toggle qr/obstacle  p=print detections  r=reset QR"
        if has_gui
        else "Headless mode (Ctrl+C or SIGTERM to quit)"
    )
    print(f"Running. Initial mode={'RING' if mode == MODE_RING else 'BLOCK'}, "
          f"qr-cam={_qr_cam_mode_label(qr_cam_mode)}. "
          f"QR broadcast={args.qr_send_duration}s @ every {args.qr_send_interval}s.\n"
          f"{hints}", flush=True)

    # ════════════════════════════════════════════════════════════════════════
    #  主视觉循环 (MAIN LOOP)
    # ════════════════════════════════════════════════════════════════════════
    try:
        while not stop_requested:
            now = time.time()

            # ── A. 非阻塞轮询下位机串口指令（模式切换、复位、任务码下发、夹爪统计） ──
            if sender:
                events = sender.poll_events()
                if events.new_mode is not None and events.new_mode != mode:
                    mode = events.new_mode
                    if mode != MODE_BLOCK:
                        block_tracker.reset()
                    print(f"[RX] Mode -> {'RING' if mode == MODE_RING else 'BLOCK'}")

                if events.new_qr_cam_mode is not None and events.new_qr_cam_mode != qr_cam_mode:
                    qr_cam_mode = events.new_qr_cam_mode
                    obstacles = []
                    print(f"[RX] QR Cam Mode -> {_qr_cam_mode_label(qr_cam_mode)}")

                if events.qr_reset:
                    print("[RX] Received MSG_QR_RESET (0x06) from lower board. Resetting QR scanner.")
                    trigger_qr_reset()

                # 处理 0x07 下位机任务码上报（优先级高于摄像头扫描，受单次开机 5 次限额约束）
                for raw_tc in events.task_codes:
                    accepted, tc, reason = rx_task_limiter.try_accept(raw_tc)
                    if accepted and tc is not None:
                        last_task_code = tc
                        qr_confirmed = True
                        qr_send_until = 0.0
                        sync_ui_displays()
                        if task_display:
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

                # 同步更新本地抓取/放置次数，并刷新串口屏与 HDMI 看板
                if events.set_pick is not None:
                    pick_count = max(0, int(events.set_pick))
                    print(f"[RX Gripper] Set Pick: {pick_count}")
                elif events.pick_delta != 0:
                    pick_count = max(0, pick_count + events.pick_delta)
                    print(f"[RX Gripper] Pick {events.pick_delta:+d} -> Total: {pick_count}")

                if events.set_place is not None:
                    place_count = max(0, int(events.set_place))
                    print(f"[RX Gripper] Set Place: {place_count}")
                elif events.place_delta != 0:
                    place_count = max(0, place_count + events.place_delta)
                    print(f"[RX Gripper] Place {events.place_delta:+d} -> Total: {place_count}")

                if (events.set_pick is not None or events.pick_delta != 0
                        or events.set_place is not None or events.place_delta != 0):
                    sync_ui_displays()

            # ── B. QR 摄像头处理（二维码任务码识别 或 黑色圆柱障碍物检测） ──────────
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
                    if _is_obstacle_mode(qr_cam_mode):
                        active_prof = obs_profiles.get(qr_cam_mode, profile_1)
                        # 障碍物检测模式：按当前启动区选用对应的 IPM 投影与分区查找（有分区配置时最多保留前 2 个大目标）
                        obstacles, display_qr, _ = detect_black_obstacles(
                            frame_qr, active_prof.cfg, active_prof.homography,
                            zones=active_prof.zones, max_obstacles=2 if active_prof.zones else None,
                        )
                        if show_cameras:
                            draw_obstacles(display_qr, obstacles)
                            zone_summary = (
                                " | ".join(f"#{i}:{o.zone_name or 'outside'}" for i, o in enumerate(obstacles, 1))
                                if active_prof.zones and obstacles else f"Found: {len(obstacles)}"
                            )
                            draw_status(display_qr, f"QR-Cam: {_qr_cam_mode_label(qr_cam_mode)} | {zone_summary}")
                    else:
                        # 二维码识别模式：未确认且未被下位机 0x07 锁定时执行连续 3 帧一致防抖检测
                        obstacles = []
                        display_qr = frame_qr.copy() if show_cameras else None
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
                                            sync_ui_displays()
                                            if sender:
                                                sender.send_task_code(tc)  # 确认后立即发出第一帧
                                            last_qr_send_time = now
                                            qr_send_until = now + args.qr_send_duration
                                            task_code_sent = True
                                            qr_confirmed = True
                                            # 保持 QR 摄像头常开，仅停止继续解码
                                            break

                                    if show_cameras and display_qr is not None:
                                        pts = pt.astype(int).reshape((-1, 1, 2))
                                        cv2.polylines(display_qr, [pts], True, (0, 255, 0), 2)
                                        cx, cy = pts[:, 0, :].mean(axis=0).astype(int)
                                        cv2.putText(display_qr, f"QR: {text}", (cx, cy - 10),
                                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                        if show_cameras and display_qr is not None:
                            draw_task_code(display_qr, last_task_code)
                    if show_cameras and display_qr is not None:
                        cv2.imshow(WIN_QR, display_qr)

            # ── C. 物料/圆环主摄像头读帧与视觉检测 ──────────────────────────────────
            ret_block, frame_block = cam_block.read()
            if not ret_block or frame_block is None:
                consecutive_block_fails += 1
                if consecutive_block_fails > 100:
                    print("[ERROR] Block camera failed continuously. Exiting.", file=sys.stderr)
                    break
                time.sleep(0.005)
                continue
            consecutive_block_fails = 0

            # 可选硬件安装方向翻转矫正
            if args.flip_h and args.flip_v:
                frame_block = cv2.flip(frame_block, -1)
            elif args.flip_h:
                frame_block = cv2.flip(frame_block, 1)
            elif args.flip_v:
                frame_block = cv2.flip(frame_block, 0)

            display_block = frame_block.copy() if show_cameras else None
            blocks = []
            rings = []

            if mode == MODE_RING:
                block_tracker.reset()
                hsv = cv2.cvtColor(frame_block, cv2.COLOR_BGR2HSV)
                # 圆环检测 + 中心数字 1/2/3 分类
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
                if show_cameras and display_block is not None:
                    draw_rings(display_block, rings)
                    target_ids = [str(r.digit_id) if r.digit_id in (1, 2, 3) else "?" for r in rings]
                    ring_desc = f" [{', '.join(target_ids)}]" if target_ids else ""
                    status = f"Mode: RING (black){ring_desc} | Rings: {len(rings)}"
            else:
                # YOLO 彩色物块检测（若任务码已确认，传入颜色集合作为深蓝/天蓝强先验）
                active_target_colors = (
                    set(last_task_code.batch1_colors + last_task_code.batch2_colors)
                    if last_task_code.valid else None
                )
                blocks = block_detector.detect(
                    frame_block,
                    target_colors=active_target_colors,
                )
                block_tracker.update(blocks, now=now)
                if show_cameras and display_block is not None:
                    draw_blocks(display_block, blocks)
                    status = f"Mode: BLOCK (YOLO) | Blocks: {len(blocks)}"

            if show_cameras and display_block is not None:
                # 拼接底部状态栏（串口状态 + QR/广播/障碍物状态）
                if sender and sender.link:
                    status += f" | Serial: {args.serial_port}"
                elif not args.no_serial:
                    status += " | Serial: disconnected"
                else:
                    status += " | Serial: off"

                if qr_active and _is_obstacle_mode(qr_cam_mode):
                    status += f" | QR-Cam: {_qr_cam_mode_label(qr_cam_mode)} ({len(obstacles)})"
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

            # 刷新全屏任务与夹爪状态面板
            if task_display:
                disp_frame = task_display.render_frame()
                cv2.imshow(WIN_DISPLAY, disp_frame)

            # ── D. 周期性广播任务码（广播窗口期内按 qr_send_interval 定时重发） ────
            if sender and last_task_code.valid and now < qr_send_until:
                if now - last_qr_send_time >= args.qr_send_interval:
                    sender.send_task_code(last_task_code)
                    last_qr_send_time = now

            # ── E. 周期性串口上报检测结果（或无串口模式下打印终端日志） ─────────────
            if now - last_send_time >= args.send_interval:
                if sender:
                    # 即使无目标也固定发送 count=0 帧，充当心跳并清空下位机旧缓存
                    if mode == MODE_RING:
                        sender.send_rings(rings)
                    else:
                        sender.send_blocks(blocks)
                else:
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
                            desc_list = [
                                f"{b.color}@({b.cx},{b.cy},r={b.radius})"
                                f"[{'MOVED' if b.moved else 'STATIC'}]"
                                for b in blocks
                            ]
                            print(f"[Vision BLOCK] {len(blocks)} block(s): {', '.join(desc_list)}")
                        else:
                            print("[Vision BLOCK] 0 block(s): none")
                # 若 QR 摄像头处于障碍物模式，同步将 R1~R13 映射为先行后列 0x09 上报并打印障碍物详情
                if qr_active and _is_obstacle_mode(qr_cam_mode):
                    active_zones = obs_profiles.get(qr_cam_mode, profile_1).zones
                    if sender and active_zones:
                        for o in obstacles:
                            if o.zone_id is not None and zone_id_to_grid(o.zone_id) is not None:
                                sender.send_obstacle_zone(o.zone_id)
                    if obstacles:
                        def _fmt_obs(o: ObstacleInfo) -> str:
                            rc = zone_id_to_grid(o.zone_id) if o.zone_id is not None else None
                            z_tag = (
                                f"[{o.zone_name or 'outside'}"
                                + (f" ({rc[0]},{rc[1]})" if rc is not None else "")
                                + "] "
                                if active_zones else ""
                            )
                            td_tag = f" TD=({o.topdown_xy[0]:.0f},{o.topdown_xy[1]:.0f})" if o.topdown_xy else ""
                            return f"{z_tag}W={o.width} H={o.height} A={o.area:.0f} Base=({o.base_x},{o.base_y}){td_tag}"

                        obs_desc = ", ".join(_fmt_obs(o) for o in obstacles)
                        print(f"[Vision {_qr_cam_mode_label(qr_cam_mode)}] {len(obstacles)} obstacle(s): {obs_desc}")
                    else:
                        print(f"[Vision {_qr_cam_mode_label(qr_cam_mode)}] 0 obstacle(s): none")
                last_send_time = now

            # ── F. 键盘交互调试快捷键处理（仅 GUI 开启时调用 OpenCV waitKey；无头模式短休眠降 CPU） ──
            if not has_gui:
                time.sleep(0.005)
                continue

            key = cv2.waitKey(1) & 0xFF
            if key == 27:          # ESC 退出主循环
                break
            elif key == ord("m"):  # 手动切换物块 / 圆环检测模式
                mode = MODE_BLOCK if mode == MODE_RING else MODE_RING
                if mode != MODE_BLOCK:
                    block_tracker.reset()
                print(f"[key] Mode -> {'RING' if mode == MODE_RING else 'BLOCK'}")
            elif key == ord("o"):  # 手动循环切换 QR 摄像头模式（QR -> 启动区1障碍物 -> 启动区2障碍物 -> QR）
                if qr_cam_mode == QR_CAM_MODE_QR:
                    qr_cam_mode = QR_CAM_MODE_OBSTACLE_1
                elif qr_cam_mode == QR_CAM_MODE_OBSTACLE_1:
                    qr_cam_mode = QR_CAM_MODE_OBSTACLE_2
                else:
                    qr_cam_mode = QR_CAM_MODE_QR
                obstacles = []
                print(f"[key] QR Cam Mode -> {_qr_cam_mode_label(qr_cam_mode)}")
            elif key == ord("r"):  # 手动触发二维码状态复位
                print("[key] Manual QR reset triggered.")
                trigger_qr_reset()
            elif key == ord("p"):  # 立即向终端打印当前帧全部检测结果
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
                            state = "MOVED" if b.moved else "STATIC"
                            print(f"  block [{b.color:9s}] conf={b.conf:.2f} {state:6s} center=({b.cx:4d},{b.cy:4d}) r={b.radius:3d}")
                    else:
                        print("  [Vision BLOCK] No blocks detected in current frame.")
                if qr_active and _is_obstacle_mode(qr_cam_mode):
                    active_zones = obs_profiles.get(qr_cam_mode, profile_1).zones
                    if sender and active_zones:
                        for o in obstacles:
                            if o.zone_id is not None and zone_id_to_grid(o.zone_id) is not None:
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
            elif key in (ord("1"), ord("+"), ord("=")):  # 抓取计数 +1
                pick_count = max(0, pick_count + 1)
                sync_ui_displays()
                print(f"[Key] Pick +1 -> Total: {pick_count}")
            elif key in (ord("2"), ord("]")):            # 放置计数 +1
                place_count = max(0, place_count + 1)
                sync_ui_displays()
                print(f"[Key] Place +1 -> Total: {place_count}")
            elif key in (ord("3"), ord("-"), ord("_")):  # 抓取计数 -1
                pick_count = max(0, pick_count - 1)
                sync_ui_displays()
                print(f"[Key] Pick -1 -> Total: {pick_count}")
            elif key in (ord("4"), ord("[")):            # 放置计数 -1
                place_count = max(0, place_count - 1)
                sync_ui_displays()
                print(f"[Key] Place -1 -> Total: {place_count}")
            elif key == ord("f"):                        # 切换全屏/窗口化状态监视器
                if task_display:
                    task_display.fullscreen = not task_display.fullscreen
                    prop = cv2.WINDOW_FULLSCREEN if task_display.fullscreen else cv2.WINDOW_NORMAL
                    cv2.setWindowProperty(WIN_DISPLAY, cv2.WND_PROP_FULLSCREEN, prop)
                    if not task_display.fullscreen:
                        cv2.resizeWindow(WIN_DISPLAY, 1280, 720)
                    print(f"[Key] Display Fullscreen -> {task_display.fullscreen}")
    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C).")
    finally:
        if prev_sigterm_handler is not None:
            signal.signal(signal.SIGTERM, prev_sigterm_handler)

    if stop_requested:
        print("\nReceived SIGTERM, shutting down gracefully...")

    # ── 9. 退出清理：关闭串口、停止摄像头线程并销毁所有 OpenCV 窗口 ────────────
    if sender:
        sender.close()
    if screen_display:
        screen_display.close()
    if cam_qr and qr_active:
        cam_qr.stop()
    cam_block.stop()
    if has_gui:
        cv2.destroyAllWindows()
    print("Exited.")
