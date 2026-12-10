"""二维码检测器初始化与 12 位工创赛任务码解析模块。

使用示例:
    >>> from upper_machine.qr_code import parse_task_code
    >>> tc = parse_task_code("156+123+516+231")
    >>> tc.valid, tc.batch1_colors, tc.batch1_positions
    (True, [1, 5, 6], [1, 2, 3])
    >>> tc2 = parse_task_code("156123516231")  # 同样兼容无 '+' 号纯 12 位格式
    >>> tc2.raw, tc2.valid
    ('156+123+516+231', True)
"""

import os
import sys

import cv2

from .config import TaskCode


def init_qr_detector():
    """初始化 WeChat QR 二维码检测器（自动适配 OpenCV 4.x 与 5.x 版本）。

    功能说明:
        - OpenCV >= 5.0 时可直接无参构造；
        - OpenCV 4.x 时从 `~/.opencv/wechat_qrcode` 加载 4 个 Caffe 模型文件，
          若缺失则打印提示并终止程序。

    返回值:
        cv2.wechat_qrcode_WeChatQRCode: 已初始化的微信二维码检测与解码器对象。
    """
    # cv_version: 解析当前 OpenCV 主次版本号元组，例如 (4, 10)
    cv_version = tuple(int(x) for x in cv2.__version__.split(".")[:2])
    if cv_version >= (5, 0):
        return cv2.wechat_qrcode_WeChatQRCode()
    # models_dir: 默认模型存放目录
    models_dir = os.path.expanduser("~/.opencv/wechat_qrcode")
    model_names = ["detect.prototxt", "detect.caffemodel", "sr.prototxt", "sr.caffemodel"]
    model_paths = [os.path.join(models_dir, n) for n in model_names]
    missing = [p for p in model_paths if not os.path.exists(p)]
    if missing:
        print(f"Missing QR model files: {missing}", file=sys.stderr)
        print("Run: python qr_scanner.py --download-models", file=sys.stderr)
        sys.exit(1)
    return cv2.wechat_qrcode_WeChatQRCode(*model_paths)


def parse_task_code(text: str) -> TaskCode:
    """将原始字符串（如 '156+123+516+231' 或 12 位数字 '156123516231'）解析为 `TaskCode`。

    格式规范:
        第1组(3位): 第一批物料颜色 ID（每位数 1~6）
        第2组(3位): 第一批放置圆环位置（每位数 1~6）
        第3组(3位): 第二批物料颜色 ID（每位数 1~6）
        第4组(3位): 第二批放置圆环位置（每位数 1~6）

    参数:
        text (str): 扫描到的二维码字符串或下位机发来的任务码字符串（允许含 C 字符串结尾 \\x00）。

    返回值:
        TaskCode: 包含解析后的四组数字列表与 `valid` 合法性标志的对象。
    """
    # ── 1. 清洗空字符与首尾空白，并把纯 12 位数字自动格式化为 'xxx+xxx+xxx+xxx' ──
    cleaned = text.replace("\x00", "").strip()
    if len(cleaned) == 12 and cleaned.isdigit():
        cleaned = f"{cleaned[0:3]}+{cleaned[3:6]}+{cleaned[6:9]}+{cleaned[9:12]}"
    tc = TaskCode(raw=cleaned)
    parts = cleaned.split("+")
    if len(parts) != 4:
        return tc

    # ── 2. 校验 4 组各自为 3 位数字且每一位都在合法范围 1..6 ──
    try:
        if not all(len(p) == 3 and p.isdigit() for p in parts):
            return tc
        nums = [int(p) for p in parts]
        if not all(100 <= n <= 999 for n in nums):
            return tc
        tc.batch1_colors = [int(d) for d in str(nums[0])]
        tc.batch1_positions = [int(d) for d in str(nums[1])]
        tc.batch2_colors = [int(d) for d in str(nums[2])]
        tc.batch2_positions = [int(d) for d in str(nums[3])]
        if not all(1 <= c <= 6 for c in tc.batch1_colors + tc.batch2_colors):
            return tc
        if not all(1 <= p <= 6 for p in tc.batch1_positions + tc.batch2_positions):
            return tc
        tc.valid = True
    except (ValueError, IndexError):
        pass
    return tc
