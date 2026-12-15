"""颜色配置、YOLO 物块检测参数、HSV 阈值参数及上位机核心数据结构定义模块。

功能说明:
    集中维护颜色 ID 与名称双向映射、YOLO ONNX 物块检测默认参数、调试工具用的 HSV 阈值、
    黑色圆环 HSV 阈值，以及用于模块间传递的 `BlockInfo`、`RingInfo`、`TaskCode` 数据类。

使用示例:
    >>> from upper_machine.config import COLOR_MAP, BlockInfo, RingInfo, TaskCode
    >>> COLOR_MAP[3]
    'blue'
    >>> blk = BlockInfo(color="red", color_id=1, cx=120, cy=200, radius=32)
    >>> rng = RingInfo(color="black", color_id=2, cx=300, cy=220, radius=65, digit_id=2, confidence=0.92)
    >>> tc = TaskCode(raw="156+123+516+231", valid=True)
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


# ── 颜色 ID 与名称双向映射表 ──────────────────────────────────────────────────

# COLOR_MAP: 协议颜色编号（1~6）到英文颜色名称的映射，供终端打印与画面标注使用
COLOR_MAP = {
    1: "red",
    2: "yellow",
    3: "blue",
    4: "green",
    5: "black",
    6: "sky-blue",
}

# COLOR_NAME_TO_ID: 颜色名称反查协议编号（用于串口打包上传）
COLOR_NAME_TO_ID = {
    "red": 1, "yellow": 2, "blue": 3, "green": 4, "black": 5, "sky-blue": 6,
}

COLOR_BGR = {
    "red": (0, 0, 255),
    "yellow": (0, 255, 255),
    "blue": (255, 0, 0),
    "green": (0, 255, 0),
    "black": (50, 50, 50),
    "sky-blue": (255, 255, 0),
}


# ── YOLO 物块检测器默认参数 ───────────────────────────────────────────────────

YOLO_MODEL_PATH = Path(__file__).resolve().parent / "models" / "best.onnx"
YOLO_INPUT_SIZE = 320
YOLO_CONF_THRESH = 0.35
YOLO_IOU_THRESH = 0.45
MIN_BLOCK_RADIUS = 20
MAX_BLOCK_RADIUS = 150
BLOCK_MAX_CY = 350


# ── 物块 HSV 颜色阈值表（供 scripts/block_mask_viewer.py 等调试工具使用） ───────
# 说明: OpenCV 中 H 范围 [0,180]，S/V 范围 [0,255]；"bgr" 用于画面绘制颜色。

COLOR_HSV = {
    # 红色：两段式覆盖（0~13 与 165~180），H1 放宽到 13 容忍暖光，S/V 下限降至 55/50 解决反光穿孔与阴影暗角
    "red": {
        "lower": np.array([0, 55, 50]),
        "upper": np.array([13, 255, 255]),
        "bgr": (0, 0, 255),
    },
    "red2": {
        "lower": np.array([165, 55, 50]),
        "upper": np.array([180, 255, 255]),
        "bgr": (0, 0, 255),
    },
    # 黄色：H 上限收至 38，与绿色 46 拉开 8 个单位的缓冲，杜绝互踩
    "yellow": {
        "lower": np.array([17, 75, 70]),
        "upper": np.array([38, 255, 255]),
        "bgr": (0, 255, 255),
    },
    # 绿色：H 下限 46 避开黄光、上限 78 避开青蓝；S 下限收至 100 隔离赛场外低饱和度灰绿地垫 (S<=82)，V 下限 35 兼容暗绿
    "green": {
        "lower": np.array([46, 100, 35]),
        "upper": np.array([78, 255, 255]),
        "bgr": (0, 255, 0),
    },
    # 浅蓝/天蓝：实测色相中心位于 104 [102~112]
    "sky-blue": {
        "lower": np.array([82, 45, 50]),
        "upper": np.array([115, 255, 255]),
        "bgr": (255, 255, 0),
    },
    # 深蓝：实测色相中心位于 117 [115~124]
    "blue": {
        "lower": np.array([116, 60, 45]),
        "upper": np.array([130, 255, 255]),
        "bgr": (255, 0, 0),
    },
    # 黑色：V 上限收紧至 58（物块实测 V<=45，地影漫反射 V>=65），杜绝阴影粘连
    "black": {
        "lower": np.array([0, 0, 0]),
        "upper": np.array([180, 255, 58]),
        "bgr": (50, 50, 50),
    },
}

# ── 黑色物块几何与核心区亮度校验参数（供掩模对比工具使用） ──────────────────────
BLACK_VEHICLE_CUTOFF_Y = 320  # 480p 基准下底盘阴影截断 Y 坐标（大于该行像素不参与黑色提取）
BLACK_CORE_V_MAX = 70         # 核心采样圆区平均亮度 V 上限（排除浅色反光干扰）
BLACK_CORE_RATIO_MIN = 0.50   # 核心采样圆区内黑像素（V <= 70）最小占比，排除空心黑环
BLACK_CORE_CHROMA_MAX = 22.0  # 核心区色度 (V*S/255 ≈ max(RGB)-min(RGB)) 上限，排除暗光下高饱和彩色物块（如暗绿）误判为黑
BLACK_MIN_ASPECT_RATIO = 0.50 # 黑色轮廓最小外接矩形短长边比
BLACK_MIN_FILL_RATIO = 0.48   # 轮廓面积 / 最小外接圆面积 最小填充度
BLACK_MIN_SOLIDITY = 0.80     # 轮廓面积 / 凸包面积 最小实心度
BLACK_MIN_CIRC_APPROX = 0.40  # 多边形逼近后的最小圆度下限

# ── 蓝色系统一合并阈值与二级精细分类参数（供掩模对比工具使用） ──────────────────
BLUE_COMBINED_HSV = {
    "lower": np.array([82, 45, 45]),
    "upper": np.array([130, 255, 255]),
}
BLUE_BPI_THRESH = 1.3         # 蓝偏向指数阈值
BLUE_BG_RATIO_THRESH = 2.0    # 蓝/绿通道均值比阈值（>=2.0 倾向深蓝）
BLUE_MAX_GREEN_THRESH = 50    # 深蓝判定允许的最大绿通道均值


# ── 圆环检测 HSV 阈值（仅保留黑色圆环） ───────────────────────────────────────

RING_BAND_INNER = 0.7  # 圆环环带采样内径比例（检测环形区域 r*0.7 ~ r 内的黑像素）

RING_HSV = {
    "black": {
        "lower": np.array([0, 0, 0]),
        "upper": np.array([179, 255, 96]),
        "bgr": (50, 50, 50),
    },
}



# ── 核心数据结构定义 ──────────────────────────────────────────────────────────

@dataclass
class BlockInfo:
    """检测到的单个彩色物块信息。

    属性说明:
        color (str): 颜色英文名称（如 'red'、'sky-blue'）。
        color_id (int): 协议约定的颜色数字 ID（1~6）。
        cx (int): 物块在图像中的圆心 X 坐标（像素）。
        cy (int): 物块在图像中的圆心 Y 坐标（像素）。
        radius (int): 物块最小外接圆半径（像素）。
        moved (bool): 固定时间窗内物块位置是否发生变化（默认 False）。
    """
    color: str
    color_id: int
    cx: int
    cy: int
    radius: int
    moved: bool = False
    conf: float = 1.0
    box: tuple[int, int, int, int] | None = None


@dataclass
class RingInfo:
    """检测到的单个黑色地面圆环及内部数字识别结果。

    属性说明:
        color (str): 圆环颜色名称（当前固定为 'black'）。
        color_id (int): 对下位机上报的目标编号（1/2/3 为有效数字标号，5 表示未知黑环）。
        cx (int): 圆环圆心 X 坐标（像素）。
        cy (int): 圆环圆心 Y 坐标（像素）。
        radius (int): 圆环外半径（像素）。
        digit_id (int): 环内识别到的数字（1/2/3 或 5）。
        confidence (float): 数字识别置信度（0.0 ~ 1.0）。
    """
    color: str
    color_id: int          # target_id: 1, 2, 3 (digit) or 5 (black ring unknown)
    cx: int
    cy: int
    radius: int
    digit_id: int = 5      # 1, 2, 3 (digit) or 5 (black ring without digit)
    confidence: float = 1.0


@dataclass
class TaskCode:
    """解析后的 12 位工创赛任务码数据结构（如 '156+123+516+231'）。

    属性说明:
        raw (str): 标准化后的原始任务码文本（格式 'xxx+xxx+xxx+xxx'）。
        batch1_colors (list[int]): 第一批待抓物块颜色 ID 列表（3 位，每位 1~6）。
        batch1_positions (list[int]): 第一批放置目标位置/环号列表（3 位，每位 1~6）。
        batch2_colors (list[int]): 第二批待抓物块颜色 ID 列表（3 位，每位 1~6）。
        batch2_positions (list[int]): 第二批放置目标位置/环号列表（3 位，每位 1~6）。
        valid (bool): 任务码是否通过格式和数值范围校验。
    """
    raw: str = ""
    batch1_colors: list[int] = field(default_factory=list)
    batch1_positions: list[int] = field(default_factory=list)
    batch2_colors: list[int] = field(default_factory=list)
    batch2_positions: list[int] = field(default_factory=list)
    valid: bool = False
