"""OpenCV 调试画面叠加绘制工具模块（物块、圆环与数字、任务码及底部状态栏）。

使用示例:
    >>> import numpy as np
    >>> from upper_machine.config import BlockInfo, TaskCode
    >>> from upper_machine.display import draw_blocks, draw_task_code, draw_status
    >>> canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    >>> draw_blocks(canvas, [BlockInfo(color="red", color_id=1, cx=320, cy=240, radius=40)])
    >>> draw_task_code(canvas, TaskCode(raw="156+123+516+231", batch1_colors=[1,5,6], batch1_positions=[1,2,3], batch2_colors=[5,1,6], batch2_positions=[2,3,1], valid=True))
    >>> draw_status(canvas, "Mode: BLOCK | Blocks: 1")
"""

from collections import deque
import time
from typing import Callable

import cv2
import numpy as np

from .config import BlockInfo, RingInfo, TaskCode, COLOR_MAP, COLOR_HSV, RING_HSV


def draw_blocks(display: np.ndarray, blocks: list[BlockInfo]) -> None:
    """在图像上原地绘制检测到的彩色物块外接圆、中心点与颜色坐标标签。

    参数:
        display (np.ndarray): 待绘制的 BGR 图像（原地修改）。
        blocks (list[BlockInfo]): 检测到的物块信息列表。
    """
    for b in blocks:
        # cfg: 从颜色字典获取该物块对应的绘制 BGR 颜色，缺省回退为红色
        cfg = COLOR_HSV.get(b.color, COLOR_HSV["red"])
        bgr = cfg["bgr"]
        moved = bool(getattr(b, "moved", False))
        # 绘制外接圆轮廓与圆心实心点（移动目标额外叠加橙色外环提示）
        cv2.circle(display, (b.cx, b.cy), b.radius, bgr, 2)
        if moved:
            cv2.circle(display, (b.cx, b.cy), b.radius + 4, (0, 165, 255), 2)
        cv2.circle(display, (b.cx, b.cy), 3, bgr, -1)
        # label: 在物块圆上方显示颜色名、圆心坐标、半径及移动标记
        label = f"{b.color} ({b.cx},{b.cy}) r={b.radius}" + (" [MOVED]" if moved else "")
        cv2.putText(display, label, (b.cx - b.radius, b.cy - b.radius - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1)


def draw_rings(display: np.ndarray, rings: list[RingInfo]) -> None:
    """在图像上原地绘制识别到有效数字（1/2/3）的黑色圆环及内部核区参考圈。

    参数:
        display (np.ndarray): 待绘制的 BGR 图像（原地修改）。
        rings (list[RingInfo]): 检测到的圆环列表（仅绘制 digit_id 为 1、2、3 的有效目标）。
    """
    for r in rings:
        digit = getattr(r, "digit_id", r.color_id)
        if digit not in (1, 2, 3):
            continue
        conf = getattr(r, "confidence", 1.0)
        outline_color = (0, 255, 0)   # 有效目标外圈使用绿色高亮
        label = f"Target #{digit} ({r.cx},{r.cy}) r={r.radius} [{conf:.2f}]"
        center_text = str(digit)

        # 绘制外环轮廓、内芯数字搜索区参考圆(0.40*r)与中心红点
        cv2.circle(display, (r.cx, r.cy), r.radius, outline_color, 2)
        cv2.circle(display, (r.cx, r.cy), max(1, int(r.radius * 0.40)), (100, 100, 100), 1)
        cv2.circle(display, (r.cx, r.cy), 4, (0, 0, 255), -1)

        # 在圆环上方标注目标编号、圆心、半径与置信度
        cv2.putText(display, label, (r.cx - r.radius, max(15, r.cy - r.radius - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, outline_color, 1)

        # 在圆心位置叠加红色大号数字标号
        cv2.putText(display, center_text, (r.cx - 6, r.cy + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def draw_task_code(display: np.ndarray, tc: TaskCode) -> None:
    """在 QR 摄像头画面左上角原地绘制当前任务码及两批抓取/放置颜色映射详情。

    参数:
        display (np.ndarray): 待绘制的 BGR 图像（原地修改）。
        tc (TaskCode): 当前任务码解析结果对象。
    """
    # ── 顶部主状态文字（有效绿色 / 非法红色 / 等待黄色；下移避让左上角 FPS 展示区） ──
    if tc.valid:
        text = f"Task: {tc.raw}"
        color = (0, 255, 0)
    elif tc.raw:
        text = f"QR: {tc.raw} (invalid)"
        color = (0, 0, 255)
    else:
        text = "Waiting for QR code..."
        color = (0, 255, 255)
    cv2.putText(display, text, (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # ── 若任务码有效，展开显示两批次对应的颜色名与目标环号 ──
    if tc.valid:
        names1 = [COLOR_MAP.get(c, "?") for c in tc.batch1_colors]
        names2 = [COLOR_MAP.get(c, "?") for c in tc.batch2_colors]
        info1 = f"Batch1: {'/'.join(names1)} -> ring {'/'.join(map(str, tc.batch1_positions))}"
        info2 = f"Batch2: {'/'.join(names2)} -> ring {'/'.join(map(str, tc.batch2_positions))}"
        cv2.putText(display, info1, (10, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display, info2, (10, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


class FpsCounter:
    """基于滑动时间窗的轻量级摄像头处理帧率统计器。"""

    def __init__(self, window_size: int = 20, clock: Callable[[], float] = time.perf_counter):
        self._timestamps: deque[float] = deque(maxlen=max(2, int(window_size)))
        self._clock = clock

    def reset(self) -> None:
        """清空历史时间戳记录。"""
        self._timestamps.clear()

    def tick(self) -> float:
        """记录一帧处理完成时间并返回当前平滑 FPS（首帧返回 0.0）。"""
        self._timestamps.append(self._clock())
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed


def draw_fps(display: np.ndarray, fps: float) -> None:
    """在摄像头画面左上角原地绘制带黑色描边的高对比度 FPS 帧率标签。"""
    text = f"FPS: {fps:.1f}"
    pos = (10, 24)
    cv2.putText(display, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(display, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)


def draw_status(display: np.ndarray, status: str) -> None:
    """在图像左下角原地绘制单行系统状态栏文字。

    参数:
        display (np.ndarray): 待绘制的 BGR 图像（原地修改）。
        status (str): 要显示的状态文本内容。
    """
    cv2.putText(display, status, (10, display.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
