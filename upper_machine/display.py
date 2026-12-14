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

import cv2
import numpy as np

from .config import BlockInfo, RingInfo, TaskCode, COLOR_MAP, COLOR_BGR


def draw_blocks(display: np.ndarray, blocks: list[BlockInfo]) -> None:
    """在图像上原地绘制检测到的彩色物块外接圆、中心点与颜色坐标标签。

    参数:
        display (np.ndarray): 待绘制的 BGR 图像（原地修改）。
        blocks (list[BlockInfo]): 检测到的物块信息列表。
    """
    for b in blocks:
        bgr = COLOR_BGR.get(b.color, COLOR_BGR["red"])
        moved = bool(getattr(b, "moved", False))
        if b.box is not None:
            x1, y1, x2, y2 = b.box
            cv2.rectangle(display, (x1, y1), (x2, y2), bgr, 2)
            if moved:
                cv2.rectangle(
                    display,
                    (max(0, x1 - 4), max(0, y1 - 4)),
                    (x2 + 4, y2 + 4),
                    (0, 165, 255),
                    2,
                )
            label = f"{b.color} {b.conf:.2f} ({b.cx},{b.cy}) r={b.radius}" + (" [MOVED]" if moved else "")
            cv2.putText(display, label, (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1)
        else:
            cv2.circle(display, (b.cx, b.cy), b.radius, bgr, 2)
            if moved:
                cv2.circle(display, (b.cx, b.cy), b.radius + 4, (0, 165, 255), 2)
            label = f"{b.color} ({b.cx},{b.cy}) r={b.radius}" + (" [MOVED]" if moved else "")
            cv2.putText(display, label, (b.cx - b.radius, max(15, b.cy - b.radius - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1)
        cv2.circle(display, (b.cx, b.cy), 3, bgr, -1)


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
    # ── 顶部主状态文字（有效绿色 / 非法红色 / 等待黄色） ──
    if tc.valid:
        text = f"Task: {tc.raw}"
        color = (0, 255, 0)
    elif tc.raw:
        text = f"QR: {tc.raw} (invalid)"
        color = (0, 0, 255)
    else:
        text = "Waiting for QR code..."
        color = (0, 255, 255)
    cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # ── 若任务码有效，展开显示两批次对应的颜色名与目标环号 ──
    if tc.valid:
        names1 = [COLOR_MAP.get(c, "?") for c in tc.batch1_colors]
        names2 = [COLOR_MAP.get(c, "?") for c in tc.batch2_colors]
        info1 = f"Batch1: {'/'.join(names1)} -> ring {'/'.join(map(str, tc.batch1_positions))}"
        info2 = f"Batch2: {'/'.join(names2)} -> ring {'/'.join(map(str, tc.batch2_positions))}"
        cv2.putText(display, info1, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(display, info2, (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def draw_status(display: np.ndarray, status: str) -> None:
    """在图像左下角原地绘制单行系统状态栏文字。

    参数:
        display (np.ndarray): 待绘制的 BGR 图像（原地修改）。
        status (str): 要显示的状态文本内容。
    """
    cv2.putText(display, status, (10, display.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
