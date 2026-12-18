"""彩色物块检测与黑色圆环+数字联合识别算法模块。

功能说明:
    - 物块模式 (`detect_blocks`): 基于 HSV 色彩空间掩码、形态学滤波、圆度/填充度/长宽比校验，
      并针对深蓝(3)与天蓝(6)引入任务码强先验 + 二级 RGB/HSV 光度分类，针对黑色物块屏蔽底盘阴影；
    - 圆环模式 (`detect_rings`): 使用 `HOUGH_GRADIENT_ALT` 霍夫圆检测 + 环带黑像素比例校验，
      随后提取核心白色区域并调用 `DigitClassifier` 与全局无冲突匹配实现 1/2/3 目标识别。

使用示例:
    >>> import cv2
    >>> from upper_machine.detection import detect_blocks, detect_rings
    >>> from upper_machine.digit import DigitClassifier
    >>> # frame = cv2.imread("raw_images/digits_74.jpeg")
    >>> # hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    >>> # blocks = detect_blocks(hsv, frame=frame, target_colors={1, 3, 5})
    >>> # rings = detect_rings(frame, hsv, min_radius=25, max_radius=220, min_color_area=40, digit_classifier=DigitClassifier())
"""

import cv2
import numpy as np

from .config import (
    COLOR_HSV, COLOR_NAME_TO_ID, RING_HSV, RING_BAND_INNER,
    BLUE_COMBINED_HSV, BLUE_CORE_HIGH_S_MIN, BLUE_BPI_THRESH, BLUE_BG_RATIO_THRESH, BLUE_MAX_GREEN_THRESH,
    BLACK_VEHICLE_CUTOFF_Y, BLACK_BROAD_V_MAX, BLACK_CORE_V_MAX, BLACK_CORE_RATIO_MIN, BLACK_CORE_CHROMA_MAX,
    BLACK_GLARE_CORE_V_MAX, BLACK_GLARE_CORE_P50_MAX, BLACK_GLARE_BG_V_MIN, BLACK_GLARE_BG_RATIO_MAX,
    BLACK_MIN_ASPECT_RATIO, BLACK_MIN_FILL_RATIO, BLACK_MIN_SOLIDITY, BLACK_MIN_CIRC_APPROX,
    BlockInfo, RingInfo,
)
from .digit import (
    DigitClassifier, extract_digit_scores_from_ring, match_rings_to_digits,
)


def clean_mask(mask: np.ndarray, kernel_size: tuple[int, int] = (5, 5)) -> np.ndarray:
    """对二值掩码执行形态学开运算与闭运算，消除孤立噪点并填补内部孔洞。

    参数:
        mask (np.ndarray): 输入单通道二值掩码图像（0/255）。
        kernel_size (tuple[int, int]): 椭圆结构核尺寸 `(宽, 高)`，默认 `(5, 5)`。

    返回值:
        np.ndarray: 形态学平滑滤波后的二值掩码。
    """
    if kernel_size[0] > 1 and kernel_size[1] > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
        # 先开运算去毛刺噪点，再闭运算填补反光穿孔
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def get_mask(hsv: np.ndarray, lower: np.ndarray, upper: np.ndarray,
             kernel_size: tuple[int, int] = (5, 5)) -> np.ndarray:
    """按指定 HSV 上下界提取二值掩码并自动执行形态学去噪。

    参数:
        hsv (np.ndarray): 输入 HSV 格式图像。
        lower (np.ndarray): `[H_min, S_min, V_min]` 下界数组。
        upper (np.ndarray): `[H_max, S_max, V_max]` 上界数组。
        kernel_size (tuple[int, int]): 滤波核大小，默认 `(5, 5)`。

    返回值:
        np.ndarray: 清洗后的二值掩码图像。
    """
    mask = cv2.inRange(hsv, lower, upper)
    return clean_mask(mask, kernel_size)


def dedup_blocks(blocks: list[BlockInfo], tolerance: int = 20) -> list[BlockInfo]:
    """对不同颜色掩码下中心距离过近的重叠检测框去重（保留半径最大者）。

    参数:
        blocks (list[BlockInfo]): 原始物块候选列表。
        tolerance (int): 判定为同一物块的圆心欧氏距离阈值（像素），默认 20。

    返回值:
        list[BlockInfo]: 去重后的物块列表。
    """
    remaining = list(blocks)
    result = []
    while remaining:
        target = remaining[0]
        # 收集与 target 距离在 tolerance 内的同组候选，并保留半径最大的一个
        group = [b for b in remaining
                 if (b.cx - target.cx) ** 2 + (b.cy - target.cy) ** 2 <= tolerance ** 2]
        result.append(max(group, key=lambda b: b.radius))
        remaining = [b for b in remaining
                     if (b.cx - target.cx) ** 2 + (b.cy - target.cy) ** 2 > tolerance ** 2]
    return result


def _classify_blue_block(
    hsv: np.ndarray,
    frame: np.ndarray | None,
    cx: float,
    cy: float,
    r: float,
    target_colors: set[int] | list[int] | None,
    sample_bgr: np.ndarray | None,
) -> tuple[str, np.ndarray | None]:
    """结合任务码先验与核心区 RGB/HSV 均值判定深蓝(blue)或天蓝(sky-blue)。"""
    has_blue = target_colors is not None and 3 in target_colors
    has_skyblue = target_colors is not None and 6 in target_colors

    if has_blue and not has_skyblue:
        return "blue", sample_bgr
    if has_skyblue and not has_blue:
        return "sky-blue", sample_bgr

    c_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    cv2.circle(c_mask, (int(cx), int(cy)), max(4, int(r * 0.5)), 255, -1)
    if frame is not None:
        bgr_src = frame
    else:
        if sample_bgr is None:
            sample_bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        bgr_src = sample_bgr

    ys, xs = np.where(c_mask > 0)
    if len(xs) == 0:
        return "sky-blue", sample_bgr

    # 1. 全核心采样均值 + 去高光主体像素采样均值（排除亮白高光斑对 B/G 与 H 的稀释）
    fb, fg, fr = bgr_src[ys, xs].mean(axis=0)
    fh = hsv[ys, xs, 0].mean()
    f_bg = fb / (fg + 1e-5)

    ys_k, xs_k = ys, xs
    if len(xs) >= 16:
        s_vals = hsv[ys, xs, 1]
        v_vals = hsv[ys, xs, 2]
        s_thr = max(60.0, float(np.percentile(s_vals, 35)))
        v_thr = float(np.percentile(v_vals, 80))
        keep = (s_vals >= s_thr) & (v_vals <= v_thr)
        if np.count_nonzero(keep) >= 12:
            ys_k, xs_k = ys[keep], xs[keep]

    mb, mg, mr = bgr_src[ys_k, xs_k].mean(axis=0)
    mh = hsv[ys_k, xs_k, 0].mean()
    m_bg = mb / (mg + 1e-5)

    # 常规深蓝（G<=50 / B/G>=2.0 / H>=113）与强光过曝深蓝（H>=107.5,R>=65 或 H>=111.5,R>=52）
    for mean_b, mean_g, mean_r, mean_h, bg_ratio in (
        (mb, mg, mr, mh, m_bg),
        (fb, fg, fr, fh, f_bg),
    ):
        if bg_ratio >= 2.0 or mean_g <= 50 or mean_h >= 113:
            return "blue", sample_bgr
        if (mean_h >= 107.5 and mean_r >= 65) or (mean_h >= 111.5 and mean_r >= 52):
            return "blue", sample_bgr
    return "sky-blue", sample_bgr


def _filter_standard_contours(
    contours,
    min_radius: int,
    max_radius: int,
    min_fill_ratio: float,
    min_circularity: float,
    min_aspect_ratio: float,
    max_cy: float | None = None,
) -> list[tuple[np.ndarray, float, float, float]]:
    """按面积、半径、长宽比、填充度与圆度筛选常规彩色物块轮廓。"""
    accepted: list[tuple[np.ndarray, float, float, float]] = []
    min_area = np.pi * min_radius * min_radius
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if r < min_radius or r > max_radius:
            continue
        if max_cy is not None and cy > max_cy:
            continue

        _x, _y, w, h = cv2.boundingRect(cnt)
        if max(w, h) == 0:
            continue
        aspect_ratio = min(w, h) / max(w, h)
        if aspect_ratio < min_aspect_ratio:
            continue

        circle_area = np.pi * (r ** 2)
        fill_ratio = area / circle_area if circle_area > 0 else 0
        if fill_ratio < min_fill_ratio:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue
        circularity = (4 * np.pi * area) / (perimeter ** 2)
        if circularity < min_circularity:
            continue

        accepted.append((cnt, cx, cy, r))
    return accepted


def _filter_blue_contours(
    hsv: np.ndarray,
    contours,
    lower_hsv: np.ndarray,
    upper_hsv: np.ndarray,
    min_radius: int,
    max_radius: int,
    min_fill_ratio: float,
    min_circularity: float,
    min_aspect_ratio: float,
    max_cy: float | None = 350,
    kernel_size: tuple[int, int] = (5, 5),
) -> list[tuple[np.ndarray, float, float, float]]:
    """筛选蓝色系轮廓；若实心轮廓因边缘粘连泛蓝靶环导致圆度不足，则在 ROI 内提升饱和度下限重分割。"""
    accepted: list[tuple[np.ndarray, float, float, float]] = []
    min_area = np.pi * min_radius * min_radius
    high_s = max(int(lower_hsv[1]), BLUE_CORE_HIGH_S_MIN)
    can_split = int(lower_hsv[1]) < high_s <= int(upper_hsv[1])
    high_lower = np.array([int(lower_hsv[0]), high_s, int(lower_hsv[2])], dtype=np.uint8)
    high_upper = np.asarray(upper_hsv, dtype=np.uint8)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if r < min_radius or r > max_radius:
            continue
        if max_cy is not None and cy > max_cy:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if max(w, h) == 0:
            continue
        if (min(w, h) / max(w, h)) < min_aspect_ratio:
            continue

        circle_area = np.pi * (r ** 2)
        if (area / circle_area if circle_area > 0 else 0) < min_fill_ratio:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue
        circularity = (4 * np.pi * area) / (perimeter ** 2)
        if circularity >= min_circularity:
            accepted.append((cnt, cx, cy, r))
            continue

        if can_split:
            roi_hsv = hsv[y:y + h, x:x + w]
            roi_mask = get_mask(roi_hsv, high_lower, high_upper, kernel_size)
            sub_cnts, _ = cv2.findContours(
                roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x, y),
            )
            accepted.extend(
                _filter_standard_contours(
                    sub_cnts,
                    min_radius=min_radius,
                    max_radius=max_radius,
                    min_fill_ratio=min_fill_ratio,
                    min_circularity=min_circularity,
                    min_aspect_ratio=min_aspect_ratio,
                    max_cy=max_cy,
                )
            )
    return accepted


def _filter_black_contours(
    hsv: np.ndarray,
    contours,
    min_radius: int,
    max_radius: int,
    max_cy: float | None = 350,
) -> list[tuple[np.ndarray, float, float, float]]:
    """按黑色物块几何特征、多边形圆度/实心度及核心区亮度校验筛选轮廓。"""
    accepted: list[tuple[np.ndarray, float, float, float]] = []
    min_area = np.pi * min_radius * min_radius
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(cnt)
        if r < min_radius or r > max_radius:
            continue
        if max_cy is not None and cy > max_cy:
            continue

        _x, _y, w, h = cv2.boundingRect(cnt)
        if max(w, h) == 0:
            continue
        aspect_ratio = min(w, h) / max(w, h)
        if aspect_ratio < BLACK_MIN_ASPECT_RATIO:
            continue

        circle_area = np.pi * (r ** 2)
        fill_ratio = area / circle_area if circle_area > 0 else 0
        if fill_ratio < BLACK_MIN_FILL_RATIO:
            continue

        # 核心区实心度、相对背景暗度与中性黑校验（排除空心黑环、浅色底面及暗光高饱和彩色物块）
        c_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        cv2.circle(c_mask, (int(cx), int(cy)), max(4, int(r * 0.5)), 255, -1)
        core_pixels = hsv[:, :, 2][c_mask > 0]
        if core_pixels.size == 0:
            continue
        mean_v = float(np.mean(core_pixels))
        p50_v = float(np.median(core_pixels))
        core_black_ratio = float(np.mean(core_pixels <= 75))
        core_s = hsv[:, :, 1][c_mask > 0].astype(np.float32)
        mean_chroma = float(np.mean(core_pixels.astype(np.float32) * core_s / 255.0))
        if mean_chroma > BLACK_CORE_CHROMA_MAX:
            continue

        bg_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        cv2.circle(bg_mask, (int(cx), int(cy)), max(8, int(r * 1.55)), 255, -1)
        cv2.circle(bg_mask, (int(cx), int(cy)), max(6, int(r * 1.15)), 0, -1)
        bg_pixels = hsv[:, :, 2][bg_mask > 0]
        bg_v = float(np.median(bg_pixels)) if bg_pixels.size > 0 else 200.0

        std_ok = (core_black_ratio >= BLACK_CORE_RATIO_MIN and mean_v <= BLACK_CORE_V_MAX)
        rel_ok = (
            mean_v <= BLACK_GLARE_CORE_V_MAX
            and p50_v <= BLACK_GLARE_CORE_P50_MAX
            and bg_v >= BLACK_GLARE_BG_V_MIN
            and mean_v <= BLACK_GLARE_BG_RATIO_MAX * bg_v
        )
        if not (std_ok or rel_ok):
            continue

        # 针对黑色边缘毛刺与顶面高光凹陷，利用多边形拟合圆度、凸包实心度及抗反光紧凑度评估
        perim = cv2.arcLength(cnt, True)
        if perim <= 0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.015 * perim, True)
        perim_approx = cv2.arcLength(approx, True)
        circ_approx = (4 * np.pi * area) / (perim_approx ** 2) if perim_approx > 0 else 0

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0

        glare_shape_ok = (
            fill_ratio >= 0.54
            and aspect_ratio >= 0.70
            and rel_ok
            and mean_v <= 0.55 * bg_v
        )
        if circ_approx < BLACK_MIN_CIRC_APPROX and solidity < BLACK_MIN_SOLIDITY and not glare_shape_ok:
            continue

        accepted.append((cnt, cx, cy, r))
    return accepted


def extract_block_masks_with_hsv(
    hsv: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    lower2: np.ndarray | None = None,
    upper2: np.ndarray | None = None,
    frame: np.ndarray | None = None,
    logic_mode: str = "standard",
    color_name: str = "custom",
    target_colors: set[int] | list[int] | None = None,
    min_radius: int = 20,
    max_radius: int = 150,
    min_fill_ratio: float = 0.54,
    min_circularity: float = 0.55,
    min_aspect_ratio: float = 0.60,
    kernel_size: tuple[int, int] = (5, 5),
    use_black_cutoff: bool = True,
    max_cy: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[BlockInfo]]:
    """使用自定义 HSV 阈值生成纯 HSV 二值掩模及结合 upper_machine 物块识别逻辑的掩模。

    参数:
        hsv (np.ndarray): 输入 HSV 图像。
        lower (np.ndarray): 主 HSV 下界 `[H, S, V]`。
        upper (np.ndarray): 主 HSV 上界 `[H, S, V]`。
        lower2 / upper2 (np.ndarray | None): 可选第二段 HSV 上下界（如红色跨越 H=0/180 边界）。
        frame (np.ndarray | None): 可选原始 BGR 图像（供蓝色二级分类采样）。
        logic_mode (str): 物块筛选逻辑分支，`'standard'`、`'blue'` 或 `'black'`。
        color_name (str): 默认标注颜色名。
        target_colors: 可选任务码先验颜色集合（仅 `'blue'` 模式有效）。
        min_radius / max_radius / min_fill_ratio / min_circularity / min_aspect_ratio: 几何约束参数。
        kernel_size (tuple[int, int]): 形态学开闭运算核大小，默认 `(5, 5)`。
        use_black_cutoff (bool): `'black'` 模式下是否启用底盘阴影 Y 截断。
        max_cy (float | None): 可选圆心 Y 坐标上限覆盖；未传入时 `'blue'`/`'black'` 默认 350，`'standard'` 不限制。

    返回值:
        tuple[np.ndarray, np.ndarray, list[BlockInfo]]:
            `(hsv_mask, logic_mask, blocks)`，分别为纯 HSV 阈值掩模、经过物块识别逻辑筛选后的二值掩模，以及检测结果列表。
    """
    lower_arr = np.asarray(lower, dtype=np.uint8)
    upper_arr = np.asarray(upper, dtype=np.uint8)
    hsv_mask = cv2.inRange(hsv, lower_arr, upper_arr)
    if lower2 is not None and upper2 is not None:
        mask2 = cv2.inRange(hsv, np.asarray(lower2, dtype=np.uint8), np.asarray(upper2, dtype=np.uint8))
        hsv_mask = cv2.bitwise_or(hsv_mask, mask2)

    work_mask = hsv_mask.copy()
    if logic_mode == "black" and use_black_cutoff:
        cutoff_y = int(BLACK_VEHICLE_CUTOFF_Y * hsv.shape[0] / 480.0)
        work_mask[cutoff_y:, :] = 0

    work_mask = clean_mask(work_mask, kernel_size)
    contours, _ = cv2.findContours(work_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if logic_mode == "black":
        cy_limit = 350 if max_cy is None else max_cy
        accepted = _filter_black_contours(
            hsv, contours, min_radius=min_radius, max_radius=max_radius, max_cy=cy_limit,
        )
    elif logic_mode == "blue":
        cy_limit = 350 if max_cy is None else max_cy
        accepted = _filter_blue_contours(
            hsv,
            contours,
            lower_arr,
            upper_arr,
            min_radius=min_radius,
            max_radius=max_radius,
            min_fill_ratio=min_fill_ratio,
            min_circularity=min_circularity,
            min_aspect_ratio=min_aspect_ratio,
            max_cy=cy_limit,
            kernel_size=kernel_size,
        )
    elif logic_mode == "standard":
        accepted = _filter_standard_contours(
            contours,
            min_radius=min_radius,
            max_radius=max_radius,
            min_fill_ratio=min_fill_ratio,
            min_circularity=min_circularity,
            min_aspect_ratio=min_aspect_ratio,
            max_cy=max_cy,
        )
    else:
        raise ValueError(f"Unsupported logic_mode: {logic_mode!r}")

    logic_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    blocks: list[BlockInfo] = []
    sample_bgr = None

    for cnt, cx, cy, r in accepted:
        cv2.drawContours(logic_mask, [cnt], -1, 255, thickness=cv2.FILLED)
        if logic_mode == "blue":
            final_name, sample_bgr = _classify_blue_block(
                hsv, frame, cx, cy, r, target_colors, sample_bgr,
            )
        elif logic_mode == "black":
            final_name = "black"
        else:
            final_name = color_name
        color_id = COLOR_NAME_TO_ID.get(final_name, 0)
        blocks.append(BlockInfo(
            color=final_name, color_id=color_id,
            cx=int(cx), cy=int(cy), radius=int(r),
        ))

    if len(blocks) > 1:
        blocks = dedup_blocks(blocks, tolerance=20)

    return hsv_mask, logic_mask, blocks


def detect_blocks(hsv: np.ndarray,
                  frame: np.ndarray | None = None,
                  target_colors: set[int] | list[int] | None = None,
                  min_radius: int = 20,
                  max_radius: int = 150,
                  min_fill_ratio: float = 0.54,
                  min_circularity: float = 0.55,
                  min_aspect_ratio: float = 0.60,
                  use_vehicle_cutoff: bool | None = None) -> list[BlockInfo]:
    """基于 HSV 阈值分割与轮廓几何特征检测画面中的彩色圆形物块。

    深蓝(3)与天蓝(6)消歧策略:
        当 `target_colors` 中不同时存在 3 和 6 时，直接利用任务码先验锁定颜色；
        当同时存在 3 和 6 或未提供任务码（None）时，采集物块核心区域均值执行二级 RGB/HSV 分类。

    参数:
        hsv (np.ndarray): 输入 BGR 转化的 HSV 图像。
        frame (np.ndarray | None): 可选原始 BGR 图像，用于蓝色二级分类精确采样 RGB 通道。
        target_colors (set[int] | list[int] | None): 当前任务码期望的颜色 ID 集合（如 `{1, 3, 5}`）。
        min_radius (int): 允许的最小外接圆半径（像素），默认 20。
        max_radius (int): 允许的最大外接圆半径（像素），默认 150。
        min_fill_ratio (float): 轮廓面积与最小外接圆面积最小比值，默认 0.54。
        min_circularity (float): 最小轮廓圆度 `4*pi*A / P^2`，默认 0.55。
        min_aspect_ratio (float): 最小外接矩形短长边比，默认 0.60。

    返回值:
        list[BlockInfo]: 检测并通过去重校验的彩色物块信息列表。
    """
    blocks = []         # 最终收集的物块检测结果列表
    sample_bgr = None   # 若未传入 frame，则惰性从 hsv 转回 BGR 供蓝色二级分类使用
    # 横屏默认视为实车车载镜头（屏蔽底部车体/夹爪阴影），竖屏手机实拍图默认不裁切底部
    vehicle_cutoff = (hsv.shape[1] >= hsv.shape[0]) if use_vehicle_cutoff is None else bool(use_vehicle_cutoff)
    cy_limit = 350 if vehicle_cutoff else None

    # ── 遍历各颜色配置进行分割与几何筛选 ──
    for name, cfg in COLOR_HSV.items():
        # red2 合并入 red 处理，sky-blue 合并入 blue 统一区段处理
        if name in ("red2", "sky-blue"):
            continue
        if name == "red":
            # 红色跨越 H=0/180 边界，需将低端 [0,13] 与高端 [165,180] 掩码取并集
            mask1 = cv2.inRange(hsv, cfg["lower"], cfg["upper"])
            mask2 = cv2.inRange(hsv, COLOR_HSV["red2"]["lower"], COLOR_HSV["red2"]["upper"])
            mask = cv2.bitwise_or(mask1, mask2)
            mask = clean_mask(mask)
        elif name == "blue":
            # 蓝色系统一检测：合并覆盖天蓝与深蓝，并在边缘粘连低饱和靶环时自适应高饱和重分割
            mask = get_mask(hsv, BLUE_COMBINED_HSV["lower"], BLUE_COMBINED_HSV["upper"])
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            accepted = _filter_blue_contours(
                hsv,
                contours,
                BLUE_COMBINED_HSV["lower"],
                BLUE_COMBINED_HSV["upper"],
                min_radius=min_radius,
                max_radius=max_radius,
                min_fill_ratio=min_fill_ratio,
                min_circularity=min_circularity,
                min_aspect_ratio=min_aspect_ratio,
                max_cy=cy_limit,
            )
            for _cnt, cx, cy, r in accepted:
                final_name, sample_bgr = _classify_blue_block(
                    hsv, frame, cx, cy, r, target_colors, sample_bgr,
                )
                color_id = COLOR_NAME_TO_ID.get(final_name, 0)
                blocks.append(BlockInfo(
                    color=final_name, color_id=color_id,
                    cx=int(cx), cy=int(cy), radius=int(r),
                ))
            continue
        elif name == "black":
            # 黑色物块检测：
            # 1. 实车视角下屏蔽底盘前唇与阴影连通区 (y >= BLACK_VEHICLE_CUTOFF_Y 设为高亮白)
            hsv_black = hsv.copy()
            if vehicle_cutoff:
                cutoff_y = int(BLACK_VEHICLE_CUTOFF_Y * hsv.shape[0] / 480.0)
                hsv_black[cutoff_y:, :] = [0, 0, 255]

            # 2. 主分割（V <= 58，防止与地面暗影粘连）+ 宽阈值补充（V <= BLACK_BROAD_V_MAX 配合闭运算桥接反光缺口）
            mask = cv2.inRange(hsv_black, cfg["lower"], cfg["upper"])
            mask = clean_mask(mask, (5, 5))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            accepted = _filter_black_contours(
                hsv, contours, min_radius=min_radius, max_radius=max_radius, max_cy=cy_limit,
            )

            if BLACK_BROAD_V_MAX > int(cfg["upper"][2]):
                broad_lower = np.asarray(cfg["lower"], dtype=np.uint8)
                broad_upper = np.array([int(cfg["upper"][0]), int(cfg["upper"][1]), BLACK_BROAD_V_MAX], dtype=np.uint8)
                broad_mask = cv2.inRange(hsv_black, broad_lower, broad_upper)
                k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                broad_mask = cv2.morphologyEx(broad_mask, cv2.MORPH_OPEN, k5, iterations=1)
                broad_mask = cv2.morphologyEx(broad_mask, cv2.MORPH_CLOSE, k7, iterations=1)
                broad_cnts, _ = cv2.findContours(broad_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                broad_acc = _filter_black_contours(
                    hsv, broad_cnts, min_radius=min_radius, max_radius=max_radius, max_cy=cy_limit,
                )
                for item in broad_acc:
                    _, bx, by, _ = item
                    if not any((bx - ax) ** 2 + (by - ay) ** 2 <= 25 ** 2 for _, ax, ay, _ in accepted):
                        accepted.append(item)

            color_id = COLOR_NAME_TO_ID.get("black", 5)
            for _cnt, cx, cy, r in accepted:
                blocks.append(BlockInfo(
                    color="black", color_id=color_id,
                    cx=int(cx), cy=int(cy), radius=int(r),
                ))
            continue
        else:
            # 黄色、绿色等标准单区间颜色掩码提取
            mask = get_mask(hsv, cfg["lower"], cfg["upper"])

        # ── 通用颜色轮廓筛选逻辑（红/黄/绿） ──
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        accepted = _filter_standard_contours(
            contours,
            min_radius=min_radius,
            max_radius=max_radius,
            min_fill_ratio=min_fill_ratio,
            min_circularity=min_circularity,
            min_aspect_ratio=min_aspect_ratio,
        )
        color_id = COLOR_NAME_TO_ID.get(name, 0)
        for _cnt, cx, cy, r in accepted:
            blocks.append(BlockInfo(
                color=name, color_id=color_id,
                cx=int(cx), cy=int(cy), radius=int(r),
            ))

    # ── 跨颜色重叠去重 ──
    if len(blocks) > 1:
        blocks = dedup_blocks(blocks, tolerance=20)

    return blocks


def dedup_concentric_circles(circles: list[tuple[int, int, int]],
                             tolerance: int = 25) -> list[tuple[int, int, int]]:
    """对同心圆检测结果进行去重，每组近心圆仅保留半径最大的一环。

    参数:
        circles (list[tuple[int, int, int]]): 圆元组 `(cx, cy, r)` 列表。
        tolerance (int): 判定同心的 X/Y 最大像素偏差，默认 25。

    返回值:
        list[tuple[int, int, int]]: 去重后的 `(cx, cy, r)` 列表。
    """
    remaining = list(circles)
    result = []
    while remaining:
        x0, y0, _ = remaining[0]
        group = [c for c in remaining
                 if abs(c[0] - x0) <= tolerance and abs(c[1] - y0) <= tolerance]
        result.append(max(group, key=lambda c: c[2]))
        remaining = [c for c in remaining
                     if abs(c[0] - x0) > tolerance or abs(c[1] - y0) > tolerance]
    return result


def detect_rings(frame: np.ndarray, hsv: np.ndarray,
                 min_radius: int, max_radius: int, min_color_area: int,
                 param2: float = 0.58,
                 digit_classifier: DigitClassifier | None = None,
                 max_rings: int = 3,
                 digit_min_conf: float = 0.55) -> list[RingInfo]:
    """检测地面黑色圆环并识别圆环中心区域的数字（1、2、3）。

    处理管线:
        1. 对灰度图像高斯滤波后使用 `HOUGH_GRADIENT_ALT` 检测圆候选并同心去重；
        2. 验证圆周环形带 `[0.7*r, r]` 内是否具备足够的黑色像素面积；
        3. 保留半径最大的前 `max_rings` 个候选圆环；
        4. 对每个圆环中心提取数字置信度得分，并执行全局无冲突分配（1/2/3 唯一匹配）。

    参数:
        frame (np.ndarray): 原始 BGR 图像。
        hsv (np.ndarray): 对应 HSV 图像。
        min_radius (int): 允许的最小圆环半径（像素）。
        max_radius (int): 允许的最大圆环半径（像素）。
        min_color_area (int): 环带内最小黑色像素面积上限。
        param2 (float): `HOUGH_GRADIENT_ALT` 的圆度完美度阈值（0~1），默认 0.62。
        digit_classifier (DigitClassifier | None): 数字分类器实例；为 None 时不输出目标。
        max_rings (int): 单帧最多保留参与数字识别的候选环数量，默认 3。
        digit_min_conf (float): 数字分配的最小置信度门限，默认 0.55。

    返回值:
        list[RingInfo]: 仅包含成功分配到有效数字 1/2/3 的圆环对象列表。
    """
    # ── 1. 灰度高斯降噪与 HoughCircles ALT 圆检测 ──
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gauss = cv2.GaussianBlur(gray, (3, 3), 0)
    circles = cv2.HoughCircles(
        gauss, cv2.HOUGH_GRADIENT_ALT, 1.2, minDist=max(20, int(min_radius * 0.7)),
        param1=100, param2=param2,
        minRadius=min_radius, maxRadius=max_radius,
    )
    if circles is None:
        return []

    # 圆参数四舍五入
    circles = np.round(circles.reshape((-1, 3))).astype(int)
    raw_circles = [(int(c[0]), int(c[1]), int(c[2])) for c in circles]

    # ── 2. 构造黑色环带掩码（直接使用 inRange 保护远景 1~2px 细环线条，避免开运算抹除） ──
    black_cfg = RING_HSV["black"]
    black_mask = cv2.inRange(hsv, black_cfg["lower"], black_cfg["upper"])

    h, w = gray.shape
    valid_circles: list[tuple[int, int, int]] = []
    ba_map: dict[tuple[int, int, int], int] = {}
    for cx, cy, r in raw_circles:
        x1, y1 = max(0, cx - r), max(0, cy - r)
        x2, y2 = min(w, cx + r), min(h, cy + r)
        if x2 <= x1 or y2 <= y1:
            continue

        # 构造 [RING_BAND_INNER*r, r] 的环形带 ROI 掩码
        band = np.zeros(gray.shape, np.uint8)
        cv2.circle(band, (cx, cy), r, 255, -1)
        cv2.circle(band, (cx, cy), max(1, int(r * RING_BAND_INNER)), 0, -1)
        band_roi = band[y1:y2, x1:x2]

        black_roi = cv2.bitwise_and(black_mask[y1:y2, x1:x2], band_roi)
        black_area = int(cv2.countNonZero(black_roi))

        # 自适应面积门限：细圆环像素数大致正比于周长 (~2*pi*r)，并受 min_color_area 封顶保护小圆环
        adaptive_threshold = max(15, int(2 * np.pi * r * 0.22))
        effective_min_area = min(min_color_area, adaptive_threshold)
        if black_area < effective_min_area:
            continue

        # 圆周 12 扇区（每 30° 一格）黑环覆盖率校验：要求至少覆盖 8/12 扇区，过滤跨越空背景的超大伪圆
        ys_b, xs_b = np.where(black_roi > 0)
        angles_deg = (np.degrees(np.arctan2(ys_b - (cy - y1), xs_b - (cx - x1))) + 360.0) % 360.0
        sector_counts = np.bincount((angles_deg // 30.0).astype(int), minlength=12)
        if int(np.sum(sector_counts >= max(3, int(r * 0.08)))) < 8:
            continue

        key = (int(cx), int(cy), int(r))
        if key not in ba_map:
            valid_circles.append(key)
            ba_map[key] = black_area

    if not valid_circles:
        return []

    # 先按环带黑像素过滤，再执行同心圆去重，避免无黑环的巨大伪圆吞并真实内环
    dedup_tol = max(10, int(min_radius * 0.4))
    deduped = dedup_concentric_circles(valid_circles, tolerance=dedup_tol)
    candidates: list[tuple[int, int, int, int]] = [
        (cx, cy, r, ba_map[(cx, cy, r)]) for cx, cy, r in deduped
    ]

    # ── 3. 先提取数字得分，再对偏移重叠圆执行去重并截取前 max_rings 个候选环 ──
    if digit_classifier is not None:
        scored_candidates = [
            (cand, extract_digit_scores_from_ring(frame, cand[0], cand[1], cand[2], digit_classifier))
            for cand in candidates
        ]
        scored_candidates.sort(
            key=lambda item: (max(item[1].values()), item[0][2]),
            reverse=True,
        )
        # 抑制斜视椭圆产生的多心偏移重影圆（圆心间距小于较小区半径 65% 视为同一物理圆环）
        nms_items = []
        for item in scored_candidates:
            cx, cy, r, _ = item[0]
            if any(
                (cx - kx) ** 2 + (cy - ky) ** 2 < max(dedup_tol, int(min(r, kr) * 0.65)) ** 2
                for (kx, ky, kr, _), _ in nms_items
            ):
                continue
            nms_items.append(item)
            if len(nms_items) >= max_rings:
                break
        selected = [item[0] for item in nms_items]
        scores_list = [item[1] for item in nms_items]
        assigned_ids = match_rings_to_digits(scores_list, min_confidence=digit_min_conf)
    else:
        candidates.sort(key=lambda c: c[2], reverse=True)
        selected = candidates[:max_rings]
        assigned_ids = [5] * len(selected)

    # ── 5. 过滤仅保留成功识别出数字 1/2/3 的有效目标圆环 ──
    rings = []
    for idx, (cx, cy, r, _) in enumerate(selected):
        target_id = assigned_ids[idx]
        # 取消 ID 5: 无有效数字 (1, 2, 3) 的圆环不识别、不作为目标输出
        if target_id not in (1, 2, 3):
            continue

        conf = 1.0
        if digit_classifier is not None and target_id in (1, 2, 3):
            conf = scores_list[idx].get(target_id, 1.0)

        rings.append(RingInfo(
            color="black",
            color_id=target_id,  # 目标数字编号 1, 2, 3
            cx=cx,
            cy=cy,
            radius=r,
            digit_id=target_id,
            confidence=conf,
        ))

    return rings
