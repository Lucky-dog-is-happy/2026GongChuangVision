"""圆环中心数字（1、2、3）分类识别与全局无冲突分配模块。

功能特性:
  - 同心圆靶标适配：仅截取核心区域 (`inner_ratio=0.42`)，彻底避开内层同心黑环边框干扰；
  - 360° 全方向与镜像鲁棒性：支持 0°、180°、顺/逆时针 90° 及水平镜像共 5 个视角评估；
  - 数字 2 与 3 高鲁棒拓扑分离：
      • 中腰横梁跨度（Y 40%~60%）：区分细长立柱 1 与宽中腰 3；
      • 左侧双凹槽拓扑（上/下缩进量）：区分 3（双凹槽）与 2（平直左下底座）；
      • 中下部水平质心（Y 65%~82%）：2 偏左 (`X_cg <= 0.38`)，3 偏右 (`X_cg >= 0.60`)；
  - 赛场同源黄金模板 + 多系统/OpenCV 字体归一化相关匹配；
  - 全局排列互斥分配 (`match_rings_to_digits`)：确保多个圆环之间数字 1、2、3 绝不重复冲突，并附死区保护。

使用示例:
    >>> import cv2
    >>> from upper_machine.digit import DigitClassifier, extract_digit_scores_from_ring, match_rings_to_digits
    >>> clf = DigitClassifier()
    >>> # frame = cv2.imread("raw_images/digits_31.jpeg")
    >>> # s1 = extract_digit_scores_from_ring(frame, cx=200, cy=200, radius=60, classifier=clf)
    >>> # s2 = extract_digit_scores_from_ring(frame, cx=380, cy=205, radius=58, classifier=clf)
    >>> # ids = match_rings_to_digits([s1, s2], min_confidence=0.55)
    >>> match_rings_to_digits([{1: 0.9, 2: 0.2, 3: 0.1}, {1: 0.3, 2: 0.85, 3: 0.2}])
    [1, 2]
"""

import os
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# NORM_SIZE: 模板匹配与拓扑分析统一缩放到的方形画布边长（32x32 像素）
NORM_SIZE = 32


@dataclass
class DigitMatch:
    """单个候选数字区域匹配结果的数据结构。

    属性说明:
        digit (int): 识别出的数字（1、2 或 3）。
        confidence (float): 综合置信度得分（0.0 ~ 1.0）。
        cx, cy (int): 数字区域中心坐标。
        w, h (int): 数字裁剪框宽高。
    """
    digit: int           # 1, 2, 3
    confidence: float    # 0.0 ~ 1.0
    cx: int
    cy: int
    w: int
    h: int


def _render_digit_with_cv2(digit: int, size: int = 80) -> np.ndarray:
    """使用 OpenCV Hershey 字体生成指定数字的降级参考灰度图（辅助/备用函数）。

    参数:
        digit (int): 待渲染数字（1/2/3）。
        size (int): 正方形输出画布边长（像素），默认 80。

    返回值:
        np.ndarray: 黑底白字的单通道 uint8 图像。
    """
    img = np.zeros((size, size), dtype=np.uint8)
    text = str(digit)
    font_scale = 2.0
    thickness = 3
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    tx = (size - tw) // 2
    ty = (size + th) // 2
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, 255, thickness, cv2.LINE_AA)
    return img


# ── 从赛场高清靶标图提取的 32x32 黄金标准模板（位图打包为 128 字节十六进制串） ────
# 1) 衬线体（Times/宋体风格，实拍提取自 C43D7EB0CF / 2E23E10F12 / 3B1C236F90）
SERIF_GOLDEN_TEMPLATES_HEX = {
    1: "00000000000000000000000000004000000fe0000001e0000000c0000000c0000000c0000000c0000000c0000000c0000000c0000000c0000000c0000000c0000000c0000000c0000000c0000000c0000001c0000001c0000001c0000001c0000001c0000001c0000003c000003fe000000ff800000000000000000000000000",
    2: "000000000000000000000000000180000007f00000181c0000100c0000300e000030060000380600003806000038060000000e0000000c0000000c000000180000003000000060000000c000000180000003000000060000000c00000018020000100200002002000060060000fffc0000fffc00000000000000000000000000",
    3: "0000000000000000000000000003c000000ff00000181c0000300c0000300e0000380e0000380e0000000e0000000e0000000c0000001c00000030000003c000000070000000180000000c0000000e0000000e00000006000070060000f0060000f00e0000f00e0000600c0000301800000ff000000000000000000000000000",
}

# 2) 无衬线竞赛印刷字体（Arial/Helvetica 风格），保留兼容无衬线靶标
GOLDEN_TEMPLATES_HEX = {
    1: "000000000000000000000000000018000000f8000003f8000007b800000e3800000038000000380000003800000038000000380000003800000038000000380000003800000038000000380000003800000038000000380000003800000038000000380000003800000038000000380000003800000000000000000000000000",
    2: "00000000000000000000000000000000001ff00000703c0000601e0000400e0000000e0000000e0000000e0000000e0000001e0000001e0000003c00000078000000f0000001f0000003c000000f8000001f0000003e0000003c0000007800000070000000700000007fff00007fff00007fff00000000000000000000000000",
    3: "00000000000000000000000000030000001ff000007ffc0000603c0000003c0000001c0000001c0000003c0000003800000038000000f0000007e000001ff000001ff80000003e0000001e0000000e0000000e0000000e0000000e0000000e0000001e0000003c000073f800007ff000007fc000000000000000000000000000",
}


def make_square_aspect_preserved(crop: np.ndarray, target_size: int = NORM_SIZE, max_inner: int = 26) -> np.ndarray:
    """严格保持原始宽高比，将二值字符裁剪图等比缩放并居中嵌入正方形画布。

    功能说明:
        避免直接暴力 resize(32, 32) 把细长的数字 '1' 横向拉胖成类似 '2'/'3' 的形状。

    参数:
        crop (np.ndarray): 输入紧凑二值字符图像（黑底白字）。
        target_size (int): 输出正方形边长（像素），默认 32。
        max_inner (int): 字符长边在画布内占用的最大像素，默认 26（四周留白）。

    返回值:
        np.ndarray: `target_size x target_size` 的 uint8 归一化模板/候选图像。
    """
    h, w = crop.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((target_size, target_size), dtype=np.uint8)
    # 按最长边计算统一缩放倍率，保持长宽比不变
    scale = max_inner / float(max(h, w))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    x_offset = (target_size - nw) // 2
    y_offset = (target_size - nh) // 2
    canvas[y_offset:y_offset + nh, x_offset:x_offset + nw] = resized
    return canvas


def create_digit_templates(size: int = NORM_SIZE) -> dict[int, list[np.ndarray]]:
    """为数字 1、2、3 构建保持长宽比的多风格归一化模板库。

    包含 3 类风格:
        - Style 0: 解包自赛场实拍的黄金标准模板 (`GOLDEN_TEMPLATES_HEX`)；
        - Style 1: 系统无衬线 TrueType 粗体字体渲染模板；
        - Style 2: OpenCV 内置 SIMPLEX / DUPLEX 矢量字体模板。

    参数:
        size (int): 模板正方形尺寸，默认 32。

    返回值:
        dict[int, list[np.ndarray]]: `{1: [...], 2: [...], 3: [...]}` 模板字典。
    """
    templates: dict[int, list[np.ndarray]] = {1: [], 2: [], 3: []}

    # Style 0: 赛场实拍衬线体 + 无衬线黄金模板（解包 128 字节 bitmask 到 32x32 矩阵）
    for digit in [1, 2, 3]:
        for pool in (SERIF_GOLDEN_TEMPLATES_HEX, GOLDEN_TEMPLATES_HEX):
            hex_data = pool.get(digit)
            if hex_data:
                raw_bytes = bytes.fromhex(hex_data)
                unpacked = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8)).reshape((32, 32))
                golden_img = (unpacked * 255).astype(np.uint8)
                templates[digit].append(golden_img)

    # Style 1: 查找系统衬线/无衬线 TrueType 字体并渲染裁切
    font_candidates = [
        "/usr/share/fonts/noto/NotoSerif-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
        "/usr/share/fonts/Adwaita/AdwaitaSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]
    font_paths = [p for p in font_candidates if os.path.exists(p)]

    for digit in [1, 2, 3]:
        for font_path in font_paths[:2]:
            try:
                font = ImageFont.truetype(font_path, 52)
                img = Image.new("L", (80, 80), 0)
                draw = ImageDraw.Draw(img)
                bbox = draw.textbbox((0, 0), str(digit), font=font)
                bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
                draw.text(((80 - bw) // 2 - bbox[0], (80 - bh) // 2 - bbox[1]), str(digit), fill=255, font=font)
                arr = np.array(img)
                cnts, _ = cv2.findContours(arr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    c = max(cnts, key=cv2.contourArea)
                    bx, by, cbw, cbh = cv2.boundingRect(c)
                    cropped = arr[by:by + cbh, bx:bx + cbw]
                    templates[digit].append(make_square_aspect_preserved(cropped, target_size=size, max_inner=26))
            except Exception:
                pass

        # Style 2: OpenCV 标准矢量字体模板
        for font_face in [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]:
            canvas = np.zeros((80, 80), dtype=np.uint8)
            cv2.putText(canvas, str(digit), (20, 60), font_face, 1.8, 255, 4, cv2.LINE_AA)
            cnts, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                bx, by, cbw, cbh = cv2.boundingRect(c)
                cropped = canvas[by:by + cbh, bx:bx + cbw]
                templates[digit].append(make_square_aspect_preserved(cropped, target_size=size, max_inner=26))

    return templates


class DigitClassifier:
    """数字分类器：融合多字体模板相关性与几何拓扑先验，对二值字符图输出 1/2/3 置信度。"""

    def __init__(self):
        """构造分类器并预生成 1/2/3 多风格归一化模板库。"""
        # templates: 预加载的 {1: [...], 2: [...], 3: [...]} 模板字典
        self.templates = create_digit_templates(size=NORM_SIZE)

    def _evaluate_single_view(self, t: np.ndarray) -> dict[int, float]:
        """在单一旋转视角下评估二值字符图对数字 1、2、3 的得分。

        评分流程:
            1. 等比归一化后与多字体模板计算 `TM_CCOEFF_NORMED` 最大相关系数；
            2. 宽高比加权（极细长倾向 1，扁宽抑制 1）；
            3. 中腰横梁跨度（Y 40%~60%）区分 1 与 3；
            4. 左侧上下双凹槽拓扑惩罚/增强，精确区分 2（平底）与 3（双弯）；
            5. 中下部（Y 65%~82%）水平质心左右偏移辅助区分 2 与 3。

        参数:
            t (np.ndarray): 单一方向的紧凑二值字符裁片。

        返回值:
            dict[int, float]: 截断在 `[0.0, 1.0]` 之间的 `{1: score, 2: score, 3: score}`。
        """
        th, tw = t.shape[:2]
        if th < 8 or tw < 3:
            return {1: 0.0, 2: 0.0, 3: 0.0}

        aspect = th / float(tw)

        # 1. 多字体保持宽高比归一化模板相关匹配
        norm = make_square_aspect_preserved(t, target_size=NORM_SIZE, max_inner=26)

        tpl_s = {}
        for d in [1, 2, 3]:
            s = 0.0
            for tpl in self.templates[d]:
                res = cv2.matchTemplate(norm, tpl, cv2.TM_CCOEFF_NORMED)
                s = max(s, float(res[0][0]))
            tpl_s[d] = max(0.0, s)

        # 2. 严格高宽比分离数字 1 与 (2, 3)：数字 2/3 宽高比约 1.35~1.75，极瘦高 (>=1.95) 才倾斜给 1
        s_final = dict(tpl_s)
        if aspect >= 1.95:
            s_final[1] *= 1.25
            s_final[2] *= 0.70
            s_final[3] *= 0.50
        elif aspect <= 1.35:
            s_final[1] *= 0.40

        # 3. 左侧双凹槽拓扑提前计算，防止细腰衬线体 3 被中腰宽度误判为立柱 1
        norm_h, norm_w = norm.shape[:2]
        left_xs = []
        for y_idx in range(norm_h):
            cols = np.where(norm[y_idx] > 100)[0]
            left_xs.append(cols[0] / float(norm_w) if len(cols) > 0 else 1.0)

        upper_strip = [left_xs[y] for y in range(int(norm_h * 0.22), int(norm_h * 0.42))]
        mid_strip_l = [left_xs[y] for y in range(int(norm_h * 0.44), int(norm_h * 0.58))]
        lower_strip = [left_xs[y] for y in range(int(norm_h * 0.62), int(norm_h * 0.80))]
        up_indent = low_indent = 0.0
        has_left_indents = False
        if upper_strip and mid_strip_l and lower_strip:
            min_mid = min(mid_strip_l)
            up_indent = max(upper_strip) - min_mid
            low_indent = max(lower_strip) - min_mid
            has_left_indents = (up_indent >= 0.12 and low_indent >= 0.12)

        # 4. 中腰横梁跨度判别（Y 40%~60%）：
        # 数字 3 拥有横向中梁（无衬线体占宽 >=46%；衬线体仅约 34% 但具备左侧双凹槽）
        mid_strip = t[int(th * 0.40):int(th * 0.60), :]
        mid_spans = []
        for row in mid_strip:
            idx = np.where(row > 100)[0]
            if len(idx) > 0:
                mid_spans.append((idx[-1] - idx[0] + 1) / float(tw))
        max_mid_span = max(mid_spans) if mid_spans else 0.0

        if max_mid_span >= 0.46:
            # 存在明显中间横梁：绝非数字 1，大幅压低 1 的得分
            s_final[1] *= 0.20
        elif max_mid_span < 0.38 and aspect >= 1.60 and not has_left_indents:
            # 无中梁且无双凹槽的细长均匀立柱：绝非数字 3，大幅压低 3 的得分
            s_final[3] *= 0.20

        if upper_strip and mid_strip_l and lower_strip:
            if has_left_indents:
                # 确认上下双凹槽：显著提升 3，压低 2 与 1
                s_final[3] *= 1.20
                s_final[2] *= 0.70
                s_final[1] *= 0.50
            elif low_indent <= 0.02 and up_indent >= 0.10:
                # 左下实心平底 + 上方凹槽：确认为数字 2
                s_final[2] *= 1.15
                s_final[3] *= 0.70

        # 5. 中下部质心 X 位置判别（Y 65%~82%）：
        # 数字 2 斜撇左下延伸（cg_x <= 0.38），数字 3 下弧弯向右偏（cg_x >= 0.60）
        lower_mid = t[int(th * 0.65):int(th * 0.82), :]
        ys, xs = np.where(lower_mid > 100)
        cg_x = np.mean(xs) / float(tw) if len(xs) > 0 else 0.50

        if aspect < 1.85:
            if cg_x <= 0.38:
                s_final[2] *= 1.10
                s_final[3] *= 0.85
            elif cg_x >= 0.60:
                s_final[3] *= 1.10
                s_final[2] *= 0.85

        return {d: max(0.0, min(1.0, float(s))) for d, s in s_final.items()}

    @staticmethod
    def _rotate_binary_crop(crop: np.ndarray, angle: float) -> np.ndarray:
        """围绕画布中心微旋二值字符图并重新紧致裁剪，用于兜底修正 minAreaRect 残余倾角。"""
        h, w = crop.shape[:2]
        pad = max(h, w)
        canvas = np.zeros((h + 2 * pad, w + 2 * pad), dtype=np.uint8)
        canvas[pad:pad + h, pad:pad + w] = crop
        ch, cw = canvas.shape[:2]
        M = cv2.getRotationMatrix2D((cw / 2.0, ch / 2.0), angle, 1.0)
        rotated = cv2.warpAffine(canvas, M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=0)
        ys, xs = np.where(rotated > 127)
        if len(ys) == 0:
            return crop
        return rotated[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    def _evaluate_orientations(self, crop: np.ndarray) -> tuple[dict[int, float], float]:
        """在 4 种正交旋转 + 4 种镜像组合朝向下评估候选图，返回最高分字典及峰值。"""
        rot90_cw = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
        orientations = [
            crop,
            cv2.rotate(crop, cv2.ROTATE_180),
            rot90_cw,
            cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE),
            cv2.flip(crop, 1),
            cv2.flip(crop, 0),
            cv2.flip(rot90_cw, 1),
            cv2.flip(rot90_cw, 0),
        ]

        best_view_scores = {1: 0.0, 2: 0.0, 3: 0.0}
        best_peak = -1.0
        for view in orientations:
            s = self._evaluate_single_view(view)
            peak = max(s.values())
            if peak > best_peak:
                best_peak = peak
                best_view_scores = s
        return best_view_scores, best_peak

    def evaluate(self, binary_crop: np.ndarray) -> dict[int, float]:
        """对候选二值图进行 360° 多朝向与镜像评估，返回最高峰视角对应的各数字置信度。

        支持朝向:
            0°、180°、顺/逆时针 90° 及完整水平/垂直/90°组合镜像；
            若常规正交朝向处于临界低分区间 `[0.35, 0.65)`，追加 `±12°/±20°` 细粒度纠偏兜底。

        参数:
            binary_crop (np.ndarray): 纠偏裁剪后的二值字符图。

        返回值:
            dict[int, float]: `{1: conf1, 2: conf2, 3: conf3}` 置信度字典。
        """
        h, w = binary_crop.shape[:2]
        if h < 8 or w < 3:
            return {1: 0.0, 2: 0.0, 3: 0.0}

        best_view_scores, best_peak = self._evaluate_orientations(binary_crop)

        # 仅对中等潜在候选触发细粒度微旋兜底，弥补 minAreaRect 受衬线/斜角牵引的残余倾角
        if 0.35 <= best_peak < 0.65:
            for delta_angle in (-12.0, 12.0, -20.0, 20.0):
                tilted = self._rotate_binary_crop(binary_crop, delta_angle)
                if tilted.shape[0] < 8 or tilted.shape[1] < 3:
                    continue
                s, peak = self._evaluate_orientations(tilted)
                if peak > best_peak:
                    best_peak = peak
                    best_view_scores = s

        return best_view_scores


def deskew_and_crop(thresh: np.ndarray, cnt: np.ndarray) -> np.ndarray:
    """利用最小外接旋转矩形将倾斜字符转正并裁剪出紧凑二值图像。

    参数:
        thresh (np.ndarray): 内圆二值化 ROI 图像。
        cnt (np.ndarray): 目标字符轮廓点集。

    返回值:
        np.ndarray: 转正并紧凑裁剪后的字符二值图像。
    """
    h_roi, w_roi = thresh.shape[:2]
    rect = cv2.minAreaRect(cnt)
    (cx, cy), (w, h), angle = rect

    # 数字 1/2/3 均为竖直长轴字符：确保旋转后长边沿垂直方向
    if w < h:
        deskew_angle = angle
    else:
        deskew_angle = angle + 90

    M = cv2.getRotationMatrix2D((cx, cy), deskew_angle, 1.0)
    rotated = cv2.warpAffine(
        thresh, M, (w_roi, h_roi),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    cnts, _ = cv2.findContours(rotated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        return thresh[by:by + bh, bx:bx + bw]

    # 取旋转后中心距离原字符中心最近的轮廓作为主字符
    best_c = min(
        cnts,
        key=lambda c: np.hypot(
            cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] / 2.0 - cx,
            cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] / 2.0 - cy
        )
    )
    bx, by, bw, bh = cv2.boundingRect(best_c)
    return rotated[by:by + bh, bx:bx + bw]


def _extract_digit_scores_at_ratio(frame: np.ndarray,
                                   cx: int, cy: int, radius: int,
                                   classifier: DigitClassifier,
                                   inner_ratio: float) -> tuple[dict[int, float], bool]:
    """在指定核区比例下提取数字得分，并反馈主轮廓是否触及裁剪圆周边界。"""
    h_img, w_img = frame.shape[:2]
    inner_r = max(8, int(radius * inner_ratio))

    x1, y1 = max(0, cx - inner_r), max(0, cy - inner_r)
    x2, y2 = min(w_img, cx + inner_r), min(h_img, cy + inner_r)
    if x2 <= x1 or y2 <= y1:
        return {1: 0.0, 2: 0.0, 3: 0.0}, False

    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    local_cx = cx - x1
    local_cy = cy - y1

    # 仅保留内圆范围内的像素，屏蔽四角矩形外缘
    circular_mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.circle(circular_mask, (local_cx, local_cy), inner_r, 255, -1)

    inner_pixels = gray[circular_mask > 0]
    if len(inner_pixels) == 0:
        return {1: 0.0, 2: 0.0, 3: 0.0}, False

    # 0. 白纸低饱和度校验：真实地面环靶为中心白纸（S 中位数通常 10~35），排除高饱和彩色物块反光误入
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    inner_s = hsv_roi[:, :, 1][circular_mask > 0]
    if float(np.median(inner_s)) > 85.0:
        return {1: 0.0, 2: 0.0, 3: 0.0}, False

    # 1. 核心灰度动态范围与对比度门限校验
    # 抬高摄像头后距离较远，细笔画受亚像素混叠影响 rng 会自然收缩至 40~55，结合标准差自适应放宽
    gray_rng = int(np.ptp(inner_pixels))
    gray_std = float(np.std(inner_pixels))
    if gray_rng < 38 or (gray_rng < 52 and gray_std < 11.0) or gray_std < 9.0:
        return {1: 0.0, 2: 0.0, 3: 0.0}, False

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    # 白底黑字：使用反相 Otsu 自适应二值化，输出白字黑底
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    thresh = cv2.bitwise_and(thresh, circular_mask)

    # 2. 前景黑色像素占空比校验 (数字笔画在内圆占比通常在 2.5% ~ 42%，兼容外径偏大时的细瘦数字 1，同时排除极碎杂点与大片阴影/环内壁)
    fg_count = cv2.countNonZero(thresh)
    circle_area = cv2.countNonZero(circular_mask)
    fg_ratio = fg_count / max(1, circle_area)
    if fg_ratio < 0.025 or fg_ratio > 0.42:
        return {1: 0.0, 2: 0.0, 3: 0.0}, False

    # 2b. 白纸背景均匀度与黑白对比度校验：排除机械爪/阴影/地面杂物等非均匀高噪伪圆中心
    bg_pixels = gray[(circular_mask > 0) & (thresh == 0)]
    fg_pixels = gray[(circular_mask > 0) & (thresh > 0)]
    if len(bg_pixels) == 0 or len(fg_pixels) == 0:
        return {1: 0.0, 2: 0.0, 3: 0.0}, False
    bg_std = float(np.std(bg_pixels))
    bg_contrast = float(np.median(bg_pixels) - np.median(fg_pixels))
    if bg_std > 18.0 or (bg_std / max(1.0, bg_contrast)) > 0.25:
        return {1: 0.0, 2: 0.0, 3: 0.0}, False

    # 轻度闭运算连接细微断点，同时防止粘连边界
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    if inner_r <= 28:
        # 相机抬高小半径场景追加水平定向闭运算，保护数字 3 中腰细横梁连通
        k_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k_horiz, iterations=1)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {1: 0.0, 2: 0.0, 3: 0.0}, False

    min_area = max(8, int(np.pi * (inner_r ** 2) * 0.025))
    max_area = int(np.pi * (inner_r ** 2) * 0.45)

    candidates = []
    frag_candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue

        # 使用图像矩 (Image Moments) 计算像素物理质心，杜绝斜角/楔形阴影利用外接矩形中心逃逸
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            cnt_cx = M["m10"] / M["m00"]
            cnt_cy = M["m01"] / M["m00"]
        else:
            bx, by, bw, bh = cv2.boundingRect(cnt)
            cnt_cx = bx + bw / 2.0
            cnt_cy = by + bh / 2.0

        dist_to_center = np.hypot(cnt_cx - local_cx, cnt_cy - local_cy)
        # 收集近心碎片点集，供衬线细笔画断笔时合并评估
        if dist_to_center <= max(6.0, inner_r * 0.72):
            frag_candidates.append(cnt)

        # 真实数字质心位于内圆核心区域内，容许轻微斜视偏心
        if dist_to_center > max(6.0, inner_r * 0.62):
            continue

        bx, by, bw, bh = cv2.boundingRect(cnt)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        # 3. 旋转无关主轴宽高比校验: 使用最小外接旋转矩形，防止 30°/60° 斜置数字因轴对齐框接近正方形而被提前过滤
        if (max(rw, rh) / max(1.0, float(min(rw, rh)))) < 1.10:
            continue

        # 4. 实心度/凸包镂空校验: 数字 1/2/3 存在笔画弯折和凹陷镂空，solidity 必须在 0.20 ~ 0.70 之间，排除实心团块
        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / max(1.0, hull_area)
        if solidity > 0.70 or solidity < 0.20:
            continue

        candidates.append((cnt, area, dist_to_center, bx, by, bw, bh))

    if not candidates:
        return {1: 0.0, 2: 0.0, 3: 0.0}, False

    # 评估最大有效中心轮廓（先自动纠偏再分类）
    largest = max(candidates, key=lambda c: c[1])
    cnt_largest = largest[0]
    pts = cnt_largest.reshape(-1, 2)
    max_rim_dist = float(np.max(np.hypot(pts[:, 0] - local_cx, pts[:, 1] - local_cy)))
    touched_rim = max_rim_dist >= (inner_r - 2.0)

    crop_largest = deskew_and_crop(thresh, cnt_largest)

    # 5. 纠偏后直立宽高比与笔画均匀度校验
    hc, wc = crop_largest.shape[:2]
    if (hc / max(1.0, float(wc))) < 1.10:
        return {1: 0.0, 2: 0.0, 3: 0.0}, touched_rim
    top_w = np.mean([np.count_nonzero(row) for row in crop_largest[:max(1, hc // 3)] if np.count_nonzero(row) > 0]) or 0.0
    bot_w = np.mean([np.count_nonzero(row) for row in crop_largest[2 * hc // 3:] if np.count_nonzero(row) > 0]) or 0.0
    taper_ratio = max(top_w, bot_w) / max(0.1, min(top_w, bot_w)) if (top_w > 0 and bot_w > 0) else 1.0

    best_scores = classifier.evaluate(crop_largest)
    if taper_ratio > 1.85:
        # 明显楔形梯形阴影，坚决惩罚 1
        best_scores[1] *= 0.15

    # 若存在多个离散笔画碎片（包含断笔底座/弧段），合并点集再评估一次取较优结果
    if len(frag_candidates) > 1:
        merged_pts = np.vstack(frag_candidates)
        (_, _), (mrw, mrh), _ = cv2.minAreaRect(merged_pts)
        if (max(mrw, mrh) / max(1.0, float(min(mrw, mrh)))) >= 1.10:
            crop_merged = deskew_and_crop(thresh, merged_pts)
            if (crop_merged.shape[0] / max(1.0, float(crop_merged.shape[1]))) >= 1.10:
                scores_merged = classifier.evaluate(crop_merged)
                if max(scores_merged.values()) > max(best_scores.values()):
                    best_scores = scores_merged

    return best_scores, touched_rim


def extract_digit_scores_from_ring(frame: np.ndarray,
                                    cx: int, cy: int, radius: int,
                                    classifier: DigitClassifier,
                                    inner_ratio: float = 0.42) -> dict[int, float]:
    """从黑色圆环中心白色核心区提取并识别数字，返回对 1、2、3 的分类得分。

    处理管线:
        1. 严格截取 `inner_ratio * radius` 内圆区域，屏蔽内环黑线；
        2. 若默认核区边界截断字符轮廓，自动以 `0.48` 核区比例补充评估，防止锁定中圈环时切掉 `2/3` 上下弯钩；
        3. 检查核心区灰度动态范围与标准差，过滤纯白空环与均匀阴影；
        4. 反色 Otsu 二值化、前景占空比与凸包镂空度筛选；
        5. 纠偏裁剪后调用 `classifier.evaluate()`（若多碎块则同时评估合并簇取较高分）。

    参数:
        frame (np.ndarray): 原始 BGR 图像。
        cx, cy (int): 检出的圆环圆心坐标（像素）。
        radius (int): 检出的圆环外半径（像素）。
        classifier (DigitClassifier): 数字分类器实例。
        inner_ratio (float): 核心检索区半径比例，默认 0.42。

    返回值:
        dict[int, float]: `{1: score1, 2: score2, 3: score3}` 置信度字典。
    """
    best_scores, touched_rim = _extract_digit_scores_at_ratio(
        frame, cx, cy, radius, classifier, inner_ratio
    )
    if touched_rim and inner_ratio < 0.48:
        exp_scores, exp_touched = _extract_digit_scores_at_ratio(
            frame, cx, cy, radius, classifier, 0.48
        )
        exp_best_digit = max(exp_scores, key=exp_scores.get)
        # 仅当扩展核区后轮廓完全脱离边界，或明确挽救出更高分的 2/3 时采纳，防止触边黑环弧线误判为 1
        if (not exp_touched and max(exp_scores.values()) >= 0.55) or (
            exp_best_digit in (2, 3) and max(exp_scores.values()) > max(best_scores.values())
        ):
            best_scores = exp_scores
    return best_scores


def match_rings_to_digits(ring_scores_list: list[dict[int, float]],
                          min_confidence: float = 0.55,
                          min_margin: float = 0.06) -> list[int]:
    """在多个候选圆环之间执行全局互斥数字分配（1、2、3 唯一对应），并附带死区保护。

    优化目标:
        在保证最多 3 个数字 1/2/3 不重复冲突的前提下，优先最大化成功识别的数字个数，
        其次最大化置信度总和；若最优分与次优分差值小于 `min_margin`，则安全降级为 5（未知）。

    参数:
        ring_scores_list (list[dict[int, float]]): 每个候选圆环的数字得分字典列表。
        min_confidence (float): 认定为有效数字的最低置信度门限，默认 0.55。
        min_margin (float): 最高分领先第二名的最小安全差值，默认 0.06。

    返回值:
        list[int]: 与输入圆环等长的分配编号列表（1、2、3 或 5）。
    """
    n_rings = len(ring_scores_list)
    if n_rings == 0:
        return []

    all_digits = [1, 2, 3]

    import itertools
    best_assignment = [5] * n_rings
    best_total_score = -1.0

    # 枚举 1/2/3 到各圆环的全部无重复排列组合
    possible_permutations = list(itertools.permutations(all_digits, min(n_rings, 3)))
    if n_rings > 3:
        base_perms = possible_permutations
        possible_permutations = []
        for p in base_perms:
            possible_permutations.append(p + (5,) * (n_rings - 3))

    for perm in possible_permutations:
        current_score = 0.0
        current_valid_count = 0
        valid_perm = list(perm)

        for ring_idx, digit in enumerate(valid_perm):
            score = ring_scores_list[ring_idx].get(digit, 0.0)
            if score >= min_confidence:
                current_score += score
                current_valid_count += 1
            else:
                valid_perm[ring_idx] = 5

        # 有效识别数量权重为 10.0，确保优先最大化识别出的环总数
        composite_score = current_valid_count * 10.0 + current_score
        if composite_score > best_total_score:
            best_total_score = composite_score
            best_assignment = valid_perm

    # 死区保护：若目标得分低于阈值，或第一名与第二名置信度差值不足 min_margin，降级为 5（未知）
    safe_assignment = list(best_assignment)
    for ring_idx, digit in enumerate(safe_assignment):
        if digit in (1, 2, 3):
            scores = ring_scores_list[ring_idx]
            target_score = scores.get(digit, 0.0)
            sorted_vals = sorted(scores.values(), reverse=True)
            margin = sorted_vals[0] - sorted_vals[1] if len(sorted_vals) > 1 else sorted_vals[0]
            if target_score < min_confidence or margin < min_margin:
                safe_assignment[ring_idx] = 5

    return safe_assignment
