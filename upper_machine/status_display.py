"""全屏任务码与夹爪统计状态监视面板组件（3 行自适应卡片布局）。

界面布局说明:
  - 第 1 行: 第一批任务码 'xxx + xxx'（超大加粗居中字体）
  - 第 2 行: 第二批任务码 'xxx + xxx'（超大加粗居中字体）
  - 第 3 行: 实时进度统计 '抓取：X   放置：Y'（紧凑中文字体）
  - 全屏自适应：自动探测当前屏幕分辨率并动态缩放字号与边距，确保不同尺寸显示器无截断。

使用示例:
    >>> from upper_machine.status_display import TaskDisplay
    >>> disp = TaskDisplay(width=1024, height=600, fullscreen=False, task_code="156+123+516+231")
    >>> disp.set_counts(pick=3, place=2)
    >>> frame = disp.render_frame()   # 获取 BGR numpy 画面供 cv2.imshow 或单元测试验证
    >>> frame.shape
    (600, 1024, 3)
    >>> # disp.run()                  # 阻塞式打开独立交互监视窗口
"""

import ctypes
import glob
import os
import sys
import threading
from typing import List, Tuple

os.environ["QT_QPA_PLATFORM"] = "xcb"
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def detect_screen_resolution() -> Tuple[int, int]:
    """跨环境自动探测当前显示器分辨率（依次尝试 Linux X11、Framebuffer，缺省回退 1920x1080）。

    返回值:
        Tuple[int, int]: `(屏幕宽度, 屏幕高度)`（像素）。
    """
    # 1. 尝试调用 libX11 读取当前 X Server 默认屏幕尺寸
    try:
        x11 = ctypes.cdll.LoadLibrary("libX11.so.6")
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        d = x11.XOpenDisplay(None)
        if d:
            d_ptr = ctypes.c_void_p(d)
            s = x11.XDefaultScreen(d_ptr)
            w = x11.XDisplayWidth(d_ptr, s)
            h = x11.XDisplayHeight(d_ptr, s)
            x11.XCloseDisplay(d_ptr)
            if w > 0 and h > 0:
                return w, h
    except Exception:
        pass

    # 2. 若无 X11（如纯控制台/树莓派帧缓冲），读取 fb0 虚拟分辨率
    try:
        fb_path = "/sys/class/graphics/fb0/virtual_size"
        if os.path.exists(fb_path):
            with open(fb_path, "r") as f:
                parts = f.read().strip().split(",")
                if len(parts) == 2:
                    return int(parts[0]), int(parts[1])
    except Exception:
        pass

    return 1920, 1080


def find_chinese_font() -> str | None:
    """检索系统中支持中文字符渲染的 TrueType/TTC 字体文件路径。

    返回值:
        str | None: 找到的字体文件绝对路径；全部未命中时返回 None（将降级为 PIL 默认字体）。
    """
    preferred = [
        "/usr/share/fonts/TTF/LXGWWenKai-Regular.ttf",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/wps-fonts/timesbd.ttf",
    ]
    for p in preferred:
        if os.path.exists(p):
            return p

    # 兜底遍历系统字体目录，通过试渲染 "抓取" 验证是否含中文字形
    for p in glob.glob("/usr/share/fonts/**/*.ttf", recursive=True):
        try:
            f = ImageFont.truetype(p, 24)
            img = Image.new("L", (40, 40))
            d = ImageDraw.Draw(img)
            bbox = d.textbbox((0, 0), "抓取", font=f)
            if bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                return p
        except Exception:
            continue

    return None


class TaskDisplay:
    """线程安全的 12 位 4 组任务码与夹爪计数全屏状态监视组件。"""

    GROUP_LABELS = ["第一批物料颜色", "第一批放置环号", "第二批物料颜色", "第二批放置环号"]

    def __init__(self,
                 width: int | None = None,
                 height: int | None = None,
                 fullscreen: bool = True,
                 show_group_labels: bool = True,
                 window_name: str = "Robot Task & Gripper Monitor",
                 task_code: str | None = None):
        """初始化显示面板状态、配色主题与屏幕尺寸。

        参数:
            width (int | None): 画布宽度（像素），为 None 时自动读取当前屏幕宽度。
            height (int | None): 画布高度（像素），为 None 时自动读取当前屏幕高度。
            fullscreen (bool): 是否默认以全屏模式展示窗口，默认 True。
            show_group_labels (bool): 预留分组标签展示开关，默认 True。
            window_name (str): OpenCV 窗口标题名称。
            task_code (str | None): 初始任务码字符串，None 表示等待扫描状态（显示 `--- + ---`）。
        """
        self.lock = threading.Lock()
        self.running = False
        self.thread: threading.Thread | None = None
        self.window_name = window_name
        self.fullscreen = fullscreen
        self.show_group_labels = show_group_labels

        # 自动匹配屏幕尺寸或使用用户指定的宽高
        detected_w, detected_h = detect_screen_resolution()
        self.width = width or detected_w
        self.height = height or detected_h

        # 状态数据：未检测到二维码前 task_code 保持为 None
        self.task_code: str | None = str(task_code).strip() if task_code else None
        self.pick_count: int = 0   # 已抓取计数
        self.place_count: int = 0  # 已放置计数

        # 主题配色（PIL RGB 空间）
        self.bg_color = (15, 23, 42)              # 深海石板蓝背景 (#0F172A)
        self.card_bg = (30, 41, 59)               # 卡片底色 (#1E293B)
        self.card_border = (56, 189, 248)         # 激活态亮青色边框 (#38BDF8)
        self.card_border_waiting = (71, 85, 105)  # 等待态暗灰边框
        self.task_color = (56, 189, 248)          # 任务码亮青色数字
        self.placeholder_color = (100, 116, 139)  # 占位符 '---' 灰色
        self.plus_color = (148, 163, 184)         # 加号 '+' 浅灰
        self.plus_color_waiting = (71, 85, 105)
        self.label_color = (203, 213, 225)        # 统计标签亮灰
        self.sub_label_color = (148, 163, 184)    # 副标签灰
        self.pick_color = (74, 222, 128)          # 抓取数字翡翠绿 (#4ADE80)
        self.place_color = (251, 146, 60)         # 放置数字琥珀橙 (#FB923C)
        self.divider_color = (51, 65, 85)         # 分隔线颜色
        self.warn_color = (251, 191, 36)          # 等待提示琥珀黄

        self.font_path = find_chinese_font()

    def set_task_code(self, code: str | None):
        """线程安全地更新当前显示的任务码；传入 None 或空字符串可清空并恢复等待占位符。

        参数:
            code (str | None): 新任务码字符串或 None。
        """
        with self.lock:
            if code is None or not str(code).strip():
                self.task_code = None
            else:
                self.task_code = str(code).strip()

    def set_counts(self, pick: int | None = None, place: int | None = None):
        """线程安全地直接覆写抓取/放置计数值（下限截断为 0）。

        参数:
            pick (int | None): 目标抓取计数，None 表示保持不变。
            place (int | None): 目标放置计数，None 表示保持不变。
        """
        with self.lock:
            if pick is not None:
                self.pick_count = max(0, int(pick))
            if place is not None:
                self.place_count = max(0, int(place))

    def increment_pick(self, delta: int = 1):
        """对抓取计数执行相对增减（支持正负增量，最低不小于 0）。

        参数:
            delta (int): 计数增量，默认 +1。
        """
        with self.lock:
            self.pick_count = max(0, self.pick_count + delta)

    def increment_place(self, delta: int = 1):
        """对放置计数执行相对增减（支持正负增量，最低不小于 0）。

        参数:
            delta (int): 计数增量，默认 +1。
        """
        with self.lock:
            self.place_count = max(0, self.place_count + delta)

    def _parse_groups(self, task_str: str | None) -> Tuple[List[str], bool]:
        """将任务码字符串拆分为 4 组子串并返回 `(分组列表, 是否有效)`。

        参数:
            task_str (str | None): 原始任务码文本。

        返回值:
            Tuple[List[str], bool]: `(各组字符串列表, 是否非空有效)`。
        """
        if not task_str:
            return ["---", "---", "---", "---"], False

        clean = task_str.strip()
        if "+" in clean:
            parts = [p.strip() for p in clean.split("+") if p.strip()]
            if len(parts) == 4:
                return parts, True
            elif parts:
                return parts, True

        digits = "".join(filter(str.isdigit, clean))
        if len(digits) >= 12:
            return [digits[0:3], digits[3:6], digits[6:9], digits[9:12]], True
        elif len(digits) >= 3:
            return [digits[i:i + 3] for i in range(0, len(digits), 3)], True

        return [clean], True

    def _get_font(self, size: int) -> ImageFont.FreeTypeFont:
        """按指定字号加载系统字体对象（未找到中文字体时回退为 PIL 默认字体）。"""
        if self.font_path:
            return ImageFont.truetype(self.font_path, size)
        return ImageFont.load_default()

    def render_frame(self) -> np.ndarray:
        """将当前状态渲染为 3 行卡片界面并返回供 OpenCV 显示的 BGR 图像矩阵。

        布局分配:
            - Row 1 (39%): 第一批任务码 'xxx + xxx'
            - Row 2 (39%): 第二批任务码 'xxx + xxx'
            - Row 3 (22%): 夹爪统计 '抓取：X          放置：Y'

        返回值:
            np.ndarray: 尺寸为 `(height, width, 3)` 的 BGR uint8 图像。
        """
        with self.lock:
            raw_task = self.task_code
            pick_cnt = self.pick_count
            place_cnt = self.place_count

        W, H = self.width, self.height

        img = Image.new("RGB", (W, H), self.bg_color)
        draw = ImageDraw.Draw(img)

        # ── 1. 将任务码解析为第一批 (r1_1, r1_2) 与第二批 (r2_1, r2_2) ──
        is_valid = bool(raw_task and str(raw_task).strip())
        if is_valid:
            clean = str(raw_task).strip()
            if "+" in clean:
                parts = [p.strip() for p in clean.split("+") if p.strip()]
                if len(parts) >= 4:
                    r1_1, r1_2 = parts[0], parts[1]
                    r2_1, r2_2 = parts[2], parts[3]
                elif len(parts) >= 2:
                    r1_1, r1_2 = parts[0], parts[1]
                    r2_1, r2_2 = "---", "---"
                else:
                    r1_1, r1_2 = parts[0], "---"
                    r2_1, r2_2 = "---", "---"
            else:
                digits = "".join(filter(str.isdigit, clean))
                if len(digits) >= 12:
                    r1_1, r1_2 = digits[0:3], digits[3:6]
                    r2_1, r2_2 = digits[6:9], digits[9:12]
                else:
                    r1_1, r1_2 = clean, "---"
                    r2_1, r2_2 = "---", "---"
        else:
            r1_1, r1_2 = "---", "---"
            r2_1, r2_2 = "---", "---"

        # ── 2. 计算 3 行卡片几何尺寸与动态字体安全缩放 ──
        margin_x = int(W * 0.04)
        margin_y = int(H * 0.03)
        gap_y = int(H * 0.025)
        card_w = W - margin_x * 2

        # 高度占比分配：第 1/2 行各约 39%，第 3 行约 22%
        avail_h = H - margin_y * 2 - gap_y * 2
        row_h_1 = int(avail_h * 0.39)
        row_h_2 = int(avail_h * 0.39)
        row_h_3 = avail_h - row_h_1 - row_h_2

        y1 = margin_y
        y2 = y1 + row_h_1 + gap_y
        y3 = y2 + row_h_2 + gap_y

        card_radius = max(6, int(row_h_1 * 0.10))

        # 初始超大字号，再分别按高度 75% 与宽度 88% 进行防溢出保护缩放
        font_size_large = int(row_h_1 * 0.78)
        font_large = self._get_font(font_size_large)
        font_plus = self._get_font(int(font_size_large * 0.85))

        sample_h = font_large.getbbox("888")[3] - font_large.getbbox("888")[1]
        if sample_h > row_h_1 * 0.75:
            scale_h = (row_h_1 * 0.75) / sample_h
            font_size_large = max(20, int(font_size_large * scale_h))
            font_large = self._get_font(font_size_large)
            font_plus = self._get_font(int(font_size_large * 0.85))

        test_w = (font_large.getbbox("888")[2] - font_large.getbbox("888")[0]) * 2 + (font_plus.getbbox(" + ")[2] - font_plus.getbbox(" + ")[0])
        if test_w > card_w * 0.88:
            scale_w = (card_w * 0.88) / test_w
            font_size_large = max(20, int(font_size_large * scale_w))
            font_large = self._get_font(font_size_large)
            font_plus = self._get_font(int(font_size_large * 0.85))

        card_border_active = self.card_border
        card_border_dim = self.card_border_waiting
        digit_color = self.task_color if is_valid else self.placeholder_color
        plus_color = self.plus_color if is_valid else (71, 85, 105)

        # ── 3. 绘制单行任务码卡片辅助闭包 ──
        def draw_code_card(y: int, h: int, p1: str, p2: str):
            """在指定垂直位置绘制居中显示 `p1 + p2` 的圆角任务卡片。"""
            border_col = card_border_active if is_valid else card_border_dim

            draw.rounded_rectangle(
                [(margin_x, y), (margin_x + card_w, y + h)],
                radius=card_radius,
                fill=self.card_bg,
                outline=border_col,
                width=2
            )

            cur_font_large = font_large
            cur_font_plus = font_plus

            bbox1 = cur_font_large.getbbox(p1)
            w1 = bbox1[2] - bbox1[0]
            bbox_p = cur_font_plus.getbbox(" + ")
            wp = bbox_p[2] - bbox_p[0]
            bbox2 = cur_font_large.getbbox(p2)
            w2 = bbox2[2] - bbox2[0]

            total_w = w1 + wp + w2
            if total_w > card_w * 0.88:
                scale = (card_w * 0.88) / total_w
                cur_font_large = self._get_font(max(14, int(font_size_large * scale)))
                cur_font_plus = self._get_font(max(12, int(font_size_large * 0.85 * scale)))
                bbox1 = cur_font_large.getbbox(p1)
                w1 = bbox1[2] - bbox1[0]
                bbox_p = cur_font_plus.getbbox(" + ")
                wp = bbox_p[2] - bbox_p[0]
                bbox2 = cur_font_large.getbbox(p2)
                w2 = bbox2[2] - bbox2[0]
                total_w = w1 + wp + w2

            sx = margin_x + (card_w - total_w) // 2

            # 基于实际字形包围盒垂直精确居中
            ty1 = y + (h - (bbox1[3] - bbox1[1])) // 2 - bbox1[1]
            typ = y + (h - (bbox_p[3] - bbox_p[1])) // 2 - bbox_p[1]
            ty2 = y + (h - (bbox2[3] - bbox2[1])) // 2 - bbox2[1]

            draw.text((sx - bbox1[0], ty1), p1, fill=digit_color, font=cur_font_large)
            draw.text((sx + w1 - bbox_p[0], typ), " + ", fill=plus_color, font=cur_font_plus)
            draw.text((sx + w1 + wp - bbox2[0], ty2), p2, fill=digit_color, font=cur_font_large)

        # 绘制第 1 行与第 2 行任务卡片
        draw_code_card(y1, row_h_1, r1_1, r1_2)
        draw_code_card(y2, row_h_2, r2_1, r2_2)

        # ── 4. 绘制第 3 行夹爪统计卡片（抓取：X   放置：Y） ──
        draw.rounded_rectangle(
            [(margin_x, y3), (margin_x + card_w, y3 + row_h_3)],
            radius=card_radius,
            fill=self.card_bg,
            outline=card_border_dim,
            width=2
        )

        stat_font_size = int(row_h_3 * 0.42)
        font_stat = self._get_font(stat_font_size)

        segments = [
            ("抓取：", self.label_color),
            (f" {pick_cnt} ", self.pick_color),
            ("          放置：", self.label_color),
            (f" {place_cnt} ", self.place_color),
        ]

        total_stat_w = sum(font_stat.getbbox(t)[2] - font_stat.getbbox(t)[0] for t, _ in segments)
        if total_stat_w > card_w * 0.85:
            scale = (card_w * 0.85) / total_stat_w
            stat_font_size = max(16, int(stat_font_size * scale))
            font_stat = self._get_font(stat_font_size)
            total_stat_w = sum(font_stat.getbbox(t)[2] - font_stat.getbbox(t)[0] for t, _ in segments)

        sx = margin_x + (card_w - total_stat_w) // 2
        sy = y3 + (row_h_3 - stat_font_size) // 2

        cur_x = sx
        for text, col in segments:
            bbox = font_stat.getbbox(text)
            draw.text((cur_x - bbox[0], sy - bbox[1]), text, fill=col, font=font_stat)
            cur_x += bbox[2] - bbox[0]

        # 转换 PIL RGB 为 OpenCV 常用的 BGR 格式数组返回
        rgb_arr = np.array(img)
        return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)

    def run(self):
        """阻塞式启动显示窗口事件循环（支持键盘调试快捷键 f/q/ESC/1/2/3/4/t）。"""
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        if self.fullscreen:
            cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(self.window_name, self.width, self.height)

        self.running = True
        print(f"[Display] Window active: {self.width}x{self.height} (Fullscreen={self.fullscreen})")

        while self.running:
            frame = self.render_frame()
            cv2.imshow(self.window_name, frame)

            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                break
            elif key == ord("f"):
                # 切换全屏/窗口模式
                self.fullscreen = not self.fullscreen
                prop = cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, prop)
                if not self.fullscreen:
                    cv2.resizeWindow(self.window_name, self.width, self.height)
            elif key in (ord("1"), ord("+"), ord("=")):
                self.increment_pick(1)
            elif key in (ord("2"), ord("]")):
                self.increment_place(1)
            elif key in (ord("3"), ord("-"), ord("_")):
                self.increment_pick(-1)
            elif key in (ord("4"), ord("[")):
                self.increment_place(-1)
            elif key == ord("t"):
                # 循环切换测试任务码示例
                demo_codes = [
                    "156+123+516+231",
                    "123+231+312+123",
                    "642+135+246+531",
                    None,
                ]
                cur_idx = demo_codes.index(self.task_code) if self.task_code in demo_codes else -1
                self.set_task_code(demo_codes[(cur_idx + 1) % len(demo_codes)])

        self.running = False
        cv2.destroyWindow(self.window_name)
        print("[Display] Window closed.")

    def start(self):
        """在后台守护线程中启动独立显示循环（仅独立调试时使用；主程序由主线程刷新）。"""
        if self.running:
            return
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def stop(self):
        """通知后台显示线程退出并等待回收。"""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)


if __name__ == "__main__":
    # 独立测试入口：可直接运行 `python -m upper_machine.status_display --code 156+123+516+231`
    import argparse
    parser = argparse.ArgumentParser(description="TaskDisplay Runner")
    parser.add_argument("--width", type=int, default=1024, help="Window width")
    parser.add_argument("--height", type=int, default=600, help="Window height")
    parser.add_argument("--code", type=str, default="156+123+516+231", help="Task code string")
    parser.add_argument("--pick", type=int, default=0, help="Initial pick count")
    parser.add_argument("--place", type=int, default=0, help="Initial place count")
    parser.add_argument("--fullscreen", action="store_true", help="Start fullscreen")
    args = parser.parse_args()

    disp = TaskDisplay(width=args.width, height=args.height, fullscreen=args.fullscreen, task_code=args.code)
    disp.set_counts(pick=args.pick, place=args.place)
    disp.run()

