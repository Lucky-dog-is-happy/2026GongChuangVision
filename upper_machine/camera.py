"""多线程非阻塞摄像头读取封装模块。

功能说明:
    使用独立的后台守护线程不断从 OpenCV VideoCapture 抽取最新帧并覆盖缓存，
    彻底消除摄像头内部缓冲区积压导致的画面延迟（lag），让视觉主循环始终拿到最新图像。

使用示例:
    >>> from upper_machine.camera import ThreadedCamera
    >>> cam = ThreadedCamera(0, width=640, height=480)
    >>> if cam.start():
    ...     ok, frame = cam.read()
    ...     cam.stop()
"""

import os
import re
import sys
import threading
import time

import cv2
import numpy as np


def _resolve_v4l2_index(src: int | str) -> int | None:
    """将整数索引或 `/dev/videoN`（含软链接）解析为 V4L2 后端所需的整数索引。"""
    if isinstance(src, int):
        return src
    text = str(src).strip()
    if text.isdigit():
        return int(text)
    resolved = os.path.realpath(text)
    match = re.fullmatch(r"/dev/video(\d+)", resolved)
    if match:
        return int(match.group(1))
    return None


class ThreadedCamera:
    """非阻塞多线程摄像头读取器，持续抓取并保存最新一帧图像。"""

    def __init__(self, src: int | str, width: int = 640, height: int = 480, fps: int = 30):
        """初始化摄像头设备对象并尝试设置分辨率与帧率。

        参数:
            src (int | str): 摄像头索引号（如 0）或设备节点路径（如 '/dev/video20'）。
            width (int): 期望采集图像宽度（像素），默认 640。
            height (int): 期望采集图像高度（像素），默认 480。
            fps (int): 期望采集帧率（FPS），默认 30。
        """
        # src: 摄像头设备源（整数索引或设备路径）
        self.src = src
        # width / height / fps: 目标采集分辨率与帧率
        self.width = width
        self.height = height
        self.fps = fps
        # cap: OpenCV VideoCapture 实例
        self.cap = self._open_capture()
        # lock: 保护最新帧缓存的线程互斥锁
        self.lock = threading.Lock()
        # frame: 最新采集到的 BGR 图像矩阵
        self.frame: np.ndarray | None = None
        # ret: 最近一次 cap.read() 的成功标志
        self.ret: bool = False
        # running: 控制后台采集线程运行的标志位
        self.running: bool = False
        # thread: 后台守护采集线程句柄
        self.thread: threading.Thread | None = None

    def _open_capture(self) -> cv2.VideoCapture:
        """打开底层 VideoCapture（Linux 下对摄像头设备强制走 V4L2 整数索引，先设 MJPG 再设分辨率与帧率）。"""
        v4l2_idx = _resolve_v4l2_index(self.src) if sys.platform.startswith("linux") else None
        cap = (
            cv2.VideoCapture(v4l2_idx, cv2.CAP_V4L2)
            if v4l2_idx is not None
            else cv2.VideoCapture(self.src)
        )
        if cap.isOpened():
            # 必须先切换 MJPG 再下发分辨率和帧率，避免设备停留在 YUYV 低帧率或被 FFMPEG 接管路径
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
        return cap

    def start(self) -> bool:
        """开启摄像头（若初始化时未打开则重试一次）并启动后台采集线程。

        返回值:
            bool: 摄像头成功打开且采集线程已启动返回 True，否则返回 False。
        """
        if not self.cap.isOpened():
            self.cap = self._open_capture()
        if not self.cap.isOpened():
            return False
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()
        return True

    def _update(self):
        """后台采集线程主循环：高频调用 cap.read() 刷新最新图像缓存。"""
        while self.running:
            ret, frame = self.cap.read()
            with self.lock:
                self.ret = ret
                if ret:
                    self.frame = frame
            # 短暂休眠 2ms 避免空转占满单核 CPU
            time.sleep(0.002)

    def read(self) -> tuple[bool, np.ndarray | None]:
        """线程安全地获取当前最新一帧图像的副本。

        返回值:
            tuple[bool, np.ndarray | None]: (是否成功读到帧, 图像副本数组或 None)。
        """
        with self.lock:
            if self.frame is None:
                return self.ret, None
            return self.ret, self.frame.copy()

    def is_opened(self) -> bool:
        """检查底层 VideoCapture 设备是否处于打开状态。"""
        return self.cap.isOpened()

    def stop(self):
        """停止后台采集线程并释放摄像头硬件资源。"""
        self.running = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=0.5)
        if self.cap.isOpened():
            self.cap.release()
