"""基于 pyserial 的多线程串口字节收发传输层。

使用示例:
    >>> from upper_machine.comm.transport import SerialTransport
    >>> rx_buf = bytearray()
    >>> t = SerialTransport("/dev/ttyUSB0", 115200, on_bytes=lambda b: rx_buf.extend(b))
    >>> # t.open()
    >>> # t.write(b"\\xc0\\x01\\x02\\x00\\x00\\xff\\xff\\x0c")
    >>> # t.close()
"""

from __future__ import annotations

import threading
from collections.abc import Callable

from .errors import SerialTransportError


class SerialTransport:
    """串口硬件封装类：持有 pyserial 端口句柄并通过守护线程持续读取字节流。

    特性:
        - 后台守护线程 `_read_loop` 不断轮询串口接收缓冲区，避免主循环阻塞；
        - 写操作通过 `_write_lock` 互斥加锁，保证多线程并发发送时帧字节不交错。
    """

    def __init__(self, port: str, baudrate: int = 115200, timeout: float = 0.1,
                 on_bytes: Callable[[bytes], None] | None = None) -> None:
        """初始化串口传输对象（延迟到 `open()` 时再实际打开设备）。

        参数:
            port (str): 串口设备路径（如 '/dev/ttyUSB0'）。
            baudrate (int): 波特率，默认 115200。
            timeout (float): pyserial 读操作超时时间（秒），默认 0.1。
            on_bytes (Callable[[bytes], None] | None): 收到字节数据时的回调函数。
        """
        # port_name: 串口设备路径字符串
        self.port_name = port
        # baudrate: 串口波特率
        self.baudrate = baudrate
        # timeout: 串口单次 read() 阻塞超时时间（秒）
        self.timeout = timeout
        # on_bytes: 接收到字节块后的回调处理函数
        self.on_bytes = on_bytes
        # _serial: pyserial.Serial 实例句柄（未打开时为 None）
        self._serial = None
        # _thread: 后台读取串口字节流的线程句柄
        self._thread: threading.Thread | None = None
        # _stop: 线程停止信号事件，置位后读取循环优雅退出
        self._stop = threading.Event()
        # _write_lock: 串口发送互斥锁，防止多线程 write() 导致字节交织
        self._write_lock = threading.Lock()

    @property
    def is_open(self) -> bool:
        """判断串口设备当前是否处于已打开状态。"""
        return bool(self._serial and self._serial.is_open)

    def open(self) -> None:
        """打开串口设备（8N1 无流控）并启动后台读取线程 `serial-rx-thread`。

        异常:
            SerialTransportError: 未安装 pyserial 或无法打开目标串口时抛出。
        """
        if self.is_open:
            return
        # ── 延迟导入 pyserial，便于无串口环境下进行纯逻辑单测 ──
        try:
            import serial
        except ImportError as exc:
            raise SerialTransportError(
                "pyserial is required; please run `pip install pyserial`") from exc
        # ── 配置 8 数据位、无校验、1 停止位、无软硬件流控打开串口 ──
        try:
            self._serial = serial.Serial(
                port=self.port_name, baudrate=self.baudrate,
                bytesize=serial.EIGHTBITS, parity=serial.PARITY_NONE,
                stopbits=serial.STOPBITS_ONE, timeout=self.timeout,
                xonxoff=False, rtscts=False, dsrdtr=False,
            )
        except Exception as exc:
            raise SerialTransportError(f"Cannot open serial port {self.port_name}: {exc}") from exc
        # ── 启动后台守护读取线程 ──
        self._stop.clear()
        self._thread = threading.Thread(target=self._read_loop, name="serial-rx-thread", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """通知接收线程退出、等待线程结束并关闭底层串口句柄。"""
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=max(1.0, self.timeout * 3))
        self._thread = None
        if self._serial:
            self._serial.close()
        self._serial = None

    def write(self, data: bytes) -> None:
        """线程安全地向串口写入指定字节序列。

        参数:
            data (bytes): 待发送的原始字节数据。

        异常:
            SerialTransportError: 串口未打开或底层写出异常时抛出。
        """
        if not self.is_open:
            raise SerialTransportError("Serial port is not open")
        try:
            with self._write_lock:
                self._serial.write(bytes(data))
        except Exception as exc:
            raise SerialTransportError(f"Serial write failed: {exc}") from exc

    def _read_loop(self) -> None:
        """后台串口读取线程主循环：尽量批量读取缓冲区已有字节并触发 `on_bytes` 回调。"""
        while not self._stop.is_set():
            try:
                # 若缓冲区已有数据则一次性全读，否则至少阻塞等待 1 个字节（受 timeout 限制）
                data = self._serial.read(self._serial.in_waiting or 1)
            except Exception:
                if not self._stop.is_set():
                    return
                return
            if data and self.on_bytes:
                self.on_bytes(bytes(data))
