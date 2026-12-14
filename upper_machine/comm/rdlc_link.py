"""基于串口的 RDLC 通信链路封装模块（串口字节传输 + 流式 RDLC 帧编解码）。

使用示例:
    >>> from upper_machine.comm import SerialConfig, RdlcSerialLink
    >>> link = RdlcSerialLink(SerialConfig(port="/dev/ttyUSB0", baudrate=115200))
    >>> # link.open()
    >>> # link.send(b"\\x03156+123+516+231")   # 发送任务码帧
    >>> # frame = link.receive(timeout=0.5)   # 阻塞/超时读取一帧下位机回报
    >>> # link.close()
"""

from __future__ import annotations

import queue

from .codec import RdlcCodec
from .config import SerialConfig
from .frame import RdlcFrame
from .transport import SerialTransport


class RdlcSerialLink:
    """RDLC 串口通信总控链路：将后台线程串口读写与流式帧解码器串联起来。

    工作流程:
        1. `open()` 启动 `SerialTransport` 后台读线程；
        2. 串口收到任意长度字节流后，异步回调 `_on_bytes()`；
        3. `_on_bytes()` 将字节流喂入 `RdlcCodec.feed()`，解析出的完整 `RdlcFrame` 放入线程安全队列 `_frames`；
        4. 主线程通过 `receive()` 从 `_frames` 消费已校验帧，通过 `send()` 编码并发送帧。
    """

    def __init__(self, config: SerialConfig) -> None:
        """初始化 RDLC 串口链路对象（此时尚未打开硬件串口）。

        参数:
            config (SerialConfig): 串口及 RDLC 地址/载荷配置对象。
        """
        # config: 保存串口参数与本地/远端 RDLC 地址配置
        self.config = config
        # codec: RDLC 流式帧编解码器实例
        self.codec = RdlcCodec(config.max_payload_size, config.escape_enabled)
        # _frames: 线程安全的已解码帧接收队列，连接串口读线程与上层业务线程
        self._frames: queue.Queue[RdlcFrame] = queue.Queue()
        # transport: 底层 pyserial 异步字节收发器
        self.transport = SerialTransport(
            config.port, config.baudrate, config.timeout, self._on_bytes
        )

    def open(self) -> None:
        """打开底层串口设备并启动后台异步接收线程。"""
        self.transport.open()

    def close(self) -> None:
        """停止后台接收线程并安全关闭串口连接。"""
        self.transport.close()

    def send(self, payload: bytes, *, dst: int | None = None, src: int | None = None) -> bytes:
        """将应用层载荷打包为 RDLC 帧并经由串口写出。

        参数:
            payload (bytes): 待发送的二进制载荷（如指令 ID + 参数）。
            dst (int | None): 目标节点地址；为 None 时使用 `config.remote_address`。
            src (int | None): 源节点地址；为 None 时使用 `config.local_address`。

        返回值:
            bytes: 实际发送到串口线上的完整 RDLC 字节帧（含帧头、CRC 与帧尾）。
        """
        # frame: 经编码后的完整二进制帧数据
        frame = self.codec.encode(
            self.config.local_address if src is None else src,
            self.config.remote_address if dst is None else dst,
            payload,
        )
        self.transport.write(frame)
        return frame

    def receive(self, timeout: float | None = None) -> RdlcFrame:
        """从接收队列取出一条已校验的 RDLC 帧。

        参数:
            timeout (float | None): 超时时间（秒）。0 表示非阻塞立即返回；None 表示一直阻塞等待。

        返回值:
            RdlcFrame: 解码并校验通过的 RDLC 帧对象。

        异常:
            queue.Empty: 在超时时间内队列中无新帧可读时抛出。
        """
        return self._frames.get(timeout=timeout)

    def _on_bytes(self, data: bytes) -> None:
        """串口后台接收线程的内部回调：将新到达字节流喂入解码器并入队完整帧。

        参数:
            data (bytes): 底层串口单次读取到的原始字节块（可能是半帧、一帧或多帧粘包）。
        """
        for frame in self.codec.feed(data):
            self._frames.put(frame)
