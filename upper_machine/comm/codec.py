"""流式 RDLC 协议帧编码器与状态机解码器。

帧格式说明（非转义标准模式）:
    [FRAME_HEAD (0xC0)] [SRC (1B)] [DST (1B)] [LEN_LOW (1B)] [LEN_HIGH (1B)] [PAYLOAD (N B)] [CRC_LOW (1B)] [CRC_HIGH (1B)] [FRAME_TAIL (0x0C)]
    其中 CRC-16/Modbus 仅针对 PAYLOAD 部分计算，小端序存储。

使用示例:
    >>> from upper_machine.comm.codec import RdlcCodec
    >>> codec = RdlcCodec()
    >>> wire = codec.encode(src=0x01, dst=0x02, payload=b"\\x04\\x01")
    >>> frames = codec.feed(wire[:4]) + codec.feed(wire[4:])  # 支持任意分片喂入
    >>> len(frames), frames[0].payload
    (1, b'\\x04\\x01')
"""

from __future__ import annotations

from enum import Enum, auto

from .constants import (
    DEFAULT_MAX_PAYLOAD,
    FRAME_ESCAPE,
    FRAME_HEAD,
    FRAME_TAIL,
)
from .crc import crc16_modbus
from .errors import RdlcDecodeError, RdlcEncodeError
from .frame import RdlcFrame


class _State(Enum):
    """流式逐字节解码器的内部有限状态机（FSM）状态枚举。"""

    WAIT_HEAD = auto()  # 等待帧头 0xC0
    SRC = auto()        # 读取源地址（1 字节）
    DST = auto()        # 读取目标地址（1 字节）
    LEN_LOW = auto()    # 读取载荷长度低 8 位
    LEN_HIGH = auto()   # 读取载荷长度高 8 位
    PAYLOAD = auto()    # 连续接收载荷字节
    CRC_LOW = auto()    # 读取 CRC16 低 8 位
    CRC_HIGH = auto()   # 读取 CRC16 高 8 位并校验
    TAIL = auto()       # 等待帧尾 0x0C


class RdlcCodec:
    """RDLC 协议帧编解码器：支持单帧打包编码与串口分片字节流的增量状态机解码。"""

    def __init__(self, max_payload_size: int = DEFAULT_MAX_PAYLOAD,
                 escape_enabled: bool = False) -> None:
        """初始化编解码器参数并重置状态机。

        参数:
            max_payload_size (int): 允许的最大载荷长度（0 ~ 65529），默认 128。
            escape_enabled (bool): 是否启用转义字符模式（0xFF 转义头/尾/自身），默认 False。
        """
        if not 0 <= max_payload_size <= 0xFFFF - 6:
            raise ValueError("max_payload_size out of range")
        # max_payload_size: 单帧最大载荷字节数上限
        self.max_payload_size = max_payload_size
        # escape_enabled: 是否启用字节转义模式
        self.escape_enabled = escape_enabled
        self.reset()

    def reset(self) -> None:
        """重置解析状态机，丢弃当前尚未接收完整的半截帧缓存。"""
        # _state: 当前状态机所处阶段
        self._state = _State.WAIT_HEAD
        # _escaped: 转义模式下标记前一字节是否为 FRAME_ESCAPE(0xFF)
        self._escaped = False
        # _body: 缓存当前正在解析的 [SRC, DST, LEN_L, LEN_H, ...PAYLOAD]
        self._body = bytearray()
        # _payload_size: 当前帧头声明的预期载荷字节数
        self._payload_size = 0
        # _crc_low: 暂存刚收到的 CRC 低字节，待收齐高字节后合并校验
        self._crc_low = 0

    def encode(self, src: int, dst: int, payload: bytes) -> bytes:
        """将源地址、目标地址与二进制载荷打包为完整的 RDLC 线缆帧字节串。

        参数:
            src (int): 源地址（0~255）。
            dst (int): 目标地址（0~255）。
            payload (bytes): 应用层载荷字节串。

        返回值:
            bytes: 包含帧头、帧头字段、载荷、CRC16 与帧尾的完整二进制帧。

        异常:
            RdlcEncodeError: 地址越界或载荷长度超出 `max_payload_size` 时抛出。
        """
        payload = bytes(payload)
        if not 0 <= src <= 0xFF or not 0 <= dst <= 0xFF:
            raise RdlcEncodeError("Addresses must be in 0..255")
        if len(payload) > self.max_payload_size:
            raise RdlcEncodeError(
                f"Payload is {len(payload)} bytes; max is {self.max_payload_size}")
        # ── 组装帧主体: src(1B) + dst(1B) + len_le(2B) + payload + crc_le(2B) ──
        body = bytes((src, dst, len(payload) & 0xFF, len(payload) >> 8)) + payload
        crc = crc16_modbus(payload)
        body += bytes((crc & 0xFF, crc >> 8))
        # ── 按是否开启转义模式拼接帧头和帧尾 ──
        if not self.escape_enabled:
            return bytes((FRAME_HEAD,)) + body + bytes((FRAME_TAIL,))
        return bytes((FRAME_ESCAPE, FRAME_HEAD)) + self._escape(body) + bytes(
            (FRAME_ESCAPE, FRAME_TAIL))

    @staticmethod
    def _escape(data: bytes) -> bytes:
        """转义辅助函数：在帧主体内遇到的 0xFF/0xC0/0x0C 前自动插入 0xFF 转义字节。"""
        encoded = bytearray()
        for byte in data:
            if byte in (FRAME_ESCAPE, FRAME_HEAD, FRAME_TAIL):
                encoded.append(FRAME_ESCAPE)
            encoded.append(byte)
        return bytes(encoded)

    def feed(self, data: bytes, *, strict: bool = False) -> list[RdlcFrame]:
        """向解码器喂入一段新收到的串口字节流，返回其中解析出的全部完整帧。

        参数:
            data (bytes): 串口接收到的任意长度字节块。
            strict (bool): 严格模式标志。False 时遇到坏帧仅重置状态机并继续扫描后续字节；
                           True 时立即抛出 `RdlcDecodeError`。

        返回值:
            list[RdlcFrame]: 本次喂入数据中新完成解码的帧列表（可能为空或包含多帧）。
        """
        frames: list[RdlcFrame] = []
        for byte in bytes(data):
            try:
                frame = self._feed_byte(byte)
            except RdlcDecodeError:
                self.reset()
                if strict:
                    raise
                continue
            if frame is not None:
                frames.append(frame)
        return frames

    def _feed_byte(self, byte: int) -> RdlcFrame | None:
        """单字节状态机步进函数：处理转义逻辑并驱动状态流转。"""
        # ── 分支 1：开启转义模式时的字节处理 ──
        if self.escape_enabled:
            if self._escaped:
                self._escaped = False
                if byte not in (FRAME_ESCAPE, FRAME_HEAD, FRAME_TAIL):
                    raise RdlcDecodeError("Invalid RDLC escape sequence")
                if self._state is _State.WAIT_HEAD:
                    if byte != FRAME_HEAD:
                        raise RdlcDecodeError("Invalid escaped frame head")
                    self._start_frame()
                    return None
                if self._state is _State.TAIL and byte == FRAME_TAIL:
                    return self._finish_frame()
                return self._consume_data(byte)
            if byte == FRAME_ESCAPE:
                self._escaped = True
                return None
            if self._state is _State.WAIT_HEAD:
                return None
            if byte == FRAME_HEAD:
                self._start_frame()
                return None
            if byte == FRAME_TAIL:
                raise RdlcDecodeError("Unexpected frame tail")
            return self._consume_data(byte)

        # ── 分支 2：标准非转义模式 ──
        if self._state is _State.WAIT_HEAD:
            if byte == FRAME_HEAD:
                self._start_frame()
            return None
        if self._state is _State.TAIL:
            if byte != FRAME_TAIL:
                raise RdlcDecodeError("Missing RDLC frame tail")
            return self._finish_frame()
        return self._consume_data(byte)

    def _start_frame(self) -> None:
        """在检测到帧头后初始化一帧的接收上下文，状态切换至等待源地址。"""
        self._state = _State.SRC
        self._body.clear()
        self._payload_size = 0
        self._crc_low = 0

    def _consume_data(self, byte: int) -> RdlcFrame | None:
        """消费帧头与帧尾之间的数据字节（SRC/DST/LEN/PAYLOAD/CRC），并按字节计数推进状态。"""
        if self._state is _State.SRC:
            self._body.append(byte)
            self._state = _State.DST
        elif self._state is _State.DST:
            self._body.append(byte)
            self._state = _State.LEN_LOW
        elif self._state is _State.LEN_LOW:
            self._body.append(byte)
            self._payload_size = byte
            self._state = _State.LEN_HIGH
        elif self._state is _State.LEN_HIGH:
            self._body.append(byte)
            self._payload_size |= byte << 8
            if self._payload_size > self.max_payload_size:
                raise RdlcDecodeError("RDLC payload exceeded max allowed size")
            # 若声明载荷长度为 0，跳过 PAYLOAD 阶段直接等待 CRC
            self._state = _State.PAYLOAD if self._payload_size else _State.CRC_LOW
        elif self._state is _State.PAYLOAD:
            self._body.append(byte)
            if len(self._body) == 4 + self._payload_size:
                self._state = _State.CRC_LOW
        elif self._state is _State.CRC_LOW:
            self._crc_low = byte
            self._state = _State.CRC_HIGH
        elif self._state is _State.CRC_HIGH:
            # 合并小端序 CRC 并对实际收到的 payload 进行一致性校验
            received = self._crc_low | (byte << 8)
            if received != crc16_modbus(bytes(self._body[4:])):
                raise RdlcDecodeError("RDLC CRC verification failed")
            self._state = _State.TAIL
        else:
            raise RdlcDecodeError("Invalid RDLC parser state")
        return None

    def _finish_frame(self) -> RdlcFrame:
        """收到合法帧尾后组装 RdlcFrame 对象并重置状态机以准备下一帧。"""
        if len(self._body) != 4 + self._payload_size:
            raise RdlcDecodeError("Incomplete RDLC frame")
        frame = RdlcFrame(self._body[0], self._body[1], self._body[4:])
        self.reset()
        return frame
