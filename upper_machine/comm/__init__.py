"""独立自包含的 RDLC（Reliable Data Link Control）串口通信子包。

功能说明:
    本子包封装了与下位机 MCU 约定的 RDLC 二进制串口通信链路，包含协议常量、
    CRC-16/Modbus 校验、流式状态机帧编解码、pyserial 异步字节收发与统一链路接口。

导出符号说明:
    - 协议常量: `DEFAULT_BAUDRATE`, `DEFAULT_MAX_PAYLOAD`, `FRAME_HEAD`, `FRAME_TAIL`
    - 校验函数: `crc16_modbus`
    - 异常类型: `RdlcError`, `RdlcEncodeError`, `RdlcDecodeError`, `SerialTransportError`
    - 数据与链路: `RdlcFrame`, `SerialConfig`, `RdlcCodec`, `SerialTransport`, `RdlcSerialLink`

使用示例:
    >>> from upper_machine.comm import SerialConfig, RdlcSerialLink
    >>> cfg = SerialConfig(port="/dev/ttyUSB0", baudrate=115200)
    >>> link = RdlcSerialLink(cfg)
    >>> # link.open()
    >>> # link.send(b"\\x04\\x01")  # 发送二进制载荷
    >>> # link.close()
"""

# ── 从各子模块汇总导出公共接口 ────────────────────────────────────────────────
from .codec import RdlcCodec
from .config import SerialConfig
from .constants import DEFAULT_BAUDRATE, DEFAULT_MAX_PAYLOAD, FRAME_HEAD, FRAME_TAIL
from .crc import crc16_modbus
from .errors import RdlcDecodeError, RdlcEncodeError, RdlcError, SerialTransportError
from .frame import RdlcFrame
from .rdlc_link import RdlcSerialLink
from .transport import SerialTransport

# __all__: 定义 `from upper_machine.comm import *` 时对外暴露的符号列表
__all__ = [
    "DEFAULT_BAUDRATE",
    "DEFAULT_MAX_PAYLOAD",
    "FRAME_HEAD",
    "FRAME_TAIL",
    "crc16_modbus",
    "RdlcCodec",
    "RdlcDecodeError",
    "RdlcEncodeError",
    "RdlcError",
    "SerialTransportError",
    "RdlcFrame",
    "SerialConfig",
    "SerialTransport",
    "RdlcSerialLink",
]
