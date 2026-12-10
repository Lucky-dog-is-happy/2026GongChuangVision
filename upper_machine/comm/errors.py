"""RDLC 协议与串口传输异常类定义。

使用示例:
    >>> from upper_machine.comm.errors import RdlcEncodeError, RdlcDecodeError, SerialTransportError
    >>> try:
    ...     raise RdlcEncodeError("载荷超长")
    ... except ValueError as e:
    ...     print("捕获到编码错误:", e)
    捕获到编码错误: 载荷超长
"""


class RdlcError(Exception):
    """所有 RDLC 协议层异常的基类。"""


class RdlcEncodeError(RdlcError, ValueError):
    """RDLC 帧编码异常：节点地址越界（非 0..255）、载荷长度超过上限等。"""


class RdlcDecodeError(RdlcError, ValueError):
    """RDLC 帧解码异常：CRC 校验失败、帧头/帧尾丢失、非法转义序列或状态机损坏。"""


class SerialTransportError(RuntimeError):
    """串口硬件传输异常：串口打开失败、读取异常、写入失败或串口未打开。"""
