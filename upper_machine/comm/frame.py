"""RDLC 协议帧数据结构定义。

使用示例:
    >>> from upper_machine.comm.frame import RdlcFrame
    >>> frame = RdlcFrame(src=0x01, dst=0x02, payload=b"\\x04\\x01")
    >>> frame.src, frame.dst, frame.payload
    (1, 2, b'\\x04\\x01')
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RdlcFrame:
    """不可变 RDLC 通信帧对象，包含源地址、目标地址与二进制载荷。

    属性说明:
        src (int): 发送方节点地址（0 ~ 255）。
        dst (int): 接收方节点地址（0 ~ 255）。
        payload (bytes): 帧内应用层载荷数据（如协议指令字 + 参数字节）。
    """

    src: int
    dst: int
    payload: bytes

    def __post_init__(self) -> None:
        """实例化后校验地址合法性，并将 payload 强制转为不可变 bytes。"""
        if not 0 <= self.src <= 0xFF or not 0 <= self.dst <= 0xFF:
            raise ValueError("RDLC addresses must be in 0..255")
        # 由于 frozen=True 禁止直接赋值，通过 object.__setattr__ 规范化 payload 类型
        object.__setattr__(self, "payload", bytes(self.payload))
