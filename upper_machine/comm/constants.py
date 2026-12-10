"""RDLC 串口协议底层帧常量定义。

使用示例:
    >>> from upper_machine.comm.constants import FRAME_HEAD, FRAME_TAIL, DEFAULT_BAUDRATE
    >>> hex(FRAME_HEAD), hex(FRAME_TAIL), DEFAULT_BAUDRATE
    ('0xc0', '0xc', 115200)
"""

# FRAME_ESCAPE: 转义模式下用于保护帧内特殊字节的转义前缀（0xFF）
FRAME_ESCAPE = 0xFF
# FRAME_HEAD: RDLC 数据帧起始定界符（0xC0）
FRAME_HEAD = 0xC0
# FRAME_TAIL: RDLC 数据帧结束定界符（0x0C）
FRAME_TAIL = 0x0C
# DEFAULT_BAUDRATE: 默认串口通信波特率（115200 bps）
DEFAULT_BAUDRATE = 115200
# DEFAULT_MAX_PAYLOAD: 单帧载荷最大允许字节数（128 字节，防止异常长度导致内存溢出）
DEFAULT_MAX_PAYLOAD = 128
