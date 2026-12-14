"""CRC-16/Modbus 校验算法实现（与下位机 MCU RDLC 固件完全一致）。

使用示例:
    >>> from upper_machine.comm.crc import crc16_modbus
    >>> hex(crc16_modbus(b"\\x01\\x02\\x03"))
    '0x6161'
"""


def crc16_modbus(data: bytes) -> int:
    """计算给定字节串的 CRC-16/Modbus 校验码（初始值 0xFFFF，反转多项式 0xA001）。

    参数:
        data (bytes): 需要计算校验和的原始载荷字节序列。

    返回值:
        int: 16 位无符号 CRC 校验值（范围 0x0000 ~ 0xFFFF）。
    """
    # crc: 校验累加寄存器，Modbus 标准初值为 0xFFFF
    crc = 0xFFFF
    # 逐字节、按低位优先（LSB-first）移位异或多项式 0xA001
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc = crc >> 1
    # 截断保留低 16 位并返回
    return crc & 0xFFFF
