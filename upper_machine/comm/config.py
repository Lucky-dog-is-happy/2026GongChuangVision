"""串口链路配置数据类模块。

使用示例:
    >>> from upper_machine.comm.config import SerialConfig
    >>> cfg = SerialConfig(port="/dev/ttyUSB0", baudrate=115200, local_address=0x01, remote_address=0x02)
    >>> cfg.port, cfg.baudrate
    ('/dev/ttyUSB0', 115200)
"""

from dataclasses import dataclass

from .constants import DEFAULT_BAUDRATE, DEFAULT_MAX_PAYLOAD


@dataclass(frozen=True, slots=True)
class SerialConfig:
    """不可变串口与 RDLC 协议链路配置对象。

    属性说明:
        port (str): 串口设备路径或名称（如 '/dev/ttyUSB0'、'/dev/ttyS1'、'COM3'）。
        baudrate (int): 串口波特率，默认 115200。
        timeout (float): 串口底层读超时时间（秒），默认 0.1s。
        local_address (int): 本机（上位机）RDLC 节点地址（0~255），默认 0x01。
        remote_address (int): 对端（下位机）RDLC 节点地址（0~255），默认 0x02。
        max_payload_size (int): 允许收发的最大帧载荷字节数，默认 128。
        escape_enabled (bool): 是否开启帧内特殊字节（0xC0/0x0C/0xFF）转义模式，默认关闭。
    """

    port: str
    baudrate: int = DEFAULT_BAUDRATE
    timeout: float = 0.1
    local_address: int = 0x01
    remote_address: int = 0x02
    max_payload_size: int = DEFAULT_MAX_PAYLOAD
    escape_enabled: bool = False
