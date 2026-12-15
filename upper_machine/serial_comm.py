"""基于 RDLC 协议的上位机应用层串口收发模块。

功能说明:
    定义上下位机应用层消息 ID（0x01 ~ 0x09）与指令常量，提供：
    - `SerialRxEvents`: 单次非阻塞轮询到的下位机事件聚合容器；
    - `TaskRxLimiter`: 对下位机上报任务码（0x07）进行“单次开机最多接收 5 次”的配额与锁状态控制；
    - `SerialSender`: 负责打包发送物块、圆环、任务码、障碍物分区并解析下位机下行指令。

使用示例:
    >>> from upper_machine.serial_comm import SerialSender, TaskRxLimiter
    >>> sender = SerialSender("/dev/ttyUSB0", baudrate=115200)
    >>> # if sender.open():
    >>> #     sender.send_obstacle_zone(4)
    >>> #     events = sender.poll_events()
    >>> #     sender.close()
    >>> limiter = TaskRxLimiter(max_accepts=5)
    >>> ok, tc, reason = limiter.try_accept("156+123+516+231")
    >>> ok, reason, limiter.remaining
    (True, 'accepted', 4)
"""

import os
import struct
import sys
from queue import Empty

from dataclasses import dataclass, field
from .config import BlockInfo, RingInfo, TaskCode
from .qr_code import parse_task_code

# ── 导入底层 RDLC 链路（不可用时安全降级为无串口模式） ────────────────────────
try:
    from .comm import SerialConfig, RdlcSerialLink
    HAS_SERIAL = True
except ImportError as exc:
    HAS_SERIAL = False
    print(f"Warning: Serial communication module unavailable: {exc}", file=sys.stderr)


# ── 应用层串口通信协议常量定义 ────────────────────────────────────────────────

MSG_VISION = 0x01           # 物块检测结果（批量，上位机 -> 下位机）
MSG_RING = 0x02             # 色环检测结果（批量，上位机 -> 下位机）
MSG_TASK_CODE = 0x03        # 任务码（上位机 -> 下位机）
MSG_MODE_CMD = 0x04         # 检测模式指令（下位机 -> 上位机: 0=物块, 1=圆环）
MSG_GRIPPER_COUNT = 0x05    # 抓取与放置统计指令（下位机 -> 上位机）
MSG_QR_RESET = 0x06         # 刷新/重新识别二维码指令（下位机 -> 上位机）
MSG_TASK_RX = 0x07          # 下位机上报二维码识别信息（下位机 -> 上位机）
MSG_QR_CAM_MODE_CMD = 0x08  # QR 摄像头工作模式指令（下位机 -> 上位机: 0=QR识别, 1=障碍物启动区1, 2=障碍物启动区2）
MSG_OBSTACLE_ZONE = 0x09    # 黑色障碍物 5x5 地图行列坐标上报（上位机 -> 下位机: [0x09, row, col]）

MAX_TASK_RX_PER_BOOT = 5    # 单次重启最多接受下位机 0x07 任务码次数

MODE_BLOCK = 0              # 块摄像头工作模式：识别彩色物块
MODE_RING = 1               # 块摄像头工作模式：识别黑色圆环与数字

QR_CAM_MODE_QR = 0          # QR 摄像头工作模式：二维码任务码识别
QR_CAM_MODE_OBSTACLE = 1    # QR 摄像头工作模式：黑色圆柱障碍物识别（启动区 1，兼容旧常量名）
QR_CAM_MODE_OBSTACLE_1 = 1  # QR 摄像头工作模式：黑色圆柱障碍物识别（启动区 1 别名）
QR_CAM_MODE_OBSTACLE_2 = 2  # QR 摄像头工作模式：黑色圆柱障碍物识别（启动区 2）

OBSTACLE_ZONE_MIN = 1       # 有效 R1~R13 分区编号下限
OBSTACLE_ZONE_MAX = 13      # 有效 R1~R13 分区编号上限
OBSTACLE_GRID_MIN = 0       # 5x5 地图矩阵行/列坐标下限
OBSTACLE_GRID_MAX = 4       # 5x5 地图矩阵行/列坐标上限

# R1~R13 分区编号 -> 5x5 地图矩阵 (row, col) 查找表（与下位机旋转 180° 后的矩阵一致）：
# 列号    0       1        2        3       4
# 行0  启动区2   R7      粗加工     R6     右上
# 行1    R8    固定障碍   R12    固定障碍   R5
# 行2  二维码     R9    中心(R13)  R11    暂存区
# 行3    R1    固定障碍   R10    固定障碍   R4
# 行4  启动区1   R2      原料区     R3     右下
OBSTACLE_ZONE_TO_GRID: dict[int, tuple[int, int]] = {
    1: (3, 0),   # R1
    2: (4, 1),   # R2
    3: (4, 3),   # R3
    4: (3, 4),   # R4
    5: (1, 4),   # R5
    6: (0, 3),   # R6
    7: (0, 1),   # R7
    8: (1, 0),   # R8
    9: (2, 1),   # R9
    10: (3, 2),  # R10
    11: (2, 3),  # R11
    12: (1, 2),  # R12
    13: (2, 2),  # R13
}


def zone_id_to_grid(zone_id: int) -> tuple[int, int] | None:
    """将 R1~R13 分区编号（1~13）映射为 5x5 矩阵先行后列坐标 `(row, col)`；无效编号返回 None。"""
    return OBSTACLE_ZONE_TO_GRID.get(int(zone_id))

# MSG_GRIPPER_COUNT 子动作码（payload[1]）
GRIPPER_PICK_INC = 0x01     # 抓取成功计数 +1
GRIPPER_PICK_DEC = 0x02     # 抓取成功计数 -1
GRIPPER_PLACE_INC = 0x03    # 放置成功计数 +1
GRIPPER_PLACE_DEC = 0x04    # 放置成功计数 -1
GRIPPER_RESET = 0x05        # 抓取与放置计数全部清零
GRIPPER_SET = 0x10          # 直接绝对值同步计数 [0x05, 0x10, pick, place]


@dataclass
class SerialRxEvents:
    """一次 `poll_events()` 从接收队列排空并聚合得到的下位机事件集合。

    属性说明:
        new_mode (int | None): 块摄像头目标模式（0=物块, 1=圆环），未收到为 None。
        new_qr_cam_mode (int | None): QR 摄像头目标模式（0=QR, 1=障碍物启动区1, 2=障碍物启动区2），未收到为 None。
        pick_delta (int): 累计的抓取计数相对增量（+1/-1 叠加）。
        place_delta (int): 累计的放置计数相对增量（+1/-1 叠加）。
        set_pick (int | None): 绝对同步设置的抓取计数值（优先于 delta）。
        set_place (int | None): 绝对同步设置的放置计数值（优先于 delta）。
        qr_reset (bool): 是否收到 `MSG_QR_RESET (0x06)` 二维码复位指令。
        task_codes (list[str]): 本轮收到的 `MSG_TASK_RX (0x07)` 原始任务码文本列表。
    """
    new_mode: int | None = None
    new_qr_cam_mode: int | None = None
    pick_delta: int = 0
    place_delta: int = 0
    set_pick: int | None = None
    set_place: int | None = None
    qr_reset: bool = False
    task_codes: list[str] = field(default_factory=list)


class TaskRxLimiter:
    """下位机任务码（0x07）接收配额与优先级锁控制器（每进程最多接受 `max_accepts` 次有效任务码）。"""

    def __init__(self, max_accepts: int = MAX_TASK_RX_PER_BOOT):
        """初始化任务码限流器。

        参数:
            max_accepts (int): 单次启动允许接受的合法下位机任务码上限，默认 5。
        """
        # max_accepts: 单次启动最大允许接收次数
        self.max_accepts = max_accepts
        # accepted_count: 当前已经接收并消费配额的合法任务码次数
        self.accepted_count = 0
        # active: 当前是否处于“下位机任务码锁定优先”状态（收到 0x06 复位可解锁但配额不恢复）
        self.active = False

    @property
    def remaining(self) -> int:
        """返回本次启动剩余可用的下位机任务码接收配额次数。"""
        return max(0, self.max_accepts - self.accepted_count)

    @property
    def has_accepted(self) -> bool:
        """若本进程启动以来至少接受过 1 次有效下位机任务码则返回 True。"""
        return self.accepted_count > 0

    def reset_active(self) -> None:
        """清除下位机任务码活跃锁定标志（例如收到 MSG_QR_RESET 时调用），同时保留已消耗的配额计数。"""
        self.active = False

    def try_accept(self, raw_text: str) -> tuple[bool, TaskCode | None, str]:
        """校验并尝试接收一条下位机上报的原始任务码文本。

        参数:
            raw_text (str): 串口 0x07 帧解码出的任务码字符串。

        返回值:
            tuple[bool, TaskCode | None, str]:
                `(是否接受, TaskCode 对象或 None, 状态原因 'accepted'|'invalid'|'limit_reached')`。
                注意：格式非法的任务码不会消耗配额。
        """
        if self.accepted_count >= self.max_accepts:
            return False, None, "limit_reached"
        tc = parse_task_code(raw_text)
        if not tc.valid:
            return False, tc, "invalid"
        self.accepted_count += 1
        self.active = True
        return True, tc, "accepted"


class SerialSender:
    """基于 RDLC 链路的上位机串口发送与指令接收客户端。"""

    def __init__(self, port: str, baudrate: int = 115200):
        """构造串口发送器实例（需调用 `open()` 后才实际打开硬件串口）。

        参数:
            port (str): 串口设备路径（如 '/dev/ttyUSB0'、'/dev/ttyS1'）。
            baudrate (int): 波特率，默认 115200。
        """
        # port: 串口设备路径
        self.port = port
        # baudrate: 串口波特率
        self.baudrate = baudrate
        # link: 底层 RdlcSerialLink 实例（未打开时为 None）
        self.link = None

    def open(self) -> bool:
        """配置并打开 RDLC 串口链路（本机地址 0x01，下位机地址 0x02）。

        返回值:
            bool: 打开成功返回 True，失败或缺少驱动返回 False。
        """
        if not HAS_SERIAL:
            return False
        try:
            config = SerialConfig(
                port=self.port,
                baudrate=self.baudrate,
                local_address=0x01,
                remote_address=0x02,
            )
            self.link = RdlcSerialLink(config)
            self.link.open()
            print(f"Serial opened: {self.port} @ {self.baudrate} (RDLC)")
            return True
        except Exception as e:
            print(f"Serial open failed: {e}", file=sys.stderr)
            return False

    def close(self):
        """安全关闭 RDLC 串口链路并释放硬件资源。"""
        if self.link:
            self.link.close()

    def send_task_code(self, tc: TaskCode):
        """发送二维码任务码帧 `MSG_TASK_CODE (0x03)` 到下位机。

        载荷格式: `[0x03] + UTF-8 任务码字符串`（如 `b"\\x03156+123+516+231"`）。

        参数:
            tc (TaskCode): 合法的 `TaskCode` 对象。
        """
        if not self.link:
            return
        raw_bytes = tc.raw.encode("utf-8")
        payload = struct.pack("<B", MSG_TASK_CODE) + raw_bytes
        try:
            self.link.send(payload, dst=0x02, src=0x01)
            print(f"[TX] TaskCode: {tc.raw}")
        except Exception as e:
            print(f"Send task_code error: {e}", file=sys.stderr)

    def send_blocks(self, blocks: list[BlockInfo]):
        """批量发送物块检测结果帧 `MSG_VISION (0x01)`（最多 3 个物块，无目标时发 count=0 作心跳）。

        载荷格式: `[0x01, count] + count * <BfffB(color_id, cx, cy, radius, moved)>`。

        参数:
            blocks (list[BlockInfo]): 当前帧检测到的物块列表。
        """
        if not self.link:
            return
        count = min(len(blocks), 3)
        block_data = b""
        for b in blocks[:count]:
            moved_flag = 1 if getattr(b, "moved", False) else 0
            block_data += struct.pack(
                "<BfffB",
                b.color_id,
                float(b.cx),
                float(b.cy),
                float(b.radius),
                moved_flag,
            )
        payload = struct.pack("<BB", MSG_VISION, count) + block_data
        try:
            self.link.send(payload, dst=0x02, src=0x01)
            desc = [
                f"#{b.color_id}@({b.cx},{b.cy})[{'M' if getattr(b, 'moved', False) else 'S'}]"
                for b in blocks[:count]
            ]
            if desc:
                print(f"[TX] Blocks ({count}): {', '.join(desc)}")
            else:
                print(f"[TX] Blocks (0): none")
        except Exception as e:
            print(f"Send vision error: {e}", file=sys.stderr)

    def send_rings(self, rings: list[RingInfo]):
        """批量发送黑色圆环与数字识别结果帧 `MSG_RING (0x02)`（仅上传数字 1/2/3 的有效圆环，最多 3 个）。

        载荷格式: `[0x02, count] + count * <Bfff(digit_id, cx, cy, radius)>`。

        参数:
            rings (list[RingInfo]): 当前帧检测到的圆环列表。
        """
        if not self.link:
            return
        # 取消 ID 5: 仅发送具有有效数字 1, 2, 3 的圆环；无有效数字环时发送 0 个目标以保持心跳
        valid_rings = [r for r in rings if getattr(r, "digit_id", r.color_id) in (1, 2, 3)]
        count = min(len(valid_rings), 3)
        ring_data = b""
        desc_list = []
        for r in valid_rings[:count]:
            target_id = getattr(r, "digit_id", r.color_id)
            ring_data += struct.pack("<Bfff", target_id,
                                     float(r.cx), float(r.cy), float(r.radius))
            desc_list.append(f"#{target_id}@({r.cx},{r.cy})")
        payload = struct.pack("<BB", MSG_RING, count) + ring_data
        try:
            self.link.send(payload, dst=0x02, src=0x01)
            if desc_list:
                print(f"[TX] Rings ({count}): {', '.join(desc_list)}")
            else:
                print(f"[TX] Rings (0): none")
        except Exception as e:
            print(f"Send ring error: {e}", file=sys.stderr)

    def send_obstacle_grid(self, row: int, col: int, *, zone_id: int | None = None) -> None:
        """发送黑色圆柱障碍物所在 5x5 地图行列坐标 `MSG_OBSTACLE_ZONE (0x09)` 到下位机。

        载荷格式: `[0x09, row, col]`（3 字节，先行后列，均在 `[0, 4]` 范围内）。

        参数:
            row (int): 地图行号（`0 ~ 4`）。
            col (int): 地图列号（`0 ~ 4`）。
            zone_id (int | None): 可选原始 R 分区编号，仅用于日志打印。

        异常:
            ValueError: `row` 或 `col` 超出 `[0, 4]` 范围时抛出。
        """
        r, c = int(row), int(col)
        if not (OBSTACLE_GRID_MIN <= r <= OBSTACLE_GRID_MAX and OBSTACLE_GRID_MIN <= c <= OBSTACLE_GRID_MAX):
            raise ValueError(
                f"Obstacle grid (row, col) must be in [{OBSTACLE_GRID_MIN}, {OBSTACLE_GRID_MAX}], got ({row}, {col})"
            )
        if not self.link:
            return
        payload = struct.pack("<BBB", MSG_OBSTACLE_ZONE, r, c)
        try:
            self.link.send(payload, dst=0x02, src=0x01)
            prefix = f"R{zone_id} -> " if zone_id is not None else ""
            print(f"[TX] ObstacleZone: {prefix}(row={r}, col={c})")
        except Exception as e:
            print(f"Send obstacle zone error: {e}", file=sys.stderr)

    def send_obstacle_zone(self, zone_id: int) -> None:
        """将 R1~R13 分区编号查表转换为 5x5 先行后列 `(row, col)` 后发送 `MSG_OBSTACLE_ZONE (0x09)`。

        载荷格式: `[0x09, row, col]`（3 字节）。

        参数:
            zone_id (int): R 分区编号（`1 ~ 13`）。

        异常:
            ValueError: `zone_id` 不在 `1 ~ 13`（`OBSTACLE_ZONE_TO_GRID`）内时抛出。
        """
        zone = int(zone_id)
        grid = zone_id_to_grid(zone)
        if grid is None:
            raise ValueError(
                f"Obstacle zone_id must be in [{OBSTACLE_ZONE_MIN}, {OBSTACLE_ZONE_MAX}], got {zone_id}"
            )
        self.send_obstacle_grid(grid[0], grid[1], zone_id=zone)

    def poll_events(self) -> SerialRxEvents:
        """非阻塞排空当前串口接收队列并解析所有下位机下行指令。

        支持解析消息 ID:
            - 0x04 (`MSG_MODE_CMD`): 切换块摄像头检测模式（物块/圆环）
            - 0x05 (`MSG_GRIPPER_COUNT`): 更新或重置夹爪抓取/放置统计计数
            - 0x06 (`MSG_QR_RESET`): 触发二维码状态复位并重新扫描
            - 0x07 (`MSG_TASK_RX`): 接收下位机上报的任务码字符串
            - 0x08 (`MSG_QR_CAM_MODE_CMD`): 切换 QR 摄像头模式（二维码/障碍物）

        返回值:
            SerialRxEvents: 聚合后的本周期接收事件对象。
        """
        events = SerialRxEvents()
        if not self.link:
            return events

        while True:
            try:
                frame = self.link.receive(timeout=0)
                payload = frame.payload
                if len(payload) < 1:
                    continue

                msg_id = payload[0]
                # ── 0x04: 切换物块 / 圆环检测模式 ──
                if msg_id == MSG_MODE_CMD and len(payload) >= 2:
                    mode = payload[1]
                    if mode in (MODE_BLOCK, MODE_RING):
                        events.new_mode = mode

                # ── 0x05: 夹爪抓取/放置统计控制 ──
                elif msg_id == MSG_GRIPPER_COUNT and len(payload) >= 2:
                    action = payload[1]
                    if action == GRIPPER_PICK_INC:
                        events.pick_delta += 1
                    elif action == GRIPPER_PICK_DEC:
                        events.pick_delta -= 1
                    elif action == GRIPPER_PLACE_INC:
                        events.place_delta += 1
                    elif action == GRIPPER_PLACE_DEC:
                        events.place_delta -= 1
                    elif action == GRIPPER_RESET:
                        events.set_pick = 0
                        events.set_place = 0
                    elif action == GRIPPER_SET and len(payload) >= 4:
                        events.set_pick = int(payload[2])
                        events.set_place = int(payload[3])

                # ── 0x06: 二维码复位指令 ──
                elif msg_id == MSG_QR_RESET:
                    events.qr_reset = True

                # ── 0x07: 下位机上报任务码（支持 C 风格 \\x00 结尾） ──
                elif msg_id == MSG_TASK_RX and len(payload) > 1:
                    raw_text = payload[1:].split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
                    if raw_text:
                        events.task_codes.append(raw_text)

                # ── 0x08: 切换 QR 摄像头功能（0=二维码 / 1=障碍物启动区1 / 2=障碍物启动区2） ──
                elif msg_id == MSG_QR_CAM_MODE_CMD and len(payload) >= 2:
                    qr_mode = payload[1]
                    if qr_mode in (QR_CAM_MODE_QR, QR_CAM_MODE_OBSTACLE, QR_CAM_MODE_OBSTACLE_2):
                        events.new_qr_cam_mode = qr_mode

            except Empty:
                # 队列已空，结束本轮非阻塞轮询
                break
            except Exception as e:
                print(f"[RX Error] Frame decode error: {e}", file=sys.stderr)
                break

        return events

    def poll_command(self) -> int | None:
        """向后兼容的旧版接口：轮询事件并仅返回最新模式切换指令（0 或 1）。"""
        events = self.poll_events()
        return events.new_mode
