// 上下位机串口通信协议与启动说明 (RDLC)
// 编译：typst compile docs/serial_protocol_upper_lower.typ docs/serial_protocol_upper_lower.pdf
#set page(
  paper: "a4",
  margin: (top: 2.0cm, bottom: 1.9cm, x: 1.9cm),
  numbering: "- 1 -",
  header: context {
    let p = counter(page).get().first()
    if p > 1 {
      set text(font: "Noto Sans CJK SC", size: 8.5pt, fill: luma(110), cjk-latin-spacing: none)
      [上下位机串口通信协议与启动说明 (RDLC) #h(1fr) GongChuang Upper Machine]
      v(-0.4em)
      line(length: 100%, stroke: 0.5pt + luma(180))
    }
  },
)
#set text(
  font: "Noto Sans CJK SC",
  size: 10.2pt,
  lang: "zh",
  cjk-latin-spacing: none,
)
#set par(justify: false, leading: 0.85em, spacing: 0.68em)
#set heading(numbering: "1.1")
#show heading: it => {
  set text(font: "Noto Sans CJK SC", weight: "bold", cjk-latin-spacing: none)
  let size = if it.level == 1 { 14.5pt } else if it.level == 2 { 11.8pt } else { 10.6pt }
  let above = if it.level == 1 { 1.2em } else if it.level == 2 { 0.9em } else { 0.7em }
  let below = if it.level == 1 { 0.55em } else if it.level == 2 { 0.45em } else { 0.35em }
  block(sticky: true, above: above, below: below)[#text(size: size)[#it]]
}
#show raw.where(block: false): set text(
  font: "Noto Sans CJK SC",
  size: 1.25em,
  fill: rgb("#1a4971"),
  cjk-latin-spacing: none,
)
#show raw.where(block: true): set text(
  font: ("DejaVu Sans Mono", "Noto Sans Mono CJK SC"),
  size: 8.3pt,
)
#show raw.where(block: true): it => block(
  fill: luma(246),
  stroke: 0.5pt + luma(205),
  inset: 8pt,
  radius: 3pt,
  width: 100%,
  it,
)
#show table: set text(size: 9.0pt)
#show table: set par(leading: 0.58em, spacing: 0.38em)

#let note(title, body) = block(
  fill: rgb("#eef4fb"),
  stroke: 1pt + rgb("#8fb6e8"),
  radius: 4pt,
  inset: 9pt,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: rgb("#1a5fb4"))[#title]
  #v(0.25em)
  #body
]

// ── 标题区 ──────────────────────────────────────────────────────────────
#align(center)[
  #text(19pt, weight: "bold")[上下位机串口通信协议与启动说明 (RDLC)]
  #v(0.45em)
  #text(11pt, fill: luma(80))[工创赛智能物流小车上位机视觉与 MCU 双向串口协议规范]
]
#v(0.5em)

#note("文档概要")[
  本文档说明工创赛上位机与下位机（MCU）的串口通信协议与启动参数。通信基于 RDLC 帧协议与 CRC-16/Modbus 校验，波特率 `115200`。支持二维码任务码、物料色块（含固定时间窗位移状态 `moved`）、黑色圆环与数字（`1/2/3`）、夹爪统计同步、`0x08` 双启动区障碍物切换（`0/1/2`）与 `0x09` 地图分区上报。主程序入口为 `run_upper.py`（对应 Markdown 原文：`docs/serial_protocol_upper_lower.md`）。
]

= 系统启动参数说明

系统主入口脚本为 `run_upper.py`（底层解耦模块位于 `upper_machine/`，默认自动读取 `config.yaml`）。

== 默认参数表

#table(
  columns: (4.4cm, 2.8cm, 1.5cm, 8.3cm),
  align: (col, row) => if row == 0 { center + horizon } else if col in (1, 2) { center + horizon } else { left + horizon },
  fill: (col, row) => if row == 0 { rgb("#e9eef5") } else if calc.odd(row) { luma(250) } else { white },
  stroke: 0.5pt + luma(195),
  inset: 5.5pt,
  [*参数名*], [*默认值*], [*类型*], [*功能说明*],
  [`--serial-port`], [`/dev/ttyS1`], [str], [下位机串口设备路径，启动即自动连接],
  [`--baudrate`], [`115200`], [int], [串口通信波特率],
  [`--no-serial`], [`False`], [bool], [禁用串口连接（纯本地视觉调试时使用）],
  [`--block-camera`], [`/dev/video0`], [str/int], [物块与圆环检测摄像头，支持设备路径或索引],
  [`--qr-camera`], [`4`], [str/int], [二维码/障碍物识别摄像头],
  [`--no-qr`], [`False`], [bool], [单摄模式：关闭 QR 相机，仅运行物料/圆环相机与串口],
  [`--qr-send-duration`], [`5.0`], [float], [二维码确认后持续广播秒数，超时后自动停发任务码],
  [`--qr-send-interval`], [`0.1`], [float], [二维码广播期间发送时间间隔（秒）],
  [`--send-interval`], [`0.5`], [float], [物料/圆环/障碍物分区定时上报间隔（秒）],
  [`--mode`], [`block`], [choice], [初始检测模式（`block` 物料 / `ring` 圆环）],
  [`--qr-cam-mode`], [`qr`], [choice], [QR 摄像头初始模式：`qr`(0) / `obstacle`·`obstacle1`(1) / `obstacle2`(2)],
  [`--calib` / `--zones`], [`ipm_calibration1.json` / `track_zones1.yaml`], [str], [启动区 1 对应的 IPM 标定与多边形分区文件（`0x08=1`）],
  [`--calib-2` / `--zones-2`], [`ipm_calibration2.json` / `track_zones2.yaml`], [str], [启动区 2 对应的 IPM 标定与多边形分区文件（`0x08=2`）],
  [`--show-cameras` / `--no-show-cameras`], [`True`], [bool], [开启或关闭双摄像头 OpenCV 预览窗口（无屏主机传 `--no-show-cameras`）],
  [`--hdmi` / `--no-display`], [`False`], [bool], [开启或关闭 HDMI 全屏任务状态看板（默认关闭）],
  [`--screen-port` / `--no-screen`], [`/dev/ttyS3` / `False`], [str/bool], [淘晶驰串口屏独立串口设备与禁用开关（默认开启）],
  [`--list-ports`], [-], [action], [列出主机所有可用串口设备并退出],
)

== 常用启动命令

```bash
# 1. 默认最简启动（启用串口 /dev/ttyS1 + 串口屏 /dev/ttyS3 + 双摄预览，自动读取 config.yaml）
uv run python run_upper.py

# 2. 无显示屏主机无头后台运行（关闭全部桌面窗口，仅保留视觉识别与串口/串口屏）
uv run python run_upper.py --no-show-cameras

# 3. 启用双启动区标定与赛道分区（支持下位机 0x08=1/2 切换启动区并上报 0x09）
uv run python run_upper.py --calib ipm_calibration1.json --zones track_zones1.yaml --calib-2 ipm_calibration2.json --zones-2 track_zones2.yaml

# 4. 调整任务码广播持续时间（例如确认后广播 8 秒）
uv run python run_upper.py --qr-send-duration 8.0

# 5. 离线视觉调试（不打开串口，仅在屏幕显示识别画面）
uv run python run_upper.py --no-serial --no-screen

# 6. 独立调试数字 1、2、3 与圆环加权融合算法（单模块测试，不影响主流程）
uv run python scripts/digit_detector.py
```

= 链路层帧结构 (RDLC)

上位机与下位机之间所有串口数据均封装为 RDLC 帧，带头尾边界与校验：

```text
HEAD(0xC0) | SRC(1B) | DST(1B) | LEN_LO(1B) | LEN_HI(1B) | PAYLOAD(0~128B) | CRC_LO(1B) | CRC_HI(1B) | TAIL(0x0C)
```

- *帧起始 (HEAD)*：固定 `0xC0`；*帧结束 (TAIL)*：固定 `0x0C`。
- *源地址 (SRC) / 目的地址 (DST)*：上位机 `0x01`，下位机 `0x02`。
- *载荷长度 (LEN)*：2 字节小端序，表示 `PAYLOAD` 的字节数。
- *校验码 (CRC)*：2 字节 CRC-16/Modbus（仅校验 `PAYLOAD` 内容，小端序）。

= 应用层协议 (PAYLOAD)

`PAYLOAD` 的首字节为*消息类型 ID*：

#table(
  columns: (1.5cm, 4.1cm, 2.7cm, 8.7cm),
  align: (col, row) => if row == 0 { center + horizon } else if col in (0, 2) { center + horizon } else { left + horizon },
  fill: (col, row) => if row == 0 { rgb("#e9eef5") } else if calc.odd(row) { luma(250) } else { white },
  stroke: 0.5pt + luma(195),
  inset: 5.5pt,
  [*ID*], [*名称*], [*方向*], [*说明*],
  [`0x01`], [`MSG_VISION`], [上位机 → 下位机], [视觉物料色块坐标与位移标志批量上报（`0~3` 目标）],
  [`0x02`], [`MSG_RING`], [上位机 → 下位机], [地面黑色圆环与数字（`1/2/3`）坐标批量上报（`0~3` 目标）],
  [`0x03`], [`MSG_TASK`], [上位机 → 下位机], [二维码任务码字符串],
  [`0x04`], [`MSG_MODE_CMD`], [下位机 → 上位机], [检测模式切换指令（`0`=物料 / `1`=圆环）],
  [`0x05`], [`MSG_GRIPPER_COUNT`], [下位机 → 上位机], [抓取与放置统计更新（加减计数或绝对值同步）],
  [`0x06`], [`MSG_QR_RESET`], [下位机 → 上位机], [刷新二维码识别状态，重新开始扫码],
  [`0x07`], [`MSG_TASK_RX`], [下位机 → 上位机], [下位机上报任务码（单次重启最多接受 5 次，并同步更新 UI）],
  [`0x08`], [`MSG_QR_CAM_MODE_CMD`], [下位机 → 上位机], [QR 摄像头工作模式切换（`0`=QR / `1`=启动区1障碍物 / `2`=启动区2障碍物）],
  [`0x09`], [`MSG_OBSTACLE_ZONE`], [上位机 → 下位机], [黑色障碍物 5×5 地图行列坐标（`[0x09, row, col]`，先行后列 `0~4`，由 `R1~R13` 映射）],
)

== `MSG_VISION` (`0x01`) — 物料色块检测

用于批量上报视野内的圆形色块像素坐标及固定时间窗内的位置变化标志（默认阈值 `6.0 px` / 时间窗 `0.5 s`）。

```text
[msg_id(1B)] [count(1B)] + [color_id(1B) cx(4B) cy(4B) radius(4B) moved(1B)] * count
```

- `count`：有效色块数量（`0 ~ 3`，无物料时发 `0x01 0x00` 作心跳与清零帧；3 个物块时载荷总长 `2 + 3 × 14 = 44` 字节）。
- 单个物料（固定 14 字节）：`color_id`（`uint8`，1=红、2=黄、3=蓝、4=绿、5=黑、6=浅蓝）、`cx` / `cy` / `radius`（`float32` 小端序）、`moved`（`uint8`，`0`=未移动/首次出现，`1`=固定时间窗内位置变化）。

== `MSG_RING` (`0x02`) — 圆环与数字识别

用于批量上报地面黑色圆环与中心数字识别结果，单帧支持 `0 ~ 3` 个目标（无有效目标时发 `0x02 0x00` 作为心跳与清零帧）。

```text
[msg_id(1B)] [count(1B)] + [target_id(1B) cx(4B) cy(4B) radius(4B)] * count
```

- 单个目标（固定 13 字节）：`target_id`（`uint8`，仅上报识别出有效数字的 `1`、`2`、`3`，已取消 ID `5`）、`cx` / `cy` / `radius`（`float32` 小端序）。

== `MSG_TASK` (`0x03`) — 二维码任务码

```text
[msg_id(1B)] [task_code_bytes(NB)]
```

- `task_code_bytes`：UTF-8 编码字符串（如 `156+123+516+231`）。二维码连续匹配 3 帧确认后，按 `--qr-send-interval`（默认 `0.1 s`）持续广播 `--qr-send-duration`（默认 `5.0 s`）后自动停止。

== `MSG_MODE_CMD` (`0x04`) — 块摄像头模式切换

```text
[msg_id(1B)] [mode(1B)]
```

- `mode`：`0x00` = 切换为物料识别模式（上报 `0x01`）；`0x01` = 切换为黑色圆环识别模式（上报 `0x02`）。

== `MSG_GRIPPER_COUNT` (`0x05`) — 抓取与放置统计指令

```text
[msg_id(1B)] [action(1B)] [optional data...]
```

- `action`：`0x01` 抓取+1；`0x02` 抓取-1；`0x03` 放置+1；`0x04` 放置-1；`0x05` 全部清零；`0x10` 绝对值同步 `[0x05, 0x10, pick(1B), place(1B)]`。

== `MSG_QR_RESET` (`0x06`) — 刷新二维码识别状态

```text
[msg_id(1B)] [sub_cmd(1B, optional)]
```

- 缺省或 `0x01` 均表示重置任务码状态：清空本地及由 `0x07` 写入的任务码与屏幕显示、解除下位机 `0x07` 活跃优先锁并重启扫码（`0x07` 单次开机 5 次总配额不重置）。键盘按 `r` 键触发相同复位流程。

== `MSG_TASK_RX` (`0x07`) — 下位机上报任务码

```text
[msg_id(1B)] [task_code_bytes(NB)]
```

- 格式同 `0x03`（亦兼容 12 位连续数字与 C 风格 `\0` 结尾）。
- 优先级高于本地 QR 扫码，收到有效帧立即覆盖当前任务码、刷新串口屏/HDMI UI 并锁定本地扫码；每次进程启动最多接受 5 次有效帧（非法帧不计次数）。

== `MSG_QR_CAM_MODE_CMD` (`0x08`) — QR 摄像头模式切换指令

下位机发送给上位机，控制 `qr-camera` 的工作模式与启动区配置：

```text
[msg_id(1B)] [mode(1B)]
```

- `0x00`：切换为 QR 二维码识别模式；
- `0x01`：从*启动区 1* 开始黑色圆柱障碍物识别与分区上报（加载 `start_zones.zone1` / `--calib` + `--zones`，即 `ipm_calibration1.json` + `track_zones1.yaml`）；
- `0x02`：从*启动区 2* 开始黑色圆柱障碍物识别与分区上报（加载 `start_zones.zone2` / `--calib-2` + `--zones-2`，即 `ipm_calibration2.json` + `track_zones2.yaml`）。

== `MSG_OBSTACLE_ZONE` (`0x09`) — 黑色障碍物 5×5 地图行列坐标上报

上位机发送给下位机，输出当前启动区视角下黑色障碍物对应的 5×5 地图*先行后列*坐标（由多边形分区 `R1 ~ R13` 查表映射为下位机旋转 180° 后的矩阵 `[row][col]`）：

```text
[msg_id(1B)] [row(1B)] [col(1B)]
```

- `row` / `col`（`uint8`）：5×5 矩阵行号与列号，有效范围 `0 ~ 4`；
- 当 `0x08` 处于 `1` 或 `2` 且对应启动区已配置多边形分区 YAML 时，上位机主循环按 `--send-interval` 周期调用 `SerialSender.send_obstacle_zone(zone_id)` 自动查表并以 `[0x09, row, col]` 实时上报。

#table(
  columns: (1.8cm, 2.5cm, 2.7cm, 5.2cm),
  align: (col, row) => if row == 0 or col < 3 { center + horizon } else { left + horizon },
  fill: (col, row) => if row == 0 { rgb("#e9eef5") } else if calc.odd(row) { luma(250) } else { white },
  stroke: 0.5pt + luma(195),
  inset: 4.5pt,
  [*R 分区*], [*矩阵 `[row][col]`*], [*`0x09` 载荷*], [*参考位置*],
  [R1], [`[3][0]`], [`09 03 00`], [二维码与启动区 1 之间],
  [R2], [`[4][1]`], [`09 04 01`], [启动区 1 与原料区之间],
  [R3], [`[4][3]`], [`09 04 03`], [原料区与右下角之间],
  [R4], [`[3][4]`], [`09 03 04`], [暂存区与右下角之间],
  [R5], [`[1][4]`], [`09 01 04`], [右上角与暂存区之间],
  [R6], [`[0][3]`], [`09 00 03`], [粗加工与右上角之间],
  [R7], [`[0][1]`], [`09 00 01`], [启动区 2 与粗加工之间],
  [R8], [`[1][0]`], [`09 01 00`], [启动区 2 与二维码之间],
  [R9], [`[2][1]`], [`09 02 01`], [二维码与中心之间],
  [R10], [`[3][2]`], [`09 03 02`], [中心与原料区之间],
  [R11], [`[2][3]`], [`09 02 03`], [中心与暂存区之间],
  [R12], [`[1][2]`], [`09 01 02`], [粗加工与中心之间],
  [R13], [`[2][2]`], [`09 02 02`], [正中心],
)

```text
列号    0       1        2        3       4
行0  启动区2   R7      粗加工     R6     右上
行1    R8    固定障碍    R12    固定障碍   R5
行2  二维码     R9     中心(R13)  R11    暂存区
行3    R1    固定障碍    R10    固定障碍   R4
行4  启动区1   R2      原料区     R3     右下
```

= 下位机 C 语言解析与发送示例

== 接收解析示例 (`parse_payload`)

```c
void parse_payload(uint8_t* payload, uint16_t len) {
    if (len < 1) return;
    uint8_t msg_id = payload[0];

    switch (msg_id) {
        case 0x01: { // MSG_VISION (物料，每目标 14 字节)
            if (len < 2) return;
            uint8_t count = payload[1];
            if (count > 3) count = 3;
            for (uint8_t i = 0; i < count; i++) {
                uint16_t offset = 2 + i * 14;
                if (offset + 14 > len) break;
                uint8_t id = payload[offset];
                float cx = *(float*)&payload[offset + 1];
                float cy = *(float*)&payload[offset + 5];
                float r  = *(float*)&payload[offset + 9];
                uint8_t moved = payload[offset + 13];
                process_material_block(id, cx, cy, r, moved);
            }
            break;
        }
        case 0x02: { // MSG_RING (圆环/数字，每目标 13 字节)
            if (len < 2) return;
            uint8_t count = payload[1];
            if (count > 3) count = 3;
            for (uint8_t i = 0; i < count; i++) {
                uint16_t offset = 2 + i * 13;
                if (offset + 13 > len) break;
                uint8_t id = payload[offset];
                float cx = *(float*)&payload[offset + 1];
                float cy = *(float*)&payload[offset + 5];
                float r  = *(float*)&payload[offset + 9];
                process_ring_target(id, cx, cy, r);
            }
            break;
        }
        case 0x03: { // MSG_TASK (任务码)
            char task_code[32] = {0};
            uint16_t copy_len = (len - 1 < 31) ? len - 1 : 31;
            memcpy(task_code, &payload[1], copy_len);
            process_task_code(task_code);
            break;
        }
        case 0x09: { // MSG_OBSTACLE_ZONE (5x5 地图行列坐标，先行后列 0~4)
            if (len < 3) return;
            uint8_t row = payload[1];
            uint8_t col = payload[2];
            process_obstacle_grid(row, col);
            break;
        }
        default:
            break;
    }
}
```

== 下行控制与上报发送示例

```c
// 下位机切换 QR 摄像头模式（0=QR, 1=启动区1障碍物, 2=启动区2障碍物）
void set_qr_cam_mode(uint8_t mode) {
    uint8_t payload[2] = {0x08, mode};
    rdlc_send(payload, 2);
}

// 下位机上报抓取/放置计数示例
void report_gripper_event(uint8_t action) {
    uint8_t payload[2] = {0x05, action};
    rdlc_send(payload, 2);
}

void report_gripper_sync(uint8_t pick_count, uint8_t place_count) {
    uint8_t payload[4] = {0x05, 0x10, pick_count, place_count};
    rdlc_send(payload, 4);
}

// 下位机上报二维码任务码示例 (例如 "156+123+516+231")
void send_task_code_to_upper(const char* task_code) {
    uint8_t payload[32] = {0};
    size_t len = strlen(task_code);
    if (len > 30) len = 30;
    payload[0] = 0x07; // MSG_TASK_RX
    memcpy(&payload[1], task_code, len);
    rdlc_send(payload, (uint16_t)(1 + len));
}
```
