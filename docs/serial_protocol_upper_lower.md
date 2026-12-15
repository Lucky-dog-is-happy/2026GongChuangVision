# 上下位机串口通信协议与启动说明 (RDLC)

> **简介概括**  
> 本文档说明工创赛上位机与下位机（MCU）的串口通信协议与启动参数。通信基于 RDLC 帧协议与 CRC-16 校验，波特率 115200。支持传输二维码任务码、物料色块与黑色圆环坐标（单帧最多上报 3 个目标，含数字编号 `1`、`2`、`3`），并支持下位机指令切换物料与圆环检测模式。系统入口为 run_upper.py，默认启用 `/dev/ttyS1` 串口与双摄像头（QR `4`、物料 `/dev/video0`）；支持通过 `--no-qr` 切换单摄模式，并可配置二维码广播持续时间。

---

## 一、系统启动参数说明

系统主入口脚本为 `run_upper.py`（底层解耦模块位于 `upper_machine/`）。

### 1. 默认参数表

| 参数名 | 默认值 | 类型 | 功能说明 |
|---|---|---|---|
| `--serial-port` | `/dev/ttyS1` | str | 串口设备路径，默认启动即自动连接 |
| `--baudrate` | `115200` | int | 串口通信波特率 |
| `--no-serial` | `False` | bool | 禁用串口连接（单机无硬件调试时使用） |
| `--block-camera` | `/dev/video0` | str/int | 物块与圆环检测摄像头，支持路径或编号 |
| `--qr-camera` | `4` | str/int | 二维码识别摄像头 |
| `--no-qr` | `False` | bool | 单摄模式：关闭二维码相机，仅运行物料/圆环相机与串口 |
| `--qr-send-duration` | `5.0` | float | 二维码确认后持续广播秒数（默认 5.0 秒），超时后自动停发任务码 |
| `--qr-send-interval` | `0.1` | float | 二维码广播期间发送时间间隔（秒，默认 0.1s 发送一次） |
| `--send-interval` | `0.5` | float | 物料与圆环视觉坐标上报时间间隔（秒，默认 0.5s） |
| `--mode` | `block` | choice | 初始检测模式（`block` 物料 / `ring` 圆环） |
| `--qr-cam-mode` | `qr` | choice | QR 摄像头初始模式（`qr`=0, `obstacle`/`obstacle1`=1 启动区1, `obstacle2`=2 启动区2） |
| `--calib` / `--zones` | `ipm_calibration1.json` / `track_zones1.yaml` | str | 启动区 1 对应的 IPM 标定与多边形分区文件（`0x08=1`） |
| `--calib-2` / `--zones-2` | `ipm_calibration2.json` / `track_zones2.yaml` | str | 启动区 2 对应的 IPM 标定与多边形分区文件（`0x08=2`） |
| `--show-cameras` / `--no-show-cameras` | `True` | bool | 开启或关闭双摄像头 OpenCV 预览窗口（无显示屏部署传 `--no-show-cameras`） |
| `--hdmi` / `--no-display` | `False` | bool | 开启或关闭 HDMI 全屏任务状态看板（默认关闭） |
| `--screen-port` / `--no-screen` | `/dev/ttyS3` / `False` | str/bool | 淘晶驰串口屏独立串口设备与禁用开关（默认开启） |
| `--list-ports` | - | action | 列出主机所有可用串口设备并退出 |

### 2. 常用启动命令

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

---

## 二、链路层帧结构 (RDLC)

上位机与下位机之间所有串口数据均封装为 RDLC 帧，带头尾校验：

```text
HEAD(0xC0) | SRC(1B) | DST(1B) | LEN_LO(1B) | LEN_HI(1B) | PAYLOAD(0~128B) | CRC_LO(1B) | CRC_HI(1B) | TAIL(0x0C)
```

- **帧起始 (HEAD)**: 固定 `0xC0`
- **源地址 (SRC)**: 上位机 `0x01`，下位机 `0x02`
- **目的地址 (DST)**: 上位机 `0x01`，下位机 `0x02`
- **载荷长度 (LEN)**: 2 字节小端序，表示 PAYLOAD 的字节数
- **校验码 (CRC)**: 2 字节 CRC-16/Modbus（仅校验 PAYLOAD 内容，小端序）
- **帧结束 (TAIL)**: 固定 `0x0C`

---

## 三、应用层协议 (PAYLOAD)

PAYLOAD 的首字节为 **消息类型 ID**：

| ID | 名称 | 方向 | 说明 |
|---|---|---|---|
| `0x01` | MSG_VISION | 上位机 → 下位机 | 视觉物料色块坐标批量上报 |
| `0x02` | MSG_RING | 上位机 → 下位机 | 地面圆环 / 融合中心坐标批量上报 |
| `0x03` | MSG_TASK | 上位机 → 下位机 | 二维码任务码字符串 |
| `0x04` | MSG_MODE_CMD | 下位机 → 上位机 | 检测模式切换指令（物料 / 圆环） |
| `0x05` | MSG_GRIPPER_COUNT | 下位机 → 上位机 | 抓取与放置统计更新（加减计数或同步） |
| `0x06` | MSG_QR_RESET | 下位机 → 上位机 | 刷新二维码识别状态，重新开始扫码 |
| `0x07` | MSG_TASK_RX | 下位机 → 上位机 | 下位机上报二维码任务码信息（单次重启最多接受 5 次，并同步更新 UI） |
| `0x08` | MSG_QR_CAM_MODE_CMD | 下位机 → 上位机 | QR 摄像头工作模式切换指令（`0`=QR 识别 / `1`=启动区1障碍物识别 / `2`=启动区2障碍物识别） |
| `0x09` | MSG_OBSTACLE_ZONE | 上位机 → 下位机 | 黑色障碍物 5×5 地图矩阵行列坐标上报（`[0x09, row, col]`，先行后列 `0 ~ 4`，由 `R1~R13` 查表映射） |

---

### 1. MSG_VISION (0x01) — 物料色块检测

用于批量上报视野内的圆形色块像素坐标及固定时间窗内的位置变化标志。

```text
[msg_id(1B)] [count(1B)] + [color_id(1B) cx(4B) cy(4B) radius(4B) moved(1B)] * count
```

- `msg_id`: 固定 `0x01`
- `count`: 有效色块数量（`0 ~ 3`，无物料时发送 `count = 0` 作为心跳与清零帧；3 个物块时载荷总长为 `2 + 3 * 14 = 44` 字节）
- 单个物料信息（固定 14 字节）：
  - `color_id` (uint8): 颜色编号（1=红, 2=黄, 3=蓝, 4=绿, 5=黑, 6=浅蓝）
  - `cx` (float32): 质心 X 坐标（小端序浮点数）
  - `cy` (float32): 质心 Y 坐标（小端序浮点数）
  - `radius` (float32): 外接圆半径（小端序浮点数）
  - `moved` (uint8 / bool): 固定时间窗内中心位置是否发生变化（`0` = 未变化/首次出现，`1` = 位置发生变化）

---

### 2. MSG_RING (0x02) — 圆环与数字识别

用于批量上报地面黑色圆环或圆环-数字加权融合坐标，单帧支持 1~3 个目标。

```text
[msg_id(1B)] [count(1B)] + [target_id(1B) cx(4B) cy(4B) radius(4B)] * count
```

- `msg_id`: 固定 `0x02`
- `count`: 目标数量（`0 ~ 3`，无圆环时发送 `count = 0` 作为心跳与清零帧）
- 单个目标信息（固定 13 字节）：
  - `target_id` (uint8):
    - `1`, `2`, `3`: 识别到圆环中心对应的数字编号（1号环、2号环、3号环）；已取消无数字环 ID `5`，未识别到有效数字 `1/2/3` 的圆环不会作为目标上报
  - `cx` (float32): 圆环中心的 X 坐标（小端序）
  - `cy` (float32): 圆环中心的 Y 坐标（小端序）
  - `radius` (float32): 圆环半径（小端序）

#### 动态数量与多目标机制说明
- 若视野中未识别到带有效数字的圆环（运动盲区/空旷区域）：`count = 0`，单帧载荷仅 2 字节（`0x02 0x00`）。下位机据此立即清空目标坐标，防止小车按旧坐标盲走，同时充当 0.5s 通信心跳包。
- 若视野中有 3 个带数字圆环：`count = 3`，单帧载荷 41 字节，一次性送达。
- 若视野中仅有 2 个有效数字圆环（如仅看到 1、2 号，或 3 号环数字被遮挡）：`count = 2`，载荷 28 字节，仅上报 1、2 号有效目标。

---

### 3. MSG_TASK (0x03) — 二维码任务码

传输二维码解析后的任务编码字符串（格式如 `156+123+516+231`）。

```text
[msg_id(1B)] [task_code_bytes(NB)]
```
- `msg_id`: 固定 `0x03`
- `task_code_bytes`: UTF-8 编码字符串，长度由 RDLC 帧长自动决定。
- 任务码广播机制：二维码连续匹配 3 次确认后，上位机开始以 `--send-interval` 频率持续广播，经过 `--qr-send-duration`（默认 5.0 秒）后彻底停止，随后仅上报物料/圆环数据。

---

### 4. MSG_MODE_CMD (0x04) — 模式切换指令

下位机发送给上位机，控制上位机工作模式。

```text
[msg_id(1B)] [mode(1B)]
```
- `msg_id`: 固定 `0x04`
- `mode`: 
  - `0x00`: 切换为物料识别模式（上位机回复 `MSG_VISION`）
  - `0x01`: 切换为黑色圆环识别模式（上位机回复 `MSG_RING`）

---

### 5. MSG_GRIPPER_COUNT (0x05) — 抓取与放置统计指令

下位机发送给上位机，用于动态加减或同步全屏显示器底部的抓取与放置成功次数。

```text
[msg_id(1B)] [action(1B)] [optional data...]
```
- `msg_id`: 固定 `0x05`
- `action`:
  - `0x01`: 抓取成功次数 +1
  - `0x02`: 抓取成功次数 -1
  - `0x03`: 放置成功次数 +1
  - `0x04`: 放置成功次数 -1
  - `0x05`: 计数值清零（抓取=0，放置=0）
  - `0x10`: 直接同步精确计数值：`[0x05] [0x10] [pick(1B)] [place(1B)]`

#### 下位机发送示例
- 机械臂抓取完成，发送 2 字节：`05 01`（上位机屏幕“抓取”次数 +1）
- 机械臂放置完成，发送 2 字节：`05 03`（上位机屏幕“放置”次数 +1）
- 绝对同步数值（例如抓取 3 次、放置 2 次），发送 4 字节：`05 10 03 02`

---

### 6. MSG_QR_RESET (0x06) — 刷新二维码识别状态指令

下位机发送给上位机，用于强制重置上位机的二维码识别状态机，重新唤醒二维码相机并开始重新扫码。常用于比赛现场误读、任务变更、裁判重置发车等场景。

```text
[msg_id(1B)] [sub_cmd(1B, optional)]
```
- `msg_id`: 固定 `0x06`
- `sub_cmd`: 可选子命令（缺省或 `0x01` 均表示重新启动扫码）
  - `0x01`: 重置任务码状态（同时清空本地 QR 识别结果与下位机 `0x07` 发来的任务码数据、大屏恢复待识别状态、解除下位机任务码锁定并重启二维码相机扫码；`0x07` 进程重启 5 次总配额保持不变）

#### 下位机发送示例
- 下位机请求上位机重新识别二维码：发送 2 字节载荷 `06 01`（或单字节 `06`）。
- 上位机亦支持在 OpenCV 任意窗口按键盘 **`r`** 键手动触发相同的重置流程。

---

### 7. MSG_TASK_RX (0x07) — 下位机上报二维码识别信息

下位机将自身获得的二维码任务码发送给上位机，用于同步任务码状态并刷新大屏 UI（`TaskDisplay`）。

```text
[msg_id(1B)] [task_code_bytes(NB)]
```
- `msg_id`: 固定 `0x07`
- `task_code_bytes`: 与 `0x03` 同格式的 UTF-8 字符串，如 `"156+123+516+231"`（亦兼容 12 位连续数字 `"156123516231"`，支持 C 字符串尾部 `\0` 填充）。
- **优先级与单次重启 5 次上限规则**：
  - **优先级高于本地 QR**：只要接收到有效 `0x07` 帧，立即覆盖当前任务码、刷新 `TaskDisplay` 大屏 UI、停止 `0x03` 广播并锁定本地 QR 扫描（若下位机从未发过 `0x07`，则以本地 QR 识别为准）；
  - **单次重启最多接受 5 次**：上位机每次进程启动（重启）周期内，最多接受 5 次格式校验通过的有效 `0x07` 帧；无效帧不计入次数且直接丢弃，满 5 次后本进程周期内后续 `0x07` 帧将被全部忽略直到上位机重启；
  - **与 `0x06` 重置联动**：当收到 `MSG_QR_RESET (0x06)` 或按键盘 `r` 键触发 QR 重置时，也会一并清空之前由 `0x07` 写入的任务码数据与大屏显示，并允许本地 QR 重新扫码（但 `0x07` 单次重启 5 次的已接收总次数配额不随重置清零）。

---

### 8. MSG_QR_CAM_MODE_CMD (0x08) — QR 摄像头模式切换指令

下位机发送给上位机，控制 `qr-camera` 摄像头的工作模式。

```text
[msg_id(1B)] [mode(1B)]
```
- `msg_id`: 固定 `0x08`
- `mode`:
  - `0x00`: 切换为 QR 二维码识别模式
  - `0x01`: 从**启动区 1** 开始进行黑色圆柱障碍物识别与分区上报（加载 `start_zones.zone1` / `--calib` + `--zones`，即 `ipm_calibration1.json` + `track_zones1.yaml`）
  - `0x02`: 从**启动区 2** 开始进行黑色圆柱障碍物识别与分区上报（加载 `start_zones.zone2` / `--calib-2` + `--zones-2`，即 `ipm_calibration2.json` + `track_zones2.yaml`）

---

### 9. MSG_OBSTACLE_ZONE (0x09) — 黑色障碍物 5×5 地图行列坐标上报

上位机发送给下位机，输出黑色障碍物所在 5×5 场地矩阵的**先行后列**坐标（由多边形分区 `R1 ~ R13` 查表转换为旋转 180° 后的下位机地图 `[行][列]` 坐标）。

```text
[msg_id(1B)] [row(1B)] [col(1B)]
```
- `msg_id`: 固定 `0x09`
- `row` (uint8): 5×5 矩阵行号（`0 ~ 4`）
- `col` (uint8): 5×5 矩阵列号（`0 ~ 4`）
- **当前状态**: 已在主循环接入发送（`SerialSender.send_obstacle_zone(zone_id)` 自动查表调用 `send_obstacle_grid(row, col)`）。当 QR 摄像头处于障碍物模式（`0x08` 设为 `1` 或 `2`）且对应启动区已加载分区 YAML（`track_zones1.yaml` / `track_zones2.yaml`）时，上位机按 `--send-interval` 周期将落入 `R1 ~ R13` 分区内的障碍物以 `[0x09, row, col]` 实时上报给下位机。

#### R1 ~ R13 与 5×5 矩阵坐标映射表（先行后列）

| R 分区 | 矩阵坐标 `[row][col]` | `0x09` 载荷字节 | 参考位置 |
|:---:|:---:|:---:|:---|
| **R1** | `[3][0]` | `09 03 00` | 二维码与启动区 1 之间 |
| **R2** | `[4][1]` | `09 04 01` | 启动区 1 与原料区之间 |
| **R3** | `[4][3]` | `09 04 03` | 原料区与右下角之间 |
| **R4** | `[3][4]` | `09 03 04` | 暂存区与右下角之间 |
| **R5** | `[1][4]` | `09 01 04` | 右上角与暂存区之间 |
| **R6** | `[0][3]` | `09 00 03` | 粗加工与右上角之间 |
| **R7** | `[0][1]` | `09 00 01` | 启动区 2 与粗加工之间 |
| **R8** | `[1][0]` | `09 01 00` | 启动区 2 与二维码之间 |
| **R9** | `[2][1]` | `09 02 01` | 二维码与中心之间 |
| **R10** | `[3][2]` | `09 03 02` | 中心与原料区之间 |
| **R11** | `[2][3]` | `09 02 03` | 中心与暂存区之间 |
| **R12** | `[1][2]` | `09 01 02` | 粗加工与中心之间 |
| **R13** | `[2][2]` | `09 02 02` | 正中心 |

```text
列号    0       1        2        3       4
行0  启动区2   R7      粗加工     R6     右上
行1    R8    固定障碍    R12    固定障碍   R5
行2  二维码     R9     中心(R13)  R11    暂存区
行3    R1    固定障碍    R10    固定障碍   R4
行4  启动区1   R2      原料区     R3     右下
```

---

## 四、下位机 C 语言解析与发送示例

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

// 下位机切换 QR 摄像头模式示例（0=QR, 1=启动区1障碍物, 2=启动区2障碍物）
void set_qr_cam_mode(uint8_t mode) {
    uint8_t payload[2] = {0x08, mode};
    rdlc_send(payload, 2);
}

// 下位机上报抓取/放置计数的发送封装示例
void report_gripper_event(uint8_t action) {
    // action: 0x01(抓取+1), 0x02(抓取-1), 0x03(放置+1), 0x04(放置-1), 0x05(清零)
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
