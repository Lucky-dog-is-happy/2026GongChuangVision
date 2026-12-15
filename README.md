# 工创赛智能物流小车上位机视觉与通信系统 (GongChuang Upper Machine)

本项目为全国大学生工程实践与创新能力大赛（工创赛）智能物流小车上位机视觉与通信核心系统。系统基于 Python 3.10+、OpenCV 与 RDLC 串口帧协议开发，支持任务码扫描、物料色块检测、地面黑环与环内数字（1/2/3）识别定位、全屏大屏状态监控以及与下位机（STM32/MCU）的实时双向闭环通信。

---

## 目录

- [一、环境准备与系统配置](#一环境准备与系统配置)
  - [1. 串口与摄像头系统权限配置](#1-串口与摄像头系统权限配置)
  - [2. 项目依赖安装与环境同步 (uv)](#2-项目依赖安装与环境同步-uv)
- [二、系统入口与多模式启动指令](#二系统入口与多模式启动指令)
  - [1. 常用模式快速指令](#1-常用模式快速指令)
  - [2. 独立调试辅助工具](#2-独立调试辅助工具)
- [三、命令行参数完整参考表](#三命令行参数完整参考表)
- [四、上下位机通信协议 (RDLC 概要)](#四上下位机通信协议-rdlc-概要)
  - [1. 链路层帧格式](#1-链路层帧格式)
  - [2. 应用层核心消息定义](#2-应用层核心消息定义)
- [五、运行时键盘交互快捷键](#五运行时键盘交互快捷键)

---

## 一、环境准备与系统配置

### 1. 串口与摄像头系统权限配置

在 Linux 系统下，串口设备（如 `/dev/ttyUSB0`）默认需要 `dialout` 用户组权限，摄像头设备需要 `video` 组权限。首次运行前请在终端执行：

```bash
# 将当前用户加入串口组 (dialout) 与摄像头组 (video)
sudo usermod -aG dialout $USER
sudo usermod -aG video $USER

# 刷新用户组生效（或注销/重启系统）
newgrp dialout
```

> **串口检测提示**：插入 USB 转串口模块后，可通过以下命令确认设备节点是否存在：
> ```bash
> ls -l /dev/ttyUSB*
> ```

---

### 2. 项目依赖安装与环境同步 (uv)

本项目推荐使用现代极速包管理器 **`uv`** 进行环境管理（项目已配置 `pyproject.toml` 与 `uv.lock`）：

```bash
# 1. 若未安装 uv，可通过官方脚本快速安装
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. 在项目根目录下同步安装虚拟环境与所有依赖项
cd /home/lucky/Projects/GongChuang
uv sync
```

> **运行环境说明**：
> - 推荐直接使用 **`uv run`** 启动，无需手动切换环境；
> - 或激活本地虚拟环境后直接使用 `python`：
>   ```bash
>   source .venv/bin/activate
>   ```

---

## 二、系统入口与多模式启动指令

主运行入口统一为根目录下的 **`run_upper.py`**。

### 1. 常用模式快速指令

#### 场景 A：默认标准实机启动（比赛/桌面调试）
启用双摄像头（QR码扫描 `4` + `/dev/video0` 物料相机，**默认开启双摄像头预览画面**）、下位机串口通信（`/dev/ttyS1` 115200）以及**淘晶驰串口屏显示（`/dev/ttyS3` 115200）**，**HDMI 全屏任务状态 UI 看板默认关闭**：
```bash
uv run python run_upper.py
```

#### 场景 B：无显示屏无头运行 / 开启 HDMI 状态 UI 看板
若部署在无显示屏主机上，可传入 `--no-show-cameras`（或 `--no-preview`）关闭双摄像头预览窗口；若需要额外弹出全屏任务码与抓取/放置状态看板（`Task & Gripper Status Monitor`），可传入 `--hdmi`（或 `--display`）：
```bash
# 无显示屏主机无头后台运行（关闭所有桌面 GUI 窗口，仅保留识别、下位机串口与串口屏）
uv run python run_upper.py --no-show-cameras

# 开启完整 HDMI 状态看板 UI（全屏，同时保留双摄像头预览）
uv run python run_upper.py --hdmi

# 开启 HDMI 状态看板 UI，但改为 1280×720 窗口化
uv run python run_upper.py --hdmi --no-fullscreen
```

#### 场景 C：单摄像头物料/黑环模式（跳过二维码）
仅使用物料相机与串口（用于小车出发后阶段，或单目小车测试）：
```bash
uv run python run_upper.py --no-qr
```

#### 场景 D：纯黑环与数字识别测试（自适应小半径 r>=60）
强制初始处于圆环识别模式，自动检测最多 3 个黑环并定向识别内部数字 1、2、3：
```bash
# 桌面单目免串口快速验证（开启 HDMI 看板）
uv run python run_upper.py --mode ring --no-qr --no-serial --no-screen --hdmi --block-camera 0

# 实机全功能黑环测试
uv run python run_upper.py --mode ring
```

#### 场景 E：离线视觉算法调试（无串口硬件模式）
在电脑前插普通免驱 USB 摄像头进行物料/圆环识别算法调试，不连接串口硬件并开启 HDMI 画面：
```bash
uv run python run_upper.py --no-serial --no-screen --hdmi --block-camera 0 --qr-camera 1
```

#### 场景 F：自定义端口与参数配置
指定实际绑定的摄像头节点号、串口波特率、以及二维码广播持续时间：
```bash
uv run python run_upper.py \
  --block-camera /dev/video0 \
  --qr-camera 2 \
  --serial-port /dev/ttyUSB1 \
  --baudrate 115200 \
  --qr-send-duration 8.0
```

#### 场景 G：列出可用串口设备
```bash
uv run python run_upper.py --list-ports
```

---

### 2. 独立调试辅助工具

项目已将全部独立调试、标定与可视化工具归档至 [`scripts/`](scripts/) 目录（完整说明见 [`docs/scripts_guide.md`](docs/scripts_guide.md) 与 [`docs/scripts_guide.pdf`](docs/scripts_guide.pdf)）：

1. **像素与矩形区域 HSV 取色器**：
   ```bash
   uv run python scripts/hsv_picker.py --image raw_images/digits_10.jpeg
   ```
2. **HSV 与物块识别逻辑双掩模对比工具（支持图片与实时摄像头）**：
   ```bash
   uv run python scripts/block_mask_viewer.py --image raw_images/digits_10.jpeg --lower 17,75,70 --upper 38,255,255
   uv run python scripts/block_mask_viewer.py --camera 0 --preset blue --logic blue
   ```
3. **HSV 颜色阈值实时滑动条调参工具**：
   ```bash
   uv run python scripts/hsv_tuner.py --camera 0
   ```
4. **多目标黑环与数字融合独立测试工具**：
   ```bash
   uv run python scripts/digit_detector.py --camera 0
   ```
5. **交互式摄像头拍照采集工具**：
   ```bash
   uv run python scripts/capture_photo.py --camera 2 --prefix digits
   ```
6. **双启动区障碍物标定与分区验证工具链**（启动交互询问 `1/2` 或传 `--start-zone {1,2}`）：
   ```bash
   uv run python scripts/ipm_calibration.py --start-zone 1 --camera 4 --dst-mode diamond --out-size 1200x1000
   uv run python scripts/polygon_zones.py --start-zone 1 --image ipm_bev_zone1.png
   uv run python scripts/obstacle_tuner.py --camera 4
   uv run python scripts/detect_obstacle.py --start-zone 1
   ```
7. **无显示屏主机部署与开机自启指南**：
   - 完整部署流程参阅 [`docs/headless_deploy_guide.pdf`](docs/headless_deploy_guide.pdf)，服务模板位于 [`deploy/gongchuang-upper.service`](deploy/gongchuang-upper.service)。

---

## 三、命令行参数完整参考表

| 参数名 | 默认值 | 类型 | 功能说明 |
|:---|:---:|:---:|:---|
| `--block-camera` | `/dev/video0` | str/int | 物料与黑环检测摄像头设备路径或编号 |
| `--qr-camera` | `4` | str/int | 二维码识别摄像头设备编号或路径 |
| `--no-qr` | `False` | bool | 禁用二维码相机（单摄模式：仅物料相机 + 串口） |
| `--width` / `--height` | `640` / `480` | int | 摄像头采集分辨率宽度与高度 |
| `--serial-port` | `/dev/ttyS1` | str | 下位机通信串口路径 |
| `--baudrate` | `115200` | int | 串口波特率 |
| `--no-serial` | `False` | bool | 禁用串口输出（无硬件调试模式） |
| `--list-ports` | - | action | 打印主机当前所有可用串口号并退出 |
| `--send-interval` | `0.5` | float | 串口向 MCU 周期性上报数据的间隔时间（秒） |
| `--qr-send-duration` | `5.0` | float | 二维码确认后广播任务码的持续秒数（0 代表仅单次立即发送） |
| `--mode` | `block` | choice | 初始识别模式：`block`（物料色块）/ `ring`（黑环与数字） |
| `--qr-cam-mode` | `qr` | choice | QR 摄像头初始模式：`qr`(0) / `obstacle`·`obstacle1`(1) / `obstacle2`(2) |
| `--calib` / `--zones` | `ipm_calibration1.json` / `track_zones1.yaml` | str | 启动区 1 标定 JSON 与多边形分区 YAML（`0x08=1`） |
| `--calib-2` / `--zones-2` | `ipm_calibration2.json` / `track_zones2.yaml` | str | 启动区 2 标定 JSON 与多边形分区 YAML（`0x08=2`） |
| `--block-min-radius` | `20` | int | 物料色块最小半径（px） |
| `--block-max-radius` | `150` | int | 物料色块最大半径（px） |
| `--block-move-threshold` | `6.0` | float | 固定时间窗内判定物块位置变化的像素位移阈值（px） |
| `--block-move-window` | `0.5` | float | 物块位置变化判定的固定时间窗长度（秒） |
| `--ring-min-radius` | `25` | int | 黑色圆环最小检测半径（px，支持高位远距圆环） |
| `--ring-max-radius` | `220` | int | 黑色圆环最大检测半径（px） |
| `--ring-min-area` | `40` | int | 环带内有效黑像素基准阈值（代码内自动支持周长自适应） |
| `--ring-param2` | `0.62` | float | 霍夫圆变换圆度/完美度阈值（HOUGH_GRADIENT_ALT，0.0~1.0） |
| `--digit-min-conf` | `0.55` | float | 环内数字识别置信度底线门槛（低于该值不作为有效环目标上报） |
| `--flip-h` / `--flip-v` | `False` | bool | 水平或垂直翻转物料摄像头画面 |
| `--show-cameras` / `--preview` | `True` | bool | 开启双摄像头 OpenCV 预览窗口（默认开启） |
| `--no-show-cameras` / `--no-preview` | `False` | bool | 关闭双摄像头 OpenCV 预览窗口（无显示屏部署推荐） |
| `--hdmi` / `--display` | `False` | bool | 开启 HDMI 全屏任务码与机械臂抓取/放置状态看板 UI（默认关闭） |
| `--no-display` / `--no-hdmi` | `True` | bool | 关闭 HDMI 状态看板 UI（默认状态，仅保留双摄像头画面与串口屏） |
| `--no-fullscreen` | `False` | bool | 开启 `--hdmi` 时，将监控屏以 1280×720 窗口化模式运行 |
| `--screen-port` | `/dev/ttyS3` | str | 淘晶驰串口屏独立串口设备路径 |
| `--screen-baudrate` | `115200` | int | 串口屏通信波特率 |
| `--no-screen` | `False` | bool | 禁用串口屏直连输出 |

---

## 四、上下位机通信协议 (RDLC 概要)

完整串口通信规范请详细参阅工程文档：[`docs/serial_protocol_upper_lower.md`](docs/serial_protocol_upper_lower.md) 与 [`docs/serial_protocol_upper_lower.pdf`](docs/serial_protocol_upper_lower.pdf)。

### 1. 链路层帧格式 (RDLC)
所有数据均以帧为单位传输，具备严格的头尾边界与 CRC-16/Modbus 校验：

```text
HEAD(0xC0) | SRC(1B) | DST(1B) | LEN_LO(1B) | LEN_HI(1B) | PAYLOAD(0~128B) | CRC_LO(1B) | CRC_HI(1B) | TAIL(0x0C)
```
- 上位机源地址 `0x01`，下位机目标地址 `0x02`；
- CRC-16 仅校验 `PAYLOAD` 内容。

---

### 2. 应用层核心消息定义

| 消息 ID | 标识符 | 方向 | 功能载荷格式 |
|:---:|:---|:---:|:---|
| `0x01` | **MSG_VISION** | 上位机 $\to$ 下位机 | **物料色块批量上报**（0 ~ 3 目标）：<br>`[0x01] [count(1B)] + [color_id(1B) cx(4B) cy(4B) radius(4B) moved(1B)] * count`<br>• count=0 表示当前无物料（载荷 `0x01 0x00`，兼通信心跳与坐标清零）<br>• color_id: 1=红, 2=黄, 3=蓝, 4=绿, 5=黑, 6=浅蓝；坐标与半径为小端浮点数<br>• `moved`: 1B 布尔标志（`0`=未移动/首次出现，`1`=固定时间窗内位置发生变化） |
| `0x02` | **MSG_RING** | 上位机 $\to$ 下位机 | **黑色圆环与数字批量上报**（0 ~ 3 目标）：<br>`[0x02] [count(1B)] + [target_id(1B) cx(4B) cy(4B) radius(4B)] * count`<br>• count=0 表示当前视野无有效数字圆环（载荷 `0x02 0x00`，兼通信心跳与坐标清零）<br>• **target_id**: 仅上报环内识别出有效数字的 `1`、`2`、`3`（已取消 ID `5`） |
| `0x03` | **MSG_TASK** | 上位机 $\to$ 下位机 | **二维码任务码字符串**：<br>`[0x03] [UTF-8 string bytes...]`（如 `156+123+516+231`） |
| `0x04` | **MSG_MODE_CMD** | 下位机 $\to$ 上位机 | **下位机控制模式切换**：<br>`[0x04] [mode(1B)]`（`0x00`=识别物料，`0x01`=识别圆环） |
| `0x05` | **MSG_GRIPPER_COUNT** | 下位机 $\to$ 上位机 | **抓取与放置统计更新**：<br>`[0x05] [action(1B)]`<br>• `0x01` 抓取+1, `0x02` 抓取-1, `0x03` 放置+1, `0x04` 放置-1, `0x05` 清零<br>• `[0x05] [0x10] [pick(1B)] [place(1B)]` 绝对值精确同步 |
| `0x06` | **MSG_QR_RESET** | 下位机 $\to$ 上位机 | **刷新/重新识别二维码**：<br>`[0x06] [0x01]`（清空本地与下位机 `0x07` 发来的任务码并重新开启二维码相机扫描） |
| `0x07` | **MSG_TASK_RX** | 下位机 $\to$ 上位机 | **下位机上报二维码任务码**：<br>`[0x07] [UTF-8 string bytes...]`（如 `156+123+516+231` 或 12 位数字；优先级高于本地 QR，立即更新 UI，单次重启最多接受 5 次有效帧，可被 `0x06` 清空当前值） |
| `0x08` | **MSG_QR_CAM_MODE_CMD** | 下位机 $\to$ 上位机 | **QR 摄像头模式切换**：<br>`[0x08] [mode(1B)]`（`0x00`=QR 识别，`0x01`=启动区 1 黑色障碍物，`0x02`=启动区 2 黑色障碍物） |
| `0x09` | **MSG_OBSTACLE_ZONE** | 上位机 $\to$ 下位机 | **黑色障碍物 5×5 地图行列坐标上报**：<br>`[0x09] [row(1B)] [col(1B)]`（先行后列 `0 ~ 4`，由多边形分区 `R1 ~ R13` 按下位机 5×5 矩阵查表映射后上报） |

---

## 五、运行时键盘交互快捷键

在任意 OpenCV 图像显示窗口激活状态下，可按下述键盘按键：

- **`ESC`** 或 **`q`**：安全退出所有相机线程与程序；
- **`m`**：在 **物块检测 (BLOCK)** 与 **黑环/数字检测 (RING)** 模式间手动来回切换；
- **`o`**：循环切换 `qr-camera` 工作模式（**QR 二维码识别 $\to$ 启动区 1 障碍物 $\to$ 启动区 2 障碍物 $\to$ QR**）；
- **`p`**：在终端打印当前帧检测到的目标详细数据（坐标、半径、置信度与数字编号）；
- **`r`**：手动重置二维码识别状态，重新唤起二维码扫描相机与待识别大屏卡片。
