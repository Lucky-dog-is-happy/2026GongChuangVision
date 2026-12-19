# 2026届工创赛视觉代码

本项目是**2026届工创赛智能物流小车（智能搬运赛项）上位机视觉与通信系统**，基于 **Python 3.10+**、**OpenCV (contrib)** 与自定义 **RDLC** 串口帧协议开发，面向嵌入式 Linux 主机（工控机、香橙派、树莓派、Jetson 等）提供完整的**双目低延迟采集、二维码任务码识别、六色物料检测与转盘圆弧运动追踪、地面黑环与数字（1/2/3）识别、黑色圆柱障碍物双启动区 IPM 俯视定位、RDLC 双向串口闭环通信、淘晶驰串口屏直连与可选 HDMI 全屏看板、无头部署及 `systemd` 开机自启**能力。

> **赛题官方附件（已随仓库归档于 `docs/`）**
> - [docs/附件2-1智能+工程创新赛道命题与运行.pdf](docs/附件2-1智能+工程创新赛道命题与运行.pdf)（中国大学生工程实践与创新能力大赛 智能+工程创新赛道竞赛命题与运行）
> - [docs/附件2-2智能+工程创新赛道评分与规则.pdf](docs/附件2-2智能+工程创新赛道评分与规则.pdf)（中国大学生工程实践与创新能力大赛 智能+工程创新赛道评分与规则）
>
> **工程配套文档**
> - [docs/serial_protocol_upper_lower.md](docs/serial_protocol_upper_lower.md) / [PDF](docs/serial_protocol_upper_lower.pdf)：上下位机 RDLC 串口通信协议与下位机 C 解析示例
> - [docs/headless_deploy_guide.pdf](docs/headless_deploy_guide.pdf)：无显示屏 Linux 主机部署与 `systemd` 自启指南
> - [docs/scripts_guide.md](docs/scripts_guide.md) / [PDF](docs/scripts_guide.pdf)：全部调试/标定脚本与 `upper_machine` 核心模块说明

---

## 目录

- [一、项目结构总览](#一项目结构总览)
- [二、已实现功能详解](#二已实现功能详解)
- [三、环境配置与硬件准备](#三环境配置与硬件准备)
- [四、开机自启动部署（systemd 用户级服务）](#四开机自启动部署systemd-用户级服务)
- [五、手动启动与多模式运行代码](#五手动启动与多模式运行代码)
- [六、命令行参数完整参考表](#六命令行参数完整参考表)
- [七、配置文件说明（config.yaml 与标定/分区）](#七配置文件说明configyaml-与标定分区)
- [八、上下位机通信协议（RDLC 概要）](#八上下位机通信协议rdlc-概要)
- [九、独立调试、标定与串口屏工具链](#九独立调试标定与串口屏工具链)
- [十、运行时键盘交互快捷键](#十运行时键盘交互快捷键)
- [十一、单元测试与常见故障排查](#十一单元测试与常见故障排查)

---

## 一、项目结构总览

```text
.
├── run_upper.py                     # 主程序统一启动入口
├── config.yaml                      # 默认运行参数（摄像头、串口、显示、串口屏、阈值、双启动区）
├── ipm_calibration1.json            # 启动区 1 IPM 逆透视标定参数
├── ipm_calibration2.json            # 启动区 2 IPM 逆透视标定参数
├── track_zones1.yaml                # 启动区 1 赛道多边形分区（R1~R13）
├── track_zones2.yaml                # 启动区 2 赛道多边形分区（R1~R13）
├── pyproject.toml / uv.lock         # Python 依赖声明与锁文件（uv 管理）
├── deploy/
│   └── gongchuang-upper.service     # systemd 用户级无头开机自启服务模板
├── upper_machine/                   # 上位机核心包
│   ├── main.py                      # 参数解析、双目多模式状态机、信号处理与主循环
│   ├── camera.py                    # 多线程非阻塞采集（Linux V4L2 整数索引 + MJPG 优先）
│   ├── config.py                    # 颜色 ID、HSV 阈值、几何/光度约束与核心数据结构
│   ├── qr_code.py                   # WeChatQRCode 初始化与 12 位任务码格式解析校验
│   ├── detection.py                 # 六色物块检测、双掩模提取、蓝/黑专项校验与黑环检测
│   ├── block_tracker.py             # 固定滑窗多物块圆弧运动追踪（过滤直线平移）
│   ├── digit.py                     # 环内数字 1/2/3 衬线体模板+拓扑识别与全局无冲突匹配
│   ├── obstacle.py                  # 黑色圆柱障碍物检测、IPM 单应性矩阵与分区定位
│   ├── display.py                   # OpenCV 画面标注绘制与实时左上角 FPS 统计显示
│   ├── screen_serial.py             # 淘晶驰 USART HMI 串口屏直连驱动（t0/t2/t4）
│   ├── status_display.py            # 可选 HDMI 三行大字号任务码与抓取/放置状态看板
│   ├── serial_comm.py               # 应用层 0x01~0x09 协议打包、事件解析与 0x07 配额锁
│   ├── yaml_config.py               # 轻量 YAML 解析器（无 PyYAML 时零依赖降级）
│   └── comm/                        # 底层 RDLC 帧编解码、CRC-16/Modbus 与异步串口传输层
├── scripts/                         # 16 个独立调试、标定、拍照、复核与串口屏工具
├── tests/                           # 14 个离线单元测试模块
├── docs/                            # 工程指南文档与赛题官方附件 PDF
├── raw_images/                      # 实拍测试图片集
└── test_dataset_rotated/            # 数字全向旋转测试数据集
```

---

## 二、已实现功能详解

### 1. 双目多线程低延迟采集与健康监控
- **非阻塞采集**：[`upper_machine/camera.py`](upper_machine/camera.py) 的 `ThreadedCamera` 使用后台守护线程持续抓取最新帧并覆盖缓存，消除 OpenCV 内部缓冲积压导致的画面延迟。
- **Linux / OpenCV 5 适配**：Linux 下自动将整数索引或 `/dev/videoN`（含软链接）解析为 V4L2 整数索引并强制使用 `cv2.CAP_V4L2` 后端；**先设置 `MJPG` 编码再下发分辨率与 30 FPS**，避免设备停留在低帧率 `YUYV` 或被 `FFMPEG` 接管。
- **实时 FPS 与故障保护**：双摄像头预览画面左上角实时显示采集帧率（`FpsCounter` + `draw_fps`）；任一摄像头连续读帧失败超过 100 次时自动安全退出，便于 `systemd` 拉起恢复。

### 2. 二维码任务码识别与状态机（`qr_code.py` + `main.py`）
- **WeChatQRCode 解码**：支持 OpenCV 5 内置调用与 OpenCV 4 外部 Caffe 模型加载（`~/.opencv/wechat_qrcode/`）。
- **严格格式校验**：将扫码结果解析标准化为 `xxx+xxx+xxx+xxx` 格式（12 位数字 / 4 组，兼容纯 12 位连续数字与尾部 `\0`），拆分出两批抓取颜色与放置环号。
- **单次命中即确认**：QR 摄像头扫描到**1 次有效任务码即确认**，立即发出首帧 `0x03` 并在 `--qr-send-duration`（默认 `5.0s`）内按 `--qr-send-interval`（默认 `0.1s`）持续广播，超时后自动停发，摄像头画面保持常显不关闭。
- **下位机优先覆盖与配额锁（`0x07`）**：收到有效的 `MSG_TASK_RX (0x07)` 时立即覆盖当前任务码、刷新串口屏/HDMI UI、停止本地 `0x03` 广播并锁定本地 QR 扫描；**单次进程启动周期内最多接受 5 次有效 `0x07` 帧**（无效帧不计数直接丢弃）。
- **复位重扫（`0x06` / 按键 `r`）**：同时清空本地与 `0x07` 写入的任务码、恢复占位符 `--`、解除扫描锁并重新启动二维码解码（进程级 5 次 `0x07` 总配额不变）。

### 3. 六色圆形物料检测与圆弧运动追踪（`detection.py` + `block_tracker.py`）
- **六色 HSV 提取与抗干扰**：
  - **红色（`1`）**：双区间（`0~13` 与 `165~180`）先合并再做 5×5 椭圆开闭运算，避免色相边界断裂与反光穿孔。
  - **黄色（`2`）/ 绿色（`4`）**：黄上限 `H<=38`、绿下限 `H>=46` 拉开 8 个单位缓冲；绿色 `S>=100` 屏蔽灰绿地垫，兼容暗绿。
  - **深蓝（`3`）/ 天蓝（`6`）**：先使用统一合并阈值 `BLUE_COMBINED_HSV` 提取避免分界切断轮廓，再结合**任务码颜色强先验**与二级 RGB/HSV 判别（纯蓝偏向指数 `BPI`、蓝绿比 `B/G`、绿通道均值）；当与低饱和灰蓝靶环/阴影粘连时触发 ROI 高饱和度（`S>=95`）二次重分割。
  - **黑色（`5`）**：主阈值 `V<=58` 检出失败时自动回退漫反射补检（`V<=78`）；结合底盘阴影 Y 轴截断（480p 基准 `y<=320`）、核心区亮度/黑像素占比/色度上限（剔除暗绿误判与空心黑环），以及**强反光工况相对周边背景暗度比兜底校验**（支持竖屏实拍）。
- **多目标去重与上限**：按几何圆度、填充度、长宽比筛选并跨色去重，单帧最多按协议上报 **3 个**有效物料。
- **转盘圆弧运动追踪（`BlockMotionTracker`）**：基于固定滑窗（默认 `0.9s`，适配 `6~10s/圈` 转盘），使用空间重采样、正交直线拟合与 Kasa 代数圆拟合对比，结合弧高比、半径范围与单调角位移判定 `moved` 标志（`0`=静止/直线平移/首次出现，`1`=圆弧旋转运动），停稳后快速回落为 `0`。

### 4. 黑色圆环与环内数字（1/2/3）识别（`detection.py` + `digit.py`）
- **细环保护与伪圆剔除**：采用 `HOUGH_GRADIENT_ALT` 霍夫圆变换结合周长自适应环带黑像素比例校验，修复细环被开运算抹除及伪圆误检问题。
- **衬线体数字全向识别**：`DigitClassifier` 融合渲染模板与赛场同源黄金模板 + 拓扑特征（如凹槽指纹），兼容衬线体 `1`/`2`/`3`、90°/全向旋转、斜角宽高比变化与镜像朝向。
- **全局无冲突分配**：`match_rings_to_digits` 对多环候选置信度执行全局唯一匹配，仅上报识别出有效数字 **`1`/`2`/`3`** 且置信度达到 `--digit-min-conf`（默认 `0.55`）的圆环（已取消无数字环 ID `5`）。

### 5. 黑色圆柱障碍物检测与双启动区 IPM 分区定位（`obstacle.py`）
- **倒置扶正与抗干扰滤波**：QR 摄像头切入障碍物模式后支持 `flip_180` 画面扶正、上方与左上角背景 ROI 屏蔽，并通过面积、竖直高宽比（`min_hw_ratio`）、旋转填充度、实心度与核心亮度上限（`max_core_v`）过滤阴影和线状噪点。
- **双启动区独立标定与分区**：支持同时加载启动区 1（`ipm_calibration1.json` + `track_zones1.yaml`）与启动区 2（`ipm_calibration2.json` + `track_zones2.yaml`），由下位机 `MSG_QR_CAM_MODE_CMD (0x08)` 实时切换（`1`=启动区1，`2`=启动区2）。
- **5×5 地图行列坐标上报（`0x09`）**：将障碍物底边中心点经单应性矩阵投影至 BEV 俯视图，匹配多边形分区 `R1~R13` 后查表转换为与下位机旋转 180° 一致的 5×5 矩阵坐标 `[row, col]`（先行后列 `0~4`），按 `--send-interval` 周期上报。

### 6. 双显示输出：淘晶驰串口屏 + 可选 HDMI 全屏看板
- **淘晶驰 USART HMI 串口屏（默认开启）**：[`upper_machine/screen_serial.py`](upper_machine/screen_serial.py) 匹配 `screen.HMI`（480×272，UTF-8 字库，`/dev/ttyS3 @ 115200`），实时刷新任务码控件 `t0`（两行折行，复位显示 `--`）、放置次数 `t2`、抓取次数 `t4`。
- **HDMI 全屏状态看板（默认关闭）**：通过 `--hdmi`（或 `--display`）启用 [`upper_machine/status_display.py`](upper_machine/status_display.py) 的三行大字号状态监控窗（PIL 中文渲染，支持自动分辨率检测与 `--no-fullscreen` 窗口化）。
- **无头模式（无显示屏部署）**：传入 `--no-show-cameras` 且不传 `--hdmi` 时，完全跳过 OpenCV `namedWindow` / `imshow` / `waitKey` 调用，避免无 `DISPLAY` 环境下 Qt `xcb` 崩溃，并以 `5 ms` 短休眠降低 CPU 占用，同时捕获 `SIGTERM` 优雅释放串口与摄像头。

### 7. 双向串口通信与多模式协同（`serial_comm.py` + `comm/`）
- 基于 RDLC 二进制帧协议（头 `0xC0`、尾 `0x0C`、小端载荷长度、CRC-16/Modbus 仅校验 PAYLOAD）与异步接收线程实现非阻塞双向通信。
- 完整支持 `0x01`~`0x09` 共 9 类消息，包含空目标心跳/清零帧（`count=0`）、抓取/放置加减与绝对值同步、模式远程切换、二维码复位、下位机任务码上报与障碍物 5×5 坐标上报。

---

## 三、环境配置与硬件准备

### 1. 硬件与系统要求
- **操作系统**：Linux（推荐 Ubuntu 20.04/22.04/24.04 或 Debian 系嵌入式发行版）
- **Python**：`>= 3.10`
- **默认硬件接口映射**（可在 `config.yaml` 中修改）：
  - QR / 障碍物摄像头：`4`（`/dev/video4`）
  - 物料 / 圆环摄像头：`/dev/video0`
  - 下位机（STM32/MCU）通信串口：`/dev/ttyS1` @ `115200`
  - 淘晶驰串口屏串口：`/dev/ttyS3` @ `115200`

### 2. 配置串口与摄像头用户组权限

非 `root` 用户访问 `/dev/video*` 和 `/dev/ttyS*` / `/dev/ttyUSB*` 必须加入对应用户组（若系统串口属主为 `uucp` 组，请将 `dialout` 替换为 `uucp`）：

```bash
# 查看当前摄像头与串口设备节点及所属用户组
ls -l /dev/video* /dev/ttyS* /dev/ttyUSB* 2>/dev/null

# 将当前用户加入 video（摄像头）和 dialout（串口）组
sudo usermod -aG video,dialout $USER

# 验证用户组（需重新登录 SSH 或重启系统后完全生效）
groups
```

### 3. 安装系统基础库（如无中文字体或缺少 V4L2/OpenGL 运行库）

```bash
sudo apt update
sudo apt install -y git curl v4l-utils fonts-noto-cjk libgl1 libglib2.0-0
```

> 若只进行纯无头部署（不使用 `--hdmi` 与桌面预览），中文字体包 `fonts-noto-cjk` 可省略；`v4l-utils` 方便用 `v4l2-ctl --list-devices` 快速确认摄像头节点编号。

### 4. 拉取仓库并同步 Python 环境（uv）

本项目使用 [`uv`](https://docs.astral.sh/uv/) 管理依赖（核心依赖见 [`pyproject.toml`](pyproject.toml)：`opencv-contrib-python>=4.5.3`、`numpy>=1.24.0`、`Pillow>=10.0.0`、`requests>=2.28.0`、`pyserial>=3.5`）。

```bash
# 1. 安装 uv（若主机尚未安装）
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.local/bin/env 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"

# 2. 克隆仓库（路径可按需调整；systemd 服务模板默认使用 ~/RCS_Robot/gcs）
mkdir -p ~/RCS_Robot
cd ~/RCS_Robot
git clone https://github.com/Lucky-dog-is-happy/upper_machine.git gcs
cd ~/RCS_Robot/gcs

# 3. 同步创建 .venv 虚拟环境并安装锁定依赖
uv sync
```

> 若目标主机无法访问默认 PyPI 或下载缓慢，可在执行 `uv sync` 时指定国内镜像：
> ```bash
> UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple uv sync
> ```

### 5. 下载 WeChatQRCode 模型文件（仅 OpenCV 4.x 需要）

- **OpenCV 5.x**：`cv2.wechat_qrcode_WeChatQRCode()` 无需外部模型文件，跳过此步。
- **OpenCV 4.x**：需要 4 个 Caffe 模型文件位于 `~/.opencv/wechat_qrcode/`：

```bash
uv run python scripts/qr_scanner.py --download-models
```

下载完成后应包含：`detect.prototxt`、`detect.caffemodel`、`sr.prototxt`、`sr.caffemodel`。

### 6. 确认硬件设备号与修改 `config.yaml`

```bash
# 查看可用串口列表
uv run python run_upper.py --list-ports

# 查看接入的摄像头设备映射（需已安装 v4l-utils）
v4l2-ctl --list-devices

# 查看摄像头支持的分辨率与 MJPG 帧率
v4l2-ctl -d /dev/video0 --list-formats-ext
```

根据主机实际接线，编辑仓库根目录下的 [`config.yaml`](config.yaml)：

```yaml
camera:
  qr_camera: "4"               # 替换为实际 QR/障碍物摄像头编号或 /dev/video*
  block_camera: "/dev/video0"  # 替换为实际物料/圆环摄像头编号或 /dev/video*
serial:
  port: "/dev/ttyS1"           # 替换为实际下位机通信串口
  baudrate: 115200
screen_serial:
  enabled: true
  port: "/dev/ttyS3"           # 替换为实际淘晶驰串口屏串口（未接串口屏可设 false）
  baudrate: 115200
```

---

## 四、开机自启动部署（systemd 用户级服务）

仓库已内置用户级服务模板 [`deploy/gongchuang-upper.service`](deploy/gongchuang-upper.service)，完整内容如下：

```ini
[Unit]
Description=GongChuang Upper Machine Vision Service (Headless)
# 用户级 systemd 服务：在对应用户的 systemd 会话启动后自动拉起
# 无显示屏主机配合 `sudo loginctl enable-linger <用户名>` 可在开机后无需手动登录自动启动
StartLimitIntervalSec=0

[Service]
Type=simple
# 默认假定仓库位于 ~/RCS_Robot/gcs；如部署路径不同，请修改 WorkingDirectory 与 ExecStart
WorkingDirectory=%h/RCS_Robot/gcs
# 关闭 Python 输出缓冲，保证 journalctl --user -u gongchuang-upper -f 实时输出日志
Environment=PYTHONUNBUFFERED=1
# 无显示屏部署显式传入 --no-show-cameras（关闭全部桌面窗口，仅保留双摄识别、下位机串口与串口屏）
# 如需手动指定双启动区标定与分区，可追加: --calib ipm_calibration1.json --zones track_zones1.yaml --calib-2 ipm_calibration2.json --zones-2 track_zones2.yaml
# （若已在 config.yaml 的 start_zones 中配置且文件位于工作目录，可省略上述参数自动加载）
ExecStart=%h/RCS_Robot/gcs/.venv/bin/python %h/RCS_Robot/gcs/run_upper.py --no-show-cameras

# 上电初期摄像头或串口可能尚未就绪，退出后每 3 秒自动重连启动
Restart=on-failure
RestartSec=3
KillSignal=SIGTERM
TimeoutStopSec=5

[Install]
WantedBy=default.target
```

| 关键配置项 | 说明 |
|:---|:---|
| `%h/RCS_Robot/gcs` | `%h` 自动展开为当前用户家目录。**若仓库克隆在其他路径（如 `~/Projects/GongChuang`），务必同步修改 `WorkingDirectory` 与 `ExecStart` 两处路径。** |
| 直连 `.venv/bin/python` | 避免开机时调用 `uv run` 受 `PATH` 或联网检查影响，冷启动更快、更稳定。 |
| `PYTHONUNBUFFERED=1` | 禁用 stdout 缓冲，保证 `journalctl` 实时输出检测与串口日志。 |
| `--no-show-cameras` | 彻底跳过 OpenCV HighGUI 初始化，避免无显示器主机报 `qt.qpa.xcb` 崩溃。 |
| `Restart=on-failure` + `RestartSec=3` + `StartLimitIntervalSec=0` | 上电阶段 USB 摄像头/串口驱动就绪较慢时每 3 秒自动重试，不触发重启次数锁定。 |
| `KillSignal=SIGTERM` | 与 `upper_machine/main.py` 内置 `SIGTERM` 信号处理器联动，停机时有序释放串口与摄像头线程。 |

### 1. 先做一次无头试跑确认

```bash
cd ~/RCS_Robot/gcs
.venv/bin/python run_upper.py --no-show-cameras
```

确认终端打印 `Camera Preview Windows: DISABLED (--no-show-cameras)`、双摄像头与串口均正常打开后，按 `Ctrl+C` 停止试跑。

### 2. 安装并启用开机自启

```bash
# 1. 创建用户级 systemd 目录并拷贝服务文件（无需 sudo）
mkdir -p ~/.config/systemd/user
cp ~/RCS_Robot/gcs/deploy/gongchuang-upper.service ~/.config/systemd/user/

# 如果你的仓库不在 ~/RCS_Robot/gcs（例如在 ~/Projects/GongChuang），请先替换路径：
# sed -i "s|%h/RCS_Robot/gcs|%h/Projects/GongChuang|g" ~/.config/systemd/user/gongchuang-upper.service

# 2. 重载 systemd 配置并设为开机自启
systemctl --user daemon-reload
systemctl --user enable gongchuang-upper.service

# 3. 【无屏实机关键步骤】开启用户会话驻留，开机无需人工登录即可自动拉起服务
sudo loginctl enable-linger $USER

# 4. 立即启动服务
systemctl --user start gongchuang-upper.service
```

> **关于 `enable-linger`**：
> - **开启（比赛实机推荐）**：系统上电引导完成后自动启动 `user@<UID>.service` 并拉起本服务，全程无需显示器与 SSH 登录。
> - **不开启**：只有当该用户通过串口终端、SSH 或自动登录进入会话后才会启动。如需关闭执行 `sudo loginctl disable-linger $USER`。

### 3. 验证状态与重启实测

```bash
# 查看服务状态（应为 active (running)）
systemctl --user status gongchuang-upper.service

# 查看 linger 是否启用（应输出 Linger=yes）
loginctl show-user $USER -p Linger

# 实时追踪上位机日志（按 Ctrl+C 退出查看，不影响后台运行）
journalctl --user -u gongchuang-upper.service -f

# 确认无误后重启整机测试开机自启（等待 10~20 秒后 SSH 登录查看 status）
sudo reboot
```

### 4. 日常服务管理与更新流程

```bash
# 启动 / 停止 / 重启服务
systemctl --user start gongchuang-upper.service
systemctl --user stop gongchuang-upper.service
systemctl --user restart gongchuang-upper.service

# 取消开机自启
systemctl --user disable gongchuang-upper.service

# 查看最近 100 行日志 / 本次开机以来的全部日志
journalctl --user -u gongchuang-upper.service -n 100 --no-pager
journalctl --user -u gongchuang-upper.service -b

# 拉取新代码或修改 config.yaml 后重启生效
cd ~/RCS_Robot/gcs && git pull
systemctl --user restart gongchuang-upper.service

# 若修改了 deploy/gongchuang-upper.service，需重新拷贝并 daemon-reload
cp ~/RCS_Robot/gcs/deploy/gongchuang-upper.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user restart gongchuang-upper.service
```

---

## 五、手动启动与多模式运行代码

> 如果当前后台正在运行 `systemd` 自启服务，手动启动前**务必先停止服务**，避免摄像头与串口被占用：
> ```bash
> systemctl --user stop gongchuang-upper.service
> ```

主运行入口统一为根目录的 [`run_upper.py`](run_upper.py)。以下均提供 `uv run` 用法；也可先激活虚拟环境 `source .venv/bin/activate` 后直接执行 `python run_upper.py ...`（或使用 `.venv/bin/python run_upper.py ...`）。

### 1. 标准实机启动（默认配置）
读取 `config.yaml`，开启双摄像头（QR `4` + 物料 `/dev/video0`）及双摄预览窗口、下位机串口（`/dev/ttyS1 @ 115200`）、淘晶驰串口屏（`/dev/ttyS3 @ 115200`），关闭 HDMI 大屏状态看板：

```bash
uv run python run_upper.py
```

### 2. 无显示屏无头运行（SSH 终端手动运行）
关闭全部桌面 GUI 窗口，仅保留双目视觉识别、下位机串口与串口屏：

```bash
uv run python run_upper.py --no-show-cameras
```

### 3. 开启 HDMI 状态看板 UI（全屏 / 窗口化）

```bash
# 开启 HDMI 全屏任务码与抓取/放置状态看板（同时保留双摄预览窗口）
uv run python run_upper.py --hdmi

# 开启 HDMI 看板，但改为 1280×720 窗口模式
uv run python run_upper.py --hdmi --no-fullscreen

# 仅显示 HDMI 看板，不弹双摄像头预览窗口
uv run python run_upper.py --hdmi --no-show-cameras
```

### 4. 显式指定双启动区障碍物标定与分区

```bash
# 加载启动区 1 与启动区 2 的 IPM 标定与多边形分区（对应下位机 0x08=1 / 0x08=2）
uv run python run_upper.py \
  --calib ipm_calibration1.json --zones track_zones1.yaml \
  --calib-2 ipm_calibration2.json --zones-2 track_zones2.yaml

# 初始直接进入启动区 1 / 启动区 2 障碍物检测模式（无需等待下位机 0x08）
uv run python run_upper.py --qr-cam-mode obstacle1 --no-serial --no-screen
uv run python run_upper.py --qr-cam-mode obstacle2 --no-serial --no-screen
```

### 5. 单摄像头模式 / 纯黑环与数字识别模式

```bash
# 禁用 QR 摄像头（单目模式：仅物料/圆环摄像头 + 串口）
uv run python run_upper.py --no-qr

# 实机黑环与数字（1/2/3）识别模式
uv run python run_upper.py --mode ring

# 桌面单目免串口、免串口屏快速验证黑环与数字（开启 HDMI 看板）
uv run python run_upper.py --mode ring --no-qr --no-serial --no-screen --hdmi --block-camera 0
```

### 6. 离线视觉调试（不接串口硬件）

```bash
# 双 USB 摄像头免串口联调
uv run python run_upper.py --no-serial --no-screen --block-camera 0 --qr-camera 1

# 同时开启 HDMI 看板并自定义识别参数
uv run python run_upper.py --no-serial --no-screen --hdmi \
  --block-camera 0 --qr-camera 1 \
  --ring-min-radius 25 --ring-param2 0.58 --digit-min-conf 0.55
```

### 7. 自定义端口、配置文件与广播时长

```bash
# 指定自定义 YAML 配置文件
uv run python run_upper.py --config /path/to/custom_config.yaml

# 命令行覆盖摄像头、串口、波特率与二维码广播参数
uv run python run_upper.py \
  --block-camera /dev/video0 \
  --qr-camera 2 \
  --serial-port /dev/ttyUSB0 \
  --baudrate 115200 \
  --screen-port /dev/ttyUSB1 \
  --screen-baudrate 115200 \
  --send-interval 0.5 \
  --qr-send-interval 0.1 \
  --qr-send-duration 8.0
```

### 8. 不使用 `uv` 直接用虚拟环境 Python 启动 & 列出可用串口

```bash
# 使用 .venv 解释器直接启动
.venv/bin/python run_upper.py
.venv/bin/python run_upper.py --no-show-cameras

# 或先激活虚拟环境
source .venv/bin/activate
python run_upper.py

# 列出主机全部可用串口并退出
uv run python run_upper.py --list-ports
```

---

## 六、命令行参数完整参考表

配置优先级：**命令行参数 > `config.yaml`（或 `--config` 指定文件） > 代码内置默认值**。

| 参数名 | 默认值 | 类型 | 功能说明 |
|:---|:---:|:---:|:---|
| `--config` | `config.yaml` | str | 指定 YAML 配置文件路径 |
| `--block-camera` | `/dev/video0` | str/int | 物料与黑环检测摄像头设备路径或索引 |
| `--qr-camera` | `4` | str/int | 二维码/障碍物检测摄像头设备编号或路径 |
| `--no-qr` | `False` | bool | 禁用 QR 摄像头（单目模式） |
| `--width` / `--height` | `640` / `480` | int | 摄像头采集分辨率宽度与高度 |
| `--flip-h` / `--flip-v` | `False` | bool | 水平或垂直翻转物料摄像头画面 |
| `--serial-port` | `/dev/ttyS1` | str | 下位机通信串口路径 |
| `--baudrate` | `115200` | int | 下位机通信串口波特率 |
| `--no-serial` | `False` | bool | 禁用下位机串口输出（无硬件调试） |
| `--list-ports` | - | action | 列出主机所有可用串口设备并退出 |
| `--send-interval` | `0.5` | float | 物料/圆环/障碍物周期上报间隔（秒） |
| `--qr-send-interval` | `0.1` | float | 二维码广播期间重复发送间隔（秒） |
| `--qr-send-duration` | `5.0` | float | 二维码确认后广播持续秒数（`0` 表示仅首帧单次发送） |
| `--mode` | `block` | choice | 物料摄像头初始模式：`block`（物块）/ `ring`（黑环数字） |
| `--qr-cam-mode` | `qr` | choice | QR 摄像头初始模式：`qr`(0) / `obstacle`·`obstacle1`(1) / `obstacle2`(2) |
| `--calib` / `--calib-1` | `ipm_calibration1.json` | str | 启动区 1 IPM 标定 JSON（对应 `0x08=1`） |
| `--zones` / `--zones-1` | `track_zones1.yaml` | str | 启动区 1 多边形分区 YAML（对应 `0x08=1`） |
| `--calib-2` | `ipm_calibration2.json` | str | 启动区 2 IPM 标定 JSON（对应 `0x08=2`） |
| `--zones-2` | `track_zones2.yaml` | str | 启动区 2 多边形分区 YAML（对应 `0x08=2`） |
| `--block-min-radius` / `--block-max-radius` | `20` / `150` | int | 物料色块外接圆最小/最大半径（px） |
| `--block-min-circularity` | `0.55` | float | 物料色块最小圆度阈值 |
| `--block-min-fill` | `0.54` | float | 物料色块最小填充度阈值 |
| `--block-min-aspect` | `0.60` | float | 物料色块最小长宽比阈值 |
| `--block-move-threshold` | `6.0` | float | 圆弧运动检测与静止去抖的基础像素位移尺度（px） |
| `--block-move-window` | `0.9` | float | 圆弧运动检测滑窗长度（秒，适配 `6~10s/圈` 转盘） |
| `--ring-min-radius` / `--ring-max-radius` | `25` / `220` | int | 黑色圆环最小/最大检测半径（px） |
| `--ring-min-area` | `40` | int | 环带内有效黑像素基准阈值（按周长自适应） |
| `--ring-param2` | `0.58` | float | `HOUGH_GRADIENT_ALT` 霍夫圆完美度阈值（`0.0~1.0`） |
| `--digit-min-conf` | `0.55` | float | 环内数字识别置信度下限（低于该值不上报） |
| `--show-cameras` / `--preview` | `True` | bool | 开启双摄像头 OpenCV 预览窗口（默认开启） |
| `--no-show-cameras` / `--no-preview` | `False` | bool | 关闭双摄像头 OpenCV 预览窗口（无屏部署必传） |
| `--hdmi` / `--display` | `False` | bool | 开启 HDMI 全屏任务码与抓取/放置状态看板 |
| `--no-display` / `--no-hdmi` | `True` | bool | 关闭 HDMI 状态看板（默认） |
| `--no-fullscreen` | `False` | bool | 开启 `--hdmi` 时改为 `1280×720` 窗口化运行 |
| `--screen-port` | `/dev/ttyS3` | str | 淘晶驰串口屏独立串口设备路径 |
| `--screen-baudrate` | `115200` | int | 串口屏通信波特率 |
| `--no-screen` | `False` | bool | 禁用淘晶驰串口屏直连输出 |

---

## 七、配置文件说明（`config.yaml` 与标定/分区）

| 文件 | 用途说明 |
|:---|:---|
| [`config.yaml`](config.yaml) | 集中管理 `camera`、`serial`、`mode`、`start_zones`、`display`、`screen_serial`、`block`、`ring`、`obstacle`、`perspective` 全部默认参数 |
| [`ipm_calibration1.json`](ipm_calibration1.json) / [`ipm_calibration2.json`](ipm_calibration2.json) | 分别对应启动区 1 与启动区 2 的 4 点单应性逆透视标定参数（支持 `obstacle_overrides` 覆盖） |
| [`track_zones1.yaml`](track_zones1.yaml) / [`track_zones2.yaml`](track_zones2.yaml) | 分别对应启动区 1 与启动区 2 在 BEV 俯视图上的多边形赛道分区 `R1~R13` |

---

## 八、上下位机通信协议（RDLC 概要）

完整协议规范与下位机 C 语言解析示例请参阅 [docs/serial_protocol_upper_lower.md](docs/serial_protocol_upper_lower.md) 与 [docs/serial_protocol_upper_lower.pdf](docs/serial_protocol_upper_lower.pdf)。

### 1. 链路层帧格式

```text
HEAD(0xC0) | SRC(1B) | DST(1B) | LEN_LO(1B) | LEN_HI(1B) | PAYLOAD(0~128B) | CRC_LO(1B) | CRC_HI(1B) | TAIL(0x0C)
```

- 上位机地址 `0x01`，下位机地址 `0x02`；
- `LEN` 为小端序 `uint16`；
- `CRC-16/Modbus`（小端序）仅校验 `PAYLOAD` 内容。

### 2. 应用层核心消息（`0x01 ~ 0x09`）

| 消息 ID | 标识符 | 方向 | 载荷格式与说明 |
|:---:|:---|:---:|:---|
| `0x01` | `MSG_VISION` | 上位机 → 下位机 | `[0x01] [count(1B)] + [color_id(1B) cx(4B) cy(4B) radius(4B) moved(1B)] * count`（最多 3 目标，`count=0` 为心跳/清零；`color_id`: 1红/2黄/3蓝/4绿/5黑/6浅蓝；`moved`: 0静止或直线/1圆弧运动；坐标半径为小端 `float32`） |
| `0x02` | `MSG_RING` | 上位机 → 下位机 | `[0x02] [count(1B)] + [target_id(1B) cx(4B) cy(4B) radius(4B)] * count`（最多 3 目标，`count=0` 为心跳/清零；仅上报有效数字 `1`/`2`/`3`，已取消 ID `5`） |
| `0x03` | `MSG_TASK` | 上位机 → 下位机 | `[0x03] [UTF-8 task_code]`（如 `156+123+516+231`；确认后按周期广播 `5.0s`） |
| `0x04` | `MSG_MODE_CMD` | 下位机 → 上位机 | `[0x04] [mode(1B)]`（`0x00`=物块检测，`0x01`=黑环与数字检测） |
| `0x05` | `MSG_GRIPPER_COUNT` | 下位机 → 上位机 | `[0x05] [action(1B)]`（`0x01`抓+1、`0x02`抓-1、`0x03`放+1、`0x04`放-1、`0x05`清零）；或 `[0x05] [0x10] [pick(1B)] [place(1B)]` 绝对值同步 |
| `0x06` | `MSG_QR_RESET` | 下位机 → 上位机 | `[0x06] [0x01]`（可选子字节；清空本地与 `0x07` 当前任务码、刷新屏幕并重启二维码扫描，不重置 `0x07` 进程 5 次总配额） |
| `0x07` | `MSG_TASK_RX` | 下位机 → 上位机 | `[0x07] [UTF-8 task_code]`（优先级高于本地 QR，立即更新 UI 并锁定本地扫码；单次开机最多接受 5 次有效帧） |
| `0x08` | `MSG_QR_CAM_MODE_CMD` | 下位机 → 上位机 | `[0x08] [mode(1B)]`（`0x00`=QR 识别，`0x01`=启动区 1 障碍物，`0x02`=启动区 2 障碍物） |
| `0x09` | `MSG_OBSTACLE_ZONE` | 上位机 → 下位机 | `[0x09] [row(1B)] [col(1B)]`（5×5 地图矩阵先行后列 `0~4`，由 `R1~R13` 查表转换上报） |

### 3. `R1~R13` 与下位机 5×5 矩阵坐标映射（`0x09`）

```text
列号    0       1        2        3       4
行0  启动区2   R7      粗加工     R6     右上
行1    R8    固定障碍   R12    固定障碍   R5
行2  二维码     R9    中心(R13)  R11    暂存区
行3    R1    固定障碍   R10    固定障碍   R4
行4  启动区1   R2      原料区     R3     右下
```

| 分区 | R1 | R2 | R3 | R4 | R5 | R6 | R7 | R8 | R9 | R10 | R11 | R12 | R13 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `[row][col]` | `[3][0]` | `[4][1]` | `[4][3]` | `[3][4]` | `[1][4]` | `[0][3]` | `[0][1]` | `[1][0]` | `[2][1]` | `[3][2]` | `[2][3]` | `[1][2]` | `[2][2]` |

---

## 九、独立调试、标定与串口屏工具链

全部工具位于 `scripts/` 目录（完整说明见 [docs/scripts_guide.md](docs/scripts_guide.md)）：

| 类别 | 工具脚本 | 典型命令 |
|:---|:---|:---|
| 俯视标定 | `scripts/ipm_calibration.py` | `uv run python scripts/ipm_calibration.py --start-zone 1 --camera 4 --dst-mode diamond --out-size 1200x1000` |
| 透视调参 | `scripts/perspective_tuner.py` | `uv run python scripts/perspective_tuner.py --camera 4 --width 640 --height 480` |
| 分区标注 | `scripts/polygon_zones.py` | `uv run python scripts/polygon_zones.py --start-zone 1 --image ipm_bev_zone1.png` |
| 障碍调参 | `scripts/obstacle_tuner.py` | `uv run python scripts/obstacle_tuner.py --camera 4` |
| 障碍验证 | `scripts/detect_obstacle.py` | `uv run python scripts/detect_obstacle.py --start-zone 1` |
| HSV 取色 | `scripts/hsv_picker.py` | `uv run python scripts/hsv_picker.py --image raw_images/digits_10.jpeg` |
| 双掩模对比 | `scripts/block_mask_viewer.py` | `uv run python scripts/block_mask_viewer.py --camera 0 --preset blue --logic blue` |
| HSV 滑块 | `scripts/hsv_tuner.py` | `uv run python scripts/hsv_tuner.py --camera 0` |
| 拍照采集 | `scripts/capture_photo.py` | `uv run python scripts/capture_photo.py --camera 2 --prefix digits` |
| 二维码测试 | `scripts/qr_scanner.py` | `uv run python scripts/qr_scanner.py --download-models` / `--camera 0 --show-fps` |
| 色块单测 | `scripts/color_detector.py` | `uv run python scripts/color_detector.py --camera 0 --show-mask` |
| 黑环单测 | `scripts/digit_detector.py` | `uv run python scripts/digit_detector.py --camera 0 --weight-ring 0.6` |
| 批量复核 | `scripts/review_rings.py` | `uv run python scripts/review_rings.py --input-dir raw_images --output-dir ring_review_output` |
| HDMI 看板 | `scripts/status_display.py` | `uv run python scripts/status_display.py --task-code 156+123+516+231 --pick 2 --place 1` |
| 串口屏测试 | `scripts/send_screen.py` | `uv run python scripts/send_screen.py --port /dev/ttyS3 --task 156+123+516+231 --pick 1 --place 2` |
| 串口屏烧录 | `scripts/flash_screen.py` | `uv run python scripts/flash_screen.py --port /dev/ttyS3 --file screen.tft` |

---

## 十、运行时键盘交互快捷键

当任意 OpenCV 窗口处于激活状态时（GUI 模式下生效）：

| 按键 | 功能 |
|:---:|:---|
| `ESC` | 安全退出所有摄像头线程、串口连接与程序 |
| `m` | 手动在 **物块检测 (`BLOCK`)** 与 **黑环/数字检测 (`RING`)** 模式间切换 |
| `o` | 循环切换 QR 摄像头模式：**`QR` → `OBSTACLE-Z1` → `OBSTACLE-Z2` → `QR`** |
| `r` | 手动复位二维码状态（清空当前任务码与 `0x07` 锁定，重新开启扫码） |
| `p` | 在终端打印当前帧检测到的物块/圆环/障碍物详细信息（障碍物模式下同步触发 `0x09` 上报） |
| `1` / `+` / `=` | 手动抓取计数 `+1` 并同步刷新 UI |
| `2` / `]` | 手动放置计数 `+1` 并同步刷新 UI |
| `3` / `-` / `_` | 手动抓取计数 `-1` 并同步刷新 UI |
| `4` / `[` | 手动放置计数 `-1` 并同步刷新 UI |
| `f` | 切换 HDMI 状态看板窗口的全屏 / 窗口化模式（需开启 `--hdmi`） |

---

## 十一、单元测试与常见故障排查

### 1. 运行离线单元测试

仓库 `tests/` 包含 14 个测试模块，无需连接摄像头或串口即可验证协议编解码、物块运动追踪、障碍物检测、IPM 标定、串口屏、摄像头后端、数字识别与配置解析逻辑：

```bash
uv run python -m unittest discover -s tests -v
```

### 2. 常见故障排查

| 现象 / 报错 | 常见原因 | 解决方法 |
|:---|:---|:---|
| `qt.qpa.xcb: could not connect to display` | 无显示器主机启动时未关闭 GUI 窗口 | 命令行或 `gongchuang-upper.service` 中务必传入 `--no-show-cameras` |
| `Cannot open QR/block camera` 或服务反复重启 | 用户不在 `video` 组、设备号与 `config.yaml` 不符，或 USB 相机枚举慢 | 执行 `sudo usermod -aG video $USER` 重登；核对 `ls /dev/video*` 与 `config.yaml` |
| `Permission denied: '/dev/ttyS1'` 或 `/dev/ttyS3` | 用户缺少串口读写权限 | 执行 `sudo usermod -aG dialout $USER`（部分发行版为 `uucp`）后重登或重启 |
| 开机未自启，SSH 登录后才启动 | 未开启用户级 `linger` | 执行 `sudo loginctl enable-linger $USER`，用 `loginctl show-user $USER -p Linger` 确认 `yes` |
| `systemctl --user` 报 `Failed to connect to bus` | 通过 `su` 切换用户导致缺少 `XDG_RUNTIME_DIR` | 直接用目标用户 SSH 登录执行 |
| 手动启动报串口或摄像头被占用 | 后台 `gongchuang-upper.service` 仍在运行 | 先执行 `systemctl --user stop gongchuang-upper.service` 再手动调试 |
| `Missing QR model files`（OpenCV 4.x） | 缺少 `~/.opencv/wechat_qrcode/` Caffe 模型 | 执行 `uv run python scripts/qr_scanner.py --download-models` |
