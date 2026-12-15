# 工创赛上位机脚本与模块使用指南

本文档系统讲解仓库内全部可执行脚本、标定/调参工具与 `upper_machine` 核心包模块的用途、运行前置条件、核心参数、快捷键及典型使用示例。所有独立调试与标定工具均已归档至 `scripts/` 目录，主程序入口保留在仓库根目录 `run_upper.py`。

---

## 目录

- [1. 主系统入口与配置](#1-主系统入口与配置)
  - [1.1 `run_upper.py`（主程序入口）](#11-run_upperpy主程序入口)
  - [1.2 `config.yaml`、`ipm_calibration.json`、`track_zones.yaml`](#12-configyamlipm_calibrationjsontrack_zonesyaml)
- [2. 障碍物检测、俯视标定与赛道分区工具链](#2-障碍物检测俯视标定与赛道分区工具链)
  - [2.1 `scripts/ipm_calibration.py`（IPM 逆透视标定与批量鸟瞰图工具）](#21-scriptsipm_calibrationpyipm-逆透视标定与批量鸟瞰图工具)
  - [2.2 `scripts/perspective_tuner.py`（交互式 4 点透视矩形调参工具）](#22-scriptsperspective_tunerpy交互式-4-点透视矩形调参工具)
  - [2.3 `scripts/polygon_zones.py`（鸟瞰图多边形分区标注工具）](#23-scriptspolygon_zonespy鸟瞰图多边形分区标注工具)
  - [2.4 `scripts/obstacle_tuner.py`（黑色圆柱障碍物实时二值化调参工具）](#24-scriptsobstacle_tunerpy黑色圆柱障碍物实时二值化调参工具)
  - [2.5 `scripts/detect_obstacle.py`（黑色障碍物独立检测与分区验证工具）](#25-scriptsdetect_obstaclepy黑色障碍物独立检测与分区验证工具)
- [3. 视觉识别、HSV 调参与数据采集辅助工具](#3-视觉识别hsv-调参与数据采集辅助工具)
  - [3.1 `scripts/hsv_picker.py`（像素坐标与矩形区域 HSV 交互取色器）](#31-scriptshsv_pickerpy像素坐标与矩形区域-hsv-交互取色器)
  - [3.2 `scripts/block_mask_viewer.py`（HSV 与既有物块逻辑双掩模对比工具）](#32-scriptsblock_mask_viewerpyhsv-与既有物块逻辑双掩模对比工具)
  - [3.3 `scripts/hsv_tuner.py`（HSV 颜色阈值滑块调参）](#33-scriptshsv_tunerpyhsv-颜色阈值滑块调参)
  - [3.4 `scripts/capture_photo.py`（交互式摄像头拍照采集）](#34-scriptscapture_photopy交互式摄像头拍照采集)
  - [3.5 `scripts/qr_scanner.py`（微信二维码扫描与模型下载）](#35-scriptsqr_scannerpy微信二维码扫描与模型下载)
  - [3.6 `scripts/color_detector.py`（独立 6 色圆形物块检测）](#36-scriptscolor_detectorpy独立-6-色圆形物块检测)
  - [3.7 `scripts/digit_detector.py`（独立多目标黑环+数字融合测试）](#37-scriptsdigit_detectorpy独立多目标黑环数字融合测试)
  - [3.8 `scripts/review_rings.py`（黑环与数字离线批量复核）](#38-scriptsreview_ringspy黑环与数字离线批量复核)
  - [3.9 `scripts/status_display.py`（全屏任务码与夹爪统计独立看板）](#39-scriptsstatus_displaypy全屏任务码与夹爪统计独立看板)
- [4. `upper_machine` 核心包模块一览](#4-upper_machine-核心包模块一览)
- [5. 单元测试与校验](#5-单元测试与校验)

---

## 1. 主系统入口与配置

### 1.1 `run_upper.py`（主程序入口）

- **作用**：上位机视觉系统的唯一推荐启动入口。自动把仓库根目录加入 `sys.path`，读取 `config.yaml` 默认值，并调度 `upper_machine.main.main()` 启动双摄像头采集、RDLC 串口通信、状态机与全屏状态面板。
- **支持模式**：
  - 物料摄像头：`MODE_BLOCK`（彩色物块检测） / `MODE_RING`（黑色圆环 + 数字 1/2/3 识别）。
  - QR 摄像头：`QR_CAM_MODE_QR`（12 位任务码扫描） / `QR_CAM_MODE_OBSTACLE`（黑色圆柱障碍物检测 + 分区定位）。

```bash
# 1. 标准实机启动（自动读取 config.yaml，默认显示双摄像头画面与串口屏，关闭 HDMI 状态看板 UI）
uv run python run_upper.py

# 2. 无显示屏主机无头运行（关闭双摄像头预览窗口与 HDMI UI，仅保留识别、串口与串口屏）
uv run python run_upper.py --no-show-cameras

# 3. 开启 HDMI 全屏任务状态看板 UI
uv run python run_upper.py --hdmi

# 3. 启用双启动区标定与赛道分区，支持 0x08=1/2 分别按启动区1/2映射上报 0x09 行列坐标 [row, col]
uv run python run_upper.py --calib ipm_calibration1.json --zones track_zones1.yaml --calib-2 ipm_calibration2.json --zones-2 track_zones2.yaml

# 4. 初始直接进入启动区 2 障碍物检测模式（本地无串口/无大屏调试）
uv run python run_upper.py --qr-cam-mode obstacle2 --calib-2 ipm_calibration2.json --zones-2 track_zones2.yaml --no-serial --no-screen

# 5. 单目模式（禁用 QR 摄像头，仅保留物料/圆环摄像头 + 串口）
uv run python run_upper.py --no-qr

# 6. 开启 HDMI 状态看板 UI 并使用窗口化显示
uv run python run_upper.py --hdmi --no-fullscreen

# 7. 列出系统当前可用串口并退出
uv run python run_upper.py --list-ports
```

| 参数 | 说明 |
|:---|:---|
| `--config <path>` | 指定 YAML 配置文件路径（默认 `config.yaml`） |
| `--qr-camera` / `--block-camera` | 指定 QR/障碍物摄像头与物块/圆环摄像头索引或 `/dev/video*` |
| `--no-qr` | 关闭 QR 摄像头，进入单目模式 |
| `--width` / `--height` | 摄像头采集分辨率（默认 `640x480`） |
| `--serial-port` / `--baudrate` / `--no-serial` | 串口设备、波特率（115200）或关闭串口输出 |
| `--screen-port` / `--screen-baudrate` / `--no-screen` | 淘晶驰串口屏独立串口、波特率（115200）或禁用串口屏 |
| `--mode {block,ring}` | 块摄像头初始模式（可被下位机 `0x04` 帧覆盖） |
| `--block-move-threshold` / `--block-move-window` | 物块位置变化检测位移阈值（默认 `6.0 px`）与固定时间窗（默认 `0.5 s`） |
| `--qr-cam-mode {qr,obstacle,obstacle1,obstacle2}` | QR 摄像头初始模式：`qr`(0) / `obstacle`、`obstacle1`(1) / `obstacle2`(2)，可被下位机 `0x08` 帧覆盖 |
| `--calib` / `--zones`（以及 `--calib-2` / `--zones-2`） | 启动区 1 与启动区 2 各自对应的 IPM 标定 JSON 与多边形分区 YAML |
| `--show-cameras` / `--preview` / `--no-show-cameras` / `--no-preview` | 开启或关闭双摄像头 OpenCV 预览窗口（默认开启；无显示屏主机可传 `--no-show-cameras` 关闭） |
| `--hdmi` / `--display` / `--no-display` / `--no-hdmi` | 开启或关闭 HDMI 任务状态看板 UI（默认关闭，仅保留双摄像头画面与串口屏） |
| `--no-fullscreen` | 开启 `--hdmi` 时将状态监视窗口改为 1280×720 窗口模式 |

**运行时快捷键**（激活任意 OpenCV 窗口时可用）：`ESC` 安全退出、`m` 切换 `BLOCK/RING`、`o` 循环切换 `QR -> OBSTACLE-Z1 -> OBSTACLE-Z2`、`r` 重置 QR 状态与 `0x07` 锁、`p` 打印当前帧目标、`1/2/3/4` 调计数、`f` 切换全屏。

---

### 1.2 `config.yaml`、`ipm_calibration.json`、`track_zones.yaml`

- `config.yaml`：集中配置默认摄像头号、串口设备、发送周期、物块/圆环几何阈值、黑色障碍物阈值（`obstacle:`）及默认 4 点透视矩阵（`perspective:`）。
- `ipm_calibration.json`：由 `scripts/ipm_calibration.py` 导出的 4 点单应性标定参数（含参考分辨率 `ref_width`/`ref_height`、输出 BEV 尺寸 `out_width`/`out_height` 及可选 `obstacle_overrides`）。
- `track_zones.yaml`：由 `scripts/polygon_zones.py` 在 BEV 俯视图上划分的多边形赛道区域（含顶点坐标与质心）。

---

## 2. 障碍物检测、俯视标定与赛道分区工具链

典型工作流：**标定俯视图 (`scripts/ipm_calibration.py` 或 `scripts/perspective_tuner.py`) $\rightarrow$ 划分分区 (`scripts/polygon_zones.py`) $\rightarrow$ 调试障碍物参数 (`scripts/obstacle_tuner.py`) $\rightarrow$ 离线/实机验证 (`scripts/detect_obstacle.py`) $\rightarrow$ 接入 `run_upper.py`**。

### 2.1 `scripts/ipm_calibration.py`（IPM 逆透视标定与批量鸟瞰图工具）

- **作用**：左右分屏交互式进行 4 点逆透视变换（Inverse Perspective Mapping），支持矩形/菱形 BEV 输出、自动检测赛场标定正方形、视频/图片/摄像头实时标定，以及批量目录图片生成俯视图。

```bash
# 交互启动（终端自动询问启动区 1/2，默认保存到 ipm_calibration1/2.json 与 ipm_bev_zone1/2.png）
uv run python scripts/ipm_calibration.py --camera 4

# 或通过 --start-zone 指定启动区（跳过询问）
uv run python scripts/ipm_calibration.py --start-zone 2 --image raw_images/digits_10.jpeg --dst-mode diamond --out-size 1200x1000
uv run python scripts/ipm_calibration.py --video test.mp4 --dst-mode diamond --out-size 1200x1000
uv run python scripts/ipm_calibration.py --batch "raw_images/digits_*.jpeg" --calib ipm_calibration.json --output-dir ipm_bev_output --save-compare
```

---

### 2.2 `scripts/perspective_tuner.py`（交互式 4 点透视矩形调参工具）

- **作用**：通过滑块或直接鼠标拖拽 4 个角点调整透视梯形，在终端输出 `SRC_PTS`、`DST_PTS` 与 `HOMOGRAPHY_MATRIX`，并可导出拉正后的参考图。

```bash
uv run python scripts/perspective_tuner.py --image raw_images/digits_10.jpeg --save perspective_output/warped.png
uv run python scripts/perspective_tuner.py --camera 4 --width 640 --height 480
uv run python scripts/perspective_tuner.py --image raw_images/digits_10.jpeg --no-gui --save perspective_output/warped.png
```

**快捷键**：`s` 保存输出图、`a` 另存为、`p` 打印矩阵与角点坐标、`r` 重置角点、`ESC`/`q` 退出。

---

### 2.3 `scripts/polygon_zones.py`（鸟瞰图多边形分区标注工具）

- **作用**：在生成的 BEV 俯视图上鼠标左键点击绘制任意多边形赛道分区，支持重命名、撤销、删除与导出标准 YAML（如 `track_zones.yaml`）。

```bash
# 交互启动（终端自动询问启动区 1/2，默认保存到 track_zones1.yaml / track_zones2.yaml）
uv run python scripts/polygon_zones.py
uv run python scripts/polygon_zones.py --start-zone 2 --image ipm_bev_zone2.png
uv run python scripts/polygon_zones.py --image ipm_bev_output/01_uploaded_media_11_1796544038967_bev.jpg --output track_zones1.yaml
```

**常用操作**：左键添加顶点（靠近起点闭合）、右键/`z` 撤销顶点、`Enter`/`Space` 闭合当前多边形、`n` 重命名最近分区、`d` 删除最近分区、`s` 保存 YAML、`p` 终端打印 YAML、`ESC`/`q` 退出。

---

### 2.4 `scripts/obstacle_tuner.py`（黑色圆柱障碍物实时二值化调参工具）

- **作用**：提供 HSV `V_max` / `S_max`、ROI 屏蔽边界、形态学开闭核、最小面积、高宽比、核心填充度等实时滑块，辅助确定 `config.yaml` 中 `obstacle:` 区块参数。

```bash
uv run python scripts/obstacle_tuner.py --camera 4
uv run python scripts/obstacle_tuner.py --image raw_images/digits_74.jpeg
uv run python scripts/obstacle_tuner.py --image raw_images/digits_74.jpeg --no-gui
```

**快捷键**：`p` 打印当前检测框尺寸与阈值建议、`f` 切换 180° 翻转、`ESC`/`q` 退出。

---

### 2.5 `scripts/detect_obstacle.py`（黑色障碍物独立检测与分区验证工具）

- **作用**：直接复用 `upper_machine.obstacle` 与 `config.yaml`，支持摄像头、视频文件、单张图片、通配符批量图片测试，支持叠加 BEV 俯视投影、多边形分区判定与导出对比视频/复核图，并可选连接串口以 `[0x09, row, col]` 上报障碍物所在 5×5 矩阵行列坐标。

```bash
uv run python scripts/detect_obstacle.py
uv run python scripts/detect_obstacle.py --glob "raw_images/digits_*.jpeg" --no-gui
uv run python scripts/detect_obstacle.py --image raw_images/digits_74.jpeg --calib ipm_calibration.json --zones track_zones.yaml --topdown
```

---

## 3. 视觉识别、HSV 调参与数据采集辅助工具

### 3.1 `scripts/hsv_picker.py`（像素坐标与矩形区域 HSV 交互取色器）

- **作用**：输入一张静态图片后，随鼠标移动在**画面左上角**半透明面板实时显示当前像素点坐标 `(x, y)`、OpenCV `HSV (H:0..179, S/V:0..255)`、`BGR` 值与颜色小块预览，并在鼠标位置绘制不遮挡中心像素的十字准星。同时支持按 `r` 键框选矩形 ROI 区域，在终端直接统计输出该区域内 HSV 的**最小值、最大值与平均值**，可直接复制给 `scripts/block_mask_viewer.py` 使用。

```bash
# 1. 打开指定图片交互查看像素 HSV
uv run python scripts/hsv_picker.py --image raw_images/digits_10.jpeg

# 2. 简写位置参数并限制初始最大窗口尺寸
uv run python scripts/hsv_picker.py raw_images/digits_10.jpeg --max-width 1280 --max-height 800
```

| 参数 / 交互方式 | 说明 |
|:---|:---|
| `image` / `-i, --image` | 输入图片路径（位置参数或选项二选一） |
| `--max-width` / `--max-height` | 初始显示窗口最大宽高（默认 `1280` / `800`，缩放不影响真实像素坐标采样） |
| **鼠标移动** | 实时更新左上角 `Pos: (x, y)`、`HSV: (H, S, V)`、`BGR: (B, G, R)` 与色块 |
| **鼠标左键点击** | 固定显示该点并在终端打印像素坐标、HSV 与建议 `--lower / --upper` 区间 |
| **`r` 键** | 进入矩形 ROI 框选模式（再按一次取消）；左键拖拽松开后终端输出 `HSV Min / Max / Mean` 及可用范围参数 |
| **`Space` / `c` / `ESC`·`q`** | `Space` 冻结/解冻当前指针坐标；`c` 清除固定点与 ROI 框；`ESC` 或 `q` 退出 |

---

### 3.2 `scripts/block_mask_viewer.py`（HSV 与既有物块逻辑双掩模对比工具）

- **作用**：接收自定义 HSV 阈值参数（或基于 `upper_machine.config.COLOR_HSV` 预设微调），调用 `upper_machine.detection.extract_block_masks_with_hsv`，同步生成并对比两张二值掩模（支持**静态图片**与**实时摄像头**）：
  1. **纯 HSV 掩模（`hsv_mask`）**：仅执行 `cv2.inRange`（可选叠加第二段 `--lower2/--upper2`）得到的原始像素级二值掩模；
  2. **HSV + `upper_machine` 既有逻辑掩模（`logic_mask`）**：在同组 HSV 基础上完整执行 `clean_mask`（5×5 椭圆开闭运算）、`standard`/`blue`/`black` 分支的面积/半径/长宽比/填充度/圆度/实心度/核心亮度及黑色底盘 `BLACK_VEHICLE_CUTOFF_Y` 校验，仅保留通过筛选的物块轮廓并填充输出二值掩模。

```bash
# 1. 静态图片：传入自定义 HSV 上下界，弹窗对比 2x2 视图
uv run python scripts/block_mask_viewer.py --image raw_images/digits_10.jpeg --lower 17,75,70 --upper 38,255,255

# 2. 静态图片：按单分量指定并无界面导出两张 0/255 二值掩模及对比图
uv run python scripts/block_mask_viewer.py -i raw_images/digits_10.jpeg \
    --h-min 46 --h-max 78 --s-min 100 --s-max 255 --v-min 35 --v-max 255 \
    --save-dir mask_output --no-gui

# 3. 实时摄像头：指定设备号或默认沿用 config.yaml 中的 camera.block_camera
uv run python scripts/block_mask_viewer.py --camera 0 --lower 17,75,70 --upper 38,255,255
uv run python scripts/block_mask_viewer.py --preset blue --logic blue
uv run python scripts/block_mask_viewer.py --camera /dev/video0 --preset black --v-max 65 --flip-h
```

| 参数 | 说明 |
|:---|:---|
| `-i, --image` / `-c, --camera` | 输入静态图片路径，或摄像头索引/设备节点（两者均不传时读取 `config.yaml` 的 `camera.block_camera`） |
| `--width` / `--height` / `--flip-h` / `--flip-v` | 摄像头采集分辨率与水平/垂直翻转开关（默认读取 `config.yaml`） |
| `--lower` / `--upper` / `--lower2` / `--upper2` | 主/副段 HSV 阈值三元组（支持 `17,75,70`、`17 75 70` 等格式） |
| `--h-min` / `--h-max` / `--s-min` / `--s-max` / `--v-min` / `--v-max` | 单分量覆盖参数（可单独使用或覆盖 `--lower/--upper` 与 `--preset`） |
| `--preset {red,yellow,green,blue,sky-blue,black}` | 从 `upper_machine.config.COLOR_HSV` 加载预设区间 |
| `--logic {auto,standard,blue,black}` | 选择 `upper_machine` 物块筛选逻辑分支（`auto` 会随 `black`/`blue` 预设自动切换） |
| `--min-radius` / `--max-radius` / `--min-fill` / `--min-circularity` / `--min-aspect` | 覆盖 `config.yaml` 中 `block:` 的几何筛选阈值 |
| `--kernel` / `--no-cutoff` / `--max-cy` / `--target-colors` | 形态学核大小、禁用黑色底盘截断、`cy` 上限覆盖与蓝色任务码先验（如 `1,3,5`） |
| `--save-dir` / `--save-hsv` / `--save-logic` / `--save-compare` | 导出纯 HSV 掩模、逻辑掩模及 2×2 对比图 PNG |
| `--no-gui` / `--separate-windows` / `--print-interval` | 无头导出模式、额外单独弹出掩模窗口、摄像头模式定时日志周期（秒） |

**运行时快捷键**：`Space` 暂停/恢复摄像头画面、`s` 保存当前帧掩模与对比图到 `--save-dir`（默认 `mask_output/`）、`p` 立即打印像素统计与检测结果、`q`/`ESC` 退出。

---

### 3.3 `scripts/hsv_tuner.py`（HSV 颜色阈值滑块调参）

- **作用**：在摄像头或静态图片上弹出 `H_min/H_max/S_min/S_max/V_min/V_max` 与形态学滑块，实时预览掩码与分割效果，按 `p` 在终端打印当前 Numpy 阈值数组。

```bash
uv run python scripts/hsv_tuner.py --camera 2
uv run python scripts/hsv_tuner.py --image raw_images/digits_74.jpeg
```

---

### 3.4 `scripts/capture_photo.py`（交互式摄像头拍照采集）

- **作用**：打开指定摄像头实时预览，按 `SPACE` 或 `s` 按自增序号保存照片，用于采集赛场数据集。

```bash
uv run python scripts/capture_photo.py --camera 0 --prefix digits --output-dir raw_images
uv run python scripts/capture_photo.py --camera /dev/video20 --width 1280 --height 720 --flip-v
```

**快捷键**：`SPACE`/`s` 拍照保存、`c` 切换摄像头、`f` 全屏切换、`q`/`ESC` 退出。

---

### 3.5 `scripts/qr_scanner.py`（微信二维码扫描与模型下载）

- **作用**：独立测试 WeChatQRCode 二维码识别；首次在新环境缺乏 OpenCV Caffe 模型时，可先用 `--download-models` 下载 4 个模型文件到 `~/.opencv/wechat_qrcode/`。

```bash
uv run python scripts/qr_scanner.py --download-models
uv run python scripts/qr_scanner.py --camera 0 --width 1280 --height 720 --show-fps
```

---

### 3.6 `scripts/color_detector.py`（独立 6 色圆形物块检测）

- **作用**：独立于主状态机的轻量级 6 色圆形物块检测测试工具，支持开启掩码调试窗口。

```bash
uv run python scripts/color_detector.py --camera 0 --min-radius 20 --max-radius 200 --show-mask
```

---

### 3.7 `scripts/digit_detector.py`（独立多目标黑环+数字融合测试）

- **作用**：独立调试最多 3 个黑色圆环与内部数字（1/2/3）的加权融合中心坐标，并打印或发送模拟 RDLC `0x02` 帧数据。

```bash
uv run python scripts/digit_detector.py --camera 0 --weight-ring 0.6
uv run python scripts/digit_detector.py --camera 0 --serial-port /dev/ttyUSB0
```

---

### 3.8 `scripts/review_rings.py`（黑环与数字离线批量复核）

- **作用**：批量读取 `raw_images/` 下的测试照片，运行 `upper_machine.detection.detect_rings`，将标注结果输出到 `ring_review_output/` 并汇总耗时。

```bash
python scripts/review_rings.py --input-dir raw_images --output-dir ring_review_output --conf 0.55 --ring-param2 0.70
```

---

### 3.9 `scripts/status_display.py`（全屏任务码与夹爪统计独立看板）

- **作用**：单独启动或联调测试 `TaskDisplay` 3 行大屏状态监视面板（12 位 4 组任务码 + 抓取/放置统计）。

```bash
uv run python scripts/status_display.py --task-code 156+123+516+231 --pick 2 --place 1
uv run python scripts/status_display.py --waiting --no-fullscreen --width 1024 --height 600
```

**快捷键**：`f` 切换全屏、`t` 循环演示不同任务码、`1`/`3` 增减抓取计数、`2`/`4` 增减放置计数、`q`/`ESC` 退出。

---

## 4. `upper_machine` 核心包模块一览

所有模块均已补充完整中文函数说明、代码块/变量注释及使用示例：

| 模块路径 | 核心职责 | 关键导出符号 |
|:---|:---|:---|
| `upper_machine/main.py` | 命令行与 YAML 解析 + 双目状态机主循环 | `main`, `build_parser`, `parse_camera_src` |
| `upper_machine/camera.py` | 后台守护线程非阻塞抓帧（消除帧积压延迟） | `ThreadedCamera` |
| `upper_machine/config.py` | 颜色 ID 映射、HSV 阈值表与核心数据类 | `COLOR_MAP`, `COLOR_HSV`, `BlockInfo`, `RingInfo`, `TaskCode` |
| `upper_machine/detection.py` | 彩色物块检测（含深蓝/天蓝二级判别）、双掩模提取与黑环检测 | `detect_blocks`, `extract_block_masks_with_hsv`, `detect_rings`, `clean_mask`, `dedup_blocks` |
| `upper_machine/digit.py` | 数字 1/2/3 模板+拓扑识别与全局无冲突分配 | `DigitClassifier`, `extract_digit_scores_from_ring`, `match_rings_to_digits`, `deskew_and_crop` |
| `upper_machine/obstacle.py` | 黑色圆柱障碍物检测、IPM 单应性矩阵、分区匹配与绘制 | `ObstacleDetectorConfig`, `ZonePolygon`, `detect_black_obstacles`, `build_homography_from_ipm_json`, `load_zones_from_yaml`, `locate_point_in_zones`, `draw_obstacles`, `draw_topdown_zones` |
| `upper_machine/qr_code.py` | WeChat QR 初始化与 12 位任务码格式校验 | `init_qr_detector`, `parse_task_code` |
| `upper_machine/serial_comm.py` | 应用层 0x01~0x09 协议打包、事件解析与 `0x07` 配额锁 | `SerialSender`, `SerialRxEvents`, `TaskRxLimiter` |
| `upper_machine/comm/codec.py` | RDLC 二进制流式帧编码与状态机解码器 | `RdlcCodec` |
| `upper_machine/comm/crc.py` | CRC-16/Modbus 校验实现 | `crc16_modbus` |
| `upper_machine/comm/frame.py` | 不可变 RDLC 帧结构 | `RdlcFrame` |
| `upper_machine/comm/transport.py` | 基于 `pyserial` 的异步读线程串口传输层 | `SerialTransport` |
| `upper_machine/comm/rdlc_link.py` | 串口传输与 RDLC 解码器组合链路 | `RdlcSerialLink` |
| `upper_machine/comm/config.py` | 串口与 RDLC 节点配置数据类 | `SerialConfig` |
| `upper_machine/comm/constants.py` | 帧头/帧尾/转义字节/默认波特率常量 | `FRAME_HEAD`, `FRAME_TAIL`, `DEFAULT_BAUDRATE` |
| `upper_machine/comm/errors.py` | RDLC 编解码与串口传输异常类 | `RdlcError`, `RdlcEncodeError`, `RdlcDecodeError`, `SerialTransportError` |
| `upper_machine/display.py` | OpenCV 原视画面叠加标注绘制 | `draw_blocks`, `draw_rings`, `draw_task_code`, `draw_status` |
| `upper_machine/status_display.py` | 3 行全屏任务码与夹爪统计看板（PIL 渲染中文字体） | `TaskDisplay`, `detect_screen_resolution`, `find_chinese_font` |
| `upper_machine/yaml_config.py` | 轻量 YAML 解析器（无 PyYAML 时零依赖降级） | `load_yaml_file`, `parse_yaml_text` |

---

## 5. 单元测试与校验

运行仓库全部单元测试（无需摄像头或串口硬件即可在 1 秒内完成校验）：

```bash
uv run python -m unittest discover -s tests -v
```
