// 工创赛上位机脚本与模块使用指南
// 编译：typst compile docs/scripts_guide.typ docs/scripts_guide.pdf
#set page(
  paper: "a4",
  margin: (top: 2.2cm, bottom: 2.0cm, x: 1.9cm),
  numbering: "- 1 -",
  header: context {
    let p = counter(page).get().first()
    if p > 1 {
      set text(font: "Noto Sans CJK SC", size: 8.5pt, fill: luma(110), cjk-latin-spacing: none)
      [工创赛上位机脚本与模块使用指南 #h(1fr) GongChuang Upper Machine]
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
#set par(justify: false, leading: 0.9em, spacing: 0.75em)
#set heading(numbering: "1.1")
#show heading: it => {
  set text(font: "Noto Sans CJK SC", weight: "bold", cjk-latin-spacing: none)
  let size = if it.level == 1 { 15pt } else if it.level == 2 { 12.2pt } else { 10.8pt }
  let above = if it.level == 1 { 1.3em } else if it.level == 2 { 1.0em } else { 0.8em }
  let below = if it.level == 1 { 0.65em } else if it.level == 2 { 0.5em } else { 0.4em }
  block(sticky: true, above: above, below: below)[#text(size: size)[#it]]
}
#show raw.where(block: false): set text(
  font: ("DejaVu Sans Mono", "Noto Sans CJK SC"),
  size: 0.95em,
  fill: rgb("#1a4971"),
  cjk-latin-spacing: none,
)
#show raw.where(block: true): set text(
  font: ("DejaVu Sans Mono", "Noto Sans Mono CJK SC"),
  size: 8.4pt,
)
#show raw.where(block: true): it => block(
  fill: luma(246),
  stroke: 0.5pt + luma(205),
  inset: 8.5pt,
  radius: 3pt,
  width: 100%,
  breakable: false,
  it,
)
#show table: set text(size: 9.2pt)
#show table: set par(leading: 0.6em, spacing: 0.4em)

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

#let tip(title, body) = block(
  fill: rgb("#ecf7ee"),
  stroke: 1pt + rgb("#7ec98f"),
  radius: 4pt,
  inset: 9pt,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: rgb("#1e7a37"))[#title]
  #v(0.25em)
  #body
]

// ── 封面 ──────────────────────────────────────────────────────────────
#page(header: none)[
  #v(3.0cm)
  #align(center)[
    #text(24pt, weight: "bold")[工创赛上位机脚本与模块使用指南]
    #v(0.6em)
    #text(13pt, fill: luma(75))[主程序入口、障碍物与IPM标定链、HSV取色与双掩模验证工具及核心包说明]
    #v(2.0em)
    #text(10.5pt)[
      运行环境：Python 3.10+ · OpenCV · uv \
      主程序入口：`run_upper.py` · 工具目录：`scripts/` · 核心包：`upper_machine/`
    ]
    #v(2.2em)
    #note("本次新增与目录整理说明")[
      仓库已将全部独立调试、标定与可视化工具归档至`scripts/`目录；主程序入口`run_upper.py`保留在仓库根目录。本文档同步补充了新增工具`scripts/hsv_picker.py`（支持鼠标取色与`r`键矩形ROI统计HSV最小/最大/均值）及`scripts/block_mask_viewer.py`（支持静态图片与实时摄像头，输出纯HSV二值掩模及HSV+`upper_machine`物块识别逻辑掩模）的完整用法。
    ]
  ]
  #v(1fr)
  #align(center)[
    #text(9pt, fill: luma(120))[对应Markdown文档见`docs/scripts_guide.md`]
  ]
]

#outline(title: [目录], depth: 2, indent: 1.4em)
#pagebreak()

= 主系统入口与配置

== `run_upper.py`（主程序入口）

上位机视觉与通信系统的唯一推荐启动入口。自动把仓库根目录加入`sys.path`，读取`config.yaml`默认值，并调度`upper_machine.main.main()`启动双摄像头采集、RDLC串口通信、状态机与全屏状态面板。

- 物料摄像头：`MODE_BLOCK`（彩色物块检测）/`MODE_RING`（黑色圆环+数字1/2/3识别）。
- QR摄像头：`QR_CAM_MODE_QR`（0：12位任务码扫描）/`QR_CAM_MODE_OBSTACLE_1`（1：启动区1黑色障碍物+分区）/`QR_CAM_MODE_OBSTACLE_2`（2：启动区2黑色障碍物+分区）。

```bash
# 1. 标准实机启动（自动读取 config.yaml，默认开启双摄像头预览与串口屏，关闭 HDMI 看板）
uv run python run_upper.py

# 2. 无显示屏主机无头运行（关闭双摄预览与 HDMI UI，仅保留视觉识别、串口与串口屏）
uv run python run_upper.py --no-show-cameras

# 3. 启用双启动区 IPM 标定与赛道分区，支持 0x08=1/2 分别按启动区1/2映射上报 0x09 行列坐标 [row, col]
uv run python run_upper.py --calib ipm_calibration1.json --zones track_zones1.yaml --calib-2 ipm_calibration2.json --zones-2 track_zones2.yaml

# 4. 初始直接进入启动区 2 障碍物检测模式（本地无串口/无大屏调试）
uv run python run_upper.py --qr-cam-mode obstacle2 --calib-2 ipm_calibration2.json --zones-2 track_zones2.yaml --no-serial --no-screen

# 5. 单目模式（禁用 QR 摄像头，仅保留物料/圆环摄像头 + 串口）
uv run python run_upper.py --no-qr

# 6. 开启 HDMI 全屏/窗口化状态监控 UI 或列出可用串口
uv run python run_upper.py --hdmi
uv run python run_upper.py --hdmi --no-fullscreen
uv run python run_upper.py --list-ports
```

#table(
  columns: (4.8cm, 1fr),
  align: (col, row) => if row == 0 { center + horizon } else { left + horizon },
  fill: (_, row) => if row == 0 { luma(235) } else { none },
  table.header[*参数*][*说明*],
  [`--config <path>`], [指定YAML配置文件路径（默认`config.yaml`）],
  [`--qr-camera` / `--block-camera`], [指定QR/障碍物摄像头与物块/圆环摄像头索引或`/dev/video*`],
  [`--no-qr`], [关闭QR摄像头，进入单目模式],
  [`--width` / `--height`], [摄像头采集分辨率（默认`640x480`）],
  [`--serial-port` / `--baudrate` / `--no-serial`], [串口设备、波特率（115200）或关闭串口输出],
  [`--screen-port` / `--screen-baudrate` / `--no-screen`], [淘晶驰串口屏独立串口（默认`/dev/ttyS3 @ 115200`）或禁用串口屏],
  [`--mode {block,ring}`], [块摄像头初始模式（可被下位机`0x04`帧覆盖）],
  [`--block-move-threshold` / `--block-move-window`], [物块位置变化检测位移阈值（默认`6.0 px`）与固定时间窗（默认`0.5 s`）],
  [`--qr-cam-mode`], [QR摄像头初始模式：`qr`(0)/`obstacle`·`obstacle1`(1)/`obstacle2`(2)，可被`0x08`帧覆盖],
  [`--calib` / `--zones` 及 `--calib-2` / `--zones-2`], [启动区1与启动区2各自对应的IPM标定JSON与多边形分区YAML],
  [`--show-cameras` / `--no-show-cameras`], [开启或关闭双摄像头OpenCV预览窗口（默认开启；无屏主机传`--no-show-cameras`关闭）],
  [`--hdmi` / `--no-display` / `--no-fullscreen`], [开启或关闭HDMI状态监视看板（默认关闭），或改为1280×720窗口模式],
)

*运行时快捷键*（激活任意OpenCV窗口时可用）：`ESC`安全退出、`m`切换`BLOCK/RING`、`o`循环切换`QR` $arrow.r$ `OBSTACLE-Z1` $arrow.r$ `OBSTACLE-Z2`、`r`重置QR状态与`0x07`锁、`p`打印当前帧目标、`1`/`2`/`3`/`4`调计数、`f`切换全屏。

== 核心配置文件说明

- `config.yaml`：集中配置默认摄像头号、串口设备、串口屏、双启动区路径（`start_zones`）、物块/圆环几何阈值、黑色障碍物阈值（`obstacle:`）及默认4点透视矩阵（`perspective:`）。
- `ipm_calibration1.json` / `ipm_calibration2.json`：由`scripts/ipm_calibration.py`导出的双启动区4点单应性标定参数（含参考分辨率、输出BEV尺寸及可选`obstacle_overrides`）。
- `track_zones1.yaml` / `track_zones2.yaml`：由`scripts/polygon_zones.py`在BEV俯视图上划分的双启动区多边形赛道区域（含顶点坐标与质心）。

= 障碍物检测、俯视标定与赛道分区工具链

典型工作流：`scripts/ipm_calibration.py`或`scripts/perspective_tuner.py`标定俯视图 $arrow.r$ `scripts/polygon_zones.py`划分分区 $arrow.r$ `scripts/obstacle_tuner.py`调试障碍物参数 $arrow.r$ `scripts/detect_obstacle.py`离线/实机验证 $arrow.r$ 接入`run_upper.py`。

== `scripts/ipm_calibration.py`（IPM逆透视标定与批量鸟瞰图工具）

左右分屏交互式进行4点逆透视变换，支持矩形/菱形BEV输出、自动检测赛场标定正方形、视频/图片/摄像头实时标定及批量生成俯视图。

```bash
# 交互启动（终端自动询问启动区 1/2，默认保存到 ipm_calibration1/2.json 与 ipm_bev_zone1/2.png）
uv run python scripts/ipm_calibration.py --camera 4

# 或通过 --start-zone 指定启动区（跳过询问）
uv run python scripts/ipm_calibration.py --start-zone 2 --image raw_images/digits_10.jpeg --dst-mode diamond --out-size 1200x1000
uv run python scripts/ipm_calibration.py --video test.mp4 --dst-mode diamond --out-size 1200x1000
uv run python scripts/ipm_calibration.py --batch "raw_images/digits_*.jpeg" --calib ipm_calibration.json --output-dir ipm_bev_output --save-compare
```

== `scripts/perspective_tuner.py`（交互式4点透视矩形调参工具）

通过滑块或直接鼠标拖拽4个角点调整透视梯形，终端输出`SRC_PTS`、`DST_PTS`与`HOMOGRAPHY_MATRIX`，可导出拉正参考图。快捷键：`s`保存、`a`另存、`p`打印矩阵、`r`重置、`ESC`/`q`退出。

```bash
uv run python scripts/perspective_tuner.py --image raw_images/digits_10.jpeg --save perspective_output/warped.png
uv run python scripts/perspective_tuner.py --camera 4 --width 640 --height 480
uv run python scripts/perspective_tuner.py --image raw_images/digits_10.jpeg --no-gui --save perspective_output/warped.png
```

== `scripts/polygon_zones.py`（鸟瞰图多边形分区标注工具）

在BEV俯视图上鼠标左键点击绘制任意多边形赛道分区，支持重命名、撤销、删除与导出标准YAML。常用操作：左键加点、右键/`z`撤销、`Enter`/`Space`闭合、`n`重命名、`d`删除、`s`保存、`p`打印、`ESC`/`q`退出。

```bash
# 交互启动（终端自动询问启动区 1/2，默认保存到 track_zones1.yaml / track_zones2.yaml）
uv run python scripts/polygon_zones.py
uv run python scripts/polygon_zones.py --start-zone 2 --image ipm_bev_zone2.png
uv run python scripts/polygon_zones.py --image ipm_bev_output/01_uploaded_media_11_1796544038967_bev.jpg --output track_zones1.yaml
```

== `scripts/obstacle_tuner.py`（黑色圆柱障碍物实时二值化调参工具）

提供HSV `V_max`/`S_max`、ROI屏蔽边界、形态学核、最小面积、高宽比与核心填充度实时滑块，辅助标定`config.yaml`的`obstacle:`参数。快捷键：`p`打印阈值与尺寸范围、`f`切换180°翻转、`ESC`/`q`退出。

```bash
uv run python scripts/obstacle_tuner.py --camera 4
uv run python scripts/obstacle_tuner.py --image raw_images/digits_74.jpeg
uv run python scripts/obstacle_tuner.py --image raw_images/digits_74.jpeg --no-gui
```

== `scripts/detect_obstacle.py`（黑色障碍物独立检测与分区验证工具）

复用`upper_machine.obstacle`与`config.yaml`，支持摄像头、视频、单图及批量图片测试，叠加BEV俯视投影与多边形分区判定，并可选串口以`[0x09, row, col]`上报障碍物所在5×5地图行列坐标。

```bash
uv run python scripts/detect_obstacle.py
uv run python scripts/detect_obstacle.py --start-zone 1 --topdown
uv run python scripts/detect_obstacle.py --glob "raw_images/digits_*.jpeg" --no-gui
uv run python scripts/detect_obstacle.py --image raw_images/digits_74.jpeg --calib ipm_calibration1.json --zones track_zones1.yaml --topdown
```

= 视觉识别、HSV调参与数据采集辅助工具

== `scripts/hsv_picker.py`（像素坐标与矩形区域HSV交互取色器）

输入一张静态图片后，随鼠标移动在*画面左上角*半透明信息面板实时显示当前像素点坐标`(x, y)`、OpenCV色彩空间`HSV`（`H`范围0..179，`S`/`V`范围0..255）、`BGR`值与实时色块预览，并在指针处绘制不遮挡中心像素的十字准星。

按下*`r`*键可进入矩形ROI框选模式，用鼠标左键拖拽框选目标区域并松开后，终端会立即统计输出该矩形区域内HSV的*最小值、最大值与平均值*，同时给出可直接复制给`scripts/block_mask_viewer.py`使用的`--lower`与`--upper`参数。

```bash
# 1. 打开指定图片交互查看像素 HSV 与矩形 ROI 统计
uv run python scripts/hsv_picker.py --image raw_images/digits_10.jpeg

# 2. 使用位置参数并设置初始窗口最大宽高
uv run python scripts/hsv_picker.py raw_images/digits_10.jpeg --max-width 1280 --max-height 800
```

#table(
  columns: (3.8cm, 1fr),
  align: (col, row) => if row == 0 { center + horizon } else { left + horizon },
  fill: (_, row) => if row == 0 { luma(235) } else { none },
  table.header[*参数 / 操作*][*说明*],
  [`image` / `-i, --image`], [输入图片路径（位置参数或`-i/--image`二选一）],
  [`--max-width` / `--max-height`], [窗口初始最大宽高（默认1280×800，缩放不影响原始像素采样坐标）],
  [鼠标移动], [在图片左上角实时刷新`Pos: (x, y)`、`HSV: (H, S, V)`、`BGR: (B, G, R)`与颜色预览块],
  [鼠标左键点击], [在面板固定该点并在终端打印像素坐标、HSV及建议的`--lower / --upper`区间],
  [`r`键（ROI选区）], [进入矩形选区模式（再按一次取消）；左键拖拽并松开后在终端输出该区域HSV的最小值、最大值和平均值],
  [`Space` / `c` / `q`·`ESC`], [`Space`冻结或解冻当前指针位置；`c`清除固定点与ROI选区；`q`或`ESC`退出],
)

#tip("典型取色与掩模联调流程")[
  先用`scripts/hsv_picker.py`对目标物块按`r`框选区域，获取终端输出的`HSV Min`、`HSV Max`与`HSV Mean`，再直接复制输出的`--lower ... --upper ...`参数传入`scripts/block_mask_viewer.py`，即可立即验证该HSV区间在纯阈值与`upper_machine`物块逻辑下的二值化掩模效果。
]

== `scripts/block_mask_viewer.py`（HSV与既有物块逻辑双掩模对比工具）

接收传入的HSV阈值参数（或基于`upper_machine.config.COLOR_HSV`预设微调），调用`upper_machine.detection.extract_block_masks_with_hsv`，同步生成、可视化对比并可选导出两张二值掩模（支持*静态图片*与*实时摄像头*）：

+ *纯HSV二值掩模（`hsv_mask`）*：仅根据传入HSV上下界执行`cv2.inRange`（支持可选第二段`--lower2/--upper2`取并集）得到的像素级二值掩模。
+ *HSV+`upper_machine`既有逻辑掩模（`logic_mask`）*：在同组HSV阈值基础上完整复用`upper_machine`既有物块识别逻辑——包含`clean_mask`（5×5椭圆开闭运算）、`standard`/`blue`/`black`分支的面积/半径/长宽比/填充度/圆度/多边形实心度/核心亮度校验以及黑色底盘`BLACK_VEHICLE_CUTOFF_Y`截断，仅将通过筛选的有效物块轮廓填充为白色（255）输出二值掩模。

```bash
# 1. 静态图片：传入自定义 HSV 上下界并弹出 2x2 对比窗口
uv run python scripts/block_mask_viewer.py --image raw_images/digits_10.jpeg --lower 17,75,70 --upper 38,255,255

# 2. 静态图片：使用单分量阈值并无界面直接导出两张 0/255 二值掩模及对比图
uv run python scripts/block_mask_viewer.py -i raw_images/digits_10.jpeg \
    --h-min 46 --h-max 78 --s-min 100 --s-max 255 --v-min 35 --v-max 255 \
    --save-dir mask_output --no-gui

# 3. 实时摄像头：指定摄像头索引/设备节点，或省略 --image 默认沿用 config.yaml 的 block_camera
uv run python scripts/block_mask_viewer.py --camera 0 --lower 17,75,70 --upper 38,255,255
uv run python scripts/block_mask_viewer.py --preset blue --logic blue
uv run python scripts/block_mask_viewer.py --camera /dev/video0 \
    --preset black --v-max 65 --flip-h
```

#table(
  columns: (4.8cm, 1fr),
  align: (col, row) => if row == 0 { center + horizon } else { left + horizon },
  fill: (_, row) => if row == 0 { luma(235) } else { none },
  table.header[*参数 / 按键*][*说明*],
  [`-i, --image` / `-c, --camera`], [静态图片路径，或摄像头索引/设备路径；两者均未传时默认读取`config.yaml`的`camera.block_camera`],
  [`--width` / `--height` / `--flip-h` / `--flip-v`], [实时摄像头采集分辨率与水平/垂直翻转开关（默认读取`config.yaml`）],
  [`--lower` / `--upper` / `--lower2` / `--upper2`], [主/副段HSV阈值三元组（支持`17,75,70`、`17 75 70`等格式）],
  [`--h-min`..`--v-max`], [单分量覆盖参数（可单独传入或覆盖`--lower/--upper`与`--preset`）],
  [`--preset`], [从`COLOR_HSV`加载预设（`red`/`yellow`/`green`/`blue`/`sky-blue`/`black`）],
  [`--logic {auto,standard,blue,black}`], [指定`upper_machine`物块筛选分支；`auto`随`black`/`blue`预设自动切换],
  [`--min-radius` / `--max-radius` / `--min-fill` / `--min-circularity` / `--min-aspect`], [覆盖`config.yaml`中`block:`段的几何筛选阈值],
  [`--kernel` / `--no-cutoff` / `--max-cy` / `--target-colors`], [形态学核尺寸、禁用黑色底盘截断、`cy`上限覆盖与蓝色任务码先验（如`1,3,5`）],
  [`--save-dir` / `--save-hsv` / `--save-logic` / `--save-compare`], [导出纯HSV掩模、逻辑掩模及2×2对比图PNG],
  [`--no-gui` / `--separate-windows` / `--print-interval`], [无头模式运行、额外弹出单独掩模窗口、摄像头模式定时打印间隔（秒）],
  [快捷键`Space` / `s` / `p` / `q`·`ESC`], [`Space`暂停/继续实时画面；`s`保存当前帧双掩模与对比图；`p`打印统计；`q`/`ESC`退出],
)

== 其他辅助与测试脚本

- `scripts/hsv_tuner.py`：在摄像头或静态图片上弹出HSV与形态学滑块实时调参，按`p`打印Numpy阈值数组（`uv run python scripts/hsv_tuner.py --camera 2`）。
- `scripts/capture_photo.py`：交互式摄像头拍照采集数据集，`SPACE`/`s`拍照，`c`切换摄像头（`uv run python scripts/capture_photo.py --camera 0 --prefix digits`）。
- `scripts/qr_scanner.py`：独立测试WeChatQRCode二维码识别及模型下载（`--download-models`）。
- `scripts/color_detector.py`：独立6色圆形物块检测轻量工具（`--show-mask`开启掩模窗口）。
- `scripts/digit_detector.py`：独立多目标黑环+数字（1/2/3）加权融合测试与模拟串口帧输出。
- `scripts/review_rings.py`：批量读取`raw_images/`测试图运行`detect_rings`并导出复核标注图到`ring_review_output/`。
- `scripts/status_display.py`：全屏任务码与夹爪统计独立看板测试（`--task-code`、`--waiting`、`--no-fullscreen`）。

= `upper_machine`核心包模块一览与单元测试

#table(
  columns: (4.4cm, 5.8cm, 1fr),
  align: (col, row) => if row == 0 { center + horizon } else { left + horizon },
  fill: (_, row) => if row == 0 { luma(235) } else { none },
  table.header[*模块路径*][*核心职责*][*关键导出符号*],
  [`upper_machine/main.py`], [命令行与YAML解析+双目状态机主循环], [`main`, `build_parser`, `parse_camera_src`],
  [`upper_machine/camera.py`], [后台守护线程非阻塞抓帧], [`ThreadedCamera`],
  [`upper_machine/config.py`], [颜色映射、HSV阈值表与核心数据类], [`COLOR_MAP`, `COLOR_HSV`, `BlockInfo`, `RingInfo`, `TaskCode`],
  [`upper_machine/detection.py`], [物块检测、自定义HSV双掩模提取与黑环检测], [`detect_blocks`, `extract_block_masks_with_hsv`, `detect_rings`, `clean_mask`],
  [`upper_machine/digit.py`], [数字1/2/3分类与全局无冲突匹配], [`DigitClassifier`, `extract_digit_scores_from_ring`, `match_rings_to_digits`],
  [`upper_machine/obstacle.py`], [黑色圆柱障碍物检测、IPM投影与分区匹配], [`ObstacleDetectorConfig`, `detect_black_obstacles`, `locate_point_in_zones`],
  [`upper_machine/qr_code.py`], [WeChat QR初始化与12位任务码校验], [`init_qr_detector`, `parse_task_code`],
  [`upper_machine/serial_comm.py`], [应用层0x01~0x09协议打包与`0x07`配额锁], [`SerialSender`, `SerialRxEvents`, `TaskRxLimiter`],
  [`upper_machine/comm/*`], [RDLC二进制流式帧编解码、CRC-16与串口链路], [`RdlcCodec`, `RdlcSerialLink`, `SerialTransport`, `crc16_modbus`],
  [`upper_machine/display.py`], [OpenCV原视画面叠加标注绘制], [`draw_blocks`, `draw_rings`, `draw_task_code`, `draw_status`],
  [`upper_machine/status_display.py`], [3行全屏任务码与夹爪统计看板], [`TaskDisplay`, `detect_screen_resolution`, `find_chinese_font`],
  [`upper_machine/yaml_config.py`], [轻量级YAML解析器（无PyYAML时零依赖降级）], [`load_yaml_file`, `parse_yaml_text`],
)

运行仓库全部单元测试（无需摄像头或串口硬件即可在1秒内完成校验）：

```bash
uv run python -m unittest discover -s tests -v
```
