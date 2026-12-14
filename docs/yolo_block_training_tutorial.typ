// 工创赛物块 YOLO 识别模型：自主采集、标注、训练与替换指南
// 编译：typst compile docs/yolo_block_training_tutorial.typ docs/yolo_block_training_tutorial.pdf

#set page(
  paper: "a4",
  margin: (top: 2.3cm, bottom: 2.1cm, x: 2.0cm),
  numbering: "- 1 -",
  header: context {
    let p = counter(page).get().first()
    if p > 1 {
      set text(font: "Noto Sans CJK SC", size: 8.5pt, fill: luma(110), cjk-latin-spacing: none)
      grid(
        columns: (1fr, 1fr),
        align(left)[工创赛智能物流小车上位机文档],
        align(right)[YOLO物块模型训练与替换指南],
      )
      v(-0.4em)
      line(length: 100%, stroke: 0.5pt + luma(180))
    }
  },
)

#set text(
  font: "Noto Sans CJK SC",
  size: 10.5pt,
  lang: "zh",
  cjk-latin-spacing: none,
)
#set par(justify: true, leading: 0.85em, spacing: 0.75em)
#set heading(numbering: "1.1")
#show heading: it => {
  set text(font: "Noto Sans CJK SC", weight: "bold", cjk-latin-spacing: none)
  let size = if it.level == 1 { 15.5pt } else if it.level == 2 { 12.5pt } else { 11pt }
  let above = if it.level == 1 { 1.3em } else if it.level == 2 { 1.0em } else { 0.8em }
  let below = if it.level == 1 { 0.65em } else if it.level == 2 { 0.5em } else { 0.4em }
  block(sticky: true, above: above, below: below)[#text(size: size)[#it]]
}

#show raw.where(block: false): set text(
  font: ("Maple Mono NF", "Noto Sans Mono CJK SC", "DejaVu Sans Mono"),
  size: 0.92em,
  fill: rgb("#1f2937"),
)
#show raw.where(block: true): it => block(
  fill: luma(246),
  stroke: 0.5pt + luma(200),
  inset: 9pt,
  radius: 4pt,
  width: 100%,
  breakable: true,
  {
    set text(font: ("Maple Mono NF", "Noto Sans Mono CJK SC", "DejaVu Sans Mono"), size: 8.5pt)
    it
  },
)

#show table: set text(size: 9.5pt)
#show table: set par(justify: false, leading: 0.6em)

#let note(title, body) = block(
  fill: rgb("#eef4fb"),
  stroke: 1pt + rgb("#8fb6e8"),
  radius: 4pt,
  inset: 10pt,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: rgb("#1a5fb4"))[#title]
  #v(0.25em)
  #body
]

#let warn(title, body) = block(
  fill: rgb("#fdf1e7"),
  stroke: 1pt + rgb("#f0a868"),
  radius: 4pt,
  inset: 10pt,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: rgb("#b3540a"))[#title]
  #v(0.25em)
  #body
]

#let tip(title, body) = block(
  fill: rgb("#ecf7ee"),
  stroke: 1pt + rgb("#7ec98f"),
  radius: 4pt,
  inset: 10pt,
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: rgb("#1e7a37"))[#title]
  #v(0.25em)
  #body
]

#let stepbox(num, title, desc, fillcol) = box(
  fill: fillcol,
  stroke: 0.8pt + luma(160),
  radius: 4pt,
  inset: 7pt,
  width: 100%,
)[
  #align(center)[
    #text(weight: "bold", size: 9pt)[#num · #title]
    #v(0.2em)
    #text(size: 8pt, fill: luma(60))[#desc]
  ]
]

// ── 封面 ──────────────────────────────────────────────────────────────
#page(header: none, numbering: none)[
  #v(2.8cm)
  #align(center)[
    #text(24pt, weight: "bold")[物块YOLO识别模型训练与替换指南]
    #v(0.6em)
    #text(13pt, fill: luma(70))[换新物块形状后：拍照 → 标注 → 训练导出 → 一键部署全流程]
    #v(1.6em)
    #line(length: 60%, stroke: 1pt + rgb("#1a5fb4"))
    #v(1.2em)
    #text(10pt, fill: luma(90))[
      适用分支：`feat/yolo-block`（基于`main`切出）\
      推理后端：`OpenCV 5.0 DNN`（零`ultralytics`运行依赖）
    ]
  ]
  #v(2.5cm)
  #note("本手册解决什么问题？")[
    当赛题或训练道具中的*物块外观形状改变*（例如由圆柱改为方柱、异形块、或表面反光材质发生变化）时，你无需修改任何识别或串口通信代码，只需按本手册完成：
    1. 使用实车物料相机拍照采集新物块图像；
    2. 使用标注软件框选物块并生成YOLO格式`.txt`标注；
    3. 运行工程内置的`split_dataset.py`与`train_and_export.py --deploy`，即可自动完成训练、导出ONNX、OpenCV 5.0兼容校验并覆盖部署`upper_machine/models/best.onnx`。
  ]
]

#outline(title: "目录", indent: 1.5em)
#pagebreak()

= 全流程总览与环境分工

== 核心架构：为什么车端运行不装`ultralytics`？

上位机在`feat/yolo-block`分支已将物块检测完全迁移至`upper_machine/yolo_block.py`（`YoloBlockDetector`）。它与模型训练的关系如下表所示：

#table(
  columns: (3.4cm, 3.2cm, 3.6cm, 5.8cm),
  align: (col, row) => if row == 0 { center + horizon } else { left + horizon },
  fill: (col, row) => if row == 0 { rgb("#eef4fb") } else { none },
  [*运行阶段*], [*使用环境*], [*核心依赖*], [*职责说明*],
  [小车/上位机推理部署], [主环境`.venv`（`uv sync`）], [`opencv-contrib-python 5.0.0`\ `numpy 2.4.6`], [通过`cv2.dnn.readNetFromONNX`直接推理`best.onnx`（CPU约4~5ms/帧），无需安装PyTorch或`ultralytics`。],
  [模型重训与ONNX导出], [独立训练环境`.venv-train`], [`ultralytics`\ `onnx` / `onnxslim`\ `opencv-python>=5.0`], [仅在更换物块形状、调整模型或微调精度时在开发机（如RTX 4060）使用。],
)

== 更换物块后的5步闭环流程

#block(breakable: false)[
  #grid(
    columns: (1fr, 0.35cm, 1fr, 0.35cm, 1fr),
    align: horizon,
    stepbox("步骤1", "拍照采集", "capture_photo.py\n存入raw_capture/", rgb("#eef4fb")),
    align(center)[→],
    stepbox("步骤2", "框选标注", "导入classes.txt\n导出同名.txt标签", rgb("#eef4fb")),
    align(center)[→],
    stepbox("步骤3", "校验与划分", "split_dataset.py\n生成train/val集", rgb("#ecf7ee")),
  )
  #v(0.4em)
  #grid(
    columns: (1fr, 0.35cm, 1fr),
    align: horizon,
    stepbox("步骤4", "训练导出与校验", "train_and_export.py --deploy\n自动校验并覆盖best.onnx", rgb("#ecf7ee")),
    align(center)[→],
    stepbox("步骤5", "测试与实机联调", "unittest + run_upper.py\n核对识别框与串口坐标", rgb("#fdf1e7")),
  )
]

= 训练环境准备（仅开发/训练机需执行一次）

主环境`.venv`用于小车日常运行，*不要往主环境直接安装`ultralytics`*，以免引入大量PyTorch依赖影响车端镜像同步。建议在项目根目录下创建一个独立的`.venv-train`（已被`.gitignore`自动忽略）：

```bash
# 1. 创建独立训练虚拟环境
uv venv .venv-train

# 2. 安装训练与ONNX导出依赖（含CUDA版PyTorch与ultralytics）
uv pip install -p .venv-train/bin/python -r yolo_training/requirements-train.txt

# 3. 验证GPU是否可用
.venv-train/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

#tip("离线/已有环境提示")[
  如果你电脑上已有包含`ultralytics`的conda或venv环境，也可以跳过这一步，后续直接用该环境的`python`运行`yolo_training/train_and_export.py`即可；脚本会自动检测并在需要时调用主`.venv`里的`OpenCV 5.0`完成ONNX兼容校验。
]

= 数据集目录结构与类别约定

`yolo_training/`目录已经为你预先建好所有模板文件：

```text
yolo_training/
├── classes.txt             # 6行类别定义（1~6），供标注软件直接加载
├── dataset.yaml            # Ultralytics数据集配置文件
├── requirements-train.txt  # 训练机独立依赖清单
├── split_dataset.py        # 标注合法性校验 + train/val自动划分脚本
├── train_and_export.py     # 一键训练 + ONNX导出 + OpenCV5校验 + --deploy部署
├── raw_capture/            # 【你放照片和.txt标注的地方】
└── dataset/                # 【由split_dataset.py自动生成，不要手动改动】
    ├── images/{train,val}/
    └── labels/{train,val}/
```

== 颜色编号严格映射表（切勿写错顺序！）

上位机串口协议（`MSG_VISION = 0x01`）与任务码解析器严格依赖`color_id = 1..6`。YOLO内部类别索引从`0`开始，映射关系如下：

#table(
  columns: (2.2cm, 2.4cm, 2.4cm, 2.8cm, 6.2cm),
  align: (col, row) => center + horizon,
  fill: (col, row) => if row == 0 { rgb("#eef4fb") } else { none },
  [*YOLO索引*], [*classes.txt标签*], [*上位机color_id*], [*颜色名称*], [*标注注意事项*],
  [`0`], [`1`], [`1`], [红 (`red`)], [覆盖暖光与高光反光样本],
  [`1`], [`2`], [`2`], [黄 (`yellow`)], [注意与绿色在强光下的边界区分],
  [`2`], [`3`], [`3`], [深蓝 (`blue`)], [表面饱和度高、色调偏深蓝],
  [`3`], [`4`], [`4`], [绿 (`green`)], [注意暗光下墨绿物块的样本覆盖],
  [`4`], [`5`], [`5`], [黑 (`black`)], [需区分黑色物块与地面黑环/底盘阴影（背景勿标）],
  [`5`], [`6`], [`6`], [浅蓝 (`sky-blue`)], [与深蓝(`3`)分开标注，标准务必统一],
)

= 第一步：实车同源拍照采集

不要用手机拍完直接训练！*最决定模型上线精度的因素是“训练图与实车摄像头画面同源”*。

== 采集命令

将小车物料摄像头连接到电脑（例如`/dev/video0`），使用仓库根目录自带的`capture_photo.py`采集到`yolo_training/raw_capture/`：

```bash
uv run python capture_photo.py --camera /dev/video0 --output yolo_training/raw_capture --prefix block
```

#note("建议采集数量与场景配比（物块换新形状时）")[
  1. *起步样本量*：建议采集*150~300张*图片（每种颜色至少出现在50张以上图片中，每张图可同时摆放2~6个不同颜色物块以加快效率）。
  2. *多工况覆盖*：
     - 转盘/工作台不同位置（画面中心、四角边缘畸变处、紧邻贴靠与轻微遮挡）；
     - 不同光照（室内顶灯直射高光反光、偏暗阴影、车体移动模糊）；
     - *负样本（10%~15%）*：专门拍20~30张*只有转盘、地面黑环、数字或车体底盘前唇、没有任何物块*的照片。标注时*不要画任何框*，可大幅减少误检。
  3. *禁止上下裁剪*：保持与实际运行一致的`640x480`分辨率。
]

= 第二步：使用标注工具画框

推荐使用免费开源工具*LabelImg*或*X-AnyLabeling*（支持YOLO格式直接导出）。以`X-AnyLabeling`或`LabelImg`为例：

1. 将`yolo_training/classes.txt`复制到标注软件指定的类别文件位置（或打开`raw_capture/`目录并在软件中指定预定义类别文件`yolo_training/classes.txt`）。
2. 将保存格式切换为*YOLO*（每个图片生成同名的`.txt`文件，如`block_001.jpg`对应`block_001.txt`）。
3. *画框规范*：
   - 矩形框应*紧贴新物块外轮廓*（`YoloBlockDetector`使用框宽高的平均值计算等效圆半径`radius = (w + h) / 4`，框越贴合，下位机收到的坐标中心与尺寸越准）。
   - 如果物块被部分遮挡但仍清晰可见，框住可见主体；若地面出现黑色圆环或螺丝孔，*不要标注*。
   - 纯背景负样本图片可直接跳过不画框（`split_dataset.py`会自动视作负样本处理）。
4. 标注完成后，确认`yolo_training/raw_capture/`下同时包含图片和对应的`.txt`文件（或者整理为`images/`和`labels/`两个子目录）。

#warn("常见标注错误排查")[
  1. *类别号错位*：用文本编辑器随机打开一个`.txt`文件，第一列必须是`0`~`5`的整数（`0`代表红色`1`，`5`代表浅蓝`6`），绝对不能出现`6`或负数。
  2. *未导入classes.txt*：如果标注软件自己新建了类别列表导致`0`变成`black`，训练出的颜色ID就会全部错乱。务必用`yolo_training/classes.txt`！
]

= 第三步：校验并自动划分数据集

运行`split_dataset.py`，脚本会自动校验所有`.txt`标注的类别范围（`0..5`）和归一化坐标（`0..1`），检查通过后按85%训练集 / 15%验证集随机复制进`yolo_training/dataset/`：

```bash
uv run python yolo_training/split_dataset.py --src yolo_training/raw_capture --clear
```

执行后终端会打印每一类的框数量与正/负样本统计：
- 若出现`[ERROR] ... class id 6 out of range 0..5`，说明标注类别顺序有误，按提示行号修正；
- 若发现`labeled`数量为`0`而`background`等于全部图片数，说明`.txt`标签文件未放到正确目录或文件名未对齐图片名；
- 可选参数：`--val-ratio 0.2`调整验证集比例；`--require-labels`禁止存在无`.txt`的图片。

= 第四步：一键训练、导出与替换上线

== 场景A：物块换新形状，从零/基础权重重训

```bash
.venv-train/bin/python yolo_training/train_and_export.py \
  --model yolo11n.pt \
  --epochs 120 \
  --imgsz 320 \
  --deploy
```

脚本会自动完成以下4件事：
1. 调用`ultralytics`训练120轮（默认*`hsv_h=0.0`*锁死色相，防止增强把深蓝变成浅蓝）；
2. 训练结束后自动将`best.pt`导出为`onnx`（`imgsz=320, opset=17, simplify=True`）；
3. 立即使用`OpenCV 5.0 DNN`验证新ONNX文件的输出张量形状为`(1, 10, 2100)`及推理耗时；
4. 因传入了`--deploy`，自动将旧模型备份为`upper_machine/models/best.onnx.bak`，并用新模型覆盖`upper_machine/models/best.onnx`。

== 场景B：赛场临时微调（已有`.pt`权重+少量新抓拍图）

如果已经在`yolo_training/runs/block_train/weights/best.pt`有上一版模型，现仅补拍了50张强反光样本：
1. 将新图与旧图一并放入数据目录并重新运行`split_dataset.py --clear`（保留旧图可防止遗忘以前学过的场景）；
2. 用较小的学习率继续微调并部署：

```bash
.venv-train/bin/python yolo_training/train_and_export.py \
  --model yolo_training/runs/block_train/weights/best.pt \
  --epochs 60 \
  --lr0 0.002 \
  --name block_finetune \
  --deploy
```

== 场景C：只重新导出已有`.pt`权重

```bash
.venv-train/bin/python yolo_training/train_and_export.py \
  --export-only \
  --model yolo_training/runs/block_train/weights/best.pt \
  --imgsz 320 \
  --deploy
```

#warn("若使用YOLO26系列权重训练")[
  Ultralytics YOLO26默认启用`end2end=True`（内置NMS头，输出为`(1, 300, 6)`）。`train_and_export.py`已内置检测逻辑在导出时自动附带`end2end=False`，确保输出保持标准`(1, 10, N)`供`YoloBlockDetector`解码；如手动用命令行`yolo export`，请务必加上`end2end=False`并通过OpenCV 5.0校验输出形状。
]

= 第五步：模型评估、调优与上线验收

== 看懂训练报告（位于`yolo_training/runs/block_train/`）

#table(
  columns: (4.2cm, 11.8cm),
  align: (col, row) => left + horizon,
  fill: (col, row) => if row == 0 { rgb("#eef4fb") } else { none },
  [*产物文件*], [*关注重点与排查动作*],
  [`results.png`], [查看`val/box_loss`、`val/cls_loss`与`metrics/mAP50-95(B)`。若训练末期`mAP50`仍持续上升可增加`--epochs 150`；若过拟合（train降val升）则扩充样本。],
  [`confusion_matrix_normalized.png`], [重点盯防*`3(深蓝)`与`6(浅蓝)`*、*`2(黄)`与`4(绿)`*的交叉格子，以及`background`列的误检比例。],
  [`val_batch0_pred.jpg`], [人工肉眼核对验证集预测框是否紧贴物块、无漏检与错色。],
)

== 常见工程调优手段

1. *误检背景/底盘噪点多*：
   - 启动参数调高`--yolo-conf 0.45`（默认`0.35`）；
   - 将误检帧保存为纯背景负样本（空`.txt`）回流训练集重训；
   - 保持`--block-max-cy 350`屏蔽画面最下方底盘前唇区域。
2. *新物块尺寸较小、远距离漏检*：
   - 在`train_and_export.py`使用`--imgsz 480`（或`640`）训练导出，并在启动上位机时对应传`--yolo-imgsz 480`（`320`约4.4ms，`480`约9~10ms，CPU依然绰绰有余）；
   - 同时检查`--block-min-radius`（默认`20`）是否把远距小块过滤掉了，可适当下调至`12`~`15`。
3. *深蓝(`3`)与浅蓝(`6`)强光下混淆*：
   - 上位机在收到有效任务码后已自动启用“*单蓝强先验锁定*”（任务码只有`3`时屏蔽`6`，只有`6`时屏蔽`3`）；
   - 若任务码同时包含`3`和`6`，则完全依赖模型本身区分，此时应重点补采这两种蓝色的同屏对比图重新微调，并保持`--hsv-h 0.0`。

== 替换模型后的上线验收命令

```bash
# 1. 运行离线单元测试与串口回归（需确认tests全部OK）
uv run python -m unittest tests/test_qr_reset_protocol.py tests/test_yolo_block_detector.py tests/test_yolo_training_pipeline.py

# 2. 接上物料摄像头做免串口实机画面检验（按p打印坐标，按m切换黑环模式）
uv run python run_upper.py --no-serial --no-qr --block-camera /dev/video0
```

确认画面中检测框紧贴新物块、颜色名称与`color_id`正确、切换`RING`黑环模式与QR扫码均正常后，即可正式上车联调。
