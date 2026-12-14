# 物块检测 YOLO 模型目录

本目录存放上位机物块颜色检测使用的 ONNX 推理权重。

## 模型文件

| 文件 | 来源 / 架构 | 输入张量 | 输出张量 | 类别映射 (`0~5` $\to$ `1~6`) |
| :--- | :--- | :--- | :--- | :--- |
| `best.onnx` | `agv_vision_pro` (YOLO26n 导出) | `(1, 3, 320, 320)` float32 RGB `[0, 1]` | `(1, 10, 2100)` (`4` xywh + `6` 类别分数) | `0→1(红)`, `1→2(黄)`, `2→3(深蓝)`, `3→4(绿)`, `4→5(黑)`, `5→6(浅蓝)` |

## 运行与替换说明

- **运行后端**：使用 `OpenCV >= 5.0` 内置 `cv2.dnn.readNetFromONNX` 直接加载，无需安装 `ultralytics` 或 `onnxruntime`。
- **模型替换**：按 [`yolo_training/README.md`](../../yolo_training/README.md) 与 [`docs/yolo_block_training_tutorial.pdf`](../../docs/yolo_block_training_tutorial.pdf) 完成重训与导出后，直接将校验通过的新 `best.onnx` 覆盖本目录同名文件即可（或启动时通过 `--yolo-model <path>` 指定）。
