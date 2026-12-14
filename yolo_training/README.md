# 物块 YOLO 模型自主训练工程 (`yolo_training/`)

当比赛物块**更换新形状**（例如换成圆柱/方块/异形块或材质变化）时，只需按以下步骤即可训练新模型并直接替换上线，**无需修改任何业务识别代码**。

## 目录说明

- `raw_capture/`：存放现场抓拍原图（可由根目录 `capture_photo.py` 采集）以及与图片同名的 `.txt` 标注文件。
- `classes.txt`：LabelImg / X-AnyLabeling / Label Studio 导入用的 6 类标签定义（`1`~`6`）。
- `dataset.yaml`：Ultralytics 训练配置文件。
- `dataset/`：由 `split_dataset.py` 自动切分生成的 `train` / `val` 标准目录。
- `split_dataset.py`：校验 YOLO 标注合法性并自动切分训练集与验证集。
- `train_and_export.py`：一键训练、导出 ONNX、使用 OpenCV 5.0 校验兼容性并支持 `--deploy` 替换部署。

## 快速上手（3 步换新模型）

1. **拍照与标注**：将新物块照片与对应 YOLO `.txt` 标注放入 `yolo_training/raw_capture/`（类别索引 `0..5` 对应 `1..6`）。
2. **校验并切分数据集**：
   ```bash
   uv run python yolo_training/split_dataset.py --src yolo_training/raw_capture --clear
   ```
3. **训练、导出并一键替换部署**（需在独立训练环境 `.venv-train` 中安装 `requirements-train.txt`）：
   ```bash
   .venv-train/bin/python yolo_training/train_and_export.py --deploy
   ```

详细图文教程见：[`docs/yolo_block_training_tutorial.pdf`](../docs/yolo_block_training_tutorial.pdf)。
