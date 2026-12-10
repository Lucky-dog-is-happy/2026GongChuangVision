#!/usr/bin/env python3
"""上位机视觉系统一站式启动入口脚本（run_upper.py）。

功能说明:
    将项目根目录加入模块搜索路径后，调用 `upper_machine.main.main()` 启动主状态机。
    主流程集成了：二维码任务码识别、色块/黑色圆环+数字(1/2/3)检测、黑色圆柱障碍物检测与
    IPM 俯视区域判定、RDLC 串口双向通信、以及全屏任务码与夹爪计数状态监视窗口。

默认配置说明（可被 `config.yaml` 与命令行参数依次覆盖）:
  - QR 摄像头:        0 (若 config.yaml 指定则以配置为准)
  - 物料/圆环摄像头:  /dev/video20 (或 /dev/video0)
  - 串口设备:         /dev/ttyUSB0 或 /dev/ttyS1 (波特率 115200)
  - 圆环检测类型:     仅检测黑色圆环并识别环内数字 1/2/3
  - 状态监视窗口:     默认开启（全屏 12 位 4 组任务码 + 抓取/放置计数）
  - 任务码广播时长:   二维码确认后持续广播 5.0 秒（间隔 0.1 秒）

使用示例 (CLI):
  # 1. 最简默认启动（加载 config.yaml，开启摄像头、串口与全屏显示）：
  uv run python run_upper.py

  # 2. 关闭全屏状态窗口（无头/性能模式，仅保留摄像头调试窗或用于精简输出）：
  uv run python run_upper.py --no-display

  # 3. 禁用 QR 摄像头（单目模式：仅运行物料/圆环摄像头 + 串口通信）：
  uv run python run_upper.py --no-qr

  # 4. 自定义双摄像头设备与串口端口，并接入 IPM 标定与赛道分区：
  uv run python run_upper.py --qr-camera 0 --block-camera /dev/video20 --serial-port /dev/ttyUSB0 --calib ipm_calibration.json --zones track_zones.yaml

  # 5. 列出当前系统所有可用串口并退出：
  uv run python run_upper.py --list-ports

  # 6. 纯本地视觉联调（不打开串口，检测结果打印到终端）：
  uv run python run_upper.py --no-serial
"""

# ── 标准库导入 ────────────────────────────────────────────────────────────────
import os
import sys

# ── 模块搜索路径初始化 ────────────────────────────────────────────────────────
# _PROJECT_ROOT: 当前脚本所在目录的绝对路径（即仓库根目录），
# 插入 sys.path 首位以确保无论从哪个工作目录启动都能正确导入 upper_machine 包。
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _PROJECT_ROOT)

# ── 导入并启动上位机主入口 ────────────────────────────────────────────────────
from upper_machine.main import main

if __name__ == "__main__":
    # 直接调用主函数，内部会解析命令行参数与 config.yaml 并进入视觉主循环
    main()
