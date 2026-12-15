#!/usr/bin/env python3
"""上位机视觉系统一站式启动入口脚本（run_upper.py）。

功能说明:
    将项目根目录加入模块搜索路径后，调用 `upper_machine.main.main()` 启动主状态机。
    主流程集成了：二维码任务码识别、色块/黑色圆环+数字(1/2/3)检测、黑色圆柱障碍物检测与
    IPM 俯视区域判定、RDLC 串口双向通信、以及全屏任务码与夹爪计数状态监视窗口。

默认配置说明（可被 `config.yaml` 与命令行参数依次覆盖）:
  - QR 摄像头:        4 (若 config.yaml 指定则以配置为准)
  - 物料/圆环摄像头:  /dev/video0
  - 通信串口设备:     /dev/ttyS1 (波特率 115200)
  - 串口屏显示:       默认开启（淘晶驰 USART HMI，/dev/ttyS3 @ 115200）
  - 摄像头预览窗:     默认开启（显示双摄像头画面；无显示屏主机可传入 --no-show-cameras 或 --no-preview 关闭）
  - HDMI 状态 UI:     默认关闭（不弹出全屏任务码看板；传入 --hdmi 或 --display 可开启）
  - 圆环检测类型:     仅检测黑色圆环并识别环内数字 1/2/3
  - 任务码广播时长:   二维码确认后持续广播 5.0 秒（间隔 0.1 秒）

使用示例 (CLI):
  # 1. 最简默认启动（默认开启双摄像头画面 + 串口屏，关闭 HDMI 状态看板 UI）：
  uv run python run_upper.py

  # 2. 无显示屏主机 / 无头后台模式（关闭双摄像头预览与 HDMI UI，仅保留识别、串口与串口屏）：
  uv run python run_upper.py --no-show-cameras

  # 3. 开启 HDMI 全屏任务状态看板 UI（同时保留双摄像头预览窗口）：
  uv run python run_upper.py --hdmi

  # 4. 开启 HDMI 状态看板 UI，但改为 1280x720 窗口模式：
  uv run python run_upper.py --hdmi --no-fullscreen

  # 4. 禁用串口屏（或指定串口屏设备与波特率）：
  uv run python run_upper.py --no-screen
  uv run python run_upper.py --screen-port /dev/ttyS3 --screen-baudrate 115200

  # 5. 禁用 QR 摄像头（单目模式：仅运行物料/圆环摄像头 + 串口通信）：
  uv run python run_upper.py --no-qr

  # 6. 自定义双摄像头设备与串口端口，并接入双启动区 IPM 标定与赛道分区：
  uv run python run_upper.py --qr-camera 0 --block-camera /dev/video20 --serial-port /dev/ttyUSB0 --calib ipm_calibration1.json --zones track_zones1.yaml --calib-2 ipm_calibration2.json --zones-2 track_zones2.yaml

  # 7. 列出当前系统所有可用串口并退出：
  uv run python run_upper.py --list-ports

  # 8. 纯本地视觉联调（不打开通信串口，开启双摄像头预览与 HDMI 预览窗口）：
  uv run python run_upper.py --no-serial --hdmi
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
