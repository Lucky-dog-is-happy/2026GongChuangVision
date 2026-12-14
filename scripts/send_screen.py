#!/usr/bin/env python3
"""Send task code, pick count, and place count to a TJC (USART HMI) serial screen."""

from __future__ import annotations

import argparse
import os
import sys

import serial

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from upper_machine.screen_serial import (
    TJC_FRAME_END,
    encode_tjc_text,
    format_single_task_code,
)


def update_screen(
    ser: serial.Serial,
    *,
    task: str | None = None,
    pick: int | None = None,
    place: int | None = None,
) -> None:
    """Send updated t0 (task), t4 (pick), and t2 (place) values matching screen.HMI."""
    if task is not None:
        normalized = None if str(task).strip() == "-" else task
        text = format_single_task_code(normalized)
        frame = encode_tjc_text("t0", text, encoding="utf-8")
        ser.write(frame)
        ser.flush()
        print(f"已发送: {frame[:-3].decode('utf-8')}")

    if pick is not None:
        val_str = str(max(0, int(pick)))
        frame = encode_tjc_text("t4", val_str, encoding="utf-8")
        ser.write(frame)
        ser.flush()
        print(f'已发送: t4.txt="{val_str}"')

    if place is not None:
        val_str = str(max(0, int(place)))
        frame = encode_tjc_text("t2", val_str, encoding="utf-8")
        ser.write(frame)
        ser.flush()
        print(f'已发送: t2.txt="{val_str}"')


def run_interactive(ser: serial.Serial) -> None:
    """Prompt user for task code, pick count, and place count in a loop."""
    print("进入交互模式（直接回车保持该项不变，任务码输入 - 重置为 --，输入 q 退出）")
    while True:
        try:
            raw_task = input("\n请输入任务码 (如 156+123+516+231): ").strip()
            if raw_task.lower() in {"q", "quit", "exit"}:
                break

            raw_pick = input("请输入抓取次数 (t4): ").strip()
            if raw_pick.lower() in {"q", "quit", "exit"}:
                break

            raw_place = input("请输入放置次数 (t2): ").strip()
            if raw_place.lower() in {"q", "quit", "exit"}:
                break
        except (EOFError, KeyboardInterrupt):
            print()
            break

        task_val = raw_task if raw_task else None
        try:
            pick_val = int(raw_pick) if raw_pick else None
            place_val = int(raw_place) if raw_place else None
        except ValueError:
            print("[警告] 抓取/放置次数必须是整数，本次未发送。")
            continue

        if task_val is None and pick_val is None and place_val is None:
            print("未输入任何内容，跳过。")
            continue

        update_screen(ser, task=task_val, pick=pick_val, place=place_val)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="向淘晶驰串口屏发送任务码 (t0)、抓取次数 (t4) 和放置次数 (t2)"
    )
    parser.add_argument("--port", default="/dev/ttyS3", help="串口设备路径 (默认: /dev/ttyS3)")
    parser.add_argument("--baud", type=int, default=115200, help="串口波特率 (默认: 115200)")
    parser.add_argument("--task", type=str, default=None, help="任务码，如 156+123+516+231")
    parser.add_argument("--pick", type=int, default=None, help="抓取次数 (对应 t4)")
    parser.add_argument("--place", type=int, default=None, help="放置次数 (对应 t2)")
    parser.add_argument("--reset", action="store_true", help="重置屏幕为 -- / 0 / 0")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        ser = serial.Serial(
            port=args.port,
            baudrate=args.baud,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=0.1,
            xonxoff=False,
            rtscts=False,
            dsrdtr=False,
        )
    except Exception as exc:
        print(f"[错误] 打开串口 {args.port} 失败: {exc}", file=sys.stderr)
        return 1

    try:
        ser.write(TJC_FRAME_END)
        ser.flush()
        print(f"串口已打开: {args.port} @ {args.baud} bps")

        if args.reset:
            update_screen(ser, task="-", pick=0, place=0)
        elif args.task is not None or args.pick is not None or args.place is not None:
            update_screen(ser, task=args.task, pick=args.pick, place=args.place)
        else:
            run_interactive(ser)
        return 0
    finally:
        ser.close()


if __name__ == "__main__":
    raise SystemExit(main())
