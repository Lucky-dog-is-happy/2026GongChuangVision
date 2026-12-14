#!/usr/bin/env python3
"""Flash a compiled .tft firmware file to a TJC (USART HMI) serial screen via UART."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import serial

TJC_END = b"\xff\xff\xff"
CHUNK_SIZE = 4096
DEFAULT_PROBE_BAUDS = (115200, 9600, 38400, 57600, 19200)


def probe_screen(port: str, bauds: tuple[int, ...]) -> tuple[serial.Serial, int, bytes]:
    """Probe the TJC screen across candidate baudrates and return an open serial connection."""
    for baud in bauds:
        ser = serial.Serial(port, baud, timeout=0.4)
        try:
            ser.reset_input_buffer()
            ser.write(b"\x00" + TJC_END + b"connect" + TJC_END)
            ser.flush()
            time.sleep(0.3)
            resp = ser.read(256)
            if b"comok" in resp:
                return ser, baud, resp
        except Exception:
            ser.close()
            raise
        ser.close()

    raise RuntimeError(
        f"未在 {port} 收到 comok 响应（已尝试波特率: {bauds}）。"
        "请检查 TX/RX 是否交叉接好、5V 供电与 GND 共地是否正常，以及是否有其他程序占用了该串口。"
    )


def wait_for_ready(ser: serial.Serial) -> None:
    """Wait for the TJC screen to return single-byte 0x05 ready signal."""
    while True:
        byte = ser.read(1)
        if not byte:
            raise TimeoutError("等待屏幕准备就绪 (0x05) 超时")
        if byte == b"\x05":
            return


def flash_tft(
    port: str,
    tft_path: Path,
    dl_baud: int = 115200,
    probe_bauds: tuple[int, ...] = DEFAULT_PROBE_BAUDS,
) -> None:
    """Upload a .tft file to the TJC screen using the whmi-wri protocol."""
    if not tft_path.is_file():
        raise FileNotFoundError(f"找不到固件文件: {tft_path}")

    size = tft_path.stat().st_size
    if size <= 0:
        raise ValueError(f"固件文件为空: {tft_path}")

    ser, connect_baud, resp = probe_screen(port, probe_bauds)
    try:
        print(f"联机成功 ({connect_baud} bps): {resp!r}")

        ser.reset_input_buffer()
        cmd = f"whmi-wri {size},{dl_baud},0".encode("ascii") + TJC_END
        ser.write(cmd)
        ser.flush()
        # Allow the whmi-wri frame to leave the wire at connect_baud before switching baudrate.
        time.sleep(0.05)
        ser.baudrate = dl_baud
        ser.timeout = 5.0

        wait_for_ready(ser)
        print(f"开始烧录 {tft_path.name} ({size} 字节) @ {dl_baud} bps ...")

        sent = 0
        with tft_path.open("rb") as f:
            while chunk := f.read(CHUNK_SIZE):
                ser.write(chunk)
                ser.flush()
                ack = ser.read(1)
                if ack != b"\x05":
                    raise RuntimeError(
                        f"写入失败，已发送 {sent}/{size} 字节，收到应答: {ack!r}"
                    )
                sent += len(chunk)
                print(
                    f"\r烧录进度: {sent}/{size} ({sent * 100 // size}%)",
                    end="",
                    flush=True,
                )

        print("\n烧录完成，等待屏幕自动重启！")
    finally:
        ser.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="通过串口直接将 .tft 界面文件烧录到淘晶驰 (TJC) 串口屏"
    )
    parser.add_argument(
        "--port",
        default="/dev/ttyS3",
        help="串口设备路径 (默认: /dev/ttyS3)",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=Path("screen.tft"),
        help="待烧录的 .tft 文件路径 (默认: screen.tft)",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=115200,
        help="烧录下载波特率 (默认: 115200)",
    )
    parser.add_argument(
        "--connect-baud",
        type=int,
        default=None,
        help="指定初始握手波特率（不指定则自动轮询常见波特率）",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bauds = (args.connect_baud,) if args.connect_baud else DEFAULT_PROBE_BAUDS
    try:
        flash_tft(
            port=args.port,
            tft_path=args.file,
            dl_baud=args.baud,
            probe_bauds=bauds,
        )
        return 0
    except Exception as exc:
        print(f"\n[错误] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
