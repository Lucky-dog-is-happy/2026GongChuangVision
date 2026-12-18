#!/usr/bin/env python3
"""Unit tests for BlockMotionTracker, 14-byte MSG_VISION (0x01) protocol, and CLI/YAML overrides."""

import math
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from upper_machine.block_tracker import BlockMotionTracker
from upper_machine.config import BlockInfo
from upper_machine.display import draw_blocks
from upper_machine.main import build_parser, main as upper_main
from upper_machine.serial_comm import MSG_VISION, SerialRxEvents, SerialSender
from upper_machine.yaml_config import load_yaml_file, parse_yaml_text

ROOT_DIR = Path(__file__).resolve().parent.parent


def _arc_point(cx: float, cy: float, radius: float, angle_rad: float) -> tuple[int, int]:
    return (
        int(round(cx + radius * math.cos(angle_rad))),
        int(round(cy + radius * math.sin(angle_rad))),
    )


class TestBlockMotionProtocol(unittest.TestCase):
    def test_first_seen_is_false_and_jitter_below_threshold_stays_false(self):
        tracker = BlockMotionTracker(move_threshold_px=6.0, window_sec=0.9)

        b0 = [BlockInfo(color="red", color_id=1, cx=100, cy=200, radius=30)]
        tracker.update(b0, now=1.0)
        self.assertFalse(b0[0].moved)

        # Jitter within deadzone -> still False
        for i in range(1, 10):
            dx = 2 if i % 2 == 0 else -2
            dy = -1 if i % 3 == 0 else 2
            bi = [BlockInfo(color="red", color_id=1, cx=100 + dx, cy=200 + dy, radius=30)]
            tracker.update(bi, now=1.0 + i * 0.05)
            self.assertFalse(bi[0].moved)

    def test_linear_translations_and_corners_are_not_counted_as_motion(self):
        """Horizontal, vertical, diagonal, jittered straight, and L-shape translations stay False."""
        # 1. Horizontal, vertical, diagonal (uniform & accelerating) translations
        for dx_fn, dy_fn in [
            (lambda t: 140.0 * t, lambda t: 0.0),                        # right
            (lambda t: -140.0 * t, lambda t: 0.0),                       # left
            (lambda t: 0.0, lambda t: -140.0 * t),                       # up
            (lambda t: 0.0, lambda t: 140.0 * (t ** 2)),                 # down accelerating
            (lambda t: 110.0 * t + 1.5 * math.sin(25 * t),               # diagonal + jitter
             lambda t: 90.0 * t + 1.5 * math.cos(25 * t)),
            (lambda t: 120.0 * t if t < 0.45 else 54.0,                  # L-shape corner
             lambda t: 0.0 if t < 0.45 else 120.0 * (t - 0.45)),
            (lambda t: 60.0 * math.sin(math.pi * t / 0.9), lambda t: 0.0),  # back-and-forth
        ]:
            tracker = BlockMotionTracker(move_threshold_px=6.0, window_sec=0.9)
            for k in range(28):
                t = k / 30.0
                x = int(round(120 + dx_fn(t)))
                y = int(round(200 + dy_fn(t)))
                blk = [BlockInfo(color="blue", color_id=3, cx=x, cy=y, radius=28)]
                tracker.update(blk, now=t)
                self.assertFalse(blk[0].moved, f"Linear translation falsely flagged at t={t:.2f}s")

    def test_arc_motion_detected_and_recovers_promptly_when_stopped(self):
        tracker = BlockMotionTracker(move_threshold_px=6.0, window_sec=0.9)

        # Turntable rotates at 8 sec/rev (45 deg/s) around (320, 240) with R=140px
        moved_seen = False
        for k in range(25):
            t = k / 30.0
            x, y = _arc_point(320.0, 240.0, 140.0, 2.0 * math.pi * t / 8.0)
            blk = [BlockInfo(color="blue", color_id=3, cx=x, cy=y, radius=28)]
            tracker.update(blk, now=t)
            if blk[0].moved:
                moved_seen = True

        self.assertTrue(moved_seen)
        self.assertTrue(blk[0].moved)

        # Turntable stops at final angle -> recovers to False within ~0.3s
        stop_x, stop_y = x, y
        t_stop = 24 / 30.0
        for j in range(1, 12):
            blk = [BlockInfo(color="blue", color_id=3, cx=stop_x, cy=stop_y, radius=28)]
            tracker.update(blk, now=t_stop + j / 30.0)
        self.assertFalse(blk[0].moved)

    def test_multi_block_reordering_same_color_matching_and_occlusion_grace(self):
        tracker = BlockMotionTracker(
            move_threshold_px=6.0,
            window_sec=0.9,
            max_match_dist_px=80.0,
            max_lost_sec=0.5,
        )

        # Track A moves along an arc around (200, 200), Track B translates horizontally
        for k in range(24):
            t = k / 30.0
            ax, ay = _arc_point(200.0, 200.0, 120.0, 2.0 * math.pi * t / 6.0)
            bx, by = int(round(450 + 90.0 * t)), 120

            # Simulate brief occlusion dropout of A at k=10..11 (within max_lost_sec=0.5)
            if k in (10, 11):
                frame = [BlockInfo(color="red", color_id=1, cx=bx, cy=by, radius=25)]
            elif k % 2 == 1:
                # Reversed order
                frame = [
                    BlockInfo(color="red", color_id=1, cx=bx, cy=by, radius=25),
                    BlockInfo(color="red", color_id=1, cx=ax, cy=ay, radius=25),
                ]
            else:
                frame = [
                    BlockInfo(color="red", color_id=1, cx=ax, cy=ay, radius=25),
                    BlockInfo(color="red", color_id=1, cx=bx, cy=by, radius=25),
                ]
            tracker.update(frame, now=t)

        # On final frame k=23 (odd -> [B, A]): B (linear) is False, A (arc) is True
        self.assertFalse(frame[0].moved)
        self.assertTrue(frame[1].moved)

        # Long disappearance (> max_lost_sec=0.5) resets track to newly-seen False
        tracker.update([], now=2.0)
        reappear = [BlockInfo(color="red", color_id=1, cx=140, cy=100, radius=25)]
        tracker.update(reappear, now=2.6)
        self.assertFalse(reappear[0].moved)

    def test_send_blocks_encodes_14_bytes_per_block_with_moved_bool(self):
        sender = SerialSender(port="dummy", baudrate=115200)
        sender.link = MagicMock()

        blocks = [
            BlockInfo(color="red", color_id=1, cx=120, cy=240, radius=32, moved=False),
            BlockInfo(color="green", color_id=4, cx=420, cy=180, radius=28, moved=True),
        ]
        sender.send_blocks(blocks)
        sender.link.send.assert_called_once()
        payload = sender.link.send.call_args.args[0]

        self.assertEqual(len(payload), 2 + 2 * 14)
        msg_id, count = struct.unpack_from("<BB", payload, 0)
        self.assertEqual(msg_id, MSG_VISION)
        self.assertEqual(count, 2)

        c1, x1, y1, r1, m1 = struct.unpack_from("<BfffB", payload, 2)
        self.assertEqual((c1, x1, y1, r1, m1), (1, 120.0, 240.0, 32.0, 0))

        c2, x2, y2, r2, m2 = struct.unpack_from("<BfffB", payload, 2 + 14)
        self.assertEqual((c2, x2, y2, r2, m2), (4, 420.0, 180.0, 28.0, 1))

        # count=0 heartbeat remains 2 bytes
        sender.link.send.reset_mock()
        sender.send_blocks([])
        empty_payload = sender.link.send.call_args.args[0]
        self.assertEqual(empty_payload, bytes([MSG_VISION, 0]))

    def test_yaml_and_cli_override_for_move_threshold_and_window(self):
        cfg = load_yaml_file(ROOT_DIR / "config.yaml")
        self.assertEqual(cfg["block"]["move_threshold_px"], 6.0)
        self.assertEqual(cfg["block"]["move_window_sec"], 0.9)

        parser_default = build_parser(yaml_cfg=cfg)
        args_default = parser_default.parse_args([])
        self.assertEqual(args_default.block_move_threshold, 6.0)
        self.assertEqual(args_default.block_move_window, 0.9)

        custom_cfg = parse_yaml_text(
            """
            block:
              move_threshold_px: 12.5
              move_window_sec: 1.2
            """
        )
        parser_custom = build_parser(yaml_cfg=custom_cfg)
        args_yaml = parser_custom.parse_args([])
        self.assertEqual(args_yaml.block_move_threshold, 12.5)
        self.assertEqual(args_yaml.block_move_window, 1.2)

        args_cli = parser_custom.parse_args(["--block-move-threshold", "9.0", "--block-move-window", "0.8"])
        self.assertEqual(args_cli.block_move_threshold, 9.0)
        self.assertEqual(args_cli.block_move_window, 0.8)

    def test_draw_blocks_renders_with_moved_flag(self):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_blocks(
            canvas,
            [
                BlockInfo(color="red", color_id=1, cx=120, cy=200, radius=30, moved=False),
                BlockInfo(color="blue", color_id=3, cx=320, cy=200, radius=30, moved=True),
            ],
        )
        self.assertGreater(int(canvas.sum()), 0)

    def test_main_loop_tracks_block_motion_and_sends_14_byte_frames(self):
        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cam_mock = MagicMock()
        cam_mock.start.return_value = True
        cam_mock.read.return_value = (True, fake_frame)

        sender_mock = MagicMock()
        sender_mock.link = MagicMock()
        sender_mock.poll_events.return_value = SerialRxEvents()

        # 12 frames over 0.66s: red moves along an arc (True), blue translates horizontally (False)
        n_frames = 12
        timestamps = [10.0 + k * 0.06 for k in range(n_frames)]
        det_frames = []
        for k in range(n_frames):
            t = k * 0.06
            ax, ay = _arc_point(200.0, 200.0, 140.0, 2.0 * math.pi * t / 6.0)
            bx = int(round(380 + 100.0 * t))
            det_frames.append([
                BlockInfo(color="red", color_id=1, cx=ax, cy=ay, radius=30),
                BlockInfo(color="blue", color_id=3, cx=bx, cy=120, radius=30),
            ])
        wait_keys = [ord("p")] * (n_frames - 1) + [27]

        with patch("upper_machine.main.ThreadedCamera", return_value=cam_mock), \
             patch("upper_machine.main.SerialSender", return_value=sender_mock), \
             patch("upper_machine.main.DigitClassifier", return_value=MagicMock()), \
             patch("upper_machine.main.detect_blocks", side_effect=det_frames), \
             patch("upper_machine.main.time.time", side_effect=timestamps), \
             patch("upper_machine.main.cv2.namedWindow"), \
             patch("upper_machine.main.cv2.imshow"), \
             patch("upper_machine.main.cv2.destroyAllWindows"), \
             patch("upper_machine.main.cv2.waitKey", side_effect=wait_keys):
            upper_main(["--no-qr", "--no-screen", "--block-move-threshold", "6.0", "--block-move-window", "0.9"])

        self.assertGreaterEqual(sender_mock.send_blocks.call_count, 2)
        first_sent = sender_mock.send_blocks.call_args_list[0].args[0]
        last_sent = sender_mock.send_blocks.call_args_list[-1].args[0]
        self.assertFalse(first_sent[0].moved)
        self.assertFalse(first_sent[1].moved)
        self.assertTrue(last_sent[0].moved)
        self.assertFalse(last_sent[1].moved)


if __name__ == "__main__":
    unittest.main()
