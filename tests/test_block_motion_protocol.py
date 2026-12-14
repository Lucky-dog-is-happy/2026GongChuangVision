#!/usr/bin/env python3
"""Unit tests for BlockMotionTracker, 14-byte MSG_VISION (0x01) protocol, and CLI/YAML overrides."""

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


class TestBlockMotionProtocol(unittest.TestCase):
    def test_first_seen_is_false_and_jitter_below_threshold_stays_false(self):
        tracker = BlockMotionTracker(move_threshold_px=6.0, window_sec=0.5)

        b0 = [BlockInfo(color="red", color_id=1, cx=100, cy=200, radius=30)]
        tracker.update(b0, now=1.0)
        self.assertFalse(b0[0].moved)

        # Jitter within 6px deadzone -> still False
        b1 = [BlockInfo(color="red", color_id=1, cx=103, cy=204, radius=30)]  # dist=5.0 <= 6.0
        tracker.update(b1, now=1.2)
        self.assertFalse(b1[0].moved)

        # Still within deadzone at full window -> False
        b2 = [BlockInfo(color="red", color_id=1, cx=104, cy=203, radius=30)]  # dist=5.0 <= 6.0
        tracker.update(b2, now=1.5)
        self.assertFalse(b2[0].moved)

    def test_sliding_fixed_window_detects_motion_and_recovers_when_stopped(self):
        tracker = BlockMotionTracker(move_threshold_px=6.0, window_sec=0.5)

        b0 = [BlockInfo(color="blue", color_id=3, cx=100, cy=100, radius=28)]
        tracker.update(b0, now=0.0)
        self.assertFalse(b0[0].moved)

        # Moves > 6px before full window elapses -> promptly True
        b1 = [BlockInfo(color="blue", color_id=3, cx=108, cy=100, radius=28)]  # dist=8.0 > 6.0
        tracker.update(b1, now=0.2)
        self.assertTrue(b1[0].moved)

        # Remains at (108, 100) at t=0.5 -> anchor at t=0.0 is still inside 0.5s window -> True
        b2 = [BlockInfo(color="blue", color_id=3, cx=108, cy=100, radius=28)]
        tracker.update(b2, now=0.5)
        self.assertTrue(b2[0].moved)

        # Remains stopped at (108, 100) until t=0.8 (cutoff=0.3 > 0.2) -> anchor is (108, 100) -> False
        b3 = [BlockInfo(color="blue", color_id=3, cx=108, cy=100, radius=28)]
        tracker.update(b3, now=0.8)
        self.assertFalse(b3[0].moved)

    def test_multi_block_reordering_same_color_matching_and_occlusion_grace(self):
        tracker = BlockMotionTracker(
            move_threshold_px=6.0,
            window_sec=0.5,
            max_match_dist_px=80.0,
            max_lost_sec=0.5,
        )

        # Two red blocks at different locations
        f0 = [
            BlockInfo(color="red", color_id=1, cx=100, cy=100, radius=25),
            BlockInfo(color="red", color_id=1, cx=300, cy=100, radius=25),
        ]
        tracker.update(f0, now=0.0)
        self.assertFalse(f0[0].moved)
        self.assertFalse(f0[1].moved)

        # Brief dropout of first block at t=0.2 (within max_lost_sec=0.5)
        f1 = [BlockInfo(color="red", color_id=1, cx=301, cy=100, radius=25)]
        tracker.update(f1, now=0.2)
        self.assertFalse(f1[0].moved)

        # Both reappear in reversed list order; first block moved 15px, second stayed put
        f2 = [
            BlockInfo(color="red", color_id=1, cx=301, cy=100, radius=25),
            BlockInfo(color="red", color_id=1, cx=115, cy=100, radius=25),
        ]
        tracker.update(f2, now=0.4)
        self.assertFalse(f2[0].moved)
        self.assertTrue(f2[1].moved)

        # Long disappearance (> max_lost_sec=0.5) resets track to newly-seen False
        tracker.update([], now=1.0)
        f3 = [BlockInfo(color="red", color_id=1, cx=140, cy=100, radius=25)]
        tracker.update(f3, now=1.6)
        self.assertFalse(f3[0].moved)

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
        self.assertEqual(cfg["block"]["move_window_sec"], 0.5)

        parser_default = build_parser(yaml_cfg=cfg)
        args_default = parser_default.parse_args([])
        self.assertEqual(args_default.block_move_threshold, 6.0)
        self.assertEqual(args_default.block_move_window, 0.5)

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

        frame1 = [BlockInfo(color="red", color_id=1, cx=100, cy=100, radius=30)]
        frame_mid = [BlockInfo(color="red", color_id=1, cx=104, cy=100, radius=30)]
        frame2 = [BlockInfo(color="red", color_id=1, cx=112, cy=100, radius=30)]  # +12px > 6px

        detector_mock = MagicMock()
        detector_mock.detect.side_effect = [frame1, frame_mid, frame2]

        with patch("upper_machine.main.ThreadedCamera", return_value=cam_mock), \
             patch("upper_machine.main.SerialSender", return_value=sender_mock), \
             patch("upper_machine.main.DigitClassifier", return_value=MagicMock()), \
             patch("upper_machine.main.YoloBlockDetector", return_value=detector_mock), \
             patch("upper_machine.main.time.time", side_effect=[10.0, 10.3, 10.6]), \
             patch("upper_machine.main.cv2.namedWindow"), \
             patch("upper_machine.main.cv2.imshow"), \
             patch("upper_machine.main.cv2.destroyAllWindows"), \
             patch("upper_machine.main.cv2.waitKey", side_effect=[ord("p"), ord("p"), 27]):
            upper_main(["--no-qr", "--no-screen", "--block-move-threshold", "6.0", "--block-move-window", "0.5"])

        self.assertEqual(sender_mock.send_blocks.call_count, 2)
        first_sent = sender_mock.send_blocks.call_args_list[0].args[0]
        second_sent = sender_mock.send_blocks.call_args_list[1].args[0]
        self.assertFalse(first_sent[0].moved)
        self.assertTrue(second_sent[0].moved)


if __name__ == "__main__":
    unittest.main()
