#!/usr/bin/env python3
"""Tests for YoloBlockDetector, blue-family priors, serial compatibility, and removal of HSV block fallback."""

import os
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from upper_machine import detection
from upper_machine.config import COLOR_MAP, YOLO_MODEL_PATH, BlockInfo
from upper_machine.serial_comm import MSG_VISION, SerialSender
from upper_machine.yolo_block import YoloBlockDetector


class TestYoloBlockDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = YoloBlockDetector(model_path=YOLO_MODEL_PATH, conf=0.35, iou=0.45)

    def test_no_hsv_block_fallback_remains(self):
        self.assertFalse(hasattr(detection, "detect_blocks"))
        self.assertFalse(hasattr(detection, "dedup_blocks"))

    def test_detect_real_sample_images(self):
        red_sample = ROOT_DIR / "raw_images" / "digits_10.jpeg"
        if not red_sample.exists():
            self.skipTest("raw_images/digits_10.jpeg not available")

        frame = cv2.imread(str(red_sample))
        self.assertIsNotNone(frame)
        blocks = self.detector.detect(frame)
        self.assertGreater(len(blocks), 0)
        for b in blocks:
            self.assertIsInstance(b, BlockInfo)
            self.assertIn(b.color_id, COLOR_MAP)
            self.assertEqual(b.color, COLOR_MAP[b.color_id])
            self.assertIsNotNone(b.box)
            self.assertGreater(b.radius, 0)
            self.assertGreaterEqual(b.conf, 0.35)

    def test_blue_family_prior_locking_and_dedup(self):
        blue_sample = ROOT_DIR / "raw_images" / "8A8CBA0A14A03D4E5E865F25D2DC2F9E.jpeg"
        if not blue_sample.exists():
            self.skipTest("raw_images blue sample not available")

        frame = cv2.imread(str(blue_sample))
        self.assertIsNotNone(frame)

        # Unconstrained: cross-class dedup prevents duplicate detections at same center
        unconstrained = self.detector.detect(frame, target_colors=None)
        for i, a in enumerate(unconstrained):
            for b in unconstrained[i + 1:]:
                dist_sq = (a.cx - b.cx) ** 2 + (a.cy - b.cy) ** 2
                self.assertGreater(dist_sq, 400)

        # Task code expects only deep blue (3): sky-blue (6) must be locked to 3
        only_blue = self.detector.detect(frame, target_colors={1, 3})
        self.assertTrue(any(b.color_id == 3 for b in only_blue))
        self.assertFalse(any(b.color_id == 6 for b in only_blue))

        # Task code expects only sky-blue (6): deep blue (3) must be locked to 6
        only_skyblue = self.detector.detect(frame, target_colors={1, 6})
        self.assertTrue(any(b.color_id == 6 for b in only_skyblue))
        self.assertFalse(any(b.color_id == 3 for b in only_skyblue))

    def test_serial_send_blocks_compatibility(self):
        sender = SerialSender(port="dummy", baudrate=115200)
        sender.link = MagicMock()
        blocks = [
            BlockInfo(color="red", color_id=1, cx=120, cy=200, radius=28, moved=True, conf=0.91, box=(92, 172, 148, 228)),
            BlockInfo(color="blue", color_id=3, cx=310, cy=180, radius=30, moved=False, conf=0.85, box=(280, 150, 340, 210)),
        ]
        sender.send_blocks(blocks)
        sender.link.send.assert_called_once()
        payload = sender.link.send.call_args.args[0]
        msg_id, count = struct.unpack("<BB", payload[:2])
        self.assertEqual(msg_id, MSG_VISION)
        self.assertEqual(count, 2)
        item_size = struct.calcsize("<BfffB")
        self.assertEqual(len(payload), 2 + 2 * item_size)
        c1, x1, y1, r1, m1 = struct.unpack("<BfffB", payload[2:2 + item_size])
        c2, x2, y2, r2, m2 = struct.unpack("<BfffB", payload[2 + item_size:])
        self.assertEqual((c1, m1), (1, 1))
        self.assertEqual((c2, m2), (3, 0))


if __name__ == "__main__":
    unittest.main()
