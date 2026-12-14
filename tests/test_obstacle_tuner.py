#!/usr/bin/env python3
"""Unit tests for obstacle_tuner.py solid black block binarization and geometry measurement."""

import os
import sys
import unittest

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from obstacle_tuner import (
    binarize_black_obstacle,
    detect_solid_black_blocks,
    measure_black_obstacles,
)


class TestObstacleTuner(unittest.TestCase):
    def test_binarize_and_measure_solid_black_block_only(self):
        # 480x640 bright background
        frame = np.full((480, 640, 3), 230, dtype=np.uint8)
        # 1) Valid solid black block (80x160) inside ROI -> should be kept
        frame[160:320, 260:340] = (15, 15, 15)
        # 2) Hollow black ring (outer r=60, inner white r=44) -> should be rejected by core/fill check
        cv2.circle(frame, (120, 240), 60, (10, 10, 10), 14)
        # 3) Top out-of-ROI dark bar -> should be masked out
        frame[0:40, 100:250] = (10, 10, 10)

        raw_mask = binarize_black_obstacle(
            frame,
            s_max=120,
            v_max=65,
            kernel_size=3,
            open_ite=0,
            close_ite=0,
            roi_y_min_pct=15,
            roi_y_max_pct=92,
        )
        obstacles, solid_mask = detect_solid_black_blocks(
            raw_mask,
            min_area=500,
            min_core_fill=0.70,
            min_fill_ratio=0.65,
            min_solidity=0.80,
        )
        self.assertEqual(len(obstacles), 1)
        ob = obstacles[0]
        self.assertEqual(ob.width, 80)
        self.assertEqual(ob.height, 160)
        self.assertGreater(ob.core_fill, 0.95)
        self.assertGreater(ob.fill_ratio, 0.95)
        self.assertGreater(ob.solidity, 0.95)

        # Hollow ring region in solid_mask must be completely cleared
        self.assertEqual(int(np.count_nonzero(solid_mask[170:310, 50:190])), 0)

        # Wrapper matches
        self.assertEqual(len(measure_black_obstacles(raw_mask, min_area=500)), 1)


if __name__ == "__main__":
    unittest.main()
