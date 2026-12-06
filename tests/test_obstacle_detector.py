#!/usr/bin/env python3
"""Tests for calibrated black cylindrical obstacle detector and polygon zone filtering."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from polygon_zones import build_polygon_zone, save_zones_yaml
from upper_machine.obstacle import (
    ObstacleDetectorConfig,
    build_perspective_homography,
    detect_black_obstacles,
    load_zone_mask_from_yaml,
)
from upper_machine.yaml_config import load_yaml_file

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestObstacleDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.yaml_data = load_yaml_file(ROOT_DIR / "config.yaml")
        cls.cfg = ObstacleDetectorConfig.from_dict(cls.yaml_data)
        cls.homography, (cls.td_w, cls.td_h) = build_perspective_homography(cls.yaml_data)

    def test_detect_all_27_real_track_images(self):
        sample_paths = [ROOT_DIR / "raw_images" / f"digits_{i}.jpeg" for i in range(68, 95)]
        if not all(p.exists() for p in sample_paths):
            self.skipTest("digits_68..94 real track images not present")

        for p in sample_paths:
            frame = cv2.imread(str(p))
            self.assertIsNotNone(frame, msg=f"Failed to read {p}")
            obstacles, _, _ = detect_black_obstacles(frame, self.cfg, self.homography)
            self.assertEqual(
                len(obstacles),
                1,
                msg=f"{p.name}: expected 1 solid black obstacle, got {len(obstacles)}: {obstacles}",
            )
            self.assertIsNotNone(obstacles[0].topdown_xy)

    def test_empty_track_has_zero_false_positives(self):
        # Plain bright track floor without obstacles
        empty = np.full((480, 640, 3), 210, dtype=np.uint8)
        obstacles, _, _ = detect_black_obstacles(empty, self.cfg, self.homography)
        self.assertEqual(len(obstacles), 0)

    def test_polygon_zone_mask_filtering(self):
        im74 = cv2.imread(str(ROOT_DIR / "raw_images" / "digits_74.jpeg"))
        if im74 is None:
            self.skipTest("raw_images/digits_74.jpeg not present")

        obs, _, _ = detect_black_obstacles(im74, self.cfg, self.homography)
        self.assertEqual(len(obs), 1)
        tx, ty = obs[0].topdown_xy

        with tempfile.TemporaryDirectory() as tmp:
            # Zone covering the obstacle's topdown point -> kept
            z_in = build_polygon_zone(
                1, "include",
                [(int(tx - 40), int(ty - 40)), (int(tx + 40), int(ty - 40)),
                 (int(tx + 40), int(ty + 40)), (int(tx - 40), int(ty + 40))],
            )
            in_yaml = save_zones_yaml(Path(tmp) / "in.yaml", [z_in], self.td_w, self.td_h)
            mask_in = load_zone_mask_from_yaml(in_yaml, self.td_w, self.td_h)
            kept, _, _ = detect_black_obstacles(im74, self.cfg, self.homography, mask_in)
            self.assertEqual(len(kept), 1)

            # Zone far away from obstacle -> filtered out
            z_out = build_polygon_zone(1, "other", [(10, 10), (50, 10), (50, 50), (10, 50)])
            out_yaml = save_zones_yaml(Path(tmp) / "out.yaml", [z_out], self.td_w, self.td_h)
            mask_out = load_zone_mask_from_yaml(out_yaml, self.td_w, self.td_h)
            filtered, _, _ = detect_black_obstacles(im74, self.cfg, self.homography, mask_out)
            self.assertEqual(len(filtered), 0)


if __name__ == "__main__":
    unittest.main()
