#!/usr/bin/env python3
"""Tests for calibrated black cylindrical obstacle detector and polygon zone filtering."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from polygon_zones import build_polygon_zone, save_zones_yaml
from upper_machine.obstacle import (
    ObstacleDetectorConfig,
    build_homography_from_ipm_json,
    build_perspective_homography,
    detect_black_obstacles,
    draw_topdown_zones,
    load_zone_mask_from_yaml,
    load_zones_from_yaml,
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

    def test_two_black_obstacles_real_time_zone_lookup_with_track_zones(self):
        calib_path = ROOT_DIR / "ipm_calibration.json"
        zones_path = ROOT_DIR / "track_zones.yaml"
        if not (calib_path.exists() and zones_path.exists()):
            self.skipTest("ipm_calibration.json or track_zones.yaml not present")

        # Test both native 2000x1502 calibration size and scaled 640x480 camera size
        for fw, fh in ((2000, 1502), (640, 480)):
            homog, (td_w, td_h) = build_homography_from_ipm_json(calib_path, (fw, fh))
            self.assertEqual((td_w, td_h), (1200, 1000))
            zones = load_zones_from_yaml(zones_path, (td_w, td_h))
            self.assertEqual(len(zones), 13)

            # Place 2 synthetic black cylindrical obstacles whose bases project into zone_5 and zone_10
            h_inv = np.linalg.inv(homog)
            td_targets = np.float32([[[678.0, 207.0]], [[694.0, 613.0]]])  # centroids of zone_5 & zone_10
            cam_bases = cv2.perspectiveTransform(td_targets, h_inv).reshape(-1, 2)

            frame = np.full((fh, fw, 3), 210, dtype=np.uint8)
            sx = fw / 640.0
            sy = fh / 480.0
            cyl_w = max(14, int(round(24 * sx)))
            cyl_h = max(36, int(round(68 * sy)))
            for bx, by in cam_bases:
                x1 = int(round(bx - cyl_w / 2))
                y2 = int(round(by))
                y1 = max(0, y2 - cyl_h)
                cv2.rectangle(frame, (x1, y1), (x1 + cyl_w, y2), (10, 10, 10), -1)

            cfg = ObstacleDetectorConfig.from_dict(self.yaml_data)
            cfg.flip_180 = False
            cfg.roi_y_min = 0
            cfg.roi_left_x_max = 0
            cfg.roi_left_y_min = 0

            obs, upright, _ = detect_black_obstacles(
                frame, cfg, homog, zones=zones, max_obstacles=2
            )
            self.assertEqual(len(obs), 2, msg=f"Expected 2 obstacles at {fw}x{fh}, got {len(obs)}")
            found_zones = {o.zone_name for o in obs}
            self.assertEqual(found_zones, {"zone_5", "zone_10"})

            bev = cv2.warpPerspective(upright, homog, (td_w, td_h))
            vis_bev = draw_topdown_zones(bev, zones, obs)
            self.assertEqual(vis_bev.shape, (td_h, td_w, 3))


if __name__ == "__main__":
    unittest.main()
