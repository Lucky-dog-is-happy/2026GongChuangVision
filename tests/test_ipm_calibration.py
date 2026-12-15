#!/usr/bin/env python3
"""Unit tests for ipm_calibration.py."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from ipm_calibration import (
    build_dst_quad,
    build_parser as ipm_build_parser,
    detect_calibration_square_quad,
    load_calibration_json,
    order_quad_points,
    render_calibration_view,
    resolve_start_zone_outputs,
    run_batch_bev,
    save_calibration_json,
    warp_to_bev,
)


class TestIPMCalibration(unittest.TestCase):
    def test_rect_and_diamond_bev_warp_and_json_roundtrip(self):
        img = np.full((480, 640, 3), 210, dtype=np.uint8)
        src_pts = np.float32([[180, 140], [460, 140], [580, 420], [60, 420]])
        cv2.fillConvexPoly(img, np.round(src_pts).astype(np.int32), (240, 220, 180))

        dst_pts = build_dst_quad(640, 480, dst_mode="rect", margin_x=40, margin_y=20)
        bev, homography = warp_to_bev(img, src_pts, dst_pts, (640, 480))
        self.assertEqual(bev.shape, (480, 640, 3))
        self.assertEqual(homography.shape, (3, 3))

        # Check center of warped region matches expected color
        self.assertGreater(int(bev[240, 320, 0]), 220)

        # field-diamond mode should zoom inside quad and mask outside pixels to black
        dst_fd = build_dst_quad(640, 480, dst_mode="field-diamond")
        bev_fd, _ = warp_to_bev(img, src_pts, dst_fd, (640, 480), mask_outside=True)
        self.assertEqual(bev_fd[0, 0].tolist(), [0, 0, 0])
        self.assertGreater(int(bev_fd[240, 320, 0]), 220)

        with tempfile.TemporaryDirectory() as tmp:
            calib_path = Path(tmp) / "ipm_calib.json"
            save_calibration_json(calib_path, src_pts, dst_pts, homography, (640, 480), "rect")
            s2, d2, sz2, mode2 = load_calibration_json(calib_path)
            np.testing.assert_allclose(s2, src_pts, atol=1e-2)
            np.testing.assert_allclose(d2, dst_pts, atol=1e-2)
            self.assertEqual(sz2, (640, 480))
            self.assertEqual(mode2, "rect")

    def test_render_calibration_view_partial_and_full_points(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dst_pts = build_dst_quad(640, 480, dst_mode="rect")

        canvas2, warped2, h2 = render_calibration_view(
            frame, [(100, 150), (500, 150)], active_idx=1, dst_pts=dst_pts,
            out_size=(640, 480), panel_size=(320, 240),
        )
        self.assertEqual(canvas2.shape, (240, 642, 3))
        self.assertIsNone(warped2)
        self.assertIsNone(h2)

        pts4 = [(150, 150), (490, 150), (580, 430), (60, 430)]
        canvas4, warped4, h4 = render_calibration_view(
            frame, pts4, active_idx=0, dst_pts=dst_pts,
            out_size=(640, 480), panel_size=(320, 240),
        )
        self.assertEqual(canvas4.shape, (240, 642, 3))
        self.assertEqual(warped4.shape, (480, 640, 3))
        self.assertEqual(h4.shape, (3, 3))

    def test_synthetic_calibration_square_detection_and_batch(self):
        # Create a synthetic competition mat with a central cream diamond square
        img = np.full((1000, 1200, 3), (205, 200, 200), dtype=np.uint8)
        true_diamond = np.float32([[600, 280], [820, 410], [600, 560], [380, 410]])
        cv2.fillConvexPoly(img, np.round(true_diamond).astype(np.int32), (185, 205, 212))

        detected = detect_calibration_square_quad(img)
        self.assertIsNotNone(detected)
        ordered = order_quad_points(detected)
        # Expect close corner recovery (within a few pixels despite morph kernel)
        self.assertLess(float(np.max(np.abs(ordered - true_diamond))), 12.0)

        with tempfile.TemporaryDirectory() as tmp:
            in_file = Path(tmp) / "sample.jpg"
            out_dir = Path(tmp) / "out"
            cv2.imwrite(str(in_file), img)
            rc = run_batch_bev(
                [in_file], out_dir, out_size=(800, 640),
                dst_mode="diamond", auto_bev=True, save_compare=True,
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "01_sample_bev.jpg").exists())
            self.assertTrue((out_dir / "compare" / "01_sample_compare.jpg").exists())

    def test_start_zone_prompt_and_cli_output_paths(self):
        parser = ipm_build_parser()
        # Interactive prompt selects start zone 2 -> ipm_calibration2.json & ipm_bev_zone2.png
        with patch("builtins.input", side_effect=["9", "2"]):
            slot, calib_p, img_p = resolve_start_zone_outputs(parser.parse_args([]), interactive=True)
        self.assertEqual(slot, 2)
        self.assertEqual(calib_p, Path("ipm_calibration2.json"))
        self.assertEqual(img_p, Path("ipm_bev_zone2.png"))

        # Explicit --start-zone skips prompt
        with patch("builtins.input", side_effect=AssertionError("should not prompt")):
            slot1, calib1, img1 = resolve_start_zone_outputs(
                parser.parse_args(["--start-zone", "1", "--image", "cam1.jpg"]),
                interactive=True,
            )
        self.assertEqual(slot1, 1)
        self.assertEqual(calib1, Path("ipm_calibration1.json"))
        self.assertEqual(img1, Path("cam1_zone1_bev.png"))

        # Explicit --save-calib overrides slot default without prompting
        with patch("builtins.input", side_effect=AssertionError("should not prompt")):
            slot_none, calib_custom, img_none = resolve_start_zone_outputs(
                parser.parse_args(["--save-calib", "custom.json"]),
                interactive=True,
            )
        self.assertIsNone(slot_none)
        self.assertEqual(calib_custom, Path("custom.json"))
        self.assertIsNone(img_none)


if __name__ == "__main__":
    unittest.main()
