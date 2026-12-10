#!/usr/bin/env python3
"""Unit tests for perspective_tuner.py trapezoid rectification."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from perspective_tuner import (
    compute_dst_quad,
    compute_src_quad,
    ensure_image_extension,
    format_transform_summary,
    render_dst_with_toolbar,
    save_warped_image,
    warp_perspective_image,
)


class TestPerspectiveTuner(unittest.TestCase):
    def test_rectify_foreshortened_trapezoid_into_uniform_rectangle(self):
        # Draw a white trapezoid (narrow top, wide bottom = 近大远小) on black 480x640 canvas
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        src_pts = compute_src_quad(
            640, 480,
            top_w_pct=40.0,
            bot_w_pct=90.0,
            top_y_pct=20.0,
            bot_y_pct=90.0,
            h_shift_pct=50.0,
            skew_pct=50.0,
        )
        cv2.fillConvexPoly(img, np.round(src_pts).astype(np.int32), (255, 255, 255))

        dst_pts = compute_dst_quad(640, 480, out_scale_pct=80.0, aspect_pct=100.0)
        warped, matrix = warp_perspective_image(img, src_pts, dst_pts, (640, 480))

        self.assertEqual(warped.shape, (480, 640, 3))
        self.assertEqual(matrix.shape, (3, 3))

        # Verify warped top-row white width equals warped bottom-row white width (uniform!)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        top_row = int(round(dst_pts[0][1] + 20))
        bot_row = int(round(dst_pts[2][1] - 20))
        top_span = int(np.sum(gray[top_row] > 128))
        bot_span = int(np.sum(gray[bot_row] > 128))
        expected_w = int(round(dst_pts[1][0] - dst_pts[0][0]))
        self.assertAlmostEqual(top_span, expected_w, delta=6)
        self.assertAlmostEqual(bot_span, expected_w, delta=6)

        summary = format_transform_summary(src_pts, dst_pts, matrix)
        self.assertIn("SRC_PTS", summary)
        self.assertIn("HOMOGRAPHY_MATRIX", summary)

    def test_save_warped_image_and_toolbar(self):
        warped = np.full((480, 640, 3), 120, dtype=np.uint8)
        canvas, hitboxes = render_dst_with_toolbar(warped, toast_text="Saved")
        self.assertGreater(canvas.shape[0], 480)
        self.assertIn("save_as", hitboxes)
        self.assertIn("save", hitboxes)

        with tempfile.TemporaryDirectory() as tmp:
            target = ensure_image_extension(Path(tmp) / "nested" / "custom_warped")
            saved = save_warped_image(target, warped)
            self.assertEqual(saved.suffix, ".png")
            self.assertTrue(saved.exists())
            loaded = cv2.imread(str(saved))
            self.assertEqual(loaded.shape, (480, 640, 3))


if __name__ == "__main__":
    unittest.main()
