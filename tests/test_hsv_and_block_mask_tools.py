#!/usr/bin/env python3
"""Unit tests for hsv_picker.py, block_mask_viewer.py, and extract_block_masks_with_hsv."""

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

import block_mask_viewer
import hsv_picker
from upper_machine.detection import detect_blocks, extract_block_masks_with_hsv


class TestHsvPicker(unittest.TestCase):
    def test_sample_pixel_info_and_overlay(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[40, 80] = (0, 255, 255)  # Yellow in BGR -> HSV (30, 255, 255)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        info = hsv_picker.sample_pixel_info(frame, hsv, 80, 40)
        self.assertIsNotNone(info)
        self.assertEqual(info["x"], 80)
        self.assertEqual(info["y"], 40)
        self.assertEqual(info["bgr"], (0, 255, 255))
        self.assertEqual(info["hsv"], (30, 255, 255))

        self.assertIsNone(hsv_picker.sample_pixel_info(frame, hsv, -1, 10))
        self.assertIsNone(hsv_picker.sample_pixel_info(frame, hsv, 160, 10))
        self.assertIsNone(hsv_picker.sample_pixel_info(frame, hsv, 10, 120))

        orig_copy = frame.copy()
        rendered_idle = hsv_picker.render_pixel_overlay(frame, None)
        rendered_active = hsv_picker.render_pixel_overlay(frame, info, clicked_info=info, frozen=True)
        self.assertEqual(rendered_idle.shape, frame.shape)
        self.assertEqual(rendered_active.shape, frame.shape)
        # Input frame must not be mutated in place
        self.assertTrue(np.array_equal(frame, orig_copy))
        # Top-left HUD region should differ from pure black background
        self.assertGreater(int(np.count_nonzero(rendered_active[:60, :120])), 0)

    def test_compute_roi_hsv_stats_min_max_mean(self):
        hsv = np.zeros((100, 120, 3), dtype=np.uint8)
        hsv[20:30, 30:40] = (10, 50, 100)
        hsv[20:25, 30:40] = (20, 150, 200)

        stats = hsv_picker.compute_roi_hsv_stats(hsv, (30, 20, 10, 10))
        self.assertIsNotNone(stats)
        self.assertEqual(stats["rect"], (30, 20, 10, 10))
        self.assertEqual(stats["pixels"], 100)
        self.assertEqual(stats["min"], (10, 50, 100))
        self.assertEqual(stats["max"], (20, 150, 200))
        self.assertEqual(stats["mean"], (15.0, 100.0, 150.0))

        self.assertIsNone(hsv_picker.compute_roi_hsv_stats(hsv, (30, 20, 0, 10)))
        self.assertIsNone(hsv_picker.compute_roi_hsv_stats(hsv, (200, 200, 10, 10)))

        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        rendered = hsv_picker.render_pixel_overlay(
            frame, None, roi_selecting=False, roi_rect=stats["rect"], roi_stats=stats,
        )
        self.assertEqual(rendered.shape, frame.shape)


class TestBlockMaskExtraction(unittest.TestCase):
    def test_standard_mode_filters_noise_and_elongated_bar(self):
        frame = np.full((480, 640, 3), 240, dtype=np.uint8)
        # 1) Valid yellow circle (r=35)
        cv2.circle(frame, (200, 180), 35, (0, 255, 255), -1)
        # 2) Long thin yellow bar (fails circularity/aspect ratio)
        frame[100:115, 350:520] = (0, 255, 255)
        # 3) Tiny yellow speck (fails area/radius)
        frame[300:306, 300:306] = (0, 255, 255)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([17, 75, 70], dtype=np.uint8)
        upper = np.array([38, 255, 255], dtype=np.uint8)

        hsv_mask, logic_mask, blocks = extract_block_masks_with_hsv(
            hsv, lower, upper, frame=frame, logic_mode="standard", color_name="yellow",
        )

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].color, "yellow")
        self.assertAlmostEqual(blocks[0].cx, 200, delta=2)
        self.assertAlmostEqual(blocks[0].cy, 180, delta=2)

        # Pure HSV mask keeps the bar and speck; logic_mask removes both
        self.assertGreater(int(np.count_nonzero(hsv_mask[100:115, 350:520])), 1000)
        self.assertEqual(int(np.count_nonzero(logic_mask[100:115, 350:520])), 0)
        self.assertEqual(int(np.count_nonzero(logic_mask[298:308, 298:308])), 0)
        self.assertGreater(int(np.count_nonzero(logic_mask[145:215, 165:235])), 3000)

    def test_black_mode_rejects_hollow_ring_and_cutoff(self):
        frame = np.full((480, 640, 3), 235, dtype=np.uint8)
        # 1) Valid solid black circle above cutoff
        cv2.circle(frame, (180, 180), 35, (10, 10, 10), -1)
        # 2) Hollow black ring above cutoff (should fail core black ratio)
        cv2.circle(frame, (420, 180), 40, (10, 10, 10), 8)
        # 3) Solid black circle below vehicle cutoff y=320
        cv2.circle(frame, (300, 400), 35, (10, 10, 10), -1)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 0, 0], dtype=np.uint8)
        upper = np.array([180, 255, 58], dtype=np.uint8)

        hsv_mask, logic_mask, blocks = extract_block_masks_with_hsv(
            hsv, lower, upper, frame=frame, logic_mode="black", color_name="black",
        )

        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].color, "black")
        self.assertAlmostEqual(blocks[0].cx, 180, delta=2)
        # Pure HSV mask includes bottom circle and ring; logic_mask keeps only top-left solid circle
        self.assertGreater(int(np.count_nonzero(hsv_mask[360:440, 260:340])), 2000)
        self.assertEqual(int(np.count_nonzero(logic_mask[360:440, 260:340])), 0)
        self.assertEqual(int(np.count_nonzero(logic_mask[135:225, 375:465])), 0)

    def test_detect_blocks_regression_multi_color(self):
        frame = np.full((480, 640, 3), 240, dtype=np.uint8)
        cv2.circle(frame, (120, 160), 35, (0, 0, 220), -1)     # red
        cv2.circle(frame, (260, 160), 35, (0, 200, 0), -1)     # green
        cv2.circle(frame, (400, 160), 35, (220, 20, 20), -1)   # blue
        cv2.circle(frame, (520, 160), 35, (15, 15, 15), -1)    # black
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        blocks = detect_blocks(hsv, frame=frame)
        colors = {b.color for b in blocks}
        self.assertEqual(colors, {"red", "green", "blue", "black"})

    def test_dark_green_block_near_greenish_mat_not_missed_or_misclassified_as_black(self):
        frame = np.full((480, 640, 3), 210, dtype=np.uint8)
        # Low-saturation greenish-gray background mat in top-right corner (H≈63, S≈65, V≈82)
        cv2.fillPoly(frame, [np.array([[470, 0], [640, 0], [640, 145]])], (60, 82, 60))
        # Dark shaded green cylindrical block touching the mat boundary (H≈65, S≈172, V≈52, chroma=35)
        cv2.circle(frame, (540, 130), 65, (23, 52, 17), -1)
        # Real neutral/tinted low-V black block (V≈37, S≈83, chroma=12 <= 22)
        cv2.circle(frame, (200, 180), 45, (37, 25, 36), -1)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blocks = detect_blocks(hsv, frame=frame)
        colors = sorted(b.color for b in blocks)
        self.assertEqual(colors, ["black", "green"])
        green_blk = next(b for b in blocks if b.color == "green")
        self.assertAlmostEqual(green_blk.cx, 540, delta=4)
        self.assertAlmostEqual(green_blk.cy, 130, delta=4)

    def test_blue_block_with_ring_adhesion_recovered_via_high_s_split(self):
        frame = np.full((480, 640, 3), 210, dtype=np.uint8)
        # Low-saturation bluish-gray concentric rings & protruding ticks touching the blue block (S≈70, H≈110)
        cv2.circle(frame, (305, 200), 82, (115, 85, 80), 4)
        cv2.circle(frame, (305, 200), 70, (110, 80, 75), 6)
        for angle_deg in range(0, 360, 15):
            rad = np.deg2rad(angle_deg)
            x1 = int(305 + 62 * np.cos(rad))
            y1 = int(200 + 62 * np.sin(rad))
            x2 = int(305 + 88 * np.cos(rad))
            y2 = int(200 + 88 * np.sin(rad))
            cv2.line(frame, (x1, y1), (x2, y2), (112, 82, 76), 5)
        # High-saturation blue block core inside the ring
        cv2.circle(frame, (305, 200), 60, (130, 22, 15), -1)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blocks = detect_blocks(hsv, frame=frame)
        blue_blocks = [b for b in blocks if b.color == "blue"]
        self.assertEqual(len(blue_blocks), 1)
        self.assertAlmostEqual(blue_blocks[0].cx, 305, delta=3)
        self.assertAlmostEqual(blue_blocks[0].cy, 200, delta=3)
        self.assertAlmostEqual(blue_blocks[0].radius, 60, delta=5)


class TestBlockMaskViewerCli(unittest.TestCase):
    def test_cli_headless_saves_two_binary_masks(self):
        frame = np.full((480, 640, 3), 240, dtype=np.uint8)
        cv2.circle(frame, (220, 200), 35, (0, 220, 0), -1)  # green block
        frame[380:400, 100:350] = (0, 220, 0)               # green noise bar

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "sample.png"
            out_dir = tmp / "out"
            cv2.imwrite(str(img_path), frame)

            block_mask_viewer.main([
                "--image", str(img_path),
                "--lower", "46,55,35",
                "--upper", "78,255,255",
                "--save-dir", str(out_dir),
                "--no-gui",
            ])

            hsv_png = out_dir / "sample_hsv_mask.png"
            logic_png = out_dir / "sample_logic_mask.png"
            compare_png = out_dir / "sample_compare.png"
            self.assertTrue(hsv_png.is_file())
            self.assertTrue(logic_png.is_file())
            self.assertTrue(compare_png.is_file())

            m_hsv = cv2.imread(str(hsv_png), cv2.IMREAD_GRAYSCALE)
            m_logic = cv2.imread(str(logic_png), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(set(np.unique(m_hsv).tolist()), {0, 255})
            self.assertEqual(set(np.unique(m_logic).tolist()), {0, 255})
            self.assertGreater(int(np.count_nonzero(m_hsv[380:400, 100:350])), 3000)
            self.assertEqual(int(np.count_nonzero(m_logic[380:400, 100:350])), 0)

    def test_camera_mode_headless_with_mock_capture(self):
        frame = np.full((480, 640, 3), 240, dtype=np.uint8)
        cv2.circle(frame, (200, 180), 35, (0, 220, 0), -1)

        class FakeCap:
            def __init__(self, src):
                self.src = src
                self.released = False

            def isOpened(self):
                return True

            def set(self, _prop, _val):
                return True

            def read(self):
                return True, frame.copy()

            def release(self):
                self.released = True

        self.assertEqual(block_mask_viewer.parse_camera_src("2"), 2)
        self.assertEqual(block_mask_viewer.parse_camera_src("/dev/video0"), "/dev/video0")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "cam_out"
            with patch("block_mask_viewer.cv2.VideoCapture", return_value=FakeCap(2)) as mock_cap:
                block_mask_viewer.main([
                    "--camera", "2",
                    "--preset", "green",
                    "--flip-h",
                    "--save-dir", str(out_dir),
                    "--no-gui",
                ])
                mock_cap.assert_called_once_with(2)

            hsv_png = out_dir / "camera_frame_hsv_mask.png"
            logic_png = out_dir / "camera_frame_logic_mask.png"
            self.assertTrue(hsv_png.is_file())
            self.assertTrue(logic_png.is_file())
            m_logic = cv2.imread(str(logic_png), cv2.IMREAD_GRAYSCALE)
            # Horizontally flipped center x: 640 - 1 - 200 = 439
            self.assertEqual(int(m_logic[180, 439]), 255)
            self.assertEqual(int(m_logic[180, 200]), 0)


if __name__ == "__main__":
    unittest.main()
