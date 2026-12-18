"""Regression tests for serif ring digits (1/2/3), ring candidate ranking, and matte black blocks."""

import os
import unittest

import cv2
import numpy as np

from upper_machine.detection import detect_blocks, detect_rings
from upper_machine.digit import DigitClassifier, SERIF_GOLDEN_TEMPLATES_HEX


def _unpack_template(hex_data: str, *, tight: bool = True) -> np.ndarray:
    raw = bytes.fromhex(hex_data)
    tpl = (np.unpackbits(np.frombuffer(raw, dtype=np.uint8)).reshape((32, 32)) * 255).astype(np.uint8)
    if tight:
        ys, xs = np.where(tpl > 127)
        return tpl[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return tpl


class SerifDigitAndBlackBlockTests(unittest.TestCase):
    def setUp(self):
        self.clf = DigitClassifier()

    def test_serif_golden_templates_score_high_on_all_digits(self):
        for digit in (1, 2, 3):
            tpl = _unpack_template(SERIF_GOLDEN_TEMPLATES_HEX[digit])
            scores = self.clf.evaluate(tpl)
            self.assertEqual(max(scores, key=scores.get), digit)
            self.assertGreaterEqual(scores[digit], 0.85)

    def test_serif_3_with_thin_waist_is_not_penalized_as_digit_1(self):
        # Render serif 3 on a synthetic white-center black ring (r=75)
        frame = np.full((480, 640, 3), 235, dtype=np.uint8)
        cx, cy, r = 320, 220, 75
        cv2.circle(frame, (cx, cy), r, (20, 20, 20), 10)
        tpl = _unpack_template(SERIF_GOLDEN_TEMPLATES_HEX[3], tight=False)
        scaled = cv2.resize(tpl, (38, 38), interpolation=cv2.INTER_NEAREST)
        y1, y2 = cy - 19, cy + 19
        x1, x2 = cx - 19, cx + 19
        frame[y1:y2, x1:x2][scaled > 127] = (15, 15, 15)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        rings = detect_rings(frame, hsv, 25, 220, 40, param2=0.58, digit_classifier=self.clf, digit_min_conf=0.55)
        self.assertEqual(len(rings), 1)
        self.assertEqual(rings[0].digit_id, 3)
        self.assertGreaterEqual(rings[0].confidence, 0.70)

    def test_large_spurious_circle_does_not_displace_real_rings(self):
        frame = np.full((480, 640, 3), 235, dtype=np.uint8)
        # Spurious large dark circle (no digit) with radius > real rings
        cv2.circle(frame, (320, 240), 140, (25, 25, 25), 6)
        # Real ring 2 and ring 3 with smaller radius (r=75)
        for digit, cx, cy in ((2, 140, 170), (3, 500, 170)):
            cv2.circle(frame, (cx, cy), 75, (20, 20, 20), 9)
            tpl = cv2.resize(_unpack_template(SERIF_GOLDEN_TEMPLATES_HEX[digit], tight=False), (38, 38), interpolation=cv2.INTER_NEAREST)
            frame[cy - 19:cy + 19, cx - 19:cx + 19][tpl > 127] = (15, 15, 15)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        rings = detect_rings(frame, hsv, 25, 220, 40, param2=0.58, digit_classifier=self.clf, max_rings=3, digit_min_conf=0.55)
        self.assertEqual({r.digit_id for r in rings}, {2, 3})

    def test_matte_diffuse_black_block_detected_without_dark_green_false_positive(self):
        frame = np.full((480, 640, 3), 220, dtype=np.uint8)
        # Matte diffuse black block with V=62..64 (above primary V<=58, below BLACK_BROAD_V_MAX=72)
        cv2.circle(frame, (220, 180), 48, (62, 62, 62), -1)
        # Dark green block (V=52, S=172, high chroma) should be green, never black
        cv2.circle(frame, (460, 160), 48, (20, 52, 17), -1)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blocks = detect_blocks(hsv, frame=frame)
        self.assertEqual(sorted(b.color for b in blocks), ["black", "green"])

    def test_task_code_prior_integrates_skyblue_into_blue_when_only_3_present(self):
        frame = np.full((480, 640, 3), 230, dtype=np.uint8)
        # Sky-blue circle (B=163, G=99, R=42 -> H~106)
        cv2.circle(frame, (240, 180), 45, (163, 99, 42), -1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        no_prior = detect_blocks(hsv, frame=frame, target_colors=None)
        self.assertEqual([b.color for b in no_prior], ["sky-blue"])

        with_prior = detect_blocks(hsv, frame=frame, target_colors={1, 2, 3})
        self.assertEqual([b.color for b in with_prior], ["blue"])

    def test_real_new_images_rings_2_and_3_and_black_block(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for fn, expected_digits in [
            ("2E23E10F12839281605870BDBF037B0C.png", {2, 3}),
            ("3B1C236F90FF43EBFB71B051C9918D21.png", {3}),
            ("C87AF8607EE0CD345F792B2FDB41388B.png", {2, 3}),
        ]:
            path = os.path.join(root, "raw_images", fn)
            if not os.path.isfile(path):
                self.skipTest(f"Sample missing: {path}")
            img = cv2.imread(path)
            h, w = img.shape[:2]
            top = max(0, h - int(round(480 * (w / 640.0))))
            roi = cv2.resize(img[top:, :], (640, 480))
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            rings = detect_rings(roi, hsv, 25, 220, 40, param2=0.58, digit_classifier=self.clf, digit_min_conf=0.55)
            self.assertEqual({r.digit_id for r in rings}, expected_digits, msg=fn)

        blk_path = os.path.join(root, "raw_images", "1A98BEE471782E4419AC5FA6CA054A55.png")
        if os.path.isfile(blk_path):
            img = cv2.imread(blk_path)
            h, w = img.shape[:2]
            top = max(0, h - int(round(480 * (w / 640.0))))
            roi = cv2.resize(img[top:, :], (640, 480))
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            blocks = detect_blocks(hsv, frame=roi)
            self.assertIn("black", {b.color for b in blocks})

    def test_sideways_90deg_serif_digits_and_glare_deep_blue(self):
        frame = np.full((480, 640, 3), 235, dtype=np.uint8)
        for digit, cx, cy in ((2, 160, 200), (3, 460, 200)):
            cv2.circle(frame, (cx, cy), 75, (20, 20, 20), 9)
            tpl = cv2.rotate(
                cv2.resize(_unpack_template(SERIF_GOLDEN_TEMPLATES_HEX[digit], tight=False), (38, 38), interpolation=cv2.INTER_NEAREST),
                cv2.ROTATE_90_COUNTERCLOCKWISE,
            )
            frame[cy - 19:cy + 19, cx - 19:cx + 19][tpl > 127] = (15, 15, 15)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        rings = detect_rings(frame, hsv, 25, 220, 40, param2=0.58, digit_classifier=self.clf, digit_min_conf=0.55)
        self.assertEqual({r.digit_id for r in rings}, {2, 3})

        # Glare-lifted deep blue (H~112.7, R~56, G~73, B~123) should stay 'blue'
        blue_frame = np.full((480, 640, 3), 230, dtype=np.uint8)
        cv2.circle(blue_frame, (240, 180), 45, (123, 73, 56), -1)
        blks = detect_blocks(cv2.cvtColor(blue_frame, cv2.COLOR_BGR2HSV), frame=blue_frame)
        self.assertEqual([b.color for b in blks], ["blue"])

    def test_oblique_30deg_step_rotations_and_mirror_flips(self):
        # Synthetic 640x480 scene with rings 1, 2, 3 and one blank ring (must stay rejected)
        frame = np.full((480, 640, 3), 235, dtype=np.uint8)
        for digit, cx, cy in ((1, 130, 240), (2, 320, 240), (3, 510, 240)):
            cv2.circle(frame, (cx, cy), 68, (20, 20, 20), 9)
            tpl = cv2.resize(_unpack_template(SERIF_GOLDEN_TEMPLATES_HEX[digit], tight=False), (36, 36), interpolation=cv2.INTER_NEAREST)
            frame[cy - 18:cy + 18, cx - 18:cx + 18][tpl > 127] = (15, 15, 15)
        cv2.circle(frame, (320, 90), 55, (20, 20, 20), 8)  # Blank ring

        for angle in (30, 60, 150, 240, 330):
            M = cv2.getRotationMatrix2D((320.0, 240.0), angle, 1.0)
            cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
            nw = int(round(480 * sin_a + 640 * cos_a))
            nh = int(round(480 * cos_a + 640 * sin_a))
            M[0, 2] += (nw / 2.0) - 320.0
            M[1, 2] += (nh / 2.0) - 240.0
            rot = cv2.warpAffine(frame, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(235, 235, 235))
            rings = detect_rings(rot, cv2.cvtColor(rot, cv2.COLOR_BGR2HSV), 25, 220, 40, param2=0.58, digit_classifier=self.clf, max_rings=3, digit_min_conf=0.55)
            self.assertEqual({r.digit_id for r in rings}, {1, 2, 3}, msg=f"angle={angle}")

        for flip_code in (1, 0, -1):
            flipped = cv2.flip(frame, flip_code)
            rings = detect_rings(flipped, cv2.cvtColor(flipped, cv2.COLOR_BGR2HSV), 25, 220, 40, param2=0.58, digit_classifier=self.clf, max_rings=3, digit_min_conf=0.55)
            self.assertEqual({r.digit_id for r in rings}, {1, 2, 3}, msg=f"flip={flip_code}")

    def test_real_ring_photo_at_60deg_and_horizontal_flip(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "raw_images", "1797577087335.jpg")
        if not os.path.isfile(path):
            self.skipTest(f"Sample missing: {path}")
        img = cv2.imread(path)
        h, w = img.shape[:2]
        scale = 640.0 / max(h, w)
        base = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)

        bh, bw = base.shape[:2]
        M = cv2.getRotationMatrix2D((bw / 2.0, bh / 2.0), 60, 1.0)
        cos_a, sin_a = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(round(bh * sin_a + bw * cos_a)), int(round(bh * cos_a + bw * sin_a))
        M[0, 2] += (nw / 2.0) - bw / 2.0
        M[1, 2] += (nh / 2.0) - bh / 2.0
        rot60 = cv2.warpAffine(base, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=(220, 220, 220))
        rings_60 = detect_rings(rot60, cv2.cvtColor(rot60, cv2.COLOR_BGR2HSV), 25, 220, 40, param2=0.58, digit_classifier=self.clf, max_rings=3, digit_min_conf=0.55)
        self.assertEqual({r.digit_id for r in rings_60}, {2, 3})

        flipped_h = cv2.flip(base, 1)
        rings_fh = detect_rings(flipped_h, cv2.cvtColor(flipped_h, cv2.COLOR_BGR2HSV), 25, 220, 40, param2=0.58, digit_classifier=self.clf, max_rings=3, digit_min_conf=0.55)
        self.assertEqual({r.digit_id for r in rings_fh}, {2, 3})

    def test_glared_black_block_recovered_while_hollow_ring_stays_rejected(self):
        frame = np.full((480, 640, 3), 185, dtype=np.uint8)
        # Black block with specular glare cap (V=95 in core, dark rim V=50)
        cv2.circle(frame, (200, 200), 55, (50, 50, 50), -1)
        cv2.circle(frame, (200, 185), 24, (95, 95, 95), -1)
        # Hollow black ring (must still be rejected)
        cv2.circle(frame, (460, 200), 50, (25, 25, 25), 9)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        blocks = detect_blocks(hsv, frame=frame)
        self.assertEqual(len(blocks), 1)
        self.assertEqual(blocks[0].color, "black")
        self.assertAlmostEqual(blocks[0].cx, 200, delta=6)

    def test_portrait_glared_black_and_skyblue_blocks_detected(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for fn in ("1797577114583.jpg", "1797577114588.jpg"):
            path = os.path.join(root, "raw_images", fn)
            if not os.path.isfile(path):
                self.skipTest(f"Sample missing: {path}")
            img = cv2.imread(path)
            h, w = img.shape[:2]
            scale = min(640.0 / w, 480.0 / h)
            work = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
            blks = detect_blocks(cv2.cvtColor(work, cv2.COLOR_BGR2HSV), frame=work)
            colors = [b.color for b in blks]
            self.assertIn("black", colors, msg=fn)
            self.assertEqual(colors.count("sky-blue"), 2, msg=fn)


if __name__ == "__main__":
    unittest.main()
