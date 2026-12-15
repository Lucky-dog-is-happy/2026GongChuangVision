#!/usr/bin/env python3
"""Unit tests for polygon_zones.py polygon geometry and YAML export."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from polygon_zones import (
    build_parser as poly_build_parser,
    build_polygon_zone,
    ensure_yaml_extension,
    render_polygon_editor,
    resolve_zone_output_path,
    save_zones_yaml,
    serialize_zones_yaml,
)


class TestPolygonZones(unittest.TestCase):
    def test_build_polygon_zone_geometry(self):
        pts = [(100, 100), (300, 100), (300, 200), (100, 200)]
        zone = build_polygon_zone(1, "pick_area", pts)
        self.assertEqual(zone.zone_id, 1)
        self.assertEqual(zone.name, "pick_area")
        self.assertAlmostEqual(zone.area_px, 20000.0, delta=1.0)
        self.assertEqual(zone.bbox, (100, 100, 201, 101))
        self.assertEqual(zone.centroid, (200, 150))

        with self.assertRaises(ValueError):
            build_polygon_zone(2, "bad", [(0, 0), (10, 10)])

    def test_serialize_and_save_yaml(self):
        z1 = build_polygon_zone(1, "left_lane", [(0, 0), (320, 0), (320, 240), (0, 240)])
        z2 = build_polygon_zone(2, "right_lane", [(320, 0), (640, 0), (640, 480), (320, 480)])

        yaml_text = serialize_zones_yaml([z1, z2], 640, 480, image_path="warped.png")
        self.assertIn('image_path: "warped.png"', yaml_text)
        self.assertIn("zone_count: 2", yaml_text)
        self.assertIn('name: "left_lane"', yaml_text)
        self.assertIn("normalized_points:", yaml_text)
        self.assertIn("- [0.500000, 0.500000]", yaml_text)

        with tempfile.TemporaryDirectory() as tmp:
            out = ensure_yaml_extension(Path(tmp) / "sub" / "my_zones")
            saved = save_zones_yaml(out, [z1, z2], 640, 480, image_path="warped.png")
            self.assertEqual(saved.suffix, ".yaml")
            self.assertTrue(saved.exists())
            self.assertEqual(saved.read_text(encoding="utf-8"), yaml_text)

    def test_render_polygon_editor_toolbar(self):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        z1 = build_polygon_zone(1, "zone_1", [(50, 50), (150, 50), (150, 150)])
        canvas, hitboxes = render_polygon_editor(img, [z1], [(200, 200), (260, 200)], (240, 240))
        self.assertGreater(canvas.shape[0], 480)
        for key in ("finish", "rename", "clear", "delete", "save", "save_as"):
            self.assertIn(key, hitboxes)

    def test_start_zone_prompt_and_output_path_resolution(self):
        parser = poly_build_parser()
        with patch("builtins.input", side_effect=["x", "2"]):
            slot, out_path = resolve_zone_output_path(parser.parse_args([]), interactive=True)
        self.assertEqual(slot, 2)
        self.assertEqual(out_path, Path("track_zones2.yaml"))

        with patch("builtins.input", side_effect=AssertionError("should not prompt")):
            slot1, out1 = resolve_zone_output_path(
                parser.parse_args(["--start-zone", "1"]),
                interactive=True,
            )
        self.assertEqual(slot1, 1)
        self.assertEqual(out1, Path("track_zones1.yaml"))

        with patch("builtins.input", side_effect=AssertionError("should not prompt")):
            slot_o, out_o = resolve_zone_output_path(
                parser.parse_args(["--output", "custom.yaml"]),
                interactive=True,
            )
        self.assertIsNone(slot_o)
        self.assertEqual(out_o, Path("custom.yaml"))


if __name__ == "__main__":
    unittest.main()
