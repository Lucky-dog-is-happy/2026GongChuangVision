#!/usr/bin/env python3
"""Unit tests for zero-dependency YAML config loading and run_upper CLI override."""

import os
from pathlib import Path
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, "scripts"))

from polygon_zones import build_polygon_zone, serialize_zones_yaml
from upper_machine.main import build_parser
from upper_machine.yaml_config import load_yaml_file, parse_yaml_text


ROOT_DIR = Path(__file__).resolve().parent.parent


class TestYamlConfig(unittest.TestCase):
    def test_load_project_config_yaml(self):
        cfg = load_yaml_file(ROOT_DIR / "config.yaml")
        self.assertEqual(cfg["camera"]["qr_camera"], "4")
        self.assertEqual(cfg["camera"]["block_camera"], "/dev/video0")
        self.assertEqual(cfg["serial"]["port"], "/dev/ttyS1")
        self.assertEqual(cfg["obstacle"]["v_max"], 70)
        self.assertEqual(len(cfg["perspective"]["src_quad"]), 4)

    def test_parse_polygon_zones_yaml_roundtrip(self):
        z1 = build_polygon_zone(1, "lane_a", [(10, 20), (110, 20), (110, 120), (10, 120)])
        text = serialize_zones_yaml([z1], 640, 480, image_path="track_topdown.png")
        parsed = parse_yaml_text(text)
        self.assertEqual(parsed["image_width"], 640)
        self.assertEqual(parsed["zone_count"], 1)
        self.assertEqual(parsed["zones"][0]["name"], "lane_a")
        self.assertEqual(parsed["zones"][0]["points"], [[10, 20], [110, 20], [110, 120], [10, 120]])

    def test_yaml_defaults_and_cli_override(self):
        custom_cfg = parse_yaml_text(
            """
            camera:
              qr_camera: "2"
              no_qr: true
            serial:
              port: "/dev/ttyUSB9"
              baudrate: 921600
            mode:
              initial_mode: "ring"
            """
        )
        parser = build_parser(yaml_cfg=custom_cfg)
        args_default = parser.parse_args([])
        self.assertEqual(args_default.qr_camera, "2")
        self.assertTrue(args_default.no_qr)
        self.assertEqual(args_default.serial_port, "/dev/ttyUSB9")
        self.assertEqual(args_default.baudrate, 921600)
        self.assertEqual(args_default.mode, "ring")

        # Explicit CLI flags override YAML
        args_cli = parser.parse_args(["--serial-port", "/dev/ttyACM0", "--mode", "block"])
        self.assertEqual(args_cli.serial_port, "/dev/ttyACM0")
        self.assertEqual(args_cli.mode, "block")


if __name__ == "__main__":
    unittest.main()
