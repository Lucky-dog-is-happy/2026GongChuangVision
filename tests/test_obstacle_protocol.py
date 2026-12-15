#!/usr/bin/env python3
"""Unit tests for MSG_QR_CAM_MODE_CMD (0x08), MSG_OBSTACLE_ZONE (0x09), and CLI/YAML mode config."""

import json
import os
from pathlib import Path
from queue import Empty
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from upper_machine.comm.codec import RdlcCodec
from upper_machine.comm.frame import RdlcFrame
from upper_machine.main import build_parser, main as upper_main
from upper_machine.obstacle import ObstacleInfo
from upper_machine.serial_comm import (
    MSG_OBSTACLE_ZONE,
    MSG_QR_CAM_MODE_CMD,
    OBSTACLE_GRID_MAX,
    OBSTACLE_GRID_MIN,
    OBSTACLE_ZONE_MAX,
    OBSTACLE_ZONE_MIN,
    OBSTACLE_ZONE_TO_GRID,
    QR_CAM_MODE_OBSTACLE,
    QR_CAM_MODE_OBSTACLE_1,
    QR_CAM_MODE_OBSTACLE_2,
    QR_CAM_MODE_QR,
    SerialRxEvents,
    SerialSender,
    zone_id_to_grid,
)
from upper_machine.yaml_config import parse_yaml_text


class TestObstacleProtocol(unittest.TestCase):
    def test_decode_qr_cam_mode_cmd(self):
        """Decode MSG_QR_CAM_MODE_CMD (0x08): 0=QR, 1=start-zone1, 2=start-zone2; ignore invalid/short payloads."""
        sender = SerialSender(port="dummy", baudrate=115200)
        sender.link = MagicMock()

        f_obs1 = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_QR_CAM_MODE_CMD, QR_CAM_MODE_OBSTACLE_1]))
        sender.link.receive.side_effect = [f_obs1, Empty()]
        events = sender.poll_events()
        self.assertEqual(events.new_qr_cam_mode, QR_CAM_MODE_OBSTACLE)

        f_obs2 = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_QR_CAM_MODE_CMD, QR_CAM_MODE_OBSTACLE_2]))
        sender.link.receive.side_effect = [f_obs2, Empty()]
        events = sender.poll_events()
        self.assertEqual(events.new_qr_cam_mode, QR_CAM_MODE_OBSTACLE_2)

        f_qr = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_QR_CAM_MODE_CMD, QR_CAM_MODE_QR]))
        sender.link.receive.side_effect = [f_qr, Empty()]
        events = sender.poll_events()
        self.assertEqual(events.new_qr_cam_mode, QR_CAM_MODE_QR)

        f_bad = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_QR_CAM_MODE_CMD, 0x03]))
        f_short = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_QR_CAM_MODE_CMD]))
        sender.link.receive.side_effect = [f_bad, f_short, Empty()]
        events = sender.poll_events()
        self.assertIsNone(events.new_qr_cam_mode)

    def test_send_obstacle_zone_valid_range(self):
        """Send MSG_OBSTACLE_ZONE (0x09) for R1..R13 as [0x09, row, col] with valid RDLC framing."""
        expected_r_pos = {
            1: (3, 0),
            2: (4, 1),
            3: (4, 3),
            4: (3, 4),
            5: (1, 4),
            6: (0, 3),
            7: (0, 1),
            8: (1, 0),
            9: (2, 1),
            10: (3, 2),
            11: (2, 3),
            12: (1, 2),
            13: (2, 2),
        }
        sender = SerialSender(port="dummy", baudrate=115200)
        sender.link = MagicMock()
        codec = RdlcCodec()

        for zone in range(OBSTACLE_ZONE_MIN, OBSTACLE_ZONE_MAX + 1):
            row, col = expected_r_pos[zone]
            self.assertEqual(zone_id_to_grid(zone), (row, col))
            self.assertEqual(OBSTACLE_ZONE_TO_GRID[zone], (row, col))

            sender.send_obstacle_zone(zone)
            args, kwargs = sender.link.send.call_args
            payload = args[0]
            self.assertEqual(payload, bytes([MSG_OBSTACLE_ZONE, row, col]))
            self.assertEqual(kwargs.get("dst"), 0x02)
            self.assertEqual(kwargs.get("src"), 0x01)

            raw = codec.encode(0x01, 0x02, payload)
            decoded_frames = codec.feed(raw, strict=True)
            self.assertEqual(len(decoded_frames), 1)
            self.assertEqual(decoded_frames[0].payload, bytes([MSG_OBSTACLE_ZONE, row, col]))

    def test_send_obstacle_zone_out_of_range_raises(self):
        """Reject obstacle zone IDs outside R1..R13 (1..13) and out-of-range (row, col)."""
        sender = SerialSender(port="dummy", baudrate=115200)
        sender.link = MagicMock()

        for bad_zone in (-1, 0, 14, 16, 255):
            self.assertIsNone(zone_id_to_grid(bad_zone))
            with self.assertRaises(ValueError):
                sender.send_obstacle_zone(bad_zone)
        for bad_row, bad_col in ((-1, 0), (0, -1), (OBSTACLE_GRID_MAX + 1, 0), (0, OBSTACLE_GRID_MAX + 1)):
            with self.assertRaises(ValueError):
                sender.send_obstacle_grid(bad_row, bad_col)
        sender.link.send.assert_not_called()

        for r in range(OBSTACLE_GRID_MIN, OBSTACLE_GRID_MAX + 1):
            for c in range(OBSTACLE_GRID_MIN, OBSTACLE_GRID_MAX + 1):
                sender.send_obstacle_grid(r, c)
                self.assertEqual(sender.link.send.call_args.args[0], bytes([MSG_OBSTACLE_ZONE, r, c]))

    def test_qr_cam_mode_cli_and_yaml(self):
        """Verify --qr-cam-mode, dual start-zone calib/zones CLI args, and YAML defaults."""
        parser_default = build_parser()
        self.assertEqual(parser_default.parse_args([]).qr_cam_mode, "qr")
        self.assertEqual(
            parser_default.parse_args(["--qr-cam-mode", "obstacle"]).qr_cam_mode,
            "obstacle",
        )
        self.assertEqual(
            parser_default.parse_args(["--qr-cam-mode", "obstacle2"]).qr_cam_mode,
            "obstacle2",
        )

        yaml_cfg = parse_yaml_text(
            """
            mode:
              initial_mode: "ring"
              initial_qr_cam_mode: "obstacle2"
            start_zones:
              zone1:
                calib: "ipm_calibration1.json"
                zones: "track_zones1.yaml"
              zone2:
                calib: "ipm_calibration2.json"
                zones: "track_zones2.yaml"
            """
        )
        parser_yaml = build_parser(yaml_cfg=yaml_cfg)
        args_yaml = parser_yaml.parse_args([])
        self.assertEqual(args_yaml.qr_cam_mode, "obstacle2")
        self.assertEqual(args_yaml.calib, "ipm_calibration1.json")
        self.assertEqual(args_yaml.zones, "track_zones1.yaml")
        self.assertEqual(args_yaml.calib_2, "ipm_calibration2.json")
        self.assertEqual(args_yaml.zones_2, "track_zones2.yaml")
        self.assertEqual(
            parser_yaml.parse_args(["--qr-cam-mode", "qr", "--calib-2", "custom2.json", "--zones-2", "z2.yaml"]).calib_2,
            "custom2.json",
        )

    def test_main_loop_switches_obstacle_profiles_via_0x08_and_reports_zones(self):
        """0x08=1 and 0x08=2 switch between start zone 1 and 2 calib/zones configs and report distinct 0x09 zone IDs."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            calib_payload = {
                "dst_mode": "rect",
                "out_width": 640,
                "out_height": 480,
                "ref_width": 640,
                "ref_height": 480,
                "src_pts": [[0, 0], [639, 0], [639, 479], [0, 479]],
                "dst_pts": [[0, 0], [639, 0], [639, 479], [0, 479]],
            }
            c1 = tmp_dir / "ipm_calibration1.json"
            c2 = tmp_dir / "ipm_calibration2.json"
            c1.write_text(json.dumps(calib_payload), encoding="utf-8")
            c2.write_text(json.dumps(calib_payload), encoding="utf-8")

            z1 = tmp_dir / "track_zones1.yaml"
            z2 = tmp_dir / "track_zones2.yaml"
            z1.write_text(
                """
                image_width: 640
                image_height: 480
                zones:
                  - id: 3
                    name: "start1_zone3"
                    points:
                      - [100, 100]
                      - [300, 100]
                      - [300, 300]
                      - [100, 300]
                """,
                encoding="utf-8",
            )
            z2.write_text(
                """
                image_width: 640
                image_height: 480
                zones:
                  - id: 9
                    name: "start2_zone9"
                    points:
                      - [100, 100]
                      - [300, 100]
                      - [300, 300]
                      - [100, 300]
                """,
                encoding="utf-8",
            )

            fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cam_mock = MagicMock()
            cam_mock.start.return_value = True
            cam_mock.read.return_value = (True, fake_frame)

            sender_mock = MagicMock()
            sender_mock.link = MagicMock()
            sender_mock.poll_events.side_effect = [
                SerialRxEvents(new_qr_cam_mode=QR_CAM_MODE_OBSTACLE_1),
                SerialRxEvents(new_qr_cam_mode=QR_CAM_MODE_OBSTACLE_2),
                KeyboardInterrupt(),
            ]

            def fake_detect_obs(frame, cfg, homography, zones=None, max_obstacles=None):
                matched = zones[0] if zones else None
                return (
                    [
                        ObstacleInfo(
                            cx=200,
                            cy=190,
                            x=180,
                            y=150,
                            width=40,
                            height=80,
                            area=3200.0,
                            base_x=200,
                            base_y=230,
                            core_v=20.0,
                            rot_fill=0.9,
                            solidity=0.95,
                            topdown_xy=(200.0, 200.0),
                            zone_id=matched.zone_id if matched else None,
                            zone_name=matched.name if matched else None,
                        )
                    ],
                    frame.copy(),
                    np.zeros((480, 640), dtype=np.uint8),
                )

            with patch("upper_machine.main.ThreadedCamera", return_value=cam_mock), \
                 patch("upper_machine.main.init_qr_detector", return_value=MagicMock()), \
                 patch("upper_machine.main.SerialSender", return_value=sender_mock), \
                 patch("upper_machine.main.DigitClassifier", return_value=MagicMock()), \
                 patch("upper_machine.main.detect_black_obstacles", side_effect=fake_detect_obs), \
                 patch("upper_machine.main.time.time", side_effect=[10.0, 11.0, 12.0, 13.0]), \
                 patch("upper_machine.main.time.sleep"):
                upper_main([
                    "--no-show-cameras",
                    "--no-screen",
                    "--calib", str(c1),
                    "--zones", str(z1),
                    "--calib-2", str(c2),
                    "--zones-2", str(z2),
                ])

            sent_zones = [call.args[0] for call in sender_mock.send_obstacle_zone.call_args_list]
            self.assertEqual(sent_zones, [3, 9])


if __name__ == "__main__":
    unittest.main()
