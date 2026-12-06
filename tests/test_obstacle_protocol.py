#!/usr/bin/env python3
"""Unit tests for MSG_QR_CAM_MODE_CMD (0x08), MSG_OBSTACLE_ZONE (0x09), and CLI/YAML mode config."""

import os
from queue import Empty
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from upper_machine.comm.codec import RdlcCodec
from upper_machine.comm.frame import RdlcFrame
from upper_machine.main import build_parser
from upper_machine.serial_comm import (
    MSG_OBSTACLE_ZONE,
    MSG_QR_CAM_MODE_CMD,
    OBSTACLE_ZONE_MAX,
    OBSTACLE_ZONE_MIN,
    QR_CAM_MODE_OBSTACLE,
    QR_CAM_MODE_QR,
    SerialSender,
)
from upper_machine.yaml_config import parse_yaml_text


class TestObstacleProtocol(unittest.TestCase):
    def test_decode_qr_cam_mode_cmd(self):
        """Decode MSG_QR_CAM_MODE_CMD (0x08): 0=QR, 1=obstacle; ignore invalid/short payloads."""
        sender = SerialSender(port="dummy", baudrate=115200)
        sender.link = MagicMock()

        f_obs = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_QR_CAM_MODE_CMD, QR_CAM_MODE_OBSTACLE]))
        sender.link.receive.side_effect = [f_obs, Empty()]
        events = sender.poll_events()
        self.assertEqual(events.new_qr_cam_mode, QR_CAM_MODE_OBSTACLE)

        f_qr = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_QR_CAM_MODE_CMD, QR_CAM_MODE_QR]))
        sender.link.receive.side_effect = [f_qr, Empty()]
        events = sender.poll_events()
        self.assertEqual(events.new_qr_cam_mode, QR_CAM_MODE_QR)

        f_bad = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_QR_CAM_MODE_CMD, 0x02]))
        f_short = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_QR_CAM_MODE_CMD]))
        sender.link.receive.side_effect = [f_bad, f_short, Empty()]
        events = sender.poll_events()
        self.assertIsNone(events.new_qr_cam_mode)

    def test_send_obstacle_zone_valid_range(self):
        """Send MSG_OBSTACLE_ZONE (0x09) for zones 0..15 with valid RDLC framing."""
        sender = SerialSender(port="dummy", baudrate=115200)
        sender.link = MagicMock()
        codec = RdlcCodec()

        for zone in range(OBSTACLE_ZONE_MIN, OBSTACLE_ZONE_MAX + 1):
            sender.send_obstacle_zone(zone)
            args, kwargs = sender.link.send.call_args
            payload = args[0]
            self.assertEqual(payload, bytes([MSG_OBSTACLE_ZONE, zone]))
            self.assertEqual(kwargs.get("dst"), 0x02)
            self.assertEqual(kwargs.get("src"), 0x01)

            raw = codec.encode(0x01, 0x02, payload)
            decoded_frames = codec.feed(raw, strict=True)
            self.assertEqual(len(decoded_frames), 1)
            self.assertEqual(decoded_frames[0].payload, bytes([MSG_OBSTACLE_ZONE, zone]))

    def test_send_obstacle_zone_out_of_range_raises(self):
        """Reject obstacle zone IDs outside 0..15."""
        sender = SerialSender(port="dummy", baudrate=115200)
        sender.link = MagicMock()

        for bad_zone in (-1, 16, 255):
            with self.assertRaises(ValueError):
                sender.send_obstacle_zone(bad_zone)
        sender.link.send.assert_not_called()

    def test_qr_cam_mode_cli_and_yaml(self):
        """Verify --qr-cam-mode default, YAML default, and CLI override."""
        parser_default = build_parser()
        self.assertEqual(parser_default.parse_args([]).qr_cam_mode, "qr")
        self.assertEqual(
            parser_default.parse_args(["--qr-cam-mode", "obstacle"]).qr_cam_mode,
            "obstacle",
        )

        yaml_cfg = parse_yaml_text(
            """
            mode:
              initial_mode: "ring"
              initial_qr_cam_mode: "obstacle"
            """
        )
        parser_yaml = build_parser(yaml_cfg=yaml_cfg)
        self.assertEqual(parser_yaml.parse_args([]).qr_cam_mode, "obstacle")
        self.assertEqual(
            parser_yaml.parse_args(["--qr-cam-mode", "qr"]).qr_cam_mode,
            "qr",
        )


if __name__ == "__main__":
    unittest.main()
