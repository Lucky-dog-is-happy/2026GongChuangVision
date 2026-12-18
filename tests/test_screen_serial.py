#!/usr/bin/env python3
"""Unit tests for direct TJC serial screen communication and HDMI default-off control."""

import os
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from upper_machine.main import build_parser, main as upper_main
from upper_machine.screen_serial import (
    ScreenSerialConfig,
    ScreenSerialDisplay,
    TJC_FRAME_END,
    encode_tjc_command,
    encode_tjc_text,
    encode_tjc_val,
    format_single_task_code,
    format_task_code_rows,
)
from upper_machine.serial_comm import SerialRxEvents
from upper_machine.yaml_config import load_yaml_file, parse_yaml_text

ROOT_DIR = Path(__file__).resolve().parent.parent


class FakeSerialPort:
    """In-memory serial port stub capturing transmitted TJC frames."""

    def __init__(self, port: str, baudrate: int, timeout: float = 0.1):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.is_open = True
        self.writes: list[bytes] = []

    def write(self, data: bytes) -> int:
        self.writes.append(bytes(data))
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


class TestScreenSerial(unittest.TestCase):
    def test_format_single_and_split_task_code(self):
        self.assertEqual(format_single_task_code(None), "--")
        self.assertEqual(format_single_task_code(""), "--")
        self.assertEqual(format_single_task_code("156+123+516+231"), "156+123+\r\n516+231")
        self.assertEqual(format_single_task_code("321654412312"), "321+654+\r\n412+312")
        self.assertEqual(format_single_task_code("156+123+516"), "156+123+\r\n516")
        self.assertEqual(format_single_task_code("156+123"), "156+123")
        self.assertEqual(len(format_single_task_code("12345+67890+12345+67890", max_len=20)), 20)

        self.assertEqual(format_task_code_rows(None), ("--", "--"))
        self.assertEqual(format_task_code_rows("156+123+516+231"), ("156+123", "516+231"))

    def test_tjc_encoding_and_escaping(self):
        cmd = encode_tjc_command("page 0")
        self.assertEqual(cmd, b"page 0" + TJC_FRAME_END)

        txt_utf8 = encode_tjc_text("t0", '156+"123"', encoding="utf-8")
        self.assertTrue(txt_utf8.endswith(TJC_FRAME_END))
        self.assertEqual(txt_utf8[:-3], b't0.txt="156+\\"123\\""')

        multiline_utf8 = encode_tjc_text("t0", "156+123+\r\n516+231", encoding="utf-8")
        self.assertEqual(multiline_utf8[:-3], b't0.txt="156+123+\\r516+231"')

        val_cmd = encode_tjc_val("n2", 7)
        self.assertEqual(val_cmd, b"n2.val=7" + TJC_FRAME_END)

    def test_screen_hmi_layout_dirty_updates(self):
        """Matches screen.HMI: t0 (task code), t4 (抓取), t2 (放置), utf-8."""
        ports: list[FakeSerialPort] = []

        def factory(port: str, baudrate: int, timeout: float = 0.1):
            p = FakeSerialPort(port, baudrate, timeout)
            ports.append(p)
            return p

        cfg = ScreenSerialConfig(port="/dev/ttyS3", baudrate=115200, init_commands=["page 0"])
        disp = ScreenSerialDisplay(cfg, serial_factory=factory)
        self.assertTrue(disp.open())
        self.assertEqual(ports[0].writes[0], TJC_FRAME_END)
        self.assertEqual(ports[0].writes[1], b"page 0" + TJC_FRAME_END)

        ports[0].writes.clear()
        self.assertTrue(disp.update(None, 0, 0, force=True))
        self.assertEqual(
            ports[0].writes,
            [
                encode_tjc_text("t0", "--", "utf-8"),
                encode_tjc_text("t4", "0", "utf-8"),
                encode_tjc_text("t2", "0", "utf-8"),
            ],
        )

        # Identical state -> dirty-check skips all writes
        ports[0].writes.clear()
        self.assertTrue(disp.update(None, 0, 0))
        self.assertEqual(ports[0].writes, [])

        # Update task code -> only t0 is sent (with TJC \r line break)
        self.assertTrue(disp.update("156+123+516+231", 0, 0))
        self.assertEqual(ports[0].writes, [encode_tjc_text("t0", "156+123+\r\n516+231", "utf-8")])

        # Update pick only -> only t4 is sent
        ports[0].writes.clear()
        self.assertTrue(disp.update("156+123+516+231", 2, 0))
        self.assertEqual(ports[0].writes, [encode_tjc_text("t4", "2", "utf-8")])

        # Update place only -> only t2 is sent
        ports[0].writes.clear()
        self.assertTrue(disp.update("156+123+516+231", 2, 1))
        self.assertEqual(ports[0].writes, [encode_tjc_text("t2", "1", "utf-8")])

        # Reset task code -> t0 returns to "--", t4/t2 untouched
        ports[0].writes.clear()
        self.assertTrue(disp.update(None, 2, 1))
        self.assertEqual(ports[0].writes, [encode_tjc_text("t0", "--", "utf-8")])

        disp.close()
        self.assertFalse(disp.is_open)

    def test_open_failure_does_not_raise(self):
        def bad_factory(**_kwargs):
            raise OSError("device not found")

        disp = ScreenSerialDisplay(ScreenSerialConfig(port="/dev/ttyMISSING"), serial_factory=bad_factory)
        self.assertFalse(disp.open())
        self.assertFalse(disp.is_open)
        self.assertFalse(disp.update("156+123+516+231", 1, 1))

    def test_config_yaml_and_cli_override(self):
        cfg = load_yaml_file(ROOT_DIR / "config.yaml")
        self.assertTrue(cfg["display"]["show_cameras"])
        self.assertTrue(cfg["display"]["no_display"])
        screen_cfg = ScreenSerialConfig.from_yaml_dict(cfg.get("screen_serial"))
        self.assertTrue(screen_cfg.enabled)
        self.assertEqual(screen_cfg.port, "/dev/ttyS3")
        self.assertEqual(screen_cfg.baudrate, 115200)
        self.assertEqual(screen_cfg.encoding, "utf-8")
        self.assertEqual(screen_cfg.task_obj, "t0")
        self.assertEqual(screen_cfg.task_max_len, 20)
        self.assertEqual(screen_cfg.placeholder, "--")
        self.assertEqual(screen_cfg.pick_obj, "t4")
        self.assertEqual(screen_cfg.pick_attr, "txt")
        self.assertEqual(screen_cfg.place_obj, "t2")
        self.assertEqual(screen_cfg.place_attr, "txt")

        # Project default: camera preview windows on, UI display (TaskDisplay) off, serial screen on
        project_parser = build_parser(yaml_cfg=cfg)
        project_args = project_parser.parse_args([])
        self.assertTrue(project_args.show_cameras)
        self.assertTrue(project_args.no_display)
        self.assertFalse(project_args.no_screen)
        self.assertFalse(project_parser.parse_args(["--no-show-cameras"]).show_cameras)
        self.assertFalse(project_parser.parse_args(["--no-preview"]).show_cameras)
        self.assertTrue(project_parser.parse_args(["--show-cameras"]).show_cameras)
        self.assertTrue(project_parser.parse_args(["--preview"]).show_cameras)
        self.assertFalse(project_parser.parse_args(["--hdmi"]).no_display)
        self.assertFalse(project_parser.parse_args(["--display"]).no_display)

        custom_cfg = parse_yaml_text(
            """
            display:
              show_cameras: false
              no_display: false
            screen_serial:
              enabled: false
              port: "/dev/ttyUSB2"
              baudrate: 9600
            """
        )
        parser = build_parser(yaml_cfg=custom_cfg)
        args_default = parser.parse_args([])
        self.assertFalse(args_default.show_cameras)
        self.assertFalse(args_default.no_display)
        self.assertTrue(args_default.no_screen)
        self.assertEqual(args_default.screen_port, "/dev/ttyUSB2")
        self.assertEqual(args_default.screen_baudrate, 9600)

        args_cli = parser.parse_args(
            ["--show-cameras", "--no-display", "--screen-port", "/dev/ttyS4", "--screen-baudrate", "115200"]
        )
        self.assertTrue(args_cli.show_cameras)
        self.assertTrue(args_cli.no_display)
        self.assertEqual(args_cli.screen_port, "/dev/ttyS4")
        self.assertEqual(args_cli.screen_baudrate, 115200)

    def test_main_loop_default_shows_cameras_skips_ui_display_and_updates_serial_screen(self):
        """By default, main() opens camera windows, skips TaskDisplay UI, and drives serial screen."""
        import numpy as np

        fake_port = FakeSerialPort("/dev/ttyS3", 115200)

        def fake_screen_init(self, config=None, serial_factory=None):
            self.config = config or ScreenSerialConfig()
            self._serial_factory = lambda port, baudrate, timeout=0.1: fake_port
            self._serial = None
            self._lock = threading.Lock()
            self._last_state = {}

        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cam_mock = MagicMock()
        cam_mock.start.return_value = True
        cam_mock.read.return_value = (True, fake_frame)

        sender_mock = MagicMock()
        sender_mock.link = MagicMock()
        sender_mock.poll_events.side_effect = [
            SerialRxEvents(task_codes=["156+123+516+231"], pick_delta=2, place_delta=1),
            SerialRxEvents(qr_reset=True),
        ]

        qr_detector_mock = MagicMock()
        qr_detector_mock.detectAndDecode.return_value = ([], None)

        with patch("upper_machine.main.ThreadedCamera", return_value=cam_mock), \
             patch("upper_machine.main.init_qr_detector", return_value=qr_detector_mock), \
             patch("upper_machine.main.SerialSender", return_value=sender_mock), \
             patch("upper_machine.main.DigitClassifier", return_value=MagicMock()), \
             patch.object(ScreenSerialDisplay, "__init__", fake_screen_init), \
             patch("upper_machine.main.cv2.namedWindow") as mock_named_win, \
             patch("upper_machine.main.cv2.imshow") as mock_imshow, \
             patch("upper_machine.main.cv2.destroyAllWindows") as mock_destroy, \
             patch("upper_machine.main.cv2.waitKey", side_effect=[ord("p"), 27]):
            upper_main(["--screen-port", "/dev/ttyS3"])

        window_names = [call.args[0] for call in mock_named_win.call_args_list]
        self.assertIn("QR / Obstacle Camera (ESC=quit, o=qr/obs, m=block/ring)", window_names)
        self.assertIn("Block/Ring Camera (ESC=quit, m=toggle mode, p=print)", window_names)
        self.assertNotIn("Task & Gripper Status Monitor", window_names)
        shown_windows = {call.args[0] for call in mock_imshow.call_args_list}
        self.assertIn("QR / Obstacle Camera (ESC=quit, o=qr/obs, m=block/ring)", shown_windows)
        self.assertIn("Block/Ring Camera (ESC=quit, m=toggle mode, p=print)", shown_windows)
        self.assertNotIn("Task & Gripper Status Monitor", shown_windows)
        # Verify both camera windows render FPS in the top-left corner (y=5..32, x=8..130)
        for win_name in (
            "QR / Obstacle Camera (ESC=quit, o=qr/obs, m=block/ring)",
            "Block/Ring Camera (ESC=quit, m=toggle mode, p=print)",
        ):
            frames = [call.args[1] for call in mock_imshow.call_args_list if call.args[0] == win_name]
            self.assertTrue(frames)
            self.assertGreater(int(np.count_nonzero(frames[-1][5:32, 8:130])), 20, msg=win_name)
        mock_destroy.assert_called_once()

        written = b"".join(fake_port.writes)
        self.assertIn(encode_tjc_text("t0", "156+123+\r\n516+231", "utf-8"), written)
        self.assertIn(encode_tjc_text("t4", "2", "utf-8"), written)
        self.assertIn(encode_tjc_text("t2", "1", "utf-8"), written)
        # Initial "--" + reset "--" after 0x06 qr_reset
        self.assertGreaterEqual(written.count(encode_tjc_text("t0", "--", "utf-8")), 2)
        self.assertFalse(fake_port.is_open)

    def test_main_loop_no_show_cameras_headless_skips_gui_and_updates_serial_screen(self):
        """Passing --no-show-cameras runs headlessly without OpenCV windows/waitKey and drives serial screen."""
        import numpy as np

        fake_port = FakeSerialPort("/dev/ttyS3", 115200)

        def fake_screen_init(self, config=None, serial_factory=None):
            self.config = config or ScreenSerialConfig()
            self._serial_factory = lambda port, baudrate, timeout=0.1: fake_port
            self._serial = None
            self._lock = threading.Lock()
            self._last_state = {}

        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cam_mock = MagicMock()
        cam_mock.start.return_value = True
        cam_mock.read.return_value = (True, fake_frame)

        sender_mock = MagicMock()
        sender_mock.link = MagicMock()
        sender_mock.poll_events.side_effect = [
            SerialRxEvents(task_codes=["156+123+516+231"], pick_delta=2, place_delta=1),
            SerialRxEvents(qr_reset=True),
            KeyboardInterrupt(),
        ]

        qr_detector_mock = MagicMock()
        qr_detector_mock.detectAndDecode.return_value = ([], None)

        with patch("upper_machine.main.ThreadedCamera", return_value=cam_mock), \
             patch("upper_machine.main.init_qr_detector", return_value=qr_detector_mock), \
             patch("upper_machine.main.SerialSender", return_value=sender_mock), \
             patch("upper_machine.main.DigitClassifier", return_value=MagicMock()), \
             patch.object(ScreenSerialDisplay, "__init__", fake_screen_init), \
             patch("upper_machine.main.time.sleep"), \
             patch("upper_machine.main.cv2.namedWindow") as mock_named_win, \
             patch("upper_machine.main.cv2.imshow") as mock_imshow, \
             patch("upper_machine.main.cv2.destroyAllWindows") as mock_destroy, \
             patch("upper_machine.main.cv2.waitKey") as mock_waitkey:
            upper_main(["--no-show-cameras", "--screen-port", "/dev/ttyS3"])

        mock_named_win.assert_not_called()
        mock_imshow.assert_not_called()
        mock_waitkey.assert_not_called()
        mock_destroy.assert_not_called()

        written = b"".join(fake_port.writes)
        self.assertIn(encode_tjc_text("t0", "156+123+\r\n516+231", "utf-8"), written)
        self.assertIn(encode_tjc_text("t4", "2", "utf-8"), written)
        self.assertIn(encode_tjc_text("t2", "1", "utf-8"), written)
        self.assertGreaterEqual(written.count(encode_tjc_text("t0", "--", "utf-8")), 2)
        self.assertFalse(fake_port.is_open)

    def test_main_loop_hdmi_flag_enables_ui_display_and_serial_screen(self):
        """Passing --hdmi (or --display) enables TaskDisplay UI alongside camera windows and serial screen."""
        import numpy as np

        fake_port = FakeSerialPort("/dev/ttyS3", 115200)

        def fake_screen_init(self, config=None, serial_factory=None):
            self.config = config or ScreenSerialConfig()
            self._serial_factory = lambda port, baudrate, timeout=0.1: fake_port
            self._serial = None
            self._lock = threading.Lock()
            self._last_state = {}

        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cam_mock = MagicMock()
        cam_mock.start.return_value = True
        cam_mock.read.return_value = (True, fake_frame)

        sender_mock = MagicMock()
        sender_mock.link = MagicMock()
        sender_mock.poll_events.side_effect = [
            SerialRxEvents(task_codes=["156+123+516+231"], pick_delta=1, place_delta=3),
            SerialRxEvents(),
        ]

        with patch("upper_machine.main.ThreadedCamera", return_value=cam_mock), \
             patch("upper_machine.main.SerialSender", return_value=sender_mock), \
             patch("upper_machine.main.DigitClassifier", return_value=MagicMock()), \
             patch.object(ScreenSerialDisplay, "__init__", fake_screen_init), \
             patch("upper_machine.main.cv2.namedWindow") as mock_named_win, \
             patch("upper_machine.main.cv2.setWindowProperty"), \
             patch("upper_machine.main.cv2.imshow") as mock_imshow, \
             patch("upper_machine.main.cv2.destroyAllWindows") as mock_destroy, \
             patch("upper_machine.main.cv2.waitKey", side_effect=[ord("p"), 27]):
            upper_main(["--hdmi", "--no-qr", "--screen-port", "/dev/ttyS3"])

        window_names = [call.args[0] for call in mock_named_win.call_args_list]
        self.assertIn("Block/Ring Camera (ESC=quit, m=toggle mode, p=print)", window_names)
        self.assertIn("Task & Gripper Status Monitor", window_names)
        self.assertGreaterEqual(mock_imshow.call_count, 2)
        mock_destroy.assert_called_once()

        written = b"".join(fake_port.writes)
        self.assertIn(encode_tjc_text("t0", "156+123+\r\n516+231", "utf-8"), written)
        self.assertIn(encode_tjc_text("t4", "1", "utf-8"), written)
        self.assertIn(encode_tjc_text("t2", "3", "utf-8"), written)
        self.assertFalse(fake_port.is_open)

    def test_fps_counter_and_top_left_overlay_do_not_overlap_task_code(self):
        """FpsCounter computes smooth FPS and draw_fps stays above draw_task_code text."""
        import numpy as np
        from upper_machine.config import TaskCode
        from upper_machine.display import FpsCounter, draw_fps, draw_task_code

        ticks = iter([10.0, 10.05, 10.10, 10.15])
        counter = FpsCounter(window_size=10, clock=lambda: next(ticks))
        self.assertEqual(counter.tick(), 0.0)
        self.assertAlmostEqual(counter.tick(), 20.0, places=3)
        self.assertAlmostEqual(counter.tick(), 20.0, places=3)
        self.assertAlmostEqual(counter.tick(), 20.0, places=3)

        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_fps(canvas, 29.8)
        # Top-left FPS pixels live inside y=[5, 32], leaving y>=36 clear for draw_task_code
        self.assertGreater(int(np.count_nonzero(canvas[5:32, 8:140])), 30)
        self.assertEqual(int(np.count_nonzero(canvas[35:120, :])), 0)

        tc_only = np.zeros((480, 640, 3), dtype=np.uint8)
        draw_task_code(tc_only, TaskCode(raw="156+123+516+231", batch1_colors=[1, 5, 6], batch1_positions=[1, 2, 3], batch2_colors=[5, 1, 6], batch2_positions=[2, 3, 1], valid=True))
        self.assertEqual(int(np.count_nonzero(tc_only[:32, :])), 0)


if __name__ == "__main__":
    unittest.main()
