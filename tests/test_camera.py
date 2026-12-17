"""Tests for ThreadedCamera V4L2/MJPG initialization behavior."""

import unittest
from unittest.mock import MagicMock, patch

import cv2

from upper_machine.camera import ThreadedCamera


class ThreadedCameraTests(unittest.TestCase):
    def test_linux_device_path_resolves_to_v4l2_index_and_sets_mjpg_before_size_and_fps(self):
        cap_mock = MagicMock()
        cap_mock.isOpened.return_value = True

        with patch("upper_machine.camera.sys.platform", "linux"), \
             patch("upper_machine.camera.os.path.realpath", return_value="/dev/video0"), \
             patch("upper_machine.camera.cv2.VideoCapture", return_value=cap_mock) as vc_mock:
            cam = ThreadedCamera("/dev/video0", width=640, height=480)

        vc_mock.assert_called_once_with(0, cv2.CAP_V4L2)
        expected_calls = [
            (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
            (cv2.CAP_PROP_FRAME_WIDTH, 640),
            (cv2.CAP_PROP_FRAME_HEIGHT, 480),
            (cv2.CAP_PROP_FPS, 30),
        ]
        actual_calls = [c.args for c in cap_mock.set.call_args_list]
        self.assertEqual(actual_calls, expected_calls)
        self.assertEqual(cam.fps, 30)

    def test_linux_symlink_resolves_via_realpath_to_v4l2_index(self):
        cap_mock = MagicMock()
        cap_mock.isOpened.return_value = True

        with patch("upper_machine.camera.sys.platform", "linux"), \
             patch("upper_machine.camera.os.path.realpath", return_value="/dev/video20"), \
             patch("upper_machine.camera.cv2.VideoCapture", return_value=cap_mock) as vc_mock:
            ThreadedCamera("/dev/v4l/by-id/usb-camera", width=640, height=480, fps=30)

        vc_mock.assert_called_once_with(20, cv2.CAP_V4L2)

    def test_start_retries_with_v4l2_when_initial_open_failed(self):
        closed_cap = MagicMock()
        closed_cap.isOpened.return_value = False
        opened_cap = MagicMock()
        opened_cap.isOpened.return_value = True
        opened_cap.read.return_value = (False, None)

        with patch("upper_machine.camera.sys.platform", "linux"), \
             patch("upper_machine.camera.cv2.VideoCapture", side_effect=[closed_cap, opened_cap]) as vc_mock:
            cam = ThreadedCamera(4, width=640, height=480, fps=30)
            ok = cam.start()
            cam.stop()

        self.assertTrue(ok)
        self.assertEqual(vc_mock.call_count, 2)
        self.assertEqual(vc_mock.call_args_list[0].args, (4, cv2.CAP_V4L2))
        self.assertEqual(vc_mock.call_args_list[1].args, (4, cv2.CAP_V4L2))
        self.assertEqual(
            [c.args for c in opened_cap.set.call_args_list],
            [
                (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG")),
                (cv2.CAP_PROP_FRAME_WIDTH, 640),
                (cv2.CAP_PROP_FRAME_HEIGHT, 480),
                (cv2.CAP_PROP_FPS, 30),
            ],
        )


if __name__ == "__main__":
    unittest.main()
