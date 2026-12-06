#!/usr/bin/env python3
"""Unit tests for MSG_TASK_RX (0x07), 5-per-boot limit, and TaskDisplay UI update."""

import os
from queue import Empty
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from upper_machine.comm.frame import RdlcFrame
from upper_machine.qr_code import parse_task_code
from upper_machine.serial_comm import (
    MAX_TASK_RX_PER_BOOT,
    MSG_TASK_RX,
    SerialSender,
    TaskRxLimiter,
)
from upper_machine.status_display import TaskDisplay


class TestTaskRxProtocol(unittest.TestCase):
    def test_decode_msg_task_rx_variants(self):
        """Decode UTF-8 with '+' and C null-padded 12-digit payloads."""
        sender = SerialSender(port="dummy", baudrate=115200)
        sender.link = MagicMock()

        f1 = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_TASK_RX]) + b"156+123+516+231")
        f2 = RdlcFrame(src=0x02, dst=0x01, payload=bytes([MSG_TASK_RX]) + b"321654412312\x00\x00")
        sender.link.receive.side_effect = [f1, f2, Empty()]

        events = sender.poll_events()
        self.assertEqual(events.task_codes, ["156+123+516+231", "321654412312"])

        tc1 = parse_task_code(events.task_codes[0])
        tc2 = parse_task_code(events.task_codes[1])
        self.assertTrue(tc1.valid)
        self.assertEqual(tc1.raw, "156+123+516+231")
        self.assertTrue(tc2.valid)
        self.assertEqual(tc2.raw, "321+654+412+312")

    def test_five_accepts_per_boot_and_ui_update(self):
        """Accept only 5 valid task-code updates per boot; invalid ones do not consume quota."""
        limiter = TaskRxLimiter(max_accepts=MAX_TASK_RX_PER_BOOT)
        display = TaskDisplay(width=640, height=480, fullscreen=False)
        self.assertEqual(limiter.max_accepts, 5)

        # Invalid payload should be rejected without consuming quota
        ok_bad, _, reason_bad = limiter.try_accept("999+000+123+456")
        self.assertFalse(ok_bad)
        self.assertEqual(reason_bad, "invalid")
        self.assertEqual(limiter.accepted_count, 0)
        self.assertIsNone(display.task_code)

        valid_codes = [
            "111+222+333+444",
            "123+456+654+321",
            "213+312+415+514",
            "345+123+612+321",
            "654+321+123+456",
        ]
        for idx, code in enumerate(valid_codes, start=1):
            ok, tc, reason = limiter.try_accept(code)
            self.assertTrue(ok)
            self.assertEqual(reason, "accepted")
            self.assertEqual(limiter.accepted_count, idx)
            display.set_task_code(tc.raw)
            self.assertEqual(display.task_code, code)

        # 6th and 7th valid payloads must be ignored for the remainder of the process lifetime
        ok_6, tc_6, reason_6 = limiter.try_accept("111+111+111+111")
        self.assertFalse(ok_6)
        self.assertIsNone(tc_6)
        self.assertEqual(reason_6, "limit_reached")
        self.assertEqual(limiter.accepted_count, 5)
        self.assertEqual(display.task_code, "654+321+123+456")

        # UI still renders cleanly
        img = display.render_frame()
        self.assertEqual(img.shape[:2], (480, 640))

    def test_lower_board_priority_over_qr_and_post_limit(self):
        """Lower board 0x07 overrides QR; QR reset clears active lock while keeping 5-per-boot quota."""
        limiter = TaskRxLimiter(max_accepts=5)
        self.assertFalse(limiter.active)
        self.assertFalse(limiter.has_accepted)

        # Before lower board sends anything, QR is allowed (active == False)
        ok1, tc1, _ = limiter.try_accept("156+123+516+231")
        self.assertTrue(ok1)
        self.assertTrue(limiter.active)
        self.assertTrue(limiter.has_accepted)
        self.assertEqual(tc1.raw, "156+123+516+231")

        # QR reset (0x06 / 'r') clears lower-board active lock so QR can rescan,
        # while keeping the per-boot accepted_count (1/5).
        limiter.reset_active()
        self.assertFalse(limiter.active)
        self.assertEqual(limiter.accepted_count, 1)

        for code in ("213+312+415+514", "321+654+412+312", "456+123+654+321", "654+321+123+456"):
            ok, _, _ = limiter.try_accept(code)
            self.assertTrue(ok)
            self.assertTrue(limiter.active)

        # After 5 accepts: 6th is ignored AND active remains True until a QR reset
        ok6, tc6, reason6 = limiter.try_accept("111+111+111+111")
        self.assertFalse(ok6)
        self.assertIsNone(tc6)
        self.assertEqual(reason6, "limit_reached")
        self.assertTrue(limiter.active)

        # Even after 5 accepts, QR reset still clears active so local QR can rescan
        limiter.reset_active()
        self.assertFalse(limiter.active)
        self.assertEqual(limiter.accepted_count, 5)


if __name__ == "__main__":
    unittest.main()
