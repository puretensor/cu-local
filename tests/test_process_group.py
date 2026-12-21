import signal
import unittest
from unittest.mock import Mock, patch
from test_cu_local import cu


class ProcessGroupTests(unittest.TestCase):
    def test_leader_exit_does_not_end_cleanup_of_surviving_group(self):
        proc = Mock(pid=42)
        group_exists = True
        signals = []

        def send(group, sig):
            nonlocal group_exists
            self.assertEqual(group, proc.pid)
            if not group_exists:
                raise ProcessLookupError
            signals.append(sig)
            if sig == signal.SIGKILL:
                group_exists = False

        with patch.object(cu.os, "killpg", side_effect=send), patch.object(cu.time, "monotonic", side_effect=[1, 12, 13]), patch.object(cu.time, "sleep"):
            cu._kill_group(proc)
        self.assertIn(signal.SIGKILL, signals)
        self.assertFalse(group_exists)

    def kill(self, *replies):
        """Run _kill_group against scripted killpg results (the last one repeats). Returns signals sent and seconds taken."""
        now, sent = [0.0], []

        def killpg(_group, sig):
            sent.append(sig)
            reply = replies[min(len(sent), len(replies)) - 1]
            if reply:
                raise reply

        with patch.object(cu.os, "killpg", side_effect=killpg), patch.object(
            cu.time, "monotonic", side_effect=lambda: now[0]
        ), patch.object(cu.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)):
            cu._kill_group(Mock(pid=42))
        return sent, now[0]

    def test_exiting_members_on_macos_do_not_abort_the_bench(self):
        # macOS answers EPERM, not ESRCH, while the only members left are zombies or exiting.
        for replies in ((PermissionError,), (None, PermissionError), (None, None, PermissionError, ProcessLookupError)):
            with self.subTest(replies=replies):
                self.assertLess(self.kill(*replies)[1], 2)

    def test_member_missed_by_one_poll_still_gets_sigkill(self):
        self.assertEqual(self.kill(None, PermissionError, None)[0][-1], signal.SIGKILL)

    def test_interrupted_wait_still_kills_the_group(self):
        sent = []
        with patch.object(cu.os, "killpg", side_effect=lambda _g, sig: sent.append(sig)), patch.object(
            cu.time, "sleep", side_effect=KeyboardInterrupt
        ), self.assertRaises(KeyboardInterrupt):
            cu._kill_group(Mock(pid=42))
        self.assertEqual(sent[-1], signal.SIGKILL)
