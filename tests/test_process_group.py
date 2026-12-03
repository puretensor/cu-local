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
