import contextlib
import io
import os
import tempfile
import unittest
from unittest.mock import patch
from test_cu_local import cu


class BenchPlanTests(unittest.TestCase):
    def test_reject_invalid_or_empty_plan_before_any_app_or_filesystem_work(self):
        for flags in (["--repeats", "0"], ["--repeats", "-2"], ["--tasks", "  ,  "],
                      ["--tasks", "finder,finder"], ["--timeout", "0"]):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp, patch.object(
                cu, "_running", return_value=False
            ), patch.object(cu, "screen_locked", return_value=True), patch.object(
                cu.signal, "signal"
            ), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as err:
                    cu.main(["bench", "--out", tmp] + flags)
                self.assertNotEqual(err.exception.code, 0)
                self.assertEqual(os.listdir(tmp), [])
