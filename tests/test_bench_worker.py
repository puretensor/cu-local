import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from test_cu_local import cu


class BenchWorkerTests(unittest.TestCase):
    def test_failed_worker_cannot_pass_from_leftover_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            def failed_worker(argv, **kwargs):
                Path(argv[argv.index("-o") + 1]).write_text("441052127")
                return Mock(wait=Mock(return_value=3), poll=Mock(return_value=3))

            with patch.object(cu.subprocess, "Popen", side_effect=failed_worker), patch.object(
                cu, "_running", return_value=False
            ), patch.object(cu, "screen_locked", return_value=False), patch.object(
                cu.signal, "signal"
            ), contextlib.redirect_stdout(io.StringIO()):
                rc = cu.main(["bench", "--tasks", "calculator", "--repeats", "1", "--out", tmp])
            report = json.loads(next(Path(tmp).glob("*/results.json")).read_text())
            self.assertEqual((rc, report["passed"], report["results"][0]["rc"]), (1, 0, 3))
