import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from test_cu_local import cu

# Runs _run_codex in its own process, with a stand-in for Codex that prints what it can read from stdin.
RUN = """
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("cu_local", sys.argv[1])
cu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cu)
sys.exit(cu._run_codex([sys.executable, "-c", "import sys; print(repr(sys.stdin.read()))", sys.argv[2]], dict(os.environ)))
"""


class StdinTests(unittest.TestCase):
    def test_piped_input_joins_the_task_only_on_request(self):
        script = Path(__file__).resolve().parents[1] / "cu_local.py"
        for task, seen in (("open Notes", ""), ("-", "open Mail\n")):
            with self.subTest(task=task):
                run = subprocess.run([sys.executable, "-B", "-c", RUN, str(script), task], input="open Mail\n",
                                     capture_output=True, text=True, timeout=30)
                self.assertEqual((run.returncode, run.stdout.strip()), (0, repr(seen)), run.stderr)
                self.assertEqual("not part of the task" in run.stderr, not seen)  # never dropped silently

    def test_bench_workers_never_wait_for_input(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            cu.subprocess, "Popen", return_value=Mock(wait=Mock(return_value=1), poll=Mock(return_value=1))
        ) as worker, patch.object(cu, "_running", return_value=False), patch.object(
            cu, "screen_locked", return_value=False
        ), patch.object(cu.signal, "signal"), contextlib.redirect_stdout(io.StringIO()):
            cu.main(["bench", "--tasks", "finder", "--repeats", "1", "--out", tmp])
        self.assertIs(worker.call_args.kwargs["stdin"], subprocess.DEVNULL)
