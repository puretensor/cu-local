import contextlib
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
from test_cu_local import cu

# Runs the real bench in its own process. sys.argv[0] is what bench starts as its worker.
BENCH = """
import importlib.util, signal, sys
spec = importlib.util.spec_from_file_location("cu_local", sys.argv[1])
cu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cu)
cu.screen_locked = lambda: False
cu._running = lambda app: False
signal.signal(signal.SIGHUP, getattr(signal, sys.argv[4]))
sys.argv[0] = sys.argv[2]
sys.exit(cu.main(["bench", "--endpoint", "http://test.invalid/v1", "--tasks", "finder", "--repeats", "1", "--out", sys.argv[3]]))
"""
# Like BENCH, but Ctrl-C lands in the middle of starting the worker: the child exists, Popen has not returned.
BENCH_CTRL_C = """
import importlib.util, os, signal, subprocess, sys, time
spec = importlib.util.spec_from_file_location("cu_local", sys.argv[1])
cu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cu)
cu.screen_locked = lambda: False
cu._running = lambda app: False
real = subprocess.Popen
class Launch(real):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        while not os.path.exists(os.path.join(os.path.dirname(sys.argv[2]), "pid")):
            time.sleep(0.01)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.2)  # the signal arrives here, before Popen returns
cu.subprocess.Popen = Launch
sys.argv[0] = sys.argv[2]
sys.exit(cu.main(["bench", "--endpoint", "http://test.invalid/v1", "--tasks", "finder", "--repeats", "1", "--out", sys.argv[3]]))
"""
WORKER = """
import os, pathlib, signal, sys, time
here = pathlib.Path(__file__)
def stop(*_):
    time.sleep(0.5)  # a real worker needs a moment to stop Codex and remove its files
    here.with_name("clean").write_text("")
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
here.with_name("pid").write_text(str(os.getpid()))
time.sleep(%s)
"""


class BenchHangupTests(unittest.TestCase):
    def bench(self, tmp, on_hangup, seconds):
        """Start a bench, wait until its worker runs, and send SIGHUP as a closing terminal does (twice)."""
        root = Path(tmp)
        (root / "worker.py").write_text(WORKER % seconds)
        script = Path(__file__).resolve().parents[1] / "cu_local.py"
        bench = subprocess.Popen([sys.executable, "-B", "-c", BENCH, str(script), str(root / "worker.py"), str(root / "out"), on_hangup],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            deadline = time.monotonic() + 20
            while not ((root / "pid").exists() and (root / "pid").read_text()) and time.monotonic() < deadline:
                time.sleep(0.02)
            worker = int((root / "pid").read_text())
            bench.send_signal(signal.SIGHUP)
            time.sleep(0.1)
            bench.send_signal(signal.SIGHUP)
            return bench.wait(20), worker
        finally:
            bench.kill()
            bench.wait()

    def test_closed_terminal_stops_the_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc, worker = self.bench(tmp, "SIG_DFL", 10)  # a worker that is left behind ends by itself
            self.assertEqual(rc, 128 + signal.SIGHUP)
            with self.assertRaises(ProcessLookupError):
                os.kill(worker, 0)
            self.assertTrue(Path(tmp, "clean").exists(), "the second hang-up cut the cleanup short")

    def test_nohup_bench_runs_to_the_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.bench(tmp, "SIG_IGN", 0.3)
            self.assertEqual(len(list(Path(tmp, "out").glob("*/results.json"))), 1)

    def test_signal_while_the_worker_is_being_started_still_stops_it(self):
        handlers, worker = {}, Mock(pid=42, poll=Mock(return_value=None))

        def launch(*_args, **_kwargs):
            handlers[signal.SIGTERM](signal.SIGTERM, None)  # Popen has forked, but not returned
            return worker

        with tempfile.TemporaryDirectory() as tmp, patch.object(cu.signal, "signal", side_effect=handlers.__setitem__), patch.object(
            cu.subprocess, "Popen", side_effect=launch
        ), patch.object(cu, "_kill_group") as kill, patch.object(cu, "_running", return_value=False), patch.object(
            cu, "screen_locked", return_value=False
        ), contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
            cu.main(["bench", "--tasks", "finder", "--repeats", "1", "--out", tmp])
        self.assertEqual(stop.exception.code, 128 + signal.SIGTERM)
        kill.assert_called_once_with(worker)

    def test_ctrl_c_while_the_worker_is_being_started_still_stops_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "worker.py").write_text(WORKER % 10)
            script = Path(__file__).resolve().parents[1] / "cu_local.py"
            bench = subprocess.run([sys.executable, "-B", "-c", BENCH_CTRL_C, str(script), str(root / "worker.py"), str(root / "out")],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            worker = int((root / "pid").read_text())
            try:
                time.sleep(1)  # a worker left behind keeps running; a stopped one is gone and has written "clean"
                self.assertTrue(Path(tmp, "clean").exists(), "the worker was left running")
                with self.assertRaises(ProcessLookupError):
                    os.kill(worker, 0)
                self.assertEqual(bench.returncode, 128 + signal.SIGINT)
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(worker, signal.SIGKILL)
