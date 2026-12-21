import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from test_cu_local import cu


class BenchReportTests(unittest.TestCase):
    def bench(self, tmp, workers, *flags, config=None):
        """Run the bench with scripted workers: each is called with (argv, folder, stderr file) and returns the exit code.
        Returns the exit code or exception, what was printed, and results.json if there is one."""
        script, out = iter(workers), io.StringIO()

        def launch(argv, stdout, stderr, **_kwargs):
            work = next(script)
            folder = Path(argv[argv.index("-o") + 1]).parent
            return Mock(wait=Mock(side_effect=lambda timeout=None: work(folder, stdout, stderr)), poll=Mock(return_value=0))

        state = Path(tmp, "state")
        state.mkdir()
        if config is not None:
            (state / "config.json").write_text(config)
        with patch.object(cu, "STATE", str(state)), patch.object(cu, "USER_CONFIG", str(state / "config.json")), patch.object(
            cu.subprocess, "Popen", side_effect=launch
        ), patch.object(cu, "_running", return_value=False), patch.object(cu, "screen_locked", return_value=False), patch.object(
            cu, "_kill_group"
        ), patch.object(cu.signal, "signal"), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                result = cu.main(["bench", "--repeats", "1", "--out", str(Path(tmp, "out")), *flags])
            except (KeyboardInterrupt, SystemExit) as e:
                result = e
        reports = list(Path(tmp).glob("out/*/results.json"))
        return result, out.getvalue(), json.loads(reports[0].read_text()) if reports else None

    @staticmethod
    def solve(folder, stdout, _stderr):
        (folder / "renamed").mkdir()
        stdout.write('5\n[1]\nnull\n"x"\nnot json\n{"type":"turn.completed","usage":[1]}\n{"type":"item.completed","item":"x"}\n'
                     '{"type":"item.completed","item":{"type":"mcp_tool_call"}}\n'
                     '{"type":"turn.completed","usage":{"input_tokens":7,"output_tokens":3}}\n')
        stdout.flush()
        return 0

    @staticmethod
    def interrupt(*_):
        raise KeyboardInterrupt

    def test_stopped_bench_keeps_what_was_finished(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _, report = self.bench(tmp, [self.solve, self.interrupt], "--tasks", "finder,calculator")
        self.assertIsInstance(result, KeyboardInterrupt)
        self.assertEqual((report["passed"], report["total"], report["planned"]), (1, 1, 2))
        self.assertEqual(report["results"][0]["task"], "finder")

    def test_lines_that_are_no_events_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _, report = self.bench(tmp, [self.solve], "--tasks", "finder")
        self.assertEqual(result, 0)
        self.assertEqual([report["results"][0][k] for k in ("tool_calls", "input_tokens", "output_tokens")], [1, 7, 3])

    def test_failed_worker_says_why(self):
        def fail(_folder, _stdout, stderr):
            stderr.write("cu-local: probing...\ncu-local: no endpoint. Pass --endpoint URL\n")
            stderr.flush()
            return 1

        with tempfile.TemporaryDirectory() as tmp:
            result, out, _ = self.bench(tmp, [fail], "--tasks", "finder")
        self.assertEqual(result, 1)
        self.assertIn("exit 1: cu-local: no endpoint", out)
        self.assertNotIn("probing", out)

    def test_failed_turn_is_the_reason_and_not_a_note(self):
        def fail(_folder, stdout, stderr):
            stdout.write('{"type":"error","message":"retrying"}\n{"type":"turn.failed","error":{"message":"HTTP 400: no tools"}}\n')
            stderr.write("cu-local: using shim mode\n")
            stdout.flush(), stderr.flush()
            return 1

        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("exit 1: HTTP 400: no tools", self.bench(tmp, [fail], "--tasks", "finder")[1])

    def test_malformed_settings_stop_the_bench_before_the_first_task(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, out, _ = self.bench(tmp, [], "--endpoint", "http://test.invalid/v1", config='{"model": "m",}')
            self.assertFalse(Path(tmp, "out").exists())
        self.assertIsInstance(result, SystemExit)
        self.assertIn("cannot read", out)


class SuiteIsolationTests(unittest.TestCase):
    def test_tests_do_not_see_the_settings_of_whoever_runs_them(self):
        self.assertNotEqual(cu.STATE, str(Path.home() / ".cu-local"))
        self.assertFalse([n for n in cu.os.environ if n in ("CU_MODEL", "CU_ENDPOINT", "CU_CODEX") or n.lower().endswith("_proxy")])
