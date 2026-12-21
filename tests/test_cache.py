import contextlib
import io
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from test_cu_local import cu


class ProbeRetryTests(unittest.TestCase):
    def test_outage_does_not_pin_auto_mode_after_recovery(self):
        settings = SimpleNamespace(endpoint="http://test.invalid/v1", shim="auto", api_key=None, effort="low")
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu, "STATE", tmp), patch.object(
            cu, "USER_CONFIG", str(Path(tmp, "config.json"))
        ), patch.object(cu, "probe_responses", side_effect=[
            {"ok": False, "reason": "HTTP 503"}, {"ok": True}
        ]) as probe:
            self.assertEqual(cu.decide_shim(settings, "m"), "shim")
            self.assertEqual(cu.decide_shim(settings, "m"), "native")
            self.assertEqual(cu.decide_shim(settings, "m"), "native")
            self.assertEqual(probe.call_count, 2)
            self.assertEqual(probe.call_args.kwargs["effort"], settings.effort)
            settings.effort, probe.side_effect = "none", [{"ok": False, "reason": "HTTP 400"}]
            self.assertEqual(cu.decide_shim(settings, "m"), "shim")  # its own answer, which must not replace the first
            settings.effort = "low"
            self.assertEqual(cu.decide_shim(settings, "m"), "native")

    def test_transient_probe_detail_is_not_written_to_the_terminal(self):
        settings = SimpleNamespace(endpoint="https://example.invalid/v1", shim="auto", api_key=None, effort="low")
        output = io.StringIO()
        with patch.object(cu, "load_user_config", return_value={}), patch.object(
            cu, "probe_responses", return_value={"ok": False, "reason": "unreachable: private diagnostic"}
        ), contextlib.redirect_stderr(output):
            self.assertEqual(cu.decide_shim(settings, "m"), "shim")
        self.assertNotIn("private diagnostic", output.getvalue())

    def test_silent_endpoint_is_not_asked_again_on_every_run(self):
        settings = SimpleNamespace(endpoint="http://test.invalid/v1", shim="auto", api_key=None, effort="low")
        for reason in ("no answer in 120 s", "HTTP 504"):
            output = io.StringIO()
            with self.subTest(reason=reason), tempfile.TemporaryDirectory() as tmp, patch.object(cu, "STATE", tmp), patch.object(
                cu, "USER_CONFIG", str(Path(tmp, "config.json"))
            ), patch.object(cu, "probe_responses", side_effect=[{"ok": False, "reason": reason}, {"ok": True}]) as probe, patch.object(
                cu.time, "time", return_value=1.8e9
            ) as clock, contextlib.redirect_stderr(output):
                self.assertEqual([cu.decide_shim(settings, "m") for _ in range(3)], ["shim"] * 3)
                self.assertEqual(probe.call_count, 1)
                self.assertEqual(output.getvalue().count("using shim mode"), 3)  # no run hides why
                clock.return_value += cu.PROBE_RETRY
                self.assertEqual([cu.decide_shim(settings, "m") for _ in range(2)], ["native"] * 2)
                self.assertEqual(probe.call_count, 2)

    def test_silent_server_is_told_apart_from_an_unreachable_one(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            url = "http://127.0.0.1:%d/v1" % server.getsockname()[1]
            self.assertEqual(cu.probe_outcome(cu.probe_responses(url, "m", timeout=0.2)), "slow")
        self.assertEqual(cu.probe_outcome(cu.probe_responses(url, "m", timeout=0.2)), "busy")
