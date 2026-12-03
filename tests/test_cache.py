import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from test_cu_local import cu


class ProbeRetryTests(unittest.TestCase):
    def test_outage_does_not_pin_auto_mode_after_recovery(self):
        settings = SimpleNamespace(endpoint="http://test.invalid/v1", shim="auto", api_key=None)
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu, "STATE", tmp), patch.object(
            cu, "USER_CONFIG", str(Path(tmp, "config.json"))
        ), patch.object(cu, "probe_responses", side_effect=[
            {"ok": False, "reason": "HTTP 503"}, {"ok": True}
        ]) as probe:
            self.assertEqual(cu.decide_shim(settings, "m"), "shim")
            self.assertEqual(cu.decide_shim(settings, "m"), "native")
            self.assertEqual(cu.decide_shim(settings, "m"), "native")
            self.assertEqual(probe.call_count, 2)

    def test_transient_probe_detail_is_not_written_to_the_terminal(self):
        import contextlib
        import io
        settings = SimpleNamespace(endpoint="https://example.invalid/v1", shim="auto", api_key=None)
        output = io.StringIO()
        with patch.object(cu, "load_user_config", return_value={}), patch.object(
            cu, "probe_responses", return_value={"ok": False, "reason": "unreachable: private diagnostic"}
        ), contextlib.redirect_stderr(output):
            self.assertEqual(cu.decide_shim(settings, "m"), "shim")
        self.assertNotIn("private diagnostic", output.getvalue())
