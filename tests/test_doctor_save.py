import contextlib
import io
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from test_cu_local import cu, fake_profile


class DoctorSaveTests(unittest.TestCase):
    def test_failed_tool_probes_leave_working_defaults_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "config.json")
            saved = {"endpoint": "https://working.invalid/v1", "model": "working"}
            path.write_text(json.dumps(saved))
            with patch.object(cu, "STATE", tmp), patch.object(cu, "USER_CONFIG", str(path)), patch.object(
                cu, "list_models", return_value=[{"id": "test"}]
            ), patch.object(cu, "probe_responses", return_value={"ok": False, "reason": "HTTP 503"}), patch.object(
                cu, "probe_chat", return_value={"ok": False, "reason": "HTTP 503"}
            ), patch.object(cu, "find_plugin_manifest", return_value="fixture"), patch.object(
                cu, "load_cua_server"
            ), patch.object(cu, "load_model_cache", return_value=[fake_profile()]), contextlib.redirect_stdout(io.StringIO()):
                rc = cu.main(["doctor", "--endpoint", "https://candidate.invalid/v1", "--save"])
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(path.read_text()), saved)
