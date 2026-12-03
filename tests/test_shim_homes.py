from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from test_cu_local import cu, fake_profile


class ShimHomeLifetimeTests(unittest.TestCase):
    def test_ending_a_shim_run_cannot_remove_a_native_home_with_the_same_settings(self):
        settings = SimpleNamespace(text_only=False, allow_shell=False, effort="low", api_key_env=None,
                                   shim_mode="native", idle_timeout=60)
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu, "STATE", tmp), patch.object(
            cu, "find_plugin_manifest", return_value="fixture"
        ), patch.object(cu, "load_cua_server", return_value={"command": "fixture"}), patch.object(
            cu, "load_model_cache", return_value=[fake_profile()]
        ):
            url = "http://127.0.0.1:8077/v1"
            native, _ = cu.prepare_home(settings, "m", url, 32768)
            record = Path(native, "session")
            record.write_text("still in use")
            settings.shim_mode = "shim"
            shim, _ = cu.prepare_home(settings, "m", url, 32768)
            shutil.rmtree(shim)  # Normal cmd_run cleanup after the shim stops.
            self.assertTrue(record.exists())
            with patch.object(cu.os.path, "getmtime", return_value=0):
                cu._prune_homes(str(Path(native).parent), keep=native)
            self.assertEqual(record.read_text(), "still in use")
