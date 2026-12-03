import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from test_cu_local import cu, fake_profile


class PrivateHomeTests(unittest.TestCase):
    def test_generated_home_is_private_with_default_umask_and_existing_cache(self):
        settings = SimpleNamespace(text_only=False, allow_shell=False, effort="low", api_key_env=None,
                                   shim_mode="native", idle_timeout=60)
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu, "STATE", tmp), patch.object(
            cu, "find_plugin_manifest", return_value="fixture"
        ), patch.object(cu, "load_cua_server", return_value={"command": "demo", "env": {"OPTION": "local"}}), patch.object(
            cu, "load_model_cache", return_value=[fake_profile()]
        ):
            old = os.umask(0o022)
            try:
                home, _ = cu.prepare_home(settings, "m", "https://test.invalid/v1", 32768)
                paths = [Path(home), Path(home, "config.toml"), Path(home, "catalog.json")]
                for path in paths:
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0)
                for path in paths:
                    path.chmod(0o755 if path.is_dir() else 0o644)
                cu.prepare_home(settings, "m", "https://test.invalid/v1", 32768)
                for path in paths:
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0)
            finally:
                os.umask(old)
