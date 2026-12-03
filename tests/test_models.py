import contextlib
import io
import unittest
from unittest.mock import patch
from test_cu_local import cu, fake_profile


class ModelDiscoveryTests(unittest.TestCase):
    def test_empty_model_list_gives_an_actionable_diagnostic(self):
        with patch.object(cu, "load_user_config", return_value={}), patch.object(cu, "list_models", return_value=[]), patch.object(
            cu, "find_plugin_manifest", return_value="test"
        ), patch.object(cu, "load_cua_server"), patch.object(cu, "load_model_cache", return_value=[fake_profile()]):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(cu.main(["doctor", "--endpoint", "http://test.invalid/v1"]), 1)
            self.assertIn("--model", output.getvalue())
