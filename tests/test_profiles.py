import argparse
import unittest
from unittest.mock import patch
from test_cu_local import cu


class EndpointProfileTests(unittest.TestCase):
    def test_endpoint_and_model_overrides_scope_saved_defaults(self):
        saved = dict(endpoint="https://first.invalid/v1/", model="alpha", api_key_env="FIRST_KEY",
                     context=4096, shim="off", text_only=True)
        with patch.object(cu, "load_user_config", return_value=saved), patch.dict(cu.os.environ, {}, clear=True):
            def settings(**flags):
                return cu.Settings(argparse.Namespace(**flags))

            other = settings(endpoint="https://second.invalid/v1")
            self.assertIsNone(other.api_key_env)
            self.assertIsNone(other.model)
            self.assertEqual((other.context_for(None), other.shim, other.text_only), (None, "auto", False))
            same = settings(endpoint="https://first.invalid/v1")
            self.assertEqual((same.api_key_env, same.model, same.context_for(None)), ("FIRST_KEY", "alpha", 4096))
            model = settings(model="beta")
            self.assertEqual(model.api_key_env, "FIRST_KEY")
            self.assertEqual((model.context_for(None), model.shim, model.text_only), (None, "auto", False))
            self.assertEqual(settings(endpoint="https://second.invalid/v1", api_key_env="SECOND_KEY").api_key_env, "SECOND_KEY")

    def test_flags_override_saved_values_in_both_directions(self):
        for saved in (True, False):
            cfg = dict(endpoint="https://first.invalid/v1", model="alpha", text_only=saved, api_key_env="FIRST_KEY")
            with patch.object(cu, "load_user_config", return_value=cfg), patch.dict(cu.os.environ, {}, clear=True):
                for flag, result in ((None, saved), (True, True), (False, False)):
                    self.assertEqual(cu.Settings(argparse.Namespace(text_only=flag)).text_only, result)
                for flag, result in ((None, "FIRST_KEY"), ("OTHER", "OTHER"), ("", None)):
                    self.assertEqual(cu.Settings(argparse.Namespace(api_key_env=flag)).api_key_env, result)

    def test_doctor_recommends_explicit_key_and_keeps_known_context(self):
        import contextlib
        import io
        import json
        from pathlib import Path
        import tempfile
        from test_cu_local import fake_profile

        endpoint = "https://known.invalid/v1"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "config.json")
            path.write_text(json.dumps(dict(endpoint=endpoint, model="m", context=32768)))
            output = io.StringIO()
            with patch.object(cu, "STATE", tmp), patch.object(cu, "USER_CONFIG", str(path)), patch.object(
                cu, "list_models", return_value=[{"id": "m"}]
            ), patch.object(cu, "probe_chat", return_value={"ok": True, "seconds": 0}), patch.object(
                cu, "probe_responses", return_value={"ok": True, "seconds": 0}
            ), patch.object(cu, "find_plugin_manifest", return_value="demo"), patch.object(
                cu, "load_cua_server"
            ), patch.object(cu, "load_model_cache", return_value=[fake_profile()]), contextlib.redirect_stdout(output):
                cu.main(["doctor", "--endpoint", endpoint, "--api-key-env", "DEMO_KEY", "--save"])
            with self.subTest("recommendation"):
                self.assertIn("--api-key-env DEMO_KEY", output.getvalue())
            with self.subTest("saved context"):
                self.assertEqual(json.loads(path.read_text()).get("context"), 32768)
