import argparse
import contextlib
import io
import unittest
from unittest.mock import patch
from test_cu_local import cu, fake_profile

KEY = "fake/key+0123456789"


class ApiKeyTests(unittest.TestCase):
    def test_line_ending_from_an_env_file_is_dropped(self):
        for value in (KEY + "\r", KEY + "\r\n", " %s\n" % KEY):
            with self.subTest(value=value), patch.dict(cu.os.environ, {"BOX_KEY": value}):
                self.assertEqual(cu.read_api_key("BOX_KEY"), KEY)
        with patch.dict(cu.os.environ, {}, clear=True):
            self.assertIsNone(cu.read_api_key("BOX_KEY"))
            self.assertIsNone(cu.read_api_key(None))

    def test_unusable_key_is_never_printed(self):
        for command in (["doctor", "--endpoint"], ["run", "--endpoint"], ["shim", "--upstream"]):
            out = io.StringIO()
            with self.subTest(command=command), patch.dict(cu.os.environ, {"BOX_KEY": KEY + "\r\n" + KEY}, clear=True), patch.object(
                cu, "load_user_config", return_value={}
            ), patch.object(cu, "codex_binary", return_value=cu.sys.executable), patch.object(
                cu, "find_plugin_manifest", return_value="test"
            ), patch.object(cu, "load_cua_server"), patch.object(
                cu, "load_model_cache", return_value=[fake_profile()]
            ), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), self.assertRaises(SystemExit):
                cu.main(command + ["http://127.0.0.1:9/v1", "--api-key-env", "BOX_KEY"] + (["task"] if command[0] == "run" else []))
            self.assertIn("$BOX_KEY", out.getvalue())
            self.assertNotIn(KEY, out.getvalue())

    def test_codex_gets_the_same_key_that_doctor_checked(self):
        ns = argparse.Namespace(endpoint="http://test.invalid/v1", model="m", api_key_env="BOX_KEY", shim="off",
                                task="t", cwd=None, verbose=False)
        with patch.dict(cu.os.environ, {"BOX_KEY": KEY + "\r"}), patch.object(cu, "load_user_config", return_value={}), patch.object(
            cu, "codex_binary", return_value=cu.sys.executable
        ), patch.object(cu, "resolve_model", return_value=("m", 32768)), patch.object(
            cu, "prepare_home", return_value=("home", "work")
        ), patch.object(cu, "_run_codex", return_value=0) as run:
            cu.cmd_run(ns, [])
        self.assertEqual(run.call_args.args[1]["BOX_KEY"], KEY)
