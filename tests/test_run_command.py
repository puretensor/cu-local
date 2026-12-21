import argparse
import contextlib
import io
import os
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch
from test_cu_local import cu, fake_profile, running_shim, chat_reply

URL = "http://test.invalid/v1"


class RunCommandTests(unittest.TestCase):
    def run_cli(self, *args, saved=None, listed=None, env=None, codex=None):
        """Run `cu-local run` with a stand-in for Codex. Returns its argv, its environment, the context Codex was told,
        and what was printed. codex(argv, env) runs while the shim and the generated home still exist."""
        got, err = {}, io.StringIO()

        def run_codex(argv, child_env):
            got.update(argv=argv, env=child_env)
            if codex:
                codex(argv, child_env)
            return 0

        def prepare(s, model, base_url, context):
            got["context"] = context
            return real_prepare(s, model, base_url, context)

        real_prepare = cu.prepare_home
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu, "STATE", tmp), patch.object(
            cu, "USER_CONFIG", os.path.join(tmp, "config.json")
        ), patch.dict(cu.os.environ, env or {}, clear=True), patch.object(cu, "load_user_config", return_value=saved or {}), patch.object(
            cu, "codex_binary", return_value=cu.sys.executable
        ), patch.object(cu, "list_models", return_value=listed or []), patch.object(cu, "screen_locked", return_value=False), patch.object(
            cu, "find_plugin_manifest", return_value="fixture"
        ), patch.object(cu, "load_cua_server", return_value={"command": "demo"}), patch.object(
            cu, "load_model_cache", return_value=[fake_profile()]
        ), patch.object(cu, "prepare_home", side_effect=prepare), patch.object(cu, "_run_codex", side_effect=run_codex), contextlib.redirect_stderr(err):
            self.assertEqual(cu.main(["run", "--endpoint", URL, "--model", "m", *args]), 0)
        return got["argv"], got["env"], got["context"], err.getvalue()

    def test_context_is_the_smaller_of_live_and_saved_unless_given(self):
        saved = {"endpoint": URL, "model": "m", "shim": "off"}
        for flag, live, kept, told in ((None, 32768, 131072, 32768), (None, 262144, 32768, 32768), (None, 65536, None, 65536),
                                       (None, None, 65536, 65536), (16384, 65536, 32768, 16384), (200000, 65536, None, 200000),
                                       (None, None, None, 131072)):
            with self.subTest(flag=flag, live=live, saved=kept):
                _, _, context, err = self.run_cli(*(["--context", str(flag)] if flag else []), "t", saved=dict(saved, context=kept),
                                                  listed=[{"id": "m", "max_model_len": live}])
                self.assertEqual(context, told)
                self.assertEqual("--context N" in err, not (flag or live or kept))  # a guess is announced

    def test_server_with_one_model_has_that_context_under_any_name(self):
        self.assertEqual(cu.detect_context([{"id": "real", "max_model_len": 4096}], "alias"), 4096)
        self.assertIsNone(cu.detect_context([{"id": "a", "max_model_len": 4096}, {"id": "b"}], "alias"))

    def test_task_cannot_be_taken_for_a_flag_or_its_value(self):
        for task in ("open Notes", "-v is broken, fix it", "review"):
            argv = self.run_cli("--shim", "off", "--task=" + task, "--", "-i", "receipt.png")[0]
            self.assertEqual(argv[-4:], ["-i", "receipt.png", "--", task])

    def test_codex_never_asks_a_proxy_for_the_shim(self):
        for env, expected in (({}, "127.0.0.1"), ({"NO_PROXY": "gpu.lan"}, "gpu.lan"), ({"no_proxy": "gpu.lan"}, "gpu.lan")):
            with self.subTest(env=env):
                child = self.run_cli("--shim", "on", "t", env=dict(env, HTTP_PROXY="http://proxy.invalid:3128"))[1]
                for name in ("NO_PROXY", "no_proxy"):
                    self.assertIn("127.0.0.1", child[name].split(","))
                    self.assertIn(expected, child[name].split(","))
        self.assertEqual(self.run_cli("--shim", "on", "t", env={"NO_PROXY": "*"})[1]["NO_PROXY"], "*")

    def test_shim_and_its_home_live_exactly_as_long_as_codex(self):
        seen = {}

        def codex(_argv, env):
            home = Path(env["CODEX_HOME"])
            port = int((home / "config.toml").read_text().split("http://127.0.0.1:")[1].split("/")[0])
            socket.create_connection(("127.0.0.1", port), 5).close()
            seen.update(home=home, port=port)

        self.run_cli("--shim", "on", "t", codex=codex)
        self.assertFalse(seen["home"].exists())
        with self.assertRaises(ConnectionRefusedError):
            socket.create_connection(("127.0.0.1", seen["port"]), 5)

    def test_failed_start_leaves_no_shim_home(self):
        settings = argparse.Namespace(text_only=False, allow_shell=False, effort="low", api_key_env=None, shim_mode="shim", idle_timeout=60)
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu, "STATE", tmp), patch.object(
            cu, "find_plugin_manifest", return_value="fixture"
        ), patch.object(cu, "load_cua_server", return_value={"command": "demo"}), patch.object(
            cu, "load_model_cache", return_value=[fake_profile()]
        ), patch.object(cu, "_write_atomic", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                cu.prepare_home(settings, "m", URL, 32768)
            self.assertEqual(os.listdir(os.path.join(tmp, "homes")), [])


class LocalServerTests(unittest.TestCase):
    def test_servers_on_this_machine_are_reached_without_the_proxy(self):
        proxy = {"http_proxy": "http://127.0.0.1:9", "HTTP_PROXY": "http://127.0.0.1:9"}
        with running_shim(lambda r: (200, chat_reply())) as (url, _), patch.dict(cu.os.environ, proxy, clear=True):
            self.assertEqual(cu.http_json(url + "/responses", {"input": "hi"})[0], 200)


class SettingsLockTests(unittest.TestCase):
    def test_settings_are_saved_where_files_cannot_be_locked(self):
        class NoLocks:
            LOCK_EX = 2

            def flock(self, *_):
                raise OSError(45, "Operation not supported")

        for fcntl in (None, NoLocks()):  # Windows, and some network file systems
            with self.subTest(fcntl=fcntl), tempfile.TemporaryDirectory() as tmp, patch.object(cu, "STATE", tmp), patch.object(
                cu, "USER_CONFIG", os.path.join(tmp, "config.json")
            ), patch.dict(cu.sys.modules, {"fcntl": fcntl}):
                with cu.edit_user_config() as cfg:
                    cfg["model"] = "m"
                self.assertEqual(cu.load_user_config(), {"model": "m"})


class ProbeTests(unittest.TestCase):
    def test_native_probe_sends_the_effort_that_codex_will_send(self):
        for effort in ("low", "none"):
            with patch.object(cu, "http_json", return_value=(400, {"error": {"message": "does not support thinking"}})) as call:
                result = cu.probe_responses(URL, "m", effort=effort)
            self.assertEqual(call.call_args.args[1]["reasoning"], {"effort": effort})
            self.assertEqual((cu.probe_outcome(result), result["detail"]), ("no", "does not support thinking"))
