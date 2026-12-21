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

    def doctor(self, *flags, saved=None, env=None, chat=None, **models):
        """Run doctor against scripted answers. Returns its exit code, its output, and what it saved (with --save)."""
        out, kept = io.StringIO(), dict(saved or {})
        with patch.dict(cu.os.environ, env or {}, clear=True), patch.object(cu, "load_user_config", return_value=dict(saved or {})), patch.object(
            cu, "edit_user_config", side_effect=lambda: contextlib.nullcontext(kept)
        ), patch.object(cu, "http_json", **models), patch.object(cu, "probe_responses", return_value={"ok": True, "seconds": 0}), patch.object(
            cu, "probe_chat", return_value=chat or {"ok": True, "seconds": 0}
        ), patch.object(cu, "executable_file", return_value=True), patch.object(cu, "find_plugin_manifest", return_value="test"), patch.object(
            cu, "load_cua_server"
        ), patch.object(cu, "load_model_cache", return_value=[fake_profile()]), contextlib.redirect_stdout(out):
            return cu.main(["doctor", "--endpoint", self.URL, *flags]), out.getvalue(), kept

    URL = "http://test.invalid/v1"
    LIST = (200, {"data": [{"id": "m", "max_model_len": 65536}]})

    def command(self, output):
        return output.split("Recommended: cu-local run ")[1].split(' "<task>"')[0]

    def test_odd_model_list_stops_doctor_only_without_a_model(self):
        for answer in ((200, {}), (200, {"models": []}), (200, "<html>"), (404, {"error": "not found"})):
            with self.subTest(answer=answer):
                self.assertEqual(self.doctor("--model", "m", return_value=answer)[0], 0)
                self.assertEqual(self.doctor(return_value=answer)[0], 1)
        # No answer at all: stop here instead of waiting out every probe.
        self.assertEqual(self.doctor("--model", "m", side_effect=ConnectionRefusedError("refused"))[0], 1)

    def test_model_list_shapes(self):
        for answer, ids in (({"data": None}, []), ([{"id": "a"}], ["a"]), ({"data": [{"id": "a"}, {"name": "b"}, 3]}, ["a"])):
            with patch.object(cu, "http_json", return_value=(200, answer)):
                self.assertEqual([m["id"] for m in cu.list_models(self.URL)], ids)

    def test_context_the_server_does_not_say_can_be_given_and_saved(self):
        silent = (200, {"data": [{"id": "m"}, {"id": "n"}]})
        _, out, _ = self.doctor(return_value=silent)
        self.assertIn("--context N", out)
        _, out, kept = self.doctor("--context", "32768", "--save", return_value=silent)
        self.assertEqual(kept["context"], 32768)
        self.assertIn("--context 32768", self.command(out))
        _, out, _ = self.doctor(saved=dict(kept), return_value=silent)
        self.assertIn("32768 tokens (saved)", out)

    def test_recommended_command_does_what_was_checked(self):
        saved = {"endpoint": self.URL, "model": "m", "shim": "on", "text_only": True, "context": 32768, "api_key_env": "BOX_KEY"}
        command = self.command(self.doctor("--api-key-env", "", saved=saved, return_value=self.LIST)[1])
        for flag in ("--shim off", "--no-text-only", "--context 32768", "--api-key-env ''"):
            self.assertIn(flag, command)
        plain = self.command(self.doctor(return_value=self.LIST)[1])
        for flag in ("text-only", "--context", "--api-key-env"):
            self.assertNotIn(flag, plain)

    def test_saved_key_name_can_be_dropped(self):
        saved = {"endpoint": self.URL, "model": "m", "api_key_env": "BOX_KEY"}
        _, out, kept = self.doctor("--save", saved=saved, return_value=self.LIST)
        self.assertIn("$BOX_KEY is not set (saved", out)
        self.assertEqual(kept["api_key_env"], "BOX_KEY")
        _, _, kept = self.doctor("--api-key-env", "", "--save", saved=saved, return_value=self.LIST)
        self.assertNotIn("api_key_env", kept)

    def test_model_that_is_not_listed_is_pointed_out(self):
        self.assertIn("old is not in the /models list", self.doctor("--model", "old", return_value=self.LIST)[1])
        for model in ("m", "qwen3"):  # Ollama lists qwen3 as qwen3:latest
            listed = (200, {"data": [{"id": "m"}, {"id": "qwen3:latest"}]})
            self.assertNotIn("is not in the /models list", self.doctor("--model", model, return_value=listed)[1])

    def test_failures_show_what_the_server_says_but_not_the_key(self):
        chat = {"ok": False, "reason": "HTTP 400", "detail": "tool choice needs --enable-auto-tool-choice, key sk-demo-123456789"}
        flags, env = ("--model", "m", "--api-key-env", "BOX_KEY"), {"BOX_KEY": "sk-demo-123456789"}
        out = self.doctor(*flags, env=env, chat=chat, return_value=(401, {"error": {"message": "bad key sk-demo-123456789"}}))[1]
        self.assertIn("HTTP 400: tool choice needs --enable-auto-tool-choice", out)
        self.assertIn("returned 401: bad key [redacted]", out)
        self.assertNotIn("sk-demo", out)

    def test_error_text_of_common_shapes(self):
        for data, text in (({"error": {"message": "a\nb"}}, "a b"), ({"error": "plain"}, "plain"), ({"detail": "Not Found"}, "Not Found"),
                           ({"message": "m"}, "m"), ("<html>", "<html>"), ({"error": {"code": 5}}, "{'code': 5}")):
            self.assertEqual(cu.error_text(data), text)

    def test_long_key_is_hidden_before_the_text_is_cut(self):
        key = "k" * 300
        for data in ("invalid token: " + key, {"error": {"message": "x" * 190 + key}}):
            self.assertNotIn("kkk", cu.error_text(data, key))
        with patch.object(cu, "http_json", return_value=(401, "bad " + key)):
            self.assertEqual(cu.probe_chat(self.URL, "m", key)["detail"], "bad [redacted]")
            self.assertEqual(cu.probe_responses(self.URL, "m", key)["detail"], "bad [redacted]")

    def test_doctor_and_run_use_the_same_context(self):
        saved = {"endpoint": self.URL, "model": "m"}
        for flags, stored, shown, kept in (((), 32768, "32768 tokens (saved; /models lists 65536)", 32768), ((), 131072, "65536 tokens", None),
                                           (("--context", "131072"), None, "131072 tokens (--context; /models lists 65536)", 131072),
                                           (("--context", "65536"), 32768, "65536 tokens", None), ((), None, "65536 tokens", None)):
            with self.subTest(flags=flags, stored=stored):
                _, out, cfg = self.doctor("--save", *flags, saved=dict(saved, **({"context": stored} if stored else {})), return_value=self.LIST)
                self.assertIn(shown, out)
                self.assertEqual(cfg.get("context"), kept)
