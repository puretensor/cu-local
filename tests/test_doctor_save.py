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
            ) as chat, patch.object(cu, "find_plugin_manifest", return_value="fixture"), patch.object(
                cu, "load_cua_server"
            ), patch.object(cu, "load_model_cache", return_value=[fake_profile()]), contextlib.redirect_stdout(io.StringIO()):
                rc = cu.main(["doctor", "--endpoint", "https://candidate.invalid/v1", "--save"])
            self.assertEqual(rc, 1)
            self.assertEqual(json.loads(path.read_text()), saved)
            self.assertEqual(chat.call_count, 1)  # no minutes spent on image probes when nothing works

    URL, OK = "https://box.invalid/v1", {"ok": True, "seconds": 0}

    def save(self, before=None, responses=(OK,), image=(OK,), text=(OK,)):
        """Run doctor --save on top of the config `before`, with scripted probe results (the last one repeats).
        Returns its output, the new config, and how often /responses, text and image were probed."""
        asked = {"responses": 0, "text": 0, "image": 0}

        def answer(kind, script):
            asked[kind] += 1
            return script[min(asked[kind], len(script)) - 1]

        with tempfile.TemporaryDirectory() as tmp:
            path, out = Path(tmp, "config.json"), io.StringIO()
            path.write_text(json.dumps(before or {}))
            with patch.object(cu, "STATE", tmp), patch.object(cu, "USER_CONFIG", str(path)), patch.dict(
                cu.os.environ, {}, clear=True
            ), patch.object(cu, "list_models", return_value=[{"id": "m"}]), patch.object(
                cu, "probe_responses", side_effect=lambda *a, **kw: answer("responses", responses)
            ), patch.object(
                cu, "probe_chat", side_effect=lambda *a, image=False, _i=image, **kw: answer("image", _i) if image else answer("text", text)
            ), patch.object(cu, "executable_file", return_value=True), patch.object(
                cu, "find_plugin_manifest", return_value="fixture"
            ), patch.object(cu, "load_cua_server"), patch.object(
                cu, "load_model_cache", return_value=[fake_profile()]
            ), contextlib.redirect_stdout(out):
                self.assertEqual(cu.main(["doctor", "--endpoint", self.URL, "--save"]), 0)
            return out.getvalue(), json.loads(path.read_text()), tuple(asked.values())

    def failed(self, reason):
        return {"ok": False, "reason": reason}

    def test_temporary_native_failure_is_not_saved_as_unsupported(self):
        for reason in ("HTTP 503", "HTTP 429", "unreachable: refused", "no answer in 120 s"):
            with self.subTest(reason=reason):
                out, saved, asked = self.save({"endpoint": self.URL, "model": "m", "shim": "off"}, responses=(self.failed(reason), self.OK))
                self.assertEqual((saved["shim"], asked), ("off", (2, 1, 1)))
                self.assertIn("--shim off", out.split("Recommended:")[1])
                self.assertIn("All checks passed", out)

    def test_native_route_that_keeps_failing_while_chat_works_means_the_shim(self):
        for reason in ("HTTP 500", "HTTP 403", "HTTP 503", "no answer in 120 s"):
            with self.subTest(reason=reason):
                out, saved, _ = self.save(responses=(self.failed(reason),))
                self.assertEqual(saved["shim"], "on")
                self.assertIn("--shim on", out.split("Recommended:")[1])

    def test_temporary_image_failure_is_not_saved_as_no_vision(self):
        for reason in ("HTTP 503", "HTTP 429", "unreachable: timed out"):
            with self.subTest(reason=reason):
                _, saved, asked = self.save(image=(self.failed(reason), self.OK))
                self.assertEqual((saved["text_only"], asked), (False, (1, 2, 2)))

    def test_server_that_fails_on_images_only_is_text_only(self):
        # Some servers drop the connection when they get an image, and then every run would die at its first screenshot.
        for reason in ("unreachable: Remote end closed connection without response", "HTTP 502", "unreachable: timed out"):
            with self.subTest(reason=reason):
                out, saved, _ = self.save(image=(self.failed(reason),))
                self.assertTrue(saved["text_only"])
                self.assertIn("--text-only", out.split("Recommended:")[1])

    def test_images_that_cannot_be_checked_keep_the_saved_setting(self):
        busy = self.failed("HTTP 503")
        for before, text_only in ((None, False), ({"endpoint": self.URL, "model": "m", "text_only": True}, True),
                                  ({"endpoint": "https://other.invalid/v1", "model": "m", "text_only": True}, False)):
            with self.subTest(before=before):
                out, saved, _ = self.save(before, image=(busy,), text=(self.OK, busy))
                self.assertEqual(saved["text_only"], text_only)
                self.assertNotIn("All checks passed", out)

    def test_clear_answers_are_not_asked_twice(self):
        for reason in ("HTTP 404", "server dropped the tool namespace"):
            _, saved, asked = self.save(responses=(self.failed(reason),))
            self.assertEqual((saved["shim"], asked), ("on", (1, 1, 1)))
        # llama-server without a vision projector answers every image with HTTP 500.
        for image in (self.failed("HTTP 500"), {"ok": False, "answer": "Blue", "seconds": 0}):
            out, saved, asked = self.save(image=(image,))
            self.assertEqual((saved["text_only"], asked), (True, (1, 1, 1)))
            self.assertIn("All checks passed", out)
