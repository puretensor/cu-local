import io
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest
from test_cu_local import cu


class StreamTerminationTests(unittest.TestCase):
    def test_incomplete_text_item_and_response_agree(self):
        for finish, reason in (("content_filter", "content_filter"), ("length", "max_output_tokens"), (None, "upstream_ended")):
            tr = cu.StreamTranslator("m", {})
            tr.feed({"choices": [{"delta": {"content": "partial"}, "finish_reason": finish}]})
            events = tr.finish_events()
            with self.subTest(finish=finish):
                self.assertEqual(events[-1]["type"], "response.incomplete")
                response = events[-1]["response"]
                self.assertEqual(response["incomplete_details"]["reason"], reason)
                self.assertEqual(response["output"][0]["status"], "incomplete")
                done = next(e for e in events if e["type"] == "response.output_item.done")
                self.assertEqual(done["item"]["status"], "incomplete")

    def finish(self, delta, reason):
        tr = cu.StreamTranslator("m", {})
        tr.feed({"choices": [{"delta": delta, "finish_reason": reason}]})
        return tr.finish_events()

    def test_a_failed_generation_is_not_a_completed_one(self):
        half_a_call = {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "f", "arguments": '{"code":"await app.cl'}}]}
        for reason in ("error", "abort", "insufficient_system_resource", "ERROR", {"type": "abort", "message": "Aborted"}):
            for delta in ({"content": "partial"}, half_a_call):
                with self.subTest(reason=reason, delta=delta), self.assertRaisesRegex(cu.UpstreamError, "generation failed"):
                    self.finish(delta, reason)

    def test_servers_own_words_for_cut_off_and_done(self):
        for reason, last in (("model_length", "response.incomplete"), ("MAX_TOKENS", "response.incomplete"),
                             ("SAFETY", "response.incomplete"), ({"type": "length", "length": 9}, "response.incomplete"),
                             ("eos_token", "response.completed"), ("stop_sequence", "response.completed"),
                             ({"type": "stop", "matched": 1}, "response.completed")):
            with self.subTest(reason=reason):
                self.assertEqual(self.finish({"content": "text"}, reason)[-1]["type"], last)

    def test_failed_generation_reaches_a_client_that_does_not_stream(self):
        handler = object.__new__(cu.ShimHandler)
        body = json.dumps({"input": "demo", "stream": False}).encode()
        handler.path, handler.rfile = "/v1/responses", io.BytesIO(body)
        handler.headers = {"Content-Length": str(len(body))}
        handler.server = SimpleNamespace(no_effort=set(), api_key=None, upstream="http://test.invalid/v1", timeout=2,
                                         text_only=False, replay_reasoning=False, model_override=None)
        handler._send_json = Mock()
        reply = io.BytesIO(b'{"choices":[{"message":{"content":"part"},"finish_reason":"error"}]}')
        with patch.object(cu.urllib.request.OpenerDirector, "open", return_value=reply):
            handler.do_POST()
        code, answer = handler._send_json.call_args.args
        self.assertEqual(code, 502)
        self.assertIn("generation failed", answer["error"]["message"])
