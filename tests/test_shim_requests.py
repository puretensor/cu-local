import json
import unittest
import urllib.request
from test_cu_local import chat_reply, cu, running_shim


class ShimRequestTests(unittest.TestCase):
    def test_effort_that_the_model_refuses_is_left_out(self):
        # Ollama answers this for every model that cannot think, and Codex always sends an effort.
        def ollama(request):
            if "reasoning_effort" in request["body"]:
                return 400, b'{"error":{"message":"\\"small-vl\\" does not support thinking"}}'
            return 200, chat_reply()

        with running_shim(ollama) as (url, seen):
            code, data = cu.http_json(url + "/responses", {"input": "hi", "reasoning": {"effort": "low"}})
        self.assertEqual((code, data["status"]), (200, "completed"))
        self.assertEqual([r["body"].get("reasoning_effort") for r in seen], ["low", None])

    def test_other_refusals_are_passed_on_at_once(self):
        for message, effort in (("context length exceeded", "low"), ("does not support thinking", None)):
            with self.subTest(message=message), running_shim(lambda r: (400, json.dumps({"error": message}).encode())) as (url, seen):
                code, data = cu.http_json(url + "/responses", {"input": "hi", "reasoning": {"effort": effort}})
                self.assertEqual((code, len(seen)), (400, 1))
                self.assertIn(message, data["error"]["message"])

    def test_reply_is_streamed_only_on_request(self):
        with running_shim(lambda r: (200, chat_reply())) as (url, _):
            for extra, kind in (({}, "application/json"), ({"stream": None}, "application/json"),
                                ({"stream": False}, "application/json"), ({"stream": True}, "text/event-stream")):
                request = urllib.request.Request(url + "/responses", json.dumps(dict(extra, input="hi")).encode())
                with self.subTest(extra=extra), urllib.request.urlopen(request, timeout=10) as r:
                    self.assertEqual(r.headers["Content-Type"], kind)

    def test_rejected_request_says_why(self):
        with running_shim(lambda r: (200, chat_reply())) as (url, seen):
            for body, why in ({"reasoning": "low"}, "reasoning"), ({"tools": {"name": "f"}}, "tools"), ([1], "JSON object"):
                code, data = cu.http_json(url + "/responses", body)
                self.assertEqual(code, 400)
                self.assertIn(why, data["error"]["message"])
            self.assertEqual(seen, [])
            for body in ({"reasoning": ""}, {"reasoning": []}, {"tools": {}}):  # empty means "none", whatever the type
                self.assertEqual(cu.http_json(url + "/responses", dict(body, input="hi"))[0], 200)
