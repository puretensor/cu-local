import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from test_cu_local import cu


class RequestShapeTests(unittest.TestCase):
    def test_null_parameters_keep_the_empty_object_default(self):
        chat, _ = cu.translate_request({"input": "example", "tools": [
            {"type": "function", "name": "ping", "parameters": None}
        ]})
        self.assertEqual(chat["tools"][0]["function"]["parameters"], {"type": "object", "properties": {}})

    def test_invalid_request_shapes_receive_client_errors(self):
        for obj in (None, [], {"reasoning": "low"}, {"input": {"role": "user"}},
                    {"tools": "tool"}, {"tools": [{"type": "function", "name": "f", "parameters": []}]}):
            with self.subTest(obj=obj):
                handler = object.__new__(cu.ShimHandler)
                body = json.dumps(obj).encode()
                handler.path = "/v1/responses"
                handler.headers = {"Content-Length": str(len(body))}
                handler.rfile = io.BytesIO(body)
                handler.server = SimpleNamespace(api_key=None, text_only=False, replay_reasoning=False,
                                                 model_override=None, upstream="https://test.invalid/v1")
                handler._send_json = Mock()
                with unittest.mock.patch.object(cu.urllib.request.OpenerDirector, "open",
                                                side_effect=AssertionError("invalid request forwarded")):
                    handler.do_POST()
                self.assertEqual(handler._send_json.call_args.args[0], 400)
