import io
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from test_cu_local import cu


class UpstreamResetTests(unittest.TestCase):
    def test_upstream_reset_finishes_the_downstream_chunked_reply(self):
        handler = object.__new__(cu.ShimHandler)
        body = json.dumps({"input": "demo", "stream": True}).encode()
        handler.path = "/v1/responses"
        handler.headers = {"Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        handler.server = SimpleNamespace(no_effort=set(), api_key=None, upstream="http://test.invalid/v1", timeout=2,
                                         text_only=False, replay_reasoning=False, model_override=None)
        handler.send_response = handler.send_header = handler.end_headers = lambda *args: None
        with patch.object(cu.urllib.request.OpenerDirector, "open", return_value=io.BytesIO()), patch.object(
            cu, "iter_sse", side_effect=ConnectionResetError("upstream disconnected")
        ):
            handler.do_POST()
        self.assertIn(b"event: response.failed", handler.wfile.getvalue())
        self.assertTrue(handler.wfile.getvalue().endswith(b"0\r\n\r\n"))
