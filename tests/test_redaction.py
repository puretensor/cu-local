import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from test_cu_local import cu


class ShimErrorPrivacyTests(unittest.TestCase):
    def test_upstream_error_events_are_sanitized_in_both_wire_formats(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                handler = object.__new__(cu.ShimHandler)
                body = json.dumps({"model": "demo", "input": "test", "stream": stream}).encode()
                handler.server = SimpleNamespace(no_effort=set(), api_key="fixture-key", upstream="http://test.invalid/v1",
                                                 timeout=2, text_only=False, replay_reasoning=False, model_override=None)
                handler.headers = {"Content-Length": str(len(body))}
                handler.path = "/v1/responses"
                handler.rfile = io.BytesIO(body)
                handler.wfile = io.BytesIO()
                handler.send_response = handler.send_header = handler.end_headers = lambda *a: None
                source = io.BytesIO(b'data: {"error":{"message":"backend rejected fixture-key"}}\n\n')
                with patch.object(cu.urllib.request.OpenerDirector, "open", return_value=source):
                    handler.do_POST()
                result = handler.wfile.getvalue()
                self.assertNotIn(b"fixture-key", result)
                self.assertIn(b"backend rejected [redacted]", result)
