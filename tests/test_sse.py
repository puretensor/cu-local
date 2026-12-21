import json
import io
import unittest
from test_cu_local import cu


class StreamIntegrityTests(unittest.TestCase):
    def test_corrupt_data_between_valid_events_fails_the_response(self):
        raw = (b'data: {"choices":[{"delta":{"content":"part"}}]}\n\n'
               b'data: {"choices":\n\n'
               b'data: {"choices":[{"finish_reason":"stop"}]}\n\n')
        with self.assertRaises(cu.UpstreamError):
            list(cu.iter_sse(io.BytesIO(raw)))

    def test_multiline_event_and_keepalive(self):
        raw = b': heartbeat\r\n\r\ndata: {"choices":\r\ndata: []}\r\n\r\ndata: [DONE]\r\n\r\n'
        self.assertEqual(list(cu.iter_sse(io.BytesIO(raw))), [{"choices": []}])

    def test_carriage_return_frame_boundaries(self):
        raw = b'data: {"choices":[]}\r\rdata: {"usage":{}}\n\n'
        self.assertEqual(list(cu.iter_sse(io.BytesIO(raw))), [{"choices": []}, {"usage": {}}])

    def test_unterminated_finish_event_is_not_committed(self):
        raw = b'data: {"choices":\ndata: [{"finish_reason":"stop"}]}\n'
        with self.assertRaises(cu.UpstreamError):
            list(cu.iter_sse(io.BytesIO(raw)))

    def test_done_marker_and_whole_events_need_no_blank_line(self):
        one, two = {"choices": [{"delta": {"content": "hi"}}]}, {"choices": [{"finish_reason": "stop"}]}
        for body in ("data: %s\n\ndata: %s\n\ndata: [DONE]", "data: %s\n\ndata: %s\n\ndata: [DONE]\n",
                     "data: %s\ndata: %s\n", "data: %s\r\ndata: %s\r\ndata: [DONE]"):
            with self.subTest(body=body):
                raw = (body % (json.dumps(one), json.dumps(two))).encode()
                self.assertEqual(list(cu.iter_sse(io.BytesIO(raw))), [one, two])

    def test_done_marker_does_not_hide_a_partial_event(self):
        with self.assertRaises(cu.UpstreamError):
            list(cu.iter_sse(io.BytesIO(b'data: {"choices":\ndata: [DONE]\n\n')))

    def test_bad_byte_in_text_or_a_comment_does_not_lose_the_stream(self):
        raw = b': caf\xe9\n\ndata: {"choices":[{"delta":{"content":"a\xf0\x9f"}}]}\n\ndata: {"usage":{}}\n\n'
        events = list(cu.iter_sse(io.BytesIO(raw)))
        self.assertEqual(events, [{"choices": [{"delta": {"content": "a\ufffd"}}]}, {"usage": {}}])

    def test_bad_byte_in_a_tool_call_is_not_run(self):
        raw = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"a\xff"}}]}}]}\n\n'
        with self.assertRaisesRegex(cu.UpstreamError, "tool call"):
            list(cu.iter_sse(io.BytesIO(raw)))
