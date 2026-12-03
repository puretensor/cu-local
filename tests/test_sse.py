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
