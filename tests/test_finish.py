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
