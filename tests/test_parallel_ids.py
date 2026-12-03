import unittest
from test_cu_local import cu


class ParallelCallTests(unittest.TestCase):
    def test_interleaved_distinct_call_ids_on_reused_index(self):
        tr = cu.StreamTranslator("m", {})
        for call_id, name, args in (("a", "first", '{"v":'), ("b", "second", '{"w":'),
                                    ("a", "", "1}"), ("b", "", "2}")):
            tr.feed({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": call_id, "function": {"name": name, "arguments": args}}
            ]}}]})
        tr.feed({"choices": [{"finish_reason": "tool_calls"}]})
        output = tr.finish_events()[-1]["response"]["output"]
        self.assertEqual([(c["call_id"], c["arguments"]) for c in output], [("a", '{"v":1}'), ("b", '{"w":2}')])
