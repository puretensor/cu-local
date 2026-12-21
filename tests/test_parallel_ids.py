import json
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

    def check_two_calls(self, *deltas):
        """Feed lists of (index, name, arguments), all with id "X", and check that two separate calls come out."""
        tr = cu.StreamTranslator("m", {})
        for calls in deltas:
            tr.feed({"choices": [{"delta": {"tool_calls": [
                dict({} if index is None else {"index": index}, id="X", function={"name": name, "arguments": args})
                for index, name, args in calls]}}]})
        tr.feed({"choices": [{"finish_reason": "tool_calls"}]})
        items = tr.finish_events()[-1]["response"]["output"]
        self.assertEqual([(i["name"], json.loads(i["arguments"])) for i in items], [("f", {"k": 1}), ("g", {"k": 2})])
        return items

    def test_one_id_for_every_call_of_a_reply(self):
        self.check_two_calls([(0, "f", "")], [(0, "", '{"k":1}')], [(1, "g", "")], [(1, "", '{"k":2}')])  # LocalAI
        self.check_two_calls([(None, "f", '{"k":1}'), (None, "g", '{"k":2}')])                          # Xinference

    def test_calls_that_shared_an_id_both_get_their_output_next_turn(self):
        items = self.check_two_calls([(0, "f", '{"k":1}')], [(1, "g", '{"k":2}')])
        outputs = [{"type": "function_call_output", "call_id": i["call_id"], "output": i["name"]} for i in items]
        messages = cu.translate_request({"input": items + outputs})[0]["messages"]
        self.assertEqual([m["role"] for m in messages], ["assistant", "tool", "tool"])
        self.assertEqual([c["id"] for c in messages[0]["tool_calls"]], [m["tool_call_id"] for m in messages[1:]])
