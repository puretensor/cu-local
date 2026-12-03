import unittest
from test_cu_local import cu


class ToolIdentityTests(unittest.TestCase):
    def test_flattened_names_are_unique_and_match_forced_choice_history_and_output(self):
        long_name = "long_" + "n" * 55
        req = {"tools": [{"type": "function", "name": "sample__add"}, {
            "type": "namespace", "name": "sample", "tools": [
                {"type": "function", "name": "add"}, {"type": "function", "name": long_name}]}],
            "tool_choice": {"type": "function", "namespace": "sample", "name": "add"},
            "input": [{"type": "function_call", "namespace": "sample", "name": "add", "arguments": "{}", "call_id": "c"},
                      {"type": "function_call_output", "call_id": "c", "output": "1"}]}
        chat, names = cu.translate_request(req)
        offered = [t["function"]["name"] for t in chat["tools"]]
        self.assertEqual(len(set(offered)), 3)
        self.assertTrue(all(len(n) <= 64 for n in offered))
        selected = chat["tool_choice"]["function"]["name"]
        self.assertEqual(names[selected], ("sample", "add"))
        self.assertEqual(chat["messages"][0]["tool_calls"][0]["function"]["name"], selected)
        for wire_name in offered:
            tr = cu.StreamTranslator("m", names)
            tr.feed({"choices": [{"delta": {"tool_calls": [{"function": {"name": wire_name, "arguments": "{}"}}]},
                                   "finish_reason": "tool_calls"}]})
            call = tr.finish_events()[-1]["response"]["output"][0]
            self.assertEqual((call.get("namespace"), call["name"]), names[wire_name])

    def test_retired_tool_history_cannot_impersonate_a_current_name(self):
        req = {"tools": [{"type": "function", "name": "sample__add"},
                         {"type": "namespace", "name": "sample", "tools": [{"type": "function", "name": "add"}]}],
               "input": [{"type": "function_call", "name": "sample__add_2", "arguments": "{}", "call_id": "old"},
                         {"type": "function_call_output", "call_id": "old", "output": "0"}]}
        chat, current_names = cu.translate_request(req)
        history_name = chat["messages"][0]["tool_calls"][0]["function"]["name"]
        self.assertNotIn(history_name, current_names)
