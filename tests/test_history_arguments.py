import json
import unittest
from test_cu_local import cu


def sent(arguments):
    """The arguments string that reaches the server for a past call."""
    chat, _ = cu.translate_request({"input": [
        {"type": "function_call", "name": "js", "arguments": arguments, "call_id": "c"},
        {"type": "function_call_output", "call_id": "c", "output": "err: failed to parse function arguments"}]})
    return chat["messages"][0]["tool_calls"][0]["function"]["arguments"]


class HistoryArgumentTests(unittest.TestCase):
    def test_every_past_call_carries_a_json_object(self):
        # Codex resends a call it could not parse with every request, and many servers refuse the whole request for it.
        for raw in ('{"code":"await app.open(', '{"a":1}{"b":2}', "null", "[1]", '"text"', '{"a":NaN}', '{"a":1e999}',
                    '{"a":"\\ud800"}', "[" * 5000, "plain text"):
            with self.subTest(raw=raw[:30]):
                self.assertEqual(json.loads(sent(raw)), {"_malformed_arguments": raw})

    def test_valid_arguments_are_untouched(self):
        for raw in ('{"code": "x",  "n": 1}', "{}", '{"text":"\u00e9 \\u00e9 \\ud83d\\ude00"}'):
            self.assertEqual(sent(raw), raw)

    def test_call_without_arguments(self):
        for raw in ("", "  ", None):
            self.assertEqual(sent(raw), "{}")
