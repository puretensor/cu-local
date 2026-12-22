import unittest
from test_cu_local import cu


def chat(text=None):
    req = {"input": "example"}
    if text is not None:
        req["text"] = text
    return cu.translate_request(req)[0]


class TextFormatTests(unittest.TestCase):
    def test_json_schema_becomes_a_chat_response_format(self):
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        got = chat({"format": {"type": "json_schema", "name": "answer", "schema": schema, "strict": True,
                               "description": "the answer"}})
        self.assertEqual(got["response_format"], {"type": "json_schema", "json_schema": {
            "name": "answer", "schema": schema, "strict": True, "description": "the answer"}})

    def test_the_name_is_made_valid_and_a_missing_one_is_filled(self):
        schema = {"type": "object"}
        got = chat({"format": {"type": "json_schema", "name": "my answer.v2", "schema": schema}})
        self.assertEqual(got["response_format"]["json_schema"]["name"], "my_answer_v2")
        self.assertNotIn("strict", got["response_format"]["json_schema"])
        got = chat({"format": {"type": "json_schema", "schema": schema}})
        self.assertEqual(got["response_format"]["json_schema"]["name"], "response")

    def test_json_object_passes_and_plain_text_or_nothing_sends_none(self):
        self.assertEqual(chat({"format": {"type": "json_object"}})["response_format"], {"type": "json_object"})
        for text in (None, {}, {"verbosity": "low"}, {"format": {"type": "text"}}, {"format": None},
                     {"format": {"type": "json_schema"}}):
            with self.subTest(text=text):
                self.assertNotIn("response_format", chat(text))


class ProbeLimitTests(unittest.TestCase):
    def test_the_native_probe_leaves_room_to_think(self):
        seen = {}

        def fake(url, body, **_kwargs):
            seen.update(body)
            return 200, {"output": []}
        orig = cu.http_json
        cu.http_json = fake
        try:
            cu._probe_responses_once("http://test.invalid/v1", "m", None, 5, "low")
        finally:
            cu.http_json = orig
        self.assertGreaterEqual(seen["max_output_tokens"], 2048)


if __name__ == "__main__":
    unittest.main()


class ForcedToolTests(unittest.TestCase):
    TOOLS = [{"type": "function", "name": "ping", "parameters": {"type": "object", "properties": {}}}]

    def run_shim(self, tools, status=422):
        from test_cu_local import chat_reply, running_shim

        def trt(request):  # TensorRT-LLM up to 1.2: tool_choice is "none", "auto" or a named function
            if request["body"].get("tool_choice") == "required":
                return status, b'{"error":{"message":"Input should be \'none\', \'auto\' or ChatCompletionNamedToolChoiceParam: tool_choice"}}'
            return 200, chat_reply()
        with running_shim(trt) as (url, seen):
            code, data = cu.http_json(url + "/responses", {"input": "hi", "tools": tools, "tool_choice": "required"})
            code2, _ = cu.http_json(url + "/responses", {"input": "hi", "tools": tools, "tool_choice": "required"})
        return code, code2, [r["body"].get("tool_choice") for r in seen]

    def test_required_becomes_the_named_function_when_the_server_has_no_required(self):
        code, code2, sent = self.run_shim(self.TOOLS)
        self.assertEqual((code, code2), (200, 200))
        named = {"type": "function", "function": {"name": "ping"}}
        self.assertEqual(sent, ["required", named, named])  # and remembered

    def test_with_several_tools_it_goes_on_as_auto(self):
        tools = self.TOOLS + [dict(self.TOOLS[0], name="pong")]
        code, code2, sent = self.run_shim(tools)
        self.assertEqual((code, code2), (200, 200))
        self.assertEqual(sent, ["required", "auto", "auto"])

    def test_other_refusals_of_required_are_passed_on(self):
        import json
        from test_cu_local import running_shim
        with running_shim(lambda r: (400, json.dumps({"error": "context length exceeded"}).encode())) as (url, seen):
            code, _ = cu.http_json(url + "/responses", {"input": "hi", "tools": self.TOOLS, "tool_choice": "required"})
        self.assertEqual((code, len(seen)), (400, 1))
