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

    def test_flat_name_without_a_namespace_means_the_namespaced_tool(self):
        # tool_choice has no namespace field in the Responses API, and old Codex histories carry none either.
        long_name = "n" * 70
        tools = [{"type": "namespace", "name": "sample", "tools": [{"type": "function", "name": n} for n in ("add", long_name)]}]
        for name in ("add", long_name):
            ref = {"type": "function", "name": "sample__" + name}
            chat, names = cu.translate_request({"tools": tools, "tool_choice": ref, "input": [
                dict(ref, type="function_call", arguments="{}", call_id="c"),
                {"type": "function_call_output", "call_id": "c", "output": "1"}]})
            with self.subTest(name=name):
                self.assertEqual(names.get(chat["tool_choice"]["function"]["name"]), ("sample", name))
                self.assertEqual(names.get(chat["messages"][0]["tool_calls"][0]["function"]["name"]), ("sample", name))

    def test_flat_name_shared_by_two_tools_is_not_guessed(self):
        tools = [{"type": "namespace", "name": ns, "tools": [{"type": "function", "name": n}]} for ns, n in (("a", "b__c"), ("a__b", "c"))]
        chat, names = cu.translate_request({"input": "x", "tools": tools, "tool_choice": {"type": "function", "name": "a__b__c"}})
        self.assertNotIn(chat["tool_choice"]["function"]["name"], names)

    def test_empty_namespace_is_no_namespace(self):
        for tools in ([{"type": "function", "name": "f"}], [{"type": "namespace", "name": "", "tools": [{"type": "function", "name": "f"}]}]):
            for ref in ({"name": "f"}, {"name": "f", "namespace": ""}):
                with self.subTest(tools=tools, ref=ref):
                    chat, _ = cu.translate_request({"input": "x", "tools": tools, "tool_choice": dict(ref, type="function")})
                    self.assertEqual(chat["tool_choice"]["function"]["name"], "f")

    def test_instructions_of_a_namespace_reach_the_model_once(self):
        def system(text):
            tools = [{"type": "namespace", "name": "cua", "description": text, "tools": [
                {"type": "function", "name": "js", "description": "Run code."}, {"type": "function", "name": "reset"}]}]
            chat = cu.translate_request({"instructions": "Be brief.", "input": "hi", "tools": tools})[0]
            # Not in the tool: some servers limit the length of a description.
            self.assertEqual([t["function"].get("description") for t in chat["tools"]], ["Run code.", None])
            return chat["messages"][0]["content"]

        self.assertEqual(system("Read the screen first."), "Be brief.\n\nInstructions for the cua tools:\nRead the screen first.")
        for filler in ("Tools in the cua namespace.", "", None):
            self.assertEqual(system(filler), "Be brief.")
