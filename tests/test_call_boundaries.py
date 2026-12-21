import json
import unittest
from test_cu_local import cu

NAMES = {"f": (None, "f"), "g": (None, "g"), "get_weather": (None, "get_weather"),
         "ns__js": ("ns", "js"), "ns__js_reset": ("ns", "js_reset")}


def delta(name=None, args=None, **ids):
    return dict(ids, function={"name": name, "arguments": args})


def calls(*deltas):
    """The calls that come out of tool-call deltas. A list holds the deltas that share one chunk."""
    tr = cu.StreamTranslator("m", NAMES)
    for d in deltas:
        tr.feed({"choices": [{"delta": {"tool_calls": d if isinstance(d, list) else [d]}}]})
    tr.feed({"choices": [{"finish_reason": "tool_calls"}]})
    out = tr.finish_events()[-1]["response"]["output"]
    assert len({c["call_id"] for c in out}) == len(out), "call ids must be unique"
    return [(c.get("namespace"), c["name"], c["arguments"]) for c in out]


class CallBoundaryTests(unittest.TestCase):
    """Every shape below is what some server sends, as far as its source or documentation shows."""
    X, Y = '{"x":1}', '{"y":2}'

    def test_whole_calls_without_ids_or_index(self):  # mlx-lm 0.26 to 0.30.0
        for second in ("g", "f"):
            self.assertEqual(calls(delta("f", self.X, id=None), delta(second, self.Y, id=None)),
                             [(None, "f", self.X), (None, second, self.Y)])
        self.assertEqual(len(calls(delta("f", self.X, id=None), delta("f", self.X, id=None))), 2)

    def test_new_id_on_every_delta(self):  # LMDeploy 0.7.2 to 0.12.3
        self.assertEqual(calls(delta("f", index=0, id="1"), delta(None, '{"x"', index=0, id="2"), delta(None, ":1}", index=0, id="3"),
                               delta("g", index=1, id="4"), delta(None, self.Y, index=1, id="5")),
                         [(None, "f", self.X), (None, "g", self.Y)])

    def test_argument_deltas_under_another_calls_id(self):  # SGLang 0.4.2 to 0.4.6
        self.assertEqual(calls(delta("f", "", id="0"), delta("", self.X, id="0"),
                               delta("g", "", id="1"), delta("", '{"y"', id="0"), delta("", ":2}", id="0")),
                         [(None, "f", self.X), (None, "g", self.Y)])

    def test_name_repeated_on_every_delta(self):  # a forced tool in vLLM up to 0.8.5 (no id) and llama-cpp-python (same id)
        for ids in ({"index": 0}, {"index": 0, "id": "a"}, {}):
            self.assertEqual(calls(delta("f", '{"x"', **ids), delta("f", ":1}", **ids), delta("f", "", **ids)), [(None, "f", self.X)])

    def test_name_in_pieces(self):  # OpenAI's own client joins them
        self.assertEqual(calls(delta("get_", "", index=0, id="a"), delta("weather", "", index=0), delta(None, self.X, index=0)),
                         [(None, "get_weather", self.X)])
        self.assertEqual(calls(delta("ns__js", "", index=0, id="a"), delta("_reset", "", index=0)), [("ns", "js_reset", "{}")])

    def test_calls_without_arguments(self):
        self.assertEqual(calls(delta("f", ""), delta("g", "")), [(None, "f", "{}"), (None, "g", "{}")])
        self.assertEqual(calls(delta("f", "", index=0, id="a"), delta("f", "", index=0, id="b")), [(None, "f", "{}")] * 2)
        self.assertEqual(calls([delta("f", ""), delta("f", "")]), [(None, "f", "{}")] * 2)

    def test_one_id_for_several_calls_at_one_index(self):  # Xinference 1.7 to 1.9
        self.assertEqual(calls([delta("f", self.X, index=0, id="s"), delta("f", self.Y, index=0, id="s")]),
                         [(None, "f", self.X), (None, "f", self.Y)])

    def test_joined_deltas_of_one_call(self):  # a gateway that puts several deltas into one chunk
        self.assertEqual(calls([delta("f", '{"x"', index=0, id="a"), delta("f", ":1}", index=0, id="a")]), [(None, "f", self.X)])

    def test_names_in_one_chunk_are_separate_calls(self):
        self.assertEqual(calls([delta("f", "", id="s"), delta("f", "", id="s")]), [(None, "f", "{}")] * 2)
        self.assertEqual(calls([delta("f", '{"x"', id="s"), delta("f", '{"y"', id="s")], [delta(None, ":1}", id="s"), delta(None, ":2}", id="s")]),
                         [(None, "f", self.X), (None, "f", self.Y)])

    def test_id_finds_its_call_when_the_index_does_not(self):
        for index in ({}, {"index": 0}):  # sent only once, or counted from zero in every chunk
            with self.subTest(index=index):
                self.assertEqual(calls([delta("f", "", index=0, id="a"), delta("g", "", index=1, id="b")],
                                       delta(None, self.Y, id="b", **index), delta(None, self.X, id="a", **index)),
                                 [(None, "f", self.X), (None, "g", self.Y)])

    def test_id_decides_where_the_index_is_taken(self):  # names on every delta, and an index counted anew in every chunk
        self.assertEqual(calls([delta("f", "", index=0, id="a"), delta("g", "", index=1, id="b")],
                               delta("g", self.Y, index=0, id="b"), delta("f", self.X, index=0, id="a")),
                         [(None, "f", self.X), (None, "g", self.Y)])

    def test_arguments_as_an_object(self):
        self.assertEqual([json.loads(c[2]) for c in calls(delta("f", {"x": 1}, index=0, id="a"))], [{"x": 1}])


class RepeatedReplyTests(unittest.TestCase):
    CALL = [{"index": 0, "id": "a", "function": {"name": "f", "arguments": '{"x":1}'}}]

    def output(self, *choices):
        tr = cu.StreamTranslator("m", NAMES)
        for choice in choices:
            tr.feed({"choices": [choice]})
        return [o["arguments"] if o["type"] == "function_call" else o["content"][0]["text"] for o in tr.finish_events()[-1]["response"]["output"]]

    def test_last_chunk_that_repeats_the_reply_adds_nothing(self):
        whole = {"role": "assistant", "content": "Hello world", "reasoning_content": "hm", "tool_calls": self.CALL}
        self.assertEqual(self.output({"delta": {"reasoning": "hm"}}, {"delta": {"content": "Hello "}}, {"delta": {"content": "world"}},
                                     {"delta": {"tool_calls": self.CALL}}, {"delta": {}, "message": whole, "finish_reason": "stop"}),
                         ["hm", "Hello world", '{"x":1}'])

    def test_what_only_the_last_chunk_has_is_kept(self):
        whole = {"content": "Hi", "tool_calls": self.CALL}
        self.assertEqual(self.output({"delta": {"content": "Hi"}}, {"message": whole, "finish_reason": "stop"}), ["Hi", '{"x":1}'])
        self.assertEqual(self.output({"message": {"content": "a"}}, {"message": {"content": "b"}, "finish_reason": "stop"}), ["ab"])

    def test_error_without_a_message_shows_what_the_server_sent(self):
        with self.assertRaisesRegex(cu.UpstreamError, "overloaded"):
            cu.StreamTranslator("m", {}).feed({"error": {"code": 529, "type": "overloaded"}})
