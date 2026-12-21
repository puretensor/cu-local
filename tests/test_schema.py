import unittest
from test_cu_local import cu


class SchemaAlternativesTests(unittest.TestCase):
    def test_distinct_alternatives_for_the_same_argument_survive_translation(self):
        for key in ("oneOf", "anyOf"):
            with self.subTest(key=key):
                variants = [{"type": "string"}, {"type": "integer"}]
                schema = {key: [{"properties": {"value": v}, "required": ["value"]} for v in variants]}
                result = cu.flatten_schema(schema)
                self.assertEqual(result["properties"]["value"], {"anyOf": variants})
                self.assertEqual(result["required"], ["value"])

    def test_pattern_properties_can_allow_an_unlisted_property(self):
        schema = {"allOf": [
            {"properties": {"x": {"type": "string"}}, "required": ["x"]},
            {"patternProperties": {"^x$": {"type": "string"}}, "additionalProperties": False}
        ]}
        self.assertEqual(cu.flatten_schema(schema)["properties"]["x"], {"type": "string"})

    def test_boolean_and_numeric_constants_remain_distinct(self):
        schema = {"anyOf": [{"additionalProperties": {"const": True}}, {"properties": {"value": {"const": 1}}}]}
        prop = cu.flatten_schema(schema)["properties"]["value"]
        self.assertEqual([type(sub["const"]) for sub in prop["anyOf"]], [bool, int])

    def test_moved_schema_has_no_reference_into_removed_branches(self):
        import json
        schema = {"allOf": [{"properties": {"count": {"type": "integer"}}},
                            {"properties": {"count": {"$ref": "#/allOf/1/definitions/Count"}},
                             "definitions": {"Count": {"type": "integer"}}}]}
        out = cu.flatten_schema(schema)
        self.assertNotIn('"#/allOf/', json.dumps(out))
        self.assertEqual(out["properties"]["count"], {"type": "integer"})

    def test_argument_of_one_branch_keeps_its_schema(self):
        x, text = {"type": "integer", "description": "X pixel"}, {"type": "string", "enum": ["a", "b"]}
        for key in ("oneOf", "anyOf"):
            for extra in ({}, {"additionalProperties": True}, {"additionalProperties": {}}, {"additionalProperties": False}):
                with self.subTest(key=key, extra=extra):
                    out = cu.flatten_schema({key: [dict(extra, properties={"action": {"const": "click"}, "x": x}),
                                                   dict(extra, properties={"action": {"const": "type"}, "text": text})]})
                    self.assertEqual(out["properties"], {"action": {"anyOf": [{"const": "click"}, {"const": "type"}]},
                                                         "x": x, "text": text})

    def test_null_keywords_in_a_branch(self):
        for key in ("oneOf", "anyOf", "allOf"):
            for extra in ({"properties": None}, {"properties": {"b": {}}, "additionalProperties": None}, {"properties": {"a": None}}):
                with self.subTest(key=key, extra=extra):
                    out = cu.flatten_schema({key: [{"properties": {"a": {"type": "string"}}}, extra]})
                    self.assertIn("a", out["properties"])
                    self.assertNotIn(None, out["properties"].values())
                    self.assertNotIn(None, out["properties"]["a"].get("anyOf", []))

    def test_argument_forbidden_by_one_branch_keeps_the_schema_of_the_other(self):
        for key in ("oneOf", "anyOf"):
            out = cu.flatten_schema({key: [{"properties": {"x": {"type": "integer"}}}, {"properties": {"x": False, "y": False}}]})
            self.assertEqual(out["properties"], {"x": {"type": "integer"}})

    def test_branches_that_are_references_keep_their_arguments(self):
        # This is how pydantic and zod write a union of models.
        click = {"type": "object", "properties": {"action": {"const": "click"}, "x": {"type": "integer"}}, "required": ["action", "x"]}
        text = {"type": "object", "properties": {"action": {"const": "type"}, "at": {"$ref": "#/$defs/Spot"}}, "required": ["action"]}
        defs = {"Click": click, "Type/Text": text, "Both": {"anyOf": [{"$ref": "#/$defs/Click"}, {"$ref": "#/$defs/Type~1Text"}]},
                "Spot": {"type": "string"}}
        for branches in ([{"$ref": "#/$defs/Click"}, {"$ref": "#/$defs/Type~1Text"}], [{"$ref": "#/$defs/Both"}]):
            with self.subTest(branches=branches):
                out = cu.flatten_schema({"oneOf": branches, "$defs": defs})
                self.assertEqual(out["properties"], {"action": {"anyOf": [{"const": "click"}, {"const": "type"}]},
                                                     "x": {"type": "integer"}, "at": {"$ref": "#/$defs/Spot"}})
                self.assertEqual(out["required"], ["action"])
                self.assertEqual(out["$defs"], defs)  # "at" still needs them

    def test_references_that_lead_nowhere_do_not_break_the_tool(self):
        node = {"anyOf": [{"$ref": "#/$defs/Node"}, {"properties": {"a": {"type": "string"}}}]}
        for ref in ("#/$defs/Node", "#/$defs/Missing", "https://example.invalid/schema.json", "#/$defs/Self"):
            with self.subTest(ref=ref):
                out = cu.flatten_schema({"oneOf": [{"$ref": ref}, {"properties": {"b": {"type": "integer"}}}],
                                         "$defs": {"Node": node, "Self": {"$ref": "#/$defs/Self"}}})
                self.assertEqual(out["properties"]["b"], {"type": "integer"})

    def test_keywords_next_to_a_dead_reference_count(self):
        out = cu.flatten_schema({"oneOf": [{"$ref": "#/definitions/Gone", "properties": {"text": {"type": "string"}}, "required": ["text"]}]})
        self.assertEqual((out["properties"], out["required"]), ({"text": {"type": "string"}}, ["text"]))
