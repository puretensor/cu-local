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
