import unittest
from unittest.mock import patch
from test_cu_local import cu


class VisionProbeTests(unittest.TestCase):
    def test_unrelated_words_and_negative_answers_do_not_enable_images(self):
        for answer, ok in (("An image is required", False), ("not red", False), ("RED.", True)):
            with self.subTest(answer=answer), patch.object(cu, "http_json", return_value=(
                200, {"choices": [{"message": {"content": answer}}]}
            )):
                self.assertEqual(cu.probe_chat("http://test.invalid/v1", "m", image=True)["ok"], ok)
