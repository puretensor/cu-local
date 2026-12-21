import unittest
from unittest.mock import patch
from test_cu_local import cu


class VisionProbeTests(unittest.TestCase):
    def test_unrelated_words_and_negative_answers_do_not_enable_images(self):
        for answer, ok in [("RED.", True)] + [(a, False) for a in (
            "An image is required", "not red", "It isn\u2019t red.", "There is no red in this image.", "Blue", "Infrared", "",
            "I can\u2019t see the image, but I\u2019d guess red.", "I cannot tell whether it is red or blue.", "Maybe red",
            "Is the image red?", "Red, green, blue", "<think>It might be red.</think>\n\nBlue", "It might be red.</think>Blue",
        )]:
            with self.subTest(answer=answer), patch.object(cu, "http_json", return_value=(
                200, {"choices": [{"message": {"content": answer}}]}
            )):
                self.assertEqual(cu.probe_chat("http://test.invalid/v1", "m", image=True)["ok"], ok)

    def test_wording_of_a_correct_answer_does_not_disable_images(self):
        for answer in ("Red", "**Red**", "_Red_", '"Red"', "The image is red.", "It\u2019s a solid red square with no text or patterns.",
                       "Red (#DC1414)", "\\boxed{Red}", "Crimson", "Red! Is there anything else I can help with?",
                       "<think>Not orange, so red.</think>\n\nRed", "It is not orange, it is red.</think>Red"):
            with self.subTest(answer=answer), patch.object(cu, "http_json", return_value=(
                200, {"choices": [{"message": {"content": answer}}]}
            )):
                self.assertTrue(cu.probe_chat("http://test.invalid/v1", "m", image=True)["ok"])
