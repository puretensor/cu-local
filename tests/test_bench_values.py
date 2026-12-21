import tempfile
import unittest
from pathlib import Path
from test_cu_local import cu


class BenchValueTests(unittest.TestCase):
    def test_calculator_requires_the_reported_number(self):
        for answer in ("4410521270", "-441052127", "441 05\n2127", "441052127 was wrong, result 7"):
            with self.subTest(answer=answer):
                self.assertFalse(cu.bench_verify("calculator", ".", answer, "abc"))
        for answer in ("441052127\n", "441,052,127", "441\u202f052\u202f127"):
            self.assertTrue(cu.bench_verify("calculator", ".", answer, "abc"))

    def test_textedit_requires_exact_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            for content in ("cu-local bench abcdef", "{\\rtf1 cu-local bench abc}", "extra\ncu-local bench abc\n"):
                Path(tmp, "bench.txt").write_text(content)
                self.assertFalse(cu.bench_verify("textedit", tmp, "", "abc"))
            Path(tmp, "bench.txt").write_bytes(b"cu-local bench abc\r\n")
            self.assertTrue(cu.bench_verify("textedit", tmp, "", "abc"))

    def test_localized_digit_grouping(self):
        for answer in ("441’052’127", "44,10,52,127", "441'052'127"):
            self.assertTrue(cu.bench_verify("calculator", ".", answer, ""))

    def test_dressing_around_the_right_number_is_ignored(self):
        for answer in ("441,052,127.", "**441,052,127**", "`441052127`", "\u200e441,052,127", "\u200e **441,052,127.**\n"):
            with self.subTest(answer=answer):
                self.assertTrue(cu.bench_verify("calculator", ".", answer, ""))
        for answer in ("\u200e-441,052,127", "**4410521270**", "441052127.5", "The result is 441,052,127.", "\u00ad441052127"):
            with self.subTest(answer=answer):
                self.assertFalse(cu.bench_verify("calculator", ".", answer, ""))
