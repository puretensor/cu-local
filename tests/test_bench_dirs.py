import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from test_cu_local import cu


class BenchDirectoryTests(unittest.TestCase):
    def test_two_runs_with_the_same_timestamp_keep_both_reports(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu.time, "strftime", return_value="same-second"), patch.object(
            cu, "_running", return_value=False
        ), patch.object(cu, "screen_locked", return_value=True), patch.object(cu.signal, "signal"), contextlib.redirect_stdout(io.StringIO()):
            for label in ("first", "second"):
                self.assertEqual(cu.main(["bench", "--out", tmp, "--label", label]), 2)
            reports = [json.loads(p.read_text()) for p in Path(tmp).glob("*/results.json")]
            self.assertCountEqual([r["endpoint_kind"] for r in reports], ["first", "second"])

    def test_parent_component_after_symlink_uses_actual_destination(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu, "_running", return_value=False), patch.object(
            cu, "screen_locked", return_value=True
        ), patch.object(cu.signal, "signal"), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            target = root / "parent" / "child"
            target.mkdir(parents=True)
            (root / "link").symlink_to(target, target_is_directory=True)
            cu.main(["bench", "--out", str(root / "link" / ".." / "results")])
            self.assertEqual(len(list((target.parent / "results").glob("*/results.json"))), 1)
