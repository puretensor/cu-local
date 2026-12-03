import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class BenchRenderTests(unittest.TestCase):
    def test_zero_second_success_matches_chart_table_and_description(self):
        script = Path(__file__).resolve().parents[1] / "scripts" / "render-bench.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "run.json").write_text(json.dumps({"slot": 1, "label": "sample", "results": [
                {"task": "finder", "seconds": 0.0, "ok": True, "input_tokens": 0}
            ]}))
            result = subprocess.run([sys.executable, str(script), ".", "chart.svg"], cwd=tmp,
                                    check=True, text=True, capture_output=True)
            self.assertIn("| sample | 0 s |", result.stdout)
            self.assertIn("finder 0 s", (root / "chart.svg").read_text())
            self.assertIn("0.0 s (1/1 passed)", (root / "chart.svg").read_text())
