import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class LeakScanOutputTests(unittest.TestCase):
    def test_failed_scan_reports_location_without_printing_matching_line(self):
        scanner = Path(__file__).resolve().parents[1] / "scripts" / "leak-scan.sh"
        with tempfile.TemporaryDirectory() as tmp:
            tree = Path(tmp, "tree")
            tree.mkdir()
            (tree / "sample.txt").write_text("example private fixture value\n")
            terms = Path(tmp, "terms")
            terms.write_text("private fixture\n")
            env = dict(os.environ, LEAK_SCAN_ROOT=str(tree), LEAK_SCAN_EXTRA=str(terms),
                       GIT_CEILING_DIRECTORIES=tmp)
            run = subprocess.run(["sh", str(scanner)], env=env, capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            output = run.stdout + run.stderr
            self.assertIn("sample.txt", output)
            self.assertNotIn("private fixture", output)
