import os
from pathlib import Path
import shutil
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

    SCANNER = Path(__file__).resolve().parents[1] / "scripts" / "leak-scan.sh"

    def scan(self, tmp, root=None, extra=None, cwd=None):
        env = {k: v for k, v in os.environ.items() if k != "LEAK_SCAN_EXTRA"}
        env.update(HOME=tmp, LEAK_SCAN_ROOT=str(root or Path(tmp, "tree")), GIT_CEILING_DIRECTORIES=tmp)
        if extra is not None:
            env["LEAK_SCAN_EXTRA"] = extra
        run = subprocess.run(["sh", str(self.SCANNER)], env=env, cwd=cwd or tmp, capture_output=True, text=True)
        return run.returncode, run.stdout.strip(), run.stderr

    def tree(self, tmp, text="example private fixture value\n"):
        Path(tmp, "tree").mkdir()
        Path(tmp, "tree", "sample.txt").write_text(text)
        Path(tmp, "terms").write_text("private fixture\n")

    def test_private_terms_that_cannot_be_applied_are_never_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(tmp)
            for extra in (tmp + "/typo", tmp):  # a missing file, and one that cannot be read as a file
                code, out, err = self.scan(tmp, extra=extra)
                self.assertEqual((code, out), (2, ""))
                self.assertIn("cannot read the private terms", err)
            Path(tmp, ".config", "cu-local", "leak-terms").mkdir(parents=True)
            self.assertEqual(self.scan(tmp)[:2], (2, ""))

    def test_private_terms_from_a_relative_path_or_a_windows_editor(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(tmp)
            self.assertEqual(self.scan(tmp, extra="terms")[:2], (1, "./sample.txt"))
            Path(tmp, "terms").write_bytes(b"private fixture\r\n\r\n")
            self.assertEqual(self.scan(tmp, extra=tmp + "/terms")[:2], (1, "./sample.txt"))

    def test_clean_tree_without_private_terms_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.tree(tmp)
            code, out, err = self.scan(tmp)
            self.assertEqual((code, out), (0, "clean"))
            self.assertIn("no private terms", err)

    @unittest.skipUnless(shutil.which("git"), "needs git")
    def test_scan_of_nothing_is_not_clean(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, copy = Path(tmp, "repo"), Path(tmp, "repo", "ignored", "copy")
            copy.mkdir(parents=True)
            (copy / "notes.txt").write_text("server at 10" + ".1.2.3\n")
            (repo / ".gitignore").write_text("ignored/\n")
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            code, out, err = self.scan(tmp, root=copy)
            self.assertEqual((code, out), (2, ""))
            self.assertIn("no files to scan", err)
