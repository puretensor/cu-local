import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class InstallTargetTests(unittest.TestCase):
    def test_directory_at_executable_path_is_reported_without_writing_into_it(self):
        installer = Path(__file__).resolve().parents[1] / "install.sh"
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp, "bin", "cu-local")
            target.mkdir(parents=True)
            result = subprocess.run(["sh", str(installer)], env=dict(os.environ, PREFIX=tmp), capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(list(target.iterdir()), [])

    @unittest.skipUnless(shutil.which("curl"), "needs curl")
    def test_download_that_is_no_cu_local_does_not_replace_a_working_install(self):
        installer = Path(__file__).resolve().parents[1] / "install.sh"
        for download in ("", "print('hello')\n", "<html></html>\n"):
            with self.subTest(download=download), tempfile.TemporaryDirectory() as tmp:
                Path(tmp, "cu_local.py").write_text(download)
                target = Path(tmp, "bin", "cu-local")
                target.parent.mkdir()
                target.write_text("the working install")
                with open(installer) as script:  # as in: curl ... | sh
                    result = subprocess.run(["sh"], stdin=script, capture_output=True, text=True,
                                            env=dict(os.environ, PREFIX=tmp, CU_LOCAL_RAW=Path(tmp).as_uri()))
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("nothing changed", result.stderr)
                self.assertEqual(target.read_text(), "the working install")
                self.assertEqual([p.name for p in target.parent.iterdir()], ["cu-local"])
