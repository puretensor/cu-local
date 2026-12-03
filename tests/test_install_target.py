import os
from pathlib import Path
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
