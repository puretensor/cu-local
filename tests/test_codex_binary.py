import contextlib
import io
import os
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from test_cu_local import cu


class CodexExecutableTests(unittest.TestCase):
    def test_non_executable_path_fails_before_probes(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp, "codex")
            binary.write_text("fixture")
            with patch.dict(os.environ, {"CU_CODEX": str(binary)}), patch.object(cu, "load_user_config", return_value={}), patch.object(
                cu, "resolve_model", side_effect=AssertionError("network discovery started before checking the executable")
            ), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cu.main(["run", "--endpoint", "https://test.invalid/v1", "example"])
