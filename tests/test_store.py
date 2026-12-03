import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from test_cu_local import cu


class SavedConfigTests(unittest.TestCase):
    def test_missing_is_optional_but_existing_unreadable_or_invalid_config_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cu, "USER_CONFIG", os.path.join(tmp, "config.json")):
            self.assertEqual(cu.load_user_config(), {})
            path = Path(cu.USER_CONFIG)
            for contents in ('{"endpoint":', '[]'):
                path.write_text(contents)
                with self.subTest(contents=contents), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    cu.load_user_config()
                self.assertEqual(path.read_text(), contents)
            with patch("builtins.open", side_effect=PermissionError("denied")), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cu.load_user_config()
