import contextlib
import io
from unittest.mock import patch
import unittest
from test_cu_local import cu


class ShimCleanupTests(unittest.TestCase):
    def test_standalone_shutdown_and_failed_run_setup_release_the_listener(self):
        for command in ("shim", "run"):
            with self.subTest(command=command):
                server = cu.start_shim("http://test.invalid/v1")
                try:
                    with patch.object(cu, "start_shim", return_value=server), contextlib.redirect_stderr(io.StringIO()):
                        if command == "shim":
                            with patch.object(cu.time, "sleep", side_effect=KeyboardInterrupt):
                                cu.main(["shim", "--upstream", "http://test.invalid/v1"])
                        else:
                            with patch.object(cu, "codex_binary", return_value=cu.sys.executable), patch.object(
                                cu, "resolve_model", return_value=("m", 32768)
                            ), patch.object(cu, "load_user_config", return_value={}), patch.object(
                                cu, "prepare_home", side_effect=OSError("fixture unavailable")
                            ), self.assertRaises(OSError):
                                cu.main(["run", "--endpoint", "http://test.invalid/v1", "--shim", "on", "example"])
                    self.assertEqual(server.fileno(), -1)
                finally:
                    server.shutdown()
                    server.server_close()
