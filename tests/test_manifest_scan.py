import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from test_cu_local import cu


class ManifestDiscoveryTests(unittest.TestCase):
    def test_each_matching_manifest_is_statted_once_with_bundled_tie_preference(self):
        with tempfile.TemporaryDirectory() as tmp:
            for vendor in ("another", "openai-bundled"):
                p = Path(tmp, "plugins", "cache", vendor, "unified-computer-use", "1", ".mcp.json")
                p.parent.mkdir(parents=True)
                p.write_text("{}")
                os.utime(p, (100, 100))
            with patch.object(cu.os.path, "getmtime", wraps=os.path.getmtime) as stat:
                chosen = cu.find_plugin_manifest(tmp)
            self.assertEqual(Path(chosen), p)
            self.assertEqual(stat.call_count, 2)
