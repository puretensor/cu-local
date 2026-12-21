import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from test_cu_local import cu


class ConfigRaceTests(unittest.TestCase):
    def test_concurrent_successful_probes_both_survive(self):
        first_ready = threading.Event()
        release_first = threading.Event()
        second_started = threading.Event()
        real_replace = os.replace

        def publish(src, dest):
            data = json.loads(Path(src).read_text())
            if len(data["probe"]) == 1 and any("first.invalid" in k for k in data["probe"]):
                first_ready.set()
                self.assertTrue(release_first.wait(5))
            return real_replace(src, dest)

        def select(endpoint):
            if "second" in endpoint:
                second_started.set()
            return cu.decide_shim(SimpleNamespace(endpoint=endpoint, shim="auto", api_key=None, effort="low"), "m")

        with tempfile.TemporaryDirectory() as tmp, patch.object(cu, "STATE", tmp), patch.object(
            cu, "USER_CONFIG", str(Path(tmp, "config.json"))
        ), patch.object(cu, "probe_responses", return_value={"ok": True}), patch.object(
            cu.os, "replace", side_effect=publish
        ), ThreadPoolExecutor(2) as pool:
            first = pool.submit(select, "https://first.invalid/v1")
            self.assertTrue(first_ready.wait(5))
            try:
                second = pool.submit(select, "https://second.invalid/v1")
                self.assertTrue(second_started.wait(5))
                second_done = threading.Event()
                second.add_done_callback(lambda _: second_done.set())
                second_done.wait(0.3)
            finally:
                release_first.set()
            self.assertEqual((first.result(), second.result()), ("native", "native"))
            config = cu.load_user_config()
            self.assertEqual(len(config["probe"]), 2)
