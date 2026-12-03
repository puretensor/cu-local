import unittest
from test_cu_local import cu, fake_profile


class ProfileFallbackTests(unittest.TestCase):
    def test_skip_preferred_stub_when_an_installed_profile_is_usable(self):
        usable = fake_profile(slug="available")
        selected = cu.pick_profile([{"slug": cu.PREFERRED_PROFILES[0]}, usable])
        self.assertEqual(selected, usable)
        self.assertEqual(cu.build_catalog_entry(selected, "m", 32768, False)["slug"], "m")
