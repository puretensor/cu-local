import unittest
from test_cu_local import cu, fake_profile


class ProfileFallbackTests(unittest.TestCase):
    def test_skip_preferred_stub_when_an_installed_profile_is_usable(self):
        usable = fake_profile(slug="available")
        selected = cu.pick_profile([{"slug": cu.PREFERRED_PROFILES[0]}, usable])
        self.assertEqual(selected, usable)
        self.assertEqual(cu.build_catalog_entry(selected, "m", 32768, False)["slug"], "m")

    def test_preferred_profile_needs_no_tool_mode(self):
        # Codex leaves out a value it does not know, and build_catalog_entry sets its own.
        for change in ({"tool_mode": None}, {}):
            preferred = dict(fake_profile(slug=cu.PREFERRED_PROFILES[0]), **change)
            if not change:
                del preferred["tool_mode"]
            self.assertIs(cu.pick_profile([fake_profile(slug="other"), preferred]), preferred)
            with self.assertRaises(ValueError):
                cu.pick_profile([dict(preferred, slug="helper")])  # but it is what marks an unknown one as usable
