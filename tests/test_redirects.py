import urllib.request
import unittest
from unittest.mock import patch
from test_cu_local import cu


class RedirectPolicyTests(unittest.TestCase):
    def test_discovery_redirect_scopes_authorization_to_the_original_origin(self):
        destinations = ("https://first.invalid:443/next", "https://second.invalid/next",
                        "http://first.invalid/next", "https://first.invalid:444/next")

        def inspect(opener, req, *args, **kwargs):
            handler = next(h for h in opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
            for dest, expected in zip(destinations, (True, False, False, False)):
                redirected = handler.redirect_request(req, None, 302, "", {}, dest)
                with self.subTest(destination=dest):
                    self.assertEqual(redirected.has_header("Authorization"), expected)
            raise StopIteration

        with patch.object(urllib.request.OpenerDirector, "open", inspect), self.assertRaises(StopIteration):
            cu.http_json("https://first.invalid/v1/models", api_key="fixture")
