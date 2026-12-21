import contextlib
import http.client
import io
import json
import socket
import time
import unittest
from types import SimpleNamespace
from test_cu_local import chat_reply, cu, running_shim


class ShimHttpTests(unittest.TestCase):
    def post(self, url, path, body, chunked=False, **headers):
        """POST on a new connection. Returns the connection and the reply, already read."""
        host = url.split("/")[2]
        conn = http.client.HTTPConnection(host, timeout=10)
        self.addCleanup(conn.close)
        conn.request("POST", path, iter([body]) if chunked else body, headers, encode_chunked=chunked)
        reply = conn.getresponse()
        reply.data = reply.read()
        return conn, reply

    def test_refused_post_does_not_corrupt_the_next_request(self):
        body = b'{"model": "m", "input": "hi"}'
        with running_shim(lambda r: (200, chat_reply())) as (url, _):
            for path, sent, chunked in (("/v1/chat/completions", body, False), ("/v1/chat/completions", body, True),
                                        ("/v1/responses", None, False), ("/v1/responses", body, True)):
                with self.subTest(path=path, chunked=chunked):
                    conn, reply = self.post(url, path, sent, chunked)
                    self.assertIn(reply.status, (400, 404))
                    self.assertEqual(reply.getheader("Connection"), "close")
                    conn.request("POST", "/v1/responses", body)
                    self.assertEqual(conn.getresponse().status, 200)

    def test_refusal_reaches_a_client_that_sends_a_large_body(self):
        with running_shim(lambda r: (200, chat_reply())) as (url, _):
            self.assertEqual(self.post(url, "/v1/chat/completions", b" " * 20_000_000)[1].status, 404)

    def test_web_pages_cannot_use_the_key(self):
        body = b'{"input": "hi"}'
        with running_shim(lambda r: (200, chat_reply()), api_key="sk-demo-123456789") as (url, seen):
            for origin in ("https://attacker.example", "http://127.0.0.1.attacker.example", "null", "http://[broken"):
                with self.subTest(origin=origin):
                    self.assertEqual(self.post(url, "/v1/responses", body, **{"Origin": origin, "Content-Type": "text/plain"})[1].status, 403)
            self.assertEqual(seen, [])
            for origin in ("http://localhost:3000", "http://127.0.0.1:8080", "http://tauri.localhost", "app://obsidian.md", "vscode-webview://1a2b"):  # a page of the user's own
                self.assertEqual(self.post(url, "/v1/responses", body, Origin=origin)[1].status, 200)

    def test_origin_can_be_allowed(self):
        for allowed, status in (((), 403), (("http://gpu-box:3000",), 200), (("*",), 200), (("http://gpu-box",), 403)):
            with self.subTest(allowed=allowed), running_shim(lambda r: (200, chat_reply()), allow_origins=allowed) as (url, _):
                self.assertEqual(self.post(url, "/v1/responses", b'{"input": "hi"}', Origin="http://gpu-box:3000")[1].status, status)

    def test_see_other_is_followed(self):  # Modal answers a slow request with 303 and the address of the result
        def reply(request):
            return (200, chat_reply()) if "result=1" in request["path"] else (303, b"", {"Location": "/v1/chat/completions?result=1"})
        srv = cu.http.server
        class Upstream(srv.BaseHTTPRequestHandler):
            def answer(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                status, body, *headers = reply({"path": self.path})
                self.send_response(status)
                for k, v in (headers[0] if headers else {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            do_GET = do_POST = answer
            def log_message(self, *_):
                pass
        with srv.ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as up:
            cu.threading.Thread(target=up.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
            try:
                self.assertEqual(cu.probe_outcome(cu.probe_responses("http://127.0.0.1:%d/v1" % up.server_address[1], "m")), "no")
                self.assertEqual(cu.http_json("http://127.0.0.1:%d/v1/x" % up.server_address[1], {"a": 1})[0], 200)
            finally:
                up.shutdown()

    def test_log_that_cannot_be_written_costs_no_reply(self):
        with running_shim(lambda r: (200, chat_reply()), log="/dev/null/shim.log") as (url, _):
            self.assertEqual(cu.http_json(url + "/responses", {"input": "hi"})[0], 200)

    def test_models_errors_keep_their_status(self):
        for status, shown in ((401, 401), (404, 404), (503, 503)):
            with self.subTest(status=status), running_shim(lambda r: (status, b'{"error":"no such key"}')) as (url, _):
                code, data = cu.http_json(url + "/models")
                self.assertEqual(code, shown)
                self.assertIn("no such key", data["error"]["message"])

    def test_redirect_names_the_address_to_use(self):
        # urllib would turn the POST into a GET without a body, and the server would answer 405.
        for status in (301, 302, 307, 308):
            with self.subTest(status=status), running_shim(lambda r: (status, b"", {"Location": "https://gw.invalid/v1/x"})) as (url, seen):
                code, data = cu.http_json(url + "/responses", {"input": "hi"})
                self.assertEqual((code, len(seen)), (502, 1))
                self.assertIn("https://gw.invalid/v1/x", data["error"]["message"])

    def test_upgrade_to_https_is_not_reported_as_a_bad_key(self):
        request = cu.urllib.request.Request("http://gw.invalid/v1/models", headers={"Authorization": "Bearer x"})
        for code in (301, 308):
            with self.assertRaisesRegex(cu.urllib.error.URLError, "https://gw.invalid/v1/models"):
                cu.EndpointRedirectHandler().redirect_request(request, None, code, "", {}, "https://gw.invalid/v1/models")

    def test_client_that_hangs_up_leaves_no_traceback(self):
        def slow(request):
            time.sleep(0.3)
            return 502, b"rejected key sk-demo-123456789 " + b"x" * 5_000_000

        err = io.StringIO()
        with contextlib.redirect_stderr(err), running_shim(slow, api_key="sk-demo-123456789") as (url, _):
            host, port = url.split("/")[2].split(":")
            for _ in range(3):
                with socket.create_connection((host, int(port))) as s:
                    s.sendall(b"POST /v1/responses HTTP/1.1\r\nHost: x\r\nContent-Length: 14\r\n\r\n" + b'{"input":"hi"}')
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\0\0\0\0\0\0\0")  # close with a reset
            time.sleep(0.8)
        self.assertNotIn("Traceback", err.getvalue())
        self.assertNotIn("sk-demo", err.getvalue())


class RedactionTests(unittest.TestCase):
    def test_placeholder_keys_leave_messages_readable(self):
        for key, text in (("x", "maximum context length exceeded"), ("ollama", "run 'ollama pull qwen3'"),
                          ("test", 'model "qwen3:latest" not found'), ("none", 'use "none" or "auto"')):
            for api_key, headers in ((key, {}), (None, {"Authorization": "Bearer " + key})):
                handler = object.__new__(cu.ShimHandler)
                handler.server, handler.headers = SimpleNamespace(api_key=api_key), headers
                with self.subTest(key=key):
                    self.assertEqual(handler._redact(text), text)

    def test_keys_are_hidden(self):
        self.assertEqual(cu.redact("wrong key: sk/ab+12345=", "sk/ab+12345="), "wrong key: [redacted]")
        self.assertEqual(cu.redact("Invalid API key: abc123.", "abc123"), "Invalid API key: [redacted].")
        self.assertEqual(cu.redact("Authorization: bearer abc123", "abc123"), "Authorization: bearer [redacted]")
        self.assertNotIn("0123456789", cu.redact("Bearer 0123456789", None))
