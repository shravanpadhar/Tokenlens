"""API route tests: pure handlers, plus one real HTTP round trip through the dev server."""
from __future__ import annotations

import importlib
import io
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request

from tests._util import ROOT

sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "scripts"))

import _common  # noqa: E402
from _common import run_route  # noqa: E402

encode = importlib.import_module("encode")
decode = importlib.import_module("decode")
train_toy = importlib.import_module("train_toy")
health = importlib.import_module("health")


def call(module, body=None, method="POST", headers=None):
    raw = None if body is None else json.dumps(body).encode()
    if method == "POST" and raw is None:
        raw = b""
    return run_route(module.handle, method, raw, headers or {})


class HandlerTest(unittest.TestCase):
    def test_health(self) -> None:
        status, out = call(health, method="GET")
        self.assertEqual(status, 200)
        self.assertTrue(out["ok"])
        self.assertIn(512, out["vocab_sizes"])
        self.assertIn("groq", out["ai_configured"])

    def test_health_rejects_post(self) -> None:
        status, out = call(health, {})
        self.assertEqual(status, 405)

    def test_encode_happy_path(self) -> None:
        status, out = call(encode, {"text": "strawberry नमस्ते 🙂", "vocab_size": 512})
        self.assertEqual(status, 200)
        self.assertEqual(out["n_chars"], len("strawberry नमस्ते 🙂"))
        self.assertEqual(out["n_tokens"], len(out["ids"]))
        self.assertGreater(out["bytes_per_token"], 1)
        tok = out["tokens"][0]
        self.assertEqual(set(tok), {"id", "display", "bytes_hex", "partial", "special", "rank"})

    def test_encode_default_vocab(self) -> None:
        status, out = call(encode, {"text": "hello"})
        self.assertEqual(status, 200)
        self.assertIn(out["vocab_size"], _common.ALLOWED_VOCAB_SIZES)

    def test_encode_too_long(self) -> None:
        status, out = call(encode, {"text": "a" * 5001})
        self.assertEqual(status, 400)
        self.assertEqual(out["error"]["code"], "BAD_INPUT")

    def test_encode_bad_vocab(self) -> None:
        for bad in (300, "512", True, 999999):
            status, out = call(encode, {"text": "x", "vocab_size": bad})
            self.assertEqual(status, 400, msg=bad)

    def test_bad_json(self) -> None:
        status, out = run_route(encode.handle, "POST", b"{not json", {})
        self.assertEqual(status, 400)
        status, out = run_route(encode.handle, "POST", b"[1,2]", {})
        self.assertEqual(status, 400)

    def test_body_cap(self) -> None:
        status, out = run_route(encode.handle, "POST", b" " * 20_001, {})
        self.assertEqual(status, 400)

    def test_decode(self) -> None:
        status, out = call(decode, {"ids": [104, 105], "vocab_size": 512})
        self.assertEqual((status, out["text"], out["invalid_utf8"]), (200, "hi", False))

    def test_decode_invalid_id(self) -> None:
        status, out = call(decode, {"ids": [104, 513], "vocab_size": 512})
        self.assertEqual(status, 400)
        status, out = call(decode, {"ids": [-1], "vocab_size": 512})
        self.assertEqual(status, 400)

    def test_decode_partial_utf8(self) -> None:
        status, out = call(decode, {"ids": [0xE0], "vocab_size": 512})
        self.assertEqual(status, 200)
        self.assertTrue(out["invalid_utf8"])
        self.assertEqual(out["text"], "�")

    def test_train_toy(self) -> None:
        status, out = call(train_toy, {"text": "low lower lowest newer wider " * 2, "num_merges": 5})
        self.assertEqual(status, 200)
        self.assertEqual(len(out["steps"]), 5)
        first = out["steps"][0]
        self.assertEqual(first["new_id"], 256)
        self.assertLessEqual(len(first["top_pairs"]), 5)
        self.assertLess(out["steps"][-1]["n_tokens"], out["initial"]["n_tokens"])

    def test_train_toy_limits(self) -> None:
        self.assertEqual(call(train_toy, {"text": "abc abc", "num_merges": 31})[0], 400)
        self.assertEqual(call(train_toy, {"text": "a" * 2001})[0], 400)
        self.assertEqual(call(train_toy, {"text": "   "})[0], 400)


class RateLimiterTest(unittest.TestCase):
    def test_sliding_window(self) -> None:
        now = [0.0]
        rl = _common.RateLimiter(10, 60, clock=lambda: now[0])
        for _ in range(10):
            self.assertEqual(rl.check("1.2.3.4"), 0)
        self.assertGreater(rl.check("1.2.3.4"), 0)  # 11th call within a minute
        self.assertEqual(rl.check("5.6.7.8"), 0)  # other IPs unaffected
        now[0] = 61.0
        self.assertEqual(rl.check("1.2.3.4"), 0)

    def test_client_ip(self) -> None:
        self.assertEqual(_common.client_ip({"x-forwarded-for": "9.9.9.9, 10.0.0.1"}), "9.9.9.9")
        self.assertEqual(_common.client_ip({}), "local")


class DevServerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import dev_server

        cls.server = dev_server.make_server(port=0)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"

    def test_encode_over_http(self) -> None:
        req = urllib.request.Request(self.url("/api/encode"), data=json.dumps({"text": "strawberry"}).encode(),
                                     method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            out = json.loads(resp.read())
        self.assertGreaterEqual(out["n_tokens"], 1)

    def test_unknown_route(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(self.url("/api/_common"), timeout=5)
        self.assertEqual(ctx.exception.code, 404)

    def test_static_page(self) -> None:
        with urllib.request.urlopen(self.url("/index.html"), timeout=5) as resp:
            self.assertIn(b"TokenLens", resp.read())


class VercelHandlerShapeTest(unittest.TestCase):
    def test_handler_classes(self) -> None:
        from http.server import BaseHTTPRequestHandler

        for module in (encode, decode, train_toy, health, importlib.import_module("count_letters")):
            self.assertTrue(issubclass(module.handler, BaseHTTPRequestHandler), module.__name__)

    def test_handler_writes_json(self) -> None:
        """Drive the Vercel-style handler class with an in-memory request."""
        body = json.dumps({"text": "hi", "vocab_size": 512}).encode()
        raw = (b"POST /api/encode HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
               b"Content-Length: " + str(len(body)).encode() + b"\r\n\r\n" + body)

        class FakeSocket:
            def __init__(self) -> None:
                self.out = io.BytesIO()

            def makefile(self, mode, *a, **k):
                return io.BytesIO(raw) if "r" in mode else self.out

            def sendall(self, data):  # used by newer http.server versions
                self.out.write(data)

        sock = FakeSocket()

        class Probe(encode.handler):
            def finish(self) -> None:  # keep the BytesIO open for inspection
                pass

        Probe(sock, ("127.0.0.1", 1234), None)
        response = sock.out.getvalue()
        self.assertIn(b"200", response.split(b"\r\n")[0])
        self.assertIn(b"X-Content-Type-Options: nosniff", response)
        payload = json.loads(response.split(b"\r\n\r\n", 1)[1])
        self.assertEqual(payload["ids"], [104, 105])


if __name__ == "__main__":
    unittest.main()
