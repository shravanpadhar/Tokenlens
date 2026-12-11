"""Local dev server (stdlib only): serves public/ and routes /api/<name> to api/<name>.py.

    python scripts/dev_server.py            # http://localhost:8000
    python scripts/dev_server.py --port 9000

Reads ``.env`` from the repo root with a tiny parser (no python-dotenv).
Mirrors Vercel's layout: one module per route, each exposing ``handle``.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "public"
API = ROOT / "api"
ROUTE_RE = re.compile(r"^/api/([a-z_]+)/?$")


def load_env(path: Path = ROOT / ".env") -> None:
    """Load KEY=VALUE lines into os.environ (existing variables win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def _route_module(name: str):
    if name.startswith("_") or not (API / f"{name}.py").exists():
        return None
    return importlib.import_module(name)


class DevHandler(SimpleHTTPRequestHandler):
    """Static files from public/, plus /api/* dispatch."""

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        if not self.path.startswith("/api/"):
            self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def _api(self, method: str) -> bool:
        m = ROUTE_RE.match(urlparse(self.path).path)
        if not m:
            return False
        from _common import ApiHandler, MAX_BODY_BYTES, run_route  # noqa: F401

        module = _route_module(m.group(1))
        if module is None:
            payload = {"error": {"code": "NOT_FOUND", "message": "No such API route."}}
            self._json(404, payload)
            return True
        raw = None
        if method == "POST":
            length = int(self.headers.get("content-length") or 0)
            raw = self.rfile.read(min(length, MAX_BODY_BYTES + 1)) if length else b""
        status, payload = run_route(module.handle, method, raw, self.headers)
        self._json(status, payload)
        return True

    def _json(self, status: int, payload: dict) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict) and err.get("retry_after"):
            self.send_header("Retry-After", str(err["retry_after"]))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        if not self._api("GET"):
            super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if not self._api("POST"):
            self.send_error(405)

    def log_message(self, fmt: str, *args) -> None:
        sys.stderr.write(f"{self.command} {self.path}\n")


def make_server(port: int = 8000, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    for p in (str(ROOT), str(API)):
        if p not in sys.path:
            sys.path.insert(0, p)
    handler = partial(DevHandler, directory=str(PUBLIC))
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    load_env()
    server = make_server(args.port, args.host)
    print(f"TokenLens dev server on http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
