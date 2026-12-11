"""Shared plumbing for the Vercel Python functions (stdlib only).

Each route file (``api/encode.py`` ...) defines a pure function
``handle(method, body, ctx) -> (status, payload)`` and a thin
``class handler(BaseHTTPRequestHandler)`` that Vercel calls. Keeping the logic
in a pure function lets the tests and the local dev server call it directly.

This module:
    * puts the repo root on ``sys.path`` so ``import bpe`` works on Vercel;
    * loads ``artifacts/tokenizer.json`` lazily, once per warm instance, and
      caches one truncated tokenizer per vocab size;
    * reads and writes JSON with a body-size cap, security headers and an
      optional CORS allow-list;
    * provides a per-IP sliding-window rate limiter.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Callable

API_DIR = Path(__file__).resolve().parent
ROOT = API_DIR.parent
for p in (str(ROOT), str(API_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bpe import Tokenizer, __version__  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("tokenlens.api")

ARTIFACT = ROOT / "artifacts" / "tokenizer.json"
ALLOWED_VOCAB_SIZES = (512, 1024, 2048, 4096, 8192)
MAX_BODY_BYTES = 20_000
MAX_TEXT_CHARS = 5_000
MAX_IDS = 5_000

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "X-Frame-Options": "DENY",
    "Cache-Control": "no-store",
}


class ApiError(Exception):
    """An error that maps to the standard error JSON."""

    STATUS = {"BAD_INPUT": 400, "NOT_FOUND": 404, "METHOD_NOT_ALLOWED": 405,
              "RATE_LIMITED": 429, "SERVER_ERROR": 500, "AI_UNAVAILABLE": 503}

    def __init__(self, code: str, message: str, retry_after: int | None = None,
                 extra: dict | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_after = retry_after
        self.extra = extra or {}

    @property
    def status(self) -> int:
        return self.STATUS.get(self.code, 500)

    def payload(self) -> dict:
        err: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.retry_after is not None:
            err["retry_after"] = self.retry_after
        out: dict[str, Any] = {"error": err}
        out.update(self.extra)
        return out


# ------------------------------------------------------------- tokenizer
_tok_lock = threading.Lock()
_full: Tokenizer | None = None
_by_size: dict[int, Tokenizer] = {}


def full_tokenizer() -> Tokenizer:
    global _full
    with _tok_lock:
        if _full is None:
            _full = Tokenizer.load(ARTIFACT)
        return _full


def available_vocab_sizes() -> list[int]:
    try:
        max_size = full_tokenizer().vocab_size
    except FileNotFoundError:
        return []
    return [v for v in ALLOWED_VOCAB_SIZES if v <= max_size]


def load_tokenizer(vocab_size: int) -> Tokenizer:
    """Tokenizer with ``vocab_size`` tokens, cached per size."""
    tok = _by_size.get(vocab_size)
    if tok is not None:
        return tok
    full = full_tokenizer()
    with _tok_lock:
        tok = _by_size.get(vocab_size)
        if tok is None:
            tok = full if vocab_size == full.vocab_size else full.truncate(vocab_size)
            _by_size[vocab_size] = tok
    return tok


# ------------------------------------------------------------- validation
def require_dict(body: Any) -> dict:
    if not isinstance(body, dict):
        raise ApiError("BAD_INPUT", "Request body must be a JSON object.")
    return body


def get_text(body: dict, key: str = "text", max_chars: int = MAX_TEXT_CHARS,
             allow_empty: bool = True) -> str:
    value = body.get(key, "")
    if not isinstance(value, str):
        raise ApiError("BAD_INPUT", f"'{key}' must be a string.")
    if len(value) > max_chars:
        raise ApiError("BAD_INPUT", f"'{key}' is too long ({len(value):,} > {max_chars:,} characters).")
    if not allow_empty and not value.strip():
        raise ApiError("BAD_INPUT", f"'{key}' must not be empty.")
    return value


def get_vocab_size(body: dict, default: int = 4096) -> int:
    sizes = available_vocab_sizes()
    if "vocab_size" not in body or body["vocab_size"] is None:
        if not sizes:
            raise ApiError("SERVER_ERROR", "Tokenizer artifact is missing.")
        return default if default in sizes else sizes[-1]
    value = body["vocab_size"]
    if isinstance(value, bool) or not isinstance(value, int) or value not in ALLOWED_VOCAB_SIZES:
        raise ApiError("BAD_INPUT", f"'vocab_size' must be one of {list(ALLOWED_VOCAB_SIZES)}.")
    if value not in sizes:
        if not sizes:
            raise ApiError("SERVER_ERROR", "Tokenizer artifact is missing.")
        raise ApiError("BAD_INPUT", f"This deployment's tokenizer supports {sizes}.")
    return value


def get_int(body: dict, key: str, default: int, lo: int, hi: int) -> int:
    value = body.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
        raise ApiError("BAD_INPUT", f"'{key}' must be an integer from {lo} to {hi}.")
    return value


def get_choice(body: dict, key: str, choices: tuple[str, ...], default: str) -> str:
    value = body.get(key, default)
    if value not in choices:
        raise ApiError("BAD_INPUT", f"'{key}' must be one of {list(choices)}.")
    return value


# ------------------------------------------------------------- rate limit
class RateLimiter:
    """Per-key sliding window: at most ``limit`` hits per ``window`` seconds."""

    def __init__(self, limit: int, window: float = 60.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limit = limit
        self.window = window
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> int:
        """Record a hit. Returns 0 if allowed, else seconds until the next slot."""
        now = self._clock()
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return max(1, int(self.window - (now - q[0])) + 1)
            q.append(now)
            if len(self._hits) > 10_000:  # keep memory bounded
                for k in [k for k, v in self._hits.items() if not v][:5_000]:
                    del self._hits[k]
            return 0


def client_ip(headers: Any) -> str:
    fwd = headers.get("x-forwarded-for") if headers else None
    if fwd:
        return fwd.split(",")[0].strip()
    real = headers.get("x-real-ip") if headers else None
    return (real or "local").strip()


# ------------------------------------------------------------- HTTP glue
Context = dict  # {"headers": ..., "ip": str}
Route = Callable[[str, Any, Context], "tuple[int, dict]"]


def run_route(route: Route, method: str, raw_body: bytes | None, headers: Any) -> tuple[int, dict]:
    """Parse the body, call the route, and turn exceptions into error JSON."""
    try:
        body: Any = None
        if method == "POST":
            if raw_body is None:
                raise ApiError("BAD_INPUT", "Missing request body.")
            if len(raw_body) > MAX_BODY_BYTES:
                raise ApiError("BAD_INPUT", f"Request body is larger than {MAX_BODY_BYTES:,} bytes.")
            try:
                body = json.loads(raw_body.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ApiError("BAD_INPUT", "Request body is not valid JSON.") from None
        return route(method, body, {"headers": headers, "ip": client_ip(headers)})
    except ApiError as exc:
        return exc.status, exc.payload()
    except Exception:  # pragma: no cover - logged, never echoed
        log.exception("unhandled error")
        err = ApiError("SERVER_ERROR", "Something went wrong on our side.")
        return err.status, err.payload()


def cors_headers(request_headers: Any) -> dict[str, str]:
    allowed = os.environ.get("ALLOWED_ORIGIN", "").strip()
    origin = request_headers.get("origin") if request_headers else None
    if allowed and origin and origin == allowed:
        return {
            "Access-Control-Allow-Origin": allowed,
            "Vary": "Origin",
            "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
            "Access-Control-Allow-Headers": "Content-Type",
            "Access-Control-Max-Age": "600",
        }
    return {}


class ApiHandler(BaseHTTPRequestHandler):
    """Base request handler. Subclasses set ``route`` (a staticmethod)."""

    route: Route
    server_version = "TokenLens"

    def _send(self, status: int, payload: dict | None) -> None:
        data = b"" if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        if payload is not None:
            self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        for k, v in {**SECURITY_HEADERS, **cors_headers(self.headers)}.items():
            self.send_header(k, v)
        if payload and isinstance(payload.get("error"), dict) and payload["error"].get("retry_after"):
            self.send_header("Retry-After", str(payload["error"]["retry_after"]))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def _dispatch(self, method: str) -> None:
        raw = None
        if method == "POST":
            try:
                length = int(self.headers.get("content-length") or 0)
            except ValueError:
                length = 0
            if length > MAX_BODY_BYTES:
                self._send(400, ApiError("BAD_INPUT", "Request body too large.").payload())
                return
            raw = self.rfile.read(length) if length else b""
        status, payload = run_route(type(self).route, method, raw, self.headers)
        self._send(status, payload)

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch("POST")

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send(204, None)

    def log_message(self, fmt: str, *args: Any) -> None:  # keep IPs out of logs
        log.info("%s %s", self.command, self.path.split("?")[0])


def method_guard(method: str, *allowed: str) -> None:
    if method not in allowed:
        raise ApiError("METHOD_NOT_ALLOWED", f"Use {' or '.join(allowed)}.")


VERSION = __version__
