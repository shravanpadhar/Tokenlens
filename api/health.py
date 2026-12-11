"""GET /api/health: liveness, version, available vocab sizes, which AI providers are set up."""
from __future__ import annotations

import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _ai  # noqa: E402
from _common import VERSION, ApiHandler, available_vocab_sizes, full_tokenizer, method_guard  # noqa: E402


def handle(method: str, body: object, ctx: dict) -> tuple[int, dict]:
    method_guard(method, "GET")
    sizes = available_vocab_sizes()
    meta = {}
    if sizes:
        tok = full_tokenizer()
        meta = {"placeholder": bool(tok.metadata.get("placeholder")),
                "trained_bytes": (tok.metadata.get("trained_on") or {}).get("bytes")}
    return 200, {
        "ok": bool(sizes),
        "version": VERSION,
        "vocab_sizes": sizes,
        "tokenizer": meta,
        "ai_configured": _ai.configured(),
    }


class handler(ApiHandler, BaseHTTPRequestHandler):  # noqa: N801  (Vercel needs this name)
    route = staticmethod(handle)
