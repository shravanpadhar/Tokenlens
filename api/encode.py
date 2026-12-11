"""POST /api/encode {text, vocab_size=4096, allow_special=false} -> tokens and stats."""
from __future__ import annotations

import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import ApiError, ApiHandler, get_text, get_vocab_size, load_tokenizer, method_guard, require_dict  # noqa: E402


def handle(method: str, body: object, ctx: dict) -> tuple[int, dict]:
    method_guard(method, "POST")
    body = require_dict(body)
    text = get_text(body)
    vocab_size = get_vocab_size(body)
    allow_special = body.get("allow_special", False)
    if not isinstance(allow_special, bool):
        raise ApiError("BAD_INPUT", "'allow_special' must be true or false.")
    tok = load_tokenizer(vocab_size)
    details = tok.encode_with_details(text, allow_special=allow_special)
    n_bytes = len(text.encode("utf-8"))
    n_tokens = len(details)
    return 200, {
        "vocab_size": vocab_size,
        "ids": [d["id"] for d in details],
        "tokens": [
            {"id": d["id"], "display": d["display"], "bytes_hex": d["bytes_hex"],
             "partial": d["partial"], "special": d["special"], "rank": d["rank"]}
            for d in details
        ],
        "n_tokens": n_tokens,
        "n_bytes": n_bytes,
        "n_chars": len(text),
        "bytes_per_token": round(n_bytes / n_tokens, 3) if n_tokens else 0,
    }


class handler(ApiHandler, BaseHTTPRequestHandler):  # noqa: N801
    route = staticmethod(handle)
