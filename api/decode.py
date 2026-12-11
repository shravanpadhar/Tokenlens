"""POST /api/decode {ids, vocab_size} -> {text, invalid_utf8}."""
from __future__ import annotations

import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import MAX_IDS, ApiError, ApiHandler, get_vocab_size, load_tokenizer, method_guard, require_dict  # noqa: E402


def handle(method: str, body: object, ctx: dict) -> tuple[int, dict]:
    method_guard(method, "POST")
    body = require_dict(body)
    ids = body.get("ids")
    vocab_size = get_vocab_size(body)
    if not isinstance(ids, list):
        raise ApiError("BAD_INPUT", "'ids' must be a list of integers.")
    if len(ids) > MAX_IDS:
        raise ApiError("BAD_INPUT", f"At most {MAX_IDS:,} IDs per request.")
    tok = load_tokenizer(vocab_size)
    max_id = vocab_size + len(tok.special_tokens) - 1
    for i in ids:
        if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i <= max_id:
            raise ApiError("BAD_INPUT", f"Every ID must be an integer from 0 to {max_id}.")
    raw = tok.decode_bytes(ids)
    try:
        text = raw.decode("utf-8")
        invalid = False
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
        invalid = True
    return 200, {"text": text, "invalid_utf8": invalid}


class handler(ApiHandler, BaseHTTPRequestHandler):  # noqa: N801
    route = staticmethod(handle)
