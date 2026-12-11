"""POST /api/count_letters {word, letter, mode, model} -> truth vs the LLM's answer.

Order of work: validate -> truth -> token split -> cache -> rate limit ->
daily budget -> AI (Groq, then Gemini) -> recorded answer if all fail.
Only a validated A-Z word and one letter ever reach the LLM.
"""
from __future__ import annotations

import os
import re
import sys
from datetime import date
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _ai  # noqa: E402
from _common import (  # noqa: E402
    ApiError, ApiHandler, RateLimiter, available_vocab_sizes, get_choice, load_tokenizer,
    method_guard, require_dict,
)
from bpe.stats import letter_token_indices  # noqa: E402

WORD_RE = re.compile(r"^[A-Za-z]{1,30}$")
LETTER_RE = re.compile(r"^[A-Za-z]$")
SPLIT_VOCAB = 4096

limiter = RateLimiter(int(os.environ.get("RATE_LIMIT_PER_MIN", "10")))
budget = _ai.DailyBudget()
memory_cache = _ai.LRUCache(500)
_demo: dict | None = None


def demo_cache() -> dict:
    global _demo
    if _demo is None:
        _demo = _ai.load_demo_cache()
    return _demo


def token_split(word: str) -> dict:
    sizes = available_vocab_sizes()
    if not sizes:
        return {"tokens": [], "vocab_size": None}
    size = SPLIT_VOCAB if SPLIT_VOCAB in sizes else sizes[-1]
    tok = load_tokenizer(size)
    details = tok.encode_with_details(word)
    return {"tokens": [{"id": d["id"], "display": d["display"]} for d in details], "vocab_size": size}


def handle(method: str, body: object, ctx: dict) -> tuple[int, dict]:
    method_guard(method, "POST")
    body = require_dict(body)
    word = body.get("word")
    letter = body.get("letter")
    if not isinstance(word, str) or not WORD_RE.match(word):
        raise ApiError("BAD_INPUT", "Word must be 1-30 letters A-Z, no spaces or accents.")
    if not isinstance(letter, str) or not LETTER_RE.match(letter):
        raise ApiError("BAD_INPUT", "Letter must be a single letter A-Z.")
    mode = get_choice(body, "mode", _ai.MODES, "direct")
    role = get_choice(body, "model", _ai.ROLES, "small")
    word, letter = word.lower(), letter.lower()

    truth = word.count(letter)
    split = token_split(word)
    strings = [t["display"] for t in split["tokens"]]
    base = {
        "word": word, "letter": letter, "mode": mode, "model_role": role, "truth": truth,
        "tokens": split["tokens"], "split_vocab_size": split["vocab_size"],
        "letter_token_indices": letter_token_indices(letter, strings),
    }

    def result(answer: dict, cached: bool, degraded: bool = False, message: str | None = None) -> dict:
        llm = answer.get("llm_answer")
        out = {**base,
               "llm_answer": llm, "raw_reply": answer.get("raw_reply", ""),
               "correct": llm == truth, "provider": answer.get("provider"),
               "model": answer.get("model"), "cached": cached, "degraded": degraded,
               "recorded_on": answer.get("date")}
        if message:
            out["message"] = message
        return out

    key = _ai.cache_key(word, letter, mode, role)
    hit = demo_cache().get(key) or memory_cache.get(key)
    if hit:
        return 200, result(hit, cached=True)

    wait = limiter.check(ctx.get("ip", "local"))
    if wait:
        raise ApiError("RATE_LIMITED", f"You've hit the demo limit; try again in {wait} s.",
                       retry_after=wait, extra=base)

    def fallback(reason: str) -> tuple[int, dict]:
        near = _ai.nearest_cached(demo_cache(), word, letter, mode, role)
        if near:
            _, rec = near
            when = rec.get("date") or "an earlier run"
            return 200, result(rec, cached=True, degraded=True,
                               message=f"Live model unavailable; showing a recorded answer from {when}.")
        raise ApiError("AI_UNAVAILABLE", reason, retry_after=60, extra=base)

    if not any(_ai.configured().values()):
        return fallback("No live model is configured on this server.")
    if not budget.try_spend():
        return fallback("Today's live-model budget is used up. Try a preset word, or come back tomorrow.")

    try:
        answer = _ai.ask_count(word, letter, mode, role)
    except _ai.AIUnavailable:
        return fallback("The live model is unavailable right now. Please try again in a minute.")

    answer["date"] = date.today().isoformat()
    memory_cache.put(key, answer)
    return 200, result(answer, cached=False)


class handler(ApiHandler, BaseHTTPRequestHandler):  # noqa: N801
    route = staticmethod(handle)
