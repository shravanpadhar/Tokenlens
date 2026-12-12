"""LLM access for the Strawberry Lab: prompts, answer parsing, provider fallback, caching.

Stdlib only (``urllib``), so it runs on Vercel with no install and notebook 02
can import the *same* prompts and parser, keeping one source of truth.

Fallback chain (see the project spec, section 8.3)::

    Groq (10 s timeout, one retry on timeout only)
      -> Gemini (same rules)
      -> recorded answer from demo_cache.json (degraded=True)
      -> AIUnavailable (the route turns it into HTTP 503)

Never logs API keys or user IPs. Logs provider, status, latency and a short
hash of the input.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from datetime import date
from pathlib import Path
from typing import Any, Callable

log = logging.getLogger("tokenlens.ai")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TIMEOUT_S = 10.0

SYSTEM_PROMPT = "You are a precise assistant. Answer with a single integer and nothing else."
MODES = ("direct", "spelled")
ROLES = ("small", "reasoning")

DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "public" / "data" / "demo_cache.json"


class AIUnavailable(Exception):
    """Every provider failed and no recorded answer exists."""


class ProviderError(Exception):
    """One provider call failed. ``status`` is the HTTP status or a short reason."""

    def __init__(self, provider: str, status: Any, retry_after: float | None = None,
                 detail: str = "") -> None:
        super().__init__(f"{provider} failed: {status}" + (f" ({detail})" if detail else ""))
        self.provider = provider
        self.status = status
        self.retry_after = retry_after
        self.detail = detail  # short start of the error body; never contains our key


# ---------------------------------------------------------------- prompts
def spell_out(word: str) -> str:
    """'word' -> 'w o r d'."""
    return " ".join(word)


def build_prompt(word: str, letter: str, mode: str) -> list[dict[str, str]]:
    """Return chat messages for the counting question (shared with notebook 02)."""
    if mode == "direct":
        user = (
            f'How many times does the letter "{letter}" appear in the word "{word}"? '
            "Answer with only the number."
        )
    elif mode == "spelled":
        user = (
            f"Here is a word written letter by letter: {spell_out(word)}. "
            f'How many times does the letter "{letter}" appear? Answer with only the number.'
        )
    else:
        raise ValueError(f"unknown mode: {mode!r}")
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


_NUMBER_WORDS = {
    w: i
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
}
_INT_RE = re.compile(r"-?\d+")
_WORD_RE = re.compile(r"\b(" + "|".join(_NUMBER_WORDS) + r")\b", re.IGNORECASE)


def parse_int(reply: str | None) -> int | None:
    """First integer in the reply, else the first number word (zero..twenty), else None."""
    if not reply:
        return None
    m = _INT_RE.search(reply)
    if m:
        return int(m.group())
    m = _WORD_RE.search(reply)
    if m:
        return _NUMBER_WORDS[m.group(1).lower()]
    return None


def cache_key(word: str, letter: str, mode: str, role: str) -> str:
    return f"{word.lower()}|{letter.lower()}|{mode}|{role}"


def input_hash(word: str, letter: str, mode: str, role: str) -> str:
    return hashlib.sha256(cache_key(word, letter, mode, role).encode()).hexdigest()[:10]


# ------------------------------------------------------------- config
def model_for(role: str, provider: str) -> str | None:
    """Model ID from env vars. Groq has one per role; Gemini is the shared fallback."""
    if provider == "groq":
        if role == "small":
            return os.environ.get("GROQ_MODEL_SMALL") or None
        return os.environ.get("GROQ_MODEL_REASONING") or "openai/gpt-oss-20b"
    if provider == "gemini":
        return os.environ.get("GEMINI_MODEL") or None
    return None


def configured() -> dict[str, bool]:
    return {
        "groq": bool(os.environ.get("GROQ_API_KEY")),
        "gemini": bool(os.environ.get("GEMINI_API_KEY") and os.environ.get("GEMINI_MODEL")),
    }


# ------------------------------------------------------------- HTTP
# Python's default "Python-urllib/3.x" User-Agent is blocked by some API front-ends
# (Groq answers 403 to it), so every request names this client explicitly.
USER_AGENT = "tokenlens/1.0 (+https://github.com/shravanpadhar/Tokenlens)"


def _post_json(url: str, payload: dict, headers: dict[str, str], provider: str) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST", headers={"Content-Type": "application/json", "Accept": "application/json",
                 "User-Agent": USER_AGENT, **headers}
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        retry = exc.headers.get("retry-after") if exc.headers else None
        try:
            retry_s = float(retry) if retry else None
        except ValueError:
            retry_s = None
        try:
            detail = " ".join(exc.read(300).decode("utf-8", "replace").split())[:200]
        except Exception:
            detail = ""
        raise ProviderError(provider, exc.code, retry_s, detail) from None
    except (socket.timeout, TimeoutError):
        raise ProviderError(provider, "timeout") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, (socket.timeout, TimeoutError)):
            raise ProviderError(provider, "timeout") from None
        raise ProviderError(provider, "network") from None
    except (ValueError, json.JSONDecodeError):
        raise ProviderError(provider, "bad_json") from None


def call_groq(model: str, messages: list[dict[str, str]], **opts: Any) -> str:
    """Call Groq's OpenAI-compatible chat endpoint and return the final message content."""
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise ProviderError("groq", "no_key")
    payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0}
    payload.update(opts)
    body = _post_json(GROQ_URL, payload, {"Authorization": f"Bearer {key}"}, "groq")
    try:
        return (body["choices"][0]["message"].get("content") or "").strip()
    except (KeyError, IndexError, TypeError):
        raise ProviderError("groq", "bad_shape") from None


def call_gemini(model: str, prompt: list[dict[str, str]], **opts: Any) -> str:
    """Call Gemini generateContent with the same system + user text."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise ProviderError("gemini", "no_key")
    system = " ".join(m["content"] for m in prompt if m["role"] == "system")
    user = "\n".join(m["content"] for m in prompt if m["role"] != "system")
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": opts.get("max_tokens", 256)},
    }
    body = _post_json(
        GEMINI_URL.format(model=model), payload, {"x-goog-api-key": key}, "gemini"
    )
    try:
        parts = body["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
    except (KeyError, IndexError, TypeError):
        raise ProviderError("gemini", "bad_shape") from None


def groq_options(role: str) -> dict[str, Any]:
    if role == "reasoning":
        return {"max_completion_tokens": 512, "reasoning_effort": "low"}
    return {"max_completion_tokens": 8}


# ----------------------------------------------------- caches and budget
class LRUCache:
    """Small thread-safe LRU cache."""

    def __init__(self, capacity: int = 500) -> None:
        self.capacity = capacity
        self._data: OrderedDict[str, dict] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)


class DailyBudget:
    """Counts real AI calls per UTC day on this instance."""

    def __init__(self, limit: int | None = None, today: Callable[[], date] = date.today) -> None:
        self.limit = limit if limit is not None else int(os.environ.get("AI_DAILY_BUDGET", "300"))
        self._today = today
        self._day = today()
        self._used = 0
        self._lock = threading.Lock()

    def try_spend(self) -> bool:
        with self._lock:
            now = self._today()
            if now != self._day:
                self._day, self._used = now, 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True

    @property
    def used(self) -> int:
        return self._used


def load_demo_cache(path: Path | str = DEFAULT_CACHE_PATH) -> dict[str, dict]:
    """Load recorded answers. Missing or broken files give an empty cache."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    entries = data.get("entries", data) if isinstance(data, dict) else {}
    return {k: v for k, v in entries.items() if isinstance(v, dict) and "|" in k}


def nearest_cached(demo: dict[str, dict], word: str, letter: str, mode: str, role: str) -> tuple[str, dict] | None:
    """Exact key, else same word+letter in any condition, else None."""
    key = cache_key(word, letter, mode, role)
    if key in demo:
        return key, demo[key]
    prefix = f"{word.lower()}|{letter.lower()}|"
    for k, v in demo.items():
        if k.startswith(prefix):
            return k, v
    return None


# ---------------------------------------------------------- main entry
Caller = Callable[..., str]


def ask_count(
    word: str,
    letter: str,
    mode: str,
    role: str,
    *,
    groq: Caller | None = None,
    gemini: Caller | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Ask the configured providers in order. Returns a result dict or raises ProviderError.

    The returned dict has ``llm_answer, raw_reply, provider, model``.
    Raises :class:`AIUnavailable` when every provider fails.
    """
    if mode not in MODES or role not in ROLES:
        raise ValueError("bad mode or role")
    groq = groq or call_groq
    gemini = gemini or call_gemini
    messages = build_prompt(word, letter, mode)
    h = input_hash(word, letter, mode, role)

    attempts: list[tuple[str, str | None, Callable[[], str]]] = [
        ("groq", model_for(role, "groq"),
         lambda m=model_for(role, "groq"): groq(m, messages, **groq_options(role))),
        ("gemini", model_for(role, "gemini"),
         lambda m=model_for(role, "gemini"): gemini(m, messages)),
    ]
    failures: list[str] = []
    for provider, model, fn in attempts:
        if not model:
            failures.append(f"{provider}:no_model")
            continue
        for attempt in range(2):
            t0 = time.perf_counter()
            try:
                reply = fn()
            except ProviderError as exc:
                ms = int((time.perf_counter() - t0) * 1000)
                status = "auth" if exc.status in (401, 403) else exc.status
                log.warning("ai provider=%s status=%s ms=%d input=%s", provider, status, ms, h)
                if exc.status == "timeout" and attempt == 0:
                    sleep(1.0)
                    continue
                failures.append(f"{provider}:{status}")
                break
            ms = int((time.perf_counter() - t0) * 1000)
            log.info("ai provider=%s status=200 ms=%d input=%s", provider, ms, h)
            return {
                "llm_answer": parse_int(reply),
                "raw_reply": reply[:500],
                "provider": provider,
                "model": model,
            }
    raise AIUnavailable(", ".join(failures))
