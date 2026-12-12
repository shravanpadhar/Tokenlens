"""AI layer tests. urllib is mocked: no real network calls are ever made."""
from __future__ import annotations

import importlib
import io
import json
import os
import socket
import sys
import unittest
import urllib.error
from datetime import date
from unittest import mock

from tests._util import ROOT

sys.path.insert(0, str(ROOT / "api"))

import _ai  # noqa: E402

ENV = {
    "GROQ_API_KEY": "test-groq-key",
    "GROQ_MODEL_SMALL": "small-model",
    "GROQ_MODEL_REASONING": "reasoning-model",
    "GEMINI_API_KEY": "test-gemini-key",
    "GEMINI_MODEL": "gemini-model",
}


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def groq_ok(text: str) -> FakeResponse:
    return FakeResponse(json.dumps({"choices": [{"message": {"content": text}}]}).encode())


def gemini_ok(text: str) -> FakeResponse:
    return FakeResponse(json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]}).encode())


def http_error(code: int, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = {"retry-after": retry_after} if retry_after else {}
    return urllib.error.HTTPError("u", code, "err", headers, None)  # type: ignore[arg-type]


def router(groq, gemini):
    """Build a fake urlopen that dispatches on the request URL."""
    calls = []

    def fake(req, timeout=None):
        calls.append(req.full_url)
        action = groq if "groq.com" in req.full_url else gemini
        result = action() if callable(action) else action
        if isinstance(result, BaseException):
            raise result
        return result

    return fake, calls


class ParserTest(unittest.TestCase):
    def test_parse_int(self) -> None:
        self.assertEqual(_ai.parse_int("3"), 3)
        self.assertEqual(_ai.parse_int("There are 3 r's"), 3)
        self.assertEqual(_ai.parse_int("three"), 3)
        self.assertEqual(_ai.parse_int("Two."), 2)
        self.assertIsNone(_ai.parse_int(""))
        self.assertIsNone(_ai.parse_int(None))
        self.assertIsNone(_ai.parse_int("I don't know"))

    def test_prompts(self) -> None:
        direct = _ai.build_prompt("strawberry", "r", "direct")
        self.assertEqual(direct[0]["content"], _ai.SYSTEM_PROMPT)
        self.assertIn('"strawberry"', direct[1]["content"])
        spelled = _ai.build_prompt("straw", "r", "spelled")
        self.assertIn("s t r a w", spelled[1]["content"])
        with self.assertRaises(ValueError):
            _ai.build_prompt("x", "x", "other")


@mock.patch.dict(os.environ, ENV, clear=False)
class FallbackTest(unittest.TestCase):
    def ask(self, fake, role="small"):
        with mock.patch("urllib.request.urlopen", fake):
            return _ai.ask_count("strawberry", "r", "direct", role, sleep=lambda s: None)

    def test_groq_200(self) -> None:
        fake, calls = router(lambda: groq_ok("3"), lambda: gemini_ok("9"))
        out = self.ask(fake)
        self.assertEqual((out["provider"], out["llm_answer"], out["model"]), ("groq", 3, "small-model"))
        self.assertEqual(len(calls), 1)

    def test_429_uses_fallback_without_retry(self) -> None:
        fake, calls = router(http_error(429, "30"), lambda: gemini_ok("2"))
        out = self.ask(fake)
        self.assertEqual((out["provider"], out["llm_answer"]), ("gemini", 2))
        self.assertEqual(sum("groq.com" in c for c in calls), 1)  # never loop on 429

    def test_timeout_retries_once_then_falls_back(self) -> None:
        fake, calls = router(socket.timeout(), lambda: gemini_ok("3"))
        out = self.ask(fake)
        self.assertEqual(out["provider"], "gemini")
        self.assertEqual(sum("groq.com" in c for c in calls), 2)

    def test_5xx_and_auth_fall_back(self) -> None:
        for code in (500, 503, 401):
            fake, _ = router(http_error(code), lambda: gemini_ok("3"))
            self.assertEqual(self.ask(fake)["provider"], "gemini", msg=code)

    def test_both_fail(self) -> None:
        fake, _ = router(http_error(500), http_error(429))
        with self.assertRaises(_ai.AIUnavailable):
            self.ask(fake)

    def test_missing_key_skips_provider(self) -> None:
        fake, calls = router(lambda: groq_ok("1"), lambda: gemini_ok("3"))
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            out = self.ask(fake)
        self.assertEqual(out["provider"], "gemini")
        self.assertFalse(any("groq.com" in c for c in calls))

    def test_reasoning_options(self) -> None:
        seen = {}

        def fake(req, timeout=None):
            seen.update(json.loads(req.data))
            return groq_ok("3")

        out = self.ask(fake, role="reasoning")
        self.assertEqual(out["model"], "reasoning-model")
        self.assertEqual(seen["reasoning_effort"], "low")
        self.assertEqual(seen["max_completion_tokens"], 512)
        self.assertEqual(seen["temperature"], 0)

    def test_key_sent_in_header_not_url(self) -> None:
        seen = []

        def fake(req, timeout=None):
            seen.append(req)
            if "groq.com" in req.full_url:
                raise http_error(429)
            return gemini_ok("3")

        self.ask(fake)
        for req in seen:
            self.assertNotIn("test-", req.full_url)
        self.assertEqual(seen[1].get_header("X-goog-api-key"), "test-gemini-key")

    def test_custom_user_agent(self) -> None:
        # Groq's front-end answers 403 to the default "Python-urllib" agent.
        seen = []

        def fake(req, timeout=None):
            seen.append(req)
            return gemini_ok("3")

        self.ask(fake)
        agent = seen[0].get_header("User-agent")
        self.assertTrue(agent and agent.startswith("tokenlens/"))


class CacheBudgetTest(unittest.TestCase):
    def test_lru(self) -> None:
        c = _ai.LRUCache(2)
        c.put("a", {"x": 1})
        c.put("b", {"x": 2})
        c.get("a")
        c.put("c", {"x": 3})
        self.assertIsNone(c.get("b"))
        self.assertIsNotNone(c.get("a"))

    def test_daily_budget_resets(self) -> None:
        day = [date(2026, 1, 1)]
        b = _ai.DailyBudget(limit=2, today=lambda: day[0])
        self.assertTrue(b.try_spend() and b.try_spend())
        self.assertFalse(b.try_spend())
        day[0] = date(2026, 1, 2)
        self.assertTrue(b.try_spend())

    def test_nearest_cached(self) -> None:
        demo = {"banana|a|spelled|small": {"llm_answer": 3}}
        self.assertEqual(_ai.nearest_cached(demo, "banana", "a", "direct", "small")[0],
                         "banana|a|spelled|small")
        self.assertIsNone(_ai.nearest_cached(demo, "apple", "p", "direct", "small"))


@mock.patch.dict(os.environ, ENV, clear=False)
class CountLettersRouteTest(unittest.TestCase):
    def setUp(self) -> None:
        import _common

        self.cl = importlib.reload(importlib.import_module("count_letters"))
        self.cl._demo = {"banana|a|direct|small": {"llm_answer": 2, "raw_reply": "2", "provider": "groq",
                                                 "model": "m", "date": "2026-12-01"}}
        self.run_route = _common.run_route

    def post(self, body, ip="1.1.1.1"):
        return self.run_route(self.cl.handle, "POST", json.dumps(body).encode(), {"x-forwarded-for": ip})

    def test_validation(self) -> None:
        for body in ({"word": "straw berry", "letter": "r"}, {"word": "a" * 31, "letter": "a"},
                     {"word": "abc", "letter": "ab"}, {"word": "abc", "letter": "1"},
                     {"word": "abc", "letter": "a", "mode": "x"}, {"word": "naïve", "letter": "a"}):
            self.assertEqual(self.post(body)[0], 400, msg=body)

    def test_cached_answer(self) -> None:
        status, out = self.post({"word": "Banana", "letter": "A"})
        self.assertEqual(status, 200)
        self.assertTrue(out["cached"])
        self.assertEqual((out["truth"], out["llm_answer"], out["correct"]), (3, 2, False))

    def test_live_answer_then_memory_cache(self) -> None:
        fake, calls = router(lambda: groq_ok("3"), lambda: gemini_ok("0"))
        with mock.patch("urllib.request.urlopen", fake):
            status, out = self.post({"word": "strawberry", "letter": "r"})
            self.assertEqual((status, out["llm_answer"], out["correct"], out["cached"]), (200, 3, True, False))
            status, out = self.post({"word": "strawberry", "letter": "r"})
            self.assertTrue(out["cached"])
        self.assertEqual(len(calls), 1)

    def test_rate_limit_11th_call(self) -> None:
        fake, _ = router(lambda: groq_ok("1"), lambda: gemini_ok("1"))
        self.cl.limiter = type(self.cl.limiter)(10)
        with mock.patch("urllib.request.urlopen", fake):
            for i in range(10):
                self.assertEqual(self.post({"word": f"word{chr(97 + i)}"[:5] + chr(97 + i), "letter": "w"})[0], 200)
            status, out = self.post({"word": "another", "letter": "a"})
        self.assertEqual(status, 429)
        self.assertEqual(out["error"]["code"], "RATE_LIMITED")
        self.assertGreater(out["error"]["retry_after"], 0)

    def test_degraded_when_all_fail(self) -> None:
        fake, _ = router(http_error(500), http_error(500))
        self.cl._demo["mississippi|s|spelled|small"] = {"llm_answer": 4, "date": "2026-12-01"}
        with mock.patch("urllib.request.urlopen", fake):
            status, out = self.post({"word": "mississippi", "letter": "s"})
            self.assertEqual(status, 200)
            self.assertTrue(out["degraded"])
            self.assertIn("2026-12-01", out["message"])
            status, out = self.post({"word": "kayak", "letter": "k"})
        self.assertEqual(status, 503)
        self.assertEqual(out["error"]["code"], "AI_UNAVAILABLE")
        self.assertEqual(out["truth"], 2)


if __name__ == "__main__":
    unittest.main()
