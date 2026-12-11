"""Production smoke test (stdlib urllib): python scripts/smoke_test.py https://<app>.vercel.app

Checks /api/health, encode, decode, train_toy, one count_letters call and the
static pages. Exits non-zero on the first failure.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request


def call(base: str, path: str, body: dict | None = None) -> tuple[int, object, float]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method="POST" if data else "GET",
                                 headers={"Content-Type": "application/json", "User-Agent": "tokenlens-smoke"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw, status = resp.read(), resp.status
    except urllib.error.HTTPError as exc:
        raw, status = exc.read(), exc.code
    ms = (time.perf_counter() - t0) * 1000
    try:
        return status, json.loads(raw), ms
    except ValueError:
        return status, raw.decode("utf-8", "replace"), ms


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    base = sys.argv[1].rstrip("/")
    failures = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
        failures += not ok

    s, h, ms = call(base, "/api/health")
    check("health", s == 200 and isinstance(h, dict) and h.get("ok"), f"{ms:.0f} ms {h if s != 200 else h.get('vocab_sizes')}")
    sizes = h.get("vocab_sizes", [512]) if isinstance(h, dict) else [512]
    check("ai configured", isinstance(h, dict) and any(h.get("ai_configured", {}).values()), str(h.get("ai_configured") if isinstance(h, dict) else ""))

    s, d, ms = call(base, "/api/encode", {"text": "strawberry", "vocab_size": sizes[-1]})
    call(base, "/api/encode", {"text": "strawberry", "vocab_size": sizes[-1]})  # warm
    s2, d2, warm = call(base, "/api/encode", {"text": "strawberry", "vocab_size": sizes[-1]})
    check("encode", s == 200 and d.get("n_tokens", 0) >= 1, f"{[t['display'] for t in d.get('tokens', [])]} warm {warm:.0f} ms")

    s, d, ms = call(base, "/api/decode", {"ids": [104, 105], "vocab_size": sizes[0]})
    check("decode", s == 200 and d.get("text") == "hi", f"{ms:.0f} ms")

    s, d, ms = call(base, "/api/train_toy", {"text": "low lower lowest newer wider " * 3, "num_merges": 5})
    check("train_toy", s == 200 and len(d.get("steps", [])) == 5, f"{ms:.0f} ms")

    s, d, ms = call(base, "/api/encode", {"text": "x" * 5001})
    check("encode rejects long input", s == 400, f"status {s}")

    s, d, ms = call(base, "/api/count_letters", {"word": "strawberry", "letter": "r", "mode": "direct", "model": "small"})
    check("count_letters", s == 200 and d.get("truth") == 3,
          f"{ms:.0f} ms answer={d.get('llm_answer') if isinstance(d, dict) else d} provider={d.get('provider') if isinstance(d, dict) else ''}")

    for page in ("/", "/lab.html", "/how.html", "/findings.html", "/data/findings.json"):
        s, d, ms = call(base, page)
        check(f"page {page}", s == 200, f"{ms:.0f} ms")

    print("\nAll checks passed." if not failures else f"\n{failures} check(s) failed.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
