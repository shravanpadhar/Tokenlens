"""Shared helpers for tests."""
from __future__ import annotations

import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"

MIXED_TEXT = (
    "The quick brown fox doesn't jump over 12345 lazy dogs. "
    "नमस्ते दुनिया, यह एक परीक्षण है। हिन्दी में मात्राएँ होती हैं। "
    "def hello(name):\n    return f'hi {name}'  # 42\n\n"
    "🙂 emojis are bytes too! 🍓🍓 strawberry strawberry straw berry. "
) * 6


def read_sample(name: str) -> str:
    with open(DATA / name, encoding="utf-8", newline="") as fh:
        return fh.read()


ALPHABETS = {
    "ascii": "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?'\"()-_",
    "devanagari": "कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसहािीुूृेैोौंःँ्",
    "emoji": "🙂🍓🚀🎉👍🏽❤️✨",
    "space": " \n\t  ",
}


def random_text(rng: random.Random, length: int) -> str:
    pools = list(ALPHABETS.values())
    out = []
    for _ in range(length):
        pool = rng.choice(pools)
        out.append(rng.choice(pool))
    return "".join(out)
