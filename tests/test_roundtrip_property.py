"""Hand-rolled property test: decode(encode(t)) == t for 500 seeded random strings."""
from __future__ import annotations

import random
import unittest

from tests._util import MIXED_TEXT, random_text, read_sample
from bpe import Tokenizer, train


class RoundTripPropertyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        corpus = read_sample("sample_en.txt") + read_sample("sample_hi.txt") + MIXED_TEXT
        cls.tok = Tokenizer(train(corpus, 512).merges)

    def test_500_random_strings(self) -> None:
        rng = random.Random(2026)
        for i in range(500):
            text = random_text(rng, rng.randint(0, 120))
            ids = self.tok.encode(text)
            self.assertEqual(self.tok.decode(ids), text, msg=f"case {i}: {text!r}")

    def test_held_out_samples(self) -> None:
        for name in ("sample_en.txt", "sample_hi.txt"):
            text = read_sample(name)
            self.assertEqual(self.tok.decode(self.tok.encode(text)), text)


if __name__ == "__main__":
    unittest.main()
