from __future__ import annotations

import unittest

from tests import _util  # noqa: F401
from bpe.stats import (
    bytes_per_token,
    letter_spans_tokens,
    letter_token_indices,
    tokens_per_word,
    wilson_interval,
)


def byte_encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


class StatsTest(unittest.TestCase):
    def test_bytes_per_token(self) -> None:
        self.assertEqual(bytes_per_token(byte_encode, "abc"), 1.0)
        self.assertEqual(bytes_per_token(byte_encode, ""), 0.0)
        self.assertEqual(bytes_per_token(lambda t: [1], "abcd"), 4.0)

    def test_tokens_per_word(self) -> None:
        self.assertEqual(tokens_per_word(byte_encode, "ab cd"), 2.5)
        self.assertEqual(tokens_per_word(byte_encode, "   "), 0.0)

    def test_letter_spans_tokens(self) -> None:
        self.assertTrue(letter_spans_tokens("strawberry", "r", ["str", "aw", "berry"]))
        self.assertFalse(letter_spans_tokens("strawberry", "r", ["strawberry"]))
        self.assertFalse(letter_spans_tokens("banana", "z", ["ban", "ana"]))
        self.assertTrue(letter_spans_tokens("Banana", "A", [" ban", "ana"]))

    def test_letter_spans_validates(self) -> None:
        with self.assertRaises(ValueError):
            letter_spans_tokens("strawberry", "r", ["straw"])

    def test_letter_token_indices(self) -> None:
        self.assertEqual(letter_token_indices("r", ["str", "aw", "berry"]), [0, 2])

    def test_wilson(self) -> None:
        lo, hi = wilson_interval(30, 60)
        self.assertAlmostEqual((lo + hi) / 2, 0.5, places=6)
        self.assertTrue(0.37 < lo < 0.38 and 0.62 < hi < 0.63)
        self.assertEqual(wilson_interval(0, 0), (0.0, 0.0))
        lo, hi = wilson_interval(60, 60)
        self.assertEqual(hi, 1.0)
        self.assertGreater(lo, 0.9)


if __name__ == "__main__":
    unittest.main()
