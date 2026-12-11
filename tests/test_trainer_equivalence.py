from __future__ import annotations

import random
import unittest
from collections import Counter

from tests._util import MIXED_TEXT, read_sample
from bpe.trainer import train
from bpe.trainer_naive import chunk_counts_from_text, train_naive


class EquivalenceTest(unittest.TestCase):
    def test_sample_en_300(self) -> None:
        text = read_sample("sample_en.txt")
        self.assertEqual(train(text, 256 + 300).merges, train_naive(text, 300))

    def test_mixed_200(self) -> None:
        self.assertEqual(train(MIXED_TEXT, 256 + 200).merges, train_naive(MIXED_TEXT, 200))

    def test_random_strings(self) -> None:
        rng = random.Random(1234)
        for k in range(20):
            n = rng.randint(200, 2000)
            letters = "abcde" if k % 2 else "abcdefghij"
            text = "".join(rng.choice(letters + "  ") for _ in range(n))
            with self.subTest(seed_index=k):
                self.assertEqual(train(text, 256 + 60).merges, train_naive(text, 60))

    def test_without_pretokenizer(self) -> None:
        text = "aaabdaaabac" * 5 + "aaaa"
        self.assertEqual(
            train(text, 256 + 15, use_pretokenizer=False).merges,
            train_naive(text, 15, use_pretokenizer=False),
        )

    def test_chunk_counts_input(self) -> None:
        text = read_sample("sample_hi.txt")
        counts: Counter = chunk_counts_from_text(text)
        self.assertEqual(train(chunk_counts=counts, vocab_size=356).merges, train(text, 356).merges)

    def test_counts_and_seconds(self) -> None:
        result = train(MIXED_TEXT, 300)
        self.assertEqual(len(result.counts), len(result.merges))
        self.assertTrue(all(c >= 2 for c in result.counts))
        self.assertGreaterEqual(result.seconds, 0)

    def test_rejects_small_vocab(self) -> None:
        with self.assertRaises(ValueError):
            train("abc", 100)
        with self.assertRaises(ValueError):
            train(None, 300)


if __name__ == "__main__":
    unittest.main()
