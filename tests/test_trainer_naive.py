from __future__ import annotations

import unittest

from tests._util import MIXED_TEXT
from bpe.tokenizer import merge
from bpe.trainer_naive import chunk_counts_from_text, count_pairs, train_naive

A, B, C, D = (ord(c) for c in "abcd")


class NaiveTrainerTest(unittest.TestCase):
    def test_merge_helper(self) -> None:
        self.assertEqual(merge([1, 2, 3, 1, 2], (1, 2), 99), [99, 3, 99])
        self.assertEqual(merge([5, 5, 5], (5, 5), 9), [9, 5])
        self.assertEqual(merge([], (1, 2), 9), [])

    def test_textbook_example(self) -> None:
        # Wikipedia's "aaabdaaabac": Z=aa, then Y=ab, then X=ZY.
        merges = train_naive("aaabdaaabac", 3, use_pretokenizer=False)
        self.assertEqual(merges, [(A, A), (A, B), (256, 257)])

    def test_stops_when_no_repeated_pair(self) -> None:
        self.assertEqual(train_naive("abcd", 10, use_pretokenizer=False), [])
        self.assertEqual(train_naive("", 10), [])

    def test_deterministic(self) -> None:
        self.assertEqual(train_naive(MIXED_TEXT, 50), train_naive(MIXED_TEXT, 50))

    def test_tie_break_smallest_pair(self) -> None:
        # "ab" and "cd" both occur twice; (a, b) < (c, d).
        merges = train_naive("ab,cd,ab,cd", 1)
        self.assertEqual(merges, [(A, B)])

    def test_frequency_weighting(self) -> None:
        counts = chunk_counts_from_text("hi hi hi")
        pairs = count_pairs(counts)
        self.assertEqual(pairs[(ord("h"), ord("i"))], 3)

    def test_on_step_callback(self) -> None:
        steps = []
        train_naive("low lower lowest newer wider " * 3, 5, on_step=steps.append)
        self.assertEqual(len(steps), 5)
        self.assertEqual(steps[0]["new_id"], 256)
        self.assertGreaterEqual(steps[0]["count"], 2)

    def test_merges_do_not_cross_chunks(self) -> None:
        # Space is glued to the next word, so (e, space) never appears.
        merges = train_naive("the time the time the time", 20)
        self.assertNotIn((ord("e"), ord(" ")), merges)


if __name__ == "__main__":
    unittest.main()
