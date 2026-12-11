from __future__ import annotations

import random
import unittest

from tests._util import random_text, read_sample
from bpe.pretokenize import char_class, pretokenize


class PretokenizeTest(unittest.TestCase):
    def assertRoundTrip(self, text: str) -> None:
        self.assertEqual("".join(pretokenize(text)), text)

    def test_roundtrip_cases(self) -> None:
        for text in [
            "Hello, world!",
            "नमस्ते दुनिया",
            "🙂 emojis are bytes too",
            "def hello(): return 42",
            "\n\n  x",
            "",
            "   ",
            "trailing   ",
            "a\tb\r\nc",
        ]:
            with self.subTest(text=text):
                self.assertRoundTrip(text)

    def test_roundtrip_samples(self) -> None:
        self.assertRoundTrip(read_sample("sample_en.txt"))
        self.assertRoundTrip(read_sample("sample_hi.txt"))

    def test_roundtrip_random(self) -> None:
        rng = random.Random(7)
        for _ in range(200):
            self.assertRoundTrip(random_text(rng, rng.randint(0, 80)))

    def test_contraction(self) -> None:
        self.assertEqual(pretokenize("don't"), ["don", "'t"])
        self.assertEqual(pretokenize("WE'LL"), ["WE", "'LL"])
        self.assertEqual(pretokenize("it's"), ["it", "'s"])

    def test_digits_grouped_by_three(self) -> None:
        self.assertEqual(pretokenize("12345"), ["123", "45"])
        self.assertEqual(pretokenize("1234567"), ["123", "456", "7"])

    def test_leading_space_attaches(self) -> None:
        self.assertEqual(pretokenize(" hello world"), [" hello", " world"])

    def test_whitespace_run_gives_last_space(self) -> None:
        self.assertEqual(pretokenize("a   b"), ["a", "  ", " b"])
        self.assertEqual(pretokenize("\n\n  x"), ["\n\n ", " x"])
        self.assertEqual(pretokenize("x\ny"), ["x", "\n", "y"])

    def test_punctuation_runs(self) -> None:
        self.assertEqual(pretokenize("Really?!"), ["Really", "?!"])
        self.assertEqual(pretokenize("f(x)"), ["f", "(", "x", ")"])

    def test_devanagari_matras_stay_attached(self) -> None:
        self.assertEqual(pretokenize("हिन्दी"), ["हिन्दी"])
        self.assertEqual(pretokenize("नमस्ते दुनिया"), ["नमस्ते", " दुनिया"])

    def test_char_class(self) -> None:
        self.assertEqual(char_class("a"), "L")
        self.assertEqual(char_class("ि"), "L")  # combining mark counts as letter
        self.assertEqual(char_class("7"), "N")
        self.assertEqual(char_class(" "), "S")
        self.assertEqual(char_class("🙂"), "P")


if __name__ == "__main__":
    unittest.main()
