from __future__ import annotations

import os
import tempfile
import unittest

from tests._util import MIXED_TEXT, read_sample
from bpe import Tokenizer, load, train


class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        corpus = read_sample("sample_en.txt") + read_sample("sample_hi.txt") + MIXED_TEXT
        cls.tok = Tokenizer(train(corpus, 600).merges, metadata={"note": "test"})

    def test_roundtrip_basic(self) -> None:
        for text in ["strawberry", "नमस्ते दुनिया", "🙂🍓", "def f():\n\treturn 1\n", ""]:
            with self.subTest(text=text):
                self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_compresses(self) -> None:
        text = read_sample("sample_en.txt")
        self.assertLess(len(self.tok.encode(text)), len(text.encode("utf-8")) / 2)

    def test_save_load_identical(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "tok.json")
            self.tok.save(path)
            loaded = load(path)
        self.assertEqual(loaded.merges, self.tok.merges)
        self.assertEqual(loaded.encode(MIXED_TEXT), self.tok.encode(MIXED_TEXT))
        self.assertEqual(loaded.metadata.get("note"), "test")

    def test_truncate_256_is_raw_bytes(self) -> None:
        raw = self.tok.truncate(256)
        text = "strawberry नमस्ते 🙂"
        ids = raw.encode(text)
        self.assertEqual(len(ids), len(text.encode("utf-8")))
        self.assertEqual(ids, list(text.encode("utf-8")))

    def test_truncate_prefix_consistent(self) -> None:
        small = self.tok.truncate(400)
        self.assertEqual(small.merges, self.tok.merges[:144])
        self.assertGreaterEqual(len(small.encode(MIXED_TEXT)), len(self.tok.encode(MIXED_TEXT)))
        with self.assertRaises(ValueError):
            self.tok.truncate(self.tok.vocab_size + 1)

    def test_special_token(self) -> None:
        eot = "<|endoftext|>"
        sid = self.tok.special_tokens[eot]
        self.assertEqual(sid, self.tok.vocab_size)
        with_special = self.tok.encode(f"hi{eot}there", allow_special=True)
        self.assertEqual(with_special.count(sid), 1)
        without = self.tok.encode(f"hi{eot}there")
        self.assertNotIn(sid, without)
        self.assertEqual(self.tok.decode(with_special), f"hi{eot}there")
        self.assertEqual(self.tok.decode(without), f"hi{eot}there")

    def test_partial_utf8_decodes_to_replacement(self) -> None:
        raw = self.tok.truncate(256)
        ids = raw.encode("न")  # 3 bytes
        self.assertEqual(raw.decode(ids[:1]), "�")
        details = raw.encode_with_details("न")
        self.assertTrue(all(d["partial"] for d in details))

    def test_unknown_id_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.tok.decode([10**6])

    def test_details(self) -> None:
        details = self.tok.encode_with_details("hello world")
        self.assertEqual("".join(d["display"] for d in details), "hello world")
        self.assertTrue(all(not d["partial"] for d in details))
        self.assertTrue(all("bytes_hex" in d for d in details))

    def test_bad_merges_rejected(self) -> None:
        with self.assertRaises(ValueError):
            Tokenizer([(1000, 1)])

    def test_cache_consistency(self) -> None:
        first = self.tok.encode(MIXED_TEXT)
        second = self.tok.encode(MIXED_TEXT)
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
