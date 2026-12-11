"""Byte-level BPE tokenizer: encode, decode, truncate, save and load.

Why byte-level?
    The base vocabulary is the 256 possible byte values, so *any* UTF-8 text
    (Hindi, emoji, code, binary-ish junk) can be encoded and nothing is ever
    "unknown". Merges then build longer byte strings on top.

Why rank-based encoding?
    Merge *i* was learned before merge *i+1*, so it has priority. To encode a
    chunk we repeatedly merge the adjacent pair with the lowest rank until no
    learned pair is left. That mirrors the order training applied merges in.

Why can one file serve every vocab size?
    Training is greedy and sequential, so the first *k* merges of an
    8,192-token run are exactly the merges of a (256 + k)-token run.
    ``truncate(V)`` keeps ``merges[:V - 256]``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from .pretokenize import pretokenize

__all__ = ["Tokenizer", "merge", "FORMAT", "DEFAULT_SPECIALS"]

FORMAT = "tokenlens-bpe-v1"
PRETOKENIZER = "tokenlens-v1"
DEFAULT_SPECIALS = ("<|endoftext|>",)
_CACHE_LIMIT = 50_000

Pair = tuple[int, int]


def merge(ids: Sequence[int], pair: Pair, new_id: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair`` in ``ids`` (left to right)."""
    out: list[int] = []
    a, b = pair
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def _is_valid_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


class Tokenizer:
    """A trained byte-level BPE tokenizer.

    Token IDs 0..255 are raw bytes, ``256 + i`` is merge ``i``, and special
    tokens follow the last merge (``<|endoftext|>`` gets ID ``vocab_size``).
    """

    def __init__(
        self,
        merges: Iterable[Sequence[int]],
        special_tokens: Iterable[str] = DEFAULT_SPECIALS,
        metadata: dict | None = None,
    ) -> None:
        self.merges: list[Pair] = [(int(a), int(b)) for a, b in merges]
        self.ranks: dict[Pair, int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            new_id = 256 + i
            if a not in self.vocab or b not in self.vocab:
                raise ValueError(f"merge {i} refers to an unknown token: {(a, b)}")
            self.ranks[(a, b)] = i
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
        self.vocab_size = 256 + len(self.merges)
        self.special_tokens: dict[str, int] = {
            name: self.vocab_size + k for k, name in enumerate(special_tokens)
        }
        self.inverse_special: dict[int, str] = {v: k for k, v in self.special_tokens.items()}
        self.metadata: dict = dict(metadata or {})
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ encode
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        ranks = self.ranks
        while len(ids) >= 2:
            best_rank = None
            best_pair: Pair | None = None
            for pair in zip(ids, ids[1:]):
                r = ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_pair = r, pair
            if best_pair is None:
                break
            ids = merge(ids, best_pair, 256 + best_rank)  # type: ignore[operator]
        if len(self._cache) >= _CACHE_LIMIT:
            self._cache.clear()
        self._cache[chunk] = ids
        return ids

    def _split_special(self, text: str) -> list[tuple[str, bool]]:
        """Split ``text`` into (piece, is_special) parts."""
        parts: list[tuple[str, bool]] = [(text, False)]
        for name in self.special_tokens:
            nxt: list[tuple[str, bool]] = []
            for piece, special in parts:
                if special or name not in piece:
                    nxt.append((piece, special))
                    continue
                pieces = piece.split(name)
                for k, p in enumerate(pieces):
                    if p:
                        nxt.append((p, False))
                    if k < len(pieces) - 1:
                        nxt.append((name, True))
            parts = nxt
        return parts

    def encode(self, text: str, allow_special: bool = False) -> list[int]:
        """Encode ``text`` to token IDs. Special-token strings are plain text unless allowed."""
        out: list[int] = []
        parts = self._split_special(text) if allow_special else [(text, False)]
        for piece, special in parts:
            if special:
                out.append(self.special_tokens[piece])
                continue
            for chunk in pretokenize(piece):
                out.extend(self._encode_chunk(chunk))
        return out

    def token_bytes(self, token_id: int) -> bytes:
        """Return the raw bytes of one token ID (special tokens give their UTF-8 name)."""
        if token_id in self.vocab:
            return self.vocab[token_id]
        if token_id in self.inverse_special:
            return self.inverse_special[token_id].encode("utf-8")
        raise ValueError(f"unknown token id: {token_id}")

    def encode_with_details(self, text: str, allow_special: bool = False) -> list[dict]:
        """Encode and describe each token: id, bytes, display text and a UTF-8 'partial' flag."""
        details = []
        for tid in self.encode(text, allow_special=allow_special):
            raw = self.token_bytes(tid)
            partial = not _is_valid_utf8(raw)
            display = (
                "⟨" + " ".join(f"{b:02X}" for b in raw) + "⟩"
                if partial
                else raw.decode("utf-8")
            )
            details.append(
                {
                    "id": tid,
                    "bytes": raw,
                    "bytes_hex": raw.hex(" ").upper(),
                    "display": display,
                    "partial": partial,
                    "special": tid in self.inverse_special,
                    "rank": tid - 256 if 256 <= tid < self.vocab_size else None,
                }
            )
        return details

    # ------------------------------------------------------------------ decode
    def decode_bytes(self, ids: Iterable[int]) -> bytes:
        """Join the bytes of ``ids``. Raises ``ValueError`` on an unknown ID."""
        return b"".join(self.token_bytes(int(i)) for i in ids)

    def decode(self, ids: Iterable[int]) -> str:
        """Decode IDs to text. Invalid UTF-8 (a split character) becomes U+FFFD."""
        return self.decode_bytes(ids).decode("utf-8", errors="replace")

    # ------------------------------------------------------------- utilities
    def truncate(self, vocab_size: int) -> "Tokenizer":
        """Return a tokenizer that uses only the first ``vocab_size - 256`` merges."""
        if not 256 <= vocab_size <= self.vocab_size:
            raise ValueError(f"vocab_size must be in [256, {self.vocab_size}], got {vocab_size}")
        return Tokenizer(
            self.merges[: vocab_size - 256],
            special_tokens=list(self.special_tokens),
            metadata=self.metadata,
        )

    def to_dict(self) -> dict:
        data = {
            "format": FORMAT,
            "base_vocab": 256,
            "num_merges": len(self.merges),
            "merges": [list(p) for p in self.merges],
            "special_tokens": {name: "vocab_size" if k == 0 else f"vocab_size+{k}"
                               for k, name in enumerate(self.special_tokens)},
            "pretokenizer": PRETOKENIZER,
        }
        for key, value in self.metadata.items():
            data.setdefault(key, value)
        return data

    def save(self, path: str | Path) -> None:
        """Write the tokenizer as JSON (see the schema in the project spec)."""
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict) -> "Tokenizer":
        if data.get("format") != FORMAT:
            raise ValueError(f"unsupported tokenizer format: {data.get('format')!r}")
        specials = list(data.get("special_tokens", {}) or DEFAULT_SPECIALS)
        reserved = {"format", "base_vocab", "num_merges", "merges", "special_tokens", "pretokenizer"}
        metadata = {k: v for k, v in data.items() if k not in reserved}
        return cls(data["merges"], special_tokens=specials, metadata=metadata)

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        """Load a tokenizer written by :meth:`save`."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def __repr__(self) -> str:
        return f"Tokenizer(vocab_size={self.vocab_size}, specials={list(self.special_tokens)})"
