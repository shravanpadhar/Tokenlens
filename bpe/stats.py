"""Measurements used by the notebooks, the API and the Findings page.

* ``bytes_per_token``: compression. Higher means each token carries more text.
* ``tokens_per_word``: the "token tax". Languages the tokenizer saw less of
  (or scripts with more bytes per character, like Devanagari at 3 bytes)
  need more tokens per word, so they cost more and fit less in a context.
* ``letter_spans_tokens``: does the target letter appear in two or more
  different tokens? If so, a model that only sees token IDs has to combine
  knowledge about several opaque tokens to count it, a known failure mode.
"""
from __future__ import annotations

from typing import Callable, Sequence

__all__ = [
    "bytes_per_token",
    "tokens_per_word",
    "letter_spans_tokens",
    "letter_token_indices",
    "wilson_interval",
]


def bytes_per_token(encode: Callable[[str], Sequence[int]], text: str) -> float:
    """UTF-8 bytes of ``text`` divided by the number of tokens ``encode`` produces."""
    n_tokens = len(encode(text))
    if n_tokens == 0:
        return 0.0
    return len(text.encode("utf-8")) / n_tokens


def tokens_per_word(encode: Callable[[str], Sequence[int]], text: str) -> float:
    """Tokens divided by whitespace-separated words."""
    words = text.split()
    if not words:
        return 0.0
    return len(encode(text)) / len(words)


def letter_token_indices(letter: str, token_strings: Sequence[str]) -> list[int]:
    """Indices of the tokens that contain ``letter`` (case-insensitive)."""
    target = letter.lower()
    return [i for i, tok in enumerate(token_strings) if target in tok.lower()]


def letter_spans_tokens(word: str, letter: str, token_strings: Sequence[str]) -> bool:
    """True if ``letter`` occurs in at least two different tokens of ``word``'s split.

    ``word`` is accepted for a readable call site and sanity checking: the
    tokens must spell the word (ignoring a leading space and case).
    """
    joined = "".join(token_strings).strip().lower()
    if joined != word.strip().lower():
        raise ValueError(f"tokens {list(token_strings)!r} do not spell {word!r}")
    return len(letter_token_indices(letter, token_strings)) >= 2


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (no scipy needed)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
