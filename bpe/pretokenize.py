"""GPT-style pre-tokenizer written as a hand-rolled scanner (stdlib only).

Why pre-tokenize at all?
    BPE on raw text happily learns merges that cross word boundaries
    (``"e t"``, ``". T"``), which wastes vocabulary on accidents of word order.
    GPT-2 and later split text into *chunks* first and only merge inside a
    chunk. This module does the same split without the third-party ``regex``
    module, which is what OpenAI uses to get ``\\p{L}`` classes.

Why ``unicodedata`` instead of ``str.isalpha``?
    Devanagari vowel signs (matras) such as ``ि`` are combining marks
    (category ``Mc``/``Mn``). ``"ि".isalpha()`` is ``False``, so an
    ``isalpha`` scanner would cut ``"हिन्दी"`` into pieces. Treating every
    ``L*`` *and* ``M*`` code point as a letter keeps syllables whole.

Rules (in priority order at every position):
    1. English contractions ``'s 't 're 've 'm 'll 'd`` (case-insensitive)
       become their own chunk: ``"don't" -> ["don", "'t"]``.
    2. Runs of letters, runs of punctuation, and runs of digits. Digit runs
       are split into groups of at most 3 (as GPT-4 does): ``"12345" ->
       ["123", "45"]``.
    3. A single space directly before a non-space chunk is glued to it
       (``" world"``). A longer whitespace run before a word gives its last
       space to the word and keeps the rest as its own chunk.

Invariant: ``"".join(pretokenize(t)) == t`` for every string ``t``.
"""
from __future__ import annotations

import unicodedata

__all__ = ["pretokenize", "char_class"]

_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
_MAX_DIGITS = 3

LETTER, DIGIT, SPACE, PUNCT = "L", "N", "S", "P"


def char_class(ch: str) -> str:
    """Return the scanner class of one character: L, N, S or P."""
    if ch.isspace():
        return SPACE
    cat = unicodedata.category(ch)
    if cat[0] in ("L", "M"):
        return LETTER
    if cat[0] == "N":
        return DIGIT
    return PUNCT


def _match_contraction(text: str, i: int) -> int:
    """Return the length of a contraction starting at ``i`` (0 if none)."""
    if text[i] != "'":
        return 0
    for c in _CONTRACTIONS:
        if text[i : i + len(c)].lower() == c:
            return len(c)
    return 0


def _scan_run(text: str, i: int, cls: str) -> int:
    """Return the end index of the run of class ``cls`` starting at ``i``."""
    n = len(text)
    j = i + 1
    if cls == DIGIT:
        limit = min(n, i + _MAX_DIGITS)
        while j < limit and char_class(text[j]) == DIGIT:
            j += 1
        return j
    while j < n and char_class(text[j]) == cls:
        j += 1
    return j


def pretokenize(text: str) -> list[str]:
    """Split ``text`` into GPT-style chunks. Joining the chunks gives ``text`` back."""
    chunks: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        cls = char_class(ch)

        if cls == SPACE:
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j - 1] == " ":
                # Whitespace before a word: the last space joins the word.
                if j - 1 > i:
                    chunks.append(text[i : j - 1])
                start = j - 1
                nxt_cls = char_class(text[j])
                end = _scan_run(text, j, nxt_cls)
                chunks.append(text[start:end])
                i = end
            else:
                chunks.append(text[i:j])
                i = j
            continue

        k = _match_contraction(text, i)
        if k:
            chunks.append(text[i : i + k])
            i += k
            continue

        end = _scan_run(text, i, cls)
        chunks.append(text[i:end])
        i = end
    return chunks
