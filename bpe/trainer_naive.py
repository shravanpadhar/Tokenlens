"""Reference BPE trainer: clear, obviously correct, and slow.

Why keep a slow trainer?
    It is the specification. The optimized trainer in ``trainer.py`` must
    produce *exactly* the same merges, and the tests check that. It is also
    what ``/api/train_toy`` runs, because at toy sizes clarity beats speed and
    it can report every intermediate step.

Algorithm (per step):
    1. Count every adjacent pair of IDs in every unique chunk, weighted by
       how often that chunk occurs in the corpus.
    2. Pick the pair with the highest count. Ties are broken by the smallest
       pair tuple, so results are deterministic across runs and platforms.
    3. Replace that pair with a new ID (256, 257, ...) everywhere.
    4. Stop early if the best pair occurs fewer than 2 times.

Each unique chunk is processed once per step, however often it occurs:
``Counter`` of chunk -> frequency makes a 10 MB corpus look like ~100k
short sequences.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable

from .pretokenize import pretokenize
from .tokenizer import merge

__all__ = ["train_naive", "chunk_counts_from_text", "count_pairs", "StepInfo"]

Pair = tuple[int, int]
StepInfo = dict  # {"step", "pair", "count", "new_id", "pair_counts", "chunks"}


def chunk_counts_from_text(
    text: str, use_pretokenizer: bool = True
) -> Counter[tuple[int, ...]]:
    """Return a Counter mapping each chunk (as a tuple of UTF-8 bytes) to its frequency."""
    pieces: Iterable[str] = pretokenize(text) if use_pretokenizer else [text]
    counts: Counter[tuple[int, ...]] = Counter()
    for piece in pieces:
        if piece:
            counts[tuple(piece.encode("utf-8"))] += 1
    return counts


def count_pairs(chunks: dict[tuple[int, ...], int]) -> Counter[Pair]:
    """Count adjacent pairs across all chunks, weighted by chunk frequency."""
    pairs: Counter[Pair] = Counter()
    for seq, freq in chunks.items():
        for pair in zip(seq, seq[1:]):
            pairs[pair] += freq
    return pairs


def train_naive(
    text: str,
    num_merges: int,
    *,
    use_pretokenizer: bool = True,
    on_step: Callable[[StepInfo], None] | None = None,
) -> list[Pair]:
    """Learn up to ``num_merges`` merges from ``text``. Returns the merge list in order."""
    if num_merges < 0:
        raise ValueError("num_merges must be >= 0")
    chunks: dict[tuple[int, ...], int] = dict(chunk_counts_from_text(text, use_pretokenizer))
    merges: list[Pair] = []
    for step in range(num_merges):
        pairs = count_pairs(chunks)
        if not pairs:
            break
        best = min(pairs, key=lambda p: (-pairs[p], p))
        if pairs[best] < 2:
            break
        new_id = 256 + step
        merged: dict[tuple[int, ...], int] = {}
        for seq, freq in chunks.items():
            new_seq = tuple(merge(list(seq), best, new_id))
            merged[new_seq] = merged.get(new_seq, 0) + freq
        chunks = merged
        merges.append(best)
        if on_step is not None:
            on_step(
                {
                    "step": step,
                    "pair": best,
                    "count": pairs[best],
                    "new_id": new_id,
                    "pair_counts": pairs,
                    "chunks": chunks,
                }
            )
    return merges
