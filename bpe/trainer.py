"""Optimized BPE trainer: incremental pair counts plus a lazy max-heap.

Why is the naive trainer slow?
    Every step recounts every pair in every unique chunk: O(N) work per merge,
    O(M * N) overall, even though a merge only touches the few chunks that
    contain the chosen pair.

What this trainer does instead:
    * ``pair_counts[pair]`` holds the current weighted count of each pair.
    * ``pair_where[pair]`` holds the indices of chunks that contain the pair.
    * A heap of ``(-count, pair)`` gives the best pair in O(log P). Entries
      are never updated in place; when a count changes we push a fresh entry
      and, on pop, skip any entry whose count no longer matches
      ``pair_counts`` ("lazy deletion").
    * For a merge we visit only ``pair_where[best]``: subtract that chunk's
      old pairs, apply the merge, add its new pairs, and push every pair
      whose count changed.

Determinism: the heap orders by ``(-count, pair)``, which is exactly the
naive trainer's ``min(pairs, key=lambda p: (-count[p], p))``. So both
trainers produce identical merges, which the tests verify.
"""
from __future__ import annotations

import heapq
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Mapping

from .tokenizer import merge
from .trainer_naive import chunk_counts_from_text

__all__ = ["train", "TrainResult"]

Pair = tuple[int, int]


@dataclass
class TrainResult:
    """Merges in learning order plus wall-clock training time."""

    merges: list[Pair]
    seconds: float
    counts: list[int] = field(default_factory=list)  # count of each chosen pair


def train(
    text: str | None = None,
    vocab_size: int = 1024,
    *,
    chunk_counts: Mapping[tuple[int, ...], int] | None = None,
    use_pretokenizer: bool = True,
    verbose: bool = False,
    progress_every: int = 500,
    log: Callable[[str], None] = print,
) -> TrainResult:
    """Learn ``vocab_size - 256`` merges from ``text`` or from prebuilt ``chunk_counts``.

    ``chunk_counts`` lets a caller stream a large corpus, pretokenize it piece
    by piece and pass the combined Counter of byte tuples.
    """
    if vocab_size < 256:
        raise ValueError("vocab_size must be >= 256")
    if chunk_counts is None:
        if text is None:
            raise ValueError("pass text or chunk_counts")
        chunk_counts = chunk_counts_from_text(text, use_pretokenizer)

    start = time.perf_counter()
    num_merges = vocab_size - 256

    chunks: list[list[int]] = []
    freqs: list[int] = []
    for seq, freq in chunk_counts.items():
        if len(seq) >= 2:
            chunks.append(list(seq))
            freqs.append(int(freq))

    pair_counts: Counter[Pair] = Counter()
    pair_where: dict[Pair, set[int]] = {}
    for idx, seq in enumerate(chunks):
        f = freqs[idx]
        for pair in zip(seq, seq[1:]):
            pair_counts[pair] += f
            where = pair_where.get(pair)
            if where is None:
                pair_where[pair] = {idx}
            else:
                where.add(idx)

    heap: list[tuple[int, Pair]] = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[Pair] = []
    chosen_counts: list[int] = []
    for step in range(num_merges):
        best: Pair | None = None
        best_count = 0
        while heap:
            neg, pair = heapq.heappop(heap)
            current = pair_counts.get(pair, 0)
            if current and current == -neg:
                best, best_count = pair, current
                break
        if best is None or best_count < 2:
            break

        new_id = 256 + step
        changed: set[Pair] = set()
        for idx in pair_where.pop(best, ()):
            seq = chunks[idx]
            f = freqs[idx]
            old_pairs = list(zip(seq, seq[1:]))
            for pair in old_pairs:
                c = pair_counts[pair] - f
                if c:
                    pair_counts[pair] = c
                else:
                    del pair_counts[pair]
                changed.add(pair)
            new_seq = merge(seq, best, new_id)
            chunks[idx] = new_seq
            new_pairs = list(zip(new_seq, new_seq[1:]))
            for pair in new_pairs:
                pair_counts[pair] += f
                changed.add(pair)
            old_set, new_set = set(old_pairs), set(new_pairs)
            for pair in old_set - new_set:
                where = pair_where.get(pair)
                if where is not None:
                    where.discard(idx)
                    if not where:
                        del pair_where[pair]
            for pair in new_set - old_set:
                pair_where.setdefault(pair, set()).add(idx)

        pair_counts.pop(best, None)
        for pair in changed:
            c = pair_counts.get(pair, 0)
            if c > 0:
                heapq.heappush(heap, (-c, pair))

        merges.append(best)
        chosen_counts.append(best_count)
        if verbose and progress_every and (step + 1) % progress_every == 0:
            log(
                f"merge {step + 1}/{num_merges}: {best} -> {new_id} "
                f"(count {best_count}, {time.perf_counter() - start:.1f}s)"
            )

    return TrainResult(merges=merges, seconds=time.perf_counter() - start, counts=chosen_counts)
