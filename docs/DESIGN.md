# Design notes

## Pipeline

```
text -> pretokenize (chunks) -> UTF-8 bytes per chunk -> apply merges by rank -> token IDs
IDs  -> look up each token's bytes -> join -> decode UTF-8 (errors="replace")
```

## Pre-tokenizer (`bpe/pretokenize.py`)

A hand-written scanner instead of the third-party `regex` module. Character classes come
from `unicodedata.category`: `L*` and `M*` are letters (so Devanagari vowel signs, which are
combining marks, stay attached), `N*` digits, whitespace, everything else punctuation.
Contractions (`'s 't 're 've 'm 'll 'd`, case-insensitive) are split off, digit runs are cut
into groups of at most three (GPT-4 style), and a single space joins the word after it.
`"".join(pretokenize(t)) == t` holds for every input and is tested on random Unicode.

Why chunk at all: without it BPE learns merges across word boundaries (`"e t"` from
`"the time"`), which wastes vocabulary on word order rather than word structure.

## Training

Both trainers work on a **frequency-weighted chunk table**: `Counter[tuple[bytes...]]`.
A 10 MB corpus has millions of chunks but only a few hundred thousand unique ones, and
each unique chunk is processed once per step with its count as a weight. This is the
single biggest constant-factor win and both trainers use it.

Tie-break for both: the pair with the highest count, then the smallest `(a, b)` tuple.
That makes results deterministic across machines and lets the tests demand exact equality.

### Naive (`trainer_naive.py`)

Each step recounts every adjacent pair in every unique chunk, picks the best and rebuilds
the table.

- Time: **O(M · N)** where M is the number of merges and N the total length of the unique
  chunks. Every merge pays for the whole table, even though most chunks don't contain the pair.

### Optimized (`trainer.py`)

State:

- `pair_counts[pair]`: current weighted count.
- `pair_where[pair]`: set of chunk indices that contain the pair.
- a heap of `(-count, pair)` with **lazy deletion**.

Per merge of `best`:

1. Pop heap entries until one's count equals `pair_counts[pair]` (stale entries are skipped).
2. For each chunk in `pair_where[best]` only: subtract all of its pairs (weighted), apply the
   merge, add its new pairs, and fix the `pair_where` sets for pairs that appeared/disappeared.
3. Push a fresh heap entry for every pair whose count changed.

- Time: roughly **O(M · A · L · log P)** where A is the number of chunks containing the merged
  pair (usually tiny compared with the whole table), L the chunk length, P the number of
  distinct pairs. Early merges touch many chunks; later merges touch very few, which is where
  the speed-up comes from.
- Memory: O(P + total chunk length) plus heap garbage. Stale entries are bounded by the number
  of count changes, which is fine at this scale.

Correctness argument: after every update, each pair with a positive count has a heap entry
holding exactly its current count, so the first non-stale entry popped is the true minimum
of `(-count, pair)`, the same choice the naive trainer makes. Recomputing a touched chunk's
pairs from scratch (rather than patching neighbours) keeps overlapping cases like `"aaa"`
identical to the naive recount. Tests assert merge-for-merge equality on the English sample,
mixed EN/HI/code text and 20 random strings.

## Encoding

For each chunk: start from bytes, repeatedly find the adjacent pair with the **lowest merge
rank** and merge all its occurrences, until no learned pair remains. A dict cache (cleared at
50k entries) maps chunk -> IDs, since natural text repeats chunks constantly.

Prefix consistency: merges are learned greedily in order, so `merges[:k]` is exactly the
merge list of a `256 + k` vocabulary. One artifact serves 512 ... 8,192 via `truncate`.

Special tokens (`<|endoftext|>` = ID `vocab_size`) are only recognised with
`allow_special=True`; otherwise the string is encoded as ordinary text, so user input can't
inject control tokens.

## Serving

Each Vercel function is a stdlib `BaseHTTPRequestHandler` whose logic lives in a pure
`handle(method, body, ctx)` function, so tests and the local dev server call the same code.
The tokenizer JSON is loaded once per warm instance and truncated tokenizers are cached per
size. Rate limits, the daily AI budget and the LRU answer cache are per instance (in memory),
which is enough for a portfolio demo; a shared store is listed under "later".

## Trade-offs and limitations

- Pure Python encoding runs at hundreds of KB/s, far slower than Rust (tiktoken). Fine for
  a demo with a 5,000-character cap.
- The training corpus (~10 MB) is tiny next to production tokenizers, so compression is lower.
- Rank-based encoding can, in rare cases, apply merges in a different order than training saw
  them (when a later merge creates an earlier merge's pair). GPT-2's encoder behaves the same way.
