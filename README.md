# TokenLens: a byte-level BPE tokenizer built from scratch in pure Python

[![tests](https://github.com/shravanpadhar/bpe-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/shravanpadhar/bpe-from-scratch/actions/workflows/tests.yml)
[![live demo](https://img.shields.io/badge/live%20demo-tokenlens.vercel.app-4338CA)](https://tokenlens.vercel.app)
![dependencies](https://img.shields.io/badge/dependencies-0-15803D)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue)

> I built the tokenizer that GPT-style models use, measured it against tiktoken, and showed why
> LLMs miscount the r's in "strawberry".

**Live demo:** https://tokenlens.vercel.app &nbsp;·&nbsp; **Notebooks:** [01 train + benchmark](notebooks/01_train_and_benchmark.ipynb) · [02 letter-counting experiment](notebooks/02_letter_counting_experiment.ipynb)

<!-- Owner: add a 20-30 s GIF (strawberry at 512 vs 8192 -> Lab -> Findings) as docs/figures/demo.gif and uncomment:
![TokenLens demo](docs/figures/demo.gif) -->

## Results at a glance

<!-- results:start -->
| Metric | Result |
|---|---|
| Optimized vs naive trainer (500 merges, 1,024 KB) | **x21.1**, identical merges |
| Compression at 8,192 tokens (bytes/token, EN / HI / code) | 3.76 / 6.49 / 3.36 |
| Hindi token tax (tokens per word vs English) | 1.5x (o200k: 1.5x) |
| Round trip on held-out EN / HI / code / edge cases | 100% exact |
| Encode throughput (pure Python, warm cache) | 2,679 KB/s |
| Letter counting, small model: plain word -> spelled out _(simulated, pending)_ | 47% -> 88% |
| Letter counting, reasoning model: plain word -> spelled out _(simulated, pending)_ | 70% -> 100% |

> **Results pending:** the letter-counting rows come from a simulated model (dry run) until notebook 02 runs against a real LLM.
<!-- results:end -->

Full write-up with tables and figures: [docs/RESULTS.md](docs/RESULTS.md).

## What's inside

- **`bpe/`**: about 600 lines of Python **standard library only**.
  - A hand-written GPT-style pre-tokenizer (letters, digit groups of 3, contractions, leading
    spaces) that uses `unicodedata`, so Hindi vowel signs stay attached to their letters.
  - A **naive reference trainer** (clear, slow) and an **optimized trainer** (incremental pair
    counts + lazy-deletion heap) that produce **identical merges**, checked by tests.
  - Byte-level encoder/decoder: any UTF-8 text round-trips exactly, nothing is ever "unknown".
  - One training run serves every vocab size, because BPE merges are prefix-consistent.
  - CLI: `python -m bpe train | encode | decode | stats`.
- **Web app** (static HTML/CSS/JS + stdlib Python functions on Vercel):
  - **Playground**: live tokenization with a vocab-size switcher.
  - **Strawberry Lab**: see how a word is split, then ask a real LLM to count a letter,
    with the word sent as-is or spelled out.
  - **How it works**: a Merge Stepper that trains on your text and plays back each merge.
  - **Findings**: charts drawn from the notebook outputs.
- **Kaggle notebooks**: training + benchmarks vs GPT-2/cl100k/o200k, and a resumable
  240-call letter-counting experiment.

## How it works

1. **Bytes.** Text becomes UTF-8 bytes; the base vocabulary is the 256 byte values.
2. **Chunks.** A pre-tokenizer splits text into words, digit groups, whitespace and
   punctuation so merges never cross word boundaries.
3. **Merges.** Count adjacent pairs (weighted by chunk frequency), merge the most frequent one
   into a new token, repeat. Ties go to the smallest pair, so training is deterministic.
4. **Encoding** applies learned merges by rank; **decoding** joins token bytes.

The optimized trainer only revisits chunks that contain the merged pair and keeps a heap of
pair counts, instead of recounting everything each step. Details and complexity:
[docs/DESIGN.md](docs/DESIGN.md).

## Why LLMs miscount letters (the honest version)

A model receives token IDs, not letters. If "strawberry" arrives as `str` + `aw` + `berry`,
the model has to *remember* how each token is spelled and add up the r's. Modern reasoning
models often get it right anyway, because they spell the word out for themselves. So the
finding here is not "LLMs can't count". It is: **counting accuracy depends on whether the model
gets to see letters (spelled-out input or its own reasoning) or only multi-letter tokens.**
The experiment measures exactly that, with 95% Wilson confidence intervals.

## Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["Offline (Kaggle)"]
        C[Corpus ~10 MB<br/>EN + HI + code] --> T[bpe.trainer]
        T --> A[artifacts/tokenizer.json]
        T --> F[public/data/findings.json]
        E[Notebook 02] --> R[letter_count_results.json<br/>+ demo_cache.json]
    end
    A & F & R --> GH[(GitHub)] -->|auto deploy| V
    subgraph V["Vercel Hobby"]
        S[Static site /public]
        API[/api/*.py stdlib functions/] --> LIB[bpe/ + artifacts/]
    end
    U[Browser] --> S
    U -->|/api/encode, decode, train_toy, count_letters| API
    API -->|primary| G1[Groq]
    API -->|on 429 / 5xx / timeout| G2[Gemini]
    API -->|all fail| CACHE[recorded answers]
```

AI calls happen only on the server, behind input validation (only an `A-Z` word and one letter
reach the model), a per-IP rate limit, a daily budget and a cache.

## Quick start

```bash
git clone https://github.com/shravanpadhar/bpe-from-scratch.git
cd bpe-from-scratch
python -m unittest discover -s tests -v          # ~5 s, no installs
python -m bpe train --input data/sample_en.txt --vocab-size 512 --out tok.json
python -m bpe encode --tok tok.json -v "strawberry"
python scripts/dev_server.py                     # http://localhost:8000
```

```python
from bpe import train, Tokenizer
tok = Tokenizer(train(open("data/sample_en.txt", encoding="utf-8").read(), vocab_size=512).merges)
ids = tok.encode("strawberry")
assert tok.decode(ids) == "strawberry"
```

For the Strawberry Lab locally, copy `.env.example` to `.env` and add a Groq key (and
optionally Gemini). Without keys the app still works and says the live model is unavailable.

## Reproduce the results

1. Import `notebooks/01_train_and_benchmark.ipynb` into Kaggle, turn Internet on, add an
   English and a Hindi text dataset, Run All, and download `outputs.zip`.
2. Import `notebooks/02_letter_counting_experiment.ipynb`, add `GROQ_API_KEY` and
   `GROQ_MODEL_SMALL` as Kaggle Secrets, Run All (it resumes if the daily quota runs out).
3. Copy the outputs into `artifacts/`, `public/data/` and `docs/figures/`, then run
   `python scripts/render_docs.py` to refresh this README, `docs/RESULTS.md` and the resume bullets.

Both notebooks also run locally as quick smoke tests:
`python scripts/make_notebooks.py --run 01` (tiny corpus) and `--run 02` (fake model).

## Tests and CI

85 `unittest` tests run on Python 3.10 and 3.12 in GitHub Actions: pre-tokenizer properties,
naive-vs-optimized equivalence, 500 random round trips, save/load, API handlers (including the
Vercel handler class itself), the AI fallback chain with `urllib` mocked, and the rate limiter.
CI also fails if `bpe/` or `api/` import anything outside the standard library, or if anything
that looks like an API key is committed.

## Project structure

```
bpe/          tokenizer library (stdlib only): pretokenize, trainers, tokenizer, stats, CLI
api/          Vercel Python functions (stdlib only) + shared helpers and the AI client
artifacts/    tokenizer.json (from notebook 01)
public/       static site: 4 pages, CSS, JS, data/*.json
notebooks/    generated by scripts/make_notebooks.py
scripts/      dev server, notebook builder, docs renderer, smoke test
tests/        unittest suite
docs/         RESULTS.md, DESIGN.md, resume bullets, figures
```

## Limitations

- Pure Python encoding is much slower than tiktoken (Rust); inputs are capped at 5,000 characters.
- A ~10 MB corpus gives lower compression than production tokenizers trained on terabytes.
- Sixty words is a small sample, and hosted models change over time; re-run notebook 02 to refresh.
- Rate limits and caches are per serverless instance, not global.

Related work: WordPiece (BERT), Unigram LM and SentencePiece take different approaches to
subword vocabularies; this project implements byte-level BPE only.

## License

MIT © Shravan Padhar
