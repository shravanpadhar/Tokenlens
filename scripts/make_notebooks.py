"""Write the two Kaggle notebooks from plain Python cell strings (stdlib json only).

    python scripts/make_notebooks.py              # write notebooks/*.ipynb
    python scripts/make_notebooks.py --run 01     # smoke-run notebook 01 locally (SMALL=1)
    python scripts/make_notebooks.py --run 02     # smoke-run notebook 02 locally (DRY_RUN=1)

The local smoke runs execute every code cell in one namespace, skipping shell
lines (``!pip ...``). They use tiny inputs and finish in seconds, so they are
safe on a laptop. The real runs happen on Kaggle.

Each notebook embeds the current ``bpe`` package (and ``api/_ai.py``) so it
still works if ``git clone`` is unavailable on Kaggle.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NB_DIR = ROOT / "notebooks"
REPO_URL = "https://github.com/shravanpadhar/Tokenlens.git"


def embedded_sources(include_ai: bool) -> dict[str, str]:
    files = {f"bpe/{p.name}": p.read_text(encoding="utf-8") for p in sorted((ROOT / "bpe").glob("*.py"))}
    files["data/words_letter_count.json"] = (ROOT / "data" / "words_letter_count.json").read_text(encoding="utf-8")
    files["data/sample_en.txt"] = (ROOT / "data" / "sample_en.txt").read_text(encoding="utf-8")
    files["data/sample_hi.txt"] = (ROOT / "data" / "sample_hi.txt").read_text(encoding="utf-8")
    if include_ai:
        files["api/_ai.py"] = (ROOT / "api" / "_ai.py").read_text(encoding="utf-8")
    return files


def setup_cell(include_ai: bool) -> str:
    files = json.dumps(embedded_sources(include_ai), ensure_ascii=False)
    return f'''# Setup: get the repo (git clone, or the embedded copy below as a fallback)
import os, sys, json, time, random, subprocess
from pathlib import Path

ON_KAGGLE = os.path.exists("/kaggle/working")
OUT = Path(os.environ.get("OUT_DIR", "/kaggle/working" if ON_KAGGLE else "outputs"))
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "figures").mkdir(exist_ok=True)
REPO = Path(os.environ.get("REPO_DIR", "Tokenlens"))

if not (REPO / "bpe" / "__init__.py").exists():
    try:
        subprocess.run(["git", "clone", "--depth", "1", "{REPO_URL}", str(REPO)],
                       check=True, capture_output=True, timeout=120)
        print("Cloned", "{REPO_URL}")
    except Exception as exc:  # no internet / no git
        print("git clone failed (", type(exc).__name__, ")")
if not (REPO / "bpe" / "__init__.py").exists():
    # The clone failed, or the GitHub repo is empty / not pushed yet: write the embedded copy.
    print("Using the copy of the code embedded in this notebook")
    EMBEDDED = json.loads({files!r})
    for rel, src in EMBEDDED.items():
        path = REPO / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(src, encoding="utf-8")

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "api"))
import bpe
print("bpe", bpe.__version__, "| output dir:", OUT.resolve())
'''


# ====================================================================== 01
NB01_INTRO = """# TokenLens 01: train a byte-level BPE tokenizer and benchmark it

**What:** train the pure-Python BPE tokenizer from
[Tokenlens](https://github.com/shravanpadhar/Tokenlens) on a ~10 MB mix of
English, Hindi and Python code, then measure it.

**Why:** to put real numbers behind the project: the optimized trainer's speed-up over the naive
one, compression at vocab sizes 512 to 8,192 compared with GPT-2 / cl100k / o200k, the "token tax"
on Hindi and code, and exact round-trips.

**How to reproduce:**
1. Settings: **Internet ON** (needs a phone-verified Kaggle account). CPU is enough: training is
   single-threaded pure Python, so a GPU adds nothing.
2. *Add Data*: one English text dataset (e.g. WikiText-103) and one Hindi text dataset
   (e.g. a Hindi Wikipedia dump). The corpus cell auto-detects which is which by script. Without
   them it falls back to TinyShakespeare for English and the small committed Hindi sample.
3. *Run All*. Download `outputs.zip` from the Output panel and copy:
   `tokenizer.json -> artifacts/`, `findings.json -> public/data/`, `figures/*.png -> docs/figures/`.

`tiktoken` and `matplotlib` are used **only here**, as a benchmark and for plots. The library and
the live app use the Python standard library only.
"""

NB01_TIKTOKEN = '''!pip install -q tiktoken
try:
    import tiktoken
    HAVE_TIKTOKEN = True
except ImportError:
    HAVE_TIKTOKEN = False
    print("tiktoken not available: production-tokenizer comparisons will be skipped")
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False
    print("matplotlib not available: plots will be skipped")
'''

NB01_CONFIG = '''# Configuration. SMALL=1 is the local smoke test (tiny corpus, 300 merges).
SMALL = os.environ.get("SMALL", "0") == "1"
# Optional: force which attached dataset is which (the folder name under /kaggle/input).
# Leave as "" to auto-detect by script (Devanagari -> Hindi, otherwise English).
EN_DIR = ""   # e.g. "wiki-text-103-raw-v1"
HI_DIR = ""   # e.g. "hindi-wikipedia-articles-172k"
TARGET = {"en": 7_000_000, "hi": 2_000_000, "code": 1_000_000}
VOCAB_SIZE = 8192
BENCH_BYTES, BENCH_MERGES = 1_048_576, 500
if SMALL:
    TARGET = {"en": 30_000, "hi": 8_000, "code": 15_000}
    VOCAB_SIZE = 256 + 300
    BENCH_BYTES, BENCH_MERGES = 20_000, 100
VOCAB_SIZES = [v for v in (512, 1024, 2048, 4096, 8192) if v <= VOCAB_SIZE] or [VOCAB_SIZE]
random.seed(0)
print("SMALL" if SMALL else "FULL", TARGET, "vocab", VOCAB_SIZE)
'''

NB01_CORPUS = '''# Corpus: English + Hindi from Kaggle "Add Data" (auto-detected), code from the Python stdlib.
import csv, glob, sysconfig, urllib.request

def devanagari_ratio(text):
    letters = [c for c in text if c.isalpha()]
    return sum("\\u0900" <= c <= "\\u097f" for c in letters) / max(1, len(letters))

def iter_texts(path):
    """Yield text pieces from .txt/.tokens/.raw/.csv/.jsonl/.json/.parquet files."""
    suffix = path.suffix.lower()
    try:
        if suffix in (".txt", ".tokens", ".raw", ".text", ""):
            with open(path, encoding="utf-8", errors="ignore", newline="") as fh:
                while True:
                    block = fh.read(1 << 20)
                    if not block:
                        break
                    yield block
        elif suffix == ".csv":
            csv.field_size_limit(10**8)
            with open(path, encoding="utf-8", errors="ignore", newline="") as fh:
                for row in csv.DictReader(fh):
                    known = [row.get(k) for k in ("text", "content", "article", "body", "sentence") if row.get(k)]
                    # unknown column names: take the longest field in the row
                    value = known[0] if known else max((v or "" for v in row.values()), key=len, default="")
                    if value:
                        yield value + "\\n"
        elif suffix in (".jsonl", ".json"):
            with open(path, encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    try:
                        obj = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(obj, dict):
                        for key in ("text", "content", "article"):
                            if isinstance(obj.get(key), str):
                                yield obj[key] + "\\n"
                                break
        elif suffix == ".parquet":
            import pandas as pd
            df = pd.read_parquet(path)
            col = next((c for c in ("text", "content", "article") if c in df.columns), None)
            if col is None:  # fall back to the first text column
                col = next((c for c in df.columns if df[c].dtype == object), None)
            if col:
                for t in df[col].astype(str):
                    yield t + "\\n"
    except Exception as exc:
        print("  skip", path, type(exc).__name__)

def take(paths, limit):
    out, size = [], 0
    for path in paths:
        for piece in iter_texts(path):
            out.append(piece)
            size += len(piece.encode("utf-8"))
            if size >= limit:
                return "".join(out), size
    return "".join(out), size

TEXT_SUFFIXES = {"", ".txt", ".tokens", ".raw", ".text", ".csv", ".jsonl", ".json", ".parquet"}  # "" = no extension

def sample_text(paths, want=20_000):
    """Up to ``want`` non-blank characters from the first few files (skips blank lines/rows)."""
    out, n = [], 0
    for path in paths[:20]:
        for piece in iter_texts(path):
            if piece.strip():
                out.append(piece); n += len(piece)
            if n >= want:
                return "".join(out)
    return "".join(out)

def dataset_key(path):
    parts = path.relative_to("/kaggle/input").parts
    return "/".join(parts[:3]) if parts[0] in ("datasets", "competitions", "models") else parts[0]

def discover_inputs():
    """Group attached files by dataset, then label each dataset English or Hindi by its script."""
    groups = {}
    for path in sorted(Path("/kaggle/input").rglob("*")) if ON_KAGGLE else []:
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES and path.name != "results.jsonl":
            groups.setdefault(dataset_key(path), []).append(path)
    found = {"en": [], "hi": []}
    for key, paths in groups.items():
        if EN_DIR and key.startswith(EN_DIR):
            lang = "en"
        elif HI_DIR and key.startswith(HI_DIR):
            lang = "hi"
        else:
            head = sample_text(paths)
            if not head.strip():
                print("  no text found in", key); continue
            lang = "hi" if devanagari_ratio(head) > 0.5 else "en"
        # prefer training files first (e.g. train.parquet before test.parquet)
        paths.sort(key=lambda p: (0 if "train" in str(p).lower() else 1, str(p)))
        found[lang].extend(paths)
        print(f"  {key}: {len(paths)} file(s) -> {lang}")
    return found

sources = {}
if SMALL:
    en_text = (REPO / "data" / "sample_en.txt").read_text(encoding="utf-8")
    hi_text = (REPO / "data" / "sample_hi.txt").read_text(encoding="utf-8")
    sources["en"], sources["hi"] = "data/sample_en.txt", "data/sample_hi.txt"
    en_text = (en_text * 3)[: TARGET["en"]]
else:
    found = discover_inputs()
    en_text, n = take(found["en"], TARGET["en"])
    sources["en"] = ", ".join(sorted({dataset_key(p) for p in found["en"]})) or "none"
    if n < 100_000:
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        print("No English dataset attached: downloading TinyShakespeare")
        en_text = urllib.request.urlopen(url, timeout=60).read().decode("utf-8")
        sources["en"] = "TinyShakespeare (karpathy/char-rnn)"
    hi_text, n = take(found["hi"], TARGET["hi"])
    sources["hi"] = ", ".join(sorted({dataset_key(p) for p in found["hi"]})) or "none"
    if n < 50_000:
        print("WARNING: no Hindi dataset attached; using the small committed sample (results will be weak)")
        hi_text = (REPO / "data" / "sample_hi.txt").read_text(encoding="utf-8")
        sources["hi"] = "data/sample_hi.txt (fallback)"

stdlib = Path(sysconfig.get_paths()["stdlib"])
code_parts, size = [], 0
for path in sorted(stdlib.glob("*.py")):
    src = path.read_text(encoding="utf-8", errors="ignore")
    code_parts.append(src)
    size += len(src.encode("utf-8"))
    if size >= TARGET["code"]:
        break
code_text = "\\n".join(code_parts)
sources["code"] = "Python stdlib .py files (" + str(stdlib) + ")"

def split(text, frac=0.9):
    cut = int(len(text) * frac)
    nl = text.find("\\n", cut)
    cut = nl + 1 if 0 < nl < len(text) - 1 else cut
    return text[:cut], text[cut:]

train_parts, held = {}, {}
for name, text in (("en", en_text), ("hi", hi_text), ("code", code_text)):
    train_parts[name], held[name] = split(text)
corpus_bytes = {k: len(v.encode("utf-8")) for k, v in (("en", en_text), ("hi", hi_text), ("code", code_text))}
print({k: f"{v/1e6:.2f} MB" for k, v in corpus_bytes.items()})
print("sources:", sources)
'''

NB01_BENCH = '''# Naive vs optimized trainer on the same English subset. Merges must be identical.
from bpe.trainer import train
from bpe.trainer_naive import train_naive

bench_text = train_parts["en"].encode("utf-8")[:BENCH_BYTES].decode("utf-8", errors="ignore")
t0 = time.perf_counter()
naive_merges = train_naive(bench_text, BENCH_MERGES)
naive_s = time.perf_counter() - t0
fast = train(bench_text, 256 + BENCH_MERGES)
assert fast.merges == naive_merges, "optimized trainer disagrees with the naive reference!"
speedup = naive_s / max(fast.seconds, 1e-9)
print(f"naive {naive_s:.2f}s | optimized {fast.seconds:.2f}s | identical merges | speed-up x{speedup:.1f}")
'''

NB01_TRAIN = '''# Full training run with the optimized trainer.
from collections import Counter
from datetime import date
from bpe import Tokenizer
from bpe.trainer_naive import chunk_counts_from_text

t0 = time.perf_counter()
chunk_counts = Counter()
for name in ("en", "hi", "code"):
    chunk_counts.update(chunk_counts_from_text(train_parts[name]))
pretok_s = time.perf_counter() - t0
print(f"{len(chunk_counts):,} unique chunks (pre-tokenized in {pretok_s:.1f}s)")
result = train(chunk_counts=chunk_counts, vocab_size=VOCAB_SIZE, verbose=True,
               progress_every=50 if SMALL else 500)
full_train_s = result.seconds
tok = Tokenizer(result.merges, metadata={
    "trained_on": {"bytes": sum(len(t.encode("utf-8")) for t in train_parts.values()),
                   "sources": [sources["en"], sources["hi"], sources["code"]],
                   "date": date.today().isoformat()},
    "train_seconds": round(full_train_s, 2),
    **({"placeholder": True} if SMALL else {}),
})
tok.save(OUT / "tokenizer.json")
print(f"vocab {tok.vocab_size} in {full_train_s:.1f}s -> {OUT / 'tokenizer.json'}")
'''

NB01_COMPRESSION = '''# Compression (bytes per token) on held-out text, ours at each vocab size vs production tokenizers.
from bpe.stats import bytes_per_token, tokens_per_word

compression = []
for v in VOCAB_SIZES:
    t = tok.truncate(v)
    compression.append({"tokenizer": f"ours-{v}", **{k: round(bytes_per_token(t.encode, held[k]), 4) for k in held}})

ENC = {}
if HAVE_TIKTOKEN:
    for name, label in (("gpt2", "gpt2"), ("cl100k_base", "cl100k"), ("o200k_base", "o200k")):
        enc = tiktoken.get_encoding(name)
        ENC[label] = enc
        f = lambda s, enc=enc: enc.encode(s, disallowed_special=())
        compression.append({"tokenizer": label, **{k: round(bytes_per_token(f, held[k]), 4) for k in held}})
for row in compression:
    print(row)
'''

NB01_TAX = '''# Token tax: tokens per whitespace-separated word.
largest = tok.truncate(VOCAB_SIZES[-1])
token_tax = [{"tokenizer": f"ours-{VOCAB_SIZES[-1]}",
              **{f"{k}_tpw": round(tokens_per_word(largest.encode, held[k]), 4) for k in held}}]
for label, enc in ENC.items():
    f = lambda s, enc=enc: enc.encode(s, disallowed_special=())
    token_tax.append({"tokenizer": label, **{f"{k}_tpw": round(tokens_per_word(f, held[k]), 4) for k in held}})
for row in token_tax:
    print(row)
'''

NB01_ROUNDTRIP = '''# Round trip must be exact for every held-out source (and a few edge cases).
edge = ["", "🙂 emojis are bytes too", "नमस्ते दुनिया", "\\t\\n  x", "<|endoftext|>", "straw" * 50]
roundtrip = {k: tok.decode(tok.encode(v)) == v for k, v in held.items()}
roundtrip["edge_cases"] = all(tok.decode(tok.encode(e)) == e for e in edge)
roundtrip_exact = all(roundtrip.values())
print(roundtrip)
assert roundtrip_exact
'''

NB01_THROUGHPUT = '''# Encode throughput (pure Python): cold cache vs warm cache.
sample = "".join(held.values())
kb = len(sample.encode("utf-8")) / 1024
fresh = Tokenizer(tok.merges)
t0 = time.perf_counter(); fresh.encode(sample); cold = time.perf_counter() - t0
t0 = time.perf_counter(); fresh.encode(sample); warm = time.perf_counter() - t0
encode_cold, encode_warm = kb / cold, kb / warm
print(f"cold {encode_cold:.0f} KB/s | warm {encode_warm:.0f} KB/s")
'''

NB01_SPLITS = '''# How the experiment words split: ours vs o200k.
words = json.loads((REPO / "data" / "words_letter_count.json").read_text(encoding="utf-8"))["words"]

def ours_split(t, w):
    return [d["display"] for d in t.encode_with_details(w)]

def tik_split(enc, w):
    return [enc.decode_single_token_bytes(i).decode("utf-8", errors="replace") for i in enc.encode(w)]

split_sizes = [v for v in (4096, 8192) if v in VOCAB_SIZES] or [VOCAB_SIZES[-1]]
strawberry_splits = []
for row in words:
    entry = {"word": row["word"], "letter": row["letter"]}
    for v in split_sizes:
        entry[f"ours_{v}"] = ours_split(tok.truncate(v), row["word"])
    if "o200k" in ENC:
        entry["o200k"] = tik_split(ENC["o200k"], row["word"])
    strawberry_splits.append(entry)
for e in strawberry_splits[:8]:
    print(e)
'''

NB01_PLOTS = '''# Figures for the notebook and README.
if HAVE_MPL:
    fig, ax = plt.subplots(figsize=(7, 4))
    ours = [r for r in compression if r["tokenizer"].startswith("ours-")]
    for src in ("en", "hi", "code"):
        ax.plot([int(r["tokenizer"][5:]) for r in ours], [r[src] for r in ours], marker="o", label=f"ours ({src})")
    for r in compression:
        if not r["tokenizer"].startswith("ours-"):
            ax.axhline(r["en"], linestyle="--", linewidth=0.8)
            ax.annotate(f"{r['tokenizer']} (en)", (VOCAB_SIZES[0], r["en"]), fontsize=8)
    ax.set_xscale("log", base=2); ax.set_xlabel("vocab size"); ax.set_ylabel("bytes per token")
    ax.set_title("Compression on held-out text"); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "figures" / "compression.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(["naive", "optimized"], [naive_s, fast.seconds], color=["#B91C1C", "#4338CA"])
    ax.set_ylabel("seconds"); ax.set_title(f"Training {BENCH_MERGES} merges: x{speedup:.0f} faster")
    fig.tight_layout(); fig.savefig(OUT / "figures" / "training_speed.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    labels = [r["tokenizer"] for r in token_tax]
    for i, src in enumerate(("en", "hi", "code")):
        ax.bar([x + i * 0.25 for x in range(len(labels))], [r[f"{src}_tpw"] for r in token_tax], width=0.25, label=src)
    ax.set_xticks([x + 0.25 for x in range(len(labels))]); ax.set_xticklabels(labels)
    ax.set_ylabel("tokens per word"); ax.set_title("Token tax"); ax.legend(); fig.tight_layout()
    fig.savefig(OUT / "figures" / "token_tax.png", dpi=150); plt.close(fig)

    # Social preview image (1200x630) for the website.
    fig = plt.figure(figsize=(12, 6.3), dpi=100)
    fig.patch.set_facecolor("#0F1115")
    fig.text(0.06, 0.70, "TokenLens", color="#E8EAF0", fontsize=60, weight="bold")
    fig.text(0.06, 0.55, "A byte-level BPE tokenizer in pure Python", color="#A0A6B4", fontsize=26)
    x = 0.06
    for piece, color in (("str", "#FDE2E4"), ("aw", "#E2ECF9"), ("berry", "#E3F4E1")):
        t = fig.text(x, 0.30, piece, fontsize=40, family="monospace", color="#1A1D24",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor=color, edgecolor="none"))
        x += 0.045 * len(piece) + 0.04
    fig.text(0.06, 0.12, f"x{speedup:.0f} faster training  |  exact round-trips  |  0 dependencies",
             color="#8B93FF", fontsize=20)
    fig.savefig(OUT / "figures" / "og-image.png", facecolor=fig.get_facecolor()); plt.close(fig)
    print("figures:", sorted(p.name for p in (OUT / "figures").glob("*.png")))
'''

NB01_EXPORT = '''# Export findings.json and zip everything for download.
import zipfile
findings = {
    "generated": date.today().isoformat(),
    "placeholder": SMALL,
    "corpus": {"en_bytes": corpus_bytes["en"], "hi_bytes": corpus_bytes["hi"],
               "code_bytes": corpus_bytes["code"], "sources": [sources["en"], sources["hi"], sources["code"]]},
    "training": {"naive_seconds": round(naive_s, 3), "optimized_seconds": round(fast.seconds, 3),
                 "speedup": round(speedup, 1), "bench_merges": BENCH_MERGES,
                 "bench_bytes": len(bench_text.encode("utf-8")),
                 "full_train_seconds": round(full_train_s, 1), "vocab_size": tok.vocab_size,
                 "unique_chunks": len(chunk_counts)},
    "compression": compression,
    "token_tax": token_tax,
    "roundtrip_exact": roundtrip_exact,
    "roundtrip": roundtrip,
    "encode_kb_per_s": round(encode_warm, 1),
    "encode_kb_per_s_cold": round(encode_cold, 1),
    "strawberry_splits": strawberry_splits,
}
(OUT / "findings.json").write_text(json.dumps(findings, indent=1, ensure_ascii=False), encoding="utf-8")
with zipfile.ZipFile(OUT / "outputs.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(OUT / "tokenizer.json", "tokenizer.json")
    zf.write(OUT / "findings.json", "findings.json")
    for p in (OUT / "figures").glob("*.png"):
        zf.write(p, f"figures/{p.name}")
print("wrote", OUT / "findings.json", "and", OUT / "outputs.zip")
'''

# ====================================================================== 02
NB02_INTRO = """# TokenLens 02: do LLMs miscount letters because of tokens?

**Design:** 60 words (40 with repeated or tricky letters, 20 controls) x {small model, reasoning
model} x {word as-is ("direct"), word spelled out letter by letter ("spelled")} = **240 calls**.
Ground truth is `word.count(letter)`. The prompts and the answer parser are imported from
`api/_ai.py`, the same code the live app uses.

**Honest framing:** modern reasoning models often get "strawberry" right. The question here is
narrower: *does accuracy depend on whether the model gets to see letters (spelled-out input or its
own reasoning) or only multi-letter tokens?*

**How to run on Kaggle:**
1. Settings: **Internet ON**. Add-ons -> Secrets: add `GROQ_API_KEY` (or `TOKENLENS_GROQ_API_KEY`, which wins if both exist), `GROQ_MODEL_SMALL`
   (e.g. a small Llama model listed on console.groq.com/docs/models) and optionally
   `GROQ_MODEL_REASONING` (default `openai/gpt-oss-20b`). Tick them for this notebook.
2. Run All. Calls are paced at one per 2.5 s (under 30 requests/minute). Results are appended to
   `results.jsonl` after every call, so if the daily quota runs out, run it again tomorrow: it
   skips everything already done. To resume across sessions, download `results.jsonl` and add it
   back as a dataset (the next cell looks for it in `/kaggle/input`).
3. Download `letter_count_results.json` and `demo_cache.json` and copy both to `public/data/`.
"""

NB02_CONFIG = '''# Configuration and keys. DRY_RUN=1 uses a fake model (local smoke test, no network).
import shutil
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
PACE_S = 0 if DRY_RUN else 2.5
import _ai
from bpe.stats import letter_spans_tokens, wilson_interval

if ON_KAGGLE and not DRY_RUN:
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    for name in ("GROQ_API_KEY", "GROQ_MODEL_SMALL", "GROQ_MODEL_REASONING"):
        try:
            value = secrets.get_secret(name)
        except Exception:
            value = None
        if value:
            os.environ[name] = value
    # A key saved only for this project wins over an account-wide GROQ_API_KEY.
    try:
        own_key = secrets.get_secret("TOKENLENS_GROQ_API_KEY")
    except Exception:
        own_key = None
    if own_key:
        os.environ["GROQ_API_KEY"] = own_key
        print("Using the TOKENLENS_GROQ_API_KEY secret")
MODELS = {role: _ai.model_for(role, "groq") for role in _ai.ROLES}
if DRY_RUN:
    MODELS = {"small": "fake-small", "reasoning": "fake-reasoning"}
print("models:", MODELS, "| key set:", bool(os.environ.get("GROQ_API_KEY")) or DRY_RUN)
assert DRY_RUN or (os.environ.get("GROQ_API_KEY") and MODELS["small"]), \\
    "Add GROQ_API_KEY and GROQ_MODEL_SMALL in Add-ons -> Secrets"

words = json.loads((REPO / "data" / "words_letter_count.json").read_text(encoding="utf-8"))["words"]
RESULTS = OUT / "results.jsonl"
if not RESULTS.exists():
    previous = sorted(Path("/kaggle/input").rglob("results.jsonl")) if ON_KAGGLE else []
    if previous:
        shutil.copy(previous[0], RESULTS)
        print("resuming from", previous[0])
'''

NB02_RUN = '''# Run the 240 conditions. Resumable; stops cleanly after 3 rate-limit errors in a row.
from datetime import date

def fake_ask(word, letter, mode, role):
    rng = random.Random(f"{word}{letter}{mode}{role}")
    truth = word.count(letter)
    p_right = {"direct": 0.55, "spelled": 0.9}[mode] + (0.08 if role == "reasoning" else 0)
    answer = truth if rng.random() < p_right else max(0, truth + rng.choice([-1, 1]))
    return str(answer)

def real_ask(word, letter, mode, role):
    return _ai.call_groq(MODELS[role], _ai.build_prompt(word, letter, mode), **_ai.groq_options(role))

ask = fake_ask if DRY_RUN else real_ask
done = set()
if RESULTS.exists():
    for line in RESULTS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            done.add(_ai.cache_key(r["word"], r["letter"], r["mode"], r["model_role"]))
print(f"{len(done)} calls already done")

todo = [(w, role, mode) for w in words for role in _ai.ROLES for mode in _ai.MODES
        if _ai.cache_key(w["word"], w["letter"], mode, role) not in done]
consecutive_429 = consecutive_errors = 0
with open(RESULTS, "a", encoding="utf-8") as fh:
    for i, (w, role, mode) in enumerate(todo):
        word, letter = w["word"], w["letter"]
        try:
            reply = ask(word, letter, mode, role)
            consecutive_429 = 0
            consecutive_errors = 0
        except _ai.ProviderError as exc:
            if exc.status == 429:
                consecutive_429 += 1
                if consecutive_429 >= 3:
                    print("Quota reached; re-run tomorrow (finished calls are saved).")
                    break
                time.sleep(exc.retry_after or 30)
                continue
            print("error", exc.status, "on", word, mode, role, "- will retry next run")
            if exc.detail:
                print("   ", exc.detail)
            consecutive_errors += 1
            if consecutive_errors >= 5:
                print("Stopping: 5 failures in a row, so it's the setup, not one word.",
                      "Check the key, the model IDs and the error text above.")
                break
            time.sleep(PACE_S)
            continue
        answer = _ai.parse_int(reply)
        truth = word.count(letter)
        row = {"word": word, "letter": letter, "group": w.get("group"), "mode": mode, "model_role": role,
               "model": MODELS[role], "truth": truth, "llm_answer": answer, "raw_reply": reply[:300],
               "correct": answer == truth, "provider": "fake" if DRY_RUN else "groq",
               "date": date.today().isoformat()}
        fh.write(json.dumps(row) + "\\n"); fh.flush()
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(todo)} done")
        time.sleep(PACE_S)

rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
print(f"{len(rows)} / {len(words) * 4} calls complete")
'''

NB02_ANALYSIS = '''# Analysis: accuracy + Wilson 95% CI per condition, split by "letter spans tokens", MAE, worst words.
!pip install -q tiktoken
try:
    import tiktoken
    o200k = tiktoken.get_encoding("o200k_base")
except Exception:
    o200k = None
    print("tiktoken unavailable: the o200k split analysis uses our tokenizer only")

from bpe import Tokenizer
art = REPO / "artifacts" / "tokenizer.json"
ours = Tokenizer.load(art) if art.exists() else None
if ours is not None and ours.vocab_size > 4096:
    ours = ours.truncate(4096)

def split_o200k(w):
    return [o200k.decode_single_token_bytes(i).decode("utf-8", errors="replace") for i in o200k.encode(w)]

def split_ours(w):
    return [d["display"] for d in ours.encode_with_details(w)]

SPLITTERS = {}
if o200k is not None:
    SPLITTERS["o200k"] = split_o200k
if ours is not None:
    SPLITTERS[f"ours-{ours.vocab_size}"] = split_ours

def summarize(subset):
    n = len(subset); k = sum(r["correct"] for r in subset)
    lo, hi = wilson_interval(k, n)
    errs = [abs(r["llm_answer"] - r["truth"]) for r in subset if r["llm_answer"] is not None]
    return {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0,
            "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "mae": round(sum(errs) / len(errs), 3) if errs else None,
            "unparsed": sum(r["llm_answer"] is None for r in subset)}

conditions = []
for role in _ai.ROLES:
    for mode in _ai.MODES:
        subset = [r for r in rows if r["model_role"] == role and r["mode"] == mode]
        conditions.append({"model_role": role, "mode": mode, "model": MODELS[role], **summarize(subset)})
for c in conditions:
    print(c)

by_split = []
for name, fn in SPLITTERS.items():
    spans = {w["word"]: letter_spans_tokens(w["word"], w["letter"], fn(w["word"])) for w in words}
    for role in _ai.ROLES:
        for mode in _ai.MODES:
            for flag in (True, False):
                subset = [r for r in rows if r["model_role"] == role and r["mode"] == mode and spans[r["word"]] == flag]
                if subset:
                    by_split.append({"tokenizer": name, "spans": flag, "model_role": role, "mode": mode, **summarize(subset)})

wrong = {}
for r in rows:
    if not r["correct"]:
        wrong.setdefault((r["word"], r["letter"], r["truth"]), []).append(f'{r["model_role"]}/{r["mode"]}')
worst = sorted(wrong.items(), key=lambda kv: -len(kv[1]))[:10]
worst_words = [{"word": w, "letter": l, "truth": t, "wrong_in": conds} for (w, l, t), conds in worst]
print("worst:", [(w["word"], len(w["wrong_in"])) for w in worst_words])
'''

NB02_EXPORT = '''# Export letter_count_results.json and demo_cache.json.
results = {
    "generated": date.today().isoformat(),
    "placeholder": DRY_RUN,
    "dry_run": DRY_RUN,
    "n_calls": len(rows),
    "n_planned": len(words) * 4,
    "models": MODELS,
    "conditions": conditions,
    "by_split": by_split,
    "worst_words": worst_words,
    "rows": [{k: r[k] for k in ("word", "letter", "group", "mode", "model_role", "truth", "llm_answer", "correct")}
             for r in rows],
}
(OUT / "letter_count_results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
demo = {"placeholder": DRY_RUN, "generated": date.today().isoformat(), "entries": {
    _ai.cache_key(r["word"], r["letter"], r["mode"], r["model_role"]): {
        k: r[k] for k in ("llm_answer", "raw_reply", "correct", "provider", "model", "date")}
    for r in rows}}
(OUT / "demo_cache.json").write_text(json.dumps(demo, indent=1), encoding="utf-8")
print("wrote", OUT / "letter_count_results.json", "and", OUT / "demo_cache.json")
'''


def notebook(cells: list[tuple[str, str]]) -> dict:
    out = []
    for kind, src in cells:
        lines = src.strip("\n").splitlines(keepends=True)
        if kind == "md":
            out.append({"cell_type": "markdown", "metadata": {}, "source": lines})
        else:
            out.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                        "outputs": [], "source": lines})
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                     "language_info": {"name": "python"}},
        "cells": out,
    }


def nb01_cells() -> list[tuple[str, str]]:
    return [("md", NB01_INTRO), ("code", setup_cell(False)), ("code", NB01_TIKTOKEN),
            ("code", NB01_CONFIG), ("code", NB01_CORPUS), ("code", NB01_BENCH), ("code", NB01_TRAIN),
            ("code", NB01_COMPRESSION), ("code", NB01_TAX), ("code", NB01_ROUNDTRIP),
            ("code", NB01_THROUGHPUT), ("code", NB01_SPLITS), ("code", NB01_PLOTS), ("code", NB01_EXPORT)]


def nb02_cells() -> list[tuple[str, str]]:
    return [("md", NB02_INTRO), ("code", setup_cell(True)), ("code", NB02_CONFIG),
            ("code", NB02_RUN), ("code", NB02_ANALYSIS), ("code", NB02_EXPORT)]


NOTEBOOKS = {
    "01": ("01_train_and_benchmark.ipynb", nb01_cells),
    "02": ("02_letter_counting_experiment.ipynb", nb02_cells),
}


def write_all() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, build in NOTEBOOKS.values():
        path = NB_DIR / name
        path.write_text(json.dumps(notebook(build()), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", path.relative_to(ROOT))


def run_locally(key: str, out_dir: str | None = None) -> Path:
    """Execute a notebook's code cells in one namespace (shell lines skipped)."""
    out = Path(out_dir or tempfile.mkdtemp(prefix=f"nb{key}_"))
    os.environ.update({"OUT_DIR": str(out), "REPO_DIR": str(ROOT)})
    os.environ["SMALL" if key == "01" else "DRY_RUN"] = "1"
    namespace: dict = {"__name__": "__main__"}
    t0 = time.perf_counter()
    for i, (kind, src) in enumerate(NOTEBOOKS[key][1]()):
        if kind != "code":
            continue
        code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
        exec(compile(code, f"<nb{key} cell {i}>", "exec"), namespace)
    print(f"notebook {key} ran locally in {time.perf_counter() - t0:.1f}s -> {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", choices=sorted(NOTEBOOKS), help="smoke-run a notebook locally")
    parser.add_argument("--out", help="output dir for --run")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.run:
        run_locally(args.run, args.out)
    else:
        write_all()


if __name__ == "__main__":
    main()
