"""Build a small, clearly-labelled placeholder ``artifacts/tokenizer.json``.

It trains on the committed samples (data/sample_*.txt) plus this repo's own
Python sources, so the web app works before the Kaggle run produces the real
8,192-token tokenizer. The file carries ``"placeholder": true`` and the API's
/health reports it. Runs in a few seconds; safe on a laptop.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bpe import Tokenizer, train  # noqa: E402


def main() -> None:
    parts, sources = [], []
    for path in sorted((ROOT / "data").glob("sample_*.txt")):
        parts.append(path.read_text(encoding="utf-8"))
        sources.append(f"data/{path.name}")
    for folder in ("bpe", "api", "scripts"):
        for path in sorted((ROOT / folder).glob("*.py")):
            parts.append(path.read_text(encoding="utf-8"))
        sources.append(f"{folder}/*.py")
    text = "\n".join(parts)
    result = train(text, 8192)
    tok = Tokenizer(
        result.merges,
        metadata={
            "placeholder": True,
            "note": "Small local placeholder. Replace with the Kaggle notebook 01 output.",
            "trained_on": {"bytes": len(text.encode()), "sources": sources, "date": date.today().isoformat()},
            "train_seconds": round(result.seconds, 3),
        },
    )
    out = ROOT / "artifacts" / "tokenizer.json"
    tok.save(out)
    print(f"{len(result.merges)} merges (vocab {tok.vocab_size}) from {len(text.encode()):,} bytes "
          f"in {result.seconds:.2f}s -> {out}")


if __name__ == "__main__":
    main()
