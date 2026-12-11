"""TokenLens: a byte-level BPE tokenizer built from scratch (Python stdlib only).

Quick start::

    from bpe import train, Tokenizer
    result = train(open("data/sample_en.txt", encoding="utf-8").read(), vocab_size=512)
    tok = Tokenizer(result.merges)
    ids = tok.encode("strawberry")
    assert tok.decode(ids) == "strawberry"
"""
from __future__ import annotations

from .pretokenize import pretokenize
from .tokenizer import Tokenizer
from .trainer import TrainResult, train
from .trainer_naive import train_naive

__version__ = "1.0.0"
__all__ = ["Tokenizer", "train", "train_naive", "TrainResult", "pretokenize", "load", "__version__"]


def load(path: str) -> Tokenizer:
    """Load a tokenizer saved with ``Tokenizer.save``."""
    return Tokenizer.load(path)
