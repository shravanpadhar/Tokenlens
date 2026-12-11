"""Command line interface: ``python -m bpe train | encode | decode | stats``.

Examples::

    python -m bpe train --input data/sample_en.txt --vocab-size 512 --out tok.json
    python -m bpe encode --tok tok.json "hello world"
    python -m bpe decode --tok tok.json 104 101
    python -m bpe stats --tok tok.json --input data/sample_en.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .stats import bytes_per_token, tokens_per_word
from .tokenizer import Tokenizer
from .trainer import train


def _read(path: str) -> str:
    with open(path, encoding="utf-8", newline="") as fh:
        return fh.read()


def cmd_train(args: argparse.Namespace) -> int:
    text = _read(args.input)
    result = train(text, args.vocab_size, verbose=True, progress_every=args.progress_every)
    tok = Tokenizer(
        result.merges,
        metadata={
            "trained_on": {
                "bytes": len(text.encode("utf-8")),
                "sources": [Path(args.input).name],
                "date": date.today().isoformat(),
            },
            "train_seconds": round(result.seconds, 3),
        },
    )
    tok.save(args.out)
    print(f"learned {len(result.merges)} merges in {result.seconds:.2f}s -> {args.out}")
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    tok = Tokenizer.load(args.tok)
    text = " ".join(args.text) if args.text else sys.stdin.read()
    ids = tok.encode(text, allow_special=args.allow_special)
    if args.verbose:
        for d in tok.encode_with_details(text, allow_special=args.allow_special):
            print(f"{d['id']:>6}  {d['bytes_hex']:<24} {d['display']!r}")
    else:
        print(" ".join(map(str, ids)))
    return 0


def cmd_decode(args: argparse.Namespace) -> int:
    tok = Tokenizer.load(args.tok)
    sys.stdout.write(tok.decode(args.ids) + "\n")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    tok = Tokenizer.load(args.tok)
    text = _read(args.input)
    ids = tok.encode(text)
    out = {
        "vocab_size": tok.vocab_size,
        "n_bytes": len(text.encode("utf-8")),
        "n_tokens": len(ids),
        "bytes_per_token": round(bytes_per_token(tok.encode, text), 4),
        "tokens_per_word": round(tokens_per_word(tok.encode, text), 4),
        "roundtrip_exact": tok.decode(ids) == text,
    }
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m bpe", description="TokenLens byte-level BPE")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="learn merges from a text file")
    t.add_argument("--input", required=True)
    t.add_argument("--vocab-size", type=int, default=1024)
    t.add_argument("--out", required=True)
    t.add_argument("--progress-every", type=int, default=100)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("encode", help="text -> token IDs")
    e.add_argument("--tok", required=True)
    e.add_argument("--allow-special", action="store_true")
    e.add_argument("-v", "--verbose", action="store_true", help="show bytes and text per token")
    e.add_argument("text", nargs="*")
    e.set_defaults(func=cmd_encode)

    d = sub.add_parser("decode", help="token IDs -> text")
    d.add_argument("--tok", required=True)
    d.add_argument("ids", nargs="+", type=int)
    d.set_defaults(func=cmd_decode)

    s = sub.add_parser("stats", help="compression stats on a file")
    s.add_argument("--tok", required=True)
    s.add_argument("--input", required=True)
    s.set_defaults(func=cmd_stats)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    return args.func(args)
