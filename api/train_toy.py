"""POST /api/train_toy {text, num_merges=10} -> every merge step, for the Merge Stepper.

Runs the *naive* trainer on purpose: at <= 2,000 characters it is instant and
it reports exactly what the textbook algorithm does at each step.
"""
from __future__ import annotations

import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _common import ApiHandler, get_int, get_text, method_guard, require_dict  # noqa: E402
from bpe.pretokenize import pretokenize  # noqa: E402
from bpe.tokenizer import merge  # noqa: E402
from bpe.trainer_naive import train_naive  # noqa: E402

MAX_CHARS = 2_000
MAX_MERGES = 30
PREVIEW_TOKENS = 80


def _show(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return "⟨" + " ".join(f"{b:02X}" for b in raw) + "⟩"


def handle(method: str, body: object, ctx: dict) -> tuple[int, dict]:
    method_guard(method, "POST")
    body = require_dict(body)
    text = get_text(body, max_chars=MAX_CHARS, allow_empty=False)
    num_merges = get_int(body, "num_merges", 10, 1, MAX_MERGES)

    vocab = {i: bytes([i]) for i in range(256)}
    sequence = [list(chunk.encode("utf-8")) for chunk in pretokenize(text)]
    steps: list[dict] = []

    def preview() -> list[str]:
        out: list[str] = []
        for chunk in sequence:
            for tid in chunk:
                out.append(_show(vocab[tid]))
                if len(out) >= PREVIEW_TOKENS:
                    return out
        return out

    initial = {"sequence_preview": preview(), "n_tokens": sum(len(c) for c in sequence)}

    def on_step(info: dict) -> None:
        a, b = info["pair"]
        new_id = info["new_id"]
        pair_counts = info["pair_counts"]
        top = sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        vocab[new_id] = vocab[a] + vocab[b]
        for i, chunk in enumerate(sequence):
            sequence[i] = merge(chunk, (a, b), new_id)
        steps.append({
            "step": info["step"] + 1,
            "pair": [a, b],
            "pair_text": [_show(vocab[a]), _show(vocab[b])],
            "count": info["count"],
            "new_id": new_id,
            "new_token": _show(vocab[new_id]),
            "top_pairs": [
                {"pair": [p[0], p[1]], "pair_text": [_show(vocab[p[0]]), _show(vocab[p[1]])], "count": c}
                for p, c in top
            ],
            "sequence_preview": preview(),
            "n_tokens": sum(len(c) for c in sequence),
        })

    train_naive(text, num_merges, on_step=on_step)
    return 200, {
        "initial": initial,
        "steps": steps,
        "final_vocab_added": [s["new_token"] for s in steps],
        "stopped_early": len(steps) < num_merges,
    }


class handler(ApiHandler, BaseHTTPRequestHandler):  # noqa: N801
    route = staticmethod(handle)
