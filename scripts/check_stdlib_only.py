"""Fail if any module in bpe/ or api/ imports a third-party package.

Uses ``sys.stdlib_module_names`` (Python 3.10+) and the ``ast`` module.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCAL = {"bpe", "_common", "_ai"}


def third_party_imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        for name in names:
            top = name.split(".")[0]
            if top not in sys.stdlib_module_names and top not in LOCAL and top != "__future__":
                bad.append(f"{path.relative_to(ROOT)}: {name}")
    return bad


def main() -> int:
    bad = []
    for folder in ("bpe", "api"):
        for path in sorted((ROOT / folder).glob("*.py")):
            bad.extend(third_party_imports(path))
    if bad:
        print("Third-party imports found:\n  " + "\n  ".join(bad))
        return 1
    print("OK: bpe/ and api/ import only the standard library.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
