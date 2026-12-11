from __future__ import annotations

import unittest

from tests import _util  # noqa: F401  (sets sys.path)


class SmokeTest(unittest.TestCase):
    def test_import(self) -> None:
        import bpe

        self.assertTrue(hasattr(bpe, "Tokenizer"))
        self.assertTrue(hasattr(bpe, "train"))
        self.assertTrue(hasattr(bpe, "load"))

    def test_stdlib_only(self) -> None:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "check_stdlib_only", _util.ROOT / "scripts" / "check_stdlib_only.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        self.assertEqual(mod.main(), 0)



class NotebooksInSyncTest(unittest.TestCase):
    """The committed notebooks must match what scripts/make_notebooks.py generates."""

    def test_notebooks_match_generator(self) -> None:
        import importlib.util
        import json

        spec = importlib.util.spec_from_file_location("make_notebooks", _util.ROOT / "scripts" / "make_notebooks.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        for name, build in mod.NOTEBOOKS.values():
            committed = json.loads((_util.ROOT / "notebooks" / name).read_text(encoding="utf-8"))
            self.assertEqual(committed, mod.notebook(build()), f"{name} is stale: run python scripts/make_notebooks.py")


if __name__ == "__main__":
    unittest.main()
