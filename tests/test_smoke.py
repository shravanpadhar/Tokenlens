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


if __name__ == "__main__":
    unittest.main()
