from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE

from src.reachability_audit import (
    _decode_byte_level_key,
    _operational_summary,
    _strict_statuses,
)


class ReachabilityAuditTest(unittest.TestCase):
    def test_ignore_merges_shortcut_is_not_strict_reachability(self) -> None:
        tokenizer = Tokenizer(
            BPE(
                vocab={"a": 0, "b": 1, "ab": 2},
                merges=[],
                ignore_merges=True,
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(str(path))

            strict = _strict_statuses(path, {"ab": 2})
            self.assertFalse(strict["ab"].passed)

            rows = [{"surface": "ab", "expected_id": 2}]
            operational_default = _operational_summary(
                tokenizer_json=path,
                rows=rows,
                scope="test",
                force_ignore_merges=None,
            )
            operational_strict_mode = _operational_summary(
                tokenizer_json=path,
                rows=rows,
                scope="test",
                force_ignore_merges=False,
            )
            self.assertEqual(operational_default["broken"], 0)
            self.assertEqual(operational_strict_mode["broken"], 1)

    def test_gpt2_printable_byte_mapping_decodes_utf8(self) -> None:
        self.assertEqual(_decode_byte_level_key("Ð½Ð°"), "на")
        self.assertEqual(_decode_byte_level_key("ĠÐ½Ð°"), " на")


if __name__ == "__main__":
    unittest.main()
