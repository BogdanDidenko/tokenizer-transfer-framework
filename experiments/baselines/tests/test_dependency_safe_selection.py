from __future__ import annotations

import json
import unittest

from tokenizers import Tokenizer
from tokenizers.models import BPE

from src.global_removal import _repair_script_aware_dependencies


def _row(token: str, token_id: int) -> dict:
    return {
        "token": token,
        "token_id": token_id,
        "decoded": token,
        "scripts": "Test",
        "primary_script": "Test",
    }


class DependencySafeSelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        tokenizer = Tokenizer(
            BPE(
                vocab={
                    "a": 0,
                    "b": 1,
                    "ab": 2,
                    "x": 3,
                    "xab": 4,
                    "z": 5,
                },
                merges=[("a", "b"), ("x", "ab")],
                ignore_merges=True,
            )
        )
        cls.backend_data = json.loads(tokenizer.to_str())
        cls.rows = [
            _row(token, token_id)
            for token, token_id in cls.backend_data["model"]["vocab"].items()
        ]
        cls.by_id = {row["token_id"]: row for row in cls.rows}

    def test_optional_prerequisite_is_restored_and_replaced(self) -> None:
        selected, report = _repair_script_aware_dependencies(
            backend_data=self.backend_data,
            rows=self.rows,
            selected_by_id={2: self.by_id[2]},
            fill_pool=[self.by_id[2], self.by_id[5]],
            mandatory_ids=set(),
            budget=1,
        )
        self.assertEqual([row["token_id"] for row in selected], [5])
        self.assertEqual(report["restored_optional_ids"], [2])
        self.assertEqual(report["final_broken_retained_rows"], 0)

    def test_mandatory_prerequisite_adds_dependent_to_closure(self) -> None:
        selected, report = _repair_script_aware_dependencies(
            backend_data=self.backend_data,
            rows=self.rows,
            selected_by_id={2: self.by_id[2], 5: self.by_id[5]},
            fill_pool=[self.by_id[5]],
            mandatory_ids={2},
            budget=2,
        )
        self.assertEqual(
            {row["token_id"] for row in selected},
            {2, 4},
        )
        self.assertEqual(report["dependency_closure_ids"], [4])
        self.assertEqual(report["final_broken_retained_rows"], 0)


if __name__ == "__main__":
    unittest.main()
