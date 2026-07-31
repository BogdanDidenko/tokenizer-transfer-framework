from __future__ import annotations

import unittest

from src.run_direct_merge_transfer import build_direct_merge_transfer


def _bpe_json(vocab: dict[str, int], merges: list[list[str]]) -> dict:
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "ignore_merges": True,
            "vocab": vocab,
            "merges": merges,
        },
    }


class DirectMergeTransferTest(unittest.TestCase):
    def test_direct_donor_merge_can_conflict_with_retained_target_rank(self) -> None:
        base = _bpe_json(
            {"a": 0, "b": 1, "c": 2, "ab": 3, "x": 4, "y": 5},
            [["a", "b"]],
        )
        donor = _bpe_json(
            {"a": 0, "b": 1, "c": 2, "bc": 3, "abc": 4},
            [["b", "c"], ["a", "bc"]],
        )

        candidate, report = build_direct_merge_transfer(
            base,
            donor,
            [4, 5],
        )

        self.assertEqual(candidate["model"]["vocab"]["bc"], 4)
        self.assertEqual(candidate["model"]["vocab"]["abc"], 5)
        self.assertEqual(report["inserted_tokens"], 2)
        self.assertFalse(report["bpe_guided_repair"])

        from tokenizers import Tokenizer
        import json

        tokenizer = Tokenizer.from_str(
            json.dumps(candidate, ensure_ascii=False)
        )
        tokenizer.model.ignore_merges = False
        encoding = tokenizer.encode("abc", add_special_tokens=False)

        # The retained target merge a+b fires before donor b+c, so the donor
        # rule a+bc cannot fire and the inserted abc row is strict-broken.
        self.assertEqual(encoding.tokens, ["ab", "c"])
        self.assertNotEqual(encoding.ids, [5])

    def test_replacement_budget_and_nonselected_ids_are_exact(self) -> None:
        base = _bpe_json(
            {"a": 0, "b": 1, "c": 2, "ab": 3, "x": 4, "y": 5},
            [["a", "b"]],
        )
        donor = _bpe_json(
            {"a": 0, "b": 1, "c": 2, "bc": 3, "abc": 4},
            [["b", "c"], ["a", "bc"]],
        )

        candidate, _ = build_direct_merge_transfer(base, donor, [4, 5])

        for token in ("a", "b", "c", "ab"):
            self.assertEqual(
                candidate["model"]["vocab"][token],
                base["model"]["vocab"][token],
            )
        self.assertEqual(len(candidate["model"]["vocab"]), len(base["model"]["vocab"]))
        self.assertEqual(
            set(candidate["model"]["vocab"].values()),
            set(base["model"]["vocab"].values()),
        )


if __name__ == "__main__":
    unittest.main()
