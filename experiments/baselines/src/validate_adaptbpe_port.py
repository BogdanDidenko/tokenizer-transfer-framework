from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from .adaptbpe_runtime import AdaptBPERuntimeTokenizer
from .io_helpers import read_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-lock", default="artifacts/inputs_lock.json")
    parser.add_argument("--target", choices=["nemotron", "gpt_oss"], required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument(
        "--corpus",
        default="data/table6_recovered_v1/malyuk_uk.jsonl.gz",
    )
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def official_recursive_cover(piece: str, vocabulary: set[str], k: int = 100) -> tuple[str, ...]:
    """Direct reference transcription of the official AdaptBPE helper."""

    def max_subword_split(value: str):
        for length in range(len(value), 0, -1):
            for index in range(0, len(value) - length + 1):
                if value[index] == "-":
                    continue
                subword = value[index:index + length]
                if subword in vocabulary:
                    rest = value[:index] + length * "-" + value[index + length:]
                    return subword, rest, index
        return None, None, None

    def recursive(value: str, depth: int) -> dict[int, str]:
        subword, rest, index = max_subword_split(value)
        if subword is None:
            return {}
        assert rest is not None and index is not None
        if depth == 1 or rest == len(rest) * "-":
            return {index: subword}
        result = recursive(rest, depth - 1)
        result[index] = subword
        return result

    matches = recursive(piece, k)
    if matches:
        ordered = tuple(matches[index] for index in sorted(matches))
        if len("".join(ordered)) == len(piece):
            return ordered
    return tuple(piece)


def main() -> None:
    args = parse_args()
    lock = read_json(args.input_lock)
    base_source = lock["targets"][args.target]["resolved_base_dir"]
    tokenizer = AdaptBPERuntimeTokenizer(base_source, args.spec)

    pieces: list[str] = []
    with gzip.open(args.corpus, "rt", encoding="utf-8") as source:
        for line in source:
            text = str(json.loads(line)["text"])
            for piece, _ in tokenizer.base.backend_tokenizer.pre_tokenizer.pre_tokenize_str(text):
                # The official helper uses "-" as its occupancy marker.  Its
                # behavior on literal hyphens is an implementation artifact,
                # so parity is checked on ordinary pieces.
                if "-" not in piece and len(piece) <= 60:
                    pieces.append(piece)
                if len(pieces) == args.samples:
                    break
            if len(pieces) == args.samples:
                break

    mismatches = []
    for piece in pieces:
        observed = tokenizer._longest_cover(piece)
        expected = official_recursive_cover(piece, tokenizer.adaptation_vocab)
        if observed != expected:
            mismatches.append({
                "piece": piece,
                "port": list(observed),
                "official_reference": list(expected),
            })

    original_vocab = tokenizer.base.backend_tokenizer.get_vocab(
        with_added_tokens=False
    )
    retained_rows_unchanged = all(
        int(original_vocab[token]) == int(token_id)
        for token, token_id in tokenizer.base_vocab.items()
    )
    report = {
        "schema_version": 1,
        "target": args.target,
        "spec": str(Path(args.spec).resolve()),
        "corpus": str(Path(args.corpus).resolve()),
        "pieces_checked": len(pieces),
        "mismatches": len(mismatches),
        "exact_initialization_parity": not mismatches,
        "mismatch_examples": mismatches[:20],
        "constraint_match": bool(tokenizer.spec.get("constraint_match")),
        "original_model_vocab_entries": len(original_vocab),
        "retained_base_rows": len(tokenizer.base_vocab),
        "inserted_runtime_tokens": len(tokenizer.added_vocab),
        "final_model_vocab_entries": len(tokenizer.full_vocab),
        "all_vocab_ids_unique": (
            len(set(tokenizer.full_vocab.values())) == len(tokenizer.full_vocab)
        ),
        "all_nonselected_rows_keep_original_ids": retained_rows_unchanged,
    }
    write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    if mismatches:
        raise RuntimeError("AdaptBPE initialization port does not match reference")


if __name__ == "__main__":
    main()
