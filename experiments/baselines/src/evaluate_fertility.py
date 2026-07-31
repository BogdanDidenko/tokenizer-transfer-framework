from __future__ import annotations

import argparse
import json
import re
import time
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

from .io_helpers import write_json


WORDS = re.compile(r"\S+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/flores200/evaluation.jsonl")
    parser.add_argument(
        "--tokenizer",
        action="append",
        required=True,
        help="Repeat as LABEL=PATH_OR_HF_ID",
    )
    parser.add_argument("--output", default="reports/fertility.json")
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def parse_tokenizers(values: list[str]) -> list[tuple[str, str]]:
    parsed = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected LABEL=SOURCE, got {value!r}")
        label, source = value.split("=", 1)
        parsed.append((label.strip(), source.strip()))
    return parsed


def main() -> None:
    args = parse_args()
    corpus_rows = [
        json.loads(line)
        for line in Path(args.corpus).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in corpus_rows:
        grouped[str(row["language"])].append(str(row["text"]))

    results = []
    for label, source in parse_tokenizers(args.tokenizer):
        tokenizer = AutoTokenizer.from_pretrained(
            source,
            use_fast=True,
            trust_remote_code=True,
        )
        start = time.perf_counter()
        for language, texts in grouped.items():
            token_count = 0
            for offset in range(0, len(texts), args.batch_size):
                encoded = tokenizer(
                    texts[offset:offset + args.batch_size],
                    add_special_tokens=False,
                    padding=False,
                    truncation=False,
                )
                token_count += sum(len(ids) for ids in encoded["input_ids"])
            word_count = sum(len(WORDS.findall(text)) for text in texts)
            character_count = sum(len(text) for text in texts)
            utf8_byte_count = sum(len(text.encode("utf-8")) for text in texts)
            results.append({
                "tokenizer": label,
                "source": source,
                "language": language,
                "sentences": len(texts),
                "words": word_count,
                "characters": character_count,
                "utf8_bytes": utf8_byte_count,
                "tokens": token_count,
                "fertility_tokens_per_whitespace_word": token_count / word_count,
                "characters_per_token": character_count / token_count,
                "utf8_bytes_per_token": utf8_byte_count / token_count,
            })
        elapsed = time.perf_counter() - start
        for row in results:
            if row["tokenizer"] == label:
                row["tokenization_seconds_all_languages"] = elapsed

    output = {
        "schema_version": 1,
        "corpus": str(Path(args.corpus).resolve()),
        "word_definition": "maximal non-whitespace spans (regex \\\\S+)",
        "rows": results,
    }
    write_json(args.output, output)
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
