from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset

from .io_helpers import read_json, sha256_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument(
        "--output",
        default="data/multilingual_uk50_eu50_100000000_chars.jsonl",
    )
    return parser.parse_args()


def _dataset(spec: dict[str, Any]):
    positional = [spec["repo_id"]]
    if spec.get("config"):
        positional.append(spec["config"])
    return load_dataset(
        *positional,
        split=spec["split"],
        streaming=True,
        revision=spec["revision"],
    )


def main() -> None:
    args = parse_args()
    corpus_config = read_json(args.config)["multilingual_training_corpus"]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    language_rows: dict[str, int] = {}
    language_characters: dict[str, int] = {}
    with output_path.open("w", encoding="utf-8") as destination:
        for language, spec in corpus_config.items():
            budget = int(spec["characters"])
            characters = 0
            rows = 0
            for source_row in _dataset(spec):
                text = source_row.get(spec["text_column"])
                if not isinstance(text, str) or not text.strip():
                    continue
                text = text.strip()
                remaining = budget - characters
                if len(text) > remaining:
                    text = text[:remaining]
                destination.write(
                    json.dumps(
                        {"language": language, "text": text},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                rows += 1
                characters += len(text)
                if characters >= budget:
                    break
            if characters != budget:
                raise RuntimeError(
                    f"{language} ended at {characters:,} chars; expected {budget:,}"
                )
            language_rows[language] = rows
            language_characters[language] = characters

    manifest = {
        "schema_version": 1,
        "mixture": corpus_config,
        "language_rows": language_rows,
        "language_characters": language_characters,
        "rows": sum(language_rows.values()),
        "characters": sum(language_characters.values()),
        "sha256": sha256_file(output_path),
        "output": str(output_path.resolve()),
    }
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
