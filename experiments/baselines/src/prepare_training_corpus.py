from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset

from .io_helpers import read_json, sha256_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--profile", choices=["pilot", "production"], default="pilot")
    parser.add_argument("--character-budget", type=int)
    parser.add_argument("--output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus_config = read_json(args.config)["training_corpus"]
    budget = int(args.character_budget or corpus_config[f"{args.profile}_character_budget"])
    output_path = Path(
        args.output or f"data/hplt_uk_{args.profile}_{budget}_chars.jsonl"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stream = load_dataset(
        corpus_config["repo_id"],
        split=corpus_config["split"],
        streaming=True,
        revision=corpus_config["revision"],
    )
    rows = 0
    characters = 0
    with output_path.open("w", encoding="utf-8") as destination:
        for source_row in stream:
            text = source_row.get(corpus_config["text_column"])
            if not isinstance(text, str) or not text.strip():
                continue
            text = text.strip()
            remaining = budget - characters
            if len(text) > remaining:
                text = text[:remaining]
            destination.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            rows += 1
            characters += len(text)
            if characters >= budget:
                break

    if characters != budget:
        raise RuntimeError(f"Corpus ended at {characters:,} chars; expected {budget:,}")
    manifest = {
        "repo_id": corpus_config["repo_id"],
        "revision": corpus_config["revision"],
        "split": corpus_config["split"],
        "text_column": corpus_config["text_column"],
        "profile": args.profile,
        "rows": rows,
        "characters": characters,
        "sha256": sha256_file(output_path),
        "output": str(output_path.resolve()),
    }
    write_json(output_path.with_suffix(".manifest.json"), manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
