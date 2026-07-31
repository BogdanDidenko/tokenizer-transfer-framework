from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .io_helpers import read_json, sha256_file, write_json


WORDS = re.compile(r"\S+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify every recovered Table 6 corpus against its pins."
    )
    parser.add_argument("--config", default="configs/table6_evaluation.json")
    parser.add_argument("--data-dir", default="data/table6_recovered_v1")
    parser.add_argument(
        "--output",
        default="data/table6_recovered_v1/verification.json",
    )
    return parser.parse_args()


def update_text_sequence_hash(digest: Any, text: str) -> None:
    encoded = text.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)


def verify_source(
    spec: dict[str, Any],
    data_dir: Path,
) -> dict[str, Any]:
    corpus_path = data_dir / f"{spec['name']}.jsonl.gz"
    source_manifest_path = data_dir / f"{spec['name']}.manifest.json"
    source_manifest = read_json(source_manifest_path)
    digest = hashlib.sha256()
    rows = 0
    words = 0
    characters = 0
    utf8_bytes = 0

    with gzip.open(corpus_path, "rt", encoding="utf-8", newline="\n") as source:
        for line_number, line in enumerate(source, 1):
            row = json.loads(line)
            if set(row) != {"text"} or not isinstance(row["text"], str):
                raise RuntimeError(
                    f"{corpus_path}:{line_number} is not a canonical text row"
                )
            text = row["text"]
            encoded = text.encode("utf-8")
            update_text_sequence_hash(digest, text)
            rows += 1
            words += len(WORDS.findall(text))
            characters += len(text)
            utf8_bytes += len(encoded)

    observed = {
        "rows": rows,
        "words": words,
        "characters": characters,
        "utf8_bytes": utf8_bytes,
        "text_sequence_sha256": digest.hexdigest(),
        "file_sha256": sha256_file(corpus_path),
    }
    checks = {
        "config_rows": rows == spec["expected_rows"],
        "config_words": words == spec["expected_words"],
        "config_text_sequence_sha256": (
            digest.hexdigest() == spec["expected_text_sequence_sha256"]
        ),
        "manifest_rows": rows == source_manifest["corpus"]["rows"],
        "manifest_words": words == source_manifest["corpus"]["words"],
        "manifest_characters": (
            characters == source_manifest["corpus"]["characters"]
        ),
        "manifest_utf8_bytes": (
            utf8_bytes == source_manifest["corpus"]["utf8_bytes"]
        ),
        "manifest_text_sequence_sha256": (
            digest.hexdigest()
            == source_manifest["corpus"]["text_sequence_sha256"]
        ),
        "manifest_file_sha256": (
            observed["file_sha256"] == source_manifest["corpus"]["sha256"]
        ),
    }
    return {
        "name": spec["name"],
        "label": spec["label"],
        "observed": observed,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    args = parse_args()
    config = read_json(args.config)
    data_dir = Path(args.data_dir)
    results = [
        verify_source(spec, data_dir)
        for spec in config["sources"]
    ]
    eu_labels = {"es", "fr", "it", "de"}
    eu_results = [row for row in results if row["label"] in eu_labels]
    output = {
        "schema_version": 1,
        "suite": config["suite"],
        "passed": all(row["passed"] for row in results),
        "sources": results,
        "eu_micro_aggregate": {
            "labels": ["es", "fr", "it", "de"],
            "rows": sum(row["observed"]["rows"] for row in eu_results),
            "words": sum(row["observed"]["words"] for row in eu_results),
        },
    }
    write_json(args.output, output)
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))
    if not output["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
