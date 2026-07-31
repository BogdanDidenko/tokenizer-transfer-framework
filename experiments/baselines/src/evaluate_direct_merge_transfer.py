from __future__ import annotations

import argparse
import gzip
import json
import platform
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import tokenizers
from tokenizers import Tokenizer

from .io_helpers import read_json, sha256_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare target-guided insertion with direct transfer of a "
            "target-native Ukrainian BPE merge prefix on the pinned 100k "
            "Ukrainian evaluation corpus under both ignore_merges settings."
        )
    )
    parser.add_argument(
        "--manifest",
        default="data/table6_recovered_v1/manifest.json",
    )
    parser.add_argument(
        "--output",
        default="reports/direct_merge_transfer/ukrainian_100k.json",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    return parser.parse_args()


def _batches(rows: Iterable[str], batch_size: int) -> Iterable[list[str]]:
    batch: list[str] = []
    for row in rows:
        batch.append(row)
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _texts(path: Path) -> Iterable[str]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "text" not in row:
                raise KeyError(f"{path}:{line_number} has no text field")
            yield str(row["text"])


def _ukrainian_corpus(
    manifest: dict[str, Any],
    manifest_path: Path,
) -> tuple[Path, dict[str, Any]]:
    for row in manifest["sources"]:
        if row.get("label") == "uk":
            path = Path(str(row["corpus"]["path"]))
            if not path.is_absolute():
                path = manifest_path.parent / path
            return path, row
    raise KeyError("Pinned evaluation manifest has no Ukrainian corpus")


def _load_variant(
    tokenizer_path: Path,
    *,
    force_ignore_merges: bool,
) -> Tokenizer:
    data = read_json(tokenizer_path)
    if data["model"]["type"] != "BPE":
        raise TypeError(f"{tokenizer_path} is not a BPE tokenizer")
    data["model"]["ignore_merges"] = force_ignore_merges
    return Tokenizer.from_str(json.dumps(data, ensure_ascii=False))


def _inserted_ids(info_path: Path) -> set[int]:
    info = read_json(info_path)
    return {
        int(row["token_id"])
        for row in info["inserted_bpe_tokens"]
    }


def _evaluate(
    *,
    tokenizer: Tokenizer,
    corpus_path: Path,
    inserted_ids: set[int],
    batch_size: int,
) -> dict[str, Any]:
    documents = 0
    words = 0
    characters = 0
    total_tokens = 0
    inserted_occurrences = 0
    inserted_counts: Counter[int] = Counter()
    started = time.perf_counter()

    for batch in _batches(_texts(corpus_path), batch_size):
        documents += len(batch)
        words += sum(len(re.findall(r"\S+", text)) for text in batch)
        characters += sum(len(text) for text in batch)
        for encoding in tokenizer.encode_batch(batch, add_special_tokens=True):
            total_tokens += len(encoding.ids)
            for token_id in encoding.ids:
                if token_id in inserted_ids:
                    inserted_occurrences += 1
                    inserted_counts[token_id] += 1

    return {
        "documents": documents,
        "words": words,
        "characters": characters,
        "tokens": total_tokens,
        "fertility": total_tokens / words,
        "inserted_id_budget": len(inserted_ids),
        "inserted_token_occurrences": inserted_occurrences,
        "distinct_inserted_ids_emitted": len(inserted_counts),
        "inserted_ids_never_emitted": len(inserted_ids) - len(inserted_counts),
        "top_inserted_ids": [
            {"token_id": token_id, "occurrences": count}
            for token_id, count in inserted_counts.most_common(20)
        ],
        "seconds": time.perf_counter() - started,
    }


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    manifest_path = root / args.manifest
    manifest = read_json(manifest_path)
    corpus_path, corpus_manifest = _ukrainian_corpus(manifest, manifest_path)

    variants: list[dict[str, Any]] = []
    for target in ("nemotron", "gpt_oss"):
        guided_dir = (
            root
            / "artifacts"
            / "global_donor_id"
            / target
            / "script_aware_target_reset"
            / "tokenizer"
        )
        direct_root = root / "artifacts" / "direct_merge_transfer" / target
        definitions = (
            (
                "target_guided_true",
                guided_dir / "tokenizer.json",
                guided_dir / "tokenizer_surgery_info.json",
                True,
            ),
            (
                "target_guided_false",
                guided_dir / "tokenizer.json",
                guided_dir / "tokenizer_surgery_info.json",
                False,
            ),
            (
                "direct_merge_true",
                direct_root / "tokenizer" / "tokenizer.json",
                direct_root / "tokenizer" / "tokenizer_surgery_info.json",
                True,
            ),
            (
                "direct_merge_false",
                direct_root / "tokenizer_ignore_merges_false" / "tokenizer.json",
                (
                    direct_root
                    / "tokenizer_ignore_merges_false"
                    / "tokenizer_surgery_info.json"
                ),
                False,
            ),
        )
        for label, tokenizer_path, info_path, ignore_merges in definitions:
            print(f"Evaluating {target} {label}", flush=True)
            result = _evaluate(
                tokenizer=_load_variant(
                    tokenizer_path,
                    force_ignore_merges=ignore_merges,
                ),
                corpus_path=corpus_path,
                inserted_ids=_inserted_ids(info_path),
                batch_size=args.batch_size,
            )
            variants.append({
                "target": target,
                "label": label,
                "ignore_merges": ignore_merges,
                "tokenizer_json": str(tokenizer_path.resolve()),
                "tokenizer_json_sha256": sha256_file(tokenizer_path),
                "inserted_manifest": str(info_path.resolve()),
                "inserted_manifest_sha256": sha256_file(info_path),
                **result,
            })

    by_target: dict[str, dict[str, dict[str, Any]]] = {}
    for row in variants:
        by_target.setdefault(row["target"], {})[row["label"]] = row
    comparisons: list[dict[str, Any]] = []
    for target, rows in by_target.items():
        reference = rows["target_guided_true"]["tokens"]
        for label, row in rows.items():
            comparisons.append({
                "target": target,
                "label": label,
                "tokens": row["tokens"],
                "delta_tokens_vs_target_guided_true": row["tokens"] - reference,
                "delta_percent_vs_target_guided_true": (
                    (row["tokens"] / reference - 1.0) * 100.0
                ),
            })

    output = {
        "schema_version": 1,
        "runtime": {
            "python": platform.python_version(),
            "tokenizers": tokenizers.__version__,
        },
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "corpus": str(corpus_path.resolve()),
        "corpus_sha256": sha256_file(corpus_path),
        "corpus_manifest": corpus_manifest,
        "compatibility_mode": {
            "add_special_tokens": True,
            "word_definition": "maximal non-whitespace spans (regex \\\\S+)",
        },
        "variants": variants,
        "comparisons": comparisons,
    }
    write_json(root / args.output, output)
    print(json.dumps(
        {
            "output": str((root / args.output).resolve()),
            "comparisons": comparisons,
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
