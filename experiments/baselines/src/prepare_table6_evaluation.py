from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Iterable

import datasets
from datasets import load_dataset

from .io_helpers import read_json, sha256_file, write_json


WORDS = re.compile(r"\S+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recover and pin the exact text subsets used for Table 6."
    )
    parser.add_argument("--config", default="configs/table6_evaluation.json")
    parser.add_argument("--output-dir", default="data/table6_recovered_v1")
    parser.add_argument(
        "--source",
        action="append",
        help="Materialize only this source name. Repeat for multiple sources.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--no-aggregate",
        action="store_true",
        help="Do not rebuild the suite manifest after materialization.",
    )
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Only rebuild the suite manifest from per-source manifests.",
    )
    return parser.parse_args()


def canonical_line(text: str) -> str:
    return json.dumps(
        {"text": text},
        ensure_ascii=False,
        separators=(",", ":"),
    ) + "\n"


def update_text_sequence_hash(digest: Any, text: str) -> None:
    encoded = text.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "big"))
    digest.update(encoded)


def load_stream(spec: dict[str, Any], sampling: dict[str, Any]) -> Iterable[dict[str, Any]]:
    kwargs: dict[str, Any] = {
        "split": sampling["split"],
        "streaming": True,
        "revision": spec["revision"],
    }
    if "config" in spec:
        stream = load_dataset(spec["repo"], spec["config"], **kwargs)
    else:
        stream = load_dataset(spec["repo"], **kwargs)

    filter_spec = spec.get("filter")
    if filter_spec:
        field = filter_spec["field"]
        value = filter_spec["value"]
        stream = stream.filter(lambda row: row[field] == value)

    return (
        stream
        .shuffle(
            buffer_size=sampling["buffer_size"],
            seed=sampling["seed"],
        )
        .take(spec["size"])
    )


def materialize_source(
    spec: dict[str, Any],
    sampling: dict[str, Any],
    output_dir: Path,
    force: bool,
) -> dict[str, Any]:
    corpus_path = output_dir / f"{spec['name']}.jsonl.gz"
    manifest_path = output_dir / f"{spec['name']}.manifest.json"
    if corpus_path.exists() and manifest_path.exists() and not force:
        manifest = read_json(manifest_path)
        print(f"Keeping existing {corpus_path}", flush=True)
        return manifest
    if (corpus_path.exists() or manifest_path.exists()) and not force:
        raise RuntimeError(
            f"Incomplete existing output for {spec['name']}; rerun with --force"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    partial_path = corpus_path.with_suffix(corpus_path.suffix + ".part")
    text_digest = hashlib.sha256()
    rows = 0
    words = 0
    characters = 0
    utf8_bytes = 0

    try:
        with partial_path.open("wb") as raw:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw,
                compresslevel=9,
                mtime=0,
            ) as compressed:
                with io.TextIOWrapper(
                    compressed,
                    encoding="utf-8",
                    newline="\n",
                ) as destination:
                    for example in load_stream(spec, sampling):
                        text = str(example[spec["text_field"]])
                        encoded = text.encode("utf-8")
                        destination.write(canonical_line(text))
                        update_text_sequence_hash(text_digest, text)
                        rows += 1
                        words += len(WORDS.findall(text))
                        characters += len(text)
                        utf8_bytes += len(encoded)
                        if rows % 10_000 == 0:
                            print(
                                f"{spec['name']}: {rows:,} rows, {words:,} words",
                                flush=True,
                            )
        partial_path.replace(corpus_path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise

    actual_sequence_hash = text_digest.hexdigest()
    expected_sequence_hash = spec.get("expected_text_sequence_sha256")
    manifest = {
        "schema_version": 1,
        "suite": "table6-recovered-v1",
        "name": spec["name"],
        "label": spec["label"],
        "source": {
            key: spec[key]
            for key in ("repo", "config", "revision", "text_field", "filter")
            if key in spec
        },
        "sampling": sampling,
        "software": {
            "datasets": datasets.__version__,
        },
        "corpus": {
            "path": corpus_path.name,
            "sha256": sha256_file(corpus_path),
            "text_sequence_sha256": actual_sequence_hash,
            "rows": rows,
            "words": words,
            "characters": characters,
            "utf8_bytes": utf8_bytes,
        },
        "recovery_validation": {
            "expected_rows": spec["expected_rows"],
            "expected_words": spec["expected_words"],
            "expected_text_sequence_sha256": expected_sequence_hash,
            "rows_match": rows == spec["expected_rows"],
            "words_match": words == spec["expected_words"],
            "text_sequence_sha256_match": (
                None
                if expected_sequence_hash is None
                else actual_sequence_hash == expected_sequence_hash
            ),
        },
    }
    validation = manifest["recovery_validation"]
    if not validation["rows_match"] or not validation["words_match"]:
        corpus_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{spec['name']} does not match the original Table 6 denominator: "
            f"{rows:,}/{words:,} vs "
            f"{spec['expected_rows']:,}/{spec['expected_words']:,}"
        )
    if validation["text_sequence_sha256_match"] is False:
        corpus_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"{spec['name']} has the expected counts but a different text sequence"
        )
    write_json(manifest_path, manifest)
    print(f"Wrote {corpus_path} and {manifest_path}", flush=True)
    return manifest


def write_suite_manifest(
    config: dict[str, Any],
    output_dir: Path,
) -> None:
    manifests = []
    for spec in config["sources"]:
        manifest_path = output_dir / f"{spec['name']}.manifest.json"
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            expected_sequence_hash = spec.get("expected_text_sequence_sha256")
            manifest["recovery_validation"].update({
                "expected_rows": spec["expected_rows"],
                "expected_words": spec["expected_words"],
                "expected_text_sequence_sha256": expected_sequence_hash,
                "rows_match": (
                    manifest["corpus"]["rows"] == spec["expected_rows"]
                ),
                "words_match": (
                    manifest["corpus"]["words"] == spec["expected_words"]
                ),
                "text_sequence_sha256_match": (
                    None
                    if expected_sequence_hash is None
                    else (
                        manifest["corpus"]["text_sequence_sha256"]
                        == expected_sequence_hash
                    )
                ),
            })
            write_json(manifest_path, manifest)
            manifests.append(manifest)

    expected_names = {spec["name"] for spec in config["sources"]}
    observed_names = {manifest["name"] for manifest in manifests}
    missing_names = sorted(expected_names - observed_names)
    eu_labels = {"es", "fr", "it", "de"}
    eu_manifests = [
        manifest for manifest in manifests
        if manifest["label"] in eu_labels
    ]
    write_json(output_dir / "manifest.json", {
        "schema_version": 1,
        "suite": config["suite"],
        "datasets_version": config["datasets_version"],
        "original_execution": config["original_execution"],
        "complete": not missing_names,
        "missing_sources": missing_names,
        "sources": manifests,
        "eu_micro_aggregate": {
            "labels": ["es", "fr", "it", "de"],
            "rows": sum(item["corpus"]["rows"] for item in eu_manifests),
            "words": sum(item["corpus"]["words"] for item in eu_manifests),
        },
    })
    print(
        f"Wrote suite manifest with {len(manifests)}/{len(config['sources'])} sources",
        flush=True,
    )


def main() -> None:
    args = parse_args()
    config = read_json(args.config)
    output_dir = Path(args.output_dir)

    if not args.aggregate_only and datasets.__version__ != config["datasets_version"]:
        raise RuntimeError(
            "This recovered suite must be materialized with "
            f"datasets=={config['datasets_version']}; found {datasets.__version__}. "
            "Install requirements-table6.txt in a separate environment."
        )

    selected = set(args.source or [])
    known = {spec["name"] for spec in config["sources"]}
    unknown = selected - known
    if unknown:
        raise ValueError(f"Unknown sources: {sorted(unknown)}")

    if not args.aggregate_only:
        for spec in config["sources"]:
            if selected and spec["name"] not in selected:
                continue
            materialize_source(
                spec=spec,
                sampling=config["sampling"],
                output_dir=output_dir,
                force=args.force,
            )
    if not args.no_aggregate:
        write_suite_manifest(config, output_dir)


if __name__ == "__main__":
    main()
