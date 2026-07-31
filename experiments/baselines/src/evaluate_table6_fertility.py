from __future__ import annotations

import argparse
import gzip
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import tokenizers
import transformers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from .adaptbpe_runtime import AdaptBPERuntimeTokenizer
from .io_helpers import read_json, sha256_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream the pinned evaluation corpora through one or more "
            "tokenizers. Each tokenizer gets a resumable result file."
        )
    )
    parser.add_argument(
        "--manifest",
        default="data/table6_recovered_v1/manifest.json",
    )
    parser.add_argument(
        "--tokenizer-config",
        default="configs/table6_tokenizers_final.json",
    )
    parser.add_argument(
        "--label",
        action="append",
        help="Evaluate only this tokenizer label; repeat to select several.",
    )
    parser.add_argument(
        "--output-dir",
        default="reports/table6_final/results",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Discard completed rows instead of resuming them.",
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help=(
            "Run with tokenizer-library versions that do not match the "
            "pinned evaluation runtime. This breaks strict comparability."
        ),
    )
    return parser.parse_args()


def _resolve_source(source: str, experiment_root: Path) -> str:
    path = Path(source).expanduser()
    if path.is_absolute():
        return str(path)
    local_path = experiment_root / path
    if local_path.exists():
        return str(local_path.resolve())
    return source


def _batches(rows: Iterable[str], batch_size: int) -> Iterable[list[str]]:
    batch: list[str] = []
    for text in rows:
        batch.append(text)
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
                raise KeyError(f"{path}:{line_number} has no 'text' field")
            yield str(row["text"])


def _atomic_write(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    os.replace(temporary, path)


def _load_existing(path: Path, overwrite: bool) -> dict[str, Any] | None:
    if overwrite or not path.exists():
        return None
    value = read_json(path)
    if value.get("complete"):
        return value
    return value


def _load_tokenizer(
    resolved_source: str,
    source_path: Path,
    candidate: dict[str, Any],
    experiment_root: Path,
) -> Any:
    if candidate.get("runtime_adapter") == "adaptbpe":
        spec = Path(str(candidate["adapter_spec"])).expanduser()
        if not spec.is_absolute():
            spec = experiment_root / spec
        if not spec.exists():
            raise FileNotFoundError(spec)
        return AdaptBPERuntimeTokenizer(resolved_source, spec)
    common = {
        "use_fast": True,
        "trust_remote_code": True,
        "local_files_only": source_path.is_absolute(),
    }
    config_path = source_path / "tokenizer_config.json"
    if config_path.exists():
        tokenizer_config = read_json(config_path)
        if tokenizer_config.get("tokenizer_class") == "TokenizersBackend":
            # Transformers 5 writes this generic class name. It does not exist
            # in the pinned 4.57.3 evaluation runtime, but the serialized fast
            # tokenizer and its special-token metadata are fully compatible.
            return PreTrainedTokenizerFast.from_pretrained(
                resolved_source,
                **common,
            )
    return AutoTokenizer.from_pretrained(resolved_source, **common)


def _new_report(
    candidate: dict[str, Any],
    resolved_source: str,
    manifest_path: Path,
    tokenizer_config_path: Path,
    batch_size: int,
    artifact_pins: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "complete": False,
        "suite": "table6-recovered-v1",
        "manifest": str(manifest_path.resolve()),
        "tokenizer_config": str(tokenizer_config_path.resolve()),
        "tokenizer": candidate["label"],
        "target": candidate["target"],
        "method": candidate["method"],
        "source": candidate["source"],
        "runtime_adapter": candidate.get("runtime_adapter"),
        "adapter_spec": candidate.get("adapter_spec"),
        "resolved_source": resolved_source,
        "artifact_pins": artifact_pins,
        "compatibility_mode": {
            "add_special_tokens": True,
            "word_definition": "maximal non-whitespace spans (regex \\\\S+)",
            "aggregation": (
                "EN separate; EU is the micro-aggregate of ES/FR/IT/DE"
            ),
        },
        "batch_size": batch_size,
        "software": {
            "python": platform.python_version(),
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
        },
        "rows": [],
    }


def _artifact_pins(
    *,
    source_path: Path,
    candidate: dict[str, Any],
    experiment_root: Path,
    manifest_path: Path,
    tokenizer_config_path: Path,
) -> dict[str, Any]:
    tokenizer_json = (
        source_path / "tokenizer.json"
        if source_path.is_dir()
        else source_path
    )
    if not tokenizer_json.is_file():
        raise FileNotFoundError(
            f"Cannot pin tokenizer serialization for {candidate['label']}: "
            f"{tokenizer_json}"
        )
    pins: dict[str, Any] = {
        "evaluation_manifest": {
            "path": str(manifest_path.resolve()),
            "sha256": sha256_file(manifest_path),
        },
        "tokenizer_config": {
            "path": str(tokenizer_config_path.resolve()),
            "sha256": sha256_file(tokenizer_config_path),
        },
        "tokenizer_json": {
            "path": str(tokenizer_json.resolve()),
            "sha256": sha256_file(tokenizer_json),
        },
    }
    adapter_spec = candidate.get("adapter_spec")
    if adapter_spec:
        adapter_path = Path(str(adapter_spec)).expanduser()
        if not adapter_path.is_absolute():
            adapter_path = experiment_root / adapter_path
        if not adapter_path.is_file():
            raise FileNotFoundError(adapter_path)
        pins["adapter_spec"] = {
            "path": str(adapter_path.resolve()),
            "sha256": sha256_file(adapter_path),
        }
    return pins


def _evaluate_source(
    tokenizer: Any,
    source: dict[str, Any],
    corpus_root: Path,
    batch_size: int,
    label: str,
) -> dict[str, Any]:
    corpus = source["corpus"]
    path = corpus_root / corpus["path"]
    start = time.perf_counter()
    token_count = 0
    row_count = 0
    character_count = 0
    byte_count = 0

    for batch_number, batch in enumerate(
        _batches(_texts(path), batch_size),
        start=1,
    ):
        encoded = tokenizer(
            batch,
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )
        token_count += sum(len(ids) for ids in encoded["input_ids"])
        row_count += len(batch)
        character_count += sum(len(text) for text in batch)
        byte_count += sum(len(text.encode("utf-8")) for text in batch)
        if batch_number % max(1, 10_000 // batch_size) == 0:
            print(
                f"[{label}] {source['label']}: {row_count:,}/"
                f"{int(corpus['rows']):,} rows",
                flush=True,
            )

    observed = {
        "rows": row_count,
        "characters": character_count,
        "utf8_bytes": byte_count,
    }
    expected = {
        "rows": int(corpus["rows"]),
        "characters": int(corpus["characters"]),
        "utf8_bytes": int(corpus["utf8_bytes"]),
    }
    if observed != expected:
        raise RuntimeError(
            f"Recovered corpus invariant failed for {source['label']}: "
            f"observed={observed}, expected={expected}"
        )

    words = int(corpus["words"])
    seconds = time.perf_counter() - start
    return {
        "language": source["label"],
        "corpus_name": source["name"],
        "corpus_path": str(path.resolve()),
        "corpus_sha256": corpus["sha256"],
        "sentences": row_count,
        "words": words,
        "characters": character_count,
        "utf8_bytes": byte_count,
        "tokens": token_count,
        "fertility_tokens_per_whitespace_word": token_count / words,
        "characters_per_token": character_count / token_count,
        "utf8_bytes_per_token": byte_count / token_count,
        "tokenization_seconds": seconds,
    }


def _check_legacy_counts(
    report: dict[str, Any],
    candidate: dict[str, Any],
) -> dict[str, Any] | None:
    expected = candidate.get("legacy_expected_tokens")
    if expected is None:
        return None
    observed = {row["language"]: row["tokens"] for row in report["rows"]}
    differences = {
        language: int(observed.get(language, -1)) - int(token_count)
        for language, token_count in expected.items()
    }
    return {
        "expected_tokens": expected,
        "observed_minus_expected": differences,
        "exact_match": all(value == 0 for value in differences.values()),
    }


def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")

    manifest_path = Path(args.manifest)
    tokenizer_config_path = Path(args.tokenizer_config)
    manifest = read_json(manifest_path)
    if not manifest.get("complete"):
        raise RuntimeError(f"Recovered suite is incomplete: {manifest_path}")
    config = read_json(tokenizer_config_path)
    expected_runtime = config["runtime"]
    observed_runtime = {
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
    }
    expected_versions = {
        "transformers": str(expected_runtime["transformers"]),
        "tokenizers": str(expected_runtime["tokenizers"]),
    }
    if (
        observed_runtime != expected_versions
        and not args.allow_version_mismatch
    ):
        raise RuntimeError(
            "Tokenizer runtime mismatch. Strict Table 6 reproduction requires "
            f"{expected_versions}, observed {observed_runtime}. Install "
            "requirements-table6-evaluation.txt or explicitly pass "
            "--allow-version-mismatch for a non-comparable diagnostic run."
        )
    candidates = config["tokenizers"]
    if args.label:
        selected = set(args.label)
        candidates = [
            candidate
            for candidate in candidates
            if candidate["label"] in selected
        ]
        missing = selected - {candidate["label"] for candidate in candidates}
        if missing:
            raise ValueError(f"Unknown tokenizer labels: {sorted(missing)}")

    experiment_root = tokenizer_config_path.resolve().parent.parent
    corpus_root = manifest_path.resolve().parent
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for candidate in candidates:
        label = str(candidate["label"])
        output_path = output_dir / f"{label}.json"
        existing = _load_existing(output_path, args.overwrite)

        resolved_source = _resolve_source(
            str(candidate["source"]),
            experiment_root,
        )
        source_path = Path(resolved_source)
        if source_path.is_absolute() and not source_path.exists():
            raise FileNotFoundError(source_path)
        artifact_pins = _artifact_pins(
            source_path=source_path,
            candidate=candidate,
            experiment_root=experiment_root,
            manifest_path=manifest_path,
            tokenizer_config_path=tokenizer_config_path,
        )
        if existing is not None and existing.get("complete"):
            recorded_pins = existing.get("artifact_pins")
            if recorded_pins is not None and recorded_pins != artifact_pins:
                raise RuntimeError(
                    f"[{label}] completed result artifact pins do not match "
                    "the current tokenizer/config. Pass --overwrite only "
                    "after confirming that a full reevaluation is intended."
                )
            if recorded_pins is None:
                existing["artifact_pins"] = artifact_pins
                _atomic_write(output_path, existing)
                print(
                    f"[{label}] complete; added immutable artifact pins",
                    flush=True,
                )
            else:
                print(
                    f"[{label}] complete; artifact pins verified",
                    flush=True,
                )
            continue
        print(f"[{label}] loading {resolved_source}", flush=True)
        tokenizer = _load_tokenizer(
            resolved_source,
            source_path,
            candidate,
            experiment_root,
        )

        report = existing or _new_report(
            candidate,
            resolved_source,
            manifest_path,
            tokenizer_config_path,
            args.batch_size,
            artifact_pins,
        )
        completed_languages = {
            str(row["language"]) for row in report.get("rows", [])
        }
        tokenizer_start = time.perf_counter()
        for source in manifest["sources"]:
            language = str(source["label"])
            if language in completed_languages:
                print(f"[{label}] {language}: checkpoint exists", flush=True)
                continue
            print(f"[{label}] {language}: starting", flush=True)
            row = _evaluate_source(
                tokenizer,
                source,
                corpus_root,
                args.batch_size,
                label,
            )
            report["rows"].append(row)
            report["total_tokenization_seconds"] = sum(
                float(item["tokenization_seconds"]) for item in report["rows"]
            )
            _atomic_write(output_path, report)
            print(
                f"[{label}] {language}: {row['tokens']:,} tokens, "
                f"{row['fertility_tokens_per_whitespace_word']:.6f} fertility",
                flush=True,
            )

        report["legacy_count_validation"] = _check_legacy_counts(
            report,
            candidate,
        )
        report["complete"] = (
            len(report["rows"]) == len(manifest["sources"])
        )
        report["wall_seconds_this_invocation"] = (
            time.perf_counter() - tokenizer_start
        )
        _atomic_write(output_path, report)
        if not report["complete"]:
            raise RuntimeError(f"Incomplete tokenizer report: {label}")
        legacy = report["legacy_count_validation"]
        if legacy is not None and not legacy["exact_match"]:
            print(
                f"[{label}] WARNING: legacy Table 6 counts do not match: "
                f"{legacy['observed_minus_expected']}",
                file=sys.stderr,
                flush=True,
            )
        print(f"[{label}] complete: {output_path}", flush=True)


if __name__ == "__main__":
    main()
