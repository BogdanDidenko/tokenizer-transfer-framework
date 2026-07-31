from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import tokenizers
from tokenizers import Tokenizer

from .io_helpers import read_json, sha256_file, write_json
from .reachability_audit import (
    _candidate_new_operational_rows,
    _strict_statuses,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Measure how many strict-broken inserted BPE nodes become exact "
            "isolated single-ID encodings only because ignore_merges=true."
        )
    )
    parser.add_argument(
        "--artifact-root",
        default="artifacts/direct_merge_transfer",
    )
    parser.add_argument(
        "--output",
        default="reports/direct_merge_transfer/ignore_merges_rescue.json",
    )
    parser.add_argument(
        "--output-markdown",
        default="reports/direct_merge_transfer/ignore_merges_rescue.md",
    )
    return parser.parse_args()


def _exact_result(
    backend: Tokenizer,
    surface: str,
    expected_id: int,
) -> tuple[bool, bool, list[int]]:
    encoding = backend.encode(surface, add_special_tokens=False)
    actual_ids = [int(token_id) for token_id in encoding.ids]
    exact = actual_ids == [expected_id]
    roundtrip = (
        backend.decode(actual_ids, skip_special_tokens=False) == surface
    )
    return exact, roundtrip, actual_ids


def audit_target(target: str, artifact_root: Path) -> dict[str, Any]:
    tokenizer_path = artifact_root / target / "tokenizer" / "tokenizer.json"
    manifest_path = (
        artifact_root / target / "tokenizer" / "tokenizer_surgery_info.json"
    )
    info = read_json(manifest_path)
    inserted = {
        str(row["token"]): int(row["token_id"])
        for row in info["inserted_bpe_tokens"]
    }
    statuses = _strict_statuses(tokenizer_path, inserted)
    strict_broken = {
        token: token_id
        for token, token_id in inserted.items()
        if not statuses[token].passed
    }

    all_rows, all_invalid = _candidate_new_operational_rows(inserted)
    broken_rows, broken_invalid = _candidate_new_operational_rows(strict_broken)

    true_backend = Tokenizer.from_file(str(tokenizer_path))
    false_backend = Tokenizer.from_file(str(tokenizer_path))
    true_backend.model.ignore_merges = True
    false_backend.model.ignore_merges = False

    def evaluate(rows: list[dict[str, Any]]) -> dict[str, Any]:
        true_pass = 0
        false_pass = 0
        rescued = 0
        harmed = 0
        both_pass = 0
        both_fail = 0
        true_roundtrip_fail = 0
        false_roundtrip_fail = 0
        examples: list[dict[str, Any]] = []
        for row in rows:
            surface = str(row["surface"])
            expected_id = int(row["expected_id"])
            true_exact, true_roundtrip, true_ids = _exact_result(
                true_backend,
                surface,
                expected_id,
            )
            false_exact, false_roundtrip, false_ids = _exact_result(
                false_backend,
                surface,
                expected_id,
            )
            true_pass += int(true_exact)
            false_pass += int(false_exact)
            true_roundtrip_fail += int(not true_roundtrip)
            false_roundtrip_fail += int(not false_roundtrip)
            if true_exact and not false_exact:
                rescued += 1
                if len(examples) < 20:
                    examples.append({
                        "surface": surface,
                        "expected_id": expected_id,
                        "true_ids": true_ids[:20],
                        "false_ids": false_ids[:20],
                    })
            elif false_exact and not true_exact:
                harmed += 1
            elif true_exact and false_exact:
                both_pass += 1
            else:
                both_fail += 1
        checked = len(rows)
        return {
            "checked_valid_utf8_surfaces": checked,
            "ignore_merges_true_passed": true_pass,
            "ignore_merges_true_broken": checked - true_pass,
            "ignore_merges_false_passed": false_pass,
            "ignore_merges_false_broken": checked - false_pass,
            "rescued_by_true": rescued,
            "harmed_by_true": harmed,
            "both_pass": both_pass,
            "both_fail": both_fail,
            "true_roundtrip_broken": true_roundtrip_fail,
            "false_roundtrip_broken": false_roundtrip_fail,
            "rescue_fraction_of_false_failures": (
                rescued / (checked - false_pass)
                if checked != false_pass
                else 0.0
            ),
            "rescue_fraction_of_checked": (
                rescued / checked if checked else 0.0
            ),
            "examples": examples,
        }

    return {
        "target": target,
        "tokenizer_json": str(tokenizer_path.resolve()),
        "tokenizer_json_sha256": sha256_file(tokenizer_path),
        "inserted_manifest": str(manifest_path.resolve()),
        "inserted_manifest_sha256": sha256_file(manifest_path),
        "inserted_nodes": len(inserted),
        "strict_broken_inserted": len(strict_broken),
        "strict_broken_fraction": len(strict_broken) / len(inserted),
        "all_inserted_operational": {
            "decode_excluded_invalid_utf8": len(all_invalid),
            **evaluate(all_rows),
        },
        "strict_broken_subset_operational": {
            "decode_excluded_invalid_utf8": len(broken_invalid),
            **evaluate(broken_rows),
        },
    }


def _markdown(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# `ignore_merges=true` operational rescue audit",
        "",
        "Strict-broken means the inserted model-vocabulary key does not reduce "
        "to its assigned ID through the BPE model with the shortcut disabled. "
        "Operational rescue means its valid UTF-8 isolated surface encodes as "
        "that exact ID with `ignore_merges=true` but not with `false`.",
        "",
        "| Target | Inserted | Strict-broken | Valid strict-broken surfaces | "
        "Broken with `false` | Broken with `true` | Rescued by `true` | "
        "Rescue rate among `false` failures |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        subset = report["strict_broken_subset_operational"]
        lines.append(
            "| {target} | {inserted:,} | {strict_broken:,} | {checked:,} | "
            "{false_broken:,} | {true_broken:,} | {rescued:,} | {rate:.2%} |".format(
                target=report["target"],
                inserted=report["inserted_nodes"],
                strict_broken=report["strict_broken_inserted"],
                checked=subset["checked_valid_utf8_surfaces"],
                false_broken=subset["ignore_merges_false_broken"],
                true_broken=subset["ignore_merges_true_broken"],
                rescued=subset["rescued_by_true"],
                rate=subset["rescue_fraction_of_false_failures"],
            )
        )
    lines.extend([
        "",
        "Invalid UTF-8 merge nodes are excluded from the operational surface "
        "denominator and remain part of the strict model-level denominator.",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    artifact_root = root / args.artifact_root
    reports = [
        audit_target(target, artifact_root)
        for target in ("nemotron", "gpt_oss")
    ]
    output = {
        "schema_version": 1,
        "runtime": {
            "python": platform.python_version(),
            "tokenizers": tokenizers.__version__,
        },
        "definition": (
            "A valid UTF-8 isolated surface is rescued when full "
            "Tokenizer.encode emits its assigned single ID with "
            "ignore_merges=true but not with ignore_merges=false."
        ),
        "reports": reports,
    }
    write_json(root / args.output, output)
    markdown_path = root / args.output_markdown
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(_markdown(reports), encoding="utf-8")
    print(_markdown(reports))


if __name__ == "__main__":
    main()
