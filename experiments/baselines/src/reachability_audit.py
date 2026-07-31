from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import tokenizers
import transformers
from tokenizers import Tokenizer

from .io_helpers import read_json, sha256_file, write_json


EXAMPLE_LIMIT = 20


@dataclass(frozen=True)
class StrictStatus:
    passed: bool
    detail: dict[str, Any] | None = None


def _resolve_tokenizer_json(source: str | Path) -> Path:
    path = Path(source).expanduser().resolve()
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"Tokenizer JSON not found: {path}")
    return path


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _model_vocab(data: Mapping[str, Any]) -> dict[str, int]:
    vocab = data.get("model", {}).get("vocab", {})
    if not isinstance(vocab, dict):
        raise TypeError("Reachability audit currently requires a BPE dict vocabulary")
    return {str(token): int(token_id) for token, token_id in vocab.items()}


def _added_token_rows(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in data.get("added_tokens", []) or []:
        content = str(row.get("content", ""))
        token_id = row.get("id")
        if token_id is None:
            continue
        rows.append({
            "surface": content,
            "expected_id": int(token_id),
            "special": bool(row.get("special", False)),
        })
    return rows


def _strict_statuses(
    tokenizer_json: Path,
    expected: Mapping[str, int],
) -> dict[str, StrictStatus]:
    backend = Tokenizer.from_file(str(tokenizer_json))
    if not hasattr(backend.model, "ignore_merges"):
        raise TypeError("Strict backend audit requires a BPE model with ignore_merges")
    dropout = getattr(backend.model, "dropout", None)
    if dropout is not None:
        raise ValueError(
            f"Strict backend audit requires deterministic BPE dropout=None, got {dropout}"
        )
    backend.model.ignore_merges = False

    statuses: dict[str, StrictStatus] = {}
    for token, expected_id in sorted(expected.items(), key=lambda row: (row[1], row[0])):
        try:
            pieces = backend.model.tokenize(token)
            actual_ids = [int(piece.id) for piece in pieces]
            actual_tokens = [str(piece.value) for piece in pieces]
            passed = actual_ids == [int(expected_id)] and actual_tokens == [token]
            detail = None
            if not passed:
                detail = {
                    "token": token,
                    "expected_id": int(expected_id),
                    "actual_ids": actual_ids[:20],
                    "actual_tokens": actual_tokens[:20],
                    "piece_count": len(pieces),
                }
            statuses[token] = StrictStatus(passed=passed, detail=detail)
        except Exception as exc:
            statuses[token] = StrictStatus(
                passed=False,
                detail={
                    "token": token,
                    "expected_id": int(expected_id),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
    return statuses


def _strict_summary(
    *,
    scope: str,
    expected: Mapping[str, int],
    statuses: Mapping[str, StrictStatus],
    candidate_vocab: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    examples: list[dict[str, Any]] = []
    missing = 0
    vocab_id_mismatches = 0
    broken = 0
    for token, expected_id in sorted(expected.items(), key=lambda row: (row[1], row[0])):
        if token not in statuses:
            missing += 1
            if len(examples) < EXAMPLE_LIMIT:
                examples.append({
                    "token": token,
                    "expected_id": int(expected_id),
                    "reason": "not_checked",
                })
            continue
        if candidate_vocab is not None and candidate_vocab.get(token) != int(expected_id):
            vocab_id_mismatches += 1
        status = statuses[token]
        if not status.passed:
            broken += 1
            if len(examples) < EXAMPLE_LIMIT and status.detail is not None:
                examples.append(status.detail)

    requested = len(expected)
    checked = requested - missing
    return {
        "available": True,
        "scope": scope,
        "protocol": (
            "tokenizers.Tokenizer.model.tokenize(model_vocab_key) with "
            "BPE ignore_merges forced to false"
        ),
        "denominator": requested,
        "requested": requested,
        "checked": checked,
        "excluded": missing,
        "vocab_id_mismatches": vocab_id_mismatches,
        "passed": checked - broken,
        "broken": broken,
        "ok": missing == 0 and vocab_id_mismatches == 0 and broken == 0,
        "examples": examples,
    }


def _unavailable(scope: str, reason: str) -> dict[str, Any]:
    return {
        "available": False,
        "scope": scope,
        "reason": reason,
        "denominator": None,
        "checked": 0,
        "excluded": None,
        "broken": None,
        "ok": None,
        "examples": [],
    }


def _operational_summary(
    *,
    tokenizer_json: Path,
    rows: Iterable[Mapping[str, Any]],
    scope: str,
    force_ignore_merges: bool | None,
) -> dict[str, Any]:
    backend = Tokenizer.from_file(str(tokenizer_json))
    if force_ignore_merges is not None:
        if not hasattr(backend.model, "ignore_merges"):
            raise TypeError(
                "Operational ignore_merges ablation requires a BPE model "
                "with ignore_merges"
            )
        backend.model.ignore_merges = force_ignore_merges

    materialized = list(rows)
    broken = 0
    roundtrip_broken = 0
    excluded = 0
    examples: list[dict[str, Any]] = []
    for row in materialized:
        surface = str(row["surface"])
        expected_id = int(row["expected_id"])
        if not surface:
            excluded += 1
            if len(examples) < EXAMPLE_LIMIT:
                examples.append({
                    "surface": surface,
                    "expected_id": expected_id,
                    "reason": "empty_surface",
                })
            continue
        try:
            encoding = backend.encode(surface, add_special_tokens=False)
            actual_ids = [int(token_id) for token_id in encoding.ids]
            exact = actual_ids == [expected_id]
            decoded = backend.decode(actual_ids, skip_special_tokens=False)
            roundtrip = decoded == surface
            if not exact:
                broken += 1
            if not roundtrip:
                roundtrip_broken += 1
            if (not exact or not roundtrip) and len(examples) < EXAMPLE_LIMIT:
                examples.append({
                    "surface": surface,
                    "expected_id": expected_id,
                    "actual_ids": actual_ids[:20],
                    "actual_tokens": list(encoding.tokens)[:20],
                    "decoded": decoded,
                    "exact_single_id": exact,
                    "roundtrip": roundtrip,
                })
        except Exception as exc:
            broken += 1
            roundtrip_broken += 1
            if len(examples) < EXAMPLE_LIMIT:
                examples.append({
                    "surface": surface,
                    "expected_id": expected_id,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                })

    requested = len(materialized)
    checked = requested - excluded
    return {
        "available": True,
        "scope": scope,
        "protocol": (
            "full tokenizers.Tokenizer.encode(raw_surface, "
            "add_special_tokens=false)"
        ),
        "ignore_merges": bool(getattr(backend.model, "ignore_merges", False)),
        "denominator": requested,
        "requested": requested,
        "checked": checked,
        "excluded": excluded,
        "passed": checked - broken,
        "broken": broken,
        "roundtrip_broken": roundtrip_broken,
        "ok": excluded == 0 and broken == 0 and roundtrip_broken == 0,
        "examples": examples,
    }


def _byte_decoder() -> dict[str, int]:
    byte_values = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    unicode_values = list(byte_values)
    offset = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            unicode_values.append(256 + offset)
            offset += 1
    return {
        chr(unicode_value): byte_value
        for byte_value, unicode_value in zip(byte_values, unicode_values)
    }


BYTE_DECODER = _byte_decoder()


def _decode_byte_level_key(token: str) -> str:
    raw = bytes(BYTE_DECODER[character] for character in token)
    return raw.decode("utf-8")


def _candidate_new_operational_rows(
    candidate_new: Mapping[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for token, token_id in sorted(
        candidate_new.items(), key=lambda row: (row[1], row[0])
    ):
        try:
            surface = _decode_byte_level_key(token)
        except (KeyError, UnicodeDecodeError) as exc:
            invalid.append({
                "token": token,
                "token_id": int(token_id),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })
            continue
        rows.append({
            "surface": surface,
            "expected_id": int(token_id),
            "model_token": token,
        })
    return rows, invalid


def _with_decode_exclusions(
    summary: dict[str, Any],
    invalid: list[dict[str, Any]],
    requested: int,
) -> dict[str, Any]:
    summary = dict(summary)
    summary["denominator"] = requested
    summary["requested"] = requested
    summary["decode_excluded"] = len(invalid)
    summary["excluded"] = int(summary["excluded"]) + len(invalid)
    summary["ok"] = bool(summary["ok"]) and not invalid
    room = max(0, EXAMPLE_LIMIT - len(summary["examples"]))
    if room:
        summary["examples"].extend(invalid[:room])
    return summary


def _surgery_rows(
    surgery_info_path: Path,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    info = read_json(surgery_info_path)
    inserted: dict[str, int] = {}
    for row in info.get("inserted_bpe_tokens", []):
        token = str(row["token"])
        token_id = int(row["token_id"])
        previous = inserted.get(token)
        if previous is not None and previous != token_id:
            raise ValueError(f"Conflicting inserted IDs for {token!r}")
        inserted[token] = token_id

    donor_rows: list[dict[str, Any]] = []
    for row in info.get("replacements", []):
        model_token = str(row["model_token"])
        token_id = int(row["new_token_id"])
        previous = inserted.get(model_token)
        if previous is not None and previous != token_id:
            raise ValueError(f"Conflicting donor IDs for {model_token!r}")
        inserted[model_token] = token_id
        donor_rows.append({
            "surface": str(row["raw_text"]),
            "expected_id": token_id,
            "model_token": model_token,
        })
    return inserted, donor_rows


def audit_tokenizer(
    *,
    label: str,
    target: str,
    method: str,
    tokenizer_source: str | Path,
    base_source: str | Path,
    surgery_info: str | Path | None = None,
    audit_candidate_new_operational: bool = False,
    base_statuses: Mapping[str, StrictStatus] | None = None,
) -> tuple[dict[str, Any], dict[str, StrictStatus]]:
    tokenizer_json = _resolve_tokenizer_json(tokenizer_source)
    base_json = _resolve_tokenizer_json(base_source)
    data = _load_json(tokenizer_json)
    base_data = _load_json(base_json)
    vocab = _model_vocab(data)
    base_vocab = _model_vocab(base_data)
    added_rows = _added_token_rows(data)
    added_contents = {row["surface"] for row in added_rows}
    base_added_contents = {
        row["surface"] for row in _added_token_rows(base_data)
    }
    strict_vocab = {
        token: token_id
        for token, token_id in vocab.items()
        if token not in added_contents
    }
    strict_base_vocab = {
        token: token_id
        for token, token_id in base_vocab.items()
        if token not in base_added_contents
    }
    if base_statuses is None:
        base_statuses = _strict_statuses(base_json, strict_base_vocab)
    candidate_statuses = _strict_statuses(tokenizer_json, strict_vocab)

    candidate_new = {
        token: token_id
        for token, token_id in strict_vocab.items()
        if token not in base_vocab
    }
    retained_same_id = {
        token: token_id
        for token, token_id in strict_vocab.items()
        if strict_base_vocab.get(token) == token_id
    }
    newly_broken = [
        token
        for token in retained_same_id
        if base_statuses[token].passed and not candidate_statuses[token].passed
    ]
    newly_repaired = [
        token
        for token in retained_same_id
        if not base_statuses[token].passed and candidate_statuses[token].passed
    ]

    surgery_path = Path(surgery_info).resolve() if surgery_info else None
    if surgery_path is None:
        automatic = tokenizer_json.parent / "tokenizer_surgery_info.json"
        surgery_path = automatic if automatic.is_file() else None

    if surgery_path is not None:
        inserted, donor_rows = _surgery_rows(surgery_path)
        strict_inserted = _strict_summary(
            scope="inserted BPE nodes recorded by tokenizer_surgery_info.json",
            expected=inserted,
            statuses=candidate_statuses,
            candidate_vocab=vocab,
        )
        operational_default = _operational_summary(
            tokenizer_json=tokenizer_json,
            rows=donor_rows,
            scope="donor replacement raw surfaces",
            force_ignore_merges=None,
        )
        operational_false = _operational_summary(
            tokenizer_json=tokenizer_json,
            rows=donor_rows,
            scope="donor replacement raw surfaces",
            force_ignore_merges=False,
        )
    else:
        strict_inserted = _unavailable(
            "inserted BPE nodes",
            "No tokenizer_surgery_info.json manifest is available",
        )
        operational_default = _unavailable(
            "donor replacement raw surfaces",
            "No tokenizer_surgery_info.json manifest is available",
        )
        operational_false = _unavailable(
            "donor replacement raw surfaces",
            "No tokenizer_surgery_info.json manifest is available",
        )

    if audit_candidate_new_operational:
        new_rows, invalid = _candidate_new_operational_rows(candidate_new)
        candidate_new_default = _with_decode_exclusions(
            _operational_summary(
                tokenizer_json=tokenizer_json,
                rows=new_rows,
                scope=(
                    "candidate-new model-vocabulary keys that decode as valid UTF-8"
                ),
                force_ignore_merges=None,
            ),
            invalid,
            len(candidate_new),
        )
        candidate_new_false = _with_decode_exclusions(
            _operational_summary(
                tokenizer_json=tokenizer_json,
                rows=new_rows,
                scope=(
                    "candidate-new model-vocabulary keys that decode as valid UTF-8"
                ),
                force_ignore_merges=False,
            ),
            invalid,
            len(candidate_new),
        )
    else:
        candidate_new_default = _unavailable(
            "candidate-new decodable model-vocabulary keys",
            "Disabled for this candidate; enable audit_candidate_new_operational",
        )
        candidate_new_false = _unavailable(
            "candidate-new decodable model-vocabulary keys",
            "Disabled for this candidate; enable audit_candidate_new_operational",
        )

    model_config = data.get("model", {})
    report = {
        "schema_version": 1,
        "label": label,
        "target": target,
        "method": method,
        "tokenizer_source": str(Path(tokenizer_source).resolve()),
        "tokenizer_json": str(tokenizer_json),
        "tokenizer_sha256": sha256_file(tokenizer_json),
        "base_source": str(Path(base_source).resolve()),
        "base_tokenizer_json": str(base_json),
        "base_tokenizer_sha256": sha256_file(base_json),
        "surgery_info": str(surgery_path) if surgery_path is not None else None,
        "runtime": {
            "python": platform.python_version(),
            "tokenizers": tokenizers.__version__,
            "transformers": transformers.__version__,
        },
        "model": {
            "type": model_config.get("type"),
            "default_ignore_merges": bool(model_config.get("ignore_merges", False)),
            "dropout": model_config.get("dropout"),
            "model_vocab_entries": len(vocab),
            "added_token_rows": len(added_rows),
            "added_token_contents_in_model_vocab": sum(
                row["surface"] in vocab for row in added_rows
            ),
            "added_token_contents_outside_model_vocab": sum(
                row["surface"] not in vocab for row in added_rows
            ),
        },
        "definitions": {
            "strict_merge_reachability": (
                "A model-vocabulary key reduces to exactly its own expected ID "
                "through the BPE model with ignore_merges=false. The "
                "pre-tokenizer and added-token matcher are bypassed."
            ),
            "operational_isolated_reachability": (
                "The full tokenizer pipeline encodes the isolated raw surface "
                "as exactly its expected ID."
            ),
        },
        "scopes": {
            "strict_backend_full_model_vocab_excluding_added": _strict_summary(
                scope="entire candidate model vocabulary excluding added-token contents",
                expected=strict_vocab,
                statuses=candidate_statuses,
                candidate_vocab=vocab,
            ),
            "strict_backend_candidate_new_model_vocab": _strict_summary(
                scope="candidate model-vocabulary keys absent from the base model vocabulary",
                expected=candidate_new,
                statuses=candidate_statuses,
                candidate_vocab=vocab,
            ),
            "strict_backend_inserted_nodes": strict_inserted,
            "strict_backend_retained_same_id_model_vocab": {
                **_strict_summary(
                    scope=(
                        "candidate/base model-vocabulary overlap with identical IDs, "
                        "excluding added-token contents"
                    ),
                    expected=retained_same_id,
                    statuses=candidate_statuses,
                    candidate_vocab=vocab,
                ),
                "base_broken": sum(
                    not base_statuses[token].passed for token in retained_same_id
                ),
                "newly_broken": len(newly_broken),
                "newly_broken_examples": [
                    candidate_statuses[token].detail for token in newly_broken[:EXAMPLE_LIMIT]
                ],
                "newly_repaired": len(newly_repaired),
                "newly_repaired_examples": [
                    base_statuses[token].detail for token in newly_repaired[:EXAMPLE_LIMIT]
                ],
            },
            "operational_default_donor_surfaces": operational_default,
            "operational_ignore_merges_false_donor_surfaces": operational_false,
            "operational_default_candidate_new_decodable_keys": candidate_new_default,
            "operational_ignore_merges_false_candidate_new_decodable_keys": (
                candidate_new_false
            ),
            "operational_added_tokens": _operational_summary(
                tokenizer_json=tokenizer_json,
                rows=added_rows,
                scope="tokenizer.json added-token rows",
                force_ignore_merges=None,
            ),
        },
    }
    return report, dict(base_statuses)


def _summary_markdown(reports: list[dict[str, Any]]) -> str:
    lines = [
        "# Reachability audit",
        "",
        "All strict measurements call the pinned Rust `tokenizers` BPE backend "
        "with `ignore_merges=false`. Operational measurements call the full "
        "`Tokenizer.encode()` pipeline. Added-token contents are excluded from "
        "the strict model-vocabulary denominator and audited separately.",
        "",
        "| Target | Candidate | Strict full | Strict inserted | Newly broken retained | Donor default | Donor strict-mode | New-key default | New-key strict-mode |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for report in reports:
        if not report.get("available", True):
            lines.append(
                f"| {report['target']} | {report['label']} | unsupported | "
                "unsupported | unsupported | unsupported | unsupported | "
                "unsupported | unsupported |"
            )
            continue
        scopes = report["scopes"]

        def broken(name: str) -> str:
            scope = scopes[name]
            if not scope["available"]:
                return "—"
            value = f"{scope['broken']}/{scope['checked']}"
            if scope["excluded"]:
                value += f" (+{scope['excluded']} excl.)"
            return value

        retained = scopes["strict_backend_retained_same_id_model_vocab"]
        lines.append(
            f"| {report['target']} | {report['label']} | "
            f"{broken('strict_backend_full_model_vocab_excluding_added')} | "
            f"{broken('strict_backend_inserted_nodes')} | "
            f"{retained['newly_broken']}/{retained['denominator']} | "
            f"{broken('operational_default_donor_surfaces')} | "
            f"{broken('operational_ignore_merges_false_donor_surfaces')} | "
            f"{broken('operational_default_candidate_new_decodable_keys')} | "
            f"{broken('operational_ignore_merges_false_candidate_new_decodable_keys')} |"
        )
    lines.extend([
        "",
        "Cells report broken/checked; any exclusions are shown explicitly. "
        "`Strict full` means all BPE model-vocabulary entries except contents "
        "registered as added tokens. `Strict inserted` is available only when "
        "the exact surgery manifest is present. `Newly broken retained` counts "
        "same-token/same-ID rows that were strict-reachable in the base but not "
        "in the candidate. `New-key` operational columns are optional "
        "diagnostics for configs that explicitly request them; invalid UTF-8 "
        "model keys are reported as exclusions in the JSON.",
        "",
    ])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokenizer-config",
        default="configs/table6_tokenizers_final.json",
    )
    parser.add_argument("--input-lock", default="artifacts/inputs_lock.json")
    parser.add_argument(
        "--output",
        default="reports/reachability_audit_v1/report.json",
    )
    parser.add_argument(
        "--output-markdown",
        default="reports/reachability_audit_v1/summary.md",
    )
    parser.add_argument(
        "--labels",
        nargs="*",
        help="Optional exact tokenizer labels to audit",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_json(args.tokenizer_config)
    lock = read_json(args.input_lock)
    selected_labels = set(args.labels or [])
    reports: list[dict[str, Any]] = []
    base_cache: dict[str, dict[str, StrictStatus]] = {}

    for candidate in config["tokenizers"]:
        label = str(candidate["label"])
        if selected_labels and label not in selected_labels:
            continue
        target = str(candidate["target"])
        if candidate.get("runtime_adapter"):
            reports.append({
                "schema_version": 1,
                "label": label,
                "target": target,
                "method": str(candidate["method"]),
                "available": False,
                "reason": (
                    "This candidate is a runtime adapter, not a standalone "
                    "tokenizer artifact; it requires an adapter-specific audit."
                ),
            })
            continue

        source = Path(str(candidate["source"])).expanduser()
        if not source.is_absolute():
            source = Path.cwd() / source
        base_source = Path(lock["targets"][target]["resolved_base_dir"])
        report, cached = audit_tokenizer(
            label=label,
            target=target,
            method=str(candidate["method"]),
            tokenizer_source=source,
            base_source=base_source,
            audit_candidate_new_operational=(
                str(candidate["method"]) == "Submitted artifact"
            ),
            base_statuses=base_cache.get(target),
        )
        base_cache[target] = cached
        reports.append(report)

    output = {
        "schema_version": 1,
        "tokenizer_config": str(Path(args.tokenizer_config).resolve()),
        "tokenizer_config_sha256": sha256_file(args.tokenizer_config),
        "input_lock": str(Path(args.input_lock).resolve()),
        "input_lock_sha256": sha256_file(args.input_lock),
        "runtime": {
            "python": platform.python_version(),
            "tokenizers": tokenizers.__version__,
            "transformers": transformers.__version__,
        },
        "reports": reports,
    }
    write_json(args.output, output)
    markdown = _summary_markdown(reports)
    markdown_path = Path(args.output_markdown)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown, encoding="utf-8")
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "output_markdown": str(markdown_path.resolve()),
        "audited": [report["label"] for report in reports],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
