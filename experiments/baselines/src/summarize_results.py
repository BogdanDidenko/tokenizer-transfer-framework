from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .io_helpers import read_json, write_json


LANGUAGES = ["uk", "en", "es", "fr", "it", "de", "ru", "bg", "be", "crh"]
EU_LANGUAGES = ["en", "es", "fr", "it", "de"]
NEIGHBOR_CYRILLIC = ["ru", "bg", "be"]

METHODS = {
    "nemotron": [
        ("nemotron_base", "Base", None, "none"),
        (
            "nemotron_paper",
            "Submitted artifact",
            "reports/paper_artifact_id_audit.json",
            "none",
        ),
        (
            "nemotron_global",
            "Global last-ID",
            "artifacts/global_donor_id/nemotron/global_last_id/report.json",
            "none",
        ),
        (
            "nemotron_reset_global",
            "Target reset + global last-ID",
            (
                "artifacts/global_donor_id/nemotron/"
                "cyrillic_reset_plus_global_last_id/report.json"
            ),
            "none",
        ),
        (
            "nemotron_script_aware",
            "Controlled script-aware",
            (
                "artifacts/global_donor_id/nemotron/"
                "script_aware_target_reset/report.json"
            ),
            "none",
        ),
        (
            "nemotron_purason_last",
            "Purason leaf-last-ID",
            "artifacts/purason/nemotron/leaf_last_id/report.json",
            "pilot",
        ),
        (
            "nemotron_purason_frequency",
            "Purason leaf-frequency",
            "artifacts/purason/nemotron/leaf_frequency/report.json",
            "production",
        ),
        (
            "nemotron_retrained",
            "Same-size BPE (UK-only)",
            "artifacts/retrained/nemotron/report.json",
            "production",
        ),
        (
            "nemotron_retrained_multilingual",
            "Same-size BPE (UK50/EU50)",
            "artifacts/retrained_multilingual/nemotron/report.json",
            "production_multilingual",
        ),
    ],
    "gpt_oss": [
        ("gpt_base", "Base", None, "none"),
        (
            "gpt_paper",
            "Submitted artifact",
            "reports/paper_artifact_id_audit.json",
            "none",
        ),
        (
            "gpt_global",
            "Global last-ID",
            "artifacts/global_donor_id/gpt_oss/global_last_id/report.json",
            "none",
        ),
        (
            "gpt_reset_global",
            "Target reset + global last-ID",
            (
                "artifacts/global_donor_id/gpt_oss/"
                "cyrillic_reset_plus_global_last_id/report.json"
            ),
            "none",
        ),
        (
            "gpt_script_aware",
            "Controlled script-aware",
            (
                "artifacts/global_donor_id/gpt_oss/"
                "script_aware_target_reset/report.json"
            ),
            "none",
        ),
        (
            "gpt_purason_last",
            "Purason leaf-last-ID",
            "artifacts/purason/gpt_oss/leaf_last_id/report.json",
            "pilot",
        ),
        (
            "gpt_purason_frequency",
            "Purason leaf-frequency",
            "artifacts/purason/gpt_oss/leaf_frequency/report.json",
            "production",
        ),
        (
            "gpt_retrained",
            "Same-size BPE (UK-only)",
            "artifacts/retrained/gpt_oss/report.json",
            "production",
        ),
        (
            "gpt_retrained_multilingual",
            "Same-size BPE (UK50/EU50)",
            "artifacts/retrained_multilingual/gpt_oss/report.json",
            "production_multilingual",
        ),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fertility",
        default="reports/fertility_all_baselines.json",
    )
    parser.add_argument(
        "--reachability-audit",
        default="reports/reachability_audit_v1/report.json",
    )
    parser.add_argument("--output-json", default="reports/baseline_summary.json")
    parser.add_argument("--output-csv", default="reports/baseline_summary.csv")
    parser.add_argument("--output-markdown", default="reports/baseline_summary.md")
    return parser.parse_args()


def _percent_delta(value: float, base: float) -> float:
    return 100.0 * (value / base - 1.0)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _normalized_source(source: str) -> str:
    path = Path(source).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return str(path.resolve())


def _report_metrics(
    target: str,
    label: str,
    report_path: str | None,
    reachability_report: dict[str, Any] | None,
) -> dict[str, Any]:
    reachability_metrics = {
        "strict_full_model_vocab_broken": None,
        "strict_full_model_vocab_denominator": None,
        "strict_inserted_nodes_broken": None,
        "strict_inserted_nodes_denominator": None,
        "newly_broken_retained_same_id_rows": None,
        "operational_donor_default_broken": None,
        "operational_donor_default_denominator": None,
        "operational_donor_ignore_merges_false_broken": None,
        "operational_donor_ignore_merges_false_denominator": None,
    }
    if reachability_report is not None and reachability_report.get("available", True):
        scopes = reachability_report["scopes"]

        def add_scope(
            scope_name: str,
            broken_key: str,
            denominator_key: str,
        ) -> None:
            scope = scopes[scope_name]
            if scope["available"]:
                reachability_metrics[broken_key] = int(scope["broken"])
                reachability_metrics[denominator_key] = int(scope["denominator"])

        add_scope(
            "strict_backend_full_model_vocab_excluding_added",
            "strict_full_model_vocab_broken",
            "strict_full_model_vocab_denominator",
        )
        add_scope(
            "strict_backend_inserted_nodes",
            "strict_inserted_nodes_broken",
            "strict_inserted_nodes_denominator",
        )
        add_scope(
            "operational_default_donor_surfaces",
            "operational_donor_default_broken",
            "operational_donor_default_denominator",
        )
        add_scope(
            "operational_ignore_merges_false_donor_surfaces",
            "operational_donor_ignore_merges_false_broken",
            "operational_donor_ignore_merges_false_denominator",
        )
        retained = scopes["strict_backend_retained_same_id_model_vocab"]
        reachability_metrics["newly_broken_retained_same_id_rows"] = int(
            retained["newly_broken"]
        )

    if report_path is None:
        return {
            "same_token_same_id_percent": 100.0,
            "raw_token_overlap_percent": 100.0,
            "special_token_ids_preserved": True,
            "training_corpus_characters": None,
            "training_seconds": None,
            "final_model_vocab_size": None,
            **reachability_metrics,
        }
    report = read_json(report_path)
    if label.endswith("_paper"):
        id_audit = report["targets"][target]
    else:
        id_audit = report["id_preservation"]
    training_seconds = report.get("training_seconds")
    if training_seconds is None and "extension_training_seconds" in report:
        training_seconds = (
            float(report.get("prune_seconds", 0.0))
            + float(report.get("extension_training_seconds", 0.0))
            + float(report.get("extension_application_seconds", 0.0))
        )
    if training_seconds is None and "build_seconds" in report:
        training_seconds = float(report["build_seconds"])
    return {
        "same_token_same_id_percent": (
            100.0 * float(id_audit["same_token_same_id_fraction_of_base_vocab"])
        ),
        "raw_token_overlap_percent": (
            100.0
            * float(id_audit["raw_token_overlap"])
            / float(id_audit["base_model_vocab_entries"])
        ),
        "special_token_ids_preserved": bool(
            id_audit["all_special_token_ids_preserved"]
        ),
        "training_corpus_characters": report.get("corpus_characters"),
        "training_seconds": training_seconds,
        "final_model_vocab_size": report.get("final_model_vocab_size"),
        **reachability_metrics,
    }


def _markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Baseline experiment summary",
        "",
        "Fertility is tokens per maximal non-whitespace span on FLORES-200 "
        "dev+devtest (2,009 sentences per language). Lower is better. "
        "ΔEU is the macro-average relative change over EN/ES/FR/IT/DE; "
        "ΔCyr-neighbors is the macro-average over RU/BG/BE.",
        "",
        "| Target | Method | Data | UK fert. | ΔUK | ΔEU | ΔCyr-neighbors | Same-ID | Raw overlap | Time | Strict full | Strict inserted |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        def ratio(broken_key: str, denominator_key: str) -> str:
            broken = row[broken_key]
            denominator = row[denominator_key]
            if broken is None or denominator is None:
                return "—"
            return f"{broken}/{denominator}"

        strict_full_text = ratio(
            "strict_full_model_vocab_broken",
            "strict_full_model_vocab_denominator",
        )
        strict_inserted_text = ratio(
            "strict_inserted_nodes_broken",
            "strict_inserted_nodes_denominator",
        )
        data = row["training_profile"]
        if row["training_corpus_characters"]:
            data = f"{int(row['training_corpus_characters']) / 1_000_000:.0f}M"
            if row["training_profile"] == "pilot":
                data += " pilot"
            elif row["training_profile"] == "production_multilingual":
                data += " UK50/EU50"
        elif data == "none":
            data = "—"
        time_value = row["training_seconds"]
        time_text = "—" if time_value is None else f"{float(time_value):.1f}s"
        lines.append(
            "| {target} | {method} | {data} | {uk:.3f} | {duk:+.1f}% | "
            "{deu:+.1f}% | {dcyr:+.1f}% | {same:.2f}% | {overlap:.2f}% | "
            "{time} | {strict_full} | {strict_inserted} |".format(
                target=row["target"],
                method=row["method"],
                data=data,
                uk=row["fertility_uk"],
                duk=row["delta_percent_uk"],
                deu=row["mean_delta_percent_eu"],
                dcyr=row["mean_delta_percent_neighbor_cyrillic"],
                same=row["same_token_same_id_percent"],
                overlap=row["raw_token_overlap_percent"],
                time=time_text,
                strict_full=strict_full_text,
                strict_inserted=strict_inserted_text,
            )
        )
    lines.extend(
        [
            "",
            "Notes:",
            "",
            "- `Purason leaf-last-ID` is a 5M-character pilot retained as a "
            "direct check of the reviewer's descending-ID proposal.",
            "- `Purason leaf-frequency` and `Same-size BPE (UK-only)` use the "
            "pinned 100M-character Ukrainian HPLT slice.",
            "- `Same-size BPE (UK50/EU50)` uses 50M Ukrainian HPLT characters "
            "and 10M Wikipedia characters for each of EN/ES/FR/IT/DE.",
            "- Same-ID is the fraction of base model-vocabulary rows containing "
            "the identical raw token at the identical ID.",
            "- Raw overlap is the fraction of base token strings available for "
            "embedding transfer if an explicit ID remap is allowed.",
            "- Strict full and strict inserted are separate backend audits with "
            "`ignore_merges=false`; added-token contents are excluded from the "
            "strict full denominator and audited separately.",
            "- The submitted public artifacts are evaluated for diagnosis only; "
            "they were produced by the legacy renumbering pipeline.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    fertility_report = read_json(args.fertility)
    reachability_audit = read_json(args.reachability_audit)
    reachability_by_label = {
        str(report["label"]): report
        for report in reachability_audit["reports"]
    }
    fertility_sources: dict[str, set[str]] = {}
    for row in fertility_report["rows"]:
        fertility_sources.setdefault(str(row["tokenizer"]), set()).add(
            _normalized_source(str(row["source"]))
        )
    for label, reachability_report in reachability_by_label.items():
        expected_source = reachability_report.get("tokenizer_source")
        if expected_source is None or label not in fertility_sources:
            continue
        observed_sources = fertility_sources[label]
        normalized_expected = _normalized_source(str(expected_source))
        if observed_sources != {normalized_expected}:
            raise RuntimeError(
                f"Fertility/reachability artifact mismatch for {label}: "
                f"fertility={sorted(observed_sources)}, "
                f"reachability={normalized_expected}. Re-evaluate fertility "
                "instead of combining metrics from different tokenizer files."
            )
    fertility = {
        (str(row["tokenizer"]), str(row["language"])): float(
            row["fertility_tokens_per_whitespace_word"]
        )
        for row in fertility_report["rows"]
    }

    rows: list[dict[str, Any]] = []
    for target, methods in METHODS.items():
        base_label = methods[0][0]
        base = {language: fertility[(base_label, language)] for language in LANGUAGES}
        for label, method, report_path, profile in methods:
            if (label, "uk") not in fertility:
                continue
            values = {language: fertility[(label, language)] for language in LANGUAGES}
            deltas = {
                language: _percent_delta(values[language], base[language])
                for language in LANGUAGES
            }
            row: dict[str, Any] = {
                "target": target,
                "label": label,
                "method": method,
                "training_profile": profile,
                **{f"fertility_{language}": values[language] for language in LANGUAGES},
                **{f"delta_percent_{language}": deltas[language] for language in LANGUAGES},
                "mean_delta_percent_eu": _mean(
                    [deltas[language] for language in EU_LANGUAGES]
                ),
                "mean_delta_percent_neighbor_cyrillic": _mean(
                    [deltas[language] for language in NEIGHBOR_CYRILLIC]
                ),
                **_report_metrics(
                    target,
                    label,
                    report_path,
                    reachability_by_label.get(label),
                ),
            }
            rows.append(row)

    output = {
        "schema_version": 2,
        "fertility_source": str(Path(args.fertility).resolve()),
        "reachability_audit_source": str(
            Path(args.reachability_audit).resolve()
        ),
        "languages": LANGUAGES,
        "eu_macro_average_languages": EU_LANGUAGES,
        "neighbor_cyrillic_macro_average_languages": NEIGHBOR_CYRILLIC,
        "rows": rows,
    }
    write_json(args.output_json, output)

    csv_path = Path(args.output_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    markdown_path = Path(args.output_markdown)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(_markdown(rows), encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
