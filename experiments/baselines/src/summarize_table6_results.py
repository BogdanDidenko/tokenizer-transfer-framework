from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from .io_helpers import read_json, write_json


LANGUAGES = ["uk", "en", "es", "fr", "it", "de", "ru", "bg", "be", "crh"]
EU_LANGUAGES = ["es", "fr", "it", "de"]
NEIGHBOR_LANGUAGES = ["ru", "bg", "be"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokenizer-config",
        default="configs/table6_tokenizers_final.json",
    )
    parser.add_argument(
        "--results-dir",
        default="reports/table6_final/results",
    )
    parser.add_argument(
        "--output-prefix",
        default="reports/table6_final/table6_baselines",
    )
    return parser.parse_args()


def _micro(rows: dict[str, dict[str, Any]], languages: list[str]) -> dict[str, Any]:
    tokens = sum(int(rows[language]["tokens"]) for language in languages)
    words = sum(int(rows[language]["words"]) for language in languages)
    return {
        "tokens": tokens,
        "words": words,
        "fertility": tokens / words,
    }


def _delta(value: int | float, base: int | float) -> float:
    return 100.0 * (float(value) / float(base) - 1.0)


def _compact_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Baselines on the pinned evaluation suite",
        "",
        "Counts use the pinned samples and the declared compatibility setting "
        "(`add_special_tokens=True`). EU is "
        "the micro-aggregate of ES/FR/IT/DE; EN is reported separately. "
        "Percentages are relative to the corresponding unmodified target "
        "tokenizer, and lower is better.",
        "",
        "| Target | Method | UK tokens | ΔUK | EU tokens | ΔEU | EN tokens | ΔEN | CRH tokens | ΔCRH | ΔRU/BG/BE micro |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {target} | {method} | {uk:,} | {duk:+.2f}% | {eu:,} | "
            "{deu:+.2f}% | {en:,} | {den:+.2f}% | {crh:,} | "
            "{dcrh:+.2f}% | {dneighbors:+.2f}% |".format(
                target=row["target"],
                method=row["method"],
                uk=row["tokens_uk"],
                duk=row["delta_percent_uk"],
                eu=row["tokens_eu_micro"],
                deu=row["delta_percent_eu_micro"],
                en=row["tokens_en"],
                den=row["delta_percent_en"],
                crh=row["tokens_crh"],
                dcrh=row["delta_percent_crh"],
                dneighbors=row["delta_percent_neighbors_micro"],
            )
        )
    return "\n".join(lines) + "\n"


def _count_table_markdown(
    candidates: list[dict[str, Any]],
    per_tokenizer: dict[str, dict[str, dict[str, Any]]],
) -> str:
    columns = [
        ("uk", ["uk"]),
        ("EU (ES+FR+IT+DE)", EU_LANGUAGES),
        ("en", ["en"]),
        ("crh-Cyrl", ["crh"]),
        ("ru", ["ru"]),
        ("bg", ["bg"]),
        ("be", ["be"]),
    ]
    lines = [
        "# Raw token counts on the pinned evaluation suite",
        "",
        "EU is a sum over the four component corpora, not a macro-average. "
        "Each tokenizer artifact appears once per target experiment.",
        "",
        "| Target / method | " + " | ".join(label for label, _ in columns) + " |",
        "|---|" + "|".join("---:" for _ in columns) + "|",
    ]
    for candidate in candidates:
        label = candidate["label"]
        if label not in per_tokenizer:
            continue
        rows = per_tokenizer[label]
        counts = [
            sum(int(rows[language]["tokens"]) for language in languages)
            for _, languages in columns
        ]
        name = f"{candidate['target']}: {candidate['method']}"
        lines.append(
            f"| {name} | " + " | ".join(f"{value:,}" for value in counts) + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    config = read_json(args.tokenizer_config)
    candidates = config["tokenizers"]
    results_dir = Path(args.results_dir)

    reports: dict[str, dict[str, Any]] = {}
    per_tokenizer: dict[str, dict[str, dict[str, Any]]] = {}
    incomplete: list[str] = []
    for candidate in candidates:
        label = str(candidate["label"])
        path = results_dir / f"{label}.json"
        if not path.exists():
            incomplete.append(label)
            continue
        report = read_json(path)
        if not report.get("complete"):
            incomplete.append(label)
            continue
        reports[label] = report
        per_tokenizer[label] = {
            str(row["language"]): row for row in report["rows"]
        }

    compact_rows: list[dict[str, Any]] = []
    for target in ("nemotron", "gpt_oss"):
        target_candidates = [
            candidate
            for candidate in candidates
            if candidate["target"] == target
            and candidate["label"] in per_tokenizer
        ]
        if not target_candidates:
            continue
        base_candidate = next(
            (
                candidate
                for candidate in target_candidates
                if candidate["method"] == "Base"
            ),
            None,
        )
        if base_candidate is None:
            continue
        base_rows = per_tokenizer[base_candidate["label"]]
        base_eu = _micro(base_rows, EU_LANGUAGES)
        base_neighbors = _micro(base_rows, NEIGHBOR_LANGUAGES)
        for candidate in target_candidates:
            label = candidate["label"]
            rows = per_tokenizer[label]
            eu = _micro(rows, EU_LANGUAGES)
            neighbors = _micro(rows, NEIGHBOR_LANGUAGES)
            compact_rows.append(
                {
                    "target": target,
                    "label": label,
                    "method": candidate["method"],
                    **{
                        f"tokens_{language}": int(rows[language]["tokens"])
                        for language in LANGUAGES
                    },
                    **{
                        f"fertility_{language}": float(
                            rows[language][
                                "fertility_tokens_per_whitespace_word"
                            ]
                        )
                        for language in LANGUAGES
                    },
                    "tokens_eu_micro": eu["tokens"],
                    "words_eu_micro": eu["words"],
                    "fertility_eu_micro": eu["fertility"],
                    "tokens_neighbors_micro": neighbors["tokens"],
                    "words_neighbors_micro": neighbors["words"],
                    "fertility_neighbors_micro": neighbors["fertility"],
                    "delta_percent_uk": _delta(
                        rows["uk"]["tokens"],
                        base_rows["uk"]["tokens"],
                    ),
                    "delta_percent_en": _delta(
                        rows["en"]["tokens"],
                        base_rows["en"]["tokens"],
                    ),
                    "delta_percent_eu_micro": _delta(
                        eu["tokens"],
                        base_eu["tokens"],
                    ),
                    "delta_percent_crh": _delta(
                        rows["crh"]["tokens"],
                        base_rows["crh"]["tokens"],
                    ),
                    "delta_percent_neighbors_micro": _delta(
                        neighbors["tokens"],
                        base_neighbors["tokens"],
                    ),
                }
            )

    output = {
        "schema_version": 1,
        "suite": "table6-recovered-v1",
        "compatibility_mode": {"add_special_tokens": True},
        "eu_micro_languages": EU_LANGUAGES,
        "neighbor_cyrillic_micro_languages": NEIGHBOR_LANGUAGES,
        "incomplete_tokenizers": incomplete,
        "rows": compact_rows,
    }
    prefix = Path(args.output_prefix)
    write_json(prefix.with_suffix(".json"), output)

    if compact_rows:
        with prefix.with_suffix(".csv").open(
            "w",
            encoding="utf-8",
            newline="",
        ) as destination:
            writer = csv.DictWriter(
                destination,
                fieldnames=list(compact_rows[0]),
            )
            writer.writeheader()
            writer.writerows(compact_rows)
    prefix.with_suffix(".md").write_text(
        _compact_markdown(compact_rows),
        encoding="utf-8",
    )
    prefix.with_name(prefix.name + "_raw_counts").with_suffix(".md").write_text(
        _count_table_markdown(candidates, per_tokenizer),
        encoding="utf-8",
    )
    print(
        f"Wrote {len(compact_rows)} complete tokenizer rows; "
        f"{len(incomplete)} incomplete."
    )


if __name__ == "__main__":
    main()
