from __future__ import annotations

import argparse
from pathlib import Path

from .io_helpers import read_json


METHODS = {
    "nemotron": [
        ("nemotron_script_aware", "Ours: script-aware", "fixed"),
        ("nemotron_reset_global", "Global last-ID after reset", "fixed"),
        ("nemotron_alabi_frequency", "Alabi-style frequency", "fixed"),
        ("nemotron_adaptbpe_fixed", "AdaptBPE runtime", "fixed"),
        ("nemotron_purason_frequency", "Purason leaf-frequency", "fixed"),
        ("nemotron_retrained_multilingual", "Same-size BPE (UK50/EU50)", "fixed"),
        ("nemotron_adaptbpe", "AdaptBPE runtime", "+28,134"),
    ],
    "gpt_oss": [
        ("gpt_script_aware", "Ours: script-aware", "fixed"),
        ("gpt_reset_global", "Global last-ID after reset", "fixed"),
        ("gpt_alabi_frequency", "Alabi-style frequency", "fixed"),
        ("gpt_adaptbpe_fixed", "AdaptBPE runtime", "fixed"),
        ("gpt_purason_frequency", "Purason leaf-frequency", "fixed"),
        ("gpt_retrained_multilingual", "Same-size BPE (UK50/EU50)", "fixed"),
        ("gpt_adaptbpe", "AdaptBPE runtime", "+45,398"),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--summary",
        default="reports/table6_final/table6_baselines.json",
    )
    parser.add_argument(
        "--output",
        default="reports/table6_final/paper_baseline_table.tex",
    )
    parser.add_argument(
        "--id-audit",
        default="reports/id_preservation_audit_v1/report.json",
    )
    return parser.parse_args()


def _percent(value: float) -> str:
    return f"{value:+.2f}\\%"


def main() -> None:
    args = parse_args()
    summary = read_json(args.summary)
    if summary["incomplete_tokenizers"]:
        raise RuntimeError(
            f"Cannot generate paper table; incomplete: {summary['incomplete_tokenizers']}"
        )
    rows = {str(row["label"]): row for row in summary["rows"]}
    id_audit = read_json(args.id_audit)
    id_rows = {str(row["label"]): row for row in id_audit["rows"]}

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}llcrrrrr@{}}",
        r"\toprule",
        r"\textbf{Target} & \textbf{Method} & \textbf{Budget} & "
        r"\textbf{IDs kept} & $\Delta$\textbf{UK} & $\Delta$\textbf{EN} & "
        r"$\Delta$\textbf{EU} & $\Delta$\textbf{Cyr. agg.} \\",
        r"\midrule",
    ]
    for target in ("nemotron", "gpt_oss"):
        for index, (label, method, constraint) in enumerate(METHODS[target]):
            row = rows[label]
            if label not in id_rows:
                raise KeyError(
                    f"Missing measured ID-preservation audit for {label}"
                )
            id_row = id_rows[label]
            if id_row["target"] != target:
                raise ValueError(
                    f"ID audit target mismatch for {label}: "
                    f"{id_row['target']} != {target}"
                )
            id_keep = 100.0 * float(
                id_row["same_token_same_id_fraction_of_base_vocab"]
            )
            display_target = (
                "Nemotron" if target == "nemotron" and index == 0
                else "GPT-OSS" if target == "gpt_oss" and index == 0
                else ""
            )
            lines.append(
                f"{display_target} & {method} & {constraint} & "
                f"{id_keep:.1f}\\% & "
                f"{_percent(row['delta_percent_uk'])} & "
                f"{_percent(row['delta_percent_en'])} & "
                f"{_percent(row['delta_percent_eu_micro'])} & "
                f"{_percent(row['delta_percent_neighbors_micro'])} \\\\"
            )
        if target == "nemotron":
            lines.append(r"\midrule")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        (
            r"\caption{Token-count changes relative to each unmodified base on "
            r"the pinned evaluation suite (lower is better). "
            r"``fixed'' means the same total active tokenizer-ID budget as "
            r"the corresponding base (BPE model vocabulary plus any "
            r"added-token layer), not preservation of the old assignments. "
            r"The first three rows in each block share the target-script reset, "
            r"donor order, insertion procedure, and slot budget; only the selector "
            r"for non-Cyrillic fill slots differs. "
            r"EU is the ES/FR/IT/DE micro-aggregate; Cyr. agg. is the "
            r"three-language Cyrillic micro-aggregate. "
            r"``IDs kept'' is the share "
            r"of original model-vocabulary rows retaining the same token at the "
            r"same numeric ID; coincidental matches after fresh retraining round "
            r"to 0.0\%. The final AdaptBPE row in each block is its published "
            r"expansion setting and is not fixed-vocabulary.}"
        ),
        r"\label{tab:baselines}",
        r"\end{table*}",
        "",
    ])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
