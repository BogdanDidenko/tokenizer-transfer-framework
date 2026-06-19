"""Save reports, manifests, and validation tables to CSV / JSON.

These helpers avoid a hard pandas dependency: CSV writing uses the stdlib
``csv`` module, and a small ``to_dataframe`` convenience is provided for
notebook display when pandas is installed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .types import (
    AdaptationResult,
    AtomicValidationReport,
    SlotManifest,
    TokenizerReport,
)


def save_json(obj: Any, path: str | Path) -> Path:
    """Write any of the framework dataclasses (or a plain object) as JSON."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _as_jsonable(obj)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def save_rows_csv(rows: list[dict], path: str | Path) -> Path:
    """Write a list of uniform row dicts to CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k)) for k in fieldnames})
    return path


def save_manifest(manifest: SlotManifest, out_dir: str | Path, stem: str = "replacement_manifest") -> dict:
    """Persist a slot manifest as both CSV (slots) and JSON (report)."""
    out_dir = Path(out_dir)
    csv_path = save_rows_csv(manifest.to_rows(), out_dir / f"{stem}.csv")
    json_path = save_json(manifest.report(), out_dir / f"{stem}.json")
    return {"csv": str(csv_path), "json": str(json_path)}


def save_report(report: TokenizerReport, out_dir: str | Path, stem: str = "tokenizer_report") -> dict:
    """Persist a tokenizer analysis report as JSON (and a flat CSV row)."""
    out_dir = Path(out_dir)
    json_path = save_json(report, out_dir / f"{stem}.json")
    flat = {k: v for k, v in report.to_dict().items()
            if not isinstance(v, (dict, list))}
    csv_path = save_rows_csv([flat], out_dir / f"{stem}.csv")
    return {"csv": str(csv_path), "json": str(json_path)}


def save_validation(report: AtomicValidationReport, out_dir: str | Path, stem: str = "atomic_validation") -> dict:
    """Persist a validation report: rows CSV, excluded CSV, and summary JSON."""
    out_dir = Path(out_dir)
    rows_csv = save_rows_csv(report.rows, out_dir / f"{stem}.csv")
    excluded_csv = save_rows_csv(report.excluded, out_dir / f"{stem}_excluded.csv")
    summary_json = save_json(report.summary(), out_dir / f"{stem}_summary.json")
    return {"rows_csv": str(rows_csv), "excluded_csv": str(excluded_csv),
            "summary_json": str(summary_json)}


def to_dataframe(rows: list[dict]):
    """Return a pandas DataFrame of ``rows`` (raises if pandas is missing)."""
    import pandas as pd

    return pd.DataFrame(rows)


def _as_jsonable(obj: Any) -> Any:
    if isinstance(obj, TokenizerReport):
        return obj.to_dict()
    if isinstance(obj, SlotManifest):
        return {"report": obj.report(), "slots": obj.to_rows()}
    if isinstance(obj, AtomicValidationReport):
        return {"summary": obj.summary(), "rows": obj.rows, "excluded": obj.excluded}
    if isinstance(obj, AdaptationResult):
        return {"info": obj.info,
                "replacements": [r.to_dict() for r in obj.replacements],
                "excluded_donor": obj.excluded_donor}
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    return obj


def _csv_cell(value: Any) -> Any:
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return value
