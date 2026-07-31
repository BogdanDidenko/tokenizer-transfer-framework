from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import vocabulary_id_audit
from .inputs import prepare_inputs
from .io_helpers import read_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--input-lock", default="artifacts/inputs_lock.json")
    parser.add_argument("--output", default="reports/paper_artifact_id_audit.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    lock_path = Path(args.input_lock)
    lock = read_json(lock_path) if lock_path.exists() else prepare_inputs(args.config, lock_path)
    rows = {}
    for target, target_lock in lock["targets"].items():
        rows[target] = vocabulary_id_audit(
            target_lock["resolved_base_dir"],
            target_lock["resolved_paper_artifact_dir"],
        )
    report = {
        "schema_version": 1,
        "interpretation": (
            "same_token_same_id_rows counts model-vocabulary entries whose raw "
            "token string occurs at exactly the same ID in the base and artifact"
        ),
        "targets": rows,
    }
    write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
