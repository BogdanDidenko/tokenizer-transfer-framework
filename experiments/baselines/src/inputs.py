from __future__ import annotations

from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download

from .io_helpers import read_json, sha256_file, write_json


TOKENIZER_PATTERNS = [
    "tokenizer*",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template*",
    "config.json",
    "*.py",
]


def prepare_inputs(config_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    config = read_json(config_path)
    donor = config["donor"]

    donor_file = Path(hf_hub_download(
        donor["repo_id"],
        donor["tokenizer_file"],
        revision=donor["revision"],
    ))

    lock: dict[str, Any] = {
        "schema_version": 1,
        "config_path": str(Path(config_path).resolve()),
        "donor": {
            **donor,
            "resolved_file": str(donor_file.resolve()),
            "sha256": sha256_file(donor_file),
        },
        "targets": {},
    }

    for name, target in config["targets"].items():
        base_dir = Path(snapshot_download(
            target["base_repo_id"],
            revision=target["base_revision"],
            allow_patterns=TOKENIZER_PATTERNS,
        ))
        artifact_dir = Path(snapshot_download(
            target["paper_artifact_repo_id"],
            revision=target["paper_artifact_revision"],
            allow_patterns=TOKENIZER_PATTERNS,
        ))
        lock["targets"][name] = {
            **target,
            "resolved_base_dir": str(base_dir.resolve()),
            "resolved_paper_artifact_dir": str(artifact_dir.resolve()),
            "base_tokenizer_sha256": sha256_file(base_dir / "tokenizer.json"),
            "paper_artifact_tokenizer_sha256": sha256_file(artifact_dir / "tokenizer.json"),
        }

    write_json(output_path, lock)
    return lock
