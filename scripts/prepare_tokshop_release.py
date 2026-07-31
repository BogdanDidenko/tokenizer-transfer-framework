#!/usr/bin/env python3
"""Build the portable TokShop tokenizer artifact and sanitize public metadata."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import tarfile
import tempfile
from pathlib import Path
from typing import Any


ASSET_NAME = "tokshop-colm2026-tokenizers-v1.tar.gz"
RELEASE_TAG = "tokshop-colm2026-repro-v1"
REPOSITORY = "BogdanDidenko/tokenizer-transfer-framework"

ARTIFACT_DIRECTORIES = (
    "global_donor_id/nemotron/global_last_id",
    "global_donor_id/nemotron/cyrillic_reset_plus_global_last_id",
    "global_donor_id/nemotron/script_aware_target_reset",
    "global_donor_id/gpt_oss/global_last_id",
    "global_donor_id/gpt_oss/cyrillic_reset_plus_global_last_id",
    "global_donor_id/gpt_oss/script_aware_target_reset",
    "alabi_donor_id",
    "adaptbpe_donor_id_fixed",
    "adaptbpe_donor_id_expansion",
    "purason/nemotron/leaf_frequency",
    "purason/gpt_oss/leaf_frequency",
    "retrained_multilingual",
    "direct_merge_transfer",
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_strings(value: Any, replacements: list[tuple[str, str]]) -> Any:
    if isinstance(value, str):
        for old, new in replacements:
            value = value.replace(old, new)
        return value
    if isinstance(value, list):
        return [replace_strings(item, replacements) for item in value]
    if isinstance(value, dict):
        return {
            key: replace_strings(item, replacements)
            for key, item in value.items()
        }
    return value


def sanitize_json_tree(root: Path, replacements: list[tuple[str, str]]) -> None:
    for path in sorted(root.rglob("*.json")):
        value = replace_strings(read_json(path), replacements)
        serialized = json.dumps(value, ensure_ascii=False)
        if "/Users/" in serialized or "\\Users\\" in serialized:
            raise RuntimeError(f"Unsanitized local path remains in {path}")
        write_json(path, value)


def copy_artifacts(source: Path, stage: Path) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    source_artifacts = source / "artifacts"
    destination = stage / "artifacts"
    destination.mkdir(parents=True)
    lock = read_json(source_artifacts / "inputs_lock.json")

    replacements: list[tuple[str, str]] = [(str(source.resolve()), ".")]
    for target in ("nemotron", "gpt_oss"):
        original = Path(lock["targets"][target]["resolved_base_dir"])
        portable = Path("artifacts") / "base" / target
        shutil.copytree(original, destination / "base" / target)
        replacements.extend([
            (str((original / "tokenizer.json").resolve()), str(portable / "tokenizer.json")),
            (str(original.resolve()), str(portable)),
        ])
        lock["targets"][target]["resolved_base_dir"] = str(portable)
        lock["targets"][target].pop("resolved_paper_artifact_dir", None)

    donor_original = Path(lock["donor"]["resolved_file"])
    donor_portable = Path("artifacts/base/donor/uk_tokenizer.json")
    (destination / "base" / "donor").mkdir(parents=True)
    shutil.copy2(donor_original, stage / donor_portable)
    replacements.extend([
        (str(donor_original.resolve()), str(donor_portable)),
        (str(donor_original), str(donor_portable)),
    ])
    lock["donor"]["resolved_file"] = str(donor_portable)
    lock["config_path"] = "configs/main.json"
    write_json(destination / "inputs_lock.json", lock)

    for relative in ARTIFACT_DIRECTORIES:
        source_path = source_artifacts / relative
        if not source_path.is_dir():
            raise FileNotFoundError(source_path)
        shutil.copytree(source_path, destination / relative)

    replacements.sort(key=lambda item: len(item[0]), reverse=True)
    sanitize_json_tree(destination, replacements)
    return lock, replacements


def update_public_snapshot(
    experiment: Path,
    stage: Path,
    replacements: list[tuple[str, str]],
) -> None:
    staged_lock = read_json(stage / "artifacts/inputs_lock.json")
    write_json(experiment / "artifacts/inputs_lock.json", staged_lock)
    sanitize_json_tree(experiment / "configs", replacements)
    sanitize_json_tree(experiment / "data", replacements)
    sanitize_json_tree(experiment / "reports", replacements)

    config_path = experiment / "configs/table6_tokenizers_final.json"
    manifest_path = experiment / "data/table6_recovered_v1/manifest.json"
    config_sha = sha256(config_path)
    manifest_sha = sha256(manifest_path)
    candidates = {
        row["label"]: row for row in read_json(config_path)["tokenizers"]
    }

    results_dir = experiment / "reports/table6_final/results"
    for path in sorted(results_dir.glob("*.json")):
        report = read_json(path)
        candidate = candidates[report["tokenizer"]]
        source = Path(candidate["source"])
        tokenizer_json = source if source.suffix == ".json" else source / "tokenizer.json"
        staged_tokenizer = stage / tokenizer_json
        if not staged_tokenizer.is_file():
            raise FileNotFoundError(staged_tokenizer)

        report["source"] = candidate["source"]
        report["resolved_source"] = candidate["source"]
        report["manifest"] = "data/table6_recovered_v1/manifest.json"
        report["tokenizer_config"] = "configs/table6_tokenizers_final.json"
        pins = report["artifact_pins"]
        pins["evaluation_manifest"] = {
            "path": "data/table6_recovered_v1/manifest.json",
            "sha256": manifest_sha,
        }
        pins["tokenizer_config"] = {
            "path": "configs/table6_tokenizers_final.json",
            "sha256": config_sha,
        }
        pins["tokenizer_json"] = {
            "path": str(tokenizer_json),
            "sha256": sha256(staged_tokenizer),
        }
        adapter_spec = candidate.get("adapter_spec")
        if adapter_spec:
            staged_adapter = stage / adapter_spec
            if not staged_adapter.is_file():
                raise FileNotFoundError(staged_adapter)
            report["adapter_spec"] = adapter_spec
            pins["adapter_spec"] = {
                "path": adapter_spec,
                "sha256": sha256(staged_adapter),
            }
        for row in report["rows"]:
            row["corpus_path"] = (
                "data/table6_recovered_v1/" + Path(row["corpus_path"]).name
            )
        write_json(path, report)

    sanitize_json_tree(experiment / "reports", replacements)
    leftovers = []
    for root in (experiment / "configs", experiment / "data", experiment / "reports"):
        for path in root.rglob("*"):
            if path.is_file() and "/Users/" in path.read_text(
                encoding="utf-8", errors="ignore"
            ):
                leftovers.append(str(path))
    if leftovers:
        raise RuntimeError(f"Local paths remain in public snapshot: {leftovers[:20]}")


def write_file_inventory(stage: Path) -> Path:
    artifact_root = stage / "artifacts"
    rows = []
    for path in sorted(artifact_root.rglob("*")):
        if path.is_file() and path.name != "release-file-manifest.json":
            rows.append({
                "path": str(path.relative_to(stage)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    manifest = artifact_root / "release-file-manifest.json"
    write_json(manifest, {
        "schema_version": 1,
        "release_tag": RELEASE_TAG,
        "files": rows,
    })
    return manifest


def deterministic_tar_gz(source: Path, destination: Path) -> None:
    with destination.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=6, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as archive:
                for path in sorted(source.rglob("*")):
                    arcname = path.relative_to(source)
                    info = archive.gettarinfo(str(path), arcname=str(arcname))
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mtime = 0
                    if path.is_file():
                        with path.open("rb") as handle:
                            archive.addfile(info, handle)
                    else:
                        archive.addfile(info)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-experiment", type=Path, required=True)
    parser.add_argument(
        "--public-experiment",
        type=Path,
        default=Path("experiments/baselines"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path(".release-work"))
    args = parser.parse_args()

    source = args.source_experiment.resolve()
    public = args.public_experiment.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    archive = output / ASSET_NAME
    metadata = output / "release-assets.json"
    if archive.exists() or metadata.exists():
        raise FileExistsError(
            f"Release output already exists in {output}; move it aside before rebuilding"
        )

    with tempfile.TemporaryDirectory(prefix="tokshop-release-", dir=output) as temporary:
        stage = Path(temporary)
        _, replacements = copy_artifacts(source, stage)
        update_public_snapshot(public, stage, replacements)
        write_file_inventory(stage)
        deterministic_tar_gz(stage, archive)

    asset = {
        "name": ASSET_NAME,
        "url": (
            f"https://github.com/{REPOSITORY}/releases/download/"
            f"{RELEASE_TAG}/{ASSET_NAME}"
        ),
        "bytes": archive.stat().st_size,
        "sha256": sha256(archive),
    }
    write_json(metadata, {
        "schema_version": 1,
        "repository": REPOSITORY,
        "release_tag": RELEASE_TAG,
        "assets": [asset],
    })
    write_json(public / "release-manifest.json", read_json(metadata))
    print(json.dumps(read_json(metadata), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
