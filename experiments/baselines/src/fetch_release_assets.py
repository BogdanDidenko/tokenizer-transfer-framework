from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
import urllib.request
from pathlib import Path
from typing import Any


EXPERIMENT_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "tokenizer-transfer-framework-repro/1"},
    )
    with urllib.request.urlopen(request) as response, temporary.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    temporary.replace(destination)


def safe_extract(archive_path: Path, destination: Path) -> None:
    destination_resolved = destination.resolve()
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            try:
                target.relative_to(destination_resolved)
            except ValueError as exc:
                raise RuntimeError(
                    f"Unsafe archive member outside destination: {member.name}"
                ) from exc
            if member.issym() or member.islnk():
                raise RuntimeError(
                    f"Release archive must not contain links: {member.name}"
                )
            if not member.isfile() and not member.isdir():
                raise RuntimeError(
                    f"Unsupported release archive member: {member.name}"
                )
        archive.extractall(destination)


def verify_inventory(experiment_root: Path) -> None:
    manifest_path = experiment_root / "artifacts/release-file-manifest.json"
    manifest = read_json(manifest_path)
    failures = []
    for row in manifest["files"]:
        path = experiment_root / row["path"]
        if not path.is_file():
            failures.append({"path": row["path"], "reason": "missing"})
            continue
        observed = sha256(path)
        if observed != row["sha256"]:
            failures.append({
                "path": row["path"],
                "reason": "sha256",
                "expected": row["sha256"],
                "observed": observed,
            })
    if failures:
        raise RuntimeError(f"Release inventory verification failed: {failures[:10]}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and verify the versioned TokShop tokenizer artifacts."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=EXPERIMENT_ROOT / "release-manifest.json",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=EXPERIMENT_ROOT / ".release-cache",
    )
    args = parser.parse_args()

    release = read_json(args.manifest)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    for asset in release["assets"]:
        destination = args.cache_dir / asset["name"]
        if not destination.is_file() or sha256(destination) != asset["sha256"]:
            print(f"downloading {asset['url']}", flush=True)
            download(asset["url"], destination)
        observed = sha256(destination)
        if observed != asset["sha256"]:
            raise RuntimeError(
                f"Asset SHA-256 mismatch for {destination}: "
                f"{observed} != {asset['sha256']}"
            )
        print(f"extracting {destination.name}", flush=True)
        safe_extract(destination, EXPERIMENT_ROOT)

    verify_inventory(EXPERIMENT_ROOT)
    print("released tokenizer artifacts: verified", flush=True)


if __name__ == "__main__":
    main()
