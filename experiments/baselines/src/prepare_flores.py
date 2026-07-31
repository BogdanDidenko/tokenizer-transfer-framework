from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import requests

from .io_helpers import read_json, sha256_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--data-dir", default="data/flores200")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_json(args.config)["evaluation"]
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "flores200_dataset.tar.gz"

    if not archive_path.exists():
        print(f"Downloading {config['flores_url']} -> {archive_path}", flush=True)
        partial_path = archive_path.with_suffix(archive_path.suffix + ".part")
        with requests.get(config["flores_url"], stream=True, timeout=120) as response:
            response.raise_for_status()
            with partial_path.open("wb") as destination:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        destination.write(chunk)
        partial_path.replace(archive_path)

    requested_members = {
        f"flores200_dataset/{split}/{code}.{split}"
        for split in config["splits"]
        for code in config["languages"].values()
    }
    corpus_path = data_dir / "evaluation.jsonl"
    rows = []
    with tarfile.open(archive_path, "r:gz") as archive:
        available = {member.name.removeprefix("./"): member for member in archive.getmembers()}
        missing = requested_members - set(available)
        if missing:
            raise RuntimeError(f"FLORES archive is missing members: {sorted(missing)}")
        for label, code in config["languages"].items():
            for split in config["splits"]:
                member_name = f"flores200_dataset/{split}/{code}.{split}"
                handle = archive.extractfile(available[member_name])
                if handle is None:
                    raise RuntimeError(f"Could not read {member_name}")
                for line_index, raw_line in enumerate(handle, 1):
                    text = raw_line.decode("utf-8").strip()
                    if text:
                        rows.append({
                            "language": label,
                            "flores_code": code,
                            "split": split,
                            "line": line_index,
                            "text": text,
                        })

    with corpus_path.open("w", encoding="utf-8") as destination:
        for row in rows:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_json(data_dir / "manifest.json", {
        "source_url": config["flores_url"],
        "archive_sha256": sha256_file(archive_path),
        "corpus_sha256": sha256_file(corpus_path),
        "rows": len(rows),
        "rows_per_language": {
            language: sum(row["language"] == language for row in rows)
            for language in config["languages"]
        },
        "splits": config["splits"],
        "languages": config["languages"],
    })
    print(f"Wrote {len(rows)} rows to {corpus_path}")


if __name__ == "__main__":
    main()
