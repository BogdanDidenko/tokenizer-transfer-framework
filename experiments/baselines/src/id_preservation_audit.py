from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from .io_helpers import read_json, sha256_file, write_json


def _resolve_tokenizer_json(source: str | Path) -> Path:
    path = Path(source).expanduser().resolve()
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _load_tokenizer_data(source: str | Path) -> tuple[Path, dict[str, Any]]:
    path = _resolve_tokenizer_json(source)
    return path, json.loads(path.read_text(encoding="utf-8"))


def _vocab(data: Mapping[str, Any]) -> dict[str, int]:
    vocab = data.get("model", {}).get("vocab", {})
    if not isinstance(vocab, dict):
        raise TypeError("ID audit currently requires a dict model vocabulary")
    return {str(token): int(token_id) for token, token_id in vocab.items()}


SPECIAL_TOKEN_CONFIG_KEYS = (
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
)


def _special_content(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and value.get("content") is not None:
        return str(value["content"])
    return None


def _configured_special_tokens(tokenizer_json: Path) -> list[str]:
    config_path = tokenizer_json.parent / "tokenizer_config.json"
    if not config_path.is_file():
        return []
    config = read_json(config_path)
    contents: list[str] = []
    for key in SPECIAL_TOKEN_CONFIG_KEYS:
        content = _special_content(config.get(key))
        if content is not None:
            contents.append(content)
    for value in config.get("additional_special_tokens", []) or []:
        content = _special_content(value)
        if content is not None:
            contents.append(content)
    return list(dict.fromkeys(contents))


def _content_id(data: Mapping[str, Any], vocab: Mapping[str, int], content: str) -> int | None:
    for row in data.get("added_tokens", []) or []:
        if str(row.get("content", "")) == content and row.get("id") is not None:
            return int(row["id"])
    return vocab.get(content)


def _physical_audit(
    *,
    label: str,
    target: str,
    method: str,
    source: str | Path,
    base_source: str | Path,
) -> dict[str, Any]:
    candidate_path, candidate_data = _load_tokenizer_data(source)
    base_path, base_data = _load_tokenizer_data(base_source)
    candidate_vocab = _vocab(candidate_data)
    base_vocab = _vocab(base_data)
    overlap = set(base_vocab) & set(candidate_vocab)
    same_id = {
        token
        for token in overlap
        if base_vocab[token] == candidate_vocab[token]
    }
    moved = overlap - same_id
    removed = set(base_vocab) - set(candidate_vocab)
    added = set(candidate_vocab) - set(base_vocab)

    base_functional_specials = _configured_special_tokens(base_path)
    candidate_functional_specials = set(
        _configured_special_tokens(candidate_path)
    )
    special_token_rows = [
        {
            "content": content,
            "base_id": _content_id(base_data, base_vocab, content),
            "candidate_id": _content_id(
                candidate_data, candidate_vocab, content
            ),
            "configured_in_candidate": content in candidate_functional_specials,
            "same_id": (
                content in candidate_functional_specials
                and _content_id(candidate_data, candidate_vocab, content)
                == _content_id(base_data, base_vocab, content)
            ),
        }
        for content in base_functional_specials
    ]
    denominator = len(base_vocab)
    return {
        "schema_version": 1,
        "available": True,
        "artifact_kind": "standalone_tokenizer",
        "label": label,
        "target": target,
        "method": method,
        "source": str(Path(source).resolve()),
        "tokenizer_json": str(candidate_path),
        "tokenizer_sha256": sha256_file(candidate_path),
        "base_tokenizer_json": str(base_path),
        "base_tokenizer_sha256": sha256_file(base_path),
        "base_model_vocab_entries": denominator,
        "candidate_model_vocab_entries": len(candidate_vocab),
        "raw_token_overlap": len(overlap),
        "raw_tokens_removed": len(removed),
        "raw_tokens_added": len(added),
        "same_token_same_id_rows": len(same_id),
        "moved_retained_tokens": len(moved),
        "same_token_same_id_fraction_of_base_vocab": (
            len(same_id) / denominator if denominator else 0.0
        ),
        "special_token_rows": special_token_rows,
        "all_special_token_ids_preserved": all(
            row["same_id"] for row in special_token_rows
        ),
        "serialized_special_added_token_rows": sum(
            bool(row.get("special", False))
            for row in candidate_data.get("added_tokens", []) or []
        ),
        "invariants": {
            "model_vocab_ids_unique": (
                len(set(candidate_vocab.values())) == len(candidate_vocab)
            ),
        },
    }


def _runtime_adapter_audit(
    *,
    label: str,
    target: str,
    method: str,
    source: str | Path,
    adapter_spec: str | Path,
) -> dict[str, Any]:
    base_path, base_data = _load_tokenizer_data(source)
    base_vocab = _vocab(base_data)
    spec_path = Path(adapter_spec).expanduser().resolve()
    spec = read_json(spec_path)
    base_size = len(base_vocab)
    if int(spec["base_model_vocab_size"]) != base_size:
        raise ValueError(
            f"{label}: adapter base size {spec['base_model_vocab_size']} "
            f"does not match tokenizer {base_size}"
        )

    removed_ids = [int(token_id) for token_id in spec.get("removed_token_ids", [])]
    replacement_ids_raw = spec.get("replacement_token_ids")
    replacement_ids = (
        None
        if replacement_ids_raw is None
        else [int(token_id) for token_id in replacement_ids_raw]
    )
    donor_tokens = [str(token) for token in spec["donor_model_tokens"]]
    base_id_set = set(base_vocab.values())
    removed_id_set = set(removed_ids)
    retained_tokens = {
        token
        for token, token_id in base_vocab.items()
        if token_id not in removed_id_set
    }
    donor_unique = len(set(donor_tokens)) == len(donor_tokens)
    donor_disjoint_from_retained = not (set(donor_tokens) & retained_tokens)
    removed_unique = len(removed_id_set) == len(removed_ids)
    removed_in_base = removed_id_set <= base_id_set

    if replacement_ids is None:
        mode = "expansion"
        replacement_matches_removed = None
        added_token_ids = [
            int(row["id"])
            for row in base_data.get("added_tokens", []) or []
            if row.get("id") is not None
        ]
        next_id = max(
            max(base_vocab.values(), default=-1),
            max(added_token_ids, default=-1),
        ) + 1
        candidate_vocab = dict(base_vocab)
        candidate_vocab.update({
            token: next_id + index
            for index, token in enumerate(donor_tokens)
        })
    else:
        mode = "fixed_budget_replacement"
        replacement_matches_removed = replacement_ids == removed_ids
        candidate_vocab = {
            token: token_id
            for token, token_id in base_vocab.items()
            if token_id not in removed_id_set
        }
        candidate_vocab.update(dict(zip(donor_tokens, replacement_ids)))

    overlap = set(base_vocab) & set(candidate_vocab)
    same_id = {
        token
        for token in overlap
        if base_vocab[token] == candidate_vocab[token]
    }
    moved = overlap - same_id
    removed = set(base_vocab) - set(candidate_vocab)
    added = set(candidate_vocab) - set(base_vocab)
    candidate_ids_unique = (
        len(set(candidate_vocab.values())) == len(candidate_vocab)
    )

    invariants = {
        "removed_ids_unique": removed_unique,
        "removed_ids_in_base_model_vocab": removed_in_base,
        "donor_model_tokens_unique": donor_unique,
        "donor_model_tokens_disjoint_from_retained_vocab": (
            donor_disjoint_from_retained
        ),
        "replacement_ids_match_removed_ids_in_order": (
            replacement_matches_removed
        ),
        "selected_tokens_match_donor_rows": (
            int(spec["selected_tokens"]) == len(donor_tokens)
        ),
        "final_model_vocab_size_matches_runtime_spec": (
            int(spec["final_model_vocab_size"]) == len(candidate_vocab)
        ),
        "candidate_model_vocab_ids_unique": candidate_ids_unique,
    }
    required = [
        value
        for value in invariants.values()
        if value is not None
    ]
    if not all(required):
        failed = [key for key, value in invariants.items() if value is False]
        raise ValueError(f"{label}: runtime adapter ID invariants failed: {failed}")

    denominator = base_size
    functional_specials = _configured_special_tokens(base_path)
    special_token_rows = []
    for content in functional_specials:
        base_id = _content_id(base_data, base_vocab, content)
        special_token_rows.append({
            "content": content,
            "base_id": base_id,
            "candidate_id": base_id,
            "configured_in_candidate": True,
            "same_id": base_id not in removed_id_set,
        })
    return {
        "schema_version": 1,
        "available": True,
        "artifact_kind": "runtime_adapter_spec",
        "adapter_mode": mode,
        "label": label,
        "target": target,
        "method": method,
        "source": str(Path(source).resolve()),
        "base_tokenizer_json": str(base_path),
        "base_tokenizer_sha256": sha256_file(base_path),
        "adapter_spec": str(spec_path),
        "adapter_spec_sha256": sha256_file(spec_path),
        "base_model_vocab_entries": denominator,
        "candidate_model_vocab_entries": len(candidate_vocab),
        "raw_token_overlap": len(overlap),
        "raw_tokens_removed": len(removed),
        "raw_tokens_added": len(added),
        "same_token_same_id_rows": len(same_id),
        "moved_retained_tokens": len(moved),
        "same_token_same_id_fraction_of_base_vocab": (
            len(same_id) / denominator if denominator else 0.0
        ),
        "special_token_rows": special_token_rows,
        "all_special_token_ids_preserved": all(
            row["same_id"] for row in special_token_rows
        ),
        "serialized_special_added_token_rows": sum(
            bool(row.get("special", False))
            for row in base_data.get("added_tokens", []) or []
        ),
        "invariants": invariants,
    }


def _summary_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# ID-preservation audit",
        "",
        "`IDs kept` is measured from the actual standalone vocabularies or, "
        "for AdaptBPE, from the pinned runtime replacement/expansion spec. No "
        "paper-table value is inferred from a target-name budget formula.",
        "",
        "| Target | Candidate | Artifact | Base rows | Candidate rows | Same token + same ID | IDs kept |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['target']} | {row['label']} | {row['artifact_kind']} | "
            f"{row['base_model_vocab_entries']} | "
            f"{row['candidate_model_vocab_entries']} | "
            f"{row['same_token_same_id_rows']} | "
            f"{100.0 * row['same_token_same_id_fraction_of_base_vocab']:.6f}% |"
        )
    lines.append("")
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
        default="reports/id_preservation_audit_v1/report.json",
    )
    parser.add_argument(
        "--output-markdown",
        default="reports/id_preservation_audit_v1/summary.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_json(args.tokenizer_config)
    lock = read_json(args.input_lock)
    root = Path.cwd()
    rows: list[dict[str, Any]] = []
    for candidate in config["tokenizers"]:
        target = str(candidate["target"])
        source = Path(str(candidate["source"])).expanduser()
        if not source.is_absolute():
            source = root / source
        common = {
            "label": str(candidate["label"]),
            "target": target,
            "method": str(candidate["method"]),
            "source": source,
        }
        if candidate.get("runtime_adapter"):
            spec = Path(str(candidate["adapter_spec"])).expanduser()
            if not spec.is_absolute():
                spec = root / spec
            row = _runtime_adapter_audit(
                **common,
                adapter_spec=spec,
            )
        else:
            row = _physical_audit(
                **common,
                base_source=lock["targets"][target]["resolved_base_dir"],
            )
        rows.append(row)

    output = {
        "schema_version": 1,
        "tokenizer_config": str(Path(args.tokenizer_config).resolve()),
        "tokenizer_config_sha256": sha256_file(args.tokenizer_config),
        "input_lock": str(Path(args.input_lock).resolve()),
        "input_lock_sha256": sha256_file(args.input_lock),
        "rows": rows,
    }
    write_json(args.output, output)
    markdown_path = Path(args.output_markdown)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(_summary_markdown(rows), encoding="utf-8")
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "output_markdown": str(markdown_path.resolve()),
        "audited": [row["label"] for row in rows],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
