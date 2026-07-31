from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from .io_helpers import read_json, sha256_file, write_json


TARGETS = ("nemotron", "gpt_oss")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transfer a prefix of merges from a freshly trained target-native "
            "Ukrainian byte-level BPE into exactly the IDs selected by the "
            "script-aware arm. Donor merges are appended unchanged: no "
            "target-guided split repair is performed."
        )
    )
    parser.add_argument(
        "--input-lock",
        default="artifacts/inputs_lock.json",
    )
    parser.add_argument(
        "--target",
        choices=TARGETS,
        required=True,
    )
    parser.add_argument(
        "--guided-artifact-root",
        default="artifacts/global_donor_id",
        help=(
            "Artifact root whose final script-aware manifest defines the "
            "fixed replacement-ID set."
        ),
    )
    parser.add_argument(
        "--donor-root",
        default="artifacts/retrained",
        help=(
            "Fresh Ukrainian byte-level BPE tokenizers trained from each "
            "target tokenizer with train_new_from_iterator."
        ),
    )
    parser.add_argument(
        "--output-root",
        default="artifacts/direct_merge_transfer",
    )
    return parser.parse_args()


def _merge_parts(merge: Any) -> tuple[str, str]:
    if isinstance(merge, list) and len(merge) == 2:
        return str(merge[0]), str(merge[1])
    if isinstance(merge, str):
        parts = merge.split(" ", 1)
        if len(parts) == 2:
            return parts[0], parts[1]
    raise ValueError(f"Unsupported BPE merge entry: {merge!r}")


def _clean_target_merges(
    merges: list[Any],
    retained_tokens: set[str],
) -> tuple[list[list[str]], dict[str, int]]:
    kept: list[list[str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    dropped_missing_component = 0
    dropped_missing_output = 0
    dropped_duplicate_pair = 0
    for merge in merges:
        left, right = _merge_parts(merge)
        output = left + right
        if left not in retained_tokens or right not in retained_tokens:
            dropped_missing_component += 1
            continue
        if output not in retained_tokens:
            dropped_missing_output += 1
            continue
        pair = (left, right)
        if pair in seen_pairs:
            dropped_duplicate_pair += 1
            continue
        kept.append([left, right])
        seen_pairs.add(pair)
    return kept, {
        "kept": len(kept),
        "dropped_missing_component": dropped_missing_component,
        "dropped_missing_output": dropped_missing_output,
        "dropped_duplicate_pair": dropped_duplicate_pair,
    }


def build_direct_merge_transfer(
    base_data: dict[str, Any],
    donor_data: dict[str, Any],
    replacement_ids: list[int],
) -> tuple[dict[str, Any], dict[str, Any]]:
    if base_data["model"]["type"] != "BPE":
        raise TypeError("Target must use a BPE model")
    if donor_data["model"]["type"] != "BPE":
        raise TypeError("Donor must use a BPE model")

    base_vocab = {
        str(token): int(token_id)
        for token, token_id in base_data["model"]["vocab"].items()
    }
    if len(set(replacement_ids)) != len(replacement_ids):
        raise ValueError("Replacement IDs must be unique")
    base_by_id = {token_id: token for token, token_id in base_vocab.items()}
    missing_ids = sorted(set(replacement_ids) - set(base_by_id))
    if missing_ids:
        raise ValueError(f"Replacement IDs absent from target vocab: {missing_ids[:5]}")

    removed_tokens = {base_by_id[token_id] for token_id in replacement_ids}
    candidate_vocab = {
        token: token_id
        for token, token_id in base_vocab.items()
        if token_id not in set(replacement_ids)
    }
    current_tokens = set(candidate_vocab)
    cleaned_merges, cleanup = _clean_target_merges(
        list(base_data["model"]["merges"]),
        current_tokens,
    )
    candidate_merges = list(cleaned_merges)
    seen_pairs = {tuple(merge) for merge in candidate_merges}

    slots = iter(replacement_ids)
    inserted: list[dict[str, Any]] = []
    donor_merges_appended = 0
    donor_merges_duplicate_pair = 0
    donor_merges_missing_component = 0
    donor_existing_outputs_enabled = 0
    donor_merges_examined = 0

    for donor_rank, merge in enumerate(donor_data["model"]["merges"]):
        if len(inserted) == len(replacement_ids):
            break
        donor_merges_examined += 1
        left, right = _merge_parts(merge)
        output = left + right
        if left not in current_tokens or right not in current_tokens:
            donor_merges_missing_component += 1
            continue

        pair = (left, right)
        if pair in seen_pairs:
            donor_merges_duplicate_pair += 1
            continue

        if output not in current_tokens:
            token_id = next(slots)
            candidate_vocab[output] = token_id
            current_tokens.add(output)
            inserted.append({
                "token": output,
                "token_id": token_id,
                "donor_merge_rank": donor_rank,
                "left": left,
                "right": right,
            })
        else:
            donor_existing_outputs_enabled += 1

        candidate_merges.append([left, right])
        seen_pairs.add(pair)
        donor_merges_appended += 1

    if len(inserted) != len(replacement_ids):
        raise RuntimeError(
            "Donor merge prefix did not fill the fixed slot budget: "
            f"{len(inserted)}/{len(replacement_ids)}"
        )
    if len(candidate_vocab) != len(base_vocab):
        raise RuntimeError(
            f"Vocabulary size changed: {len(base_vocab)} -> {len(candidate_vocab)}"
        )
    if len(set(candidate_vocab.values())) != len(candidate_vocab):
        raise RuntimeError("Candidate vocabulary has duplicate numeric IDs")

    candidate_data = copy.deepcopy(base_data)
    candidate_data["model"]["vocab"] = candidate_vocab
    candidate_data["model"]["merges"] = candidate_merges
    candidate_data["model"]["ignore_merges"] = True

    # Use the pinned Rust backend as a serialization validity check.
    Tokenizer.from_str(json.dumps(candidate_data, ensure_ascii=False))

    report = {
        "schema_version": 1,
        "method": "direct_target_native_ukrainian_merge_transfer",
        "target_merge_policy": (
            "clean retained target merges, then append donor merges in donor "
            "rank order without target-guided split repair"
        ),
        "slot_budget": len(replacement_ids),
        "removed_target_tokens": len(removed_tokens),
        "inserted_tokens": len(inserted),
        "inserted": inserted,
        "target_merge_cleanup": cleanup,
        "donor_merges_examined": donor_merges_examined,
        "donor_merges_appended": donor_merges_appended,
        "donor_merges_duplicate_pair": donor_merges_duplicate_pair,
        "donor_merges_missing_component": donor_merges_missing_component,
        "donor_existing_outputs_enabled": donor_existing_outputs_enabled,
        "merges_after": len(candidate_merges),
        "model_vocab_entries": len(candidate_vocab),
        "ignore_merges_default": True,
        "bpe_guided_repair": False,
    }
    return candidate_data, report


def _write_tokenizer_variant(
    template_dir: Path,
    destination: Path,
    tokenizer_data: dict[str, Any],
) -> None:
    if destination.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing artifact directory: {destination}"
        )
    shutil.copytree(template_dir, destination)
    write_json(destination / "tokenizer.json", tokenizer_data)


def _vocabulary_id_audit(
    base_data: dict[str, Any],
    candidate_data: dict[str, Any],
) -> dict[str, Any]:
    base_vocab = {
        str(token): int(token_id)
        for token, token_id in base_data["model"]["vocab"].items()
    }
    candidate_vocab = {
        str(token): int(token_id)
        for token, token_id in candidate_data["model"]["vocab"].items()
    }
    overlap = set(base_vocab) & set(candidate_vocab)
    same_id = {
        token
        for token in overlap
        if base_vocab[token] == candidate_vocab[token]
    }
    moved = overlap - same_id
    return {
        "base_model_vocab_entries": len(base_vocab),
        "candidate_model_vocab_entries": len(candidate_vocab),
        "raw_token_overlap": len(overlap),
        "raw_tokens_removed": len(set(base_vocab) - set(candidate_vocab)),
        "raw_tokens_added": len(set(candidate_vocab) - set(base_vocab)),
        "same_token_same_id_rows": len(same_id),
        "moved_retained_tokens": len(moved),
        "same_token_same_id_fraction_of_base_vocab": (
            len(same_id) / len(base_vocab) if base_vocab else 0.0
        ),
        "same_token_same_id_fraction_of_overlap": (
            len(same_id) / len(overlap) if overlap else 0.0
        ),
    }


def main() -> None:
    args = parse_args()
    root = Path.cwd()
    lock = read_json(root / args.input_lock)
    target = str(args.target)

    base_dir = Path(lock["targets"][target]["resolved_base_dir"])
    base_path = base_dir / "tokenizer.json"
    donor_dir = root / args.donor_root / target / "tokenizer"
    donor_path = donor_dir / "tokenizer.json"
    guided_dir = (
        root
        / args.guided_artifact_root
        / target
        / "script_aware_target_reset"
        / "tokenizer"
    )
    guided_info_path = guided_dir / "tokenizer_surgery_info.json"

    base_data = read_json(base_path)
    donor_data = read_json(donor_path)
    guided_info = read_json(guided_info_path)
    replacement_ids = [
        int(row["token_id"])
        for row in guided_info["inserted_bpe_tokens"]
    ]

    started = time.perf_counter()
    candidate_data, construction = build_direct_merge_transfer(
        base_data,
        donor_data,
        replacement_ids,
    )
    build_seconds = time.perf_counter() - started

    output_dir = root / args.output_root / target
    true_dir = output_dir / "tokenizer"
    false_dir = output_dir / "tokenizer_ignore_merges_false"
    _write_tokenizer_variant(guided_dir, true_dir, candidate_data)

    false_data = copy.deepcopy(candidate_data)
    false_data["model"]["ignore_merges"] = False
    Tokenizer.from_str(json.dumps(false_data, ensure_ascii=False))
    _write_tokenizer_variant(guided_dir, false_dir, false_data)

    artifact_info = {
        **construction,
        "target": target,
        "base_tokenizer": str(base_path.resolve()),
        "base_tokenizer_sha256": sha256_file(base_path),
        "donor_tokenizer": str(donor_path.resolve()),
        "donor_tokenizer_sha256": sha256_file(donor_path),
        "replacement_id_source": str(guided_info_path.resolve()),
        "replacement_id_source_sha256": sha256_file(guided_info_path),
        "build_seconds": build_seconds,
        "true_tokenizer_sha256": sha256_file(true_dir / "tokenizer.json"),
        "false_tokenizer_sha256": sha256_file(false_dir / "tokenizer.json"),
        "id_preservation": _vocabulary_id_audit(base_data, candidate_data),
    }
    write_json(output_dir / "report.json", artifact_info)
    write_json(true_dir / "direct_merge_transfer_info.json", artifact_info)
    write_json(false_dir / "direct_merge_transfer_info.json", artifact_info)
    reachability_manifest = {
        "method": artifact_info["method"],
        "inserted_bpe_tokens": construction["inserted"],
        "replacements": [],
        "model_ignore_merges_default": True,
    }
    write_json(true_dir / "tokenizer_surgery_info.json", reachability_manifest)
    write_json(
        false_dir / "tokenizer_surgery_info.json",
        {
            **reachability_manifest,
            "model_ignore_merges_default": False,
        },
    )
    print(json.dumps(
        {
            key: value
            for key, value in artifact_info.items()
            if key != "inserted"
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
