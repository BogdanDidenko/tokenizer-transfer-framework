from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from tokenizer_transfer_framework import (
    adapt_tokenizer,
    cyrillic_predicate,
    load_donor_tokens,
)
from transformers import AutoTokenizer

from .alabi_removal import (
    CYRILLIC_RESET_FREQUENCY,
    GLOBAL_FREQUENCY,
    count_token_ids,
    select_alabi_frequency_slots,
    selected_id_set,
)
from .audit import (
    removal_structure_audit,
    selected_slot_id_audit,
    vocabulary_id_audit,
)
from .global_removal import summarize_selected_scripts
from .inputs import prepare_inputs
from .io_helpers import read_json, sha256_file, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--input-lock", default="artifacts/inputs_lock.json")
    parser.add_argument("--target", choices=["nemotron", "gpt_oss"], required=True)
    parser.add_argument(
        "--mode",
        choices=[GLOBAL_FREQUENCY, CYRILLIC_RESET_FREQUENCY],
        default=CYRILLIC_RESET_FREQUENCY,
    )
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--protect-original-prefix", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output-root", default="artifacts/alabi")
    return parser.parse_args()


def load_corpus(path: str | Path) -> list[str]:
    return [
        str(json.loads(line)["text"])
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    args = parse_args()
    config = read_json(args.config)
    lock_path = Path(args.input_lock)
    lock = read_json(lock_path) if lock_path.exists() else prepare_inputs(args.config, lock_path)
    target_config = config["targets"][args.target]
    target_lock = lock["targets"][args.target]
    budget = int(args.budget or target_config["slot_budget"])
    base_dir = Path(target_lock["resolved_base_dir"])
    donor_file = Path(lock["donor"]["resolved_file"])
    corpus_path = Path(args.corpus)
    corpus = load_corpus(corpus_path)

    donor_vocab = json.loads(donor_file.read_text(encoding="utf-8"))["model"]["vocab"]
    donor_tokens = load_donor_tokens(
        donor_vocab,
        keep=cyrillic_predicate,
        min_surface_len=int(config["donor"]["minimum_surface_length"]),
    )
    base_tokenizer = AutoTokenizer.from_pretrained(
        base_dir,
        use_fast=True,
        trust_remote_code=True,
    )
    eligible_donor_tokens = []
    pretokenizer_excluded = []
    for donor in donor_tokens:
        pieces = base_tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str(
            donor.raw_text
        )
        if len(pieces) == 1:
            eligible_donor_tokens.append(donor)
        else:
            pretokenizer_excluded.append({
                **donor.to_dict(),
                "reason": "crosses_target_pretokenizer_boundary",
                "pretokenized_pieces": [piece for piece, _ in pieces],
            })

    output_dir = Path(args.output_root) / args.target / args.mode
    tokenizer_dir = output_dir / "tokenizer"
    output_dir.mkdir(parents=True, exist_ok=True)

    count_start = time.perf_counter()
    token_counts, corpus_documents, corpus_characters = count_token_ids(
        base_tokenizer,
        corpus,
        batch_size=args.batch_size,
    )
    count_seconds = time.perf_counter() - count_start

    selection_start = time.perf_counter()
    manifest = select_alabi_frequency_slots(
        base_dir,
        token_counts,
        budget,
        mode=args.mode,
        protect_original_prefix=args.protect_original_prefix,
    )
    selection_seconds = time.perf_counter() - selection_start
    removed_ids = selected_id_set(manifest)
    pre_audit = removal_structure_audit(base_dir, removed_ids)

    write_json(output_dir / "frequency_counts.json", {
        "corpus": str(corpus_path.resolve()),
        "corpus_sha256": sha256_file(corpus_path),
        "corpus_documents": corpus_documents,
        "corpus_characters": corpus_characters,
        "nonzero_token_ids": len(token_counts),
        "counts_by_token_id": {
            str(token_id): int(count)
            for token_id, count in sorted(token_counts.items())
        },
    })
    write_json(output_dir / "manifest.json", {
        **manifest.report(),
        "selected_script_counts_surface_multilabel": summarize_selected_scripts(manifest.slots),
        "slots": manifest.to_rows(),
    })

    build_start = time.perf_counter()
    result = adapt_tokenizer(
        base_dir,
        eligible_donor_tokens,
        manifest,
        out_dir=tokenizer_dir,
        insertion="bpe_guided",
        target_script_base_rebuild=(
            "cyrillic" if args.mode == CYRILLIC_RESET_FREQUENCY else None
        ),
        validate=True,
    )
    build_seconds = time.perf_counter() - build_start
    id_audit = vocabulary_id_audit(base_dir, tokenizer_dir)
    manifest_id_audit = selected_slot_id_audit(base_dir, tokenizer_dir, removed_ids)

    report = {
        "schema_version": 1,
        "method": "alabi_style_frequency_selection_plus_bpe_guided_insertion",
        "method_scope": (
            "Alabi et al. (2022) frequency-retention criterion operationalized "
            "under this paper's fixed slot budget; donor insertion is held "
            "identical to the controlled surgery arms."
        ),
        "citation": "alabi-etal-2022-adapting",
        "target": args.target,
        "mode": args.mode,
        "base_repo_id": target_config["base_repo_id"],
        "base_revision": target_config["base_revision"],
        "donor_repo_id": config["donor"]["repo_id"],
        "donor_revision": config["donor"]["revision"],
        "slot_budget": budget,
        "protect_original_prefix": args.protect_original_prefix,
        "target_reset_overrides_prefix_protection": (
            args.mode == CYRILLIC_RESET_FREQUENCY
        ),
        "corpus": str(corpus_path.resolve()),
        "corpus_sha256": sha256_file(corpus_path),
        "corpus_documents": corpus_documents,
        "corpus_characters": corpus_characters,
        "count_seconds": count_seconds,
        "selection_seconds": selection_seconds,
        "build_seconds": build_seconds,
        "donor_candidates": len(donor_tokens),
        "donor_candidates_after_target_pretokenizer_filter": len(eligible_donor_tokens),
        "donor_candidates_excluded_by_target_pretokenizer": len(pretokenizer_excluded),
        "donor_pretokenizer_exclusion_examples": pretokenizer_excluded[:20],
        "construction": result.info,
        "removal_structure": pre_audit,
        "id_preservation": id_audit,
        "manifest_id_preservation": manifest_id_audit,
    }
    write_json(output_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
