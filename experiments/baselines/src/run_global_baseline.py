from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer
from tokenizer_transfer_framework import (
    adapt_tokenizer,
    cyrillic_predicate,
    load_donor_tokens,
)

from .audit import (
    removal_structure_audit,
    selected_slot_id_audit,
    vocabulary_id_audit,
)
from .global_removal import (
    CYRILLIC_RESET_GLOBAL_LAST_ID,
    GLOBAL_LAST_ID,
    SCRIPT_AWARE_TARGET_RESET,
    select_global_slots,
    selected_id_set,
    summarize_selected_scripts,
)
from .inputs import prepare_inputs
from .io_helpers import read_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--input-lock", default="artifacts/inputs_lock.json")
    parser.add_argument("--target", choices=["nemotron", "gpt_oss"], required=True)
    parser.add_argument(
        "--mode",
        choices=[
            GLOBAL_LAST_ID,
            CYRILLIC_RESET_GLOBAL_LAST_ID,
            SCRIPT_AWARE_TARGET_RESET,
        ],
        required=True,
    )
    parser.add_argument("--output-root", default="artifacts/global")
    parser.add_argument("--budget", type=int)
    return parser.parse_args()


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

    start = time.perf_counter()
    manifest = select_global_slots(
        base_dir,
        budget,
        mode=args.mode,
        protected_scripts=target_config.get(
            "script_aware_protected_scripts",
            ["Latin", "Greek"],
        ),
    )
    selection_seconds = time.perf_counter() - start
    removed_ids = selected_id_set(manifest)
    pre_audit = removal_structure_audit(base_dir, removed_ids)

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
            "cyrillic"
            if args.mode in {
                CYRILLIC_RESET_GLOBAL_LAST_ID,
                SCRIPT_AWARE_TARGET_RESET,
            }
            else None
        ),
        validate=True,
    )
    build_seconds = time.perf_counter() - build_start
    id_audit = vocabulary_id_audit(base_dir, tokenizer_dir)
    manifest_id_audit = selected_slot_id_audit(base_dir, tokenizer_dir, removed_ids)

    report = {
        "schema_version": 1,
        "target": args.target,
        "mode": args.mode,
        "base_repo_id": target_config["base_repo_id"],
        "base_revision": target_config["base_revision"],
        "donor_repo_id": config["donor"]["repo_id"],
        "donor_revision": config["donor"]["revision"],
        "donor_candidates": len(donor_tokens),
        "donor_candidates_after_target_pretokenizer_filter": len(eligible_donor_tokens),
        "donor_candidates_excluded_by_target_pretokenizer": len(pretokenizer_excluded),
        "donor_pretokenizer_exclusion_examples": pretokenizer_excluded[:20],
        "slot_budget": budget,
        "selection_seconds": selection_seconds,
        "build_seconds": build_seconds,
        "construction": result.info,
        "removal_structure": pre_audit,
        "id_preservation": id_audit,
        "manifest_id_preservation": manifest_id_audit,
    }
    write_json(output_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
