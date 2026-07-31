from __future__ import annotations

import argparse
import json
from pathlib import Path

from tokenizer_transfer_framework import (
    cyrillic_predicate,
    load_donor_tokens,
)
from tokenizer_transfer_framework.byte_level import encode_to_byte_level
from transformers import AutoTokenizer

from .inputs import prepare_inputs
from .io_helpers import read_json, write_json


UPSTREAM_COMMIT = "949556e4be73b5c6df105adc68ee12992d4e2c08"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--input-lock", default="artifacts/inputs_lock.json")
    parser.add_argument("--target", choices=["nemotron", "gpt_oss"], required=True)
    parser.add_argument("--budget", type=int)
    parser.add_argument(
        "--fixed-manifest",
        help=(
            "Replacement manifest whose IDs are reused. Omit for the "
            "published expansion setting."
        ),
    )
    parser.add_argument("--output-root", default="artifacts/adaptbpe")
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
    base_model_vocab = base_tokenizer.backend_tokenizer.get_vocab(
        with_added_tokens=False
    )
    removed_token_ids: list[int] = []
    replacement_token_ids: list[int] | None = None
    if args.fixed_manifest:
        manifest = read_json(args.fixed_manifest)
        removed_token_ids = [
            int(row["old_token_id"]) for row in manifest["slots"]
        ]
        if len(removed_token_ids) != budget:
            raise ValueError(
                f"Fixed manifest has {len(removed_token_ids)} rows, expected {budget}"
            )
        replacement_token_ids = removed_token_ids
    removed_id_set = set(removed_token_ids)
    retained_model_tokens = {
        token
        for token, token_id in base_model_vocab.items()
        if int(token_id) not in removed_id_set
    }
    selected: list[dict] = []
    excluded: list[dict] = []
    seen_model_tokens: set[str] = set()
    for donor in donor_tokens:
        pieces = base_tokenizer.backend_tokenizer.pre_tokenizer.pre_tokenize_str(
            donor.raw_text
        )
        model_token = encode_to_byte_level(donor.raw_text)
        if len(pieces) != 1:
            excluded.append({
                **donor.to_dict(),
                "reason": "crosses_target_pretokenizer_boundary",
            })
            continue
        if model_token in retained_model_tokens or model_token in seen_model_tokens:
            excluded.append({
                **donor.to_dict(),
                "reason": "already_in_retained_base_or_duplicate",
            })
            continue
        if (
            model_token not in base_model_vocab
            and len(base_tokenizer.encode(donor.raw_text, add_special_tokens=False)) <= 1
        ):
            excluded.append({
                **donor.to_dict(),
                "reason": "already_single_token",
            })
            continue
        selected.append({
            **donor.to_dict(),
            "model_token": model_token,
        })
        seen_model_tokens.add(model_token)
        if len(selected) == budget:
            break

    if len(selected) != budget:
        raise RuntimeError(
            f"Need {budget} AdaptBPE expansion tokens, found {len(selected)}"
        )

    output_dir = Path(args.output_root) / args.target
    spec = {
        "schema_version": 1,
        "method": (
            "adaptbpe_runtime_fixed_budget"
            if args.fixed_manifest
            else "adaptbpe_runtime_expansion"
        ),
        "method_scope": (
            "Algorithmic port of the official RoBERTa/BART slow-tokenizer "
            "runtime initialization patch to the pinned byte-level fast "
            "tokenizer pre-tokenizer and merge table."
        ),
        "helper_alphabet": (
            "All retained one-symbol byte-level base-vocabulary entries; "
            "this generalizes the official Latin letters/digits/space helper "
            "set so Ukrainian byte strings admit a complete cover."
        ),
        "constraint_match": bool(args.fixed_manifest),
        "constraint_mismatch": (
            None
            if args.fixed_manifest
            else (
                "AdaptBPE appends the domain vocabulary. This arm increases the "
                "model vocabulary instead of replacing rows under a fixed budget."
            )
        ),
        "fixed_manifest": (
            str(Path(args.fixed_manifest).resolve())
            if args.fixed_manifest
            else None
        ),
        "citation": "balde-etal-2024-adaptive",
        "official_repository": "https://github.com/gb-kgp/adaptbpe",
        "upstream_commit": UPSTREAM_COMMIT,
        "target": args.target,
        "base_repo_id": target_config["base_repo_id"],
        "base_revision": target_config["base_revision"],
        "base_source": str(base_dir.resolve()),
        "donor_repo_id": config["donor"]["repo_id"],
        "donor_revision": config["donor"]["revision"],
        "slot_budget": budget if args.fixed_manifest else None,
        "requested_expansion": None if args.fixed_manifest else budget,
        "selected_tokens": len(selected),
        "base_model_vocab_size": int(base_tokenizer.vocab_size),
        "final_model_vocab_size": (
            int(base_tokenizer.vocab_size)
            if args.fixed_manifest
            else int(base_tokenizer.vocab_size) + len(selected)
        ),
        "removed_token_ids": removed_token_ids,
        "replacement_token_ids": replacement_token_ids,
        "donor_model_tokens": [row["model_token"] for row in selected],
        "selected_token_rows": selected,
        "excluded_before_budget": excluded,
    }
    write_json(output_dir / "runtime.json", spec)
    print(json.dumps(
        {
            key: value
            for key, value in spec.items()
            if key not in {
                "donor_model_tokens",
                "removed_token_ids",
                "replacement_token_ids",
                "selected_token_rows",
                "excluded_before_budget",
            }
        },
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
