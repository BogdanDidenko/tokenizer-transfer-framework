from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer

from .audit import vocabulary_id_audit
from .inputs import prepare_inputs
from .io_helpers import read_json, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--input-lock", default="artifacts/inputs_lock.json")
    parser.add_argument("--target", choices=["nemotron", "gpt_oss"], required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output-root", default="artifacts/retrained")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_json(args.config)
    lock_path = Path(args.input_lock)
    lock = read_json(lock_path) if lock_path.exists() else prepare_inputs(args.config, lock_path)
    target_config = config["targets"][args.target]
    base_dir = Path(lock["targets"][args.target]["resolved_base_dir"])
    corpus = [
        str(json.loads(line)["text"])
        for line in Path(args.corpus).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    base = AutoTokenizer.from_pretrained(
        base_dir,
        use_fast=True,
        trust_remote_code=True,
    )
    base_tokenizer_data = read_json(base_dir / "tokenizer.json")
    non_special_added_rows = [
        row
        for row in base_tokenizer_data.get("added_tokens", [])
        if not bool(row.get("special", False))
    ]
    # `train_new_from_iterator` places rows marked as special inside the new
    # BPE model vocabulary, but re-registers non-special added-token rows
    # outside it.  Matching `base.vocab_size` therefore does not in general
    # match the base tokenizer's active ID space: it produced +6 IDs for
    # Nemotron and -21 for GPT-OSS.  Budget the BPE model so that the final
    # model-plus-added-token ID space, which determines the embedding rows a
    # model must expose, exactly matches the base tokenizer length.
    requested_model_vocab_size = len(base) - len(non_special_added_rows)
    if requested_model_vocab_size <= 0:
        raise ValueError("Non-positive model vocabulary budget")
    output_dir = Path(args.output_root) / args.target
    tokenizer_dir = output_dir / "tokenizer"
    output_dir.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    retrained = base.train_new_from_iterator(
        corpus,
        vocab_size=requested_model_vocab_size,
        length=len(corpus),
    )
    training_seconds = time.perf_counter() - start
    if len(retrained) != len(base):
        raise RuntimeError(
            "Fresh tokenizer does not match the base active-ID budget: "
            f"{len(retrained):,} != {len(base):,}. The target's added-token "
            "registration semantics require an explicit construction rule."
        )
    retrained.save_pretrained(tokenizer_dir)
    id_audit = vocabulary_id_audit(base_dir, tokenizer_dir)

    report = {
        "schema_version": 1,
        "method": "same_size_fresh_bpe",
        "target": args.target,
        "base_repo_id": target_config["base_repo_id"],
        "base_revision": target_config["base_revision"],
        "corpus": str(Path(args.corpus).resolve()),
        "corpus_documents": len(corpus),
        "corpus_characters": sum(len(text) for text in corpus),
        "budget_definition": (
            "total active tokenizer ID space (BPE model plus added-token rows)"
        ),
        "base_model_vocab_size": int(base.vocab_size),
        "base_non_special_added_token_rows": len(non_special_added_rows),
        "requested_model_vocab_size": requested_model_vocab_size,
        "base_tokenizer_length": len(base),
        "final_tokenizer_length": len(retrained),
        "final_model_vocab_size": int(retrained.vocab_size),
        "training_seconds": training_seconds,
        "id_preservation": id_audit,
    }
    write_json(output_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
