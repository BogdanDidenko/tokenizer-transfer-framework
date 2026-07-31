from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer

from tokenizer_extension.benchmarking import find_unreachable_tokens_tokenization
from tokenizer_extension.extension import extend_tokenizer
from tokenizer_extension.pruning import LeafFrequencyPruner, LeafLastNPruner
from tokenizer_extension.train_vocab_extension import train_vocab_extension

from .audit import vocabulary_id_audit
from .inputs import prepare_inputs
from .io_helpers import read_json, write_json


PRUNERS = {
    "leaf_frequency": LeafFrequencyPruner,
    "leaf_last_id": LeafLastNPruner,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/main.json")
    parser.add_argument("--input-lock", default="artifacts/inputs_lock.json")
    parser.add_argument("--target", choices=["nemotron", "gpt_oss"], required=True)
    parser.add_argument("--pruner", choices=sorted(PRUNERS), default="leaf_frequency")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--budget", type=int)
    parser.add_argument("--output-root", default="artifacts/purason")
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
    corpus = load_corpus(args.corpus)
    corpus_characters = sum(len(text) for text in corpus)

    output_dir = Path(args.output_root) / args.target / args.pruner
    tokenizer_dir = output_dir / "tokenizer"
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(
        base_dir,
        use_fast=True,
        trust_remote_code=True,
    )
    original_length = len(tokenizer)
    original_model_vocab_size = int(tokenizer.vocab_size)

    pruner = PRUNERS[args.pruner]()
    prune_start = time.perf_counter()
    if args.pruner == "leaf_frequency":
        pruner.train(tokenizer, corpus)
    else:
        pruner.train(tokenizer, None)
    tokens_to_prune = pruner.get_tokens_to_prune(tokenizer, n=budget)
    pruner.prune(tokenizer, n=budget)
    prune_seconds = time.perf_counter() - prune_start
    length_after_pruning = len(tokenizer)

    train_start = time.perf_counter()
    extension = train_vocab_extension(
        tokenizer=tokenizer,
        corpus=corpus,
        extension_size=budget,
        is_sentencepiece=False,
    )
    extension_training_seconds = time.perf_counter() - train_start

    extend_start = time.perf_counter()
    tokenizer = extend_tokenizer(
        tokenizer,
        new_vocab=extension["vocab"],
        new_merges=extension["merges"],
        n_tokens=budget,
        keep_added_token_positions=False,
    )
    extension_application_seconds = time.perf_counter() - extend_start
    tokenizer.save_pretrained(tokenizer_dir)

    unreachable_start = time.perf_counter()
    unreachable = find_unreachable_tokens_tokenization(tokenizer)
    unreachable_seconds = time.perf_counter() - unreachable_start
    id_audit = vocabulary_id_audit(base_dir, tokenizer_dir)

    write_json(output_dir / "pruning_order.json", {
        "pruner": args.pruner,
        "budget": budget,
        "tokens_to_prune": tokens_to_prune,
    })
    write_json(output_dir / "continued_bpe_extension.json", {
        "vocab": extension["vocab"],
        "merges": [list(merge) for merge in extension["merges"]],
    })

    report = {
        "schema_version": 1,
        "method": f"purason_{args.pruner}_continued_bpe",
        "citation": "purason-etal-2025-teaching",
        "official_repository": "https://github.com/taidopurason/tokenizer-extension",
        "upstream_commit": "15e9ed7f5f1e736790e977534d9613b1a8bfc82c",
        "target": args.target,
        "base_repo_id": target_config["base_repo_id"],
        "base_revision": target_config["base_revision"],
        "slot_budget": budget,
        "corpus": str(Path(args.corpus).resolve()),
        "corpus_documents": len(corpus),
        "corpus_characters": corpus_characters,
        "original_tokenizer_length": original_length,
        "original_model_vocab_size": original_model_vocab_size,
        "length_after_pruning": length_after_pruning,
        "final_tokenizer_length": len(tokenizer),
        "final_model_vocab_size": int(tokenizer.vocab_size),
        "prune_seconds": prune_seconds,
        "extension_training_seconds": extension_training_seconds,
        "extension_application_seconds": extension_application_seconds,
        "unreachable_audit_seconds": unreachable_seconds,
        "unreachable_tokens": len(unreachable),
        "unreachable_examples": list(unreachable)[:20],
        "id_preservation": id_audit,
    }
    write_json(output_dir / "report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
