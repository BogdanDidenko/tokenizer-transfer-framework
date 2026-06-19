"""``analyze_tokenizer`` — a structured report about any tokenizer."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .loading import load_tokenizer
from .scripts import (
    DEFAULT_PROTECTED_SCRIPTS,
    DEFAULT_REMOVABLE_SCRIPTS,
    classify_vocab,
)
from .types import TokenizerReport


def analyze_tokenizer(
    tokenizer_or_path: Any,
    *,
    protected_scripts=DEFAULT_PROTECTED_SCRIPTS,
    removable_scripts=DEFAULT_REMOVABLE_SCRIPTS,
) -> TokenizerReport:
    """Inspect a tokenizer and return a :class:`TokenizerReport`.

    Reports the backend family (byte-level BPE vs SentencePiece/Unigram), sizes
    (``len(tokenizer)``, model vocab, merges), special/added tokens, per-writing
    -system token counts, and protected/removable counts under the given policy.
    """
    loaded = load_tokenizer(tokenizer_or_path)

    vocab = loaded.vocab
    merges = loaded.merges
    notes: list[str] = []

    classified = classify_vocab(
        vocab,
        is_byte_level=loaded.is_byte_level,
        protected_scripts=protected_scripts,
        removable_scripts=removable_scripts,
    )

    script_counts = Counter(row["primary_script"] for row in classified)
    removable_rows = [r for r in classified if r["removable"]]
    protected_rows = [r for r in classified if r["protected"]]
    removable_script_counts = Counter(r["primary_script"] for r in removable_rows)

    if loaded.hf is not None:
        len_tokenizer = len(loaded.hf)
        vocab_size = getattr(loaded.hf, "vocab_size", len(vocab))
        special_tokens = dict(getattr(loaded.hf, "special_tokens_map", {}) or {})
        num_special = len(getattr(loaded.hf, "all_special_tokens", []) or [])
    else:
        len_tokenizer = len(loaded)
        vocab_size = len(vocab)
        special_tokens = {}
        num_special = 0
        notes.append(
            "No fast tokenizer could be built; special-token counts are "
            "derived from the raw tokenizer.json only."
        )

    if loaded.is_sentencepiece_like:
        notes.append(
            "SentencePiece/Unigram-style backend: merge positions may be "
            "multiple or unavailable; exact-raw-token patching is not "
            "implemented for this family."
        )

    return TokenizerReport(
        source=loaded.source,
        family=loaded.family,
        model_type=loaded.family_evidence.get("model_type", ""),
        is_byte_level_bpe=loaded.is_byte_level,
        is_sentencepiece_like=loaded.is_sentencepiece_like,
        len_tokenizer=len_tokenizer,
        vocab_size=int(vocab_size),
        model_vocab_entries=len(vocab),
        merges_count=len(merges),
        num_special_tokens=num_special,
        num_added_tokens=len(loaded.added_tokens),
        special_tokens=special_tokens,
        script_counts={str(k): int(v) for k, v in sorted(script_counts.items())},
        removable_count=len(removable_rows),
        protected_count=len(protected_rows),
        removable_script_counts={
            str(k): int(v) for k, v in sorted(removable_script_counts.items())
        },
        family_evidence=loaded.family_evidence,
        notes=notes,
    )
