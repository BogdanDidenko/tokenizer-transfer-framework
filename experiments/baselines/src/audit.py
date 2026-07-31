from __future__ import annotations

from collections import Counter
from typing import Any

from tokenizer_transfer_framework import load_tokenizer
from tokenizer_transfer_framework.adapt import remove_merges_touching_removed_ids
from tokenizer_transfer_framework.byte_level import decode_byte_level
from tokenizer_transfer_framework.scripts import common_token_class, token_scripts


def _merge_parts(merge) -> tuple[str, str] | None:
    parts = merge.split() if isinstance(merge, str) else list(merge)
    if len(parts) != 2:
        return None
    return str(parts[0]), str(parts[1])


def removal_structure_audit(tokenizer_or_path, removed_ids: set[int]) -> dict[str, Any]:
    loaded = load_tokenizer(tokenizer_or_path)
    vocab = loaded.vocab
    id_to_token = {int(token_id): token for token, token_id in vocab.items()}
    removed_tokens = {
        id_to_token[token_id]
        for token_id in removed_ids
        if token_id in id_to_token
    }
    retained_vocab = {
        token: token_id
        for token, token_id in vocab.items()
        if int(token_id) not in removed_ids
    }
    cleaned_merges = remove_merges_touching_removed_ids(loaded.merges, retained_vocab)

    produced_before: set[str] = set()
    produced_after: set[str] = set()
    component_hits = Counter()
    for merge in loaded.merges:
        parts = _merge_parts(merge)
        if parts is None:
            continue
        left, right = parts
        result = left + right
        produced_before.add(result)
        if left in removed_tokens:
            component_hits["left_removed"] += 1
        if right in removed_tokens:
            component_hits["right_removed"] += 1
        if result in removed_tokens:
            component_hits["result_removed"] += 1
    for merge in cleaned_merges:
        parts = _merge_parts(merge)
        if parts is not None:
            produced_after.add(parts[0] + parts[1])

    orphaned_retained_results = sorted(
        (produced_before & set(retained_vocab)) - produced_after
    )
    removed_id_values = sorted(removed_ids)

    return {
        "vocab_entries_before": len(vocab),
        "removed_entries": len(removed_tokens),
        "retained_entries": len(retained_vocab),
        "removed_id_min": removed_id_values[0] if removed_id_values else None,
        "removed_id_max": removed_id_values[-1] if removed_id_values else None,
        "removed_ids_form_contiguous_suffix": bool(
            removed_id_values
            and removed_id_values
            == list(range(removed_id_values[0], removed_id_values[-1] + 1))
            and removed_id_values[-1] == max(vocab.values())
        ),
        "merges_before": len(loaded.merges),
        "merges_after_three_component_cleanup": len(cleaned_merges),
        "merges_dropped": len(loaded.merges) - len(cleaned_merges),
        "invalid_merge_component_hits": {
            str(key): int(value)
            for key, value in sorted(component_hits.items())
        },
        "orphaned_retained_merge_results": len(orphaned_retained_results),
        "orphaned_retained_examples": orphaned_retained_results[:20],
    }


def vocabulary_id_audit(base_tokenizer_or_path, candidate_tokenizer_or_path) -> dict[str, Any]:
    base = load_tokenizer(base_tokenizer_or_path)
    candidate = load_tokenizer(candidate_tokenizer_or_path)
    base_vocab = base.vocab
    candidate_vocab = candidate.vocab

    overlap = set(base_vocab) & set(candidate_vocab)
    same_id = {token for token in overlap if base_vocab[token] == candidate_vocab[token]}
    moved = overlap - same_id
    removed = set(base_vocab) - set(candidate_vocab)
    added = set(candidate_vocab) - set(base_vocab)

    removed_scripts: Counter[str] = Counter()
    for token in removed:
        decoded = decode_byte_level(token) if base.is_byte_level else token.replace("▁", " ")
        scripts = token_scripts(decoded)
        removed_scripts.update(scripts or [common_token_class(decoded)])

    special_rows = []
    if base.hf is not None and candidate.hf is not None:
        for token in base.hf.all_special_tokens:
            old_id = base.hf.convert_tokens_to_ids(token)
            new_id = candidate.hf.convert_tokens_to_ids(token)
            special_rows.append({
                "token": token,
                "base_id": int(old_id) if old_id is not None else None,
                "candidate_id": int(new_id) if new_id is not None else None,
                "same_id": old_id == new_id,
            })

    denominator = len(base_vocab)
    return {
        "base_model_vocab_entries": len(base_vocab),
        "candidate_model_vocab_entries": len(candidate_vocab),
        "raw_token_overlap": len(overlap),
        "raw_tokens_removed": len(removed),
        "raw_tokens_added": len(added),
        "same_token_same_id_rows": len(same_id),
        "moved_retained_tokens": len(moved),
        "same_token_same_id_fraction_of_base_vocab": (
            len(same_id) / denominator if denominator else 0.0
        ),
        "same_token_same_id_fraction_of_overlap": (
            len(same_id) / len(overlap) if overlap else 0.0
        ),
        "special_token_rows": special_rows,
        "all_special_token_ids_preserved": all(row["same_id"] for row in special_rows),
        "removed_script_counts": {
            str(key): int(value)
            for key, value in sorted(removed_scripts.items())
        },
    }


def selected_slot_id_audit(
    base_tokenizer_or_path,
    candidate_tokenizer_or_path,
    selected_ids: set[int],
) -> dict[str, Any]:
    """Verify the embedding-row invariant for an explicit replacement manifest."""
    base = load_tokenizer(base_tokenizer_or_path)
    candidate = load_tokenizer(candidate_tokenizer_or_path)
    base_by_id = {int(token_id): token for token, token_id in base.vocab.items()}
    candidate_by_id = {
        int(token_id): token for token, token_id in candidate.vocab.items()
    }
    nonselected_ids = set(base_by_id) - set(selected_ids)
    changed_nonselected = sorted(
        token_id
        for token_id in nonselected_ids
        if candidate_by_id.get(token_id) != base_by_id[token_id]
    )
    changed_selected = sum(
        candidate_by_id.get(token_id) != base_by_id.get(token_id)
        for token_id in selected_ids
    )
    return {
        "selected_rows": len(selected_ids),
        "nonselected_rows": len(nonselected_ids),
        "unchanged_nonselected_rows": len(nonselected_ids) - len(changed_nonselected),
        "changed_nonselected_rows": len(changed_nonselected),
        "changed_nonselected_examples": changed_nonselected[:20],
        "all_nonselected_embedding_rows_reusable": not changed_nonselected,
        "changed_selected_rows": int(changed_selected),
        "reusable_embedding_row_fraction": (
            (len(nonselected_ids) - len(changed_nonselected)) / len(base_by_id)
            if base_by_id else 0.0
        ),
    }
