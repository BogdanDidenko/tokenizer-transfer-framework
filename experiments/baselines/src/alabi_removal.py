from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable

from tokenizer_transfer_framework import classify_vocab, load_tokenizer
from tokenizer_transfer_framework.scripts import token_scripts
from tokenizer_transfer_framework.types import Slot, SlotManifest
from transformers import AutoTokenizer

from .global_removal import _repair_script_aware_dependencies


GLOBAL_FREQUENCY = "global_frequency"
CYRILLIC_RESET_FREQUENCY = "cyrillic_reset_plus_frequency"
SUPPORTED_MODES = frozenset({GLOBAL_FREQUENCY, CYRILLIC_RESET_FREQUENCY})


def count_token_ids(
    tokenizer: AutoTokenizer,
    texts: Iterable[str],
    *,
    batch_size: int = 64,
) -> tuple[Counter[int], int, int]:
    """Count base-tokenizer IDs on the adaptation corpus."""
    counts: Counter[int] = Counter()
    batch: list[str] = []
    documents = 0
    characters = 0

    def consume(rows: list[str]) -> None:
        encoded = tokenizer(
            rows,
            add_special_tokens=False,
            padding=False,
            truncation=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        for ids in encoded["input_ids"]:
            counts.update(int(token_id) for token_id in ids)

    for text in texts:
        batch.append(text)
        documents += 1
        characters += len(text)
        if len(batch) == batch_size:
            consume(batch)
            batch = []
    if batch:
        consume(batch)
    return counts, documents, characters


def _merge_rank_index(merges: list) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for rank, merge in enumerate(merges):
        parts = merge.split() if isinstance(merge, str) else list(merge)
        if len(parts) == 2:
            index.setdefault(parts[0] + parts[1], []).append(rank)
    return index


def select_alabi_frequency_slots(
    tokenizer_or_path: str | Path,
    token_counts: Counter[int],
    budget: int,
    *,
    mode: str = CYRILLIC_RESET_FREQUENCY,
    protect_original_prefix: int = 1000,
) -> SlotManifest:
    """Select low-frequency rows using an Alabi-style retention criterion.

    Alabi et al. (2022) retain the most frequent original-tokenizer subwords
    on the adaptation corpus and explicitly add the top 1,000 entries from the
    original tokenizer.  Under our fixed-size replacement protocol, the exact
    complement is selected for replacement: the least frequent eligible rows,
    while the first ``protect_original_prefix`` IDs and all special IDs remain
    protected.

    ``cyrillic_reset_plus_frequency`` keeps the target-script reset and
    insertion stages identical to our controlled script-aware arm, changing
    only the fill-slot selector to corpus frequency.  ``global_frequency`` is
    the literal global frequency variant without a mandatory reset.
    """
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; choose from {sorted(SUPPORTED_MODES)}")
    if budget <= 0:
        raise ValueError("budget must be positive")
    if protect_original_prefix < 0:
        raise ValueError("protect_original_prefix must be non-negative")

    loaded = load_tokenizer(tokenizer_or_path)
    rows = classify_vocab(loaded.vocab, is_byte_level=loaded.is_byte_level)
    special_ids = set(getattr(loaded.hf, "all_special_ids", []) if loaded.hf else [])
    protected_prefix_ids = set(range(protect_original_prefix))
    non_special = [
        row
        for row in rows
        if row["token_id"] not in special_ids
    ]
    eligible = [
        row for row in non_special
        if row["token_id"] not in protected_prefix_ids
    ]
    if budget > len(eligible):
        raise ValueError(f"Requested {budget} slots, only {len(eligible)} are eligible")

    # Alabi-style selection retains high-frequency entries.  We therefore
    # replace the low-frequency complement; descending ID gives deterministic
    # tie-breaking among the many zero-count entries.
    frequency_order = sorted(
        eligible,
        key=lambda row: (
            int(token_counts.get(int(row["token_id"]), 0)),
            -int(row["token_id"]),
        ),
    )

    selected_by_id: dict[int, dict] = {}
    if mode == CYRILLIC_RESET_FREQUENCY:
        # The controlled target reset takes precedence over Alabi's original
        # prefix safeguard.  Otherwise early-ranked Cyrillic character merges
        # survive and can pre-empt the rebuilt space+letter paths (observed on
        # GPT-OSS), making the reconstructed base inventory unreachable.
        selected_by_id = {
            int(row["token_id"]): row
            for row in non_special
            if "Cyrillic" in token_scripts(str(row["decoded"]))
        }
        if len(selected_by_id) > budget:
            raise ValueError(
                f"Cyrillic reset needs {len(selected_by_id)} slots, exceeding budget {budget}"
            )

    for row in frequency_order:
        if len(selected_by_id) == budget:
            break
        selected_by_id.setdefault(int(row["token_id"]), row)
    if len(selected_by_id) != budget:
        raise RuntimeError(
            f"Frequency selection produced {len(selected_by_id)} slots, expected {budget}"
        )

    dependency_safety = None
    if mode == CYRILLIC_RESET_FREQUENCY:
        mandatory_ids = {
            int(row["token_id"])
            for row in non_special
            if "Cyrillic" in token_scripts(str(row["decoded"]))
        }
        selected, dependency_safety = _repair_script_aware_dependencies(
            backend_data=loaded.backend_data,
            rows=rows,
            selected_by_id=selected_by_id,
            fill_pool=frequency_order,
            mandatory_ids=mandatory_ids,
            budget=budget,
        )
    else:
        selected = sorted(
            selected_by_id.values(),
            key=lambda row: (
                int(token_counts.get(int(row["token_id"]), 0)),
                -int(row["token_id"]),
            ),
        )
    merge_index = _merge_rank_index(loaded.merges)
    slots = [
        Slot(
            old_token_id=int(row["token_id"]),
            old_token=str(row["token"]),
            old_token_decoded=str(row["decoded"]),
            scripts=str(row["scripts"]),
            requested_script=mode,
            merge_positions=merge_index.get(str(row["token"]), []),
        )
        for row in selected
    ]

    selected_scripts: Counter[str] = Counter()
    selected_frequency_histogram: Counter[str] = Counter()
    for row in selected:
        selected_scripts.update([str(row["primary_script"])])
        count = int(token_counts.get(int(row["token_id"]), 0))
        selected_frequency_histogram["zero" if count == 0 else "nonzero"] += 1

    return SlotManifest(
        base_source=loaded.source,
        family=loaded.family,
        budget_spec={
            "mode": mode,
            "budget": int(budget),
            "criterion": "least adaptation-corpus token frequency",
            "tie_break": "descending original token ID",
            "protect_original_prefix": int(protect_original_prefix),
            "target_reset_overrides_prefix_protection": (
                mode == CYRILLIC_RESET_FREQUENCY
            ),
            "selected_zero_frequency": int(selected_frequency_histogram["zero"]),
            "selected_nonzero_frequency": int(selected_frequency_histogram["nonzero"]),
            "dependency_safety": dependency_safety,
        },
        slots=slots,
        selected_script_counts={
            str(key): int(value)
            for key, value in sorted(selected_scripts.items())
        },
        available_script_counts={},
        merge_positions_available=True,
        warnings=[],
    )


def selected_id_set(manifest: SlotManifest) -> set[int]:
    return {int(slot.old_token_id) for slot in manifest.slots}
