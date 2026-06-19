"""``select_replacement_slots`` — pick vocab positions to free for donor tokens.

Selection policy by backend family:
  * Byte-level BPE (GPT-2 / Llama / Nemotron / GPT-OSS): for each requested
    script, take the rarest tokens, i.e. those with the highest ids ("from the
    end"). Higher ids generally correspond to later-added merges. Merge
    positions (ranks producing each token) are reported when discoverable.
  * SentencePiece / Unigram (e.g. Gemma): take the longest tokens per script.
    Merge positions are reported as multiple/unavailable depending on backend.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .loading import load_tokenizer
from .scripts import (
    DEFAULT_PROTECTED_SCRIPTS,
    DEFAULT_REMOVABLE_SCRIPTS,
    classify_vocab,
)
from .types import Slot, SlotManifest

# Sentinels that mean "free every removable (non-protected) slot".
_ALL_REMOVABLE_SPEC = {None, "all", "all_non_latin", "all_removable"}


def _build_merge_rank_index(merges: list) -> dict[str, list[int]]:
    """Map a merge result token -> list of ranks that produce it."""
    index: dict[str, list[int]] = {}
    for rank, merge in enumerate(merges):
        if isinstance(merge, str):
            parts = merge.split(" ")
        else:
            parts = list(merge)
        if len(parts) != 2:
            continue
        left, right = parts
        index.setdefault(left + right, []).append(rank)
    return index


def select_replacement_slots(
    tokenizer_or_path: Any,
    script_budget_spec: Any = None,
    *,
    protected_scripts=DEFAULT_PROTECTED_SCRIPTS,
    removable_scripts=DEFAULT_REMOVABLE_SCRIPTS,
) -> SlotManifest:
    """Select vocabulary slots to free.

    ``script_budget_spec`` accepts:
      * ``None`` / ``"all_non_latin"`` / ``"all_removable"`` — every removable
        non-protected slot (the workshop default);
      * a dict / JSON object like ``{"Han": 1000, "Arabic": 500}`` — at most
        that many rarest tokens per writing system. A value of ``"all"`` or a
        negative number means "all available of that script".
    """
    loaded = load_tokenizer(tokenizer_or_path)
    is_byte_level = loaded.is_byte_level

    classified = classify_vocab(
        loaded.vocab,
        is_byte_level=is_byte_level,
        protected_scripts=protected_scripts,
        removable_scripts=removable_scripts,
    )
    removable_rows = [r for r in classified if r["removable"]]

    # Group removable tokens by primary script.
    by_script: dict[str, list[dict]] = {}
    for row in removable_rows:
        by_script.setdefault(row["primary_script"], []).append(row)

    available_counts = {k: len(v) for k, v in sorted(by_script.items())}

    # Ordering per family: byte-level -> rarest (highest id) first;
    # sentencepiece -> longest decoded surface first.
    def order(rows: list[dict]) -> list[dict]:
        if is_byte_level:
            return sorted(rows, key=lambda r: r["token_id"], reverse=True)
        return sorted(rows, key=lambda r: (len(r["decoded"]), r["token_id"]), reverse=True)

    # Resolve the budget into a per-script request.
    warnings: list[str] = []
    is_all_spec = script_budget_spec is None or (
        isinstance(script_budget_spec, str) and script_budget_spec in _ALL_REMOVABLE_SPEC
    )
    global_all_order = False
    if is_all_spec:
        requests = {script: None for script in by_script}  # None => all
        budget_spec_record: dict[str, Any] = {"mode": "all_removable"}
        global_all_order = True
    elif isinstance(script_budget_spec, dict):
        requests = {}
        budget_spec_record = dict(script_budget_spec)
        for script, count in script_budget_spec.items():
            if script not in by_script:
                warnings.append(f"Requested script '{script}' has no removable tokens.")
                continue
            requests[script] = count
    else:
        raise TypeError(
            "script_budget_spec must be a dict like {'Han': 1000}, or one of "
            f"{sorted(s for s in _ALL_REMOVABLE_SPEC if s)}; got {script_budget_spec!r}"
        )

    # Merge-position discovery.
    merge_index = _build_merge_rank_index(loaded.merges)
    if is_byte_level:
        merge_positions_available = True
    elif loaded.merges:
        merge_positions_available = True
        warnings.append(
            "SentencePiece-style backend exposes a merge table, but a token may "
            "be produced by multiple merges; treat merge positions as advisory."
        )
    else:
        merge_positions_available = False
        warnings.append(
            "Backend has no merge table (Unigram); merge positions are unavailable."
        )

    slots: list[Slot] = []

    def append_slot(row: dict, script: str) -> None:
        merge_positions = (
            merge_index.get(row["token"], []) if merge_positions_available else None
        )
        slots.append(Slot(
            old_token_id=row["token_id"],
            old_token=row["token"],
            old_token_decoded=row["decoded"],
            scripts=row["scripts"],
            requested_script=script,
            merge_positions=merge_positions,
        ))

    if global_all_order:
        # The workshop default mirrors the existing notebooks: take every
        # removable token in one global rarest/highest-id pass for byte-level
        # BPE, rather than grouping by writing system first.
        for row in order(removable_rows):
            append_slot(row, row["primary_script"])
    else:
        for script, rows in by_script.items():
            if script not in requests:
                continue
            count = requests[script]
            ordered = order(rows)
            if count is None or (isinstance(count, str) and count == "all") or (
                isinstance(count, int) and count < 0
            ):
                chosen = ordered
            else:
                count = int(count)
                chosen = ordered[:count]
                if count > len(ordered):
                    warnings.append(
                        f"Requested {count} '{script}' tokens but only "
                        f"{len(ordered)} are available."
                    )
            for row in chosen:
                append_slot(row, script)

    selected_counts = Counter(s.requested_script for s in slots)

    return SlotManifest(
        base_source=loaded.source,
        family=loaded.family,
        budget_spec=budget_spec_record,
        slots=slots,
        selected_script_counts={str(k): int(v) for k, v in sorted(selected_counts.items())},
        available_script_counts=available_counts,
        merge_positions_available=merge_positions_available,
        warnings=warnings,
    )
