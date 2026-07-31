from __future__ import annotations

import copy
import json
from collections import Counter
from typing import Iterable

from tokenizers import Tokenizer

from tokenizer_transfer_framework import classify_vocab, load_tokenizer
from tokenizer_transfer_framework.adapt import remove_merges_touching_removed_ids
from tokenizer_transfer_framework.scripts import token_scripts
from tokenizer_transfer_framework.types import Slot, SlotManifest


GLOBAL_LAST_ID = "global_last_id"
CYRILLIC_RESET_GLOBAL_LAST_ID = "cyrillic_reset_plus_global_last_id"
SCRIPT_AWARE_TARGET_RESET = "script_aware_target_reset"
SUPPORTED_MODES = frozenset(
    {
        GLOBAL_LAST_ID,
        CYRILLIC_RESET_GLOBAL_LAST_ID,
        SCRIPT_AWARE_TARGET_RESET,
    }
)


def _merge_rank_index(merges: list) -> dict[str, list[int]]:
    index: dict[str, list[int]] = {}
    for rank, merge in enumerate(merges):
        parts = merge.split() if isinstance(merge, str) else list(merge)
        if len(parts) == 2:
            index.setdefault(parts[0] + parts[1], []).append(rank)
    return index


def _merge_parts(merge) -> tuple[str, str] | None:
    parts = merge.split() if isinstance(merge, str) else list(merge)
    if len(parts) != 2:
        return None
    return str(parts[0]), str(parts[1])


def _strict_broken_retained_tokens(
    backend_data: dict,
    selected_ids: set[int],
) -> list[str]:
    """Return retained model keys broken by the proposed removal manifest.

    This uses the same pinned Rust BPE backend protocol as the paper-facing
    reachability audit: model-level tokenization with ``ignore_merges=false``.
    Added-token contents are outside this model-vocabulary scope.
    """
    candidate_data = copy.deepcopy(backend_data)
    base_vocab = {
        str(token): int(token_id)
        for token, token_id in candidate_data["model"]["vocab"].items()
    }
    retained_vocab = {
        token: token_id
        for token, token_id in base_vocab.items()
        if token_id not in selected_ids
    }
    candidate_data["model"]["vocab"] = retained_vocab
    candidate_data["model"]["merges"] = remove_merges_touching_removed_ids(
        candidate_data["model"].get("merges", []),
        retained_vocab,
    )
    candidate_data["added_tokens"] = [
        row
        for row in candidate_data.get("added_tokens", [])
        if int(row.get("id", -1)) not in selected_ids
    ]
    added_contents = {
        str(row.get("content", ""))
        for row in candidate_data.get("added_tokens", [])
    }

    backend = Tokenizer.from_str(json.dumps(candidate_data, ensure_ascii=False))
    if not hasattr(backend.model, "ignore_merges"):
        raise TypeError("Dependency-safe selection requires a BPE ignore_merges flag")
    backend.model.ignore_merges = False

    broken: list[str] = []
    for token, expected_id in sorted(
        retained_vocab.items(),
        key=lambda row: (row[1], row[0]),
    ):
        if token in added_contents:
            continue
        pieces = backend.model.tokenize(token)
        if (
            [int(piece.id) for piece in pieces] != [int(expected_id)]
            or [str(piece.value) for piece in pieces] != [token]
        ):
            broken.append(token)
    return broken


def _repair_script_aware_dependencies(
    *,
    backend_data: dict,
    rows: list[dict],
    selected_by_id: dict[int, dict],
    fill_pool: list[dict],
    mandatory_ids: set[int],
    budget: int,
) -> tuple[list[dict], dict]:
    """Repair a script-aware manifest until no retained BPE key is broken.

    Optional candidates that are required by a retained token are restored and
    replaced by the next eligible descending-ID candidate. If a mandatory
    target-reset row causes the break, the retained dependent is added to the
    removal closure instead; target reset therefore never gets silently
    weakened.
    """
    vocab = {
        str(token): int(token_id)
        for token, token_id in backend_data["model"]["vocab"].items()
    }
    row_by_token = {str(row["token"]): row for row in rows}
    producing_rules: dict[str, list[tuple[str, str]]] = {}
    for merge in backend_data["model"].get("merges", []):
        parts = _merge_parts(merge)
        if parts is None:
            continue
        left, right = parts
        producing_rules.setdefault(left + right, []).append((left, right))

    rejected_optional_ids: set[int] = set()
    closure_added_ids: set[int] = set()
    restored_ids: set[int] = set()
    iterations = 0

    while True:
        iterations += 1
        if iterations > 100:
            raise RuntimeError("Dependency-safe selection did not converge in 100 iterations")

        selected_ids = set(selected_by_id)
        selected_tokens = {
            token
            for token, token_id in vocab.items()
            if token_id in selected_ids
        }
        broken = _strict_broken_retained_tokens(backend_data, selected_ids)
        if not broken:
            if len(selected_by_id) != budget:
                raise RuntimeError(
                    "Dependency-safe selection converged at the wrong budget: "
                    f"{len(selected_by_id)} != {budget}"
                )
            selected = sorted(
                selected_by_id.values(),
                key=lambda row: int(row["token_id"]),
                reverse=True,
            )
            return selected, {
                "protocol": (
                    "iterative Rust BPE model.tokenize audit with "
                    "ignore_merges=false"
                ),
                "iterations": iterations,
                "restored_optional_rows": len(restored_ids),
                "restored_optional_ids": sorted(restored_ids),
                "dependency_closure_rows": len(closure_added_ids),
                "dependency_closure_ids": sorted(closure_added_ids),
                "rejected_optional_candidates": len(rejected_optional_ids),
                "final_broken_retained_rows": 0,
            }

        optional_causes: set[int] = set()
        mandatory_dependents: set[int] = set()
        for token in broken:
            selected_operands: set[int] = set()
            for left, right in producing_rules.get(token, []):
                for operand in (left, right):
                    operand_id = vocab.get(operand)
                    if operand_id in selected_ids:
                        selected_operands.add(int(operand_id))
            for operand_id in selected_operands:
                if operand_id in mandatory_ids:
                    dependent_id = vocab.get(token)
                    if dependent_id is None:
                        raise RuntimeError(
                            f"Broken retained token is missing from the base vocab: {token!r}"
                        )
                    mandatory_dependents.add(int(dependent_id))
                else:
                    optional_causes.add(int(operand_id))

        changed = False
        for token_id in sorted(optional_causes):
            if token_id in selected_by_id:
                selected_by_id.pop(token_id)
                rejected_optional_ids.add(token_id)
                restored_ids.add(token_id)
                changed = True

        for token_id in sorted(mandatory_dependents):
            if token_id in selected_by_id:
                continue
            token = next(
                (token for token, candidate_id in vocab.items() if candidate_id == token_id),
                None,
            )
            row = row_by_token.get(token or "")
            if row is None:
                raise RuntimeError(
                    "A mandatory target-reset dependency reaches a row that "
                    f"cannot be selected safely: id={token_id}, token={token!r}"
                )
            selected_by_id[token_id] = row
            mandatory_ids.add(token_id)
            closure_added_ids.add(token_id)
            changed = True

        while len(selected_by_id) > budget:
            removable = sorted(
                (
                    token_id
                    for token_id in selected_by_id
                    if token_id not in mandatory_ids
                )
            )
            if not removable:
                raise RuntimeError(
                    "Mandatory dependency closure exceeds the replacement budget"
                )
            token_id = removable[0]
            selected_by_id.pop(token_id)
            rejected_optional_ids.add(token_id)
            restored_ids.add(token_id)
            changed = True

        for row in fill_pool:
            if len(selected_by_id) == budget:
                break
            token_id = int(row["token_id"])
            if token_id in selected_by_id or token_id in rejected_optional_ids:
                continue
            selected_by_id[token_id] = row
            changed = True

        if len(selected_by_id) < budget:
            raise ValueError(
                "Dependency-safe script-aware selection found only "
                f"{len(selected_by_id)} rows for budget {budget}"
            )
        if not changed:
            raise RuntimeError(
                "Strict retained-vocabulary audit found broken rows but no "
                "removable dependency cause"
            )


def select_global_slots(
    tokenizer_or_path,
    budget: int,
    *,
    mode: str = GLOBAL_LAST_ID,
    protected_scripts: Iterable[str] = ("Latin", "Greek"),
) -> SlotManifest:
    """Select a controlled global descending-ID removal baseline.

    ``global_last_id`` implements the reviewer's literal proposal: remove the
    highest-ID non-special model-vocabulary entries globally.

    ``cyrillic_reset_plus_global_last_id`` isolates the script-filter ablation:
    remove every token touching Cyrillic, as required by the paper's target
    reset, then fill the remaining budget with the highest IDs globally. This
    holds the reset and insertion stages fixed while changing only the policy
    used to obtain the remaining slots.

    ``script_aware_target_reset`` is the controlled version of the paper's
    policy: remove every token touching Cyrillic, then take descending IDs only
    from non-empty, non-protected writing systems. The same target reset,
    insertion code, donor ordering, and slot budget are therefore shared with
    the global ablation.
    """
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; choose from {sorted(SUPPORTED_MODES)}")
    if budget <= 0:
        raise ValueError("budget must be positive")

    loaded = load_tokenizer(tokenizer_or_path)
    rows = classify_vocab(loaded.vocab, is_byte_level=loaded.is_byte_level)
    special_ids = set(getattr(loaded.hf, "all_special_ids", []) if loaded.hf else [])
    eligible = [row for row in rows if row["token_id"] not in special_ids]
    descending = sorted(eligible, key=lambda row: row["token_id"], reverse=True)

    if budget > len(descending):
        raise ValueError(f"Requested {budget} slots, only {len(descending)} are eligible")

    if mode == GLOBAL_LAST_ID:
        selected = descending[:budget]
        dependency_safety = None
    else:
        selected_by_id = {
            row["token_id"]: row
            for row in eligible
            if "Cyrillic" in token_scripts(row["decoded"])
        }
        if len(selected_by_id) > budget:
            raise ValueError(
                f"Cyrillic reset needs {len(selected_by_id)} slots, exceeding budget {budget}"
            )
        protected = set(protected_scripts)
        if mode == SCRIPT_AWARE_TARGET_RESET:
            fill_pool = [
                row
                for row in descending
                if (
                    (scripts := set(token_scripts(row["decoded"])))
                    and "Cyrillic" not in scripts
                    and scripts.isdisjoint(protected)
                )
            ]
        else:
            fill_pool = descending
        for row in fill_pool:
            if len(selected_by_id) == budget:
                break
            selected_by_id.setdefault(row["token_id"], row)
        if len(selected_by_id) < budget:
            raise ValueError(
                f"Mode {mode!r} found only {len(selected_by_id)} eligible slots "
                f"for requested budget {budget}"
            )
        dependency_safety = None
        if mode == SCRIPT_AWARE_TARGET_RESET:
            mandatory_ids = {
                int(row["token_id"])
                for row in eligible
                if "Cyrillic" in token_scripts(row["decoded"])
            }
            selected, dependency_safety = _repair_script_aware_dependencies(
                backend_data=loaded.backend_data,
                rows=rows,
                selected_by_id=selected_by_id,
                fill_pool=fill_pool,
                mandatory_ids=mandatory_ids,
                budget=budget,
            )
        else:
            selected = sorted(
                selected_by_id.values(),
                key=lambda row: row["token_id"],
                reverse=True,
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
    for row in selected:
        # ``selected_script_counts`` is a mutually exclusive manifest summary,
        # consistent with the framework's other selectors.  ``row["scripts"]``
        # remains on each slot for multi-script diagnostics; counting every
        # membership here would make totals exceed the slot budget.
        selected_scripts.update([str(row["primary_script"])])

    return SlotManifest(
        base_source=loaded.source,
        family=loaded.family,
        budget_spec={
            "mode": mode,
            "budget": int(budget),
            "protected_scripts": (
                sorted(set(protected_scripts))
                if mode == SCRIPT_AWARE_TARGET_RESET
                else []
            ),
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


def summarize_selected_scripts(slots: Iterable[Slot]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for slot in slots:
        labels = [label for label in slot.scripts.split(",") if label]
        counts.update(labels or ["Other"])
    return {str(key): int(value) for key, value in sorted(counts.items())}
