"""``adapt_tokenizer`` — fixed-vocabulary tokenizer replacement.

Two insertion modes are supported:

* ``added_token``: each freed slot id is reused for one donor surface and pinned
  through the tokenizer's ``added_tokens`` matcher. This is the correct workshop
  path for atomic domain identifiers such as gene symbols.
* ``bpe_guided``: donor surfaces are converted to byte-level vocab keys and
  inserted through real BPE merges selected by simulating the target tokenizer's
  current merge state. This is the Dorofeeva-style natural-language path.

For SentencePiece / Unigram backends, analysis and slot selection are supported
but patching raises :class:`NotImplementedError` — we do not fake a family the
verified algorithm has not been validated against.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

from .bpe_insert import (
    SlotAllocator,
    build_merge_ranks,
    ensure_token_exists,
    merge_like,
    simulate_bpe,
    verify_vocab_atomic,
)
from .byte_level import encode_to_byte_level
from .donor import DonorToken, load_donor_tokens
from .loading import load_tokenizer
from .types import AdaptationResult, Replacement, SlotManifest


def remove_merges_touching_removed_ids(merges: list, vocab: dict[str, int]) -> list:
    """Keep only merges whose left, right, and result all survive (3-component check)."""
    kept = []
    for merge in merges:
        parts = merge.split() if isinstance(merge, str) else list(merge)
        if len(parts) != 2:
            continue
        left, right = parts
        if left in vocab and right in vocab and (left + right) in vocab:
            kept.append(merge)
    return kept


def added_token_record(content: str, token_id: int, *, special: bool = False) -> dict:
    """An ``added_tokens`` matcher row pinning ``content`` to ``token_id``."""
    return {
        "id": int(token_id),
        "content": content,
        "single_word": False,
        "lstrip": False,
        "rstrip": False,
        "normalized": False,
        "special": bool(special),
    }


def default_cyrillic_base_letters() -> list[str]:
    """Cyrillic base inventory used by the Ukrainian tokenizer surgery paper."""
    base_upper = "АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЬЮЯ"
    base_lower = "абвгдежзийклмнопрстуфхцчшщьюя"
    ukrainian_upper = "ҐЄІЇ"
    ukrainian_lower = "ґєії"
    russian_upper = "ЁЪЫЭ"
    russian_lower = "ёъыэ"
    belarusian_upper = "ЎІ"
    belarusian_lower = "ўі"
    return sorted(set(
        base_upper + base_lower +
        ukrainian_upper + ukrainian_lower +
        russian_upper + russian_lower +
        belarusian_upper + belarusian_lower
    ))


def _insert_direct_bpe_token(
    token: str,
    left: str,
    right: str,
    vocab: dict[str, int],
    merges: list,
    merge_ranks: dict[tuple[str, str], int],
    allocator: SlotAllocator,
    *,
    merge_template,
    id_to_token: dict[int, str],
    inserted_records: list[dict],
    role: str,
    surface: str,
) -> bool:
    if token in vocab:
        return False
    if left not in vocab or right not in vocab:
        raise RuntimeError(
            f"Cannot rebuild base token {surface!r}: missing merge operand(s) "
            f"{left!r} in vocab={left in vocab}, {right!r} in vocab={right in vocab}"
        )
    token_id = allocator.allocate()
    vocab[token] = token_id
    id_to_token[token_id] = token
    merges.append(merge_like(left, right, merge_template))
    merge_ranks[(left, right)] = len(merges) - 1
    inserted_records.append({
        "token": token,
        "token_id": token_id,
        "intermediate": False,
        "for_donor": surface,
        "role": role,
    })
    return True


def rebuild_cyrillic_base_tokens(
    vocab: dict[str, int],
    merges: list,
    merge_ranks: dict[tuple[str, str], int],
    allocator: SlotAllocator,
    *,
    merge_template,
    id_to_token: dict[int, str],
    inserted_records: list[dict],
    letters: Iterable[str] | None = None,
) -> dict[str, int]:
    """Rebuild the Cyrillic base inventory from the paper.

    This creates missing single-letter Cyrillic tokens and missing leading-space
    Cyrillic letter tokens as ordinary BPE entries before larger donor tokens
    are inserted.
    """
    letters = list(letters) if letters is not None else default_cyrillic_base_letters()
    space_bl = encode_to_byte_level(" ")

    added_space_lead = 0
    added_letters = 0
    added_space_letters = 0
    already_present = 0

    lead_tokens: dict[int, str] = {}
    for letter in letters:
        letter_bytes = letter.encode("utf-8")
        if len(letter_bytes) != 2:
            continue
        lead_byte = int(letter_bytes[0])
        key = encode_to_byte_level(letter)
        lead_tokens[lead_byte] = key[0]

    for lead_token in sorted(set(lead_tokens.values())):
        space_lead = space_bl + lead_token
        if space_lead in vocab:
            already_present += 1
            continue
        _insert_direct_bpe_token(
            space_lead,
            space_bl,
            lead_token,
            vocab,
            merges,
            merge_ranks,
            allocator,
            merge_template=merge_template,
            id_to_token=id_to_token,
            inserted_records=inserted_records,
            role="cyrillic_base_space_lead",
            surface=f"<space>{lead_token}",
        )
        added_space_lead += 1

    for letter in letters:
        key = encode_to_byte_level(letter)
        if key in vocab:
            already_present += 1
            continue
        if len(key) != 2:
            continue
        _insert_direct_bpe_token(
            key,
            key[0],
            key[1],
            vocab,
            merges,
            merge_ranks,
            allocator,
            merge_template=merge_template,
            id_to_token=id_to_token,
            inserted_records=inserted_records,
            role="cyrillic_base_letter",
            surface=letter,
        )
        added_letters += 1

    for letter in letters:
        key = encode_to_byte_level(" " + letter)
        if key in vocab:
            already_present += 1
            continue
        if len(key) != 3:
            continue
        left = key[:2]
        right = key[2]
        _insert_direct_bpe_token(
            key,
            left,
            right,
            vocab,
            merges,
            merge_ranks,
            allocator,
            merge_template=merge_template,
            id_to_token=id_to_token,
            inserted_records=inserted_records,
            role="cyrillic_base_space_letter",
            surface=" " + letter,
        )
        added_space_letters += 1

    return {
        "added_space_lead_tokens": added_space_lead,
        "added_letter_tokens": added_letters,
        "added_space_letter_tokens": added_space_letters,
        "already_present_or_retained": already_present,
        "letters_requested": len(letters),
        "tokens_inserted": added_space_lead + added_letters + added_space_letters,
    }


def _manifest_slots(manifest: Any) -> list:
    if isinstance(manifest, SlotManifest):
        return manifest.slots
    if hasattr(manifest, "slots"):
        return manifest.slots
    raise TypeError(
        "manifest must be a SlotManifest (from select_replacement_slots); "
        f"got {type(manifest)!r}"
    )


def _coerce_donor_tokens(
    donor_tokenizer_or_tokens: Any,
    *,
    donor_keep: Callable[[str], bool] | None,
    donor_scripts: Iterable[str] | None,
    donor_min_surface_len: int,
) -> list[DonorToken]:
    if isinstance(donor_tokenizer_or_tokens, list) and donor_tokenizer_or_tokens and \
            isinstance(donor_tokenizer_or_tokens[0], DonorToken):
        return list(donor_tokenizer_or_tokens)
    return load_donor_tokens(
        donor_tokenizer_or_tokens,
        keep=donor_keep,
        keep_scripts=donor_scripts,
        min_surface_len=donor_min_surface_len,
    )


def adapt_tokenizer(
    base_tokenizer_or_path: Any,
    donor_tokenizer_or_tokens: Any,
    manifest: Any,
    out_dir: str | Path,
    *,
    donor_keep: Callable[[str], bool] | None = None,
    donor_scripts: Iterable[str] | None = None,
    donor_min_surface_len: int = 2,
    insertion: str = "added_token",
    target_script_base_rebuild: str | None = None,
    target_script_base_letters: Iterable[str] | None = None,
    donor_tokens_as_special: bool = False,
    validate: bool = True,
) -> AdaptationResult:
    """Patch ``base`` by replacing manifest slots with donor tokens.

    Parameters mirror the workshop notebook. ``donor_keep`` (a predicate on the
    cleaned donor surface) or ``donor_scripts`` filter the donor candidates;
    ``insertion="added_token"`` keeps the legacy special-token path. Candidates
    already present in the cleaned vocab, or that the base already encodes to a
    single id, are skipped.

    ``insertion="bpe_guided"`` first removes manifest slots and cleans merges,
    then checks donor collisions against that cleaned vocab. Donor byte-level
    keys are inserted by simulating BPE with the current target merge ranks and
    appending the reachable merge. Candidate order is preserved: tokenizer
    inputs arrive in ascending donor-vocabulary id order after filtering, while
    an explicitly supplied ``DonorToken`` list keeps the caller's order. The
    vocabulary id is not interpreted as a corpus-frequency measurement. New
    intermediate merge nodes also consume freed ids, so the final number of
    donor replacements may be lower than the raw manifest size.

    Set ``donor_tokens_as_special=True`` for domain vocabularies such as gene
    symbols when you want each inserted donor surface to be an added special
    token with no BPE merge path. This preserves the fixed vocabulary size and
    still validates that every inserted donor surface encodes to its assigned
    id.
    """
    if insertion not in {"added_token", "bpe_guided"}:
        raise ValueError("insertion must be 'added_token' or 'bpe_guided'")
    if insertion == "bpe_guided" and donor_tokens_as_special:
        raise ValueError("donor_tokens_as_special is only valid with insertion='added_token'")
    if target_script_base_rebuild is not None and insertion != "bpe_guided":
        raise ValueError("target_script_base_rebuild is only valid with insertion='bpe_guided'")
    if target_script_base_rebuild not in {None, "cyrillic"}:
        raise ValueError("target_script_base_rebuild must be None or 'cyrillic'")

    base_loaded = load_tokenizer(base_tokenizer_or_path)
    if base_loaded.is_sentencepiece_like:
        raise NotImplementedError(
            "adapt_tokenizer implements fixed-vocabulary exact raw-token "
            "replacement for byte-level BPE tokenizers only (GPT-2 / Llama / "
            "Nemotron / GPT-OSS style). The base tokenizer was detected as "
            f"'{base_loaded.family}' (SentencePiece/Unigram). analyze_tokenizer "
            "and select_replacement_slots support this family, but patching is "
            "not implemented: SentencePiece scores/merges do not map onto the "
            "verified byte-level insertion path."
        )
    if not base_loaded.is_byte_level:
        raise NotImplementedError(
            f"adapt_tokenizer supports byte-level BPE only; detected family "
            f"'{base_loaded.family}'."
        )
    if base_loaded.hf is None:
        raise ValueError(
            "adapt_tokenizer needs a Hugging Face-loadable base (an id or a "
            "save_pretrained directory) so the patched tokenizer can be saved "
            "and reloaded. A bare tokenizer.json is not enough."
        )

    slots = _manifest_slots(manifest)
    slot_budget = len(slots)
    if slot_budget == 0:
        raise ValueError("manifest contains no slots to free")

    donor_candidates = _coerce_donor_tokens(
        donor_tokenizer_or_tokens,
        donor_keep=donor_keep,
        donor_scripts=donor_scripts,
        donor_min_surface_len=donor_min_surface_len,
    )

    teacher = base_loaded.hf

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher.save_pretrained(out_dir)

    tokenizer_json_path = out_dir / "tokenizer.json"
    data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    vocab = data["model"]["vocab"]
    id_to_token = {int(v): k for k, v in vocab.items()}

    free_ids = [s.old_token_id for s in slots]
    free_id_set = set(free_ids)
    removed_by_id: dict[int, str] = {}
    for old_id in free_ids:
        old_token = id_to_token.get(old_id)
        assert old_token is not None, f"freed id {old_id} not present in base vocab"
        removed_by_id[old_id] = old_token
        vocab.pop(old_token, None)
        id_to_token.pop(old_id, None)

    data["added_tokens"] = [
        at for at in data.get("added_tokens", [])
        if int(at.get("id", -1)) not in free_id_set
    ]
    data["model"]["merges"] = remove_merges_touching_removed_ids(
        data["model"].get("merges", []), vocab
    )

    replacements: list[Replacement] = []
    excluded_donor: list[dict] = []
    inserted_bpe_tokens: list[dict] = []
    base_rebuild_info: dict[str, int] = {}

    if insertion == "added_token":
        seen_contents = {at.get("content") for at in data.get("added_tokens", [])}
        paired_donors: list[DonorToken] = []
        for cand in donor_candidates:
            if len(paired_donors) >= slot_budget:
                break
            model_token = encode_to_byte_level(cand.raw_text)
            if cand.raw_text in vocab or model_token in vocab:
                excluded_donor.append({**cand.to_dict(), "reason": "already_in_cleaned_vocab"})
                continue
            old_ids = teacher.encode(cand.raw_text, add_special_tokens=False)
            if len(old_ids) <= 1:
                excluded_donor.append({**cand.to_dict(), "reason": "already_single_token"})
                continue
            paired_donors.append(cand)

        if len(paired_donors) < slot_budget:
            raise ValueError(
                f"Need {slot_budget} donor tokens but only {len(paired_donors)} "
                "passed filtering. Loosen donor_scripts/donor_keep or reduce the "
                "slot budget."
            )

        for slot, donor in zip(slots, paired_donors):
            token_id = int(slot.old_token_id)
            raw_text = donor.raw_text
            model_token = encode_to_byte_level(raw_text)
            assert raw_text not in vocab, f"donor raw token already in vocab: {raw_text!r}"
            assert raw_text not in seen_contents, f"duplicate added-token content: {raw_text!r}"

            vocab[raw_text] = token_id
            id_to_token[token_id] = raw_text
            data["added_tokens"].append(
                added_token_record(raw_text, token_id, special=donor_tokens_as_special)
            )
            seen_contents.add(raw_text)
            replacements.append(Replacement(
                new_token_id=token_id,
                old_token=removed_by_id[token_id],
                new_token=donor.surface,
                donor_token=donor.donor_token,
                raw_text=raw_text,
                model_token=model_token,
            ))

    else:
        merges = data["model"].get("merges", [])
        merge_ranks = build_merge_ranks(merges)
        merge_template = merges[0] if merges else ["", ""]
        allocator = SlotAllocator(free_ids)
        seen_model_tokens: set[str] = set()

        if target_script_base_rebuild == "cyrillic":
            base_rebuild_info = rebuild_cyrillic_base_tokens(
                vocab,
                merges,
                merge_ranks,
                allocator,
                merge_template=merge_template,
                id_to_token=id_to_token,
                inserted_records=inserted_bpe_tokens,
                letters=target_script_base_letters,
            )

        # Preserve the ranking established by donor loading or by the caller.
        # Re-sorting by byte length here used to spend the fixed budget on
        # short fragments and silently override the selected donor order.
        for donor in donor_candidates:
            if allocator.remaining <= 0:
                break
            model_token = encode_to_byte_level(donor.raw_text)
            if model_token in seen_model_tokens:
                excluded_donor.append({**donor.to_dict(), "reason": "duplicate_model_token"})
                continue
            seen_model_tokens.add(model_token)
            if donor.raw_text in vocab:
                excluded_donor.append({**donor.to_dict(), "reason": "raw_text_in_cleaned_vocab"})
                continue
            if model_token in vocab:
                excluded_donor.append({**donor.to_dict(), "reason": "already_in_cleaned_vocab"})
                continue
            if len(model_token) <= 1:
                excluded_donor.append({**donor.to_dict(), "reason": "single_byte_token"})
                continue
            simulate_result = simulate_bpe(model_token, merge_ranks)
            if simulate_result == [model_token]:
                excluded_donor.append({**donor.to_dict(), "reason": "already_single_token_cleaned_bpe"})
                continue

            start_alloc = allocator.index
            start_merges_len = len(merges)
            added_tokens_this_donor: list[str] = []
            added_records_this_donor: list[dict] = []

            def on_add(token: str, token_id: int, intermediate: bool) -> None:
                id_to_token[token_id] = token
                added_tokens_this_donor.append(token)
                added_records_this_donor.append({
                    "token": token,
                    "token_id": token_id,
                    "intermediate": bool(intermediate),
                    "for_donor": donor.surface,
                })

            try:
                created_final, _ = ensure_token_exists(
                    model_token,
                    vocab,
                    merges,
                    merge_ranks,
                    allocator,
                    merge_template=merge_template,
                    on_add=on_add,
                )
            except RuntimeError as exc:
                created_final = False
                excluded_donor.append({**donor.to_dict(), "reason": "slot_budget_exhausted",
                                       "error": str(exc)})

            if not created_final or model_token not in vocab:
                for token in added_tokens_this_donor:
                    token_id = vocab.pop(token, None)
                    if token_id is not None:
                        id_to_token.pop(int(token_id), None)
                del merges[start_merges_len:]
                merge_ranks = build_merge_ranks(merges)
                allocator.index = start_alloc
                if not any(r.get("donor_id") == donor.donor_id for r in excluded_donor[-1:]):
                    excluded_donor.append({**donor.to_dict(), "reason": "bpe_guided_insertion_failed"})
                continue

            token_id = int(vocab[model_token])
            inserted_bpe_tokens.extend(added_records_this_donor)
            replacements.append(Replacement(
                new_token_id=token_id,
                old_token=removed_by_id[token_id],
                new_token=donor.surface,
                donor_token=donor.donor_token,
                raw_text=donor.raw_text,
                model_token=model_token,
            ))

        if allocator.remaining:
            raise ValueError(
                "BPE-guided insertion did not consume every freed slot "
                f"({allocator.used} used, {allocator.remaining} remaining). "
                "Provide more donor candidates or reduce the manifest. "
                "Leaving unused freed ids would create holes in the model vocab."
            )

    data["model"]["vocab"] = vocab
    tokenizer_json_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    student = _reload_tokenizer(out_dir)

    info = {
        "base_source": base_loaded.source,
        "method": f"fixed_vocab_{insertion}",
        "family": base_loaded.family,
        "insertion": insertion,
        "donor_order": "as_provided",
        "target_script_base_rebuild": target_script_base_rebuild,
        "base_rebuild": base_rebuild_info,
        "donor_tokens_as_special": bool(donor_tokens_as_special),
        "freed_slots": len(free_ids),
        "donor_tokens_inserted": len(replacements),
        "bpe_tokens_inserted_total": len(inserted_bpe_tokens),
        "donor_excluded": len(excluded_donor),
        "len_tokenizer": len(student),
        "vocab_size": getattr(student, "vocab_size", len(vocab)),
        "model_vocab_entries": len(vocab),
        "merges_after": len(data["model"]["merges"]),
        "model_ignore_merges_default": bool(
            data["model"].get("ignore_merges", False)
        ),
    }

    if validate:
        from tokenizers import Tokenizer

        def operational_donor_validation(
            backend: Tokenizer,
            *,
            scope: str,
        ) -> dict:
            failures = []
            roundtrip_failures = []
            for rep in replacements:
                encoding = backend.encode(
                    rep.raw_text,
                    add_special_tokens=False,
                )
                ids = [int(token_id) for token_id in encoding.ids]
                if ids != [rep.new_token_id]:
                    failures.append({
                        "raw_text": rep.raw_text,
                        "expected": rep.new_token_id,
                        "actual_ids": ids,
                        "actual_tokens": list(encoding.tokens),
                    })
                decoded = backend.decode(ids, skip_special_tokens=False)
                if decoded != rep.raw_text:
                    roundtrip_failures.append({
                        "raw_text": rep.raw_text,
                        "actual_ids": ids,
                        "decoded": decoded,
                    })
            return {
                "scope": scope,
                "protocol": (
                    "full tokenizers.Tokenizer.encode(raw_surface, "
                    "add_special_tokens=false)"
                ),
                "ignore_merges": bool(
                    getattr(backend.model, "ignore_merges", False)
                ),
                "checked": len(replacements),
                "broken": len(failures),
                "roundtrip_broken": len(roundtrip_failures),
                "ok": not failures and not roundtrip_failures,
                "examples": failures[:20],
                "roundtrip_examples": roundtrip_failures[:20],
            }

        default_backend = Tokenizer.from_file(str(tokenizer_json_path))
        operational_default = operational_donor_validation(
            default_backend,
            scope="donor replacement raw surfaces under serialized defaults",
        )
        info["operational_donor_surface_validation_default"] = (
            operational_default
        )
        if not operational_default["ok"]:
            raise RuntimeError(
                "Default operational donor validation failed: "
                f"{operational_default['examples'][:20]}"
            )

        if hasattr(default_backend.model, "ignore_merges"):
            strict_mode_backend = Tokenizer.from_file(
                str(tokenizer_json_path)
            )
            strict_mode_backend.model.ignore_merges = False
            operational_strict_mode = operational_donor_validation(
                strict_mode_backend,
                scope=(
                    "donor replacement raw surfaces with BPE "
                    "ignore_merges=false"
                ),
            )
            info[
                "operational_donor_surface_validation_ignore_merges_false"
            ] = operational_strict_mode
            if not operational_strict_mode["ok"]:
                raise RuntimeError(
                    "Strict-mode operational donor validation failed: "
                    f"{operational_strict_mode['examples'][:20]}"
                )

        if insertion == "bpe_guided":
            inserted_bpe_token_keys = {str(row["token"]) for row in inserted_bpe_tokens}
            inserted_bpe_token_keys.update(rep.model_token for rep in replacements)
            atomic = verify_vocab_atomic(
                vocab,
                build_merge_ranks(data["model"].get("merges", [])),
                tokens=inserted_bpe_token_keys,
            )
            atomic = {
                **atomic,
                "scope": (
                    "inserted BPE nodes recorded by this construction "
                    "(base reconstruction, prerequisites, and donor nodes)"
                ),
                "protocol": (
                    "pure-Python greedy merge-graph simulation; this does "
                    "not call Tokenizer.encode"
                ),
                "ignore_merges": False,
            }
            info["strict_inserted_graph_simulation"] = atomic
            # Retain the historical key for report consumers, but attach the
            # explicit protocol and scope above.
            info["inserted_bpe_atomic_validation"] = atomic
            if not atomic["ok"]:
                raise RuntimeError(f"Inserted BPE token validation failed: {atomic['examples'][:20]}")
        info["construction_validation"] = (
            "donor replacement raw surfaces pass the full tokenizer "
            "pipeline under serialized defaults and with ignore_merges=false; "
            "inserted BPE nodes separately pass strict graph simulation"
        )

    (out_dir / "tokenizer_surgery_info.json").write_text(
        json.dumps({**info,
                    "replacements": [r.to_dict() for r in replacements],
                    "inserted_bpe_tokens": inserted_bpe_tokens},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return AdaptationResult(
        tokenizer=student,
        output_dir=str(out_dir),
        base_source=base_loaded.source,
        method=info["method"],
        family=base_loaded.family,
        replacements=replacements,
        excluded_donor=excluded_donor,
        info=info,
    )


def _reload_tokenizer(out_dir: Path):
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(out_dir, use_fast=True, trust_remote_code=True)
    except Exception:
        from transformers import PreTrainedTokenizerFast

        return PreTrainedTokenizerFast(tokenizer_file=str(out_dir / "tokenizer.json"))
