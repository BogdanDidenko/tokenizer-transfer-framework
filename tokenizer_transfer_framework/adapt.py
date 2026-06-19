"""``adapt_tokenizer`` — fixed-vocabulary exact raw-token replacement.

This is the verified byte-level BPE adaptation used in the workshop Ukrainian
notebook: each freed slot id is reused for exactly one donor token, inserted as
an added-token whose content is the raw donor surface. The added-token matcher
guarantees the surface encodes to a single id without touching BPE inference,
and merges that reference removed ids are dropped (three-component check).

For SentencePiece / Unigram backends, analysis and slot selection are supported
but patching raises :class:`NotImplementedError` — we do not fake a family the
verified algorithm has not been validated against.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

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
    donor_tokens_as_special: bool = False,
    validate: bool = True,
) -> AdaptationResult:
    """Patch ``base`` by replacing manifest slots with donor tokens.

    Parameters mirror the workshop notebook. ``donor_keep`` (a predicate on the
    cleaned donor surface) or ``donor_scripts`` filter the donor candidates;
    candidates already present in the base vocab, or that the base already
    encodes to a single id, are skipped. Donor tokens are paired with freed
    slots in order until the slot budget is filled.

    Set ``donor_tokens_as_special=True`` for domain vocabularies such as gene
    symbols when you want each inserted donor surface to be an added special
    token with no BPE merge path. This preserves the fixed vocabulary size and
    still validates that every inserted donor surface encodes to its assigned
    id.
    """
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

    base_vocab = base_loaded.vocab
    donor_candidates = _coerce_donor_tokens(
        donor_tokenizer_or_tokens,
        donor_keep=donor_keep,
        donor_scripts=donor_scripts,
        donor_min_surface_len=donor_min_surface_len,
    )

    # Keep donor tokens that are genuinely new and currently multi-token.
    teacher = base_loaded.hf
    paired_donors: list[DonorToken] = []
    excluded_donor: list[dict] = []
    for cand in donor_candidates:
        if len(paired_donors) >= slot_budget:
            break
        model_token = encode_to_byte_level(cand.raw_text)
        if cand.raw_text in base_vocab or model_token in base_vocab:
            excluded_donor.append({**cand.to_dict(), "reason": "already_in_base_vocab"})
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

    replacements: list[Replacement] = []
    seen_contents = {at.get("content") for at in data.get("added_tokens", [])}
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

    data["model"]["vocab"] = vocab
    data["model"]["merges"] = remove_merges_touching_removed_ids(
        data["model"].get("merges", []), vocab
    )
    tokenizer_json_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    student = _reload_tokenizer(out_dir)

    info = {
        "base_source": base_loaded.source,
        "method": "fixed_vocab_exact_raw_token_replacement",
        "family": base_loaded.family,
        "donor_tokens_as_special": bool(donor_tokens_as_special),
        "freed_slots": len(free_ids),
        "donor_tokens_inserted": len(replacements),
        "donor_excluded": len(excluded_donor),
        "len_tokenizer": len(student),
        "vocab_size": getattr(student, "vocab_size", len(vocab)),
        "model_vocab_entries": len(vocab),
        "merges_after": len(data["model"]["merges"]),
    }

    if validate:
        failures = []
        for rep in replacements:
            ids = student.encode(rep.raw_text, add_special_tokens=False)
            if ids != [rep.new_token_id]:
                failures.append({"raw_text": rep.raw_text,
                                 "expected": rep.new_token_id, "actual": ids})
        if failures:
            raise RuntimeError(f"Single-token validation failed: {failures[:20]}")
        info["construction_validation"] = "all donor tokens encode to a single id"

    (out_dir / "tokenizer_surgery_info.json").write_text(
        json.dumps({**info, "replacements": [r.to_dict() for r in replacements]},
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
