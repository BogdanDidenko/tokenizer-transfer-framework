"""``validate_atomic_tokens`` — every inserted donor token must encode to one id.

Tokens whose surface text cannot safely round-trip as a normal Python string
(U+FFFD replacement characters from raw byte-boundary fragments, or control
characters) are excluded from the atomic check and reported explicitly rather
than silently failing.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from .donor import DonorToken
from .types import AdaptationResult, AtomicValidationReport, Replacement

# Control categories that make a string unsafe to treat as a literal token.
_UNSAFE_CATEGORIES = {"Cc", "Cf", "Cs", "Co", "Cn"}
_SAFE_CONTROL = {"\t", "\n", "\r"}


def is_unsafe_surface(text: str) -> tuple[bool, str]:
    """Return (unsafe, reason). Unsafe = cannot round-trip as a plain string."""
    if "�" in text:
        return True, "contains U+FFFD replacement character (raw byte fragment)"
    for ch in text:
        if ch in _SAFE_CONTROL:
            continue
        if unicodedata.category(ch) in _UNSAFE_CATEGORIES:
            return True, f"contains control/unassigned character U+{ord(ch):04X}"
    return False, ""


def _normalize_items(manifest_or_tokens: Any) -> list[tuple[str, int | None, dict]]:
    """Coerce supported inputs into [(raw_text, expected_id_or_None, label)]."""
    if isinstance(manifest_or_tokens, AdaptationResult):
        return [
            (r.raw_text, r.new_token_id, {"new_token": r.new_token, "donor_token": r.donor_token})
            for r in manifest_or_tokens.replacements
        ]

    items: list[tuple[str, int | None, dict]] = []
    seq = manifest_or_tokens
    if not isinstance(seq, (list, tuple)):
        raise TypeError(
            "manifest_or_tokens must be an AdaptationResult, a list of "
            "Replacement, dicts, DonorToken, (text, id) pairs, or surface strings."
        )
    for entry in seq:
        if isinstance(entry, Replacement):
            items.append((entry.raw_text, entry.new_token_id,
                          {"new_token": entry.new_token, "donor_token": entry.donor_token}))
        elif isinstance(entry, DonorToken):
            items.append((entry.raw_text, None,
                          {"new_token": entry.surface, "donor_token": entry.donor_token}))
        elif isinstance(entry, dict):
            raw = entry.get("raw_text") or entry.get("text") or entry.get("new_token")
            expected = entry.get("expected_id", entry.get("new_token_id"))
            items.append((str(raw), None if expected is None else int(expected),
                          {k: v for k, v in entry.items() if k not in {"raw_text"}}))
        elif isinstance(entry, (list, tuple)) and len(entry) == 2:
            text, expected = entry
            items.append((str(text), None if expected is None else int(expected), {}))
        elif isinstance(entry, str):
            items.append((entry, None, {}))
        else:
            raise TypeError(f"Unsupported validation entry: {entry!r}")
    return items


def validate_atomic_tokens(tokenizer: Any, manifest_or_tokens: Any) -> AtomicValidationReport:
    """Check that each inserted donor token encodes to exactly one expected id.

    ``tokenizer`` is the adapted fast tokenizer. ``manifest_or_tokens`` may be an
    :class:`AdaptationResult`, a list of :class:`Replacement`, dicts carrying
    ``raw_text``/``expected_id``, :class:`DonorToken`, ``(text, id)`` pairs, or
    plain surface strings. When no expected id is supplied, the check is simply
    that the surface encodes to a single token.
    """
    items = _normalize_items(manifest_or_tokens)

    rows: list[dict] = []
    excluded: list[dict] = []
    for raw_text, expected_id, label in items:
        unsafe, reason = is_unsafe_surface(raw_text)
        if unsafe:
            excluded.append({"raw_text_repr": repr(raw_text), "reason": reason, **label})
            continue
        ids = tokenizer.encode(raw_text, add_special_tokens=False)
        if expected_id is None:
            ok = len(ids) == 1
        else:
            ok = ids == [expected_id]
        rows.append({
            "raw_text_repr": repr(raw_text),
            "expected_id": expected_id,
            "actual_ids": ids,
            "ok": ok,
            **label,
        })

    return AtomicValidationReport(rows=rows, excluded=excluded)
