"""Typed result containers for the tokenizer-transfer framework."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from collections import Counter
from typing import Any


@dataclass
class TokenizerReport:
    """Structured output of :func:`analyze_tokenizer`."""

    source: str
    family: str
    model_type: str
    is_byte_level_bpe: bool
    is_sentencepiece_like: bool
    len_tokenizer: int
    vocab_size: int
    model_vocab_entries: int
    merges_count: int
    num_special_tokens: int
    num_added_tokens: int
    special_tokens: dict = field(default_factory=dict)
    script_counts: dict[str, int] = field(default_factory=dict)
    removable_count: int = 0
    protected_count: int = 0
    removable_script_counts: dict[str, int] = field(default_factory=dict)
    family_evidence: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Slot:
    """One vocabulary position selected for replacement."""

    old_token_id: int
    old_token: str            # raw vocab key (byte-level or metaspace form)
    old_token_decoded: str
    scripts: str
    requested_script: str
    # Merge-table rank(s) that produce this token, when discoverable.
    # Empty list means "no merge produces it"; ``None`` means "unavailable for
    # this backend family" (e.g. SentencePiece Unigram has no merge table).
    merge_positions: list[int] | None = None


@dataclass
class SlotManifest:
    """Output of :func:`select_replacement_slots` — which slots to free."""

    base_source: str
    family: str
    budget_spec: dict[str, Any]
    slots: list[Slot] = field(default_factory=list)
    selected_script_counts: dict[str, int] = field(default_factory=dict)
    available_script_counts: dict[str, int] = field(default_factory=dict)
    merge_positions_available: bool = True
    warnings: list[str] = field(default_factory=list)

    @property
    def slot_budget(self) -> int:
        return len(self.slots)

    def refresh_counts(self) -> None:
        """Recompute selected-script counts after intentional slot filtering."""
        counts = Counter(s.requested_script for s in self.slots)
        self.selected_script_counts = {
            str(k): int(v) for k, v in sorted(counts.items())
        }

    def to_rows(self) -> list[dict]:
        return [
            {
                "replacement_index": i,
                "old_token_id": s.old_token_id,
                "old_token": s.old_token,
                "old_token_decoded": s.old_token_decoded,
                "scripts": s.scripts,
                "requested_script": s.requested_script,
                "merge_positions": "" if s.merge_positions is None
                else " ".join(map(str, s.merge_positions)),
            }
            for i, s in enumerate(self.slots)
        ]

    def report(self) -> dict:
        return {
            "base_source": self.base_source,
            "family": self.family,
            "budget_spec": self.budget_spec,
            "slot_budget": self.slot_budget,
            "selected_script_counts": self.selected_script_counts,
            "available_script_counts": self.available_script_counts,
            "merge_positions_available": self.merge_positions_available,
            "warnings": self.warnings,
        }


@dataclass
class Replacement:
    """A single freed-slot -> donor-token assignment after adaptation."""

    new_token_id: int
    old_token: str
    new_token: str            # human-readable donor surface
    donor_token: str          # donor vocab key (may carry the ▁ marker)
    raw_text: str             # text fed to the tokenizer (with leading space)
    model_token: str          # byte-level vocab key actually inserted

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class AdaptationResult:
    """Output of :func:`adapt_tokenizer`."""

    tokenizer: Any
    output_dir: str
    base_source: str
    method: str
    family: str
    replacements: list[Replacement] = field(default_factory=list)
    excluded_donor: list[dict] = field(default_factory=list)
    info: dict = field(default_factory=dict)

    @property
    def inserted(self) -> int:
        return len(self.replacements)


@dataclass
class AtomicValidationReport:
    """Output of :func:`validate_atomic_tokens`."""

    rows: list[dict] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)

    @property
    def n_total(self) -> int:
        return len(self.rows)

    @property
    def n_ok(self) -> int:
        return sum(1 for r in self.rows if r.get("ok"))

    @property
    def n_invalid(self) -> int:
        return sum(1 for r in self.rows if not r.get("ok"))

    @property
    def n_excluded(self) -> int:
        return len(self.excluded)

    @property
    def all_valid(self) -> bool:
        return self.n_invalid == 0

    def summary(self) -> dict:
        return {
            "checked": self.n_total,
            "ok": self.n_ok,
            "invalid": self.n_invalid,
            "excluded_unsafe_bytes": self.n_excluded,
            "all_valid": self.all_valid,
        }
