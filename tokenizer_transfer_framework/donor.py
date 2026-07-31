"""Donor-token extraction and marker handling.

Donor tokens come from a second tokenizer (e.g. the Ukrainian Lapa tokenizer or
a biomedical gene-symbol tokenizer). SentencePiece-style donors mark a leading
space with the U+2581 metaspace character; :func:`donor_marker_to_raw_space`
converts that to a normal leading space so the surface text round-trips as an
ordinary Python string.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from .scripts import SPECIAL_LIKE, is_cyrillic, is_pure_cyrillic_or_space, token_scripts

METASPACE = "▁"


def donor_marker_to_raw_space(token: str) -> str:
    """Convert a donor vocab key's metaspace marker into a raw space."""
    return token.replace(METASPACE, " ")


def donor_raw_text(donor_token: str, surface: str) -> str:
    """Raw text to feed the tokenizer for a donor token.

    A leading metaspace marker becomes a single leading space; otherwise the
    cleaned surface form is used as-is. Mirrors ``donor_token_text`` from the
    workshop notebook.
    """
    if donor_token.startswith(METASPACE):
        return " " + surface
    return surface


@dataclass
class DonorToken:
    donor_token: str
    donor_id: int
    surface: str       # cleaned, stripped human-readable form
    raw_text: str      # text fed to tokenizers (may have a leading space)
    scripts: str

    def to_dict(self) -> dict:
        return {
            "donor_token": self.donor_token,
            "donor_id": self.donor_id,
            "surface": self.surface,
            "raw_text": self.raw_text,
            "scripts": self.scripts,
        }


# Convenience predicates for the two documented use cases.
def cyrillic_predicate(surface: str) -> bool:
    """Keep pure-Cyrillic donor surfaces (Ukrainian Lapa use case)."""
    return is_cyrillic(surface) and is_pure_cyrillic_or_space(surface)


def make_script_predicate(keep_scripts: Iterable[str]) -> Callable[[str], bool]:
    """Build a predicate that keeps surfaces touching any of ``keep_scripts``."""
    keep = set(keep_scripts)

    def _pred(surface: str) -> bool:
        return bool(token_scripts(surface) & keep)

    return _pred


def load_donor_tokens(
    donor_tokenizer_or_tokens: Any,
    *,
    keep: Callable[[str], bool] | None = None,
    keep_scripts: Iterable[str] | None = None,
    min_surface_len: int = 1,
    skip_special: bool = True,
) -> list[DonorToken]:
    """Extract candidate donor tokens, sorted by donor id (ascending).

    Accepts a loaded/HF tokenizer, a path/id (loaded lazily), a vocab dict, or
    an iterable of donor surface strings. ``keep`` (a predicate on the cleaned
    surface) takes precedence over ``keep_scripts``; if neither is given, every
    non-special token is kept.

    Donor-vocabulary id order is preserved after filtering. This is a stable
    tokenizer-defined ordering, not a claim that ids measure corpus frequency.
    """
    if keep is None and keep_scripts is not None:
        keep = make_script_predicate(keep_scripts)

    vocab = _donor_vocab(donor_tokenizer_or_tokens)

    out: list[DonorToken] = []
    seen_raw_text: set[str] = set()
    for donor_token, donor_id in sorted(vocab.items(), key=lambda kv: kv[1]):
        surface = donor_marker_to_raw_space(donor_token)
        clean = surface.strip()
        raw_text = donor_raw_text(donor_token, clean)
        if len(clean) < min_surface_len or raw_text in seen_raw_text:
            continue
        if skip_special and SPECIAL_LIKE.match(clean):
            continue
        if keep is not None and not keep(clean):
            continue
        # Leading-space and non-leading-space forms are distinct BPE entries.
        # Deduplicating on ``clean`` would incorrectly collapse e.g. ``слово``
        # and ``▁слово`` even though they encode different byte-level keys.
        seen_raw_text.add(raw_text)
        out.append(DonorToken(
            donor_token=donor_token,
            donor_id=int(donor_id),
            surface=clean,
            raw_text=raw_text,
            scripts=",".join(sorted(token_scripts(clean))) or "Common/Other",
        ))
    return out


def _donor_vocab(donor: Any) -> dict[str, int]:
    """Coerce any supported donor reference into a {token: id} dict."""
    if isinstance(donor, dict):
        return donor
    if hasattr(donor, "get_vocab"):
        return donor.get_vocab()
    # Loaded tokenizer wrapper from this package.
    if hasattr(donor, "vocab") and isinstance(getattr(donor, "vocab"), dict):
        return donor.vocab
    if isinstance(donor, (list, tuple)):
        # Iterable of surface strings -> synthesize ids by position.
        return {str(tok): i for i, tok in enumerate(donor)}
    # Path / HF id -> load it.
    from .loading import load_tokenizer

    return load_tokenizer(donor).vocab
