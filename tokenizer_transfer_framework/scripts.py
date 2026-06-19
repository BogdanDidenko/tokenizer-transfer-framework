"""Writing-system (Unicode script) classification for tokenizer vocabularies.

Reuses the script-alias map and protected/removable policy from the workshop
Ukrainian transfer notebook. Script detection is done with ``unicodedataplus``
so that, e.g., Hiragana/Katakana fold into a single "Japanese" bucket.
"""

from __future__ import annotations

import unicodedata
import re

try:
    import unicodedataplus as udp
except ImportError as exc:  # pragma: no cover - dependency hint
    raise ImportError(
        "tokenizer_transfer_framework.scripts requires 'unicodedataplus'. "
        "Install it with: pip install unicodedataplus"
    ) from exc

from .byte_level import decode_byte_level

# Folds raw Unicode script names into the buckets the workshop reasons about.
SCRIPT_ALIASES: dict[str, str] = {
    "Han": "Han",
    "Hangul": "Hangul",
    "Hiragana": "Japanese",
    "Katakana": "Japanese",
    "Devanagari": "Devanagari",
    "Bengali": "Bengali",
    "Tamil": "Tamil",
    "Telugu": "Telugu",
    "Kannada": "Kannada",
    "Malayalam": "Malayalam",
    "Gujarati": "Gujarati",
    "Gurmukhi": "Gurmukhi",
    "Oriya": "Oriya",
    "Sinhala": "Sinhala",
    "Thai": "Thai",
    "Lao": "Lao",
    "Khmer": "Khmer",
    "Myanmar": "Myanmar",
    "Arabic": "Arabic",
    "Hebrew": "Hebrew",
    "Armenian": "Armenian",
    "Georgian": "Georgian",
    "Cyrillic": "Cyrillic",
    "Greek": "Greek",
    "Latin": "Latin",
}

# Default safe-script set ("protected inventory"). Configurable per deployment.
DEFAULT_PROTECTED_SCRIPTS: frozenset[str] = frozenset({"Latin"})

# Distant scripts that the default Ukrainian-style policy is willing to free.
DEFAULT_REMOVABLE_SCRIPTS: frozenset[str] = frozenset({
    "Han", "Cyrillic", "Greek",
    "Devanagari", "Bengali", "Tamil", "Telugu", "Kannada", "Malayalam",
    "Gujarati", "Gurmukhi", "Oriya", "Sinhala",
    "Thai", "Lao", "Khmer", "Myanmar", "Hangul", "Arabic", "Hebrew",
    "Armenian", "Georgian", "Japanese",
})

SPECIAL_LIKE = re.compile(r"^<\|.*\|>$|^<.*>$")


def token_scripts(text: str) -> set[str]:
    """Return the set of writing-system buckets present in ``text``."""
    scripts: set[str] = set()
    for ch in text:
        if not ch.strip():
            continue
        alias = SCRIPT_ALIASES.get(udp.script(ch))
        if alias:
            scripts.add(alias)
    return scripts


def classify_scripts(text: str) -> set[str]:
    """Public alias for :func:`token_scripts`."""
    return token_scripts(text)


def primary_script(text: str) -> str:
    """Best-effort single label for a token (first alphabetical bucket)."""
    scripts = token_scripts(text)
    if not scripts:
        return common_token_class(text)
    return sorted(scripts)[0]


def common_token_class(text: str) -> str:
    """Classify tokens with no target writing-system script.

    Unicode marks digits, punctuation, math/currency signs, controls, and many
    byte-level fragments as "Common" or "Inherited" rather than as Latin,
    Cyrillic, Han, etc. Keeping them as one giant "Common/Other" bucket hides
    useful structure, so the workshop visualizations split them into these
    operational classes.
    """
    if "\ufffd" in text:
        return "Byte/Invalid"
    if text == "":
        return "Other Common"
    if text.isspace():
        chars = set(text)
        if chars <= {" "}:
            return "Space"
        if chars <= {"\n", "\r"}:
            return "Newline"
        if chars <= {"\t"}:
            return "Tab"
        if "\u00a0" in chars:
            return "NBSP Whitespace"
        if "\u3000" in chars:
            return "Ideographic Whitespace"
        if any(ch in chars for ch in ("\n", "\r")):
            return "Mixed Newline Whitespace"
        if all(unicodedata.category(ch).startswith("C") for ch in chars):
            return "Control Whitespace"
        return "Mixed Whitespace"

    chars = [ch for ch in text if not ch.isspace()]
    if not chars:
        return "Whitespace"

    categories = [unicodedata.category(ch) for ch in chars]
    if all(cat.startswith("N") for cat in categories):
        return "Number"
    if all(cat.startswith("P") for cat in categories):
        return "Punctuation"
    if all(cat.startswith("S") for cat in categories):
        return "Symbol"
    if all(cat.startswith(("P", "S")) for cat in categories):
        return "Punctuation/Symbol"
    if all(cat.startswith(("P", "S", "N")) for cat in categories):
        return "Punctuation/Symbol/Number"
    if all(cat.startswith("C") for cat in categories):
        return "Control"
    if any(cat.startswith("L") for cat in categories):
        return "Common Letter"
    return "Other Common"


def classify_vocab(
    vocab: dict[str, int],
    *,
    is_byte_level: bool = True,
    protected_scripts: frozenset[str] | set[str] = DEFAULT_PROTECTED_SCRIPTS,
    removable_scripts: frozenset[str] | set[str] = DEFAULT_REMOVABLE_SCRIPTS,
    metaspace_marker: str = "▁",
) -> "list[dict]":
    """Classify every vocab entry by writing system and removability.

    Works for both byte-level BPE (keys are byte-level encoded) and
    SentencePiece-style vocabularies (keys use the U+2581 metaspace marker).

    Returns a list of row dicts (token, token_id, decoded, scripts, protected,
    removable). It is intentionally framework/pandas-agnostic; callers wrap it
    in a DataFrame when convenient.
    """
    protected_scripts = frozenset(protected_scripts)
    removable_scripts = frozenset(removable_scripts)
    rows: list[dict] = []
    for token, token_id in vocab.items():
        if is_byte_level:
            decoded = decode_byte_level(token)
        else:
            decoded = token.replace(metaspace_marker, " ")
        scripts = token_scripts(decoded)
        script_label = ",".join(sorted(scripts)) if scripts else common_token_class(decoded)
        primary_label = sorted(scripts)[0] if scripts else script_label
        protected = bool(scripts & protected_scripts)
        removable = bool(scripts & removable_scripts) and not protected
        if SPECIAL_LIKE.match(decoded):
            removable = False
            protected = True
        rows.append({
            "token": token,
            "token_id": int(token_id),
            "decoded": decoded,
            "scripts": script_label,
            "primary_script": primary_label,
            "common_class": "" if scripts else script_label,
            "protected": protected,
            "removable": removable,
        })
    return rows


def is_cyrillic(text: str) -> bool:
    """True if ``text`` contains at least one Cyrillic code point."""
    return any(0x0400 <= ord(c) <= 0x04FF for c in text)


def is_pure_cyrillic_or_space(text: str) -> bool:
    """True if every non-space character is Cyrillic (donor purity filter)."""
    for c in text:
        if c == "▁" or c == " ":
            continue
        if not (0x0400 <= ord(c) <= 0x04FF):
            return False
    return True
