"""Tokenizer loading and backend-family detection.

A single entry point, :func:`load_tokenizer`, accepts any of:
  * an already-instantiated ``transformers`` fast tokenizer,
  * a Hugging Face model/tokenizer id (e.g. ``"meta-llama/Llama-3.2-1B-Instruct"``),
  * a directory saved by ``save_pretrained``,
  * a path to a raw ``tokenizer.json`` file.

It returns a :class:`LoadedTokenizer` that exposes the fast tokenizer (when one
could be built), the backend JSON, the vocab/merges, and a detected family.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Backend families we distinguish.
FAMILY_BYTE_LEVEL_BPE = "byte_level_bpe"
FAMILY_SENTENCEPIECE_BPE = "sentencepiece_bpe"
FAMILY_UNIGRAM = "unigram"
FAMILY_WORDPIECE = "wordpiece"
FAMILY_UNKNOWN = "unknown"

# Families that the verified exact-raw-token replacement path supports.
BYTE_LEVEL_FAMILIES = frozenset({FAMILY_BYTE_LEVEL_BPE})
SENTENCEPIECE_FAMILIES = frozenset({FAMILY_SENTENCEPIECE_BPE, FAMILY_UNIGRAM})


def _component_types(node: Any) -> set[str]:
    """Collect ``type`` fields from a (possibly nested Sequence) component."""
    types: set[str] = set()
    if isinstance(node, dict):
        if "type" in node and isinstance(node["type"], str):
            types.add(node["type"])
        for value in node.values():
            types |= _component_types(value)
    elif isinstance(node, list):
        for item in node:
            types |= _component_types(item)
    return types


def detect_family(backend_data: dict) -> tuple[str, dict]:
    """Classify a backend tokenizer JSON into a family.

    Returns ``(family, evidence)`` where ``evidence`` records the signals used.
    """
    model = backend_data.get("model", {}) or {}
    model_type = model.get("type", "")
    pre_types = _component_types(backend_data.get("pre_tokenizer"))
    dec_types = _component_types(backend_data.get("decoder"))
    norm_types = _component_types(backend_data.get("normalizer"))

    has_byte_level = "ByteLevel" in pre_types or "ByteLevel" in dec_types
    has_metaspace = "Metaspace" in pre_types or "Metaspace" in dec_types
    # SentencePiece exports often mark the metaspace replacement explicitly.
    has_metaspace |= "Precompiled" in norm_types

    evidence = {
        "model_type": model_type,
        "pre_tokenizer_types": sorted(pre_types),
        "decoder_types": sorted(dec_types),
        "normalizer_types": sorted(norm_types),
        "has_byte_level": has_byte_level,
        "has_metaspace": has_metaspace,
    }

    if model_type == "BPE" and has_byte_level:
        return FAMILY_BYTE_LEVEL_BPE, evidence
    if model_type == "BPE" and has_metaspace:
        return FAMILY_SENTENCEPIECE_BPE, evidence
    if model_type == "Unigram":
        return FAMILY_UNIGRAM, evidence
    if model_type == "WordPiece":
        return FAMILY_WORDPIECE, evidence
    # Fall back on the metaspace marker presence in the vocab.
    if model_type == "BPE":
        vocab = model.get("vocab", {}) or {}
        if any("▁" in tok for tok in list(vocab)[:1000]):
            return FAMILY_SENTENCEPIECE_BPE, evidence
        return FAMILY_BYTE_LEVEL_BPE, evidence
    return FAMILY_UNKNOWN, evidence


@dataclass
class LoadedTokenizer:
    """A tokenizer plus its decoded backend metadata."""

    source: str
    hf: Any | None
    backend_data: dict
    family: str
    family_evidence: dict = field(default_factory=dict)

    @property
    def model(self) -> dict:
        return self.backend_data.get("model", {}) or {}

    @property
    def vocab(self) -> dict[str, int]:
        vocab = self.model.get("vocab", {}) or {}
        if isinstance(vocab, dict):
            return {str(token): int(token_id) for token, token_id in vocab.items()}
        if isinstance(vocab, list):
            # Hugging Face tokenizer.json files for Unigram/SentencePiece often
            # store vocab as [[token, score], ...]. The list index is the id.
            out: dict[str, int] = {}
            for token_id, entry in enumerate(vocab):
                if isinstance(entry, (list, tuple)) and entry:
                    out[str(entry[0])] = token_id
                else:
                    out[str(entry)] = token_id
            return out
        return {}

    @property
    def merges(self) -> list:
        return self.model.get("merges", []) or []

    @property
    def added_tokens(self) -> list[dict]:
        return self.backend_data.get("added_tokens", []) or []

    @property
    def is_byte_level(self) -> bool:
        return self.family in BYTE_LEVEL_FAMILIES

    @property
    def is_sentencepiece_like(self) -> bool:
        return self.family in SENTENCEPIECE_FAMILIES

    def __len__(self) -> int:
        if self.hf is not None:
            return len(self.hf)
        return len(self.vocab) + len(self.added_tokens)


def _backend_json_from_hf(hf_tokenizer: Any) -> dict:
    return json.loads(hf_tokenizer.backend_tokenizer.to_str())


def _looks_like_hf_tokenizer(obj: Any) -> bool:
    return hasattr(obj, "get_vocab") and hasattr(obj, "backend_tokenizer")


def _hf_token_arg() -> str | bool:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    return token if token else False


def load_tokenizer(tokenizer_or_path: Any) -> LoadedTokenizer:
    """Load any supported reference into a :class:`LoadedTokenizer`."""
    # 1) Already a fast tokenizer.
    if _looks_like_hf_tokenizer(tokenizer_or_path):
        data = _backend_json_from_hf(tokenizer_or_path)
        family, evidence = detect_family(data)
        return LoadedTokenizer(
            source=getattr(tokenizer_or_path, "name_or_path", "<tokenizer-object>"),
            hf=tokenizer_or_path,
            backend_data=data,
            family=family,
            family_evidence=evidence,
        )

    source = str(tokenizer_or_path)
    path = Path(source)

    # 2) Raw tokenizer.json file.
    if path.is_file() and path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        hf = None
        try:
            from transformers import PreTrainedTokenizerFast

            hf = PreTrainedTokenizerFast(tokenizer_file=str(path))
        except Exception:
            hf = None
        family, evidence = detect_family(data)
        return LoadedTokenizer(
            source=source, hf=hf, backend_data=data,
            family=family, family_evidence=evidence,
        )

    # 3) Directory or HF id -> AutoTokenizer.
    from transformers import AutoTokenizer

    hf = AutoTokenizer.from_pretrained(
        source,
        use_fast=True,
        trust_remote_code=True,
        token=_hf_token_arg(),
    )
    data = _backend_json_from_hf(hf)
    family, evidence = detect_family(data)
    return LoadedTokenizer(
        source=source, hf=hf, backend_data=data,
        family=family, family_evidence=evidence,
    )
