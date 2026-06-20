"""tokenizer_transfer_framework — fixed-vocabulary tokenizer transfer for workshops.

A small, importable toolkit for writing-system-level tokenizer adaptation under
a fixed vocabulary budget:

    analyze_tokenizer        -> structured report about a tokenizer
    select_replacement_slots -> manifest of vocab slots to free
    adapt_tokenizer          -> patched tokenizer (byte-level BPE exact insertion)
    validate_atomic_tokens   -> verify every inserted token encodes to one id
    visualize_tokenizer_analysis -> notebook-friendly figure + tables for a report

Helpers cover donor-token loading, ▁-marker conversion, script classification,
byte-level encoding, and saving manifests/reports to CSV/JSON.

Byte-level BPE backends (GPT-2 / Llama / Nemotron / GPT-OSS) are fully
supported. SentencePiece / Unigram backends (e.g. Gemma) support analysis and
slot selection; ``adapt_tokenizer`` raises ``NotImplementedError`` for them.
"""

from __future__ import annotations

from .adapt import adapt_tokenizer
from .analyze import analyze_tokenizer
from .byte_level import (
    BYTE2UNI,
    UNI2BYTE,
    byte_level_is_clean,
    decode_byte_level,
    encode_to_byte_level,
)
from .bpe_insert import (
    build_merge_ranks,
    ensure_token_exists,
    simulate_bpe,
    verify_vocab_atomic,
)
from .donor import (
    DonorToken,
    cyrillic_predicate,
    donor_marker_to_raw_space,
    donor_raw_text,
    load_donor_tokens,
    make_script_predicate,
)
from .io_utils import (
    save_json,
    save_manifest,
    save_report,
    save_rows_csv,
    save_validation,
    to_dataframe,
)
from .loading import LoadedTokenizer, detect_family, load_tokenizer
from .scripts import (
    DEFAULT_PROTECTED_SCRIPTS,
    DEFAULT_REMOVABLE_SCRIPTS,
    common_token_class,
    classify_scripts,
    classify_vocab,
    token_scripts,
)
from .select import select_replacement_slots
from .types import (
    AdaptationResult,
    AtomicValidationReport,
    Replacement,
    Slot,
    SlotManifest,
    TokenizerReport,
)
from .validate import is_unsafe_surface, validate_atomic_tokens
from .visualize import (
    TokenizerVisualization,
    tokenizer_examples_dataframe,
    visualise_tokenizer_analysis,
    visualize_tokenizer_analysis,
)

__all__ = [
    # core API
    "analyze_tokenizer",
    "select_replacement_slots",
    "adapt_tokenizer",
    "validate_atomic_tokens",
    # visualization
    "visualize_tokenizer_analysis",
    "visualise_tokenizer_analysis",
    "tokenizer_examples_dataframe",
    "TokenizerVisualization",
    # donor helpers
    "load_donor_tokens",
    "donor_marker_to_raw_space",
    "donor_raw_text",
    "cyrillic_predicate",
    "make_script_predicate",
    "DonorToken",
    # script helpers
    "classify_scripts",
    "classify_vocab",
    "common_token_class",
    "token_scripts",
    "DEFAULT_PROTECTED_SCRIPTS",
    "DEFAULT_REMOVABLE_SCRIPTS",
    # byte-level helpers
    "encode_to_byte_level",
    "decode_byte_level",
    "byte_level_is_clean",
    "BYTE2UNI",
    "UNI2BYTE",
    # BPE-guided insertion helpers
    "build_merge_ranks",
    "ensure_token_exists",
    "simulate_bpe",
    "verify_vocab_atomic",
    # loading
    "load_tokenizer",
    "detect_family",
    "LoadedTokenizer",
    # io
    "save_json",
    "save_rows_csv",
    "save_manifest",
    "save_report",
    "save_validation",
    "to_dataframe",
    # types
    "TokenizerReport",
    "SlotManifest",
    "Slot",
    "AdaptationResult",
    "Replacement",
    "AtomicValidationReport",
    "is_unsafe_surface",
]

__version__ = "0.1.0"
