# Tokenizer transfer framework

A small, importable toolkit for writing-system-level tokenizer adaptation under a
fixed vocabulary budget. It packages the verified tokenizer surgery steps used in
the workshop notebooks so you can analyze a tokenizer, free low-priority slots,
fill them with donor tokens from another tokenizer, and confirm that every
inserted token encodes to exactly one id.

## TokShop 2026 reproducibility release

The repository contains the paper-facing pipeline for
*Writing-System-Level Tokenizer Adaptation for Byte-Level BPE* in
`experiments/baselines`: pinned source revisions, construction and evaluation
code, canonical raw counts, reachability/ID audits, and 35 regression tests.
Serialized tokenizer artifacts are distributed as the checksummed GitHub
release asset declared in `experiments/baselines/release-manifest.json`;
source corpora are reconstructed from pinned upstream dataset revisions rather
than redistributed.

Quick verification after cloning:

```bash
cd experiments/baselines
python -m src.fetch_release_assets
python -m venv ../../.venv
../../.venv/bin/pip install -r requirements.txt
../../.venv/bin/pip install -e ../..
PYTHONPATH=../..:. ../../.venv/bin/python -m unittest discover -s tests -v
```

See `experiments/baselines/README.md` for corpus reconstruction, baseline
entry points, strict-versus-operational reachability definitions, and the
commands that regenerate Tables 1--7.

The vocabulary size stays constant, so the embedding matrix and output head are
untouched and the adapted tokenizer stays compatible with the original model
architecture. Embedding initialization and continued training (for example with
FOCUS and MATT) are separate steps handled by the notebooks, not by this package.

## Installation

```bash
pip install "git+https://github.com/BogdanDidenko/tokenizer-transfer-framework.git"
```

For notebook visualizations:

```bash
pip install "git+https://github.com/BogdanDidenko/tokenizer-transfer-framework.git#egg=tokenizer-transfer-framework[visualize]"
```

## What it does

The pipeline has three stages plus validation:

1. Script-aware analysis and selection. Classify every vocab entry by Unicode
   writing system, then free a configurable set of distant-script slots while
   preserving a protected inventory (Latin and special tokens by default).
2. Donor loading. Pull candidate tokens from a second tokenizer, convert the
   `▁` metaspace marker to a raw leading space, and filter by script.
3. Adaptation. Reuse each freed slot id for exactly one donor token using
   fixed-vocabulary exact raw-token insertion. Merges that reference removed ids
   are dropped with a three-component check (left, right, and result must all
   survive).
4. Validation. Run every inserted donor token through the patched tokenizer and
   confirm it encodes to its expected id. Tokens whose surface cannot round-trip
   as a normal Python string (raw byte fragments, control bytes) are excluded and
   reported, never silently passed.

`visualize_tokenizer_analysis` turns the analysis report into a notebook-ready
figure with summary cards, writing-system charts, removable-token charts, and
example token tables.

Tokens without a target writing-system script are split into operational
classes instead of being left in one large `Common/Other` bucket: `Number`,
`Punctuation`, `Symbol`, `Space`, `Newline`, `Tab`, `NBSP Whitespace`,
`Ideographic Whitespace`, `Byte/Invalid`, `Control`, and related mixed
common-token classes. These tokens are kept by the default policy because they
are shared tokenizer infrastructure for text, code, markup, numbers, and prompt
formatting.

## Supported tokenizer families

| Family | analyze | select | adapt |
| --- | --- | --- | --- |
| Byte-level BPE (GPT-2, Llama, Nemotron, GPT-OSS) | yes | yes | yes |
| SentencePiece BPE / Unigram (for example Gemma) | yes | yes | no (raises `NotImplementedError`) |

For SentencePiece and Unigram backends, `analyze_tokenizer` and
`select_replacement_slots` work and report that merge positions may be multiple
or unavailable. `adapt_tokenizer` raises a clear `NotImplementedError` instead of
faking an unverified insertion path.

## Public API

```python
from tokenizer_transfer_framework import (
    analyze_tokenizer,        # -> TokenizerReport
    visualize_tokenizer_analysis,  # -> TokenizerVisualization
    select_replacement_slots, # -> SlotManifest
    adapt_tokenizer,          # -> AdaptationResult
    validate_atomic_tokens,   # -> AtomicValidationReport
    load_donor_tokens,        # donor extraction + ▁ -> space
    cyrillic_predicate,       # keep pure-Cyrillic donor surfaces
    make_script_predicate,    # keep donor surfaces of given scripts
    classify_scripts,         # writing systems present in a string
    save_manifest, save_report, save_validation,  # CSV/JSON output
)
```

`select_replacement_slots(tokenizer, script_budget_spec)` accepts either a budget
dict like `{"Han": 1000, "Arabic": 500}` (at most that many rarest tokens per
writing system, or `"all"` for every available token of that script), or the
string `"all_non_latin"` / `None` to free every removable non-protected slot.

## Example 1: Ukrainian Lapa transfer

Free every non-Latin slot in a Llama byte-level BPE tokenizer and fill it with
Cyrillic donor tokens from the Lapa Ukrainian tokenizer.

```python
from tokenizer_transfer_framework import (
    analyze_tokenizer, select_replacement_slots, adapt_tokenizer,
    validate_atomic_tokens, load_donor_tokens, cyrillic_predicate,
    save_manifest, save_validation,
)

base = "meta-llama/Llama-3.2-1B-Instruct"
donor = "lapa-llm/lapa-v0.1.2-instruct"

report = analyze_tokenizer(base)
print(report.family, "len", report.len_tokenizer, "removable", report.removable_count)

viz = visualize_tokenizer_analysis(base, show=True)
viz.examples_table.head()

# Free all removable non-Latin slots (the workshop default).
manifest = select_replacement_slots(base, "all_non_latin")
save_manifest(manifest, "workshop_selection")
print("freed slots:", manifest.slot_budget, manifest.selected_script_counts)

# Cyrillic donor tokens from Lapa, filtered by script and kept in donor-vocab order.
donor_tokens = load_donor_tokens(donor, keep=cyrillic_predicate, min_surface_len=2)

result = adapt_tokenizer(
    base, donor_tokens, manifest,
    out_dir="artifacts/ukrainian_student_tokenizer",
)
print("inserted:", result.inserted)

validation = validate_atomic_tokens(result.tokenizer, result)
save_validation(validation, "workshop_selection")
assert validation.all_valid, validation.summary()
print(validation.summary())
```

## Example 2: biomedical HGNC gene symbols

The same pipeline works for a domain vocabulary. Here we keep a Latin-script
budget of slots and insert HGNC gene symbols from a domain donor tokenizer.
Gene symbols are Latin script, so the protected set is adjusted and the donor
filter keeps Latin surfaces.

```python
from tokenizer_transfer_framework import (
    select_replacement_slots, adapt_tokenizer, validate_atomic_tokens,
    load_donor_tokens, make_script_predicate,
)

base = "meta-llama/Llama-3.2-1B-Instruct"

# Free distant-script slots for a domain that does not need them.
manifest = select_replacement_slots(base, {"Han": 4000, "Hangul": 2000, "Arabic": 2000})

# Donor surfaces: a list of HGNC symbols, or another tokenizer's vocab.
hgnc_symbols = ["BRCA1", "TP53", "EGFR", "KRAS", "PIK3CA"]  # ... full HGNC set
donor_tokens = load_donor_tokens(
    hgnc_symbols,                       # any iterable of surfaces also works
    keep=make_script_predicate({"Latin"}),
    min_surface_len=2,
)

result = adapt_tokenizer(
    base,
    donor_tokens,
    manifest,
    out_dir="artifacts/hgnc_tokenizer",
    donor_tokens_as_special=True,
)
validation = validate_atomic_tokens(result.tokenizer, result)
assert validation.all_valid, validation.summary()
```

You can also pass a donor tokenizer id or path directly to `adapt_tokenizer`
(`donor_scripts={"Latin"}`) and let the framework extract candidates.

## Outputs

`adapt_tokenizer` writes a `save_pretrained` directory plus
`tokenizer_surgery_info.json` describing every replacement. The `save_*` helpers
emit CSV and JSON for the analysis report, the slot manifest, and the validation
table (including the explicit list of excluded unsafe-byte tokens).
For BPE-guided insertion, `tokenizer_surgery_info.json` keeps validation scopes
separate: full-pipeline donor-surface checks under serialized defaults and with
`ignore_merges=false`, plus a strict pure-Python merge-graph simulation over
inserted BPE nodes. The graph-simulation field explicitly states that it does
not call `Tokenizer.encode`; full-vocabulary retained-entry audits remain a
separate experiment-level responsibility.

## Smoke test

The repository includes offline verifiers that do not download large models and
do not require a GPU:

```bash
python verify_offline_tokenizer_transfer.py
python verify_offline_tokenizer_visualize.py
```
